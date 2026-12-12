import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// `CoherePipeline.copyLeadingRows` reads the alignment head's
/// `[1, frames, classes]` outputs into a packed `[Float]`. GPU-backed outputs
/// can come back with padded rows (`strides[1] > columns`); those must take a
/// pointer copy, not the per-element `MLMultiArray` subscript.
final class CohereCopyLeadingRowsTests: XCTestCase {

    /// CTC classes of the alignment head (blank last).
    private let ctcClasses = 14_965
    /// `ctcClasses` padded to a 64-byte boundary of Float16.
    private let paddedCtcStride = 14_976
    /// CTC frames of a 20 s window (2,000 mel frames / 8).
    private let ctcFrames = 250

    // MARK: - Fixtures

    /// Exact in Float16 (integers in [-1024, 1023]).
    private func value(row r: Int, column c: Int) -> Float {
        Float((r * 31 + c * 7) % 2048) - 1024
    }

    private func expected(rows: Int, columns: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * columns)
        for r in 0..<rows {
            for c in 0..<columns { out[r * columns + c] = value(row: r, column: c) }
        }
        return out
    }

    /// A `[1, rows, columns]` array with the given strides, filled with
    /// `value(row:column:)`. Padding elements hold NaN so a copy that reads
    /// them fails the comparison.
    private func makeArray(
        rows: Int, columns: Int, strides: [Int], dataType: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        let storage = strides[0]
        let elementSize = dataType == .float16 ? MemoryLayout<UInt16>.size : MemoryLayout<Float>.size
        let raw = UnsafeMutableRawPointer.allocate(byteCount: storage * elementSize, alignment: 64)
        var plane = [Float](repeating: .nan, count: storage)
        for r in 0..<rows {
            for c in 0..<columns { plane[r * strides[1] + c * strides[2]] = value(row: r, column: c) }
        }
        switch dataType {
        case .float16:
            let dst = raw.bindMemory(to: UInt16.self, capacity: storage)
            plane.withUnsafeBufferPointer {
                Float16Conversion.fromFloat32(src: $0.baseAddress!, dst: dst, count: storage)
            }
        default:
            raw.copyMemory(from: plane, byteCount: storage * elementSize)
        }
        return try MLMultiArray(
            dataPointer: raw,
            shape: [1, NSNumber(value: rows), NSNumber(value: columns)],
            dataType: dataType,
            strides: strides.map { NSNumber(value: $0) },
            deallocator: { $0.deallocate() })
    }

    /// A `[1, rows, columns]` array whose rows are `rowStride` elements apart.
    private func paddedRowArray(
        rows: Int, columns: Int, rowStride: Int, dataType: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        try makeArray(rows: rows, columns: columns, strides: [rows * rowStride, rowStride, 1], dataType: dataType)
    }

    /// Best of three wall-clock runs, so one scheduler hiccup does not fail
    /// the budget.
    private func bestTime(_ body: () -> Void) -> TimeInterval {
        (0..<3).map { _ in
            let start = CFAbsoluteTimeGetCurrent()
            body()
            return CFAbsoluteTimeGetCurrent() - start
        }.min()!
    }

    // MARK: - Values

    func testPackedFloat32() throws {
        let array = try paddedRowArray(rows: 6, columns: 5, rowStride: 5, dataType: .float32)
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 4, columns: 5), expected(rows: 4, columns: 5))
    }

    func testPackedFloat16() throws {
        let array = try paddedRowArray(rows: 6, columns: 5, rowStride: 5, dataType: .float16)
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 4, columns: 5), expected(rows: 4, columns: 5))
    }

    func testPaddedRowsFloat32() throws {
        let array = try paddedRowArray(rows: 6, columns: 5, rowStride: 16, dataType: .float32)
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 4, columns: 5), expected(rows: 4, columns: 5))
    }

    func testPaddedRowsFloat16() throws {
        let array = try paddedRowArray(rows: 6, columns: 5, rowStride: 32, dataType: .float16)
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 4, columns: 5), expected(rows: 4, columns: 5))
    }

    /// The boundary head's `[1, melFrames, 2]` output with padded rows.
    func testPaddedBoundaryRows() throws {
        let array = try paddedRowArray(rows: 2_000, columns: 2, rowStride: 32, dataType: .float16)
        XCTAssertEqual(
            CoherePipeline.copyLeadingRows(array, rows: 1_990, columns: 2), expected(rows: 1_990, columns: 2))
    }

    /// Column-major storage: neither stride is 1 along the copied rows.
    func testColumnMajorFloat32() throws {
        let array = try makeArray(rows: 6, columns: 5, strides: [30, 1, 6], dataType: .float32)
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 4, columns: 5), expected(rows: 4, columns: 5))
    }

    func testColumnMajorFloat16() throws {
        let array = try makeArray(rows: 6, columns: 5, strides: [30, 1, 6], dataType: .float16)
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 4, columns: 5), expected(rows: 4, columns: 5))
    }

    /// Other data types still take the subscript fallback.
    func testDoubleFallsBackToSubscript() throws {
        let array = try MLMultiArray(shape: [1, 6, 5], dataType: .double)
        for r in 0..<6 {
            for c in 0..<5 { array[[0, r, c] as [NSNumber]] = NSNumber(value: value(row: r, column: c)) }
        }
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 4, columns: 5), expected(rows: 4, columns: 5))
    }

    func testZeroRows() throws {
        let array = try paddedRowArray(rows: 2, columns: 5, rowStride: 16, dataType: .float32)
        XCTAssertEqual(CoherePipeline.copyLeadingRows(array, rows: 0, columns: 5), [])
    }

    // MARK: - Speed

    // A 20 s window's CTC logits are 250 x 14,965 values. With padded rows
    // the per-element subscript took about 1.3 s per window on an M4 Pro
    // (release); a strided pointer copy takes a few milliseconds.

    private let windowBudget: TimeInterval = 0.1

    func testPaddedCtcWindowFloat32IsFast() throws {
        let array = try paddedRowArray(
            rows: ctcFrames + 8, columns: ctcClasses, rowStride: paddedCtcStride, dataType: .float32)
        var out: [Float] = []
        let elapsed = bestTime { out = CoherePipeline.copyLeadingRows(array, rows: ctcFrames, columns: ctcClasses) }
        XCTAssertEqual(out, expected(rows: ctcFrames, columns: ctcClasses))
        XCTAssertLessThan(elapsed, windowBudget, "copyLeadingRows took \(elapsed) s for one padded Float32 window")
    }

    func testPaddedCtcWindowFloat16IsFast() throws {
        let array = try paddedRowArray(
            rows: ctcFrames + 8, columns: ctcClasses, rowStride: paddedCtcStride, dataType: .float16)
        var out: [Float] = []
        let elapsed = bestTime { out = CoherePipeline.copyLeadingRows(array, rows: ctcFrames, columns: ctcClasses) }
        XCTAssertEqual(out, expected(rows: ctcFrames, columns: ctcClasses))
        XCTAssertLessThan(elapsed, windowBudget, "copyLeadingRows took \(elapsed) s for one padded Float16 window")
    }
}
