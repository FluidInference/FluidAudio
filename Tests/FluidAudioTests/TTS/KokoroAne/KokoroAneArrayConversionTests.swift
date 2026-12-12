import CoreML
import XCTest

@testable import FluidAudio

final class KokoroAneArrayConversionTests: XCTestCase {

    /// Chain inputs carry a zeroed page past their end so a BNNS CPU kernel's
    /// small overread cannot fault on an unmapped page (macOS 27, T = 512).
    func testInputArraysCarryZeroedTailSlack() throws {
        try XCTSkipUnless(
            KokoroAneArrays.InputAllocation.current == .tailSlack,
            "Tail slack exists only in the default input allocation")
        // [1, 256, 20·512] fp16 is exactly 320 × 16 KB: the shape that faulted.
        let shape = [1, 256, 20 * 512]
        let total = shape.reduce(1, *)
        let arr = try KokoroAneArrays.float16Array(shape: shape, from: [Float](repeating: 1, count: total))
        XCTAssertEqual(arr.strides.map(\.intValue), [total, 20 * 512, 1])
        let bytes = arr.dataPointer.bindMemory(to: UInt8.self, capacity: total * 2 + KokoroAneArrays.tailSlackBytes)
        XCTAssertEqual(bytes[0], 0x00)  // fp16 1.0 = 0x3C00, little-endian
        XCTAssertEqual(bytes[1], 0x3C)
        let slack = UnsafeBufferPointer(start: bytes + total * 2, count: KokoroAneArrays.tailSlackBytes)
        XCTAssertTrue(slack.allSatisfy { $0 == 0 })
    }

    func testMakeArrayIsZeroedAndRowMajor() throws {
        let arr = try KokoroAneArrays.makeArray(shape: [2, 3, 4], dataType: .float32)
        XCTAssertEqual(arr.strides.map(\.intValue), [12, 4, 1])
        XCTAssertTrue((0..<arr.count).allSatisfy { arr[$0].floatValue == 0 })
        let ids = try KokoroAneArrays.int32Array(shape: [1, 3], from: [7, 8, 9])
        XCTAssertEqual((0..<3).map { ids[$0].int32Value }, [7, 8, 9])
    }

    func testReadFloatsUsesLogicalOrderForStridedArrays() throws {
        var storage: [Float] = [
            1, 2, 3, -99,
            4, 5, 6, -99,
        ]

        try storage.withUnsafeMutableBufferPointer { buffer in
            let source = try makeStridedFloat32Array(buffer: buffer)

            XCTAssertEqual(KokoroAneArrays.readFloats(source), [1, 2, 3, 4, 5, 6])
        }
    }

    func testFloat32CopyUsesLogicalOrderForStridedArrays() throws {
        var storage: [Float] = [
            1, 2, 3, -99,
            4, 5, 6, -99,
        ]

        try storage.withUnsafeMutableBufferPointer { buffer in
            let source = try makeStridedFloat32Array(buffer: buffer)
            let copied = try KokoroAneArrays.float32Array(shape: [2, 3], from: source)

            XCTAssertEqual(KokoroAneArrays.readFloats(copied), [1, 2, 3, 4, 5, 6])
        }
    }

    func testFloat16CopyUsesLogicalOrderForStridedArrays() throws {
        var storage: [Float] = [
            1, 2, 3, -99,
            4, 5, 6, -99,
        ]

        try storage.withUnsafeMutableBufferPointer { buffer in
            let source = try makeStridedFloat32Array(buffer: buffer)
            let copied = try KokoroAneArrays.float16Array(shape: [2, 3], from: source)

            XCTAssertEqual(KokoroAneArrays.readFloats(copied), [1, 2, 3, 4, 5, 6])
        }
    }

    /// iOS 17 returns the chain's fp16 outputs with each innermost row padded
    /// to a multiple of 16 elements (#1222). The padding holds NaN, so a copy
    /// that reads it, or misplaces a row, fails.
    func testPaddedFloat16OutputsCopyInLogicalOrder() throws {
        let shape = [1, 3, 5]
        let expected = (0..<15).map { Float($0) * 0.5 }
        try withPaddedFloat16Array(shape: shape, rowStride: 16, values: expected) { source in
            XCTAssertEqual(KokoroAneArrays.readFloats(source), expected)
            XCTAssertEqual(
                KokoroAneArrays.readFloats(try KokoroAneArrays.float32Array(shape: shape, from: source)), expected)
            XCTAssertEqual(
                KokoroAneArrays.readFloats(try KokoroAneArrays.float16Array(shape: shape, from: source)), expected)
            XCTAssertEqual(KokoroAneV3Arrays.readFloats(source), expected)
            XCTAssertEqual(
                KokoroAneV3Arrays.readFloats(try KokoroAneV3Arrays.float16Array(shape: shape, from: source)), expected)
        }
    }

    func testReadFloatsFollowsANonUnitInnermostStride() throws {
        var storage: [Float] = [1, 4, 2, 5, 3, 6]
        try storage.withUnsafeMutableBufferPointer { buffer in
            let transposed = try MLMultiArray(
                dataPointer: buffer.baseAddress!, shape: [2, 3], dataType: .float32, strides: [1, 2],
                deallocator: { _ in })
            XCTAssertEqual(KokoroAneArrays.readFloats(transposed), [1, 2, 3, 4, 5, 6])
        }
    }

    private func withPaddedFloat16Array(
        shape: [Int], rowStride: Int, values: [Float], _ body: (MLMultiArray) throws -> Void
    ) throws {
        let rows = shape.dropLast().reduce(1, *)
        let rowLength = shape[shape.count - 1]
        let compact = try KokoroAneArrays.float16Array(shape: [values.count], from: values)
        let bits = compact.dataPointer.bindMemory(to: UInt16.self, capacity: values.count)
        let nan: UInt16 = 0x7E00
        var storage = [UInt16](repeating: nan, count: rows * rowStride)
        for row in 0..<rows {
            for column in 0..<rowLength {
                storage[row * rowStride + column] = bits[row * rowLength + column]
            }
        }
        try storage.withUnsafeMutableBufferPointer { buffer in
            let source = try MLMultiArray(
                dataPointer: buffer.baseAddress!, shape: shape.map(NSNumber.init), dataType: .float16,
                strides: [rows * rowStride, rowStride, 1].suffix(shape.count).map(NSNumber.init),
                deallocator: { _ in })
            try body(source)
        }
    }

    private func makeStridedFloat32Array(buffer: UnsafeMutableBufferPointer<Float>) throws -> MLMultiArray {
        try MLMultiArray(
            dataPointer: buffer.baseAddress!,
            shape: [2, 3],
            dataType: .float32,
            strides: [4, 1],
            deallocator: { _ in })
    }
}
