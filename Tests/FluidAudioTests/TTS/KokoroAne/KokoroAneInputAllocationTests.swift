import CoreML
import Darwin
import XCTest

@testable import FluidAudio

/// The OS 27 libBNNS kernels read past the end of some Core ML inputs (#889,
/// #950, #1037). These tests pin the two things that keep that harmless: every
/// chain input is built by `KokoroAneArrays.makeArray`, and the guard-page
/// diagnostic really puts an unreadable page right after the data.
final class KokoroAneInputAllocationTests: XCTestCase {

    // MARK: - Every builder tags its output

    func testLegacyBuildersAreOverreadSafe() throws {
        try XCTSkipIf(KokoroAneArrays.InputAllocation.current == .exact, "Exact allocation does not tag arrays")
        let shape = [1, 256, 20 * 416]  // Vocoder x_source_0 at T = 416: whole 16 KB pages
        let total = shape.reduce(1, *)
        let source = try MLMultiArray(shape: shape.map(NSNumber.init), dataType: .float32)
        let arrays: [MLMultiArray] = [
            try KokoroAneArrays.float16Array(shape: shape, from: [Float](repeating: 1, count: total)),
            try KokoroAneArrays.float16Array(shape: shape, from: source),
            try KokoroAneArrays.float32Array(shape: shape, from: [Float](repeating: 1, count: total)),
            try KokoroAneArrays.float32Array(shape: shape, from: source),
            try KokoroAneArrays.int32Array(shape: [1, 7], from: [Int32](repeating: 1, count: 7)),
            try KokoroAneArrays.attentionMask(length: 7),
        ]
        for array in arrays {
            XCTAssertTrue(KokoroAneArrays.isOverreadSafe(array), "\(array.shape) \(array.dataType)")
        }
    }

    func testV3BuildersAreOverreadSafe() throws {
        try XCTSkipIf(KokoroAneArrays.InputAllocation.current == .exact, "Exact allocation does not tag arrays")
        let shape = [1, 2, 3]
        let source = try KokoroAneV3Arrays.float16Array(shape: shape, from: [1, 2, 3, 4, 5, 6])
        let arrays: [MLMultiArray] = [
            source,
            try KokoroAneV3Arrays.float32Array(shape: shape, from: source),
            try KokoroAneV3Arrays.int32Array(shape: [1, 3], from: [1, 2, 3]),
            try KokoroAneV3Arrays.attentionMask(length: 3),
            try KokoroAneV3Pipeline.resizeTime(source, to: 5),
        ]
        for array in arrays {
            XCTAssertTrue(KokoroAneArrays.isOverreadSafe(array), "\(array.shape) \(array.dataType)")
        }
    }

    /// What `assertOverreadSafe` exists to catch: a Core ML output or a plain
    /// MLMultiArray passed straight to the next stage.
    func testPlainArraysAreNotOverreadSafe() throws {
        let plain = try MLMultiArray(shape: [1, 8], dataType: .float16)
        XCTAssertFalse(KokoroAneArrays.isOverreadSafe(plain))
        let exact = try KokoroAneArrays.makeArray(shape: [1, 8], dataType: .float16, allocation: .exact)
        XCTAssertFalse(KokoroAneArrays.isOverreadSafe(exact))
    }

    // MARK: - Guard page

    func testGuardPageEndsFlushAgainstUnreadablePage() throws {
        let page = Int(getpagesize())
        // fp16 x_source_0 at T = 416 and 233; an fp32 shape whose size is not a 64 multiple.
        let cases: [([Int], MLMultiArrayDataType, Int)] = [
            ([1, 256, 20 * 416], .float16, 2),
            ([1, 256, 20 * 233], .float16, 2),
            ([1, 3, 5], .float32, 4),
        ]
        for (shape, dataType, elementSize) in cases {
            let array = try KokoroAneArrays.makeArray(shape: shape, dataType: dataType, allocation: .guardPage)
            XCTAssertTrue(KokoroAneArrays.isOverreadSafe(array))
            let dataBytes = shape.reduce(1, *) * elementSize
            let start = Int(bitPattern: array.dataPointer)
            XCTAssertEqual(start % 64, 0, "start must stay 64-byte aligned")
            let end = start + dataBytes
            let guardStart = (end + page - 1) / page * page
            XCTAssertLessThan(guardStart - end, 64, "data must end within 63 bytes of the guard page")
            if dataBytes % 64 == 0 {
                XCTAssertEqual(end % page, 0, "64-multiple sizes must end exactly on the guard page")
            }

            // Data is zeroed and writable up to the last byte.
            let bytes = array.dataPointer.bindMemory(to: UInt8.self, capacity: dataBytes)
            XCTAssertEqual(bytes[0], 0)
            XCTAssertEqual(bytes[dataBytes - 1], 0)
            bytes[dataBytes - 1] = 0x7F
            XCTAssertEqual(bytes[dataBytes - 1], 0x7F)

            // The next page is mapped with no access at all.
            XCTAssertEqual(protection(at: guardStart), VM_PROT_NONE, "\(shape)")
            XCTAssertNotEqual(protection(at: guardStart - 1) & VM_PROT_READ, 0)
        }
    }

    func testDefaultAllocationKeepsZeroedSlack() throws {
        let array = try KokoroAneArrays.makeArray(shape: [1, 4], dataType: .float16, allocation: .tailSlack)
        let bytes = array.dataPointer.bindMemory(to: UInt8.self, capacity: 8 + KokoroAneArrays.tailSlackBytes)
        let slack = UnsafeBufferPointer(start: bytes + 8, count: KokoroAneArrays.tailSlackBytes)
        XCTAssertTrue(slack.allSatisfy { $0 == 0 })
    }

    /// Protection of the VM region holding `address`.
    private func protection(at address: Int) -> vm_prot_t {
        var regionAddress = vm_address_t(address)
        var size: vm_size_t = 0
        var info = vm_region_basic_info_data_64_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_region_basic_info_data_64_t>.size / MemoryLayout<integer_t>.size)
        var object: mach_port_t = 0
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                vm_region_64(mach_task_self_, &regionAddress, &size, VM_REGION_BASIC_INFO_64, $0, &count, &object)
            }
        }
        XCTAssertEqual(kr, KERN_SUCCESS)
        XCTAssertLessThanOrEqual(Int(regionAddress), address, "address must be inside the returned region")
        return info.protection
    }
}
