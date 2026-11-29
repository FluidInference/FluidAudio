#if TTS
import Accelerate
@preconcurrency import CoreML
import Foundation

/// MLMultiArray builders + fp16 ↔ fp32 conversions used by the chain.
enum KokoroAneArrays {

    // MARK: - vImage helpers

    private static func convertF32toF16(
        src: UnsafePointer<Float>, dst: UnsafeMutablePointer<UInt16>, count: Int
    ) {
        var srcBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: src), height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride)
        var dstBuf = vImage_Buffer(
            data: dst, height: 1, width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<UInt16>.stride)
        vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
    }

    private static func convertF16toF32(
        src: UnsafePointer<UInt16>, dst: UnsafeMutablePointer<Float>, count: Int
    ) {
        var srcBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: src), height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<UInt16>.stride)
        var dstBuf = vImage_Buffer(
            data: dst, height: 1, width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride)
        vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
    }

    /// Element-wise NSNumber-bridged copy. Slow path — used only when the
    /// source MLMultiArray has an unexpected dtype (not fp16/fp32).
    private static func genericCopy(_ source: MLMultiArray, into dst: MLMultiArray, count: Int) {
        for i in 0..<count {
            dst[i] = NSNumber(value: source[i].floatValue)
        }
    }

    /// True when logical linear indexing matches the raw `dataPointer`
    /// layout. CoreML may return strided outputs; raw pointer copies are only
    /// valid for compact row-major arrays.
    private static func isContiguous(_ array: MLMultiArray) -> Bool {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count == strides.count else { return false }

        var expectedStride = 1
        for (dimension, stride) in zip(shape.reversed(), strides.reversed()) {
            if dimension > 1, stride != expectedStride {
                return false
            }
            expectedStride *= max(dimension, 1)
        }
        return true
    }

    // MARK: - Allocation

    /// Zeroed bytes kept past the end of every input buffer.
    ///
    /// On OS 27, BNNS kernels that CoreML runs for CPU-routed ops read a few
    /// bytes past the end of their input. `MLMultiArray(shape:dataType:)` puts
    /// large buffers on page boundaries, so when the byte size is a whole
    /// number of pages the overread lands on an unmapped page and the process
    /// segfaults in libBNNS. Vocoder `x_source_0` ([1, 256, 20·T] fp16) hits
    /// this at T = 416, 440, … 584; 16 bytes of slack already avoids it, and a
    /// full page covers any vector-width overread.
    static let tailSlackBytes = 16_384

    /// How chain inputs are allocated.
    ///
    /// - `tailSlack` (default): ``tailSlackBytes`` of zeroed slack past the end.
    /// - `guardPage`: diagnostic. The data ends flush against a `PROT_NONE`
    ///   page, so any read past the end faults on the first prediction that
    ///   does it, at every length, instead of only when heap layout happens to
    ///   leave the next page unmapped (#889: ~54 min into a session). The start
    ///   is 64-byte aligned, so the end is exactly flush when the byte count is
    ///   a multiple of 64 (true for the Vocoder's `x_source_0`, 10,240·T bytes)
    ///   and within 63 bytes otherwise.
    /// - `exact`: diagnostic. No slack, plain heap allocation: the pre-#950
    ///   behaviour, for A/B soaks.
    ///
    /// Set with the `FLUIDAUDIO_KOKORO_INPUT_ALLOCATION` environment variable
    /// (`slack`, `guard`, `exact`), read once per process.
    enum InputAllocation: String, Sendable {
        case tailSlack = "slack"
        case guardPage = "guard"
        case exact = "exact"

        static let environmentKey = "FLUIDAUDIO_KOKORO_INPUT_ALLOCATION"

        static let current: InputAllocation = {
            guard let raw = ProcessInfo.processInfo.environment[environmentKey] else { return .tailSlack }
            return InputAllocation(rawValue: raw.lowercased()) ?? .tailSlack
        }()
    }

    /// Row-major MLMultiArray whose backing store carries ``tailSlackBytes``
    /// of zeroed slack (or follows `allocation`). Contents start zeroed.
    static func makeArray(
        shape: [Int], dataType: MLMultiArrayDataType, allocation: InputAllocation = .current
    ) throws -> MLMultiArray {
        let elementSize: Int
        switch dataType {
        case .float16: elementSize = 2
        case .float32, .int32: elementSize = 4
        case .double: elementSize = 8
        default:
            return try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: dataType)
        }
        let dataBytes = shape.reduce(1, *) * elementSize
        var strides = [Int](repeating: 1, count: shape.count)
        for i in stride(from: shape.count - 2, through: 0, by: -1) {
            strides[i] = strides[i + 1] * shape[i + 1]
        }

        let buffer: UnsafeMutableRawPointer
        let deallocator: (UnsafeMutableRawPointer) -> Void
        switch allocation {
        case .tailSlack, .exact:
            let byteCount = max(dataBytes + (allocation == .tailSlack ? tailSlackBytes : 0), 1)
            buffer = UnsafeMutableRawPointer.allocate(byteCount: byteCount, alignment: 64)
            buffer.initializeMemory(as: UInt8.self, repeating: 0, count: byteCount)
            deallocator = { $0.deallocate() }
        case .guardPage:
            let page = Int(getpagesize())
            let dataPages = max((dataBytes + page - 1) / page, 1)
            let mappedBytes = (dataPages + 1) * page
            guard let base = mmap(nil, mappedBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
                base != MAP_FAILED
            else {
                throw KokoroAneError.inputProcessingFailed("guard-page mmap of \(mappedBytes) bytes failed")
            }
            let guardStart = base + dataPages * page
            guard mprotect(guardStart, page, PROT_NONE) == 0 else {
                munmap(base, mappedBytes)
                throw KokoroAneError.inputProcessingFailed("guard-page mprotect failed")
            }
            // Anonymous pages are already zeroed. `base` is page-aligned, so rounding the
            // offset down to 64 bytes keeps the start 64-byte aligned.
            buffer = base + ((dataPages * page - dataBytes) & ~63)
            deallocator = { _ in munmap(base, mappedBytes) }
        }
        let array = try MLMultiArray(
            dataPointer: buffer,
            shape: shape.map { NSNumber(value: $0) },
            dataType: dataType,
            strides: strides.map { NSNumber(value: $0) },
            deallocator: deallocator)
        if allocation != .exact { markOverreadSafe(array) }
        return array
    }

    // MARK: - Overread-safety tag

    /// Its address is the associated-object key: stable for the process, with no mutable state.
    private final class OverreadSafeKey: Sendable {
        static let shared = OverreadSafeKey()
    }

    private static var overreadSafeKey: UnsafeRawPointer {
        UnsafeRawPointer(Unmanaged.passUnretained(OverreadSafeKey.shared).toOpaque())
    }

    private static func markOverreadSafe(_ array: MLMultiArray) {
        objc_setAssociatedObject(array, overreadSafeKey, true, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }

    /// True when `array` came from ``makeArray(shape:dataType:allocation:)``
    /// with slack or a guard page, so a BNNS overread past its end is
    /// harmless (slack) or caught at once (guard).
    static func isOverreadSafe(_ array: MLMultiArray) -> Bool {
        (objc_getAssociatedObject(array, overreadSafeKey) as? Bool) == true
    }

    /// Debug check run before every chain prediction: each input must be
    /// built by ``makeArray(shape:dataType:allocation:)``. A model output fed
    /// straight into the next stage, or a plain `MLMultiArray(shape:)`, would
    /// bring back the OS 27 libBNNS overread crash (#889, #950) or its NaN
    /// variant (#1037, where the v3 builders dropped the slack).
    static func assertOverreadSafe(_ inputs: [String: MLMultiArray], stage: String) {
        #if DEBUG
        guard InputAllocation.current != .exact else { return }
        for (name, array) in inputs where !isOverreadSafe(array) {
            assertionFailure(
                "Kokoro ANE \(stage) input '\(name)' was not built by KokoroAneArrays.makeArray; "
                    + "an unpadded input can segfault in libBNNS on OS 27 (#889)")
        }
        #endif
    }

    // MARK: - Float16 (UInt16-backed) builders

    /// Build a Float16 MLMultiArray and fill it from a Float32 source.
    static func float16Array(shape: [Int], from source: [Float]) throws -> MLMultiArray {
        let total = shape.reduce(1, *)
        precondition(
            source.count == total,
            "float16Array: shape \(shape) (\(total)) ≠ source.count \(source.count)")
        let arr = try makeArray(shape: shape, dataType: .float16)
        let dst = arr.dataPointer.bindMemory(to: UInt16.self, capacity: total)
        source.withUnsafeBufferPointer { srcBuf in
            convertF32toF16(src: srcBuf.baseAddress!, dst: dst, count: total)
        }
        return arr
    }

    /// Build a Float16 MLMultiArray, copying from a Float16-backed source array.
    static func float16Array(shape: [Int], from source: MLMultiArray) throws -> MLMultiArray {
        let total = shape.reduce(1, *)
        let dst = try makeArray(shape: shape, dataType: .float16)
        precondition(
            source.count == total,
            "float16Array(from MLMultiArray): source has \(source.count) elements, shape implies \(total)")
        if isContiguous(source), isContiguous(dst) {
            if source.dataType == .float16 {
                memcpy(dst.dataPointer, source.dataPointer, total * MemoryLayout<UInt16>.size)
                return dst
            }
            if source.dataType == .float32 {
                let f32 = source.dataPointer.bindMemory(to: Float.self, capacity: total)
                let dstU16 = dst.dataPointer.bindMemory(to: UInt16.self, capacity: total)
                convertF32toF16(src: f32, dst: dstU16, count: total)
                return dst
            }
        }
        genericCopy(source, into: dst, count: total)
        return dst
    }

    // MARK: - Float32 builders

    static func float32Array(shape: [Int], from source: [Float]) throws -> MLMultiArray {
        let total = shape.reduce(1, *)
        precondition(
            source.count == total,
            "float32Array: shape \(shape) (\(total)) ≠ source.count \(source.count)")
        let arr = try makeArray(shape: shape, dataType: .float32)
        let dst = arr.dataPointer.bindMemory(to: Float.self, capacity: total)
        source.withUnsafeBufferPointer { src in
            dst.update(from: src.baseAddress!, count: total)
        }
        return arr
    }

    /// Build a Float32 MLMultiArray from a Float16-backed source.
    static func float32Array(shape: [Int], from source: MLMultiArray) throws -> MLMultiArray {
        let total = shape.reduce(1, *)
        let dst = try makeArray(shape: shape, dataType: .float32)
        precondition(
            source.count == total,
            "float32Array(from MLMultiArray): source has \(source.count) elements, shape implies \(total)")
        if isContiguous(source), isContiguous(dst) {
            if source.dataType == .float32 {
                memcpy(dst.dataPointer, source.dataPointer, total * MemoryLayout<Float>.size)
                return dst
            }
            if source.dataType == .float16 {
                let srcU16 = source.dataPointer.bindMemory(to: UInt16.self, capacity: total)
                let dstF = dst.dataPointer.bindMemory(to: Float.self, capacity: total)
                convertF16toF32(src: srcU16, dst: dstF, count: total)
                return dst
            }
        }
        genericCopy(source, into: dst, count: total)
        return dst
    }

    // MARK: - Int32 builders

    static func int32Array(shape: [Int], from source: [Int32]) throws -> MLMultiArray {
        let total = shape.reduce(1, *)
        precondition(
            source.count == total,
            "int32Array: shape \(shape) (\(total)) ≠ source.count \(source.count)")
        let arr = try makeArray(shape: shape, dataType: .int32)
        let dst = arr.dataPointer.bindMemory(to: Int32.self, capacity: total)
        source.withUnsafeBufferPointer { src in
            dst.update(from: src.baseAddress!, count: total)
        }
        return arr
    }

    /// Pad-of-ones int32 attention mask of shape `[1, T_enc]`.
    static func attentionMask(length: Int) throws -> MLMultiArray {
        return try int32Array(shape: [1, length], from: [Int32](repeating: 1, count: length))
    }

    // MARK: - Output extraction

    /// Read a Float32 MLMultiArray output into a Swift `[Float]` (flat).
    static func readFloats(_ arr: MLMultiArray) -> [Float] {
        let count = arr.count
        if isContiguous(arr) {
            if arr.dataType == .float32 {
                let p = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
                return Array(UnsafeBufferPointer(start: p, count: count))
            }
            if arr.dataType == .float16 {
                let p = arr.dataPointer.bindMemory(to: UInt16.self, capacity: count)
                var out = [Float](repeating: 0, count: count)
                out.withUnsafeMutableBufferPointer { outBuf in
                    convertF16toF32(src: p, dst: outBuf.baseAddress!, count: count)
                }
                return out
            }
        }
        return (0..<arr.count).map { Float(truncating: arr[$0]) }
    }
}
#endif
