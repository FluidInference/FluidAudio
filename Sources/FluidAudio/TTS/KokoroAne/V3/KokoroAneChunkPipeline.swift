#if TTS
import Foundation

/// Runs the chunks of one request through two stages with two chunks in flight: while chunk k
/// decodes, chunk k+1 encodes as a child task of the same call, so the next chunk's Albert,
/// PostAlbert, alignment and Prosody run while the Neural Engine holds chunk k's generator.
///
/// Results are delivered in order, each as soon as its decode finishes. At most one encode and
/// one decode run at a time. Cancelling the calling task cancels both: the chunk in flight stops
/// at its next stage boundary and nothing further is delivered. An error from chunk k's decode
/// cancels chunk k+1's encode and is thrown; an error from chunk k+1's encode is thrown only after
/// chunk k has been delivered, so no finished chunk is lost.
enum KokoroAneChunkPipeline {

    /// Runs on the caller's isolation (an actor's, typically), so `decode` and `deliver` are the
    /// caller's own closures; `encode` runs in a child task and must be `@Sendable`. `Output` is
    /// `Sendable` because Swift 6.0 and 6.1 treat the nonisolated async `decode` as leaving the
    /// caller's isolation, so its result crosses back (6.4 no longer requires this).
    ///
    /// - Parameters:
    ///   - chunks: The request's chunks, in order.
    ///   - encode: Stage 1 of one chunk; runs for chunk k+1 while chunk k decodes.
    ///   - decode: Stage 2 of one chunk, given its index, the chunk and its encode.
    ///   - deliver: Called on the calling task with each chunk's index and output, in order.
    static func run<Chunk: Sendable, Encoded: Sendable, Output: Sendable>(
        _ chunks: [Chunk],
        encode: @escaping @Sendable (Chunk) async throws -> Encoded,
        decode: (Int, Chunk, Encoded) async throws -> Output,
        deliver: (Int, Output) -> Void,
        isolation: isolated (any Actor)? = #isolation
    ) async throws {
        guard let first = chunks.first else { return }
        var encoded = try await encode(first)
        for index in chunks.indices {
            try Task.checkCancellation()
            let upcoming = index + 1 < chunks.count ? chunks[index + 1] : nil
            async let next = encodeNext(upcoming, encode)
            let output = try await decode(index, chunks[index], encoded)
            deliver(index, output)
            guard let following = try await next else { return }
            encoded = following
        }
    }

    private static func encodeNext<Chunk: Sendable, Encoded: Sendable>(
        _ chunk: Chunk?, _ encode: @Sendable (Chunk) async throws -> Encoded
    ) async throws -> Encoded? {
        guard let chunk else { return nil }
        return try await encode(chunk)
    }
}
#endif
