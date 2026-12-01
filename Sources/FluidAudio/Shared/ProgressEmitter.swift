import Foundation

actor ProgressEmitter {
    private var continuation: AsyncThrowingStream<Double, Error>.Continuation?
    private var streamStorage: AsyncThrowingStream<Double, Error>?
    private var isClaimed = false

    func ensureSession() -> AsyncThrowingStream<Double, Error> {
        if let stream = streamStorage { return stream }
        let (stream, continuation) = AsyncThrowingStream<Double, Error>.makeStream()
        streamStorage = stream
        self.continuation = continuation
        continuation.yield(0.0)
        return stream
    }

    func claimSession() -> Bool {
        guard !isClaimed else { return false }
        _ = ensureSession()
        isClaimed = true
        return true
    }

    func report(progress: Double) {
        let clamped = min(max(progress, 0.0), 1.0)
        continuation?.yield(clamped)
    }

    func finishSession() {
        continuation?.yield(1.0)
        continuation?.finish()
        reset()
    }

    func failSession(_ error: Error) {
        continuation?.finish(throwing: error)
        reset()
    }

    private func reset() {
        continuation = nil
        streamStorage = nil
        isClaimed = false
    }
}
