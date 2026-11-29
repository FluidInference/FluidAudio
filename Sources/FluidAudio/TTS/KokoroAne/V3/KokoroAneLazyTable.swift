#if TTS
import Foundation
import os

/// Values loaded on first use, one load per key, for the ANE-v3 decoder buckets.
///
/// The first caller for a key starts its load in a detached task; every caller for that key, the first
/// included, awaits the same task, so concurrent requests never load a bucket twice. Loads run one at a
/// time, in the order they were asked for, so a prewarm or a burst of requests never compiles several
/// Core ML bundles at once. A load that throws is remembered for the table's life: later callers get the
/// same error at once, without loading again (``hasFailed(_:)``). Nothing is held under the lock but the
/// table itself; the loads run outside it, off the caller's executor.
///
/// A caller cancelled while it waits keeps waiting: the load belongs to every caller, so one request's
/// cancellation does not abandon it, and the cancelled request sees its cancellation at its next check.
final class KokoroAneLazyTable<Key: Hashable & Sendable, Value: Sendable>: Sendable {
    private enum Entry {
        case loading(Task<Value, Error>)
        case loaded(Value)
        case failed(Error)
    }

    private struct State {
        var entries: [Key: Entry] = [:]
        /// The last load started, which the next one waits for.
        var queue: Task<Void, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    init() {}

    /// Keys whose value is loaded, in no particular order.
    var loadedKeys: [Key] {
        state.withLock { state in
            state.entries.compactMap { key, entry in
                if case .loaded = entry { return key }
                return nil
            }
        }
    }

    /// The key's value is loaded.
    func isLoaded(_ key: Key) -> Bool {
        state.withLock { state in
            if case .loaded = state.entries[key] { return true }
            return false
        }
    }

    /// The key's load threw; ``value(for:load:)`` rethrows without loading again.
    func hasFailed(_ key: Key) -> Bool {
        state.withLock { state in
            if case .failed = state.entries[key] { return true }
            return false
        }
    }

    /// The key's load is in flight.
    func isLoading(_ key: Key) -> Bool {
        state.withLock { state in
            if case .loading = state.entries[key] { return true }
            return false
        }
    }

    /// The value for `key`: loaded already, loading (awaited), or loaded now with `load`, after every
    /// load started before it. Throws what `load` threw, this time and every later time.
    func value(for key: Key, load: @escaping @Sendable () async throws -> Value) async throws -> Value {
        let entry: Entry = state.withLock { state in
            if let existing = state.entries[key] { return existing }
            let previous = state.queue
            let task = Task.detached(priority: .userInitiated) { () throws -> Value in
                if let previous { await previous.value }
                return try await load()
            }
            state.entries[key] = .loading(task)
            state.queue = Task.detached { _ = await task.result }
            return .loading(task)
        }
        switch entry {
        case .loaded(let value):
            return value
        case .failed(let error):
            throw error
        case .loading(let task):
            let result = await task.result
            state.withLock { state in
                // The first waiter back records the outcome; later ones find it recorded.
                guard case .loading = state.entries[key] else { return }
                switch result {
                case .success(let value): state.entries[key] = .loaded(value)
                case .failure(let error): state.entries[key] = .failed(error)
                }
            }
            return try result.get()
        }
    }
}
#endif
