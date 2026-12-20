import Foundation

/// Reuses decoded windows across repeated `CoherePipeline.transcribeLong` calls on one growing recording.
///
/// A dictation app can decode the recording's full 35 s windows while the user is still talking and
/// pass the same context to each call, so the call at Stop decodes only the windows it has not seen.
/// A window whose audio, start and decoding settings are byte-identical to one decoded earlier through
/// the context, with the same loaded models, returns that earlier result instead of running the
/// encoder, decoder and word timestamp heads again. It adds nothing to `encoderSeconds`,
/// `decoderSeconds` or `alignmentSeconds`, and still counts in `cappedWindows`. Window selection and
/// stitching run over the whole recording on every call.
///
/// Create one context per recording and drop it when the recording ends. The context keeps at most
/// `maximumEntries` windows, clamped to 1...32, each with its audio (2.24 MB for a full 35 s window)
/// for exact matching.
@available(macOS 14, iOS 17, *)
public final class CohereWindowReuseContext: Sendable {
    /// Window lookups since the context was created.
    public struct Statistics: Sendable, Equatable {
        /// Lookups answered from an earlier decode.
        public let hits: Int
        /// Lookups that ran inference.
        public let misses: Int
        /// Windows currently kept.
        public let entries: Int
        /// Bytes of audio kept for exact matching.
        public let pcmBytes: Int
    }

    let cache: CohereWindowReuseCache

    public init(maximumEntries: Int = 16) {
        cache = CohereWindowReuseCache(maximumEntries: maximumEntries)
    }

    public func statistics() async -> Statistics {
        await cache.statistics()
    }
}

/// Exact `transcribeLong` windows decoded for one recording.
@available(macOS 14, iOS 17, *)
internal actor CohereWindowReuseCache {
    internal struct Key: Hashable, Sendable {
        /// The loaded models a window runs through, so a context passed to another model set
        /// never matches.
        let encoder: ObjectIdentifier
        let decoder: ObjectIdentifier
        let crossKV: ObjectIdentifier?
        let alignmentHead: ObjectIdentifier?
        let model: CohereAsrConfig.Model
        let pcm: Data
        /// Window start in samples: word times carry the window's offset.
        let start: Int
        let settings: CoherePipeline.WindowSettings
        let mel: CohereMelSpectrogram.Config

        init(
            models: CoherePipeline.LoadedModels, samples: [Float], start: Int,
            settings: CoherePipeline.WindowSettings, mel: CohereMelSpectrogram.Config
        ) {
            encoder = ObjectIdentifier(models.encoder)
            decoder = ObjectIdentifier(models.decoder)
            crossKV = models.crossKV.map(ObjectIdentifier.init)
            alignmentHead = models.alignment.map { ObjectIdentifier($0.head) }
            model = models.model
            pcm = samples.withUnsafeBytes { Data($0) }
            self.start = start
            self.settings = settings
            self.mel = mel
        }
    }

    private let maximumEntries: Int
    private var values: [Key: CoherePipeline.WindowOutput] = [:]
    private var recency: [Key] = []
    private var hits = 0
    private var misses = 0

    init(maximumEntries: Int) { self.maximumEntries = max(1, min(32, maximumEntries)) }

    func output(for key: Key) -> CoherePipeline.WindowOutput? {
        guard let output = values[key] else {
            misses += 1
            return nil
        }
        hits += 1
        recency.removeAll { $0 == key }
        recency.append(key)
        return output
    }

    func store(_ output: CoherePipeline.WindowOutput, for key: Key) {
        values[key] = output
        recency.removeAll { $0 == key }
        recency.append(key)
        while recency.count > maximumEntries {
            let retired = recency.removeFirst()
            values.removeValue(forKey: retired)
        }
    }

    func statistics() -> CohereWindowReuseContext.Statistics {
        .init(hits: hits, misses: misses, entries: values.count, pcmBytes: values.keys.reduce(0) { $0 + $1.pcm.count })
    }
}
