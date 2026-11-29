#if TTS
import Foundation

/// Startup work ``KokoroAneManager/initialize(preloadVoices:prewarm:)`` can do
/// beyond loading the models, so the first request does not pay for it.
/// Both options apply to ``KokoroAneVersion/v3``; the legacy runtime loads
/// everything up front and ignores them.
public struct KokoroAnePrewarm: OptionSet, Sendable {
    public let rawValue: UInt8

    public init(rawValue: UInt8) {
        self.rawValue = rawValue
    }

    /// One discarded prediction through each Core ML stage the routing serves,
    /// at the shapes the static buckets produce (`Albert_32`/`Albert_64`,
    /// PostAlbert, Prosody, then `Decoder_120`/`Decoder_200` and the
    /// SourceGenerator on a GPU routing, the decoders and the folded ANE
    /// generator on a Metal-free routing with its packages, or Noise/Vocoder/Tail
    /// on one without). Pays the first-call costs (ANE program load and shape
    /// specialization, Metal shader compilation) inside `initialize`.
    public static let stages = KokoroAnePrewarm(rawValue: 1 << 0)

    /// Load the flexible base Albert, which only inputs above 64 tokens use, in
    /// the background instead of on the first such request (~410 ms on an M5
    /// Pro), and install it when the load completes. The text API packs
    /// sentences onto the static buckets and only needs it for a sentence longer
    /// than 62 phonemes, which it renders whole.
    public static let baseAlbert = KokoroAnePrewarm(rawValue: 1 << 1)

    /// Both.
    public static let all: KokoroAnePrewarm = [.stages, .baseAlbert]
}
#endif
