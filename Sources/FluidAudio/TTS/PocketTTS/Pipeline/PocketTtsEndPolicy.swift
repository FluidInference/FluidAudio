import Foundation

/// Decides when a streamed text chunk ends.
///
/// After each frame the streaming generation loop gives the policy the frame's audio and the step's EOS logit; once it
/// answers `true` the loop makes no more frames for the chunk. Pass a maker to
/// `synthesizeStreaming(text:voiceData:endPolicy:)` to replace the default, `PocketTtsEosEnd`.
///
/// With some packs and cloned voices the EOS logit crosses the threshold while the voice still speaks (a rise over the
/// first frames of a short text, one-step jumps inside a longer one), so a caller may want to look at the audio too.
/// The `.aneState` placement, the opt-in cross-engine pipeline and `PocketTtsSession` keep the default rule.
public protocol PocketTtsEndPolicy {
    /// The frame of `step` (`samples`) was made; `eosLogit` is the step's EOS logit. Returns whether the chunk ended.
    mutating func ended(afterFrame samples: [Float], step: Int, eosLogit: Float) -> Bool
}

/// Makes the end policy of one chunk from its normalized text and the frames the default rule makes after EOS.
public typealias PocketTtsEndPolicyMaker =
    @Sendable (_ chunkText: String, _ framesAfterEos: Int) -> any PocketTtsEndPolicy

/// The default end: the chunk ends `framesAfterEos` frames after the first step at or past
/// `PocketTtsConstants.minFramesBeforeEos` whose EOS logit is above `PocketTtsConstants.eosThreshold`.
public struct PocketTtsEosEnd: PocketTtsEndPolicy, Sendable {
    public let framesAfterEos: Int
    private var eosStep: Int?

    public init(framesAfterEos: Int) {
        self.framesAfterEos = framesAfterEos
    }

    public mutating func ended(afterFrame samples: [Float], step: Int, eosLogit: Float) -> Bool {
        if eosStep == nil, step >= PocketTtsConstants.minFramesBeforeEos, eosLogit > PocketTtsConstants.eosThreshold {
            eosStep = step
        }
        guard let eosStep else { return false }
        return step + 1 >= eosStep + framesAfterEos
    }
}
