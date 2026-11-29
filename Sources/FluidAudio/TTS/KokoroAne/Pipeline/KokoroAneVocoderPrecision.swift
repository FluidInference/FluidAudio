#if TTS
@preconcurrency import CoreML
import Foundation

/// Compute precision of the Vocoder stage: the legacy chain's, and the ANE-v3 base chain's, which
/// serves every pass above the decoder buckets (a single sentence over 200 frames, or any pass on a
/// Metal-free routing without the folded generator packages).
public enum KokoroAneVocoderPrecision: String, CaseIterable, Sendable {
    /// Decide per pass (the default). Where the Vocoder's route runs it on the Core ML CPU path
    /// (`.cpuOnly`, `.cpuAndNeuralEngine`), a pass of ``float32Frames`` acoustic frames or more runs
    /// `KokoroVocoder_v2` (fp32) and a shorter pass `KokoroVocoder` (fp16); where the route reaches the
    /// GPU every pass runs the fp16 Vocoder. See ``resolved(vocoderUnits:acousticFrames:)``.
    case automatic
    /// `KokoroVocoder` (fp16 compute) on every pass and route: opts out of the CPU-path fp32 passes.
    case float16
    /// `KokoroVocoder_v2` (fp32 compute, same I/O and size) on every pass and route. On the Core ML CPU
    /// path of SME chips (A19 Pro, A20, M5) the fp16 Vocoder corrupts the first ~1 s of long passes
    /// (robotic onset, #1135; -5 dB and a start-of-file burst from ~780 acoustic frames); fp32 fixes
    /// it at about 2x the Vocoder time.
    case float32

    /// Acoustic frames (`T_a`, the sum of the predicted durations) from which `.automatic` runs the fp32
    /// Vocoder on the CPU path.
    ///
    /// Measured on an M5 Pro / macOS 27.0 against PyTorch, legacy chain, 36 lengths with the token count
    /// and the speed varied independently (the defect follows the frame count alone: 324 tokens are clean
    /// at 540 frames, 151 tokens fail at 847): the opening is clean up to ~620 frames, corrupt
    /// intermittently and mildly between ~680 and ~770 (content dependent: 766 clean, 769 corrupt),
    /// consistently from ~780 (-5 dB, partly unvoiced, a burst at the start of the file) and severely
    /// from 900. 640 sits below the intermittent band, so every pass that could be corrupted runs fp32
    /// and passes up to 16 s keep the fp16 speed (the Vocoder stage is about 2x slower in fp32).
    public static let float32Frames = 640

    /// Whether `vocoderUnits` runs the flexible fp16 Vocoder on the Core ML CPU path: `.cpuOnly`, and
    /// `.cpuAndNeuralEngine`, where Core ML never places the flexible-shape graph on the Neural Engine
    /// (bit for bit the `.cpuOnly` output on an M5 Pro / macOS 27). The compute plan at the bundle's default
    /// shape still prefers the ANE for 648 of 654 ops, so it cannot tell; the route alone decides here.
    static func runsOnCpuPath(_ vocoderUnits: MLComputeUnits) -> Bool {
        switch vocoderUnits {
        case .cpuAndGPU, .all: return false
        case .cpuOnly, .cpuAndNeuralEngine: return true
        @unknown default: return true
        }
    }

    /// The precision a pass of `acousticFrames` runs with on `vocoderUnits`: an explicit choice as is;
    /// `.automatic` is `.float32` on the CPU path from ``float32Frames`` frames and `.float16` otherwise.
    /// Never `.automatic`.
    func resolved(vocoderUnits: MLComputeUnits, acousticFrames: Int) -> KokoroAneVocoderPrecision {
        guard self == .automatic else { return self }
        return Self.runsOnCpuPath(vocoderUnits) && acousticFrames >= Self.float32Frames ? .float32 : .float16
    }

    /// The Vocoder loaded with the chain: fp32 for `.float32`, otherwise fp16, which `.float16` runs on
    /// every pass and `.automatic` below ``float32Frames``.
    var preloaded: KokoroAneVocoderPrecision { self == .float32 ? .float32 : .float16 }

    /// True when a pass on `vocoderUnits` can run the fp32 Vocoder: `.float32`, or `.automatic` on the CPU
    /// path. The store fetches the bundle at load whenever this holds.
    func mayRunFloat32(vocoderUnits: MLComputeUnits) -> Bool {
        self == .float32 || (self == .automatic && Self.runsOnCpuPath(vocoderUnits))
    }

    /// True when the fp32 Vocoder is loaded on demand, by the first pass of ``float32Frames`` frames or
    /// more, next to the preloaded fp16 one: `.automatic` on the CPU path. A deployment that never makes
    /// such a pass never pays its footprint (~47 MB on disk); the pass that does pays the load once.
    func loadsFloat32OnDemand(vocoderUnits: MLComputeUnits) -> Bool {
        self == .automatic && Self.runsOnCpuPath(vocoderUnits)
    }

    /// Compiled bundle of this precision: `KokoroVocoder_v2.mlmodelc` for `.float32`, `KokoroVocoder.mlmodelc`
    /// for `.float16`. For `.automatic` the bundle loaded with the chain (``preloaded``); a pass runs
    /// `resolved(...).bundleName`.
    var bundleName: String {
        preloaded == .float32 ? ModelNames.KokoroAne.vocoderFloat32 : ModelNames.KokoroAne.vocoder
    }

    /// One line for the load log: the policy on this route, its bundle(s) and why.
    func loadDescription(vocoderUnits: MLComputeUnits) -> String {
        let route = Self.label(vocoderUnits)
        switch self {
        case .automatic where Self.runsOnCpuPath(vocoderUnits):
            return
                "Vocoder precision automatic: float16 (\(ModelNames.KokoroAne.vocoder)) below \(Self.float32Frames) "
                + "acoustic frames, float32 (\(ModelNames.KokoroAne.vocoderFloat32)) from there on, per pass: "
                + "the Vocoder's \(route) route runs the flexible fp16 graph on the Core ML CPU path, "
                + "which corrupts the opening of long passes (#1135)"
        case .automatic:
            return
                "Vocoder precision automatic -> float16 (\(ModelNames.KokoroAne.vocoder)): "
                + "the Vocoder's \(route) route reaches the GPU"
        case .float16, .float32:
            return "Vocoder precision \(rawValue) (\(bundleName)): requested by the caller"
        }
    }

    /// Stable log label for a routing (the raw value is an opaque integer).
    private static func label(_ units: MLComputeUnits) -> String {
        switch units {
        case .cpuOnly: return "cpuOnly"
        case .cpuAndGPU: return "cpuAndGPU"
        case .cpuAndNeuralEngine: return "cpuAndNeuralEngine"
        case .all: return "all"
        @unknown default: return "unknown(\(units.rawValue))"
        }
    }
}
#endif
