"""Reproduce FluidAudio #1194 with the original NeMo model on CPU.

Use Python 3.12 with nemo_toolkit[asr]==3.0.0 and soundfile. Pass the public
VoxPopuli WAV from issue #1194 and the original parakeet-unified-en-0.6b.nemo
checkpoint. Optionally supply FluidAudio's decoded encoder frames as a
headerless, row-major, little-endian float32 matrix with 1024 columns.

Audio recipe: https://github.com/FluidInference/FluidAudio/issues/1194#issuecomment-7722245168
Model: https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/fe53cd885760c96b6a5f51a0bfd362cb4584a98b
Run: python compare_streaming_onsets.py parakeet-unified-en-0.6b.nemo vox.wav
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from nemo.collections.asr.models import EncDecRNNTBPEModel
from nemo.collections.asr.parts.utils.streaming_utils import ContextSize, StreamingBatchedAudioBuffer

FRAME_SAMPLES = 1280
CHUNK = 7
STREAM_CONTEXT = [70, CHUNK, 7]
ONSET_WINDOWS = [(1008, 1071), (1731, 1800)]
MODEL_SHA256 = "ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b"
WAV_SHA256 = "894754cb6ce53cf238865f043361d8a0f73f16a7d395b77cfd6f4bf44f940d5d"


def verify(path, expected):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name}: expected SHA-256 {expected}, got {digest}")


def stream_encoder(model, waveform):
    # StreamingBatchedAudioBuffer is the buffer used by NeMo's streaming RNNT example.
    context = ContextSize(*(size * FRAME_SAMPLES for size in STREAM_CONTEXT))
    buffer = StreamingBatchedAudioBuffer(1, context, torch.float32, "cpu")
    outputs = []
    position = 0
    while position < waveform.shape[1]:
        size = context.chunk if position else context.chunk + context.right
        end = min(position + size, waveform.shape[1])
        last = end == waveform.shape[1]
        buffer.add_audio_batch_(
            waveform[:, position:end], torch.tensor([end - position]), last, torch.tensor([last])
        )
        encoded, lengths = model(input_signal=buffer.samples, input_signal_length=buffer.context_size_batch.total())
        frames = buffer.context_size.subsample(FRAME_SAMPLES)
        count = int(lengths[0]) - frames.left if last else frames.chunk
        outputs.append(encoded[0, :, frames.left : frames.left + count].T.contiguous())
        position = end
    return torch.cat(outputs)


def decode(model, frames):
    state = None
    events = []
    computer = model.decoding.decoding.decoding_computer
    for chunk in frames.split(CHUNK):
        result, state = computer(
            x=chunk[None].contiguous(), out_len=torch.tensor([len(chunk)]), prev_batched_state=state
        )
        size = int(result.current_lengths[0])
        events.extend(zip(result.timestamps[0, :size].tolist(), result.transcript[0, :size].tolist()))
    return events


def replay(model, encoder, prefix):
    # A blank advances the encoder clock without consuming a predictor label.
    blank = model.decoder.blank_idx
    output, state = model.decoder.predict(torch.tensor([[blank] + prefix]), None, add_sos=False)
    prediction = model.joint.pred(output[0, -1])
    events = []
    initial_log_probs = model.joint.joint_net(encoder + prediction).log_softmax(-1)
    for frame_index, acoustic in enumerate(encoder):
        for _ in range(model.cfg.decoding.greedy.max_symbols):
            token = int(model.joint.joint_net(acoustic + prediction).argmax())
            if token == blank:
                break
            events.append((frame_index, token))
            output, state = model.decoder.predict(torch.tensor([[token]]), state, add_sos=False)
            prediction = model.joint.pred(output[0, -1])
    return events, initial_log_probs


def transcript_score(model, encoder, history, labels):
    """Sum every RNNT alignment for these labels on these frames in log space."""
    inp = torch.tensor([[model.decoder.blank_idx] + history + labels])
    predictors, _ = model.decoder.predict(inp, None, add_sos=False)
    predictors = model.joint.pred(predictors[0, len(history) :])
    log_probs = model.joint.joint_net(encoder[:, None] + predictors[None, :]).log_softmax(-1)
    nonblanks = log_probs[:, range(len(labels)), labels].numpy()
    blanks = log_probs[:, :, model.decoder.blank_idx].numpy()
    scores = np.full(len(labels) + 1, -np.inf)
    scores[0] = 0.0
    for emit, advance in zip(nonblanks, blanks):
        for u in range(len(labels)):
            scores[u + 1] = np.logaddexp(scores[u + 1], scores[u] + emit[u])
        scores += advance
    return scores[-1]


def describe(model, frames, tag):
    events = decode(model, frames)
    print(f"{tag}: {len(frames)} frames, {len(events)} emitted tokens")
    for start, end in ONSET_WINDOWS:
        prefix = [token for t, token in events if t < start]
        encoder = model.joint.enc(frames[start:end])
        actual = [(t - start, token) for t, token in events if start <= t < end]
        carried, carried_scores = replay(model, encoder, prefix)
        if carried != actual:
            raise RuntimeError(f"manual replay diverged from NeMo at window {start}")
        fresh, fresh_scores = replay(model, encoder, [])
        period = model.tokenizer.tokenizer.piece_to_id(".")
        assert model.tokenizer.ids_to_tokens([period]) == ["."]
        punctuated, _ = replay(model, encoder, prefix + [period])
        for label, output in [("carried", carried), ("fresh", fresh), ("carried + period", punctuated)]:
            text = model.tokenizer.ids_to_text([token for t, token in output])
            print(f"  [{start}, {end}) {label}: {text!r}")
        if fresh:
            t, token = fresh[0]
            for label, scores in [("carried", carried_scores), ("fresh", fresh_scores)]:
                probs = scores[t].exp()
                print(f"  frame {start+t}, {label}: P(blank)={probs[-1]:.6f}, P(id={token})={probs[token]:.6f}")
        # Start scoring before the prior sentence finishes. Both alternatives must
        # pay for all of their labels, including the period, under identical history.
        score_start = {1008: 985, 1731: 1708}[start]
        prior = [token for t, token in events if t < score_start]
        lead = [token for t, token in events if score_start <= t < start]
        acoustic = model.joint.enc(frames[score_start:end])
        for label, ids in [
            ("greedy", lead + [token for _, token in carried]),
            ("punctuated", lead + [period] + [token for _, token in punctuated]),
        ]:
            score = transcript_score(model, acoustic, prior, ids)
            print(f"  [{score_start}, {end}) {label} log P(transcript) = {score:.3f}")
    return events


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--fluid-encoder", type=Path)
    args = parser.parse_args()
    verify(args.model, MODEL_SHA256)
    verify(args.wav, WAV_SHA256)
    torch.set_num_threads(5)
    model = EncDecRNNTBPEModel.restore_from(str(args.model), map_location="cpu").eval()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    model.encoder.set_default_att_context_size(att_context_size=STREAM_CONTEXT)
    audio, rate = sf.read(args.wav, frames=2_508_800, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("Expected 16 kHz mono WAV")
    frames = stream_encoder(model, torch.from_numpy(audio)[None])
    describe(model, frames, "native NeMo")
    if args.fluid_encoder:
        fluid = np.fromfile(args.fluid_encoder, dtype="<f4").reshape(-1, frames.shape[1])
        describe(model, torch.from_numpy(fluid), "FluidAudio encoder + native NeMo decoder")


if __name__ == "__main__":
    main()
