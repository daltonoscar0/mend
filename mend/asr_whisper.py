"""Transcribe the segmented recordings with Whisper.

``openai/whisper-large-v3-turbo`` by default, through the ``transformers`` the
project already pins, so the pilot adds a model rather than a framework.

Decoding is deterministic -- greedy, no sampling, no temperature fallback --
because the pilot compares two recordings of the same words and any variance
between runs would be read as a difference between the devices. The language is
fixed to English and **no prompt is given**: Whisper will happily condition on
an initial prompt, and feeding it anything resembling the script would let it
reproduce lines it never actually heard, which is precisely the question the
pilot is asking.

Raw transcripts are saved exactly as the model emits them, casing, commas,
currency symbols and all. Everything downstream works from a copy.

    python -m mend.asr_whisper
    python -m mend.asr_whisper --asr-model openai/whisper-small.en
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mend.asr_audio import Segment, read_wav, read_segments_tsv

DEFAULT_ASR_MODEL = "openai/whisper-large-v3-turbo"


def load_asr(model_id: str = DEFAULT_ASR_MODEL, device: Optional[str] = None):
    """Load a Whisper checkpoint and its processor."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from mend.train import pick_device

    device = device or pick_device()
    # fp16 is a real speedup on CUDA; on MPS it has cost correctness in this
    # model family before, and on CPU it is slower, so both stay in fp32.
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    # Whisper pads every clip to 30 seconds, so a three-second line still costs
    # 1500 encoder positions and the eager attention path materialises the full
    # quadratic matrix over them. That asked 19 GiB of an MPS device in the
    # alignment pass; scaled dot-product attention never materialises it.
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa"
    )
    model.to(device).eval()
    torch.set_grad_enabled(False)
    return model, processor, device


def language_kwargs(generation_config, model_id: str = "") -> Dict[str, str]:
    """``language``/``task`` for a multilingual checkpoint, nothing for an English one.

    Whisper's multilingual checkpoints need to be told the language or they will
    guess it, and a guess is one more thing that could differ between the close
    and far recordings of the same sentence. The English-only ``.en``
    checkpoints raise ``ValueError: Cannot specify 'task' or 'language' for an
    English-only model`` if told anyway -- so the flag that exists to let a
    smaller model be substituted would crash on precisely the models someone
    reaches for to go faster.

    ``is_multilingual`` on the generation config is the authoritative signal.
    When a checkpoint does not carry one, the ``.en`` suffix is the convention,
    and anything else is assumed multilingual: forcing English on a model that
    turns out to be English-only fails loudly, while *not* forcing it on a
    multilingual model fails silently, and a loud failure is the better default.
    """
    multilingual = getattr(generation_config, "is_multilingual", None)
    if multilingual is None:
        multilingual = not model_id.endswith(".en")
    if not multilingual:
        return {}
    return {"language": "en", "task": "transcribe"}


def transcribe(
    model,
    processor,
    device: str,
    clips: Sequence["np.ndarray"],
    sample_rate: int = 16000,
    batch: int = 4,
    progress: bool = True,
    model_id: str = "",
) -> List[str]:
    """Greedy English transcription of each clip, raw and unmodified."""
    import torch

    forced = language_kwargs(model.generation_config, model_id)

    out: List[str] = []
    for i in range(0, len(clips), batch):
        chunk = list(clips[i : i + batch])
        features = processor(
            chunk,
            sampling_rate=sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
        )
        inputs = {
            k: (v.to(device, dtype=model.dtype) if k == "input_features" else v.to(device))
            for k, v in features.items()
        }
        ids = model.generate(
            **inputs,
            **forced,
            do_sample=False,
            num_beams=1,
            max_new_tokens=160,
        )
        out.extend(
            t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)
        )
        if progress:
            print(
                f"  transcribed {min(i + batch, len(clips))}/{len(clips)}",
                end="\r",
                file=sys.stderr,
            )
        if device == "mps":
            torch.mps.empty_cache()
    if progress:
        print(file=sys.stderr)
    return out


def cut(
    samples: "np.ndarray", sample_rate: int, clap: int, segments: Sequence[Segment]
) -> List["np.ndarray"]:
    """Slice clap-relative boundaries out of one recording."""
    import numpy as np

    clips = []
    for seg in segments:
        a = clap + int(round(seg.start * sample_rate))
        b = clap + int(round(seg.end * sample_rate))
        a, b = max(0, a), min(len(samples), b)
        clip = samples[a:b] if b > a else np.zeros(sample_rate // 10, dtype=np.float32)
        clips.append(np.asarray(clip, dtype=np.float32))
    return clips


def transcribe_recording(
    wav: Path,
    clap_sample: int,
    segments: Sequence[Tuple[str, Segment]],
    model,
    processor,
    device: str,
    batch: int = 4,
    model_id: str = "",
) -> List[dict]:
    samples, sr = read_wav(wav)
    clips = cut(samples, sr, clap_sample, [s for _, s in segments])
    texts = transcribe(model, processor, device, clips, sr, batch, model_id=model_id)
    return [
        {
            "id": sid,
            "start": seg.start,
            "end": seg.end,
            "text": text,
        }
        for (sid, seg), text in zip(segments, texts)
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/asr"))
    ap.add_argument("--out", type=Path, default=Path("outputs/asr"))
    ap.add_argument(
        "--asr-model", dest="asr_model", default=DEFAULT_ASR_MODEL,
        help="any Whisper checkpoint on the Hub",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument(
        "--devices", nargs="*", default=["close", "far"],
        help="which recordings to transcribe",
    )
    args = ap.parse_args(argv)

    alignment_path = args.data / "alignment.json"
    if not alignment_path.exists():
        raise SystemExit(
            f"no {alignment_path}. Run `python -m mend.asr_audio` first; it finds "
            "the clap in each recording and writes the boundaries."
        )
    alignment = json.loads(alignment_path.read_text())
    segments = read_segments_tsv(args.data / "segments.tsv")
    print(f"{len(segments)} segments from {args.data / 'segments.tsv'}", file=sys.stderr)

    model, processor, device = load_asr(args.asr_model, args.device)
    print(f"asr: {args.asr_model} on {device}", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.devices:
        info = alignment.get(name)
        if info is None:
            raise SystemExit(f"{alignment_path} has no entry for {name!r}")
        print(f"  {name}: {info['wav']}", file=sys.stderr)
        rows = transcribe_recording(
            Path(info["wav"]), int(info["sample"]), segments,
            model, processor, device, args.batch, args.asr_model,
        )
        dest = args.out / f"transcript_{name}.jsonl"
        with dest.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(
                    json.dumps({**row, "device": name, "asr_model": args.asr_model},
                               ensure_ascii=False)
                    + "\n"
                )
        print(f"wrote {dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
