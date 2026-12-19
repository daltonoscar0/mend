"""Exercise the whole pilot on synthetic speech, before anybody records anything.

macOS ``say`` reads the thirty disfluent lines, two voices alternating, with a
clap at the front and two seconds between lines -- the same shape the real
recording will have. A second "device" is made from the first by low-passing
it, dropping its level, adding noise, offsetting its start and running it very
slightly fast, so the clap alignment, the drift check and the far-field column
all have something to do.

This is a **test of the plumbing, not a result**. Synthetic speech has no
disfluent prosody, no overlap, no room and no television, and a recogniser
finds it far easier than a person in a kitchen. Everything it writes goes under
``outputs/asr/dryrun/``, which is gitignored, every report it produces carries a
DRY RUN banner, and none of its numbers belong in the README.

    python -m mend.asr_dryrun
    python -m mend.asr_dryrun --asr-model openai/whisper-small.en   # faster
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import List, Optional, Sequence

from mend.asr_audio import SAMPLE_RATE, ffmpeg_path, read_wav

BANNER = (
    "DRY RUN -- synthetic speech from macOS `say`, not a recording of anyone. "
    "These numbers test the pipeline and mean nothing about Whisper or Mend."
)

REP_VOICE = "Samantha"
HOMEOWNER_VOICE = "Fred"


def have_say() -> bool:
    return shutil.which("say") is not None


def available_voices() -> List[str]:
    if not have_say():
        return []
    done = subprocess.run(["say", "-v", "?"], capture_output=True, text=True)
    return [line.split()[0] for line in done.stdout.splitlines() if line.strip()]


def _write_wav(path: Path, samples: "np.ndarray", sample_rate: int = SAMPLE_RATE) -> Path:
    import numpy as np

    clipped = np.clip(samples, -1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes((clipped * 32767.0).astype("<i2").tobytes())
    return path


def say_line(text: str, voice: Optional[str], dest: Path) -> "np.ndarray":
    """Render one line with ``say`` and return it as 16 kHz mono float samples."""
    from mend.asr_audio import to_wav

    aiff = dest.with_suffix(".aiff")
    cmd = ["say"]
    if voice:
        cmd += ["-v", voice]
    # No --data-format: `say` rejects a little-endian format for an AIFF
    # container, and ffmpeg resamples to 16 kHz mono on the next line anyway.
    cmd += ["-o", str(aiff), text]
    subprocess.run(cmd, check=True)
    wav = to_wav(aiff, dest)
    samples, _ = read_wav(wav)
    aiff.unlink(missing_ok=True)
    return samples


def make_clap(seconds: float = 0.03) -> "np.ndarray":
    """A short, loud transient -- what the detector is looking for.

    Shaped with a fast decay rather than flat noise, so it looks like a clap to
    the peak detector and not like a burst of static.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    n = int(seconds * SAMPLE_RATE)
    envelope = np.exp(-np.linspace(0, 8, n))
    return (rng.standard_normal(n) * envelope * 0.95).astype("float32")


def build_close(
    rows: Sequence[dict], dest: Path, gap: float, lead: float, voices: Sequence[Optional[str]]
) -> Path:
    """clap, then every line with ``gap`` seconds of near-silence between."""
    import numpy as np

    rng = np.random.default_rng(7)
    pieces: List["np.ndarray"] = [np.zeros(int(lead * SAMPLE_RATE), dtype="float32")]
    pieces.append(make_clap())
    with tempfile.TemporaryDirectory() as tmp:
        for i, row in enumerate(rows):
            pieces.append(np.zeros(int(gap * SAMPLE_RATE), dtype="float32"))
            voice = voices[0] if row["speaker"] == "rep" else voices[1]
            pieces.append(say_line(row["disfluent"], voice, Path(tmp) / f"{row['id']}.wav"))
            print(f"  said {row['id']}", end="\r", file=sys.stderr)
    pieces.append(np.zeros(int(gap * SAMPLE_RATE), dtype="float32"))
    print(file=sys.stderr)
    track = np.concatenate(pieces)
    # A little room tone, so the noise floor is not digital zero; the segmenter
    # takes its threshold from a percentile of the frame energy and a real
    # recording never has an empty floor.
    track = track + rng.standard_normal(len(track)).astype("float32") * 0.0008
    return _write_wav(dest, track)


def build_far(close_wav: Path, dest: Path, offset: float, drift_ppm: float) -> Path:
    """Muffle the close track into a plausible pocket recording.

    The offset is what the clap alignment has to undo; the resample is a clock
    running fast, which is what the drift check exists to catch.
    """
    rate = SAMPLE_RATE * (1.0 + drift_ppm / 1e6)
    chain = (
        f"adelay={int(offset * 1000)}|{int(offset * 1000)},"
        f"asetrate={rate:.4f},aresample={SAMPLE_RATE},"
        "lowpass=f=1800,highpass=f=180,volume=0.22"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(close_wav),
            "-filter_complex", chain,
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
            str(dest),
        ],
        check=True,
    )
    # a touch of hiss on top, which the low-pass would otherwise have removed
    samples, _ = read_wav(dest)
    import numpy as np

    rng = np.random.default_rng(11)
    return _write_wav(dest, samples + rng.standard_normal(len(samples)).astype("float32") * 0.002)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from mend.asr_whisper import DEFAULT_ASR_MODEL

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", type=Path, default=Path("data/asr/script.jsonl"))
    ap.add_argument("--data", type=Path, default=Path("data/asr/dryrun"))
    ap.add_argument("--out", type=Path, default=Path("outputs/asr/dryrun"))
    ap.add_argument("--gap", type=float, default=2.0)
    ap.add_argument("--lead", type=float, default=1.0)
    ap.add_argument("--offset", type=float, default=0.37, help="far-device head start")
    ap.add_argument("--drift-ppm", dest="drift_ppm", type=float, default=200.0)
    ap.add_argument("--asr-model", dest="asr_model", default=DEFAULT_ASR_MODEL)
    ap.add_argument("--model", type=Path, default=Path("outputs/model"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--audio-only", dest="audio_only", action="store_true",
                    help="build the fake recordings and stop")
    ap.add_argument("--keep", action="store_true", help="reuse existing fake audio")
    args = ap.parse_args(argv)

    if not have_say():
        raise SystemExit("macOS `say` is not on PATH; the dry run needs it")

    rows = [json.loads(l) for l in args.script.read_text().splitlines() if l.strip()]
    voices = available_voices()
    chosen = (
        REP_VOICE if REP_VOICE in voices else None,
        HOMEOWNER_VOICE if HOMEOWNER_VOICE in voices else None,
    )
    print(f"voices: rep={chosen[0] or 'default'} homeowner={chosen[1] or 'default'}",
          file=sys.stderr)

    raw = args.data / "raw"
    close_wav = raw / "close.wav"
    far_wav = raw / "far.wav"
    if not (args.keep and close_wav.exists() and far_wav.exists()):
        print(f"building {len(rows)} synthetic lines", file=sys.stderr)
        build_close(rows, close_wav, args.gap, args.lead, chosen)
        build_far(close_wav, far_wav, args.offset, args.drift_ppm)
    print(f"fake audio: {close_wav}, {far_wav}", file=sys.stderr)
    if args.audio_only:
        return 0

    from mend import asr_audio, asr_eval, asr_whisper

    print("\n--- segmentation ---", file=sys.stderr)
    code = asr_audio.main([
        "--close", str(close_wav), "--far", str(far_wav),
        "--script", str(args.script), "--out", str(args.data),
        "--wav-dir", str(args.data / "wav"), "--force",
    ])
    if code != 0:
        print(
            "the dry run could not segment its own synthetic audio. That is a "
            "pipeline bug, not a recording problem -- fix it before recording.",
            file=sys.stderr,
        )
        return code

    print("\n--- transcription ---", file=sys.stderr)
    asr_whisper.main([
        "--data", str(args.data), "--out", str(args.out),
        "--asr-model", args.asr_model, "--batch", str(args.batch),
    ] + (["--device", args.device] if args.device else []))

    print("\n--- scoring ---", file=sys.stderr)
    return asr_eval.main([
        "--script", str(args.script),
        "--transcripts", str(args.out), "--out", str(args.out),
        "--model", str(args.model), "--batch", str(args.batch),
        "--bootstrap", str(args.bootstrap), "--label", BANNER,
    ] + (["--device", args.device] if args.device else []))


if __name__ == "__main__":
    raise SystemExit(main())
