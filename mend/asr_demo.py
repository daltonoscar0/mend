"""One audio file in, the transcript and the cleaned-up text out.

    $ python -m mend.asr_demo recording.m4a
    asr   So for the whole system you're looking at $10,000. No wait, $12,000.
    mend  So for the whole system you're looking at twelve thousand.

If a build of [sayso](https://github.com/daltonoscar0/sayso) is sitting next to
this checkout and understands ``--domain sales``, its inverse text
normalisation is printed as a third line. That is a different job from Mend's
-- sayso rewrites *how a number is written*, Mend decides *which words the
speaker meant to keep* -- and seeing both on one utterance is the clearest way
to show they compose rather than compete. When it is not there, it is skipped
without comment.

The file is transcribed whole, not segmented, so this is for one utterance or
one short take rather than the thirty-line script.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SAYSO = REPO_ROOT.parent / "sayso" / "sayso"


def sayso_available(path: Path = SAYSO) -> bool:
    """True only if the binary is there *and* advertises ``--domain sales``."""
    if not path.exists():
        return False
    try:
        done = subprocess.run(
            [str(path), "--help"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return False
    text = done.stdout + done.stderr
    return "--domain" in text and "sales" in text


def run_sayso(text: str, path: Path = SAYSO) -> Optional[str]:
    try:
        done = subprocess.run(
            [str(path), "normalize", "--direction", "itn", "--domain", "sales"],
            input=text + "\n", capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    out = done.stdout.strip()
    return out or None


def transcribe_file(
    audio: Path, asr_model: str, device: Optional[str] = None
) -> str:
    """Whisper over a whole file, converted to 16 kHz mono on the way in."""
    from mend.asr_audio import read_wav, to_wav
    from mend.asr_whisper import load_asr, transcribe

    with tempfile.TemporaryDirectory() as tmp:
        wav = to_wav(audio, Path(tmp) / "demo.wav")
        samples, sr = read_wav(wav)
    model, processor, dev = load_asr(asr_model, device)
    return transcribe(
        model, processor, dev, [samples], sr, batch=1, progress=False, model_id=asr_model
    )[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    from mend.asr_whisper import DEFAULT_ASR_MODEL

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path, help="any file ffmpeg can read")
    ap.add_argument("--asr-model", dest="asr_model", default=DEFAULT_ASR_MODEL)
    ap.add_argument("--model", type=Path, default=Path("outputs/model"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--sayso", type=Path, default=SAYSO)
    args = ap.parse_args(argv)

    if not args.audio.exists():
        raise SystemExit(f"no such file: {args.audio}")

    from mend.asr_model import mend_clean

    text = transcribe_file(args.audio, args.asr_model, args.device)
    cleaned = mend_clean([text], args.model, args.device, batch=1)[0]

    print(f"asr   {text}")
    print(f"mend  {cleaned}")
    if sayso_available(args.sayso):
        normalised = run_sayso(cleaned, args.sayso)
        if normalised:
            print(f"sayso {normalised}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
