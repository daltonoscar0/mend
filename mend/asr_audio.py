"""Prepare two simultaneous recordings of one performance for transcription.

One take, two devices: ``data/asr/raw/close.*`` on the table between the
speakers and ``data/asr/raw/far.*`` in a pocket or across the room. Both start
with a loud clap, which is the only thing tying their clocks together.

This module converts both to 16 kHz mono, finds the clap in each, locates the
line boundaries in the *close* recording -- the one with the better signal --
and applies those same clap-relative boundaries to the far one, so the two
transcripts are of exactly the same thirty utterances. The boundaries land in
``data/asr/segments.tsv``, which is a plain editable table: when the detector
puts a boundary in the wrong place, the fix is to edit that file, not to retune
the detector against the recording.

It refuses to guess. If it does not find exactly as many segments as the script
has lines, it prints every candidate with the reason it looks wrong and stops.

Two devices also means two crystals, so it checks for clock drift by aligning
the envelopes at the start of the recording and again at the end: if the lag
has moved, a boundary measured near the clap will be in the wrong place by the
end of the take.

    python -m mend.asr_audio --close data/asr/raw/close.m4a \
        --far data/asr/raw/far.m4a

No audio ever enters the repository; see ``.gitignore``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

SAMPLE_RATE = 16000
FRAME = 0.025  # analysis window, seconds
HOP = 0.010    # analysis hop, seconds


# --------------------------------------------------------------------------
# conversion and reading
# --------------------------------------------------------------------------


def ffmpeg_path() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise SystemExit(
            "ffmpeg is not on PATH. It is what reads the phone recordings; "
            "`brew install ffmpeg` on macOS."
        )
    return exe


def to_wav(src: Path, dst: Path, sample_rate: int = SAMPLE_RATE) -> Path:
    """Convert any recording to 16 kHz mono 16-bit PCM.

    Whisper wants 16 kHz mono and the segmenter wants something it can read
    with the standard library, so both needs are met in one pass.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def read_wav(path: Path) -> Tuple["np.ndarray", int]:
    """Read a 16-bit mono PCM wav as float32 in [-1, 1]."""
    import numpy as np

    with wave.open(str(path), "rb") as fh:
        if fh.getnchannels() != 1 or fh.getsampwidth() != 2:
            raise SystemExit(
                f"{path} is not 16-bit mono; run it through to_wav() first"
            )
        sr = fh.getframerate()
        raw = fh.readframes(fh.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return samples, sr


# --------------------------------------------------------------------------
# framing
# --------------------------------------------------------------------------


def _frames(x: "np.ndarray", sr: int) -> "np.ndarray":
    """Non-copying 2-D view of overlapping analysis windows."""
    import numpy as np

    win = max(1, int(round(FRAME * sr)))
    hop = max(1, int(round(HOP * sr)))
    if len(x) < win:
        return np.zeros((0, win), dtype=np.float32)
    count = 1 + (len(x) - win) // hop
    return np.lib.stride_tricks.as_strided(
        x, shape=(count, win), strides=(x.strides[0] * hop, x.strides[0]), writeable=False
    )


def frame_db(x: "np.ndarray", sr: int) -> "np.ndarray":
    """Per-frame RMS in dB, floored so silence is finite."""
    import numpy as np

    f = _frames(x, sr)
    if len(f) == 0:
        return np.zeros(0, dtype=np.float32)
    rms = np.sqrt(np.maximum((f.astype(np.float64) ** 2).mean(axis=1), 1e-12))
    return (20.0 * np.log10(rms)).astype(np.float32)


def frame_peak(x: "np.ndarray", sr: int) -> "np.ndarray":
    """Per-frame peak amplitude. A clap is a peak event, not an energy event."""
    import numpy as np

    f = _frames(x, sr)
    if len(f) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.abs(f).max(axis=1)


def frame_to_sample(i: int, sr: int) -> int:
    return int(round(i * HOP * sr))


def sample_to_frame(i: int, sr: int) -> int:
    return int(round(i / (HOP * sr)))


# --------------------------------------------------------------------------
# the clap
# --------------------------------------------------------------------------


@dataclass
class Clap:
    sample: int
    seconds: float
    peak: float
    #: how far the clap stands above the typical frame, in dB. A real clap is
    #: 20 dB or more clear of conversation; less than that and the detector has
    #: probably locked onto a door or a cough.
    prominence_db: float


def find_clap(
    x: "np.ndarray",
    sr: int,
    search: float = 30.0,
    expect: Optional[float] = None,
    tolerance: float = 2.0,
) -> Clap:
    """Locate the alignment clap in the first ``search`` seconds.

    ``expect`` narrows the hunt to ``expect ± tolerance`` seconds. A pocket
    recording can easily contain something louder than the clap -- fabric
    against the microphone is a broadband transient too -- and "the loudest
    thing early on" then picks the rustle, aligning the two recordings on an
    event that happened in only one of them. When the operator knows roughly
    when the clap was, saying so is better than any heuristic: it is information
    about the recording, not a threshold tuned until the answer looks right.
    """
    import numpy as np

    offset = 0
    if expect is not None:
        lo = max(0.0, expect - tolerance)
        hi = expect + tolerance
        offset = int(lo * sr)
        window = x[offset : int(hi * sr)]
        if len(window) == 0:
            raise SystemExit(
                f"no audio near {expect:.1f}s; the recording is "
                f"{len(x) / sr:.1f}s long"
            )
    else:
        window = x[: int(search * sr)]
    peaks = frame_peak(window, sr)
    if len(peaks) == 0:
        raise SystemExit("recording is shorter than one analysis frame")
    loudest = int(np.argmax(peaks))
    top = float(peaks[loudest])
    if top <= 0:
        raise SystemExit("the first seconds of this recording are digital silence")

    # The clap's own frame is the loudest, but its onset may sit in the frame
    # before it; take the first frame that is within 6 dB of the peak.
    threshold = top * (10 ** (-6.0 / 20.0))
    onset = int(np.argmax(peaks >= threshold))

    # Prominence is measured against the surrounding minutes, not against the
    # search window. A window narrowed to a couple of seconds contains little
    # but the clap, so its own median would be the clap, and every clap would
    # look unremarkable however cleanly it stands out from the recording.
    reference = frame_peak(x[: int(max(search, 30.0) * sr)], sr)
    typical = float(np.median(reference)) if len(reference) else 0.0
    prominence = 20.0 * math.log10(top / (typical or 1e-6))

    # refine to the sample where the transient actually starts
    start = offset + frame_to_sample(onset, sr)
    stop = min(len(x), start + frame_to_sample(2, sr))
    local = np.abs(x[start:stop])
    if len(local):
        above = np.nonzero(local >= top * 0.3)[0]
        if len(above):
            start += int(above[0])
    return Clap(start, start / sr, top, prominence)


# --------------------------------------------------------------------------
# alignment and drift
# --------------------------------------------------------------------------


def envelope_lag(
    a: "np.ndarray", b: "np.ndarray", sr: int, max_lag: float = 2.0
) -> Tuple[float, float]:
    """Lag of ``b`` behind ``a``, from their loudness envelopes.

    Returns ``(seconds, correlation)``. Cross-correlating the frame-dB envelope
    rather than the waveform is what makes this work at all across two devices:
    the waveforms differ in room response and gain, but both rise and fall with
    the same speech.
    """
    import numpy as np

    ea = frame_db(a, sr).astype(np.float64)
    eb = frame_db(b, sr).astype(np.float64)
    n = min(len(ea), len(eb))
    if n < 10:
        return 0.0, 0.0
    ea, eb = ea[:n], eb[:n]
    ea -= ea.mean()
    eb -= eb.mean()
    na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
    if na == 0 or nb == 0:
        return 0.0, 0.0
    corr = np.correlate(ea / na, eb / nb, mode="full")
    lags = np.arange(-(n - 1), n)
    limit = int(round(max_lag / HOP))
    keep = np.abs(lags) <= limit
    corr, lags = corr[keep], lags[keep]
    best = int(np.argmax(corr))
    # Sub-frame refinement. The envelope is sampled every 10 ms, and the drift
    # across a three-minute take is a few tens of milliseconds, so rounding the
    # peak to the nearest frame would quantise the answer to within a factor of
    # its own size. Fitting a parabola to the peak and its two neighbours is the
    # standard fix and costs three multiplications.
    offset = 0.0
    if 0 < best < len(corr) - 1:
        left, mid, right = float(corr[best - 1]), float(corr[best]), float(corr[best + 1])
        denom = left - 2.0 * mid + right
        if denom != 0:
            offset = max(-0.5, min(0.5, 0.5 * (left - right) / denom))
    return float((lags[best] + offset) * HOP), float(corr[best])


@dataclass
class Drift:
    """Clock difference between the two devices, start against end."""

    lag_start: float
    lag_end: float
    corr_start: float
    corr_end: float
    span: float
    #: Time between the two measurement windows, which is shorter than the take
    #: by one window length. Dividing the drift by the whole take instead
    #: understates the rate by that ratio -- on a three-minute take measured
    #: with 30-second windows, by about a fifth.
    baseline: float = 0.0

    @property
    def drift(self) -> float:
        return self.lag_end - self.lag_start

    @property
    def ppm(self) -> float:
        divisor = self.baseline or self.span
        return (self.drift / divisor) * 1e6 if divisor else 0.0


def check_drift(
    close: "np.ndarray",
    far: "np.ndarray",
    sr: int,
    clap_close: int,
    clap_far: int,
    window: float = 30.0,
) -> Drift:
    """Align the envelopes near the clap and again at the end of the take.

    If the two lags differ, the devices' clocks ran at different rates and a
    boundary measured at the clap is in the wrong place by the last line. The
    clap only pins down the offset at one instant.
    """
    c = close[clap_close:]
    f = far[clap_far:]
    n = min(len(c), len(f))
    span = n / sr
    w = int(min(window, span / 2) * sr)
    if w < sr:
        return Drift(0.0, 0.0, 0.0, 0.0, span, 0.0)
    # Both windows are indexed from the clap, which is the two recordings' only
    # shared time origin. Taking the end window as ``c[-w:]`` and ``f[-w:]``
    # instead looks equivalent and is not: a device whose clock runs fast
    # produces a *shorter* post-clap array, by exactly the drift, so anchoring
    # the window to the end of each array subtracts the quantity being
    # measured and the check reports zero however badly the clocks disagree.
    lag_start, corr_start = envelope_lag(c[:w], f[:w], sr)
    lag_end, corr_end = envelope_lag(c[n - w : n], f[n - w : n], sr)
    return Drift(lag_start, lag_end, corr_start, corr_end, span, (n - w) / sr)


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------


@dataclass
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class SegmentConfig:
    """Knobs for the boundary finder.

    The defaults assume what the brief describes: short conversational lines
    with about two seconds of silence between them. ``min_gap`` is the one that
    matters -- it has to be longer than the pause a speaker leaves before "no
    wait" and shorter than the pause between lines, or a self-correction gets
    cut in half.
    """

    threshold_db: float = 12.0
    min_gap: float = 0.75
    min_speech: float = 0.35
    pad: float = 0.15
    floor_percentile: float = 20.0


def detect_segments(
    x: "np.ndarray", sr: int, cfg: Optional[SegmentConfig] = None, after: int = 0
) -> List[Segment]:
    """Find speech runs in ``x`` after sample ``after``, as clap-relative times."""
    import numpy as np

    cfg = cfg or SegmentConfig()
    tail = x[after:]
    db = frame_db(tail, sr)
    if len(db) == 0:
        return []
    floor = float(np.percentile(db, cfg.floor_percentile))
    speech = db > (floor + cfg.threshold_db)

    runs: List[List[int]] = []
    start: Optional[int] = None
    for i, flag in enumerate(speech):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(speech)])

    gap_frames = cfg.min_gap / HOP
    merged: List[List[int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] < gap_frames:
            merged[-1][1] = run[1]
        else:
            merged.append(run)

    out: List[Segment] = []
    limit = len(tail) / sr
    for a, b in merged:
        s = frame_to_sample(a, sr) / sr
        e = (frame_to_sample(b, sr) + int(FRAME * sr)) / sr
        if e - s < cfg.min_speech:
            continue
        out.append(Segment(max(0.0, s - cfg.pad), min(limit, e + cfg.pad)))
    return out


def diagnose(segments: Sequence[Segment], expected: int) -> List[str]:
    """Say which boundaries look wrong, rather than guessing a fix.

    A run that is very short is usually the television or a cough; a very long
    one is two lines the gap detector joined; a very small gap to the next run
    is one line the detector split.
    """
    import numpy as np

    notes: List[str] = []
    if not segments:
        return ["no speech found at all -- check the threshold and the clap"]
    durations = np.array([s.duration for s in segments])
    median = float(np.median(durations))
    for i, seg in enumerate(segments):
        why = []
        if seg.duration < max(0.8, 0.35 * median):
            why.append(f"very short ({seg.duration:.2f}s) -- noise, not a line?")
        if seg.duration > max(8.0, 2.2 * median):
            why.append(f"very long ({seg.duration:.2f}s) -- two lines joined?")
        if i + 1 < len(segments):
            gap = segments[i + 1].start - seg.end
            if gap < 0.5:
                why.append(f"only {gap:.2f}s before the next run -- one line split?")
        if why:
            notes.append(
                f"  #{i + 1:>3} {seg.start:8.2f} -> {seg.end:8.2f}  " + "; ".join(why)
            )
    if len(segments) != expected:
        notes.append(
            f"  found {len(segments)} runs, expected {expected}. "
            "Raise --min-gap to join a split line, lower it to break a joined "
            "pair, raise --threshold-db to ignore background noise."
        )
    return notes


# --------------------------------------------------------------------------
# the editable boundary table
# --------------------------------------------------------------------------

TSV_HEADER = "index\tid\tstart\tend\tduration"

TSV_PREAMBLE = """\
# Line boundaries for the ASR pilot, in seconds measured from the clap in each
# recording. The same numbers are applied to both devices, which is what makes
# the two transcripts comparable line by line.
#
# This file is meant to be edited. If a boundary is wrong, fix start/end here
# and re-run transcription; nothing downstream re-detects them. Keep one row
# per script line, in script order, and keep the ids.
"""


def write_segments_tsv(path: Path, segments: Sequence[Segment], ids: Sequence[str]) -> None:
    if len(segments) != len(ids):
        raise ValueError(f"{len(segments)} segments for {len(ids)} ids")
    lines = [TSV_PREAMBLE.rstrip("\n"), TSV_HEADER]
    for i, (seg, sid) in enumerate(zip(segments, ids), start=1):
        lines.append(
            f"{i}\t{sid}\t{seg.start:.3f}\t{seg.end:.3f}\t{seg.duration:.3f}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def read_segments_tsv(path: Path) -> List[Tuple[str, Segment]]:
    out: List[Tuple[str, Segment]] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("index\t"):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            raise SystemExit(f"{path}: cannot read line {raw!r}")
        _, sid, start, end = parts[0], parts[1], float(parts[2]), float(parts[3])
        if end <= start:
            raise SystemExit(f"{path}: {sid} ends at or before it starts")
        out.append((sid, Segment(start, end)))
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def script_ids(path: Path) -> List[str]:
    ids = []
    for line in path.read_text().splitlines():
        if line.strip():
            ids.append(json.loads(line)["id"])
    return ids


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--close", type=Path, default=None, help="phone on the table")
    ap.add_argument("--far", type=Path, default=None, help="device in a pocket")
    ap.add_argument("--script", type=Path, default=Path("data/asr/script.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/asr"))
    ap.add_argument("--wav-dir", dest="wav_dir", type=Path, default=None)
    ap.add_argument("--threshold-db", dest="threshold_db", type=float, default=12.0)
    ap.add_argument("--min-gap", dest="min_gap", type=float, default=0.75)
    ap.add_argument("--min-speech", dest="min_speech", type=float, default=0.35)
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--clap-search", dest="clap_search", type=float, default=30.0)
    ap.add_argument(
        "--clap-close", dest="clap_close", type=float, default=None,
        help="roughly when the clap is in the close recording, in seconds",
    )
    ap.add_argument(
        "--clap-far", dest="clap_far", type=float, default=None,
        help="the same for the far one; use it when something louder than "
             "the clap (a pocket rustle) comes first",
    )
    ap.add_argument(
        "--clap-tolerance", dest="clap_tolerance", type=float, default=2.0,
        help="how far either side of those times to hunt",
    )
    ap.add_argument(
        "--force", action="store_true", help="overwrite an edited segments.tsv"
    )
    args = ap.parse_args(argv)

    raw = args.out / "raw"
    close_src = args.close or _only_match(raw, "close")
    far_src = args.far or _only_match(raw, "far")
    wav_dir = args.wav_dir or (args.out / "wav")

    ids = script_ids(args.script)
    expected = len(ids)

    print(f"converting to {SAMPLE_RATE} Hz mono", file=sys.stderr)
    close_wav = to_wav(close_src, wav_dir / "close.wav")
    far_wav = to_wav(far_src, wav_dir / "far.wav")
    close, sr = read_wav(close_wav)
    far, sr_far = read_wav(far_wav)
    assert sr == sr_far == SAMPLE_RATE

    clap_c = find_clap(
        close, sr, args.clap_search, args.clap_close, args.clap_tolerance
    )
    clap_f = find_clap(far, sr, args.clap_search, args.clap_far, args.clap_tolerance)
    print(
        f"clap: close {clap_c.seconds:.3f}s (+{clap_c.prominence_db:.0f} dB), "
        f"far {clap_f.seconds:.3f}s (+{clap_f.prominence_db:.0f} dB), "
        f"offset {clap_f.seconds - clap_c.seconds:+.3f}s"
    )
    for name, clap in (("close", clap_c), ("far", clap_f)):
        if clap.prominence_db < 12.0:
            print(
                f"  warning: the {name} clap is only {clap.prominence_db:.0f} dB above "
                "the typical frame. That may be a door or a cough rather than the "
                "clap; check the time above against the recording.",
                file=sys.stderr,
            )

    drift = check_drift(close, far, sr, clap_c.sample, clap_f.sample)
    print(
        f"drift: lag {drift.lag_start:+.3f}s at the start, {drift.lag_end:+.3f}s at "
        f"the end over {drift.span:.0f}s ({drift.drift * 1000:+.0f} ms, "
        f"{drift.ppm:+.0f} ppm; envelope correlation {drift.corr_start:.2f}/"
        f"{drift.corr_end:.2f})"
    )
    if abs(drift.drift) > 0.1:
        print(
            f"  warning: the devices' clocks differ by {drift.drift * 1000:+.0f} ms "
            "across the take, which is more than a word. The far-side boundaries "
            "near the end are off by about that much; widen --pad or cut the far "
            "recording separately.",
            file=sys.stderr,
        )
    if min(drift.corr_start, drift.corr_end) < 0.3:
        print(
            "  warning: the two envelopes barely correlate, so the drift figure "
            "above is not trustworthy. Check that both recordings are of the same "
            "take.",
            file=sys.stderr,
        )

    cfg = SegmentConfig(
        threshold_db=args.threshold_db,
        min_gap=args.min_gap,
        min_speech=args.min_speech,
        pad=args.pad,
    )
    # Boundaries come from the close recording only. The far one is the thing
    # being measured; letting it vote on where the lines are would let a bad
    # recording hide its own errors.
    segments = detect_segments(close, sr, cfg, after=clap_c.sample)

    print(f"\n{len(segments)} candidate segments from the close recording:")
    for i, seg in enumerate(segments, start=1):
        print(f"  #{i:>3} {seg.start:8.2f} -> {seg.end:8.2f}  ({seg.duration:5.2f}s)")

    notes = diagnose(segments, expected)
    if len(segments) != expected:
        print(
            f"\nstopping: {len(segments)} segments, but the script has {expected} "
            "lines. Nothing is written. The ones that look wrong:",
            file=sys.stderr,
        )
        for note in notes or ["  (none stand out -- the count is simply wrong)"]:
            print(note, file=sys.stderr)
        print(
            "\nEither adjust the knobs above and re-run, or write "
            f"{args.out / 'segments.tsv'} by hand from the list above.",
            file=sys.stderr,
        )
        return 2
    if notes:
        print("\nthe count is right, but these still look odd:", file=sys.stderr)
        for note in notes:
            print(note, file=sys.stderr)

    tsv = args.out / "segments.tsv"
    if tsv.exists() and not args.force:
        print(
            f"\n{tsv} already exists and may have been edited by hand; "
            "not overwriting it. Pass --force to replace it.",
            file=sys.stderr,
        )
    else:
        write_segments_tsv(tsv, segments, ids)
        print(f"\nwrote {tsv}")

    alignment = args.out / "alignment.json"
    alignment.write_text(
        json.dumps(
            {
                "sample_rate": sr,
                "close": {"source": str(close_src), "wav": str(close_wav), **asdict(clap_c)},
                "far": {"source": str(far_src), "wav": str(far_wav), **asdict(clap_f)},
                "drift": {**asdict(drift), "drift": drift.drift, "ppm": drift.ppm},
                "segment_config": asdict(cfg),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {alignment}")
    return 0


def _only_match(directory: Path, stem: str) -> Path:
    """Find ``close.*`` or ``far.*`` without caring which format the phone used."""
    if not directory.exists():
        raise SystemExit(
            f"{directory} does not exist. Put the two recordings there as "
            f"{stem}.<ext> (m4a, wav, mp3 -- anything ffmpeg reads)."
        )
    found = sorted(p for p in directory.iterdir() if p.stem == stem and p.is_file())
    if not found:
        raise SystemExit(f"no {stem}.* in {directory}")
    if len(found) > 1:
        raise SystemExit(
            f"several candidates for {stem} in {directory}: "
            + ", ".join(p.name for p in found)
            + " -- pass --close/--far explicitly"
        )
    return found[0]


if __name__ == "__main__":
    raise SystemExit(main())
