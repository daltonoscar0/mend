"""Find the line boundaries by aligning Whisper's words to the script.

The energy gate in ``asr_audio`` cannot segment a recording made with a
television on. The room floor sat at -48 dB against speech at -20, the speakers
ran lines together, and roughly a dozen of the twenty-nine inter-line
boundaries were not present as energy minima at all. Three different threshold
settings produced exactly thirty runs and all three were coincidences, each
splitting some lines and joining others.

So the boundaries come from somewhere else. Whisper transcribes the whole
recording once with word-level timestamps, and that word sequence is aligned
against the thirty scripted lines concatenated end to end. Each line's
boundaries are the timestamps of the first and last recognised word that landed
inside it.

**The anchor is the script, not Whisper.** This is not "trust the recogniser to
say where the lines are" -- the alignment is to text we wrote and the speakers
read, so a misheard word is a local mismatch that the words either side pull
back into place. A recogniser that drops a line entirely cannot be rescued this
way, and that case is detected and reported rather than papered over.

The transcripts used for *scoring* are still produced by ``asr_whisper``,
decoding each clip separately. This pass only decides where the clips begin and
end. Keeping the two apart matters: if one pass did both, a line whose boundary
was wrong would be scored against the transcript that put it there.

    python -m mend.asr_align --clap-close 13.2 --clap-far 10.3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mend.asr_audio import (
    SAMPLE_RATE,
    Segment,
    check_drift,
    find_clap,
    read_wav,
    to_wav,
    write_segments_tsv,
)

#: Match, mismatch and gap scores for the alignment. A mismatch has to cost
#: more than a gap or the aligner will happily pair unrelated words rather than
#: admit the recogniser inserted or dropped one.
MATCH = 1.0
PARTIAL = 0.5
MISMATCH = -1.0
GAP = -0.6

#: A line counts as confidently located when at least this fraction of its
#: words were recognised and aligned inside it. Half is deliberately
#: forgiving: the boundary only needs the first and last matched word, so a
#: line can be placed correctly while the recogniser mangles its middle.
CONFIDENT_COVERAGE = 0.5


# --------------------------------------------------------------------------
# tokens
# --------------------------------------------------------------------------


def norm(word: str) -> str:
    """One word, comparable: lowercase, apostrophes kept, everything else gone."""
    keep = [c for c in word.lower() if c.isalnum() or c == "'"]
    return "".join(keep).strip("'")


def similarity(a: str, b: str) -> float:
    """How much to reward pairing these two words.

    Exact match is the common case. The partial credit is for the recogniser's
    near misses -- "upstairs" against "upstair", "neighbours" against
    "neighbors" -- which should still anchor the alignment rather than being
    treated as two unrelated words.
    """
    if not a or not b:
        return MISMATCH
    if a == b:
        return MATCH
    # Numbers get no partial credit. 12000 and 13500 share a leading digit and
    # a length, and letting them half-match would anchor a price repair on the
    # wrong attempt -- the one error this whole pilot is built to measure.
    if a.isdigit() or b.isdigit():
        return MISMATCH
    if len(a) >= 4 and len(b) >= 4:
        if a.startswith(b[:4]) or b.startswith(a[:4]):
            return PARTIAL
    return MISMATCH


# --------------------------------------------------------------------------
# numbers, which the word-timestamp extractor splits into pieces
# --------------------------------------------------------------------------

_FRAGMENT = re.compile(r"^,\d{3}")


def merge_number_fragments(words: Sequence[dict]) -> List[dict]:
    """Glue ``$10`` + ``,000.`` back into one token.

    Whisper writes a spoken "ten thousand" as ``$10,000`` and then the
    word-timestamp extractor hands it back split across two entries, because it
    splits on whitespace and the numeral contains none. Left alone, neither
    half matches anything: ``$10`` normalises to ``10`` and ``,000.`` to
    ``000``, against a reference that says "ten thousand".
    """
    out: List[dict] = []
    for word in words:
        text = word["word"].strip()
        if out and _FRAGMENT.match(text):
            previous = out[-1]
            if previous["word"].strip().rstrip(".,")[-1:].isdigit():
                previous["word"] = previous["word"].strip() + text
                previous["end"] = word["end"]
                continue
        out.append(dict(word))
    return out


def canonical_stream(words: Sequence[dict]) -> List[dict]:
    """Recognised words with numerals in one canonical form, timestamps kept.

    A numeral spoken as several words collapses to one token spanning all of
    them, so "twelve thousand" and ``$12,000`` end up as the same single token
    ``12000`` whichever way the recogniser chose to write it. Without this the
    aligner cannot match a number at all, and the price lines -- the ones the
    whole pilot is about -- are exactly the lines full of numbers.
    """
    from mend.asr_numbers import _TRAIL, _run_at, rewrite_written

    merged = merge_number_fragments(words)
    pieces: List[Tuple[str, int]] = []
    for i, word in enumerate(merged):
        text = word["word"].strip()
        written = rewrite_written(text)
        if written is not None:
            pieces.extend((part, i) for part in written)
        else:
            pieces.append((text, i))

    lowered = [_TRAIL.sub("", text.lower()).strip(".,;:!?\"'()[]") for text, _ in pieces]
    out: List[dict] = []
    i = 0
    while i < len(pieces):
        value, width = _run_at(lowered, i)
        if value is not None and width:
            sources = {pieces[k][1] for k in range(i, i + width)}
            out.append({
                "word": str(value),
                "start": min(merged[s]["start"] for s in sources),
                "end": max(merged[s]["end"] for s in sources),
            })
            i += width
            continue
        token = norm(pieces[i][0])
        if token:
            source = merged[pieces[i][1]]
            out.append({"word": token, "start": source["start"], "end": source["end"]})
        i += 1
    return out


def canonical_reference(text: str) -> List[str]:
    """Scripted words with numerals collapsed the same way."""
    from mend.asr_numbers import canonical_numbers

    return [t for t in (norm(w) for w in canonical_numbers(text).split()) if t]


# --------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> List[Tuple[Optional[int], Optional[int]]]:
    """Needleman-Wunsch over word tokens.

    Returns the traceback as ``(reference index, hypothesis index)`` pairs,
    either of which is None for a gap. Global alignment rather than local: both
    sequences are the whole take, so every reference word should find its place
    or be explicitly unmatched.
    """
    import numpy as np

    n, m = len(reference), len(hypothesis)
    score = np.zeros((n + 1, m + 1), dtype=np.float64)
    score[:, 0] = np.arange(n + 1) * GAP
    score[0, :] = np.arange(m + 1) * GAP
    # 0 = diagonal, 1 = up (reference gap), 2 = left (hypothesis gap)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    back[:, 0] = 1
    back[0, :] = 2

    for i in range(1, n + 1):
        ref = reference[i - 1]
        row, prev = score[i], score[i - 1]
        brow = back[i]
        for j in range(1, m + 1):
            diag = prev[j - 1] + similarity(ref, hypothesis[j - 1])
            up = prev[j] + GAP
            left = row[j - 1] + GAP
            best = max(diag, up, left)
            row[j] = best
            brow[j] = 0 if best == diag else (1 if best == up else 2)

    pairs: List[Tuple[Optional[int], Optional[int]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i, j]
        if i > 0 and j > 0 and move == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and move == 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


# --------------------------------------------------------------------------
# turning an alignment into line boundaries
# --------------------------------------------------------------------------


@dataclass
class LineSpan:
    id: str
    start: float
    end: float
    matched: int
    words: int
    #: recognised words that landed in this line, for the by-eye check
    heard: str = ""

    @property
    def coverage(self) -> float:
        return self.matched / self.words if self.words else 0.0


def line_spans(
    rows: Sequence[dict], words: Sequence[dict]
) -> Tuple[List[LineSpan], List[str]]:
    """Map each scripted line onto the stretch of audio that contains it.

    ``words`` is the recogniser's output, each entry carrying ``word``,
    ``start`` and ``end``.
    """
    reference: List[str] = []
    owner: List[int] = []  # which line each reference word belongs to
    for idx, row in enumerate(rows):
        for token in canonical_reference(row["disfluent"]):
            reference.append(token)
            owner.append(idx)

    # Both sides go through the same number canonicalisation, so "ten thousand"
    # and "$10,000" are one token either way round.
    stream = canonical_stream(words)
    hypothesis = [w["word"] for w in stream]
    pairs = align(reference, hypothesis)

    hits: Dict[int, List[int]] = {i: [] for i in range(len(rows))}
    for ref_i, hyp_j in pairs:
        if ref_i is None or hyp_j is None:
            continue
        if similarity(reference[ref_i], hypothesis[hyp_j]) <= 0:
            continue  # aligned but not actually the same word
        hits[owner[ref_i]].append(hyp_j)

    spans: List[LineSpan] = []
    problems: List[str] = []
    for idx, row in enumerate(rows):
        matched = sorted(hits[idx])
        total = sum(1 for o in owner if o == idx)
        if not matched:
            problems.append(
                f"  {row['id']}: not one of its {total} words was recognised -- "
                "the recogniser may have dropped the line entirely"
            )
            spans.append(LineSpan(row["id"], 0.0, 0.0, 0, total))
            continue
        start = min(stream[j]["start"] for j in matched)
        end = max(stream[j]["end"] for j in matched)
        heard = " ".join(stream[j]["word"].strip() for j in matched)
        span = LineSpan(row["id"], float(start), float(end), len(matched), total, heard)
        spans.append(span)
        if span.coverage < CONFIDENT_COVERAGE:
            problems.append(
                f"  {row['id']}: only {span.matched} of {total} words matched "
                f"({span.coverage:.0%}) -- boundary is a guess"
            )
    return spans, problems


def to_segments(
    spans: Sequence[LineSpan], clap: float, pad: float = 0.25, limit: Optional[float] = None
) -> List[Segment]:
    """Clap-relative, padded, non-overlapping boundaries.

    Padding recovers the leading consonant and trailing syllable that word
    timestamps clip off. Where padding would make two lines overlap, the
    boundary is placed at the midpoint instead: a clip that reaches into the
    next line would feed the recogniser words from a sentence it is not being
    scored against.
    """
    out: List[Segment] = []
    for i, span in enumerate(spans):
        start = span.start - pad
        end = span.end + pad
        # Clamp to the midpoint of each neighbouring gap unconditionally. The
        # earlier version only clamped when the padded edge crossed the
        # neighbour's *unpadded* span, which misses the common case: with a gap
        # smaller than twice the padding, neither edge reaches the other's span
        # yet the two padded edges still cross. That produced ten overlapping
        # clips out of thirty, each carrying the next line's opening words into
        # a transcript scored against a different sentence.
        if i > 0:
            start = max(start, (spans[i - 1].end + span.start) / 2)
        if i + 1 < len(spans):
            end = min(end, (span.end + spans[i + 1].start) / 2)
        start = max(0.0, start - clap)
        end = max(start + 0.05, end - clap)
        if limit is not None:
            end = min(end, limit)
        out.append(Segment(start, end))
    return out


# --------------------------------------------------------------------------
# the recogniser pass
# --------------------------------------------------------------------------


def word_timestamps(
    wav: Path, model_id: str, device: Optional[str] = None, batch: int = 2
) -> List[dict]:
    """Whisper over a whole recording, with a timestamp on every word.

    Long-form decoding is memory-hungry in a way per-clip decoding is not: a
    30-second chunk is 1500 encoder positions, and the attention matrix over
    them is quadratic. The eager attention path materialises the whole thing,
    which asked 19 GiB of an MPS device and fell over; scaled dot-product
    attention does not materialise it at all. Batch defaults low for the same
    reason -- this pass runs once over two minutes of audio, so there is
    nothing to gain from a big batch and a crash to lose.
    """
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    from mend.train import pick_device

    device = device or pick_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa"
    )
    model.to(device).eval()
    torch.set_grad_enabled(False)

    from mend.asr_whisper import language_kwargs

    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=30,
        stride_length_s=5,
        batch_size=batch,
        device=device,
        torch_dtype=dtype,
    )
    samples, sr = read_wav(wav)
    generate_kwargs = {"do_sample": False, "num_beams": 1}
    generate_kwargs.update(language_kwargs(model.generation_config, model_id))
    try:
        result = asr(
            {"raw": samples, "sampling_rate": sr},
            return_timestamps="word",
            generate_kwargs=generate_kwargs,
        )
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        # Falling back rather than failing: the boundaries are needed once, and
        # a slow pass that finishes beats a fast one that does not.
        print(
            f"  {device} ran out of memory; retrying on CPU with batch 1",
            file=sys.stderr,
        )
        if device == "mps":
            torch.mps.empty_cache()
        asr.model.to("cpu")
        asr.device = torch.device("cpu")
        asr._batch_size = 1
        result = asr(
            {"raw": samples, "sampling_rate": sr},
            return_timestamps="word",
            generate_kwargs=generate_kwargs,
            batch_size=1,
        )
    out: List[dict] = []
    for chunk in result.get("chunks", []):
        start, end = chunk.get("timestamp", (None, None))
        if start is None:
            continue
        out.append(
            {
                "word": chunk["text"],
                "start": float(start),
                "end": float(end if end is not None else start),
            }
        )
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    from mend.asr_whisper import DEFAULT_ASR_MODEL

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--close", type=Path, default=None)
    ap.add_argument("--far", type=Path, default=None)
    ap.add_argument("--script", type=Path, default=Path("data/asr/script.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/asr"))
    ap.add_argument("--wav-dir", dest="wav_dir", type=Path, default=None)
    ap.add_argument("--asr-model", dest="asr_model", default=DEFAULT_ASR_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--pad", type=float, default=0.25)
    ap.add_argument("--clap-close", dest="clap_close", type=float, default=None)
    ap.add_argument("--clap-far", dest="clap_far", type=float, default=None)
    ap.add_argument("--clap-tolerance", dest="clap_tolerance", type=float, default=2.0)
    ap.add_argument("--clap-search", dest="clap_search", type=float, default=30.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--min-confident", dest="min_confident", type=int, default=27,
        help="stop if fewer lines than this are confidently located",
    )
    ap.add_argument(
        "--words-out", dest="words_out", type=Path, default=None,
        help="also save the word timestamps, for inspection",
    )
    ap.add_argument(
        "--words-in", dest="words_in", type=Path, default=None,
        help="re-align from saved word timestamps instead of transcribing again",
    )
    args = ap.parse_args(argv)

    from mend.asr_audio import _only_match

    raw = args.out / "raw"
    close_src = args.close or _only_match(raw, "close")
    far_src = args.far or _only_match(raw, "far")
    wav_dir = args.wav_dir or (args.out / "wav")

    rows = [json.loads(l) for l in args.script.read_text().splitlines() if l.strip()]

    print(f"converting to {SAMPLE_RATE} Hz mono", file=sys.stderr)
    close_wav = to_wav(close_src, wav_dir / "close.wav")
    far_wav = to_wav(far_src, wav_dir / "far.wav")
    close, sr = read_wav(close_wav)
    far, _ = read_wav(far_wav)

    clap_c = find_clap(close, sr, args.clap_search, args.clap_close, args.clap_tolerance)
    clap_f = find_clap(far, sr, args.clap_search, args.clap_far, args.clap_tolerance)
    print(
        f"clap: close {clap_c.seconds:.3f}s (+{clap_c.prominence_db:.0f} dB), "
        f"far {clap_f.seconds:.3f}s (+{clap_f.prominence_db:.0f} dB), "
        f"offset {clap_f.seconds - clap_c.seconds:+.3f}s"
    )
    drift = check_drift(close, far, sr, clap_c.sample, clap_f.sample)
    print(
        f"drift: {drift.drift * 1000:+.0f} ms across {drift.span:.0f}s "
        f"({drift.ppm:+.0f} ppm; correlation {drift.corr_start:.2f}/{drift.corr_end:.2f})"
    )

    if args.words_in:
        words = json.loads(args.words_in.read_text())
        print(f"re-using {len(words)} word timestamps from {args.words_in}", file=sys.stderr)
    else:
        print(f"transcribing the whole close recording with {args.asr_model}", file=sys.stderr)
        words = word_timestamps(close_wav, args.asr_model, args.device, args.batch)
    print(f"{len(words)} recognised words with timestamps", file=sys.stderr)
    if args.words_out:
        args.words_out.write_text(json.dumps(words, indent=2, ensure_ascii=False) + "\n")

    spans, problems = line_spans(rows, words)
    reference_words = sum(len(r["disfluent"].split()) for r in rows)
    matched = sum(s.matched for s in spans)
    print(
        f"\naligned {matched} of {reference_words} scripted words "
        f"({matched / reference_words:.0%})\n"
    )
    for span, row in zip(spans, rows):
        mark = " " if span.coverage >= CONFIDENT_COVERAGE else "?"
        print(
            f"{mark} {span.id}  {span.start:7.2f} -> {span.end:7.2f}  "
            f"({span.end - span.start:5.2f}s)  {span.matched:>2}/{span.words} words"
        )
        print(f"      said  {row['disfluent']}")
        print(f"      heard {span.heard}")

    confident = sum(1 for s_ in spans if s_.coverage >= CONFIDENT_COVERAGE)
    print(f"\n{confident} of {len(spans)} lines confidently located "
          f"(at least {CONFIDENT_COVERAGE:.0%} of their words matched)")
    if problems:
        print("\nlines whose boundary is less certain:", file=sys.stderr)
        for note in problems:
            print(note, file=sys.stderr)
    if confident < args.min_confident:
        print(
            f"\nStopping: only {confident} lines are confidently located and "
            f"{args.min_confident} were required. Nothing is written. Fix the "
            "doubtful boundaries by hand in segments.tsv, or re-record.",
            file=sys.stderr,
        )
        return 2

    limit = (len(close) / sr) - clap_c.seconds
    segments = to_segments(spans, clap_c.seconds, args.pad, limit)

    tsv = args.out / "segments.tsv"
    if tsv.exists() and not args.force:
        print(f"\n{tsv} exists; not overwriting. Pass --force.", file=sys.stderr)
    else:
        write_segments_tsv(tsv, segments, [r["id"] for r in rows])
        print(f"\nwrote {tsv}")

    alignment = args.out / "alignment.json"
    alignment.write_text(
        json.dumps(
            {
                "sample_rate": sr,
                "method": "whisper word timestamps aligned to the script",
                "asr_model": args.asr_model,
                "close": {"source": str(close_src), "wav": str(close_wav), **asdict(clap_c)},
                "far": {"source": str(far_src), "wav": str(far_wav), **asdict(clap_f)},
                "drift": {**asdict(drift), "drift": drift.drift, "ppm": drift.ppm},
                "coverage": {s.id: {"matched": s.matched, "words": s.words} for s in spans},
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {alignment}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
