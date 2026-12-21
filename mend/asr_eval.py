"""Score the ASR pilot: what Whisper did, what Mend did, and who lost the price.

Five systems over the same thirty lines:

===============================  =====  ===
System                           Close  Far
===============================  =====  ===
Whisper only                       x     x
Whisper, then Mend                 x     x
Perfect transcript, then Mend      x     -
===============================  =====  ===

The last one is the control: the gold transcript of what was actually said, fed
to the same cleanup model. Anything Mend gets wrong there, it would have got
wrong without a microphone in the room.

What is reused from ``mend.evaluate`` and what is not
-----------------------------------------------------

Reused as-is, because they are about strings and not about where a string came
from: ``word_tokens``, ``normalize_ws``, ``exact_match`` and ``_edit_counts``
(the per-row WER counts, kept per row so the bootstrap can resample lines).

**Not** reused: ``repair_resolved``. It asks whether the reparandum is gone and
then whether *every* gold word survived -- ``if gold - out: return False``. On a
transcript that is wrong. When Whisper writes "hallway" as "hall way", the
corrected material never reached Mend, and ``repair_resolved`` charges the
resulting failure to Mend. With one transcription stage in front of the
cleanup, a metric cannot treat a missing gold word as a cleanup error without
first asking whether the word was ever there. So the buckets below condition on
what the recogniser actually delivered. The old metric is still computed, and
reported beside the new one, so the size of the misattribution is visible
rather than asserted.

``filler_removal_counts`` is also left out. It derives how many fillers *should*
have been deleted from the input/gold difference, and here the input is a
transcript from which Whisper may already have removed them, so its gold count
is wrong in exactly the cases that matter.

The four buckets
----------------

Every one of the sixteen self-correction lines lands in exactly one, per chain:

``resolved_by_whisper``
    the corrected material is in the transcript and the abandoned material is
    already gone -- Whisper tidied the speech before Mend saw it.
``resolved_by_mend``
    Whisper kept both attempts; Mend removed the abandoned one and kept the
    correction.
``unresolved``
    Whisper kept both attempts and so did Mend, or Mend dropped the correction.
``lost_to_asr``
    the corrected material is not in the transcript at all, so no cleanup model
    could have produced the right answer. Not Mend's failure, and not counted
    as one.

Usage::

    python -m mend.asr_eval --report outputs/asr_pilot.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mend.asr_numbers import canonical_numbers, numeric_values
from mend.evaluate import _edit_counts, exact_match, repair_resolved, word_tokens

SELF_CORRECTION = ("price_repair", "word_repair")
CATEGORIES = ("price_repair", "word_repair", "filler", "control")

BUCKETS = ("resolved_by_whisper", "resolved_by_mend", "unresolved", "lost_to_asr")

BUCKET_LABELS = {
    "resolved_by_whisper": "already resolved by Whisper",
    "resolved_by_mend": "resolved by Mend",
    "unresolved": "still unresolved",
    "lost_to_asr": "lost -- Whisper misheard the words",
}


# --------------------------------------------------------------------------
# tokens
# --------------------------------------------------------------------------


def canon_tokens(text: str) -> List[str]:
    """Scoring tokens with every numeral in one form.

    ``word_tokens`` from the main evaluator, applied after number
    canonicalisation so that "twelve thousand", "12,000" and "$12,000" are the
    same token on both sides of every comparison.
    """
    return word_tokens(canonical_numbers(text))


def canon_counts(text: str) -> Counter:
    return Counter(canon_tokens(text))


def discriminating(row: dict) -> Tuple[Counter, Counter]:
    """What tells the abandoned attempt apart from the corrected one.

    A real self-repair usually shares most of its words between the two
    attempts -- "four thousand eight hundred, I mean four thousand two hundred"
    differs in one word out of four. Asking whether "the reparandum is gone"
    over the whole span would be unanswerable; asking it over the words unique
    to each side is exactly the right question. Number canonicalisation does
    most of the work here: after it, that example differs in ``4800`` against
    ``4200`` and nothing else.
    """
    rep = canon_counts(row.get("reparandum") or "")
    fix = canon_counts(row.get("repair") or "")
    return rep - fix, fix - rep


# --------------------------------------------------------------------------
# per-line verdicts
# --------------------------------------------------------------------------


@dataclass
class LineScore:
    id: str
    category: str
    speaker: str
    transcript: str
    output: str
    bucket: Optional[str] = None
    bucket_detail: str = ""
    legacy_repair_ok: Optional[bool] = None
    prices_ok: Optional[bool] = None
    price_detail: str = ""
    deleted_good: int = 0
    good_words: int = 0
    deleted_words: List[str] = field(default_factory=list)
    exact: bool = False
    asr_edits: int = 0
    asr_ref: int = 0
    e2e_edits: int = 0
    e2e_ref: int = 0


def _surviving(counts: Counter, wanted: Counter, allowance: Counter) -> Counter:
    """Copies of ``wanted`` in ``counts`` beyond what the target legitimately has.

    "Is the abandoned word gone?" cannot be asked as "is it absent": the same
    word often appears in the corrected sentence for an unrelated reason. The
    question is whether there are *more* copies than the target wants.
    """
    out: Counter = Counter()
    for word, n in wanted.items():
        extra = counts.get(word, 0) - allowance.get(word, 0)
        if extra > 0:
            out[word] = min(n, extra)
    return out


def _missing(counts: Counter, wanted: Counter) -> Counter:
    out: Counter = Counter()
    for word, n in wanted.items():
        short = n - counts.get(word, 0)
        if short > 0:
            out[word] = short
    return out


def reshaped_reparandum(row: dict, transcript: str) -> List[str]:
    """Numbers in the transcript that nobody in the room said.

    On a price line the script records every value uttered, so a number outside
    both lists is proof the recogniser transformed something rather than hearing
    it -- "fifteen thousand" written as "115,000", "thirtieth" as "13th". The
    abandoned attempt is then still in the transcript, wearing a different
    number, and cleanup still has to remove it.

    There is no equivalent test for a word repair: nothing says which words the
    speaker could not have used. Those rely on the editing-phrase clue below.

    The baseline is every number in the scripted line, not just the two price
    fields. Canonicalisation turns "that one" into ``1`` by design, so a line
    like L21 -- "the efficiency rating on that one is ninety two percent" --
    puts a ``1`` in the transcript that the price fields know nothing about.
    Reading the whole scripted line keeps that from being reported as a number
    nobody said.
    """
    spoken = (
        set(row["prices"])
        | set(row["prices_abandoned"])
        | set(numeric_values(row["disfluent"]))
    )
    if not spoken:
        return []
    return sorted({v for v in numeric_values(transcript) if v not in spoken})


def classify(row: dict, transcript: str, output: str) -> Tuple[str, str]:
    """Put one self-correction line in exactly one bucket, with the reason.

    The order of the questions is the whole design, so it is worth stating:

    1. Did the *correction* reach the transcript? If not, no cleanup model could
       have produced the right answer, and the line is lost to the recogniser.
    2. Is the *abandoned* attempt in the transcript -- in its own words, or
       reshaped into a number nobody said? If not, the recogniser tidied the
       speech before cleanup saw it.
    3. Otherwise cleanup had work to do, and either did it or did not.
    """
    rep_only, fix_only = discriminating(row)
    gold = canon_counts(row["clean"])
    t = canon_counts(transcript)
    m = canon_counts(output)

    missing_from_t = _missing(t, fix_only)
    if missing_from_t:
        return "lost_to_asr", (
            "the transcript is missing the corrected words "
            + ", ".join(sorted(missing_from_t))
        )

    # The abandoned attempt as the transcript actually renders it. A reshaped
    # number stands in for the words it replaced: the material is still there to
    # be removed, so whoever removes it gets the credit and whoever leaves it
    # gets the failure. Treating a reshaping as a disappearance would credit the
    # recogniser for a tidy-up it never performed.
    stray = reshaped_reparandum(row, transcript)
    abandoned = Counter(rep_only)
    note = ""
    if stray:
        abandoned.update(canon_counts(" ".join(stray)))
        note = (
            "; the recogniser wrote " + ", ".join(stray) + ", which nobody said, "
            "so the abandoned " + ", ".join(sorted(rep_only))
            + " was reshaped rather than dropped"
        )

    rep_in_t = _surviving(t, abandoned, gold)
    if not rep_in_t:
        why = "the transcript already has no " + ", ".join(sorted(rep_only))
        # A recogniser that really dropped the abandoned attempt usually drops
        # its editing phrase with it, so any surviving part of that phrase is
        # worth an ear. Requiring the whole phrase missed "no wait" written as
        # "no way" -- exactly the case where the words were mangled rather than
        # removed. Flagged, not re-bucketed: the transcript cannot settle this,
        # the recording can.
        editing = canon_counts(row.get("interregnum") or "")
        surviving_editing = {w for w in editing if t.get(w, 0) > gold.get(w, 0)}
        if surviving_editing:
            why += (
                "; but " + ", ".join(sorted(surviving_editing))
                + " of the editing phrase is still there, so Whisper may have "
                "misheard the abandoned words rather than dropped them -- check by ear"
            )
        return "resolved_by_whisper", why

    rep_in_m = _surviving(m, abandoned, gold)
    missing_from_m = _missing(m, fix_only)
    if rep_in_m:
        return "unresolved", (
            "the abandoned " + ", ".join(sorted(rep_in_m)) + " survives cleanup" + note
        )
    if missing_from_m:
        return "unresolved", (
            "cleanup removed the abandoned words and the correction "
            + ", ".join(sorted(missing_from_m))
            + " with them" + note
        )
    return "resolved_by_mend", (
        "cleanup removed " + ", ".join(sorted(rep_in_t)) + " and kept the correction"
        + note
    )


def price_verdict(row: dict, output: str) -> Tuple[bool, str]:
    """Did the intended price survive and the abandoned one go?"""
    present = set(numeric_values(output))
    missing = [p for p in row["prices"] if p not in present]
    lingering = [p for p in row["prices_abandoned"] if p in present]
    if missing and lingering:
        return False, f"missing {', '.join(missing)}; still carries {', '.join(lingering)}"
    if missing:
        return False, f"the intended {', '.join(missing)} is not in the output"
    if lingering:
        return False, f"the abandoned {', '.join(lingering)} is still there"
    return True, "intended price present, abandoned one gone"


def deleted_good_words(row: dict, transcript: str, output: str) -> Tuple[Counter, int]:
    """Words in both the clean reference and the transcript, missing after Mend.

    Restricting to the intersection is the point. A word Whisper never produced
    cannot have been deleted by Mend, and a word the reference does not want
    was *supposed* to go, so neither belongs in an over-deletion count.
    """
    available = canon_counts(row["clean"]) & canon_counts(transcript)
    return _missing(canon_counts(output), available), sum(available.values())


def score_line(row: dict, transcript: str, output: str) -> LineScore:
    gold = row["clean"]
    said = row["disfluent"]
    deleted, good = deleted_good_words(row, transcript, output)
    score = LineScore(
        id=row["id"],
        category=row["category"],
        speaker=row["speaker"],
        transcript=transcript,
        output=output,
        deleted_good=sum(deleted.values()),
        good_words=good,
        deleted_words=sorted(deleted.elements()),
        exact=exact_match(canonical_numbers(output), canonical_numbers(gold)),
    )
    score.asr_edits, score.asr_ref = _edit_counts(
        " ".join(canon_tokens(transcript)), " ".join(canon_tokens(said))
    )
    score.e2e_edits, score.e2e_ref = _edit_counts(
        " ".join(canon_tokens(output)), " ".join(canon_tokens(gold))
    )
    if row["category"] in SELF_CORRECTION:
        score.bucket, score.bucket_detail = classify(row, transcript, output)
        # The metric the main evaluator would have used, kept for comparison
        # only; see the module docstring for why it is not the headline.
        score.legacy_repair_ok = repair_resolved(
            {
                "disfluent": canonical_numbers(transcript),
                "clean": canonical_numbers(gold),
            },
            canonical_numbers(output),
        )
    if row["prices"] or row["prices_abandoned"]:
        score.prices_ok, score.price_detail = price_verdict(row, output)
    return score


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------


def bootstrap_ratio(
    num: Sequence[float], den: Sequence[float], draws: int = 2000, seed: int = 13
) -> Optional[Tuple[float, float]]:
    """95% percentile interval for ``sum(num)/sum(den)``, resampling lines.

    Lines are the unit of resampling, as sentences are in the main evaluator: a
    line is what was independently performed, and the several words inside one
    are not independent of each other. Thirty lines gives a wide interval, which
    is the honest answer and the reason the report leads with counts.
    """
    import numpy as np

    n = len(num)
    if n == 0 or draws <= 0:
        return None
    a = np.asarray(num, dtype=float)
    b = np.asarray(den, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    totals = b[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = np.where(totals > 0, a[idx].sum(axis=1) / np.maximum(totals, 1e-12), np.nan)
    ratios = ratios[~np.isnan(ratios)]
    if ratios.size == 0:
        return None
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return float(lo), float(hi)


@dataclass
class Count:
    """A count out of a total, with an interval over lines."""

    k: int
    n: int
    lo: Optional[float] = None
    hi: Optional[float] = None

    @property
    def rate(self) -> float:
        return self.k / self.n if self.n else float("nan")

    def __str__(self) -> str:
        if not self.n:
            return "n/a"
        text = f"{self.k} of {self.n}"
        if self.lo is not None:
            text += f" ({self.rate:.2f} [{self.lo:.2f}, {self.hi:.2f}])"
        else:
            text += f" ({self.rate:.2f})"
        return text


def _count(flags: Sequence[bool], draws: int, seed: int) -> Count:
    ones = [1.0 if f else 0.0 for f in flags]
    ci = bootstrap_ratio(ones, [1.0] * len(ones), draws, seed)
    return Count(int(sum(ones)), len(ones), *(ci or (None, None)))


@dataclass
class SystemScore:
    label: str
    lines: List[LineScore]
    #: False for the Whisper-only columns, where the output *is* the transcript.
    #: Their over-deletion count is structurally zero, and printing it as a zero
    #: would read as "Mend deleted nothing" rather than "Mend never ran".
    has_cleanup: bool = True
    buckets: Dict[str, Count] = field(default_factory=dict)
    legacy_repair: Optional[Count] = None
    prices: Optional[Count] = None
    deleted_good: int = 0
    good_words: int = 0
    deleted_control: int = 0
    good_control: int = 0
    lines_with_deletion: Optional[Count] = None
    asr_wer: float = float("nan")
    e2e_wer: float = float("nan")
    asr_wer_ci: Optional[Tuple[float, float]] = None
    e2e_wer_ci: Optional[Tuple[float, float]] = None
    exact: Optional[Count] = None


def score_system(
    label: str,
    rows: Sequence[dict],
    transcripts: Sequence[str],
    outputs: Sequence[str],
    draws: int = 2000,
    seed: int = 13,
    has_cleanup: bool = True,
) -> SystemScore:
    lines = [score_line(r, t, o) for r, t, o in zip(rows, transcripts, outputs)]
    out = SystemScore(label=label, lines=lines, has_cleanup=has_cleanup)

    repairs = [ls for ls in lines if ls.bucket is not None]
    for bucket in BUCKETS:
        out.buckets[bucket] = _count([ls.bucket == bucket for ls in repairs], draws, seed)
    out.legacy_repair = _count(
        [bool(ls.legacy_repair_ok) for ls in repairs if ls.legacy_repair_ok is not None],
        draws, seed,
    )

    priced = [ls for ls in lines if ls.prices_ok is not None]
    out.prices = _count([bool(ls.prices_ok) for ls in priced], draws, seed)

    out.deleted_good = sum(ls.deleted_good for ls in lines)
    out.good_words = sum(ls.good_words for ls in lines)
    controls = [ls for ls in lines if ls.category == "control"]
    out.deleted_control = sum(ls.deleted_good for ls in controls)
    out.good_control = sum(ls.good_words for ls in controls)
    out.lines_with_deletion = _count([ls.deleted_good > 0 for ls in lines], draws, seed)

    asr_e = [ls.asr_edits for ls in lines]
    asr_r = [ls.asr_ref for ls in lines]
    e2e_e = [ls.e2e_edits for ls in lines]
    e2e_r = [ls.e2e_ref for ls in lines]
    out.asr_wer = sum(asr_e) / sum(asr_r) if sum(asr_r) else float("nan")
    out.e2e_wer = sum(e2e_e) / sum(e2e_r) if sum(e2e_r) else float("nan")
    out.asr_wer_ci = bootstrap_ratio(asr_e, asr_r, draws, seed)
    out.e2e_wer_ci = bootstrap_ratio(e2e_e, e2e_r, draws, seed)
    out.exact = _count([ls.exact for ls in lines], draws, seed)
    return out


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------


def load_script(path: Path) -> List[dict]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"{path} is empty")
    return rows


def load_transcript(path: Path) -> Dict[str, str]:
    if not path.exists():
        raise SystemExit(
            f"no {path}. Run `python -m mend.asr_whisper` first."
        )
    out: Dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["id"]] = row["text"]
    return out


def aligned(rows: Sequence[dict], transcript: Dict[str, str], name: str) -> List[str]:
    missing = [r["id"] for r in rows if r["id"] not in transcript]
    if missing:
        raise SystemExit(
            f"{name} has no transcript for {', '.join(missing)} -- the script and "
            "segments.tsv have drifted apart"
        )
    return [transcript[r["id"]] for r in rows]


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def _wer(value: float, ci: Optional[Tuple[float, float]]) -> str:
    if value != value:  # nan
        return "n/a"
    text = f"{value:.3f}"
    if ci:
        text += f" [{ci[0]:.3f}, {ci[1]:.3f}]"
    return text


def render(
    systems: Sequence[SystemScore],
    rows: Sequence[dict],
    label: str = "",
    draws: int = 0,
) -> str:
    """The pilot report, as markdown."""
    n_repair = sum(1 for r in rows if r["category"] in SELF_CORRECTION)
    n_price = sum(1 for r in rows if r["prices"] or r["prices_abandoned"])
    n_control = sum(1 for r in rows if r["category"] == "control")
    out: List[str] = []
    if label:
        out += [f"**{label}**", ""]
    out += [
        f"{len(rows)} scripted lines, two speakers, one room. "
        f"{n_repair} carry a self-correction, {n_price} carry a price, "
        f"{n_control} are controls with nothing to fix.",
        "",
        "## The table",
        "",
        "| | " + " | ".join(s.label for s in systems) + " |",
        "|---|" + "|".join("---" for _ in systems) + "|",
    ]

    def row(name: str, values: Sequence[str]) -> None:
        out.append(f"| {name} | " + " | ".join(values) + " |")

    for bucket in BUCKETS:
        row(
            BUCKET_LABELS[bucket],
            [str(s.buckets.get(bucket, Count(0, 0))) for s in systems],
        )
    row("**prices correct**", [f"**{s.prices}**" for s in systems])
    row(
        "good words deleted by Mend",
        [f"{s.deleted_good} of {s.good_words}" if s.has_cleanup else "--" for s in systems],
    )
    row(
        f"&nbsp;&nbsp;of which on the {n_control} controls",
        [f"{s.deleted_control} of {s.good_control}" if s.has_cleanup else "--"
         for s in systems],
    )
    row(
        "lines with any deletion",
        [str(s.lines_with_deletion) if s.has_cleanup else "--" for s in systems],
    )
    row("WER, transcript against what was said", [_wer(s.asr_wer, s.asr_wer_ci) for s in systems])
    row("WER, output against what was meant", [_wer(s.e2e_wer, s.e2e_wer_ci) for s in systems])
    row("exact match", [str(s.exact) for s in systems])
    row(
        "`evaluate.repair_resolved` (not the headline)",
        [str(s.legacy_repair) for s in systems],
    )
    widths = [
        s.buckets[b].hi - s.buckets[b].lo
        for s in systems for b in BUCKETS
        if s.buckets[b].lo is not None
    ]
    spread = (
        f" The bucket intervals here span {min(widths):.2f} to {max(widths):.2f}."
        if widths else ""
    )
    out += [
        "",
        "Counts are the headline and the bracketed ranges are 95% percentile "
        + (f"bootstrap intervals over {draws} resamples " if draws else "bootstrap intervals ")
        + f"of the **lines**. {len(rows)} lines cannot support a strong claim about "
        "anything, and two systems whose intervals overlap are not separated by "
        "this pilot." + spread,
        "",
        "The last row is what `mend.evaluate.repair_resolved` would have said. It "
        "treats any missing gold word as a cleanup failure, so every word Whisper "
        "misheard is charged to Mend. The four buckets above it condition on what "
        "the recogniser actually delivered; the gap between the two rows is the "
        "size of that misattribution.",
        "",
    ]
    return "\n".join(out)


def render_lines(systems: Sequence[SystemScore], rows: Sequence[dict]) -> str:
    """Every line of every system, for reading by eye."""
    by_id = {r["id"]: r for r in rows}
    out: List[str] = ["## Every line", ""]
    for i, sid in enumerate([r["id"] for r in rows]):
        row = by_id[sid]
        out.append(f"### {sid} ({row['speaker']}, {row['category']})")
        out.append("```")
        out.append(f"said  {row['disfluent']}")
        out.append(f"meant {row['clean']}")
        for system in systems:
            ls = system.lines[i]
            out.append(f"--- {system.label}")
            out.append(f"asr   {ls.transcript}")
            if system.has_cleanup:
                out.append(f"mend  {ls.output}")
            notes = []
            if ls.bucket:
                notes.append(f"{BUCKET_LABELS[ls.bucket]} ({ls.bucket_detail})")
            if ls.prices_ok is not None:
                notes.append(("price ok: " if ls.prices_ok else "PRICE WRONG: ") + ls.price_detail)
            if ls.deleted_words:
                notes.append("deleted good words: " + ", ".join(ls.deleted_words))
            for note in notes:
                out.append(f"      {note}")
        out.append("```")
        out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", type=Path, default=Path("data/asr/script.jsonl"))
    ap.add_argument("--transcripts", type=Path, default=Path("outputs/asr"))
    ap.add_argument("--out", type=Path, default=Path("outputs/asr"))
    ap.add_argument("--report", type=Path, default=None, help="write the markdown here")
    ap.add_argument("--model", type=Path, default=Path("outputs/model"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument(
        "--devices", nargs="*", default=["close", "far"],
        help="which recordings to score",
    )
    ap.add_argument(
        "--label", default="",
        help='banner for the report, e.g. "DRY RUN -- synthetic speech"',
    )
    ap.add_argument(
        "--no-perfect", dest="perfect", action="store_false",
        help="skip the perfect-transcript control column",
    )
    args = ap.parse_args(argv)

    rows = load_script(args.script)
    transcripts = {
        name: aligned(rows, load_transcript(args.transcripts / f"transcript_{name}.jsonl"), name)
        for name in args.devices
    }

    from mend.asr_model import ensure_mend_model, mend_clean
    from mend.evaluate import load_model

    bundle = load_model(ensure_mend_model(args.model), args.device)
    cleaned = {}
    for name, texts in transcripts.items():
        print(f"cleaning {name}", file=sys.stderr)
        cleaned[name] = mend_clean(texts, batch=args.batch, model_bundle=bundle)
    perfect = None
    if args.perfect:
        print("cleaning the perfect transcript", file=sys.stderr)
        perfect = mend_clean(
            [r["disfluent"] for r in rows], batch=args.batch, model_bundle=bundle
        )

    systems: List[SystemScore] = []
    for name in args.devices:
        systems.append(
            score_system(
                f"Whisper only ({name})", rows, transcripts[name], transcripts[name],
                args.bootstrap, args.seed, has_cleanup=False,
            )
        )
    for name in args.devices:
        systems.append(
            score_system(
                f"Whisper + Mend ({name})", rows, transcripts[name], cleaned[name],
                args.bootstrap, args.seed,
            )
        )
    if perfect is not None:
        systems.append(
            score_system(
                "Perfect transcript + Mend", rows,
                [r["disfluent"] for r in rows], perfect,
                args.bootstrap, args.seed,
            )
        )

    report = render(systems, rows, args.label, args.bootstrap)
    print(report)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot_lines.md").write_text(
        (f"**{args.label}**\n\n" if args.label else "") + render_lines(systems, rows)
    )
    (args.out / "pilot.json").write_text(
        json.dumps(
            {
                "label": args.label,
                "script": str(args.script),
                "systems": [
                    {
                        "label": s.label,
                        "buckets": {k: {"k": v.k, "n": v.n, "lo": v.lo, "hi": v.hi}
                                    for k, v in s.buckets.items()},
                        "prices": {"k": s.prices.k, "n": s.prices.n,
                                   "lo": s.prices.lo, "hi": s.prices.hi},
                        "deleted_good": s.deleted_good,
                        "good_words": s.good_words,
                        "deleted_control": s.deleted_control,
                        "good_control": s.good_control,
                        "asr_wer": s.asr_wer,
                        "e2e_wer": s.e2e_wer,
                        "legacy_repair": {"k": s.legacy_repair.k, "n": s.legacy_repair.n},
                        "lines": [
                            {
                                "id": ls.id, "category": ls.category,
                                "transcript": ls.transcript, "output": ls.output,
                                "bucket": ls.bucket, "bucket_detail": ls.bucket_detail,
                                "prices_ok": ls.prices_ok, "price_detail": ls.price_detail,
                                "deleted_words": ls.deleted_words,
                            }
                            for ls in s.lines
                        ],
                    }
                    for s in systems
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(f"wrote {args.out / 'pilot.json'} and {args.out / 'pilot_lines.md'}",
          file=sys.stderr)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report)
        print(f"wrote {args.report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
