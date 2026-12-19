"""Get the published cleanup model, and check what it is fed.

Two jobs, both about the Mend side of the pilot rather than the audio side.

**Fetching.** The pilot scores the published mixed model,
``daltonoscar0/mend-flan-t5-small``, which is what ``outputs/model`` points at
in a trained checkout. On a fresh one there is nothing there, so it is
downloaded. An existing ``outputs/model`` is *never* replaced, not even when it
is a symlink into a local training run: the whole value of the pilot is that it
scores a model nobody tuned against these recordings, and quietly swapping the
checkpoint underneath it would destroy that.

**Checking what reaches it.** ``mend-clean`` normalises its input with
``spoken_form``, which was written for text produced by the disfluency
injector: lowercase words, digits, no currency symbols. Whisper does not write
like that. ``python -m mend.asr_model`` prints what the normaliser does to the
strings a recogniser actually emits, so the damage is on the record before any
number in the report depends on it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from mend.clean import normalise

MEND_REPO = "daltonoscar0/mend-flan-t5-small"
DEFAULT_MODEL = Path("outputs/model")


# --------------------------------------------------------------------------
# fetching
# --------------------------------------------------------------------------


def ensure_mend_model(
    path: Path = DEFAULT_MODEL, repo_id: str = MEND_REPO, quiet: bool = False
) -> Path:
    """Return a local path to the cleanup model, downloading it if absent.

    Never overwrites. A dangling symlink is an error rather than something to
    replace, because in this repo ``outputs/model`` is normally a symlink into
    ``outputs/mixed/model`` and a dangling one means a training run moved, not
    that a download is wanted.
    """
    path = Path(path)
    if path.is_symlink() and not path.exists():
        raise SystemExit(
            f"{path} is a symlink pointing at nothing (-> {path.readlink()}). "
            "Either restore the training run it points at, or remove the symlink "
            "and re-run to download the published model."
        )
    if path.exists():
        if not quiet:
            print(f"using the model already at {path}", file=sys.stderr)
        return path

    from huggingface_hub import snapshot_download

    if not quiet:
        print(f"downloading {repo_id} into {path}", file=sys.stderr)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(path))
    return path


def mend_clean(
    texts: Sequence[str],
    model_path: Path = DEFAULT_MODEL,
    device: Optional[str] = None,
    batch: int = 16,
    model_bundle=None,
) -> List[str]:
    """Run the cleanup model over text, exactly the way ``mend-clean`` does.

    The normalisation is ``mend.clean.normalise`` and nothing else. Canonical
    numbers are *not* substituted here even though that would probably help the
    model: that would be tuning the system against these recordings, which the
    pilot is not allowed to do. Number canonicalisation happens at scoring time,
    on both sides, and nowhere near the model's input.
    """
    from mend.evaluate import load_model, run_model

    if model_bundle is None:
        model_bundle = load_model(ensure_mend_model(model_path), device)
    model, tokenizer, dev = model_bundle
    prepared = [normalise(t) for t in texts]
    return run_model(model, tokenizer, dev, prepared, batch, progress=False)


# --------------------------------------------------------------------------
# what the normaliser does to recogniser output
# --------------------------------------------------------------------------

#: Strings a recogniser really does produce for this script, plus the two the
#: brief names explicitly.
WHISPER_SHAPES: Tuple[str, ...] = (
    "$12,000",
    "10%",
    "It comes out to $12,000.",
    "The rebate is $850 if you go before June.",
    "96%",
    "rated at 96% today",
    "the 28th",
    "twenty-eighth",
    "13,500",
    "$2,500 up front",
    "No, wait until spring.",
    "It's been running like a freight train.",
    "mid-range",
    "A/C",
    "U.S.",
    "90-day",
    "1,200 sq ft",
    "-- um,",
)


def normalise_report(samples: Sequence[str] = WHISPER_SHAPES) -> List[dict]:
    """What ``normalise`` and the scoring tokeniser do to each sample."""
    from mend.evaluate import word_tokens

    rows = []
    for text in samples:
        normalised = normalise(text)
        rows.append(
            {
                "input": text,
                "normalised": normalised,
                "scored_tokens": word_tokens(normalised),
            }
        )
    return rows


#: Characters ``spoken_form`` has no rule for. It strips its set from the
#: *edges* of a token only, so an internal comma and a leading ``$`` both
#: survive, and ``%`` survives anywhere because it is not in the set at all.
UNHANDLED = ("$", "%", "/")


def describe_damage(rows: Sequence[dict]) -> List[str]:
    """One line per sample whose handling a reader should know about."""
    notes = []
    for row in rows:
        why = []
        kept = [c for c in UNHANDLED if c in row["normalised"]]
        if kept:
            why.append(
                "keeps " + ", ".join(repr(c) for c in kept)
                + ", which the model never saw in training"
            )
        if "," in row["normalised"]:
            why.append("keeps an internal comma (edge stripping only)")
        for token in row["normalised"].split():
            if "-" in token:
                why.append(
                    f"the scoring tokeniser closes {token!r} up to "
                    f"{token.replace('-', '')!r}, so it no longer matches the two "
                    "words spoken separately"
                )
        if why:
            notes.append(f"{row['input']!r}: " + "; ".join(why))
    return notes


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="What normalise() does to Whisper output")
    ap.add_argument("--fetch", action="store_true", help="also download the model")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args(argv)

    rows = normalise_report()
    print("| input | normalise() | tokens the scorer sees |")
    print("|---|---|---|")
    for row in rows:
        print(
            f"| `{row['input']}` | `{row['normalised']}` | "
            f"{' '.join(row['scored_tokens']) or '(none)'} |"
        )
    print("\nDamage worth knowing about:")
    notes = describe_damage(rows)
    for note in notes:
        print(f"  * {note}")
    if not notes:
        print("  * none")

    if args.fetch:
        ensure_mend_model(args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
