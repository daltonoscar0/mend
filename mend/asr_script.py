"""The recording script, and the large-print sheet the speakers read from.

``data/asr/script.jsonl`` is the reference every number in the pilot is scored
against. ``data/asr/script.md`` is the same thirty lines set large, one per
screen, with the instructions for the take.

The sheet is *generated* from the reference rather than maintained beside it.
Two files holding the same thirty sentences will drift, and the way they drift
is silent: the speakers read one of them and the scorer compares against the
other, so every line would be marked against words nobody said and nothing
downstream would notice. Regenerating is one command, and a test re-renders the
sheet and compares it to the file byte for byte.

    python -m mend.asr_script            # rewrite data/asr/script.md
    python -m mend.asr_script --check    # fail if it is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

DEFAULT_SCRIPT = Path("data/asr/script.jsonl")

SPEAKER_LABELS = {"rep": "REP", "homeowner": "HOME"}

PREAMBLE = """\
# Reading script -- in-home HVAC sales visit

**30 lines. Read the big text exactly as written, including every "um", "no wait"
and "sorry".** Those are the whole point; a line read tidily is a line lost.

**Leave about two seconds of silence between lines.** The segmenter finds the
boundaries from those gaps and will not guess if it cannot.

**Start with one loud clap**, before line 1, with both devices already recording.
That clap is the only thing tying the two recordings together.

* **REP** and **HOME** alternate. Each reads only their own lines.
* Do not correct a fluffed line mid-take -- pause, and read the whole line again.
  Note which lines you re-read; the pilot needs to know.
* Normal speaking voice, normal pace. Do not slow down for the microphone.

---
"""

CLOSING = """\

## After the take

Stop both recordings, then:

* phone from the table  -> `data/asr/raw/close.<ext>`
* device from the pocket -> `data/asr/raw/far.<ext>`

Any format ffmpeg reads is fine (`.m4a`, `.wav`, `.mp3`). Nothing in
`data/asr/raw/` is committed.
"""


def load_script(path: Path = DEFAULT_SCRIPT) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def render_sheet(rows: Sequence[dict]) -> str:
    """The large-print sheet, as markdown.

    The spoken line is a level-1 heading so it renders big in anything that
    renders markdown at all, with the id and speaker small above it. Nothing
    about the annotation appears: a speaker who can see which words are the
    reparandum reads them differently.
    """
    parts: List[str] = [PREAMBLE]
    for row in rows:
        who = SPEAKER_LABELS.get(row["speaker"], row["speaker"].upper())
        parts.append(f"### {row['id']} · {who}\n")
        parts.append(f"# {row['disfluent']}\n")
        parts.append("---\n")
    parts.append(CLOSING)
    return "\n".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    ap.add_argument("--out", type=Path, default=None, help="default: script.md beside it")
    ap.add_argument(
        "--check", action="store_true",
        help="do not write; exit non-zero if the sheet is out of date",
    )
    args = ap.parse_args(argv)

    rows = load_script(args.script)
    out = args.out or args.script.with_name("script.md")
    sheet = render_sheet(rows)

    if args.check:
        current = out.read_text() if out.exists() else ""
        if current != sheet:
            print(
                f"{out} is out of date against {args.script}. "
                "Run `python -m mend.asr_script` to regenerate it.",
                file=sys.stderr,
            )
            return 1
        print(f"{out} is up to date ({len(rows)} lines)")
        return 0

    out.write_text(sheet)
    print(f"wrote {out} ({len(rows)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
