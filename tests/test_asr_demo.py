"""The demo's optional third line, and the report's honest blanks.

``sayso`` is a neighbouring project, not a dependency. The brief is specific:
print its output only if it is there *and* supports ``--domain sales``, and skip
it silently otherwise. A demo that printed an error about a tool the reader has
never heard of would be worse than one that printed two lines.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from mend.asr_demo import run_sayso, sayso_available
from mend.asr_eval import render, score_system


def fake_binary(path: Path, help_text: str, body: str = 'echo "normalised"') -> Path:
    path.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = "--help" ]; then cat <<\'EOF\'\n{help_text}\nEOF\n  exit 0\nfi\n'
        f"{body}\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


SALES_HELP = """usage: sayso normalize [--direction tts|itn] [--domain general|sales]
  --domain sales   also read the figures a salesperson says
"""

PLAIN_HELP = "usage: sayso normalize [--direction tts|itn]\n"


def test_a_missing_binary_is_simply_absent(tmp_path):
    assert sayso_available(tmp_path / "sayso") is False


def test_a_build_without_the_sales_domain_is_skipped(tmp_path):
    binary = fake_binary(tmp_path / "sayso", PLAIN_HELP)
    assert sayso_available(binary) is False


def test_a_build_with_the_sales_domain_is_used(tmp_path):
    binary = fake_binary(tmp_path / "sayso", SALES_HELP)
    assert sayso_available(binary) is True


def test_a_directory_in_the_way_does_not_raise(tmp_path):
    (tmp_path / "sayso").mkdir()
    assert sayso_available(tmp_path / "sayso") is False


def test_run_sayso_returns_its_output(tmp_path):
    # single-quoted inside the stub, or the shell expands $2 as a positional
    binary = fake_binary(tmp_path / "sayso", SALES_HELP, "echo 'It is $250 a month.'")
    assert run_sayso("It is two fifty a month.", binary) == "It is $250 a month."


def test_run_sayso_returns_none_when_the_binary_fails(tmp_path):
    binary = fake_binary(tmp_path / "sayso", SALES_HELP, "exit 3")
    assert run_sayso("anything", binary) is None


def test_run_sayso_returns_none_on_empty_output(tmp_path):
    binary = fake_binary(tmp_path / "sayso", SALES_HELP, "true")
    assert run_sayso("anything", binary) is None


# --------------------------------------------------------------------------
# the report's blanks
# --------------------------------------------------------------------------


SCRIPT = Path(__file__).resolve().parents[1] / "data" / "asr" / "script.jsonl"


def test_whisper_only_columns_do_not_report_a_deletion_count_of_zero():
    """Mend never ran there, and a printed 0 would read as "deleted nothing"."""
    rows = [json.loads(l) for l in SCRIPT.read_text().splitlines() if l.strip()]
    said = [r["disfluent"] for r in rows]
    systems = [
        score_system("Whisper only (close)", rows, said, said, draws=0, has_cleanup=False),
        score_system("Whisper + Mend (close)", rows, said, [r["clean"] for r in rows], draws=0),
    ]
    table = render(systems, rows)
    deletion_row = next(
        line for line in table.splitlines() if line.startswith("| good words deleted")
    )
    cells = [c.strip() for c in deletion_row.strip("|").split("|")]
    assert cells[1] == "--"
    assert cells[2].endswith(f"of {systems[1].good_words}")


def test_the_report_states_its_own_sample_size():
    rows = [json.loads(l) for l in SCRIPT.read_text().splitlines() if l.strip()]
    said = [r["disfluent"] for r in rows]
    table = render([score_system("x", rows, said, said, draws=0)], rows)
    assert "30 scripted lines" in table
    assert "16 carry a self-correction" in table
    assert "10 carry a price" in table
    assert "cannot support a strong claim" in table


def test_the_report_states_the_resamples_it_actually_ran():
    """It said "2000 resamples" whatever --bootstrap was given."""
    rows = [json.loads(l) for l in SCRIPT.read_text().splitlines() if l.strip()]
    said = [r["disfluent"] for r in rows]
    systems = [score_system("x", rows, said, said, draws=200)]
    table = render(systems, rows, draws=200)
    assert "200 resamples" in table
    assert "2000 resamples" not in table


def test_the_report_measures_its_interval_width_instead_of_asserting_it():
    rows = [json.loads(l) for l in SCRIPT.read_text().splitlines() if l.strip()]
    said = [r["disfluent"] for r in rows]
    systems = [score_system("x", rows, said, said, draws=200)]
    table = render(systems, rows, draws=200)
    assert "bucket intervals here span" in table
