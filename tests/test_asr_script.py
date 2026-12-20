"""Invariants of the recording script.

The script is the reference for every number in the pilot, and the brief freezes
it once recording starts. These tests are what make freezing it safe: they check
that each line's annotation really describes the line, so a scoring bug cannot
be mistaken for a bad reference, and that the category mix is the one the brief
asked for.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from mend.asr_eval import SELF_CORRECTION, discriminating
from mend.asr_numbers import canonical_numbers
from mend.asr_script import render_sheet
from mend.evaluate import word_tokens

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "asr" / "script.jsonl"
LARGE_PRINT = SCRIPT.with_name("script.md")

EXPECTED_COUNTS = {
    "price_repair": 10,
    "word_repair": 6,
    "filler": 6,
    "control": 8,
}


@pytest.fixture(scope="module")
def rows():
    return [json.loads(l) for l in SCRIPT.read_text().splitlines() if l.strip()]


def tokens(text):
    return word_tokens(text)


# --------------------------------------------------------------------------
# shape
# --------------------------------------------------------------------------


def test_thirty_lines_with_unique_ids(rows):
    assert len(rows) == 30
    assert len({r["id"] for r in rows}) == 30


def test_the_category_mix_the_brief_asked_for(rows):
    assert Counter(r["category"] for r in rows) == Counter(EXPECTED_COUNTS)
    assert sum(1 for r in rows if r["category"] in SELF_CORRECTION) == 16


def test_speakers_alternate(rows):
    speakers = [r["speaker"] for r in rows]
    assert speakers[0] == "rep"
    assert all(a != b for a, b in zip(speakers, speakers[1:]))
    assert set(speakers) == {"rep", "homeowner"}


def test_every_row_has_the_documented_fields(rows):
    for row in rows:
        for field in (
            "id", "speaker", "category", "disfluent", "clean",
            "prices", "prices_abandoned", "reparandum", "interregnum", "repair",
        ):
            assert field in row, f"{row.get('id')} missing {field}"
        assert isinstance(row["prices"], list)
        assert isinstance(row["prices_abandoned"], list)


# --------------------------------------------------------------------------
# the clean side is reachable by deletion
# --------------------------------------------------------------------------


def test_clean_introduces_no_new_word(rows):
    """Nothing asks the model to invent a word the speaker never said.

    The same check the hard set is held to. Without it a line could be
    unscoreable for a reason that has nothing to do with disfluency.
    """
    for row in rows:
        extra = Counter(tokens(row["clean"])) - Counter(tokens(row["disfluent"]))
        assert not extra, f"{row['id']} invents {sorted(extra)}"


def test_removing_the_annotated_spans_yields_the_clean_line(rows):
    for row in rows:
        if row["category"] not in SELF_CORRECTION:
            continue
        removed = Counter(tokens(row["reparandum"])) + Counter(tokens(row["interregnum"]))
        assert Counter(tokens(row["disfluent"])) - removed == Counter(tokens(row["clean"])), (
            f"{row['id']}: deleting the reparandum and interregnum does not give clean"
        )


def test_the_annotated_spans_are_contiguous_in_what_was_said(rows):
    """reparandum then interregnum, side by side, as Shriberg describes them."""
    for row in rows:
        if row["category"] not in SELF_CORRECTION:
            continue
        said = tokens(row["disfluent"])
        span = tokens(row["reparandum"]) + tokens(row["interregnum"])
        joined = " ".join(said)
        assert " ".join(span) in joined, f"{row['id']}: {span} is not contiguous"


def test_filler_rows_differ_from_clean_only_by_their_fillers(rows):
    for row in rows:
        if row["category"] != "filler":
            continue
        diff = Counter(tokens(row["disfluent"])) - Counter(tokens(row["clean"]))
        assert diff == Counter(tokens(row["interregnum"])), (
            f"{row['id']}: {sorted(diff)} removed but {row['interregnum']!r} annotated"
        )


def test_controls_have_nothing_to_remove(rows):
    for row in rows:
        if row["category"] != "control":
            continue
        assert Counter(tokens(row["disfluent"])) == Counter(tokens(row["clean"])), (
            f"{row['id']} is a control but its clean form differs by more than casing"
        )
        assert row["reparandum"] is None and row["repair"] is None


def test_controls_cover_the_literal_uses_the_brief_names(rows):
    """"like", "no" and "wait" used as themselves, not as editing material."""
    controls = [r for r in rows if r["category"] == "control"]
    for word in ("like", "no", "wait"):
        assert any(word in tokens(r["disfluent"]) for r in controls), (
            f"no control line uses {word!r} literally"
        )


# --------------------------------------------------------------------------
# the annotation is scoreable
# --------------------------------------------------------------------------


def test_each_repair_has_something_that_tells_the_two_attempts_apart(rows):
    for row in rows:
        if row["category"] not in SELF_CORRECTION:
            continue
        rep_only, fix_only = discriminating(row)
        assert rep_only, f"{row['id']}: nothing distinguishes the abandoned attempt"
        assert fix_only, f"{row['id']}: nothing distinguishes the correction"
        assert not (set(rep_only) & set(fix_only)), f"{row['id']}: the two overlap"


def test_price_rows_carry_prices_and_the_others_do_not(rows):
    for row in rows:
        priced = bool(row["prices"] or row["prices_abandoned"])
        assert priced == (row["category"] == "price_repair"), (
            f"{row['id']}: category {row['category']} but prices {row['prices']}"
        )
        if priced:
            assert row["prices"] and row["prices_abandoned"]
            assert not set(row["prices"]) & set(row["prices_abandoned"])


def test_price_repairs_are_distinguished_by_their_numbers(rows):
    """After canonicalisation the two attempts differ by a value, not a word.

    "four thousand eight hundred, I mean four thousand two hundred" shares three
    words out of four; it is only scoreable because 4800 and 4200 are single
    tokens by the time the bucket logic sees them.
    """
    for row in rows:
        if row["category"] != "price_repair":
            continue
        rep_only, fix_only = discriminating(row)
        assert set(row["prices_abandoned"]) <= set(rep_only), (
            f"{row['id']}: the abandoned price is not what distinguishes the reparandum"
        )
        assert set(row["prices"]) <= set(fix_only), (
            f"{row['id']}: the intended price is not what distinguishes the repair"
        )


def test_the_large_print_sheet_is_exactly_what_the_reference_renders(rows):
    """What the speakers read and what the scorer compares against are one thing.

    If these two drift, every line is scored against words nobody said, and
    nothing else in the pilot would notice. Re-rendering and comparing byte for
    byte is stricter than checking that each line appears somewhere: it also
    catches a line left behind on the sheet after being edited in the reference,
    which substring matching cannot see.
    """
    assert LARGE_PRINT.read_text() == render_sheet(rows), (
        "data/asr/script.md is stale; run `python -m mend.asr_script`"
    )


def test_the_sheet_has_one_heading_per_line(rows):
    sheet = LARGE_PRINT.read_text()
    headings = sum(1 for line in sheet.splitlines() if line.startswith("### "))
    assert headings == len(rows)
    for row in rows:
        assert f"### {row['id']} " in sheet, f"{row['id']} has no heading"


def test_the_sheet_does_not_tell_the_reader_where_the_repair_is(rows):
    """A speaker who can see which words are the reparandum reads them differently."""
    sheet = LARGE_PRINT.read_text()
    for field in ("reparandum", "repair"):
        for row in rows:
            if row[field] and row[field] != row["disfluent"]:
                assert f"{field}: {row[field]}" not in sheet
    assert "reparandum" not in sheet.lower()
    assert "prices_abandoned" not in sheet


def test_canonicalisation_does_not_merge_across_the_editing_phrase(rows):
    """The two attempts stay two numbers, not one accidental total."""
    for row in rows:
        if row["category"] != "price_repair":
            continue
        canon = canonical_numbers(row["disfluent"]).split()
        for value in row["prices"] + row["prices_abandoned"]:
            assert value in canon, f"{row['id']}: {value} lost to canonicalisation"
