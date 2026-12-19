"""The number canonicaliser, which both sides of every ASR comparison go through.

Whisper is free to write a spoken price as ``twelve thousand``, ``12,000`` or
``$12,000``. If those three do not collapse to one form before scoring, a price
that survived perfectly looks lost, so these tests are load-bearing for every
number in the pilot report.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mend.asr_numbers import canonical_numbers, numeric_values, rewrite_written

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "asr" / "script.jsonl"


# --------------------------------------------------------------------------
# the three forms the brief names
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "it comes out to twelve thousand",
        "it comes out to 12,000",
        "it comes out to 12000",
    ],
)
def test_the_three_bare_forms_agree(text):
    assert canonical_numbers(text) == "it comes out to 12000"


def test_the_currency_symbol_becomes_the_word():
    # The symbol means "dollars", so it expands rather than vanishing. That
    # leaves one extra token against a speaker who said a bare "twelve
    # thousand", which is honest: the recogniser added that information.
    assert canonical_numbers("it comes out to $12,000") == "it comes out to 12000 dollars"
    assert canonical_numbers("a hundred and ten dollars") == "110 dollars"
    assert canonical_numbers("$110 a month") == "110 dollars a month"


def test_percent_sign_becomes_the_word():
    assert canonical_numbers("ninety six percent") == "96 percent"
    assert canonical_numbers("96%") == "96 percent"
    assert canonical_numbers("rated at 96% today") == "rated at 96 percent today"


# --------------------------------------------------------------------------
# spoken numerals
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spoken,digits",
    [
        ("zero", "0"),
        ("one", "1"),
        ("ten", "10"),
        ("nineteen", "19"),
        ("ninety", "90"),
        ("ninety two", "92"),
        ("ninety-two", "92"),
        ("a hundred", "100"),
        ("a hundred and ten", "110"),
        ("one hundred ten", "110"),
        ("two hundred and forty", "240"),
        ("seven hundred", "700"),
        ("eight hundred and fifty", "850"),
        ("two thousand five hundred", "2500"),
        ("three thousand", "3000"),
        ("four thousand two hundred", "4200"),
        ("four thousand eight hundred", "4800"),
        ("ten thousand", "10000"),
        ("twelve thousand", "12000"),
        ("thirteen thousand five hundred", "13500"),
        ("fifteen thousand", "15000"),
        ("one million two hundred thousand", "1200000"),
    ],
)
def test_spoken_cardinals(spoken, digits):
    assert canonical_numbers(spoken) == digits


@pytest.mark.parametrize(
    "spoken,digits",
    [
        ("the first", "the 1"),
        ("the third", "the 3"),
        ("the twenty eighth", "the 28"),
        ("the twenty-eighth", "the 28"),
        ("the thirtieth", "the 30"),
        ("the 28th", "the 28"),
        ("the 30th", "the 30"),
        ("the 1st", "the 1"),
        ("the 3rd", "the 3"),
    ],
)
def test_ordinals_reach_the_cardinal(spoken, digits):
    assert canonical_numbers(spoken) == digits


# --------------------------------------------------------------------------
# where the run has to stop
# --------------------------------------------------------------------------


def test_two_unit_words_in_a_row_are_two_numbers():
    # This is the shape Whisper produces when it hears a price repair and drops
    # the editing phrase. Reading it as 22000 would turn an unresolved repair
    # into a missing price and misattribute the failure to the wrong stage.
    assert canonical_numbers("ten twelve thousand") == "10 12000"
    assert canonical_numbers("ninety a hundred and ten") == "90 110"


def test_an_editing_phrase_separates_the_two_attempts():
    assert canonical_numbers("ten thousand no wait twelve thousand") == (
        "10000 no wait 12000"
    )
    assert canonical_numbers("five years sorry ten years") == "5 years sorry 10 years"
    assert canonical_numbers("four thousand eight hundred i mean four thousand two hundred") == (
        "4800 i mean 4200"
    )


def test_and_is_only_absorbed_inside_a_numeral():
    assert canonical_numbers("ten years and five months") == "10 years and 5 months"
    assert canonical_numbers("a hundred and ten and twenty") == "110 and 20"


def test_the_article_only_counts_before_a_scale_word():
    assert canonical_numbers("two hundred and ten a month") == "210 a month"
    assert canonical_numbers("a month") == "a month"
    assert canonical_numbers("a hundred") == "100"


def test_bare_hundred_is_not_a_numeral():
    assert canonical_numbers("hundred") == "hundred"


def test_non_numbers_are_untouched():
    assert canonical_numbers("mid-range double-sided like-minded") == (
        "mid-range double-sided like-minded"
    )
    assert canonical_numbers("It's been running like a freight train") == (
        "It's been running like a freight train"
    )


def test_casing_and_sentence_punctuation_survive():
    assert canonical_numbers("Looking at twelve thousand.") == "Looking at 12000."
    assert canonical_numbers("Looking at $12,000.") == "Looking at 12000 dollars."


def test_rewrite_written_declines_ordinary_words():
    assert rewrite_written("thousand") is None
    assert rewrite_written("freight") is None
    assert rewrite_written("12000") is None  # already canonical


# --------------------------------------------------------------------------
# the values the price check reads
# --------------------------------------------------------------------------


def test_numeric_values():
    assert numeric_values("ten thousand no wait twelve thousand") == ["10000", "12000"]
    assert numeric_values("$12,000 or 96% either way") == ["12000", "96"]
    assert numeric_values("no numbers here") == []


def test_every_scripted_price_is_recoverable_from_the_spoken_line():
    """The script's own prices must survive canonicalisation of what was said.

    Without this the price metric could report a loss that is really a gap in
    the canonicaliser, which is the failure mode the brief warns about.
    """
    rows = [json.loads(line) for line in SCRIPT.read_text().splitlines() if line.strip()]
    for row in rows:
        spoken = numeric_values(row["disfluent"])
        meant = numeric_values(row["clean"])
        for price in row["prices"]:
            assert price in spoken, f"{row['id']}: {price} not spoken"
            assert price in meant, f"{row['id']}: {price} not in the clean reference"
        for gone in row["prices_abandoned"]:
            assert gone in spoken, f"{row['id']}: abandoned {gone} not spoken"
            assert gone not in meant, f"{row['id']}: abandoned {gone} survives into clean"
