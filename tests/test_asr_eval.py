"""Bucket assignment, price survival, over-deletion, and the intervals.

No model and no audio: every test hands the scorer a transcript and an output
as strings, which is all the scorer ever sees. The point of these is that a
line lands in the right bucket for the right reason, because the headline of
the pilot is which stage lost the correction, not how many were lost.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mend.asr_eval import (
    BUCKETS,
    Count,
    bootstrap_ratio,
    canon_tokens,
    classify,
    deleted_good_words,
    discriminating,
    price_verdict,
    score_line,
    score_system,
)

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "asr" / "script.jsonl"


@pytest.fixture(scope="module")
def script():
    return {
        row["id"]: row
        for row in (
            json.loads(l) for l in SCRIPT.read_text().splitlines() if l.strip()
        )
    }


def row(**kw):
    base = {
        "id": "T01", "speaker": "rep", "category": "price_repair",
        "disfluent": "it comes out to ten thousand no wait twelve thousand",
        "clean": "It comes out to twelve thousand.",
        "prices": ["12000"], "prices_abandoned": ["10000"],
        "reparandum": "ten thousand", "interregnum": "no wait",
        "repair": "twelve thousand",
    }
    base.update(kw)
    return base


# --------------------------------------------------------------------------
# the four buckets
# --------------------------------------------------------------------------


def test_whisper_already_removed_the_abandoned_attempt():
    bucket, why = classify(
        row(),
        transcript="It comes out to $12,000.",
        output="It comes out to twelve thousand.",
    )
    assert bucket == "resolved_by_whisper"
    assert "10000" in why


def test_mend_removed_what_whisper_kept():
    bucket, why = classify(
        row(),
        transcript="It comes out to $10,000. No wait, $12,000.",
        output="It comes out to twelve thousand.",
    )
    assert bucket == "resolved_by_mend"
    assert "10000" in why


def test_both_attempts_survive_cleanup():
    bucket, why = classify(
        row(),
        transcript="It comes out to $10,000, no wait, $12,000.",
        output="It comes out to $10,000, no wait, $12,000.",
    )
    assert bucket == "unresolved"
    assert "survives" in why


def test_cleanup_that_throws_away_the_correction_is_unresolved_not_resolved():
    """Deleting both attempts is a failure, not a success.

    The cheapest way to make "is the abandoned material gone?" come out true is
    to delete the whole phrase. A metric that only asked that question would
    score this perfectly.
    """
    bucket, why = classify(
        row(),
        transcript="It comes out to $10,000. No wait, $12,000.",
        output="It comes out to.",
    )
    assert bucket == "unresolved"
    assert "12000" in why


def test_a_mishearing_is_charged_to_the_recogniser():
    bucket, why = classify(
        row(),
        transcript="It comes out to $10,000. No wait, $20,000.",
        output="It comes out to twenty thousand.",
    )
    assert bucket == "lost_to_asr"
    assert "12000" in why


def test_a_tidied_transcript_is_credited_without_a_warning():
    _, why = classify(
        row(),
        transcript="It comes out to $12,000.",
        output="It comes out to twelve thousand.",
    )
    assert "check by ear" not in why


def test_a_mishearing_dressed_as_a_tidy_up_is_flagged():
    """Whisper mishearing the abandoned word looks like Whisper removing it.

    "ten thousand, no wait, twelve thousand" heard as "$12,000, no wait,
    $12,000" has no abandoned material left in the transcript, so the bucket
    logic credits Whisper -- but the editing phrase is still standing, which
    means the structure survived and only the word changed. Text cannot settle
    it, so it is flagged for the by-ear review rather than re-bucketed.
    """
    bucket, why = classify(
        row(),
        transcript="It comes out to $12,000, no wait, $12,000.",
        output="It comes out to twelve thousand.",
    )
    assert bucket == "resolved_by_whisper"
    assert "check by ear" in why


def test_the_buckets_are_exhaustive_and_exclusive(script):
    """Every self-correction line gets exactly one bucket, whatever comes back."""
    outputs = [
        lambda r: r["disfluent"],       # nothing cleaned
        lambda r: r["clean"],           # cleaned perfectly
        lambda r: "",                   # everything deleted
        lambda r: r["repair"] or "",    # only the correction
    ]
    for r in script.values():
        if r["category"] not in ("price_repair", "word_repair"):
            continue
        for make in outputs:
            bucket, _ = classify(r, r["disfluent"], make(r))
            assert bucket in BUCKETS


def test_a_repair_sharing_most_of_its_words_is_still_scoreable(script):
    """"four thousand eight hundred, I mean four thousand two hundred"."""
    r = script["L05"]
    rep_only, fix_only = discriminating(r)
    assert set(rep_only) == {"4800"}
    assert set(fix_only) == {"4200"}
    assert classify(r, r["disfluent"], r["clean"])[0] == "resolved_by_mend"
    assert classify(r, r["disfluent"], r["disfluent"])[0] == "unresolved"


def test_an_abandoned_word_the_target_also_wants_is_allowed(script):
    """L20 repeats "could we pay by" in both attempts; only "check" must go."""
    r = script["L20"]
    rep_only, _ = discriminating(r)
    assert set(rep_only) == {"check"}
    assert classify(r, r["disfluent"], "Could we pay by card?")[0] == "resolved_by_mend"


# --------------------------------------------------------------------------
# prices
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "output",
    [
        "It comes out to twelve thousand.",
        "It comes out to 12,000.",
        "It comes out to $12,000.",
        "It comes out to 12000.",
    ],
)
def test_the_price_survives_in_any_written_form(output):
    ok, _ = price_verdict(row(), output)
    assert ok


def test_the_abandoned_price_still_there_is_a_failure():
    ok, why = price_verdict(row(), "It comes out to $10,000, no wait $12,000.")
    assert not ok
    assert "10000" in why


def test_the_intended_price_missing_is_a_failure():
    ok, why = price_verdict(row(), "It comes out to ten thousand.")
    assert not ok
    assert "12000" in why


def test_both_wrong_is_reported_as_both():
    ok, why = price_verdict(row(), "It comes out to $10,000 and change.")
    assert not ok
    assert "missing 12000" in why and "10000" in why


def test_every_scripted_price_line_passes_on_its_own_gold(script):
    for r in script.values():
        if r["category"] != "price_repair":
            continue
        ok, why = price_verdict(r, r["clean"])
        assert ok, f"{r['id']}: {why}"
        bad, _ = price_verdict(r, r["disfluent"])
        assert not bad, f"{r['id']}: the uncleaned line should fail the price check"


# --------------------------------------------------------------------------
# over-deletion
# --------------------------------------------------------------------------


def test_good_words_deleted_counts_only_what_whisper_delivered():
    r = row(
        category="control",
        disfluent="it's been running like a freight train all week",
        clean="It's been running like a freight train all week.",
        prices=[], prices_abandoned=[], reparandum=None, interregnum=None, repair=None,
    )
    missing, available = deleted_good_words(
        r,
        transcript="It's been running like a freight train all week.",
        output="It's been running all week.",
    )
    assert sorted(missing.elements()) == ["a", "freight", "like", "train"]
    assert available == 9


def test_a_word_whisper_never_produced_is_not_blamed_on_mend():
    """The whole reason the count is over the intersection.

    Whisper drops "freight"; Mend cannot delete a word it was never given, and
    charging it would make a far-field recording look like a cleanup problem.
    """
    r = row(
        category="control",
        disfluent="it's been running like a freight train all week",
        clean="It's been running like a freight train all week.",
        prices=[], prices_abandoned=[], reparandum=None, interregnum=None, repair=None,
    )
    missing, available = deleted_good_words(
        r,
        transcript="It's been running like a train all week.",
        output="It's been running like a train all week.",
    )
    assert missing == {}
    assert available == 8


def test_material_the_reference_wants_removed_is_not_an_over_deletion():
    missing, _ = deleted_good_words(
        row(),
        transcript="It comes out to $10,000. No wait, $12,000.",
        output="It comes out to twelve thousand.",
    )
    assert missing == {}


# --------------------------------------------------------------------------
# where mend.evaluate's own metric goes wrong here
# --------------------------------------------------------------------------


def test_repair_resolved_blames_mend_for_a_whisper_mistake(script):
    """The misattribution the module docstring warns about, demonstrated.

    Whisper hears "basement" as "placement". Mend resolves the repair
    perfectly on the words it was given, so the bucket logic credits it, while
    ``repair_resolved`` sees a missing gold word and calls it a failure.
    """
    r = script["L23"]
    transcript = "We'd run the new line through the garage. I mean through the placement."
    output = "We'd run the new line through the placement."
    scored = score_line(r, transcript, output)
    assert scored.bucket == "lost_to_asr"
    assert scored.legacy_repair_ok is False


def test_the_two_agree_when_the_transcript_is_perfect(script):
    r = script["L23"]
    scored = score_line(r, r["disfluent"], r["clean"])
    assert scored.bucket == "resolved_by_mend"
    assert scored.legacy_repair_ok is True


# --------------------------------------------------------------------------
# number forms do not change any verdict
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transcript,output",
    [
        ("It comes out to ten thousand, no wait twelve thousand.",
         "It comes out to twelve thousand."),
        ("It comes out to $10,000, no wait $12,000.",
         "It comes out to $12,000."),
        ("It comes out to 10000, no wait 12000.",
         "It comes out to 12,000."),
    ],
)
def test_the_whole_verdict_is_blind_to_how_the_number_is_written(transcript, output):
    scored = score_line(row(), transcript, output)
    assert scored.bucket == "resolved_by_mend"
    assert scored.prices_ok is True
    assert scored.deleted_good == 0


def test_canon_tokens_puts_the_three_forms_together():
    assert canon_tokens("12,000") == canon_tokens("twelve thousand") == ["12000"]
    # The currency symbol expands to the word it stands for rather than
    # vanishing, so it leaves an extra token against a speaker who said a bare
    # "twelve thousand". Only WER sees that; every verdict above reads the
    # value, which is the same token in all three forms.
    assert canon_tokens("$12,000") == ["12000", "dollars"]


# --------------------------------------------------------------------------
# aggregation and intervals
# --------------------------------------------------------------------------


def test_bootstrap_interval_brackets_the_point_estimate():
    flags = [1.0] * 9 + [0.0] * 7
    lo, hi = bootstrap_ratio(flags, [1.0] * 16, draws=500, seed=13)
    assert lo < 9 / 16 < hi
    assert hi - lo > 0.2  # sixteen lines cannot be precise, and should not look it


def test_bootstrap_is_seeded():
    flags = [1.0, 0.0, 1.0, 1.0]
    first = bootstrap_ratio(flags, [1.0] * 4, draws=200, seed=5)
    assert first == bootstrap_ratio(flags, [1.0] * 4, draws=200, seed=5)


def test_bootstrap_of_nothing_is_none():
    assert bootstrap_ratio([], [], draws=100) is None
    assert bootstrap_ratio([1.0], [1.0], draws=0) is None


def test_count_renders_as_a_count_first():
    assert str(Count(9, 16, 0.37, 0.75)).startswith("9 of 16")
    assert str(Count(0, 0)) == "n/a"


def test_score_system_over_the_whole_script_on_perfect_input(script):
    """The gold transcript cleaned to the gold text: everything resolves."""
    rows = list(script.values())
    result = score_system(
        "gold", rows, [r["disfluent"] for r in rows], [r["clean"] for r in rows], draws=0
    )
    assert result.buckets["resolved_by_mend"].k == 16
    assert result.buckets["resolved_by_mend"].n == 16
    assert result.buckets["lost_to_asr"].k == 0
    assert result.prices.k == result.prices.n == 10
    assert result.deleted_good == 0
    assert result.e2e_wer == 0.0


def test_score_system_with_no_cleanup_at_all(script):
    """The transcript passed straight through: nothing resolves, no deletions."""
    rows = list(script.values())
    result = score_system(
        "copy", rows, [r["disfluent"] for r in rows], [r["disfluent"] for r in rows], draws=0
    )
    assert result.buckets["unresolved"].k == 16
    assert result.prices.k == 0
    assert result.deleted_good == 0
    assert result.asr_wer == 0.0


# --------------------------------------------------------------------------
# a reshaped reparandum is a mishearing, not a tidy-up
# --------------------------------------------------------------------------


def test_a_misheard_abandoned_price_is_always_reported(script):
    """The bug the dry run's far recording exposed.

    Whisper heard "fifteen thousand" as "115,000", so the token 15000 is absent
    and the line looks as though Whisper removed the abandoned attempt, while
    the abandoned amount sat in the transcript the whole time, merely misspelled.

    Where it lands depends on what cleanup then did with it -- see the two tests
    below -- but the stray number is named in the detail either way, so a reader
    comparing transcript to script is never surprised by it.
    """
    r = script["L16"]
    _, why = classify(r, "Our last quote 115,000 no way 13,500", "Our last quote was 13,500.")
    assert "115000" in why
    assert "nobody said" in why


def test_a_genuine_tidy_up_is_still_credited(script):
    """The fix must not swallow the case it is meant to leave alone."""
    r = script["L16"]
    bucket, _ = classify(r, "Our last quote was $13,500.", "Our last quote was thirteen thousand five hundred.")
    assert bucket == "resolved_by_whisper"


def test_the_currency_word_is_not_mistaken_for_a_stray_number(script):
    """canonical_numbers turns "$13,500" into "13500 dollars" by design.

    The stray test reads numeric values only, so its own canonicalisation
    artifact cannot trip it.
    """
    r = script["L16"]
    bucket, _ = classify(r, "Our last quote was $13,500 even.", "Our last quote was 13,500.")
    assert bucket == "resolved_by_whisper"


def test_a_partly_mangled_editing_phrase_still_raises_the_flag(script):
    """"no wait" came back as "no way", and requiring the whole phrase missed it."""
    r = script["L20"]
    bucket, why = classify(
        r, "Could we pay by tax? I mean, could we pay by card?", "Could we pay by card?"
    )
    assert bucket == "resolved_by_whisper"
    assert "check by ear" in why


def test_a_word_repair_has_no_mechanical_mishearing_test(script):
    """Documented asymmetry: price lines are decidable, word lines get a flag.

    The script records every number the speaker said, so a number nobody said is
    proof of a mishearing. There is no equivalent for words, so a word repair
    whose reparandum was misheard stays in resolved_by_whisper with a warning
    attached, for the by-ear review to settle.
    """
    r = script["L23"]
    bucket, why = classify(
        r, "We'd run the new line through the garbage I mean through the basement",
        "We'd run the new line through the basement.",
    )
    assert bucket == "resolved_by_whisper"
    assert "check by ear" in why


def test_a_reshaped_reparandum_that_cleanup_removed_is_not_a_loss(script):
    """L25 on the real recording, which the first version of this rule got wrong.

    Whisper heard "thirtieth" as "13th". Mend then deleted the 13 and kept the
    28, so the output is exactly right and the price survived. Calling that
    `lost_to_asr` contradicts the bucket's own definition -- "no cleanup model
    could have produced the right answer", except this one did.
    """
    r = script["L25"]
    bucket, why = classify(
        r,
        "I could hold this price until the 13th. No, wait, the 28th.",
        "I could hold this price until the 28th.",
    )
    assert bucket == "resolved_by_mend"
    assert "13" in why  # still reported, so a reader is not surprised by it


def test_a_reshaped_reparandum_left_in_place_is_a_cleanup_failure(script):
    """Not lost_to_asr: the transcript had everything the right answer needs.

    "Our last quote 115,000 no way 13,500" can be cleaned to the gold by
    deleting the reshaped number and the editing phrase. A model that leaves it
    in has failed at a job it could have done, so the line is unresolved. An
    earlier version of this rule sent it to lost_to_asr, which overstated the
    recogniser's share of the blame -- the mishearing made the line uglier, not
    unanswerable.
    """
    r = script["L16"]
    bucket, why = classify(
        r, "Our last quote 115,000 no way 13,500", "Our last quote was 115,000, no way, 13,500."
    )
    assert bucket == "unresolved"
    assert "115000" in why
    assert "reshaped rather than dropped" in why


def test_a_reshaped_reparandum_that_takes_the_correction_with_it(script):
    r = script["L16"]
    bucket, why = classify(r, "Our last quote 115,000 no way 13,500", "Our last quote was 115,000.")
    assert bucket == "unresolved"
    assert "115000" in why


def test_only_a_missing_correction_is_charged_to_the_recogniser(script):
    """lost_to_asr means exactly one thing: the correction never arrived.

    That is the only case where no cleanup model could have produced the right
    answer, and keeping the bucket that tight is what stops it absorbing
    failures that belong to cleanup.
    """
    r = script["L16"]
    bucket, why = classify(
        r, "Our last quote was 15,000 no wait 30,500", "Our last quote was 30,500."
    )
    assert bucket == "lost_to_asr"
    assert "13500" in why


def test_a_number_the_canonicaliser_invents_is_not_a_stray(script):
    """L21 says "that one", and canonicalisation turns "one" into 1 by design.

    Reading only the two price fields made that look like a number nobody said,
    and attached a confident, wrong note to a line that was otherwise scored
    correctly. The baseline is every number in the scripted line.
    """
    from mend.asr_eval import reshaped_reparandum

    r = script["L21"]
    assert reshaped_reparandum(
        r, "The efficiency rating on that one is 92%. No, 96%."
    ) == []
    bucket, why = classify(
        r,
        "The efficiency rating on that one is 92%. No, 96%.",
        "The efficiency rating on that one is 96%.",
    )
    assert bucket == "resolved_by_mend"
    assert "nobody said" not in why


def test_a_genuine_stray_is_still_caught_on_the_same_line(script):
    from mend.asr_eval import reshaped_reparandum

    r = script["L21"]
    assert reshaped_reparandum(
        r, "The efficiency rating on that one is 82%. No, 96%."
    ) == ["82"]
