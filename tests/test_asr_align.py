"""Aligning recognised words to the script to recover line boundaries.

No model: every test hands the aligner a word list with timestamps, which is
all it ever sees. The property that matters is that the *script* anchors the
result -- a misheard word, an inserted one, a dropped one should all leave the
surrounding boundaries where they were, because a boundary that drifts onto the
next line would score that line against another sentence's words.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mend.asr_align import (
    CONFIDENT_COVERAGE,
    align,
    line_spans,
    norm,
    similarity,
    to_segments,
)

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "asr" / "script.jsonl"


def words(spec):
    """``[("word", start, end), ...]`` -> the shape the recogniser emits."""
    return [{"word": w, "start": s, "end": e} for w, s, e in spec]


def spoken(text, t0=0.0, step=0.4):
    """Lay a sentence out at a steady pace from ``t0``."""
    out = []
    for i, word in enumerate(text.split()):
        out.append({"word": word, "start": t0 + i * step, "end": t0 + i * step + step * 0.8})
    return out


# --------------------------------------------------------------------------
# tokens
# --------------------------------------------------------------------------


def test_norm_keeps_apostrophes_and_drops_the_rest():
    assert norm("It's") == "it's"
    assert norm("$12,000.") == "12000"
    assert norm("--") == ""
    assert norm("'cause") == "cause"


def test_similarity_rewards_a_near_miss_but_not_an_unrelated_word():
    assert similarity("upstairs", "upstairs") == 1.0
    assert similarity("neighbours", "neighbors") > 0
    assert similarity("garage", "basement") < 0
    assert similarity("", "anything") < 0


def test_a_mismatch_costs_more_than_a_gap():
    """Otherwise the aligner pairs unrelated words rather than admit an insertion."""
    from mend.asr_align import GAP, MISMATCH

    assert MISMATCH < GAP


# --------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------


def test_identical_sequences_align_one_to_one():
    seq = ["the", "furnace", "alone", "is", "four", "thousand"]
    pairs = align(seq, seq)
    assert pairs == [(i, i) for i in range(len(seq))]


def test_an_inserted_word_becomes_a_gap_not_a_shift():
    reference = ["send", "the", "quote", "by", "text"]
    hypothesis = ["send", "the", "the", "quote", "by", "text"]
    pairs = align(reference, hypothesis)
    matched = [(i, j) for i, j in pairs if i is not None and j is not None]
    # the last reference word still finds the last hypothesis word
    assert matched[-1] == (4, 5)


def test_a_dropped_word_leaves_the_rest_in_place():
    reference = ["send", "the", "quote", "by", "text", "tonight"]
    hypothesis = ["send", "quote", "by", "text", "tonight"]
    pairs = align(reference, hypothesis)
    matched = dict((i, j) for i, j in pairs if i is not None and j is not None)
    assert matched[5] == 4


# --------------------------------------------------------------------------
# line boundaries
# --------------------------------------------------------------------------


def two_line_script():
    return [
        {"id": "A", "disfluent": "could we pay by card"},
        {"id": "B", "disfluent": "no that's actually less than i expected"},
    ]


def test_each_line_gets_the_span_of_its_own_words():
    heard = spoken("could we pay by card", t0=1.0) + spoken(
        "no that's actually less than i expected", t0=6.0
    )
    spans, problems = line_spans(two_line_script(), heard)
    assert not problems
    assert spans[0].start == pytest.approx(1.0, abs=0.01)
    assert spans[0].end < spans[1].start
    assert spans[1].start == pytest.approx(6.0, abs=0.01)


def test_a_misheard_word_does_not_move_the_boundary():
    """One wrong word in the middle is a local mismatch, nothing more."""
    heard = spoken("could we pay by tax", t0=1.0) + spoken(
        "no that's actually less than i expected", t0=6.0
    )
    spans, _ = line_spans(two_line_script(), heard)
    assert spans[0].start == pytest.approx(1.0, abs=0.01)
    assert spans[1].start == pytest.approx(6.0, abs=0.01)
    assert spans[0].matched == 4  # "card" lost, the other four hold it in place


def test_a_line_the_recogniser_dropped_is_reported_not_invented():
    heard = spoken("could we pay by card", t0=1.0)
    spans, problems = line_spans(two_line_script(), heard)
    assert spans[1].matched == 0
    assert any("dropped the line entirely" in p for p in problems)


def test_a_badly_recognised_line_is_flagged_as_uncertain():
    heard = spoken("could we pay by card", t0=1.0) + spoken(
        "no wobble wobble wobble wobble wobble wobble", t0=6.0
    )
    spans, problems = line_spans(two_line_script(), heard)
    assert spans[1].coverage < CONFIDENT_COVERAGE
    assert any("boundary is a guess" in p for p in problems)


def test_the_words_actually_heard_are_kept_for_inspection():
    heard = spoken("could we pay by card", t0=1.0) + spoken(
        "no that's actually less than i expected", t0=6.0
    )
    spans, _ = line_spans(two_line_script(), heard)
    assert "card" in spans[0].heard
    assert "expected" in spans[1].heard


def test_repeated_words_across_lines_do_not_cross_contaminate():
    """Both lines contain "we"; each must claim its own.

    A naive "find this word in the transcript" would put both occurrences in
    whichever line looked them up first. Sequence alignment is what prevents it.
    """
    rows = [
        {"id": "A", "disfluent": "we paid ninety last winter"},
        {"id": "B", "disfluent": "we can put down three thousand"},
    ]
    heard = spoken("we paid ninety last winter", t0=1.0) + spoken(
        "we can put down three thousand", t0=8.0
    )
    spans, problems = line_spans(rows, heard)
    assert not problems
    assert spans[0].end < spans[1].start
    assert spans[0].start == pytest.approx(1.0, abs=0.01)
    assert spans[1].start == pytest.approx(8.0, abs=0.01)


# --------------------------------------------------------------------------
# padding and overlap
# --------------------------------------------------------------------------


def test_segments_are_clap_relative():
    heard = spoken("could we pay by card", t0=11.0) + spoken(
        "no that's actually less than i expected", t0=16.0
    )
    spans, _ = line_spans(two_line_script(), heard)
    segments = to_segments(spans, clap=10.0, pad=0.0)
    assert segments[0].start == pytest.approx(1.0, abs=0.01)


def test_padding_never_runs_one_line_into_the_next():
    """A clip reaching into the next line feeds Whisper another sentence's words."""
    heard = spoken("could we pay by card", t0=1.0, step=0.3) + spoken(
        "no that's actually less than i expected", t0=3.0, step=0.3
    )
    spans, _ = line_spans(two_line_script(), heard)
    segments = to_segments(spans, clap=0.0, pad=5.0)
    assert segments[0].end <= segments[1].start + 1e-6


def test_padding_recovers_the_clipped_edges_when_there_is_room():
    heard = spoken("could we pay by card", t0=10.0) + spoken(
        "no that's actually less than i expected", t0=30.0
    )
    spans, _ = line_spans(two_line_script(), heard)
    padded = to_segments(spans, clap=0.0, pad=0.25)
    tight = to_segments(spans, clap=0.0, pad=0.0)
    assert padded[0].start < tight[0].start
    assert padded[0].end > tight[0].end


def test_a_segment_never_starts_before_the_clap():
    heard = spoken("could we pay by card", t0=0.1)
    rows = [two_line_script()[0]]
    spans, _ = line_spans(rows, heard)
    segments = to_segments(spans, clap=0.0, pad=5.0)
    assert segments[0].start >= 0.0


def test_the_recording_length_caps_the_last_segment():
    heard = spoken("could we pay by card", t0=10.0)
    rows = [two_line_script()[0]]
    spans, _ = line_spans(rows, heard)
    segments = to_segments(spans, clap=0.0, pad=5.0, limit=12.0)
    assert segments[0].end <= 12.0


# --------------------------------------------------------------------------
# against the real script
# --------------------------------------------------------------------------


def test_a_perfect_recogniser_places_all_thirty_lines(tmp_path):
    """The upper bound: if every word is heard, every boundary is exact."""
    rows = [json.loads(l) for l in SCRIPT.read_text().splitlines() if l.strip()]
    heard = []
    t = 5.0
    for row in rows:
        heard.extend(spoken(row["disfluent"], t0=t))
        t += len(row["disfluent"].split()) * 0.4 + 2.0
    spans, problems = line_spans(rows, heard)
    assert not problems
    assert len(spans) == 30
    assert all(s.coverage == 1.0 for s in spans)
    assert all(a.end <= b.start for a, b in zip(spans, spans[1:]))


# --------------------------------------------------------------------------
# numbers: the bug that nearly cost the pilot its headline
# --------------------------------------------------------------------------


def test_the_word_timestamp_extractor_splits_a_numeral_in_two():
    """`$10,000` comes back as `$10` then `,000.`, because it splits on space.

    Left alone neither half matches anything: `$10` normalises to `10` and
    `,000.` to `000`, against a reference that says "ten thousand". The whole
    price line then looks like the recogniser never heard the number, when in
    fact it heard it perfectly.
    """
    from mend.asr_align import merge_number_fragments

    merged = merge_number_fragments(words([("$10", 1.0, 1.4), (",000.", 1.4, 1.8)]))
    assert len(merged) == 1
    assert merged[0]["word"] == "$10,000."
    assert merged[0]["start"] == 1.0 and merged[0]["end"] == 1.8


def test_a_comma_that_is_not_a_numeral_fragment_is_left_alone():
    from mend.asr_align import merge_number_fragments

    assert len(merge_number_fragments(words([("hello", 0, 1), (",000.", 1, 2)]))) == 2


@pytest.mark.parametrize(
    "written",
    [
        [("$12", 1.0, 1.4), (",000.", 1.4, 1.8)],
        [("12,000", 1.0, 1.8)],
        [("$12,000", 1.0, 1.8)],
        [("twelve", 1.0, 1.4), ("thousand", 1.4, 1.8)],
    ],
)
def test_every_way_of_writing_it_becomes_the_same_token(written):
    """However Whisper spelled it, the aligner sees one token `12000`."""
    from mend.asr_align import canonical_stream

    stream = canonical_stream(words(written))
    assert [w["word"] for w in stream if w["word"] == "12000"] == ["12000"]
    token = next(w for w in stream if w["word"] == "12000")
    assert token["start"] == 1.0 and token["end"] == 1.8


def test_a_percentage_matches_the_words_that_were_spoken():
    from mend.asr_align import canonical_reference, canonical_stream

    stream = [w["word"] for w in canonical_stream(words([("92%.", 1.0, 1.5)]))]
    assert stream == ["92", "percent"]
    assert canonical_reference("ninety two percent") == ["92", "percent"]


def test_an_ordinal_matches_too():
    from mend.asr_align import canonical_reference, canonical_stream

    stream = [w["word"] for w in canonical_stream(words([("30th", 1.0, 1.5)]))]
    assert stream == ["30"]
    assert canonical_reference("the thirtieth") == ["the", "30"]


def test_a_price_line_now_matches_end_to_end():
    """The real L03 transcript, as Whisper actually produced it."""
    rows = [{
        "id": "L03",
        "disfluent": "so for the whole system you're looking at ten thousand no wait twelve thousand",
    }]
    heard = words([
        ("So", 20.0, 20.2), ("for", 20.2, 20.4), ("the", 20.4, 20.5),
        ("whole", 20.5, 20.7), ("system,", 20.7, 21.0), ("you're", 21.0, 21.2),
        ("looking", 21.2, 21.5), ("at", 21.5, 21.6),
        ("$10", 21.6, 21.9), (",000.", 21.9, 22.1),
        ("No,", 22.1, 22.3), ("wait,", 22.3, 22.5),
        ("$12", 22.5, 22.8), (",000.", 22.8, 23.0),
    ])
    spans, problems = line_spans(rows, heard)
    assert not problems
    assert spans[0].coverage == 1.0
    assert "10000" in spans[0].heard and "12000" in spans[0].heard


def test_two_similar_prices_never_half_match():
    """12000 and 13500 share a leading digit and a length.

    A partial match between them would anchor a price repair on the wrong
    attempt, which is the single error the pilot exists to measure.
    """
    assert similarity("12000", "13500") < 0
    assert similarity("4800", "4200") < 0
    assert similarity("10000", "10") < 0


def test_a_moderate_gap_does_not_let_padded_clips_overlap():
    """The overlap bug: ten of thirty real clips ran into the next line.

    The guard used to fire only when a padded edge crossed the neighbour's
    *unpadded* span. With a gap smaller than twice the padding, neither edge
    reaches the other's span and yet the two padded edges still cross. A clip
    carrying the next line's opening words gets transcribed against a sentence
    it is not scored on.
    """
    from mend.asr_align import LineSpan

    spans = [
        LineSpan("A", 1.0, 10.0, 9, 9),
        LineSpan("B", 10.3, 20.0, 9, 9),   # a 0.3s gap, padding is 0.25 each side
    ]
    segments = to_segments(spans, clap=0.0, pad=0.25)
    assert segments[0].end <= segments[1].start + 1e-9, (
        f"{segments[0].end:.3f} overlaps {segments[1].start:.3f}"
    )


def test_no_pair_of_segments_overlaps_whatever_the_gaps(tmp_path):
    from mend.asr_align import LineSpan

    spans = [
        LineSpan("A", 0.0, 3.0, 1, 1),
        LineSpan("B", 3.1, 6.0, 1, 1),     # tiny gap
        LineSpan("C", 9.0, 12.0, 1, 1),    # roomy gap
        LineSpan("D", 12.05, 15.0, 1, 1),  # tinier gap
    ]
    for pad in (0.0, 0.1, 0.25, 0.5, 2.0):
        segments = to_segments(spans, clap=0.0, pad=pad)
        for a, b in zip(segments, segments[1:]):
            assert a.end <= b.start + 1e-9, f"pad={pad} overlaps"


def test_a_roomy_gap_still_gets_its_full_padding():
    """The clamp must only bite when the gap is tight."""
    from mend.asr_align import LineSpan

    spans = [LineSpan("A", 1.0, 3.0, 1, 1), LineSpan("B", 9.0, 11.0, 1, 1)]
    segments = to_segments(spans, clap=0.0, pad=0.25)
    assert segments[0].end == pytest.approx(3.25)
    assert segments[1].start == pytest.approx(8.75)
