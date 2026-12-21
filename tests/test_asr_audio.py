"""Clap finding, segmentation, drift and the editable boundary table.

Built from synthesised arrays rather than recordings, so this runs in CI with
no audio in the repository and no ffmpeg on the machine. What it cannot check
is whether the thresholds suit a real kitchen; that is what the dry run and
then the recording are for.
"""

from __future__ import annotations

import numpy as np
import pytest

from mend.asr_audio import (
    SAMPLE_RATE,
    Clap,
    Segment,
    SegmentConfig,
    check_drift,
    detect_segments,
    diagnose,
    envelope_lag,
    find_clap,
    frame_db,
    read_segments_tsv,
    write_segments_tsv,
)

SR = SAMPLE_RATE


def silence(seconds, level=0.0008, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * SR)) * level).astype("float32")


def speech(seconds, level=0.2, seed=1):
    """A band-limited noise burst: loud, sustained, and not a transient."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = rng.standard_normal(n)
    # crude smoothing, so the burst has speech-like energy rather than clicks
    kernel = np.ones(40) / 40
    x = np.convolve(x, kernel, mode="same")
    x = x / (np.abs(x).max() or 1.0)
    envelope = np.minimum(1.0, np.minimum(np.arange(n), n - np.arange(n)) / (0.05 * SR))
    return (x * envelope * level).astype("float32")


def clap(level=0.95):
    n = int(0.03 * SR)
    rng = np.random.default_rng(2)
    return (rng.standard_normal(n) * np.exp(-np.linspace(0, 8, n)) * level).astype("float32")


def take(line_seconds, gap=2.0, lead=1.0, seed=1):
    """A whole fake recording: lead, clap, then lines separated by ``gap``."""
    pieces = [silence(lead, seed=seed), clap()]
    for i, dur in enumerate(line_seconds):
        pieces.append(silence(gap, seed=seed + 10 + i))
        pieces.append(speech(dur, seed=seed + 100 + i))
    pieces.append(silence(gap, seed=seed + 5))
    return np.concatenate(pieces)


# --------------------------------------------------------------------------
# framing
# --------------------------------------------------------------------------


def test_frame_db_separates_speech_from_silence():
    db = frame_db(np.concatenate([silence(1.0), speech(1.0)]), SR)
    quiet = db[: len(db) // 3]
    loud = db[-len(db) // 3:]
    assert loud.mean() - quiet.mean() > 20


def test_frame_db_of_digital_silence_is_finite():
    db = frame_db(np.zeros(SR, dtype="float32"), SR)
    assert np.isfinite(db).all()


# --------------------------------------------------------------------------
# the clap
# --------------------------------------------------------------------------


def test_find_clap_lands_on_the_transient():
    x = take([3.0, 3.0], lead=1.0)
    found = find_clap(x, SR)
    assert found.seconds == pytest.approx(1.0, abs=0.05)
    assert found.prominence_db > 20


def test_find_clap_reports_low_prominence_rather_than_failing():
    """A recording with no clap still returns something, flagged as weak.

    The CLI warns on this instead of guessing, because the alternative is
    silently aligning two recordings on a cough.
    """
    x = np.concatenate([silence(1.0), speech(3.0, level=0.3)])
    found = find_clap(x, SR)
    assert isinstance(found, Clap)
    assert found.prominence_db < 20


def test_find_clap_ignores_a_louder_clap_outside_the_search_window():
    x = np.concatenate([silence(0.5), clap(0.5), silence(5.0), clap(0.99)])
    found = find_clap(x, SR, search=2.0)
    assert found.seconds == pytest.approx(0.5, abs=0.05)


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------


def test_detect_segments_finds_one_run_per_line():
    durations = [3.0, 2.5, 4.0]
    x = take(durations)
    found = find_clap(x, SR)
    segments = detect_segments(x, SR, after=found.sample)
    assert len(segments) == len(durations)
    for seg, want in zip(segments, durations):
        assert seg.duration == pytest.approx(want, abs=0.5)


def test_detect_segments_excludes_everything_before_the_clap():
    x = np.concatenate([speech(2.0), silence(2.0), clap(), silence(2.0), speech(3.0)])
    found = find_clap(x, SR)
    segments = detect_segments(x, SR, after=found.sample)
    assert len(segments) == 1
    assert segments[0].start > 1.0


def test_a_short_pause_inside_a_line_does_not_split_it():
    """A speaker pauses before "no wait"; that is not a line boundary.

    This is the knob that matters most: ``min_gap`` has to be longer than the
    hesitation inside a self-correction and shorter than the gap between lines.
    """
    x = np.concatenate([
        silence(1.0), clap(), silence(2.0),
        speech(1.5, seed=3), silence(0.4), speech(1.5, seed=4),
        silence(2.0), speech(2.0, seed=5), silence(2.0),
    ])
    found = find_clap(x, SR)
    segments = detect_segments(x, SR, after=found.sample)
    assert len(segments) == 2


def test_lowering_min_gap_splits_that_same_line():
    x = np.concatenate([
        silence(1.0), clap(), silence(2.0),
        speech(1.5, seed=3), silence(0.4), speech(1.5, seed=4),
        silence(2.0), speech(2.0, seed=5), silence(2.0),
    ])
    found = find_clap(x, SR)
    cfg = SegmentConfig(min_gap=0.2)
    assert len(detect_segments(x, SR, cfg, after=found.sample)) == 3


def test_a_brief_noise_is_dropped_as_too_short():
    x = np.concatenate([
        silence(1.0), clap(), silence(2.0),
        speech(0.1, seed=6),  # a cough
        silence(2.0), speech(3.0, seed=7), silence(2.0),
    ])
    found = find_clap(x, SR)
    segments = detect_segments(x, SR, after=found.sample)
    assert len(segments) == 1


# --------------------------------------------------------------------------
# diagnosis, which is what the CLI prints instead of guessing
# --------------------------------------------------------------------------


def test_diagnose_flags_the_count():
    notes = diagnose([Segment(0, 3), Segment(5, 8)], expected=30)
    assert any("expected 30" in n for n in notes)


def test_diagnose_flags_a_run_that_looks_like_two_lines():
    segments = [Segment(0, 3), Segment(5, 8), Segment(10, 13), Segment(15, 40)]
    notes = diagnose(segments, expected=4)
    assert any("two lines joined" in n for n in notes)


def test_diagnose_flags_a_line_that_looks_split():
    segments = [Segment(0, 3), Segment(3.2, 6), Segment(8, 11), Segment(13, 16)]
    notes = diagnose(segments, expected=4)
    assert any("one line split" in n for n in notes)


def test_diagnose_says_nothing_about_a_clean_take():
    segments = [Segment(i * 5, i * 5 + 3) for i in range(6)]
    assert diagnose(segments, expected=6) == []


def test_diagnose_handles_finding_nothing():
    assert diagnose([], expected=30) == ["no speech found at all -- check the threshold and the clap"]


# --------------------------------------------------------------------------
# alignment and drift
# --------------------------------------------------------------------------


def test_envelope_lag_of_a_signal_against_itself_is_zero():
    x = take([3.0, 3.0])
    lag, corr = envelope_lag(x, x, SR)
    assert lag == pytest.approx(0.0, abs=0.02)
    assert corr > 0.99


def test_envelope_lag_measures_a_known_shift():
    x = take([3.0, 3.0, 3.0])
    shift = int(0.5 * SR)
    delayed = np.concatenate([silence(0.5, seed=99), x])[: len(x)]
    lag, corr = envelope_lag(x, delayed, SR)
    assert abs(lag) == pytest.approx(0.5, abs=0.03)
    assert corr > 0.8
    assert shift > 0


def test_check_drift_reports_none_when_the_clocks_agree():
    x = take([3.0] * 8)
    drift = check_drift(x, x, SR, 0, 0, window=10.0)
    assert drift.drift == pytest.approx(0.0, abs=0.02)
    assert min(drift.corr_start, drift.corr_end) > 0.9


def test_check_drift_catches_a_clock_running_fast():
    """One device sampling slightly fast shows up as a lag that grows.

    A clap pins the offset down at one instant only; if this check is wrong,
    boundaries measured at the clap quietly slide off the words by the end of
    the take and the far column looks worse than the room really is.
    """
    x = take([3.0] * 10)
    ppm = 3000.0  # exaggerated, so the effect is visible over a short fake take
    idx = np.arange(len(x)) * (1.0 + ppm / 1e6)
    fast = np.interp(idx, np.arange(len(x)), x).astype("float32")
    drift = check_drift(x, fast, SR, 0, 0, window=8.0)
    expected = ppm / 1e6 * drift.span
    assert abs(drift.drift) == pytest.approx(expected, rel=0.5, abs=0.05)
    assert abs(drift.ppm) > 500


def test_check_drift_still_sees_it_when_the_fast_device_ends_early():
    """The regression test for the bug this check was written with.

    A device whose clock runs fast produces a genuinely *shorter* recording, by
    exactly the drift. Anchoring the end window to the end of each array instead
    of to the clap therefore subtracts the quantity being measured, and the
    check reports zero drift however badly the clocks disagree. The dry run
    found this with a synthesised 200 ppm that came back as 0 ppm.
    """
    x = take([3.0] * 10)
    ppm = 2000.0
    # resampled the way a fast clock really behaves: same samples, fewer of them
    n_out = int(len(x) / (1.0 + ppm / 1e6))
    fast = np.interp(
        np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x
    ).astype("float32")
    assert len(fast) < len(x)
    drift = check_drift(x, fast, SR, 0, 0, window=8.0)
    assert abs(drift.drift) > 0.01, "a shorter fast recording must still show drift"
    assert abs(drift.ppm) > 500


def test_envelope_lag_resolves_a_shift_finer_than_one_frame():
    """A drift of a few tens of milliseconds needs better than 10 ms resolution."""
    x = take([3.0] * 6)
    shift = int(0.004 * SR)  # 4 ms, well under one hop
    shifted = np.concatenate([np.zeros(shift, dtype="float32"), x])[: len(x)]
    lag, _ = envelope_lag(x, shifted, SR)
    assert 0.0 < abs(lag) < 0.01


def test_check_drift_on_unrelated_recordings_correlates_badly():
    a = take([3.0] * 6, seed=1)
    b = take([2.0, 4.0, 1.5, 3.5, 2.5, 3.0], seed=400)
    drift = check_drift(a, b, SR, 0, 0, window=10.0)
    assert min(drift.corr_start, drift.corr_end) < 0.9


# --------------------------------------------------------------------------
# the boundary table
# --------------------------------------------------------------------------


def test_segments_tsv_round_trips(tmp_path):
    segments = [Segment(1.0, 4.5), Segment(6.25, 9.0)]
    path = tmp_path / "segments.tsv"
    write_segments_tsv(path, segments, ["L01", "L02"])
    back = read_segments_tsv(path)
    assert [sid for sid, _ in back] == ["L01", "L02"]
    for original, (_, restored) in zip(segments, back):
        assert restored.start == pytest.approx(original.start, abs=0.001)
        assert restored.end == pytest.approx(original.end, abs=0.001)


def test_segments_tsv_is_commented_for_a_human_to_edit(tmp_path):
    path = tmp_path / "segments.tsv"
    write_segments_tsv(path, [Segment(0.0, 1.0)], ["L01"])
    text = path.read_text()
    assert text.startswith("#")
    assert "meant to be edited" in text


def test_hand_edited_boundaries_are_read_back(tmp_path):
    path = tmp_path / "segments.tsv"
    path.write_text(
        "# a comment\nindex\tid\tstart\tend\tduration\n"
        "1\tL01\t2.000\t5.000\t3.000\n"
        "\n"
        "2\tL02\t7.500\t11.000\t3.500\n"
    )
    back = read_segments_tsv(path)
    assert len(back) == 2
    assert back[1][1].start == 7.5


def test_a_backwards_boundary_is_rejected(tmp_path):
    path = tmp_path / "segments.tsv"
    path.write_text("index\tid\tstart\tend\tduration\n1\tL01\t5.000\t2.000\t-3.0\n")
    with pytest.raises(SystemExit):
        read_segments_tsv(path)


def test_writing_refuses_a_mismatched_id_list(tmp_path):
    with pytest.raises(ValueError):
        write_segments_tsv(tmp_path / "s.tsv", [Segment(0, 1)], ["L01", "L02"])


# --------------------------------------------------------------------------
# telling the detector roughly where the clap is
# --------------------------------------------------------------------------


def test_without_a_hint_a_louder_rustle_wins():
    """The failure the hint exists to prevent, demonstrated.

    Fabric against a pocket microphone is a broadband transient too, and
    "loudest thing early on" picks it. Aligning on it would tie the two
    recordings together on an event that happened in only one of them.
    """
    x = np.concatenate([
        silence(3.0), clap(0.99),          # the rustle, louder
        silence(4.0), clap(0.40),          # the real clap, quieter
        silence(2.0), speech(3.0),
    ])
    assert find_clap(x, SR).seconds == pytest.approx(3.0, abs=0.05)


def test_a_hint_finds_the_quieter_clap_at_the_time_given():
    x = np.concatenate([
        silence(3.0), clap(0.99),
        silence(4.0), clap(0.40),
        silence(2.0), speech(3.0),
    ])
    found = find_clap(x, SR, expect=7.1, tolerance=1.5)
    assert found.seconds == pytest.approx(7.03, abs=0.1)


def test_the_hint_window_is_respected_on_both_sides():
    x = np.concatenate([silence(3.0), clap(0.99), silence(4.0), clap(0.40), silence(3.0)])
    # a window that excludes the loud one must not reach back for it
    found = find_clap(x, SR, expect=7.0, tolerance=1.0)
    assert 6.0 <= found.seconds <= 8.0


def test_prominence_is_measured_against_the_recording_not_the_window():
    """A two-second window is mostly clap, so its own median is the clap.

    Measured that way a clean clap looks unremarkable, and the CLI's "this may
    be a door rather than the clap" warning would fire on every hinted run.
    """
    x = np.concatenate([silence(3.0), clap(0.99), silence(4.0), clap(0.60), silence(3.0)])
    hinted = find_clap(x, SR, expect=7.0, tolerance=1.0)
    assert hinted.prominence_db > 20


def test_a_hint_past_the_end_of_the_recording_is_an_error():
    with pytest.raises(SystemExit):
        find_clap(take([3.0, 3.0]), SR, expect=500.0, tolerance=1.0)
