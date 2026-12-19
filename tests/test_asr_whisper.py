"""Slicing the clap-relative boundaries out of each recording.

The model itself is not exercised here -- that needs a checkpoint and real
audio, which is what the dry run and then the recording are for. What *is*
tested is the arithmetic that decides which samples the model is shown, because
an off-by-one there would feed Whisper the wrong words and every number in the
report would be describing a different sentence.
"""

from __future__ import annotations

import numpy as np
import pytest

from mend.asr_audio import Segment
from mend.asr_whisper import DEFAULT_ASR_MODEL, cut

SR = 16000


def ramp(seconds: float) -> np.ndarray:
    """A signal whose value identifies its own sample index."""
    return np.arange(int(seconds * SR), dtype=np.float32)


def test_boundaries_are_measured_from_the_clap_not_the_file_start():
    x = ramp(10.0)
    clap = int(2.0 * SR)
    (clip,) = cut(x, SR, clap, [Segment(1.0, 2.0)])
    assert len(clip) == SR
    # a boundary of 1.0s after a clap at 2.0s is sample 48000
    assert clip[0] == pytest.approx(3.0 * SR)


def test_the_same_boundaries_land_on_different_samples_in_each_device():
    """Which is the whole point: one table of times, two clap offsets."""
    x = ramp(10.0)
    segments = [Segment(1.0, 2.0)]
    (close,) = cut(x, SR, int(1.0 * SR), segments)
    (far,) = cut(x, SR, int(1.37 * SR), segments)
    assert far[0] - close[0] == pytest.approx(0.37 * SR)
    assert len(close) == len(far)


def test_every_segment_comes_back_in_order():
    x = ramp(30.0)
    segments = [Segment(0.0, 1.0), Segment(2.0, 3.5), Segment(5.0, 6.0)]
    clips = cut(x, SR, 0, segments)
    assert [len(c) for c in clips] == [SR, int(1.5 * SR), SR]
    assert [c[0] for c in clips] == [0, 2.0 * SR, 5.0 * SR]


def test_a_boundary_past_the_end_is_clamped_not_an_error():
    """An edited segments.tsv can easily run past the end of the recording."""
    x = ramp(5.0)
    (clip,) = cut(x, SR, 0, [Segment(4.0, 9.0)])
    assert len(clip) == SR
    assert clip[-1] == pytest.approx(5.0 * SR - 1)


def test_a_segment_entirely_past_the_end_still_returns_a_clip():
    """Whisper must never be handed a zero-length array.

    A clip of nothing makes the feature extractor fail halfway through a batch,
    which would lose the transcripts of the lines that were fine.
    """
    x = ramp(5.0)
    (clip,) = cut(x, SR, 0, [Segment(20.0, 25.0)])
    assert len(clip) > 0
    assert not clip.any()


def test_a_negative_boundary_is_clamped_to_the_start():
    x = ramp(5.0)
    (clip,) = cut(x, SR, 0, [Segment(-1.0, 1.0)])
    assert len(clip) == SR
    assert clip[0] == 0


def test_clips_are_float32_whatever_went_in():
    clips = cut(np.arange(SR, dtype=np.float64), SR, 0, [Segment(0.0, 0.5)])
    assert clips[0].dtype == np.float32


def test_the_default_model_is_the_one_the_brief_names():
    assert DEFAULT_ASR_MODEL == "openai/whisper-large-v3-turbo"
