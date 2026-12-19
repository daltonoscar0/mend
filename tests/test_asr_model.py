"""What reaches the cleanup model, and the rule about never replacing it.

The normalisation assertions here are deliberately about *current* behaviour
rather than desired behaviour. `mend-clean` normalises with `spoken_form`, which
was written for injector output, and the pilot feeds it recogniser output
unchanged on purpose -- substituting canonical numbers first would be tuning the
system against the recordings. These tests pin down what that costs, so a later
change to `spoken_form` cannot quietly move a published pilot number.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mend.asr_model import (
    DEFAULT_MODEL,
    MEND_REPO,
    describe_damage,
    ensure_mend_model,
    normalise_report,
)


# --------------------------------------------------------------------------
# what the normaliser does to recogniser output
# --------------------------------------------------------------------------


def test_the_report_covers_the_two_shapes_the_brief_names():
    inputs = [row["input"] for row in normalise_report()]
    assert "$12,000" in inputs
    assert "10%" in inputs


def test_the_currency_symbol_and_percent_sign_reach_the_model():
    """`spoken_form` strips its set from the edges of a token only.

    '$' is not in the set at all, an internal comma is never at an edge, and
    '%' is in neither position nor set. So the model is handed `$12,000` and
    `96%`, neither of which occurs anywhere in its training data -- the
    injector's disfluent side has bare digits.
    """
    rows = {row["input"]: row for row in normalise_report()}
    assert rows["$12,000"]["normalised"] == "$12,000"
    assert rows["10%"]["normalised"] == "10%"
    assert rows["96%"]["normalised"] == "96%"


def test_the_scoring_tokeniser_strips_those_symbols_back_out():
    """Which is why the damage is to the model's input, not to the score."""
    rows = {row["input"]: row for row in normalise_report()}
    assert rows["$12,000"]["scored_tokens"] == ["12000"]
    assert rows["10%"]["scored_tokens"] == ["10"]


def test_a_hyphenated_numeral_is_closed_up_by_the_scoring_tokeniser():
    """The reason canonicalisation has to split number hyphens first.

    `twenty-eighth` becomes the single token `twentyeighth`, which no longer
    matches the same words spoken separately.
    """
    rows = {row["input"]: row for row in normalise_report()}
    assert rows["twenty-eighth"]["scored_tokens"] == ["twentyeighth"]


def test_ordinary_text_passes_through_unharmed():
    rows = {row["input"]: row for row in normalise_report()}
    assert rows["No, wait until spring."]["normalised"] == "no wait until spring"
    assert rows["It's been running like a freight train."]["normalised"] == (
        "it's been running like a freight train"
    )


def test_describe_damage_names_the_symbols_it_found():
    notes = describe_damage(normalise_report(["$12,000", "freight train"]))
    assert len(notes) == 1
    assert "'$'" in notes[0]


def test_describe_damage_is_silent_on_clean_text():
    assert describe_damage(normalise_report(["no wait until spring"])) == []


# --------------------------------------------------------------------------
# never replacing a model
# --------------------------------------------------------------------------


def test_an_existing_model_directory_is_returned_untouched(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    assert ensure_mend_model(model, quiet=True) == model
    assert (model / "config.json").read_text() == "{}"


def test_a_live_symlink_into_a_training_run_is_left_alone(tmp_path):
    """outputs/model is normally a symlink into outputs/mixed/model.

    The pilot's whole claim is that it scores a model nobody tuned against these
    recordings. Downloading over a local checkpoint would quietly change which
    model the numbers describe.
    """
    real = tmp_path / "mixed" / "model"
    real.mkdir(parents=True)
    link = tmp_path / "model"
    link.symlink_to(real)
    assert ensure_mend_model(link, quiet=True) == link
    assert link.is_symlink()


def test_a_dangling_symlink_is_an_error_not_an_invitation_to_download(tmp_path):
    link = tmp_path / "model"
    link.symlink_to(tmp_path / "gone")
    with pytest.raises(SystemExit) as caught:
        ensure_mend_model(link, quiet=True)
    assert "pointing at nothing" in str(caught.value)


def test_the_published_repo_is_the_one_the_readme_names():
    assert MEND_REPO == "daltonoscar0/mend-flan-t5-small"
    assert DEFAULT_MODEL == Path("outputs/model")
