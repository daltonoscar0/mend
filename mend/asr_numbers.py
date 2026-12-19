"""Put spoken and written numbers into one form, so they can be compared.

A recogniser is free to write the same utterance as ``twelve thousand``,
``12,000`` or ``$12,000``, and a dictation cleanup model is free to change which
of those it emits. None of that is a disfluency error, but every one of those
differences costs a word in a naive comparison, and the whole point of the ASR
pilot is to find out whether a *price* survived. So both sides go through here
first.

    >>> canonical_numbers("it comes out to $12,000")
    'it comes out to 12000 dollars'
    >>> canonical_numbers("it comes out to twelve thousand")
    'it comes out to 12000'
    >>> canonical_numbers("ninety six percent")
    '96 percent'
    >>> canonical_numbers("hold it until the 28th")
    'hold it until the 28'

Two deliberate asymmetries, both documented rather than hidden:

* ``$12,000`` expands to ``12000 dollars`` because the symbol *means* dollars.
  When the speaker said a bare "twelve thousand" and the recogniser wrote the
  symbol anyway, that leaves one extra token, and it should: the recogniser
  added information the speaker did not utter. Price scoring looks only at the
  numeric value, so it never sees this; only WER does.
* ``one`` becomes ``1`` even in "that one". That is the right reading of "page
  one" and the wrong reading of "that one", but it is applied identically to
  both sides of every comparison, so it cannot favour a system. It does mean a
  price of ``1`` would be unscoreable, which is why no line in the script has
  one.

A run of number words is only merged when it is a *well-formed* numeral. Two
unit words in a row ("ten twelve thousand", which is what a recogniser produces
when it hears a price repair and drops the editing phrase) are read as two
separate numbers, 10 and 12000, not as 22000. Getting that wrong would turn an
unresolved repair into a missing price and misattribute the failure.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# lexicon
# --------------------------------------------------------------------------

#: cardinals below twenty, which occupy a whole sub-hundred group on their own
UNITS = {
    "zero": 0, "oh": 0, "nought": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

#: scale words above the sub-hundred group. ``hundred`` is handled separately
#: because it multiplies the group rather than closing it.
SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000}

#: ordinals, mapped to the cardinal they count. "the twenty eighth" is the
#: twenty-eighth of the month and has to compare equal to Whisper's "the 28th".
ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
}

ORDINAL_TENS = {
    "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
    "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90,
}

#: "a hundred" is one hundred; "a month" is not a number at all, so the article
#: only counts when a scale word follows it.
ARTICLES = {"a", "an"}

_SCALE_AFTER_ARTICLE = set(SCALES) | {"hundred", "hundredth"}


# --------------------------------------------------------------------------
# written forms
# --------------------------------------------------------------------------

_LEAD = re.compile(r"^[(\[\"'‘“]+")
_TRAIL = re.compile(r"[).\],;:!?\"'’”]+$")

_MONEY = re.compile(r"^\$(\d[\d,]*(?:\.\d+)?)$")
_PERCENT = re.compile(r"^(\d[\d,]*(?:\.\d+)?)%$")
_GROUPED = re.compile(r"^(\d{1,3}(?:,\d{3})+)$")
_DIGIT_ORDINAL = re.compile(r"^(\d+)(?:st|nd|rd|th)$", re.IGNORECASE)


def _strip_grouping(digits: str) -> str:
    """``12,000`` -> ``12000``, leaving any decimal part alone."""
    return digits.replace(",", "")


def rewrite_written(token: str) -> Optional[List[str]]:
    """Rewrite one already-written numeral, or return None to leave it alone.

    Edge punctuation is split off and put back, so a sentence-final ``$12,000.``
    is handled without the full stop blocking the match.
    """
    lead = _LEAD.match(token)
    lead_s = lead.group(0) if lead else ""
    core = token[len(lead_s):]
    trail = _TRAIL.search(core)
    trail_s = trail.group(0) if trail else ""
    if trail_s:
        core = core[: -len(trail_s)]
    if not core:
        return None

    out: Optional[List[str]] = None
    m = _MONEY.match(core)
    if m:
        out = [_strip_grouping(m.group(1)), "dollars"]
    if out is None:
        m = _PERCENT.match(core)
        if m:
            out = [_strip_grouping(m.group(1)), "percent"]
    if out is None:
        m = _GROUPED.match(core)
        if m:
            out = [_strip_grouping(m.group(1))]
    if out is None:
        m = _DIGIT_ORDINAL.match(core)
        if m:
            out = [m.group(1)]
    if out is None:
        return None

    out[0] = lead_s + out[0]
    out[-1] = out[-1] + trail_s
    return out


# --------------------------------------------------------------------------
# spoken forms
# --------------------------------------------------------------------------


def _split_hyphens(tokens: Sequence[str]) -> List[str]:
    """``twenty-two`` -> ``twenty two``, but only when both halves are numbers.

    Splitting every hyphen would break *mid-range* and *double-sided*, which are
    ordinary written words the recogniser is entitled to produce.
    """
    out: List[str] = []
    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) > 1 and all(_word_value(p) is not None for p in parts if p):
                out.extend(p for p in parts if p)
                continue
        out.append(tok)
    return out


def _word_value(word: str) -> Optional[Tuple[str, int]]:
    """Classify one lowercase word as part of a numeral, or None."""
    if word in UNITS:
        return ("unit", UNITS[word])
    if word in TENS:
        return ("tens", TENS[word])
    if word in ORDINALS:
        return ("unit", ORDINALS[word])
    if word in ORDINAL_TENS:
        return ("tens", ORDINAL_TENS[word])
    if word in ("hundred", "hundreds", "hundredth"):
        return ("hundred", 100)
    if word in SCALES:
        return ("scale", SCALES[word])
    if word in ("thousandth",):
        return ("scale", 1000)
    if word in ("millionth",):
        return ("scale", 1000000)
    return None


class _Run:
    """One in-progress numeral.

    ``total`` holds everything closed off by a scale word, ``group`` the
    hundreds part of the current scale group, and ``sub`` its 0-99 remainder.
    ``sub_tens`` / ``sub_unit`` are what enforce well-formedness: a sub-hundred
    group takes at most one tens word and at most one unit word, and a teen
    fills both slots at once.
    """

    def __init__(self) -> None:
        self.total = 0
        self.group = 0
        self.sub = 0
        self.sub_tens = False
        self.sub_unit = False
        self.consumed = 0

    @property
    def empty(self) -> bool:
        return self.consumed == 0

    def value(self) -> int:
        return self.total + self.group + self.sub

    def _close_group(self) -> int:
        return self.group + self.sub

    def accept(self, kind: str, value: int) -> bool:
        """Take one more number word, or refuse it and end the run."""
        if kind == "unit":
            if self.sub_unit:
                return False
            if value >= 10:  # a teen is a whole sub-hundred group
                if self.sub_tens:
                    return False
                self.sub_tens = True
            self.sub += value
            self.sub_unit = True
        elif kind == "tens":
            if self.sub_tens or self.sub_unit:
                return False
            self.sub += value
            self.sub_tens = True
        elif kind == "hundred":
            if self.sub == 0:
                return False  # "hundred" with nothing in front of it
            if self.group:
                return False  # "two hundred three hundred" is two numerals
            self.group = self.sub * 100
            self.sub = 0
            self.sub_tens = self.sub_unit = False
        elif kind == "scale":
            carried = self._close_group()
            if carried == 0:
                return False
            if self.total and self.total <= carried * value:
                return False  # scales must descend: "two thousand million" is not one number
            self.total += carried * value
            self.group = self.sub = 0
            self.sub_tens = self.sub_unit = False
        else:  # pragma: no cover - _word_value emits nothing else
            return False
        self.consumed += 1
        return True


def _run_at(tokens: Sequence[str], i: int) -> Tuple[Optional[int], int]:
    """Longest well-formed numeral starting at ``i``.

    Returns ``(value, tokens consumed)``; ``(None, 0)`` when position ``i`` does
    not begin a numeral. ``and`` is absorbed only between two parts of the same
    numeral, so "ten years and five months" stays two numbers.
    """
    run = _Run()
    j = i
    width = 0  # tokens consumed including absorbed "and"
    while j < len(tokens):
        word = tokens[j]
        if word in ARTICLES:
            if run.empty and j + 1 < len(tokens) and tokens[j + 1] in _SCALE_AFTER_ARTICLE:
                if not run.accept("unit", 1):
                    break
                j += 1
                width += 1
                continue
            break
        if word == "and":
            # only an infix, and only when a number word follows it
            if run.empty or j + 1 >= len(tokens) or _word_value(tokens[j + 1]) is None:
                break
            j += 1
            continue
        found = _word_value(word)
        if found is None:
            break
        if not run.accept(*found):
            break
        j += 1
        width = j - i
    if run.empty:
        return None, 0
    return run.value(), width


def canonical_numbers(text: str) -> str:
    """Rewrite every numeral in ``text`` as digits.

    Written numerals are normalised token by token; spoken ones are parsed as
    maximal well-formed runs. Everything that is not a number is returned
    untouched, including its casing.
    """
    raw = text.split()
    tokens: List[str] = []
    for tok in _split_hyphens(raw):
        written = rewrite_written(tok)
        tokens.extend(written if written is not None else [tok])

    lowered = [t.lower().strip(".,;:!?\"'()[]") for t in tokens]
    out: List[str] = []
    i = 0
    while i < len(tokens):
        value, width = _run_at(lowered, i)
        if value is not None and width:
            # keep whatever trailing punctuation the last token carried
            tail = _TRAIL.search(tokens[i + width - 1])
            out.append(str(value) + (tail.group(0) if tail else ""))
            i += width
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def numeric_values(text: str) -> List[str]:
    """Every numeral in ``text``, as canonical digit strings."""
    out = []
    for tok in canonical_numbers(text).split():
        core = _TRAIL.sub("", _LEAD.sub("", tok))
        if core.isdigit():
            out.append(str(int(core)))
    return out
