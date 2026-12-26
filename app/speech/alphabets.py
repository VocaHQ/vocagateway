"""Tells which languages a text can be in from the alphabet it is written in."""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Iterable
from types import MappingProxyType

# Keyed by how Unicode names begin. Only languages some voice model speaks.
_LANGUAGES = MappingProxyType(
    {
        "ARABIC": ("ar",),
        "CJK": ("zh", "ja"),
        "CYRILLIC": ("ru", "uk", "bg"),
        "DEVANAGARI": ("hi",),
        "GREEK": ("el",),
        "HANGUL": ("ko",),
        "HIRAGANA": ("ja",),
        "KATAKANA": ("ja",),
        "TELUGU": ("te",),
    }
)
_LATIN = "LATIN"
_NOT_LATIN = frozenset(code for codes in _LANGUAGES.values() for code in codes)


def language_for(text: str, spoken: Iterable[str]) -> str | None:
    """The first of the *spoken* languages that *text* can be in, going by its letters.

    A voice given another alphabet reads nonsense aloud instead of failing.
    """
    alphabet = _alphabet(text)
    if alphabet is None:
        return next(iter(spoken), None)
    if alphabet == _LATIN:
        return next((code for code in spoken if code not in _NOT_LATIN), None)
    written = _LANGUAGES.get(alphabet, ())
    return next((code for code in spoken if code in written), None)


def _alphabet(text: str) -> str | None:
    """The one most letters belong to, or None for a text without letters."""
    names = (unicodedata.name(letter, "").split(" ")[0] for letter in text if letter.isalpha())
    counted = Counter(names)
    # Japanese mixes these with the characters it shares with Chinese.
    if counted["HIRAGANA"] or counted["KATAKANA"]:
        return "HIRAGANA"
    return max(counted, key=counted.__getitem__, default=None)
