"""Splits text so that speech can start before all of it is generated."""

from __future__ import annotations

import re
from collections.abc import Iterator

# Characters a piece needs before it may end. The first is short, so the first
# sound comes early; each later one can take longer to generate, because the
# pieces before it are still playing.
_ENOUGH = (30, 30, 60, 100, 150)
# A sentence this long is cut at a comma, and at any space beyond the second limit.
_LONG = 300
_TOO_LONG = 400
_BREAK = re.compile(r"\s+|(?<=[。！？、，])")
_SENTENCE_END = re.compile(r"[.!?।؟…。！？][\"'”’»)\]]*$")
_CLAUSE_END = re.compile("[,;:،、，]$")
# "Dr. Rao" and "J. Rao" are one name, not two sentences.
_ABBREVIATION = re.compile(
    r"\b(?:[^\W\d_]|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|vs|etc|e\.g|i\.e)\.$", re.I
)


def split(text: str) -> Iterator[str]:
    """Pieces of *text* to speak one after another, whole sentences where possible."""
    start = 0
    count = 0
    for gap in _BREAK.finditer(text):
        piece = text[start : gap.start()]
        enough = _ENOUGH[min(count, len(_ENOUGH) - 1)]
        if _may_end(piece, enough, new_line="\n" in gap.group()):
            yield piece
            start = gap.end()
            count += 1
    if _is_spoken(text[start:]):
        yield text[start:]


def _may_end(piece: str, enough: int, *, new_line: bool) -> bool:
    if len(piece) < enough or not _is_spoken(piece):
        return False
    if len(piece) >= _TOO_LONG or new_line:
        return True
    if len(piece) >= _LONG and _CLAUSE_END.search(piece):
        return True
    return bool(_SENTENCE_END.search(piece)) and not _ABBREVIATION.search(piece)


def _is_spoken(piece: str) -> bool:
    return any(character.isalnum() for character in piece)
