"""Transcript segments as subtitles, and the word pieces some engines give as segments."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.models.base import Segment

_MILLISECONDS_PER_SECOND = 1000
_SECONDS_PER_MINUTE = 60
_MINUTES_PER_HOUR = 60
# Two lines of 42 characters, and seven seconds, are the usual limits for a
# subtitle someone has to read while watching.
_MAXIMUM_CHARACTERS = 84
_MAXIMUM_SECONDS = 7
_PAUSE_SECONDS = 0.8
# How long the last piece before a pause lasts when the model does not say.
_PIECE_SECONDS = 0.4
_SENTENCE_ENDS = (".", "?", "!", "。", "？", "！", "।")  # noqa: RUF001
# SentencePiece writes the space before a word as this character.
_WORD_MARK = "\u2581"


def srt(segments: Iterable[Segment]) -> str:
    cues = []
    for number, segment in enumerate(segments, start=1):
        start = _clock(segment.start, ",")
        end = _clock(segment.end, ",")
        cues.append(f"{number}\n{start} --> {end}\n{segment.text}\n")
    return "\n".join(cues)


def vtt(segments: Iterable[Segment]) -> str:
    cues = ["WEBVTT\n"]
    for segment in segments:
        start = _clock(segment.start, ".")
        end = _clock(segment.end, ".")
        text = segment.text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        cues.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(cues)


def _clock(seconds: float, separator: str) -> str:
    whole, milliseconds = divmod(round(seconds * _MILLISECONDS_PER_SECOND), 1000)
    minutes, second = divmod(whole, _SECONDS_PER_MINUTE)
    hour, minute = divmod(minutes, _MINUTES_PER_HOUR)
    clock = ":".join(str(part).zfill(2) for part in (hour, minute, second))
    return clock + separator + str(milliseconds).zfill(3)


def within(segments: Iterable[Segment], seconds: float) -> tuple[Segment, ...]:
    """Cut what an engine estimated past the end of the recording."""
    return tuple(
        Segment(segment.start, min(segment.end, seconds), segment.text)
        for segment in segments
        if segment.start < seconds
    )


@dataclass(frozen=True, slots=True)
class _Piece:
    text: str
    start: float
    end: float


def segments_from_pieces(
    text: str,
    pieces: Sequence[str],
    starts: Sequence[float],
    durations: Sequence[float] = (),
) -> tuple[Segment, ...]:
    """Group a model's timed word pieces into readable segments.

    Returns nothing when the pieces do not spell *text*: a model that rewrites
    its output afterwards, or splits characters into bytes, would otherwise get
    subtitles that differ from its transcript.
    """
    words = [piece.replace(_WORD_MARK, " ") for piece in pieces]
    if not words or len(words) != len(starts) or _letters("".join(words)) != _letters(text):
        return ()
    timed = _timed(words, starts, durations)
    groups: list[list[_Piece]] = [[timed[0]]]
    for piece in timed[1:]:
        if _starts_segment(groups[-1], piece):
            groups.append([])
        groups[-1].append(piece)
    return tuple(Segment(group[0].start, group[-1].end, _written(group)) for group in groups)


def _written(group: Sequence[_Piece]) -> str:
    return "".join(piece.text for piece in group).strip()


def _letters(text: str) -> str:
    return "".join(text.split())


def _timed(
    words: Sequence[str], starts: Sequence[float], durations: Sequence[float]
) -> list[_Piece]:
    pieces = []
    for index, word in enumerate(words):
        start = float(starts[index])
        length = float(durations[index]) if len(durations) == len(words) else _PIECE_SECONDS
        end = start + length
        if index + 1 < len(words):
            # Never into the next piece, and never before this one begins.
            end = max(start, min(end, float(starts[index + 1])))
        pieces.append(_Piece(word, start, end))
    return pieces


def _starts_segment(group: Sequence[_Piece], piece: _Piece) -> bool:
    written = _written(group)
    if piece.start - group[-1].end >= _PAUSE_SECONDS:
        return True
    # A language written without spaces can break anywhere; others only between words.
    if not piece.text.startswith(" ") and piece.text.isascii():
        return False
    too_long = len(written) + len(piece.text) > _MAXIMUM_CHARACTERS
    too_slow = piece.end - group[0].start > _MAXIMUM_SECONDS
    return written.endswith(_SENTENCE_ENDS) or too_long or too_slow
