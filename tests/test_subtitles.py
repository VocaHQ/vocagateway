from __future__ import annotations

from app.models.base import Segment
from app.subtitles import segments_from_pieces, srt, within


def test_pieces_become_sentences() -> None:
    pieces = ["\u2581Hel", "lo", ".", "\u2581How", "\u2581are", "\u2581you", "?"]
    starts = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75]
    durations = [0.25 for _ in starts]
    assert segments_from_pieces("Hello. How are you?", pieces, starts, durations) == (
        Segment(0.25, 1, "Hello."),
        Segment(1, 2, "How are you?"),
    )


def test_a_pause_ends_a_segment() -> None:
    segments = segments_from_pieces("one two", [" one", " two"], [0, 5], [0.5, 0.5])
    assert segments == (Segment(0, 0.5, "one"), Segment(5, 5.5, "two"))


def test_long_speech_breaks_between_words() -> None:
    pieces = [piece for _ in range(60) for piece in (" wo", "rd")]
    text = "".join(pieces).strip()
    starts = [index / 10 for index in range(len(pieces))]
    segments = segments_from_pieces(text, pieces, starts)
    assert len(segments) > 1
    assert all(len(segment.text) <= 84 for segment in segments)
    assert " ".join(segment.text for segment in segments) == text


def test_pieces_that_differ_from_the_transcript_are_not_used() -> None:
    assert segments_from_pieces("$20", [" twenty", " dollars"], [0, 1]) == ()
    assert segments_from_pieces("one two", [" one", " two"], [0]) == ()
    assert segments_from_pieces("", [], []) == ()


def test_times_carry_into_the_next_minute_and_hour() -> None:
    assert "00:00:59,999 --> 01:01:00,000" in srt([Segment(59.9994, 3659.9996, "x")])


def test_nothing_is_shown_after_the_recording_ends() -> None:
    segments = [Segment(0, 4, "one"), Segment(5, 5.5, "two")]
    assert within(segments, 3) == (Segment(0, 3, "one"),)
