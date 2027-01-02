from __future__ import annotations

import math
from array import array

import pytest

from app.resampling import StreamResampler

TARGET_RATE = 16_000


def _tone(rate: int, frequency: float, seconds: float = 0.5) -> list[float]:
    return [
        math.sin(2 * math.pi * frequency * index / rate) for index in range(int(rate * seconds))
    ]


def _level(samples: array[float]) -> float:
    """RMS away from both ends, where the filter has only silence on one side."""
    middle = samples[500:-500]
    return math.sqrt(sum(sample * sample for sample in middle) / len(middle))


@pytest.mark.parametrize("rate", [8_000, 22_050, 44_100, 48_000])
def test_speech_frequencies_keep_their_level_and_length(rate: int) -> None:
    converted = StreamResampler(rate, TARGET_RATE).push(_tone(rate, 440))

    assert _level(converted) == pytest.approx(math.sqrt(0.5), rel=0.01)
    assert len(converted) == pytest.approx(TARGET_RATE / 2, abs=20)


def test_frequencies_the_target_cannot_hold_do_not_fold_into_speech() -> None:
    converted = StreamResampler(48_000, TARGET_RATE).push(_tone(48_000, 15_000))

    assert _level(converted) == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("rate", [44_100, 48_000])
def test_chunk_boundaries_leave_no_trace(rate: int) -> None:
    tone = _tone(rate, 300)
    whole = StreamResampler(rate, TARGET_RATE).push(tone)
    resampler = StreamResampler(rate, TARGET_RATE)
    chunked = array("f")
    for start in range(0, len(tone), 777):
        chunked.extend(resampler.push(tone[start : start + 777]))

    assert chunked == whole


def test_matching_rates_pass_through() -> None:
    assert StreamResampler(TARGET_RATE, TARGET_RATE).push([0.5, -0.25]) == array("f", [0.5, -0.25])
