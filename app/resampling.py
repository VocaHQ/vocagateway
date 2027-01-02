"""Streaming sample rate conversion for live audio.

Uploads go through FFmpeg, but a live stream arrives in small chunks at whatever
rate the client's microphone runs. Engines that only accept 16 kHz need it
converted as it comes, with no click where two chunks meet.
"""

from __future__ import annotations

import math
from array import array
from operator import mul

# Zero crossings kept on each side of the filter. Eight puts what would alias
# into speech far enough down for a recognizer not to hear it.
_LOBES = 8


class StreamResampler:
    """A windowed-sinc converter that keeps its state between chunks."""

    def __init__(self, source_rate: int, target_rate: int) -> None:
        shared = math.gcd(source_rate, target_rate)
        self._up = target_rate // shared
        self._down = source_rate // shared
        # Below the lower of the two Nyquist limits, as a share of the source's.
        self._cutoff = min(1, target_rate / source_rate)
        self._half = math.ceil(_LOBES / self._cutoff)
        self._kernels: dict[int, list[float]] = {}
        # Silence before the first sample, so the filter has a left side there.
        self._pending = array("f", bytes(4 * self._half))
        # Where the next output sample falls, in units of 1/up source samples.
        self._position = self._half * self._up

    def push(self, samples: list[float]) -> array[float]:
        if self._up == self._down:
            return array("f", samples)
        self._pending.extend(samples)
        converted = array("f")
        last = len(self._pending) - self._half
        index, phase = divmod(self._position, self._up)
        while index < last:
            window = self._pending[index - self._half + 1 : index + self._half + 1]
            converted.append(sum(map(mul, window, self._kernel(phase))))
            self._position += self._down
            index, phase = divmod(self._position, self._up)
        self._forget(index - self._half)
        return converted

    def _forget(self, count: int) -> None:
        """Drop samples that no later output will read."""
        dropped = min(max(0, count), len(self._pending))
        self._pending = self._pending[dropped:]
        self._position -= dropped * self._up

    def _kernel(self, phase: int) -> list[float]:
        kernel = self._kernels.get(phase)
        if kernel is None:
            offset = phase / self._up
            kernel = [self._weight(tap - offset) for tap in range(1 - self._half, self._half + 1)]
            self._kernels[phase] = kernel
        return kernel

    def _weight(self, distance: float) -> float:
        if abs(distance) >= self._half:
            return 0
        angle = math.pi * distance * self._cutoff
        sinc = math.sin(angle) / angle if angle else 1
        window = math.cos(math.pi * distance / (2 * self._half)) ** 2
        return self._cutoff * sinc * window
