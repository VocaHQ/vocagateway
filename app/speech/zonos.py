"""Runs ZONOS3-Mini on the GPU of an Apple-silicon Mac, through MLX Audio."""

from __future__ import annotations

import threading
from itertools import takewhile
from pathlib import Path
from typing import Any

from app.errors import SpeechProcessError
from app.speech.catalog import SpeechModel, Voice
from app.speech.engine import Speech

_PCM_SCALE = 32_767
_FRAMES_PER_SECOND = 15
# Far slower than anyone speaks. It ends the rare run that would never stop itself.
_SLOWEST_CHARACTERS_PER_SECOND = 3
_SPARE_SECONDS = 5


class ZonosSpeechEngine:
    """Blocking calls, meant for a worker thread."""

    def __init__(self, root: Path, model: SpeechModel) -> None:
        self.root = root
        self.model = model
        self._runtime: Any = None

    def load(self) -> None:
        if self._runtime is not None:
            return
        from mlx_audio import tts

        try:
            self._runtime = tts.load(self.root)
        except (LookupError, OSError, ValueError) as error:
            raise SpeechProcessError(
                "The voice model is incomplete. Delete and download it again."
            ) from error

    def speak(
        self, text: str, voice: Voice, language: str | None, cancelled: threading.Event
    ) -> Speech:
        import zyphra_textnorm

        self.load()
        spoken = language or voice.languages[0]
        # The model was taught numbers and dates as words, and gets digits wrong. A
        # new normalizer each time, because each one remembers the texts it was given.
        words = zyphra_textnorm.Normalizer().normalize(text, spoken)
        seconds = len(words) / _SLOWEST_CHARACTERS_PER_SECOND + _SPARE_SECONDS
        parts = self._runtime.generate(
            words,
            voice=voice.id.lower(),
            lang_code=spoken,
            max_tokens=int(seconds * _FRAMES_PER_SECOND),
            text_normalization=False,
            stream=True,
        )
        try:
            samples = b"".join(map(_pcm, takewhile(lambda _: not cancelled.is_set(), parts)))
        except ValueError as error:
            raise SpeechProcessError("The voice model could not speak.") from error
        if not samples and not cancelled.is_set():
            raise SpeechProcessError("The voice model returned no audio.")
        return Speech(samples, int(self._runtime.sample_rate))

    def close(self) -> None:
        from mlx import core

        self._runtime = None
        core.clear_cache()


def _pcm(part: Any) -> bytes:
    import numpy as np

    samples = np.asarray(part.audio).reshape(-1).clip(-1, 1) * _PCM_SCALE
    encoded: bytes = samples.astype("<i2").tobytes()
    return encoded
