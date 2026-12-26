"""Runs Phonon voices through the `ptts` runtime."""

from __future__ import annotations

import threading
from itertools import takewhile
from pathlib import Path
from typing import Any

from app import system
from app.errors import SpeechProcessError
from app.speech.catalog import SpeechModel, Voice
from app.speech.engine import Speech

# More threads than this make a single voice slower.
_MOST_THREADS = 4
_PCM_SCALE = 32_767


class PhononSpeechEngine:
    """Blocking calls, meant for a worker thread."""

    def __init__(self, root: Path, model: SpeechModel, cpu_threads: int = 0) -> None:
        self.root = root
        self.model = model
        self.threads = min(_MOST_THREADS, system.inference_thread_count(cpu_threads))
        self._runtime: Any = None

    def load(self) -> None:
        if self._runtime is not None:
            return
        import ptts

        ptts.set_num_threads(self.threads)
        try:
            runtime = ptts.TTS(
                str(self.root), lang=self.model.languages[0], quant="q8", device="cpu"
            )
            # All of them, because the runtime looks for a name it does not know online.
            for voice in self.model.voices:
                runtime.add_voice(voice.id, str(self.root / "voices" / f"{voice.id}.safetensors"))
        except (LookupError, ValueError) as error:
            raise SpeechProcessError(
                "The voice model is incomplete. Delete and download it again."
            ) from error
        self._runtime = runtime

    def speak(
        self, text: str, voice: Voice, language: str | None, cancelled: threading.Event
    ) -> Speech:
        self.load()
        try:
            with self._runtime.stream(text, voice=voice.id) as audio:
                samples = b"".join(map(_pcm, takewhile(lambda _: not cancelled.is_set(), audio)))
        except (LookupError, ValueError) as error:
            raise SpeechProcessError("The voice model could not speak.") from error
        if not samples and not cancelled.is_set():
            raise SpeechProcessError("The voice model returned no audio.")
        return Speech(samples, int(self._runtime.sample_rate))

    def close(self) -> None:
        self._runtime = None


def _pcm(samples: Any) -> bytes:
    encoded: bytes = (samples.clip(-1, 1) * _PCM_SCALE).astype("<i2").tobytes()
    return encoded
