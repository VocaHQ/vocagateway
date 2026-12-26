"""Runs one text-to-speech model through sherpa-onnx."""

from __future__ import annotations

import threading
from array import array
from dataclasses import dataclass
from importlib import util as importlib_util
from pathlib import Path
from typing import Any, Protocol

from app import system
from app.errors import SpeechProcessError
from app.speech.catalog import SpeechModel, Voice

# Supertonic's own tag for "not told which language this is".
ANY_LANGUAGE = "na"
_PCM_SCALE = 32_767
_KEEP_GOING = 1


@dataclass(frozen=True, slots=True)
class Speech:
    """Mono 16-bit PCM."""

    samples: bytes
    sample_rate: int


class SpeechEngine(Protocol):
    def load(self) -> None: ...

    def speak(
        self, text: str, voice: Voice, language: str | None, cancelled: threading.Event
    ) -> Speech: ...


def runtime_available() -> bool:
    return importlib_util.find_spec("sherpa_onnx") is not None


class SherpaSpeechEngine:
    """Blocking calls, meant for a worker thread."""

    def __init__(self, root: Path, model: SpeechModel, cpu_threads: int = 0) -> None:
        self.root = root
        self.model = model
        self.threads = system.inference_thread_count(cpu_threads)
        self._runtime: Any = None

    def load(self) -> None:
        if self._runtime is not None:
            return
        import sherpa_onnx

        files = {name.split(".")[0]: str(self.root / name) for name in self.model.required_files}
        supertonic = sherpa_onnx.OfflineTtsSupertonicModelConfig(
            duration_predictor=files["duration_predictor"],
            text_encoder=files["text_encoder"],
            vector_estimator=files["vector_estimator"],
            vocoder=files["vocoder"],
            tts_json=files["tts"],
            unicode_indexer=files["unicode_indexer"],
            voice_style=files["voice"],
        )
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                supertonic=supertonic, num_threads=self.threads, provider="cpu"
            )
        )
        if not config.validate():
            raise SpeechProcessError("The voice model is incomplete. Delete and download it again.")
        self._runtime = sherpa_onnx.OfflineTts(config)

    def speak(
        self, text: str, voice: Voice, language: str | None, cancelled: threading.Event
    ) -> Speech:
        import sherpa_onnx

        self.load()
        options = sherpa_onnx.GenerationConfig()
        options.sid = voice.speaker
        options.extra = {"lang": language or ANY_LANGUAGE}

        audio = self._runtime.generate(text, options, _Progress(cancelled))
        samples = _pcm(audio.samples)
        if not samples and not cancelled.is_set():
            raise SpeechProcessError("The voice model returned no audio.")
        return Speech(samples, int(audio.sample_rate))


class _Progress:
    """Called by the runtime after each part. Zero makes it stop."""

    def __init__(self, cancelled: threading.Event) -> None:
        self.cancelled = cancelled

    def __call__(self, _samples: Any, _done: float) -> int:
        return 0 if self.cancelled.is_set() else _KEEP_GOING


def _pcm(samples: Any) -> bytes:
    return array("h", (int(max(-1, min(1, level)) * _PCM_SCALE) for level in samples)).tobytes()
