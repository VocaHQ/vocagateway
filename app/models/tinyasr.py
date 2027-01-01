from __future__ import annotations

import asyncio
import sys
import threading
import time
import wave
from array import array
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from app import catalog, errors, system
from app.models import tinyasr_native as native
from app.models.base import EngineHealth, EngineTranscription, TranscriptionOptions
from app.resampling import StreamResampler
from app.subtitles import segments_from_pieces
from app.unpacking import unpacked_names

TRANSCRIPTION_TIMEOUT_SECONDS = 180
MAXIMUM_ERROR_MESSAGE_LENGTH = 240
PCM_SAMPLE_SCALE = 32_768.0
AUTO_LANGUAGE = "auto"
LANGUAGE_TAG_SEPARATOR = "-"
# tinylid listens to 30 s of speech at most, and a minute of recording holds it.
DETECTION_SAMPLES = native.SAMPLE_RATE_HZ * 60
# When a live stream on Auto is checked, in seconds of audio, and how sure the
# detector has to be to change a language already in use. The first answers are
# the least reliable, so they need the most certainty.
LIVE_DETECTION_STEPS: tuple[tuple[float, float], ...] = ((1.5, 0.85), (3, 0.75), (6, 0.6))
LIVE_RETRY_SECONDS = 1
KURDISH = "ku"
# What clients call a variant -> what the model files call it.
VARIANT_ALIASES: MappingProxyType[str, str] = MappingProxyType(
    {
        "nb": "no-bokmål",
        "nn": "no-nynorsk",
        "zh-tw": "zh-hant",
        "zh-hk": "zh-hant",
        "zh-mo": "zh-hant",
        "kmr": "ku-kurmanji",
        "ckb": "ku-sorani",
    }
)


def _spelled(code: str) -> str:
    """One spelling for a code: clients and model files mix case, `-` and `_`."""
    return code.lower().replace("_", LANGUAGE_TAG_SEPARATOR)


def spellings(code: str) -> tuple[str, ...]:
    """What a requested code may be called, most specific first: `nb-NO`, then `nb`."""
    tags = _spelled(code).split(LANGUAGE_TAG_SEPARATOR)
    names = (LANGUAGE_TAG_SEPARATOR.join(tags[:count]) for count in range(len(tags), 0, -1))
    return tuple(VARIANT_ALIASES.get(name, name) for name in names)


def base_language(code: str) -> str:
    return spellings(code)[-1].split(LANGUAGE_TAG_SEPARATOR, maxsplit=1)[0]


@dataclass(frozen=True, slots=True)
class _Loaded:
    """Everything one selected model keeps in memory."""

    model: native.TinyAsrModel
    # None for a model that speaks one language.
    detector: native.LanguageDetector | None
    # What the detector chooses between: one code per spoken language.
    spoken: tuple[str, ...]

    def choices(self, requested: str) -> tuple[str, ...]:
        """The languages a request leaves open. One means there is nothing to detect.

        Kurdish stays open when asked for by name: its two dialects are written
        in different alphabets, and the detector can hear which one it is.
        """
        if requested == AUTO_LANGUAGE:
            return self.spoken
        offered = {_spelled(code): code for code in self.model.languages}
        exact = next((offered[name] for name in spellings(requested) if name in offered), None)
        return (exact or base_language(requested),)

    def needs_detection(self, choices: tuple[str, ...]) -> bool:
        return self.detector is not None and (len(choices) > 1 or choices == (KURDISH,))

    def detect(self, samples: array[float], choices: tuple[str, ...]) -> native.Detection | None:
        if self.detector is None:
            return None
        return self.detector.detect(samples[:DETECTION_SAMPLES], choices)

    def transcribe(self, samples: array[float], requested: str) -> list[native.Word]:
        choices = self.choices(requested)
        language = choices[0]
        if self.needs_detection(choices):
            detected = self.detect(samples, choices)
            language = detected.language if detected else language
        return self.model.transcribe(samples, language)


class TinyAsrEngine:
    """Persistent tinyasr models with batch and incremental recognition."""

    def __init__(
        self,
        model_root: Path | None,
        catalog_model: catalog.CatalogModel | None,
        *,
        library_path: Path,
        cpu_threads: int = 0,
    ) -> None:
        self.model_root = model_root
        self.catalog_model = catalog_model
        self.library_path = library_path
        self.supports_streaming: bool = (
            catalog_model is not None and catalog_model.supports_streaming
        )
        self._threads = system.onnx_thread_count(cpu_threads)
        self._loaded: _Loaded | None = None
        self._load_lock = asyncio.Lock()
        self._inference_lock = asyncio.Lock()
        self.streaming_lock = self._inference_lock

    async def health(self) -> EngineHealth:
        model_name = self.model_root.name if self.model_root else "no-model-selected"
        return EngineHealth(
            ready=self.library_path.is_file() and self._files_present(),
            name=f"{catalog.ENGINE_TINYASR}:{model_name}",
        )

    async def warmup(self) -> int:
        if not (await self.health()).ready or self.model_root is None:
            return 0
        await self._ensure_loaded()
        return sum(entry.stat().st_size for entry in self.model_root.iterdir() if entry.is_file())

    @property
    def model_is_resident(self) -> bool:
        return self._loaded is not None

    def unload(self) -> None:
        self._loaded = None

    async def transcribe(
        self, audio_path: Path, options: TranscriptionOptions
    ) -> EngineTranscription:
        self._check_language(options.language)
        await self._require_ready()
        async with self._inference_lock:
            started = time.monotonic()
            loaded, loaded_now = await self._ensure_loaded()
            load_ms = _elapsed_ms(started) if loaded_now else 0
            started = time.monotonic()
            outcome = await _run_inference(loaded, audio_path, options)
            if not outcome.text:
                raise errors.TranscriptionProcessError("TinyASR returned an empty transcript.")
            return replace(outcome, model_load_ms=load_ms, inference_ms=_elapsed_ms(started))

    async def create_stream(self) -> TinyAsrStream:
        await self._require_ready()
        loaded, _ = await self._ensure_loaded()
        return TinyAsrStream(loaded)

    def configure_stream(self, stream: TinyAsrStream, language: str) -> None:
        self._check_language(language)
        stream.choose_language(language)

    def _files_present(self) -> bool:
        if self.model_root is None or self.catalog_model is None:
            return False
        names = unpacked_names(self.catalog_model.required_files)
        return all((self.model_root / name).is_file() for name in names)

    async def _require_ready(self) -> None:
        if (await self.health()).ready:
            return
        raise errors.EngineUnavailableError(
            "The tinyasr library or the selected model is unavailable. Build the library with "
            "scripts/build_tinyasr.py and download a TinyASR model."
        )

    async def _ensure_loaded(self) -> tuple[_Loaded, bool]:
        if self._loaded is not None:
            return self._loaded, False
        async with self._load_lock:
            if self._loaded is not None:
                return self._loaded, False
            try:
                loaded = await asyncio.to_thread(self._load)
            except (OSError, RuntimeError) as error:
                detail = _detail(error)
                raise errors.EngineUnavailableError(
                    f"TinyASR could not load its model: {detail}"
                ) from error
            self._loaded = loaded
            return loaded, True

    def _load(self) -> _Loaded:
        if self.model_root is None or self.catalog_model is None:
            raise errors.EngineUnavailableError("No TinyASR model is selected.")
        root = self.model_root
        library = native.load_library(self.library_path)
        vad_path = root / catalog.TINYASR_VAD_FILE
        detector_path = root / catalog.TINYASR_LANGUAGE_FILE
        model = native.TinyAsrModel(
            library, root / str(self.catalog_model.marker_file), vad_path, self._threads
        )
        detector = (
            native.LanguageDetector(library, detector_path, vad_path)
            if detector_path.is_file()
            else None
        )
        # Norwegian is listed twice, for its two spellings, but spoken once.
        spoken = tuple(code for code in self.catalog_model.language_codes if code != "nn")
        return _Loaded(model, detector, spoken)

    def _check_language(self, requested: str) -> None:
        if requested == AUTO_LANGUAGE or self.catalog_model is None:
            return
        supported = self.catalog_model.language_codes
        if base_language(requested) in supported:
            return
        choices = ", ".join(supported)
        raise errors.LanguageUnsupportedError(
            f"The selected model does not support {requested}. Choose Auto, {choices}, or "
            "another model."
        )


@dataclass(frozen=True, slots=True)
class _Line:
    text: str
    line_id: int = 0


@dataclass(frozen=True, slots=True)
class _LineEvent:
    line: _Line


@dataclass(frozen=True, slots=True)
class _StreamResult:
    lines: tuple[_Line, ...]


class TinyAsrStream:
    """Live recognition, followed by a more accurate pass over the whole recording.

    The transcript is one line that is replaced as a whole. Its final text comes
    from the recording rather than from the partials, so a language that was
    still uncertain while the person spoke is settled by everything they said.
    """

    def __init__(self, loaded: _Loaded) -> None:
        self._loaded = loaded
        self._language = AUTO_LANGUAGE
        self._choices = loaded.choices(AUTO_LANGUAGE)
        self._detecting = loaded.needs_detection(self._choices)
        self._heard = array("f")
        self._resampler: StreamResampler | None = None
        self._session: native.LiveSession | None = None
        self._listener: Callable[[object], None] | None = None
        self._steps = list(LIVE_DETECTION_STEPS)
        self._next_check = self._steps[0][0]
        # A client that disconnects closes the stream while a chunk may still be
        # decoding in a worker thread, and a session is not safe to share.
        self._lock = threading.Lock()

    def choose_language(self, language: str) -> None:
        self._language = language
        self._choices = self._loaded.choices(language)
        self._detecting = self._loaded.needs_detection(self._choices)

    def add_listener(self, listener: Callable[[object], None]) -> None:
        self._listener = listener

    def add_audio(self, samples: list[float], sample_rate: int) -> None:
        with self._lock:
            if self._resampler is None:
                self._resampler = StreamResampler(sample_rate, native.SAMPLE_RATE_HZ)
            chunk = self._resampler.push(samples)
            self._heard.extend(chunk)
            self._recognize(chunk)
            if self._session is not None and self._session.text and self._listener is not None:
                self._listener(_LineEvent(_Line(self._session.text)))

    def stop(self) -> _StreamResult:
        with self._lock:
            words = self._loaded.transcribe(self._heard, self._language)
            text = native.written(words)
            if not text and self._session is not None:
                text = self._session.text
            return _StreamResult((_Line(text),))

    def close(self) -> None:
        with self._lock:
            self._session = None

    def _recognize(self, chunk: array[float]) -> None:
        """Decode the new chunk, or everything so far when the language changed."""
        language = self._current_language()
        if language is None:
            return
        if self._session is None or self._session.language != language:
            self._session = native.LiveSession(self._loaded.model, language)
            chunk = array("f", self._heard)
        self._session.push(chunk)

    def _current_language(self) -> str | None:
        """The language to decode in now, or None while it is still unknown."""
        if not self._detecting:
            return self._choices[0]
        current = self._session.language if self._session else None
        heard_seconds = len(self._heard) / native.SAMPLE_RATE_HZ
        if not self._steps or heard_seconds < self._next_check:
            return current
        detected = self._loaded.detect(self._heard, self._choices)
        if detected is None:
            self._next_check = heard_seconds + LIVE_RETRY_SECONDS
            return current
        _, certainty = self._steps.pop(0)
        if self._steps:
            self._next_check = max(heard_seconds + LIVE_RETRY_SECONDS, self._steps[0][0])
        if current is None or detected.probability >= certainty:
            return detected.language
        return current


def _elapsed_ms(started: float) -> int:
    return max(0, int((time.monotonic() - started) * 1000))


def _detail(error: BaseException) -> str:
    return str(error)[-MAXIMUM_ERROR_MESSAGE_LENGTH:]


def _read_samples(audio_path: Path) -> array[float]:
    with wave.open(str(audio_path), "rb") as source:
        layout = (source.getsampwidth(), source.getnchannels(), source.getframerate())
        if layout != (2, 1, native.SAMPLE_RATE_HZ):
            raise ValueError("TinyASR expects normalized 16-bit mono WAV audio at 16 kHz.")
        pcm = array("h", source.readframes(source.getnframes()))
    if sys.byteorder != "little":
        pcm.byteswap()
    return array("f", (sample / PCM_SAMPLE_SCALE for sample in pcm))


def _decode(
    loaded: _Loaded, audio_path: Path, options: TranscriptionOptions
) -> EngineTranscription:
    words = loaded.transcribe(_read_samples(audio_path), options.language)
    text = native.written(words)
    if not options.timestamps:
        return EngineTranscription(text)
    segments = segments_from_pieces(
        text,
        [word.spaced for word in words],
        [word.start for word in words],
        [word.end - word.start for word in words],
    )
    return EngineTranscription(text, segments=segments)


async def _run_inference(
    loaded: _Loaded, audio_path: Path, options: TranscriptionOptions
) -> EngineTranscription:
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_decode, loaded, audio_path, options),
            timeout=TRANSCRIPTION_TIMEOUT_SECONDS,
        )
    except TimeoutError as error:
        raise errors.TranscriptionProcessError("TinyASR transcription timed out.") from error
    except Exception as error:
        detail = _detail(error)
        raise errors.TranscriptionProcessError(f"TinyASR failed: {detail}") from error
