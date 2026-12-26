"""Owns the voice model: which one is installed, when it is loaded, whose turn it is."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from starlette import status

from app import config, errors, model_manager, runtime_config
from app.logs import get_logger
from app.speech.catalog import SPEECH_CATALOG, SpeechModel, Voice
from app.speech.downloads import SpeechModelManager
from app.speech.encoding import encode
from app.speech.engine import Speech, SpeechEngine
from app.speech.pieces import split
from app.speech.runtimes import create_engine, runtime_problem

IDLE_SECONDS = 600
_log = get_logger("speech")
_DISCONNECT_POLL_SECONDS = 0.25

type Disconnected = Callable[[], Awaitable[bool]]
type EngineFactory = Callable[[Path, SpeechModel], SpeechEngine]


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    model: SpeechModel
    text: str
    voice: Voice
    language: str | None
    response_format: str
    speed: float


class SpokenAudio:
    """Encoded speech, arriving while the model is still speaking."""

    def __init__(self, chunks: asyncio.Queue[bytes | None], work: asyncio.Task[None]) -> None:
        self._chunks = chunks
        self._work = work
        self._first: bytes | None = None

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunk = self._first
        while chunk is not None:
            yield chunk
            chunk = await self._chunks.get()
        await self._work

    async def start(self, disconnected: Disconnected) -> None:
        """Wait for the first sound, so an early failure can still be an error response."""
        while not await self._arrived():
            if await disconnected():
                raise _gone()
        if self._first is None:
            await self._work

    async def aclose(self) -> None:
        """Stop the model if it is still speaking, and wait until it has."""
        self._work.cancel()
        await asyncio.wait((self._work,))
        if not self._work.cancelled():
            self._work.exception()

    async def _arrived(self) -> bool:
        try:
            async with asyncio.timeout(_DISCONNECT_POLL_SECONDS):
                self._first = await self._chunks.get()
        except TimeoutError:
            return False
        return True


class SpeechManager:
    def __init__(
        self,
        settings: config.Settings,
        models: model_manager.ModelManager,
        run_config: runtime_config.RuntimeConfig,
        engine_factory: EngineFactory = create_engine,
    ) -> None:
        self.settings = settings
        self.models = models
        self.runtime_config = run_config
        self._engine_factory = engine_factory
        self._engine: SpeechEngine | None = None
        self._engine_model: str | None = None
        # One at a time: two at once make both callers wait longer.
        self._turn = asyncio.Semaphore(1)
        self._in_line = 0
        self._last_used = time.monotonic()

    def installed(self) -> list[SpeechModel]:
        """The voice models that can speak on this machine, the default one first."""
        usable = [
            model
            for model in SPEECH_CATALOG
            if self.models.installed_path(model.id) is not None and runtime_problem(model) is None
        ]
        return sorted(usable, key=lambda model: model.id != self.runtime_config.speech_model)

    def model(self) -> SpeechModel | None:
        """The default voice model."""
        return next(iter(self.installed()), None)

    def default_voice(self, model: SpeechModel) -> Voice:
        """The operator's choice, or the first voice when *model* does not have it."""
        return model.voice(self.runtime_config.speech_voice or "") or model.voices[0]

    def choose_voice(self, model: SpeechModel, voice: Voice) -> None:
        self.runtime_config.speech_model = model.id
        self.runtime_config.speech_voice = voice.id
        self.runtime_config.save(self.settings.config_path)
        _log.info("The default voice is now %s of %s.", voice.label, model.label)

    @property
    def busy(self) -> bool:
        return self._in_line > 0

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def require_model(self, model_id: str | None = None) -> SpeechModel:
        """The default model, or the installed one called *model_id*."""
        models = self.installed()
        model = next((entry for entry in models if model_id in {None, entry.id}), None)
        if model is None and models:
            raise errors.APIProblem(
                status.HTTP_404_NOT_FOUND, "unknown_model", "That voice model is not installed."
            )
        if model is None:
            raise errors.APIProblem(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "speech_unavailable",
                "No voice model is installed on this gateway.",
            )
        return model

    async def speak(self, request: SpeechRequest, disconnected: Disconnected) -> SpokenAudio:
        """Start speaking, and return once there is something to play."""
        chunks: asyncio.Queue[bytes | None] = asyncio.Queue()
        audio = SpokenAudio(chunks, asyncio.create_task(self._produce(request, chunks)))
        try:
            await audio.start(disconnected)
        except BaseException:
            await audio.aclose()
            raise
        return audio

    def offload_if_idle(self, *, now: float | None = None) -> bool:
        idle = (now or time.monotonic()) - self._last_used
        if not self.loaded or self.busy or idle < IDLE_SECONDS:
            return False
        self.unload()
        return True

    def unload(self) -> None:
        if self._engine is not None:
            self._engine.close()
            _log.info("Unloaded the voice model.")
        self._engine = None
        self._engine_model = None

    async def _produce(self, request: SpeechRequest, chunks: asyncio.Queue[bytes | None]) -> None:
        """Fill *chunks*, ending with None.

        The queue has no limit on purpose. Generating is faster than playing, and
        waiting for a client that plays as it reads would hold up everyone else.
        The text length bounds how much there can be.
        """
        try:
            async with self._place_in_line():
                started = time.monotonic()
                pieces = self._pieces(request)
                async for chunk in encode(pieces, request.response_format, request.speed):
                    chunks.put_nowait(chunk)
                _log.info(
                    "Spoke %d characters in %.1f s with %s.",
                    len(request.text),
                    time.monotonic() - started,
                    request.model.label,
                )
        except (errors.SpeechProcessError, OSError, RuntimeError) as error:
            # The runtime's own message can quote the text, so it stays out.
            _log.error("%s could not speak: %s.", request.model.label, type(error).__name__)
            raise errors.APIProblem(
                status.HTTP_502_BAD_GATEWAY,
                "speech_failed",
                "The voice model could not speak this text.",
                recoverable=True,
            ) from error
        finally:
            chunks.put_nowait(None)

    async def _pieces(self, request: SpeechRequest) -> AsyncIterator[Speech]:
        texts = split(request.text)
        while text := next(texts, None):
            yield await self._say(request, text)

    async def _say(self, request: SpeechRequest, text: str) -> Speech:
        cancelled = threading.Event()
        engine = self._loaded(request.model)
        work = asyncio.create_task(
            asyncio.to_thread(_speak_piece, engine, request, text, cancelled)
        )
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            # The model runs in a thread, which cannot be interrupted, only asked
            # to stop. The turn ends when it really has.
            cancelled.set()
            await _settled(work)
            raise

    def _loaded(self, model: SpeechModel) -> SpeechEngine:
        path = self.models.installed_path(model.id)
        if path is None:
            raise errors.SpeechProcessError("The voice model was removed.")
        if self._engine is None or self._engine_model != model.id:
            # Before loading the next one: two at once may not fit in memory.
            self.unload()
            self._engine = self._engine_factory(path, model)
            self._engine_model = model.id
            _log.info("Loading %s.", model.label)
        return self._engine

    @asynccontextmanager
    async def _place_in_line(self) -> AsyncIterator[None]:
        if self._in_line > self.settings.maximum_queued_transcriptions:
            raise _overloaded()
        self._in_line += 1
        try:
            async with self._own_turn():
                yield
        finally:
            self._in_line -= 1
            self._last_used = time.monotonic()

    @asynccontextmanager
    async def _own_turn(self) -> AsyncIterator[None]:
        try:
            async with asyncio.timeout(self.settings.transcription_queue_timeout_seconds):
                await self._turn.acquire()
        except TimeoutError as error:
            raise _overloaded() from error
        try:
            yield
        finally:
            self._turn.release()


def _speak_piece(
    engine: SpeechEngine, request: SpeechRequest, text: str, cancelled: threading.Event
) -> Speech:
    return engine.speak(text, request.voice, request.language, cancelled).trimmed()


async def _settled(work: asyncio.Task[Speech]) -> None:
    while not work.done():
        # Cancelled again while waiting: keep waiting, for the reason above.
        with suppress(asyncio.CancelledError):
            await asyncio.wait((work,))
    if not work.cancelled():
        # Read it, or asyncio reports an exception nobody saw.
        work.exception()


def _gone() -> errors.APIProblem:
    return errors.APIProblem(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "client_disconnected",
        "The client left before the speech was ready.",
        recoverable=True,
    )


def _overloaded() -> errors.APIProblem:
    return errors.APIProblem(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "engine_overloaded",
        "Too many requests are waiting to be spoken.",
        recoverable=True,
    )


def build_manager(
    settings: config.Settings, run_config: runtime_config.RuntimeConfig
) -> SpeechManager:
    models = SpeechModelManager(
        settings.resolved_models_dir() / "speech",
        catalog=tuple(model.as_catalog_model() for model in SPEECH_CATALOG),
        retired_catalog=(),
    )
    return SpeechManager(settings, models, run_config)
