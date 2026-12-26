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
from app.speech.catalog import SPEECH_CATALOG, SpeechModel, Voice
from app.speech.encoding import encode
from app.speech.engine import SherpaSpeechEngine, Speech, SpeechEngine, runtime_available
from app.speech.pieces import split

IDLE_SECONDS = 600
_DISCONNECT_POLL_SECONDS = 0.25

type Disconnected = Callable[[], Awaitable[bool]]
type EngineFactory = Callable[[Path, SpeechModel], SpeechEngine]


@dataclass(frozen=True, slots=True)
class SpeechRequest:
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
        engine_factory: EngineFactory = SherpaSpeechEngine,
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

    def model(self) -> SpeechModel | None:
        """The installed voice model."""
        for model in SPEECH_CATALOG:
            if self.models.installed_path(model.id) is not None:
                return model
        return None

    def default_voice(self, model: SpeechModel) -> Voice:
        """The operator's choice, or the first voice when *model* does not have it."""
        return model.voice(self.runtime_config.speech_voice or "") or model.voices[0]

    def choose_voice(self, voice: Voice) -> None:
        self.runtime_config.speech_voice = voice.id
        self.runtime_config.save(self.settings.config_path)

    @property
    def busy(self) -> bool:
        return self._in_line > 0

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def require_model(self) -> SpeechModel:
        model = self.model()
        if model is None or not runtime_available():
            raise errors.APIProblem(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "speech_unavailable",
                "No voice model is installed on this gateway.",
            )
        return model

    async def speak(self, request: SpeechRequest, disconnected: Disconnected) -> SpokenAudio:
        """Start speaking, and return once there is something to play."""
        model = self.require_model()
        chunks: asyncio.Queue[bytes | None] = asyncio.Queue()
        audio = SpokenAudio(chunks, asyncio.create_task(self._produce(model, request, chunks)))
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
        self._engine = None
        self._engine_model = None

    async def _produce(
        self, model: SpeechModel, request: SpeechRequest, chunks: asyncio.Queue[bytes | None]
    ) -> None:
        """Fill *chunks*, ending with None.

        The queue has no limit on purpose. Generating is faster than playing, and
        waiting for a client that plays as it reads would hold up everyone else.
        The text length bounds how much there can be.
        """
        try:
            async with self._place_in_line():
                pieces = self._pieces(model, request)
                async for chunk in encode(pieces, request.response_format, request.speed):
                    chunks.put_nowait(chunk)
        except (errors.SpeechProcessError, OSError, RuntimeError) as error:
            # The runtime's own message can quote the text, so it stays out.
            raise errors.APIProblem(
                status.HTTP_502_BAD_GATEWAY,
                "speech_failed",
                "The voice model could not speak this text.",
                recoverable=True,
            ) from error
        finally:
            chunks.put_nowait(None)

    async def _pieces(self, model: SpeechModel, request: SpeechRequest) -> AsyncIterator[Speech]:
        texts = split(request.text)
        while text := next(texts, None):
            yield await self._say(model, request, text)

    async def _say(self, model: SpeechModel, request: SpeechRequest, text: str) -> Speech:
        cancelled = threading.Event()
        engine = self._loaded(model)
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
            self._engine = self._engine_factory(path, model)
            self._engine_model = model.id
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
    models = model_manager.ModelManager(
        settings.resolved_models_dir() / "speech",
        catalog=tuple(model.as_catalog_model() for model in SPEECH_CATALOG),
        retired_catalog=(),
    )
    return SpeechManager(settings, models, run_config)
