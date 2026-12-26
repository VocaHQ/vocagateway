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

from app import config, errors, model_manager
from app.speech.catalog import SPEECH_CATALOG, SpeechModel, Voice
from app.speech.encoding import encode
from app.speech.engine import SherpaSpeechEngine, SpeechEngine, runtime_available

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


class SpeechManager:
    def __init__(
        self,
        settings: config.Settings,
        models: model_manager.ModelManager,
        engine_factory: EngineFactory = SherpaSpeechEngine,
    ) -> None:
        self.settings = settings
        self.models = models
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

    async def speak(self, request: SpeechRequest, disconnected: Disconnected) -> bytes:
        model = self.require_model()
        async with self._place_in_line():
            cancelled = threading.Event()
            work = asyncio.create_task(self._generate(model, request, cancelled))
            try:
                await _until_done_or_gone(work, disconnected)
            except BaseException:
                # The model runs in a thread, which cannot be interrupted, only
                # asked to stop. The turn ends when it really has.
                cancelled.set()
                await _settled(work)
                raise
            return work.result()

    def offload_if_idle(self, *, now: float | None = None) -> bool:
        idle = (now or time.monotonic()) - self._last_used
        if not self.loaded or self.busy or idle < IDLE_SECONDS:
            return False
        self.unload()
        return True

    def unload(self) -> None:
        self._engine = None
        self._engine_model = None

    async def _generate(
        self, model: SpeechModel, request: SpeechRequest, cancelled: threading.Event
    ) -> bytes:
        try:
            speech = await asyncio.to_thread(
                self._loaded(model).speak,
                request.text,
                request.voice,
                request.language,
                cancelled,
            )
            if cancelled.is_set():
                raise _gone()
            return await encode(speech, request.response_format, request.speed)
        except (errors.SpeechProcessError, OSError, RuntimeError) as error:
            # The runtime's own message can quote the text, so it stays out.
            raise errors.APIProblem(
                status.HTTP_502_BAD_GATEWAY,
                "speech_failed",
                "The voice model could not speak this text.",
                recoverable=True,
            ) from error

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


async def _until_done_or_gone(work: asyncio.Task[bytes], disconnected: Disconnected) -> None:
    while not work.done():
        await asyncio.wait((work,), timeout=_DISCONNECT_POLL_SECONDS)
        if not work.done() and await disconnected():
            raise _gone()


async def _settled(work: asyncio.Task[bytes]) -> None:
    with suppress(asyncio.CancelledError):
        await asyncio.shield(asyncio.wait((work,)))
    if not work.done():
        # This request was cancelled too. Finish the wait before giving up the turn.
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


def build_manager(settings: config.Settings) -> SpeechManager:
    models = model_manager.ModelManager(
        settings.resolved_models_dir() / "speech",
        catalog=tuple(model.as_catalog_model() for model in SPEECH_CATALOG),
        retired_catalog=(),
    )
    return SpeechManager(settings, models)
