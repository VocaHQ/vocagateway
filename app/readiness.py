from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from app.engines import EngineProvider
from app.logs import get_logger
from app.models.base import EngineHealth, TranscriptionEngine

WarmupState = Literal[
    "pending", "warming", "complete", "unsupported", "unavailable", "failed", "offloaded"
]
_log = get_logger("models")
INITIAL_CHECK_TIMESTAMP = -1.0
IDLE_OFFLOAD_POLL_SECONDS = 1.0


@runtime_checkable
class WarmableEngine(Protocol):
    async def warmup(self) -> int: ...


@runtime_checkable
class IdleOffloadProvider(Protocol):
    @property
    def model_is_offloaded(self) -> bool: ...

    def offload_if_idle(self, *, now: float | None = None) -> bool: ...


@dataclass(frozen=True, slots=True)
class ReadinessDetails:
    health: EngineHealth
    checked_age_seconds: float
    warmup_state: WarmupState
    warmed_bytes: int


class ReadinessMonitor:
    """Caches inexpensive engine probes and coordinates best-effort model prefetching."""

    def __init__(self, provider: EngineProvider, ttl_seconds: float = 5.0) -> None:
        self.provider = provider
        self.ttl_seconds = ttl_seconds
        self._lock = asyncio.Lock()
        self._engine: TranscriptionEngine | None = None
        self._health: EngineHealth | None = None
        self._checked_at = INITIAL_CHECK_TIMESTAMP
        self._warmup_state: WarmupState = "pending"
        self._warmed_bytes = 0
        self._last_warmed_bytes = 0

    async def probe(self, *, force: bool = False) -> EngineHealth:
        engine = self.provider.current()
        now = time.monotonic()
        if self._engine is not engine:
            self._reset_for_engine(engine)
        cached = self._cached_health(now, force)
        if cached is not None:
            return cached
        async with self._lock:
            engine = self.provider.current()
            now = time.monotonic()
            if self._engine is not engine:
                self._reset_for_engine(engine)
            cached = self._cached_health(now, force)
            if cached is not None:
                return cached
            try:
                health = await engine.health()
            except Exception:
                health = EngineHealth(ready=False, name=type(engine).__name__)
            self._engine = engine
            self._health = health
            self._checked_at = time.monotonic()
            return health

    async def warmup(self) -> None:
        async with self.provider.lease() as engine:
            if self._engine is not engine:
                self._reset_for_engine(engine)
            self._warmup_state = "warming"
            health = await self.probe(force=True)
            if not health.ready:
                self._warmup_state = "unavailable"
                _log.warning("No speech model is ready to transcribe.")
                return
            if not isinstance(engine, WarmableEngine):
                self._warmup_state = "unsupported"
                return
            try:
                warmed_bytes = await engine.warmup()
            except Exception as error:
                _log.error("%s could not be loaded: %s.", health.name, type(error).__name__)
                if self.provider.current() is engine:
                    self._warmup_state = "failed"
                return
            if self.provider.current() is engine:
                self._warmed_bytes = warmed_bytes
                self._last_warmed_bytes = warmed_bytes
                self._warmup_state = "complete" if warmed_bytes > 0 else "unsupported"
                _log.info("%s is ready.", health.name)
                await self.probe(force=True)

    async def monitor_idle_offload(self, poll_seconds: float = IDLE_OFFLOAD_POLL_SECONDS) -> None:
        provider = self.provider
        if not isinstance(provider, IdleOffloadProvider):
            return
        while True:
            await asyncio.sleep(poll_seconds)
            self._check_idle_offload(provider)

    async def details(self) -> ReadinessDetails:
        health = await self.probe()
        self._refresh_reloaded_state()
        age = max(0, time.monotonic() - self._checked_at)
        return ReadinessDetails(
            health=health,
            checked_age_seconds=age,
            warmup_state=self._warmup_state,
            warmed_bytes=self._warmed_bytes,
        )

    def _reset_for_engine(self, engine: TranscriptionEngine) -> None:
        self._engine = engine
        self._health = None
        self._checked_at = INITIAL_CHECK_TIMESTAMP
        self._warmup_state = "pending"
        self._warmed_bytes = 0
        self._last_warmed_bytes = 0

    def _cached_health(self, now: float, force: bool) -> EngineHealth | None:
        if force or self._health is None:
            return None
        if now - self._checked_at >= self.ttl_seconds:
            return None
        return self._health

    def _refresh_reloaded_state(self) -> None:
        provider = self.provider
        if (
            self._warmup_state == "offloaded"
            and isinstance(provider, IdleOffloadProvider)
            and not provider.model_is_offloaded
        ):
            self._warmup_state = "complete"
            self._warmed_bytes = self._last_warmed_bytes

    def _check_idle_offload(self, provider: IdleOffloadProvider) -> None:
        if provider.offload_if_idle():
            self._warmup_state = "offloaded"
            self._warmed_bytes = 0
