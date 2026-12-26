"""What the gateway did lately, for whoever runs it.

An entry never holds a transcript, a text to speak, a token, the name of a key
or device, or an id a client chose: these pages get pasted into bug reports. So
code that logs names what happened and to which model, and for an exception only
its type, because an engine's message can quote what was said.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from starlette.types import ASGIApp, Receive, Scope, Send

ROOT = "vocagateway"
MAXIMUM_ENTRIES = 1000
FILE_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(area: str) -> logging.Logger:
    """The logger for one part of the gateway, such as "models"."""
    return logging.getLogger(f"{ROOT}.{area}")


@dataclass(slots=True)
class LogEntry:
    id: int
    time: datetime
    level: str
    area: str
    message: str
    # How many times in a row this happened. `time` is the latest.
    count: int = 1

    def repeats(self, record: logging.LogRecord) -> bool:
        return (self.level, self.area, self.message) == _identity(record)


class LogBook(logging.Handler):
    """Keeps the latest entries in memory. They are gone after a restart."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self._entries: deque[LogEntry] = deque(maxlen=MAXIMUM_ENTRIES)
        self._next_id = 1
        self._guard = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        moment = datetime.fromtimestamp(record.created, UTC)
        with self._guard:
            latest = self._entries[-1] if self._entries else None
            if latest is not None and latest.repeats(record):
                # A client that keeps asking with an old token must not push
                # everything else out.
                latest.count += 1
                latest.time = moment
                return
            self._entries.append(LogEntry(self._next_id, moment, *_identity(record)))
            self._next_id += 1

    def latest(self, limit: int) -> list[LogEntry]:
        """The newest entries, oldest first."""
        with self._guard:
            return [replace(entry) for entry in self._entries][-limit:]

    @contextmanager
    def recording(self) -> Iterator[None]:
        """Collect entries, and write them to stderr for the service's own log."""
        logger = logging.getLogger(ROOT)
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter(FILE_FORMAT))
        logger.setLevel(logging.INFO)
        logger.addHandler(self)
        logger.addHandler(stream)
        try:
            yield
        finally:
            logger.removeHandler(stream)
            logger.removeHandler(self)


class CrashLog:
    """Notes an error no route expected. Starlette still answers with a 500."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.app(scope, receive, send)
        except Exception as error:
            get_logger("api").error("%s crashed: %s", endpoint(scope), type(error).__name__)
            raise


def endpoint(scope: Scope) -> str:
    """The method and route, with `{session_id}` rather than the id itself."""
    route: Any = scope.get("route")
    path = getattr(route, "path", "an unknown address")
    return f"{scope.get('method', 'WebSocket')} {path}"


def _identity(record: logging.LogRecord) -> tuple[str, str, str]:
    area = record.name.removeprefix(f"{ROOT}.")
    return record.levelname.lower(), area, record.getMessage()
