"""The tinyasr C library (`tinyasr.h`, `tinylid.h`), loaded with ctypes.

Upstream publishes sources rather than a Python package, so the shared library
is built separately (`scripts/build_tinyasr.py`, or the container image) and
opened here by path.

Freeing is tied to Python object lifetime. A decode that timed out keeps running
in its worker thread, and freeing the model under it would crash the gateway, so
every recognition holds a reference to the model it runs on and the memory goes
back when the last one is dropped.
"""

from __future__ import annotations

import ctypes
import json
import weakref
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from app import errors

SAMPLE_RATE_HZ = 16_000
# The library version that reads the model files the catalog pins. Upstream
# raises it whenever older builds can no longer load what it publishes.
REQUIRED_VERSION = 10
_ERROR_BYTES = 512
_LANGUAGE_BYTES = 32
_DEFAULT_BEAM = 0
# Files are pushed in pieces this long, so the library never holds a whole one.
_PUSH_SECONDS = 30
_PUSH_SAMPLES = SAMPLE_RATE_HZ * _PUSH_SECONDS

_POINTER = ctypes.c_void_p
_TEXT = ctypes.c_char_p
_SIZE = ctypes.c_size_t
_UINT = ctypes.c_uint32
_INT = ctypes.c_int32
_FLOATS = ctypes.POINTER(ctypes.c_float)

# Function name -> result type, then argument types.
_PROTOTYPES: MappingProxyType[str, tuple[Any, tuple[Any, ...]]] = MappingProxyType(
    {
        "tinyasr_version": (_UINT, ()),
        "tinyasr_load_file": (_POINTER, (_TEXT, _TEXT, _TEXT, _SIZE)),
        "tinyasr_free": (None, (_POINTER,)),
        "tinyasr_set_threads": (None, (_POINTER, _UINT)),
        "tinyasr_lang_count": (_UINT, (_POINTER,)),
        "tinyasr_lang": (_TEXT, (_POINTER, _UINT)),
        "tinyasr_file_new": (_POINTER, (_POINTER, _TEXT, _UINT, _TEXT, _SIZE)),
        "tinyasr_file_push": (None, (_POINTER, _FLOATS, _SIZE)),
        "tinyasr_file_finish": (None, (_POINTER,)),
        "tinyasr_file_next": (_TEXT, (_POINTER,)),
        "tinyasr_file_free": (None, (_POINTER,)),
        "tinyasr_session_new": (
            _POINTER,
            (_POINTER, _TEXT, _POINTER, _UINT, ctypes.c_int, _TEXT, _SIZE),
        ),
        "tinyasr_session_push": (_TEXT, (_POINTER, _FLOATS, _SIZE)),
        "tinyasr_session_free": (None, (_POINTER,)),
        "tinylid_load": (_POINTER, (_TEXT, _SIZE)),
        "tinylid_free": (None, (_POINTER,)),
        "tinylid_set_vad": (_INT, (_POINTER, _TEXT, _SIZE)),
        "tinylid_detect": (_INT, (_POINTER, _FLOATS, _SIZE, _TEXT, _TEXT, _SIZE, _FLOATS)),
    }
)


@dataclass(frozen=True, slots=True)
class Word:
    """A recognized word, in seconds from the start of the audio."""

    text: str
    start: float
    end: float
    # Written without a space before it, as Chinese and Japanese are.
    join: bool = False

    @property
    def spaced(self) -> str:
        return self.text if self.join else f" {self.text}"


@dataclass(frozen=True, slots=True)
class Detection:
    language: str
    probability: float


def words_from(payload: list[dict[str, Any]]) -> list[Word]:
    return [
        Word(
            text=str(entry["text"]),
            start=float(entry["start"]),
            end=float(entry["end"]),
            join=bool(entry.get("join", False)),
        )
        for entry in payload
    ]


def written(words: list[Word]) -> str:
    return "".join(word.spaced for word in words).strip()


@lru_cache(maxsize=1)
def load_library(path: Path) -> Any:
    """Open the library once, and refuse a build that cannot read the pinned models."""
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise errors.EngineUnavailableError(
            "The tinyasr library is missing or was built for another system."
        ) from error
    try:
        _declare(library)
    except AttributeError as error:
        raise errors.EngineUnavailableError("The tinyasr library is incomplete.") from error
    version = int(library.tinyasr_version())
    if version < REQUIRED_VERSION:
        raise errors.EngineUnavailableError(
            f"The tinyasr library is version {version}, and its models need {REQUIRED_VERSION}. "
            "Build it again with scripts/build_tinyasr.py."
        )
    return library


def _declare(library: Any) -> None:
    for name, (result_type, argument_types) in _PROTOTYPES.items():
        function = getattr(library, name)
        function.restype = result_type
        function.argtypes = argument_types


def _own(owner: object, release: Any, pointer: int) -> None:
    """Free a native object with its Python owner, but never at interpreter exit.

    A worker thread may still be inside the library then, and the process is
    about to hand its memory back anyway.
    """
    finalizer: Any = weakref.finalize(owner, release, pointer)
    finalizer.atexit = False


def _float_pointer(samples: array[float]) -> Any:
    return (ctypes.c_float * len(samples)).from_buffer(samples)


class TinyAsrModel:
    """A loaded speech model with its voice activity detector."""

    def __init__(self, library: Any, model_path: Path, vad_path: Path, threads: int) -> None:
        self.library = library
        message = ctypes.create_string_buffer(_ERROR_BYTES)
        pointer = library.tinyasr_load_file(
            str(model_path).encode(), str(vad_path).encode(), message, _ERROR_BYTES
        )
        if not pointer:
            raise RuntimeError(_reason(message))
        self.pointer = pointer
        _own(self, library.tinyasr_free, pointer)
        library.tinyasr_set_threads(pointer, threads)
        self.languages: tuple[str, ...] = tuple(
            library.tinyasr_lang(pointer, index).decode()
            for index in range(library.tinyasr_lang_count(pointer))
        )

    def transcribe(self, samples: array[float], language: str) -> list[Word]:
        """Full-context recognition of a finished recording."""
        return [word for piece in _FileDecode(self, language).run(samples) for word in piece]


class _FileDecode:
    def __init__(self, model: TinyAsrModel, language: str) -> None:
        self._model = model
        message = ctypes.create_string_buffer(_ERROR_BYTES)
        pointer = model.library.tinyasr_file_new(
            model.pointer, language.encode(), _DEFAULT_BEAM, message, _ERROR_BYTES
        )
        if not pointer:
            raise RuntimeError(_reason(message))
        self._pointer = pointer
        _own(self, model.library.tinyasr_file_free, pointer)

    def run(self, samples: array[float]) -> Iterator[list[Word]]:
        library = self._model.library
        for start in range(0, len(samples), _PUSH_SAMPLES):
            piece = samples[start : start + _PUSH_SAMPLES]
            library.tinyasr_file_push(self._pointer, _float_pointer(piece), len(piece))
            yield from self._ready()
        library.tinyasr_file_finish(self._pointer)
        yield from self._ready()

    def _ready(self) -> Iterator[list[Word]]:
        payload = self._model.library.tinyasr_file_next(self._pointer)
        while payload is not None:
            yield words_from(json.loads(payload))
            payload = self._model.library.tinyasr_file_next(self._pointer)


class LiveSession:
    """Incremental recognition in one language, which cannot change midway."""

    def __init__(self, model: TinyAsrModel, language: str) -> None:
        self.language = language
        self._model = model
        message = ctypes.create_string_buffer(_ERROR_BYTES)
        pointer = model.library.tinyasr_session_new(
            model.pointer, language.encode(), None, _DEFAULT_BEAM, 0, message, _ERROR_BYTES
        )
        if not pointer:
            raise RuntimeError(_reason(message))
        self._pointer = pointer
        _own(self, model.library.tinyasr_session_free, pointer)
        self._final: list[Word] = []
        self._open: list[Word] = []

    def push(self, samples: array[float]) -> None:
        if not samples:
            return
        payload = self._model.library.tinyasr_session_push(
            self._pointer, _float_pointer(samples), len(samples)
        )
        for event in json.loads(payload or b"[]"):
            self._apply(event)

    @property
    def text(self) -> str:
        return written([*self._final, *self._open])

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "commit":
            self._final.extend(words_from(event["words"]))
            self._open = []
        elif kind == "partial":
            self._open = words_from([*event["open"], *event["tail"]])


class LanguageDetector:
    """tinylid: which of a few candidate languages is being spoken."""

    def __init__(self, library: Any, model_path: Path, vad_path: Path) -> None:
        self._library = library
        weights = model_path.read_bytes()
        pointer = library.tinylid_load(weights, len(weights))
        if not pointer:
            raise RuntimeError("The language detection model could not be read.")
        self._pointer = pointer
        _own(self, library.tinylid_free, pointer)
        voice_activity = vad_path.read_bytes()
        if library.tinylid_set_vad(pointer, voice_activity, len(voice_activity)) != 0:
            raise RuntimeError("The voice activity model could not be read.")

    def detect(self, samples: array[float], candidates: tuple[str, ...]) -> Detection | None:
        """The likeliest candidate, or None when nobody speaks."""
        if not samples:
            return None
        language = ctypes.create_string_buffer(_LANGUAGE_BYTES)
        probability = ctypes.c_float()
        found = self._library.tinylid_detect(
            self._pointer,
            _float_pointer(samples),
            len(samples),
            ",".join(candidates).encode(),
            language,
            _LANGUAGE_BYTES,
            ctypes.byref(probability),
        )
        if found != 1:
            return None
        return Detection(language.value.decode(), float(probability.value))


def _reason(message: Any) -> str:
    return str(message.value.decode(errors="replace")) or "tinyasr gave no reason."
