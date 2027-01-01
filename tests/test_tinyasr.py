from __future__ import annotations

import asyncio
import dataclasses
import gc
import gzip
import hashlib
import json
import threading
import wave
from importlib import util as importlib_util
from pathlib import Path
from typing import Any

import pytest

from app import errors, model_manager
from app.catalog import DEFAULT_CATALOG, LANGUAGE_NAMES, CatalogModel, catalog_by_id
from app.config import Settings
from app.engines import EngineManager
from app.models import tinyasr_native
from app.models.base import StreamingEngine, TranscriptionOptions
from app.models.tinyasr import TinyAsrEngine
from app.runtime_config import RuntimeConfig

ROOT = Path(__file__).resolve().parent.parent
RATE = 16_000
TOKEN = "t" * 40
MODELS = tuple(model for model in DEFAULT_CATALOG if model.engine == "tinyasr")
EN_RU_UK = catalog_by_id()["tinyasr:en-ru-uk"]
KURDISH = catalog_by_id()["tinyasr:ku"]
SERBIAN = catalog_by_id()["tinyasr:bg-sr-hr-bs-sl-mk"]
NORDIC = catalog_by_id()["tinyasr:nl-sv-no-da-is-af"]
CHINESE = catalog_by_id()["tinyasr:zh"]
KOREAN = catalog_by_id()["tinyasr:ko"]


def _words(*texts: str, **extra: Any) -> list[dict[str, Any]]:
    return [
        {"text": text, "start": float(index), "end": index + 0.5, **extra}
        for index, text in enumerate(texts)
    ]


class FakeLibrary:
    """tinyasr's C API as the engine calls it, recording what it was asked."""

    def __init__(self, *languages: str) -> None:
        self.languages = languages or ("en", "ru", "uk")
        # What each detection answers; None stands for "nobody speaks".
        self.detections: list[tuple[str, float] | None] = []
        self.candidates: list[str] = []
        self.decoded_in: list[str] = []
        self.sessions: list[str] = []
        self.pushed: list[int] = []
        self.result = _words("Hello,", "world.")
        self.freed: list[str] = []
        self.threads = 0
        self.decoding = threading.Event()
        self.proceed = threading.Event()
        self.proceed.set()
        self._pieces: list[bytes] = []

    def tinyasr_load_file(self, *_: object) -> int:
        return 1

    def tinyasr_free(self, _: int) -> None:
        self.freed.append("model")

    def tinyasr_set_threads(self, _: int, threads: int) -> None:
        self.threads = threads

    def tinyasr_lang_count(self, _: int) -> int:
        return len(self.languages)

    def tinyasr_lang(self, _: int, index: int) -> bytes:
        return self.languages[index].encode()

    def tinyasr_file_new(self, _: int, language: bytes, *rest: object) -> int:
        self.decoded_in.append(language.decode())
        return 2

    def tinyasr_file_push(self, *_: object) -> None:
        self.decoding.set()
        self.proceed.wait(5)

    def tinyasr_file_finish(self, _: int) -> None:
        self._pieces = [json.dumps(self.result).encode()] if self.result else []

    def tinyasr_file_next(self, _: int) -> bytes | None:
        return self._pieces.pop() if self._pieces else None

    def tinyasr_file_free(self, _: int) -> None:
        self.freed.append("file")

    def tinyasr_session_new(self, _: int, language: bytes, *rest: object) -> int:
        self.sessions.append(language.decode())
        return 3

    def tinyasr_session_push(self, _: int, samples: object, count: int) -> bytes:
        self.pushed.append(count)
        spoken = _words(self.sessions[-1], "partial")
        return json.dumps([{"type": "partial", "open": spoken, "tail": []}]).encode()

    def tinyasr_session_free(self, _: int) -> None:
        self.freed.append("session")

    def tinylid_load(self, *_: object) -> int:
        return 4

    def tinylid_free(self, _: int) -> None:
        self.freed.append("detector")

    def tinylid_set_vad(self, *_: object) -> int:
        return 0

    def tinylid_detect(self, _: int, *arguments: Any) -> int:
        candidates, language = arguments[2:4]
        probability = arguments[-1]
        self.candidates.append(candidates.decode())
        answer = self.detections.pop(0) if self.detections else None
        if answer is None:
            return 0
        language.value = answer[0].encode()
        probability._obj.value = answer[1]
        return 1


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> FakeLibrary:
    fake = FakeLibrary()
    monkeypatch.setattr(tinyasr_native, "load_library", lambda path: fake)
    return fake


def _engine(tmp_path: Path, model: CatalogModel = EN_RU_UK) -> TinyAsrEngine:
    root = tmp_path / model.key
    root.mkdir(exist_ok=True)
    for name in model.required_files:
        (root / name.removesuffix(".gz")).write_bytes(b"weights")
    library_path = tmp_path / "libtinyasr.so"
    library_path.write_bytes(b"library")
    return TinyAsrEngine(root, model, library_path=library_path, cpu_threads=3)


def _sound(seconds: int) -> list[float]:
    return [0.1 for _ in range(seconds * RATE)]


def _recording(tmp_path: Path, rate: int = RATE) -> Path:
    path = tmp_path / "recording.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(b"\x00\x10" * RATE)
    return path


def _options(language: str = "auto", *, timestamps: bool = False) -> TranscriptionOptions:
    return TranscriptionOptions(language, "raw", timestamps)


async def test_transcribes_with_timed_segments(tmp_path: Path, library: FakeLibrary) -> None:
    engine = _engine(tmp_path)
    outcome = await engine.transcribe(_recording(tmp_path), _options("en-US", timestamps=True))

    assert outcome.text == "Hello, world."
    assert [segment.text for segment in outcome.segments] == ["Hello, world."]
    assert outcome.segments[0].end == pytest.approx(1.5)
    assert library.decoded_in == ["en"]
    assert not library.candidates, "a named language must not be second-guessed"
    assert library.threads == 3


async def test_joined_words_get_no_spaces(tmp_path: Path, library: FakeLibrary) -> None:
    library.result = _words("你", "好", "。", join=True)

    outcome = await _engine(tmp_path).transcribe(_recording(tmp_path), _options("en"))

    assert outcome.text == "你好。"


async def test_auto_detects_among_the_models_languages(
    tmp_path: Path, library: FakeLibrary
) -> None:
    library.detections = [("uk", 0.4)]

    await _engine(tmp_path).transcribe(_recording(tmp_path), _options())

    assert library.candidates == ["en,ru,uk"]
    assert library.decoded_in == ["uk"]


@pytest.mark.parametrize(
    ("model", "native", "requested", "expected"),
    [
        (SERBIAN, ("bg", "sr", "sr_latn"), "sr-Latn", "sr_latn"),
        (SERBIAN, ("bg", "sr", "sr_latn"), "sr", "sr"),
        (NORDIC, ("nl", "no-Bokmål", "no-Nynorsk"), "nb-NO", "no-Bokmål"),
        (NORDIC, ("nl", "no-Bokmål", "no-Nynorsk"), "nb", "no-Bokmål"),
        (NORDIC, ("nl", "no-Bokmål", "no-Nynorsk"), "nn", "no-Nynorsk"),
        (CHINESE, ("zh-Hans", "zh-Hant"), "zh-Hant-TW", "zh-Hant"),
        (CHINESE, ("zh-Hans", "zh-Hant"), "zh-TW", "zh-Hant"),
        (CHINESE, ("zh-Hans", "zh-Hant"), "zh-CN", "zh"),
        (KURDISH, ("ku-Kurmanji", "ku-Sorani"), "ckb", "ku-Sorani"),
    ],
)
async def test_variants_reach_the_model_under_its_own_name(
    tmp_path: Path,
    library: FakeLibrary,
    model: CatalogModel,
    native: tuple[str, ...],
    requested: str,
    expected: str,
) -> None:
    library.languages = native

    await _engine(tmp_path, model).transcribe(_recording(tmp_path), _options(requested))

    assert library.decoded_in == [expected]


async def test_kurdish_dialect_is_heard_even_when_kurdish_was_chosen(
    tmp_path: Path, library: FakeLibrary
) -> None:
    library.languages = ("ku-Kurmanji", "ku-Sorani")
    library.detections = [("ku-Sorani", 0.9)]

    await _engine(tmp_path, KURDISH).transcribe(_recording(tmp_path), _options("ku"))

    assert library.candidates == ["ku"]
    assert library.decoded_in == ["ku-Sorani"]


async def test_norwegian_is_one_candidate_for_the_detector(
    tmp_path: Path, library: FakeLibrary
) -> None:
    await _engine(tmp_path, NORDIC).transcribe(_recording(tmp_path), _options())

    assert library.candidates == ["nl,sv,no,da,is,af"]


async def test_single_language_model_needs_no_detector(
    tmp_path: Path, library: FakeLibrary
) -> None:
    library.languages = ("ko",)

    await _engine(tmp_path, KOREAN).transcribe(_recording(tmp_path), _options())

    assert not library.candidates
    assert library.decoded_in == ["ko"]


async def test_refuses_what_it_cannot_do(tmp_path: Path, library: FakeLibrary) -> None:
    engine = _engine(tmp_path)
    with pytest.raises(errors.LanguageUnsupportedError, match="does not support fr"):
        await engine.transcribe(_recording(tmp_path), _options("fr"))

    with pytest.raises(errors.TranscriptionProcessError, match="16 kHz"):
        await engine.transcribe(_recording(tmp_path, rate=8_000), _options("en"))

    library.result = []
    with pytest.raises(errors.TranscriptionProcessError, match="empty transcript"):
        await engine.transcribe(_recording(tmp_path), _options("en"))


async def test_is_not_ready_without_the_library_or_a_model_file(
    tmp_path: Path, library: FakeLibrary
) -> None:
    engine = _engine(tmp_path)
    assert (await engine.health()).ready is True
    assert await engine.warmup() == 3 * len(b"weights")
    assert engine.model_is_resident is True

    engine.library_path.unlink()
    assert (await engine.health()).ready is False
    with pytest.raises(errors.EngineUnavailableError, match="build_tinyasr"):
        await engine.transcribe(_recording(tmp_path), _options())

    other = _engine(tmp_path)
    (tmp_path / EN_RU_UK.key / "silero_vad.onnx").unlink()
    assert (await other.health()).ready is False


async def test_unloading_waits_for_a_decode_still_running(
    tmp_path: Path, library: FakeLibrary
) -> None:
    """Freeing a model inside a running decode would crash the whole gateway."""
    engine = _engine(tmp_path)
    library.proceed.clear()
    decode = asyncio.create_task(engine.transcribe(_recording(tmp_path), _options("en")))
    await asyncio.to_thread(library.decoding.wait, 5)

    engine.unload()
    gc.collect()
    assert not library.freed

    library.proceed.set()
    await decode
    gc.collect()
    assert sorted(library.freed) == ["detector", "file", "model"]


def test_an_outdated_or_broken_library_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "libtinyasr.so"
    broken.write_bytes(b"not a library")
    with pytest.raises(errors.EngineUnavailableError, match="another system"):
        tinyasr_native.load_library(broken)

    class _Function:
        def __call__(self) -> int:
            return tinyasr_native.REQUIRED_VERSION - 1

    class _Outdated:
        def __getattr__(self, name: str) -> _Function:
            return _Function()

    monkeypatch.setattr(tinyasr_native.ctypes, "CDLL", lambda path: _Outdated())
    with pytest.raises(errors.EngineUnavailableError, match="Build it again"):
        tinyasr_native.load_library(tmp_path / "outdated.so")


async def _stream(engine: TinyAsrEngine, language: str = "auto") -> tuple[Any, list[str]]:
    stream = await engine.create_stream()
    engine.configure_stream(stream, language)
    heard: list[str] = []
    stream.add_listener(lambda event: heard.append(event.line.text))
    return stream, heard


async def test_live_text_is_replaced_by_the_whole_recording(
    tmp_path: Path, library: FakeLibrary
) -> None:
    engine = _engine(tmp_path)
    assert isinstance(engine, StreamingEngine)
    assert engine.supports_streaming is True
    stream, heard = await _stream(engine, "ru")

    stream.add_audio(_sound(1), RATE)
    outcome = stream.stop()
    stream.close()

    assert heard == ["ru partial"]
    assert [(line.line_id, line.text) for line in outcome.lines] == [(0, "Hello, world.")]
    assert library.decoded_in == ["ru"]
    with pytest.raises(errors.LanguageUnsupportedError):
        engine.configure_stream(stream, "fr")


async def test_live_auto_waits_then_replays_when_the_language_changes(
    tmp_path: Path, library: FakeLibrary
) -> None:
    library.detections = [None, ("ru", 0.5), ("uk", 0.6), ("uk", 0.9), ("uk", 0.9)]
    stream, heard = await _stream(_engine(tmp_path))

    stream.add_audio(_sound(1), RATE)
    assert not library.sessions, "no text before the language is known"
    stream.add_audio(_sound(1), RATE)
    assert not library.sessions, "nobody has spoken yet"
    stream.add_audio(_sound(1), RATE)
    assert library.sessions == ["ru"], "the first answer is used even when unsure"
    stream.add_audio(_sound(1), RATE)
    assert library.sessions == ["ru"], "an unsure answer must not replace it"
    stream.add_audio(_sound(2), RATE)
    assert library.sessions == ["ru", "uk"]
    # Everything heard so far, then only what is new.
    assert library.pushed == [3 * RATE, RATE, 6 * RATE]
    assert heard[-1] == "uk partial"

    stream.stop()
    assert library.decoded_in == ["uk"]


async def test_live_audio_is_converted_to_the_models_rate(
    tmp_path: Path, library: FakeLibrary
) -> None:
    stream, _ = await _stream(_engine(tmp_path), "en")

    stream.add_audio(_sound(3), 48_000)

    assert library.pushed[0] == pytest.approx(RATE, abs=20)


def test_every_model_is_pinned_and_names_its_languages() -> None:
    assert len(MODELS) == 37
    for model in MODELS:
        assert model.revision, model.id
        assert {name for name, _ in model.file_digests} == set(model.required_files), model.id
        assert set(model.language_codes) <= set(LANGUAGE_NAMES), model.id
        assert model.supports_streaming is True
        detects = "tinylid.bin.gz" in model.required_files
        assert detects is (len(model.language_codes) > 1 or model is KURDISH), model.id


async def _finished(manager: model_manager.ModelManager) -> None:
    tasks = [handle.task for handle in manager._downloads.values() if handle.task]
    await asyncio.gather(*tasks)


async def test_download_checks_then_unpacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = {name: gzip.compress(name.encode()) for name in KOREAN.required_files}
    model = dataclasses.replace(
        KOREAN,
        revision="main",
        file_digests=tuple(
            (name, hashlib.sha256(content).hexdigest()) for name, content in packed.items()
        ),
    )
    folder = tmp_path / "mirror" / str(model.huggingface_repo) / "resolve/main/models"
    folder.mkdir(parents=True)
    for filename, compressed in packed.items():
        (folder / filename).write_bytes(compressed)
    listing = [model_manager.RepoFile(name, 1) for name in packed]
    monkeypatch.setattr(model_manager, "HF_BASE_URL", (tmp_path / "mirror").as_uri())
    monkeypatch.setattr(model_manager, "_list_repo_folder", lambda *_: listing)
    manager = model_manager.ModelManager(tmp_path / "models", catalog=(model,))

    state = manager.start_download(model.id)
    await asyncio.wait_for(_finished(manager), timeout=5)

    assert state.error is None
    installed = manager.installed_path(model.id)
    assert installed is not None
    assert {entry.name for entry in installed.iterdir()} == {"ko.tzf", "silero_vad.onnx"}
    assert (installed / "ko.tzf").read_bytes() == b"ko.tzf.gz"


def test_selecting_and_deleting_a_model(tmp_path: Path) -> None:
    manager = model_manager.ModelManager(tmp_path / "models", catalog=(KOREAN,))
    root = manager.model_path(KOREAN)
    root.mkdir(parents=True)
    (root / "ko.tzf").write_bytes(b"weights")
    settings = Settings(
        token=TOKEN,
        data_dir=tmp_path,
        whisper_binary=tmp_path / "whisper-cli",
        whisper_model=tmp_path / "model.bin",
        handy_binary=tmp_path / "handy",
        vocamac_app=tmp_path / "VocaMac.app",
    )
    config_path = tmp_path / "config.json"
    engines = EngineManager(settings, RuntimeConfig(sherpa_model="other"), config_path, manager)

    engines.select_model(KOREAN.id)

    current = engines.current()
    assert isinstance(current, TinyAsrEngine)
    assert current.catalog_model == KOREAN
    assert current.library_path == settings.resolved_tinyasr_library()
    saved = RuntimeConfig.load(config_path)
    assert (saved.engine, saved.tinyasr_model, saved.sherpa_model) == ("tinyasr", KOREAN.id, None)

    engines.forget_if_active(KOREAN.id)
    assert RuntimeConfig.load(config_path).tinyasr_model is None


def test_library_location_matches_the_build_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script installs where the gateway looks, without being told to."""
    spec = importlib_util.spec_from_file_location("build", ROOT / "scripts" / "build_tinyasr.py")
    assert spec is not None and spec.loader is not None
    script = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setenv("VOCAGATEWAY_TOKEN", TOKEN)
    monkeypatch.setenv("VOCAGATEWAY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("VOCAGATEWAY_TINYASR_LIBRARY", raising=False)

    expected = script.default_output() / script.LIBRARY_NAME
    assert Settings.from_env().resolved_tinyasr_library() == expected

    monkeypatch.setenv("VOCAGATEWAY_TINYASR_LIBRARY", str(tmp_path / "own.so"))
    assert Settings.from_env().resolved_tinyasr_library() == tmp_path / "own.so"
