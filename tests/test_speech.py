from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import wave
from array import array
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from conftest import TOKEN, FakeEngine, FakeNormalizer
from fastapi import FastAPI

from app import system
from app.config import Settings
from app.errors import APIProblem, SpeechProcessError
from app.main import create_app
from app.model_manager import DownloadCancelled, _DownloadHandle
from app.runtime_config import RuntimeConfig
from app.speech import manager as speech_manager
from app.speech.alphabets import language_for
from app.speech.catalog import MARKER_FILE, PHONON, SUPERTONIC, ZONOS, SpeechModel, Voice
from app.speech.encoding import FORMATS, encode
from app.speech.engine import Speech
from app.speech.manager import IDLE_SECONDS, SpeechManager, SpeechRequest
from app.speech.phonon import PhononSpeechEngine
from app.speech.pieces import split
from app.speech.runtimes import runtime_problem
from app.speech.zonos import ZonosSpeechEngine

SPEECH_PATH = "/v1/audio/speech"
VOICES_PATH = "/v1/audio/voices"
MODELS_PATH = "/v1/admin/speech/models"
RATE = 44_100
DECODED_RATE = 8000
ONE_SECOND = Speech(b"\x00\x10" * RATE, RATE)
WAIT_SECONDS = 5
NOWHERE = "nothing has this in it"


class FakeSpeechEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str | None]] = []
        self.error: Exception | None = None
        self.hold = False
        # A piece with one of these in it never finishes, or fails.
        self.hold_on = NOWHERE
        self.fail_on = NOWHERE
        self.started = threading.Event()
        self.running = 0
        self.most_at_once = 0
        self.closed = 0

    def load(self) -> None:
        """Nothing to load."""

    def close(self) -> None:
        self.closed += 1

    def speak(
        self, text: str, voice: Voice, language: str | None, cancelled: threading.Event
    ) -> Speech:
        self.calls.append((text, voice.id, language))
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        self.started.set()
        if self.hold or self.hold_on in text:
            cancelled.wait(WAIT_SECONDS)
        if self.fail_on in text:
            self.error = RuntimeError(f"cannot say {text}")
        self.running -= 1
        if self.error is not None:
            raise self.error
        return ONE_SECOND


@pytest.fixture
def voice_engine() -> FakeSpeechEngine:
    return FakeSpeechEngine()


@pytest.fixture
def speech_app(
    settings: Settings, voice_engine: FakeSpeechEngine, monkeypatch: pytest.MonkeyPatch
) -> FastAPI:
    # CI installs no engines.
    for module in ("app.speech.manager", "app.routes.admin_speech"):
        monkeypatch.setattr(f"{module}.runtime_problem", lambda _model: None)
    app = create_app(settings, engine=FakeEngine(), normalizer=FakeNormalizer())
    manager: SpeechManager = app.state.ctx.speech
    manager._engine_factory = lambda _path, _model: voice_engine
    return app


@pytest.fixture
def manager(speech_app: FastAPI) -> SpeechManager:
    chosen: SpeechManager = speech_app.state.ctx.speech
    install(chosen)
    return chosen


@pytest.fixture
async def speech_client(
    speech_app: FastAPI, authorization: dict[str, str]
) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=speech_app),
        base_url="http://test",
        headers=authorization,
    ) as client:
        yield client


def install(manager: SpeechManager, model: SpeechModel = SUPERTONIC) -> Path:
    root = manager.models.model_path(model.as_catalog_model())
    root.mkdir(parents=True)
    (root / MARKER_FILE).write_text("{}")
    return root


def request(text: str = "Hello") -> SpeechRequest:
    return SpeechRequest(SUPERTONIC, text, SUPERTONIC.voices[0], None, "wav", 1)


async def spoken(manager: SpeechManager, wanted: SpeechRequest) -> bytes:
    audio = await manager.speak(wanted, still_here)
    return b"".join([chunk async for chunk in audio])


async def still_here() -> bool:
    return False


async def gone() -> bool:
    return True


async def test_text_becomes_an_mp3(
    speech_client: httpx.AsyncClient, manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    response = await speech_client.post(
        SPEECH_PATH,
        json={"model": "tts-1", "input": " Hello ", "voice": "m2", "language": "en-GB"},
    )
    assert response.status_code == httpx.codes.OK
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.content
    assert voice_engine.calls == [("Hello", "M2", "en")]


@pytest.mark.parametrize("voice", ["alloy", None])
async def test_openai_voice_names_use_the_default_voice(
    speech_client: httpx.AsyncClient,
    manager: SpeechManager,
    voice_engine: FakeSpeechEngine,
    voice: str | None,
) -> None:
    await speech_client.post(SPEECH_PATH, json={"input": "Hello", "voice": voice})
    assert voice_engine.calls == [("Hello", "F1", None)]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"input": "  "}, "text_empty"),
        ({"input": "...!"}, "text_empty"),
        ({"input": "a" * 4097}, "text_too_long"),
        ({"voice": "nobody"}, "invalid_voice"),
        ({"language": "zh"}, "language_unsupported"),
        ({"response_format": "midi"}, "unsupported_response_format"),
        ({"stream_format": "sse"}, "streaming_not_supported"),
    ],
)
async def test_a_request_that_cannot_work_is_refused(
    speech_client: httpx.AsyncClient,
    manager: SpeechManager,
    voice_engine: FakeSpeechEngine,
    change: dict[str, str],
    code: str,
) -> None:
    response = await speech_client.post(SPEECH_PATH, json={"input": "Hello", **change})
    assert response.status_code == httpx.codes.UNPROCESSABLE_ENTITY
    assert response.json()["error"]["code"] == code
    assert not voice_engine.calls


async def test_the_chosen_voice_is_used_and_kept(
    speech_client: httpx.AsyncClient,
    manager: SpeechManager,
    voice_engine: FakeSpeechEngine,
    settings: Settings,
) -> None:
    chosen = await speech_client.put("/v1/admin/speech/voice", json={"voice": "m3"})
    assert chosen.json()["default_voice"] == "M3"
    await speech_client.post(SPEECH_PATH, json={"input": "Hello", "voice": "alloy"})
    assert voice_engine.calls == [("Hello", "M3", None)]
    assert RuntimeConfig.load(settings.config_path).speech_voice == "M3"
    refused = await speech_client.put("/v1/admin/speech/voice", json={"voice": "alloy"})
    assert refused.json()["error"]["code"] == "invalid_voice"
    # A voice the model does not have, from an older configuration.
    manager.runtime_config.speech_voice = "gone"
    assert (await speech_client.get(VOICES_PATH)).json()["default_voice"] == "F1"


async def test_a_download_can_be_followed_and_cancelled(
    speech_client: httpx.AsyncClient, speech_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = speech_app.state.ctx.speech.models
    cancel = f"{MODELS_PATH}/{SUPERTONIC.id}/cancel"

    async def wait_for_cancel(_model: object, handle: _DownloadHandle) -> None:
        handle.state.downloaded_bytes = 25
        handle.state.total_bytes = 100
        await asyncio.to_thread(handle.cancel.wait, WAIT_SECONDS)
        raise DownloadCancelled

    monkeypatch.setattr(models, "_run_catalog_download", wait_for_cancel)
    await speech_client.post(f"{MODELS_PATH}/{SUPERTONIC.id}/download")
    entry = (await speech_client.get(MODELS_PATH)).json()[0]
    assert (entry["state"], entry["progress"]) == ("downloading", 0.25)
    assert (await speech_client.post(cancel)).status_code == httpx.codes.OK
    await models._downloads[SUPERTONIC.id].task


async def test_only_a_running_download_can_be_cancelled(speech_client: httpx.AsyncClient) -> None:
    refused = await speech_client.post(f"{MODELS_PATH}/{SUPERTONIC.id}/cancel")
    assert refused.json()["error"]["code"] == "download_not_active"


async def test_without_a_voice_model_the_gateway_says_so(speech_client: httpx.AsyncClient) -> None:
    for response in (
        await speech_client.post(SPEECH_PATH, json={"input": "Hello"}),
        await speech_client.get(VOICES_PATH),
    ):
        assert response.status_code == httpx.codes.SERVICE_UNAVAILABLE
        assert response.json()["error"]["code"] == "speech_unavailable"
    capabilities = await speech_client.get("/v1/capabilities")
    assert capabilities.json()["speech"]["supported"] is False


async def test_voices_and_capabilities_describe_the_model(
    speech_client: httpx.AsyncClient, manager: SpeechManager
) -> None:
    listed = (await speech_client.get(VOICES_PATH)).json()
    assert listed["voices"][0] == {"id": "F1", "name": "Female 1", "languages": []}
    assert len(listed["voices"]) == len({voice.speaker for voice in SUPERTONIC.voices})
    assert "hi" in listed["languages"]
    capabilities = await speech_client.get("/v1/capabilities")
    assert capabilities.json()["speech"]["model_id"] == SUPERTONIC.id


async def test_a_failure_does_not_repeat_the_text(
    speech_client: httpx.AsyncClient, manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    voice_engine.error = RuntimeError("cannot say my secret")
    response = await speech_client.post(SPEECH_PATH, json={"input": "my secret"})
    assert response.status_code == httpx.codes.BAD_GATEWAY
    assert response.json()["error"]["code"] == "speech_failed"
    assert "secret" not in response.text


async def test_requests_are_spoken_one_at_a_time(
    manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    await asyncio.gather(*[spoken(manager, request()) for _ in range(3)])
    assert len(voice_engine.calls) == 3
    assert voice_engine.most_at_once == 1
    assert not manager.busy


async def test_a_client_that_leaves_stops_the_model(
    manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    voice_engine.hold = True
    with pytest.raises(APIProblem) as caught:
        await manager.speak(request(), gone)
    assert caught.value.code == "client_disconnected"
    assert voice_engine.running == 0
    voice_engine.hold = False
    assert await spoken(manager, request())


async def test_a_cancelled_request_waits_for_the_model_to_stop(
    manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    voice_engine.hold = True
    task = asyncio.create_task(manager.speak(request(), still_here))
    await asyncio.to_thread(voice_engine.started.wait, WAIT_SECONDS)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert voice_engine.running == 0
    assert not manager.busy


async def test_a_full_line_turns_requests_away(
    settings: Settings, manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    manager._in_line = settings.maximum_queued_transcriptions + 1
    with pytest.raises(APIProblem) as caught:
        await manager.speak(request(), still_here)
    assert caught.value.code == "engine_overloaded"
    assert not voice_engine.calls


async def test_the_model_is_unloaded_when_idle(
    manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    await spoken(manager, request())
    assert manager.loaded
    assert not manager.offload_if_idle()
    later = speech_manager.time.monotonic() + IDLE_SECONDS + 1
    manager._in_line = 1
    assert not manager.offload_if_idle(now=later)
    manager._in_line = 0
    assert manager.offload_if_idle(now=later)
    assert not manager.loaded
    assert voice_engine.closed == 1


async def test_a_voice_model_can_be_removed(
    speech_client: httpx.AsyncClient, manager: SpeechManager
) -> None:
    entry = (await speech_client.get(MODELS_PATH)).json()[0]
    assert entry["state"] == "installed"
    assert entry["license_name"] == "OpenRAIL-M"
    manager._in_line = 1
    refused = await speech_client.delete(f"{MODELS_PATH}/{SUPERTONIC.id}")
    assert refused.json()["error"]["code"] == "model_in_use"
    manager._in_line = 0
    removed = await speech_client.delete(f"{MODELS_PATH}/{SUPERTONIC.id}")
    assert removed.json()["state"] == "not_installed"
    unknown = await speech_client.post(f"{MODELS_PATH}/speech:other/download")
    assert unknown.status_code == httpx.codes.NOT_FOUND


async def two_halves() -> AsyncIterator[Speech]:
    for _ in range(2):
        yield Speech(ONE_SECOND.samples[:RATE], RATE)


async def encoded_all(response_format: str, speed: float, ffmpeg_binary: str = "ffmpeg") -> bytes:
    chunks = encode(two_halves(), response_format, speed, ffmpeg_binary)
    return b"".join([chunk async for chunk in chunks])


def decode(encoded: bytes, *input_options: str) -> bytes:
    command = ["ffmpeg", "-v", "error", *input_options, "-i", "pipe:0"]
    command += ["-f", "s16le", "-ar", str(DECODED_RATE), "pipe:1"]
    return subprocess.run(command, input=encoded, capture_output=True, check=True).stdout


@pytest.mark.parametrize("response_format", FORMATS)
async def test_every_format_holds_the_whole_recording(response_format: str) -> None:
    encoded = await encoded_all(response_format, 1)
    raw = ("-f", "s16le", "-ar", "24000", "-ac", "1") if response_format == "pcm" else ()
    decoded = await asyncio.to_thread(decode, encoded, *raw)
    assert len(decoded) / 2 / DECODED_RATE == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("speed", [0.25, 0.5, 1, 2, 4])
async def test_speed_changes_the_length(speed: float) -> None:
    encoded = await encoded_all("wav", speed)
    # The standard library trusts the length in the header, as players do.
    with wave.open(BytesIO(encoded)) as audio:
        assert audio.getnframes() / audio.getframerate() == pytest.approx(1 / speed, rel=0.1)


async def test_an_encoder_that_fails_is_reported() -> None:
    with pytest.raises(SpeechProcessError):
        await encoded_all("wav", 1, ffmpeg_binary="false")


LONG_TEXT = (
    "The first sentence is long enough to be spoken alone. "
    "The second one follows it and is a good deal longer than the first one was. "
    "The third is the last."
)


@pytest.mark.parametrize("response_format", [name for name in FORMATS if name != "wav"])
async def test_the_first_sound_does_not_wait_for_the_rest(
    manager: SpeechManager, voice_engine: FakeSpeechEngine, response_format: str
) -> None:
    voice_engine.hold_on = "second"
    wanted = SpeechRequest(SUPERTONIC, LONG_TEXT, SUPERTONIC.voices[0], None, response_format, 1)
    audio = await asyncio.wait_for(manager.speak(wanted, still_here), WAIT_SECONDS / 2)
    chunks = aiter(audio)
    assert await anext(chunks)
    assert manager.busy
    await audio.aclose()
    assert voice_engine.running == 0
    assert not manager.busy


async def test_a_slow_listener_does_not_hold_up_others(manager: SpeechManager) -> None:
    slow = await manager.speak(request(LONG_TEXT), still_here)
    assert await asyncio.wait_for(spoken(manager, request()), WAIT_SECONDS)
    await slow.aclose()


async def test_a_failure_part_way_cuts_the_answer_short_without_the_text(
    speech_app: FastAPI,
    manager: SpeechManager,
    voice_engine: FakeSpeechEngine,
    caplog: pytest.LogCaptureFixture,
) -> None:
    voice_engine.fail_on = "second"
    sent: list[dict[str, object]] = []
    body = json.dumps({"input": LONG_TEXT, "response_format": "pcm"}).encode()

    async def receive() -> dict[str, object]:
        if len(received) == 0:
            received.append(body)
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()
        raise AssertionError

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    received: list[bytes] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": SPEECH_PATH,
        "raw_path": SPEECH_PATH.encode(),
        "query_string": b"",
        "headers": [
            (b"authorization", f"Bearer {TOKEN}".encode()),
            (b"content-type", b"application/json"),
        ],
    }
    await asyncio.wait_for(speech_app(scope, receive, send), WAIT_SECONDS)  # type: ignore[arg-type]
    assert sent[0]["status"] == httpx.codes.OK
    assert sent[1]["body"]
    # Never finished, so the server drops the connection.
    assert all(message.get("more_body", True) for message in sent)
    assert "second" not in caplog.text
    assert not manager.busy


def test_text_is_split_into_a_short_start_and_longer_pieces() -> None:
    pieces = list(split(LONG_TEXT))
    assert pieces[0] == "The first sentence is long enough to be spoken alone."
    assert " ".join(pieces) == LONG_TEXT


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hi. Yes.", ["Hi. Yes."]),
        (
            "Please call the office of Dr. Rao about the results. It is open until five.",
            ["Please call the office of Dr. Rao about the results.", "It is open until five."],
        ),
        (
            "The total for this order is $20.50 today. Thanks for coming.",
            ["The total for this order is $20.50 today.", "Thanks for coming."],
        ),
        (
            "नमस्ते, आपकी बैठक आज दोपहर तीन बजे शुरू होगी। कृपया रिपोर्ट लाएँ।",
            ["नमस्ते, आपकी बैठक आज दोपहर तीन बजे शुरू होगी।", "कृपया रिपोर्ट लाएँ।"],
        ),
        (
            "会議は午後三時に始まりますので、印刷した報告書を必ず持ってきてください。お願いします。",
            [
                "会議は午後三時に始まりますので、印刷した報告書を必ず持ってきてください。",
                "お願いします。",
            ],
        ),
        (
            "A heading without a full stop in it\nThen the text.",
            ["A heading without a full stop in it", "Then the text."],
        ),
        ("One sentence is all there is to say. ...", ["One sentence is all there is to say."]),
    ],
)
def test_pieces_end_where_a_speaker_would_pause(text: str, expected: list[str]) -> None:
    assert list(split(text)) == expected


def test_text_without_punctuation_is_still_split() -> None:
    text = ("word " * 800).strip()
    pieces = list(split(text))
    assert " ".join(pieces) == text
    assert max(map(len, pieces)) < 410


def test_the_silence_around_a_piece_is_trimmed() -> None:
    silence = b"\x00\x00" * RATE
    trimmed = Speech(silence + ONE_SECOND.samples + silence, RATE).trimmed()
    assert len(trimmed.samples) / 2 / RATE == pytest.approx(1.4, abs=0.01)
    assert ONE_SECOND.trimmed() == ONE_SECOND


@pytest.fixture
def both_models(manager: SpeechManager) -> SpeechManager:
    install(manager, PHONON)
    return manager


HINDI = "नमस्ते, कैसे हैं आप?"


@pytest.mark.parametrize(
    ("asked", "voice"),
    [
        ({"input": "Hello"}, "Harper"),
        ({"input": "Hello", "voice": "alloy", "model": "tts-1"}, "Harper"),
        ({"input": "Hello", "voice": "hugh"}, "Hugh"),
        # Phonon speaks only English, so the other model takes over.
        ({"input": "Bonjour", "language": "fr"}, "F1"),
        ({"input": HINDI}, "F1"),
        ({"input": "Hello", "voice": "M2"}, "M2"),
        ({"input": "Hello", "model": SUPERTONIC.id}, "F1"),
        ({"input": "2026"}, "Harper"),
    ],
)
async def test_the_model_that_can_do_it_speaks(
    speech_client: httpx.AsyncClient,
    both_models: SpeechManager,
    voice_engine: FakeSpeechEngine,
    asked: dict[str, str],
    voice: str,
) -> None:
    both_models.runtime_config.speech_model = PHONON.id
    response = await speech_client.post(SPEECH_PATH, json=asked)
    assert response.status_code == httpx.codes.OK
    assert [call[1] for call in voice_engine.calls] == [voice]


@pytest.mark.parametrize(
    ("asked", "code"),
    [
        ({"input": HINDI, "voice": "Harper"}, "language_unsupported"),
        ({"input": HINDI, "model": PHONON.id}, "language_unsupported"),
        ({"input": "Hello", "voice": "F1", "model": PHONON.id}, "invalid_voice"),
        ({"input": "Hello", "model": "speech:other"}, "unknown_model"),
    ],
)
async def test_a_named_voice_or_model_is_never_replaced(
    speech_client: httpx.AsyncClient,
    both_models: SpeechManager,
    voice_engine: FakeSpeechEngine,
    asked: dict[str, str],
    code: str,
) -> None:
    response = await speech_client.post(SPEECH_PATH, json=asked)
    assert response.json()["error"]["code"] == code
    assert not voice_engine.calls


async def test_another_installed_model_can_become_the_default(
    speech_client: httpx.AsyncClient, both_models: SpeechManager, settings: Settings
) -> None:
    listed = (await speech_client.get(VOICES_PATH)).json()
    # Downloading a second model changes nothing by itself.
    assert (listed["model"], listed["models"]) == (SUPERTONIC.id, [SUPERTONIC.id, PHONON.id])
    choice = {"model": PHONON.id, "voice": "hugh"}
    chosen = (await speech_client.put("/v1/admin/speech/voice", json=choice)).json()
    assert (chosen["model"], chosen["default_voice"]) == (PHONON.id, "Hugh")
    assert RuntimeConfig.load(settings.config_path).speech_model == PHONON.id
    entries = (await speech_client.get(MODELS_PATH)).json()
    assert [entry["id"] for entry in entries if entry["default"]] == [PHONON.id]
    removed = await speech_client.delete(f"{MODELS_PATH}/{PHONON.id}")
    assert not removed.json()["default"]
    assert (await speech_client.get(VOICES_PATH)).json()["model"] == SUPERTONIC.id


async def test_a_model_this_processor_cannot_run_is_not_used(
    speech_client: httpx.AsyncClient, both_models: SpeechManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.speech.runtimes.importlib_util.find_spec", lambda _name: object())
    monkeypatch.setattr("app.system.lacks_avx2", lambda: True)
    for module in ("app.speech.manager", "app.routes.admin_speech"):
        monkeypatch.setattr(f"{module}.runtime_problem", runtime_problem)
    both_models.runtime_config.speech_model = PHONON.id
    assert both_models.installed() == [SUPERTONIC]
    entry = (await speech_client.get(MODELS_PATH)).json()[1]
    assert not entry["runtime_available"]
    assert "AVX2" in entry["runtime_problem"]


@pytest.mark.parametrize(
    ("machine", "cpuinfo", "lacking"),
    [
        ("x86_64", "flags : sse4_2 avx", True),
        ("x86_64", "flags : avx avx2 fma", False),
        ("aarch64", "Features : asimd", False),
    ],
)
def test_avx2_is_looked_for_on_x86(
    monkeypatch: pytest.MonkeyPatch, machine: str, cpuinfo: str, lacking: bool
) -> None:
    monkeypatch.setattr("app.system.sys.platform", "linux")
    monkeypatch.setattr("app.system.platform.machine", lambda: machine)
    monkeypatch.setattr("app.system._HostDetector._linux_cpuinfo", lambda: cpuinfo)
    assert system.lacks_avx2() is lacking


class FakeStream(list[Any]):
    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *_error: object) -> None:
        """Nothing to close."""


class FakePhonon:
    sample_rate = 24_000

    def __init__(self, root: str, **options: str) -> None:
        self.voices: dict[str, str] = {}
        self.options = options

    def add_voice(self, name: str, path: str) -> None:
        self.voices[name] = path

    def stream(self, _text: str, *, voice: str) -> FakeStream:
        # An unknown name would be looked for online.
        assert voice in self.voices
        return FakeStream([FakeSamples(), FakeSamples()])


class FakeSamples:
    """The few numpy methods used; CI installs no numpy."""

    def clip(self, _low: int, _high: int) -> FakeSamples:
        return self

    def __mul__(self, _scale: int) -> FakeSamples:
        return self

    def astype(self, _kind: str) -> array[int]:
        return array("h", [1, 2])


def test_phonon_speaks_with_its_own_voices(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = SimpleNamespace(TTS=FakePhonon, set_num_threads=lambda _count: None)
    monkeypatch.setitem(sys.modules, "ptts", fake)
    engine = PhononSpeechEngine(tmp_path, PHONON)
    speech = engine.speak("Hello", PHONON.voices[0], None, threading.Event())
    assert speech == Speech(array("h", [1, 2, 1, 2]).tobytes(), 24_000)
    assert set(engine._runtime.voices) == {voice.id for voice in PHONON.voices}
    assert engine._runtime.options["device"] == "cpu"
    cancelled = threading.Event()
    cancelled.set()
    assert not engine.speak("Hello", PHONON.voices[0], None, cancelled).samples


async def test_every_file_of_a_model_is_checked(
    speech_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = speech_app.state.ctx.speech.models
    asked: dict[str, tuple[str, str]] = {}

    def fetch(url: str, target: Path, _state: object, _stop: object, name: str, sha: str) -> None:
        asked[name] = (url, sha)
        target.parent.mkdir(exist_ok=True)
        target.write_text(name)

    monkeypatch.setattr("app.speech.downloads._download_file", fetch)
    models.start_download(PHONON.id)
    await models._downloads[PHONON.id].task
    assert models.download_state(PHONON.id).status == "completed"
    root = models.installed_path(PHONON.id)
    assert (root / "voices" / "Harper.safetensors").is_file()
    assert asked == {Path(entry.name).name: (entry.url, entry.sha256) for entry in PHONON.files}
    # A branch name in a link would let the file change under its digest.
    assert all("/resolve/main/" not in url for url, _sha in asked.values())
    assert {len(sha) for _url, sha in asked.values()} == {64}


@pytest.mark.parametrize(
    ("asked", "expected"),
    [
        ({"input": "Hello"}, ("Savannah", "en")),
        # The default voice speaks no Hindi, so one that does takes over.
        ({"input": HINDI}, ("Ananya", "hi")),
        ({"input": "Bonjour", "language": "fr"}, ("Gaspard", "fr")),
        ({"input": "Hello", "voice": "arjun"}, ("Arjun", "en")),
        ({"input": "Namaste, kaise ho?", "voice": "Arjun", "language": "hi"}, ("Arjun", "hi")),
        ({"input": "Bonjour", "voice": "Gaspard"}, ("Gaspard", "fr")),
        ({"input": "2026", "voice": "Meilin"}, ("Meilin", "zh")),
    ],
)
async def test_a_voice_speaks_only_its_own_languages(
    speech_client: httpx.AsyncClient,
    manager: SpeechManager,
    voice_engine: FakeSpeechEngine,
    asked: dict[str, str],
    expected: tuple[str, str],
) -> None:
    install(manager, ZONOS)
    response = await speech_client.post(SPEECH_PATH, json={**asked, "model": ZONOS.id})
    assert response.status_code == httpx.codes.OK
    assert [call[1:] for call in voice_engine.calls] == [expected]


@pytest.mark.parametrize(
    "asked",
    [{"input": HINDI, "voice": "Jett"}, {"input": "Hello", "voice": "Jett", "language": "hi"}],
)
async def test_a_voice_is_not_given_a_language_it_lacks(
    speech_client: httpx.AsyncClient, manager: SpeechManager, asked: dict[str, str]
) -> None:
    install(manager, ZONOS)
    response = await speech_client.post(SPEECH_PATH, json=asked)
    assert response.json()["error"]["code"] == "language_unsupported"


@pytest.mark.parametrize(
    ("text", "languages", "expected"),
    [
        ("Hello", ("hi", "en"), "en"),
        ("OpenAI की बैठक तीन बजे है", ("en", "hi"), "hi"),
        ("会議は三時に始まります", ("zh", "ja"), "ja"),
        ("会议三点开始", ("ko", "zh"), "zh"),
        ("회의", ("en",), None),
        ("สวัสดี", ("en", "hi"), None),
        ("14:35", ("te",), "te"),
    ],
)
def test_the_alphabet_tells_which_languages_are_possible(
    text: str, languages: tuple[str, ...], expected: str | None
) -> None:
    assert language_for(text, languages) == expected


async def test_only_one_model_is_kept_in_memory(
    manager: SpeechManager, voice_engine: FakeSpeechEngine
) -> None:
    install(manager, PHONON)
    await spoken(manager, request())
    await spoken(manager, SpeechRequest(PHONON, "Hello", PHONON.voices[0], None, "wav", 1))
    assert voice_engine.closed == 1


@pytest.mark.parametrize("here", [True, False])
async def test_a_mac_only_model_is_hidden_elsewhere(
    speech_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, here: bool
) -> None:
    monkeypatch.setattr("app.system.engine_runs_here", lambda _engine: here)
    entries = (await speech_client.get(MODELS_PATH)).json()
    assert (ZONOS.id in {entry["id"] for entry in entries}) is here
    assert ("Apple silicon" in str(runtime_problem(ZONOS))) is not here


class FakeZonos:
    sample_rate = 44_100

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []

    def generate(self, text: str, **options: Any) -> list[str]:
        self.asked.append({"text": text, **options})
        return ["one", "two"]


def test_zonos_is_given_numbers_as_words(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    normalizer = SimpleNamespace(normalize=lambda text, language: f"{language}: {text}")
    fake = SimpleNamespace(Normalizer=lambda: normalizer)
    monkeypatch.setitem(sys.modules, "zyphra_textnorm", fake)
    monkeypatch.setattr("app.speech.zonos._pcm", lambda _part: b"\x01\x00")
    engine = ZonosSpeechEngine(tmp_path, ZONOS)
    engine._runtime = FakeZonos()
    ananya = ZONOS.voice("Ananya")
    assert ananya is not None
    assert engine.speak("7", ananya, None, threading.Event()).samples == b"\x01\x00" * 2
    engine.speak("7", ananya, "en", threading.Event())
    asked = engine._runtime.asked
    assert [entry["text"] for entry in asked] == ["hi: 7", "en: 7"]
    assert (asked[0]["voice"], asked[0]["lang_code"]) == ("ananya", "hi")
    # A run that never stops itself has to end.
    assert asked[0]["max_tokens"] < 200
