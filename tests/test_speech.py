from __future__ import annotations

import asyncio
import subprocess
import threading
import wave
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from conftest import FakeEngine, FakeNormalizer
from fastapi import FastAPI

from app.config import Settings
from app.errors import APIProblem, SpeechProcessError
from app.main import create_app
from app.speech import manager as speech_manager
from app.speech.catalog import MARKER_FILE, SUPERTONIC, SpeechModel, Voice
from app.speech.encoding import FORMATS, encode
from app.speech.engine import Speech
from app.speech.manager import IDLE_SECONDS, SpeechManager, SpeechRequest

SPEECH_PATH = "/v1/audio/speech"
VOICES_PATH = "/v1/audio/voices"
MODELS_PATH = "/v1/admin/speech/models"
RATE = 44_100
DECODED_RATE = 8000
ONE_SECOND = Speech(b"\x00\x10" * RATE, RATE)
WAIT_SECONDS = 5


class FakeSpeechEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str | None]] = []
        self.error: Exception | None = None
        self.hold = False
        self.started = threading.Event()
        self.running = 0
        self.most_at_once = 0

    def load(self) -> None:
        """Nothing to load."""

    def speak(
        self, text: str, voice: Voice, language: str | None, cancelled: threading.Event
    ) -> Speech:
        self.calls.append((text, voice.id, language))
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        self.started.set()
        if self.hold:
            cancelled.wait(WAIT_SECONDS)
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
    for module in ("app.speech.manager", "app.routes.admin_speech", "app.routes.capabilities"):
        monkeypatch.setattr(f"{module}.runtime_available", lambda: True)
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
    return SpeechRequest(text, SUPERTONIC.voices[0], None, "wav", 1)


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
    assert listed["voices"][0] == {"id": "F1", "name": "Female 1"}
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
    await asyncio.gather(*[manager.speak(request(), still_here) for _ in range(3)])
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
    assert await manager.speak(request(), still_here)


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


async def test_the_model_is_unloaded_when_idle(manager: SpeechManager) -> None:
    await manager.speak(request(), still_here)
    assert manager.loaded
    assert not manager.offload_if_idle()
    later = speech_manager.time.monotonic() + IDLE_SECONDS + 1
    manager._in_line = 1
    assert not manager.offload_if_idle(now=later)
    manager._in_line = 0
    assert manager.offload_if_idle(now=later)
    assert not manager.loaded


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


def decode(encoded: bytes, *input_options: str) -> bytes:
    command = ["ffmpeg", "-v", "error", *input_options, "-i", "pipe:0"]
    command += ["-f", "s16le", "-ar", str(DECODED_RATE), "pipe:1"]
    return subprocess.run(command, input=encoded, capture_output=True, check=True).stdout


@pytest.mark.parametrize("response_format", FORMATS)
async def test_every_format_holds_the_whole_recording(response_format: str) -> None:
    encoded = await encode(ONE_SECOND, response_format, 1)
    raw = ("-f", "s16le", "-ar", "24000", "-ac", "1") if response_format == "pcm" else ()
    decoded = await asyncio.to_thread(decode, encoded, *raw)
    assert len(decoded) / 2 / DECODED_RATE == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("speed", [0.25, 0.5, 1, 2, 4])
async def test_speed_changes_the_length(speed: float) -> None:
    encoded = await encode(ONE_SECOND, "wav", speed)
    # The standard library trusts the length in the header, as players do.
    with wave.open(BytesIO(encoded)) as audio:
        assert audio.getnframes() / audio.getframerate() == pytest.approx(1 / speed, rel=0.1)


async def test_an_encoder_that_fails_is_reported() -> None:
    with pytest.raises(SpeechProcessError):
        await encode(ONE_SECOND, "wav", 1, ffmpeg_binary="false")
