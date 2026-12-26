"""Text to speech, in the shape of OpenAI's `/v1/audio/speech`."""

from __future__ import annotations

from contextlib import aclosing, suppress
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse
from starlette import status
from starlette.types import Receive, Scope, Send

from app import context, errors
from app.schemas import SpeechCreateRequest, SpeechVoice, SpeechVoicesResponse
from app.speech.catalog import SpeechModel, Voice
from app.speech.encoding import FORMATS
from app.speech.manager import SpeechManager, SpeechRequest, SpokenAudio

MAXIMUM_TEXT_LENGTH = 4096
# Clients written for OpenAI send one of these. They get the default voice.
OPENAI_VOICES = frozenset(
    str.split("alloy ash ballad coral echo fable marin cedar nova onyx sage shimmer verse")
)
ANY_LANGUAGE = "auto"


class _SpeechResponse(StreamingResponse):
    def __init__(self, audio: SpokenAudio, media_type: str) -> None:
        # nginx would otherwise collect the audio before passing it on.
        super().__init__(audio, media_type=media_type, headers={"X-Accel-Buffering": "no"})
        self._audio = audio

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with aclosing(self._audio):
            await super().__call__(scope, receive, send)

    async def stream_response(self, send: Send) -> None:
        # Too late for an error response. Leaving the body unfinished makes the
        # server drop the connection, so the client knows the audio is cut short.
        with suppress(errors.APIProblem):
            await super().stream_response(send)


router = APIRouter(dependencies=[Depends(context.require_speak)])


def require_speech(ctx: context.GatewayContextDependency) -> SpeechManager:
    return ctx.speech


SpeechDependency = Annotated[SpeechManager, Depends(require_speech)]


@router.post(
    "/v1/audio/speech",
    response_class=Response,
    responses={status.HTTP_200_OK: {"content": {"audio/mpeg": {}}}},
)
async def create_speech(
    body: SpeechCreateRequest, request: Request, manager: SpeechDependency
) -> Response:
    model = manager.require_model()
    chosen = SpeechRequest(
        text=_text(body.input),
        voice=_voice(manager, model, body.voice),
        language=_language(model, body.language),
        response_format=_format(body.response_format),
        speed=body.speed,
    )
    if (body.stream_format or "audio") != "audio":
        raise _refused("streaming_not_supported", "Audio is streamed as it is, not as events.")
    audio = await manager.speak(chosen, request.is_disconnected)
    return _SpeechResponse(audio, FORMATS[chosen.response_format].media_type)


@router.get("/v1/audio/voices", response_model=SpeechVoicesResponse)
async def list_voices(manager: SpeechDependency) -> SpeechVoicesResponse:
    model = manager.require_model()
    return SpeechVoicesResponse(
        model=model.id,
        voices=[SpeechVoice(id=voice.id, name=voice.label) for voice in model.voices],
        default_voice=manager.default_voice(model).id,
        languages=list(model.languages),
        formats=list(FORMATS),
    )


def _text(raw: str) -> str:
    text = raw.strip()
    if not any(character.isalnum() for character in text):
        raise _refused("text_empty", "There is nothing to say in this text.")
    if len(text) > MAXIMUM_TEXT_LENGTH:
        raise _refused("text_too_long", f"Send at most {MAXIMUM_TEXT_LENGTH} characters at a time.")
    return text


def _voice(manager: SpeechManager, model: SpeechModel, raw: str | None) -> Voice:
    if raw is None or raw.lower() in OPENAI_VOICES:
        return manager.default_voice(model)
    return known_voice(model, raw)


def known_voice(model: SpeechModel, raw: str) -> Voice:
    voice = model.voice(raw)
    if voice is None:
        known = ", ".join(entry.id for entry in model.voices)
        raise _refused("invalid_voice", f"Choose one of these voices: {known}.")
    return voice


def _language(model: SpeechModel, raw: str | None) -> str | None:
    language = (raw or ANY_LANGUAGE).strip().lower().split("-", maxsplit=1)[0]
    if language == ANY_LANGUAGE:
        return None
    if language not in model.languages:
        known = ", ".join(model.languages)
        raise _refused("language_unsupported", f"This voice model speaks {known}.")
    return language


def _format(raw: str) -> str:
    chosen = raw.strip().lower()
    if chosen not in FORMATS:
        known = ", ".join(FORMATS)
        raise _refused("unsupported_response_format", f"The response format must be {known}.")
    return chosen


def _refused(code: str, message: str) -> errors.APIProblem:
    return errors.APIProblem(status.HTTP_422_UNPROCESSABLE_CONTENT, code, message)
