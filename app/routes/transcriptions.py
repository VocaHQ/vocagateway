from __future__ import annotations

import re
from collections.abc import Callable, Coroutine, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, BinaryIO
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile
from fastapi.responses import PlainTextResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel
from starlette import status

from app import audio, context, errors, schemas, service, subtitles
from app.cleanup.base import MODE_CONSERVATIVE, MODE_OFF, RESOLVED_MODES, CleanupOptions
from app.models.base import Segment

_LANGUAGE_PATTERN = re.compile(r"^(?:[A-Za-z-]+|hinglish_roman)$")
_TRUTHY = frozenset(("true", "1", "yes"))
_MAX_LANGUAGE_LENGTH = 20
_READ_CHUNK_BYTES = 65_536
_MILLISECONDS_PER_SECOND = 1000
_MINIMUM_AUDIO_UPLOAD_BYTES = 128
# Multipart wrapping (boundaries, disposition headers) sits on top of the audio
# bytes. Slack lets a file at the cap through the header check; the copy loop
# still enforces maximum_upload_bytes on the file itself.
_MULTIPART_WRAP_SLACK = 65536
_JSON_FORMAT = "json"
_VERBOSE_FORMAT = "verbose_json"
type _Renderer = tuple[Callable[[Iterable[Segment]], str], str]
_SUBTITLE_FORMATS: MappingProxyType[str, _Renderer] = MappingProxyType(
    {
        "srt": (subtitles.srt, "application/x-subrip"),
        "vtt": (subtitles.vtt, "text/vtt"),
    }
)
_TIMED_FORMATS = frozenset((_VERBOSE_FORMAT, *_SUBTITLE_FORMATS))
_RESPONSE_FORMATS = frozenset((_JSON_FORMAT, "text", *_TIMED_FORMATS))
_SEGMENT_GRANULARITY = "segment"
# Status travels in optional response headers rather than in the body: the
# OpenAI-compatible shape is `{"text": ...}`, and a client parsing it strictly
# would break on an unexpected required field.
CLEANUP_STATUS_HEADER = "X-Voca-Cleanup-Status"
CLEANUP_REASON_HEADER = "X-Voca-Cleanup-Reason"
CLEANUP_MODEL_HEADER = "X-Voca-Cleanup-Model"
CLEANUP_DURATION_HEADER = "X-Voca-Cleanup-Duration-Ms"


class _UploadLimit:
    @classmethod
    def reject_oversized_multipart(
        cls, request: Request, ctx: context.GatewayContextDependency
    ) -> None:
        length = cls._content_length(request)
        if length > ctx.settings.maximum_upload_bytes + _MULTIPART_WRAP_SLACK:
            raise errors.APIProblem(
                status.HTTP_413_CONTENT_TOO_LARGE,
                "audio_too_large",
                "The recording exceeds the upload limit.",
            )

    @classmethod
    def _content_length(cls, request: Request) -> int:
        raw = request.headers.get("content-length")
        if raw is None:
            raise errors.APIProblem(
                status.HTTP_411_LENGTH_REQUIRED,
                "length_required",
                "Content-Length is required.",
            )
        return cls._parse_length(raw)

    @classmethod
    def _parse_length(cls, raw: str) -> int:
        try:
            length = int(raw)
        except ValueError as error:
            raise errors.APIProblem(
                status.HTTP_400_BAD_REQUEST,
                "invalid_content_length",
                "Content-Length is invalid.",
            ) from error
        if length < 0:
            raise errors.APIProblem(
                status.HTTP_400_BAD_REQUEST,
                "invalid_content_length",
                "Content-Length is invalid.",
            )
        return length


class _GuardedUploadHandler:
    def __init__(self, original: Callable[[Request], Coroutine[object, object, Response]]) -> None:
        self.original = original

    async def __call__(self, request: Request) -> Response:
        ctx = context.get_context(request)
        if not ctx.token_is_valid(request.headers.get("authorization")):
            raise errors.APIProblem(
                status.HTTP_401_UNAUTHORIZED,
                "unauthorized",
                "A valid bearer token is required.",
            )
        _UploadLimit.reject_oversized_multipart(request, ctx)
        return await self.original(request)


class _EarlyUploadLimitRoute(APIRoute):
    """Run auth and the Content-Length cap before FastAPI spools multipart.

    `get_request_handler` calls `request.form()` before it solves router
    dependencies whenever the endpoint has File()/Form() parameters. A 413
    raised from a dependency would still parse the body. Wrapping the handler
    is what fails a missing, invalid, or oversized Content-Length closed
    without reading the body.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        return _GuardedUploadHandler(super().get_route_handler())


router = APIRouter(
    route_class=_EarlyUploadLimitRoute,
    dependencies=[
        Depends(context.require_any_token),
        Depends(_UploadLimit.reject_oversized_multipart),
    ],
)


class _AudioForm:
    @classmethod
    def suffix(cls, content_type: str | None, filename: str | None) -> str:
        normalized = cls._normalized_type(content_type, filename)
        suffix = audio.FILE_AUDIO_TYPES.get(normalized)
        if suffix is None:
            raise errors.APIProblem(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "unsupported_audio_type",
                "Unsupported audio type. Send wav, mp3, m4a, mp4, flac, ogg, opus or webm.",
            )
        return suffix

    @classmethod
    def language(cls, language: str | None) -> str:
        language_value = (language or "").strip()
        if not language_value or language_value.lower() == "auto":
            return "auto"
        if cls._invalid_language(language_value):
            raise errors.APIProblem(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "invalid_language",
                "Language must be auto, a language tag, or hinglish_roman.",
            )
        return language_value

    @classmethod
    def cleanup_mode(cls, raw: str | None) -> str:
        """Read the opt-in, defaulting to off and refusing anything unexpected.

        `inherit` is not offered here. This endpoint has no session to carry a
        gateway default into, so the choice is explicit or it is off.
        """
        mode = (raw or "").strip().lower()
        if not mode:
            return MODE_OFF
        if mode not in RESOLVED_MODES:
            raise errors.APIProblem(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "invalid_cleanup",
                "Cleanup must be off or conservative.",
            )
        return mode

    @classmethod
    def response_format(cls, raw: str | None, mode: str) -> str:
        chosen = (raw or "").strip().lower() or _JSON_FORMAT
        if chosen not in _RESPONSE_FORMATS:
            raise errors.APIProblem(
                status.HTTP_400_BAD_REQUEST,
                "unsupported_response_format",
                "The response format must be json, text, verbose_json, srt or vtt.",
            )
        if chosen in _TIMED_FORMATS and mode != MODE_OFF:
            # Cleanup rewrites the whole transcript, which no longer lines up
            # with when each part was said.
            raise errors.APIProblem(
                status.HTTP_400_BAD_REQUEST,
                "cleanup_not_supported",
                "Cleanup cannot be combined with timestamps. Use the json or text format.",
            )
        return chosen

    @classmethod
    def reject_word_timestamps(cls, granularities: list[str] | None) -> None:
        if set(granularities or ()) - {_SEGMENT_GRANULARITY}:
            raise errors.APIProblem(
                status.HTTP_400_BAD_REQUEST,
                "unsupported_timestamp_granularity",
                "Only segment timestamps are supported.",
            )

    @classmethod
    def reject_streaming(cls, stream: str | None) -> None:
        if (stream or "").strip().lower() in _TRUTHY:
            raise errors.APIProblem(
                status.HTTP_400_BAD_REQUEST,
                "streaming_not_supported",
                "Streaming transcription is not supported on this endpoint.",
            )

    @classmethod
    def _normalized_type(cls, content_type: str | None, filename: str | None) -> str:
        header = (content_type or "").split(";", maxsplit=1)[0]
        normalized = header.strip().lower()
        # curl and many HTTP libraries do not know audio types and send the
        # generic one, so only the file name says what this is.
        if normalized not in {"", "application/octet-stream"}:
            return normalized
        filename_suffix = Path(filename or "").suffix.lower()
        for mime, allowed_suffix in audio.FILE_AUDIO_TYPES.items():
            if allowed_suffix == filename_suffix:
                return mime
        return normalized

    @classmethod
    def _invalid_language(cls, language_value: str) -> bool:
        too_long = len(language_value) > _MAX_LANGUAGE_LENGTH
        return too_long or _LANGUAGE_PATTERN.fullmatch(language_value) is None


@dataclass
class _TranscriptionFields:
    model: Annotated[str | None, Form()] = None
    language: Annotated[str | None, Form()] = None
    response_format: Annotated[str | None, Form()] = None
    stream: Annotated[str | None, Form()] = None
    cleanup: Annotated[str | None, Form()] = None
    granularities: Annotated[list[str] | None, Form(alias="timestamp_granularities[]")] = None


class _AdhocUpload:
    def __init__(self, ctx: context.GatewayContext, audio_file: UploadFile, suffix: str) -> None:
        self.ctx = ctx
        self.audio_file = audio_file
        upload_dir = ctx.settings.data_dir / "transcriptions"
        temporary, final = audio.atomic_upload_path(upload_dir, str(uuid4()), suffix)
        self.temporary = temporary
        self.final = final
        self.received = 0

    async def store(self) -> Path:
        try:
            await self._copy_chunks()
        except BaseException:
            self.temporary.unlink(missing_ok=True)
            raise
        audio.complete_atomic_upload(self.temporary, self.final)
        return self.final

    async def _copy_chunks(self) -> None:
        maximum_upload_bytes = self.ctx.settings.maximum_upload_bytes
        with self.temporary.open("wb") as output:
            await self._write_stream(output, maximum_upload_bytes)
        if self.received < _MINIMUM_AUDIO_UPLOAD_BYTES:
            raise errors.APIProblem(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "audio_empty",
                "The recording is empty.",
            )

    async def _write_stream(self, output: BinaryIO, maximum_upload_bytes: int) -> None:
        while True:
            chunk = await self.audio_file.read(_READ_CHUNK_BYTES)
            if not chunk:
                return
            self.received += len(chunk)
            if self.received > maximum_upload_bytes:
                raise errors.APIProblem(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    "audio_too_large",
                    "The recording exceeds the upload limit.",
                )
            output.write(chunk)


@dataclass(frozen=True, slots=True)
class _TranscriptRequest:
    stored: Path
    language: str
    mode: str
    response_format: str
    disconnected: service.Disconnected


class _TranscriptionEndpoint:
    @classmethod
    async def create(
        cls,
        audio_file: Annotated[UploadFile, File(alias="file")],
        request: Request,
        ctx: context.GatewayContextDependency,
        fields: Annotated[_TranscriptionFields, Depends()],
    ) -> Response:
        try:
            return await cls._transcribe(audio_file, request, ctx, fields)
        finally:
            await audio_file.close()

    @classmethod
    async def _transcribe(
        cls,
        audio_file: UploadFile,
        request: Request,
        ctx: context.GatewayContext,
        fields: _TranscriptionFields,
    ) -> Response:
        if not audio_file.filename:
            raise errors.APIProblem(
                status.HTTP_400_BAD_REQUEST, "missing_file", "An audio file is required."
            )
        _AudioForm.reject_streaming(fields.stream)
        _AudioForm.reject_word_timestamps(fields.granularities)
        mode = _AudioForm.cleanup_mode(fields.cleanup)
        response_format = _AudioForm.response_format(fields.response_format, mode)
        suffix = _AudioForm.suffix(audio_file.content_type, audio_file.filename)
        chosen_language = _AudioForm.language(fields.language)
        stored = await _AdhocUpload(ctx, audio_file, suffix).store()
        transcript = _TranscriptRequest(
            stored, chosen_language, mode, response_format, request.is_disconnected
        )
        return await cls._read_transcript(ctx, transcript)

    @classmethod
    async def _read_transcript(
        cls,
        ctx: context.GatewayContext,
        transcript: _TranscriptRequest,
    ) -> Response:
        style, options = _cleanup_request(ctx, transcript.mode)
        try:
            transcription = await ctx.service.transcribe_adhoc(
                transcript.stored,
                transcript.language,
                style=style,
                cleanup=options,
                timestamps=transcript.response_format in _TIMED_FORMATS,
                disconnected=transcript.disconnected,
            )
        finally:
            transcript.stored.unlink(missing_ok=True)
        response = _answer(transcription, transcript)
        if transcript.mode != MODE_OFF:
            _report_cleanup(response, transcription)
        return response


def _answer(transcription: service.AdhocTranscription, transcript: _TranscriptRequest) -> Response:
    subtitle = _SUBTITLE_FORMATS.get(transcript.response_format)
    if subtitle is not None:
        if not transcription.segments:
            raise errors.APIProblem(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "timestamps_unavailable",
                "The selected model does not report timestamps. Choose another model.",
            )
        render, media_type = subtitle
        return Response(render(transcription.segments), media_type=media_type)
    if transcript.response_format == "text":
        return PlainTextResponse(transcription.transcript)
    if transcript.response_format == _VERBOSE_FORMAT:
        return _json(
            schemas.VerboseTranscriptionResponse(
                language=transcript.language,
                duration=transcription.timing.audio_duration_ms / _MILLISECONDS_PER_SECOND,
                text=transcription.transcript,
                segments=[
                    schemas.TranscriptionSegment(
                        id=number,
                        start=round(part.start, 3),
                        end=round(part.end, 3),
                        text=part.text,
                    )
                    for number, part in enumerate(transcription.segments)
                ],
            )
        )
    return _json(schemas.OpenAITranscriptionResponse(text=transcription.transcript))


def _json(body: BaseModel) -> Response:
    return Response(body.model_dump_json(), media_type="application/json")


def _cleanup_request(ctx: context.GatewayContext, mode: str) -> tuple[str, CleanupOptions | None]:
    """The writing style and pinned options one request runs under.

    Off keeps today's behaviour exactly: raw style, no options, the model's own
    text. An opt-in gets conservative plain-text formatting instead — routing it
    through the raw bypass would accept the field and then do nothing with it.
    """
    if mode != MODE_CONSERVATIVE or ctx.cleanup is None:
        return service.RAW_STYLE, None
    return service.ADHOC_CLEANUP_STYLE, ctx.cleanup.options(MODE_CONSERVATIVE)


def _report_cleanup(response: Response, transcription: service.AdhocTranscription) -> None:
    outcome = transcription.cleanup
    if outcome is None:
        return
    response.headers[CLEANUP_STATUS_HEADER] = str(outcome.status)
    response.headers[CLEANUP_DURATION_HEADER] = str(outcome.duration_ms)
    if outcome.reason_name:
        response.headers[CLEANUP_REASON_HEADER] = outcome.reason_name
    if outcome.model_id:
        response.headers[CLEANUP_MODEL_HEADER] = outcome.model_id


reject_oversized_multipart = _UploadLimit.reject_oversized_multipart
router.add_api_route(
    "/v1/audio/transcriptions",
    _TranscriptionEndpoint.create,
    methods=["POST"],
    response_model=schemas.OpenAITranscriptionResponse | schemas.VerboseTranscriptionResponse,
)
