from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request
from starlette.status import HTTP_409_CONFLICT, HTTP_422_UNPROCESSABLE_CONTENT

from app import admin_queries, audio, errors, serializers, service
from app.cleanup.base import MODE_CONSERVATIVE, MODE_OFF, CleanupOptions, CleanupStatus
from app.context import GatewayContextDependency, require_token
from app.schemas import (
    ConfigResponse,
    ConfigUpdateRequest,
    EngineStatus,
    SelectModelResponse,
    TestTranscriptionResponse,
)

router = APIRouter(dependencies=[Depends(require_token)])
TestLanguageQuery = Annotated[str, Query(pattern=r"^[A-Za-z-]+$|^auto$")]
# The mic test always states its choice rather than inheriting the gateway
# default, so a raw benchmark stays raw whatever the operator has enabled.
TestCleanupQuery = Annotated[str, Query(pattern=r"^(?:off|conservative)$")]
ContentTypeHeader = Annotated[str | None, Header()]
ContentLengthHeader = Annotated[int | None, Header()]


@router.get("/v1/admin/config", response_model=ConfigResponse)
async def get_config(ctx: GatewayContextDependency) -> ConfigResponse:
    return admin_queries.config_response(ctx)


@router.put("/v1/admin/config", response_model=SelectModelResponse)
async def update_config(
    body: ConfigUpdateRequest, ctx: GatewayContextDependency
) -> SelectModelResponse:
    engine_manager = ctx.engine_manager
    if engine_manager is None:
        raise errors.APIProblem(
            HTTP_409_CONFLICT, "engine_locked", "The engine was fixed at startup and cannot switch."
        )
    try:
        engine_manager.configure(
            body.engine,
            body.compute_device,
            body.compute_type,
            body.cpu_threads,
            body.idle_offload_enabled,
            body.idle_offload_minutes,
        )
    except ValueError as error:
        raise errors.APIProblem(
            HTTP_422_UNPROCESSABLE_CONTENT, "invalid_engine", str(error)
        ) from error
    await ctx.readiness.warmup()
    state = await ctx.readiness.probe()
    return SelectModelResponse(
        engine=EngineStatus(id=body.engine, name=state.name, ready=state.ready)
    )


@router.post("/v1/admin/test-transcription", response_model=TestTranscriptionResponse)
async def test_transcription(
    request: Request,
    ctx: GatewayContextDependency,
    language: TestLanguageQuery = "auto",
    cleanup_mode: TestCleanupQuery = MODE_OFF,
    content_type: ContentTypeHeader = None,
    content_length: ContentLengthHeader = None,
) -> TestTranscriptionResponse:
    max_bytes = ctx.settings.maximum_upload_bytes
    suffix = audio.validate_audio_upload_headers(content_type, content_length, max_bytes)
    final = await audio.save_streamed_upload(
        request.stream(),
        ctx.settings.data_dir / "test-uploads",
        f"test-{int(time.time() * 1000)}",
        suffix,
        max_bytes,
    )
    style, options = _test_processing(ctx, cleanup_mode)
    try:
        outcome = await ctx.service.transcribe_adhoc(final, language, style=style, cleanup=options)
    except BaseException:
        # Includes a failed transcription: the uploaded clip is removed either
        # way, so a failure never leaves a recording behind on disk.
        final.unlink(missing_ok=True)
        raise
    final.unlink(missing_ok=True)
    return _test_response(outcome)


def _test_processing(
    ctx: GatewayContextDependency, cleanup_mode: str
) -> tuple[str, CleanupOptions | None]:
    manager = ctx.cleanup
    if cleanup_mode == MODE_CONSERVATIVE and manager is not None:
        return service.ADHOC_CLEANUP_STYLE, manager.options(MODE_CONSERVATIVE)
    return service.RAW_STYLE, None


def _test_response(outcome: service.AdhocTranscription) -> TestTranscriptionResponse:
    timing = outcome.timing
    cleanup_outcome = outcome.cleanup
    # `disabled` is reported as nothing at all, so a raw benchmark's response is
    # the same shape it has always been.
    ran = cleanup_outcome is not None and cleanup_outcome.status is not CleanupStatus.DISABLED
    reported = serializers.cleanup_result(cleanup_outcome) if ran and cleanup_outcome else None
    return TestTranscriptionResponse(
        transcript=outcome.transcript,
        engine=outcome.engine,
        duration_ms=timing.total_ms,
        normalization_ms=timing.normalization_ms,
        model_load_ms=timing.model_load_ms,
        inference_ms=timing.inference_ms,
        audio_duration_ms=timing.audio_duration_ms,
        real_time_factor=timing.real_time_factor,
        peak_memory_mb=timing.peak_memory_mb,
        original_transcript=outcome.original_transcript,
        cleanup=reported,
        cleanup_ms=reported.duration_ms if reported else 0,
    )
