from __future__ import annotations

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response

from app.admin_queries import config_response, status_payload
from app.context import GatewayContextDependency, require_token
from app.diagnostics import build_diagnostics_bundle
from app.logs import MAXIMUM_ENTRIES
from app.schemas import AdminStatusResponse, DiagnosticsBundle, LogEntryResponse

router = APIRouter(dependencies=[Depends(require_token)])
LimitQuery = Annotated[int, Query(ge=1, le=MAXIMUM_ENTRIES)]


@router.get("/v1/admin/status", response_model=AdminStatusResponse)
async def get_admin_status(ctx: GatewayContextDependency) -> AdminStatusResponse:
    return await status_payload(ctx)


@router.get("/v1/admin/diagnostics", response_model=DiagnosticsBundle)
async def get_admin_diagnostics(
    response: Response, ctx: GatewayContextDependency
) -> DiagnosticsBundle:
    bundle = build_diagnostics_bundle(await status_payload(ctx), config_response(ctx))
    created_at = bundle.generated_at.strftime("%Y%m%dT%H%M%SZ")
    filename = f"vocagateway-diagnostics-{created_at}.json"
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return bundle


@router.get("/v1/admin/logs", response_model=list[LogEntryResponse])
async def get_admin_logs(
    ctx: GatewayContextDependency, limit: LimitQuery = MAXIMUM_ENTRIES
) -> list[LogEntryResponse]:
    """What happened lately, oldest first. Kept in memory until a restart."""
    return [LogEntryResponse.model_validate(asdict(entry)) for entry in ctx.logs.latest(limit)]
