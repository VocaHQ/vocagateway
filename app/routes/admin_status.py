from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from app.admin_queries import config_response, status_payload
from app.context import GatewayContextDependency, require_token
from app.diagnostics import build_diagnostics_bundle
from app.schemas import AdminStatusResponse, DiagnosticsBundle

router = APIRouter(dependencies=[Depends(require_token)])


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
