from __future__ import annotations

from typing import cast

from fastapi import APIRouter, Depends, Response
from starlette.status import HTTP_404_NOT_FOUND, HTTP_409_CONFLICT

from app.admin_queries import token_entries
from app.context import BOOTSTRAP_TOKEN_ID, GatewayContextDependency, require_token
from app.errors import APIProblem
from app.schemas import (
    DeviceTokenCreateRequest,
    DeviceTokenCreateResponse,
    DeviceTokenEntry,
    DeviceTokenRevokeResponse,
    TokenKind,
)
from app.tokens import DeviceToken

router = APIRouter(dependencies=[Depends(require_token)])


@router.get("/v1/admin/tokens", response_model=list[DeviceTokenEntry])
async def list_admin_tokens(
    ctx: GatewayContextDependency,
) -> list[DeviceTokenEntry]:
    return token_entries(ctx)


@router.post("/v1/admin/tokens", response_model=DeviceTokenCreateResponse)
async def create_admin_token(
    body: DeviceTokenCreateRequest, ctx: GatewayContextDependency
) -> DeviceTokenCreateResponse:
    record, plaintext = ctx.token_store.create(body.label, body.kind, body.permissions)
    return _created(record, plaintext)


@router.delete("/v1/admin/tokens/{token_id}", response_model=DeviceTokenRevokeResponse)
async def revoke_admin_token(
    token_id: str, response: Response, ctx: GatewayContextDependency
) -> DeviceTokenRevokeResponse:
    if token_id == BOOTSTRAP_TOKEN_ID:
        raise APIProblem(
            HTTP_409_CONFLICT,
            "bootstrap_token_not_revocable",
            "Rotate VOCAGATEWAY_TOKEN or its token file instead of revoking it here.",
        )
    revoked = ctx.token_store.revoke(token_id)
    if not revoked:
        response.status_code = HTTP_404_NOT_FOUND
    return DeviceTokenRevokeResponse(revoked=revoked)


@router.post("/v1/admin/tokens/{token_id}/rotate", response_model=DeviceTokenCreateResponse)
async def rotate_admin_token(
    token_id: str, ctx: GatewayContextDependency
) -> DeviceTokenCreateResponse:
    if token_id == BOOTSTRAP_TOKEN_ID:
        raise APIProblem(
            HTTP_409_CONFLICT,
            "bootstrap_token_not_rotatable",
            "Rotate VOCAGATEWAY_TOKEN or its token file instead of rotating it here.",
        )
    rotated = ctx.token_store.rotate(token_id)
    if rotated is None:
        raise APIProblem(
            HTTP_404_NOT_FOUND, "token_not_found", "This device token no longer exists."
        )
    record, plaintext = rotated
    return _created(record, plaintext)


def _created(record: DeviceToken, plaintext: str) -> DeviceTokenCreateResponse:
    return DeviceTokenCreateResponse(
        id=record.id,
        label=record.label,
        token=plaintext,
        created_at=record.created_at,
        kind=cast(TokenKind, record.kind),
    )
