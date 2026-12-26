from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Response

from app.context import GatewayContextDependency, require_token
from app.pairing import (
    decode_pairing_payload,
    discover_gateway_base_urls,
    encode_pairing_payload,
    qr_svg_for_payload,
)
from app.pairing_view import (
    forget_pairing_url,
    remember_pairing_url,
    resolve_pairing_token,
    resolve_pairing_url,
)
from app.schemas import PairingAddressRequest, PairingAddressResponse

router = APIRouter(dependencies=[Depends(require_token)])
OptionalUrlQuery = Annotated[str | None, Query()]
OptionalTokenIdQuery = Annotated[str | None, Query()]
PairingUrlQuery = Annotated[str, Query()]
IncludePortQuery = Annotated[bool, Query()]


@router.get("/v1/admin/pairing")
async def get_pairing(
    ctx: GatewayContextDependency,
    url: OptionalUrlQuery = None,
    token_id: OptionalTokenIdQuery = None,
    include_port: IncludePortQuery = True,
) -> dict[str, Any]:
    selected = resolve_pairing_url(ctx, url, include_port=include_port)
    token = resolve_pairing_token(ctx, token_id)
    payload = encode_pairing_payload(selected, token)
    # Round-trip so clients and tests share one format.
    decoded = decode_pairing_payload(payload)
    return {
        "version": decoded.version,
        "url": decoded.url,
        "payload": payload,
        "candidates": discover_gateway_base_urls(ctx.settings.port),
        "saved": ctx.pairing_config.pairing_urls,
    }


@router.post("/v1/admin/pairing/addresses", response_model=PairingAddressResponse)
async def save_pairing_address(
    body: PairingAddressRequest, ctx: GatewayContextDependency
) -> PairingAddressResponse:
    selected = remember_pairing_url(ctx, body.url, include_port=body.include_port)
    return PairingAddressResponse(url=selected, saved=ctx.pairing_config.pairing_urls)


@router.delete("/v1/admin/pairing/addresses", response_model=PairingAddressResponse)
async def delete_pairing_address(
    url: PairingUrlQuery, ctx: GatewayContextDependency
) -> PairingAddressResponse:
    removed = forget_pairing_url(ctx, url)
    return PairingAddressResponse(url=removed, saved=ctx.pairing_config.pairing_urls)


@router.get("/v1/admin/pairing/qr.svg", response_class=Response)
async def get_pairing_qr(
    ctx: GatewayContextDependency,
    url: OptionalUrlQuery = None,
    token_id: OptionalTokenIdQuery = None,
    include_port: IncludePortQuery = True,
) -> Response:
    selected = resolve_pairing_url(ctx, url, include_port=include_port)
    token = resolve_pairing_token(ctx, token_id)
    payload = encode_pairing_payload(selected, token)
    svg = qr_svg_for_payload(payload)
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Cache-Control": "no-store"},
    )
