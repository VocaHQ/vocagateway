from __future__ import annotations

from starlette.status import HTTP_400_BAD_REQUEST, HTTP_503_SERVICE_UNAVAILABLE

from app.context import BOOTSTRAP_TOKEN_ID, GatewayContext
from app.errors import APIProblem
from app.pairing import (
    discover_gateway_base_urls,
    is_ambient_lan_address,
    normalize_gateway_input,
)


def resolve_pairing_token(ctx: GatewayContext, token_id: str | None) -> str:
    """The secret to put in a pairing QR: the named device's, or the bootstrap token.

    The bootstrap token also stands in for a revoked device, and for one paired
    before the gateway last restarted: only digests are stored, so that secret
    is gone until the device token is rotated.
    """
    if token_id and token_id != BOOTSTRAP_TOKEN_ID:
        return ctx.token_store.cached_plaintext(token_id) or ctx.settings.token
    return ctx.settings.token


def forget_stale_lan_addresses(ctx: GatewayContext, discovered: list[str]) -> None:
    """Forget the remembered *selection* when it is an auto-discovered LAN or
    tailnet IP that fresh discovery no longer reports.

    Such an address reflects whichever network the gateway was on when it was
    picked, so keeping it after a Wi-Fi switch leaves a dead entry selected.

    `pairing_urls` is never pruned. Only an address that discovery did *not*
    offer is ever saved there (see `remember_pairing_url`), which makes every
    entry one the user typed by hand — usually a Tailscale IP or a forwarded router
    address precisely because discovery cannot see it. Dropping those for
    looking private is what made a custom address vanish on the next refresh;
    they are removed only through the explicit Remove button.
    """
    if ctx.engine_manager is None:
        return
    pairing_config = ctx.pairing_config
    if (
        pairing_config.pairing_url
        and pairing_config.pairing_url not in discovered
        and pairing_config.pairing_url not in pairing_config.pairing_urls
        and is_ambient_lan_address(pairing_config.pairing_url)
    ):
        pairing_config.pairing_url = None
        pairing_config.save(ctx.config_path)


def remember_pairing_url(ctx: GatewayContext, url: str, *, include_port: bool) -> str:
    """Select an address for pairing, saving it when discovery cannot see it."""
    discovered = discover_gateway_base_urls(ctx.settings.port)
    forget_stale_lan_addresses(ctx, discovered)
    selected = resolve_pairing_url(ctx, url, include_port=include_port)
    if ctx.engine_manager is None:
        return selected
    cfg = ctx.pairing_config
    changed = False
    if selected not in discovered and selected not in cfg.pairing_urls:
        cfg.pairing_urls.append(selected)
        changed = True
    if cfg.pairing_url != selected:
        cfg.pairing_url = selected
        changed = True
    # Both branches matter: a re-selected address that was pruned from the
    # saved list would otherwise be appended in memory and never written.
    if changed:
        cfg.save(ctx.config_path)
    return selected


def forget_pairing_url(ctx: GatewayContext, url: str) -> str:
    normalized = resolve_pairing_url(ctx, url, include_port=False)
    cfg = ctx.pairing_config
    if ctx.engine_manager is not None and normalized in cfg.pairing_urls:
        cfg.pairing_urls.remove(normalized)
        if cfg.pairing_url == normalized:
            cfg.pairing_url = None
        cfg.save(ctx.config_path)
    return normalized


def resolve_pairing_url(
    ctx: GatewayContext,
    url: str | None,
    *,
    include_port: bool = True,
) -> str:
    if url:
        try:
            return normalize_gateway_input(url, ctx.settings.port, include_port=include_port)
        except ValueError as error:
            raise APIProblem(HTTP_400_BAD_REQUEST, "invalid_pairing_url", str(error)) from error
    candidates = discover_gateway_base_urls(ctx.settings.port)
    forget_stale_lan_addresses(ctx, candidates)
    if ctx.pairing_config.pairing_url:
        return ctx.pairing_config.pairing_url
    if not candidates:
        raise APIProblem(
            HTTP_503_SERVICE_UNAVAILABLE,
            "pairing_unavailable",
            "No phone-reachable gateway address was detected. "
            "Set VOCAGATEWAY_PUBLIC_URL and retry.",
        )
    return candidates[0]
