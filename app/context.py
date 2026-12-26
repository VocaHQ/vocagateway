from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request, security
from starlette import status

from app import (
    config,
    engines,
    errors,
    model_manager,
    readiness,
    runtime_config,
    service,
    storage,
)
from app.cleanup.manager import CleanupManager
from app.logs import LogBook
from app.speech.manager import SpeechManager
from app.tokens import FULL_ACCESS, MANAGE, SPEAK, TRANSCRIBE, TokenStore

VERSION = "0.2.0"
TOKEN_FILE_HINT = "~/.config/vocagateway/token"
BOOTSTRAP_TOKEN_ID = "bootstrap"

# Declaring the scheme (rather than reading the header by hand) is what puts an
# Authorize button in the /docs Swagger page and makes it attach
# `Authorization: Bearer <token>` to every Try-it-out request. auto_error=False
# keeps rejection in `require_token`, so a missing or malformed header still
# produces this API's 401 error envelope instead of Starlette's 403 default.
bearer_scheme = security.HTTPBearer(
    scheme_name="Bearer token",
    description=(
        "The gateway bearer token, or any device token. Paste the value alone — "
        f"Swagger adds the `Bearer ` prefix. Find it in `{TOKEN_FILE_HINT}`, or "
        "with `just token`."
    ),
    auto_error=False,
)


@dataclass
class GatewayContext:
    """The state every route needs, built once in `create_app()`.

    Stored on `app.state.ctx` and reached through the `get_context` dependency
    instead of route-module closures, so router modules can be plain,
    independently importable `APIRouter()` instances.
    """

    settings: config.Settings
    repository: storage.SessionRepository
    manager: model_manager.ModelManager
    token_store: TokenStore
    engine_provider: engines.EngineProvider
    engine_manager: engines.EngineManager | None
    service: service.TranscriptionService
    readiness: readiness.ReadinessMonitor
    pairing_config: runtime_config.RuntimeConfig
    config_path: Path
    speech: SpeechManager
    # Owned separately from the speech engine, and shut down separately: a
    # cleanup runtime's lifecycle never touches an ASR selection. Optional only
    # so a context can be assembled without one in a narrow test.
    cleanup: CleanupManager | None = None
    logs: LogBook = field(default_factory=LogBook)

    def permissions(self, supplied: str) -> frozenset[str] | None:
        """What *supplied* may do, or None when it is not a token of this gateway."""
        # Compared as bytes because `hmac.compare_digest` raises TypeError on
        # `str` arguments holding non-ASCII characters.
        if hmac.compare_digest(supplied.encode("utf-8"), self.settings.token.encode("utf-8")):
            return FULL_ACCESS
        token = self.token_store.find(supplied)
        return None if token is None else token.permissions

    def authorize(self, supplied: str, permission: str | None) -> None:
        """Refuse a token that is unknown, or that lacks *permission*."""
        granted = self.permissions(supplied)
        if granted is None:
            raise errors.APIProblem(
                status.HTTP_401_UNAUTHORIZED,
                "unauthorized",
                "A valid bearer token is required.",
            )
        if permission is not None and permission not in granted:
            raise errors.APIProblem(
                status.HTTP_403_FORBIDDEN,
                "api_key_not_allowed",
                "An API key cannot manage the gateway. Use the gateway token for this."
                if permission == MANAGE
                else f"This API key does not have the {permission} permission.",
            )


def bearer_credentials(authorization: str | None) -> str:
    """The token in an Authorization header, or an empty string."""
    scheme, credentials = security.utils.get_authorization_scheme_param(authorization)
    return credentials if scheme.lower() == "bearer" else ""


def get_context(request: Request) -> GatewayContext:
    ctx: GatewayContext = request.app.state.ctx
    return ctx


GatewayContextDependency = Annotated[GatewayContext, Depends(get_context)]
TokenCredentialsDependency = Annotated[
    security.HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
]


def require_any_token(
    ctx: GatewayContextDependency, credentials: TokenCredentialsDependency
) -> None:
    """Accept every API key. Only for routes that say what the gateway can do."""
    ctx.authorize(_presented(credentials), None)


def require_transcribe(
    ctx: GatewayContextDependency, credentials: TokenCredentialsDependency
) -> None:
    ctx.authorize(_presented(credentials), TRANSCRIBE)


def require_speak(ctx: GatewayContextDependency, credentials: TokenCredentialsDependency) -> None:
    ctx.authorize(_presented(credentials), SPEAK)


def require_token(ctx: GatewayContextDependency, credentials: TokenCredentialsDependency) -> None:
    """The default for every route: full access, which no API key has."""
    ctx.authorize(_presented(credentials), MANAGE)


def _presented(credentials: security.HTTPAuthorizationCredentials | None) -> str:
    # None when the header is absent, empty, or carries a non-bearer scheme; all
    # three are the same 401 as a wrong token.
    return "" if credentials is None else credentials.credentials
