"""What this gateway can be asked for, so a client need not guess.

Deliberately descriptive rather than revealing: it names the modes and languages
a request may use and says nothing about where the runtime lives, which
executable serves it, or what the prompt says. A client talking to a gateway
that predates this endpoint gets a 404 and must then omit the new request
fields, because the session schema rejects unknown ones rather than ignoring
them.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.cleanup.base import RESOLVED_MODES
from app.context import VERSION, GatewayContextDependency, require_any_token
from app.schemas import CapabilitiesResponse, CleanupCapability, SpeechCapability
from app.speech.engine import runtime_available
from app.text_styles import SUPPORTED_WRITING_STYLES

router = APIRouter(dependencies=[Depends(require_any_token)])

# Ordered for a picker rather than as a set, so two gateways list them the same.
STYLE_ORDER = ("raw", "clean", "formal", "casual", "very_casual", "excited")
OFF_MODE = "off"
CONSERVATIVE_MODE = "conservative"


@router.get("/v1/capabilities", response_model=CapabilitiesResponse)
async def capabilities(ctx: GatewayContextDependency) -> CapabilitiesResponse:
    return CapabilitiesResponse(
        version=VERSION,
        styles=[style for style in STYLE_ORDER if style in SUPPORTED_WRITING_STYLES],
        streaming_supported=_streaming_supported(ctx),
        cleanup=_cleanup_capability(ctx),
        speech=_speech_capability(ctx),
    )


def _streaming_supported(ctx: GatewayContextDependency) -> bool:
    engine = ctx.engine_provider.current()
    return bool(getattr(engine, "supports_streaming", False))


def _speech_capability(ctx: GatewayContextDependency) -> SpeechCapability:
    model = ctx.speech.model()
    if model is None or not runtime_available():
        return SpeechCapability(supported=False)
    return SpeechCapability(supported=True, model_id=model.id, languages=list(model.languages))


def _cleanup_capability(ctx: GatewayContextDependency) -> CleanupCapability:
    manager = ctx.cleanup
    if manager is None:
        return CleanupCapability(supported=False, enabled=False, default_mode="off", modes=["off"])
    report = manager.status()
    # One definition of usable, taken from the manager rather than re-derived
    # here: it is the same answer a request's `inherit` gets, and it covers the
    # operator-run endpoint, where there is no local runtime or model to see.
    usable = report.usable
    return CleanupCapability(
        supported=usable,
        enabled=report.enabled and usable,
        # Always the resolved default, never `inherit`: `inherit` is something a
        # request says, not something a gateway is. A gateway that cannot
        # correct anything reports `off`, because that is what an `inherit`
        # request actually resolves to there — anything else would name a
        # default that is not even in `modes`.
        default_mode=CONSERVATIVE_MODE if usable and report.mode == CONSERVATIVE_MODE else OFF_MODE,
        modes=list(RESOLVED_MODES) if usable else [OFF_MODE],
        model_id=report.model_id,
        languages=list(report.languages),
        evaluated_languages=list(report.evaluated_languages),
        # Empty means a request left on `auto` gets no correction unless its
        # writing system names a language. A client that wants one either sends
        # an explicit language or asks the operator to set this.
        auto_language=report.auto_language,
        timeout_seconds=report.timeout_seconds,
    )
