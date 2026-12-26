from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response, responses, staticfiles
from starlette.datastructures import URL, MutableHeaders
from starlette.status import HTTP_400_BAD_REQUEST, HTTP_503_SERVICE_UNAVAILABLE
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import (
    audio,
    config,
    context,
    engines,
    errors,
    logs,
    model_manager,
    readiness,
    runtime_config,
    schemas,
    service,
    storage,
    tokens,
)
from app.cleanup.manager import CleanupManager, build_manager
from app.models.base import AudioNormalizer, TranscriptionEngine
from app.routes import (
    admin_cleanup,
    admin_config,
    admin_models,
    admin_speech,
    admin_status,
    admin_tokens,
    capabilities,
    health,
    pairing,
    sessions,
    speech,
    streaming,
    transcriptions,
)
from app.speech import manager as speech_manager

WEBUI_DIR = Path(__file__).parent / "webui"
# The Next.js interface, once `just ui` or the image build has put it there.
WEBUI_DIST_DIR = WEBUI_DIR / "dist"
WEBUI_MISSING = (
    "The web interface has not been built in this checkout.\n\n"
    "Build it with Node.js 22.18 or newer, then reload this page:\n\n"
    "    npm --prefix ui ci\n"
    "    npm --prefix ui run build\n\n"
    "The API works without it.\n"
)
# Next.js puts a content hash in these names, so a changed file is a new URL.
HASHED_ASSETS_PREFIX = "/assets/dist/_next/static/"
SECURITY_CSP = (
    "default-src 'self'; script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data:; connect-src 'self'; media-src 'self' blob:; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
    "form-action 'self'"
)
# How often the cleanup idle-unload check runs. Cheap: it compares two floats
# unless a managed worker is actually resident and past its idle window.
CLEANUP_IDLE_POLL_SECONDS = 5.0
_log = logs.get_logger("gateway")
ROUTERS = (
    health.router,
    capabilities.router,
    sessions.router,
    transcriptions.router,
    speech.router,
    streaming.router,
    admin_status.router,
    admin_tokens.router,
    admin_models.router,
    admin_config.router,
    admin_cleanup.router,
    admin_speech.router,
    pairing.router,
)


class _AppBuilder:
    def __init__(
        self,
        settings: config.Settings | None,
        engine: TranscriptionEngine | None,
        normalizer: AudioNormalizer | None,
        model_mgr: model_manager.ModelManager | None,
        run_cfg: runtime_config.RuntimeConfig | None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.normalizer = normalizer
        self.model_manager = model_mgr
        self.runtime_config = run_cfg

    def build(self) -> FastAPI:
        ctx = self._build_context()
        openapi_url = "/openapi.json" if ctx.settings.debug else None
        app = FastAPI(
            title="VocaGateway",
            version=context.VERSION,
            docs_url=None,
            redoc_url=None,
            openapi_url=openapi_url,
            lifespan=_app_lifespan,
        )
        app.state.ctx = ctx
        app.add_middleware(logs.CrashLog)
        app.add_middleware(_BrowserSecurityHeaders)
        app.add_exception_handler(errors.APIProblem, _api_problem_handler)
        self._setup_routes(app, ctx)
        return app

    def _build_context(self) -> context.GatewayContext:
        cfg = self.settings or config.Settings.from_env()
        repo = storage.SessionRepository(cfg.data_dir / "sessions.sqlite3")
        repo.initialize()
        mgr = self.model_manager or model_manager.ModelManager(cfg.resolved_models_dir())
        setup = self._build_engine_setup(cfg, mgr)
        return self._assemble_context(cfg, repo, mgr, setup)

    def _build_cleanup(
        self, cfg: config.Settings, run_cfg: runtime_config.RuntimeConfig
    ) -> CleanupManager:
        """Always constructed. Fresh installs default on; a pre-cleanup config stays off.

        Building it unconditionally is what keeps one code path: a manager that
        is off, or on with no model, answers every question with "no" rather
        than leaving callers to branch on whether cleanup exists at all.
        """
        return build_manager(cfg, run_cfg, cfg.config_path)

    def _build_engine_setup(
        self, cfg: config.Settings, mgr: model_manager.ModelManager
    ) -> tuple[engines.EngineProvider, engines.EngineManager | None, runtime_config.RuntimeConfig]:
        if self.engine is None:
            eng_mgr = engines.EngineManager(
                cfg,
                self.runtime_config or runtime_config.RuntimeConfig.load(cfg.config_path),
                cfg.config_path,
                mgr,
            )
            return eng_mgr, eng_mgr, eng_mgr.runtime_config
        return engines.StaticEngineProvider(self.engine), None, runtime_config.RuntimeConfig()

    def _assemble_context(
        self,
        cfg: config.Settings,
        repo: storage.SessionRepository,
        mgr: model_manager.ModelManager,
        setup: tuple[
            engines.EngineProvider,
            engines.EngineManager | None,
            runtime_config.RuntimeConfig,
        ],
    ) -> context.GatewayContext:
        provider, eng_mgr, pair_cfg = setup
        cleanup_manager = self._build_cleanup(cfg, pair_cfg)
        srv = service.TranscriptionService(
            cfg,
            repo,
            provider,
            self.normalizer or audio.FFmpegNormalizer(),
            cleanup_manager=cleanup_manager,
        )
        return context.GatewayContext(
            settings=cfg,
            repository=repo,
            manager=mgr,
            token_store=tokens.TokenStore(cfg.data_dir / "device_tokens.json"),
            engine_provider=provider,
            engine_manager=eng_mgr,
            service=srv,
            readiness=readiness.ReadinessMonitor(provider),
            pairing_config=pair_cfg,
            config_path=cfg.config_path,
            cleanup=cleanup_manager,
            speech=speech_manager.build_manager(cfg, pair_cfg),
        )

    def _setup_routes(self, app: FastAPI, ctx: context.GatewayContext) -> None:
        for router in ROUTERS:
            app.include_router(router)
        app.add_api_route("/", _render_page, methods=["GET"], include_in_schema=False)
        app.mount("/assets", staticfiles.StaticFiles(directory=WEBUI_DIR), name="webui-assets")
        if ctx.settings.debug:
            app.add_api_route("/docs", _render_docs, methods=["GET"], include_in_schema=False)


def create_app(
    settings: config.Settings | None = None,
    *,
    engine: TranscriptionEngine | None = None,
    normalizer: AudioNormalizer | None = None,
    model_manager: model_manager.ModelManager | None = None,
    runtime_config: runtime_config.RuntimeConfig | None = None,
) -> FastAPI:
    builder = _AppBuilder(
        settings=settings,
        engine=engine,
        normalizer=normalizer,
        model_mgr=model_manager,
        run_cfg=runtime_config,
    )
    return builder.build()


def select_engine(settings: config.Settings) -> TranscriptionEngine:
    """Resolve an engine purely from environment settings (CLI usage)."""
    if settings.engine not in runtime_config.VALID_ENGINES:
        raise RuntimeError("VOCAGATEWAY_ENGINE is not a supported engine.")
    mgr = model_manager.ModelManager(settings.resolved_models_dir())
    cfg = runtime_config.RuntimeConfig(engine=settings.engine)
    return engines.build_engine(settings, cfg, mgr)


@asynccontextmanager
async def _app_lifespan(app: FastAPI) -> Any:
    ctx: context.GatewayContext = app.state.ctx
    with ctx.logs.recording():
        _log.info("VocaGateway %s started.", context.VERSION)
        async with _running(app, ctx):
            yield
        _log.info("VocaGateway stopped.")


@asynccontextmanager
async def _running(app: FastAPI, ctx: context.GatewayContext) -> Any:
    ctx.service.cleanup_expired()
    warmup_task = asyncio.create_task(ctx.readiness.warmup())
    idle_offload_task = asyncio.create_task(ctx.readiness.monitor_idle_offload())
    cleanup_task = asyncio.create_task(_monitor_cleanup_idle(ctx))
    app.state.warmup_task = warmup_task
    app.state.idle_offload_task = idle_offload_task
    app.state.cleanup_idle_task = cleanup_task
    try:
        yield
    finally:
        await _shutdown_runtime(ctx, (warmup_task, idle_offload_task, cleanup_task))


async def _monitor_cleanup_idle(ctx: context.GatewayContext) -> None:
    """Release the cleanup worker and the voice model once idle long enough.

    Entirely separate from the speech engine's idle offload: this can never
    unload an ASR model, and it never runs while a cleanup lease is out.
    """
    while True:
        await asyncio.sleep(CLEANUP_IDLE_POLL_SECONDS)
        if ctx.cleanup is not None:
            ctx.cleanup.offload_if_idle()
        ctx.speech.offload_if_idle()


async def _shutdown_runtime(
    ctx: context.GatewayContext, tasks: tuple[asyncio.Task[None], ...]
) -> None:
    pending_tasks = [task for task in tasks if not task.done()]
    for task in pending_tasks:
        task.cancel()
    await asyncio.gather(*pending_tasks, return_exceptions=True)
    if ctx.cleanup is not None:
        await ctx.cleanup.shutdown()
    await asyncio.to_thread(engines.close_engine, ctx.engine_provider.current())


class _BrowserSecurityHeaders:
    """Set the browser hardening headers on every HTTP response.

    Plain ASGI rather than `@app.middleware("http")`: Starlette's
    BaseHTTPMiddleware hides a client's disconnect from the handler, and the
    transcription queue polls for exactly that to drop an abandoned request.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        await self.app(scope, receive, _HeaderedSend(send, URL(scope=scope).path))


class _HeaderedSend:
    def __init__(self, send: Send, path: str) -> None:
        self._send = send
        self._path = path

    async def __call__(self, message: Message) -> None:
        if message["type"] == "http.response.start":
            headers = MutableHeaders(scope=message)
            _set_security_headers(headers, self._path)
            # Only a file that exists: a cached 404 would outlive the mistake.
            found = message["status"] < HTTP_400_BAD_REQUEST
            if found and self._path.startswith(HASHED_ASSETS_PREFIX):
                headers["Cache-Control"] = "public, max-age=31536000, immutable"
        await self._send(message)


def _set_security_headers(headers: MutableHeaders, path: str) -> None:
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "no-referrer"
    headers["Permissions-Policy"] = "microphone=(self)"
    headers["Content-Security-Policy"] = SECURITY_CSP
    if path == "/" or path.startswith("/v1/"):
        headers["Cache-Control"] = "no-store"
    elif path.startswith("/assets/"):
        headers["Cache-Control"] = "no-cache"


async def _api_problem_handler(request: Request, exc: Exception) -> responses.JSONResponse:
    if isinstance(exc, errors.APIProblem):
        # The code, not the message: a message may name a file or a device.
        logs.get_logger("api").warning(
            "%s was refused: %s (%s).", logs.endpoint(request.scope), exc.code, exc.status_code
        )
        envelope = schemas.ErrorEnvelope(
            error=schemas.ErrorDetail(
                code=exc.code,
                message=exc.message,
                recoverable=exc.recoverable,
            )
        )
        return responses.JSONResponse(status_code=exc.status_code, content=envelope.model_dump())
    raise exc


async def _render_page() -> Response:
    page = WEBUI_DIST_DIR / "index.html"
    if page.is_file():
        return responses.FileResponse(page)
    return responses.PlainTextResponse(WEBUI_MISSING, status_code=HTTP_503_SERVICE_UNAVAILABLE)


async def _render_docs() -> Response:
    return responses.FileResponse(WEBUI_DIR / "swagger" / "index.html")
