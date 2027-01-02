"""Entry point of the gateway process the desktop app starts and supervises.

The desktop shell (desktop/src-tauri) runs this with `--supervised` and talks to
it over the standard streams:

* stdout carries one JSON object per line, for the shell only: `ready` with the
  WebUI address and bootstrap token, or `failed` with a reason.
* stdin stays open for as long as the shell lives. When it closes, whether the
  user quit or the shell crashed, the gateway shuts down, so no orphan is left
  listening. Windows has no SIGTERM, which is why this is not a signal.
* stderr is the log. The token never goes there.

`--self-test` checks that everything the package should contain really loads.
"""

from __future__ import annotations

import argparse
import errno
import json
import multiprocessing
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import traceback
from importlib import import_module
from pathlib import Path
from typing import Any

import uvicorn
from starlette.exceptions import HTTPException
from starlette.responses import Response

PORT_IN_USE = "port_in_use"
STARTUP_FAILED = "startup_failed"
CONNECT_PROBE_SECONDS = 0.5
# In-flight requests get this long after a quit, then are cancelled.
GRACEFUL_SHUTDOWN_SECONDS = 5
# A decode stuck in native code cannot be cancelled. Past this the process exits
# anyway. The shell waits slightly longer before it kills the process itself.
FORCED_EXIT_SECONDS = 9
HOMEBREW_PATHS = ("/opt/homebrew/bin", "/usr/local/bin")
TINYASR_VARIABLE = "VOCAGATEWAY_TINYASR_LIBRARY"
TINYASR_LIBRARY_NAMES = {"darwin": "libtinyasr.dylib", "win32": "tinyasr.dll"}
TINYASR_LIBRARY_NAME = TINYASR_LIBRARY_NAMES.get(sys.platform, "libtinyasr.so")
ENGINE_MODULES = ("sherpa_onnx", "faster_whisper", "moonshine_voice", "ptts")
APPLE_ENGINE_MODULES = ("mlx.core", "mlx_audio.stt", "mlx_audio.tts", "zyphra_textnorm")


UI_PREFIX = "/desktop/"
UI_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "ui"
UI_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self' ipc: http://ipc.localhost; media-src 'self' blob:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
UI_HEADERS = [
    (b"content-security-policy", UI_POLICY.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    # Always asked for again, so an updated app never runs an old page.
    (b"cache-control", b"no-cache"),
]


class PortInUseError(RuntimeError):
    """Something already answers on the port the gateway was told to use."""


def emit(event: str, **fields: Any) -> None:
    sys.stdout.write(json.dumps({"event": event, **fields}) + "\n")
    sys.stdout.flush()


def prepare_environment(environ: Any = os.environ) -> None:
    """Let the gateway find what is bundled, and its children the host's libraries."""
    paths = environ.get("PATH", "").split(os.pathsep)
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle is not None:
        paths.insert(0, str(Path(bundle) / "bin"))
        # A library the user names still wins over ours.
        if not environ.get(TINYASR_VARIABLE):
            environ[TINYASR_VARIABLE] = str(Path(bundle) / "tinyasr" / TINYASR_LIBRARY_NAME)
        # PyInstaller points this at the bundle. A host tool such as nvidia-smi
        # or llama-server would then load our libstdc++ instead of its own.
        original = environ.pop("LD_LIBRARY_PATH_ORIG", None)
        environ.pop("LD_LIBRARY_PATH", None)
        if original:
            environ["LD_LIBRARY_PATH"] = original
    if sys.platform == "darwin":
        # An app opened from Finder does not get the shell's PATH.
        paths.extend(path for path in HOMEBREW_PATHS if path not in paths)
    environ["PATH"] = os.pathsep.join(path for path in paths if path)


def bind(host: str, port: int) -> socket.socket:
    """Take the port, or raise PortInUseError.

    The connection attempt comes first because macOS lets a wildcard bind
    succeed while another process holds 127.0.0.1 on the same port. The window
    would then open that other process.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    loopback = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.settimeout(CONNECT_PROBE_SECONDS)
        if probe.connect_ex((loopback, port)) == 0:
            raise PortInUseError(f"Port {port} is already in use.")
    listener = socket.socket(family, socket.SOCK_STREAM)
    if sys.platform == "win32":
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((host, port))
    except OSError as error:
        listener.close()
        if error.errno in {errno.EADDRINUSE, errno.EACCES}:
            raise PortInUseError(f"Port {port} is not available.") from error
        raise
    return listener


class DesktopPages:
    """Serves the app's own page (desktop/ui) beside the gateway, on one origin.

    The page is static and holds nothing private, like the gateway's own UI. It
    needs its own policy because it calls the shell, over the `ipc` scheme.
    """

    def __init__(self, gateway: Any) -> None:
        from starlette.staticfiles import StaticFiles

        self._gateway = gateway
        self._pages = StaticFiles(directory=UI_DIR, html=True)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not path.startswith(UI_PREFIX):
            await self._gateway(scope, receive, send)
            return

        async def send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *UI_HEADERS]
            await send(message)

        page = {**scope, "path": path.removeprefix(UI_PREFIX.rstrip("/")), "root_path": ""}
        try:
            await self._pages(page, receive, send_with_headers)
        except HTTPException as error:
            await Response(status_code=error.status_code)(scope, receive, send_with_headers)


class SupervisedServer(uvicorn.Server):
    """A uvicorn server that tells the shell once it accepts connections."""

    def __init__(self, config: uvicorn.Config, *, url: str, token: str) -> None:
        super().__init__(config)
        self._url = url
        self._token = token

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if self.started:
            emit("ready", url=self._url, token=self._token)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        await super().shutdown(sockets=sockets)
        # Requests are done and the engines are closed. Returning would wait for
        # worker threads too, and a model download can hold one for minutes.
        sys.stderr.flush()
        os._exit(0)


def stop_when_parent_leaves(server: uvicorn.Server) -> None:
    def watch() -> None:
        # Raw reads: a thread blocked in the buffered reader holds a lock the
        # interpreter needs in order to exit.
        while os.read(sys.stdin.fileno(), 1024):
            pass
        server.should_exit = True
        deadline = threading.Timer(FORCED_EXIT_SECONDS, os._exit, (1,))
        deadline.daemon = True
        deadline.start()

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def serve_supervised() -> int:
    from app import config, main

    settings = config.Settings.from_env()
    # Before create_app, which opens the session database: another gateway on
    # this machine may be using it.
    listener = bind(settings.bind_host, settings.port)
    server = SupervisedServer(
        uvicorn.Config(
            DesktopPages(main.create_app(settings)),
            host=settings.bind_host,
            port=settings.port,
            access_log=False,
            timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
        ),
        url=config.local_webui_url(settings.bind_host, settings.port),
        token=settings.token,
    )
    stop_when_parent_leaves(server)
    server.run(sockets=[listener])
    return 0 if server.started else 1


def run_supervised() -> int:
    try:
        return serve_supervised()
    except PortInUseError as error:
        emit("failed", code=PORT_IN_USE, message=str(error))
    except Exception as error:
        traceback.print_exc()
        emit("failed", code=STARTUP_FAILED, message=str(error) or type(error).__name__)
    return 1


def _check_ffmpeg() -> None:
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise RuntimeError("ffmpeg is not on PATH")
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle is not None and Path(bundle) not in Path(binary).parents:
        raise RuntimeError(f"found the host's ffmpeg ({binary}) instead of the bundled one")
    subprocess.run([binary, "-version"], check=True, capture_output=True, timeout=30)


def _check_app() -> None:
    from app import main
    from app.catalog import DEFAULT_CATALOG

    if not DEFAULT_CATALOG:
        raise RuntimeError("the model catalog is empty")
    for path in (
        main.WEBUI_DIST_DIR / "index.html",
        main.WEBUI_DIR / "theme-boot.js",
        UI_DIR / "index.html",
    ):
        if not path.exists():
            raise RuntimeError(f"missing {path}")


def _check_tinyasr() -> None:
    from app.models import tinyasr_native

    library = os.environ.get(TINYASR_VARIABLE)
    if not library:
        raise RuntimeError(f"{TINYASR_VARIABLE} is not set")
    tinyasr_native.load_library(Path(library))


def self_test() -> int:
    modules = ENGINE_MODULES
    if sys.platform == "darwin" and platform.machine() == "arm64":
        modules += APPLE_ENGINE_MODULES
    checks = {"app": _check_app, "ffmpeg": _check_ffmpeg, "tinyasr": _check_tinyasr}
    for module in modules:
        checks[module] = lambda name=module: import_module(name)
    failures = 0
    for name, check in checks.items():
        try:
            check()
        except Exception as error:
            failures += 1
            sys.stdout.write(f"FAIL {name}: {type(error).__name__}: {error}\n")
        else:
            sys.stdout.write(f"ok   {name}\n")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="vocagateway-server")
    parser.add_argument("--supervised", action="store_true", help="run under the desktop app")
    parser.add_argument("--self-test", action="store_true", help="check the packaged files")
    args = parser.parse_args()
    prepare_environment()
    if args.self_test:
        return self_test()
    if args.supervised:
        return run_supervised()
    from app import cli

    cli.serve()
    return 0


if __name__ == "__main__":
    # A frozen program that starts a multiprocessing helper runs itself again.
    multiprocessing.freeze_support()
    sys.exit(main())
