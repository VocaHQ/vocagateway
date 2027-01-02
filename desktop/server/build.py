"""Build the packaged gateway into desktop/server/dist/vocagateway-server.

    uv run --no-project desktop/server/build.py

Uses its own virtual environment, so the checkout's .venv is left alone.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
ROOT = SERVER_DIR.parent.parent
VENV = SERVER_DIR / ".venv"
# The spec packages what is built here.
LIBRARY_DIR = SERVER_DIR / "lib"
PYTHON_VERSION = "3.12"


def run(*command: str | Path, env: dict[str, str] | None = None) -> None:
    subprocess.run([str(part) for part in command], cwd=ROOT, env=env, check=True)


def build_web_ui() -> None:
    """Put the Next.js interface in app/webui/dist, which the spec packages.

    Without it the gateway starts, but has no page to show.
    """
    # Windows has npm.cmd, which only a full path finds.
    npm = shutil.which("npm")
    if npm is None:
        raise SystemExit("npm is not installed; the web interface needs Node.js 22.18 or newer")
    run(npm, "--prefix", "ui", "ci", "--no-audit", "--no-fund")
    run(npm, "--prefix", "ui", "run", "build")


def build_tinyasr() -> None:
    """Build the library TinyASR models run on, which is published as source only."""
    shutil.rmtree(LIBRARY_DIR, ignore_errors=True)
    run(sys.executable, "scripts/build_tinyasr.py", "--output", LIBRARY_DIR)


def main() -> None:
    build_web_ui()
    build_tinyasr()
    windows = sys.platform == "win32"
    apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    environment = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(VENV)}
    environment.pop("VIRTUAL_ENV", None)
    environment.pop("UV_NO_SYNC", None)
    python = VENV / ("Scripts/python.exe" if windows else "bin/python")

    extras = ["--extra", "engines", *(["--extra", "apple"] if apple_silicon else [])]
    run(
        *("uv", "sync", "--locked", "--no-dev", "--python", PYTHON_VERSION),
        *extras,
        env=environment,
    )
    run(
        *("uv", "pip", "install", "--python", python, "--require-hashes"),
        *("-r", SERVER_DIR / "requirements.txt"),
        env=environment,
    )
    run(
        *(python, "-m", "PyInstaller", "--noconfirm", "--clean"),
        *("--distpath", SERVER_DIR / "dist", "--workpath", SERVER_DIR / "build"),
        SERVER_DIR / "vocagateway-server.spec",
        env=environment,
    )
    name = "vocagateway-server"
    run(SERVER_DIR / "dist" / name / (f"{name}.exe" if windows else name), "--self-test")


if __name__ == "__main__":
    main()
