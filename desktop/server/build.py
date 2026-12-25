"""Build the packaged gateway into desktop/server/dist/vocagateway-server.

    uv run --no-project desktop/server/build.py

Uses its own virtual environment, so the checkout's .venv is left alone.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
ROOT = SERVER_DIR.parent.parent
VENV = SERVER_DIR / ".venv"
PYTHON_VERSION = "3.12"


def run(*command: str | Path, env: dict[str, str] | None = None) -> None:
    subprocess.run([str(part) for part in command], cwd=ROOT, env=env, check=True)


def main() -> None:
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
