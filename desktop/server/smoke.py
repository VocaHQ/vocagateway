"""Start the packaged server as the desktop app does, check it answers, stop it.

uv run --no-project desktop/server/smoke.py
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

SERVER = Path(__file__).resolve().parent / "dist" / "vocagateway-server" / "vocagateway-server"
WAIT_SECONDS = 60


def main() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        environment = {
            **os.environ,
            "HOME": home,
            "USERPROFILE": home,
            "VOCAGATEWAY_BIND_HOST": "127.0.0.1",
            "VOCAGATEWAY_PORT": str(port),
        }
        server = subprocess.Popen(
            [SERVER.with_suffix(".exe" if sys.platform == "win32" else ""), "--supervised"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=environment,
            text=True,
        )
        try:
            check(server)
        finally:
            server.kill()
            server.wait()


def check(server: subprocess.Popen[str]) -> None:
    line = server.stdout.readline()
    event = json.loads(line or "{}")
    if event.get("event") != "ready":
        raise SystemExit(f"the server did not start: {line!r}")
    for path in ("", "health/live", "v1/admin/status", "v1/admin/models"):
        request = urllib.request.Request(
            event["url"] + path, headers={"Authorization": f"Bearer {event['token']}"}
        )
        with urllib.request.urlopen(request, timeout=WAIT_SECONDS) as response:
            print(f"{response.status} /{path}")
    server.stdin.close()
    code = server.wait(WAIT_SECONDS)
    if code != 0:
        raise SystemExit(f"the server exited with {code}")
    print("stopped cleanly")


if __name__ == "__main__":
    main()
