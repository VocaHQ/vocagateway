"""Start the packaged server as the desktop app does, check it answers, stop it.

uv run --no-project desktop/server/smoke.py
"""

from __future__ import annotations

import json
import os
import re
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
    check_web_ui(event["url"])
    server.stdin.close()
    code = server.wait(WAIT_SECONDS)
    if code != 0:
        raise SystemExit(f"the server exited with {code}")
    print("stopped cleanly")


def check_web_ui(url: str) -> None:
    """The gateway serves its classic page when the package lacks the new one."""
    with urllib.request.urlopen(url, timeout=WAIT_SECONDS) as response:
        scripts = re.findall(r'src="/(assets/dist/[^"]+\.js)"', response.read().decode())
    if not scripts:
        raise SystemExit("the server serves the classic web interface, not the new one")
    for script in scripts:
        with urllib.request.urlopen(url + script, timeout=WAIT_SECONDS) as response:
            response.read()
    print(f"200 /assets/dist ({len(scripts)} scripts)")


if __name__ == "__main__":
    main()
