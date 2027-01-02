"""The process the desktop app starts (desktop/server/entry.py)."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from importlib import util as importlib_util
from pathlib import Path
from types import ModuleType
from urllib import request as urllib_request
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENTRY = ROOT / "desktop" / "server" / "entry.py"
WAIT_SECONDS = 30


def _load_entry() -> ModuleType:
    spec = importlib_util.spec_from_file_location("desktop_server_entry", ENTRY)
    assert spec is not None and spec.loader is not None
    module = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


entry = _load_entry()


@pytest.fixture
def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture
def server(tmp_path: Path, free_port: int) -> Iterator[subprocess.Popen[str]]:
    environment = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(ROOT),
        "VOCAGATEWAY_PORT": str(free_port),
        "VOCAGATEWAY_BIND_HOST": "127.0.0.1",
    }
    with (
        (tmp_path / "server.log").open("w") as log,
        subprocess.Popen(
            [sys.executable, str(ENTRY), "--supervised"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=environment,
            text=True,
        ) as process,
    ):
        yield process
        process.kill()


def test_it_reports_ready_and_leaves_with_its_parent(
    server: subprocess.Popen[str], tmp_path: Path, free_port: int
) -> None:
    assert server.stdout is not None and server.stdin is not None
    ready = json.loads(server.stdout.readline())

    assert ready["event"] == "ready"
    assert ready["url"] == f"http://127.0.0.1:{free_port}/"
    status_request = urllib_request.Request(
        f"{ready['url']}v1/admin/status", headers={"Authorization": f"Bearer {ready['token']}"}
    )
    with urllib_request.urlopen(status_request, timeout=WAIT_SECONDS) as response:
        assert response.status == 200

    server.stdin.close()
    assert server.wait(WAIT_SECONDS) == 0
    # The shell offers this file to users to share, so the token must stay out.
    assert ready["token"] not in (tmp_path / "server.log").read_text()


def test_it_serves_the_apps_page_beside_the_gateway(
    server: subprocess.Popen[str], free_port: int
) -> None:
    assert server.stdout is not None
    server.stdout.readline()
    base = f"http://127.0.0.1:{free_port}"

    with urllib_request.urlopen(f"{base}/desktop/", timeout=WAIT_SECONDS) as page:
        assert b"main.js" in page.read()
        # The page talks to the shell over `ipc`; only the shell may frame or script it.
        assert "ipc:" in page.headers["content-security-policy"]
        assert page.headers["cache-control"] == "no-cache"
    with urllib_request.urlopen(f"{base}/health/live", timeout=WAIT_SECONDS) as gateway:
        assert "ipc:" not in gateway.headers["content-security-policy"]
    for path in ("missing.js", "..%2Fserver%2Fentry.py"):
        with pytest.raises(HTTPError) as refusal:
            urllib_request.urlopen(f"{base}/desktop/{path}", timeout=WAIT_SECONDS)
        assert refusal.value.code == 404


def test_every_command_the_page_uses_is_declared_and_allowed() -> None:
    """A command missing from one of the lists fails only when it is clicked."""
    shell = ROOT / "desktop" / "src-tauri"
    pages = (ROOT / "desktop" / "ui").glob("*.js")
    used = set(re.findall(r'shell\("(\w+)"', "".join(page.read_text() for page in pages)))
    declared = set(re.findall(r'^    "(\w+)",$', (shell / "build.rs").read_text(), re.MULTILINE))
    windows = (shell / "src" / "windows.rs").read_text()
    allowed = {name.replace("-", "_") for name in re.findall(r'"allow-([\w-]+)"', windows)}

    assert used
    assert used <= allowed <= declared


def test_a_busy_port_is_reported_not_shared(
    server: subprocess.Popen[str], tmp_path: Path, free_port: int
) -> None:
    assert server.stdout is not None
    server.stdout.readline()

    with pytest.raises(entry.PortInUseError):
        entry.bind("127.0.0.1", free_port)
    # A wildcard bind must not slip in beside a listener on loopback.
    with pytest.raises(entry.PortInUseError):
        entry.bind("0.0.0.0", free_port)


def test_a_packaged_server_finds_its_own_ffmpeg_and_frees_the_library_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "_MEIPASS", "/bundle", raising=False)
    environment = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/bundle"}

    entry.prepare_environment(environment)

    assert environment["PATH"].split(os.pathsep)[0] == str(Path("/bundle/bin"))
    assert "LD_LIBRARY_PATH" not in environment


@pytest.mark.parametrize("chosen", ["", "/opt/own/libtinyasr.so"])
def test_a_packaged_server_uses_its_own_tinyasr_unless_told_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chosen: str
) -> None:
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    environment = {"PATH": "", entry.TINYASR_VARIABLE: chosen}

    entry.prepare_environment(environment)

    bundled = tmp_path / "tinyasr" / entry.TINYASR_LIBRARY_NAME
    assert environment[entry.TINYASR_VARIABLE] == (chosen or str(bundled))


def test_a_library_path_the_user_set_is_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "_MEIPASS", "/bundle", raising=False)
    environment = {"LD_LIBRARY_PATH": "/bundle", "LD_LIBRARY_PATH_ORIG": "/opt/cuda/lib"}

    entry.prepare_environment(environment)

    assert environment["LD_LIBRARY_PATH"] == "/opt/cuda/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in environment


def test_the_app_has_the_gateways_version() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package = json.loads((ROOT / "desktop" / "package.json").read_text(encoding="utf-8"))

    assert package["version"] == project["project"]["version"]


def test_the_shell_signs_in_with_the_key_the_web_ui_reads() -> None:
    web_ui = (ROOT / "ui" / "lib" / "api.ts").read_text(encoding="utf-8")
    page = (ROOT / "desktop" / "ui" / "api.js").read_text(encoding="utf-8")
    shell = (ROOT / "desktop" / "src-tauri" / "src" / "windows.rs").read_text(encoding="utf-8")
    key = re.search(r'TOKEN_KEY = "([^"]+)"', web_ui)

    assert key is not None
    assert f'TOKEN_KEY = "{key.group(1)}"' in page
    assert f"localStorage.setItem('{key.group(1)}'" in shell


def test_pages_wait_for_the_answer_of_a_confirmation() -> None:
    # confirm() returns a promise, so an answer nobody waits for counts as yes.
    sources = list((ROOT / "desktop" / "ui").glob("*.js"))
    sources += (ROOT / "ui" / "components").glob("*.tsx")
    code = "\n".join(source.read_text(encoding="utf-8") for source in sources)
    calls = re.findall(r"(?:await )?(?<![\w.])confirm\((?!\))", code)

    assert set(calls) == {"await confirm("}


def test_links_are_opened_by_the_shell_and_not_by_the_page() -> None:
    main = (ROOT / "desktop" / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")

    assert "open_js_links_on_click(false)" in main


@pytest.mark.parametrize("copy", ["app/webui", "desktop/ui", "desktop/status"])
def test_every_logo_is_the_voca_logo(copy: str) -> None:
    name = "logo.svg" if copy.startswith("desktop") else "voca-logo.svg"
    official = ROOT / "web" / "assets" / "brand" / "voca-logo.svg"

    assert (ROOT / copy / name).read_bytes() == official.read_bytes()
