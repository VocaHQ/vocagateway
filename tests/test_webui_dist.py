"""Serving the built Next.js interface, and what a checkout without it says."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from conftest import FakeNormalizer

from app import main
from app.catalog import DEFAULT_CATALOG
from app.config import Settings
from app.model_vendors import vendor_name

HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_SERVICE_UNAVAILABLE = 503
ROOT = Path(__file__).resolve().parents[1]
MODERN_PAGE = "<!DOCTYPE html><title>modern</title>"
CACHE_CONTROL = "cache-control"
ADDRESSES_PATH = "/v1/admin/pairing/addresses"
CUSTOM_HOST = "phone.example.ts.net"
CUSTOM_URL = f"http://{CUSTOM_HOST}:8765"


@pytest.fixture
def built_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text(MODERN_PAGE)
    monkeypatch.setattr(main, "WEBUI_DIST_DIR", dist)


@pytest.fixture
async def managed_client(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """A gateway that owns its engine choice, so it can also save its settings."""
    app = main.create_app(settings, normalizer=FakeNormalizer())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.mark.usefixtures("built_page")
async def test_built_interface_is_served_with_the_same_protection(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/")
    assert response.text == MODERN_PAGE
    assert response.headers[CACHE_CONTROL] == "no-store"
    assert "script-src 'self';" in response.headers["content-security-policy"]


@pytest.mark.usefixtures("built_page")
async def test_the_page_is_public_and_carries_the_security_headers(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/")
    assert response.status_code == HTTP_OK
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["permissions-policy"] == "microphone=(self)"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


async def test_checkout_without_a_build_says_how_to_make_one(
    client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "WEBUI_DIST_DIR", tmp_path / "never-built")
    response = await client.get("/")
    # An error status, so a health check or a smoke test notices a bad package.
    assert response.status_code == HTTP_SERVICE_UNAVAILABLE
    assert "npm --prefix ui run build" in response.text
    assert response.headers[CACHE_CONTROL] == "no-store"


async def test_every_file_the_page_names_outside_the_build_exists() -> None:
    sources = [*(ROOT / "ui" / "app").glob("*.tsx"), *(ROOT / "ui" / "components").glob("*.tsx")]
    sources += [main.WEBUI_DIR / "theme-boot.js", main.WEBUI_DIR / "swagger" / "index.html"]
    named = set(
        re.findall(r'"/assets/([^"]+)"', "".join(path.read_text("utf-8") for path in sources))
    )
    assert named
    assert [name for name in named if not (main.WEBUI_DIR / name).is_file()] == []


@pytest.mark.parametrize(("debug", "status"), [(True, HTTP_OK), (False, HTTP_NOT_FOUND)])
async def test_api_docs_are_served_only_in_debug(
    settings: Settings, debug: bool, status: int
) -> None:
    app = main.create_app(replace(settings, debug=debug), normalizer=FakeNormalizer())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        response = await http.get("/docs")
    assert response.status_code == status
    assert ("/assets/swagger/docs-init.js" in response.text) is debug


async def test_missing_hashed_asset_is_not_cached_for_a_year(client: httpx.AsyncClient) -> None:
    response = await client.get(f"{main.HASHED_ASSETS_PREFIX}gone.js")
    assert response.status_code == HTTP_NOT_FOUND
    assert response.headers[CACHE_CONTROL] == "no-cache"


async def test_pairing_address_is_remembered_and_removed(
    managed_client: httpx.AsyncClient, authorization: dict[str, str]
) -> None:
    saved = await managed_client.post(
        ADDRESSES_PATH, headers=authorization, json={"url": CUSTOM_HOST}
    )
    assert saved.json() == {"url": CUSTOM_URL, "saved": [CUSTOM_URL]}

    current = (await managed_client.get("/v1/admin/pairing", headers=authorization)).json()
    assert current["url"] == CUSTOM_URL
    assert current["saved"] == [CUSTOM_URL]

    removed = await managed_client.delete(
        ADDRESSES_PATH, headers=authorization, params={"url": CUSTOM_URL}
    )
    assert removed.json()["saved"] == []


async def test_invalid_pairing_address_is_refused(
    managed_client: httpx.AsyncClient, authorization: dict[str, str]
) -> None:
    response = await managed_client.post(
        ADDRESSES_PATH, headers=authorization, json={"url": "ftp://x"}
    )
    assert response.status_code == HTTP_BAD_REQUEST


async def test_model_list_names_the_maker(
    managed_client: httpx.AsyncClient, authorization: dict[str, str]
) -> None:
    entries = (await managed_client.get("/v1/admin/models", headers=authorization)).json()
    vendors = {entry["id"]: entry["vendor"] for entry in entries}
    listed = [model for model in DEFAULT_CATALOG if model.id in vendors]
    assert listed
    assert all(vendors[model.id] == vendor_name(model.family) for model in listed)
