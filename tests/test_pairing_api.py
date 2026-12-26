from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import TOKEN, FakeEngine, FakeNormalizer
from starlette.status import HTTP_200_OK, HTTP_401_UNAUTHORIZED

from app.config import Settings
from app.main import create_app
from app.model_manager import ModelManager
from app.pairing import decode_pairing_payload
from app.runtime_config import RuntimeConfig

MINIMUM_QR_SVG_BYTES = 200


def _assert_pairing_payload(body: dict[str, object]) -> None:
    decoded = decode_pairing_payload(body[PAYLOAD_KEY])
    assert decoded.url == PUBLIC_GATEWAY_URL
    assert decoded.token == TOKEN
    assert TOKEN not in json.dumps(
        {key: entry_value for key, entry_value in body.items() if key != PAYLOAD_KEY}
    )


async def _create_token_after_startup(settings: Settings, fake_engine: FakeEngine) -> str:
    first_app = create_app(settings, engine=fake_engine, normalizer=FakeNormalizer())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=first_app), base_url="http://test"
    ) as first_client:
        created = await first_client.post(
            TOKENS_API_PATH,
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={LABEL_KEY: "Kanishk's Iphone"},
        )
    return created.json()[IDENTIFIER_KEY]


def _network_switch_fixture(
    tmp_path: Path,
) -> tuple[Any, RuntimeConfig, str, str]:
    settings = Settings(
        token=TOKEN,
        data_dir=tmp_path,
        whisper_binary=tmp_path / "whisper-cli",
        whisper_model=tmp_path / "model.bin",
        config_path=tmp_path / "config.json",
    )
    old_address = "http://192.168.1.20:8765"
    hostname_address = "https://homelabone.tail1234.ts.net:8765"
    # Mirrors what the app actually writes: `old_address` was discovered when it
    # was picked, so it is only the remembered selection. `pairing_urls` holds
    # hand-typed addresses, which is why it keeps only the hostname.
    runtime_config = RuntimeConfig(
        pairing_url=old_address,
        pairing_urls=[hostname_address],
    )
    app = create_app(
        settings,
        model_manager=ModelManager(tmp_path / "models"),
        runtime_config=runtime_config,
    )
    return app, runtime_config, old_address, hostname_address


async def _assert_missing_token_falls_back_to_bootstrap(
    client: httpx.AsyncClient,
    authorization: dict[str, str],
    missing_id: str,
) -> None:
    api = await client.get(
        PAIRING_API_PATH,
        headers=authorization,
        params={URL_KEY: PUBLIC_GATEWAY_URL, TOKEN_ID_KEY: missing_id},
    )
    assert decode_pairing_payload(api.json()[PAYLOAD_KEY]).token == TOKEN


async def _assert_network_switch_pairing(
    app: Any,
    old_address: str,
    hostname_address: str,
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            PAIRING_API_PATH,
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
    assert response.status_code == HTTP_200_OK
    body = response.json()
    assert old_address not in {body[URL_KEY], *body["candidates"], *body[SAVED_KEY]}
    assert body[SAVED_KEY] == [hostname_address]


PAIRING_API_PATH = "/v1/admin/pairing"
ADDRESSES_API_PATH = "/v1/admin/pairing/addresses"
PUBLIC_URL_ENV = "VOCAGATEWAY_PUBLIC_URL"
PUBLIC_GATEWAY_URL = "http://192.168.1.75:8765"
DISCOVERED_URL = "http://192.168.1.20:8765"
URL_KEY = "url"
PAYLOAD_KEY = "payload"
SAVED_KEY = "saved"
TOKENS_API_PATH = "/v1/admin/tokens"
LABEL_KEY = "label"
TOKEN_ID_KEY = "token_id"
IDENTIFIER_KEY = "id"


@pytest.mark.asyncio
async def test_pairing_endpoints_require_auth(client: httpx.AsyncClient) -> None:
    assert (await client.get(PAIRING_API_PATH)).status_code == HTTP_401_UNAUTHORIZED
    assert (await client.get("/v1/admin/pairing/qr.svg")).status_code == HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
async def test_pairing_payload_and_qr(
    client: httpx.AsyncClient,
    authorization: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PUBLIC_URL_ENV, PUBLIC_GATEWAY_URL)
    body = (await client.get(PAIRING_API_PATH, headers=authorization)).json()
    assert body[URL_KEY] == PUBLIC_GATEWAY_URL
    assert body["version"] == 1
    _assert_pairing_payload(body)

    qr = await client.get(
        "/v1/admin/pairing/qr.svg",
        headers=authorization,
        params={URL_KEY: PUBLIC_GATEWAY_URL},
    )
    assert qr.status_code == HTTP_200_OK
    assert "svg" in qr.headers["content-type"]
    assert b"<svg" in qr.content.lower() or b"path" in qr.content.lower()
    assert len(qr.content) > MINIMUM_QR_SVG_BYTES


@pytest.mark.asyncio
async def test_pairing_can_select_a_device_token_aa(
    client: httpx.AsyncClient,
    authorization: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PUBLIC_URL_ENV, PUBLIC_GATEWAY_URL)
    created = await client.post(
        TOKENS_API_PATH, headers=authorization, json={LABEL_KEY: "Pixel 6a"}
    )
    assert created.status_code == HTTP_200_OK
    device = created.json()

    api = await client.get(
        PAIRING_API_PATH,
        headers=authorization,
        params={URL_KEY: PUBLIC_GATEWAY_URL, TOKEN_ID_KEY: device[IDENTIFIER_KEY]},
    )
    assert api.status_code == HTTP_200_OK
    decoded = decode_pairing_payload(api.json()[PAYLOAD_KEY])
    assert decoded.token == device["token"]
    assert decoded.token != TOKEN


@pytest.mark.asyncio
async def test_pairing_falls_back_to_bootstrap_fo_f0248(
    client: httpx.AsyncClient,
    authorization: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PUBLIC_URL_ENV, PUBLIC_GATEWAY_URL)
    created = await client.post(
        TOKENS_API_PATH, headers=authorization, json={LABEL_KEY: "Old phone"}
    )
    device_id = created.json()[IDENTIFIER_KEY]
    await client.delete(f"/v1/admin/tokens/{device_id}", headers=authorization)

    await _assert_missing_token_falls_back_to_bootstrap(client, authorization, device_id)
    await _assert_missing_token_falls_back_to_bootstrap(client, authorization, "never-existed")


@pytest.mark.asyncio
async def test_rotating_a_stale_device_token_makes_it_pairable(
    settings: Settings,
    fake_engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token created before the gateway last restarted has no cached plaintext.

    Its QR cannot be drawn, so the bootstrap token stands in for it until the
    device token is rotated.
    """
    monkeypatch.setenv(PUBLIC_URL_ENV, PUBLIC_GATEWAY_URL)
    device_id = await _create_token_after_startup(settings, fake_engine)

    # A fresh app over the same data directory simulates a restart: the token
    # still exists on disk, but no process has its plaintext cached anymore.
    second_app = create_app(settings, engine=fake_engine, normalizer=FakeNormalizer())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=second_app), base_url="http://test"
    ) as second_client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        query = {URL_KEY: PUBLIC_GATEWAY_URL, TOKEN_ID_KEY: device_id}
        stale = await second_client.get(PAIRING_API_PATH, headers=headers, params=query)
        assert decode_pairing_payload(stale.json()[PAYLOAD_KEY]).token == TOKEN

        rotated = await second_client.post(f"{TOKENS_API_PATH}/{device_id}/rotate", headers=headers)
        assert rotated.status_code == HTTP_200_OK
        fresh = await second_client.get(PAIRING_API_PATH, headers=headers, params=query)
        secret = decode_pairing_payload(fresh.json()[PAYLOAD_KEY]).token
        assert secret == rotated.json()["token"]
        assert secret != TOKEN


@pytest.mark.asyncio
async def test_switching_networks_forgets_the_old_a94f7(tmp_path: Path) -> None:
    """Reproduces the reported bug: an old Wi-Fi's LAN IP lingered forever
    alongside the new one instead of being superseded by fresh discovery."""
    app, runtime_config, old_address, hostname_address = _network_switch_fixture(tmp_path)
    await _assert_network_switch_pairing(app, old_address, hostname_address)

    # The stale ambient LAN IP is no longer selected; the typed hostname stayed.
    assert runtime_config.pairing_url != old_address
    assert old_address not in runtime_config.pairing_urls
    assert hostname_address in runtime_config.pairing_urls


@pytest.mark.asyncio
async def test_pairing_accepts_bare_tailscale_address(
    client: httpx.AsyncClient,
    authorization: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PUBLIC_URL_ENV, PUBLIC_GATEWAY_URL)

    api = await client.get(
        PAIRING_API_PATH,
        headers=authorization,
        params={URL_KEY: "100.101.102.103"},
    )
    assert api.status_code == HTTP_200_OK
    body = api.json()
    assert body[URL_KEY] == "http://100.101.102.103:8765"
    decoded = decode_pairing_payload(body[PAYLOAD_KEY])
    assert decoded.url == "http://100.101.102.103:8765"


@pytest.fixture
async def saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[httpx.AsyncClient, RuntimeConfig]]:
    """A gateway that can save addresses, and that discovers only DISCOVERED_URL."""
    monkeypatch.setattr(
        "app.pairing_view.discover_gateway_base_urls", lambda port: [DISCOVERED_URL]
    )
    settings = Settings(
        token=TOKEN,
        data_dir=tmp_path,
        whisper_binary=tmp_path / "whisper-cli",
        whisper_model=tmp_path / "model.bin",
        config_path=tmp_path / "config.json",
    )
    runtime_config = RuntimeConfig()
    app = create_app(
        settings,
        model_manager=ModelManager(tmp_path / "models"),
        runtime_config=runtime_config,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, runtime_config


async def test_choosing_a_discovered_address_does_not_save_it(
    saved: tuple[httpx.AsyncClient, RuntimeConfig],
) -> None:
    """It is remembered as the selection only, so a network switch can drop it."""
    client, runtime_config = saved
    chosen = await client.post(ADDRESSES_API_PATH, json={URL_KEY: DISCOVERED_URL})
    assert chosen.json() == {URL_KEY: DISCOVERED_URL, SAVED_KEY: []}
    assert (await client.get(PAIRING_API_PATH)).json()[URL_KEY] == DISCOVERED_URL
    assert runtime_config.pairing_url == DISCOVERED_URL


async def test_refresh_keeps_an_undiscoverable_custom_address(
    saved: tuple[httpx.AsyncClient, RuntimeConfig],
) -> None:
    """A hand-typed address that discovery cannot see must survive a refresh.
    That is the whole point of the Custom address field: the operator reaches
    for it precisely when the gateway cannot find the address itself (Tailscale
    interface invisible to discovery, a forwarded router address). Pruning it
    for looking private wiped it on the very next request."""
    client, runtime_config = saved
    custom_url = "http://100.90.80.70:8765"
    added = await client.post(ADDRESSES_API_PATH, json={URL_KEY: custom_url})
    assert added.status_code == HTTP_200_OK

    # A plain page refresh: no `url` query param this time.
    refreshed = (await client.get(PAIRING_API_PATH)).json()
    assert refreshed[URL_KEY] == custom_url
    assert refreshed[SAVED_KEY] == [custom_url]
    assert runtime_config.pairing_url == custom_url


@pytest.mark.asyncio
async def test_pairing_custom_address_can_omit_listen_port(
    client: httpx.AsyncClient,
    authorization: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PUBLIC_URL_ENV, PUBLIC_GATEWAY_URL)
    host = "vocagateway.example.com"
    without_port = f"http://{host}"

    api = await client.get(
        PAIRING_API_PATH,
        headers=authorization,
        params={URL_KEY: host, "include_port": "false"},
    )
    assert api.status_code == HTTP_200_OK
    assert api.json()[URL_KEY] == without_port
    decoded = decode_pairing_payload(api.json()[PAYLOAD_KEY])
    assert decoded.url == without_port


async def test_refresh_and_forget_keep_a_portless_custom_address(
    saved: tuple[httpx.AsyncClient, RuntimeConfig],
) -> None:
    client, runtime_config = saved
    custom_url = "https://vocagateway.example.com"
    added = await client.post(ADDRESSES_API_PATH, json={URL_KEY: custom_url, "include_port": False})
    assert added.json()[URL_KEY] == custom_url
    assert (await client.get(PAIRING_API_PATH)).json()[URL_KEY] == custom_url

    forgotten = await client.delete(ADDRESSES_API_PATH, params={URL_KEY: custom_url})
    assert forgotten.json()[SAVED_KEY] == []
    assert runtime_config.pairing_url != custom_url
    assert custom_url not in runtime_config.pairing_urls


async def test_pairing_can_restore_port_on_saved_custom_address(
    saved: tuple[httpx.AsyncClient, RuntimeConfig],
) -> None:
    client, runtime_config = saved
    custom_url = "https://vocagateway.example.com"
    await client.post(ADDRESSES_API_PATH, json={URL_KEY: custom_url, "include_port": False})
    restored = await client.post(
        ADDRESSES_API_PATH, json={URL_KEY: custom_url, "include_port": True}
    )
    assert restored.json()[URL_KEY] == f"{custom_url}:8765"
    assert runtime_config.pairing_url == f"{custom_url}:8765"
