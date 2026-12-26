"""The activity log (app/logs.py): what it records, and what it must not."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Iterator

import httpx
import pytest
from fastapi import FastAPI

from app import logs
from app.config import Settings
from app.main import create_app
from tests.conftest import TOKEN, FakeEngine, FakeNormalizer

AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOGS_PATH = "/v1/admin/logs"
TRANSCRIPT = "the secret plan is ready"


@pytest.fixture
def app(settings: Settings) -> Iterator[FastAPI]:
    built = create_app(settings, engine=FakeEngine(TRANSCRIPT), normalizer=FakeNormalizer())
    with built.state.ctx.logs.recording():
        yield built


@pytest.fixture
def client(app: FastAPI) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://gateway")


async def read(client: httpx.AsyncClient, **query: int) -> list[dict[str, object]]:
    answer = await client.get(LOGS_PATH, headers=AUTH, params=query)
    assert answer.status_code == 200
    entries: list[dict[str, object]] = answer.json()
    return entries


async def test_a_transcription_is_logged_without_its_text(client: httpx.AsyncClient) -> None:
    form = {"file": ("my holiday.wav", io.BytesIO(bytes(200)), "audio/wav")}
    answer = await client.post("/v1/audio/transcriptions", headers=AUTH, files=form)
    assert answer.json() == {"text": TRANSCRIPT}

    entries = await read(client)

    assert [entry["area"] for entry in entries] == ["transcription"]
    assert "Transcribed" in str(entries[0]["message"])
    assert "secret" not in str(entries).lower()
    assert "holiday" not in str(entries)


async def test_a_refusal_names_the_route_and_not_the_id(client: httpx.AsyncClient) -> None:
    session = "0b8f7f0e-0000-4000-8000-000000000001"
    await client.get(f"/v1/sessions/{session}", headers=AUTH)

    entry = (await read(client))[-1]

    assert entry["level"] == "warning"
    assert entry["message"] == (
        "GET /v1/sessions/{session_id} was refused: session_not_found (404)."
    )


async def test_the_same_thing_again_is_counted(client: httpx.AsyncClient) -> None:
    wrong = "wrong-token-that-must-not-be-logged-anywhere"
    guess = {"Authorization": f"Bearer {wrong}"}
    await asyncio.gather(*(client.get(LOGS_PATH, headers=guess) for _ in range(5)))

    entries = await read(client)

    assert [(entry["count"], entry["area"]) for entry in entries] == [(5, "api")]
    assert wrong not in str(entries)


async def test_a_key_is_logged_without_its_name(client: httpx.AsyncClient) -> None:
    body = {"label": "Kitchen tablet", "kind": "api", "permissions": ["speak"]}
    created = (await client.post("/v1/admin/tokens", headers=AUTH, json=body)).json()
    token = created["token"]
    refused = await client.get(LOGS_PATH, headers={"Authorization": f"Bearer {token}"})
    await client.delete(f"/v1/admin/tokens/{created['id']}", headers=AUTH)

    entries = await read(client)

    # An API key may not read what others did.
    assert refused.status_code == 403
    assert [entry["area"] for entry in entries] == ["access", "api", "access"]
    assert "Kitchen" not in str(entries)
    assert created["id"] not in str(entries)


async def test_a_crash_is_logged_by_its_type(app: FastAPI, client: httpx.AsyncClient) -> None:
    async def crash() -> None:
        raise ZeroDivisionError("a private detail")

    app.add_api_route("/crash", crash)
    assert (await client.get("/crash")).status_code == 500

    entry = (await read(client))[-1]

    assert (entry["level"], entry["message"]) == ("error", "GET /crash crashed: ZeroDivisionError")


async def test_only_the_latest_are_kept(client: httpx.AsyncClient) -> None:
    log = logs.get_logger("models")
    for number in range(logs.MAXIMUM_ENTRIES + 10):
        log.info("Number %d", number)

    entries = await read(client)

    assert len(entries) == logs.MAXIMUM_ENTRIES
    newest = logs.MAXIMUM_ENTRIES + 9
    assert entries[-1]["message"] == f"Number {newest}"
    assert await read(client, limit=2) == entries[-2:]


async def test_starting_and_stopping_is_logged(settings: Settings) -> None:
    app = create_app(settings, engine=FakeEngine(), normalizer=FakeNormalizer())
    async with app.router.lifespan_context(app):
        started = app.state.ctx.logs.latest(1)
    assert "started" in started[0].message or "ready" in started[0].message
    assert app.state.ctx.logs.latest(1)[0].message == "VocaGateway stopped."
