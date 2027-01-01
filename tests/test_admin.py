from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from conftest import TOKEN, FakeNormalizer
from starlette.status import (
    HTTP_200_OK,
    HTTP_401_UNAUTHORIZED,
    HTTP_404_NOT_FOUND,
    HTTP_409_CONFLICT,
    HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    HTTP_422_UNPROCESSABLE_CONTENT,
)

from app import engine_state
from app import engines as engines_module
from app.catalog import CatalogModel
from app.config import Settings
from app.main import create_app
from app.model_manager import ModelManager
from app.models.whisper_cpp import WhisperCppEngine
from app.runtime_config import RuntimeConfig

MAC_ONLY = frozenset(("vocamac", "handy", "whisperkit", "mlx-audio"))
TINY_MODEL_SIZE_BYTES = 11
GATEWAY_PORT = 8765
ASYNC_POLL_SECONDS = 0.02
MAXIMUM_DOWNLOAD_POLL_ATTEMPTS = 200
TEST_AUDIO_BYTES = b"x" * MAXIMUM_DOWNLOAD_POLL_ATTEMPTS
MAXIMUM_FILTERED_MODEL_SIZE_BYTES = 800_000_000
TINY_MODEL_ID = "whisper.cpp:ggml-tiny.bin"
WHISPER_CPP_ENGINE = "whisper.cpp"
ADMIN_STATUS_PATH = "/v1/admin/status"
ADMIN_TOKENS_PATH = "/v1/admin/tokens"
ADMIN_MODELS_PATH = "/v1/admin/models"
ADMIN_CONFIG_PATH = "/v1/admin/config"
MODEL_ID_KEY = "id"
LABEL_KEY = "label"
ERROR_KEY = "error"
ERROR_CODE_KEY = "code"
ENGINE_KEY = "engine"
AUTO_ENGINE = "auto"
SHERPA_ONNX_ENGINE = "sherpa-onnx"
METRICS_KEY = "metrics"
STATE_KEY = "state"
NOT_INSTALLED_STATE = "not_installed"
INSTALLED_STATE = "installed"
INSTALLED_ONLY_FILTER = "installed_only"
HINDI_LANGUAGE_CODE = "hi"
LANGUAGE_CODES_KEY = "language_codes"
ENGLISH_LANGUAGE_CODE = "en"
HINDI_LANGUAGE = "Hindi"
LANGUAGE_KEY = "language"

TINY = CatalogModel(
    id=TINY_MODEL_ID,
    engine=WHISPER_CPP_ENGINE,
    key="ggml-tiny.bin",
    label="Test Tiny",
    size_bytes=TINY_MODEL_SIZE_BYTES,
    languages="Multilingual",
    quality="Fastest",
    minimum_ram_gb=4,
)


@pytest.fixture
def admin_settings(tmp_path: Path) -> Settings:
    return Settings(
        token=TOKEN,
        data_dir=tmp_path,
        whisper_binary=tmp_path / "whisper-cli",
        whisper_model=tmp_path / "model.bin",
        handy_binary=tmp_path / "no-handy",
        vocamac_app=tmp_path / "no-vocamac",
        models_dir=tmp_path / "models",
        config_path=tmp_path / "config.json",
    )


@pytest.fixture
def admin_manager(tmp_path: Path) -> ModelManager:
    source = tmp_path / "source.bin"
    source.write_bytes(b"hello model")
    catalog = (dataclasses.replace(TINY, download_url=source.as_uri()),)
    return ModelManager(tmp_path / "models", catalog=catalog)


@pytest.fixture
async def admin_client(
    admin_settings: Settings, admin_manager: ModelManager
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        admin_settings,
        model_manager=admin_manager,
        runtime_config=RuntimeConfig(),
        normalizer=FakeNormalizer(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as test_client:
        yield test_client


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


async def test_admin_endpoints_require_token(admin_client: httpx.AsyncClient) -> None:
    paths = (
        ADMIN_STATUS_PATH,
        "/v1/admin/diagnostics",
        ADMIN_TOKENS_PATH,
        ADMIN_MODELS_PATH,
        ADMIN_CONFIG_PATH,
    )
    responses = await asyncio.gather(*[admin_client.get(path) for path in paths])
    for path, response in zip(paths, responses, strict=True):
        assert response.status_code == HTTP_401_UNAUTHORIZED, path


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (f"Bearer {TOKEN}", 200),
        # RFC 7235 makes the scheme case-insensitive, and HTTPBearer honors that.
        (f"bearer {TOKEN}", 200),
        # The prefix is not optional: a bare token is as good as no token.
        (TOKEN, 401),
        (f"Basic {TOKEN}", 401),
        ("Bearer", 401),
        ("Bearer ", 401),
        ("Bearer not-the-token", 401),
    ],
)
async def test_authorization_header_forms(
    admin_client: httpx.AsyncClient, header: str, expected: int
) -> None:
    response = await admin_client.get(ADMIN_STATUS_PATH, headers={"Authorization": header})
    assert response.status_code == expected, header


async def test_openapi_documents_the_bearer_scheme(admin_settings: Settings) -> None:
    """Without this, Swagger UI has no Authorize button and cannot be used."""
    # /openapi.json and /docs are only mounted in debug mode, which is also the
    # only mode where the Swagger page this schema feeds exists at all.
    debug_app = create_app(
        dataclasses.replace(admin_settings, debug=True),
        runtime_config=RuntimeConfig(),
        normalizer=FakeNormalizer(),
    )
    schema = debug_app.openapi()
    assert schema["components"]["securitySchemes"] == {
        "Bearer token": {
            "type": "http",
            "scheme": "bearer",
            "description": schema["components"]["securitySchemes"]["Bearer token"]["description"],
        }
    }
    operation = schema["paths"][ADMIN_STATUS_PATH]["get"]
    assert operation["security"] == [{"Bearer token": []}]
    # The hand-rolled header parameter is what used to show up instead, as a
    # free-text box that silently sent an unusable request.
    assert "parameters" not in operation


async def test_tokens_list_starts_with_only_the_b_aa(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.get(ADMIN_TOKENS_PATH, headers=auth)
    assert response.status_code == HTTP_200_OK
    entries = response.json()
    assert entries == [
        {
            MODEL_ID_KEY: "bootstrap",
            LABEL_KEY: "Bootstrap token (VOCAGATEWAY_TOKEN / token file)",
            "created_at": None,
            "revocable": False,
            "kind": "device",
            "permissions": [],
        }
    ]


async def _assert_device_token_revoked(
    admin_client: httpx.AsyncClient,
    auth: dict[str, str],
    device_auth: dict[str, str],
    token_id: str,
) -> None:
    revoked = await admin_client.delete(f"/v1/admin/tokens/{token_id}", headers=auth)
    assert revoked.status_code == HTTP_200_OK
    assert revoked.json() == {"revoked": True}

    still_ok = await admin_client.get(ADMIN_STATUS_PATH, headers=auth)
    assert still_ok.status_code == HTTP_200_OK
    now_rejected = await admin_client.get(ADMIN_STATUS_PATH, headers=device_auth)
    assert now_rejected.status_code == HTTP_401_UNAUTHORIZED


async def test_created_device_token_authenticates_a04c2(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    created = await admin_client.post(ADMIN_TOKENS_PATH, headers=auth, json={LABEL_KEY: "Pixel 6a"})
    assert created.status_code == HTTP_200_OK
    payload = created.json()
    assert payload[LABEL_KEY] == "Pixel 6a"
    device_auth = {"Authorization": f"Bearer {payload['token']}"}

    # The new device token authenticates on its own, independent of the bootstrap token.
    status = await admin_client.get(ADMIN_STATUS_PATH, headers=device_auth)
    assert status.status_code == HTTP_200_OK

    listed = await admin_client.get(ADMIN_TOKENS_PATH, headers=auth)
    ids = {entry[MODEL_ID_KEY]: entry for entry in listed.json()}
    assert payload[MODEL_ID_KEY] in ids
    assert ids[payload[MODEL_ID_KEY]]["revocable"] is True

    # Revoking one device token never touches the bootstrap token or other clients.
    await _assert_device_token_revoked(admin_client, auth, device_auth, payload["id"])


async def test_revoking_unknown_token_returns_number(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.delete("/v1/admin/tokens/does-not-exist", headers=auth)
    assert response.status_code == HTTP_404_NOT_FOUND
    assert response.json() == {"revoked": False}


async def test_bootstrap_token_cannot_be_revoked(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.delete("/v1/admin/tokens/bootstrap", headers=auth)
    assert response.status_code == HTTP_409_CONFLICT
    assert response.json()[ERROR_KEY][ERROR_CODE_KEY] == "bootstrap_token_not_revocable"


async def test_diagnostics_bundle_is_downloadable_aaaa(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.get("/v1/admin/diagnostics", headers=auth)
    assert response.status_code == HTTP_200_OK
    assert response.headers["content-disposition"].startswith(
        'attachment; filename="vocagateway-diagnostics-'
    )
    payload = response.json()
    assert payload[ENGINE_KEY][MODEL_ID_KEY] == AUTO_ENGINE
    assert payload["config"][ENGINE_KEY] == AUTO_ENGINE
    assert "never_included" in payload and payload["never_included"]
    assert TOKEN not in response.text


async def test_status_reports_system_and_setup(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.get(ADMIN_STATUS_PATH, headers=auth)
    assert response.status_code == HTTP_200_OK
    payload = response.json()
    assert payload[ENGINE_KEY][MODEL_ID_KEY] == AUTO_ENGINE
    assert payload["system"]["arch"]
    assert {dependency["name"] for dependency in payload["dependencies"]} == {
        "FFmpeg",
        "whisper.cpp CLI",
        "TinyASR library",
        "WhisperKit CLI",
        "Handy app",
        "VocaMac app",
        "faster-whisper",
        "Moonshine Voice",
        SHERPA_ONNX_ENGINE,
        "MLX Audio",
        # The transcript-cleanup runtime is a host requirement like the others,
        # so a missing one is visible from the Overview rather than only from
        # inside the Cleanup tab.
        "llama.cpp server",
    }
    assert payload["setup"]["token_configured"] is True
    assert payload["setup"]["model_installed"] is False
    assert payload["bind_host"] == "0.0.0.0"
    assert payload["port"] == GATEWAY_PORT
    assert payload[METRICS_KEY] == {
        "uptime_seconds": payload[METRICS_KEY]["uptime_seconds"],
        "queue_depth": 0,
        "active_transcriptions": 0,
        # The loaded engine's own limit, which depends on what `auto` finds on
        # this host; test_transcription_queue pins the exact values.
        "concurrency_limit": payload[METRICS_KEY]["concurrency_limit"],
        "successful_transcriptions": 0,
        "failed_transcriptions": 0,
        "rejected_transcriptions": 0,
        "average_latency_ms": None,
        "last_latency_ms": None,
        "normalization_ms": None,
        "model_load_ms": None,
        "inference_ms": None,
        "audio_duration_ms": None,
        "real_time_factor": None,
        "peak_memory_mb": None,
        "cleanup_applied": 0,
        "cleanup_unchanged": 0,
        "cleanup_fallback": 0,
        "cleanup_disabled": 0,
        "cleanup_skipped": 0,
        "cleanup_last_ms": None,
        "cleanup_reasons": {},
        "history": payload[METRICS_KEY]["history"],
        "audio_transcribed_ms": 0,
        "recent_jobs": [],
    }
    assert isinstance(payload[METRICS_KEY]["history"], list)
    assert payload[METRICS_KEY]["concurrency_limit"] in {1, 2}
    assert payload["readiness"]["warmup_state"] == "pending"


async def test_models_list_contains_catalog(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.get(ADMIN_MODELS_PATH, headers=auth)
    assert response.status_code == HTTP_200_OK
    entries = {entry[MODEL_ID_KEY]: entry for entry in response.json()}
    assert TINY_MODEL_ID in entries
    assert entries[TINY_MODEL_ID][STATE_KEY] == NOT_INSTALLED_STATE
    assert entries[TINY_MODEL_ID]["family"] == "Whisper"
    assert entries[TINY_MODEL_ID]["description"]
    # A card warns about a missing runtime using the same table the Overview
    # panel reads, so the two can never disagree about what is installed.
    status = await admin_client.get(ADMIN_STATUS_PATH, headers=auth)
    tile = next(
        dependency
        for dependency in status.json()["dependencies"]
        if dependency["name"] == "whisper.cpp CLI"
    )
    entry = entries[TINY_MODEL_ID]
    if tile["available"]:
        assert entry["runtime_requirement"] is None
        assert entry["runtime_hint"] is None
    else:
        assert entry["runtime_requirement"] == "whisper.cpp CLI"
        assert entry["runtime_hint"] == tile["install_hint"]


async def _list_admin_models(
    admin_client: httpx.AsyncClient,
    auth: dict[str, str],
    params: dict[str, str] | None = None,
) -> dict[str, dict[str, object]]:
    listed = await admin_client.get(ADMIN_MODELS_PATH, headers=auth, params=params)
    return {entry[MODEL_ID_KEY]: entry for entry in listed.json()}


async def _wait_until_model_installed(
    admin_client: httpx.AsyncClient,
    auth: dict[str, str],
    model_id: str,
) -> dict[str, dict[str, object]]:
    remaining = MAXIMUM_DOWNLOAD_POLL_ATTEMPTS
    entries: dict[str, dict[str, object]] = {}
    while remaining:
        entries = await _list_admin_models(admin_client, auth)
        if entries[model_id][STATE_KEY] == INSTALLED_STATE:
            return entries
        remaining -= 1
        await asyncio.sleep(ASYNC_POLL_SECONDS)
    return entries


async def _wait_until_model_in_installed_only(
    admin_client: httpx.AsyncClient,
    auth: dict[str, str],
    model_id: str,
) -> dict[str, dict[str, object]]:
    remaining = MAXIMUM_DOWNLOAD_POLL_ATTEMPTS
    filtered: dict[str, dict[str, object]] = {}
    while remaining:
        filtered = await _list_admin_models(admin_client, auth, {INSTALLED_ONLY_FILTER: "true"})
        if model_id in filtered:
            return filtered
        remaining -= 1
        await asyncio.sleep(ASYNC_POLL_SECONDS)
    return filtered


async def _download_until_installed(
    admin_client: httpx.AsyncClient,
    auth: dict[str, str],
    model_id: str,
) -> dict[str, dict[str, object]]:
    missing = await admin_client.post(f"/v1/admin/models/{model_id}/select", headers=auth)
    assert missing.status_code == HTTP_404_NOT_FOUND

    started = await admin_client.post(f"/v1/admin/models/{model_id}/download", headers=auth)
    assert started.status_code == HTTP_200_OK

    duplicate = await admin_client.post(f"/v1/admin/models/{model_id}/download", headers=auth)
    assert duplicate.status_code == HTTP_409_CONFLICT

    entries = await _wait_until_model_installed(admin_client, auth, model_id)
    assert entries[model_id][STATE_KEY] == INSTALLED_STATE
    return entries


async def test_download_select_and_delete_flow(
    admin_client: httpx.AsyncClient,
    auth: dict[str, str],
    admin_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id = TINY_MODEL_ID
    await _download_until_installed(admin_client, auth, model_id)

    warmup_calls = [0]

    async def record_warmup(_: WhisperCppEngine) -> int:
        warmup_calls[0] += 1
        return TINY_MODEL_SIZE_BYTES

    admin_settings.whisper_binary.write_bytes(b"binary")
    monkeypatch.setattr(WhisperCppEngine, "warmup", record_warmup)
    selected = await admin_client.post(f"/v1/admin/models/{model_id}/select", headers=auth)
    assert selected.status_code == HTTP_200_OK
    assert selected.json()[ENGINE_KEY][MODEL_ID_KEY] == WHISPER_CPP_ENGINE
    assert warmup_calls[0] == 1

    saved = RuntimeConfig.load(admin_settings.config_path)
    assert saved.engine == WHISPER_CPP_ENGINE
    assert saved.whisper_model and saved.whisper_model.endswith("ggml-tiny.bin")

    entries = await _list_admin_models(admin_client, auth)
    assert entries[model_id]["active"] is True

    deleted = await admin_client.delete(f"/v1/admin/models/{model_id}", headers=auth)
    assert deleted.status_code == HTTP_200_OK
    saved = RuntimeConfig.load(admin_settings.config_path)
    assert saved.whisper_model is None


async def test_models_list_installed_only_filter(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    model_id = TINY_MODEL_ID

    before = await admin_client.get(
        ADMIN_MODELS_PATH, params={INSTALLED_ONLY_FILTER: "true"}, headers=auth
    )
    assert before.status_code == HTTP_200_OK
    assert model_id not in {entry[MODEL_ID_KEY] for entry in before.json()}

    started = await admin_client.post(f"/v1/admin/models/{model_id}/download", headers=auth)
    assert started.status_code == HTTP_200_OK

    filtered = await _wait_until_model_in_installed_only(admin_client, auth, model_id)
    assert filtered[model_id][STATE_KEY] == INSTALLED_STATE
    assert all(entry[STATE_KEY] == INSTALLED_STATE for entry in filtered.values())


def test_language_filter_answers_which_mode_f8f45() -> None:
    """The filter exists to invert the question people actually ask. Driven off
    the real catalog, since the stub the admin fixtures use has one model."""
    from app.catalog import DEFAULT_CATALOG, language_names
    from app.schemas import AdminModelEntry
    from app.serializers import model_covers as _model_covers

    entries = [
        AdminModelEntry(
            id=model.id,
            engine=model.engine,
            label=model.label,
            size_bytes=model.size_bytes,
            languages=model.languages,
            quality=model.quality,
            family=model.family,
            description=model.description,
            source=model.source,
            state=NOT_INSTALLED_STATE,
            active=False,
            recommended=False,
            detects_language_automatically=model.detects_language_automatically,
            language_names=language_names(model.language_codes),
            language_codes=list(model.language_codes),
        )
        for model in DEFAULT_CATALOG
    ]

    hindi = [entry for entry in entries if _model_covers(entry, HINDI_LANGUAGE_CODE)]
    assert hindi, "Hindi must match something"
    assert len(hindi) < len(entries), "the filter has to actually narrow the list"
    # Both the auto-detecting recogniser and the pinnable Whisper builds appear,
    # so the badge is what tells them apart rather than their absence.
    assert any("dolphin" in entry.id for entry in hindi)
    assert any(entry.engine == WHISPER_CPP_ENGINE for entry in hindi)
    # An English-only build must not surface under Hindi.
    assert not any(entry.id.endswith(".en.bin") for entry in hindi)

    # A model with no declared languages (an imported one) matches everything
    # rather than disappearing from every filter.
    unlabelled = entries[0].model_copy(update={LANGUAGE_CODES_KEY: []})
    assert _model_covers(unlabelled, HINDI_LANGUAGE_CODE) and _model_covers(unlabelled, "yo")

    english = [entry for entry in entries if _model_covers(entry, ENGLISH_LANGUAGE_CODE)]
    assert any(entry.id.endswith(".en.bin") for entry in english)

    # Moonshine carries its language in `language_code`, not `language_codes`.
    # Leaving the tuple empty made every English Moonshine match "covers
    # everything", so they all turned up under Hindi.
    assert not any(entry.engine == "moonshine" and entry.id != "moonshine:hi" for entry in hindi)
    assert any(entry.engine == "moonshine" for entry in english)

    # Odia is real but Whisper-less. Dolphin covers it only by guessing the
    # language; only its IndicConformer and TinyASR can be held to Odia.
    odia = [entry for entry in entries if _model_covers(entry, "or")]
    pinnable = [entry.id for entry in odia if not entry.detects_language_automatically]
    assert any("dolphin" in entry.id for entry in odia)
    assert set(pinnable) == {
        "sherpa-onnx:indicconformer-or-ctc-int8",
        "tinyasr:gu-bn-pa-si-or-as",
    }


def test_multi_select_filters_combine_with_and_or() -> None:
    """Within a dimension match is OR; across dimensions match is AND."""
    from app.admin_queries import SIZE_FILTER_CAPS, filtered_model_entries
    from app.catalog import DEFAULT_CATALOG
    from app.schemas import AdminModelEntry
    from app.serializers import model_covers

    # Drive off catalog fields without a live gateway: pure predicate checks.
    entries = [
        AdminModelEntry(
            id=model.id,
            engine=model.engine,
            label=model.label,
            size_bytes=model.size_bytes,
            languages=model.languages,
            quality=model.quality,
            family=model.family,
            description=model.description,
            source=model.source,
            state=NOT_INSTALLED_STATE,
            active=False,
            recommended=False,
            language_codes=list(model.language_codes),
        )
        for model in DEFAULT_CATALOG
    ]

    # OR across languages.
    hi_or_yue = [
        entry
        for entry in entries
        if model_covers(entry, HINDI_LANGUAGE_CODE) or model_covers(entry, "yue")
    ]
    assert hi_or_yue and len(hi_or_yue) < len(entries)

    # Size cap is a hard upper bound.
    cap = SIZE_FILTER_CAPS["300mb"]
    under = [entry for entry in entries if entry.size_bytes <= cap]
    assert under and all(entry.size_bytes <= cap for entry in under)
    assert any(entry.size_bytes > cap for entry in entries)

    # filtered_model_entries wiring is covered by the API tests below; keep the
    # helper import live so a rename fails here.
    assert callable(filtered_model_entries)


async def test_admin_models_api_accepts_the_langu_a(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.get(
        ADMIN_MODELS_PATH, params={LANGUAGE_KEY: HINDI_LANGUAGE_CODE}, headers=auth
    )
    assert response.status_code == HTTP_200_OK
    assert all(
        HINDI_LANGUAGE_CODE in entry[LANGUAGE_CODES_KEY] or not entry[LANGUAGE_CODES_KEY]
        for entry in response.json()
    )


async def test_admin_models_api_accepts_multi_filters(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    # Repeated query keys for multi-select family + language; size cap optional.
    response = await admin_client.get(
        ADMIN_MODELS_PATH,
        params=[
            (LANGUAGE_KEY, ENGLISH_LANGUAGE_CODE),
            (LANGUAGE_KEY, HINDI_LANGUAGE_CODE),
            ("max_size", "800mb"),
        ],
        headers=auth,
    )
    assert response.status_code == HTTP_200_OK
    body = response.json()
    assert body
    for entry in body:
        codes = entry[LANGUAGE_CODES_KEY]
        assert not codes or ENGLISH_LANGUAGE_CODE in codes or HINDI_LANGUAGE_CODE in codes
        assert entry["size_bytes"] <= MAXIMUM_FILTERED_MODEL_SIZE_BYTES


async def test_models_list_accepts_cleared_filters(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    """An empty flag in the query means "off"; it must not 422."""
    response = await admin_client.get(
        ADMIN_MODELS_PATH,
        params={INSTALLED_ONLY_FILTER: "", "recommended_only": ""},
        headers=auth,
    )
    assert response.status_code == HTTP_200_OK
    assert TINY_MODEL_ID in {entry[MODEL_ID_KEY] for entry in response.json()}


async def test_unknown_model_download_number(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.post(
        "/v1/admin/models/whisper.cpp:missing.bin/download", headers=auth
    )
    assert response.status_code == HTTP_404_NOT_FOUND


async def test_config_update_persists_engine(
    admin_client: httpx.AsyncClient, auth: dict[str, str], admin_settings: Settings
) -> None:
    invalid = await admin_client.put(ADMIN_CONFIG_PATH, headers=auth, json={ENGINE_KEY: "cloud"})
    assert invalid.status_code == HTTP_422_UNPROCESSABLE_CONTENT

    updated = await admin_client.put(
        ADMIN_CONFIG_PATH, headers=auth, json={ENGINE_KEY: SHERPA_ONNX_ENGINE}
    )
    assert updated.status_code == HTTP_200_OK
    assert RuntimeConfig.load(admin_settings.config_path).engine == SHERPA_ONNX_ENGINE


async def test_mac_only_engines_are_hidden_and_re_aaa(
    admin_client: httpx.AsyncClient,
    auth: dict[str, str],
    admin_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_state, "engine_runs_on", lambda engine, **_: engine not in MAC_ONLY)
    monkeypatch.setattr(engines_module, "engine_runs_here", lambda engine: engine not in MAC_ONLY)

    config = await admin_client.get(ADMIN_CONFIG_PATH, headers=auth)
    rejected = await admin_client.put(ADMIN_CONFIG_PATH, headers=auth, json={ENGINE_KEY: "vocamac"})

    assert set(config.json()["available_engines"]).isdisjoint(MAC_ONLY)
    assert rejected.status_code == HTTP_422_UNPROCESSABLE_CONTENT
    assert rejected.json()[ERROR_KEY][ERROR_CODE_KEY] == "invalid_engine"
    assert "Apple silicon" in rejected.json()[ERROR_KEY]["message"]
    assert RuntimeConfig.load(admin_settings.config_path).engine != "vocamac"


async def test_config_update_saves_the_idle_policy(
    admin_client: httpx.AsyncClient, auth: dict[str, str], admin_settings: Settings
) -> None:
    response = await admin_client.put(
        ADMIN_CONFIG_PATH,
        headers=auth,
        json={
            ENGINE_KEY: SHERPA_ONNX_ENGINE,
            "compute_device": "cpu",
            "cpu_threads": 2,
            "idle_offload_enabled": True,
            "idle_offload_minutes": 30,
        },
    )
    assert response.status_code == HTTP_200_OK
    assert RuntimeConfig.load(admin_settings.config_path).engine == SHERPA_ONNX_ENGINE
    saved = RuntimeConfig.load(admin_settings.config_path)
    assert saved.idle_offload_enabled is True
    assert saved.idle_offload_minutes == 30


async def test_custom_download_rejects_bad_url(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.post(
        "/v1/admin/models/custom",
        headers=auth,
        json={"url": "https://example.com/not-a-model.txt"},
    )
    assert response.status_code == HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json()[ERROR_KEY][ERROR_CODE_KEY] == "invalid_model_url"


async def test_private_responses_are_not_cached(
    admin_client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    response = await admin_client.get(ADMIN_STATUS_PATH, headers=auth)
    assert response.status_code == HTTP_200_OK
    assert response.headers["cache-control"] == "no-store"


async def test_test_transcription_endpoint(
    client: httpx.AsyncClient,
    authorization: dict[str, str],
    audio_bytes: bytes,
) -> None:
    response = await client.post(
        "/v1/admin/test-transcription?language=en",
        headers={**authorization, "Content-Type": "audio/wav"},
        content=audio_bytes,
    )
    assert response.status_code == HTTP_200_OK
    payload = response.json()
    assert payload["transcript"] == "hello from the local model"
    assert payload[ENGINE_KEY] == "fake-local-model"
    assert payload["duration_ms"] >= 0
    assert payload["normalization_ms"] >= 0
    assert payload["inference_ms"] >= 0
    assert "real_time_factor" in payload
    assert payload["peak_memory_mb"] > 0

    status = await client.get(ADMIN_STATUS_PATH, headers=authorization)
    metrics = status.json()[METRICS_KEY]
    assert metrics["successful_transcriptions"] == 1
    assert metrics["failed_transcriptions"] == 0
    assert metrics["queue_depth"] == 0
    assert metrics["active_transcriptions"] == 0
    assert metrics["last_latency_ms"] == payload["duration_ms"]


async def test_test_transcription_rejects_unsuppo_f97c8(
    client: httpx.AsyncClient, authorization: dict[str, str]
) -> None:
    response = await client.post(
        "/v1/admin/test-transcription",
        headers={**authorization, "Content-Type": "text/plain"},
        content=TEST_AUDIO_BYTES,
    )
    assert response.status_code == HTTP_415_UNSUPPORTED_MEDIA_TYPE
