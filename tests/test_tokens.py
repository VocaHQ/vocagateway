from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.tokens import API_KEY_PREFIX, API_KIND, DEVICE_KIND, TokenStore

DEVICE_TOKENS_FILE_NAME = "device_tokens.json"


def test_create_returns_plaintext_once_and_f107e(tmp_path: Path) -> None:
    store = TokenStore(tmp_path / DEVICE_TOKENS_FILE_NAME)
    record, plaintext = store.create("Kanishk's iPhone")
    assert record.label == "Kanishk's iPhone"
    assert store.matches(plaintext) is True
    assert store.matches("wrong-token") is False
    assert store.matches("") is False
    # The plaintext is never persisted, only its hash.
    assert plaintext not in (tmp_path / DEVICE_TOKENS_FILE_NAME).read_text(encoding="utf-8")


def test_revoke_removes_a_token(tmp_path: Path) -> None:
    store = TokenStore(tmp_path / DEVICE_TOKENS_FILE_NAME)
    record, plaintext = store.create("Pixel 6a")
    assert store.matches(plaintext) is True
    assert store.revoke(record.id) is True
    assert store.matches(plaintext) is False
    assert store.revoke(record.id) is False


def test_revoke_unknown_id_returns_false(tmp_path: Path) -> None:
    store = TokenStore(tmp_path / DEVICE_TOKENS_FILE_NAME)
    assert store.revoke("does-not-exist") is False


def test_tokens_persist_across_store_instances(tmp_path: Path) -> None:
    path = tmp_path / DEVICE_TOKENS_FILE_NAME
    first = TokenStore(path)
    _, plaintext = first.create("Work laptop")

    second = TokenStore(path)
    assert len(second.all()) == 1
    assert second.matches(plaintext) is True


def test_missing_or_corrupt_file_yields_emp_aa(tmp_path: Path) -> None:
    missing = TokenStore(tmp_path / "does-not-exist.json")
    assert missing.all() == []

    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("not json", encoding="utf-8")
    corrupt = TokenStore(corrupt_path)
    assert corrupt.all() == []


def test_blank_label_defaults_to_unnamed_device(tmp_path: Path) -> None:
    store = TokenStore(tmp_path / DEVICE_TOKENS_FILE_NAME)
    record, _ = store.create("   ")
    assert record.label == "Unnamed device"


def test_cached_plaintext_available_after_c_f4371(tmp_path: Path) -> None:
    store = TokenStore(tmp_path / DEVICE_TOKENS_FILE_NAME)
    record, plaintext = store.create("iPad")
    assert store.cached_plaintext(record.id) == plaintext

    store.revoke(record.id)
    assert store.cached_plaintext(record.id) is None


def test_cache_does_not_survive_a_fresh_sto_aaa(tmp_path: Path) -> None:
    path = tmp_path / DEVICE_TOKENS_FILE_NAME
    first = TokenStore(path)
    record, _ = first.create("Old laptop")

    second = TokenStore(path)
    assert second.cached_plaintext(record.id) is None


def test_an_api_key_stays_one_after_rotation_and_restart(tmp_path: Path) -> None:
    path = tmp_path / DEVICE_TOKENS_FILE_NAME
    store = TokenStore(path)
    record, first = store.create("Script", API_KIND)
    rotated = store.rotate(record.id)
    assert rotated is not None
    assert first.startswith(API_KEY_PREFIX)
    assert rotated[1].startswith(API_KEY_PREFIX)
    found = TokenStore(path).find(rotated[1])
    assert found is not None
    assert found.kind == API_KIND


def test_only_a_missing_kind_means_a_device(tmp_path: Path) -> None:
    path = tmp_path / DEVICE_TOKENS_FILE_NAME
    TokenStore(path).create("Phone")
    entry = json.loads(path.read_text(encoding="utf-8"))[0]
    entry.pop("kind")
    path.write_text(json.dumps([entry, {**entry, "kind": "admin"}]), encoding="utf-8")
    assert [token.kind for token in TokenStore(path).all()] == [DEVICE_KIND, API_KIND]


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        ({}, {"transcribe"}),
        ({"permissions": ["speak", "manage", "future"]}, {"speak"}),
        ({"permissions": "speak"}, set()),
    ],
)
def test_a_saved_key_never_gains_permissions(
    tmp_path: Path, saved: dict[str, object], expected: set[str]
) -> None:
    path = tmp_path / "tokens.json"
    _, secret = TokenStore(path).create("Script", "api")
    entry = json.loads(path.read_text())[0]
    entry.pop("permissions")
    path.write_text(json.dumps([entry | saved]))
    found = TokenStore(path).find(secret)
    assert found is not None
    assert found.permissions == expected
