from __future__ import annotations

import asyncio
import dataclasses
import io
import sys
import tarfile
import threading
import time
from collections.abc import Iterator
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import request as urllib_request

import pytest

from app import model_manager
from app.catalog import (
    DEFAULT_CATALOG,
    RETIRED_CATALOG,
    CatalogModel,
    recommended_ids,
)
from app.system import SystemInfo

TINY_FILE_SIZE_BYTES = 11
TINY_FOLDER_SIZE_BYTES = 30
MOONSHINE_TEST_MODEL_SIZE_BYTES = 65_000_000
UNRELATED_REPOSITORY_FILE_SIZE_BYTES = 999
REQUIRED_REPOSITORY_FILE_SIZE_BYTES = 15
DOWNLOAD_POLL_INTERVAL_SECONDS = 0.01
SHA256_DIGEST_LENGTH = 64
SHA256_TOO_SHORT_LENGTH = 63
SHA256_TOO_LONG_LENGTH = 65
TAMPERED_WEIGHTS_SIZE_BYTES = 14
PINNED_CONFIG_SIZE_BYTES = 16
MINIMUM_PIN_COVERAGE = 35
INDIC_LANGUAGE_COUNT = 22
WHISPER_CPP_TINY_ID = "whisper.cpp:ggml-tiny.bin"
WHISPER_CPP_ENGINE = "whisper.cpp"
WHISPERKIT_TINY_ID = "whisperkit:openai_whisper-tiny"
WHISPERKIT_ENGINE = "whisperkit"
WHISPERKIT_TINY_KEY = "openai_whisper-tiny"
FASTER_WHISPER_TINY_ID = "faster-whisper:tiny.en"
MODEL_BINARY_NAME = "model.bin"
MOONSHINE_SPANISH_ID = "moonshine:es"
SPANISH_LANGUAGE_CODE = "es"
FAST_QUALITY = "Fast"
MODEL_METADATA_NAME = ".vocagateway-model.json"
SHERPA_ONNX_ENGINE = "sherpa-onnx"
SHERPA_MODEL_NAME = "model.int8.onnx"
TOKENS_FILE_NAME = "tokens.txt"
ENGLISH_LANGUAGE_CODE = "en"
ENGLISH_LANGUAGE = "English"
MODEL_RESPONSE = b"hello model"
MODELS_DIRECTORY_NAME = "models"
WHISPERKIT_ENCODER_DIRECTORY = "AudioEncoder.mlmodelc"
CONFIG_FILE_NAME = "config.json"
EMPTY_JSON_OBJECT = "{}"
COMPLETED_STATUS = "completed"
MIRROR_DIRECTORY_NAME = "mirror"
WHISPERKIT_MIRROR_PATH = "example/repo/resolve/main/openai_whisper-tiny"
HUGGINGFACE_BASE_URL_NAME = "HF_BASE_URL"
LIST_REPO_FOLDER_NAME = "_list_repo_folder"
MAIN_REVISION = "main"
CUSTOM_MODEL_NAME = "my-model.gguf"
CUSTOM_MODEL_ID = "custom:my-model.gguf"
SHA256_PADDING_CHARACTER = "a"
FAILED_STATUS = "failed"
REAL_BYTES = b"real-bytes"
DOWNLOAD_DESTINATION_NAME = "out.bin"
DOWNLOAD_STATE_MODEL_ID = "t"
COUNT_KEY = "count"


def _create_test_archive(source: Path, archive_root: str) -> None:
    response_body = source.parent / archive_root
    response_body.mkdir()
    (response_body / SHERPA_MODEL_NAME).write_bytes(b"onnx")
    (response_body / TOKENS_FILE_NAME).write_text("token")
    with tarfile.open(source, "w:bz2") as archive:
        archive.add(response_body, arcname=archive_root)


def _assert_download_completed(manager: model_manager.ModelManager, model_id: str) -> None:
    state = manager.download_state(model_id)
    assert state is not None and state.status == COMPLETED_STATUS


def _download_total_bytes(manager: model_manager.ModelManager, model_id: str) -> int:
    state = manager.download_state(model_id)
    assert state is not None
    return state.total_bytes or 0


def _write_invalid_archive(archive: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as file_handle:
        payload = b"onnx"
        metadata = tarfile.TarInfo("model-root/model.onnx")
        metadata.size = len(payload)
        file_handle.addfile(metadata, io.BytesIO(payload))
    archive.write_bytes(buffer.getvalue())


def _assert_pins_match_catalog(pins: dict[str, dict[str, object]]) -> None:
    catalog_ids = {model.id for model in DEFAULT_CATALOG}
    for model_id, record in pins.items():
        assert model_id in catalog_ids, f"pin for unknown model {model_id}"
        sha256 = record.get("sha256")
        if sha256 is not None:
            assert model_manager.normalize_sha256(sha256) == sha256
        for name, digest in record.get("file_digests", {}).items():
            assert model_manager.normalize_sha256(digest) == digest, f"{model_id}:{name}"
    expected_pins = {
        model.id
        for model in DEFAULT_CATALOG
        if model.huggingface_repo
        or (model.download_url and "huggingface.co/" in model.download_url)
    }
    missing = expected_pins - set(pins)
    assert not missing, (
        f"Hugging Face model pins are missing for {sorted(missing)}. "
        "Run: uv run scripts/harvest-model-pins.py"
    )
    for model in DEFAULT_CATALOG:
        record = pins.get(model.id, {})
        if model.huggingface_repo:
            assert record.get("revision"), f"{model.id} is missing its revision pin"
            assert record.get("file_digests"), f"{model.id} is missing its file digest pins"
        if model.download_url and "huggingface.co/" in model.download_url:
            assert record.get("revision"), f"{model.id} is missing its revision pin"
            assert record.get("sha256"), f"{model.id} is missing its SHA-256 pin"


def _write_huggingface_fixture(mirror: Path, repository: str) -> None:
    folder = mirror / repository / "resolve/main"
    folder.mkdir(parents=True)
    (folder / SHERPA_MODEL_NAME).write_bytes(b"onnx-bytes")
    (folder / TOKENS_FILE_NAME).write_text("token")
    (folder / "README.md").write_text("not needed")


TINY_FILE = CatalogModel(
    id=WHISPER_CPP_TINY_ID,
    engine=WHISPER_CPP_ENGINE,
    key="ggml-tiny.bin",
    label="Test Tiny",
    size_bytes=TINY_FILE_SIZE_BYTES,
    languages="Multilingual",
    quality="Fastest",
    minimum_ram_gb=4,
    download_url=None,  # filled by fixture
)

TINY_FOLDER = CatalogModel(
    id=WHISPERKIT_TINY_ID,
    engine=WHISPERKIT_ENGINE,
    key=WHISPERKIT_TINY_KEY,
    label="Test WhisperKit Tiny",
    size_bytes=TINY_FOLDER_SIZE_BYTES,
    languages="Multilingual",
    quality="Fastest",
    minimum_ram_gb=4,
    huggingface_repo="example/repo",
    huggingface_folder=WHISPERKIT_TINY_KEY,
)

TINY_CTRANSLATE = CatalogModel(
    id=FASTER_WHISPER_TINY_ID,
    engine="faster-whisper",
    key="tiny.en",
    label="Test faster-whisper Tiny EN",
    size_bytes=TINY_FOLDER_SIZE_BYTES,
    languages="English only",
    quality="Fastest",
    minimum_ram_gb=2,
    huggingface_repo="example/faster-repo",
    huggingface_folder="",
    marker_file=MODEL_BINARY_NAME,
)

MOONSHINE_SPANISH = CatalogModel(
    id=MOONSHINE_SPANISH_ID,
    engine="moonshine",
    key=SPANISH_LANGUAGE_CODE,
    label="Moonshine Spanish",
    size_bytes=MOONSHINE_TEST_MODEL_SIZE_BYTES,
    languages="Spanish only",
    quality=FAST_QUALITY,
    minimum_ram_gb=2,
    marker_file=MODEL_METADATA_NAME,
    language_code=SPANISH_LANGUAGE_CODE,
    model_arch=1,
)

SHERPA_TEST = CatalogModel(
    id="sherpa-onnx:test-int8",
    engine=SHERPA_ONNX_ENGINE,
    key="test-int8",
    label="Test sherpa model",
    size_bytes=TINY_FOLDER_SIZE_BYTES,
    languages="English only",
    quality=FAST_QUALITY,
    minimum_ram_gb=2,
    marker_file=MODEL_METADATA_NAME,
    archive_root="published-model",
    required_files=(SHERPA_MODEL_NAME, TOKENS_FILE_NAME),
    model_type="sense_voice",
    language_codes=(ENGLISH_LANGUAGE_CODE,),
)


def test_catalog_includes_standalone_handy_a94aa() -> None:
    entries = {model.key: model for model in DEFAULT_CATALOG}

    assert entries["whisper-medium-q4_1.bin"].engine == WHISPER_CPP_ENGINE
    assert entries["ggml-large-v3-q5_0.bin"].source == "Handy-compatible"
    assert entries["breeze-asr-q5_k.bin"].family == "Breeze ASR"


def test_distilled_faster_whisper_uses_publ_aa() -> None:
    entries = {model.id: model for model in DEFAULT_CATALOG}

    assert (
        entries["faster-whisper:distil-small.en"].huggingface_repo
        == "Systran/faster-distil-whisper-small.en"
    )


def test_catalog_includes_all_moonshine_lan_aaa() -> None:
    entries = {model.id: model for model in DEFAULT_CATALOG}

    assert {entry.language_code for entry in entries.values() if entry.engine == "moonshine"} == {
        "ar",
        "de",
        ENGLISH_LANGUAGE_CODE,
        SPANISH_LANGUAGE_CODE,
        "ja",
        "ko",
        "tl",
        "uk",
        "vi",
        "zh",
    }
    assert entries["moonshine:en"].model_arch == 5
    assert entries["moonshine:en-tiny-streaming"].supports_streaming is True
    retired = {model.id: model for model in RETIRED_CATALOG}
    assert retired[MOONSHINE_SPANISH_ID].supports_streaming is False
    assert retired[MOONSHINE_SPANISH_ID].commercial_use is False
    assert retired[MOONSHINE_SPANISH_ID].replacement_id == "moonshine:es-small-streaming"
    assert (
        entries["faster-whisper:distil-medium.en"].huggingface_repo
        == "Systran/faster-distil-whisper-medium.en"
    )
    assert entries["faster-whisper:distil-large-v3.5"].license_name == "MIT"


def test_retired_moonshine_installation_remains_manageable(tmp_path: Path) -> None:
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME)
    retired_model = next(model for model in RETIRED_CATALOG if model.id == MOONSHINE_SPANISH_ID)
    model_root = manager.model_path(retired_model)
    model_root.mkdir(parents=True)
    (model_root / MODEL_METADATA_NAME).write_text("{}", encoding="utf-8")

    installed = {model.id: model for model in manager.installed()}
    assert installed[MOONSHINE_SPANISH_ID].retired is True
    assert installed[MOONSHINE_SPANISH_ID].replacement_id == "moonshine:es-small-streaming"
    with pytest.raises(model_manager.UnknownModelError, match="retired"):
        manager.start_download(MOONSHINE_SPANISH_ID)
    assert manager.delete(MOONSHINE_SPANISH_ID) is True


def test_catalog_includes_portable_and_appl_aaaa() -> None:
    entries = {model.id: model for model in DEFAULT_CATALOG}

    sensevoice = entries["sherpa-onnx:sensevoice-small-int8"]
    assert sensevoice.required_files == (SHERPA_MODEL_NAME, TOKENS_FILE_NAME)
    assert sensevoice.language_codes == ("zh", "yue", ENGLISH_LANGUAGE_CODE, "ja", "ko")
    assert sensevoice.apple_silicon_only is False

    parakeet = entries["sherpa-onnx:parakeet-tdt-0.6b-v3-int8"]
    assert parakeet.model_type == "nemo_transducer"
    assert parakeet.license_name == "CC BY 4.0"

    mlx_turbo = entries["mlx-audio:whisper-large-v3-turbo-4bit"]
    assert mlx_turbo.apple_silicon_only is True
    assert mlx_turbo.marker_file == "model.safetensors"


def test_catalog_includes_gigaam_and_canary_aaaaa() -> None:
    entries = {model.id: model for model in DEFAULT_CATALOG}

    gigaam_ctc = entries["sherpa-onnx:gigaam-v3-ctc-russian-int8"]
    assert gigaam_ctc.archive_url is None
    assert (
        gigaam_ctc.huggingface_repo
        == "csukuangfj/sherpa-onnx-nemo-ctc-giga-am-v3-russian-2025-12-16"
    )
    assert gigaam_ctc.required_files == (SHERPA_MODEL_NAME, TOKENS_FILE_NAME)
    assert gigaam_ctc.model_type == "nemo_ctc"
    assert gigaam_ctc.language_codes == ("ru",)
    assert gigaam_ctc.license_name == "MIT"

    gigaam_rnnt = entries["sherpa-onnx:gigaam-v3-rnnt-russian-int8"]
    assert gigaam_rnnt.huggingface_repo == (
        "csukuangfj/sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16"
    )
    assert gigaam_rnnt.required_files == (
        "encoder.int8.onnx",
        "decoder.onnx",
        "joiner.onnx",
        TOKENS_FILE_NAME,
    )
    assert gigaam_rnnt.model_type == "nemo_transducer"
    assert gigaam_rnnt.license_name == "MIT"

    canary = entries["sherpa-onnx:canary-180m-flash-en-int8"]
    assert (
        canary.huggingface_repo == "csukuangfj/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8"
    )
    assert canary.required_files == ("encoder.int8.onnx", "decoder.int8.onnx", TOKENS_FILE_NAME)
    assert canary.model_type == "nemo_canary"
    assert canary.language_codes == (ENGLISH_LANGUAGE_CODE,)
    assert canary.license_name == "CC BY 4.0"

    streaming = entries["sherpa-onnx:streaming-zipformer-en-20m-int8"]
    assert (
        streaming.huggingface_repo == "csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    )
    assert streaming.required_files == (
        "encoder-epoch-99-avg-1.int8.onnx",
        "decoder-epoch-99-avg-1.int8.onnx",
        "joiner-epoch-99-avg-1.int8.onnx",
        TOKENS_FILE_NAME,
    )
    assert streaming.model_type == "streaming_zipformer"
    assert streaming.supports_streaming is True
    assert streaming.license_name == "Apache 2.0"


def test_catalog_includes_the_newer_sherpa_cff8b() -> None:
    entries = {model.id: model for model in DEFAULT_CATALOG}

    dolphin = entries["sherpa-onnx:dolphin-small-ctc-int8"]
    assert dolphin.model_type == "dolphin_ctc"
    assert dolphin.required_files == (SHERPA_MODEL_NAME, TOKENS_FILE_NAME)
    # One download for every South Asian language; IndicConformer is one each.
    assert {"hi", "bn", "ta", "ur"} <= set(dolphin.language_codes)
    assert entries["sherpa-onnx:dolphin-base-ctc-int8"].language_codes == dolphin.language_codes

    qwen3 = entries["sherpa-onnx:qwen3-asr-0.6b-int8"]
    assert qwen3.model_type == "qwen3_asr"
    assert "tokenizer/vocab.json" in qwen3.required_files
    assert TOKENS_FILE_NAME not in qwen3.required_files

    parakeet_v2 = entries["sherpa-onnx:parakeet-tdt-0.6b-v2-int8"]
    assert parakeet_v2.model_type == "nemo_transducer"
    assert parakeet_v2.language_codes == (ENGLISH_LANGUAGE_CODE,)


def test_catalog_includes_an_indicconformer_per_indian_language() -> None:
    models = [model for model in DEFAULT_CATALOG if model.family == "IndicConformer"]
    by_language = {model.language_codes: model for model in models}

    # All 22 scheduled languages of India, one model each.
    assert len(models) == len(by_language) == INDIC_LANGUAGE_COUNT
    assert {("hi",), ("ta",), ("bn",), ("ur",), ("mni",), ("sat",)} <= set(by_language)

    hindi = by_language[("hi",)]
    assert hindi.id == "sherpa-onnx:indicconformer-hi-ctc-int8"
    assert hindi.model_type == "nemo_ctc"
    assert hindi.license_name == "MIT"
    # It decodes one language, so there is nothing for it to detect or be told.
    assert hindi.detects_language_automatically is False
    assert hindi.requires_explicit_language is False
    for model in models:
        code = model.language_codes[0]
        weights = f"{code}/{SHERPA_MODEL_NAME}"
        # Per-language weights in a folder, one shared vocabulary at the root.
        assert model.required_files == (weights, TOKENS_FILE_NAME)
        # Every language's weights are a different file in the same repository,
        # so an unpinned one would be a download nothing checks.
        assert [name for name, _ in model.file_digests] == [weights]
        assert model.revision


def test_catalog_includes_the_newer_apple_s_ed423() -> None:
    entries = {model.id: model for model in DEFAULT_CATALOG}

    for model_id, repository in (
        ("mlx-audio:parakeet-tdt-0.6b-v2", "mlx-community/parakeet-tdt-0.6b-v2"),
        ("mlx-audio:qwen3-asr-0.6b-4bit", "mlx-community/Qwen3-ASR-0.6B-4bit"),
        ("mlx-audio:qwen3-asr-1.7b-4bit", "mlx-community/Qwen3-ASR-1.7B-4bit"),
        ("mlx-audio:granite-speech-4.1-2b-nar", "mlx-community/granite-speech-4.1-2b-nar-mlx-5bit"),
    ):
        model = entries[model_id]
        assert model.huggingface_repo == repository
        assert model.apple_silicon_only is True
        assert model.marker_file == "model.safetensors"
        assert model.huggingface_folder == ""


def test_catalog_includes_the_roman_hinglish_model() -> None:
    entries = {model.id: model for model in DEFAULT_CATALOG}
    model = entries["whisper.cpp:ggml-apex-hinglish-q5_0.bin"]

    assert model.download_url == (
        "https://huggingface.co/Marquestra/Whisper-Hindi2Hinglish-Apex-GGML/"
        "resolve/d1de3ff618856e5675c47d3158ca820506fb4d9e/ggml-apex-hinglish-q5_0.bin"
    )
    assert model.size_bytes == 574_041_195
    assert model.language_codes == ("hinglish_roman",)
    assert model.decoder_language_code == "hi"
    assert model.license_name == "Apache 2.0"
    assert model.sha256 == ("9d877151b15cec1feb9110cfbc0a3162cf377bcc0ab1935174226f461cf60f13")


def test_every_catalog_model_has_a_download_f979c() -> None:
    for model in DEFAULT_CATALOG:
        if model.engine == "moonshine":
            assert model.language_code, f"{model.id} needs a language for the Moonshine downloader"
            continue
        mechanism = (
            model.archive_url is not None
            or model.huggingface_repo is not None
            or model.download_url is not None
        )
        assert mechanism, f"{model.id} has no way to be downloaded"
        if model.archive_url is not None:
            assert model.archive_root, f"{model.id} has an archive_url but no archive_root"
        if model.engine == SHERPA_ONNX_ENGINE:
            assert model.required_files, f"{model.id} must name the files it needs"
            assert model.model_type, f"{model.id} must declare a model_type"


def test_sherpa_onnx_helper_requires_a_down_a() -> None:
    from app.catalog import _sherpa_onnx

    with pytest.raises(ValueError, match="archive_url/archive_root or huggingface_repo"):
        _sherpa_onnx(
            "broken",
            "Broken",
            1,
            ENGLISH_LANGUAGE,
            FAST_QUALITY,
            1,
            required_files=("model.onnx",),
            model_type="nemo_ctc",
            language_codes=(ENGLISH_LANGUAGE_CODE,),
            family="Broken",
            description="",
            license_name="MIT",
        )


@pytest.fixture
def tiny_file_model(tmp_path: Path) -> CatalogModel:
    source = tmp_path / "source.bin"
    source.write_bytes(MODEL_RESPONSE)
    return dataclasses.replace(TINY_FILE, download_url=source.as_uri())


@pytest.fixture
def manager(tmp_path: Path, tiny_file_model: CatalogModel) -> model_manager.ModelManager:
    return model_manager.ModelManager(
        tmp_path / MODELS_DIRECTORY_NAME, catalog=(tiny_file_model, TINY_FOLDER, TINY_CTRANSLATE)
    )


def test_installed_scans_both_engines(manager: model_manager.ModelManager) -> None:
    whisper_dir = manager.models_dir / WHISPER_CPP_ENGINE
    whisper_dir.mkdir(parents=True)
    (whisper_dir / "ggml-tiny.bin").write_bytes(b"abc")
    (whisper_dir / "strange.gguf").write_bytes(b"custom-bytes")
    kit_dir = manager.models_dir / WHISPERKIT_ENGINE / WHISPERKIT_TINY_KEY
    (kit_dir / WHISPERKIT_ENCODER_DIRECTORY / "weights").mkdir(parents=True)
    (kit_dir / CONFIG_FILE_NAME).write_text(EMPTY_JSON_OBJECT)
    (kit_dir / WHISPERKIT_ENCODER_DIRECTORY / "weights" / "weight.bin").write_bytes(b"xx")
    (manager.models_dir / WHISPERKIT_ENGINE / "incomplete").mkdir()

    installed = {model.id: model for model in manager.installed()}

    assert set(installed) == {
        WHISPER_CPP_TINY_ID,
        "custom:strange.gguf",
        WHISPERKIT_TINY_ID,
    }
    assert installed["custom:strange.gguf"].custom is True
    assert installed[WHISPERKIT_TINY_ID].size_bytes == 4


async def test_download_installs_single_file(manager: model_manager.ModelManager) -> None:
    state = manager.start_download(WHISPER_CPP_TINY_ID)
    assert state.status == "downloading"
    await asyncio.wait_for(_wait_finished(manager, WHISPER_CPP_TINY_ID), timeout=5)

    assert state.status == COMPLETED_STATUS
    assert state.downloaded_bytes == TINY_FILE_SIZE_BYTES
    installed = manager.installed_path(WHISPER_CPP_TINY_ID)
    assert installed is not None
    assert installed.read_bytes() == MODEL_RESPONSE


async def test_download_unknown_model_raises(manager: model_manager.ModelManager) -> None:
    with pytest.raises(model_manager.UnknownModelError):
        manager.start_download("whisper.cpp:nope.bin")


async def test_double_download_rejected(manager: model_manager.ModelManager) -> None:
    manager.start_download(WHISPER_CPP_TINY_ID)
    with pytest.raises(model_manager.DownloadInProgressError):
        manager.start_download(WHISPER_CPP_TINY_ID)
    await asyncio.wait_for(_wait_finished(manager, WHISPER_CPP_TINY_ID), timeout=5)


async def test_whisperkit_folder_download(
    manager: model_manager.ModelManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = tmp_path / MIRROR_DIRECTORY_NAME
    folder = mirror / WHISPERKIT_MIRROR_PATH
    (folder / WHISPERKIT_ENCODER_DIRECTORY).mkdir(parents=True)
    (folder / CONFIG_FILE_NAME).write_text(EMPTY_JSON_OBJECT)
    (folder / WHISPERKIT_ENCODER_DIRECTORY / "model.mil").write_text("mil")
    monkeypatch.setattr(model_manager, HUGGINGFACE_BASE_URL_NAME, mirror.as_uri())
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(CONFIG_FILE_NAME, 2),
            model_manager.RepoFile("AudioEncoder.mlmodelc/model.mil", 3),
        ],
    )

    state = manager.start_download(WHISPERKIT_TINY_ID)
    await asyncio.wait_for(_wait_finished(manager, WHISPERKIT_TINY_ID), timeout=5)

    assert state.status == COMPLETED_STATUS
    assert state.total_bytes == 5
    installed = manager.installed_path(WHISPERKIT_TINY_ID)
    assert installed is not None
    assert (installed / CONFIG_FILE_NAME).is_file()
    assert (installed / WHISPERKIT_ENCODER_DIRECTORY / "model.mil").is_file()
    assert not (manager.models_dir / WHISPERKIT_ENGINE / "openai_whisper-tiny.partial").exists()


async def test_root_huggingface_folder_download(
    manager: model_manager.ModelManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = tmp_path / MIRROR_DIRECTORY_NAME
    folder = mirror / "example/faster-repo/resolve/main"
    folder.mkdir(parents=True)
    (folder / CONFIG_FILE_NAME).write_text(EMPTY_JSON_OBJECT)
    (folder / MODEL_BINARY_NAME).write_bytes(b"model")
    monkeypatch.setattr(model_manager, HUGGINGFACE_BASE_URL_NAME, mirror.as_uri())
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(CONFIG_FILE_NAME, 2),
            model_manager.RepoFile(MODEL_BINARY_NAME, 5),
        ],
    )

    state = manager.start_download(FASTER_WHISPER_TINY_ID)
    await asyncio.wait_for(_wait_finished(manager, FASTER_WHISPER_TINY_ID), timeout=5)

    assert state.status == COMPLETED_STATUS
    installed = manager.installed_path(FASTER_WHISPER_TINY_ID)
    assert installed is not None
    assert (installed / MODEL_BINARY_NAME).read_bytes() == b"model"


async def test_folder_failure_waits_for_workers_before_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late worker must not recreate staging after another worker fails."""
    import threading

    slow_started = threading.Event()
    slow_finished = threading.Event()

    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(CONFIG_FILE_NAME, 2),
            model_manager.RepoFile("weights.bin", 7),
        ],
    )

    def fake_download(
        url: str,
        destination: Path,
        state: object,
        cancel: object,
        display_name: str,
        expected_sha256: str | None = None,
    ) -> str:
        if display_name == CONFIG_FILE_NAME:
            assert slow_started.wait(timeout=1)
            raise RuntimeError("simulated file failure")
        slow_started.set()
        time.sleep(0.05)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"weights")
        slow_finished.set()
        return _sha256(b"weights")

    monkeypatch.setattr(model_manager, "_download_file", fake_download)
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(TINY_FOLDER,))

    manager.start_download(TINY_FOLDER.id)
    await asyncio.wait_for(_wait_finished(manager, TINY_FOLDER.id), timeout=5)

    assert slow_finished.is_set()
    state = manager.download_state(TINY_FOLDER.id)
    assert state is not None and state.status == FAILED_STATUS
    assert "simulated file failure" in (state.error or "")
    assert manager.installed_path(TINY_FOLDER.id) is None
    assert not (manager.models_dir / WHISPERKIT_ENGINE / "openai_whisper-tiny.partial").exists()


async def test_folder_download_bounds_parallel_file_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large repositories must not burst one request per listed file."""
    import threading

    names = (CONFIG_FILE_NAME, *(f"weight-{index}.bin" for index in range(12)))
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(filename, 1) for filename in names
        ],
    )
    active = [0]
    maximum_active = [0]
    lock = threading.Lock()

    def fake_download(
        url: str,
        destination: Path,
        state: object,
        cancel: object,
        display_name: str,
        expected_sha256: str | None = None,
    ) -> str:
        with lock:
            active[0] += 1
            maximum_active[0] = max(maximum_active[0], active[0])
        time.sleep(0.02)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"x")
        with lock:
            active[0] -= 1
        return _sha256(b"x")

    monkeypatch.setattr(model_manager, "_download_file", fake_download)
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(TINY_FOLDER,))

    manager.start_download(TINY_FOLDER.id)
    await asyncio.wait_for(_wait_finished(manager, TINY_FOLDER.id), timeout=5)

    _assert_download_completed(manager, TINY_FOLDER.id)
    assert maximum_active[0] <= model_manager.MAX_PARALLEL_FILE_DOWNLOADS


async def test_moonshine_download_uses_catalog_la_aa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = model_manager.ModelManager(
        tmp_path / MODELS_DIRECTORY_NAME, catalog=(MOONSHINE_SPANISH,)
    )
    requested: dict[str, object] = {}

    def fake_download(language: str, model_arch: int, cache_root: Path) -> tuple[str, int]:
        requested.update(language=language, model_arch=model_arch)
        model_path = cache_root / "downloaded-model"
        model_path.mkdir()
        (model_path / "weights.bin").write_bytes(b"model")
        return str(model_path), model_arch

    monkeypatch.setattr(model_manager, "_download_moonshine_model", fake_download)

    state = manager.start_download(MOONSHINE_SPANISH_ID)
    await asyncio.wait_for(_wait_finished(manager, MOONSHINE_SPANISH_ID), timeout=5)

    assert state.status == COMPLETED_STATUS
    assert requested == {"language": SPANISH_LANGUAGE_CODE, "model_arch": 1}
    installed = manager.installed_path(MOONSHINE_SPANISH_ID)
    assert installed is not None
    metadata = (installed / MODEL_METADATA_NAME).read_text(encoding="utf-8")
    assert f'"model_id": "{MOONSHINE_SPANISH_ID}"' in metadata
    assert f'"language": "{SPANISH_LANGUAGE_CODE}"' in metadata


async def test_archive_download_extracts_validate_aaa(tmp_path: Path) -> None:
    source = tmp_path / "model.tar.bz2"
    _create_test_archive(source, "published-model")
    catalog_model = dataclasses.replace(SHERPA_TEST, archive_url=source.as_uri())
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(catalog_model,))

    manager.start_download(catalog_model.id)
    await asyncio.wait_for(_wait_finished(manager, catalog_model.id), timeout=5)

    _assert_download_completed(manager, catalog_model.id)
    installed = manager.installed_path(catalog_model.id)
    assert installed is not None
    assert (installed / SHERPA_MODEL_NAME).read_bytes() == b"onnx"
    metadata = (installed / MODEL_METADATA_NAME).read_text(encoding="utf-8")
    assert '"model_type": "sense_voice"' in metadata
    assert '"language_codes": [' in metadata
    assert not (manager.models_dir / SHERPA_ONNX_ENGINE / "test-int8.download").exists()


async def test_sherpa_huggingface_download_fetche_e896d(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog_model = dataclasses.replace(
        SHERPA_TEST,
        id="sherpa-onnx:gigaam-test",
        key="gigaam-test",
        archive_url=None,
        archive_root=None,
        huggingface_repo="example/gigaam-repo",
        required_files=(SHERPA_MODEL_NAME, TOKENS_FILE_NAME),
        model_type="nemo_ctc",
    )
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(catalog_model,))

    mirror = tmp_path / MIRROR_DIRECTORY_NAME
    _write_huggingface_fixture(mirror, "example/gigaam-repo")
    monkeypatch.setattr(model_manager, HUGGINGFACE_BASE_URL_NAME, mirror.as_uri())
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(SHERPA_MODEL_NAME, 10),
            model_manager.RepoFile(TOKENS_FILE_NAME, 5),
            model_manager.RepoFile("README.md", UNRELATED_REPOSITORY_FILE_SIZE_BYTES),
        ],
    )

    manager.start_download(catalog_model.id)
    await asyncio.wait_for(_wait_finished(manager, catalog_model.id), timeout=5)

    _assert_download_completed(manager, catalog_model.id)
    assert _download_total_bytes(manager, catalog_model.id) == REQUIRED_REPOSITORY_FILE_SIZE_BYTES
    installed = manager.installed_path(catalog_model.id)
    assert installed is not None
    assert (installed / SHERPA_MODEL_NAME).read_bytes() == b"onnx-bytes"
    assert not (installed / "README.md").exists()
    assert '"model_type": "nemo_ctc"' in (installed / MODEL_METADATA_NAME).read_text(
        encoding="utf-8"
    )
    assert not (manager.models_dir / SHERPA_ONNX_ENGINE / "gigaam-test.partial").exists()


async def test_sherpa_huggingface_download_keeps_a_nested_weights_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """IndicConformer keeps each language's weights in a folder of one shared repo."""
    nested = f"hi/{SHERPA_MODEL_NAME}"
    catalog_model = dataclasses.replace(
        SHERPA_TEST,
        id="sherpa-onnx:indic-test",
        key="indic-test",
        archive_url=None,
        archive_root=None,
        huggingface_repo="example/indic-repo",
        required_files=(nested, TOKENS_FILE_NAME),
        model_type="nemo_ctc",
    )
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(catalog_model,))

    mirror = tmp_path / MIRROR_DIRECTORY_NAME
    _write_huggingface_fixture(mirror, "example/indic-repo")
    folder = mirror / "example/indic-repo/resolve/main"
    for language in ("hi", "ta"):
        (folder / language).mkdir()
        (folder / language / SHERPA_MODEL_NAME).write_bytes(f"{language}-weights".encode())
    monkeypatch.setattr(model_manager, HUGGINGFACE_BASE_URL_NAME, mirror.as_uri())
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(nested, 10),
            model_manager.RepoFile(f"ta/{SHERPA_MODEL_NAME}", 10),
            model_manager.RepoFile(TOKENS_FILE_NAME, 5),
        ],
    )

    manager.start_download(catalog_model.id)
    await asyncio.wait_for(_wait_finished(manager, catalog_model.id), timeout=5)

    _assert_download_completed(manager, catalog_model.id)
    installed = manager.installed_path(catalog_model.id)
    assert installed is not None
    assert (installed / nested).read_bytes() == b"hi-weights"
    assert (installed / TOKENS_FILE_NAME).is_file()
    # The other languages in the repository are not this model's to fetch.
    assert not (installed / "ta").exists()
    assert not (installed / SHERPA_MODEL_NAME).exists()


def test_archive_extractor_rejects_parent_paths(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.tar.bz2"
    with tarfile.open(archive_path, "w:bz2") as archive:
        member = tarfile.TarInfo("../escaped.txt")
        payload = b"unsafe"
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    with pytest.raises(RuntimeError, match="unsafe path"):
        model_manager._safe_extract_archive(archive_path, tmp_path / "extract")

    assert not (tmp_path / "escaped.txt").exists()


async def test_custom_download_validates_url(manager: model_manager.ModelManager) -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        manager.start_custom_download("http://example.com/model.bin")
    with pytest.raises(ValueError, match=".bin or .gguf"):
        manager.start_custom_download("https://example.com/model.txt")


async def test_custom_download_and_delete(
    manager: model_manager.ModelManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / CUSTOM_MODEL_NAME
    source.write_bytes(b"custom")
    # file:// URLs stand in for HTTPS in tests; validation is covered separately.
    monkeypatch.setattr(model_manager, "_validate_custom_url", lambda url: CUSTOM_MODEL_NAME)
    state = manager.start_custom_download(source.as_uri())
    assert state.model_id == CUSTOM_MODEL_ID
    await asyncio.wait_for(_wait_finished(manager, CUSTOM_MODEL_ID), timeout=5)
    assert manager.installed_path(CUSTOM_MODEL_ID) is not None

    assert manager.delete(CUSTOM_MODEL_ID) is True
    assert manager.installed_path(CUSTOM_MODEL_ID) is None


async def test_delete_removes_folder(manager: model_manager.ModelManager) -> None:
    kit_dir = manager.models_dir / WHISPERKIT_ENGINE / WHISPERKIT_TINY_KEY
    kit_dir.mkdir(parents=True)
    (kit_dir / CONFIG_FILE_NAME).write_text(EMPTY_JSON_OBJECT)
    assert manager.delete(WHISPERKIT_TINY_ID) is True
    assert not kit_dir.exists()
    assert manager.delete(WHISPERKIT_TINY_ID) is False


async def _wait_finished(manager: model_manager.ModelManager, model_id: str) -> None:
    while True:
        state = manager.download_state(model_id)
        assert state is not None
        if state.status != "downloading":
            return
        await asyncio.sleep(DOWNLOAD_POLL_INTERVAL_SECONDS)


# --------------------------------------------------------------- integrity

HELLO_SHA256 = "3b96f0f0e0e34e6d1b8bfe4f8ac71bfad9d0f8dd15b4ae0b8b1e4f4c4a0ac0b1"
"""Deliberately wrong digest for `MODEL_RESPONSE`, used to force a rejection."""


def _sha256(payload) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def test_normalize_sha256_accepts_prefixed_c1c74() -> None:
    digest = _sha256(MODEL_RESPONSE)
    assert model_manager.normalize_sha256(f"  SHA256:{digest.upper()}  ") == digest


@pytest.mark.parametrize(
    "configured_value",
    [
        "",
        "nope",
        "abc123",
        "g" * SHA256_DIGEST_LENGTH,
        SHA256_PADDING_CHARACTER * SHA256_TOO_SHORT_LENGTH,
        SHA256_PADDING_CHARACTER * SHA256_TOO_LONG_LENGTH,
    ],
)
def test_normalize_sha256_rejects_malformed(configured_value) -> None:
    with pytest.raises(ValueError):
        model_manager.normalize_sha256(configured_value)


async def test_single_file_download_accepts_match_aaaa(
    tmp_path: Path, tiny_file_model: CatalogModel
) -> None:
    model = dataclasses.replace(tiny_file_model, sha256=_sha256(MODEL_RESPONSE))
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(model,))

    manager.start_download(model.id)
    await asyncio.wait_for(_wait_finished(manager, model.id), timeout=5)

    state = manager.download_state(model.id)
    assert state is not None and state.status == COMPLETED_STATUS
    installed = manager.installed_path(model.id)
    assert installed is not None and installed.read_bytes() == MODEL_RESPONSE


async def test_single_file_download_rejects_wrong_aaaaa(
    tmp_path: Path, tiny_file_model: CatalogModel
) -> None:
    model = dataclasses.replace(tiny_file_model, sha256=HELLO_SHA256)
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(model,))

    manager.start_download(model.id)
    await asyncio.wait_for(_wait_finished(manager, model.id), timeout=5)

    state = manager.download_state(model.id)
    assert state is not None
    assert state.status == FAILED_STATUS
    assert "SHA-256" in (state.error or "")
    # The whole point: a model that failed verification must not be installed,
    # and no partial file may survive for an engine to pick up later.
    assert manager.installed_path(model.id) is None
    assert not (manager.models_dir / WHISPER_CPP_ENGINE / "ggml-tiny.bin").exists()
    assert not (manager.models_dir / WHISPER_CPP_ENGINE / "ggml-tiny.bin.partial").exists()


async def test_folder_download_rejects_a_tampered_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A digest supplied by the repo listing is enforced during the transfer."""
    mirror = tmp_path / MIRROR_DIRECTORY_NAME
    folder = mirror / WHISPERKIT_MIRROR_PATH
    folder.mkdir(parents=True)
    (folder / CONFIG_FILE_NAME).write_text(EMPTY_JSON_OBJECT)
    (folder / "weights.bin").write_bytes(b"tampered-bytes")
    monkeypatch.setattr(model_manager, HUGGINGFACE_BASE_URL_NAME, mirror.as_uri())
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(CONFIG_FILE_NAME, 2, _sha256(EMPTY_JSON_OBJECT.encode())),
            model_manager.RepoFile(
                "weights.bin",
                TAMPERED_WEIGHTS_SIZE_BYTES,
                _sha256(b"the-bytes-we-expected"),
            ),
        ],
    )
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(TINY_FOLDER,))

    manager.start_download(TINY_FOLDER.id)
    await asyncio.wait_for(_wait_finished(manager, TINY_FOLDER.id), timeout=5)

    state = manager.download_state(TINY_FOLDER.id)
    assert state is not None and state.status == FAILED_STATUS
    assert manager.installed_path(TINY_FOLDER.id) is None
    assert not (manager.models_dir / WHISPERKIT_ENGINE / "openai_whisper-tiny.partial").exists()


async def test_catalog_digest_overrides_the_listi_cdadb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned digest must win over whatever the API reports.

    Otherwise a compromised upstream could serve altered bytes together with
    matching metadata and the verification would happily agree with itself.
    """
    mirror = tmp_path / MIRROR_DIRECTORY_NAME
    folder = mirror / WHISPERKIT_MIRROR_PATH
    folder.mkdir(parents=True)
    (folder / CONFIG_FILE_NAME).write_bytes(b"upstream-swapped")
    monkeypatch.setattr(model_manager, HUGGINGFACE_BASE_URL_NAME, mirror.as_uri())
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        # The listing vouches for the swapped bytes; the catalog does not.
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(
                CONFIG_FILE_NAME, PINNED_CONFIG_SIZE_BYTES, _sha256(b"upstream-swapped")
            )
        ],
    )
    model = dataclasses.replace(
        TINY_FOLDER, file_digests=((CONFIG_FILE_NAME, _sha256(b"the-reviewed-bytes")),)
    )
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(model,))

    manager.start_download(model.id)
    await asyncio.wait_for(_wait_finished(manager, model.id), timeout=5)

    state = manager.download_state(model.id)
    assert state is not None and state.status == FAILED_STATUS
    assert manager.installed_path(model.id) is None


async def test_custom_download_rejects_wrong_user_d7ea6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(b"custom-model-bytes")
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=())
    monkeypatch.setattr(model_manager, "_validate_custom_url", lambda url: CUSTOM_MODEL_NAME)

    manager.start_custom_download(source.as_uri(), HELLO_SHA256)
    await asyncio.wait_for(_wait_finished(manager, CUSTOM_MODEL_ID), timeout=5)

    state = manager.download_state(CUSTOM_MODEL_ID)
    assert state is not None and state.status == FAILED_STATUS
    assert not (manager.models_dir / WHISPER_CPP_ENGINE / CUSTOM_MODEL_NAME).exists()


async def test_custom_download_accepts_matching_u_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(b"custom-model-bytes")
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=())
    monkeypatch.setattr(model_manager, "_validate_custom_url", lambda url: CUSTOM_MODEL_NAME)

    manager.start_custom_download(source.as_uri(), _sha256(b"custom-model-bytes"))
    await asyncio.wait_for(_wait_finished(manager, CUSTOM_MODEL_ID), timeout=5)

    state = manager.download_state(CUSTOM_MODEL_ID)
    assert state is not None and state.status == COMPLETED_STATUS


def test_custom_download_rejects_malformed_b52d7(tmp_path: Path) -> None:
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=())
    with pytest.raises(ValueError):
        manager.start_custom_download("https://example.com/model.gguf", "not-a-digest")


async def test_archive_download_rejects_wrong_arc_a7516(tmp_path: Path) -> None:
    archive = tmp_path / "model.tar.bz2"
    _write_invalid_archive(archive)
    model = dataclasses.replace(
        SHERPA_TEST,
        archive_url=archive.as_uri(),
        archive_root="model-root",
        required_files=("model.onnx",),
        sha256=HELLO_SHA256,
    )
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(model,))

    manager.start_download(model.id)
    await asyncio.wait_for(_wait_finished(manager, model.id), timeout=5)

    state = manager.download_state(model.id)
    assert state is not None and state.status == FAILED_STATUS
    assert "SHA-256" in (state.error or "")
    assert manager.installed_path(model.id) is None


def test_pinned_catalog_revisions_reach_the_aa() -> None:
    """Pins must change the bytes actually fetched, not just be metadata."""
    from app.catalog import pin_download_url

    pinned = [model for model in DEFAULT_CATALOG if model.revision]
    assert pinned, "expected the shipped pin file to cover part of the catalog"
    for model in pinned:
        if model.download_url and "huggingface.co/" in model.download_url:
            assert "/resolve/main/" not in model.download_url
            assert f"/resolve/{model.revision}/" in model.download_url

    assert (
        pin_download_url("https://huggingface.co/o/r/resolve/main/f.bin", "abc123")
        == "https://huggingface.co/o/r/resolve/abc123/f.bin"
    )
    # Non-Hugging-Face URLs are left alone; they have no revision concept.
    assert pin_download_url("https://example.com/f.bin", "abc") == "https://example.com/f.bin"
    assert pin_download_url(None, "abc") is None


def test_shipped_pin_file_is_well_formed() -> None:
    from app.catalog import load_pins

    pins = load_pins()
    # A missing or emptied pin file degrades verification to a no-op without
    # any runtime error, so the floor is asserted here instead: losing pins in
    # packaging or a bad regeneration has to fail CI, not ship quietly.
    assert len(pins) >= MINIMUM_PIN_COVERAGE, f"pin coverage collapsed to {len(pins)} models"
    _assert_pins_match_catalog(pins)


def test_download_file_raises_and_removes_t_aaa(tmp_path: Path) -> None:
    """The low-level guarantee every other integrity test depends on."""
    import threading

    source = tmp_path / "source.bin"
    source.write_bytes(REAL_BYTES)
    destination = tmp_path / DOWNLOAD_DESTINATION_NAME
    state = model_manager.DownloadState(model_id=DOWNLOAD_STATE_MODEL_ID)

    with pytest.raises(model_manager.ModelIntegrityError) as caught:
        model_manager._download_file(
            source.as_uri(),
            destination,
            state,
            threading.Event(),
            DOWNLOAD_DESTINATION_NAME,
            HELLO_SHA256,
        )

    assert "failed SHA-256 verification" in str(caught.value)
    assert not destination.exists()

    # With no expectation supplied the digest is still returned, which is what
    # lets the folder path verify against a listing it fetched separately.
    digest = model_manager._download_file(
        source.as_uri(), destination, state, threading.Event(), DOWNLOAD_DESTINATION_NAME
    )
    assert digest == _sha256(REAL_BYTES)
    assert destination.read_bytes() == REAL_BYTES


def test_download_file_retries_transient_ne_aaaa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped connection is retried, not reported as a bad file."""
    import threading

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    payload = REAL_BYTES
    attempts = {COUNT_KEY: 0}

    class FakeResponse:
        def __init__(self, payload) -> None:
            self._buffer = io.BytesIO(payload)
            self.headers: dict[str, str] = {}

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

        def read(self, size: int) -> bytes:
            return self._buffer.read(size)

    def fake_urlopen(request: object, timeout: int = 60) -> FakeResponse:
        attempts[COUNT_KEY] += 1
        if attempts[COUNT_KEY] < 3:
            raise TimeoutError("simulated read timeout")
        return FakeResponse(payload)

    monkeypatch.setattr(urllib_request, "urlopen", fake_urlopen)

    destination = tmp_path / DOWNLOAD_DESTINATION_NAME
    state = model_manager.DownloadState(model_id=DOWNLOAD_STATE_MODEL_ID)

    digest = model_manager._download_file(
        "https://example.invalid/model.bin",
        destination,
        state,
        threading.Event(),
        DOWNLOAD_DESTINATION_NAME,
    )

    assert attempts[COUNT_KEY] == 3
    assert digest == _sha256(payload)
    assert destination.read_bytes() == payload
    assert state.downloaded_bytes == len(payload)


def test_download_file_retries_hash_mismatch_against_same_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient bad response may recover, but only against the same pin."""
    import threading

    attempts = {COUNT_KEY: 0}

    class FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._buffer = io.BytesIO(payload)
            self.headers = {"Content-Length": str(len(payload))}

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

        def read(self, size: int) -> bytes:
            return self._buffer.read(size)

    def fake_urlopen(request: object, timeout: int = 60) -> FakeResponse:
        attempts[COUNT_KEY] += 1
        payload = b"bad-bytes" if attempts[COUNT_KEY] < 3 else REAL_BYTES
        return FakeResponse(payload)

    monkeypatch.setattr(urllib_request, "urlopen", fake_urlopen)
    destination = tmp_path / DOWNLOAD_DESTINATION_NAME
    state = model_manager.DownloadState(model_id=DOWNLOAD_STATE_MODEL_ID)

    digest = model_manager._download_file(
        "https://example.invalid/model.bin",
        destination,
        state,
        threading.Event(),
        DOWNLOAD_DESTINATION_NAME,
        _sha256(REAL_BYTES),
    )

    assert attempts[COUNT_KEY] == 3
    assert digest == _sha256(REAL_BYTES)
    assert destination.read_bytes() == REAL_BYTES
    assert state.downloaded_bytes == len(REAL_BYTES)


def test_download_file_rejects_persistent_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retries never weaken the pin or leave rejected bytes behind."""
    import threading

    attempts = {COUNT_KEY: 0}
    source = tmp_path / "source.bin"
    source.write_bytes(REAL_BYTES)
    destination = tmp_path / DOWNLOAD_DESTINATION_NAME
    state = model_manager.DownloadState(model_id=DOWNLOAD_STATE_MODEL_ID)

    original_urlopen = urllib_request.urlopen

    def counted_urlopen(request: object, timeout: int = 60):
        attempts[COUNT_KEY] += 1
        return original_urlopen(request, timeout=timeout)

    monkeypatch.setattr(urllib_request, "urlopen", counted_urlopen)
    with pytest.raises(model_manager.ModelIntegrityError):
        model_manager._download_file(
            source.as_uri(),
            destination,
            state,
            threading.Event(),
            DOWNLOAD_DESTINATION_NAME,
            HELLO_SHA256,
        )

    assert attempts[COUNT_KEY] == 3
    assert state.downloaded_bytes == 0
    assert not destination.exists()


def test_download_file_retries_a_silent_short_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EOF before Content-Length is a retryable transfer, not a valid file."""
    import threading

    attempts = {COUNT_KEY: 0}

    class FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._buffer = io.BytesIO(payload)
            self.headers = {"Content-Length": str(len(REAL_BYTES))}

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

        def read(self, size: int) -> bytes:
            return self._buffer.read(size)

    def fake_urlopen(request: object, timeout: int = 60) -> FakeResponse:
        attempts[COUNT_KEY] += 1
        payload = REAL_BYTES[:3] if attempts[COUNT_KEY] == 1 else REAL_BYTES
        return FakeResponse(payload)

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(urllib_request, "urlopen", fake_urlopen)
    destination = tmp_path / DOWNLOAD_DESTINATION_NAME
    state = model_manager.DownloadState(model_id=DOWNLOAD_STATE_MODEL_ID)

    digest = model_manager._download_file(
        "https://example.invalid/model.bin",
        destination,
        state,
        threading.Event(),
        DOWNLOAD_DESTINATION_NAME,
    )

    assert attempts[COUNT_KEY] == 2
    assert digest == _sha256(REAL_BYTES)
    assert destination.read_bytes() == REAL_BYTES
    assert state.downloaded_bytes == len(REAL_BYTES)


@pytest.mark.parametrize(
    "relative",
    [
        "/etc/authorized_keys",  # absolute: `Path("/a") / "/etc/x"` is `/etc/x`
        "../../escape.bin",
        "nested/../../escape.bin",
        "\\windows\\path",
        "",
        ".",  # names the model directory itself, not a file in it
    ],
)
def test_unsafe_listing_paths_are_rejected(relative: str) -> None:
    assert not model_manager.is_safe_relative_path(relative)


@pytest.mark.parametrize(
    "relative",
    [
        MODEL_BINARY_NAME,
        "tokenizer/vocab.json",
        "a/b/c.onnx",
        "a//b",  # POSIX collapses the empty segment; equivalent to a/b
        "a/./b",
    ],
)
def test_ordinary_listing_paths_are_accepted(relative: str) -> None:
    assert model_manager.is_safe_relative_path(relative)


async def test_folder_download_refuses_a_listing_aaaaa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repo listing must not be able to place files outside the model dir."""
    mirror = tmp_path / MIRROR_DIRECTORY_NAME
    folder = mirror / WHISPERKIT_MIRROR_PATH
    folder.mkdir(parents=True)
    (folder / CONFIG_FILE_NAME).write_text(EMPTY_JSON_OBJECT)
    monkeypatch.setattr(model_manager, HUGGINGFACE_BASE_URL_NAME, mirror.as_uri())
    monkeypatch.setattr(
        model_manager,
        LIST_REPO_FOLDER_NAME,
        lambda repo, name, revision=MAIN_REVISION: [
            model_manager.RepoFile(CONFIG_FILE_NAME, 2),
            model_manager.RepoFile("../../../../escaped.bin", 4),
        ],
    )
    manager = model_manager.ModelManager(tmp_path / MODELS_DIRECTORY_NAME, catalog=(TINY_FOLDER,))

    manager.start_download(TINY_FOLDER.id)
    await asyncio.wait_for(_wait_finished(manager, TINY_FOLDER.id), timeout=5)

    state = manager.download_state(TINY_FOLDER.id)
    assert state is not None and state.status == FAILED_STATUS
    assert "unsafe path" in (state.error or "")
    assert not (tmp_path / "escaped.bin").exists()
    assert not (tmp_path / MODELS_DIRECTORY_NAME / "escaped.bin").exists()


def test_pagination_only_follows_the_same_origin() -> None:
    """A compromised host must not be able to walk the pager off-origin."""
    origin = "https://huggingface.co/api/models/o/r/tree/main?recursive=true"
    assert model_manager._same_origin("https://huggingface.co/api/models/o/r?page=2", origin)
    for hostile in (
        "https://evil.example.com/api/models/o/r?page=2",
        "http://huggingface.co/api/models/o/r?page=2",  # downgraded scheme
        "file:///etc/passwd",
        "/api/models/o/r?page=2",  # scheme-relative, no origin of its own
    ):
        assert not model_manager._same_origin(hostile, origin), hostile


def test_generated_model_docs_match_the_catalog() -> None:
    """docs/models.md is generated; a catalog change must regenerate it.

    Without this the reference silently rots the moment a model is added,
    which is worse than not shipping one.
    """
    import subprocess

    root = Path(__file__).resolve().parent.parent
    operation_result = subprocess.run(
        [sys.executable, str(root / "scripts" / "generate_model_docs.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert operation_result.returncode == 0, (
        f"{operation_result.stdout}{operation_result.stderr}\n"
        "Run: uv run scripts/generate_model_docs.py"
    )


def test_installed_path_agrees_with_the_full_scan(manager: model_manager.ModelManager) -> None:
    """The cheap lookup must not disagree with the listing it short-circuits.

    `installed_path` resolves one model from the catalog index instead of
    sizing every install, so the two have to stay in step for catalog models,
    custom files, and models that are simply not there.
    """
    whisper_dir = manager.models_dir / WHISPER_CPP_ENGINE
    whisper_dir.mkdir(parents=True)
    (whisper_dir / "ggml-tiny.bin").write_bytes(b"abc")
    (whisper_dir / "strange.gguf").write_bytes(b"custom-bytes")
    kit_dir = manager.models_dir / WHISPERKIT_ENGINE / WHISPERKIT_TINY_KEY
    kit_dir.mkdir(parents=True)
    (kit_dir / CONFIG_FILE_NAME).write_text(EMPTY_JSON_OBJECT)

    scanned = {model.id: model.path for model in manager.installed()}

    for model_id, path in scanned.items():
        assert manager.installed_path(model_id) == path
    assert manager.installed_path("whisper.cpp:absent.bin") is None
    assert manager.installed_path("custom:never-downloaded.bin") is None

    # A half-extracted WhisperKit folder has no config.json, so neither the
    # scan nor the lookup may call it installed.
    (manager.models_dir / WHISPERKIT_ENGINE / "incomplete").mkdir()
    assert "custom:incomplete" not in {model.id for model in manager.installed()}
    assert manager.installed_path("custom:incomplete") is None


def test_whisper_cpp_tiers_beaten_by_turbo_are_retired() -> None:
    """Medium and non-turbo Large v3 cost more than Turbo and score no better.

    Retiring them keeps existing installations manageable — they still appear,
    with a replacement — while removing them from what the WebUI offers.
    """
    retired = {model.id: model for model in RETIRED_CATALOG}
    active = {model.id for model in DEFAULT_CATALOG}
    superseded = {
        "whisper.cpp:ggml-medium.bin",
        "whisper.cpp:ggml-medium.en.bin",
        "whisper.cpp:ggml-large-v3.bin",
    }

    assert superseded <= set(retired)
    assert not superseded & active
    for model_id in superseded:
        replacement = retired[model_id].replacement_id
        assert replacement in active
        assert retired[model_id].retirement_reason


def test_the_catalog_offers_a_whisper_tier_a_cpu_host_can_actually_run() -> None:
    """Large v3 Turbo keeps Whisper's encoder and drops 28 decoder layers.

    Without it the fastest multilingual Whisper a CPU-only host could pick was
    `small`; `large-v3` decodes far too slowly to dictate against.
    """
    entries = {model.id: model for model in DEFAULT_CATALOG}
    turbo = entries["faster-whisper:large-v3-turbo"]

    assert turbo.huggingface_repo == "deepdml/faster-whisper-large-v3-turbo-ct2"
    assert turbo.size_bytes < entries["faster-whisper:large-v3"].size_bytes
    assert turbo.minimum_ram_gb < entries["faster-whisper:large-v3"].minimum_ram_gb


def _system_info(*, ram_gb: float, is_apple_silicon: bool) -> SystemInfo:
    return SystemInfo(
        os_name="Darwin" if is_apple_silicon else "Linux",
        os_version="",
        arch="arm64" if is_apple_silicon else "x86_64",
        chip="",
        ram_gb=ram_gb,
        is_apple_silicon=is_apple_silicon,
        ffmpeg_path=None,
        whisper_cpp_path=None,
        llama_server_path=None,
        whisperkit_cli_path=None,
        handy_installed=False,
        vocamac_installed=False,
        logical_cpus=8,
        effective_cpus=8.0,
        containerized=False,
        accelerators=(),
        cpu_features=(),
    )


@pytest.mark.parametrize("ram_gb", [4.0, 8.0, 16.0, 64.0])
@pytest.mark.parametrize("apple", [True, False])
def test_no_recommendation_points_at_a_retired_model(ram_gb: float, apple: bool) -> None:
    """A recommendation for a model the WebUI refuses to download is a dead end."""
    active = {model.id for model in DEFAULT_CATALOG}
    system_info = _system_info(ram_gb=ram_gb, is_apple_silicon=apple)

    assert recommended_ids(system_info) <= active


def test_quantized_variants_are_kept_only_where_they_earn_their_size() -> None:
    """Argmax evaluates both WhisperKit Large v3 builds on the same LibriSpeech run.

    The compressed build costs 0.08 WER points (2.49% against 2.40%) and saves
    984 MB, so only one of the pair belongs in the catalog. The compressed Small
    build survives separately because it serves a smaller footprint, not the
    same one.
    """
    active = {model.id for model in DEFAULT_CATALOG}
    retired = {model.id for model in RETIRED_CATALOG}

    assert "whisperkit:openai_whisper-large-v3-v20240930_626MB" in active
    assert "whisperkit:openai_whisper-small_216MB" in active
    assert "whisperkit:openai_whisper-large-v3-v20240930_turbo" in retired
    assert "whisperkit:openai_whisper-small" in retired


def test_the_english_only_builds_are_not_treated_as_duplicates() -> None:
    """`.en` variants are separately trained weights, not a second quantization.

    They measure better on English than the multilingual build of the same size
    (3.56% against 3.95% WER for WhisperKit Small), so both stay.
    """
    active = {model.id for model in DEFAULT_CATALOG}

    # Tiny and Base were dropped: Moonshine and the 20M zipformer beat them at
    # the same size, so the pairing now starts at Small.
    for key in ("small", "medium"):
        assert f"faster-whisper:{key}" in active
        assert f"faster-whisper:{key}.en" in active


def test_no_turbo_build_claims_to_be_the_most_accurate() -> None:
    """Turbo trades accuracy for speed, and the picker must not say otherwise.

    The Open ASR Leaderboard puts Whisper Large v3 Turbo at 6.36 average WER
    against full Large v3's 5.78, and the catalog offers both — plus the Q5
    build of the full weights. Letting Turbo wear the top accuracy label sends
    people to the least accurate of the three.
    """
    for model in DEFAULT_CATALOG:
        if "turbo" in model.key.lower():
            assert model.quality != "Most accurate", model.id


@pytest.mark.parametrize("missing", [False, True])
async def test_hf_manifest_downloads_only_runtime_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    model = CatalogModel(
        id="mlx-audio:manifest",
        engine="mlx-audio",
        key="manifest",
        label="Test",
        size_bytes=5,
        languages="Hindi",
        quality="Test",
        minimum_ram_gb=1,
        huggingface_repo="test/model",
        huggingface_folder="",
        marker_file="model.safetensors",
        required_files=("model.safetensors", "config.json"),
        revision="a" * 40,
    )
    files = [
        model_manager.RepoFile("model.safetensors", 4),
        model_manager.RepoFile("predictions.jsonl", 999),
    ]
    if not missing:
        files.append(model_manager.RepoFile("config.json", 1))
    monkeypatch.setattr(model_manager, "_list_repo_folder", lambda *args: files)
    fetched = []

    def download(url, destination, *args):
        fetched.append(destination.name)
        destination.write_bytes(b"x")

    monkeypatch.setattr(model_manager, "_download_file", download)
    manager = model_manager.ModelManager(tmp_path, catalog=(model,))
    state = manager.start_download(model.id)
    await manager._downloads[model.id].task
    if missing:
        assert state.status == "failed"
        assert manager.installed_path(model.id) is None
        assert not fetched
    else:
        assert state.status == "completed"
        assert set(fetched) == {"model.safetensors", "config.json"}
        assert state.total_bytes == 5


class DroppingServer(BaseHTTPRequestHandler):
    """Sends at most a part of the file on each connection, then hangs up."""

    file_bytes = bytes(range(250)) * 4000
    part = 300_000
    resumes = True
    asked: list[str | None] = []

    def do_GET(self) -> None:  # noqa: N802
        wanted = self.headers.get("Range")
        self.asked.append(wanted)
        start = int(wanted[len("bytes=") : -1]) if wanted and self.resumes else 0
        rest = self.file_bytes[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(rest)))
        if start:
            total = len(self.file_bytes)
            self.send_header("Content-Range", f"bytes {start}-{total}/{total}")
        self.end_headers()
        self.wfile.write(rest[: self.part])

    def log_message(self, *_args: object) -> None:
        """Stay quiet."""


@pytest.fixture
def dropping_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(DroppingServer, "asked", [])
    server = ThreadingHTTPServer(("127.0.0.1", 0), DroppingServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/model"
    server.shutdown()
    server.server_close()


def fetch_dropped(url: str, target: Path, digest: str | None) -> model_manager.DownloadState:
    state = model_manager.DownloadState(model_id=DOWNLOAD_STATE_MODEL_ID)
    model_manager._download_file(url, target, state, threading.Event(), "model", digest)
    return state


def test_a_dropped_download_goes_on_where_it_stopped(dropping_server: str, tmp_path: Path) -> None:
    target = tmp_path / "model"
    state = fetch_dropped(dropping_server, target, _sha256(DroppingServer.file_bytes))
    assert target.read_bytes() == DroppingServer.file_bytes
    assert state.downloaded_bytes == state.total_bytes == len(DroppingServer.file_bytes)
    # Four connections: more drops than the usual number of attempts allows.
    assert DroppingServer.asked == [None, "bytes=300000-", "bytes=600000-", "bytes=900000-"]


def test_a_download_without_a_digest_starts_again(dropping_server: str, tmp_path: Path) -> None:
    with pytest.raises(IncompleteRead):
        fetch_dropped(dropping_server, tmp_path / "model", None)
    assert DroppingServer.asked == [None, None, None]


def test_a_server_that_cannot_resume_sends_the_file_again(
    dropping_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(DroppingServer, "resumes", False)
    monkeypatch.setattr(DroppingServer, "part", len(DroppingServer.file_bytes))
    original = DroppingServer.do_GET

    def first_is_short(handler: DroppingServer) -> None:
        handler.part = len(handler.file_bytes) if handler.asked else 300_000
        original(handler)

    monkeypatch.setattr(DroppingServer, "do_GET", first_is_short)
    target = tmp_path / "model"
    state = fetch_dropped(dropping_server, target, _sha256(DroppingServer.file_bytes))
    assert target.read_bytes() == DroppingServer.file_bytes
    assert state.downloaded_bytes == len(DroppingServer.file_bytes)
    assert DroppingServer.asked == [None, "bytes=300000-"]
