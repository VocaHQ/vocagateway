"""Downloading and removing voice models."""

from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends
from starlette import status

from app import errors, model_manager
from app.context import require_token
from app.routes.speech import SpeechDependency
from app.schemas import SpeechModelEntry, SpeechVoice
from app.speech.catalog import SPEECH_CATALOG, SpeechModel, speech_model
from app.speech.engine import runtime_available
from app.speech.manager import SpeechManager

router = APIRouter(dependencies=[Depends(require_token)])
# The archive and the files unpacked from it exist side by side for a moment.
DISK_HEADROOM = 2.5


@router.get("/v1/admin/speech/models", response_model=list[SpeechModelEntry])
async def speech_models(manager: SpeechDependency) -> list[SpeechModelEntry]:
    return [_entry(manager, model) for model in SPEECH_CATALOG]


@router.post("/v1/admin/speech/models/{model_id}/download", response_model=SpeechModelEntry)
async def download_speech_model(model_id: str, manager: SpeechDependency) -> SpeechModelEntry:
    model = _known(model_id)
    target = manager.models.models_dir
    target.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target).free < model.size_bytes * DISK_HEADROOM:
        raise errors.APIProblem(
            status.HTTP_507_INSUFFICIENT_STORAGE,
            "insufficient_disk_space",
            "There is not enough free disk space for this voice model.",
        )
    try:
        manager.models.start_download(model_id)
    except model_manager.DownloadInProgressError as error:
        raise _in_progress(error) from error
    return _entry(manager, model)


@router.delete("/v1/admin/speech/models/{model_id}", response_model=SpeechModelEntry)
async def delete_speech_model(model_id: str, manager: SpeechDependency) -> SpeechModelEntry:
    model = _known(model_id)
    if manager.busy:
        raise errors.APIProblem(
            status.HTTP_409_CONFLICT, "model_in_use", "This voice model is speaking. Try again."
        )
    try:
        manager.models.delete(model_id)
    except model_manager.DownloadInProgressError as error:
        raise _in_progress(error) from error
    manager.unload()
    return _entry(manager, model)


def _in_progress(error: Exception) -> errors.APIProblem:
    return errors.APIProblem(status.HTTP_409_CONFLICT, "download_in_progress", str(error))


def _known(model_id: str) -> SpeechModel:
    model = speech_model(model_id)
    if model is None:
        raise errors.APIProblem(
            status.HTTP_404_NOT_FOUND, "unknown_model", "That voice model is not in the catalog."
        )
    return model


def _entry(manager: SpeechManager, model: SpeechModel) -> SpeechModelEntry:
    transfer = manager.models.download_state(model.id)
    state = "not_installed"
    if transfer is not None and transfer.status == "downloading":
        state = "downloading"
    elif manager.models.installed_path(model.id) is not None:
        state = "installed"
    return SpeechModelEntry(
        id=model.id,
        label=model.label,
        description=model.description,
        size_bytes=model.size_bytes,
        languages=list(model.languages),
        voices=[SpeechVoice(id=voice.id, name=voice.label) for voice in model.voices],
        license_name=model.license_name,
        license_url=model.license_url,
        license_notice=model.license_notice,
        source_url=model.source_url,
        runtime_available=runtime_available(),
        state=state,
        downloaded_bytes=transfer.downloaded_bytes if transfer else None,
        total_bytes=transfer.total_bytes if transfer else None,
        error=transfer.error if transfer else None,
    )
