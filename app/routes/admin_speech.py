"""Downloading and removing voice models."""

from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends
from starlette import status

from app import errors, model_manager
from app.context import require_token
from app.routes.speech import SpeechDependency, list_voices, voice_entries
from app.schemas import (
    DefaultVoiceRequest,
    SpeechModelEntry,
    SpeechVoicesResponse,
)
from app.speech.catalog import SPEECH_CATALOG, SpeechModel, speech_model
from app.speech.choice import unknown_voice
from app.speech.manager import SpeechManager
from app.speech.runtimes import made_for_this_machine, runtime_problem

router = APIRouter(dependencies=[Depends(require_token)])
# The archive and the files unpacked from it exist side by side for a moment.
DISK_HEADROOM = 2.5


@router.get("/v1/admin/speech/models", response_model=list[SpeechModelEntry])
async def speech_models(manager: SpeechDependency) -> list[SpeechModelEntry]:
    return [_entry(manager, model) for model in SPEECH_CATALOG if made_for_this_machine(model)]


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


@router.post("/v1/admin/speech/models/{model_id}/cancel", response_model=SpeechModelEntry)
async def cancel_speech_download(model_id: str, manager: SpeechDependency) -> SpeechModelEntry:
    model = _known(model_id)
    if not manager.models.cancel_download(model_id):
        raise errors.APIProblem(
            status.HTTP_409_CONFLICT,
            "download_not_active",
            "This model is not currently downloading.",
        )
    return _entry(manager, model)


@router.put("/v1/admin/speech/voice", response_model=SpeechVoicesResponse)
async def choose_default_voice(
    body: DefaultVoiceRequest, manager: SpeechDependency
) -> SpeechVoicesResponse:
    model = manager.require_model(body.model)
    voice = model.voice(body.voice)
    if voice is None:
        raise unknown_voice([model])
    manager.choose_voice(model, voice)
    return await list_voices(manager)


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
    progress = None
    if transfer is not None and transfer.status == "downloading":
        state = "downloading"
        if transfer.total_bytes:
            progress = transfer.downloaded_bytes / transfer.total_bytes
    elif manager.models.installed_path(model.id) is not None:
        state = "installed"
    problem = runtime_problem(model)
    return SpeechModelEntry(
        id=model.id,
        label=model.label,
        description=model.description,
        size_bytes=model.size_bytes,
        languages=list(model.languages),
        voices=voice_entries(model),
        license_name=model.license_name,
        license_url=model.license_url,
        license_notice=model.license_notice,
        source_url=model.source_url,
        runtime_available=problem is None,
        runtime_problem=problem,
        default=model == manager.model(),
        state=state,
        progress=progress,
        downloaded_bytes=transfer.downloaded_bytes if transfer else None,
        total_bytes=transfer.total_bytes if transfer else None,
        error=transfer.error if transfer else None,
    )
