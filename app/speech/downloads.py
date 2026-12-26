"""Downloads voice models, including those made of files from several places."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from pathlib import Path

from app.catalog import CatalogModel
from app.model_manager import (
    COMPLETED_STATUS,
    PARTIAL_DIRECTORY_SUFFIX,
    DownloadCancelled,
    ModelManager,
    _download_file,
    _DownloadBatch,
    _DownloadHandle,
    _remove_tree,
)


class SpeechModelManager(ModelManager):
    async def _run_catalog_download(
        self, model: CatalogModel, download_handle: _DownloadHandle
    ) -> None:
        if not model.file_urls:
            await super()._run_catalog_download(model, download_handle)
            return
        final_dir = self.model_path(model)
        partial_dir = final_dir.with_name(final_dir.name + PARTIAL_DIRECTORY_SUFFIX)
        _remove_tree(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        try:
            await _fetch_all(model, partial_dir, download_handle)
        except BaseException:
            _remove_tree(partial_dir)
            raise
        _remove_tree(final_dir)
        partial_dir.replace(final_dir)
        download_handle.state.status = COMPLETED_STATUS


async def _fetch_all(
    model: CatalogModel, directory: Path, download_handle: _DownloadHandle
) -> None:
    download_handle.state.total_bytes = model.size_bytes
    digests = dict(model.file_digests)
    downloads = tuple(
        partial(_fetch, url, directory / name, download_handle, digests[name])
        for name, url in model.file_urls
    )
    await _DownloadBatch(downloads, download_handle).run()
    if download_handle.cancel.is_set():
        raise DownloadCancelled
    # Written last: its presence is what marks the model as installed.
    (directory / str(model.marker_file)).write_text(json.dumps(digests), encoding="utf-8")


async def _fetch(url: str, target: Path, download_handle: _DownloadHandle, digest: str) -> None:
    if download_handle.cancel.is_set():
        raise DownloadCancelled
    await asyncio.to_thread(
        _download_file,
        url,
        target,
        download_handle.state,
        download_handle.cancel,
        target.name,
        digest,
    )
