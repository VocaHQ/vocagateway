"""Model files that are published compressed and used unpacked."""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

COMPRESSED_SUFFIX = ".gz"


def unpacked_names(names: tuple[str, ...]) -> tuple[str, ...]:
    """What downloaded files are called once the compressed ones are unpacked."""
    return tuple(name.removesuffix(COMPRESSED_SUFFIX) for name in names)


def unpack_files(root: Path, names: tuple[str, ...]) -> None:
    """Replace each compressed file among *names* with its contents."""
    for name in names:
        if name.endswith(COMPRESSED_SUFFIX):
            compressed = root / name
            _unpack(compressed, root / name.removesuffix(COMPRESSED_SUFFIX))
            compressed.unlink()


def _unpack(compressed: Path, destination: Path) -> None:
    with gzip.open(compressed, "rb") as packed, destination.open("wb") as unpacked:
        shutil.copyfileobj(packed, unpacked)
