#!/usr/bin/env python3
"""Build the tinyasr shared library that the TinyASR engine loads.

Upstream publishes sources and no binaries. This fetches them at the commit
below, which git checks against its hash, and builds them with cargo. It needs
git and Rust (https://rustup.rs); the library itself has no dependencies.

The crate on crates.io is not used: it is an older version that cannot read the
models the catalog downloads. When the commit here changes, check that
`REQUIRED_VERSION` in app/models/tinyasr_native.py and the pinned models still
go with it.

Usage:
    python3 scripts/build_tinyasr.py                  # where the gateway looks
    python3 scripts/build_tinyasr.py --output ./lib   # somewhere else
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = "https://github.com/dkaraush/tinyasr"
COMMIT = "82df8aaa266baacd80f54f80459028dd24e55b31"
# The repository carries 1.4 GB of models, which the gateway downloads itself.
SOURCES = ("/Cargo.toml", "/LICENSE", "/README.md", "/src/")
LIBRARY_NAMES = {"darwin": "libtinyasr.dylib", "win32": "tinyasr.dll"}
LIBRARY_NAME = LIBRARY_NAMES.get(sys.platform, "libtinyasr.so")


def default_output() -> Path:
    """The `lib` folder in the gateway's data directory."""
    data_home = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    data_dir = os.environ.get("VOCAGATEWAY_DATA_DIR") or f"{data_home}/vocagateway"
    return Path(data_dir).expanduser() / "lib"


def run(*command: str, cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def fetch(checkout: Path) -> None:
    run("git", "init", "--quiet", cwd=checkout)
    run("git", "remote", "add", "origin", REPOSITORY, cwd=checkout)
    run("git", "sparse-checkout", "set", "--no-cone", *SOURCES, cwd=checkout)
    run(
        *("git", "fetch", "--quiet", "--depth", "1", "--filter=blob:none"),
        *("origin", COMMIT),
        cwd=checkout,
    )
    run("git", "checkout", "--quiet", "FETCH_HEAD", cwd=checkout)


def build(checkout: Path) -> Path:
    run(
        *("cargo", "rustc", "--release", "--features", "c-api", "--crate-type", "cdylib"),
        *("--target-dir", str(checkout / "target")),
        cwd=checkout,
    )
    return checkout / "target" / "release" / LIBRARY_NAME


def install(library: Path, output: Path) -> Path:
    """Put the library in place in one step: a running gateway may have it open."""
    output.mkdir(parents=True, exist_ok=True)
    staged = output / f".{LIBRARY_NAME}.partial"
    shutil.copy2(library, staged)
    return staged.replace(output / LIBRARY_NAME)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output())
    args = parser.parse_args()
    for tool in ("git", "cargo"):
        if shutil.which(tool) is None:
            print(f"{tool} is not installed; building tinyasr needs it.", file=sys.stderr)
            return 1
    with tempfile.TemporaryDirectory(prefix="tinyasr-") as folder:
        checkout = Path(folder)
        fetch(checkout)
        installed = install(build(checkout), args.output)
        # Its license asks that every copy of the library comes with the text.
        shutil.copyfile(checkout / "LICENSE", args.output / "tinyasr.LICENSE")
    print(f"Installed {installed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
