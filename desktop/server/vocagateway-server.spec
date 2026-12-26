# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the gateway process inside the desktop app.

One directory rather than one file: a one-file build unpacks hundreds of
megabytes to a temporary folder at every start. Run it with desktop/server/build.py.
"""

import os
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

import imageio_ffmpeg
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent.parent
APPLE_SILICON = sys.platform == "darwin" and os.uname().machine == "arm64"

# app/ resolves these relative to its own __file__.
datas = [
    (str(ROOT / "app" / "webui"), "app/webui"),
    (str(ROOT / "desktop" / "ui"), "ui"),
    (str(ROOT / "app" / "model_pins.json"), "app"),
    (str(ROOT / "app" / "cleanup_model_pins.json"), "app"),
]

# The wheel names its binary after the platform and version; the gateway looks
# for plain `ffmpeg` on PATH, and entry.py puts bin/ there.
ffmpeg = Path(workpath) / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
ffmpeg.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), ffmpeg)
ffmpeg.chmod(0o755)
binaries = [(str(ffmpeg), "bin")]

hiddenimports = collect_submodules("app") + collect_submodules("uvicorn")

# Engines are imported lazily, so import analysis does not see them. A missing
# one fails the build: skipping it would ship an app that cannot transcribe.
packages = ["sherpa_onnx", "faster_whisper", "ctranslate2", "moonshine_voice", "ptts", "tldextract", "pysbd"]
if APPLE_SILICON:
    packages += ["mlx", "mlx_audio", "zyphra_textnorm"]
for package in packages:
    if find_spec(package) is None:
        raise SystemExit(f"{package} is not installed; run the build through desktop/server/build.py")
    package_datas, package_binaries, package_imports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_imports
if APPLE_SILICON:
    datas += copy_metadata("mlx-audio", recursive=True)

analysis = Analysis(
    [str(Path(SPECPATH) / "entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    # Build tools and test code the engines' packages reach for but never need.
    excludes=["tkinter", "pytest", "IPython", "matplotlib", "sherpa_onnx_bin", "imageio_ffmpeg"],
)



def beside_its_gpu_code(entries):
    """Keep MLX's libraries and `mlx.metallib` together at the top.

    PyInstaller leaves them in mlx/lib and links to the libraries from the top.
    Tauri turns links into copies when it packs the app, and the copied library
    then looks beside itself for GPU code that is not there, and aborts.
    """
    for name, source, kind in entries:
        if kind == "SYMLINK" and Path(source).parent == Path("mlx/lib"):
            continue
        if Path(name).parent == Path("mlx/lib"):
            name = Path(name).name
        yield name, source, kind


exe = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    # Windows otherwise reads and writes text files in the legacy code page.
    [("X utf8", None, "OPTION")],
    exclude_binaries=True,
    name="vocagateway-server",
    # The shell starts it without a window. A console program is what lets it
    # pass its standard streams on and start FFmpeg without one flashing up.
    console=True,
    codesign_identity=os.environ.get("APPLE_SIGNING_IDENTITY") or None,
    entitlements_file=str(ROOT / "desktop" / "src-tauri" / "Entitlements.plist"),
)
COLLECT(
    exe,
    list(beside_its_gpu_code(analysis.binaries)),
    list(beside_its_gpu_code(analysis.datas)),
    name="vocagateway-server",
)
