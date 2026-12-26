"""Which runtime speaks which model, and whether this machine has it."""

from __future__ import annotations

from importlib import util as importlib_util
from pathlib import Path
from types import MappingProxyType

from app import system
from app.catalog import ENGINE_MLX_AUDIO, ENGINE_SHERPA_ONNX
from app.speech.catalog import ENGINE_PHONON, SpeechModel
from app.speech.engine import SherpaSpeechEngine, SpeechEngine
from app.speech.phonon import PhononSpeechEngine
from app.speech.zonos import ZonosSpeechEngine

_MODULES = MappingProxyType(
    {
        ENGINE_SHERPA_ONNX: ("sherpa_onnx",),
        ENGINE_PHONON: ("ptts",),
        ENGINE_MLX_AUDIO: ("mlx_audio", "zyphra_textnorm"),
    }
)


def create_engine(root: Path, model: SpeechModel) -> SpeechEngine:
    if model.engine == ENGINE_PHONON:
        return PhononSpeechEngine(root, model)
    if model.engine == ENGINE_MLX_AUDIO:
        return ZonosSpeechEngine(root, model)
    return SherpaSpeechEngine(root, model)


def made_for_this_machine(model: SpeechModel) -> bool:
    return system.engine_runs_here(model.engine)


def runtime_problem(model: SpeechModel) -> str | None:
    """Why *model* cannot run here, or None when it can."""
    if not made_for_this_machine(model):
        return "This model needs a Mac with Apple silicon."
    for module in _MODULES[model.engine]:
        if importlib_util.find_spec(module) is None:
            return f"This gateway was installed without {module}, which runs this model."
    # Its x86 builds use AVX2 without checking, which would end the whole process.
    if model.engine == ENGINE_PHONON and system.lacks_avx2():
        return "This model needs a processor with AVX2."
    return None
