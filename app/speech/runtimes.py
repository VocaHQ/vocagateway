"""Which runtime speaks which model, and whether this machine has it."""

from __future__ import annotations

from importlib import util as importlib_util
from pathlib import Path

from app import system
from app.speech.catalog import ENGINE_PHONON, SpeechModel
from app.speech.engine import SherpaSpeechEngine, SpeechEngine
from app.speech.phonon import PhononSpeechEngine


def create_engine(root: Path, model: SpeechModel) -> SpeechEngine:
    if model.engine == ENGINE_PHONON:
        return PhononSpeechEngine(root, model)
    return SherpaSpeechEngine(root, model)


def runtime_problem(model: SpeechModel) -> str | None:
    """Why *model* cannot run here, or None when it can."""
    module = "ptts" if model.engine == ENGINE_PHONON else "sherpa_onnx"
    if importlib_util.find_spec(module) is None:
        return f"This gateway was installed without {module}, which runs this model."
    # Its x86 builds use AVX2 without checking, which would end the whole process.
    if model.engine == ENGINE_PHONON and system.lacks_avx2():
        return "This model needs a processor with AVX2."
    return None
