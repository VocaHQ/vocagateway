"""The text-to-speech models this gateway can download and run."""

from __future__ import annotations

from dataclasses import dataclass

from app.catalog import ENGINE_SHERPA_ONNX, CatalogModel

MARKER_FILE = ".vocagateway-model.json"
_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"


@dataclass(frozen=True, slots=True)
class Voice:
    id: str
    label: str
    # Position in the model's voice file, which carries no names.
    speaker: int


@dataclass(frozen=True, slots=True)
class SpeechModel:
    id: str
    key: str
    label: str
    description: str
    archive_root: str
    size_bytes: int
    # GitHub publishes this digest beside the release file.
    sha256: str
    required_files: tuple[str, ...]
    voices: tuple[Voice, ...]
    languages: tuple[str, ...]
    minimum_ram_gb: float
    license_name: str
    license_url: str
    license_notice: str
    source_url: str

    def voice(self, voice_id: str) -> Voice | None:
        wanted = voice_id.lower()
        return next((voice for voice in self.voices if voice.id.lower() == wanted), None)

    def as_catalog_model(self) -> CatalogModel:
        """The record the shared, verified download code works from."""
        return CatalogModel(
            id=self.id,
            engine=ENGINE_SHERPA_ONNX,
            key=self.key,
            label=self.label,
            size_bytes=self.size_bytes,
            languages=f"{len(self.languages)} languages",
            quality="",
            minimum_ram_gb=self.minimum_ram_gb,
            family="Text to speech",
            description=self.description,
            source=ENGINE_SHERPA_ONNX,
            marker_file=MARKER_FILE,
            archive_url=f"{_RELEASE}/{self.archive_root}.tar.bz2",
            archive_root=self.archive_root,
            required_files=self.required_files,
            sha256=self.sha256,
            model_type="supertonic",
            language_codes=self.languages,
            license_name=self.license_name,
        )


SUPERTONIC_BYTES = 128_774_318
SUPERTONIC = SpeechModel(
    id="speech:supertonic-3",
    key="supertonic-3",
    label="Supertonic 3",
    description="Natural speech in 31 languages, faster than real time on a CPU.",
    archive_root="sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
    size_bytes=SUPERTONIC_BYTES,
    sha256="82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427",
    required_files=(
        "duration_predictor.int8.onnx",
        "text_encoder.int8.onnx",
        "vector_estimator.int8.onnx",
        "vocoder.int8.onnx",
        "tts.json",
        "unicode_indexer.bin",
        "voice.bin",
    ),
    # The file was built from Supertone's styles in name order: F1 to F5, then M1
    # to M5. The measured pitch of each voice agrees.
    voices=(
        *(Voice(f"F{number}", f"Female {number}", number - 1) for number in range(1, 6)),
        *(Voice(f"M{number}", f"Male {number}", number + 4) for number in range(1, 6)),
    ),
    languages=tuple(
        str.split(
            "ar bg cs da de el en es et fi fr hi hr hu id it ja ko lt lv nl pl pt ro ru sk sl sv "
            "tr uk vi"
        )
    ),
    minimum_ram_gb=2,
    license_name="OpenRAIL-M",
    license_url="https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE",
    license_notice="Commercial use is allowed. The licence forbids some uses; read it first.",
    source_url="https://huggingface.co/Supertone/supertonic-3",
)
SPEECH_CATALOG: tuple[SpeechModel, ...] = (SUPERTONIC,)


def speech_model(model_id: str) -> SpeechModel | None:
    return next((model for model in SPEECH_CATALOG if model.id == model_id), None)
