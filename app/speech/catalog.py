"""The text-to-speech models this gateway can download and run."""

from __future__ import annotations

from dataclasses import dataclass

from app.catalog import ENGINE_SHERPA_ONNX, CatalogModel
from app.speech.phonon_voices import PHONON_VOICES

ENGINE_PHONON = "phonon"

MARKER_FILE = ".vocagateway-model.json"
_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"


@dataclass(frozen=True, slots=True)
class Voice:
    id: str
    label: str
    # Position in the model's voice file, for a model that numbers its voices.
    speaker: int = 0


@dataclass(frozen=True, slots=True)
class PinnedFile:
    name: str
    url: str
    sha256: str


@dataclass(frozen=True, slots=True)
class SpeechModel:
    id: str
    key: str
    label: str
    description: str
    size_bytes: int
    voices: tuple[Voice, ...]
    languages: tuple[str, ...]
    minimum_ram_gb: float
    license_name: str
    license_url: str
    license_notice: str
    source_url: str
    engine: str = ENGINE_SHERPA_ONNX
    # Downloaded as one archive, whose digest GitHub publishes beside it, …
    archive_root: str | None = None
    sha256: str | None = None
    required_files: tuple[str, ...] = ()
    # … or file by file.
    files: tuple[PinnedFile, ...] = ()
    # Reads other alphabets aloud as nonsense instead of failing.
    latin_only: bool = False

    def voice(self, voice_id: str) -> Voice | None:
        wanted = voice_id.lower()
        return next((voice for voice in self.voices if voice.id.lower() == wanted), None)

    def as_catalog_model(self) -> CatalogModel:
        """The record the shared, verified download code works from."""
        return CatalogModel(
            id=self.id,
            engine=self.engine,
            key=self.key,
            label=self.label,
            size_bytes=self.size_bytes,
            languages=" ".join(self.languages),
            quality="",
            minimum_ram_gb=self.minimum_ram_gb,
            family="Text to speech",
            description=self.description,
            source=self.engine,
            marker_file=MARKER_FILE,
            archive_url=self.archive_root and f"{_RELEASE}/{self.archive_root}.tar.bz2",
            archive_root=self.archive_root,
            required_files=self.required_files,
            sha256=self.sha256,
            file_urls=tuple((entry.name, entry.url) for entry in self.files),
            file_digests=tuple((entry.name, entry.sha256) for entry in self.files),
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

_HUGGING_FACE = "https://huggingface.co"
_PHONON_MODEL = (
    f"{_HUGGING_FACE}/gradium/phonon-31m-en/resolve/a924866d9e6e2ad91fc3c797d3ef28587f021026"
)
_PHONON_VOICE_REPOSITORY = (
    f"{_HUGGING_FACE}/gradium/phonon-voices/resolve/48cc4f312168a83651a71485b58640f09ad4bc36"
)
PHONON_BYTES = 68_893_129
PHONON = SpeechModel(
    id="speech:phonon-31m-en",
    key="phonon-31m-en",
    label="Phonon 31M",
    description="Natural American and British English that starts almost at once.",
    size_bytes=PHONON_BYTES,
    voices=tuple(Voice(voice.name, f"{voice.name}, {voice.accent}") for voice in PHONON_VOICES),
    languages=("en",),
    minimum_ram_gb=1,
    license_name="Apache 2.0",
    license_url=f"{_HUGGING_FACE}/gradium/phonon-31m-en/blob/main/LICENSE",
    license_notice="Commercial use is allowed.",
    source_url=f"{_HUGGING_FACE}/gradium/phonon-31m-en",
    engine=ENGINE_PHONON,
    files=(
        PinnedFile(
            "config.json",
            f"{_PHONON_MODEL}/config.json",
            "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85",
        ),
        PinnedFile(
            "tokenizer.json",
            f"{_PHONON_MODEL}/tokenizer.json",
            "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936",
        ),
        PinnedFile(
            "model.q8.gguf",
            f"{_PHONON_MODEL}/model.q8.gguf",
            "a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae",
        ),
        *(
            PinnedFile(
                f"voices/{voice.name}.safetensors",
                f"{_PHONON_VOICE_REPOSITORY}/voices/{voice.key}.safetensors",
                voice.sha256,
            )
            for voice in PHONON_VOICES
        ),
    ),
    latin_only=True,
)
# The first installed one is the default until someone chooses.
SPEECH_CATALOG: tuple[SpeechModel, ...] = (SUPERTONIC, PHONON)


def speech_model(model_id: str) -> SpeechModel | None:
    return next((model for model in SPEECH_CATALOG if model.id == model_id), None)
