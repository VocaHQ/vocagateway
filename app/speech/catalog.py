"""The text-to-speech models this gateway can download and run."""

from __future__ import annotations

from dataclasses import dataclass

from app.catalog import ENGINE_MLX_AUDIO, ENGINE_SHERPA_ONNX, CatalogModel
from app.speech.phonon_voices import PHONON_VOICES
from app.speech.zonos_voices import ZONOS_VOICES

ENGINE_PHONON = "phonon"

MARKER_FILE = ".vocagateway-model.json"
_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"


@dataclass(frozen=True, slots=True)
class Voice:
    id: str
    label: str
    # Position in the model's voice file, for a model that numbers its voices.
    speaker: int = 0
    # For a voice that speaks only some of its model's languages, its own first.
    languages: tuple[str, ...] = ()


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
)

_ZONOS_MODEL = (
    f"{_HUGGING_FACE}/mlx-community/ZONOS3-Mini/resolve/c3b1320037be83fdbe57586bd6678573de1789f4"
)
ZONOS_BYTES = 1_362_964_120
ZONOS = SpeechModel(
    id="speech:zonos3-mini",
    key="zonos3-mini",
    label="ZONOS3-Mini",
    description="Expressive voices in ten languages, including Hindi and Telugu. Uses the GPU.",
    size_bytes=ZONOS_BYTES,
    voices=tuple(
        Voice(voice.name, voice.label, languages=voice.languages) for voice in ZONOS_VOICES
    ),
    languages=("de", "en", "es", "fr", "hi", "it", "ko", "pt", "te", "zh"),
    minimum_ram_gb=8,
    license_name="Apache 2.0",
    license_url="https://www.apache.org/licenses/LICENSE-2.0",
    license_notice="Commercial use is allowed.",
    source_url=f"{_HUGGING_FACE}/Zyphra/ZONOS3-Mini",
    engine=ENGINE_MLX_AUDIO,
    # Without the speaker encoder, which only copying someone's voice needs.
    files=(
        PinnedFile(
            "config.json",
            f"{_ZONOS_MODEL}/config.json",
            "d8df208560722933c0cabf0c41ef6a9dd8e230217d7fc65498a51ecf92a1632f",
        ),
        PinnedFile(
            "tokenizer.json",
            f"{_ZONOS_MODEL}/tokenizer.json",
            "90322f910600027dee7fe63d400d1d9dc1035c167d560aadf0871e3661d08bf3",
        ),
        PinnedFile(
            "voices.json",
            f"{_ZONOS_MODEL}/voices.json",
            "ae62e3034f50e45f7e28cd74c485bf16bc4fcb87aff7d2ce219b36fecdee50f4",
        ),
        PinnedFile(
            "model.safetensors",
            f"{_ZONOS_MODEL}/model.safetensors",
            "43c056e279153165c91ba691f030d2034bcbb23a760039e6f121fe409245ec66",
        ),
        PinnedFile(
            "codec/config.json",
            f"{_ZONOS_MODEL}/codec/config.json",
            "db61914017434dbeedd2e6d5dc7e5c7920f47de95ef545848bdbec09b7d144fa",
        ),
        PinnedFile(
            "codec/model.safetensors",
            f"{_ZONOS_MODEL}/codec/model.safetensors",
            "1848f4160413d75f7e01bf2919bf23671f97fc0d2fb397c575a0a1ce18a2e9b6",
        ),
        *(
            PinnedFile(
                f"voices/{voice.file_name}",
                f"{_ZONOS_MODEL}/voices/{voice.file_name}",
                voice.sha256,
            )
            for voice in ZONOS_VOICES
        ),
    ),
)
# The first installed one is the default until someone chooses.
SPEECH_CATALOG: tuple[SpeechModel, ...] = (SUPERTONIC, PHONON, ZONOS)


def speech_model(model_id: str) -> SpeechModel | None:
    return next((model for model in SPEECH_CATALOG if model.id == model_id), None)
