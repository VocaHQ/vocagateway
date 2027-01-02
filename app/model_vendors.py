"""Who made each model family, as the model list names it.

The mapping is by hand. It cannot be derived from the download URL: almost
every sherpa-onnx entry is served from a converter's Hugging Face account
(`csukuangfj`, `k2-fsa`), and reading the vendor off that would credit the
person who exported the ONNX rather than the lab that trained the weights.
"""

from __future__ import annotations

from types import MappingProxyType

NVIDIA = "NVIDIA"
OPENAI = "OpenAI"
ALIBABA = "Alibaba"
QWEN = "Qwen"
MEDIATEK = "MediaTek"
IBM = "IBM"
COHERE = "Cohere"
USEFUL_SENSORS = "Useful Sensors"
DATAOCEAN = "DataoceanAI"
SALUTE = "SaluteDevices"
K2FSA = "k2-fsa"
AI4BHARAT = "AI4Bharat"
MOONDREAM = "Moondream"
THIRD_INTELLIGENCE = "Third Intelligence"
SJTU = "Shanghai Jiao Tong University"
TELEGRAM = "Telegram"

# Family label -> vendor name. Families are the catalog's own `family` strings,
# including the `/ MLX` and `/ CTranslate2` variants: those are re-exports of
# the same weights, so they carry the same vendor as the model they came from.
# A test holds this to the catalog, so a new family cannot ship unmarked.
_FAMILY_VENDORS: MappingProxyType[str, str] = MappingProxyType(
    {
        "Breeze ASR": MEDIATEK,
        "Canary": NVIDIA,
        "Cohere Transcribe": COHERE,
        "Dolphin": DATAOCEAN,
        "GigaAM": SALUTE,
        "Granite Speech / MLX": IBM,
        "Haas": THIRD_INTELLIGENCE,
        "IndicConformer": AI4BHARAT,
        "Moonshine": USEFUL_SENSORS,
        "Nemotron 3.5 ASR": NVIDIA,
        "Nemotron Speech": NVIDIA,
        "Parakeet TDT": NVIDIA,
        "Parakeet TDT / MLX": NVIDIA,
        # Moondream trained these weights, starting from NVIDIA's.
        "Parakeet Ultra": MOONDREAM,
        "Parakeet Unified": NVIDIA,
        "Qwen3-ASR": QWEN,
        "Qwen3-ASR / MLX": QWEN,
        "SenseVoice": ALIBABA,
        "TinyASR": TELEGRAM,
        "Whisper": OPENAI,
        "Whisper / CTranslate2": OPENAI,
        "Whisper / Hinglish": OPENAI,
        "Whisper / MLX": OPENAI,
        "X-ASR": SJTU,
        "Zipformer": K2FSA,
    }
)


def vendor_name(family: str) -> str | None:
    """The organisation behind a family, or None when there is no honest answer.

    A user's own imported weights are the None case: inventing an origin for a
    file someone dropped in themselves would be worse than leaving it out.
    """
    return _FAMILY_VENDORS.get(family)


def mapped_families() -> frozenset[str]:
    """Every family this module can mark. Read by the test that guards it."""
    return frozenset(_FAMILY_VENDORS)
