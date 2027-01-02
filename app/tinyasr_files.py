"""The TinyASR model files: one per group of languages.

Taken from upstream's `models.json`, which also decides what each file is
offered for. Some files know more languages than are listed here (`en-es-it-pt`
understands English), and upstream leaves those out because another file does
better. Languages are the codes clients use. A file may hold several variants of
one, such as Serbian in two alphabets.
"""

from __future__ import annotations

# File name without its extension, compressed size in bytes, languages.
TINYASR_FILES: tuple[tuple[str, int, str], ...] = (
    ("en-ru-uk", 33_400_935, "en ru uk"),
    ("en-es-it-pt", 32_201_841, "es it pt"),
    ("fr-de", 32_274_593, "fr de"),
    ("pl-cs-sk", 31_813_763, "pl cs sk"),
    ("nl-sv-no-da-is-af", 38_278_216, "nl sv no nn da is af"),
    ("ro-sq", 36_809_390, "ro sq"),
    ("hu-fi-et", 37_774_766, "hu fi et"),
    ("el", 35_845_004, "el"),
    ("bg-sr-hr-bs-sl-mk", 36_792_910, "bg sr hr bs sl mk"),
    ("be", 36_771_925, "be"),
    ("lt-lv", 36_807_639, "lt lv"),
    ("hi-mr-ur", 31_845_582, "hi mr ur"),
    ("bn", 35_834_382, "bn"),
    ("gu-bn-pa-si-or-as", 38_290_793, "gu pa si or as"),
    ("ta-te-kn-ml", 38_749_394, "ta te kn ml"),
    ("zh", 37_248_428, "zh"),
    ("ja", 38_764_152, "ja"),
    ("yue", 39_728_127, "yue"),
    ("ko", 37_771_646, "ko"),
    ("ar", 31_288_180, "ar"),
    ("fa", 35_815_690, "fa"),
    ("am", 36_730_123, "am"),
    ("ku", 36_787_158, "ku"),
    ("he", 37_799_563, "he"),
    ("id-ms", 31_307_736, "id ms"),
    ("vi", 36_794_068, "vi"),
    ("th-lo", 36_804_870, "th lo"),
    ("my", 35_838_550, "my"),
    ("en-km", 30_127_841, "km"),
    ("tr-az", 31_313_496, "tr az"),
    ("uz", 34_192_838, "uz"),
    ("kk-ky", 37_766_858, "kk ky"),
    ("tg", 36_742_394, "tg"),
    ("tk", 36_778_359, "tk"),
    ("mn", 36_715_471, "mn"),
    ("tt-ba", 37_754_681, "tt ba"),
    ("ka-hy", 36_813_389, "ka hy"),
)
