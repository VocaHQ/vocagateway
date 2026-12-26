"""The ZONOS3 voices offered. Its character voices are left out."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class ZonosVoice:
    name: str
    label: str
    # The first is the voice's own. In any other than these it skips or invents words.
    languages: tuple[str, ...]
    file_name: str
    sha256: str


_TABLE = """
Savannah_en-American_F_1 en 812e02f1f318c0ad4d14280ee06ee4ef80fb0bde6599138762a85821a2db235f
Wyatt_en-American_M_1 en 67352643017465052ca15d30e6b808b68472f7697ab2dabf274b3875f9477984
Jett_en-energetic_M_1 en cd96714be84028f18a38a1192a2811d1be3e1e23c2cba77e4f57f88afbb54e03
Thaddeus_en-announcervoice_M_1 en b2b3bc28ed961c100dc35871ee2d4538934412ff9c39692e90023e5067f5404b
Imogen_en-British_F_1 en 2f6b7c25d319d29cb3ad994a0190b9a897bbedb019ad7f3201bfd6ee2b740f6e
Rupert_en-British_M_1 en 90a00601fee898b7d2c45446849236fd95e92cdcc14694f73b8839e29bd31912
Cillian_en-Irish_M_1 en 85b02d5eb3c49cc990b779cfaf08a895746e4f41adf9eae3bc8cd6f8dd825d75
Ananya_hi_F_1 hi,en 96f93e89e3da2066ace97bbb0d6634e1b627a01ffb163571ba0846c433828e9f
Arjun_hi_M_1 hi,en 02cfa4797a69865d094e0aa54f286e1f8f8b946d967dd5dd066a9b2558b5fbe8
Sravya_te_F_1 te,en 06a157102429ebedb6e956d89e68bcd36895372fd7c6e7bec00a826293239216
Chaitanya_te_M_1 te,en 4cece7d76ee433577f7d6a7bfbc4d78a8fc97372625251a7c34335a3434ed2b6
Gaspard_fr_M_1 fr d9ded858cf7f30693ceba01cf2ef0a9bde77585f7b635d009375adcffb35520f
Liesel_de_F_1 de 4020ae38158657da5dd5b27675a860332f21fb4db734b5575b7f42d8f88800bc
Wolfgang_de_M_1 de b5c7d23aca415d4d6c8d689b75bc6a728ed5bac167d36a4b1a9a87a81ecf5fca
Ginevra_it_F_1 it 7d483d2d3d4bf7b82c6f97a6e74c6ac33560d371e7d695145d16ea82fbe29f39
Lorenzo_it_M_1 it 90428c67659a08277d4d0e6da7af8cb89ba8d237b6cd899f437fef824827c65e
Leonor_pt_F_1 pt 15a8c46ee0ba03a589372f6fe190c874068e8b38b443f4c6d222fa17739e473a
Thiago_pt_M_1 pt abd32f1483c304cfdde7af6ca358d750426cf4fc86e96c1af3b10c0bd20ed784
Ximena_es_F_1 es 26d14dc343a682dbb1757a918c40f632128f53b1484506f16c3d45b58e8cdfa0
Rodrigo_es_M_1 es 823fb3b619aca47104bb1dc040f40fc51b944709818390992ae5f3253b3a6408
Meilin_zh-energetic_F_1 zh 51730de15670ea851f159870f944c3d5df8e339fdce74ce43c9536ec8c7ac0d6
Haoran_zh-energetic_M_1 zh 48e015f07f50cdd4aa2894f6e1182344042cded0210ce658d407af1c5e7f4a9a
Seoyeon_ko_F_1 ko 086febcfacba8351726bdad660aca12aa82a6eeee5877c7ca4f2c901f588c3f2
Minjun_ko_M_1 ko 61c31b658bafdec9cc3f4b11b1b918a318e4db9f554bc3a25dfa7f88abaf6bbd
"""
_OWN_LANGUAGE = MappingProxyType(
    {
        "hi": "Hindi",
        "te": "Telugu",
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "pt": "Portuguese",
        "es": "Spanish",
        "zh": "Chinese",
        "ko": "Korean",
    }
)
_ENGLISH_ACCENT = MappingProxyType(
    {
        "Savannah": "American",
        "Wyatt": "American",
        "Jett": "American, energetic",
        "Thaddeus": "announcer",
        "Imogen": "British",
        "Rupert": "British",
        "Cillian": "Irish",
    }
)


def _parse(row: str) -> ZonosVoice:
    key, codes, sha256 = row.split()
    name = key.split("_")[0]
    languages = tuple(codes.split(","))
    described = _ENGLISH_ACCENT.get(name) or _OWN_LANGUAGE[languages[0]]
    return ZonosVoice(name, f"{name}, {described}", languages, f"{key}.embedding.npz", sha256)


ZONOS_VOICES = tuple(map(_parse, _TABLE.strip().splitlines()))
