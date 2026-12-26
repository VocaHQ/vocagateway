"""The Phonon voices offered, out of the publisher's larger catalog."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PhononVoice:
    name: str
    # The publisher's id, which names its file.
    key: str
    sha256: str
    accent: str


_AMERICAN = """
Harper 4SZHfMpw-p46Ywgs 6b3da6e2d796a20c51af892c482bd6509fb88267a221aff83c870843dee2a123
Zoey NbpkqMVS3CJeq2j8 97c7f8c253413574406ab80dd23f49c3ebb2517163b00a9bf86b9c4cf43e7e23
Everly vjFyp2BcCyTlUmYb 958ea94da14f46dd48c7f64adac11ed2ad2aa45f7ccd165dfebab5272664402e
Delia nGzMHMPAWGaJFHOo a0c3dcb91b2247eca56536be9ae8e8becc1c807b1136c5fe101552d6a155b24a
Easton LMDIYE0Oa377Qh6Z 45c582673cb20edb04ddcca2b5a8865ddfb0a82599efadb269021e87d20fbdd4
Micah 40QrMVgAxFiUnP9f 0de1098d1051686a138d068e83ff09deb5053328bc74ec9541a1fdb90bfc24da
Preston qIxlZ7Ei8KvWlyQH 6e04b84d3ae8751b22bca0a4f63936f9cb648f4f2182b2d0788071ea1c0b68a1
Miles d9XCyhjo4JhkHF1d eab20e4f159b48cfbc01b1885804e24f681f80e7a64f909182763a4e3361bee8
"""
_BRITISH = """
Maeve 6PWnV0Nq4wu7RVBT 56494ee67d533ad227ff0dfd0b1c13ff5aa91f1ad6e596e66c2986ba3005e844
Freya GgfEkEJtxZR7gnpy eb3cd47418349e618408c16bea7153988b3ad04b41a6033039dd474a9a4dcd23
Imogen gDT1nz7Ie36ZhL-C 1980ab3c35fa98a25b5f3b5e643fd852e14ca8a12a4a26b06aaf1abf2a8c68b1
Tilly 4rdlkbxRv4m3UQTW 1825368996affd46d115dc77a8e3b0b07dbc375e86109f8e3db44897d842c079
Alfie X6NceqF285Gr04gb 4de75497fff3030168e8aa6dca23ffeb332b1bc8c25d0bf3507ceadac953ae9c
Hugh YyKcxPG7iIgS3jsK 3169d74b47a54d1eb15e4c243f56393abe9fe90c7e1c308ecf96ee67618b152a
Edwin zUCxzrOrugTSis03 ff1d0735b8b45710462b1d1f846da040f970c6eb62c7c2f36dbfb8e5bde74f1e
Toby dME3IWyZBvmh1n1q 09ab315c7f4b72b4d71e66cb756184cedfb1f14d222d096e115bf95bfe7b29dc
"""


def _parse(table: str, accent: str) -> list[PhononVoice]:
    rows = (line.split() for line in table.strip().splitlines())
    return [PhononVoice(name, key, sha256, accent) for name, key, sha256 in rows]


PHONON_VOICES = (*_parse(_AMERICAN, "American"), *_parse(_BRITISH, "British"))
