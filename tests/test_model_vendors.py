"""Naming a model's maker is a factual claim, so it is tested.

A new family that ships with no vendor quietly loses its maker in the model
list, and nothing in review shows it.
"""

from __future__ import annotations

from app.catalog import DEFAULT_CATALOG, RETIRED_CATALOG
from app.model_vendors import mapped_families, vendor_name

CATALOG_FAMILIES = frozenset(
    model.family for model in (*DEFAULT_CATALOG, *RETIRED_CATALOG) if model.family
)


def test_every_catalog_family_names_its_vendor() -> None:
    """A new family must not reach the model list unmarked.

    The mapping is by hand — the download URL names whoever exported the ONNX,
    not whoever trained the weights — so nothing but this test notices when a
    family is added and the mapping is not.
    """
    unmapped = sorted(family for family in CATALOG_FAMILIES if vendor_name(family) is None)

    assert not unmapped, f"families with no vendor: {unmapped}"


def test_the_mapping_carries_no_families_the_catalog_dropped() -> None:
    """Stale entries are how a rename turns into a family with no maker."""
    assert mapped_families() <= CATALOG_FAMILIES


def test_imported_weights_get_no_vendor() -> None:
    """A file the operator supplied has no publisher to name, and none is invented."""
    assert vendor_name("Custom Whisper") is None
    assert vendor_name("") is None
