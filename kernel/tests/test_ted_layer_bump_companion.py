"""Catalog-based Color Texture picker companions (2026-10-12 decompile)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kernel"))
from eaw_formats.ted_edit import (
    ConstraintViolation, FieldAbsent, PostconditionFailed, SetField,
    _derive_script_and_after, apply_edits, plan_ops, verify_readback,
)
from eaw_formats.ted_format import parse
from eaw_formats.ted_views import MapView
from ted_fixtures import LAYER_ID, chunk, file, mini, properties_chunk


def _map(bump=b"old_bump\x00"):
    layer = mini(0x0C, b"old_color\x00")
    if bump is not None:
        layer += mini(0x13, bump)
    terrain = chunk(0x101, chunk(0, mini(29, b"W.TGA\x00"))
                    + chunk(2, chunk(LAYER_ID, layer)))
    return file(properties_chunk(mini(8, b"\x00\x00")), chunk(1, terrain))


def _read(data, name):
    return MapView(parse(data), kind="land").get(name, target={"slot": 0})


@pytest.mark.parametrize("catalog,expected", [
    (frozenset({"grass_b"}), "grass_b"),
    (frozenset({"grass_bc"}), "grass_bc"),
    (frozenset({"grass_bump"}), "grass_bump"),
    (frozenset({"grass_bc", "grass_b"}), "grass_b"),
    (frozenset({"grass_bump", "grass_bc"}), "grass_bc"),
    (None, "grass_b"),
])
def test_layer_color_companion_selection(catalog, expected):
    before = _map()
    op = SetField("terrain.layer_color", {"slot": 0}, "grass",
                  texture_catalog=catalog)
    remaining, _ = plan_ops(before, [op], "land")
    assert len(remaining[0].writes) == 2
    after, results = apply_edits(before, [op], kind="land")
    assert results[0].status == "applied"
    assert _read(after, "terrain.layer_color").value == "grass"
    assert _read(after, "terrain.layer_normal").value == expected


def test_layer_color_mixed_case_matches_lowercase_companion():
    after, _ = apply_edits(_map(), [SetField(
        "terrain.layer_color", {"slot": 0}, "GrAsS",
        texture_catalog=frozenset({"grass_bc"}))], kind="land")
    assert _read(after, "terrain.layer_color").value == "GrAsS"
    assert _read(after, "terrain.layer_normal").value == "grass_bc"


@pytest.mark.parametrize("color", ["grass", None])
@pytest.mark.parametrize("catalog", [frozenset(), frozenset({"other_b"})])
def test_layer_color_no_match_preserves_bump_bytes(color, catalog):
    before = _map()
    op = SetField("terrain.layer_color", {"slot": 0}, color,
                  texture_catalog=catalog)
    remaining, _ = plan_ops(before, [op], "land")
    assert len(remaining[0].writes) == 1
    after, results = apply_edits(before, [op], kind="land")
    assert results[0].status == "applied"
    assert _read(after, "terrain.layer_color").value == color
    assert _read(after, "terrain.layer_normal").raw_bytes == _read(
        before, "terrain.layer_normal").raw_bytes
    assert after != before


def test_layer_color_unset_skips_even_with_catalog_candidate():
    before = _map()
    after, _ = apply_edits(before, [SetField(
        "terrain.layer_color", {"slot": 0}, None,
        texture_catalog=frozenset({"none_b"}))], kind="land")
    assert _read(after, "terrain.layer_normal").raw_bytes == _read(
        before, "terrain.layer_normal").raw_bytes


def test_layer_color_no_catalog_unset_still_refused():
    with pytest.raises(ConstraintViolation, match="unset value"):
        apply_edits(_map(), [SetField("terrain.layer_color", {"slot": 0}, None)],
                    kind="land")


def test_layer_color_skipped_companion_need_not_exist():
    after, _ = apply_edits(_map(bump=None), [SetField(
        "terrain.layer_color", {"slot": 0}, "grass",
        texture_catalog=frozenset())], kind="land")
    assert _read(after, "terrain.layer_color").value == "grass"
    with pytest.raises(FieldAbsent):
        apply_edits(_map(bump=None), [SetField(
            "terrain.layer_color", {"slot": 0}, "grass",
            texture_catalog=frozenset({"grass_b"}))], kind="land")


def test_layer_color_readback_rejects_changed_skipped_companion():
    before = _map()
    remaining, _ = plan_ops(before, [SetField(
        "terrain.layer_color", {"slot": 0}, "grass",
        texture_catalog=frozenset())], "land")
    script, after = _derive_script_and_after(before, remaining)
    corrupted = after.replace(b"old_bump\x00", b"bad_bump\x00")
    with pytest.raises(PostconditionFailed, match="skipped bump companion"):
        verify_readback(before, corrupted, remaining, script)


def test_layer_color_skipped_companion_allows_explicit_bump_write():
    after, _ = apply_edits(_map(), [
        SetField("terrain.layer_color", {"slot": 0}, "grass",
                 texture_catalog=frozenset()),
        SetField("terrain.layer_normal", {"slot": 0}, "custom_bump"),
    ], kind="land")
    assert _read(after, "terrain.layer_normal").value == "custom_bump"


def test_set_field_catalog_preserves_frozen_hashable_construction():
    legacy = SetField("terrain.layer_color", None, "grass")
    assert legacy.texture_catalog is None
    assert hash(legacy) == hash(SetField("terrain.layer_color", None, "grass"))
    op = SetField("terrain.layer_color", None, "grass",
                  texture_catalog=frozenset({"grass_b"}))
    assert hash(op) == hash(SetField("terrain.layer_color", None, "grass",
                                  texture_catalog=frozenset({"grass_b"})))
    with pytest.raises(TypeError):
        SetField("terrain.layer_color", None, "grass", frozenset())
