import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_paint, ted_sculpt, ted_terrain
from eaw_formats.ted_format import parse
from eaw_formats.ted_populate import PopulateRefusal, PlanError
from ted_fixtures import (chunk, height_grid, land_map, layer_list,
                          retail_like_names)


def _map(names=None, *, width=4, height=4, cells=None, samples=None, **kw):
    names = retail_like_names() if names is None else names
    return land_map(grid=height_grid(
        width, height, samples, cells=cells, layers=layer_list(names, **kw)))


def test_read_layer_table_decodes_64_slots_in_order():
    names = retail_like_names((0, "W_Snow_Sm"), (2, "W_Mnt00"), (5, ""), (7, None))
    table = ted_paint.read_layer_table(parse(_map(
        names, lock=[1] + [None] * 63, hole=[None] * 63 + [1])))
    assert len(table.slots) == 64
    assert table.slots[0] == ted_paint.LayerSlot(0, "W_Snow_Sm", 1, None)
    assert table.slots[2].color_texture == "W_Mnt00"
    assert table.slots[5].color_texture == "" and table.slots[7].color_texture == ""
    assert table.slots[63].hole == 1 and table.slots[63].lock is None
    assert table.slots[9] == ted_paint.LayerSlot(9, "L09", None, None)


def test_read_layer_table_sha256_is_canonical_and_slot_sensitive():
    a = ted_paint.read_layer_table(parse(_map()))
    b = ted_paint.read_layer_table(parse(_map()))
    c = ted_paint.read_layer_table(parse(_map(retail_like_names((1, "X")))))
    assert a.sha256 == b.sha256 and len(a.sha256) == 64
    assert a.sha256 != c.sha256


@pytest.mark.parametrize("count", [63, 65])
def test_read_layer_table_refuses_non_64_slot_lists(count):
    with pytest.raises(ted_terrain.TerrainRefusal) as info:
        ted_paint.read_layer_table(parse(_map([f"L{i}" for i in range(count)])))
    assert info.value.error_class == "structure-ambiguous"


def test_read_layer_table_refuses_missing_and_duplicate_lists():
    with pytest.raises(ted_terrain.TerrainRefusal) as info:
        ted_paint.read_layer_table(parse(land_map(grid=height_grid(2, 2))))
    assert info.value.error_class == "structure-ambiguous"
    doubled = land_map(grid=height_grid(
        2, 2, layers=layer_list(retail_like_names()) + layer_list(retail_like_names())))
    with pytest.raises(ted_terrain.TerrainRefusal) as info:
        ted_paint.read_layer_table(parse(doubled))
    assert info.value.error_class == "structure-ambiguous"


def _table(names=None, **kw):
    return ted_paint.read_layer_table(parse(_map(names, **kw)))


def test_resolve_layer_by_slot_and_by_name_case_insensitive():
    table = _table(retail_like_names((2, "W_Mnt00")))
    assert ted_paint.resolve_layer(table, 2, "x").index == 2
    assert ted_paint.resolve_layer(table, "w_mnt00", "x").index == 2
    assert ted_paint.resolve_layer(table, "W_MNT00.tga", "x").index == 2


@pytest.mark.parametrize("ref, error_class", [
    (64, "layer-slot-out-of-range"),
    (-1, "layer-slot-out-of-range"),
    (5, "layer-slot-empty"),          # empty name
    (7, "layer-slot-empty"),          # absent mini
    ("", "layer-name-unresolved"),
    ("nope", "layer-name-unresolved"),
    ("dup", "layer-name-ambiguous"),
])
def test_resolve_layer_refusals(ref, error_class):
    table = _table(retail_like_names((5, ""), (7, None), (10, "dup"), (11, "DUP")))
    with pytest.raises(ted_paint.LayerRefusal) as info:
        ted_paint.resolve_layer(table, ref, "operations[0].layer")
    assert info.value.error_class == error_class
    assert isinstance(info.value, PopulateRefusal)
    assert "operations[0].layer" in str(info.value)
    if error_class == "layer-name-ambiguous":
        assert "10" in str(info.value) and "11" in str(info.value)


def _rect():
    return {"shape": "rect", "x_min": 0, "y_min": 0, "x_max": 40, "y_max": 40}


def _circle():
    return {"shape": "circle", "x": 20, "y": 20, "radius": 25}


def test_validate_plan_accepts_paint_and_replace_forms():
    plan = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": _rect(), "layer": "W_Mnt00"},
        {"op": "replace", "region": _circle(), "layer": 5, "from": 0},
    ]})
    assert plan.operations[0].layer == "W_Mnt00"
    assert plan.operations[0].from_layer is None
    assert isinstance(plan.operations[0].region, ted_paint.RectRegion)
    assert plan.operations[1].from_layer == 0 and plan.operations[1].layer == 5
    assert isinstance(plan.operations[1].region, ted_paint.CircleRegion)


@pytest.mark.parametrize("doc, needle", [
    ([], "JSON object"),
    ({}, "exactly the key"),
    ({"operations": []}, "non-empty"),
    ({"operations": [{"op": "paint", "region": _rect()}], "x": 1}, "exactly the key"),
    ({"operations": [{"op": "set", "region": _rect(), "layer": 1}]}, "op"),
    ({"operations": [{"op": "paint", "region": _rect()}]}, "layer"),
    ({"operations": [{"op": "paint", "region": _rect(), "layer": 1, "from": 0}]}, "from"),
    ({"operations": [{"op": "replace", "region": _rect(), "layer": 1}]}, "from"),
    ({"operations": [{"op": "paint", "region": _rect(), "layer": True}]}, "layer"),
    ({"operations": [{"op": "paint", "region": _rect(), "layer": 1.0}]}, "layer"),
    ({"operations": [{"op": "paint", "region": _rect(), "layer": 64}]}, "layer"),
    ({"operations": [{"op": "paint", "region": _rect(), "layer": ""}]}, "layer"),
    ({"operations": [{"op": "paint", "region": _rect(), "layer": 1, "extra": 1}]}, "exactly"),
    ({"operations": [{"op": "paint", "region": {"shape": "circle", "x": 0, "y": 0, "radius": 0}, "layer": 1}]}, "radius"),
    ({"operations": [{"op": "paint", "region": {"shape": "rect", "x_min": 1, "y_min": 0, "x_max": 0, "y_max": 0}, "layer": 1}]}, "x_min"),
])
def test_validate_plan_refusals(doc, needle):
    with pytest.raises(PlanError) as info:
        ted_paint.validate_plan(doc)
    assert info.value.error_class == "invalid-plan"
    assert needle in str(info.value)


def test_load_plan_rejects_nan_literal_and_bad_utf8(tmp_path):
    bad = tmp_path / "plan.json"
    bad.write_text('{"operations": [{"op": "paint", "region": {"shape": "circle", '
                   '"x": NaN, "y": 0, "radius": 1}, "layer": 1}]}', encoding="utf-8")
    with pytest.raises(PlanError):
        ted_paint.load_plan(bad)
    bad.write_bytes(b"\xff\xfe{")
    with pytest.raises(PlanError):
        ted_paint.load_plan(bad)


def _grid_and_table(width=4, height=4, b2=None, names=None):
    b2 = b2 or [0] * (width * height)
    cells = [(0xFE << 24) | (v << 16) | i for i, v in enumerate(b2)]
    ted = parse(_map(names, width=width, height=height, cells=cells))
    return ted_terrain.read_height_grid(ted), ted_paint.read_layer_table(ted), ted


def test_paint_rect_sets_selected_samples_only():
    grid, table, _ = _grid_and_table()
    plan = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": _rect(), "layer": "L02"}]})  # x,y in [0,40] -> 3x3 vertices
    result = ted_paint.apply_operations(grid, table, plan)
    expect = ted_paint.rasterize_region(grid, plan.operations[0].region)
    assert result.selected == expect and len(expect) == 9
    assert all(result.new_b2[i] == 2 for i in expect)
    assert all(result.new_b2[i] == 0 for i in range(16) if i not in expect)
    assert (result.cells_selected, result.cells_changed, result.cells_already_target) == (9, 9, 0)
    assert result.layers_written == (2,)
    op = result.operations[0]
    assert op.layer.index == 2 and op.from_layer is None
    assert (op.cells_selected, op.cells_changed) == (9, 9)


def test_replace_changes_only_from_matches_in_region():
    # row-major 4x4; sample 5 (x=20,y=20) holds slot 3, the rest slot 0.
    b2 = [0] * 16
    b2[5] = 3
    grid, table, _ = _grid_and_table(b2=b2)
    plan = ted_paint.validate_plan({"operations": [
        {"op": "replace", "region": _rect(), "layer": 7, "from": 0}]})
    result = ted_paint.apply_operations(grid, table, plan)
    assert result.new_b2[5] == 3                     # non-matching sample untouched
    assert sum(1 for v in result.new_b2 if v == 7) == 8
    assert (result.cells_selected, result.cells_changed) == (8, 8)
    assert result.operations[0].from_layer.index == 0


def test_order_matters_on_overlap_and_already_target_counts():
    grid, table, _ = _grid_and_table()
    forward = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": _rect(), "layer": 2},
        {"op": "paint", "region": _circle(), "layer": 5},
    ]})
    backward = ted_paint.PaintPlan(tuple(reversed(forward.operations)))
    a = ted_paint.apply_operations(grid, table, forward)
    b = ted_paint.apply_operations(grid, table, backward)
    assert a.new_b2 != b.new_b2
    assert set(a.layers_written) == {2, 5}
    # A second paint of the same layer selects but changes nothing.
    twice = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": _rect(), "layer": 2},
        {"op": "paint", "region": _rect(), "layer": 2},
    ]})
    r = ted_paint.apply_operations(grid, table, twice)
    assert (r.cells_selected, r.cells_changed, r.cells_already_target) == (9, 9, 0)
    assert r.operations[1].cells_changed == 0 and r.operations[1].cells_selected == 9


def test_apply_operations_resolves_names_and_refuses_bad_refs():
    grid, table, _ = _grid_and_table(names=retail_like_names((5, ""), (2, "W_Mnt00")))
    ok = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": _rect(), "layer": "w_mnt00"}]})
    assert ted_paint.apply_operations(grid, table, ok).layers_written == (2,)
    for ref, error_class in [(5, "layer-slot-empty"), ("zzz", "layer-name-unresolved")]:
        plan = ted_paint.validate_plan({"operations": [
            {"op": "replace", "region": _rect(), "layer": 1, "from": ref}]})
        with pytest.raises(ted_paint.LayerRefusal) as info:
            ted_paint.apply_operations(grid, table, plan)
        assert info.value.error_class == error_class
        assert "operations[0].from" in str(info.value)


def test_apply_operations_off_grid_region_selects_nothing():
    grid, table, _ = _grid_and_table()
    plan = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": {"shape": "circle", "x": 9000, "y": 9000,
                                   "radius": 1}, "layer": 1}]})
    result = ted_paint.apply_operations(grid, table, plan)
    assert result.cells_selected == 0 and result.new_b2 == grid.layer_indices
    assert result.layers_written == ()


def test_replace_masks_against_the_working_plane_not_the_pristine_plane():
    # Pristine layer plane is all 0. Paint rect to layer 5, then replace
    # circle from 5 to 7. Replace should mask on the current value (5), not pristine (0).
    grid, table, _ = _grid_and_table()
    plan = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": _rect(), "layer": 5},
        {"op": "replace", "region": _circle(), "layer": 7, "from": 5},
    ]})
    result = ted_paint.apply_operations(grid, table, plan)
    rect = ted_paint.rasterize_region(grid, plan.operations[0].region)
    circle = ted_paint.rasterize_region(grid, plan.operations[1].region)

    # Samples in both rect and circle should end at 7 (replace matched the working value 5)
    overlap = rect & circle
    assert all(result.new_b2[i] == 7 for i in overlap), \
        "replace should mask on working plane, not pristine"

    # Samples in rect but not circle should stay at 5
    rect_only = rect - circle
    assert all(result.new_b2[i] == 5 for i in rect_only)

    # Samples outside rect should stay at 0 (pristine)
    outside = set(range(16)) - rect
    assert all(result.new_b2[i] == 0 for i in outside)

    # Accounting should match the overlap
    assert result.operations[1].cells_selected == len(overlap)
    assert set(result.layers_written) == {5, 7}


def test_apply_operations_resolves_every_reference_before_applying():
    # First operation is valid paint. Second operation has bad "from" reference.
    # Should reject during resolution before applying first operation.
    grid, table, _ = _grid_and_table()
    plan = ted_paint.validate_plan({"operations": [
        {"op": "paint", "region": _rect(), "layer": 2},
        {"op": "replace", "region": _circle(), "layer": 1, "from": "zzz"},
    ]})

    # Should raise LayerRefusal during resolution phase
    with pytest.raises(ted_paint.LayerRefusal) as info:
        ted_paint.apply_operations(grid, table, plan)
    assert info.value.error_class == "layer-name-unresolved"
    assert "operations[1].from" in str(info.value)
    assert isinstance(info.value, PopulateRefusal)

    # Verify purity: no side effects on grid or table
    assert grid.layer_indices == (0,) * 16, "grid should be unchanged after error"

    # Second call with only first operation should succeed
    first_only = ted_paint.PaintPlan((plan.operations[0],))
    result = ted_paint.apply_operations(grid, table, first_only)
    assert result.layers_written == (2,)


def _stage_paint(raw, plan_doc):
    ted = parse(raw)
    grid = ted_terrain.read_height_grid(ted)
    table = ted_paint.read_layer_table(ted)
    result = ted_paint.apply_operations(grid, table, ted_paint.validate_plan(plan_doc))
    staged = ted_terrain.write_layer_indices(ted, grid, result.new_b2)
    return grid, result, staged.to_bytes(use_cache=False)


def _paint_doc():
    return {"operations": [{"op": "paint", "region": _rect(), "layer": 2}]}


def test_differential_gate_layer_mask_passes_a_paint_staging():
    raw = _map()
    _grid, result, staged = _stage_paint(raw, _paint_doc())
    expected = [v << 16 for v in result.new_b2]
    ted_sculpt.differential_gate(raw, staged, result.selected, expected,
                                 byte_mask=0x00FF0000)


def test_differential_gate_cross_masks_fail_both_ways():
    raw = _map()
    grid, result, staged = _stage_paint(raw, _paint_doc())
    with pytest.raises(PopulateRefusal) as info:
        # Height mask on a paint staging: the byte-2 change is outside the mask.
        ted_sculpt.differential_gate(raw, staged, result.selected, grid.s16_values)
    assert info.value.error_class == "differential-gate"
    # Layer mask on a sculpt staging.
    ted = parse(raw)
    s16 = list(grid.s16_values)
    for i in result.selected:
        s16[i] += 1
    sculpted = ted_terrain.write_height_grid(ted, grid, s16).to_bytes(use_cache=False)
    with pytest.raises(PopulateRefusal):
        ted_sculpt.differential_gate(
            raw, sculpted, result.selected, [v << 16 for v in grid.layer_indices],
            byte_mask=0x00FF0000)


def test_differential_gate_layer_mask_rejects_out_of_selection_and_byte3_changes():
    raw = _map()
    grid, result, staged = _stage_paint(raw, _paint_doc())
    expected = [v << 16 for v in result.new_b2]
    off = parse(raw).find_all(ted_paint._CELLS_PATH)[0].src_span.offset + 8
    outside = next(i for i in range(16) if i not in result.selected)
    tampered = bytearray(staged)
    tampered[off + 4 * outside + 2] = 9
    with pytest.raises(PopulateRefusal):
        ted_sculpt.differential_gate(raw, bytes(tampered), result.selected,
                                     expected, byte_mask=0x00FF0000)
    inside = next(iter(result.selected))
    tampered = bytearray(staged)
    tampered[off + 4 * inside + 3] ^= 0x01
    with pytest.raises(PopulateRefusal):
        ted_sculpt.differential_gate(raw, bytes(tampered), result.selected,
                                     expected, byte_mask=0x00FF0000)


def test_registry_gate_passes_and_refuses():
    raw = _map()
    _grid, _result, staged = _stage_paint(raw, _paint_doc())
    ted_paint.registry_gate(raw, staged)
    # Out-of-range staged index, constructed by bypassing the primitive.
    off = parse(raw).find_all(ted_paint._CELLS_PATH)[0].src_span.offset + 8
    bad = bytearray(staged)
    bad[off + 2] = 64
    with pytest.raises(PopulateRefusal) as info:
        ted_paint.registry_gate(raw, bytes(bad))
    assert info.value.error_class == "registry-gate"
    # Layer-table change (a renamed slot) refuses.
    renamed = _map(retail_like_names((1, "Other")))
    with pytest.raises(PopulateRefusal):
        ted_paint.registry_gate(raw, renamed)
    # Dimension change refuses.
    with pytest.raises(PopulateRefusal):
        ted_paint.registry_gate(raw, _map(width=3, height=6))


def test_paint_survival_check_pass_and_refusals():
    raw = _map()
    _grid, result, staged = _stage_paint(raw, _paint_doc())
    summary = ted_paint.paint_survival_check(staged, staged)
    assert summary.light_changed == 0 and len(summary.light_sha256) == 64
    off = parse(raw).find_all(ted_paint._CELLS_PATH)[0].src_span.offset + 8
    # Light change anywhere: reported, not refused.
    lit = bytearray(staged)
    lit[off + 3] ^= 0x01
    assert ted_paint.paint_survival_check(staged, bytes(lit)).light_changed == 1
    # Height change refuses.
    moved = bytearray(staged)
    moved[off] ^= 0x01
    with pytest.raises(PopulateRefusal) as info:
        ted_paint.paint_survival_check(staged, bytes(moved))
    assert info.value.error_class == "editor-gate"
    # Layer-index change refuses, inside AND outside the painted set.
    for sample in (next(iter(result.selected)),
                   next(i for i in range(16) if i not in result.selected)):
        reverted = bytearray(staged)
        reverted[off + 4 * sample + 2] ^= 0x01
        with pytest.raises(PopulateRefusal) as info:
            ted_paint.paint_survival_check(staged, bytes(reverted))
        assert info.value.error_class == "editor-gate"
    with pytest.raises(PopulateRefusal):
        ted_paint.paint_survival_check(staged, _map(width=3, height=6))


def test_validate_operation_uses_the_supplied_where_label():
    op = ted_paint.validate_operation(
        {"op": "replace", "region": {"shape": "rect", "x_min": 0, "y_min": 0,
                                     "x_max": 10, "y_max": 10},
         "layer": "W_Mnt00", "from": 0}, "operations[9]")
    assert op.op == "replace" and op.layer == "W_Mnt00" and op.from_layer == 0
    with pytest.raises(PlanError) as info:
        ted_paint.validate_operation(
            {"op": "paint", "region": {"shape": "rect", "x_min": 0, "y_min": 0,
                                       "x_max": 10, "y_max": 10},
             "layer": 1, "from": 0}, "operations[9]")
    assert info.value.error_class == "invalid-plan"
    assert str(info.value).startswith("operations[9] with op 'paint' must contain exactly")
    with pytest.raises(PlanError) as info:
        ted_paint.validate_operation("x", "operations[2]")
    assert str(info.value) == "operations[2] must be a JSON object"
