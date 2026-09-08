"""Phase 2B slice 3: mixed sculpt + paint plans (ted_terraform)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures as fx  # noqa: E402
from eaw_formats import ted_paint, ted_sculpt, ted_terraform, ted_terrain
from eaw_formats.ted_format import parse
from eaw_formats.ted_populate import PlanError, PopulateRefusal

RECT_ALL = {"shape": "rect", "x_min": -1.0, "y_min": -1.0, "x_max": 100.0, "y_max": 100.0}
CIRCLE_0 = {"shape": "circle", "x": 0.0, "y": 0.0, "radius": 1.0}
RAISE_100 = {"op": "raise", "region": RECT_ALL, "height": 4.8828125}   # +100 s16
PAINT_MNT = {"op": "paint", "region": CIRCLE_0, "layer": "W_Mnt00"}


def _mixed_doc():
    return {"operations": [
        RAISE_100,
        PAINT_MNT,
        {"op": "lower", "region": CIRCLE_0, "height": 0.048828125},   # -1 s16
        {"op": "replace", "region": RECT_ALL, "layer": 0, "from": 2},
    ]}


def test_mixed_plan_splits_into_ordered_sub_plans():
    plan = ted_terraform.validate_plan(_mixed_doc())
    assert plan.family_by_index == ("sculpt", "paint", "sculpt", "paint")
    assert [op.op for op in plan.sculpt.operations] == ["raise", "lower"]
    assert [op.op for op in plan.paint.operations] == ["paint", "replace"]
    assert plan.paint.operations[1].from_layer == 2
    assert isinstance(plan.sculpt, ted_sculpt.SculptPlan)
    assert isinstance(plan.paint, ted_paint.PaintPlan)


def test_single_family_plans_leave_the_other_family_none():
    sculpt_only = ted_terraform.validate_plan({"operations": [RAISE_100]})
    assert sculpt_only.paint is None and sculpt_only.family_by_index == ("sculpt",)
    paint_only = ted_terraform.validate_plan({"operations": [PAINT_MNT]})
    assert paint_only.sculpt is None and paint_only.family_by_index == ("paint",)


@pytest.mark.parametrize("doc, message", [
    ([], "plan must be a JSON object"),
    ({"operations": [RAISE_100], "extra": 1}, "plan must contain exactly the key 'operations'"),
    ({"operations": {}}, "plan.operations must be a JSON array"),
    ({"operations": []}, "plan.operations must be non-empty"),
    ({"operations": [RAISE_100, 42]}, "operations[1] must be a JSON object"),
    ({"operations": [{"op": "smooth", "region": RECT_ALL, "height": 1}]},
     "operations[0].op must be one of 'set', 'raise', 'lower', 'paint', 'replace', or 'passability'"),
    ({"operations": [{"region": RECT_ALL, "height": 1}]},
     "operations[0].op must be one of 'set', 'raise', 'lower', 'paint', 'replace', or 'passability'"),
    ({"operations": [{"op": ["raise"], "region": RECT_ALL, "height": 1}]},
     "operations[0].op must be one of 'set', 'raise', 'lower', 'paint', 'replace', or 'passability'"),
    ({"operations": [PAINT_MNT, {"op": "raise", "region": RECT_ALL}]},
     "operations[1] must contain exactly op, region, and height"),
    ({"operations": [RAISE_100, {"op": "paint", "region": RECT_ALL, "layer": 1, "from": 0}]},
     "operations[1] with op 'paint' must contain exactly ['layer', 'op', 'region'] ('from' only on replace)"),
])
def test_invalid_plans_name_the_mixed_list_position(doc, message):
    with pytest.raises(PlanError) as info:
        ted_terraform.validate_plan(doc)
    assert info.value.error_class == "invalid-plan"
    assert str(info.value) == message


def test_out_of_range_slot_is_refused_by_validation_not_resolution():
    with pytest.raises(PlanError) as info:
        ted_terraform.validate_plan({"operations": [
            RAISE_100, {"op": "paint", "region": RECT_ALL, "layer": 64}]})
    assert info.value.error_class == "invalid-plan"
    assert "operations[1].layer" in str(info.value)


def test_load_plan_wraps_read_and_json_failures(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(PlanError) as info:
        ted_terraform.load_plan(missing)
    assert info.value.error_class == "invalid-plan"
    assert str(info.value).startswith("could not load terraform plan: ")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(PlanError) as info:
        ted_terraform.load_plan(bad)
    assert str(info.value).startswith("could not load terraform plan: ")
    nan = tmp_path / "nan.json"
    nan.write_text('{"operations": [{"op": "raise", "region": {"shape": "circle", "x": 0, "y": 0, "radius": NaN}, "height": 1}]}', encoding="utf-8")
    with pytest.raises(PlanError) as info:
        ted_terraform.load_plan(nan)
    assert info.value.error_class == "invalid-plan"
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_mixed_doc()), encoding="utf-8")
    assert ted_terraform.load_plan(good).family_by_index == ("sculpt", "paint", "sculpt", "paint")


def _map_bytes(names=None, cells=None):
    names = fx.retail_like_names((2, "W_Mnt00"), (5, "")) if names is None else names
    if cells is None:
        cells = [(0xFE << 24) | (0 << 16) | i for i in range(4)]
    return fx.land_map(grid=fx.height_grid(2, 2, cells=cells, layers=fx.layer_list(names)))


def _loaded(data):
    ted = parse(data)
    return ted, ted_terrain.read_height_grid(ted), ted_paint.read_layer_table(ted)


def _chain(ted, grid, result):
    """The design notes: the two verified writers with a re-read between them."""
    staged_ted, staged_grid = ted, grid
    if result.sculpt is not None:
        staged_ted = ted_terrain.write_height_grid(ted, grid, result.sculpt.new_s16)
        staged_grid = ted_terrain.read_height_grid(staged_ted)
    if result.paint is not None:
        staged_ted = ted_terrain.write_layer_indices(
            staged_ted, staged_grid, result.paint.new_b2)
    return staged_ted.to_bytes(use_cache=False)


def test_apply_runs_both_kernels_and_packs_the_expected_plane():
    data = _map_bytes()
    _ted, grid, table = _loaded(data)
    plan = ted_terraform.validate_plan({"operations": [RAISE_100, PAINT_MNT]})
    result = ted_terraform.apply(grid, table, plan)
    assert result.sculpt.new_s16 == (100, 101, 102, 103)
    assert result.paint.new_b2 == (2, 0, 0, 0)
    assert result.selected_union == frozenset({0, 1, 2, 3})
    assert result.expected_u24 == (
        (100 & 0xFFFF) | (2 << 16), 101, 102, 103)


def test_apply_uses_the_pristine_plane_for_an_absent_family():
    data = _map_bytes()
    _ted, grid, table = _loaded(data)
    sculpt_only = ted_terraform.apply(
        grid, table, ted_terraform.validate_plan({"operations": [RAISE_100]}))
    assert sculpt_only.paint is None
    assert sculpt_only.expected_u24 == (100, 101, 102, 103)
    assert sculpt_only.selected_union == frozenset({0, 1, 2, 3})
    paint_only = ted_terraform.apply(
        grid, table, ted_terraform.validate_plan({"operations": [PAINT_MNT]}))
    assert paint_only.sculpt is None
    assert paint_only.expected_u24 == ((2 << 16) | 0, 1, 2, 3)
    assert paint_only.selected_union == frozenset({0})


def test_composite_equals_sequential_sculpt_then_paint_and_the_reverse():
    data = _map_bytes()
    ted, grid, table = _loaded(data)
    plan = ted_terraform.validate_plan(_mixed_doc())
    composite = _chain(ted, grid, ted_terraform.apply(grid, table, plan))

    sculpt_result = ted_sculpt.apply_operations(grid, plan.sculpt)
    paint_result = ted_paint.apply_operations(grid, table, plan.paint)
    s1 = ted_terrain.write_height_grid(ted, grid, sculpt_result.new_s16)
    forward = ted_terrain.write_layer_indices(
        s1, ted_terrain.read_height_grid(s1), paint_result.new_b2).to_bytes(use_cache=False)
    p1 = ted_terrain.write_layer_indices(ted, grid, paint_result.new_b2)
    reverse = ted_terrain.write_height_grid(
        p1, ted_terrain.read_height_grid(p1), sculpt_result.new_s16).to_bytes(use_cache=False)
    assert composite == forward == reverse
    staged_grid = ted_terrain.read_height_grid(parse(composite))
    assert [c >> 24 for c in staged_grid.cells_u32] == [0xFE] * 4   # byte 3 untouched


def test_re_read_between_writers_is_load_bearing():
    data = _map_bytes()
    ted, grid, table = _loaded(data)
    result = ted_terraform.apply(
        grid, table, ted_terraform.validate_plan({"operations": [RAISE_100, PAINT_MNT]}))
    assert result.sculpt.cells_changed >= 1
    s1 = ted_terrain.write_height_grid(ted, grid, result.sculpt.new_s16)
    with pytest.raises(ted_terrain.TerrainRefusal) as info:
        ted_terrain.write_layer_indices(s1, grid, result.paint.new_b2)
    assert info.value.error_class == "height-snapshot-mismatch"


def test_composite_differential_gate_passes_and_single_family_masks_fail():
    data = _map_bytes()
    ted, grid, table = _loaded(data)
    result = ted_terraform.apply(
        grid, table, ted_terraform.validate_plan({"operations": [RAISE_100, PAINT_MNT]}))
    assert result.sculpt.cells_changed >= 1 and result.paint.cells_changed >= 1
    staged = _chain(ted, grid, result)
    ted_sculpt.differential_gate(
        data, staged, result.selected_union, result.expected_u24, byte_mask=0x00FFFFFF)
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(
            data, staged, result.sculpt.selected, result.sculpt.new_s16,
            byte_mask=0x0000FFFF)
    assert info.value.error_class == "differential-gate"
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(
            data, staged, result.paint.selected,
            [v << 16 for v in result.paint.new_b2], byte_mask=0x00FF0000)
    assert info.value.error_class == "differential-gate"


@pytest.mark.parametrize("mutate", ["byte3", "outside-union", "paint-only-height"])
def test_composite_differential_gate_refuses_mutations(mutate):
    names = fx.retail_like_names((2, "W_Mnt00"), (5, ""))
    cells = [(0xFE << 24) | i for i in range(9)]
    data = fx.land_map(grid=fx.height_grid(3, 3, cells=cells, layers=fx.layer_list(names)))
    ted, grid, table = _loaded(data)
    # sculpt sample 0 only; paint sample 8 only (world (40, 40)); sample 4 untouched
    plan = ted_terraform.validate_plan({"operations": [
        {"op": "raise", "region": CIRCLE_0, "height": 4.8828125},
        {"op": "paint", "region": {"shape": "circle", "x": 40.0, "y": 40.0, "radius": 1.0},
         "layer": "W_Mnt00"}]})
    result = ted_terraform.apply(grid, table, plan)
    assert result.selected_union == frozenset({0, 8})
    staged = bytearray(_chain(ted, grid, result))
    cells_off = parse(bytes(staged)).find_all(
        (("c", 0x01), ("c", 0x101), ("c", 0x05)))[0].src_span.offset + 8
    index = {"byte3": 0, "outside-union": 4, "paint-only-height": 8}[mutate]
    byte = {"byte3": 3, "outside-union": 0, "paint-only-height": 0}[mutate]
    staged[cells_off + 4 * index + byte] ^= 0x01
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(
            data, bytes(staged), result.selected_union, result.expected_u24,
            byte_mask=0x00FFFFFF)
    assert info.value.error_class == "differential-gate"


@pytest.mark.parametrize("layer, error_class", [
    (5, "layer-slot-empty"),
    ("nope", "layer-name-unresolved"),
])
def test_apply_pre_resolves_layers_with_mixed_plan_labels(layer, error_class, monkeypatch):
    data = _map_bytes()
    _ted, grid, table = _loaded(data)
    plan = ted_terraform.validate_plan({"operations": [
        RAISE_100, {"op": "paint", "region": RECT_ALL, "layer": layer}]})
    calls = []
    real = ted_sculpt.apply_operations
    monkeypatch.setattr(ted_terraform.ted_sculpt, "apply_operations",
                        lambda *a, **k: calls.append("sculpt") or real(*a, **k))
    with pytest.raises(PopulateRefusal) as info:
        ted_terraform.apply(grid, table, plan)
    assert info.value.error_class == error_class
    assert "operations[1].layer" in str(info.value)
    assert calls == []          # no kernel ran: apply is all-or-nothing


def test_apply_pre_resolves_replace_from_with_the_mixed_index():
    names = fx.retail_like_names((2, "W_Mnt00"), (3, "W_Mnt00"), (5, ""))
    data = _map_bytes(names=names)
    _ted, grid, table = _loaded(data)
    plan = ted_terraform.validate_plan({"operations": [
        RAISE_100, PAINT_MNT.copy() | {"layer": 0},
        {"op": "replace", "region": RECT_ALL, "layer": 0, "from": "W_Mnt00"}]})
    with pytest.raises(PopulateRefusal) as info:
        ted_terraform.apply(grid, table, plan)
    assert info.value.error_class == "layer-name-ambiguous"
    assert "operations[2].from" in str(info.value)


# --- Phase 2B slice 5: the passability family -------------------------------

from eaw_formats import ted_passability  # noqa: E402

CIRCLE_20 = {"shape": "circle", "x": 20.0, "y": 0.0, "radius": 1.0}
PASS_ALL = {"op": "passability", "region": RECT_ALL, "code": "Impassable"}
PASS_REPLACE = {"op": "passability", "region": RECT_ALL, "code": "Water", "from": "Clear"}
PAINT_20 = {"op": "paint", "region": CIRCLE_20, "layer": "W_Mnt00"}
PASS_20 = {"op": "passability", "region": CIRCLE_20, "code": "Impassable"}


def _three_family_fixture(codes=(1, 1, 1, 1)):
    names = fx.retail_like_names((2, "W_Mnt00"), (5, ""))
    cells = [(0xFE << 24) | i for i in range(4)]
    raw = fx.land_map(grid=fx.height_grid(2, 2, cells=cells, layers=fx.layer_list(names)),
                      extra_terrain=fx.passability_chunk(list(codes)))
    ted = parse(raw)
    grid = ted_terrain.read_height_grid(ted)
    table = ted_paint.read_layer_table(ted)
    pgrid = ted_passability.read_passability_grid(ted, grid)
    return grid, table, pgrid


def test_passability_entries_rewrite_to_slice4_paint_and_replace():
    plan = ted_terraform.validate_plan({"operations": [RAISE_100, PASS_ALL, PAINT_MNT, PASS_REPLACE]})
    assert plan.family_by_index == ("sculpt", "passability", "paint", "passability")
    assert isinstance(plan.passability, ted_passability.PassabilityPlan)
    assert [op.op for op in plan.passability.operations] == ["paint", "replace"]
    assert plan.passability.operations[0].code == 256
    assert plan.passability.operations[1].from_code == 1
    assert plan.passability.operations[1].code == 32
    assert [op.op for op in plan.sculpt.operations] == ["raise"]
    assert [op.op for op in plan.paint.operations] == ["paint"]


def test_passability_only_plan_validates_and_leaves_the_other_families_none():
    plan = ted_terraform.validate_plan({"operations": [PASS_ALL]})
    assert plan.sculpt is None and plan.paint is None
    assert plan.family_by_index == ("passability",)


def test_slice3_plans_have_passability_none():
    plan = ted_terraform.validate_plan(_mixed_doc())
    assert plan.passability is None


@pytest.mark.parametrize("entry", [
    {"op": "passability", "region": RECT_ALL, "code": "Impassable", "layer": 1},
    {"op": "passability", "region": RECT_ALL},
    {"op": "passability", "region": RECT_ALL, "code": "Impassable", "extra": 0},
    {"op": "passability", "region": RECT_ALL, "code": "Impassable", "from": "Clear", "x": 1},
])
def test_passability_key_set_refusals_name_the_mixed_position(entry):
    with pytest.raises(PlanError) as info:
        ted_terraform.validate_plan({"operations": [RAISE_100, entry]})
    assert info.value.error_class == "invalid-plan"
    assert str(info.value) == (
        "operations[1] must have exactly the keys op, region, code (and optionally from)")


@pytest.mark.parametrize("entry, prefix", [
    ({"op": "passability", "region": RECT_ALL, "code": "Lava"},
     "operations[1].code must be one of Clear, Steep, Water, InfantryOnly, Impassable"),
    ({"op": "passability", "region": RECT_ALL, "code": 4},
     "operations[1].code must be one of Clear, Steep, Water, InfantryOnly, Impassable"),
    ({"op": "passability", "region": RECT_ALL, "code": "Impassable", "from": None},
     "operations[1].from must be one of Clear, Steep, Water, InfantryOnly, Impassable"),
    ({"op": "passability", "region": RECT_ALL, "code": "Clear", "from": "Clear"},
     "operations[1]: replace from and code must differ"),
    ({"op": "passability", "region": {"shape": "hexagon"}, "code": "Clear"},
     "operations[1].region"),
])
def test_slice4_refusals_surface_with_the_mixed_position(entry, prefix):
    with pytest.raises(PlanError) as info:
        ted_terraform.validate_plan({"operations": [RAISE_100, entry]})
    assert info.value.error_class == "invalid-plan"
    assert str(info.value).startswith(prefix)


def test_paint_entry_with_a_code_key_is_still_slice2s_refusal():
    with pytest.raises(PlanError) as info:
        ted_terraform.validate_plan({"operations": [
            {"op": "paint", "region": RECT_ALL, "layer": 1, "code": "Clear"}]})
    assert str(info.value) == (
        "operations[0] with op 'paint' must contain exactly ['layer', 'op', 'region'] "
        "('from' only on replace)")


def test_apply_three_families_matches_the_sibling_kernels():
    grid, table, pgrid = _three_family_fixture()
    plan = ted_terraform.validate_plan({"operations": [RAISE_100, PAINT_MNT, PASS_20]})
    result = ted_terraform.apply(grid, table, plan, pgrid)
    two = ted_terraform.apply(grid, table, ted_terraform.validate_plan(
        {"operations": [RAISE_100, PAINT_MNT]}))
    assert result.expected_u24 == two.expected_u24
    alone = ted_passability.apply_operations(
        grid, pgrid, ted_passability.validate_plan({"operations": [
            {"op": "paint", "region": CIRCLE_20, "code": "Impassable"}]}))
    assert result.expected_codes == alone.new_codes == (1, 1, 256, 1)
    assert result.passability.selected == alone.selected == frozenset({2})
    assert result.passability.cells_changed == 1


def test_selected_union_is_over_vertex_identity():
    # Circle (20,0) is heightfield sample 1 = vertex (1,0) = storage index 2.
    grid, table, pgrid = _three_family_fixture()
    plan = ted_terraform.validate_plan({"operations": [PAINT_20, PASS_20]})
    result = ted_terraform.apply(grid, table, plan, pgrid)
    assert result.selected_heightfield == frozenset({1})
    assert result.passability.selected == frozenset({2})
    assert result.selected_union == frozenset({1})          # same vertex, counted once
    assert ted_passability.transpose_index(grid.height, grid.width, 2) == 1


def test_selected_union_inverse_is_discriminating_on_a_non_square_grid():
    # On a square grid transpose_index(h, w, p) and transpose_index(w, h, p)
    # coincide; 3x2 separates them. Circle (20,0) is heightfield sample 1
    # (ix=1, iy=0) = storage index 1*2+0 = 2 on a 3-wide, 2-high grid.
    names = fx.retail_like_names((2, "W_Mnt00"), (5, ""))
    cells = [(0xFE << 24) | i for i in range(6)]
    raw = fx.land_map(grid=fx.height_grid(3, 2, cells=cells, layers=fx.layer_list(names)),
                      extra_terrain=fx.passability_chunk([1] * 6))
    ted = parse(raw)
    grid = ted_terrain.read_height_grid(ted)
    table = ted_paint.read_layer_table(ted)
    pgrid = ted_passability.read_passability_grid(ted, grid)
    result = ted_terraform.apply(grid, table, ted_terraform.validate_plan(
        {"operations": [PAINT_20, PASS_20]}), pgrid)
    assert result.selected_heightfield == frozenset({1})
    assert result.passability.selected == frozenset({2})
    assert result.selected_union == frozenset({1})
    for k in range(6):
        assert ted_passability.transpose_index(
            grid.height, grid.width, ted_passability.transpose_index(grid.width, grid.height, k)) == k


def test_passability_only_apply_leaves_the_heightfield_plane_pristine():
    grid, table, pgrid = _three_family_fixture()
    result = ted_terraform.apply(grid, table, ted_terraform.validate_plan(
        {"operations": [PASS_ALL]}), pgrid)
    assert result.sculpt is None and result.paint is None
    assert result.selected_heightfield == frozenset()
    assert result.expected_u24 == tuple(c & 0x00FFFFFF for c in grid.cells_u32)
    assert result.expected_codes == (256, 256, 256, 256)
    assert result.selected_union == frozenset({0, 1, 2, 3})


def test_apply_without_pgrid_keeps_slice3_results_and_none_fields():
    grid, table, _pgrid = _three_family_fixture()
    result = ted_terraform.apply(grid, table, ted_terraform.validate_plan(_mixed_doc()))
    assert result.passability is None and result.expected_codes is None
    assert result.selected_heightfield == result.selected_union


def test_apply_with_a_passability_plan_and_no_pgrid_is_a_contract_error():
    grid, table, _pgrid = _three_family_fixture()
    with pytest.raises(ValueError, match="passability plan requires the passability grid"):
        ted_terraform.apply(grid, table, ted_terraform.validate_plan({"operations": [PASS_ALL]}))
