import copy
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures as fx
from eaw_formats import ted_sculpt, ted_terrain
from eaw_formats.ted_format import RawBody, TedParseError, parse
from eaw_formats.ted_populate import PlanError, PopulateRefusal
from ted_fixtures import height_grid, land_map


def _doc(operations):
    return {"operations": operations}


def _grid(width, height):
    return ted_terrain.read_height_grid(parse(
        land_map(grid=height_grid(width, height, [0] * (width * height)))))


def _valid_rect():
    return {
        "shape": "rect", "x_min": -20, "y_min": -10,
        "x_max": 20, "y_max": 10,
    }


def _valid_circle():
    return {"shape": "circle", "x": 10, "y": 20, "radius": 5}


def _operation(*, op="set", region=None, height=0.0):
    return {"op": op, "region": _valid_rect() if region is None else region,
            "height": height}


def test_validate_plan_accepts_three_operations_and_stores_float64_values():
    plan = ted_sculpt.validate_plan(_doc([
        _operation(op="set", region=_valid_rect(), height=0),
        _operation(op="raise", region=_valid_circle(), height=12.5),
        _operation(op="lower", region={
            "shape": "rect", "x_min": 20, "y_min": 0,
            "x_max": 40, "y_max": 20,
        }, height=-4),
    ]))

    for operation in plan.operations:
        assert type(operation.height) is float
        if isinstance(operation.region, ted_sculpt.RectRegion):
            assert all(
                type(value) is float
                for value in (
                    operation.region.x_min, operation.region.y_min,
                    operation.region.x_max, operation.region.y_max,
                )
            )
        else:
            assert isinstance(operation.region, ted_sculpt.CircleRegion)
            assert all(
                type(value) is float
                for value in (
                    operation.region.x, operation.region.y,
                    operation.region.radius,
                )
            )

    assert isinstance(plan, ted_sculpt.SculptPlan)
    assert plan.operations == (
        ted_sculpt.Operation(
            op="set",
            region=ted_sculpt.RectRegion(
                x_min=-20.0, y_min=-10.0, x_max=20.0, y_max=10.0),
            height=0.0),
        ted_sculpt.Operation(
            op="raise",
            region=ted_sculpt.CircleRegion(x=10.0, y=20.0, radius=5.0),
            height=12.5),
        ted_sculpt.Operation(
            op="lower",
            region=ted_sculpt.RectRegion(
                x_min=20.0, y_min=0.0, x_max=40.0, y_max=20.0),
            height=-4.0),
    )


@pytest.mark.parametrize("label, doc", [
    ("plan-not-object", []),
    ("missing-operations", {}),
    ("extra-root-key", {"operations": [_operation()], "extra": 1}),
    ("operations-not-list", _doc({})),
    ("operations-empty", _doc([])),
])
def test_validate_plan_rejects_invalid_root_documents(label, doc):
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.validate_plan(doc)
    assert excinfo.value.error_class == "invalid-plan"


@pytest.mark.parametrize("label, operation", [
    ("operation-not-object", 7),
    ("operation-missing-op", {"region": _valid_rect(), "height": 0}),
    ("operation-missing-region", {"op": "set", "height": 0}),
    ("operation-missing-height", {"op": "set", "region": _valid_rect()}),
    ("operation-extra-key", {**_operation(), "extra": 1}),
    ("unknown-operation", _operation(op="tilt")),
    ("operation-not-string", _operation(op=1)),
])
def test_validate_plan_rejects_invalid_operations(label, operation):
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.validate_plan(_doc([operation]))
    assert excinfo.value.error_class == "invalid-plan"
    assert "operations[0]" in str(excinfo.value)


@pytest.mark.parametrize("label, region", [
    ("region-not-object", 7),
    ("region-missing-shape", {"x": 0, "y": 0, "radius": 1}),
    ("unknown-shape", {"shape": "triangle", "x": 0, "y": 0, "radius": 1}),
    ("shape-not-string", {"shape": 1, "x": 0, "y": 0, "radius": 1}),
    ("rect-missing-x-min", {"shape": "rect", "y_min": 0, "x_max": 1, "y_max": 1}),
    ("rect-extra-key", {**_valid_rect(), "radius": 1}),
    ("circle-missing-radius", {"shape": "circle", "x": 0, "y": 0}),
    ("circle-extra-key", {**_valid_circle(), "x_min": 0}),
])
def test_validate_plan_rejects_invalid_regions(label, region):
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.validate_plan(_doc([_operation(region=region)]))
    assert excinfo.value.error_class == "invalid-plan"
    assert "operations[0]" in str(excinfo.value)


@pytest.mark.parametrize("field, value", [
    ("height", True),
    ("height", "0"),
    ("height", math.nan),
    ("height", math.inf),
    ("height", -math.inf),
    ("height", 10 ** 400),
    ("x_min", False),
    ("y_min", "0"),
    ("x_max", math.nan),
    ("y_max", math.inf),
    ("x", True),
    ("y", -math.inf),
    ("radius", 10 ** 400),
])
def test_validate_plan_rejects_nonfinite_or_non_numeric_values(field, value):
    region = _valid_circle() if field in {"x", "y", "radius"} else _valid_rect()
    if field == "height":
        operation = _operation(region=region, height=value)
    else:
        region[field] = value
        operation = _operation(region=region)
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.validate_plan(_doc([operation]))
    assert excinfo.value.error_class == "invalid-plan"
    assert "operations[0]" in str(excinfo.value)
    assert field in str(excinfo.value)


@pytest.mark.parametrize("region", [
    {"shape": "rect", "x_min": 2, "y_min": 0, "x_max": 1, "y_max": 1},
    {"shape": "rect", "x_min": 0, "y_min": 2, "x_max": 1, "y_max": 1},
    {"shape": "circle", "x": 0, "y": 0, "radius": 0},
    {"shape": "circle", "x": 0, "y": 0, "radius": -1},
])
def test_validate_plan_rejects_invalid_region_bounds(region):
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.validate_plan(_doc([_operation(region=region)]))
    assert excinfo.value.error_class == "invalid-plan"
    assert "operations[0]" in str(excinfo.value)


def test_rasterize_region_includes_rectangle_boundaries():
    grid = _grid(3, 3)
    region = ted_sculpt.RectRegion(x_min=20, y_min=20, x_max=40, y_max=40)
    assert ted_sculpt.rasterize_region(grid, region) == frozenset({4, 5, 7, 8})


def test_rasterize_region_includes_circle_boundary_samples():
    grid = _grid(3, 3)
    circle = ted_sculpt.CircleRegion(x=20, y=20, radius=20)
    assert ted_sculpt.rasterize_region(grid, circle) == frozenset({1, 3, 4, 5, 7})


def test_circle_large_finite_distance_uses_hypot_not_squared_distance():
    grid = _grid(2, 2)
    circle = ted_sculpt.CircleRegion(x=1e308, y=1e308, radius=1.4e308)
    selected = ted_sculpt.rasterize_region(grid, circle)
    assert 0 not in selected


def test_rasterize_region_allows_empty_selection():
    grid = _grid(2, 2)
    region = ted_sculpt.RectRegion(
        x_min=100, y_min=100, x_max=120, y_max=120)
    assert ted_sculpt.rasterize_region(grid, region) == frozenset()


def test_load_plan_rejects_unreadable_file(tmp_path):
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.load_plan(tmp_path / "missing.json")
    assert excinfo.value.error_class == "invalid-plan"


def test_load_plan_rejects_json_syntax(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"operations": [}', encoding="utf-8")
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.load_plan(path)
    assert excinfo.value.error_class == "invalid-plan"


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_load_plan_rejects_json_nonfinite_constants(tmp_path, literal):
    path = tmp_path / "nonfinite.json"
    path.write_text(
        '{"operations": [{"op": "set", "region": '
        '{"shape": "rect", "x_min": 0, "y_min": 0, '
        '"x_max": 1, "y_max": 1}, "height": %s}]}' % literal,
        encoding="utf-8")
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.load_plan(path)
    assert excinfo.value.error_class == "invalid-plan"


def test_load_plan_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "bad-utf8.json"
    path.write_bytes(b'{"operations": \xff}')
    with pytest.raises(PlanError) as excinfo:
        ted_sculpt.load_plan(path)
    assert excinfo.value.error_class == "invalid-plan"


def _grid_with_samples(width, height, samples):
    return ted_terrain.read_height_grid(parse(
        land_map(grid=height_grid(width, height, samples))))


def _full_rect():
    return {"shape": "rect", "x_min": -1.0, "y_min": -1.0,
            "x_max": 100.0, "y_max": 100.0}


def test_apply_operations_set_reports_per_operation_and_global_accounting():
    grid = _grid_with_samples(2, 2, [1, 2, 3, 4])
    region = {"shape": "rect", "x_min": -1.0, "y_min": -1.0,
              "x_max": 20.0, "y_max": 1.0}
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": region, "height": 5 * ted_terrain.HEIGHT_SCALE},
    ]))

    result = ted_sculpt.apply_operations(grid, plan)

    assert result.new_s16 == (5, 5, 3, 4)
    assert result.selected == frozenset({0, 1})
    assert result.cells_selected == 2
    assert result.cells_changed == 2
    assert result.clamped_cells == 0
    assert result.operations == (
        ted_sculpt.OperationResult(
            op="set", region=ted_sculpt.RectRegion(-1.0, -1.0, 20.0, 1.0),
            height=5 * ted_terrain.HEIGHT_SCALE, cells_selected=2,
            cells_changed=2, clamped=0),
    )


def test_apply_operations_raise_and_lower_use_current_working_plane():
    grid = _grid_with_samples(2, 2, [10, 20, 30, 40])
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "raise", "region": _full_rect(),
         "height": 2 * ted_terrain.HEIGHT_SCALE},
        {"op": "lower", "region": _full_rect(),
         "height": 5 * ted_terrain.HEIGHT_SCALE},
    ]))

    result = ted_sculpt.apply_operations(grid, plan)

    assert result.new_s16 == (7, 17, 27, 37)
    assert [operation.cells_changed for operation in result.operations] == [4, 4]
    assert result.cells_changed == 4


def test_apply_operations_accounts_for_zero_selection():
    grid = _grid(2, 2)
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": {"shape": "rect", "x_min": 100.0,
         "y_min": 100.0, "x_max": 120.0, "y_max": 120.0}, "height": 1.0},
    ]))

    result = ted_sculpt.apply_operations(grid, plan)

    assert result.new_s16 == grid.s16_values
    assert result.selected == frozenset()
    assert (result.cells_selected, result.cells_changed, result.clamped_cells) == (0, 0, 0)
    assert result.operations[0].cells_selected == 0
    assert result.operations[0].cells_changed == 0
    assert result.operations[0].clamped == 0


def test_apply_operations_counts_selected_but_finally_unchanged_samples():
    grid = _grid_with_samples(2, 2, [5, 5, 5, 5])
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": _full_rect(),
         "height": 5 * ted_terrain.HEIGHT_SCALE},
    ]))

    result = ted_sculpt.apply_operations(grid, plan)

    assert result.cells_selected == 4
    assert result.cells_changed == 0
    assert result.operations[0].cells_changed == 0


def test_apply_operations_reports_whole_plane_world_height_ranges():
    grid = _grid_with_samples(2, 2, [-10, 0, 10, 20])
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": {"shape": "rect", "x_min": -1.0,
         "y_min": -1.0, "x_max": 1.0, "y_max": 1.0},
         "height": 5 * ted_terrain.HEIGHT_SCALE},
    ]))

    result = ted_sculpt.apply_operations(grid, plan)

    assert result.before_range == (-10 * ted_terrain.HEIGHT_SCALE,
                                   20 * ted_terrain.HEIGHT_SCALE)
    assert result.after_range == (0.0, 20 * ted_terrain.HEIGHT_SCALE)


def test_apply_operations_counts_only_final_covering_clamps_globally():
    grid = _grid(2, 2)
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": _full_rect(), "height": 1e9},
        {"op": "set", "region": _full_rect(), "height": 0.0},
    ]))

    result = ted_sculpt.apply_operations(grid, plan)

    assert [operation.clamped for operation in result.operations] == [4, 0]
    assert result.clamped_cells == 0


def test_apply_operations_returns_exact_union_for_overlapping_operations():
    grid = _grid(3, 2)
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": {"shape": "rect", "x_min": -1.0,
         "y_min": -1.0, "x_max": 20.0, "y_max": 1.0}, "height": 0.0},
        {"op": "raise", "region": {"shape": "rect", "x_min": 20.0,
         "y_min": -1.0, "x_max": 41.0, "y_max": 1.0}, "height": 1.0},
    ]))
    result = ted_sculpt.apply_operations(grid, plan)
    assert result.selected == frozenset({0, 1, 2})
    assert result.cells_selected == 3


def test_later_operation_reads_prior_saturated_integer():
    grid = _grid(2, 2)
    full = {"shape": "rect", "x_min": -1.0, "y_min": -1.0,
            "x_max": 100.0, "y_max": 100.0}
    delta = ted_terrain.HEIGHT_SCALE
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": full, "height": 1e9},
        {"op": "lower", "region": full, "height": delta},
    ]))
    result = ted_sculpt.apply_operations(grid, plan)
    expected, clamped = ted_terrain.world_z_to_s16(
        32767 * ted_terrain.HEIGHT_SCALE - delta)
    assert clamped is False
    assert result.new_s16 == (expected, expected, expected, expected)


def test_later_raise_reads_prior_negative_saturated_integer():
    grid = _grid(2, 2)
    full = {"shape": "rect", "x_min": -1.0, "y_min": -1.0,
            "x_max": 100.0, "y_max": 100.0}
    delta = ted_terrain.HEIGHT_SCALE
    plan = ted_sculpt.validate_plan(_doc([
        {"op": "set", "region": full, "height": -1e9},
        {"op": "raise", "region": full, "height": delta},
    ]))
    result = ted_sculpt.apply_operations(grid, plan)
    expected, clamped = ted_terrain.world_z_to_s16(
        -32768 * ted_terrain.HEIGHT_SCALE + delta)
    assert clamped is False
    assert result.new_s16 == (expected, expected, expected, expected)


_DIMS = (("c", 0x01), ("c", 0x101), ("c", 0x00))
_CELLS = (("c", 0x01), ("c", 0x101), ("c", 0x05))
_TERRAIN = (("c", 0x01), ("c", 0x101))


def _pair(width=2, height=2, samples=(0, 0, 0, 0),
          new_s16=(5, 5, 5, 5)):
    original = land_map(grid=height_grid(width, height, list(samples))) + b"tail"
    ted = parse(original)
    grid = ted_terrain.read_height_grid(ted)
    staged = ted_terrain.write_height_grid(ted, grid, new_s16).to_bytes(use_cache=False)
    return original, staged, grid


def _sole_cells_offset(image):
    cells = parse(image).find_all(_CELLS)
    assert len(cells) == 1 and isinstance(cells[0].body, RawBody)
    return cells[0].src_span.offset + 8


def _rewrite(image, mutate):
    ted = parse(image)
    mutate(ted)
    return ted.to_bytes(use_cache=False)


def _expect_gate(error_class, call, *, cause_type=None):
    with pytest.raises(PopulateRefusal) as excinfo:
        call()
    assert excinfo.value.error_class == error_class
    if cause_type is not None:
        assert isinstance(excinfo.value.__cause__, cause_type)


@pytest.mark.parametrize("label, selected, patch", [
    ("selected-byte-2", frozenset({0}), lambda b, off: b.__setitem__(off + 2, b[off + 2] ^ 1)),
    ("selected-byte-3", frozenset({0}), lambda b, off: b.__setitem__(off + 3, b[off + 3] ^ 1)),
    ("unselected-low", frozenset({0}), lambda b, off: b.__setitem__(off + 4, b[off + 4] ^ 1)),
    ("chunk-framing", frozenset({0}), lambda b, off: b.__setitem__(off - 4, b[off - 4] ^ 1)),
    ("file-tail", frozenset({0}), lambda b, off: b.__setitem__(-1, b[-1] ^ 1)),
])
def test_differential_gate_rejects_each_forbidden_byte_class(label, selected, patch):
    original, staged, grid = _pair(new_s16=(5, 0, 0, 0))
    bad = bytearray(staged)
    patch(bad, _sole_cells_offset(staged))
    _expect_gate("differential-gate", lambda: ted_sculpt.differential_gate(
        original, bytes(bad), selected, (5, 0, 0, 0)))


def test_differential_gate_accepts_exact_selected_low_s16_edit():
    original, staged, grid = _pair()
    ted_sculpt.differential_gate(original, staged, frozenset({0, 1, 2, 3}),
                                 (5, 5, 5, 5))


def test_differential_gate_rejects_wrong_low_s16_at_selected_sample():
    # The gate's central safety property: a SELECTED sample whose staged
    # low-16 height differs from expected_s16 must be rejected, even when
    # bytes 2-3 are preserved and every unselected sample is untouched. A
    # gate that only checked byte-2/3 preservation and unselected samples
    # would wrongly accept this real-but-wrong edit; the discriminating
    # corruption is a valid s16 (9) that is neither the original (0) nor
    # the expected value (5) at the one selected sample.
    original, staged, grid = _pair(new_s16=(5, 0, 0, 0))
    off = _sole_cells_offset(staged)
    bad = bytearray(staged)
    bad[off:off + 2] = struct.pack("<h", 9)
    assert bad[off + 2] == staged[off + 2] and bad[off + 3] == staged[off + 3]
    assert bytes(bad) != staged
    _expect_gate("differential-gate", lambda: ted_sculpt.differential_gate(
        original, bytes(bad), frozenset({0}), (5, 0, 0, 0)))


def test_differential_gate_wraps_malformed_original_as_own_refusal():
    original, staged, grid = _pair()
    malformed = struct.pack("<II", 0x01, 1)
    _expect_gate("differential-gate", lambda: ted_sculpt.differential_gate(
        malformed, staged, frozenset({0, 1, 2, 3}), (5, 5, 5, 5)),
        cause_type=TedParseError)


def test_kernel_gate_wraps_malformed_staged_and_original_as_own_refusal():
    original, staged, grid = _pair()
    malformed = struct.pack("<II", 0x01, 1)
    _expect_gate("kernel-gate", lambda: ted_sculpt.kernel_gate(original, malformed),
                 cause_type=TedParseError)
    _expect_gate("kernel-gate", lambda: ted_sculpt.kernel_gate(malformed, staged),
                 cause_type=TedParseError)


def test_kernel_gate_rejects_changed_degradation_count():
    original, staged, grid = _pair()
    objects = (("c", 0x01), ("c", 0x102))
    bad = _rewrite(staged, lambda ted: setattr(
        ted.find_all(objects)[0], "body", RawBody(b"broken")))
    _expect_gate("kernel-gate", lambda: ted_sculpt.kernel_gate(original, bad))


def test_registry_gate_rejects_duplicate_height_chunk():
    original, staged, grid = _pair()
    def duplicate(ted):
        terrain = ted.find_all(_TERRAIN)[0]
        terrain.body.children.append(copy.deepcopy(ted.find_all(_CELLS)[0]))
    bad = _rewrite(staged, duplicate)
    _expect_gate("registry-gate", lambda: ted_sculpt.registry_gate(original, bad))


def test_registry_gate_rejects_malformed_dimensions_chunk():
    original, staged, grid = _pair()
    bad = _rewrite(staged, lambda ted: setattr(ted.find_all(_DIMS)[0], "body", RawBody(b"bad")))
    _expect_gate("registry-gate", lambda: ted_sculpt.registry_gate(original, bad))


def test_registry_gate_rejects_wrong_payload_length_and_dimension_mismatch():
    original, staged, grid = _pair()
    short = _rewrite(staged, lambda ted: setattr(ted.find_all(_CELLS)[0].body, "payload", b"\x00" * 12))
    _expect_gate("registry-gate", lambda: ted_sculpt.registry_gate(original, short))
    mismatched = land_map(grid=height_grid(4, 2, [0] * 8))
    _expect_gate("registry-gate", lambda: ted_sculpt.registry_gate(original, mismatched))


def test_editor_gate_rejects_equal_product_reshuffle_and_s16_mismatch():
    staged = land_map(grid=height_grid(2, 8, list(range(16))))
    reshuffled = land_map(grid=height_grid(4, 4, list(range(16))))
    _expect_gate("editor-gate", lambda: ted_sculpt.editor_survival_check(staged, reshuffled))
    changed = _rewrite(staged, lambda ted: setattr(
        ted.find_all(_CELLS)[0].body, "payload",
        struct.pack("<16I", 99, *range(1, 16))))
    _expect_gate("editor-gate", lambda: ted_sculpt.editor_survival_check(staged, changed))


def test_editor_gate_wraps_malformed_resave_as_own_refusal():
    staged = land_map(grid=height_grid(2, 2, [0, 0, 0, 0]))
    malformed = struct.pack("<II", 0x01, 1)
    _expect_gate("editor-gate", lambda: ted_sculpt.editor_survival_check(
        staged, malformed), cause_type=TedParseError)


def test_editor_summary_reports_byte_2_and_byte_3_counts_and_hashes():
    staged = land_map(grid=height_grid(2, 2, [0, 0, 0, 0]))
    def set_editor_payload(ted):
        ted.find_all(_CELLS)[0].body.payload = struct.pack(
            "<4I", 0x10000000, 0x00200000, 0x30300000, 0x00000000)
    resaved = _rewrite(staged, set_editor_payload)
    summary = ted_sculpt.editor_survival_check(staged, resaved)
    assert summary.texture_index_changed == 2
    assert summary.light_changed == 2
    assert summary.texture_index_sha256 == hashlib.sha256(bytes((0, 0x20, 0x30, 0))).hexdigest()
    assert summary.light_sha256 == hashlib.sha256(bytes((0x10, 0, 0x30, 0))).hexdigest()


def test_validate_operation_uses_the_supplied_where_label():
    op = ted_sculpt.validate_operation(
        {"op": "raise", "region": {"shape": "circle", "x": 0, "y": 0, "radius": 5},
         "height": 1.5}, "operations[7]")
    assert op.op == "raise" and op.height == 1.5
    assert isinstance(op.region, ted_sculpt.CircleRegion)
    with pytest.raises(PlanError) as info:
        ted_sculpt.validate_operation({"op": "raise"}, "operations[7]")
    assert info.value.error_class == "invalid-plan"
    assert str(info.value) == "operations[7] must contain exactly op, region, and height"
    with pytest.raises(PlanError) as info:
        ted_sculpt.validate_operation(42, "operations[3]")
    assert str(info.value) == "operations[3] must be a JSON object"


def test_differential_gate_chunk_path_selects_a_non_heightfield_chunk():
    import struct
    codes = [1, 1, 1, 1]
    pass_chunk = fx.chunk(0x10A, b"".join(struct.pack("<I", c) for c in codes))
    original = fx.land_map(grid=fx.height_grid(2, 2), extra_terrain=pass_chunk)
    staged_codes = [1, 256, 1, 1]
    staged = fx.land_map(grid=fx.height_grid(2, 2), extra_terrain=fx.chunk(
        0x10A, b"".join(struct.pack("<I", c) for c in staged_codes)))
    path = (("c", 0x01), ("c", 0x10A))
    # correct staged file passes under the whole-element mask
    ted_sculpt.differential_gate(original, staged, frozenset({1}), staged_codes,
                                 byte_mask=0xFFFFFFFF, chunk_path=path)
    # a staged file whose PASSABILITY plane is correct but whose heightfield
    # changed one byte fails: the gate reconstructs the whole file
    cells = parse(staged).find_all((("c", 1), ("c", 0x101), ("c", 5)))[0]
    off = cells.src_span.offset + 8
    bad = bytearray(staged); bad[off] ^= 0x01
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(original, bytes(bad), frozenset({1}), staged_codes,
                                     byte_mask=0xFFFFFFFF, chunk_path=path)
    assert info.value.error_class == "differential-gate"
    # an unselected element changed fails
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(original, staged, frozenset(), staged_codes,
                                     byte_mask=0xFFFFFFFF, chunk_path=path)
    assert info.value.error_class == "differential-gate"
    # missing chunk at the path: labelled wrapper + inner message, path in colon form
    no_chunk = fx.land_map(grid=fx.height_grid(2, 2))
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(no_chunk, no_chunk, frozenset(), [], chunk_path=path)
    assert str(info.value) == ("could not validate original chunk at c:1/c:10A: "
                               "expected exactly one raw chunk at c:1/c:10A")
    # default path message unchanged
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(b"", b"", frozenset(), [])
    assert str(info.value).startswith("could not validate original heightfield: ")


# --- Phase 2B slice 5: multi-patch differential gate ------------------------

from eaw_formats import ted_passability  # noqa: E402

_PASS = (("c", 0x01), ("c", 0x10A))


def _sole_pass_offset(image):
    nodes = parse(image).find_all(_PASS)
    assert len(nodes) == 1 and isinstance(nodes[0].body, RawBody)
    return nodes[0].src_span.offset + 8


def _two_chunk_pair(new_codes=(1, 256, 1, 1)):
    """A 2x2 map with a c:10A plane; staged = heights (5,0,0,0) via the
    height writer then codes via the passability writer."""
    original = fx.land_map(grid=height_grid(2, 2, [0, 0, 0, 0]),
                           extra_terrain=fx.passability_chunk([1, 1, 1, 1])) + b"tail"
    ted = parse(original)
    grid = ted_terrain.read_height_grid(ted)
    pgrid = ted_passability.read_passability_grid(ted, grid)
    staged_ted = ted_terrain.write_height_grid(ted, grid, (5, 0, 0, 0))
    staged_ted = ted_passability.write_passability_grid(staged_ted, pgrid, new_codes)
    staged = staged_ted.to_bytes(use_cache=False)
    patches = (ted_sculpt.Patch(frozenset({0}), (5, 0, 0, 0), 0x0000FFFF, None),
               ted_sculpt.Patch(frozenset({1}), (1, 256, 1, 1), 0xFFFFFFFF, _PASS))
    return original, staged, patches


def test_patch_is_a_frozen_dataclass_with_a_default_heightfield_path():
    patch = ted_sculpt.Patch(frozenset({0}), (5,), 0x0000FFFF)
    assert patch.chunk_path is None
    with pytest.raises(Exception):
        patch.byte_mask = 0


def test_multi_gate_accepts_a_two_chunk_staging():
    original, staged, patches = _two_chunk_pair()
    ted_sculpt.differential_gate_multi(original, staged, patches)


def test_multi_gate_with_one_patch_equals_the_single_gate_on_a_pass():
    original, staged, _grid = _pair()
    ted_sculpt.differential_gate(original, staged, frozenset({0, 1, 2, 3}), (5, 5, 5, 5))
    ted_sculpt.differential_gate_multi(
        original, staged, (ted_sculpt.Patch(frozenset({0, 1, 2, 3}), (5, 5, 5, 5), 0x0000FFFF),))


@pytest.mark.parametrize("label, selected, patch", [
    ("selected-byte-2", frozenset({0}), lambda b, off: b.__setitem__(off + 2, b[off + 2] ^ 1)),
    ("selected-byte-3", frozenset({0}), lambda b, off: b.__setitem__(off + 3, b[off + 3] ^ 1)),
    ("unselected-low", frozenset({0}), lambda b, off: b.__setitem__(off + 4, b[off + 4] ^ 1)),
    ("chunk-framing", frozenset({0}), lambda b, off: b.__setitem__(off - 4, b[off - 4] ^ 1)),
    ("file-tail", frozenset({0}), lambda b, off: b.__setitem__(-1, b[-1] ^ 1)),
])
def test_single_gate_and_one_patch_multi_gate_refuse_identically(label, selected, patch):
    original, staged, grid = _pair(new_s16=(5, 0, 0, 0))
    bad = bytearray(staged)
    patch(bad, _sole_cells_offset(staged))
    with pytest.raises(PopulateRefusal) as single:
        ted_sculpt.differential_gate(original, bytes(bad), selected, (5, 0, 0, 0))
    with pytest.raises(PopulateRefusal) as multi:
        ted_sculpt.differential_gate_multi(
            original, bytes(bad), (ted_sculpt.Patch(selected, (5, 0, 0, 0), 0x0000FFFF, None),))
    assert (single.value.error_class, str(single.value)) == (multi.value.error_class, str(multi.value))
    assert single.value.error_class == "differential-gate"


def test_single_gate_missing_chunk_message_is_unchanged():
    original, staged, _grid = _pair()
    no_pass = original  # _pair's map has no c:10A
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate(no_pass, staged, frozenset(), (0, 0, 0, 0),
                                     byte_mask=0xFFFFFFFF, chunk_path=_PASS)
    assert str(info.value) == (
        "could not validate original chunk at c:1/c:10A: "
        "expected exactly one raw chunk at c:1/c:10A")


@pytest.mark.parametrize("label, mutate", [
    ("heightfield-outside-union", lambda b, h, p: b.__setitem__(h + 4, b[h + 4] ^ 1)),
    ("selected-heightfield-byte-3", lambda b, h, p: b.__setitem__(h + 3, b[h + 3] ^ 1)),
    ("passability-outside-selection", lambda b, h, p: b.__setitem__(p, b[p] ^ 1)),
    ("file-tail", lambda b, h, p: b.__setitem__(-1, b[-1] ^ 1)),
])
def test_multi_gate_rejects_each_forbidden_byte_class_in_either_chunk(label, mutate):
    original, staged, patches = _two_chunk_pair()
    bad = bytearray(staged)
    mutate(bad, _sole_cells_offset(staged), _sole_pass_offset(staged))
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate_multi(original, bytes(bad), patches)
    assert info.value.error_class == "differential-gate"
    assert str(info.value) == "staged bytes differ outside the selected masked sample bytes"


def test_multi_gate_rejects_a_wrong_code_at_a_selected_passability_element():
    # Staged holds 128 at element 1; the patch expects 256: a real-but-wrong write.
    original, staged, patches = _two_chunk_pair(new_codes=(1, 128, 1, 1))
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate_multi(original, staged, patches)
    assert info.value.error_class == "differential-gate"


def test_multi_gate_refuses_a_patch_whose_chunk_the_original_lacks():
    original, staged, _grid = _pair()
    patches = (ted_sculpt.Patch(frozenset({0, 1, 2, 3}), (5, 5, 5, 5), 0x0000FFFF, None),
               ted_sculpt.Patch(frozenset(), (), 0xFFFFFFFF, _PASS))
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate_multi(original, staged, patches)
    assert info.value.error_class == "differential-gate"
    assert str(info.value) == (
        "could not validate original chunk at c:1/c:10A: "
        "expected exactly one raw chunk at c:1/c:10A")


def test_multi_gate_refuses_duplicate_chunk_paths_after_normalisation():
    original, staged, _grid = _pair()
    patches = (ted_sculpt.Patch(frozenset({0, 1, 2, 3}), (5, 5, 5, 5), 0x0000FFFF, None),
               ted_sculpt.Patch(frozenset(), (5, 5, 5, 5), 0x0000FFFF, _CELLS))
    with pytest.raises(PopulateRefusal) as info:
        ted_sculpt.differential_gate_multi(original, staged, patches)
    assert info.value.error_class == "differential-gate"
    assert str(info.value) == "duplicate chunk path in patch list"


def test_multi_gate_with_no_heightfield_patch_requires_the_heightfield_byte_identical():
    # Passability-only plans hand the runner one patch; any heightfield byte
    # change must then refuse, byte 3 included.
    original, staged, patches = _two_chunk_pair()
    only_pass = (patches[1],)
    with pytest.raises(PopulateRefusal):
        ted_sculpt.differential_gate_multi(original, staged, only_pass)
    ted = parse(original)
    grid = ted_terrain.read_height_grid(ted)
    pgrid = ted_passability.read_passability_grid(ted, grid)
    codes_only = ted_passability.write_passability_grid(ted, pgrid, (1, 256, 1, 1)).to_bytes(use_cache=False)
    ted_sculpt.differential_gate_multi(original, codes_only, only_pass)
