import hashlib
import struct

import pytest

from eaw_formats import ted_passability as tp
from eaw_formats import ted_sculpt, ted_terrain
from eaw_formats.ted_format import parse
from eaw_formats.ted_populate import PlanError, PopulateRefusal
from eaw_formats.ted_terrain import TerrainRefusal
import ted_fixtures as fx


def _grids(raw):
    ted = parse(raw)
    hgrid = ted_terrain.read_height_grid(ted)
    return ted, hgrid, tp.read_passability_grid(ted, hgrid)


def test_constants():
    assert tp.PASSABILITY_PATH == (("c", 0x01), ("c", 0x10A))
    assert tp.KNOWN_CODES == {0x1: "Clear", 0x2: "Steep", 0x20: "Water",
                              0x80: "InfantryOnly", 0x100: "Impassable"}
    assert tp.LEGACY_CODE == 0x4
    assert tp.PRESERVED_CODES == frozenset({0x1, 0x2, 0x4, 0x20, 0x80, 0x100})
    assert "payload_bytes" in tp.__all__


def test_reader_returns_storage_order_codes_and_is_permissive_on_values():
    codes = [1, 2, 4, 0x777, 32, 256]
    _t, hgrid, pgrid = _grids(fx.passability_map(codes, width=3, height=2))
    assert (pgrid.width, pgrid.height) == (3, 2)
    assert pgrid.codes == tuple(codes)


@pytest.mark.parametrize("extra, fragment", [
    (b"", "passability chunk (c:1/c:10A)"),
    (fx.passability_chunk([1, 1, 1]), "passability payload is 12 bytes; expected 16"),
    (fx.passability_chunk([1] * 4) * 2, "passability chunk (c:1/c:10A)"),
])
def test_reader_structural_refusals(extra, fragment):
    ted = parse(fx.passability_map(extra_terrain=extra))
    hgrid = ted_terrain.read_height_grid(ted)
    with pytest.raises(TerrainRefusal) as info:
        tp.read_passability_grid(ted, hgrid)
    assert info.value.error_class == "structure-ambiguous"
    assert fragment in str(info.value)


def test_index_laws_on_a_non_square_grid():
    width, height = 3, 2
    grid = tp.PassabilityGrid(width, height, tuple(range(6)))
    for ix in range(width):
        for iy in range(height):
            p = tp.storage_index(grid, ix, iy)
            assert p == ix * height + iy                       # registry law
            assert tp.transpose_index(width, height, iy * width + ix) == p
    images = sorted(tp.transpose_index(width, height, h) for h in range(6))
    assert images == list(range(6))                             # a permutation
    assert tp.transpose_index(3, 2, 1) == 2                     # vertex (1,0)


def test_writer_replaces_only_the_passability_payload():
    raw = fx.passability_map([1, 1, 1, 1])
    ted, hgrid, pgrid = _grids(raw)
    out = tp.write_passability_grid(ted, pgrid, [1, 256, 4, 1]).to_bytes(use_cache=False)
    assert out != raw and len(out) == len(raw)
    _t2, hgrid2, pgrid2 = _grids(out)
    assert pgrid2.codes == (1, 256, 4, 1)
    assert hgrid2.cells_u32 == hgrid.cells_u32
    # bytes outside the 16-byte payload are identical
    diff = [i for i, (a, b) in enumerate(zip(raw, out)) if a != b]
    assert diff and max(diff) - min(diff) < 16


@pytest.mark.parametrize("plane, error_class", [
    ([1, 1, 1], "invalid-passability-plane"),
    ([1, 0x777, 1, 1], "invalid-passability-code"),
    ([1, True, 1, 1], "invalid-passability-code"),
])
def test_writer_refusals(plane, error_class):
    ted, _h, pgrid = _grids(fx.passability_map([1, 1, 1, 1]))
    with pytest.raises(TerrainRefusal) as info:
        tp.write_passability_grid(ted, pgrid, plane)
    assert info.value.error_class == error_class
    if error_class == "invalid-passability-code":
        assert str(info.value) == ("passability plane entries must be one of the "
                                   "preserved codes 0x1, 0x2, 0x4, 0x20, 0x80, 0x100")


def test_writer_snapshot_mismatch():
    ted, _h, pgrid = _grids(fx.passability_map([1, 1, 1, 1]))
    stale = tp.PassabilityGrid(2, 2, (1, 2, 1, 1))
    with pytest.raises(TerrainRefusal) as info:
        tp.write_passability_grid(ted, stale, [1, 1, 1, 1])
    assert info.value.error_class == "passability-snapshot-mismatch"


_MSG = ("operations[0].code must be one of Clear, Steep, Water, InfantryOnly, "
        "Impassable (case-insensitive) or its value (1, 2, 32, 128, 256)")


def _paint(code, region=None):
    return {"operations": [{"op": "paint", "code": code, "region": region or {
        "shape": "rect", "x_min": -1, "y_min": -1, "x_max": 100, "y_max": 100}}]}


@pytest.mark.parametrize("ref, value", [
    ("Clear", 1), ("clear", 1), ("CLEAR", 1), (" clear ", 1), ("Steep", 2),
    ("water", 32), ("InfantryOnly", 128), ("impassable", 256),
    (1, 1), (2, 2), (32, 32), (128, 128), (256, 256)])
def test_code_forms_resolve(ref, value):
    plan = tp.validate_plan(_paint(ref))
    op = plan.operations[0]
    assert op.code == value and op.code_ref == ref and op.from_code is None


@pytest.mark.parametrize("ref", [4, 0, 3, 288, True, 1.0, "", "Clear2"])
def test_rejected_code_forms(ref):
    with pytest.raises(PlanError) as info:
        tp.validate_plan(_paint(ref))
    assert info.value.error_class == "invalid-plan" and str(info.value) == _MSG


@pytest.mark.parametrize("doc, fragment", [
    ({"operations": []}, "non-empty"),
    ({"operations": [{"op": "paint", "code": 1}]}, "exactly"),
    ({"operations": [{"op": "replace", "code": 1, "from": 1, "region": {
        "shape": "circle", "x": 0, "y": 0, "radius": 1}}]}, "replace from and code must differ"),
    ({"operations": [{"op": "set", "code": 1, "region": {
        "shape": "circle", "x": 0, "y": 0, "radius": 1}}]}, "'paint' or 'replace'"),
    ({"operations": [{"op": "paint", "code": 1, "region": {
        "shape": "rect", "x_min": 1, "y_min": 0, "x_max": 0, "y_max": 0}}]}, "x_min"),
])
def test_grammar_refusals(doc, fragment):
    with pytest.raises(PlanError) as info:
        tp.validate_plan(doc)
    assert info.value.error_class == "invalid-plan" and fragment in str(info.value)


def test_load_plan_message(tmp_path):
    with pytest.raises(PlanError) as info:
        tp.load_plan(tmp_path / "missing.json")
    assert str(info.value).startswith("could not load passability plan: ")


def _circle(x, y, r):
    return {"shape": "circle", "x": x, "y": y, "radius": r}


def test_kernel_paint_writes_the_transposed_selection():
    # 3x2 grid, world 20 per vertex. Circle (0,0) r=1 selects heightfield
    # sample 0 = vertex (0,0) -> storage 0; circle (20,0) r=1 selects h=1
    # = vertex (1,0) -> storage 2.
    _t, hgrid, pgrid = _grids(fx.passability_map([1] * 6, width=3, height=2))
    plan = tp.validate_plan(_paint("Impassable", _circle(20, 0, 1)))
    result = tp.apply_operations(hgrid, pgrid, plan)
    assert result.selected == frozenset({2})
    assert result.new_codes == (1, 1, 256, 1, 1, 1)
    assert (result.cells_selected, result.cells_changed, result.cells_already_target) == (1, 1, 0)
    assert result.codes_written == (256,)
    assert result.operations[0].cells_selected == 1


def test_kernel_replace_touches_only_from_matches_and_counts_already_target():
    _t, hgrid, pgrid = _grids(fx.passability_map([1, 2, 1, 1]))
    doc = {"operations": [
        {"op": "replace", "code": 256, "from": 1, "region": _circle(10, 10, 100)},
        {"op": "paint", "code": "Impassable", "region": _circle(0, 20, 1)}]}
    result = tp.apply_operations(hgrid, pgrid, tp.validate_plan(doc))
    # storage index 1 = vertex (0,1) is Steep: excluded by from; op 2 selects it
    # again by region -> it is written 256 (changed); every other vertex was
    # already written 256 by op 1, so op 2's already-target count is zero.
    assert result.new_codes == (256, 256, 256, 256)
    assert result.cells_selected == 4 and result.cells_changed == 4
    assert result.codes_written == (256,)
    assert [o.cells_changed for o in result.operations] == [3, 1]


def test_kernel_replace_region_matches_but_no_vertex_holds_from():
    # every vertex is Clear; a replace with from=Steep selects the region
    # geometrically but the from-filter drops every candidate -> 0 selected.
    _t, hgrid, pgrid = _grids(fx.passability_map([1, 1, 1, 1]))
    doc = {"operations": [
        {"op": "replace", "code": 256, "from": 2, "region": _circle(10, 10, 100)}]}
    result = tp.apply_operations(hgrid, pgrid, tp.validate_plan(doc))
    assert result.cells_selected == 0 and result.cells_changed == 0
    assert result.new_codes == pgrid.codes
    assert result.codes_written == ()
    assert result.operations[0].cells_selected == 0


def test_kernel_last_write_wins_and_codes_written_omits_unchanged():
    _t, hgrid, pgrid = _grids(fx.passability_map([1, 1, 1, 1]))
    a = {"op": "paint", "code": "Water", "region": _circle(0, 0, 1)}
    b = {"op": "paint", "code": "Clear", "region": _circle(0, 0, 1)}
    ab = tp.apply_operations(hgrid, pgrid, tp.validate_plan({"operations": [a, b]}))
    ba = tp.apply_operations(hgrid, pgrid, tp.validate_plan({"operations": [b, a]}))
    assert ab.new_codes == (1, 1, 1, 1) and ba.new_codes == (32, 1, 1, 1)
    # run-level already_target = selected - changed vs pristine: 1 - 0
    assert ab.codes_written == (1, 32) and ab.cells_already_target == 1
    only_b = tp.apply_operations(hgrid, pgrid, tp.validate_plan({"operations": [b]}))
    assert only_b.codes_written == () and only_b.cells_already_target == 1


def test_kernel_zero_selection():
    _t, hgrid, pgrid = _grids(fx.passability_map())
    result = tp.apply_operations(hgrid, pgrid, tp.validate_plan(_paint(1, _circle(900, 900, 1))))
    assert result.cells_selected == 0 and result.new_codes == pgrid.codes


def _staged(raw, plane):
    ted, _h, pgrid = _grids(raw)
    return tp.write_passability_grid(ted, pgrid, plane).to_bytes(use_cache=False)


def test_registry_gate_passes_and_refuses():
    raw = fx.passability_map([1, 1, 1, 1])
    staged = _staged(raw, [1, 256, 1, 1])
    tp.registry_gate(raw, staged)
    # heightfield byte changed: locate the c:5 payload through the parsed span
    ted = parse(staged)
    cells = ted.find_all((("c", 1), ("c", 0x101), ("c", 5)))[0]
    off = cells.src_span.offset + 8
    bad = bytearray(staged); bad[off] ^= 0x01
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, bytes(bad))
    assert info.value.error_class == "registry-gate"
    # wrong payload length surfaces through the reader
    short = fx.passability_map(extra_terrain=fx.passability_chunk([1, 1, 1]))
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, short)
    assert info.value.error_class == "registry-gate"
    assert "passability payload is 12 bytes; expected 16" in str(info.value)
    # a code outside the preserved set
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, fx.passability_map([1, 0x777, 1, 1]))
    assert info.value.error_class == "registry-gate"


def test_survival_check_passes_counts_light_and_reports_digest():
    raw = fx.passability_map([1, 1, 1, 1])
    staged = _staged(raw, [1, 256, 1, 1])
    cells = [(0xAA << 24) | i for i in range(4)]     # light differs
    resaved = fx.passability_map([1, 256, 1, 1], cells=cells)
    summary = tp.passability_survival_check(staged, resaved)
    assert summary.light_changed == 4
    assert summary.resaved_passability_sha256 == hashlib.sha256(
        tp.payload_bytes(tp.PassabilityGrid(2, 2, (1, 256, 1, 1)))).hexdigest()


@pytest.mark.parametrize("resaved, message", [
    (fx.passability_map([1, 256, 1, 1], cells=[(0xFE << 24) | 5, (0xFE << 24) | 1, (0xFE << 24) | 2, (0xFE << 24) | 3]), "editor changed height samples"),
    (fx.passability_map([1, 256, 1, 1], cells=[(0xFE << 24) | (7 << 16), (0xFE << 24) | 1, (0xFE << 24) | 2, (0xFE << 24) | 3]), "editor changed 1 texture-layer indices"),
    (fx.passability_map([1, 1, 1, 1]), "editor changed 1 passability codes; the passability write did not survive"),
    (fx.passability_map(extra_terrain=b""), "passability chunk"),
    (fx.passability_map(extra_terrain=fx.passability_chunk([1, 1, 1])), "expected 16"),
    # duplicated c:10A: the reader's structure-ambiguous refusal propagates
    # through the editor-gate under its own error class (P45).
    (fx.passability_map(extra_terrain=fx.passability_chunk([1, 1, 1, 1]) * 2),
     "passability chunk (c:1/c:10A)"),
])
def test_survival_check_refusals(resaved, message):
    staged = _staged(fx.passability_map([1, 1, 1, 1]), [1, 256, 1, 1])
    with pytest.raises(PopulateRefusal) as info:
        tp.passability_survival_check(staged, resaved)
    assert info.value.error_class == "editor-gate" and message in str(info.value)


def test_registry_gate_dimension_mismatch():
    raw = fx.passability_map([1, 1, 1, 1])                       # 2x2
    staged = fx.passability_map([1, 1, 1, 1, 1, 1], width=3, height=2)
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, staged)
    assert info.value.error_class == "registry-gate"
    assert "staged heightfield dimensions changed" in str(info.value)


def test_survival_check_dimension_mismatch():
    staged = _staged(fx.passability_map([1, 1, 1, 1]), [1, 256, 1, 1])   # 2x2
    resaved = fx.passability_map([1] * 6, width=3, height=2)
    with pytest.raises(PopulateRefusal) as info:
        tp.passability_survival_check(staged, resaved)
    assert info.value.error_class == "editor-gate"
    assert "editor changed heightfield dimensions" in str(info.value)


def test_survival_check_precedence_on_a_multi_violation_row():
    # staged: heights (0,1,2,3), layers all 0, codes (1, 256, 1, 1).
    staged = _staged(fx.passability_map([1, 1, 1, 1]), [1, 256, 1, 1])
    # heights, layers AND passability codes all differ from staged at once:
    # height precedence must win (checked first).
    resaved_all_differ = fx.passability_map(
        [1, 1, 1, 1],
        cells=[(0xFE << 24) | 99, (0xFE << 24) | (7 << 16) | 1,
               (0xFE << 24) | 2, (0xFE << 24) | 3])
    with pytest.raises(PopulateRefusal) as info:
        tp.passability_survival_check(staged, resaved_all_differ)
    assert info.value.error_class == "editor-gate"
    assert "editor changed height samples" in str(info.value)
    # heights now match staged exactly, but layers AND codes still both
    # differ: layer precedence must win over the passability check.
    resaved_layer_and_codes_differ = fx.passability_map(
        [1, 1, 1, 1],
        cells=[(0xFE << 24) | 0, (0xFE << 24) | (7 << 16) | 1,
               (0xFE << 24) | 2, (0xFE << 24) | 3])
    with pytest.raises(PopulateRefusal) as info:
        tp.passability_survival_check(staged, resaved_layer_and_codes_differ)
    assert info.value.error_class == "editor-gate"
    assert "texture-layer indices" in str(info.value)


def test_passability_flag_ships_true_with_coupling_assertion():
    # The shipped value, no monkeypatch: the flip commit of 2026-09-07 after
    # the T1/T2 waves (2026-09-06) and the movement-oracle wave (2026-09-07).
    # The module-level assert refuses a True flag over an unverified E1 frame.
    assert ted_terrain.TERRAIN_PASSABILITY_WRITE_VERIFIED is True
    assert ted_terrain.E1_OBJECT_FRAME_VERIFIED is True
    assert (not ted_terrain.TERRAIN_PASSABILITY_WRITE_VERIFIED
            or ted_terrain.E1_OBJECT_FRAME_VERIFIED)


def test_registry_gate_names_the_buffer_that_failed_to_read():
    good = fx.passability_map([1, 1, 1, 1])
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(b"", good)
    assert info.value.error_class == "registry-gate"
    assert str(info.value).startswith("could not read original map: ")
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(good, b"")
    assert info.value.error_class == "registry-gate"
    assert str(info.value).startswith("could not read staged map: ")


def test_survival_check_names_the_buffer_that_failed_to_read():
    good = fx.passability_map([1, 1, 1, 1])
    with pytest.raises(PopulateRefusal) as info:
        tp.passability_survival_check(b"", good)
    assert info.value.error_class == "editor-gate"
    assert str(info.value).startswith("could not read staged map: ")
    with pytest.raises(PopulateRefusal) as info:
        tp.passability_survival_check(good, fx.passability_map(extra_terrain=b""))
    assert info.value.error_class == "editor-gate"
    assert str(info.value).startswith("could not read editor-resaved map: ")
    assert "passability chunk (c:1/c:10A)" in str(info.value)


# --- Phase 2B slice 5: codes-only registry gate + readability -------------

def _cells_with(height_low=0, layer=0, count=4):
    return [(0xFE << 24) | (layer << 16) | (height_low + i) for i in range(count)]


def test_registry_gate_clause_order_is_dims_then_heightfield_then_codes():
    raw = fx.passability_map([1, 1, 1, 1])
    # A: a dimension change also changes cells_u32; the dims message must win.
    wider = fx.passability_map([1] * 6, width=3, height=2)
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, wider)
    assert str(info.value) == "staged heightfield dimensions changed"
    # B: same dims, one heightfield byte changed, codes preserved.
    sculpted = fx.passability_map([1, 1, 1, 1], cells=_cells_with(height_low=9))
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, sculpted)
    assert str(info.value) == "staged heightfield chunk changed"
    # C: identical heightfield, one code outside the preserved set.
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, fx.passability_map([1, 0x777, 1, 1]))
    assert str(info.value) == "staged passability code outside the preserved set"
    # A wins over C too.
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, fx.passability_map([1, 0x777, 1, 1, 1, 1], width=3, height=2))
    assert str(info.value) == "staged heightfield dimensions changed"


def test_codes_registry_gate_passes_a_sculpted_and_repainted_heightfield():
    raw = fx.passability_map([1, 1, 1, 1])
    staged = fx.passability_map([1, 256, 1, 1], cells=_cells_with(height_low=100, layer=2))
    tp.codes_registry_gate(raw, staged)                       # heightfield agnostic
    with pytest.raises(PopulateRefusal) as info:
        tp.registry_gate(raw, staged)                          # the standalone gate is not
    assert str(info.value) == "staged heightfield chunk changed"


@pytest.mark.parametrize("staged, message", [
    (fx.passability_map([1] * 6, width=3, height=2), "staged heightfield dimensions changed"),
    (fx.passability_map([1, 0x777, 1, 1]), "staged passability code outside the preserved set"),
    (fx.passability_map(extra_terrain=fx.passability_chunk([1, 1, 1])),
     "could not read staged map: passability payload is 12 bytes; expected 16"),
    (fx.passability_map(extra_terrain=b""),
     "could not read staged map: expected exactly one raw passability chunk (c:1/c:10A)"),
])
def test_codes_registry_gate_refusals(staged, message):
    raw = fx.passability_map([1, 1, 1, 1])
    with pytest.raises(PopulateRefusal) as info:
        tp.codes_registry_gate(raw, staged)
    assert info.value.error_class == "registry-gate"
    assert str(info.value) == message


def test_codes_registry_gate_names_an_unreadable_original():
    with pytest.raises(PopulateRefusal) as info:
        tp.codes_registry_gate(fx.passability_map(extra_terrain=b""), fx.passability_map())
    assert str(info.value).startswith("could not read original map: ")


@pytest.mark.parametrize("image, readable", [
    (fx.passability_map(), True),
    (fx.passability_map([1, 0x777, 1, 1]), True),                        # readable, not valid
    (fx.passability_map(extra_terrain=b""), False),                       # no chunk
    (fx.passability_map(extra_terrain=fx.passability_chunk([1, 1, 1])), False),  # wrong length
    (fx.passability_map(extra_terrain=fx.passability_chunk([1, 1, 1, 1]) * 2), False),  # duplicate
    (b"not a ted file", False),                                           # unparseable
])
def test_passability_readable_never_raises(image, readable):
    assert tp.passability_readable(image) is readable


def test_slice5_names_are_exported():
    assert {"codes_registry_gate", "passability_readable"} <= set(tp.__all__)
