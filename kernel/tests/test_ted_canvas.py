"""Kernel tests for the parametric canvas (phase 2B slice 6 design section 9)."""
import copy
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures as fx  # noqa: E402
from eaw_formats import ted_canvas as tc  # noqa: E402
from eaw_formats import ted_populate, ted_terrain  # noqa: E402
from eaw_formats.crc import eaw_crc32  # noqa: E402
from eaw_formats.ted_format import parse  # noqa: E402
from eaw_formats.ted_passability import read_passability_grid  # noqa: E402

LAW_DIMS = ((32, 32), (63, 32), (32, 63))
SMALL_BOUNDS = (40.0, 40.0, 40.0, 40.0)


def _template(m0=32, m1=32, **kwargs):
    kwargs.setdefault("bounds", SMALL_BOUNDS)
    return fx.canvas_land_template(m0, m1, **kwargs)


def _facts(raw, kind="land", mode="new"):
    ted = tc.oracle_identity_gate(raw)
    return ted, tc.validate_template(ted, kind, mode, raw=raw)


def _mint(raw, **kwargs):
    kwargs.setdefault("kind", "land")
    kwargs.setdefault("mode", "grow")
    return tc.mint_canvas(raw, **kwargs)


def _all_gates(raw, result):
    ted_populate.kernel_gate(raw, result.staged_bytes)
    tc.readback_gate(result.staged_bytes, result)
    tc.canvas_differential_gate(raw, result.staged_bytes, result.sites)
    tc.template_invariants_gate(raw, result.staged_bytes, result)


def _u32_at(raw, path, mini_id):
    node = parse(raw).find_all(path)[0]
    return [struct.unpack("<I", m.payload)[0] for m in node.body.minis
            if m.mini_id == mini_id][0]


def _mini(raw, path, mini_id):
    node = parse(raw).find_all(path)[0]
    return [m.payload for m in node.body.minis if m.mini_id == mini_id]


# --- fixtures and validation -------------------------------------------------

@pytest.mark.parametrize("dims", LAW_DIMS)
def test_fixture_round_trips_and_validates_at_law_dims(dims):
    raw = _template(*dims)
    ted, facts = _facts(raw)
    assert facts.dims == dims
    assert facts.planes.height_flat and facts.planes.height_low == 0
    assert facts.planes.rim_width == 0 and facts.planes.interior_value == 0x1
    assert facts.materialize == ()
    assert facts.header_minis == fx.CANVAS_HEADER_DEFAULT


def test_camera_stream_fixture_is_270_bytes_and_recognised():
    assert len(fx.camera_stream()) == 270
    assert tc.CAMERA_STREAM_BYTES == 270
    assert fx.CANVAS_CAMERA_IDS == tc.CAMERA_STREAM_IDS
    assert tc.CAMERA_STREAM_IDS[0x18] == 0x28 and tc.CAMERA_STREAM_IDS[0x1D] == 0x29
    assert tc.CAMERA_STREAM_IDS[-1] == 0x27
    ted = parse(_template())
    assert tc._is_camera_stream(ted.find_all(tc.CAMERA_PATH)[0])


def test_passability_histogram_and_rim_split():
    raw = _template(32, 32, rim=(2, 0x100))
    _ted, facts = _facts(raw)
    planes = facts.planes
    assert planes.rim_width == 2 and planes.rim_value == 0x100
    assert planes.interior_value == 0x1
    assert planes.passability_histogram == {0x100: 32 * 32 - 28 * 28, 0x1: 28 * 28}


@pytest.mark.parametrize("label, kwargs, mode, error_class", [
    ("raw-camera", {"camera": "raw28"}, "new", "template-invalid"),
    ("no-camera", {"camera": None}, "new", "template-invalid"),
    ("short-stream", {"camera": fx.camera_stream()[:-6]}, "new", "template-invalid"),
    ("non-flat", {"cells": [0] * 1023 + [5]}, "new", "template-invalid"),
    ("objects-on-new", {"records": (fx.modern_object_record(
        1, 7, (1.0, 1.0, 0.0), (0.0, 0.0, 0.0)),)}, "new", "template-invalid"),
    ("team-table-on-new", {"team_entries": (fx.team_entry(1),)}, "new", "template-invalid"),
    ("zones-on-new", {"zone_list": False, "camera": "42"}, "new", None),
    ("layer-slots", {"layer_slots": 63}, "new", "template-invalid"),
    ("partial-triple", {"header": (0x00, 0x01, 0x02, 0x10, 0x11, 0x12)}, "new",
     "header-fields-partial"),
    ("no-dims", {"header": (0x00, 0x01, 0x12)}, "new", "template-invalid"),
])
def test_validation_refusals(label, kwargs, mode, error_class):
    raw = _template(**kwargs)
    ted = parse(raw)
    if error_class is None:
        tc.validate_template(ted, "land", mode, raw=raw)
        return
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.validate_template(ted, "land", mode, raw=raw)
    assert info.value.error_class == error_class


def test_zone_list_present_refuses_grow_but_is_template_invalid_on_new():
    ted = parse(_template())
    zones = ted.find_all(tc.ZONES_PATH)[0]
    zones.body.payload = b"\x01" * 8
    raw = ted.to_bytes(use_cache=False)
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.validate_template(parse(raw), "land", "grow", raw=raw)
    assert info.value.error_class == "zone-list-present"
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.validate_template(parse(raw), "land", "new", raw=raw)
    assert info.value.error_class == "template-invalid"


def test_kind_mismatch_and_invalid_arguments():
    raw = _template()
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.validate_template(parse(raw), "space", "new", raw=raw)
    assert info.value.error_class == "kind-mismatch"
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.validate_template(parse(raw), "land", "shrink", raw=raw)
    assert info.value.error_class == "invalid-arguments"
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.validate_template(parse(fx.canvas_space_template()), "space", "grow")
    assert info.value.error_class == "invalid-arguments"


def test_header_materialization_plan():
    _ted, facts = _facts(_template(header=(0x00, 0x01, 0x10, 0x11)))
    assert facts.materialize == (0x02, 0x03, 0x0A, 0x12)
    _ted, facts = _facts(_template(header=(0x00, 0x01, 0x02, 0x03, 0x0A, 0x10, 0x11)))
    assert facts.materialize == (0x12,)
    _ted, facts = _facts(_template(header=(0x00, 0x01, 0x10, 0x11, 0x12)))
    assert facts.materialize == (0x02, 0x03, 0x0A)


def test_oracle_identity_gate_refuses_a_non_round_tripping_template():
    raw = _template()
    ted = parse(raw)
    # A size word that lies by bit 31 on a leaf the kernel re-encodes with
    # the bit carried is still identity; instead append a stray tail that
    # a chunk-framed root cannot own to force a mismatch: the kernel keeps
    # the tail verbatim, so use a duplicated mini id (the encoder emits it
    # identically) -- neither breaks identity. What does: a mini length
    # byte that over-runs. Build one by hand.
    bad = raw[:-1]  # truncated final mini payload
    with pytest.raises(Exception):
        tc.oracle_identity_gate(bad)
    assert tc.oracle_identity_gate(raw).to_bytes(use_cache=False) == raw


# --- dims rule -----------------------------------------------------------------

def test_dims_rule_law_range_and_exclusivity():
    _ted, facts = _facts(_template())
    assert tc.plan_land_dims("2x1", None, "new", facts) == ((63, 32), (2, 1))
    assert tc.plan_land_dims(None, "63x32", "new", facts) == ((63, 32), (2, 1))
    for patches, dims, error_class in (
            ("2x1", "63x32", "invalid-arguments"),
            (None, None, "invalid-arguments"),
            (None, "40x32", "dims-not-editor-law"),
            (None, "31x32", "dims-not-editor-law"),
            ("13x1", None, "dims-out-of-range"),
            ("0x1", None, "invalid-arguments"),
            ("ax1", None, "invalid-arguments"),
            (None, "63", "invalid-arguments")):
        with pytest.raises(tc.CanvasRefusal) as info:
            tc.plan_land_dims(patches, dims, "new", facts)
        assert info.value.error_class == error_class
    assert tc.plan_land_dims("13x1", None, "new", facts, allow_large=True) == ((404, 32), (13, 1))


def test_dims_rule_grow_monotonicity():
    _ted, facts = _facts(_template(63, 32), mode="grow")
    assert tc.plan_land_dims(None, "63x32", "grow", facts)[0] == (63, 32)
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.plan_land_dims(None, "32x32", "grow", facts)
    assert info.value.error_class == "dims-not-grow"


def test_space_extent_rule():
    assert tc.plan_space_extent("12000x8000") == (12000.0, 8000.0)
    for text, error_class in (("0x10", "extent-invalid"), ("-5x5", "extent-invalid"),
                              ("nanx5", "extent-invalid"), ("0.1x5", "extent-invalid"),
                              ("5", "extent-invalid"), ("infx5", "extent-invalid")):
        with pytest.raises(tc.CanvasRefusal) as info:
            tc.plan_space_extent(text)
        assert info.value.error_class == error_class
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.plan_space_extent(None)
    assert info.value.error_class == "invalid-arguments"


# --- transform -----------------------------------------------------------------

def test_new_at_template_dims_is_identity_under_replay_and_ff_rewrites_b3():
    raw = _template(flat=(3, 2, 0))
    result = _mint(raw, mode="new", dims=(32, 32), light="replay")
    assert result.staged_bytes == raw
    _all_gates(raw, result)
    result_ff = _mint(raw, mode="new", dims=(32, 32), light="ff")
    assert result_ff.staged_bytes != raw
    grid = ted_terrain.read_height_grid(parse(result_ff.staged_bytes))
    assert set(grid.cells_u32) == {0xFF020003}
    assert result_ff.light == {"policy": "ff", "output_b3_values": [0xFF]}
    _all_gates(raw, result_ff)


def test_new_at_other_dims_is_the_template_block_resized(monkeypatch):
    # C1-0 (a), 2026-09-17: File > New at p x q is the default product
    # resized -- grow on one axis, crop on the other, one law.
    raw = _template(32, 32, rim=(2, 0x100))
    result = _mint(raw, mode="new", dims=(63, 32), light="replay", rim="keep")
    _all_gates(raw, result)
    staged = parse(result.staged_bytes)
    grid = ted_terrain.read_height_grid(staged)
    assert (grid.width, grid.height) == (63, 32)
    assert set(grid.cells_u32[:32]) == {grid.cells_u32[0]}
    assert grid.cells_u32[32:63] == (tc.RESIZE_FILL_HEIGHT,) * 31
    codes = read_passability_grid(staged, grid).codes
    assert codes[0] == 0x100 and codes[2 * 32 + 2] == 0x1 and codes[31 * 32 + 5] == 0x100
    assert codes[32 * 32] == 0x1 and set(codes[32 * 32:]) == {0x1}
    assert result.transform["cells_filled"] == 31 * 32
    # Shrink on x, grow on y: the left/top rim survives, the right rim is cropped.
    result = _mint(raw, mode="new", dims=(16, 63), light="replay", rim="keep")
    _all_gates(raw, result)
    staged = parse(result.staged_bytes)
    grid = ted_terrain.read_height_grid(staged)
    codes = read_passability_grid(staged, grid).codes
    assert codes[0] == 0x100 and codes[15 * 63 + 5] == 0x1 and codes[5 * 63 + 31] == 0x100
    assert codes[5 * 63 + 32] == 0x1
    assert result.transform["cells_filled"] == 16 * 63 - 16 * 32
    monkeypatch.setattr(tc, "FRESH_FILL", None)
    with pytest.raises(tc.CanvasRefusal) as info:
        _mint(raw, mode="new", dims=(63, 32))
    assert info.value.error_class == "fresh-fill-unmeasured"


def test_grow_copies_the_origin_region_and_fills_by_the_measured_constants():
    m0, m1 = 32, 32
    cells = [(0x10 << 24) | (1 << 16) | (iy * m0 + ix) for iy in range(m1) for ix in range(m0)]
    codes = [0x1] * (m0 * m1)
    codes[5 * m1 + 7] = 0x20            # storage order ix*m1+iy: (ix=5, iy=7)
    raw = _template(m0, m1, cells=cells, codes=codes)
    result = _mint(raw, dims=(63, 63), light="replay")
    _all_gates(raw, result)
    staged = parse(result.staged_bytes)
    grid = ted_terrain.read_height_grid(staged)
    assert (grid.width, grid.height) == (63, 63)
    for iy in range(63):
        for ix in range(63):
            value = grid.cells_u32[iy * 63 + ix]
            if ix < m0 and iy < m1:
                assert value == cells[iy * m0 + ix]
            else:
                assert value == tc.RESIZE_FILL_HEIGHT
    pgrid = read_passability_grid(staged, grid)
    assert pgrid.codes[5 * 63 + 7] == 0x20
    assert sum(1 for c in pgrid.codes if c == 0x20) == 1
    assert set(pgrid.codes) == {0x1, 0x20}
    assert result.transform == {
        "cells_in": 1024, "cells_out": 3969, "cells_filled": 2945,
        "fill_height_u32": tc.RESIZE_FILL_HEIGHT, "fill_code": tc.RESIZE_FILL_CODE,
        "c2_rebuilt": False,
        "rim": {"policy": "clear", "cells_cleared": 0, "from_code": None, "to_code": None}}
    assert result.light["output_b3_values"] == [0x10, 0xFF]


def test_rim_clear_opens_the_interior_ring_and_keeps_the_output_border():
    # OBSERVED 2026-09-18 (C2 residuals): the editor leaves the template rim
    # in place on a grow, an interior ring a squad cannot cross. `clear` (the
    # default) rewrites the now-interior band to the interior code; the band
    # cells still within rim_width of the OUTPUT border stay.
    raw = _template(32, 32, rim=(2, 0x100))
    kept = _mint(raw, dims=(63, 63), rim="keep")
    cleared = _mint(raw, dims=(63, 63))
    _all_gates(raw, kept)
    _all_gates(raw, cleared)
    k = read_passability_grid(parse(kept.staged_bytes),
                              ted_terrain.read_height_grid(parse(kept.staged_bytes))).codes
    c = read_passability_grid(parse(cleared.staged_bytes),
                              ted_terrain.read_height_grid(parse(cleared.staged_bytes))).codes
    at = lambda ix, iy: ix * 63 + iy                       # noqa: E731
    assert k[at(31, 10)] == 0x100 and k[at(10, 30)] == 0x100   # editor law: the ring stays
    assert c[at(31, 10)] == 0x1 and c[at(30, 10)] == 0x1       # right ring opened
    assert c[at(10, 31)] == 0x1 and c[at(10, 30)] == 0x1       # top ring opened
    assert c[at(0, 10)] == 0x100 and c[at(10, 1)] == 0x100     # still the output border
    assert c[at(31, 0)] == 0x100 and c[at(1, 31)] == 0x100     # band cells on the border
    expected = sum(1 for ix in range(32) for iy in range(32)
                   if min(ix, iy, 31 - ix, 31 - iy) < 2 and min(ix, iy) >= 2)
    assert cleared.transform["rim"] == {"policy": "clear", "cells_cleared": expected,
                                        "from_code": 0x100, "to_code": 0x1}
    assert kept.transform["rim"] == {"policy": "keep", "cells_cleared": 0,
                                     "from_code": None, "to_code": None}
    assert sum(1 for a, b in zip(k, c) if a != b) == expected
    # one axis grows: only that axis' ring turns interior
    one = _mint(raw, dims=(63, 32))
    o = read_passability_grid(parse(one.staged_bytes),
                              ted_terrain.read_height_grid(parse(one.staged_bytes))).codes
    assert o[31 * 32 + 10] == 0x1 and o[10 * 32 + 31] == 0x100 and o[31 * 32 + 31] == 0x100
    # identity and a pure shrink clear nothing
    assert _mint(raw, dims=(32, 32)).transform["rim"]["cells_cleared"] == 0
    assert _mint(raw, mode="new", dims=(16, 16)).transform["rim"]["cells_cleared"] == 0
    with pytest.raises(tc.CanvasRefusal) as info:
        _mint(raw, dims=(63, 63), rim="move")
    assert info.value.error_class == "invalid-arguments"


def test_grow_at_template_dims_is_identity_under_replay():
    raw = _template(63, 32)
    result = _mint(raw, dims=(63, 32), light="replay")
    assert result.staged_bytes == raw
    _all_gates(raw, result)


def test_light_ff_makes_the_heightfield_a_full_replace_site():
    raw = _template()
    result = _mint(raw, dims=(32, 32), light="ff")
    labels = [s.label for s in result.sites]
    assert "c:1/c:101/c:5" in labels and "c:1/c:10A" in labels
    _all_gates(raw, result)


# --- bakes ---------------------------------------------------------------------

def test_bakes_dims_world_margins_and_camera():
    raw = _template(32, 32, bounds=(40.0, 60.0, 80.0, 100.0), camera_target=(310.0, 155.0, 0.0))
    result = _mint(raw, dims=(63, 94), light="replay")
    _all_gates(raw, result)
    staged = result.staged_bytes
    assert _u32_at(staged, tc.TERRAIN_DIMS_PATH, 0x00) == 63
    assert _u32_at(staged, tc.TERRAIN_DIMS_PATH, 0x01) == 94
    assert _u32_at(staged, tc.TERRAIN_DIMS_PATH, 0x04) == 63 * 94
    assert _u32_at(staged, tc.TERRAIN_DIMS_PATH, 0x05) == 64
    assert _mini(staged, tc.HEADER_PATH, 0x10) == [struct.pack("<f", 1260.0)]
    assert _mini(staged, tc.HEADER_PATH, 0x11) == [struct.pack("<f", 1880.0)]
    assert _mini(staged, tc.BOUNDS_PATH, 0x05) == [struct.pack("<fff", 40.0, 60.0, 0.0)]
    assert _mini(staged, tc.BOUNDS_PATH, 0x06) == [struct.pack("<fff", 1180.0, 1780.0, 0.0)]
    target = struct.pack("<fff", 310.0, 155.0, 0.0)   # never rescaled (C1-0 (a))
    assert _mini(staged, tc.CAMERA_PATH, 0x02) == [target]
    assert _mini(staged, tc.CAMERA_PATH, 0x16) == [target]
    assert _mini(staged, tc.CAMERA_PATH, 0x03) == _mini(raw, tc.CAMERA_PATH, 0x03)
    assert result.baked["margins"] == {"left": 40.0, "bottom": 60.0, "right": 80.0, "top": 100.0}
    assert result.baked["world_dims"] == [1260.0, 1880.0]


def test_header_minis_materialized_in_fixed_order_at_the_end():
    raw = _template(header=(0x00, 0x01, 0x10, 0x11))
    result = _mint(raw, dims=(63, 63))
    _all_gates(raw, result)
    header = parse(result.staged_bytes).find_all(tc.HEADER_PATH)[0]
    ids = [m.mini_id for m in header.body.minis]
    assert ids == [0x00, 0x01, 0x10, 0x11, 0x02, 0x03, 0x0A, 0x12]
    payloads = {m.mini_id: m.payload for m in header.body.minis}
    assert payloads[0x02] == struct.pack("<I", 2)
    assert payloads[0x03] == struct.pack("<I", 5)
    assert payloads[0x0A] == b"\x00\x00"
    assert payloads[0x12] == b"\x00"
    assert result.baked["inserted_minis"] == ["0x02", "0x03", "0x0a", "0x12"]
    assert len(result.staged_bytes) - len(raw) == (
        (63 * 63 - 32 * 32) * 4 * 2 + 6 + 6 + 4 + 3)
    # 0x0B is never inserted.
    assert 0x0B not in ids


def test_present_header_minis_are_preserved_not_reordered():
    raw = _template(header=(0x00, 0x01, 0x12, 0x10, 0x11, 0x02, 0x03, 0x0A))
    result = _mint(raw, dims=(32, 32))
    header = parse(result.staged_bytes).find_all(tc.HEADER_PATH)[0]
    assert [m.mini_id for m in header.body.minis] == [0x00, 0x01, 0x12, 0x10, 0x11, 0x02, 0x03, 0x0A]
    _all_gates(raw, result)


# --- team table ------------------------------------------------------------------

_MARKER = "Team_00_Base_Position_Marker"


NO_0B_HEADER = (0x00, 0x01, 0x02, 0x03, 0x0A, 0x10, 0x11, 0x12)


def _teamed_template(m0=32, m1=32, *, stale=True, **kwargs):
    rec = fx.modern_object_record(7, eaw_crc32(_MARKER), (100.0, 120.0, 0.0),
                                  (0.0, 0.0, 0.0))
    prop = fx.modern_object_record(8, eaw_crc32("PROP_TREE"), (10.0, 10.0, 0.0),
                                   (0.0, 0.0, 0.0))
    entry = fx.team_entry(7, key=eaw_crc32(_MARKER),
                          vec=(100.0 / 640, 120.0 / 640) if stale else (0.0, 0.0))
    return _template(m0, m1, records=(rec, prop), team_entries=(entry,), **kwargs)


def test_grow_rebuilds_the_team_table_by_the_new_denominators():
    raw = _teamed_template()
    result = _mint(raw, dims=(63, 32), light="replay")
    _all_gates(raw, result)
    assert result.team_table == "rebuilt" and result.transform["c2_rebuilt"]
    table = [r for r in parse(result.staged_bytes).roots if r.type_id == 0x02][0]
    assert len(table.body.children) == 1
    payloads = {m.mini_id: m.payload for m in table.body.children[0].body.minis}
    assert payloads[0x0C] == struct.pack("<I", 7)
    assert payloads[0x0E] == struct.pack("<f", tc._f32(100.0 / 1260.0))
    assert payloads[0x0F] == struct.pack("<f", tc._f32(120.0 / 640.0))
    site = [s for s in result.sites if s.kind == "team_table"][0]
    assert site.before_len == 32 and len(site.payload) == 32
    # Object records are untouched (E1: world units, origin 0).
    assert parse(raw).find_all(tc.OBJECT_LIST_PATH)[0].src_span.length == \
        parse(result.staged_bytes).find_all(tc.OBJECT_LIST_PATH)[0].src_span.length


def test_grow_without_a_root_table_never_creates_one():
    rec = fx.modern_object_record(7, eaw_crc32(_MARKER), (100.0, 120.0, 0.0),
                                  (0.0, 0.0, 0.0))
    raw = _template(records=(rec,))
    result = _mint(raw, dims=(63, 32))
    _all_gates(raw, result)
    assert result.team_table == "absent"
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x01]


def test_grow_with_a_table_that_would_empty_drops_it():
    # DECOMPILED 2026-10-13: FUN_140078cc0 writes root c:2 only when it has
    # entries, so a rebuild with no team-assignable record removes the root.
    prop = fx.modern_object_record(8, eaw_crc32("PROP_TREE"), (10.0, 10.0, 0.0),
                                   (0.0, 0.0, 0.0))
    raw = _template(records=(prop,), team_entries=(fx.team_entry(8),))
    result = _mint(raw, dims=(63, 32))
    assert not [r for r in parse(result.staged_bytes).roots if r.type_id == 2]


def test_pack_team_table_law():
    packed = tc.pack_team_table(((b"\x07\x00\x00\x00", b"\x01\x02\x03\x04",
                                  b"\x00\x00\x80\x3f", b"\x00\x00\x00\x3f"),))
    assert packed == (b"\x0b\x00\x00\x00\x18\x00\x00\x00"
                      b"\x0c\x04\x07\x00\x00\x00\x0d\x04\x01\x02\x03\x04"
                      b"\x0e\x04\x00\x00\x80\x3f\x0f\x04\x00\x00\x00\x3f")


# --- differential gate ------------------------------------------------------------

def test_differential_gate_three_shift_case_and_perturbations():
    raw = _template(header=(0x00, 0x01, 0x10, 0x11))
    result = _mint(raw, dims=(63, 63))
    staged = result.staged_bytes
    tc.canvas_differential_gate(raw, staged, result.sites)
    # Any one-byte perturbation refuses, including size words.
    for offset in (4, 8 + 2, len(staged) // 2, len(staged) - 1):
        bad = bytearray(staged)
        bad[offset] ^= 0x01
        with pytest.raises(tc.CanvasRefusal) as info:
            tc.canvas_differential_gate(raw, bytes(bad), result.sites)
        assert info.value.error_class == "differential-gate"
    # A dropped site refuses.
    with pytest.raises(tc.CanvasRefusal):
        tc.canvas_differential_gate(raw, staged, result.sites[:-1])
    # A grown template that also carries a rebuilt c:2 (root size word).
    teamed = _teamed_template()
    result = _mint(teamed, dims=(63, 63))
    tc.canvas_differential_gate(teamed, result.staged_bytes, result.sites)


def test_differential_gate_never_serializes(monkeypatch):
    raw = _template()
    result = _mint(raw, dims=(63, 32))
    calls = []
    from eaw_formats import ted_format

    def boom(self, *, use_cache=False):
        calls.append(use_cache)
        raise AssertionError("to_bytes called inside the differential gate")
    monkeypatch.setattr(ted_format.TedFile, "to_bytes", boom)
    tc.canvas_differential_gate(raw, result.staged_bytes, result.sites)
    assert calls == []


def test_differential_gate_refuses_a_length_changing_mini_site():
    raw = _template()
    result = _mint(raw, dims=(32, 32), light="replay")
    bad_sites = list(result.sites)
    site = [s for s in bad_sites if s.kind == "mini"][0]
    bad_sites[bad_sites.index(site)] = tc.Site(
        "mini", site.path, site.mini_id, site.payload + b"\x00", site.before_len)
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.canvas_differential_gate(raw, result.staged_bytes, bad_sites)
    assert info.value.error_class == "differential-gate"


# --- readback / invariants --------------------------------------------------------

def test_readback_gate_refuses_a_code_outside_the_measured_set():
    raw = _template()
    result = _mint(raw, dims=(63, 32))
    staged = parse(result.staged_bytes)
    node = staged.find_all(tc.PASSABILITY_PATH)[0]
    payload = bytearray(node.body.payload)
    payload[0:4] = struct.pack("<I", 0x100)
    node.body.payload = bytes(payload)
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.readback_gate(staged.to_bytes(use_cache=False), result)
    assert info.value.error_class == "registry-gate"


def test_template_invariants_gate_refuses_a_changed_object_list_or_root_order():
    raw = _teamed_template()
    result = _mint(raw, dims=(63, 32))
    staged = parse(result.staged_bytes)
    staged.roots.reverse()
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.template_invariants_gate(raw, staged.to_bytes(use_cache=False), result)
    assert info.value.error_class == "template-invariants"
    staged = parse(result.staged_bytes)
    staged.find_all(tc.OBJECT_LIST_PATH)[0].body.children.pop()
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.template_invariants_gate(raw, staged.to_bytes(use_cache=False), result)
    assert info.value.error_class == "template-invariants"


# --- space --------------------------------------------------------------------------

def test_space_mint_bakes_dims_bounds_and_camera_target():
    raw = fx.canvas_space_template((10000.0, 10000.0), inset=(400.0, 600.0))
    ted = tc.oracle_identity_gate(raw)
    facts = tc.validate_template(ted, "space", "new", raw=raw)
    assert facts.extent == (10000.0, 10000.0) and facts.planes is None
    blob = bytearray(ted.find_all(tc.SPACE_CAMERA_PATH)[0].body.payload)
    blob[14:26] = struct.pack("<fff", 1000.0, -500.0, 0.0)
    raw = fx.canvas_space_template((10000.0, 10000.0), inset=(400.0, 600.0), camera=bytes(blob))
    result = tc.mint_canvas(raw, mode="new", kind="space", extent=(12000.0, 8000.0))
    _all_gates(raw, result)
    staged = result.staged_bytes
    assert _mini(staged, tc.HEADER_PATH, 0x10) == [struct.pack("<f", 12000.0)]
    assert _mini(staged, tc.BOUNDS_PATH, 0x04) == [struct.pack("<fff", -6000.0, -4000.0, -5000.0)]
    assert _mini(staged, tc.BOUNDS_PATH, 0x05) == [struct.pack("<fff", 6000.0, 4000.0, 5000.0)]
    assert _mini(staged, tc.BOUNDS_PATH, 0x07) == [struct.pack("<fff", -5600.0, -3400.0, 0.0)]
    assert _mini(staged, tc.BOUNDS_PATH, 0x08) == [struct.pack("<fff", 5600.0, 3400.0, 0.0)]
    new_blob = parse(staged).find_all(tc.SPACE_CAMERA_PATH)[0].body.payload
    assert new_blob == bytes(blob)   # the target is never rescaled (C1-0 (a))
    identity = tc.mint_canvas(raw, mode="new", kind="space", extent=(10000.0, 10000.0))
    assert identity.staged_bytes == raw


@pytest.mark.parametrize("mutate, error_class", [
    (lambda t: t.find_all(tc.SPACE_CAMERA_PATH)[0].body.__setattr__(
        "payload", b"\x00" * 270), "template-invalid"),
    (lambda t: t.find_all(tc.SPACE_CAMERA_PATH)[0].body.__setattr__(
        "payload", fx.camera_stream()[:-2]), "template-invalid"),
    (lambda t: t.find_all((("c", 0x01), ("c", 0x103)))[0].body.minis.pop(), "template-invalid"),
])
def test_space_validation_refusals(mutate, error_class):
    ted = parse(fx.canvas_space_template())
    mutate(ted)
    raw = ted.to_bytes(use_cache=False)
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.validate_template(parse(raw), "space", "new", raw=raw)
    assert info.value.error_class == error_class


# --- survival check ---------------------------------------------------------------------

def _resave(raw, mutate):
    ted = parse(raw)
    mutate(ted)
    return ted.to_bytes(use_cache=False)


def test_survival_check_tolerates_the_known_editor_churn():
    raw = _teamed_template(header=NO_0B_HEADER)
    staged = _mint(raw, dims=(63, 32)).staged_bytes

    def churn(ted):
        header = ted.find_all(tc.HEADER_PATH)[0]
        header.body.minis.append(copy.deepcopy(header.body.minis[-1]))
        header.body.minis[-1].mini_id = 0x0B
        header.body.minis[-1].payload = b"\x01"
        camera = ted.find_all(tc.CAMERA_PATH)[0]
        for m in camera.body.minis:
            if m.mini_id == 0x1F:
                m.payload = b"\x07\x00\x00\x00"
            if m.mini_id == 0x16:
                m.payload = b"\x00" * 12
        ted.find_all(tc.OBJECT_LIST_PATH)[0].body.children.reverse()
        table = [r for r in ted.roots if r.type_id == 0x02][0]
        table.body.children[0].body.minis[3].payload = b"\x00\x00\x00\x3f"

    changes = tc.canvas_survival_check(staged, _resave(staged, churn))
    assert changes["header_minis_inserted"] == ["0x0b"]
    assert changes["list_reversed"] is True
    assert changes["c2_regenerated"] is True
    assert changes["records_reencoded"] == 0
    assert "c:2" in changes["masked_sites"]
    assert changes["camera_sites"] == ["c:1/c:10C/m:0x1f"]   # the fixture target is already 0


def test_survival_check_records_the_load_camera_refit():
    # C1 (2026-09-17): the load re-fits 0x02/0x16 and the 0x12/0x14/0x15 constants.
    raw = _template()
    staged = _mint(raw, dims=(63, 32)).staged_bytes

    def refit(ted):
        for m in ted.find_all(tc.CAMERA_PATH)[0].body.minis:
            if m.mini_id in (0x02, 0x16):
                m.payload = struct.pack("<fff", 640.0, 640.0, 0.0)
            elif m.mini_id in (0x12, 0x14, 0x15):
                m.payload = struct.pack("<f", 50.0)
    changes = tc.canvas_survival_check(staged, _resave(staged, refit))
    assert changes["camera_sites"] == ["c:1/c:10C/m:0x02", "c:1/c:10C/m:0x12",
                                       "c:1/c:10C/m:0x14", "c:1/c:10C/m:0x15",
                                       "c:1/c:10C/m:0x16"]
    assert changes["masked_sites"] == ["c:2", "c:1/c:10C"]

    def reshape(ted):
        ted.find_all(tc.CAMERA_PATH)[0].body.minis.pop()
    with pytest.raises(tc.CanvasRefusal):
        tc.canvas_survival_check(staged, _resave(staged, reshape))


@pytest.mark.parametrize("label, mutate", [
    ("height", lambda t: t.find_all(tc.CELLS_PATH)[0].body.__setattr__(
        "payload", b"\x00" * len(t.find_all(tc.CELLS_PATH)[0].body.payload))),
    ("dims", lambda t: t.find_all(tc.HEADER_PATH)[0].body.minis.__getitem__(-3).__setattr__(
        "payload", struct.pack("<f", 1.0))),
    ("insert-other", lambda t: t.find_all(tc.HEADER_PATH)[0].body.minis.append(
        type(t.find_all(tc.HEADER_PATH)[0].body.minis[0])(0x09, b"\x00\x00", None))),
    ("object-moved", lambda t: [m for m in __import__("eaw_formats.ted_templates", fromlist=["x"])
                               .record_minis(t.find_all(tc.OBJECT_LIST_PATH)[0].body.children[0])
                               if m.mini_id == 0x04][0].__setattr__("payload", struct.pack("<fff", 1, 2, 3))),
    ("object-dropped", lambda t: t.find_all(tc.OBJECT_LIST_PATH)[0].body.children.pop()),
])
def test_survival_check_refuses_asserted_changes(label, mutate):
    raw = _teamed_template()
    staged = _mint(raw, dims=(63, 32)).staged_bytes
    with pytest.raises(tc.CanvasRefusal) as info:
        tc.canvas_survival_check(staged, _resave(staged, mutate))
    assert info.value.error_class == "editor-gate"


def test_survival_check_space_masks_the_camera_cells():
    raw = fx.canvas_space_template()
    staged = tc.mint_canvas(raw, mode="new", kind="space", extent=(12000.0, 8000.0)).staged_bytes

    def snap(ted):
        node = ted.find_all(tc.SPACE_CAMERA_PATH)[0]
        blob = bytearray(node.body.payload)
        blob[2:6] = struct.pack("<f", 50.0)
        blob[28:32] = struct.pack("<f", 1900.0)
        blob[34:38] = struct.pack("<f", 1900.0)
        blob[40:44] = b"\x06\x00\x00\x80"
        node.body.payload = bytes(blob)
    changes = tc.canvas_survival_check(staged, _resave(staged, snap))
    assert changes["camera_sites"] == ["c:1/c:105+2", "c:1/c:105+28", "c:1/c:105+34"]
    assert changes["masked_sites"] == ["c:1/c:105+40", "c:1/c:105+43"]

    def move_target(ted):
        node = ted.find_all(tc.SPACE_CAMERA_PATH)[0]
        blob = bytearray(node.body.payload)
        blob[14:18] = struct.pack("<f", 5.0)
        node.body.payload = bytes(blob)
    with pytest.raises(tc.CanvasRefusal):
        tc.canvas_survival_check(staged, _resave(staged, move_target))


def test_flag_is_on_with_the_coupling_assert():
    assert ted_terrain.CANVAS_MINT_VERIFIED is True
    assert ted_terrain.TERRAIN_HEIGHT_WRITE_VERIFIED and ted_terrain.TERRAIN_PASSABILITY_WRITE_VERIFIED
    assert tc.FRESH_FILL == tc.FreshFill(0xFF000000, 0x1)
    assert tc.RESIZE_FILL_HEIGHT == 0xFF000000 and tc.RESIZE_FILL_CODE == 0x1
    assert tc.RESIZE_ANCHOR == (0, 0)
