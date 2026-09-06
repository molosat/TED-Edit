import copy
import math
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_terrain
from eaw_formats.ted_format import RawBody, parse
from ted_fixtures import height_grid, land_map, modern_object_record

RECORD = modern_object_record(1, 1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
_CELLS = (("c", 0x01), ("c", 0x101), ("c", 0x05))


def _grid_map(width, height, samples):
    return parse(land_map(RECORD, grid=height_grid(width, height, samples)))


def _land_bytes(width, height, samples):
    return land_map(grid=height_grid(width, height, samples))


def test_read_height_grid_decodes_dims_and_world_heights():
    # 512 raw = 512 * 25/512 = 25.0 world units; -512 raw = -25.0.
    ted = _grid_map(3, 2, [0, 512, 1024, -512, 512, 2048])
    grid = ted_terrain.read_height_grid(ted)
    assert (grid.width, grid.height) == (3, 2)
    assert grid.heights == (0.0, 25.0, 50.0, -25.0, 25.0, 100.0)


def test_read_height_grid_masks_layer_and_light_bytes():
    # High bytes (texture layer, light) must not leak into height.
    raw = (0xAB << 24) | (0x7F << 16) | 512
    data = land_map(RECORD, grid=height_grid(2, 2, [0, 0, 0, 0]))
    ted = parse(data)
    cells = ted.find_all((("c", 0x01), ("c", 0x101), ("c", 0x05)))
    import struct
    cells[0].body.payload = struct.pack("<4I", raw, raw, raw, raw)
    grid = ted_terrain.read_height_grid(ted)
    assert grid.heights == (25.0, 25.0, 25.0, 25.0)


def test_read_height_grid_negative_s16_sign_extension():
    ted = _grid_map(2, 2, [-1, -1, -1, -1])
    grid = ted_terrain.read_height_grid(ted)
    assert grid.heights == (-25.0 / 512,) * 4


@pytest.mark.parametrize("width,height", [(1, 4), (4, 1), (1, 1)])
def test_degenerate_grid_refuses_structure_ambiguous(width, height):
    ted = _grid_map(width, height, [0] * (width * height))
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.read_height_grid(ted)
    assert excinfo.value.error_class == "structure-ambiguous"


def test_payload_size_mismatch_refuses_structure_ambiguous():
    ted = _grid_map(2, 2, [0, 0, 0, 0])
    cells = ted.find_all((("c", 0x01), ("c", 0x101), ("c", 0x05)))
    cells[0].body.payload = cells[0].body.payload[:-4]
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.read_height_grid(ted)
    assert excinfo.value.error_class == "structure-ambiguous"


def test_missing_dims_mini_refuses_structure_ambiguous():
    ted = _grid_map(2, 2, [0, 0, 0, 0])
    dims = ted.find_all((("c", 0x01), ("c", 0x101), ("c", 0x00)))
    dims[0].body.minis = [m for m in dims[0].body.minis if m.mini_id != 0x01]
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.read_height_grid(ted)
    assert excinfo.value.error_class == "structure-ambiguous"


def test_sample_height_bilinear_center_and_corners():
    # Grid rows: [0, 512] / [1024, 2048] -> world [0,25]/[50,100].
    ted = _grid_map(2, 2, [0, 512, 1024, 2048])
    grid = ted_terrain.read_height_grid(ted)
    assert ted_terrain.sample_height(grid, 0.0, 0.0) == 0.0
    assert ted_terrain.sample_height(grid, 1.0, 0.0) == 25.0
    assert ted_terrain.sample_height(grid, 0.0, 1.0) == 50.0
    assert ted_terrain.sample_height(grid, 1.0, 1.0) == 100.0
    # Center: mean of the four corners.
    assert ted_terrain.sample_height(grid, 0.5, 0.5) == pytest.approx(43.75)
    # Max row/column interpolates within the LAST cell with fraction 1.0.
    assert ted_terrain.sample_height(grid, 1.0, 0.5) == pytest.approx(62.5)


def test_sample_height_outside_grid_refuses_position_outside_terrain():
    ted = _grid_map(2, 2, [0, 0, 0, 0])
    grid = ted_terrain.read_height_grid(ted)
    for gx, gy in ((-0.01, 0.0), (0.0, -0.01), (1.01, 0.0), (0.0, 1.01)):
        with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
            ted_terrain.sample_height(grid, gx, gy)
        assert excinfo.value.error_class == "position-outside-terrain"


def test_world_to_grid_is_the_e1_origin_frame():
    # E1 (2026-09-02 corpus census, 252k objects on 186 relief maps):
    # stored positions are ALREADY in the grid frame with origin 0 --
    # gx = x / 20, gy = y / 20. The "centered / +half-extent" theory was
    # refused by the same census (26% in-bounds, 5% agreement).
    assert ted_terrain.E1_OBJECT_FRAME_VERIFIED is True
    ted = _grid_map(3, 2, [0] * 6)
    grid = ted_terrain.read_height_grid(ted)
    assert ted_terrain.world_to_grid(grid, 0.0, 0.0) == (0.0, 0.0)
    assert ted_terrain.world_to_grid(grid, 30.0, 10.0) == (1.5, 0.5)
    assert ted_terrain.world_to_grid(grid, 40.0, 20.0) == (2.0, 1.0)


def test_world_to_grid_refuses_heightfield_unverified_when_flag_is_off(monkeypatch):
    # The evidence flag still gates the transform: a downstream build that
    # resets it refuses rather than guessing.
    monkeypatch.setattr(ted_terrain, "E1_OBJECT_FRAME_VERIFIED", False)
    ted = _grid_map(2, 2, [0, 0, 0, 0])
    grid = ted_terrain.read_height_grid(ted)
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.world_to_grid(grid, 100.0, 100.0)
    assert excinfo.value.error_class == "heightfield-unverified"


def test_terrain_z_samples_bilinear_in_the_origin_frame():
    # Rows [0, 25] / [50, 100] world units on a 2x2 grid (one 20-unit cell).
    ted = _grid_map(2, 2, [0, 512, 1024, 2048])
    assert ted_terrain.terrain_z(ted, 0.0, 0.0) == 0.0
    assert ted_terrain.terrain_z(ted, 20.0, 0.0) == 25.0
    assert ted_terrain.terrain_z(ted, 10.0, 10.0) == pytest.approx(43.75)
    assert ted_terrain.terrain_z(ted, 20.0, 20.0) == 100.0
    for x, y in ((-0.5, 0.0), (0.0, -0.5), (20.5, 0.0), (0.0, 20.5)):
        with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
            ted_terrain.terrain_z(ted, x, y)
        assert excinfo.value.error_class == "position-outside-terrain"


def test_terrain_z_surfaces_grid_structure_refusals_first():
    # read_height_grid runs before the E1 gate, so a degenerate grid
    # refuses structure-ambiguous even though E1 is also unverified.
    ted = _grid_map(1, 1, [0])
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.terrain_z(ted, 0.0, 0.0)
    assert excinfo.value.error_class == "structure-ambiguous"


def test_read_height_grid_exposes_signed_and_packed_planes():
    ted = _grid_map(2, 2, [-1, 0, 1, 32767])
    grid = ted_terrain.read_height_grid(ted)
    assert grid.s16_values == (-1, 0, 1, 32767)
    assert grid.cells_u32 == (0xFFFF, 0, 1, 32767)


def test_write_height_grid_identity_and_non_mutation():
    source = _land_bytes(2, 2, [1, -2, 3, -4])
    ted = parse(source)
    grid = ted_terrain.read_height_grid(ted)
    out = ted_terrain.write_height_grid(ted, grid, grid.s16_values)
    assert out is not ted
    assert out.to_bytes(use_cache=False) == source
    assert ted.to_bytes(use_cache=False) == source
    assert grid.s16_values == (1, -2, 3, -4)


@pytest.mark.parametrize("new_s16", [
    (1, 2, 3),
    (1, 2, 3, 4.0),
    (1, 2, 3, True),
    (1, 2, 3, 32768),
    (1, 2, 3, -32769),
])
def test_write_height_grid_rejects_invalid_s16_plane(new_s16):
    ted = _grid_map(2, 2, [0, 0, 0, 0])
    grid = ted_terrain.read_height_grid(ted)
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.write_height_grid(ted, grid, new_s16)
    assert excinfo.value.error_class == "invalid-s16"


def test_write_height_grid_rejects_different_payload_same_dimensions():
    snapshot = ted_terrain.read_height_grid(_grid_map(2, 2, [1, 2, 3, 4]))
    target = _grid_map(2, 2, [5, 6, 7, 8])
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.write_height_grid(target, snapshot, [1, 2, 3, 4])
    assert excinfo.value.error_class == "height-snapshot-mismatch"


def test_write_height_grid_preserves_distinctive_bytes_2_and_3():
    ted = parse(_land_bytes(2, 2, [1, 2, 3, 4]))
    cells = ted.find_all(_CELLS)[0]
    assert isinstance(cells.body, RawBody)
    cells.body.payload = b"".join(
        struct.pack("<I", (0xAB << 24) | (0xCD << 16) | low)
        for low in (1, 2, 3, 4))
    grid = ted_terrain.read_height_grid(ted)
    out = ted_terrain.write_height_grid(ted, grid, [-1, -2, -3, -4])
    out_grid = ted_terrain.read_height_grid(out)
    assert out_grid.s16_values == (-1, -2, -3, -4)
    assert all((value >> 16) == 0xABCD for value in out_grid.cells_u32)


def test_write_height_grid_payload_binding_cannot_distinguish_other_map():
    grid_bytes = height_grid(2, 2, [7, 8, 9, 10])
    first = parse(land_map(grid=grid_bytes))
    second = parse(land_map(
        modern_object_record(1, 0x12345678, (0.0, 0.0, 0.0),
                             (0.0, 0.0, 0.0)),
        grid=grid_bytes))
    snapshot = ted_terrain.read_height_grid(first)
    out = ted_terrain.write_height_grid(second, snapshot, [1, 2, 3, 4])
    assert ted_terrain.read_height_grid(out).s16_values == (1, 2, 3, 4)


def test_world_z_to_s16_round_half_to_even_ties():
    scale = ted_terrain.HEIGHT_SCALE
    assert ted_terrain.world_z_to_s16((2 + 0.5) * scale) == (2, False)
    assert ted_terrain.world_z_to_s16((3 + 0.5) * scale) == (4, False)
    assert ted_terrain.world_z_to_s16((-2 - 0.5) * scale) == (-2, False)
    assert ted_terrain.world_z_to_s16((-3 - 0.5) * scale) == (-4, False)


def test_world_z_to_s16_rejects_nan_and_clamps_extremes():
    with pytest.raises(ValueError):
        ted_terrain.world_z_to_s16(math.nan)
    assert ted_terrain.world_z_to_s16(math.inf) == (32767, True)
    assert ted_terrain.world_z_to_s16(-math.inf) == (-32768, True)
    assert ted_terrain.world_z_to_s16(10 ** 10000) == (32767, True)
    assert ted_terrain.world_z_to_s16(-(10 ** 10000)) == (-32768, True)


def test_world_z_to_s16_finite_division_overflow_saturates():
    # A FINITE world height whose division by HEIGHT_SCALE overflows to
    # inf must still saturate. This reaches the scaled-non-finite guard
    # from a finite argument, distinct from the inf/huge-int inputs that
    # short-circuit earlier; a guard that only inspected the input z would
    # miss it.
    assert math.isfinite(1e308)
    assert ted_terrain.world_z_to_s16(1e308) == (32767, True)
    assert ted_terrain.world_z_to_s16(-1e308) == (-32768, True)


def test_world_z_to_s16_finite_post_round_clamp_boundary():
    # The finite round-then-clamp branch: a value rounding exactly one step
    # past the s16 range saturates with clamped True, while the exact
    # endpoints round in-range with clamped False. The inf/huge-int extremes
    # never reach this finite branch, so the clamped=True side of it is
    # otherwise unproven. HEIGHT_SCALE is dyadic, so every product below is
    # exact: 32768*scale == 1600.0 and 32767*scale/scale == 32767.
    scale = ted_terrain.HEIGHT_SCALE
    assert ted_terrain.world_z_to_s16(32768 * scale) == (32767, True)
    assert ted_terrain.world_z_to_s16(-32769 * scale) == (-32768, True)
    assert ted_terrain.world_z_to_s16(32767 * scale) == (32767, False)
    assert ted_terrain.world_z_to_s16(-32768 * scale) == (-32768, False)


def test_grid_to_world_inverts_world_to_grid():
    grid = ted_terrain.read_height_grid(_grid_map(3, 2, [0] * 6))
    assert ted_terrain.grid_to_world(grid, 0, 0) == (0.0, 0.0)
    assert ted_terrain.grid_to_world(grid, 2, 1) == (40.0, 20.0)
    assert ted_terrain.world_to_grid(grid, *ted_terrain.grid_to_world(grid, 1, 1)) == (1.0, 1.0)


@pytest.mark.parametrize("ix,iy", [(-1, 0), (0, -1), (2, 0), (0, 2),
                                     (True, 0), (0, True), (0.0, 0)])
def test_grid_to_world_rejects_invalid_indices(ix, iy):
    grid = ted_terrain.read_height_grid(_grid_map(2, 2, [0] * 4))
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.grid_to_world(grid, ix, iy)
    assert excinfo.value.error_class == "invalid-grid-index"


def test_grid_to_world_refuses_heightfield_unverified_when_flag_is_off(monkeypatch):
    monkeypatch.setattr(ted_terrain, "E1_OBJECT_FRAME_VERIFIED", False)
    grid = ted_terrain.read_height_grid(_grid_map(2, 2, [0] * 4))
    with pytest.raises(ted_terrain.TerrainRefusal) as excinfo:
        ted_terrain.grid_to_world(grid, 0, 0)
    assert excinfo.value.error_class == "heightfield-unverified"


# Layer-index tests (Phase 2B slice 2, verification criteria)
def _cells_map():
    # 2x2: heights 1..4, layer bytes 0x00,0x02,0x3F,0x05, light 0xFE/0xFF
    cells = [
        (0xFE << 24) | (0x00 << 16) | 1,
        (0xFF << 24) | (0x02 << 16) | 2,
        (0xFE << 24) | (0x3F << 16) | 3,
        (0xFF << 24) | (0x05 << 16) | (0x10000 - 4),  # s16 -4
    ]
    return land_map(grid=height_grid(2, 2, cells=cells))


def test_read_height_grid_exposes_layer_indices():
    grid = ted_terrain.read_height_grid(parse(_cells_map()))
    assert grid.layer_indices == (0, 2, 63, 5)
    assert grid.s16_values == (1, 2, 3, -4)


def test_layer_flag_ships_true_after_the_attended_waves_and_is_coupled_to_e1():
    # The shipped value, no monkeypatch: the flip commit of 2026-09-05 after
    # the T1 (editor survival) and T2 (FoC load) waves.
    assert ted_terrain.TERRAIN_LAYER_WRITE_VERIFIED is True
    assert ted_terrain.E1_OBJECT_FRAME_VERIFIED is True
    # Unchanged neighbour: the height flag is not this slice's business.
    assert ted_terrain.TERRAIN_HEIGHT_WRITE_VERIFIED is True


def test_write_layer_indices_round_trip_identity():
    raw = _cells_map()
    ted = parse(raw)
    grid = ted_terrain.read_height_grid(ted)
    out = ted_terrain.write_layer_indices(ted, grid, grid.layer_indices)
    assert out.to_bytes(use_cache=False) == raw


def test_write_layer_indices_changes_only_byte_2():
    raw = _cells_map()
    ted = parse(raw)
    grid = ted_terrain.read_height_grid(ted)
    out = ted_terrain.write_layer_indices(ted, grid, (7, 2, 63, 0))
    new = ted_terrain.read_height_grid(out)
    assert new.layer_indices == (7, 2, 63, 0)
    assert new.s16_values == grid.s16_values
    assert [c >> 24 for c in new.cells_u32] == [c >> 24 for c in grid.cells_u32]
    # Every non-grid byte identical: diff is confined to the c:5 payload.
    before, after = raw, out.to_bytes(use_cache=False)
    assert len(before) == len(after)
    diff = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    off = ted.find_all(ted_terrain._CELLS_PATH)[0].src_span.offset + 8
    assert diff and all(off <= i < off + 16 and (i - off) % 4 == 2 for i in diff)


def test_write_layer_indices_does_not_mutate_inputs():
    ted = parse(_cells_map())
    grid = ted_terrain.read_height_grid(ted)
    snapshot = copy.deepcopy(ted)
    ted_terrain.write_layer_indices(ted, grid, (1, 1, 1, 1))
    assert ted.to_bytes(use_cache=False) == snapshot.to_bytes(use_cache=False)
    assert grid.layer_indices == (0, 2, 63, 5)


@pytest.mark.parametrize("plane", [
    (0, 0, 0),                 # wrong length
    (0, 0, 0, True),           # bool
    (0, 0, 0, 64),             # above loader bound
    (0, 0, 0, 255),            # u8 but unloadable
    (0, 0, 0, -1),
    (0, 0, 0, 1.0),
])
def test_write_layer_indices_refuses_invalid_planes(plane):
    ted = parse(_cells_map())
    grid = ted_terrain.read_height_grid(ted)
    with pytest.raises(ted_terrain.TerrainRefusal) as info:
        ted_terrain.write_layer_indices(ted, grid, plane)
    assert info.value.error_class == "invalid-layer-index"


def test_write_layer_indices_refuses_snapshot_mismatch():
    ted = parse(_cells_map())
    grid = ted_terrain.read_height_grid(ted)
    other = ted_terrain.read_height_grid(parse(
        land_map(grid=height_grid(2, 2, [9, 9, 9, 9]))))
    with pytest.raises(ted_terrain.TerrainRefusal) as info:
        ted_terrain.write_layer_indices(ted, other, (0, 0, 0, 0))
    assert info.value.error_class == "height-snapshot-mismatch"
