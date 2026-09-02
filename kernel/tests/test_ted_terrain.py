import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_terrain
from eaw_formats.ted_format import parse
from ted_fixtures import height_grid, land_map, modern_object_record

RECORD = modern_object_record(1, 1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _grid_map(width, height, samples):
    return parse(land_map(RECORD, grid=height_grid(width, height, samples)))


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
