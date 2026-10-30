"""Grid lines (Phase 8 X8, M8 Decision 5), Qt-free: the steps, the 2D level
of detail and the 3D segments draped on the ground."""

import numpy as np
import pytest

from tededit import grid_lines, terrain_surface
from tededit.grid_lines import GRID_LIFT
from tededit.terrain import sample_heights


def bumpy(size=33, seed=3):
    rng = np.random.default_rng(seed)
    return rng.uniform(-40, 90, (size, size)).astype(np.float32)


def test_steps_and_lod():
    assert grid_lines.step_for("Cell", 0) == 20.0
    assert grid_lines.step_for("Patch", 0) == 320.0
    assert grid_lines.step_for("Custom", 75) == 75.0
    assert grid_lines.step_for("Off", 75) is None
    assert grid_lines.screen_step(20, 0.05, 6) == 160
    assert grid_lines.screen_step(20, 1.0, 6) == 20
    assert grid_lines.screen_step(320, 0.01, 6) == 640


def _line_positions(segments, axis):
    """The constant coordinate of the lines running along the other axis."""
    along = segments[:, 0, axis] == segments[:, 1, axis]
    return np.unique(np.round(segments[along][:, 0, axis], 4))


def test_segments_drape_and_cover():
    world = bumpy()
    segments, step = grid_lines.segments(world, 20.0)
    assert step == 20.0 and segments.dtype == np.float32 and segments.shape == (2 * 33 * 32, 2, 3)
    ends = segments.reshape(-1, 3).astype(np.float64)
    ground = sample_heights(world.astype(np.float64), ends[:, 0], ends[:, 1])
    assert np.allclose(ends[:, 2], ground + GRID_LIFT, atol=1e-3)
    assert list(_line_positions(segments, 0)) == [20.0 * i for i in range(33)]
    assert list(_line_positions(segments, 1)) == [20.0 * i for i in range(33)]
    custom, step = grid_lines.segments(world, 75.0)
    assert step == 75.0
    assert list(_line_positions(custom, 0)) == [*(75.0 * i for i in range(9)), 640.0]


def test_segment_cap_doubles_the_step():
    world = bumpy()
    segments, step = grid_lines.segments(world, 20.0, max_segments=1500)
    assert step == 40.0 and len(segments) <= 1500
    assert list(_line_positions(segments, 0)) == [40.0 * i for i in range(17)]


def test_no_heights_no_segments():
    segments, step = grid_lines.segments(np.zeros((1, 1), np.float32), 20.0)
    assert len(segments) == 0
    with pytest.raises(ValueError):
        grid_lines.segments(bumpy(), 0.0)


@pytest.mark.parametrize("surface", [terrain_surface.D3D, terrain_surface.GL])
def test_the_cap_counts_line_cells_and_the_diagonal_splits_them(surface):
    """the step is chosen as before, by line cells; a line
    off the vertex columns is split in two at each cell's diagonal."""
    world = bumpy()
    lines = grid_lines.positions(30.0, 640.0)                 # 0, 30, ..., 630, 640
    cells = 2 * len(lines) * 32
    on_edge = sum(1 for v in lines if v % 20 == 0)
    full, step = grid_lines.segments(world, 30.0, surface=surface, max_segments=cells)
    assert step == 30.0 and len(full) == 2 * 32 * (on_edge + 2 * (len(lines) - on_edge))
    capped, step = grid_lines.segments(world, 30.0, surface=surface, max_segments=cells - 1)
    assert step == 60.0
