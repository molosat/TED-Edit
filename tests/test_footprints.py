"""The Footprints layer's compute (Phase 8 X3), Qt-free."""

import statistics
import time
from pathlib import Path

import numpy as np

from tededit import footprints, placement_tools
from tededit.footprints import compute
from editing_helpers import seated_map  # noqa: F401

DIMS = (40.0, 40.0, -20.0, -20.0)


def rows_of(doc):
    return [(o.objectid, o.type_crc, o.position[0], o.position[1], o.rotation[2], o.owner) for o in doc.objects]


def world_of(doc):
    return doc.heights.astype(np.float32) * np.float32(doc.height_scale)


def test_cells_match_obstacle_cells(seated_map):
    doc = seated_map
    doc.obstacle_footprint = lambda crc: DIMS
    result = compute(rows_of(doc), {o.type_crc: DIMS for o in doc.objects}, doc.heights.shape, world_of(doc))
    union = {(int(x), int(y)) for cells in result.cells.values() for x, y in cells}
    assert union == doc.obstacle_cells()
    assert result.objects == 3 and result.types == 1 and result.unresolved == 0
    # Headings rotate the rectangle exactly as footprint_cells does.
    from tededit.placement_tools import footprint_cells
    for heading in (0.0, 17.5, 45.0, 90.0, 233.0):
        found = compute([(1, 5, 317.0, 303.0, heading, 0)], {5: (61.0, 23.0, -30.5, -11.5)}, (33, 33), None)
        assert {tuple(c) for c in found.cells[1].tolist()} == footprint_cells(317.0, 303.0, heading, 61.0, 23.0,
                                                                              -30.5, -11.5)


def test_owner_colours_and_no_owner():
    rows = [(1, 7, 100.0, 100.0, 0.0, 0), (2, 7, 300.0, 300.0, 0.0, 1), (3, 7, 500.0, 100.0, 0.0, None)]
    result = compute(rows, {7: DIMS}, (33, 33), None)
    for objectid, rgb in ((1, footprints.OWNER_RGB[0]), (2, footprints.OWNER_RGB[1]), (3, footprints.NO_OWNER_RGB)):
        for x, y in result.cells[objectid]:
            assert tuple(result.rgba[y, x, :3]) == rgb and result.rgba[y, x, 3] == 255
    covered = np.zeros((33, 33), bool)
    for cells in result.cells.values():
        covered[cells[:, 1], cells[:, 0]] = True
    assert (result.rgba[~covered, 3] == 0).all()
    assert (result.owners[~covered] == footprints.NONE).all()
    # Owners past twelve wrap; a later row overwrites an earlier one's cells.
    wrapped = compute([(1, 7, 100.0, 100.0, 0.0, 13), (2, 7, 100.0, 100.0, 0.0, 2)], {7: DIMS}, (33, 33), None)
    x, y = wrapped.cells[1][0]
    assert tuple(wrapped.rgba[y, x, :3]) == footprints.OWNER_RGB[2]
    alone = compute([(1, 7, 100.0, 100.0, 0.0, 13)], {7: DIMS}, (33, 33), None)
    assert tuple(alone.rgba[y, x, :3]) == footprints.OWNER_RGB[1]


def test_unresolved_types_count_and_draw_nothing():
    rows = [(1, 7, 100.0, 100.0, 0.0, 0), (2, 8, 300.0, 300.0, 0.0, 1), (3, 9, 500.0, 500.0, 0.0, 1)]
    # Type 8 is still resolving (not in dims); type 9 has no footprint.
    result = compute(rows, {7: DIMS, 9: None}, (33, 33), None)
    assert set(result.cells) == {1}
    assert result.unresolved == 1 and result.objects == 1 and result.types == 1
    assert "1 types still resolving" in result.summary
    assert "not yet trimmed to the collision mesh" in result.summary
    assert "still resolving" not in compute(rows, {7: DIMS, 8: None, 9: None}, (33, 33), None).summary
    # A type whose footprint failed to resolve is unresolved, not empty.
    failed = compute(rows, {7: DIMS, 8: None, 9: placement_tools.UNRESOLVED}, (33, 33), None)
    assert failed.unresolved == 1 and "1 types still resolving or unreadable" in failed.summary
    mask, unresolved = footprints.footprint_mask(rows, {7: DIMS, 8: None, 9: placement_tools.UNRESOLVED}, (33, 33))
    assert unresolved == 1 and mask.any()


def test_cells_outside_the_grid_are_clipped():
    result = compute([(1, 7, 0.0, 0.0, 0.0, 0), (2, 7, 640.0, 640.0, 0.0, 0), (3, 7, 5000.0, 5000.0, 0.0, 0),
                      (4, 7, float("nan"), 0.0, 0.0, 0)], {7: DIMS}, (33, 33), None)
    assert set(result.cells) == {1, 2}
    for cells in result.cells.values():
        assert ((cells >= 0) & (cells < 33)).all()


def test_cells_of_caps_the_selection():
    # 10 objects of 1000 distinct cells each (a 40 x 25 cell rectangle).
    dims = (790.0, 490.0, 0.0, 0.0)        # samples 0..780 x 0..480: cells 0..39 x 0..24
    rows = [(k, 7, 0.0, 600.0 * k, 0.0, 0) for k in range(10)]
    result = compute(rows, {7: dims}, (300, 60), None)
    assert all(len(result.cells[k]) == 1000 for k in range(10))
    assert len(result.cells_of(range(10))) == footprints.SELECTION_CELLS
    assert len(result.cells_of([0])) == 1000
    assert len(result.cells_of([0, 0, 99])) == 1000
    assert len(result.cells_of([99])) == 0


def test_mesh_covers_only_footprint_blocks():
    heights = np.random.default_rng(3).integers(-200, 200, (33, 33)).astype(np.int16)
    world = heights.astype(np.float32) * np.float32(0.05)
    result = compute([(1, 7, 320.0, 320.0, 0.0, 3)], {7: DIMS}, (33, 33), world)
    cells = {tuple(c) for c in result.cells[1].tolist()}
    vertices = result.vertices
    quads = len(vertices) // 4
    assert quads == len(cells) and len(result.indices) == quads * 6
    starts = {(int(vertices[q * 4, 0] // 20), int(vertices[q * 4, 1] // 20)) for q in range(quads)}
    assert starts == cells
    columns = (vertices[:, 0] / 20).astype(int)
    rows = (vertices[:, 1] / 20).astype(int)
    np.testing.assert_allclose(vertices[:, 2], world[rows, columns] + footprints.MESH_LIFT, atol=1e-4)
    colours = vertices[:, 3].copy().view(np.uint32)
    rgb = footprints.OWNER_RGB[3]
    assert set(colours.tolist()) == {(round(footprints.MESH_ALPHA * 255) << 24) | (rgb[0] << 16) | (rgb[1] << 8)
                                     | rgb[2]}
    # 2000 footprints on a 513-square map stay within MESH_QUADS.
    rng = np.random.default_rng(9)
    many = [(k, 7, *rng.uniform(0, 10240, 2), rng.uniform(0, 360), k % 8) for k in range(2000)]
    big = compute(many, {7: (120.0, 80.0, -60.0, -40.0)}, (513, 513), np.zeros((513, 513), np.float32))
    assert 0 < len(big.vertices) // 4 <= footprints.MESH_QUADS


def test_compute_cost_offscreen():
    rng = np.random.default_rng(4)
    rows = [(k, 100 + k % 40, *rng.uniform(0, 5120, 2), rng.uniform(0, 360), k % 8) for k in range(2000)]
    dims = {100 + t: (20.0 + 5 * t, 30.0 + 3 * t, -10.0 - 2.5 * t, -15.0 - 1.5 * t) for t in range(40)}
    world = np.zeros((257, 257), np.float32)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        compute(rows, dims, (257, 257), world)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) <= 0.5, times


def test_no_unique_in_footprints():
    assert "np.unique" not in Path("tededit/footprints.py").read_text(encoding="utf-8")
