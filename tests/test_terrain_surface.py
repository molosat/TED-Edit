"""The terrain surface each renderer draws:
heights and lines on each renderer's own triangles, checked against the
renderers' own geometry (the Direct3D chunks, the OpenGL mesh)."""

from pathlib import Path

import numpy as np
import pytest

from tededit import grid_lines, terrain_surface
from tededit.terrain_surface import D3D, GL

SURFACES = {"Direct3D9": D3D, "OpenGL": GL}


def d3d_terrain(heights):
    """The Direct3D terrain's own chunk (0, 0): its positions and its one
    pass's triangles (a single slot, so one pass covers every cell)."""
    from tededit.d3d.terrain_passes import chunk_geometry, chunk_passes
    assert heights.shape[0] <= 32 and heights.shape[1] <= 32
    positions, _ = chunk_geometry(heights, np.zeros(heights.shape + (3,)), 0, 0)
    first, = chunk_passes(np.zeros(heights.shape, np.uint8), 0, 0)
    rows, cols = heights.shape
    tris = np.asarray(first.indices).reshape(-1, 3)
    inside = (tris // 32 < rows).all(axis=1) & (tris % 32 < cols).all(axis=1)
    return positions, tris[inside].reshape(-1)


def gl_terrain(heights):
    """The OpenGL terrain's own mesh (terrain.build_mesh)."""
    from tededit.model import MapModel
    from tededit.terrain import build_mesh
    rows, cols = heights.shape
    mesh = build_mesh(MapModel(Path("synthetic.ted"), cols, rows, heights.astype(np.float32),
                               np.zeros(heights.shape, np.uint8), None, None, objects=[]))
    return mesh.vertices[:, :3], mesh.indices


TERRAINS = {"Direct3D9": d3d_terrain, "OpenGL": gl_terrain}


def surface_z(positions, triangles, points):
    """The height of a triangle mesh under each (x, y) point."""
    tri = np.asarray(positions, np.float64)[np.asarray(triangles).reshape(-1, 3)]
    (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = tri[:, 0].T, tri[:, 1].T, tri[:, 2].T
    det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    out = []
    for x, y in np.asarray(points, np.float64).reshape(-1, 2):
        a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / det
        b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / det
        c = 1 - a - b
        inside = np.flatnonzero((a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9))
        assert len(inside), (x, y)
        k = inside[0]
        out.append(a[k] * z1[k] + b[k] * z2[k] + c[k] * z3[k])
    return np.array(out)


def along(points, count=7):
    """Points spread along each piece of a 3D polyline (ends excluded)."""
    points = np.asarray(points, np.float64)
    t = np.arange(1, count + 1) / (count + 1)
    a, b = points[:-1, None, :], points[1:, None, :]
    return (a + (b - a) * t[None, :, None]).reshape(-1, 3)


def test_the_splits_are_the_renderers_own():
    """D3D's split is its terrain pass's index order; GL's is build_mesh's."""
    heights = np.zeros((3, 3))
    _, d3d = d3d_terrain(heights)
    corners = {0: 0, 1: 1, 32 + 1: 2, 32: 3}
    assert tuple(corners[int(i)] for i in d3d[:6]) == D3D.split
    _, gl = gl_terrain(heights)
    corners = {0: 0, 1: 1, 3 + 1: 2, 3: 3}
    assert tuple(corners[int(i)] for i in gl[:6]) == GL.split


@pytest.mark.parametrize("renderer", sorted(SURFACES))
def test_heights_on_each_renderers_triangles(renderer):
    surface, terrain = SURFACES[renderer], TERRAINS[renderer]
    rng = np.random.default_rng(5)
    heights = rng.uniform(-40, 80, (20, 24)).astype(np.float32).astype(np.float64)
    positions, triangles = terrain(heights)
    points = np.column_stack((rng.uniform(0, 460, 500), rng.uniform(0, 380, 500)))
    np.testing.assert_allclose(surface.heights_at(heights, points[:, 0], points[:, 1]),
                               surface_z(positions, triangles, points), atol=1e-6)


@pytest.mark.parametrize("renderer, cell, centre", [
    ("Direct3D9", [[0, 0], [0, 20]], 10.0),      # the review's probes
    ("OpenGL", [[0, 20], [20, 0]], 20.0),
])
def test_the_probe_cells(renderer, cell, centre):
    surface = SURFACES[renderer]
    heights = np.array(cell, np.float64)
    assert surface.heights_at(heights, 10.0, 10.0) == pytest.approx(centre)
    # A custom grid of spacing 10 runs through the centre on the surface.
    segments, step = grid_lines.segments(heights, 10.0, surface=surface, lift=0.0)
    points = segments.reshape(-1, 3)
    at = points[(np.abs(points[:, 0] - 10) < 1e-9) & (np.abs(points[:, 1] - 10) < 1e-9)]
    assert step == 10.0 and len(at) and np.allclose(at[:, 2], centre)
    positions, triangles = TERRAINS[renderer](heights)
    pieces = np.asarray(segments, np.float64).reshape(-1, 2, 3)
    for t in (.5, .25, .9):
        probe = pieces[:, 0] * (1 - t) + pieces[:, 1] * t
        np.testing.assert_allclose(probe[:, 2], surface_z(positions, triangles, probe[:, :2]),
                                   atol=1e-4)     # float32 segments


@pytest.mark.parametrize("renderer", sorted(SURFACES))
def test_random_lines_lie_on_each_renderers_triangles(renderer):
    """Any polyline, split at rows, columns and the renderer's diagonals,
    is on that renderer's terrain at every point of every piece."""
    surface, terrain = SURFACES[renderer], TERRAINS[renderer]
    rng = np.random.default_rng(17)
    heights = rng.uniform(-50, 90, (24, 28)).astype(np.float32).astype(np.float64)
    positions, triangles = terrain(heights)
    for _ in range(12):
        line = np.column_stack((rng.uniform(0, 540, 4), rng.uniform(0, 460, 4)))
        draped = surface.polyline(heights, line, lift=0.5)
        np.testing.assert_allclose(draped[[0, -1], :2], line[[0, -1]])
        middle = along(draped)
        np.testing.assert_allclose(middle[:, 2] - 0.5, surface_z(positions, triangles, middle[:, :2]),
                                   atol=1e-6)


@pytest.mark.parametrize("renderer", sorted(SURFACES))
def test_many_segments_at_once(renderer):
    """``pieces`` splits thousands of segments in one call: random ones,
    ones along a vertex column or row, along either diagonal, and of zero
    length, every piece on the renderer's triangles."""
    surface, terrain = SURFACES[renderer], TERRAINS[renderer]
    rng = np.random.default_rng(23)
    heights = rng.uniform(-50, 90, (16, 16)).astype(np.float32).astype(np.float64)
    positions, triangles = terrain(heights)
    a = rng.uniform(0, 300, (2000, 2))
    b = a + rng.uniform(-40, 40, (2000, 2))
    special_a = np.array([[40, 20], [20, 60], [20, 20], [40, 20], [55, 55], [0, 0]], np.float64)
    special_b = np.array([[40, 140], [140, 60], [100, 100], [0, 60], [55, 55], [300, 300]], np.float64)
    a, b = np.clip(np.vstack((a, special_a)), 0, 300), np.clip(np.vstack((b, special_b)), 0, 300)
    pieces = surface.pieces(heights, a, b, lift=0.25)
    for t in (.5, .2, .85):
        probe = pieces[:, 0] * (1 - t) + pieces[:, 1] * t
        np.testing.assert_allclose(probe[:, 2] - 0.25, surface_z(positions, triangles, probe[:, :2]), atol=1e-6)
    # The pieces of each segment cover it end to end.
    assert np.isclose(np.linalg.norm(pieces[:, 1, :2] - pieces[:, 0, :2], axis=1).sum(),
                      np.linalg.norm(b - a, axis=1).sum())


@pytest.mark.parametrize("renderer", sorted(SURFACES))
@pytest.mark.parametrize("step", [7.0, 10.0, 20.0, 33.0])
def test_grid_lines_lie_on_each_renderers_triangles(renderer, step):
    surface, terrain = SURFACES[renderer], TERRAINS[renderer]
    rng = np.random.default_rng(int(step))
    heights = rng.uniform(-50, 90, (18, 22)).astype(np.float32).astype(np.float64)
    positions, triangles = terrain(heights)
    segments, used = grid_lines.segments(heights, step, surface=surface, lift=0.0)
    assert used == step
    pieces = np.asarray(segments, np.float64).reshape(-1, 2, 3)
    for t in (.5, .25, .9):
        probe = pieces[:, 0] * (1 - t) + pieces[:, 1] * t
        np.testing.assert_allclose(probe[:, 2], surface_z(positions, triangles, probe[:, :2]),
                                   atol=1e-4)     # float32 segments


def test_the_view_surface():
    class View:
        TERRAIN_SURFACE = GL
    assert terrain_surface.of(View()) is GL and terrain_surface.of(object()) is D3D


def _rows_on_terrain(rows, positions, triangles, lift):
    """Every line piece of ``rows`` (two rows a piece) lies ``lift`` above
    the mesh at three points along it."""
    pieces = np.asarray(rows[:, :3], np.float64).reshape(-1, 2, 3)
    assert len(pieces)
    for t in (.5, .2, .85):
        probe = pieces[:, 0] * (1 - t) + pieces[:, 1] * t
        np.testing.assert_allclose(probe[:, 2] - lift, surface_z(positions, triangles, probe[:, :2]), atol=1e-4)


@pytest.mark.parametrize("renderer", sorted(SURFACES))
def test_the_3d_overlays_lie_on_each_renderers_triangles(renderer):
    """the brush outline, the draped feature lines
    (measure, protect outlines, decal footprint, footprint squares) and the
    spline preview, built for a renderer, lie on its terrain."""
    from tededit.brush_outline import OUTLINE_LIFT, brush_outline
    from tededit.brushes import Brush
    from tededit.controllers.object_tools import SplineOverlay
    from tededit.d3d import overlays
    from tededit.terrain import HeightfieldGeometry
    from tededit.ui.viewport_input import FeatureOverlays, ObjectOverlays
    surface, terrain = SURFACES[renderer], TERRAINS[renderer]
    rng = np.random.default_rng(29)
    heights = rng.uniform(-50, 90, (24, 24)).astype(np.float32).astype(np.float64)
    positions, triangles = terrain(heights)
    geometry = HeightfieldGeometry(heights.astype(np.float32))
    for shape in ("circle", "square"):
        paths = brush_outline(geometry, (230.0, 210.0), Brush(shape=shape, radius=87.0), surface)
        rows = np.concatenate([np.stack((p[:-1], p[1:]), axis=1).reshape(-1, 3) for p in paths])
        _rows_on_terrain(rows, positions, triangles, OUTLINE_LIFT)
    state = FeatureOverlays(measure=((35.0, 41.0), (301.0, 377.0), (420.0, 60.0)),
                            protect=(((50.0, 50.0), (150.0, 70.0), (120.0, 190.0), (50.0, 50.0)),),
                            decal_footprint=((200.0, 200.0), (260.0, 215.0), (245.0, 275.0), (185.0, 260.0)),
                            footprint_selection=((100.0, 120.0), (300.0, 60.0)))
    pieces = overlays.feature_overlay_lines(state, geometry, surface).reshape(-1, 2, 6)
    # Less the measure points' crosses: flat 10-unit arms at the point's height.
    cross = (pieces[:, 0, 2] == pieces[:, 1, 2]) & np.isclose(
        np.linalg.norm(pieces[:, 1, :2] - pieces[:, 0, :2], axis=1), 10.0)
    assert cross.sum() == 2 * 3
    _rows_on_terrain(pieces[~cross].reshape(-1, 6), positions, triangles, overlays.FEATURE_LIFT)
    centres = pieces[cross][:, :, :2].mean(axis=1)[::2]
    np.testing.assert_allclose(pieces[cross][::2, 0, 2] - overlays.FEATURE_LIFT,
                               surface_z(positions, triangles, centres), atol=1e-4)
    curve = tuple((x, y, 0.0) for x, y in ((30.0, 30.0), (95.0, 170.0), (260.0, 310.0), (400.0, 120.0)))
    spline = SplineOverlay(points=curve[::3], curve=curve, lift=2.0)
    lines = overlays.object_overlay_lines(ObjectOverlays(spline=spline), geometry, surface=surface)
    pieces = lines.reshape(-1, 2, 6)
    curve_rows = pieces[:len(pieces) - 6].reshape(-1, 6)          # less the two control-point crosses
    _rows_on_terrain(curve_rows, positions, triangles, 2.0)
