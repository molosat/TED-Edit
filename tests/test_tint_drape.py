"""The analysis tints on the terrain each 3D view draws (tint_drape), on a
map over tint_drape.QUADS cells: at random points over random uneven
heights, each tint's surface is the renderer's own triangles plus LIFT
(the Direct3D chunks, the OpenGL mesh), and its colour is the block's."""

from pathlib import Path

import numpy as np
import pytest

from tededit import checkpoints, footprints, openness, slope_map, symmetry_check, terrain_surface, tint_drape
from tededit.d3d.terrain_passes import baked_chunk_indices, chunk_counts, chunk_geometry

SIDE = 404                       # 31 x 13 + 1: whole chunks, 403^2 cells over QUADS, so 3 x 3 blocks
POINTS = 4000


@pytest.fixture(scope="module")
def heights():
    """Random uneven world heights, a peak or pit at every vertex."""
    rng = np.random.default_rng(11)
    return (rng.normal(0, 60, (SIDE, SIDE)) + rng.uniform(-400, 400)).astype(np.float32)


@pytest.fixture(scope="module")
def points():
    rng = np.random.default_rng(12)
    return rng.uniform(0, (SIDE - 1) * tint_drape.CELL, (POINTS, 2))


def cell_of(points):
    cols = np.minimum((points[:, 0] // tint_drape.CELL).astype(int), SIDE - 2)
    rows = np.minimum((points[:, 1] // tint_drape.CELL).astype(int), SIDE - 2)
    return rows, cols


def barycentric(triangles, points):
    """(n, 3) weights of each point in each (n, 3, >=2) triangle's xy."""
    (x1, y1), (x2, y2), (x3, y3) = (triangles[:, k, :2].T for k in range(3))
    x, y = points[:, 0], points[:, 1]
    det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / det
    b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / det
    return np.stack((a, b, 1 - a - b), axis=1)


def on_mesh(positions, triangles, points):
    """Interpolate each point on whichever of its cell's two triangles
    (``triangles`` (n, 2, 3) vertex indices) holds it: the height and every
    other column of ``positions`` (u and v, for the drape)."""
    rows = np.asarray(positions, np.float64)
    out = np.full((len(points), rows.shape[1]), np.nan)
    for k in range(2):
        corners = rows[triangles[:, k]]
        weights = barycentric(corners, points)
        inside = (weights >= -1e-7).all(axis=1) & np.isnan(out[:, 0])
        out[inside] = np.einsum("nk,nkc->nc", weights[inside], corners[inside])
    assert not np.isnan(out).any(), "a point on no triangle of its cell"
    return out


def d3d_terrain_z(heights, points):
    """The Direct3D terrain's own chunks (chunk_geometry, the baked pass
    order) under each point."""
    rows, cols = cell_of(points)
    cy, cx = rows // 31, cols // 31
    z = np.empty(len(points))
    ny, nx = chunk_counts(heights.shape)
    slots = np.zeros(heights.shape, np.uint8)
    for y in range(ny):
        for x in range(nx):
            here = np.flatnonzero((cy == y) & (cx == x))
            if not len(here):
                continue
            positions, _ = chunk_geometry(heights, np.zeros(heights.shape + (3,), np.float32), x, y)
            tris = baked_chunk_indices(slots, x, y).reshape(-1, 2, 3)     # two per cell, row-major
            local = (rows[here] - 31 * y) * 31 + (cols[here] - 31 * x)
            z[here] = on_mesh(positions, tris[local], points[here])[:, 2]
    return z


def gl_terrain(heights):
    """The OpenGL terrain's own mesh (terrain.build_mesh)."""
    from tededit.model import MapModel
    from tededit.terrain import build_mesh
    rows, cols = heights.shape
    return build_mesh(MapModel(Path("synthetic.ted"), cols, rows, heights, np.zeros(heights.shape, np.uint8),
                               None, None, objects=[]))


def gl_terrain_z(heights, points):
    mesh = gl_terrain(heights)
    rows, cols = cell_of(points)
    tris = mesh.indices.reshape(-1, 2, 3)[rows * (SIDE - 1) + cols]
    return on_mesh(mesh.vertices[:, :3], tris, points)[:, 2]


def test_a_map_over_the_cap_has_3x3_blocks():
    assert (SIDE - 1) ** 2 > 4 * tint_drape.QUADS
    assert tint_drape.stride((SIDE, SIDE)) == 3 == tint_drape.stride((513, 513))


def test_corner_quads_pass_under_the_terrain(heights, points):
    """The control: a block's corner quad (the old mesh) is off the
    terrain by whole world units on these heights, in both renderers."""
    rows, cols = cell_of(points)
    r0, c0 = rows // 3 * 3, cols // 3 * 3
    r1, c1 = np.minimum(r0 + 3, SIDE - 1), np.minimum(c0 + 3, SIDE - 1)
    fx = (points[:, 0] / tint_drape.CELL - c0) / (c1 - c0)
    fy = (points[:, 1] / tint_drape.CELL - r0) / (r1 - r0)
    corners = heights[r0, c0], heights[r0, c1], heights[r1, c1], heights[r1, c0]
    lower = fx >= fy                                  # its own (0,0)-(1,1) split
    quad = np.where(lower, corners[0] + fx * (corners[1] - corners[0]) + fy * (corners[2] - corners[1]),
                    corners[0] + fy * (corners[3] - corners[0]) + fx * (corners[2] - corners[3]))
    for terrain in (d3d_terrain_z(heights, points), gl_terrain_z(heights, points)):
        assert np.mean(quad + 0.5 < terrain) > 0.3       # under the ground at a third of the points


def test_d3d_drape_is_the_chunks_raised(heights, points):
    """The Direct3D drape, split as the view splits it, at LIFT over the
    chunks' own triangles everywhere; the other diagonal is not."""
    vertices = tint_drape.drape(heights)
    rows, cols = cell_of(points)
    terrain = d3d_terrain_z(heights, points)
    for surface, exact in ((terrain_surface.D3D, True), (terrain_surface.GL, False)):
        tris = surface.triangles(tint_drape.quads(heights.shape)).reshape(-1, 2, 3)[rows * (SIDE - 1) + cols]
        z = on_mesh(vertices[:, :3], tris, points)[:, 2]
        if exact:
            np.testing.assert_allclose(z - tint_drape.LIFT, terrain, atol=1e-3)
        else:
            assert np.abs(z - tint_drape.LIFT - terrain).max() > 10


def test_gl_tint_is_the_mesh_raised(heights, points):
    """The OpenGL tint draws build_mesh's own index buffer (the rows of its
    span) with ``lift`` added to each vertex: at LIFT over the terrain."""
    from tededit.ui import terrain3d
    mesh = gl_terrain(heights)
    raised = mesh.vertices[:, :3].astype(np.float64) + (0, 0, tint_drape.LIFT)
    rows, cols = cell_of(points)
    z = on_mesh(raised, mesh.indices.reshape(-1, 2, 3)[rows * (SIDE - 1) + cols], points)[:, 2]
    np.testing.assert_allclose(z - tint_drape.LIFT, gl_terrain_z(heights, points), atol=1e-3)
    assert "position.z + lift" in terrain3d._TINT_VERTEX


def texel_at(tint, uv):
    """Point sampling of ``canvas`` at (u, v): the texel holding it."""
    canvas = tint_drape.canvas(tint)
    rows, cols = canvas.shape[:2]
    return canvas[np.floor(uv[:, 1] * rows).astype(int), np.floor(uv[:, 0] * cols).astype(int)]


def gl_texel_at(tint, points):
    """The OpenGL tint fragment's lookup: the block holding the point,
    clamped to the block grid, by texelFetch."""
    cell = points / tint_drape.CELL
    block = np.floor(cell / tint.stride).astype(int)
    rows, cols = tint.rgba.shape[:2]
    return tint.rgba[np.clip(block[:, 1], 0, rows - 1), np.clip(block[:, 0], 0, cols - 1)]


@pytest.fixture(scope="module")
def tints(heights):
    """Every tint of a map over the cap, from its own compute."""
    rng = np.random.default_rng(13)
    raw = np.rint(heights / 0.05).astype(np.int16)
    passability = np.where(rng.random(raw.shape) < 0.05, 0xFFFF, 1).astype(np.uint16)
    rows = [(k, 7, *rng.uniform(0, (SIDE - 1) * 20, 2), rng.uniform(0, 360), k % 8) for k in range(300)]
    dims = {7: (120.0, 80.0, -60.0, -40.0)}
    from dataclasses import replace
    from tededit.checkpoints import Snapshot
    before = Snapshot(raw.shape, raw, None, passability, {}, ())
    edited = raw.copy()
    edited[rng.random(raw.shape) < 0.01] += 5
    return {"slope": slope_map.compute(raw, passability),
            "openness": openness.compute(passability, "ground-vehicle", rows, dims, None),
            "footprints": footprints.compute(rows, dims, raw.shape),
            "symmetry": symmetry_check.compute(raw, None, [], "X"),
            "checkpoint": checkpoints.compute_diff(before, replace(before, heights=edited))}


@pytest.mark.parametrize("key", ["slope", "openness", "footprints", "symmetry", "checkpoint"])
def test_each_tint_shows_its_block_colour(tints, heights, points, key):
    """The colour each renderer draws at a point is the tint's block's:
    D3D by point sampling the canvas at the drape's interpolated (u, v),
    OpenGL by its fragment's block lookup."""
    tint = tints[key].tint
    assert tint.stride == 3 and tint.fits(heights.shape) and not tint.empty
    rows, cols = cell_of(points)
    expected = tint.rgba[rows // 3, cols // 3]
    tris = terrain_surface.D3D.triangles(tint_drape.quads(heights.shape)).reshape(-1, 2, 3)[rows * (SIDE - 1) + cols]
    uv = on_mesh(tint_drape.drape(heights)[:, [0, 1, 2, 4, 5]], tris, points)[:, 3:]   # not the ARGB column
    np.testing.assert_array_equal(texel_at(tint, uv), expected)
    np.testing.assert_array_equal(gl_texel_at(tint, points), expected)


def test_span_covers_the_drawn_blocks():
    shape = (SIDE, SIDE)
    colours = np.zeros((135, 135, 3), np.uint8)
    drawn = np.zeros((135, 135), bool)
    drawn[40, 7] = drawn[52, 100] = True
    tint = tint_drape.block_tint(shape, colours, 0.5, drawn)
    assert tint.span() == (120, 159)
    drawn[:] = False
    drawn[134, 0] = True                                   # the last block row ends at the last vertex row
    assert tint_drape.block_tint(shape, colours, 0.5, drawn).span() == (402, 403)
    assert tint_drape.block_tint(shape, colours, 0.5, np.zeros_like(drawn)).span() is None
    assert tint_drape.empty_tint((1, 5)).empty and tint_drape.empty_tint((1, 5)).span() is None
