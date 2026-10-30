"""The reference image's record, geometry and texture (Phase 8 X8, M8
Decision 6): the sidecar section read exactly or kept verbatim, the
corners and fit, the map transforms, the drape and the padded texture."""

import json
import math
import struct
from dataclasses import replace

import numpy as np
import pytest

from tededit import reference_image as ri
from tededit import sidecar
from tededit import terrain_surface
from tededit.reference_image import Placement

PLACED = Placement(path="C:/maps/ref.png", width=200, height=100, x=320.0, y=320.0, scale=2.0,
                   rotation=0.0, opacity=0.5, locked=False)


def section(**changes):
    value = ri.placement_to_json(PLACED)
    value.update(changes)
    return value


def test_section_round_trip_and_unknowns():
    value = sidecar.Sidecar(reference=PLACED)
    assert not value.empty
    data = sidecar.to_json(value)
    assert data["reference"] == {"format": 1, "path": "C:/maps/ref.png", "width": 200, "height": 100,
                                 "x": 320.0, "y": 320.0, "scale": 2.0, "rotation": 0.0, "opacity": 0.5,
                                 "locked": False}
    back, reasons = sidecar.from_json(json.loads(json.dumps(data)))
    assert back == value and back.reference == PLACED and reasons == ()
    assert not sidecar.section_unreadable(back, "reference")
    assert "reference" not in sidecar.to_json(sidecar.Sidecar())


BAD = [dict(scale=0), dict(scale=-1), dict(scale=float("nan")), dict(opacity=1.5), dict(rotation=400),
       dict(width=0), dict(path=3), dict(format=2), dict(path=""), dict(locked=1), dict(x="1"),
       dict(width=True), dict(height=1.5), dict(spare=1)]


@pytest.mark.parametrize("bad", BAD, ids=lambda bad: next(iter(bad)) + "=" + repr(next(iter(bad.values()))))
def test_unreadable_section_is_kept_verbatim(bad):
    raw = {"format": 1, "protect": [], "reference": section(**bad)}
    if bad.get("scale") != bad.get("scale"):       # NaN does not survive strict JSON: build it directly
        value, reasons = sidecar.from_json(raw)
    else:
        value, reasons = sidecar.from_json(json.loads(json.dumps(raw)))
    assert value.reference is None
    assert sidecar.section_unreadable(value, "reference") and reasons
    written = sidecar.to_json(value)
    assert json.dumps(written["reference"], sort_keys=True) == json.dumps(raw["reference"], sort_keys=True)


@pytest.mark.parametrize("changes", [dict(rotation=360.0), dict(rotation=-360.0), dict(opacity=0.0),
                                     dict(opacity=1.0), dict(opacity=0), dict(scale=1)])
def test_extremes_accepted(changes):
    value, reasons = sidecar.from_json({"format": 1, "protect": [], "reference": section(**changes)})
    assert reasons == () and value.reference is not None
    key, expected = next(iter(changes.items()))
    assert getattr(value.reference, key) == expected


def test_corners_and_fit():
    np.testing.assert_allclose(ri.corners(PLACED), [(120, 420), (520, 420), (520, 220), (120, 220)], atol=1e-9)
    turned = ri.corners(replace(PLACED, rotation=90.0))
    np.testing.assert_allclose(turned, [(220, 120), (220, 520), (420, 520), (420, 120)], atol=1e-9)
    assert ri.fit(200, 100, (33, 33)) == pytest.approx((320.0, 320.0, 3.2))
    x, y, scale = ri.fit(100, 400, (17, 33))      # a 640 x 320 map: the height limits
    assert (x, y) == pytest.approx((320.0, 160.0)) and scale == pytest.approx(0.8)


def test_transform_moves_like_protect_regions():
    shape = (33, 33)
    moved = ri.moved(PLACED, "shift", dx=2, dy=-1, angle=0.0, old_shape=shape)
    assert (moved.x, moved.y) == (360.0, 300.0) and moved.rotation == 0.0
    turned = ri.moved(replace(PLACED, x=100.0, y=50.0), "rotate", dx=0, dy=0, angle=90.0, old_shape=shape)
    cx = shape[0] * sidecar.CELL / 2
    ex, ey = sidecar.rotate_point(100.0, 50.0, cx, math.cos(math.radians(90)), math.sin(math.radians(90)))
    assert (turned.x, turned.y) == pytest.approx((ex, ey)) and turned.rotation == 90.0
    twice = ri.moved(replace(PLACED, rotation=300.0), "rotate", angle=90.0, old_shape=shape)
    assert -360.0 <= twice.rotation <= 360.0 and twice.rotation == pytest.approx(30.0)
    assert ri.moved(PLACED, "resize", old_shape=shape) == PLACED
    # Through sidecar.transform: moved with the regions, kept off the grid, with a message.
    value, messages = sidecar.transform(sidecar.Sidecar(reference=PLACED), "shift", dx=2, dy=-1,
                                        old_shape=shape, new_shape=shape)
    assert value.reference == moved and messages == ()
    value, messages = sidecar.transform(sidecar.Sidecar(reference=PLACED), "shift", dx=100, dy=0,
                                        old_shape=shape, new_shape=shape)
    assert value.reference == ri.moved(PLACED, "shift", dx=100, old_shape=shape)
    assert any("reference image" in m.lower() for m in messages)
    value, messages = sidecar.transform(sidecar.Sidecar(reference=PLACED), "resize", old_shape=shape,
                                        new_shape=(9, 9))
    assert value.reference == PLACED and any("reference image" in m.lower() for m in messages)


def test_drape_uv_at_full_resolution():
    rng = np.random.default_rng(3)
    heights = rng.uniform(0, 50, (33, 33))
    placement = replace(PLACED, rotation=30.0, scale=1.5)
    vertices, quads = ri.drape(heights, placement)
    assert vertices.dtype == np.float32 and vertices.shape[1] == 5
    assert quads.dtype == np.uint32 and quads.ndim == 2 and quads.shape[1] == 4 and len(quads)
    gx, gy = np.rint(vertices[:, 0] / 20).astype(int), np.rint(vertices[:, 1] / 20).astype(int)
    np.testing.assert_allclose(vertices[:, 2], heights[gy, gx] + ri.DRAPE_LIFT, atol=1e-4)
    tl, tr, br, bl = ri.corners(placement)
    u, v = vertices[:, 3].astype(np.float64), vertices[:, 4].astype(np.float64)
    back = tl + np.outer(u, tr - tl) + np.outer(v, bl - tl)
    np.testing.assert_allclose(back, vertices[:, :2], atol=1e-3)
    top = (tl + tr) / 2                      # v = 0 on the top edge
    assert ri.uv_of(placement, *top) == pytest.approx((0.5, 0.0))
    # Each quad is one grid cell, corners (0,0) (1,0) (1,1) (0,1); no stride.
    corner = np.stack((gx[quads], gy[quads]), axis=-1)
    np.testing.assert_array_equal(corner - corner[:, :1], np.broadcast_to([[0, 0], [1, 0], [1, 1], [0, 1]],
                                                                           corner.shape))
    # Every kept cell touches the image; every touching cell of the image's box is kept.
    cells = set(map(tuple, corner[:, 0]))
    box = np.array((tl, tr, br, bl)) / 20
    (ilo, jlo), (ihi, jhi) = np.floor(box.min(axis=0)).astype(int), np.ceil(box.max(axis=0)).astype(int)
    for j in range(max(0, jlo), min(32, jhi)):
        for i in range(max(0, ilo), min(32, ihi)):
            cu, cv = ri.uv_of(placement, np.array([i, i + 1, i + 1, i]) * 20.0, np.array([j, j, j + 1, j + 1]) * 20.0)
            touches = cu.max() >= 0 and cu.min() <= 1 and cv.max() >= 0 and cv.min() <= 1
            assert ((i, j) in cells) == touches, (i, j)


def _surface(positions, triangles, points):
    """The height of the triangle mesh (positions, flat triangle indices)
    under each (x, y) point (every point inside the mesh)."""
    tri = positions[np.asarray(triangles).reshape(-1, 3)].astype(np.float64)
    out = []
    for x, y in points:
        (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = tri[:, 0].T, tri[:, 1].T, tri[:, 2].T
        det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / det
        b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / det
        c = 1 - a - b
        inside = np.flatnonzero((a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9))
        assert len(inside), (x, y)
        k = inside[0]
        out.append(a[k] * z1[k] + b[k] * z2[k] + c[k] * z3[k])
    return np.array(out)


def _d3d_terrain(heights):
    """The Direct3D terrain's own chunk (0, 0): its positions and its pass's
    triangles (one slot, so one pass covering every cell)."""
    from tededit.d3d.terrain_passes import chunk_geometry, chunk_passes
    positions, _ = chunk_geometry(heights, np.zeros(heights.shape + (3,)), 0, 0)
    first, = chunk_passes(np.zeros(heights.shape, np.uint8), 0, 0)
    return positions, first.indices


def _gl_terrain(heights):
    """The OpenGL terrain's own mesh (terrain.build_mesh)."""
    from pathlib import Path
    from tededit.model import MapModel
    from tededit.terrain import build_mesh
    rows, cols = heights.shape
    mesh = build_mesh(MapModel(Path("synthetic.ted"), cols, rows, heights.astype(np.float32),
                               np.zeros(heights.shape, np.uint8), None, None, objects=[]))
    return mesh.vertices[:, :3], mesh.indices


@pytest.mark.parametrize("renderer", ["Direct3D9", "OpenGL"])
def test_drape_lies_on_each_renderers_terrain(renderer):
    """the drape is the terrain surface each renderer draws,
    plus DRAPE_LIFT, at every point: the same vertices and the same cell
    diagonal (non-coplanar cells included)."""
    surface = terrain_surface.D3D if renderer == "Direct3D9" else terrain_surface.GL
    terrain = _d3d_terrain if renderer == "Direct3D9" else _gl_terrain
    rng = np.random.default_rng(11)
    heights = rng.uniform(-30, 60, (32, 32))
    heights[4:6, 4:6] = [[0, 0], [0, 20]]                  # the review's probe cell
    whole = replace(PLACED, width=640, height=640, x=310.0, y=310.0, scale=1.0, rotation=0.0)
    vertices, quads = ri.drape(heights, whole)
    drape_tris = surface.triangles(quads)
    positions, terrain_tris = terrain(heights)
    points = np.column_stack((rng.uniform(0, 620, 400), rng.uniform(0, 620, 400)))
    points = np.vstack((points, [[90.0, 90.0]]))           # the probe cell's centre
    drape_z = _surface(vertices[:, :3], drape_tris, points)
    np.testing.assert_allclose(drape_z, _surface(positions, terrain_tris, points) + ri.DRAPE_LIFT, atol=1e-3)
    centre = drape_z[-1] - ri.DRAPE_LIFT
    assert centre == pytest.approx(10.0 if renderer == "Direct3D9" else 0.0, abs=1e-3)


def test_a_peak_in_a_large_footprint_is_never_cut_under():
    """no stride; a single-vertex peak in a 513 x 513 map
    covered by the image is a drape vertex at the peak's height."""
    heights = np.zeros((513, 513))
    heights[257, 300] = 20.0
    whole = replace(PLACED, width=1024, height=1024, x=5120.0, y=5120.0, scale=10.0, rotation=0.0)
    vertices, quads = ri.drape(heights, whole)
    assert len(vertices) == 513 * 513 and len(quads) == 512 * 512
    at = np.flatnonzero((vertices[:, 0] == 300 * 20) & (vertices[:, 1] == 257 * 20))
    assert len(at) == 1 and vertices[at[0], 2] == pytest.approx(20.0 + ri.DRAPE_LIFT)


def test_drape_off_the_map_is_empty():
    far = replace(PLACED, x=5000.0)
    vertices, quads = ri.drape(np.zeros((9, 9)), far)
    assert vertices.shape == (0, 5) and quads.shape == (0, 4)


def test_padded_texture_and_tga():
    rgba = np.zeros((3, 5, 4), np.uint8)
    rgba[..., 0] = 200
    rgba[..., 3] = 255
    rgba[0, 0] = (10, 20, 30, 40)
    canvas, (su, ou, sv, ov) = ri.padded(rgba)
    assert canvas.shape == (8, 8, 4)                       # a power of two, two texels over
    assert (canvas[0] == 0).all() and (canvas[:, 0] == 0).all() and (canvas[4:] == 0).all()
    np.testing.assert_array_equal(canvas[1:4, 1:6], rgba)
    # u = 0 lands on the first image texel's left edge, u = 1 on the last's right edge.
    assert ou == pytest.approx(1 / 8) and su == pytest.approx(5 / 8)
    assert ov == pytest.approx(1 / 8) and sv == pytest.approx(3 / 8)
    data = ri.tga_bytes(rgba)
    header = struct.unpack("<BBBHHBHHHHBB", data[:18])
    assert header[2] == 2 and header[8:] == (5, 3, 32, 0x28)       # top-origin BGRA
    assert data[18:22] == bytes((30, 20, 10, 40))
    assert len(data) == 18 + 5 * 3 * 4
