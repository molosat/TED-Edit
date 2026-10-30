"""Hover parity against the pre-optimization algorithms, plus generous budgets."""
import math
from time import perf_counter_ns

import numpy as np
import pytest

from tededit import terrain_surface
from tededit.brushes import Brush
from tededit.brush_outline import brush_outline
from tededit.d3d.overlays import pick_terrain
from tededit.terrain import HeightfieldGeometry, sample_height, sample_heights

CELL = 20.0


def reference_brush_outline(heights, centre_world, brush):
    if heights is None or brush is None:
        return ()
    geometry = heights if isinstance(heights, HeightfieldGeometry) else HeightfieldGeometry(heights)
    heights = geometry.heights
    centre = np.asarray(centre_world, dtype=float)
    if (not geometry.valid
            or centre.shape != (2,) or not np.isfinite(centre).all()
            or not math.isfinite(brush.radius) or brush.radius <= 0):
        return ()
    radius = brush.radius
    if brush.shape == "square":
        corners = np.array(((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)), dtype=float)
        points = np.concatenate([a+(b-a)*np.arange(64)[:, None]/64 for a, b in zip(corners, corners[1:])])
    else:
        angles = np.arange(128)*2*math.pi/128
        points = np.c_[np.cos(angles), np.sin(angles)]
    points = centre + radius*points
    points = np.vstack((points, points[0]))
    xmax, ymax = (heights.shape[1]-1)*20., (heights.shape[0]-1)*20.

    def clip(a, b):
        delta = b-a
        lo, hi = 0., 1.
        for p, q in ((-delta[0], a[0]), (delta[0], xmax-a[0]),
                     (-delta[1], a[1]), (delta[1], ymax-a[1])):
            if abs(p) < 1e-12:
                if q < 0:
                    return None
            elif p < 0:
                lo = max(lo, q/p)
            else:
                hi = min(hi, q/p)
        if lo >= hi:
            return None
        return np.clip(a+lo*delta, (0, 0), (xmax, ymax)), np.clip(a+hi*delta, (0, 0), (xmax, ymax))

    paths = []
    for a, b in zip(points, points[1:]):
        segment = clip(a, b)
        if segment is None:
            continue
        start, end = segment
        if paths and np.allclose(paths[-1][-1], start, rtol=0, atol=1e-7):
            paths[-1].append(end)
        else:
            paths.append([start, end])
    if len(paths) > 1 and np.allclose(paths[-1][-1], paths[0][0], rtol=0, atol=1e-7):
        paths[0] = paths[-1]+paths[0][1:]
        paths.pop()
    # Draped as the outline is: on the triangles, split at
    # their rows, columns and diagonals (test_terrain_surface checks those).
    return tuple(terrain_surface.D3D.polyline(heights, np.asarray(path)[:, :2], .1).astype(np.float32)
                 for path in paths)


def _bilinear(heights, x, y):
    rows, columns = heights.shape
    fx = np.clip(x / CELL, 0, columns - 1)
    fy = np.clip(y / CELL, 0, rows - 1)
    ix = np.minimum(np.floor(fx).astype(np.int64), columns - 2)
    iy = np.minimum(np.floor(fy).astype(np.int64), rows - 2)
    tx, ty = fx - ix, fy - iy
    h00, h10 = heights[iy, ix], heights[iy, ix + 1]
    h01, h11 = heights[iy + 1, ix], heights[iy + 1, ix + 1]
    return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty


def _slab(origin, direction, low, high):
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = 1.0 / direction
        t0, t1 = (low - origin) * inverse, (high - origin) * inverse
    near = np.nanmax(np.minimum(t0, t1), axis=-1)
    far = np.nanmin(np.maximum(t0, t1), axis=-1)
    return near, far


def reference_pick_terrain(heights, origin, direction, step=5.0):
    """First intersection of the ray with the bilinear heightfield, or None."""
    from tededit.terrain import HeightfieldGeometry
    geometry = heights if isinstance(heights, HeightfieldGeometry) else HeightfieldGeometry(heights)
    if not geometry.valid:
        return None
    heights = geometry.heights
    origin, direction = np.asarray(origin, dtype=np.float64), np.asarray(direction, dtype=np.float64)
    low, high = geometry.bounds
    near, far = _slab(origin, direction, low, high)
    near = max(float(near), 0.0)
    if not far >= near:
        return None
    t = np.append(np.arange(near, far, step), far)
    points = origin + t[:, None] * direction
    above = points[:, 2] - _bilinear(heights, points[:, 0], points[:, 1])
    hits = np.flatnonzero(above <= 0)
    if not len(hits):
        return None
    i = int(hits[0])
    if i == 0:
        return points[0]
    a, b = t[i - 1], t[i]
    for _ in range(30):
        mid = (a + b) / 2
        p = origin + mid * direction
        if p[2] - _bilinear(heights, np.array([p[0]]), np.array([p[1]]))[0] <= 0:
            b = mid
        else:
            a = mid
    return origin + b * direction


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
@pytest.mark.parametrize("coordinate_dtype", [np.float32, np.float64])
def test_vectorized_height_samples_exactly_match_scalar(dtype, coordinate_dtype):
    rng = np.random.default_rng(31)
    heights = rng.uniform(-1000, 1000, (19, 27)).astype(dtype)
    xy = rng.uniform(-100, 700, (500, 2))
    xy = np.vstack((xy, [[0, 0], [520, 360], [20, 40], [520, 120]])).astype(coordinate_dtype)
    expected = [sample_height(heights, x, y) for x, y in xy]
    np.testing.assert_array_equal(sample_heights(heights, xy[:, 0], xy[:, 1]), expected)
    np.testing.assert_array_equal(sample_heights(None, xy[:, 0], 0), np.zeros(len(xy)))
    np.testing.assert_array_equal(sample_heights(heights, xy[:5, 0, None], xy[:7, 1]),
                                  [[sample_height(heights, x, y) for y in xy[:7, 1]]
                                   for x in xy[:5, 0]])


@pytest.mark.parametrize("shape", ["circle", "square"])
@pytest.mark.parametrize("size", [(19, 27), (257, 257)])
def test_vectorized_outline_matches_original(shape, size):
    rng = np.random.default_rng(312)
    heights = rng.uniform(-1000, 1000, size).astype(np.float32)
    geometry = HeightfieldGeometry(heights)
    xmax, ymax = (size[1]-1)*20., (size[0]-1)*20.
    cases = [((x, y), radius) for x, y in
             ((xmax/2, ymax/2), (0, 0), (xmax, ymax), (0, ymax/2),
              (xmax/2, 0), (-100, -100), (xmax+100, ymax+100))
             for radius in (1e-9, 1., 100., xmax/2, xmax, 4*xmax)]
    cases += [(tuple(rng.uniform((-xmax, -ymax), (2*xmax, 2*ymax))),
               float(10**rng.uniform(-5, math.log10(3*max(xmax, ymax)))))
              for _ in range(250)]
    # Exact corner crossings, tangencies, separated arcs and closing-seam joins.
    cases += [((100, 100), math.sqrt(20000)), ((100, 100), 100),
              ((xmax/2, ymax/2), min(xmax, ymax)*.6),
              ((xmax+50, ymax/2), 100), ((-100, -100), 100)]
    for centre, radius in cases:
        brush = Brush(shape=shape, radius=radius)
        actual = brush_outline(geometry, centre, brush)
        expected = reference_brush_outline(geometry, centre, brush)
        assert isinstance(actual, tuple) and len(actual) == len(expected), (centre, radius)
        for path, reference in zip(actual, expected):
            assert path.dtype == np.float32 and path.flags.c_contiguous
            np.testing.assert_array_equal(path, reference, err_msg=str((centre, radius)))
    # The uncached entry point has the same contract.
    np.testing.assert_array_equal(brush_outline(heights, (100, 100), Brush())[0],
                                  reference_brush_outline(heights, (100, 100), Brush())[0])


def test_cell_ray_traversal_matches_original():
    rng = np.random.default_rng(765)
    for size in ((2, 2), (19, 27), (257, 257)):
        heights = rng.uniform(-500, 500, size).astype(np.float32)
        geometry = HeightfieldGeometry(heights)
        xmax, ymax = (size[1]-1)*20., (size[0]-1)*20.
        for _ in range(220):
            origin = rng.uniform((-xmax/2, -ymax/2, -600), (1.5*xmax, 1.5*ymax, 1500))
            target = rng.uniform((0, 0, -500), (xmax, ymax, 500))
            direction = target-origin
            direction /= np.linalg.norm(direction)
            step = float(rng.choice([.5, 5., 17., 100.]))
            expected = reference_pick_terrain(geometry, origin, direction, step)
            actual = pick_terrain(geometry, origin, direction, step)
            if expected is None:
                assert actual is None
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("direction", [(0, 0, -1), (0, 0, 1), (1, 0, 0),
                                       (0, 1, 0), (1, 1, -.01), (-1, -1, -.1)])
def test_cell_ray_edges_and_sampled_narrow_crossings(direction):
    heights = np.zeros((33, 33), dtype=np.float32)
    heights[1::2, 1::2] = 1000
    geometry = HeightfieldGeometry(heights)
    direction = np.array(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    for origin in ((0, 0, 100), (640, 640, 100), (320, 320, 2000),
                   (320, 320, 0), (-20, 20, 500), (20, -20, 500), (10, 10, 500)):
        for step in (5., 99., 5000.):
            expected = reference_pick_terrain(geometry, origin, direction, step)
            actual = pick_terrain(geometry, origin, direction, step)
            if expected is None:
                assert actual is None
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)


def test_hover_median_budget():
    # Cached snapshots are the real hover entry point. A 2 ms budget leaves
    # ample headroom above the sub-ms target; medians ignore scheduler spikes.
    y, x = np.mgrid[:257, :257]
    geometry = HeightfieldGeometry((100*np.sin(x/17)+60*np.cos(y/23)).astype(np.float32))
    for shape in ("circle", "square"):
        brush = Brush(radius=350, shape=shape)
        for _ in range(5):
            brush_outline(geometry, (2500, 2500), brush)
        timings = []
        for i in range(50):
            start = perf_counter_ns()
            brush_outline(geometry, (2500+i, 2500-i), brush)
            timings.append((perf_counter_ns()-start)/1e6)
        assert np.median(timings) < 2., (shape, np.median(timings))
