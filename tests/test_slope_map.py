"""The slope heat map's compute (X2), Qt-free."""

import math
import statistics
import time

import numpy as np
import pytest

from tededit import kernel, slope_map, slope_rule
from tededit.document import MapDocument

SCALE = 25 / 512


def bumpy(n=65, scale=300, seed=5):
    return np.random.default_rng(seed).normal(0, scale, (n, n)).astype(np.int16)


def test_degrees_and_steep_match_the_rule():
    h = bumpy()
    result = slope_map.compute(h, SCALE, None)
    np.testing.assert_array_equal(result.degrees, slope_rule.slope_plane(h))
    np.testing.assert_array_equal(result.steep, slope_rule.steep_plane(h))
    assert not result.changes.any()          # no passability: nothing to mark
    assert result.steep_count == int(result.steep.sum())


def test_contour_is_the_steep_boundary(monkeypatch):
    steep = np.zeros((20, 20), bool)
    steep[5:10, 5:10] = True
    monkeypatch.setattr(slope_rule, "steep_plane", lambda h: steep.copy())
    result = slope_map.compute(np.zeros((20, 20), np.int16), SCALE, None)
    ring = steep.copy()
    ring[6:9, 6:9] = False
    np.testing.assert_array_equal(result.contour, ring)
    edge = np.zeros((20, 20), bool)
    edge[:3, :3] = True
    monkeypatch.setattr(slope_rule, "steep_plane", lambda h: edge.copy())
    result = slope_map.compute(np.zeros((20, 20), np.int16), SCALE, None)
    assert result.contour[0, 0] == False and result.contour[2, 2] and result.contour[0, 2]   # noqa: E712


def test_changes_mark_what_a_whole_reset_would_change(tmp_path):
    from editing_helpers import make_editable_map
    h = bumpy(33, 400)
    doc = make_editable_map(tmp_path, h)
    raw = doc.preview_bytes
    reset = MapDocument.from_bytes(kernel.import_kernel_module("ted_passreset").reset_passability(raw))
    result = slope_map.compute(doc.heights, doc.height_scale, doc.passability)
    np.testing.assert_array_equal(result.changes, reset.passability != doc.passability)
    assert result.change_count == int((reset.passability != doc.passability).sum()) > 0


def test_rgba_colours():
    h = np.zeros((20, 20), np.int16)
    h[8:12, 8:12] = 3000
    p = np.ones((20, 20), np.uint16)
    result = slope_map.compute(h, SCALE, p)
    assert tuple(result.rgba[10, 3, :3]) == (40, 160, 60)          # flat, outside the border band
    assert result.rgba.shape == (20, 20, 4) and result.rgba.dtype == np.uint8
    contour_only = result.contour & ~result.changes
    change_on_contour = result.contour & result.changes
    assert contour_only.any() or change_on_contour.any()
    if contour_only.any():
        assert (result.rgba[contour_only][:, :3] == slope_map.CONTOUR_RGB).all()
    assert change_on_contour.any()
    assert (result.rgba[change_on_contour][:, :3] == slope_map.CHANGE_RGB).all()
    assert (result.rgba[result.changes][:, :3] == slope_map.CHANGE_RGB).all()
    assert slope_map.ramp(np.array([0.0]))[0].tolist() == [40, 160, 60]
    assert slope_map.ramp(np.array([slope_map.threshold_degrees()]))[0].tolist() == [240, 220, 40]
    assert slope_map.ramp(np.array([60.0]))[0].tolist() == [200, 40, 30]


def _argb(rgb):
    alpha = int(round(slope_map.MESH_ALPHA * 255))
    return (alpha << 24) | (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])


def test_mesh_stride_and_colours():
    h = bumpy(33, 300)
    p = np.ones((33, 33), np.uint16)
    result = slope_map.compute(h, SCALE, p)
    vertices, indices = result.vertices, result.indices
    assert vertices.shape == (1024 * 4, 6) and vertices.dtype == np.float32
    assert indices.shape == (1024 * 6,) and indices.dtype == np.uint32
    colours = vertices[:, 3].copy().view(np.uint32).reshape(-1, 4)
    assert (colours == colours[:, :1]).all()
    world = h.astype(np.float32) * np.float32(SCALE) + np.float32(slope_map.MESH_LIFT)
    quad = 0
    for r in range(32):
        for c in range(32):
            block = (slice(r, r + 2), slice(c, c + 2))
            if result.changes[block].any():
                expected = _argb(slope_map.CHANGE_RGB)
            elif result.contour[block].any():
                expected = _argb(slope_map.CONTOUR_RGB)
            else:
                expected = _argb(slope_map.ramp(np.array([result.degrees[block].max()]))[0])
            assert colours[quad, 0] == expected, (r, c)
            corners = vertices[quad * 4:quad * 4 + 4, :3]
            np.testing.assert_allclose(corners[:, :2], [(c * 20, r * 20), ((c + 1) * 20, r * 20),
                                                        ((c + 1) * 20, (r + 1) * 20), (c * 20, (r + 1) * 20)])
            np.testing.assert_allclose(corners[:, 2], [world[r, c], world[r, c + 1], world[r + 1, c + 1],
                                                       world[r + 1, c]], atol=1e-3)
            quad += 1
    assert indices[:12].tolist() == [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
    flat = slope_map.compute(np.full((513, 513), 100, np.int16), SCALE, None)
    count = len(flat.indices) // 6
    assert 0 < count <= slope_map.MESH_QUADS
    np.testing.assert_allclose(flat.vertices[:, 2], 100 * SCALE + slope_map.MESH_LIFT, rtol=1e-6)
    assert flat.vertices[:, 0].max() == 512 * 20 and flat.vertices[:, 1].max() == 512 * 20


def test_summary_text():
    result = slope_map.compute(bumpy(), SCALE, np.ones((65, 65), np.uint16))
    assert f"Steep by the Reset rule (over {slope_map.threshold_degrees():.1f}°)" in result.summary
    assert "(over 16.3°)" in result.summary and "would change" in result.summary
    assert math.isclose(slope_map.threshold_degrees(), 16.26, abs_tol=0.01)


def test_compute_budget_offscreen():
    h = np.random.default_rng(1).normal(0, 300, (513, 513)).astype(np.int16)
    p = np.ones((513, 513), np.uint16)
    slope_map.compute(h[:65, :65], SCALE, p[:65, :65])      # the normal table, built once
    times = []
    for _ in range(3):
        start = time.perf_counter()
        slope_map.compute(h, SCALE, p)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) <= 1.0, times
