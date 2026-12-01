"""The slope heat map's compute (X2), Qt-free."""

import math
import statistics
import time

import numpy as np
import pytest

from tededit import kernel, slope_map, slope_rule, tint_drape
from tededit.document import MapDocument


def bumpy(n=65, scale=300, seed=5):
    return np.random.default_rng(seed).normal(0, scale, (n, n)).astype(np.int16)


def test_degrees_and_steep_match_the_rule():
    h = bumpy()
    result = slope_map.compute(h, None)
    np.testing.assert_array_equal(result.degrees, slope_rule.slope_plane(h))
    np.testing.assert_array_equal(result.steep, slope_rule.steep_plane(h))
    assert not result.changes.any()          # no passability: nothing to mark
    assert result.steep_count == int(result.steep.sum())


def test_contour_is_the_steep_boundary(monkeypatch):
    steep = np.zeros((20, 20), bool)
    steep[5:10, 5:10] = True
    monkeypatch.setattr(slope_rule, "steep_plane", lambda h: steep.copy())
    result = slope_map.compute(np.zeros((20, 20), np.int16), None)
    ring = steep.copy()
    ring[6:9, 6:9] = False
    np.testing.assert_array_equal(result.contour, ring)
    edge = np.zeros((20, 20), bool)
    edge[:3, :3] = True
    monkeypatch.setattr(slope_rule, "steep_plane", lambda h: edge.copy())
    result = slope_map.compute(np.zeros((20, 20), np.int16), None)
    assert result.contour[0, 0] == False and result.contour[2, 2] and result.contour[0, 2]   # noqa: E712


def test_changes_mark_what_a_whole_reset_would_change(tmp_path):
    from editing_helpers import make_editable_map
    h = bumpy(33, 400)
    doc = make_editable_map(tmp_path, h)
    raw = doc.preview_bytes
    reset = MapDocument.from_bytes(kernel.import_kernel_module("ted_passreset").reset_passability(raw))
    result = slope_map.compute(doc.heights, doc.passability)
    np.testing.assert_array_equal(result.changes, reset.passability != doc.passability)
    assert result.change_count == int((reset.passability != doc.passability).sum()) > 0


def test_rgba_colours():
    h = np.zeros((20, 20), np.int16)
    h[8:12, 8:12] = 3000
    p = np.ones((20, 20), np.uint16)
    result = slope_map.compute(h, p)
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


def expected_block(result, rows, cols):
    """The colour the rule gives one block of vertices."""
    if result.changes[rows, cols].any():
        return slope_map.CHANGE_RGB
    if result.contour[rows, cols].any():
        return slope_map.CONTOUR_RGB
    return tuple(slope_map.ramp(np.array([result.degrees[rows, cols].max()]))[0])


@pytest.mark.parametrize("n, stride", [(33, 1), (404, 3)])
def test_tint_stride_and_colours(n, stride):
    """One colour per block of ``stride`` cells (vertices shared at the
    block's edges), at MESH_ALPHA; 404 vertices a side is over
    tint_drape.QUADS cells, so 3 x 3 blocks, as on myrkr."""
    h = bumpy(n, 300)
    p = np.ones((n, n), np.uint16)
    p[::7, ::5] = slope_rule.STEEP
    result = slope_map.compute(h, p)
    tint = result.tint
    blocks = -(-(n - 1) // stride)
    assert tint.stride == stride and tint.shape == (n, n) and tint.rgba.shape == (blocks, blocks, 4)
    assert blocks * blocks <= tint_drape.QUADS
    assert (tint.rgba[..., 3] == round(slope_map.MESH_ALPHA * 255)).all()
    rng = np.random.default_rng(2)
    for r, c in [(0, 0), (blocks - 1, blocks - 1), *rng.integers(0, blocks, (60, 2))]:
        rows = slice(r * stride, min(r * stride + stride, n - 1) + 1)
        cols = slice(c * stride, min(c * stride + stride, n - 1) + 1)
        assert tuple(tint.rgba[r, c, :3]) == tuple(expected_block(result, rows, cols)), (r, c)
    flat = slope_map.compute(np.full((513, 513), 100, np.int16), None).tint
    assert flat.stride == 3 and flat.span() == (0, 512)
    assert (flat.rgba[..., :3] == slope_map.ramp(np.array([0.0]))[0]).all()


def test_summary_text():
    result = slope_map.compute(bumpy(), np.ones((65, 65), np.uint16))
    assert f"Steep by the Reset rule (over {slope_map.threshold_degrees():.1f}°)" in result.summary
    assert "(over 16.3°)" in result.summary and "would change" in result.summary
    assert math.isclose(slope_map.threshold_degrees(), 16.26, abs_tol=0.01)


def test_compute_budget_offscreen():
    h = np.random.default_rng(1).normal(0, 300, (513, 513)).astype(np.int16)
    p = np.ones((513, 513), np.uint16)
    slope_map.compute(h[:65, :65], p[:65, :65])      # the normal table, built once
    times = []
    # This thread's CPU time: other processes on a loaded machine do not count.
    for _ in range(3):
        start = time.thread_time()
        slope_map.compute(h, p)
        times.append(time.thread_time() - start)
    assert statistics.median(times) <= 1.0, times
