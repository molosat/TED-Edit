"""Ramp and plateau geometry (W1), Qt-free."""

import numpy as np
import pytest

from tededit import shaping, slope_rule
from tededit.shaping import PlateauSpec, RampSpec

HS = 25 / 512


def ramp(start=(200.0, 320.0), end=(600.0, 320.0), width=120.0, side_falloff=40.0,
         profile="linear", h0=0.0, h1=40.0):
    return RampSpec(start, end, width, side_falloff, profile, h0, h1)


def applied(heights, window, mode="both"):
    out = heights.copy()
    new, _ = shaping.blend(heights[window.rows, window.cols], window, HS, mode)
    out[window.rows, window.cols] = new
    return out


def world(heights, iy, ix):
    return float(heights[iy, ix]) * HS


def test_ramp_linear_profile_hits_end_heights():
    flat = np.zeros((33, 41), dtype=np.int16)
    window = shaping.ramp_window(ramp(), flat.shape)
    out = applied(flat, window)
    # Axis row 16; start x=200 (ix 10), end x=600 (ix 30), middle ix 20.
    assert world(out, 16, 10) == pytest.approx(0.0, abs=HS)
    assert world(out, 16, 20) == pytest.approx(20.0, abs=HS)
    assert world(out, 16, 30) == pytest.approx(40.0, abs=HS)
    assert world(out, 16, 15) == pytest.approx(10.0, abs=HS)


def test_ramp_s_curve_midpoint_and_flat_ends():
    flat = np.zeros((33, 41), dtype=np.int16)
    out = applied(flat, shaping.ramp_window(ramp(profile="s-curve"), flat.shape))
    assert world(out, 16, 20) == pytest.approx(20.0, abs=HS)
    # t = 0.25: p = 0.15625 (linear would give 0.25).
    assert world(out, 16, 15) == pytest.approx(40 * 0.15625, abs=HS)
    # Flat ends: the first step is far smaller than the linear one.
    assert world(out, 16, 11) - world(out, 16, 10) < 0.5
    assert world(out, 16, 30) - world(out, 16, 29) < 0.5


def test_ramp_side_falloff_is_smoothstep():
    window = shaping.ramp_window(ramp(), (33, 41))
    col = 20 - window.cols.start
    def w(iy):
        return float(window.weight[iy - window.rows.start, col])
    for iy in (16, 17, 18, 19, 13):
        assert w(iy) == 1.0          # d <= W/2 = 60
    assert w(20) == pytest.approx(0.5)   # d = 80 = W/2 + F/2
    assert w(12) == pytest.approx(0.5)
    rows = range(window.rows.start, window.rows.stop)
    assert 21 not in rows or w(21) == 0.0   # d = 100 = W/2 + F


def test_ramp_leaves_vertices_beyond_its_ends():
    heights = np.full((33, 41), 200, dtype=np.int16)
    out = applied(heights, shaping.ramp_window(ramp(), heights.shape))
    np.testing.assert_array_equal(out[:, :10], heights[:, :10])
    np.testing.assert_array_equal(out[:, 31:], heights[:, 31:])
    assert (out[16, 10:31] != 200).any()


def test_ramp_degenerate_returns_none():
    assert shaping.ramp_window(ramp(end=(200.0, 320.0)), (33, 41)) is None
    assert shaping.ramp_window(ramp(width=0.0), (33, 41)) is None
    # Wholly off the grid.
    assert shaping.ramp_window(ramp(start=(5000.0, 5000.0), end=(6000.0, 5000.0)), (33, 41)) is None


SQUARE = ((200.0, 200.0), (400.0, 200.0), (400.0, 400.0), (200.0, 400.0))


def test_plateau_inside_full_weight_outside_falls_off():
    window = shaping.plateau_window(PlateauSpec(SQUARE, 30.0, 40.0, "both"), (33, 33))
    def w(iy, ix):
        return float(window.weight[iy - window.rows.start, ix - window.cols.start])
    assert w(15, 15) == 1.0 and w(10, 10) == 1.0 and w(20, 20) == 1.0
    assert w(15, 21) == pytest.approx(0.5)      # 20 units outside, F = 40
    assert w(15, 22) == pytest.approx(0.0)
    np.testing.assert_allclose(window.target, 30.0)
    out = applied(np.zeros((33, 33), dtype=np.int16), window)
    assert world(out, 15, 15) == pytest.approx(30.0, abs=HS)
    assert out[0, 0] == 0


def test_plateau_even_odd_lasso():
    # A bow-tie: two triangles meeting at (300, 300).
    bowtie = ((200.0, 200.0), (400.0, 400.0), (400.0, 200.0), (200.0, 400.0))
    window = shaping.plateau_window(PlateauSpec(bowtie, 30.0, 0.0, "both"), (33, 33))
    def w(iy, ix):
        return float(window.weight[iy - window.rows.start, ix - window.cols.start])
    assert w(15, 11) == 1.0 and w(15, 19) == 1.0     # left and right lobes
    assert w(11, 15) == 0.0 and w(19, 15) == 0.0     # top and bottom gaps


def test_plateau_raise_only_never_lowers():
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, 15:] = round(60 / HS)
    window = shaping.plateau_window(PlateauSpec(SQUARE, 30.0, 40.0, "raise"), heights.shape)
    out = applied(heights, window, "raise")
    assert (out >= heights).all()
    assert world(out, 15, 12) == pytest.approx(30.0, abs=HS)
    np.testing.assert_array_equal(out[:, 15:], heights[:, 15:])
    lowered = applied(heights, window, "lower")
    assert (lowered <= heights).all() and (lowered[:, :14] == 0).all()


def test_plateau_under_three_corners_returns_none():
    shape = (33, 33)
    assert shaping.plateau_window(PlateauSpec(SQUARE[:2], 30.0, 40.0, "both"), shape) is None
    repeated = (SQUARE[0], SQUARE[1], SQUARE[1], SQUARE[0])
    assert shaping.plateau_window(PlateauSpec(repeated, 30.0, 40.0, "both"), shape) is None
    assert shaping.plateau_window(PlateauSpec((), 30.0, 40.0, "both"), shape) is None


def test_shapes_clip_at_the_grid_edge():
    shape = (33, 33)
    half_off = shaping.ramp_window(ramp(start=(-300.0, 320.0), end=(300.0, 320.0)), shape)
    assert half_off is not None
    assert half_off.cols.start == 0 and half_off.rows.start >= 0
    assert half_off.cols.stop <= 33 and half_off.rows.stop <= 33
    assert half_off.weight.shape == (half_off.rows.stop - half_off.rows.start,
                                     half_off.cols.stop - half_off.cols.start)
    outside = ((-100.0, -100.0), (900.0, -100.0), (900.0, 200.0), (-100.0, 200.0))
    window = shaping.plateau_window(PlateauSpec(outside, 30.0, 40.0, "both"), shape)
    assert (window.rows.start, window.cols.start, window.cols.stop) == (0, 0, 33)
    assert window.rows.stop <= 33
    out = applied(np.zeros(shape, dtype=np.int16), window)
    assert out.shape == shape


def test_tier_snap():
    assert shaping.tier_snap(74.0, 50.0) == 50.0
    assert shaping.tier_snap(76.0, 50.0) == 100.0
    assert shaping.tier_snap(-30.0, 50.0) == -50.0
    assert shaping.tier_snap(37.5, 0) == 37.5


def cliff():
    # Ground 0 for x < 640, a 60-unit plateau from x = 640 on, 41 x 81.
    heights = np.zeros((41, 81), dtype=np.int16)
    heights[:, 32:] = round(60 / HS)
    return heights


def full_band_steep(heights, spec):
    window = shaping.ramp_window(spec, heights.shape)
    out = applied(heights, window)
    steep = slope_rule.steep_mask(out, window.rows, window.cols)
    return steep & shaping.band_interior(window)


def test_lengthen_moves_lower_end_and_clears_steep():
    heights = cliff()
    spec = ramp(start=(520.0, 400.0), end=(680.0, 400.0), h0=0.0, h1=60.0)
    assert full_band_steep(heights, spec).any()
    longer, found = shaping.lengthen(spec, heights, HS)
    assert found
    assert longer.end == spec.end and longer.h1 == spec.h1 and longer.h0 == spec.h0
    assert longer.start[1] == pytest.approx(400.0) and longer.start[0] < spec.start[0]
    length = float(np.hypot(longer.end[0] - longer.start[0], longer.end[1] - longer.start[1]))
    assert length % 20 == pytest.approx(0.0, abs=1e-6) or length % 20 == pytest.approx(20.0, abs=1e-6)
    assert length <= 4 * 160 + 1e-6
    assert not full_band_steep(heights, longer).any()
    # The shortest such length: one step less is still steep.
    shorter = RampSpec((longer.start[0] + 20, 400.0), *(getattr(longer, f) for f in
                       ("end", "width", "side_falloff", "profile", "h0", "h1")))
    if np.hypot(spec.end[0] - shorter.start[0], 0) > 160:
        assert full_band_steep(heights, shorter).any()


def test_lengthen_moves_the_lower_end_when_it_is_the_end():
    heights = cliff()[:, ::-1].copy()
    spec = ramp(start=(920.0, 400.0), end=(1080.0, 400.0), h0=60.0, h1=0.0)
    longer, found = shaping.lengthen(spec, heights, HS)
    assert found and longer.start == spec.start and longer.end[0] > spec.end[0]


def test_lengthen_reports_failure_past_four_times():
    heights = np.zeros((41, 81), dtype=np.int16)
    spec = ramp(start=(400.0, 400.0), end=(440.0, 400.0), h0=0.0, h1=200.0)
    result, found = shaping.lengthen(spec, heights, HS)
    assert not found and result == spec


def full_weight_steep(heights, spec):
    """Oracle: the ramp applied, then the editor rule over every full-weight
    vertex off the 2-vertex border (no interior erosion)."""
    window = shaping.ramp_window(spec, heights.shape)
    out = applied(heights, window)
    steep = slope_rule.steep_mask(out, window.rows, window.cols)
    iy = np.arange(window.rows.start, window.rows.stop)[:, None]
    ix = np.arange(window.cols.start, window.cols.stop)[None, :]
    h, w = heights.shape
    inside = (ix >= 2) & (ix < w - 2) & (iy >= 2) & (iy < h - 2)
    return steep & (window.weight == 1.0) & inside, (window.weight == 1.0) & inside


def test_lengthen_narrow_ramp_judges_its_full_weight_vertices():
    heights = np.zeros((41, 81), dtype=np.int16)
    # 20 wide: the 3x3 interior of the full-weight band is empty.
    steep_spec = ramp(start=(400.0, 400.0), end=(440.0, 400.0), width=20.0, side_falloff=0.0, h0=0.0, h1=200.0)
    steep, tested = full_weight_steep(heights, steep_spec)
    assert tested.any() and steep.any()
    assert shaping.lengthen(steep_spec, heights, HS) == (steep_spec, False)
    # Up the cliff: lengthening finds a narrow ramp whose every full-weight
    # vertex is walkable.
    up = ramp(start=(520.0, 400.0), end=(680.0, 400.0), width=20.0, side_falloff=120.0, h0=0.0, h1=60.0)
    assert full_weight_steep(cliff(), up)[0].any()
    result, found = shaping.lengthen(up, cliff(), HS)
    steep, tested = full_weight_steep(cliff(), result)
    assert found and result.start[0] < up.start[0] and tested.any() and not steep.any()


def test_lengthen_keeps_a_walkable_ramp():
    heights = np.zeros((41, 81), dtype=np.int16)
    spec = ramp(start=(200.0, 400.0), end=(1000.0, 400.0), h0=0.0, h1=20.0)
    assert shaping.lengthen(spec, heights, HS) == (spec, True)


def test_blend_counts_clamps():
    heights = np.full((33, 41), 32000, dtype=np.int16)
    window = shaping.ramp_window(ramp(h0=2000.0, h1=2000.0), heights.shape)
    new, clamps = shaping.blend(heights[window.rows, window.cols], window, HS)
    w = window.weight.astype(np.float64)
    expected = np.rint(32000 + w * (2000 / HS - 32000)) > 32767
    assert clamps == int(np.count_nonzero(expected & (w > 0))) > 0
    assert new.dtype == np.int16 and new.max() == 32767
    _, none = shaping.blend(heights[window.rows, window.cols], window, HS, "lower")
    assert none == 0


def test_ramp_outline_is_a_closed_footprint():
    outline = shaping.ramp_outline(ramp())
    assert len(outline) == 5 and outline[0] == outline[-1]
    xs, ys = zip(*outline)
    assert min(xs) == pytest.approx(200.0) and max(xs) == pytest.approx(600.0)
    assert min(ys) == pytest.approx(320.0 - 100.0) and max(ys) == pytest.approx(320.0 + 100.0)


def test_predicted_surface_subsamples_blend_heights():
    rng = np.random.default_rng(4)
    heights = rng.integers(-200, 200, (161, 161)).astype(np.int16)
    spec = ramp(start=(200.0, 1600.0), end=(3000.0, 1600.0), width=2000.0, side_falloff=200.0, h0=0.0, h1=90.0)
    window = shaping.ramp_window(spec, heights.shape)
    new, _ = shaping.blend(heights[window.rows, window.cols], window, HS)
    surface = shaping.predicted_surface(window, new, HS)
    assert surface.z.size <= shaping.SURFACE_VERTICES + 2 * 161
    # Oracle: each sampled vertex's predicted world height, read straight
    # from the blended grid at the sample's world position.
    for j, y in enumerate(surface.y):
        for i, x in enumerate(surface.x):
            iy, ix = int(round(y / 20)), int(round(x / 20))
            assert surface.z[j, i] == pytest.approx(float(new[iy - window.rows.start, ix - window.cols.start]) * HS)
    # The window's corners are kept, so the surface spans the whole window.
    assert surface.x[0] == window.cols.start * 20 and surface.x[-1] == (window.cols.stop - 1) * 20
    assert surface.y[0] == window.rows.start * 20 and surface.y[-1] == (window.rows.stop - 1) * 20
    small = shaping.ramp_window(ramp(), (33, 41))
    full = shaping.predicted_surface(small, np.zeros(small.weight.shape, np.int16), HS)
    assert full.z.shape == small.weight.shape                     # small windows are not subsampled
