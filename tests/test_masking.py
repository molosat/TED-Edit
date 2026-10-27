"""Brush mask filters (X1): the shared judge, the window mask and its use."""

import numpy as np
import pytest

from tededit import masking, scatter, shaping, slope_rule
from tededit.features import ZoneInfo
from tededit.scatter import Filters
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import flat_map, make_editable_map  # noqa: F401

ALL = (slice(0, 33), slice(0, 33))


@pytest.fixture
def rough_map(tmp_path):
    rng = np.random.default_rng(11)
    heights = (rng.integers(-60, 60, (33, 33)).cumsum(axis=1)).astype(np.int16)
    layers = rng.integers(0, 4, (33, 33)).astype(np.int16)
    doc = make_editable_map(tmp_path, heights, layers=layers)
    doc.passability[:] = rng.choice([1, 2, 32], (33, 33))
    return doc


def zone(index, cells):
    return ZoneInfo(index, f"Z{index}", (0.0, 0.0, 0.0), (), (), tuple((x, y, 1) for x, y in cells), 0)


def test_inactive_filters_admit_everything(rough_map):
    assert not masking.active(masking.MASK_OFF)
    mask = masking.window_mask(rough_map, *ALL, masking.MASK_OFF)
    assert mask.shape == (33, 33) and mask.all()
    # Invert alone, with no criterion set, is no mask.
    assert not masking.active(Filters(codes=None, skip_occupied=False, invert=True))


def test_height_range(rough_map):
    doc = rough_map
    h = doc.heights.astype(np.float64) * doc.height_scale
    lo, hi = np.percentile(h, 30), np.percentile(h, 70)
    f = Filters(codes=None, skip_occupied=False, height_min=lo, height_max=hi)
    assert masking.active(f)
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), (h >= lo) & (h <= hi))


def test_slope_range_matches_slope_plane(rough_map):
    doc = rough_map
    rows, cols = slice(3, 20), slice(5, 30)
    plane = slope_rule.slope_plane(doc.heights)[rows, cols]
    np.testing.assert_allclose(slope_rule.slope_window(doc.heights, rows, cols), plane, atol=1e-4)
    f = Filters(codes=None, skip_occupied=False, slope_min=5.0, max_slope=30.0)
    np.testing.assert_array_equal(masking.window_mask(doc, rows, cols, f), (plane >= 5.0) & (plane <= 30.0))


def test_slots_codes_and_zones(rough_map):
    doc = rough_map
    f = Filters(codes=frozenset({32}), skip_occupied=False)
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), doc.passability == 32)
    f = Filters(codes=None, skip_occupied=False, slots=frozenset({1, 2}))
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), np.isin(doc.layers, (1, 2)))
    doc.zones = (zone(0, [(1, 1), (2, 1)]), zone(1, [(2, 1), (5, 6)]))
    f = Filters(codes=None, skip_occupied=False, zones=frozenset({1}))
    expected = np.zeros((33, 33), bool)
    expected[6, 5] = True            # (2, 1) belongs to the lower index
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), expected)
    plane = masking.zone_plane(doc.zones, (33, 33))
    assert plane.dtype == np.int16 and plane[1, 2] == 0 and plane[6, 5] == 1 and plane[0, 0] == -1


def test_invert_flips_only_the_filters(rough_map):
    doc = rough_map
    f = Filters(codes=frozenset({32}), skip_occupied=False, invert=True)
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), doc.passability != 32)


def test_unknown_slot_or_zone_is_ignored(rough_map):
    doc = rough_map
    for f in (Filters(codes=None, skip_occupied=False, slots=frozenset({99})),
              Filters(codes=None, skip_occupied=False, zones=frozenset({7}))):
        assert not masking.window_mask(doc, *ALL, f).any()
    assert not scatter.judge(Filters(codes=None, skip_occupied=False, slots=frozenset({99})),
                             slots=doc.layers).any()


def test_apply_to_window_zeroes_masked_and_protected(rough_map):
    doc = rough_map
    doc.set_sidecar(Sidecar((ProtectRegion("a", ((0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0))),)),
                    label="Protect region")
    window = shaping.Window(slice(0, 20), slice(0, 20), np.ones((20, 20), np.float32), np.zeros((20, 20)))
    f = Filters(codes=frozenset({32}), skip_occupied=False)
    out = masking.apply_to_window(doc, window, f)
    keep = (doc.passability[:20, :20] == 32) & ~doc.protected[:20, :20]
    np.testing.assert_array_equal(out.weight > 0, keep)
    assert out.rows == window.rows and out.cols == window.cols and out.target is window.target


def test_scatter_accept_mask_unchanged(tmp_path):
    rng = np.random.default_rng(4)
    heights = rng.integers(-2000, 2000, (33, 33)).astype(np.int16)
    doc = make_editable_map(tmp_path, heights)
    doc.passability[:] = rng.choice([1, 2, 32], (33, 33))
    ground = scatter.Ground.of(doc)
    points = rng.uniform(-50, 700, (500, 2))
    f = Filters(max_slope=25.0, height_min=-40.0, height_max=60.0, codes=frozenset({1, 32}))
    got = scatter.accept_mask(points, ground, f)
    # The rule before the shared judge, written out.
    x, y = points[:, 0], points[:, 1]
    x0, y0, x1, y1 = ground.extent
    ok = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    ix = np.clip(((np.where(ok, x, 0.0) + 10.0) / 20.0).astype(np.intp), 0, 32)
    iy = np.clip(((np.where(ok, y, 0.0) + 10.0) / 20.0).astype(np.intp), 0, 32)
    ok &= ground.slope[iy, ix] <= 25.0
    from tededit.terrain import sample_heights
    hh = sample_heights(ground.world, np.where(ok, x, 0.0), np.where(ok, y, 0.0))
    ok &= (hh >= -40.0) & (hh <= 60.0)
    ok &= np.isin(ground.passability[iy, ix], [1, 32])
    ok &= ~ground.occupied[iy, ix]
    np.testing.assert_array_equal(got, ok)
    assert ok.any() and not ok.all()
