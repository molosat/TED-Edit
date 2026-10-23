"""The editor slope rule (Reset Passability's Clear/Steep) as a windowed numpy port."""

import numpy as np
import pytest

from tededit import kernel, slope_rule
from tededit.document import MapDocument
from editing_helpers import bumpy_map, make_editable_map  # noqa: F401


def kernel_codes(doc):
    reset = kernel.import_kernel_module("ted_passreset").reset_passability
    return MapDocument.from_bytes(reset(doc.preview_bytes)).passability


def everything(heights):
    return slice(0, heights.shape[0]), slice(0, heights.shape[1])


def test_steep_mask_equals_kernel_reset_on_bumpy_map(bumpy_map):
    codes = kernel_codes(bumpy_map)
    mask = slope_rule.steep_mask(bumpy_map.heights, *everything(bumpy_map.heights))
    assert mask.dtype == bool and mask.shape == codes.shape
    np.testing.assert_array_equal(mask, codes == 2)
    assert mask[16, 16] and not mask[10, 10]


def test_steep_mask_window_matches_whole_map(bumpy_map):
    full = slope_rule.steep_mask(bumpy_map.heights, *everything(bumpy_map.heights))
    window = slope_rule.steep_mask(bumpy_map.heights, slice(14, 19), slice(15, 20))
    np.testing.assert_array_equal(window, full[14:19, 15:20])
    edge = slope_rule.steep_mask(bumpy_map.heights, slice(0, 4), slice(29, 33))
    np.testing.assert_array_equal(edge, full[0:4, 29:33])


def test_reset_region_keeps_other_codes(bumpy_map):
    expected = kernel_codes(bumpy_map)
    passability = bumpy_map.passability.copy()
    passability[15, 15] = 0x20
    passability[17, 18] = 0x100
    passability[14, 14] = 2   # a code the rule replaces
    rows, cols = slice(12, 21), slice(12, 21)
    out = slope_rule.reset_region(passability, bumpy_map.heights, rows, cols)
    assert out.dtype == np.uint16 and out.shape == (9, 9)
    assert out[15 - 12, 15 - 12] == 0x20 and out[17 - 12, 18 - 12] == 0x100
    keep = np.ones((9, 9), dtype=bool)
    keep[3, 3] = keep[5, 6] = False
    np.testing.assert_array_equal(out[keep], expected[rows, cols][keep])
    # The caller's plane is not changed in place.
    assert passability[14, 14] == 2 and passability[15, 15] == 0x20


def test_border_vertices_are_steep(tmp_path):
    flat = np.zeros((12, 15), dtype=np.int16)
    mask = slope_rule.steep_mask(flat, *everything(flat))
    border = np.ones_like(mask)
    border[2:-2, 2:-2] = False
    np.testing.assert_array_equal(mask, border)
    doc = make_editable_map(tmp_path, flat)
    np.testing.assert_array_equal(kernel_codes(doc) == 2, mask)


def test_slope_degrees_flat_is_zero_and_45_on_a_ramp():
    flat = np.zeros((9, 9), dtype=np.int16)
    assert slope_rule.slope_degrees(flat, 80.0, 80.0) == pytest.approx(0.0, abs=1e-6)
    # Height rises 20 world units per 20-unit vertex step along x: 45 degrees.
    steps = round(20 / (25 / 512))
    ramp = np.tile(np.arange(9, dtype=np.int16) * steps, (9, 1))
    assert slope_rule.slope_degrees(ramp, 80.0, 80.0) == pytest.approx(45.0, abs=0.5)
    along_y = ramp.T.copy()
    assert slope_rule.slope_degrees(along_y, 81.0, 79.0) == pytest.approx(45.0, abs=0.5)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_steep_mask_equals_kernel_on_random_201(tmp_path, seed):
    rng = np.random.default_rng(seed)
    # Mixed relief: gentle noise everywhere plus a few cliffs, so both
    # codes and near-tie normals occur.
    values = rng.integers(-120, 120, size=(201, 201)).astype(np.int16)
    values[rng.integers(0, 201, 40), rng.integers(0, 201, 40)] = rng.integers(
        -30000, 30000, 40).astype(np.int16)
    doc = make_editable_map(tmp_path, values)
    np.testing.assert_array_equal(slope_rule.steep_mask(values, *everything(values)),
                                  kernel_codes(doc) == 2)
