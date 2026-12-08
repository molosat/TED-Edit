"""Test the Qt-free stamp targets, clipped footprint and slope measurement."""

from dataclasses import replace

import numpy as np
import pytest

from tededit.shaping import CELL, Window, blend
from tededit.terrain_stamps import StampSpec, mesa_cliff_blocks, stamp_window

FLAT = np.zeros((128, 128))
DEFAULT_STAMP = StampSpec("Hill", (1280.0, 1280.0), 400.0, 60.0, 20.0, 0.2,
                          0.5, 0.8, 1.0, 0.0, 7, 40.0, 0.0)


def target_at(window: Window, x: float, y: float) -> float:
    return float(window.target[round(y / CELL) - window.rows.start,
                               round(x / CELL) - window.cols.start])


def test_crater_lowers_the_centre_and_raises_the_rim() -> None:
    window: Window | None = stamp_window(replace(DEFAULT_STAMP, shape="Crater"), FLAT)
    assert window is not None
    assert target_at(window, 1280.0, 1280.0) == pytest.approx(-60.0, abs=1.0)
    assert target_at(window, 1280.0 + 400.0, 1280.0) > 10.0


def test_hill_on_a_slope_keeps_the_slope() -> None:
    slope: np.ndarray = np.tile(np.arange(128, dtype=float) * 5.0, (128, 1))
    window: Window | None = stamp_window(replace(DEFAULT_STAMP, radius_world=300.0, height_world=50.0), slope)
    assert window is not None
    assert target_at(window, 1280.0 + 300.0 + CELL, 1280.0) == pytest.approx(slope[64, 64 + 15 + 1], abs=2.0)
    assert target_at(window, 1280.0, 1280.0) == slope[64, 64] + 50.0


def test_mesa_top_is_one_level() -> None:
    slope: np.ndarray = np.tile(np.arange(128, dtype=float) * 5.0, (128, 1))
    window: Window | None = stamp_window(replace(DEFAULT_STAMP, shape="Mesa", height_world=80.0, top_ratio=0.8, roughness_ratio=0.5), slope)
    assert window is not None
    x: np.ndarray = np.arange(window.cols.start, window.cols.stop) * CELL
    y: np.ndarray = np.arange(window.rows.start, window.rows.stop) * CELL
    top: np.ndarray = window.target[np.hypot(x - 1280.0, y[:, None] - 1280.0) <= 200.0]
    assert np.ptp(top) == pytest.approx(0.0, abs=0.5)
    assert top[0] == pytest.approx(slope[64, 64] + 80.0, abs=1.0)


def test_same_seed_same_heights_other_seed_differs() -> None:
    stamp: StampSpec = replace(DEFAULT_STAMP, roughness_ratio=0.5, seed=7)
    first: Window | None = stamp_window(stamp, FLAT)
    repeated: Window | None = stamp_window(stamp, FLAT)
    other: Window | None = stamp_window(replace(stamp, seed=8), FLAT)
    assert first is not None and repeated is not None and other is not None
    assert np.array_equal(first.target, repeated.target) and not np.array_equal(first.target, other.target)


def test_half_off_map_clips_and_wholly_off_map_is_none() -> None:
    clipped: Window | None = stamp_window(replace(DEFAULT_STAMP, centre=(0.0, 0.0), radius_world=300.0), FLAT)
    assert clipped is not None and clipped.rows.start == clipped.cols.start == 0
    assert stamp_window(replace(DEFAULT_STAMP, centre=(-5000.0, -5000.0), radius_world=300.0), FLAT) is None


def test_steep_mesa_blocks_and_gentle_one_does_not() -> None:
    mesa: StampSpec = replace(DEFAULT_STAMP, shape="Mesa", height_world=120.0, radius_world=1000.0)
    assert mesa_cliff_blocks(replace(mesa, cliff_steepness_ratio=1.0), FLAT, 1.0)
    assert not mesa_cliff_blocks(replace(mesa, cliff_steepness_ratio=0.1), FLAT, 1.0)


def test_angle_rotates_seeded_roughness() -> None:
    stamp: StampSpec = replace(DEFAULT_STAMP, roughness_ratio=0.5)
    first: Window | None = stamp_window(stamp, FLAT)
    turned: Window | None = stamp_window(replace(stamp, angle_deg=90.0), FLAT)
    assert first is not None and turned is not None
    assert not np.array_equal(first.target, turned.target)
    np.testing.assert_allclose(turned.target, np.rot90(first.target, -1), atol=1e-12)


def test_basin_lowers_existing_ground_and_blends_its_edge() -> None:
    slope: np.ndarray = np.tile(np.arange(128, dtype=float) * 5.0, (128, 1))
    window: Window | None = stamp_window(replace(DEFAULT_STAMP, shape="Basin"), slope)
    assert window is not None
    assert target_at(window, 1280.0, 1280.0) == slope[64, 64] - 60.0
    new, _ = blend(slope[window.rows, window.cols], window, 1.0)
    row: int = 64 - window.rows.start
    assert new[row, -2] < slope[64, 64 + 21]
    assert new[row, -1] == slope[64, 64 + 22]


def test_blend_leaves_the_noisy_mesa_cliff_unchanged() -> None:
    mesa: StampSpec = replace(DEFAULT_STAMP, shape="Mesa", roughness_ratio=0.5, blend_world=0.0)
    hard_edge: Window | None = stamp_window(mesa, FLAT)
    soft_edge: Window | None = stamp_window(replace(mesa, blend_world=160.0), FLAT)
    assert hard_edge is not None and soft_edge is not None
    rows = slice(hard_edge.rows.start - soft_edge.rows.start, hard_edge.rows.stop - soft_edge.rows.start)
    cols = slice(hard_edge.cols.start - soft_edge.cols.start, hard_edge.cols.stop - soft_edge.cols.start)
    inside: np.ndarray = hard_edge.weight > 0
    np.testing.assert_array_equal(hard_edge.target[inside], soft_edge.target[rows, cols][inside])
