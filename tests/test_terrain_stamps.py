"""Test the Qt-free stamp targets, clipped footprint and slope measurement."""

from collections.abc import Callable
from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest

from tededit import slope_rule
from tededit.shaping import CELL, Window, blend
from tededit.terrain_stamps import StampSpec, mesa_cliff_blocks, stamp_window

FLAT = np.zeros((128, 128))
DEFAULT_STAMP = StampSpec("Hill", (1280.0, 1280.0), 400.0, 60.0, 20.0, 0.2,
                          0.5, 0.8, 1.0, 0.0, 7, 40.0, 0.0)
MAX_STAMP_RADIUS_WORLD = 2000.0
LARGE_MESA_MAP_SIDE_VERTICES = 241
MESA_HOVER_BUDGET_SECONDS = 0.15
MAX_MESA_HOVER_SAMPLES = 1024
CLIFF_TEST_HEIGHT_WORLD = 120.0
CLIFF_TEST_RADIUS_WORLD = 1000.0
GENTLE_CLIFF_STEEPNESS_RATIO = 0.1
CLIPPED_MESA_ROUGHNESS_RATIO = 0.5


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
    mesa: StampSpec = replace(DEFAULT_STAMP, shape="Mesa", height_world=CLIFF_TEST_HEIGHT_WORLD,
                              radius_world=CLIFF_TEST_RADIUS_WORLD)
    assert mesa_cliff_blocks(replace(mesa, cliff_steepness_ratio=1.0), FLAT, 1.0)
    assert not mesa_cliff_blocks(replace(mesa, cliff_steepness_ratio=GENTLE_CLIFF_STEEPNESS_RATIO), FLAT, 1.0)


def test_mesa_cliff_matches_dense_slope_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    def steep_from_dense_window(heights: np.ndarray, rows: slice, cols: slice, samples: np.ndarray) -> np.ndarray:
        return slope_rule.steep_mask(heights, rows, cols, border=False)[samples]

    mesa: StampSpec = replace(DEFAULT_STAMP, shape="Mesa", height_world=CLIFF_TEST_HEIGHT_WORLD,
                              radius_world=CLIFF_TEST_RADIUS_WORLD)
    specs: tuple[StampSpec, ...] = (
        replace(mesa, cliff_steepness_ratio=1.0),
        replace(mesa, cliff_steepness_ratio=GENTLE_CLIFF_STEEPNESS_RATIO),
        replace(mesa, centre=(0.0, 0.0), roughness_ratio=CLIPPED_MESA_ROUGHNESS_RATIO),
    )
    actual: tuple[bool, ...] = tuple(mesa_cliff_blocks(spec, FLAT, 1.0) for spec in specs)
    monkeypatch.setattr(slope_rule, "steep_samples", steep_from_dense_window)
    assert actual == tuple(mesa_cliff_blocks(spec, FLAT, 1.0) for spec in specs)


def test_max_radius_mesa_cliff_fits_hover_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    side_vertices: int = LARGE_MESA_MAP_SIDE_VERTICES
    heights: np.ndarray = np.zeros((side_vertices, side_vertices), dtype=np.int16)
    mesa: StampSpec = replace(DEFAULT_STAMP, shape="Mesa", centre=(MAX_STAMP_RADIUS_WORLD, MAX_STAMP_RADIUS_WORLD),
                              radius_world=MAX_STAMP_RADIUS_WORLD, cliff_steepness_ratio=1.0)
    quantise: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] = slope_rule._quantised_z
    sample_counts: list[int] = []

    def count_quantised_samples(normal_x: np.ndarray, normal_y: np.ndarray, normal_z: np.ndarray) -> np.ndarray:
        sample_counts.append(normal_z.size)
        return quantise(normal_x, normal_y, normal_z)

    monkeypatch.setattr(slope_rule, "_quantised_z", count_quantised_samples)
    slope_rule.warm()
    start_seconds: float = perf_counter()
    mesa_cliff_blocks(mesa, heights, 1.0)
    assert perf_counter() - start_seconds < MESA_HOVER_BUDGET_SECONDS
    assert 0 < sum(sample_counts) <= MAX_MESA_HOVER_SAMPLES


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
