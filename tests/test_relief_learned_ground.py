"""Learn and synthesize broad ground and bounded rock from synthetic references; optional shipped calibration."""
from __future__ import annotations

from dataclasses import asdict, replace
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import pytest

from tededit import headless, shaping, slope_rule
from tededit.agent.authoring import relief_generator, relief_profile, relief_raster
from tededit.agent import census, reference, tools_relief
from tededit.document import MapDocument
# Analytic reference: six kilometres of broad 2 km undulations with 120-unit rock knobs.
SYNTHETIC_SIDE_CELLS = 301
GROUND_AMPLITUDE_WORLD = 30.0
GROUND_WAVELENGTH_WORLD = 2000.0
ROCK_AMPLITUDE_WORLD = 90.0
ROCK_RADIUS_WORLD = 120.0
ROCK_CENTRES_WORLD = (800.0, 2200.0, 3800.0, 5200.0)
FLOOR_WORLD = 100.0
HEIGHT_SCALE_RATIO = 2.0
FULL_TURN_RADIANS = 2.0 * np.pi
SINE_RMS_RATIO = 1.0 / np.sqrt(2.0)
# Smoothing removes local structure, but must retain most of a known broad wave's spread.
GROUND_SPREAD_TOLERANCE_RATIO = 0.15
GENERATED_SPREAD_FACTOR_RATIO = 1.5
# Missing rock cells and finite-window edges perturb the analytic correlation-length estimate.
GROUND_SCALE_TOLERANCE_RATIO = 0.30
SEEDS = (0, 1, 2)
# Shipped Endor's rock roughness and broad ground as measure_relief_profile reads them (2026-11-17) on the temperate
# family profile: one floor at 2.5 with 26.8% of the open ground standing a pond depth over it and 0.6% under it.
ENDOR_BROAD_GROUND_PROFILE: relief_profile.ReliefProfile = replace(
    relief_profile.FAMILY_RELIEF_PROFILES["temperate"], rock_fine_rms_world=15.57, ground_rms_world=31.0,
    ground_scale_world=1334.0, ground_over_floor_share=0.268, ground_under_floor_share=0.006, floor_height_world=2.5)
# The forest map: 311 vertices a side, playable from vertex 34 to 276.
FOREST_SIDE_CELLS = 311
FOREST_PLAYABLE_FIRST_CELL = 34
FOREST_PLAYABLE_STOP_CELL = 277
# Endor has 1.3% of its playable area a pond depth under the floor datum; an earlier run generated relief had 41.3%.
MAX_UNDER_FLOOR_SHARE = 0.05
# Generated terraces stand over the floor on the learned share of open ground, within the census departure factor.
TERRACE_SHARE_FACTOR_RATIO = 1.3
# The lowest open ground is the floor: its first percentile stands within the floor tolerance of the datum.
LOWEST_OPEN_GROUND_PERCENT = 1.0


def make_synthetic_reference() -> tuple[np.ndarray, np.ndarray]:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SYNTHETIC_SIDE_CELLS, SYNTHETIC_SIDE_CELLS)) * shaping.CELL
    heights: np.ndarray = FLOOR_WORLD + GROUND_AMPLITUDE_WORLD * np.sin(
        FULL_TURN_RADIANS * columns / GROUND_WAVELENGTH_WORLD)
    for row in ROCK_CENTRES_WORLD:
        for column in ROCK_CENTRES_WORLD:
            heights += ROCK_AMPLITUDE_WORLD * np.exp(
                -((rows - row) ** 2 + (columns - column) ** 2) / ROCK_RADIUS_WORLD ** 2)
    return heights, np.ones_like(heights, dtype=bool)


def test_broad_ground_measurement_retains_known_spread_and_ignores_datum() -> None:
    heights: np.ndarray
    region: np.ndarray
    heights, region = make_synthetic_reference()
    outcrops: np.ndarray = relief_profile.find_outcrops(heights, region)
    spread_world: float
    scale_world: float
    spread_world, scale_world = relief_profile.measure_broad_ground(heights, region, outcrops)
    shifted_spread_world: float
    shifted_scale_world: float
    shifted_spread_world, shifted_scale_world = relief_profile.measure_broad_ground(
        heights + FLOOR_WORLD, region, outcrops)
    expected_world: float = GROUND_AMPLITUDE_WORLD * SINE_RMS_RATIO
    assert spread_world == pytest.approx(expected_world, rel=GROUND_SPREAD_TOLERANCE_RATIO)
    expected_scale_world: float = (GROUND_WAVELENGTH_WORLD / FULL_TURN_RADIANS
                                   / relief_profile.LATTICE_CORRELATION_LENGTH_RATIO)
    assert scale_world == pytest.approx(expected_scale_world, rel=GROUND_SCALE_TOLERANCE_RATIO)
    assert shifted_spread_world == pytest.approx(spread_world)
    assert shifted_scale_world == pytest.approx(scale_world)


@pytest.mark.parametrize('seed', SEEDS)
def test_synthetic_reference_generates_distributed_height_variation(seed: int) -> None:
    heights: np.ndarray
    region: np.ndarray
    heights, region = make_synthetic_reference()
    profile: relief_profile.ReliefProfile = relief_profile.measure_relief_profile(heights, region)
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, profile, seed)
    expected_world: float = float(heights[region].std())
    measured_world: float = float(generated.heights_world[region].std())
    assert expected_world / GENERATED_SPREAD_FACTOR_RATIO <= measured_world <= expected_world * GENERATED_SPREAD_FACTOR_RATIO
    assert np.isfinite(generated.heights_world).all()
    expected_massif_count: int = len(ROCK_CENTRES_WORLD) ** 2
    assert generated.massif_count == expected_massif_count
    assert not np.allclose(generated.heights_world, heights - heights.mean())


def test_broad_ground_and_rock_measurements_scale_in_world_units() -> None:
    heights: np.ndarray
    region: np.ndarray
    heights, region = make_synthetic_reference()
    outcrops: np.ndarray = relief_profile.find_outcrops(heights, region)
    spread_world: float
    scale_world: float
    spread_world, scale_world = relief_profile.measure_broad_ground(heights, region, outcrops)
    scaled_spread_world: float
    scaled_scale_world: float
    scaled_spread_world, scaled_scale_world = relief_profile.measure_broad_ground(
        heights * HEIGHT_SCALE_RATIO, region, outcrops)
    assert scaled_spread_world == pytest.approx(spread_world * HEIGHT_SCALE_RATIO)
    assert scaled_scale_world == pytest.approx(scale_world)


def test_level_residual_keeps_legacy_surface_shapes() -> None:
    heights: np.ndarray
    region: np.ndarray
    heights, region = make_synthetic_reference()
    measured: relief_profile.ReliefProfile = relief_profile.measure_relief_profile(heights, region)
    # A level residual has no rising massif body; its own tier generator supplies the broad heights.
    residual: relief_profile.ReliefProfile = replace(measured, massif_body_rise_world=0.0)
    legacy: relief_profile.ReliefProfile = replace(residual, ground_rms_world=0.0, ground_scale_world=0.0,
                                                  rock_fine_rms_world=0.0, massif_area_share=0.0)
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, residual, SEEDS[0])
    expected: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, legacy, SEEDS[0])
    np.testing.assert_array_equal(generated.heights_world, expected.heights_world)
    np.testing.assert_array_equal(generated.massif_mask, expected.massif_mask)


def generate_forest_relief(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Endor-like relief over the forest playable area: its heights, the playable mask, the open ground and the
    floor datum."""
    playable: np.ndarray = np.zeros((FOREST_SIDE_CELLS, FOREST_SIDE_CELLS), dtype=bool)
    playable[FOREST_PLAYABLE_FIRST_CELL:FOREST_PLAYABLE_STOP_CELL,
             FOREST_PLAYABLE_FIRST_CELL:FOREST_PLAYABLE_STOP_CELL] = True
    heights_world: np.ndarray = relief_generator.generate_relief(
        playable, ENDOR_BROAD_GROUND_PROFILE, seed).heights_world
    outcrops: np.ndarray = relief_profile.find_outcrops(heights_world, playable)
    open_ground: np.ndarray = playable & ~relief_raster.grow_mask(outcrops, relief_profile.OPEN_GROUND_CLEARANCE_STEPS)
    floor_world: float = relief_profile.measure_floor_height_world(heights_world, playable, outcrops)
    return heights_world, playable, open_ground, floor_world


@pytest.mark.parametrize('seed', SEEDS)
def test_generated_floor_is_one_level(seed: int) -> None:
    """tanh basins split the floor in two levels, 41.3% of the play area a pond depth under the datum."""
    heights_world: np.ndarray
    playable: np.ndarray
    open_ground: np.ndarray
    floor_world: float
    heights_world, playable, open_ground, floor_world = generate_forest_relief(seed)
    low_floor_world: float = floor_world - relief_profile.FLOOR_LEVEL_TOLERANCE_WORLD
    assert float(np.mean(heights_world[playable] < low_floor_world)) <= MAX_UNDER_FLOOR_SHARE
    lowest_open_world: float = float(np.percentile(heights_world[open_ground], LOWEST_OPEN_GROUND_PERCENT))
    assert lowest_open_world >= low_floor_world


@pytest.mark.parametrize('seed', SEEDS)
def test_broad_ground_rises_as_terraces(seed: int) -> None:
    """Over the one floor, terraces stand on the learned share of the open ground (the two-level floor put half of
    it a terrace height over a low floor datum)."""
    heights_world: np.ndarray
    open_ground: np.ndarray
    floor_world: float
    heights_world, _, open_ground, floor_world = generate_forest_relief(seed)
    terrace_share: float
    under_share: float
    terrace_share, under_share = relief_profile.measure_floor_level_shares(
        heights_world, open_ground, np.zeros_like(open_ground), floor_world)
    learned_share: float = ENDOR_BROAD_GROUND_PROFILE.ground_over_floor_share
    assert learned_share / TERRACE_SHARE_FACTOR_RATIO <= terrace_share <= learned_share * TERRACE_SHARE_FACTOR_RATIO
    assert terrace_share > under_share


@lru_cache(maxsize=1)
def load_shipped_game() -> headless.Game:
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    if configured is None or not (Path(configured) / "Data").is_dir():
        pytest.skip("Set TEDEDIT_GAME_ROOT for the slow shipped relief comparison")
    return reference.stock_context(headless.load_game(Path(configured)))


@lru_cache(maxsize=2)
def learn_shipped_relief(planet: str, frame_type: census.FrameType) -> tuple[bytes, tools_relief.LearnedRelief]:
    game: headless.Game = load_shipped_game()
    map_path: str = f'DATA/ART/MAPS/_MP_LAND_{planet.upper()}.TED'
    data: bytes = game.data.read(map_path)
    document: MapDocument = MapDocument.from_bytes(data, persist_cache=False)
    return data, tools_relief.learn_from_map(planet, document, frame_type)


# Census frame classes of these two fixtures; synthesis receives only the learned numbers.
@pytest.mark.parametrize('planet, frame_type', (('Tatooine', 'none'), ('Endor', 'mountain')))
@pytest.mark.parametrize('seed', SEEDS)
def test_slow_shipped_default_relief_gates(planet: str, frame_type: census.FrameType, seed: int) -> None:
    data: bytes
    learned: tools_relief.LearnedRelief
    data, learned = learn_shipped_relief(planet, frame_type)
    document: MapDocument = MapDocument.from_bytes(data, persist_cache=False)
    # The default scope follows the measured frame class, with no planet-specific generation rule.
    window: shaping.Window
    _, window = tools_relief._choose_window(document, {}, learned)
    region: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    region[window.rows, window.cols] = window.weight >= tools_relief.FULL_WEIGHT_RATIO
    playable: np.ndarray = census._build_rim_playable_mask(document)
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(
        region, learned.profile, seed, heap_region=region & playable)
    original: np.ndarray = document.heights.copy()
    expected_flat_share: float = float(np.mean(
        slope_rule.slope_plane(original) < reference.ROLLING_SLOPE_MIN_DEGREES))
    inside_world: np.ndarray = original[window.rows, window.cols] * document.height_scale
    target_world: np.ndarray = generated.heights_world[window.rows, window.cols] + FLOOR_WORLD
    blended_world: np.ndarray = inside_world + window.weight * (target_world - inside_world)
    document.heights[window.rows, window.cols] = np.rint(blended_world / document.height_scale).astype(np.int16)
    changed: np.ndarray = np.zeros(region.shape, dtype=bool)
    changed[window.rows, window.cols] = window.weight > 0.0
    np.testing.assert_array_equal(document.heights[~changed], original[~changed])
    metrics: tools_relief.ReliefMetrics = tools_relief.measure_relief_metrics(document)
    measured: dict[str, float] = asdict(metrics)
    measured_flat_share: float = float(np.mean(
        slope_rule.slope_plane(document.heights) < reference.ROLLING_SLOPE_MIN_DEGREES))
    assert expected_flat_share / census.REFERENCE_DEPARTURE_FACTOR_RATIO <= measured_flat_share
    assert measured_flat_share <= expected_flat_share * census.REFERENCE_DEPARTURE_FACTOR_RATIO
    assert not tools_relief.list_needle_problems(metrics, learned.reference_metrics)
    expected: dict[str, float] = asdict(learned.reference_metrics)
    for metric in (*census.PLAYABLE_SLOPE_METRICS, *census.PLAYABLE_RELIEF_METRICS, 'fine_relief_rms_world_units'):
        assert expected[metric] / census.REFERENCE_DEPARTURE_FACTOR_RATIO <= measured[metric] <= expected[metric] * census.REFERENCE_DEPARTURE_FACTOR_RATIO, (planet, seed, metric, measured[metric], expected[metric])
    assert measured['relief_blob_kurtosis'] <= min(census.RELIEF_BLOB_KURTOSIS_MAX,
        expected['relief_blob_kurtosis'] * census.RELIEF_BLOB_KURTOSIS_MAX_REFERENCE_RATIO)
