"""Canyon sizing against the map: footprint share of the play area, cut depth below the local rim, and the default
depth capped by the reference's relief. Synthetic parents only; the tool wrapper is tested elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

from tededit import shaping
from tededit.agent.authoring import canyon_generator, canyon_measurements
from tededit.agent.authoring.canyon_generator import CanyonParameters, CanyonResult

SIDE_VERTICES = 161
SIDE_WORLD: float = (SIDE_VERTICES - 1) * shaping.CELL
CENTRE_WORLD: float = SIDE_WORLD * canyon_generator.HALF_RATIO
PARENT_HEIGHT_WORLD = 300.0
SEED = 9
# A ridge across the course two thirds of the way down: rising 0.5 of the depth, it once cut 1.5 times as deep.
RIDGE_ALONG_RATIO = 2 / 3
RIDGE_HEIGHT_TO_DEPTH_RATIO = 0.5
RIDGE_HALF_WIDTH_WORLD = 300.0
# The acceptance ceiling the generator's bed rule keeps under.
MAX_CUT_TO_DEPTH_RATIO = 1.3
SMALL_RELIEF_RANGE_WORLD = 100.0
LARGE_RELIEF_RANGE_WORLD = 1000.0
# A narrow play strip along the course makes the canyon take more than a quarter of it.
NARROW_PLAY_HALF_WIDTH_WORLD = 400.0
# A map this many times as wide as it is long leaves the same canyon well under a quarter of the play area.
WIDE_MAP_WIDTH_RATIO = 3


def make_flat_parent(width_ratio: int = 1) -> np.ndarray:
    width_vertices: int = width_ratio * (SIDE_VERTICES - 1) + 1
    return np.full((SIDE_VERTICES, width_vertices), PARENT_HEIGHT_WORLD)


def course_points_world() -> np.ndarray:
    return np.array(((CENTRE_WORLD, 0.0), (CENTRE_WORLD, SIDE_WORLD)))


def generate_plain_canyon(
    parent_world: np.ndarray, play_area: np.ndarray | None = None
) -> CanyonResult:
    return canyon_generator.generate_canyon(
        parent_world,
        course_points_world(),
        "stepped_canyon",
        SEED,
        tributary_count=0,
        crossing_count=0,
        play_area=play_area,
    )


def test_canyon_reports_footprint_share() -> None:
    parent_world: np.ndarray = make_flat_parent()
    columns_world: np.ndarray = np.indices(parent_world.shape)[1] * shaping.CELL
    narrow_play: np.ndarray = np.abs(columns_world - CENTRE_WORLD) <= NARROW_PLAY_HALF_WIDTH_WORLD
    result: CanyonResult = generate_plain_canyon(parent_world, narrow_play)
    assert result.size is not None
    footprint: np.ndarray = (
        parent_world - result.heights_world > canyon_measurements.FOOTPRINT_MIN_CUT_WORLD
    )
    assert result.size.footprint_share_of_play_ratio == pytest.approx(
        float(np.mean(footprint[narrow_play]))
    )
    cut_world: np.ndarray = (parent_world - result.heights_world)[footprint]
    assert result.size.cut_depth_world_max == pytest.approx(float(np.max(cut_world)))
    assert (
        result.size.cut_depth_world_p50
        <= result.size.cut_depth_world_p90
        <= result.size.cut_depth_world_max
    )
    assert result.size.footprint_share_of_play_ratio > (
        canyon_generator.MAX_FOOTPRINT_SHARE_OF_PLAY_RATIO
    )
    assert len(result.warnings) == 1
    assert "floor_width_world" in result.warnings[0]
    assert "landform_class" in result.warnings[0]
    whole_map: CanyonResult = generate_plain_canyon(make_flat_parent(WIDE_MAP_WIDTH_RATIO))
    assert whole_map.size is not None
    assert whole_map.size.footprint_share_of_play_ratio < (
        canyon_generator.MAX_FOOTPRINT_SHARE_OF_PLAY_RATIO
    )
    assert whole_map.warnings == ()


def test_cut_depth_follows_local_rim() -> None:
    parent_world: np.ndarray = make_flat_parent()
    depth_world: float = canyon_generator.CLASS_DEFAULTS["stepped_canyon"].depth_world
    rows_world: np.ndarray = np.indices(parent_world.shape)[0] * shaping.CELL
    ridge_ratio: np.ndarray = np.clip(
        1 - np.abs(rows_world - RIDGE_ALONG_RATIO * SIDE_WORLD) / RIDGE_HALF_WIDTH_WORLD, 0, 1
    )
    parent_world += RIDGE_HEIGHT_TO_DEPTH_RATIO * depth_world * ridge_ratio
    result: CanyonResult = generate_plain_canyon(parent_world)
    assert result.size is not None
    assert result.size.cut_depth_world_max <= MAX_CUT_TO_DEPTH_RATIO * depth_world
    # The ridge is still cut through: the bed keeps descending to the outlet.
    bed_world: np.ndarray = result.reaches[0].bed_world
    assert np.all(np.diff(bed_world) <= 0)


def test_default_depth_scales_with_reference_relief() -> None:
    prior: CanyonParameters = canyon_generator.CLASS_DEFAULTS["narrow_bedrock_gorge"]
    capped: CanyonParameters = canyon_generator.choose_class_parameters(
        "narrow_bedrock_gorge", SMALL_RELIEF_RANGE_WORLD
    )
    assert capped.depth_world == pytest.approx(
        canyon_generator.DEFAULT_DEPTH_TO_REFERENCE_RANGE_RATIO * SMALL_RELIEF_RANGE_WORLD
    )
    assert capped.floor_width_world == prior.floor_width_world
    assert (
        canyon_generator.choose_class_parameters(
            "narrow_bedrock_gorge", LARGE_RELIEF_RANGE_WORLD
        )
        == prior
    )
    assert canyon_generator.choose_class_parameters("narrow_bedrock_gorge", None) == prior
    ramp_world: np.ndarray = np.tile(np.arange(SIDE_VERTICES, dtype=float), (SIDE_VERTICES, 1))
    playable: np.ndarray = np.ones(ramp_world.shape, dtype=bool)
    expected_world: float = float(
        np.percentile(ramp_world, canyon_measurements.PLAYABLE_RANGE_HIGH_PERCENT)
        - np.percentile(ramp_world, canyon_measurements.PLAYABLE_RANGE_LOW_PERCENT)
    )
    assert canyon_measurements.measure_playable_height_range_world(
        ramp_world, playable
    ) == pytest.approx(expected_world)
