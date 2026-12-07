"""Synthetic canyon morphology, drainage and agent integration without a game install.
Measurements inspect the resulting terrain, not just generation parameters.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider

from tededit import fields, paths, shaping, slope_rule, terrain_noise
from tededit.agent.authoring import canyon_generator, canyon_measurements, layout_planner, water_profile
from tededit.agent import (
    AgentContext,
    AgentToolError,
    river_crossings,
    run_tool,
    tools_canyon,
    tools_layout,
    tools_reference,
    tools_terrain,
)
from tededit.agent.authoring.canyon_generator import CanyonResult, DrainageReach
from tededit.agent.authoring.canyon_measurements import (
    CanyonSection,
    CrossingSuggestion,
    ReachMeasurements,
)
from tededit.document import MapDocument
from tededit.terrain import sample_heights

SIDE_VERTICES = 161
SIDE_WORLD = (SIDE_VERTICES - 1) * shaping.CELL
CENTRE_WORLD = SIDE_WORLD * canyon_generator.HALF_RATIO
PARENT_HEIGHT_WORLD = 300.0
HEIGHT_SCALE_WORLD = 25.0 / 512.0
SEED = 9
OTHER_SEED = 17
BRIDGE_TEST_DEPTH_WORLD = 105.0
BRIDGE_TEST_SPAN_WORLD = 229.0
BRIDGE_TEST_COUNT = 2
BRIDGE_TEST_COUNTS: tuple[int, ...] = (1, 2, 3, 4)
BRIDGE_TEST_NEIGHBOUR_SECTION_COUNT = 3
BRIDGE_TEST_MIN_BROAD_RIM_WORLD = 300.0
BRIDGE_TEST_DEPTH_TOLERANCE_RATIO = 0.1
BRIDGE_TEST_NEIGHBOUR_DISTANCE_WORLD = 360.0
BRIDGE_TEST_HELD_OFFSET_WORLD = 300.0
BRIDGE_TEST_BEND_WORLD = 200.0
# The tool tests' course swings this share of the map side aside, past the natural excursion floor.
TOOL_COURSE_BEND_SIDE_RATIO = 0.15
BRIDGE_TEST_INVALID_COUNTS: tuple[object, ...] = (-1, 1.5, True)
BRIDGE_TEST_INVALID_SPANS_WORLD: tuple[float, ...] = (
    0.0,
    -1.0,
    float("nan"),
    float("inf"),
)
OUTLET_TOLERANCE_WORLD = 0.1
# A straight slot across a tilted plateau: the parent rises across the channel, so its low bank sits under the
# parent's centre-line height.
SLOPED_PARENT_SIDE_VERTICES = 81
SLOPED_PARENT_CENTRE_HEIGHT_WORLD = 100.0
SLOPED_PARENT_RISE_RATIO = 0.1
SLOPED_PARENT_SLOT_HALF_WIDTH_WORLD = 100.0
MIN_BENCH_PERSISTENCE_RATIO = 0.2
RESERVATION_SLICE = slice(30, 45)
RESERVATION_COLUMNS = slice(30, 42)
SAND_SLOT = 0
ROCK_SLOT = 1
SECOND_ROCK_SLOT = 2
GRAVEL_SLOT = 3
SLOT_COUNT = 64
FORD_WIDTH_WORLD = 160.0
AUTHORED_CODE = paths.IMPASSABLE
MIN_WALL_SLOPE_DEGREES = 45.0
MIN_WALL_VERTEX_COUNT = 100
MIN_PERSISTENT_BENCH_COUNT = 2
MIN_TRIBUTARY_SINUOSITY_RATIO = 1.02
MIN_REACH_WIDTH_RATIO = 1.1
MIN_BENCH_WIDTH_VARIATION_RATIO = 0.1
TEST_BENCH_INNER_WORLD = 200.0
TEST_BENCH_OUTER_WORLD = 400.0
RIM_TEST_SIDE_CELLS = 40
RIM_TEST_CUT_COLUMN = 10
RIM_TEST_NEAR_COLUMNS = slice(11, 13)
RIM_TEST_MIDDLE_COLUMNS = slice(13, 15)
RIM_TEST_MIDDLE_ROWS = slice(0, 20)
RIM_TEST_COVERAGE: tuple[float, ...] = (1.0, 0.5, 0.0)
EXISTING_ROUTE_X_WORLD = 400.0
TILT_PER_ROW_WORLD = 0.2
TILT_PER_COLUMN_WORLD = 0.1
CURVED_POINTS_WORLD: tuple[tuple[float, float], ...] = (
    (1600.0, 0.0),
    (1300.0, 1000.0),
    (1750.0, 2200.0),
    (1600.0, 3200.0),
)
PROTECTED_POLYGON_WORLD: list[list[float]] = [
    [800.0, 1800.0],
    [1000.0, 1800.0],
    [1000.0, 2000.0],
    [800.0, 2000.0],
]
PLANNED_BASES_WORLD: tuple[tuple[float, float], tuple[float, float]] = (
    (400.0, 800.0),
    (400.0, 2400.0),
)
PLANNED_ROUTE_ROWS = range(5, 35)
PLANNED_ROUTE_COLUMN = 5
# A planned lane across the middle of the map, on the planner's coarse grid, that the north-south channel must cross.
CROSSING_ROUTE_COARSE_ROW = 40
CROSSING_ROUTE_COARSE_COLUMNS = range(20, 61)
# A small raised patch: an edit step to undo, so the plan stored after it describes terrain that is gone.
UNDONE_EDIT_ROWS = slice(140, 150)
UNDONE_EDIT_COLUMNS = slice(140, 150)
UNDONE_EDIT_RAISE_RAW = 200
INTERIOR_HEAD_WORLD: tuple[float, float] = (1600.0, 300.0)
SOURCE_CONTACT_TOLERANCE_WORLD = 1.0
OUTLINE_CONTROL_SIDE_CELLS = 40
OUTLINE_CONTROL_START_CELL = 10
OUTLINE_CONTROL_END_CELL = 30
OUTLINE_CONTROL_PERIMETER_CELLS = 80
# Rim noise keeps generated rims' longest straight reach at 550-710 world units whether the centreline is bent or
# ruler straight; a cut that follows the grid or a ruler line runs the whole canyon length.
MAX_STRAIGHT_RIM_WORLD = 800.0
MAX_STRAIGHT_RIM_SHARE_RATIO = 0.25
# the middle control points sit about 20 units off the line through the ends, so the drawn
# course runs ruler straight for most of a map side at an oblique heading.
COLLINEAR_POINTS_WORLD: tuple[tuple[float, float], ...] = (
    (700.0, 0.0),
    (1170.0, 1000.0),
    (1580.0, 2000.0),
    (2070.0, 3000.0),
    (2140.0, 3200.0),
)
# an earlier run straight run for two thirds of the course, then a broad bend out to the east edge: the drawn course still
# holds a straight reach the generator must meander, while the whole course clears the natural floors generate_canyon
# refuses under.
STRAIGHT_RUN_THEN_BEND_POINTS_WORLD: tuple[tuple[float, float], ...] = (
    *COLLINEAR_POINTS_WORLD[:3],
    (SIDE_WORLD, 2600.0),
)
# A straight incised band rotated to these headings must read the same rim straightness.
ROTATED_BAND_HEADINGS_DEGREES: tuple[float, ...] = (0.0, 23.6, 45.0)
ROTATED_BAND_SIDE_CELLS = 120
ROTATED_BAND_LENGTH_WORLD = 1600.0
ROTATED_BAND_HALF_WIDTH_WORLD = 100.0
ROTATED_BAND_TOLERANCE_WORLD: float = 2 * shaping.CELL
MIN_WALL_FLOOR_ROLE_CONTRAST_RATIO = 0.7
OUTLET_CONTROL_HALF_WIDTH_CELLS = 8
OUTLET_CONTROL_BROAD_HALF_WIDTH_CELLS = 16
OUTLET_CONTROL_BOX_DEPTH_CELLS = 6
RESERVATION_EDGE_ROW = 60
RESERVATION_EDGE_END_ROW = 95
RESERVATION_EDGE_COLUMN = 105
RELIEF_SIDE_VERTICES = 187
RELIEF_SEED = 10933
CHANNEL_SEED = 53379
RELIEF_RANGE_WORLD = 450.0
RELIEF_MIN_WORLD = -30.0
RELIEF_NOISE_SCALE_WORLD = 600.0
RELIEF_NOISE_AMPLITUDE_WORLD = 30.0
MASSIF_COUNT = 8
MASSIF_X_RANGE_WORLD = (900.0, 2700.0)
MASSIF_Y_RANGE_WORLD = (600.0, 3100.0)
MASSIF_HEIGHT_RANGE_WORLD = (230.0, 350.0)
MASSIF_RADIUS_RANGE_WORLD = (140.0, 250.0)
CHANNEL_MASSIF_WORLD: tuple[float, float] = (1850.0, 1800.0)
CHANNEL_MASSIF_HEIGHT_WORLD = 350.0
CHANNEL_MASSIF_RADIUS_WORLD = 250.0
HOLLOW_CENTRE_WORLD: tuple[float, float] = (1900.0, 2600.0)
HOLLOW_DEPTH_WORLD = 100.0
HOLLOW_RADIUS_WORLD = 180.0
GAUSSIAN_VARIANCE_FACTOR = 2
MIN_CLASS_DEPTH_RATIO = 0.65
# The relief's 450-unit rise is over the 1.3-depth cut ceiling, so the bed rides high upstream of the channel massif
# and its shallowest sections, under canyon_measurements.DEPTH_MIN_WORLD, are not measured.
MIN_RELIEF_SECTIONS = 15
FLOOR_GRID_ALLOWANCE_WORLD: float = 2 * shaping.CELL
FRACTIONAL_GRID_OFFSET_WORLD = 0.2
LOW_CORNER_DROP_WORLD = 80.0
REFERENCE_CLIFF_RISE_PER_CELL_WORLD = 40.0
REFERENCE_RAMP_WIDTH_CELLS = 40
REFERENCE_ROCK_NAMES: tuple[str, ...] = (
    "W_TatRock01.tga",
    "W_MoonRock02.tga",
    "NB_Geonosis_tower.tga",
)
DRAINAGE_TEST_GRADE_RATIO = 0.01
SMOOTH_RELIEF_CHANNEL_WORLD: tuple[tuple[float, float], ...] = (
    (1800.0, 0.0),
    (1700.0, 700.0),
    (1950.0, 1500.0),
    (1800.0, 2300.0),
    (1950.0, 3000.0),
    (1830.0, 3720.0),
)
ZIGZAG_RELIEF_CHANNEL_WORLD: tuple[tuple[float, float], ...] = (
    (1800.0, 60.0),
    (1630.0, 390.0),
    (1900.0, 720.0),
    (1750.0, 1050.0),
    (1990.0, 1370.0),
    (1790.0, 1710.0),
    (1980.0, 2040.0),
    (1780.0, 2360.0),
    (1980.0, 2670.0),
    (1770.0, 2990.0),
    (1980.0, 3320.0),
    (1830.0, 3720.0),
)
# generate_canyon refuses a course under the natural floors, and the relief channels above wiggle by a
# few percent of their chord. The tool tests swing them this far aside in one S over their length: a full sine period
# keeps their ends, and its zero at mid-course keeps them over the channel massif.
RELIEF_COURSE_SWING_WORLD = 500.0
RELIEF_COURSE_SWING_PERIODS = 1


def make_parent() -> np.ndarray:
    return np.full((SIDE_VERTICES, SIDE_VERTICES), PARENT_HEIGHT_WORLD)


def main_points() -> np.ndarray:
    return np.array(((CENTRE_WORLD, 0.0), (CENTRE_WORLD, SIDE_WORLD)))


def bent_main_points() -> np.ndarray:
    """main_points with a broad bend: generate_canyon refuses a course under the natural floors."""
    return np.array(
        (
            (CENTRE_WORLD, 0.0),
            (CENTRE_WORLD + SIDE_WORLD * TOOL_COURSE_BEND_SIDE_RATIO, CENTRE_WORLD),
            (CENTRE_WORLD, SIDE_WORLD),
        )
    )


def find_bent_course_x_world(y_world: float) -> float:
    """The x of bent_main_points' course at y_world; the course runs north to south, one x per y."""
    points_world: np.ndarray = bent_main_points()
    return float(np.interp(y_world, points_world[:, 1], points_world[:, 0]))


def swing_relief_channel(points_world: tuple[tuple[float, float], ...]) -> np.ndarray:
    """points_world with RELIEF_COURSE_SWING_WORLD of S-swing added across the north-south course."""
    swung_world: np.ndarray = np.array(points_world)
    along_ratio: np.ndarray = (swung_world[:, 1] - swung_world[0, 1]) / np.ptp(swung_world[:, 1])
    swung_world[:, 0] += RELIEF_COURSE_SWING_WORLD * np.sin(
        2 * np.pi * RELIEF_COURSE_SWING_PERIODS * along_ratio
    )
    return swung_world


def make_seeded_relief() -> np.ndarray:
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = (
        np.indices((RELIEF_SIDE_VERTICES, RELIEF_SIDE_VERTICES)) * shaping.CELL
    )
    rng: np.random.Generator = np.random.default_rng(RELIEF_SEED)
    relief_world: np.ndarray = RELIEF_NOISE_AMPLITUDE_WORLD * terrain_noise.value_noise(
        cols_world / RELIEF_NOISE_SCALE_WORLD,
        rows_world / RELIEF_NOISE_SCALE_WORLD,
        RELIEF_SEED,
    )
    centres_x_world: np.ndarray = rng.uniform(*MASSIF_X_RANGE_WORLD, MASSIF_COUNT)
    centres_y_world: np.ndarray = rng.uniform(*MASSIF_Y_RANGE_WORLD, MASSIF_COUNT)
    heights_world: np.ndarray = rng.uniform(*MASSIF_HEIGHT_RANGE_WORLD, MASSIF_COUNT)
    radii_world: np.ndarray = rng.uniform(*MASSIF_RADIUS_RANGE_WORLD, MASSIF_COUNT)
    features: list[tuple[float, float, float, float]] = list(
        zip(centres_x_world, centres_y_world, heights_world, radii_world)
    )
    features.extend(
        (
            (
                *CHANNEL_MASSIF_WORLD,
                CHANNEL_MASSIF_HEIGHT_WORLD,
                CHANNEL_MASSIF_RADIUS_WORLD,
            ),
            (*HOLLOW_CENTRE_WORLD, -HOLLOW_DEPTH_WORLD, HOLLOW_RADIUS_WORLD),
        )
    )
    for centre_x_world, centre_y_world, height_world, radius_world in features:
        squared_distance_world: np.ndarray = np.square(
            cols_world - centre_x_world
        ) + np.square(rows_world - centre_y_world)
        relief_world += height_world * np.exp(
            -squared_distance_world
            / (GAUSSIAN_VARIANCE_FACTOR * np.square(radius_world))
        )
    # The reference relief spans -28.6 to 423.1 world units; no shipped assets are needed here.
    return RELIEF_MIN_WORLD + RELIEF_RANGE_WORLD * (
        relief_world - np.min(relief_world)
    ) / np.ptp(relief_world)


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
@pytest.mark.parametrize(
    "points_world",
    (SMOOTH_RELIEF_CHANNEL_WORLD, ZIGZAG_RELIEF_CHANNEL_WORLD),
    ids=("smooth", "zigzag"),
)
def test_seeded_relief_is_incised_through_massifs_to_fractional_outlet(
    landform_class: str, points_world: tuple[tuple[float, float], ...]
) -> None:
    parent_world: np.ndarray = make_seeded_relief()
    parameters: canyon_generator.CanyonParameters = canyon_generator.CLASS_DEFAULTS[
        landform_class
    ]
    result: CanyonResult = canyon_generator.generate_canyon(
        parent_world,
        np.asarray(points_world),
        landform_class,
        CHANNEL_SEED,
        tributary_count=0,
    )
    reach: DrainageReach = result.reaches[0]
    actual_world: np.ndarray = (
        np.rint(result.heights_world / HEIGHT_SCALE_WORLD) * HEIGHT_SCALE_WORLD
    )
    bed_world: np.ndarray = sample_heights(actual_world, *reach.points_world.T)
    assert np.max(np.diff(bed_world)) <= OUTLET_TOLERANCE_WORLD
    assert bed_world[-1] < bed_world[0]
    np.testing.assert_array_equal(
        reach.points_world[[0, -1]], np.asarray(points_world)[[0, -1]]
    )
    if points_world == ZIGZAG_RELIEF_CHANNEL_WORLD:
        assert result.centreline_adjusted
    assert np.all(result.heights_world <= parent_world)
    assert np.ptp(parent_world) == pytest.approx(RELIEF_RANGE_WORLD)
    channel_parent_world: np.ndarray = sample_heights(
        parent_world, *reach.points_world.T
    )
    massif_index: int = int(np.argmax(channel_parent_world))
    assert (
        channel_parent_world[massif_index] - bed_world[massif_index]
        >= MIN_CLASS_DEPTH_RATIO * parameters.depth_world
    )
    sections: tuple[CanyonSection, ...] = canyon_measurements.measure_sections(
        actual_world, reach, parent_world
    )
    measured: ReachMeasurements = canyon_measurements.summarize_sections(sections)
    assert measured.section_count >= MIN_RELIEF_SECTIONS
    assert measured.has_width_variation and measured.has_depth_variation
    assert (
        measured.depth_world_p10_p50_p90[-1]
        >= MIN_CLASS_DEPTH_RATIO * parameters.depth_world
    )
    # A descending bed must cut deeper through a rising massif; bound that extra incision by the relief and class grade.
    maximum_grade_drop_world: float = (
        parameters.bed_grade_ratio
        * (1 + canyon_generator.GRADE_VARIATION_RATIO)
        * reach.along_world[-1]
    )
    maximum_depth_world: float = (
        parameters.depth_world + np.ptp(channel_parent_world) + maximum_grade_drop_world
    )
    assert measured.depth_world_p10_p50_p90[-1] <= maximum_depth_world
    minimum_width_world: float = parameters.floor_width_world * (
        1 - canyon_generator.WIDTH_VARIATION_RATIO
    )
    # The 10%-height floor includes the first stratum's toe/bench as well as the nominal bed.
    maximum_width_world: float = parameters.floor_width_world * (
        1 + canyon_generator.WIDTH_VARIATION_RATIO
    ) + canyon_generator.BANK_SIDE_COUNT * (
        parameters.bench_width_world
        + measured.depth_world_p10_p50_p90[-1]
        * canyon_measurements.FLOOR_HEIGHT_RATIO
        * parameters.soft_run_per_rise_ratio
    )
    assert (
        measured.floor_width_world_p10_p50_p90[0]
        >= minimum_width_world - FLOOR_GRID_ALLOWANCE_WORLD
    )
    assert (
        measured.floor_width_world_p10_p50_p90[-1]
        <= maximum_width_world + FLOOR_GRID_ALLOWANCE_WORLD
    )


@pytest.fixture(scope="module")
def generated_classes() -> dict[str, CanyonResult]:
    return {
        name: canyon_generator.generate_canyon(make_parent(), main_points(), name, SEED)
        for name in canyon_generator.CLASS_DEFAULTS
    }


def test_seed_is_deterministic_and_changes_geometry(
    generated_classes: dict[str, CanyonResult],
) -> None:
    first: CanyonResult = generated_classes["stepped_canyon"]
    repeated: CanyonResult = canyon_generator.generate_canyon(
        make_parent(), main_points(), "stepped_canyon", SEED
    )
    different: CanyonResult = canyon_generator.generate_canyon(
        make_parent(), main_points(), "stepped_canyon", OTHER_SEED
    )
    np.testing.assert_array_equal(first.heights_world, repeated.heights_world)
    np.testing.assert_array_equal(first.layer_indices, repeated.layer_indices)
    assert not np.array_equal(first.heights_world, different.heights_world)


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_actual_bed_descends_to_edge_and_tributaries_connect(
    generated_classes: dict[str, CanyonResult], landform_class: str
) -> None:
    result: CanyonResult = generated_classes[landform_class]
    for reach in result.reaches:
        sampled_world: np.ndarray = sample_heights(
            result.heights_world, reach.points_world[:, 0], reach.points_world[:, 1]
        )
        assert np.max(np.diff(sampled_world)) <= OUTLET_TOLERANCE_WORLD
        assert sampled_world[-1] < sampled_world[0]
    assert result.reaches[0].points_world[-1, 1] == SIDE_WORLD
    assert len(result.reaches) == canyon_generator.TRIBUTARY_COUNT + 1
    assert all(
        canyon_measurements.measure_tributary_connectivity(result, result.heights_world)
    )
    for tributary in result.reaches[1:]:
        assert tributary.junction_index is not None
        assert tributary.parent_index is not None
        np.testing.assert_array_equal(
            tributary.points_world[-1],
            result.reaches[tributary.parent_index].points_world[
                tributary.junction_index
            ],
        )


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_width_and_depth_vary_on_actual_sections(
    generated_classes: dict[str, CanyonResult], landform_class: str
) -> None:
    result: CanyonResult = generated_classes[landform_class]
    sections: tuple[CanyonSection, ...] = canyon_measurements.measure_sections(
        result.heights_world, result.reaches[0]
    )
    measured: ReachMeasurements = canyon_measurements.summarize_sections(sections)
    assert measured.has_width_variation
    assert measured.has_depth_variation
    assert measured.bank_asymmetry_ratio_p10_p50_p90[1] > 0


def test_terraces_share_stratigraphic_elevations(
    generated_classes: dict[str, CanyonResult],
) -> None:
    result: CanyonResult = generated_classes["stepped_canyon"]
    persistence: tuple[float, ...] = canyon_measurements.measure_bench_persistence(
        result, result.heights_world
    )
    persistent_layers: list[int] = [
        index
        for index, ratio in enumerate(persistence)
        if ratio >= MIN_BENCH_PERSISTENCE_RATIO
    ]
    assert len(persistent_layers) >= MIN_PERSISTENT_BENCH_COUNT
    assert all(result.layers[index].is_hard for index in persistent_layers)


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_tributaries_curve_taper_and_branch_on_the_grid(
    generated_classes: dict[str, CanyonResult], landform_class: str
) -> None:
    result: CanyonResult = generated_classes[landform_class]
    measured: tuple[canyon_measurements.TributaryMeasurements, ...] = (
        canyon_measurements.measure_tributary_shapes(result, result.heights_world)
    )
    assert all(
        item.sinuosity_ratio > MIN_TRIBUTARY_SINUOSITY_RATIO for item in measured
    )
    primary_tapers: list[float] = [
        item.head_to_mouth_width_ratio
        for item in measured
        if item.parent_index == 0 and item.head_to_mouth_width_ratio is not None
    ]
    # A thin tributary's head and mouth can both read the narrowest floor the grid measures (80 units), a tie.
    assert all(ratio <= 1 for ratio in primary_tapers)
    assert any(ratio < 1 for ratio in primary_tapers)
    assert any(item.parent_index > 0 for item in measured)
    for index, reach in enumerate(result.reaches[1:], start=1):
        assert reach.parent_index is not None and reach.parent_index < index
        assert reach.width_world[0] < reach.width_world[-1]


def test_bench_width_check_distinguishes_continuous_shelves_from_pinched_shelves(
    generated_classes: dict[str, CanyonResult],
) -> None:
    result: CanyonResult = generated_classes["stepped_canyon"]
    bench_world: float = next(
        layer.upper_world
        for layer in result.layers
        if layer.is_hard and 0 < layer.upper_world < PARENT_HEIGHT_WORLD
    )
    columns_world: np.ndarray = np.indices(result.heights_world.shape)[1] * shaping.CELL
    distance_world: np.ndarray = np.abs(columns_world - CENTRE_WORLD)
    uniform_world: np.ndarray = np.where(
        distance_world < TEST_BENCH_INNER_WORLD,
        bench_world - TEST_BENCH_INNER_WORLD,
        np.where(
            distance_world < TEST_BENCH_OUTER_WORLD, bench_world, PARENT_HEIGHT_WORLD
        ),
    )
    # The generated course meanders (MAX_CANYON_STRAIGHT_REACH_WORLD), so the control shelf is read along the
    # straight drawn line it was built around.
    drawn_along_world: np.ndarray = np.linspace(
        0.0, SIDE_WORLD, len(result.reaches[0].along_world)
    )
    drawn_reach: DrainageReach = replace(
        result.reaches[0],
        points_world=np.column_stack(
            (np.full_like(drawn_along_world, CENTRE_WORLD), drawn_along_world)
        ),
        along_world=drawn_along_world,
    )
    control: CanyonResult = replace(
        result, heights_world=uniform_world, reaches=(drawn_reach,)
    )
    uniform_variation: tuple[float, ...] = (
        canyon_measurements.measure_bench_width_variation(control, uniform_world)
    )
    assert uniform_variation
    np.testing.assert_allclose(uniform_variation, 0)
    varied: tuple[float, ...] = canyon_measurements.measure_bench_width_variation(
        result, result.heights_world
    )
    assert varied and max(varied) > MIN_BENCH_WIDTH_VARIATION_RATIO


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_reach_width_ratio_reports_measured_narrows_and_amphitheatres(
    generated_classes: dict[str, CanyonResult], landform_class: str
) -> None:
    result: CanyonResult = generated_classes[landform_class]
    sections: tuple[CanyonSection, ...] = canyon_measurements.measure_sections(
        result.heights_world, result.reaches[0], result.parent_world
    )
    measured: ReachMeasurements = canyon_measurements.summarize_sections(sections)
    assert measured.rim_width_variation_ratio > MIN_REACH_WIDTH_RATIO
    uniform: tuple[CanyonSection, ...] = tuple(
        replace(section, rim_width_world=TEST_BENCH_OUTER_WORLD) for section in sections
    )
    assert (
        canyon_measurements.summarize_sections(uniform).rim_width_variation_ratio == 1
    )
    assert canyon_measurements.summarize_sections(()).rim_width_variation_ratio == 0


def test_rim_paint_check_measures_actual_coverage_and_excludes_holds() -> None:
    changed: np.ndarray = np.zeros(
        (RIM_TEST_SIDE_CELLS, RIM_TEST_SIDE_CELLS), dtype=bool
    )
    changed[:, : RIM_TEST_CUT_COLUMN + 1] = True
    before: np.ndarray = np.zeros(changed.shape, dtype=np.uint8)
    after: np.ndarray = before.copy()
    after[:, RIM_TEST_NEAR_COLUMNS] = ROCK_SLOT
    after[RIM_TEST_MIDDLE_ROWS, RIM_TEST_MIDDLE_COLUMNS] = ROCK_SLOT
    held: np.ndarray = np.zeros_like(changed)
    assert (
        canyon_measurements.measure_rim_paint_coverage(changed, before, after, held)
        == RIM_TEST_COVERAGE
    )
    held[:, RIM_TEST_NEAR_COLUMNS] = True
    assert (
        canyon_measurements.measure_rim_paint_coverage(changed, before, after, held)[0]
        is None
    )
    assert canyon_measurements.measure_rim_paint_coverage(
        changed, before, before, np.zeros_like(held)
    ) == (0, 0, 0)


def test_tool_rim_paint_fades_and_is_seed_deterministic(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    arguments: dict[str, object] = {
        "landform_class": "stepped_canyon",
        "points": bent_main_points().tolist(),
        "seed": SEED,
    }
    outcome: dict[str, object] = run_tool(context, "generate_canyon", arguments).data
    coverage: tuple[float, ...] = outcome["rim_paint_coverage_ratio"]
    assert 1 > coverage[0] > coverage[1] > coverage[-1] > 0
    painted: np.ndarray = context.document.layers.copy()
    assert context.document.undo()
    run_tool(context, "generate_canyon", arguments)
    np.testing.assert_array_equal(context.document.layers, painted)


def test_reserved_cells_are_exact_and_main_channel_conflicts_are_refused() -> None:
    parent_world: np.ndarray = make_parent()
    held: np.ndarray = np.zeros(parent_world.shape, dtype=bool)
    held[RESERVATION_SLICE, RESERVATION_COLUMNS] = True
    result: CanyonResult = canyon_generator.generate_canyon(
        parent_world, main_points(), "stepped_canyon", SEED, reserved=held
    )
    np.testing.assert_array_equal(result.heights_world[held], parent_world[held])
    assert not result.changed[held].any()
    held[:, round(CENTRE_WORLD / shaping.CELL)] = True
    with pytest.raises(ValueError, match="intersects held ground"):
        canyon_generator.generate_canyon(
            parent_world, main_points(), "stepped_canyon", SEED, reserved=held
        )


def test_crossings_are_measured_local_narrows(
    generated_classes: dict[str, CanyonResult],
) -> None:
    result: CanyonResult = generated_classes["narrow_bedrock_gorge"]
    sections: tuple[CanyonSection, ...] = canyon_measurements.measure_sections(
        result.heights_world, result.reaches[0]
    )
    candidates: list[CrossingSuggestion | None] = [
        canyon_measurements._measure_crossing(section, result.heights_world)
        for section in sections
    ]
    suggestions: tuple[CrossingSuggestion, ...] = canyon_measurements.suggest_crossings(
        result.heights_world, result.reaches[0]
    )
    assert suggestions
    for suggestion in suggestions:
        index: int = next(
            index
            for index, section in enumerate(sections)
            if section.along_world == suggestion.along_world
        )
        neighbours: list[CrossingSuggestion] = [
            item
            for item in candidates[
                index - canyon_measurements.MIN_NARROW_NEIGHBOURS : index
                + canyon_measurements.MIN_NARROW_NEIGHBOURS
                + 1
            ]
            if item is not None
        ]
        assert suggestion.width_at_deck_world <= min(
            item.width_at_deck_world for item in neighbours
        )
        assert (
            suggestion.approach_grade_degrees
            <= canyon_measurements.MAX_APPROACH_GRADE_DEGREES
        )
        assert suggestion.width_at_deck_world == pytest.approx(
            np.linalg.norm(np.subtract(suggestion.end, suggestion.start))
        )


def measure_slot_crossing(
    rise_ratio: float, parent_known: bool
) -> CrossingSuggestion | None:
    side_world: float = (SLOPED_PARENT_SIDE_VERTICES - 1) * shaping.CELL
    centre_world: float = side_world * canyon_generator.HALF_RATIO
    columns_world: np.ndarray = np.arange(SLOPED_PARENT_SIDE_VERTICES) * shaping.CELL
    parent_row_world: np.ndarray = SLOPED_PARENT_CENTRE_HEIGHT_WORLD + rise_ratio * (
        columns_world - centre_world
    )
    parent_world: np.ndarray = np.tile(
        parent_row_world, (SLOPED_PARENT_SIDE_VERTICES, 1)
    )
    in_slot: np.ndarray = (
        np.abs(columns_world - centre_world) < SLOPED_PARENT_SLOT_HALF_WIDTH_WORLD
    )
    heights_world: np.ndarray = parent_world.copy()
    heights_world[:, in_slot] = 0.0
    along_world: np.ndarray = columns_world.copy()
    reach: DrainageReach = DrainageReach(
        np.column_stack((np.full_like(along_world, centre_world), along_world)),
        along_world,
        np.zeros_like(along_world),
        np.full_like(along_world, 2 * SLOPED_PARENT_SLOT_HALF_WIDTH_WORLD),
        None,
        None,
    )
    return canyon_measurements.measure_crossing_at(
        heights_world, reach, centre_world, parent_world if parent_known else None
    )


def test_crossing_banks_meet_the_parent_on_their_own_side() -> None:
    slot_width_world: float = 2 * SLOPED_PARENT_SLOT_HALF_WIDTH_WORLD
    sloped: CrossingSuggestion | None = measure_slot_crossing(
        SLOPED_PARENT_RISE_RATIO, parent_known=True
    )
    assert sloped is not None
    assert sloped.width_at_deck_world == pytest.approx(slot_width_world)
    low_bank_world: float = SLOPED_PARENT_CENTRE_HEIGHT_WORLD - (
        SLOPED_PARENT_RISE_RATIO * SLOPED_PARENT_SLOT_HALF_WIDTH_WORLD
    )
    assert min(sloped.bank_heights_world) == pytest.approx(low_bank_world)
    # Over a level parent the per-side rule reads the same banks as the centre-line level.
    level_with_parent: CrossingSuggestion | None = measure_slot_crossing(
        0.0, parent_known=True
    )
    level_alone: CrossingSuggestion | None = measure_slot_crossing(
        0.0, parent_known=False
    )
    assert level_with_parent == level_alone
    assert level_alone is not None
    assert level_alone.width_at_deck_world == pytest.approx(slot_width_world)


def test_generator_never_fills_a_ford_and_deposits_only_below_parent(
    generated_classes: dict[str, CanyonResult],
) -> None:
    for result in generated_classes.values():
        assert np.all(result.heights_world <= make_parent())
        assert result.talus.any()
        assert result.fans.any()
        main: DrainageReach = result.reaches[0]
        bed_world: np.ndarray = sample_heights(
            result.heights_world, main.points_world[:, 0], main.points_world[:, 1]
        )
        assert np.all(
            PARENT_HEIGHT_WORLD - bed_world > canyon_measurements.DEPTH_MIN_WORLD
        )


def make_context(
    tmp_path: Path, parent_world: np.ndarray | None = None
) -> AgentContext:
    names: list[str] = [
        "W_Sand00.tga",
        "W_TatRock01.tga",
        "W_TatRock02.tga",
        "W_Gravel00.tga",
    ]
    names.extend([""] * (SLOT_COUNT - len(names)))
    if parent_world is None:
        parent_world = make_parent()
    document: MapDocument = make_editable_map(
        tmp_path,
        np.rint(parent_world / HEIGHT_SCALE_WORLD).astype(np.int16),
        names=names,
    )
    return AgentContext(document, None, retype_provider(document))


def test_tool_reports_grid_fairing_on_seeded_relief(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path, make_seeded_relief())
    points_world: np.ndarray = swing_relief_channel(ZIGZAG_RELIEF_CHANNEL_WORLD)
    outcome: dict[str, object] = run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "stepped_canyon",
            "points": points_world.tolist(),
            "seed": CHANNEL_SEED,
            "tributary_count": 0,
        },
    ).data
    assert outcome["centreline_adjusted"] is True
    assert any("smoothed or simplified" in warning for warning in outcome["warnings"])
    reach: DrainageReach = tools_canyon.read_canyon_reach(
        context.document, context.document.sidecar.paths[-1]
    )
    assert np.max(np.diff(reach.bed_world)) <= OUTLET_TOLERANCE_WORLD
    np.testing.assert_array_equal(reach.points_world[-1], points_world[-1])


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_seeded_relief_tributaries_descend_without_bilinear_dams(
    landform_class: str,
) -> None:
    result: CanyonResult = canyon_generator.generate_canyon(
        make_seeded_relief(),
        np.asarray(ZIGZAG_RELIEF_CHANNEL_WORLD),
        landform_class,
        CHANNEL_SEED,
    )
    # A tributary whose head lies below the main bed, held up above the channel massif, is left out.
    assert len(result.reaches) > 1
    for reach in result.reaches:
        bed_world: np.ndarray = sample_heights(
            result.heights_world, *reach.points_world.T
        )
        assert np.max(np.diff(bed_world)) <= OUTLET_TOLERANCE_WORLD
    assert all(
        canyon_measurements.measure_tributary_connectivity(result, result.heights_world)
    )


def test_section_depth_uses_local_parent_beneath_a_massif() -> None:
    parent_world: np.ndarray = make_seeded_relief()
    result: CanyonResult = canyon_generator.generate_canyon(
        parent_world,
        np.asarray(SMOOTH_RELIEF_CHANNEL_WORLD),
        "stepped_canyon",
        CHANNEL_SEED,
        tributary_count=0,
    )
    sections: tuple[CanyonSection, ...] = canyon_measurements.measure_sections(
        result.heights_world, result.reaches[0], parent_world
    )
    for section in sections:
        middle: int = len(section.height_world) // canyon_measurements.MIDPOINT_DIVISOR
        bed_world: float = float(np.min(section.height_world[middle - 1 : middle + 2]))
        local_parent_world: float = float(
            sample_heights(parent_world, *section.centre_world)
        )
        assert section.depth_world == pytest.approx(local_parent_world - bed_world)


def test_low_corner_does_not_require_asymptotic_drainage_repairs() -> None:
    rows: np.ndarray = np.indices(make_parent().shape)[0]
    surface_world: np.ndarray = (
        make_parent() - rows * shaping.CELL * DRAINAGE_TEST_GRADE_RATIO
    )
    points_world: np.ndarray = main_points() + (FRACTIONAL_GRID_OFFSET_WORLD, 0)
    curve_world: np.ndarray
    along_world: np.ndarray
    curve_world, along_world = canyon_generator._sample_curve(points_world)
    reach: DrainageReach = DrainageReach(
        curve_world,
        along_world,
        sample_heights(surface_world, *curve_world.T),
        np.full(
            len(curve_world),
            canyon_generator.CLASS_DEFAULTS["stepped_canyon"].floor_width_world,
        ),
        None,
        None,
    )
    middle: int = SIDE_VERTICES // canyon_measurements.MIDPOINT_DIVISOR
    # A corner with only 1% interpolation weight defeats a fixed number of average-based repairs.
    surface_world[middle, middle + 1] -= LOW_CORNER_DROP_WORLD
    drained_world: np.ndarray
    _reaches: tuple[DrainageReach, ...]
    drained_world, _reaches = canyon_generator._incise_connected_beds(
        surface_world, (reach,)
    )
    bed_world: np.ndarray = sample_heights(drained_world, *curve_world.T)
    assert np.max(np.diff(bed_world)) <= OUTLET_TOLERANCE_WORLD
    assert np.all(drained_world <= surface_world)


def test_tool_paint_passability_crossings_and_undo(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    document: MapDocument = context.document
    document.passability[0, 0] = AUTHORED_CODE
    before_heights: np.ndarray = document.heights.copy()
    before_layers: np.ndarray = document.layers.copy()
    before_codes: np.ndarray = document.passability.copy()
    outcome: dict[str, object] = run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "stepped_canyon",
            "points": bent_main_points().tolist(),
            "seed": SEED,
        },
    ).data
    walls: np.ndarray = (
        slope_rule.slope_plane(document.heights) >= MIN_WALL_SLOPE_DEGREES
    )
    assert int(walls.sum()) >= MIN_WALL_VERTEX_COUNT
    assert np.all(document.passability[walls] == slope_rule.STEEP)
    assert document.passability[0, 0] == AUTHORED_CODE
    assert set(np.unique(document.layers)) == {
        SAND_SLOT,
        ROCK_SLOT,
        SECOND_ROCK_SLOT,
        GRAVEL_SLOT,
    }
    assert outcome["suggested_crossings"]
    assert outcome["ford_fill_vertices"] == 0
    assert all(outcome["tributaries_connected"])
    assert tools_canyon.read_canyon_records(document)
    assert tools_canyon.read_canyon_valley_skeleton(document).any()
    sites: list[river_crossings.CrossingSite] = river_crossings.propose_crossing_sites(
        document, np.ones(document.heights.shape, dtype=bool), 1, FORD_WIDTH_WORLD, None
    )
    assert sites and sites[0].canyon_site is not None
    after_heights: np.ndarray = document.heights.copy()
    with pytest.raises(AgentToolError, match="Ford would fill"):
        run_tool(
            context,
            "carve_path",
            {
                "recipe": "Ford",
                "points": [[0, CENTRE_WORLD], [SIDE_WORLD, CENTRE_WORLD]],
                "width": FORD_WIDTH_WORLD,
                "texture_slot": SAND_SLOT,
            },
        )
    np.testing.assert_array_equal(document.heights, after_heights)
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before_heights)
    np.testing.assert_array_equal(document.layers, before_layers)
    np.testing.assert_array_equal(document.passability, before_codes)
    assert not tools_canyon.read_canyon_records(document)
    assert document.redo()
    np.testing.assert_array_equal(document.heights, after_heights)


def test_stored_route_and_protect_region_hold_every_plane(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    document: MapDocument = context.document
    route: paths.StoredPath = paths.StoredPath(
        "Path 1",
        ((EXISTING_ROUTE_X_WORLD, 0.0), (EXISTING_ROUTE_X_WORLD, SIDE_WORLD)),
        paths.PRESETS["Road"],
    )
    document.set_sidecar(
        replace(document.sidecar, paths=(route,)), label="Existing route"
    )
    run_tool(
        context, "protect_region", {"polygon": PROTECTED_POLYGON_WORLD, "on": True}
    )
    held: np.ndarray = tools_canyon.build_canyon_holds(context)
    before_heights: np.ndarray = document.heights.copy()
    before_codes: np.ndarray = document.passability.copy()
    before_layers: np.ndarray = document.layers.copy()
    run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "stepped_canyon",
            "points": bent_main_points().tolist(),
            "seed": SEED,
        },
    )
    np.testing.assert_array_equal(document.heights[held], before_heights[held])
    np.testing.assert_array_equal(document.layers[held], before_layers[held])
    np.testing.assert_array_equal(document.passability[held], before_codes[held])


def test_tilted_parent_and_bent_channel_keep_connected_descent() -> None:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    tilt_world: np.ndarray = rows * TILT_PER_ROW_WORLD + cols * TILT_PER_COLUMN_WORLD
    parent_world: np.ndarray = make_parent() + tilt_world
    result: CanyonResult = canyon_generator.generate_canyon(
        parent_world, np.asarray(CURVED_POINTS_WORLD), "stepped_canyon", OTHER_SEED
    )
    np.testing.assert_allclose(
        result.tilt_world, tilt_world, atol=OUTLET_TOLERANCE_WORLD
    )
    for reach in result.reaches:
        sampled_world: np.ndarray = sample_heights(
            result.heights_world, reach.points_world[:, 0], reach.points_world[:, 1]
        )
        assert np.max(np.diff(sampled_world)) <= OUTLET_TOLERANCE_WORLD


def test_planned_roads_and_base_pockets_are_reserved(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(
        PLANNED_BASES_WORLD, (), 1, 0, SEED
    )
    cells: tuple[tuple[int, int], ...] = tuple(
        (row, PLANNED_ROUTE_COLUMN) for row in PLANNED_ROUTE_ROWS
    )
    route: layout_planner.Route = layout_planner.Route(
        "lane", cells, PLANNED_BASES_WORLD, SIDE_WORLD, "base"
    )
    checks: layout_planner.LayoutChecks = layout_planner.LayoutChecks(
        True, (), True, True, True, 0.0, 0.0, True
    )
    plan: layout_planner.LayoutPlan = layout_planner.LayoutPlan(
        (route,), (), (), (), (), checks, 1
    )
    tools_layout.store_plan(context.document, request, plan)
    held: np.ndarray = tools_canyon.build_canyon_holds(context)
    web: np.ndarray = tools_layout.rasterize_planned_web(plan, request, held.shape)
    assert np.all(held[web])
    for base_world in PLANNED_BASES_WORLD:
        row: int = round(base_world[1] / shaping.CELL)
        col: int = round(
            (base_world[0] + tools_canyon.BASE_HOLD_RADIUS_WORLD) / shaping.CELL
        )
        assert held[row, col]
    before_heights: np.ndarray = context.document.heights.copy()
    run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "stepped_canyon",
            "points": bent_main_points().tolist(),
            "seed": SEED,
        },
    )
    np.testing.assert_array_equal(context.document.heights[held], before_heights[held])


def test_internal_outlet_is_refused() -> None:
    with pytest.raises(ValueError, match="outlet at a map edge"):
        canyon_generator.generate_canyon(
            make_parent(),
            np.array(((CENTRE_WORLD, 0), (CENTRE_WORLD, CENTRE_WORLD))),
            "stepped_canyon",
            SEED,
        )


def test_interior_source_meets_parent_surface() -> None:
    points_world: np.ndarray = np.array(
        (INTERIOR_HEAD_WORLD, (CENTRE_WORLD, SIDE_WORLD))
    )
    result: CanyonResult = canyon_generator.generate_canyon(
        make_parent(), points_world, "stepped_canyon", SEED
    )
    head_world: float = float(
        sample_heights(result.heights_world, *INTERIOR_HEAD_WORLD)
    )
    assert head_world == pytest.approx(
        PARENT_HEIGHT_WORLD, abs=SOURCE_CONTACT_TOLERANCE_WORLD
    )
    reach: DrainageReach = result.reaches[0]
    sampled_world: np.ndarray = sample_heights(
        result.heights_world, reach.points_world[:, 0], reach.points_world[:, 1]
    )
    assert np.max(np.diff(sampled_world)) <= OUTLET_TOLERANCE_WORLD


def test_rim_outline_detects_rectangles_and_ignores_map_frame() -> None:
    incised: np.ndarray = np.zeros(
        (OUTLINE_CONTROL_SIDE_CELLS, OUTLINE_CONTROL_SIDE_CELLS), dtype=bool
    )
    incised[
        OUTLINE_CONTROL_START_CELL:OUTLINE_CONTROL_END_CELL,
        OUTLINE_CONTROL_START_CELL:OUTLINE_CONTROL_END_CELL,
    ] = True
    measured: canyon_measurements.RimOutlineMeasurements = (
        canyon_measurements.measure_rim_outline(incised)
    )
    side_world: float = (
        OUTLINE_CONTROL_END_CELL - OUTLINE_CONTROL_START_CELL
    ) * shaping.CELL
    assert measured.longest_straight_rim_world == pytest.approx(
        side_world, abs=shaping.CELL
    )
    assert measured.straight_length_share_ratio == pytest.approx(
        1, abs=shaping.CELL / side_world
    )
    assert measured.rim_length_world == pytest.approx(
        OUTLINE_CONTROL_PERIMETER_CELLS * shaping.CELL
    )
    assert (
        canyon_measurements.measure_rim_outline(np.ones_like(incised)).rim_length_world
        == 0
    )
    assert (
        canyon_measurements.measure_rim_outline(
            np.zeros_like(incised)
        ).straight_length_share_ratio
        == 0
    )


def make_rotated_band(heading_degrees: float) -> np.ndarray:
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = (
        np.indices((ROTATED_BAND_SIDE_CELLS, ROTATED_BAND_SIDE_CELLS)) * shaping.CELL
    )
    centre_world: float = (
        (ROTATED_BAND_SIDE_CELLS - 1) * shaping.CELL * canyon_generator.HALF_RATIO
    )
    heading_radians: float = float(np.radians(heading_degrees))
    along_world: np.ndarray = (cols_world - centre_world) * np.cos(
        heading_radians
    ) + (rows_world - centre_world) * np.sin(heading_radians)
    across_world: np.ndarray = (rows_world - centre_world) * np.cos(
        heading_radians
    ) - (cols_world - centre_world) * np.sin(heading_radians)
    is_within_length: np.ndarray = (
        np.abs(along_world) <= ROTATED_BAND_LENGTH_WORLD * canyon_generator.HALF_RATIO
    )
    return is_within_length & (np.abs(across_world) <= ROTATED_BAND_HALF_WIDTH_WORLD)


def test_rim_straightness_is_the_same_at_any_heading() -> None:
    heading_degrees: float
    for heading_degrees in ROTATED_BAND_HEADINGS_DEGREES:
        measured: canyon_measurements.RimOutlineMeasurements = (
            canyon_measurements.measure_rim_outline(make_rotated_band(heading_degrees))
        )
        assert measured.longest_straight_rim_world == pytest.approx(
            ROTATED_BAND_LENGTH_WORLD, abs=ROTATED_BAND_TOLERANCE_WORLD
        ), heading_degrees


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_generated_rims_have_no_long_straight_cuts(
    generated_classes: dict[str, CanyonResult],
    landform_class: str,
) -> None:
    result: CanyonResult = generated_classes[landform_class]
    measured: canyon_measurements.RimOutlineMeasurements = (
        canyon_measurements.measure_rim_outline(
            result.parent_world - result.heights_world
            > canyon_measurements.RIM_OUTLINE_INCISE_WORLD
        )
    )
    assert measured.longest_straight_rim_world <= MAX_STRAIGHT_RIM_WORLD
    assert measured.straight_length_share_ratio < MAX_STRAIGHT_RIM_SHARE_RATIO


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_bent_banks_do_not_follow_nearest_segment_bisectors(
    landform_class: str,
) -> None:
    result: CanyonResult = canyon_generator.generate_canyon(
        make_seeded_relief(),
        np.asarray(ZIGZAG_RELIEF_CHANNEL_WORLD),
        landform_class,
        CHANNEL_SEED,
    )
    measured: canyon_measurements.RimOutlineMeasurements = (
        canyon_measurements.measure_rim_outline(
            result.parent_world - result.heights_world
            > canyon_measurements.RIM_OUTLINE_INCISE_WORLD
        )
    )
    assert measured.longest_straight_rim_world <= MAX_STRAIGHT_RIM_WORLD
    assert measured.straight_length_share_ratio < MAX_STRAIGHT_RIM_SHARE_RATIO


def test_outlet_measurements_detect_box_and_blocked_floor(
    generated_classes: dict[str, CanyonResult],
) -> None:
    result: CanyonResult = generated_classes["stepped_canyon"]
    surface_world: np.ndarray = make_parent()
    centre_cell: int = SIDE_VERTICES // canyon_generator.MIDPOINT_DIVISOR
    surface_world[
        :,
        centre_cell - OUTLET_CONTROL_HALF_WIDTH_CELLS : centre_cell
        + OUTLET_CONTROL_HALF_WIDTH_CELLS,
    ] = result.reaches[0].bed_world[-1]
    slot: canyon_measurements.OutletMeasurements = (
        canyon_measurements.measure_outlet_shape(result, surface_world)
    )
    assert slot.maximum_width_step_cells == 0
    assert slot.has_box_notch
    surface_world[
        -OUTLET_CONTROL_BOX_DEPTH_CELLS:,
        centre_cell - OUTLET_CONTROL_BROAD_HALF_WIDTH_CELLS : centre_cell
        + OUTLET_CONTROL_BROAD_HALF_WIDTH_CELLS,
    ] = result.reaches[0].bed_world[-1]
    box: canyon_measurements.OutletMeasurements = (
        canyon_measurements.measure_outlet_shape(result, surface_world)
    )
    assert box.maximum_width_step_cells == canyon_generator.BANK_SIDE_COUNT * (
        OUTLET_CONTROL_BROAD_HALF_WIDTH_CELLS - OUTLET_CONTROL_HALF_WIDTH_CELLS
    )
    assert box.longest_straight_bank_run_cells >= OUTLET_CONTROL_BOX_DEPTH_CELLS
    assert box.floor_continuity_ratio == 1
    assert box.has_box_notch
    surface_world[-1] = PARENT_HEIGHT_WORLD
    assert (
        canyon_measurements.measure_outlet_shape(
            result, surface_world
        ).floor_continuity_ratio
        == 0
    )


@pytest.mark.parametrize(
    "rotation",
    range(canyon_generator.COORDINATE_DIMENSIONS * canyon_generator.BANK_SIDE_COUNT),
)
def test_diagonal_outlets_continue_through_every_map_edge(rotation: int) -> None:
    points_world: np.ndarray = np.array(
        ((CENTRE_WORLD, 0), (CENTRE_WORLD - TEST_BENCH_INNER_WORLD, SIDE_WORLD))
    )
    for _ in range(rotation):
        points_world = np.column_stack(
            (SIDE_WORLD - points_world[:, 1], points_world[:, 0])
        )
    result: CanyonResult = canyon_generator.generate_canyon(
        make_parent(), points_world, "stepped_canyon", SEED, tributary_count=0
    )
    measured: canyon_measurements.OutletMeasurements = (
        canyon_measurements.measure_outlet_shape(result, result.heights_world)
    )
    assert measured.floor_continuity_ratio == 1
    assert not measured.has_box_notch
    # The inlet can appear at the foreground map edge in the review camera too.
    inlet: CanyonResult = replace(
        result,
        reaches=(
            replace(
                result.reaches[0],
                points_world=result.reaches[0].points_world[::-1],
                bed_world=result.reaches[0].bed_world[::-1],
            ),
        ),
    )
    inlet_shape: canyon_measurements.OutletMeasurements = (
        canyon_measurements.measure_outlet_shape(inlet, inlet.heights_world)
    )
    assert inlet_shape.floor_continuity_ratio == 1
    assert not inlet_shape.has_box_notch


def test_reservation_edge_has_level_contact_and_irregular_spur() -> None:
    held: np.ndarray = np.zeros_like(make_parent(), dtype=bool)
    held[RESERVATION_EDGE_ROW:RESERVATION_EDGE_END_ROW, RESERVATION_EDGE_COLUMN:] = True
    parent_world: np.ndarray = make_parent()
    result: CanyonResult = canyon_generator.generate_canyon(
        parent_world, main_points(), "stepped_canyon", SEED, reserved=held
    )
    np.testing.assert_array_equal(result.heights_world[held], parent_world[held])
    np.testing.assert_array_equal(
        result.heights_world[
            RESERVATION_EDGE_ROW:RESERVATION_EDGE_END_ROW, RESERVATION_EDGE_COLUMN - 1
        ],
        PARENT_HEIGHT_WORLD,
    )
    assert result.changed[:, :RESERVATION_EDGE_COLUMN].any()


def test_paint_separates_risers_from_floor_and_keeps_held_cells(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    document: MapDocument = context.document
    result: CanyonResult = canyon_generator.generate_canyon(
        make_parent(), main_points(), "stepped_canyon", SEED
    )
    document.apply_shape(
        slice(0, document.height),
        slice(0, document.width),
        np.rint(result.heights_world / document.height_scale).astype(
            document.heights.dtype
        ),
        label="Canyon test",
    )
    palette: tools_canyon.CanyonPalette = tools_canyon.choose_canyon_palette(document)
    held: np.ndarray = np.zeros_like(result.changed)
    held[RESERVATION_SLICE, RESERVATION_COLUMNS] = True
    before_slots: np.ndarray = document.layers.copy()
    tools_canyon._paint_canyon(document, result, palette, held, SEED)
    contrast: canyon_measurements.PaintContrastMeasurements = (
        canyon_measurements.measure_paint_contrast(
            result, result.heights_world, document.layers, palette.rock_slots, held
        )
    )
    assert contrast.wall_minus_floor_rock_share_ratio is not None
    assert (
        contrast.wall_minus_floor_rock_share_ratio > MIN_WALL_FLOOR_ROLE_CONTRAST_RATIO
    )
    np.testing.assert_array_equal(document.layers[held], before_slots[held])


@pytest.mark.parametrize("rock_name", REFERENCE_ROCK_NAMES)
def test_palette_uses_reference_cliff_role_over_common_ground(
    tmp_path: Path, rock_name: str
) -> None:
    context: AgentContext = make_context(tmp_path)
    document: MapDocument = context.document
    document.layer_names = tuple(
        rock_name if slot == ROCK_SLOT else name
        for slot, name in enumerate(document.layer_names)
    )
    document.layers[:] = SECOND_ROCK_SLOT
    reference_folder: Path = tmp_path / "reference"
    reference_folder.mkdir()
    columns: np.ndarray = np.indices(make_parent().shape)[1]
    parent_world: np.ndarray = (
        np.minimum(columns, REFERENCE_RAMP_WIDTH_CELLS)
        * REFERENCE_CLIFF_RISE_PER_CELL_WORLD
    )
    # Keep the reference's steep ramp inside signed TED height storage.
    parent_world -= float(parent_world.max()) * canyon_generator.HALF_RATIO
    reference_document: MapDocument = make_context(
        reference_folder, parent_world
    ).document
    reference_document.layer_names = document.layer_names
    slopes_degrees: np.ndarray = slope_rule.slope_plane(reference_document.heights)
    reference_document.layers[:] = SAND_SLOT
    reference_document.layers[
        slopes_degrees >= tools_canyon.PAINT_CLIFF_MIN_SLOPE_DEGREES
    ] = ROCK_SLOT
    palette: tools_canyon.CanyonPalette = tools_canyon.choose_canyon_palette(
        document, reference_document
    )
    assert palette.rock_slots == (ROCK_SLOT,)
    measured: tuple[canyon_measurements.SlopePaintMeasurements, ...] = (
        canyon_measurements.measure_paint_by_slope(
            slopes_degrees,
            reference_document.layers,
            tuple(reference_document.layer_names),
            palette.rock_slots,
            np.ones_like(reference_document.layers, dtype=bool),
        )
    )
    assert measured[0].rock_share_ratio == 0
    assert measured[-1].rock_share_ratio == 1


@pytest.mark.parametrize("landform_class", tuple(canyon_generator.CLASS_DEFAULTS))
def test_massif_cut_edges_have_rock_on_both_vertices(
    tmp_path: Path, landform_class: str
) -> None:
    context: AgentContext = make_context(tmp_path, make_seeded_relief())
    document: MapDocument = context.document
    parent_world: np.ndarray = document.heights.astype(float) * document.height_scale
    before_heights: np.ndarray = document.heights.copy()
    before_slots: np.ndarray = document.layers.copy()
    outcome: dict[str, object] = run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": landform_class,
            "points": swing_relief_channel(SMOOTH_RELIEF_CHANNEL_WORLD).tolist(),
            "seed": CHANNEL_SEED,
            "tributary_count": 0,
        },
    ).data
    actual_world: np.ndarray = document.heights.astype(float) * document.height_scale
    changed: np.ndarray = (
        parent_world - actual_world > canyon_generator.MIN_INCISION_WORLD
    )
    rock: np.ndarray = np.isin(document.layers, (ROCK_SLOT, SECOND_ROCK_SLOT))
    checked_edges = 0
    surface: np.ndarray
    incised: np.ndarray
    painted: np.ndarray
    for surface, incised, painted in (
        (actual_world, changed, rock),
        (actual_world.T, changed.T, rock.T),
    ):
        tall_cut: np.ndarray = (
            np.abs(np.diff(surface, axis=0))
            > canyon_measurements.CUT_FACE_MIN_DROP_WORLD
        )
        tall_cut &= incised[:-1] | incised[1:]
        checked_edges += int(tall_cut.sum())
        assert np.all(painted[:-1][tall_cut] & painted[1:][tall_cut])
    assert checked_edges > 0
    assert outcome["unpainted_cut_face_vertices"] == 0
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before_heights)
    np.testing.assert_array_equal(document.layers, before_slots)


def test_massif_route_moves_downhill_within_band_and_keeps_endpoints() -> None:
    parent_world: np.ndarray = make_seeded_relief()
    reach: DrainageReach = canyon_generator._build_main_reach(
        parent_world,
        np.asarray(SMOOTH_RELIEF_CHANNEL_WORLD),
        canyon_generator.CLASS_DEFAULTS["stepped_canyon"],
        CHANNEL_SEED,
    )
    held: np.ndarray = np.zeros(parent_world.shape, dtype=bool)
    routed: DrainageReach = canyon_generator._route_around_massifs(
        parent_world, reach, held
    )
    shifts_world: np.ndarray = np.linalg.norm(
        routed.points_world - reach.points_world, axis=1
    )
    assert shifts_world.max() > canyon_generator.CENTRELINE_CHANGE_TOLERANCE_WORLD
    assert shifts_world.max() <= canyon_generator.MASSIF_ROUTE_MAX_SHIFT_WORLD
    np.testing.assert_array_equal(
        routed.points_world[[0, -1]], reach.points_world[[0, -1]]
    )
    assert np.mean(sample_heights(parent_world, *routed.points_world.T)) < np.mean(
        sample_heights(parent_world, *reach.points_world.T)
    )
    np.testing.assert_array_equal(
        canyon_generator._route_around_massifs(parent_world, reach, held).points_world,
        routed.points_world,
    )


@pytest.mark.parametrize(
    "water_use", ("unused", "water_cells", "river", "wet_reference")
)
def test_dry_reference_water_correction_preserves_authored_water_and_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, water_use: str
) -> None:
    document: MapDocument = MapDocument.new("land", patches="6x6")
    document.heights[:] = round(PARENT_HEIGHT_WORLD / document.height_scale)
    for slot, name in enumerate(("W_Sand00.tga", "W_TatRock01.tga", "W_TatRock02.tga")):
        document.set_field("terrain.layer_color", {"slot": slot}, name)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    reference_document: MapDocument = MapDocument.new("land", patches="6x6")
    reference_document.set_field("terrain.water_render_mode", None, "None")
    document.set_field("terrain.water_render_mode", None, "Water")
    if water_use == "water_cells":
        document.passability[0, 0] = paths.WATER
    if water_use == "river":
        river: paths.StoredPath = paths.StoredPath(
            "river",
            ((0.0, 0.0), (0.0, SIDE_WORLD)),
            paths.Recipe(track=paths.RIVER_TRACK),
        )
        document.set_sidecar(
            replace(document.sidecar, paths=(river,)), label="Test river"
        )
    if water_use == "wet_reference":
        reference_document.set_field("terrain.water_render_mode", None, "Water")
    monkeypatch.setattr(
        tools_canyon, "_open_canyon_paint_reference", lambda context: reference_document
    )
    outcome: dict[str, object] = run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "stepped_canyon",
            "points": swing_relief_channel(SMOOTH_RELIEF_CHANNEL_WORLD).tolist(),
            "seed": SEED,
            "tributary_count": 0,
        },
    ).data
    assert outcome["disabled_unintended_water"] == (water_use == "unused")
    assert fields.read_value(document, "terrain.water_render_mode") == (
        "None" if water_use == "unused" else "Water"
    )
    assert document.undo()
    assert fields.read_value(document, "terrain.water_render_mode") == "Water"


@pytest.mark.parametrize("has_bend", (False, True))
def test_bridge_narrows_keep_deep_floors_and_broad_surrounding_rims(
    has_bend: bool,
) -> None:
    parent_world: np.ndarray = make_parent()
    points_world: np.ndarray = main_points()
    if has_bend:
        points_world = np.array(
            (
                (CENTRE_WORLD - BRIDGE_TEST_BEND_WORLD, 0),
                (CENTRE_WORLD + BRIDGE_TEST_BEND_WORLD, CENTRE_WORLD),
                (CENTRE_WORLD, SIDE_WORLD),
            )
        )
    parameters: canyon_generator.CanyonParameters = replace(
        canyon_generator.CLASS_DEFAULTS["narrow_bedrock_gorge"],
        depth_world=BRIDGE_TEST_DEPTH_WORLD,
    )
    baseline: CanyonResult = canyon_generator.generate_canyon(
        parent_world,
        points_world,
        "narrow_bedrock_gorge",
        SEED,
        parameters=parameters,
        tributary_count=0,
        crossing_count=0,
        bridge_usable_span_world=BRIDGE_TEST_SPAN_WORLD,
    )
    result: CanyonResult = canyon_generator.generate_canyon(
        parent_world,
        points_world,
        "narrow_bedrock_gorge",
        SEED,
        parameters=parameters,
        tributary_count=0,
        bridge_usable_span_world=BRIDGE_TEST_SPAN_WORLD,
    )
    main: DrainageReach = result.reaches[0]
    assert len(main.narrows_along_world) == BRIDGE_TEST_COUNT
    suggestions: tuple[CrossingSuggestion, ...] = canyon_measurements.suggest_crossings(
        result.heights_world, main, parent_world, BRIDGE_TEST_SPAN_WORLD
    )
    for index, along_world in enumerate(main.narrows_along_world):
        crossing: CrossingSuggestion = suggestions[index]
        assert crossing.along_world == along_world
        assert (
            crossing.width_at_deck_world
            <= BRIDGE_TEST_SPAN_WORLD - canyon_generator.NARROW_SPAN_MARGIN_WORLD
        )
        assert (
            crossing.approach_grade_degrees
            <= canyon_measurements.MAX_APPROACH_GRADE_DEGREES
        )
        assert (
            canyon_generator.NARROW_END_MARGIN_WORLD
            <= along_world
            <= main.along_world[-1] - canyon_generator.NARROW_END_MARGIN_WORLD
        )
        sections: tuple[CanyonSection, ...] = canyon_measurements.measure_sections(
            result.heights_world,
            main,
            parent_world,
            (
                along_world - BRIDGE_TEST_NEIGHBOUR_DISTANCE_WORLD,
                along_world,
                along_world + BRIDGE_TEST_NEIGHBOUR_DISTANCE_WORLD,
            ),
        )
        assert len(sections) == BRIDGE_TEST_NEIGHBOUR_SECTION_COUNT
        neighbour_depth_world: float = canyon_generator.HALF_RATIO * (
            sections[0].depth_world + sections[-1].depth_world
        )
        assert sections[1].depth_world == pytest.approx(
            neighbour_depth_world, rel=BRIDGE_TEST_DEPTH_TOLERANCE_RATIO
        )
        assert sections[1].rim_sharpness_degrees >= MIN_WALL_SLOPE_DEGREES
    baseline_bed_world: np.ndarray = sample_heights(
        baseline.heights_world, *main.points_world.T
    )
    actual_bed_world: np.ndarray = sample_heights(
        result.heights_world, *main.points_world.T
    )
    np.testing.assert_array_equal(actual_bed_world, baseline_bed_world)
    sections = canyon_measurements.measure_sections(
        result.heights_world, main, parent_world
    )
    broad_rims_world: list[float] = [
        section.rim_width_world
        for section in sections
        if all(
            abs(section.along_world - narrow_world)
            > canyon_generator.NARROW_HALF_LENGTH_WORLD
            for narrow_world in main.narrows_along_world
        )
    ]
    assert np.median(broad_rims_world) > BRIDGE_TEST_MIN_BROAD_RIM_WORLD
    assert result.bridge_usable_span_world == BRIDGE_TEST_SPAN_WORLD


def test_disabling_narrows_or_missing_bridge_keeps_original_canyon() -> None:
    parent_world: np.ndarray = make_parent()
    baseline: CanyonResult = canyon_generator.generate_canyon(
        parent_world, main_points(), "narrow_bedrock_gorge", SEED, tributary_count=0
    )
    disabled: CanyonResult = canyon_generator.generate_canyon(
        parent_world,
        main_points(),
        "narrow_bedrock_gorge",
        SEED,
        tributary_count=0,
        crossing_count=0,
        bridge_usable_span_world=BRIDGE_TEST_SPAN_WORLD,
    )
    assert not baseline.reaches[0].narrows_along_world
    assert not disabled.reaches[0].narrows_along_world
    np.testing.assert_array_equal(disabled.heights_world, baseline.heights_world)


@pytest.mark.parametrize("crossing_count", BRIDGE_TEST_INVALID_COUNTS)
def test_narrows_reject_invalid_count(crossing_count: int) -> None:
    with pytest.raises(ValueError, match="crossing_count"):
        canyon_generator.generate_canyon(
            make_parent(),
            main_points(),
            "narrow_bedrock_gorge",
            crossing_count=crossing_count,
        )


@pytest.mark.parametrize("bridge_span_world", BRIDGE_TEST_INVALID_SPANS_WORLD)
def test_narrows_reject_invalid_span(bridge_span_world: float) -> None:
    with pytest.raises(ValueError, match="bridge_usable_span_world"):
        canyon_generator.generate_canyon(
            make_parent(),
            main_points(),
            "narrow_bedrock_gorge",
            bridge_usable_span_world=bridge_span_world,
        )


def test_narrows_avoid_held_banks_and_preserve_tributary_drainage() -> None:
    parent_world: np.ndarray = make_parent()
    held: np.ndarray = np.zeros(parent_world.shape, dtype=bool)
    target_world: float = canyon_generator.NARROW_END_MARGIN_WORLD + (
        SIDE_WORLD
        - canyon_generator.BANK_SIDE_COUNT * canyon_generator.NARROW_END_MARGIN_WORLD
    ) / (BRIDGE_TEST_COUNT + 1)
    held_row: int = round(target_world / shaping.CELL)
    held_column: int = round(
        (CENTRE_WORLD + BRIDGE_TEST_HELD_OFFSET_WORLD) / shaping.CELL
    )
    held[held_row, held_column] = True
    result: CanyonResult = canyon_generator.generate_canyon(
        parent_world,
        main_points(),
        "narrow_bedrock_gorge",
        SEED,
        reserved=held,
        parameters=replace(
            canyon_generator.CLASS_DEFAULTS["narrow_bedrock_gorge"],
            depth_world=BRIDGE_TEST_DEPTH_WORLD,
        ),
        bridge_usable_span_world=BRIDGE_TEST_SPAN_WORLD,
    )
    assert result.reaches[0].narrows_along_world
    np.testing.assert_array_equal(result.heights_world[held], parent_world[held])
    assert all(
        canyon_measurements.measure_tributary_connectivity(result, result.heights_world)
    )


@pytest.mark.parametrize("has_bridge", (False, True))
@pytest.mark.parametrize("crossing_count", (0, BRIDGE_TEST_COUNT))
def test_tool_reports_measured_narrows_and_missing_bridge_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_bridge: bool,
    crossing_count: int,
) -> None:
    context: AgentContext = make_context(tmp_path)
    bridge: tools_terrain.BridgeMeasurement | None = (
        tools_terrain.BridgeMeasurement(
            "PROP_DATHOMIR_BRIDGE", None, BRIDGE_TEST_SPAN_WORLD, None, None
        )
        if has_bridge
        else None
    )
    monkeypatch.setattr(
        tools_terrain, "find_widest_accepted_bridge", lambda context: bridge
    )
    outcome: dict[str, object] = run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "narrow_bedrock_gorge",
            "points": [
                [CENTRE_WORLD - BRIDGE_TEST_BEND_WORLD, 0],
                [CENTRE_WORLD + BRIDGE_TEST_BEND_WORLD, CENTRE_WORLD],
                [CENTRE_WORLD, SIDE_WORLD],
            ],
            "seed": SEED,
            "depth_world": BRIDGE_TEST_DEPTH_WORLD,
            "tributary_count": 0,
            "crossing_count": crossing_count,
        },
    ).data
    assert outcome["bridge_usable_span_world"] == (
        BRIDGE_TEST_SPAN_WORLD if has_bridge and crossing_count else None
    )
    assert outcome["narrows"]["count"] == (crossing_count if has_bridge else 0)
    if has_bridge and crossing_count:
        widths_world: list[float] = outcome["narrows"]["widths_at_deck_world"]
        assert widths_world == [
            site["width_at_deck_world"]
            for site in outcome["suggested_crossings"][:BRIDGE_TEST_COUNT]
        ]
        assert max(widths_world) <= BRIDGE_TEST_SPAN_WORLD
        assert outcome["unpainted_cut_face_vertices"] == 0
        stored_reach: DrainageReach = tools_canyon.read_canyon_reach(
            context.document, context.document.sidecar.paths[-1]
        )
        assert len(stored_reach.narrows_along_world) == crossing_count
        stored_crossings: tuple[CrossingSuggestion, ...] = (
            canyon_measurements.suggest_crossings(
                context.document.heights * context.document.height_scale,
                stored_reach,
                make_parent(),
                BRIDGE_TEST_SPAN_WORLD,
            )
        )
        for stored, reported in zip(stored_crossings, outcome["suggested_crossings"]):
            np.testing.assert_allclose(stored.start, reported["start"])
            np.testing.assert_allclose(stored.end, reported["end"])
    elif crossing_count:
        assert any("no accepted bridge" in warning for warning in outcome["warnings"])
    assert context.document.undo()
    np.testing.assert_array_equal(
        context.document.heights * context.document.height_scale, make_parent()
    )


@pytest.mark.parametrize("crossing_count", BRIDGE_TEST_COUNTS)
def test_requested_narrows_fit_evenly_between_end_margins(crossing_count: int) -> None:
    result: CanyonResult = canyon_generator.generate_canyon(
        make_parent(),
        main_points(),
        "narrow_bedrock_gorge",
        SEED,
        parameters=replace(
            canyon_generator.CLASS_DEFAULTS["narrow_bedrock_gorge"],
            depth_world=BRIDGE_TEST_DEPTH_WORLD,
        ),
        tributary_count=0,
        crossing_count=crossing_count,
        bridge_usable_span_world=BRIDGE_TEST_SPAN_WORLD,
    )
    positions_world: tuple[float, ...] = result.reaches[0].narrows_along_world
    assert len(positions_world) == crossing_count
    if crossing_count > 1:
        gaps_world: np.ndarray = np.diff(positions_world)
        assert np.ptp(gaps_world) <= canyon_generator.REACH_SAMPLE_WORLD


def test_generate_canyon_bends_collinear_control_points() -> None:
    points_world: np.ndarray = np.asarray(COLLINEAR_POINTS_WORLD)
    assert (
        water_profile.measure_longest_straight_reach_world(points_world)
        > canyon_generator.MAX_CANYON_STRAIGHT_REACH_WORLD
    )
    result: CanyonResult = canyon_generator.generate_canyon(
        make_parent(),
        points_world,
        "narrow_bedrock_gorge",
        SEED,
        parameters=replace(
            canyon_generator.CLASS_DEFAULTS["narrow_bedrock_gorge"],
            depth_world=BRIDGE_TEST_DEPTH_WORLD,
        ),
        tributary_count=0,
        bridge_usable_span_world=BRIDGE_TEST_SPAN_WORLD,
    )
    main: DrainageReach = result.reaches[0]
    assert (
        water_profile.measure_longest_straight_reach_world(main.points_world)
        <= canyon_generator.MAX_CANYON_STRAIGHT_REACH_WORLD
    )
    np.testing.assert_allclose(main.points_world[[0, -1]], points_world[[0, -1]])
    assert len(main.narrows_along_world) == BRIDGE_TEST_COUNT


def test_generate_canyon_refuses_a_straight_reach_it_cannot_bend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        canyon_generator, "MAX_CANYON_STRAIGHT_REACH_WORLD", shaping.CELL
    )
    with pytest.raises(ValueError, match="runs straight for"):
        canyon_generator.generate_canyon(
            make_parent(),
            np.asarray(COLLINEAR_POINTS_WORLD),
            "narrow_bedrock_gorge",
            SEED,
        )


def test_generate_canyon_reports_longest_straight_reach(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    outcome: dict[str, object] = run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "narrow_bedrock_gorge",
            "points": [list(point) for point in STRAIGHT_RUN_THEN_BEND_POINTS_WORLD],
            "seed": SEED,
            "tributary_count": 0,
            "crossing_count": 0,
        },
    ).data
    stored_points_world: np.ndarray = np.asarray(
        context.document.sidecar.paths[-1].points
    )
    assert outcome["longest_straight_reach_world"] == pytest.approx(
        water_profile.measure_longest_straight_reach_world(stored_points_world)
    )
    assert (
        outcome["longest_straight_reach_world"]
        <= canyon_generator.MAX_CANYON_STRAIGHT_REACH_WORLD
    )
    assert (
        outcome["drawn_straight_reach_world"]
        > canyon_generator.MAX_CANYON_STRAIGHT_REACH_WORLD
    )
    assert any("runs straight for" in warning for warning in outcome["warnings"])
    assert "longest_straight_rim_world" in outcome["rim_outline"]


# Held ground stops a narrow only within its rim plus approach clearance, which must reach past the reservation fade
# round the course; a 400-unit bridge's narrow reaches the test bank, the 229-unit one's does not.
SLIDE_TEST_SPAN_WORLD = 400.0


def generate_bridge_test_canyon(
    reserved: np.ndarray | None = None,
    bridge_usable_span_world: float = BRIDGE_TEST_SPAN_WORLD,
) -> CanyonResult:
    return canyon_generator.generate_canyon(
        make_parent(),
        main_points(),
        "narrow_bedrock_gorge",
        SEED,
        parameters=replace(
            canyon_generator.CLASS_DEFAULTS["narrow_bedrock_gorge"],
            depth_world=BRIDGE_TEST_DEPTH_WORLD,
        ),
        reserved=reserved,
        tributary_count=0,
        bridge_usable_span_world=bridge_usable_span_world,
    )


def hold_bank(
    main: DrainageReach, centre_along_world: float, half_length_world: float
) -> np.ndarray:
    """Held vertices on one bank, BRIDGE_TEST_HELD_OFFSET_WORLD off the course, wherever it runs within
    half_length_world of centre_along_world (at least its nearest sample)."""
    held: np.ndarray = np.zeros(make_parent().shape, dtype=bool)
    tangents: np.ndarray = np.gradient(main.points_world, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    normals: np.ndarray = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    offsets_world: np.ndarray = np.abs(main.along_world - centre_along_world)
    near: np.ndarray = offsets_world <= max(half_length_world, float(offsets_world.min()))
    bank_world: np.ndarray = (
        main.points_world[near] + BRIDGE_TEST_HELD_OFFSET_WORLD * normals[near]
    )
    cells: np.ndarray = np.rint(bank_world / shaping.CELL).astype(int)
    held[cells[:, 1], cells[:, 0]] = True
    return held


def test_narrow_reports_slide_from_target() -> None:
    """a narrow aimed at along 1,481 slid to 2,738, across the base axis, with no warning. Each narrow now
    reports where it was aimed and where it was cut, and slides at most NARROW_MAX_SLIDE_WORLD; past that it is
    left out."""
    free: CanyonResult = generate_bridge_test_canyon(
        bridge_usable_span_world=SLIDE_TEST_SPAN_WORLD
    )
    main: DrainageReach = free.reaches[0]
    aimed: canyon_generator.NarrowPlacement = free.narrow_placements[0]
    assert aimed.slide_world is not None
    assert abs(aimed.slide_world) <= canyon_generator.REACH_SAMPLE_WORLD
    nudged: canyon_generator.NarrowPlacement = generate_bridge_test_canyon(
        hold_bank(main, aimed.target_along_world, 0.0), SLIDE_TEST_SPAN_WORLD
    ).narrow_placements[0]
    assert nudged.target_along_world == aimed.target_along_world
    assert nudged.slide_world is not None
    assert (
        canyon_generator.REACH_SAMPLE_WORLD
        < abs(nudged.slide_world)
        <= canyon_generator.NARROW_MAX_SLIDE_WORLD
    )
    blocked: CanyonResult = generate_bridge_test_canyon(
        hold_bank(
            main,
            aimed.target_along_world,
            canyon_generator.NARROW_MAX_SLIDE_WORLD
            + canyon_generator.NARROW_HALF_LENGTH_WORLD,
        ),
        SLIDE_TEST_SPAN_WORLD,
    )
    assert blocked.narrow_placements[0].placed_along_world is None
    assert len(blocked.reaches[0].narrows_along_world) == BRIDGE_TEST_COUNT - 1


# Bases either side of the straight test canyon, joined by a line across its middle or across its upstream end.
AXIS_BASE_OFFSET_WORLD = 1200.0
UPSTREAM_AXIS_Y_WORLD = 400.0
# Crossing sites asked for on one side of the middle axis, more than two narrows' half lengths apart, on
# bent_main_points' course.
ONE_SIDED_CROSSING_Y_WORLD: tuple[float, ...] = (800.0, 1500.0)
ONE_SIDED_CROSSING_POINTS_WORLD: tuple[tuple[float, float], ...] = tuple(
    (find_bent_course_x_world(y_world), y_world) for y_world in ONE_SIDED_CROSSING_Y_WORLD
)
# Refusal messages round points to whole world units.
MESSAGE_POINT_TOLERANCE_WORLD = 1.0
OFF_COURSE_POINT_WORLD: tuple[float, float] = (100.0, CENTRE_WORLD)


def run_bridge_canyon_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    axis_y_world: float,
    extra_arguments: dict[str, object],
) -> dict[str, object]:
    context: AgentContext = make_context(tmp_path)
    bridge: tools_terrain.BridgeMeasurement = tools_terrain.BridgeMeasurement(
        "PROP_DATHOMIR_BRIDGE", None, BRIDGE_TEST_SPAN_WORLD, None, None
    )
    monkeypatch.setattr(
        tools_terrain, "find_widest_accepted_bridge", lambda context: bridge
    )
    bases_world: np.ndarray = np.array(
        (
            (CENTRE_WORLD - AXIS_BASE_OFFSET_WORLD, axis_y_world),
            (CENTRE_WORLD + AXIS_BASE_OFFSET_WORLD, axis_y_world),
        )
    )
    monkeypatch.setattr(
        tools_reference, "read_team_base_positions", lambda context: bases_world
    )
    return run_tool(
        context,
        "generate_canyon",
        {
            "landform_class": "narrow_bedrock_gorge",
            "points": bent_main_points().tolist(),
            "seed": SEED,
            "depth_world": BRIDGE_TEST_DEPTH_WORLD,
            "tributary_count": 0,
            **extra_arguments,
        },
    ).data


@pytest.mark.parametrize("axis_y_world", (CENTRE_WORLD, UPSTREAM_AXIS_Y_WORLD))
def test_narrows_straddle_base_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, axis_y_world: float
) -> None:
    outcome: dict[str, object] = run_bridge_canyon_tool(
        tmp_path, monkeypatch, axis_y_world, {}
    )
    is_one_sided: bool = any(
        "one side of the line between the bases" in warning
        for warning in outcome["warnings"]
    )
    assert is_one_sided == (axis_y_world == UPSTREAM_AXIS_Y_WORLD), outcome["warnings"]
    assert len(outcome["narrows"]["sites"]) == BRIDGE_TEST_COUNT


def test_crossing_points_aim_the_narrows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome: dict[str, object] = run_bridge_canyon_tool(
        tmp_path,
        monkeypatch,
        CENTRE_WORLD,
        {"crossing_points": [list(point) for point in ONE_SIDED_CROSSING_POINTS_WORLD]},
    )
    sites: list[dict[str, object]] = outcome["narrows"]["sites"]
    assert len(sites) == len(ONE_SIDED_CROSSING_POINTS_WORLD)
    for site, asked in zip(sites, ONE_SIDED_CROSSING_POINTS_WORLD):
        assert (
            np.hypot(*np.subtract(site["aimed_at"], asked))
            <= canyon_generator.NARROW_MAX_SLIDE_WORLD
        )
        assert abs(site["slide_world"]) <= canyon_generator.REACH_SAMPLE_WORLD
    assert any(
        "one side of the line between the bases" in warning
        for warning in outcome["warnings"]
    )
    (tmp_path / "off").mkdir()
    with pytest.raises(AgentToolError, match="crossing point"):
        run_bridge_canyon_tool(
            tmp_path / "off",
            monkeypatch,
            CENTRE_WORLD,
            {"crossing_points": [list(OFF_COURSE_POINT_WORLD)]},
        )


def store_crossing_plan(document: MapDocument) -> tuple[layout_planner.LayoutPlan, layout_planner.LayoutRequest]:
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(PLANNED_BASES_WORLD, (), 1, 0, SEED)
    cells: tuple[tuple[int, int], ...] = tuple(
        (CROSSING_ROUTE_COARSE_ROW, column) for column in CROSSING_ROUTE_COARSE_COLUMNS
    )
    route: layout_planner.Route = layout_planner.Route("lane", cells, PLANNED_BASES_WORLD, SIDE_WORLD, "base")
    checks: layout_planner.LayoutChecks = layout_planner.LayoutChecks(True, (), True, True, True, 0.0, 0.0, True)
    plan: layout_planner.LayoutPlan = layout_planner.LayoutPlan((route,), (), (), (), (), checks, 1)
    tools_layout.store_plan(document, request, plan)
    return plan, request


def run_main_canyon(context: AgentContext) -> object:
    return run_tool(
        context,
        "generate_canyon",
        {"landform_class": "stepped_canyon", "points": bent_main_points().tolist(), "seed": SEED},
    )


def test_current_plan_still_holds_its_web(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    plan: layout_planner.LayoutPlan
    request: layout_planner.LayoutRequest
    plan, request = store_crossing_plan(context.document)
    assert tools_layout.is_stored_plan_current(context.document)
    held: np.ndarray = tools_canyon.build_canyon_holds(context)
    assert np.all(held[tools_layout.rasterize_planned_web(plan, request, held.shape)])


def test_canyon_refusal_names_hold_and_point(tmp_path: Path) -> None:
    context: AgentContext = make_context(tmp_path)
    store_crossing_plan(context.document)
    with pytest.raises(AgentToolError) as refusal:
        run_main_canyon(context)
    message: str = str(refusal.value)
    assert "planned lane route 1 of the stored layout plan" in message
    contact_text: str = message.split("near [")[1].split("]")[0]
    contact_x_world, contact_y_world = (float(value) for value in contact_text.split(", "))
    # The named point lies on the drawn course, upstream of the lane it meets.
    assert contact_x_world == pytest.approx(
        find_bent_course_x_world(contact_y_world), abs=MESSAGE_POINT_TOLERANCE_WORLD
    )
    assert contact_y_world < CROSSING_ROUTE_COARSE_ROW * layout_planner.COARSE_STEP_VERTICES * shaping.CELL


def test_undo_past_plan_leaves_no_plan_hold(tmp_path: Path) -> None:
    """plan_layout is no undo step, so undoing past the terrain it planned on left its web and base
    discs held, and generate_canyon refused a channel across them until the session restarted."""
    context: AgentContext = make_context(tmp_path)
    document: MapDocument = context.document
    raised: np.ndarray = document.heights[UNDONE_EDIT_ROWS, UNDONE_EDIT_COLUMNS] + UNDONE_EDIT_RAISE_RAW
    document.apply_shape(UNDONE_EDIT_ROWS, UNDONE_EDIT_COLUMNS, raised, label="Raise patch")
    plan: layout_planner.LayoutPlan
    request: layout_planner.LayoutRequest
    plan, request = store_crossing_plan(document)
    assert document.undo()
    assert not tools_layout.is_stored_plan_current(document)
    held: np.ndarray = tools_canyon.build_canyon_holds(context)
    assert not np.any(held[tools_layout.rasterize_planned_web(plan, request, held.shape)])
    run_main_canyon(context)
