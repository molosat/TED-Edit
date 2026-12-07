"""Verify hill-field agent frames against census bounds and rim shapes, interior-derived heights, rebuilds that
replace the previous frame, deliberate exits, refusals and fill reports on synthetic land maps."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from tededit import shaping
from tededit.agent.authoring import frame_builder
from tededit.agent import AgentContext, AgentToolError, ToolResult, census, regularity, run_tool, tools_frame
from tededit.document import MapDocument
from test_agent_census_frames import frame_row
from test_agent_frame_layout import land_context, shape_interior, shaped_land_context

FRAME_SIZE = "6x6"
FRAME_SEED = 51
REBUILD_SEED = 5
MASS_COUNT = 4
OPEN_WIDTH_WORLD = 200.0
IMPOSSIBLE_TARGET_RATIO = 0.9
FRAME_CASES: tuple[tuple[str, int], ...] = (("6x6", 0), ("8x8", 27093), ("9x9", 7))
ROUND_22_ARGUMENTS: tuple[tuple[str, float, dict[str, Any]], ...] = (
    ("8x8", 420., dict(frame_type="mountain", mass_count=4, gap_count=4, spur_count=4, seed=69)),
    ("10x10", 560., dict(frame_type="mountain", mass_count=5, gap_count=5, spur_count=6,
                          rim_area_target=.14, seed=483)),
    ("6x6", 300., dict(frame_type="mountain", mass_count=3, gap_count=3, spur_count=4,
                        rim_area_target=.13, seed=815)),
)
PEER_COUNT_PER_EXTREME = census.MIN_COMPARISON_MAPS
# The rim relief aim is reached within the slope limit's trim; the lead's 1.0-2.0 band is the acceptance here.
MIN_SOLVED_RELIEF_RATIO = 1.0
MAX_SOLVED_RELIEF_RATIO = 2.0
TEST_HILL_HEIGHT_WORLD = 100.0
STRAIGHT_CLIFF_WORLD = 300.0
EDIT_PATCH_CELLS = 4
EDIT_RAISE_WORLD = 40.0
PRE_EXISTING_WALL_WORLD = 150.0
FLAT_INTERIOR_AMPLITUDE_WORLD = 10.0
# A west half sunk under the table, as shape_reference_tiers' basin sits beside one map side.
BASIN_TEST_CELLS = 60
BASIN_TEST_BORDER_CELLS = 10
BASIN_TEST_FLOOR_WORLD = -120.0
BASIN_TEST_TABLE_WORLD = -110.0


def build_geometry() -> tuple[frame_builder.MapGeometry, frame_builder.FrameLayout]:
    context: AgentContext = land_context(FRAME_SIZE)
    play: frame_builder.PlayRect = tools_frame.read_play_rect(context.document)[0]
    request: frame_builder.FrameRequest = frame_builder.FrameRequest("mountain", MASS_COUNT, MASS_COUNT,
                                                                     MASS_COUNT, FRAME_SEED)
    geometry: frame_builder.MapGeometry = frame_builder.describe_geometry(context.document.heights.shape, play,
                                                                         FRAME_SEED)
    return geometry, frame_builder.plan_frame(request, geometry, (), tools_frame.MARKER_CLEARANCE_WORLD,
                                              TEST_HILL_HEIGHT_WORLD)


def shipped_extreme_peers() -> list[census.CensusRow]:
    """Mountain census peers spanning exactly the shipped extrema frame_map builds against."""
    peers: list[census.CensusRow] = []
    for extreme in (0, 1):
        terrain: dict[str, float] = {name: bounds[extreme]
                                     for name, bounds in tools_frame.SHIPPED_MOUNTAIN_EXTREMA.items()}
        terrain.update(rim_perimeter_coverage=(tools_frame.SHIPPED_COVERAGE_MINIMUM_RATIO,
                                               tools_frame.SHIPPED_COVERAGE_MAXIMUM_RATIO)[extreme],
                       longest_uncovered_rim_world=(0., tools_frame.SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD)[extreme])
        for index in range(PEER_COUNT_PER_EXTREME):
            row: census.CensusRow = frame_row("mountain", map=f"peer-{extreme}-{index}")
            row["terrain"].update(terrain)
            peers.append(row)
    return peers


def raise_patch(document: MapDocument, centre: tuple[int, int], raise_world: float,
                half_size_cells: int = EDIT_PATCH_CELLS) -> None:
    rows: slice = slice(centre[0] - half_size_cells, centre[0] + half_size_cells + 1)
    cols: slice = slice(centre[1] - half_size_cells, centre[1] + half_size_cells + 1)
    heights: np.ndarray = document.heights.copy()
    heights[rows, cols] += round(raise_world / document.height_scale)
    full: tuple[slice, slice] = (slice(0, heights.shape[0]), slice(0, heights.shape[1]))
    document.apply_shape(*full, heights, label="Test edit")


@pytest.mark.parametrize("size,seed", FRAME_CASES)
def test_accepted_frame_passes_census_rims_and_has_no_rim_shapes(size: str, seed: int) -> None:
    context: AgentContext = shaped_land_context(size)
    run_tool(context, "frame_map", dict(frame_type="mountain", seed=seed))
    current: census.CensusRow = census.describe_document(context.document, context.provider)
    comparison: census.CensusComparison = census.compare_rows(current, shipped_extreme_peers(),
                                                              {"frame_type": "mountain", "match_size": False})
    rim_departures: list[str] = [item["metric"] for item in comparison["far_outside_iqr"]
                                 if item["metric"].startswith("rim_") or item["metric"] in census.RIM_COVERAGE_METRICS]
    assert rim_departures == []
    for name in tools_frame.SHIPPED_MOUNTAIN_EXTREMA:
        assert comparison["metrics"][name]["verdict"] == "within", name
    height_shapes: list[regularity.Finding] = [item for item in regularity.find_regular_shapes(context.document)["findings"]
                                               if item["layer"].startswith("heights:")]
    assert height_shapes == []


@pytest.mark.parametrize("broad_amplitude_world", [120.0, 200.0])
def test_rim_height_follows_the_interior(broad_amplitude_world: float) -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE, broad_amplitude_world=broad_amplitude_world)
    result: ToolResult = run_tool(context, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    profile: census.RimProfile = census.measure_rim_profile(context.document)
    assert MIN_SOLVED_RELIEF_RATIO <= profile["rim_relief_ratio"] <= MAX_SOLVED_RELIEF_RATIO
    lowest_peak_world: float = result.data["mass_peak_range_world_units"][0]
    assert lowest_peak_world >= result.data["interior_hill_height_world_units"] * frame_builder.MIN_MASS_HEIGHT_RATIO
    assert result.data["frame_very_steep_share"] == 0.


def test_flat_interior_is_refused_with_the_shaping_fix() -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE, broad_amplitude_world=FLAT_INTERIOR_AMPLITUDE_WORLD,
                                                small_amplitude_world=FLAT_INTERIOR_AMPLITUDE_WORLD)
    before: np.ndarray = context.document.heights.copy()
    with pytest.raises(AgentToolError, match="shape the interior first"):
        run_tool(context, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    np.testing.assert_array_equal(context.document.heights, before)


def test_mountain_bounds_are_the_census_bounds() -> None:
    for name, (shipped_minimum, shipped_maximum) in tools_frame.SHIPPED_MOUNTAIN_EXTREMA.items():
        census_minimum: float
        census_maximum: float
        census_minimum, census_maximum = census.measure_allowed_range(name, shipped_minimum, shipped_maximum)
        metric_range: tools_frame.MetricRange = tools_frame.COHORT_RANGES["mountain"][name]
        assert metric_range.minimum == (census_minimum if census_minimum > 0 else None), name
        if name == "rim_width_variation_ratio":
            # Census has no upper bound here; the tool stops where census inference would call it no frame.
            assert metric_range.maximum == census.NO_FRAME_MIN_WIDTH_VARIATION_RATIO
        else:
            assert metric_range.maximum == (census_maximum if np.isfinite(census_maximum) else None), name
    assert tools_frame.COHORT_RANGES["mountain"]["rim_relief_ratio"].maximum is not None


def test_foothills_stay_below_the_raised_rise_and_hills_stay_near_the_edge() -> None:
    geometry: frame_builder.MapGeometry
    layout: frame_builder.FrameLayout
    geometry, layout = build_geometry()
    assert layout.foothills
    foothill_field: np.ndarray = frame_builder.build_foothill_field(geometry, layout, frame_builder.MAX_MASS_SCALE_RATIO)
    assert foothill_field.max() < census.RIM_HIGH_RISE_WORLD_UNITS
    field: np.ndarray = frame_builder.build_mass_field(geometry, layout, frame_builder.MAX_MASS_SCALE_RATIO)
    side_world: float = min(geometry.extent_x, geometry.extent_y)
    reach_world: float = (float(geometry.band_depth_world.max()) + frame_builder.HILL_WARP_MAX_WORLD
                          + side_world * frame_builder.MAX_HILL_PLAY_REACH_SIDE_RATIO)
    edge_distance_world: np.ndarray = np.minimum.reduce((geometry.grid_x, geometry.grid_y,
        geometry.extent_x - geometry.grid_x, geometry.extent_y - geometry.grid_y))
    assert not field[edge_distance_world > reach_world].any()
    assert field[~(geometry.outside_play_ratio > 0)].any()


def test_slope_limit_lowers_faces_without_raising_ground() -> None:
    field: np.ndarray = np.zeros((9, 9))
    field[4, 4] = STRAIGHT_CLIFF_WORLD
    limited: np.ndarray = frame_builder.limit_slope(field, frame_builder.MAX_FRAME_SLOPE_DEGREES)
    step_world: float = np.tan(np.radians(frame_builder.MAX_FRAME_SLOPE_DEGREES)) * shaping.CELL
    assert limited[4, 4] == pytest.approx(step_world)
    assert np.all(limited <= field)


def test_layout_rotation_puts_part_of_each_sampled_edge_under_masses() -> None:
    geometry: frame_builder.MapGeometry
    layout: frame_builder.FrameLayout
    geometry, layout = build_geometry()
    perimeter_world: float = frame_builder.measure_perimeter_world(geometry.extent_x, geometry.extent_y)
    sampled_world: np.ndarray = np.concatenate([
        start + length * np.linspace(frame_builder.SAMPLED_EDGE_START_RATIO, frame_builder.SAMPLED_EDGE_END_RATIO)
        for start, length in ((0., geometry.extent_x), (geometry.extent_x, geometry.extent_y),
                              (geometry.extent_x + geometry.extent_y, geometry.extent_x),
                              (2 * geometry.extent_x + geometry.extent_y, geometry.extent_y))])
    on_mass: np.ndarray = np.zeros(sampled_world.shape, dtype=bool)
    for mass in layout.masses:
        on_mass |= (sampled_world - mass.start_world) % perimeter_world < mass.length_world
    assert 0 < on_mass.mean() < 1
    assert census.RIM_EDGE_SAMPLE_START_RATIO == frame_builder.SAMPLED_EDGE_START_RATIO
    assert census.RIM_EDGE_SAMPLE_END_RATIO == frame_builder.SAMPLED_EDGE_END_RATIO


@pytest.mark.parametrize("frame_type", ["mountain", "plateau"])
def test_open_exit_masks_spurs_and_band(frame_type: frame_builder.BuiltFrameType) -> None:
    geometry: frame_builder.MapGeometry
    layout: frame_builder.FrameLayout
    geometry, layout = build_geometry()
    centre_world: float = geometry.extent_x * tools_frame.HALF_RATIO
    layout = replace(layout, open_gaps=(frame_builder.OpenGap(centre_world, OPEN_WIDTH_WORLD),))
    spur_field: np.ndarray = frame_builder.build_spur_field(geometry, layout, 1.)
    # A spur deliberately crossing the opening must not close it after the band is masked.
    spur_field[0, round(centre_world / shaping.CELL)] = STRAIGHT_CLIFF_WORLD
    field: np.ndarray = frame_builder.build_frame_field(frame_type, geometry, layout, 1., spur_field)
    exit_cols: np.ndarray = np.abs(geometry.grid_x[0] - centre_world) <= OPEN_WIDTH_WORLD * tools_frame.HALF_RATIO
    assert not field[0, exit_cols].any()
    assert field[0, ~exit_cols].max() > 0


@pytest.mark.parametrize("use_point", [False, True])
def test_tool_preserves_explicit_open_exit(use_point: bool) -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE)
    centre_world: float = (context.document.width - 1) * shaping.CELL * tools_frame.HALF_RATIO
    position: dict[str, object] = {"point": [centre_world, 0.]} if use_point else {"perimeter_world_units": centre_world}
    result: ToolResult = run_tool(context, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED,
        open_gaps=[dict(position, width_world_units=OPEN_WIDTH_WORLD)]))
    centre_col: int = round(centre_world / shaping.CELL)
    assert context.document.heights[0, centre_col] == 0
    assert result.data["open_gaps"][0]["perimeter_world_units"] == centre_world
    assert result.data["metrics"]["longest_uncovered_rim_world"]["value"] >= OPEN_WIDTH_WORLD


@pytest.mark.parametrize("entries", [[{}], [{"point": [0., 0.], "perimeter_world_units": 0.}]])
def test_open_exit_requires_one_position(entries: list[dict[str, object]]) -> None:
    context: AgentContext = land_context(FRAME_SIZE)
    with pytest.raises(AgentToolError, match="exactly one"):
        run_tool(context, "frame_map", dict(frame_type="mountain", open_gaps=entries))
    assert not context.document.heights.any()


@pytest.mark.parametrize("size,inset_world,arguments", ROUND_22_ARGUMENTS)
def test_round_22_arguments_build_without_refusal(size: str, inset_world: float, arguments: dict[str, Any]) -> None:
    context: AgentContext = land_context(size)
    document: MapDocument = context.document
    side_world: float = (document.width - 1) * shaping.CELL
    document.set_field("map.playable_min", None, (inset_world, inset_world, 0.))
    document.set_field("map.playable_max", None, (side_world - inset_world, side_world - inset_world, 0.))
    shape_interior(context)
    result: ToolResult = run_tool(context, "frame_map", arguments)
    profile: census.RimProfile = census.measure_rim_profile(document)
    target_ratio: float = result.data["rim_area_target"]
    assert abs(profile["rim_area_share"] - target_ratio) <= target_ratio * tools_frame.RIM_AREA_TARGET_TOLERANCE_RATIO
    ranges: dict[str, tools_frame.MetricRange] = {**tools_frame.COHORT_RANGES["mountain"], **tools_frame.COVERAGE_RANGES}
    assert tools_frame.find_range_misses(dict(profile), ranges) == ()


def test_uncovered_stretches_list_the_low_edge_with_a_fill() -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE)
    result: ToolResult = run_tool(context, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    stretches: list[tools_frame.UncoveredStretch] = result.data["uncovered_stretches"]
    covered: np.ndarray = census.measure_rim_coverage_samples(context.document)[0]
    assert stretches
    assert sum(stretch["length_world_units"] for stretch in stretches) <= np.count_nonzero(~covered) * shaping.CELL
    assert max(stretch["length_world_units"] for stretch in stretches) == \
        result.data["metrics"]["longest_uncovered_rim_world"]["value"]
    extent_world: float = (context.document.width - 1) * shaping.CELL
    for stretch in stretches:
        assert stretch["length_world_units"] >= tools_frame.MIN_DRESSED_STRETCH_WORLD
        start_world: float = tools_frame.measure_perimeter_position(extent_world, extent_world,
                                                                    *stretch["start_world_units"])
        assert stretch["perimeter_start_world_units"] == round(start_world)
        assert "forest_stand" in stretch["suggested_fill"] and "allow_outside_playable" in stretch["suggested_fill"]


def test_rebuild_replaces_the_previous_frame() -> None:
    rebuilt: AgentContext = shaped_land_context(FRAME_SIZE)
    first: ToolResult = run_tool(rebuilt, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    second: ToolResult = run_tool(rebuilt, "frame_map", dict(frame_type="mountain", seed=REBUILD_SEED))
    fresh: AgentContext = shaped_land_context(FRAME_SIZE)
    run_tool(fresh, "frame_map", dict(frame_type="mountain", seed=REBUILD_SEED))
    np.testing.assert_array_equal(rebuilt.document.heights, fresh.document.heights)
    assert second.data["restored_vertices"] > 0
    assert first.data["restored_vertices"] == 0


def test_rebuild_drops_later_band_edits_and_keeps_play_edits() -> None:
    rebuilt: AgentContext = shaped_land_context(FRAME_SIZE)
    run_tool(rebuilt, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    document: MapDocument = rebuilt.document
    play_mask: np.ndarray = tools_frame.read_play_rect(document)[1]
    # The tallest border vertex is certainly part of the frame the rebuild takes away.
    band_index: np.intp = np.argmax(np.where(play_mask, np.iinfo(document.heights.dtype).min, document.heights))
    band_cell: tuple[int, int] = tuple(int(axis) for axis in np.unravel_index(band_index, document.heights.shape))
    middle: int = document.heights.shape[0] // 2
    raise_patch(document, band_cell, EDIT_RAISE_WORLD, half_size_cells=0)
    raise_patch(document, (middle, middle), EDIT_RAISE_WORLD)
    result: ToolResult = run_tool(rebuilt, "frame_map", dict(frame_type="mountain", seed=REBUILD_SEED))
    # The same play edit made before any frame: the rebuild must land on exactly this map.
    fresh: AgentContext = shaped_land_context(FRAME_SIZE)
    raise_patch(fresh.document, (middle, middle), EDIT_RAISE_WORLD)
    run_tool(fresh, "frame_map", dict(frame_type="mountain", seed=REBUILD_SEED))
    assert result.data["dropped_band_edit_vertices"] == 1
    np.testing.assert_array_equal(document.heights, fresh.document.heights)


def test_steepness_the_frame_did_not_make_is_reported_not_refused() -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE)
    document: MapDocument = context.document
    # A sheer block in the south band, like a plate edge left before framing.
    raise_patch(document, (EDIT_PATCH_CELLS, document.heights.shape[1] // 2), PRE_EXISTING_WALL_WORLD)
    result: ToolResult = run_tool(context, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    assert result.data["pre_existing_very_steep_share"] > 0
    assert result.data["frame_very_steep_share"] == 0
    assert result.data["metrics"]["rim_very_steep_share"]["value"] == result.data["frame_very_steep_share"]


@pytest.mark.parametrize("arguments,match", [
    (dict(rim_area_target=IMPOSSIBLE_TARGET_RATIO), "lower rim_area_target"),
    (dict(rim_area_target=0.001), "raise rim_area_target"),
    (dict(gap_count=0), "raise gap_count"),
    (dict(mass_count=3, gap_count=4), "lower gap_count"),
    (dict(mass_count=4, spur_count=2), "raise spur_count"),
])
def test_argument_refusals_name_the_argument_and_direction(arguments: dict[str, Any], match: str) -> None:
    context: AgentContext = land_context(FRAME_SIZE)
    with pytest.raises(AgentToolError, match=match):
        run_tool(context, "frame_map", dict(frame_type="mountain", **arguments))
    assert not context.document.heights.any()
    assert context.document.history.entries() == ((), ())


def test_every_range_miss_names_one_fix() -> None:
    values: dict[str, float] = {name: -1. for name in tools_frame.SHIPPED_MOUNTAIN_EXTREMA}
    values.update(rim_area_share=1., rim_very_steep_share=1., rim_width_variation_ratio=-1.)
    misses: tuple[tools_frame.FrameMiss, ...] = tools_frame.find_range_misses(values, tools_frame.COHORT_RANGES["mountain"])
    assert len(misses) == len(tools_frame.SHIPPED_MOUNTAIN_EXTREMA)
    for miss in misses:
        assert any(word in miss.fix for word in ("raise", "lower", "move", "change seed", "add interior hills"))
    above: tuple[tools_frame.FrameMiss, ...] = tools_frame.find_range_misses(
        {"rim_relief_ratio": 9.}, {"rim_relief_ratio": tools_frame.COHORT_RANGES["mountain"]["rim_relief_ratio"]})
    assert "add interior hills" in above[0].fix


def test_border_fill_leaves_a_tier_basin_open_to_the_map_edge() -> None:
    """lifted to the play floor, the sunk basin's edge stood as a straight dam the length of the map
    side; beside play ground under a tier map's table the border keeps its own ground."""
    play_mask: np.ndarray = np.zeros((BASIN_TEST_CELLS, BASIN_TEST_CELLS), dtype=bool)
    play_mask[BASIN_TEST_BORDER_CELLS:-BASIN_TEST_BORDER_CELLS, BASIN_TEST_BORDER_CELLS:-BASIN_TEST_BORDER_CELLS] = True
    ground_world: np.ndarray = np.zeros(play_mask.shape)
    ground_world[:, :BASIN_TEST_CELLS // 2] = BASIN_TEST_FLOOR_WORLD
    open_lift: tools_frame.BorderLift = tools_frame.measure_border_lift(
        ground_world, play_mask, tools_frame.DEFAULT_BORDER_FADE_WORLD, BASIN_TEST_TABLE_WORLD)
    open_fill_world: np.ndarray = tools_frame.build_border_fill_world(ground_world, open_lift, FRAME_SEED)
    assert not open_fill_world[:, :BASIN_TEST_CELLS // 2].any()
    dammed_lift: tools_frame.BorderLift = tools_frame.measure_border_lift(
        ground_world, play_mask, tools_frame.DEFAULT_BORDER_FADE_WORLD, None)
    assert tools_frame.build_border_fill_world(ground_world, dammed_lift, FRAME_SEED)[:, 0].any()


def test_refusal_never_repeats_a_gap_count_fix_at_its_limit() -> None:
    """four refusals at gap_count 1 each said "lower gap_count"; the next fix that can be followed is named,
    else a new seed."""
    at_lowest: frame_builder.FrameRequest = frame_builder.FrameRequest("mountain", MASS_COUNT, MASS_COUNT, 1, FRAME_SEED)
    gap_miss: tools_frame.FrameMiss = tools_frame.FrameMiss("rim_width_variation_ratio 3.1 above", "lower gap_count")
    area_miss: tools_frame.FrameMiss = tools_frame.FrameMiss("rim_area_share misses", "lower rim_area_target toward 0.03")

    def fix_for(request: frame_builder.FrameRequest, *misses: tools_frame.FrameMiss) -> str:
        return tools_frame.choose_refusal_fix(cast(tools_frame.FrameTrial, SimpleNamespace(request=request,
                                                                                           misses=misses)))

    assert fix_for(at_lowest, gap_miss, area_miss) == area_miss.fix
    assert fix_for(at_lowest, gap_miss) == tools_frame.SHAPE_HINT
    assert fix_for(replace(at_lowest, gap_count=2), gap_miss, area_miss) == gap_miss.fix
    at_most: frame_builder.FrameRequest = replace(at_lowest, gap_count=MASS_COUNT)
    assert fix_for(at_most, tools_frame.FrameMiss("coverage", "raise gap_count")) == tools_frame.SHAPE_HINT
    assert fix_for(at_lowest, tools_frame.FrameMiss("coverage", "lower gap_count or narrow open_gaps")) != (
        tools_frame.SHAPE_HINT)


def test_refusal_returns_the_best_candidate_and_one_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE)
    before: np.ndarray = context.document.heights.copy()
    shaped_steps: tuple[tuple[str, ...], tuple[str, ...]] = context.document.history.entries()

    # Removing the field models a completely protected border, without replacing the measured profile.
    def empty_field(frame_type: frame_builder.BuiltFrameType, geometry: frame_builder.MapGeometry,
                    *arguments: object) -> np.ndarray:
        return np.zeros(geometry.shape)

    monkeypatch.setattr(frame_builder, "build_frame_field", empty_field)
    with pytest.raises(AgentToolError, match="rim_perimeter_coverage 0.000 below.*Fix: ") as caught:
        run_tool(context, "frame_map", dict(frame_type="mountain"))
    data: dict[str, Any] = caught.value.result.data
    assert data["metrics"]["rim_perimeter_coverage"]["value"] == 0.
    # Every layout kept to the border band is tried, then every layout straddling the playable edge.
    assert data["attempts"] == 2 * tools_frame.LAYOUT_ATTEMPTS
    assert isinstance(data["fix"], str) and data["fix"]
    np.testing.assert_array_equal(context.document.heights, before)
    assert context.document.history.entries() == shaped_steps


def test_straight_rim_contour_is_refused_before_writing(monkeypatch: pytest.MonkeyPatch) -> None:
    context: AgentContext = shaped_land_context(FRAME_SIZE)
    before: np.ndarray = context.document.heights.copy()
    original: Any = frame_builder.build_frame_field

    # A ruler-straight cliff along the south band is an earlier run failure mode.
    def straight_cliff(frame_type: frame_builder.BuiltFrameType, geometry: frame_builder.MapGeometry,
                       *arguments: Any) -> np.ndarray:
        field: np.ndarray = original(frame_type, geometry, *arguments)
        field[:round(geometry.play.min_y / shaping.CELL)] = STRAIGHT_CLIFF_WORLD
        return field

    monkeypatch.setattr(frame_builder, "build_frame_field", straight_cliff)
    with pytest.raises(AgentToolError, match="straight_edge on heights:.*Fix: change seed"):
        run_tool(context, "frame_map", dict(frame_type="mountain", seed=FRAME_SEED))
    np.testing.assert_array_equal(context.document.heights, before)
