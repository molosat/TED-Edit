"""base approaches after relief. Slivers (openings under half the reference's narrowest) are listed
apart and never counted; fit_base_approaches closes slivers and surplus openings without an exit road, splits an
opening off its exits' midpoint, opens a gap to the open map when nothing splits, and reports an opening sealed
into a compartment; relief seating counts with the sliver width; the count message names blockers; River reports the
approach count it
changed; apply_layout keeps its lane-separator suggestions off stored corridors; relief ends with the split pass, fit
ignores an unapplied plan's exits and names the exit road that blocks a split. Synthetic rings and flat maps; no
game data."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from editing_helpers import path_map
from gameplay_helpers import gameplay_map, provider_for, record
from tededit import paths, shaping, slope_rule
from tededit.agent.authoring import forest_ground, relief_generator, sites
from tededit.agent import (AgentContext, ToolResult, base_approaches, base_backing, base_separators, playability,
                           run_tool, tools_forest, tools_layout, tools_sites_pockets, tools_terrain)
from tededit.agent.base_separators import SEPARATOR_CLASS_STEEP
from tededit.document import MapDocument

SIDE_VERTICES = 161
CENTRE_WORLD: tuple[float, float] = (1600.0, 1600.0)
PLAYABLE_BOUNDS_WORLD = ((20.0, 20.0), (3180.0, 3180.0))
# A belt of blocked ground straddling the 600-unit approach ring, cut by mouths (bearing, width along the ring).
BELT_RADII_WORLD: tuple[float, float] = (500.0, 800.0)
HALF_TURN_DEGREES = sites.FULL_TURN_DEGREES / 2
# Shipped Endor (playability and tools_forest calibration): narrowest opening 481, so slivers are under 240.5.
ENDOR_NARROWEST_OPENING_WORLD = 481.0
ENDOR_SLIVER_MAX_WIDTH_WORLD = ENDOR_NARROWEST_OPENING_WORLD / 2
ENDOR_NARROW_SEPARATOR_WORLD = 160.0
THREE_OPENINGS_AND_TWO_SLIVERS: tuple[tuple[float, float], ...] = (
    (30.0, 600.0), (90.0, 100.0), (150.0, 600.0), (210.0, 100.0), (270.0, 600.0))
FOUR_OPENINGS: tuple[tuple[float, float], ...] = ((0.0, 450.0), (90.0, 500.0), (180.0, 550.0), (270.0, 650.0))
# one opening 1,143 wide whose two exits' midpoint left 470 on one side; here 1,300 with exits 100 and 900
# along it, so the midpoint leaves 420 and only a centre scanned across the run fits.
WIDE_OPENING_WORLD = 1300.0
WIDE_OPENING_EXIT_OFFSETS_WORLD: tuple[float, ...] = (100.0, 900.0)
THREE_MOUTHS: tuple[tuple[float, float], ...] = ((0.0, 500.0), (120.0, 500.0), (240.0, 500.0))
# The compartment beyond the 240-degree mouth: walls this thick along bearings 240 +- 50 out to the outer arc.
COMPARTMENT_BEARING_DEGREES = 240.0
COMPARTMENT_HALF_SPAN_DEGREES = 50.0
COMPARTMENT_OUTER_RADIUS_WORLD = 1300.0
COMPARTMENT_WALL_WORLD = 60.0
# A seal across a 60-wide wall reads at most this wide (one cell of rasterisation either side).
MAX_SEAL_WIDTH_WORLD = 100.0
SEAL_BEARING_TOLERANCE_DEGREES = 15.0
# The river crosses the 0-degree mouth on this radius, beyond the approach ring.
RIVER_RADIUS_WORLD = 700.0
RIVER_HALF_SPAN_DEGREES = 40.0
RIVER_POINT_COUNT = 9
RIVER_WIDTH_WORLD = 40.0


def build_grid_offsets_world(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(radius, bearing in degrees) of every cell from CENTRE_WORLD."""
    rows, columns = np.indices(shape)
    across_world: np.ndarray = columns * shaping.CELL - CENTRE_WORLD[0]
    down_world: np.ndarray = rows * shaping.CELL - CENTRE_WORLD[1]
    return np.hypot(across_world, down_world), np.degrees(np.arctan2(down_world, across_world)) % 360.0


def measure_offset_degrees(bearings_degrees: np.ndarray, centre_degrees: float) -> np.ndarray:
    return np.abs((bearings_degrees - centre_degrees + HALF_TURN_DEGREES) % sites.FULL_TURN_DEGREES
                  - HALF_TURN_DEGREES)


def build_belt(mouths: tuple[tuple[float, float], ...],
               radii_world: tuple[float, float] = BELT_RADII_WORLD) -> np.ndarray:
    """Blocked cells: the belt round CENTRE_WORLD with the mouths cut through it."""
    radius_world, bearings_degrees = build_grid_offsets_world((SIDE_VERTICES, SIDE_VERTICES))
    is_mouth: np.ndarray = np.zeros(radius_world.shape, dtype=bool)
    for centre_degrees, width_world in mouths:
        half_degrees: float = math.degrees(width_world / 2 / playability.BASE_APPROACH_RADIUS_WORLD)
        is_mouth |= measure_offset_degrees(bearings_degrees, centre_degrees) <= half_degrees
    return (radius_world >= radii_world[0]) & (radius_world <= radii_world[1]) & ~is_mouth


def bearing_in_mouth_degrees(centre_degrees: float, width_world: float, offset_world: float) -> float:
    start_degrees: float = centre_degrees - math.degrees(width_world / 2 / playability.BASE_APPROACH_RADIUS_WORLD)
    return (start_degrees + math.degrees(offset_world / playability.BASE_APPROACH_RADIUS_WORLD)) % 360.0


def make_rule(count_range: tuple[int, int]) -> base_approaches.ApproachRule:
    return base_approaches.ApproachRule(count_range, ENDOR_NARROWEST_OPENING_WORLD, ENDOR_NARROW_SEPARATOR_WORLD,
                                        SEPARATOR_CLASS_STEEP, "test")


def close_arcs(crossable: np.ndarray, arcs: list[base_approaches.SeparatorArc]) -> np.ndarray:
    closed: np.ndarray = crossable.copy()
    for arc in arcs:
        closed &= ~base_approaches.build_arc_footprint(crossable.shape, CENTRE_WORLD, arc)
    return closed


def is_bearing_open(crossable: np.ndarray, bearing_degrees: float) -> bool:
    ring: np.ndarray = playability.sample_base_approach_ring(crossable, CENTRE_WORLD)
    return bool(ring[round(bearing_degrees / sites.FULL_TURN_DEGREES * ring.size) % ring.size])


def test_sliver_openings_do_not_count() -> None:
    crossable: np.ndarray = ~build_belt(THREE_OPENINGS_AND_TWO_SLIVERS)
    as_before: playability.BaseApproach = playability.measure_base_approach(crossable, 0, CENTRE_WORLD)
    measured: playability.BaseApproach = playability.measure_base_approach(crossable, 0, CENTRE_WORLD,
                                                                           ENDOR_SLIVER_MAX_WIDTH_WORLD)
    assert as_before.approach_count == len(THREE_OPENINGS_AND_TWO_SLIVERS)
    assert as_before.sliver_widths_world == ()
    assert measured.approach_count == 3
    assert len(measured.sliver_widths_world) == 2
    assert playability.measure_sliver_max_width_world(None) == ENDOR_SLIVER_MAX_WIDTH_WORLD
    judgement: playability.PlayabilityJudgement = playability.judge_playability(
        playability.PlayabilityMeasurement((measured,), (), None, {}, None, None, None, ()), None)
    [gate] = judgement.gates
    assert not gate.is_passing
    [warning] = judgement.warnings
    assert "sliver" in warning and "fit_base_approaches" in warning


def test_fit_closes_surplus_opening_without_exit() -> None:
    crossable: np.ndarray = ~build_belt(FOUR_OPENINGS)
    exits_degrees: tuple[float, ...] = tuple(bearing for bearing, _ in FOUR_OPENINGS[:3])
    ring: np.ndarray = playability.sample_base_approach_ring(crossable, CENTRE_WORLD)
    openings: list[base_approaches.RingOpening] = base_approaches.list_ring_openings(
        ring, exits_degrees, ENDOR_SLIVER_MAX_WIDTH_WORLD)
    arcs: list[base_approaches.SeparatorArc] = base_approaches.plan_closing_arcs(openings, make_rule((3, 3)))
    [arc] = arcs
    assert arc.reason == base_approaches.ARC_SURPLUS
    closed: np.ndarray = close_arcs(crossable, arcs)
    assert playability.measure_base_approach(closed, 0, CENTRE_WORLD,
                                             ENDOR_SLIVER_MAX_WIDTH_WORLD).approach_count == 3
    assert all(is_bearing_open(closed, bearing) for bearing in exits_degrees)
    assert not is_bearing_open(closed, FOUR_OPENINGS[3][0])


def make_belt_context(mouths: tuple[tuple[float, float], ...]) -> AgentContext:
    codes: np.ndarray = np.where(build_belt(mouths), paths.IMPASSABLE, 1).astype(np.uint32)
    document: MapDocument = gameplay_map([record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0))],
                                         size=SIDE_VERTICES, codes=codes, bounds=PLAYABLE_BOUNDS_WORLD)
    return AgentContext(document, None, provider_for(document))


def test_fit_tool_heaps_over_the_surplus_opening_in_one_undo_step() -> None:
    """Without a game the shipped fallbacks judge: at most 3 approaches, steep separators."""
    context: AgentContext = make_belt_context(FOUR_OPENINGS)
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    passability_before: np.ndarray = np.asarray(document.passability).copy()
    result: ToolResult = run_tool(context, "fit_base_approaches", {})
    [base] = result.data["bases"]
    assert base["before"]["count"] == len(FOUR_OPENINGS)
    assert base["after"]["count"] == playability.SHIPPED_BASE_APPROACH_COUNT_RANGE[1]
    assert [separator["reason"] for separator in base["separators"]] == [base_approaches.ARC_SURPLUS]
    assert base["separators"][0]["is_closed"]
    assert not np.array_equal(document.heights, heights_before)
    assert document.undo()
    assert np.array_equal(document.heights, heights_before)
    assert np.array_equal(np.asarray(document.passability), passability_before)


# both bases stood within 600 of the playable edge. Here the east bound runs 50 past the ring, so the
# 0-degree opening's separator (the narrowest, closed as surplus) would reach 70 beyond it; the belt ends at the bound
# so that opening still leads round into the open map.
EAST_BOUND_X_WORLD = 2250.0
NEAR_EDGE_BELT_RADII_WORLD: tuple[float, float] = (500.0, 650.0)
# Ring samples round the closed opening's centre to within a couple of degrees.
SEPARATOR_BEARING_TOLERANCE_DEGREES = 3.0


def make_belt_context_near_east_edge(mouths: tuple[tuple[float, float], ...]) -> AgentContext:
    codes: np.ndarray = np.where(build_belt(mouths, NEAR_EDGE_BELT_RADII_WORLD), paths.IMPASSABLE, 1).astype(np.uint32)
    bounds: tuple[tuple[float, float], tuple[float, float]] = (
        PLAYABLE_BOUNDS_WORLD[0], (EAST_BOUND_X_WORLD, PLAYABLE_BOUNDS_WORLD[1][1]))
    document: MapDocument = gameplay_map([record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0))],
                                         size=SIDE_VERTICES, codes=codes, bounds=bounds)
    return AgentContext(document, None, provider_for(document))


def test_fit_never_seats_a_separator_outside_the_playable_bounds() -> None:
    context: AgentContext = make_belt_context_near_east_edge(FOUR_OPENINGS)
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(context, "fit_base_approaches", {})
    [base] = result.data["bases"]
    assert base["before"]["count"] == len(FOUR_OPENINGS)
    assert base["after"]["count"] == playability.SHIPPED_BASE_APPROACH_COUNT_RANGE[1]
    [separator] = base["separators"]
    assert separator["is_closed"]
    assert measure_offset_degrees(np.array(separator["bearing_degrees"]), FOUR_OPENINGS[0][0]) \
        <= SEPARATOR_BEARING_TOLERANCE_DEGREES
    first_outside_column: int = math.ceil(EAST_BOUND_X_WORLD / shaping.CELL) + 1
    assert np.array_equal(document.heights[:, first_outside_column:], heights_before[:, first_outside_column:])


def test_fit_splits_opening_off_exit_midpoint() -> None:
    crossable: np.ndarray = ~build_belt(((0.0, WIDE_OPENING_WORLD),))
    exits_degrees: tuple[float, ...] = tuple(bearing_in_mouth_degrees(0.0, WIDE_OPENING_WORLD, offset)
                                             for offset in WIDE_OPENING_EXIT_OFFSETS_WORLD)
    ring: np.ndarray = playability.sample_base_approach_ring(crossable, CENTRE_WORLD)
    [opening] = base_approaches.list_ring_openings(ring, exits_degrees, ENDOR_SLIVER_MAX_WIDTH_WORLD)
    # The forest wedge rule tries only the exits' midpoint, which leaves one side under the narrowest opening.
    assert tools_forest.list_wedge_placements(opening.start_sample, opening.length_samples, ring.size, exits_degrees,
                                              tools_forest.ENDOR_SEPARATORS) == []
    arc: base_approaches.SeparatorArc | None = base_approaches.plan_split_arc([opening], make_rule((2, 3)))
    assert arc is not None and arc.reason == base_approaches.ARC_SPLIT
    split: np.ndarray = close_arcs(crossable, [arc])
    measured: playability.BaseApproach = playability.measure_base_approach(split, 0, CENTRE_WORLD,
                                                                           ENDOR_SLIVER_MAX_WIDTH_WORLD)
    assert measured.approach_count == 2
    assert min(measured.opening_widths_world) >= ENDOR_NARROWEST_OPENING_WORLD - opening.sample_world
    assert all(is_bearing_open(split, bearing) for bearing in exits_degrees)


def build_sealed_compartment() -> np.ndarray:
    """THREE_MOUTHS' belt, and walls closing the ground beyond the 240-degree mouth into a compartment."""
    radius_world, bearings_degrees = build_grid_offsets_world((SIDE_VERTICES, SIDE_VERTICES))
    blocked: np.ndarray = build_belt(THREE_MOUTHS)
    in_span: np.ndarray = (measure_offset_degrees(bearings_degrees, COMPARTMENT_BEARING_DEGREES)
                           <= COMPARTMENT_HALF_SPAN_DEGREES)
    outer_wall: np.ndarray = (in_span & (radius_world >= COMPARTMENT_OUTER_RADIUS_WORLD)
                              & (radius_world <= COMPARTMENT_OUTER_RADIUS_WORLD + COMPARTMENT_WALL_WORLD))
    blocked |= outer_wall
    for side in (-1.0, 1.0):
        wall_radians: float = math.radians(COMPARTMENT_BEARING_DEGREES + side * COMPARTMENT_HALF_SPAN_DEGREES)
        rows, columns = np.indices(blocked.shape)
        across_world: np.ndarray = columns * shaping.CELL - CENTRE_WORLD[0]
        down_world: np.ndarray = rows * shaping.CELL - CENTRE_WORLD[1]
        along_world: np.ndarray = across_world * math.cos(wall_radians) + down_world * math.sin(wall_radians)
        off_world: np.ndarray = np.abs(down_world * math.cos(wall_radians) - across_world * math.sin(wall_radians))
        blocked |= ((off_world <= COMPARTMENT_WALL_WORLD / 2) & (along_world >= BELT_RADII_WORLD[0])
                    & (along_world <= COMPARTMENT_OUTER_RADIUS_WORLD + COMPARTMENT_WALL_WORLD))
    return ~blocked


def test_sealed_compartment_reported_with_seal() -> None:
    """The flat pocket beyond the 240-degree mouth joins the map only through the base disc (an earlier desert test base 1's
    south-east pocket): reported as cut off with its centre and seal, never counted as an approach."""
    crossable: np.ndarray = build_sealed_compartment()
    [sealed] = base_approaches.find_sealed_openings(crossable, CENTRE_WORLD)
    assert measure_offset_degrees(np.array(sealed.bearing_degrees), COMPARTMENT_BEARING_DEGREES) \
        <= SEAL_BEARING_TOLERANCE_DEGREES
    centre_offset_world: np.ndarray = np.subtract(sealed.compartment_centre_world, CENTRE_WORLD)
    centre_bearing_degrees: float = math.degrees(math.atan2(centre_offset_world[1], centre_offset_world[0])) % 360.0
    assert measure_offset_degrees(np.array(centre_bearing_degrees), COMPARTMENT_BEARING_DEGREES) \
        <= SEAL_BEARING_TOLERANCE_DEGREES
    assert BELT_RADII_WORLD[0] < math.hypot(*centre_offset_world) < COMPARTMENT_OUTER_RADIUS_WORLD
    assert sealed.compartment_hectares >= base_approaches.MIN_SEALED_COMPARTMENT_HECTARES
    assert sealed.seal_width_world <= MAX_SEAL_WIDTH_WORLD
    bank_col, bank_row = (round(value / shaping.CELL) for value in sealed.crossing_bank_world)
    open_col, open_row = (round(value / shaping.CELL) for value in sealed.open_bank_world)
    assert crossable[bank_row, bank_col] and crossable[open_row, open_col]
    radius_world, _ = build_grid_offsets_world(crossable.shape)
    assert radius_world[bank_row, bank_col] > BELT_RADII_WORLD[1] - shaping.CELL
    assert playability.measure_base_approach(crossable, 0, CENTRE_WORLD).approach_count == len(THREE_MOUTHS) - 1


def test_river_edit_reports_the_approach_count_it_changed(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """A river across a mouth beyond the ring seals it: carve_path says so at the call (an earlier run river took base 0's
    third approach and nothing reported it until playability_report). With no bridge over it yet, the warning names
    the base as unbridged and sends the agent to place_bridge, not a count to fit."""
    # The River track needs a map with a tracks leaf, so the belt is written onto path_map's plane.
    document: MapDocument = path_map(tmp_path, SIDE_VERTICES,
                                     objects=(record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0)),))
    plane_type: np.dtype = np.asarray(document.passability).dtype
    codes: np.ndarray = np.where(build_belt(THREE_MOUTHS), paths.IMPASSABLE, 1).astype(plane_type)
    full: tuple[slice, slice] = (slice(0, SIDE_VERTICES), slice(0, SIDE_VERTICES))
    document._apply_plane("passability", *full, codes, label="Belt")
    # path_map has no water or planet fields, so a wet River could not set its table; a dry-bed River (as on arid
    # planets) carves a graded bed through the same approach guard.
    monkeypatch.setattr(tools_terrain, "_read_river_track_texture", lambda document: None)
    context: AgentContext = AgentContext(document, None, provider_for(document))
    bearings_radians: np.ndarray = np.radians(np.linspace(-RIVER_HALF_SPAN_DEGREES, RIVER_HALF_SPAN_DEGREES,
                                                          RIVER_POINT_COUNT))
    points: list[list[float]] = [[CENTRE_WORLD[0] + RIVER_RADIUS_WORLD * math.cos(bearing),
                                  CENTRE_WORLD[1] + RIVER_RADIUS_WORLD * math.sin(bearing)]
                                 for bearing in bearings_radians]
    result: ToolResult = run_tool(context, "carve_path", {"points": points, "recipe": "River", "texture_slot": 0,
                                                          "width": RIVER_WIDTH_WORLD, "meander": 0.0})
    warnings: list[str] = result.data.get("warnings", [])
    assert any("unbridged, so base(s) 0 read" in warning and "place_bridge" in warning for warning in warnings), \
        warnings
    assert not any("->" in warning for warning in warnings), warnings


# A stored lane along y = LANE_Y_WORLD, and separator ridges suggested on it and well off it.
LANE_Y_WORLD = 1600.0
LANE_END_X_WORLD = 3200.0
RIDGE_WIDTH_WORLD = 200.0
RIDGE_XS_WORLD: tuple[int, ...] = (800, 1600, 2400)
RIDGE_OFF_LANE_Y_WORLD = 2600


def test_apply_layout_drops_a_separator_suggestion_inside_stored_corridors() -> None:
    """the suggested lane separator lay inside the two lanes' own carved corridors."""
    document: MapDocument = gameplay_map(size=SIDE_VERTICES, bounds=PLAYABLE_BOUNDS_WORLD)
    lane: paths.StoredPath = paths.StoredPath("Path 1", ((0.0, LANE_Y_WORLD), (LANE_END_X_WORLD, LANE_Y_WORLD)),
                                              paths.PRESETS["Dirt road"])
    document.set_sidecar(replace(document.sidecar, paths=(lane,)), label="Lane")
    on_lane: list[list[int]] = [[x, round(LANE_Y_WORLD)] for x in RIDGE_XS_WORLD]
    off_lane: list[list[int]] = [[x, RIDGE_OFF_LANE_Y_WORLD] for x in RIDGE_XS_WORLD]
    choke: dict[str, object] = {"tool": "shape_landform", "reason": "choke flank on lane 0", "arguments": {}}
    ridges: list[dict[str, object]] = [
        {"tool": "shape_landform", "reason": f"{tools_layout.SEPARATE_LANES_REASON} [0, 1]",
         "arguments": {"kind": "ridges", "points": points, "width": RIDGE_WIDTH_WORLD}}
        for points in (on_lane, off_lane)]
    kept: dict[str, object] = tools_layout.drop_separator_suggestions_in_corridors(
        document, {"suggested_landforms": [*ridges, choke]})
    assert kept["suggested_landforms"] == [ridges[1], choke]


# a whole-map smooth_relief flattened fit's own separator and took base 1 from 2 to 4 approaches,
# and nothing said so at the call. These blend and feature scale flatten a separator heap that is not held.
FLATTENING_SMOOTH_ARGUMENTS: dict[str, float] = {"blend": 1.0, "feature_scale": 1000.0}


def fit_four_openings_to_three() -> tuple[AgentContext, np.ndarray]:
    """The belt with FOUR_OPENINGS fitted to the shipped 3, and the cells the separator heap raised."""
    context: AgentContext = make_belt_context(FOUR_OPENINGS)
    heights_before: np.ndarray = context.document.heights.copy()
    run_tool(context, "fit_base_approaches", {})
    return context, context.document.heights != heights_before


def test_smooth_relief_keeps_fitted_separator() -> None:
    context, raised = fit_four_openings_to_three()
    document: MapDocument = context.document
    assert tools_terrain.read_fitted_separator_cells(document)[raised].all()
    separator_heights: np.ndarray = document.heights[raised].copy()
    result: ToolResult = run_tool(context, "smooth_relief", FLATTENING_SMOOTH_ARGUMENTS)
    assert np.array_equal(document.heights[raised], separator_heights)
    assert playability.read_team_approaches(document, context.provider)[0].approach_count == \
        playability.SHIPPED_BASE_APPROACH_COUNT_RANGE[1]
    assert not any("approaches" in warning for warning in result.data.get("warnings", []))


def test_smooth_relief_reports_approach_change() -> None:
    """A separator heap with no record is flattened, and the call says so."""
    context, _ = fit_four_openings_to_three()
    document: MapDocument = context.document
    unrecorded: tuple[tuple[str, str], ...] = tuple(
        (key, value) for key, value in document.sidecar.extra if key != tools_terrain.FITTED_SEPARATORS_SIDECAR_KEY)
    document.set_sidecar(replace(document.sidecar, extra=unrecorded), label="Forget separators")
    result: ToolResult = run_tool(context, "smooth_relief", FLATTENING_SMOOTH_ARGUMENTS)
    warnings: list[str] = result.data.get("warnings", [])
    assert any(f"approaches {len(FOUR_OPENINGS) - 1} -> {len(FOUR_OPENINGS)}" in warning for warning in warnings), \
        warnings


def test_count_message_names_fit_base_approaches() -> None:
    crossable: np.ndarray = ~build_belt(FOUR_OPENINGS)
    measured: playability.BaseApproach = playability.measure_base_approach(crossable, 0, CENTRE_WORLD,
                                                                           ENDOR_SLIVER_MAX_WIDTH_WORLD)
    judgement: playability.PlayabilityJudgement = playability.judge_playability(
        playability.PlayabilityMeasurement((measured,), (), None, {}, None, None, None, ()), None)
    [warning] = judgement.warnings
    assert f"{len(FOUR_OPENINGS)} approaches" in warning and "fit_base_approaches" in warning


SLIVER_WIDTH_WORLD = 100.0


def make_sliver_opening(bearing_degrees: float, exits_degrees: tuple[float, ...]) -> base_approaches.RingOpening:
    """A SLIVER_WIDTH_WORLD run of a 360-sample ring centred on the bearing, with the exit roads it holds."""
    sample_count: int = round(sites.FULL_TURN_DEGREES)
    sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / sample_count
    length: int = round(SLIVER_WIDTH_WORLD / sample_world)
    start: int = round(bearing_degrees - length / 2)
    offsets: tuple[float, ...] = tuple(float(bearing - start) for bearing in exits_degrees)
    return base_approaches.RingOpening(start, length, sample_count, offsets, True)


def test_sliver_warning_names_its_cause() -> None:
    """an earlier run base 0's sliver was said to hold a stored exit road; none crossed it (its separator met the playable
    edge). Each sliver now names its own cause."""
    road_bearing_degrees: float = 40.0
    edge_bearing_degrees: float = 150.0
    held_bearing_degrees: float = 260.0
    openings: tuple[base_approaches.RingOpening, ...] = (
        make_sliver_opening(road_bearing_degrees, (road_bearing_degrees,)),
        make_sliver_opening(edge_bearing_degrees, ()), make_sliver_opening(held_bearing_degrees, ()))
    placed: tuple[base_approaches.PlacedArc, ...] = tuple(
        base_approaches.PlacedArc(base_approaches.SeparatorArc(math.radians(bearing), SLIVER_WIDTH_WORLD * 2,
                                                               base_approaches.ARC_SLIVER), False, seat)
        for bearing, seat in ((edge_bearing_degrees, base_approaches.SEAT_CLIPPED),
                              (held_bearing_degrees, base_approaches.SEAT_FULL)))
    counted_widths_world: tuple[float, ...] = (ENDOR_NARROWEST_OPENING_WORLD,) * 3
    after: playability.BaseApproach = playability.BaseApproach(
        team=0, approach_count=len(counted_widths_world), approach_ring_open_share=0.5,
        opening_widths_world=counted_widths_world, sliver_widths_world=(SLIVER_WIDTH_WORLD,) * len(openings))
    fit: base_approaches.BaseFit = base_approaches.BaseFit(0, (road_bearing_degrees,), after, after, placed, (),
                                                           openings)
    warnings: list[str] = base_approaches.list_fit_warnings(fit, make_rule((3, 3)))
    sliver_warnings: list[str] = [warning for warning in warnings if "sliver opening" in warning]
    assert len(sliver_warnings) == len(openings), warnings
    road, edge, held = sliver_warnings
    assert f"bearing {road_bearing_degrees:.0f}" in road and "exit road" in road
    assert f"bearing {edge_bearing_degrees:.0f}" in edge and "playable bounds" in edge and "exit road" not in edge
    assert f"bearing {held_bearing_degrees:.0f}" in held and "held ground" in held and "exit road" not in held


# fit could only close and split, so a base under the range with no opening wide enough to split
# stayed short. These rings have two 500-wide mouths and closed
# runs about 1,385 wide; the reference wants three approaches.
OPPOSED_MOUTH_WIDTH_WORLD = 500.0
# A heap of the belt peaks at this height over its middle radius and falls at HEAP_BELT_FLANK_DEGREES to its edges.
HEAP_BELT_PEAK_WORLD = 150.0
HEAP_BELT_FLANK_DEGREES = 45.0
# The lower heap of test_fit_opening_leads_to_open_map stands at this share of the peak (38 degree flanks, still Steep).
LOW_HEAP_RATIO = 0.7
CUT_BEARING_TOLERANCE_DEGREES = 10.0
# test_count_message_names_blockers: rock within this many degrees of bearing 0, woods round the rest of the belt.
ROCK_HALF_SPAN_DEGREES = 75.0


def build_heap_belt_heights(height_scale: float, low_bearings: tuple[float, float] | None) -> np.ndarray:
    """Stored heights of a heap ring over BELT_RADII_WORLD; heaps between low_bearings (degrees, counter-clockwise)
    stand at LOW_HEAP_RATIO of the peak."""
    radius_world, bearings_degrees = build_grid_offsets_world((SIDE_VERTICES, SIDE_VERTICES))
    middle_world: float = sum(BELT_RADII_WORLD) / 2
    rise_world: np.ndarray = HEAP_BELT_PEAK_WORLD - np.abs(radius_world - middle_world) * math.tan(
        math.radians(HEAP_BELT_FLANK_DEGREES))
    heights_world: np.ndarray = np.clip(rise_world, 0.0, None)
    if low_bearings is not None:
        is_low: np.ndarray = (bearings_degrees >= low_bearings[0]) & (bearings_degrees < low_bearings[1])
        heights_world = np.where(is_low, heights_world * LOW_HEAP_RATIO, heights_world)
    return np.rint(heights_world / height_scale).astype(np.int16)


def make_heap_and_forest_context(mouths: tuple[tuple[float, float], ...], heap_half: tuple[float, float],
                                 forest_half: tuple[float, float] | None, walls: np.ndarray | None = None,
                                 low_bearings: tuple[float, float] | None = None) -> AgentContext:
    """A belt round the base: heaps (heights with slope-rule codes) on bearings in heap_half, InfantryOnly woods on
    flat ground in forest_half (centre +- half span), the mouths cut through both, and IMPASSABLE walls."""
    _, bearings_degrees = build_grid_offsets_world((SIDE_VERTICES, SIDE_VERTICES))
    belt: np.ndarray = build_belt(mouths)
    is_heap_half: np.ndarray = (bearings_degrees >= heap_half[0]) & (bearings_degrees < heap_half[1])
    height_scale: float = gameplay_map(size=SIDE_VERTICES, bounds=PLAYABLE_BOUNDS_WORLD).height_scale
    heap_heights: np.ndarray = build_heap_belt_heights(height_scale, low_bearings)
    heights: np.ndarray = np.where(belt & is_heap_half, heap_heights, 0).astype(np.int16)
    codes: np.ndarray = slope_rule.reset_slope_codes(np.ones(heights.shape, dtype=np.uint32), heights).astype(np.uint32)
    if forest_half is not None:
        is_forest_half: np.ndarray = (measure_offset_degrees(bearings_degrees, sum(forest_half) / 2)
                                      < (forest_half[1] - forest_half[0]) / 2)
        codes = np.where(belt & is_forest_half, forest_ground.INFANTRY_ONLY_CODE, codes).astype(np.uint32)
    if walls is not None:
        codes = np.where(walls, paths.IMPASSABLE, codes).astype(np.uint32)
    document: MapDocument = gameplay_map([record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0))],
                                         size=SIDE_VERTICES, codes=codes, heights=heights,
                                         bounds=PLAYABLE_BOUNDS_WORLD)
    return AgentContext(document, None, provider_for(document))


def run_fit_for_three(context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """fit_base_approaches against a reference whose bases all have three approaches."""
    monkeypatch.setattr(base_approaches, "read_approach_rule", lambda context: make_rule((3, 3)))
    result: ToolResult = run_tool(context, "fit_base_approaches", {})
    [base] = result.data["bases"]
    return base


def read_ring_code(document: MapDocument, bearing_degrees: float) -> int:
    bearing_radians: float = math.radians(bearing_degrees)
    column: int = round((CENTRE_WORLD[0] + playability.BASE_APPROACH_RADIUS_WORLD * math.cos(bearing_radians))
                        / shaping.CELL)
    row: int = round((CENTRE_WORLD[1] + playability.BASE_APPROACH_RADIUS_WORLD * math.sin(bearing_radians))
                     / shaping.CELL)
    return int(np.asarray(document.passability)[row, column])


def test_fit_opens_gap_when_no_opening_can_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """Woods close the eastern run, heaps the western: the gap goes through the woods (forest ground before heaps),
    leaves the heights alone and brings the base to the reference's three."""
    mouths: tuple[tuple[float, float], ...] = ((90.0, OPPOSED_MOUTH_WIDTH_WORLD), (270.0, OPPOSED_MOUTH_WIDTH_WORLD))
    context: AgentContext = make_heap_and_forest_context(mouths, heap_half=(90.0, 270.0), forest_half=(-90.0, 90.0))
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    assert read_ring_code(document, 0.0) == forest_ground.INFANTRY_ONLY_CODE
    base: dict[str, object] = run_fit_for_three(context, monkeypatch)
    assert base["before"]["count"] == len(mouths)
    assert base["after"]["count"] == 3
    [cut] = base["opening_cuts"]
    assert cut["is_open"] and cut["through"] == playability.BLOCKER_FOREST
    assert measure_offset_degrees(np.array(cut["bearing_degrees"]), 0.0) <= CUT_BEARING_TOLERANCE_DEGREES
    assert read_ring_code(document, 0.0) == slope_rule.CLEAR
    assert np.array_equal(document.heights, heights_before)
    assert min(base["after"]["opening_widths_world"]) >= ENDOR_SLIVER_MAX_WIDTH_WORLD
    assert document.undo()
    assert read_ring_code(document, 0.0) == forest_ground.INFANTRY_ONLY_CODE


def build_compartment_walls(bearing_degrees: float) -> np.ndarray:
    """IMPASSABLE walls along bearing +- COMPARTMENT_HALF_SPAN_DEGREES and across the outer arc, from the belt out:
    the ground beyond that stretch of the belt is a compartment cut off from the open map."""
    radius_world, bearings_degrees = build_grid_offsets_world((SIDE_VERTICES, SIDE_VERTICES))
    in_span: np.ndarray = measure_offset_degrees(bearings_degrees, bearing_degrees) <= COMPARTMENT_HALF_SPAN_DEGREES
    walls: np.ndarray = (in_span & (radius_world >= COMPARTMENT_OUTER_RADIUS_WORLD)
                         & (radius_world <= COMPARTMENT_OUTER_RADIUS_WORLD + COMPARTMENT_WALL_WORLD))
    rows, columns = np.indices(walls.shape)
    across_world: np.ndarray = columns * shaping.CELL - CENTRE_WORLD[0]
    down_world: np.ndarray = rows * shaping.CELL - CENTRE_WORLD[1]
    for side in (-1.0, 1.0):
        wall_radians: float = math.radians(bearing_degrees + side * COMPARTMENT_HALF_SPAN_DEGREES)
        along_world: np.ndarray = across_world * math.cos(wall_radians) + down_world * math.sin(wall_radians)
        off_world: np.ndarray = np.abs(down_world * math.cos(wall_radians) - across_world * math.sin(wall_radians))
        walls |= ((off_world <= COMPARTMENT_WALL_WORLD / 2) & (along_world >= BELT_RADII_WORLD[0])
                  & (along_world <= COMPARTMENT_OUTER_RADIUS_WORLD + COMPARTMENT_WALL_WORLD))
    return walls


def test_fit_opening_leads_to_open_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """Heaps close both runs; the southern one (bearing 270) is lower but leads into a walled compartment, so the gap
    is graded through the higher northern heap, whose far side is the open map."""
    mouths: tuple[tuple[float, float], ...] = ((0.0, OPPOSED_MOUTH_WIDTH_WORLD), (180.0, OPPOSED_MOUTH_WIDTH_WORLD))
    context: AgentContext = make_heap_and_forest_context(mouths, heap_half=(0.0, sites.FULL_TURN_DEGREES),
                                                         forest_half=None, walls=build_compartment_walls(270.0),
                                                         low_bearings=(180.0, sites.FULL_TURN_DEGREES))
    document: MapDocument = context.document
    assert read_ring_code(document, 90.0) == slope_rule.STEEP
    heights_before: np.ndarray = document.heights.copy()
    base: dict[str, object] = run_fit_for_three(context, monkeypatch)
    assert base["before"]["count"] == len(mouths)
    assert base["after"]["count"] == 3
    [cut] = base["opening_cuts"]
    assert cut["is_open"] and cut["through"] == playability.BLOCKER_HEAP
    assert measure_offset_degrees(np.array(cut["bearing_degrees"]), 90.0) <= CUT_BEARING_TOLERANCE_DEGREES
    crossable: np.ndarray = tools_sites_pockets.build_approach_crossable(document, context.provider)
    probe: playability.RingProbe = playability.probe_base_approach_ring(crossable, CENTRE_WORLD)
    gap_sample: int = round(cut["bearing_degrees"] / sites.FULL_TURN_DEGREES * probe.first_region.size)
    assert probe.first_region[gap_sample] == probe.open_region
    _, bearings_degrees = build_grid_offsets_world(document.heights.shape)
    southern_half: np.ndarray = bearings_degrees >= 180.0
    assert np.array_equal(document.heights[southern_half], heights_before[southern_half])


def test_relief_backing_count_uses_sliver_width() -> None:
    """the relief's report counted a 180-wide sliver as a third approach that playability_report never
    counted. Relief seating counts with the guard's sliver width and misses a ring less open than the reference's."""
    context: AgentContext = make_belt_context(THREE_OPENINGS_AND_TWO_SLIVERS)
    site: base_backing.TeamBaseSite = base_backing.TeamBaseSite(0, relief_generator.BaseSite(
        CENTRE_WORLD[1] / shaping.CELL, CENTRE_WORLD[0] / shaping.CELL, 0.0))
    separation: base_separators.BaseSeparation = base_separators.SHIPPED_BASE_SEPARATION
    assert separation.sliver_max_width_world == ENDOR_SLIVER_MAX_WIDTH_WORLD
    [report] = base_backing.measure_base_backing(context, (site,), (), (), (),
                                                 sliver_max_width_world=separation.sliver_max_width_world)
    assert report["approach_count"] == 3
    crossable: np.ndarray = base_backing.build_vehicle_crossable(context)
    [measured] = base_separators.measure_approaches(crossable, (site,), separation.sliver_max_width_world)
    assert measured.approach_count == 3
    assert base_separators.count_separation_misses((measured,), (3, 3), separation) == 0
    closed: playability.BaseApproach = replace(
        measured, approach_ring_open_share=separation.min_ring_open_share_ratio / 2)
    assert base_separators.count_separation_misses((closed,), (3, 3), separation) == 1
    assert base_separators.adjust_heap_counts({0: 2}, (closed,), (3, 3), separation) == {0: 1}


def test_count_message_names_blockers() -> None:
    """the count message named no cause. Each closed run now names what blocks it: heap rock, woods, the
    playable bounds."""
    _, bearings_degrees = build_grid_offsets_world((SIDE_VERTICES, SIDE_VERTICES))
    belt: np.ndarray = build_belt(((0.0, OPPOSED_MOUTH_WIDTH_WORLD), (120.0, OPPOSED_MOUTH_WIDTH_WORLD)))
    is_rock: np.ndarray = measure_offset_degrees(bearings_degrees, 0.0) < ROCK_HALF_SPAN_DEGREES
    codes: np.ndarray = np.where(belt, np.where(is_rock, slope_rule.STEEP, forest_ground.INFANTRY_ONLY_CODE),
                                 slope_rule.CLEAR).astype(np.uint32)
    # The west bound stands inside the ring, so the ring round bearing 180 lies outside the playable bounds.
    west_bound_x_world: float = CENTRE_WORLD[0] - playability.BASE_APPROACH_RADIUS_WORLD / 2
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((west_bound_x_world, PLAYABLE_BOUNDS_WORLD[0][1]),
                                                               PLAYABLE_BOUNDS_WORLD[1])
    document: MapDocument = gameplay_map([record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0))],
                                         size=SIDE_VERTICES, codes=codes, bounds=bounds)
    measured: playability.PlayabilityMeasurement = playability.measure_playability(
        document, provider_for(document), ENDOR_SLIVER_MAX_WIDTH_WORLD)
    [base] = measured.bases
    assert base.approach_count == 2
    three_approaches: playability.PlayabilityMeasurement = replace(
        measured, bases=(playability.BaseApproach(0, 3, 0.5),))
    judgement: playability.PlayabilityJudgement = playability.judge_playability(measured, three_approaches)
    [warning] = [warning for warning in judgement.warnings if "approaches" in warning]
    for blocker in (playability.BLOCKER_HEAP, playability.BLOCKER_FOREST, playability.BLOCKER_BOUNDS):
        assert blocker in warning, warning
    assert "fit_base_approaches" in warning


# base 1 stood at 2 approaches from relief on; its 1,203-wide opening could split only round one
# bearing, where the exit of a stored but never applied plan crossed. Here a 1,300 mouth splits only near its centre
# (bearing 0, where the exit road runs) and a 500 mouth stands opposite; the reference wants three.
SPLITTABLE_MOUTHS: tuple[tuple[float, float], ...] = ((0.0, WIDE_OPENING_WORLD), (180.0, OPPOSED_MOUTH_WIDTH_WORLD))
EXIT_ROAD_LENGTH_WORLD = 1500.0
EXIT_ROAD_NAME = "Path 1"


def build_exit_road_points() -> tuple[tuple[float, float], ...]:
    """A straight road from the base east through the wide mouth's centre."""
    return (CENTRE_WORLD, (CENTRE_WORLD[0] + EXIT_ROAD_LENGTH_WORLD, CENTRE_WORLD[1]))


def run_relief_without_seated_heaps(context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> ToolResult:
    """shape_reference_relief against a three-approach reference, with no seated separator heaps and no massif
    height (strength 0), so the belt's mouths stand as built and only the split pass changes the ring."""
    monkeypatch.setattr(base_approaches, "read_approach_rule", lambda context: make_rule((3, 3)))
    monkeypatch.setattr(base_separators, "list_starting_heap_counts",
                        lambda sites, separation, approach_range: {site.team: 0 for site in sites})
    return run_tool(context, "shape_reference_relief", {"family": "temperate", "seed": 0, "strength_ratio": 0.0})


def test_relief_splits_wide_opening_for_short_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """shape_reference_relief ends with fit's split pass for a base its seating left short (base 1 kept 2
    approaches to the end; the same split right after relief gave 3). Relief and split are one undo step."""
    context: AgentContext = make_belt_context(SPLITTABLE_MOUTHS)
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    assert playability.read_team_approaches(document, context.provider)[0].approach_count == 2
    result: ToolResult = run_relief_without_seated_heaps(context, monkeypatch)
    [split] = result.data["base_splits"]
    assert split["before"]["count"] == 2 and split["after"]["count"] == 3, split
    assert [separator["reason"] for separator in split["separators"]] == [base_approaches.ARC_SPLIT]
    assert not any("approaches against" in warning for warning in result.data.get("warnings", []))
    assert document.undo()
    assert np.array_equal(document.heights, heights_before)


def test_relief_warns_when_split_leaves_base_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """One 1,300 mouth splits once, to two of the reference's three: the relief says so and why."""
    context: AgentContext = make_belt_context(((0.0, WIDE_OPENING_WORLD),))
    result: ToolResult = run_relief_without_seated_heaps(context, monkeypatch)
    [split] = result.data["base_splits"]
    assert split["before"]["count"] == 1 and split["after"]["count"] == 2, split
    assert any("Base 0 has 2 approaches against" in warning for warning in result.data["warnings"])


def test_fit_ignores_unapplied_plan_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stored plan's exit no carved road follows does not block a split, and fit calls the plan stale."""
    context: AgentContext = make_belt_context(SPLITTABLE_MOUTHS)
    unapplied_route: SimpleNamespace = SimpleNamespace(points=build_exit_road_points())
    context.document._agent_layout_plan = SimpleNamespace(plan=SimpleNamespace(routes=(unapplied_route,)))
    monkeypatch.setattr(base_approaches, "read_approach_rule", lambda context: make_rule((3, 3)))
    result: ToolResult = run_tool(context, "fit_base_approaches", {})
    [base] = result.data["bases"]
    assert base["before"]["count"] == 2 and base["after"]["count"] == 3, base
    assert base["exit_bearings_degrees"] == []
    assert base["unapplied_plan_exit_bearings_degrees"] == [0]
    assert any("stale" in warning and "plan_layout" in warning for warning in result.data["warnings"])


def test_count_message_names_exit_blocking_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """'no opening was wide enough to split' when the opening was wide enough and an exit road blocked it."""
    context: AgentContext = make_belt_context(SPLITTABLE_MOUTHS)
    road: paths.StoredPath = paths.StoredPath(EXIT_ROAD_NAME, build_exit_road_points(), paths.PRESETS["Dirt road"])
    context.document.set_sidecar(replace(context.document.sidecar, paths=(road,)), label="Exit road")
    monkeypatch.setattr(base_approaches, "read_approach_rule", lambda context: make_rule((3, 3)))
    result: ToolResult = run_tool(context, "fit_base_approaches", {})
    [base] = result.data["bases"]
    assert base["after"]["count"] == 2
    [warning] = [warning for warning in result.data["warnings"] if "approaches against" in warning]
    assert "no opening was wide enough" not in warning, warning
    assert f"exit road {EXIT_ROAD_NAME} at bearing 0" in warning, warning
