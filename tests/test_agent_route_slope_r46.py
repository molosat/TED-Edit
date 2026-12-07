"""crossing legs stay on the deck axis, apply_layout replaces its own stored paths,
the route-slope gate skips decks and names the path, position and cause, and spur destinations keep off channel lips.
Synthetic maps; the gate tests need the format kernel for the slope rule."""
from __future__ import annotations

from dataclasses import replace
import re

import numpy as np
import pytest

from gameplay_helpers import gameplay_map, provider_for, record
from tededit import paths, shaping, slope_map
from tededit.agent.authoring import layout_planner as planner
from tededit.agent import AgentContext, ToolResult, playability, river_crossings, run_tool, tools_layout
from tededit.document import MapDocument
from tededit.agent.authoring.route_profile import PLACE_POCKET, PLACE_RIM_EXIT
from test_agent_routes_layer import ENDOR_PURPOSE
from test_layout_separate_crossings import make_request, make_river

QUARTER_RATIO = 0.25
# a 1,575-unit foot-to-foot leg over a 161-wide deck, entered and left at an angle.
R46_DECK_WIDTH_WORLD = 161.0
R46_FOOT_START_WORLD = (1010.0, 1351.0)
R46_FOOT_END_WORLD = (2528.0, 931.0)
R46_APPROACH_OFFSET_WORLD = 400.0

SIDE_VERTICES = 101
FULL_BOUNDS_WORLD = ((20.0, 20.0), (1980.0, 1980.0))
LEFT_BASE_WORLD = (500.0, 1000.0)
RIGHT_BASE_WORLD = (1500.0, 1000.0)
# Height counts are about 0.05 world units, so 200 counts per 20-unit cell climbs about 26 degrees.
RAMP_RISE_PER_CELL_HEIGHT_COUNTS = 200
RAMP_START_COLUMN = 86
ROUTE_ROW_WORLD = 1000.0
ROUTE_START_X_WORLD = 200.0
ROUTE_END_X_WORLD = 1760.0
RIVER_X_WORLD = 1900.0
ROUTE_NAME = "Spur"
RIVER_TOP_Y_WORLD = 100.0
# A river another tool stored, left of the layout paths.
OTHER_RIVER_X_WORLD = 100.0
RIVER_BOTTOM_Y_WORLD = 1900.0
SPACING_TOLERANCE_WORLD = 1e-6
# A lip band across the river test map's northern rim, with one session pocket on it and one well clear of it.
LIP_ROWS = slice(0, 40)
ON_LIP_POCKET_WORLD = (1200.0, 400.0)
OFF_LIP_POCKET_WORLD = (1200.0, 2000.0)


def _measure_leg_offsets_world(curve: np.ndarray, crossing: planner.Crossing) -> np.ndarray:
    """|across| of the crossing's axis at every curve sample between the samples nearest its two feet."""
    start: np.ndarray = np.asarray(crossing.start)
    along_unit: np.ndarray = np.subtract(crossing.end, crossing.start)
    along_unit /= np.linalg.norm(along_unit)
    nearest_feet: list[int] = [int(np.argmin(np.hypot(*(curve - foot).T))) for foot in (crossing.start, crossing.end)]
    leg: np.ndarray = curve[min(nearest_feet):max(nearest_feet) + 1]
    return np.abs((leg - start) @ np.array((-along_unit[1], along_unit[0])))


def test_densified_crossing_leg_stays_on_the_deck_axis() -> None:
    crossing: planner.Crossing = planner.Crossing(4, R46_FOOT_START_WORLD, R46_FOOT_END_WORLD, R46_DECK_WIDTH_WORLD)
    before: planner.Point = (R46_FOOT_START_WORLD[0], R46_FOOT_START_WORLD[1] + R46_APPROACH_OFFSET_WORLD)
    after: planner.Point = (R46_FOOT_END_WORLD[0] + R46_APPROACH_OFFSET_WORLD, R46_FOOT_END_WORLD[1])
    limit_world: float = R46_DECK_WIDTH_WORLD * QUARTER_RATIO
    two_point_curve: np.ndarray = paths.curve_of((before, R46_FOOT_START_WORLD, R46_FOOT_END_WORLD, after))[0]
    assert _measure_leg_offsets_world(two_point_curve, crossing).max() > limit_world
    leg: tuple[planner.Point, ...] = planner.lay_along_crossing(R46_FOOT_START_WORLD, R46_FOOT_END_WORLD, crossing)
    spacing_world: float = float(max(np.hypot(*np.diff(np.asarray(leg), axis=0).T)))
    assert spacing_world <= planner.CROSSING_LEG_MAX_SPACING_WORLD + SPACING_TOLERANCE_WORLD
    densified_curve: np.ndarray = paths.curve_of((before, *leg, after))[0]
    assert _measure_leg_offsets_world(densified_curve, crossing).max() < limit_world


@pytest.mark.parametrize('has_web', (False, True))
def test_planned_bridge_legs_stay_within_a_quarter_deck_width(has_web: bool) -> None:
    plan: planner.LayoutPlan = planner.plan_layout(make_river(), make_request(0, has_web=has_web))
    assert plan.crossings
    for route_crossing in plan.crossings:
        crossing: planner.Crossing = route_crossing.crossing
        curve: np.ndarray = paths.curve_of(plan.routes[route_crossing.route_index].points)[0]
        assert _measure_leg_offsets_world(curve, crossing).max() < crossing.width_world * QUARTER_RATIO


def _blank_document() -> MapDocument:
    return gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD)


def test_a_second_layout_store_replaces_the_first_and_keeps_other_paths() -> None:
    document: MapDocument = _blank_document()
    river: paths.StoredPath = paths.StoredPath(
        "River", ((OTHER_RIVER_X_WORLD, RIVER_TOP_Y_WORLD), (OTHER_RIVER_X_WORLD, RIVER_BOTTOM_Y_WORLD)),
        paths.PRESETS["River"])
    document.sidecar = replace(document.sidecar, paths=(river,))
    curve: np.ndarray = np.array(((200.0, 500.0), (1800.0, 500.0)))
    recipe: paths.OrganicRecipe = paths.OrganicRecipe(**vars(paths.PRESETS["Dirt road"]))
    tools_layout.store_layout_paths(document, [curve, curve + 100.0], recipe)
    first_names: tuple[str, ...] = tools_layout.read_layout_path_names(document)
    tools_layout.store_layout_paths(document, [curve + 200.0], recipe)
    names: list[str] = [path.name for path in document.sidecar.paths]
    assert names[0] == "River"
    assert names[1:] == list(tools_layout.read_layout_path_names(document))
    assert len(names) == 2 and not set(first_names) & set(names)
    document.undo()
    assert [path.name for path in document.sidecar.paths] == ["River", *first_names]


def _spur_document(has_river: bool) -> MapDocument:
    """A stored land route ending on a ramp steeper than the climb limit, beside a River channel when has_river."""
    ramp_cells: np.ndarray = np.maximum(0, np.arange(SIDE_VERTICES) - RAMP_START_COLUMN)
    heights: np.ndarray = np.tile(ramp_cells * RAMP_RISE_PER_CELL_HEIGHT_COUNTS, (SIDE_VERTICES, 1))
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD, heights=heights.astype(np.int16))
    stored: list[paths.StoredPath] = [paths.StoredPath(
        ROUTE_NAME, ((ROUTE_START_X_WORLD, ROUTE_ROW_WORLD), (ROUTE_END_X_WORLD, ROUTE_ROW_WORLD)), paths.Recipe())]
    if has_river:
        stored.append(paths.StoredPath(
            "River", ((RIVER_X_WORLD, RIVER_TOP_Y_WORLD), (RIVER_X_WORLD, RIVER_BOTTOM_Y_WORLD)),
            paths.PRESETS["River"]))
    document.sidecar = replace(document.sidecar, paths=tuple(stored))
    return document


def _route_slope_warning(document: MapDocument) -> str:
    result: ToolResult = run_tool(AgentContext(document, None, provider_for(document)), "playability_report", {})
    return next(warning for warning in result.data["warnings"] if "climb limit" in warning)


def test_route_slope_warning_names_the_path_position_and_cause() -> None:
    warning: str = _route_slope_warning(_spur_document(has_river=False))
    assert f"Stored route {ROUTE_NAME!r}" in warning
    position: re.Match[str] | None = re.search(r"at \[(\d+), (\d+)\]", warning)
    assert position is not None
    assert abs(int(position[1]) - ROUTE_END_X_WORLD) <= paths.Recipe().width
    assert int(position[2]) == round(ROUTE_ROW_WORLD)
    assert "ends against steeper ground" in warning
    assert "later edit" not in warning


def test_route_slope_warning_suggests_forget_path_for_a_spur_on_a_channel_lip() -> None:
    warning: str = _route_slope_warning(_spur_document(has_river=True))
    assert f"forget_path {ROUTE_NAME!r}" in warning


def test_route_slope_skips_samples_on_a_bridge_deck(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = _spur_document(has_river=False)
    assert playability.measure_route_max_slope_degrees(document) > slope_map.threshold_degrees()
    on_ramp: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    on_ramp[:, RAMP_START_COLUMN - 1:] = True
    monkeypatch.setattr(river_crossings, "rasterize_route_holds",
                        lambda _document: river_crossings.RouteHolds(on_ramp, on_ramp))
    assert playability.measure_route_max_slope_degrees(document) <= slope_map.threshold_degrees()


def test_spur_destinations_keep_off_channel_lips() -> None:
    terrain: planner.Terrain = make_river()
    lip: np.ndarray = np.zeros(terrain.play_mask.shape, dtype=bool)
    lip[LIP_ROWS, :] = True
    request: planner.LayoutRequest = replace(make_request(0, has_web=True), destinations=(
        planner.Place(PLACE_POCKET, ON_LIP_POCKET_WORLD, planner.PLACE_REACH_WORLD),
        planner.Place(PLACE_POCKET, OFF_LIP_POCKET_WORLD, planner.PLACE_REACH_WORLD)))
    travel: planner.BaseTravel = planner.measure_base_travel(terrain, request)

    def plan_spur_ends(channel_lip_mask: np.ndarray | None) -> list[planner.PlannedDestination]:
        destinations: tuple[planner.PlannedDestination, ...] = planner.plan_destinations(
            replace(terrain, channel_lip_mask=channel_lip_mask), request, ENDOR_PURPOSE, np.random.default_rng(0),
            travel)
        return [destination for destination in destinations if destination.kind in (PLACE_POCKET, PLACE_RIM_EXIT)]

    def is_on_lip(destination: planner.PlannedDestination) -> bool:
        column: int = round(destination.position[0] / shaping.CELL)
        return bool(lip[round(destination.position[1] / shaping.CELL), column])

    assert any(is_on_lip(destination) for destination in plan_spur_ends(None))
    kept: list[planner.PlannedDestination] = plan_spur_ends(lip)
    assert kept and not any(is_on_lip(destination) for destination in kept)
