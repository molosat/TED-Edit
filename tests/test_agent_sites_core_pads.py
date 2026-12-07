"""Core plate plus outbuilding pads: build_base_site keeps the plate to
the structures near its marker, pads farther ones, places reference structures on request, fits the radius instead of
refusing it, and refuses once with the whole answer. Synthetic maps; the stock game supplies catalogue and references."""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest

from tededit import headless, masking, shaping
from tededit.agent.authoring import district, relief_generator, relief_profile, sites
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import AgentContext, AgentToolError, ToolResult, base_backing, base_layout, reference, run_tool, tools_sites
from tededit.agent.tools_paint import BASE_PLATE_AREAS_KEY
from tededit.agent.tools_terrain import GENERATED_HEAP_CELLS, open_planet_reference
from tededit.document import MapDocument
from test_agent_sites import BASE_0, PAD_SLOT, ROAD_SLOT, site_context as site_context, stock_game as stock_game  # noqa: F401
from test_relief_generator_backing import BACK_BEARING_RADIANS, BASE_COORDINATES_CELLS, region as region  # noqa: F401

FOREST_PLANET = "Endor"
DESERT_PLANET = "Tatooine"
SHIPPED_SIDE_WORLD = 6000.0
# Forest the marker 600 units inside the playable edge, structures 180-520 units out toward the field.
FOREST_INSET_WORLD = 600.0
FOREST_STRUCTURES: tuple[tuple[str, float, float], ...] = (
    ("COMMAND CENTER", 180.0, 30.0), ("BARRACKS", 520.0, 0.0), ("LIGHT_VEHICLE_FACTORY", 470.0, 50.0),
    ("HEAVY_VEHICLE_FACTORY", 450.0, 320.0))
# Desert markers 470 units inside the playable edge, where the default radius does not fit.
DESERT_INSET_WORLD = 470.0
TOO_NEAR_INSET_WORLD = 250.0
SEED = 7
STRUCTURE_SEED = 11
LEARNED_PLANETS: tuple[str, ...] = ("Endor", "Tatooine", "Yavin")
SMALL_PLATE_RADIUS_WORLD = 300.0
# an earlier desert test asked for radius 390; three exits as angles at the marker then left no site for a Command Center.
R42_PLATE_RADIUS_WORLD = 390.0
LARGE_PLATE_RADIUS_WORLD = 700.0
# A Command Center drawn near Endor's core distances, under a radius-260 plate's capped reach.
CORE_DRAWN_DISTANCE_WORLD = 170.0
CORE_FARTHEST_DISTANCE_WORLD = 300.0
# Room for a whole Barracks pad well inside the map.
PAD_MAP_SIDE_VERTICES = 64
# Across a Barracks footprint this slope rises well past base_layout.MAX_OUTBUILDING_SITE_RELIEF_WORLD.
STEEP_PAD_GRADE_RATIO = 0.5


def bound_playable(document: MapDocument, monkeypatch: pytest.MonkeyPatch, inset_world: float) -> None:
    """Playable bounds whose low edges stand inset_world from base 0, the high edges well clear of base 1."""
    low_world: float = BASE_0[0] - inset_world
    monkeypatch.setattr(document, "playable_bounds", lambda: ((low_world, low_world), (3100.0, 3100.0)))


def place_team_structure(context: AgentContext, suffix: str, distance_world: float, bearing_degrees: float) -> int:
    position: sites.Point = sites.point_at(tuple(BASE_0), bearing_degrees, distance_world)
    result: ToolResult = run_tool(context, "place_objects", {"type": f"TEAM_00_{suffix}", "positions": [list(position)]})
    return int(result.data["ids"][0])


@pytest.mark.parametrize("planet", LEARNED_PLANETS)
def test_reference_layout_splits_core_and_outbuildings(stock_game: headless.Game, planet: str) -> None:  # noqa: F811
    found: tuple[str, MapDocument] | None = open_planet_reference(
        stock_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None
    stock: headless.Game = reference.stock_context(stock_game)
    profile: base_layout.BaseLayoutProfile = base_layout.measure_base_layout(
        found[0], found[1], headless.provider_for(found[1], stock))
    assert profile.structure_types and min(profile.core_distances_world) <= profile.core_radius_world
    if planet == FOREST_PLANET:
        # Shipped Endor: the command centre stands near the marker; every other structure is 500+ units out.
        assert profile.core_types == frozenset({"COMMAND CENTER"})
        assert min(profile.outbuilding_distances_world) > profile.core_radius_world + base_layout.CORE_GAP_WORLD
    else:
        assert not profile.outbuilding_distances_world


def test_forest_base_near_the_edge_builds_core_and_pads_without_moving_the_marker(
        site_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    document: MapDocument = site_context.document
    bound_playable(document, monkeypatch, FOREST_INSET_WORLD)
    ids: dict[str, int] = {suffix: place_team_structure(site_context, suffix, distance, bearing)
                           for suffix, distance, bearing in FOREST_STRUCTURES}
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "road_slot": ROAD_SLOT, "planet": FOREST_PLANET, "seed": SEED})
    marker: tuple[float, float] = next(tuple(placed.position[:2]) for placed in document.objects
                                       if placed.objectid == result.data["base_id"])
    assert marker == pytest.approx(tuple(BASE_0))
    outbuilding_ids: set[int] = {entry["id"] for entry in result.data["outbuildings"]}
    assert ids["COMMAND CENTER"] not in outbuilding_ids
    assert {ids["BARRACKS"], ids["LIGHT_VEHICLE_FACTORY"], ids["HEAVY_VEHICLE_FACTORY"]} <= outbuilding_ids
    assert result.data["radius_fitted"] <= result.data["radius_largest_fitting"]
    areas: list[list[list[float]]] = json.loads(dict(document.sidecar.extra)[BASE_PLATE_AREAS_KEY])
    for entry in result.data["outbuildings"]:
        position: sites.Point = tuple(entry["position"])
        pad: list[list[float]] = next(area for area in areas if district.contains_point(tuple(map(tuple, area)), position))
        pad_cells: np.ndarray = masking.polygon_plane(tuple(map(tuple, pad)), document.layers.shape)
        assert np.mean(document.layers[pad_cells] == result.data["pad_slot_used"]) > sites.PLATE_SOLID_CORE_SHARE_RATIO
        assert entry["track_joins"]


def test_desert_default_radius_is_fitted_instead_of_refused(site_context: AgentContext,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    bound_playable(site_context.document, monkeypatch, DESERT_INSET_WORLD)
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "planet": DESERT_PLANET, "seed": SEED})
    assert result.data["radius_requested"] == tools_sites.DEFAULT_BASE_RADIUS_WORLD
    assert tools_sites.MIN_FITTED_CLEARING_RADIUS_WORLD <= result.data["radius_fitted"] < tools_sites.DEFAULT_BASE_RADIUS_WORLD
    assert result.data["radius_fitted"] == result.data["radius_largest_fitting"]
    assert any("radius_fitted" in warning for warning in result.data["warnings"])


@pytest.mark.parametrize("is_backed", (False, True))
def test_unfittable_base_refuses_once_and_never_sends_the_marker_through_backing(
        site_context: AgentContext, monkeypatch: pytest.MonkeyPatch, is_backed: bool) -> None:  # noqa: F811
    document: MapDocument = site_context.document
    bound_playable(document, monkeypatch, TOO_NEAR_INSET_WORLD)
    heaps: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    if is_backed:
        heaps[:, :] = True
    GENERATED_HEAP_CELLS[document] = heaps
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError) as refusal:
        run_tool(site_context, "build_base_site", {"team": 0, "pad_slot": PAD_SLOT, "planet": DESERT_PLANET})
    message: str = str(refusal.value)
    assert "MIN_FITTED_CLEARING_RADIUS_WORLD" in message and "base marker" in message
    if is_backed:
        assert "Do not move the marker now" in message and "backing cells" in message
    else:
        assert "Move base marker" in message and "cuts no relief backing" in message
    assert document.preview_bytes == before


def test_structures_true_places_the_reference_types_on_checked_ground_and_keeps_them(
        site_context: AgentContext) -> None:  # noqa: F811
    document: MapDocument = site_context.document
    command_centre: int = place_team_structure(site_context, "COMMAND CENTER", 150.0, 45.0)
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "planet": DESERT_PLANET, "seed": STRUCTURE_SEED, "structures": True})
    planned: list[dict[str, Any]] = result.data["structures_planned"]
    placed_types: list[str] = [entry["type"] for entry in planned] + result.data["structures_unplaced"]
    assert "TEAM_00_COMMAND CENTER" not in [entry["type"] for entry in planned]
    assert len(placed_types) == len(base_layout.read_shipped_layout().structure_types) - 1
    assert len(result.data["structure_ids"]) == len(planned) > 0
    backing: np.ndarray = base_layout.read_backing_cells(document)
    for entry in planned:
        position: sites.Point = tuple(entry["position"])
        assert not backing[round(position[1] / shaping.CELL), round(position[0] / shaping.CELL)]
    again: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "planet": DESERT_PLANET, "seed": STRUCTURE_SEED + 1, "structures": True})
    assert again.data["structures_planned"] == [] and again.data["structure_ids"] == []
    assert any(placed.objectid == command_centre for placed in document.objects)


def test_perimeter_dressing_grows_with_plate_area() -> None:
    small: district.Polygon = sites.plan_clearing_outline(tuple(BASE_0), SMALL_PLATE_RADIUS_WORLD, SEED)
    large: district.Polygon = sites.plan_clearing_outline(tuple(BASE_0), LARGE_PLATE_RADIUS_WORLD, SEED)
    small_count: int = tools_sites._choose_dressing_count({}, None, small)
    large_count: int = tools_sites._choose_dressing_count({}, None, large)
    assert small_count < large_count <= tools_sites.MAX_BASE_DRESSING_COUNT
    assert tools_sites._choose_dressing_count({"dressing_count": small_count}, None, large) == small_count


def test_seats_report_their_target_and_bearing(region: np.ndarray) -> None:  # noqa: F811
    site: relief_generator.BaseSite = relief_generator.BaseSite(*BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi)
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(
        region, relief_profile.FAMILY_RELIEF_PROFILES["temperate"], 0, (site,))
    [seat] = layout.seats
    [label] = layout.seated_base_labels
    assert label is not None and seat.bearing_radians is not None and seat.target_hectares is not None
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(layout.labels == label)
    assert seat.bearing_radians == pytest.approx(math.atan2(rows.mean() - site.row_cell, cols.mean() - site.col_cell))


def test_relief_warns_on_approaches_outside_the_learned_range() -> None:
    report: base_backing.BaseBacking = {
        "team": 0, "seated": True, "seating_attempted": True, "back_bearing_degrees": 180.0,
        "seated_bearing_degrees": 120.0, "seated_massif_hectares": 3.56, "seated_target_hectares": 10.0,
        "approach_count": 1, "approach_ring_open_share": 0.5}
    problems: list[str] = base_backing._list_backing_problems(report, (3, 3))
    assert any("1 approaches, learned range 3-3" in problem for problem in problems)
    assert not base_backing._list_backing_problems({**report, "approach_count": 3}, (3, 3))


def test_relief_lists_a_seat_under_half_its_target_as_short() -> None:
    """15-17 ha seats against 56-87 ha targets were only warned about; shape_reference_relief refuses them."""
    site: relief_generator.BaseSite = relief_generator.BaseSite(10.0, 10.0, 0.0)
    bases: tuple[base_backing.TeamBaseSite, ...] = (base_backing.TeamBaseSite(0, site), base_backing.TeamBaseSite(1, site))
    seats: tuple[relief_generator.BackingSeat, ...] = (relief_generator.BackingSeat(10.0, 0.0),
                                                       relief_generator.BackingSeat(10.0, 0.0))
    generated: relief_generator.GeneratedRelief = relief_generator.GeneratedRelief(
        np.zeros((2, 2)), np.zeros((2, 2), dtype=bool), np.zeros((2, 2), dtype=bool), 2, (1, 2), (3.56, 9.0), seats)
    short: list[str] = base_backing.list_short_seats(bases, generated)
    assert len(short) == 1 and "Team_00" in short[0] and "under 50% of its 10.0 ha target" in short[0]


def test_a_radius_390_base_places_every_reference_structure(site_context: AgentContext) -> None:  # noqa: F811
    """Barracks, Command Center and Heavy Vehicle Factory were never placed at radius 390. Exits
    keep a road corridor, and what the plate cannot hold stands on its own pad. Tatooine's core (636) is wider than a
    radius-390 plate's capped reach, so its core types stand round the open plate as a yard."""
    result: ToolResult = run_tool(site_context, "build_base_site", {
        "team": 0, "pad_slot": PAD_SLOT, "planet": DESERT_PLANET, "seed": STRUCTURE_SEED, "structures": True,
        "radius": R42_PLATE_RADIUS_WORLD})
    assert result.data["radius_fitted"] == R42_PLATE_RADIUS_WORLD
    assert result.data["structures_unplaced"] == []
    planned: list[dict[str, Any]] = result.data["structures_planned"]
    reference_types: tuple[str, ...] = base_layout.read_reference_base_layout(site_context, DESERT_PLANET).structure_types
    assert sorted(entry["type"].removeprefix("TEAM_00_") for entry in planned) == sorted(reference_types)
    outline: district.Polygon = tuple(tuple(point) for point in result.data["clearing_outline"])
    assert not any(district.contains_point(outline, tuple(entry["position"])) for entry in planned)
    assert result.data["pocket"]["backing_cut_cells"] == 0


def test_forest_reference_learns_a_core_gap_inside_the_general_keep_out(stock_game: headless.Game) -> None:  # noqa: F811
    """the general 90-unit marker keep-out refused every core site, though Endor's Command Centers stand
    24 and 93 units from their markers. The build keeps the reference's smallest gap instead."""
    found: tuple[str, MapDocument] | None = open_planet_reference(
        stock_game, FOREST_PLANET, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None
    stock: headless.Game = reference.stock_context(stock_game)
    profile: base_layout.BaseLayoutProfile = base_layout.measure_base_layout(
        found[0], found[1], headless.provider_for(found[1], stock))
    assert profile.core_marker_gap_world is not None
    assert 0.0 < profile.core_marker_gap_world < tools_sites.GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD
    assert base_layout.read_shipped_layout().core_marker_gap_world is None


def test_core_distances_step_outward_to_the_plate_reach() -> None:
    distances_world: list[float] = base_layout._list_core_distances_world(CORE_DRAWN_DISTANCE_WORLD,
                                                                          CORE_FARTHEST_DISTANCE_WORLD)
    step_world: float = base_layout.SITE_DISTANCE_STEP_WORLD
    assert distances_world[0] == CORE_DRAWN_DISTANCE_WORLD
    assert distances_world[1:3] == [CORE_DRAWN_DISTANCE_WORLD - step_world, CORE_DRAWN_DISTANCE_WORLD + step_world]
    assert max(distances_world) <= CORE_FARTHEST_DISTANCE_WORLD < max(distances_world) + step_world
    assert 0.0 < min(distances_world) <= step_world


@pytest.mark.parametrize("grade_ratio", (0.0, STEEP_PAD_GRADE_RATIO))
def test_backing_warning_only_past_the_pad_relief_cap(grade_ratio: float) -> None:
    """Siting puts pads on backing on purpose and levelling flattens it; only a pad siting would refuse for its
    relief is reported as standing on backing."""
    backing: np.ndarray = np.ones((PAD_MAP_SIDE_VERTICES, PAD_MAP_SIDE_VERTICES), dtype=bool)
    heights_world: np.ndarray = np.indices(backing.shape)[1] * shaping.CELL * grade_ratio
    centre_world: float = (PAD_MAP_SIDE_VERTICES - 1) * shaping.CELL * district.HALF_RATIO
    position: sites.Point = (centre_world, centre_world)
    structure: base_layout.TeamStructure = base_layout.TeamStructure(
        None, "BARRACKS", position, 0.0, base_layout.plan_structure_footprint("BARRACKS", position, 0.0))
    plate: district.Polygon = sites.plan_clearing_outline((0.0, 0.0), SMALL_PLATE_RADIUS_WORLD, SEED)
    pad: base_layout.OutbuildingPad = base_layout.plan_outbuilding_pad(structure, plate, (), backing, heights_world,
                                                                       SEED)
    assert pad.is_backing_past_relief_cap == (grade_ratio > 0.0)
