"""Structure fronts and agent placement regressions on synthetic maps and fake templates.
These tests never read game assets; the shipped evidence is checked-in catalogue data.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gameplay_helpers import catalogue, gameplay_map, record

from tededit import kernel
from tededit.agent.authoring import district, landmarks, sites
from tededit.agent import AgentContext, ToolResult, base_layout, run_tool
from tededit.document import MapDocument
from tededit.model import ObjectInfo
from tededit.agent.authoring.structure_facing import (
    BASE_PLATE_AREAS_KEY,
    ExistingStructure,
    FacingContext,
    FrontProfile,
    angular_error_degrees,
    bearing_degrees,
    is_semantic_structure,
    load_front_catalogue,
    read_document_context,
    read_front_profile,
    replacement_heading_degrees,
    resolve_structure_heading,
    select_facing_target,
    stored_heading_degrees,
    world_front_degrees,
)
from tededit.templates import TemplateProvider

FACTORY = "TEAM_00_LIGHT_VEHICLE_FACTORY"
RESEARCH = "TEAM_00_RESEARCH_FACILITY"
BARRACKS = "TEAM_00_BARRACKS"
COMMAND = "TEAM_00_COMMAND CENTER"
BASE = "TEAM_00_BASE_POSITION_MARKER"
TURRET = "TEAM_00_TURBOLASER_STRUCTURE_POSITION"
MAP_SIDE_VERTICES = 101
MAP_EXTENT_WORLD = 2000.0
BASE_POSITION_WORLD = (1000.0, 1000.0)
STRUCTURE_POSITION_WORLD = (1000.0, 1500.0)
FULL_TURN_DEGREES = 360.0
QUARTER_TURN_DEGREES = 90.0
HALF_TURN_DEGREES = 180.0
SOUTH_DEGREES = 270.0
PRESENTATION_DEGREES = 225.0
EXPLICIT_HEADING_DEGREES = 17.0
EXPLICIT_Z_WORLD = 75.0
GRID_CELL_WORLD = 20.0
IMPASSABLE_CODE = 256
SITE_RADIUS_WORLD = 800.0
STRUCTURE_DISTANCE_WORLD = 450.0
TEST_SEED = 7
WALL_SIZE_WORLD = (80.0, 20.0)
WALL_OFFSET_CELLS = 10
SPLINE_POINTS_WORLD = [[800.0, 800.0], [1200.0, 800.0]]
CLEARING_POLYGON_WORLD = [
    [800.0, 800.0],
    [1200.0, 800.0],
    [1200.0, 1200.0],
    [800.0, 1200.0],
]
NEIGHBOUR_POSITION_WORLD = (1400.0, 1500.0)
NAMES = (FACTORY, RESEARCH, BARRACKS, COMMAND, BASE, TURRET, "PROP_ROCK")


@pytest.fixture
def facing_context(tmp_path: Path) -> AgentContext:
    document: MapDocument = gameplay_map(
        size=MAP_SIDE_VERTICES,
        bounds=(
            (GRID_CELL_WORLD, GRID_CELL_WORLD),
            (MAP_EXTENT_WORLD, MAP_EXTENT_WORLD),
        ),
        path=tmp_path / "facing.ted",
    )
    provider: TemplateProvider = TemplateProvider(document)
    module: Any = kernel.import_kernel_module("ted_templates")
    templates: dict[str, Any] = {
        name: module.Template(
            name,
            "land",
            module.normalize_record(record(1, name, (0.0, 0.0, 0.0))),
            False,
        )
        for name in NAMES
    }
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)
    provider.xml = catalogue()
    return AgentContext(document, None, provider)


def test_front_conversion_matches_renderer_and_research_facade() -> None:
    for heading in (0.0, EXPLICIT_HEADING_DEGREES, SOUTH_DEGREES, FULL_TURN_DEGREES):
        factory_front: float = world_front_degrees(FACTORY, heading)
        research_front: float = world_front_degrees(RESEARCH, heading)
        assert factory_front == heading % FULL_TURN_DEGREES
        assert (
            research_front == (factory_front + QUARTER_TURN_DEGREES) % FULL_TURN_DEGREES
        )
        assert (
            stored_heading_degrees(RESEARCH, research_front)
            == heading % FULL_TURN_DEGREES
        )
    assert stored_heading_degrees(RESEARCH, 0.0) == SOUTH_DEGREES


def test_barracks_prefers_camera_oblique_presentation() -> None:
    context: FacingContext = FacingContext(clearing_centre=(0.0, 0.0))
    assert (
        resolve_structure_heading(BARRACKS, STRUCTURE_POSITION_WORLD, context)
        == PRESENTATION_DEGREES
    )


def test_factory_apron_turns_away_from_wall_and_remains_reachable() -> None:
    passability: np.ndarray = np.full(
        (MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), IMPASSABLE_CODE
    )
    corridor_half_width_cells = 2
    centre_cell: int = round(BASE_POSITION_WORLD[1] / GRID_CELL_WORLD)
    wall_column: int = centre_cell + WALL_OFFSET_CELLS
    passability[
        centre_cell - corridor_half_width_cells : centre_cell
        + corridor_half_width_cells
        + 1,
        :wall_column,
    ] = 1
    context: FacingContext = FacingContext(
        clearing_centre=(STRUCTURE_DISTANCE_WORLD, BASE_POSITION_WORLD[1]),
        target_bearing_degrees=0.0,
        passability=passability,
    )
    assert (
        resolve_structure_heading(FACTORY, BASE_POSITION_WORLD, context)
        == HALF_TURN_DEGREES
    )


def test_explicit_heading_wins_even_when_every_apron_is_blocked() -> None:
    context: FacingContext = FacingContext(
        passability=np.full((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), IMPASSABLE_CODE)
    )
    assert (
        resolve_structure_heading(
            FACTORY,
            BASE_POSITION_WORLD,
            context,
            explicit_heading=EXPLICIT_HEADING_DEGREES,
        )
        == EXPLICIT_HEADING_DEGREES
    )
    with pytest.raises(ValueError, match="No accessible front/apron"):
        resolve_structure_heading(FACTORY, BASE_POSITION_WORLD, context)


def test_replacement_preserves_world_front() -> None:
    replacement: float = replacement_heading_degrees(
        FACTORY, RESEARCH, EXPLICIT_HEADING_DEGREES
    )
    assert world_front_degrees(RESEARCH, replacement) == world_front_degrees(
        FACTORY, EXPLICIT_HEADING_DEGREES
    )


@pytest.mark.parametrize("explicit_heading", (None, EXPLICIT_HEADING_DEGREES))
def test_edit_type_replacement_uses_world_front_unless_explicit(
    facing_context: AgentContext, explicit_heading: float | None
) -> None:
    placed: ToolResult = run_tool(
        facing_context,
        "place_objects",
        {
            "type": FACTORY,
            "positions": [list(BASE_POSITION_WORLD)],
            "heading": SOUTH_DEGREES,
        },
    )
    old_id: int = placed.data["ids"][0]
    change: dict[str, object] = {"id": old_id, "replace_type": RESEARCH}
    if explicit_heading is not None:
        change["heading"] = explicit_heading
    result: ToolResult = run_tool(facing_context, "edit_objects", {"changes": [change]})
    new_id: int = result.data["replaced_ids"][old_id]
    expected: float = (
        HALF_TURN_DEGREES if explicit_heading is None else explicit_heading
    )
    assert facing_context.document.object(new_id).rotation[2] == pytest.approx(expected)


@pytest.mark.parametrize("drop_to_terrain", (True, False))
def test_place_objects_omitted_heading_faces_structure_including_explicit_z(
    facing_context: AgentContext, drop_to_terrain: bool
) -> None:
    run_tool(
        facing_context,
        "place_marker",
        {"kind": "start", "position": list(BASE_POSITION_WORLD)},
    )
    result: ToolResult = run_tool(
        facing_context,
        "place_objects",
        {
            "type": RESEARCH,
            "positions": [[*STRUCTURE_POSITION_WORLD, EXPLICIT_Z_WORLD]],
            "drop_to_terrain": drop_to_terrain,
        },
    )
    placed: ObjectInfo = facing_context.document.object(result.data["ids"][0])
    assert placed.rotation[2] == pytest.approx(HALF_TURN_DEGREES)
    assert placed.position[2] == (0.0 if drop_to_terrain else EXPLICIT_Z_WORLD)
    assert facing_context.document.undo()
    assert len(facing_context.document.objects) == 1


def test_team_structure_marker_auto_faces(facing_context: AgentContext) -> None:
    run_tool(
        facing_context,
        "place_marker",
        {"kind": "start", "position": list(BASE_POSITION_WORLD)},
    )
    result: ToolResult = run_tool(
        facing_context,
        "place_marker",
        {"kind": "team", "type": RESEARCH, "position": list(STRUCTURE_POSITION_WORLD)},
    )
    assert facing_context.document.object(result.data["ids"][0]).rotation[
        2
    ] == pytest.approx(HALF_TURN_DEGREES)


def test_base_site_planned_structures_face_the_clearing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sites.BASE_STRUCTURE_SIZES_WORLD,
        "RESEARCH_FACILITY",
        sites.DROP_RING_EXTRA_STRUCTURE_SIZES_WORLD["RESEARCH_FACILITY"],
    )
    outline: district.Polygon = sites.plan_clearing_outline(
        BASE_POSITION_WORLD, SITE_RADIUS_WORLD, TEST_SEED
    )
    plane: np.ndarray = np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), dtype=bool)
    ground: base_layout.SitingGround = base_layout.SitingGround(
        backing=plane,
        levelable_ground=~plane,
        pad_ground=~plane,
        heights_world=plane.astype(float),
        plate_outline=outline,
        plate_area=~plane,
        bounds=(0.0, 0.0, MAP_EXTENT_WORLD, MAP_EXTENT_WORLD),
        other_bases=(),
        keep_outs=(),
        exits=(),
        exit_width_world=0.0,
        exit_reach_world=SITE_RADIUS_WORLD,
        approach_crossable=~plane,
        ring_open_share_ratio=1.0,
        pad_seed=TEST_SEED,
    )
    profile: base_layout.BaseLayoutProfile = base_layout.BaseLayoutProfile(
        "synthetic",
        SITE_RADIUS_WORLD,
        (STRUCTURE_DISTANCE_WORLD,),
        (),
        ("LIGHT_VEHICLE_FACTORY", "RESEARCH_FACILITY"),
        frozenset(("LIGHT_VEHICLE_FACTORY", "RESEARCH_FACILITY")),
    )
    planned: tuple[base_layout.TeamStructure, ...]
    missing: tuple[str, ...]
    planned, missing = base_layout.plan_team_structures(
        profile, BASE_POSITION_WORLD, (), ground, TEST_SEED
    )
    assert not missing
    centre: sites.Point = tuple(np.mean(outline, axis=0))
    for structure in planned:
        front: float = world_front_degrees(
            "TEAM_00_" + structure.type_suffix, structure.heading_degrees
        )
        assert (
            angular_error_degrees(
                front, sites.bearing_degrees(structure.position, centre)
            )
            < QUARTER_TURN_DEGREES
        )


def test_distant_outbuilding_uses_local_route_and_turret_uses_enemy() -> None:
    road: tuple[float, float] = (MAP_EXTENT_WORLD, STRUCTURE_POSITION_WORLD[1])
    context: FacingContext = FacingContext(
        own_base=(0.0, 0.0),
        clearing_centre=(0.0, 0.0),
        nearest_road=road,
        enemy_base=road,
    )
    assert (
        select_facing_target(
            read_front_profile(RESEARCH), STRUCTURE_POSITION_WORLD, context
        )
        == road
    )
    assert (
        world_front_degrees(
            TURRET, resolve_structure_heading(TURRET, STRUCTURE_POSITION_WORLD, context)
        )
        == 0.0
    )


def test_wall_uses_connection_axis() -> None:
    name = "PROP_URBAN_HALFWALL_A"
    profile: FrontProfile = read_front_profile(name)
    heading: float = resolve_structure_heading(
        name,
        BASE_POSITION_WORLD,
        FacingContext(wall_run_degrees=EXPLICIT_HEADING_DEGREES),
    )
    assert profile.wall_axis_degrees is not None
    assert (
        heading + QUARTER_TURN_DEGREES + profile.wall_axis_degrees
    ) % HALF_TURN_DEGREES == pytest.approx(EXPLICIT_HEADING_DEGREES)


def test_landmark_wall_ring_aligns_model_connection_axis() -> None:
    name = "PROP_URBAN_HALFWALL_A"
    wall: landmarks.SizedType = landmarks.SizedType(name, *WALL_SIZE_WORLD)
    props: list[landmarks.LandmarkProp] = landmarks._plan_walls(
        BASE_POSITION_WORLD, SITE_RADIUS_WORLD, (wall,), random.Random(TEST_SEED), []
    )
    axis_degrees: float | None = read_front_profile(name).wall_axis_degrees
    assert axis_degrees is not None
    assert props
    for prop in props:
        tangent_degrees: float = (
            bearing_degrees(BASE_POSITION_WORLD, prop.position) + QUARTER_TURN_DEGREES
        )
        assert angular_error_degrees(
            prop.heading + QUARTER_TURN_DEGREES + axis_degrees,
            tangent_degrees,
            "axial",
        ) == pytest.approx(0.0)


def test_xml_structure_without_name_hint_gets_semantic_fallback(
    facing_context: AgentContext,
) -> None:
    name = "MOD_HANGAR"
    facing_context.provider.xml = catalogue(
        f'<GameObjectFiles><GroundStructure Name="{name}"><Behavior>STRUCTURE</Behavior></GroundStructure></GameObjectFiles>'.encode()
    )
    assert is_semantic_structure(facing_context.provider, name)
    assert read_front_profile(name).confidence == "low"


def test_spline_converts_tangent_front_and_explicit_override(
    facing_context: AgentContext,
) -> None:
    result: ToolResult = run_tool(
        facing_context,
        "place_along_spline",
        {
            "type": RESEARCH,
            "points": SPLINE_POINTS_WORLD,
            "spacing": STRUCTURE_DISTANCE_WORLD,
        },
    )
    assert result.data["ids"]
    for object_id in result.data["ids"]:
        assert world_front_degrees(
            RESEARCH, facing_context.document.object(object_id).rotation[2]
        ) == pytest.approx(0.0)
    explicit: ToolResult = run_tool(
        facing_context,
        "place_along_spline",
        {
            "type": RESEARCH,
            "points": SPLINE_POINTS_WORLD,
            "spacing": STRUCTURE_DISTANCE_WORLD,
            "heading": EXPLICIT_HEADING_DEGREES,
        },
    )
    assert all(
        facing_context.document.object(object_id).rotation[2]
        == pytest.approx(EXPLICIT_HEADING_DEGREES)
        for object_id in explicit.data["ids"]
    )


def test_document_context_reads_recorded_clearing(facing_context: AgentContext) -> None:
    document: MapDocument = facing_context.document
    document.set_sidecar(
        replace(
            document.sidecar,
            extra=((BASE_PLATE_AREAS_KEY, json.dumps([CLEARING_POLYGON_WORLD])),),
        ),
        label="Test clearing",
    )
    context: FacingContext = read_document_context(
        document, facing_context.provider, RESEARCH, STRUCTURE_POSITION_WORLD
    )
    assert context.clearing_centre == BASE_POSITION_WORLD


def test_catalogue_has_replacements_sources_and_confidence() -> None:
    catalogue_profiles: dict[str, FrontProfile] = load_front_catalogue()
    for name in (
        FACTORY,
        RESEARCH,
        "E_GROUND_LIGHT_VEHICLE_FACTORY_BUILD_PAD",
        "U_GROUND_ARMS_DEPOT_BUILD_PAD",
    ):
        assert catalogue_profiles[name].source
        assert catalogue_profiles[name].confidence in ("low", "medium", "high")
    assert read_front_profile("UNKNOWN_MOD_FACTORY").confidence == "low"


def test_factory_at_clearing_centre_keeps_an_open_exit() -> None:
    context: FacingContext = FacingContext(
        clearing_centre=BASE_POSITION_WORLD,
        passability=np.ones((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES)),
    )
    assert (
        0
        <= resolve_structure_heading(FACTORY, BASE_POSITION_WORLD, context)
        < FULL_TURN_DEGREES
    )


def test_factory_neighbour_target_is_its_yard_not_occupied_centre() -> None:
    neighbour: ExistingStructure = ExistingStructure(
        COMMAND, NEIGHBOUR_POSITION_WORLD, SOUTH_DEGREES
    )
    context: FacingContext = FacingContext(
        own_base=(0.0, 0.0),
        structures=(neighbour,),
        passability=np.ones((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES)),
    )
    target: tuple[float, float] | None = select_facing_target(
        read_front_profile(FACTORY), STRUCTURE_POSITION_WORLD, context
    )
    assert target != neighbour.position
    assert (
        0
        <= resolve_structure_heading(FACTORY, STRUCTURE_POSITION_WORLD, context)
        < FULL_TURN_DEGREES
    )


def test_scatter_structures_uses_presentation_and_keeps_explicit_override(
    facing_context: AgentContext,
) -> None:
    arguments: dict[str, object] = {
        "types_with_weights": [{"type": BARRACKS, "weight": 1}],
        "polygon": CLEARING_POLYGON_WORLD,
        "density_per_hectare": 1.0,
        "min_spacing": STRUCTURE_DISTANCE_WORLD,
        "seed": TEST_SEED,
        "cluster_count": 0,
    }
    result: ToolResult = run_tool(facing_context, "scatter_objects", arguments)
    assert result.data["ids"]
    assert all(
        facing_context.document.object(object_id).rotation[2]
        == pytest.approx(PRESENTATION_DEGREES)
        for object_id in result.data["ids"]
    )
    assert facing_context.document.undo()
    explicit: ToolResult = run_tool(
        facing_context,
        "scatter_objects",
        {**arguments, "heading": EXPLICIT_HEADING_DEGREES},
    )
    assert all(
        facing_context.document.object(object_id).rotation[2]
        == pytest.approx(EXPLICIT_HEADING_DEGREES)
        for object_id in explicit.data["ids"]
    )
