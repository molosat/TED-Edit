"""In-game blocker contracts: spawn markers and the Team reinforcement point's drop ring against pre-built structure
footprints on synthetic maps (the edit guard, check_map and the save refusal); the shipped calibration checks need
TEDEDIT_GAME_ROOT."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from editing_helpers import make_editable_map, retype_provider, selected_record

from tededit import headless, kernel
from tededit.agent.authoring import district, sites
from tededit.agent import AgentContext, AgentToolError, ToolResult, blockers, run_tool
from tededit.document import MapDocument
from tededit.templates import TemplateChoice

SIDE_VERTICES = 65
BARRACKS = "TEAM_00_BARRACKS"
ENEMY_BARRACKS = "TEAM_01_BARRACKS"
SPAWN = "TEAM_00_SPAWN_POINT_MARKER"
REINFORCEMENT_POINT = "TEAM_00_REINFORCEMENT_POINT_PLUS2_CAP"
HEAVY_FACTORY = "TEAM_00_HEAVY_VEHICLE_FACTORY"
TEAM_TYPES: tuple[str, ...] = (BARRACKS, ENEMY_BARRACKS, SPAWN, REINFORCEMENT_POINT, HEAVY_FACTORY)
BARRACKS_WORLD: list[float] = [600.0, 600.0]
# The Barracks footprint is 221 x 184 world units, so its east edge stands at x 710.6 at heading 0.
BARRACKS_EAST_EDGE_X_WORLD: float = BARRACKS_WORLD[0] + sites.BASE_STRUCTURE_SIZES_WORLD["BARRACKS"][0] * district.HALF_RATIO
# a Team_00 spawn marker 40 world units inside the Barracks, from the barracks centre.
INSIDE_OFFSET_WORLD: list[float] = [-40.0, 40.0]
NEAR_CLEARANCE_WORLD = 30.0
FAR_CLEARANCE_WORLD = 80.0
# Far enough north that the Barracks footprint clears the spawn marker before the move.
CLEAR_NORTH_OFFSET_WORLD: list[float] = [0.0, 400.0]
SHIPPED_LAND_MAP_GLOB = "DATA/ART/MAPS/_MP_LAND_*.TED"
# the agent stood each Team reinforcement point amid its own base, and every bought unit waited in the palette.
# Four Heavy Factories (298 x 286) stand 220 world units from the point on each side: each footprint edge stays 71 or
# more away, but together they cover about 70% of the 250-unit drop ring.
RING_CENTRE_WORLD: list[float] = [640.0, 640.0]
RING_FACTORY_OFFSETS_WORLD: tuple[list[float], ...] = ([220.0, 0.0], [-220.0, 0.0], [0.0, 220.0], [0.0, -220.0])
# North of the Barracks: 108 world units from its footprint edge, the ring otherwise open.
OPEN_RING_OFFSET_WORLD: list[float] = [0.0, 200.0]


def add_index_types(context: AgentContext, names: tuple[str, ...]) -> None:
    crc: Any = kernel.import_kernel_module("crc").eaw_crc32
    module: Any = kernel.import_kernel_module("ted_templates")
    templates: dict[str, Any] = dict(context.provider.index.templates)
    for name in names:
        templates[name] = module.Template(name, "land", module.normalize_record(
            selected_record(1, crc(name), (0, 0, 0), (0, 0, 0), 0)), False)
    context.provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)


@pytest.fixture
def base_context(tmp_path: Path) -> AgentContext:
    document: MapDocument = make_editable_map(tmp_path, np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=np.int16))
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    add_index_types(context, TEAM_TYPES)
    return context


def offset(point: list[float], delta: list[float]) -> list[float]:
    return [point[0] + delta[0], point[1] + delta[1]]


def place(context: AgentContext, type_name: str, point: list[float]) -> int:
    return run_tool(context, "place_objects", {"type": type_name, "positions": [point]}).data["ids"][0]


def test_structure_over_a_spawn_marker_is_refused(base_context: AgentContext) -> None:
    """the agent placed spawn markers, then hand-placed the Barracks and Light Factory markers over two of
    them; their starting squads stood in the doorways and ignored every order."""
    place(base_context, SPAWN, offset(BARRACKS_WORLD, INSIDE_OFFSET_WORLD))
    objects_before: int = len(base_context.document.objects)
    with pytest.raises(AgentToolError, match="rolled back.*spawn marker .* stands inside the pre-built BARRACKS"):
        place(base_context, BARRACKS, BARRACKS_WORLD)
    assert len(base_context.document.objects) == objects_before


def test_spawn_marker_inside_a_structure_is_refused(base_context: AgentContext) -> None:
    place(base_context, BARRACKS, BARRACKS_WORLD)
    with pytest.raises(AgentToolError, match="stands inside the pre-built BARRACKS"):
        place(base_context, SPAWN, offset(BARRACKS_WORLD, INSIDE_OFFSET_WORLD))


@pytest.mark.parametrize("clearance_world,is_refused", [(NEAR_CLEARANCE_WORLD, True), (FAR_CLEARANCE_WORLD, False)])
def test_spawn_clearance_follows_the_shipped_margin(base_context: AgentContext, clearance_world: float,
                                                    is_refused: bool) -> None:
    place(base_context, BARRACKS, BARRACKS_WORLD)
    spawn_world: list[float] = [BARRACKS_EAST_EDGE_X_WORLD + clearance_world, BARRACKS_WORLD[1]]
    if is_refused:
        with pytest.raises(AgentToolError, match=rf"stands {clearance_world:.0f} world units from the pre-built"):
            place(base_context, SPAWN, spawn_world)
        return
    assert place(base_context, SPAWN, spawn_world)


def test_another_teams_structure_does_not_block_a_spawn(base_context: AgentContext) -> None:
    place(base_context, ENEMY_BARRACKS, BARRACKS_WORLD)
    assert place(base_context, SPAWN, offset(BARRACKS_WORLD, INSIDE_OFFSET_WORLD))


def test_moving_a_structure_onto_a_spawn_marker_is_refused(base_context: AgentContext) -> None:
    """the agent moved its structure and spawn markers one by one, ending 8 of 10 spawns inside."""
    place(base_context, SPAWN, BARRACKS_WORLD)
    barracks_id: int = place(base_context, BARRACKS, offset(BARRACKS_WORLD, CLEAR_NORTH_OFFSET_WORLD))
    with pytest.raises(AgentToolError, match="stands inside the pre-built BARRACKS"):
        run_tool(base_context, "edit_objects", {"changes": [{"id": barracks_id, "move": BARRACKS_WORLD}]})


def test_check_map_and_save_report_a_spawn_inside_a_structure(base_context: AgentContext) -> None:
    """A map whose markers were placed outside the agent tools (the editor, or a map built before the guard) is
    reported as an error and refuses saving even with an unreviewed_reason."""
    document: MapDocument = base_context.document
    for name, point in ((BARRACKS, BARRACKS_WORLD), (SPAWN, offset(BARRACKS_WORLD, INSIDE_OFFSET_WORLD))):
        choice: TemplateChoice = next(choice for choice in base_context.provider.choices() if choice.name == name)
        document.place_objects(base_context.provider, choice, [tuple(point)])
    result: ToolResult = run_tool(base_context, "check_map", {})
    rows: list[dict[str, Any]] = [row for row in result.data["findings"]
                                  if row["rule"] == blockers.RULE_SPAWN_IN_STRUCTURE]
    assert len(rows) == 1 and rows[0]["severity"] == "error"
    with pytest.raises(AgentToolError, match="Not saved: 1 defects would stop play in game"):
        blockers.refuse_saving_over_blockers(base_context)


def test_shipped_land_maps_keep_spawns_clear_of_structures() -> None:
    """Every Team spawn marker on the shipped land skirmish maps stands at least 77 world units outside its team's
    structure footprints (183 markers on 24 maps, 2026-11-13); the rule must flag none of them."""
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    root: Path | None = Path(configured) if configured else None
    if root is None or not (root / "Data").is_dir():
        pytest.skip("No game folder configured; set TEDEDIT_GAME_ROOT to check the shipped land maps")
    game: headless.Game = headless.load_game(root)
    paths: list[str] = game.data.list(SHIPPED_LAND_MAP_GLOB)
    if not paths:
        pytest.skip("Configured game folder contains no shipped land skirmish maps")
    blocked: list[str] = []
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(game.data.read(path), persist_cache=False)
        if document.kind != "land":
            continue
        blocked += [f"{path}: {spawn}" for spawn in sites.find_blocked_spawns(document, headless.provider_for(document, game))]
    assert blocked == []


def test_reinforcement_point_inside_a_structure_is_refused(base_context: AgentContext) -> None:
    place(base_context, BARRACKS, BARRACKS_WORLD)
    with pytest.raises(AgentToolError, match=r"reinforcement point \d+ .* stands 0 world units from its team's structures"):
        place(base_context, REINFORCEMENT_POINT, BARRACKS_WORLD)
    assert place(base_context, REINFORCEMENT_POINT, offset(BARRACKS_WORLD, OPEN_RING_OFFSET_WORLD))


def test_reinforcement_point_ringed_by_structures_is_refused(base_context: AgentContext) -> None:
    for factory_offset in RING_FACTORY_OFFSETS_WORLD:
        place(base_context, HEAVY_FACTORY, offset(RING_CENTRE_WORLD, factory_offset))
    with pytest.raises(AgentToolError, match=r"only \d+% of its 250-unit drop ring is Clear ground outside them"):
        place(base_context, REINFORCEMENT_POINT, RING_CENTRE_WORLD)


def test_check_map_and_save_report_a_crowded_drop_ring(base_context: AgentContext) -> None:
    document: MapDocument = base_context.document
    for name, point in ((BARRACKS, BARRACKS_WORLD), (REINFORCEMENT_POINT, BARRACKS_WORLD)):
        choice: TemplateChoice = next(choice for choice in base_context.provider.choices() if choice.name == name)
        document.place_objects(base_context.provider, choice, [tuple(point)])
    result: ToolResult = run_tool(base_context, "check_map", {})
    rows: list[dict[str, Any]] = [row for row in result.data["findings"] if row["rule"] == blockers.RULE_TEAM_DROP_RING_CROWDED]
    assert len(rows) == 1 and rows[0]["severity"] == "error"
    with pytest.raises(AgentToolError, match="Not saved: 1 defects would stop play in game"):
        blockers.refuse_saving_over_blockers(base_context)


def test_shipped_land_maps_keep_drop_rings_open() -> None:
    """Every Team reinforcement point on the shipped land skirmish maps stands 127 or more world units from its team's
    structures with 69% or more of its drop ring free (51 points, 2026-11-13); the rule must flag none of them."""
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    root: Path | None = Path(configured) if configured else None
    if root is None or not (root / "Data").is_dir():
        pytest.skip("No game folder configured; set TEDEDIT_GAME_ROOT to check the shipped land maps")
    game: headless.Game = headless.load_game(root)
    paths: list[str] = game.data.list(SHIPPED_LAND_MAP_GLOB)
    if not paths:
        pytest.skip("Configured game folder contains no shipped land skirmish maps")
    crowded: list[str] = []
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(game.data.read(path), persist_cache=False)
        if document.kind != "land":
            continue
        rings: tuple[sites.TeamDropRing, ...] = sites.measure_team_drop_rings(document, headless.provider_for(document, game))
        crowded += [f"{path}: {ring}" for ring in rings if ring.is_crowded]
    assert crowded == []
