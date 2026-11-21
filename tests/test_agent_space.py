"""Analytic space tool checks with synthetic game XML; profiles are isolated by conftest."""
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from tededit import fields, headless
from tededit.agent import AgentContext, AgentToolError, TOOLS, ToolResult, ToolSpec, run_tool
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.server import call_tool
from tededit.agent.sessions import SessionTable
from tededit.agent.tools_space import DensityInputs, DensityPreview, capture_density_fill
from tededit.document import MapDocument
from tededit.d3d import sky
from tededit.templates import TemplateProvider

from gameplay_helpers import space_provider_for
from test_d3d_sky import game_files

MAP_EXTENT_WORLD = 5000.
INNER_RADIUS_WORLD = 100.
OUTER_RADIUS_WORLD = 400.
MIN_Z_OFFSET_WORLD = -25.
MAX_Z_OFFSET_WORLD = 50.
SMALL_ROCK_DEPTH_WORLD = -20.
POLYGON_COUNT = 16
POLYGON_HALF_SIDE_WORLD = 200.
DEFAULT_PLANET_Y_WORLD = 1050.
DEFAULT_PLANET_Z_WORLD = -4000.
POLYGON_WORLD = [[-200., -200.], [200., -200.], [200., 200.], [-200., 200.]]
FILL_ARGUMENTS: dict[str, object] = {
    "shape": {"kind": "ring", "centre": [0., 0.], "inner": INNER_RADIUS_WORLD, "outer": OUTER_RADIUS_WORLD},
    "types_with_weights": [{"type": "Asteroid Small", "weight": 1}], "density": 1., "seed": 17,
}


def space_provider(document: MapDocument) -> TemplateProvider:
    provider: TemplateProvider = space_provider_for(document)
    provider.xml = replace(provider.xml, offered={"land": (), "space": tuple(provider.xml.definitions)})
    return provider


@pytest.fixture
def space_context() -> AgentContext:
    document: MapDocument = MapDocument.new("space", extent=f"{MAP_EXTENT_WORLD:g}x{MAP_EXTENT_WORLD:g}")
    provider: TemplateProvider = space_provider(document)
    return AgentContext(document, headless.Game(game_files(**{
        "DATA/XML/SPACEPRIMARYSKYDOMES.XML": b'<SpacePrimarySkydomes><SpacePrimarySkydome Name="Space_Nebula">'
            b'<Space_Model_Name>w_sky_test.alo</Space_Model_Name>'
            b'</SpacePrimarySkydome></SpacePrimarySkydomes>'}), {}, provider.xml), provider)


def test_ring_fill_stays_between_radii_and_undoes(space_context: AgentContext) -> None:
    document: MapDocument = space_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(space_context, "density_fill", FILL_ARGUMENTS)
    assert result.data["count"] > 0
    points: np.ndarray = np.array([document.object(oid).position for oid in result.data["ids"]])
    radii: np.ndarray = np.linalg.norm(points[:, :2], axis=1)
    assert np.all(radii >= INNER_RADIUS_WORLD)
    assert np.all(radii <= OUTER_RADIUS_WORLD)
    assert np.all(points[:, 2] == 0.)
    assert document.history.entries() == (("Agent: Density fill",), ())
    assert document.undo()
    assert document.preview_bytes == before
    repeated: ToolResult = run_tool(space_context, "density_fill", FILL_ARGUMENTS)
    np.testing.assert_array_equal(points, [document.object(oid).position for oid in repeated.data["ids"]])


def test_polygon_has_analytic_count_and_counts_existing(space_context: AgentContext) -> None:
    arguments: dict[str, object] = {**FILL_ARGUMENTS, "shape": {"kind": "polygon", "points": POLYGON_WORLD}}
    result: ToolResult = run_tool(space_context, "density_fill", arguments)
    assert result.data["count"] == result.data["target"] == POLYGON_COUNT
    points: np.ndarray = np.array([space_context.document.object(oid).position[:2] for oid in result.data["ids"]])
    assert np.all(np.abs(points) <= POLYGON_HALF_SIDE_WORLD)
    history: tuple = space_context.document.history.entries()
    repeated: ToolResult = run_tool(space_context, "density_fill", arguments)
    assert repeated.data["count"] == 0
    assert repeated.data["existing"] == POLYGON_COUNT
    assert space_context.document.history.entries() == history


def test_z_spread_bounds_and_independent_random_stream(space_context: AgentContext) -> None:
    zero: DensityPreview = TOOLS["density_fill"].compute(capture_density_fill(space_context, FILL_ARGUMENTS))
    spread: DensityPreview = TOOLS["density_fill"].compute(capture_density_fill(space_context, {
        **FILL_ARGUMENTS, "z_spread": [MIN_Z_OFFSET_WORLD, MAX_Z_OFFSET_WORLD]}))
    assert spread.positions == zero.positions
    assert spread.headings == zero.headings
    assert spread.choices == zero.choices
    assert len(spread.zs) > 0
    assert all(SMALL_ROCK_DEPTH_WORLD + MIN_Z_OFFSET_WORLD <= z <= SMALL_ROCK_DEPTH_WORLD + MAX_Z_OFFSET_WORLD
               for z in spread.zs)
    result: ToolResult = TOOLS["density_fill"].commit(space_context, spread)
    assert [space_context.document.object(oid).position[2] for oid in result.data["ids"]] == list(spread.zs)


def test_compute_does_not_write_and_stale_commit_refuses(space_context: AgentContext) -> None:
    before: bytes = space_context.document.preview_bytes
    preview: DensityPreview = TOOLS["density_fill"].compute(capture_density_fill(space_context, FILL_ARGUMENTS))
    assert space_context.document.preview_bytes == before
    assert space_context.document.history.entries() == ((), ())
    TOOLS["density_fill"].commit(space_context, preview)
    with pytest.raises(AgentToolError, match="The map changed while this ran; try again"):
        TOOLS["density_fill"].commit(space_context, preview)


def test_builtin_palette_matches_explicit_weights(space_context: AgentContext) -> None:
    palettes: ToolResult = run_tool(space_context, "list_palettes", {})
    first: dict[str, object] = palettes.data["palettes"][0]
    arguments: dict[str, object] = {key: value for key, value in FILL_ARGUMENTS.items() if key != "types_with_weights"}
    builtin: DensityPreview = TOOLS["density_fill"].compute(capture_density_fill(space_context, {**arguments, "palette": first["name"]}))
    weighted: DensityPreview = TOOLS["density_fill"].compute(capture_density_fill(space_context, {
        **arguments, "types_with_weights": first["types_with_weights"]}))
    assert builtin == weighted


@pytest.mark.parametrize("changes,reason", [
    ({"shape": {"kind": "ring", "centre": [0., 0.], "inner": 500., "outer": 100.}}, "inner radius"),
    ({"shape": {"kind": "polygon", "points": [[0., 0.], [10., 0.], [20., 0.]]}}, "encloses no area"),
    ({"z_spread": [50., -50.]}, "Z spread is empty"),
    ({"types_with_weights": [{"type": "Asteroid Smal", "weight": 1}]}, "closest types"),
    ({"palette": "missing"}, "either palette or types_with_weights"),
    ({"density": -1.}, "at least 0"),
    ({"density": 1000000.}, "lower the density"),
])
def test_invalid_fill_is_atomic(space_context: AgentContext, changes: dict[str, object], reason: str) -> None:
    before: bytes = space_context.document.preview_bytes
    with pytest.raises(AgentToolError, match=reason):
        run_tool(space_context, "density_fill", {**FILL_ARGUMENTS, **changes})
    assert space_context.document.preview_bytes == before
    assert space_context.document.history.entries() == ((), ())


def test_backdrop_defaults_and_rollback(space_context: AgentContext) -> None:
    document: MapDocument = space_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(space_context, "set_backdrop", {
        "backdrop": "SPACE_NEBULA", "planets": [{"type": "Alderaan_Backdrop_Large"}]})
    assert fields.read_value(document, "env.skydome_primary", {"env": 0}) == "SPACE_NEBULA"
    assert document.object(result.data["ids"][0]).position == (0., DEFAULT_PLANET_Y_WORLD, DEFAULT_PLANET_Z_WORLD)
    assert document.history.entries() == (("Agent: Set backdrop",), ())
    assert document.undo()
    assert document.preview_bytes == before
    history: tuple = document.history.entries()
    with pytest.raises(AgentToolError, match="outside the map"):
        run_tool(space_context, "set_backdrop", {"backdrop": "Other", "planets": [
            {"type": "Alderaan_Backdrop_Large"}, {"type": "Moon_Small", "distance": 100.}]})
    assert document.preview_bytes == before
    assert document.history.entries() == history


def test_backdrop_uses_xml_types_outside_object_browser(space_context: AgentContext) -> None:
    space_context.provider.xml = replace(space_context.provider.xml, offered={"land": (), "space": ()})
    assert space_context.provider.choices() == []
    result: ToolResult = run_tool(space_context, "set_backdrop", {
        "backdrop": "SPACE_NEBULA", "planets": [{"type": "Alderaan_Backdrop_Large"}]})
    assert len(result.data["ids"]) == 1
    assert result.data["changed"]


def test_new_space_map_with_fields_backdrop_and_markers_passes_check(space_context: AgentContext) -> None:
    table: SessionTable = SessionTable(GameFolders)
    created: ToolResult = call_tool(table, "new_space_map", {
        "mode": "background", "width": MAP_EXTENT_WORLD, "height": MAP_EXTENT_WORLD})
    session: BackgroundSession = cast(BackgroundSession, table.get(created.data["session"]))
    session.context.provider = space_provider(session.context.document)
    session.context.game = space_context.game
    session.call("density_fill", {**FILL_ARGUMENTS, "z_spread": [0., 0.]})
    session.call("set_backdrop", {"backdrop": "SPACE_NEBULA", "planets": [{"type": "Alderaan_Backdrop_Large"}]})
    dome: sky.DomeType | None = sky.find_dome_type(session.context.game.data, "space", 0, "SPACE_NEBULA")
    assert dome is not None and dome.model == "w_sky_test.alo"
    assert session.context.game.data.exists("DATA/ART/MODELS/" + dome.model)
    for player, x_world in enumerate((-1500., 1500.)):
        for kind in ("start", "spawn"):
            session.call("place_marker", {"kind": kind, "position": [x_world, 0.], "player": player})
    session.call("place_marker", {"kind": "mining", "position": [0., -1000.]})
    session.call("place_marker", {"kind": "slot", "position": [0., 1000.]})
    session.call("place_marker", {"kind": "defender", "position": [0., 1200.]})
    result: ToolResult = session.call("check_map", {})
    assert [finding for finding in result.data["findings"] if finding["severity"] == "error"] == []
    guides: ToolResult = session.call("space_guides", {})
    assert len(guides.data["guides"]) == 2
    assert all(guide["end"] == [0., 0.] for guide in guides.data["guides"])


def test_space_only_tool_refuses_land() -> None:
    document: MapDocument = MapDocument.new("land", patches="1x1")
    context: AgentContext = AgentContext(document, None, space_provider_for(document))
    for name, arguments in (("density_fill", FILL_ARGUMENTS), ("space_guides", {}),
                             ("set_backdrop", {"backdrop": "", "planets": []})):
        with pytest.raises(AgentToolError, match="requires a space map"):
            run_tool(context, name, arguments)


def test_density_worker_uses_snapshot_after_live_inputs_change(space_context: AgentContext) -> None:
    specification: ToolSpec = TOOLS["density_fill"]
    arguments: dict[str, object] = {**FILL_ARGUMENTS, "z_spread": [MIN_Z_OFFSET_WORLD, MAX_Z_OFFSET_WORLD]}
    snapshot: DensityInputs = specification.capture(space_context, arguments)
    expected: DensityPreview = specification.compute(snapshot)
    run_tool(space_context, "density_fill", FILL_ARGUMENTS)
    run_tool(space_context, "set_playable_bounds", {"rect": [
        [-INNER_RADIUS_WORLD, -INNER_RADIUS_WORLD], [INNER_RADIUS_WORLD, INNER_RADIUS_WORLD]]})
    space_context.provider.xml = None
    arguments["z_spread"][:] = [0., 0.]
    changed: DensityPreview = specification.compute(snapshot)
    assert changed == expected
    with pytest.raises(AgentToolError, match="The map changed while this ran"):
        specification.commit(space_context, changed)


def test_background_types_discover_hidden_planets_and_defaults(space_context: AgentContext) -> None:
    space_context.provider.xml = replace(space_context.provider.xml, offered={"land": (), "space": ()})
    before: bytes = space_context.document.preview_bytes
    catalogue: ToolResult = run_tool(space_context, "list_backdrop_types", {})
    planet: dict[str, object] = next(item for item in catalogue.data["types"] if item["name"] == "Alderaan_Backdrop_Large")
    assert planet["defaults"]["bearing"] == 0.
    assert space_context.document.preview_bytes == before
    assert space_context.document.history.entries() == ((), ())
    placed: ToolResult = run_tool(space_context, "set_backdrop", {
        "backdrop": "SPACE_NEBULA", "planets": [{"type": planet["name"]}]})
    run_tool(space_context, "set_backdrop", {"backdrop": "", "planets": []})
    assert space_context.document.object(placed.data["ids"][0]) is not None
    run_tool(space_context, "edit_objects", {"changes": [{"id": placed.data["ids"][0], "delete": True}]})
    assert not space_context.document.objects


def test_unknown_backdrop_is_atomic(space_context: AgentContext) -> None:
    before: bytes = space_context.document.preview_bytes
    with pytest.raises(AgentToolError, match="SPACE_NEBULA"):
        run_tool(space_context, "set_backdrop", {
            "backdrop": "Space_Nebul", "planets": [{"type": "Alderaan_Backdrop_Large"}]})
    assert space_context.document.preview_bytes == before
