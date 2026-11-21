"""Regressions for external agent acceptance; fixtures never read real settings."""
import asyncio
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
from mcp import ClientSession, types

from tededit import fields, gamedata, headless, kernel, paint_rules, paths
from tededit.agent import AgentContext, AgentToolError, run_tool
from tededit.agent import tools_render
from tededit.agent.render_host import DeviceUnavailable
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.server import call_tool, tool_schema
from tededit.agent.sessions import SessionTable
from tededit.agent.tools_terrain import AGENT_PATH_PRESETS, EROSION_PRESETS
from tededit.document import MapDocument
from tededit.templates import XmlCatalogue

from gameplay_helpers import record
from test_agent_server import run_with_client
from test_agent_registry import land_context as land_context
from test_agent_gameplay import marker_context as marker_context

SKIRMISH_PLAYERS = 4
TEXTURE_SLOTS = (1, 2, 3)
ASPHALT_TEXTURE = "w_urban_asphalt"
BUNKER_TYPE = "GARRISON_BUNKER_CAPTURABLE"
PRESET_PATH = "DATA/ART/ENVIRONMENT/SUNRISE_CLEAR.TEE"
REFERENCE_PATH = "DATA/ART/MAPS/_MP_LAND_CORELLIA.TED"
SUN_INTENSITY_RATIO = 0.5
REFERENCE_RENDER_SIZE_PX = 64
PROP_POSITION_WORLD = [100., 100.]


@pytest.mark.parametrize("route", ["direct", "server", "mcp"])
def test_background_texture_batch_and_redo(route: str) -> None:
    table: SessionTable = SessionTable(GameFolders)
    session: BackgroundSession = cast(BackgroundSession, table.new_background("land", {"width": 1, "height": 1}))
    document: MapDocument = session.context.document
    # A configured game exercises catalogue attachment, which the sealed run refused.
    session.context.game = cast(headless.Game, Mock(data=Mock(texture_catalog=frozenset({ASPHALT_TEXTURE}))))
    before: bytes = document.preview_bytes
    changes: list[dict[str, object]] = [
        {"name": "terrain.layer_color", "target": {"slot": slot}, "value": ASPHALT_TEXTURE}
        for slot in TEXTURE_SLOTS]
    changes.append({"name": "map.num_players", "value": SKIRMISH_PLAYERS})
    if route == "mcp":
        async def apply_batch(client: ClientSession) -> None:
            reply: types.CallToolResult = await client.call_tool("set_map_fields", {
                "session": session.session_id, "fields": changes})
            assert not reply.is_error, reply.content

        asyncio.run(run_with_client(table, apply_batch))
    elif route == "server":
        call_tool(table, "set_map_fields", {"session": session.session_id, "fields": changes})
    else:
        run_tool(session.context, "set_map_fields", {"fields": changes})
    after: bytes = document.preview_bytes
    assert document.num_players() == SKIRMISH_PLAYERS
    slots: list[dict[str, Any]] = session.call("texture_slots", {}).data["slots"]
    assert all(ASPHALT_TEXTURE in slots[slot]["name"].casefold() for slot in TEXTURE_SLOTS)
    assert sum(ASPHALT_TEXTURE in name.casefold() for name in session.call("map_summary", {}).data["textures"]) == len(TEXTURE_SLOTS)
    assert document.history.entries() == (("Agent: Set map fields",), ())
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == after
    assert document.num_players() == SKIRMISH_PLAYERS
    assert all(ASPHALT_TEXTURE in document.layer_names[slot].casefold() for slot in TEXTURE_SLOTS)
    assert document.undo()
    previous_history: tuple = document.history.entries()
    with pytest.raises(AgentToolError):
        call_tool(table, "set_map_fields", {"session": session.session_id, "fields": [
            *changes, {"name": "map.num_players", "value": "invalid"}]})
    assert document.preview_bytes == before
    assert document.history.entries() == previous_history
    assert document.redo() and document.preview_bytes == after


def test_replacement_keeps_bunker_placement_template(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    placed: int = run_tool(marker_context, "place_objects", {
        "type": BUNKER_TYPE, "positions": [PROP_POSITION_WORLD]}).data["ids"][0]
    assert document.object(placed).has_team_entry
    templates: Any = kernel.import_kernel_module("ted_templates")
    prop_template: Any = templates.Template("PROP_TEST", "land", templates.normalize_record(
        record(1, "PROP_TEST", (0., 0., 0.), owner=0)), False)
    marker_context.provider.index = templates.TemplateIndex(
        marker_context.provider.index.editor_build,
        {**marker_context.provider.index.templates, "PROP_TEST": prop_template})
    prop: int = run_tool(marker_context, "place_objects", {
        "type": "PROP_TEST", "positions": [PROP_POSITION_WORLD]}).data["ids"][0]
    assert not document.object(prop).has_team_entry
    before: bytes = document.preview_bytes
    result: dict[str, Any] = run_tool(marker_context, "edit_objects", {
        "changes": [{"id": prop, "replace_type": BUNKER_TYPE}]}).data
    replacement: int = result["replaced_ids"][prop]
    assert document.object(replacement).type_crc == document.object(placed).type_crc
    assert document.object(replacement).has_team_entry
    after: bytes = document.preview_bytes
    assert document.history.undo_label == "Agent: Edit objects"
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == after


def test_preset_schemas_follow_registries(land_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    assert tool_schema("erode")["properties"]["preset"]["enum"] == list(EROSION_PRESETS)
    assert tool_schema("carve_path")["properties"]["recipe"]["enum"] == list(AGENT_PATH_PRESETS)
    library: paint_rules.Library = paint_rules.Library((paint_rules.RuleSet("Custom paving", (), 0),))
    monkeypatch.setattr(paint_rules, "load", lambda: (library, ()))
    assert tool_schema("auto_paint")["properties"]["preset"]["enum"] == list(library.names())
    for name, arguments, valid in (
        ("erode", {"preset": "Gentle", "iterations": 1}, list(EROSION_PRESETS)),
        ("carve_path", {"recipe": "urban-road", "points": [[0., 0.], [1., 1.]]}, list(paths.PRESETS)),
        ("auto_paint", {"preset": "Urban"}, list(library.names())),
    ):
        with pytest.raises(AgentToolError) as refusal:
            run_tool(land_context, name, arguments)
        assert all(choice in str(refusal.value) for choice in valid)
    library = paint_rules.Library((paint_rules.RuleSet("Changed library", (), 0),))
    assert tool_schema("auto_paint")["properties"]["preset"]["enum"] == list(library.names())


@pytest.mark.parametrize("preset_name", ["sunrise_clear", PRESET_PATH])
def test_environment_names_create_and_update(tmp_path: Path, preset_name: str) -> None:
    source: MapDocument = MapDocument.new("land", patches="1x1")
    source.set_field("env.sun_intensity", {"env": 0}, SUN_INTENSITY_RATIO)
    preset: Path = tmp_path / "game" / PRESET_PATH
    preset.parent.mkdir(parents=True)
    preset.write_bytes(source.export_environment_set())
    game: headless.Game = headless.Game(gamedata.GameData(tmp_path / "game"), {}, XmlCatalogue({}, [], (), {}))
    table: SessionTable = SessionTable(GameFolders)
    table._game, table._game_loaded = game, True
    created: dict[str, Any] = call_tool(table, "new_land_map", {
        "mode": "background", "width_patches": 1, "height_patches": 1, "environment_preset": preset_name}).data
    session: BackgroundSession = cast(BackgroundSession, table.get(created["session"]))
    assert session.context.document.export_environment_set() == source.export_environment_set()
    assert PRESET_PATH in session.call("list_environment_presets", {}).data["presets"]
    document: MapDocument = session.context.document
    document.set_field("env.sun_intensity", {"env": 0}, 1.)
    before: bytes = document.preview_bytes
    session.call("set_environment", {"preset": preset_name})
    assert fields.read_value(document, "env.sun_intensity", {"env": 0}) == SUN_INTENSITY_RATIO
    after: bytes = document.preview_bytes
    assert document.history.undo_label == "Agent: Set environment"
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == after
    with pytest.raises(AgentToolError, match=PRESET_PATH):
        session.call("set_environment", {"preset": "unlisted"})


def test_game_relative_reference_uses_mod_and_saves_only_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base: Path = tmp_path / "game"
    mod: Path = tmp_path / "mod"
    source: MapDocument = MapDocument.new("land", patches="1x1")
    original: bytes = source.preview_bytes
    base_map: Path = base / REFERENCE_PATH
    mod_map: Path = mod / REFERENCE_PATH
    for path in (base_map, mod_map):
        path.parent.mkdir(parents=True)
        path.write_bytes(original)
    source.set_field("map.num_players", None, SKIRMISH_PLAYERS)
    override: bytes = source.preview_bytes
    mod_map.write_bytes(override)
    game: headless.Game = headless.Game(gamedata.GameData(base, mods=(mod,)), {}, XmlCatalogue({}, [], (), {}))
    table: SessionTable = SessionTable(lambda: GameFolders(base, mod))
    table._game, table._game_loaded = game, True
    opened: dict[str, Any] = call_tool(table, "open_map", {"mode": "background", "path": REFERENCE_PATH}).data
    session: BackgroundSession = cast(BackgroundSession, table.get(opened["session"]))
    assert session.context.document.num_players() == SKIRMISH_PLAYERS
    assert session.path is None
    assert session.call("map_summary", {}).data["kind"] == "land"
    assert session.call("read_plane", {"plane": "heights", "rows": [0, 1], "cols": [0, 1]}).data["values"]
    monkeypatch.setattr(tools_render, "render_document", Mock(side_effect=DeviceUnavailable("Offscreen renderer")))
    assert call_tool(table, "render_view", {
        "session": session.session_id, "size": REFERENCE_RENDER_SIZE_PX}).images
    session.call("set_map_fields", {"fields": [{"name": "map.name", "value": "Edited reference"}]})
    with pytest.raises(AgentToolError, match="read-only.*reference.*save_map_as"):
        call_tool(table, "save_map", {"unreviewed_reason": "Save-path regression test", "session": session.session_id})
    target: Path = tmp_path / "user.ted"
    with pytest.raises(AgentToolError, match="derived_from_reference"):
        call_tool(table, "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": session.session_id, "path": str(target)})
    assert not target.exists()
    call_tool(table, "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": session.session_id, "path": str(target),
                                     "derived_from_reference": True})
    assert target.read_bytes() == session.context.document.preview_bytes
    call_tool(table, "save_map", {"unreviewed_reason": "Save-path regression test", "session": session.session_id})
    assert base_map.read_bytes() == original
    assert mod_map.read_bytes() == override


@pytest.mark.parametrize("empty_batch", [False, True])
def test_map_fields_no_op_preserves_redo(empty_batch: bool) -> None:
    table: SessionTable = SessionTable(GameFolders)
    session: BackgroundSession = cast(BackgroundSession, table.new_background("land", {"width": 1, "height": 1}))
    document: MapDocument = session.context.document
    session.call("set_map_fields", {"fields": [{"name": "map.name", "value": "Undo this"}]})
    assert document.undo()
    before: bytes = document.preview_bytes
    history: tuple = document.history.entries()
    changes: list[dict[str, object]] = [] if empty_batch else [
        {"name": "map.num_players", "value": document.num_players()}]
    result: dict[str, Any] = call_tool(table, "set_map_fields", {
        "session": session.session_id, "fields": changes}).data
    assert result["changed"] is False
    assert document.preview_bytes == before
    assert document.history.entries() == history
    assert document.redo()
