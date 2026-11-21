"""Environment transactions and session lighting-on-save policy; no real settings are read."""
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock
from xml.etree.ElementTree import Element

import numpy as np
import pytest

from tededit import definitions, fields, headless, kernel, lint
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool, tools_check
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.server import call_tool
from tededit.agent.sessions import SessionTable
from tededit.agent.tools_environment import RECTANGULAR_LIGHTING_REASON, SPACE_LIGHTING_REASON
from tededit.document import MapDocument, SaveResult
from tededit.templates import XmlCatalogue

from test_d3d_sky import game_files
from test_document_save import make_map as make_map
from test_agent_registry import land_context as land_context

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

SUN_INTENSITY_RATIO = 0.5
SKYDOME_NAME = "Temperate_Sky"
BAKE_GRID_VERTICES = 5
BAKE_BRUSH_RADIUS_WORLD = 35.
BAKE_BRUSH_STRENGTH_WORLD = 25.
BAKE_BRUSH_CENTRE_WORLD = [40., 40.]
SKIRMISH_PLAYER_COUNT = 4
SLOT_TEXTURE_NAME = "urban_paving"
SLOT_NORMAL_NAME = SLOT_TEXTURE_NAME + "_bc"
WATER_TABLE_HEIGHT_WORLD_UNITS = 25.0


def test_map_fields_assign_slots_and_players_atomically(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    document.texture_catalog = frozenset({SLOT_TEXTURE_NAME, SLOT_NORMAL_NAME})
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(land_context, "set_map_fields", {"fields": [
        {"name": "terrain.layer_color", "target": {"slot": 0}, "value": SLOT_TEXTURE_NAME},
        {"name": "terrain.water_table_height", "value": WATER_TABLE_HEIGHT_WORLD_UNITS},
        {"name": "map.num_players", "value": SKIRMISH_PLAYER_COUNT},
        {"name": "map.planet_name", "target": None, "value": "Bespin"}]})
    assert result.data["changed"]
    assert document.num_players() == SKIRMISH_PLAYER_COUNT
    assert fields.read_value(document, "terrain.layer_normal", {"slot": 0}) == SLOT_NORMAL_NAME
    assert fields.read_value(document, "terrain.water_table_height") == WATER_TABLE_HEIGHT_WORLD_UNITS
    assert fields.read_value(document, "map.planet_name") == "Bespin"
    assert SLOT_TEXTURE_NAME in run_tool(land_context, "texture_slots", {}).data["slots"][0]["name"].casefold()
    assert SLOT_TEXTURE_NAME in run_tool(land_context, "map_summary", {}).data["textures"][0].casefold()
    assert document.history.entries() == (("Agent: Set map fields",), ())
    assert document.undo()
    assert document.preview_bytes == before


@pytest.mark.parametrize("change", [
    {"name": "map.num_players", "value": "four"},
    {"name": "map.unknown", "value": 1},
    {"name": "env.sun_intensity", "value": 1},
    {"name": "camera.target", "value": [0, 0, 0]},
    {"name": "terrain.width", "value": 1},
    {"name": "map.world_width", "value": 1},
    {"name": "map.world_height", "value": 1},
    {"name": "terrain.layer_color", "target": {"slot": 0}, "value": ["invalid"]},
    {"name": "terrain.layer_color", "target": {"slot": -1}, "value": SLOT_TEXTURE_NAME},
])
def test_map_fields_refuse_invalid_batches_without_changes(
    land_context: AgentContext, change: dict[str, object],
) -> None:
    document: MapDocument = land_context.document
    document.texture_catalog = frozenset({SLOT_TEXTURE_NAME})
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError):
        run_tool(land_context, "set_map_fields", {"fields": [
            {"name": "map.planet_name", "value": "Bespin"}, change]})
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())


def test_field_discovery_includes_targets_types_values(land_context: AgentContext) -> None:
    rows: list[dict[str, object]] = run_tool(land_context, "environment_fields", {}).data["fields"]
    slot: dict[str, object] = next(row for row in rows if row["name"] == "terrain.layer_color")
    assert slot["target"] == {"slot": 0}
    assert slot["type"]
    assert slot["value"] == fields.read_value(land_context.document, "terrain.layer_color", {"slot": 0})
    assert any(row["name"] == "map.num_players" and row["target"] is None for row in rows)
    assert not any(str(row["name"]).startswith("camera.") for row in rows)


def test_terrain_texture_listing_reuses_game_and_mod_catalogue(land_context: AgentContext, tmp_path: Path) -> None:
    from tededit.gamedata import GameData

    base: Path = tmp_path / "game"
    mod: Path = tmp_path / "mod"
    for root, name in ((base, "urban_paving.dds"), (base, "desert.tga"), (mod, "urban_mod.tga")):
        texture: Path = root / "Data/Art/Textures" / name
        texture.parent.mkdir(parents=True, exist_ok=True)
        texture.write_bytes(b"catalogue only")
    catalogue: GameData = GameData(base, mods=(mod,), cache_root=tmp_path / "cache")
    land_context.game = headless.Game(catalogue, {}, land_context.provider.xml)
    before: bytes = land_context.document.preview_bytes
    assert run_tool(land_context, "list_terrain_textures", {"filter": "URBAN"}).data["textures"] == [
        "urban_mod", "urban_paving"]
    assert run_tool(land_context, "list_terrain_textures", {"filter": "missing"}).data["textures"] == []
    assert "desert" in run_tool(land_context, "list_terrain_textures", {}).data["textures"]
    assert land_context.document.preview_bytes == before
    assert land_context.document.history.entries() == ((), ())


def test_map_fields_set_space_metadata() -> None:
    document: MapDocument = MapDocument.new("space", extent="1000x1000")
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    run_tool(context, "set_map_fields", {"fields": [
        {"name": "map.num_players", "value": SKIRMISH_PLAYER_COUNT},
        {"name": "map.planet_name", "value": "Bespin"}]})
    assert document.num_players() == SKIRMISH_PLAYER_COUNT
    assert fields.read_value(document, "map.planet_name") == "Bespin"
    discovery: ToolResult = run_tool(context, "environment_fields", {})
    assert discovery.data["count"] == 1
    assert discovery.data["current"] == 0
    assert next(row["value"] for row in discovery.data["fields"]
                if row["name"] == "map.num_players") == SKIRMISH_PLAYER_COUNT


def test_environment_fields_are_one_undo_entry(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(land_context, "set_environment", {"fields": {
        "env.sun_intensity": SUN_INTENSITY_RATIO, "env.skydome_primary": SKYDOME_NAME}})
    assert result.data["changed"]
    assert fields.read_value(document, "env.sun_intensity", {"env": 0}) == SUN_INTENSITY_RATIO
    assert fields.read_value(document, "env.skydome_primary", {"env": 0}) == SKYDOME_NAME
    assert document.history.entries() == (("Agent: Set environment",), ())
    assert document.undo()
    assert document.preview_bytes == before


def test_invalid_environment_rolls_back_prior_fields(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError):
        run_tool(land_context, "set_environment", {"fields": {"env.sun_intensity": SUN_INTENSITY_RATIO,
                                                              "env.skydome_primary": ["invalid"]}})
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())
    with pytest.raises(AgentToolError, match="must start with env"):
        run_tool(land_context, "set_environment", {"fields": {"map.name": "wrong"}})


@pytest.mark.parametrize("slot", ["primary", "secondary"])
def test_skydome_updates_requested_slot(land_context: AgentContext, slot: str) -> None:
    land_context.game = headless.Game(game_files(**{
        "DATA/XML/TEST_SKY.XML": f'<Skydomes><Land{slot.title()}Skydome Name="{SKYDOME_NAME}"/></Skydomes>'.encode()
    }), {}, land_context.provider.xml)
    run_tool(land_context, "set_skydome", {"name": SKYDOME_NAME, "slot": slot})
    assert fields.read_value(land_context.document, f"env.skydome_{slot}", {"env": 0}) == SKYDOME_NAME.upper()
    assert land_context.document.history.entries() == (("Agent: Set skydome",), ())


def test_presets_without_game_are_read_only(land_context: AgentContext) -> None:
    before: bytes = land_context.document.preview_bytes
    result: ToolResult = run_tool(land_context, "list_environment_presets", {})
    assert result.data["presets"] == []
    assert result.data["skydomes"] == []
    assert result.data["environments"][0]["environment"] == 0
    assert land_context.document.preview_bytes == before
    assert land_context.document.history.entries() == ((), ())


def test_presets_list_game_sets_and_kind_specific_skydomes(
    land_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game_files: Mock = Mock()
    game_files.list.return_value = ["DATA/ART/ENVIRONMENT/Temperate.TEE"]
    catalogue: XmlCatalogue = XmlCatalogue({}, [], (), {"land": (), "space": ()})
    land_context.game = headless.Game(game_files, {}, catalogue)
    parsed: definitions.ParsedXml = definitions.ParsedXml({}, {
        "LAND_SKY": Element("LandPrimarySkydome", {"Name": "LAND_SKY"}),
        "LAND_STARS": Element("LandSecondarySkydome", {"Name": "LAND_STARS"}),
        "SPACE_SKY": Element("SpacePrimarySkydome", {"Name": "SPACE_SKY"}),
    }, {})
    monkeypatch.setattr(definitions, "parsed_xml", Mock(return_value=parsed))
    result: ToolResult = run_tool(land_context, "list_environment_presets", {})
    assert result.data["presets"] == game_files.list.return_value
    assert result.data["skydomes"] == [{"name": "LAND_SKY", "slot": "primary"},
                                        {"name": "LAND_STARS", "slot": "secondary"}]
    assert land_context.document.history.entries() == ((), ())


def test_bake_lighting_is_per_session_save_policy(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    other: AgentContext = AgentContext(document, None, land_context.provider)
    before: bytes = document.preview_bytes
    run_tool(land_context, "bake_lighting", {"on": True})
    assert land_context.save_options.recompute_lighting
    assert not other.save_options.recompute_lighting
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())
    run_tool(land_context, "bake_lighting", {"on": False})
    assert not land_context.save_options.recompute_lighting


@pytest.mark.parametrize("kind,size,reason", [
    ("land", "1x2", RECTANGULAR_LIGHTING_REASON),
    ("space", "5000x5000", SPACE_LIGHTING_REASON),
])
def test_bake_lighting_refuses_unsupported_maps(kind: str, size: str, reason: str) -> None:
    document: MapDocument = (MapDocument.new(kind, patches=size) if kind == "land"
                             else MapDocument.new(kind, extent=size))
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError) as failure:
        run_tool(context, "bake_lighting", {"on": True})
    assert str(failure.value) == reason
    assert not context.save_options.recompute_lighting
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())
    run_tool(context, "bake_lighting", {"on": False})


@pytest.mark.parametrize("save_as", [False, True])
def test_session_saves_forward_bake_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save_as: bool) -> None:
    table: SessionTable = SessionTable(GameFolders)
    session: BackgroundSession = table.new_background("land", {"width": 1, "height": 1})
    target: Path = tmp_path / "lighting.ted"
    session.context.document.set_field("map.name", None, "Lighting save")
    session.context.document.save_copy(target)
    session.call("bake_lighting", {"on": True})
    operation: Mock = Mock(wraps=getattr(session.context.document, "save_copy" if save_as else "save"))
    monkeypatch.setattr(session.context.document, "save_copy" if save_as else "save", operation)
    arguments: dict[str, object] = {"session": session.session_id}
    if save_as:
        arguments["path"] = str(tmp_path / "copy.ted")
    call_tool(table, "save_map_as" if save_as else "save_map", {**arguments, "unreviewed_reason": "Bake regression test"})
    expected: dict[str, bool] = {"backup": True, "recompute_lighting": True}
    if not save_as:
        expected["bake_when_clean"] = True
    assert operation.call_args.kwargs == expected


@pytest.mark.parametrize("name,slot", [("Evening_Desert_Sk", "primary"),
                                      ("Star_Backdrop", "primary"), ("Evening_Desert_Sky", "secondary")])
def test_skydome_refuses_unknown_or_wrong_category(land_context: AgentContext, name: str, slot: str) -> None:
    land_context.game = headless.Game(game_files(), {}, land_context.provider.xml)
    before: bytes = land_context.document.preview_bytes
    with pytest.raises(AgentToolError, match="Unknown land .* skydome") as refusal:
        run_tool(land_context, "set_skydome", {"name": name, "slot": slot})
    if slot == "primary":
        assert "EVENING_DESERT_SKY" in str(refusal.value)
    assert land_context.document.preview_bytes == before
    run_tool(land_context, "set_skydome", {"name": "", "slot": slot})
    assert fields.read_value(land_context.document, f"env.skydome_{slot}", {"env": 0}) is None


@pytest.mark.parametrize("state", ["clean", "sidecar", "dirty"])
def test_save_map_actually_bakes_light(
    make_map: Callable[..., tuple[MapDocument, bytes]], state: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument
    document, _raw = make_map(BAKE_GRID_VERTICES, BAKE_GRID_VERTICES, lighting=True)
    original_read: Callable[..., object] = fields.read_value

    def read_named_fixture(document: MapDocument, name: str, target: dict[str, object] | None = None) -> object:
        # The lighting fixture deliberately omits the map metadata header.
        return "Bake test" if name == "map.name" else original_read(document, name, target)

    monkeypatch.setattr(fields, "read_value", read_named_fixture)
    before: np.ndarray = document.light.copy()
    assert not document.dirty
    if state == "sidecar":
        run_tool(AgentContext(document, None, headless.provider_for(document, None)),
                 "set_symmetry_mode", {"mode": "X"})
        assert document.dirty and not document.map_dirty
    elif state == "dirty":
        run_tool(AgentContext(document, None, headless.provider_for(document, None)), "sculpt", {
            "op": "raise", "centre": BAKE_BRUSH_CENTRE_WORLD, "radius": BAKE_BRUSH_RADIUS_WORLD,
            "strength": BAKE_BRUSH_STRENGTH_WORLD})
        assert document.map_dirty
    table: SessionTable = SessionTable(GameFolders)
    session: BackgroundSession = BackgroundSession("bake-test", document, None)
    table.sessions[session.session_id] = session
    session.call("bake_lighting", {"on": True})
    result: ToolResult = call_tool(table, "save_map", {"unreviewed_reason": "Save-path regression test", "session": session.session_id})
    assert result.data["written"]
    assert not np.array_equal(document.light, before)
    np.testing.assert_array_equal(kernel.load_map(document.path).light, document.light)


def test_editor_save_of_a_clean_map_stays_a_no_op_with_recompute_lighting(
    make_map: Callable[..., tuple[MapDocument, bytes]],
) -> None:
    document: MapDocument
    document, raw = make_map(BAKE_GRID_VERTICES, BAKE_GRID_VERTICES, lighting=True)
    result: SaveResult = document.save(recompute_lighting=True)
    assert not result.written
    assert document.path.read_bytes() == raw


@pytest.mark.parametrize("kind", ["land", "space"])
@pytest.mark.parametrize("game_path", [False, True])
def test_copy_environment_fields_and_undo(
    tmp_path: Path, kind: str, game_path: bool,
) -> None:
    source: MapDocument = MapDocument.new(kind)
    source.set_field("env.sun_intensity", {"env": 0}, SUN_INTENSITY_RATIO)
    source.set_field("env.skydome_primary", {"env": 0}, SKYDOME_NAME)
    if kind == "land":
        source.add_environment()
        source.set_field("env.weather", {"env": 1}, "Rain")
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(source.preview_bytes)
    document: MapDocument = MapDocument.new(kind)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    reference_map: str = str(reference)
    if game_path:
        reference_map = "DATA/ART/MAPS/REFERENCE.TED"
        context.game = headless.Game(game_files(**{reference_map: source.preview_bytes}), {}, context.provider.xml)
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(context, "copy_environment", {"reference_map": reference_map})
    assert result.data["changed"]
    for field in fields.list_fields(source):
        if field.name.startswith("env."):
            for target in field.targets:
                assert fields.read_value(document, field.name, target) == fields.read_value(source, field.name, target)
    if kind == "land":
        assert document.export_environment_set() == source.export_environment_set()
    after: bytes = document.preview_bytes
    assert document.history.entries() == (("Agent: Copy environment",), ())
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == after
    assert reference.read_bytes() == source.preview_bytes


@pytest.mark.parametrize("kind", ["land", "space"])
def test_copy_environment_refuses_kind_mismatch_without_history(tmp_path: Path, kind: str) -> None:
    source: MapDocument = MapDocument.new("space" if kind == "land" else "land")
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(source.preview_bytes)
    document: MapDocument = MapDocument.new(kind)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match=f"Cannot copy .* onto a {kind} map"):
        run_tool(context, "copy_environment", {"reference_map": str(reference)})
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())


def test_copy_environment_background_session(tmp_path: Path) -> None:
    source: MapDocument = MapDocument.new("land")
    source.add_environment()
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(source.preview_bytes)
    session: BackgroundSession = SessionTable(GameFolders).new_background("land", {"width": 1, "height": 1})
    before: bytes = session.context.document.preview_bytes
    session.call("copy_environment", {"reference_map": str(reference)})
    assert session.context.document.export_environment_set() == source.export_environment_set()
    assert session.context.document.undo()
    assert session.context.document.preview_bytes == before


def test_fog_advisory_includes_inactive_records(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    document.add_environment()
    document.set_field("env.fog_enabled", {"env": 0}, 1)
    document.set_field("env.fog_enabled", {"env": 1}, 0)
    before: bytes = document.preview_bytes
    findings: list[dict[str, object]] = run_tool(land_context, "check_map", {}).data["findings"]
    advisories: list[dict[str, object]] = [row for row in findings if row["rule"] == tools_check.FOG_DISABLED_RULE]
    assert len(advisories) == 1 and "Environment 1" in str(advisories[0]["message"])
    assert document.preview_bytes == before


@pytest.mark.parametrize("kind", ["land", "space"])
def test_environment_singleton_and_fog_advisories_apply_only_to_land(kind: str) -> None:
    document: MapDocument = MapDocument.new(kind)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    document.set_field("env.fog_enabled", {"env": 0}, 0)
    findings: list[dict[str, object]] = run_tool(context, "check_map", {}).data["findings"]
    rules: set[str] = {str(row["rule"]) for row in findings}
    advisory_rules: set[str] = {tools_check.SINGLE_ENVIRONMENT_RULE, tools_check.FOG_DISABLED_RULE}
    assert rules & advisory_rules == (advisory_rules if kind == "land" else set())


def test_editor_lint_rules_are_unchanged() -> None:
    assert lint.RULES[-1] == "C12"


@pytest.mark.parametrize("kind", ["land", "space"])
def test_copy_environment_identical_reference_keeps_history(tmp_path: Path, kind: str) -> None:
    document: MapDocument = MapDocument.new(kind)
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(document.preview_bytes)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    result: ToolResult = run_tool(context, "copy_environment", {"reference_map": str(reference)})
    assert not result.data["changed"]
    assert document.history.entries() == ((), ())


def test_copy_space_environment_includes_reference_name(tmp_path: Path) -> None:
    source: MapDocument = MapDocument.new("space")
    source.set_field("env.sun_intensity", {"env": 0}, SUN_INTENSITY_RATIO)
    reference: Path = tmp_path / "reference.ted"
    # The adapter name writer also supports a space reference.
    reference.write_bytes(source.preview_bytes.replace(b"Environment 1", b"Reference sky"))
    document: MapDocument = MapDocument.new("space")
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    before: bytes = document.preview_bytes
    run_tool(context, "copy_environment", {"reference_map": str(reference)})
    assert fields.read_value(document, "env.name", {"env": 0}) == "Reference sky"
    assert fields.read_value(document, "env.sun_intensity", {"env": 0}) == SUN_INTENSITY_RATIO
    assert document.preview_bytes != before
    assert len(document.history.entries()[0]) == 1


@pytest.mark.parametrize("source", ["document", "history"])
def test_copy_environment_notification_failure_reports_committed_edit(
    land_context: AgentContext, tmp_path: Path, source: str,
) -> None:
    reference_document: MapDocument = MapDocument.new("land")
    reference_document.add_environment()
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(reference_document.preview_bytes)
    document: MapDocument = land_context.document
    before: bytes = document.preview_bytes

    def _on_document_changed(*arguments: object) -> None:
        raise RuntimeError("listener broke")

    callbacks: list[Callable[..., None]] = document.callbacks if source == "document" else document.history.callbacks
    callbacks.append(_on_document_changed)
    result: ToolResult = run_tool(land_context, "copy_environment", {"reference_map": str(reference)})
    callbacks.remove(_on_document_changed)
    assert result.data["changed"]
    assert result.warning == "RuntimeError: listener broke"
    assert document.history.entries() == (("Agent: Copy environment",), ())
    assert document.undo() and document.preview_bytes == before
