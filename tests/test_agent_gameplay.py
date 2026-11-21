"""Analytic agent gameplay edits on synthetic maps; no application settings are used."""
from typing import Any

import numpy as np
import pytest

from tededit import gameplay, kernel, sidecar
from tededit.agent import AgentContext, AgentToolError, TOOLS, ToolResult, run_tool
from tededit.agent import reference, tools_gameplay
from tededit.agent.tools_gameplay import list_marker_kinds, stored_symmetry_mode
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

from gameplay_helpers import catalogue, crc, gameplay_map, record
from test_agent_registry import land_context as land_context
from test_document_save import fx

MARKER_POSITION_WORLD = [100., 120.]
MAP_EXTENT_WORLD = 640.
BOUNDS_WORLD = [[40., 60.], [600., 580.]]
# BOUNDS_WORLD on the 620 wu 1x1 map sits 40, 60, 20 and 40 in from its edges; the departed one moves min_y in by 60.
MATCHING_REFERENCE_INSET: reference.PlayableInset = reference.PlayableInset(40., 60., 20., 40.)
DEPARTED_REFERENCE_INSET: reference.PlayableInset = reference.PlayableInset(40., 120., 20., 40.)
SOURCE_HEIGHT_COUNTS = 100
EXPECTED_CLEAR_ZONES = 4
FIRST_INTERIOR_CELL = 2
LAST_INTERIOR_CELL = 30
EXPECTED_INTERIOR_CELLS = 29 * 29
UNSUPPORTED_BASE_TEAM_INDEX = 3
MARKER_NAMES = (
    "Team_00_Base_Position_Marker", "Team_01_Base_Position_Marker",
    "Team_00_Spawn_Point_Marker", "Team_00_Reinforcement_Point_Plus2_Cap", "Reinforcement_Point",
    "Team_00_Buildpads_Position",
    "Garrison_Bunker_Capturable", "Skirmish_Build_Pad",
    "Mineral_Extractor_Pad", "Defending Forces Position", "Space Station Position",
)


def test_missing_team_base_explains_shared_bases_and_spawns(marker_context: AgentContext) -> None:
    before: bytes = marker_context.document.preview_bytes
    with pytest.raises(AgentToolError) as failure:
        run_tool(marker_context, "place_marker", {"kind": "start", "player": UNSUPPORTED_BASE_TEAM_INDEX,
                                                   "position": MARKER_POSITION_WORLD})
    message: str = str(failure.value)
    assert "players share their team base" in message
    assert "Team_00 and Team_01" in message
    assert "Spawn_Point_Marker" in message
    assert "reference_profile" in message
    assert marker_context.document.preview_bytes == before
    assert marker_context.document.history.entries() == ((), ())


@pytest.fixture
def marker_context() -> AgentContext:
    document: MapDocument = gameplay_map()
    format_module: Any = kernel.import_kernel_module("ted_format")
    tree: Any = format_module.parse(document.preview_bytes)
    tree.find_all((("c", 1),))[0].body.children.extend(
        format_module.parse(fx.chunk(0x10B, b"", container_bit=True)).roots)
    document = MapDocument.from_bytes(tree.to_bytes(use_cache=False), document.path)
    provider: TemplateProvider = TemplateProvider(document)
    module: Any = kernel.import_kernel_module("ted_templates")
    assignable: tuple[str, ...] = kernel.import_kernel_module("ted_populate").TEAM_ASSIGNABLE_CLASSES
    templates: dict[str, Any] = {
        name.upper(): module.Template(name.upper(), "land", module.normalize_record(record(
            1, name, (0., 0., 0.), pad=name == "Skirmish_Build_Pad",
            owner=0 if name.upper() in assignable else None)), name.upper() in assignable)
        for name in MARKER_NAMES}
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)
    provider.xml = catalogue()
    return AgentContext(document, None, provider)


def test_place_marker_start_position_is_reported_by_gameplay_report(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    result: ToolResult = run_tool(marker_context, "place_marker", {"kind": "start", "position": MARKER_POSITION_WORLD, "player": 0})
    assert result.data["type"] == "TEAM_00_BASE_POSITION_MARKER"
    assert len(document.objects) == 1
    assert tuple(document.objects[0].position) == (*MARKER_POSITION_WORLD, 0.)
    report: ToolResult = run_tool(marker_context, "gameplay_report", {})
    assert report.data["report"]["rows"][0]["kind"] == "start"
    assert report.data["report"]["consecutive_starts"] == 1
    assert report.data["starts"][0]["key"] == "team:00"
    assert report.data["starts"][0]["start"]["x"] == MARKER_POSITION_WORLD[0]
    assert document.history.entries() == (("Agent: Place marker",), ())
    assert document.undo()
    assert document.objects == ()


@pytest.mark.parametrize("kind,name", [
    ("start", "Team_00_Base_Position_Marker"),
    ("capture", "Garrison_Bunker_Capturable"),
    ("reinforcement", "Team_00_Reinforcement_Point_Plus2_Cap"),
    ("neutral_reinforcement", "Reinforcement_Point"),
    ("team", "Team_00_Base_Position_Marker"),
    ("buildpad_position", "Team_00_Buildpads_Position"),
    ("pad", "Skirmish_Build_Pad"),
])
def test_place_marker_uses_standard_rules(marker_context: AgentContext, kind: str, name: str) -> None:
    result: ToolResult = run_tool(marker_context, "place_marker", {"kind": kind, "position": MARKER_POSITION_WORLD})
    assert result.data["type"] == name.upper()
    assert marker_context.document.objects[0].type_crc == crc(name)
    assert tuple(marker_context.document.objects[0].position) == (*MARKER_POSITION_WORLD, 0.)
    report: gameplay.MarkerReport = gameplay.marker_report(marker_context.document, marker_context.provider)
    marker_kinds: dict[str, str] = {"team": "start", "buildpad_position": "team", "neutral_reinforcement": "reinforcement"}
    expected_kind: str = marker_kinds.get(kind, kind)
    assert report.rows[0].kind.value == expected_kind


def test_missing_marker_names_type_and_closest_catalogue_matches(marker_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="Unknown object type 'Team_02_Base_Position_Marker'; closest types:") as refusal:
        run_tool(marker_context, "place_marker", {"kind": "start", "position": MARKER_POSITION_WORLD, "player": 2})
    assert "TEAM_01_BASE_POSITION_MARKER" in str(refusal.value)
    assert len(str(refusal.value).split("closest types: ")[1].split(". FoC", 1)[0].split(", ")) <= 5
    assert marker_context.document.history.entries() == ((), ())


def test_capture_requires_xml_behaviour(marker_context: AgentContext) -> None:
    marker_context.provider.xml = None
    with pytest.raises(AgentToolError, match="no capture point type"):
        run_tool(marker_context, "place_marker", {"kind": "capture", "position": MARKER_POSITION_WORLD})
    assert not marker_context.document.objects
    assert marker_context.document.history.entries() == ((), ())


def test_set_playable_bounds_has_exact_corners_and_one_undo(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    before: tuple = document.playable_corners()
    run_tool(marker_context, "set_playable_bounds", {"rect": BOUNDS_WORLD})
    assert tuple(tuple(corner[:2]) for corner in document.playable_corners()) == tuple(tuple(corner) for corner in BOUNDS_WORLD)
    assert document.history.entries() == (("Agent: Set playable bounds",), ())
    assert document.undo()
    assert document.playable_corners() == before


def test_set_playable_bounds_warns_only_on_sides_off_the_reference_inset(
        land_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_gameplay, "_read_reference_inset",
                        lambda context, arguments: ("REFERENCE.TED", DEPARTED_REFERENCE_INSET))
    warnings: list[str] = run_tool(land_context, "set_playable_bounds", {"rect": BOUNDS_WORLD}).data["warnings"]
    assert len(warnings) == 1
    assert "min_y 60 vs 120" in warnings[0]
    assert "min_x" not in warnings[0]
    assert "[[40.0, 120.0], [600.0, 580.0]]" in warnings[0]
    monkeypatch.setattr(tools_gameplay, "_read_reference_inset",
                        lambda context, arguments: ("REFERENCE.TED", MATCHING_REFERENCE_INSET))
    assert "warnings" not in run_tool(land_context, "set_playable_bounds", {"rect": BOUNDS_WORLD}).data


def test_invalid_bounds_roll_back(marker_context: AgentContext) -> None:
    before: bytes = marker_context.document.preview_bytes
    with pytest.raises(AgentToolError):
        run_tool(marker_context, "set_playable_bounds", {"rect": [[200., 200.], [100., 100.]]})
    assert marker_context.document.preview_bytes == before
    assert marker_context.document.history.entries() == ((), ())


def test_mirror_half_then_check_map_c11_clean(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    document.heights[:, :document.width // 2] = SOURCE_HEIGHT_COUNTS
    run_tool(marker_context, "place_marker", {"kind": "start", "position": MARKER_POSITION_WORLD})
    before: np.ndarray = document.heights.copy()
    result: ToolResult = run_tool(marker_context, "mirror_half", {"mode": "X", "source": "left", "seam": 0})
    assert result.data["copied"] == 1
    assert result.data["renumbered"] == 1
    assert [(marker_context.provider.type_name(item), tuple(item.position[:2])) for item in document.objects] == [
        ("TEAM_00_BASE_POSITION_MARKER", tuple(MARKER_POSITION_WORLD)),
        ("TEAM_01_BASE_POSITION_MARKER", (MAP_EXTENT_WORLD - MARKER_POSITION_WORLD[0], MARKER_POSITION_WORLD[1]))]
    np.testing.assert_array_equal(document.heights, document.heights[:, ::-1])
    assert document.history.labels[-1] == "Agent: Mirror half"
    run_tool(marker_context, "set_symmetry_mode", {"mode": "X"})
    checked: ToolResult = run_tool(marker_context, "check_map", {})
    assert not [finding for finding in checked.data["findings"] if finding["rule"] == "C11"]
    assert document.undo()
    assert stored_symmetry_mode(marker_context) == "Off"
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)
    assert len(document.objects) == 1
    assert TOOLS["mirror_half"].transaction == "own"


def test_symmetry_sidecar_survives_json_and_check_map_reads_it(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    document.heights[:, 0] = SOURCE_HEIGHT_COUNTS
    run_tool(marker_context, "set_symmetry_mode", {"mode": "X"})
    assert stored_symmetry_mode(marker_context) == "X"
    restored: sidecar.Sidecar
    reasons: tuple[str, ...]
    restored, reasons = sidecar.from_json(sidecar.to_json(document.sidecar))
    assert restored == document.sidecar
    assert reasons == ()
    assert document.history.entries() == (("Agent: Set symmetry mode",), ())
    checked: ToolResult = run_tool(marker_context, "check_map", {})
    assert any(finding["rule"] == "C11" for finding in checked.data["findings"])
    assert not [finding for finding in run_tool(marker_context, "check_map", {"mirror": "Off"}).data["findings"]
                if finding["rule"] == "C11"]
    run_tool(marker_context, "set_symmetry_mode", {"mode": "Off"})
    assert document.sidecar.empty
    assert document.undo()
    assert stored_symmetry_mode(marker_context) == "X"


def test_generate_ai_zones_returns_zone_count(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    before: tuple = tuple(document.zones or ())
    result: ToolResult = run_tool(marker_context, "generate_ai_zones", {"preserve": False})
    assert result.data["zone_count"] == len(document.zones)
    assert result.data["zone_count"] == EXPECTED_CLEAR_ZONES
    cells: list[tuple[int, int]] = [(cell[0], cell[1]) for zone in document.zones for cell in zone.cells]
    assert len(cells) == len(set(cells)) == EXPECTED_INTERIOR_CELLS
    assert set(cells) == {(x, y) for x in range(FIRST_INTERIOR_CELL, LAST_INTERIOR_CELL + 1)
                         for y in range(FIRST_INTERIOR_CELL, LAST_INTERIOR_CELL + 1)}
    assert result.data["guards"] == []
    assert result.data["warnings"] == []
    assert document.history.entries() == (("Agent: Generate AI zones",), ())
    assert document.undo()
    assert tuple(document.zones or ()) == before
    assert TOOLS["generate_ai_zones"].transaction == "agent_step"


def test_generate_ai_zones_reports_crash_guards(land_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    edit: Any = kernel.import_kernel_module("ted_edit")

    def apply(before: bytes, operations: list[Any], kind: str) -> tuple[bytes, list[Any]]:
        assert operations == [edit.GenerateZones(preserve=True, strict=False)]
        return before, [edit.OpResult("GenerateZones", "applied", guards=("divide-by-zero",))]

    monkeypatch.setattr(edit, "apply_edits", apply)
    result: ToolResult = run_tool(land_context, "generate_ai_zones", {})
    assert result.data["zone_count"] == 0
    assert result.data["guards"] == ["divide-by-zero"]
    assert "Crash guards: divide-by-zero" in result.data["warnings"][0]
    assert land_context.document.history.entries() == ((), ())


@pytest.mark.parametrize("tool,arguments", [
    ("place_marker", {"kind": "unknown", "position": MARKER_POSITION_WORLD}),
    ("place_marker", {"kind": "start", "position": MARKER_POSITION_WORLD, "player": -1}),
    ("mirror_half", {"mode": "X", "source": "left", "seam": -1}),
    ("mirror_half", {"mode": "X", "source": "top"}),
    ("set_symmetry_mode", {"mode": "unknown"}),
])
def test_invalid_gameplay_input_preserves_history(marker_context: AgentContext, tool: str,
                                                  arguments: dict[str, object]) -> None:
    before: bytes = marker_context.document.preview_bytes
    with pytest.raises(AgentToolError):
        run_tool(marker_context, tool, arguments)
    assert marker_context.document.preview_bytes == before
    assert marker_context.document.history.entries() == ((), ())


@pytest.mark.parametrize("kind,name", [
    ("start", "Team_00_Base_Position_Marker"),
    ("spawn", "Team_00_Spawn_Point_Marker"),
    ("mining", "Mineral_Extractor_Pad"),
    ("defender", "Defending Forces Position"),
    ("slot", "Space Station Position"),
])
def test_space_marker_types_follow_gameplay_rules(marker_context: AgentContext, kind: str, name: str) -> None:
    from dataclasses import replace

    document: MapDocument = MapDocument.new("space")
    provider: TemplateProvider = TemplateProvider(document)
    module: Any = kernel.import_kernel_module("ted_templates")
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, {
        marker_name: replace(template, kind="space")
        for marker_name, template in marker_context.provider.index.templates.items()})
    context: AgentContext = AgentContext(document, None, provider)
    result: ToolResult = run_tool(context, "place_marker", {"kind": kind, "position": MARKER_POSITION_WORLD})
    assert result.data["type"] == name.upper()
    assert tuple(document.objects[0].position[:2]) == tuple(MARKER_POSITION_WORLD)
    report: ToolResult = run_tool(context, "gameplay_report", {})
    assert report.data["report"]["rows"][0]["kind"] == kind
    assert document.history.entries() == (("Agent: Place marker",), ())
    assert document.undo()
    assert document.objects == ()


def test_generate_ai_zones_invalid_bounds_are_domain_error_without_undo(land_context: AgentContext) -> None:
    before: bytes = land_context.document.preview_bytes
    with pytest.raises(AgentToolError, match=r"call set_playable_bounds\(rect=\[\[min_x, min_y\], \[max_x, max_y\]\]\).*world units.*retry"):
        run_tool(land_context, "generate_ai_zones", {})
    assert land_context.document.preview_bytes == before
    assert land_context.document.history.entries() == ((), ())


def test_space_reinforcement_is_refused() -> None:
    document: MapDocument = MapDocument.new("space")
    context: AgentContext = AgentContext(document, None, TemplateProvider(document))
    with pytest.raises(AgentToolError, match="not valid for space maps; valid kinds: "):
        run_tool(context, "place_marker", {"kind": "reinforcement", "position": MARKER_POSITION_WORLD})
    assert document.objects == ()
    assert document.history.entries() == ((), ())


@pytest.mark.parametrize("kind", ["mining", "defender", "slot"])
def test_land_marker_rejects_space_kinds(marker_context: AgentContext, kind: str) -> None:
    before: bytes = marker_context.document.preview_bytes
    with pytest.raises(AgentToolError, match="not valid for land maps; valid kinds: ") as refusal:
        run_tool(marker_context, "place_marker", {"kind": kind, "position": MARKER_POSITION_WORLD})
    assert str(refusal.value).endswith(", ".join(valid.value for valid in list_marker_kinds("land")))
    assert marker_context.document.preview_bytes == before
    assert marker_context.document.history.entries() == ((), ())


def test_capture_selection_uses_starting_object_records(marker_context: AgentContext) -> None:
    provider: TemplateProvider = marker_context.provider
    module: Any = kernel.import_kernel_module("ted_templates")
    names: tuple[str, ...] = ("A_Capture_Pad", "B_Capture_With_Build_Behaviour")
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, {
        name.upper(): module.Template(name.upper(), "land", module.normalize_record(record(
            1, name, (0., 0., 0.), pad=name == names[0])), False)
        for name in names})
    provider.xml = catalogue(b"""<GameObjectFiles>
        <GroundStructure Name="A_Capture_Pad"><LandBehavior>CAPTURE_POINT</LandBehavior></GroundStructure>
        <GroundStructure Name="B_Capture_With_Build_Behaviour">
            <LandBehavior>CAPTURE_POINT, TACTICAL_BUILD_OBJECTS</LandBehavior>
        </GroundStructure>
    </GameObjectFiles>""")
    result: ToolResult = run_tool(marker_context, "place_marker", {"kind": "capture", "position": MARKER_POSITION_WORLD})
    assert result.data["type"] == names[1].upper()
    report: gameplay.MarkerReport = gameplay.marker_report(marker_context.document, provider)
    assert report.rows[0].kind is gameplay.Kind.CAPTURE
    assert marker_context.document.pad_ids() == frozenset()


def test_fresh_map_bounds_then_zone_generation(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match="call set_playable_bounds"):
        run_tool(land_context, "generate_ai_zones", {})
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())
    run_tool(land_context, "set_playable_bounds", {"rect": BOUNDS_WORLD})
    result: ToolResult = run_tool(land_context, "generate_ai_zones", {"preserve": False})
    assert result.data["zone_count"] == len(document.zones)
    assert result.data["zone_count"] > 0
    assert document.history.entries() == (("Agent: Set playable bounds", "Agent: Generate AI zones"), ())
    assert "Requires valid playable bounds" in TOOLS["generate_ai_zones"].description
