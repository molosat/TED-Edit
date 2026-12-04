"""Prompt workflows and optional game-test contracts; game launches are always faked. The land prompt is checked as
the layered method (tools and gates per layer, no planet recipes, a word budget); the space prompt keeps its steps."""

import asyncio
import re
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
from mcp import ClientSession, types

from tededit.agent import design_notes, guidance, tools_review
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.reference import GRID_SPACING_WORLD_UNITS
from tededit.agent.registry import AgentToolError, TOOLS
from tededit.agent.results import ToolResult
from tededit.agent.server import call_tool
from tededit.document import MapDocument
from tededit.agent.sessions import Session, SessionTable
from test_agent_server import run_with_client

SPACE_EXTENT_WORLD_UNITS = 1000
WORKFLOW_STEP_COUNT = 9
LAND_TEST_SLOT = "_MP_LAND_TEST_SHIPPED"
SPACE_TEST_SLOT = "_MP_SPACE_TEST_SHIPPED"
QUALITY_AND_SAFETY_PHRASES: tuple[str, ...] = (
    "Petroglyph", "ugly map", "flat empty ground", "one texture", "grids", "hard texture seams", "noise", "backups",
    "undoable", "registry", "network", "Modern", "Legacy", "timing", "game_folders", "After a failed tool call",
    "correct the", "retry", "Every warning names what to do")
# The layered land method names each layer's generator and gate tools.
LAND_LAYER_TOOLS: tuple[str, ...] = (
    "map_census", "list_reference_maps", "reference_profile", "new_land_map", "set_playable_bounds",
    "list_terrain_textures", "environment_fields", "set_map_fields", "place_marker", "frame_map",
    "shape_reference_relief", "shape_reference_tiers", "place_rock_shelves", "carve_path", "smooth_relief",
    # list_bridges left the land method (River crossing_points sizes banks to the widest walkable bridge), and
    # place_objects with it (spawns go through place_marker kind spawn).
    "sink_ponds", "place_bridge", "plan_markers", "plan_layout", "apply_layout",
    "fit_base_approaches",
    "paint_from_reference", "close_forest_ground",
    "scatter_objects", "list_landmark_kinds", "place_landmark", "build_district",
    "build_base_site", "generate_ai_zones", "compare_to_census", "check_map", "choke_report", "balance_report",
    "playability_report", "copy_environment", "set_skydome", "bake_lighting", "compare_views", "record_review",
    "find_regular_shapes", "save_map_as", "test_in_game", "map_design_notes")
LAND_GATE_PHRASES: tuple[str, ...] = (
    "rim_ metrics", "crossing_points", "uncovered_stretches", "playable_mean_slope_degrees", "playable_steep_share",
    "relief_blob_kurtosis", "water_bed_share", "route_gate", "purpose_gate", "has_capture_lane", "is_balanced",
    "is_mirror_free",
    "texture_edge_contrast", "object_row", "edge_overhang", "urban_ metrics", "gameplay_completeness.is_complete",
    "max_reference_correlation", "not_at_g4", "gate_metric", "gate_value", "second_view", "unverified",
    "scorecard", "family gate", "include_protected", "tray rim", "capture_point_count", "shore_slots",
    "core_slot", "mirrored_layout", "frame_type mountain", "unreviewed_reason", "view_label", "worst_defect",
    "forest_gate")
# The nine layers in build order, plus the 2b rim step after relief because frame_map sizes from the interior.
LAND_LAYER_LABELS: tuple[str, ...] = ("1. Frame.", "2. Relief.", "2b. Rim.", "3. Water.", "4. Routes.", "5. Paint.",
                                      "6. Dressing.", "7. Set pieces.", "8. Gameplay.", "9. Look.")
LAND_SECTION_TITLES: tuple[str, ...] = ("Contract.", "Layers, in build order", "Hard rules, on every layer",
                                        "Reference study.", "Review and stop rules.", "Built settings. A city",
                                        "Space maps follow the make_space_map prompt")
# Planet names that used to carry recipes; the contract may name one as its reference-choice example.
RECIPE_PLANETS = re.compile(r"Mandalore|Endor|Tatooine|Yavin")
MAX_REFERENCE_CHOICE_EXAMPLES = 1
# Recipe fragments the learned profiles replaced: fence types, texture names, planet strength lists, mesh flags.
REMOVED_RECIPES: tuple[str, ...] = ("Prop_Urban", "W_Concrete", "strength_ratio 0.5", "trail_mesh true")


def read_prompt(name: str, description: str = "map") -> str:
    return guidance.get_prompt(name, {"description": description}).messages[0].content.text


def flatten(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("name", guidance.PROMPT_NAMES)
def test_prompts_carry_quality_safety_and_description(name: str) -> None:
    text: str = read_prompt(name, "Two bases, three lanes")
    assert guidance.QUALITY_AND_SAFETY in text and "Two bases, three lanes" in text
    for phrase in QUALITY_AND_SAFETY_PHRASES:
        assert phrase in text


def test_land_prompt_is_the_layered_method() -> None:
    text: str = flatten(read_prompt("make_land_map"))
    section_positions: list[int] = [text.index(title) for title in LAND_SECTION_TITLES]
    assert section_positions == sorted(section_positions)
    layer_positions: list[int] = [text.index(label) for label in LAND_LAYER_LABELS]
    assert layer_positions == sorted(layer_positions)
    # Textures and the environment come first: sink_ponds paints shores only with loaded textures, and every
    # compare_views should render under the reference's light.
    frame_layer: str = text.split("1. Frame.")[1].split("2. Relief.")[0]
    assert "copy_environment" in frame_layer and "terrain.layer_color" in frame_layer
    for phrase in (*LAND_LAYER_TOOLS, *LAND_GATE_PHRASES, *tools_review.LAYER_NAMES):
        assert phrase in text, phrase
    for relief_class, hint in guidance.RELIEF_CLASS_TOOL_HINTS.items():
        assert f"{relief_class}: {hint}" in text


def test_routes_layer_places_markers_before_routes() -> None:
    routes_layer: str = flatten(read_prompt("make_land_map")).split("4. Routes.")[1].split("5. Paint.")[0]
    # Captures stand where both bases reach them at equal cost, so plan_markers runs before routes join them.
    assert routes_layer.index("plan_markers") < routes_layer.index("plan_layout") < routes_layer.index("apply_layout")
    assert "Every route has a reason" in routes_layer


def test_land_prompt_interpolates_the_code_constants() -> None:
    text: str = flatten(read_prompt("make_land_map"))
    for sentence in (
        f"at most {guidance.MAX_LAYER_GATE_RERUNS} times for its gate",
        f"A score below {guidance.MIN_SAVE_SCORE} needs evidence",
        f"more than {guidance.FAR_OUTSIDE_IQR_RATIO} interquartile range",
        # The novelty threshold is calibrated per reference (novelty_calibration), so the prompt names the field.
        "above novelty_warning_correlation",
        f"within a factor of {guidance.BED_SHARE_GATE_FACTOR_RATIO:g}",
        f"at least {guidance.POND_COUNT_GATE_RATIO:g} of the reference's",
        f"divided by {guidance.WORLD_UNITS_PER_PATCH:g}",
        f"score from {guidance.MIN_REVIEW_SCORE} to {guidance.MAX_REVIEW_SCORE}",
    ):
        assert sentence in text, sentence


def test_land_review_follows_the_evidence_rules() -> None:
    review: str = flatten(guidance.LAND_REVIEW_AND_STOP)
    for sentence in (
        "Stop fixing a layer once its gate passes, and never return to an earlier layer for a later layer's metric.",
        "then report that layer not_at_g4 with its metric and value and continue.",
        "Without evidence the row is unverified and does not block saving.",
        "render compare_views after paint and after gameplay",
        "The save returns the per-layer scorecard.",
        "A save is refused until the last record_review follows the last edit;",
        "views [{view: game}] and no target",
        "ask the user first before calling test_in_game on the saved, clean map.",
    ):
        assert sentence in review, sentence
    assert "Stop and report instead of saving" not in review


def test_prompt_names_no_planet_recipe() -> None:
    mentions: list[str] = RECIPE_PLANETS.findall(guidance.LAND_WORKFLOW)
    assert len(mentions) <= MAX_REFERENCE_CHOICE_EXAMPLES, mentions
    assert len(RECIPE_PLANETS.findall(guidance.LAND_CONTRACT)) == len(mentions)
    for recipe in REMOVED_RECIPES:
        assert recipe not in guidance.LAND_WORKFLOW, recipe


def test_prompt_under_word_budget() -> None:
    assert len(guidance.LAND_WORKFLOW.split()) <= guidance.LAND_WORD_BUDGET


def test_world_units_per_patch_matches_a_new_map() -> None:
    """The prompt converts a reference size to new_land_map patches with WORLD_UNITS_PER_PATCH, a kernel fact."""
    patch_count: int = 2
    document: MapDocument = MapDocument.new("land", patches=f"{patch_count}x{patch_count}")
    side_world: float = (document.heights.shape[0] - 1) * GRID_SPACING_WORLD_UNITS
    assert side_world == patch_count * guidance.WORLD_UNITS_PER_PATCH


def test_space_prompt_keeps_its_steps() -> None:
    text: str = read_prompt("make_space_map")
    for step in range(1, WORKFLOW_STEP_COUNT + 1):
        assert f"{step}. " in text
    for instruction in ("reference", "overlay", "gameplay markers", "start positions", "AI hint zones", "bounds",
                        "check_map", "balance_report", "game-camera", "compare_views", "Fix and repeat", "Save",
                        "ask the user first", "set_map_fields", "list_terrain_textures", "map.num_players",
                        "map.planet_name", "reference_profile.gameplay_layout", "players share their team",
                        "asteroid", "nebula", "density fills", "palettes", "Z spread", "backdrop and planets",
                        "space_belt"):
        assert instruction in text
    first_step: str = text.split("1. ", 1)[1].split("2. ", 1)[0]
    assert "list_reference_maps" in first_step and "reference_profile" in first_step
    assert "unavailable reference" in first_step and "limitation" in first_step
    assert "when available" not in text


def test_gc_workflow_names_skirmish_only_tools() -> None:
    text: str = read_prompt("make_map")
    assert "Skip the skirmish-only tools build_base_site, close_forest_ground and generate_woodland on GC maps." in text


def test_prompts_are_available_over_mcp() -> None:
    async def check(client: ClientSession) -> None:
        listed: types.ListPromptsResult = await client.list_prompts()
        assert {prompt.name for prompt in listed.prompts} == {*guidance.PROMPT_NAMES, guidance.NOTES_PROMPT_NAME}
        notes: types.GetPromptResult = await client.get_prompt(guidance.NOTES_PROMPT_NAME, {"kind": "space"})
        assert "asteroid" in notes.messages[0].content.text
        for prompt in listed.prompts:
            if prompt.name == guidance.NOTES_PROMPT_NAME:
                continue
            assert prompt.arguments[0].name == "description"
            assert prompt.arguments[0].required
            reply: types.GetPromptResult = await client.get_prompt(prompt.name, {"description": "My map"})
            assert "My map" in reply.messages[0].content.text

    asyncio.run(run_with_client(SessionTable(GameFolders), check))


def test_land_design_notes_are_served_on_demand_only() -> None:
    land: str = read_prompt("make_land_map")
    assert design_notes.LAND_NOTES not in land and design_notes.COMMON_FAULTS not in land
    space: str = read_prompt("make_space_map")
    assert design_notes.SPACE_NOTES in space and design_notes.COMMON_FAULTS in space
    assert design_notes.LAND_NOTES not in space


@pytest.mark.parametrize("kind,sections", [
    ("land", (design_notes.LAND_NOTES,)), ("space", (design_notes.SPACE_NOTES,)),
    ("all", (design_notes.LAND_NOTES, design_notes.SPACE_NOTES)),
])
def test_design_notes_prompt_serves_each_kind(kind: str, sections: tuple[str, ...]) -> None:
    text: str = guidance.get_prompt(guidance.NOTES_PROMPT_NAME, {"kind": kind}).messages[0].content.text
    assert all(section in text for section in sections)
    assert "map_census" in text


@pytest.mark.parametrize("arguments", [{"kind": "ocean"}, {"description": "map"}])
def test_design_notes_prompt_rejects_bad_arguments(arguments: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        guidance.get_prompt(guidance.NOTES_PROMPT_NAME, arguments)


@pytest.mark.parametrize("name,arguments", [("missing", {"description": "map"}),
                                          ("make_land_map", {}),
                                          ("make_space_map", {"description": " "})])
def test_prompt_rejects_bad_requests(name: str, arguments: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        guidance.get_prompt(name, arguments)


@pytest.mark.parametrize("path,dirty", [(None, False), ("saved.ted", True)])
def test_game_test_refuses_unsaved_or_dirty_map(path: str | None, dirty: bool,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    table: SessionTable = SessionTable(GameFolders)
    session: Mock = Mock()
    session.call.return_value = ToolResult("Map", {"path": path, "dirty": dirty, "kind": "land"})
    table.sessions["test"] = session
    install: Mock = Mock()
    launch: Mock = Mock()
    monkeypatch.setattr("tededit.agent.tools_sessions.testgame.install_test_map", install)
    monkeypatch.setattr("tededit.agent.tools_sessions.testgame.launch", launch)
    with pytest.raises(AgentToolError, match="Save this map"):
        call_tool(table, "test_in_game", {"session": "test"})
    install.assert_not_called()
    launch.assert_not_called()


@pytest.mark.parametrize("windowed", [True, False])
def test_game_test_installs_and_launches_with_configured_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, windowed: bool,
) -> None:
    folders: GameFolders = GameFolders(tmp_path / "game", tmp_path / "mod")
    shipped: Path = folders.game / "Data/Art/Maps" / f"{LAND_TEST_SLOT}.TED"
    shipped.parent.mkdir(parents=True)
    shipped.write_bytes(b"shipped map")
    table: SessionTable = SessionTable(lambda: folders)
    session: Mock = Mock()
    saved: Path = tmp_path / "saved.ted"
    saved.write_bytes(b"saved map")
    session.call.return_value = ToolResult("Map", {"path": str(saved), "dirty": False, "kind": "land"})
    table.sessions["test"] = session
    launch: Mock = Mock()
    monkeypatch.setattr("tededit.agent.tools_sessions.testgame.launch", launch)
    result: ToolResult = call_tool(table, "test_in_game", {"session": "test", "windowed": windowed})
    installed: Path = folders.mod / "Data/Art/Maps" / f"{LAND_TEST_SLOT}.TED"
    assert installed.read_bytes() == saved.read_bytes()
    assert result.data["installed"] == str(installed)
    assert result.data["backup_path"] is None
    launch.assert_called_once_with(folders.game, folders.mod, windowed)
    session.call.assert_called_once_with("map_summary", {})
    assert "Ask the user first" in TOOLS["test_in_game"].description


def test_background_game_test_requires_current_map_to_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    table: SessionTable = SessionTable(GameFolders)
    session: Session = table.new_background(
        "space", {"width": SPACE_EXTENT_WORLD_UNITS, "height": SPACE_EXTENT_WORLD_UNITS})
    arguments: dict[str, object] = {"session": session.session_id}
    with pytest.raises(AgentToolError, match="Save this map"):
        call_tool(table, "test_in_game", arguments)
    session.call("set_map_fields", {"fields": [{"name": "map.name", "value": "Test launch"}]})
    saved: Path = tmp_path / "space.ted"
    call_tool(table, "save_map_as", {"unreviewed_reason": "Save-path regression test", **arguments, "path": str(saved)})
    table.folders = GameFolders(tmp_path / "game", tmp_path / "mod")
    shipped: Path = table.folders.game / "Data/Art/Maps" / f"{SPACE_TEST_SLOT}.TED"
    shipped.parent.mkdir(parents=True)
    shipped.write_bytes(b"shipped map")
    launch: Mock = Mock()
    monkeypatch.setattr("tededit.agent.tools_sessions.testgame.launch", launch)
    result: ToolResult = call_tool(table, "test_in_game", arguments)
    assert result.data["slot"] == SPACE_TEST_SLOT
    launch.assert_called_once_with(table.folders.game, table.folders.mod, True)
    background: BackgroundSession = cast(BackgroundSession, session)
    background.context.document.set_sidecar(
        replace(background.context.document.sidecar, extra=(("test", "true"),)), label="Test edit")
    with pytest.raises(AgentToolError, match="Save this map"):
        call_tool(table, "test_in_game", arguments)
    assert launch.call_count == 1


@pytest.mark.parametrize("supplied_slot", [False, True])
def test_game_test_backs_up_existing_default_and_supplied_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supplied_slot: bool,
) -> None:
    folders: GameFolders = GameFolders(tmp_path / "game", tmp_path / "mod")
    shipped: Path = folders.game / "Data/Art/Maps" / f"{LAND_TEST_SLOT}.TED"
    shipped.parent.mkdir(parents=True)
    shipped.write_bytes(b"shipped map")
    slot: str = "_MP_LAND_USER_SLOT" if supplied_slot else LAND_TEST_SLOT
    installed: Path = folders.mod / "Data/Art/Maps" / f"{slot}.TED"
    installed.parent.mkdir(parents=True)
    original = b"existing mod map\x00\xff"
    installed.write_bytes(original)
    saved: Path = tmp_path / "saved.ted"
    saved.write_bytes(b"new saved map")
    table: SessionTable = SessionTable(lambda: folders)
    session: Mock = Mock()
    session.call.return_value = ToolResult("Map", {"path": str(saved), "dirty": False, "kind": "land"})
    table.sessions["test"] = session
    launch: Mock = Mock()

    def launch_after_backup(game: Path, mod: Path, windowed: bool) -> None:
        assert installed.read_bytes() == saved.read_bytes()
        assert any(path.read_bytes() == original for path in installed.parent.glob("*.bak"))
        launch(game, mod, windowed)

    monkeypatch.setattr("tededit.agent.tools_sessions.testgame.launch", launch_after_backup)
    arguments: dict[str, object] = {"session": "test"}
    if supplied_slot:
        arguments["slot"] = slot
    result: ToolResult = call_tool(table, "test_in_game", arguments)
    backup: Path = Path(str(result.data["backup_path"]))
    assert backup.parent == installed.parent
    assert backup.name.startswith(installed.name + ".") and backup.suffix == ".bak"
    assert backup.read_bytes() == original
    assert result.data["slot"] == slot
    launch.assert_called_once_with(folders.game, folders.mod, True)


def test_game_test_without_discoverable_slots_refuses_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folders: GameFolders = GameFolders(tmp_path / "game", tmp_path / "mod")
    (folders.game / "Data").mkdir(parents=True)
    saved: Path = tmp_path / "saved.ted"
    saved.write_bytes(b"saved")
    session: Mock = Mock()
    session.call.return_value = ToolResult("Map", {"path": str(saved), "dirty": False, "kind": "land"})
    table: SessionTable = SessionTable(lambda: folders)
    table.sessions["test"] = session
    launch: Mock = Mock()
    monkeypatch.setattr("tededit.agent.tools_sessions.testgame.launch", launch)
    with pytest.raises(AgentToolError, match="No shipped test slots"):
        call_tool(table, "test_in_game", {"session": "test"})
    launch.assert_not_called()
    assert not folders.mod.exists()


def test_land_hard_rules_keep_the_universal_rules() -> None:
    rules: str = flatten(guidance.LAND_HARD_RULES)
    for sentence in (
        "a straight_band, convex_blob, straight edge or arc outside a build_district area is never intentional.",
        "Run find_regular_shapes after relief, water and paint; fix every finding.",
        "include_protected repaints one only on purpose.",
        "a raised frame around a flat interior is the tray rim defect",
    ):
        assert sentence in rules, sentence
    for rule in ("No copying", "No mirrors", "No straight bands outside districts", "Protected roads and plates",
                 "Bases never bare", "Rim never a tray"):
        assert rule in rules


def test_land_gameplay_layer_requires_completeness_before_saving() -> None:
    layer: str = flatten(guidance.LAND_LAYERS).split("8. Gameplay.")[1].split("9. Look.")[0]
    assert "gameplay_completeness.is_complete must be true" in layer
    assert "native spawn houses are optional" in layer and "players share their team base" in layer
    assert "check_map with full true shows no errors" in layer


def test_space_workflow_requires_gameplay_completeness_before_saving() -> None:
    text: str = read_prompt("make_space_map")
    step: str = flatten(text.split("6. ")[1].split("7. ")[0])
    assert "Run compare_to_census and clear every gameplay shortfall before saving; gameplay_completeness.is_complete must be true." in step
    assert "space build-pad kinds and mining pads" in step
