"""Review target and bridge catalogue contracts; captures and model assets are isolated fakes."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_agent_bridge import bridge_context, model_data  # noqa: F401

from tededit import gameplay
from tededit.agent import TOOLS, AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import planet_crossings, tools_render, tools_terrain
from tededit.agent.views import CameraSpec
from tededit.agent.views import record_landmark, review_bounds
from tededit.gamedata import GameData
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.features import ZoneInfo
from tededit.model import ObjectInfo
from tededit.templates import TemplateChoice

SIZE_PX = 32
RGBA_CHANNELS = 4
CLUSTER_WORLD = (600.0, 600.0)
BASE_WORLD = (100.0, 100.0)
CROSSING_WORLD = 200.0
HALF_RATIO = 0.5
# The widest Endor bridge's reach (deck 240 plus two 40 pads), against a longer deck of another family.
ENDOR_REACH_WORLD = 320.0
# A point on the bridge fixture's channel, for the refusal's wet-or-dry hint.
CROSSING_MIDPOINT_WORLD: np.ndarray = np.array((600.0, 600.0))
LONGER_DECK_SPAN_WORLD = 400.0
# The bridge fixture's channel between its lips, halfway up its one-vertex walls at x 500 and 700.
FIXTURE_LIP_SPAN_WORLD = 180.0
BUDGET_TEST_SIZE_PX = 128
BUDGET_TEST_BYTES = 12 * 1024
BUDGET_TEST_SEED = 23
CHANNEL_VALUE_COUNT = 256
PLAYABLE_MIN_WORLD = 405.0
PLAYABLE_MAX_WORLD = 1005.0
OUTER_RIM_HEIGHT_WORLD = 800.0
INTERIOR_HILL_HEIGHT_WORLD = 40.0
LANDMARK_RADIUS_WORLD = 260.0


def test_default_game_targets_and_shared_delivery(bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    placed: tuple[ObjectInfo, ...] = tuple(ObjectInfo(index, 0, (*position, 0.0), (0.0, 0.0, 0.0), False)
        for index, position in enumerate((CLUSTER_WORLD, (601.0, 601.0), (1100.0, 1100.0))))
    monkeypatch.setattr(bridge_context.document, "objects", placed)
    monkeypatch.setattr(tools_render.gameplay, "marker_report", lambda *_: SimpleNamespace(rows=(
        SimpleNamespace(objectid=-1, kind=gameplay.Kind.START, team=1, owner=None,
                        position=(*BASE_WORLD, 0.0), name="TEAM_01_BASE_POSITION_MARKER"),)))
    captures: list[CameraSpec] = []

    def capture(context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: tools_render.CaptureResult | None = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        captures.append(camera)
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8), tools_render.RenderMetadata(
            "game-shader", camera.kind, size_px, [])

    monkeypatch.setattr(tools_render, "_capture_comparison_views", lambda *_: {})
    monkeypatch.setattr(tools_render, "_render_camera", capture)
    result: ToolResult = tools_render.render_view(bridge_context, {"view": "game", "size": SIZE_PX})
    assert len(result.images) == len(("base 1", "densest object cluster", "largest landmark", "whole playable area"))
    assert [view["label"] for view in result.data["views"]] == ["base 1", "densest object cluster", "largest landmark", "whole playable area"]
    assert captures[0].target == BASE_WORLD
    assert captures[1].target in (CLUSTER_WORLD, (601.0, 601.0))
    assert result.data["image_delivery"]["base64_bytes"] <= tools_render.MAX_RESULT_IMAGE_BYTES
    assert "highest-relief" in result.data["views"][-2]["selection_reason"]
    captures.clear()
    explicit: ToolResult = tools_render.render_view(bridge_context, {"view": "game", "target": [50.0, 60.0], "size": SIZE_PX})
    assert len(explicit.images) == 1
    assert captures[0].target == (50.0, 60.0)


def test_comparison_expands_once_and_reuses_targets(bridge_context: AgentContext, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(bridge_context.document.preview_bytes)
    targets: list[tools_render.ReviewTarget] = [tools_render.ReviewTarget(label, point, "test target")
        for label, point in (("base 1", BASE_WORLD), ("densest object cluster", CLUSTER_WORLD))]
    monkeypatch.setattr(tools_render, "default_game_targets", lambda *_: targets)
    monkeypatch.setattr(tools_render, "_capture_comparison_views", lambda *_: {})
    cameras: list[CameraSpec] = []

    def capture(context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: tools_render.CaptureResult | None = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        cameras.append(camera)
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8), tools_render.RenderMetadata(
            "game-shader", camera.kind, size_px, [])

    monkeypatch.setattr(tools_render, "_render_camera", capture)
    result: ToolResult = tools_render.compare_views(bridge_context, {"reference_map": str(reference),
        "views": [{"view": "game", "size": SIZE_PX}]})
    assert len(result.images) == len(targets)
    assert cameras[0] == cameras[1]
    assert cameras[2] == cameras[3]
    assert [view["target"] for view in result.data["views"]] == [target.target for target in targets]


def test_list_bridges_reports_measurements_and_failures(bridge_context: AgentContext) -> None:
    before: bytes = bridge_context.document.preview_bytes
    result: ToolResult = run_tool(bridge_context, "list_bridges", {})
    bridges: dict[str, Any] = {bridge["type"]: bridge for bridge in result.data["bridges"]}
    assert not TOOLS["list_bridges"].mutates
    assert bridges["PROP_LONG_BRIDGE"]["usable_span_world_units"] == 760.0
    assert bridges["PROP_LONG_BRIDGE"]["deck_width_world_units"] == 80.0
    assert bridges["PROP_BROKEN_BRIDGE"]["usable_span_world_units"] is None
    assert "missing.alo" in bridges["PROP_BROKEN_BRIDGE"]["measurement_error"]
    assert bridge_context.document.preview_bytes == before


@pytest.mark.parametrize("name,family", [("PROP_TEMPERATE_FELUCIA_LANDBRIDGE", "FELUCIA"),
    ("PROP_THEED_BRIDGE", "NABOO"), ("IMPERIAL_BRIDGE", None), ("UM05_PROP_BRIDGE", None)])
def test_bridge_families(name: str, family: str | None) -> None:
    assert tools_terrain._bridge_family(name) == family


def test_bridge_family_and_unavailable_span_warn_before_placement(bridge_context: AgentContext,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_terrain.fields, "read_value", lambda *_: "Endor")
    # Endor's own maps are not read here: with no planet evidence the requested family bridge stands.
    monkeypatch.setattr(planet_crossings, "read_planet_crossing_evidence",
                        lambda _context: planet_crossings.PlanetCrossingEvidence("Endor", None, None, None))
    assert bridge_context.game is not None
    bridge_context.game.catalogue.definitions["PROP_FELUCIA_BRIDGE"] = bridge_context.game.catalogue.definitions["PROP_C"]
    choice: TemplateChoice = TemplateChoice("PROP_FELUCIA_BRIDGE", "xml")
    monkeypatch.setattr(tools_terrain, "resolve_type", lambda *_: choice)
    original_resolve: Callable[[TemplateChoice], Any] = bridge_context.provider.resolve
    base_choice: TemplateChoice = next(candidate for candidate in bridge_context.provider.choices() if candidate.name == "PROP_C")
    monkeypatch.setattr(bridge_context.provider, "resolve", lambda _: original_resolve(base_choice))
    result: ToolResult = run_tool(bridge_context, "place_bridge", {"type": choice.name,
        "start": [500.0, 600.0], "end": [500.0 + CROSSING_WORLD, 600.0]})
    assert "FELUCIA differs from map planet ENDOR" in result.warning
    assert len(result.data["warnings"]) == 1


def test_same_family_reach_boundary(bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    """On an Endor map a channel wider than the widest Endor bridge reaches (its 240 deck and two 40 pads) is refused,
    even for a longer bridge of another family."""
    monkeypatch.setattr(tools_terrain.fields, "read_value", lambda *_: "Endor")
    # Endor's own maps are not read here: with no planet evidence the requested family bridge stands.
    monkeypatch.setattr(planet_crossings, "read_planet_crossing_evidence",
                        lambda _context: planet_crossings.PlanetCrossingEvidence("Endor", None, None, None))
    choice: TemplateChoice = TemplateChoice("PROP_ENDOR_BRIDGE", "xml")
    bridges: list[tools_terrain.BridgeMeasurement] = [tools_terrain.BridgeMeasurement(choice.name, "ENDOR", 200.0, 40.0, 240.0)]
    half_reach_world: float = ENDOR_REACH_WORLD * HALF_RATIO
    tools_terrain._refuse_channel_wider_than_bridge(bridge_context, choice, LONGER_DECK_SPAN_WORLD, CROSSING_MIDPOINT_WORLD,
                                                    (half_reach_world, half_reach_world), bridges)
    before: bytes = bridge_context.document.preview_bytes
    with pytest.raises(AgentToolError, match=f"Widest ENDOR-family bridge: PROP_ENDOR_BRIDGE, reaching "
                                             f"{ENDOR_REACH_WORLD:g}"):
        tools_terrain._refuse_channel_wider_than_bridge(bridge_context, choice, LONGER_DECK_SPAN_WORLD, CROSSING_MIDPOINT_WORLD,
                                                        (half_reach_world, half_reach_world + 1), bridges)
    assert bridge_context.document.preview_bytes == before


def test_stock_skirmish_targets_stay_in_bounds() -> None:
    from tededit import headless
    from tededit.agent import reference
    from tededit.document import MapDocument
    from tededit.gamedata import find_game_roots

    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Shipped game data unavailable")
    game: headless.Game = headless.load_game(roots[0])
    maps: tuple[reference.ReferenceMap, ...] = reference.list_reference_maps(game.data)
    assert maps
    for metadata in maps:
        document: MapDocument = MapDocument.from_bytes(game.data.read(metadata.map), persist_cache=False)
        context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
        targets: list[tools_render.ReviewTarget] = tools_render.default_game_targets(context)
        starts: int = len(gameplay.start_markers(document))
        assert sum(target.label.startswith("base ") for target in targets) == starts, metadata.map
        bounds: tuple[float, float, float, float] = document.placement_bounds()
        for target in targets:
            assert np.isfinite(target.target).all(), (metadata.map, target)
            assert bounds[0] <= target.target[0] <= bounds[1], (metadata.map, target)
            assert bounds[2] <= target.target[1] <= bounds[3], (metadata.map, target)
            if target.label == "largest landmark":
                playable: tuple[float, float, float, float] = review_bounds(document)
                assert playable[0] <= target.target[0] <= playable[1], (metadata.map, target)
                assert playable[2] <= target.target[1] <= playable[3], (metadata.map, target)


def test_automatic_game_set_shares_image_budget(bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    targets: list[tools_render.ReviewTarget] = [tools_render.ReviewTarget(label, CLUSTER_WORLD, "budget test")
        for label in ("base 0", "base 1", "densest object cluster", "largest landmark", "whole playable area")]
    monkeypatch.setattr(tools_render, "default_game_targets", lambda *_: targets)
    monkeypatch.setattr(tools_render, "_capture_comparison_views", lambda *_: {})
    monkeypatch.setattr(tools_render, "MAX_RESULT_IMAGE_BYTES", BUDGET_TEST_BYTES)
    random: np.random.Generator = np.random.default_rng(BUDGET_TEST_SEED)

    def capture(context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: tools_render.CaptureResult | None = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        image: np.ndarray = random.integers(0, CHANNEL_VALUE_COUNT, (size_px, size_px, RGBA_CHANNELS), dtype=np.uint8)
        return image, tools_render.RenderMetadata("game-shader", camera.kind, size_px, [])

    monkeypatch.setattr(tools_render, "_render_camera", capture)
    result: ToolResult = tools_render.render_view(bridge_context, {"view": "game", "size": BUDGET_TEST_SIZE_PX})
    assert len(result.images) == len(targets)
    assert result.data["image_delivery"]["resized"]
    assert result.data["image_delivery"]["base64_bytes"] <= BUDGET_TEST_BYTES
    assert all(target.label in image.caption for target, image in zip(targets, result.images, strict=True))


def test_game_only_live_capture_is_not_replaced_by_host(bridge_context: AgentContext) -> None:
    bridge_context.capture_game_view = lambda camera, size_px: np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8)
    camera: CameraSpec = CameraSpec("game", CLUSTER_WORLD)
    assert tools_render._capture_comparison_views(bridge_context, [camera], [SIZE_PX]) == {}


def test_whole_area_overview_capture_turns_fog_off(bridge_context: AgentContext) -> None:
    fog_by_view: list[bool] = []

    def capture(camera: object, size_px: int, *, fog: bool = True) -> np.ndarray:
        fog_by_view.append(fog)
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8)

    bridge_context.capture_game_view = capture
    tools_render.render_view(bridge_context, {"view": "game", "size": SIZE_PX})
    overview_count: int = sum(not fog for fog in fog_by_view)
    assert overview_count == 1 and len(fog_by_view) > overview_count


def test_largest_named_region_ignores_navigation_zones(bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    cells: tuple[tuple[int, int, int], ...] = ((30, 30, 1), (31, 30, 1), (32, 30, 1))
    zones: tuple[ZoneInfo, ...] = (
        ZoneInfo(1, "New Zone 1", None, (), (), cells + cells, 0),
        ZoneInfo(2, "Ruins", None, (), (), cells, 0),
        ZoneInfo(3, "Gate", None, (), (), cells[:1], 0),
    )
    monkeypatch.setattr(bridge_context.document, "zones", zones)
    targets: list[tools_render.ReviewTarget] = tools_render.default_game_targets(bridge_context)
    landmark: tools_render.ReviewTarget = next(target for target in targets if target.label == "largest landmark")
    assert landmark.selection_reason == "largest named zone: Ruins, 3 cells"
    assert landmark.target == (620.0, 600.0)


def test_family_span_refusal_preserves_map_and_redo(bridge_context: AgentContext,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge fixture's channel is 180 between its lips (halfway up its one-vertex walls, 90 either side of x 600):
    an Endor bridge reaching exactly that places, one reaching a unit less is refused with the map untouched."""
    monkeypatch.setattr(tools_terrain.fields, "read_value", lambda *_: "Endor")
    # Endor's own maps are not read here: with no planet evidence the requested family bridge stands.
    monkeypatch.setattr(planet_crossings, "read_planet_crossing_evidence",
                        lambda _context: planet_crossings.PlanetCrossingEvidence("Endor", None, None, None))
    fitting_deck_world: float = FIXTURE_LIP_SPAN_WORLD - 2 * tools_terrain.BRIDGE_BEARING_OVERLAP_WORLD
    measured: list[tools_terrain.BridgeMeasurement] = [tools_terrain.BridgeMeasurement(
        "PROP_ENDOR_BRIDGE", "ENDOR", CROSSING_WORLD, 40.0, fitting_deck_world)]
    monkeypatch.setattr(tools_terrain, "_measure_bridge_catalogue", lambda *_: measured)
    arguments: dict[str, Any] = {"type": "PROP_C", "start": [500.0, 600.0],
                                 "end": [500.0 + CROSSING_WORLD, 600.0]}
    run_tool(bridge_context, "place_bridge", arguments)
    assert bridge_context.document.undo()
    before: bytes = bridge_context.document.preview_bytes
    history: tuple[tuple[str, ...], tuple[str, ...]] = bridge_context.document.history.entries()
    measured[0] = replace(measured[0], deck_span_world_units=fitting_deck_world - 1)
    with pytest.raises(AgentToolError, match=f"Widest ENDOR-family bridge: PROP_ENDOR_BRIDGE, reaching "
                                             f"{FIXTURE_LIP_SPAN_WORLD - 1:g}"):
        run_tool(bridge_context, "place_bridge", arguments)
    assert bridge_context.document.preview_bytes == before
    assert bridge_context.document.history.entries() == history


def test_base_camera_centres_team_structures_and_spawns(bridge_context: AgentContext,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    rows: tuple[gameplay.Row, ...] = (
        gameplay.Row(1, gameplay.Kind.START, "TEAM_01_BASE_POSITION_MARKER", 1, 0, (100., 100., 0.)),
        gameplay.Row(2, gameplay.Kind.TEAM, "TEAM_01_BARRACKS", 1, 0, (300., 200., 0.)),
        gameplay.Row(3, gameplay.Kind.SPAWN, "TEAM_01_SPAWN_POINT_MARKER", 1, 0, (150., 500., 0.)),
        gameplay.Row(4, gameplay.Kind.TEAM, "TEAM_02_BARRACKS", 2, 0, (900., 900., 0.)),
    )
    report: gameplay.MarkerReport = gameplay.MarkerReport(rows, {}, 2, 1, ())
    monkeypatch.setattr(tools_render.gameplay, "marker_report", lambda *_: report)
    target: tools_render.ReviewTarget = tools_render.default_game_targets(bridge_context)[0]
    assert target.target == (200., 300.)
    assert "bounding box" in target.selection_reason


def test_fifth_view_fits_playable_area_and_uses_game_defaults(bridge_context: AgentContext) -> None:
    from itertools import product
    from tededit import camera_math
    from tededit.agent.views import camera_from_arguments, project_point, OVERVIEW_PITCH_DEGREES
    requests: list[tuple[tools_render.ReviewTarget, dict[str, object]]] = tools_render._review_arguments(bridge_context, {"view": "game"})
    game: GameData | None = bridge_context.game.data if bridge_context.game else None
    default: camera_math.GameCameraTable = camera_math.game_table(game, False)
    for target, arguments in requests[:-1]:
        camera: EditorCamera = camera_from_arguments(bridge_context.document, arguments).resolve(bridge_context.document, game)
        assert camera.pitch_deg == default.pitch
        assert camera.distance == default.distance
    target, arguments = requests[-1]
    assert target.label == "whole playable area"
    camera: EditorCamera = camera_from_arguments(bridge_context.document, arguments).resolve(bridge_context.document, game)
    assert camera.pitch_deg == OVERVIEW_PITCH_DEGREES
    bounds: tuple[float, float, float, float] = bridge_context.document.placement_bounds()
    heights: np.ndarray = bridge_context.document.to_model().heights
    for corner in product(bounds[:2], bounds[2:], (float(heights.min()), float(heights.max()))):
        assert project_point(camera, corner, SIZE_PX) is not None


def test_comparison_freezes_whole_area_pose(bridge_context: AgentContext, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.document import MapDocument
    # The fake game data has no texture store for texture_edge_contrast or the paint layer's rock carriers.
    monkeypatch.setattr("tededit.agent.census.measure_texture_edge_contrast", lambda *_: None)
    monkeypatch.setattr("tededit.agent.census.measure_paint_layer", lambda *_: None)
    reference: Path = tmp_path / "larger-reference.ted"
    source: MapDocument = MapDocument.new("land", patches="8x8", persist_cache=False)
    reference.write_bytes(source.preview_bytes)
    poses: list[EditorCamera] = []

    def capture(context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: tools_render.CaptureResult | None = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        poses.append(camera.resolve(context.document, None))
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8), tools_render.RenderMetadata(
            "game-shader", camera.kind, size_px, [])

    monkeypatch.setattr(tools_render, "_capture_comparison_views", lambda *_: {})
    monkeypatch.setattr(tools_render, "_render_camera", capture)
    result: ToolResult = tools_render.compare_views(bridge_context, {"reference_map": str(reference),
        "views": [{"view": "game", "size": SIZE_PX}]})
    assert result.data["views"][-2]["label"] == "whole playable area"
    assert result.data["views"][-1]["label"] == tools_render.TOP_OVERVIEW_LABEL
    current: EditorCamera = poses[-4]
    other: EditorCamera = poses[-3]
    assert current.pitch_deg == other.pitch_deg == 45.0
    assert current.distance == other.distance
    np.testing.assert_array_equal(current.target, other.target)


def test_base_camera_includes_owned_structures(bridge_context: AgentContext,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    start: gameplay.Row = gameplay.Row(1, gameplay.Kind.START, "TEAM_01_BASE_POSITION_MARKER", 1, 1,
                                      (100., 100., 0.))
    report: gameplay.MarkerReport = gameplay.MarkerReport((start,), {}, 1, 1, ())
    structure: ObjectInfo = ObjectInfo(2, 0, (500., 300., 0.), (0., 0., 0.), False, owner=1)
    monkeypatch.setattr(bridge_context.document, "objects", (structure,))
    monkeypatch.setattr(bridge_context.provider, "chip", lambda *_: "Structures")
    assert tools_render._find_base_targets(bridge_context, report)[0].target == (300., 200.)


def test_authored_landmark_precedes_zone_and_relief_and_follows_objects(
    bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    placed: ObjectInfo = ObjectInfo(1, 0, (*CLUSTER_WORLD, 0.), (0., 0., 0.), False)
    monkeypatch.setattr(bridge_context.document, "objects", (placed,))
    monkeypatch.setattr(bridge_context.document, "zones", (
        ZoneInfo(1, "Outer rim", None, (), (), ((1, 1, 1),), 0),))
    record_landmark(bridge_context.document, "crashed_ship", [placed.objectid], LANDMARK_RADIUS_WORLD)
    targets: list[tools_render.ReviewTarget] = tools_render.default_game_targets(bridge_context)
    landmark: tools_render.ReviewTarget = next(target for target in targets if target.label == "largest landmark")
    assert landmark.target == CLUSTER_WORLD
    assert landmark.selection_reason == "placed landmark: crashed_ship, 1 surviving objects"
    moved: ObjectInfo = ObjectInfo(1, 0, (700., 800., 0.), (0., 0., 0.), False)
    monkeypatch.setattr(bridge_context.document, "objects", (moved,))
    assert next(target for target in tools_render.default_game_targets(bridge_context)
                if target.label == "largest landmark").target == moved.position[:2]
    monkeypatch.setattr(bridge_context.document, "objects", ())
    assert "named zone" in next(target for target in tools_render.default_game_targets(bridge_context)
                                if target.label == "largest landmark").selection_reason


def test_relief_ignores_outer_rim_and_samples_only_playable_vertices(
    bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = bridge_context.document
    monkeypatch.setattr(document, "playable_bounds", lambda: (
        (PLAYABLE_MIN_WORLD, PLAYABLE_MIN_WORLD), (PLAYABLE_MAX_WORLD, PLAYABLE_MAX_WORLD)))
    heights: np.ndarray = np.zeros_like(document.to_model().heights)
    heights[:round(PLAYABLE_MIN_WORLD / tools_render.shaping.CELL), :] = OUTER_RIM_HEIGHT_WORLD
    hill_cell: int = round(CLUSTER_WORLD[0] / tools_render.shaping.CELL)
    heights[hill_cell, hill_cell] = INTERIOR_HILL_HEIGHT_WORLD
    minimum: np.ndarray = np.array((PLAYABLE_MIN_WORLD, PLAYABLE_MIN_WORLD))
    extent: np.ndarray = np.full_like(minimum, PLAYABLE_MAX_WORLD - PLAYABLE_MIN_WORLD)
    target: tools_render.ReviewTarget = tools_render._find_relief_target(heights, minimum, extent)
    assert target.target == CLUSTER_WORLD
    assert "40 world units" in target.selection_reason
    assert review_bounds(document) == (PLAYABLE_MIN_WORLD, PLAYABLE_MAX_WORLD,
                                       PLAYABLE_MIN_WORLD, PLAYABLE_MAX_WORLD)


def test_subcell_playable_bounds_keep_relief_target_inside() -> None:
    minimum: np.ndarray = np.array((1., 1.))
    extent: np.ndarray = np.ones_like(minimum)
    target: tools_render.ReviewTarget = tools_render._find_relief_target(np.zeros((2, 2)), minimum, extent)
    assert np.all(np.asarray(target.target) >= minimum)
    assert np.all(np.asarray(target.target) <= minimum + extent)
