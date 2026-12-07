"""W6 agent workflow regressions; temporary documents and injected settings never touch user state."""
from __future__ import annotations

from dataclasses import replace
from collections import Counter
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from tededit import headless, scatter
from tededit.agent.authoring import layout_planner, sites
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import compositions, tools_layout, tools_objects, tools_render, tools_review, tools_sites
from tededit.agent.background import GameFolders
from tededit.agent.server import SESSION_OPTIONAL_TOOLS, call_tool, tool_schema
from tededit.agent.sessions import SessionTable
from tededit.agent.tools_objects import MAX_AGENT_SCATTER_OBJECTS, ScatterLayer, WeightedType
from tededit.agent.tools_paint import BASE_PLATE_AREAS_KEY
from tededit.agent.views import CameraSpec
from tededit.document import MapDocument
from tededit.sidecar import Sidecar
from generator_helpers import generator_map
from test_agent_district import ARGUMENTS, district_context as district_context
from test_agent_frame_layout import layout_arguments
from test_agent_gameplay import marker_context as marker_context
from test_agent_objects import SCATTER_ARGUMENTS, object_context as object_context
from test_agent_sites import site_context as site_context, stock_game as stock_game

MAP_SIDE_VERTICES = 125
ACCEPTED_SPREAD_RATIO = 0.14
REFUSED_SPREAD_RATIO = 0.15
LARGE_SCATTER_DENSITY_PER_HECTARE = 128.0
OVERVIEW_SIZE_PX = 501
TEST_COLOUR_VALUE = 200
STRIPE_CENTRE_WORLD = 1240.0
STRIPE_HALF_WIDTH_WORLD = 310.0
MAX_RESAMPLE_ERROR_PX = 3
TERRAIN_RAISE_RAW_UNITS = 1000
DISTRICT_AREA_SHIFT_WORLD = 20.0
SHIPPED_ENDOR_DENSITY_PER_HECTARE = 0.39
FOREST_MIN_SPACING_WORLD = 40.0
FOREST_SEED = 32
LARGE_PRESET_MIN_OBJECTS = 4000
# The rim inset clips the stand's polygon slightly inside the whole map.
FOREST_TARGET_TOLERANCE_RATIO = 0.1


def layout_context(tmp_path: Path) -> tuple[AgentContext, dict[str, Any]]:
    document: MapDocument = generator_map(tmp_path, MAP_SIDE_VERTICES,
        heights=np.zeros((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), np.int16))
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    return context, layout_arguments(document, lane_count=1, choke_count=0)


def test_apply_uses_stored_plan_without_calling_planner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context, arguments = layout_context(tmp_path)
    planned: ToolResult = run_tool(context, "plan_layout", arguments)

    def unexpected_plan(*_: object) -> None:
        pytest.fail("apply_layout must not invoke the planner")

    monkeypatch.setattr(layout_planner, "plan_layout", unexpected_plan)
    applied: ToolResult = run_tool(context, "apply_layout", {**arguments, "recipe": tools_layout.GRADE_ONLY_RECIPE})
    assert applied.data["routes"] == planned.data["routes"]


@pytest.mark.parametrize("change", ["heights", "bounds", "arguments"])
def test_stale_layout_names_change_and_does_not_edit(tmp_path: Path, change: str,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    context, arguments = layout_context(tmp_path)
    run_tool(context, "plan_layout", arguments)
    if change == "heights":
        heights: np.ndarray = context.document.heights.copy()
        heights[0, 0] += 1
        context.document.apply_shape(slice(0, MAP_SIDE_VERTICES), slice(0, MAP_SIDE_VERTICES), heights,
                                     label="Change terrain")
        expected = "terrain heights"
    elif change == "bounds":
        monkeypatch.setattr(context.document, "playable_bounds", lambda: ((100.0, 100.0), (2200.0, 2200.0)))
        expected = "playable bounds"
    else:
        arguments["seed"] += 1
        expected = "layout arguments"
    before: bytes = context.document.preview_bytes
    with pytest.raises(AgentToolError, match=f"Replan:.*{expected}"):
        run_tool(context, "apply_layout", {**arguments, "recipe": tools_layout.GRADE_ONLY_RECIPE})
    assert context.document.preview_bytes == before


@pytest.mark.parametrize("spread,accepted", [(ACCEPTED_SPREAD_RATIO, True), (REFUSED_SPREAD_RATIO, False)])
def test_layout_apply_balance_limit(tmp_path: Path, spread: float, accepted: bool) -> None:
    context, arguments = layout_context(tmp_path)
    run_tool(context, "plan_layout", arguments)
    stored: tools_layout.StoredLayoutPlan = context.document._agent_layout_plan
    checks: layout_planner.LayoutChecks = replace(stored.plan.checks, is_balanced=False, balance_spread_ratio=spread)
    context.document._agent_layout_plan = replace(stored, plan=replace(stored.plan, checks=checks))
    if not accepted:
        with pytest.raises(AgentToolError, match="under 15%"):
            run_tool(context, "apply_layout", {**arguments, "recipe": tools_layout.GRADE_ONLY_RECIPE})
        return
    result: ToolResult = run_tool(context, "apply_layout", {**arguments, "recipe": tools_layout.GRADE_ONLY_RECIPE})
    assert "pad placement" in result.warning


@pytest.mark.parametrize("raise_terrain", [False, True])
def test_base_rebuild_replaces_its_objects_and_area_records(site_context: AgentContext, raise_terrain: bool) -> None:
    arguments: dict[str, object] = {"team": 0, "pad_slot": 1, "planet": "Tatooine", "seed": 3}
    unrelated_count: int = len(site_context.document.objects)
    run_tool(site_context, "build_base_site", arguments)
    document: MapDocument = site_context.document
    if raise_terrain:
        document.apply_shape(slice(0, document.height), slice(0, document.width),
            document.heights + TERRAIN_RAISE_RAW_UNITS, label="Raise terrain", offsets=document.ground_offsets())
    before: bytes = document.preview_bytes
    sidecar_before: Sidecar = document.sidecar
    run_tool(site_context, "build_base_site", {**arguments, "seed": 4})
    records: list[compositions.CompositionRecord] = compositions.read_compositions(document)
    assert len(records) == 1
    assert len(document.objects) == len(records[0]["object_ids"]) + unrelated_count
    assert document.preview_bytes != before
    areas: list[object] = json.loads(dict(document.sidecar.extra)[BASE_PLATE_AREAS_KEY])
    assert len(areas) == len(records[0]["added_areas"])
    assert document.undo()
    assert document.preview_bytes == before
    assert document.sidecar == sidecar_before


def test_base_radius_refusal_reports_reusable_maximum(site_context: AgentContext,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = site_context.document
    monkeypatch.setattr(document, "playable_bounds", lambda: ((500.0, 500.0), (2800.0, 2800.0)))
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match="below MIN_FITTED_CLEARING_RADIUS_WORLD"):
        run_tool(site_context, "build_base_site", {"team": 0, "pad_slot": 1, "planet": "Tatooine", "radius": 900.0})
    assert document.preview_bytes == before
    centre: tuple[float, float] = (700.0, 700.0)
    bounds: tuple[float, float, float, float] = (500.0, 500.0, 2800.0, 2800.0)
    maximum_world: float = tools_sites._largest_fitting_radius(centre, (), 0, bounds)
    assert tools_sites._clearing_fits(sites.plan_base_plate_outline(centre, (), maximum_world, 0), maximum_world, bounds)
    assert not tools_sites._clearing_fits(sites.plan_base_plate_outline(centre, (), maximum_world + 1, 0), maximum_world + 1, bounds)


@pytest.mark.parametrize("raise_terrain,shift_area", [(False, False), (True, False), (False, True)])
def test_district_rebuild_replaces_full_uncapped_object_roster(district_context: AgentContext,
                                                             raise_terrain: bool, shift_area: bool) -> None:
    document: MapDocument = district_context.document
    arguments: dict[str, object] = {**ARGUMENTS, "area": [list(point) for point in ARGUMENTS["area"]]}
    run_tool(district_context, "build_district", arguments)
    if raise_terrain:
        document.apply_shape(slice(0, document.height), slice(0, document.width),
            document.heights + TERRAIN_RAISE_RAW_UNITS, label="Raise terrain", offsets=document.ground_offsets())
    before: bytes = document.preview_bytes
    sidecar_before: Sidecar = document.sidecar
    first: compositions.CompositionRecord = compositions.read_compositions(document)[0]
    if shift_area:
        arguments["area"] = [[x + DISTRICT_AREA_SHIFT_WORLD, y] for x, y in arguments["area"]]
    result: ToolResult = run_tool(district_context, "build_district", {**arguments, "seed": 20})
    assert result.data["replaced_district_object_ids"] == sorted(first["object_ids"])
    assert len(compositions.read_compositions(document)) == 1
    assert len(document.objects) == len(compositions.read_compositions(document)[0]["object_ids"])
    assert document.preview_bytes != before
    assert document.undo()
    assert document.preview_bytes == before
    assert document.sidecar == sidecar_before


def test_team_marker_is_a_planner_base(marker_context: AgentContext) -> None:
    for player, position in enumerate(([100.0, 120.0], [500.0, 500.0])):
        run_tool(marker_context, "place_marker", {"kind": "team", "player": player, "position": position})
    # Routes lead to captures, so read_layout_request refuses a map without one.
    run_tool(marker_context, "place_marker", {"kind": "capture", "position": [300.0, 300.0]})
    request: layout_planner.LayoutRequest = tools_layout.read_layout_request(marker_context, {})
    assert request.bases == ((100.0, 120.0), (500.0, 500.0))
    pad: ToolResult = run_tool(marker_context, "place_marker", {"kind": "buildpad_position", "position": [200.0, 200.0]})
    assert pad.data["type"] == "TEAM_00_BUILDPADS_POSITION"


def test_agent_scatter_exceeds_editor_budget_in_one_undo_step(object_context: AgentContext,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    # The budget is measured over the whole small terrain; the W8 rim inset would leave too little of it.
    monkeypatch.setattr(tools_objects, "RIM_INSET_WORLD", 0.0)
    arguments: dict[str, object] = {**SCATTER_ARGUMENTS, "density_per_hectare": LARGE_SCATTER_DENSITY_PER_HECTARE,
        "polygon": [[0.0, 0.0], [800.0, 0.0], [800.0, 800.0], [0.0, 800.0]],
        "min_spacing": 0.0, "cluster_count": 8, "cluster_radius_world": 200.0,
        "allow_outside_playable": True}
    before: bytes = object_context.document.preview_bytes
    result: ToolResult = run_tool(object_context, "scatter_objects", arguments)
    assert scatter.MAX_FIELD_OBJECTS < result.data["count"] <= MAX_AGENT_SCATTER_OBJECTS
    assert object_context.document.history.entries() == (("Agent: Scatter objects",), ())
    assert object_context.document.undo()
    assert object_context.document.preview_bytes == before
    with pytest.raises(scatter.AreaTooLarge):
        shape: scatter.PolygonShape = scatter.PolygonShape(tuple(tuple(point) for point in arguments["polygon"]))
        scatter.sample_and_claim_clustered_points(np.random.default_rng(0), shape, LARGE_SCATTER_DENSITY_PER_HECTARE,
            scatter.SpacingIndex(), shape.contains, np.array([[400.0, 400.0]]), 200.0, scatter.DEFAULT_CLUSTER_FALLOFF)


@pytest.mark.parametrize("empty_cause", ["zero_density", "outside_map", "already_filled"])
def test_owned_scatter_noop_adds_no_history(object_context: AgentContext, empty_cause: str) -> None:
    arguments: dict[str, object] = dict(SCATTER_ARGUMENTS)
    if empty_cause == "zero_density":
        arguments["density_per_hectare"] = 0.0
    elif empty_cause == "outside_map":
        arguments["polygon"] = [[100000.0, 100000.0], [100100.0, 100000.0], [100100.0, 100100.0]]
    else:
        run_tool(object_context, "scatter_objects", arguments)
    before: bytes = object_context.document.preview_bytes
    entries_before: int = len(object_context.document.history.entries()[0])
    result: ToolResult = run_tool(object_context, "scatter_objects", arguments)
    assert result.data["changed"] is False
    assert object_context.document.preview_bytes == before
    assert len(object_context.document.history.entries()[0]) == entries_before


def test_owned_scatter_rolls_back_cancellation(object_context: AgentContext) -> None:
    before: bytes = object_context.document.preview_bytes

    def cancelled() -> None:
        raise AgentToolError("cancelled")

    object_context.check_cancelled = cancelled
    with pytest.raises(AgentToolError, match="cancelled"):
        run_tool(object_context, "scatter_objects", SCATTER_ARGUMENTS)
    assert object_context.document.preview_bytes == before
    assert object_context.document.history.entries() == ((), ())


def test_owned_scatter_reports_committed_notification_failure(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document

    def _on_document_changed(*_: object) -> None:
        raise RuntimeError("listener broke")

    document.callbacks.append(_on_document_changed)
    result: ToolResult = run_tool(object_context, "scatter_objects", SCATTER_ARGUMENTS)
    document.callbacks.remove(_on_document_changed)
    assert result.warning == "RuntimeError: listener broke"
    assert result.data["count"] > 0
    assert document.history.entries() == (("Agent: Scatter objects",), ())


@pytest.mark.parametrize("name", sorted(SESSION_OPTIONAL_TOOLS))
def test_reference_query_schema_does_not_require_session(name: str) -> None:
    assert "session" not in tool_schema(name).get("required", [])
    assert "session" in tool_schema("compare_views")["required"]


def test_reference_query_without_session_uses_configured_game(stock_game: headless.Game,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    table: SessionTable = SessionTable(lambda: GameFolders())
    monkeypatch.setattr(table, "configured_game", lambda: stock_game)
    listed: ToolResult = call_tool(table, "list_reference_maps", {"kind": "land", "planet": "Endor"})
    assert listed.data["maps"][0]["map"].endswith("_MP_LAND_ENDOR.TED")
    profiled: ToolResult = call_tool(table, "reference_profile", {"map": listed.data["maps"][0]["map"]})
    assert len(profiled.data["profiles"]) == 1
    assert table.sessions == {}


@pytest.mark.parametrize("mixed_renderers", [False, True])
def test_fallback_overviews_share_world_scale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             mixed_renderers: bool) -> None:
    small: MapDocument = generator_map(tmp_path, MAP_SIDE_VERTICES)
    large: MapDocument = MapDocument.new("land", patches="8x8", persist_cache=False)
    reference_path: Path = tmp_path / "reference.ted"
    reference_path.write_bytes(large.preview_bytes)
    context: AgentContext = AgentContext(small, None, headless.provider_for(small, None))

    def stripe(document: MapDocument, *_: object, **__: object) -> np.ndarray:
        xmin, xmax, _, _ = document.placement_bounds()
        x_world: np.ndarray = xmin + (np.arange(OVERVIEW_SIZE_PX) + 0.5) * (xmax - xmin) / OVERVIEW_SIZE_PX
        selected: np.ndarray = np.abs(x_world - STRIPE_CENTRE_WORLD) <= STRIPE_HALF_WIDTH_WORLD
        image: np.ndarray = np.zeros((OVERVIEW_SIZE_PX, OVERVIEW_SIZE_PX, 4), dtype=np.uint8)
        image[:, selected, :3] = TEST_COLOUR_VALUE
        return image

    def capture(supplied: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: object = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        renderer: Literal["game-shader", "terrain-only"] = "game-shader" if mixed_renderers and supplied.document is small else "terrain-only"
        return stripe(supplied.document), tools_render.RenderMetadata(renderer, "top", size_px, [])

    monkeypatch.setattr(tools_render, "_capture_comparison_views", lambda *_: {})
    monkeypatch.setattr(tools_render, "_render_camera", capture)
    monkeypatch.setattr(tools_render.preview, "render_preview", stripe)
    result: ToolResult = tools_render.compare_views(context, {"reference_map": str(reference_path), "format": "png",
        "views": [{"view": "top", "target": [STRIPE_CENTRE_WORLD, STRIPE_CENTRE_WORLD], "size": OVERVIEW_SIZE_PX}]})
    paired: np.ndarray = tools_render.decode_png(result.images[0].png)
    left_count: int = int(np.count_nonzero(paired[0, :OVERVIEW_SIZE_PX, 0]))
    right_count: int = int(np.count_nonzero(paired[0, OVERVIEW_SIZE_PX:, 0]))
    assert abs(left_count - right_count) <= MAX_RESAMPLE_ERROR_PX
    assert left_count > OVERVIEW_SIZE_PX // 5
    row: dict[str, object] = result.data["views"][0]
    xmin, xmax, _, _ = small.placement_bounds()
    assert row["world_units_per_pixel"] == pytest.approx((xmax - xmin) / OVERVIEW_SIZE_PX)
    assert row["scale_pixel_basis"] == "source capture before image_delivery resizing"
    assert row["session"]["renderer"] == row["reference"]["renderer"] == "terrain-only"


def test_full_forest_preset_layers_fit_agent_budget(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    weighted: tuple[WeightedType, ...] = ({"type": "PROP_C", "weight": 1},)
    layers: tuple[ScatterLayer, ...] = (ScatterLayer("canopy", weighted), ScatterLayer("rim", weighted),
        ScatterLayer("ground_cover", weighted, scatter.UNDERGROWTH_DENSITY_RATIO),
        ScatterLayer("accents", weighted, tools_objects.PRESET_ACCENT_DENSITY_RATIO))
    monkeypatch.setattr(tools_objects, "_build_preset_layers", lambda *_: layers)
    # The budget is measured over the whole small terrain; the W8 rim inset would leave too little of it.
    monkeypatch.setattr(tools_objects, "RIM_INSET_WORLD", 0.0)
    arguments: dict[str, object] = {**SCATTER_ARGUMENTS, "preset": "forest_stand",
        "polygon": [[0.0, 0.0], [800.0, 0.0], [800.0, 800.0], [0.0, 800.0]],
        "density_per_hectare": LARGE_SCATTER_DENSITY_PER_HECTARE, "min_spacing": 0.0,
        "cluster_count": 8, "cluster_radius_world": 200.0, "allow_outside_playable": True}
    arguments.pop("types_with_weights")
    result: ToolResult = run_tool(object_context, "scatter_objects", arguments)
    assert result.data["count"] > LARGE_PRESET_MIN_OBJECTS
    assert result.data["count"] <= MAX_AGENT_SCATTER_OBJECTS


def test_scatter_budget_covers_every_shipped_land_map(stock_game: headless.Game) -> None:
    paths: list[str] = stock_game.data.list("DATA/ART/MAPS/_MP_LAND_*.TED")
    assert paths
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(stock_game.data.read(path), persist_cache=False)
        counts: Counter[int] = Counter(placed.type_crc for placed in document.objects)
        assert max(counts.values()) <= MAX_AGENT_SCATTER_OBJECTS, path
        assert len(document.objects) <= MAX_AGENT_SCATTER_OBJECTS, path


def test_whole_endor_forest_stand_at_shipped_density(stock_game: headless.Game) -> None:
    document: MapDocument = MapDocument.new("land", patches="10x10", persist_cache=False)
    document.set_field("map.planet_name", None, "Endor")
    context: AgentContext = AgentContext(document, stock_game, headless.provider_for(document, stock_game))
    # This measures scatter capacity, not dressing: with Endor's check counts read, the check_map C1 budget refuses
    # a whole-map stand past the playable bounds (test_agent_frame_outside_budget covers that).
    tools_review.ensure_review_state(document).has_read_reference_checks = True
    before: bytes = document.preview_bytes
    entries_before: int = len(document.history.entries()[0])
    xmin, xmax, ymin, ymax = document.placement_bounds()
    result: ToolResult = run_tool(context, "scatter_objects", {"preset": "forest_stand",
        "polygon": [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]],
        "density_per_hectare": SHIPPED_ENDOR_DENSITY_PER_HECTARE, "min_spacing": FOREST_MIN_SPACING_WORLD,
        "seed": FOREST_SEED, "allow_outside_playable": True})
    assert scatter.MAX_FIELD_OBJECTS < result.data["count"] <= MAX_AGENT_SCATTER_OBJECTS
    # density_per_hectare is the stand's total over all its layers, so the map gets the shipped count.
    whole_map_hectares: float = (xmax - xmin) * (ymax - ymin) / scatter.AREA_UNIT
    assert result.data["target"] == pytest.approx(SHIPPED_ENDOR_DENSITY_PER_HECTARE * whole_map_hectares,
                                                  rel=FOREST_TARGET_TOLERANCE_RATIO)
    assert len(document.history.entries()[0]) == entries_before + 1
    assert document.undo()
    assert document.preview_bytes == before


def test_composition_overlap_handles_concave_and_crossing_polygons() -> None:
    horizontal = ((0.0, 1.0), (4.0, 1.0), (4.0, 2.0), (0.0, 2.0))
    vertical = ((1.0, 0.0), (2.0, 0.0), (2.0, 4.0), (1.0, 4.0))
    assert compositions.polygons_overlap(horizontal, vertical)
    distant = tuple((x + 10.0, y) for x, y in vertical)
    assert not compositions.polygons_overlap(horizontal, distant)
    assert compositions.polygons_overlap(horizontal, horizontal)
    assert compositions.polygons_overlap(horizontal, tuple(reversed(horizontal)))
    lower_triangle = ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0))
    upper_triangle = ((2.0, 0.0), (2.0, 2.0), (0.0, 2.0))
    assert not compositions.polygons_overlap(lower_triangle, upper_triangle)
    square = ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))
    assert compositions.polygons_overlap(lower_triangle, square)
    concave = ((0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0))
    notch = ((1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0))
    assert not compositions.polygons_overlap(concave, notch)


def test_composition_preserves_reused_ids(district_context: AgentContext) -> None:
    document: MapDocument = district_context.document
    run_tool(district_context, "build_district", {**ARGUMENTS, "area": [list(point) for point in ARGUMENTS["area"]]})
    recorded: list[compositions.CompositionRecord] = compositions.read_compositions(document)
    document.delete_objects(recorded[0]["object_ids"])
    replacement: ToolResult = run_tool(district_context, "place_objects", {"type": "PROP_C", "positions": [[40.0, 40.0]]})
    assert replacement.data["ids"][0] in recorded[0]["object_ids"]
    with document.agent_step("Remove recorded district"):
        removed: set[int] = compositions.remove_compositions(document, recorded)
    assert not removed
    assert [placed.objectid for placed in document.objects] == replacement.data["ids"]


def test_composition_restores_owned_paint_and_preserves_later_edits(district_context: AgentContext) -> None:
    document: MapDocument = district_context.document
    before: np.ndarray = document.layers.copy()
    painted: np.ndarray = before.copy()
    painted[0, :2] = 1
    with document.agent_step("Paint composition"):
        document._apply_plane("layers", slice(0, document.height), slice(0, document.width), painted, label="Paint")
        compositions.record_composition(document, kind="district", owner="", area=[], object_ids=[],
            layers_before=before, area_key=BASE_PLATE_AREAS_KEY, areas_before=[])
    painted[0, 0] = 2
    document._apply_plane("layers", slice(0, document.height), slice(0, document.width), painted, label="Later paint")
    with document.agent_step("Replace composition"):
        compositions.remove_compositions(document, compositions.read_compositions(document))
    assert document.layers[0, 0] == 2
    assert document.layers[0, 1] == before[0, 1]


def test_composition_ownership_survives_save_reopen(district_context: AgentContext, tmp_path: Path) -> None:
    document: MapDocument = district_context.document
    run_tool(district_context, "build_district", {**ARGUMENTS, "area": [list(point) for point in ARGUMENTS["area"]]})
    recorded: list[compositions.CompositionRecord] = compositions.read_compositions(document)
    destination: Path = tmp_path / "district.ted"
    document.save(destination)
    reopened: MapDocument = MapDocument.open(destination)
    assert compositions.read_compositions(reopened) == recorded
    with reopened.agent_step("Replace saved district"):
        removed: set[int] = compositions.remove_compositions(reopened, recorded)
    assert removed == set(recorded[0]["object_ids"])
    assert not reopened.objects
