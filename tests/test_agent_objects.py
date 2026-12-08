"""Analytic object tool checks over synthetic maps; all user folders are isolated by conftest."""
from collections import Counter
from unittest.mock import Mock

import numpy as np
import pytest

from tededit import object_layers, placement_tools, prefabs, scatter
from tededit.agent.authoring import district
from tededit.agent import AgentContext, AgentToolError, TOOLS, ToolResult, run_tool
from tededit.agent.tools_objects import (
    MAX_REPORTED_OVERLAP_PAIRS,
    OVERLAP_CLEARANCE_WORLD,
    OverlapPair,
    ScatterPreview,
    find_object_overlaps,
    measure_footprint_overlap,
)
from tededit.document import MapDocument

from editing_helpers import object_map, retype_provider

HEADING_DEGREES = 90.
EXPLICIT_Z_WORLD = 75.
SCATTER_COUNT = 16
EXPECTED_WEIGHTED_COUNTS: dict[str, int] = {"PROP_A": 4, "PROP_C": 12}
MIN_SPACING_WORLD = 40.
POLYGON_WORLD = [[200., 200.], [600., 200.], [600., 600.], [200., 600.]]
SCATTER_ARGUMENTS: dict[str, object] = {
    "types_with_weights": [{"type": "PROP_C", "weight": 1}], "polygon": POLYGON_WORLD,
    "density_per_hectare": 1., "min_spacing": MIN_SPACING_WORLD, "seed": 17, "cluster_count": 0}
OVERLAP_TEST_FOOTPRINT_WORLD: district.Footprint = (100.0, 80.0, -50.0, -40.0)
INNER_OVERLAP_FOOTPRINT_WORLD: district.Footprint = (20.0, 20.0, -10.0, -10.0)
OVERLAP_TEST_POSITION_WORLD = (400.0, 400.0)
PARTIAL_OVERLAP_OFFSET_WORLD = 25.0
ROTATED_OVERLAP_HEADING_DEGREES = 37.0


@pytest.fixture
def object_context() -> AgentContext:
    document: MapDocument = object_map()
    return AgentContext(document, None, retype_provider(document))


def test_place_objects_exact_transform_and_undo(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(object_context, "place_objects", {
        "type": "prop_c", "positions": [[200., 220., EXPLICIT_Z_WORLD], [300., 320.]], "heading": HEADING_DEGREES})
    assert [document.object(oid).position for oid in result.data["ids"]] == [(200., 220., 0.), (300., 320., 0.)]
    assert [document.object(oid).rotation for oid in result.data["ids"]] == [(0., 0., HEADING_DEGREES)] * 2
    assert document.history.entries() == (("Agent: Place objects",), ())
    assert document.undo()
    assert document.preview_bytes == before


def test_place_objects_explicit_land_height(object_context: AgentContext) -> None:
    result: ToolResult = run_tool(object_context, "place_objects", {
        "type": "PROP_C", "positions": [[200., 220., EXPLICIT_Z_WORLD]], "drop_to_terrain": False})
    assert object_context.document.object(result.data["ids"][0]).position == (200., 220., EXPLICIT_Z_WORLD)


@pytest.mark.parametrize("drop_to_terrain", (True, False))
def test_place_overlap_reports_pairs_and_preserves_undo(object_context: AgentContext, drop_to_terrain: bool) -> None:
    document: MapDocument = object_context.document
    document.obstacle_footprint = lambda type_crc: OVERLAP_TEST_FOOTPRINT_WORLD
    first: ToolResult = run_tool(object_context, "place_objects", {"type": "PROP_C", "positions": [list(OVERLAP_TEST_POSITION_WORLD)]})
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(object_context, "place_objects", {
        "type": "PROP_C", "positions": [list(OVERLAP_TEST_POSITION_WORLD)], "drop_to_terrain": drop_to_terrain,
    })
    pair: OverlapPair = next(pair for pair in result.data["overlaps"] if first.data["ids"][0] in pair["ids"])
    assert pair["types"] == ("PROP_C", "PROP_C")
    assert pair["positions"] == ((*OVERLAP_TEST_POSITION_WORLD, 0.0),) * 2
    assert pair["smaller_footprint_share"] == pytest.approx(1.0)
    assert pair["extra_separation_world"] == pytest.approx(OVERLAP_TEST_FOOTPRINT_WORLD[1] + OVERLAP_CLEARANCE_WORLD)
    assert "extra separation" in result.warning and "PROP_C" in result.warning
    assert document.undo() and document.preview_bytes == before


def test_overlap_warns_once_per_new_pair_and_caps_details(object_context: AgentContext) -> None:
    object_context.document.obstacle_footprint = lambda type_crc: OVERLAP_TEST_FOOTPRINT_WORLD
    member_count: int = MAX_REPORTED_OVERLAP_PAIRS + 1
    result: ToolResult = run_tool(object_context, "place_objects", {
        "type": "PROP_C", "positions": [list(OVERLAP_TEST_POSITION_WORLD)] * member_count,
    })
    assert result.data["overlap_count"] == member_count * (member_count - 1) // 2
    assert len(result.data["overlaps"]) == MAX_REPORTED_OVERLAP_PAIRS
    isolated: ToolResult = run_tool(object_context, "place_objects", {"type": "PROP_C", "positions": [[800.0, 800.0]]})
    assert isolated.data["overlap_count"] == 0
    assert isolated.warning is None


def test_overlap_uses_rotated_rectangles_and_smaller_area() -> None:
    outer: district.Polygon = district.rectangle((0.0, 0.0), ROTATED_OVERLAP_HEADING_DEGREES, OVERLAP_TEST_FOOTPRINT_WORLD)
    inner: district.Polygon = district.rectangle((0.0, 0.0), ROTATED_OVERLAP_HEADING_DEGREES, INNER_OVERLAP_FOOTPRINT_WORLD)
    share_ratio: float
    separation_world: float
    share_ratio, separation_world = measure_footprint_overlap(outer, inner)
    assert share_ratio == pytest.approx(1.0)
    expected_separation_world: float = (min(OVERLAP_TEST_FOOTPRINT_WORLD[:2]) + min(INNER_OVERLAP_FOOTPRINT_WORLD[:2])) * district.HALF_RATIO + OVERLAP_CLEARANCE_WORLD
    assert separation_world == pytest.approx(expected_separation_world)
    first: district.Polygon = district.rectangle((0.0, 0.0), 0.0, OVERLAP_TEST_FOOTPRINT_WORLD)
    partial: district.Polygon = district.rectangle((PARTIAL_OVERLAP_OFFSET_WORLD, 0.0), 0.0, OVERLAP_TEST_FOOTPRINT_WORLD)
    expected_share_ratio: float = 1.0 - PARTIAL_OVERLAP_OFFSET_WORLD / OVERLAP_TEST_FOOTPRINT_WORLD[0]
    assert measure_footprint_overlap(first, partial)[0] == pytest.approx(expected_share_ratio)
    separated: district.Polygon = district.rectangle((200.0, 0.0), 0.0, OVERLAP_TEST_FOOTPRINT_WORLD)
    assert measure_footprint_overlap(first, separated) == (0.0, 0.0)


@pytest.mark.parametrize("names, expected_count", (
    (("TEAM_00_BASE SHIELD", "TEAM_00_COMMAND CENTER"), 0),
    (("SKIRMISH_BUILD_PAD", "SECONDARY_MINING_FACILITY"), 0),
    (("TEAM_00_SPAWN_POINT_MARKER", "TEAM_00_BARRACKS"), 0),
    (("PROP_TEMPROCK_CLUSTER_00", "PROP_ENDOR_TREE_00"), 0),
    (("PROP_URBAN_WALL_B", "PROP_URBAN_BUILDFACADE_D"), 0),
    (("PROP_URBAN_WALL_B", "TEAM_00_POWER_GENERATOR"), 0),
    (("PROP_BESPIN_BUILDING_C_LRG", "SECONDARY_ABANDONED_SENSOR"), 0),
    (("PROP_CRATE03", "TEAM_00_BARRACKS"), 0),
    (("PROP_WATERFALL_TOPSPRAY", "PROP_URBAN_CIV_STRUCTURE_A"), 0),
    (("PROP_MASSASSI_TEMPLE", "PROP_MASSASSI_OBSERVATIONTOWER"), 0),
    (("BASE_SHIELD_GENERATOR", "TEAM_00_BARRACKS"), 1),
    (("TEAM_00_BARRACKS", "TEAM_00_COMMAND CENTER"), 1),
    (("PROP_URBAN_CIV_STRUCTURE_A", "PROP_URBAN_CIV_STRUCTURE_D"), 1),
))
def test_stock_overlap_exclusions_keep_physical_buildings(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch, names: tuple[str, str], expected_count: int) -> None:
    document: MapDocument = object_context.document
    document.obstacle_footprint = lambda type_crc: OVERLAP_TEST_FOOTPRINT_WORLD
    ids: list[int] = [placed.objectid for placed in document.objects[:2]]
    document.move_objects({object_id: OVERLAP_TEST_POSITION_WORLD for object_id in ids})
    labels: dict[int, str] = dict(zip(ids, names))
    monkeypatch.setattr(object_context.provider, "type_name", lambda placed: labels.get(placed.objectid, "OTHER_MARKER"))
    count: int
    pairs: list[OverlapPair]
    unreadable: list[str]
    count, pairs, unreadable = find_object_overlaps(object_context, set(ids))
    assert count == len(pairs) == expected_count
    assert unreadable == []


def test_overlap_falls_back_to_visual_model(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    object_context.game = Mock()
    extent: placement_tools.ModelExtent = placement_tools.ModelExtent(100.0, 80.0, 0.0, 0.0, 100.0, 100.0)
    monkeypatch.setattr(placement_tools, "measure_model_extent", lambda game, catalogue, name: extent)
    monkeypatch.setattr(object_context.provider, "type_name", lambda placed: "TEAM_00_BARRACKS")
    result: ToolResult = run_tool(object_context, "place_objects", {"type": "PROP_C", "positions": [list(OVERLAP_TEST_POSITION_WORLD)] * 2})
    assert result.data["overlap_count"] == 1


def test_overlap_unresolved_geometry_reports_incomplete_check(object_context: AgentContext) -> None:
    object_context.document.obstacle_footprint = lambda type_crc: placement_tools.Unresolved("PROP_C", "test geometry unavailable")
    result: ToolResult = run_tool(object_context, "place_objects", {"type": "PROP_C", "positions": [list(OVERLAP_TEST_POSITION_WORLD)]})
    assert result.data["ids"]
    assert result.data["overlap_count"] == 0
    assert "Overlap check incomplete" in result.warning


def test_scatter_respects_min_spacing_and_polygon(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(object_context, "scatter_objects", SCATTER_ARGUMENTS)
    points: np.ndarray = np.array([document.object(oid).position[:2] for oid in result.data["ids"]])
    assert result.data["count"] == SCATTER_COUNT
    assert result.data["target"] == SCATTER_COUNT
    assert scatter.PolygonShape(tuple(map(tuple, POLYGON_WORLD))).contains(points).all()
    distances: np.ndarray = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() >= MIN_SPACING_WORLD
    assert all(document.object(oid).position[2] == 0. for oid in result.data["ids"])
    assert document.history.entries() == (("Agent: Scatter objects",), ())
    assert document.undo()
    assert document.preview_bytes == before
    repeated: ToolResult = run_tool(object_context, "scatter_objects", SCATTER_ARGUMENTS)
    np.testing.assert_array_equal(points, [document.object(oid).position[:2] for oid in repeated.data["ids"]])


def test_scatter_counts_existing_palette_objects(object_context: AgentContext) -> None:
    first: ToolResult = run_tool(object_context, "scatter_objects", SCATTER_ARGUMENTS)
    history: tuple = object_context.document.history.entries()
    second: ToolResult = run_tool(object_context, "scatter_objects", SCATTER_ARGUMENTS)
    assert first.data["count"] == SCATTER_COUNT
    assert second.data["existing"] == SCATTER_COUNT
    assert second.data["count"] == 0
    assert object_context.document.history.entries() == history


def test_scatter_seeded_weights_have_exact_type_counts(object_context: AgentContext) -> None:
    result: ToolResult = run_tool(object_context, "scatter_objects", {
        **SCATTER_ARGUMENTS, "types_with_weights": [{"type": name, "weight": 1} for name in EXPECTED_WEIGHTED_COUNTS]})
    counts: Counter[int] = Counter(object_context.document.object(oid).type_crc for oid in result.data["ids"])
    assert counts == {scatter.name_crc(name): count for name, count in EXPECTED_WEIGHTED_COUNTS.items()}


def test_scatter_height_filter_excludes_flat_ground(object_context: AgentContext) -> None:
    result: ToolResult = run_tool(object_context, "scatter_objects", {**SCATTER_ARGUMENTS, "height_range": [10., 20.]})
    assert result.data["count"] == result.data["target"] == 0
    assert object_context.document.history.entries() == ((), ())


def test_scatter_compute_is_read_only_and_commit_rejects_stale_map(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    preview: ScatterPreview = TOOLS["scatter_objects"].compute(object_context, SCATTER_ARGUMENTS)
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())
    TOOLS["scatter_objects"].commit(object_context, preview)
    assert document.history.entries() == (("Agent: Scatter objects",), ())
    assert len(document.objects) == 6 + SCATTER_COUNT
    with pytest.raises(AgentToolError, match="map changed"):
        TOOLS["scatter_objects"].commit(object_context, preview)


@pytest.mark.parametrize("align,expected_heading", [(True, 270.), (False, 0.)])
def test_spline_exact_spacing_offset_and_heading(object_context: AgentContext, align: bool, expected_heading: float) -> None:
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(object_context, "place_along_spline", {
        "type": "PROP_C", "points": [[200., 200.], [500., 200.]], "spacing": 100., "offset": 10., "align": align})
    assert [document.object(oid).position for oid in result.data["ids"]] == [
        (200., 210., 0.), (300., 210., 0.), (400., 210., 0.), (500., 210., 0.)]
    assert [document.object(oid).rotation[2] for oid in result.data["ids"]] == [expected_heading] * 4
    assert document.history.entries() == (("Agent: Place along spline",), ())
    assert document.undo()
    assert document.preview_bytes == before


def test_spline_drops_off_map_samples(object_context: AgentContext) -> None:
    result: ToolResult = run_tool(object_context, "place_along_spline", {
        "type": "PROP_C", "points": [[-100., 200.], [100., 200.]], "spacing": 100.})
    assert result.data["off_map"] == 1
    assert [object_context.document.object(oid).position for oid in result.data["ids"]] == [(0., 200., 0.), (100., 200., 0.)]


def test_prefab_rotates_layout_and_preserves_relative_height(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    prefab: prefabs.Prefab = prefabs.Prefab("Pair", "land", (
        prefabs.PrefabObject("PROP_C", -20., 0., 5., (0., 0., 0.)),
        prefabs.PrefabObject("PROP_C", 20., 0., 10., (0., 0., 90.))))
    monkeypatch.setattr(prefabs, "load", Mock(return_value=(prefabs.Library((prefab,)), ())))
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(object_context, "place_prefab", {"name": "Pair", "position": [300., 300.], "heading": HEADING_DEGREES})
    assert [document.object(oid).position for oid in result.data["ids"]] == [(300., 280., 5.), (300., 320., 10.)]
    assert [document.object(oid).rotation[2] for oid in result.data["ids"]] == [90., 180.]
    assert document.history.entries() == (("Agent: Place prefab",), ())
    assert document.undo()
    assert document.preview_bytes == before


def test_prefab_unknown_type_has_suggestions_and_changes_nothing(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    prefab: prefabs.Prefab = prefabs.Prefab("Missing type", "land", (
        prefabs.PrefabObject("PROP_CX", 0., 0., 0., (0., 0., 0.)),))
    monkeypatch.setattr(prefabs, "load", Mock(return_value=(prefabs.Library((prefab,)), ())))
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match="Unknown object type 'PROP_CX'.*PROP_C"):
        run_tool(object_context, "place_prefab", {"name": "Missing type", "position": [300., 300.], "heading": 0.})
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())


def test_group_objects_and_layer_assignments_undo(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document
    run_tool(object_context, "group_objects", {"ids": [11, 12], "name": "Rocks"})
    assert document.sidecar.groups == (object_layers.Group("Rocks", (11, 12)),)
    assert document.history.entries() == (("Agent: Group objects",), ())
    run_tool(object_context, "set_object_layer", {"ids": [11, 12], "layer": "Scenery"})
    assert document.sidecar.layers == (object_layers.UserLayer("Scenery", (11, 12)),)
    moved: ToolResult = run_tool(object_context, "set_object_layer", {"ids": [12, 13], "layer": "Details"})
    assert moved.data["ids"] == moved.data["moved_ids"] == [11, 12, 13]
    assert document.sidecar.layers == (object_layers.UserLayer("Scenery"),
                                       object_layers.UserLayer("Details", (11, 12, 13),
                                                               colour=object_layers.user_layer_colour(1)))
    assert document.history.undo_label == "Agent: Set object layer"
    assert document.undo()
    assert document.sidecar.layers == (object_layers.UserLayer("Scenery", (11, 12)),)
    assert document.undo()
    assert document.sidecar.layers == ()
    assert document.undo()
    assert document.sidecar.groups == ()


def test_agent_grouping_reports_ids_moved_by_the_majority(object_context: AgentContext) -> None:
    run_tool(object_context, "set_object_layer", {"ids": [11], "layer": "Walls"})
    grouped: ToolResult = run_tool(object_context, "group_objects", {"ids": [11, 12, 13], "name": "Gate"})
    assert grouped.data["ids"] == [11, 12, 13]
    assert grouped.data["moved_ids"] == [11]
    assert object_context.document.sidecar.layers == (object_layers.UserLayer("Walls"),)


@pytest.mark.parametrize("tool,arguments", [
    ("place_objects", {"type": "PROP_CX", "positions": [[200., 200.]]}),
    ("place_along_spline", {"type": "PROP_CX", "points": [[200., 200.], [300., 200.]], "spacing": 100.}),
    ("scatter_objects", {**SCATTER_ARGUMENTS, "types_with_weights": [{"type": "PROP_CX", "weight": 1}]}),
])
def test_unknown_types_have_catalogue_suggestions(object_context: AgentContext, tool: str, arguments: dict[str, object]) -> None:
    with pytest.raises(AgentToolError, match="Unknown object type 'PROP_CX'.*PROP_C"):
        run_tool(object_context, tool, arguments)
    assert object_context.document.history.entries() == ((), ())


@pytest.mark.parametrize("tool,arguments,refusal", [
    ("place_along_spline", {"type": "PROP_C", "points": [[200., 200.], [200., 200.]], "spacing": 100.}, "distinct points"),
    ("group_objects", {"ids": [11], "name": "Small"}, "at least 2"),
    ("group_objects", {"ids": [11, 11], "name": "Duplicate"}, "listed twice"),
    ("set_object_layer", {"ids": [999], "layer": "Missing"}, "exactly one"),
    ("set_object_layer", {"ids": [11], "layer": " "}, "needs a name"),
    ("scatter_objects", {**SCATTER_ARGUMENTS, "height_range": [20., 10.]}, "minimum"),
    ("scatter_objects", {**SCATTER_ARGUMENTS, "polygon": [[0., 0.], [10., 10.], [20., 20.]]}, "enclose an area"),
])
def test_object_refusals_preserve_map_and_redo(object_context: AgentContext, tool: str, arguments: dict[str, object], refusal: str) -> None:
    document: MapDocument = object_context.document
    run_tool(object_context, "group_objects", {"ids": [11, 12], "name": "Undo me"})
    assert document.undo()
    before: bytes = document.preview_bytes
    history: tuple = document.history.entries()
    with pytest.raises(AgentToolError, match=refusal):
        run_tool(object_context, tool, arguments)
    assert document.preview_bytes == before
    assert document.history.entries() == history
