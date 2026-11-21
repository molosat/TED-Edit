"""rock_outcrop anchors placed by the reference's slope context and count, close_forest_ground's learned
base yard, and check_map's spawn-inside-prop warning; synthetic maps only, never user settings."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tededit import gameplay, placement_tools, shaping
from tededit.agent import TOOLS, AgentContext
from tededit.agent import base_backing, tools_check, tools_forest, tools_objects, tools_review
from tededit.agent.tools_objects import AnchorContext, ScatterPreview, build_anchor_context, compute_scatter
from tededit.document import MapDocument
from test_agent_objects import object_context as object_context, SCATTER_ARGUMENTS
from test_agent_scatter_clusters import mock_preset_reference

# The synthetic object map is 33 vertices square; the slope plane below is steep from this column east.
STEEP_FROM_COLUMN = 16
STEEP_SLOPE_DEGREES = 30.0
REFERENCE_ANCHOR_COUNT = 2
OUTCROP_DENSITY_PER_HECTARE = 40.0
OUTCROP_CLUSTER_COUNT = 6
YARD_MAP_VERTICES = 101
YARD_MARKER_WORLD = (1000.0, 1000.0)
YARD_TREELESS_RADIUS_WORLD = 150.0
YARD_TREE_SPACING_WORLD = 40.0
MARKER_TYPE = "Team_00_Spawn_Point_Marker"
SPAWN_MARKER_ID = 900
PROP_FOOTPRINT_WORLD = (20.0, 20.0, -10.0, -10.0)
PROP_POSITION_WORLD = (40.0, 60.0)
PROP_HALF_SIDE_WORLD = 10.0
PROP_TOP_HEIGHT_WORLD = 20.0
ARCH_UNDERSIDE_HEIGHT_WORLD = 12.0
STRUCTURE_TYPE = "Team_00_Command Center"
CLEAR_POSITION_WORLD = (300.0, 300.0)


def build_steep_east_slopes(heights: np.ndarray) -> np.ndarray:
    slopes_degrees: np.ndarray = np.zeros(heights.shape)
    slopes_degrees[:, STEEP_FROM_COLUMN:] = STEEP_SLOPE_DEGREES
    return slopes_degrees


def measure_map_hectares(document: MapDocument) -> float:
    xmin, xmax, ymin, ymax = document.placement_bounds()
    return (xmax - xmin) * (ymax - ymin) / tools_objects.scatter.AREA_UNIT


def prepare_and_compute_outcrop(context: AgentContext, arguments: dict[str, object]) -> ScatterPreview:
    """scatter_objects' prepare hook then its preview; the mocked preset types have no templates to commit."""
    outcrop_arguments: dict[str, object] = {
        **arguments, "preset": "rock_outcrop", "min_spacing": 0., "density_per_hectare": OUTCROP_DENSITY_PER_HECTARE,
        "cluster_count": OUTCROP_CLUSTER_COUNT}
    TOOLS["scatter_objects"].prepare(context, outcrop_arguments)
    return compute_scatter(context, outcrop_arguments)


def test_large_props_follow_reference_slope_context(object_context: AgentContext,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """92 rock forms on ground of median slope 4 degrees where Tatooine keeps 30 on 17-23 degree ground.
    The reference's anchors all stand on steep ground, so every placed one does, and no more than MAX_ANCHOR_REFERENCE_COUNT_RATIO times its count."""
    mock_preset_reference(object_context, monkeypatch)
    monkeypatch.setattr(tools_objects.slope_rule, "slope_plane", build_steep_east_slopes)
    anchor: AnchorContext = build_anchor_context("ROCK_LARGE", [STEEP_SLOPE_DEGREES] * REFERENCE_ANCHOR_COUNT,
                                                 measure_map_hectares(object_context.document), [])
    monkeypatch.setattr(tools_objects, "learn_prop_contexts", lambda context: {"ROCK_LARGE": anchor})
    arguments: dict[str, object] = {key: value for key, value in SCATTER_ARGUMENTS.items()
                                    if key != "types_with_weights"}
    preview: ScatterPreview = prepare_and_compute_outcrop(object_context, arguments)
    anchors: list[tuple[float, float]] = [position for position, choice in zip(preview.positions, preview.choices)
                                          if choice.name == "ROCK_LARGE"]
    cap_count: int = int(tools_objects.MAX_ANCHOR_REFERENCE_COUNT_RATIO * REFERENCE_ANCHOR_COUNT)
    assert anchors
    assert len(anchors) <= cap_count
    assert all(round(position[0] / shaping.CELL) >= STEEP_FROM_COLUMN for position in anchors)
    (report,) = preview.anchor_reports
    assert report["cap_count"] == cap_count and report["placed_count"] == len(anchors)
    assert report["placed_slope_median_degrees"] == report["reference_slope_median_degrees"] == STEEP_SLOPE_DEGREES


def test_anchor_without_reference_context_places_as_before(object_context: AgentContext,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    mock_preset_reference(object_context, monkeypatch)
    monkeypatch.setattr(tools_objects, "learn_prop_contexts", lambda context: {})
    arguments: dict[str, object] = {key: value for key, value in SCATTER_ARGUMENTS.items()
                                    if key != "types_with_weights"}
    preview: ScatterPreview = prepare_and_compute_outcrop(object_context, arguments)
    assert any(choice.name == "ROCK_LARGE" for choice in preview.choices)
    assert preview.anchor_reports == () and preview.anchor_capped_count == 0


def build_yard_reference(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, SimpleNamespace]:
    """A map with one base marker and trees on a grid everywhere but within YARD_TREELESS_RADIUS_WORLD of it."""
    side_world: float = (YARD_MAP_VERTICES - 1) * shaping.CELL
    coordinates_world: np.ndarray = np.arange(0.0, side_world, YARD_TREE_SPACING_WORLD)
    trees: list[SimpleNamespace] = [
        SimpleNamespace(name="TREE_OAK", position=(x, y, 0.0)) for x in coordinates_world for y in coordinates_world
        if np.hypot(x - YARD_MARKER_WORLD[0], y - YARD_MARKER_WORLD[1]) >= YARD_TREELESS_RADIUS_WORLD]
    document: SimpleNamespace = SimpleNamespace(objects=trees)
    provider: SimpleNamespace = SimpleNamespace(type_name=lambda placed: placed.name)
    monkeypatch.setattr(tools_forest.reference, "build_playable_mask",
                        lambda _document: np.ones((YARD_MAP_VERTICES, YARD_MAP_VERTICES), dtype=bool))
    monkeypatch.setattr(tools_forest.base_backing, "read_team_markers",
                        lambda _document, _provider: (base_backing.TeamMarker(0, YARD_MARKER_WORLD),))
    return document, provider


def test_base_yard_radius_is_learned(monkeypatch: pytest.MonkeyPatch) -> None:
    """The yard ends where the reference's trees begin (shipped Endor about 250), not at relief's fixed 400."""
    document, provider = build_yard_reference(monkeypatch)
    yard_world: float | None = tools_forest.measure_yard_radius_world(document, provider)
    assert yard_world == YARD_TREELESS_RADIUS_WORLD
    document.objects = []
    assert tools_forest.measure_yard_radius_world(document, provider) is None


def place_spawn_marker(monkeypatch: pytest.MonkeyPatch, position_world: tuple[float, float],
                       type_name: str = MARKER_TYPE) -> None:
    row: gameplay.Row = gameplay.Row(SPAWN_MARKER_ID, gameplay.Kind.TEAM, type_name, 0, 0, (*position_world, 0.0))
    monkeypatch.setattr(tools_check.gameplay, "marker_report", lambda _document, _provider: SimpleNamespace(rows=(row,)))


def build_prop_top_triangles(half_side_world: float, height_world: float) -> np.ndarray:
    """Two triangles forming a flat square top centred on the pivot, height_world over the prop's base."""
    low: float = -half_side_world
    high: float = half_side_world
    return np.array([[(low, low, height_world), (high, low, height_world), (high, high, height_world)],
                     [(low, low, height_world), (high, high, height_world), (low, high, height_world)]])


@pytest.mark.parametrize("has_obstacle_footprint", (True, False))
def test_spawn_inside_prop_is_flagged(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
                                      has_obstacle_footprint: bool) -> None:
    """a Team_00 spawn 8 units from a rock form's pivot, inside its model, passed check_map. A prop is
    judged by the cells it occupies (balance's object_cells, from its XML obstacle footprint), else by its drawn model."""
    document: MapDocument = object_context.document
    if has_obstacle_footprint:
        document.occupancy = lambda type_crc: (PROP_FOOTPRINT_WORLD, None)
    else:
        object_context.game = SimpleNamespace(data=None, catalogue=None)
        monkeypatch.setattr(placement_tools, "read_drawn_triangles", lambda game, catalogue, name:
                            build_prop_top_triangles(PROP_HALF_SIDE_WORLD, PROP_TOP_HEIGHT_WORLD))
    place_spawn_marker(monkeypatch, PROP_POSITION_WORLD)
    flagged: list[dict[str, object]] = tools_check.find_markers_inside_props(object_context)
    assert flagged and {row["rule"] for row in flagged} == {tools_check.SPAWN_IN_PROP_RULE}
    # The scorecard gates the rule under the name it spells out to avoid an import cycle.
    assert tools_check.SPAWN_IN_PROP_RULE in tools_review.CHECK_RULE_LAYERS
    assert all(SPAWN_MARKER_ID in row["objectids"] for row in flagged)
    place_spawn_marker(monkeypatch, CLEAR_POSITION_WORLD)
    assert tools_check.find_markers_inside_props(object_context) == []


def test_low_rubble_arches_and_team_structures_are_not_flagged(object_context: AgentContext,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Rubble under MIN_PROP_SURFACE_HEIGHT_WORLD is walked over; a Team structure row is not a spawn marker; a marker
    under an arch (two surfaces above it, as on shipped Utapau) is not inside it."""
    object_context.game = SimpleNamespace(data=None, catalogue=None)
    monkeypatch.setattr(placement_tools, "read_drawn_triangles", lambda game, catalogue, name:
                        build_prop_top_triangles(PROP_HALF_SIDE_WORLD, tools_check.MIN_PROP_SURFACE_HEIGHT_WORLD / 2))
    place_spawn_marker(monkeypatch, PROP_POSITION_WORLD)
    assert tools_check.find_markers_inside_props(object_context) == []
    monkeypatch.setattr(placement_tools, "read_drawn_triangles", lambda game, catalogue, name:
                        build_prop_top_triangles(PROP_HALF_SIDE_WORLD, PROP_TOP_HEIGHT_WORLD))
    place_spawn_marker(monkeypatch, PROP_POSITION_WORLD, STRUCTURE_TYPE)
    assert tools_check.find_markers_inside_props(object_context) == []
    arch: np.ndarray = np.concatenate((build_prop_top_triangles(PROP_HALF_SIDE_WORLD, ARCH_UNDERSIDE_HEIGHT_WORLD),
                                       build_prop_top_triangles(PROP_HALF_SIDE_WORLD, PROP_TOP_HEIGHT_WORLD)))
    monkeypatch.setattr(placement_tools, "read_drawn_triangles", lambda game, catalogue, name: arch)
    place_spawn_marker(monkeypatch, PROP_POSITION_WORLD)
    assert tools_check.find_markers_inside_props(object_context) == []
