"""scatter_objects' reference_dressing preset places the reference's own prop types at their own playable
densities, fixed presets warn on foreign types, and
build_base_site places the reference's team build pads. Dressing tests use synthetic maps and mocked references; the
build pad test reads the stock game (skips without it). Nothing outside temporary maps is written."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from tededit import shaping, slope_rule
from tededit.agent import TOOLS, AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import feature_bound_props, reference, tools_objects, tools_paint, tools_sites
from tededit.agent.base_build_pads import MAX_BUILD_PAD_SLOPE_DEGREES, BuildPadProfile, read_team_pad_positions
from tededit.document import MapDocument
from tededit.agent.tools_objects import AnchorContext, ReferenceDressing, ScatterPreview, compute_scatter
from test_agent_dressing_context import STEEP_FROM_COLUMN, STEEP_SLOPE_DEGREES, build_steep_east_slopes
from test_agent_objects import object_context as object_context, SCATTER_ARGUMENTS
from test_agent_scatter_clusters import POLYGON_WORLD, mock_preset_reference
from test_agent_sites import BASE_0, PAD_SLOT, PLANET, site_context as site_context, stock_game as stock_game

REFERENCE_PLAYABLE_HECTARES = 100.0
FLAT_SLOPE_DEGREES = 0.0
# Reference objects inside its playable bounds, by type: (provider category, count).
REFERENCE_OBJECTS: dict[str, tuple[str, int]] = {
    "GRASS": ("Prop_Forest", 160),
    "BUSH": ("Props_Desert", 80),
    "TREE_LARGE": ("Prop_Forest", 120),                       # a tree: forest_stand's, never this preset's
    "ROCK_SMALL": ("Props_Desert", tools_objects.MIN_REFERENCE_PROP_COUNT - 1),   # a one-off
    "WOMPRAT": ("Indigenous_Unit", 8),
    "EWOK_SPAWN_HOUSE": ("GroundStructure", 4),
}
PLACED_TYPES = ("GRASS", "BUSH")
COUNT_TOLERANCE_RATIO = 0.1
COUNT_SEEDS = range(16)
PAD_COUNT_TOLERANCE = 2
REBUILD_SEED = 4
# Reference bushes stand in a row this far apart, so their median nearest-neighbour distance is this.
REFERENCE_BUSH_SPACING_WORLD = 100.0
# Feature-bound dressing: a waterfall runs north-south through this x (on a grid column) inside
# POLYGON_WORLD, and the bound bushes stand within this reach of it.
WATERFALL_X_WORLD = 360.0
BOUND_REACH_WORLD = 60.0
BOUND_DISTANCE_RATIO = 0.01
# The reference bushes' distances from their waterfall: most at the fall, as Dantooine's spray (median 20, p90 188).
# Their p90 is BOUND_REACH_WORLD; spread evenly over the reach instead, placed bushes would lie a median 40 away.
REFERENCE_BUSH_DISTANCES_WORLD = (0.0,) * 7 + (20.0, 60.0, 60.0)
MAX_PLACED_BUSH_MEDIAN_DISTANCE_WORLD = 20.0
# The learning test's reference: a square grid this many cells a side, and a type whose objects stand these offsets
# from the waterfall.
REFERENCE_GRID_CELLS = 100
NEAR_OFFSETS_WORLD = (0.0, 0.0, 20.0, 20.0, 40.0, 60.0, 100.0)
# A recorded base plate over the west half of POLYGON_WORLD.
PLATE_POLYGON_WORLD: tuple[tuple[float, float], ...] = ((100.0, 100.0), (350.0, 100.0), (350.0, 600.0), (100.0, 600.0))


def build_reference_dressing(slope_degrees: float = FLAT_SLOPE_DEGREES) -> ReferenceDressing:
    playable: reference.PlayableObjects = reference.PlayableObjects(REFERENCE_PLAYABLE_HECTARES, tuple(
        reference.PlayableObjectType(name, category, (slope_degrees,) * count)
        for name, (category, count) in REFERENCE_OBJECTS.items()))
    return tools_objects.measure_reference_dressing("TEST_REFERENCE.TED", playable)


def prepare_and_compute(context: AgentContext, arguments: dict[str, object]) -> ScatterPreview:
    """scatter_objects' prepare hook then its preview; the mocked types have no templates to commit."""
    TOOLS["scatter_objects"].prepare(context, arguments)
    return compute_scatter(context, arguments)


def build_dressing_arguments() -> dict[str, object]:
    arguments: dict[str, object] = {key: value for key, value in SCATTER_ARGUMENTS.items()
                                    if key not in ("types_with_weights", "cluster_count", "density_per_hectare")}
    return {**arguments, "preset": tools_objects.REFERENCE_DRESSING_PRESET, "polygon": POLYGON_WORLD,
            "min_spacing": 0.}


@pytest.mark.parametrize("reference_slope_degrees", (FLAT_SLOPE_DEGREES, STEEP_SLOPE_DEGREES))
def test_reference_dressing_matches_per_type_counts(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
                                                    reference_slope_degrees: float) -> None:
    """dressing set by hand from category totals gave 129 ground cover where Endor holds 713. Each type
    lands at the reference's count per playable hectare over the whole polygon, even when its slope bins keep it to
    the steep half (it stands there, denser); wildlife and spawn houses are reported. The count is the mean over
    COUNT_SEEDS: the clustered sampler sets its budget from a random probe, so one steep-case draw strays 10-15%."""
    mock_preset_reference(object_context, monkeypatch)
    monkeypatch.setattr(tools_objects.slope_rule, "slope_plane", build_steep_east_slopes)
    monkeypatch.setattr(tools_objects, "learn_reference_dressing",
                        lambda context: build_reference_dressing(reference_slope_degrees))
    placed: Counter[str] = Counter()
    for seed in COUNT_SEEDS:
        preview: ScatterPreview = prepare_and_compute(object_context, {**build_dressing_arguments(), "seed": seed})
        placed.update(choice.name for choice in preview.choices)
        # nothing stands steeper than the reference's steepest, so flat-ground types keep off the slope.
        is_steep_column: list[bool] = [round(position[0] / shaping.CELL) >= STEEP_FROM_COLUMN
                                       for position in preview.positions]
        assert all(is_steep_column) if reference_slope_degrees == STEEP_SLOPE_DEGREES else not any(is_steep_column)
    for name in PLACED_TYPES:
        expected_count: float = REFERENCE_OBJECTS[name][1] / REFERENCE_PLAYABLE_HECTARES * preview.area_hectares
        assert placed[name] / len(COUNT_SEEDS) == pytest.approx(expected_count, rel=COUNT_TOLERANCE_RATIO)
    assert preview.reference_dressing == {"source": "TEST_REFERENCE.TED",
                                          "gameplay_objects_not_placed": {name: REFERENCE_OBJECTS[name][1]
                                                                          for name in ("WOMPRAT", "EWOK_SPAWN_HOUSE")}}
    with pytest.raises(AgentToolError, match="omit density_per_hectare"):
        prepare_and_compute(object_context, {**build_dressing_arguments(), "density_per_hectare": 1.0})
    with pytest.raises(AgentToolError, match="density_per_hectare is required"):
        compute_scatter(object_context, {key: value for key, value in SCATTER_ARGUMENTS.items()
                                         if key != "density_per_hectare"})


def test_reference_dressing_places_no_foreign_type(object_context: AgentContext,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Trees, one-offs and types the reference lacks are never placed; a fixed preset whose types the reference
    mostly lacks warns."""
    mock_preset_reference(object_context, monkeypatch)
    monkeypatch.setattr(tools_objects, "learn_reference_dressing", lambda context: build_reference_dressing())
    preview: ScatterPreview = prepare_and_compute(object_context, build_dressing_arguments())
    assert {choice.name for choice in preview.choices} == set(PLACED_TYPES)
    grass: AnchorContext = tools_objects.build_anchor_context("GRASS", [FLAT_SLOPE_DEGREES], REFERENCE_PLAYABLE_HECTARES,
                                                              [])
    outcrop_arguments: dict[str, object] = {**build_dressing_arguments(), "preset": "rock_outcrop",
                                            "density_per_hectare": 1.0, "cluster_count": 2}
    monkeypatch.setattr(tools_objects, "learn_prop_contexts", lambda context: {"GRASS": grass})
    assert "absent from the planet's skirmish map" in prepare_and_compute(object_context, outcrop_arguments).foreign_type_warning
    rocks: dict[str, AnchorContext] = {name: replace(grass, type_name=name) for name in ("ROCK_SMALL", "ROCK_LARGE")}
    monkeypatch.setattr(tools_objects, "learn_prop_contexts", lambda context: rocks)
    assert prepare_and_compute(object_context, outcrop_arguments).foreign_type_warning is None


def test_nearest_neighbour_median() -> None:
    assert tools_objects.measure_nearest_neighbour_median_world([(0.0, 0.0), (10.0, 0.0), (100.0, 0.0)]) == 10.0
    assert tools_objects.measure_nearest_neighbour_median_world([(0.0, 0.0)]) == 0.0


def test_reference_dressing_keeps_each_type_its_reference_spacing(object_context: AgentContext,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """every type shared min_spacing 25 and rock forms piled at nearest-neighbour 32 where Tatooine's
    stand 162 apart; a learned type's own objects keep the reference's median nearest-neighbour distance apart."""
    mock_preset_reference(object_context, monkeypatch)
    bush_count: int = REFERENCE_OBJECTS["BUSH"][1]
    bush_positions: tuple[tuple[float, float], ...] = tuple((index * REFERENCE_BUSH_SPACING_WORLD, 0.0)
                                                            for index in range(bush_count))
    playable: reference.PlayableObjects = reference.PlayableObjects(REFERENCE_PLAYABLE_HECTARES, (
        reference.PlayableObjectType("BUSH", "Props_Desert", (FLAT_SLOPE_DEGREES,) * bush_count, bush_positions),))
    monkeypatch.setattr(tools_objects, "learn_reference_dressing",
                        lambda context: tools_objects.measure_reference_dressing("TEST_REFERENCE.TED", playable))
    preview: ScatterPreview = prepare_and_compute(object_context, build_dressing_arguments())
    bushes: np.ndarray = np.asarray([position for position, choice in zip(preview.positions, preview.choices)
                                     if choice.name == "BUSH"])
    assert len(bushes) > 1
    distances_world: np.ndarray = np.hypot(*(bushes[:, None, :] - bushes[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(distances_world, np.inf)
    assert distances_world.min() >= REFERENCE_BUSH_SPACING_WORLD


def build_waterfall_distances_world(heights: np.ndarray) -> dict[str, np.ndarray]:
    """A waterfall feature running north-south through WATERFALL_X_WORLD: each vertex's distance is its x offset."""
    columns: np.ndarray = np.indices(heights.shape)[1]
    return {feature_bound_props.FEATURE_WATERFALL: np.abs(columns * shaping.CELL - WATERFALL_X_WORLD)}


def build_bound_bush_dressing() -> ReferenceDressing:
    """The test dressing with BUSH bound to a waterfall at REFERENCE_BUSH_DISTANCES_WORLD, as Dantooine's spray is."""
    dressing: ReferenceDressing = build_reference_dressing()
    binding: feature_bound_props.FeatureBinding = feature_bound_props.build_feature_binding(
        feature_bound_props.FEATURE_WATERFALL, BOUND_DISTANCE_RATIO, np.asarray(REFERENCE_BUSH_DISTANCES_WORLD))
    return replace(dressing, types=tuple(replace(dressing_type, binding=binding) if dressing_type.type_name == "BUSH"
                                         else dressing_type for dressing_type in dressing.types))


def test_feature_binding_learns_near_types_only() -> None:
    """Dantooine's spray stands a median 20 from its waterfall where a random playable point lies 2,125
    away; a type that near its feature is bound, with its p90 distance as its reach, and a type standing anywhere is not."""
    playable: np.ndarray = np.ones((REFERENCE_GRID_CELLS, REFERENCE_GRID_CELLS), dtype=bool)
    distances_world: dict[str, np.ndarray] = build_waterfall_distances_world(playable)
    near_positions_world: list[tuple[float, float]] = [(WATERFALL_X_WORLD + offset_world, 0.0)
                                                       for offset_world in NEAR_OFFSETS_WORLD]
    binding: feature_bound_props.FeatureBinding | None = feature_bound_props.learn_feature_binding(
        near_positions_world, distances_world, playable)
    assert binding is not None and binding.feature == feature_bound_props.FEATURE_WATERFALL
    assert binding.reach_world == pytest.approx(np.percentile(NEAR_OFFSETS_WORLD, feature_bound_props.BOUND_REACH_PERCENT))
    spread_positions_world: list[tuple[float, float]] = [(column * shaping.CELL, 0.0)
                                                         for column in range(REFERENCE_GRID_CELLS)]
    assert feature_bound_props.learn_feature_binding(spread_positions_world, distances_world, playable) is None


def test_bound_type_stands_at_its_reference_distances(object_context: AgentContext,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """slope alone stood 13 waterfall sprays on any 17-degree ground, one in Team 0's yard, and reach
    alone a median 135 from the fall against the reference's 20. A bound type stands only within its reach of the
    feature, mostly as near as the reference's, still at the reference's count; unbound types are untouched."""
    mock_preset_reference(object_context, monkeypatch)
    monkeypatch.setattr(tools_objects, "learn_reference_dressing", lambda context: build_bound_bush_dressing())
    monkeypatch.setattr(tools_objects.feature_bound_props, "measure_feature_distances_world",
                        lambda document: build_waterfall_distances_world(document.heights))
    placed: Counter[str] = Counter()
    bush_distances_world: list[float] = []
    for seed in COUNT_SEEDS:
        preview: ScatterPreview = prepare_and_compute(object_context, {**build_dressing_arguments(), "seed": seed})
        placed.update(choice.name for choice in preview.choices)
        bush_distances_world.extend(abs(round(position[0] / shaping.CELL) * shaping.CELL - WATERFALL_X_WORLD)
                                    for position, choice in zip(preview.positions, preview.choices)
                                    if choice.name == "BUSH")
    assert max(bush_distances_world) <= BOUND_REACH_WORLD
    assert np.median(bush_distances_world) <= MAX_PLACED_BUSH_MEDIAN_DISTANCE_WORLD
    expected_count: float = REFERENCE_OBJECTS["BUSH"][1] / REFERENCE_PLAYABLE_HECTARES * preview.area_hectares
    assert placed["BUSH"] / len(COUNT_SEEDS) == pytest.approx(expected_count, rel=COUNT_TOLERANCE_RATIO)
    assert preview.reference_dressing is not None
    assert preview.reference_dressing["bound_types"] == {
        "BUSH": {"feature": feature_bound_props.FEATURE_WATERFALL, "reach_world": BOUND_REACH_WORLD}}


def test_bound_type_is_not_placed_without_its_feature(object_context: AgentContext,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """With no waterfall on the map, the spray bound to one is left out and the result names what it needs."""
    mock_preset_reference(object_context, monkeypatch)
    monkeypatch.setattr(tools_objects, "learn_reference_dressing", lambda context: build_bound_bush_dressing())
    monkeypatch.setattr(tools_objects.feature_bound_props, "measure_feature_distances_world", lambda document: {})
    preview: ScatterPreview = prepare_and_compute(object_context, build_dressing_arguments())
    assert {choice.name for choice in preview.choices} == {"GRASS"}
    assert preview.reference_dressing is not None
    assert preview.reference_dressing["not_placed_needs_feature"] == {"BUSH": feature_bound_props.FEATURE_WATERFALL}


def test_reference_dressing_keeps_off_recorded_base_plates(object_context: AgentContext,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """the scatter stood waterfall spray in Team 0's yard. No reference_dressing type stands on a
    recorded base plate."""
    mock_preset_reference(object_context, monkeypatch)
    monkeypatch.setattr(tools_objects, "learn_reference_dressing", lambda context: build_reference_dressing())
    tools_paint.record_base_plate_area(object_context.document, PLATE_POLYGON_WORLD)
    plates: np.ndarray = reference.protected_plate_mask(object_context.document)
    preview: ScatterPreview = prepare_and_compute(object_context, build_dressing_arguments())
    assert preview.positions
    assert not feature_bound_props.sample_plane_at_points(plates, np.asarray(preview.positions)).any()


def test_base_build_pads_follow_reference(site_context: AgentContext) -> None:
    """both maps had no team build pads where Tatooine holds 13 a team. build_base_site places the reference's
    count at its distances, on Clear ground nearer its own marker, and a rebuild replaces rather than adds them."""
    document: MapDocument = site_context.document
    profile: BuildPadProfile | None = tools_sites.read_reference_build_pads(site_context, PLANET)
    assert profile is not None
    arguments: dict[str, object] = {"team": 0, "pad_slot": PAD_SLOT, "planet": PLANET, "seed": 3}
    result: ToolResult = run_tool(site_context, "build_base_site", arguments)
    pads: list[tuple[float, float]] = read_team_pad_positions(document, site_context.provider, 0)
    assert abs(len(pads) - len(profile.distances_world)) <= PAD_COUNT_TOLERANCE
    assert result.data["build_pads"]["team_count"] == len(pads)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    for pad in pads:
        row: int = round(pad[1] / shaping.CELL)
        column: int = round(pad[0] / shaping.CELL)
        assert int(np.asarray(document.passability)[row, column]) == slope_rule.CLEAR
        assert slopes_degrees[row, column] <= MAX_BUILD_PAD_SLOPE_DEGREES
        assert min(abs(math.dist(pad, BASE_0) - distance) for distance in profile.distances_world) < shaping.CELL
    # Another seed, so the rebuild changes the map (an identical rebuild adds no undo entry and is refused).
    rebuilt: ToolResult = run_tool(site_context, "build_base_site", {**arguments, "seed": REBUILD_SEED})
    rebuilt_pads: list[tuple[float, float]] = read_team_pad_positions(document, site_context.provider, 0)
    assert len(rebuilt_pads) == rebuilt.data["build_pads"]["team_count"] <= len(profile.distances_world)
