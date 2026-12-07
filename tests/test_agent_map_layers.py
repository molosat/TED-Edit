"""Exercise the GC layer builders and their scorecards without building a full map."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
import json
from math import atan, degrees
from pathlib import PureWindowsPath
from typing import Any, cast

import numpy as np
import pytest

from tededit import balance, gameplay, headless, kernel, lint, paths, scatter, shaping, slope_rule
from tededit.agent.authoring import canyon_generator, relief_raster
from tededit.agent import (AgentContext, ToolResult, census, layer_profiles, reference, registry, regularity, tools_objects,
                           tools_reference, tools_water)
from tededit.agent import bridge_decks, draped_streams, map_brief, map_layers, tools_canyon, tools_relief, tools_terrain
from tededit.agent.gc_skeleton import GcSkeleton, place_skeleton_markers, plan_brief_skeleton
from tededit.agent.map_brief import LAYER_NAMES, Feature, ResolvedBrief, derive_seed, parse_brief, resolve_brief
from tededit.agent.tools_relief import MAX_RELIEF_RERUNS
from tededit.document import MapDocument
from tededit.agent.authoring.forest_ground import ForestProfile, NO_FOREST_PROFILE
from tededit.model import ObjectInfo
from tededit.agent.authoring.water_profile import DRY_WATER_PROFILE, WaterProfile
from editing_helpers import retype_provider
from gameplay_helpers import gameplay_map, record
from test_agent_map_builder import DESERT_BRIEF
from test_agent_terrain_w7 import configured_game_root

SIDE_PATCHES = 8
SEED = 7
NEARBY_ANCHORS_WORLD = 10.0
CENSUS_GATE_LIMIT = 10.0
TOOL_GATE_LIMIT = 1.0
STYLE_STRAIGHT_EDGE_RATIO = 0.125
POOL_STRAIGHT_EDGE_RATIOS: tuple[float, ...] = (0.0, STYLE_STRAIGHT_EDGE_RATIO, 0.25)
STRAIGHT_EDGE_LIMIT_RATIO = 0.25  # style plus the pool's interquartile range
EXCESS_STRAIGHT_EDGE_RATIO = 0.375
STYLE_MAP = "DATA/ART/MAPS/_LAND_PLANET_TATOOINE_02.TED"
TIER_MAP = "DATA/ART/MAPS/_LAND_PLANET_DANTOOINE_02.TED"
TREELESS_MAP = "DATA/ART/MAPS/_LAND_PLANET_GEONOSIS_02.TED"
FROZEN_MAP = "DATA/ART/MAPS/_LAND_PLANET_HOTH_01.TED"
CAMPAIGN_POND_MAP = "DATA/ART/MAPS/_LAND_PLANET_ENDOR_01.TED"
PLACEHOLDER_TABLE_WORLD = 20.0
CAMPAIGN_POND_DENSITY_PER_KM2 = 1.0
CAMPAIGN_POND_AREA_HECTARES = (4.0, 9.0)
CAMPAIGN_POND_DEPTH_WORLD = 12.0
CAMPAIGN_POND_SHORE_DEGREES = 10.0
SKELETON = GcSkeleton(base_site=(3200.0, 3200.0), base_radius_world=100.0, entry=(1000.0, 1000.0),
                      reinforcement_anchors=())
GC_TEST_GROVE: ForestProfile = replace(NO_FOREST_PROFILE, forest_share=0.2, patch_area_p50_hectares=4.0,
                                      trees_per_forest_hectare=0.5)
GC_TEST_TREE_TYPE = "PROP_C"
GC_DRESSING_GRID_CELLS = 249
GC_DRESSING_BOUNDS_WORLD = ((640.0, 640.0), (4340.0, 4340.0))
GC_TEST_ROCK_TYPE = "Test_Rock_Shelf_Foot"
MARKER_ROCK_OFFSET_WORLD = 20.0
REPLAY_BUILDERS = ("build_frame_canvas", "build_relief", "build_rim", "build_water", "build_paint",
                   "build_dressing", "build_look")
RIVER_FIXTURE_PATCHES = "2x2"
RIVER_ENTRY_WORLD = (200.0, 640.0)
RIVER_BASE_WORLD = (1060.0, 640.0)
RIVER_BED_CENTRES_WORLD = (460.0, 800.0)
RIVER_HALF_WIDTH_WORLD = 40.0
RIVER_TURN_ROW_WORLD = 260.0
RIVER_BANK_WORLD = 36.0
RIVER_TABLE_WORLD = 30.0
RIVER_LOW_TIER_WORLD = 40.0
RIVER_HIGH_TIER_WORLD = 120.0
RIVER_LOW_TIER_CENTRE_X_WORLD = 620.0
RIVER_LOW_TIER_HALF_WIDTH_WORLD = 70.0
FLAT_RIVER_COURSE_WORLD = [[630.0, 0.0], [481.20000000000005, 315.0], [630.0, 630.0],
                           [778.8, 935.0], [630.0, 1240.0]]
FLAT_RIVER_TABLE_WORLD = -3.0
CANYON_FIXTURE_PATCHES = "6x6"
CANYON_CENTRE_X_WORLD = 2300.0
CANYON_HALF_WIDTH_WORLD = 60.0
CANYON_BANK_WORLD = 120.0
CANYON_NARROWS_WORLD = (840.0, 2460.0)
CANYON_STEEP_BAND_UPPER_DEGREES = 45.0
CANYON_SHALLOW_BAND_UPPER_DEGREES = 35.0
CANYON_SKELETON = GcSkeleton(
    base_site=(1071.0, 930.0), base_radius_world=100.0, entry=(1574.0, 2792.0),
    reinforcement_anchors=((2990.0, 2224.0), (2201.0, 865.0), (2569.0, 760.0)),
)


def _set_barrier_ground(document: MapDocument, bed: np.ndarray, bank_world: float, *, wet: bool) -> None:
    heights: np.ndarray = np.where(bed, 0, round(bank_world / document.height_scale)).astype(document.heights.dtype)
    clear: np.ndarray = np.full(heights.shape, slope_rule.CLEAR, dtype=document.passability.dtype)
    passability: np.ndarray = slope_rule.reset_slope_codes(clear, heights)
    if wet:
        document.set_field("terrain.water_render_mode", None, tools_water.WATER_RENDER_MODE)
        document.set_field("terrain.water_table_height", None, RIVER_TABLE_WORLD)
        passability[bed] = paths.WATER
    document._apply_plane("heights", slice(None), slice(None), heights, label="Test barrier heights")
    document._apply_plane("passability", slice(None), slice(None), passability, label="Test barrier passability")


def _river_crossing_fixture(*, bends_back: bool) -> tuple[MapDocument, GcSkeleton]:
    document: MapDocument = MapDocument.new("land", patches=RIVER_FIXTURE_PATCHES)
    rows, columns = np.indices(document.heights.shape) * shaping.CELL
    first_world, second_world = RIVER_BED_CENTRES_WORLD
    bed: np.ndarray = abs(columns - first_world) <= RIVER_HALF_WIDTH_WORLD
    if bends_back:
        second_leg: np.ndarray = abs(columns - second_world) <= RIVER_HALF_WIDTH_WORLD
        turn: np.ndarray = (first_world <= columns) & (columns <= second_world)
        bed = ((bed | second_leg) & (rows >= RIVER_TURN_ROW_WORLD)) | (
            turn & (abs(rows - RIVER_TURN_ROW_WORLD) <= RIVER_HALF_WIDTH_WORLD)
        )
    _set_barrier_ground(document, bed, RIVER_BANK_WORLD, wet=True)
    return document, replace(SKELETON, entry=RIVER_ENTRY_WORLD, base_site=RIVER_BASE_WORLD)


def _sites_reached(document: MapDocument, skeleton: GcSkeleton) -> list[bool]:
    walkable: np.ndarray = balance.crossable(document.passability, balance.DEFAULT_CLASS)
    table_world: float | None = reference.read_water_level_world(document)
    if table_world is not None:
        walkable &= document.heights * document.height_scale >= table_world
    labels, _ = relief_raster.label_components(walkable)
    entry: tuple[int, int] | None = balance.attach(walkable, *skeleton.entry)
    assert entry is not None
    component: int = int(labels[entry[1], entry[0]])
    sites = (skeleton.base_site, *skeleton.reinforcement_anchors)
    attached = [balance.attach(walkable, *site) for site in sites]
    return [point is not None and labels[point[1], point[0]] == component for point in attached]


def test_river_across_trunk_gets_ford() -> None:
    document, skeleton = _river_crossing_fixture(bends_back=False)
    crc = kernel.import_kernel_module("crc").eaw_crc32
    document.objects = (
        ObjectInfo(0, crc(gameplay.ENTRY_NAME), (*skeleton.entry, 0.0), (0.0, 0.0, 0.0), False),
        ObjectInfo(1, crc(gameplay.GC_MARKER_TYPES["defender_position"]), (*skeleton.base_site, 0.0),
                   (0.0, 0.0, 0.0), False),
    )
    assert not all(_sites_reached(document, skeleton))
    assert lint.check_map(document, headless.provider_for(document, None), rules=("C14",))

    crossings = map_layers.connect_skeleton_sites(document, skeleton)

    assert len(crossings) == 1
    assert [record.kind for record in bridge_decks.find_recorded_crossings(document)] == [bridge_decks.FORD_CROSSING]
    assert all(_sites_reached(document, skeleton))
    assert not lint.check_map(document, headless.provider_for(document, None), rules=("C14",))


def test_trunk_crossing_river_twice_gets_two_fords() -> None:
    document, skeleton = _river_crossing_fixture(bends_back=True)

    crossings = map_layers.connect_skeleton_sites(document, skeleton)

    assert len(crossings) == len(RIVER_BED_CENTRES_WORLD)
    assert all(record.kind == bridge_decks.FORD_CROSSING for record in bridge_decks.find_recorded_crossings(document))
    for crossing, centre_world in zip(crossings, RIVER_BED_CENTRES_WORLD, strict=True):
        left_world, right_world = sorted((crossing.start[0], crossing.end[0]))
        assert left_world < centre_world < right_world
    assert all(_sites_reached(document, skeleton))


def test_canyon_between_entry_and_anchors_gets_ramp() -> None:
    document: MapDocument = MapDocument.new("land", patches=CANYON_FIXTURE_PATCHES)
    columns: np.ndarray = np.indices(document.heights.shape)[1] * shaping.CELL
    bed: np.ndarray = abs(columns - CANYON_CENTRE_X_WORLD) <= CANYON_HALF_WIDTH_WORLD
    _set_barrier_ground(document, bed, CANYON_BANK_WORLD, wet=False)
    _, _, _, top_world = document.placement_bounds()
    recipe: paths.Recipe = replace(paths.PRESETS["River"], carve=CANYON_BANK_WORLD, track="None")
    course: tuple[tuple[float, float], ...] = tuple(
        (CANYON_CENTRE_X_WORLD, float(along_world))
        for along_world in np.arange(0.0, top_world + shaping.CELL, shaping.CELL)
    )
    channel = paths.StoredPath("Canyon", course, recipe)
    record: tools_canyon.CanyonRecord = {
        "landform_class": "broad_desert_valley", "tributaries": [], "narrows_along_world": list(CANYON_NARROWS_WORLD),
    }
    extra = ((tools_canyon.CANYON_RECORDS_KEY, json.dumps({channel.name: record})),)
    document.set_sidecar(replace(document.sidecar, paths=(channel,), extra=extra), label="Test canyon record")
    assert not all(_sites_reached(document, CANYON_SKELETON))

    crossings = map_layers.connect_skeleton_sites(document, CANYON_SKELETON)

    assert sorted(crossing.start[1] for crossing in crossings) == pytest.approx(CANYON_NARROWS_WORLD)
    assert all(_sites_reached(document, CANYON_SKELETON))
    assert tools_canyon.read_canyon_records(document) == {channel.name: record}
    assert document.heights[0, round(CANYON_CENTRE_X_WORLD / shaping.CELL)] == 0


def test_canyon_refused_on_held_ground_tries_next_course(
    context: AgentContext, resolved: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    request: ResolvedBrief = replace(resolved, brief=replace(resolved.brief, features=(Feature("canyon", "east"),)))
    courses: list[list[list[float]]] = []

    def generate(_context: AgentContext, name: str, arguments: dict[str, Any]) -> ToolResult:
        assert name == "generate_canyon"
        courses.append(arguments["points"])
        if len(courses) == 1:
            raise registry.AgentToolError("The main channel meets held ground near [2800, 1000]: attacker entry")
        return ToolResult("", {})

    monkeypatch.setattr(map_layers, "read_style_row", lambda _context, _resolved: pool[0])
    monkeypatch.setattr(registry, "run_tool", generate)

    outcome: map_layers.LayerAttempt = map_layers.build_relief(context, request, SKELETON, SEED)

    first, second = courses
    assert first != second
    assert not outcome.gates


@pytest.mark.parametrize(("relief_class", "steep_band_upper_degrees"), (
    (layer_profiles.RELIEF_CLASS_HEAP, CANYON_STEEP_BAND_UPPER_DEGREES),
    (layer_profiles.RELIEF_CLASS_HEAP, CANYON_SHALLOW_BAND_UPPER_DEGREES),
    (layer_profiles.RELIEF_CLASS_TIER, CANYON_STEEP_BAND_UPPER_DEGREES),
))
def test_canyon_class_matches_reference_wall_slope(
    context: AgentContext, resolved: ResolvedBrief, monkeypatch: pytest.MonkeyPatch, relief_class: str,
    steep_band_upper_degrees: float,
) -> None:
    request: ResolvedBrief = replace(resolved, brief=replace(resolved.brief, features=(Feature("canyon", "east"),)))
    steep_band: reference.Band = reference.Band(
        "steep", reference.STEEP_SLOPE_MIN_DEGREES, steep_band_upper_degrees, 1.0)
    row: Mapping[str, Any] = {"map": STYLE_MAP, "planet": "Tatooine", "layers": {"relief_class": relief_class},
                              "terrain": {"slope_bands": [asdict(steep_band)]}}
    chosen_classes: list[str] = []

    def record_class(_context: AgentContext, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name == "generate_canyon":
            chosen_classes.append(arguments["landform_class"])
        return ToolResult("", {})

    monkeypatch.setattr(map_layers, "read_style_row", lambda _context, _resolved: row)
    monkeypatch.setattr(registry, "run_tool", record_class)
    outcome: map_layers.LayerAttempt = map_layers.build_relief(context, request, SKELETON, SEED)

    assert not outcome.gates
    if relief_class == layer_profiles.RELIEF_CLASS_TIER:
        assert chosen_classes == ["stepped_canyon"]
        return
    wall_distances: dict[str, float] = {
        name: abs(degrees(atan(1 / settings.soft_run_per_rise_ratio)) - steep_band_upper_degrees)
        for name, settings in canyon_generator.CLASS_DEFAULTS.items() if name != "stepped_canyon"
    }
    assert chosen_classes == [min(wall_distances, key=wall_distances.__getitem__)]


def test_gc_relief_skips_shelves_without_learned_shelves(
    context: AgentContext, resolved: ResolvedBrief, monkeypatch: pytest.MonkeyPatch,
) -> None:
    row: Mapping[str, Any] = {"map": STYLE_MAP, "layers": {"relief_class": layer_profiles.RELIEF_CLASS_HEAP}}
    calls: list[str] = []

    def record_relief(_context: AgentContext, name: str, _arguments: dict[str, Any]) -> ToolResult:
        calls.append(name)
        return ToolResult("", {"shelf_room": {"reference_shelf_steep_share": 0.0}})

    monkeypatch.setattr(map_layers, "read_style_row", lambda _context, _resolved: row)
    monkeypatch.setattr(registry, "run_tool", record_relief)
    outcome: map_layers.LayerAttempt = map_layers.build_relief(context, resolved, SKELETON, SEED)

    assert calls == ["shape_reference_relief"]
    assert not outcome.gates


def test_replay_uses_the_product_builders() -> None:
    import test_agent_layer_replay as replay

    for name in REPLAY_BUILDERS:
        assert getattr(replay, name) is getattr(map_layers, name)
    assert tuple(map_layers.LAYER_BUILDERS) == LAYER_NAMES


@pytest.fixture
def context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=f"{SIDE_PATCHES}x{SIDE_PATCHES}")
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.fixture
def resolved() -> ResolvedBrief:
    return ResolvedBrief(parse_brief({"map_type": "gc_land", "planet": "Tatooine"}), "Tatooine campaign",
                         (STYLE_MAP,), STYLE_MAP, "arid", "Tatooine", SIDE_PATCHES, "Tatooine test",
                         dict.fromkeys(LAYER_NAMES, SEED), {}, ())


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = [{"map": STYLE_MAP, "layers": {"relief_class": layer_profiles.RELIEF_CLASS_NONE}}]
    monkeypatch.setattr(tools_reference, "compare_to_census",
                        lambda _context, _arguments, *, pool: ToolResult("", {"far_outside_iqr": [], "metrics": {}}))
    return rows


@pytest.mark.parametrize(("relief_class", "tool"), (
    (layer_profiles.RELIEF_CLASS_HEAP, "shape_reference_relief"),
    (layer_profiles.RELIEF_CLASS_TIER, "shape_reference_tiers"),
))
def test_gc_relief_gates_straight_edge_ratio(
    context: AgentContext, resolved: ResolvedBrief, monkeypatch: pytest.MonkeyPatch, relief_class: str, tool: str,
) -> None:
    maps: tuple[str, ...] = ("lower.ted", STYLE_MAP, "upper.ted")
    rows: list[Mapping[str, Any]] = [
        {"map": path, "straight_edge_ratio": ratio, "layers": {"relief_class": relief_class}}
        for path, ratio in zip(maps, POOL_STRAIGHT_EDGE_RATIOS, strict=True)
    ]
    calls: list[str] = []

    def generate(_context: AgentContext, name: str, _arguments: dict[str, object]) -> ToolResult:
        calls.append(name)
        return ToolResult("", {})

    def measure(document: MapDocument, _check_cancelled: Callable[[], None] | None = None,
                ) -> regularity.RegularityResult:
        assert document is context.document
        assert calls == [tool]
        return {"findings": [], "symmetry": None, "metrics": {"straight_edge_ratio": EXCESS_STRAIGHT_EDGE_RATIO,
                "regular_arc_ratio": 0.0, "object_row_count": 0, "straight_band_slope_count": 0}}

    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: rows)
    monkeypatch.setattr(registry, "run_tool", generate)
    monkeypatch.setattr(regularity, "find_regular_shapes", measure)

    outcome: map_layers.LayerAttempt = map_layers.build_relief(context, replace(resolved, pool_maps=maps), SKELETON, SEED)

    assert outcome.gates == (map_layers.FailingMeasure(
        "straight_edge_ratio", EXCESS_STRAIGHT_EDGE_RATIO, None, STRAIGHT_EDGE_LIMIT_RATIO),)
    assert outcome.seed_dependent_failure


def test_seed_independent_failure_is_not_rerun(context: AgentContext, resolved: ResolvedBrief,
                                               pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[int] = []

    def paint(_context: AgentContext, name: str, arguments: dict[str, Any]) -> ToolResult:
        assert name == "paint_from_reference"
        assert arguments["reference_map"] == STYLE_MAP
        seeds.append(arguments["seed"])
        return ToolResult("", {"gates": [{"metric": "paint_share", "value": 0.0, "minimum": TOOL_GATE_LIMIT,
                                          "passed": False}]})

    monkeypatch.setattr(registry, "run_tool", paint)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "paint", resolved, SKELETON, pool)
    assert seeds == [SEED]
    assert outcome.status == "short_of_bar"
    assert outcome.attempts == 1
    assert outcome.failing == (map_layers.FailingMeasure("paint_share", 0.0, TOOL_GATE_LIMIT, None),)


def test_rim_gates_are_read_after_water(context: AgentContext, resolved: ResolvedBrief,
                                        pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    rows: list[Mapping[str, Any]] = pool

    def build_water(_context: AgentContext, _resolved: ResolvedBrief, _skeleton: GcSkeleton,
                    _seed: int) -> map_layers.LayerAttempt:
        events.append("water")
        return map_layers.LayerAttempt((), False)

    def compare(_context: AgentContext, _arguments: dict[str, object], *,
                pool: list[Mapping[str, Any]]) -> ToolResult:
        assert pool is rows
        events.append("census")
        return ToolResult("", {"far_outside_iqr": [{"metric": "rim_area_share"}], "metrics": {
            "rim_area_share": {"value": 0.0, "minimum_allowed": TOOL_GATE_LIMIT}}})

    monkeypatch.setitem(map_layers.LAYER_BUILDERS, "water", build_water)
    monkeypatch.setattr(tools_reference, "compare_to_census", compare)
    rim: map_layers.LayerOutcome = map_layers.run_layer(context, "rim", resolved, SKELETON, pool)
    assert not events
    water: map_layers.LayerOutcome = map_layers.run_layer(context, "water", resolved, SKELETON, pool)
    assert events == ["water", "census"]
    assert water.status == "passed"
    assert rim.status == "passed"
    assert rim.failing == ()
    assert water.rim_failing == (map_layers.FailingMeasure("rim_area_share", 0.0, TOOL_GATE_LIMIT, None),)
    completed: map_layers.LayerOutcome = map_layers.complete_rim_outcome(rim, water.rim_failing)
    assert completed.status == "short_of_bar"
    assert completed.failing == water.rim_failing


def test_dressing_over_budget_uses_style_rock_density(context: AgentContext, resolved: ResolvedBrief,
                                                      pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    rock_density_per_hectare: float = 0.25
    rock: tools_objects.AnchorContext = tools_objects.AnchorContext(
        "PROP_ROCK_CLUSTER_03", rock_density_per_hectare, (), (), 0.0, 0.0, 0.0)
    dressing: tools_objects.ReferenceDressing = tools_objects.ReferenceDressing(STYLE_MAP, (rock,), {})
    calls: list[dict[str, object]] = []

    def scatter_objects(_context: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        assert name == "scatter_objects"
        assert arguments["reference_map"] == STYLE_MAP
        calls.append(arguments)
        if arguments["preset"] == tools_objects.REFERENCE_DRESSING_PRESET:
            raise registry.AgentToolError("Scatter exceeded its probe budget") from scatter.AreaTooLarge("Probe budget")
        return ToolResult("", {})

    monkeypatch.setattr(registry, "run_tool", scatter_objects)
    monkeypatch.setattr(tools_objects, "learn_reference_dressing", lambda _context, _style_map: dressing)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "dressing", resolved, SKELETON, pool)
    assert outcome.status == "passed"
    assert len(calls) == 2
    assert calls[-1]["preset"] == "rock_outcrop"
    assert calls[-1]["density_per_hectare"] == rock_density_per_hectare


def test_run_layer_restores_best_attempt(
    context: AgentContext, resolved: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurements: list[float] = []
    census_readings: list[float] = []
    misses: tuple[float, ...] = (0.5, 0.01, 0.3)
    best_idx: int = misses.index(min(misses))
    seeds: tuple[int, ...] = (SEED, *(derive_seed(SEED, "relief", index) for index in range(1, len(misses))))
    built_seeds: list[int] = []
    original: object = context.document.playable_bounds()

    def build(current: AgentContext, name: str, arguments: dict[str, Any]) -> ToolResult:
        assert name == "shape_reference_relief"
        assert arguments["reference_map"] == STYLE_MAP
        assert current.document.playable_bounds() == original
        assert tools_terrain.read_generated_heaps(current.document) is None
        tools_relief._require_rerun_allowed(current.document)
        seed: int = arguments["seed"]
        built_seeds.append(seed)
        inset_cells: int = seeds.index(seed) + 1
        inset_world: float = shaping.CELL * inset_cells
        edge_world: float = (current.document.heights.shape[0] - 1) * shaping.CELL - inset_world
        measurements.append(inset_world)
        current.document.set_playable_bounds(((inset_world, inset_world), (edge_world, edge_world)))
        mask: np.ndarray = np.zeros(current.document.heights.shape, dtype=bool)
        mask[inset_cells, inset_cells] = True
        tools_terrain.GENERATED_HEAP_CELLS[current.document] = mask
        tools_terrain.GENERATED_VALLEY_SKELETONS[current.document] = mask
        tools_terrain.write_generated_relief_record(current.document, mask, mask)
        calls: int = tools_relief._RELIEF_CALL_COUNTS.get(current.document, 0)
        monkeypatch.setitem(tools_relief._RELIEF_CALL_COUNTS, current.document, calls + 1)
        return ToolResult("", {"gates": {"massif_count": {"value": inset_world, "maximum": TOOL_GATE_LIMIT,
                                                           "passed": False}}})

    def compare(_context: AgentContext, _arguments: dict[str, object], *,
                pool: list[Mapping[str, Any]]) -> ToolResult:
        assert pool == rows
        census_readings.append(measurements[-1])
        miss: float = misses[seeds.index(built_seeds[-1])]
        return ToolResult("", {"far_outside_iqr": [{"metric": "relief_blob_kurtosis",
                                                     "distance_outside_iqr_ratio": miss}], "metrics": {
            "relief_blob_kurtosis": {"value": measurements[-1], "maximum_allowed": CENSUS_GATE_LIMIT}}})

    rows: list[Mapping[str, Any]] = [{**pool[0], "layers": {"relief_class": layer_profiles.RELIEF_CLASS_HEAP}}]
    monkeypatch.setattr(registry, "run_tool", build)
    monkeypatch.setattr(tools_reference, "compare_to_census", compare)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "relief", resolved, SKELETON, rows)
    assert outcome.status == "short_of_bar"
    assert outcome.attempts == 1 + MAX_RELIEF_RERUNS
    assert built_seeds == [*seeds, seeds[best_idx]]
    assert census_readings == measurements
    assert outcome.seeds == seeds
    assert tools_relief._RELIEF_CALL_COUNTS[context.document] == outcome.attempts
    assert context.document.playable_bounds()[0][0] == measurements[best_idx]
    for mask in (tools_terrain.read_generated_heaps(context.document),
                 tools_terrain.read_generated_valley_skeleton(context.document)):
        assert mask is not None
        assert np.argwhere(mask).tolist() == [[best_idx + 1, best_idx + 1]]
    assert set(outcome.failing) == {
        map_layers.FailingMeasure("massif_count", measurements[best_idx], None, TOOL_GATE_LIMIT),
        map_layers.FailingMeasure("relief_blob_kurtosis", measurements[best_idx], None, CENSUS_GATE_LIMIT),
    }
    assert context.document.undo()
    assert context.document.undo()
    assert context.document.playable_bounds() == original
    assert context.document.redo()
    assert context.document.redo()
    assert context.document.playable_bounds()[0][0] == measurements[best_idx]


def test_run_layer_all_failed_keeps_smallest_miss(
    context: AgentContext, resolved: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The last seed has the smallest individual miss, but the first has the smallest total.
    misses: tuple[tuple[float, float], ...] = ((0.1, 0.1), (0.2, 0.3), (0.01, 0.5))
    metrics: tuple[str, ...] = ("relief_blob_kurtosis", "fine_relief_rms_world_units")
    seeds: tuple[int, ...] = (SEED, *(derive_seed(SEED, "relief", index) for index in range(1, len(misses))))
    built_seeds: list[int] = []
    measurements: list[float] = []
    original: object = context.document.playable_bounds()

    def build(current: AgentContext, _resolved: ResolvedBrief, _skeleton: GcSkeleton,
              seed: int) -> map_layers.LayerAttempt:
        assert current.document.playable_bounds() == original
        built_seeds.append(seed)
        inset_world: float = shaping.CELL * (seeds.index(seed) + 1)
        edge_world: float = (current.document.heights.shape[0] - 1) * shaping.CELL - inset_world
        measurements.append(inset_world)
        current.document.set_playable_bounds(((inset_world, inset_world), (edge_world, edge_world)))
        return map_layers.LayerAttempt((), False)

    def compare(current: AgentContext, _arguments: dict[str, object], *,
                pool: list[Mapping[str, Any]]) -> ToolResult:
        assert current.document.playable_bounds()[0][0] == measurements[-1]
        return ToolResult("", {
            "far_outside_iqr": [{"metric": metric, "distance_outside_iqr_ratio": miss}
                                for metric, miss in zip(metrics, misses[seeds.index(built_seeds[-1])])],
            "metrics": {metric: {"value": measurements[-1], "maximum_allowed": CENSUS_GATE_LIMIT}
                        for metric in metrics},
        })

    monkeypatch.setitem(map_layers.LAYER_BUILDERS, "relief", build)
    monkeypatch.setattr(tools_reference, "compare_to_census", compare)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "relief", resolved, SKELETON, pool)
    assert outcome.status == "short_of_bar"
    assert outcome.attempts == len(misses)
    assert built_seeds == [*seeds, SEED]
    assert context.document.playable_bounds()[0][0] == measurements[0]
    assert {failure.value for failure in outcome.failing} == {measurements[0]}


def test_unmeetable_where_uses_nearest_course_and_notes_it(
    context: AgentContext, resolved: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    request: ResolvedBrief = replace(resolved, brief=parse_brief({"map_type": "gc_land", "planet": "Tatooine",
        "features": [{"kind": "canyon", "where": "between_entry_and_base"}]}))
    entry_x_world, entry_y_world = SKELETON.entry
    nearby: GcSkeleton = replace(SKELETON, base_site=(entry_x_world + NEARBY_ANCHORS_WORLD, entry_y_world))
    course: list[list[float]] = []

    def canyon(_context: AgentContext, name: str, arguments: dict[str, Any]) -> ToolResult:
        assert name == "generate_canyon"
        course.extend(arguments["points"])
        return ToolResult("", {})

    monkeypatch.setattr(registry, "run_tool", canyon)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "relief", request, nearby, pool)
    assert outcome.status == "passed"
    assert len({point[0] for point in course}) > 2 and len({point[1] for point in course}) > 2
    assert any("between_entry_and_base" in note and "nearest" in note for note in outcome.notes)


@pytest.mark.parametrize(("layer", "kind", "other_tool"), (
    ("relief", "canyon", "shape_reference_relief"), ("water", "river", "sink_ponds"),
))
def test_blocked_course_retries_without_dropping_other_work(
    context: AgentContext, resolved: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
    layer: str, kind: str, other_tool: str,
) -> None:
    request: ResolvedBrief = replace(resolved, brief=replace(resolved.brief, features=(Feature(kind),)))
    rows: list[Mapping[str, Any]] = [{**pool[0], "layers": {"relief_class": layer_profiles.RELIEF_CLASS_HEAP}}]
    blocked: GcSkeleton = replace(SKELETON, base_radius_world=context.document.placement_bounds()[1])
    calls: list[str] = []

    def record(_context: AgentContext, name: str, _arguments: dict[str, object]) -> ToolResult:
        calls.append(name)
        return ToolResult("", {})

    monkeypatch.setattr(registry, "run_tool", record)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, layer, request, blocked, rows)
    assert outcome.attempts == 1 + MAX_RELIEF_RERUNS
    replay_count: int = 1 if layer == "relief" else 0
    assert calls == [other_tool] * (outcome.attempts + replay_count)
    assert outcome.failing == (map_layers.FailingMeasure(f"{kind}_course", 1.0, None, 0.0),)
    assert any("clears the skeleton" in note for note in outcome.notes)


@pytest.fixture
def lake_brief(resolved: ResolvedBrief) -> ResolvedBrief:
    return replace(resolved, brief=replace(resolved.brief, features=(Feature("lake", "centre"),)))


def test_dry_pool_reports_requested_lake_failure(
    context: AgentContext, lake_brief: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    dry: tools_water.LearnedWater = tools_water.LearnedWater(DRY_WATER_PROFILE, STYLE_MAP, None, None, None, None)
    monkeypatch.setattr(tools_water, "read_learned_water", lambda _context, _arguments: dry)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "water", lake_brief, SKELETON, pool)
    assert outcome.status == "short_of_bar"
    assert outcome.attempts == 1
    assert outcome.failing == (map_layers.FailingMeasure("requested_lake_count", 0.0, 1.0, None),)
    assert any("No pool map has a lake to learn from" in note for note in outcome.notes)


def test_build_water_turns_off_unused_placeholder_table(
    context: AgentContext, resolved: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = context.document
    document.set_field("terrain.water_table_height", None, PLACEHOLDER_TABLE_WORLD)
    assert reference.measure_water_bed_share(document) > 0
    dry: tools_water.LearnedWater = tools_water.LearnedWater(
        DRY_WATER_PROFILE, STYLE_MAP, None, None, 0.0, tools_water.WATER_RENDER_MODE)
    monkeypatch.setattr(tools_water, "read_learned_water", lambda _context, _arguments: dry)

    map_layers.run_layer(context, "water", resolved, SKELETON, pool)

    assert reference.read_water_level_world(document) is None
    assert reference.measure_water_bed_share(document) == 0


def test_gc_river_course_follows_low_tier(resolved: ResolvedBrief, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = MapDocument.new("land", patches=RIVER_FIXTURE_PATCHES)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    skeleton: GcSkeleton = replace(SKELETON, entry=RIVER_ENTRY_WORLD, base_site=RIVER_BASE_WORLD)
    feature: Feature = Feature("river", "centre")
    request: ResolvedBrief = replace(resolved, brief=replace(resolved.brief, features=(feature,)))
    columns_world: np.ndarray = np.arange(document.heights.shape[1]) * shaping.CELL
    low_band: np.ndarray = abs(columns_world - RIVER_LOW_TIER_CENTRE_X_WORLD) <= RIVER_LOW_TIER_HALF_WIDTH_WORLD
    levels_world: np.ndarray = np.where(low_band, RIVER_LOW_TIER_WORLD, RIVER_HIGH_TIER_WORLD)
    heights: np.ndarray = np.broadcast_to(np.rint(levels_world / document.height_scale), document.heights.shape)
    document._apply_plane("heights", slice(None), slice(None), heights.astype(document.heights.dtype),
                          label="Test river tiers")
    profile: WaterProfile = replace(DRY_WATER_PROFILE, pond_depth_world=CAMPAIGN_POND_DEPTH_WORLD)
    row: Mapping[str, Any] = {
        "map": STYLE_MAP, "layers": {"relief_class": layer_profiles.RELIEF_CLASS_NONE, "water": asdict(profile)}}
    learned: tools_water.LearnedWater = tools_water.LearnedWater(profile, STYLE_MAP, None, None, None, None)
    monkeypatch.setattr(map_layers, "read_style_row", lambda _context, _resolved: row)
    monkeypatch.setattr(tools_water, "read_learned_water", lambda _context, _arguments: learned)
    monkeypatch.setattr(tools_water, "read_learned_pond_depth_world", lambda _context: profile.pond_depth_world)
    run_tool: Callable[[AgentContext, str, dict[str, object]], ToolResult] = registry.run_tool
    carves: list[ToolResult] = []

    def record_carve(current: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        result: ToolResult = run_tool(current, name, arguments)
        if name == "carve_path":
            carves.append(result)
        return result

    monkeypatch.setattr(registry, "run_tool", record_carve)
    course: list[list[float]] | None = map_layers._plan_course(document, feature, skeleton, SEED, [], [])
    assert course is not None
    points: tuple[tuple[float, float], ...] = tuple((x_world, y_world) for x_world, y_world in course)
    course_ground_world, _ = draped_streams.measure_course_ground_world(document, points)
    assert not draped_streams.is_course_beyond_level_bed(course_ground_world, profile.pond_depth_world)

    outcome: map_layers.LayerAttempt = map_layers.build_water(context, request, skeleton, SEED)

    assert len(carves) == 1, outcome.notes
    assert "draped" not in carves[0].data
    assert tools_water.has_recorded_water(document)
    table_world: float | None = reference.read_water_level_world(document)
    assert table_world is not None
    assert reference.measure_water_bed_share(document) > 0
    wet: np.ndarray = document.heights * document.height_scale < table_world
    assert np.mean(wet & ~census.rasterize_river_channels(document)) <= census.DRY_MAP_MAX_WATER_BED_SHARE


def test_flat_map_river_course_and_table_unchanged() -> None:
    document: MapDocument = MapDocument.new("land", patches=RIVER_FIXTURE_PATCHES)
    skeleton: GcSkeleton = replace(SKELETON, entry=RIVER_ENTRY_WORLD, base_site=RIVER_BASE_WORLD)
    course: list[list[float]] | None = map_layers._plan_course(document, Feature("river", "centre"), skeleton, SEED,
                                                            [], [])
    assert course == FLAT_RIVER_COURSE_WORLD
    points: tuple[tuple[float, float], ...] = tuple((x_world, y_world) for x_world, y_world in course)
    water: tools_water.RiverWater = tools_water.plan_river_water(
        document, CAMPAIGN_POND_DEPTH_WORLD, None, course_points=points)
    assert water.table_world == FLAT_RIVER_TABLE_WORLD


def test_lake_falls_back_to_campaign_pond_maps(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pond: WaterProfile = replace(
        DRY_WATER_PROFILE, pond_count_per_km2=CAMPAIGN_POND_DENSITY_PER_KM2,
        pond_area_hectares=CAMPAIGN_POND_AREA_HECTARES, pond_depth_world=CAMPAIGN_POND_DEPTH_WORLD,
        shore_slope_degrees=CAMPAIGN_POND_SHORE_DEGREES)
    frozen_rows: list[Mapping[str, Any]] = [
        {"map": FROZEN_MAP, "planet": "Hoth", "layout_points": [],
         "layers": {"relief_class": layer_profiles.RELIEF_CLASS_NONE, "water": asdict(DRY_WATER_PROFILE)}}]
    campaign_rows: list[Mapping[str, Any]] = [
        *frozen_rows, {"map": CAMPAIGN_POND_MAP, "planet": "Endor", "layout_points": [],
                       "layers": {"relief_class": layer_profiles.RELIEF_CLASS_NONE, "water": asdict(pond)}}]

    def read_pool(_game: headless.Game | None, role: str) -> list[Mapping[str, Any]]:
        assert role == layer_profiles.ROLE_CAMPAIGN
        return campaign_rows

    # Preview only needs the census rows. The build runs on a document without any game assets.
    game: headless.Game = cast(headless.Game, object())
    monkeypatch.setattr(layer_profiles, "read_pool_rows", read_pool)
    monkeypatch.setattr(map_brief, "read_pool_rows", read_pool)
    monkeypatch.setattr(tools_reference, "compare_to_census",
                        lambda _context, _arguments, *, pool: ToolResult("", {"far_outside_iqr": [], "metrics": {}}))
    dry: tools_water.LearnedWater = tools_water.LearnedWater(DRY_WATER_PROFILE, FROZEN_MAP, None, None, None, None)
    monkeypatch.setattr(tools_water, "read_learned_water", lambda _context, _arguments: dry)
    brief: dict[str, object] = {"map_type": "gc_land", "family": "frozen", "size": SIDE_PATCHES,
                                "features": [{"kind": "lake", "where": "centre"}]}
    resolved: ResolvedBrief = resolve_brief(game, parse_brief(brief))
    assert resolved.pool_maps == (FROZEN_MAP,)

    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "water", resolved, SKELETON, frozen_rows)

    assert tools_water.read_recorded_ponds(context.document), outcome
    assert reference.read_water_level_world(context.document) is not None
    assert any(PureWindowsPath(CAMPAIGN_POND_MAP).name in note for note in outcome.notes)
    preview: ToolResult = map_brief.preview_brief(replace(context, game=game), {"brief": brief})
    assert any("outside" in note and "campaign" in note and "lake" in note for note in preview.data["notes"])


def test_census_failure_names_water_bed_share(
    context: AgentContext, resolved: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def compare(_context: AgentContext, _arguments: dict[str, object], *,
                pool: list[Mapping[str, Any]]) -> ToolResult:
        return ToolResult("", {"far_outside_iqr": [{"metric": "water_bed_share"}], "metrics": {
            "water_bed_share": {"value": 1.0, "reference_maximum_allowed": 0.0}}})

    monkeypatch.setattr(tools_reference, "compare_to_census", compare)
    monkeypatch.setattr(registry, "run_tool", lambda _context, _name, _arguments: ToolResult("", {}))

    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "water", resolved, SKELETON, pool)

    assert outcome.failing == (map_layers.FailingMeasure("water_bed_share", 1.0, None, 0.0),)


@pytest.fixture(scope="module")
def game() -> headless.Game:
    return headless.load_game(configured_game_root())


@pytest.fixture(scope="module")
def style_rows(game: headless.Game) -> list[census.CensusRow]:
    stock: headless.Game = reference.stock_context(game)
    return [census.describe_map(stock, path) for path in (STYLE_MAP, TIER_MAP, TREELESS_MAP)]


def test_gc_relief_places_reference_shelves(
    game: headless.Game, style_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool: list[census.CensusRow] = [row for row in style_rows if row["map"] == STYLE_MAP]
    monkeypatch.setattr(map_brief, "read_pool_rows", lambda _game, _role: pool)
    monkeypatch.setattr(layer_profiles, "read_pool_rows", map_brief.read_pool_rows)
    request: ResolvedBrief = resolve_brief(game, parse_brief({**DESERT_BRIEF, "style_map": STYLE_MAP, "seed": 0}))
    document: MapDocument = MapDocument.new("land", patches=f"{request.side_patches}x{request.side_patches}")
    headless.attach_game(document, game)
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    frame: map_layers.LayerAttempt = map_layers.build_frame_canvas(context, request, None, 0)
    assert not frame.gates, frame.notes
    skeleton: GcSkeleton = plan_brief_skeleton(document, request, pool)
    place_skeleton_markers(context, skeleton)
    run_tool: Callable[[AgentContext, str, dict[str, object]], ToolResult] = registry.run_tool
    shelf_results: list[ToolResult] = []

    def record_shelves(current: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        result: ToolResult = run_tool(current, name, arguments)
        if name == "place_rock_shelves":
            shelf_results.append(result)
        return result

    monkeypatch.setattr(registry, "run_tool", record_shelves)
    outcome: map_layers.LayerAttempt = map_layers.build_relief(context, request, skeleton, 0)

    assert len(shelf_results) == 1, outcome.notes
    shelves_placed: object = shelf_results[0].data["shelves_placed"]
    assert isinstance(shelves_placed, int) and shelves_placed > 0
    comparison: ToolResult = tools_reference.compare_to_census(context, {"reference_map": STYLE_MAP}, pool=pool)
    metrics: Mapping[str, census.MetricComparison] = cast(dict[str, census.MetricComparison], comparison.data["metrics"])
    for name in census.PLAYABLE_SLOPE_METRICS:
        metric: census.MetricComparison = metrics[name]
        assert metric["reference_minimum_allowed"] <= metric["value"] <= metric["reference_maximum_allowed"], name


@pytest.fixture
def stock_context(game: headless.Game, style_rows: list[census.CensusRow],
                  context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: style_rows)
    monkeypatch.setattr(census, "build_census", lambda *_arguments, **_options: census.CensusBuild(style_rows))
    headless.attach_game(context.document, game)
    configured: AgentContext = AgentContext(context.document, game, headless.provider_for(context.document, game))
    place_skeleton_markers(configured, SKELETON)
    return configured


def test_tier_style_map_uses_tier_relief(stock_context: AgentContext, style_rows: list[census.CensusRow],
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    tier: census.CensusRow = next(row for row in style_rows if row["map"] == TIER_MAP)
    assert tier["layers"]["relief_class"] == "tier"
    resolved: ResolvedBrief = resolve_brief(stock_context.game, parse_brief({"map_type": "gc_land",
        "planet": "Dantooine", "style_map": TIER_MAP}))
    calls: list[tuple[str, dict[str, object]]] = []

    def record(_context: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        calls.append((name, arguments))
        return ToolResult("", {})

    monkeypatch.setattr(registry, "run_tool", record)
    map_layers.build_relief(stock_context, resolved, SKELETON, SEED)
    assert calls == [("shape_reference_tiers", {"seed": SEED, "reference_map": tier["map"]})]


def test_treeless_style_map_skips_woodland_with_note(stock_context: AgentContext, style_rows: list[census.CensusRow],
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    resolved: ResolvedBrief = resolve_brief(stock_context.game, parse_brief({"map_type": "gc_land",
        "planet": "Geonosis", "style_map": TREELESS_MAP}))
    calls: list[dict[str, Any]] = []

    def record(_context: AgentContext, name: str, arguments: dict[str, Any]) -> ToolResult:
        assert name == "scatter_objects"
        calls.append(arguments)
        return ToolResult("", {})

    monkeypatch.setattr(registry, "run_tool", record)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(stock_context, "dressing", resolved, SKELETON, style_rows)
    assert all(call["preset"] != "forest_stand" for call in calls)
    assert any("no forest" in note for note in outcome.notes)


def test_gc_dressing_closes_forest_from_skeleton_base(
    resolved: ResolvedBrief, monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker_sites: tuple[tuple[str, tuple[float, float]], ...] = (
        (gameplay.ENTRY_NAME, SKELETON.entry), (gameplay.GC_MARKER_TYPES["defender_position"], SKELETON.base_site))
    document: MapDocument = gameplay_map(
        [record(index, name, (*position_world, 0.0)) for index, (name, position_world) in enumerate(marker_sites)],
        size=GC_DRESSING_GRID_CELLS, bounds=GC_DRESSING_BOUNDS_WORLD)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    crc: Callable[[str], int] = kernel.import_kernel_module("crc").eaw_crc32
    context.provider.names.update({crc(name): name for name, _ in marker_sites})
    style_row: dict[str, object] = {"map": STYLE_MAP, "layers": {
        "relief_class": layer_profiles.RELIEF_CLASS_NONE, "forest": asdict(GC_TEST_GROVE)}}
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: [style_row])
    run_tool: Callable[[AgentContext, str, dict[str, object]], ToolResult] = registry.run_tool
    forest_results: list[ToolResult] = []

    def run_with_fixture_assets(current: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        if name == "scatter_objects":
            # Use a fixture template in the real scatter tool so the test needs no game assets.
            if arguments["preset"] == tools_objects.REFERENCE_DRESSING_PRESET:
                return ToolResult("", {})
            assert arguments["preset"] == "forest_stand"
            arguments = {key: value for key, value in arguments.items() if key not in ("preset", "reference_map")}
            arguments["types_with_weights"] = [{"type": GC_TEST_TREE_TYPE, "weight": 1}]
        result: ToolResult = run_tool(current, name, arguments)
        if name == "close_forest_ground":
            forest_results.append(result)
        return result

    monkeypatch.setattr(registry, "run_tool", run_with_fixture_assets)
    outcome: map_layers.LayerAttempt = map_layers.build_dressing(context, resolved, SKELETON, SEED)

    assert forest_results and forest_results[0].data.get("forest_hectares", 0) > 0, outcome.notes
    assert any(context.provider.type_name(placed) == GC_TEST_TREE_TYPE for placed in document.objects), outcome.notes
    vehicle_ground: np.ndarray = balance.crossable(document.passability, balance.DEFAULT_CLASS)
    for index, (name, position_world) in enumerate(marker_sites):
        marker: ObjectInfo = document.object(index)
        assert context.provider.type_name(marker) == name.upper()
        assert marker.position[:2] == position_world
        column: int = round(position_world[0] / shaping.CELL)
        row: int = round(position_world[1] / shaping.CELL)
        assert vehicle_ground[row, column], position_world


def test_textures_loaded_before_relief(stock_context: AgentContext, style_rows: list[census.CensusRow]) -> None:
    resolved: ResolvedBrief = resolve_brief(stock_context.game, parse_brief({"map_type": "gc_land",
        "planet": "Tatooine", "style_map": STYLE_MAP}))
    frame: map_layers.LayerAttempt = map_layers.build_frame_canvas(stock_context, resolved, SKELETON, SEED)
    assert not frame.gates, frame.notes
    stock: headless.Game = reference.stock_context(stock_context.game)
    source: MapDocument = MapDocument.from_bytes(stock.data.read(STYLE_MAP), persist_cache=False)
    assert stock_context.document.layer_names == source.layer_names
    width_world: float = stock_context.document.placement_bounds()[1]
    source_width_world: float = source.placement_bounds()[1]
    assert stock_context.document.playable_bounds()[0][0] / width_world == pytest.approx(
        source.playable_bounds()[0][0] / source_width_world)


def test_explicit_lake_is_built_from_wet_members_of_the_brief_pool(
    context: AgentContext, lake_brief: ResolvedBrief, pool: list[Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    dry: tools_water.LearnedWater = tools_water.LearnedWater(DRY_WATER_PROFILE, STYLE_MAP, None, None, None, None)
    shallow: WaterProfile = replace(DRY_WATER_PROFILE, pond_count_per_km2=1.0, pond_area_hectares=(4.0, 9.0),
                                    pond_depth_world=12.0, shore_slope_degrees=10.0)
    deep: WaterProfile = replace(shallow, pond_area_hectares=(9.0, 36.0), pond_depth_world=22.0,
                                 shore_slope_degrees=20.0)
    rows: list[Mapping[str, Any]] = [*pool, *(
        {"map": path, "layers": {"relief_class": layer_profiles.RELIEF_CLASS_NONE, "water": asdict(profile)}}
        for path, profile in ((TIER_MAP, shallow), (TREELESS_MAP, deep)))]
    run_tool: Callable[[AgentContext, str, dict[str, object]], ToolResult] = registry.run_tool
    profiles: list[dict[str, object]] = []

    def sink(current: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        result: ToolResult = run_tool(current, name, arguments)
        profiles.append(result.data["profile"])
        return result

    monkeypatch.setattr(tools_water, "read_learned_water", lambda _context, _arguments: dry)
    monkeypatch.setattr(registry, "run_tool", sink)
    outcome: map_layers.LayerOutcome = map_layers.run_layer(context, "water", lake_brief, SKELETON, rows)
    assert tools_water.read_recorded_ponds(context.document), outcome
    assert profiles[-1]["pond_area_hectares"] == (12.0, 12.0)
    assert profiles[-1]["pond_depth_world"] == 17.0
    assert profiles[-1]["shore_slope_degrees"] == 15.0


def test_gc_dressing_clears_rocks_standing_on_markers(resolved: ResolvedBrief, monkeypatch: pytest.MonkeyPatch) -> None:
    entry_x, entry_y = SKELETON.entry
    near_rock_world: tuple[float, float] = (entry_x + MARKER_ROCK_OFFSET_WORLD, entry_y)
    far_rock_world: tuple[float, float] = SKELETON.base_site
    placed_sites: tuple[tuple[str, tuple[float, float]], ...] = (
        (gameplay.ENTRY_NAME, SKELETON.entry), (GC_TEST_ROCK_TYPE, near_rock_world), (GC_TEST_ROCK_TYPE, far_rock_world))
    document: MapDocument = gameplay_map(
        [record(index, name, (*position_world, 0.0)) for index, (name, position_world) in enumerate(placed_sites)],
        size=GC_DRESSING_GRID_CELLS, bounds=GC_DRESSING_BOUNDS_WORLD)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    crc: Callable[[str], int] = kernel.import_kernel_module("crc").eaw_crc32
    context.provider.names.update({crc(name): name for name, _ in placed_sites})
    style_row: dict[str, object] = {"map": STYLE_MAP, "layers": {"relief_class": layer_profiles.RELIEF_CLASS_NONE}}
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: [style_row])
    monkeypatch.setattr(registry, "run_tool", lambda *_args: ToolResult("", {}))

    outcome: map_layers.LayerAttempt = map_layers.build_dressing(context, resolved, SKELETON, SEED)

    rock_positions: list[tuple[float, float]] = [
        placed.position[:2] for placed in document.objects if context.provider.type_name(placed) == GC_TEST_ROCK_TYPE.upper()]
    assert rock_positions == [far_rock_world], outcome.notes
    assert any("Removed 1 rocks" in note for note in outcome.notes)
