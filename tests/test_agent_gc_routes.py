# Exercise campaign road planning and carving with synthetic census rows.
"""The installed-game case uses the real carver and a measured style map."""

from math import dist
from unittest.mock import Mock

import numpy as np
import pytest

from gameplay_helpers import gameplay_map, provider_for, record
from test_agent_terrain_w7 import configured_game_root

from tededit import fields, gameplay, headless, paths, shaping
from tededit.agent.authoring import paint_profile
from tededit.agent import (census, gc_routes, layer_profiles, map_brief, map_layers, reference, registry,
                           tools_paint_reference)
from tededit.agent.base_build_pads import BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
from tededit.agent.gc_gameplay import GcPlacement
from tededit.agent.gc_skeleton import CAMPAIGN_MARKER_OWNER, GcSkeleton, plan_brief_skeleton, place_skeleton_markers
from tededit.agent.map_layers import LayerAttempt
from tededit.agent.registry import AgentContext
from tededit.agent.results import ToolResult
from tededit.document import MapDocument
from tededit.agent.authoring.sites import Point

SEED = 104
MAP_SIDE_VERTICES = 81
BOUNDS_WORLD = ((0., 0.), (1600., 1600.))
ENTRY_WORLD = (200., 800.)
BASE_WORLD = (1200., 800.)
BASE_RADIUS_WORLD = 240.
CHAIN_WORLD = ((440., 800.), (680., 800.), (880., 800.))
PERIMETER_WORLD = (960., 800.)
BUNKER_WORLD = (580., 1060.)
BUNKER_BEHIND_BASE_WORLD = (1500., 800.)
PADS_WORLD = ((600., 540.), (660., 540.))
SLOT_WORLD = (500., 800.)
CLEARANCE_WORLD = BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
CAP_TYPE = gameplay.REINFORCEMENT_CAP_TYPES[0]
STYLE_MAP = "DATA/ART/MAPS/_LAND_PLANET_TATOOINE_02.TED"
TRUNK_AND_PAD_SPUR_COUNT = 2
TRUNK_AND_BUNKER_SPUR_COUNT = 2
# Route points sit on the perimeter and clearance rings up to float rounding.
RING_TOLERANCE_WORLD = 1e-6
BUNKER_IN_YARD_WORLD = (1100., 820.)
BLOCKED_PERIMETER_BASE_WORLD = (1000., 1000.)
BLOCKED_PERIMETER_RADIUS_WORLD = 300.
BLOCKED_PERIMETER_ENTRY_WORLD = (100., 1000.)
PERIMETER_TURBOLASER_WORLD = (710., 1010.)
EDGE_BASE_WORLD = (1000., 100.)
EDGE_BASE_RADIUS_WORLD = 100.
EDGE_ENTRY_WORLD = (100., 100.)
EDGE_SLOT_WORLD = (500., 110.)
EDGE_BOUNDS_WORLD = ((0., 90.), (1600., 400.))
BASE_ROCK_TEXTURE = "W_GeoRockChannel"
ROAD_SAND_TEXTURE = "W_Geo_Sand00"
ROAD_SAND_SLOT = 1
WIDE_TRAIL_TEXTURE = "WideTrail"
NARROW_TRAIL_TEXTURE = "NarrowTrail"
WIDE_TRAIL_SLOT = 2
NARROW_TRAIL_SLOT = 3
WIDE_TRAIL_SHARE_RATIO = 0.20
NARROW_TRAIL_SHARE_RATIO = 0.10
TATOOINE_CAMPAIGN_PATTERN = "DATA/ART/MAPS/_LAND_PLANET_TATOOINE_*.TED"
HELD_ROUTE_VERTEX = (40, 20)
DECK_ROUTE_VERTEX = (40, 21)
WATER_ROUTE_VERTEX = (40, 22)


@pytest.fixture
def skeleton() -> GcSkeleton:
    return GcSkeleton(BASE_WORLD, BASE_RADIUS_WORLD, ENTRY_WORLD, CHAIN_WORLD)


def _placement(kind: str, position: Point) -> GcPlacement:
    type_name: str = CAP_TYPE if kind == "reinforcement_point" else gameplay.GC_MARKER_TYPES[kind]
    return GcPlacement(kind, type_name, position, None)


def test_trunk_runs_entry_through_chain_to_base_perimeter(skeleton: GcSkeleton) -> None:
    # The middle cap is farther from the base than the first in Euclidean distance.
    chain: tuple[Point, ...] = (CHAIN_WORLD[0], (680., 1400.), CHAIN_WORLD[-1])
    placements: tuple[GcPlacement, ...] = tuple(_placement("reinforcement_point", point) for point in reversed(chain))
    assert gc_routes.plan_gc_routes(skeleton, placements, CLEARANCE_WORLD) == (
        (ENTRY_WORLD, *chain, PERIMETER_WORLD),
    )


def test_routes_stop_at_the_base_perimeter_and_clear_slots(skeleton: GcSkeleton) -> None:
    placements: tuple[GcPlacement, ...] = (
        _placement("out_base_special", SLOT_WORLD), _placement("bunker", BUNKER_WORLD),
        _placement("bunker", BUNKER_BEHIND_BASE_WORLD),
        *(_placement("build_pad", position) for position in PADS_WORLD),
    )
    trunk, bunker, far_bunker, pads = gc_routes.plan_gc_routes(skeleton, placements, CLEARANCE_WORLD)
    assert trunk[0] == ENTRY_WORLD
    assert trunk[-1] == pytest.approx(PERIMETER_WORLD)
    assert bunker[-1] == BUNKER_WORLD
    assert far_bunker[0] == PERIMETER_WORLD
    assert far_bunker[-1] == BUNKER_BEHIND_BASE_WORLD
    assert min(dist(pads[-1], pad) for pad in PADS_WORLD) == pytest.approx(CLEARANCE_WORLD)
    for route in (trunk, bunker, far_bunker, pads):
        for start, end in zip(route, route[1:]):
            for step_ratio in (0., 0.25, 0.5, 0.75, 1.):
                point: Point = (start[0] + step_ratio * (end[0] - start[0]), start[1] + step_ratio * (end[1] - start[1]))
                assert dist(point, BASE_WORLD) >= BASE_RADIUS_WORLD - RING_TOLERANCE_WORLD
                for slot in (SLOT_WORLD, *PADS_WORLD):
                    assert dist(point, slot) >= CLEARANCE_WORLD - RING_TOLERANCE_WORLD


def test_trunk_moves_to_a_clear_point_on_the_base_perimeter() -> None:
    skeleton: GcSkeleton = GcSkeleton(
        BLOCKED_PERIMETER_BASE_WORLD, BLOCKED_PERIMETER_RADIUS_WORLD, BLOCKED_PERIMETER_ENTRY_WORLD, (),
    )
    [trunk] = gc_routes.plan_gc_routes(
        skeleton, (_placement("turbolaser", PERIMETER_TURBOLASER_WORLD),), CLEARANCE_WORLD,
    )
    assert dist(trunk[-1], skeleton.base_site) == pytest.approx(skeleton.base_radius_world)
    assert dist(trunk[-1], PERIMETER_TURBOLASER_WORLD) >= CLEARANCE_WORLD


def test_detour_stays_inside_playable_bounds() -> None:
    skeleton: GcSkeleton = GcSkeleton(EDGE_BASE_WORLD, EDGE_BASE_RADIUS_WORLD, EDGE_ENTRY_WORLD, ())
    [trunk] = gc_routes.plan_gc_routes(
        skeleton, (_placement("turbolaser", EDGE_SLOT_WORLD),), CLEARANCE_WORLD, bounds=EDGE_BOUNDS_WORLD,
    )
    (left, bottom), (right, top) = EDGE_BOUNDS_WORLD
    assert trunk[1:-1]
    assert all(left <= horizontal <= right and bottom <= vertical <= top for horizontal, vertical in trunk)


def test_no_bunkers_no_bunker_spur(skeleton: GcSkeleton) -> None:
    routes: tuple[tuple[Point, ...], ...] = gc_routes.plan_gc_routes(
        skeleton, tuple(_placement("build_pad", point) for point in PADS_WORLD), CLEARANCE_WORLD,
    )
    assert len(routes) == TRUNK_AND_PAD_SPUR_COUNT
    assert routes[1][0] == (PADS_WORLD[0][0], ENTRY_WORLD[1])
    assert dist(routes[1][-1], PADS_WORLD[0]) == pytest.approx(CLEARANCE_WORLD)


def test_marker_inside_the_yard_gets_no_road(skeleton: GcSkeleton) -> None:
    routes: tuple[tuple[Point, ...], ...] = gc_routes.plan_gc_routes(
        skeleton, (_placement("bunker", BUNKER_IN_YARD_WORLD), _placement("bunker", BUNKER_WORLD)), CLEARANCE_WORLD,
    )
    assert len(routes) == TRUNK_AND_BUNKER_SPUR_COUNT
    assert routes[1][-1] == BUNKER_WORLD


def _resolve_brief(
    game: headless.Game, row: census.CensusRow, monkeypatch: pytest.MonkeyPatch,
) -> map_brief.ResolvedBrief:
    rows: list[census.CensusRow] = [row]
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: rows)
    monkeypatch.setattr(map_brief, "read_pool_rows", lambda _game, _role: rows)
    monkeypatch.setattr(census, "build_census", lambda *_args, **_kwargs: census.CensusBuild(rows=rows, skipped=()))
    return map_brief.resolve_brief(game, map_brief.parse_brief({
        "map_type": "gc_land", "planet": "Tatooine", "style_map": row["map"], "seed": SEED,
    }))


def _make_context(game: headless.Game) -> AgentContext:
    types: tuple[tuple[str, Point], ...] = (
        *((CAP_TYPE.swapcase(), point) for point in reversed(CHAIN_WORLD)),
        (gameplay.GC_MARKER_TYPES["bunker"], BUNKER_WORLD),
        (gameplay.GC_MARKER_TYPES["out_base_special"], SLOT_WORLD), ("Prop_Rock", BASE_WORLD),
    )
    document: MapDocument = gameplay_map(
        [record(idx, name, (*point, 0.), owner=CAMPAIGN_MARKER_OWNER) for idx, (name, point) in enumerate(types, 1)],
        size=MAP_SIDE_VERTICES, bounds=BOUNDS_WORLD,
    )
    return AgentContext(document, game, provider_for(document, xml=False, names=tuple(name for name, _ in types)))


def test_road_uses_loaded_sand_when_style_has_no_trail_or_plate(monkeypatch: pytest.MonkeyPatch) -> None:
    game: headless.Game = Mock(spec=headless.Game)
    context: AgentContext = _make_context(game)
    context.document.layer_names = (BASE_ROCK_TEXTURE, ROAD_SAND_TEXTURE)
    row: census.CensusRow = {
        "map": STYLE_MAP, "size_world_units": list(BOUNDS_WORLD[1]), "layout_points": [],
    }
    resolved: map_brief.ResolvedBrief = _resolve_brief(game, row, monkeypatch)
    paint: Mock = Mock(trail_slot=None, plate_slot=None,
                       slot_shares=((BASE_ROCK_TEXTURE, 0.92), (ROAD_SAND_TEXTURE, 0.08)))
    monkeypatch.setattr(layer_profiles, "read_row_layers", lambda _row: Mock(paint=paint))
    assert gc_routes._read_trail_slot(context, resolved) == ROAD_SAND_SLOT


def test_same_seed_same_routes(skeleton: GcSkeleton, monkeypatch: pytest.MonkeyPatch) -> None:
    game: headless.Game = Mock(spec=headless.Game)
    context: AgentContext = _make_context(game)
    names: list[str] = list(context.document.layer_names)
    row: census.CensusRow = {
        "map": STYLE_MAP, "size_world_units": list(BOUNDS_WORLD[1]), "layout_points": [],
    }
    resolved: map_brief.ResolvedBrief = _resolve_brief(game, row, monkeypatch)
    paint: Mock = Mock(trail_slot=None, plate_slot=names[0].swapcase(), slot_carriers=(), slot_shares=())
    monkeypatch.setattr(layer_profiles, "read_row_layers", lambda _row: Mock(paint=paint))
    calls: list[dict[str, object]] = []

    def record_carve(_context: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        assert name == "carve_path"
        calls.append(arguments)
        return ToolResult("Recorded road", {})

    monkeypatch.setattr(registry, "run_tool", record_carve)
    attempt: LayerAttempt = gc_routes.build_routes(context, resolved, skeleton, SEED)
    assert not attempt.gates
    assert len(calls) == TRUNK_AND_BUNKER_SPUR_COUNT
    first: list[dict[str, object]] = calls.copy()
    calls.clear()
    gc_routes.build_routes(_make_context(game), resolved, skeleton, SEED)
    assert calls == first
    assert all(call["texture_slot"] == 0 and call["seed"] == SEED for call in first)
    for position in CHAIN_WORLD:
        assert list(position) in first[0]["points"]
    assert first[-1]["points"][-1] == list(BUNKER_WORLD)


def test_carved_routes_reach_every_end(skeleton: GcSkeleton, monkeypatch: pytest.MonkeyPatch) -> None:
    game: headless.Game = headless.load_game(configured_game_root())
    stock: headless.Game = reference.stock_context(game)
    style_path: str = STYLE_MAP
    row: census.CensusRow = census.describe_map(stock, style_path)
    resolved: map_brief.ResolvedBrief = _resolve_brief(game, row, monkeypatch)
    context: AgentContext = _make_context(game)
    style: MapDocument = MapDocument.from_bytes(stock.data.read(style_path), persist_cache=False)
    context.document.load_material_set(style.export_material_set())
    attempt: LayerAttempt = gc_routes.build_routes(context, resolved, skeleton, SEED)
    assert not attempt.gates, attempt
    assert len(context.document.sidecar.paths) == TRUNK_AND_BUNKER_SPUR_COUNT


@pytest.fixture
def trail_build(monkeypatch: pytest.MonkeyPatch) -> tuple[AgentContext, map_brief.ResolvedBrief, Mock]:
    game: headless.Game = Mock(spec=headless.Game)
    context: AgentContext = _make_context(game)
    context.document.layer_names = (BASE_ROCK_TEXTURE, ROAD_SAND_TEXTURE, WIDE_TRAIL_TEXTURE, NARROW_TRAIL_TEXTURE)
    row: census.CensusRow = {"map": STYLE_MAP, "size_world_units": list(BOUNDS_WORLD[1]), "layout_points": []}
    resolved: map_brief.ResolvedBrief = _resolve_brief(game, row, monkeypatch)
    paint: Mock = Mock(trail_slot=ROAD_SAND_TEXTURE, plate_slot=None, slot_carriers=(), slot_shares=(
        (NARROW_TRAIL_TEXTURE, NARROW_TRAIL_SHARE_RATIO), (WIDE_TRAIL_TEXTURE, WIDE_TRAIL_SHARE_RATIO),
    ))
    monkeypatch.setattr(layer_profiles, "read_row_layers", lambda _row: Mock(paint=paint))
    return context, resolved, paint


def _assert_tatooine_trail_paint(monkeypatch: pytest.MonkeyPatch) -> None:
    game: headless.Game = headless.load_game(configured_game_root())
    pool: list[census.CensusRow] = census.build_census(game, "stock", map_pattern=TATOOINE_CAMPAIGN_PATTERN).rows
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: pool)
    monkeypatch.setattr(map_brief, "read_pool_rows", lambda _game, _role: pool)
    resolved: map_brief.ResolvedBrief = map_brief.resolve_brief(game, map_brief.parse_brief({
        "map_type": "gc_land", "planet": "Tatooine", "style_map": STYLE_MAP,
    }))
    style: census.CensusRow = next(row for row in pool if row["map"] == resolved.style_map)
    learned: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(style)
    assert learned is not None and learned.paint is not None
    carriers: set[str] = {name for name, role in learned.paint.slot_carriers if role == paint_profile.CARRIER_TRAIL}
    assert carriers
    patches: str = f"{resolved.side_patches}x{resolved.side_patches}"
    document: MapDocument = MapDocument.new("land", patches=patches, persist_cache=False)
    headless.attach_game(document, game)
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    map_layers.run_layer(context, "frame", resolved, None, pool)
    skeleton: GcSkeleton = plan_brief_skeleton(document, resolved, pool)
    place_skeleton_markers(context, skeleton)
    for layer in map_brief.LAYER_NAMES[1:]:
        if layer == "gameplay":
            map_layers.connect_skeleton_sites(document, skeleton)
        map_layers.run_layer(context, layer, resolved, skeleton, pool)
        if layer == "routes":
            break

    measured: paint_profile.PaintProfile | None = census.measure_paint_layer(document, game.data, context.provider)
    assert measured is not None
    missing_substantial_textures: set[str] = set(dict(learned.paint.slot_shares)) - set(dict(measured.slot_shares))
    assert carriers.isdisjoint(missing_substantial_textures)
    top_texture_share: float = max(share for _, share in measured.slot_shares)
    pool_top_shares: list[float] = []
    for row in pool:
        row_layers: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(row)
        if row_layers is not None and row_layers.paint is not None:
            pool_top_shares.append(max(share for _, share in row_layers.paint.slot_shares))
    lower_share, _, upper_share = np.quantile(pool_top_shares, census.COMPARISON_QUANTILES)
    # The census tolerance: far outside the pool's interquartile range, or a factor band where that range collapses.
    if upper_share > lower_share:
        tolerance_share: float = census.FAR_OUTSIDE_IQR_RATIO * (upper_share - lower_share)
        assert lower_share - tolerance_share <= top_texture_share <= upper_share + tolerance_share
    else:
        factor: float = census.COLLAPSED_IQR_REFERENCE_FACTOR_RATIO
        assert upper_share / factor <= top_texture_share <= upper_share * factor


@pytest.mark.parametrize("is_stock_style", (False, True), ids=("route-distance", "Tatooine"))
def test_gc_paint_lays_trail_carriers_along_routes(
    is_stock_style: bool, skeleton: GcSkeleton, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> None:
    if is_stock_style:
        _assert_tatooine_trail_paint(monkeypatch)
        return

    context, resolved, paint = request.getfixturevalue("trail_build")
    paint.slot_carriers = ((NARROW_TRAIL_TEXTURE, paint_profile.CARRIER_TRAIL),
                           (WIDE_TRAIL_TEXTURE, paint_profile.CARRIER_TRAIL))
    route: tuple[Point, ...] = (ENTRY_WORLD, PERIMETER_WORLD)
    monkeypatch.setattr(gc_routes, "plan_gc_routes", lambda *_args, **_kwargs: (route,))
    monkeypatch.setattr(gc_routes, "_bend_route", lambda *_args: route)
    monkeypatch.setattr(registry, "run_tool", lambda *_args: ToolResult("Recorded road", {}))
    document: MapDocument = context.document
    playable: np.ndarray = reference.build_playable_mask(document)
    hold: np.ndarray = np.zeros_like(playable)
    deck: np.ndarray = np.zeros_like(playable)
    hold[HELD_ROUTE_VERTEX] = True
    deck[DECK_ROUTE_VERTEX] = True
    monkeypatch.setattr(tools_paint_reference, "build_paint_hold", lambda _document: hold)
    monkeypatch.setattr(census, "rasterize_recorded_decks", lambda _document: deck)
    passability: np.ndarray = document.passability.copy()
    passability[WATER_ROUTE_VERTEX] = paths.WATER
    document._apply_plane("passability", slice(0, document.height), slice(0, document.width), passability,
                          label="Mark water in the route")
    baseline: bytes = document.layers.tobytes()
    gc_routes.build_routes(context, resolved, skeleton, SEED)

    wide: np.ndarray = document.layers == WIDE_TRAIL_SLOT
    narrow: np.ndarray = document.layers == NARROW_TRAIL_SLOT
    assert np.count_nonzero(wide & playable) == int(WIDE_TRAIL_SHARE_RATIO * playable.sum())
    assert np.count_nonzero(narrow & playable) == int(NARROW_TRAIL_SHARE_RATIO * playable.sum())
    assert not np.any((wide | narrow) & (~playable | hold | deck | (passability == paths.WATER)))
    rows, columns = np.indices(playable.shape) * shaping.CELL
    distance_world: np.ndarray = np.hypot(rows - ENTRY_WORLD[1], columns - np.clip(
        columns, ENTRY_WORLD[0], PERIMETER_WORLD[0],
    ))
    assert distance_world[wide].max() <= distance_world[narrow].min()
    document.undo()
    assert document.layers.tobytes() == baseline


def test_gc_paint_without_trail_carriers_is_unchanged(
    trail_build: tuple[AgentContext, map_brief.ResolvedBrief, Mock], skeleton: GcSkeleton,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, resolved, _ = trail_build
    run_tool = registry.run_tool
    carved_layers: list[bytes] = []

    def record_carve(current: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        assert name == "carve_path" and arguments["texture_slot"] == ROAD_SAND_SLOT
        result: ToolResult = run_tool(current, name, arguments)
        carved_layers.append(current.document.layers.tobytes())
        return result

    monkeypatch.setattr(registry, "run_tool", record_carve)
    gc_routes.build_routes(context, resolved, skeleton, SEED)
    assert len(carved_layers) == TRUNK_AND_BUNKER_SPUR_COUNT
    assert context.document.layers.tobytes() == carved_layers[-1]


@pytest.mark.parametrize("is_loaded", (False, True), ids=("unloaded", "locked"))
def test_gc_paint_skips_unloaded_trail_carrier(
    is_loaded: bool, trail_build: tuple[AgentContext, map_brief.ResolvedBrief, Mock], skeleton: GcSkeleton,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, resolved, paint = trail_build
    paint.slot_carriers = ((WIDE_TRAIL_TEXTURE, paint_profile.CARRIER_TRAIL),)
    if is_loaded:
        read_value = fields.read_value

        def read_locked_slot(document: MapDocument, name: str, target: dict[str, int] | None = None) -> object:
            if name == "terrain.layer_lock" and target == {"slot": WIDE_TRAIL_SLOT}:
                return True
            return read_value(document, name, target)

        monkeypatch.setattr(fields, "read_value", read_locked_slot)
    else:
        context.document.layer_names = (BASE_ROCK_TEXTURE, ROAD_SAND_TEXTURE)
    monkeypatch.setattr(registry, "run_tool", lambda *_args: ToolResult("Recorded road", {}))

    attempt: LayerAttempt = gc_routes.build_routes(context, resolved, skeleton, SEED)

    assert not attempt.gates
    reason: str = "locked" if is_loaded else "not loaded"
    assert any(WIDE_TRAIL_TEXTURE in note and reason in note for note in attempt.notes)
    assert not np.any(context.document.layers == WIDE_TRAIL_SLOT)
