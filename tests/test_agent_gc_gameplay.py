# Exercise campaign marker planning on synthetic terrain and placement with game definitions.
"""Use synthetic arrangement rows so the gameplay layer never needs a cold census."""

from dataclasses import replace
from itertools import combinations
import math
from unittest.mock import Mock

import numpy as np
import pytest

from gameplay_helpers import catalogue, gameplay_map, provider_for
from test_agent_terrain_w7 import configured_game_root

from tededit import gameplay, headless, shaping, slope_rule
from tededit.agent.authoring import sites
from tededit.agent import census, layer_profiles, map_brief, reference
from tededit.agent.base_build_pads import BUILD_PAD_STRUCTURE_CLEARANCE_WORLD, PadGround
from tededit.agent import gc_gameplay
from tededit.agent.gc_gameplay import GcPlacement, build_gameplay, plan_gc_gameplay
from tededit.agent.gc_layout import GcArrangementProfile, GcKindPlacement
from tededit.agent.gc_skeleton import CAMPAIGN_MARKER_OWNER, GcSkeleton
from tededit.agent.map_layers import LayerAttempt
from tededit.agent.registry import AgentContext
from tededit.document import MapDocument
from tededit.agent.authoring.sites import Point
from tededit.templates import TemplateProvider, XmlCatalogue

SEED = 104
MAP_SIDE_VERTICES = 81
BOUNDS_WORLD = ((0., 0.), (1600., 1600.))
BASE_WORLD = (1200., 800.)
ENTRY_WORLD = (200., 800.)
BASE_RADIUS_WORLD = 240.
ANCHORS_WORLD = ((400., 800.), (600., 800.), (800., 800.))
CAPS = gameplay.REINFORCEMENT_CAP_TYPES[::-1]
REQUESTED_SLOTS = 3
POOL_GARRISONS = 2
BLOCKED_COLUMN = 28
WATER_HEIGHT_WORLD = 0.
WATER_PATCH_ROWS = slice(38, 43)
WATER_PATCH_COLUMNS = slice(25, 29)
# Five clear cells from the base site: the skeleton marker holds the first, so two slots fit and the rest fall short.
CRAMPED_CLEAR_CELL_COUNT = 5
# Each structure kind in the cramped test draws this many, more than its three clear cells can space out.
CRAMPED_POOL_COUNT = 3
STRUCTURE_SLOT_KINDS = ("base_shield", "power_generator", "in_base_special", "turbolaser", "out_base_special")
# Shipped yards hold up to three defender positions; the skeleton's base marker is the first.
POOL_DEFENDER_POSITIONS = 3
PLACEMENT_PAIR_SIZE = 2
REACHABLE_SNAP_WORLD = (540., 740.)
MARKER_POCKET_TARGET_WORLD = (1000., 800.)
POCKET_HALF_WIDTH_CELLS = 2
SEALED_POCKET_MAP_SIDE_VERTICES = 121
SEALED_POCKET_LATERAL_OFFSET_WORLD = 1300.
# The wall is farther from the anchor than the planner's entire local snap radius.
SEALED_POCKET_HALF_WIDTH_CELLS = 8
OPEN_ANCHOR_NEAR_FALLBACK_WORLD = (810., 1775.)
OPEN_REINFORCEMENT_ANCHORS_WORLD = ((400.5, 860.5), (600.5, 720.5), (800.5, 900.5))
IMPASSABLE_CODE = 0x100
MAP_PATH = "DATA/MAPS/_LAND_PLANET_TATOOINE_01.TED"


@pytest.fixture
def document() -> MapDocument:
    return gameplay_map(size=MAP_SIDE_VERTICES, bounds=BOUNDS_WORLD)


@pytest.fixture
def skeleton() -> GcSkeleton:
    return GcSkeleton(BASE_WORLD, BASE_RADIUS_WORLD, ENTRY_WORLD, ANCHORS_WORLD)


@pytest.fixture
def profile() -> GcArrangementProfile:
    kinds: dict[str, GcKindPlacement] = {
        "base_shield": GcKindPlacement((1,), (0.25,), (0.,), (), ()),
        "power_generator": GcKindPlacement((1,), (0.5,), (90.,), (), ()),
        "in_base_special": GcKindPlacement((1,), (0.6,), (150.,), (), ()),
        "turbolaser": GcKindPlacement((1,), (1.25,), (-45.,), (), ()),
        "out_base_special": GcKindPlacement((1,), (1.3,), (90.,), (), ()),
        "garrison": GcKindPlacement((POOL_GARRISONS,), (0.8, 1.1), (-160., -110.), (), ()),
        "bunker": GcKindPlacement((1,), (), (), (0.5,), (0.15,)),
    }
    return GcArrangementProfile(kinds, CAPS, "Tatooine", ())


def test_counts_follow_the_brief_then_the_pool(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    unmeasurable: GcKindPlacement = GcKindPlacement((POOL_DEFENDER_POSITIONS,), (), (), (), ())
    profile = replace(profile, kinds={**profile.kinds, "defender_position": unmeasurable})
    placements, notes = plan_gc_gameplay(document, skeleton, profile, {"building_slots": REQUESTED_SLOTS}, SEED)
    kinds: list[str] = [placement.kind for placement in placements]
    assert kinds.count("in_base_special") == REQUESTED_SLOTS
    assert kinds.count("garrison") == POOL_GARRISONS
    assert "defender_position" not in kinds
    assert len(notes) == 1
    assert notes == (f"placed 0 of {POOL_DEFENDER_POSITIONS - 1} defender position: no measured positions "
                     "for the rest",)
    assert not document.objects


def test_structure_slots_have_headings_and_turbolasers_face_the_entry(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    placements, _ = plan_gc_gameplay(document, skeleton, profile, {}, SEED)
    slots: list[GcPlacement] = [placement for placement in placements if placement.kind in STRUCTURE_SLOT_KINDS]
    assert [slot.kind for slot in slots] == list(STRUCTURE_SLOT_KINDS)
    for slot in slots:
        expected_deg: float = (sites.bearing_degrees(slot.position, skeleton.entry) if slot.kind == "turbolaser"
                               else sites.bearing_degrees(skeleton.base_site, slot.position))
        assert slot.heading_deg == pytest.approx(expected_deg)


def test_reinforcement_caps_follow_cap_order_inward(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    placements, _ = plan_gc_gameplay(document, skeleton, profile, {}, SEED)
    chain: list[GcPlacement] = [placement for placement in placements if placement.kind == "reinforcement_point"]
    assert [placement.type_name for placement in chain] == list(CAPS[:len(ANCHORS_WORLD)])
    assert [placement.position for placement in chain] == list(ANCHORS_WORLD)


def test_reinforcement_anchor_in_sealed_pocket_slides_toward_axis(
    skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    axis_x, axis_y = ANCHORS_WORLD[-1]
    anchor: Point = (axis_x, axis_y + SEALED_POCKET_LATERAL_OFFSET_WORLD)
    target_column, target_row = (round(coordinate / shaping.CELL) for coordinate in anchor)
    left, right = target_column - SEALED_POCKET_HALF_WIDTH_CELLS, target_column + SEALED_POCKET_HALF_WIDTH_CELLS
    bottom, top = target_row - SEALED_POCKET_HALF_WIDTH_CELLS, target_row + SEALED_POCKET_HALF_WIDTH_CELLS
    side_world: float = (SEALED_POCKET_MAP_SIDE_VERTICES - 1) * shaping.CELL
    shape: tuple[int, int] = (SEALED_POCKET_MAP_SIDE_VERTICES, SEALED_POCKET_MAP_SIDE_VERTICES)
    codes: np.ndarray = np.full(shape, slope_rule.CLEAR)
    codes[[bottom, top], left:right + 1] = IMPASSABLE_CODE
    codes[bottom:top + 1, [left, right]] = IMPASSABLE_CODE
    document: MapDocument = gameplay_map(size=shape[0], bounds=((0., 0.), (side_world, side_world)), codes=codes)
    # The later open anchor is close enough to the first fallback target to compete for space.
    open_anchors: tuple[Point, ...] = (*ANCHORS_WORLD[:-1], OPEN_ANCHOR_NEAR_FALLBACK_WORLD)
    skeleton = replace(skeleton, reinforcement_anchors=(*open_anchors[:-1], anchor, open_anchors[-1]))
    requested_count: int = len(skeleton.reinforcement_anchors)

    placements, notes = plan_gc_gameplay(
        document, skeleton, replace(profile, kinds={}), {"reinforcement_points": requested_count}, SEED,
    )

    assert len(placements) == requested_count
    assert not notes
    placed_positions: set[Point] = {placement.position for placement in placements}
    assert placed_positions.issuperset(open_anchors)
    [moved_position] = placed_positions.difference(open_anchors)
    assert axis_y < moved_position[1] < anchor[1]
    ground: PadGround = PadGround.for_points(document, ())
    entry_ground: PadGround = gc_gameplay._restrict_to_entry_ground(document, ground, skeleton.entry)
    assert entry_ground.can_stand_clear_of_structures(moved_position)


def test_reachable_reinforcement_anchors_do_not_move(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    skeleton = replace(skeleton, reinforcement_anchors=OPEN_REINFORCEMENT_ANCHORS_WORLD)

    placements, notes = plan_gc_gameplay(document, skeleton, replace(profile, kinds={}), {}, SEED)

    assert tuple(placement.position for placement in placements) == OPEN_REINFORCEMENT_ANCHORS_WORLD
    assert not notes


def test_cramped_base_places_what_fits_and_notes_shortfall(
    skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    base_column: int = round(BASE_WORLD[0] / shaping.CELL)
    base_row: int = round(BASE_WORLD[1] / shaping.CELL)
    codes: np.ndarray = np.full((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), slope_rule.STEEP)
    codes[base_row, base_column:base_column + CRAMPED_CLEAR_CELL_COUNT] = slope_rule.CLEAR
    cramped: MapDocument = gameplay_map(size=MAP_SIDE_VERTICES, bounds=BOUNDS_WORLD, codes=codes)
    skeleton = replace(skeleton, reinforcement_anchors=())
    profile = replace(profile, kinds={kind: GcKindPlacement((CRAMPED_POOL_COUNT,), (0.,), (0.,), (), ())
                                     for kind in ("base_shield", "power_generator")})
    placements, notes = plan_gc_gameplay(cramped, skeleton, profile, {}, SEED)
    assert 1 < len(placements) < CRAMPED_POOL_COUNT * len(profile.kinds)
    placed_counts: dict[str, int] = {}
    for placement in placements:
        placed_counts[placement.kind] = placed_counts.get(placement.kind, 0) + 1
    assert notes == tuple(
        f"placed {placed_counts.get(kind, 0)} of {CRAMPED_POOL_COUNT} {kind.replace('_', ' ')}: "
        "no standable ground for the rest" for kind in profile.kinds
    )
    for first, second in combinations(placements, r=PLACEMENT_PAIR_SIZE):
        assert math.dist(first.position, second.position) >= BUILD_PAD_STRUCTURE_CLEARANCE_WORLD


def test_ground_at_water_table_is_standable(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: WATER_HEIGHT_WORLD)
    requested_reinforcements: int = len(skeleton.reinforcement_anchors)
    requested_bunkers: int = 1
    placements, notes = plan_gc_gameplay(
        document, skeleton, replace(profile, kinds={"bunker": profile.kinds["bunker"]}),
        {"reinforcement_points": requested_reinforcements, "bunkers": requested_bunkers}, SEED,
    )
    kinds: list[str] = [placement.kind for placement in placements]
    ground: PadGround = PadGround.for_points(document, ())
    entry_ground: PadGround = gc_gameplay._restrict_to_entry_ground(document, ground, skeleton.entry)

    assert kinds.count("reinforcement_point") == requested_reinforcements
    assert kinds.count("bunker") == requested_bunkers
    assert not notes
    np.testing.assert_array_equal(entry_ground.passability, document.passability)


def test_anchor_in_water_moves_to_reachable_ground(
    skeleton: GcSkeleton, profile: GcArrangementProfile, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The closer dry ground east of the water belongs to a component cut off by the impassable column.
    codes: np.ndarray = np.full((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), slope_rule.CLEAR)
    codes[:, BLOCKED_COLUMN] = slope_rule.STEEP
    heights: np.ndarray = np.ones_like(codes)
    heights[WATER_PATCH_ROWS, WATER_PATCH_COLUMNS] = -1
    document: MapDocument = gameplay_map(size=MAP_SIDE_VERTICES, bounds=BOUNDS_WORLD, codes=codes, heights=heights)
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: WATER_HEIGHT_WORLD)
    anchor: Point = (540., 800.)
    skeleton = replace(skeleton, reinforcement_anchors=(anchor,))
    placements, notes = plan_gc_gameplay(document, skeleton, replace(profile, kinds={}), {}, SEED)
    assert not notes
    assert len(placements) == 1
    assert placements[0].position == REACHABLE_SNAP_WORLD


@pytest.mark.parametrize("kind", ("defender_position", "bunker"))
def test_marker_in_walled_pocket_moves_to_entry_ground(
    kind: str, skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    target_column, target_row = (round(coordinate / shaping.CELL) for coordinate in MARKER_POCKET_TARGET_WORLD)
    left, right = target_column - POCKET_HALF_WIDTH_CELLS, target_column + POCKET_HALF_WIDTH_CELLS
    bottom, top = target_row - POCKET_HALF_WIDTH_CELLS, target_row + POCKET_HALF_WIDTH_CELLS
    codes: np.ndarray = np.full((MAP_SIDE_VERTICES, MAP_SIDE_VERTICES), slope_rule.CLEAR)
    codes[[bottom, top], left:right + 1] = IMPASSABLE_CODE
    codes[bottom:top + 1, [left, right]] = IMPASSABLE_CODE
    document: MapDocument = gameplay_map(size=MAP_SIDE_VERTICES, bounds=BOUNDS_WORLD, codes=codes)
    radius_ratio: float = math.dist(BASE_WORLD, MARKER_POCKET_TARGET_WORLD) / BASE_RADIUS_WORLD
    progress_ratio: float = (MARKER_POCKET_TARGET_WORLD[0] - ENTRY_WORLD[0]) / (BASE_WORLD[0] - ENTRY_WORLD[0])
    measured: GcKindPlacement = GcKindPlacement(
        (PLACEMENT_PAIR_SIZE if kind == "defender_position" else 1,), (radius_ratio,), (0.,), (progress_ratio,), (0.,),
    )
    placements, notes = plan_gc_gameplay(document, replace(skeleton, reinforcement_anchors=()),
                                         replace(profile, kinds={kind: measured}), {}, SEED)
    assert not notes
    [marker] = placements
    column, row = (round(coordinate / shaping.CELL) for coordinate in marker.position)
    assert not (left <= column <= right and bottom <= row <= top)


def _resolve_gameplay_brief(
    game: headless.Game, monkeypatch: pytest.MonkeyPatch, counts: dict[str, int],
) -> map_brief.ResolvedBrief:
    points: tuple[tuple[str, Point], ...] = (
        (gameplay.ENTRY_NAME, (0.125, 0.5)),
        (gameplay.GC_MARKER_TYPES["in_base_special"], (0.7, 0.5)),
        (gameplay.GC_MARKER_TYPES["in_base_special"], (0.8, 0.5)),
        (gameplay.GC_MARKER_TYPES["bunker"], (0.5, 0.65)),
    )
    rows: list[census.CensusRow] = [{
        "map": MAP_PATH,
        "size_world_units": [BOUNDS_WORLD[1][0], BOUNDS_WORLD[1][1]],
        "layout_points": [{"type": name.casefold(), "position_ratio": list(position)} for name, position in points],
    }]
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: rows)
    monkeypatch.setattr(map_brief, "read_pool_rows", lambda _game, _role: rows)
    monkeypatch.setattr(census, "build_census", lambda *_args, **_options: census.CensusBuild(rows=rows, skipped=()))
    return map_brief.resolve_brief(game, map_brief.parse_brief({
        "map_type": "gc_land", "planet": "Tatooine", "seed": SEED, "gameplay": counts,
    }))


def test_zero_count_kind_is_not_placed_or_gated(
    document: MapDocument, skeleton: GcSkeleton, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game: headless.Game = Mock(spec=headless.Game)
    resolved: map_brief.ResolvedBrief = _resolve_gameplay_brief(
        game, monkeypatch, {"building_slots": 0, "bunkers": 0, "reinforcement_points": 0},
    )
    context: AgentContext = AgentContext(document, game, Mock())
    attempt: LayerAttempt = build_gameplay(context, resolved, skeleton, SEED)
    assert not attempt.gates
    assert not attempt.notes
    assert not document.objects


def test_brief_override_count_is_gated_against_the_request(
    document: MapDocument, skeleton: GcSkeleton, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game: headless.Game = Mock(spec=headless.Game)
    resolved: map_brief.ResolvedBrief = _resolve_gameplay_brief(
        game, monkeypatch, {"building_slots": REQUESTED_SLOTS, "bunkers": 0},
    )
    provider: TemplateProvider = provider_for(document, xml=False)
    type_name: str = gameplay.GC_MARKER_TYPES["in_base_special"]
    marker_xml: bytes = (
        f"<GameObjectFiles><Marker Name='{type_name}'><Behavior>MARKER</Behavior></Marker></GameObjectFiles>"
    ).encode()
    definitions: XmlCatalogue = catalogue(marker_xml)
    provider.xml = replace(definitions, offered={"land": definitions.names, "space": ()})
    context: AgentContext = AgentContext(document, game, provider)
    attempt: LayerAttempt = build_gameplay(context, resolved, replace(skeleton, reinforcement_anchors=()), SEED)
    assert not any(gate.metric.endswith("_count") for gate in attempt.gates)
    assert len(document.objects) == REQUESTED_SLOTS
    assert all(marker.owner == CAMPAIGN_MARKER_OWNER for marker in document.objects)


def test_skeleton_base_marker_is_the_first_defender_position(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    defenders: GcKindPlacement = GcKindPlacement((POOL_DEFENDER_POSITIONS,), (0.5, 0.7), (60., -60.), (), ())
    profile = replace(profile, kinds={**profile.kinds, "defender_position": defenders})
    placements, _ = plan_gc_gameplay(document, skeleton, profile, {}, SEED)
    placed: list[GcPlacement] = [placement for placement in placements if placement.kind == "defender_position"]
    assert len(placed) == POOL_DEFENDER_POSITIONS - 1
    assert all(math.dist(marker.position, BASE_WORLD) >= BUILD_PAD_STRUCTURE_CLEARANCE_WORLD for marker in placed)


def test_pool_count_short_but_in_range_is_not_gated(
    document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile,
) -> None:
    garrison: GcPlacement = GcPlacement("garrison", gameplay.GC_MARKER_TYPES["garrison"], BASE_WORLD, None)
    plan = gc_gameplay._GameplayPlan((garrison,), (), {"garrison": POOL_GARRISONS})
    profile = replace(profile, kinds={"garrison": GcKindPlacement((1, POOL_GARRISONS), (0.8,), (0.,), (), ())})
    geometry = gc_gameplay._read_geometry(document, skeleton)
    gates = gc_gameplay._measure_failures(document, geometry, profile, {}, plan)
    assert not any(gate.metric.startswith("garrison_count") for gate in gates)


def test_same_seed_same_plan(document: MapDocument, skeleton: GcSkeleton, profile: GcArrangementProfile) -> None:
    assert plan_gc_gameplay(document, skeleton, profile, {}, SEED) == plan_gc_gameplay(
        document, skeleton, replace(profile, kinds=dict(reversed(tuple(profile.kinds.items())))), {}, SEED,
    )


def test_layer_places_owner_three_markers(
    document: MapDocument, skeleton: GcSkeleton, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game: headless.Game = headless.load_game(configured_game_root())
    resolved: map_brief.ResolvedBrief = _resolve_gameplay_brief(game, monkeypatch, {})
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    build_gameplay(context, resolved, replace(skeleton, reinforcement_anchors=()), SEED)
    assert {context.provider.type_name(marker).casefold() for marker in document.objects} == {
        gameplay.GC_MARKER_TYPES[kind].casefold() for kind in ("in_base_special", "bunker")
    }
    assert all(marker.owner == CAMPAIGN_MARKER_OWNER for marker in document.objects)
