# Exercise GC skeleton planning and relief reservations with synthetic maps.
"""Use in-memory campaign rows and marker definitions without loading a game install."""

from __future__ import annotations

from dataclasses import replace
import math
from unittest.mock import Mock

import numpy as np
import pytest

from gameplay_helpers import catalogue, gameplay_map, provider_for, record
from tededit import headless, shaping
from tededit.agent.authoring import relief_generator
from tededit.agent import AgentContext, base_backing, census, map_brief
from tededit.agent.gc_skeleton import (
    GcLayoutProfile,
    GcMapLayout,
    GcSkeleton,
    measure_gc_layout,
    place_skeleton_markers,
    plan_brief_skeleton,
    plan_gc_skeleton,
)
from tededit.agent.layer_profiles import ROLE_CAMPAIGN, read_document_role
from tededit.agent.tools_relief import shape_reference_relief
from tededit.document import MapDocument
from tededit.agent.authoring.sites import Point
from tededit.templates import TemplateProvider, XmlCatalogue
from test_agent_compare_census import make_row

MAP_SIDE_VERTICES = 81
MAP_SIDE_WORLD = (MAP_SIDE_VERTICES - 1) * shaping.CELL
MAP_BOUNDS_WORLD = ((0.0, 0.0), (MAP_SIDE_WORLD, MAP_SIDE_WORLD))
PLAYABLE_BOUNDS_WORLD = ((80.0, 160.0), (MAP_SIDE_WORLD - 160.0, MAP_SIDE_WORLD - 320.0))
ENTRY_NAME = "Attacker Entry Position"
DEFENDER_NAME = "Defending Forces Position"
CAMPAIGN_OWNER = 3
ANCHOR_COUNT = 4
SEED = 37
SEED_COUNT = 12
POSITION_TOLERANCE_WORLD = 0.001
ENTRY_TO_BASE_RANGE_RATIO = (0.52, 0.68)
BASE_TO_EDGE_RANGE_RATIO = (0.12, 0.18)
BASE_RADIUS_RANGE_RATIO = (0.04, 0.08)
ANCHOR_PROGRESS_RANGE_RATIO = (0.25, 0.75)
ANCHOR_OFFSET_RANGE_RATIO = (-0.06, 0.04)


@pytest.fixture
def layout_rows() -> list[census.CensusRow]:
    rows: list[census.CensusRow] = []
    for map_number, (base_ratio, distance_ratio, radius_ratio) in enumerate(zip(
        BASE_TO_EDGE_RANGE_RATIO, ENTRY_TO_BASE_RANGE_RATIO, BASE_RADIUS_RANGE_RATIO, strict=True,
    )):
        entry_ratio: float = base_ratio + distance_ratio
        points: list[census.LayoutPoint] = [
            {"family": "marker", "type": ENTRY_NAME.lower(), "position_ratio": [entry_ratio, 0.5]},
            {"family": "marker", "type": DEFENDER_NAME.lower(), "position_ratio": [0.5, 0.1]},
            {"family": "marker", "type": "in base special structure position",
             "position_ratio": [base_ratio, 0.5 + radius_ratio]},
            {"family": "marker", "type": "turbolaser structure position",
             "position_ratio": [base_ratio, 0.5 - radius_ratio]},
        ]
        for progress_ratio, offset_ratio in zip(ANCHOR_PROGRESS_RANGE_RATIO, ANCHOR_OFFSET_RANGE_RATIO, strict=True):
            points.append({"family": "marker", "type": "reinforcement_point_plus2_cap",
                           "position_ratio": [entry_ratio - distance_ratio * progress_ratio, 0.5 - offset_ratio]})
        rows.append(make_row(map=f"_LAND_PLANET_TATOOINE_{map_number:02d}.TED", planet=None, role=ROLE_CAMPAIGN,
                             layout_points=points))
    return rows


@pytest.fixture
def document() -> MapDocument:
    return gameplay_map(size=MAP_SIDE_VERTICES, bounds=MAP_BOUNDS_WORLD)


def test_profile_measures_entry_base_distance(layout_rows: list[census.CensusRow]) -> None:
    profile: GcLayoutProfile = measure_gc_layout(layout_rows)
    assert tuple(layout.entry_to_base_ratio for layout in profile.layouts) == pytest.approx(ENTRY_TO_BASE_RANGE_RATIO)
    assert tuple(layout.base_to_edge_ratio for layout in profile.layouts) == pytest.approx(BASE_TO_EDGE_RANGE_RATIO)
    assert tuple(layout.base_radius_ratio for layout in profile.layouts) == pytest.approx(BASE_RADIUS_RANGE_RATIO)
    for layout in profile.layouts:
        assert layout.reinforcement_progress_ratios == pytest.approx(ANCHOR_PROGRESS_RANGE_RATIO)
        assert layout.reinforcement_offset_ratios == pytest.approx(ANCHOR_OFFSET_RANGE_RATIO)


def test_profile_uses_campaign_playable_inset(layout_rows: list[census.CensusRow]) -> None:
    (left, bottom), (right, top) = PLAYABLE_BOUNDS_WORLD
    inset: census.PlayableInsetRow = {
        "min_x": left, "min_y": bottom, "max_x": MAP_SIDE_WORLD - right, "max_y": MAP_SIDE_WORLD - top,
    }
    for row in layout_rows:
        row["playable_inset_world"] = inset
        row["size_world_units"] = [MAP_SIDE_WORLD, MAP_SIDE_WORLD]
    profile: GcLayoutProfile = measure_gc_layout(layout_rows)
    playable_side_world: float = top - bottom
    scale: float = MAP_SIDE_WORLD / playable_side_world
    assert tuple(layout.entry_to_base_ratio for layout in profile.layouts) == pytest.approx(
        tuple(ratio * scale for ratio in ENTRY_TO_BASE_RANGE_RATIO))
    assert tuple(layout.base_to_edge_ratio for layout in profile.layouts) == pytest.approx(
        tuple(ratio * scale - left / playable_side_world for ratio in BASE_TO_EDGE_RANGE_RATIO))
    assert tuple(layout.base_radius_ratio for layout in profile.layouts) == pytest.approx(
        tuple(ratio * scale for ratio in BASE_RADIUS_RANGE_RATIO))
    for layout in profile.layouts:
        assert layout.reinforcement_progress_ratios == pytest.approx(ANCHOR_PROGRESS_RANGE_RATIO)
        assert layout.reinforcement_offset_ratios == pytest.approx(
            tuple(ratio * scale for ratio in ANCHOR_OFFSET_RANGE_RATIO))


def test_skeleton_within_pool_range_and_inside_bounds(document: MapDocument,
                                                     layout_rows: list[census.CensusRow]) -> None:
    profile: GcLayoutProfile = measure_gc_layout(layout_rows)
    for seed in range(SEED_COUNT):
        skeleton: GcSkeleton = plan_gc_skeleton(document, profile, ANCHOR_COUNT, seed)
        distance_ratio: float = math.dist(skeleton.entry, skeleton.base_site) / MAP_SIDE_WORLD
        margin_world: float = min(*skeleton.base_site, *(MAP_SIDE_WORLD - axis for axis in skeleton.base_site))
        margin_ratio: float = margin_world / MAP_SIDE_WORLD
        assert ENTRY_TO_BASE_RANGE_RATIO[0] <= distance_ratio <= ENTRY_TO_BASE_RANGE_RATIO[-1]
        assert BASE_TO_EDGE_RANGE_RATIO[0] <= margin_ratio <= BASE_TO_EDGE_RANGE_RATIO[-1]
        assert BASE_RADIUS_RANGE_RATIO[0] <= skeleton.base_radius_world / MAP_SIDE_WORLD <= BASE_RADIUS_RANGE_RATIO[-1]
        for point in (skeleton.entry, *skeleton.reinforcement_anchors):
            assert all(-POSITION_TOLERANCE_WORLD <= axis_world <= MAP_SIDE_WORLD + POSITION_TOLERANCE_WORLD
                       for axis_world in point)


def test_base_inset_allows_entry_near_edge_and_caps_yard_radius(
    document: MapDocument, layout_rows: list[census.CensusRow],
) -> None:
    profile: GcLayoutProfile = measure_gc_layout(layout_rows)
    layout: GcMapLayout = replace(profile.layouts[0], entry_to_base_ratio=0.95, base_to_edge_ratio=0.2,
                                  base_radius_ratio=0.25)
    skeleton: GcSkeleton = plan_gc_skeleton(document, GcLayoutProfile((layout,)), ANCHOR_COUNT, SEED)
    base_inset_world: float = min(*skeleton.base_site, *(MAP_SIDE_WORLD - axis for axis in skeleton.base_site))
    entry_inset_world: float = min(*skeleton.entry, *(MAP_SIDE_WORLD - axis for axis in skeleton.entry))
    assert 0 <= entry_inset_world < base_inset_world
    assert skeleton.base_radius_world == pytest.approx(base_inset_world)


def test_skeleton_points_and_base_margin_fit_inset_playable_bounds(layout_rows: list[census.CensusRow]) -> None:
    document: MapDocument = gameplay_map(size=MAP_SIDE_VERTICES, bounds=PLAYABLE_BOUNDS_WORLD)
    profile: GcLayoutProfile = measure_gc_layout(layout_rows)
    (left, bottom), (right, top) = PLAYABLE_BOUNDS_WORLD
    for seed in range(SEED_COUNT):
        skeleton: GcSkeleton = plan_gc_skeleton(document, profile, ANCHOR_COUNT, seed)
        for horizontal, vertical in (skeleton.base_site, skeleton.entry, *skeleton.reinforcement_anchors):
            assert left <= horizontal <= right and bottom <= vertical <= top
        base_x, base_y = skeleton.base_site
        margin_ratio: float = min(base_x - left, right - base_x, base_y - bottom, top - base_y) / (top - bottom)
        assert BASE_TO_EDGE_RANGE_RATIO[0] <= margin_ratio <= BASE_TO_EDGE_RANGE_RATIO[-1]


def test_reinforcement_anchors_lead_toward_the_base(document: MapDocument,
                                                   layout_rows: list[census.CensusRow]) -> None:
    skeleton: GcSkeleton = plan_gc_skeleton(document, measure_gc_layout(layout_rows), ANCHOR_COUNT, SEED)
    entry_world: np.ndarray = np.asarray(skeleton.entry)
    path_world: np.ndarray = np.asarray(skeleton.base_site) - entry_world
    path_length_world: float = float(np.linalg.norm(path_world))
    normal_world: np.ndarray = np.array((-path_world[1], path_world[0]))
    anchors_world: np.ndarray = np.asarray(skeleton.reinforcement_anchors) - entry_world
    progress_ratios: np.ndarray = (anchors_world @ path_world) / path_length_world ** 2
    offset_ratios: np.ndarray = (anchors_world @ normal_world) / (path_length_world * MAP_SIDE_WORLD)
    assert len(progress_ratios) == ANCHOR_COUNT
    assert np.all(np.diff(progress_ratios) > 0)
    assert np.all((ANCHOR_PROGRESS_RANGE_RATIO[0] <= progress_ratios) & (progress_ratios <= ANCHOR_PROGRESS_RANGE_RATIO[-1]))
    assert np.all((ANCHOR_OFFSET_RANGE_RATIO[0] <= offset_ratios) & (offset_ratios <= ANCHOR_OFFSET_RANGE_RATIO[-1]))


def test_same_seed_same_skeleton(document: MapDocument, layout_rows: list[census.CensusRow],
                                monkeypatch: pytest.MonkeyPatch) -> None:
    game: headless.Game = Mock(spec=headless.Game)
    monkeypatch.setattr(map_brief, "read_pool_rows", lambda _game, _role: layout_rows)
    monkeypatch.setattr(census, "build_census", lambda *_arguments, **_options: census.CensusBuild(
        rows=layout_rows, skipped=()))
    brief: map_brief.ResolvedBrief = map_brief.resolve_brief(game, map_brief.parse_brief({
        "map_type": "gc_land", "planet": "Tatooine", "seed": SEED, "gameplay": {"reinforcement_points": ANCHOR_COUNT},
    }))
    skeleton: GcSkeleton = plan_brief_skeleton(document, brief, layout_rows)
    assert skeleton == plan_brief_skeleton(document, brief, list(reversed(layout_rows)))
    skeleton_seed: int = map_brief.derive_seed(brief.brief.seed, "skeleton", 0)
    assert skeleton == plan_gc_skeleton(document, measure_gc_layout(layout_rows), ANCHOR_COUNT, skeleton_seed)
    changed_frame: map_brief.ResolvedBrief = replace(brief, layer_seeds={**brief.layer_seeds, "frame": SEED})
    assert skeleton == plan_brief_skeleton(document, changed_frame, layout_rows)


def test_relief_reserves_both_campaign_yards_and_backs_only_base(
    document: MapDocument, layout_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider: TemplateProvider = provider_for(document, xml=False)
    marker_xml: str = "".join(f"<Marker Name='{name}'><Behavior>MARKER</Behavior></Marker>"
                              for name in (ENTRY_NAME, DEFENDER_NAME))
    definitions: XmlCatalogue = catalogue(f"<GameObjectFiles>{marker_xml}</GameObjectFiles>".encode())
    provider.xml = replace(definitions, offered={"land": definitions.names, "space": ()})
    context: AgentContext = AgentContext(document, None, provider)
    skeleton: GcSkeleton = plan_gc_skeleton(document, measure_gc_layout(layout_rows), ANCHOR_COUNT, SEED)
    with document.agent_step("Place GC skeleton"):
        place_skeleton_markers(context, skeleton)
    assert read_document_role(document) == ROLE_CAMPAIGN
    assert [provider.type_name(marker).casefold() for marker in document.objects] == [
        ENTRY_NAME.casefold(), DEFENDER_NAME.casefold(),
    ]
    assert all(marker.owner == CAMPAIGN_OWNER for marker in document.objects)
    generation: Mock = Mock(side_effect=RuntimeError("relief plan captured"))
    monkeypatch.setattr(relief_generator, "generate_relief", generation)
    with pytest.raises(RuntimeError, match="relief plan captured"):
        shape_reference_relief(context, {"family": "arid", "seed": SEED})
    backing_sites: tuple[relief_generator.BaseSite, ...] = generation.call_args.kwargs["base_sites"]
    yards: tuple[relief_generator.BaseSite, ...] = generation.call_args.kwargs["yard_sites"]
    separators: tuple[relief_generator.BaseSeparators, ...] = generation.call_args.kwargs["separators"]
    assert backing_sites == (yards[0],)
    assert tuple(plan.site for plan in separators) == backing_sites
    assert separators[0].heaps
    assert [(yard.col_cell * shaping.CELL, yard.row_cell * shaping.CELL) for yard in yards] == [
        pytest.approx(point, abs=POSITION_TOLERANCE_WORLD) for point in (skeleton.base_site, skeleton.entry)
    ]
    away_from_entry_radians: float = math.atan2(skeleton.base_site[1] - skeleton.entry[1],
                                                skeleton.base_site[0] - skeleton.entry[0])
    assert backing_sites[0].back_bearing_radians == pytest.approx(away_from_entry_radians)
    region: np.ndarray = np.ones(document.heights.shape, dtype=bool)
    available: np.ndarray = relief_generator.exclude_base_yards(region, yards)
    for horizontal_world, vertical_world in (skeleton.base_site, skeleton.entry):
        assert not available[round(vertical_world / shaping.CELL), round(horizontal_world / shaping.CELL)]


def test_campaign_base_site_uses_structure_centroid() -> None:
    markers: tuple[tuple[str, Point], ...] = (
        (ENTRY_NAME, (1200, 1200)),
        (DEFENDER_NAME, (200, 1400)),
        (DEFENDER_NAME, (1300, 900)),
        (DEFENDER_NAME, (100, 800)),
        ("In Base Special Structure Position", (400, 440)),
        ("Turbolaser Structure Position", (450, 450)),
        ("Power Generator Structure Position", (510, 540)),
        ("Base Shield Structure Position", (530, 490)),
        ("In Base Special Structure Position", (560, 580)),
    )
    document: MapDocument = gameplay_map((record(idx, name, (*position, 0), owner=CAMPAIGN_OWNER)
                                          for idx, (name, position) in enumerate(markers, start=1)),
                                         size=MAP_SIDE_VERTICES, bounds=MAP_BOUNDS_WORLD)
    assert base_backing.read_team_markers(document, None) == (
        base_backing.TeamMarker(base_backing.CAMPAIGN_DEFENDER_TEAM, (490, 500)),
    )
