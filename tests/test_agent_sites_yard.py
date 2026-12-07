"""Core yard against the wall: a reference whose core is wider than the plate's
capped reach learns its structures' enclosure and wall distance, and its core types stand round the plate on pads
ranked toward that wall instead of the first fit on a random bearing. Synthetic siting ground, plus the shipped Hoth and
Endor references for the learned gate."""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from tededit import headless, masking, shaping, slope_map, slope_rule
from tededit.agent.authoring import district, sites
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import base_layout, playability, reference, tools_sites
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from test_agent_sites import stock_game as stock_game  # noqa: F401

SIDE_VERTICES = 161
SIDE_WORLD = (SIDE_VERTICES - 1) * shaping.CELL
BASE_WORLD: sites.Point = (1600.0, 1600.0)
PLATE_RADIUS_WORLD = 350.0
SEED = 5
BARRACKS = "BARRACKS"
EXIT_WIDTH_WORLD = 40.0
EXIT_REACH_WORLD = 400.0
# Hoth-like learned yard: a core radius past the plate's capped reach, structures in a walled yard.
YARD_CORE_RADIUS_WORLD = 631.0
YARD_CORE_DISTANCE_WORLD = 480.0
YARD_ENCLOSURE_RATIO = 0.65
YARD_WALL_DISTANCE_WORLD = 120.0
# A cliff wall of relief backing on one side only, just beyond the pads of the yard's farthest sites.
WALL_BEARING_DEGREES = 90.0
WALL_HALF_WIDTH_DEGREES = 50.0
WALL_INNER_WORLD = 820.0
WALL_OUTER_WORLD = 1020.0
WALL_HEIGHT_WORLD = 200.0
# A yard site against the wall stands within this bearing of it; the far side stands about half a turn away.
WALL_SIDE_TOLERANCE_DEGREES = 60.0
ENCLOSED_RING_INNER_WORLD = 200.0
ENCLOSED_RING_OUTER_WORLD = 300.0
# A straight wall this far east of the centre meets the bearings within acos(offset / reach) of east; the sampled
# bearings and vertex rounding may count one more or fewer on each side.
HALF_PLANE_OFFSET_WORLD = 100.0
BEARING_SHARE_TOLERANCE_RATIO = 2 / base_layout.YARD_ENCLOSURE_BEARING_COUNT
HALF_TURN_DEGREES = sites.FULL_TURN_DEGREES / 2
SHIPPED_SIDE_WORLD = 6000.0
# Shipped Hoth's structures: median enclosure 0.65 (the bases report's 0.68 and 0.51 per base); an earlier run stood at 0.31.
HOTH_MIN_ENCLOSURE_RATIO = 0.5


def _distances_world(centre: sites.Point) -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    return np.hypot(columns * shaping.CELL - centre[0], rows * shaping.CELL - centre[1])


def _measure_offsets_degrees(bearing_degrees: float, target_degrees: float) -> float:
    return abs((bearing_degrees - target_degrees + HALF_TURN_DEGREES) % sites.FULL_TURN_DEGREES - HALF_TURN_DEGREES)


def _wall_backing() -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    bearings_degrees: np.ndarray = np.degrees(np.arctan2(rows * shaping.CELL - BASE_WORLD[1],
                                                         columns * shaping.CELL - BASE_WORLD[0]))
    offsets_degrees: np.ndarray = np.abs((bearings_degrees - WALL_BEARING_DEGREES + HALF_TURN_DEGREES)
                                         % sites.FULL_TURN_DEGREES - HALF_TURN_DEGREES)
    distances_world: np.ndarray = _distances_world(BASE_WORLD)
    return ((distances_world >= WALL_INNER_WORLD) & (distances_world <= WALL_OUTER_WORLD)
            & (offsets_degrees <= WALL_HALF_WIDTH_DEGREES))


def _yard_ground(backing: np.ndarray) -> base_layout.SitingGround:
    heights_world: np.ndarray = np.where(backing, WALL_HEIGHT_WORLD, 0.0)
    plate_outline: tuple[sites.Point, ...] = sites.plan_clearing_outline(BASE_WORLD, PLATE_RADIUS_WORLD, SEED)
    crossable: np.ndarray = (slope_rule.slope_plane_world(heights_world) <= slope_map.threshold_degrees()) & ~backing
    pad_ground: np.ndarray = np.ones(backing.shape, dtype=bool)
    return base_layout.SitingGround(
        backing=backing, levelable_ground=pad_ground & ~backing, pad_ground=pad_ground, heights_world=heights_world,
        plate_outline=plate_outline, plate_area=masking.polygon_plane(plate_outline, backing.shape),
        bounds=(0.0, 0.0, SIDE_WORLD, SIDE_WORLD), other_bases=(), keep_outs=(), exits=(),
        exit_width_world=EXIT_WIDTH_WORLD, exit_reach_world=EXIT_REACH_WORLD, approach_crossable=crossable,
        ring_open_share_ratio=float(np.mean(playability.sample_base_approach_ring(crossable, BASE_WORLD))),
        pad_seed=SEED, yard_reach_world=YARD_CORE_RADIUS_WORLD * sites.PLATE_MAX_REACH_RATIO)


def _yard_profile() -> base_layout.BaseLayoutProfile:
    return base_layout.BaseLayoutProfile(
        "yard", YARD_CORE_RADIUS_WORLD, (YARD_CORE_DISTANCE_WORLD,), (), (BARRACKS,), frozenset({BARRACKS}),
        structure_enclosures_ratio=(YARD_ENCLOSURE_RATIO,), structure_wall_distances_world=(YARD_WALL_DISTANCE_WORLD,))


def test_enclosure_counts_the_walled_bearings() -> None:
    distances_world: np.ndarray = _distances_world(BASE_WORLD)
    ring: np.ndarray = (distances_world >= ENCLOSED_RING_INNER_WORLD) & (distances_world <= ENCLOSED_RING_OUTER_WORLD)
    assert base_layout.measure_enclosure_ratio(ring, BASE_WORLD) == 1.0
    assert base_layout.measure_enclosure_ratio(np.zeros_like(ring), BASE_WORLD) == 0.0
    east: np.ndarray = np.indices(ring.shape)[1] * shaping.CELL > BASE_WORLD[0] + HALF_PLANE_OFFSET_WORLD
    met_half_angle_degrees: float = math.degrees(math.acos(HALF_PLANE_OFFSET_WORLD
                                                           / base_layout.YARD_ENCLOSURE_REACH_WORLD))
    assert base_layout.measure_enclosure_ratio(east, BASE_WORLD) == pytest.approx(
        2 * met_half_angle_degrees / sites.FULL_TURN_DEGREES, abs=BEARING_SHARE_TOLERANCE_RATIO)


def test_yard_site_lines_the_wall() -> None:
    ground: base_layout.SitingGround = _yard_ground(_wall_backing())
    profile: base_layout.BaseLayoutProfile = _yard_profile()
    yard: base_layout.YardWall = base_layout.read_yard_wall(profile, ground)
    site: base_layout.TeamStructure | None = base_layout._try_yard_site(
        BARRACKS, YARD_CORE_DISTANCE_WORLD, ground, yard, BASE_WORLD, [], random.Random(SEED))
    assert site is not None and site.track is not None
    bearing_degrees: float = sites.bearing_degrees(BASE_WORLD, site.position)
    assert _measure_offsets_degrees(bearing_degrees, WALL_BEARING_DEGREES) <= WALL_SIDE_TOLERANCE_DEGREES
    distance_world: float = float(np.hypot(site.position[0] - BASE_WORLD[0], site.position[1] - BASE_WORLD[1]))
    assert distance_world <= ground.yard_reach_world
    pad: np.ndarray = masking.polygon_plane(base_layout._plan_pad_outline(site, ground), ground.backing.shape)
    assert not (pad & ground.plate_area).any()


def test_yard_base_sites_every_core_type_round_the_plate() -> None:
    ground: base_layout.SitingGround = _yard_ground(_wall_backing())
    profile: base_layout.BaseLayoutProfile = _yard_profile()
    planned: tuple[base_layout.TeamStructure, ...]
    unplaced: tuple[str, ...]
    planned, unplaced = base_layout.plan_team_structures(profile, BASE_WORLD, (), ground, SEED)
    assert unplaced == ()
    [barracks] = planned
    assert not all(district.contains_point(ground.plate_outline, corner) for corner in barracks.footprint)
    assert _measure_offsets_degrees(sites.bearing_degrees(BASE_WORLD, barracks.position),
                                    WALL_BEARING_DEGREES) <= WALL_SIDE_TOLERANCE_DEGREES


def test_only_a_core_wider_than_the_plate_reach_makes_a_yard(stock_game: headless.Game) -> None:  # noqa: F811
    """Shipped Hoth's core (631) passes a default plate's capped reach and its structures stand walled in; Endor's
    (182) fits under the plate and keeps today's siting. The shipped cohort learns no enclosures, so it has no yard."""
    stock: headless.Game = reference.stock_context(stock_game)
    reach_by_planet: dict[str, float | None] = {}
    for planet in ("Hoth", "Endor"):
        found: tuple[str, MapDocument] | None = open_planet_reference(
            stock_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
        assert found is not None
        profile: base_layout.BaseLayoutProfile = base_layout.measure_base_layout(
            found[0], found[1], headless.provider_for(found[1], stock))
        assert len(profile.structure_enclosures_ratio) == len(profile.structure_wall_distances_world) > 0
        reach_by_planet[planet] = base_layout.measure_yard_reach_world(profile, tools_sites.DEFAULT_BASE_RADIUS_WORLD)
        if planet == "Hoth":
            assert np.median(profile.structure_enclosures_ratio) > HOTH_MIN_ENCLOSURE_RATIO
    assert reach_by_planet["Hoth"] is not None and reach_by_planet["Endor"] is None
    assert base_layout.measure_yard_reach_world(base_layout.read_shipped_layout(),
                                                tools_sites.DEFAULT_BASE_RADIUS_WORLD) is None
