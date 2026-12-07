"""Factory siting by a gradeable track: an outbuilding's apron is judged on its pad as levelled, and its
site needs a track to the plate that can be graded under the climb limit, not a gentle route that exists already. Also
the siting rules: a pad levels a low heap skirt, a footprint may overhang the playable bounds as shipped ones do,
and a track is judged on the built heights. Synthetic siting ground only; no map document, game data or game launch."""
from __future__ import annotations

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from tededit import masking, shaping, slope_map, slope_rule
from tededit.agent.authoring import district, sites, structure_facing
from tededit.agent import base_layout, playability
from tededit.terrain import sample_heights

SIDE_VERTICES = 161
SIDE_WORLD = (SIDE_VERTICES - 1) * shaping.CELL
BASE_WORLD: sites.Point = (1600.0, 1600.0)
PLATE_RADIUS_WORLD = 350.0
SEED = 3
FACTORY = "HEAVY_VEHICLE_FACTORY"
EXIT_WIDTH_WORLD = 40.0
EXIT_REACH_WORLD = 400.0
# Ripples on the factory's pad: a 50-unit span (under the pad relief cap) whose flanks run far past the climb limit.
RIPPLE_AMPLITUDE_WORLD = 25.0
RIPPLE_WAVELENGTH_WORLD = 80.0
# A mesa beyond the plate on open flat ground, its edge a scarp far past the climb limit; a graded track climbs its rise
# in about 350 units of the 450 between the plate and the mesa. The factory's pad fits only on its top, which is wide
# enough for one bearing in every 10 degrees.
MESA_DISTANCE_WORLD = 1250.0
MESA_TOP_RADIUS_WORLD = 420.0
MESA_RISE_WORLD = 80.0
SCARP_RUN_WORLD = 30.0
# Pads may stand only on the mesa: off it, only a sector toward it out past its foot is levelable, too narrow for a
# pad but wide enough for the track.
OPEN_GROUND_RADIUS_WORLD = 900.0
OPEN_SECTOR_HALF_WIDTH_DEGREES = 15.0
FACTORY_DISTANCE_WORLD = MESA_DISTANCE_WORLD
# The pocket: relief backing in a belt over the approach ring, cut by three mouths.
BELT_INNER_WORLD = 480.0
BELT_OUTER_WORLD = 760.0
MOUTH_BEARINGS_DEGREES: tuple[float, ...] = (0.0, 120.0, 240.0)
MOUTH_HALF_WIDTH_DEGREES = 12.0
BELT_HEIGHT_WORLD = 300.0
# A heap's low skirt under half of a factory pad off the plate: it rises at this grade from the pad's centre line and
# stays within the pad's relief cap across the pad.
SKIRT_PAD_POSITION_WORLD: sites.Point = (2400.0, 1600.0)
SKIRT_RISE_PER_RUN_RATIO = 0.16
# A levelled heap cell inside the pad ends this close to the pad's level; the rough edge leaves a few cells short.
LEVELLED_SKIRT_MEDIAN_OFFSET_WORLD = 1.0
# Footprint overhangs past the playable bounds' west edge: one within the shipped limit, one past it.
SHIPPED_OVERHANG_WORLD = 50.0
EXCESS_OVERHANG_WORLD = 80.0
# A centre this far inside the bounds, its footprint wholly inside, still stands too near the edge.
SHALLOW_CENTRE_INSET_WORLD = 60.0
SMALL_STRUCTURE = "BUILDPADS_POSITION"
HALF_TURN_DEGREES = sites.FULL_TURN_DEGREES / 2


def _distances_world() -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    return np.hypot(columns * shaping.CELL - BASE_WORLD[0], rows * shaping.CELL - BASE_WORLD[1])


def _bearings_degrees() -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    return np.degrees(np.arctan2(rows * shaping.CELL - BASE_WORLD[1],
                                 columns * shaping.CELL - BASE_WORLD[0])) % sites.FULL_TURN_DEGREES


def _measure_offsets_degrees(bearings_degrees: np.ndarray, bearing_degrees: float) -> np.ndarray:
    return np.abs((bearings_degrees - bearing_degrees + HALF_TURN_DEGREES) % sites.FULL_TURN_DEGREES
                  - HALF_TURN_DEGREES)


def _measure_mesa_distances_world() -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    mesa_world: sites.Point = sites.point_at(BASE_WORLD, 0.0, MESA_DISTANCE_WORLD)
    return np.hypot(columns * shaping.CELL - mesa_world[0], rows * shaping.CELL - mesa_world[1])


def _mesa_heights_world() -> np.ndarray:
    fall_ratio: np.ndarray = np.clip((_measure_mesa_distances_world() - MESA_TOP_RADIUS_WORLD) / SCARP_RUN_WORLD,
                                     0.0, 1.0)
    return (1.0 - fall_ratio) * MESA_RISE_WORLD


def _mesa_levelable_ground() -> np.ndarray:
    is_on_mesa: np.ndarray = _measure_mesa_distances_world() <= MESA_TOP_RADIUS_WORLD + SCARP_RUN_WORLD
    is_in_sector: np.ndarray = ((_distances_world() < OPEN_GROUND_RADIUS_WORLD)
                                & (_measure_offsets_degrees(_bearings_degrees(), 0.0) <= OPEN_SECTOR_HALF_WIDTH_DEGREES))
    return is_on_mesa | is_in_sector


def _siting_ground(heights_world: np.ndarray, backing: np.ndarray,
                   levelable_ground: np.ndarray | None = None) -> base_layout.SitingGround:
    plate_outline: tuple[sites.Point, ...] = sites.plan_clearing_outline(BASE_WORLD, PLATE_RADIUS_WORLD, SEED)
    crossable: np.ndarray = (slope_rule.slope_plane_world(heights_world) <= slope_map.threshold_degrees()) & ~backing
    ring_open_share_ratio: float = float(np.mean(playability.sample_base_approach_ring(crossable, BASE_WORLD)))
    pad_ground: np.ndarray = np.ones(backing.shape, dtype=bool) if levelable_ground is None else levelable_ground
    return base_layout.SitingGround(
        backing=backing, levelable_ground=pad_ground & ~backing, pad_ground=pad_ground, heights_world=heights_world,
        plate_outline=plate_outline, plate_area=masking.polygon_plane(plate_outline, backing.shape),
        bounds=(0.0, 0.0, SIDE_WORLD, SIDE_WORLD),
        other_bases=(), keep_outs=(), exits=(), exit_width_world=EXIT_WIDTH_WORLD, exit_reach_world=EXIT_REACH_WORLD,
        approach_crossable=crossable, ring_open_share_ratio=ring_open_share_ratio, pad_seed=SEED)


def _measure_built_track_degrees(track: base_layout.GradedTrack, ground: base_layout.SitingGround) -> float:
    """The track's steepest slope once its bed is graded on the ground as it stands (pad and plate are flat here)."""
    ends: np.ndarray = np.asarray((track.points[0], track.points[-1]))
    ends_world: np.ndarray = sample_heights(ground.heights_world, ends[:, 0], ends[:, 1])
    window: shaping.Window | None = base_layout.plan_track_window(
        track.points, ground.heights_world, float(ends_world[0]), float(ends_world[1]), ground.backing)
    assert window is not None
    heights_world: np.ndarray = ground.heights_world.copy()
    region_world: np.ndarray = heights_world[window.rows, window.cols]
    heights_world[window.rows, window.cols] = region_world + (window.target - region_world) * window.weight
    return base_layout.measure_course_steepest_degrees(slope_rule.slope_plane_world(heights_world), track.points)


def _has_gentle_route_to_plate(ground: base_layout.SitingGround, point: sites.Point) -> bool:
    gentle: np.ndarray = slope_rule.slope_plane_world(ground.heights_world) <= structure_facing.MAX_ACCESS_SLOPE_DEGREES
    reached: np.ndarray = structure_facing.find_reachable_cells(gentle, BASE_WORLD, shaping.CELL)
    return bool(reached[round(point[1] / shaping.CELL), round(point[0] / shaping.CELL)])


def test_factory_apron_judged_on_levelled_pad() -> None:
    position: sites.Point = sites.point_at(BASE_WORLD, 0.0, FACTORY_DISTANCE_WORLD)
    pad: np.ndarray = masking.polygon_plane(base_layout._plan_pad_outline_at(FACTORY, position, SEED),
                                            (SIDE_VERTICES, SIDE_VERTICES))
    columns_world: np.ndarray = np.indices(pad.shape)[1] * shaping.CELL
    ripples_world: np.ndarray = RIPPLE_AMPLITUDE_WORLD * np.sin(math.tau * columns_world / RIPPLE_WAVELENGTH_WORLD)
    ground: base_layout.SitingGround = _siting_ground(np.where(pad, ripples_world, 0.0),
                                                      np.zeros(pad.shape, dtype=bool))
    # On the ground as it stands, every heading's apron crosses ripples past the access slope.
    raw_context: structure_facing.FacingContext = structure_facing.FacingContext(
        own_base=BASE_WORLD, clearing_centre=BASE_WORLD, yard_points=ground.plate_outline,
        slope_degrees=slope_rule.slope_plane_world(ground.heights_world), is_route_graded=True)
    with pytest.raises(ValueError, match="No accessible front"):
        structure_facing.resolve_structure_heading(f"{structure_facing.CANONICAL_TEAM_PREFIX}{FACTORY}", position,
                                                   raw_context)
    sited: base_layout.TeamStructure | None = base_layout._plan_facing_structure(
        FACTORY, BASE_WORLD, 0.0, FACTORY_DISTANCE_WORLD, ground, [])
    assert sited is not None and sited.position == pytest.approx(position)


def test_factory_sited_by_gradeable_track() -> None:
    ground: base_layout.SitingGround = _siting_ground(_mesa_heights_world(),
                                                      np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool),
                                                      _mesa_levelable_ground())
    site: base_layout.TeamStructure | None = base_layout._try_site(
        FACTORY, FACTORY_DISTANCE_WORLD, FACTORY_DISTANCE_WORLD, ground, BASE_WORLD, [], random.Random(SEED))
    assert site is not None and site.track is not None and site.track.points
    # The scarp leaves no route under the access slope from the mesa down to the plate: the track is graded.
    assert not _has_gentle_route_to_plate(ground, site.position)
    assert site.track.predicted_steepest_degrees <= slope_map.threshold_degrees()
    assert _measure_built_track_degrees(site.track, ground) <= slope_map.threshold_degrees()
    pad: base_layout.OutbuildingPad = base_layout.plan_outbuilding_pad(site, ground.plate_outline, (), ground.backing,
                                                                       ground.heights_world, SEED)
    assert pad.is_track_graded and pad.track_course == site.track.points and pad.track_target == "the plate"


def test_pocketed_base_keeps_its_factory() -> None:
    distances_world: np.ndarray = _distances_world()
    bearings_degrees: np.ndarray = _bearings_degrees()
    is_mouth: np.ndarray = np.zeros(distances_world.shape, dtype=bool)
    for mouth_degrees in MOUTH_BEARINGS_DEGREES:
        is_mouth |= _measure_offsets_degrees(bearings_degrees, mouth_degrees) <= MOUTH_HALF_WIDTH_DEGREES
    backing: np.ndarray = (distances_world >= BELT_INNER_WORLD) & (distances_world <= BELT_OUTER_WORLD) & ~is_mouth
    # Flat ground past the belt, not the mesa: a track up the mesa climbs on fill through the mouth toward it, and its
    # embankment's sides close that mouth, which the siting rightly refuses (_changes_base_approaches).
    ground: base_layout.SitingGround = _siting_ground(np.where(backing, BELT_HEIGHT_WORLD, 0.0), backing)
    approaches_before: int = playability.measure_base_approach(ground.approach_crossable, 0, BASE_WORLD).approach_count
    profile: base_layout.BaseLayoutProfile = base_layout.BaseLayoutProfile(
        "pocket", PLATE_RADIUS_WORLD, (PLATE_RADIUS_WORLD,), (FACTORY_DISTANCE_WORLD,), (FACTORY,), frozenset())
    planned: tuple[base_layout.TeamStructure, ...]
    unplaced: tuple[str, ...]
    planned, unplaced = base_layout.plan_team_structures(profile, BASE_WORLD, (), ground, SEED)
    assert unplaced == ()
    [factory] = planned
    assert factory.track is not None and factory.track.points
    assert _measure_built_track_degrees(factory.track, ground) <= slope_map.threshold_degrees()
    approach_after: playability.BaseApproach = playability.measure_base_approach(
        base_layout._plan_site_crossing(factory, ground).expected, 0, BASE_WORLD)
    assert approach_after.approach_count == approaches_before
    assert approach_after.approach_ring_open_share <= playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO


def test_pad_levels_low_heap_skirt() -> None:
    columns_world: np.ndarray = np.indices((SIDE_VERTICES, SIDE_VERTICES))[1] * shaping.CELL
    backing: np.ndarray = columns_world > SKIRT_PAD_POSITION_WORLD[0]
    heights_world: np.ndarray = np.where(
        backing, (columns_world - SKIRT_PAD_POSITION_WORLD[0]) * SKIRT_RISE_PER_RUN_RATIO, 0.0)
    ground: base_layout.SitingGround = _siting_ground(heights_world, backing)
    structure: base_layout.TeamStructure = base_layout.TeamStructure(
        None, FACTORY, SKIRT_PAD_POSITION_WORLD, 0.0,
        base_layout.plan_structure_footprint(FACTORY, SKIRT_PAD_POSITION_WORLD, 0.0))
    pad: np.ndarray = masking.polygon_plane(base_layout._plan_pad_outline(structure, ground), backing.shape)
    assert (pad & backing).any() and np.ptp(heights_world[pad]) > base_layout.CLEARING_LEVEL_TOLERANCE_WORLD
    assert base_layout._is_good_outbuilding_site(structure, ground, BASE_WORLD)
    built_world: np.ndarray = base_layout._predict_built_heights_world(structure, ground)
    level_world: float = float(np.median(heights_world[pad]))
    skirt_offsets_world: np.ndarray = np.abs(built_world[pad & backing] - level_world)
    assert float(np.median(skirt_offsets_world)) <= LEVELLED_SKIRT_MEDIAN_OFFSET_WORLD
    beyond_pad: np.ndarray = backing & ~pad
    np.testing.assert_array_equal(built_world[beyond_pad], heights_world[beyond_pad])


def _structure_with_west_edge(suffix: str, west_edge_world: float) -> base_layout.TeamStructure:
    """The structure, unturned, with its footprint's west edge at ``west_edge_world``."""
    footprint: district.Polygon = base_layout.plan_structure_footprint(suffix, BASE_WORLD, 0.0)
    offset_world: float = west_edge_world - min(x for x, _ in footprint)
    position: sites.Point = (BASE_WORLD[0] + offset_world, BASE_WORLD[1])
    return base_layout.TeamStructure(None, suffix, position, 0.0,
                                     base_layout.plan_structure_footprint(suffix, position, 0.0))


def test_footprint_overhangs_bounds_within_shipped_limit() -> None:
    ground: base_layout.SitingGround = _siting_ground(np.zeros((SIDE_VERTICES, SIDE_VERTICES)),
                                                      np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool))
    west_world: float = BASE_WORLD[0]
    bounded: base_layout.SitingGround = replace(ground, bounds=(west_world, 0.0, SIDE_WORLD, SIDE_WORLD))
    shipped: base_layout.TeamStructure = _structure_with_west_edge(FACTORY, west_world - SHIPPED_OVERHANG_WORLD)
    excess: base_layout.TeamStructure = _structure_with_west_edge(FACTORY, west_world - EXCESS_OVERHANG_WORLD)
    assert base_layout._fits_outbuilding_bounds(shipped, bounded)
    assert not base_layout._fits_outbuilding_bounds(excess, bounded)
    # A small structure wholly inside the bounds whose centre stands nearer the edge than the shipped inset.
    small_half_world: float = BASE_WORLD[0] - min(x for x, _ in base_layout.plan_structure_footprint(
        SMALL_STRUCTURE, BASE_WORLD, 0.0))
    shallow: base_layout.TeamStructure = _structure_with_west_edge(
        SMALL_STRUCTURE, west_world + SHALLOW_CENTRE_INSET_WORLD - small_half_world)
    assert all(x >= west_world for x, _ in shallow.footprint)
    assert not base_layout._fits_outbuilding_bounds(shallow, bounded)
    # Bounds at the map edge: the same overhang would leave the map.
    at_edge: base_layout.TeamStructure = _structure_with_west_edge(FACTORY, -SHIPPED_OVERHANG_WORLD)
    assert at_edge.position[0] >= base_layout.MIN_STRUCTURE_CENTRE_INSET_WORLD
    assert not base_layout._fits_outbuilding_bounds(at_edge, ground)


def test_track_judged_on_built_heights() -> None:
    ground: base_layout.SitingGround = _siting_ground(_mesa_heights_world(),
                                                      np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool),
                                                      _mesa_levelable_ground())
    site: base_layout.TeamStructure | None = base_layout._try_site(
        FACTORY, FACTORY_DISTANCE_WORLD, FACTORY_DISTANCE_WORLD, ground, BASE_WORLD, [], random.Random(SEED))
    assert site is not None and site.track is not None and site.track.points
    built_world: np.ndarray = base_layout._predict_built_heights_world(site, ground)
    built_degrees: float = base_layout.measure_course_steepest_degrees(slope_rule.slope_plane_world(built_world),
                                                                       site.track.points)
    assert site.track.predicted_steepest_degrees == pytest.approx(built_degrees)
    assert built_degrees <= slope_map.threshold_degrees()
