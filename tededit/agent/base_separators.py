"""Steep separators on a base's approach ring: learns from the planet's shipped skirmish map how wide
its base openings and the blocked arcs between them are and whether rock (steep) or passability (woods) blocks them,
plans the small heaps relief_generator seats on a base's front arc, and predicts the approaches a generated relief
leaves, counted with the edit guard's sliver width and judged against the reference's least open ring. It writes no terrain (shape_reference_relief does) and grows no woods (the forest layer owns passability).
Calibration (2026-11-16, shipped rings at 600 world units): Tatooine openings 441-1003 (median 742), separators
201-983 (10th percentile 281, median 401); Endor openings 481-1163 (median 652), separators 160-1544 (10th percentile
170, median 431). Both read steep-class (Endor's woods block only one separator of six); Mandalore reads passability.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from tededit import balance, headless, paths, shaping, slope_rule
from tededit.agent.authoring import relief_generator
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

from .layer_profiles import read_document_role
from . import base_backing, playability, reference
from .registry import AgentContext
from .tools_sites_pockets import build_approach_crossable, read_carved_base_exits
from .tools_terrain import open_planet_reference

SEPARATOR_CLASS_STEEP = "steep"
SEPARATOR_CLASS_PASSABILITY = "passability"
# A reference whose blocked separator samples are at least this share steep rock (against woods and other blocking
# codes) is steep-class: relief builds its separators.
MIN_STEEP_SEPARATOR_SHARE_RATIO = 0.5
# Separator widths are drawn between these percentiles of the learned widths: never narrower than the reference's
# narrow separators, never as wide as its backing arcs.
SEPARATOR_WIDTH_LOW_PERCENT = 10
SEPARATOR_WIDTH_HIGH_PERCENT = 50
# Each separator centre moves at most this far from its even spacing, so retries try new bearings.
SEPARATOR_BEARING_JITTER_DEGREES = 15.0
# Bounded internal retries of the separator plan (and so the relief seed's separator draw) before the best is kept.
SEPARATOR_PLAN_ATTEMPTS = 4
# A stored base-exit road keeps its reach (a default lane's half width and bank) plus one vehicle column clear.
EXIT_CLEARANCE_WORLD = (paths.Recipe().width / 2 + paths.Recipe().bank + playability.APPROACH_MIN_WIDTH_WORLD)
# Pooled Tatooine and Endor (the shipped three-approach maps above), standing in for a missing reference.
SHIPPED_OPENING_WIDTH_P50_WORLD = 672.0
SHIPPED_SEPARATOR_WIDTH_P10_WORLD = 182.0
SHIPPED_SEPARATOR_WIDTH_P50_WORLD = 401.0
SHIPPED_FALLBACK_SOURCE = "shipped Tatooine and Endor (no planet reference)"
# Endor's least open approach ring, standing in for a
# missing reference: relief seating misses a ring less open than this.
SHIPPED_MIN_RING_OPEN_SHARE_RATIO = 0.47
# Learned separations by (game data id, planet, map side); shipped maps never change within a session.
_SEPARATION_CACHE: dict[tuple[int, str, str, float], BaseSeparation] = {}


@dataclass(frozen=True)
class BaseSeparation:
    """What a reference's base approach rings measure: opening and separator widths and what blocks the separators."""
    opening_width_p50_world: float
    separator_width_p10_world: float
    separator_width_p50_world: float
    separator_class: str                 # SEPARATOR_CLASS_STEEP or SEPARATOR_CLASS_PASSABILITY
    source: str
    min_opening_width_world: float       # the narrowest vehicle-wide opening; half of it is the sliver width
    min_ring_open_share_ratio: float     # the least open ring

    @property
    def sliver_max_width_world(self) -> float:
        """The edit guard's and playability_report's sliver width, so relief counts approaches as they do (the
        relief reported 3 for a base whose third opening was a 180 sliver)."""
        return playability.measure_sliver_max_width_world(self.min_opening_width_world)


# The fallback's narrowest opening is the guard's shipped one, so relief and the guard agree without a reference.
SHIPPED_BASE_SEPARATION = BaseSeparation(SHIPPED_OPENING_WIDTH_P50_WORLD, SHIPPED_SEPARATOR_WIDTH_P10_WORLD,
                                         SHIPPED_SEPARATOR_WIDTH_P50_WORLD, SEPARATOR_CLASS_STEEP,
                                         SHIPPED_FALLBACK_SOURCE, playability.SHIPPED_NARROWEST_OPENING_WIDTH_WORLD,
                                         SHIPPED_MIN_RING_OPEN_SHARE_RATIO)


def _read_ring_codes(passability: np.ndarray, base_world: tuple[float, float], sample_count: int) -> np.ndarray:
    """The passability code under each approach ring sample, at the radius sample_base_approach_ring reads first."""
    angles: np.ndarray = np.arange(sample_count) * math.tau / sample_count
    radius_world: float = playability.BASE_APPROACH_RADIUS_WORLD
    columns: np.ndarray = np.rint((base_world[0] + radius_world * np.cos(angles)) / shaping.CELL).astype(int)
    rows: np.ndarray = np.rint((base_world[1] + radius_world * np.sin(angles)) / shaping.CELL).astype(int)
    return passability[np.clip(rows, 0, passability.shape[0] - 1), np.clip(columns, 0, passability.shape[1] - 1)]


def measure_base_separation(document: MapDocument, provider: TemplateProvider, source: str) -> BaseSeparation | None:
    """Opening and separator widths over every base's approach ring, and the steep share of the separator samples
    blocked by code (a crossable sample cut off from the open map, a plateau top, counts as neither); None when the
    map has no base with both an opening and a separator."""
    crossable: np.ndarray = build_approach_crossable(document, provider)
    passability: np.ndarray = np.asarray(document.passability)
    openings_world: list[float] = []
    separators_world: list[float] = []
    ring_open_shares: list[float] = []
    steep_samples: int = 0
    other_blocked_samples: int = 0
    for _, _, x, y in balance.prepare(document, provider, playability.APPROACH_CLASS).starts:
        ring: np.ndarray = playability.sample_base_approach_ring(crossable, (x, y))
        sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / len(ring)
        codes: np.ndarray = _read_ring_codes(passability, (x, y), len(ring))
        ring_open_shares.append(float(np.mean(ring)))
        openings_world.extend(length * sample_world for _, length in playability.list_ring_runs(ring))
        for start, length in playability.list_ring_runs(~ring):
            separators_world.append(length * sample_world)
            separator_codes: np.ndarray = codes[(start + np.arange(length)) % len(ring)]
            steep_samples += int(np.count_nonzero(separator_codes == slope_rule.STEEP))
            other_blocked_samples += int(np.count_nonzero(~np.isin(separator_codes, (slope_rule.STEEP, slope_rule.CLEAR))))
    if not openings_world or not separators_world:
        return None
    blocked_samples: int = steep_samples + other_blocked_samples
    is_steep: bool = blocked_samples > 0 and steep_samples / blocked_samples >= MIN_STEEP_SEPARATOR_SHARE_RATIO
    vehicle_openings_world: list[float] = [width for width in openings_world
                                           if width >= playability.APPROACH_MIN_WIDTH_WORLD]
    return BaseSeparation(float(np.median(openings_world)),
                          float(np.percentile(separators_world, SEPARATOR_WIDTH_LOW_PERCENT)),
                          float(np.percentile(separators_world, SEPARATOR_WIDTH_HIGH_PERCENT)),
                          SEPARATOR_CLASS_STEEP if is_steep else SEPARATOR_CLASS_PASSABILITY, source,
                          min(vehicle_openings_world, default=playability.SHIPPED_NARROWEST_OPENING_WIDTH_WORLD),
                          min(ring_open_shares))


def read_base_separation(context: AgentContext, planet: str | None) -> BaseSeparation:
    """The planet's shipped skirmish map's separation, as read_reference_approach_range picks the map; the shipped
    fallback without a game, planet or measurable reference. Cached per game, planet and map size."""
    if context.game is None or not planet:
        return SHIPPED_BASE_SEPARATION
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key in _SEPARATION_CACHE:
        return _SEPARATION_CACHE[key]
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, role, side_world=side_world)
    measured: BaseSeparation | None = None
    if found is not None:
        stock: headless.Game = reference.stock_context(context.game)
        measured = measure_base_separation(found[1], headless.provider_for(found[1], stock), found[0])
    _SEPARATION_CACHE[key] = SHIPPED_BASE_SEPARATION if measured is None else measured
    return _SEPARATION_CACHE[key]


def _is_clear_of_exits(bearing_radians: float, width_world: float, exits_degrees: tuple[float, ...]) -> bool:
    reach_radians: float = (width_world / 2 + EXIT_CLEARANCE_WORLD) / playability.BASE_APPROACH_RADIUS_WORLD
    for exit_degrees in exits_degrees:
        offset_radians: float = bearing_radians - math.radians(exit_degrees)
        if abs(math.atan2(math.sin(offset_radians), math.cos(offset_radians))) < reach_radians:
            return False
    return True


def list_starting_heap_counts(sites: tuple[base_backing.TeamBaseSite, ...], separation: BaseSeparation,
                              approach_range: tuple[int, int]) -> dict[int, int]:
    """Heaps per base on the first plan: one fewer than the reference's most approaches, since the backing massif
    closes the arc behind the base; none on a passability-class reference, whose woods separate its bases."""
    if separation.separator_class != SEPARATOR_CLASS_STEEP:
        return {base.team: 0 for base in sites}
    return {base.team: max(approach_range[1] - 1, 0) for base in sites}


def plan_base_separators(context: AgentContext, sites: tuple[base_backing.TeamBaseSite, ...],
                         separation: BaseSeparation, heap_counts: dict[int, int], seed: int,
                         attempt: int) -> tuple[relief_generator.BaseSeparators, ...]:
    """heap_counts[team] heaps per base, centred on its front (away from the backing), spaced by the learned opening
    plus their own width so the openings between them stand at the learned median, each as wide as a draw between
    the learned separator percentiles; a heap over a carved base-exit road is left out (a stored plan's exits are
    not roads yet, and relief makes that plan stale: a review)."""
    planned: list[relief_generator.BaseSeparators] = []
    for base in sites:
        heap_count: int = heap_counts[base.team]
        if heap_count == 0:
            continue
        generator: np.random.Generator = np.random.default_rng((seed, attempt, base.team))
        exits_degrees: tuple[float, ...] = read_carved_base_exits(context.document, base.position_world).exits_degrees
        front_radians: float = base.site.back_bearing_radians + math.pi
        heaps: list[relief_generator.SeparatorHeap] = []
        for index in range(heap_count):
            width_world: float = float(generator.uniform(separation.separator_width_p10_world,
                                                         separation.separator_width_p50_world))
            spacing_radians: float = ((separation.opening_width_p50_world + width_world)
                                      / playability.BASE_APPROACH_RADIUS_WORLD)
            jitter_radians: float = math.radians(float(generator.uniform(-SEPARATOR_BEARING_JITTER_DEGREES,
                                                                         SEPARATOR_BEARING_JITTER_DEGREES)))
            bearing_radians: float = front_radians + (index - (heap_count - 1) / 2) * spacing_radians + jitter_radians
            if _is_clear_of_exits(bearing_radians, width_world, exits_degrees):
                heaps.append(relief_generator.SeparatorHeap(bearing_radians, playability.BASE_APPROACH_RADIUS_WORLD,
                                                            width_world))
        planned.append(relief_generator.BaseSeparators(base.site, tuple(heaps)))
    return tuple(planned)


def plan_yard_wrap(separation: BaseSeparation, team_yard: base_backing.TeamYard) -> relief_generator.YardWrap:
    """A ring yard's one opening, midway between the reference's narrowest and median openings so the scarp's rough
    ends keep it inside both, and the passage its mouth guard leaves, the narrowest gap the reference still counts as an
    opening (its sliver width): wider, and straight rays out through it would open the yard past the reference's.
    The shelf's spread, wobble and step and the rock share of its masses (mass and ridge: frame bearings stand past
    the playable edge, where relief builds no mass) are the reference team's (base_backing.TeamYard)."""
    assert team_yard.yard_radius_spread_world is not None, "a ring team's rays meet a wall, so it has a spread"
    opening_width_world: float = (separation.min_opening_width_world + separation.opening_width_p50_world) / 2.0
    ring_outer_world: float = (playability.BASE_APPROACH_RADIUS_WORLD
                               + playability.APPROACH_RING_PROBE_CELLS * shaping.CELL)
    return relief_generator.YardWrap(opening_width_world, separation.sliver_max_width_world,
                                     playability.BASE_APPROACH_RADIUS_WORLD, ring_outer_world,
                                     team_yard.yard_radius_spread_world, team_yard.edge_wobble_world,
                                     team_yard.shelf_step_world,
                                     team_yard.mass_share_ratio + team_yard.ridge_share_ratio)


def plan_team_rings(context: AgentContext, yard: base_backing.ReferenceYard | None,
                    separation: BaseSeparation) -> dict[int, base_backing.RingPlan]:
    """The ring each placed Team marker's base gets, by team, for the teams whose reference team stands in a ring
    (base_backing.TeamYard.is_ring); the others keep one backing heap and are left out."""
    if yard is None:
        return {}
    rings: dict[int, base_backing.RingPlan] = {}
    for marker in base_backing.read_team_markers(context.document, context.provider):
        team_yard: base_backing.TeamYard = yard.read_team(marker.team)
        if not team_yard.is_ring:
            continue
        assert team_yard.yard_radius_world is not None, "a ring team's rays meet a wall, so it has a yard radius"
        rings[marker.team] = base_backing.RingPlan(team_yard.yard_radius_world,
                                                   plan_yard_wrap(separation, team_yard))
    return rings


def predict_vehicle_crossable(context: AgentContext, heights_world: np.ndarray) -> np.ndarray:
    """The vehicle-crossable playable cells once heights_world is written: the stored heights it rounds to get their
    slope codes from the kernel's Reset rule (a float slope read disagreed near the threshold and passed a 4-approach
    base), every other code (water, woods) and object footprint kept."""
    document: MapDocument = context.document
    inputs: balance.BalanceInputs = balance.prepare(document, context.provider, playability.APPROACH_CLASS)
    height_limits: np.iinfo = np.iinfo(document.heights.dtype)
    stored_heights: np.ndarray = np.clip(np.rint(heights_world / document.height_scale), height_limits.min,
                                         height_limits.max).astype(document.heights.dtype)
    passability: np.ndarray = slope_rule.reset_slope_codes(inputs.passability, stored_heights)
    return (balance.crossable(passability, playability.APPROACH_CLASS, inputs.block_count > 0)
            & reference.build_playable_mask(document))


def measure_approaches(crossable: np.ndarray, sites: tuple[base_backing.TeamBaseSite, ...],
                       sliver_max_width_world: float) -> tuple[playability.BaseApproach, ...]:
    return tuple(playability.measure_base_approach(crossable, base.team, base.position_world, sliver_max_width_world)
                 for base in sites)


def count_separation_misses(approaches: tuple[playability.BaseApproach, ...], approach_range: tuple[int, int],
                            separation: BaseSeparation) -> int:
    """How far the approach counts stand outside approach_range, plus one per ring over the open-share cap or less
    open than the reference's least open ring; 0 when every
    base is separated as learned."""
    misses: int = 0
    for measured in approaches:
        misses += max(approach_range[0] - measured.approach_count, measured.approach_count - approach_range[1], 0)
        misses += int(measured.approach_ring_open_share > playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO)
        misses += int(measured.approach_ring_open_share < separation.min_ring_open_share_ratio)
    return misses


def adjust_heap_counts(heap_counts: dict[int, int], approaches: tuple[playability.BaseApproach, ...],
                       approach_range: tuple[int, int], separation: BaseSeparation) -> dict[int, int]:
    """The next plan's heaps per base: one heap fewer per approach over the range (the seeded massifs already split
    that ring) or for a ring less open than the reference's when the count is not short, one more per approach under
    it or for a ring over the open-share cap, never below none or above the range's most approaches."""
    adjusted: dict[int, int] = dict(heap_counts)
    for measured in approaches:
        over: int = max(measured.approach_count - approach_range[1], 0)
        under: int = max(approach_range[0] - measured.approach_count, 0)
        is_too_open: bool = measured.approach_ring_open_share > playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO
        is_too_closed: bool = measured.approach_ring_open_share < separation.min_ring_open_share_ratio
        fewer: int = max(over, int(is_too_closed and under == 0))
        wanted: int = heap_counts[measured.team] - fewer + max(under, int(is_too_open))
        adjusted[measured.team] = min(max(wanted, 0), approach_range[1])
    return adjusted
