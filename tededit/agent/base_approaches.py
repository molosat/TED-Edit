"""fit_base_approaches: owns each Team base's approach
ring once relief, water and roads stand. It closes sliver openings and openings over the reference's most
approaches that hold no carved exit road, with the reference's separator class (a steep heap through the agent height
write, or a woods arc of InfantryOnly passability), splits the widest opening of a base under the reference's fewest approaches and, when
nothing splits, opens a gap of the reference's narrowest opening through a closed run whose far side is the open map
, and reports an opening that leads into a compartment sealed off
from the open map, with its seal and the bank a crossing would start from. Heap separators are recorded in the sidecar
(tools_terrain.record_fitted_separator_cells) so later relief edits hold them; graded gaps are not. Exits are carved
roads only: a stored plan's exits no road was carved from are ignored and the plan reported stale.
shape_reference_relief runs the split pass alone (split_short_bases) as its last step. It never moves roads, bases or
markers and builds no crossing; the ring is read with playability's sampler.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from weakref import WeakKeyDictionary

import numpy as np

from tededit import balance, fields, shaping, slope_rule
from tededit.agent.authoring import forest_ground, relief_generator, relief_profile, relief_raster, sites
from tededit.document import MapDocument

from . import base_backing, base_separators, playability, reference, river_crossings, tools_forest
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_sites_pockets import (CarvedExits, RoadExit, build_approach_crossable, read_carved_base_exits,
                                  read_reference_approach_range)
from .tools_terrain import _apply_window, hold_kept_ground, record_fitted_separator_cells, require_land

FIT_TITLE = "Fit base approaches"
# A separator reaches this far inside and outside the approach ring: past the three cells the ring sampler probes
# outward, so its first labelled cell lands on the separator, not round it.
SEPARATOR_HALF_DEPTH_WORLD = 120.0
# A closing separator spans the opening plus this much at each end (two ring samples), so no vehicle-wide edge of the
# opening survives beside it.
CLOSE_MARGIN_WORLD = 40.0
# A separator heap crests this high over the ground, its flank no wider than a rise at this grade to the crest, far
# over the climb limit, so it reads Steep and its crown is cut off from the ground round it. The reference's own
# flank (Hoth 200 units over a 240-unit-deep heap) left an earlier Hoth test's Team 0 opening unclosed.
HEAP_FLANK_DEGREES = 45.0
HEAP_CROWN_HEIGHT_WORLD = 60.0
# The seed of a separator heap's outline warp and roughness: fixed, so a refit draws the same heap.
SEPARATOR_OUTLINE_SEED = 0
# A sealed region smaller than this is a heap's crown or a plateau top, not ground an opening leads into
#.
MIN_SEALED_COMPARTMENT_HECTARES = 4.0
SQUARE_WORLD_PER_HECTARE = 10_000.0
ROUND_DIGITS = 1
ARC_SLIVER = "sliver"
ARC_SURPLUS = "surplus"
ARC_SPLIT = "split"
# How much of an arc's separator footprint could be seated: none, part (the rest fell outside the playable bounds or
# on a bridge deck) or all of it.
SEAT_NONE = "none"
SEAT_CLIPPED = "clipped"
SEAT_FULL = "full"
# An opened gap is cut this much wider at each edge than the reference's narrowest opening: a graded gap's side walls
# read Steep for a cell or two, which the ring then reads closed.
CUT_EDGE_MARGIN_WORLD = 40.0
# An opened gap reaches at most this far past the ring outward (to the open map) and inward (to the base's ground):
# deeper blocked ground is a massif, and a gap through it would be a canyon, not an approach.
OPENING_CUT_MAX_DEPTH_WORLD = 400.0
# What a gap may open, in order of preference: clearing woods changes no relief (Endor's separators are flat ground).
CUTTABLE_BLOCKERS: tuple[str, ...] = (playability.BLOCKER_FOREST, playability.BLOCKER_HEAP)
# Rules are read before the undo step opens: the reference's rings open a map document, which a step refuses.
_PREPARED_RULES: WeakKeyDictionary[MapDocument, ApproachRule] = WeakKeyDictionary()


@dataclass(frozen=True)
class ApproachRule:
    """What the reference's approach rings teach fit_base_approaches."""
    count_range: tuple[int, int]            # the reference's fewest and most approaches per base
    narrowest_opening_world: float          # every opening a split leaves is at least this wide
    separator_width_world: float            # a split's separator: the reference's narrow (10th percentile) one
    separator_class: str                    # base_separators.SEPARATOR_CLASS_STEEP or _PASSABILITY
    source: str
    # The planet reference's relief (tools_relief.read_learned_relief) a steep separator's heap is drawn from; not
    # reported, as the relief tools report it.
    heap_profile: relief_profile.ReliefProfile = relief_profile.DEFAULT_RELIEF_PROFILE

    @property
    def sliver_max_width_world(self) -> float:
        return playability.measure_sliver_max_width_world(self.narrowest_opening_world)


@dataclass(frozen=True)
class RingOpening:
    """One open run of the approach ring, in ring samples."""
    start_sample: int
    length_samples: int
    sample_count: int
    exit_offsets_samples: tuple[float, ...]   # each stored exit road crossing it, in samples from its start
    is_sliver: bool

    @property
    def sample_world(self) -> float:
        return math.tau * playability.BASE_APPROACH_RADIUS_WORLD / self.sample_count

    @property
    def width_world(self) -> float:
        return self.length_samples * self.sample_world

    @property
    def has_exit(self) -> bool:
        return bool(self.exit_offsets_samples)

    def bearing_radians_at(self, offset_samples: float) -> float:
        return (self.start_sample + offset_samples) * math.tau / self.sample_count


@dataclass(frozen=True)
class SeparatorArc:
    bearing_radians: float       # marker to the arc's centre, as the ring samples run (atan2 of world y, x)
    width_world: float           # along the approach ring
    reason: str                  # ARC_SLIVER, ARC_SURPLUS or ARC_SPLIT


@dataclass(frozen=True)
class SealedOpening:
    """A crossable run of the ring leading into a compartment cut off from the open map: not an approach, and no
    regrade of the ring makes it one (base 1's flat south-east pocket joined the map only through the base
    disc)."""
    bearing_degrees: float
    width_world: float
    compartment_hectares: float
    compartment_centre_world: tuple[float, float]
    seal_world: tuple[float, float]           # the middle of the thinnest barrier between it and the open map
    seal_width_world: float
    crossing_bank_world: tuple[float, float]  # the compartment's edge nearest the open map: where a crossing starts
    open_bank_world: tuple[float, float]      # the open map's edge across the seal


def read_approach_rule(context: AgentContext) -> ApproachRule:
    """The planet reference's approach range, narrowest opening and separators; the shipped fallbacks without one."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    separation: base_separators.BaseSeparation = base_separators.read_base_separation(context, planet)
    narrowest_world: float = tools_forest.read_reference_separators(context, planet).min_opening_width_world
    from .tools_relief import read_learned_relief  # deferred: tools_relief imports this module
    return ApproachRule(read_reference_approach_range(context, planet), narrowest_world,
                        separation.separator_width_p10_world, separation.separator_class, separation.source,
                        read_learned_relief(context, {}).profile)


def list_ring_openings(ring: np.ndarray, exits_degrees: tuple[float, ...],
                       sliver_max_width_world: float) -> list[RingOpening]:
    """The vehicle-wide open runs of a sampled ring (playability.sample_base_approach_ring), with the exit roads in
    each and whether it is a sliver."""
    sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / ring.size
    openings: list[RingOpening] = []
    for start, length in playability.list_ring_runs(ring):
        if length * sample_world < playability.APPROACH_MIN_WIDTH_WORLD:
            continue
        exit_offsets: tuple[float, ...] = tuple(sorted(
            offset for offset in ((bearing / sites.FULL_TURN_DEGREES * ring.size - start) % ring.size
                                  for bearing in exits_degrees) if offset < length))
        openings.append(RingOpening(start, length, ring.size, exit_offsets,
                                    length * sample_world < sliver_max_width_world))
    return openings


def build_closing_arc(opening: RingOpening, reason: str) -> SeparatorArc:
    return SeparatorArc(opening.bearing_radians_at(opening.length_samples / 2),
                        opening.width_world + 2 * CLOSE_MARGIN_WORLD, reason)


def plan_closing_arcs(openings: list[RingOpening], rule: ApproachRule) -> list[SeparatorArc]:
    """An arc over every sliver, and over the narrowest counted openings past the reference's most approaches;
    never over an opening a stored exit road crosses, since every exit keeps its way out."""
    arcs: list[SeparatorArc] = [build_closing_arc(opening, ARC_SLIVER) for opening in openings
                                if opening.is_sliver and not opening.has_exit]
    counted: list[RingOpening] = [opening for opening in openings if not opening.is_sliver]
    surplus_count: int = max(len(counted) - rule.count_range[1], 0)
    closable: list[RingOpening] = sorted((opening for opening in counted if not opening.has_exit),
                                         key=lambda opening: opening.length_samples)
    arcs.extend(build_closing_arc(opening, ARC_SURPLUS) for opening in closable[:surplus_count])
    return arcs


def list_wide_split_centres(opening: RingOpening, rule: ApproachRule) -> list[tuple[float, float]]:
    """(narrower side, centre), in samples from the opening's start, of every split centre that leaves both sides at
    least the reference's narrowest opening, scanned across the whole run (the midpoint between two exits left
    470 against the reference's narrowest 481, a centred one 501 and 481)."""
    half_samples: float = rule.separator_width_world / 2 / opening.sample_world
    min_side_samples: float = rule.narrowest_opening_world / opening.sample_world
    centres: list[tuple[float, float]] = []
    for centre in np.arange(opening.length_samples + 1, dtype=float):
        narrower_side: float = min(centre, opening.length_samples - centre) - half_samples
        if narrower_side >= min_side_samples:
            centres.append((narrower_side, float(centre)))
    return centres


def list_exits_near(opening: RingOpening, rule: ApproachRule, centre_samples: float) -> tuple[float, ...]:
    """The opening's exit offsets a separator centred there would reach: within its half width plus
    base_separators.EXIT_CLEARANCE_WORLD (a lane's half width and bank plus a vehicle column)."""
    reach_samples: float = ((rule.separator_width_world / 2 + base_separators.EXIT_CLEARANCE_WORLD)
                            / opening.sample_world)
    return tuple(offset for offset in opening.exit_offsets_samples if abs(centre_samples - offset) < reach_samples)


def plan_split_arc(openings: list[RingOpening], rule: ApproachRule) -> SeparatorArc | None:
    """One separator splitting the widest counted opening that can take one: both sides at least the reference's
    narrowest opening, clear of every stored exit road, the most even split first. None when no opening can be
    split."""
    counted: list[RingOpening] = sorted((opening for opening in openings if not opening.is_sliver),
                                        key=lambda opening: -opening.length_samples)
    for opening in counted:
        clear: list[tuple[float, float]] = [(narrower_side, centre) for narrower_side, centre
                                            in list_wide_split_centres(opening, rule)
                                            if not list_exits_near(opening, rule, centre)]
        if clear:
            # max keeps the first of equally even splits, as the scan runs from the opening's start.
            _, centre = max(clear, key=lambda split: split[0])
            return SeparatorArc(opening.bearing_radians_at(centre), rule.separator_width_world, ARC_SPLIT)
    return None


@dataclass(frozen=True)
class BlockedSplit:
    """An opening wide enough to split whose every split centre an exit road reaches (fit said no
    opening was wide enough when a lane exit sat on the only split point)."""
    opening: RingOpening
    blocking_exits: tuple[RoadExit, ...]


def find_blocked_splits(openings: tuple[RingOpening, ...], rule: ApproachRule,
                        exits: tuple[RoadExit, ...]) -> list[BlockedSplit]:
    """Each counted opening wide enough to split that no split centre clears, with the exit roads in the way."""
    blocked: list[BlockedSplit] = []
    for opening in openings:
        wide_centres: list[float] = [centre for _, centre in list_wide_split_centres(opening, rule)]
        if opening.is_sliver or not wide_centres:
            continue
        near_offsets: list[tuple[float, ...]] = [list_exits_near(opening, rule, centre) for centre in wide_centres]
        if not all(near_offsets):
            continue
        offsets: set[float] = {offset for near in near_offsets for offset in near}
        blocked.append(BlockedSplit(opening, tuple(find_exit_at(exits, opening, offset) for offset in sorted(offsets))))
    return blocked


def find_exit_at(exits: tuple[RoadExit, ...], opening: RingOpening, offset_samples: float) -> RoadExit:
    """The exit road nearest the ring bearing at that offset: an opening's exit offsets come from these exits."""
    bearing_degrees: float = math.degrees(opening.bearing_radians_at(offset_samples)) % sites.FULL_TURN_DEGREES
    return min(exits, key=lambda road_exit: sites.angle_between_degrees(road_exit.bearing_degrees, bearing_degrees))


def build_arc_footprint(shape: tuple[int, int], base_world: tuple[float, float], arc: SeparatorArc) -> np.ndarray:
    """The cells of the arc's sector, SEPARATOR_HALF_DEPTH_WORLD either side of the approach ring."""
    radius_world: float = playability.BASE_APPROACH_RADIUS_WORLD
    return forest_ground.build_ring_sector(
        shape, base_world, arc.bearing_radians, arc.width_world / 2 / radius_world,
        (radius_world - SEPARATOR_HALF_DEPTH_WORLD, radius_world + SEPARATOR_HALF_DEPTH_WORLD))


def find_sealed_openings(crossable: np.ndarray, base_world: tuple[float, float]) -> list[SealedOpening]:
    """Each vehicle-wide crossable run of the ring whose ground beyond is a compartment of at least
    MIN_SEALED_COMPARTMENT_HECTARES cut off from the open map (a river sealed base 0's third opening into the 92 ha
    west bank), with the thinnest barrier between them."""
    probe: playability.RingProbe = playability.probe_base_approach_ring(crossable, base_world)
    if probe.open_region == 0:
        return []
    is_sealed: np.ndarray = (probe.is_ring_crossable & (probe.first_region > 0)
                             & (probe.first_region != probe.open_region))
    sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / is_sealed.size
    open_ground: np.ndarray = probe.regions == probe.open_region
    distance_to_open_cells: np.ndarray = relief_raster.measure_distance_cells(open_ground)
    cell_hectares: float = shaping.CELL * shaping.CELL / SQUARE_WORLD_PER_HECTARE
    sealed: list[SealedOpening] = []
    for start, length in playability.list_ring_runs(is_sealed):
        if length * sample_world < playability.APPROACH_MIN_WIDTH_WORLD:
            continue
        labels: np.ndarray = probe.first_region[(start + np.arange(length)) % is_sealed.size]
        compartment: np.ndarray = probe.regions == int(np.bincount(labels).argmax())
        hectares: float = float(np.count_nonzero(compartment)) * cell_hectares
        if hectares < MIN_SEALED_COMPARTMENT_HECTARES:
            continue
        bearing_degrees: float = (start + length / 2) * sites.FULL_TURN_DEGREES / is_sealed.size
        sealed.append(describe_seal(compartment, open_ground, distance_to_open_cells, bearing_degrees,
                                    length * sample_world, hectares))
    return sealed


def describe_seal(compartment: np.ndarray, open_ground: np.ndarray, distance_to_open_cells: np.ndarray,
                  bearing_degrees: float, width_world: float, hectares: float) -> SealedOpening:
    """The compartment's centre, its cell nearest the open map, the open cell nearest that, and the barrier between
    them."""
    bank_index: int = int(np.argmin(np.where(compartment, distance_to_open_cells, np.inf)))
    bank_row, bank_col = np.unravel_index(bank_index, compartment.shape)
    open_rows, open_cols = np.nonzero(open_ground)
    nearest: int = int(np.argmin(np.hypot(open_rows - bank_row, open_cols - bank_col)))
    rows, cols = np.nonzero(compartment)
    centre_world: tuple[float, float] = (float(cols.mean()) * shaping.CELL, float(rows.mean()) * shaping.CELL)
    bank_world: tuple[float, float] = (float(bank_col) * shaping.CELL, float(bank_row) * shaping.CELL)
    open_world: tuple[float, float] = (float(open_cols[nearest]) * shaping.CELL,
                                       float(open_rows[nearest]) * shaping.CELL)
    seal_world: tuple[float, float] = ((bank_world[0] + open_world[0]) / 2, (bank_world[1] + open_world[1]) / 2)
    return SealedOpening(bearing_degrees, width_world, hectares, centre_world, seal_world,
                         math.dist(bank_world, open_world), bank_world, open_world)


def raise_separator_heap(document: MapDocument, base_world: tuple[float, float], arc: SeparatorArc,
                         region: np.ndarray, profile: relief_profile.ReliefProfile) -> None:
    """A heap of the reference's relief along the arc's run of the approach ring, inside region
    (relief_generator.draw_arc_heap_cells: a massif's outline and foot softening, SEPARATOR_HALF_DEPTH_WORLD either
    side of the ring) cresting HEAP_CROWN_HEIGHT_WORLD over the ground, through the agent height write; plates, roads,
    corridors and water are held as every relief edit holds them. Every cell it raised, foot too, is recorded.

    a heap raised at a fixed 45 degrees from the ring sector's own edge stood as a straight vertical face
    along the sector's outer arc, and only fit_base_approaches reshapes a separator."""
    span: relief_generator.ArcSpan = relief_generator.ArcSpan(
        playability.BASE_APPROACH_RADIUS_WORLD / shaping.CELL, arc.bearing_radians,
        arc.width_world / 2 / playability.BASE_APPROACH_RADIUS_WORLD, SEPARATOR_HALF_DEPTH_WORLD / shaping.CELL)
    base_cells: tuple[float, float] = (base_world[1] / shaping.CELL, base_world[0] / shaping.CELL)
    cells: np.ndarray = relief_generator.draw_arc_heap_cells(region, base_cells, span, profile, SEPARATOR_OUTLINE_SEED)
    flank_width_world: float = HEAP_CROWN_HEIGHT_WORLD / math.tan(math.radians(HEAP_FLANK_DEGREES))
    # No rock lumps: on a heap this small they cut saddles under the climb limit across its crown, and a lane walked
    # through it.
    body: np.ndarray = relief_generator.build_lone_heap_body(cells, profile, SEPARATOR_OUTLINE_SEED, flank_width_world)
    # The softened foot reaches past the drawn cells, but never past the playable bounds or onto a deck.
    heap_world: np.ndarray = np.where(region, HEAP_CROWN_HEIGHT_WORLD * body, 0.0)
    rows, cols = np.nonzero(heap_world > 0.0)
    window_rows: slice = slice(int(rows.min()), int(rows.max()) + 1)
    window_cols: slice = slice(int(cols.min()), int(cols.max()) + 1)
    rise_world: np.ndarray = heap_world[window_rows, window_cols]
    ground_world: np.ndarray = document.heights[window_rows, window_cols].astype(np.float64) * document.height_scale
    window: shaping.Window = shaping.Window(window_rows, window_cols, (rise_world > 0.0).astype(np.float32),
                                           ground_world + rise_world)
    heights_before: np.ndarray = document.heights[window_rows, window_cols].copy()
    _apply_window(document, hold_kept_ground(document, window), FIT_TITLE)
    raised: np.ndarray = np.zeros(cells.shape, dtype=bool)
    raised[window_rows, window_cols] = document.heights[window_rows, window_cols] != heights_before
    record_fitted_separator_cells(document, raised)


def grow_separator_woods(document: MapDocument, footprint: np.ndarray) -> None:
    """InfantryOnly woods over the footprint's Clear cells, off every stored land road's reach, as close_forest_ground
    closes woods; Steep, Water and every other code stay."""
    passability: np.ndarray = np.asarray(document.passability)
    roads: np.ndarray = playability.rasterize_land_route_reach(document, 0.0)
    woods: np.ndarray = footprint & ~roads & (passability == slope_rule.CLEAR)
    full: tuple[slice, slice] = (slice(0, passability.shape[0]), slice(0, passability.shape[1]))
    document._apply_plane("passability", *full,
                          np.where(woods, forest_ground.INFANTRY_ONLY_CODE, passability).astype(passability.dtype),
                          label=FIT_TITLE)


@dataclass(frozen=True)
class PlacedArc:
    arc: SeparatorArc
    is_closed: bool              # the ring reads blocked at the arc's centre after it was placed
    seat: str                    # SEAT_NONE, SEAT_CLIPPED or SEAT_FULL


def place_separator_arc(context: AgentContext, marker: base_backing.TeamMarker, arc: SeparatorArc,
                        rule: ApproachRule) -> PlacedArc:
    """Seat the arc's separator inside the playable bounds and off bridge decks: an earlier desert test's bases stood within
    600 of the edge (a fifth of each ring out of bounds), and a deck's ramp can be one of a base's approaches."""
    document: MapDocument = context.document
    separator_ground: np.ndarray = (reference.build_playable_mask(document)
                                    & ~river_crossings.rasterize_route_holds(document).deck_footprints)
    arc_cells: np.ndarray = build_arc_footprint(document.heights.shape, marker.position_world, arc)
    footprint: np.ndarray = arc_cells & separator_ground
    if not footprint.any():
        return PlacedArc(arc, False, SEAT_NONE)
    seat: str = SEAT_FULL if np.array_equal(footprint, arc_cells) else SEAT_CLIPPED
    if rule.separator_class == base_separators.SEPARATOR_CLASS_STEEP:
        raise_separator_heap(document, marker.position_world, arc, separator_ground, rule.heap_profile)
    else:
        grow_separator_woods(document, footprint)
    ring: np.ndarray = playability.sample_base_approach_ring(build_approach_crossable(document, context.provider),
                                                             marker.position_world)
    centre_sample: int = round(arc.bearing_radians / math.tau * ring.size) % ring.size
    return PlacedArc(arc, not bool(ring[centre_sample]), seat)


@dataclass(frozen=True)
class OpeningCut:
    """A gap planned through a closed run of the ring, for a base under the reference's fewest approaches."""
    bearing_radians: float
    width_world: float
    radii_world: tuple[float, float]           # the gap's inner and outer reach from the marker
    through: str                               # the blocker under most of its ring samples (CUTTABLE_BLOCKERS)
    crest_height_world: float                  # mean height of its ring cells before grading
    floor_heights_world: tuple[float, float]   # the ground at its inner and outer reach, graded between


@dataclass(frozen=True)
class PlacedCut:
    cut: OpeningCut
    is_open: bool                # the ring reads open (into the open map) at the gap's centre after it was opened


def list_cut_centres(blockers: np.ndarray, rule: ApproachRule) -> list[tuple[float, str]]:
    """(centre sample, main blocker) of each gap that fits a closed run's forest or heap stretch, leaving a separator
    of the reference's narrow width on both sides so the gap does not merge with the openings beside the run."""
    sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / blockers.size
    half_gap_samples: float = (rule.narrowest_opening_world / 2 + CUT_EDGE_MARGIN_WORLD) / sample_world
    keep_samples: float = rule.separator_width_world / sample_world
    centres: list[tuple[float, str]] = []
    for run_start, run_length in playability.list_ring_runs(blockers != ""):
        run_blockers: np.ndarray = blockers[(run_start + np.arange(run_length)) % blockers.size]
        # The sentinel keeps a stretch from wrapping round the run's ends.
        is_cuttable: np.ndarray = np.append(np.isin(run_blockers, CUTTABLE_BLOCKERS), False)
        for start, length in playability.list_ring_runs(is_cuttable):
            lowest: float = max(keep_samples, start) + half_gap_samples
            highest: float = min(run_length - keep_samples, start + length) - half_gap_samples
            if lowest > highest:
                continue
            centre: float = min(max(start + length / 2, lowest), highest)
            names, counts = np.unique(run_blockers[math.ceil(centre - half_gap_samples):
                                                   math.floor(centre + half_gap_samples)], return_counts=True)
            centres.append(((run_start + centre) % blockers.size, str(names[np.argmax(counts)])))
    return centres


def find_cut_reach_world(crossable: np.ndarray, open_ground: np.ndarray, base_world: tuple[float, float],
                         bearing_radians: float) -> tuple[float, float] | None:
    """Along the bearing, the radius of the nearest crossable cell inward of the ring and of the nearest open-map
    cell outward, each within OPENING_CUT_MAX_DEPTH_WORLD of the ring; None when either is farther (the gap would
    lead nowhere, an earlier run base 1's 'cut-off' opening, or start inside a massif)."""
    steps_world: np.ndarray = np.arange(0.0, OPENING_CUT_MAX_DEPTH_WORLD + shaping.CELL, shaping.CELL)
    reach_world: list[float] = []
    for radii_world, ground in ((playability.BASE_APPROACH_RADIUS_WORLD - steps_world, crossable),
                                (playability.BASE_APPROACH_RADIUS_WORLD + steps_world, open_ground)):
        columns: np.ndarray = np.rint((base_world[0] + radii_world * math.cos(bearing_radians)) / shaping.CELL)
        rows: np.ndarray = np.rint((base_world[1] + radii_world * math.sin(bearing_radians)) / shaping.CELL)
        is_on_grid: np.ndarray = ((columns >= 0) & (rows >= 0) & (columns < ground.shape[1])
                                  & (rows < ground.shape[0]))
        reached: np.ndarray = np.flatnonzero(is_on_grid)
        reached = reached[ground[rows[reached].astype(int), columns[reached].astype(int)]]
        if reached.size == 0:
            return None
        reach_world.append(float(radii_world[reached[0]]))
    return reach_world[0], reach_world[1]


def read_height_world_at(document: MapDocument, base_world: tuple[float, float], bearing_radians: float,
                         radius_world: float) -> float:
    column: int = round((base_world[0] + radius_world * math.cos(bearing_radians)) / shaping.CELL)
    row: int = round((base_world[1] + radius_world * math.sin(bearing_radians)) / shaping.CELL)
    return float(document.heights[row, column]) * document.height_scale


def plan_opening_cuts(context: AgentContext, marker: base_backing.TeamMarker,
                      rule: ApproachRule) -> list[OpeningCut]:
    """Every gap of the reference's narrowest opening a closed forest or heap run can take whose far side is the open
    map: woods first, then the lowest crest."""
    document: MapDocument = context.document
    base_world: tuple[float, float] = marker.position_world
    crossable: np.ndarray = build_approach_crossable(document, context.provider)
    probe: playability.RingProbe = playability.probe_base_approach_ring(crossable, base_world)
    # No open map beyond the ring: no gap can lead anywhere; list_fit_warnings reports the base as short.
    if probe.open_region == 0:
        return []
    blockers: np.ndarray = playability.classify_ring_blockers(
        crossable, np.asarray(document.passability), reference.build_playable_mask(document), base_world)
    ring_rows, ring_columns, _ = playability.locate_ring_cells(document.heights.shape, base_world, blockers.size)
    radius_world: float = playability.BASE_APPROACH_RADIUS_WORLD
    width_world: float = rule.narrowest_opening_world + 2 * CUT_EDGE_MARGIN_WORLD
    half_gap_samples: int = round(width_world / 2 / (math.tau * radius_world / blockers.size))
    cuts: list[OpeningCut] = []
    for centre_sample, through in list_cut_centres(blockers, rule):
        bearing_radians: float = centre_sample * math.tau / blockers.size
        reach_world: tuple[float, float] | None = find_cut_reach_world(
            crossable, probe.regions == probe.open_region, base_world, bearing_radians)
        if reach_world is None:
            continue
        gap_samples: np.ndarray = (round(centre_sample) + np.arange(-half_gap_samples, half_gap_samples + 1)) \
            % blockers.size
        crest_world: float = float(document.heights[ring_rows[gap_samples], ring_columns[gap_samples]].mean()
                                   * document.height_scale)
        floor_heights_world: tuple[float, float] = (
            read_height_world_at(document, base_world, bearing_radians, reach_world[0]),
            read_height_world_at(document, base_world, bearing_radians, reach_world[1]))
        cuts.append(OpeningCut(bearing_radians, width_world,
                               (min(reach_world[0], radius_world - SEPARATOR_HALF_DEPTH_WORLD),
                                max(reach_world[1], radius_world + SEPARATOR_HALF_DEPTH_WORLD)),
                               through, crest_world, floor_heights_world))
    return sorted(cuts, key=lambda cut: (cut.through != playability.BLOCKER_FOREST, cut.crest_height_world))


def build_cut_footprint(document: MapDocument, base_world: tuple[float, float], cut: OpeningCut) -> np.ndarray:
    """The gap's sector inside the playable bounds and off bridge decks."""
    sector: np.ndarray = forest_ground.build_ring_sector(
        document.heights.shape, base_world, cut.bearing_radians,
        cut.width_world / 2 / playability.BASE_APPROACH_RADIUS_WORLD, cut.radii_world)
    return (sector & reference.build_playable_mask(document)
            & ~river_crossings.rasterize_route_holds(document).deck_footprints)


def grade_cut_heights_world(document: MapDocument, base_world: tuple[float, float], cut: OpeningCut,
                            footprint: np.ndarray) -> np.ndarray:
    """The map's heights in world units with a gap through rock lowered to a floor graded evenly from the ground at
    its inner reach to the ground at its outer reach; nothing is raised, and a gap with no Steep cell (woods on flat
    ground) keeps its heights."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    if not np.any(footprint & (np.asarray(document.passability) == slope_rule.STEEP)):
        return heights_world
    distance_world: np.ndarray = forest_ground.measure_grid_distances_world(document.heights.shape, base_world)
    inner_world, outer_world = cut.radii_world
    along_ratio: np.ndarray = np.clip((distance_world - inner_world) / (outer_world - inner_world), 0.0, 1.0)
    floor_world: np.ndarray = (cut.floor_heights_world[0]
                               + along_ratio * (cut.floor_heights_world[1] - cut.floor_heights_world[0]))
    return np.where(footprint, np.minimum(heights_world, floor_world), heights_world)


def predict_cut_crossable(document: MapDocument, inputs: balance.BalanceInputs, footprint: np.ndarray,
                          graded_world: np.ndarray) -> np.ndarray:
    """The vehicle-crossable playable cells once the gap's woods are cleared and its heights graded, slope codes from
    the kernel's Reset rule on the stored heights the grade rounds to."""
    passability: np.ndarray = np.asarray(inputs.passability).copy()
    passability[footprint & (passability == forest_ground.INFANTRY_ONLY_CODE)] = slope_rule.CLEAR
    stored_heights: np.ndarray = np.rint(graded_world / document.height_scale).astype(document.heights.dtype)
    codes: np.ndarray = slope_rule.reset_slope_codes(passability, stored_heights)
    return (balance.crossable(codes, playability.APPROACH_CLASS, inputs.block_count > 0)
            & reference.build_playable_mask(document))


def lower_cut_heights(document: MapDocument, footprint: np.ndarray, graded_world: np.ndarray) -> None:
    """Write the graded heights over the footprint through the agent height write; plates, roads, corridors and water
    are held as every relief edit holds them."""
    rows, columns = np.nonzero(footprint & (graded_world < document.heights * document.height_scale))
    if rows.size == 0:
        return
    window_rows: slice = slice(int(rows.min()), int(rows.max()) + 1)
    window_columns: slice = slice(int(columns.min()), int(columns.max()) + 1)
    inside: np.ndarray = footprint[window_rows, window_columns]
    window: shaping.Window = shaping.Window(window_rows, window_columns, inside.astype(np.float32),
                                           graded_world[window_rows, window_columns])
    _apply_window(document, hold_kept_ground(document, window), FIT_TITLE)


def clear_cut_woods(document: MapDocument, footprint: np.ndarray) -> None:
    """The footprint's InfantryOnly cells take the slope rule's code (Clear, or Steep on a slope)."""
    passability: np.ndarray = np.asarray(document.passability)
    woods: np.ndarray = footprint & (passability == forest_ground.INFANTRY_ONLY_CODE)
    if not woods.any():
        return
    rule_codes: np.ndarray = slope_rule.reset_slope_codes(np.where(woods, slope_rule.CLEAR, passability),
                                                          document.heights)
    full: tuple[slice, slice] = (slice(0, passability.shape[0]), slice(0, passability.shape[1]))
    document._apply_plane("passability", *full, np.where(woods, rule_codes, passability).astype(passability.dtype),
                          label=FIT_TITLE)


def open_base_gap(context: AgentContext, marker: base_backing.TeamMarker, rule: ApproachRule,
                  approach_count: int) -> PlacedCut | None:
    """Open the first planned gap predicted to add an approach: its woods cleared, its rock graded under the climb
    limit. None when no gap is predicted to (the count message then names what closes the ring)."""
    document: MapDocument = context.document
    inputs: balance.BalanceInputs = balance.prepare(document, context.provider, playability.APPROACH_CLASS)
    assert inputs.passability is not None and inputs.block_count is not None, \
        "fit_base_approaches needs a readable passability grid"
    for cut in plan_opening_cuts(context, marker, rule):
        footprint: np.ndarray = build_cut_footprint(document, marker.position_world, cut)
        graded_world: np.ndarray = grade_cut_heights_world(document, marker.position_world, cut, footprint)
        predicted: np.ndarray = predict_cut_crossable(document, inputs, footprint, graded_world)
        predicted_count: int = playability.measure_base_approach(
            predicted, marker.team, marker.position_world, rule.sliver_max_width_world).approach_count
        if predicted_count <= approach_count:
            continue
        lower_cut_heights(document, footprint, graded_world)
        clear_cut_woods(document, footprint)
        ring: np.ndarray = playability.sample_base_approach_ring(
            build_approach_crossable(document, context.provider), marker.position_world)
        centre_sample: int = round(cut.bearing_radians / math.tau * ring.size) % ring.size
        return PlacedCut(cut, bool(ring[centre_sample]))
    return None


def measure_base_openings(context: AgentContext, marker: base_backing.TeamMarker, rule: ApproachRule,
                          exits_degrees: tuple[float, ...]) -> tuple[playability.BaseApproach, list[RingOpening]]:
    """The base's approaches with what closes each blocked run of its ring, and its openings."""
    document: MapDocument = context.document
    crossable: np.ndarray = build_approach_crossable(document, context.provider)
    ring: np.ndarray = playability.sample_base_approach_ring(crossable, marker.position_world)
    closed_runs: tuple[playability.ClosedRun, ...] = playability.list_closed_runs(
        crossable, np.asarray(document.passability), reference.build_playable_mask(document), marker.position_world)
    measured: playability.BaseApproach = replace(playability.measure_base_approach(
        crossable, marker.team, marker.position_world, rule.sliver_max_width_world), closed_runs=closed_runs)
    return measured, list_ring_openings(ring, exits_degrees, rule.sliver_max_width_world)


@dataclass(frozen=True)
class BaseFit:
    team: int
    exits_degrees: tuple[float, ...]
    before: playability.BaseApproach
    after: playability.BaseApproach
    placed: tuple[PlacedArc, ...]
    sealed: tuple[SealedOpening, ...]
    openings_after: tuple[RingOpening, ...]
    cuts: tuple[PlacedCut, ...] = ()
    exits: tuple[RoadExit, ...] = ()                  # the carved exit roads behind exits_degrees
    unapplied_plan_exits: tuple[RoadExit, ...] = ()   # a stored plan's exits fit ignored: no carved road follows them


@dataclass(frozen=True)
class SplitPass:
    placed: tuple[PlacedArc, ...]
    measured: playability.BaseApproach
    openings: tuple[RingOpening, ...]


def split_short_base(context: AgentContext, marker: base_backing.TeamMarker, rule: ApproachRule,
                     exits_degrees: tuple[float, ...]) -> SplitPass:
    """Split the base's widest openings until it has the reference's fewest approaches or no opening can be split;
    fit_base runs it after closing, shape_reference_relief after seating (split_short_bases)."""
    measured: playability.BaseApproach
    measured, openings = measure_base_openings(context, marker, rule, exits_degrees)
    placed: list[PlacedArc] = []
    # Each split adds at most one approach, so the shortfall bounds the splits.
    for _ in range(max(rule.count_range[0] - measured.approach_count, 0)):
        arc: SeparatorArc | None = plan_split_arc(openings, rule)
        if arc is None:
            break
        placed.append(place_separator_arc(context, marker, arc, rule))
        measured, openings = measure_base_openings(context, marker, rule, exits_degrees)
    return SplitPass(tuple(placed), measured, tuple(openings))


def split_short_bases(context: AgentContext, rule: ApproachRule) -> tuple[BaseFit, ...]:
    """fit's split pass for each Team base under the reference's fewest approaches, for shape_reference_relief's
    last step;
    exits are carved roads only, as fit reads them. Writes through the open undo step; no closing or gaps."""
    fits: list[BaseFit] = []
    for marker in base_backing.read_team_markers(context.document, context.provider):
        exits: CarvedExits = read_carved_base_exits(context.document, marker.position_world)
        before, _ = measure_base_openings(context, marker, rule, exits.exits_degrees)
        if before.approach_count >= rule.count_range[0]:
            continue
        split: SplitPass = split_short_base(context, marker, rule, exits.exits_degrees)
        fits.append(BaseFit(marker.team, exits.exits_degrees, before, split.measured, split.placed, (),
                            split.openings, exits=exits.exits))
    return tuple(fits)


def fit_base(context: AgentContext, marker: base_backing.TeamMarker, rule: ApproachRule) -> BaseFit:
    """Close the base's slivers and surplus openings, split until it has the reference's fewest approaches or no
    opening can be split, then open gaps until it has them or no gap adds one. Exits are carved roads only: a stored
    plan's exit no road was carved from is ignored and reported."""
    carved_exits: CarvedExits = read_carved_base_exits(context.document, marker.position_world)
    exits_degrees: tuple[float, ...] = carved_exits.exits_degrees
    before, openings = measure_base_openings(context, marker, rule, exits_degrees)
    placed: list[PlacedArc] = [place_separator_arc(context, marker, arc, rule)
                               for arc in plan_closing_arcs(openings, rule)]
    split: SplitPass = split_short_base(context, marker, rule, exits_degrees)
    placed.extend(split.placed)
    measured: playability.BaseApproach = split.measured
    openings = list(split.openings)
    cuts: list[PlacedCut] = []
    # Each gap adds at most one approach; a gap that did not open (held ground in it) would be planned again.
    for _ in range(max(rule.count_range[0] - measured.approach_count, 0)):
        cut: PlacedCut | None = open_base_gap(context, marker, rule, measured.approach_count)
        if cut is None:
            break
        cuts.append(cut)
        measured, openings = measure_base_openings(context, marker, rule, exits_degrees)
        if not cut.is_open:
            break
    crossable: np.ndarray = build_approach_crossable(context.document, context.provider)
    return BaseFit(marker.team, exits_degrees, before, measured, tuple(placed),
                   tuple(find_sealed_openings(crossable, marker.position_world)), tuple(openings), tuple(cuts),
                   carved_exits.exits, carved_exits.unapplied_plan_exits)


def find_arc_over(opening: RingOpening, placed: tuple[PlacedArc, ...]) -> PlacedArc | None:
    """The placed separator whose arc covers the opening's centre, if any."""
    centre_radians: float = opening.bearing_radians_at(opening.length_samples / 2)
    for candidate in placed:
        offset_radians: float = abs((centre_radians - candidate.arc.bearing_radians + math.pi) % math.tau - math.pi)
        if offset_radians <= candidate.arc.width_world / 2 / playability.BASE_APPROACH_RADIUS_WORLD:
            return candidate
    return None


def describe_sliver_cause(opening: RingOpening, placed: tuple[PlacedArc, ...]) -> str:
    """Why fit left this sliver open."""
    if opening.has_exit:
        return "it holds a stored exit road, which keeps its way out; move that road's exit"
    arc: PlacedArc | None = find_arc_over(opening, placed)
    if arc is None:
        return "it opened after the separators were placed; run fit_base_approaches again"
    if arc.seat == SEAT_NONE:
        return ("it stands outside the playable bounds or on a bridge deck, where no separator is seated; close it "
                "by hand")
    if arc.seat == SEAT_CLIPPED:
        return ("its separator was cut short at the playable bounds or a bridge deck; close the rest by hand inside "
                "the bounds")
    return "its separator stands on held ground (a plate, road corridor or water); close it by hand"


def list_sliver_warnings(fit: BaseFit) -> list[str]:
    warnings: list[str] = []
    for opening in fit.openings_after:
        if not opening.is_sliver:
            continue
        bearing_degrees: float = (math.degrees(opening.bearing_radians_at(opening.length_samples / 2))
                                  % sites.FULL_TURN_DEGREES)
        warnings.append(f"Base {fit.team} keeps a sliver opening {opening.width_world:.0f} world units wide at "
                        f"bearing {bearing_degrees:.0f}: {describe_sliver_cause(opening, fit.placed)}.")
    return warnings


def describe_split_cause(fit: BaseFit, rule: ApproachRule) -> str:
    """Why no opening split: none wide enough, or the exit roads crossing every split point of one that is."""
    blocked: list[BlockedSplit] = find_blocked_splits(fit.openings_after, rule, fit.exits)
    if not blocked:
        return (f"no opening was wide enough to split into two of at least {rule.narrowest_opening_world:.0f}")
    clearance_world: float = rule.separator_width_world / 2 + base_separators.EXIT_CLEARANCE_WORLD
    causes: list[str] = []
    for split in blocked:
        opening: RingOpening = split.opening
        bearing_degrees: float = (math.degrees(opening.bearing_radians_at(opening.length_samples / 2))
                                  % sites.FULL_TURN_DEGREES)
        roads: str = " and ".join(f"exit road {road_exit.road} at bearing {road_exit.bearing_degrees:.0f}"
                                  for road_exit in split.blocking_exits)
        causes.append(f"its {opening.width_world:.0f}-wide opening centred at bearing {bearing_degrees:.0f} could "
                      f"split into two of at least {rule.narrowest_opening_world:.0f}, but {roads} crosses every "
                      f"split point (a separator keeps {clearance_world:.0f} world units clear of an exit); route "
                      "that road out of the opening's split point and run fit_base_approaches again")
    return "; ".join(causes)


def list_short_count_warnings(fit: BaseFit, rule: ApproachRule) -> list[str]:
    low, high = rule.count_range
    if fit.after.approach_count >= low:
        return []
    return [f"Base {fit.team} has {fit.after.approach_count} approaches against the reference's {low}-{high}: "
            f"{describe_split_cause(fit, rule)}; and no gap of at least {rule.narrowest_opening_world:.0f} through "
            f"{' or '.join(CUTTABLE_BLOCKERS)} reaches the open map within {OPENING_CUT_MAX_DEPTH_WORLD:g} world "
            f"units of the ring. Its ring is closed at {playability.describe_closed_runs(fit.after.closed_runs)}."]


def list_stale_plan_warnings(fit: BaseFit) -> list[str]:
    if not fit.unapplied_plan_exits:
        return []
    exits: str = ", ".join(f"{road_exit.road} at bearing {road_exit.bearing_degrees:.0f}"
                           for road_exit in fit.unapplied_plan_exits)
    return [f"Base {fit.team}: the stored layout plan's exits ({exits}) follow no carved road, so fit ignored them; "
            "the plan is stale: call plan_layout again once the approaches are fitted, then apply_layout."]


def list_fit_warnings(fit: BaseFit, rule: ApproachRule) -> list[str]:
    warnings: list[str] = [*list_stale_plan_warnings(fit), *list_sliver_warnings(fit)]
    low, high = rule.count_range
    if fit.after.approach_count > high:
        warnings.append(f"Base {fit.team} has {fit.after.approach_count} approaches against the reference's "
                        f"{low}-{high}: no opening without an exit road was left to close.")
    warnings.extend(list_short_count_warnings(fit, rule))
    for cut in fit.cuts:
        if not cut.is_open:
            bearing_degrees: float = math.degrees(cut.cut.bearing_radians) % sites.FULL_TURN_DEGREES
            warnings.append(f"Base {fit.team}'s gap at bearing {bearing_degrees:.0f} through {cut.cut.through} did "
                            "not open the ring: held ground (a plate, road corridor or water) stands in it.")
    for placed in fit.placed:
        if not placed.is_closed:
            bearing_degrees: float = math.degrees(placed.arc.bearing_radians) % sites.FULL_TURN_DEGREES
            warnings.append(f"Base {fit.team}'s {placed.arc.reason} separator at bearing {bearing_degrees:.0f} "
                            "did not block the ring: it stands on held ground (a plate, road, corridor, water or "
                            "bridge deck).")
    for sealed in fit.sealed:
        warnings.append(
            f"Base {fit.team}'s opening at bearing {sealed.bearing_degrees:.0f} ({sealed.width_world:.0f} wide) leads "
            f"into a {sealed.compartment_hectares:.0f} ha pocket centred at "
            f"{[round(value) for value in sealed.compartment_centre_world]}, cut off from the open map, so it is not "
            f"an approach and no regrade of the ring makes it one; its thinnest seal is at "
            f"{[round(value) for value in sealed.seal_world]} (barrier {sealed.seal_width_world:.0f} wide); a "
            f"crossing (place_bridge) from the bank at {[round(value) for value in sealed.crossing_bank_world]} to "
            f"{[round(value) for value in sealed.open_bank_world]} opens it.")
    return warnings


def describe_base_approach(measured: playability.BaseApproach) -> dict[str, object]:
    return {"count": measured.approach_count,
            "opening_widths_world": [round(width, ROUND_DIGITS) for width in measured.opening_widths_world],
            "sliver_widths_world": [round(width, ROUND_DIGITS) for width in measured.sliver_widths_world]}


def describe_fit(fit: BaseFit) -> dict[str, object]:
    return {"team": fit.team, "exit_bearings_degrees": [round(bearing) for bearing in fit.exits_degrees],
            "unapplied_plan_exit_bearings_degrees": [round(road_exit.bearing_degrees)
                                                     for road_exit in fit.unapplied_plan_exits],
            "before": describe_base_approach(fit.before), "after": describe_base_approach(fit.after),
            "separators": [{"reason": placed.arc.reason,
                            "bearing_degrees": round(math.degrees(placed.arc.bearing_radians)
                                                     % sites.FULL_TURN_DEGREES),
                            "width_world": round(placed.arc.width_world), "is_closed": placed.is_closed}
                           for placed in fit.placed],
            "opening_cuts": [{"bearing_degrees": round(math.degrees(placed.cut.bearing_radians)
                                                       % sites.FULL_TURN_DEGREES),
                              "width_world": round(placed.cut.width_world), "through": placed.cut.through,
                              "radii_world": [round(radius) for radius in placed.cut.radii_world],
                              "is_open": placed.is_open}
                             for placed in fit.cuts],
            "sealed_openings": [asdict(sealed) for sealed in fit.sealed]}


def _prepare_fit_base_approaches(context: AgentContext, arguments: dict[str, object]) -> None:
    if context.document.kind == "land":
        _PREPARED_RULES[context.document] = read_approach_rule(context)


def fit_base_approaches(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    document: MapDocument = require_land(context)
    rule: ApproachRule = _PREPARED_RULES.pop(document, None) or read_approach_rule(context)
    markers: tuple[base_backing.TeamMarker, ...] = base_backing.read_team_markers(document, context.provider)
    if not markers:
        raise AgentToolError("fit_base_approaches needs the Team base markers: place them (place_marker kind team)")
    heights_before: np.ndarray = document.heights.copy()
    passability_before: np.ndarray = np.asarray(document.passability).copy()
    fits: list[BaseFit] = [fit_base(context, marker, rule) for marker in markers]
    changed: int = int(np.count_nonzero((document.heights != heights_before)
                                        | (np.asarray(document.passability) != passability_before)))
    warnings: list[str] = [warning for fit in fits for warning in list_fit_warnings(fit, rule)]
    counts: str = ", ".join(f"base {fit.team} {fit.before.approach_count} -> {fit.after.approach_count}"
                            for fit in fits)
    reported_rule: dict[str, object] = {name: value for name, value in asdict(rule).items() if name != "heap_profile"}
    data: dict[str, object] = {"changed": changed,
                               "rule": {**reported_rule, "sliver_max_width_world": rule.sliver_max_width_world},
                               "bases": [describe_fit(fit) for fit in fits]}
    if warnings:
        data["warnings"] = warnings
    return ToolResult(f"{FIT_TITLE} ({rule.separator_class} separators, {rule.source}): {counts}; "
                      f"learned range {rule.count_range[0]}-{rule.count_range[1]}", data,
                      warning="; ".join(warnings) or None)


def register_base_approach_tools() -> None:
    register(ToolSpec("fit_base_approaches", FIT_TITLE,
        "Land, after relief and again after routes (apply_layout), before forest: fit each Team base's approaches, "
        "the openings on a ring "
        f"at {playability.BASE_APPROACH_RADIUS_WORLD:g} world units that lead into the open map, to the planet "
        "reference. An opening under half the reference's narrowest is a sliver and never counts. Closes every "
        "sliver, and the narrowest openings past the reference's most approaches, that no stored exit road crosses; "
        "splits the widest opening of a base under the reference's fewest, the separator's centre scanned across the "
        "run, both sides at least the reference's narrowest opening and clear of every carved exit road (a stored "
        "plan's exit no road was carved from is ignored and the plan reported stale). When nothing splits, "
        "opens a gap of the reference's narrowest opening through a closed run of woods (cleared) or heap (lowered "
        "under the climb limit), woods first then the lowest crest, only where the gap leads to the open map within "
        f"{OPENING_CUT_MAX_DEPTH_WORLD:g} world units of the ring. Separators follow "
        "the reference's class: a steep heap (relief edit, plates, roads and corridors held) or a woods arc "
        "(InfantryOnly passability off the roads), always inside the playable bounds and off bridge decks (a deck "
        "ramp can be an approach). Reports each base's count before and after, every separator and whether it "
        "blocked the ring, every opened gap, what closes each blocked run of a ring left short and the exit road "
        "that blocks a split, and each opening leading into a pocket cut off from the open map (not an approach; no "
        "regrade makes it one) with its centre, seal and the bank a crossing (place_bridge) would start from. One "
        "undo step.",
        {"type": "object", "additionalProperties": False, "properties": {}},
        True, fit_base_approaches, prepare=_prepare_fit_base_approaches))
