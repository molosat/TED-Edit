"""The route layer's learned profile: what a land map's trail web looks like, in numbers.

Owns RouteProfile and measuring it from a painted trail mask: cleaning the painted web (gaps, speck holes, stray
pieces), pruning its thinned skeleton, and reading widths, junctions, dead ends, enclosed cells, coverage, slope, heap
overlap and the bright core trail slot. It does not choose the trail slots or thin the web (census.measure_route_layer
does, with reference.find_trail_slot_mask and regularity.thin_road_mask), plan trails (layout_planner) or judge them
(census).
Also owns the purpose census (PurposeProfile): what each trail end and junction serves, which places the trails reach,
how they sit in the terrain, and the passable-corridor graph. Finding the places and corridors is
reference.read_destination_map's and reference.find_corridor_skeleton's job; this module only measures against them.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import heapq
import math

import numpy as np

from tededit import shaping
from . import relief_raster

HECTARE_SQUARE_WORLD = 10_000.0
SQUARE_KILOMETRE_SQUARE_WORLD = 1_000_000.0
METRES_PER_KILOMETRE = 1_000.0
# Texture blending leaves one-vertex gaps across painted trails; closing them keeps one trail one piece.
TRAIL_GAP_CLOSE_STEPS = 1
# Holes in the painted web under this area are specks of base texture, not cells the trails enclose (shipped Endor:
# 92 raw holes, 83 of them under 0.6 ha; its real cells are 5-173 ha).
MIN_ENCLOSED_CELL_HECTARES = 1.0
# Trail pieces holding less than this share of the painted trail cells are stray paint (a sand ring on a pond shore,
# a dirt fleck), not part of the web (shipped Endor: 92% of its trail in one piece).
MIN_WEB_PIECE_SHARE = 0.05
# Skeleton branches shorter than this are ripples of a ragged trail edge, not side trails (shipped Endor p50 width 80).
MIN_TRAIL_BRANCH_WORLD = 100.0
# Branch points closer than this are one junction: a wide crossing thins to two nearby branch points.
JUNCTION_MERGE_WORLD = 80.0
# An enclosed hole this much under water is a pond inside a shore ring (sink_ponds paints shores in trail slots), not
# a cell between trails; shipped Endor's cell with its largest pond is 19% water.
POND_HOLE_MIN_WATER_SHARE = 0.3
# A cell whose ring lies at least this much on recorded base plates (or district areas) is unpainted ground inside a
# pad, not a cell between trails (three 1.0-1.3 ha holes ringed wholly by plates; its real cells
# 0-0.22 plate).
PAD_HOLE_MIN_RING_PLATE_SHARE = 0.5
# Width of the ring read around each cell, in vertices: wide enough to step over the web's ragged edge.
CELL_RING_STEPS = 2
# A cell this many vertices from the playable edge touches the outside, so it is not enclosed.
PLAYABLE_EDGE_BAND_STEPS = 2
WIDTH_PERCENTILES: tuple[float, float] = (50.0, 90.0)
ENCLOSED_CELL_PERCENTILES: tuple[float, float] = (50.0, 90.0)
# The core slot is the trail slot that sits deepest in the web: its mean inset from the web edge is at least this
# many times the other trail slots' (shipped Endor: Temperate_Sand inside SmoothDirt).
CORE_MIN_INSET_RATIO = 1.3
# Neighbours of a cell in ring order (north first, clockwise), for the crossing number of a skeleton cell.
RING_STEPS: tuple[tuple[int, int], ...] = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
DEAD_END_CROSSINGS = 1
JUNCTION_MIN_CROSSINGS = 3
# Coverage: how far the open ground lies from the web. Shipped Endor's even lattice leaves its dry playable ground at
# most 422 units from a trail at this percentile; a web bunched between the bases leaves 700-950.
COVERAGE_GAP_PERCENTILE = 90.0
# The rim band reaches this share of the playable short side in from the playable edge. Shipped Endor paints its band
# as densely as its inner area (0.98), because its through routes run out to the rim; a web bunched between the bases
# paints its band at 0.4-0.5 of its inner density.
RIM_BAND_SIDE_RATIO = 1.0 / 6.0


@dataclass(frozen=True)
class RouteProfile:
    """One land map's trail web; a map without a web measures zeros, no loops and no core slot."""
    trail_share: float                         # share of the playable area painted with trail slots in the web
    width_p50_world: float                     # WIDTH_PERCENTILES of the painted width along the skeleton
    width_p90_world: float
    junctions_per_km: float                    # branch points per km of pruned skeleton
    dead_ends_per_km: float                    # skeleton ends per km of pruned skeleton
    enclosed_cells_per_km2: float              # cells of at least MIN_ENCLOSED_CELL_HECTARES per playable square km
    enclosed_cell_hectares: tuple[float, float]  # ENCLOSED_CELL_PERCENTILES of enclosed cell areas; (0, 0) without
    mean_route_slope_degrees: float            # mean slope under the web
    heap_overlap_share: float                  # share of the web on heap (outcrop) ground
    has_loops: bool                            # the web encloses at least one cell
    core_texture: str                          # the trail slot that runs down the middle of the web; "" without
    core_width_ratio: float                    # median core strip width over trail width where the core runs
    core_skeleton_share: float                 # share of the skeleton that carries the core
    # Artificial loops under the shared shipped-face rule (regularity.find_closed_routes, filled by census).
    # Connected Endor landform/clearing faces pass; circular or oversized individual faces do not.
    ring_road_count: int = 0
    coverage_gap_p90_world: float = 0.0        # COVERAGE_GAP_PERCENTILE of dry playable ground's distance to the web
    rim_share_ratio: float = 0.0               # web share of the rim band (RIM_BAND_SIDE_RATIO) over the inner area's


NO_ROUTE_PROFILE = RouteProfile(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (0.0, 0.0), 0.0, 0.0, False, "", 0.0, 0.0)


def _hectares_to_cells(hectares: float) -> int:
    return round(hectares * HECTARE_SQUARE_WORLD / shaping.CELL ** 2)


def clean_trail_web(trail: np.ndarray, playable: np.ndarray) -> np.ndarray:
    """The painted trail mask with blend gaps closed, speck holes filled and stray pieces dropped."""
    closed: np.ndarray = relief_raster.shrink_mask(relief_raster.grow_mask(trail, TRAIL_GAP_CLOSE_STEPS),
                                                   TRAIL_GAP_CLOSE_STEPS) & playable
    holes: np.ndarray
    holes, _ = relief_raster.label_components(~closed)
    hole_cells: np.ndarray = np.bincount(holes.ravel())
    is_speck: np.ndarray = (holes > 0) & (hole_cells[holes] < _hectares_to_cells(MIN_ENCLOSED_CELL_HECTARES))
    web: np.ndarray = closed | is_speck
    return relief_raster.drop_small_components(web, math.ceil(MIN_WEB_PIECE_SHARE * web.sum()))


def _ring_neighbours(skeleton: np.ndarray) -> list[np.ndarray]:
    padded: np.ndarray = np.pad(skeleton, 1)
    return [padded[1 + row_step:padded.shape[0] - 1 + row_step, 1 + col_step:padded.shape[1] - 1 + col_step]
            for row_step, col_step in RING_STEPS]


def count_crossings(skeleton: np.ndarray) -> np.ndarray:
    """Per skeleton cell, the off-to-on steps around its eight neighbours: 1 at an end, 2 along a line, 3+ at a branch
    point. Unlike a neighbour count it reads a staircase as a line."""
    ring: list[np.ndarray] = _ring_neighbours(skeleton)
    crossings: np.ndarray = sum((~ring[index] & ring[(index + 1) % len(ring)]).astype(np.int32)
                                for index in range(len(ring)))
    return np.where(skeleton, crossings, 0)


def prune_spurs(skeleton: np.ndarray) -> np.ndarray:
    """skeleton without branches shorter than MIN_TRAIL_BRANCH_WORLD. Ends are eaten back that far, then only the
    surviving ends grow back along the old skeleton, so short spurs off a junction stay gone."""
    steps: int = round(MIN_TRAIL_BRANCH_WORLD / shaping.CELL)
    pruned: np.ndarray = skeleton.copy()
    for _ in range(steps):
        is_loose: np.ndarray = pruned & (count_crossings(pruned) <= DEAD_END_CROSSINGS)
        if not is_loose.any():
            break
        pruned &= ~is_loose
    regrown: np.ndarray = pruned & (count_crossings(pruned) == DEAD_END_CROSSINGS)
    for _ in range(steps):
        padded: np.ndarray = np.pad(regrown, 1)
        reach: np.ndarray = np.logical_or.reduce([padded[1 + row_step:padded.shape[0] - 1 + row_step,
                                                         1 + col_step:padded.shape[1] - 1 + col_step]
                                                  for row_step, col_step in RING_STEPS])
        regrown |= reach & skeleton & ~pruned
    return pruned | regrown


def count_junctions(skeleton: np.ndarray) -> int:
    """Branch points of skeleton, those within JUNCTION_MERGE_WORLD counted once."""
    branch_points: np.ndarray = count_crossings(skeleton) >= JUNCTION_MIN_CROSSINGS
    merge_steps: int = max(1, round(JUNCTION_MERGE_WORLD / shaping.CELL / 2))
    labels: np.ndarray
    labels, _ = relief_raster.label_components(relief_raster.grow_mask(branch_points, merge_steps))
    return len(np.unique(labels[branch_points]))


def measure_enclosed_cells_hectares(web: np.ndarray, playable: np.ndarray, water: np.ndarray,
                                    recorded_plates: np.ndarray | None = None) -> list[float]:
    """Areas of the playable ground the web closes off from the playable edge, leaving out pond holes (at least
    POND_HOLE_MIN_WATER_SHARE water): a shore ring painted in a trail slot holds a pond, not ground between trails.
    Also leaves out pad holes, cells ringed by recorded_plates (PAD_HOLE_MIN_RING_PLATE_SHARE); shipped maps
    record none."""
    ground: np.ndarray = playable & ~web
    labels: np.ndarray
    labels, _ = relief_raster.label_components(ground)
    edge_band: np.ndarray = playable & ~relief_raster.shrink_mask(playable, PLAYABLE_EDGE_BAND_STEPS)
    open_labels: np.ndarray = np.unique(labels[edge_band | ~playable])
    cell_counts: np.ndarray = np.bincount(labels.ravel())
    water_counts: np.ndarray = np.bincount(labels[water], minlength=len(cell_counts))
    is_pond_hole: np.ndarray = water_counts >= POND_HOLE_MIN_WATER_SHARE * cell_counts
    min_cells: int = _hectares_to_cells(MIN_ENCLOSED_CELL_HECTARES)
    enclosed: list[int] = [label for label in range(1, len(cell_counts))
                           if label not in open_labels and cell_counts[label] >= min_cells and not is_pond_hole[label]]
    if recorded_plates is not None:
        enclosed = [label for label in enclosed if not _is_pad_hole(labels == label, web, recorded_plates)]
    return [float(cell_counts[label]) * shaping.CELL ** 2 / HECTARE_SQUARE_WORLD for label in enclosed]


def _is_pad_hole(cell: np.ndarray, web: np.ndarray, recorded_plates: np.ndarray) -> bool:
    ring: np.ndarray = relief_raster.grow_mask(cell, CELL_RING_STEPS) & web
    return bool(ring.any()) and float(recorded_plates[ring].mean()) >= PAD_HOLE_MIN_RING_PLATE_SHARE


def measure_coverage_gap_world(web: np.ndarray, playable: np.ndarray, water: np.ndarray, cell_world: float) -> float:
    """COVERAGE_GAP_PERCENTILE of the distance from dry playable ground to the nearest web cell; cell_world is the
    grid spacing, so the planner's coarse grid and a map's vertices measure alike."""
    ground: np.ndarray = playable & ~web & ~water
    if not ground.any():
        return 0.0
    distance_world: np.ndarray = relief_raster.measure_distance_cells(web & playable) * cell_world
    return float(np.percentile(distance_world[ground], COVERAGE_GAP_PERCENTILE))


def find_rim_band(playable: np.ndarray) -> np.ndarray:
    """Playable cells within RIM_BAND_SIDE_RATIO of the playable short side of its edge."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(playable)
    short_side_cells: int = min(int(rows.max() - rows.min()), int(cols.max() - cols.min())) + 1
    # Padding counts the grid's own edge as outside, for a playable area that reaches it.
    edge_distance_cells: np.ndarray = relief_raster.measure_distance_cells(np.pad(~playable, 1, constant_values=True))
    return playable & (edge_distance_cells[1:-1, 1:-1] <= RIM_BAND_SIDE_RATIO * short_side_cells)


def measure_rim_share_ratio(web: np.ndarray, playable: np.ndarray) -> float:
    """The web's share of the rim band (find_rim_band) over its share of the inner area: near 1 for a web that
    spreads to the rim, well under for one bunched in the middle."""
    is_rim: np.ndarray = find_rim_band(playable)
    inner: np.ndarray = playable & ~is_rim
    inner_share: float = float(web[inner].mean()) if inner.any() else 0.0
    if inner_share == 0:
        return 0.0
    return float(web[is_rim].mean()) / inner_share


@dataclass(frozen=True)
class CoreSlot:
    texture: str
    width_ratio: float
    skeleton_share: float


NO_CORE_SLOT = CoreSlot("", 0.0, 0.0)


def measure_core_slot(web: np.ndarray, skeleton: np.ndarray, layers: np.ndarray,
                      trail_slot_names: dict[int, str]) -> CoreSlot:
    """The trail slot that runs down the middle of the web (CORE_MIN_INSET_RATIO), its strip width over the trail
    width, and the share of the skeleton it covers; NO_CORE_SLOT with fewer than two trail slots or no clear core."""
    inset_cells: np.ndarray = relief_raster.measure_distance_cells(~web)
    insets: dict[int, float] = {slot: float(inset_cells[web & (layers == slot)].mean())
                                for slot in trail_slot_names if (web & (layers == slot)).any()}
    if len(insets) < 2:
        return NO_CORE_SLOT
    core_slot: int = max(insets, key=insets.__getitem__)
    other_inset: float = max(inset for slot, inset in insets.items() if slot != core_slot)
    if insets[core_slot] < CORE_MIN_INSET_RATIO * other_inset:
        return NO_CORE_SLOT
    core: np.ndarray = web & (layers == core_slot)
    core_skeleton: np.ndarray = skeleton & core
    if not core_skeleton.any():
        return NO_CORE_SLOT
    core_width_cells: np.ndarray = relief_raster.measure_distance_cells(~core)[core_skeleton]
    trail_width_cells: np.ndarray = inset_cells[core_skeleton]
    return CoreSlot(trail_slot_names[core_slot], float(np.median(core_width_cells / trail_width_cells)),
                    float(core_skeleton.sum() / skeleton.sum()))


def measure_route_profile(painted: np.ndarray, web: np.ndarray, thinned_web: np.ndarray, trail_share: float,
                          heights_world: np.ndarray, playable: np.ndarray, water: np.ndarray, outcrops: np.ndarray,
                          layers: np.ndarray, trail_slot_names: dict[int, str],
                          recorded_plates: np.ndarray | None = None) -> RouteProfile:
    """The route layer of a map. painted is the trail-slot mask, web its clean_trail_web, thinned_web the web's
    one-cell skeleton, trail_share the painted web's share of the playable area, outcrops the heap ground,
    trail_slot_names the trail slots by index and recorded_plates the base plates and district areas the agent
    recorded (reference.protected_plate_mask). Widths read the paint itself: the cleaned web's filled specks would
    widen them."""
    if trail_share == 0 or not web.any():
        return NO_ROUTE_PROFILE
    skeleton: np.ndarray = prune_spurs(thinned_web)
    length_km: float = float(skeleton.sum()) * shaping.CELL / METRES_PER_KILOMETRE
    playable_km2: float = float(playable.sum()) * shaping.CELL ** 2 / SQUARE_KILOMETRE_SQUARE_WORLD
    widths_world: np.ndarray = (relief_raster.measure_distance_cells(~painted)[skeleton & painted]
                                * 2 * shaping.CELL)
    width_p50_world: float
    width_p90_world: float
    width_p50_world, width_p90_world = (float(value) for value in np.percentile(widths_world, WIDTH_PERCENTILES))
    cells_hectares: list[float] = measure_enclosed_cells_hectares(web, playable, water, recorded_plates)
    cell_percentiles_hectares: tuple[float, float] = (0.0, 0.0)
    if cells_hectares:
        low_hectares, high_hectares = (float(value) for value in np.percentile(cells_hectares, ENCLOSED_CELL_PERCENTILES))
        cell_percentiles_hectares = (low_hectares, high_hectares)
    core: CoreSlot = measure_core_slot(web, skeleton, layers, trail_slot_names)
    slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    return RouteProfile(
        trail_share=trail_share, width_p50_world=width_p50_world, width_p90_world=width_p90_world,
        junctions_per_km=count_junctions(skeleton) / length_km,
        dead_ends_per_km=float((count_crossings(skeleton) == DEAD_END_CROSSINGS).sum()) / length_km,
        enclosed_cells_per_km2=len(cells_hectares) / playable_km2, enclosed_cell_hectares=cell_percentiles_hectares,
        mean_route_slope_degrees=float(slopes_degrees[web].mean()),
        heap_overlap_share=float((web & outcrops).sum() / web.sum()), has_loops=bool(cells_hectares),
        core_texture=core.texture, core_width_ratio=core.width_ratio, core_skeleton_share=core.skeleton_share,
        coverage_gap_p90_world=measure_coverage_gap_world(web, playable, water, shaping.CELL),
        rim_share_ratio=measure_rim_share_ratio(web, playable))


# Purpose census. Place kinds, in the
# priority a trail end or junction takes its label by when it serves several.
PLACE_BASE = "base"
PLACE_CAPTURE = "capture"
PLACE_REINFORCEMENT = "reinforcement"
PLACE_PAD = "pad"
PLACE_STRUCTURE = "structure"
PLACE_POND = "pond"
PLACE_RIM_EXIT = "rim_exit"
PLACE_OVERLOOK = "overlook"
PLACE_POCKET = "pocket"
PLACE_CLEARING = "clearing"
PLACE_PROP_CLUSTER = "prop_cluster"
PLACE_KINDS: tuple[str, ...] = (PLACE_BASE, PLACE_CAPTURE, PLACE_REINFORCEMENT, PLACE_PAD, PLACE_STRUCTURE, PLACE_POND,
                                PLACE_RIM_EXIT, PLACE_OVERLOOK, PLACE_POCKET, PLACE_CLEARING, PLACE_PROP_CLUSTER)
# The label of a trail node that serves no place; shipped Endor has none among its 31 dead ends.
NO_PLACE_LABEL = "none"
# The one painted-network rule (the route profile, the purpose census, plan_layout's learned share and the paint
# census's trail mask all read it): the cleaned trail web covers at least this share of the playable area and this
# share of it lies in pieces whose pruned skeleton runs at least TRAIL_NETWORK_MIN_PIECE_WORLD. Long pieces, not one
# piece: Felucia's sand web is three pieces of 10-11 km. Shipped Endor, Yavin, Dantooine, Honoghr, Felucia and Hypori
# measure 1.0; Corellia 0.53, Ryloth 0.38, and Dagobah's and Tatooine's scattered pieces (none past 4 km) 0.
TRAIL_NETWORK_MIN_SHARE_RATIO = 0.02
TRAIL_NETWORK_MIN_LONG_PIECE_RATIO = 0.75
TRAIL_NETWORK_MIN_PIECE_WORLD = 5000.0
# A dirt or sand slot is a trail slot when at least this share of its own paint lies in pieces at least
# TRAIL_SLOT_MIN_PIECE_WORLD long (reference.find_trail_slots): trails are long and thin, ground patches are blobs.
# Shipped Endor keeps its dirt and its sand core and drops three slots of specks; Tatooine keeps only W_Sand_Smth00.
TRAIL_SLOT_MIN_LONG_PIECE_RATIO = 0.5
TRAIL_SLOT_MIN_PIECE_WORLD = 1000.0
# Ground-zone paint is not a trail web: a dirt and sand zone covering one side of the map passes the
# long-piece rule, since a 259 ha blob has a long skeleton, but trails are thin. The thick share is the share of web
# cells farther than ZONE_THICK_DEPTH_WORLD from the web's edge; at least ZONE_MIN_THICK_SHARE_RATIO is a zone.
# Shipped trail webs: Endor 0.024, Felucia 0.005, Honoghr 0.001, Hypori 0.045. Zones: Dantooine 0.433, Yavin 0.190.
ZONE_THICK_DEPTH_WORLD = 100.0
ZONE_MIN_THICK_SHARE_RATIO = 0.15
# Route tiers by what a trail joins: main runs base to base, secondary from a base to a
# capture or reinforcement point, pad from a base to a build pad, minor is the rest. Busiest first.
TIER_MAIN = "main"
TIER_SECONDARY = "secondary"
TIER_PAD = "pad"
TIER_MINOR = "minor"
ROUTE_TIERS: tuple[str, ...] = (TIER_MAIN, TIER_SECONDARY, TIER_PAD, TIER_MINOR)
TIER_PLACE_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (TIER_SECONDARY, (PLACE_CAPTURE, PLACE_REINFORCEMENT)), (TIER_PAD, (PLACE_PAD,)))
# A marker farther than this from the trail skeleton has no trail of its tier.
TIER_ATTACH_MAX_WORLD = 300.0
# Trails thread heap gaps: ground this near a heap is beside it (shipped Endor: 10% of trail, 51% of playable ground).
HEAP_NEAR_WORLD = 100.0
# Lows, overlooks and the trail low share read height over the broad trend at this scale.
RISE_TREND_SCALE_WORLD = 600.0
# A route this near a capture, reinforcement point, build pad or structure serves it; this near an overlook, pocket or
# rim exit it reaches it (reference.find_destinations, and layout_planner's served test).
MARKER_REACH_WORLD = 260.0
PLACE_REACH_WORLD = 160.0
# A clearing is open ground at least this far from any blocker (reference.find_destinations), and a trail node
# serves one when ground this near it is that open; layout_planner keeps a clearing trail's painted tip there.
CLEARING_MIN_OPEN_RADIUS_WORLD = 180.0
CLEARING_SEARCH_RADIUS_WORLD = 80.0
# A corridor skeleton cell within this many cells of the trail web lies on the trail; painted trail edges are ragged.
CORRIDOR_AGREEMENT_GROW_STEPS = 2
DIAGONAL_STEP_CELLS = math.sqrt(2.0)
# Base exits: the routes leaving a base are the separate paths crossing the ring of this radius around it (the
# approach ring the layout keeps open), read at this many points round the ring; paths are grown this many cells so a
# diagonal skeleton step cannot slip between two ring points.
BASE_APPROACH_RING_WORLD = 600.0
BASE_APPROACH_RING_SAMPLES = 360
BASE_EXIT_GROW_STEPS = 1
# Crossings closer than this round the ring are one opening (about 160 world at 600): one trail weaving along the ring
# crosses it twice (one of shipped Endor's bases read three crossings 3 degrees apart).
BASE_EXIT_MERGE_DEGREES = 15.0
DEGREES_PER_TURN = 360.0


@dataclass(frozen=True, eq=False)
class Destination:
    """A place a route can serve (reference.read_destination_map)."""
    kind: str                            # one of PLACE_KINDS
    position_world: tuple[float, float]  # (x, y): the marker, a pond's middle, a clearing's most open cell
    footprint_cells: np.ndarray          # (n, 2) rows and columns the place covers; reach is measured from these
    reach_world: float                   # a route this near the footprint serves the place


@dataclass(frozen=True, eq=False)
class DestinationMap:
    """A map's places with, per place kind, the cells where a trail node serves one, and the terrain planes the
    purpose census reads (reference.read_destination_map)."""
    destinations: tuple[Destination, ...]
    serves_masks: dict[str, np.ndarray]  # PLACE_KINDS -> cells where a trail node serves a place of that kind
    playable: np.ndarray
    heap_distance_world: np.ndarray      # distance to the nearest heap (relief_profile.find_outcrops)
    rise_world: np.ndarray               # height over the broad trend; negative in lows


@dataclass(frozen=True, eq=False)
class CorridorSkeleton:
    """A map's implied route graph (reference.find_corridor_skeleton): the skeleton of its crossable ground with the
    corridor width at every cell, and the chokes, dead ends and rim exits on it as (row, col) cells."""
    ground: np.ndarray
    skeleton: np.ndarray
    width_world: np.ndarray
    choke_cells: tuple[tuple[int, int], ...]
    dead_end_cells: tuple[tuple[int, int], ...]
    rim_exit_cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class PurposeProfile:
    """What a land map's routes serve. Places and the corridor graph measure on every map; the trail fields are None,
    and the trail tables empty, on a map that paints no trail network (is_trail_network)."""
    destination_counts: dict[str, int]                # PLACE_KINDS -> places of that kind
    corridor_km: float                                # corridor skeleton length
    corridor_width_p50_world: float
    choke_count: int
    choke_width_p50_world: float                      # 0 without chokes
    corridor_dead_end_count: int
    corridor_rim_exit_count: int
    corridor_dead_end_label_shares: dict[str, float]  # label -> share of corridor dead ends
    corridor_base_exit_mean: float                    # corridor paths crossing a base's approach ring, per base
    has_trail_network: bool
    trail_base_exit_mean: float | None                # trail paths crossing a base's approach ring, per base
    dead_end_count: int | None
    junction_count: int | None
    dead_end_label_shares: dict[str, float]           # label (PLACE_KINDS or NO_PLACE_LABEL) -> share of dead ends
    unlabelled_dead_end_count: int | None
    junction_open_share: float | None                 # share of junctions in a clearing
    reach_shares: dict[str, float]                    # PLACE_KINDS -> share of those places the trails reach
    trail_low_share_gap: float | None                 # trail share below the trend minus the playable share
    trail_heap_near_share: float | None               # share of trail ground within HEAP_NEAR_WORLD of a heap
    playable_heap_near_share: float
    # Share of the corridor skeleton on the trail web; judged only on a corridor graph like the reference's.
    corridor_agreement: float | None
    tier_width_p50_world: dict[str, float]            # ROUTE_TIERS -> painted width along that tier's skeleton
    tier_core_share: dict[str, float]                 # ROUTE_TIERS -> share of that tier's skeleton on the core slot
    # The fewest and most corridor paths crossing one base's approach ring: the base exits plan_layout targets.
    corridor_base_exit_range: tuple[int, int] = (0, 0)
    playable_km2: float = 0.0                         # scales the dead-end count to a map of another size
    # The relief's own corridor width p50 (heap gaps, reference.measure_relief_corridor_width_world): a generated map
    # reads the same measure before dressing makes passability corridors. 0 when not measured.
    relief_corridor_width_p50_world: float = 0.0
    # The nearest a reinforcement point stands to a capture (measure_capture_reinforcement_spacing_world); 0 when the
    # map has no capture or no reinforcement point.
    capture_reinforcement_spacing_world: float = 0.0


def measure_capture_reinforcement_spacing_world(destinations: tuple[Destination, ...]) -> float:
    """The least distance between a capture and a reinforcement point; 0 when the map lacks either."""
    captures: list[tuple[float, float]] = [item.position_world for item in destinations if item.kind == PLACE_CAPTURE]
    reinforcements: list[tuple[float, float]] = [item.position_world for item in destinations
                                                 if item.kind == PLACE_REINFORCEMENT]
    if not captures or not reinforcements:
        return 0.0
    return min(math.dist(capture, reinforcement) for capture in captures for reinforcement in reinforcements)


def measure_long_piece_share(web: np.ndarray, skeleton: np.ndarray, min_piece_world: float,
                             counted: np.ndarray | None = None) -> float:
    """Share of web's cells (or of the counted cells in web) in connected pieces whose part of skeleton (web's pruned
    skeleton) is at least min_piece_world long; 0 when there are none."""
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(web)
    counted_cells: np.ndarray = web if counted is None else web & counted
    if count == 0 or not counted_cells.any():
        return 0.0
    piece_cells: np.ndarray = np.bincount(labels[counted_cells], minlength=count + 1)
    piece_length_world: np.ndarray = np.bincount(labels[skeleton & web], minlength=count + 1) * shaping.CELL
    return float(piece_cells[piece_length_world >= min_piece_world].sum() / piece_cells.sum())


def is_trail_network(web: np.ndarray, skeleton: np.ndarray, playable: np.ndarray,
                     counted: np.ndarray | None = None) -> bool:
    """Whether a cleaned trail web, with its pruned skeleton, is a painted network (TRAIL_NETWORK_MIN_SHARE_RATIO
    and TRAIL_NETWORK_MIN_LONG_PIECE_RATIO), judging only its counted cells when given: pieces are still measured on
    the whole web, so ground left out of the verdict still joins the trails that meet there."""
    counted_cells: int = int(np.count_nonzero(web if counted is None else web & counted))
    if counted_cells == 0 or counted_cells < TRAIL_NETWORK_MIN_SHARE_RATIO * np.count_nonzero(playable):
        return False
    long_piece_share: float = measure_long_piece_share(web, skeleton, TRAIL_NETWORK_MIN_PIECE_WORLD, counted)
    return long_piece_share >= TRAIL_NETWORK_MIN_LONG_PIECE_RATIO


def measure_thick_share(web: np.ndarray, counted: np.ndarray | None = None) -> float:
    """Share of web's cells (or of the counted cells in web) farther than ZONE_THICK_DEPTH_WORLD from the web's edge;
    0 for an empty web."""
    counted_cells: np.ndarray = web if counted is None else web & counted
    if not counted_cells.any():
        return 0.0
    depth_world: np.ndarray = relief_raster.measure_distance_cells(~web) * shaping.CELL
    return float(np.count_nonzero(depth_world[counted_cells] > ZONE_THICK_DEPTH_WORLD) / counted_cells.sum())


def is_ground_zone(web: np.ndarray, counted: np.ndarray | None = None) -> bool:
    """Whether a cleaned trail web is ground-zone paint rather than trails (ZONE_MIN_THICK_SHARE_RATIO)."""
    return measure_thick_share(web, counted) >= ZONE_MIN_THICK_SHARE_RATIO


def list_dead_end_cells(skeleton: np.ndarray) -> list[tuple[int, int]]:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(count_crossings(skeleton) == DEAD_END_CROSSINGS)
    return [(int(row), int(col)) for row, col in zip(rows, cols)]


def list_junction_cells(skeleton: np.ndarray) -> list[tuple[int, int]]:
    """One cell per junction, merged as count_junctions merges them: the branch point nearest its group's middle."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(count_crossings(skeleton) >= JUNCTION_MIN_CROSSINGS)
    branch_points: np.ndarray = np.zeros(skeleton.shape, dtype=bool)
    branch_points[rows, cols] = True
    merge_steps: int = max(1, round(JUNCTION_MERGE_WORLD / shaping.CELL / 2))
    labels: np.ndarray
    labels, _ = relief_raster.label_components(relief_raster.grow_mask(branch_points, merge_steps))
    groups: np.ndarray = labels[rows, cols]
    junctions: list[tuple[int, int]] = []
    for group in np.unique(groups):
        member_rows: np.ndarray = rows[groups == group]
        member_cols: np.ndarray = cols[groups == group]
        nearest: int = int(np.argmin((member_rows - member_rows.mean()) ** 2 + (member_cols - member_cols.mean()) ** 2))
        junctions.append((int(member_rows[nearest]), int(member_cols[nearest])))
    return junctions


def label_cell(serves_masks: dict[str, np.ndarray], cell: tuple[int, int]) -> str:
    """The first of PLACE_KINDS a trail node at cell serves; NO_PLACE_LABEL when it serves none."""
    return next((kind for kind in PLACE_KINDS if serves_masks[kind][cell]), NO_PLACE_LABEL)


def measure_label_shares(serves_masks: dict[str, np.ndarray], cells: list[tuple[int, int]]) -> dict[str, float]:
    """Per label, its share of cells (most common first); empty without cells."""
    labels: list[str] = [label_cell(serves_masks, cell) for cell in cells]
    return {label: labels.count(label) / len(labels) for label in sorted(set(labels), key=labels.count, reverse=True)}


def measure_reach_shares(destinations: tuple[Destination, ...], skeleton: np.ndarray) -> dict[str, float]:
    """Per place kind present, the share of its places whose footprint the skeleton passes within reach of."""
    skeleton_distance_world: np.ndarray = relief_raster.measure_distance_cells(skeleton) * shaping.CELL
    reached: dict[str, list[bool]] = {}
    for destination in destinations:
        rows: np.ndarray
        cols: np.ndarray
        rows, cols = destination.footprint_cells.T
        is_reached: bool = float(skeleton_distance_world[rows, cols].min()) <= destination.reach_world
        reached.setdefault(destination.kind, []).append(is_reached)
    return {kind: float(np.mean(reached[kind])) for kind in PLACE_KINDS if kind in reached}


def measure_exit_bearings_degrees(paths: np.ndarray, centre_world: tuple[float, float]) -> list[float]:
    """Ascending bearings (degrees clockwise from +x, the grid's column axis) of the separate paths crossing the
    BASE_APPROACH_RING_WORLD ring around centre_world: one per run of ring points on paths (grown
    BASE_EXIT_GROW_STEPS), at the run's middle, with runs under BASE_EXIT_MERGE_DEGREES apart merged. Ring points off
    the grid read as no path."""
    grown: np.ndarray = relief_raster.grow_mask(paths, BASE_EXIT_GROW_STEPS)
    angles: np.ndarray = np.linspace(0.0, 2.0 * math.pi, BASE_APPROACH_RING_SAMPLES, endpoint=False)
    rows: np.ndarray = np.rint((centre_world[1] + BASE_APPROACH_RING_WORLD * np.sin(angles)) / shaping.CELL).astype(int)
    cols: np.ndarray = np.rint((centre_world[0] + BASE_APPROACH_RING_WORLD * np.cos(angles)) / shaping.CELL).astype(int)
    is_inside: np.ndarray = (rows >= 0) & (rows < paths.shape[0]) & (cols >= 0) & (cols < paths.shape[1])
    is_on_path: np.ndarray = np.zeros(angles.shape, dtype=bool)
    is_on_path[is_inside] = grown[rows[is_inside], cols[is_inside]]
    # A ring wholly on paths (open ground all round) is one wide exit.
    if is_on_path.all():
        return [0.0]
    if not is_on_path.any():
        return []
    # Start the walk just after an off point so no run wraps round the ring's seam.
    start: int = int(np.argmin(is_on_path))
    rolled: np.ndarray = np.roll(is_on_path, -start)
    edges: np.ndarray = np.diff(rolled.astype(np.int8), append=rolled[0].astype(np.int8))
    run_starts: np.ndarray = np.flatnonzero(edges == 1) + 1
    run_stops: np.ndarray = np.flatnonzero(edges == -1) + 1
    middles: np.ndarray = ((run_starts + run_stops - 1) / 2 + start) % BASE_APPROACH_RING_SAMPLES
    return _merge_close_bearings(sorted(float(middle) * DEGREES_PER_TURN / BASE_APPROACH_RING_SAMPLES
                                        for middle in middles))


def _merge_close_bearings(bearings_degrees: list[float]) -> list[float]:
    """Ascending bearings with each run of neighbours under BASE_EXIT_MERGE_DEGREES apart merged into one opening at
    the run's middle: a path weaving along the ring crosses it more than once."""
    if len(bearings_degrees) < 2:
        return bearings_degrees
    gaps_degrees: list[float] = [(after - before) % DEGREES_PER_TURN for before, after
                                 in zip(bearings_degrees, bearings_degrees[1:] + bearings_degrees[:1])]
    # Start after the widest gap so no opening spans the seam at 0 degrees.
    first: int = (int(np.argmax(gaps_degrees)) + 1) % len(bearings_degrees)
    ordered: list[float] = bearings_degrees[first:] + bearings_degrees[:first]
    openings: list[list[float]] = [[ordered[0]]]
    for bearing in ordered[1:]:
        if (bearing - openings[-1][-1]) % DEGREES_PER_TURN < BASE_EXIT_MERGE_DEGREES:
            openings[-1].append(bearing)
        else:
            openings.append([bearing])
    return sorted((opening[0] + (opening[-1] - opening[0]) % DEGREES_PER_TURN / 2) % DEGREES_PER_TURN
                  for opening in openings)


def measure_base_exit_counts(paths: np.ndarray, destinations: tuple[Destination, ...]) -> list[int]:
    """Per base, its number of exits (measure_exit_bearings_degrees)."""
    return [len(measure_exit_bearings_degrees(paths, destination.position_world))
            for destination in destinations if destination.kind == PLACE_BASE]


def measure_base_exit_mean(paths: np.ndarray, destinations: tuple[Destination, ...]) -> float:
    """Mean number of exits (measure_exit_bearings_degrees) over the bases; 0 without bases."""
    counts: list[int] = measure_base_exit_counts(paths, destinations)
    return float(np.mean(counts)) if counts else 0.0


def _measure_skeleton_paths(skeleton: np.ndarray, source: int) -> tuple[np.ndarray, np.ndarray]:
    """Path lengths in cells along skeleton's eight-neighbour steps from the flat cell index source, and each reached
    cell's previous flat index; inf and -1 where skeleton does not reach."""
    width: int = skeleton.shape[1]
    distances_cells: np.ndarray = np.full(skeleton.size, np.inf)
    previous: np.ndarray = np.full(skeleton.size, -1, dtype=np.int64)
    distances_cells[source] = 0.0
    queue: list[tuple[float, int]] = [(0.0, source)]
    while queue:
        distance_cells, index = heapq.heappop(queue)
        if distance_cells > distances_cells[index]:
            continue
        row, col = divmod(index, width)
        for row_step, col_step in RING_STEPS:
            next_row, next_col = row + row_step, col + col_step
            is_on_skeleton: bool = (0 <= next_row < skeleton.shape[0] and 0 <= next_col < width
                                    and bool(skeleton[next_row, next_col]))
            step_cells: float = DIAGONAL_STEP_CELLS if row_step and col_step else 1.0
            neighbour: int = next_row * width + next_col
            if is_on_skeleton and distance_cells + step_cells < distances_cells[neighbour]:
                distances_cells[neighbour] = distance_cells + step_cells
                previous[neighbour] = index
                heapq.heappush(queue, (distance_cells + step_cells, neighbour))
    return distances_cells, previous


def _find_nearest_skeleton_cell(skeleton: np.ndarray, position_world: tuple[float, float]) -> tuple[int, float]:
    """The flat index of the skeleton cell nearest position_world and its distance."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(skeleton)
    distances_world: np.ndarray = np.hypot(cols * shaping.CELL - position_world[0],
                                           rows * shaping.CELL - position_world[1])
    nearest: int = int(np.argmin(distances_world))
    return int(rows[nearest]) * skeleton.shape[1] + int(cols[nearest]), float(distances_world[nearest])


def _claim_tier_path(tier_index: np.ndarray, paths: tuple[np.ndarray, np.ndarray], target: int, tier: str) -> None:
    """Mark the skeleton path to target (from _measure_skeleton_paths) with tier where no busier tier holds it."""
    distances_cells, previous = paths
    # A marker on a piece of the web its base does not reach has no path of this tier; the cell stays minor.
    if not np.isfinite(distances_cells[target]):
        return
    cell: int = target
    while cell >= 0:
        tier_index.flat[cell] = min(int(tier_index.flat[cell]), ROUTE_TIERS.index(tier))
        cell = int(previous[cell])


def rank_route_tiers(skeleton: np.ndarray, destinations: tuple[Destination, ...]) -> np.ndarray:
    """Per cell, its tier's index in ROUTE_TIERS (minor off every claimed path): skeleton paths between bases are
    main; from each capture or reinforcement point (pad) within TIER_ATTACH_MAX_WORLD of the skeleton to the base
    nearest along it, secondary (pad). A busier tier keeps a shared cell."""
    tier_index: np.ndarray = np.full(skeleton.shape, ROUTE_TIERS.index(TIER_MINOR))
    base_cells: list[int] = [_find_nearest_skeleton_cell(skeleton, destination.position_world)[0]
                             for destination in destinations if destination.kind == PLACE_BASE]
    base_paths: list[tuple[np.ndarray, np.ndarray]] = [_measure_skeleton_paths(skeleton, cell) for cell in base_cells]
    for first, paths in enumerate(base_paths):
        for second_cell in base_cells[first + 1:]:
            _claim_tier_path(tier_index, paths, second_cell, TIER_MAIN)
    # Secondary and pad trails run to a base; without one every trail stays minor.
    if not base_paths:
        return tier_index
    for tier, kinds in TIER_PLACE_KINDS:
        for destination in (item for item in destinations if item.kind in kinds):
            cell, distance_world = _find_nearest_skeleton_cell(skeleton, destination.position_world)
            if distance_world > TIER_ATTACH_MAX_WORLD:
                continue
            nearest_base_paths: tuple[np.ndarray, np.ndarray] = min(base_paths, key=lambda paths: paths[0][cell])
            _claim_tier_path(tier_index, nearest_base_paths, cell, tier)
    return tier_index


def _find_core_mask(web: np.ndarray, skeleton: np.ndarray, layers: np.ndarray, trail_slot_names: dict[int, str],
                    core_texture: str = "") -> np.ndarray:
    """The web's cells painted with core_texture, or with its detected core slot (measure_core_slot) when none is
    given; empty without one."""
    texture: str = core_texture or measure_core_slot(web, skeleton, layers, trail_slot_names).texture
    core_slots: list[int] = [slot for slot, name in trail_slot_names.items() if texture and name == texture]
    return web & np.isin(layers, core_slots)


def measure_place_profile(destination_map: DestinationMap, corridor: CorridorSkeleton) -> PurposeProfile:
    """The purpose census of a map without a painted trail network: its places and its corridor graph."""
    counts: dict[str, int] = {kind: sum(item.kind == kind for item in destination_map.destinations)
                              for kind in PLACE_KINDS}
    choke_widths_world: list[float] = [float(corridor.width_world[cell]) for cell in corridor.choke_cells]
    playable: np.ndarray = destination_map.playable
    exit_counts: list[int] = measure_base_exit_counts(corridor.skeleton, destination_map.destinations)
    return PurposeProfile(
        destination_counts=counts,
        corridor_km=float(corridor.skeleton.sum()) * shaping.CELL / METRES_PER_KILOMETRE,
        corridor_width_p50_world=(float(np.median(corridor.width_world[corridor.skeleton]))
                                  if corridor.skeleton.any() else 0.0),
        choke_count=len(corridor.choke_cells),
        choke_width_p50_world=float(np.median(choke_widths_world)) if choke_widths_world else 0.0,
        corridor_dead_end_count=len(corridor.dead_end_cells), corridor_rim_exit_count=len(corridor.rim_exit_cells),
        corridor_dead_end_label_shares=measure_label_shares(destination_map.serves_masks,
                                                            list(corridor.dead_end_cells)),
        corridor_base_exit_mean=float(np.mean(exit_counts)) if exit_counts else 0.0,
        has_trail_network=False, trail_base_exit_mean=None, dead_end_count=None, junction_count=None, dead_end_label_shares={},
        unlabelled_dead_end_count=None, junction_open_share=None, reach_shares={}, trail_low_share_gap=None,
        trail_heap_near_share=None,
        playable_heap_near_share=float(np.mean(destination_map.heap_distance_world[playable] <= HEAP_NEAR_WORLD)),
        corridor_agreement=None, tier_width_p50_world={}, tier_core_share={},
        corridor_base_exit_range=(min(exit_counts), max(exit_counts)) if exit_counts else (0, 0),
        playable_km2=float(playable.sum()) * shaping.CELL ** 2 / SQUARE_KILOMETRE_SQUARE_WORLD,
        capture_reinforcement_spacing_world=measure_capture_reinforcement_spacing_world(
            destination_map.destinations))


def measure_purpose_profile(painted: np.ndarray, web: np.ndarray, thinned_web: np.ndarray, layers: np.ndarray,
                            trail_slot_names: dict[int, str], destination_map: DestinationMap,
                            corridor: CorridorSkeleton, has_network: bool, core_texture: str = "") -> PurposeProfile:
    """The purpose census of a land map. painted is the trail-slot mask, web its clean_trail_web, thinned_web the
    web's one-cell skeleton, trail_slot_names the trail slots by index and has_network the caller's network verdict
    (is_trail_network, read by reference.find_trail_network); the places and the corridor graph come from reference.
    A map without a network measures only its places and corridors. core_texture names the core when the caller
    painted it (a generated map), else the core is detected as on a reference (measure_core_slot)."""
    places: PurposeProfile = measure_place_profile(destination_map, corridor)
    playable: np.ndarray = destination_map.playable
    if not has_network:
        return places
    skeleton: np.ndarray = prune_spurs(thinned_web)
    serves: dict[str, np.ndarray] = destination_map.serves_masks
    dead_ends: list[tuple[int, int]] = list_dead_end_cells(skeleton)
    junctions: list[tuple[int, int]] = list_junction_cells(skeleton)
    widths_world: np.ndarray = relief_raster.measure_distance_cells(~painted) * 2 * shaping.CELL
    core: np.ndarray = _find_core_mask(web, skeleton, layers, trail_slot_names, core_texture)
    tier_index: np.ndarray = rank_route_tiers(skeleton, destination_map.destinations)
    all_tier_cells: dict[str, np.ndarray] = {tier: skeleton & (tier_index == index)
                                             for index, tier in enumerate(ROUTE_TIERS)}
    tier_cells: dict[str, np.ndarray] = {tier: cells for tier, cells in all_tier_cells.items() if cells.any()}
    is_low: np.ndarray = destination_map.rise_world < 0
    return replace(
        places, has_trail_network=True,
        trail_base_exit_mean=measure_base_exit_mean(skeleton, destination_map.destinations),
        dead_end_count=len(dead_ends), junction_count=len(junctions),
        dead_end_label_shares=measure_label_shares(serves, dead_ends),
        unlabelled_dead_end_count=sum(label_cell(serves, cell) == NO_PLACE_LABEL for cell in dead_ends),
        junction_open_share=(float(np.mean([serves[PLACE_CLEARING][cell] for cell in junctions]))
                             if junctions else 0.0),
        reach_shares=measure_reach_shares(destination_map.destinations, skeleton),
        trail_low_share_gap=float(is_low[web].mean() - is_low[playable].mean()),
        trail_heap_near_share=float(np.mean(destination_map.heap_distance_world[web] <= HEAP_NEAR_WORLD)),
        corridor_agreement=(float(relief_raster.grow_mask(web, CORRIDOR_AGREEMENT_GROW_STEPS)[corridor.skeleton].mean())
                            if corridor.skeleton.any() else 0.0),
        tier_width_p50_world={tier: float(np.median(widths_world[cells])) for tier, cells in tier_cells.items()},
        tier_core_share={tier: float(core[cells].mean()) for tier, cells in tier_cells.items()})
