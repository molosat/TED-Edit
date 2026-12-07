"""Playability measurements of a land map and their gates: approaches into each base, capture
context distance, buildable area between teams, the steepest stored route and every stored route run over the climb
limit (list_over_limit_route_runs, which route_regrade also reads), and what closes each blocked run of a base's
approach ring (list_closed_runs, named in the count message). Judged against the planet reference's
own measurement, or the shipped fallback ranges without one. Measures only; the playability_report tool
(tools_gameplay) opens the reference and remembers the gates for record_review. Also owns the climb-fix wording
apply_layout's carved-road warnings share (describe_climb_fix).
Calibration (2026-11-11, shipped skirmish maps; Tatooine, Endor, Mandalore listed): approach counts 3/3, 3/3, 3/2
over Yavin, Hoth, Naboo, Geonosis and Dagobah's 1-2; capture context medians 87, 36 and 197 world units; buildable
spreads 0.07, 0.18 and 0.17.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
import math

import numpy as np

from tededit import balance, gameplay, paths, shaping, slope_map, slope_rule
from tededit.agent.authoring import forest_ground, relief_profile, relief_raster, sites
from tededit.document import MapDocument
from tededit.terrain import sample_height, sample_heights
from tededit.templates import TemplateProvider

from . import census, reference, river_crossings
from .tools_chokes import ChokeSection, measure_lane_choke
from .tools_review import GateResult

PLAYABILITY_GATE_SOURCE = "playability_report"
GAMEPLAY_LAYER = "gameplay"
ROUTES_LAYER = "routes"
# Approaches are counted for vehicles: infantry pass gaps a column of tanks cannot.
APPROACH_CLASS = "ground-vehicle"
# Openings are read on a ring around the base marker, beyond the base's own structures.
BASE_APPROACH_RADIUS_WORLD = 600.0
# A blocked arc narrower than this (one rock or tree) does not split two approaches.
APPROACH_SEPARATOR_MIN_WIDTH_WORLD = 100.0
# An opening narrower than three cells admits no vehicle column.
APPROACH_MIN_WIDTH_WORLD = 60.0
# An opening narrower than this share of the reference's narrowest opening is a sliver: listed apart, never counted
#.
SLIVER_REFERENCE_OPENING_RATIO = 0.5
# Shipped Endor's narrowest base opening (2026-11-16, tools_forest's Endor calibration), standing in for a missing
# reference.
SHIPPED_NARROWEST_OPENING_WIDTH_WORLD = 481.0
# Ring samples probe this many cells outward for the open region.
APPROACH_RING_PROBE_CELLS = 3
# Shipped approach rings are at most 63% open (Mandalore team 0); a ring opener than this is a base open on all
# sides, whatever its count.
MAX_APPROACH_RING_OPEN_SHARE_RATIO = 0.75
SHIPPED_BASE_APPROACH_COUNT_RANGE = (1, 3)
# What blocks a closed ring sample (classify_ring_blockers), named in the count message so the agent knows what would
# open it: heap rock (slope-rule Steep), woods (InfantryOnly), the playable bounds, crossable ground cut off from the
# open map, water, or any other blocking code or object footprint.
BLOCKER_HEAP = "heap"
BLOCKER_FOREST = "forest"
BLOCKER_BOUNDS = "bounds"
BLOCKER_CUT_OFF = "cut-off"
BLOCKER_WATER = "water"
BLOCKER_OBSTACLE = "obstacle"
# A capture point is in context when a heap, water or a lane choke stands near it.
CAPTURE_CONTEXT_MAX_REFERENCE_RATIO = 2.0
CAPTURE_CONTEXT_MIN_LIMIT_WORLD = 200.0
# The largest shipped median (Yavin 248), standing in for a missing reference.
SHIPPED_CAPTURE_CONTEXT_DISTANCE_WORLD = 250.0
# Buildable ground: vehicle-crossable and under the climb limit, within this reach of the base marker.
BUILDABLE_RADIUS_WORLD = 800.0
# Shipped spreads between the teams run 0.02-0.18 (Endor the widest).
MAX_BUILDABLE_AREA_SPREAD_RATIO = 0.25
SQUARE_METRES_PER_HECTARE = 10_000.0
SHIPPED_FALLBACK_SOURCE = "shipped range (no planet reference)"
# A route end this many channel banks beyond a stored channel's own reach (bed half width plus bank) stands on its
# lip: an earlier forest test trails ended on pockets and rim exits ~150 world units from a 120-deep river's centreline.
CHANNEL_LIP_CLEARANCE_BANKS = 1.0
# A run over the climb limit is an incline when its ends differ by at least this share of the limit's grade over its
# length: smoothing cannot remove an even incline, regrading can. A
# run whose ends sit nearly level is a bump, which smoothing removes, unless its grade along the route at the peak is
# over the limit itself (measure_route_slope_run).
INCLINE_NET_GRADE_LIMIT_RATIO = 0.5


@dataclass(frozen=True)
class BaseApproach:
    team: int
    approach_count: int                              # openings at least the sliver width
    approach_ring_open_share: float
    opening_widths_world: tuple[float, ...] = ()     # the counted openings, in ring order
    sliver_widths_world: tuple[float, ...] = ()      # vehicle-wide openings under the sliver width, never counted
    closed_runs: tuple[ClosedRun, ...] = ()          # filled where passability is at hand (list_closed_runs)


@dataclass(frozen=True)
class ClosedRun:
    """One blocked run of the approach ring and what blocks it."""
    bearing_degrees: float              # the run's centre, as the ring samples run (atan2 of world y, x)
    width_world: float
    blockers: tuple[str, ...]           # BLOCKER_* names, the one under the most ring samples first


@dataclass(frozen=True)
class CaptureContext:
    objectid: int
    context_distance_world: float
    nearest: str            # heap, water, choke, or none when the map has none of them


@dataclass(frozen=True)
class SteepestRoutePoint:
    path_name: str
    position_world: tuple[float, float]
    slope_degrees: float
    climb_fix: str          # the likely cause and its fix (describe_route_climb_fix)


@dataclass(frozen=True)
class RouteSlopeRun:
    """One stretch of a stored land route whose vertices stay over the climb limit (list_over_limit_route_runs)."""
    path_name: str
    arc_start_world: float          # along the path's curve (paths.curve_of) from its first point
    arc_end_world: float
    peak_slope_degrees: float
    position_world: tuple[float, float]   # where the peak was read
    along_grade_degrees: float      # the centreline's grade along the route at the peak
    cross_fall_degrees: float       # the ground's fall across the route at the peak
    is_incline: bool                # see INCLINE_NET_GRADE_LIMIT_RATIO


@dataclass(frozen=True)
class PlayabilityMeasurement:
    bases: tuple[BaseApproach, ...]
    captures: tuple[CaptureContext, ...]
    capture_context_distance_world: float | None       # median over capture points; None without captures
    buildable_area_hectares: dict[int, float]          # by team
    buildable_area_spread_ratio: float | None          # (largest - smallest) / largest; None under two teams
    route_max_slope_degrees: float | None              # None without stored land routes
    steepest_route: SteepestRoutePoint | None          # where route_max_slope_degrees was read
    over_limit_route_runs: tuple[RouteSlopeRun, ...]   # every stored route run over the climb limit


def measure_playability(document: MapDocument, provider: TemplateProvider,
                        sliver_max_width_world: float = APPROACH_MIN_WIDTH_WORLD) -> PlayabilityMeasurement:
    """Raises ValueError for a map without a readable passability grid. The default sliver width lists no slivers:
    a reference is measured that way, so its own count never changes."""
    inputs: balance.BalanceInputs = balance.prepare(document, provider, APPROACH_CLASS)
    if inputs.passability is None or inputs.block_count is None:
        raise ValueError("This land map has no readable passability grid; repair its terrain/passability first")
    playable: np.ndarray = reference.build_playable_mask(document)
    crossable: np.ndarray = (balance.crossable(inputs.passability, APPROACH_CLASS, inputs.block_count > 0)
                             & playable)
    passability: np.ndarray = np.asarray(inputs.passability)
    bases: tuple[BaseApproach, ...] = tuple(
        replace(measure_base_approach(crossable, team, (x, y), sliver_max_width_world),
                closed_runs=list_closed_runs(crossable, passability, playable, (x, y)))
        for team, _, x, y in inputs.starts)
    captures: tuple[CaptureContext, ...] = measure_capture_contexts(document, inputs, crossable)
    distances: list[float] = [capture.context_distance_world for capture in captures]
    areas: dict[int, float] = measure_buildable_areas(document, crossable, inputs.starts)
    largest: float = max(areas.values(), default=0.0)
    spread: float | None = ((largest - min(areas.values())) / largest
                            if len(areas) >= 2 and largest > 0 else None)
    steepest_route: SteepestRoutePoint | None = find_steepest_route_point(document)
    return PlayabilityMeasurement(bases, captures, float(np.median(distances)) if distances else None, areas, spread,
                                  steepest_route.slope_degrees if steepest_route is not None else None,
                                  steepest_route, list_over_limit_route_runs(document))


def measure_base_approach(crossable: np.ndarray, team: int, base_world: tuple[float, float],
                          sliver_max_width_world: float = APPROACH_MIN_WIDTH_WORLD) -> BaseApproach:
    """Count the openings on the approach ring that lead into the open map (the largest crossable region beyond the
    ring), merging openings split by a narrow obstacle, dropping ones too narrow for vehicles and listing the ones
    under sliver_max_width_world apart as slivers."""
    merged: np.ndarray = sample_base_approach_ring(crossable, base_world)
    sample_world: float = math.tau * BASE_APPROACH_RADIUS_WORLD / len(merged)
    widths_world: list[float] = [length * sample_world for _, length in list_ring_runs(merged)
                                 if length * sample_world >= APPROACH_MIN_WIDTH_WORLD]
    openings_world: tuple[float, ...] = tuple(width for width in widths_world if width >= sliver_max_width_world)
    slivers_world: tuple[float, ...] = tuple(width for width in widths_world if width < sliver_max_width_world)
    return BaseApproach(team, len(openings_world), float(np.mean(merged)), openings_world, slivers_world)


def measure_sliver_max_width_world(reference_narrowest_opening_world: float | None) -> float:
    """The width under which an opening is a sliver: SLIVER_REFERENCE_OPENING_RATIO of the reference's narrowest
    opening, or of the shipped fallback without one."""
    narrowest_world: float = (SHIPPED_NARROWEST_OPENING_WIDTH_WORLD if reference_narrowest_opening_world is None
                              else reference_narrowest_opening_world)
    return SLIVER_REFERENCE_OPENING_RATIO * narrowest_world


def find_narrowest_opening_world(measured: PlayabilityMeasurement) -> float | None:
    """The narrowest counted opening over the measured bases; None when no base has one."""
    widths_world: list[float] = [width for base in measured.bases for width in base.opening_widths_world]
    return min(widths_world) if widths_world else None


def read_team_approaches(document: MapDocument, provider: TemplateProvider) -> dict[int, BaseApproach]:
    """Each Team base's approaches, by team, as the edit guard reads them: with the shipped sliver width, since an
    edit tool cannot open the reference inside its undo step. Empty without bases or a readable passability grid,
    where there is no ring to guard."""
    inputs: balance.BalanceInputs = balance.prepare(document, provider, APPROACH_CLASS)
    if inputs.passability is None or inputs.block_count is None:
        return {}
    crossable: np.ndarray = (balance.crossable(inputs.passability, APPROACH_CLASS, inputs.block_count > 0)
                             & reference.build_playable_mask(document))
    sliver_max_width_world: float = measure_sliver_max_width_world(None)
    return {team: measure_base_approach(crossable, team, (x, y), sliver_max_width_world)
            for team, _, x, y in inputs.starts}


def describe_approach_changes(before: dict[int, BaseApproach], after: dict[int, BaseApproach]) -> list[str]:
    """One warning per base whose approach count an edit changed, for the edit's own result: an earlier run river sealed one
    approach and rock shelves split a base from 3 to 5, and nothing said so at the call that did it."""
    warnings: list[str] = []
    for team, measured in after.items():
        prior: BaseApproach | None = before.get(team)
        if prior is None or prior.approach_count == measured.approach_count:
            continue
        widths: str = ", ".join(f"{width:.0f}" for width in measured.opening_widths_world) or "none"
        warnings.append(f"This edit changed base {team}'s approaches {prior.approach_count} -> "
                        f"{measured.approach_count} (openings {widths} world units wide); run fit_base_approaches "
                        "(after relief, and again after routes) to bring the count back into the learned range.")
    return warnings


def describe_unbridged_river_approaches(before: dict[int, BaseApproach], after: dict[int, BaseApproach]) -> list[str]:
    """One warning when a River no bridge crosses yet changed bases' approach counts, in place of
    describe_approach_changes: the far bank comes back with the bridges, so a count read now is no fault to fit
   ."""
    changed_teams: list[int] = [team for team, measured in after.items()
                                if team in before and before[team].approach_count != measured.approach_count]
    if not changed_teams:
        return []
    teams: str = ", ".join(str(team) for team in changed_teams)
    return [f"This River is unbridged, so base(s) {teams} read their approaches without the far bank; place_bridge "
            "at each crossing next (carve_path's crossings give start and end), then read the approaches again before "
            "fit_base_approaches."]


@dataclass(frozen=True)
class RingProbe:
    """What the approach ring reads before narrow gaps merge: per sample, whether it is crossable and the region
    beyond the ring it first reaches outward; the region labels and which label is the open map."""
    is_ring_crossable: np.ndarray
    first_region: np.ndarray
    regions: np.ndarray            # labelled crossable cells at or beyond the ring radius, 0 elsewhere
    open_region: int               # the largest region's label, 0 when nothing beyond the ring is crossable


def sample_base_approach_ring(crossable: np.ndarray, base_world: tuple[float, float]) -> np.ndarray:
    """Read the same outward-connected, narrow-gap-merged ring used by approach measurements."""
    probe: RingProbe = probe_base_approach_ring(crossable, base_world)
    leads_out: np.ndarray = probe.is_ring_crossable & (probe.first_region == probe.open_region) & (probe.open_region > 0)
    sample_world: float = math.tau * BASE_APPROACH_RADIUS_WORLD / len(leads_out)
    return _close_ring_gaps(leads_out, round(APPROACH_SEPARATOR_MIN_WIDTH_WORLD / sample_world))


def probe_base_approach_ring(crossable: np.ndarray, base_world: tuple[float, float]) -> RingProbe:
    """Label the crossable ground beyond the ring and read, per ring sample, its crossability and first region."""
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(crossable.shape)
    distance_world: np.ndarray = np.hypot(columns * shaping.CELL - base_world[0], rows * shaping.CELL - base_world[1])
    # Four-connected regions match balance's rule that a diagonal step needs both orthogonal neighbours crossable.
    regions, _ = relief_raster.label_components(crossable & (distance_world >= BASE_APPROACH_RADIUS_WORLD))
    sizes: np.ndarray = np.bincount(regions.ravel())
    sizes[0] = 0
    open_region: int = int(np.argmax(sizes))
    sample_count: int = max(1, round(2 * math.pi * BASE_APPROACH_RADIUS_WORLD / shaping.CELL))
    angles: np.ndarray = np.arange(sample_count) * 2 * math.pi / sample_count
    is_ring_crossable: np.ndarray = np.zeros(sample_count, dtype=bool)
    first_region: np.ndarray = np.zeros(sample_count, dtype=int)
    # Ring samples can round to cells just inside the radius, so the first labelled cell outward decides.
    for step in range(APPROACH_RING_PROBE_CELLS):
        probe_world: float = BASE_APPROACH_RADIUS_WORLD + step * shaping.CELL
        probe_columns: np.ndarray = np.rint((base_world[0] + probe_world * np.cos(angles)) / shaping.CELL).astype(int)
        probe_rows: np.ndarray = np.rint((base_world[1] + probe_world * np.sin(angles)) / shaping.CELL).astype(int)
        inside: np.ndarray = ((probe_columns >= 0) & (probe_rows >= 0) & (probe_columns < crossable.shape[1])
                              & (probe_rows < crossable.shape[0]))
        probed: np.ndarray = np.zeros(sample_count, dtype=int)
        probed[inside] = regions[probe_rows[inside], probe_columns[inside]]
        first_region = np.where(first_region == 0, probed, first_region)
        if step == 0:
            is_ring_crossable[inside] = crossable[probe_rows[inside], probe_columns[inside]]
    return RingProbe(is_ring_crossable, first_region, regions, open_region)


def list_ring_runs(is_open: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True on a circular array; a fully open ring is one run."""
    if is_open.all():
        return [(0, len(is_open))]
    if not is_open.any():
        return []
    rolled_from: int = int(np.argmin(is_open))
    rolled: np.ndarray = np.roll(is_open, -rolled_from)
    edges: np.ndarray = np.diff(np.concatenate(([0], rolled.astype(int), [0])))
    starts: np.ndarray = np.flatnonzero(edges == 1)
    ends: np.ndarray = np.flatnonzero(edges == -1)
    return [((int(start) + rolled_from) % len(is_open), int(end - start)) for start, end in zip(starts, ends)]


def locate_ring_cells(shape: tuple[int, int], base_world: tuple[float, float],
                      sample_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, columns, is_on_grid) of each ring sample's cell at the ring radius, where probe_base_approach_ring
    reads crossability; off-grid samples are clipped to the edge."""
    angles: np.ndarray = np.arange(sample_count) * math.tau / sample_count
    radius_world: float = BASE_APPROACH_RADIUS_WORLD
    columns: np.ndarray = np.rint((base_world[0] + radius_world * np.cos(angles)) / shaping.CELL).astype(int)
    rows: np.ndarray = np.rint((base_world[1] + radius_world * np.sin(angles)) / shaping.CELL).astype(int)
    is_on_grid: np.ndarray = (columns >= 0) & (rows >= 0) & (columns < shape[1]) & (rows < shape[0])
    return np.clip(rows, 0, shape[0] - 1), np.clip(columns, 0, shape[1] - 1), is_on_grid


def classify_ring_blockers(crossable: np.ndarray, passability: np.ndarray, playable: np.ndarray,
                           base_world: tuple[float, float]) -> np.ndarray:
    """The BLOCKER_* name of each closed sample of the approach ring, "" for an open one. Bounds come first: the
    playable mask, not the code, closes ground outside them."""
    ring: np.ndarray = sample_base_approach_ring(crossable, base_world)
    rows, columns, is_on_grid = locate_ring_cells(crossable.shape, base_world, ring.size)
    codes: np.ndarray = passability[rows, columns]
    is_in_bounds: np.ndarray = is_on_grid & playable[rows, columns]
    return np.select(
        [ring, ~is_in_bounds, codes == slope_rule.STEEP, codes == forest_ground.INFANTRY_ONLY_CODE,
         codes == paths.WATER, crossable[rows, columns]],
        ["", BLOCKER_BOUNDS, BLOCKER_HEAP, BLOCKER_FOREST, BLOCKER_WATER, BLOCKER_CUT_OFF], BLOCKER_OBSTACLE)


def list_closed_runs(crossable: np.ndarray, passability: np.ndarray, playable: np.ndarray,
                     base_world: tuple[float, float]) -> tuple[ClosedRun, ...]:
    """Each blocked run of the approach ring with its width and blockers (the count message named no cause, and
    nothing told heap walls from the playable edge)."""
    blockers: np.ndarray = classify_ring_blockers(crossable, passability, playable, base_world)
    sample_world: float = math.tau * BASE_APPROACH_RADIUS_WORLD / blockers.size
    runs: list[ClosedRun] = []
    for start, length in list_ring_runs(blockers != ""):
        names, counts = np.unique(blockers[(start + np.arange(length)) % blockers.size], return_counts=True)
        ordered: tuple[str, ...] = tuple(str(names[index]) for index in np.argsort(-counts, kind="stable"))
        bearing_degrees: float = (start + length / 2) * sites.FULL_TURN_DEGREES / blockers.size % sites.FULL_TURN_DEGREES
        runs.append(ClosedRun(bearing_degrees, length * sample_world, ordered))
    return tuple(runs)


def describe_closed_runs(runs: tuple[ClosedRun, ...]) -> str:
    """'bearing 40, 750 wide: heap, forest; ...' for a count message; 'none' for a ring open all round."""
    return "; ".join(f"bearing {run.bearing_degrees:.0f}, {run.width_world:.0f} wide: {', '.join(run.blockers)}"
                     for run in runs) or "none"


def _close_ring_gaps(is_open: np.ndarray, max_gap_samples: int) -> np.ndarray:
    closed: np.ndarray = is_open.copy()
    if not is_open.any():
        return closed
    for start, length in list_ring_runs(~is_open):
        if length < max_gap_samples:
            closed[(start + np.arange(length)) % len(closed)] = True
    return closed


def measure_capture_contexts(document: MapDocument, inputs: balance.BalanceInputs,
                             crossable: np.ndarray) -> tuple[CaptureContext, ...]:
    """Each capture point's distance to the nearest heap cell, water bed cell or base-lane choke."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    features: dict[str, np.ndarray] = {"heap": _cell_positions_world(relief_profile.find_outcrops(
        heights_world, census.build_relief_region(document)))}
    water_level_world: float | None = reference.read_water_level_world(document)
    if water_level_world is not None:
        features["water"] = _cell_positions_world((heights_world < water_level_world)
                                                  & reference.build_playable_mask(document))
    features["choke"] = measure_choke_positions_world(inputs, crossable)
    # A map with no heap, water or choke at all puts every capture as far as the map reaches.
    farthest_world: float = math.hypot(*crossable.shape) * shaping.CELL
    contexts: list[CaptureContext] = []
    for objectid, kind, x, y in inputs.targets:
        if kind is not gameplay.Kind.CAPTURE:
            continue
        nearest: tuple[float, str] = (farthest_world, "none")
        for name, positions in features.items():
            if len(positions):
                nearest = min(nearest, (float(np.min(np.hypot(*(positions - (x, y)).T))), name))
        contexts.append(CaptureContext(objectid, *nearest))
    return tuple(contexts)


def _cell_positions_world(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.nonzero(mask)
    return np.column_stack((columns, rows)).astype(np.float64) * shaping.CELL


def measure_choke_positions_world(inputs: balance.BalanceInputs, crossable: np.ndarray) -> np.ndarray:
    report: balance.BalanceReport = balance.run(inputs)
    positions: list[list[float]] = []
    for first, second in combinations(inputs.starts, 2):
        lane: np.ndarray | None = report.paths.get(("start", first[0], second[0]))
        section: ChokeSection | None = None if lane is None else measure_lane_choke(crossable, lane)
        if section is not None:
            positions.append(section["position_world_units"])
    return np.asarray(positions, dtype=np.float64).reshape(-1, 2)


def build_buildable_mask(document: MapDocument, crossable: np.ndarray) -> np.ndarray:
    """Crossable cells under the climb limit: the ground a base builds on."""
    return crossable & (slope_rule.slope_plane(document.heights) < slope_map.threshold_degrees())


def measure_buildable_areas(document: MapDocument, crossable: np.ndarray,
                            starts: tuple[tuple[int, int, float, float], ...]) -> dict[int, float]:
    """Hectares of crossable ground under the climb limit within BUILDABLE_RADIUS_WORLD of each team's base."""
    buildable: np.ndarray = build_buildable_mask(document, crossable)
    rows, columns = np.indices(crossable.shape)
    cell_hectares: float = shaping.CELL * shaping.CELL / SQUARE_METRES_PER_HECTARE
    areas: dict[int, float] = {}
    for team, _, x, y in starts:
        near_base: np.ndarray = np.hypot(columns * shaping.CELL - x, rows * shaping.CELL - y) <= BUILDABLE_RADIUS_WORLD
        areas[team] = float(np.count_nonzero(buildable & near_base)) * cell_hectares
    return areas


def measure_route_max_slope_degrees(document: MapDocument) -> float | None:
    """The steepest vertex under any stored land route's spline (rivers and bridge decks excluded)."""
    steepest: SteepestRoutePoint | None = find_steepest_route_point(document)
    return steepest.slope_degrees if steepest is not None else None


def find_steepest_route_point(document: MapDocument) -> SteepestRoutePoint | None:
    """The steepest vertex under any stored land route's spline, rivers excluded, with its path and likely cause.
    Vertices on a recorded bridge deck are skipped: place_bridge measures the deck walkable itself, and the slope
    rule reads the causeway's falloff at its edges."""
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    on_deck: np.ndarray = river_crossings.rasterize_route_holds(document).deck_footprints
    steepest: tuple[float, paths.StoredPath, np.ndarray, int] | None = None
    for path in document.sidecar.paths:
        if not paths.is_land_route(path.recipe):
            continue
        curve, _ = paths.curve_of(path.points)
        if not len(curve):
            continue
        curve_slopes_degrees: np.ndarray = sample_route_slopes_degrees(slopes_degrees, on_deck, curve)
        index: int = int(curve_slopes_degrees.argmax())
        if steepest is None or curve_slopes_degrees[index] > steepest[0]:
            steepest = (float(curve_slopes_degrees[index]), path, curve, index)
    if steepest is None:
        return None
    slope_degrees, path, curve, index = steepest
    position_world: tuple[float, float] = (float(curve[index, 0]), float(curve[index, 1]))
    return SteepestRoutePoint(path.name, position_world, slope_degrees,
                              describe_route_climb_fix(document, path, curve, index))


def sample_route_slopes_degrees(slopes_degrees: np.ndarray, on_deck: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """The vertex slope under each curve sample, 0 on a recorded bridge deck (see find_steepest_route_point)."""
    cells: np.ndarray = np.clip(np.rint(curve / shaping.CELL).astype(int), 0, np.array(slopes_degrees.shape[::-1]) - 1)
    return np.where(on_deck[cells[:, 1], cells[:, 0]], 0.0, slopes_degrees[cells[:, 1], cells[:, 0]])


def list_index_runs(is_over: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) inclusive index of each run of True in is_over."""
    edges: np.ndarray = np.diff(np.concatenate(([0], is_over.astype(int), [0])))
    return [(int(first), int(end) - 1) for first, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def list_over_limit_route_runs(document: MapDocument) -> tuple[RouteSlopeRun, ...]:
    """Every run of stored land route samples over the climb limit, rivers and bridge decks excluded as
    find_steepest_route_point excludes them. the gate named one point per report, so the agent fixed one
    point per call and saved with 11 runs left on 7 routes."""
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    on_deck: np.ndarray = river_crossings.rasterize_route_holds(document).deck_footprints
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    limit_degrees: float = slope_map.threshold_degrees()
    runs: list[RouteSlopeRun] = []
    for path in document.sidecar.paths:
        if not paths.is_land_route(path.recipe):
            continue
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = paths.curve_of(path.points)
        if not len(curve):
            continue
        curve_slopes_degrees: np.ndarray = sample_route_slopes_degrees(slopes_degrees, on_deck, curve)
        centre_world: np.ndarray = sample_heights(world, curve[:, 0], curve[:, 1])
        runs.extend(measure_route_slope_run(path.name, curve, arc, curve_slopes_degrees, centre_world, world, span)
                    for span in list_index_runs(curve_slopes_degrees > limit_degrees))
    return tuple(runs)


def measure_route_slope_run(path_name: str, curve: np.ndarray, arc: np.ndarray, curve_slopes_degrees: np.ndarray,
                            centre_world: np.ndarray, world: np.ndarray, span: tuple[int, int]) -> RouteSlopeRun:
    """The run curve[span[0]:span[1] + 1]: its peak, the grade along and the fall across the route there, and whether
    it is an incline. Grades are read one cell either side, the slope rule's own reach."""
    first, last = span
    peak: int = first + int(np.argmax(curve_slopes_degrees[first:last + 1]))
    along_grade_degrees: float = _measure_grade_degrees(arc, centre_world, arc[peak] - shaping.CELL,
                                                        arc[peak] + shaping.CELL)
    tangent: np.ndarray = curve[min(peak + 1, len(curve) - 1)] - curve[max(peak - 1, 0)]
    across: np.ndarray = np.array((-tangent[1], tangent[0])) / float(np.linalg.norm(tangent))
    left_world: float = sample_height(world, *(curve[peak] + across * shaping.CELL))
    right_world: float = sample_height(world, *(curve[peak] - across * shaping.CELL))
    cross_fall_degrees: float = math.degrees(math.atan2(abs(left_world - right_world), 2 * shaping.CELL))
    net_grade_degrees: float = _measure_grade_degrees(arc, centre_world, arc[first] - shaping.CELL,
                                                      arc[last] + shaping.CELL)
    # A wall the route climbs and partly descends again has nearly level ends, but smoothing a bump only rounds it:
    # a review Path 19 climbed 77 world units at 43 degrees along the route and was filed a bump.
    is_climbed_along: bool = along_grade_degrees > slope_map.threshold_degrees()
    is_incline: bool = (net_grade_degrees >= slope_map.threshold_degrees() * INCLINE_NET_GRADE_LIMIT_RATIO
                        or is_climbed_along)
    return RouteSlopeRun(path_name, float(arc[first]), float(arc[last]), float(curve_slopes_degrees[peak]),
                         (float(curve[peak, 0]), float(curve[peak, 1])), along_grade_degrees, cross_fall_degrees,
                         is_incline)


def _measure_grade_degrees(arc: np.ndarray, centre_world: np.ndarray, from_arc: float, to_arc: float) -> float:
    """The centreline's mean grade between two arc positions, clipped to the curve."""
    start_arc: float = max(from_arc, float(arc[0]))
    end_arc: float = min(to_arc, float(arc[-1]))
    rise_world: float = float(np.interp(end_arc, arc, centre_world) - np.interp(start_arc, arc, centre_world))
    return math.degrees(math.atan2(abs(rise_world), end_arc - start_arc))


def describe_climb_fix(curve: np.ndarray, steepest: int, road_width_world: float) -> str:
    """The fix for a road's climb at curve[steepest], by its cause: within a road width of an end the graded bed
    meets steeper ground at the place it serves; elsewhere the road crosses steep ground on its way. an earlier desert test
    softened the ground at the markers for climbs whose cause lay elsewhere."""
    if not _is_near_curve_end(curve, steepest, road_width_world):
        return "the road crosses steeper ground on its way: regrade the route there with regrade_route"
    return "the road ends against steeper ground: soften the ground there or move the marker it serves"


def describe_route_climb_fix(document: MapDocument, path: paths.StoredPath, curve: np.ndarray, steepest: int) -> str:
    """describe_climb_fix, except a stored route whose climb is at an end standing on a channel's lip is a dead-end
    spur onto the bank: softening there would cut the bank, so the record goes or the
    destination moves."""
    road_width_world: float = path.recipe.width
    if not _is_near_curve_end(curve, steepest, road_width_world):
        return describe_climb_fix(curve, steepest, road_width_world)
    near_end: np.ndarray = curve[0] if steepest < len(curve) - 1 - steepest else curve[-1]
    lip: np.ndarray = rasterize_channel_reach(document, CHANNEL_LIP_CLEARANCE_BANKS)
    cell: np.ndarray = np.clip(np.rint(near_end / shaping.CELL).astype(int), 0, np.array(lip.shape[::-1]) - 1)
    if not lip[cell[1], cell[0]]:
        return describe_climb_fix(curve, steepest, road_width_world)
    return (f"the route ends on a stored channel's lip: if it is a dead-end spur, forget_path {path.name!r} or move "
            f"its destination at least {CHANNEL_LIP_CLEARANCE_BANKS:g} bank reach off the channel, then plan again")


def _is_near_curve_end(curve: np.ndarray, index: int, road_width_world: float) -> bool:
    distances_to_ends_world: np.ndarray = np.hypot(*(curve[[0, -1]] - curve[index]).T)
    return bool(distances_to_ends_world.min() <= road_width_world)


def rasterize_channel_reach(document: MapDocument, extra_banks: float) -> np.ndarray:
    """Vertices within every stored river or canyon channel's reach (bed half width plus bank) plus extra_banks more
    of its bank: the channel's walls and, beyond them, the lip a road should not end on."""
    near: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for path in document.sidecar.paths:
        # A channel as river_crossings reads one: a corridor cut below the ground, a river or a dry canyon.
        if path.recipe.kind != paths.CORRIDOR_KIND or path.recipe.carve <= 0:
            continue
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = paths.curve_of(path.points)
        field: paths.PathField | None = paths.path_field(
            curve, arc, near.shape, path.recipe.width / 2 + path.recipe.bank * (1 + extra_banks))
        if field is not None:
            near[field.rows, field.cols] |= field.inside
    return near


def rasterize_land_route_reach(document: MapDocument, clearance_world: float) -> np.ndarray:
    """Vertices within a stored land route's reach (half width plus bank) plus clearance_world; rivers excluded."""
    near: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for path in document.sidecar.paths:
        if not paths.is_land_route(path.recipe):
            continue
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = paths.curve_of(path.points)
        field: paths.PathField | None = paths.path_field(
            curve, arc, near.shape, path.recipe.width / 2 + path.recipe.bank + clearance_world)
        if field is not None:
            near[field.rows, field.cols] |= field.inside
    return near


@dataclass(frozen=True)
class PlayabilityJudgement:
    approach_count_range: tuple[int, int]          # the reference's base approach counts, else the shipped range
    reference_capture_context_distance_world: float
    gates: tuple[GateResult, ...]
    warnings: tuple[str, ...]


# A judged gate and its warning, None when the gate passes.
JudgedGate = tuple[GateResult, str | None]


def judge_playability(measured: PlayabilityMeasurement,
                      reference_measured: PlayabilityMeasurement | None) -> PlayabilityJudgement:
    count_range: tuple[int, int] = SHIPPED_BASE_APPROACH_COUNT_RANGE
    if reference_measured is not None and reference_measured.bases:
        reference_counts: list[int] = [base.approach_count for base in reference_measured.bases]
        count_range = (min(reference_counts), max(reference_counts))
    reference_capture_world: float = SHIPPED_CAPTURE_CONTEXT_DISTANCE_WORLD
    if reference_measured is not None and reference_measured.capture_context_distance_world is not None:
        reference_capture_world = reference_measured.capture_context_distance_world
    # A shipped map is acceptable by definition, so each gate widens to admit what its planet reference has (an earlier run
    # self-check: Kamino's bases are open on all sides and Alderaan's buildable spread is 0.36).
    open_share_limit_ratio: float = MAX_APPROACH_RING_OPEN_SHARE_RATIO
    sliver_count_limit: int = 0
    spread_limit_ratio: float = MAX_BUILDABLE_AREA_SPREAD_RATIO
    if reference_measured is not None:
        open_share_limit_ratio = max([open_share_limit_ratio] + [base.approach_ring_open_share
                                                                 for base in reference_measured.bases])
        sliver_count_limit = max([0] + [len(base.sliver_widths_world) for base in reference_measured.bases])
        spread_limit_ratio = max(spread_limit_ratio, reference_measured.buildable_area_spread_ratio or 0.0)
    judged: list[JudgedGate] = [_judge_base_approach(base, count_range, open_share_limit_ratio, sliver_count_limit)
                                for base in measured.bases]
    if measured.capture_context_distance_world is not None:
        judged.append(_judge_capture_context(measured.capture_context_distance_world, reference_capture_world))
    if measured.buildable_area_spread_ratio is not None:
        judged.append(_judge_buildable_spread(measured.buildable_area_spread_ratio, measured.buildable_area_hectares,
                                              spread_limit_ratio))
    if measured.steepest_route is not None:
        judged.append(_judge_route_slope(measured.steepest_route, measured.over_limit_route_runs))
    return PlayabilityJudgement(count_range, reference_capture_world, tuple(gate for gate, _ in judged),
                                tuple(warning for _, warning in judged if warning is not None))


def _judge_base_approach(base: BaseApproach, count_range: tuple[int, int], open_share_limit_ratio: float,
                         sliver_count_limit: int) -> JudgedGate:
    is_open_all_round: bool = base.approach_ring_open_share > open_share_limit_ratio
    is_in_range: bool = count_range[0] <= base.approach_count <= count_range[1]
    has_slivers: bool = len(base.sliver_widths_world) > sliver_count_limit
    is_passing: bool = is_in_range and not is_open_all_round and not has_slivers
    gate: GateResult = GateResult(f"base_approach_count_team_{base.team:02d}", float(base.approach_count),
                                  GAMEPLAY_LAYER, PLAYABILITY_GATE_SOURCE, is_passing)
    if is_open_all_round:
        return gate, (f"Base {base.team} is open on all sides: {base.approach_ring_open_share:.0%} of its ring at "
                      f"{BASE_APPROACH_RADIUS_WORLD:g} world units is open (shipped bases at most "
                      f"{open_share_limit_ratio:.0%}); close it with relief, cliffs or obstacles so "
                      f"{count_range[0]}-{count_range[1]} approaches remain.")
    if has_slivers:
        slivers: str = ", ".join(f"{width:.0f}" for width in base.sliver_widths_world)
        return gate, (
            f"Base {base.team} has sliver openings {slivers} world units wide beside its {base.approach_count} "
            f"approaches (a sliver is under half the reference's narrowest opening and is not counted): close them "
            f"with fit_base_approaches.")
    if not is_in_range:
        return gate, (f"Base {base.team} has {base.approach_count} approaches; the reference's bases have "
                      f"{count_range[0]}-{count_range[1]}; its ring is closed at "
                      f"{describe_closed_runs(base.closed_runs)}: run fit_base_approaches to close, split or open "
                      "openings (it names an exit road that blocks a split; it opens ground through "
                      f"{BLOCKER_FOREST} and {BLOCKER_HEAP} only; "
                      f"{BLOCKER_BOUNDS}, {BLOCKER_CUT_OFF} ground and {BLOCKER_WATER} need the base moved, a "
                      "crossing or a hand edit).")
    return gate, None


def _judge_capture_context(distance_world: float, reference_world: float) -> JudgedGate:
    limit_world: float = max(reference_world * CAPTURE_CONTEXT_MAX_REFERENCE_RATIO, CAPTURE_CONTEXT_MIN_LIMIT_WORLD)
    is_passing: bool = distance_world <= limit_world
    gate: GateResult = GateResult("capture_context_distance_world", distance_world, GAMEPLAY_LAYER,
                                  PLAYABILITY_GATE_SOURCE, is_passing)
    if is_passing:
        return gate, None
    return gate, (f"Capture points stand {distance_world:.0f} world units (median) from the nearest heap, water or "
                  f"lane choke, above {limit_world:.0f} ({CAPTURE_CONTEXT_MAX_REFERENCE_RATIO:g} x the reference's "
                  f"{reference_world:.0f}); move them beside a feature or raise one near them.")


def _judge_buildable_spread(spread: float, areas_hectares: dict[int, float], spread_limit_ratio: float) -> JudgedGate:
    is_passing: bool = spread <= spread_limit_ratio
    gate: GateResult = GateResult("buildable_area_spread_ratio", spread, GAMEPLAY_LAYER, PLAYABILITY_GATE_SOURCE,
                                  is_passing)
    if is_passing:
        return gate, None
    areas: str = ", ".join(f"team {team} {hectares:.0f} ha" for team, hectares in areas_hectares.items())
    return gate, (f"Teams have uneven buildable area within {BUILDABLE_RADIUS_WORLD:g} world units of their bases "
                  f"({areas}): spread {spread:.2f} above {spread_limit_ratio:.2f}.")


def _judge_route_slope(steepest: SteepestRoutePoint, runs: tuple[RouteSlopeRun, ...]) -> JudgedGate:
    limit_degrees: float = slope_map.threshold_degrees()
    is_passing: bool = steepest.slope_degrees <= limit_degrees
    gate: GateResult = GateResult("route_max_slope_degrees", steepest.slope_degrees, ROUTES_LAYER,
                                  PLAYABILITY_GATE_SOURCE, is_passing)
    if is_passing:
        return gate, None
    position: list[int] = [round(coordinate) for coordinate in steepest.position_world]
    return gate, (f"Stored route {steepest.path_name!r} climbs {steepest.slope_degrees:.1f} degrees at {position}, "
                  f"above the {limit_degrees:.2f}-degree climb limit of the passability slope rule (bridge decks "
                  f"excluded); {steepest.climb_fix}. Every run over the limit ({len(runs)}): "
                  + "; ".join(describe_route_slope_run(run) for run in runs) + ".")


def describe_route_slope_run(run: RouteSlopeRun) -> str:
    position: list[int] = [round(coordinate) for coordinate in run.position_world]
    fix: str = (f"an incline, regrade_route {run.path_name!r}" if run.is_incline
                else "a bump, soften the ground there (sculpt smooth)")
    return (f"{run.path_name!r} arc {run.arc_start_world:.0f}-{run.arc_end_world:.0f} peaks at "
            f"{run.peak_slope_degrees:.1f} at {position} (along {run.along_grade_degrees:.1f}, cross-fall "
            f"{run.cross_fall_degrees:.1f}): {fix}")
