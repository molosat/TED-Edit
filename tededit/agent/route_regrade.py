"""Route regrade: ramps a stored land route's bed along its own course over each run steeper than the climb limit
(playability.list_over_limit_route_runs), stretching the run until its height change fits under the limit. It never
reshapes held ground (bridge decks with their pads, water, recorded plates, protected regions) or another route's
bed, undoes a ramp that puts another route over the limit, never ramps a route end up a rim mass, and only ever
shortens a route: a dead-end tip it cannot fit is cut back to its last sample under the limit. apply_layout runs it
over every stored route as its last edit; regrade_route (tools_layout) runs it for one path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from tededit import paths, shaping, slope_map, slope_rule
from tededit.agent.authoring import layout_planner
from tededit.document import MapDocument
from tededit.terrain import sample_heights

from . import playability, reference, river_crossings
from .tools_terrain import RAMP_SIDE_FALLOFF_RATIO

# The regraded bed climbs at most this share of the climb limit: the slope rule reads vertex normals across the bed
# and its edges, so a bed graded right at the limit still reads over it where the ramp meets the old ground.
REGRADE_TARGET_GRADE_RATIO = 0.8
# Ramp from this far before each run to this far after it (the ramp tool over each run plus 100 either
# side cleared all 11 runs), lengthened further when the run's height change needs more.
REGRADE_MARGIN_WORLD = 100.0
# Lengthening a span changes the height change it must carry, so the needed length is re-read this many times.
REGRADE_LENGTHEN_ROUNDS = 4
# A ramp can steepen the ground just past its ends, so the pass repeats on what is left, at most this many times.
REGRADE_MAX_PASSES = 3
# A run at a route end on ground that keeps rising out to the playable edge within this reach, by at least this much
# over the run's peak, climbs a rim mass: a ramp there would trench the rim (a review Path 35 climbed 116 world
# units up a frame mass and ended on its 49-degree top), so the run is left alone and a dead-end tip is cut back.
RIM_MASS_PROBE_WORLD = 400.0
RIM_MASS_MIN_RISE_WORLD = 20.0
RIM_MASS_REASON = ("the route end climbs a rim mass (ground rising to the playable edge), which a ramp would trench: "
                   "trim the route back off the rim (forget_path it, or move its destination) and plan again")


@dataclass(frozen=True)
class RegradedSpan:
    path_name: str
    arc_start_world: float      # the ramped stretch along the path's curve (paths.curve_of)
    arc_end_world: float
    peak_before_degrees: float  # the run's peak slope before this ramp


@dataclass(frozen=True)
class UnregradedRun:
    path_name: str
    arc_start_world: float
    arc_end_world: float
    peak_slope_degrees: float
    reason: str


@dataclass(frozen=True)
class TrimmedTip:
    """A dead-end route end cut back to its last curve sample under the climb limit (_trim_unfit_spur_tips)."""
    path_name: str
    kept_length_world: float     # the route's length along its curve after the cut
    removed_length_world: float


@dataclass(frozen=True)
class RegradeResult:
    changed: int
    regraded_spans: tuple[RegradedSpan, ...]
    unregraded: tuple[UnregradedRun, ...]
    trimmed_tips: tuple[TrimmedTip, ...] = ()


@dataclass(frozen=True)
class _RouteCourse:
    """A stored route's curve with its centreline heights and which samples stand on held ground."""
    path: paths.StoredPath
    curve: np.ndarray
    arc: np.ndarray
    centre_world: np.ndarray
    is_held: np.ndarray


@dataclass(frozen=True)
class _PlannedSpan:
    first: int                  # curve indices of the ramp's ends
    last: int
    needed_length_world: float  # the length its height change needs at the target grade


@dataclass(frozen=True, eq=False)
class _Ramp:
    run: playability.RouteSlopeRun
    span: RegradedSpan
    window: shaping.Window


# Why a run was left alone, by (path name, run start arc rounded to a world unit), for _explain_unregraded.
RefusalReasons = dict[tuple[str, int], str]


def build_held_ground(document: MapDocument) -> np.ndarray:
    """Vertices no regrade reshapes: apply_layout's holds (decks, their pads, water), recorded plates and district
    areas, and the document's protected regions."""
    held: np.ndarray = (river_crossings.rasterize_route_holds(document).held_ground
                        | reference.protected_plate_mask(document))
    if document.protected is not None:
        held |= np.asarray(document.protected, dtype=bool)
    return held


def regrade_routes(document: MapDocument, path_names: frozenset[str] | None, label: str) -> RegradeResult:
    """Regrades every over-limit run of the named stored land routes (all of them when path_names is None) inside the
    caller's undo step, cuts back each dead-end tip still over the limit (_trim_unfit_spur_tips), then lists the runs
    still over the limit with the reason each could not be regraded."""
    held: np.ndarray = build_held_ground(document)
    playable: np.ndarray = reference.build_playable_mask(document)
    refusals: RefusalReasons = {}
    regraded: list[RegradedSpan] = []
    changed: int = 0
    for _ in range(REGRADE_MAX_PASSES):
        rampable: list[playability.RouteSlopeRun] = []
        for run in _list_selected_runs(document, path_names):
            if _is_ramp_onto_rim_mass(document, playable, run):
                refusals[_refusal_key(run)] = RIM_MASS_REASON
            else:
                rampable.append(run)
        ramps: list[_Ramp] = _plan_run_ramps(document, rampable, held)
        if not ramps:
            break
        kept: list[_Ramp]
        pass_changed: int
        undone_reasons: RefusalReasons
        kept, pass_changed, undone_reasons = _write_ramps_keeping_neighbours(document, ramps, label)
        refusals.update(undone_reasons)
        changed += pass_changed
        regraded.extend(ramp.span for ramp in kept)
        if not kept:
            break
    trimmed: list[TrimmedTip] = _trim_unfit_spur_tips(document, path_names, label)
    remaining: list[playability.RouteSlopeRun] = _list_selected_runs(document, path_names)
    return RegradeResult(changed, tuple(regraded),
                         tuple(_explain_unregraded(document, run, held, refusals) for run in remaining),
                         tuple(trimmed))


def _refusal_key(run: playability.RouteSlopeRun) -> tuple[str, int]:
    return run.path_name, round(run.arc_start_world)


def _list_selected_runs(document: MapDocument, path_names: frozenset[str] | None) -> list[playability.RouteSlopeRun]:
    return [run for run in playability.list_over_limit_route_runs(document)
            if path_names is None or run.path_name in path_names]


def _read_course(document: MapDocument, path_name: str, held: np.ndarray) -> _RouteCourse:
    path: paths.StoredPath = next(path for path in document.sidecar.paths if path.name == path_name)
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    cells: np.ndarray = np.clip(np.rint(curve / shaping.CELL).astype(int), 0, np.array(held.shape[::-1]) - 1)
    return _RouteCourse(path, curve, arc, sample_heights(world, curve[:, 0], curve[:, 1]),
                        held[cells[:, 1], cells[:, 0]])


def _plan_run_ramps(document: MapDocument, runs: list[playability.RouteSlopeRun], held: np.ndarray) -> list[_Ramp]:
    """A ramp over each run, read from the document's heights (so runs on one route do not see each other's ramps
    until the next pass), keeping held ground and the other stored routes' steady beds (_rasterize_steady_beds)."""
    steady_beds: dict[str, np.ndarray] = _rasterize_steady_beds(document, runs)
    ramps: list[_Ramp] = []
    for run in runs:
        course: _RouteCourse = _read_course(document, run.path_name, held)
        planned: _PlannedSpan | None = _plan_span(course, run)
        if planned is None:
            continue  # The whole run stands on held ground: _explain_unregraded reports it.
        neighbour_beds: list[np.ndarray] = [bed for name, bed in steady_beds.items() if name != run.path_name]
        ramp_held: np.ndarray = np.logical_or.reduce([held, *neighbour_beds])
        window: shaping.Window | None = _build_ramp_window(course, planned, ramp_held)
        if window is None:
            continue  # A span wholly off the map ramps nothing; the run stays and is reported.
        ramps.append(_Ramp(run, RegradedSpan(run.path_name, float(course.arc[planned.first]),
                                        float(course.arc[planned.last]), run.peak_slope_degrees), window))
    return ramps


def _rasterize_steady_beds(document: MapDocument, runs: list[playability.RouteSlopeRun]) -> dict[str, np.ndarray]:
    """Per stored land route, its bed (within half its width of the curve) away from its own over-limit runs and
    REGRADE_MARGIN_WORLD either side of them: another route's ramp keeps these heights. Path 19 read 0 runs
    left, then 65 degrees after neighbouring trails were regraded. A bed's own runs are not kept, so two routes
    sharing one climb are both ramped."""
    beds: dict[str, np.ndarray] = {}
    for path in document.sidecar.paths:
        if not paths.is_land_route(path.recipe):
            continue
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = paths.curve_of(path.points)
        field: paths.PathField | None = (paths.path_field(curve, arc, document.heights.shape, path.recipe.width / 2)
                                         if len(curve) else None)
        if field is None:
            continue
        is_steady: np.ndarray = field.inside.copy()
        for run in runs:
            if run.path_name == path.name:
                is_steady &= ((field.along < run.arc_start_world - REGRADE_MARGIN_WORLD)
                              | (field.along > run.arc_end_world + REGRADE_MARGIN_WORLD))
        bed: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
        bed[field.rows, field.cols] = is_steady
        beds[path.name] = bed
    return beds


def _blend_ramps(heights: np.ndarray, ramps: list[_Ramp], height_scale: float) -> np.ndarray:
    blended: np.ndarray = heights.copy()
    for ramp in ramps:
        window: shaping.Window = ramp.window
        blended[window.rows, window.cols] = shaping.blend(blended[window.rows, window.cols], window, height_scale)[0]
    return blended


def _write_ramps_keeping_neighbours(document: MapDocument, ramps: list[_Ramp],
                                    label: str) -> tuple[list[_Ramp], int, RefusalReasons]:
    """Writes the ramps, re-lists every stored route's over-limit runs and, when a ramp put another route over the
    limit where it was not before, writes the heights again without that ramp. Returns the ramps kept, the changes
    written and why each undone ramp's run was left."""
    before_heights: np.ndarray = document.heights.copy()
    before_runs: tuple[playability.RouteSlopeRun, ...] = playability.list_over_limit_route_runs(document)
    changed: int = _write_heights(document, _blend_ramps(before_heights, ramps, document.height_scale), label)
    breaking: dict[_Ramp, str] = _find_neighbour_breaking_ramps(
        ramps, before_runs, playability.list_over_limit_route_runs(document))
    if not breaking:
        return ramps, changed, {}
    undone_reasons: RefusalReasons = {
        _refusal_key(ramp.run): f"its ramp put route {neighbour_name!r} over the limit and was undone: move one of "
                                "the two routes"
        for ramp, neighbour_name in breaking.items()}
    kept: list[_Ramp] = [ramp for ramp in ramps if ramp not in breaking]
    changed += _write_heights(document, _blend_ramps(before_heights, kept, document.height_scale), label)
    return kept, changed, undone_reasons


def _find_neighbour_breaking_ramps(ramps: list[_Ramp], before_runs: tuple[playability.RouteSlopeRun, ...],
                                   after_runs: tuple[playability.RouteSlopeRun, ...]) -> dict[_Ramp, str]:
    """Each ramp whose window covers the peak of another route's run that is new after the write (no run of that
    route overlapped it before), with that route's name."""
    breaking: dict[_Ramp, str] = {}
    for run in after_runs:
        if any(_is_overlapping(earlier, run) for earlier in before_runs):
            continue
        row: int = round(run.position_world[1] / shaping.CELL)
        col: int = round(run.position_world[0] / shaping.CELL)
        for ramp in ramps:
            if ramp.span.path_name != run.path_name and _is_in_window(ramp.window, row, col):
                breaking.setdefault(ramp, run.path_name)
    return breaking


def _is_overlapping(first: playability.RouteSlopeRun, second: playability.RouteSlopeRun) -> bool:
    is_same_route: bool = first.path_name == second.path_name
    return (is_same_route and first.arc_start_world <= second.arc_end_world
            and second.arc_start_world <= first.arc_end_world)


def _is_in_window(window: shaping.Window, row: int, col: int) -> bool:
    is_inside: bool = window.rows.start <= row < window.rows.stop and window.cols.start <= col < window.cols.stop
    return is_inside and bool(window.weight[row - window.rows.start, col - window.cols.start] > 0)


def _is_ramp_onto_rim_mass(document: MapDocument, playable: np.ndarray, run: playability.RouteSlopeRun) -> bool:
    """Whether run lies at an end of its route (_find_tip_end) and the ground from its peak out to the playable edge
    never falls and ends at least RIM_MASS_MIN_RISE_WORLD over the peak (see RIM_MASS_PROBE_WORLD)."""
    path: paths.StoredPath = next(path for path in document.sidecar.paths if path.name == run.path_name)
    arc: np.ndarray = paths.curve_of(path.points)[1]
    if _find_tip_end(run, float(arc[-1]), path.recipe.width) is None:
        return False
    strip: np.ndarray | None = layout_planner.list_edge_strip_vertices(playable, run.position_world,
                                                                       RIM_MASS_PROBE_WORLD)
    if strip is None:
        return False
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    strip_world: np.ndarray = heights_world[strip[:, 0], strip[:, 1]]
    is_rising: bool = bool(np.all(np.diff(strip_world) >= 0))
    return is_rising and strip_world[-1] - strip_world[0] >= RIM_MASS_MIN_RISE_WORLD


def _find_tip_end(run: playability.RouteSlopeRun, length_world: float, road_width_world: float) -> int | None:
    """The curve index of the route end the run reaches within a road width of (-1 the last, 0 the first), or None."""
    if length_world - run.arc_end_world <= road_width_world:
        return -1
    if run.arc_start_world <= road_width_world:
        return 0
    return None


def _trim_unfit_spur_tips(document: MapDocument, path_names: frozenset[str] | None, label: str) -> list[TrimmedTip]:
    """Cuts each selected route with a run over the limit at a dead end (_is_dead_end) back to its last curve sample
    under the limit before that run, as a pocket trail's paint stops where the pocket ends
    (layout_planner.measure_pocket_overrun_world). A cut that would leave under two samples is not made: the run
    stays in the warning."""
    trimmed: list[TrimmedTip] = []
    stored: list[paths.StoredPath] = list(document.sidecar.paths)
    for run in _list_selected_runs(document, path_names):
        index: int = next(index for index, path in enumerate(stored) if path.name == run.path_name)
        path: paths.StoredPath = stored[index]
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = paths.curve_of(path.points)
        tip_end: int | None = _find_tip_end(run, float(arc[-1]), path.recipe.width)
        if tip_end is None or not _is_dead_end(document, path, curve[tip_end]):
            continue
        kept_curve: np.ndarray = (curve[:int(np.searchsorted(arc, run.arc_start_world))] if tip_end == -1
                                  else curve[int(np.searchsorted(arc, run.arc_end_world, side="right")):])
        if len(kept_curve) < 2:
            continue
        stored[index] = replace(path, points=tuple(map(tuple, kept_curve.tolist())))
        kept_length_world: float = float(np.hypot(*np.diff(kept_curve, axis=0).T).sum())
        trimmed.append(TrimmedTip(path.name, kept_length_world, float(arc[-1]) - kept_length_world))
    if trimmed:
        document.set_sidecar(replace(document.sidecar, paths=tuple(stored)), label=label)
    return trimmed


def _is_dead_end(document: MapDocument, path: paths.StoredPath, end: np.ndarray) -> bool:
    """Whether no other stored land route's curve passes within path's width of end."""
    for other in document.sidecar.paths:
        if other.name == path.name or not paths.is_land_route(other.recipe):
            continue
        other_curve: np.ndarray = paths.curve_of(other.points)[0]
        if len(other_curve) and float(np.hypot(*(other_curve - end).T).min()) <= path.recipe.width:
            return False
    return True


def _find_free_bounds(course: _RouteCourse, first: int, last: int) -> tuple[int, int]:
    """The furthest curve indices reachable from the run's ends without stepping onto held ground."""
    held_before: np.ndarray = np.flatnonzero(course.is_held[:first])
    held_after: np.ndarray = np.flatnonzero(course.is_held[last + 1:])
    lowest: int = int(held_before[-1]) + 1 if len(held_before) else 0
    highest: int = last + int(held_after[0]) if len(held_after) else len(course.curve) - 1
    return lowest, highest


def _plan_span(course: _RouteCourse, run: playability.RouteSlopeRun) -> _PlannedSpan | None:
    """The run widened by REGRADE_MARGIN_WORLD and then lengthened, evenly both ways, until its height change climbs
    at most the target grade; stopped at held ground and at the route's ends. None when the whole run is held."""
    first: int = int(np.searchsorted(course.arc, run.arc_start_world))
    last: int = int(np.searchsorted(course.arc, run.arc_end_world))
    if course.is_held[first:last + 1].all():
        return None
    lowest, highest = _find_free_bounds(course, first, last)
    min_arc: float = float(course.arc[lowest])
    max_arc: float = float(course.arc[highest])
    target_tan: float = math.tan(math.radians(slope_map.threshold_degrees() * REGRADE_TARGET_GRADE_RATIO))
    start_arc: float = max(min_arc, run.arc_start_world - REGRADE_MARGIN_WORLD)
    end_arc: float = min(max_arc, run.arc_end_world + REGRADE_MARGIN_WORLD)
    needed_world: float = 0.0
    for _ in range(REGRADE_LENGTHEN_ROUNDS):
        rise_world: float = abs(float(np.interp(end_arc, course.arc, course.centre_world)
                                      - np.interp(start_arc, course.arc, course.centre_world)))
        needed_world = rise_world / target_tan
        shortfall_world: float = needed_world - (end_arc - start_arc)
        if shortfall_world <= 0:
            break
        start_arc = max(min_arc, start_arc - shortfall_world / 2)
        end_arc = min(max_arc, end_arc + shortfall_world / 2)
    span_first: int = int(np.searchsorted(course.arc, start_arc))
    span_last: int = min(int(np.searchsorted(course.arc, end_arc)), highest)
    return _PlannedSpan(span_first, span_last, needed_world)


def _build_ramp_window(course: _RouteCourse, planned: _PlannedSpan, held: np.ndarray) -> shaping.Window | None:
    """The ramp tool's linear grade (shaping.ramp_window) laid along the route's own curve: each vertex takes the
    height the straight-line grade between the span's two end heights has at its arc position, across the full bed
    width with the ramp's side falloff beyond it, and held vertices keep their height."""
    if planned.last <= planned.first:
        return None
    curve: np.ndarray = course.curve[planned.first:planned.last + 1]
    arc: np.ndarray = course.arc[planned.first:planned.last + 1]
    half_width_world: float = course.path.recipe.width * paths.DIAMETER_TO_RADIUS_RATIO
    falloff_world: float = course.path.recipe.width * RAMP_SIDE_FALLOFF_RATIO
    field: paths.PathField | None = paths.path_field(curve, arc, held.shape, half_width_world + falloff_world)
    if field is None:
        return None
    along_ratio: np.ndarray = np.clip((field.along - arc[0]) / (arc[-1] - arc[0]), 0.0, 1.0)
    start_world: float = float(course.centre_world[planned.first])
    end_world: float = float(course.centre_world[planned.last])
    weight: np.ndarray = shaping._smoothstep_falloff(field.distance - half_width_world, falloff_world)
    weight = np.where(field.inside & ~held[field.rows, field.cols], weight, 0.0)
    return shaping.Window(field.rows, field.cols, weight.astype(np.float32),
                          start_world + (end_world - start_world) * along_ratio)


def _write_heights(document: MapDocument, heights: np.ndarray, label: str) -> int:
    """Writes the regraded heights with their slope codes, as apply_layout writes its roads: a deck's footprint keeps
    the codes place_bridge wrote, and protected heights stay in the slope read."""
    full: tuple[slice, slice] = (slice(0, heights.shape[0]), slice(0, heights.shape[1]))
    slope_heights: np.ndarray = (heights if document.protected is None else
                                 np.where(document.protected, document.heights, heights))
    passability: np.ndarray | None = None
    if document.passability is not None:
        on_deck: np.ndarray = river_crossings.rasterize_route_holds(document).deck_footprints
        passability = np.where(on_deck, document.passability,
                               slope_rule.reset_slope_codes(document.passability, slope_heights))
    return document.apply_shape(*full, heights, label=label, passability=passability,
                                offsets=document.ground_offsets())


def _explain_unregraded(document: MapDocument, run: playability.RouteSlopeRun, held: np.ndarray,
                        refusals: RefusalReasons) -> UnregradedRun:
    course: _RouteCourse = _read_course(document, run.path_name, held)
    planned: _PlannedSpan | None = _plan_span(course, run)
    reason: str
    if _refusal_key(run) in refusals:
        reason = refusals[_refusal_key(run)]
    elif planned is None:
        reason = "it stands on held ground (a bridge deck or its pad, water, a recorded plate or a protected region)"
    elif course.arc[planned.last] - course.arc[planned.first] < planned.needed_length_world:
        reason = (f"held ground or the route's end leaves "
                  f"{course.arc[planned.last] - course.arc[planned.first]:.0f} of the "
                  f"{planned.needed_length_world:.0f} world units its height change needs: move the route or its end")
    else:
        reason = (f"still over the limit after up to {REGRADE_MAX_PASSES} regrade passes; soften the ground there "
                  "or move the route")
    return UnregradedRun(run.path_name, run.arc_start_world, run.arc_end_world, run.peak_slope_degrees, reason)


def describe_unregraded(run: UnregradedRun) -> str:
    return (f"route {run.path_name!r} arc {run.arc_start_world:.0f}-{run.arc_end_world:.0f} still climbs "
            f"{run.peak_slope_degrees:.1f} degrees, over the climb limit: {run.reason}")


def describe_trimmed(tip: TrimmedTip) -> str:
    return (f"route {tip.path_name!r} was cut back {tip.removed_length_world:.0f} world units to its last stretch "
            f"under the climb limit: its dead-end tip climbed ground no ramp fits")
