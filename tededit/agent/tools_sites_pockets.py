"""Base exit discovery and approach measurement for build_base_site. It measures and warns only: it never edits
terrain, because backing relief belongs in the relief layer (shape_landform or shape_reference_relief before routes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np

from tededit import balance, headless, paths, shaping
from tededit.agent.authoring import sites
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from .layer_profiles import read_document_role
from . import playability, reference
from .registry import AgentContext
from .tools_terrain import open_planet_reference, read_generated_heaps
from .playability import APPROACH_CLASS, BaseApproach, MAX_APPROACH_RING_OPEN_SHARE_RATIO, SHIPPED_BASE_APPROACH_COUNT_RANGE, measure_base_approach

if TYPE_CHECKING:
    from .tools_layout import StoredLayoutPlan

EXIT_MERGE_DEGREES = 25.0
# A road crossing this radius round the base marker leaves the base there: the crossing is one of its exits.
BASE_EXIT_RADIUS_WORLD = 500.0
# Reference approach ranges by (game data id, planet, map side); shipped maps never change within a session.
_APPROACH_RANGE_CACHE: dict[tuple[int, str, str, float], tuple[int, int]] = {}


class PocketReport(TypedDict):
    approach_count: int
    approach_ring_open_share: float
    approach_count_range: list[int]
    road_exit_bearings_degrees: list[float]
    road_exits_open: list[bool]
    backing_cut_cells: int
    is_defensible: bool
    warnings: list[str]


def _list_curve_exits(curve: np.ndarray, centre: sites.Point) -> list[float]:
    radius_world: np.ndarray = np.linalg.norm(curve - centre, axis=1)
    crossings: np.ndarray = np.flatnonzero((radius_world[:-1] < BASE_EXIT_RADIUS_WORLD)
                                          != (radius_world[1:] < BASE_EXIT_RADIUS_WORLD))
    bearings: list[float] = []
    for index in crossings:
        point: np.ndarray = curve[index] if radius_world[index] >= BASE_EXIT_RADIUS_WORLD else curve[index + 1]
        bearings.append(sites.bearing_degrees(centre, tuple(point)))
    return bearings


def _merge_exit_bearings(bearings: list[float]) -> tuple[float, ...]:
    merged: list[float] = []
    for bearing in bearings:
        if all(sites.angle_between_degrees(bearing, other) >= EXIT_MERGE_DEGREES for other in merged):
            merged.append(bearing)
    return tuple(merged)


@dataclass(frozen=True)
class RoadExit:
    bearing_degrees: float
    road: str            # the stored path's name, or "planned route N" for a stored layout plan's route
    is_carved: bool      # a stored land road; a planned route is only a plan until apply_layout carves it


@dataclass(frozen=True)
class CarvedExits:
    """A base's exits on carved roads, and the stored plan's exits no carved road follows (a plan
    stored but never applied put an exit on base 1's only split point)."""
    exits: tuple[RoadExit, ...]
    unapplied_plan_exits: tuple[RoadExit, ...]

    @property
    def exits_degrees(self) -> tuple[float, ...]:
        return tuple(road_exit.bearing_degrees for road_exit in self.exits)


def list_road_exits(document: MapDocument, centre: sites.Point) -> list[RoadExit]:
    """Every crossing of BASE_EXIT_RADIUS_WORLD round the centre by a stored layout plan's route or a stored land
    road, plan routes first."""
    stored: StoredLayoutPlan | None = cast("StoredLayoutPlan | None", document._agent_layout_plan)
    roads: list[tuple[str, np.ndarray, bool]] = []
    if stored is not None:
        roads = [(f"planned route {index}", np.asarray(route.points, dtype=float), False)
                 for index, route in enumerate(stored.plan.routes)]
    # Applied roads may include an objective branch added after the layout plan; its crossing is an exit too.
    roads.extend((path.name, np.asarray(path.points, dtype=float), True) for path in document.sidecar.paths
                 if paths.is_land_route(path.recipe))
    return [RoadExit(bearing, name, is_carved) for name, curve, is_carved in roads
            for bearing in _list_curve_exits(curve, centre)]


def read_base_exits(document: MapDocument, centre: sites.Point, fallback: tuple[float, ...]) -> tuple[float, ...]:
    bearings: list[float] = [road_exit.bearing_degrees for road_exit in list_road_exits(document, centre)]
    return _merge_exit_bearings(bearings) if bearings else fallback


def read_carved_base_exits(document: MapDocument, centre: sites.Point) -> CarvedExits:
    """The exits of carved roads, merged as read_base_exits merges, and the plan exits farther than EXIT_MERGE_DEGREES
    from every carved one: an applied plan's routes lie along its carved roads, so only an unapplied plan's stand
    apart."""
    road_exits: list[RoadExit] = list_road_exits(document, centre)
    carved: list[RoadExit] = []
    for road_exit in road_exits:
        if road_exit.is_carved and _is_apart(road_exit, carved):
            carved.append(road_exit)
    unapplied: tuple[RoadExit, ...] = tuple(road_exit for road_exit in road_exits
                                            if not road_exit.is_carved and _is_apart(road_exit, carved))
    return CarvedExits(tuple(carved), unapplied)


def _is_apart(road_exit: RoadExit, others: list[RoadExit]) -> bool:
    return all(sites.angle_between_degrees(road_exit.bearing_degrees, other.bearing_degrees) >= EXIT_MERGE_DEGREES
               for other in others)


def read_reference_approach_range(context: AgentContext, planet: str | None) -> tuple[int, int]:
    """Open the reference before the base tool starts its undo step; use its own base counts when present. Cached per
    game, planet and map size: relief and both bases ask for it."""
    if context.game is None or not planet:
        return SHIPPED_BASE_APPROACH_COUNT_RANGE
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key in _APPROACH_RANGE_CACHE:
        return _APPROACH_RANGE_CACHE[key]
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, role, side_world=side_world)
    if found is None:
        return SHIPPED_BASE_APPROACH_COUNT_RANGE
    stock: headless.Game = reference.stock_context(context.game)
    _APPROACH_RANGE_CACHE[key] = measure_reference_approach_range(found[1], headless.provider_for(found[1], stock))
    return _APPROACH_RANGE_CACHE[key]


def measure_reference_approach_range(document: MapDocument, provider: TemplateProvider) -> tuple[int, int]:
    measured: playability.PlayabilityMeasurement = playability.measure_playability(document, provider)
    counts: list[int] = [base.approach_count for base in measured.bases]
    return (min(counts), max(counts)) if counts else SHIPPED_BASE_APPROACH_COUNT_RANGE


def build_approach_crossable(document: MapDocument, provider: TemplateProvider) -> np.ndarray:
    """The playable cells vehicles cross, as base approaches are measured on."""
    inputs: balance.BalanceInputs = balance.prepare(document, provider, APPROACH_CLASS)
    return (balance.crossable(inputs.passability, APPROACH_CLASS, inputs.block_count > 0)
            & reference.build_playable_mask(document))


def measure_base_pocket(document: MapDocument, provider: TemplateProvider, team: int, centre: sites.Point,
                        approach_range: tuple[int, int] = SHIPPED_BASE_APPROACH_COUNT_RANGE,
                        exits_degrees: tuple[float, ...] = (), clearing: np.ndarray | None = None) -> PocketReport:
    """Approach count and ring openness as playability_report reads them, with a warning outside the shipped range."""
    crossable: np.ndarray = build_approach_crossable(document, provider)
    measured: BaseApproach = measure_base_approach(crossable, team, centre)
    minimum, maximum = approach_range
    ring: np.ndarray = playability.sample_base_approach_ring(crossable, centre)
    exits_open: list[bool] = [bool(ring[round(bearing / sites.FULL_TURN_DEGREES * len(ring)) % len(ring)])
                              for bearing in exits_degrees]
    heaps: np.ndarray | None = read_generated_heaps(document)
    cut_cells: int = 0 if heaps is None or clearing is None else int(np.count_nonzero(heaps & clearing))
    warnings: list[str] = []
    remedy: str = (" Backing belongs to the relief layer (shape_reference_relief before routes); "
                   "report this base as not_at_g4.")
    if not minimum <= measured.approach_count <= maximum:
        warnings.append(f"Base team {team} has {measured.approach_count} approaches; learned range {minimum}-{maximum}." + remedy)
    if measured.approach_ring_open_share > MAX_APPROACH_RING_OPEN_SHARE_RATIO:
        warnings.append(f"Base team {team} has {measured.approach_count} approaches and "
            f"{measured.approach_ring_open_share:.0%} of its approach ring open; cap {MAX_APPROACH_RING_OPEN_SHARE_RATIO:.0%}." + remedy)
    if not all(exits_open):
        closed_exits: list[float] = [bearing for bearing, is_open in zip(exits_degrees, exits_open) if not is_open]
        warnings.append(f"Base team {team} has stored road exits outside open approach runs: {closed_exits} degrees." + remedy)
    if cut_cells:
        warnings.append(f"Base team {team} clearing cuts {cut_cells} generated backing cells." + remedy)
    return {"approach_count": measured.approach_count, "approach_ring_open_share": measured.approach_ring_open_share,
            "approach_count_range": list(approach_range), "road_exit_bearings_degrees": list(exits_degrees),
            "road_exits_open": exits_open, "backing_cut_cells": cut_cells, "is_defensible": not warnings, "warnings": warnings}
