"""The Team reinforcement point build_base_site stands beside each base: chooses open base-edge ground facing the field
and places the team's one point there, or keeps the point the team already has. It never moves or deletes a point;
blockers.py reports a missing or crowded one. Called only from tools_sites.build_base_site, inside its undo step."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from tededit import gameplay, shaping
from tededit.agent.authoring import district, relief_raster, route_profile, sites
from tededit.document import MapDocument
from tededit.templates import TemplateChoice

from . import reference, regularity
from .registry import AgentContext, AgentToolError
from .tools_objects import resolve_type

# At game start a team's Team_NN reinforcement point is its only drop point and its unit cap (0/0 and no
# drop without one). The 51 Team points of the 24 shipped land skirmish maps (2026-11-14) are one per team, every one a
# Team_NN_Reinforcement_Point_Plus2_Cap, standing 127 or more from their team's structures with 69% or more of the
# drop ring Clear ground outside them; a placed point meets those shipped minimums, stricter than the blocker's floor.
SHIPPED_MIN_TEAM_POINT_STRUCTURE_CLEARANCE_WORLD = 127.0
SHIPPED_MIN_TEAM_POINT_FREE_SHARE_RATIO = 0.69
# Candidates sit on rays round the base marker, at these shares of the plate outline's radius along each ray (on,
# inside and outside the plate edge); ranking is by field bearing and ring openness, not by this order.
TEAM_POINT_BEARING_STEP_DEGREES = 15
TEAM_POINT_EDGE_RATIOS: tuple[float, ...] = (1.0, 0.85, 1.15, 0.7)
HALF_TURN_DEGREES = 180.0
# measure_drop_ring's point id for a candidate that is not on the map yet.
PLANNED_POINT_ID = -1


class TeamPointReport(TypedDict):
    id: int | None
    type: str
    position: list[float] | None
    placed: bool
    drop_ring_free_share_ratio: float | None
    warning: str | None


@dataclass(frozen=True)
class TeamPointCandidate:
    position: sites.Point
    field_offset_degrees: float
    ring: sites.TeamDropRing


def find_team_point(context: AgentContext, team: int) -> TeamPointReport | None:
    """The team's first Team reinforcement point already on the map, reported as kept."""
    for placed in context.document.objects:
        name: str = context.provider.type_name(placed)
        if gameplay.TEAM_REINFORCEMENT_PATTERN.match(name) and gameplay.team_of(name) == team:
            return TeamPointReport(id=placed.objectid, type=name, position=[round(placed.position[0]),
                                   round(placed.position[1])], placed=False, drop_ring_free_share_ratio=None, warning=None)
    return None


def measure_field_bearing(context: AgentContext, team: int, base_position: sites.Point) -> float:
    """The bearing from the base toward the field: the nearest other Team base marker, else the playable centre."""
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    other_bases: list[sites.Point] = [(float(row.position[0]), float(row.position[1])) for row in report.rows
                                      if row.kind is gameplay.Kind.START and row.team not in (None, team)]
    if other_bases:
        return sites.bearing_degrees(base_position, min(other_bases, key=lambda other: math.dist(base_position, other)))
    xmin, xmax, ymin, ymax = _read_playable_box(context.document)
    return sites.bearing_degrees(base_position, ((xmin + xmax) * district.HALF_RATIO, (ymin + ymax) * district.HALF_RATIO))


def _read_playable_box(document: MapDocument) -> tuple[float, float, float, float]:
    xmin, xmax, ymin, ymax = document.placement_bounds()
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    if bounds is not None:
        (xmin, ymin), (xmax, ymax) = bounds
    return xmin, xmax, ymin, ymax


def _is_open_candidate(position: sites.Point, ring: sites.TeamDropRing, keep_outs: tuple[sites.KeepOut, ...],
                       box: tuple[float, float, float, float]) -> bool:
    xmin, xmax, ymin, ymax = box
    is_inside_bounds: bool = xmin <= position[0] <= xmax and ymin <= position[1] <= ymax
    is_off_objects: bool = all(math.dist(position, keep_out.centre) >= keep_out.radius_world for keep_out in keep_outs)
    is_open: bool = (ring.structure_clearance_world >= SHIPPED_MIN_TEAM_POINT_STRUCTURE_CLEARANCE_WORLD
                     and ring.free_share_ratio >= SHIPPED_MIN_TEAM_POINT_FREE_SHARE_RATIO)
    return is_inside_bounds and is_off_objects and is_open


def choose_team_point_position(context: AgentContext, team: int, base_position: sites.Point,
                               outline: district.Polygon, keep_outs: tuple[sites.KeepOut, ...]) -> TeamPointCandidate | None:
    """The open, routed base-edge candidate nearest the field bearing, the most open ring first among equals.

    Without an existing trail network only the shipped clearance and ring minimums apply. None when no candidate
    qualifies.
    """
    document: MapDocument = context.document
    footprints: tuple[district.Polygon, ...] = sites.find_team_drop_footprints(document, context.provider).get(team, ())
    field_bearing: float = measure_field_bearing(context, team, base_position)
    box: tuple[float, float, float, float] = _read_playable_box(document)
    web: np.ndarray = reference.find_trail_network(document)
    route_distance_world: np.ndarray | None = None
    if web.any():
        skeleton: np.ndarray = route_profile.prune_spurs(regularity.thin_road_mask(web))
        route_distance_world = relief_raster.measure_distance_cells(skeleton) * shaping.CELL
    candidates: list[TeamPointCandidate] = []
    for bearing in range(0, int(sites.FULL_TURN_DEGREES), TEAM_POINT_BEARING_STEP_DEGREES):
        edge_world: float = sites.measure_outline_radius_world(base_position, outline, bearing)
        offset_degrees: float = abs((bearing - field_bearing + HALF_TURN_DEGREES) % sites.FULL_TURN_DEGREES
                                    - HALF_TURN_DEGREES)
        for ratio in TEAM_POINT_EDGE_RATIOS:
            position: sites.Point = sites.point_at(base_position, bearing, edge_world * ratio)
            ring: sites.TeamDropRing = sites.measure_drop_ring(document, team, PLANNED_POINT_ID, position, footprints)
            if not _is_open_candidate(position, ring, keep_outs, box):
                continue
            # A point added after routing must be served by that web, as well as having a usable drop ring.
            row: int = round(position[1] / shaping.CELL)
            column: int = round(position[0] / shaping.CELL)
            if route_distance_world is not None and route_distance_world[row, column] > route_profile.MARKER_REACH_WORLD:
                continue
            candidates.append(TeamPointCandidate(position, offset_degrees, ring))
    return min(candidates, key=lambda candidate: (candidate.field_offset_degrees, -candidate.ring.free_share_ratio),
               default=None)


def ensure_team_point(context: AgentContext, team: int, base_position: sites.Point, outline: district.Polygon,
                      keep_outs: tuple[sites.KeepOut, ...]) -> TeamPointReport:
    """Keep the team's existing Team reinforcement point, or place one on open base-edge ground; mutates the map."""
    existing: TeamPointReport | None = find_team_point(context, team)
    if existing is not None:
        return existing
    type_name: str = gameplay.marker_type_name(context.provider, "land", gameplay.Kind.REINFORCEMENT.value, team)
    try:
        choice: TemplateChoice = resolve_type(context, type_name)
    except AgentToolError as error:
        # A mod without the type cannot have the point placed here; the warning and check_map's blocker say so.
        return TeamPointReport(id=None, type=type_name, position=None, placed=False, drop_ring_free_share_ratio=None,
                               warning=f"Team_{team:02d} reinforcement point not placed: {error}")
    candidate: TeamPointCandidate | None = choose_team_point_position(context, team, base_position, outline, keep_outs)
    if candidate is None:
        return TeamPointReport(id=None, type=type_name, position=None, placed=False, drop_ring_free_share_ratio=None,
                               warning=f"No open base-edge ground for Team_{team:02d}'s reinforcement point "
                                       f"within {route_profile.MARKER_REACH_WORLD:g} world units of existing trails (shipped "
                                       f"minimums {SHIPPED_MIN_TEAM_POINT_STRUCTURE_CLEARANCE_WORLD:g} world units from "
                                       f"structures, {SHIPPED_MIN_TEAM_POINT_FREE_SHARE_RATIO:.0%} of the ring Clear); "
                                       f"place_marker kind reinforcement player {team} on open Clear ground at the base "
                                       f"edge, its {sites.TEAM_DROP_RADIUS_WORLD:g}-unit drop ring clear of the team's "
                                       "structures and within reach of existing trails.")
    ids: list[int] = list(context.document.place_objects(context.provider, choice, [candidate.position]))
    return TeamPointReport(id=ids[0], type=choice.name, position=[round(value) for value in candidate.position],
                           placed=True, drop_ring_free_share_ratio=candidate.ring.free_share_ratio, warning=None)
