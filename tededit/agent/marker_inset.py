"""Team marker insets: how far each Team base marker of the planet's shipped skirmish map stands inside its nearest
playable edge, learned per reference team, and the rule a placed or moved Team marker keeps. On a reference with a
ring team (base_backing.TeamYard.is_ring) that team's marker must also leave room for the shelf shape_reference_relief
builds round its yard, and the edit guard registered by register_marker_inset_guard (called once from tededit.agent) refuses
any tool that puts a Team marker nearer the edge; elsewhere place_marker and edit_objects only warn.
It never moves a marker: a refusal or warning names the nearest allowed position toward the playable centre.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

from tededit import fields, gameplay, headless, shaping
from tededit.agent.authoring import relief_generator, sites
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

from .layer_profiles import read_document_role
from . import base_backing, base_separators, reference
from .registry import AgentContext, AgentToolError, EditGuard, register_edit_guard
from .tools_terrain import open_planet_reference

MARKER_INSET_GUARD_NAME = "team_marker_inset"
# A Team marker may stand this much nearer its playable edge than its reference team's: the shipped cohort's spread of
# Team marker insets as a robust standard deviation (interquartile range 464-695 over 53 markers on 24 land skirmish
# maps, divided by base_backing.NORMAL_INTERQUARTILE_SD_RATIO: 171), rounded down to whole cells. The median gap
# between one map's two teams (62) warned on accepted maps: an earlier Dantooine test's markers stand 600 in against 739 and 680.
MARKER_INSET_TOLERANCE_WORLD = 8 * shaping.CELL

# Learned insets by (GameData id, planet, map side); None when the planet's skirmish map gives none.
_MARKER_INSET_CACHE: dict[tuple[int, str, str, float], MarkerInsetProfile | None] = {}

# A Team marker by object id: its team and position, as the edit guard captures them.
TeamMarkers = dict[int, tuple[int, sites.Point]]


@dataclass(frozen=True)
class MarkerInsetProfile:
    """Each reference team's marker inset in team order and, for a ring team, the room its ring yard needs
    (relief_generator.estimate_ring_room_world); None for the other teams."""

    source: str
    team_insets_world: tuple[float, ...]
    team_ring_rooms_world: tuple[float | None, ...]

    @property
    def has_ring_team(self) -> bool:
        return any(room_world is not None for room_world in self.team_ring_rooms_world)

    def find_reference_team(self, team: int) -> int:
        """The reference team in the same place in team order; a map with more teams than the reference wraps round
        (Team_02 takes Team_00's), as base_support.SupportProfile.read_team does."""
        return team % len(self.team_insets_world)

    def read_required_inset_world(self, team: int) -> float:
        """The nearest a team's marker may stand to the playable edge: its reference team's less
        MARKER_INSET_TOLERANCE_WORLD, and never inside a ring team's room."""
        learned_world: float = self.team_insets_world[self.find_reference_team(team)] - MARKER_INSET_TOLERANCE_WORLD
        return max(learned_world, self.read_ring_room_world(team) or 0.0)

    def read_ring_room_world(self, team: int) -> float | None:
        return self.team_ring_rooms_world[self.find_reference_team(team)]


def measure_marker_inset_world(bounds: tuple[tuple[float, float], tuple[float, float]], position: sites.Point) -> float:
    """How far position stands inside the nearest side of the playable bounds (negative outside them)."""
    (min_x, min_y), (max_x, max_y) = bounds
    return min(position[0] - min_x, max_x - position[0], position[1] - min_y, max_y - position[1])


def read_team_markers(document: MapDocument, provider: TemplateProvider) -> TeamMarkers:
    return {row.objectid: (row.team, (float(row.position[0]), float(row.position[1])))
            for row in gameplay.marker_report(document, provider).rows
            if row.kind is gameplay.Kind.START and row.team is not None}


def measure_team_marker_insets(document: MapDocument, provider: TemplateProvider) -> tuple[float, ...] | None:
    """Each Team marker's inset in team order; None without playable bounds or Team markers."""
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    markers: list[tuple[int, sites.Point]] = sorted(read_team_markers(document, provider).values())
    if bounds is None or not markers:
        return None
    return tuple(measure_marker_inset_world(bounds, position) for _, position in markers)


def read_marker_inset(context: AgentContext) -> MarkerInsetProfile | None:
    """The planet's shipped skirmish map's marker insets, cached per game, planet and map size; None on space, without
    a game folder, planet, such a map or its Team markers. Read before an undo step opens (reference maps cannot load
    inside one): the edit guard's capture and place_marker's and edit_objects' prepare hooks do."""
    # The guard runs on every mutating tool, so the cheap checks come first.
    if not _has_game_folder(context.game) or context.document.kind != "land":
        return None
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    key: tuple[int, str, str, float] = (id(context.game.data), read_document_role(context.document),
                                        planet.casefold(), side_world)
    if key not in _MARKER_INSET_CACHE:
        _MARKER_INSET_CACHE[key] = _measure_marker_inset_profile(context, planet, side_world)
    return _MARKER_INSET_CACHE[key]


def _has_game_folder(game: headless.Game | None) -> bool:
    """Whether game reads a game folder's shipped maps; a test's stand-in (an in-memory catalogue without a root, or a
    bare sentinel object) does not."""
    return getattr(getattr(game, "data", None), "root", None) is not None


def _measure_marker_inset_profile(context: AgentContext, planet: str, side_world: float) -> MarkerInsetProfile | None:
    assert context.game is not None, "only a configured game has shipped references"
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, read_document_role(context.document), side_world=side_world)
    if found is None:
        return None
    insets_world: tuple[float, ...] | None = measure_team_marker_insets(
        found[1], headless.provider_for(found[1], reference.stock_context(context.game)))
    if insets_world is None:
        return None
    return MarkerInsetProfile(found[0], insets_world, _measure_ring_rooms_world(context, planet, len(insets_world)))


def _measure_ring_rooms_world(context: AgentContext, planet: str, team_count: int) -> tuple[float | None, ...]:
    """Per reference team in team order, the room the ring yard shape_reference_relief builds needs
    (relief_generator.estimate_ring_room_world); None for a team that is not ringed."""
    yard: base_backing.ReferenceYard | None = base_backing.read_reference_yard(context, planet)
    if yard is None:
        return (None,) * team_count
    separation: base_separators.BaseSeparation = base_separators.read_base_separation(context, planet)
    rooms_world: list[float | None] = []
    for team_yard in yard.teams:
        if not team_yard.is_ring:
            rooms_world.append(None)
            continue
        assert team_yard.yard_radius_world is not None, "a ring team's rays meet a wall, so it has a yard radius"
        rooms_world.append(relief_generator.estimate_ring_room_world(
            team_yard.yard_radius_world, base_separators.plan_yard_wrap(separation, team_yard)))
    return tuple(rooms_world)


def find_nearest_allowed_position(bounds: tuple[tuple[float, float], tuple[float, float]], position: sites.Point,
                                  required_world: float) -> sites.Point | None:
    """The point nearest position on the line toward the playable centre that stands required_world inside every
    side, rounded outward to a whole world unit; None when even the centre does not."""
    (min_x, min_y), (max_x, max_y) = bounds
    centre: sites.Point = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
    if measure_marker_inset_world(bounds, centre) < required_world:
        return None
    length_world: float = math.dist(position, centre)
    if length_world == 0.0:
        return centre
    direction: sites.Point = ((centre[0] - position[0]) / length_world, (centre[1] - position[1]) / length_world)
    # Each side's inset grows along the line by the direction's component toward the inside of that side.
    sides: tuple[tuple[float, float], ...] = ((position[0] - min_x, direction[0]), (max_x - position[0], -direction[0]),
                                              (position[1] - min_y, direction[1]), (max_y - position[1], -direction[1]))
    along_world: float = max([0.0] + [(required_world - inset_world) / growth_ratio
                                      for inset_world, growth_ratio in sides
                                      if inset_world < required_world and growth_ratio > 0.0])
    along_world = min(math.ceil(along_world), length_world)
    return (round(position[0] + direction[0] * along_world), round(position[1] + direction[1] * along_world))


def list_marker_inset_problems(document: MapDocument, profile: MarkerInsetProfile,
                               markers: TeamMarkers) -> list[str]:
    """One sentence per marker in markers that stands nearer the playable edge than its team's required inset."""
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    if bounds is None:
        # A new map has no playable bounds yet, so there is no edge to keep a marker from.
        return []
    problems: list[str] = []
    for team, position in markers.values():
        required_world: float = profile.read_required_inset_world(team)
        inset_world: float = measure_marker_inset_world(bounds, position)
        if inset_world >= required_world:
            continue
        allowed: sites.Point | None = find_nearest_allowed_position(bounds, position, required_world)
        where: str = ("no position on this map's playable area stands that far in" if allowed is None
                      else f"the nearest allowed position toward the map centre is {list(allowed)}")
        ring_room_world: float | None = profile.read_ring_room_world(team)
        reason: str = ("" if ring_room_world is None else
                       f" (room for its ring yard's shelf and scarp: {ring_room_world:.0f})")
        problems.append(f"Team {team} base marker at ({position[0]:.0f}, {position[1]:.0f}) stands {inset_world:.0f} "
                        f"inside the playable edge; {profile.source}'s Team {profile.find_reference_team(team)} "
                        f"stands {profile.team_insets_world[profile.find_reference_team(team)]:.0f} in, so at "
                        f"least {required_world:.0f}{reason}; {where}.")
    return problems


def list_moved_marker_warnings(context: AgentContext, object_ids: set[int]) -> list[str]:
    """place_marker's and edit_objects' warnings for the Team markers among object_ids on a reference whose yards
    are not walled (a walled one's guard refuses them instead)."""
    profile: MarkerInsetProfile | None = read_marker_inset(context)
    if profile is None or profile.has_ring_team:
        return []
    moved: TeamMarkers = {object_id: marker for object_id, marker in
                          read_team_markers(context.document, context.provider).items() if object_id in object_ids}
    return list_marker_inset_problems(context.document, profile, moved)


def prepare_marker_inset(context: AgentContext, arguments: dict[str, object]) -> None:
    read_marker_inset(context)


def _capture_team_markers(context: AgentContext) -> tuple[MarkerInsetProfile | None, TeamMarkers]:
    profile: MarkerInsetProfile | None = read_marker_inset(context)
    if profile is None or not profile.has_ring_team:
        return profile, {}
    return profile, read_team_markers(context.document, context.provider)


def _refuse_walled_marker_moves(context: AgentContext, captured: object) -> None:
    profile: MarkerInsetProfile | None
    before: TeamMarkers
    profile, before = cast(tuple[MarkerInsetProfile | None, TeamMarkers], captured)
    if profile is None or not profile.has_ring_team:
        return
    moved: TeamMarkers = {object_id: marker for object_id, marker in
                          read_team_markers(context.document, context.provider).items()
                          if before.get(object_id) != marker}
    problems: list[str] = list_marker_inset_problems(context.document, profile, moved)
    if problems:
        raise AgentToolError("Refused, the edit was rolled back: " + " ".join(problems))


def register_marker_inset_guard() -> None:
    register_edit_guard(EditGuard(MARKER_INSET_GUARD_NAME, _capture_team_markers, _refuse_walled_marker_moves))
