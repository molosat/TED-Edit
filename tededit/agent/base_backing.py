"""Read Team markers for relief generation and report the backing it produces; learn, per reference team, what closes
its base's yard and whether that yard is ringed (measure_reference_yard), which relief then builds a shelf for.
This module measures approaches; it never adjusts terrain to an openness measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypedDict

import numpy as np

from tededit import balance, gameplay, headless, shaping, slope_rule
from tededit.agent.authoring import relief_generator
from tededit.document import MapDocument
from tededit.agent.authoring.sites import Point, read_campaign_base_position, read_campaign_marker_position
from tededit.templates import TemplateProvider

from .layer_profiles import ROLE_CAMPAIGN, read_document_role
from . import playability, reference
from .registry import AgentContext, AgentToolError
from .tools_terrain import open_planet_reference

# Shipped bases stand a median 560 world units inside the playable edge.
SHIPPED_BASE_EDGE_INSET_WORLD = 560.0
CENTRE_RATIO = 0.5
# Relief indexes the defending side independently of the campaign marker owner.
CAMPAIGN_DEFENDER_TEAM = 1
# A seat shrunk below half its drawn shape no longer backs the base like the reference's 86th-percentile massif.
MIN_SEATED_TARGET_SHARE_RATIO = 0.5
# Local copy of sites.FULL_TURN_DEGREES: this module names its base lists `sites`.
FULL_TURN_DEGREES = 360.0
YARD_ENCLOSURE_RADIUS_WORLD = 800.0
# What closes a reference team's yard is read on a ray every YARD_KIND_STEP_DEGREES, sampled every
# YARD_KIND_SAMPLE_WORLD from YARD_KIND_SKIP_WORLD (nearer Steep is the marker's own knoll or plate edge: shipped Hoth
# Team_01 stands on Steep) out to YARD_KIND_RAY_END_WORLD; a ray is closed when it meets Steep, or leaves the map,
# before YARD_ENCLOSURE_RADIUS_WORLD. The wall it meets runs on over Steep until a gap longer than
# YARD_WALL_RUN_GAP_WORLD.
YARD_KIND_STEP_DEGREES = 2.0
YARD_KIND_SAMPLE_WORLD = 10.0
YARD_KIND_SKIP_WORLD = 200.0
YARD_KIND_RAY_END_WORLD = 1500.0
YARD_WALL_RUN_GAP_WORLD = 80.0
# The yard floor is the median height of the non-Steep ground within this radius of the marker.
YARD_FLOOR_RADIUS_WORLD = 300.0
# A wall's kind: a crest this far over the yard floor reads as a wall from the game camera, a mass when it is thicker
# than YARD_THIN_WALL_WORLD or has raised or unplayable ground behind it, otherwise a freestanding ridge. A lower wall
# whose ground YARD_BEYOND_WALL_WORLD past it lies YARD_SHELF_DROP_WORLD under the floor is a shelf's scarp, one whose
# ground there stands YARD_STEP_UP_WORLD over the floor a step up, anything else a low bank. A wall met beyond the
# playable edge is the map's frame.
YARD_WALL_RISE_WORLD = 40.0
YARD_THIN_WALL_WORLD = 400.0
YARD_BEYOND_WALL_WORLD = 150.0
YARD_SHELF_DROP_WORLD = 15.0
YARD_STEP_UP_WORLD = 25.0
WALL_FRAME = "frame"
WALL_MASS = "mass"
WALL_RIDGE = "ridge"
WALL_SCARP = "scarp"
WALL_STEP_UP = "stepup"
WALL_BANK = "bank"
# A ray that meets no Steep within YARD_ENCLOSURE_RADIUS_WORLD: open, or off the map before it (closed).
WALL_OPEN = "open"
WALL_MAP_EDGE = "mapedge"
# A team's yard is ringed when this share of its rays is closed and no open run is wider than the cap: 12 of the 53
# shipped bases (0.85 alone is no clean cut: eight more read 0.79-0.83, so the open run decides too).
RING_MIN_CLOSED_RATIO = 0.85
RING_MAX_OPEN_RUN_DEGREES = 45.0
# A ring is rock round a yard, not only a platform edge: shipped Kamino Team_01 reads closed 0.93 but meets rock (mass,
# ridge or frame) on 0.03 of its rays; the least rocky true ring, Honoghr Team_00, meets it on 0.14.
RING_MIN_ROCK_SHARE_RATIO = 0.1
# A wall distance's wobble is its spread about its running median over this many degrees (a high-pass).
EDGE_WOBBLE_WINDOW_DEGREES = 25.0
YARD_QUARTILE_PERCENTS: tuple[float, float] = (25.0, 75.0)
# A normal distribution's interquartile range in standard deviations.
NORMAL_INTERQUARTILE_SD_RATIO = 1.349
# Learned yards by (game data id, planet, map side); shipped maps never change within a session.
_YARD_CACHE: dict[tuple[int, str, str, float], ReferenceYard | None] = {}


@dataclass(frozen=True)
class TeamMarker:
    team: int
    position_world: tuple[float, float]


@dataclass(frozen=True)
class TeamBaseSite:
    team: int
    site: relief_generator.BaseSite

    @property
    def position_world(self) -> tuple[float, float]:
        return self.site.col_cell * shaping.CELL, self.site.row_cell * shaping.CELL


@dataclass(frozen=True)
class RingPlan:
    """A ring team's yard radius and the shelf relief builds round it (base_separators.plan_yard_wrap)."""

    yard_radius_world: float
    wrap: relief_generator.YardWrap


@dataclass(frozen=True)
class TeamYard:
    """What closes one reference team's yard (measure_team_yard): shares of its rays by the kind of wall each meets
    first, and the shelf its scarps stand on."""

    closed_ratio: float              # rays meeting Steep or leaving the map before YARD_ENCLOSURE_RADIUS_WORLD
    open_run_degrees: float          # the widest run of open rays
    scarp_share_ratio: float
    mass_share_ratio: float
    ridge_share_ratio: float
    frame_share_ratio: float
    shelf_step_world: float          # median drop from the floor to the ground past its scarps; 0 without one
    edge_wobble_world: float         # wobble of the closed rays' wall distance (EDGE_WOBBLE_WINDOW_DEGREES)
    # The closed rays' median wall distance and its spread: the interquartile range over a normal's
    # (NORMAL_INTERQUARTILE_SD_RATIO); both None when no ray meets a wall.
    yard_radius_world: float | None
    yard_radius_spread_world: float | None

    @property
    def rock_share_ratio(self) -> float:
        return self.mass_share_ratio + self.ridge_share_ratio + self.frame_share_ratio

    @property
    def is_ring(self) -> bool:
        is_closed: bool = (self.closed_ratio >= RING_MIN_CLOSED_RATIO
                           and self.open_run_degrees <= RING_MAX_OPEN_RUN_DEGREES)
        return is_closed and self.rock_share_ratio >= RING_MIN_ROCK_SHARE_RATIO and self.yard_radius_world is not None


@dataclass(frozen=True)
class ReferenceYard:
    """How the reference's base markers stand in their yards (measure_reference_yard): one TeamYard per marker in
    team order."""

    source: str
    teams: tuple[TeamYard, ...]

    def read_team(self, team: int) -> TeamYard:
        """The reference team in the same place in team order; a map with more teams than the reference wraps round
        (Team_02 takes Team_00's), as base_support.SupportProfile.read_team does."""
        return self.teams[team % len(self.teams)]

    def is_ring_team(self, team: int) -> bool:
        return self.read_team(team).is_ring

    @property
    def has_ring(self) -> bool:
        return any(team_yard.is_ring for team_yard in self.teams)


def _measure_open_run_degrees(is_closed: np.ndarray) -> float:
    """The widest run of open rays round the turn, in degrees."""
    if is_closed.all():
        return 0.0
    # Rolled to start on a closed ray, so a run across the first bearing is counted once.
    rolled_open: np.ndarray = np.roll(~is_closed, -int(np.argmax(is_closed)))
    edges: np.ndarray = np.diff(np.concatenate(([0], rolled_open.astype(int), [0])))
    lengths: np.ndarray = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(lengths.max()) * YARD_KIND_STEP_DEGREES


def _measure_edge_wobble_world(walls_world: np.ndarray) -> float:
    """The standard deviation of walls_world (the closed rays' wall distances in bearing order) about their running
    median over EDGE_WOBBLE_WINDOW_DEGREES, wrapping round the turn; 0 for too few rays."""
    half_window: int = round(EDGE_WOBBLE_WINDOW_DEGREES / YARD_KIND_STEP_DEGREES / 2.0)
    if len(walls_world) <= 2 * half_window:
        return 0.0
    windows: np.ndarray = np.stack([np.roll(walls_world, shift) for shift in range(-half_window, half_window + 1)])
    return float(np.std(walls_world - np.median(windows, axis=0)))


def _classify_wall(heights_world: np.ndarray, steep: np.ndarray, playable: np.ndarray, rows: np.ndarray,
                   cols: np.ndarray, floor_world: float) -> tuple[str, float]:
    """The kind of wall one ray meets (YARD_WALL_RISE_WORLD and the constants after it), and the drop from the floor
    to the ground past it; rows and cols are the ray's samples from its first Steep one on."""
    gap_samples: int = round(YARD_WALL_RUN_GAP_WORLD / YARD_KIND_SAMPLE_WORLD)
    end: int = 0
    gap: int = 0
    for index in range(len(rows)):
        if steep[rows[index], cols[index]]:
            end, gap = index, 0
            continue
        gap += 1
        if gap > gap_samples:
            break
    thickness_world: float = (end + 1) * YARD_KIND_SAMPLE_WORLD
    crest_world: float = float(heights_world[rows[:end + 1], cols[:end + 1]].max()) - floor_world
    beyond: int = min(end + round(YARD_BEYOND_WALL_WORLD / YARD_KIND_SAMPLE_WORLD), len(rows) - 1)
    beyond_world: float = float(heights_world[rows[beyond], cols[beyond]]) - floor_world
    if not playable[rows[0], cols[0]]:
        return WALL_FRAME, -beyond_world
    if crest_world >= YARD_WALL_RISE_WORLD:
        is_freestanding: bool = (thickness_world <= YARD_THIN_WALL_WORLD and bool(playable[rows[beyond], cols[beyond]])
                                 and beyond_world < YARD_WALL_RISE_WORLD)
        return (WALL_RIDGE if is_freestanding else WALL_MASS), -beyond_world
    if beyond_world <= -YARD_SHELF_DROP_WORLD:
        return WALL_SCARP, -beyond_world
    return (WALL_STEP_UP if beyond_world >= YARD_STEP_UP_WORLD else WALL_BANK), -beyond_world


def measure_team_yard(heights_world: np.ndarray, steep: np.ndarray, playable: np.ndarray,
                      marker_world: tuple[float, float]) -> TeamYard:
    """What closes the yard round one reference marker (TeamYard)."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(steep.shape)
    distance_world: np.ndarray = np.hypot(cols * shaping.CELL - marker_world[0], rows * shaping.CELL - marker_world[1])
    floor_cells: np.ndarray = (distance_world < YARD_FLOOR_RADIUS_WORLD) & ~steep
    marker_cell: tuple[int, int] = (round(marker_world[1] / shaping.CELL), round(marker_world[0] / shaping.CELL))
    floor_world: float = float(np.median(heights_world[floor_cells]) if floor_cells.any()
                               else heights_world[marker_cell])
    steps_world: np.ndarray = np.arange(YARD_KIND_SKIP_WORLD, YARD_KIND_RAY_END_WORLD, YARD_KIND_SAMPLE_WORLD)
    kinds: list[str] = []
    walls_world: list[float] = []
    drops_world: list[float] = []
    for bearing_degrees in np.arange(0.0, FULL_TURN_DEGREES, YARD_KIND_STEP_DEGREES):
        ray_rows: np.ndarray = np.rint((marker_world[1] + steps_world * math.sin(math.radians(bearing_degrees)))
                                       / shaping.CELL).astype(int)
        ray_cols: np.ndarray = np.rint((marker_world[0] + steps_world * math.cos(math.radians(bearing_degrees)))
                                       / shaping.CELL).astype(int)
        is_on_map: np.ndarray = ((ray_rows >= 0) & (ray_rows < steep.shape[0])
                                 & (ray_cols >= 0) & (ray_cols < steep.shape[1]))
        on_map_count: int = len(is_on_map) if is_on_map.all() else int(np.argmin(is_on_map))
        ray_rows, ray_cols = ray_rows[:on_map_count], ray_cols[:on_map_count]
        is_steep: np.ndarray = steep[ray_rows, ray_cols]
        first: int = int(np.argmax(is_steep))
        meets_wall: bool = bool(is_steep.any()) and steps_world[first] < YARD_ENCLOSURE_RADIUS_WORLD
        if not meets_wall:
            leaves_map: bool = on_map_count == 0 or steps_world[on_map_count - 1] < YARD_ENCLOSURE_RADIUS_WORLD
            kinds.append(WALL_MAP_EDGE if leaves_map else WALL_OPEN)
            continue
        kind: str
        drop_world: float
        kind, drop_world = _classify_wall(heights_world, steep, playable, ray_rows[first:], ray_cols[first:],
                                          floor_world)
        kinds.append(kind)
        walls_world.append(float(steps_world[first]))
        if kind == WALL_SCARP:
            drops_world.append(drop_world)
    kind_names: np.ndarray = np.array(kinds)
    has_walls: bool = bool(walls_world)
    lower_world: float
    upper_world: float
    lower_world, upper_world = np.percentile(walls_world, YARD_QUARTILE_PERCENTS) if has_walls else (0.0, 0.0)
    return TeamYard(
        closed_ratio=float(np.mean(kind_names != WALL_OPEN)),
        open_run_degrees=_measure_open_run_degrees(kind_names != WALL_OPEN),
        scarp_share_ratio=float(np.mean(kind_names == WALL_SCARP)),
        mass_share_ratio=float(np.mean(kind_names == WALL_MASS)),
        ridge_share_ratio=float(np.mean(kind_names == WALL_RIDGE)),
        frame_share_ratio=float(np.mean(kind_names == WALL_FRAME)),
        shelf_step_world=float(np.median(drops_world)) if drops_world else 0.0,
        edge_wobble_world=_measure_edge_wobble_world(np.array(walls_world)),
        yard_radius_world=float(np.median(walls_world)) if has_walls else None,
        yard_radius_spread_world=(float(upper_world - lower_world) / NORMAL_INTERQUARTILE_SD_RATIO
                                  if has_walls else None))


def measure_reference_yard(source: str, document: MapDocument, provider: TemplateProvider) -> ReferenceYard | None:
    """Each reference marker's TeamYard in team order (sorted as marker_inset sorts its insets); None without Team
    markers."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    steep: np.ndarray = slope_rule.steep_plane_world(heights_world)
    playable: np.ndarray = reference.build_playable_mask(document)
    markers: list[TeamMarker] = sorted(read_team_markers(document, provider),
                                       key=lambda marker: (marker.team, marker.position_world))
    if not markers:
        return None
    return ReferenceYard(source, tuple(measure_team_yard(heights_world, steep, playable, marker.position_world)
                                       for marker in markers))


def read_reference_yard(context: AgentContext, planet: str | None) -> ReferenceYard | None:
    """The planet's shipped skirmish map's yard, cached per game, planet and map size; None without a game, planet,
    such a map or Team markers on it. Read it before an undo step opens (reference maps cannot load inside one)."""
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key not in _YARD_CACHE:
        found: tuple[str, MapDocument] | None = open_planet_reference(
            context.game, planet, role, side_world=side_world)
        _YARD_CACHE[key] = None if found is None else measure_reference_yard(
            found[0], found[1], headless.provider_for(found[1], reference.stock_context(context.game)))
    return _YARD_CACHE[key]


class BaseBacking(TypedDict):
    team: int
    seated: bool
    seating_attempted: bool
    back_bearing_degrees: float
    seated_bearing_degrees: float | None
    seated_massif_hectares: float
    seated_target_hectares: float | None
    approach_count: int
    approach_ring_open_share: float


def read_team_markers(document: MapDocument, provider: TemplateProvider | None) -> tuple[TeamMarker, ...]:
    if document.kind == "land" and read_document_role(document) == ROLE_CAMPAIGN:
        base_position_world: Point | None = read_campaign_base_position(document)
        return () if base_position_world is None else (TeamMarker(CAMPAIGN_DEFENDER_TEAM, base_position_world),)
    if provider is None:
        return ()
    report: gameplay.MarkerReport = gameplay.marker_report(document, provider)
    return tuple(TeamMarker(row.team, (float(row.position[0]), float(row.position[1]))) for row in report.rows
                 if row.kind is gameplay.Kind.START and row.team is not None)


def read_start_marker_positions(document: MapDocument,
                                 provider: TemplateProvider | None) -> list[tuple[float, float]]:
    return [marker.position_world for marker in read_team_markers(document, provider)]


def build_vehicle_crossable(context: AgentContext) -> np.ndarray:
    inputs: balance.BalanceInputs = balance.prepare(context.document, context.provider, playability.APPROACH_CLASS)
    return (balance.crossable(inputs.passability, playability.APPROACH_CLASS, inputs.block_count > 0)
             & reference.build_playable_mask(context.document))


def read_campaign_arrival_yard(document: MapDocument) -> relief_generator.BaseSite | None:
    arrival_world: Point | None = read_campaign_marker_position(document, gameplay.ENTRY_NAME)
    if arrival_world is None:
        return None
    return relief_generator.BaseSite(row_cell=arrival_world[1] / shaping.CELL,
                                     col_cell=arrival_world[0] / shaping.CELL, back_bearing_radians=0.0)


def read_base_sites(context: AgentContext, region: np.ndarray, *, skip_backed: bool,
                    rings: dict[int, RingPlan] | None = None) -> tuple[TeamBaseSite, ...]:
    """Team starts or the campaign base in region, backed away from the opposing side, with the shipped yard
    (relief_generator.BASE_YARD_RADIUS_WORLD) kept clear round it, or for a team in rings its reference team's yard and
    ring; skip_backed leaves out markers whose ring is already closed."""
    markers: tuple[TeamMarker, ...] = read_team_markers(context.document, context.provider)
    if not markers or not region.any():
        return ()
    if context.document.passability is None:
        raise AgentToolError("Base backing needs readable passability to measure the Team markers' approaches")
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(region)
    playable_rows: np.ndarray
    playable_cols: np.ndarray
    playable_rows, playable_cols = np.nonzero(reference.build_playable_mask(context.document))
    centre_world: np.ndarray = np.array((playable_cols.min() + playable_cols.max(),
                                         playable_rows.min() + playable_rows.max())) * shaping.CELL * CENTRE_RATIO
    # A campaign base's enemy arrives at the attacker entry, so backing faces away from it.
    arrival_world: Point | None = read_campaign_marker_position(context.document, gameplay.ENTRY_NAME)
    lone_origin_world: np.ndarray = centre_world if arrival_world is None else np.asarray(arrival_world)
    crossable: np.ndarray | None = build_vehicle_crossable(context) if skip_backed else None
    sites: list[TeamBaseSite] = []
    for marker in markers:
        col_cell: float = marker.position_world[0] / shaping.CELL
        row_cell: float = marker.position_world[1] / shaping.CELL
        is_in_rows: bool = rows.min() <= row_cell <= rows.max()
        is_in_cols: bool = cols.min() <= col_cell <= cols.max()
        if not is_in_rows or not is_in_cols:
            continue
        measured: playability.BaseApproach | None = (None if crossable is None else
            playability.measure_base_approach(crossable, marker.team, marker.position_world))
        if measured is not None and measured.approach_ring_open_share <= playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO:
            continue
        # Backing faces away from the enemy: the bearing from the other teams' mean position (lone origin if alone).
        other_positions_world: list[tuple[float, float]] = [other.position_world for other in markers if other.team != marker.team]
        origin_world: np.ndarray = np.mean(other_positions_world, axis=0) if other_positions_world else lone_origin_world
        direction_world: np.ndarray = np.asarray(marker.position_world) - origin_world
        bearing_radians: float = math.atan2(float(direction_world[1]), float(direction_world[0]))
        ring: RingPlan | None = (rings or {}).get(marker.team)
        site: relief_generator.BaseSite = (
            relief_generator.BaseSite(float(row_cell), float(col_cell), bearing_radians) if ring is None else
            relief_generator.BaseSite(float(row_cell), float(col_cell), bearing_radians, ring.yard_radius_world,
                                      ring.wrap))
        sites.append(TeamBaseSite(marker.team, site))
    return tuple(sites)


def measure_base_backing(context: AgentContext, sites: tuple[TeamBaseSite, ...],
                         seated_labels: tuple[int | None, ...], areas_hectares: tuple[float, ...],
                         seating_sites: tuple[TeamBaseSite, ...],
                         seats: tuple[relief_generator.BackingSeat, ...] = (), *,
                         sliver_max_width_world: float) -> list[BaseBacking]:
    """Each base's seat and approaches, counted with sliver_max_width_world as playability_report counts them."""
    if not sites:
        return []
    crossable: np.ndarray = build_vehicle_crossable(context)
    reports: list[BaseBacking] = []
    labels_by_team: dict[int, int | None] = {base.team: label for base, label in zip(seating_sites, seated_labels)}
    seats_by_team: dict[int, relief_generator.BackingSeat] = {base.team: seat for base, seat in zip(seating_sites, seats)}
    for base in sites:
        label: int | None = labels_by_team.get(base.team)
        seat: relief_generator.BackingSeat = seats_by_team.get(base.team, relief_generator.BackingSeat(None, None))
        measured: playability.BaseApproach = playability.measure_base_approach(crossable, base.team, base.position_world,
                                                                               sliver_max_width_world)
        reports.append({"team": base.team, "seated": label is not None,
            "seating_attempted": base.team in labels_by_team,
            "back_bearing_degrees": math.degrees(base.site.back_bearing_radians),
            "seated_bearing_degrees": None if seat.bearing_radians is None else math.degrees(seat.bearing_radians),
            "seated_massif_hectares": 0.0 if label is None else areas_hectares[label - 1],
            "seated_target_hectares": seat.target_hectares,
            "approach_count": measured.approach_count, "approach_ring_open_share": measured.approach_ring_open_share})
    return reports


def _list_backing_problems(report: BaseBacking, approach_range: tuple[int, int]) -> list[str]:
    problems: list[str] = []
    open_share_cap_ratio: float = playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO
    if report["seating_attempted"] and not report["seated"]:
        problems.append("backing massif did not seat")
    if report["approach_ring_open_share"] > open_share_cap_ratio:
        problems.append(f"approach ring open share {report['approach_ring_open_share']:.3f}, cap {open_share_cap_ratio:.2f}")
    minimum, maximum = approach_range
    if not minimum <= report["approach_count"] <= maximum:
        problems.append(f"{report['approach_count']} approaches, learned range {minimum}-{maximum}")
    return problems


def list_short_seats(seating_sites: tuple[TeamBaseSite, ...], generated: relief_generator.GeneratedRelief) -> list[str]:
    """One line per base whose backing massif seated under MIN_SEATED_TARGET_SHARE_RATIO of its target, which
    shape_reference_relief refuses: an earlier Hoth test's 15-17 ha seats against 56-87 ha targets were only warned about, and the
    workflow carried on with its bases in the open."""
    short: list[str] = []
    for base, label, seat in zip(seating_sites, generated.seated_base_labels, generated.seats):
        if label is None or seat.target_hectares is None:
            continue
        seated_hectares: float = generated.massif_areas_hectares[label - 1]
        if seated_hectares >= seat.target_hectares * MIN_SEATED_TARGET_SHARE_RATIO:
            continue
        short.append(f"Team_{base.team:02d}: backing massif seated {seated_hectares:.1f} ha, under "
                     f"{MIN_SEATED_TARGET_SHARE_RATIO:.0%} of its {seat.target_hectares:.1f} ha target")
    return short


def list_base_backing_warnings(context: AgentContext, reports: list[BaseBacking],
                               approach_range: tuple[int, int] = playability.SHIPPED_BASE_APPROACH_COUNT_RANGE) -> list[str]:
    """One warning per base whose backing missed: unseated, ring over the cap or approach count outside the learned
    range. A short seat is refused before this (list_short_seats)."""
    if not read_team_markers(context.document, context.provider):
        return ["Place the Team markers before relief so it can back them with the planet's massifs."]
    warnings: list[str] = []
    for report in reports:
        problems: list[str] = _list_backing_problems(report, approach_range)
        if not problems:
            continue
        seated_bearing: float | None = report["seated_bearing_degrees"]
        bearing: str = ("no massif seated" if seated_bearing is None else
                        f"massif seated at bearing {seated_bearing % FULL_TURN_DEGREES:.0f} degrees, asked "
                        f"{report['back_bearing_degrees'] % FULL_TURN_DEGREES:.0f}")
        warnings.append(f"Team_{report['team']:02d}: {'; '.join(problems)} ({bearing}). Call undo_edit and rerun once "
            "with another seed or move the marker nearer the playable edge (shipped median inset "
            f"{SHIPPED_BASE_EDGE_INSET_WORLD:g} world units).")
    return warnings


def list_tier_approach_warnings(context: AgentContext, reports: list[BaseBacking]) -> list[str]:
    """Tier relief seats no backing, so a tier map warns only on a base whose ring is over the cap or closed."""
    if not read_team_markers(context.document, context.provider):
        return ["Place the Team markers before relief so it can report their approaches."]
    warnings: list[str] = []
    open_share_cap_ratio: float = playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO
    for report in reports:
        is_open: bool = report["approach_ring_open_share"] > open_share_cap_ratio
        if not is_open and report["approach_count"] > 0:
            continue
        warnings.append(f"Team_{report['team']:02d}: approach ring open share {report['approach_ring_open_share']:.3f}, "
            f"cap {open_share_cap_ratio:.2f}, {report['approach_count']} approaches; tier relief seats no backing. "
            "Call undo_edit and rerun once with another seed or move the marker nearer the playable edge (shipped median inset "
            f"{SHIPPED_BASE_EDGE_INSET_WORLD:g} world units).")
    return warnings
