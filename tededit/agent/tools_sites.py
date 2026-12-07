"""Composition tools for team base sites and landmarks: build_base_site, place_landmark and
list_landmark_kinds. Geometry comes from tededit.agent.authoring.sites and
tededit.agent.authoring.landmarks; this module resolves types against the configured game, edits
the map inside the registry's single undo step and verifies reachability with the balance path search. register_site_tools owns registration."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, NoReturn, TypedDict, cast

import numpy as np

from tededit import (
    balance,
    brushes,
    fields,
    gameplay,
    headless,
    masking,
    paths,
    placement_tools,
    shaping,
    slope_map,
    slope_rule,
    terrain_noise,
)
from tededit.agent.authoring import district, landmarks, relief_raster, sites, tier_profile
from tededit.document import MapDocument
from tededit.model import ObjectInfo
from tededit.scatter import name_crc
from tededit.agent.authoring.structure_facing import CANONICAL_TEAM_PREFIX, read_front_profile, resolve_placement_heading
from tededit.templates import TemplateChoice, TemplateProvider
from tededit.terrain import sample_heights
from tededit.agent.authoring.landmarks import Family

from . import census, compositions, layer_profiles, playability, reference, regularity
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_objects import find_forest_ground, resolve_type
from .tools_district import DISTRICT_MIN_BLOCK_SIZE_DETAIL, WeightedType, is_paving_texture
from .tools_paint import BASE_PLATE_AREAS_KEY, POINT_SCHEMA, paint_texture, protected_road_mask, record_base_plate_area
from .tools_shelves import select_planet_types
from .tools_terrain import (_apply_window, hold_kept_ground, open_planet_reference, plateau,
                            read_generated_heaps, require_land)
from .tools_water import POND_TABLE_FREEBOARD_WORLD
from .views import record_landmark
from .team_reinforcement import TeamPointReport, ensure_team_point
from .tools_sites_pockets import (PocketReport, build_approach_crossable, measure_base_pocket, read_base_exits,
                                  read_reference_approach_range)
from .playability import SHIPPED_BASE_APPROACH_COUNT_RANGE
from .base_backing import ReferenceYard, read_reference_yard
from .base_separators import predict_vehicle_crossable
from .base_support import (SUPPORT_STRUCTURE_RADII_WORLD, PlannedSupport, SupportGround, SupportPlan, SupportProfile,
                           list_gradeable_sites, list_missing_supports, measure_support_profile, plan_supports,
                           read_support_ground, read_team_supports)
from .base_build_pads import (BUILD_PAD_OBJECT_CLEARANCE_WORLD, BuildPadProfile, PadGround, PadPlan, find_build_pad_name,
                              measure_build_pad_profile, plan_build_pads, read_team_pad_positions)
from .base_layout import (BASE_GROUND_MIN_TEXTURE_SHARE_RATIO, BASE_GROUND_RING_EDGES_WORLD, BASE_RELIEF_HIGH_PERCENT,
                          BASE_RELIEF_LOW_PERCENT, CLEARING_EDGE_ROUGHNESS_RATIO, CLEARING_FALLOFF_RADIUS_RATIO,
                          CLEARING_LEVEL_TOLERANCE_WORLD, MAX_OUTBUILDING_SITE_RELIEF_WORLD,
                          BaseGroundProfile, BaseLayoutProfile, CorePlate, GroundRing, OutbuildingPad, SitingGround,
                          TeamStructure, build_levelable_ground, build_pad_ground, is_on_plate,
                          measure_course_steepest_degrees, measure_graded_ring_open_share_ratio,
                          measure_padded_reach_world, measure_plate_cut_cells, measure_wall_distances_world,
                          measure_yard_reach_world,
                          plan_core_structures, plan_outbuilding_pad, plan_team_structures, plan_track_window,
                          read_backing_cells, read_reference_base_ground, read_reference_base_layout,
                          read_shipped_layout, read_team_structures)

DEFAULT_BASE_RADIUS_WORLD = 350.0
MIN_BASE_RADIUS_WORLD = 150.0
# A requested radius that does not fit is cut to the largest that does, down to this minimum (desert the default
# 350 needs about 515 units of inset, more than the 470 the markers had).
MIN_FITTED_CLEARING_RADIUS_WORLD = 300.0
# Steps of the search for where a base marker would have to stand for a minimum plate to fit.
INWARD_SEARCH_STEP_WORLD = shaping.CELL
MAX_INWARD_SEARCH_STEPS = 100
# These diffuse families contain repeated painted landing/parking markings.
MARKED_PAD_TEXTURE_NAME_PARTS = ("concrete01", "landing", "pad")
MAX_BASE_RADIUS_WORLD = 900.0
RADIUS_SEARCH_STEPS = 40
RADIUS_REPORT_DECIMAL_SCALE = 100
# Shipped FoC land skirmish bases (51 team bases on 24 maps): props within 450 world units of the
# base marker range 3 to 103 on dressed bases (Kamino's platforms and one Hypori base carry none),
# median 27, p25 7, p75 41 (measured 2026-11-09).
SHIPPED_BASE_DRESSING_RADIUS_WORLD = 450.0
SHIPPED_BASE_DRESSING_COUNT_RANGE = (3, 103)
DEFAULT_BASE_DRESSING_COUNT = 27
SHIPPED_CLOSE_DRESSING_COUNT_RANGE = (2, 103)
MAX_BASE_DRESSING_COUNT = SHIPPED_CLOSE_DRESSING_COUNT_RANGE[1] + DEFAULT_BASE_DRESSING_COUNT
# The shipped counts are props within SHIPPED_BASE_DRESSING_RADIUS_WORLD of the marker: a plate whose soft dressing
# ring ends there carries the median perimeter count, and the count grows with plate area (1,200-unit plates
# carried the same 27 as a 600-unit one and read as bare).
REFERENCE_DRESSING_PLATE_AREA_WORLD2 = math.pi * (SHIPPED_BASE_DRESSING_RADIUS_WORLD / sites.SOFT_RING_RATIO[1]) ** 2
# Larger props than this belong to districts or landmarks, not a base perimeter.
MAX_BASE_DRESSING_EXTENT_WORLD = 300.0
# Relief above the district's unlined pad cap shows as a step under the base's structures.
MAX_CLEARING_RELIEF_WORLD = district.MAX_UNLINED_PAD_RELIEF_WORLD
DIAMETER_PER_RADIUS = 2.0
ROAD_STUB_WIDTH_WORLD = 70.0
MAX_ROAD_SEARCH_WORLD = 1600.0
DEFAULT_ROAD_STUB_LENGTH_WORLD = 450.0
STORED_ROAD_SAMPLE_STEP_WORLD = shaping.CELL
# Roads painted with the pad texture near another base are that base's plate, not a lane.
OTHER_BASE_EXCLUSION_RADIUS_RATIO = 1.5
ROAD_TOKENS = frozenset({"road", "roads", "street", "path", "dirtroad"})
# Build pads, spawns and reinforcement points keep this much clear ground around their marker.
GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD = 90.0
OBJECT_KEEP_CLEAR_MARGIN_WORLD = 20.0
EXIT_PROBE_RADIUS_RATIO = 1.6
# An exit counts as open when the ground path to it is at most this much longer than the straight line.
MAX_EXIT_DETOUR_RATIO = 1.6
REACHABILITY_WINDOW_MARGIN_WORLD = 200.0
REACHABILITY_CLASS = balance.DEFAULT_CLASS
LANDMARK_CENTREPIECE_RADIUS_RATIO = 1.4
LANDMARK_MOUND_HEIGHT_WORLD = 40.0
LANDMARK_CRATER_DEPTH_WORLD = 18.0
LANDMARK_SHAPE_RADIUS_RATIO = 0.6
LANDMARK_FALLOFF_RADIUS_RATIO = 0.5
LANDMARK_KEEP_CLEAR_RADIUS_RATIO = 1.15
# A landmark's shaped plate (a crater's floor, a levelled or raised plate) stands at least the pond freeboard over a
# rendered water table: an earlier Dantooine test's crashed_ship crater, levelled at -17.3 under a -14 table, flooded 39.3 ha no
# water tool recorded. A refused site names the nearest that holds the plate, searched on rings one
# plate radius apart, this many rings out, on this many bearings each.
LANDMARK_SITE_SEARCH_RING_COUNT = 8
LANDMARK_SITE_SEARCH_BEARING_COUNT = 12
# Design notes: put the landmark off the base-to-base axis so the halves cannot match.
MIN_LANDMARK_AXIS_OFFSET_SIDE_RATIO = 0.06
# Two team base markers define the base-to-base axis a landmark should stay off.
MIN_BASES_FOR_AXIS = 2
MIN_LANDMARK_SCALE_RATIO = 0.5
MAX_LANDMARK_SCALE_RATIO = 2.0
GAMEPLAY_NAME_PARTS = ("MARKER", "POSITION", "_PAD", "REINFORCEMENT")
BASE_SITE_UNDO_LABEL = "Agent: Build base site"
# A walled yard's base rocks lie at its wall's foot (_move_rocks_to_wall_foot): on a vertex off Steep within this of it,
# found within the search reach of where the dressing planned them. Shipped Hoth's lie a median 12-13 from Steep.
ROCK_NAME_PART = "ROCK"
ROCK_WALL_FOOT_MAX_WORLD = shaping.CELL
ROCK_WALL_FOOT_SEARCH_WORLD = 400.0
# A support with no flat site tries at most this many gradeable ones (base_support.list_gradeable_sites), nearest its
# reference distance first: each try predicts the graded ground's approaches, a whole-map crossability pass. Its pad is
# drawn as a polygon of this many vertices round the support's radius.
MAX_GRADED_SUPPORT_TRIES = 8
SUPPORT_PAD_OUTLINE_VERTICES = 24
# Undo label of the worn plate paint, and of the stored road paint put back over it.
PLATE_WEAR_TITLE = "Base plate wear"
WORLD_DIMENSIONS = 2
# Kamino team 01 sets the visual minimum; missing diffuse slots are excluded and RGB weights renormalized.
MIN_SHIPPED_PLATE_RGB_CONTRAST_RATIO = 0.00046493701673031685
MAX_CONTRAST_SUGGESTIONS = 3
PLATE_FRINGE_SHARE_RATIO = (1 - sites.PLATE_SOLID_CORE_SHARE_RATIO) * sites.PLATE_EDGE_WORN_SHARE_RATIO
FRINGE_TEXTURE_NAME_PARTS = ("dirt", "gravel", "dust", "ground", "sand", "grass", "mud", "earth")
PAD_TEXTURE_NAME_PARTS = ("concrete", "pavement", "paving", "asphalt", "tile", "street", "dirt", "gravel", "sand", "mud", "earth")
# Non-urban planet families wear their base plates into natural ground; pavement belongs to urban bases.
NATURAL_PAD_TEXTURE_NAME_PARTS = ("dirt", "gravel", "sand", "mud", "earth", "ground")
PAD_FAMILY_PAVEMENT = "pavement"
PAD_FAMILY_NATURAL = "natural ground"
# The reference's base mosaic is painted only when the map has its textures loaded for at least this share of every
# ring; otherwise the plate is the worn pad and fringe, and the result names the textures to load.
MIN_LOADED_BASE_GROUND_SHARE_RATIO = 0.8
# A clearing's falloff is widened by this factor, up to this many times, until grading steepens no ground past the
# climb limit.
CLEARING_FALLOFF_WIDENING_RATIO = 1.5
MAX_CLEARING_FALLOFF_WIDENINGS = 4
# Past the widest falloff the approach ring allows, the clearing keeps this much of its relief, step by step.
CLEARING_KEPT_RELIEF_STEPS_RATIO: tuple[float, ...] = (0.25, 0.5, 0.75)
# Slopes measured on graded ground move by rounding alone; a vertex steepened by less is not a new edge.
CLIMB_LIMIT_TOLERANCE_DEGREES = 0.5
# Each team's structure set as build_base_site left it: {"team:NN": {"placed_ids": [...], "dropped": [...]}}. Another
# team's build reads it, so both teams get the same structures.
BASE_STRUCTURE_SETS_KEY = "agent_base_structure_sets_v1"
LEARNED_PAD_REASON = "Learned from the planet reference: its dominant base texture."
# Structures whose front role is this build the team's vehicles; a base that goes without one builds none.
PRODUCTION_FRONT_ROLE = "factory"


@dataclass(frozen=True)
class PlateMaterials:
    pad_slot: int
    fringe_slot: int
    contrast: float | None
    warnings: tuple[str, ...]
    selection_reason: str = "Requested slot meets the shipped contrast minimum."


def _district_pavement_slot(document: MapDocument) -> int | None:
    polygons: list[list[list[float]]] = json.loads(
        dict(document.sidecar.extra).get(regularity.DISTRICT_ROUTE_AREAS_KEY, "[]"))
    if not polygons:
        return None
    area: np.ndarray = np.zeros(document.layers.shape, dtype=bool)
    for polygon in polygons:
        area |= masking.polygon_plane(tuple(tuple(point) for point in polygon), area.shape)
    names: tuple[str, ...] = tuple(document.layer_names or ())
    candidates: list[int] = [slot for slot, name in enumerate(names)
        if is_paving_texture(name)
        and not any(part in name.casefold() for part in MARKED_PAD_TEXTURE_NAME_PARTS)
        and not fields.read_value(document, "terrain.layer_lock", {"slot": slot})]
    counts: np.ndarray = np.bincount(document.layers[area], minlength=len(names))
    return max((slot for slot in candidates if counts[slot]), key=lambda slot: counts[slot], default=None)


def _plan_plate_materials(context: AgentContext, arguments: BuildBaseSiteArguments,
                           outline: district.Polygon, is_learned_pad: bool = False) -> PlateMaterials:
    """The pad and fringe slots. A pad slot learned from the reference's base ground is kept whatever its contrast:
    the mosaic it leads is the reference's own look."""
    document: MapDocument = context.document
    names: tuple[str, ...] = tuple(document.layer_names or ())
    pad_slot: int = int(arguments["pad_slot"])
    family: str
    family, _ = _resolve_family(context, arguments)
    district_slot: int | None = _district_pavement_slot(document) if family == landmarks.FAMILY_URBAN else None
    if district_slot is not None and not arguments.get("preserve_pad_slot", False):
        pad_slot = district_slot
    area: np.ndarray = masking.polygon_plane(outline, document.layers.shape)
    outside: np.ndarray = sites.plate_footprint_mask(document.layers.shape, (outline,), sites.PLATE_RING_WIDTH_WORLD) & ~area
    surrounding_layers: np.ndarray = sites.canonical_texture_layers(document.layers, names)
    counts: np.ndarray = np.bincount(surrounding_layers[outside], minlength=len(names))
    surrounding_slot: int = int(np.argmax(counts))
    pad_name: str = names[pad_slot].casefold() if 0 <= pad_slot < len(names) else ""
    alternatives: list[int] = [slot for slot, name in enumerate(names)
                               if name and name.casefold() not in (pad_name, names[surrounding_slot].casefold())
                               and not fields.read_value(document, "terrain.layer_lock", {"slot": slot})]
    alternatives.sort(key=lambda slot: (not any(part in names[slot].casefold() for part in FRINGE_TEXTURE_NAME_PARTS),
                                         -int(counts[slot]), slot))
    fringe_slot: int = int(arguments.get("fringe_slot", alternatives[0] if alternatives else surrounding_slot))
    for slot in (pad_slot, fringe_slot):
        if not 0 <= slot < len(names) or not names[slot]:
            raise AgentToolError(f"texture slot {slot} has no texture name or is out of range")
        if fields.read_value(document, "terrain.layer_lock", {"slot": slot}):
            raise AgentToolError(f"Slot {slot} is locked")
    _refuse_foreign_pavement(names, pad_slot, family)
    pad_texture_name_parts: tuple[str, ...] = (PAD_TEXTURE_NAME_PARTS if family == landmarks.FAMILY_URBAN
                                               else NATURAL_PAD_TEXTURE_NAME_PARTS)
    selection_reason: str = (f"Preferred district pavement slot {pad_slot}." if district_slot == pad_slot
                             else LEARNED_PAD_REASON if is_learned_pad else "Kept requested slot.")
    if context.game is None:
        return PlateMaterials(pad_slot, fringe_slot, None, ("Base plate diffuse contrast is unverified without configured game textures.",),
                              selection_reason + " Configured game textures are unavailable.")
    colours: np.ndarray = sites.read_plate_colours(names, context.game.data)
    if np.isnan(colours[[pad_slot, surrounding_slot]]).any():
        return PlateMaterials(pad_slot, fringe_slot, None, ("Base plate diffuse contrast is unverified: pad or surrounding texture is unreadable.",),
                              selection_reason + " Pad or surrounding diffuse is unreadable.")
    contrasts: np.ndarray = np.linalg.norm(colours - colours[surrounding_slot], axis=1) / math.sqrt(sites.PLATE_RGB_CHANNEL_COUNT)
    contrast: float = float(contrasts[pad_slot])
    warnings: tuple[str, ...] = ()
    reason: str = (f"Preferred district pavement slot {pad_slot}." if district_slot == pad_slot
                   else LEARNED_PAD_REASON if is_learned_pad else "Requested slot meets the shipped contrast minimum.")
    if contrast < MIN_SHIPPED_PLATE_RGB_CONTRAST_RATIO:
        contrasting: list[int] = [slot for slot in np.argsort(-contrasts).tolist()
                                  if names[slot] and contrasts[slot] >= MIN_SHIPPED_PLATE_RGB_CONTRAST_RATIO
                                  and any(part in names[slot].casefold() for part in pad_texture_name_parts)
                                  and (family == landmarks.FAMILY_URBAN or not sites.is_pavement_texture(names[slot]))
                                  and not any(part in names[slot].casefold() for part in MARKED_PAD_TEXTURE_NAME_PARTS)
                                  and not fields.read_value(document, "terrain.layer_lock", {"slot": slot})]
        suggestions: str = ", ".join(f"{slot} ({names[slot]})" for slot in contrasting[:MAX_CONTRAST_SUGGESTIONS]) or "none loaded"
        warnings = (f"Pad slot {pad_slot} ({names[pad_slot]}) diffuse RGB contrast {contrast:.6f} against surrounding slot "
                    f"{surrounding_slot} ({names[surrounding_slot]}) is below shipped minimum "
                    f"{MIN_SHIPPED_PLATE_RGB_CONTRAST_RATIO:.6f}; contrasting loaded slots: {suggestions}.",)
        if arguments.get("preserve_pad_slot", False):
            reason = "preserve_pad_slot keeps the requested slot despite contrast below the shipped minimum."
        elif is_learned_pad:
            reason = LEARNED_PAD_REASON + " Kept despite contrast below the shipped minimum."
        elif district_slot == pad_slot:
            reason = f"Preferred district pavement slot {pad_slot} despite low contrast with its surroundings."
        elif contrasting:
            pad_slot = contrasting[0]
            contrast = float(contrasts[pad_slot])
            reason = f"Requested contrast below shipped minimum; selected the highest-contrast unlocked loaded paving/dirt slot {pad_slot}."
            warnings = (warnings[0] + f" Automatically used slot {pad_slot} ({names[pad_slot]}), contrast {contrast:.6f}.",)
            if fringe_slot == pad_slot and "fringe_slot" not in arguments:
                fringe_slot = surrounding_slot
        else:
            reason = "Requested contrast below shipped minimum; no readable contrasting unlocked paving/dirt slot is loaded."
    return PlateMaterials(pad_slot, fringe_slot, contrast, warnings, reason)


def _refuse_foreign_pavement(names: tuple[str, ...], pad_slot: int, family: str) -> None:
    if family == landmarks.FAMILY_URBAN or not sites.is_pavement_texture(names[pad_slot]):
        return
    raise AgentToolError(
        f"pad slot {pad_slot} ({names[pad_slot]}) is pavement; on a {family} base pass a dirt, gravel or sand slot "
        "(shipped natural bases are worn ground, never one pavement slot).")


@dataclass(frozen=True)
class BaseGroundMix:
    """The reference's base ground resolved to this map's slots, ring by ring from the marker."""

    profile: BaseGroundProfile
    rings: tuple[sites.RingMix, ...]
    dominant_slot: int


@dataclass(frozen=True)
class BaseGroundPlan:
    """The mosaic to paint, or None (the worn plate) when the reference has no base ground or too few of its
    textures are loaded; ``missing_textures`` are the reference base textures this map has no unlocked slot for."""

    profile: BaseGroundProfile | None
    mix: BaseGroundMix | None
    missing_textures: tuple[str, ...]


def _plan_base_ground(document: MapDocument, profile: BaseGroundProfile | None, pad_slot: int | None,
                      family: str) -> BaseGroundPlan:
    """Each ring's learned mix on loaded slots: its dominant texture at the learned dominant share and the other
    textures over BASE_GROUND_MIN_TEXTURE_SHARE_RATIO sharing the rest by their learned shares. A requested pad slot
    trades places with the base's dominant texture in every ring. On a natural planet pavement is never a ring's
    dominant texture, but it is painted as patches at its learned share (Tatooine's bases carry W_Concrete00)."""
    if profile is None:
        return BaseGroundPlan(None, None, ())
    names: tuple[str, ...] = tuple(document.layer_names or ())
    slots_by_name: dict[str, int] = {}
    for slot, name in enumerate(names):
        if name and not fields.read_value(document, "terrain.layer_lock", {"slot": slot}):
            slots_by_name.setdefault(name.casefold(), slot)
    is_natural: bool = family != landmarks.FAMILY_URBAN

    def can_lead(name: str) -> bool:
        return not (is_natural and sites.is_pavement_texture(name))

    base_dominant: str | None = next((name for name in profile.rings[0].texture_shares if can_lead(name)), None)
    if base_dominant is None:
        return BaseGroundPlan(profile, None, ())
    if pad_slot is not None:
        slots_by_name[names[pad_slot].casefold()] = pad_slot
    rings: list[sites.RingMix] = []
    missing: set[str] = set()
    for ring in profile.rings:
        shares: dict[str, float] = {name: share for name, share in ring.texture_shares.items()
                                    if share >= BASE_GROUND_MIN_TEXTURE_SHARE_RATIO}
        if pad_slot is not None:
            shares = _swap_texture_shares(shares, base_dominant, names[pad_slot])
        missing.update(name for name in shares if name.casefold() not in slots_by_name)
        mix: sites.RingMix | None = _resolve_ring_mix(ring, shares, slots_by_name, can_lead)
        if mix is not None:
            rings.append(mix)
    missing_textures: tuple[str, ...] = tuple(sorted(missing))
    if len(rings) < len(profile.rings):
        return BaseGroundPlan(profile, None, missing_textures)
    dominant_slot: int = rings[0].slot_shares[0][0]
    return BaseGroundPlan(profile, BaseGroundMix(profile, tuple(rings), dominant_slot), missing_textures)


def _swap_texture_shares(shares: dict[str, float], first: str, second: str) -> dict[str, float]:
    swapped: dict[str, float] = dict(shares)
    swapped[first], swapped[second] = shares.get(second, 0.0), shares.get(first, 0.0)
    return {name: share for name, share in swapped.items() if share > 0}


def _resolve_ring_mix(ring: GroundRing, shares: dict[str, float], slots_by_name: dict[str, int],
                      can_lead: Callable[[str], bool]) -> sites.RingMix | None:
    """None when the ring's dominant texture is not loaded or the loaded textures cover less than
    MIN_LOADED_BASE_GROUND_SHARE_RATIO of it."""
    loaded: dict[str, float] = {name: share for name, share in shares.items() if name.casefold() in slots_by_name}
    leaders: list[str] = [name for name in shares if can_lead(name)]
    if not leaders:
        return None
    dominant: str = max(leaders, key=lambda name: shares[name])
    if dominant not in loaded or sum(loaded.values()) < MIN_LOADED_BASE_GROUND_SHARE_RATIO * sum(shares.values()):
        return None
    secondaries: dict[str, float] = {name: share for name, share in loaded.items() if name != dominant}
    secondary_total: float = sum(secondaries.values())
    rest_ratio: float = 1.0 - ring.dominant_share_ratio if secondary_total else 0.0
    slot_shares: list[tuple[int, float]] = [(slots_by_name[dominant.casefold()], 1.0 - rest_ratio)]
    slot_shares.extend((slots_by_name[name.casefold()], share * rest_ratio / secondary_total)
                       for name, share in secondaries.items())
    return sites.RingMix(ring.outer_world, tuple(slot_shares))


@dataclass(frozen=True)
class BaseMarker:
    objectid: int
    team: int
    position: sites.Point


@dataclass(frozen=True)
class BaseDressingProfile:
    """Prop types around shipped team bases of one planet, with how many bases were measured."""

    type_counts: dict[str, int]
    base_count: int
    maps: tuple[str, ...]
    close_type_counts: dict[str, int]


@dataclass(frozen=True)
class RoadTarget:
    point: sites.Point
    source: str


_BASE_DRESSING_CACHE: dict[tuple[int, str, str], BaseDressingProfile] = {}


class BuildPadReport(TypedDict):
    ids: list[int]
    reference_count: int | None   # None without a learned profile
    team_count: int | None
    unplaced_count: int
    source: str | None


class SupportReport(TypedDict):
    ids: list[int]
    reference: list[tuple[str, int]]     # the reference team's supports (type, distance); empty without a profile
    placed: list[tuple[str, int]]        # this call's supports (type, distance from the marker)
    unplaced: list[str]
    source: str | None


# Build pad profiles by (game data id, planet, map side); None when the planet's skirmish map gives none.
_BUILD_PAD_CACHE: dict[tuple[int, str, str, float], BuildPadProfile | None] = {}
# Support structure profiles, keyed and read like the build pads'.
_SUPPORT_CACHE: dict[tuple[int, str, str, float], SupportProfile | None] = {}


def _find_base_marker(context: AgentContext, arguments: BuildBaseSiteArguments) -> BaseMarker:
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    starts: list[gameplay.Row] = [row for row in report.rows if row.kind is gameplay.Kind.START and row.team is not None]
    if "base_id" in arguments:
        matches: list[gameplay.Row] = [row for row in starts if row.objectid == arguments["base_id"]]
    else:
        matches = [row for row in starts if row.team == arguments.get("team", 0)]
    if not matches:
        available: str = ", ".join(f"team {row.team} id {row.objectid}" for row in starts) or "none"
        raise AgentToolError(f"No matching team base marker; base markers on this map: {available}. "
                             "Place them with place_marker kind start first.")
    row: gameplay.Row = matches[0]
    return BaseMarker(row.objectid, cast(int, row.team), (float(row.position[0]), float(row.position[1])))


def _resolve_family(context: AgentContext,
                    arguments: BuildBaseSiteArguments | ListLandmarkKindsArguments | PlaceLandmarkArguments,
                    ) -> tuple[str, str | None]:
    planet: str | None = arguments.get("planet") or reference.read_reference_map(
        context.document, "<open document>", "document").planet
    family: str | None = arguments.get("family") or landmarks.family_for_planet(planet)
    if family is None:
        raise AgentToolError(
            f"Unknown planet family for planet {planet!r}; pass family (one of {', '.join(landmarks.FAMILIES)}) "
            f"or a shipped planet ({', '.join(sorted(landmarks.PLANET_FAMILIES))}).")
    return family, planet


def _is_gameplay_name(name: str) -> bool:
    upper: str = name.upper()
    return upper.startswith("TEAM_") or any(part in upper for part in GAMEPLAY_NAME_PARTS)


def _count_base_dressing(document: MapDocument, provider: Any) -> tuple[Counter[str], int]:
    report: gameplay.MarkerReport = gameplay.marker_report(document, provider)
    bases: list[sites.Point] = [(start.start.x, start.start.y) for start in gameplay.start_markers(document, report.factions)]
    counts: Counter[str] = Counter()
    for placed in document.objects:
        name: str = provider.type_name(placed)
        if not name.upper().startswith("PROP") or _is_gameplay_name(name):
            continue
        counts[name] += sum(math.dist(base, placed.position[:WORLD_DIMENSIONS]) < SHIPPED_BASE_DRESSING_RADIUS_WORLD
                            for base in bases)
    return counts, len(bases)


def _count_close_base_dressing(document: MapDocument, provider: TemplateProvider, game: headless.Game) -> Counter[str]:
    extents_world: dict[str, float] = {}
    props: list[tuple[str, sites.Point]] = []
    for placed in document.objects:
        name: str = provider.type_name(placed)
        if not name.upper().startswith("PROP"):
            continue
        if name not in extents_world:
            try:
                extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(game.data, game.catalogue, name)
                extents_world[name] = max(extent.size_x_world, extent.size_y_world)
            except ValueError:
                # An unreadable model cannot establish the size of a close-dressing reference.
                extents_world[name] = math.inf
        if extents_world[name] <= sites.CLOSE_DRESSING_MAX_EXTENT_WORLD:
            props.append((name, placed.position[:WORLD_DIMENSIONS]))
    counts: Counter[str] = Counter()
    for start in gameplay.start_markers(document):
        centre: sites.Point = (start.start.x, start.start.y)
        footprints: tuple[district.Polygon, ...] = sites.base_structure_footprints(
            document, provider, centre, int(start.key.split(":")[-1]))
        for name, position in props:
            if sites.structure_distance_world(position, footprints) <= sites.CLOSE_DRESSING_DISTANCE_WORLD:
                counts[name] += 1
    return counts


def measure_base_dressing(context: AgentContext, planet: str) -> BaseDressingProfile:
    """Planet reference palettes near base markers and within 100 units of their structures."""
    assert context.game is not None, "base dressing needs configured game data"
    role: str = layer_profiles.read_document_role(context.document)
    planet_key: str = planet.casefold()
    key: tuple[int, str, str] = (id(context.game.data), role, planet_key)
    if key in _BASE_DRESSING_CACHE:
        return _BASE_DRESSING_CACHE[key]
    stock: headless.Game = reference.stock_context(context.game)
    map_paths: tuple[str, ...]
    if role == layer_profiles.ROLE_CAMPAIGN:
        map_paths = tuple(row["map"] for row in layer_profiles.read_pool_rows(context.game, role)
                          if layer_profiles.pool_planet(row).casefold() == planet_key)
    else:
        map_paths = tuple(item.map for item in reference.list_reference_maps(stock.data, kind="land", planet=planet)
                          if item.source == "shipped")
    totals: Counter[str] = Counter()
    close_totals: Counter[str] = Counter()
    base_count: int = 0
    for map_path in map_paths:
        document: MapDocument = MapDocument.from_bytes(stock.data.read(map_path), persist_cache=False)
        provider: TemplateProvider = headless.provider_for(document, stock)
        counts: Counter[str]
        bases: int
        counts, bases = _count_base_dressing(document, provider)
        totals.update(counts)
        close_totals.update(_count_close_base_dressing(document, provider, stock))
        base_count += bases
        del document
    profile: BaseDressingProfile = BaseDressingProfile(
        {name: count for name, count in totals.items() if count}, base_count, map_paths, dict(close_totals))
    _BASE_DRESSING_CACHE[key] = profile
    return profile


def _type_crc(choice: TemplateChoice) -> int:
    return choice.type_crc if choice.type_crc is not None else name_crc(choice.name)


def _resolve_footprint(context: AgentContext, choice: TemplateChoice) -> district.Footprint | None:
    occupancy: Any = context.document.occupancy(_type_crc(choice))
    if occupancy:
        return tuple(float(value) for value in occupancy[0])
    footprint: object = context.document.footprint_state(_type_crc(choice))
    if footprint is None or placement_tools.is_unresolved(footprint):
        return None
    return tuple(float(value) for value in cast(tuple[float, ...], footprint))


def _try_resolve(context: AgentContext, name: str) -> TemplateChoice | None:
    try:
        return resolve_type(context, name)
    except AgentToolError:
        # Shipped reference palettes can name types a mod removed; those are simply unavailable here.
        return None


def _dressing_from_weights(context: AgentContext, weights: dict[str, float],
                           choices: dict[str, TemplateChoice]) -> tuple[sites.DressingType, ...]:
    resolved: list[sites.DressingType] = []
    for name, weight in sorted(weights.items()):
        choice: TemplateChoice | None = _try_resolve(context, name)
        if choice is None:
            continue
        footprint: district.Footprint | None = _resolve_footprint(context, choice)
        if footprint is not None and max(footprint[:WORLD_DIMENSIONS]) > MAX_BASE_DRESSING_EXTENT_WORLD:
            continue
        choices[choice.name] = choice
        visual: landmarks.SizedType | None = _measure_sized_type(context, choice)
        resolved.append(sites.DressingType(choice.name, footprint, weight, visual.extent_world if visual else None))
    return tuple(resolved)


def _choose_base_dressing(context: AgentContext, arguments: BuildBaseSiteArguments, family: str, planet: str | None,
                          choices: dict[str, TemplateChoice]) -> tuple[tuple[sites.DressingType, ...], str, float | None]:
    """The dressing palette, where it came from and the shipped mean props per base (when measured)."""
    if "dressing_types" in arguments:
        weights: dict[str, float] = {entry["type"]: float(entry.get("weight", 1.0)) for entry in arguments["dressing_types"]}
        return _dressing_from_weights(context, weights, choices), "dressing_types", None
    if context.game is not None and planet:
        profile: BaseDressingProfile = measure_base_dressing(context, planet)
        weights: dict[str, float] = {name: float(count) for name, count in
                                    (Counter(profile.type_counts) + Counter(profile.close_type_counts)).items()}
        # Family crate/barrel prefixes remain available where the reference palette is mostly grass.
        for part in sites.FAMILY_BASE_DRESSING_NAME_PARTS[family]:
            if any(token in part for token in sites.HARD_PROP_NAME_PARTS):
                weights.setdefault(part, 1.0)
        if family == landmarks.FAMILY_URBAN:
            # Mandalore/Corellia bases mostly carry vegetation; add actual catalogue damage props
            # so weighting can favor rubble and half-walls that their reference counts omit.
            for choice in context.provider.choices():
                if choice.name.upper().startswith("PROP") and any(
                        part in choice.name.upper() for part in sites.URBAN_CLOSE_DRESSING_NAME_PARTS):
                    weights.setdefault(choice.name, 1.0)
        palette: tuple[sites.DressingType, ...] = _dressing_from_weights(
            context, weights, choices)
        if palette and profile.base_count:
            return palette, f"shipped {planet} bases ({len(profile.maps)} maps)", sum(profile.close_type_counts.values()) / profile.base_count
    parts: tuple[str, ...] = sites.FAMILY_BASE_DRESSING_NAME_PARTS[family]
    names: dict[str, float] = {choice.name: 1.0 for choice in context.provider.choices()
                               if any(choice.name.upper().startswith(part) for part in parts)}
    return _dressing_from_weights(context, names, choices), f"{family} family name parts", None


def _choose_dressing_count(arguments: BuildBaseSiteArguments, mean_per_base: float | None,
                           outline: district.Polygon) -> int:
    if "dressing_count" in arguments:
        return int(arguments["dressing_count"])
    perimeter_count: int = round(DEFAULT_BASE_DRESSING_COUNT * district.area(outline) / REFERENCE_DRESSING_PLATE_AREA_WORLD2)
    if mean_per_base is None:
        return min(MAX_BASE_DRESSING_COUNT, perimeter_count)
    # Close dressing follows the structure footprints; perimeter clumps have their own budget.
    return min(MAX_BASE_DRESSING_COUNT, round(mean_per_base) + perimeter_count)


def _collect_keep_outs(context: AgentContext, centre: sites.Point, reach_world: float,
                       exclude_ids: frozenset[int]) -> tuple[sites.KeepOut, ...]:
    document: MapDocument = context.document
    report: gameplay.MarkerReport = gameplay.marker_report(document, context.provider)
    gameplay_ids: set[int] = {row.objectid for row in report.rows}
    keep_outs: list[sites.KeepOut] = []
    for placed in document.objects:
        position: sites.Point = (float(placed.position[0]), float(placed.position[1]))
        if placed.objectid in exclude_ids or math.dist(position, centre) > reach_world:
            continue
        if placed.objectid in gameplay_ids:
            keep_outs.append(sites.KeepOut(position, GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD))
            continue
        footprint: object = document.footprint_state(placed.type_crc)
        if footprint is None or placement_tools.is_unresolved(footprint):
            continue
        size_world: float = max(cast(tuple[float, ...], footprint)[:WORLD_DIMENSIONS])
        keep_outs.append(sites.KeepOut(position, size_world * district.HALF_RATIO + OBJECT_KEEP_CLEAR_MARGIN_WORLD))
    return tuple(keep_outs)


def _sample_road_points(context: AgentContext, road_slot: int | None, base: BaseMarker, other_bases: list[sites.Point],
                        radius_world: float) -> list[RoadTarget]:
    document: MapDocument = context.document
    targets: list[RoadTarget] = []
    for path in document.sidecar.paths:
        if _is_stored_road(path):
            targets.extend(RoadTarget((float(x), float(y)), f"path {path.name}") for x, y in path.points)
    for track in document.tracks or ():
        tokens: set[str] = set(track.texture.casefold().replace(".", "_").replace("-", "_").split("_"))
        if tokens & ROAD_TOKENS:
            targets.extend(RoadTarget((float(point[0]), float(point[1])), "road track") for point in track.points)
    # Desert with stored roads, every texel of a general ground slot became a road target and the stub ran
    # behind the base to the playable edge; texels stand in for roads only on a map that stores none.
    has_stored_roads: bool = any(_is_stored_road(path) for path in document.sidecar.paths)
    if road_slot is not None and not has_stored_roads:
        rows: np.ndarray
        columns: np.ndarray
        rows, columns = np.nonzero(document.layers == road_slot)
        cell_world: float = balance.STEP
        for row, column in zip(rows.tolist(), columns.tolist()):
            point: sites.Point = (column * cell_world, row * cell_world)
            near_a_base: bool = any(math.dist(point, other) < radius_world * OTHER_BASE_EXCLUSION_RADIUS_RATIO
                                    for other in (base.position, *other_bases))
            if not near_a_base:
                targets.append(RoadTarget(point, f"texture slot {road_slot}"))
    return targets


@dataclass(frozen=True)
class ApproachRoad:
    """The approach stub's control points from the clearing edge, and whether it reaches an existing road. When stored
    roads already reach the plate no stub is drawn (is_drawn false) and the points only give the road's bearing."""

    points: tuple[sites.Point, ...]
    joins_road: bool
    note: str
    is_drawn: bool = True


def _is_stored_road(path: paths.StoredPath) -> bool:
    return paths.is_land_route(path.recipe)


def _sample_stored_road_world(path: paths.StoredPath) -> tuple[np.ndarray, float]:
    """Centreline samples every STORED_ROAD_SAMPLE_STEP_WORLD (control points may be far apart) and the road's reach."""
    corners: np.ndarray = np.asarray(path.points, dtype=float)
    samples: list[np.ndarray] = [corners[:1]]
    for start, end in zip(corners, corners[1:]):
        count: int = max(1, math.ceil(math.dist(start, end) / STORED_ROAD_SAMPLE_STEP_WORLD))
        samples.append(start + (end - start) * np.linspace(0.0, 1.0, count + 1)[1:, None])
    reach_world: float = path.recipe.width * district.HALF_RATIO + path.recipe.bank
    return np.vstack(samples), reach_world


def _measure_road_gap_world(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2)))


def _find_base_road_network(document: MapDocument, base: BaseMarker, radius_world: float) -> list[tuple[np.ndarray, float]]:
    """Samples and reach of every stored road already linked to this base's clearing, directly or through other roads."""
    roads: list[tuple[np.ndarray, float]] = [_sample_stored_road_world(path) for path in document.sidecar.paths
                                              if _is_stored_road(path)]
    centre: np.ndarray = np.asarray(base.position, dtype=float)[None, :]
    linked: list[int] = [index for index, (samples, reach) in enumerate(roads)
                         if _measure_road_gap_world(samples, centre) <= radius_world + reach]
    frontier: list[int] = list(linked)
    while frontier:
        samples, reach = roads[frontier.pop()]
        for index, (other_samples, other_reach) in enumerate(roads):
            if index not in linked and _measure_road_gap_world(samples, other_samples) <= reach + other_reach:
                linked.append(index)
                frontier.append(index)
    return [roads[index] for index in linked]


def _plan_approach(context: AgentContext, base: BaseMarker, radius_world: float, road_slot: int | None) -> ApproachRoad:
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    other_bases: list[sites.Point] = [(float(row.position[0]), float(row.position[1])) for row in report.rows
                                      if row.kind is gameplay.Kind.START and row.objectid != base.objectid]
    network: list[tuple[np.ndarray, float]] = _find_base_road_network(context.document, base, radius_world)
    if network:
        # A stub onto any road would give the base a second way onto the network that already reaches it: a ring.
        samples: np.ndarray = np.vstack([road_samples for road_samples, _ in network])
        nearest_sample: np.ndarray = samples[np.argmin(np.linalg.norm(samples - np.asarray(base.position), axis=1))]
        road_point: sites.Point = (float(nearest_sample[0]), float(nearest_sample[1]))
        bearing: float = sites.bearing_degrees(base.position, road_point)
        start: sites.Point = sites.point_at(base.position, bearing, radius_world * sites.HARD_RING_RATIO[0])
        return ApproachRoad((start, road_point), True, "stored roads already reach the plate; no approach stub drawn",
                            is_drawn=False)
    targets: list[RoadTarget] = [
        target for target in _sample_road_points(context, road_slot, base, other_bases, radius_world)
        if radius_world < math.dist(target.point, base.position) <= MAX_ROAD_SEARCH_WORLD
    ]
    if targets:
        nearest: RoadTarget = min(targets, key=lambda target: math.dist(target.point, base.position))
        bearing = sites.bearing_degrees(base.position, nearest.point)
        start = sites.point_at(base.position, bearing, radius_world * sites.HARD_RING_RATIO[0])
        return ApproachRoad((start, nearest.point), True,
                            f"joins {nearest.source} at {tuple(round(value) for value in nearest.point)}")
    xmin, xmax, ymin, ymax = context.document.placement_bounds()
    goal: sites.Point = (
        min(other_bases, key=lambda other: math.dist(other, base.position)) if other_bases
        else ((xmin + xmax) * district.HALF_RATIO, (ymin + ymax) * district.HALF_RATIO)
    )
    bearing = sites.bearing_degrees(base.position, goal)
    start = sites.point_at(base.position, bearing, radius_world * sites.HARD_RING_RATIO[0])
    end: sites.Point = sites.point_at(start, bearing, DEFAULT_ROAD_STUB_LENGTH_WORLD)
    return ApproachRoad((start, end), False, f"no road or lane within {MAX_ROAD_SEARCH_WORLD:g} world units; the suggested continuation points toward "
                          f"{'the nearest other base' if other_bases else 'the map centre'}: carve the lane on from "
                        f"{tuple(round(value) for value in end)}")


def _window_for(document: MapDocument, centre: sites.Point, reach_world: float) -> tuple[slice, slice]:
    cell_world: float = balance.STEP
    rows, columns = document.passability.shape
    low_x: int = max(0, math.floor((centre[0] - reach_world) / cell_world))
    high_x: int = min(columns, math.ceil((centre[0] + reach_world) / cell_world) + 1)
    low_y: int = max(0, math.floor((centre[1] - reach_world) / cell_world))
    high_y: int = min(rows, math.ceil((centre[1] + reach_world) / cell_world) + 1)
    return slice(low_y, high_y), slice(low_x, high_x)


def _occupied_cells(document: MapDocument) -> set[tuple[int, int]]:
    cells: set[tuple[int, int]] = set(document.occupied_cells())
    cells.update(document.shield_cells())
    return cells


def _measure_probe_distances(document: MapDocument, centre: sites.Point, probes: tuple[sites.Point, ...],
                             blocked_cells: set[tuple[int, int]], reach_world: float) -> np.ndarray:
    """Ground distance from the base to each probe inside a local window; inf where unreachable."""
    rows: slice
    columns: slice
    rows, columns = _window_for(document, centre, reach_world)
    blocked: np.ndarray = np.zeros(document.passability.shape, dtype=bool)
    for column, row in blocked_cells:
        if 0 <= row < blocked.shape[0] and 0 <= column < blocked.shape[1]:
            blocked[row, column] = True
    mask: np.ndarray = balance.crossable(document.passability[rows, columns], REACHABILITY_CLASS, blocked[rows, columns])
    offset_world: np.ndarray = np.array((columns.start, rows.start), dtype=np.float64) * balance.STEP
    source: tuple[int, int] | None = balance.attach(mask, *(np.asarray(centre) - offset_world))
    if source is None:
        return np.full(len(probes), math.inf)
    distances: np.ndarray = balance.distances(mask, source)
    measured: list[float] = []
    for probe in probes:
        vertex: tuple[int, int] | None = balance.attach(mask, *(np.asarray(probe) - offset_world))
        measured.append(math.inf if vertex is None else float(distances[vertex[1], vertex[0]]))
    return np.asarray(measured)


def _open_probes(distances_world: np.ndarray, straight_world: float) -> np.ndarray:
    return distances_world <= straight_world * MAX_EXIT_DETOUR_RATIO


def _prop_cells(context: AgentContext, props: tuple[sites.PlannedProp, ...],
                choices: dict[str, TemplateChoice]) -> set[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    for prop in props:
        occupancy: Any = context.document.occupancy(_type_crc(choices[prop.type_name]))
        if occupancy:
            cells.update(placement_tools.footprint_cells(*prop.position, prop.heading, *occupancy[0]))
    return cells


def _prune_blocking_clusters(
    context: AgentContext, base: BaseMarker, radius_world: float, props: tuple[sites.PlannedProp, ...],
    choices: dict[str, TemplateChoice], exits: tuple[float, ...],
) -> tuple[tuple[sites.PlannedProp, ...], list[int], tuple[sites.Point, ...], np.ndarray]:
    """Drop dressing clusters whose occupancy would close an exit that is open without dressing."""
    document: MapDocument = context.document
    probe_world: float = radius_world * EXIT_PROBE_RADIUS_RATIO
    reach_world: float = probe_world + REACHABILITY_WINDOW_MARGIN_WORLD
    probes: tuple[sites.Point, ...] = tuple(sites.point_at(base.position, bearing, probe_world) for bearing in exits)
    blocked: set[tuple[int, int]] = _occupied_cells(document)
    open_before: np.ndarray = _open_probes(
        _measure_probe_distances(document, base.position, probes, blocked, reach_world), probe_world)
    kept: list[sites.PlannedProp] = []
    dropped: list[int] = []
    for cluster in sorted({prop.cluster for prop in props}):
        members: tuple[sites.PlannedProp, ...] = tuple(prop for prop in props if prop.cluster == cluster)
        trial: set[tuple[int, int]] = blocked | _prop_cells(context, members, choices)
        open_after: np.ndarray = _open_probes(
            _measure_probe_distances(document, base.position, probes, trial, reach_world), probe_world)
        if np.any(open_before & ~open_after):
            dropped.append(cluster)
            continue
        blocked = trial
        kept.extend(members)
    return tuple(kept), dropped, probes, open_before


def _measure_relief_world(document: MapDocument, outline: district.Polygon) -> tuple[float, float]:
    """(max minus min, median) of the terrain inside the outline, in world units."""
    inside: np.ndarray = masking.polygon_plane(outline, document.heights.shape)
    heights_world: np.ndarray = document.heights[inside].astype(np.float64) * document.height_scale
    if not heights_world.size:
        raise AgentToolError("The site contains no map vertices; move it inside the map")
    return float(np.ptp(heights_world)), float(np.median(heights_world))


@dataclass(frozen=True)
class ClearingLevel:
    height_world: float
    falloff_world: float
    # The share of the ground's relief about height_world that grading keeps; 0 levels the clearing flat.
    kept_relief_ratio: float = 0.0
    # A tier map's level-edge run is kept as it is, steep by design; any other falloff widens under the climb limit.
    is_tier_edge_run: bool = False


def choose_clearing_level(document: MapDocument, radius_world: float, median_world: float,
                          kept_relief_ratio: float = 0.0) -> ClearingLevel:
    """The height a clearing is levelled to and the run over which it meets the ground around it. On a tier map (at
    least tier_profile.MIN_TIER_LEVELS flat levels) the plate joins the flat level nearest its median ground and
    falls off over the map's own level-edge run, so the levels beyond it keep their flat ground and cliff edges: in
    the urban layer replay a falloff of CLEARING_FALLOFF_RADIUS_RATIO of the radius dragged the upper level's ground
    down until it no longer counted as a level. Elsewhere the plate is graded about its median, keeping
    ``kept_relief_ratio`` of its relief, over that falloff."""
    default: ClearingLevel = ClearingLevel(median_world, radius_world * CLEARING_FALLOFF_RADIUS_RATIO,
                                           kept_relief_ratio)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    region: np.ndarray = census.build_relief_region(document)
    levels: list[tier_profile.FlatLevel] = tier_profile.find_flat_levels(heights_world, region)
    if len(levels) < tier_profile.MIN_TIER_LEVELS:
        return default
    level_heights_world: list[float] = [level.height_world for level in levels]
    edge_run_world: float = tier_profile.measure_edge_falloff_world(heights_world, region, level_heights_world)
    # A tier map without measurable cliffs has no edge run to keep; the default falloff is no worse there.
    if edge_run_world <= 0:
        return default
    nearest_world: float = min(level_heights_world, key=lambda height_world: abs(height_world - median_world))
    return ClearingLevel(nearest_world, edge_run_world, is_tier_edge_run=True)


def measure_kept_relief_ratio(document: MapDocument, outline: district.Polygon, learned_relief_world: float) -> float:
    """The share of the clearing's relief span (base_layout's percentile span) that brings it to the learned base
    relief; 1 when it is already within it."""
    inside: np.ndarray = masking.polygon_plane(outline, document.heights.shape)
    heights_world: np.ndarray = document.heights[inside].astype(np.float64) * document.height_scale
    span_world: float = float(np.percentile(heights_world, BASE_RELIEF_HIGH_PERCENT)
                              - np.percentile(heights_world, BASE_RELIEF_LOW_PERCENT))
    return 1.0 if span_world <= learned_relief_world else learned_relief_world / span_world


def _level_site(context: AgentContext, outline: district.Polygon, level: ClearingLevel, seed: int,
                held_inside: np.ndarray | None = None, max_falloff_world: float | None = None) -> bool:
    """Grade the clearing to ``level``; returns whether the grading still steepens ground past the climb limit
    (_choose_level_window)."""
    window: shaping.Window | None
    is_steep_left: bool
    window, is_steep_left = _choose_level_window(context.document, outline, level, seed, held_inside,
                                                 max_falloff_world)
    if window is not None:
        _apply_window(context.document, window, "Plateau")
    return is_steep_left


def _choose_level_window(document: MapDocument, outline: district.Polygon, level: ClearingLevel, seed: int,
                         held_inside: np.ndarray | None,
                         max_falloff_world: float | None) -> tuple[shaping.Window | None, bool]:
    """The grading of the clearing to ``level`` and whether it still steepens ground past the climb limit. With
    ``max_falloff_world`` (the plate, not a tier map's edge run) gentler gradings are tried in turn until one steepens
    none (_list_gentler_levels); otherwise ``level`` is taken as it is. None when the clearing has no vertices."""
    slopes_before_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    candidates: list[tuple[ClearingLevel, float]] = [(level, CLEARING_EDGE_ROUGHNESS_RATIO)]
    if max_falloff_world is not None and not level.is_tier_edge_run:
        candidates.extend(_list_gentler_levels(level, max_falloff_world))
    window: shaping.Window | None = None
    is_steep_left: bool = False
    for candidate, roughness_ratio in candidates:
        window = _plan_level_window(document, outline, candidate, seed, held_inside, roughness_ratio)
        if window is None:
            return None, False
        is_steep_left = _steepens_past_climb_limit(document, window, slopes_before_degrees)
        if not is_steep_left:
            break
    return window, is_steep_left and max_falloff_world is not None


def _choose_plate_window(document: MapDocument, outline: district.Polygon, base_position: sites.Point,
                         radius_world: float, seed: int,
                         learned_relief_world: float) -> tuple[shaping.Window | None, bool]:
    """The plate's grading as build_base_site applies it (_choose_level_window), or None for a plate within
    CLEARING_LEVEL_TOLERANCE_WORLD, which is left as it stands."""
    relief_world: float
    median_world: float
    relief_world, median_world = _measure_relief_world(document, outline)
    if relief_world <= CLEARING_LEVEL_TOLERANCE_WORLD:
        return None, False
    kept_relief_ratio: float = measure_kept_relief_ratio(document, outline, learned_relief_world)
    # The widened falloff stops short of the approach ring: grading it open cut an earlier run desert base 0 from 3
    # approaches to 1 (ring open share 0.84).
    reach_world: float = max(math.dist(base_position, point) for point in outline)
    return _choose_level_window(document, outline, choose_clearing_level(
        document, radius_world, median_world, kept_relief_ratio), seed, None,
        playability.BASE_APPROACH_RADIUS_WORLD - reach_world)


def _preview_graded_heights_world(document: MapDocument, window: shaping.Window | None) -> np.ndarray:
    """The map's heights in world units with the window's grading blended in, the map itself unchanged."""
    heights: np.ndarray = document.heights.copy()
    if window is not None:
        heights[window.rows, window.cols] = shaping.blend(heights[window.rows, window.cols], window,
                                                          document.height_scale)[0]
    return heights.astype(np.float64) * document.height_scale


def _list_gentler_levels(level: ClearingLevel, max_falloff_world: float) -> list[tuple[ClearingLevel, float]]:
    """Gradings gentler than ``level``, with their edge roughness, gentlest last. First the falloff widens by
    CLEARING_FALLOFF_WIDENING_RATIO, up to MAX_CLEARING_FALLOFF_WIDENINGS times and never past ``max_falloff_world``,
    each widening easing the edge roughness (the rough falloff narrows locally by up to
    terrain_noise.PLATEAU_FALLOFF_VARIATION_RATIO, which kept a 9-degree slope over the limit at every width). Then the
    widest falloff keeps more of the ground's relief, step by step through CLEARING_KEPT_RELIEF_STEPS_RATIO, so a
    clearing too steep to flatten keeps some slope rather than a cut edge (a 9-degree plane keeps 75%)."""
    gentler: list[tuple[ClearingLevel, float]] = []
    widest: ClearingLevel = level
    for widening in range(1, MAX_CLEARING_FALLOFF_WIDENINGS + 1):
        falloff_world: float = level.falloff_world * CLEARING_FALLOFF_WIDENING_RATIO ** widening
        if falloff_world > max_falloff_world:
            break
        widest = replace(level, falloff_world=falloff_world)
        gentler.append((widest, CLEARING_EDGE_ROUGHNESS_RATIO * (1.0 - widening / MAX_CLEARING_FALLOFF_WIDENINGS)))
    gentler.extend((replace(widest, kept_relief_ratio=kept_ratio), 0.0)
                   for kept_ratio in CLEARING_KEPT_RELIEF_STEPS_RATIO if kept_ratio > level.kept_relief_ratio)
    return gentler


def _steepens_past_climb_limit(document: MapDocument, window: shaping.Window,
                               slopes_before_degrees: np.ndarray) -> bool:
    graded: np.ndarray
    graded, _ = shaping.blend(document.heights[window.rows, window.cols], window, document.height_scale)
    heights: np.ndarray = document.heights.copy()
    heights[window.rows, window.cols] = graded
    slopes_after_degrees: np.ndarray = slope_rule.slope_plane(heights)
    is_steepened: np.ndarray = ((slopes_after_degrees > slope_map.threshold_degrees())
                                & (slopes_after_degrees > slopes_before_degrees + CLIMB_LIMIT_TOLERANCE_DEGREES))
    return bool(is_steepened.any())


def _plan_level_window(document: MapDocument, outline: district.Polygon, level: ClearingLevel, seed: int,
                       held_inside: np.ndarray | None, roughness_ratio: float) -> shaping.Window | None:
    spec: shaping.PlateauSpec = shaping.PlateauSpec(outline, level.height_world, level.falloff_world, "both")
    window: shaping.Window | None = terrain_noise.rough_plateau_window(
        spec, document.heights.shape, roughness_ratio, seed)
    if window is None:
        return None
    if level.kept_relief_ratio > 0:
        current_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
        target_world: np.ndarray = level.height_world + (current_world - level.height_world) * level.kept_relief_ratio
        window = replace(window, target=target_world)
    heaps: np.ndarray | None = read_generated_heaps(document)
    if heaps is not None:
        # The falloff grades open ground beyond the clearing but skips relief's massifs: it would erase the backing.
        # Clipping the falloff at the clearing instead would bring back an earlier run hard plate rim.
        clearing: np.ndarray = masking.polygon_plane(outline, document.heights.shape)
        is_backing: np.ndarray = (heaps & ~clearing)[window.rows, window.cols]
        window = replace(window, weight=np.where(is_backing, 0.0, window.weight).astype(np.float32))
    if held_inside is not None:
        window = replace(window, weight=np.where(held_inside[window.rows, window.cols], 0.0, window.weight).astype(np.float32))
    # Plates and their falloff must meet existing routes at their graded height; moving a road's neighbours can
    # steepen its normals even when its centre stays level. The shared hold includes the corridor and its fade.
    return hold_kept_ground(document, window)


def _place_planned(context: AgentContext, props: tuple[Any, ...], choices: dict[str, TemplateChoice]) -> list[int]:
    if not props:
        return []
    ids: list[int] = context.document.place_objects(
        context.provider, choices[props[0].type_name], [prop.position for prop in props],
        headings=[prop.heading for prop in props], choices=[choices[prop.type_name] for prop in props])
    return list(ids)


def _verify_exits(context: AgentContext, base: BaseMarker, radius_world: float, probes: tuple[sites.Point, ...],
                  open_before: np.ndarray) -> None:
    probe_world: float = radius_world * EXIT_PROBE_RADIUS_RATIO
    distances_world: np.ndarray = _measure_probe_distances(
        context.document, base.position, probes, _occupied_cells(context.document),
        probe_world + REACHABILITY_WINDOW_MARGIN_WORLD)
    closed: np.ndarray = open_before & ~_open_probes(distances_world, probe_world)
    if np.any(closed):
        bearings: list[int] = [round(sites.bearing_degrees(base.position, probes[index])) for index in np.flatnonzero(closed)]
        raise AgentToolError(f"The dressing would close base exits at bearings {bearings} degrees "
                             f"({REACHABILITY_CLASS}); nothing was changed. Lower dressing_count or pass smaller dressing_types.")


@dataclass(frozen=True)
class PlateRadius:
    """The radius asked for, the largest whose plate fits inside the playable bounds, and the one used."""

    requested_world: float
    largest_world: float
    fitted_world: float


@dataclass(frozen=True)
class BaseSitePlan:
    """Everything build_base_site decided before it edits the map."""

    base: BaseMarker
    radius_world: float
    seed: int
    family: str
    planet: str | None
    outline: district.Polygon
    relief_before_world: float
    median_world: float
    approach: ApproachRoad
    exits: tuple[float, ...]
    props: tuple[sites.PlannedProp, ...]
    fringe_patches: tuple[district.Polygon, ...]
    dropped_clusters: list[int]
    probes: tuple[sites.Point, ...]
    open_before: np.ndarray
    dressing_source: str
    choices: dict[str, TemplateChoice]
    materials: PlateMaterials
    structures: tuple[district.Polygon, ...]
    close_dressing_target: int
    close_dressing_names: frozenset[str]
    pad_family: str
    plate_radius: PlateRadius
    layout: BaseLayoutProfile
    planned_structures: tuple[TeamStructure, ...]
    unplaced_structure_types: tuple[str, ...]
    outbuilding_pads: tuple[OutbuildingPad, ...]
    ground: BaseGroundPlan
    withheld_structure_types: tuple[str, ...]
    structure_removals: tuple[StructureRemoval, ...]
    places_structures: bool
    # Set by the edit: the gentlest grading still steepened ground past the climb limit.
    is_steep_grading_left: bool = False
    # Set by the edit: each outbuilding pad's track's steepest slope as built, None for a pad without a track.
    track_steepest_degrees: tuple[float | None, ...] = ()
    # This base's reference team stands in a ring (base_backing.ReferenceYard.is_ring_team): rocks go to its wall.
    is_walled_yard: bool = False


@dataclass(frozen=True)
class PlateStructures:
    """A base's structures split by the plate round centre: core ones stand on it, outbuildings get their own pads."""

    centre: sites.Point
    core: tuple[TeamStructure, ...]
    outbuildings: tuple[TeamStructure, ...]
    build_pads: tuple[district.Polygon, ...]

    def plate_footprints(self) -> tuple[district.Polygon, ...]:
        footprints: tuple[district.Polygon, ...] = (*(structure.footprint for structure in self.core), *self.build_pads)
        # With no structure or pad on it yet, the plate is sized round one fallback structure at the marker.
        return footprints or (_plan_fallback_footprint(self.centre),)


def _plan_fallback_footprint(centre: sites.Point) -> district.Polygon:
    half_world: float = sites.BASE_FALLBACK_SIZE_WORLD * district.HALF_RATIO
    return district.rectangle(centre, 0.0, (sites.BASE_FALLBACK_SIZE_WORLD, sites.BASE_FALLBACK_SIZE_WORLD,
                                            -half_world, -half_world))


def _read_clearing_bounds(document: MapDocument) -> tuple[float, float, float, float]:
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    xmin, xmax, ymin, ymax = document.placement_bounds()
    if bounds is not None:
        (xmin, ymin), (xmax, ymax) = bounds
    return xmin, ymin, xmax, ymax


def _read_build_pads(context: AgentContext, base: BaseMarker) -> tuple[district.Polygon, ...]:
    with_pads: tuple[district.Polygon, ...] = sites.find_placed_base_footprints(
        context.document, context.provider, base.position, base.team)
    structures: tuple[district.Polygon, ...] = sites.find_placed_base_footprints(
        context.document, context.provider, base.position, base.team, include_pads=False)
    return tuple(footprint for footprint in with_pads if footprint not in structures)


def _choose_plate_radius(context: AgentContext, arguments: BuildBaseSiteArguments, base: BaseMarker,
                         layout: BaseLayoutProfile, seed: int) -> PlateRadius:
    """Without a radius argument the plate is sized to hold the structures within the learned core radius; a radius
    that does not fit is cut to the largest that does, and only a fit below the minimum is refused. The fit is
    judged on the bare plate (a fallback footprint at the marker)."""
    structures: tuple[TeamStructure, ...] = read_team_structures(context.document, context.provider, base.team)
    near: tuple[TeamStructure, ...] = tuple(structure for structure in structures
                                            if math.dist(base.position, structure.position) <= layout.core_radius_world)
    holding_world: float = min(MAX_BASE_RADIUS_WORLD,
                               measure_padded_reach_world(base.position, near) / sites.PLATE_MAX_REACH_RATIO)
    requested_world: float = float(arguments.get("radius", max(DEFAULT_BASE_RADIUS_WORLD, holding_world)))
    bounds: tuple[float, float, float, float] = _read_clearing_bounds(context.document)
    largest_world: float = _largest_fitting_radius(base.position, (_plan_fallback_footprint(base.position),), seed,
                                                   bounds)
    fitted_world: float = min(requested_world, largest_world)
    if fitted_world < MIN_FITTED_CLEARING_RADIUS_WORLD:
        _refuse_unfittable_base(context.document, base, PlateRadius(requested_world, largest_world, fitted_world),
                                seed, bounds)
    return PlateRadius(requested_world, largest_world, fitted_world)


def _find_inward_position(centre: sites.Point, seed: int,
                          bounds: tuple[float, float, float, float]) -> sites.Point | None:
    """The nearest point toward the playable centre where a minimum plate fits, or None when none does."""
    xmin, ymin, xmax, ymax = bounds
    middle: sites.Point = ((xmin + xmax) * district.HALF_RATIO, (ymin + ymax) * district.HALF_RATIO)
    bearing: float = sites.bearing_degrees(centre, middle)
    for step in range(MAX_INWARD_SEARCH_STEPS + 1):
        position: sites.Point = sites.point_at(centre, bearing, step * INWARD_SEARCH_STEP_WORLD)
        outline: district.Polygon = sites.plan_base_plate_outline(
            position, (_plan_fallback_footprint(position),), MIN_FITTED_CLEARING_RADIUS_WORLD, seed)
        if _clearing_fits(outline, MIN_FITTED_CLEARING_RADIUS_WORLD, bounds):
            return position
    return None


def _refuse_unfittable_base(document: MapDocument, base: BaseMarker, radius: PlateRadius, seed: int,
                            bounds: tuple[float, float, float, float]) -> NoReturn:
    """One refusal with the whole answer. A marker is never sent where its plate would cut the relief backing seated
    for it."""
    xmin, ymin, xmax, ymax = bounds
    inset_world: float = min(base.position[0] - xmin, xmax - base.position[0],
                             base.position[1] - ymin, ymax - base.position[1])
    problem: str = (f"Team {base.team} base marker {base.objectid} stands {inset_world:.0f} world units inside the "
                    f"playable edge; the largest plate that fits there has radius {radius.largest_world:.2f} (requested "
                    f"{radius.requested_world:g}), below MIN_FITTED_CLEARING_RADIUS_WORLD="
                    f"{MIN_FITTED_CLEARING_RADIUS_WORLD:g}; nothing was changed.")
    inward: sites.Point | None = _find_inward_position(base.position, seed, bounds)
    if inward is None:
        raise AgentToolError(problem + " No position in these bounds holds a minimum plate; widen the playable area.")
    outline: district.Polygon = sites.plan_base_plate_outline(
        inward, (_plan_fallback_footprint(inward),), MIN_FITTED_CLEARING_RADIUS_WORLD, seed)
    cut_cells: int = int(np.count_nonzero(read_backing_cells(document)
                                          & masking.polygon_plane(outline, document.heights.shape)))
    target: str = f"({round(inward[0])}, {round(inward[1])})"
    if not cut_cells:
        raise AgentToolError(problem + f" Move base marker {base.objectid} to {target}, where a minimum plate fits and "
                             "cuts no relief backing; its structures may stay (those off the plate get their own pads).")
    raise AgentToolError(problem + f" Do not move the marker now: at {target}, the nearest point where a minimum plate "
                         f"fits, it would cut {cut_cells} relief backing cells. Call undo_edit back to before "
                         f"shape_reference_relief, move base marker {base.objectid} to {target} and rerun relief.")


def _split_plate_structures(context: AgentContext, base: BaseMarker, radius_world: float,
                            seed: int) -> PlateStructures:
    """Nearest first, a structure joins the plate when it fits under the capped reach and the plate it stretches still
    fits the playable bounds; every other structure is an outbuilding. Build pads join the same way; a pad that does
    not fit is left off the plate (it is a marker, not a building)."""
    structures: tuple[TeamStructure, ...] = read_team_structures(context.document, context.provider, base.team)
    bounds: tuple[float, float, float, float] = _read_clearing_bounds(context.document)
    core: list[TeamStructure] = []
    for structure in sorted(structures, key=lambda candidate: math.dist(base.position, candidate.position)):
        footprints: tuple[district.Polygon, ...] = (*(kept.footprint for kept in core), structure.footprint)
        if is_on_plate(base.position, structure, radius_world) and _plate_fits(base, footprints, radius_world, seed, bounds):
            core.append(structure)
    build_pads: list[district.Polygon] = []
    for pad in _read_build_pads(context, base):
        footprints = (*(kept.footprint for kept in core), *build_pads, pad)
        if _plate_fits(base, footprints, radius_world, seed, bounds):
            build_pads.append(pad)
    outbuildings: tuple[TeamStructure, ...] = tuple(structure for structure in structures if structure not in core)
    return PlateStructures(base.position, tuple(core), outbuildings, tuple(build_pads))


def _plate_fits(base: BaseMarker, footprints: tuple[district.Polygon, ...], radius_world: float, seed: int,
                bounds: tuple[float, float, float, float]) -> bool:
    return _clearing_fits(sites.plan_base_plate_outline(base.position, footprints, radius_world, seed), radius_world, bounds)


@dataclass(frozen=True)
class PlannedStructures:
    """The plate outline drawn round the marker and its core structures, and the structures this call places."""

    outline: district.Polygon
    core: tuple[TeamStructure, ...]
    others: tuple[TeamStructure, ...]
    unplaced_types: tuple[str, ...]
    # Types another team's build dropped, left out here so both teams match.
    withheld_types: tuple[str, ...] = ()
    # Another team's tool-placed structures of a type no site here held, removed so both teams match.
    removals: tuple[StructureRemoval, ...] = ()


@dataclass(frozen=True)
class TeamStructureSet:
    """One team's entry in BASE_STRUCTURE_SETS_KEY: the structure ids build_base_site placed for it and the types
    it went without."""

    placed_ids: tuple[int, ...]
    dropped: tuple[str, ...]


@dataclass(frozen=True)
class StructureRemoval:
    owner: str
    objectid: int
    type_suffix: str


def _read_structure_sets(document: MapDocument) -> dict[str, TeamStructureSet]:
    serialized: dict[str, dict[str, list[Any]]] = json.loads(
        dict(document.sidecar.extra).get(BASE_STRUCTURE_SETS_KEY, "{}"))
    return {owner: TeamStructureSet(tuple(entry["placed_ids"]), tuple(entry["dropped"]))
            for owner, entry in serialized.items()}


def _write_structure_sets(document: MapDocument, structure_sets: dict[str, TeamStructureSet]) -> None:
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[BASE_STRUCTURE_SETS_KEY] = json.dumps(
        {owner: {"placed_ids": list(entry.placed_ids), "dropped": list(entry.dropped)}
         for owner, entry in structure_sets.items()}, sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Base structure sets")


def _find_held_elsewhere(context: AgentContext, owner: str,
                         structure_sets: dict[str, TeamStructureSet]) -> tuple[StructureRemoval, ...]:
    """Every other team's structures build_base_site placed that are still on the map."""
    held: list[StructureRemoval] = []
    for other_owner, entry in structure_sets.items():
        if other_owner == owner:
            continue
        team: int = int(other_owner.split(":")[1])
        for structure in read_team_structures(context.document, context.provider, team):
            if structure.objectid in entry.placed_ids:
                held.append(StructureRemoval(other_owner, cast(int, structure.objectid), structure.type_suffix))
    return tuple(held)


def _build_siting_ground(context: AgentContext, base: BaseMarker, outline: district.Polygon, radius_world: float,
                         exits: tuple[float, ...], seed: int, layout: BaseLayoutProfile,
                         is_walled_yard: bool) -> SitingGround:
    """The ground the team's structures are sited on. The base's own marker keeps the reference's core gap clear
    (BaseLayoutProfile.core_marker_gap_world) where it is under the general gameplay keep-out: at 90, an earlier forest test's
    Command Center fitted nowhere in the core, where Endor's stands 24 from its marker. A wider reference gap
    (Tatooine 170) is a layout choice its core distances already draw, not room the marker needs. Exit corridors
    begin at the reference's core radius, never past the plate's edge (SitingGround.exit_start_world)."""
    document: MapDocument = context.document
    own_marker_radius_world: float = (GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD if layout.core_marker_gap_world is None
                                      else min(layout.core_marker_gap_world, GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD))
    keep_outs: tuple[sites.KeepOut, ...] = (
        sites.KeepOut(base.position, own_marker_radius_world),
        *_collect_keep_outs(context, base.position, math.inf, frozenset({base.objectid})))
    backing: np.ndarray = read_backing_cells(document)
    road_paint: np.ndarray = protected_road_mask(document)
    report: gameplay.MarkerReport = gameplay.marker_report(document, context.provider)
    other_bases: tuple[sites.Point, ...] = tuple((float(row.position[0]), float(row.position[1])) for row in report.rows
                                                 if row.kind is gameplay.Kind.START and row.objectid != base.objectid)
    crossable: np.ndarray = build_approach_crossable(document, context.provider)
    ring_open_share_ratio: float = float(np.mean(playability.sample_base_approach_ring(crossable, base.position)))
    return SitingGround(
        backing, build_levelable_ground(document, backing, road_paint), build_pad_ground(document, road_paint),
        document.heights.astype(np.float64) * document.height_scale, outline,
        masking.polygon_plane(outline, document.heights.shape), _read_clearing_bounds(document), other_bases,
        keep_outs, exits, ROAD_STUB_WIDTH_WORLD,
        radius_world * EXIT_PROBE_RADIUS_RATIO, crossable, ring_open_share_ratio, seed,
        exit_start_world=min(layout.core_radius_world, radius_world),
        yard_reach_world=measure_yard_reach_world(layout, radius_world), is_walled_yard=is_walled_yard)


def _plan_structures_to_place(context: AgentContext, arguments: BuildBaseSiteArguments, base: BaseMarker,
                              layout: BaseLayoutProfile, radius_world: float, exits: tuple[float, ...],
                              split: PlateStructures, learned_relief_world: float,
                              is_walled_yard: bool) -> PlannedStructures:
    """Core structures first, on levelable ground under the plate's reach; then the plate drawn round the marker and
    every core structure; then the remaining types beside or beyond it (with the plate drawn first, its 263-unit
    edge at radius 390 left no room for a Command Center, Barracks or Heavy Vehicle Factory)."""
    seed: int = int(arguments.get("seed", 0))
    bare_outline: district.Polygon = sites.plan_base_plate_outline(base.position, split.plate_footprints(),
                                                                   radius_world, seed)
    if not arguments.get("structures", False):
        return PlannedStructures(bare_outline, (), (), ())
    # Both teams get the same structures: types another team went without are left out here, and a type another
    # team holds is searched for twice before both teams drop it.
    owner: str = f"team:{base.team:02d}"
    structure_sets: dict[str, TeamStructureSet] = _read_structure_sets(context.document)
    withheld: Counter[str] = Counter()
    for other_owner, entry in structure_sets.items():
        if other_owner != owner:
            withheld |= Counter(entry.dropped)
    layout = replace(layout, structure_types=tuple((Counter(layout.structure_types) - withheld).elements()))
    held_elsewhere: tuple[StructureRemoval, ...] = _find_held_elsewhere(context, owner, structure_sets)
    ground: SitingGround = _build_siting_ground(context, base, bare_outline, radius_world, exits, seed,
                                                layout, is_walled_yard)
    falloff_world: float = radius_world * CLEARING_FALLOFF_RADIUS_RATIO
    plate: CorePlate = CorePlate(
        radius_world, falloff_world, (*(structure.footprint for structure in split.core), *split.build_pads),
        _inset_by_falloff(_read_clearing_bounds(context.document), radius_world),
        measure_plate_cut_cells(bare_outline, ground.backing),
        measure_graded_ring_open_share_ratio(bare_outline, falloff_world, ground, base.position), seed)
    existing: tuple[TeamStructure, ...] = split.core + split.outbuildings
    # A yard base leaves the plate open round its marker: its core types stand round it (plan_team_structures).
    core: tuple[TeamStructure, ...] = (() if ground.yard_reach_world is not None
                                       else plan_core_structures(layout, base.position, existing, ground, plate, seed))
    outline: district.Polygon = sites.plan_base_plate_outline(
        base.position, replace(split, core=split.core + core).plate_footprints(), radius_world, seed)
    others: tuple[TeamStructure, ...]
    unplaced: tuple[str, ...]
    # Outbuilding tracks are judged on the plate as _apply_base_site grades it, before any pad or track.
    plate_window: shaping.Window | None = _choose_plate_window(context.document, outline, base.position, radius_world,
                                                               seed, learned_relief_world)[0]
    others, unplaced = plan_team_structures(layout, base.position, existing + core, replace(
        ground, plate_outline=outline, plate_area=masking.polygon_plane(outline, ground.backing.shape),
        graded_heights_world=_preview_graded_heights_world(context.document, plate_window)), seed,
        second_search_types=frozenset(removal.type_suffix for removal in held_elsewhere))
    # One instance of the other team's type goes for each instance no site here held.
    removals: list[StructureRemoval] = []
    for suffix, count in Counter(unplaced).items():
        removals.extend([removal for removal in held_elsewhere if removal.type_suffix == suffix][:count])
    return PlannedStructures(outline, core, others, unplaced, tuple(sorted(withheld.elements())), tuple(removals))


def _plan_outbuilding_pads(document: MapDocument, outbuildings: tuple[TeamStructure, ...], outline: district.Polygon,
                           seed: int) -> tuple[OutbuildingPad, ...]:
    if not outbuildings:
        return ()
    roads: tuple[tuple[str, np.ndarray], ...] = tuple((path.name, _sample_stored_road_world(path)[0])
                                                      for path in document.sidecar.paths if _is_stored_road(path))
    backing: np.ndarray = read_backing_cells(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return tuple(plan_outbuilding_pad(structure, outline, roads, backing, heights_world, seed)
                 for structure in outbuildings)


def _plan_base_site(context: AgentContext, arguments: BuildBaseSiteArguments, layout: BaseLayoutProfile,
                    ground_profile: BaseGroundProfile | None, is_walled_yard: bool) -> BaseSitePlan:
    document: MapDocument = require_land(context)
    base: BaseMarker = _find_base_marker(context, arguments)
    seed: int = int(arguments.get("seed", 0))
    family: str
    planet: str | None
    family, planet = _resolve_family(context, arguments)
    is_learned_pad: bool = "pad_slot" not in arguments
    ground: BaseGroundPlan = _plan_base_ground(document, ground_profile, _read_requested_pad_slot(document, arguments),
                                               family)
    if is_learned_pad:
        arguments = {**arguments, "pad_slot": _choose_learned_pad_slot(ground)}
    choices: dict[str, TemplateChoice] = {}
    palette: tuple[sites.DressingType, ...]
    palette_source: str
    mean_per_base: float | None
    palette, palette_source, mean_per_base = _choose_base_dressing(context, arguments, family, planet, choices)
    if not palette:
        raise AgentToolError(f"No base dressing types resolve in this game ({palette_source}); pass dressing_types.")
    plate_radius: PlateRadius = _choose_plate_radius(context, arguments, base, layout, seed)
    radius_world: float = plate_radius.fitted_world
    split: PlateStructures = _split_plate_structures(context, base, radius_world, seed)
    xmin, ymin, xmax, ymax = _read_clearing_bounds(document)
    approach: ApproachRoad = _plan_approach(
        context, base, radius_world, int(arguments.get("road_slot", arguments["pad_slot"])))
    exits: tuple[float, ...] = read_base_exits(document, base.position,
        sites.plan_exit_bearings(sites.bearing_degrees(base.position, approach.points[-1]), seed))
    structures: PlannedStructures = _plan_structures_to_place(
        context, arguments, base, layout, radius_world, exits, split,
        0.0 if ground.profile is None else ground.profile.relief_world, is_walled_yard)
    outline: district.Polygon = structures.outline
    planned_structures: tuple[TeamStructure, ...] = structures.core + structures.others
    unplaced_types: tuple[str, ...] = structures.unplaced_types
    planned_core: tuple[TeamStructure, ...] = tuple(structure for structure in planned_structures if all(
        district.contains_point(outline, corner) for corner in structure.footprint))
    outbuildings: tuple[TeamStructure, ...] = split.outbuildings + tuple(
        structure for structure in planned_structures if structure not in planned_core)
    footprints: tuple[district.Polygon, ...] = PlateStructures(
        base.position, split.core + planned_core, (), split.build_pads).plate_footprints()
    # The requested radius controls the core; the road must meet the actual marker-led plate edge.
    approach_bearing: float = sites.bearing_degrees(base.position, approach.points[-1])
    edge_world: float = min(sites.measure_outline_radius_world(base.position, outline, approach_bearing),
                            math.dist(base.position, approach.points[-1]) - shaping.CELL)
    approach = ApproachRoad((sites.point_at(base.position, approach_bearing, max(0.0, edge_world - shaping.CELL)),
                             *approach.points[1:]), approach.joins_road, approach.note, approach.is_drawn)
    materials: PlateMaterials = _plan_plate_materials(context, arguments, outline, is_learned_pad)
    pad_family: str = PAD_FAMILY_PAVEMENT if sites.is_pavement_texture(document.layer_names[materials.pad_slot]) else PAD_FAMILY_NATURAL
    relief_before_world: float
    median_world: float
    relief_before_world, median_world = _measure_relief_world(document, outline)
    keep_outs: tuple[sites.KeepOut, ...] = _collect_keep_outs(
        context, base.position, radius_world * sites.FRINGE_RADIUS_RATIO * EXIT_PROBE_RADIUS_RATIO, frozenset({base.objectid}))
    # Structures this call places are not on the map yet; dressing keeps clear of them as of placed ones.
    keep_outs += tuple(sites.KeepOut(structure.position, math.dist(structure.position, structure.footprint[0])
                                     + OBJECT_KEEP_CLEAR_MARGIN_WORLD) for structure in planned_structures)
    count: int = _choose_dressing_count(arguments, mean_per_base, outline)
    close_target: int = min(count, round(mean_per_base) if mean_per_base is not None and "dressing_count" not in arguments
                            else round(count * sites.CLOSE_DRESSING_FALLBACK_SHARE_RATIO))
    outbuilding_pads: tuple[OutbuildingPad, ...] = _plan_outbuilding_pads(document, outbuildings, outline, seed)
    close_props: tuple[sites.PlannedProp, ...] = _plan_structure_close_dressing(
        base, outline, footprints, len(split.core + planned_core), outbuilding_pads,
        sites.weight_close_dressing(palette, family), close_target, exits, keep_outs, (xmin, ymin, xmax, ymax), seed)
    planned: tuple[sites.PlannedProp, ...] = close_props + sites.plan_dressing(
        base.position, outline, palette, count - close_target,
        exits, keep_outs, (xmin, ymin, xmax, ymax), seed, occupied=close_props)
    dropped: list[int]
    probes: tuple[sites.Point, ...]
    open_before: np.ndarray
    planned, dropped, probes, open_before = _prune_blocking_clusters(context, base, radius_world, planned, choices, exits)
    fringe_patches: tuple[district.Polygon, ...] = sites.plan_fringe_patches(
        base.position, outline, _measure_cluster_bearings(base.position, planned), seed)
    close_names: frozenset[str] = frozenset(entry.name for entry in palette
        if max(entry.extent_world, entry.visual_extent_world or 0.0) <= sites.CLOSE_DRESSING_MAX_EXTENT_WORLD)
    return BaseSitePlan(base, radius_world, seed, family, planet, outline, relief_before_world, median_world,
                        approach, exits, planned, fringe_patches, dropped, probes, open_before, palette_source, choices, materials,
                        footprints, close_target, close_names, pad_family, plate_radius, layout, planned_structures,
                        unplaced_types, outbuilding_pads, ground, structures.withheld_types, structures.removals,
                        bool(arguments.get("structures", False)), is_walled_yard=is_walled_yard)


def _read_requested_pad_slot(document: MapDocument, arguments: BuildBaseSiteArguments) -> int | None:
    if "pad_slot" not in arguments:
        return None
    pad_slot: int = int(arguments["pad_slot"])
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if not 0 <= pad_slot < len(names) or not names[pad_slot]:
        raise AgentToolError(f"texture slot {pad_slot} has no texture name or is out of range")
    return pad_slot


def _choose_learned_pad_slot(ground: BaseGroundPlan) -> int:
    if ground.mix is not None:
        return ground.mix.dominant_slot
    if ground.profile is None:
        raise AgentToolError("pass pad_slot: the planet has no readable skirmish reference to learn base ground from.")
    raise AgentToolError(
        f"pass pad_slot, or load the reference's base textures first ({', '.join(ground.missing_textures) or 'none'} "
        f"have no unlocked slot; paint_from_reference loads the planet palette): fewer than "
        f"{MIN_LOADED_BASE_GROUND_SHARE_RATIO:.0%} of a base ring's learned ground is loaded.")


def _plan_structure_close_dressing(base: BaseMarker, outline: district.Polygon, footprints: tuple[district.Polygon, ...],
                                   plate_structure_count: int, pads: tuple[OutbuildingPad, ...],
                                   palette: tuple[sites.DressingType, ...], target: int, exits: tuple[float, ...],
                                   keep_outs: tuple[sites.KeepOut, ...], extent: sites.Extent,
                                   seed: int) -> tuple[sites.PlannedProp, ...]:
    """The close-dressing target shared by structure count between the plate and each outbuilding pad, so a base
    whose structures stand on pads is dressed beside them too."""
    per_structure: float = target / (max(1, plate_structure_count) + len(pads))
    planned: list[sites.PlannedProp] = list(sites.plan_close_dressing(
        base.position, outline, footprints, palette, target - round(per_structure * len(pads)), exits, keep_outs,
        extent, seed))
    for index, pad in enumerate(pads):
        cluster_offset: int = max((prop.cluster for prop in planned), default=-1) + 1
        # A pad has no exits of its own; the plate's exit gaps are bearings from the base marker, not from the pad.
        pad_props: tuple[sites.PlannedProp, ...] = sites.plan_close_dressing(
            pad.structure.position, pad.outline, (pad.structure.footprint,), palette, round(per_structure), (),
            keep_outs, extent, seed + index + 1)
        planned.extend(replace(prop, cluster=prop.cluster + cluster_offset) for prop in pad_props)
    return tuple(planned)


def _inset_by_falloff(bounds: tuple[float, float, float, float], radius_world: float) -> tuple[float, float, float, float]:
    """The bounds a clearing outline must stay inside, so its falloff stays inside ``bounds`` too."""
    xmin, ymin, xmax, ymax = bounds
    falloff_world: float = radius_world * CLEARING_FALLOFF_RADIUS_RATIO
    return xmin + falloff_world, ymin + falloff_world, xmax - falloff_world, ymax - falloff_world


def _clearing_fits(outline: district.Polygon, radius_world: float,
                   bounds: tuple[float, float, float, float]) -> bool:
    xmin, ymin, xmax, ymax = _inset_by_falloff(bounds, radius_world)
    return all(xmin <= x <= xmax and ymin <= y <= ymax for x, y in outline)


def _largest_fitting_radius(centre: sites.Point, footprints: tuple[district.Polygon, ...], seed: int,
                            bounds: tuple[float, float, float, float]) -> float:
    low_world = 0.0
    high_world = MAX_BASE_RADIUS_WORLD
    for _ in range(RADIUS_SEARCH_STEPS):
        middle_world: float = (low_world + high_world) * district.HALF_RATIO
        outline: district.Polygon = sites.plan_base_plate_outline(centre, footprints, middle_world, seed)
        if _clearing_fits(outline, middle_world, bounds):
            low_world = middle_world
        else:
            high_world = middle_world
    # Round downward so the radius in the refusal is safe to reuse verbatim.
    return math.floor(low_world * RADIUS_REPORT_DECIMAL_SCALE) / RADIUS_REPORT_DECIMAL_SCALE


def _measure_cluster_bearings(centre: sites.Point, props: tuple[sites.PlannedProp, ...]) -> tuple[float, ...]:
    """The circular mean bearing of each dressing clump around ``centre``."""
    unit_sums: dict[int, complex] = {}
    for prop in props:
        angle: float = math.radians(sites.bearing_degrees(centre, prop.position))
        unit_sums[prop.cluster] = unit_sums.get(prop.cluster, 0j) + complex(math.cos(angle), math.sin(angle))
    return tuple(math.degrees(math.atan2(total.imag, total.real)) % sites.FULL_TURN_DEGREES for total in unit_sums.values())


def _level_outbuilding_pads(context: AgentContext, plan: BaseSitePlan) -> None:
    """Level each pad to its median. Relief backing beyond the pad is held (the falloff must not cut a massif); heap
    ground inside the pad is levelled, as siting allowed it under the pad's relief cap
    (base_layout.MAX_OUTBUILDING_SITE_RELIEF_WORLD)."""
    if not plan.outbuilding_pads:
        return
    backing: np.ndarray = read_backing_cells(context.document)
    for pad in plan.outbuilding_pads:
        relief_world: float
        median_world: float
        relief_world, median_world = _measure_relief_world(context.document, pad.outline)
        if relief_world <= CLEARING_LEVEL_TOLERANCE_WORLD:
            continue
        pad_radius_world: float = max(math.dist(pad.structure.position, point) for point in pad.outline)
        # No gentler grading for pads: siting checked that this falloff keeps the base's approaches. Every pad grades
        # with the build seed, the rough falloff siting predicted (base_layout._predict_built_heights_world).
        held: np.ndarray = backing & ~masking.polygon_plane(pad.outline, backing.shape)
        _level_site(context, pad.outline, ClearingLevel(median_world, pad_radius_world * CLEARING_FALLOFF_RADIUS_RATIO),
                    plan.seed, held_inside=held)


def _grade_outbuilding_tracks(context: AgentContext, plan: BaseSitePlan) -> None:
    """Grade each sited track's bed from its levelled pad to the levelled plate along the course siting routed and
    judged under the climb limit (base_layout._plan_graded_track_site)."""
    document: MapDocument = context.document
    backing: np.ndarray = read_backing_cells(document)
    for pad in plan.outbuilding_pads:
        if not pad.is_track_graded:
            continue
        heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
        ends: np.ndarray = np.asarray((pad.track_course[0], pad.track_course[-1]))
        ends_world: np.ndarray = sample_heights(heights_world, ends[:, 0], ends[:, 1])
        window: shaping.Window | None = plan_track_window(pad.track_course, heights_world, float(ends_world[0]),
                                                          float(ends_world[1]), backing)
        assert window is not None, "siting planned this track's bed on the map"
        _apply_window(document, hold_kept_ground(document, window), "Outbuilding track")


def _measure_track_steepest_degrees(document: MapDocument, plan: BaseSitePlan) -> tuple[float | None, ...]:
    slope_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    return tuple(measure_course_steepest_degrees(slope_degrees, pad.track_course) if pad.track_course else None
                 for pad in plan.outbuilding_pads)


def _place_team_structures(context: AgentContext, plan: BaseSitePlan) -> list[int]:
    ids: list[int] = []
    for structure in plan.planned_structures:
        choice: TemplateChoice = resolve_type(context, f"TEAM_{plan.base.team:02d}_{structure.type_suffix}")
        ids.extend(context.document.place_objects(context.provider, choice, [structure.position],
                                                  headings=[structure.heading_degrees]))
    return ids


def _remove_unmatched_structures(context: AgentContext, plan: BaseSitePlan) -> None:
    """Delete the other teams' structures of the types no site at this base held, so both teams match."""
    if plan.structure_removals:
        context.document.delete_objects([removal.objectid for removal in plan.structure_removals])


def _record_structure_sets(context: AgentContext, plan: BaseSitePlan, structure_ids: list[int]) -> None:
    """This team's placed ids and dropped types, and each other team's removed ids and newly dropped types."""
    owner: str = f"team:{plan.base.team:02d}"
    structure_sets: dict[str, TeamStructureSet] = _read_structure_sets(context.document)
    team_ids: set[int] = {cast(int, structure.objectid) for structure in read_team_structures(
        context.document, context.provider, plan.base.team)}
    previous: TeamStructureSet = structure_sets.get(owner, TeamStructureSet((), ()))
    placed_ids: tuple[int, ...] = tuple(sorted({*(team_ids & set(previous.placed_ids)), *structure_ids}))
    structure_sets[owner] = TeamStructureSet(
        placed_ids, tuple(sorted((*plan.withheld_structure_types, *plan.unplaced_structure_types))))
    for removal in plan.structure_removals:
        other: TeamStructureSet = structure_sets[removal.owner]
        structure_sets[removal.owner] = TeamStructureSet(
            tuple(objectid for objectid in other.placed_ids if objectid != removal.objectid),
            tuple(sorted((*other.dropped, removal.type_suffix))))
    _write_structure_sets(context.document, structure_sets)


def _paint_outbuilding_pads(context: AgentContext, plan: BaseSitePlan, arguments: BuildBaseSiteArguments) -> None:
    track_slot: int = int(arguments.get("road_slot", plan.materials.fringe_slot))
    for index, pad in enumerate(plan.outbuilding_pads):
        if pad.track is not None:
            paint_texture(context, {"slot": track_slot, "polygon": [list(point) for point in pad.track],
                                    "seed": plan.seed + index, "edge_roughness": 0.0, "include_protected": True})
            record_base_plate_area(context.document, pad.track)
        if plan.ground.mix is None:
            _paint_worn_plate(context, pad.outline, (pad.structure.footprint,), plan.materials, plan.seed + index)
        else:
            # A pad stands beyond the learned rings, so it takes the outer ring's mix.
            _paint_base_mosaic(context, masking.polygon_plane(pad.outline, context.document.layers.shape),
                               pad.structure.position, plan.ground.mix.rings[-1:], plan.seed + index)
        record_base_plate_area(context.document, pad.outline)


def _apply_base_site(context: AgentContext, plan: BaseSitePlan,
                     arguments: BuildBaseSiteArguments) -> tuple[list[int], list[int], BaseSitePlan]:
    """Edits the map; returns the dressing ids (the base composition), the structure ids it placed (kept on a
    rebuild, like structures the agent placed) and the plan with the dressing actually placed."""
    road_paint: np.ndarray = protected_road_mask(context.document)
    layers_before: np.ndarray = context.document.layers.copy()
    learned_relief_world: float = 0.0 if plan.ground.profile is None else plan.ground.profile.relief_world
    plate_window: shaping.Window | None
    is_steep_left: bool
    plate_window, is_steep_left = _choose_plate_window(context.document, plan.outline, plan.base.position,
                                                       plan.radius_world, plan.seed, learned_relief_world)
    if plate_window is not None:
        _apply_window(context.document, plate_window, "Plateau")
        plan = replace(plan, is_steep_grading_left=is_steep_left)
    _level_outbuilding_pads(context, plan)
    _grade_outbuilding_tracks(context, plan)
    plan = replace(plan, track_steepest_degrees=_measure_track_steepest_degrees(context.document, plan))
    _remove_unmatched_structures(context, plan)
    structure_ids: list[int] = _place_team_structures(context, plan)
    if plan.places_structures:
        _record_structure_sets(context, plan, structure_ids)
    if "fringe_slot" in arguments:
        for index, patch in enumerate(plan.fringe_patches):
            paint_texture(context, {"slot": arguments["fringe_slot"], "polygon": [list(point) for point in patch],
                                    "seed": plan.seed + index})
    pad_slot: int = plan.materials.pad_slot
    if plan.approach.joins_road and plan.approach.is_drawn:
        road: district.Polygon = sites.plan_road_outline(plan.approach.points, ROAD_STUB_WIDTH_WORLD, plan.seed)
        paint_texture(context, {"slot": int(arguments.get("road_slot", pad_slot)), "polygon": [list(point) for point in road],
                                "seed": plan.seed, "include_protected": True})
    for track in sites.plan_wheel_tracks(plan.base.position, plan.outline, plan.exits):
        paint_texture(context, {"slot": int(arguments.get("road_slot", plan.materials.fringe_slot)), "polygon": [list(point) for point in track],
                                "seed": plan.seed, "edge_roughness": 0.0, "include_protected": True})
        record_base_plate_area(context.document, track)
    _paint_outbuilding_pads(context, plan, arguments)
    # New wheel-track wear stops at the plate; previously routed roads retain their carriers below.
    if plan.ground.mix is None:
        _paint_worn_plate(context, plan.outline, plan.structures, plan.materials, plan.seed)
    else:
        _paint_base_mosaic(context, _build_base_ground_area(context.document, plan, road_paint), plan.base.position,
                           plan.ground.mix.rings, plan.seed)
    _restore_stored_road_paint(context.document, plan, road_paint, layers_before)
    if plan.is_walled_yard:
        plan = replace(plan, props=_move_rocks_to_wall_foot(context, plan))
    if plan.planned_structures or plan.outbuilding_pads or plan.is_walled_yard:
        # Placed structures and levelled pads change the ground the plan-time prune judged: judge the clusters again;
        # exits are then verified against this post-structure baseline.
        props: tuple[sites.PlannedProp, ...]
        dropped: list[int]
        probes: tuple[sites.Point, ...]
        open_before: np.ndarray
        props, dropped, probes, open_before = _prune_blocking_clusters(
            context, plan.base, plan.radius_world, plan.props, plan.choices, plan.exits)
        plan = replace(plan, props=props, dropped_clusters=plan.dropped_clusters + dropped, probes=probes,
                       open_before=open_before)
    ids: list[int] = _place_planned(context, plan.props, plan.choices)
    _verify_exits(context, plan.base, plan.radius_world, plan.probes, plan.open_before)
    footprints: tuple[district.Polygon, ...] = sites.base_structure_footprints(
        context.document, context.provider, plan.base.position, plan.base.team)
    area: np.ndarray = sites.plate_footprint_mask(context.document.layers.shape, footprints)
    pad_texture: str = context.document.layer_names[pad_slot]
    matching_slots: list[int] = [slot for slot, name in enumerate(context.document.layer_names)
                                 if name.casefold() == pad_texture.casefold()]
    pad_share_ratio: float = float(np.mean(np.isin(context.document.layers[area], matching_slots)))
    material: sites.PlateMaterial = sites.PlateMaterial(pad_texture, pad_share_ratio, plan.family,
                                                        sites.measure_outline_straight_share_ratio(plan.outline))
    record_base_plate_area(context.document, plan.outline, material=(f"team:{plan.base.team:02d}", material))
    return ids, structure_ids, plan


def _is_rock(prop: sites.PlannedProp) -> bool:
    return ROCK_NAME_PART in prop.type_name.upper()


def _list_wall_foot_points(context: AgentContext, plan: BaseSitePlan) -> np.ndarray:
    """The wall-foot vertices a rock may move to, as world points: off Steep within ROCK_WALL_FOOT_MAX_WORLD of it, off
    the plate and the team's structures (with their clearance margin), outside every gameplay keep-out."""
    document: MapDocument = context.document
    steep: np.ndarray = slope_rule.steep_plane_world(document.heights.astype(np.float64) * document.height_scale)
    wall_distances_world: np.ndarray = measure_wall_distances_world(steep)
    foot: np.ndarray = ((wall_distances_world > 0.0) & (wall_distances_world <= ROCK_WALL_FOOT_MAX_WORLD)
                        & ~masking.polygon_plane(plan.outline, steep.shape))
    margin_cells: int = round(OBJECT_KEEP_CLEAR_MARGIN_WORLD / shaping.CELL)
    for footprint in plan.structures + tuple(structure.footprint for structure in plan.planned_structures):
        foot &= ~relief_raster.grow_mask(masking.polygon_plane(footprint, steep.shape), margin_cells)
    foot_rows: np.ndarray
    foot_columns: np.ndarray
    foot_rows, foot_columns = np.nonzero(foot)
    points: np.ndarray = np.stack((foot_columns, foot_rows), axis=1).astype(np.float64) * shaping.CELL
    for keep in _collect_keep_outs(context, plan.base.position, math.inf, frozenset()):
        points = points[np.hypot(points[:, 0] - keep.centre[0], points[:, 1] - keep.centre[1]) >= keep.radius_world]
    return points


def _move_rocks_to_wall_foot(context: AgentContext, plan: BaseSitePlan) -> tuple[sites.PlannedProp, ...]:
    """plan's dressing with each rock moved to the nearest free wall-foot point (_list_wall_foot_points) within
    ROCK_WALL_FOOT_SEARCH_WORLD, no nearer another moved rock than its own reach; a rock with none in reach stays.
    Shipped Hoth's base rocks lie 91-94% within 40 of Steep, an earlier run 43-58%. Read on the heights as graded, before the
    dressing prune, which then judges the moved rocks."""
    foot_points: np.ndarray = _list_wall_foot_points(context, plan)
    moved: list[sites.PlannedProp] = []
    for prop in plan.props:
        if not _is_rock(prop) or not len(foot_points):
            moved.append(prop)
            continue
        distances_world: np.ndarray = np.hypot(foot_points[:, 0] - prop.position[0],
                                               foot_points[:, 1] - prop.position[1])
        reach_world: float = max(math.dist(prop.position, corner) for corner in prop.footprint)
        for other in moved:
            if _is_rock(other):
                is_crowded: np.ndarray = np.hypot(foot_points[:, 0] - other.position[0],
                                                  foot_points[:, 1] - other.position[1]) < reach_world
                distances_world[is_crowded] = np.inf
        nearest: int = int(np.argmin(distances_world))
        if distances_world[nearest] > ROCK_WALL_FOOT_SEARCH_WORLD:
            moved.append(prop)
            continue
        offset_x: float = float(foot_points[nearest, 0]) - prop.position[0]
        offset_y: float = float(foot_points[nearest, 1]) - prop.position[1]
        moved.append(replace(prop, position=(prop.position[0] + offset_x, prop.position[1] + offset_y),
                             footprint=tuple((x + offset_x, y + offset_y) for x, y in prop.footprint)))
    return tuple(moved)


def _paint_worn_plate(context: AgentContext, outline: district.Polygon, structures: tuple[district.Polygon, ...],
                      materials: PlateMaterials, seed: int) -> None:
    """Pave ``outline`` with the pad slot, wearing half its outer band (outside the structures) to the fringe slot."""
    document: MapDocument = context.document
    area: np.ndarray = masking.polygon_plane(outline, document.layers.shape)
    draws: np.ndarray = terrain_noise.patch_draws(area, seed,
        fine_scale_world=sites.PLATE_WEAR_FINE_SCALE_WORLD, coarse_scale_world=sites.PLATE_WEAR_COARSE_SCALE_WORLD)
    core: np.ndarray = sites.plate_core_mask(outline, area.shape)
    core |= sites.plate_footprint_mask(area.shape, structures, margin_world=0.0) & area
    edge: np.ndarray = area & ~core
    fringe: np.ndarray = np.zeros_like(area)
    if edge.any():
        threshold: float = float(np.quantile(draws[edge], sites.PLATE_EDGE_WORN_SHARE_RATIO))
        fringe = edge & (draws <= threshold)
    pad: np.ndarray = area & ~fringe
    rows: slice = slice(0, document.height)
    columns: slice = slice(0, document.width)
    slot: int
    selected: np.ndarray
    for slot, selected in ((materials.pad_slot, pad), (materials.fringe_slot, fringe)):
        window: shaping.Window = shaping.Window(rows, columns, selected.astype(np.float32), np.zeros(area.shape))
        brushes.fill_window(document, window, "layers", slot, label=PLATE_WEAR_TITLE)


def _build_base_ground_area(document: MapDocument, plan: BaseSitePlan, road_paint: np.ndarray) -> np.ndarray:
    """The plate, and the open ground of the learned rings beyond it: the reference's rings are measured on all the
    ground round its markers, so a plate that stops short of 350 units left its outer rings to the map's own paint
   . Clear ground only, off relief backing, road
    paint, wheel tracks and outbuilding pads."""
    shape: tuple[int, int] = document.layers.shape
    rows_world: np.ndarray
    columns_world: np.ndarray
    rows_world, columns_world = np.indices(shape, dtype=np.float64) * shaping.CELL
    in_rings: np.ndarray = (np.hypot(columns_world - plan.base.position[0], rows_world - plan.base.position[1])
                            < BASE_GROUND_RING_EDGES_WORLD[-1])
    excluded: np.ndarray = read_backing_cells(document) | road_paint
    for polygon in (*sites.plan_wheel_tracks(plan.base.position, plan.outline, plan.exits),
                    *(pad.outline for pad in plan.outbuilding_pads)):
        excluded |= masking.polygon_plane(polygon, shape)
    open_ring_ground: np.ndarray = in_rings & (document.passability == slope_rule.CLEAR) & ~excluded
    return masking.polygon_plane(plan.outline, shape) | open_ring_ground


def _paint_base_mosaic(context: AgentContext, area: np.ndarray, centre: sites.Point,
                       rings: tuple[sites.RingMix, ...], seed: int) -> None:
    """Paint ``area`` with the learned ring mixes round ``centre`` (sites.plan_base_ground_mosaic)."""
    document: MapDocument = context.document
    slots: np.ndarray = sites.plan_base_ground_mosaic(area, centre, rings, seed)
    for slot in np.unique(slots[area]).tolist():
        selected: np.ndarray = slots == slot
        window: shaping.Window = shaping.Window(slice(0, document.height), slice(0, document.width),
                                                selected.astype(np.float32), np.zeros(area.shape))
        brushes.fill_window(document, window, "layers", slot, label=PLATE_WEAR_TITLE)


def _restore_stored_road_paint(document: MapDocument, plan: BaseSitePlan, road_paint: np.ndarray,
                               layers_before: np.ndarray) -> None:
    """Restore existing road and core paint through the clearing, except beneath structure footprints.

    A plate's solid centre must not erase a route built earlier; only newly drawn wheel-track wear stops there.
    """
    structures: np.ndarray = sites.plate_footprint_mask(road_paint.shape, plan.structures, margin_world=0.0)
    covered: np.ndarray = road_paint & ~structures & (document.layers != layers_before)
    for slot in np.unique(layers_before[covered]).tolist():
        selected: np.ndarray = covered & (layers_before == slot)
        window: shaping.Window = shaping.Window(slice(0, document.height), slice(0, document.width),
                                                selected.astype(np.float32), np.zeros(selected.shape))
        brushes.fill_window(document, window, "layers", slot, label=PLATE_WEAR_TITLE)


def _report_base_site(plan: BaseSitePlan, ids: list[int], relief_after_world: float) -> ToolResult:
    warnings: list[str] = list(plan.materials.warnings)
    dressed_footprints: tuple[district.Polygon, ...] = plan.structures + tuple(
        pad.structure.footprint for pad in plan.outbuilding_pads)
    close_count: int = sum(prop.type_name in plan.close_dressing_names
                           and sites.structure_distance_world(prop.position, dressed_footprints) <= sites.CLOSE_DRESSING_DISTANCE_WORLD
                           for prop in plan.props)
    if close_count < plan.close_dressing_target:
        warnings.append(f"Close dressing placed {close_count}/{plan.close_dressing_target} props within "
                        f"{sites.CLOSE_DRESSING_DISTANCE_WORLD:g} world units of structures; palette, clearance or exits limited placement.")
    if relief_after_world > MAX_CLEARING_RELIEF_WORLD:
        warnings.append(f"Clearing relief {relief_after_world:.1f} world units stays above {MAX_CLEARING_RELIEF_WORLD:g} "
                        "after grading where roads, relief backing or water hold the ground; structures were sited on "
                        "levelable ground, so leave the clearing as it is.")
    if plan.ground.profile is not None and plan.ground.mix is None:
        warnings.append(f"The plate is a worn pad, not {plan.ground.profile.source}'s base mosaic: "
                        f"{', '.join(plan.ground.missing_textures) or 'its textures'} have no unlocked slot "
                        "(paint_from_reference loads the planet palette); rebuild the base once they are loaded.")
    if plan.dropped_clusters:
        warnings.append(f"Dropped {len(plan.dropped_clusters)} dressing clusters that would have closed a base exit.")
    if not plan.approach.joins_road:
        warnings.append(plan.approach.note)
    if plan.plate_radius.fitted_world < plan.plate_radius.requested_world:
        warnings.append(f"Plate radius {plan.plate_radius.requested_world:g} (radius_requested) does not fit inside the playable bounds; "
                        f"used the largest that fits, {plan.plate_radius.fitted_world:g} (radius_fitted).")
    for pad in plan.outbuilding_pads:
        if pad.is_backing_past_relief_cap:
            warnings.append(f"Outbuilding {pad.structure.objectid} (TEAM_{plan.base.team:02d}_{pad.structure.type_suffix}) "
                            f"stands on relief backing at {tuple(round(value) for value in pad.structure.position)} with "
                            f"more relief under its footprint than siting allows a pad ({MAX_OUTBUILDING_SITE_RELIEF_WORLD:g} world "
                            "units), so levelling it cuts into the massif: delete that structure and rebuild the base "
                            "so siting picks its site; never move the base marker.")
    for pad, steepest_degrees in zip(plan.outbuilding_pads, plan.track_steepest_degrees):
        if steepest_degrees is not None and steepest_degrees > slope_map.threshold_degrees():
            warnings.append(f"Outbuilding {pad.structure.objectid} (TEAM_{plan.base.team:02d}_{pad.structure.type_suffix}) "
                            f"has a track climbing {steepest_degrees:.1f} degrees, over the "
                            f"{slope_map.threshold_degrees():.2f}-degree climb limit: ramp it under the limit, or "
                            "delete that structure and rebuild the base so siting grades its track.")
    structure_set_warning: str | None = _describe_structure_set_changes(plan)
    if structure_set_warning is not None:
        warnings.append(structure_set_warning)
    within_range: bool = SHIPPED_BASE_DRESSING_COUNT_RANGE[0] <= len(ids) <= SHIPPED_BASE_DRESSING_COUNT_RANGE[1]
    return ToolResult(
        f"Built base site for team {plan.base.team}: clearing radius {plan.radius_world:g}, {len(ids)} dressing props, "
        f"approach road {plan.approach.note}",
        {"base_id": plan.base.objectid, "team": plan.base.team, "family": plan.family, "planet": plan.planet, "ids": ids,
         "dressing_count": len(ids), "dressing_source": plan.dressing_source,
         "close_dressing_count": close_count, "close_dressing_target": plan.close_dressing_target,
         "close_dressing_distance_world": sites.CLOSE_DRESSING_DISTANCE_WORLD,
         "close_dressing_max_extent_world": sites.CLOSE_DRESSING_MAX_EXTENT_WORLD,
         "shipped_close_dressing_count_range": list(SHIPPED_CLOSE_DRESSING_COUNT_RANGE),
         "close_dressing_within_shipped_range": SHIPPED_CLOSE_DRESSING_COUNT_RANGE[0] <= close_count <= SHIPPED_CLOSE_DRESSING_COUNT_RANGE[1],
         "dressing_types": dict(sorted(Counter(prop.type_name for prop in plan.props).items())),
         "shipped_dressing_count_range": list(SHIPPED_BASE_DRESSING_COUNT_RANGE), "dressing_within_shipped_range": within_range,
         "shipped_dressing_count_range_basis": f"legacy count within {SHIPPED_BASE_DRESSING_RADIUS_WORLD:g} world units of the base marker; close dressing is measured separately",
         "relief_before_world": plan.relief_before_world, "relief_after_world": relief_after_world,
         "approach": [[round(value) for value in point] for point in plan.approach.points], "approach_note": plan.approach.note,
         "approach_joined": plan.approach.joins_road,
         "exit_bearings_degrees": [round(value) for value in plan.exits],
         "pad_contrast": plan.materials.contrast, "contrast_method": "mean_diffuse_rgb",
         "pad_slot_used": plan.materials.pad_slot, "pad_slot_reason": plan.materials.selection_reason,
         "pad_family": plan.pad_family,
         "plate_straight_edge_share": sites.measure_outline_straight_share_ratio(plan.outline),
         # The worn plate's rule; a base painted with the reference's mosaic reports base_ground instead.
         **({} if plan.ground.mix is not None else {
             "solid_core_share_minimum_ratio": sites.PLATE_SOLID_CORE_SHARE_RATIO,
             "edge_band_width_world": sites.PLATE_EDGE_BAND_WIDTH_WORLD,
             "pad_share_target": sites.PLATE_WORN_PAD_SHARE_RATIO}),
         "fringe_slot": plan.materials.fringe_slot,
         # Callers rasterize this outline; rounding can move cells across the painted core boundary.
         "clearing_outline": [list(point) for point in plan.outline], "dropped_clusters": plan.dropped_clusters,
         "approach_drawn": plan.approach.is_drawn,
         "radius_requested": plan.plate_radius.requested_world, "radius_fitted": plan.plate_radius.fitted_world,
         "radius_largest_fitting": plan.plate_radius.largest_world,
         **_report_base_layout(plan),
         "warnings": warnings}, warning="; ".join(warnings) or None)


def _describe_structure_set_changes(plan: BaseSitePlan) -> str | None:
    """One warning for every structure type this base goes without, and why the teams still match."""
    if not (plan.unplaced_structure_types or plan.withheld_structure_types):
        return None
    parts: list[str] = []
    if plan.withheld_structure_types:
        parts.append(f"another team's build dropped {', '.join(plan.withheld_structure_types)}, so this base leaves "
                     "them out too")
    if plan.structure_removals:
        removed: str = ", ".join(f"{removal.type_suffix} (id {removal.objectid}, {removal.owner})"
                                 for removal in plan.structure_removals)
        parts.append(f"no levelable site held {', '.join(plan.unplaced_structure_types)} after a second search, so "
                     f"both teams drop them: removed {removed}")
    elif plan.unplaced_structure_types:
        parts.append(f"no checked levelable site off the backing held {', '.join(plan.unplaced_structure_types)}; "
                     "those structures were not placed, and the other team's build leaves them out too")
    lost_factory_types: list[str] = [suffix for suffix in (*plan.withheld_structure_types, *plan.unplaced_structure_types)
                                  if read_front_profile(f"{CANONICAL_TEAM_PREFIX}{suffix}").role == PRODUCTION_FRONT_ROLE]
    if lost_factory_types:
        # The search already reaches the reference's farthest structure and the buildable radius, and grades a track
        # back to the plate itself, so a factory still lost has no levelable ground there: only new ground helps.
        parts.append(f"{', '.join(sorted(set(lost_factory_types)))} build vehicles, and without them neither team can: do "
                     "not accept this loss. Bases never move after relief, so reshape the ground of the team that "
                     "could not site them: lower the relief backing round the plate or grade a drivable ramp under "
                     "the climb limit beside it, then rebuild both bases")
    return "Both teams get the same structures: " + "; ".join(parts) + "."


def _report_base_ground(plan: BaseSitePlan, document: MapDocument) -> dict[str, object]:
    """The learned ring mixes against the ground now round the marker, measured on the whole ring as the reference's
    were (the plate, the open ground beyond it and whatever the mosaic skipped)."""
    profile: BaseGroundProfile | None = plan.ground.profile
    if profile is None:
        return {"base_ground": None}
    names: tuple[str, ...] = tuple(document.layer_names or ())
    layers: np.ndarray = sites.canonical_texture_layers(document.layers, names)
    rows_world: np.ndarray
    columns_world: np.ndarray
    rows_world, columns_world = np.indices(layers.shape, dtype=np.float64) * shaping.CELL
    distances_world: np.ndarray = np.hypot(columns_world - plan.base.position[0], rows_world - plan.base.position[1])
    rings: list[dict[str, object]] = []
    for ring in profile.rings:
        in_ring: np.ndarray = (distances_world >= ring.inner_world) & (distances_world < ring.outer_world)
        counts: np.ndarray = np.bincount(layers[in_ring], minlength=len(names))
        shares: np.ndarray = counts / max(1, int(counts.sum()))
        rings.append({"ring_world": [ring.inner_world, ring.outer_world],
                      "learned_dominant_share": round(ring.dominant_share_ratio, 3),
                      "painted_dominant_share": round(float(shares.max(initial=0.0)), 3),
                      "learned_textures_over_min_share": ring.mean_textures_over_min_share,
                      "painted_textures_over_min_share": int(np.count_nonzero(
                          shares > BASE_GROUND_MIN_TEXTURE_SHARE_RATIO))})
    return {"base_ground": {"source": profile.source, "painted": plan.ground.mix is not None,
                            "missing_textures": list(plan.ground.missing_textures), "rings": rings,
                            "relief_learned_world": round(profile.relief_world, 1)}}


def _report_base_layout(plan: BaseSitePlan) -> dict[str, object]:
    def describe(structure: TeamStructure) -> dict[str, object]:
        return {"id": structure.objectid, "type": f"TEAM_{plan.base.team:02d}_{structure.type_suffix}",
                "position": [round(value) for value in structure.position],
                "distance_world": round(math.dist(plan.base.position, structure.position))}

    def describe_pad(pad: OutbuildingPad, steepest_degrees: float | None) -> dict[str, object]:
        track_joins: str = pad.track_target if pad.track else f"touches {pad.track_target}"
        return {**describe(pad.structure), "track_joins": track_joins,
                "track_graded": pad.is_track_graded,
                "track_steepest_degrees": None if steepest_degrees is None else round(steepest_degrees, 2)}

    return {"layout_source": plan.layout.source, "core_radius_learned_world": round(plan.layout.core_radius_world),
            "outbuildings": [describe_pad(pad, steepest_degrees) for pad, steepest_degrees
                             in zip(plan.outbuilding_pads, plan.track_steepest_degrees, strict=True)],
            "structures_planned": [describe(structure) for structure in plan.planned_structures],
            "structures_unplaced": list(plan.unplaced_structure_types),
            "structures_withheld": list(plan.withheld_structure_types),
            "structures_removed_from_other_teams": [{"id": removal.objectid, "owner": removal.owner,
                                                     "type": removal.type_suffix} for removal in plan.structure_removals]}


def _prepare_build_base_site(context: AgentContext, arguments: BuildBaseSiteArguments) -> None:
    """build_base_site's prepare hook: read the planet reference's base dressing, approach range, layout and base
    ground into their caches before any undo step opens (reference maps cannot load inside one)."""
    _, planet = _resolve_family(context, arguments)
    if context.game is not None and planet and "dressing_types" not in arguments:
        measure_base_dressing(context, planet)
    read_reference_approach_range(context, planet)
    read_reference_base_layout(context, planet)
    read_reference_base_ground(context, planet)
    read_reference_build_pads(context, planet)
    read_reference_supports(context, planet)
    read_reference_yard(context, planet)


def read_reference_build_pads(context: AgentContext, planet: str | None) -> BuildPadProfile | None:
    """The planet's shipped skirmish map's team build pads, read before build_base_site opens its undo step; None
    without game data or such a map."""
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key not in _BUILD_PAD_CACHE:
        found: tuple[str, MapDocument] | None = open_planet_reference(
            context.game, planet, role, side_world=side_world)
        _BUILD_PAD_CACHE[key] = None if found is None else measure_build_pad_profile(
            found[0], found[1], headless.provider_for(found[1], reference.stock_context(context.game)))
    return _BUILD_PAD_CACHE[key]


def read_reference_supports(context: AgentContext, planet: str | None) -> SupportProfile | None:
    """The planet's shipped skirmish map's team support structures, read like its build pads; None without game data,
    such a map or Team markers on it."""
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key not in _SUPPORT_CACHE:
        found: tuple[str, MapDocument] | None = open_planet_reference(
            context.game, planet, role, side_world=side_world)
        _SUPPORT_CACHE[key] = None if found is None else measure_support_profile(
            found[0], found[1], headless.provider_for(found[1], reference.stock_context(context.game)))
    return _SUPPORT_CACHE[key]


def _place_team_supports(context: AgentContext, base: BaseMarker, exits: tuple[float, ...],
                         profile: SupportProfile | None, seed: int, is_walled_yard: bool) -> SupportReport:
    """Places the support structures the team lacks of its reference team's, at their distances on ground that needs
    no grading (base_support.plan_supports), else, in a walled yard, on a levelled pad (_grade_unplaced_supports);
    placed last, after the plate, dressing, pads and team point, so those are planned as they were before supports
    existed. Only a walled yard grades: relief levelled its floor, so a pad levelled to it joins that floor, while
    elsewhere it would reshape the learned ground round a base."""
    if profile is None:
        # No reference supports were learned (no game data or skirmish map), so none are expected; the report says so.
        return SupportReport(ids=[], reference=[], placed=[], unplaced=[], source=None)
    document: MapDocument = context.document
    wanted: tuple[tuple[str, float], ...] = profile.read_team(base.team)
    missing: list[tuple[str, float]] = list_missing_supports(
        wanted, read_team_supports(document, context.provider, base.team), base.position)
    ground: SupportGround = read_support_ground(document, context.provider, base.team, exits, ROAD_STUB_WIDTH_WORLD,
                                                build_approach_crossable(document, context.provider))
    plan: SupportPlan = plan_supports(missing, ground)
    if is_walled_yard:
        plan = _grade_unplaced_supports(context, base, exits, plan, seed)
    ids: list[int] = []
    for support in plan.planned:
        name: str = f"TEAM_{base.team:02d}_{support.type_suffix}"
        heading_degrees: float = resolve_placement_heading(document, context.provider,
                                                           f"{CANONICAL_TEAM_PREFIX}{support.type_suffix}",
                                                           support.position)
        ids.extend(document.place_objects(context.provider, resolve_type(context, name), [support.position],
                                          headings=[heading_degrees]))
    return SupportReport(ids=ids, reference=[(suffix, round(distance_world)) for suffix, distance_world in wanted],
                         placed=[(support.type_suffix, round(math.dist(base.position, support.position)))
                                 for support in plan.planned],
                         unplaced=[suffix for suffix, _ in plan.unplaced], source=profile.source)


def _grade_unplaced_supports(context: AgentContext, base: BaseMarker, exits: tuple[float, ...], plan: SupportPlan,
                             seed: int) -> SupportPlan:
    """plan with each support it left unplaced on a pad levelled now (mutating the heights) where one keeps the base's
    approach count (_grade_support_site), in plan order."""
    taken: list[PlannedSupport] = list(plan.planned)
    unplaced: list[tuple[str, float]] = []
    for suffix, distance_world in plan.unplaced:
        site: PlannedSupport | None = _grade_support_site(context, base, exits, suffix, distance_world, taken, seed)
        if site is None:
            unplaced.append((suffix, distance_world))
            continue
        taken.append(site)
    return SupportPlan(tuple(taken), tuple(unplaced))


def _grade_support_site(context: AgentContext, base: BaseMarker, exits: tuple[float, ...], suffix: str,
                        distance_world: float, taken: list[PlannedSupport], seed: int) -> PlannedSupport | None:
    """The first of MAX_GRADED_SUPPORT_TRIES gradeable sites whose pad, levelled to its median as an outbuilding pad
    is (structures' footprints and the relief backing held), keeps the base's approach count on the graded ground;
    graded now. None when none does."""
    document: MapDocument = context.document
    ground: SupportGround = read_support_ground(document, context.provider, base.team, exits, ROAD_STUB_WIDTH_WORLD,
                                                build_approach_crossable(document, context.provider))
    held: np.ndarray = ground.backing.copy()
    for footprint in ground.structure_footprints:
        held |= masking.polygon_plane(footprint, held.shape)
    before_count: int = playability.measure_base_approach(
        predict_vehicle_crossable(context, ground.heights_world), team=0, base_world=base.position).approach_count
    radius_world: float = SUPPORT_STRUCTURE_RADII_WORLD[suffix]
    for centre in itertools.islice(list_gradeable_sites(suffix, distance_world, ground, taken),
                                   MAX_GRADED_SUPPORT_TRIES):
        outline: district.Polygon = tuple(
            (centre[0] + radius_world * math.cos(angle), centre[1] + radius_world * math.sin(angle))
            for angle in np.linspace(0.0, math.tau, SUPPORT_PAD_OUTLINE_VERTICES, endpoint=False))
        pad: np.ndarray = masking.polygon_plane(outline, held.shape)
        level: ClearingLevel = ClearingLevel(float(np.median(ground.heights_world[pad])),
                                             radius_world * CLEARING_FALLOFF_RADIUS_RATIO)
        window: shaping.Window | None
        is_steep_left: bool
        window, is_steep_left = _choose_level_window(document, outline, level, seed, held & ~pad, None)
        # A pad whose falloff steepens ground past the climb limit would raise a scarp in the yard; try the next site.
        if is_steep_left:
            continue
        graded_world: np.ndarray = _preview_graded_heights_world(document, window)
        after: playability.BaseApproach = playability.measure_base_approach(
            predict_vehicle_crossable(context, graded_world) & ~pad, team=0, base_world=base.position)
        if after.approach_count != before_count:
            continue
        if window is not None:
            _apply_window(document, window, "Support pad")
        return PlannedSupport(suffix, centre, distance_world)
    return None


def _place_team_build_pads(context: AgentContext, base: BaseMarker,
                           profile: BuildPadProfile | None) -> tuple[list[int], BuildPadReport]:
    """Places the build pads the team lacks of the reference's count at its distances from the marker; returns their
    ids and the report row."""
    if profile is None:
        # No reference pads were learned (no game data or skirmish map), so none are expected; the report says so.
        return [], BuildPadReport(ids=[], reference_count=None, team_count=None, unplaced_count=0, source=None)
    existing: list[sites.Point] = read_team_pad_positions(context.document, context.provider, base.team)
    reach_world: float = max(profile.distances_world) + profile.min_spacing_world
    keep_outs: tuple[sites.KeepOut, ...] = _collect_keep_outs(context, base.position, reach_world, frozenset())
    keep_outs += tuple(sites.KeepOut((float(placed.position[0]), float(placed.position[1])),
                                     BUILD_PAD_OBJECT_CLEARANCE_WORLD)
                       for placed in context.document.objects
                       if math.dist(placed.position[:2], base.position) <= reach_world)
    plan: PadPlan = plan_build_pads(
        profile, PadGround.for_team_bases(context.document, context.provider), base.team, existing, keep_outs,
    )
    ids: list[int] = []
    if plan.positions:
        choice: TemplateChoice = resolve_type(context, find_build_pad_name(base.team))
        ids = list(context.document.place_objects(context.provider, choice, list(plan.positions)))
    return ids, BuildPadReport(ids=ids, reference_count=len(profile.distances_world),
                               team_count=len(existing) + len(ids), unplaced_count=plan.unplaced_count,
                               source=profile.source)


def build_base_site(context: AgentContext, arguments: BuildBaseSiteArguments, *,
                    approach_range: tuple[int, int] | None = None, layout: BaseLayoutProfile | None = None,
                    ground: BaseGroundProfile | None = None, build_pads: BuildPadProfile | None = None,
                    supports: SupportProfile | None = None, yard: ReferenceYard | None = None) -> ToolResult:
    # Planning measures reference maps the prepare hook has cached; this tool owns its transaction and opens the
    # step only for the edits.
    document: MapDocument = context.document
    if not document.script_running:
        _, planet = _resolve_family(context, arguments)
        approach_range = read_reference_approach_range(context, planet)
        layout = read_reference_base_layout(context, planet)
        ground = read_reference_base_ground(context, planet)
        build_pads = read_reference_build_pads(context, planet)
        supports = read_reference_supports(context, planet)
        yard = read_reference_yard(context, planet)
        with document.agent_step(BASE_SITE_UNDO_LABEL):
            return build_base_site(context, arguments, approach_range=approach_range, layout=layout, ground=ground,
                                   build_pads=build_pads, supports=supports, yard=yard)
    if layout is None:
        # Called inside a running script's step, where no reference map can load: the shipped cohort's layout and no
        # learned base ground, as approach_range falls back to the shipped range below.
        layout = read_shipped_layout()
    base: BaseMarker = _find_base_marker(context, arguments)
    owner: str = f"team:{base.team:02d}"
    previous: list[compositions.CompositionRecord] = [record for record in compositions.read_compositions(document)
        if record["kind"] == "base" and record["owner"] == owner]
    compositions.remove_compositions(document, previous)
    layers_before: np.ndarray = document.layers.copy()
    areas_before: list[list[list[float]]] = json.loads(dict(document.sidecar.extra).get(BASE_PLATE_AREAS_KEY, "[]"))
    plan: BaseSitePlan = _plan_base_site(context, arguments, layout, ground,
                                         yard is not None and yard.is_ring_team(base.team))
    _refuse_clearing_wider_than_district_block(document, plan)
    district_ids: list[int] = _find_district_objects_in_clearing(document, plan)
    if district_ids:
        document.delete_objects(district_ids)
    ids: list[int]
    structure_ids: list[int]
    ids, structure_ids, plan = _apply_base_site(context, plan, arguments)
    pad_ids: list[int]
    pad_report: BuildPadReport
    pad_ids, pad_report = _place_team_build_pads(context, plan.base, build_pads)
    # The pads join the base composition, so a rebuild removes and places them again round the new plate.
    compositions.record_composition(document, kind="base", owner=owner, area=[list(point) for point in plan.outline],
        object_ids=ids + pad_ids, layers_before=layers_before, area_key=BASE_PLATE_AREAS_KEY, areas_before=areas_before)
    result: ToolResult = _report_base_site(plan, ids, _measure_relief_world(document, plan.outline)[0])
    result.data["district_objects_removed"] = len(district_ids)
    result.data["structure_ids"] = structure_ids
    result.data["build_pads"] = pad_report
    if pad_report["unplaced_count"]:
        result.data["warnings"].append(
            f"{pad_report['unplaced_count']} of the reference's {pad_report['reference_count']} team build pads found "
            "no flat, Clear ground at their distances: place the rest with place_marker buildpad_position.")
    result.data.update(_report_base_ground(plan, document))
    forest_cells: int = int(np.count_nonzero(find_forest_ground(document)))
    if forest_cells and plan.unplaced_structure_types:
        # Structures never stand on forest ground, so woods closed first take their sites.
        result.data["warnings"].append(
            f"Forest ground closes {forest_cells} cells of this map and structures never stand on it: undo "
            "close_forest_ground, build the bases, then close the forest again.")
    # Not part of the base composition: rebuilding the base keeps the point, as it keeps one the agent placed.
    team_point: TeamPointReport = ensure_team_point(context, plan.base.team, plan.base.position, plan.outline,
        _collect_keep_outs(context, plan.base.position, plan.radius_world * sites.FRINGE_RADIUS_RATIO * EXIT_PROBE_RADIUS_RATIO,
                           frozenset({plan.base.objectid})))
    result.data["team_reinforcement_point"] = team_point
    if team_point["warning"] is not None:
        result.data["warnings"].append(team_point["warning"])
    support_report: SupportReport = (_place_team_supports(context, plan.base, plan.exits, supports, plan.seed,
                                                           plan.is_walled_yard)
                                     if plan.places_structures else
                                     SupportReport(ids=[], reference=[], placed=[], unplaced=[], source=None))
    result.data["supports"] = support_report
    if support_report["unplaced"]:
        result.data["warnings"].append(
            f"{len(support_report['unplaced'])} of the reference's support structures "
            f"({', '.join(support_report['unplaced'])}) found no flat, Clear ground (nor, in a walled yard, a pad whose "
            "levelling keeps the base's approaches) at their distances: place them with "
            "place_object where the team's ground allows.")
    clearing: np.ndarray = masking.polygon_plane(plan.outline, document.heights.shape)
    effective_range: tuple[int, int] = SHIPPED_BASE_APPROACH_COUNT_RANGE if approach_range is None else approach_range
    pocket: PocketReport = measure_base_pocket(document, context.provider, plan.base.team, plan.base.position,
        exits_degrees=read_base_exits(document, plan.base.position, ()), clearing=clearing,
        approach_range=effective_range)
    result.data["pocket"] = pocket
    result.data["warnings"].extend(pocket["warnings"])
    if plan.is_steep_grading_left and _has_failing_route(pocket):
        result.data["warnings"].append(
            "The clearing stands on ground too steep to grade inside the approach ring, even keeping "
            f"{max(CLEARING_KEPT_RELIEF_STEPS_RATIO):.0%} of its relief: some graded ground is past the climb limit. "
            "Bases never move after relief: lower the relief backing round the plate or grade a ramp under the "
            "climb limit, rather than levelling further.")
    result = ToolResult(result.summary, result.data, warning="; ".join(result.data["warnings"]) or None)
    return result


def _has_failing_route(pocket: PocketReport) -> bool:
    """Fewer approaches than the reference's range or a closed road exit. Steep graded ground that closes neither is
    no defect: an earlier forest test printed the steep-grading warning on bases whose every route held."""
    return pocket["approach_count"] < pocket["approach_count_range"][0] or not all(pocket["road_exits_open"])


def _find_overlapping_districts(document: MapDocument, plan: BaseSitePlan) -> list[compositions.CompositionRecord]:
    return [record for record in compositions.read_compositions(document) if record["kind"] == "district"
            and compositions.polygons_overlap(plan.outline, tuple(tuple(point) for point in record["area"]))]


def _refuse_clearing_wider_than_district_block(document: MapDocument, plan: BaseSitePlan) -> None:
    for record in _find_overlapping_districts(document, plan):
        # Districts recorded before the block size was stored fall back to the default minimum block.
        block_world: float = record.get("details", {}).get(DISTRICT_MIN_BLOCK_SIZE_DETAIL, district.DEFAULT_BLOCK_SIZE_WORLD[0])
        # a clearing wider than one block deletes the buildings of the blocks around it.
        if plan.radius_world * DIAMETER_PER_RADIUS > block_world:
            raise AgentToolError(
                f"Base clearing radius {plan.radius_world:g} overlaps a recorded district whose effective minimum block size is "
                f"{block_world:g} world units; a clearing wider than one block deletes the city around it. Put the base on a "
                f"yard block (radius at most {block_world / DIAMETER_PER_RADIUS:g}) or outside the district.")


def _find_district_objects_in_clearing(document: MapDocument, plan: BaseSitePlan) -> list[int]:
    ids_on_clearing: list[int] = []
    existing: dict[int, ObjectInfo] = {placed.objectid: placed for placed in document.objects}
    for record in _find_overlapping_districts(document, plan):
        for object_id in record["object_ids"]:
            placed: ObjectInfo | None = existing.get(object_id)
            # The kernel reuses deleted ids, so only an object matching its recorded proof is the district's.
            is_district_object: bool = (placed is not None and record["object_proofs"].get(str(object_id))
                                        == compositions.composition_object_proof(placed))
            if is_district_object and district.contains_point(plan.outline, placed.position[:2]):
                ids_on_clearing.append(object_id)
    return sorted(ids_on_clearing)


def _measure_sized_type(context: AgentContext, choice: TemplateChoice) -> landmarks.SizedType | None:
    if context.game is not None:
        try:
            extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(
                context.game.data, context.game.catalogue, choice.name)
            # Rendering rotates ALO bounds by +90 degrees before the stored heading.
            return landmarks.SizedType(choice.name, extent.size_y_world, extent.size_x_world)
        except ValueError:
            # An unmeasurable model falls back to its obstacle footprint below.
            pass
    footprint: district.Footprint | None = _resolve_footprint(context, choice)
    if footprint is None:
        return None
    return landmarks.SizedType(choice.name, footprint[0], footprint[1])


def _resolve_sized(context: AgentContext, names: tuple[str, ...],
                   choices: dict[str, TemplateChoice]) -> tuple[landmarks.SizedType, ...]:
    sized: list[landmarks.SizedType] = []
    for name in names:
        choice: TemplateChoice | None = _try_resolve(context, name)
        if choice is None:
            continue
        measured: landmarks.SizedType | None = _measure_sized_type(context, choice)
        if measured is not None:
            choices[choice.name] = choice
            sized.append(measured)
    return tuple(sized)


def _select_planet_names(context: AgentContext, planet: str | None, family: str,
                         names: tuple[str, ...]) -> tuple[str, ...]:
    """The names this game defines that belong on the planet (tools_shelves.select_planet_types: no other planet's
    name, no other family's climate word), in their catalogue order; all of them without a planet, as every planet's
    name would read foreign then (Tatooine's own rock forms too)."""
    if not planet:
        return names
    resolved: dict[str, TemplateChoice] = {name: choice for name in names
                                           if (choice := _try_resolve(context, name)) is not None}
    kept: set[str] = {choice.name.upper() for choice in select_planet_types(context, planet, family, list(names),
                                                                            resolved)}
    return tuple(name for name in names if name.upper() in kept)


def _available_recipes(context: AgentContext, family: str, planet: str | None) -> dict[str, landmarks.LandmarkRecipe]:
    """The family's recipes with a centrepiece this game defines, each holding only the types that belong on the
    planet: an earlier Hoth test's fortress stood on a Geonosis tower."""
    available: dict[str, landmarks.LandmarkRecipe] = {}
    for recipe in landmarks.recipes_for_family(family):
        planet_recipe: landmarks.LandmarkRecipe = replace(
            recipe, centre_types=_select_planet_names(context, planet, family, recipe.centre_types),
            satellite_types=_select_planet_names(context, planet, family, recipe.satellite_types))
        if planet_recipe.centre_types and recipe.kind not in available:
            available[recipe.kind] = planet_recipe
    return available


def list_landmark_kinds(context: AgentContext, arguments: ListLandmarkKindsArguments) -> ToolResult:
    family: str
    planet: str | None
    family, planet = _resolve_family(context, arguments)
    available: dict[str, landmarks.LandmarkRecipe] = _available_recipes(context, family, planet)
    kinds: list[dict[str, object]] = [
        {"kind": recipe.kind, "description": recipe.description, "radius_world": recipe.radius_world,
         "terrain": recipe.terrain, "available": recipe.kind in available}
        for recipe in landmarks.recipes_for_family(family)
    ]
    return ToolResult(f"{len(available)} landmark kinds for the {family} family: {', '.join(available) or 'none'}",
                      {"family": family, "planet": planet, "kinds": kinds, "available": list(available)})


def _measure_unreachable(context: AgentContext) -> set[tuple[int, ...]]:
    report: balance.BalanceReport = balance.report(context.document, context.provider, REACHABILITY_CLASS)
    lost: set[tuple[int, ...]] = {(team, other) for (team, other), value in report.targets.items() if math.isinf(value)}
    lost.update((first, second) for (first, second), value in report.start_pairs.items() if math.isinf(value))
    return lost


def _check_landmark_keep_clear(context: AgentContext, centre: sites.Point, radius_world: float) -> None:
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    reach_world: float = radius_world * LANDMARK_KEEP_CLEAR_RADIUS_RATIO + GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD
    crowded: list[gameplay.Row] = [row for row in report.rows if math.dist(centre, row.position[:WORLD_DIMENSIONS]) < reach_world]
    if crowded:
        names: str = "; ".join(f"{row.name} id {row.objectid} at {tuple(round(value) for value in row.position[:WORLD_DIMENSIONS])}"
                               for row in crowded)
        raise AgentToolError(f"The landmark would crowd gameplay markers within {reach_world:.0f} world units: {names}. "
                             "Move it or lower scale.")


def _find_dry_landmark_site(document: MapDocument, centre: sites.Point, shape_radius_world: float,
                            offset_world: float, lowest_plate_world: float, seed: int) -> sites.Point | None:
    """The nearest site (LANDMARK_SITE_SEARCH_* rings round centre, inside the placement bounds) whose ground puts the
    landmark's plate at or over lowest_plate_world; None when no searched site does."""
    xmin, xmax, ymin, ymax = document.placement_bounds()
    for ring in range(1, LANDMARK_SITE_SEARCH_RING_COUNT + 1):
        distance_world: float = ring * shape_radius_world
        for step in range(LANDMARK_SITE_SEARCH_BEARING_COUNT):
            bearing_radians: float = math.tau * step / LANDMARK_SITE_SEARCH_BEARING_COUNT
            candidate: sites.Point = (centre[0] + distance_world * math.cos(bearing_radians),
                                      centre[1] + distance_world * math.sin(bearing_radians))
            if not (xmin <= candidate[0] <= xmax and ymin <= candidate[1] <= ymax):
                continue
            _relief_world, median_world = _measure_relief_world(
                document, sites.plan_clearing_outline(candidate, shape_radius_world, seed))
            if median_world + offset_world >= lowest_plate_world:
                return candidate
    return None


def _refuse_wet_landmark_plate(document: MapDocument, recipe: landmarks.LandmarkRecipe, centre: sites.Point,
                               shape_radius_world: float, offset_world: float, plate_world: float,
                               level_world: float, seed: int) -> NoReturn:
    """AgentToolError for a landmark plate under the water table plus the pond freeboard, naming the nearest site that
    holds it (_find_dry_landmark_site)."""
    lowest_plate_world: float = level_world + POND_TABLE_FREEBOARD_WORLD
    site: sites.Point | None = _find_dry_landmark_site(document, centre, shape_radius_world, offset_world,
                                                       lowest_plate_world, seed)
    if site is not None:
        remedy: str = (f"Place it at [{site[0]:.0f}, {site[1]:.0f}], the nearest site whose ground holds it, or on "
                       "other higher ground")
    else:
        remedy = (f"No site within {LANDMARK_SITE_SEARCH_RING_COUNT * shape_radius_world:.0f} holds it; place it on "
                  "higher ground")
    raise AgentToolError(
        f"The {recipe.kind}'s {recipe.terrain} ground would stand at {plate_world:.1f}, under the water table "
        f"({level_world:g}) plus the {POND_TABLE_FREEBOARD_WORLD:g} pond freeboard: it would flood as standing water "
        f"no water tool records. {remedy}. Nothing was changed.")


def _shape_landmark_ground(context: AgentContext, recipe: landmarks.LandmarkRecipe, centre: sites.Point,
                           radius_world: float, scale_ratio: float, seed: int) -> None:
    outline: district.Polygon = sites.plan_clearing_outline(centre, radius_world * LANDMARK_SHAPE_RADIUS_RATIO, seed)
    relief_world: float
    median_world: float
    relief_world, median_world = _measure_relief_world(context.document, outline)
    offsets_world: dict[str, float] = {
        landmarks.TERRAIN_MOUND: LANDMARK_MOUND_HEIGHT_WORLD * scale_ratio,
        landmarks.TERRAIN_CRATER: -LANDMARK_CRATER_DEPTH_WORLD * scale_ratio,
        landmarks.TERRAIN_LEVEL: 0.0,
    }
    offset_world: float = offsets_world[recipe.terrain]
    if offset_world == 0.0 and relief_world <= CLEARING_LEVEL_TOLERANCE_WORLD:
        return
    plate_world: float = median_world + offset_world
    level_world: float | None = reference.read_water_level_world(context.document)
    if level_world is not None and plate_world < level_world + POND_TABLE_FREEBOARD_WORLD:
        _refuse_wet_landmark_plate(context.document, recipe, centre, radius_world * LANDMARK_SHAPE_RADIUS_RATIO,
                                   offset_world, plate_world, level_world, seed)
    plateau(context, {"polygon": [list(point) for point in outline], "height": plate_world,
                      "falloff": radius_world * LANDMARK_FALLOFF_RADIUS_RATIO, "seed": seed})


def _measure_axis_offset_world(context: AgentContext, centre: sites.Point) -> float | None:
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    bases: list[sites.Point] = [(float(row.position[0]), float(row.position[1])) for row in report.rows
                                if row.kind is gameplay.Kind.START and row.team is not None]
    if len(bases) < MIN_BASES_FOR_AXIS:
        return None
    return district.distance(centre, bases[0], bases[1])


def _plan_landmark_props(context: AgentContext, recipe: landmarks.LandmarkRecipe, centre: sites.Point, scale_ratio: float,
                         heading: float | None, seed: int, choices: dict[str, TemplateChoice]) -> tuple[landmarks.LandmarkProp, ...]:
    centre_types: tuple[landmarks.SizedType, ...] = _resolve_sized(context, recipe.centre_types, choices)
    if not centre_types:
        raise AgentToolError(f"No {recipe.kind} centrepiece type has a measurable size in this game")
    satellites: tuple[landmarks.SizedType, ...] = _resolve_sized(context, recipe.satellite_types, choices)
    centrepiece: landmarks.SizedType = landmarks.choose_centrepiece(
        centre_types, recipe.radius_world * scale_ratio * LANDMARK_CENTREPIECE_RADIUS_RATIO)
    resolved_heading: float = resolve_placement_heading(
        context.document, context.provider, centrepiece.name, centre, explicit_heading=heading,
        fallback_heading=random.Random(f"{seed}:heading").uniform(0.0, sites.FULL_TURN_DEGREES))
    props: tuple[landmarks.LandmarkProp, ...] = landmarks.plan_landmark(
        recipe, centre, scale_ratio, resolved_heading, centrepiece, satellites, seed)
    xmin, xmax, ymin, ymax = context.document.placement_bounds()
    return tuple(prop for prop in props
                 if all(xmin <= x <= xmax and ymin <= y <= ymax for x, y in prop.footprint))


def place_landmark(context: AgentContext, arguments: PlaceLandmarkArguments) -> ToolResult:
    require_land(context)
    family: str
    planet: str | None
    family, planet = _resolve_family(context, arguments)
    available: dict[str, landmarks.LandmarkRecipe] = _available_recipes(context, family, planet)
    kind: str = arguments["kind"]
    if kind not in available:
        raise AgentToolError(f"Landmark kind {kind!r} is not available for the {family} family in this game; "
                             f"available: {', '.join(available) or 'none'}")
    recipe: landmarks.LandmarkRecipe = available[kind]
    centre: sites.Point = (float(arguments["position"][0]), float(arguments["position"][1]))
    scale_ratio: float = float(arguments.get("scale", 1.0))
    seed: int = int(arguments.get("seed", 0))
    heading: float | None = float(arguments["heading"]) if "heading" in arguments else None
    choices: dict[str, TemplateChoice] = {}
    props: tuple[landmarks.LandmarkProp, ...] = _plan_landmark_props(context, recipe, centre, scale_ratio, heading, seed, choices)
    radius_world: float = max(recipe.radius_world * scale_ratio,
                              max(math.dist(centre, corner) for prop in props for corner in prop.footprint))
    _check_landmark_keep_clear(context, centre, radius_world)
    unreachable_before: set[tuple[int, ...]] = _measure_unreachable(context)
    _shape_landmark_ground(context, recipe, centre, radius_world, scale_ratio, seed)
    if "texture_slot" in arguments:
        ground: district.Polygon = sites.plan_clearing_outline(centre, radius_world * LANDMARK_SHAPE_RADIUS_RATIO, seed + 1)
        paint_texture(context, {"slot": arguments["texture_slot"], "polygon": [list(point) for point in ground], "seed": seed})
    ids: list[int] = _place_planned(context, props, choices)
    newly_blocked: set[tuple[int, ...]] = _measure_unreachable(context) - unreachable_before
    if newly_blocked:
        raise AgentToolError(f"The {kind} would block ground paths {sorted(newly_blocked)} (team, object id) for "
                             f"{REACHABILITY_CLASS}; nothing was changed. Move it off the lane or lower scale.")
    record_landmark(context.document, kind, ids, radius_world)
    warnings: list[str] = []
    xmin, xmax, ymin, ymax = context.document.placement_bounds()
    axis_offset_world: float | None = _measure_axis_offset_world(context, centre)
    minimum_offset_world: float = min(xmax - xmin, ymax - ymin) * MIN_LANDMARK_AXIS_OFFSET_SIDE_RATIO
    if axis_offset_world is not None and axis_offset_world < minimum_offset_world:
        warnings.append(f"The landmark sits {axis_offset_world:.0f} world units from the base-to-base axis; move it at least "
                        f"{minimum_offset_world:.0f} off the axis so the two halves cannot match.")
    return ToolResult(
        f"Placed {kind} landmark: {len(ids)} objects, radius {radius_world:.0f} world units",
        {"kind": kind, "family": family, "planet": planet, "ids": ids, "radius_world": radius_world,
         "centrepiece": props[0].type_name if props else None,
         "per_type_counts": dict(sorted(Counter(prop.type_name for prop in props).items())),
         "terrain": recipe.terrain, "warnings": warnings})


class BuildBaseSiteArguments(TypedDict, total=False):
    """The build_base_site tool's arguments (schema in register_site_tools): all optional."""
    team: int
    base_id: int
    radius: float
    pad_slot: int
    preserve_pad_slot: bool
    fringe_slot: int
    road_slot: int
    structures: bool
    dressing_types: list[WeightedType]
    dressing_count: int
    seed: int
    planet: str
    family: Family


class ListLandmarkKindsArguments(TypedDict, total=False):
    """The list_landmark_kinds tool's arguments (schema in register_site_tools): all optional."""
    planet: str
    family: Family


class _PlaceLandmarkArgumentsRequired(TypedDict):
    """The keys place_landmark's schema requires."""
    kind: str
    position: list[float]


class PlaceLandmarkArguments(_PlaceLandmarkArgumentsRequired, total=False):
    """The place_landmark tool's optional arguments, over the required base (schema in register_site_tools)."""
    scale: float
    heading: float
    texture_slot: int
    seed: int
    planet: str
    family: Family


def register_site_tools() -> None:
    weighted_type: dict[str, object] = {
        "type": "object", "additionalProperties": False, "required": ["type"],
        "properties": {"type": {"type": "string", "description": "Catalogue object type name."},
                       "weight": {"type": "number", "exclusiveMinimum": 0, "description": "Relative weight; default 1."}}}
    family_properties: dict[str, object] = {
        "planet": {"type": "string", "description": "Shipped planet tag choosing the style family; default the map's planet_name."},
        "family": {"type": "string", "enum": list(landmarks.FAMILIES),
                   "description": "Style family; overrides planet."},
    }
    register(ToolSpec(
        "build_base_site", "Build base site",
        "Frame a team base in one undoable step: a clearing graded to the planet reference's base relief, its falloff "
        "widened (never into the base's approach ring) and then more of its relief kept until no ground is steepened "
        "past the climb limit (no plateau call is needed afterwards), "
        "a marker-following irregular plate painted with the reference's own base ground: per ring of "
        f"{', '.join(f'{inner:g}-{outer:g}' for inner, outer in zip(BASE_GROUND_RING_EDGES_WORLD,
                                                                  BASE_GROUND_RING_EDGES_WORLD[1:]))} "
        "world units from the marker, its dominant texture at the learned share and its other textures (pavement "
        "included, as patches, though never as pad_slot on a natural planet) in patches at theirs, reported as "
        "base_ground. Without the reference's base textures loaded the plate is a worn pad of pad_slot with a solid "
        f"core of at least {sites.PLATE_SOLID_CORE_SHARE_RATIO:.0%} and wear in an outer "
        f"{sites.PLATE_EDGE_BAND_WIDTH_WORLD:g}-unit band. One narrowing worn band "
        "toward each exit, an approach road connection "
        f"({ROAD_STUB_WIDTH_WORLD:g} wide) to the nearest stored road path or road track within "
        f"{MAX_ROAD_SEARCH_WORLD:g} world units (none when stored roads already reach the plate; road_slot paint only on a "
        "map with no stored roads), and perimeter dressing clusters taken from the props around the planet's shipped "
        f"bases (shipped dressed bases carry {SHIPPED_BASE_DRESSING_COUNT_RANGE[0]}-{SHIPPED_BASE_DRESSING_COUNT_RANGE[1]} props, median {DEFAULT_BASE_DRESSING_COUNT}; the perimeter count grows with plate area). "
        "The plate holds the team structures within the reference's learned core radius that fit under it; every farther "
        "structure gets its own small worn, levelled pad and a wheel track to the plate or the nearest stored road, so no "
        "structure is refused for distance; an outbuilding this call sites gets a track routed over levelable ground "
        "and graded under the climb limit back to the plate, and outbuildings report each track's steepest grade. "
        "structures true also places the reference's team structure types the team "
        "lacks, largest first, at distances drawn from the reference's measured distribution (both teams get the same "
        "set: a type another team's build dropped is left out, and a type another team holds that finds no site is "
        "searched for again, then dropped from both teams with one warning): core types under the "
        "plate before it is drawn, the rest on their own pads beyond it, on levelable ground off the relief backing, "
        "road paint and forest ground, clear of each exit's road corridor; structures already placed are kept. "
        "structures true then also places the support structures (power generators, research facilities, base shields, "
        "turbolaser positions) of the reference team in the same place in team order, at that team's distances, on "
        "flat Clear ground that keeps the approach count, reported as supports (a warning lists any unplaced). When "
        "the reference's yards are walled (Hoth), core pads may share the levelled yard floor with the plate and base "
        "rocks move to the wall's foot. "
        "Small planet-family props dress the plate beside structures at the shipped close-dressing count; build pads, spawns and structures stay clear. Planned road exits stay open (three seeded exits without roads), and clusters that "
        "would close one in the reachability path search are dropped. Edits no terrain beyond the clearing: the pocket result verifies the backing seated by relief: learned approach count, ring openness, road exits in open runs and generated backing cells cut by the clearing. Failed checks report not_at_g4. On a tier map the clearing "
        "joins its nearest flat level and meets the ground over the map's own level-edge run; stored road paint "
        "outside the plate's solid core is kept. Automatically selects the best contrasting loaded paving/dirt slot when diffuse RGB pad contrast falls below "
        "the shipped minimum, excluding concrete01, landing and pad texture names. Urban bases prefer the recorded district pavement and weight close dressing toward rubble, debris and half-walls; preserve_pad_slot keeps the requested material. Returns pad_slot_used and the reason. Plate areas are protected from subsequent agent "
        "auto_paint and paint_texture unless include_protected is true. Calling again for the same team replaces its own props, wheel-track paint and plate record in one undo step. "
        "Unless the team already has one, stands its Team_NN reinforcement point (its only drop point and unit cap at game start) on open Clear base-edge ground "
        "facing the field, outside its structures' drop-ring crowding; team_reinforcement_point reports its id, or a warning when no ground qualifies. "
        f"A radius that does not fit the playable bounds is cut to the largest that does (radius_fitted); below {MIN_FITTED_CLEARING_RADIUS_WORLD:g} it refuses once, naming the marker position where a minimum plate fits and whether moving there would cut relief backing. A clearing overlapping a recorded district must be no wider than the district's effective minimum block size (put the base on a yard block or outside the district); district objects on the clearing are removed and counted in district_objects_removed. Plan lanes first so the stub can join one.",
        {"type": "object", "additionalProperties": False, "properties": {
            "team": {"type": "integer", "minimum": 0, "description": "Team_NN of the base marker; default 0."},
            "base_id": {"type": "integer", "minimum": 0, "description": "Object id of the base marker instead of team."},
            "radius": {"type": "number", "minimum": MIN_BASE_RADIUS_WORLD, "maximum": MAX_BASE_RADIUS_WORLD,
                       "description": f"Clearing radius in world units; default {DEFAULT_BASE_RADIUS_WORLD:g} or what holds the core structures, cut to fit."},
            "pad_slot": {"type": "integer", "minimum": 0, "description": "Optional base plate slot; default the reference's dominant base texture (omit it to paint the reference's base ground as learned). A requested slot takes the dominant texture's place in every ring, and is replaced automatically with the best contrasting loaded paving/dirt slot below the shipped contrast minimum."},
            "preserve_pad_slot": {"type": "boolean", "description": "Keep the requested pad_slot even below the shipped contrast minimum; default false."},
            "fringe_slot": {"type": "integer", "minimum": 0, "description": "Worn plate blend and outer soft fringe patches. Default an unlocked loaded slot distinct from pad and surrounding dominant ground when available."},
            "road_slot": {"type": "integer", "minimum": 0, "description": "Texture slot for the approach connection, tapered exit bands and outbuilding tracks; the approach defaults to the selected pad, bands and tracks to fringe_slot. On a map with no stored roads, painted vertices also count as roads to join."},
            "structures": {"type": "boolean", "description": "Also place the reference's team structure types the team lacks; default false."},
            "dressing_types": {"type": "array", "minItems": 1, "items": weighted_type,
                               "description": "Optional palette replacing the shipped base dressing."},
            "dressing_count": {"type": "integer", "minimum": 0, "maximum": MAX_BASE_DRESSING_COUNT,
                               "description": "Optional prop count; default from the planet's shipped bases."},
            "seed": {"type": "integer", "description": "Deterministic layout seed; default 0."},
            **family_properties}},
        True, build_base_site, transaction="own", prepare=_prepare_build_base_site))
    register(ToolSpec(
        "list_landmark_kinds", "List landmark kinds",
        "List the landmark kinds for the planet's style family and whether this game defines their props.",
        {"type": "object", "additionalProperties": False, "properties": dict(family_properties)},
        False, list_landmark_kinds))
    register(ToolSpec(
        "place_landmark", "Place landmark",
        "Compose one landmark in one undoable step from the planet family's catalogue (ruin field, crashed ship, rock "
        "formation, monument or fortress), sized to read from the game camera, with terrain shaping where natural "
        "(mound, crater or levelled ground). Kinds unavailable for the planet refuse with the available list. Refuses "
        "near gameplay markers and when the balance path search finds a newly blocked route. Put it off the "
        "base-to-base axis.",
        {"type": "object", "additionalProperties": False, "required": ["kind", "position"], "properties": {
            "kind": {"type": "string", "description": "Landmark kind; see list_landmark_kinds."},
            "position": {**POINT_SCHEMA, "description": "Landmark centre [x, y] in world units."},
            "scale": {"type": "number", "minimum": MIN_LANDMARK_SCALE_RATIO, "maximum": MAX_LANDMARK_SCALE_RATIO,
                      "description": "Size ratio; default 1 (about 500 world units across)."},
            "heading": {"type": "number", "description": "Explicit stored centrepiece heading in degrees; omitted auto-faces a structure. Natural props use the seed."},
            "texture_slot": {"type": "integer", "minimum": 0, "description": "Optional ground texture under the landmark."},
            "seed": {"type": "integer", "description": "Deterministic layout seed; default 0."},
            **family_properties}},
        True, place_landmark))
