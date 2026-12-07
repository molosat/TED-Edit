"""Draped streams: a River that carve_path lays over ground its level bed cannot hold (tiers, long falls).

Shipped river ribbons ride dry ground above the water table (Dantooine, Bothawui, Mandalore, Naboo: 0.95-1.0 of their
length); the table floods only basins. So when the ground along a River's course spans more than the level bed allows,
carve_path drapes it instead: a shallow swale that follows the ground, the ribbon laid on it, slope-coded passability
and waterfall tracks where it drops a tier. This module owns learning that look (the planet reference's river and
waterfall tracks, else the planet family's; every River's ribbon texture and properties from the planet reference's
main ribbon), deciding when a River drapes, the swale recipe, keeping the cut out of
standing water, the end rule, the ribbon's widths and lift, the waterfall tracks and the recorded waterfall sites.
It does not apply the carve (carve_path does) and never sets or moves the water table (tools_water and the tier
basin own it).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import json
import math
import struct
from typing import Any, TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import fields, kernel, paths, shaping, terrain_noise
from tededit.agent.authoring import landmarks, water_profile
from tededit.document import MapDocument, PathPlan
from tededit.gamedata import GameData
from tededit.terrain import sample_heights
from tededit.agent.authoring.tier_profile import TierProfile

from . import layer_profiles, reference
from .registry import AgentContext, AgentToolError

# A River drapes when the low ground along its bent course (this percentile of the course's ground) lies further under
# the course's median ground than the level bed's table may drop (tools_water.MAX_RIVER_TABLE_DROP_POND_DEPTHS pond
# depths): that ground floods or its bed is refused. Heaps above the median are what the level bed cuts through, so
# they do not count. The Endor forest courses' low tenth lies 0 and 4.7 under their medians (pond depth 20.2),
# an earlier Dantooine test's tier course 50 (a 70 tier spacing).
COURSE_LOW_GROUND_PERCENT = 10.0
COURSE_MIDDLE_GROUND_PERCENT = 50.0
# Track texture names that mark a river ribbon and a waterfall (shipped W_River_12, W_waterfall_01).
RIVER_TEXTURE_NAME_PART = "river"
WATERFALL_TEXTURE_NAME_PART = "waterfall"
# The swale's carve is the learned rise at the outermost offset (water_profile.RIBBON_SWALE_OFFSETS_WORLD); its bank
# is fitted so the rise at the middle offset matches too, its bed is the ribbon's own width.
SWALE_FIT_OFFSET_INDEX = 1
SWALE_BANK_FIT_STEPS = 40
# A stream that ends in standing water runs this far into it at the table (shipped Dantooine's ribbon, 130).
STANDING_WATER_OVERLAP_WORLD = 130.0
# A stream end within this distance of the map edge leaves the map.
MAP_EDGE_END_TOLERANCE_WORLD = 2 * shaping.CELL
# A stream's high end is high ground when it stands at or over this percentile of the course's ground.
HIGH_GROUND_END_PERCENT = 75.0
# A waterfall stands where the course passes from one learned tier level down to a lower one (the sunk basin one
# spacing under the lowest counted tier among them, tier_profile's rule for water on tiers) and falls more than this
# share of the tier spacing within the fall run there (shipped Dantooine falls 91 within 140 at its one tier drop).
# The course's ground is read as the nearest level; a level holds the course only over a run this long, so heaps on a
# level and dips in it do not count as drops.
WATERFALL_DROP_SPACING_RATIO = 0.5
WATERFALL_RUN_WORLD = 140.0
MIN_LEVEL_RUN_WORLD = 2 * WATERFALL_RUN_WORLD
# Shipped Dantooine's two waterfall tracks run side by side a few world units apart (2-20 between their midpoints),
# three points each: top, lip and foot.
WATERFALL_TRACK_SPACING_WORLD = 10.0
WATERFALL_TRACK_POINT_COUNT = 3
# The waterfall track properties carried from the learned tracks; the others are counts or read-only.
WATERFALL_COPIED_PROPERTIES: tuple[str, ...] = (
    "u_scroll", "v_scroll", "opacity", "start_opacity", "end_opacity", "z_adjust", "u_stretch", "edge1_opacity",
    "edge2_opacity", "segment_width", "clamp_u", "clamp_v")
# The ribbon properties a River copies from its planet reference's main river track (shipped
# Dantooine's W_River_12 scrolls at -0.33 and lifts 2, where the family table's Naboo look scrolls at -0.61 and lifts
# none); the others are counts, widths or read-only.
RIBBON_COPIED_PROPERTIES: tuple[str, ...] = (
    "u_scroll", "u_stretch", "z_adjust", "opacity", "start_opacity", "end_opacity", "edge1_opacity", "edge2_opacity")
# The kernel refuses a z_adjust under this.
MIN_TRACK_LIFT_WORLD = 0.0
# carve_path records the waterfalls it laid per draped River, so dressing bound to a waterfall can
# find them; a River forgotten later drops its sites (read_recorded_waterfall_sites).
WATERFALL_SITES_SIDECAR_KEY = "agent_waterfall_sites_v1"
# The families a planet without its own or its family's river track learns a stream from: every family but the urban
# canals (Mandalore's ribbons are 179-wide straight channels on paving).
NATURAL_STREAM_FAMILIES: tuple[str, ...] = tuple(family for family in landmarks.FAMILIES
                                                 if family != landmarks.FAMILY_URBAN)
DRAPED_STREAM_PASSABILITY = "Off"
DRAPED_STREAM_GRADE = paths.GRADE_FOLLOW_TERRAIN
TRACK_POINT_XY_COUNT = 2


@dataclass(frozen=True)
class WaterfallStyle:
    """One learned waterfall track's look: texture, point widths from top to foot, properties and length."""
    texture: str
    widths_world: tuple[float, ...]
    properties: dict[str, Any]
    length_world: float


@dataclass(frozen=True)
class LearnedStream:
    """What a draped stream copies: the ribbon profile, the waterfall styles (empty without a learned waterfall),
    the planet reference's tier levels a waterfall drops between (empty off tier references) and the source."""
    ribbon: water_profile.RibbonProfile
    waterfalls: tuple[WaterfallStyle, ...]
    tier_levels_world: tuple[float, ...]
    source: str


@dataclass(frozen=True)
class RibbonStyle:
    """A River ribbon's texture and the track properties set on it, and where they came from. is_held_at_table: no
    ribbon point is written under the water table, as on the planet reference's own ribbons (shipped ribbons ride at
    or above their table, a review)."""
    texture: str
    properties: dict[str, float]
    source: str
    is_held_at_table: bool


@dataclass(frozen=True)
class FallSite:
    """A waterfall on a draped stream: where its fall run starts and ends along the course (arc world units)."""
    top_along_world: float
    foot_along_world: float
    drop_world: float


class RecordedWaterfallSite(TypedDict):
    """A waterfall site as WATERFALL_SITES_SIDECAR_KEY stores it: its River, the fall run's top and foot (world x, y),
    its drop and how many waterfall tracks it holds."""
    path: str
    top: list[float]
    foot: list[float]
    drop_world: float
    tracks: int


# The learned ribbons and waterfalls per game install and (planet, side): measured once, never serialized.
_LEARNED_STREAMS: WeakKeyDictionary[GameData, dict[tuple[str, str, float], LearnedStream | None]] = WeakKeyDictionary()
# The planet reference's ribbon style per game install and (planet, side), measured once, never serialized.
_REFERENCE_RIBBON_STYLES: WeakKeyDictionary[GameData, dict[tuple[str, str, float], RibbonStyle | None]] = (
    WeakKeyDictionary())


def is_draped_stream(recipe: paths.Recipe) -> bool:
    """A River stored with its ribbon but no river rule: carve_path drapes it, its water a ribbon on dry ground."""
    return recipe.track == paths.RIVER_TRACK and recipe.passability == DRAPED_STREAM_PASSABILITY


def is_course_beyond_level_bed(course_ground_world: np.ndarray, pond_depth_world: float) -> bool:
    """Whether the course's low ground lies further under its middle than a level bed under one table can hold."""
    from .tools_water import MAX_RIVER_TABLE_DROP_POND_DEPTHS  # deferred: tools_water imports tools_terrain

    low_world, middle_world = np.percentile(course_ground_world, (COURSE_LOW_GROUND_PERCENT,
                                                                  COURSE_MIDDLE_GROUND_PERCENT))
    return float(middle_world - low_world) > pond_depth_world * MAX_RIVER_TABLE_DROP_POND_DEPTHS


def _list_river_tracks(document: MapDocument) -> list[Any]:
    """The map's kernel river tracks (W_River_* textures) with a drawn span, in track order."""
    return [track for track in document.tracks or ()
            if RIVER_TEXTURE_NAME_PART in str(track.texture).casefold() and len(track.points) >= 2]


def read_ribbon_tracks(document: MapDocument) -> list[water_profile.RibbonTrack]:
    """The map's river tracks (W_River_* textures), in track order."""
    return [water_profile.RibbonTrack(np.asarray(track.points, dtype=np.float64), tuple(track.widths),
                                      float(dict(track.properties)["z_adjust"]))
            for track in _list_river_tracks(document)]


def _measure_track_length_world(track: Any) -> float:
    xy: np.ndarray = np.asarray(track.points, dtype=np.float64)[:, :TRACK_POINT_XY_COUNT]
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def _read_waterfall_styles(document: MapDocument) -> tuple[WaterfallStyle, ...]:
    """The look of each of the map's waterfall tracks (W_waterfall_* textures)."""
    styles: list[WaterfallStyle] = []
    for track in document.tracks or ():
        if WATERFALL_TEXTURE_NAME_PART not in str(track.texture).casefold():
            continue
        stored: dict[str, Any] = dict(track.properties)
        properties: dict[str, Any] = {name: stored[name] for name in (*WATERFALL_COPIED_PROPERTIES, "display_flags")}
        styles.append(WaterfallStyle(str(track.texture), tuple(track.widths), properties,
                                     _measure_track_length_world(track)))
    return tuple(styles)


def _measure_learned_stream(documents: list[MapDocument], source: str) -> LearnedStream | None:
    """The ribbon profile over the documents' river tracks (each measure's median over the maps) and their waterfall
    styles, with no tier levels yet; None without a river track."""
    profiles: list[water_profile.RibbonProfile] = []
    waterfalls: list[WaterfallStyle] = []
    for document in documents:
        heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
        profile: water_profile.RibbonProfile | None = water_profile.measure_ribbon_profile(
            read_ribbon_tracks(document), heights_world, document.passability)
        if profile is not None:
            profiles.append(profile)
            waterfalls.extend(_read_waterfall_styles(document))
    if not profiles:
        return None
    pooled: water_profile.RibbonProfile = water_profile.RibbonProfile(
        width_world=tuple(float(value) for value in np.median([item.width_world for item in profiles], axis=0)),
        swale_depths_world=tuple(float(value) for value in
                                 np.median([item.swale_depths_world for item in profiles], axis=0)),
        clear_share=float(np.median([item.clear_share for item in profiles])),
        lift_world=float(np.median([item.lift_world for item in profiles])))
    return LearnedStream(pooled, tuple(waterfalls), (), source)


def _read_tier_levels_world(context: AgentContext) -> tuple[float, ...]:
    """The planet reference's tier level heights, lowest first; () where the reference (or the pool) is not tiered."""
    targets: layer_profiles.LayerTargets = layer_profiles.read_layer_targets(context)[0]
    tiers: TierProfile | None = targets.reference.tiers if targets.reference is not None else None
    return tiers.level_heights_world if tiers is not None and tiers.tier_count > 1 else ()


def _open_family_references(context: AgentContext, families: tuple[str, ...], side_world: float) -> list[MapDocument]:
    """The role's map nearest side_world for each planet in the requested families."""
    from .tools_terrain import open_planet_reference  # deferred: tools_terrain imports this module

    assert context.game is not None, "streams are learned from a configured game"
    role: str = layer_profiles.read_document_role(context.document)
    campaign_rows: list[Mapping[str, Any]] | None = (
        layer_profiles.read_pool_rows(context.game, role) if role == layer_profiles.ROLE_CAMPAIGN else None)
    members: list[MapDocument] = []
    for member_planet, member_family in landmarks.PLANET_FAMILIES.items():
        member: tuple[str, MapDocument] | None = (
            open_planet_reference(
                context.game, member_planet, role, side_world=side_world, campaign_rows=campaign_rows)
            if member_family in families else None)
        if member is not None:
            members.append(member[1])
    return members


def _measure_planet_stream(context: AgentContext, planet: str, side_world: float) -> LearnedStream | None:
    """The planet reference's river and waterfall tracks, else those of its family's shipped skirmish maps, else
    those of every natural family (NATURAL_STREAM_FAMILIES: Hoth's frozen family ships no river track)."""
    from .tools_terrain import open_planet_reference  # deferred: tools_terrain imports this module

    assert context.game is not None, "streams are learned from a configured game"
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, layer_profiles.read_document_role(context.document), side_world=side_world)
    learned: LearnedStream | None = (_measure_learned_stream([found[1]], f"planet reference {found[0]}")
                                     if found is not None else None)
    family: str | None = landmarks.family_for_planet(planet)
    if learned is None and family is not None:
        learned = _measure_learned_stream(_open_family_references(context, (family,), side_world),
                                          f"family {family} pool")
    if learned is None:
        learned = _measure_learned_stream(_open_family_references(context, NATURAL_STREAM_FAMILIES, side_world),
                                          "natural families pool")
    return learned


def read_learned_stream(context: AgentContext) -> LearnedStream | None:
    """The planet reference's ribbons and waterfalls, else the pool of the planet family's shipped skirmish maps, with
    the reference's tier levels; None without game data or any river track to learn from."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    measured: dict[tuple[str, str, float], LearnedStream | None] = _LEARNED_STREAMS.setdefault(context.game.data, {})
    key: tuple[str, str, float] = (layer_profiles.read_document_role(context.document), planet.casefold(), side_world)
    if key not in measured:
        measured[key] = _measure_planet_stream(context, planet, side_world)
    learned_stream: LearnedStream | None = measured[key]
    if learned_stream is None:
        return None
    return replace(learned_stream, tier_levels_world=_read_tier_levels_world(context))


def _measure_main_ribbon_style(document: MapDocument, source: str) -> RibbonStyle | None:
    """The style of the document's longest river track (its main ribbon); None without a river track."""
    ribbons: list[Any] = _list_river_tracks(document)
    if not ribbons:
        return None
    main: Any = max(ribbons, key=_measure_track_length_world)
    stored: dict[str, Any] = dict(main.properties)
    return RibbonStyle(str(main.texture), {name: float(stored[name]) for name in RIBBON_COPIED_PROPERTIES}, source,
                       is_held_at_table=True)


def read_reference_ribbon_style(context: AgentContext) -> RibbonStyle | None:
    """The planet reference's main river ribbon style (texture and RIBBON_COPIED_PROPERTIES); None without game data,
    a planet reference or a river track on it. No family pool: a family's ribbons differ per planet (Naboo's
    W_River_07 against Dantooine's W_River_12), so carve_path falls back to its family table instead."""
    from .tools_terrain import open_planet_reference  # deferred: tools_terrain imports this module

    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    measured: dict[tuple[str, str, float], RibbonStyle | None] = _REFERENCE_RIBBON_STYLES.setdefault(context.game.data, {})
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[str, str, float] = (role, planet.casefold(), side_world)
    if key not in measured:
        found: tuple[str, MapDocument] | None = open_planet_reference(
            context.game, planet, role, side_world=side_world)
        measured[key] = (_measure_main_ribbon_style(found[1], f"planet reference {found[0]}")
                         if found is not None else None)
    return measured[key]


def orient_downstream(document: MapDocument, points: tuple[tuple[float, float], ...]
                      ) -> tuple[tuple[float, float], ...]:
    """points from their higher end, so the ribbon's scroll and the waterfalls run downhill."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    ends: np.ndarray = np.asarray(points, dtype=np.float64)[[0, -1]]
    start_world, end_world = sample_heights(world, ends[:, 0], ends[:, 1])
    return points[::-1] if end_world > start_world else points


def _fit_swale_bank_world(carve_world: float, rise_world: float, offset_world: float, bed_radius_world: float) -> float:
    """The bank over which the corridor's smoothstep falloff leaves the ground rise_world over the bed at offset_world
    (rise = carve x (1 - falloff)); the bisection runs on the falloff's own variable t (1 at the bed edge)."""
    target_weight: float = float(np.clip(1.0 - rise_world / carve_world, 0.0, 1.0))
    low_t, high_t = 0.0, 1.0
    for _ in range(SWALE_BANK_FIT_STEPS):
        middle_t: float = (low_t + high_t) / 2
        if middle_t * middle_t * (3.0 - 2.0 * middle_t) < target_weight:
            low_t = middle_t
        else:
            high_t = middle_t
    run_world: float = max(offset_world - bed_radius_world, shaping.CELL)
    return min(run_world / max(1.0 - low_t, np.finfo(float).eps), paths.RANGES["bank"][2])


def build_swale_recipe(recipe: paths.OrganicRecipe, ribbon: water_profile.RibbonProfile) -> paths.OrganicRecipe:
    """recipe as a draped swale: the ribbon's width, the learned rise at the outermost offset as its carve and a bank
    fitted to the rise at the middle offset, following the ground, with the ribbon and no river rule."""
    width_world: float = max(ribbon.width_world[1], paths.RANGES["width"][1])
    carve_world: float = max(ribbon.swale_depths_world[-1], 0.0)
    if carve_world <= 0.0:
        bank_world: float = recipe.bank
    else:
        bank_world = _fit_swale_bank_world(carve_world, ribbon.swale_depths_world[SWALE_FIT_OFFSET_INDEX],
                                           water_profile.RIBBON_SWALE_OFFSETS_WORLD[SWALE_FIT_OFFSET_INDEX],
                                           width_world * paths.DIAMETER_TO_RADIUS_RATIO)
    return replace(recipe, width=width_world, bank=bank_world, carve=carve_world, grade=DRAPED_STREAM_GRADE,
                   passability=DRAPED_STREAM_PASSABILITY)


def end_in_standing_water(document: MapDocument, points: tuple[tuple[float, float], ...]
                          ) -> tuple[tuple[float, float], ...]:
    """points (from the high end) cut STANDING_WATER_OVERLAP_WORLD past where the course last enters standing water,
    when it stays in it to its end: the stream ends in the basin, its ribbon not drawn across it under the table."""
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None:
        return points
    curve, arc = paths.curve_of(points)
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    is_wet: np.ndarray = np.asarray(sample_heights(world, curve[:, 0], curve[:, 1])) < level_world
    if not is_wet[-1] or is_wet.all():
        return points
    entry_index: int = int(np.flatnonzero(~is_wet)[-1]) + 1
    cut_world: float = float(arc[entry_index]) + STANDING_WATER_OVERLAP_WORLD
    if cut_world >= arc[-1]:
        return points
    vertex_along: np.ndarray = arc[np.argmin(np.linalg.norm(curve[None, :, :] - np.asarray(points)[:, None, :],
                                                             axis=2), axis=1)]
    kept: list[tuple[float, float]] = [point for point, along in zip(points, vertex_along) if along < cut_world]
    cut_point: tuple[float, float] = (float(np.interp(cut_world, arc, curve[:, 0])),
                                      float(np.interp(cut_world, arc, curve[:, 1])))
    return (*kept, cut_point)


def _is_at_map_edge(point: np.ndarray, shape: tuple[int, int]) -> bool:
    max_world: np.ndarray = (np.asarray(shape[::-1], dtype=np.float64) - 1) * shaping.CELL
    return bool(np.any(point <= MAP_EDGE_END_TOLERANCE_WORLD)
                or np.any(point >= max_world - MAP_EDGE_END_TOLERANCE_WORLD))


def refuse_stranded_stream(document: MapDocument, points: tuple[tuple[float, float], ...]) -> None:
    """AgentToolError unless the stream (points from its high end) starts at a map edge or on high ground and ends in
    standing water or at a map edge: a stream ending on dry ground mid-map reads as a stub (an earlier Dantooine test's 2.8 km
    River stopped at [2420, 2750])."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    curve: np.ndarray = paths.curve_of(points)[0]
    ground_world: np.ndarray = np.asarray(sample_heights(world, curve[:, 0], curve[:, 1]))
    level_world: float | None = reference.read_water_level_world(document)
    shape: tuple[int, int] = document.heights.shape
    is_foot_in_water: bool = level_world is not None and float(ground_world[-1]) < level_world
    if not (_is_at_map_edge(curve[-1], shape) or is_foot_in_water):
        raise AgentToolError(
            f"This stream ends on dry ground at [{curve[-1][0]:.0f}, {curve[-1][1]:.0f}], mid-map: a stream runs from "
            "a map edge or high ground down to standing water or another map edge, as shipped streams do. Extend its "
            "lower end to a map edge or into a basin under the water table.")
    is_source_high: bool = float(ground_world[0]) >= float(np.percentile(ground_world, HIGH_GROUND_END_PERCENT))
    if not (_is_at_map_edge(curve[0], shape) or is_source_high):
        raise AgentToolError(
            f"This stream starts at [{curve[0][0]:.0f}, {curve[0][1]:.0f}] on ground ({ground_world[0]:.0f}) under "
            f"most of its own course: a stream rises at a map edge or on high ground. Start it at a map edge or on "
            "the high ground it falls from.")


def keep_swale_out_of_water(document: MapDocument, plan: PathPlan) -> PathPlan:
    """plan with its heights cut only (a stream wears ground down, never builds a levee), left as they were where the
    ground already stands under the water table, and nowhere cut under the table plus the pond freeboard, so the
    carve floods no new ground and the table stays where it is."""
    from .tools_water import POND_TABLE_FREEBOARD_WORLD  # deferred: tools_water imports tools_terrain

    before: np.ndarray = document.heights[plan.rows, plan.cols]
    planned: np.ndarray = np.minimum(plan.final["heights"], before)
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is not None:
        floor_height: int = math.ceil((level_world + POND_TABLE_FREEBOARD_WORLD) / document.height_scale)
        is_wet: np.ndarray = before.astype(np.float64) * document.height_scale < level_world
        planned = np.where(is_wet, before, np.maximum(planned, np.minimum(before, floor_height)))
    return replace(plan, final={**plan.final, "heights": planned.astype(plan.final["heights"].dtype)})


def build_ribbon_drape(document: MapDocument, recipe: paths.OrganicRecipe,
                       ribbon: water_profile.RibbonProfile) -> Callable[[Any], None]:
    """An edit for the River's new kernel track: each point's width the learned middle width varied along the course
    as the bed is (kept between the learned low and high widths), its height never under the water table (it enters
    standing water at the table, a review), and the learned lift."""
    level_world: float | None = reference.read_water_level_world(document)

    def drape_track(track: Any) -> None:
        points: np.ndarray = np.asarray(track.points, dtype=np.float64)
        along_world: np.ndarray = np.concatenate(([0.0], np.cumsum(np.linalg.norm(
            np.diff(points[:, :TRACK_POINT_XY_COUNT], axis=0), axis=1))))
        width_ratios: np.ndarray = terrain_noise.width_factors(along_world, recipe.width, recipe.width_variation,
                                                               recipe.seed)
        widths_world: np.ndarray = np.clip(ribbon.width_world[1] * width_ratios, ribbon.width_world[0],
                                           ribbon.width_world[2])
        for index, (point, width_world) in enumerate(zip(points, widths_world)):
            track.set_point_width(index, float(width_world))
            if level_world is not None and point[2] < level_world:
                track.move_point(index, (float(point[0]), float(point[1]), level_world))
        track.set_property("z_adjust", max(ribbon.lift_world, MIN_TRACK_LIFT_WORLD))

    return drape_track


def _list_level_runs(level_indices: np.ndarray, along_world: np.ndarray) -> list[tuple[int, int, int]]:
    """(level, first sample, last sample) runs of the course on one level; a run shorter than MIN_LEVEL_RUN_WORLD is
    folded into the run before it (a heap or dip on a level is no level of its own), but for the last: a stream ends
    a short way into its basin (end_in_standing_water)."""
    runs: list[tuple[int, int, int]] = []
    start: int = 0
    for index in range(1, len(level_indices) + 1):
        if index < len(level_indices) and level_indices[index] == level_indices[start]:
            continue
        is_long: bool = along_world[index - 1] - along_world[start] >= MIN_LEVEL_RUN_WORLD
        is_last: bool = index == len(level_indices)
        is_same_level_as_previous: bool = bool(runs) and runs[-1][0] == level_indices[start]
        is_too_short_to_stand: bool = bool(runs) and not (is_long or is_last)
        if is_same_level_as_previous or is_too_short_to_stand:
            runs[-1] = (runs[-1][0], runs[-1][1], index - 1)
        else:
            runs.append((int(level_indices[start]), start, index - 1))
        start = index
    return runs


def find_fall_sites(course_ground_world: np.ndarray, along_world: np.ndarray,
                    tier_levels_world: tuple[float, ...]) -> list[FallSite]:
    """One site per drop of the course from one tier level to a lower one that falls more than
    WATERFALL_DROP_SPACING_RATIO tier spacings within WATERFALL_RUN_WORLD; none off tier maps. The site is the fall
    run that drops furthest between the two levels' runs."""
    if len(tier_levels_world) < 2 or len(along_world) < 2:
        return []
    spacing_world: float = float(np.min(np.diff(tier_levels_world)))
    levels_world: np.ndarray = np.asarray((tier_levels_world[0] - spacing_world, *tier_levels_world))
    level_indices: np.ndarray = np.argmin(np.abs(course_ground_world[:, None] - levels_world[None, :]), axis=1)
    run_end_index: np.ndarray = np.searchsorted(along_world, along_world + WATERFALL_RUN_WORLD, side="right")
    runs: list[tuple[int, int, int]] = _list_level_runs(level_indices, along_world)
    sites: list[FallSite] = []
    for upper, lower in zip(runs, runs[1:]):
        if lower[0] >= upper[0]:
            continue
        best: FallSite | None = None
        near_edge: np.ndarray = np.flatnonzero((along_world >= along_world[upper[2]] - WATERFALL_RUN_WORLD)
                                               & (along_world <= along_world[lower[1]]))
        for index in near_edge:
            window: np.ndarray = course_ground_world[index:run_end_index[index]]
            drop_world: float = float(course_ground_world[index] - window.min())
            # The latest of equal drops stands at the lip, not a fall run's length up the level.
            if best is None or drop_world >= best.drop_world:
                foot: int = index + int(np.argmin(window))
                best = FallSite(float(along_world[index]), float(along_world[foot]), drop_world)
        if best is not None and best.drop_world > spacing_world * WATERFALL_DROP_SPACING_RATIO:
            sites.append(best)
    return sites


def _rewrite_last_track(document: MapDocument, edit: Callable[[Any], None]) -> None:
    """Apply edit to the map's last kernel track and write it back in place (the kernel treats display_flags as
    read-only, so the edited record replaces the one there)."""
    tracks_module: Any = kernel.import_kernel_module("ted_tracks")
    tree: Any = kernel.import_kernel_module("ted_format").parse(document.preview_bytes)
    track_index: int = len(document.tracks) - 1
    track: Any = tracks_module.read_tracks(tree).tracks[track_index]
    edit(track)
    document.delete_track(track_index)
    document.add_track(record=track.to_bytes())


def _style_waterfall_track(style: WaterfallStyle) -> Callable[[Any], None]:
    """An edit giving a new kernel track the learned waterfall's texture, widths (resampled over its points),
    properties and display flags."""
    # deferred: tools_terrain imports this module
    from .tools_terrain import TRACK_DISPLAY_FLAGS_FORMAT, TRACK_DISPLAY_FLAGS_MINI_ID, TRACK_PROPERTY_CHUNK_ID

    def style_track(track: Any) -> None:
        track.set_texture(style.texture)
        point_count: int = len(track.points)
        style_ratios: np.ndarray = np.linspace(0.0, 1.0, len(style.widths_world))
        for index, ratio in enumerate(np.linspace(0.0, 1.0, point_count)):
            track.set_point_width(index, float(np.interp(ratio, style_ratios, style.widths_world)))
        for name in WATERFALL_COPIED_PROPERTIES:
            track.set_property(name, style.properties[name])
        property_leaf: Any = next(chunk for chunk in track.chunks if chunk.chunk_id == TRACK_PROPERTY_CHUNK_ID)
        display_flags: Any = next(mini for mini in property_leaf.minis if mini.mini_id == TRACK_DISPLAY_FLAGS_MINI_ID)
        display_flags.payload = struct.pack(TRACK_DISPLAY_FLAGS_FORMAT, style.properties["display_flags"])

    return style_track


def lay_and_record_waterfalls(document: MapDocument, path: paths.StoredPath, sites: list[FallSite],
                   styles: tuple[WaterfallStyle, ...]) -> list[RecordedWaterfallSite]:
    """Add one track per learned waterfall style at each site, side by side over the fall, each its learned length
    centred on the fall run, and record the sites under path's name. Returns the recorded sites."""
    curve, arc = paths.curve_of(path.points)
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    recorded: list[RecordedWaterfallSite] = []
    for site in sites:
        middle_world: float = (site.top_along_world + site.foot_along_world) / 2
        for order, style in enumerate(styles):
            half_world: float = style.length_world / 2
            along: np.ndarray = np.clip(np.linspace(middle_world - half_world, middle_world + half_world,
                                                    WATERFALL_TRACK_POINT_COUNT),
                                        0.0, arc[-1])
            centre: np.ndarray = np.stack([np.interp(along, arc, curve[:, axis]) for axis in (0, 1)], axis=1)
            offset_world: float = (order - (len(styles) - 1) / 2) * WATERFALL_TRACK_SPACING_WORLD
            placed: np.ndarray = paths.offset_polyline(centre, offset_world)
            heights_world: np.ndarray = sample_heights(world, placed[:, 0], placed[:, 1])
            document.new_track(tuple((float(x), float(y), float(z)) for (x, y), z in zip(placed, heights_world)))
            _rewrite_last_track(document, _style_waterfall_track(style))
        top: np.ndarray = np.asarray([np.interp(site.top_along_world, arc, curve[:, axis]) for axis in (0, 1)])
        foot: np.ndarray = np.asarray([np.interp(site.foot_along_world, arc, curve[:, axis]) for axis in (0, 1)])
        recorded.append(RecordedWaterfallSite(path=path.name, top=top.round(1).tolist(), foot=foot.round(1).tolist(),
                                              drop_world=round(site.drop_world, 1), tracks=len(styles)))
    if recorded:
        extra: dict[str, str] = dict(document.sidecar.extra)
        stored: list[RecordedWaterfallSite] = json.loads(extra.get(WATERFALL_SITES_SIDECAR_KEY, "[]"))
        extra[WATERFALL_SITES_SIDECAR_KEY] = json.dumps(stored + recorded)
        document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Waterfall sites")
    return recorded


def read_recorded_waterfall_sites(document: MapDocument) -> tuple[RecordedWaterfallSite, ...]:
    """The waterfall sites carve_path recorded for draped streams still stored on the map."""
    extra: dict[str, str] = dict(document.sidecar.extra)
    stored: list[RecordedWaterfallSite] = json.loads(extra.get(WATERFALL_SITES_SIDECAR_KEY, "[]"))
    path_names: set[str] = {path.name for path in document.sidecar.paths}
    return tuple(site for site in stored if site["path"] in path_names)


def measure_course_ground_world(document: MapDocument, points: tuple[tuple[float, float], ...],
                                heights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The ground along the on-map part of points' curve (paths.curve_of samples) and the arc there; heights default
    to the map's. carve_path runs a River's ends past the map edge, where sampling would repeat the edge row."""
    curve, arc = paths.curve_of(points)
    world: np.ndarray = (document.heights if heights is None else heights).astype(np.float64) * document.height_scale
    max_world: np.ndarray = (np.asarray(world.shape[::-1], dtype=np.float64) - 1) * shaping.CELL
    is_on_map: np.ndarray = np.all((curve >= 0.0) & (curve <= max_world), axis=1)
    return np.asarray(sample_heights(world, curve[is_on_map, 0], curve[is_on_map, 1])), arc[is_on_map]

