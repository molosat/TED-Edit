"""sink_ponds: the water layer's generator, new ponds from the reference's learned WaterProfile in one step.

Owns choosing the water profile (the planet reference's, else the family pool's), setting the water table when water
does not render, planning seeded irregular pond outlines on open low ground, carving them as basins as shallow as the
reference's, painting their beds and shores to the reference's cover, coding their water as the reference codes it,
recording them for the route layer (read_recorded_ponds) and the novelty check, and the record of the table
shape_reference_tiers sets over a sunk basin (TIER_BASIN_KEY), which every water tool keeps. Also owns a
wet River's water level (plan_river_water): carve_path recipe River cuts the channel, this module says where its table
and bed stand, and which standing water no water tool recorded (find_unrecorded_water, for check_map and the census
water gate). The profile is measured by tededit.agent.authoring.water_profile. Shipped maps are measurement sources only: no
reference heights or outlines are written into the session.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import json
import math
from pathlib import PurePath
from statistics import median
from typing import TYPE_CHECKING, Any, TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import brushes, fields, masking, paths, shaping, slope_map, slope_rule
from tededit.agent.authoring import landmarks, layout_planner, relief_profile, relief_raster
from tededit.document import MapDocument
from tededit.agent.authoring.route_profile import BASE_APPROACH_RING_WORLD, PurposeProfile
from tededit.terrain_noise import low_pass_world
from tededit.agent.authoring.water_profile import (DRY_WATER_PROFILE, HECTARE_SQUARE_WORLD, MIN_WET_COMPONENT_HECTARES,
                                   POND_SHALLOW_DEPTH_WORLD, SHORE_COVER_BAND_WORLD, SHORE_RING_WORLD,
                                   SQUARE_KILOMETRE_SQUARE_WORLD, WET_BLOCKED_DEPTH_BANDS_WORLD, WaterProfile,
                                   build_inner_mask, measure_water_profile, split_wet_components)
from tededit.agent.authoring.landmarks import Family

from . import census, draped_streams, layer_profiles, playability, reference, river_crossings
from .base_backing import read_start_marker_positions
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_frame import read_frame_ground, read_play_rect
from .tools_objects import is_deck_dressing
from .tools_paint import protected_plate_mask, protected_road_mask
from .tools_relief import _open_named_reference
from .tools_terrain import (POINT, POLYGON, _apply_window, _measure_kept_ground_ratio, open_planet_reference,
                            polygon_points, read_generated_heaps, read_generated_valley_skeleton,
                            read_recorded_river_crossings, require_land)

if TYPE_CHECKING:
    from tededit.templates import TemplateProvider

DEFAULT_SEED = 0
WATER_RENDER_MODE = "Water"
# Unset modes read None or "None"; any other mode (Ice, Lava) was chosen on purpose and is kept.
UNSET_WATER_RENDER_MODES: tuple[str, ...] = ("", "none")
# A table set by sink_ponds starts this far under the map's lowest ground, so nothing floods while ponds are planned;
# choose_pond_table_world then raises it to the ponds.
NEW_TABLE_BELOW_LOWEST_GROUND_WORLD = 4.0
TABLE_KEPT = "kept"
TABLE_SET = "set"
TABLE_LOWERED = "lowered"
TABLE_TURNED_OFF = "turned off"
WATER_OFF_RENDER_MODE = "None"
# Stored River channels carry this track; their beds rely on the current water table, so it is never moved.
RIVER_TRACK = "River track"
# Ponds keep this far from plates, districts, stored corridors, placed objects but dressing (a pond clears the trees
# and props it covers) and the playable edge.
POND_CLEARANCE_WORLD = 100.0
# Shipped Endor's trails keep this far off water; the route layer reads it with the recorded ponds.
ROUTE_POND_CLEARANCE_WORLD = 100.0
ROUTE_POND_CLEARANCE_STEPS = math.ceil(ROUTE_POND_CLEARANCE_WORLD / shaping.CELL)
ROUTE_POND_CLEARANCE_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (row, col) for row in range(-ROUTE_POND_CLEARANCE_STEPS, ROUTE_POND_CLEARANCE_STEPS + 1)
    for col in range(-ROUTE_POND_CLEARANCE_STEPS, ROUTE_POND_CLEARANCE_STEPS + 1)
    if math.hypot(row, col) * shaping.CELL <= ROUTE_POND_CLEARANCE_WORLD)
# The route planner's pond band: the keep-off ring grown by layout_planner.POND_SIDE_STEPS planning cells, ground
# only the pond's own spur may enter (a pond is a leaf). A bridge ramp foot in it gets no lane.
ROUTE_POND_BAND_WORLD = ROUTE_POND_CLEARANCE_WORLD + layout_planner.POND_SIDE_STEPS * layout_planner.COARSE_STEP_WORLD
# Gap between two ponds' outlines, so neighbouring basins never merge.
POND_GAP_WORLD = 150.0
# Ponds sit below their local surroundings, so a broad map tilt does not exclude the higher valley floors.
HOLLOW_CONTEXT_SCALE_WORLD = 600.0
OPEN_GROUND_MAX_SLOPE_DEGREES = 12.0
SITE_ATTEMPTS_PER_POND = 200
# A sampled large pond may not fit a narrow hollow; try smaller basins within the learned size range before dropping it.
POND_SHRINK_AREA_RATIO = 0.7
# A pond may not cut off passable ground of this size from the rest (_is_severing).
SEVERED_GROUND_MIN_HECTARES = 1.0
# A pond may not part two terminals the planner's climb grid joins (_is_cutting_terminal_way): each base, opened over
# the planner's base hub as layout_planner.can_join_bases reads it, and both ends of every bridge or ford, opened over
# the margin the planner snaps routes onto a crossing within.
BASE_TERMINAL_RADIUS_WORLD = layout_planner.BASE_HUB_RADIUS_WORLD
CROSSING_END_TERMINAL_RADIUS_WORLD = layout_planner.CROSSING_SNAP_MARGIN_WORLD
# The masks a requested pond can be lost to, as sink_ponds' ponds_lost_by_mask names them.
LOST_TO_REGION = "outside_region"
LOST_TO_PLAYABLE_EDGE = "playable_edge"
LOST_TO_PLATES = "plates_and_built_ground"
LOST_TO_APPROACH_RINGS = "base_approach_rings"
LOST_TO_OBJECTS = "markers_structures_pads"
LOST_TO_HEAPS = "heaps"
LOST_TO_VALLEY_FLOOR = "valley_floor"
LOST_TO_CLIFFS = "cliffs"
LOST_TO_OTHER_PONDS = "other_ponds"
LOST_TO_SEVERED_GROUND = "severed_ground"
LOST_TO_TERMINAL_WAYS = "terminal_ways"
LOST_TO_NO_OPEN_LOW_GROUND = "no_open_low_ground"
LOST_TO_RIVER_CROSSINGS = "river_crossings"
# Held ground read through blocked_distance_world alone (a SiteGround built without named held masks).
LOST_TO_HELD_GROUND = "held_ground"
DEPTH_JITTER_RATIO = 0.15
# Outlines are lobed blobs: radius exp(sum of harmonics 2..OUTLINE_MAX_HARMONIC), harmonic k between
# OUTLINE_MIN_LOBE_SHARE and all of OUTLINE_LOBE_AMPLITUDE_RATIO / k (the floor keeps every pond from coming out a
# near-ellipse), then stretched up to POND_MAX_ASPECT_RATIO along a random axis.
OUTLINE_VERTEX_COUNT = 96
OUTLINE_MIN_HARMONIC = 2
OUTLINE_MAX_HARMONIC = 9
OUTLINE_LOBE_AMPLITUDE_RATIO = 0.45
OUTLINE_MIN_LOBE_SHARE = 0.5
POND_MAX_ASPECT_RATIO = 1.8
# Valley ponds stretch along the surrounding open pocket instead of repeatedly trying round outlines across it.
HOLLOW_MAX_ASPECT_RATIO = 4.0
HOLLOW_FIT_RADIUS_RATIO = 2.0
# Give the lake room to shift into a nearby hollow without searching the whole playable area.
LAKE_SEARCH_HALF_SIDE_RATIO = 3.0
# A basin falls from the waterline to its depth over a run chosen so its learned share of cells stays shallow
# (choose_bowl_run_world); never over less than this.
MIN_BOWL_WIDTH_WORLD = 2 * shaping.CELL
# Past the shore ring a pond sitting below its surroundings lies in a hollow this gentle: a learned-slope cone all
# the way up read as a crater rim on relief sessions.
HOLLOW_SLOPE_DEGREES = 7.0
# The carved shore meets the old ground through a smooth minimum this many world units wide, never a crease; the
# hollow fades out into the old ground over the same width.
SHORE_BLEND_WORLD = 10.0
# A table sink_ponds sets is raised to just under the lowest pond's ground: shipped Endor's dry ground within 30 world
# units of its ponds stands a median 2.5 above its table. A pond's ground is the high side of the ground under its
# outline, so the lowered shore meets the water all round (the low side left a step where the outline climbs).
POND_TABLE_FREEBOARD_WORLD = 2.5
POND_SITE_GROUND_PERCENT = 90.0
MAX_BANK_SLOPE_DEGREES = 25.0
# A wet River with no learned pond depth (no game data, or a reference without ponds) cuts its bed this far under its
# table: shipped Endor's median pond depth (20.2, water_profile 2026-11-11).
DEFAULT_RIVER_BED_DEPTH_WORLD = 20.0
# A River's table may stand at most this many pond depths under the floor datum: an earlier forest test hand-set -80 under a floor
# at 8.5 and deepened its carve to 150, which cut 58-degree river walls and let ponds dig hollows over most of the map.
MAX_RIVER_TABLE_DROP_POND_DEPTHS = 1.0
# A path's reach runs from its centreline to one side; its full width spans both.
RIVER_BANK_SIDES = 2
FLAT_SHARE_METRIC = "playable_flat_share"
PERCENT_PER_RATIO = 100.0
MIN_SHORE_SLOPE_DEGREES = 5.0
# Earlier layers' ground is held: weight fades to 0 over this distance onto plates and corridors.
KEPT_GROUND_HOLD_FADE_WORLD = 60.0
# Shore slots paint patches of this scale: each slot takes the cells of each shore band where its own smooth noise is
# highest, up to its learned cover there.
SHORE_PAINT_NOISE_SCALE_WORLD = 120.0
# sink_ponds codes pond water Water in a depth band where the reference blocks at least this share of the
# slope-Clear pond cells (WaterProfile.wet_blocked_shares).
MIN_WET_BLOCKED_SHARE_RATIO = 0.5
# The pond gates of the layered method (plan verification criteria): bed share within the census reference factor, count at least
# half the reference's.
BED_SHARE_GATE_FACTOR_RATIO = census.REFERENCE_DEPARTURE_FACTOR_RATIO
POND_COUNT_GATE_RATIO = census.MIN_POND_COUNT_REFERENCE_RATIO
REQUESTED_LAKE_COUNT_METRIC = "requested_lake_count"
# Novelty is judged on the whole pond layout: a window holding one bowl correlates near 1 with any other bowl, so
# relief's windowed check cannot tell a new layout from a copied one. Layouts are compared blurred over this scale.
LAYOUT_NOVELTY_BLUR_WORLD = 200.0
DIHEDRAL_TRANSFORM_COUNT = relief_profile.DIHEDRAL_TRANSFORM_COUNT
QUARTER_TURNS = relief_profile.QUARTER_TURNS
# sink_ponds keeps sinking until the ponds outside every stored River's reach stand within this share under the
# reference's pond share: an earlier forest test stopped at 0.0274 of 0.032 and later edits took it under the census floor.
POND_SHARE_REACHED_RATIO = 0.95
# Passes after the first that sink more ponds for the shortfall; a pass that fits no pond ends them early.
MAX_TOP_UP_PASSES = 2
PONDS_KEY = "agent_ponds_v1"
# The textures sink_ponds painted on pond shores; paint_from_reference holds only those round ponds.
POND_SHORE_TEXTURES_KEY = "agent_pond_shore_textures_v1"
SINK_PONDS_TITLE = "Sink ponds"
# The water table shape_reference_tiers set over a sunk basin (tier_generator.sink_basin); the table stands there and
# nowhere else, so River channels and ponds keep it as they keep each other's.
TIER_BASIN_KEY = "agent_tier_basin_v1"
# check_map warns of each wet piece over this area that no recorded River channel, pond or tier basin covers (a review
# F7: the wreck crater's 39.3 ha of water inside the playable area).
MIN_UNRECORDED_WATER_HECTARES = 0.4


@dataclass(frozen=True)
class RecordedPond:
    """A pond sink_ponds made, as the route layer reads it back from the map's sidecar."""
    centre_world: tuple[float, float]
    outline_world: tuple[tuple[float, float], ...]
    area_hectares: float
    depth_world: float


@dataclass(frozen=True)
class LearnedWater:
    """A water profile and where it came from; the reference fields are None for a family pool."""
    profile: WaterProfile
    source: str
    reference_depth_world: np.ndarray | None     # the reference's depth below its water table, 0 on dry ground
    reference_region: np.ndarray | None
    reference_water_bed_share: float | None
    reference_water_render_mode: str | None
    # The reference's (or pool's) learned corridor width p50; 0 without a learned purpose profile.
    corridor_width_world: float = 0.0


@dataclass(frozen=True)
class UnrecordedPiece:
    """One wet piece no water tool recorded: its centre (world x, y) and area."""
    centre_world: tuple[float, float]
    area_hectares: float


@dataclass(frozen=True)
class UnrecordedWater:
    """The standing water no water tool recorded (mask) and its pieces, largest first."""
    mask: np.ndarray
    pieces: tuple[UnrecordedPiece, ...]


@dataclass(frozen=True)
class PondPlan:
    outline_world: tuple[tuple[float, float], ...]
    mask: np.ndarray
    centre_world: tuple[float, float]
    depth_world: float


# prepare runs before the undo step opens (reading shipped maps constructs documents, which a step refuses) and
# hands the learned water to the run here; never serialized.
_PREPARED_WATER: WeakKeyDictionary[MapDocument, LearnedWater] = WeakKeyDictionary()


def read_recorded_ponds(document: MapDocument) -> tuple[RecordedPond, ...]:
    """The ponds sink_ponds recorded on this map, in the order it sank them; none before it ran."""
    stored: list[dict[str, Any]] = json.loads(dict(document.sidecar.extra).get(PONDS_KEY, "[]"))
    return tuple(RecordedPond(tuple(item["centre_world"]), tuple(tuple(point) for point in item["outline_world"]),
                              item["area_hectares"], item["depth_world"]) for item in stored)


def rasterize_pond_keep_off(document: MapDocument,
                            clearance_world: float = ROUTE_POND_CLEARANCE_WORLD) -> np.ndarray:
    """Vertices within clearance_world of a recorded pond: the ground routes keep off."""
    ponds: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for pond in read_recorded_ponds(document):
        ponds |= masking.polygon_plane(pond.outline_world, ponds.shape)
    if not ponds.any():
        return ponds
    return relief_raster.measure_distance_cells(ponds) * shaping.CELL <= clearance_world


def rasterize_pond_water(document: MapDocument) -> np.ndarray:
    """Vertices under the rendered water table within ROUTE_POND_CLEARANCE_WORLD of a recorded pond: the water
    sink_ponds sank. A new map renders water at its starting ground, so all ground under the table is no pond."""
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None:
        return np.zeros(document.heights.shape, dtype=bool)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return (heights_world < level_world) & rasterize_pond_keep_off(document)


def measure_pond_distance_world(pond: RecordedPond, point: np.ndarray) -> float:
    """How far point stands outside the pond's outline; 0 inside it."""
    outline: list[tuple[float, float]] = list(pond.outline_world)
    if bool(shaping.inside_polygon(outline, point[0], point[1])):
        return 0.0
    return float(shaping._segment_distance(outline, point[0], point[1]))


def _read_recorded_pond_plans(document: MapDocument) -> list[PondPlan]:
    """The recorded ponds as plans, so a top-up keeps its new ponds POND_GAP_WORLD off them."""
    return [PondPlan(pond.outline_world, masking.polygon_plane(pond.outline_world, document.heights.shape),
                     pond.centre_world, pond.depth_world) for pond in read_recorded_ponds(document)]


def read_pond_shore_textures(document: MapDocument) -> tuple[str, ...] | None:
    """The textures sink_ponds painted on pond shores; None on a map whose ponds were recorded without them."""
    stored: str | None = dict(document.sidecar.extra).get(POND_SHORE_TEXTURES_KEY)
    return None if stored is None else tuple(json.loads(stored))


def _record_ponds(document: MapDocument, plans: Sequence[PondPlan], shore_textures: Sequence[str]) -> None:
    """Add plans to the recorded ponds and shore_textures to the recorded shore textures; ponds and textures an
    earlier sink_ponds recorded stay recorded."""
    stored: list[dict[str, Any]] = json.loads(dict(document.sidecar.extra).get(PONDS_KEY, "[]"))
    stored += [
        {"centre_world": list(plan.centre_world), "outline_world": [list(point) for point in plan.outline_world],
         "area_hectares": round(float(plan.mask.sum()) * shaping.CELL ** 2 / HECTARE_SQUARE_WORLD, 3),
         "depth_world": round(plan.depth_world, 2)} for plan in plans]
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[PONDS_KEY] = json.dumps(stored)
    textures: list[str] = list(json.loads(extra.get(POND_SHORE_TEXTURES_KEY, "[]")))
    extra[POND_SHORE_TEXTURES_KEY] = json.dumps(textures + [name for name in shore_textures if name not in textures])
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Pond records")


def pool_water_profile(pool: layer_profiles.FamilyLayerTargets) -> WaterProfile:
    """The pool's median water layer: dry when the median map has no ponds. Ranges and shore slots, which have no
    median, come from the wet member nearest the median pond density."""
    count_target: layer_profiles.FieldTarget | None = pool.fields.get("pond_count_per_km2")
    if count_target is None or count_target.median == 0:
        return DRY_WATER_PROFILE
    wet: list[WaterProfile] = [profile.water for profile in pool.profiles
                               if profile.water is not None and profile.water.pond_count_per_km2 > 0]
    nearest: WaterProfile = min(wet, key=lambda water: abs(water.pond_count_per_km2 - count_target.median))
    return WaterProfile(
        pond_count_per_km2=count_target.median, pond_area_hectares=nearest.pond_area_hectares,
        pond_depth_world=pool.fields["pond_depth_world"].median,
        shore_slope_degrees=pool.fields["shore_slope_degrees"].median, shore_slots=nearest.shore_slots,
        interior_pond_share=pool.fields["interior_pond_share"].median,
        pond_bed_share=pool.fields["pond_bed_share"].median, channel_width_world=nearest.channel_width_world,
        pond_shallow_share=pool.fields["pond_shallow_share"].median, shore_cover=nearest.shore_cover,
        wet_blocked_shares=nearest.wet_blocked_shares)


def measure_depth_below_table_world(document: MapDocument) -> np.ndarray:
    """Each vertex's depth under the rendered water table; 0 on dry ground and while water does not render."""
    level_world: float | None = reference.read_water_level_world(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    if level_world is None:
        return np.zeros(heights_world.shape)
    return np.clip(level_world - heights_world, 0.0, None)


def measure_document_water(document: MapDocument) -> WaterProfile:
    return measure_water_profile(document.heights.astype(np.float64) * document.height_scale,
                                 reference.build_playable_mask(document), reference.read_water_level_world(document),
                                 document.layers, tuple(document.layer_names or ()), document.passability)


def measure_pond_share_outside_rivers(document: MapDocument) -> float:
    """Share of the whole map in ponds (closed basins, water_profile.split_wet_components) outside every stored River's
    reach; 0 while water does not render. A reach closed between two bridge causeways reads as a pond basin, and an earlier run
    forest charged 0.0033 of it to the ponds' budget."""
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None:
        return 0.0
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    ponds: np.ndarray = split_wet_components(heights_world < level_world,
                                             reference.build_playable_mask(document)).ponds
    return float(np.mean(ponds & ~census.rasterize_river_channels(document)))


def is_pond_share_reached(pond_share: float, reference_pond_share: float) -> bool:
    return pond_share >= reference_pond_share * POND_SHARE_REACHED_RATIO


def _open_reference_document(context: AgentContext, arguments: SinkPondsArguments) -> MapDocument | None:
    """The planet reference map read_layer_targets measured (named, else the planet's nearest in size); None
    without a game to read it from, when the novelty check is skipped."""
    if context.game is None:
        return None
    if "reference_map" in arguments:
        return _open_named_reference(context.game, str(arguments["reference_map"]))[1]
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, layer_profiles.read_document_role(context.document), side_world=side_world)
    return found[1] if found is not None else None


def read_learned_water(context: AgentContext, arguments: SinkPondsArguments) -> LearnedWater:
    """The planet reference's water profile, else the family (or cohort) pool's; see read_layer_targets."""
    family: str | None = arguments.get("family")
    targets: layer_profiles.LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(context, family, arguments.get("reference_map"))
    if targets.reference is None:
        assert targets.pool is not None, "layer targets without a reference carry a pool"
        from .tools_layout import pool_purpose_profile  # deferred: tools_layout imports this module

        pool_purpose: PurposeProfile | None = pool_purpose_profile(targets.pool)
        pool_width_world: float = pool_purpose.corridor_width_p50_world if pool_purpose is not None else 0.0
        return LearnedWater(pool_water_profile(targets.pool), source, None, None, None, None,
                            corridor_width_world=pool_width_world)
    profile: WaterProfile = targets.reference.water or DRY_WATER_PROFILE
    purpose: PurposeProfile | None = targets.reference.route_purpose
    corridor_width_world: float = purpose.corridor_width_p50_world if purpose is not None else 0.0
    reference_document: MapDocument | None = _open_reference_document(context, arguments)
    if reference_document is None:
        return LearnedWater(profile, source, None, None, None, None, corridor_width_world=corridor_width_world)
    reference_mode: object = fields.read_value(reference_document, "terrain.water_render_mode")
    return LearnedWater(profile, source, measure_depth_below_table_world(reference_document),
                        reference.build_playable_mask(reference_document),
                        reference.measure_water_bed_share(reference_document),
                        str(reference_mode) if reference_mode is not None else None,
                        corridor_width_world=corridor_width_world)


def _prepare_sink_ponds(context: AgentContext, arguments: SinkPondsArguments) -> None:
    if context.document.kind == "land":
        _PREPARED_WATER[context.document] = _read_sink_ponds_water(context, arguments)


def read_pond_profiles(rows: Sequence[Mapping[str, Any]]) -> dict[str, WaterProfile]:
    """Index the measured pond profiles by source map for lake selection."""
    ponds: dict[str, WaterProfile] = {}
    for row in rows:
        layers: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(row)
        water: WaterProfile | None = layers.water if layers else None
        if water is not None and water.pond_count_per_km2 > 0:
            ponds[row["map"]] = water
    return ponds


def _read_sink_ponds_water(context: AgentContext, arguments: SinkPondsArguments) -> LearnedWater:
    learned: LearnedWater = read_learned_water(context, arguments)
    if "lake_at" not in arguments or learned.profile.pond_count_per_km2 > 0:
        return learned
    rows: Sequence[Mapping[str, Any]] = (context.campaign_pool if context.campaign_pool is not None else
        layer_profiles.read_pool_rows(context.game, layer_profiles.ROLE_CAMPAIGN))
    pond_profiles: dict[str, WaterProfile] = read_pond_profiles(rows)
    source: str = "campaign pool maps with ponds"
    if not pond_profiles and context.campaign_pool is not None:
        pond_profiles = read_pond_profiles(layer_profiles.read_pool_rows(context.game, layer_profiles.ROLE_CAMPAIGN))
        names: str = ", ".join(PurePath(path).name for path in sorted(pond_profiles))
        source = f"campaign pond maps outside the brief pool ({names})"
    if not pond_profiles:
        message: str = "No pool map has a lake to learn from."
        raise AgentToolError(message, result=ToolResult(message, {"gates": {
            REQUESTED_LAKE_COUNT_METRIC: {"value": 0, "minimum": 1, "passed": False}}}))
    lake_area_hectares: float = median(_measure_typical_pond_hectares(profile) for profile in pond_profiles.values())
    profile: WaterProfile = replace(learned.profile, pond_area_hectares=(lake_area_hectares, lake_area_hectares),
        pond_depth_world=median(profile.pond_depth_world for profile in pond_profiles.values()),
        shore_slope_degrees=median(profile.shore_slope_degrees for profile in pond_profiles.values()))
    return replace(learned, profile=profile, source=source)


def _has_river_channels(document: MapDocument) -> bool:
    return any(path.recipe.track == RIVER_TRACK and path.recipe.passability != census.DRAPED_STREAM_PASSABILITY
               for path in document.sidecar.paths)


def read_recorded_basin_table_world(document: MapDocument) -> float | None:
    """The table shape_reference_tiers set over its sunk basin; None on a map without one."""
    stored: str | None = dict(document.sidecar.extra).get(TIER_BASIN_KEY)
    return None if stored is None else float(json.loads(stored)["table_world"])


def set_basin_water_table(document: MapDocument, table_world: float) -> None:
    """Render water at table_world and record it as the sunk basin's (mutating the map fields and sidecar)."""
    document.set_field("terrain.water_render_mode", None, WATER_RENDER_MODE)
    document.set_field("terrain.water_table_height", None, table_world)
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[TIER_BASIN_KEY] = json.dumps({"table_world": table_world})
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Tier basin record")


def _rasterize_recorded_water(document: MapDocument, wet: np.ndarray, labels: np.ndarray,
                              channels: np.ndarray) -> np.ndarray:
    """The wet pieces (labels of wet) a water tool recorded: those touching a stored River's channels or a recorded
    pond's keep-off ring, and, on a map with a recorded tier basin, those touching the grid edge, along which
    tier_generator.sink_basin cuts the basin."""
    covered: np.ndarray = channels | rasterize_pond_keep_off(document)
    if read_recorded_basin_table_world(document) is not None:
        edge: np.ndarray = np.zeros_like(wet)
        edge[[0, -1], :] = True
        edge[:, [0, -1]] = True
        covered |= edge
    recorded_labels: np.ndarray = np.unique(labels[covered & wet])
    return np.isin(labels, recorded_labels[recorded_labels > 0])


def find_unrecorded_water(document: MapDocument) -> UnrecordedWater:
    """The ground under the rendered table in no recorded water piece (_rasterize_recorded_water); none while water
    does not render."""
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None:
        return UnrecordedWater(np.zeros(document.heights.shape, dtype=bool), ())
    wet: np.ndarray = document.heights.astype(np.float64) * document.height_scale < level_world
    labels: np.ndarray
    labels, _count = relief_raster.label_components(wet)
    channels: np.ndarray = census.rasterize_river_channels(document)
    unrecorded: np.ndarray = wet & ~_rasterize_recorded_water(document, wet, labels, channels)
    rows, cols = np.nonzero(unrecorded)
    piece_labels: np.ndarray = labels[rows, cols]
    cell_counts: np.ndarray = np.bincount(piece_labels)
    col_sums: np.ndarray = np.bincount(piece_labels, weights=cols)
    row_sums: np.ndarray = np.bincount(piece_labels, weights=rows)
    pieces: list[UnrecordedPiece] = [
        UnrecordedPiece((float(col_sums[label] / cell_counts[label] * shaping.CELL),
                         float(row_sums[label] / cell_counts[label] * shaping.CELL)),
                        float(cell_counts[label] * shaping.CELL ** 2 / HECTARE_SQUARE_WORLD))
        for label in np.flatnonzero(cell_counts)]
    pieces.sort(key=lambda piece: -piece.area_hectares)
    return UnrecordedWater(unrecorded, tuple(pieces))


def has_recorded_water(document: MapDocument) -> bool:
    """Whether a water tool recorded water on the map: a stored wet River (not a draped stream), a pond or a tier
    basin. Shipped maps record none."""
    has_basin: bool = read_recorded_basin_table_world(document) is not None
    return _has_river_channels(document) or bool(read_recorded_ponds(document)) or has_basin


def _is_table_relied_on(document: MapDocument) -> bool:
    """Whether River channels or a sunk basin stand on the current table, so no water tool may move it."""
    return _has_river_channels(document) or read_recorded_basin_table_world(document) is not None


def _ensure_water_table(document: MapDocument, target_bed_share: float) -> tuple[float, str]:
    """The water level and what sink_ponds did to it (TABLE_KEPT, TABLE_SET or TABLE_LOWERED).

    Where water does not render it sets water_render_mode Water and a table under the lowest ground. A table that
    already floods more than the target bed share allows, with no River channel or sunk basin relying on it, is
    lowered there too: a new map's table sits at its starting ground height, so relief generated around that height
    half floods."""
    level_world: float | None = reference.read_water_level_world(document)
    is_flooding: bool = (reference.measure_water_bed_share(document) > target_bed_share * BED_SHARE_GATE_FACTOR_RATIO
                         and not _is_table_relied_on(document))
    if level_world is not None and not is_flooding:
        return level_world, TABLE_KEPT
    mode: str = str(fields.read_value(document, "terrain.water_render_mode") or "")
    if level_world is None and mode.casefold() not in UNSET_WATER_RENDER_MODES:
        raise AgentToolError(f"terrain.water_render_mode is {mode}; ponds need {WATER_RENDER_MODE}. Set it with "
                             "set_map_fields first if water is wanted")
    lowest_world: float = float(document.heights.min()) * document.height_scale
    new_level_world: float = math.floor(lowest_world - NEW_TABLE_BELOW_LOWEST_GROUND_WORLD)
    if level_world is None:
        document.set_field("terrain.water_render_mode", None, WATER_RENDER_MODE)
    document.set_field("terrain.water_table_height", None, new_level_world)
    return new_level_world, TABLE_SET if level_world is None else TABLE_LOWERED


@dataclass(frozen=True)
class RiverWater:
    """Where a wet River's water and bed stand; plan_river_water decides it, set_river_water_table writes the table."""
    floor_world: float
    table_world: float
    bed_world: float
    is_table_new: bool       # the first channel sets the table; later ones and ponds' tables are kept
    flooded_share: float     # ground outside stored channels under the table before the carve: low ground it floods
    flooded_border_share: float  # the part of flooded_share outside the playable area, as a share of the same ground


def choose_learned_water_profile(targets: layer_profiles.LayerTargets) -> WaterProfile:
    """The planet reference's water layer (dry when it has none), else the family pool's (pool_water_profile)."""
    if targets.reference is not None:
        return targets.reference.water or DRY_WATER_PROFILE
    assert targets.pool is not None, "layer targets without a reference carry a pool"
    return pool_water_profile(targets.pool)


def read_learned_pond_depth_world(context: AgentContext) -> float:
    """The planet reference's (else the family pool's) pond depth; DEFAULT_RIVER_BED_DEPTH_WORLD where none is learned."""
    profile: WaterProfile = choose_learned_water_profile(layer_profiles.read_layer_targets(context)[0])
    return profile.pond_depth_world if profile.pond_depth_world > 0 else DEFAULT_RIVER_BED_DEPTH_WORLD


def choose_river_table_world(heights_world: np.ndarray, outside_channels: np.ndarray, floor_world: float,
                             pond_depth_world: float, *, is_course_floor: bool = False) -> float:
    """A first River's table: POND_TABLE_FREEBOARD_WORLD under the floor datum, as sink_ponds keeps dry ground over its
    own, and lowered to that freeboard under the low ground so no more than census.DRY_MAP_MAX_WATER_BED_SHARE of the
    ground outside stored channels floods, the border outside the playable area included; never lower than one pond
    depth under the floor. Whole units, as sink_ponds floors its tables (tools_relief.measure_floor_datum_step_world
    says why).

    Generated relief keeps a quarter of its playable ground a few units to 30 under the floor datum (temperate
    seeds 0-1), so a table at the datum alone flooded those valleys; r49b forest's table, read on playable ground
    only, stood 2.0 over a border at 0 and flooded 75.6 ha of it."""
    lowest_table_world: float = floor_world - pond_depth_world * MAX_RIVER_TABLE_DROP_POND_DEPTHS
    if is_course_floor:
        # Give a lower tier the full pond depth of freeboard to keep nearby ground dry.
        return float(math.ceil(lowest_table_world))
    low_ground_world: float = float(np.percentile(heights_world[outside_channels],
                                                  census.DRY_MAP_MAX_WATER_BED_SHARE * PERCENT_PER_RATIO))
    clear_table_world: float = min(floor_world, low_ground_world) - POND_TABLE_FREEBOARD_WORLD
    # Rounded up at the lowest bound, so the whole-unit table never passes it.
    return float(max(math.floor(clear_table_world), math.ceil(lowest_table_world)))


def plan_river_water(document: MapDocument, pond_depth_world: float, carve_depth_world: float | None, *,
                     course_points: tuple[tuple[float, float], ...] | None = None) -> RiverWater:
    """The first wet River's table (choose_river_table_world) and its bed one pond depth under it; a table already set
    by an earlier River, sink_ponds or a sunk basin is kept. carve_depth_world, when given, puts the bed that far under
    the floor datum instead. A supplied course can use its own floor on a distinct lower tier.

    Refuses a bed whose water, one pond depth deep, needs a table more than MAX_RIVER_TABLE_DROP_POND_DEPTHS pond
    depths under the floor."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    playable: np.ndarray = reference.build_playable_mask(document)
    # The floor is read off the ground under any frame_map frame (its recorded footprint taken away): an earlier run frame
    # moved the datum 14.0 -> 66.9 while the play median moved 62.2 -> 68.9, and the default River was refused.
    ground_world: np.ndarray = (read_frame_ground(document, playable).heights.astype(np.float64)
                                * document.height_scale)
    floor_world: float = relief_profile.measure_floor_height_world(ground_world, playable)
    is_course_floor: bool = False
    if course_points is not None:
        course_ground_world, _ = draped_streams.measure_course_ground_world(document, course_points)
        if course_ground_world.size:
            course_floor_world: float = float(np.median(course_ground_world))
            # Use the relief profile's basin threshold so ordinary floor variation keeps the map datum.
            is_course_floor = floor_world - course_floor_world > relief_profile.FLOOR_LEVEL_TOLERANCE_WORLD
            if is_course_floor:
                floor_world = course_floor_world
    level_world: float | None = reference.read_water_level_world(document)
    is_table_kept: bool = level_world is not None and (_is_table_relied_on(document) or bool(read_recorded_ponds(document)))
    outside_channels: np.ndarray = ~census.rasterize_carved_channels(document)
    table_world: float = (level_world if is_table_kept
                          else choose_river_table_world(heights_world, outside_channels, floor_world, pond_depth_world,
                                                        is_course_floor=is_course_floor))
    bed_world: float = (table_world - pond_depth_world if carve_depth_world is None
                        else floor_world - carve_depth_world)
    needed_drop_world: float = floor_world - (bed_world + pond_depth_world)
    max_drop_world: float = pond_depth_world * MAX_RIVER_TABLE_DROP_POND_DEPTHS
    if needed_drop_world > max_drop_world:
        default_depth_world: float = floor_world - table_world + pond_depth_world
        raise AgentToolError(
            f"This River's bed stands {floor_world - bed_world:.1f} under the floor datum ({floor_world:.1f}); water "
            f"{pond_depth_world:.1f} deep over it needs a table {needed_drop_world:.1f} under the floor, more than one "
            f"pond depth ({max_drop_world:.1f}). A table that low cuts steep river walls and lets ponds dig deep hollows "
            f"(a forest map: a 150 carve, 58-degree walls). Omit carve_depth: the bed then stands one pond depth under "
            f"the table, {default_depth_world:.1f} under the floor; any carve_depth up to "
            f"{pond_depth_world + max_drop_world:.1f} is accepted. Do not hand-set terrain.water_table_height")
    flooded: np.ndarray = outside_channels & (heights_world < table_world)
    flooded_share: float = float(flooded[outside_channels].mean())
    flooded_border_share: float = float((flooded & ~playable)[outside_channels].mean())
    return RiverWater(floor_world, table_world, bed_world, not is_table_kept, flooded_share, flooded_border_share)


def list_river_water_warnings(river_water: RiverWater) -> list[str]:
    """A warning when the first River's table, lowered as far as choose_river_table_world allows, still floods low
    ground beside the channel, in the playable area or on the border outside it."""
    if not river_water.is_table_new or river_water.flooded_share <= census.DRY_MAP_MAX_WATER_BED_SHARE:
        return []
    play_share: float = river_water.flooded_share - river_water.flooded_border_share
    return [f"The river's water table at {river_water.table_world:g} floods {river_water.flooded_share:.1%} of the "
            f"ground beside the channel ({play_share:.1%} in the playable area, {river_water.flooded_border_share:.1%} "
            f"outside the playable area): low ground more than one pond depth under the floor datum "
            f"({river_water.floor_world:.1f}). Raise that ground, the border included, to the floor (sculpt raise, "
            "smooth_relief) and undo and carve again, or sink_ponds keeps the flood; do not hand-set "
            "terrain.water_table_height"]


def measure_river_wet_width_world(document: MapDocument, river: paths.StoredPath) -> float:
    """The River's mean width in water: the wet share of its reach (half its width plus its bank on each side) times
    the reach's full width, so wet banks count and the ends' half discs barely do."""
    level_world: float | None = reference.read_water_level_world(document)
    assert level_world is not None, "a wet River sets the water table"
    reach: np.ndarray = census.rasterize_path_reach(document, [river])
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    wet_ratio: float = float(np.mean(heights_world[reach] < level_world))
    return wet_ratio * RIVER_BANK_SIDES * census.measure_path_reach_world(river.recipe)


def set_river_water_table(document: MapDocument, river_water: RiverWater) -> None:
    """Write the first River's table (mutating the map fields), turning water on where it does not render."""
    if not river_water.is_table_new:
        return
    if reference.read_water_level_world(document) is None:
        document.set_field("terrain.water_render_mode", None, WATER_RENDER_MODE)
    document.set_field("terrain.water_table_height", None, river_water.table_world)


def measure_playable_flat_share(document: MapDocument) -> float:
    """Share of the playable area under relief_profile.FLAT_SLOPE_DEGREES, the open ground units and bases stand on;
    the rule and mask of tools_relief.ReliefMetrics.playable_flat_share without its other metrics."""
    playable: np.ndarray = census._build_rim_playable_mask(document)
    return float(np.mean(slope_rule.slope_plane(document.heights)[playable] < relief_profile.FLAT_SLOPE_DEGREES))


def _hide_water_for_dry_target(document: MapDocument, learned: LearnedWater) -> str:
    """Leave no visible water on a dry target, the way its reference has it, and return the table action: a reference
    rendering water over dry ground gets the table under the lowest ground, any other dry target (no reference mode,
    a pool, a mode of None) gets water turned off. A table River channels or a sunk basin rely on is kept."""
    if reference.read_water_level_world(document) is None or _is_table_relied_on(document):
        return TABLE_KEPT
    reference_mode: str = (learned.reference_water_render_mode or "").casefold()
    if reference_mode == WATER_RENDER_MODE.casefold():
        lowest_world: float = float(document.heights.min()) * document.height_scale
        document.set_field("terrain.water_table_height", None,
                           math.floor(lowest_world - NEW_TABLE_BELOW_LOWEST_GROUND_WORLD))
        return TABLE_LOWERED
    document.set_field("terrain.water_render_mode", None, WATER_OFF_RENDER_MODE)
    return TABLE_TURNED_OFF


def generate_pond_outline(rng: np.random.Generator, centre_world: tuple[float, float],
                          area_square_world: float, aspect_ratio: float | None = None,
                          heading_radians: float | None = None) -> tuple[tuple[float, float], ...]:
    """A lobed, stretched, rotated blob of area_square_world around centre_world; never a circle."""
    angles: np.ndarray = np.linspace(0.0, 2.0 * math.pi, OUTLINE_VERTEX_COUNT, endpoint=False)
    log_radius: np.ndarray = np.zeros(OUTLINE_VERTEX_COUNT)
    for harmonic in range(OUTLINE_MIN_HARMONIC, OUTLINE_MAX_HARMONIC + 1):
        most_ratio: float = OUTLINE_LOBE_AMPLITUDE_RATIO / harmonic
        amplitude: float = rng.uniform(OUTLINE_MIN_LOBE_SHARE * most_ratio, most_ratio)
        log_radius += amplitude * np.cos(harmonic * angles + rng.uniform(0.0, 2.0 * math.pi))
    radius: np.ndarray = np.exp(log_radius)
    stretch: float = math.sqrt(rng.uniform(1.0, POND_MAX_ASPECT_RATIO) if aspect_ratio is None else aspect_ratio)
    turn: float = rng.uniform(0.0, math.pi) if heading_radians is None else heading_radians
    along: np.ndarray = radius * np.cos(angles) * stretch
    across: np.ndarray = radius * np.sin(angles) / stretch
    x_offsets: np.ndarray = along * math.cos(turn) - across * math.sin(turn)
    y_offsets: np.ndarray = along * math.sin(turn) + across * math.cos(turn)
    # Shoelace area of the unit outline, then one scale to the requested area.
    unit_area: float = 0.5 * abs(float(np.dot(x_offsets, np.roll(y_offsets, -1))
                                       - np.dot(y_offsets, np.roll(x_offsets, -1))))
    scale: float = math.sqrt(area_square_world / unit_area)
    return tuple((round(centre_world[0] + scale * float(x), 1), round(centre_world[1] + scale * float(y), 1))
                 for x, y in zip(x_offsets, y_offsets))


def _sample_pond_areas_square_world(rng: np.random.Generator, profile: WaterProfile, count: int,
                                    total_square_world: float) -> np.ndarray:
    """count areas spread log-uniformly over the learned range, scaled together to total_square_world."""
    low_hectares: float
    high_hectares: float
    low_hectares, high_hectares = profile.pond_area_hectares
    log_areas: np.ndarray = rng.uniform(math.log(low_hectares), math.log(max(high_hectares, low_hectares)), count)
    areas: np.ndarray = np.exp(log_areas)
    return np.sort(areas * total_square_world / areas.sum())[::-1]


def _build_approach_discs(shape: tuple[int, int], bases: Sequence[tuple[float, float]],
                          radius_world: float = BASE_APPROACH_RING_WORLD) -> np.ndarray:
    """Vertices within radius_world of a base; by default the ring the route layer keeps open for its exits."""
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(shape) * shaping.CELL
    discs: np.ndarray = np.zeros(shape, dtype=bool)
    for base_x_world, base_y_world in bases:
        discs |= np.hypot(cols_world - base_x_world, rows_world - base_y_world) <= radius_world
    return discs


def _build_held_ground(document: MapDocument, bases: Sequence[tuple[float, float]],
                       provider: TemplateProvider) -> tuple[tuple[str, np.ndarray], ...]:
    """Ground no pond may come near, by the name a lost pond is charged to: outside the playable area, built ground
    (districts, corridors) and plates, each base's approach ring, which the route layer keeps open for the base exits
    (a pond there closed every exit a Felucia base had left under the climb limit), and placed objects but dressing:
    trees and props a pond clears (a top-up after dressing found no ground 100 world units off every
    tree)."""
    objects: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for placed in document.objects:
        if is_deck_dressing(provider.type_name(placed)):
            continue
        row: int = int(round(placed.position[1] / shaping.CELL))
        col: int = int(round(placed.position[0] / shaping.CELL))
        if 0 <= row < objects.shape[0] and 0 <= col < objects.shape[1]:
            objects[row, col] = True
    return ((LOST_TO_PLAYABLE_EDGE, ~census.build_relief_region(document)),
            (LOST_TO_PLATES, protected_plate_mask(document)),
            (LOST_TO_APPROACH_RINGS, _build_approach_discs(document.heights.shape, bases)),
            (LOST_TO_OBJECTS, objects))


@dataclass(frozen=True)
class SiteGround:
    """Where ponds may go: centres come from candidates, and a whole outline must clear blocked ground and heaps."""
    candidates: np.ndarray
    inner: np.ndarray
    blocked_distance_world: np.ndarray
    heaps: np.ndarray
    region: np.ndarray
    # Playable ground under the climb limit outside the bases' approach clearances: where the bases' walks and the
    # routes run (layout_planner's climb_mask reads the steepest slope round a cell, and its walks cross no approach
    # clearance but by an exit stub).
    passable: np.ndarray
    # A basin cannot replace a cliff, but its dry shore may meet a massif flank, as the learned shores do.
    cliff_distance_world: np.ndarray
    # The router allows base exits through a pond's extra leaf band near approach rings, but never through water
    # or its ordinary keep-off clearance. None means the extra band applies everywhere (no bases).
    leaf_band_allowed: np.ndarray | None = None
    # Prefer the lowest fitting hollow before excavating higher ground down to the shared water table.
    site_heights_world: np.ndarray | None = None
    # Each held mask's distance field, by the name _build_held_ground gives it: what an outline too near held ground
    # is charged to. Empty charges it to LOST_TO_HELD_GROUND.
    held_distances_world: tuple[tuple[str, np.ndarray], ...] = ()
    # The terminals a pond keeps joined on the planner's climb grid; None keeps no terminal way.
    terminal_ways: TerminalWays | None = None
    # Ground a pond's outline keeps off (_build_valley_floor): the generated valleys' floors, which the trail web
    # follows. None keeps off no valley.
    valley_floor: np.ndarray | None = None
    # Ground a pond's keep-off ring and band keep off (_build_crossing_ways): each River crossing's deck, ramps and
    # foot discs, bridged or only recorded by carve_path. None keeps off no crossing.
    crossing_ways: np.ndarray | None = None


@dataclass(frozen=True)
class TerminalWays:
    """The planner's climb grid (layout_planner.COARSE_STEP_WORLD cells, read as build_coarse_grid reads it) without
    any pond, and the terminals a pond keeps joined on it: each base and both ends of every bridge or ford."""
    # Cells a road may take: playable, and dry and under the climb limit or on a crossing's strip.
    passable: np.ndarray
    # Bridge and ford strips, which stay open inside a pond's keep-off ring as the planner keeps them.
    crossing: np.ndarray
    # One disc of cells per terminal, open whatever lies under it.
    terminals: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class PondAccess:
    """The connected ground left by earlier ponds, shared by every trial for the next pond."""
    passable: np.ndarray
    labels: np.ndarray
    # Climb-grid cells the earlier ponds' keep-off rings close, and the terminal pairs still joined around them; None
    # and () without terminal ways.
    closed_ways: np.ndarray | None = None
    joined_pairs: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class PondTrial:
    """One pond's search: its plan when an outline fitted, else how many proposed outlines each mask turned away."""
    plan: PondPlan | None
    rejections: Counter[str]


@dataclass(frozen=True)
class PondPlanning:
    """The ponds _plan_ponds fitted, and how many requested ponds each mask lost (the mask that turned away most of
    a missed pond's outlines at its smallest size)."""
    plans: list[PondPlan]
    lost_by_mask: dict[str, int]


@dataclass(frozen=True)
class MissedPond:
    area_square_world: float
    is_inner: bool
    depth_world: float
    lost_to: str


def _find_site_ground(document: MapDocument, level_world: float, region: np.ndarray,
                      bases: Sequence[tuple[float, float]], provider: TemplateProvider,
                      corridor_width_world: float) -> SiteGround:
    """Open low ground in region: clear of held ground, off generated heaps and valley floors (_build_valley_floor),
    gentle, dry, and among the lowest local surroundings; and the passable ground _is_severing and the terminal ways
    _is_cutting_terminal_way guard."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    held_distances_world: tuple[tuple[str, np.ndarray], ...] = tuple(
        (name, relief_raster.measure_distance_cells(held) * shaping.CELL)
        for name, held in _build_held_ground(document, bases, provider))
    blocked_distance_world: np.ndarray = np.minimum.reduce([distance for _, distance in held_distances_world])
    generated_heaps: np.ndarray | None = read_generated_heaps(document)
    heaps: np.ndarray = generated_heaps if generated_heaps is not None else np.zeros(region.shape, dtype=bool)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    is_gentle: np.ndarray = slopes_degrees < OPEN_GROUND_MAX_SLOPE_DEGREES
    valley_floor: np.ndarray | None = _build_valley_floor(document, corridor_width_world)
    open_ground: np.ndarray = (region & (blocked_distance_world >= POND_CLEARANCE_WORLD) & ~heaps & is_gentle
                               & (heights_world >= level_world))
    if valley_floor is not None:
        open_ground &= ~valley_floor
    local_ground_world: np.ndarray = low_pass_world(heights_world, HOLLOW_CONTEXT_SCALE_WORLD)
    candidates: np.ndarray = open_ground & (heights_world <= local_ground_world + POND_TABLE_FREEBOARD_WORLD)
    playable: np.ndarray = reference.build_playable_mask(document)
    touching_slopes_degrees: np.ndarray = relief_raster.reduce_window(slopes_degrees, 1, np.maximum)
    # Read at the default trail width: the strip between the bare ring and the clearance is no walk's way round a
    # base (Felucia seed 1 judged a pond harmless through that strip and lost the only valley out of a base).
    walk_clearance_world: float = layout_planner.measure_trail_approach_clearance_world(
        layout_planner.DEFAULT_TRAIL_WIDTH_WORLD)
    passable: np.ndarray = (playable & ~_build_approach_discs(playable.shape, bases, walk_clearance_world)
                            & (touching_slopes_degrees <= slope_map.threshold_degrees()))
    cliff_distance_world: np.ndarray = (relief_raster.measure_distance_cells(
        slopes_degrees >= census.CLIFF_SLOPE_DEGREES) * shaping.CELL)
    band_steps: int = round(layout_planner.POND_SIDE_STEPS * layout_planner.COARSE_STEP_WORLD / shaping.CELL)
    leaf_band_allowed: np.ndarray = ~relief_raster.grow_mask(
        _build_approach_discs(playable.shape, bases, walk_clearance_world), band_steps)
    return SiteGround(candidates, build_inner_mask(playable), blocked_distance_world, heaps, region, passable,
                      cliff_distance_world, leaf_band_allowed, heights_world, held_distances_world,
                      _read_terminal_ways(document, bases), valley_floor, _build_crossing_ways(document))


def _build_crossing_ways(document: MapDocument) -> np.ndarray | None:
    """Vertices on a River crossing's way: the strip between its ramp feet at its approach width, and a disc of
    CROSSING_END_TERMINAL_RADIUS_WORLD round each foot, where the planner snaps roads onto the crossing. Bridges
    placed read their decks' recorded ramps (river_crossings.list_planner_crossings); crossings carve_path narrowed
    but nobody bridged yet read the ramp feet it predicted (tools_terrain.read_recorded_river_crossings), since
    sink_ponds may run before place_bridge. None without a crossing."""
    ways: list[tuple[np.ndarray, np.ndarray, float]] = [
        (np.asarray(item.start), np.asarray(item.end), item.width_world)
        for item in river_crossings.list_planner_crossings(document)]
    ways += [(np.asarray(item.feet[0]), np.asarray(item.feet[1]), item.approach_width_world)
             for item in read_recorded_river_crossings(document)]
    if not ways:
        return None
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(document.heights.shape) * shaping.CELL
    crossing_ways: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for first_foot, second_foot, width_world in ways:
        length_world: float = float(np.linalg.norm(second_foot - first_foot))
        along: np.ndarray = (second_foot - first_foot) / max(length_world, shaping.CELL)
        along_world: np.ndarray = (cols_world - first_foot[0]) * along[0] + (rows_world - first_foot[1]) * along[1]
        across_world: np.ndarray = (cols_world - first_foot[0]) * -along[1] + (rows_world - first_foot[1]) * along[0]
        crossing_ways |= ((along_world >= 0) & (along_world <= length_world)
                          & (np.abs(across_world) <= width_world * layout_planner.HALF_RATIO))
        for foot in (first_foot, second_foot):
            crossing_ways |= np.hypot(cols_world - foot[0], rows_world - foot[1]) <= CROSSING_END_TERMINAL_RADIUS_WORLD
    return crossing_ways


def _build_valley_floor(document: MapDocument, corridor_width_world: float) -> np.ndarray | None:
    """Vertices a pond's outline keeps off: the valley floor, within half the learned corridor width of the generated
    valley skeleton, canyon valleys included, so ponds go in the side hollows and leave the floors to the trail web
   . Only the
    outline keeps off: keeping its keep-off ring and leaf band off as well (400 world units on Endor's profile) left 3
    of the forest's 10 ponds and failed both pond gates. None without a skeleton or a learned corridor width."""
    from .tools_canyon import read_canyon_valley_skeleton  # deferred: tools_canyon imports tools_terrain

    skeleton: np.ndarray | None = read_generated_valley_skeleton(document)
    canyon_valleys: np.ndarray = read_canyon_valley_skeleton(document)
    if canyon_valleys.any():
        skeleton = canyon_valleys if skeleton is None else skeleton | canyon_valleys
    if skeleton is None or not skeleton.any() or corridor_width_world <= 0:
        return None
    half_width_world: float = corridor_width_world * layout_planner.HALF_RATIO
    return relief_raster.measure_distance_cells(skeleton) * shaping.CELL <= half_width_world


def _read_terminal_ways(document: MapDocument, bases: Sequence[tuple[float, float]]) -> TerminalWays:
    """The planner's climb grid as layout_planner.build_coarse_grid reads it from tools_layout.read_terrain (its
    playable rectangle, water and crossings), without the ponds, and each terminal's disc on it."""
    step: int = layout_planner.COARSE_STEP_VERTICES
    play_mask: np.ndarray
    _, play_mask = read_play_rect(document)
    playable: np.ndarray = play_mask[::step, ::step]
    shape: tuple[int, int] = playable.shape
    crossings: tuple[layout_planner.Crossing, ...] = river_crossings.list_planner_crossings(document)
    crossing: np.ndarray = layout_planner.rasterize_crossings(crossings, shape)
    touching_slopes_degrees: np.ndarray = layout_planner.measure_cell_touching_slope_degrees(
        slope_rule.slope_plane(document.heights))
    climb: np.ndarray = (touching_slopes_degrees > slope_map.threshold_degrees()) & ~crossing
    water: np.ndarray = layout_planner.rasterize_touching(river_crossings.rasterize_water(document), shape) & ~crossing
    terminals: list[np.ndarray] = [_build_coarse_disc(shape, base, BASE_TERMINAL_RADIUS_WORLD) for base in bases]
    for item in crossings:
        terminals += [_build_coarse_disc(shape, end, CROSSING_END_TERMINAL_RADIUS_WORLD)
                      for end in (item.start, item.end)]
    return TerminalWays(playable & ~climb & ~water, crossing, tuple(terminals))


def _build_coarse_disc(shape: tuple[int, int], centre_world: tuple[float, float], radius_world: float) -> np.ndarray:
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(shape) * layout_planner.COARSE_STEP_WORLD
    return np.hypot(cols_world - centre_world[0], rows_world - centre_world[1]) <= radius_world


def _grow_route_pond_clearance(ponds: np.ndarray) -> np.ndarray:
    """Vertices within ROUTE_POND_CLEARANCE_WORLD of ponds: the keep-off ring every road keeps out of."""
    clearance: np.ndarray = np.zeros(ponds.shape, dtype=bool)
    if not ponds.any():
        return clearance
    # Only a fixed-radius neighbourhood is needed for each trial, not a whole-map distance transform.
    radius: int = ROUTE_POND_CLEARANCE_STEPS
    padded: np.ndarray = np.pad(ponds, radius)
    for row, col in ROUTE_POND_CLEARANCE_OFFSETS:
        clearance |= padded[radius + row:radius + row + ponds.shape[0],
                              radius + col:radius + col + ponds.shape[1]]
    return clearance


def _build_pond_route_obstacle(ground: SiteGround, ponds: np.ndarray) -> np.ndarray:
    """Match the router's keep-off plus leaf band, including its exemption beside base approaches."""
    clearance: np.ndarray = _grow_route_pond_clearance(ponds)
    if not ponds.any():
        return clearance
    band_steps: int = round(layout_planner.POND_SIDE_STEPS * layout_planner.COARSE_STEP_WORLD / shaping.CELL)
    band: np.ndarray = relief_raster.grow_mask(clearance, band_steps)
    if ground.leaf_band_allowed is not None:
        band &= ground.leaf_band_allowed
    return clearance | band


def _build_pond_access(ground: SiteGround, placed: Sequence[PondPlan]) -> PondAccess:
    taken: np.ndarray = np.zeros(ground.region.shape, dtype=bool)
    for plan in placed:
        taken |= plan.mask
    passable: np.ndarray = ground.passable & ~_build_pond_route_obstacle(ground, taken)
    labels: np.ndarray = relief_raster.label_components(passable)[0]
    if ground.terminal_ways is None:
        return PondAccess(passable, labels)
    closed_ways: np.ndarray = _find_ways_closed_by_ponds(ground.terminal_ways, taken)
    joined_pairs: tuple[tuple[int, int], ...] = _list_joined_terminal_pairs(ground.terminal_ways, closed_ways)
    return PondAccess(passable, labels, closed_ways, joined_pairs)


def _find_ways_closed_by_ponds(ways: TerminalWays, ponds: np.ndarray) -> np.ndarray:
    """Climb-grid cells a road keeps off round ponds: the keep-off ring layout_planner reads from the recorded ponds,
    open on a crossing's strip as the planner leaves it."""
    step: int = layout_planner.COARSE_STEP_VERTICES
    return _grow_route_pond_clearance(ponds)[::step, ::step] & ~ways.crossing


def _list_joined_terminal_pairs(ways: TerminalWays, closed_ways: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Pairs of terminals (indices into ways.terminals) that open ground joins round closed_ways, read
    four-connected as layout_planner.can_join_bases reads the bases."""
    open_ground: np.ndarray = ways.passable & ~closed_ways
    for terminal in ways.terminals:
        open_ground |= terminal
    labels: np.ndarray = relief_raster.label_components(open_ground)[0]
    terminal_labels: list[set[int]] = [set(labels[terminal].tolist()) - {0} for terminal in ways.terminals]
    return tuple((first, second) for first, second in combinations(range(len(terminal_labels)), 2)
                 if terminal_labels[first] & terminal_labels[second])


def _is_cutting_terminal_way(ground: SiteGround, mask: np.ndarray, access: PondAccess) -> bool:
    """Whether a pond on mask, with the ROUTE_POND_CLEARANCE_WORLD ring roads keep off it, parts two terminals the
    planner's climb grid joins round the earlier ponds."""
    if ground.terminal_ways is None or not access.joined_pairs:
        return False
    assert access.closed_ways is not None, "_build_pond_access closes ways whenever the ground has terminal ways"
    closed_ways: np.ndarray = access.closed_ways | _find_ways_closed_by_ponds(ground.terminal_ways, mask)
    still_joined: set[tuple[int, int]] = set(_list_joined_terminal_pairs(ground.terminal_ways, closed_ways))
    return any(pair not in still_joined for pair in access.joined_pairs)


def _is_covering_crossing_way(ground: SiteGround, mask: np.ndarray) -> bool:
    """Whether a pond on mask, with its keep-off ring and the band only its own spur may enter, covers a River
    crossing's way, so no trail could reach that crossing's ramp."""
    if ground.crossing_ways is None:
        return False
    return bool((_build_pond_route_obstacle(ground, mask) & ground.crossing_ways).any())


def _is_severing(ground: SiteGround, mask: np.ndarray, placed: Sequence[PondPlan],
                  access: PondAccess | None = None) -> bool:
    """Whether a pond on mask, with the ROUTE_POND_CLEARANCE_WORLD routes keep off it and the band round that only
    its own spur may enter (a pond is a leaf, layout_planner.POND_SIDE_STEPS), splits the passable ground the earlier
    ponds leave into more pieces: a pond in the one valley between two massifs cut the bases apart (Felucia seed 1:
    no walk joined them, so plan_markers found no marker at all), and a pond whose band filled a valley forced a
    second road through it."""
    before: PondAccess = access if access is not None else _build_pond_access(ground, placed)
    passable_after: np.ndarray = before.passable & ~_build_pond_route_obstacle(ground, mask)
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(passable_after)
    sizes: np.ndarray = np.bincount(labels.ravel(), minlength=count + 1)
    min_cells: float = SEVERED_GROUND_MIN_HECTARES * HECTARE_SQUARE_WORLD / shaping.CELL ** 2
    surviving_labels: np.ndarray = np.flatnonzero(sizes >= min_cells)
    surviving_labels = surviving_labels[surviving_labels > 0]
    origins: np.ndarray = np.zeros(count + 1, dtype=np.int32)
    np.maximum.at(origins, labels.ravel(), before.labels.ravel())
    # Count fragments per original component: consuming one island must not conceal a split elsewhere.
    return bool(np.any(np.bincount(origins[surviving_labels]) > 1))


def _place_pond(rng: np.random.Generator, ground: SiteGround, area_square_world: float, wants_inner: bool,
                depth_world: float, placed: Sequence[PondPlan]) -> PondTrial:
    """One pond clearing held ground and earlier ponds without severing a walk or parting two terminals; try the
    preferred area first, then the other local hollows before giving up."""
    rejections: Counter[str] = Counter()
    if not ground.candidates.any():
        return PondTrial(None, rejections)
    preferred: np.ndarray = ground.candidates & (ground.inner if wants_inner else ~ground.inner)
    taken: np.ndarray = np.zeros(ground.region.shape, dtype=bool)
    for other in placed:
        taken |= other.mask
    pond_distance_world: np.ndarray = relief_raster.measure_distance_cells(taken) * shaping.CELL
    access: PondAccess = _build_pond_access(ground, placed)
    # Interior share is a preference, not a reason to discard an otherwise fitting basin.
    pools: list[np.ndarray] = [preferred, ground.candidates & ~preferred]
    for pool in pools:
        trial: PondTrial = _try_pond_centres(rng, ground, pool, pond_distance_world, area_square_world, depth_world,
                                             access)
        rejections += trial.rejections
        if trial.plan is not None:
            return PondTrial(trial.plan, rejections)
    return PondTrial(None, rejections)


def _try_pond_centres(rng: np.random.Generator, ground: SiteGround, pool: np.ndarray,
                      pond_distance_world: np.ndarray, area_square_world: float, depth_world: float,
                      access: PondAccess) -> PondTrial:
    rejections: Counter[str] = Counter()
    pool_rows: np.ndarray
    pool_cols: np.ndarray
    pool_rows, pool_cols = np.nonzero(pool)
    # Do not spend attempts repeatedly visiting the same centre in a small hollow.
    picks: np.ndarray = rng.choice(pool_rows.size, min(SITE_ATTEMPTS_PER_POND, pool_rows.size), replace=False)
    if ground.site_heights_world is not None:
        elevations_world: np.ndarray = ground.site_heights_world[pool_rows[picks], pool_cols[picks]]
        picks = picks[np.argsort(elevations_world, kind="stable")]
    fits_basin: np.ndarray = (ground.region & ~ground.heaps
                              & (ground.blocked_distance_world >= POND_CLEARANCE_WORLD)
                              & (ground.cliff_distance_world > 0.0) & (pond_distance_world >= POND_GAP_WORLD))
    if ground.valley_floor is not None:
        fits_basin &= ~ground.valley_floor
    for pick in picks:
        if not fits_basin[pool_rows[pick], pool_cols[pick]]:
            centre: np.ndarray = np.zeros(pool.shape, dtype=bool)
            centre[pool_rows[pick], pool_cols[pick]] = True
            rejections[_find_rejecting_mask(ground, centre, pond_distance_world)] += 1
            continue
        centre_world: tuple[float, float] = (float(pool_cols[pick]) * shaping.CELL,
                                             float(pool_rows[pick]) * shaping.CELL)
        aspect_ratio: float
        heading_radians: float
        aspect_ratio, heading_radians = _measure_hollow_shape(fits_basin, centre_world, area_square_world)
        outline_world: tuple[tuple[float, float], ...] = generate_pond_outline(
            rng, centre_world, area_square_world, aspect_ratio, heading_radians)
        mask: np.ndarray = masking.polygon_plane(outline_world, ground.region.shape)
        rejecting_mask: str | None = _find_rejecting_mask(ground, mask, pond_distance_world)
        if rejecting_mask is None and _is_covering_crossing_way(ground, mask):
            rejecting_mask = LOST_TO_RIVER_CROSSINGS
        if rejecting_mask is None and _is_severing(ground, mask, (), access):
            rejecting_mask = LOST_TO_SEVERED_GROUND
        if rejecting_mask is None and _is_cutting_terminal_way(ground, mask, access):
            rejecting_mask = LOST_TO_TERMINAL_WAYS
        if rejecting_mask is None:
            return PondTrial(PondPlan(outline_world, mask, centre_world, depth_world), rejections)
        rejections[rejecting_mask] += 1
    return PondTrial(None, rejections)


def _find_rejecting_mask(ground: SiteGround, mask: np.ndarray, pond_distance_world: np.ndarray) -> str | None:
    """The first mask an outline on mask breaks (LOST_TO_*): leaving the region, a heap, a valley floor, held
    ground, a cliff or another pond's gap; None when it fits them all."""
    if not mask.any() or not ground.region[mask].all():
        return LOST_TO_REGION
    if (mask & ground.heaps).any():
        return LOST_TO_HEAPS
    if ground.valley_floor is not None and (mask & ground.valley_floor).any():
        return LOST_TO_VALLEY_FLOOR
    if float(ground.blocked_distance_world[mask].min()) < POND_CLEARANCE_WORLD:
        return next((name for name, distance_world in ground.held_distances_world
                     if float(distance_world[mask].min()) < POND_CLEARANCE_WORLD), LOST_TO_HELD_GROUND)
    if float(ground.cliff_distance_world[mask].min()) <= 0.0:
        return LOST_TO_CLIFFS
    if float(pond_distance_world[mask].min()) < POND_GAP_WORLD:
        return LOST_TO_OTHER_PONDS
    return None


def _measure_hollow_shape(open_ground: np.ndarray, centre_world: tuple[float, float],
                           area_square_world: float) -> tuple[float, float]:
    """Aspect and heading of the open pocket around a proposed pond, so its long axis follows the valley."""
    radius_cells: int = math.ceil(math.sqrt(area_square_world / math.pi) * HOLLOW_FIT_RADIUS_RATIO / shaping.CELL)
    centre_col: int = round(centre_world[0] / shaping.CELL)
    centre_row: int = round(centre_world[1] / shaping.CELL)
    rows: slice = slice(max(0, centre_row - radius_cells), centre_row + radius_cells + 1)
    cols: slice = slice(max(0, centre_col - radius_cells), centre_col + radius_cells + 1)
    labels: np.ndarray = relief_raster.label_components(open_ground[rows, cols])[0]
    pocket_label: int = int(labels[centre_row - rows.start, centre_col - cols.start])
    cells: np.ndarray = np.argwhere(labels == pocket_label)
    if len(cells) < relief_profile.ELONGATION_MIN_CELLS:
        return 1.0, 0.0
    eigenvalues: np.ndarray
    axes: np.ndarray
    eigenvalues, axes = np.linalg.eigh(np.cov(cells.T) + np.eye(len(centre_world)) * relief_profile.CELL_SELF_VARIANCE)
    aspect_ratio: float = float(np.clip(math.sqrt(eigenvalues[-1] / eigenvalues[0]), 1.0, HOLLOW_MAX_ASPECT_RATIO))
    return aspect_ratio, math.atan2(float(axes[0, -1]), float(axes[1, -1]))


def _measure_region_share(document: MapDocument, region: np.ndarray) -> float:
    """region's share of the playable area."""
    playable: np.ndarray = reference.build_playable_mask(document)
    return float((region & playable).sum() / playable.sum())


def count_requested_ponds(document: MapDocument, profile: WaterProfile, region: np.ndarray) -> int:
    """The profile's pond density over region's part of the playable area: a first sink's pond count."""
    playable: np.ndarray = reference.build_playable_mask(document)
    region_km2: float = float((region & playable).sum()) * shaping.CELL ** 2 / SQUARE_KILOMETRE_SQUARE_WORLD
    return max(1, round(profile.pond_count_per_km2 * region_km2))


def count_top_up_ponds(document: MapDocument, profile: WaterProfile, pond_bed_share: float,
                       region: np.ndarray) -> int:
    """Ponds of the learned typical size (the geometric middle of its area range) that cover pond_bed_share over
    region: a top-up spread over the density count would sink specks under MIN_WET_COMPONENT_HECTARES."""
    typical_square_world: float = _measure_typical_pond_hectares(profile) * HECTARE_SQUARE_WORLD
    total_square_world: float = (pond_bed_share * document.heights.size * shaping.CELL ** 2
                                 * _measure_region_share(document, region))
    return max(1, round(total_square_world / typical_square_world))


def _measure_typical_pond_hectares(profile: WaterProfile) -> float:
    low_hectares, high_hectares = profile.pond_area_hectares
    return math.sqrt(low_hectares * high_hectares)


def _plan_ponds(document: MapDocument, profile: WaterProfile, pond_bed_share: float, requested_count: int,
                level_world: float, region: np.ndarray, bases: Sequence[tuple[float, float]],
                kept_ponds: Sequence[PondPlan], rng: np.random.Generator,
                provider: TemplateProvider, corridor_width_world: float) -> PondPlanning:
    """Up to requested_count new ponds sharing pond_bed_share (the share of the map the ponds may cover) scaled to
    region's part of the playable area, the learned share of them in the inner playable area, each clear of
    kept_ponds and of one another, and off the valley floors corridor_width_world sizes (_build_valley_floor)."""
    total_square_world: float = (pond_bed_share * document.heights.size * shaping.CELL ** 2
                                 * _measure_region_share(document, region))
    areas_square_world: np.ndarray = _sample_pond_areas_square_world(rng, profile, requested_count,
                                                                     total_square_world)
    inner_count: int = round(profile.interior_pond_share * requested_count)
    wants_inner: np.ndarray = rng.permutation(np.arange(requested_count) < inner_count)
    ground: SiteGround = _find_site_ground(document, level_world, region, bases, provider, corridor_width_world)
    plans: list[PondPlan] = []
    missed: list[MissedPond] = []
    for area_square_world, is_inner in zip(areas_square_world, wants_inner):
        depth_world: float = profile.pond_depth_world * (1.0 + rng.uniform(-DEPTH_JITTER_RATIO, DEPTH_JITTER_RATIO))
        trial: PondTrial = _place_pond(rng, ground, float(area_square_world), bool(is_inner), depth_world,
                                       [*kept_ponds, *plans])
        if trial.plan is None:
            missed.append(MissedPond(float(area_square_world), bool(is_inner), depth_world,
                                     _choose_lost_to(trial.rejections)))
            continue
        plans.append(trial.plan)
    # Give every full-size basin its chance first; an early shrunk pond must not displace a later larger one.
    min_area_square_world: float = (max(profile.pond_area_hectares[0], MIN_WET_COMPONENT_HECTARES)
                                     * HECTARE_SQUARE_WORLD)
    lost_by_mask: Counter[str] = Counter()
    # Each missed basin shrinks strictly until it reaches this floor; a fixed retry count stranded fitting hollows.
    while missed:
        remaining: list[MissedPond] = []
        for pond in missed:
            if pond.area_square_world <= min_area_square_world:
                lost_by_mask[pond.lost_to] += 1
                continue
            fitting_area_square_world: float = max(min_area_square_world,
                                                   pond.area_square_world * POND_SHRINK_AREA_RATIO)
            trial = _place_pond(rng, ground, fitting_area_square_world, pond.is_inner, pond.depth_world,
                                [*kept_ponds, *plans])
            if trial.plan is None:
                remaining.append(replace(pond, area_square_world=fitting_area_square_world,
                                         lost_to=_choose_lost_to(trial.rejections)))
                continue
            plans.append(trial.plan)
        missed = remaining
    return PondPlanning(plans, dict(lost_by_mask))


def _choose_lost_to(rejections: Counter[str]) -> str:
    """The mask that turned away most of a search's outlines; LOST_TO_NO_OPEN_LOW_GROUND when it proposed none."""
    if not rejections:
        return LOST_TO_NO_OPEN_LOW_GROUND
    return rejections.most_common(1)[0][0]


def _smooth_minimum(first: np.ndarray, second: np.ndarray, blend_world: float) -> np.ndarray:
    """The lower of two surfaces, rounded over blend_world where they meet (polynomial smooth minimum)."""
    mix: np.ndarray = np.clip(0.5 + 0.5 * (second - first) / blend_world, 0.0, 1.0)
    return second * (1.0 - mix) + first * mix - blend_world * mix * (1.0 - mix)


def measure_pond_site_world(heights_world: np.ndarray, plan: PondPlan) -> float:
    """The ground a pond is sunk into: POND_SITE_GROUND_PERCENT of the heights under its outline."""
    return float(np.percentile(heights_world[plan.mask], POND_SITE_GROUND_PERCENT))


def choose_pond_table_world(heights_world: np.ndarray, plans: Sequence[PondPlan], kept: np.ndarray,
                            level_world: float) -> float:
    """A table sink_ponds set, raised to POND_TABLE_FREEBOARD_WORLD under the lowest pond's ground and under every
    kept cell (plates and corridors are held, so they could not be filled above it); never lowered.

    A table under the map's lowest ground sank every pond in low ground well above it into a pit as deep again as
    the pond (temperate replay: sites 13-28 world units over the table)."""
    lowest_world: float = min(measure_pond_site_world(heights_world, plan) for plan in plans)
    if kept.any():
        lowest_world = min(lowest_world, float(heights_world[kept].min()))
    return max(level_world, float(math.floor(lowest_world - POND_TABLE_FREEBOARD_WORLD)))


def fill_below_table_world(heights_world: np.ndarray, plans: Sequence[PondPlan], level_world: float) -> np.ndarray:
    """heights_world with dry ground below the raised table filled up to POND_TABLE_FREEBOARD_WORLD over it, rounded
    where it meets the old ground, so only the ponds flood; ground under the outlines is left to the basins."""
    ponds: np.ndarray = np.logical_or.reduce([plan.mask for plan in plans])
    floor_world: np.ndarray = np.full(heights_world.shape, level_world + POND_TABLE_FREEBOARD_WORLD)
    # A smooth maximum is a smooth minimum of the negated surfaces.
    filled_world: np.ndarray = -_smooth_minimum(-heights_world, -floor_world, SHORE_BLEND_WORLD)
    return np.where(ponds, heights_world, filled_world)


def invert_smoothstep(value: float) -> float:
    """The t in [0, 1] whose relief_raster.smoothstep (3t^2 - 2t^3) is value, for value in [0, 1]."""
    return 0.5 - math.sin(math.asin(1.0 - 2.0 * value) / 3.0)


def choose_bowl_run_world(inside_world: np.ndarray, depth_world: float, shallow_share: float) -> float:
    """The run over which a pond's bed falls (as a smoothstep) from the waterline to depth_world, chosen so the share
    of its cells less than POND_SHALLOW_DEPTH_WORLD deep comes nearest shallow_share; inside_world holds each pond
    cell's distance in from the shore. At least MIN_BOWL_WIDTH_WORLD.

    an earlier forest test's run, the depth over the shore slope times 1.5, was wider than its 5 ha ponds: they never reached
    depth and 51-72% of their cells stood under 5 deep, against 13-22% on shipped Endor."""
    if depth_world <= POND_SHALLOW_DEPTH_WORLD:
        return MIN_BOWL_WIDTH_WORLD
    shallow_run_ratio: float = invert_smoothstep(POND_SHALLOW_DEPTH_WORLD / depth_world)
    distances_world: np.ndarray = np.sort(inside_world)
    values_world: np.ndarray = np.unique(distances_world)
    # Cells lie at a few distinct distances from the shore, so the shallow edge falls between two of them.
    edges_world: np.ndarray = np.concatenate(([values_world[0] / 2], (values_world[:-1] + values_world[1:]) / 2,
                                              [values_world[-1] + shaping.CELL]))
    shallow_counts: np.ndarray = np.searchsorted(distances_world, edges_world)
    edge_world: float = float(edges_world[np.argmin(np.abs(shallow_counts - shallow_share * distances_world.size))])
    return max(edge_world / shallow_run_ratio, MIN_BOWL_WIDTH_WORLD)


def carve_basins_world(heights_world: np.ndarray, plans: Sequence[PondPlan], level_world: float,
                       shore_slope_degrees: float, shallow_share: float) -> np.ndarray:
    """heights_world with every planned pond sunk: under its outline a bowl falling from the waterline to the
    pond's depth over choose_bowl_run_world's run (shallow_share of its cells under POND_SHALLOW_DEPTH_WORLD deep);
    around it the ground lowered by how far the pond's site stands over a shore rising at shore_slope_degrees over
    SHORE_RING_WORLD, then a hollow rising at HOLLOW_SLOPE_DEGREES, fading to nothing where
    that rise reaches the site, never under POND_TABLE_FREEBOARD_WORLD over the table and never over a bank rising
    from there at MAX_BANK_SLOPE_DEGREES.

    The hollow lowers the old ground rather than replacing it: the hollow's cone taken as a ceiling shaved every cell
    above it within reach, 79% of the generated massif cells on the temperate replay by 48 world units on average."""
    ponds: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    depths_world: np.ndarray = np.zeros(heights_world.shape)
    drop_world: np.ndarray = np.zeros(heights_world.shape)
    rise_ratio: float = math.tan(math.radians(max(shore_slope_degrees, MIN_SHORE_SLOPE_DEGREES)))
    hollow_rise_ratio: float = math.tan(math.radians(HOLLOW_SLOPE_DEGREES))
    for plan in plans:
        ponds |= plan.mask
        depths_world[plan.mask] = plan.depth_world
        plan_outside_world: np.ndarray = relief_raster.measure_distance_cells(plan.mask) * shaping.CELL
        rise_world: np.ndarray = (level_world + rise_ratio * np.minimum(plan_outside_world, SHORE_RING_WORLD)
                                  + hollow_rise_ratio * np.maximum(plan_outside_world - SHORE_RING_WORLD, 0.0))
        site_above_rise_world: np.ndarray = measure_pond_site_world(heights_world, plan) - rise_world
        # A smooth maximum with 0, so the hollow's edge is rounded rather than a crease.
        hollow_world: np.ndarray = -_smooth_minimum(-site_above_rise_world, np.zeros(heights_world.shape),
                                                    SHORE_BLEND_WORLD)
        # A hollow is never deeper than its pond; the bank cut below meets the water from there. Under a table far
        # below the site uncapped hollows changed 74,366 vertices and tilted most
        # of the map's flat ground.
        drop_world = np.maximum(drop_world, np.minimum(hollow_world, plan.depth_world))
    inside_world: np.ndarray = relief_raster.measure_distance_cells(~ponds) * shaping.CELL
    bowl_width_world: np.ndarray = np.full(heights_world.shape, MIN_BOWL_WIDTH_WORLD)
    for plan in plans:
        bowl_width_world[plan.mask] = choose_bowl_run_world(inside_world[plan.mask], plan.depth_world, shallow_share)
    bowl_world: np.ndarray = level_world - depths_world * relief_raster.smoothstep(inside_world / bowl_width_world)
    # Dry ground is never lowered under the freeboard: where the site stands over the ground beside a pond, the shore
    # flattens there, as shipped Endor's lowland round its ponds.
    shelf_world: np.ndarray = np.minimum(heights_world, level_world + POND_TABLE_FREEBOARD_WORLD)
    lowered_world: np.ndarray = np.maximum(heights_world - drop_world, shelf_world)
    # Where the outline climbs a slope, the ground over its high side is cut back to a bank of at most
    # MAX_BANK_SLOPE_DEGREES from the shelf, rather than standing as a step over the water.
    outside_world: np.ndarray = relief_raster.measure_distance_cells(ponds) * shaping.CELL
    bank_world: np.ndarray = (level_world + POND_TABLE_FREEBOARD_WORLD
                              + math.tan(math.radians(MAX_BANK_SLOPE_DEGREES)) * outside_world)
    banked_world: np.ndarray = np.minimum(_smooth_minimum(lowered_world, bank_world, SHORE_BLEND_WORLD), lowered_world)
    return np.where(ponds, np.minimum(bowl_world, heights_world), banked_world)


def _write_basins(document: MapDocument, carved_world: np.ndarray) -> ToolResult:
    """One height write of the carved basins and the ground filled under the table, holding plates and stored
    corridors as earlier layers left them."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    is_changed: np.ndarray = np.abs(carved_world - heights_world) > document.height_scale / 2
    held_ratio: np.ndarray = _measure_kept_ground_ratio(document, KEPT_GROUND_HOLD_FADE_WORLD)
    weight: np.ndarray = (is_changed * (1.0 - held_ratio)).astype(np.float32)
    shape: tuple[int, int] = document.heights.shape
    return _apply_window(document, shaping.Window(slice(0, shape[0]), slice(0, shape[1]), weight, carved_world),
                         SINK_PONDS_TITLE)


def _find_shore_slot(document: MapDocument, name: str) -> int | None:
    """The unlocked session slot holding texture name (extension and case ignored), else None."""
    wanted: str = PurePath(name).stem.casefold()
    for slot, loaded in enumerate(document.layer_names or ()):
        is_match: bool = bool(loaded) and PurePath(loaded).stem.casefold() == wanted
        if is_match and not fields.read_value(document, "terrain.layer_lock", {"slot": slot}):
            return slot
    return None


def _choose_shore_patch_cells(noise: np.ndarray, free: np.ndarray, shore: np.ndarray, distance_world: np.ndarray,
                              band_shares: Sequence[float]) -> np.ndarray:
    """In each SHORE_COVER_BAND_WORLD band of shore, the free cells where noise is highest, as many as band_shares
    asks of the whole band: patches that follow the noise across the bands."""
    chosen: np.ndarray = np.zeros(shore.shape, dtype=bool)
    for index, share in enumerate(band_shares):
        band: np.ndarray = (shore & (distance_world > index * SHORE_COVER_BAND_WORLD)
                            & (distance_world <= (index + 1) * SHORE_COVER_BAND_WORLD))
        wanted_count: int = round(share * int(band.sum()))
        candidates: np.ndarray = np.flatnonzero(band & free)
        if wanted_count == 0 or not candidates.size:
            continue
        strongest: np.ndarray = candidates[np.argsort(noise.flat[candidates])[::-1][:wanted_count]]
        chosen.flat[strongest] = True
    return chosen


def paint_shores(document: MapDocument, plans: Sequence[PondPlan], profile: WaterProfile,
                 rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Paint each pond's bed with the first shore slot and, in every SHORE_COVER_BAND_WORLD band of dry shore out to
    SHORE_RING_WORLD, each shore slot over its learned share of the band (WaterProfile.shore_cover) in patches where
    its own smooth noise is highest. Protected plates and roads are skipped; the rest of the shore keeps its paint
    for paint_from_reference. Returns the textures painted and the shore textures the session has not loaded.

    95% of its ground within 40 of the water was bare mud and
    sand, against 30% on shipped Endor."""
    missing: list[str] = [name for name in profile.shore_slots if _find_shore_slot(document, name) is None]
    ponds: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for plan in plans:
        ponds |= plan.mask
    protected: np.ndarray = protected_plate_mask(document) | protected_road_mask(document)
    distance_world: np.ndarray = relief_raster.measure_distance_cells(ponds) * shaping.CELL
    shore: np.ndarray = ~ponds & ~protected & (distance_world <= SHORE_RING_WORLD)
    cells_by_slot: dict[int, np.ndarray] = {}
    bed_slot: int | None = _find_shore_slot(document, profile.shore_slots[0]) if profile.shore_slots else None
    if bed_slot is not None:
        cells_by_slot[bed_slot] = ponds & ~protected
    taken: np.ndarray = np.zeros(ponds.shape, dtype=bool)
    for name, band_shares in profile.shore_cover:
        slot: int | None = _find_shore_slot(document, name)
        if slot is None:
            continue
        noise: np.ndarray = relief_raster.lattice_noise(ponds.shape, SHORE_PAINT_NOISE_SCALE_WORLD, rng)
        cells: np.ndarray = _choose_shore_patch_cells(noise, ~taken, shore, distance_world, band_shares)
        taken |= cells
        cells_by_slot[slot] = cells_by_slot.get(slot, np.zeros(ponds.shape, dtype=bool)) | cells
    for slot, cells in cells_by_slot.items():
        window: shaping.Window = shaping.Window(slice(0, ponds.shape[0]), slice(0, ponds.shape[1]),
                                                cells.astype(np.float32), np.zeros(ponds.shape))
        brushes.fill_window(document, window, "layers", slot, label="Pond shore paint")
    painted_slots: set[int] = {slot for slot, cells in cells_by_slot.items() if cells.any()}
    painted: list[str] = [name for name in profile.shore_slots if _find_shore_slot(document, name) in painted_slots]
    return painted, missing


def code_pond_water(document: MapDocument, plans: Sequence[PondPlan], level_world: float,
                    profile: WaterProfile) -> int:
    """Code the ponds' water paths.WATER (mutating passability) in every depth band where the reference blocks at
    least MIN_WET_BLOCKED_SHARE_RATIO of its slope-Clear pond cells; returns the cells newly coded.

    an earlier forest test left every pond cell the slope rule calls Clear coded Clear, so vehicles drove through its ponds;
    shipped Endor blocks 71-92% of them by depth band, while Alderaan and Corellia leave shallow water Clear."""
    if document.passability is None or not profile.wet_blocked_shares:
        return 0
    ponds: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for plan in plans:
        ponds |= plan.mask
    depths_world: np.ndarray = level_world - document.heights.astype(np.float64) * document.height_scale
    blocked: np.ndarray = np.zeros(ponds.shape, dtype=bool)
    for (low_world, high_world), share in zip(WET_BLOCKED_DEPTH_BANDS_WORLD, profile.wet_blocked_shares):
        if share >= MIN_WET_BLOCKED_SHARE_RATIO:
            blocked |= ponds & (depths_world > low_world) & (depths_world <= high_world)
    newly_coded: np.ndarray = blocked & (document.passability != paths.WATER)
    if not newly_coded.any():
        return 0
    codes: np.ndarray = document.passability.copy()
    codes[newly_coded] = paths.WATER
    document._apply_plane("passability", slice(0, codes.shape[0]), slice(0, codes.shape[1]), codes,
                          label="Pond water codes")
    return int(newly_coded.sum())


def _choose_region(document: MapDocument, arguments: SinkPondsArguments, lake_area_square_world: float) -> np.ndarray:
    playable: np.ndarray = reference.build_playable_mask(document)
    if "polygon" in arguments:
        playable &= masking.polygon_plane(polygon_points(arguments["polygon"]), playable.shape)
    if "lake_at" in arguments:
        centre_x: float
        centre_y: float
        centre_x, centre_y = arguments["lake_at"]
        half_side_world: float = LAKE_SEARCH_HALF_SIDE_RATIO * math.sqrt(lake_area_square_world)
        left: float = centre_x - half_side_world
        right: float = centre_x + half_side_world
        bottom: float = centre_y - half_side_world
        top: float = centre_y + half_side_world
        playable &= masking.polygon_plane(((left, bottom), (right, bottom), (right, top), (left, top)), playable.shape)
    return playable


def _crop_to_region(field: np.ndarray, region: np.ndarray) -> np.ndarray:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(region)
    return field[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _resample(field: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows: np.ndarray = np.linspace(0.0, field.shape[0] - 1.0, shape[0])[:, None] * np.ones((1, shape[1]))
    cols: np.ndarray = np.ones((shape[0], 1)) * np.linspace(0.0, field.shape[1] - 1.0, shape[1])[None, :]
    return relief_raster.sample_bilinear(field, rows, cols)


def _correlate(first: np.ndarray, second: np.ndarray) -> float:
    first_centred: np.ndarray = first - first.mean()
    second_centred: np.ndarray = second - second.mean()
    norm: float = float(np.sqrt(np.sum(first_centred ** 2) * np.sum(second_centred ** 2)))
    return float(np.sum(first_centred * second_centred)) / norm if norm > 0 else 0.0


def measure_layout_correlation(session_depth_world: np.ndarray, session_region: np.ndarray,
                               reference_depth_world: np.ndarray, reference_region: np.ndarray) -> float:
    """Highest correlation of the session's whole water layout with the reference's, over every turn and mirror.

    Both depth fields are blurred over LAYOUT_NOVELTY_BLUR_WORLD and the session's playable box is resampled onto
    the reference's, so a copied, moved a little, turned or mirrored layout still scores near 1."""
    reference_box: np.ndarray = _crop_to_region(low_pass_world(reference_depth_world, LAYOUT_NOVELTY_BLUR_WORLD),
                                                reference_region)
    session_box: np.ndarray = _crop_to_region(low_pass_world(session_depth_world, LAYOUT_NOVELTY_BLUR_WORLD),
                                              session_region)
    best: float = 0.0
    for transform in range(DIHEDRAL_TRANSFORM_COUNT):
        turned: np.ndarray = np.rot90(session_box, transform % QUARTER_TURNS)
        oriented: np.ndarray = turned[:, ::-1] if transform >= QUARTER_TURNS else turned
        best = max(best, _correlate(_resample(oriented, reference_box.shape), reference_box))
    return best


def _measure_novelty(learned: LearnedWater, document: MapDocument) -> dict[str, float]:
    if learned.reference_depth_world is None:
        return {}
    correlation: float = measure_layout_correlation(
        measure_depth_below_table_world(document), reference.build_playable_mask(document),
        learned.reference_depth_world, learned.reference_region)
    return {"max_reference_correlation": round(correlation, 3),
            "novelty_warning_correlation": relief_profile.NOVELTY_MAX_CORRELATION}


def _round_profile(profile: WaterProfile) -> dict[str, object]:
    rounded: dict[str, object] = {}
    for name, value in asdict(profile).items():
        is_float_range: bool = isinstance(value, tuple) and bool(value) and isinstance(value[0], float)
        if isinstance(value, float):
            rounded[name] = round(value, 4)
        elif is_float_range:
            rounded[name] = tuple(round(item, 1) for item in value)
        else:
            rounded[name] = value
    return rounded


def choose_target_bed_share(learned: LearnedWater) -> float:
    """The water bed share to reach: the reference map's whole water bed share, or the pool's pond bed share."""
    if learned.reference_water_bed_share is not None:
        return learned.reference_water_bed_share
    return learned.profile.pond_bed_share


def _judge_gates(learned: LearnedWater, after: WaterProfile, after_bed_share: float,
                 channel_share: float) -> dict[str, dict[str, object]]:
    """The water layer's gates: bed share within BED_SHARE_GATE_FACTOR_RATIO of choose_target_bed_share and pond
    density at least POND_COUNT_GATE_RATIO of the profile's. A stored River's channel_share (census
    CHANNEL_BED_METRIC, 0 without a River) is reported apart and taken off the bed share, as census judges it."""
    target_bed_share: float = choose_target_bed_share(learned)
    judged_bed_share: float = after_bed_share - channel_share
    minimum_bed_share: float = target_bed_share / BED_SHARE_GATE_FACTOR_RATIO
    maximum_bed_share: float = target_bed_share * BED_SHARE_GATE_FACTOR_RATIO
    minimum_count: float = learned.profile.pond_count_per_km2 * POND_COUNT_GATE_RATIO
    return {
        census.WATER_BED_METRIC: {"value": round(judged_bed_share, 4), "target": round(target_bed_share, 4),
                                  "factor": BED_SHARE_GATE_FACTOR_RATIO,
                                  "minimum": minimum_bed_share, "maximum": maximum_bed_share,
                                  "passed": minimum_bed_share <= judged_bed_share <= maximum_bed_share,
                                  census.CHANNEL_BED_METRIC: round(channel_share, 4)},
        census.POND_COUNT_METRIC: {"value": round(after.pond_count_per_km2, 4), "minimum": round(minimum_count, 4),
                                   "passed": after.pond_count_per_km2 >= minimum_count}}


def _describe_channels(profile: WaterProfile) -> str:
    if profile.channel_width_world is None:
        return ""
    low_world: float
    high_world: float
    low_world, high_world = profile.channel_width_world
    return (f"; the reference also holds channels {low_world:.0f}-{high_world:.0f} world units wide: cut them with "
            "carve_path recipe River")


def _collect_warnings(planning: PondPlanning, requested_count: int, missing: Sequence[str],
                      novelty: dict[str, float], bases: Sequence[tuple[float, float]]) -> list[str]:
    warnings: list[str] = []
    if not bases:
        warnings.append("Ponds could not keep base approaches open because no Team markers are placed; "
                        "place the Team markers first, then sink ponds")
    if len(planning.plans) < requested_count:
        warnings.append(f"Only {len(planning.plans)} of {requested_count} ponds fit local hollows while keeping held "
                        "ground, base approaches and the ways between bases and bridges open; ponds lost by mask: "
                        f"{_describe_lost_ponds(planning.lost_by_mask)}")
    if missing:
        warnings.append(f"Shore textures {', '.join(missing)} are not loaded; assign them with set_map_fields "
                        "(terrain.layer_color), call undo_edit and rerun, or paint the shores yourself")
    if novelty and novelty["max_reference_correlation"] > relief_profile.NOVELTY_MAX_CORRELATION:
        warnings.append(f"The ponds correlate {novelty['max_reference_correlation']} with the reference's water "
                        f"(warning above {relief_profile.NOVELTY_MAX_CORRELATION:g}); call undo_edit and try another seed")
    return warnings


def _describe_lost_ponds(lost_by_mask: dict[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in sorted(lost_by_mask.items(), key=lambda item: -item[1]))


def _list_pond_shortfall_warnings(pond_share: float, profile: WaterProfile) -> list[str]:
    if is_pond_share_reached(pond_share, profile.pond_bed_share):
        return []
    return [f"Ponds outside any River's reach cover {pond_share:.4f} of the map, short of the reference's "
            f"{profile.pond_bed_share:.4f}: no more open low ground fits a pond. Free low ground (move a plate or "
            "corridor off it), then call sink_ponds again to top the ponds up"]


def _top_up_ponds(document: MapDocument, profile: WaterProfile, level_world: float, region: np.ndarray,
                  bases: Sequence[tuple[float, float]], placed: Sequence[PondPlan],
                  rng: np.random.Generator, provider: TemplateProvider,
                  corridor_width_world: float) -> list[PondPlan]:
    """Sink more ponds of the learned size, up to MAX_TOP_UP_PASSES times, while the ponds outside every River's reach
    stand short of the reference's pond share (is_pond_share_reached): basins shrunk to fit, held ground and shores
    lowered under the table leave a pass under its budget. Returns the ponds sunk."""
    added: list[PondPlan] = []
    for _pass in range(MAX_TOP_UP_PASSES):
        pond_share: float = measure_pond_share_outside_rivers(document)
        if is_pond_share_reached(pond_share, profile.pond_bed_share):
            break
        shortfall_share: float = profile.pond_bed_share - pond_share
        plans: list[PondPlan] = _plan_ponds(
            document, profile, shortfall_share, count_top_up_ponds(document, profile, shortfall_share, region),
            level_world, region, bases, [*placed, *added], rng, provider, corridor_width_world).plans
        if not plans:
            break
        heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
        _write_basins(document, carve_basins_world(heights_world, plans, level_world, profile.shore_slope_degrees,
                                                   profile.pond_shallow_share))
        added += plans
    return added


def _clear_dressing_in_ponds(context: AgentContext, plans: Sequence[PondPlan]) -> list[int]:
    """Delete the trees and props (tools_objects.is_deck_dressing) standing in the ponds' water, which
    _build_held_ground lets a pond cover; returns their ids. The deletion is part of sink_ponds' undo step."""
    ponds: np.ndarray = np.zeros(context.document.heights.shape, dtype=bool)
    for plan in plans:
        ponds |= plan.mask
    cleared_ids: list[int] = []
    for placed in context.document.objects:
        row: int = int(round(placed.position[1] / shaping.CELL))
        col: int = int(round(placed.position[0] / shaping.CELL))
        is_in_pond: bool = 0 <= row < ponds.shape[0] and 0 <= col < ponds.shape[1] and bool(ponds[row, col])
        if is_in_pond and is_deck_dressing(context.provider.type_name(placed)):
            cleared_ids.append(placed.objectid)
    if cleared_ids:
        context.document.delete_objects(cleared_ids)
    return sorted(cleared_ids)


def sink_ponds(context: AgentContext, arguments: SinkPondsArguments) -> ToolResult:
    """Sink the learned number of new ponds in open low ground, or top up the ponds already sunk, until the ponds
    outside every River's reach reach the reference's pond share; paint their shores and record them; one undo entry."""
    document: MapDocument = require_land(context)
    learned: LearnedWater = _PREPARED_WATER.pop(document, None) or _read_sink_ponds_water(context, arguments)
    profile: WaterProfile = learned.profile
    channel_note: str = _describe_channels(profile)
    is_lake_requested: bool = "lake_at" in arguments
    if not is_lake_requested and profile.pond_count_per_km2 == 0:
        is_dry: bool = choose_target_bed_share(learned) <= census.DRY_MAP_MAX_WATER_BED_SHARE
        dry_table_action: str = _hide_water_for_dry_target(document, learned) if is_dry else TABLE_KEPT
        table_note: str = "" if dry_table_action == TABLE_KEPT else f"; water {dry_table_action}, so none shows"
        return ToolResult(f"No ponds sunk: {learned.source} has no ponds{channel_note}{table_note}",
                          {"changed": dry_table_action != TABLE_KEPT, "profile_source": learned.source,
                           "pond_count": 0, "water_table": dry_table_action, "profile": _round_profile(profile)})
    seed: int = int(arguments.get("seed", DEFAULT_SEED))
    rng: np.random.Generator = np.random.default_rng(seed)
    lake_area_square_world: float = (_measure_typical_pond_hectares(profile) * HECTARE_SQUARE_WORLD
                                     if is_lake_requested else 0.0)
    region: np.ndarray = _choose_region(document, arguments, lake_area_square_world)
    if is_lake_requested and not region.any():
        raise AgentToolError("The requested lake area does not overlap playable ground")
    bed_share_before: float = reference.measure_water_bed_share(document)
    flat_share_before: float = measure_playable_flat_share(document)
    approaches_before: dict[int, playability.BaseApproach] = playability.read_team_approaches(document,
                                                                                              context.provider)
    rim_rise_before_world: float | None = census.measure_limited_rim_rise_world_units(document)
    level_world: float
    table_action: str
    lake_share: float = lake_area_square_world / (document.heights.size * shaping.CELL ** 2)
    target_bed_share: float = lake_share if is_lake_requested else choose_target_bed_share(learned)
    level_world, table_action = _ensure_water_table(document, target_bed_share)
    # Ponds get the reference's own pond layer whatever channels hold; only water already standing in ponds outside
    # every River's reach comes off it. r49b forest charged a river holding 4.1% of the map to Endor's 4.2% water
    # share and sank no pond.
    existing_pond_share: float = measure_pond_share_outside_rivers(document)
    if not is_lake_requested and is_pond_share_reached(existing_pond_share, profile.pond_bed_share):
        return ToolResult(f"No ponds sunk: ponds outside any River's reach already cover {existing_pond_share:.3f} of "
                          f"the map, within {1 - POND_SHARE_REACHED_RATIO:.0%} of the reference's "
                          f"{profile.pond_bed_share:.3f} pond share; undo_edit the earlier sink_ponds to sink them "
                          f"again with another seed{channel_note}",
                          {"changed": table_action != TABLE_KEPT, "profile_source": learned.source, "pond_count": 0,
                           "water_table": table_action, "existing_pond_bed_share": round(existing_pond_share, 4),
                           "pond_bed_share_budget": 0.0, "profile": _round_profile(profile)})
    if is_lake_requested:
        playable_km2: float = (float(reference.build_playable_mask(document).sum()) * shaping.CELL ** 2
                               / SQUARE_KILOMETRE_SQUARE_WORLD)
        target_bed_share = existing_pond_share + lake_share
        profile = replace(profile, pond_count_per_km2=1 / playable_km2, pond_bed_share=target_bed_share)
        learned = replace(learned, profile=profile, reference_water_bed_share=target_bed_share)
    pond_bed_share: float = profile.pond_bed_share - existing_pond_share
    requested_count: int = 1 if is_lake_requested else (
        count_top_up_ponds(document, profile, pond_bed_share, region) if existing_pond_share > 0.0
        else count_requested_ponds(document, profile, region))
    # The planner scales its budget by the region's share; a requested lake keeps its learned area.
    plan_bed_share: float = (pond_bed_share / _measure_region_share(document, region)
                             if is_lake_requested else pond_bed_share)
    bases: list[tuple[float, float]] = read_start_marker_positions(document, context.provider)
    kept_ponds: list[PondPlan] = _read_recorded_pond_plans(document)
    planning: PondPlanning = _plan_ponds(document, profile, plan_bed_share, requested_count, level_world, region,
                                         bases, kept_ponds, rng, context.provider, learned.corridor_width_world)
    plans: list[PondPlan] = planning.plans
    if not plans:
        raise AgentToolError(f"No open low ground fits a pond: ponds keep {POND_CLEARANCE_WORLD:g} world units off "
                             "plates, districts, corridors, markers, structures, pads, the playable edge and the bases' "
                             f"{BASE_APPROACH_RING_WORLD:g}-unit approach rings, off generated heaps and valley "
                             "floors, and keep every way under the climb limit between the bases and bridge ends open; ponds lost by mask: "
                             f"{_describe_lost_ponds(planning.lost_by_mask)}")
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    if table_action != TABLE_KEPT:
        kept: np.ndarray = _measure_kept_ground_ratio(document, KEPT_GROUND_HOLD_FADE_WORLD) > 0.0
        level_world = choose_pond_table_world(heights_world, plans, kept, level_world)
        document.set_field("terrain.water_table_height", None, level_world)
        heights_world = fill_below_table_world(heights_world, plans, level_world)
    result: ToolResult = _write_basins(
        document, carve_basins_world(heights_world, plans, level_world, profile.shore_slope_degrees,
                                     profile.pond_shallow_share))
    top_up_plans: list[PondPlan] = [] if is_lake_requested else _top_up_ponds(
        document, profile, level_world, region, bases, [*kept_ponds, *plans], rng, context.provider,
        learned.corridor_width_world)
    sunk_plans: list[PondPlan] = [*plans, *top_up_plans]
    cleared_dressing_ids: list[int] = _clear_dressing_in_ponds(context, sunk_plans)
    painted: list[str]
    missing: list[str]
    painted, missing = paint_shores(document, sunk_plans, profile, rng)
    pond_water_code_cells: int = code_pond_water(document, sunk_plans, level_world, profile)
    _record_ponds(document, sunk_plans, painted)
    after: WaterProfile = measure_document_water(document)
    bed_share_after: float = reference.measure_water_bed_share(document)
    pond_share_after: float = measure_pond_share_outside_rivers(document)
    novelty: dict[str, float] = _measure_novelty(learned, document)
    # requested_count is the first pass's; top-up passes size their own counts from the shortfall.
    warnings: list[str] = _collect_warnings(planning, requested_count, missing, novelty, bases)
    warnings.extend(_list_pond_shortfall_warnings(pond_share_after, profile))
    flat_share_after: float = measure_playable_flat_share(document)
    warnings.extend(playability.describe_approach_changes(
        approaches_before, playability.read_team_approaches(document, context.provider)))
    warnings.extend(census.list_rim_rise_warnings(document, rim_rise_before_world, "sink_ponds"))
    summary: str = (f"{result.summary}; sank {len(sunk_plans)} ponds ({len(top_up_plans)} topping up) from "
                    f"{learned.source} to a {pond_bed_share:.3f} budget (pond share {profile.pond_bed_share:.3f} less "
                    f"{existing_pond_share:.3f} in ponds outside any River's reach), pond share outside rivers "
                    f"{existing_pond_share:.3f} -> {pond_share_after:.3f}, water bed share {bed_share_before:.3f} -> "
                    f"{bed_share_after:.3f}, flat share {flat_share_before:.3f} -> {flat_share_after:.3f}{channel_note}")
    gates: dict[str, dict[str, object]] = _judge_gates(
        learned, after, bed_share_after, census.measure_river_channel_bed_share(document).get(census.CHANNEL_BED_METRIC, 0.0))
    if novelty:
        correlation: float = novelty["max_reference_correlation"]
        limit: float = novelty["novelty_warning_correlation"]
        gates["max_reference_correlation"] = {"value": correlation, "maximum": limit, "passed": correlation <= limit}
    data: dict[str, object] = {
        **result.data, "profile_source": learned.source, "profile": _round_profile(profile), "seed": seed,
        "pond_count": len(sunk_plans), "top_up_pond_count": len(top_up_plans), "requested_pond_count": requested_count,
        "existing_pond_bed_share": round(existing_pond_share, 4), "pond_bed_share_budget": round(pond_bed_share, 4),
        "pond_share_outside_rivers": round(pond_share_after, 4), "ponds_lost_by_mask": planning.lost_by_mask,
        "cleared_dressing_ids": cleared_dressing_ids, "water_table_world": level_world, "water_table": table_action,
        "ponds": [asdict(pond) for pond in read_recorded_ponds(document)],
        "shore_textures_painted": painted, "shore_textures_missing": missing,
        "pond_water_code_cells": pond_water_code_cells,
        "before": {census.WATER_BED_METRIC: round(bed_share_before, 4), FLAT_SHARE_METRIC: round(flat_share_before, 4)},
        "after": {census.WATER_BED_METRIC: round(bed_share_after, 4), FLAT_SHARE_METRIC: round(flat_share_after, 4),
                  **_round_profile(after)},
        "gates": gates, **novelty}
    if warnings:
        data["warnings"] = warnings
    return ToolResult(summary, data)


class SinkPondsArguments(TypedDict, total=False):
    """The sink_ponds tool's arguments (schema in register_water_tools): all optional."""
    reference_map: str
    family: Family
    polygon: list[list[float]]
    lake_at: list[float]
    seed: int


def register_water_tools() -> None:
    register(ToolSpec("sink_ponds", SINK_PONDS_TITLE,
        "Sink new ponds (closed water basins) in one step from the reference's learned water profile: pond density, "
        "pond sizes, depth, shore slope, the share of ponds in the inner playable area, and the bed and shore "
        "textures. Learns from the planet's shipped skirmish map as compare_to_census picks it, else the planet "
        "family's pool (its median density; a family whose median map is dry sinks nothing). A reference without "
        "ponds sinks nothing by default; lake_at requests one lake even with a dry reference. "
        "Channels are left to carve_path recipe River. Over a dry reference or "
        "family median it leaves no water showing, as the reference has it: water turned off, or a table under the "
        "lowest ground for a reference that renders water, unless River channels rely on the table. When water "
        "does not render "
        f"it sets water_render_mode {WATER_RENDER_MODE} and a water table {POND_TABLE_FREEBOARD_WORLD:g} world "
        "units under the lowest pond's ground, filling any lower dry ground up to that freeboard over it. Ponds get "
        "seeded, lobed outlines aligned with local open hollows, trying smaller learned sizes when a large basin "
        "does not fit, at least "
        f"{POND_CLEARANCE_WORLD:g} world units off plates, districts, stored corridors, markers, structures, pads, "
        f"the playable edge and the bases' {BASE_APPROACH_RING_WORLD:g}-unit approach rings, and off generated "
        "heaps and valley floors (within half the learned corridor width of the generated valley skeleton; ponds "
        "lost there count as valley_floor), so ponds sit in side hollows and leave the valleys to the trails; trees and props a pond covers are deleted and listed (cleared_dressing_ids). No pond parts two of "
        "the bases and bridge or ford ends that a way under the climb limit joined; ponds_lost_by_mask says how many "
        "requested ponds each mask cost. Their "
        "shores rise at the learned slope into the old ground and their beds keep the reference's share of shallow "
        "water. The pond bed is painted with the learned bed texture and the shore with each learned shore texture "
        "to the reference's cover by distance from the water, in patches; the rest of the shore is left to "
        "paint_from_reference. Pond water is coded Water in the depth bands where the reference blocks vehicles "
        "(pond_water_code_cells). Ponds are recorded so routes "
        f"keep {ROUTE_POND_CLEARANCE_WORLD:g} world units off them. Reports the water bed share and pond density "
        f"gates (bed share within a factor of {BED_SHARE_GATE_FACTOR_RATIO:g}, density at least "
        f"{POND_COUNT_GATE_RATIO:g} of the profile's) and the highest correlation with the reference's water "
        f"(warning above {relief_profile.NOVELTY_MAX_CORRELATION:g}). It sinks until the ponds outside every stored "
        f"River's reach cover at least {POND_SHARE_REACHED_RATIO:g} of the reference's pond share; called again after "
        "later edits took pond water, it tops the ponds up with new ones and keeps the old. undo_edit it to resample.", {
            "type": "object", "additionalProperties": False, "properties": {
                "reference_map": {"type": "string",
                                  "description": "Shipped land map path or file name to learn from, e.g. "
                                                 "_MP_LAND_ENDOR.TED."},
                "family": {"type": "string", "enum": list(landmarks.FAMILIES),
                           "description": "Learn from this planet family's pool of shipped maps instead."},
                "polygon": {**POLYGON, "description": "Area to sink ponds in; default the playable area. The pond "
                            "count and water share scale with its share of the playable area."},
                "lake_at": {**POINT, "description": "Request one lake near this world position. A dry reference "
                            "uses the median pond area, depth and shore slope of campaign pool maps with ponds."},
                "seed": {"type": "integer"}}},
        True, sink_ponds, prepare=_prepare_sink_ponds, stage_on_worker=True))
