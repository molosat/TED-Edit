"""Terrain and stored-path agent tools: height writes include slope codes in the same undo step.
Geometry stays in the existing Qt-free cores; authored non-slope codes and protected cells are kept."""
from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import json
import math
import re
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast
from weakref import WeakKeyDictionary, WeakSet

import numpy as np

from tededit import (
    brushes,
    erosion,
    fields,
    gameplay,
    generators,
    grey_images,
    headless,
    kernel,
    masking,
    object_ops,
    paths,
    placement_tools,
    protection,
    raster_import,
    shaping,
    slope_map,
    slope_rule,
    terrain_noise,
)
from tededit.agent.authoring import (
    landmarks,
    layout_planner,
    relief_generator,
    relief_profile,
    relief_raster,
    water_profile,
)
from tededit.document import AgentNotificationFailed, MapDocument, PathPlan
from tededit.gamedata import GameData
from tededit.progress import Progress
from tededit.scatter import Filters
from tededit.sidecar import AGENT_GENERATED_RELIEF_KEY, ProtectRegion
from tededit.templates import TemplateChoice
from tededit.terrain import sample_height, sample_heights

from . import (bridge_decks, census, deck_intrusions, draped_streams, layer_profiles, planet_crossings, reference,
               regularity)
from .bridge_decks import BRIDGE_DECK_MAX_GAP_WORLD, BRIDGE_DECK_SAMPLE_COUNT
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_objects import is_deck_dressing, resolve_type
from .tools_paint import paint_texture, protected_plate_mask, protected_road_mask, record_carved_trail_slot

if TYPE_CHECKING:
    from .playability import BaseApproach
    from .tools_water import RecordedPond, RiverWater

POINT: dict[str, Any] = {"type": "array", "minItems": 2, "maxItems": 2,
                         "items": {"type": "number"}, "description": "[x, y] in world units."}
POLYGON: dict[str, Any] = {"type": "array", "minItems": 3, "items": POINT,
                           "description": "Polygon corners as [x, y] pairs in world units."}
POSITIVE_WORLD: dict[str, Any] = {"type": "number", "exclusiveMinimum": 0,
                                 "description": "Distance in world units."}
DEFAULT_NOISE_SEED = 0
# A vertex's slope code reads its neighbours' heights, so a height window rewrites the codes this many vertices
# beyond its edge too. a bridge ramp graded beside its abutment pad left the pad's last column Steep.
SLOPE_CODE_HALO_VERTICES = 1
# Agent tools and the editor's path list both name stored paths "Path N".
PATH_NAME_PATTERN: re.Pattern[str] = re.compile(r"Path (\d+)")
# The shortest bridge ramp; place_bridge lengthens a ramp past it to keep its climb under the limit
# (fit_bridge_ramp_length_world).
DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD = 160.0
# A smoothstep ramp's steepest grade is this many times its mean grade (d/dt of 3t^2 - 2t^3 peaks at 1.5).
S_CURVE_PEAK_GRADE_RATIO = 1.5
# A bridge ramp's steepest grade stays this far under the climb limit: the slope rule judges a quantised normal, which
# marks planes from 13.14 degrees Steep at some headings (measured over 0-90 degree headings at the 16.26 limit).
BRIDGE_RAMP_CLIMB_MARGIN_DEGREES = 3.5
# A longer ramp ends on other ground, so its length is refit to the new foot at most this many times.
BRIDGE_RAMP_FIT_ROUNDS = 4
# The crossing check joins the vertices within this distance of each ramp foot (refuse_closed_bridge_crossing).
BRIDGE_RAMP_FOOT_DEPTH_WORLD = 40.0
# The vehicle class whose way over a bridge place_bridge checks: the class base approaches are measured for
# (playability.APPROACH_CLASS).
BRIDGE_CROSSING_CLASS = "ground-vehicle"
# A deck under the water table is refused; place_bridge
# then looks this far along the channel either way, in steps of this length, for a stretch whose banks clear it.
BRIDGE_DRY_STRETCH_SEARCH_WORLD = 1200.0
BRIDGE_DRY_STRETCH_STEP_WORLD = 40.0
# A ramp foot on ground steeper than the climb limit leads the lane off the crossing onto ground units cannot walk (an earlier run
# forest: ford -1's east foot on a pond rim at 31-47 degrees); place_bridge slides the crossing along the channel, in
# BRIDGE_DRY_STRETCH_STEP_WORLD steps, at most this far either way, to where both feet land walkable.
CROSSING_FOOT_SLIDE_SEARCH_WORLD = 400.0
DEFAULT_BRIDGE_SHOULDER_WORLD = 20.0
BRIDGE_SHOULDER_COUNT = 2
BRIDGE_BEARING_OVERLAP_WORLD = 40.0
# Each deck end seats on an abutment pad BRIDGE_BEARING_OVERLAP_WORLD long.
BRIDGE_PAD_COUNT = 2
# place_bridge's channel lip: this share of the way up a bank wall, as the pad's falloff and the ramp fill the wall's
# top. walls topping out 380-400 apart took a 269 deck (reach 349) with 160-unit ramps; their half-rise
# points stood 285-335 apart.
BRIDGE_LIP_WALL_RISE_RATIO = 0.5
BRIDGE_APPROACH_FALLOFF_WORLD = 40.0
# Units walk the terrain, never a prop's mesh (bridge_decks), so place_bridge raises the ground under the deck to the
# deck's walk height.
# The deck surface stands this far above the causeway so the two surfaces do not flicker through each other.
BRIDGE_DECK_LIFT_WORLD = 1.0
# A ford's bed stands this far under the water table across its lane: half the depth under which shipped Endor keeps a
# pond's shallow margin (water_profile.POND_SHALLOW_DEPTH_WORLD), so the water still shows over a wading strip.
FORD_SHALLOW_DEPTH_RATIO = 0.5
FORD_WATER_DEPTH_WORLD = water_profile.POND_SHALLOW_DEPTH_WORLD * FORD_SHALLOW_DEPTH_RATIO
# A site crossing needs room for a four-connected lane even when it runs diagonally across the terrain grid.
SKELETON_CROSSING_WIDTH_WORLD = 4 * shaping.CELL
# The land bridge's flank rocks draw from one seeded stream per crossing, so a replay places the same rocks.
LAND_BRIDGE_ROCK_SEED = 6151
# Name tokens before BRIDGE that describe style or size rather than a planet family.
NON_FAMILY_BRIDGE_TOKENS: frozenset[str] = frozenset(
    {"PROP", "IMPERIAL", "TEMPERATE", "DESERT", "ARCTIC", "LONG", "SHORT", "BROKEN", "LARGE", "SMALL"})
HALF_RATIO = 0.5
WIDE_SMOOTH_MAP_AREA_RATIO = 0.25
QUARTER_TURN_DEGREES = 90.0
# Tatooine has one wall-near rock per 174.5 world units of steep-strip centreline.
CANYON_DRESSING_SPACING_WORLD = 175.0
CANYON_DRESSING_JITTER_RATIO = 0.2
CANYON_DRESSING_SLOPE_DEGREES = 25.0
CANYON_DRESSING_MAX_PROP_SPAN_WORLD = 175.0
CANYON_DRESSING_KEEP_CLEAR_WORLD = 100.0
CANYON_DRESSING_FULL_TURN_DEGREES = 360.0


@dataclass(frozen=True)
class CanyonRock:
    choice: TemplateChoice
    span_world: float
    radius_world: float


@dataclass(frozen=True)
class CanyonDressing:
    ids: tuple[int, ...] = ()
    dressed_length_world: float = 0.0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class OrganicPathDefaults:
    meander_ratio: float
    width_variation_ratio: float


# Agent defaults are separate from the editor's stored-path presets.
PATH_ORGANIC_DEFAULTS: dict[str, OrganicPathDefaults] = {
    "dirt road": OrganicPathDefaults(0.45, 0.25),
    "river": OrganicPathDefaults(0.65, 0.35),
    "path carve": OrganicPathDefaults(0.5, 0.3),
    "road": OrganicPathDefaults(0.0, 0.0),
    "cliff": OrganicPathDefaults(0.0, 0.0),
    "ford": OrganicPathDefaults(0.45, 0.3),
}
# Agent-only crossing: a textured bed graded straight from shoulder to shoulder over a canyon or river, with no
# water passability; the editor's own presets stay unchanged.
FORD_RECIPE = paths.Recipe(width=180.0, bank=80.0, grade="Descend", carve=0.0, texture=True, texture_width=160.0)
AGENT_PATH_PRESETS: dict[str, paths.Recipe] = {**paths.PRESETS, "Ford": FORD_RECIPE}
# carve_path presets (folded names) that carve a route: their slot is recorded as a carved trail slot. River and
# Ford paint beds, and Path carve and Cliff paint nothing.
ROUTE_PATH_PRESET_NAMES: tuple[str, ...] = ("road", "dirt road")
# River ribbons by planet family: Naboo's W_River_07 (temperate), Mandalore's W_River_01 (urban); arid and volcanic
# shipped maps have only dry beds, so their rivers get no track and no water passability. A planet reference with
# its own river track lends its ribbon's look instead (draped_streams.read_reference_ribbon_style); this table and
# RIVER_TRACK_PROPERTIES are the fallback.
RIVER_TRACK_TEXTURES: dict[str, str | None] = {
    landmarks.FAMILY_TEMPERATE: "W_River_07.tga", landmarks.FAMILY_SWAMP: "W_River_07.tga",
    landmarks.FAMILY_FROZEN: "W_River_07.tga", landmarks.FAMILY_URBAN: "W_River_01.tga",
    landmarks.FAMILY_ARID: None, landmarks.FAMILY_VOLCANIC: None,
}
DEFAULT_RIVER_TRACK_TEXTURE = "W_River_07.tga"
# Shipped Naboo river ribbons are 44-114 wide inside wider beds.
RIVER_TRACK_WIDTH_RATIO = 0.6
# Naboo's four shipped river tracks: scrolling water with faded ends and edges.
RIVER_TRACK_PROPERTIES: dict[str, float] = {
    "u_scroll": -0.6111111044883728, "start_opacity": 0.0, "end_opacity": 0.0,
    "edge1_opacity": 0.0, "edge2_opacity": 0.0, "u_stretch": 84.0,
}
# Naboo's display flags: markers and ribbon, no spline guide (bit 0 markers, bit 1 spline, bit 2 ribbon).
RIVER_TRACK_DISPLAY_FLAGS = 5
TRACK_PROPERTY_CHUNK_ID = 0x101
TRACK_DISPLAY_FLAGS_MINI_ID = 0x01
TRACK_DISPLAY_FLAGS_FORMAT = "<I"
NATURAL_RATIO_SCHEMA: dict[str, Any] = {
    "type": "number", "minimum": 0, "maximum": 1,
    "description": "Keep the natural default on planets; pass 0 for built settings (cities, platforms, walls)."}
# Long, wide cuts need bends large enough to separate their two shaded walls.
MIN_WARNING_PATH_LENGTH_SIDE_RATIO = 0.30
MAX_WARNING_PATH_DEVIATION_LENGTH_RATIO = 0.03
MIN_WARNING_PATH_DEVIATION_WIDTH_RATIO = 0.5
LANDFORM_STEEP_MARGIN_RATIO = 0.05
SHIPPED_P75_STEEP_SHARE_RATIO = 0.176
# Under this share of its amplitude a steep-capped landform is noise (six ridges changed 0-106 vertices at
# the cap), so shape_landform refuses instead of applying it.
MIN_LANDFORM_AMPLITUDE_RATIO = 0.25
# Warning memory follows the open document, survives undo and is never serialized.
_WARNED_POLYLINES: WeakKeyDictionary[MapDocument, set[tuple[tuple[float, float], ...]]] = WeakKeyDictionary()
# Falloff softens an earlier run notches into 0.91 to 0.93 convexity elongated blobs.
MIN_WARNING_BLOB_AREA_MAP_RATIO = 0.025
MIN_WARNING_BLOB_CONVEXITY_RATIO = 0.90
MIN_WARNING_BLOB_AXIS_RATIO = 0.20
MAX_WARNING_BLOB_AXIS_RATIO = 0.70
MAX_WARNING_BLOB_AREA_MAP_RATIO = 0.25
WARNING_BLOB_SMOOTH_SIDE_RATIO = 0.12
MAX_WARNING_BLOB_ELLIPSE_RESIDUAL_RATIO = 0.18
MIN_POLYGON_CORNERS = 3
# polygon scale_heights without a border left a one-cell straight step along every edge.
SCALE_FALLOFF_MIN_WORLD = 120.0
# shape_reference_relief finds plateau work in the undo history by this title.
PLATEAU_TITLE = "Plateau"
# hard-edged crossing ramps read as two straight terrain bands; soften each side by half the width.
RAMP_SIDE_FALLOFF_RATIO = 0.5
# ten 1000-unit ramps on a 3720 map stayed under the 30% path warning and read as straight fords.
RAMP_WARNING_LENGTH_SIDE_RATIO = 0.18
# A ramp cannot bend, so after one long straight ramp per session the next is refused; never serialized.
_WARNED_RAMP_DOCUMENTS: WeakSet[MapDocument] = WeakSet()
MIN_POLYLINE_POINTS = 2
# A path end this close to a map edge runs off the map: path_field cuts square ends square to the end tangent, so a
# path meeting the edge at a slant left an uncarved wedge (a raised block in a canyon) between the cut and the edge.
# When that wedge would reach half a cell into the map, the stored curve continues straight out of the map past the
# recipe's reach plus a margin.
EDGE_END_TOLERANCE_WORLD = shaping.CELL
EDGE_END_MAX_WEDGE_WORLD = shaping.CELL * HALF_RATIO
EDGE_END_OVERRUN_MARGIN_WORLD = shaping.CELL
# smoothing after a slope rule left the rock paint as one-vertex lines on flat ground (an earlier run
# desert: rock on ground under 12 degrees went from 15% to 72%). Shipped maps are never smoothed, so a before/after
# check of the edited window has no false positives.
STRANDED_SLOPE_PAINT_DEGREES = 12.0
# Intersection over union above which a shape_landform polygon repeats an earlier outline; stacked landforms on one
# outline build an island with a visible rim.
REPEATED_LANDFORM_OVERLAP_RATIO = 0.6
# Noise-relief kinds whose crest wavelength and mean lift shape_landform reports.
NOISE_RELIEF_KINDS = ("hills", "ridges")
# A lone heap of the planet reference's relief over a polygon (build_heap_window): plan_layout's choke flanks. Box
# polygons of hills noise came out as flat-topped boxes with straight sides.
HEAP_KIND = "heap"
# Kinds that raise relief under the playable steep budget and hold kept ground (plates, corridors, separators).
RAISED_RELIEF_KINDS = ("hills", "dunes", "ridges", HEAP_KIND)
# Interior shape_landform polygons of the open document for that warning; survives undo, never serialized.
_SHAPED_LANDFORM_POLYGONS: WeakKeyDictionary[MapDocument, list[tuple[tuple[float, float], ...]]] = WeakKeyDictionary()
# Sculpt operations that add relief and so must not deepen or fill carved corridors and plates.
RELIEF_SCULPT_OPERATIONS = ("raise", "lower", "noise")
EROSION_PRESETS: dict[str, erosion.ErosionParams] = {
    "light": erosion.DEFAULTS,
    "thermal": erosion.DEFAULTS,
    "hydraulic": erosion.default_for(erosion.HYDRAULIC),
}
# W9 calibration on the the design notes recorded test results.
SMOOTH_RELIEF_DEFAULT_FEATURE_SCALE_WORLD = 300.0
SMOOTH_RELIEF_MIN_FEATURE_SCALE_WORLD = 100.0
SMOOTH_RELIEF_MAX_FEATURE_SCALE_WORLD = 1000.0
SMOOTH_RELIEF_DEFAULT_BLEND_RATIO = 0.8
# A blurred kept-ground mask is about one half at its edge; doubling it holds the whole kept area and fades outward.
KEPT_GROUND_EDGE_GAIN = 2.0
# Relief tools other than smooth_relief fade their hold on plates and corridors over this distance.
KEPT_GROUND_FADE_WORLD = SMOOTH_RELIEF_DEFAULT_FEATURE_SCALE_WORLD
# What moves each hold read_kept_ground merges, named when a relief edit's window is mostly held (three
# smooth_relief calls, five sculpts and a shape_landform moved a frame-held scarp 0.1-0.3 world units, and the agent
# called it protected outbuilding terrain; nothing said the frame held it).
FRAME_FOOTPRINT_HOLD: str = "frame footprint"
PLATE_HOLD: str = "plate"
CORRIDOR_HOLD: str = "corridor"
SEPARATOR_HOLD: str = "separator"
KEPT_GROUND_HOLD_FIXES: dict[str, str] = {
    FRAME_FOOTPRINT_HOLD: "the frame is rebuilt by frame_map: call frame_map again, which replaces its previous frame",
    PLATE_HOLD: "base plates and district pavement move only when build_base_site or the district is rebuilt",
    CORRIDOR_HOLD: "a stored path's corridor follows the path: regrade_route it or carve the path again",
    SEPARATOR_HOLD: "fit_base_approaches' separator heaps change only when fit_base_approaches runs again",
}
GENERATED_HEAPS_HOLD: str = "generated heaps"
GENERATED_HEAPS_HOLD_FIX: str = "call smooth_relief without keep_heaps to smooth the generated heaps"
POND_WATER_HOLD: str = "pond water"
POND_WATER_HOLD_FIX: str = "ponds keep their beds; undo_edit or reshape them with sink_ponds"
# A relief edit whose window lies more on held ground than this names the hold that holds most of it.
HELD_WINDOW_REPORT_MIN_RATIO = 0.5
# an earlier run smoothed most of the play area after shape_reference_relief and flattened the generated heaps in the
# middle, so past this share of the playable area smooth_relief refuses unless keep_heaps holds them.
SMOOTH_RELIEF_MAX_PLAYABLE_SHARE_AFTER_RELIEF_RATIO = 0.5
# The cells of fit_base_approaches' separator heaps (base_approaches writes, read_kept_ground reads), so relief edits
# hold them as they hold plates (a whole-map smooth_relief flattened one and took a base from 2 to 4
# approaches). JSON: the grid shape and the packed footprint bits, base64 zlib-compressed.
FITTED_SEPARATORS_SIDECAR_KEY = "agent_fitted_separators_v1"
# A sculpt brush wholly farther than this from every Team base cannot reach its approach ring (600 world units) or
# the ground just beyond it, so sculpt skips the approach guard's ring read (about 1 s per read on a 300 m map).
SCULPT_APPROACH_GUARD_REACH_WORLD = 1200.0
# The heap cells shape_reference_relief generated per open document: tools_relief writes, smooth_relief reads. They
# outlive an undo of that call, as its rerun count does. tools_relief also stores them in the sidecar
# (sidecar.AGENT_GENERATED_RELIEF_KEY), which read_generated_heaps falls back to on a reopened map.
GENERATED_HEAP_CELLS: WeakKeyDictionary[MapDocument, np.ndarray] = WeakKeyDictionary()
# The valley skeleton shape_reference_relief generated between its massifs (R5a), per open document: the medial line of
# the valley floors routes are meant to follow. tools_relief writes it; tools_layout.read_terrain hands it to the
# route planner as the corridor floor.
# Kept and stored like GENERATED_HEAP_CELLS.
GENERATED_VALLEY_SKELETONS: WeakKeyDictionary[MapDocument, np.ndarray] = WeakKeyDictionary()
# A carved corridor's shoulder sits a quarter width beyond its bed edge, on the bank (report r28 C4).
CORRIDOR_SHOULDER_WIDTH_RATIO = 0.75
# Shipped fine relief per planet and map side, measured once per game install; never serialized.
_REFERENCE_FINE_RELIEF: WeakKeyDictionary[GameData, dict[tuple[str, str, float], float | None]] = WeakKeyDictionary()
# The median excursion over chord of the planet reference's river tracks per planet and map side, measured once per
# game install as _REFERENCE_FINE_RELIEF; None where the reference holds no river track. Never serialized.
_REFERENCE_RIVER_EXCURSION: WeakKeyDictionary[GameData, dict[tuple[str, str, float], float | None]] = WeakKeyDictionary()
# Shipped river tracks carry W_River_* textures (Naboo W_River_07, Dantooine W_River_12, Mandalore W_River_01).
RIVER_TRACK_TEXTURE_NAME_PART = "river"
# A River's learned bends draw again with another seed, at most this many times in all, while the course holds a
# straight reach longer than shipped natural rivers do (water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD). The attempt
# with the shortest longest reach is kept when none gets under it. Retry seeds step by a large prime so they do not
# land on terrain_noise's seed offsets.
RIVER_BEND_ATTEMPTS = 8
RIVER_BEND_RETRY_SEED_STEP = 7919
# A River's bank widens until this percentile of the slopes it writes stands at or under the cliff tilt, so the cliff
# texture covers its walls unstretched. The steepest
# few percent are ground the carve meets at its ends and junctions, not its walls.
RIVER_WALL_SLOPE_PERCENTILE = 95.0
RIVER_BANK_FIT_ROUNDS = 3
# Each widening aims this far under the tilt: heights and slope normals are quantised, so a bank sized for exactly the
# tilt measured a few hundredths of a degree over it round after round.
RIVER_WALL_AIM_MARGIN_DEGREES = 2.0
# A widened bank stops at this many bed widths, so the river regrades its own valley and not the landforms beside it;
# walls still steeper than the tilt there need a shallower carve or lower ground.
MAX_RIVER_BANK_WIDTH_RATIO = 3.0
# Beside a massif (relief_profile heaps) a River's bank is not the widened smoothstep but a pond's shore: from the bed
# edge a wall up to the waterline, a shelf rising at the learned shore slope over water_profile.SHORE_RING_WORLD, then
# a wall again until it meets the massif's own flank; walls stand at the wall limit less RIVER_WALL_AIM_MARGIN_DEGREES.
# an earlier forest test's 240 bank each side levelled 62 ha of the middle's heaps. The shore takes over in
# proportion to the heap share of a cell's surroundings blended over this distance, fully from this share on.
MASSIF_BANK_BLEND_WORLD = 150.0
MASSIF_BANK_FULL_HEAP_SHARE_RATIO = 0.5
# carve_path rounds the heap hectares and relief evenness it reports to these many decimals.
HEAP_HECTARE_DECIMALS = 1
EVENNESS_RATIO_DECIMALS = 3
# A rock or cliff slot tilted at least this much is a cliff facing (tools_paint_reference.FACING_MIN_TILT_DEGREES);
# flatter rock copies lie on open ground (Endor's slot 35 at 18 degrees).
MIN_CLIFF_FACING_TILT_DEGREES = 20.0
# A River's crossing_points narrow its banks so the widest accepted bridge spans the lips there (a review:
# banks 416-491 apart against PROP_DATHOMIR_BRIDGE's 349 reach). The lips are aimed this share of the reach apart, as
# the measured lip follows the ground past the bank.
CROSSING_LIP_AIM_RATIO = 0.9
# The narrowed bank holds in full this far along the river either side of a crossing, room to seat a deck a little
# off the point, then fades back to the fitted bank over the fade length.
CROSSING_NARROW_HOLD_WORLD = 120.0
CROSSING_NARROW_FADE_WORLD = 160.0
# A bank keeps at least two cells, so its wall stays a slope rather than a one-vertex step; the banks are re-cut by
# the measured lips' excess at most this many rounds, and a crossing still too wide is warned about.
CROSSING_MIN_BANK_WORLD = 2 * shaping.CELL
CROSSING_BANK_FIT_ROUNDS = 3
# A crossing whose abutment pads would stand on heap ground is refused: through heaps the lips came out 54 and 76 high
# with 507-unit approaches, and cutting the heap down under the pads took 4-16 ha per crossing. A crossing
# is on heap ground when more than this share of the ground within its pad reach is heap; the refusal names the nearest
# course point, searched this far apart along the course, whose pads stand on open ground.
CROSSING_MAX_HEAP_SHARE_RATIO = 0.2
CROSSING_OPEN_SEARCH_STEP_WORLD = 40.0
# A crossing point within a River's reach of its drawn polyline pins the bent course: the bends are pulled back onto
# the point, the pull easing out along the course (smoothstep) over this many world units per world unit of pull, so
# its steepest turn (1.5 / this) stays under terrain_noise.RIVER_BEND_MAX_OFFSET_RATE_RATIO. points on
# drawn vertices ended 926-999 world units off the course the bends drew, and were refused.
CROSSING_PIN_FADE_PER_PULL_RATIO = 2.0
# carve_path records each River crossing it narrowed, with the ramp feet place_bridge would grade there, so sink_ponds
# can keep ponds and their bands off a crossing that is not bridged yet (a pond sunk before the
# bridge put its band over the east ramp foot, and no trail reached the deck).
RIVER_CROSSINGS_SIDECAR_KEY = "agent_river_crossings_v1"
# A wet River's declared width is its width in water (a default 150 stood 327 wide in water, its
# banks drowned), so its bed narrows by its walls' runs to the waterline, never under this share of the declared width.
MIN_RIVER_BED_WIDTH_RATIO = 0.25
# Water shallower than this share of the learned pond depth reads as a flat ribbon over a mud bed.
MIN_RIVER_WATER_POND_DEPTH_RATIO = 0.5
# carve_path reports a River's lip-to-lip widths at these percentiles, sampled this far apart along its course over
# a strip this wide.
RIVER_WIDTH_PERCENTILES: tuple[int, ...] = (10, 50, 90)
RIVER_WIDTH_SAMPLE_STEP_WORLD = 80.0
RIVER_WIDTH_STRIP_WORLD = 60.0
TRACK_POINT_XY_COUNT = 2


def require_land(context: AgentContext) -> MapDocument:
    document: MapDocument = context.document
    if not document.editable or document.kind != "land" or document.heights is None:
        raise AgentToolError("Open an editable land map")
    return document


def polygon_points(value: Any) -> tuple[tuple[float, float], ...]:
    points: tuple[tuple[float, float], ...] = tuple((float(x), float(y)) for x, y in value)
    if len(set(shaping._distinct(points))) < MIN_POLYGON_CORNERS:
        raise AgentToolError("A polygon needs at least three distinct corners")
    return points


def _scope_window(document: MapDocument, arguments: Mapping[str, Any]) -> shaping.Window:
    if "polygon" in arguments:
        window: shaping.Window | None = shaping.polygon_window(polygon_points(arguments["polygon"]),
                                                               document.heights.shape)
        if window is None:
            raise AgentToolError("The polygon contains no map vertices")
        return window
    shape: tuple[int, int] = document.heights.shape
    return shaping.Window(slice(0, shape[0]), slice(0, shape[1]), np.ones(shape, np.float32),
                          np.zeros(shape, np.float64))


def sculpt(context: AgentContext, arguments: SculptArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    brush: brushes.Brush = brushes.Brush(radius=arguments["radius"], strength=arguments["strength"])
    centre: tuple[float, float] = tuple(arguments["centre"])
    operation: str = arguments["op"]
    if operation == "set" and "target" not in arguments:
        raise AgentToolError("sculpt.target is required for set")
    repaint_slot: int | None = arguments.get("repaint_ground_slot")
    if repaint_slot is not None and operation != "smooth":
        raise AgentToolError("sculpt.repaint_ground_slot applies to op smooth only")
    if repaint_slot is not None:
        _validate_ground_slot(document, repaint_slot)
    slopes_before_degrees: np.ndarray | None = (slope_rule.slope_plane(document.heights)
                                                if operation == "smooth" else None)
    offsets: dict[int, float] = document.ground_offsets()
    rows: slice
    cols: slice
    weight: np.ndarray
    rows, cols, weight = brushes.weights(brush, centre, document.width, document.height)
    held_window: HeldWindow | None = None
    if operation in RELIEF_SCULPT_OPERATIONS:
        held_window = measure_kept_ground_window(document, rows, cols, weight)
        weight = hold_kept_ground(document, shaping.Window(rows, cols, weight, np.zeros(weight.shape))).weight
    window: tuple[slice, slice, np.ndarray] = (rows, cols, weight)
    approaches_before: dict[int, BaseApproach] = (read_guarded_approaches(context)
                                                  if is_brush_near_team_base(context, rows, cols) else {})
    try:
        if operation == "set":
            changed: int = brushes.set_height(document, brush, centre, arguments["target"], window=window)
        elif operation == "noise":
            changed = brushes.noise(document, brush, centre, seed=arguments.get("seed", DEFAULT_NOISE_SEED),
                                    window=window)
        else:
            operations: dict[str, Any] = {"raise": brushes.raise_height, "lower": brushes.lower_height,
                                          "smooth": brushes.smooth, "flatten": brushes.flatten}
            changed = operations[operation](document, brush, centre, window=window)
    except brushes.BrushRefused as error:
        raise AgentToolError(str(error)) from error
    if changed and document.passability is not None:
        passability: np.ndarray = slope_rule.reset_region(document.passability, document.heights, rows, cols)
        document._apply_plane("passability", rows, cols, passability, label="Sculpt")
    if changed and offsets:
        document.reseat_objects(offsets, (rows.start, rows.stop, cols.start, cols.stop))
    covered_area_ratio: float = float(np.count_nonzero(weight > 0)) / document.heights.size
    sculpt_warnings: list[str] = list_approach_change_warnings(context, approaches_before) if changed else []
    if operation in ("smooth", "flatten") and covered_area_ratio > WIDE_SMOOTH_MAP_AREA_RATIO:
        sculpt_warnings.append(
            f"Brush covers {covered_area_ratio:.1%} of the map (threshold {WIDE_SMOOTH_MAP_AREA_RATIO:.0%}); "
            "wide smoothing erases relief. Smooth only the lanes or pads that need it.")
    held_report: dict[str, object] = {}
    if held_window is not None:
        held_report = held_window.describe()
        held_warning: str | None = held_window.describe_warning()
        if held_warning is not None:
            sculpt_warnings.append(held_warning)
    warning: str | None = " ".join(sculpt_warnings) or None
    result: ToolResult = ToolResult(f"Sculpted {changed} vertices", {"changed": changed,
        "covered_map_area_ratio": covered_area_ratio, **held_report}, warning=warning)
    if slopes_before_degrees is None:
        return result
    brushed: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    brushed[rows, cols] = weight > 0
    stranded: StrandedRock = count_and_repaint_stranded_rock(document, slopes_before_degrees, brushed, repaint_slot)
    combined_warnings: list[str] = [text for text in (warning, stranded.warning) if text]
    return replace(result, data={**result.data, **stranded.counts}, warning=" ".join(combined_warnings) or None)


def _build_window_slope_codes(document: MapDocument, rows: slice, cols: slice,
                             heights: np.ndarray) -> np.ndarray | None:
    if document.passability is None:
        return None
    full_heights: np.ndarray = document.heights.copy()
    full_heights[rows, cols] = heights
    # Protected heights must also stay in the normals sampled by neighbouring editable cells.
    if document.protected is not None:
        full_heights[document.protected] = document.heights[document.protected]
    return slope_rule.reset_region(document.passability, full_heights, rows, cols)


def _grow_window_by_halo(window: shaping.Window, shape: tuple[int, int]) -> shaping.Window:
    """The window grown by SLOPE_CODE_HALO_VERTICES on every side (clipped at the map edge) with zero weight there,
    so the halo keeps its heights and only its slope codes are rewritten."""
    rows: slice = slice(max(0, window.rows.start - SLOPE_CODE_HALO_VERTICES),
                        min(shape[0], window.rows.stop + SLOPE_CODE_HALO_VERTICES))
    cols: slice = slice(max(0, window.cols.start - SLOPE_CODE_HALO_VERTICES),
                        min(shape[1], window.cols.stop + SLOPE_CODE_HALO_VERTICES))
    inner: tuple[slice, slice] = (slice(window.rows.start - rows.start, window.rows.stop - rows.start),
                                  slice(window.cols.start - cols.start, window.cols.stop - cols.start))
    weight: np.ndarray = np.zeros((rows.stop - rows.start, cols.stop - cols.start), dtype=np.float32)
    target: np.ndarray = np.zeros(weight.shape, dtype=np.float64)
    weight[inner] = window.weight
    target[inner] = window.target
    return shaping.Window(rows, cols, weight, target)


def _apply_window(document: MapDocument, window: shaping.Window | None, title: str,
                  *, offsets: dict[int, float] | None = None) -> ToolResult:
    if window is None:
        raise AgentToolError("The shape contains no map vertices; check its points and width")
    window = _grow_window_by_halo(window, document.heights.shape)
    values: np.ndarray
    clamps: int
    values, clamps = shaping.blend(document.heights[window.rows, window.cols], window, document.height_scale)
    passability: np.ndarray | None = _build_window_slope_codes(document, window.rows, window.cols, values)
    changed: int = document.apply_shape(window.rows, window.cols, values, label=title, passability=passability,
                                         offsets=document.ground_offsets() if offsets is None else offsets, clamps=clamps)
    return ToolResult(f"{title}: {changed} changes", {"changed": changed, "clamps": clamps})


@dataclass(frozen=True)
class StrandedRock:
    counts: dict[str, int]
    warning: str | None


def _validate_ground_slot(document: MapDocument, slot: int) -> None:
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if slot > kernel.layer_index_max() or slot >= len(names) or not names[slot]:
        raise AgentToolError(f"repaint_ground_slot {slot} has no texture name or is out of range")
    if fields.read_value(document, "terrain.layer_lock", {"slot": slot}):
        raise AgentToolError(f"repaint_ground_slot {slot} is locked")


def count_and_repaint_stranded_rock(document: MapDocument, slopes_before_degrees: np.ndarray, edited: np.ndarray,
                         repaint_slot: int | None) -> StrandedRock:
    """Count rock and cliff paint in ``edited`` that a smoothing edit moved below STRANDED_SLOPE_PAINT_DEGREES and,
    with ``repaint_slot``, repaint it with that ground slot; recorded plates and stored road paint stay untouched."""
    rock_slots: list[int] = [slot for slot, name in enumerate(document.layer_names or ())
        if any(family in name.casefold() for family in census.ROCK_TEXTURE_NAME_FAMILIES)]
    slopes_after_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    stranded: np.ndarray = (edited & np.isin(document.layers, rock_slots)
                            & (slopes_before_degrees >= STRANDED_SLOPE_PAINT_DEGREES)
                            & (slopes_after_degrees < STRANDED_SLOPE_PAINT_DEGREES))
    count: int = int(np.count_nonzero(stranded))
    if repaint_slot is None:
        warning: str | None = (f"{count} vertices of slope-rule rock now lie on ground under "
            f"{STRANDED_SLOPE_PAINT_DEGREES:g} degrees and will read as thin rock lines on flat ground; auto_paint the "
            "window again, paint_texture the ground slot over them, or pass repaint_ground_slot.") if count else None
        return StrandedRock({"stranded_rock_vertices": count}, warning)
    stranded &= ~(protected_plate_mask(document) | protected_road_mask(document))
    full_map: tuple[slice, slice] = (slice(0, stranded.shape[0]), slice(0, stranded.shape[1]))
    try:
        repainted: int = brushes.fill_window(document, shaping.Window(*full_map, stranded.astype(np.float32),
            np.zeros(stranded.shape)), "layers", repaint_slot, label="Repaint stranded rock")
    except brushes.BrushRefused as error:
        raise AgentToolError(str(error)) from error
    return StrandedRock({"stranded_rock_vertices": count, "repainted_rock_vertices": repainted}, None)


def ramp(context: AgentContext, arguments: RampArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    start: tuple[float, float] = tuple(arguments["start"])
    end: tuple[float, float] = tuple(arguments["end"])
    width_world: float = arguments["width"]
    warnings: list[str] = _warn_or_refuse_straight_ramp(document, np.asarray((start, end)))
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    spec: shaping.RampSpec = shaping.RampSpec(start, end, width_world,
                                              arguments.get("side_falloff", width_world * RAMP_SIDE_FALLOFF_RATIO),
                                              "linear", sample_height(world, *start), sample_height(world, *end))
    result: ToolResult = _apply_window(document, shaping.ramp_window(spec, document.heights.shape), "Ramp")
    if not warnings:
        return result
    _WARNED_RAMP_DOCUMENTS.add(document)
    return replace(result, data={**result.data, "warnings": warnings})


def _warn_or_refuse_straight_ramp(document: MapDocument, points: np.ndarray) -> list[str]:
    length_world: float = float(np.linalg.norm(points[-1] - points[0]))
    shortest_warned_world: float = (min(document.heights.shape) - 1) * shaping.CELL * RAMP_WARNING_LENGTH_SIDE_RATIO
    if length_world < shortest_warned_world:
        return []
    if document in _WARNED_RAMP_DOCUMENTS:
        raise AgentToolError(f"Straight ramp refused: a {length_world:.0f} world-unit ramp is a straight terrain band "
                             "with two parallel edges, and this session already has one. Keep ramps shorter than "
                             f"{shortest_warned_world:.0f} world units, or cross with carve_path recipe Ford along a "
                             "bending polyline.")
    return [f"This {length_world:.0f} world-unit ramp will read as a straight terrain band; a ramp cannot bend. "
            f"Keep ramps shorter than {shortest_warned_world:.0f} world units, or cross with carve_path recipe Ford "
            "along a bending polyline; the next long ramp in this session is refused."]


def path_shape_warnings(document: MapDocument, points: np.ndarray, width_world: float = 0.0) -> list[str]:
    side: float = min(document.heights.shape[0] - 1, document.heights.shape[1] - 1) * shaping.CELL
    chord: np.ndarray = points[-1] - points[0]
    length: float = float(np.linalg.norm(chord))
    if length == 0 or length < side * MIN_WARNING_PATH_LENGTH_SIDE_RATIO:
        return []
    offsets: np.ndarray = points - points[0]
    deviation: float = float(np.max(np.abs(offsets[:, 0] * chord[1] - offsets[:, 1] * chord[0]))) / length
    minimum_deviation: float = max(length * MAX_WARNING_PATH_DEVIATION_LENGTH_RATIO,
                                   width_world * MIN_WARNING_PATH_DEVIATION_WIDTH_RATIO)
    if deviation >= minimum_deviation:
        return []
    return [f"This lane will read ruler straight: its {length:.0f} world-unit chord deviates by only "
            f"{deviation:.0f}. Add bends of at least {minimum_deviation:.0f} world units "
            f"(at least {MAX_WARNING_PATH_DEVIATION_LENGTH_RATIO:.0%} of the chord or half the width); meander adds only small wiggles."]


def _warn_or_refuse_straight_path(document: MapDocument, points: np.ndarray, width_world: float) -> list[str]:
    warnings: list[str] = path_shape_warnings(document, points, width_world)
    if not warnings:
        return []
    polyline: tuple[tuple[float, float], ...] = tuple((float(x), float(y)) for x, y in points)
    # Reversing the same path must not bypass a warning already delivered in this session.
    polyline = min(polyline, polyline[::-1])
    warned: set[tuple[tuple[float, float], ...]] = _WARNED_POLYLINES.get(document, set())
    if polyline in warned:
        raise AgentToolError("Straight terrain refused: this polyline already warned in this session. Bend it by "
                             f"at least {MAX_WARNING_PATH_DEVIATION_LENGTH_RATIO:.0%} of its chord or "
                             f"{MIN_WARNING_PATH_DEVIATION_WIDTH_RATIO:g} times its width before trying again.")
    return warnings


def _record_straight_path_warning(document: MapDocument, points: np.ndarray, width_world: float) -> None:
    if not path_shape_warnings(document, points, width_world):
        return
    polyline: tuple[tuple[float, float], ...] = tuple((float(x), float(y)) for x, y in points)
    _WARNED_POLYLINES.setdefault(document, set()).add(min(polyline, polyline[::-1]))


def _read_landform_steep_limit(context: AgentContext) -> float:
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if context.game is not None and planet:
        try:
            profiles: tuple[reference.ReferenceProfile, ...] = reference.profile_document_planet(
                context.game, context.document, planet)
        except ValueError as error:
            if not str(error).startswith("No reference maps match"):
                raise
            # Planets without shipped maps use the documented all-map p75 fallback.
            profiles = ()
        for profile in profiles:
            if profile.kind == "land" and profile.terrain is not None:
                steep_share_ratio: float = sum(band.area_share for band in profile.terrain.slope_bands
                                                if band.name in ("steep", "cliff"))
                return min(1.0, steep_share_ratio + LANDFORM_STEEP_MARGIN_RATIO)
    return SHIPPED_P75_STEEP_SHARE_RATIO + LANDFORM_STEEP_MARGIN_RATIO


def _polygon_shape_warnings(document: MapDocument, points: np.ndarray) -> list[str]:
    extent: np.ndarray = (np.asarray(document.heights.shape[::-1]) - 1) * shaping.CELL
    # A map-edge scope is not an isolated island; warn about the enclosed outline instead.
    if np.any(points <= 0) or np.any(points >= extent):
        return []
    region: regularity.ElongatedRegion = regularity.measure_elongated_region(points, float(extent.min()))
    if regularity.is_elongated_region(region, float(extent.min())):
        return [f"Long thin raised bands read as artificial (length/width {region.length_width_ratio:.2f}, "
                f"length {region.length_world_units / float(extent.min()):.1%} of map side); "
                "break it into offset hills of different sizes or bend it substantially. "
                "Streets and blocks inside a build_district area are intentional built geometry."]
    area_ratio: float = regularity.calculate_polygon_area(points) / float(np.prod(extent))
    if not MIN_WARNING_BLOB_AREA_MAP_RATIO <= area_ratio <= MAX_WARNING_BLOB_AREA_MAP_RATIO:
        return []
    points = regularity.smooth_closed_outline(points, float(extent.min()),
        smoothing_side_ratio=WARNING_BLOB_SMOOTH_SIDE_RATIO)
    convexity: float = regularity.calculate_polygon_convexity(points)
    if convexity < MIN_WARNING_BLOB_CONVEXITY_RATIO:
        return []
    ellipse: regularity.Finding | None = regularity._fit_arc(points, float(extent.min()), "polygon",
        max_residual_ratio=MAX_WARNING_BLOB_ELLIPSE_RESIDUAL_RATIO)
    if ellipse is None:
        return []
    radii: list[float] = ellipse["location"]["radii_world_units"]
    axis_ratio: float = min(radii) / max(radii)
    if not MIN_WARNING_BLOB_AXIS_RATIO <= axis_ratio <= MAX_WARNING_BLOB_AXIS_RATIO:
        return []
    return [f"This large convex blob will read as an oval or lozenge "
            f"(area {area_ratio:.1%} of map, convexity {convexity:.2f}, fitted ellipse axis ratio {axis_ratio:.2f}). "
            "Give it notches, lobes or an asymmetric outline."]


def _cliff_texture_warnings(document: MapDocument, mask: np.ndarray) -> list[str]:
    rock_slots: list[int] = [slot for slot, name in enumerate(document.layer_names)
        if any(family in name.casefold() for family in census.ROCK_TEXTURE_NAME_FAMILIES)]
    # Blockout precedes painting; only advise once the map has started using rock textures.
    if not np.any(np.isin(document.layers, rock_slots)):
        return []
    share: float = census.measure_steep_non_rock_share(document, mask)
    if share <= census.MAX_EDIT_STEEP_NON_ROCK_SHARE_RATIO:
        return []
    return [f"Edited area steep_non_rock_share {share:.1%} above "
            f"{census.MAX_EDIT_STEEP_NON_ROCK_SHARE_RATIO:.1%} at slopes over "
            f"{census.CLIFF_SLOPE_DEGREES:g} degrees; {census.CLIFF_TEXTURE_HINT}"]



def plateau(context: AgentContext, arguments: PlateauArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    spec: shaping.PlateauSpec = shaping.PlateauSpec(polygon_points(arguments["polygon"]), arguments["height"],
                                                    arguments["falloff"], "both")
    window: shaping.Window | None = terrain_noise.rough_plateau_window(
        spec, document.heights.shape, arguments.get("edge_roughness", terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO),
        arguments.get("seed", DEFAULT_NOISE_SEED))
    result: ToolResult = _apply_window(document, window, "Plateau")
    warnings: list[str] = _polygon_shape_warnings(document, np.asarray(spec.polygon))
    mask: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    mask[window.rows, window.cols] = window.weight > 0
    warnings.extend(_cliff_texture_warnings(document, mask))
    return replace(result, data={**result.data, "warnings": warnings}) if warnings else result


def _measure_canyon_rocks(context: AgentContext) -> list[CanyonRock]:
    if context.game is None:
        return []
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    family: str | None = landmarks.family_for_planet(planet)
    recipes: tuple[landmarks.LandmarkRecipe, ...] = landmarks.recipes_for_family(family) if family else ()
    names: set[str] = {name for recipe in recipes if recipe.kind == "rock_formation"
                       for name in recipe.centre_types + recipe.satellite_types}
    choices: dict[str, TemplateChoice] = {choice.name.upper(): choice for choice in context.provider.choices()}
    rocks: list[CanyonRock] = []
    for name in sorted(names):
        if name not in choices:
            continue
        try:
            extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(
                context.game.data, context.game.catalogue, choices[name].name)
        except ValueError:
            # Unknown visual size cannot promise coverage or clearance on a narrow wall.
            continue
        span_world: float = max(extent.size_x_world, extent.size_y_world)
        if 0 < span_world <= CANYON_DRESSING_MAX_PROP_SPAN_WORLD:
            radius_world: float = (math.hypot(extent.centre_x_world, extent.centre_y_world)
                + math.hypot(extent.size_x_world, extent.size_y_world) * HALF_RATIO)
            rocks.append(CanyonRock(choices[name], span_world, radius_world))
    local: list[CanyonRock] = [rock for rock in rocks if planet.upper() in rock.choice.name.upper()] if planet else []
    generic: list[CanyonRock] = [rock for rock in rocks if not any(
        tag.upper() in rock.choice.name.upper() for tag in landmarks.PLANET_FAMILIES)]
    return local + generic if local else rocks


def _can_place_canyon_rock(
    position: np.ndarray, clearance_world: float, bounds: tuple[float, float, float, float],
    edited: np.ndarray, slopes_degrees: np.ndarray, occupied: np.ndarray, protected: np.ndarray | None,
) -> bool:
    """A rock goes only on a steep stretch of the new wall, inside bounds, clear of objects and protected ground."""
    is_inside_bounds: bool = (bounds[0] + clearance_world <= position[0] <= bounds[1] - clearance_world
                              and bounds[2] + clearance_world <= position[1] <= bounds[3] - clearance_world)
    if not is_inside_bounds:
        return False
    column: int = round(position[0] / shaping.CELL)
    row: int = round(position[1] / shaping.CELL)
    reach_cells: int = max(1, math.ceil(clearance_world / shaping.CELL))
    rows: slice = slice(max(0, row - reach_cells), row + reach_cells + 1)
    columns: slice = slice(max(0, column - reach_cells), column + reach_cells + 1)
    is_steep_wall: bool = bool(np.any(edited[rows, columns]
        & (slopes_degrees[rows, columns] >= CANYON_DRESSING_SLOPE_DEGREES)))
    is_crowded: bool = bool(len(occupied) and np.min(np.linalg.norm(occupied - position, axis=1))
                           < CANYON_DRESSING_KEEP_CLEAR_WORLD + clearance_world)
    is_protected: bool = protected is not None and bool(np.any(protected[rows, columns]))
    return is_steep_wall and not (is_crowded or is_protected)


def _measure_dressed_length_world(coverage: dict[int, list[tuple[float, float]]]) -> float:
    """Wall length covered by rocks on both sides, counting overlapping rock spans once."""
    dressed_length_world = 0.0
    for intervals in coverage.values():
        covered_until_world = 0.0
        for start_world, end_world in sorted(intervals):
            dressed_length_world += max(0.0, end_world - max(start_world, covered_until_world))
            covered_until_world = max(covered_until_world, end_world)
    return dressed_length_world


def _dress_canyon_walls(context: AgentContext, points: tuple[tuple[float, float], ...],
                        width_world: float, spec: terrain_noise.LandformSpec,
                        edited: np.ndarray) -> CanyonDressing:
    rocks: list[CanyonRock] = _measure_canyon_rocks(context)
    if not rocks:
        return CanyonDressing(warnings=("Canyon wall dressing unavailable: no measured planet-family rock props; dressed 0 world units",))
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = terrain_noise.canyon_curve(points, width_world, spec.edge_roughness, spec.seed)
    document: MapDocument = context.document
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(heights_world, shaping.CELL)
    slopes_degrees: np.ndarray = np.rad2deg(np.arctan(np.hypot(gradient_x, gradient_y)))
    rng: np.random.Generator = np.random.default_rng(spec.seed)
    positions: list[tuple[float, float]] = []
    headings: list[float] = []
    chosen: list[TemplateChoice] = []
    coverage: dict[int, list[tuple[float, float]]] = {-1: [], 1: []}
    occupied: np.ndarray = np.asarray([placed.position[:2] for placed in document.objects]).reshape(-1, MIN_POLYLINE_POINTS)
    bounds: tuple[float, float, float, float] = document.placement_bounds()
    protected: np.ndarray | None = document.protected
    terrace_radius_ratio: float = (terrain_noise.CANYON_FOOT_RADIUS_RATIO
        + (1 - terrain_noise.CANYON_FOOT_RADIUS_RATIO) * terrain_noise.CANYON_TERRACE_WALL_RATIO)
    for along_world in np.arange(CANYON_DRESSING_SPACING_WORLD * HALF_RATIO, arc[-1], CANYON_DRESSING_SPACING_WORLD):
        for side in (-1, 1):
            sample_world: float = float(np.clip(along_world + rng.uniform(-1, 1)
                * CANYON_DRESSING_SPACING_WORLD * CANYON_DRESSING_JITTER_RATIO, 0, arc[-1]))
            segment: int = min(int(np.searchsorted(arc, sample_world)), len(curve) - 1)
            tangent: np.ndarray = curve[segment] - curve[max(0, segment - 1)]
            tangent /= np.linalg.norm(tangent)
            radius_world: float = max(shaping.CELL, (width_world * HALF_RATIO
                - terrain_noise.BOUNDARY_GUARD_CELLS * shaping.CELL) * float(terrain_noise.width_factors(
                    np.asarray(sample_world), width_world, terrain_noise.CANYON_WIDTH_VARIATION_RATIO
                    * spec.edge_roughness, spec.seed)) / (1 + terrain_noise.CANYON_WIDTH_VARIATION_RATIO))
            centre: np.ndarray = np.array([np.interp(sample_world, arc, curve[:, axis]) for axis in range(MIN_POLYLINE_POINTS)])
            position: np.ndarray = centre + side * radius_world * terrace_radius_ratio * np.array((-tangent[1], tangent[0]))
            rock: CanyonRock = rocks[int(rng.integers(len(rocks)))]
            if not _can_place_canyon_rock(position, rock.radius_world, bounds, edited, slopes_degrees, occupied, protected):
                continue
            positions.append((float(position[0]), float(position[1])))
            headings.append(float(rng.uniform(0, CANYON_DRESSING_FULL_TURN_DEGREES)))
            chosen.append(rock.choice)
            coverage[side].append((max(0.0, sample_world - rock.span_world * HALF_RATIO),
                                   min(float(arc[-1]), sample_world + rock.span_world * HALF_RATIO)))
    if not positions:
        return CanyonDressing()
    ids: tuple[int, ...] = tuple(document.place_objects(context.provider, chosen[0], positions,
        choices=chosen, headings=headings, label="Dress canyon walls"))
    return CanyonDressing(ids, _measure_dressed_length_world(coverage))


def shape_landform(context: AgentContext, arguments: ShapeLandformArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    # Reference maps cannot load inside an undo step; resolve their budget and a heap's relief profile before editing.
    steep_limit_ratio: float = (_read_landform_steep_limit(context)
                                if arguments["kind"] in RAISED_RELIEF_KINDS else 1.0)
    heap_profile: relief_profile.ReliefProfile | None = None
    if arguments["kind"] == HEAP_KIND:
        from .tools_relief import read_learned_relief  # deferred: tools_relief imports this module
        heap_profile = read_learned_relief(context, arguments).profile
    polygon: tuple[tuple[float, float], ...] | None = (polygon_points(arguments["polygon"])
                                                       if "polygon" in arguments else None)
    repeated_warnings: list[str] = _repeated_landform_warnings(document, polygon) if polygon is not None else []
    approaches_before: dict[int, BaseApproach] = read_guarded_approaches(context)
    if document.script_running:
        result: ToolResult = _record_landform_polygon_and_warn_repeat(
            document, polygon, repeated_warnings,
            _shape_landform(context, arguments, steep_limit_ratio, heap_profile))
        return _add_approach_change_warnings(context, approaches_before, result)
    try:
        with document.agent_step("Shape landform"):
            result = _shape_landform(context, arguments, steep_limit_ratio, heap_profile)
    except AgentNotificationFailed as error:
        # A notification failure follows a committed edit; preserve the normal registry semantics.
        result = replace(result, warning=str(error))
    has_warnable_polyline: bool = "points" in arguments and arguments["kind"] in ("ridges", "canyon")
    if has_warnable_polyline:
        _record_straight_path_warning(document, np.asarray(arguments["points"]), arguments["width"])
    result = _record_landform_polygon_and_warn_repeat(document, polygon, repeated_warnings, result)
    return _add_approach_change_warnings(context, approaches_before, result)


def _add_approach_change_warnings(context: AgentContext, approaches_before: dict[int, BaseApproach],
                                  result: ToolResult) -> ToolResult:
    approach_warnings: list[str] = list_approach_change_warnings(context, approaches_before)
    if not approach_warnings:
        return result
    return replace(result, data={**result.data, "warnings": [*result.data.get("warnings", []), *approach_warnings]})


def _is_interior_polygon(document: MapDocument, polygon: tuple[tuple[float, float], ...]) -> bool:
    extent: np.ndarray = (np.asarray(document.heights.shape[::-1]) - 1) * shaping.CELL
    points: np.ndarray = np.asarray(polygon)
    return not (np.any(points <= 0) or np.any(points >= extent))


def _repeated_landform_warnings(document: MapDocument, polygon: tuple[tuple[float, float], ...]) -> list[str]:
    # A map-edge scope has no inner rim, so repeated whole-map passes at several scales stay quiet.
    if not _is_interior_polygon(document, polygon):
        return []
    shaped: np.ndarray = masking.polygon_plane(polygon, document.heights.shape)
    for earlier in _SHAPED_LANDFORM_POLYGONS.get(document, []):
        earlier_shaped: np.ndarray = masking.polygon_plane(earlier, document.heights.shape)
        union_vertices: int = int(np.count_nonzero(shaped | earlier_shaped))
        overlap_ratio: float = int(np.count_nonzero(shaped & earlier_shaped)) / union_vertices if union_vertices else 0.0
        if overlap_ratio > REPEATED_LANDFORM_OVERLAP_RATIO:
            return [f"This polygon repeats an earlier shape_landform outline (overlap {overlap_ratio:.0%}, above "
                    f"{REPEATED_LANDFORM_OVERLAP_RATIO:.0%}): stacking landforms on one outline makes an island with a "
                    "visible rim; call undo_edit and reshape with a different outline."]
    return []


def _record_landform_polygon_and_warn_repeat(document: MapDocument, polygon: tuple[tuple[float, float], ...] | None,
                            repeated_warnings: list[str], result: ToolResult) -> ToolResult:
    """Remember an applied interior polygon for later repeat checks and add this call's repeat warning."""
    if polygon is None or not result.data["changed"]:
        return result
    if _is_interior_polygon(document, polygon):
        _SHAPED_LANDFORM_POLYGONS.setdefault(document, []).append(polygon)
    if not repeated_warnings:
        return result
    warnings: list[str] = [*result.data.get("warnings", []), *repeated_warnings]
    return replace(result, data={**result.data, "warnings": warnings})


def build_heap_window(document: MapDocument, polygon: tuple[tuple[float, float], ...],
                      spec: terrain_noise.LandformSpec,
                      profile: relief_profile.ReliefProfile | None) -> shaping.Window | None:
    """shape_landform's heap: one heap of the reference's relief spanning polygon (relief_generator's lone heap, its
    outline drawn as a massif's and warped off the polygon's straight sides), rising spec.amplitude_world at its crest
    over the current ground; None when the polygon covers no vertex."""
    assert profile is not None, "shape_landform reads a heap's relief profile before its undo step"
    footprint: np.ndarray = masking.polygon_plane(polygon, document.heights.shape)
    if not footprint.any():
        return None
    cells: np.ndarray = relief_generator.draw_lone_heap_cells(footprint, np.ones(footprint.shape, dtype=bool),
                                                              profile, spec.seed)
    heap_world: np.ndarray = relief_generator.build_lone_heap_world(cells, profile, spec.amplitude_world, spec.seed)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(heap_world > 0.0)
    window_rows: slice = slice(int(rows.min()), int(rows.max()) + 1)
    window_cols: slice = slice(int(cols.min()), int(cols.max()) + 1)
    ground_world: np.ndarray = document.heights[window_rows, window_cols].astype(np.float64) * document.height_scale
    raised: np.ndarray = heap_world[window_rows, window_cols]
    return shaping.Window(window_rows, window_cols, (raised > 0.0).astype(np.float32), ground_world + raised)


def _shape_landform(context: AgentContext, arguments: ShapeLandformArguments, steep_limit_ratio: float,
                    heap_profile: relief_profile.ReliefProfile | None) -> ToolResult:
    document: MapDocument = context.document
    has_polygon: bool = "polygon" in arguments
    if has_polygon == ("points" in arguments):
        raise AgentToolError("Provide exactly one polygon or an open polyline in points with width")
    if not has_polygon and "width" not in arguments:
        raise AgentToolError("Polyline landforms need width in world units")
    if arguments["kind"] == "canyon" and has_polygon:
        raise AgentToolError("Canyon needs an open polyline in points with width")
    points: tuple[tuple[float, float], ...] | None = (
        tuple(tuple(point) for point in arguments["points"]) if not has_polygon else None)
    if points is not None and len(set(points)) < MIN_POLYLINE_POINTS:
        raise AgentToolError("A polyline needs at least two distinct points")
    scale_warnings: list[str] = []
    if points is not None and arguments["kind"] in ("ridges", "canyon"):
        scale_warnings.extend(_warn_or_refuse_straight_path(document, np.asarray(points), arguments["width"]))
    feature_scale_world: float = arguments["feature_scale"]
    if arguments["kind"] == "dunes" and feature_scale_world < terrain_noise.DUNES_MIN_FEATURE_SCALE_WORLD:
        feature_scale_world = terrain_noise.DUNES_MIN_FEATURE_SCALE_WORLD
        scale_warnings.append(f"Dunes feature_scale clamped to the minimum {feature_scale_world:g} world units")
    spec: terrain_noise.LandformSpec = terrain_noise.LandformSpec(
        arguments["kind"], arguments["amplitude"], feature_scale_world,
        arguments["edge_roughness"], arguments["seed"], arguments.get("direction", 0.0),
        arguments.get("height"))
    if spec.kind == HEAP_KIND and not has_polygon:
        raise AgentToolError("A heap needs a polygon: the heap spans it along and across its long axis")
    try:
        window: shaping.Window | None = (
            build_heap_window(document, polygon_points(arguments["polygon"]), spec, heap_profile)
            if spec.kind == HEAP_KIND else
            terrain_noise.landform_window(document.heights.astype(np.float64) * document.height_scale, spec,
                                          polygon_points(arguments["polygon"]) if has_polygon else None,
                                          points, arguments.get("width", 0.0)))
    except terrain_noise.CanyonShapeError as error:
        raise AgentToolError(str(error)) from error
    if spec.kind == "canyon" and window is not None:
        base_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
        effective_weight: np.ndarray = (window.weight if document.protected is None else
            np.where(document.protected[window.rows, window.cols], 0, window.weight))
        requested_depth_world: float = float(np.max(base_world - window.target))
        bounded_depth_world: float = terrain_noise.limit_canyon_depth_world(base_world, effective_weight, requested_depth_world)
        # A protected patch also creates a wall edge; include it in the triangle bound.
        window = replace(window, weight=effective_weight, target=base_world - bounded_depth_world)
    applied_amplitude_world: float = spec.amplitude_world
    steep_limit: terrain_noise.SteepShareLimit | None = None
    held_window: HeldWindow | None = None
    if window is not None and spec.kind in RAISED_RELIEF_KINDS:
        if document.protected is not None:
            window = replace(window, weight=np.where(document.protected[window.rows, window.cols], 0, window.weight))
        held_window = measure_kept_ground_window(document, window.rows, window.cols, window.weight)
        window = hold_kept_ground(document, window)
        steep_limit = terrain_noise.limit_landform_steep_share(
            document.heights, window, document.height_scale, steep_limit_ratio,
            reference.STEEP_SLOPE_MIN_DEGREES, census._build_rim_playable_mask(document))
        window = steep_limit.window
        if steep_limit.amplitude_ratio < MIN_LANDFORM_AMPLITUDE_RATIO:
            raise AgentToolError(
                f"shape_landform refused: playable steep ground (now {steep_limit.playable_steep_share_before:.1%}) "
                f"may not pass its limit {steep_limit.limit_share:.1%}, so this {spec.kind} could keep only "
                f"{steep_limit.amplitude_ratio:.0%} of its amplitude. A landform capped that hard adds lumps, not "
                "coherent relief; massifs and valleys come from shape_reference_relief, whose report names the "
                "massif count, largest massif and corridor width against the reference")
        applied_amplitude_world *= steep_limit.amplitude_ratio
        if steep_limit.amplitude_ratio < 1:
            scale_warnings.append(f"Landform amplitude limited from {spec.amplitude_world:g} to "
                f"{applied_amplitude_world:.1f} world units to keep playable steep ground at "
                f"{steep_limit.playable_steep_share_after:.1%} (limit {steep_limit.limit_share:.1%})")
    locked_ids: frozenset[int] = object_ops.locked_ids(document)
    offsets: dict[int, float] = {object_id: height for object_id, height in document.ground_offsets().items()
                                 if object_id not in locked_ids}
    original: np.ndarray = document.heights.copy()
    result: ToolResult = _apply_window(document, window, "Shape landform", offsets=offsets)
    # Round a basin returned "changed": false without a word, and the agent built on an edit that never
    # happened.
    # apply_shape also counts passability edits; a slope-code refresh is not a landform.
    if np.array_equal(document.heights, original):
        held_cause: str = ("" if held_window is None or held_window.hold is None else
                           f" ({held_window.held_vertex_share:.0%} lies on the {held_window.hold}: {held_window.fix})")
        raise AgentToolError(f"shape_landform changed no vertex: the {spec.kind} is held (plates, pavement, stored "
                             f"corridors, separators, the frame footprint, protect regions){held_cause} or rounds to "
                             "the current heights; move it onto open ground or raise its amplitude")
    if held_window is not None:
        result = replace(result, data={**result.data, **held_window.describe()})
        held_warning: str | None = held_window.describe_warning()
        if held_warning is not None:
            scale_warnings.append(held_warning)
    if spec.kind in NOISE_RELIEF_KINDS:
        result = replace(result, data={**result.data, **_measure_noise_relief(document, window, original, spec)})
    if steep_limit is not None:
        result = replace(result, data={**result.data, "requested_amplitude_world_units": spec.amplitude_world,
            "applied_amplitude_world_units": applied_amplitude_world,
            "steep_share": steep_limit.playable_steep_share_after, "steep_limit_share": steep_limit.limit_share,
            "playable_steep_share_before": steep_limit.playable_steep_share_before,
            "playable_steep_share_after": steep_limit.playable_steep_share_after})
    warnings: list[str] = _polygon_shape_warnings(document, np.asarray(arguments["polygon"])) if has_polygon else []
    warnings.extend(scale_warnings)
    mask: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    mask[window.rows, window.cols] = window.weight > 0
    warnings.extend(_cliff_texture_warnings(document, mask))
    if spec.kind == "canyon":
        # Window target encodes the bounded depth before protection and quantization.
        applied_depth_world: float = float(np.max(original[window.rows, window.cols].astype(np.float64)
            * document.height_scale - window.target))
        if applied_depth_world < spec.amplitude_world:
            warnings.append(f"Canyon depth limited from {spec.amplitude_world:g} to {applied_depth_world:.1f} world units "
                            f"to keep carved wall slopes within {terrain_noise.CANYON_WALL_SLOPE_LIMIT_DEGREES:g} degrees; widen the canyon for more depth")
        dressing: CanyonDressing = (_dress_canyon_walls(context, points, arguments["width"], spec,
            document.heights != original) if arguments.get("dress_walls", True) and result.data["changed"] else CanyonDressing())
        warnings.extend(dressing.warnings)
        result = replace(result, summary=f"{result.summary}; dressed {dressing.dressed_length_world:.0f} world units of canyon wall",
            data={**result.data, "requested_depth_world_units": spec.amplitude_world,
                  "applied_depth_world_units": applied_depth_world, "dressing_ids": list(dressing.ids),
                  "dressed_length_world_units": dressing.dressed_length_world})
    return replace(result, data={**result.data, "warnings": warnings}) if warnings else result


def _measure_noise_relief(document: MapDocument, window: shaping.Window, original: np.ndarray,
                          spec: terrain_noise.LandformSpec) -> dict[str, float]:
    """The finest noise octave's wavelength and the mean height change over the shaped vertices (a review 7:
    fine-octave crests and a positive mean lift were an earlier run fingerprint and rim)."""
    finest_octave_divisor: float = terrain_noise.FREQUENCY_MULTIPLIER ** (terrain_noise.NOISE_OCTAVES - 1)
    shaped: np.ndarray = window.weight > 0
    lift_world: np.ndarray = (document.heights[window.rows, window.cols].astype(np.float64)
                              - original[window.rows, window.cols])[shaped] * document.height_scale
    return {"crest_wavelength_world_units": spec.feature_scale_world / finest_octave_divisor,
            "mean_lift_world_units": float(lift_world.mean()) if lift_world.size else 0.0}


def terrace(context: AgentContext, arguments: TerraceArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    window: shaping.Window = _scope_window(document, arguments)
    levels: np.ndarray = np.asarray(arguments["levels"], dtype=np.float64)
    if np.any(np.diff(levels) <= 0):
        raise AgentToolError("Terrace levels must be strictly increasing")
    step_world: float = arguments["step"]
    heights_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
    upper_indexes: np.ndarray = np.searchsorted(levels, heights_world)
    lower_world: np.ndarray = levels[np.clip(upper_indexes - 1, 0, len(levels) - 1)]
    upper_world: np.ndarray = levels[np.clip(upper_indexes, 0, len(levels) - 1)]
    # Beyond the explicit range, continue from each endpoint rather than from world zero.
    below_world: np.ndarray = levels[0] + np.floor((heights_world - levels[0]) / step_world) * step_world
    above_world: np.ndarray = levels[-1] + np.floor((heights_world - levels[-1]) / step_world) * step_world
    lower_world = np.where(heights_world < levels[0], below_world, lower_world)
    upper_world = np.where(heights_world < levels[0], below_world + step_world, upper_world)
    lower_world = np.where(heights_world > levels[-1], above_world, lower_world)
    upper_world = np.where(heights_world > levels[-1], above_world + step_world, upper_world)
    target_world: np.ndarray = np.where(heights_world - lower_world <= upper_world - heights_world,
                                       lower_world, upper_world)
    return _apply_window(document, shaping.Window(window.rows, window.cols, window.weight, target_world), "Terrace")


def _relief_window(document: MapDocument, arguments: Mapping[str, Any], tool_name: str) -> shaping.Window:
    """The whole map, or a polygon with a smooth border so its edges never become straight one-cell steps."""
    has_polygon: bool = "polygon" in arguments
    falloff_world: float = arguments.get("falloff", 0.0)
    if falloff_world and not has_polygon:
        raise AgentToolError(f"{tool_name} falloff requires a polygon")
    if not has_polygon:
        return _scope_window(document, arguments)
    points: tuple[tuple[float, float], ...] = polygon_points(arguments["polygon"])
    if falloff_world < SCALE_FALLOFF_MIN_WORLD:
        corners: np.ndarray = np.asarray(points)
        longest_edge_world: float = float(np.max(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)))
        raise AgentToolError(f"{tool_name} with a polygon needs falloff of at least {SCALE_FALLOFF_MIN_WORLD:g} world "
                             f"units: without it every polygon edge becomes a straight one-cell terrain step (the longest "
                             f"here would run {longest_edge_world:.0f} world units). Pass falloff, or edit the whole map.")
    window: shaping.Window | None = shaping.plateau_window(
        shaping.PlateauSpec(points, 0.0, falloff_world, "both"), document.heights.shape)
    if window is None:
        raise AgentToolError("The polygon contains no map vertices")
    return window


def _with_polygon_warnings(document: MapDocument, arguments: Mapping[str, Any], result: ToolResult) -> ToolResult:
    warnings: list[str] = (_polygon_shape_warnings(document, np.asarray(arguments["polygon"], dtype=float))
                           if "polygon" in arguments else [])
    return replace(result, data={**result.data, "warnings": warnings}) if warnings else result


def offset_heights(context: AgentContext, arguments: OffsetHeightsArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    window: shaping.Window = _relief_window(document, arguments, "offset_heights")
    heights_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
    result: ToolResult = _apply_window(document, replace(window, target=heights_world + arguments["delta"]),
                                       "Offset heights")
    return _with_polygon_warnings(document, arguments, result)


def scale_heights(context: AgentContext, arguments: ScaleHeightsArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    window: shaping.Window = _relief_window(document, arguments, "scale_heights")
    if "polygon" not in arguments:
        window = hold_kept_ground(document, window)
    heights_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
    pivot_world: float = arguments["pivot_height"]
    # shaping.blend moves each vertex toward this target by its window weight, so the border fades the scaling out.
    target_world: np.ndarray = pivot_world + (heights_world - pivot_world) * arguments["factor"]
    result: ToolResult = _apply_window(document, replace(window, target=target_world), "Scale heights")
    return _with_polygon_warnings(document, arguments, result)


def round_heights(context: AgentContext, arguments: RoundHeightsArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    window: shaping.Window = _scope_window(document, arguments)
    old: np.ndarray = document.heights[window.rows, window.cols]
    rounded: np.ndarray = shaping.round_heights(old, arguments["step"], document.height_scale)
    values: np.ndarray = np.where(window.weight > 0, rounded, old).astype(np.int16)
    passability: np.ndarray | None = _build_window_slope_codes(document, window.rows, window.cols, values)
    changed: int = document.apply_shape(window.rows, window.cols, values, label="Round heights",
                                         passability=passability, offsets=document.ground_offsets())
    return ToolResult(f"Rounded {changed} vertices", {"changed": changed})


def read_kept_ground(document: MapDocument) -> np.ndarray:
    """Recorded plates, district pavement, stored path corridors, fitted base separators and the recorded frame_map
    footprint: the ground relief tools hold (frame_map rebuilds its own frame)."""
    return np.logical_or.reduce(list(list_kept_ground_holds(document).values()))


def list_kept_ground_holds(document: MapDocument) -> dict[str, np.ndarray]:
    """read_kept_ground's holds apart, keyed as KEPT_GROUND_HOLD_FIXES."""
    from .tools_frame import read_frame_footprint  # deferred: tools_frame imports this module
    return {FRAME_FOOTPRINT_HOLD: read_frame_footprint(document), PLATE_HOLD: protected_plate_mask(document),
            CORRIDOR_HOLD: census.rasterize_path_corridors(document),
            SEPARATOR_HOLD: read_fitted_separator_cells(document)}


@dataclass(frozen=True)
class HeldWindow:
    """How much of a relief edit's window lies on held ground, and over HELD_WINDOW_REPORT_MIN_RATIO which hold holds
    most of it and what moves that ground."""
    held_vertex_share: float
    hold: str | None
    fix: str | None

    def describe(self) -> dict[str, object]:
        report: dict[str, object] = {"held_vertex_share": round(self.held_vertex_share, 3)}
        if self.hold is not None:
            report.update(held_by=self.hold, held_by_fix=self.fix)
        return report

    def describe_warning(self) -> str | None:
        if self.hold is None:
            return None
        return (f"{self.held_vertex_share:.0%} of the edited window is held ground, mostly the {self.hold}, so this "
                f"edit barely moves it there; {self.fix}")


def measure_held_window(holds: dict[str, np.ndarray], fixes: dict[str, str], covered: np.ndarray) -> HeldWindow:
    """The share of the covered vertices on any hold, and the hold covering most of them with its fix (from fixes)
    once that share passes HELD_WINDOW_REPORT_MIN_RATIO."""
    covered_count: int = int(np.count_nonzero(covered))
    if not covered_count:
        return HeldWindow(0.0, None, None)
    held_share: float = np.count_nonzero(covered & np.logical_or.reduce(list(holds.values()))) / covered_count
    if held_share <= HELD_WINDOW_REPORT_MIN_RATIO:
        return HeldWindow(held_share, None, None)
    main_hold: str = max(holds, key=lambda name: int(np.count_nonzero(covered & holds[name])))
    return HeldWindow(held_share, main_hold, fixes[main_hold])


def measure_kept_ground_window(document: MapDocument, rows: slice, cols: slice, weight: np.ndarray) -> HeldWindow:
    """measure_held_window over read_kept_ground's holds, for a window's requested weights before any hold."""
    covered: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    covered[rows, cols] = weight > 0
    return measure_held_window(list_kept_ground_holds(document), KEPT_GROUND_HOLD_FIXES, covered)


def read_fitted_separator_cells(document: MapDocument) -> np.ndarray:
    """The separator heap cells fit_base_approaches recorded; none on a map without a record or resized since (a
    resize moves every cell, so the record no longer marks the heaps; the approach guard still warns on a change)."""
    cells: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    record_text: str | None = dict(document.sidecar.extra).get(FITTED_SEPARATORS_SIDECAR_KEY)
    if record_text is None:
        return cells
    record: dict[str, Any] = json.loads(record_text)
    if tuple(record["shape"]) != cells.shape:
        return cells
    packed: np.ndarray = np.frombuffer(zlib.decompress(base64.b64decode(record["footprint"])), dtype=np.uint8)
    return np.unpackbits(packed, count=cells.size).astype(bool).reshape(cells.shape)


def read_guarded_approaches(context: AgentContext) -> dict[int, BaseApproach]:
    """Each Team base's approaches before a height or passability edit, for list_approach_change_warnings after it."""
    from . import playability  # deferred: playability imports river_crossings, which imports tools_terrain
    return playability.read_team_approaches(context.document, context.provider)


def list_approach_change_warnings(context: AgentContext, approaches_before: dict[int, BaseApproach]) -> list[str]:
    """A warning per base whose approach count the edit changed (smooth_relief and frame_map changed base
    1's count and only playability_report said so, long after)."""
    # No bases, or no passability grid: no ring to guard, so no second read.
    if not approaches_before:
        return []
    from . import playability  # deferred: playability imports river_crossings, which imports tools_terrain
    return playability.describe_approach_changes(
        approaches_before, playability.read_team_approaches(context.document, context.provider))


def is_brush_near_team_base(context: AgentContext, rows: slice, cols: slice) -> bool:
    """Whether the brush's vertex rectangle comes within SCULPT_APPROACH_GUARD_REACH_WORLD of a Team base marker."""
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    for row in report.rows:
        if row.kind is not gameplay.Kind.START or row.team is None:
            continue
        nearest_x_world: float = min(max(row.position[0], cols.start * shaping.CELL), (cols.stop - 1) * shaping.CELL)
        nearest_y_world: float = min(max(row.position[1], rows.start * shaping.CELL), (rows.stop - 1) * shaping.CELL)
        distance_world: float = math.hypot(row.position[0] - nearest_x_world, row.position[1] - nearest_y_world)
        if distance_world <= SCULPT_APPROACH_GUARD_REACH_WORLD:
            return True
    return False


def record_fitted_separator_cells(document: MapDocument, cells: np.ndarray) -> None:
    """Add the cells to the recorded separators; earlier fits' separators still stand, so they stay recorded."""
    recorded: np.ndarray = read_fitted_separator_cells(document) | cells
    packed: bytes = zlib.compress(np.packbits(recorded.ravel()).tobytes())
    record: dict[str, Any] = {"shape": list(recorded.shape), "footprint": base64.b64encode(packed).decode("ascii")}
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[FITTED_SEPARATORS_SIDECAR_KEY] = json.dumps(record, sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))),
                         label="Fitted separators record")


def _measure_kept_ground_ratio(document: MapDocument, feature_scale_world: float) -> np.ndarray:
    """1 on recorded plates, district pavement and path corridors, fading to 0 over about one feature scale."""
    return _fade_hold_ratio(read_kept_ground(document), feature_scale_world)


def _fade_hold_ratio(kept: np.ndarray, feature_scale_world: float) -> np.ndarray:
    blurred: np.ndarray = terrain_noise.low_pass_world(kept.astype(np.float64), feature_scale_world)
    return np.where(kept, 1.0, np.clip(blurred * KEPT_GROUND_EDGE_GAIN, 0.0, 1.0))


@dataclass(frozen=True)
class GeneratedReliefMasks:
    heaps: np.ndarray | None
    valley_skeleton: np.ndarray | None


def capture_generated_relief(document: MapDocument) -> GeneratedReliefMasks:
    heaps: np.ndarray | None = read_generated_heaps(document)
    valley_skeleton: np.ndarray | None = read_generated_valley_skeleton(document)
    return GeneratedReliefMasks(
        heaps.copy() if heaps is not None else None,
        valley_skeleton.copy() if valley_skeleton is not None else None,
    )


def read_generated_heaps(document: MapDocument) -> np.ndarray | None:
    """The heap cells shape_reference_relief generated in this session, else those its sidecar record holds."""
    detached: GeneratedReliefMasks | None = getattr(document, "_agent_generated_relief", None)
    if detached is not None:
        return detached.heaps
    heaps: np.ndarray | None = GENERATED_HEAP_CELLS.get(document)
    if heaps is None:
        heaps = unpack_relief_cells(document, "heaps")
    # A resize since shape_reference_relief leaves the recorded cells describing another grid.
    return heaps if heaps is not None and heaps.shape == document.heights.shape else None


def read_generated_valley_skeleton(document: MapDocument) -> np.ndarray | None:
    """The valley skeleton shape_reference_relief generated in this session, else the one its sidecar record holds."""
    detached: GeneratedReliefMasks | None = getattr(document, "_agent_generated_relief", None)
    if detached is not None:
        return detached.valley_skeleton
    skeleton: np.ndarray | None = GENERATED_VALLEY_SKELETONS.get(document)
    if skeleton is None:
        skeleton = unpack_relief_cells(document, "valley_skeleton")
    # A resize since shape_reference_relief leaves the recorded cells describing another grid.
    return skeleton if skeleton is not None and skeleton.shape == document.heights.shape else None


class GeneratedReliefRecord(TypedDict):
    """The sidecar's generated relief record (sidecar.AGENT_GENERATED_RELIEF_KEY): the grid shape and each mask's
    bits, zlib-compressed and base64-encoded."""

    shape: list[int]
    heaps: str
    valley_skeleton: str


def write_generated_relief_record(document: MapDocument, heaps: np.ndarray, valley_skeleton: np.ndarray) -> None:
    """Store the cells in the sidecar (one undo entry, or part of the open step), so a saved map reopens with them.
    after a save and reopen the canyon skeleton came back without its heaps, and plan_layout asserted."""
    record: GeneratedReliefRecord = {"shape": list(heaps.shape), "heaps": _pack_cells(heaps),
                                     "valley_skeleton": _pack_cells(valley_skeleton)}
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[AGENT_GENERATED_RELIEF_KEY] = json.dumps(record, sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))),
                         label="Generated relief record")


def unpack_relief_cells(document: MapDocument, field: Literal["heaps", "valley_skeleton"]) -> np.ndarray | None:
    """One mask of the sidecar's generated relief record; None on a map without one."""
    record_text: str | None = dict(document.sidecar.extra).get(AGENT_GENERATED_RELIEF_KEY)
    if record_text is None:
        return None
    record: GeneratedReliefRecord = json.loads(record_text)
    shape: tuple[int, ...] = tuple(record["shape"])
    packed: np.ndarray = np.frombuffer(zlib.decompress(base64.b64decode(record[field])), dtype=np.uint8)
    return np.unpackbits(packed, count=math.prod(shape)).astype(bool).reshape(shape)


def _pack_cells(cells: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.packbits(cells.ravel()).tobytes())).decode("ascii")


def _require_partial_smoothing(document: MapDocument, window: shaping.Window) -> None:
    """Refuse a smooth_relief over most of the play area once shape_reference_relief has generated heaps."""
    playable: np.ndarray = reference.build_playable_mask(document)
    smoothed: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    smoothed[window.rows, window.cols] = window.weight > 0
    share: float = float(np.count_nonzero(smoothed & playable) / np.count_nonzero(playable))
    if share > SMOOTH_RELIEF_MAX_PLAYABLE_SHARE_AFTER_RELIEF_RATIO:
        raise AgentToolError(
            f"smooth_relief would cover {share:.0%} of the playable area, over the "
            f"{SMOOTH_RELIEF_MAX_PLAYABLE_SHARE_AFTER_RELIEF_RATIO:.0%} limit after shape_reference_relief, and flatten "
            "its heaps; smooth a smaller polygon over the busy ground, or pass keep_heaps true to hold the generated "
            "heaps")


def hold_kept_ground(document: MapDocument, window: shaping.Window) -> shaping.Window:
    """The window with plates, stored path corridors and Water cells held, as smooth_relief holds them.

    whole-map hills, sculpt mounds and scale_heights took a carved canyon from 118 to 43 world units deep.
    Water cells are held because the river-bed guard (river_crossings) refuses any edit that lifts them over the
    water table; holding them lets a whole-map generator run around authored water instead of being refused.
    """
    kept_ratio: np.ndarray = _measure_kept_ground_ratio(document, KEPT_GROUND_FADE_WORLD)[window.rows, window.cols]
    weight: np.ndarray = window.weight * (1.0 - kept_ratio)
    # The guard judges only maps whose water renders; elsewhere Water codes are free to move, as before.
    if reference.read_water_level_world(document) is not None:
        weight[document.passability[window.rows, window.cols] == paths.WATER] = 0.0
    return replace(window, weight=weight.astype(np.float32))


@dataclass(frozen=True)
class CorridorDepth:
    path_name: str
    width_world_units: float
    depth_world_units: float
    is_wet_river: bool = False
    # A wet River's water table minus its median bed; 0 once water stops rendering. None on every other path.
    water_depth_world_units: float | None = None


def _is_carved_path(recipe: paths.Recipe) -> bool:
    """Cliffs, and corridors that cut below the ground (River, Path carve); not roads or fords."""
    return recipe.kind == "Cliff" or recipe.carve > 0


def _choose_shoulder_offset_world(recipe: paths.Recipe) -> float:
    """How far from a corridor's centreline its shoulder is sampled: CORRIDOR_SHOULDER_WIDTH_RATIO x width, except on
    a wet River. Its stored width is its bed, so that ratio lands on the wall under the
    water; its shoulder is the bank top, the bed half-width plus the bank past it."""
    # carve_path stores the River track only on a River it plans water for; a dry bed is stored with track "None", and
    # a draped stream's swale is read like a carved corridor.
    is_wet_river: bool = recipe.track == paths.RIVER_TRACK and not draped_streams.is_draped_stream(recipe)
    if is_wet_river:
        return recipe.width * HALF_RATIO + recipe.bank
    return recipe.width * CORRIDOR_SHOULDER_WIDTH_RATIO


def measure_carved_corridor_depths(document: MapDocument) -> list[CorridorDepth]:
    """Median shoulder height minus bed height along every stored carved path (River, Cliff, Path carve).

    A corridor's shoulder is sampled on both sides of its centreline (_choose_shoulder_offset_world); a cliff's on
    its raised top, halfway across, against its foot on the centreline. A wet River also carries its water depth,
    which record_review judges it by instead of the canyon depth rule.
    """
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    level_world: float | None = reference.read_water_level_world(document)
    depths: list[CorridorDepth] = []
    for path in document.sidecar.paths:
        recipe: paths.Recipe = path.recipe
        curve: np.ndarray
        curve, _arc = paths.curve_of(path.points)
        if not _is_carved_path(recipe) or len(curve) < MIN_POLYLINE_POINTS:
            continue
        bed_world: np.ndarray = np.asarray(sample_heights(world, curve[:, 0], curve[:, 1]))
        if recipe.kind == "Cliff":
            side_sign: float = 1.0 if recipe.side == "Left" else -1.0
            offsets_world: tuple[float, ...] = (side_sign * (recipe.face_width + recipe.top_width * HALF_RATIO),)
            width_world: float = recipe.face_width + recipe.top_width
        else:
            shoulder_world: float = _choose_shoulder_offset_world(recipe)
            offsets_world = (-shoulder_world, shoulder_world)
            width_world = recipe.width
        shoulders: list[np.ndarray] = []
        for offset_world in offsets_world:
            shoulder_curve: np.ndarray = paths.offset_polyline(curve, offset_world)
            shoulders.append(np.asarray(sample_heights(world, shoulder_curve[:, 0], shoulder_curve[:, 1])))
        depth_world: float = float(np.median(np.mean(shoulders, axis=0) - bed_world))
        if recipe.track != paths.RIVER_TRACK or draped_streams.is_draped_stream(recipe):
            depths.append(CorridorDepth(path.name, width_world, depth_world))
            continue
        water_depth_world: float = (max(level_world - float(np.median(bed_world)), 0.0)
                                    if level_world is not None else 0.0)
        depths.append(CorridorDepth(path.name, width_world, depth_world, is_wet_river=True,
                                    water_depth_world_units=water_depth_world))
    return depths


def smooth_relief(context: AgentContext, arguments: SmoothReliefArguments) -> ToolResult:
    """Blend heights toward their low-pass, removing folds and rills shorter than the feature scale.

    Recorded plates, district pavement, stored path corridors (carve_path rivers and canyons), fitted base
    separators and the water of recorded ponds keep their heights, so carved beds keep their depth, ponds their
    water and bases their approaches; the document enforces
    editor protect regions as for every height tool. After shape_reference_relief, keep_heaps holds its generated heaps
    too.
    """
    document: MapDocument = require_land(context)
    window: shaping.Window = _relief_window(document, arguments, "smooth_relief")
    heaps: np.ndarray | None = read_generated_heaps(document)
    is_keeping_heaps: bool = bool(arguments.get("keep_heaps", False))
    if is_keeping_heaps and heaps is None:
        raise AgentToolError("keep_heaps holds the heaps shape_reference_relief generated on this map, and it has "
                             "generated none; call smooth_relief without keep_heaps")
    if heaps is not None and not is_keeping_heaps:
        _require_partial_smoothing(document, window)
    feature_scale_world: float = arguments.get("feature_scale", SMOOTH_RELIEF_DEFAULT_FEATURE_SCALE_WORLD)
    blend_ratio: float = arguments.get("blend", SMOOTH_RELIEF_DEFAULT_BLEND_RATIO)
    repaint_slot: int | None = arguments.get("repaint_ground_slot")
    if repaint_slot is not None:
        _validate_ground_slot(document, repaint_slot)
    slopes_before_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    before_world: float = census.measure_fine_relief_rms_world_units(document)
    approaches_before: dict[int, BaseApproach] = read_guarded_approaches(context)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    holds: dict[str, np.ndarray] = list_kept_ground_holds(document)
    # Pond water is held too: pond beds carry no Water passability, and an earlier forest test's whole-map smooth filled them from
    # 0.0263 to 0.0235 of the map, under the census floor.
    from .tools_water import rasterize_pond_water  # deferred: tools_water imports this module
    holds[POND_WATER_HOLD] = rasterize_pond_water(document)
    if is_keeping_heaps:
        holds[GENERATED_HEAPS_HOLD] = heaps
    held: np.ndarray = np.logical_or.reduce(list(holds.values()))
    requested: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    requested[window.rows, window.cols] = window.weight > 0
    held_window: HeldWindow = measure_held_window(
        holds, {**KEPT_GROUND_HOLD_FIXES, GENERATED_HEAPS_HOLD: GENERATED_HEAPS_HOLD_FIX,
                POND_WATER_HOLD: POND_WATER_HOLD_FIX}, requested)
    smoothed_world: np.ndarray = terrain_noise.low_pass_open_world(heights_world, feature_scale_world, held)
    kept_ratio: np.ndarray = _fade_hold_ratio(held, feature_scale_world)[window.rows, window.cols]
    weight: np.ndarray = (window.weight * blend_ratio * (1.0 - kept_ratio)).astype(np.float32)
    result: ToolResult = _apply_window(document, shaping.Window(
        window.rows, window.cols, weight, smoothed_world[window.rows, window.cols]), "Smooth relief")
    after_world: float = census.measure_fine_relief_rms_world_units(document)
    smoothed: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    smoothed[window.rows, window.cols] = weight > 0
    stranded: StrandedRock = count_and_repaint_stranded_rock(document, slopes_before_degrees, smoothed, repaint_slot)
    result = replace(result, summary=f"{result.summary}; fine relief {before_world:.1f} -> {after_world:.1f} world units",
                     data={**result.data, "fine_relief_rms_before_world_units": before_world,
                           "fine_relief_rms_after_world_units": after_world, **stranded.counts,
                           **held_window.describe()})
    result = _with_polygon_warnings(document, arguments, result)
    warnings: list[str] = [*result.data.get("warnings", []),
                           *list_approach_change_warnings(context, approaches_before)]
    for warning in (stranded.warning, held_window.describe_warning()):
        if warning is not None:
            warnings.append(warning)
    # Smoothing toward an open-ground average must calm open ground; a rise means the edit added folds.
    if after_world > before_world:
        warnings.append(f"Fine relief rose from {before_world:.2f} to {after_world:.2f} world units: call undo_edit "
                        "and smooth a smaller polygon over the busy open ground, away from heaps and channel walls")
    if not warnings:
        return result
    return replace(result, data={**result.data, "warnings": warnings})


def compute_erode(context: AgentContext, arguments: ErodeArguments) -> generators.ErosionPreview:
    document: MapDocument = require_land(context)
    preset: str = arguments["preset"]
    if preset not in EROSION_PRESETS:
        raise AgentToolError(f"Unknown erosion preset {preset!r}; choose {', '.join(EROSION_PRESETS)}")
    params: erosion.ErosionParams = replace(EROSION_PRESETS[preset], iterations=arguments["iterations"])
    reason: str = erosion.refusal(params)
    if reason:
        raise AgentToolError(reason)
    polygon: tuple[tuple[float, float], ...] | None = (
        polygon_points(arguments["polygon"]) if "polygon" in arguments else None)
    snapshot: generators.Snapshot = generators.take_snapshot(document, ())
    inputs: generators.JobInputs = generators.make_job_inputs(
        document, "erosion", "Polygon" if polygon else "Whole map", polygon,
        Filters(codes=None, skip_occupied=False), params)
    return generators.erosion_job(snapshot, inputs, Progress(params.iterations))


def commit_erode(context: AgentContext, preview: object) -> ToolResult:
    if not isinstance(preview, generators.ErosionPreview):
        raise AgentToolError("The job returned no erosion preview")
    document: MapDocument = require_land(context)
    if preview.inputs.document() is not document or preview.inputs.revision != document.revision:
        raise AgentToolError("The map changed while this ran; try again")
    reason: str = generators.preview_mismatch("erosion", preview, document)
    if reason:
        raise AgentToolError(reason)
    if document.passability is not None:
        preview = replace(preview, passability=slope_rule.reset_slope_codes(document.passability, preview.heights))
    edited: np.ndarray = preview.heights != document.heights
    reference_fine_relief_world: float | None = None
    fine_relief_before_world: float = 0.0
    # Direct compute/commit callers need the same undo boundary as run_tool callers.
    if not document.script_running:
        # Reference maps load before the undo step opens, as shape_landform's steep budget does.
        reference_fine_relief_world = _read_reference_fine_relief_world(context)
        fine_relief_before_world = census.measure_fine_relief_rms_world_units(document)
        with document.agent_step("Agent: Erode"):
            changed: int = generators.apply_preview(document, preview, label="Erode")
    else:
        # No reference map may load inside a caller's open undo step, so the rill warning is skipped.
        changed = generators.apply_preview(document, preview, label="Erode")
    warnings: list[str] = _cliff_texture_warnings(document, edited)
    warnings.extend(_erosion_rill_warnings(document, fine_relief_before_world, reference_fine_relief_world))
    # erode owns its transaction; the registry accepts a call with no undo entry only when "changed" is exactly False.
    return ToolResult(preview.summary, {"changed": changed or False, "warnings": warnings})


def _read_reference_fine_relief_world(context: AgentContext) -> float | None:
    """The census fine relief of the planet's shipped skirmish map nearest in size; None when there is none."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    measured: dict[tuple[str, str, float], float | None] = _REFERENCE_FINE_RELIEF.setdefault(context.game.data, {})
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[str, str, float] = (role, planet.casefold(), side_world)
    if key in measured:
        return measured[key]
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, role, side_world=side_world)
    measured[key] = census.measure_fine_relief_rms_world_units(found[1]) if found is not None else None
    return measured[key]


def open_planet_reference(game: headless.Game, planet: str, role: str, *,
                          side_world: float = 0.0,
                          campaign_rows: Sequence[Mapping[str, Any]] | None = None) -> tuple[str, MapDocument] | None:
    """Open the planet's reference nearest the requested side, or the smallest when no size is given."""
    if role not in (layer_profiles.ROLE_SKIRMISH, layer_profiles.ROLE_CAMPAIGN):
        raise ValueError(f"Unsupported land map pool role: {role!r}")
    stock: headless.Game = reference.stock_context(game)
    if role == layer_profiles.ROLE_CAMPAIGN:
        rows: Sequence[Mapping[str, Any]] = (
            layer_profiles.read_pool_rows(game, role) if campaign_rows is None else campaign_rows)
        match: Mapping[str, Any] | None = layer_profiles.find_planet_pool_row(rows, planet, side_world)
        if match is None:
            return None
        map_path: str = match["map"]
        return map_path, MapDocument.from_bytes(stock.data.read(map_path), persist_cache=False)
    candidates: list[reference.ReferenceMap] = sorted(
        reference.list_reference_maps(stock.data, kind="land", planet=planet),
        key=lambda item: (abs(max(item.size_world_units) - side_world), item.map))
    for candidate in candidates:
        document: MapDocument = MapDocument.from_bytes(stock.data.read(candidate.map), persist_cache=False)
        # The census reference is a skirmish map; a campaign map of the same planet does not count.
        if (document.num_players() or 0) >= reference.MIN_SKIRMISH_PLAYERS:
            return candidate.map, document
    return None


def _erosion_rill_warnings(document: MapDocument, before_world: float, reference_world: float | None) -> list[str]:
    if reference_world is None:
        return []
    after_world: float = census.measure_fine_relief_rms_world_units(document)
    limit_world: float = reference_world * census.REFERENCE_DEPARTURE_FACTOR_RATIO
    if after_world <= limit_world or after_world <= before_world:
        return []
    return [f"Erosion raised fine_relief_rms_world_units from {before_world:.1f} to {after_world:.1f}, above "
            f"{limit_world:.1f} ({census.REFERENCE_DEPARTURE_FACTOR_RATIO:g} x the planet reference "
            f"{reference_world:.1f}): erosion adds rills. Call undo_edit and soften relief with smooth_relief."]


def erode(context: AgentContext, arguments: ErodeArguments) -> ToolResult:
    return commit_erode(context, compute_erode(context, arguments))


def import_height_map(context: AgentContext, arguments: ImportHeightMapArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    try:
        image: grey_images.GreyImage | grey_images.R16Samples = grey_images.read_heightfile(Path(arguments["path"]))
        if isinstance(image, grey_images.R16Samples):
            image = grey_images.shape_r16(image)
        polygon: tuple[tuple[float, float], ...] | None = (
            polygon_points(arguments["polygon"]) if "polygon" in arguments else None)
        plan: raster_import.HeightPlan = raster_import.height_plan(
            image, document.heights.shape, hmin=0.0, hmax=arguments["scale"],
            scale=document.height_scale, polygon=polygon)
        values: np.ndarray
        count: int
        values, count = raster_import.height_write(document, plan, None)
        passability: np.ndarray | None = _build_window_slope_codes(document, plan.rows, plan.cols, values)
        document.apply_shape(plan.rows, plan.cols, values, label="Import height map",
                             passability=passability, offsets=document.ground_offsets())
    except (OSError, grey_images.ImageRefused) as error:
        raise AgentToolError(str(error)) from error
    return ToolResult(f"Imported {count} vertices", {"changed": count})


def protect_region(context: AgentContext, arguments: ProtectRegionArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    polygon: tuple[tuple[float, float], ...] = polygon_points(arguments["polygon"])
    if arguments["on"]:
        changed: bool = protection.add_region(document, polygon)
    else:
        regions: tuple[ProtectRegion, ...] = tuple(region for region in document.sidecar.protect if region.polygon != polygon)
        changed = document.set_sidecar(replace(document.sidecar, protect=regions), label="Unprotect region")
    return ToolResult("Protect regions updated", {"changed": changed})


def _read_river_track_texture(document: MapDocument) -> str | None:
    """The planet family's river ribbon texture; None where shipped maps have only dry beds."""
    family: str | None = landmarks.family_for_planet(str(fields.read_value(document, "map.planet_name") or ""))
    return RIVER_TRACK_TEXTURES.get(family, DEFAULT_RIVER_TRACK_TEXTURE) if family else DEFAULT_RIVER_TRACK_TEXTURE


def _choose_river_track_style(context: AgentContext, family_texture: str) -> draped_streams.RibbonStyle:
    """The planet reference's main ribbon style, else family_texture with Naboo's properties, written as they are
   ."""
    learned: draped_streams.RibbonStyle | None = draped_streams.read_reference_ribbon_style(context)
    if learned is not None:
        return learned
    return draped_streams.RibbonStyle(family_texture, RIVER_TRACK_PROPERTIES, "planet family table",
                                      is_held_at_table=False)


def _style_new_river_track(document: MapDocument, style: draped_streams.RibbonStyle, bed_width_world: float,
                           table_world: float | None, drape_track: Callable[[Any], None] | None = None) -> None:
    """Give the track apply_path just created the style's look, raise its points under table_world to the table when
    the style is held at the table, and re-record it on the stored path. A draped stream's drape_track
    (draped_streams.build_ribbon_drape) then sets its learned widths, height and lift.

    The kernel treats display_flags as read-only, so the styled record replaces the editor-default one.
    """
    # apply_path appends its new track and its new stored path last.
    track_index: int = len(document.tracks) - 1
    tracks_module: Any = kernel.import_kernel_module("ted_tracks")
    tree: Any = kernel.import_kernel_module("ted_format").parse(document.preview_bytes)
    track: Any = tracks_module.read_tracks(tree).tracks[track_index]
    track.set_texture(style.texture)
    for name, value in style.properties.items():
        track.set_property(name, value)
    track.set_track_width(0, bed_width_world * RIVER_TRACK_WIDTH_RATIO)
    if style.is_held_at_table and table_world is not None:
        for index, point in enumerate(track.points):
            if point[2] < table_world:
                track.move_point(index, (float(point[0]), float(point[1]), table_world))
    if drape_track is not None:
        drape_track(track)
    property_leaf: Any = next(chunk for chunk in track.chunks if chunk.chunk_id == TRACK_PROPERTY_CHUNK_ID)
    display_flags: Any = next(mini for mini in property_leaf.minis if mini.mini_id == TRACK_DISPLAY_FLAGS_MINI_ID)
    display_flags.payload = struct.pack(TRACK_DISPLAY_FLAGS_FORMAT, RIVER_TRACK_DISPLAY_FLAGS)
    document.delete_track(track_index)
    document.add_track(record=track.to_bytes())
    styled: Any = document.tracks[track_index]
    stored: paths.StoredPath = document.sidecar.paths[-1]
    track_ref: paths.TrackRef = paths.TrackRef(track_index, paths.track_fingerprint(styled), styled.raw_sha256)
    document.set_sidecar(replace(document.sidecar, paths=document.sidecar.paths[:-1] + (
        replace(stored, record=replace(stored.record, track=track_ref), record_source=None),)), label="Agent: Carve path")


def _build_carve_recipe(document: MapDocument, arguments: CarvePathArguments, preset: paths.Recipe,
                        defaults: OrganicPathDefaults) -> paths.OrganicRecipe:
    meander_ratio: float = arguments.get("meander", defaults.meander_ratio)
    variation_ratio: float = arguments.get("width_variation", defaults.width_variation_ratio)
    end_height_world: float = preset.end_height
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    end_ground_world: float = sample_height(world, *arguments["points"][-1])
    if preset is FORD_RECIPE:
        # The Descend grade runs the ford bed straight from the start shoulder to the end shoulder height.
        end_height_world = end_ground_world
    elif preset.grade == "Descend":
        # The editor preset's end height is world height 0, so on raised ground the bed sank by the whole ground
        # height toward the end. Ending on the lower
        # end's ground keeps the bed at least carve_depth under the ground at both ends and never climbing.
        end_height_world = min(sample_height(world, *arguments["points"][0]), end_ground_world)
    return paths.OrganicRecipe(
        kind=preset.kind, width=arguments.get("width", preset.width), bank=preset.bank,
        grade=preset.grade, smoothing=preset.smoothing, end_height=end_height_world,
        carve=arguments.get("carve_depth", preset.carve), texture=preset.texture,
        texture_slot=arguments.get("texture_slot", preset.texture_slot),
        texture_width=arguments.get("texture_width", preset.texture_width),
        track=preset.track, passability=preset.passability, side=preset.side,
        height=preset.height, face_width=preset.face_width, top_width=preset.top_width,
        impassable=preset.impassable, width_variation=variation_ratio,
        edge_roughness=terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO if meander_ratio or variation_ratio else 0.0,
        seed=arguments.get("seed", DEFAULT_NOISE_SEED))


def mint_path_names(document: MapDocument, count: int) -> tuple[str, ...]:
    """``count`` new "Path N" names numbered after the highest stored one.

    Numbering after the stored count reused a live name once forget_path had removed an earlier record (an earlier run
    urban held two "Path 14" records)."""
    numbers: list[int] = [int(match.group(1)) for path in document.sidecar.paths
                          if (match := PATH_NAME_PATTERN.fullmatch(path.name))]
    first_number: int = max(numbers, default=0) + 1
    return tuple(f"Path {first_number + index}" for index in range(count))


def _find_edge_overrun_point(end: np.ndarray, inner: np.ndarray, shape: tuple[int, int],
                             reach_world: float) -> tuple[float, float] | None:
    """Where the path continues out of the map past end (inner is its neighbour on the curve), or None when end is
    not on a map edge or its square cut already lies along that edge."""
    max_world: np.ndarray = (np.array(shape[::-1]) - 1) * shaping.CELL
    outward: np.ndarray = ((end >= max_world - EDGE_END_TOLERANCE_WORLD).astype(float)
                           - (end <= EDGE_END_TOLERANCE_WORLD).astype(float))
    outward_length: float = float(np.hypot(*outward))
    tangent: np.ndarray = end - inner
    tangent_length: float = float(np.hypot(*tangent))
    if outward_length == 0.0 or tangent_length == 0.0:
        return None
    outward /= outward_length
    slant_sine: float = abs(float(outward[0] * tangent[1] - outward[1] * tangent[0])) / tangent_length
    if reach_world * slant_sine < EDGE_END_MAX_WEDGE_WORLD:
        return None
    overrun: np.ndarray = end + outward * (reach_world + EDGE_END_OVERRUN_MARGIN_WORLD)
    return float(overrun[0]), float(overrun[1])


def _extend_ends_past_map_edge(points: tuple[tuple[float, float], ...], shape: tuple[int, int],
                               reach_world: float) -> tuple[tuple[float, float], ...]:
    """points with each end that meets a map edge at a slant continued straight out of the map, square to that
    edge."""
    curve: np.ndarray = np.asarray(points, dtype=np.float64)
    start_overrun: tuple[float, float] | None = _find_edge_overrun_point(curve[0], curve[1], shape, reach_world)
    end_overrun: tuple[float, float] | None = _find_edge_overrun_point(curve[-1], curve[-2], shape, reach_world)
    return ((start_overrun,) if start_overrun else ()) + points + ((end_overrun,) if end_overrun else ())


def _read_planet_family(document: MapDocument) -> str | None:
    return landmarks.family_for_planet(str(fields.read_value(document, "map.planet_name") or ""))


def _read_learned_river_excursion_ratio(context: AgentContext) -> float:
    """The median excursion over chord of the planet reference's river tracks; the shipped natural median
    (water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO) without game data or a reference river track."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if context.game is None or not planet:
        return water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    measured: dict[tuple[str, str, float], float | None] = _REFERENCE_RIVER_EXCURSION.setdefault(context.game.data, {})
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[str, str, float] = (role, planet.casefold(), side_world)
    if key not in measured:
        found: tuple[str, MapDocument] | None = open_planet_reference(
            context.game, planet, role, side_world=side_world)
        measured[key] = _measure_river_track_excursion_ratio(found[1]) if found is not None else None
    learned_ratio: float | None = measured[key]
    return learned_ratio if learned_ratio is not None else water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO


def _measure_river_track_excursion_ratio(document: MapDocument) -> float | None:
    """The median excursion over chord of the map's river tracks long enough to judge; None without one."""
    ratios: list[float] = []
    for track in document.tracks:
        if RIVER_TRACK_TEXTURE_NAME_PART not in str(track.texture).casefold():
            continue
        course: water_profile.ChannelCourse = water_profile.measure_channel_course(
            np.asarray(track.points, dtype=np.float64)[:, :TRACK_POINT_XY_COUNT])
        if course.chord_world >= regularity.MIN_JUDGED_CHANNEL_CHORD_WORLD:
            ratios.append(course.excursion_chord_ratio)
    return float(np.median(ratios)) if ratios else None


def _measure_on_map_offset_ratio(base: np.ndarray, offsets: np.ndarray, shape: tuple[int, int]) -> float:
    """The largest share (0-1) of offsets that keeps every point of base + offsets on the map."""
    max_world: np.ndarray = (np.asarray(shape[::-1], dtype=np.float64) - 1) * shaping.CELL
    room_world: np.ndarray = np.where(offsets > 0, max_world - base, base)
    moving: np.ndarray = offsets != 0
    if not moving.any():
        return 1.0
    return float(np.clip(np.min(room_world[moving] / np.abs(offsets[moving])), 0.0, 1.0))


@dataclass(frozen=True)
class RiverCourse:
    points: tuple[tuple[float, float], ...]
    added_excursion_world: float
    longest_straight_reach_world: float
    # How far the pins pulled the bent course in all (_pin_river_course), and, per pin, where the course ran before
    # the pull; 0 and () without pins.
    total_pin_pull_world: float = 0.0
    unpinned_points: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class PinnedCurve:
    curve: np.ndarray
    total_pull_world: float
    unpinned_points: tuple[tuple[float, float], ...]


def _pin_river_course(bent: np.ndarray, points: tuple[tuple[float, float], ...],
                      pins: tuple[np.ndarray, ...]) -> PinnedCurve:
    """bent pulled through each pin: the course sample drawn from the drawn curve's sample nearest the pin moves onto
    it, its neighbours by a smoothstep share easing out over CROSSING_PIN_FADE_PER_PULL_RATIO times the pull. bent
    holds one sample per drawn curve sample (terrain_noise.meander_curve offsets the drawn samples)."""
    drawn: np.ndarray
    drawn_arc: np.ndarray
    drawn, drawn_arc = paths.curve_of(points)
    pinned: np.ndarray = bent.copy()
    total_pull_world: float = 0.0
    unpinned_points: list[tuple[float, float]] = []
    # Pins pull one after another, so a later pin's ease reads the course the earlier pins left.
    for pin in pins:
        index: int = int(np.hypot(*(drawn - pin).T).argmin())
        unpinned_points.append((float(bent[index][0]), float(bent[index][1])))
        pull: np.ndarray = pin - pinned[index]
        pull_world: float = float(np.linalg.norm(pull))
        if pull_world == 0:
            continue
        total_pull_world += pull_world
        eased: np.ndarray = np.clip(np.abs(drawn_arc - drawn_arc[index])
                                    / (pull_world * CROSSING_PIN_FADE_PER_PULL_RATIO), 0.0, 1.0)
        share: np.ndarray = 1.0 - eased * eased * (terrain_noise.SMOOTH_CUBIC - terrain_noise.SMOOTH_QUADRATIC * eased)
        pinned += share[:, None] * pull
    return PinnedCurve(pinned, total_pull_world, tuple(unpinned_points))


def _draw_river_bends(document: MapDocument, points: tuple[tuple[float, float], ...], width_world: float,
                      meander_ratio: float, seed: int, excursion_world: float,
                      pins: tuple[np.ndarray, ...]) -> RiverCourse:
    """The river curve with its meanders and broad bends swinging excursion_world aside, the swing shrunk to stay on
    the map, then pulled through each pin (_pin_river_course)."""
    plain: np.ndarray
    plain, _ = terrain_noise.meander_curve(points, width_world, meander_ratio, seed, with_river_meanders=True)
    bent: np.ndarray
    bent, _ = terrain_noise.meander_curve(points, width_world, meander_ratio, seed,
                                          bend_excursion_world=excursion_world, with_river_meanders=True)
    on_map_ratio: float = _measure_on_map_offset_ratio(plain, bent - plain, document.heights.shape)
    if on_map_ratio < 1.0:
        bent, _ = terrain_noise.meander_curve(points, width_world, meander_ratio, seed,
                                              bend_excursion_world=excursion_world * on_map_ratio,
                                              with_river_meanders=True)
    pinned: PinnedCurve = _pin_river_course(bent, points, pins)
    return RiverCourse(tuple(map(tuple, pinned.curve)), excursion_world * on_map_ratio,
                       water_profile.measure_longest_straight_reach_world(pinned.curve), pinned.total_pull_world,
                       pinned.unpinned_points)


def _list_river_course_pins(points: tuple[tuple[float, float], ...], crossing_points: list[list[float]],
                            reach_world: float) -> tuple[np.ndarray, ...]:
    """The crossing points within reach_world of the drawn polyline's curve: the points the bent course must pass.
    A point farther off is left to _snap_river_crossings, which refuses it naming the nearest course point."""
    drawn: np.ndarray = paths.curve_of(points)[0]
    requested: list[np.ndarray] = [np.asarray(point, dtype=np.float64) for point in crossing_points]
    return tuple(point for point in requested if float(np.hypot(*(drawn - point).T).min()) <= reach_world)


def _bend_river_course(document: MapDocument, points: tuple[tuple[float, float], ...], recipe: paths.OrganicRecipe,
                       meander_ratio: float, excursion_ratio: float, pins: tuple[np.ndarray, ...]) -> RiverCourse:
    """The meandering river curve with broad bends added until it swings excursion_ratio of its chord aside, as
    shipped rivers do; bends the drawn polyline already makes count, and the swing shrinks to stay on the map. The
    course is redrawn with other seeds (RIVER_BEND_ATTEMPTS) while a reach runs straighter than shipped rivers'. With
    pins, every attempt is drawn and pinned, and _choose_pinned_river_course picks one."""
    drawn: water_profile.ChannelCourse = water_profile.measure_channel_course(np.asarray(points, dtype=np.float64))
    missing_world: float = max(0.0, (excursion_ratio - drawn.excursion_chord_ratio) * drawn.chord_world)
    attempts: list[RiverCourse] = []
    for attempt in range(RIVER_BEND_ATTEMPTS):
        attempts.append(_draw_river_bends(document, points, recipe.width, meander_ratio,
                                          recipe.seed + attempt * RIVER_BEND_RETRY_SEED_STEP, missing_world, pins))
        if not pins and attempts[-1].longest_straight_reach_world <= water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD:
            break
    if pins:
        return _choose_pinned_river_course(attempts, pins)
    return min(attempts, key=lambda course: course.longest_straight_reach_world)


def _is_straight_river_course(course: RiverCourse) -> bool:
    return regularity.is_straight_channel_course(water_profile.measure_channel_course(np.asarray(course.points)))


def _choose_pinned_river_course(attempts: list[RiverCourse], pins: tuple[np.ndarray, ...]) -> RiverCourse:
    """Of the pinned attempts that still read natural (regularity.is_straight_channel_course), the one the pins pulled
    least, then the one with the shortest straight reach: its bends already pass nearest the crossings. AgentToolError
    when every pinned attempt reads ruler straight (two pins on a near-straight polyline left sinuosity
    1.20 and a 4% swing), naming where the bends ran past each crossing so the agent can draw them in."""
    natural: list[RiverCourse] = [course for course in attempts if not _is_straight_river_course(course)]
    if natural:
        return min(natural, key=lambda course: (course.total_pin_pull_world, course.longest_straight_reach_world))
    least_pulled: RiverCourse = min(attempts, key=lambda course: course.total_pin_pull_world)
    measured: water_profile.ChannelCourse = water_profile.measure_channel_course(np.asarray(least_pulled.points))
    places: str = "; ".join(
        f"crossing {[round(value) for value in pin]}: the bends ran {float(np.linalg.norm(pin - course_point)):.0f} "
        f"world units off it, at {[round(value) for value in course_point]}"
        for pin, course_point in zip(pins, (np.asarray(point) for point in least_pulled.unpinned_points)))
    raise AgentToolError(
        f"Pinning the River through its crossing points leaves it ruler straight (sinuosity "
        f"{measured.sinuosity_ratio:.2f}, a swing of {measured.excursion_chord_ratio:.0%} of its chord, under the "
        f"shipped natural floors {regularity.MIN_NATURAL_CHANNEL_SINUOSITY_RATIO:.2f} and "
        f"{regularity.MIN_NATURAL_CHANNEL_EXCURSION_CHORD_RATIO:.0%}), so the bends were kept and nothing was carved. "
        f"{places}. Draw the bends into the polyline near the crossings (vertices that swing aside before and after "
        "each crossing point, which then lies on the drawn bend), so the River adds little swing of its own there.")


def _straight_river_warnings(course: water_profile.ChannelCourse) -> list[str]:
    """find_regular_shapes' straight_channel verdicts on the stored course (regularity.measure_stored_channel_course),
    given when the river is cut so it is not found only after paint."""
    warnings: list[str] = []
    if regularity.is_straight_channel_course(course):
        warnings.append(
            f"This river reads ruler straight: sinuosity {course.sinuosity_ratio:.2f} and a swing of "
            f"{course.excursion_chord_ratio:.0%} of its {course.chord_world:.0f} world-unit chord, under the shipped "
            f"natural floors {regularity.MIN_NATURAL_CHANNEL_SINUOSITY_RATIO:.2f} and "
            f"{regularity.MIN_NATURAL_CHANNEL_EXCURSION_CHORD_RATIO:.0%}. "
            "Redraw it with one or two broad bends, or keep meander above 0 so River adds its learned bends.")
    if regularity.has_long_straight_reach(course):
        warnings.append(
            f"One reach of this river runs straight for {course.longest_straight_reach_world:.0f} world units, past "
            f"the {water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD:.0f}-unit ceiling of shipped rivers; undo it and carve again "
            "with another seed or a polyline with a bend in that reach.")
    return warnings


def _read_cliff_tilt_degrees(document: MapDocument) -> float:
    """The steepest tilt of the map's rock or cliff slots laid as cliff facings; without one, the shipped canyon wall
    limit (terrain_noise.CANYON_WALL_SLOPE_LIMIT_DEGREES)."""
    tilts_degrees: list[float] = []
    for slot, name in enumerate(document.layer_names or ()):
        is_rock: bool = bool(name) and any(part in name.casefold() for part in census.ROCK_TEXTURE_NAME_FAMILIES)
        tilt_degrees: float = abs(float(fields.read_value(document, "terrain.layer_tilt_angle", {"slot": slot}) or 0.0))
        if is_rock and tilt_degrees >= MIN_CLIFF_FACING_TILT_DEGREES:
            tilts_degrees.append(tilt_degrees)
    return max(tilts_degrees, default=terrain_noise.CANYON_WALL_SLOPE_LIMIT_DEGREES)


def _measure_planned_wall_slope_degrees(document: MapDocument, plan: PathPlan) -> float:
    """RIVER_WALL_SLOPE_PERCENTILE of the slopes over the vertices the plan changes, read on the planned heights."""
    planned_heights: np.ndarray = document.heights.copy()
    planned_heights[plan.rows, plan.cols] = plan.final["heights"]
    changed: np.ndarray = plan.final["heights"] != document.heights[plan.rows, plan.cols]
    if not changed.any():
        return 0.0
    slopes_degrees: np.ndarray = slope_rule.slope_plane(planned_heights)[plan.rows, plan.cols]
    return float(np.percentile(slopes_degrees[changed], RIVER_WALL_SLOPE_PERCENTILE))


@dataclass(frozen=True)
class RiverBank:
    recipe: paths.OrganicRecipe
    wall_slope_degrees: float
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class WallLimit:
    """The steepest a River's walls may stand and what sets it, named in the warning when they stand steeper."""
    degrees: float
    reason: str


def _choose_river_wall_limit(document: MapDocument, is_wet: bool) -> WallLimit:
    """The cliff tilt (_read_cliff_tilt_degrees), so the cliff texture covers the walls unstretched; a wet River's banks
    also stay under the pond bank limit, as sink_ponds' shores do."""
    from .tools_water import MAX_BANK_SLOPE_DEGREES  # deferred: tools_water imports tools_terrain

    tilt_degrees: float = _read_cliff_tilt_degrees(document)
    if is_wet and MAX_BANK_SLOPE_DEGREES < tilt_degrees:
        return WallLimit(MAX_BANK_SLOPE_DEGREES, "pond bank limit")
    return WallLimit(tilt_degrees, "cliff tilt")


@dataclass(frozen=True)
class LevelBed:
    points: tuple[tuple[float, float], ...]
    recipe: paths.OrganicRecipe


def _level_river_bed(document: MapDocument, points: tuple[tuple[float, float], ...], recipe: paths.OrganicRecipe,
                     bed_world: float) -> LevelBed:
    """points and recipe with the Descend grade flattened to bed_world: water is one level, so a wet bed that followed
    the ground would rise out of it. The grade starts at the ground under the first point, so ending at that height
    keeps the line level and the carve sets its depth. A carve is never negative (census counts carved channels by
    it), so the course starts at its higher end; where both ends lie under bed_world the bed climbs to it uncarved."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    curve: np.ndarray = np.asarray(points, dtype=np.float64)
    end_grounds_world: np.ndarray = np.asarray(sample_heights(world, curve[[0, -1], 0], curve[[0, -1], 1]))
    if end_grounds_world[-1] > end_grounds_world[0]:
        points = points[::-1]
    carve_world: float = max(0.0, float(end_grounds_world.max()) - bed_world)
    return LevelBed(points, replace(recipe, end_height=bed_world + carve_world, carve=carve_world))


@dataclass(frozen=True)
class MassifBank:
    """How a River's bank meets the massifs beside it (MASSIF_BANK_BLEND_WORLD): the share of the shore bank per
    vertex of the map, the wall and shore slopes, and how far the waterline stands over the bed (None for a dry bed,
    which has no shore shelf)."""
    shore_weight: np.ndarray
    wall_degrees: float
    shore_slope_degrees: float
    waterline_over_bed_world: float | None


@dataclass(frozen=True)
class RiverReference:
    """What a River reads from the planet reference (else the family pool): the shore slope its banks take beside a
    massif and the relief evenness band its corridor is judged against (None without a measured reference)."""
    shore_slope_degrees: float
    evenness_band: census.EvennessBand | None


def _read_river_reference(context: AgentContext) -> RiverReference:
    from .tools_water import MIN_SHORE_SLOPE_DEGREES, choose_learned_water_profile  # deferred: imports this module

    role: str = layer_profiles.read_document_role(context.document)
    rows: list[Mapping[str, Any]] = layer_profiles.read_pool_rows(context.game, role)
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    targets: layer_profiles.LayerTargets = layer_profiles.choose_layer_targets(rows, planet, side_world, role=role)[0]
    shore_slope_degrees: float = max(choose_learned_water_profile(targets).shore_slope_degrees,
                                     MIN_SHORE_SLOPE_DEGREES)
    if targets.reference is None:
        return RiverReference(shore_slope_degrees, None)
    reference_row: census.CensusRow = cast(census.CensusRow, next(row for row in rows if row["map"] == targets.maps[0]))
    return RiverReference(shore_slope_degrees, census.read_relief_evenness_band(reference_row))


def _plan_massif_bank(heaps: np.ndarray, limit: WallLimit, shore_slope_degrees: float,
                      river_water: RiverWater | None) -> MassifBank:
    """A dry bed takes the shore bank beside massifs only. A wet River takes it everywhere, so its waterline stands a
    fixed wall run past the bed edge and _fit_wet_river_bank can set the wet width by the bed: on the smoothstep
    bank the water climbed most of each 160-unit bank, 327 wide for a declared 150."""
    heap_share: np.ndarray = terrain_noise.low_pass_world(heaps.astype(np.float64), MASSIF_BANK_BLEND_WORLD)
    shore_weight: np.ndarray = (np.ones(heaps.shape) if river_water is not None
                                else np.clip(heap_share / MASSIF_BANK_FULL_HEAP_SHARE_RATIO, 0.0, 1.0))
    waterline_over_bed_world: float | None = (river_water.table_world - river_water.bed_world
                                              if river_water is not None else None)
    return MassifBank(shore_weight, limit.degrees - RIVER_WALL_AIM_MARGIN_DEGREES, shore_slope_degrees,
                      waterline_over_bed_world)


def _measure_shore_bank_rise_world(outside_bed_world: np.ndarray, bank: MassifBank) -> np.ndarray:
    """How high a massif-side bank stands over the bed outside_bed_world past the bed edge (MassifBank)."""
    wall_ratio: float = math.tan(math.radians(bank.wall_degrees))
    if bank.waterline_over_bed_world is None:
        return wall_ratio * outside_bed_world
    wall_run_to_waterline_world: float = bank.waterline_over_bed_world / wall_ratio
    past_waterline_world: np.ndarray = outside_bed_world - wall_run_to_waterline_world
    shelf_world: np.ndarray = np.clip(past_waterline_world, 0.0, water_profile.SHORE_RING_WORLD)
    beyond_shelf_world: np.ndarray = np.maximum(past_waterline_world - water_profile.SHORE_RING_WORLD, 0.0)
    return (wall_ratio * (np.minimum(outside_bed_world, wall_run_to_waterline_world) + beyond_shelf_world)
            + math.tan(math.radians(bank.shore_slope_degrees)) * shelf_world)


def _narrow_bank_at_massifs(document: MapDocument, plan: PathPlan, path: paths.StoredPath,
                            bank: MassifBank) -> PathPlan:
    """plan with its bank, where a massif stands beside it, cut no lower than the shore bank (MassifBank) and never
    above the old ground, so the massif's own flank stays the bank; fill and the bed keep the plan's heights."""
    recipe: paths.Recipe = path.recipe
    assert isinstance(recipe, paths.OrganicRecipe), "carve_path builds every River recipe organic"
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    field: paths.PathField | None = paths.path_field(curve, arc, document.heights.shape, paths.reach_of(recipe))
    assert field is not None, "plan_path refuses a path that reaches no vertex"
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    bed_world: np.ndarray = (np.interp(field.along, arc, paths.centreline(curve, arc, world, recipe))
                             - recipe.carve)
    width_ratio: np.ndarray = terrain_noise.width_factors(field.along, recipe.width, recipe.width_variation,
                                                          recipe.seed)
    bed_radius_world: np.ndarray = recipe.width * width_ratio * paths.DIAMETER_TO_RADIUS_RATIO
    outside_bed_world: np.ndarray = np.maximum(field.distance - bed_radius_world, 0.0)
    shore_world: np.ndarray = bed_world + _measure_shore_bank_rise_world(outside_bed_world, bank)
    planned_heights: np.ndarray = document.heights.copy()
    planned_heights[plan.rows, plan.cols] = plan.final["heights"]
    planned_world: np.ndarray = planned_heights[field.rows, field.cols].astype(np.float64) * document.height_scale
    ground_world: np.ndarray = world[field.rows, field.cols]
    is_cut: np.ndarray = ground_world > planned_world
    shore_cut_world: np.ndarray = np.where(is_cut, np.minimum(ground_world, shore_world), planned_world)
    weight: np.ndarray = bank.shore_weight[field.rows, field.cols] * field.inside
    narrowed_world: np.ndarray = planned_world + weight * (shore_cut_world - planned_world)
    planned_heights[field.rows, field.cols] = np.rint(narrowed_world / document.height_scale).astype(
        planned_heights.dtype)
    return replace(plan, final={**plan.final, "heights": planned_heights[plan.rows, plan.cols]})


def _measure_levelled_heap_hectares(heaps_before: np.ndarray, document: MapDocument) -> float:
    heaps_after: np.ndarray = _find_playable_heaps(document)
    return float((heaps_before & ~heaps_after).sum()) * shaping.CELL ** 2 / reference.HECTARE_SQUARE_WORLD_UNITS


def _find_playable_heaps(document: MapDocument) -> np.ndarray:
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return relief_profile.find_outcrops(world, reference.build_playable_mask(document))


def _measure_evenness_departure_ratio(evenness_ratio: float, band: census.EvennessBand) -> float:
    return max(band.min_ratio - evenness_ratio, evenness_ratio - band.max_ratio, 0.0)


def _list_river_evenness_warnings(before_ratio: float | None, after_ratio: float | None, levelled_hectares: float,
                                  band: census.EvennessBand | None) -> list[str]:
    """A warning when the River's corridor took the relief evenness out of the reference's band, or further out."""
    if band is None or after_ratio is None:
        return []
    after_departure_ratio: float = _measure_evenness_departure_ratio(after_ratio, band)
    before_departure_ratio: float = (_measure_evenness_departure_ratio(before_ratio, band)
                                     if before_ratio is not None else 0.0)
    if after_departure_ratio <= before_departure_ratio:
        return []
    before_text: str = f"{before_ratio:.3f}" if before_ratio is not None else "unmeasured"
    return [f"This River levelled {levelled_hectares:.1f} ha of heap and moved the relief evenness (inner-third heap "
            f"share over the outer third's) from {before_text} to {after_ratio:.3f}, outside {band.reference_map}'s "
            f"{band.min_ratio:.3f}-{band.max_ratio:.3f}; undo it and route the river between massifs rather than "
            "through the middle's heaps."]


def _fit_river_bank(document: MapDocument, name: str, points: tuple[tuple[float, float], ...],
                    recipe: paths.OrganicRecipe, limit: WallLimit, massif_bank: MassifBank) -> RiverBank:
    """recipe with its bank widened until the walls stand at or under limit; a smoothstep bank's steepest grade falls
    in proportion to its width, so each round scales the bank by the ratio of the wall's slope tangent to the limit's.
    The walls are read with the bank narrowed beside massifs (_narrow_bank_at_massifs), so a massif's cut does not
    widen the bank elsewhere. Warns with the numbers when the widest bank still leaves steeper walls."""
    max_bank_world: float = max(recipe.bank, min(paths.RANGES["bank"][2], recipe.width * MAX_RIVER_BANK_WIDTH_RATIO))
    wall_degrees: float = 0.0
    for _ in range(RIVER_BANK_FIT_ROUNDS):
        path: paths.StoredPath = paths.StoredPath(name, points, recipe)
        plan: PathPlan = _narrow_bank_at_massifs(document, document.plan_path(path, index=None), path, massif_bank)
        wall_degrees = _measure_planned_wall_slope_degrees(document, plan)
        if wall_degrees <= limit.degrees or recipe.bank >= max_bank_world:
            break
        aim_degrees: float = limit.degrees - RIVER_WALL_AIM_MARGIN_DEGREES
        widening_ratio: float = math.tan(math.radians(wall_degrees)) / math.tan(math.radians(aim_degrees))
        recipe = replace(recipe, bank=min(max_bank_world, recipe.bank * widening_ratio))
    if wall_degrees <= limit.degrees:
        return RiverBank(recipe, wall_degrees)
    return RiverBank(recipe, wall_degrees, (
        f"River walls stand at {wall_degrees:.0f} degrees (p{RIVER_WALL_SLOPE_PERCENTILE:.0f}) on a {recipe.bank:.0f} "
        f"world-unit bank, steeper than the {limit.degrees:.0f}-degree {limit.reason}; route the river over lower "
        "ground.",))


@dataclass(frozen=True)
class WetBed:
    recipe: paths.OrganicRecipe
    warnings: tuple[str, ...] = ()


def _narrow_wet_bed(recipe: paths.OrganicRecipe, massif_bank: MassifBank) -> WetBed:
    """recipe with its bed narrowed so the water stands its declared width wide: a wet River's bank is the shore bank
    (_plan_massif_bank), whose wall meets the waterline a fixed run past the bed edge on each side. Warns when the
    declared width is narrower than the two walls need, so the bed keeps MIN_RIVER_BED_WIDTH_RATIO of it."""
    assert massif_bank.waterline_over_bed_world is not None, "a wet River's shore bank has a waterline"
    wall_run_world: float = massif_bank.waterline_over_bed_world / math.tan(math.radians(massif_bank.wall_degrees))
    declared_width_world: float = recipe.width
    min_recipe_width_world: float = paths.RANGES["width"][1]
    min_bed_width_world: float = max(min_recipe_width_world, declared_width_world * MIN_RIVER_BED_WIDTH_RATIO)
    bed_width_world: float = declared_width_world - wall_run_world / paths.DIAMETER_TO_RADIUS_RATIO
    if bed_width_world >= min_bed_width_world:
        return WetBed(replace(recipe, width=bed_width_world))
    wet_width_world: float = min_bed_width_world + wall_run_world / paths.DIAMETER_TO_RADIUS_RATIO
    return WetBed(replace(recipe, width=min_bed_width_world), (
        f"This River stands about {wet_width_world:.0f} world units wide in water for a declared "
        f"{declared_width_world:g}: its walls run {wall_run_world:.0f} from the bed to the waterline on each side. "
        f"Pass a width of at least {wet_width_world:.0f} for the water to match it.",))


def _list_shallow_river_warnings(river_water: RiverWater, pond_depth_world: float) -> list[str]:
    """A warning when the River's water stands shallower than MIN_RIVER_WATER_POND_DEPTH_RATIO of the learned pond
    depth."""
    water_depth_world: float = river_water.table_world - river_water.bed_world
    if water_depth_world >= pond_depth_world * MIN_RIVER_WATER_POND_DEPTH_RATIO:
        return []
    return [f"This River's water stands {water_depth_world:.1f} deep over its bed, under "
            f"{MIN_RIVER_WATER_POND_DEPTH_RATIO:.0%} of the planet's "
            f"{pond_depth_world:.1f} pond depth, so it reads as a flat ribbon over a mud bed. Undo it and carve "
            "again without carve_depth: the bed then stands one pond depth under the water table."]


@dataclass(frozen=True)
class RiverCrossing:
    """A crossing_points entry on the River's course: the nearest course point, its arc position, the unit direction
    across the river there, the bed's radius there, the bank carve_path narrows to, and the low bank its lips stand
    at (_measure_low_bank_world)."""
    point: np.ndarray
    along_world: float
    across: np.ndarray
    bed_radius_world: float
    bank_world: float
    low_bank_world: float


@dataclass(frozen=True)
class CrossingFit:
    """The narrowed plan and each crossing with its measured lip distances (back along and along ``across``) and the
    abutment height place_bridge would seat its deck at."""
    plan: PathPlan
    crossings: tuple[RiverCrossing, ...]
    lips_world: tuple[tuple[float, float], ...]
    abutments_world: tuple[float, ...]


def _measure_bed_radius_world(recipe: paths.OrganicRecipe, along_world: np.ndarray) -> np.ndarray:
    width_ratio: np.ndarray = terrain_noise.width_factors(along_world, recipe.width, recipe.width_variation, recipe.seed)
    return recipe.width * width_ratio * paths.DIAMETER_TO_RADIUS_RATIO


def _measure_low_bank_world(document: MapDocument, path: paths.StoredPath, along_world: float,
                            heaps: np.ndarray) -> float:
    """The river's low bank at a crossing: the median ground, before the carve, inside the River's reach within
    CROSSING_NARROW_HOLD_WORLD along the course, heaps left out (else along the whole course). Lips raised back toward
    heap ground stood 54 and 76 high and needed 507-unit approaches, where open banks stood a few units
    over the water."""
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    field: paths.PathField | None = paths.path_field(curve, arc, document.heights.shape, paths.reach_of(path.recipe))
    assert field is not None, "plan_path refuses a path that reaches no vertex"
    ground_world: np.ndarray = (document.heights[field.rows, field.cols].astype(np.float64)
                                * document.height_scale)
    open_ground: np.ndarray = (field.inside > 0) & ~heaps[field.rows, field.cols]
    in_strip: np.ndarray = open_ground & (np.abs(field.along - along_world) <= CROSSING_NARROW_HOLD_WORLD)
    bank_ground: np.ndarray = in_strip if in_strip.any() else open_ground
    if not bank_ground.any():
        # A course wholly through heaps has no open bank; its lips stand at the median ground it crosses.
        bank_ground = field.inside > 0
    return float(np.median(ground_world[bank_ground]))


def _measure_heap_share(heaps: np.ndarray, centre_world: np.ndarray, radius_world: float) -> float:
    """The share (0-1) of the vertices within radius_world of centre_world that are heap ground."""
    disc: np.ndarray = _build_vertex_disc_mask(heaps.shape, centre_world, radius_world)
    return float(heaps[disc].mean()) if disc.any() else 0.0


def _find_open_crossing_index(curve: np.ndarray, arc: np.ndarray, index: int, heaps: np.ndarray,
                              pad_reach_world: float) -> int | None:
    """The course point nearest curve[index] along the river, either way in CROSSING_OPEN_SEARCH_STEP_WORLD steps,
    whose pads stand on open ground; None when the whole course runs through heaps."""
    for offset_world in np.arange(CROSSING_OPEN_SEARCH_STEP_WORLD, float(arc[-1]), CROSSING_OPEN_SEARCH_STEP_WORLD):
        for along_world in (arc[index] - offset_world, arc[index] + offset_world):
            if not 0.0 <= along_world <= arc[-1]:
                continue
            candidate: int = min(int(np.searchsorted(arc, along_world)), len(curve) - 1)
            if _measure_heap_share(heaps, curve[candidate], pad_reach_world) <= CROSSING_MAX_HEAP_SHARE_RATIO:
                return candidate
    return None


def _refuse_crossing_on_heap(curve: np.ndarray, arc: np.ndarray, index: int, heaps: np.ndarray,
                             pad_reach_world: float) -> None:
    """AgentToolError when the crossing at curve[index] would seat its pads on heap ground
    (CROSSING_MAX_HEAP_SHARE_RATIO), naming the nearest course point along the river whose pads stand on open ground."""
    share: float = _measure_heap_share(heaps, curve[index], pad_reach_world)
    if share <= CROSSING_MAX_HEAP_SHARE_RATIO:
        return
    open_index: int | None = _find_open_crossing_index(curve, arc, index, heaps, pad_reach_world)
    point: list[int] = [round(value) for value in curve[index]]
    advice: str = ("no stretch of this course has open banks; route the river between massifs" if open_index is None
                   else f"the nearest open banks lie {abs(arc[open_index] - arc[index]):.0f} world units along the "
                        f"course at {[round(value) for value in curve[open_index]]}; cross there")
    raise AgentToolError(f"The crossing at {point} would seat its bridge pads on heap ground ({share:.0%} of the ground "
                         f"within {pad_reach_world:.0f} world units is heap); {advice}. Nothing was changed.")


def _snap_river_crossings(document: MapDocument, path: paths.StoredPath, crossing_points: list[list[float]],
                          aim_span_world: float, heaps: np.ndarray, pad_reach_world: float) -> tuple[RiverCrossing, ...]:
    """Each crossing point moved to the nearest point of the River's course, its bank chosen so the lips stand
    aim_span_world apart (a smoothstep bank's half-rise lies half its width past the bed edge). AgentToolError for a
    point farther from the course than the River's reach or whose pads would stand on heap ground."""
    recipe: paths.Recipe = path.recipe
    assert isinstance(recipe, paths.OrganicRecipe), "carve_path builds every River recipe organic"
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    reach_world: float = paths.reach_of(recipe)
    crossings: list[RiverCrossing] = []
    for requested in crossing_points:
        distances_world: np.ndarray = np.hypot(*(curve - np.asarray(requested, dtype=np.float64)).T)
        index: int = int(distances_world.argmin())
        if distances_world[index] > reach_world:
            raise AgentToolError(f"Crossing point {requested} lies {distances_world[index]:.0f} world units from the "
                                 f"River's course, outside its {reach_world:.0f}-unit reach; the nearest course point "
                                 f"is {[round(value) for value in curve[index]]}. A point on the drawn polyline pins "
                                 "the bent course; pass points on the drawn polyline or at that course point")
        _refuse_crossing_on_heap(curve, arc, index, heaps, pad_reach_world)
        tangent: np.ndarray = curve[min(index + 1, len(curve) - 1)] - curve[max(index - 1, 0)]
        tangent /= float(np.linalg.norm(tangent))
        bed_radius_world: float = float(_measure_bed_radius_world(recipe, arc[index:index + 1])[0])
        bank_world: float = max(CROSSING_MIN_BANK_WORLD, aim_span_world - 2 * bed_radius_world)
        crossings.append(RiverCrossing(curve[index], float(arc[index]), np.array((-tangent[1], tangent[0])),
                                       bed_radius_world, bank_world,
                                       _measure_low_bank_world(document, path, float(arc[index]), heaps)))
    return tuple(crossings)


def _narrow_bank_at_crossings(document: MapDocument, cut_plan: PathPlan, plan: PathPlan, path: paths.StoredPath,
                              crossings: tuple[RiverCrossing, ...]) -> PathPlan:
    """plan with its cut bank, near each crossing, set to a smoothstep bank of the crossing's width rising from the bed
    to the crossing's low bank (never above the old ground, never under the full cut of cut_plan, so a massif's kept
    flank is cut back too), held in full CROSSING_NARROW_HOLD_WORLD along the river either side and faded back over
    CROSSING_NARROW_FADE_WORLD; the bed and fill keep the plan's heights."""
    recipe: paths.Recipe = path.recipe
    assert isinstance(recipe, paths.OrganicRecipe), "carve_path builds every River recipe organic"
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    field: paths.PathField | None = paths.path_field(curve, arc, document.heights.shape, paths.reach_of(recipe))
    assert field is not None, "plan_path refuses a path that reaches no vertex"
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    bed_world: np.ndarray = (np.interp(field.along, arc, paths.centreline(curve, arc, world, recipe))
                             - recipe.carve)
    outside_bed_world: np.ndarray = np.maximum(field.distance - _measure_bed_radius_world(recipe, field.along), 0.0)
    cut_heights: np.ndarray = document.heights.copy()
    cut_heights[cut_plan.rows, cut_plan.cols] = cut_plan.final["heights"]
    cut_world: np.ndarray = cut_heights[field.rows, field.cols].astype(np.float64) * document.height_scale
    planned_heights: np.ndarray = document.heights.copy()
    planned_heights[plan.rows, plan.cols] = plan.final["heights"]
    ground_world: np.ndarray = world[field.rows, field.cols]
    is_cut: np.ndarray = ground_world > cut_world
    narrowed_world: np.ndarray = planned_heights[field.rows, field.cols].astype(np.float64) * document.height_scale
    for crossing in crossings:
        top_world: np.ndarray = np.minimum(ground_world, crossing.low_bank_world)
        rise_ratio: np.ndarray = relief_raster.smoothstep(outside_bed_world / crossing.bank_world)
        bank_world: np.ndarray = bed_world + (top_world - bed_world) * rise_ratio
        crossing_world: np.ndarray = np.where(is_cut, np.maximum(np.minimum(bank_world, top_world), cut_world),
                                              narrowed_world)
        past_hold_world: np.ndarray = np.abs(field.along - crossing.along_world) - CROSSING_NARROW_HOLD_WORLD
        weight: np.ndarray = ((1.0 - relief_raster.smoothstep(past_hold_world / CROSSING_NARROW_FADE_WORLD))
                              * field.inside)
        narrowed_world = narrowed_world + weight * (crossing_world - narrowed_world)
    planned_heights[field.rows, field.cols] = np.rint(narrowed_world / document.height_scale).astype(
        planned_heights.dtype)
    return replace(plan, final={**plan.final, "heights": planned_heights[plan.rows, plan.cols]})


def _measure_crossing_lips_world(heights_world: np.ndarray, crossing: RiverCrossing,
                                 bridge: BridgeMeasurement) -> tuple[float, float]:
    """The lip distances place_bridge reads for ``bridge`` laid across the river at the crossing; a bank rising too
    gently for place_bridge to find its wall puts that lip at the bank's half-rise, half its width past the bed."""
    deck_span_world: float = cast(float, bridge.deck_span_world_units)
    lips_world: tuple[float, float] = measure_channel_lip_distances_world(
        heights_world, crossing.point, crossing.across, cast(float, bridge.deck_width_world_units),
        measure_lip_search_world(deck_span_world))
    half_rise_world: float = crossing.bed_radius_world + crossing.bank_world * HALF_RATIO
    # A lip of 0 means no wall was found on that side.
    return lips_world[0] or half_rise_world, lips_world[1] or half_rise_world


def _locate_crossing_banks(crossing: RiverCrossing, lips_world: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The start and end bank points carve_path reports for place_bridge: the crossing's lips."""
    return crossing.point - crossing.across * lips_world[0], crossing.point + crossing.across * lips_world[1]


def _measure_pad_reach_world(bridge: BridgeMeasurement) -> float:
    """How far from a crossing's middle place_bridge reads the abutment pads: half the deck plus the bearing overlap."""
    return cast(float, bridge.deck_span_world_units) * HALF_RATIO + BRIDGE_BEARING_OVERLAP_WORLD


def _measure_crossing_abutment_world(heights_world: np.ndarray, crossing: RiverCrossing,
                                     lips_world: tuple[float, float], bridge: BridgeMeasurement) -> float:
    """The abutment height place_bridge seats ``bridge`` at between the crossing's reported banks."""
    start, end = _locate_crossing_banks(crossing, lips_world)
    midpoint: np.ndarray = (start + end) * HALF_RATIO
    pad_reach_world: float = _measure_pad_reach_world(bridge)
    banks: tuple[tuple[np.ndarray, np.ndarray], ...] = ((start, -crossing.across), (end, crossing.across))
    pad_ends: list[np.ndarray] = [midpoint + outward * pad_reach_world for _, outward in banks]
    return max(measure_bank_lips_world(heights_world, banks, pad_ends, cast(float, bridge.deck_width_world_units)))


def _fit_crossing_banks(document: MapDocument, cut_plan: PathPlan, plan: PathPlan, path: paths.StoredPath,
                        crossing_points: list[list[float]], bridge: BridgeMeasurement,
                        heaps: np.ndarray) -> CrossingFit:
    """plan narrowed at the snapped crossing points (_snap_river_crossings, _narrow_bank_at_crossings), each
    crossing's bank cut by however far its measured lips still stand past the aim, for up to
    CROSSING_BANK_FIT_ROUNDS rounds."""
    aim_span_world: float = (measure_bridge_reach_world(cast(float, bridge.deck_span_world_units))
                             * CROSSING_LIP_AIM_RATIO)
    crossings: tuple[RiverCrossing, ...] = _snap_river_crossings(document, path, crossing_points, aim_span_world,
                                                                 heaps, _measure_pad_reach_world(bridge))
    planned_heights: np.ndarray = document.heights.copy()
    narrowed: PathPlan = plan
    heights_world: np.ndarray = planned_heights.astype(np.float64) * document.height_scale
    lips_world: list[tuple[float, float]] = []
    for _ in range(CROSSING_BANK_FIT_ROUNDS):
        narrowed = _narrow_bank_at_crossings(document, cut_plan, plan, path, crossings)
        planned_heights[narrowed.rows, narrowed.cols] = narrowed.final["heights"]
        heights_world = planned_heights.astype(np.float64) * document.height_scale
        lips_world = [_measure_crossing_lips_world(heights_world, crossing, bridge) for crossing in crossings]
        excesses_world: list[float] = [sum(lips) - aim_span_world for lips in lips_world]
        if max(excesses_world) <= 0:
            break
        crossings = tuple(
            replace(crossing, bank_world=max(CROSSING_MIN_BANK_WORLD, crossing.bank_world - excess_world))
            if excess_world > 0 else crossing for crossing, excess_world in zip(crossings, excesses_world))
    abutments_world: tuple[float, ...] = tuple(
        _measure_crossing_abutment_world(heights_world, crossing, lips, bridge)
        for crossing, lips in zip(crossings, lips_world))
    return CrossingFit(narrowed, crossings, tuple(lips_world), abutments_world)


def _describe_crossings(fit: CrossingFit, bridge: BridgeMeasurement) -> tuple[list[dict[str, object]], list[str]]:
    """Each crossing's place_bridge bank points (at its lips), lip width, low bank and abutment height, and a warning
    per crossing whose lips still stand farther apart than the bridge reaches."""
    reach_world: float = measure_bridge_reach_world(cast(float, bridge.deck_span_world_units))
    described: list[dict[str, object]] = []
    warnings: list[str] = []
    for crossing, lips, abutment_world in zip(fit.crossings, fit.lips_world, fit.abutments_world):
        point: list[int] = [round(value) for value in crossing.point]
        lip_width_world: float = sum(lips)
        start, end = _locate_crossing_banks(crossing, lips)
        described.append({"point": point, "bridge": bridge.type,
                          "start": [round(value) for value in start], "end": [round(value) for value in end],
                          "lip_width_world_units": round(lip_width_world),
                          "bank_world_units": round(crossing.bank_world),
                          "low_bank_world": round(crossing.low_bank_world, 1),
                          "abutment_height_world": round(abutment_world, 1)})
        if lip_width_world > reach_world:
            warnings.append(f"The crossing at {point} stays {lip_width_world:.0f} world units between its lips, past "
                            f"{bridge.type}'s {reach_world:g} reach, as the ground beyond the bank rises too; move the "
                            "crossing point to lower banks.")
    return described, warnings


def _measure_river_lip_widths_world(document: MapDocument, path: paths.StoredPath) -> dict[str, int]:
    """Lip-to-lip widths (measure_channel_lip_distances_world) every RIVER_WIDTH_SAMPLE_STEP_WORLD along the course
    inside the playable area, at RIVER_WIDTH_PERCENTILES; empty when no sample lies in play."""
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(path.points)
    playable: np.ndarray = reference.build_playable_mask(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    widths_world: list[float] = []
    for along_world in np.arange(RIVER_WIDTH_SAMPLE_STEP_WORLD, float(arc[-1]), RIVER_WIDTH_SAMPLE_STEP_WORLD):
        index: int = min(int(np.searchsorted(arc, along_world)), len(curve) - 2)
        col, row = np.rint(curve[index] / shaping.CELL).astype(int)
        is_in_play: bool = 0 <= row < playable.shape[0] and 0 <= col < playable.shape[1] and bool(playable[row, col])
        if not is_in_play:
            continue
        tangent: np.ndarray = curve[index + 1] - curve[index]
        across: np.ndarray = np.array((-tangent[1], tangent[0])) / float(np.linalg.norm(tangent))
        widths_world.append(sum(measure_channel_lip_distances_world(
            heights_world, curve[index], across, RIVER_WIDTH_STRIP_WORLD, paths.reach_of(path.recipe))))
    if not widths_world:
        return {}
    return {f"p{percentile}": round(float(np.percentile(widths_world, percentile)))
            for percentile in RIVER_WIDTH_PERCENTILES}


def _read_crossing_bridge(context: AgentContext, is_river: bool) -> BridgeMeasurement:
    """The bridge a River's crossing_points are narrowed for (find_widest_accepted_bridge); AgentToolError on any
    other recipe or when no bridge model is measurable."""
    if not is_river:
        raise AgentToolError("crossing_points narrow a River's banks for a bridge; pass them with recipe River only")
    bridge: BridgeMeasurement | None = find_widest_accepted_bridge(context)
    if bridge is None:
        raise AgentToolError("crossing_points need a bridge to narrow the banks for, and no catalogue bridge is "
                             "measurable here (list_bridges); carve the River without them")
    return bridge


@dataclass(frozen=True)
class RecordedRiverCrossing:
    """A crossing carve_path narrowed a River for: place_bridge's bank points, the ramp feet it would grade there
    (plan_bridge_ramps on the carved ground, default ramp length) and the approach width, so ponds sunk before the
    bridge keep off it."""
    start: tuple[float, float]
    end: tuple[float, float]
    feet: tuple[tuple[float, float], tuple[float, float]]
    approach_width_world: float


def _record_river_crossings(document: MapDocument, path: paths.StoredPath, fit: CrossingFit,
                            bridge: BridgeMeasurement) -> None:
    """Add fit's crossings to the map's recorded River crossings under path's name, inside carve_path's undo step so
    undo forgets them with the River."""
    ground_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    approach_width_world: float = (cast(float, bridge.deck_width_world_units)
                                   + BRIDGE_SHOULDER_COUNT * DEFAULT_BRIDGE_SHOULDER_WORLD)
    extra: dict[str, str] = dict(document.sidecar.extra)
    stored: list[dict[str, Any]] = json.loads(extra.get(RIVER_CROSSINGS_SIDECAR_KEY, "[]"))
    for crossing, lips_world in zip(fit.crossings, fit.lips_world):
        start, end = _locate_crossing_banks(crossing, lips_world)
        ramps: BridgeRamps = plan_bridge_ramps(ground_world, start, end, cast(float, bridge.deck_span_world_units),
                                               cast(float, bridge.deck_width_world_units),
                                               DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD)
        stored.append({"path": path.name, "start": start.tolist(), "end": end.tolist(),
                       "feet": [foot.tolist() for foot in ramps.feet], "approach_width_world": approach_width_world})
    extra[RIVER_CROSSINGS_SIDECAR_KEY] = json.dumps(stored)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="River crossing records")


def read_recorded_river_crossings(document: MapDocument) -> tuple[RecordedRiverCrossing, ...]:
    """The crossings carve_path recorded for Rivers still stored on the map; a deleted River's crossings are gone."""
    stored: list[dict[str, Any]] = json.loads(dict(document.sidecar.extra).get(RIVER_CROSSINGS_SIDECAR_KEY, "[]"))
    path_names: set[str] = {path.name for path in document.sidecar.paths}
    return tuple(RecordedRiverCrossing(tuple(item["start"]), tuple(item["end"]),
                                       (tuple(item["feet"][0]), tuple(item["feet"][1])), item["approach_width_world"])
                 for item in stored if item["path"] in path_names)


def _is_river_bridged(document: MapDocument, path: paths.StoredPath) -> bool:
    """Whether a recorded bridge deck's middle stands within the River's reach of its course."""
    curve: np.ndarray = paths.curve_of(path.points)[0]
    reach_world: float = paths.reach_of(path.recipe)
    return any(float(np.hypot(*(curve - np.asarray(crossing.deck.midpoint)).T).min()) <= reach_world
               for crossing in bridge_decks.find_recorded_crossings(document))


def _find_river_water_window(document: MapDocument, path: paths.StoredPath, plan: PathPlan,
                             full_heights: np.ndarray, table_world: float) -> np.ndarray:
    """The cells of the carve's window (a mask over plan.rows, plan.cols) a wet River codes Water: ground under its
    table joined to the water inside the path's reach, off every recorded bridge causeway, protected vertices and
    vertices edited since the path's last apply.

    The River rule codes only the ribbon of the track apply_path lays at the bed width, and an earlier run narrowed the
    bed under water the declared width wide, so an earlier forest test left 492 cells under its table Clear or Steep: vehicles
    drove through the river's margins."""
    window_heights_world: np.ndarray = (full_heights[plan.rows, plan.cols].astype(np.float64)
                                        * document.height_scale)
    wet: np.ndarray = window_heights_world < table_world
    labels: np.ndarray
    labels, _count = relief_raster.label_components(wet)
    reach: np.ndarray = census.rasterize_path_reach(document, [path])[plan.rows, plan.cols]
    joined: np.ndarray = wet & np.isin(labels, np.unique(labels[wet & reach]))
    held: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for deck in bridge_decks.find_recorded_decks(document):
        held |= find_causeway_region(document, deck)
    if document.protected is not None:
        held |= document.protected
    held.flat[plan.kept.get("passability", np.zeros(0, dtype=np.intp))] = True
    return joined & ~held[plan.rows, plan.cols]


def _read_draped_stream(context: AgentContext,
                        points: tuple[tuple[float, float], ...]) -> draped_streams.LearnedStream | None:
    """The learned stream look when the River's bent course spans more ground than a level bed holds; None keeps the
    level bed (every River whose ground stays within it, Endor's among them, carves as before). Without game data
    there is no ribbon to learn, so the level bed and its flood warning stand."""
    from .tools_water import read_learned_pond_depth_world  # deferred: tools_water imports this module

    course_ground_world: np.ndarray = draped_streams.measure_course_ground_world(context.document, points)[0]
    if not draped_streams.is_course_beyond_level_bed(course_ground_world, read_learned_pond_depth_world(context)):
        return None
    return draped_streams.read_learned_stream(context)


def _lay_draped_stream_waterfalls(document: MapDocument, path: paths.StoredPath, heights_before: np.ndarray,
                                  learned_stream: draped_streams.LearnedStream
                                  ) -> list[draped_streams.RecordedWaterfallSite]:
    """Waterfall tracks where the stream's course fell a tier on the ground before the carve; their sites, recorded."""
    course_ground_world: np.ndarray
    along_world: np.ndarray
    course_ground_world, along_world = draped_streams.measure_course_ground_world(document, path.points,
                                                                                  heights_before)
    sites: list[draped_streams.FallSite] = draped_streams.find_fall_sites(course_ground_world, along_world,
                                                                          learned_stream.tier_levels_world)
    return draped_streams.lay_and_record_waterfalls(document, path, sites, learned_stream.waterfalls)


def _describe_draped_stream(document: MapDocument, learned_stream: draped_streams.LearnedStream,
                            waterfalls: list[draped_streams.RecordedWaterfallSite]) -> dict[str, object]:
    """The draped stream's ribbon as laid (measured like the reference's) beside the learned one, and its waterfalls."""
    river_tracks: list[water_profile.RibbonTrack] = draped_streams.read_ribbon_tracks(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    laid: water_profile.RibbonProfile | None = water_profile.measure_ribbon_profile(
        river_tracks[-1:], heights_world, document.passability)
    assert laid is not None, "carve_path laid the draped stream's ribbon last of the river tracks"
    return {"ribbon_source": learned_stream.source, "ribbon": _describe_ribbon(laid),
            "learned_ribbon": _describe_ribbon(learned_stream.ribbon), "waterfalls": waterfalls,
            "waterfalls_unlaid": ("no learned waterfall track" if not learned_stream.waterfalls else None)}


def _describe_ribbon(ribbon: water_profile.RibbonProfile) -> dict[str, object]:
    offset_names: list[str] = [f"at_{offset:g}" for offset in water_profile.RIBBON_SWALE_OFFSETS_WORLD]
    return {"width_world_units": [round(width) for width in ribbon.width_world],
            "swale_depths_world_units": dict(zip(offset_names,
                                                 (round(depth, 1) for depth in ribbon.swale_depths_world))),
            "clear_share": round(ribbon.clear_share, 2), "lift_world_units": round(ribbon.lift_world, 1)}


def carve_path(context: AgentContext, arguments: CarvePathArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    presets: dict[str, paths.Recipe] = {name.casefold(): recipe for name, recipe in AGENT_PATH_PRESETS.items()}
    name: str = arguments["recipe"].casefold()
    if name not in presets:
        raise AgentToolError(f"Unknown path recipe {arguments['recipe']!r}; choose {', '.join(AGENT_PATH_PRESETS)}")
    preset: paths.Recipe = presets[name]
    if preset.texture and "texture_slot" not in arguments:
        slots: str = ", ".join(f"{slot}: {texture}" for slot, texture in enumerate(document.layer_names or ()) if texture)
        raise AgentToolError(f"Choose texture_slot for {arguments['recipe']}; available slots: {slots or 'none'}")
    if preset is FORD_RECIPE and "carve_depth" in arguments:
        raise AgentToolError("Ford raises its bed to the line between its two end shoulders; it takes no carve_depth")
    if preset.kind == "Cliff" and "carve_depth" in arguments:
        # an earlier run desert passed carve_depth expecting a canyon; the raised strip a later River cut left a thin fin.
        raise AgentToolError(
            f"Cliff raises a {preset.height:g}-unit step whose {preset.top_width:g}-unit top lies left of the path's "
            "direction; it carves nothing and takes no carve_depth. For a canyon carve River (a dry bed on arid "
            "planets) or Path carve with width and carve_depth")
    river_texture: str | None = _read_river_track_texture(document) if preset.track == "River track" else None
    if preset.track == "River track" and river_texture is None:
        preset = replace(preset, track="None", passability="Off")
    ribbon_style: draped_streams.RibbonStyle | None = (_choose_river_track_style(context, river_texture)
                                                       if river_texture is not None else None)
    defaults: OrganicPathDefaults = PATH_ORGANIC_DEFAULTS[name]
    recipe: paths.OrganicRecipe = _build_carve_recipe(document, arguments, preset, defaults)
    points: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in arguments["points"])
    is_river: bool = name == "river"
    is_planned_river: bool = is_river and arguments.get("use_planned_river_course", False)
    # Synthetic meanders can push a terrain-routed course back onto the scarp.
    meander_ratio: float = 0.0 if is_planned_river else arguments.get("meander", defaults.meander_ratio)
    # Urban rivers are canals, straight like Mandalore's; elsewhere a River takes the planet reference's bends.
    is_natural_river: bool = is_river and _read_planet_family(document) != landmarks.FAMILY_URBAN
    is_bending_river: bool = is_natural_river and bool(meander_ratio)
    crossing_points: list[list[float]] = arguments.get("crossing_points", [])
    crossing_bridge: BridgeMeasurement | None = None
    if crossing_points:
        crossing_bridge = _read_crossing_bridge(context, is_river)
    # A bending river's drawn polyline is not its course, so the generic straight-lane check would judge the wrong line.
    straight_warnings: list[str] = []
    if is_planned_river:
        straight_warnings = path_shape_warnings(document, np.asarray(points), recipe.width)
    elif not is_bending_river:
        straight_warnings = _warn_or_refuse_straight_path(document, np.asarray(points), recipe.width)
    warnings: list[str] = list(straight_warnings)
    added_excursion_world: float = 0.0
    if is_bending_river:
        pins: tuple[np.ndarray, ...] = _list_river_course_pins(points, crossing_points, paths.reach_of(recipe))
        course: RiverCourse = _bend_river_course(document, points, recipe, meander_ratio,
                                                 _read_learned_river_excursion_ratio(context), pins)
        points, added_excursion_world = course.points, course.added_excursion_world
    elif meander_ratio:
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = terrain_noise.meander_curve(points, recipe.width, meander_ratio, recipe.seed)
        points = tuple(map(tuple, curve))
    # A River whose course spans more ground than a level bed holds is draped: a swale on dry ground under its ribbon,
    # as shipped streams ride above the table. It never touches the table and needs no bridges.
    learned_stream: draped_streams.LearnedStream | None = None
    if is_river and river_texture is not None:
        learned_stream = _read_draped_stream(context, points)
    is_draped: bool = learned_stream is not None
    is_level_wet_river: bool = is_river and river_texture is not None and not is_draped
    if learned_stream is not None:
        points = draped_streams.end_in_standing_water(document, draped_streams.orient_downstream(document, points))
        recipe = draped_streams.build_swale_recipe(recipe, learned_stream.ribbon)
        if crossing_bridge is not None:
            crossing_bridge = None
            warnings.append("This River is draped over dry ground and coded by slope, so units cross it anywhere: "
                            "its crossing_points are kept on its course but need no bridges.")
    # A River with a ribbon holds water: its table and level bed come from the water layer. Dry beds keep the carve.
    river_water: RiverWater | None = None
    if is_level_wet_river:
        # deferred: tools_water imports this module
        from .tools_water import (list_river_water_warnings, plan_river_water, read_learned_pond_depth_world,
                                  set_river_water_table)

        pond_depth_world: float = read_learned_pond_depth_world(context)
        river_water = plan_river_water(document, pond_depth_world, arguments.get("carve_depth"),
                                      course_points=points if is_planned_river else None)
        warnings.extend(list_river_water_warnings(river_water))
        warnings.extend(_list_shallow_river_warnings(river_water, pond_depth_world))
        level_bed: LevelBed = _level_river_bed(document, points, recipe, river_water.bed_world)
        points, recipe = level_bed.points, level_bed.recipe
    # A River reports the heaps its corridor levels and the relief evenness before and after.
    heaps_before: np.ndarray | None = _find_playable_heaps(document) if is_river else None
    evenness_before_ratio: float | None = census.measure_relief_evenness_ratio(document) if is_river else None
    river_reference: RiverReference | None = _read_river_reference(context) if is_river else None
    river_bank: RiverBank | None = None
    massif_bank: MassifBank | None = None
    declared_width_world: float = recipe.width
    is_banked_river_cut: bool = is_river and recipe.carve > 0 and not is_draped
    if is_banked_river_cut:
        assert heaps_before is not None and river_reference is not None, "a River reads both before its carve"
        limit: WallLimit = _choose_river_wall_limit(document, river_water is not None)
        massif_bank = _plan_massif_bank(heaps_before, limit, river_reference.shore_slope_degrees, river_water)
        if river_water is not None:
            wet_bed: WetBed = _narrow_wet_bed(recipe, massif_bank)
            recipe = wet_bed.recipe
            warnings.extend(wet_bed.warnings)
        river_bank = _fit_river_bank(document, mint_path_names(document, 1)[0], points, recipe, limit, massif_bank)
        recipe = river_bank.recipe
        warnings.extend(river_bank.warnings)
    points = _extend_ends_past_map_edge(points, document.heights.shape, paths.reach_of(recipe))
    if river_water is not None:
        # The extension moved the end points, and the level grade starts at the ground under the first.
        extended_bed: LevelBed = _level_river_bed(document, points, recipe, river_water.bed_world)
        points, recipe = extended_bed.points, extended_bed.recipe
    if is_draped:
        draped_streams.refuse_stranded_stream(document, points)
    if preset is FORD_RECIPE:
        from .tools_canyon import refuse_canyon_ford  # deferred: tools_canyon imports tools_terrain

        refuse_canyon_ford(document, points, recipe.width)
    path: paths.StoredPath = paths.StoredPath(mint_path_names(document, 1)[0], points, recipe)
    stored_course: water_profile.ChannelCourse | None = (
        regularity.measure_stored_channel_course(np.asarray(path.points), document.heights.shape)
        if is_natural_river else None)
    if stored_course is not None:
        warnings.extend(_straight_river_warnings(stored_course))
    before_heights: np.ndarray = document.heights.copy()
    from . import playability  # deferred: playability imports river_crossings, which imports tools_terrain

    approaches_before: dict[int, playability.BaseApproach] = (
        playability.read_team_approaches(document, context.provider) if is_river else {})
    rim_rise_before_world: float | None = census.measure_limited_rim_rise_world_units(document)

    laid_waterfalls: list[draped_streams.RecordedWaterfallSite] = []
    # A wet River's table is written after its ribbon is styled, so the ribbon reads the planned one.
    ribbon_table_world: float | None = (river_water.table_world if river_water is not None
                                        else reference.read_water_level_world(document))

    def style_track_record_slot_then_check_cancelled() -> None:
        # Inside apply_path's undo group, so the styled track, the river's table and the recorded slot are part of the
        # same undo step.
        if learned_stream is not None:
            assert ribbon_style is not None, "only a River with a ribbon drapes"
            _style_new_river_track(document, ribbon_style, declared_width_world, ribbon_table_world,
                                   draped_streams.build_ribbon_drape(document, recipe, learned_stream.ribbon))
            laid_waterfalls.extend(_lay_draped_stream_waterfalls(document, path, before_heights, learned_stream))
        elif ribbon_style is not None:
            # The ribbon covers the water, which stands the declared width wide over a narrower bed.
            _style_new_river_track(document, ribbon_style, declared_width_world, ribbon_table_world)
        if river_water is not None:
            set_river_water_table(document, river_water)
        if name in ROUTE_PATH_PRESET_NAMES and recipe.texture_slot is not None:
            record_carved_trail_slot(document, recipe.texture_slot, label="Agent: Carve path")
        # The carved heights are already written here, so the recorded ramp feet read the River's own banks.
        if crossing_fit is not None:
            assert crossing_bridge is not None, "a crossing fit is made for its bridge"
            _record_river_crossings(document, path, crossing_fit, crossing_bridge)
        if context.check_cancelled is not None:
            context.check_cancelled()

    cut_plan: PathPlan = document.plan_path(path, index=None)
    plan: PathPlan = cut_plan
    if massif_bank is not None:
        plan = _narrow_bank_at_massifs(document, plan, path, massif_bank)
    if is_draped:
        plan = draped_streams.keep_swale_out_of_water(document, plan)
    crossing_fit: CrossingFit | None = None
    if crossing_bridge is not None:
        assert heaps_before is not None, "crossing_points are refused on any recipe but River"
        crossing_fit = _fit_crossing_banks(document, cut_plan, plan, path, crossing_points, crossing_bridge,
                                           heaps_before)
        plan = crossing_fit.plan
    if document.passability is not None:
        full_heights: np.ndarray = document.heights.copy()
        full_heights[plan.rows, plan.cols] = plan.final["heights"]
        full_passability: np.ndarray = document.passability.copy()
        # Recipe Water and Impassable codes survive the slope reset.
        full_passability[plan.rows, plan.cols] = plan.final["passability"]
        if river_water is not None:
            window_water: np.ndarray = _find_river_water_window(document, path, plan, full_heights,
                                                                river_water.table_world)
            full_passability[plan.rows, plan.cols][window_water] = paths.WATER
        slope_codes: np.ndarray = slope_rule.reset_region(full_passability, full_heights, plan.rows, plan.cols)
        changed_rows: np.ndarray
        changed_cols: np.ndarray
        changed_rows, changed_cols = np.nonzero(slope_codes != document.passability[plan.rows, plan.cols])
        slope_indices: np.ndarray = ((changed_rows + plan.rows.start) * document.width
                                      + changed_cols + plan.cols.start)
        plan = replace(plan, final={**plan.final, "passability": slope_codes},
                       touched=np.union1d(plan.touched, slope_indices).astype(np.intp))
    result: Any = document.apply_path(plan, label="Agent: Carve path",
                                      before_commit=style_track_record_slot_then_check_cancelled)
    # GC layer retries may replay a deterministic course after undoing the carve.
    if straight_warnings and not is_planned_river:
        _record_straight_path_warning(document, np.asarray(arguments["points"]), recipe.width)
    warnings.extend(_cliff_texture_warnings(document, before_heights != document.heights))
    if is_river:
        approaches_after: dict[int, playability.BaseApproach] = playability.read_team_approaches(document,
                                                                                                  context.provider)
        if _is_river_bridged(document, path):
            warnings.extend(playability.describe_approach_changes(approaches_before, approaches_after))
        else:
            warnings.extend(playability.describe_unbridged_river_approaches(approaches_before, approaches_after))
    warnings.extend(census.list_rim_rise_warnings(document, rim_rise_before_world, "carve_path"))
    outcome: dict[str, object] = {"changed": result.changed, "path": path.name}
    if is_river:
        assert heaps_before is not None and river_reference is not None, "a River reads both before its carve"
        levelled_hectares: float = _measure_levelled_heap_hectares(heaps_before, document)
        evenness_after_ratio: float | None = census.measure_relief_evenness_ratio(document)
        warnings.extend(_list_river_evenness_warnings(evenness_before_ratio, evenness_after_ratio, levelled_hectares,
                                                       river_reference.evenness_band))
        outcome["heap_levelled_hectares"] = round(levelled_hectares, HEAP_HECTARE_DECIMALS)
        outcome["relief_evenness_before"] = (round(evenness_before_ratio, EVENNESS_RATIO_DECIMALS)
                                             if evenness_before_ratio is not None else None)
        outcome["relief_evenness_after"] = (round(evenness_after_ratio, EVENNESS_RATIO_DECIMALS)
                                            if evenness_after_ratio is not None else None)
        outcome["lip_width_world_units"] = _measure_river_lip_widths_world(document, path)
    if crossing_fit is not None:
        assert crossing_bridge is not None, "a crossing fit is made for its bridge"
        crossing_warnings: list[str]
        outcome["crossings"], crossing_warnings = _describe_crossings(crossing_fit, crossing_bridge)
        warnings.extend(crossing_warnings)
    if stored_course is not None:
        outcome["course"] = regularity.describe_channel_course(stored_course)
    if added_excursion_world:
        outcome["river_bend_world_units"] = round(added_excursion_world, 1)
    if river_water is not None:
        from .tools_water import measure_river_wet_width_world  # deferred: tools_water imports this module

        outcome["water_table_world"] = river_water.table_world
        outcome["bed_world"] = round(river_water.bed_world, 1)
        outcome["wet_width_world_units"] = round(measure_river_wet_width_world(document, path))
        outcome["bed_width_world_units"] = round(recipe.width)
    if learned_stream is not None:
        outcome["draped"] = _describe_draped_stream(document, learned_stream, laid_waterfalls)
    if river_bank is not None:
        outcome["bank_world_units"] = round(river_bank.recipe.bank, 1)
        outcome["wall_slope_degrees"] = round(river_bank.wall_slope_degrees, 1)
    if result.track is not None:
        outcome["track"] = result.track
    if ribbon_style is not None:
        outcome["ribbon_style"] = {"texture": ribbon_style.texture, "source": ribbon_style.source}
    # Shipped arid and volcanic maps have dry beds: no ribbon and no water passability.
    is_dry_bed: bool = name == "river" and river_texture is None
    if is_dry_bed:
        outcome["dry_bed"] = True
    if warnings:
        outcome["warnings"] = warnings
    return ToolResult(f"Carved path: {result.changed} changes", outcome)


def _read_bridge_dimensions(
    context: AgentContext, choice: TemplateChoice, measurements: dict[str, placement_tools.ModelExtent | str],
) -> placement_tools.ModelExtent:
    type_name: str = choice.name.upper()
    if type_name not in measurements:
        if context.game is None:
            measurements[type_name] = f"Bridge {choice.name}: game data is unavailable for model measurement"
        else:
            try:
                measurements[type_name] = placement_tools.measure_model_extent(
                    context.game.data, context.game.catalogue, type_name)
            except ValueError as exc:
                measurements[type_name] = f"Bridge {exc}"
    measurement: placement_tools.ModelExtent | str = measurements[type_name]
    if isinstance(measurement, str):
        raise AgentToolError(measurement)
    return measurement


@dataclass(frozen=True)
class BridgeMeasurement:
    type: str
    family: str | None
    usable_span_world_units: float | None
    deck_width_world_units: float | None
    deck_span_world_units: float | None
    measurement_error: str | None = None
    # Why place_bridge refuses this type as a crossing (an arch, a hole in the deck, a blocking obstacle); None when
    # units can walk its deck.
    walk_refusal: str | None = None


def _measure_deck_walk_height(
    context: AgentContext, choice: TemplateChoice, dimensions: placement_tools.ModelExtent,
) -> float:
    """The deck's walk height above the pivot in world units: the highest drawn surface along the span centre line
    between the bearings. AgentToolError when units cannot walk the deck."""
    assert context.game is not None, "bridge dimensions are measured from game data first"
    name: str = choice.name.upper()
    try:
        is_obstacle: bool = placement_tools.is_land_obstacle(context.game.catalogue, name)
    except (KeyError, ValueError) as error:
        raise AgentToolError(f"Bridge {choice.name}: cannot read its behaviors ({error})") from error
    if is_obstacle:
        raise AgentToolError(f"Bridge {choice.name} is a LAND_OBSTACLE: its footprint blocks ground units, so it "
                             "cannot carry a crossing.")
    half_usable_world: float = (max(dimensions.size_x_world, dimensions.size_y_world)
                                - BRIDGE_BEARING_OVERLAP_WORLD) * HALF_RATIO
    along_world: np.ndarray = np.linspace(-half_usable_world, half_usable_world, BRIDGE_DECK_SAMPLE_COUNT)
    is_long_x: bool = dimensions.size_x_world >= dimensions.size_y_world
    points: np.ndarray = np.tile((dimensions.centre_x_world, dimensions.centre_y_world), (len(along_world), 1))
    points[:, 0 if is_long_x else 1] += along_world
    try:
        surface_world: np.ndarray = placement_tools.measure_top_surface(
            context.game.data, context.game.catalogue, name, points)
    except ValueError as error:
        raise AgentToolError(f"Bridge {error}") from error
    hole_count: int = int(np.count_nonzero(np.isnan(surface_world)))
    if hole_count:
        raise AgentToolError(f"Bridge {choice.name} draws no deck over {hole_count} of {len(surface_world)} points along "
                             "its span centre line; units would walk the ground beneath it.")
    rise_world: float = float(surface_world.max() - surface_world.min())
    if rise_world > BRIDGE_DECK_MAX_GAP_WORLD:
        raise AgentToolError(
            f"Bridge {choice.name}'s top surface rises {rise_world:.0f} world units along its span (an arch, not a "
            f"flat deck). Units walk the ground, which place_bridge grades flat under a deck, so they would pass up "
            f"to {rise_world:.0f} world units beneath it, hidden. Pick a type list_bridges reports with no "
            "walk_refusal.")
    return float(surface_world.max())


def _make_deck_shape(dimensions: placement_tools.ModelExtent, walk_height_world: float) -> bridge_decks.DeckShape:
    span_world: float = max(dimensions.size_x_world, dimensions.size_y_world)
    return bridge_decks.DeckShape(walk_height_world, span_world, span_world - BRIDGE_BEARING_OVERLAP_WORLD,
                                  min(dimensions.size_x_world, dimensions.size_y_world), dimensions.centre_x_world,
                                  dimensions.centre_y_world, dimensions.size_x_world >= dimensions.size_y_world)


def measure_bridge_deck_shape(context: AgentContext, type_name: str) -> bridge_decks.DeckShape:
    """The deck shape of a bridge type place_bridge did not record (hand-placed, or placed before deck records).
    AgentToolError when its model cannot be measured or units cannot walk it."""
    choice: TemplateChoice = TemplateChoice(type_name, "xml")
    dimensions: placement_tools.ModelExtent = _read_bridge_dimensions(context, choice, {})
    return _make_deck_shape(dimensions, _measure_deck_walk_height(context, choice, dimensions))


def _bridge_family(name: str) -> str | None:
    tokens: list[str] = name.upper().split("_")
    bridge_index: int | None = next((index for index, token in enumerate(tokens) if "BRIDGE" in token), None)
    # A name that starts with BRIDGE has no family token before it.
    if not bridge_index:
        return None
    family: str = tokens[bridge_index - 1]
    if family in NON_FAMILY_BRIDGE_TOKENS:
        return None
    # Theed is Naboo's city family in the stock catalogue.
    return "NABOO" if family == "THEED" else family


def _measure_bridge_catalogue(
    context: AgentContext, measurements: dict[str, placement_tools.ModelExtent | str],
) -> list[BridgeMeasurement]:
    choices: dict[str, TemplateChoice] = {choice.name.upper(): choice for choice in context.provider.choices()
                                        if "BRIDGE" in choice.name.upper()}
    if context.game is not None:
        choices.update({name.upper(): TemplateChoice(name, "xml") for name in context.game.catalogue.definitions
                        if "BRIDGE" in name.upper()})
    bridges: list[BridgeMeasurement] = []
    for name, choice in sorted(choices.items()):
        try:
            extent: placement_tools.ModelExtent = _read_bridge_dimensions(context, choice, measurements)
        except AgentToolError as error:
            bridges.append(BridgeMeasurement(name, _bridge_family(name), None, None, None, str(error)))
            continue
        walk_refusal: str | None = None
        try:
            # Only its refusal matters to the catalogue.
            _measure_deck_walk_height(context, choice, extent)
        except AgentToolError as error:
            walk_refusal = str(error)
        span_world: float = max(extent.size_x_world, extent.size_y_world)
        bridges.append(BridgeMeasurement(name, _bridge_family(name), max(0.0, span_world - BRIDGE_BEARING_OVERLAP_WORLD),
                                         min(extent.size_x_world, extent.size_y_world), span_world,
                                         walk_refusal=walk_refusal))
    return bridges


def list_bridges(context: AgentContext, arguments: ListBridgesArguments) -> ToolResult:
    bridges: list[BridgeMeasurement] = _measure_bridge_catalogue(context, {})
    return ToolResult(f"{len(bridges)} bridge catalogue types; world units, visual bounds minus bearing overlap; "
                      "place_bridge refuses a type with a walk_refusal",
                      {"bridges": [asdict(bridge) for bridge in bridges],
                       "bearing_overlap_world_units": BRIDGE_BEARING_OVERLAP_WORLD,
                       "map_planet": fields.read_value(context.document, "map.planet_name")})


def _is_walkable_measurement(bridge: BridgeMeasurement) -> bool:
    return bridge.usable_span_world_units is not None and bridge.walk_refusal is None


def _collect_bridge_family_warnings(context: AgentContext, choice: TemplateChoice) -> list[str]:
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "").upper()
    family: str | None = _bridge_family(choice.name)
    if not planet or family is None or family == planet:
        return []
    return [f"Bridge family {family} differs from map planet {planet}."]


def measure_bridge_reach_world(deck_span_world: float) -> float:
    """The widest channel a deck crosses, lip to lip: the deck and an abutment pad at each end."""
    return deck_span_world + BRIDGE_PAD_COUNT * BRIDGE_BEARING_OVERLAP_WORLD


def measure_lip_search_world(deck_span_world: float) -> float:
    """How far from a crossing's midpoint its lips are looked for: one default ramp past the pad's end, so a refusal
    can still say how far a too-wide channel overreaches."""
    return deck_span_world * HALF_RATIO + BRIDGE_BEARING_OVERLAP_WORLD + DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD


def _find_widest_bridge(bridges: list[BridgeMeasurement]) -> BridgeMeasurement | None:
    walkable: list[BridgeMeasurement] = [bridge for bridge in bridges if _is_walkable_measurement(bridge)]
    return max(walkable, key=lambda bridge: cast(float, bridge.deck_span_world_units), default=None)


def _find_widest_family_bridge(bridges: list[BridgeMeasurement], family: str | None) -> BridgeMeasurement | None:
    """The widest walkable bridge of ``family`` (None: the generic bridges with no family)."""
    return _find_widest_bridge([bridge for bridge in bridges if bridge.family == family])


def find_widest_accepted_bridge(context: AgentContext) -> BridgeMeasurement | None:
    """The widest bridge place_bridge accepts on this map: the planet family's widest, else the widest walkable
    catalogue bridge; None when no bridge model is measurable."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    return _find_widest_accepted(_measure_bridge_catalogue(context, {}), planet)


def _find_widest_accepted(bridges: list[BridgeMeasurement], planet: str) -> BridgeMeasurement | None:
    """The planet family's widest walkable bridge, else the widest walkable catalogue bridge, from an already
    measured catalogue (find_widest_accepted_bridge measures it first)."""
    planet_bridge: BridgeMeasurement | None = _find_widest_family_bridge(bridges, planet.upper()) if planet else None
    return planet_bridge or _find_widest_bridge(bridges)


def _measure_wall_lip_world(along_world: np.ndarray, medians_world: np.ndarray, max_grade_ratio: float) -> float:
    """Where the first wall walking outward (median rising faster than ``max_grade_ratio``) passes
    BRIDGE_LIP_WALL_RISE_RATIO of its rise from foot to top; 0 with no such wall. A rise past that wall is the ramp's
    to climb, so a hillside beyond a bank does not count."""
    is_wall: np.ndarray = np.diff(medians_world) / shaping.CELL > max_grade_ratio
    if not is_wall.any():
        return 0.0
    foot: int = int(is_wall.argmax())
    is_past_wall: np.ndarray = ~is_wall[foot:]
    top: int = foot + (int(is_past_wall.argmax()) if is_past_wall.any() else len(is_past_wall))
    lip_height_world: float = (medians_world[foot]
                               + (medians_world[top] - medians_world[foot]) * BRIDGE_LIP_WALL_RISE_RATIO)
    # The wall rises step by step from foot to top, so its heights are increasing as np.interp needs.
    return float(np.interp(lip_height_world, medians_world[foot:top + 1], along_world[foot:top + 1]))


def measure_channel_lip_distances_world(ground_world: np.ndarray, midpoint: np.ndarray, direction: np.ndarray,
                                        deck_width_world: float, reach_world: float) -> tuple[float, float]:
    """How far each channel lip (_measure_wall_lip_world, on cross-section medians the deck's width across) lies from
    the crossing's midpoint, back along ``direction`` and then along it."""
    max_grade_ratio: float = math.tan(math.radians(slope_map.threshold_degrees()))
    across: np.ndarray = np.array((-direction[1], direction[0]))
    half_width_world: float = deck_width_world * HALF_RATIO
    across_world: np.ndarray = np.arange(-half_width_world, half_width_world + shaping.CELL, shaping.CELL)
    along_world: np.ndarray = np.arange(0.0, reach_world + shaping.CELL, shaping.CELL)
    lips_world: list[float] = []
    for outward in (-direction, direction):
        points: np.ndarray = midpoint + along_world[:, None, None] * outward + across_world[None, :, None] * across
        medians_world: np.ndarray = np.median(sample_heights(ground_world, points[..., 0], points[..., 1]), axis=1)
        lips_world.append(_measure_wall_lip_world(along_world, medians_world, max_grade_ratio))
    return lips_world[0], lips_world[1]


def _refuse_channel_wider_than_bridge(context: AgentContext, choice: TemplateChoice, deck_span_world: float,
                                      midpoint: np.ndarray, lips_world: tuple[float, float],
                                      bridges: list[BridgeMeasurement]) -> None:
    """AgentToolError when the channel's lips lie farther apart than the deck and its pads reach, or than the widest
    bridge of the map planet's family reaches (a planet keeps its own bridges where they are wide enough). The
    caller's bank points only set the midpoint and heading: the deck seats on lips measured out to its pads (an earlier run
    desert: banks 230 apart were refused against a usable span of 229.34 although the deck fitted)."""
    lip_span_world: float = sum(lips_world)
    reach_world: float = measure_bridge_reach_world(deck_span_world)
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "").upper()
    planet_bridge: BridgeMeasurement | None = _find_widest_family_bridge(bridges, planet) if planet else None
    planet_reach_world: float = (math.inf if planet_bridge is None
                                 else measure_bridge_reach_world(cast(float, planet_bridge.deck_span_world_units)))
    allowed_world: float = min(reach_world, planet_reach_world)
    if lip_span_world <= allowed_world:
        return
    # The hint names the widest bridge of the planet's family, or else of the chosen type's own family.
    hint_family: str | None = planet or _bridge_family(choice.name)
    hint_bridge: BridgeMeasurement | None = _find_widest_family_bridge(bridges, hint_family)
    family_hint: str = ("" if hint_bridge is None else
                        f"Widest {hint_family or 'generic'}-family bridge: {hint_bridge.type}, reaching "
                        f"{measure_bridge_reach_world(cast(float, hint_bridge.deck_span_world_units)):g}. ")
    # A Ford's bed stands over the water table, and the river-bed guard refuses dry ground marked Water, so only a dry
    # channel can take one.
    remedy: str = (f"Carve the River again with crossing_points here, which narrows it to {allowed_world:g} between its "
                   "lips there" if is_wet_crossing(context.document, midpoint)
                   else f"Carve the river or canyon no wider than {allowed_world:g} world units between its lips, or use a "
                   "ford")
    raise AgentToolError(
        f"The channel is {lip_span_world:.0f} world units between its lips ({lips_world[0]:.0f} and {lips_world[1]:.0f} "
        f"from the midpoint); {choice.name} reaches {reach_world:g} (deck {deck_span_world:g} plus a "
        f"{BRIDGE_BEARING_OVERLAP_WORLD:g} pad each end). {family_hint}{remedy}.")


def is_wet_crossing(document: MapDocument, midpoint: np.ndarray) -> bool:
    """Whether the ground at a crossing's midpoint lies under the water table."""
    level_world: float | None = reference.read_water_level_world(document)
    ground_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return level_world is not None and sample_height(ground_world, *midpoint) < level_world


def _grade_bridge_approach(
    context: AgentContext, bank: np.ndarray, pad_end: np.ndarray, outward: np.ndarray,
    approach_width_world: float, approach_length_world: float, abutment_height_world: float,
    ground_world: np.ndarray,
) -> None:
    document: MapDocument = context.document
    normal: np.ndarray = np.array((-outward[1], outward[0]))
    half_width: np.ndarray = normal * approach_width_world * HALF_RATIO
    pad_polygon: tuple[tuple[float, float], ...] = tuple(
        tuple(point) for point in (bank - half_width, pad_end - half_width,
                                   pad_end + half_width, bank + half_width))
    pad: shaping.Window | None = shaping.plateau_window(
        shaping.PlateauSpec(pad_polygon, abutment_height_world, BRIDGE_APPROACH_FALLOFF_WORLD, "both"),
        document.heights.shape)
    if pad is not None:
        # Plateau borders must not fill the river or canyon between the supplied banks.
        rows: np.ndarray
        cols: np.ndarray
        rows, cols = np.indices(pad.weight.shape)
        along: np.ndarray = (
            ((cols + pad.cols.start) * shaping.CELL - bank[0]) * outward[0]
            + ((rows + pad.rows.start) * shaping.CELL - bank[1]) * outward[1])
        pad = replace(pad, weight=np.where(along >= 0, pad.weight, 0).astype(np.float32))
    ramp_start: np.ndarray = pad_end
    ramp_end: np.ndarray = ramp_start + outward * approach_length_world
    ramp_spec: shaping.RampSpec = shaping.RampSpec(
        tuple(ramp_start), tuple(ramp_end), approach_width_world, BRIDGE_APPROACH_FALLOFF_WORLD,
        "s-curve", abutment_height_world, sample_height(ground_world, *ramp_end))
    _apply_window(document, pad, "Bridge abutment")
    _apply_window(document, shaping.ramp_window(ramp_spec, document.heights.shape), "Bridge approach")


def measure_bank_lip_height_world(ground_world: np.ndarray, bank: np.ndarray, pad_end: np.ndarray,
                                  outward: np.ndarray, deck_width_world: float) -> float:
    """The bank's lip height: the highest of the median heights across the deck width, sampled every cell from the
    caller's bank point out to the abutment pad's end, so outside the channel. The caller's points alone seated decks
    in beds: an earlier desert test at -34 in a trench 32 below the bank, an earlier desert test at -96."""
    across: np.ndarray = np.array((-outward[1], outward[0]))
    half_width_world: float = deck_width_world * HALF_RATIO
    across_world: np.ndarray = np.arange(-half_width_world, half_width_world + shaping.CELL, shaping.CELL)
    along_world: np.ndarray = np.arange(0.0, float(np.linalg.norm(pad_end - bank)) + shaping.CELL, shaping.CELL)
    points: np.ndarray = (bank + along_world[:, None, None] * outward + across_world[None, :, None] * across)
    heights_world: np.ndarray = sample_heights(ground_world, points[..., 0], points[..., 1])
    return float(np.median(heights_world, axis=1).max())


def measure_bank_lips_world(ground_world: np.ndarray, banks: tuple[tuple[np.ndarray, np.ndarray], ...],
                            pad_ends: list[np.ndarray], deck_width_world: float) -> list[float]:
    """Each bank's lip height (measure_bank_lip_height_world), banks as (bank point, outward direction) pairs."""
    return [measure_bank_lip_height_world(ground_world, bank, pad_end, outward, deck_width_world)
            for (bank, outward), pad_end in zip(banks, pad_ends)]


def refuse_deck_under_water(document: MapDocument, ground_world: np.ndarray,
                            banks: tuple[tuple[np.ndarray, np.ndarray], ...], pad_ends: list[np.ndarray],
                            deck_width_world: float, deck_surface_world: float) -> None:
    """AgentToolError when the deck surface would sit under the water table, naming the nearest stretch along the
    channel (square to the crossing, either way) where both bank lips hold a deck over it. Rivers have no level of
    their own: a River track's water is the map's water table."""
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None or deck_surface_world >= level_world:
        return
    outward: np.ndarray = banks[1][1]
    along_channel: np.ndarray = np.array((-outward[1], outward[0]))
    steps: int = int(BRIDGE_DRY_STRETCH_SEARCH_WORLD // BRIDGE_DRY_STRETCH_STEP_WORLD)
    for offset_world in (sign * step * BRIDGE_DRY_STRETCH_STEP_WORLD for step in range(1, steps + 1)
                         for sign in (1, -1)):
        shift: np.ndarray = along_channel * offset_world
        shifted_banks: tuple[tuple[np.ndarray, np.ndarray], ...] = tuple(
            (bank + shift, bank_outward) for bank, bank_outward in banks)
        lips_world: list[float] = measure_bank_lips_world(ground_world, shifted_banks,
                                                          [pad_end + shift for pad_end in pad_ends], deck_width_world)
        if min(lips_world) + BRIDGE_DECK_LIFT_WORLD >= level_world:
            raise AgentToolError(
                f"The deck would sit at {deck_surface_world:.1f}, under the water table at {level_world:.1f}. The "
                f"nearest stretch whose banks clear it lies {abs(offset_world):g} world units along the channel: "
                f"start {[round(value) for value in shifted_banks[0][0]]}, "
                f"end {[round(value) for value in shifted_banks[1][0]]}")
    raise AgentToolError(
        f"The deck would sit at {deck_surface_world:.1f}, under the water table at {level_world:.1f}, and no stretch "
        f"within {BRIDGE_DRY_STRETCH_SEARCH_WORLD:g} world units along the channel has banks that clear it; bridge "
        "where the banks stand above the water")


def fit_bridge_ramp_length_world(ground_world: np.ndarray, ramp_start: np.ndarray, outward: np.ndarray,
                                 abutment_height_world: float, requested_length_world: float) -> float:
    """The requested ramp length, or longer where the s-curve's steepest grade (S_CURVE_PEAK_GRADE_RATIO times its
    mean) would pass the climb limit minus BRIDGE_RAMP_CLIMB_MARGIN_DEGREES. a 160-unit ramp down to bank
    ground 35.6 lower climbed 16.9 degrees and closed the north crossing."""
    max_grade_ratio: float = math.tan(math.radians(slope_map.threshold_degrees() - BRIDGE_RAMP_CLIMB_MARGIN_DEGREES))
    length_world: float = requested_length_world
    for _ in range(BRIDGE_RAMP_FIT_ROUNDS):
        foot: np.ndarray = ramp_start + outward * length_world
        rise_world: float = abs(abutment_height_world - sample_height(ground_world, *foot))
        needed_world: float = S_CURVE_PEAK_GRADE_RATIO * rise_world / max_grade_ratio
        if needed_world <= length_world:
            break
        length_world = needed_world
    return length_world


def refuse_closed_bridge_crossing(document: MapDocument, feet: tuple[np.ndarray, np.ndarray],
                                  corridor_width_world: float) -> None:
    """AgentToolError, naming the steepest cell of the cut vehicles cannot cross, when no vehicle-crossable way joins
    the two ramp feet inside the corridor between them (both ramps and the causeway, the deck's width across). The
    tool's undo step then rolls the grading back."""
    along: np.ndarray = feet[1] - feet[0]
    length_world: float = float(np.linalg.norm(along))
    along /= length_world
    half_across: np.ndarray = np.array((-along[1], along[0])) * corridor_width_world * HALF_RATIO
    polygon: tuple[tuple[float, float], ...] = tuple(
        tuple(point) for point in (feet[0] - half_across, feet[1] - half_across,
                                   feet[1] + half_across, feet[0] + half_across))
    window: shaping.Window | None = shaping.polygon_window(polygon, document.heights.shape)
    assert window is not None, "a corridor through a deck the map holds covers map vertices"
    corridor: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    corridor[window.rows, window.cols] = window.weight > 0
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(corridor.shape)
    along_world: np.ndarray = ((cols * shaping.CELL - feet[0][0]) * along[0]
                               + (rows * shaping.CELL - feet[0][1]) * along[1])
    first_foot: np.ndarray = corridor & (along_world <= BRIDGE_RAMP_FOOT_DEPTH_WORLD)
    second_foot: np.ndarray = corridor & (along_world >= length_world - BRIDGE_RAMP_FOOT_DEPTH_WORLD)
    if not first_foot.any() or not second_foot.any():
        raise AgentToolError("A bridge ramp runs off the map; bridge farther from the edge or pass a shorter "
                             "approach_length")
    crossable: np.ndarray = corridor & reference.find_crossable_mask(document, BRIDGE_CROSSING_CLASS)
    labels: np.ndarray
    labels, _ = relief_raster.label_components(crossable)
    joined: set[int] = set(np.unique(labels[first_foot])) & set(np.unique(labels[second_foot])) - {0}
    if joined:
        return
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    # Any cut that parts the feet crosses the centre line, while the causeway's own side skirt falls off at the
    # corridor's edges.
    across_world: np.ndarray = ((cols * shaping.CELL - feet[0][0]) * -along[1]
                                + (rows * shaping.CELL - feet[0][1]) * along[0])
    blocked: np.ndarray = corridor & ~crossable
    on_centre_line: np.ndarray = blocked & (np.abs(across_world) <= shaping.CELL)
    named_cut: np.ndarray = on_centre_line if on_centre_line.any() else blocked
    blocked_slopes_degrees: np.ndarray = np.where(named_cut, slopes_degrees, -1.0)
    steepest_row, steepest_col = np.unravel_index(int(blocked_slopes_degrees.argmax()), corridor.shape)
    # A cell may be closed by its code (Water) rather than its slope, so the message names both.
    passability_code: int | None = (None if document.passability is None
                                    else int(document.passability[steepest_row, steepest_col]))
    raise AgentToolError(
        f"No vehicle way crosses the bridge between its ramp feet {list(map(round, feet[0]))} and "
        f"{list(map(round, feet[1]))}: the steepest cell of the cut vehicles cannot cross there is "
        f"{blocked_slopes_degrees[steepest_row, steepest_col]:.1f} degrees at "
        f"{[int(steepest_col) * round(shaping.CELL), int(steepest_row) * round(shaping.CELL)]}, passability code "
        f"{passability_code} (climb limit {slope_map.threshold_degrees():.2f}). Nothing was changed; bridge where the "
        "banks are lower or pass a longer approach_length")


def _grade_deck_causeway(document: MapDocument, midpoint: np.ndarray, direction: np.ndarray, deck_span_world: float,
                          deck_width_world: float, ground_height_world: float) -> None:
    """Grade the ground under the whole deck footprint to ``ground_height_world`` with Clear passability, falling
    off into the channel beside it, the way shipped bridges stand on terrain."""
    along: np.ndarray = direction * deck_span_world * HALF_RATIO
    across: np.ndarray = np.array((-direction[1], direction[0])) * deck_width_world * HALF_RATIO
    footprint: tuple[tuple[float, float], ...] = tuple(
        tuple(point) for point in (midpoint - along - across, midpoint + along - across,
                                   midpoint + along + across, midpoint - along + across))
    _apply_window(document, shaping.plateau_window(
        shaping.PlateauSpec(footprint, ground_height_world, BRIDGE_APPROACH_FALLOFF_WORLD, "both"),
        document.heights.shape), "Bridge causeway")
    footprint_window: shaping.Window | None = shaping.polygon_window(footprint, document.heights.shape)
    assert footprint_window is not None, "a deck footprint whose plateau covered map vertices covers some itself"
    try:
        brushes.fill_window(document, footprint_window, "passability", slope_rule.CLEAR, label="Bridge causeway")
    except brushes.BrushRefused as error:
        raise AgentToolError(f"Bridge causeway: {error}") from error


def _list_pond_ring_or_band_foot_warnings(document: MapDocument, feet: tuple[np.ndarray, np.ndarray]) -> list[str]:
    """A warning per ramp foot inside a recorded pond's keep-off ring or the planner's band round it, naming the pond:
    the planner opens the bridge's own strip but routes no road through the ring, and only the pond's own spur through
    the band, so no lane reaches the deck."""
    # tools_water imports this module, so it is imported here rather than at the top.
    from .tools_water import (ROUTE_POND_BAND_WORLD, ROUTE_POND_CLEARANCE_WORLD, measure_pond_distance_world,
                              read_recorded_ponds)
    ponds: tuple[RecordedPond, ...] = read_recorded_ponds(document)
    warnings: list[str] = []
    for foot in feet:
        distances_world: list[float] = [measure_pond_distance_world(pond, foot) for pond in ponds]
        if not distances_world or min(distances_world) > ROUTE_POND_BAND_WORLD:
            continue
        index: int = int(np.argmin(distances_world))
        where: str = ("keep-off ring, where no road is planned" if distances_world[index] <= ROUTE_POND_CLEARANCE_WORLD
                      else f"band (within {ROUTE_POND_BAND_WORLD:g} world units), which only the pond's own spur "
                           "enters")
        warnings.append(f"The ramp foot at {[round(value) for value in foot]} stands {distances_world[index]:.0f} "
                        f"world units from pond {index} (centre {[round(value) for value in ponds[index].centre_world]}), "
                        f"inside its {where}, so lanes cannot reach this bridge; undo and bridge farther from the "
                        "pond.")
    return warnings


def _build_vertex_disc_mask(shape: tuple[int, int], centre_world: tuple[float, float] | np.ndarray,
                         radius_world: float) -> np.ndarray:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    return np.hypot(cols * shaping.CELL - centre_world[0], rows * shaping.CELL - centre_world[1]) <= radius_world


def _list_cut_off_bank_warnings(context: AgentContext, ramp_feet: tuple[np.ndarray, np.ndarray]) -> list[str]:
    """A warning per ramp foot whose vehicle ground, every recorded deck closed, reaches no team base, naming where
    the seal toward a base no foot reaches is thinnest: the deck then leads only into a cul-de-sac. an earlier forest test deck 4
    passed the foot-to-foot check, but its east strip ended in a 24-unit step and no lane ever used it."""
    from . import tools_canyon  # deferred: tools_canyon imports this module
    bases_world: np.ndarray | None = tools_canyon.read_team_bases(context)
    # Before both bases stand there is no base to reach; plan_layout's unused-deck warning judges the deck later.
    if bases_world is None:
        return []
    document: MapDocument = context.document
    shape: tuple[int, int] = document.heights.shape
    decks: np.ndarray = np.zeros(shape, dtype=bool)
    for deck in bridge_decks.find_recorded_decks(document):
        decks |= find_causeway_region(document, deck)
    playable: np.ndarray = reference.build_playable_mask(document)
    crossable: np.ndarray = reference.find_crossable_mask(document, BRIDGE_CROSSING_CLASS) & playable & ~decks
    hubs: list[np.ndarray] = [_build_vertex_disc_mask(shape, base, layout_planner.BASE_HUB_RADIUS_WORLD)
                              for base in bases_world]
    labels: np.ndarray
    labels, _ = relief_raster.label_components(crossable | np.logical_or.reduce(hubs))
    base_labels: list[set[int]] = [set(labels[hub].tolist()) - {0} for hub in hubs]
    foot_labels: list[set[int]] = [
        set(labels[_build_vertex_disc_mask(shape, foot, BRIDGE_RAMP_FOOT_DEPTH_WORLD)].tolist()) - {0}
        for foot in ramp_feet]
    reached_bases: set[int] = {index for index, labels_of_base in enumerate(base_labels)
                               for labels_of_foot in foot_labels if labels_of_foot & labels_of_base}
    # The seal worth opening faces a base the other foot does not reach already; with both reached, any base.
    beyond_labels: set[int] = set()
    for index, labels_of_base in enumerate(base_labels):
        if index not in reached_bases:
            beyond_labels |= labels_of_base
    if not beyond_labels:
        beyond_labels = set().union(*base_labels)
    beyond: np.ndarray = np.isin(labels, list(beyond_labels))
    assert document.passability is not None, "place_bridge graded Clear passability under its deck"
    wall: np.ndarray = ~crossable & playable & ~decks & (document.passability != paths.WATER)
    warnings: list[str] = []
    for foot, labels_of_foot in zip(ramp_feet, foot_labels):
        if any(labels_of_foot & labels_of_base for labels_of_base in base_labels):
            continue
        seal: tuple[int, int] | None = layout_planner.find_seal_cell(wall, np.isin(labels, list(labels_of_foot)),
                                                                    beyond)
        where: str = ("" if seal is None else
                      f", sealed at {[seal[1] * round(shaping.CELL), seal[0] * round(shaping.CELL)]} (passability "
                      f"code {int(document.passability[seal])}, "
                      f"{slope_rule.slope_plane(document.heights)[seal]:.1f} degrees)")
        warnings.append(f"The ramp foot at {[round(value) for value in foot]} leads to vehicle ground that reaches no "
                        f"team base with the decks closed{where}: open that seal, or undo and bridge where the far "
                        "bank reaches the other base.")
    return warnings


def find_causeway_region(document: MapDocument, deck: bridge_decks.BridgeDeck) -> np.ndarray:
    """Vertices on the deck footprint or its causeway's falloff (BRIDGE_APPROACH_FALLOFF_WORLD) into the channel."""
    return (bridge_decks.measure_vertex_deck_distances_world(document.heights.shape, deck)
            <= BRIDGE_APPROACH_FALLOFF_WORLD)


def _check_ground_under_deck(document: MapDocument, deck: bridge_decks.BridgeDeck) -> None:
    """AgentToolError when units would walk beneath the deck: ground along its centre line more than
    BRIDGE_DECK_MAX_GAP_WORLD below the deck surface, or not Clear (a protect region kept the old terrain)."""
    # Ground over the deck is not checked here: the causeway was just graded to the deck surface minus the lift.
    ground: bridge_decks.DeckGround = bridge_decks.measure_deck_ground(document, deck)
    remedy: str = "Turn the protect region off there or bridge elsewhere."
    if ground.lowest_gap_world > BRIDGE_DECK_MAX_GAP_WORLD:
        raise AgentToolError(f"The ground under the deck stays up to {ground.lowest_gap_world:.0f} world units below "
                             f"it (a protect region kept it), so units would walk beneath the deck, hidden. {remedy}")
    if ground.blocked_point_count:
        raise AgentToolError(f"The ground under the deck is not Clear (a protect region kept its passability), so "
                             f"ground units cannot cross. {remedy}")


def _clear_dressing_off_deck_or_refuse(context: AgentContext, deck: bridge_decks.BridgeDeck) -> list[int]:
    """Delete the trees, rocks, ground cover and crates standing on the new deck or whose models reach over it, which
    would show through it;
    returns their ids. AgentToolError, before deleting anything, when another object's model reaches over the deck:
    sandbag cover, a pad or a structure is the agent's to move."""
    dressing_ids: set[int] = {placed.objectid for placed in context.document.objects
                              if placed.objectid != deck.object_id
                              and is_deck_dressing(context.provider.type_name(placed))
                              and bridge_decks.measure_deck_distance_world(deck, placed.position[:2]) == 0}
    blocking: list[deck_intrusions.DeckIntrusion] = []
    for intrusion in deck_intrusions.find_deck_intrusions(context, deck):
        if is_deck_dressing(intrusion.type_name):
            dressing_ids.add(intrusion.object_id)
        else:
            blocking.append(intrusion)
    if blocking:
        listed: str = "; ".join(f"{intrusion.type_name} {intrusion.object_id} at ({intrusion.position[0]:.0f}, "
                                f"{intrusion.position[1]:.0f}) rises {intrusion.height_above_deck_world:.0f} world units "
                                "over it" for intrusion in blocking)
        raise AgentToolError(f"The deck would show these objects through it: {listed}. Move or delete them, or bridge "
                             "elsewhere.")
    cleared_ids: list[int] = sorted(dressing_ids)
    if cleared_ids:
        context.document.delete_objects(cleared_ids)
    return cleared_ids


def _paint_bridge_approach(context: AgentContext, bank: np.ndarray, deck_end: np.ndarray, outward: np.ndarray,
                           approach_width_world: float, approach_length_world: float, slot: int) -> None:
    half_width: np.ndarray = np.array((-outward[1], outward[0])) * approach_width_world * HALF_RATIO
    ramp_end: np.ndarray = deck_end + outward * (BRIDGE_BEARING_OVERLAP_WORLD + approach_length_world)
    road_polygon: list[list[float]] = [
        point.tolist() for point in (bank - half_width, ramp_end - half_width,
                                     ramp_end + half_width, bank + half_width)]
    paint_texture(context, {"polygon": road_polygon, "slot": slot, "edge_roughness": 0.0})


def _release_raised_river_water(document: MapDocument, heights_before: np.ndarray) -> None:
    """Give the slope rule's code to Water vertices the bridge's pads and ramps raised over the water table (mutating
    the passability plane). A wet River codes its margins under the table Water, and a ramp landing
    there would otherwise leave dry ground marked Water; deleting the bridge puts the Water back with its ground."""
    level_world: float | None = reference.read_water_level_world(document)
    assert document.passability is not None, "place_bridge grades only maps with a passability plane"
    if level_world is None:
        return
    is_over_table: np.ndarray = document.heights.astype(np.float64) * document.height_scale > level_world
    is_water: np.ndarray = document.passability == paths.WATER
    is_raised: np.ndarray = document.heights > heights_before
    raised: np.ndarray = is_water & is_raised & is_over_table
    if not raised.any():
        return
    raised_rows: np.ndarray
    raised_cols: np.ndarray
    raised_rows, raised_cols = np.nonzero(raised)
    rows: slice = slice(int(raised_rows.min()), int(raised_rows.max()) + 1)
    cols: slice = slice(int(raised_cols.min()), int(raised_cols.max()) + 1)
    released: np.ndarray = document.passability.copy()
    released[raised] = slope_rule.CLEAR
    # Only the raised vertices take the rule: the causeway's own Clear fill stays as _grade_deck_causeway wrote it.
    window: np.ndarray = document.passability[rows, cols].copy()
    window[raised[rows, cols]] = slope_rule.reset_region(released, document.heights, rows, cols)[raised[rows, cols]]
    document._apply_plane("passability", rows, cols, window, label="Bridge approach")


@dataclass(frozen=True)
class BridgeRamps:
    """Where place_bridge seats a deck between two bank points and grades its ramps, read from the ground before it
    grades: each bank with its outward direction, the deck and abutment pad ends, the abutment height, each ramp's
    fitted length and its foot."""
    banks: tuple[tuple[np.ndarray, np.ndarray], ...]
    deck_ends: tuple[np.ndarray, ...]
    pad_ends: tuple[np.ndarray, ...]
    abutment_height_world: float
    lengths_world: tuple[float, ...]
    feet: tuple[np.ndarray, np.ndarray]


def plan_bridge_ramps(ground_world: np.ndarray, start: np.ndarray, end: np.ndarray, deck_span_world: float,
                      deck_width_world: float, requested_length_world: float,
                      abutment_height_world: float | None = None) -> BridgeRamps:
    """The deck, pads and ramps place_bridge lays between start and end on ground_world, each ramp lengthened past
    requested_length_world as fit_bridge_ramp_length_world needs; carve_path reads the same to record a crossing's
    ramp feet before it is bridged. The abutments stand at the higher bank lip unless ``abutment_height_world`` is
    given (a ford's bed under the water)."""
    direction: np.ndarray = (end - start) / float(np.linalg.norm(end - start))
    midpoint: np.ndarray = (start + end) * HALF_RATIO
    banks: tuple[tuple[np.ndarray, np.ndarray], ...] = ((start, -direction), (end, direction))
    deck_ends: tuple[np.ndarray, ...] = tuple(midpoint + outward * deck_span_world * HALF_RATIO for _, outward in banks)
    pad_ends: tuple[np.ndarray, ...] = tuple(deck_end + outward * BRIDGE_BEARING_OVERLAP_WORLD
                                             for deck_end, (_, outward) in zip(deck_ends, banks))
    if abutment_height_world is None:
        abutment_height_world = max(measure_bank_lips_world(ground_world, banks, list(pad_ends), deck_width_world))
    lengths_world: tuple[float, ...] = tuple(
        fit_bridge_ramp_length_world(ground_world, pad_end, outward, abutment_height_world, requested_length_world)
        for (_, outward), pad_end in zip(banks, pad_ends))
    feet: tuple[np.ndarray, np.ndarray] = (pad_ends[0] + banks[0][1] * lengths_world[0],
                                           pad_ends[1] + banks[1][1] * lengths_world[1])
    return BridgeRamps(banks, deck_ends, pad_ends, abutment_height_world, lengths_world, feet)


@dataclass(frozen=True)
class SteepFoot:
    """A ramp foot landing on ground steeper than the climb limit: the steepest vertex beyond it and that slope."""
    point_world: tuple[float, float]
    slope_degrees: float


@dataclass(frozen=True)
class SlidCrossing:
    """The bank points and ramps place_bridge grades after sliding a crossing along its channel this far."""
    start: np.ndarray
    end: np.ndarray
    ramps: BridgeRamps
    offset_world: float


def find_steep_ramp_foot(slopes_degrees: np.ndarray, ramps: BridgeRamps, lane_width_world: float) -> SteepFoot | None:
    """The first ramp foot whose ground, BRIDGE_RAMP_FOOT_DEPTH_WORLD on past it and the lane's width across, is
    steeper on average than the climb limit; None when both feet land walkable. The mean reads the ground the lane
    runs onto: one steep vertex in rough ground does not stop units, a pond rim's wall does."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(slopes_degrees.shape)
    for foot, (_, outward) in zip(ramps.feet, ramps.banks):
        offset_x_world: np.ndarray = cols * shaping.CELL - foot[0]
        offset_y_world: np.ndarray = rows * shaping.CELL - foot[1]
        along_world: np.ndarray = offset_x_world * outward[0] + offset_y_world * outward[1]
        across_world: np.ndarray = offset_y_world * outward[0] - offset_x_world * outward[1]
        strip: np.ndarray = ((along_world >= 0) & (along_world <= BRIDGE_RAMP_FOOT_DEPTH_WORLD)
                             & (np.abs(across_world) <= lane_width_world * HALF_RATIO))
        # A strip off the map is refuse_closed_bridge_crossing's to name.
        if not strip.any() or float(slopes_degrees[strip].mean()) <= slope_map.threshold_degrees():
            continue
        steepest: tuple[int, ...] = np.unravel_index(int(np.argmax(np.where(strip, slopes_degrees, -np.inf))),
                                                     slopes_degrees.shape)
        return SteepFoot((steepest[1] * shaping.CELL, steepest[0] * shaping.CELL),
                         float(slopes_degrees[steepest]))
    return None


def slide_crossing_to_walkable_feet(ground_world: np.ndarray, start: np.ndarray, end: np.ndarray,
                                    deck_span_world: float, deck_width_world: float,
                                    plan_ramps: Callable[[np.ndarray, np.ndarray], BridgeRamps]) -> SlidCrossing:
    """The crossing between start and end when both its fitted ramp feet land walkable (find_steep_ramp_foot), else
    the nearest one slid along the channel, in BRIDGE_DRY_STRETCH_STEP_WORLD steps up to
    CROSSING_FOOT_SLIDE_SEARCH_WORLD either way, whose feet land walkable and whose lips the deck still reaches.
    AgentToolError naming the steep point and its slope when none does."""
    slopes_degrees: np.ndarray = slope_rule.slope_plane_world(ground_world)
    ramps: BridgeRamps = plan_ramps(start, end)
    steep_foot: SteepFoot | None = find_steep_ramp_foot(slopes_degrees, ramps, deck_width_world)
    if steep_foot is None:
        return SlidCrossing(start, end, ramps, 0.0)
    direction: np.ndarray = (end - start) / float(np.linalg.norm(end - start))
    along_channel: np.ndarray = np.array((-direction[1], direction[0]))
    reach_world: float = measure_bridge_reach_world(deck_span_world)
    steps: int = int(CROSSING_FOOT_SLIDE_SEARCH_WORLD // BRIDGE_DRY_STRETCH_STEP_WORLD)
    for offset_world in (sign * step * BRIDGE_DRY_STRETCH_STEP_WORLD for step in range(1, steps + 1)
                         for sign in (1, -1)):
        shift: np.ndarray = along_channel * offset_world
        slid_ramps: BridgeRamps = plan_ramps(start + shift, end + shift)
        lips_world: tuple[float, float] = measure_channel_lip_distances_world(
            ground_world, (start + end) * HALF_RATIO + shift, direction, deck_width_world,
            measure_lip_search_world(deck_span_world))
        is_reached: bool = sum(lips_world) <= reach_world
        if is_reached and find_steep_ramp_foot(slopes_degrees, slid_ramps, deck_width_world) is None:
            return SlidCrossing(start + shift, end + shift, slid_ramps, offset_world)
    raise AgentToolError(
        f"A ramp foot lands on ground steeper than the climb limit ({slope_map.threshold_degrees():.2f} degrees): "
        f"{steep_foot.slope_degrees:.1f} degrees at {[round(value) for value in steep_foot.point_world]}, and no "
        f"stretch within {CROSSING_FOOT_SLIDE_SEARCH_WORLD:g} world units along the channel lands both feet on "
        "walkable ground. Nothing was changed; cross where the ground past both banks is walkable for a ramp's length")


def place_bridge(context: AgentContext, arguments: PlaceBridgeArguments) -> ToolResult:
    """Cross a channel between two bank points: a bridge prop on a graded causeway where the map planet's own maps
    place that bridge type (planet_crossings.choose_crossing), else a natural crossing with the same walkable ground."""
    require_land(context)
    evidence: planet_crossings.PlanetCrossingEvidence = planet_crossings.read_planet_crossing_evidence(context)
    requested: TemplateChoice | None = resolve_type(context, arguments["type"]) if "type" in arguments else None
    measurements: dict[str, placement_tools.ModelExtent | str] = {}
    bridges: list[BridgeMeasurement] = _measure_bridge_catalogue(context, measurements)
    walkable_spans_world: dict[str, float] = {bridge.type: cast(float, bridge.deck_span_world_units)
                                              for bridge in bridges if _is_walkable_measurement(bridge)}
    choice: planet_crossings.CrossingChoice = planet_crossings.choose_crossing(
        None if requested is None else requested.name, evidence.bridge_types, walkable_spans_world)
    if choice.bridge_type is None:
        return _place_natural_crossing(context, arguments, evidence, choice.off_planet_type, bridges)
    bridge_choice: TemplateChoice = requested if requested is not None else resolve_type(context, choice.bridge_type)
    # With the planet's own maps read, the bridge is one of its own types; the family warning is for planets without.
    warnings: list[str] = (_collect_bridge_family_warnings(context, bridge_choice) if evidence.bridge_types is None
                           else [])
    return _place_bridge_prop(context, arguments, bridge_choice, measurements, bridges, warnings)


def _read_crossing_banks(arguments: PlaceBridgeArguments) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The caller's start and end bank points, the unit direction from start to end and their midpoint."""
    start: np.ndarray = np.asarray(arguments["start"], dtype=np.float64)
    end: np.ndarray = np.asarray(arguments["end"], dtype=np.float64)
    bank_distance_world: float = float(np.linalg.norm(end - start))
    if bank_distance_world == 0:
        raise AgentToolError("Bridge banks must be distinct points")
    return start, end, (end - start) / bank_distance_world, (start + end) * HALF_RATIO


def _grade_crossing_ground(context: AgentContext, arguments: PlaceBridgeArguments, ramps: BridgeRamps,
                           midpoint: np.ndarray, direction: np.ndarray, deck_span_world: float, deck_width_world: float,
                           ground_world: np.ndarray) -> float:
    """Grade a crossing's causeway (Clear, at the ramps' abutment height), its abutment pads and ramps, paint the
    approaches with texture_slot when given, and give pads and ramps raised over the water table their slope code;
    returns the approach width."""
    document: MapDocument = context.document
    heights_before: np.ndarray = document.heights.copy()
    approach_width_world: float = deck_width_world + BRIDGE_SHOULDER_COUNT * arguments.get("shoulder", DEFAULT_BRIDGE_SHOULDER_WORLD)
    _grade_deck_causeway(document, midpoint, direction, deck_span_world, deck_width_world, ramps.abutment_height_world)
    for (bank, outward), deck_end, pad_end, approach_length_world in zip(ramps.banks, ramps.deck_ends, ramps.pad_ends,
                                                                         ramps.lengths_world):
        _grade_bridge_approach(context, bank, pad_end, outward, approach_width_world,
                              approach_length_world, ramps.abutment_height_world, ground_world)
        if "texture_slot" in arguments:
            _paint_bridge_approach(context, bank, deck_end, outward, approach_width_world,
                                   approach_length_world, arguments["texture_slot"])
    _release_raised_river_water(document, heights_before)
    return approach_width_world


def _place_bridge_prop(context: AgentContext, arguments: PlaceBridgeArguments, choice: TemplateChoice,
                       measurements: dict[str, placement_tools.ModelExtent | str], bridges: list[BridgeMeasurement],
                       warnings: list[str]) -> ToolResult:
    document: MapDocument = context.document
    dimensions: placement_tools.ModelExtent = _read_bridge_dimensions(context, choice, measurements)
    size_x_world: float = dimensions.size_x_world
    size_y_world: float = dimensions.size_y_world
    deck_span_world: float = max(size_x_world, size_y_world)
    deck_width_world: float = min(size_x_world, size_y_world)
    start: np.ndarray
    end: np.ndarray
    direction: np.ndarray
    midpoint: np.ndarray
    start, end, direction, midpoint = _read_crossing_banks(arguments)
    deck_walk_height_world: float = _measure_deck_walk_height(context, choice, dimensions)
    ground_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    approach_length_world: float = arguments.get("approach_length", DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD)
    slid: SlidCrossing = slide_crossing_to_walkable_feet(
        ground_world, start, end, deck_span_world, deck_width_world,
        lambda slid_start, slid_end: plan_bridge_ramps(ground_world, slid_start, slid_end, deck_span_world,
                                                       deck_width_world, approach_length_world))
    midpoint = (slid.start + slid.end) * HALF_RATIO
    ramps: BridgeRamps = slid.ramps
    lips_world: tuple[float, float] = measure_channel_lip_distances_world(
        ground_world, midpoint, direction, deck_width_world, measure_lip_search_world(deck_span_world))
    _refuse_channel_wider_than_bridge(context, choice, deck_span_world, midpoint, lips_world, bridges)
    heading_degrees: float = math.degrees(math.atan2(direction[1], direction[0]))
    # At heading 0 the renderer lays a model's x axis along world y (the same swap obstacle
    # footprints make), so a span along model x needs a quarter turn back.
    if size_x_world > size_y_world:
        heading_degrees -= QUARTER_TURN_DEGREES
    abutment_height_world: float = ramps.abutment_height_world
    refuse_deck_under_water(document, ground_world, ramps.banks, list(ramps.pad_ends), deck_width_world,
                            abutment_height_world + BRIDGE_DECK_LIFT_WORLD)
    assert document.passability is not None, "an editable land map the causeway grades has a passability plane"
    assert document.layers is not None, "an editable land map the approaches paint has a layers plane"
    heights_before: np.ndarray = document.heights.copy()
    passability_before: np.ndarray = document.passability.copy()
    layers_before: np.ndarray = document.layers.copy()
    approach_width_world: float = _grade_crossing_ground(context, arguments, ramps, midpoint, direction,
                                                         deck_span_world, deck_width_world, ground_world)
    approach_lengths_world: list[float] = list(ramps.lengths_world)
    ramp_feet: tuple[np.ndarray, np.ndarray] = ramps.feet
    heading_radians: float = math.radians(heading_degrees + QUARTER_TURN_DEGREES)
    cosine: float = math.cos(heading_radians)
    sine: float = math.sin(heading_radians)
    centre_offset: np.ndarray = np.array((
        cosine * dimensions.centre_x_world - sine * dimensions.centre_y_world,
        sine * dimensions.centre_x_world + cosine * dimensions.centre_y_world))
    pivot: np.ndarray = midpoint - centre_offset
    deck_surface_world: float = abutment_height_world + BRIDGE_DECK_LIFT_WORLD
    ids: list[int] = document.place_objects(context.provider, choice, [tuple(pivot)], heading=heading_degrees,
                                            z=deck_surface_world - deck_walk_height_world)
    shape: bridge_decks.DeckShape = _make_deck_shape(dimensions, deck_walk_height_world)
    placed: Any = document.object(ids[0])
    deck: bridge_decks.BridgeDeck = bridge_decks.locate_deck(ids[0], placed.position, placed.rotation[2], shape)
    _check_ground_under_deck(document, deck)
    # After the deck check, whose message names a protect region holding the channel, the likelier cause there.
    refuse_closed_bridge_crossing(document, ramp_feet, deck_width_world)
    # The record lets later tools keep the deck: the blockers edit guard refuses an edit that breaks it, apply_layout
    # holds its ground, and deleting the bridge puts back all the ground it graded and painted.
    approaches: bridge_decks.DeckApproaches = bridge_decks.DeckApproaches(
        approach_width_world, BRIDGE_BEARING_OVERLAP_WORLD, tuple(approach_lengths_world))
    causeway_bed: bridge_decks.CausewayBed = bridge_decks.measure_causeway_bed(
        heights_before, passability_before, document, find_causeway_region(document, deck))
    graded_ground: bridge_decks.GradedGround = bridge_decks.measure_graded_ground(
        heights_before, passability_before, layers_before, document)
    bridge_decks.record_bridge_deck(document, ids[0], placed.type_crc, shape, approaches, causeway_bed, graded_ground)
    cleared_ids: list[int] = _clear_dressing_off_deck_or_refuse(context, deck)
    warnings.extend(_list_pond_ring_or_band_foot_warnings(document, ramp_feet))
    warnings.extend(_list_cut_off_bank_warnings(context, ramp_feet))
    return ToolResult("Placed bridge on a causeway at its deck walk height, with graded bank approaches", {
        "crossing": bridge_decks.BRIDGE_CROSSING, "crossing_id": ids[0],
        "bridge_id": ids[0], "type": choice.name, "deck_span": round(deck_span_world), "deck_width": round(deck_width_world),
        "approach_width": round(approach_width_world),
        "approach_lengths": [round(length_world) for length_world in approach_lengths_world],
        "moved_along_channel": round(slid.offset_world),
        "abutment_heights": [round(abutment_height_world), round(abutment_height_world)],
        "deck_surface_height": round(deck_surface_world, 1),
        "cleared_dressing_ids": cleared_ids,
        "warnings": warnings}, warning=" ".join(warnings) or None)


def _choose_natural_template(bridges: list[BridgeMeasurement], off_planet_type: str | None,
                             planet: str) -> BridgeMeasurement:
    """The bridge whose deck sizes a natural crossing, so its walkable ground matches the causeway that bridge would
    stand on: the refused type when measurable, else the widest accepted bridge (the one carve_path narrows River
    crossings for). AgentToolError when no bridge model is measurable."""
    measured: list[BridgeMeasurement] = [bridge for bridge in bridges if bridge.deck_span_world_units is not None]
    refused: BridgeMeasurement | None = next(
        (bridge for bridge in measured if off_planet_type is not None and bridge.type == off_planet_type.upper()), None)
    template: BridgeMeasurement | None = refused or _find_widest_accepted(bridges, planet)
    if template is None:
        raise AgentToolError("No bridge model is measurable to size a natural crossing's ground; game data is needed")
    return template


def place_skeleton_crossing(
    context: AgentContext, start: tuple[float, float], end: tuple[float, float], *, is_ford: bool,
) -> int:
    """Grade a natural crossing sized by measured banks before campaign gameplay and dressing."""
    evidence: planet_crossings.PlanetCrossingEvidence = planet_crossings.read_planet_crossing_evidence(context)
    # Short adjoining banks can host separate fords. The ramp fitter still lengthens each approach for its rise.
    arguments: PlaceBridgeArguments = {"start": list(start), "end": list(end),
                                       "approach_length": BRIDGE_RAMP_FOOT_DEPTH_WORLD}
    with context.document.agent_step("Agent: Connect campaign sites"):
        result: ToolResult = _place_natural_crossing(
            context, arguments, evidence, None, [], site_is_ford=is_ford)
    return cast(int, result.data["crossing_id"])


def _place_natural_crossing(context: AgentContext, arguments: PlaceBridgeArguments,
                            evidence: planet_crossings.PlanetCrossingEvidence, off_planet_type: str | None,
                            bridges: list[BridgeMeasurement], *, site_is_ford: bool | None = None) -> ToolResult:
    """Grade a land bridge over a dry channel or a ford across a wet one, with the causeway, pads and ramps a bridge
    of the template's deck would stand on, and record it as a natural crossing. site_is_ford None sizes the crossing
    from a bridge template and reads wet or dry at the banks; True or False is a campaign site link of that kind."""
    document: MapDocument = context.document
    start: np.ndarray
    end: np.ndarray
    direction: np.ndarray
    midpoint: np.ndarray
    start, end, direction, midpoint = _read_crossing_banks(arguments)
    ground_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    if site_is_ford is None:
        template: BridgeMeasurement = _choose_natural_template(bridges, off_planet_type, evidence.planet)
        sized_like: str = template.type
        deck_span_world: float = cast(float, template.deck_span_world_units)
        deck_width_world: float = cast(float, template.deck_width_world_units)
    else:
        sized_like = "campaign site"
        deck_width_world = SKELETON_CROSSING_WIDTH_WORLD
        bank_span_world: float = math.dist(start, end)
        lips_world: tuple[float, float] = measure_channel_lip_distances_world(
            ground_world, midpoint, direction, deck_width_world, measure_lip_search_world(bank_span_world))
        # A symmetric deck must reach the farther lip even where one bank is wider than the other.
        deck_span_world = max(bank_span_world, max(lips_world) / HALF_RATIO) + shaping.CELL
    # Wet or dry is read at the caller's banks: the slide keeps to the same channel, and the ford's bed sets the
    # abutment height every slid plan is fitted to.
    is_ford: bool = is_wet_crossing(document, midpoint) if site_is_ford is None else site_is_ford
    kind: str = bridge_decks.FORD_CROSSING if is_ford else bridge_decks.LAND_BRIDGE_CROSSING
    ford_bed_world: float | None = None
    if is_ford:
        level_world: float | None = reference.read_water_level_world(document)
        assert level_world is not None, "a wet crossing lies under the water table"
        # Campaign placement excludes submerged ground from the entry component, so keep this lane at the table.
        ford_bed_world = (level_world - FORD_WATER_DEPTH_WORLD if site_is_ford is None else
                          math.ceil(level_world / document.height_scale) * document.height_scale)
    approach_length_world: float = arguments.get("approach_length", DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD)
    slid: SlidCrossing = slide_crossing_to_walkable_feet(
        ground_world, start, end, deck_span_world, deck_width_world,
        lambda slid_start, slid_end: plan_bridge_ramps(ground_world, slid_start, slid_end, deck_span_world,
                                                       deck_width_world, approach_length_world, ford_bed_world))
    midpoint = (slid.start + slid.end) * HALF_RATIO
    ramps: BridgeRamps = slid.ramps
    lips_world: tuple[float, float] = measure_channel_lip_distances_world(
        ground_world, midpoint, direction, deck_width_world, measure_lip_search_world(deck_span_world))
    _refuse_channel_wider_than_bridge(context, TemplateChoice(sized_like, "xml"), deck_span_world, midpoint,
                                      lips_world, bridges)
    assert document.passability is not None, "an editable land map the causeway grades has a passability plane"
    assert document.layers is not None, "an editable land map the approaches paint has a layers plane"
    heights_before: np.ndarray = document.heights.copy()
    passability_before: np.ndarray = document.passability.copy()
    layers_before: np.ndarray = document.layers.copy()
    approach_width_world: float = _grade_crossing_ground(context, arguments, ramps, midpoint, direction,
                                                         deck_span_world, deck_width_world, ground_world)
    # A natural crossing's walk surface is its graded ground: no deck lifts over it.
    deck: bridge_decks.BridgeDeck = bridge_decks.BridgeDeck(
        bridge_decks.allocate_natural_crossing_id(document), tuple(midpoint.tolist()), tuple(direction.tolist()),
        deck_span_world, deck_span_world - BRIDGE_BEARING_OVERLAP_WORLD, deck_width_world, ramps.abutment_height_world)
    if ford_bed_world is not None:
        _open_ford_lane(document, ramps.feet, deck_width_world, ford_bed_world)
    paint_note: str | None = None if is_ford else _paint_land_bridge(document, deck, evidence)
    _check_ground_under_deck(document, deck)
    refuse_closed_bridge_crossing(document, ramps.feet, deck_width_world)
    cleared_ids: list[int] = _clear_dressing_off_deck_or_refuse(context, deck)
    approaches: bridge_decks.DeckApproaches = bridge_decks.DeckApproaches(
        approach_width_world, BRIDGE_BEARING_OVERLAP_WORLD, ramps.lengths_world)
    causeway_bed: bridge_decks.CausewayBed = bridge_decks.measure_causeway_bed(
        heights_before, passability_before, document, find_causeway_region(document, deck))
    graded_ground: bridge_decks.GradedGround = bridge_decks.measure_graded_ground(
        heights_before, passability_before, layers_before, document)
    flank_rock_ids: tuple[int, ...] = () if is_ford else _dress_land_bridge_flanks(context, deck, graded_ground)
    bridge_decks.record_natural_crossing(document, deck, kind, approaches, causeway_bed, graded_ground, flank_rock_ids)
    warnings: list[str] = []
    if off_planet_type is not None:
        warnings.append(f"{off_planet_type.upper()} is not a bridge {evidence.planet}'s own maps place, and a crossing "
                        f"uses only the planet's own bridge types, so place_bridge built a natural {kind} instead; "
                        "nothing to fix (omit type to let place_bridge choose).")
    warnings.extend(_list_pond_ring_or_band_foot_warnings(document, ramps.feet))
    warnings.extend(_list_cut_off_bank_warnings(context, ramps.feet))
    description: str = "Graded a ford: the river bed raised to a shallow wading depth across the lane"
    if not is_ford:
        dressing: str = (f"{len(flank_rock_ids)} planet rocks at its flank feet" if flank_rock_ids
                         else "no planet rock fitted its flank feet")
        description = f"Graded a land bridge over the dry channel at bank level, {dressing}"
    outcome: dict[str, object] = {
        "crossing": kind, "crossing_id": deck.object_id, "bridge_id": None, "sized_like": sized_like,
        "deck_span": round(deck_span_world), "deck_width": round(deck_width_world),
        "approach_width": round(approach_width_world),
        "approach_lengths": [round(length_world) for length_world in ramps.lengths_world],
        "moved_along_channel": round(slid.offset_world),
        "crossing_height": round(ramps.abutment_height_world, 1),
        "flank_rock_ids": list(flank_rock_ids), "cleared_dressing_ids": cleared_ids, "warnings": warnings}
    if paint_note is not None:
        outcome["paint"] = paint_note
    return ToolResult(description, outcome, warning=" ".join(warnings) or None)


def _open_ford_lane(document: MapDocument, feet: tuple[np.ndarray, np.ndarray], lane_width_world: float,
                    ford_bed_world: float) -> None:
    """Give the slope rule's code to Water vertices on the ford's lane, foot to foot, that stand no deeper than its
    bed (mutating the passability plane): a wet River codes its margins under the table Water, and where they reach
    past the causeway onto a pad or ramp the lane stayed closed. Water off the
    lane, and deeper water on it, keeps its code."""
    assert document.passability is not None, "place_bridge grades only maps with a passability plane"
    along: np.ndarray = (feet[1] - feet[0]) / float(np.linalg.norm(feet[1] - feet[0]))
    half_across: np.ndarray = np.array((-along[1], along[0])) * lane_width_world * HALF_RATIO
    lane_polygon: tuple[tuple[float, float], ...] = tuple(
        tuple(point) for point in (feet[0] - half_across, feet[1] - half_across, feet[1] + half_across,
                                   feet[0] + half_across))
    window: shaping.Window | None = shaping.polygon_window(lane_polygon, document.heights.shape)
    assert window is not None, "a ford lane whose causeway was graded covers map vertices"
    on_lane: np.ndarray = window.weight > 0
    is_water: np.ndarray = document.passability[window.rows, window.cols] == paths.WATER
    # The bed is graded to the deck check's tolerance (BRIDGE_DECK_MAX_GAP_WORLD), so water that much under it is
    # still the ford's own bed; anything deeper is river the ford does not cross.
    is_wadeable: np.ndarray = (document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
                               >= ford_bed_world - BRIDGE_DECK_MAX_GAP_WORLD)
    opened: np.ndarray = on_lane & is_water & is_wadeable
    if not opened.any():
        return
    released: np.ndarray = document.passability.copy()
    released_lane: np.ndarray = released[window.rows, window.cols]
    released_lane[opened] = slope_rule.CLEAR
    lane_codes: np.ndarray = document.passability[window.rows, window.cols].copy()
    lane_codes[opened] = slope_rule.reset_region(released, document.heights, window.rows, window.cols)[opened]
    document._apply_plane("passability", window.rows, window.cols, lane_codes, label="Ford lane")


def _find_unlocked_texture_slot(document: MapDocument, texture: str | None) -> int | None:
    """The first unlocked slot holding ``texture``; None when none does (or no texture is named)."""
    if texture is None:
        return None
    for slot, name in enumerate(document.layer_names or ()):
        if name.casefold() == texture.casefold() and not fields.read_value(document, "terrain.layer_lock",
                                                                            {"slot": slot}):
            return slot
    return None


def _paint_land_bridge(document: MapDocument, deck: bridge_decks.BridgeDeck,
                       evidence: planet_crossings.PlanetCrossingEvidence) -> str | None:
    """Paint the land bridge's top in the reference's ground carrier and its flanks in its rock carrier, off
    protected ground; returns a note when a carrier is not loaded in a slot (paint_from_reference paints it later)."""
    assert document.layers is not None, "an editable land map the causeway graded has a layers plane"
    ground_slot: int | None = _find_unlocked_texture_slot(document, evidence.ground_texture)
    rock_slot: int | None = _find_unlocked_texture_slot(document, evidence.rock_texture)
    distances_world: np.ndarray = bridge_decks.measure_vertex_deck_distances_world(document.heights.shape, deck)
    unprotected: np.ndarray = (np.ones(distances_world.shape, dtype=bool) if document.protected is None
                               else ~document.protected)
    top: np.ndarray = (distances_world == 0) & unprotected
    # A flank is the causeway's falloff where it drops into the channel, not where it meets level bank.
    is_below_top: np.ndarray = (document.heights.astype(np.float64) * document.height_scale
                                < deck.surface_world - BRIDGE_DECK_MAX_GAP_WORLD)
    flanks: np.ndarray = ((distances_world > 0) & (distances_world <= BRIDGE_APPROACH_FALLOFF_WORLD) & unprotected
                          & is_below_top)
    layers: np.ndarray = document.layers.copy()
    if ground_slot is not None:
        layers[top] = ground_slot
    if rock_slot is not None:
        layers[flanks] = rock_slot
    changed_rows: np.ndarray
    changed_cols: np.ndarray
    changed_rows, changed_cols = np.nonzero(layers != document.layers)
    if changed_rows.size:
        rows: slice = slice(int(changed_rows.min()), int(changed_rows.max()) + 1)
        cols: slice = slice(int(changed_cols.min()), int(changed_cols.max()) + 1)
        document._apply_plane("layers", rows, cols, layers[rows, cols], label="Land bridge paint")
    if ground_slot is not None and rock_slot is not None:
        return None
    return (f"the {evidence.planet or 'planet'} reference's ground and rock carriers are not both loaded in unlocked "
            "slots, so paint_from_reference paints the land bridge")


def _dress_land_bridge_flanks(context: AgentContext, deck: bridge_decks.BridgeDeck,
                              graded_ground: bridge_decks.GradedGround) -> tuple[int, ...]:
    """Stand the planet's rock props at the foot of each flank, CANYON_DRESSING_SPACING_WORLD apart along the
    crossing (the wall-rock spacing canyons are dressed at), each far enough out that its model never reaches over the walk surface; returns their ids."""
    rocks: list[CanyonRock] = _measure_canyon_rocks(context)
    if not rocks:
        return ()
    document: MapDocument = context.document
    graded: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    graded.flat[np.asarray(graded_ground["indices"], dtype=np.intp)] = True
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    occupied: np.ndarray = np.asarray([placed.position[:2] for placed in document.objects],
                                      dtype=np.float64).reshape(-1, len(deck.midpoint))
    bounds: tuple[float, float, float, float] = document.placement_bounds()
    rng: np.random.Generator = np.random.default_rng(LAND_BRIDGE_ROCK_SEED - deck.object_id)
    direction: np.ndarray = np.asarray(deck.direction)
    normal: np.ndarray = np.array((-direction[1], direction[0]))
    positions: list[tuple[float, float]] = []
    chosen: list[TemplateChoice] = []
    headings: list[float] = []
    for along_world in np.arange((CANYON_DRESSING_SPACING_WORLD - deck.span_world) * HALF_RATIO,
                                 deck.span_world * HALF_RATIO, CANYON_DRESSING_SPACING_WORLD):
        for side in (-1, 1):
            rock: CanyonRock = rocks[int(rng.integers(len(rocks)))]
            across_world: float = deck.width_world * HALF_RATIO + max(BRIDGE_APPROACH_FALLOFF_WORLD, rock.radius_world)
            position: np.ndarray = np.asarray(deck.midpoint) + direction * along_world + normal * side * across_world
            if not _can_place_canyon_rock(position, rock.radius_world, bounds, graded, slopes_degrees, occupied,
                                          document.protected):
                continue
            positions.append((float(position[0]), float(position[1])))
            chosen.append(rock.choice)
            headings.append(float(rng.uniform(0, CANYON_DRESSING_FULL_TURN_DEGREES)))
    if not positions:
        return ()
    return tuple(document.place_objects(context.provider, chosen[0], positions, choices=chosen, headings=headings,
                                        label="Dress land bridge flanks"))


RELIEF_FALLOFF_SCHEMA: dict[str, Any] = {
    "type": "number", "minimum": 0,
    "description": f"Smooth border outside the polygon in world units; required with a polygon, at least "
                   f"{SCALE_FALLOFF_MIN_WORLD:g}, because a hard polygon edge leaves a straight terrain step. "
                   "Omit both polygon and falloff to edit the whole map."}


REPAINT_GROUND_SLOT_SCHEMA: dict[str, Any] = {
    "type": "integer", "minimum": 0,
    "description": "Ground texture slot painted, in the same undo step, over rock and cliff paint the smoothing leaves "
                   f"on ground under {STRANDED_SLOPE_PAINT_DEGREES:g} degrees (reported as stranded_rock_vertices); base "
                   "plates and stored road paint are kept. Sculpt: op smooth only."}


class ListBridgesArguments(TypedDict):
    """The list_bridges tool takes no arguments: its schema in register_terrain_tools declares none."""


class _PlaceBridgeArgumentsRequired(TypedDict):
    """The keys place_bridge's schema requires."""
    start: list[float]
    end: list[float]


class PlaceBridgeArguments(_PlaceBridgeArgumentsRequired, total=False):
    """The place_bridge tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    type: str
    approach_length: float
    shoulder: float
    texture_slot: int


class _SculptArgumentsRequired(TypedDict):
    """The keys sculpt's schema requires."""
    op: Literal["raise", "lower", "smooth", "flatten", "set", "noise"]
    centre: list[float]
    radius: float
    strength: float


class SculptArguments(_SculptArgumentsRequired, total=False):
    """The sculpt tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    target: float
    seed: int
    repaint_ground_slot: int


class _RampArgumentsRequired(TypedDict):
    """The keys ramp's schema requires."""
    start: list[float]
    end: list[float]
    width: float


class RampArguments(_RampArgumentsRequired, total=False):
    """The ramp tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    side_falloff: float


class _PlateauArgumentsRequired(TypedDict):
    """The keys plateau's schema requires."""
    polygon: list[list[float]]
    height: float
    falloff: float


class PlateauArguments(_PlateauArgumentsRequired, total=False):
    """The plateau tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    edge_roughness: float
    seed: int


class _ShapeLandformArgumentsRequired(TypedDict):
    """The keys shape_landform's schema requires."""
    kind: Literal["hills", "ridges", "dunes", "mesa", "basin", "canyon", "heap"]
    amplitude: float
    feature_scale: float
    edge_roughness: float
    seed: int


class ShapeLandformArguments(_ShapeLandformArgumentsRequired, total=False):
    """The shape_landform tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    polygon: list[list[float]]
    points: list[list[float]]
    width: float
    dress_walls: bool
    direction: float
    height: float


class TerraceArguments(TypedDict):
    """The terrace tool's arguments (schema in register_terrain_tools): all required."""
    polygon: list[list[float]]
    levels: list[float]
    step: float


class _OffsetHeightsArgumentsRequired(TypedDict):
    """The keys offset_heights's schema requires."""
    delta: float


class OffsetHeightsArguments(_OffsetHeightsArgumentsRequired, total=False):
    """The offset_heights tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    polygon: list[list[float]]
    falloff: float


class _ScaleHeightsArgumentsRequired(TypedDict):
    """The keys scale_heights's schema requires."""
    factor: float
    pivot_height: float


class ScaleHeightsArguments(_ScaleHeightsArgumentsRequired, total=False):
    """The scale_heights tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    polygon: list[list[float]]
    falloff: float


class _RoundHeightsArgumentsRequired(TypedDict):
    """The keys round_heights's schema requires."""
    step: float


class RoundHeightsArguments(_RoundHeightsArgumentsRequired, total=False):
    """The round_heights tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    polygon: list[list[float]]


class SmoothReliefArguments(TypedDict, total=False):
    """The smooth_relief tool's arguments (schema in register_terrain_tools): all optional."""
    polygon: list[list[float]]
    feature_scale: float
    blend: float
    falloff: float
    repaint_ground_slot: int
    keep_heaps: bool


class _ErodeArgumentsRequired(TypedDict):
    """The keys erode's schema requires."""
    preset: Literal["light", "thermal", "hydraulic"]
    iterations: int


class ErodeArguments(_ErodeArgumentsRequired, total=False):
    """The erode tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    polygon: list[list[float]]


class _ImportHeightMapArgumentsRequired(TypedDict):
    """The keys import_height_map's schema requires."""
    path: str
    scale: float


class ImportHeightMapArguments(_ImportHeightMapArgumentsRequired, total=False):
    """The import_height_map tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    polygon: list[list[float]]


class ProtectRegionArguments(TypedDict):
    """The protect_region tool's arguments (schema in register_terrain_tools): all required."""
    polygon: list[list[float]]
    on: bool


class _CarvePathArgumentsRequired(TypedDict):
    """The keys carve_path's schema requires."""
    points: list[list[float]]
    recipe: Literal["Road", "Dirt road", "River", "Path carve", "Cliff", "Ford"]


class CarvePathArguments(_CarvePathArgumentsRequired, total=False):
    """The carve_path tool's optional arguments, over the required base (schema in register_terrain_tools)."""
    texture_slot: int
    width: float
    texture_width: float
    carve_depth: float
    meander: float
    use_planned_river_course: bool
    width_variation: float
    seed: int
    crossing_points: list[list[float]]


def register_terrain_tools() -> None:
    register(ToolSpec("list_bridges", "List bridges",
                      "List every bridge catalogue type, planet family and measured usable span/deck width before sizing a river.",
                      {"type": "object", "properties": {}, "additionalProperties": False}, False, list_bridges))
    specs: tuple[tuple[str, str, dict[str, Any], list[str], Any], ...] = (
        ("place_bridge", "Place bridge", {
         "start": POINT, "end": POINT,
         "type": {"type": "string", "description": "Optional catalogue bridge type with readable visual model bounds; longer horizontal axis is the deck span. A bridge prop is placed only when the map planet's own shipped maps place that type; otherwise (and with no type, when the planet places no walkable bridge) place_bridge grades a natural crossing of the same walkable size: a land bridge over a dry channel or a ford across a wet river. The result's crossing names which was built."},
         "approach_length": {**POSITIVE_WORLD, "description": f"Shortest ramp length in world units; default {DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD:g}. Each ramp is lengthened to keep its climb {BRIDGE_RAMP_CLIMB_MARGIN_DEGREES:g} degrees under the climb limit, and the tool refuses when vehicles still cannot cross."},
         "shoulder": {"type": "number", "minimum": 0, "description": f"Extra width each side in world units; default {DEFAULT_BRIDGE_SHOULDER_WORLD:g}."},
         "texture_slot": {"type": "integer", "minimum": 0, "description": "Optional assigned, unlocked road texture slot."}},
         ["start", "end"], place_bridge),
        ("sculpt", "Sculpt", {"op": {"enum": ["raise", "lower", "smooth", "flatten", "set", "noise"]},
         "centre": POINT, "radius": POSITIVE_WORLD,
         "strength": {"type": "number", "minimum": 0, "description": "World height for raise/lower/noise; blend ratio 0..1 for smooth/flatten/set."},
         "target": {"type": "number", "description": "Target height in world units."}, "seed": {"type": "integer"},
         "repaint_ground_slot": REPAINT_GROUND_SLOT_SCHEMA},
         ["op", "centre", "radius", "strength"], sculpt),
        ("ramp", "Ramp", {"start": POINT, "end": POINT, "width": POSITIVE_WORLD,
         "side_falloff": {"type": "number", "minimum": 0, "description": f"Smooth border each side in world units; default {RAMP_SIDE_FALLOFF_RATIO:g} x width. 0 leaves two hard parallel edges (built settings only). A ramp longer than {RAMP_WARNING_LENGTH_SIDE_RATIO:.0%} of the map side warns once per session and is refused after that; cross canyons with carve_path recipe Ford."}},
         ["start", "end", "width"], ramp),
        ("plateau", PLATEAU_TITLE, {"polygon": POLYGON, "height": {"type": "number", "description": "Height in world units."},
         "falloff": {"type": "number", "minimum": 0, "description": f"Border width in world units; natural edges vary by up to +/-{terrain_noise.PLATEAU_FALLOFF_VARIATION_RATIO:g} of this width over {terrain_noise.PLATEAU_FALLOFF_FEATURE_SCALE_WORLD:g} world units. edge_roughness 0 keeps exact constant falloff."},
         "edge_roughness": NATURAL_RATIO_SCHEMA, "seed": {"type": "integer"}},
         ["polygon", "height", "falloff"], plateau),
        ("shape_landform", "Shape landform", {
         "polygon": {**POLYGON, "description": "Outer limit; landforms develop inside it and fade to unchanged terrain before its boundary."}, "points": {"type": "array", "minItems": MIN_POLYLINE_POINTS, "items": POINT},
         "width": POSITIVE_WORLD,
         "dress_walls": {"type": "boolean", "description": "Canyon only: dress steep walls with measured planet-family rocks; default true. Reports dressed wall length in world units."},
         "kind": {"type": "string", "enum": ["hills", "ridges", "dunes", "mesa", "basin", "canyon", HEAP_KIND],
                  "description": "heap: one heap of the planet reference's relief spanning the polygon along and "
                                 "across its long axis, outlined as a massif (no straight side) and rising over the "
                                 "learned flank width to a rounded crest amplitude high, with the learned rock lumps; "
                                 "feature_scale and edge_roughness do not apply to it. plan_layout suggests heaps for "
                                 "choke flanks."},
         "amplitude": {"type": "number", "minimum": 0, "description": "Maximum height change in world units."},
         "feature_scale": POSITIVE_WORLD,
         "edge_roughness": NATURAL_RATIO_SCHEMA,
         "seed": {"type": "integer"},
         "direction": {"type": "number", "description": "Ridge axis, or dunes wind direction in degrees from +x toward +y; dune crests run perpendicular to wind, with a gentle windward face and steep lee; default zero."},
         "height": {"type": "number", "description": "Optional absolute mesa/basin height in world units, bounded by amplitude; otherwise relative relief."}},
         ["kind", "amplitude", "feature_scale", "edge_roughness", "seed"], shape_landform),
        ("terrace", "Terrace", {"polygon": POLYGON, "levels": {"type": "array", "minItems": 1,
         "items": {"type": "number"}, "description": "Strictly increasing heights of successive terrace levels in world units; step extends the end levels."},
         "step": POSITIVE_WORLD}, ["polygon", "levels", "step"], terrace),
        ("offset_heights", "Offset heights", {"polygon": POLYGON,
         "delta": {"type": "number", "description": "Signed height offset in world units."},
         "falloff": RELIEF_FALLOFF_SCHEMA},
         ["delta"], offset_heights),
        ("scale_heights", "Scale heights", {"polygon": POLYGON,
         "factor": {"type": "number", "minimum": 0, "description": "Relief multiplier; zero flattens to pivot_height."},
         "pivot_height": {"type": "number", "description": "Height in world units held fixed by scaling."},
         "falloff": RELIEF_FALLOFF_SCHEMA},
         ["factor", "pivot_height"], scale_heights),
        ("round_heights", "Round heights", {"polygon": POLYGON, "step": POSITIVE_WORLD}, ["step"], round_heights),
        ("smooth_relief", "Smooth relief", {"polygon": POLYGON,
         "feature_scale": {"type": "number", "minimum": SMOOTH_RELIEF_MIN_FEATURE_SCALE_WORLD,
                           "maximum": SMOOTH_RELIEF_MAX_FEATURE_SCALE_WORLD,
                           "description": "Wavelength to remove in world units: folds, rills and bumps shorter than this "
                                          f"soften away while broader hills stay; default {SMOOTH_RELIEF_DEFAULT_FEATURE_SCALE_WORLD:g}."},
         "blend": {"type": "number", "minimum": 0, "maximum": 1,
                   "description": f"Ratio 0..1 of the way toward the smoothed surface; default {SMOOTH_RELIEF_DEFAULT_BLEND_RATIO:g}."},
         "falloff": RELIEF_FALLOFF_SCHEMA, "repaint_ground_slot": REPAINT_GROUND_SLOT_SCHEMA,
         "keep_heaps": {"type": "boolean",
                        "description": "Hold the heaps shape_reference_relief generated on this map, as plates and "
                                       "corridors are held. After shape_reference_relief a call covering more than "
                                       f"{SMOOTH_RELIEF_MAX_PLAYABLE_SHARE_AFTER_RELIEF_RATIO:.0%} of the playable area "
                                       "(the whole map, or a large polygon) is refused without it. Default false."}},
         [], smooth_relief),
        ("erode", "Erode", {"polygon": POLYGON, "preset": {"type": "string", "enum": list(EROSION_PRESETS)},
         "iterations": {"type": "integer", "minimum": 1, "maximum": erosion.RANGES["iterations"][erosion.HYDRAULIC][1]}},
         ["preset", "iterations"], erode),
        ("import_height_map", "Import height map", {"path": {"type": "string"}, "polygon": POLYGON,
         "scale": {"type": "number", "description": "Image sample range maps from zero to this height in world units; square R16 or PNG."}},
         ["path", "scale"], import_height_map),
        ("protect_region", "Protect region", {"polygon": POLYGON, "on": {"type": "boolean"}}, ["polygon", "on"], protect_region),
        ("carve_path", "Carve path", {"points": {"type": "array", "minItems": 2, "items": POINT},
         "recipe": {"type": "string", "enum": list(AGENT_PATH_PRESETS), "description": "Ford (agent-only) raises a textured bed from shoulder to shoulder across a canyon or river with no water passability. Cliff raises a fixed step beside the path, not a canyon, and takes no carve_depth. River gets the planet's river track (reported as track) or, on arid and volcanic planets, a dry bed. A wet River sets the water table with its first channel (reported as water_table_world) and levels its bed one learned pond depth under it; keep its default depth, since its carve_depth is the bed's depth under the floor datum and one needing a table more than a pond depth under the floor is refused."},
         "texture_slot": {"type": "integer", "minimum": 0, "description": "Map slot to paint; required for textured presets. Missing slot lists available textures."},
         **{key: {"type": "number", "minimum": paths.RANGES[field][1], "maximum": paths.RANGES[field][2],
                   "description": "Override in world units."} for key, field in (
                       ("width", "width"), ("texture_width", "texture_width"), ("carve_depth", "carve"))},
         "meander": {**NATURAL_RATIO_SCHEMA, "description": "Lateral wander relative to width, tapered to fixed endpoints. " + NATURAL_RATIO_SCHEMA["description"]},
         "use_planned_river_course": {"type": "boolean", "description": "GC layer builder: keep the planned river course and use its floor datum on a distinct lower tier."},
         "width_variation": {**NATURAL_RATIO_SCHEMA, "description": "Variation ratio of terrain and texture widths along the path. " + NATURAL_RATIO_SCHEMA["description"]}, "seed": {"type": "integer"},
         "crossing_points": {"type": "array", "minItems": 1, "items": POINT, "description": f"River only: points on the course where lanes will cross. The banks there narrow so the widest accepted bridge (list_bridges) reaches lip to lip, held {CROSSING_NARROW_HOLD_WORLD:g} world units along the river either side; the result's crossings give each one's place_bridge start and end and its lip width. Every River reports lip_width_world_units (p10, p50, p90 along its course)."}},
         ["points", "recipe"], carve_path),
    )
    for name, title, properties, required, run in specs:
        schema: dict[str, Any] = {"type": "object", "properties": properties, "required": required,
                                   "additionalProperties": False}
        register(ToolSpec(name, title, f"{title} using editor terrain rules; coordinates and heights are world units.",
                          schema, True, run, compute_erode if name == "erode" else None,
                          commit_erode if name == "erode" else None,
                          transaction="own" if name in ("carve_path", "shape_landform", "erode") else "agent_step",
                          prepare=(planet_crossings.prepare_planet_crossing_evidence if name == "place_bridge"
                                   else None)))
