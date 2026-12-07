"""The frame_map agent tool: build the map frame from frame_builder, measure it like compare_to_census, write it once.

It owns the interior measurement that sizes mountain hills, the planet reference's rim limits, calibration against
the shipped frame cohorts (the same bounds compare_to_census applies), the hold on stored routes and channels and the
gaps at their edge ends, the regular-shape check on the rim, the uncovered-stretch report, the approach and climb
warnings, the single undoable write and the sidecar record that lets a rebuild replace the previous frame. Frame
geometry lives in tededit/agent/authoring/frame_builder.py and the census itself stays the authority for final review.
"""
from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
import json
import math
from typing import Any, Literal, NoReturn, NotRequired, TypedDict, cast
from weakref import WeakKeyDictionary
import zlib

import numpy as np

from tededit import balance, brushes, fields, gameplay, paths, shaping, slope_rule, terrain_noise
from tededit.agent.authoring import frame_builder, relief_profile, relief_raster
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

from .layer_profiles import read_document_role
from . import census, playability, reference, regularity, tools_review
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_relief import _open_named_reference
from .tools_terrain import open_planet_reference, require_land

FRAME_TYPES: tuple[str, ...] = ("mountain", "plateau", "dunes", "none")
# Frame types built from lobed hill masses with spurs and gaps, rather than a plateau band.
LOBED_MASS_FRAME_TYPES: tuple[str, ...] = ("mountain", "dunes")
SMALL_MAP_SIDE_WORLD = 4500.0
MEDIUM_MAP_SIDE_WORLD = 6000.0
SMALL_MAP_MASS_COUNT = 3
MEDIUM_MAP_MASS_COUNT = 4
LARGE_MAP_MASS_COUNT = 5
MIN_MASS_COUNT = 3
MAX_MASS_COUNT = 5
DEFAULT_MOUNTAIN_EXTRA_SPURS = 1
DEFAULT_PLATEAU_SPUR_COUNT = 0
MAX_SPUR_COUNT = 12
DEFAULT_SEED = 0
# Shipped mountain rims fill 14-64% of the border band outside their playable bounds (median 0.39, measured
# 2026-11-10 on the 16 FoC mountain maps), so the default target scales with the band and masses keep their bulk
# whatever bounds were set. Clamped inside the cohort so later dressing does not push the rim out of range.
DEFAULT_MOUNTAIN_BAND_FILL_RATIO = 0.39
MIN_DEFAULT_MOUNTAIN_AREA_TARGET_RATIO = 0.06
MAX_DEFAULT_MOUNTAIN_AREA_TARGET_RATIO = 0.20
DEFAULT_PLATEAU_AREA_TARGET_RATIO = 0.40
MARKER_CLEARANCE_WORLD = 400.0
LAYOUT_ATTEMPTS = 8
SEED_STRIDE_PER_ATTEMPT = 104729
CALIBRATION_STEPS = 8
# The target is an aim, not a gate: any area inside the shipped cohort passes census, so allow a quarter either way.
RIM_AREA_TARGET_TOLERANCE_RATIO = 0.25
DEFAULT_OPEN_GAP_WIDTH_WORLD = 200.0
# Census coverage bounds over every shipped land skirmish map. Generation aims at the shipped median (about 0.6)
# through the share of the perimeter its masses cover, not through a hard floor.
SHIPPED_COVERAGE_MINIMUM_RATIO = 0.04050925925925926
SHIPPED_COVERAGE_MAXIMUM_RATIO = 1.0
SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD = 13980.0
MIN_PLATEAU_SCALE_RATIO = 0.3
MAX_PLATEAU_SCALE_RATIO = 1.2
# Variation targets keep a margin above the cohort minimum so one strong noise draw cannot sit on the edge.
VARIATION_SAFETY_MARGIN_RATIO = 0.1
# The interior hill height: the play area's 99.9th height percentile above its median (its hill tops, robust to a
# single spike). Mountain masses are 1.0-1.5 times it, but never lower than the floor, so that their tops still rise
# well over the census raised rise of 60 world units.
INTERIOR_HILL_PERCENTILE = 99.9
MIN_RIM_HILL_HEIGHT_WORLD = 80.0
# Rim hills are raised (never lowered) until the rim's neighbour relief is this multiple of the play area's
# (shipped mountain rims measure 0.63-2.74, and 1.0-2.0 reads as the interior's own hills, not a
# wall). The slope limit and the foothills take about 5% off the aim, so it sits a little above 1.0-2.0's floor.
# Flatter play areas than shipped ones need the raise; it stops at the cap, about the tallest shipped rims.
TARGET_RIM_RELIEF_RATIO = 1.2
MAX_HILL_HEIGHT_RATIO = 3.0
HEIGHT_RATIO_SOLVE_STEPS = 40
# The planet reference bounds the rim: built over Endor, the frame's border p90 stood 176 over the play
# median against Endor's 86, its rim rise 62.3 against 35.6. Border p90 and rim rise stay within this factor of the
# reference's, the factor compare_to_census judges rim_rise_world_units with.
REFERENCE_RIM_FACTOR_RATIO = census.REFERENCE_DEPARTURE_FACTOR_RATIO
# The frame caps its hills at this factor of the reference's border p90 and rise, under the gate's, so slope settling,
# height rounding and a later pond or river lowering the play median do not carry it over (aimed at the
# gate, the frame built 49.0 against 46.3 allowed, and water added 2.1).
REFERENCE_RIM_AIM_FACTOR_RATIO = 1.15
# Each step builds the whole frame field, so the cap bisects fewer steps than the closed-form relief solve.
HEIGHT_RATIO_CAP_SOLVE_STEPS = 10
BORDER_RISE_PERCENTILE = 90.0
# The strip just inside the playable edge, where shipped rims let their foothills in, and the only play ground the
# frame lifts (frame_builder.confine_to_edge_strip). Its mean slope stays within the factor of the reference strip's
# (or the bare ground's when steeper); the hills' play-area part is lowered until it fits. a raised-share
# cap passed Endor's frame at 0.38 against 0.62 while the strip's slope went 10.4 -> 19.1 (Endor 11.4), because
# Endor's own massifs stand in its strip.
EDGE_STRIP_DEPTH_WORLD = frame_builder.MAX_PLAY_LIFT_DEPTH_WORLD
PLAY_RAISE_SOLVE_STEPS = 12
# The frame holds the vehicle-crossable play ground this close to each Team base, so every ring opening keeps the
# open ground it leads to.
BASE_GROUND_HOLD_RADIUS_WORLD = 1500.0
# A stored land route ending this close to the playable edge (or past it) is a rim exit, and a channel ending there a
# river mouth; the frame opens a gap at each. The planner puts rim exits layout_planner.RIM_EXIT_INSET_WORLD inside
# the edge, and regrades move ends.
STORED_EXIT_END_REACH_WORLD = 200.0
# the relief generator fades to nothing within 200 world units outside the playable bounds, and a fill
# only up to the floor datum left that fall as a straight scarp on the bounds where the play edge stood high (960 units
# east, 3,220 north). The fill now carries the play edge's ground, low-passed along the bound over this length, out
# into the border and fades it to the floor datum over the distance the reference's border keeps its edge height.
BORDER_EDGE_LOWPASS_WORLD = 400.0
# Just outside a bound the least height eases from the bound vertex's own ground to the low-passed one over this
# distance, so the fill meets the play ground without a step and fills a fall that starts at the bound.
BORDER_EDGE_EASE_WORLD = 200.0
# A reference whose edge strip stands less than this over its play floor has no edge height to learn a fade from.
MIN_REFERENCE_EDGE_RISE_WORLD = 10.0
# Endor's border keeps 0.98 of its edge strip's rise 0-200 units out and 0.62 at 800-1,200 (measured 2026-11-17),
# a fade to the floor over about 2,700 units; frames without a reference whose edge rises use it.
DEFAULT_BORDER_FADE_WORLD = 2700.0
# A shorter fade would stand as the scarp it replaces; a border that holds or passes its edge height (Felucia's
# plateau) still fades, no slower than this.
MIN_BORDER_FADE_WORLD = 400.0
MAX_BORDER_FADE_WORLD = 6000.0
# The fade distance wanders by this share either way along the border, so its foot never runs parallel to a bound.
BORDER_FADE_WANDER_RATIO = 0.4
BORDER_FADE_WANDER_SCALE_WORLD = 600.0
SEED_OFFSET_BORDER_FADE = 97
# frame_map redraws with the next seed while a straight outward-facing slope this long stands within the reach outside
# a playable bound, read like find_regular_shapes' slope bands on the bounds (a face wanders across a few lines).
OUTWARD_FACE_REACH_WORLD = 300.0
MIN_OUTWARD_FACE_LENGTH_WORLD = regularity.SLOPE_BAND_MIN_LENGTH_WORLD_UNITS
# With a planet reference it also redraws while the frame makes a step steeper than BOUND_STEP_SLOPE_DEGREES across a
# playable bound (within BOUND_STEP_REACH_WORLD either side) along more than MAX_BOUND_STEP_SHARE_RATIO of it (a review
# a step along 56% of the east bound, Endor 2%). Benched hills pass the cohort on layouts it used to reject,
# some with a steep hill foot on a bound.
BOUND_STEP_SLOPE_DEGREES = 25.0
BOUND_STEP_REACH_WORLD = 40.0
MAX_BOUND_STEP_SHARE_RATIO = 0.25
# the frame took the whole-map rolling share 0.117 -> 0.303 (border 0.42 rolling, Endor's 0.20-0.28).
# The border's slope bands are read in zones by distance outside the playable bounds: up to each limit, then beyond.
BORDER_SLOPE_ZONE_LIMITS_WORLD: tuple[float, ...] = (200.0, 400.0)
# Endor's border rolling share per zone (measured 2026-11-17); frames without a reference bench toward it.
DEFAULT_BORDER_ROLLING_SHARES: tuple[float, ...] = (0.27, 0.28, 0.20)
# The hills are benched (frame_builder.bench_field) as little as brings every zone's rolling share down to the
# reference's own; a zone still over REFERENCE_RIM_FACTOR_RATIO times it at full benches is warned of.
MAX_BENCH_RATIO = 1.0
BENCH_SOLVE_STEPS = 6
# the frame's hills took the forest border's steep share (25 degrees and over) to 0.285 / 0.258 /
# 0.168 by zone against Endor's 0.144 / 0.153 / 0.086. Each zone's steep share stays at most the reference border's own
# plus this many share points; frames without a reference keep under Endor's (measured 2026-11-19).
BORDER_STEEP_TOLERANCE_SHARE = 0.02
DEFAULT_BORDER_STEEP_SHARES: tuple[float, ...] = (0.144, 0.153, 0.086)
# Hills over a zone's steep cap are widened (a larger hill scale ratio at the height the relief and reference caps
# solve) before they are flattened, since a wider hill's flanks are gentler; the widening stops at this scale ratio.
MAX_WIDENED_MASS_SCALE_RATIO = 2.0
WIDENING_STEPS = 12
# A widened frame keeps its rim relief within this share under the relief target, the share the slope limit and the
# foothills already take off it (TARGET_RIM_RELIEF_RATIO).
RELIEF_TARGET_SLACK_RATIO = 0.05
INTERIOR_SHAPING_HINT = "shape the interior first: shape_reference_relief over the play area, and call frame_map again"
# Uncovered stretches at least this long are reported for dressing; shorter notches between hills need nothing.
MIN_DRESSED_STRETCH_WORLD = 200.0
# A stretch's fill_types name this many of the reference's commonest types outside its playable bounds.
FILL_TYPE_COUNT = 3
# The previous frame_map write: the ground it replaced and the heights it wrote, so a rebuild can take it away.
FRAME_BASE_SIDECAR_KEY = "agent_frame_base_v1"
# A record that most of its footprint no longer matches belongs to a reworked or transformed map; it is ignored.
MIN_FRAME_RECORD_AGREEMENT_RATIO = 0.5
HALF_RATIO = 0.5

# Shipped mountain extrema measured 2026-11-10 with census._profile_samples on the 16 FoC land skirmish maps
# the census classifies as mountain (Alderaan .. Shola). Acceptance applies census.measure_allowed_range to them.
SHIPPED_MOUNTAIN_EXTREMA: dict[str, tuple[float, float]] = {
    "rim_area_share": (0.03993483976064902, 0.23077047144400897),
    "rim_width_variation_ratio": (0.706467661101325, 1.7320508075688772),
    "rim_height_variation_ratio": (0.7587141107612101, 1.7323904570816344),
    "rim_relief_ratio": (0.6296917420473528, 2.7420868625598374),
    "rim_very_steep_share": (0.0004342686192670511, 0.09253731343283582),
}
# The flattest shipped mountain play area (Bothawui), the same sample census gates playable relief on.
SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD = 4.718761013457813


@dataclass(frozen=True)
class MetricRange:
    minimum: float | None
    maximum: float | None


def build_mountain_ranges() -> dict[str, MetricRange]:
    ranges: dict[str, MetricRange] = {}
    for name, (shipped_minimum, shipped_maximum) in SHIPPED_MOUNTAIN_EXTREMA.items():
        minimum: float
        maximum: float
        minimum, maximum = census.measure_allowed_range(name, shipped_minimum, shipped_maximum)
        ranges[name] = MetricRange(minimum if minimum > 0 else None, maximum if math.isfinite(maximum) else None)
    # Census has no upper variation bound, but from 2.0 its inference calls the rim no frame at all.
    ranges["rim_width_variation_ratio"] = replace(ranges["rim_width_variation_ratio"],
                                                  maximum=census.NO_FRAME_MIN_WIDTH_VARIATION_RATIO)
    return ranges


# Plateau = Felucia and Utapau; census reports that two-map cohort unverified, so these are construction targets.
COHORT_RANGES: dict[str, dict[str, MetricRange]] = {
    "mountain": build_mountain_ranges(),
    # Dunes reuse the lobed-mass cohort; census frame overrides remain mountain/plateau/none.
    "dunes": build_mountain_ranges(),
    "plateau": {
        "rim_area_share": MetricRange(0.364, 0.437),
        "rim_width_variation_ratio": MetricRange(None, census.PLATEAU_MAX_WIDTH_VARIATION_RATIO),
        "rim_height_variation_ratio": MetricRange(0.211, None),
        "rim_relief_ratio": MetricRange(0.562, None),
        "rim_very_steep_share": MetricRange(None, 0.014),
    },
}
COVERAGE_RANGES: dict[str, MetricRange] = {
    "rim_perimeter_coverage": MetricRange(SHIPPED_COVERAGE_MINIMUM_RATIO, None),
    "longest_uncovered_rim_world": MetricRange(None, SHIPPED_LONGEST_UNCOVERED_MAXIMUM_WORLD),
}
# Each miss names the one change to make: (below minimum, above maximum).
METRIC_MISS_HINTS: dict[str, tuple[str, str]] = {
    # rim_area_target is pre-checked against the cohort, so an area outside it means the band itself is the limit.
    "rim_area_share": ("move the playable bounds inward with set_playable_bounds to widen the border band",
                       "move the playable bounds outward with set_playable_bounds to narrow the border band"),
    "rim_width_variation_ratio": ("raise gap_count (at most mass_count) for more low stretches",
                                  "lower gap_count"),
    "rim_height_variation_ratio": ("raise gap_count (at most mass_count) for more low stretches",
                                   "change seed"),
    # Rim hills are sized from the interior, so relief out of range means the interior is the thing to change.
    "rim_relief_ratio": ("change seed",
                         "the rim is far more rugged than the play area: add interior hills, then call frame_map again"),
    "rim_very_steep_share": ("change seed", "change seed"),
    "rim_perimeter_coverage": ("lower gap_count or narrow open_gaps", "raise gap_count"),
    "longest_uncovered_rim_world": ("raise gap_count", "lower gap_count or narrow open_gaps"),
}
SHAPE_HINT = "change seed"


class OpenGapInput(TypedDict):
    perimeter_world_units: NotRequired[float]
    point: NotRequired[list[float]]
    width_world_units: NotRequired[float]


class FrameMetric(TypedDict):
    value: float
    shipped_minimum: float | None
    shipped_maximum: float | None


class UncoveredStretch(TypedDict):
    start_world_units: list[float]
    end_world_units: list[float]
    perimeter_start_world_units: float
    perimeter_end_world_units: float
    length_world_units: float
    # The reference's outside objects per length of playable edge over this stretch, scaled down together so all
    # stretches fit the outside-bounds budget left (tools_review.OutsideBoundsBudget); None without a planet reference.
    fill_count: int | None
    fill_types: list[str]
    suggested_fill: str


@dataclass(frozen=True)
class FrameMiss:
    """One failed check: what was measured, and the one argument or edit that fixes it."""
    message: str
    fix: str


@dataclass(frozen=True, eq=False)
class FrameGround:
    """The terrain the frame is built on: current heights with the previous frame_map frame taken away."""
    heights: np.ndarray
    restored_vertex_count: int
    # Border vertices edited after the previous frame (cuts, plates) go back to their pre-frame height.
    dropped_band_edit_count: int


class FrameGroundRecord(TypedDict):
    """The JSON stored under FRAME_BASE_SIDECAR_KEY; planes are base64 zlib-compressed and cover only the footprint."""
    shape: list[int]
    # Packed bits of the vertices the frame changed, in row-major order.
    footprint: str
    # int16 heights of the footprint vertices before and after the frame write.
    before: str
    after: str


@dataclass(frozen=True)
class InteriorRelief:
    """The play area's own relief on the frame ground, which sizes the mountain hills."""
    median_world: float
    hill_height_world: float
    neighbour_rms_world: float


@dataclass(frozen=True)
class SlopeBandShares:
    """Vertex shares of one zone on flat (under 10 degrees), rolling (10-25) and steep (25 and over) slopes."""
    flat_share: float
    rolling_share: float
    steep_share: float

    @property
    def is_empty(self) -> bool:
        """measure_slope_band_shares found no vertex in the zone."""
        return self.flat_share + self.rolling_share + self.steep_share == 0


@dataclass(frozen=True)
class FrameReference:
    """The planet reference's rim, measured over its own play median, which bounds the frame built here."""
    map_path: str
    border_p90_rise_world: float
    rim_rise_world: float
    rim_relief_ratio: float
    rim_area_share: float
    edge_strip_mean_slope_degrees: float
    # How far out the reference's border falls from its edge strip's height to its play floor (measure_border_fade_world).
    border_fade_world: float
    # One per border zone (BORDER_SLOPE_ZONE_LIMITS_WORLD), nearest the playable bounds first.
    border_slope_bands: tuple[SlopeBandShares, ...]
    edge_strip_slope_bands: SlopeBandShares


@dataclass(frozen=True, eq=False)
class BorderLift:
    """What the border fill is built from, read once per frame_map call; build_border_fill_world draws it per seed."""
    play_mask: np.ndarray
    floor_world: float
    # Per border vertex: the ground at its nearest bound vertex.
    bound_ground_world: np.ndarray
    # Per border vertex: the play edge's rise over the floor datum at its nearest bound vertex, low-passed along the
    # bound (zero where the edge stands under the floor, and inside the play area).
    edge_rise_world: np.ndarray
    outside_world: np.ndarray
    fade_world: float
    # Per border vertex: its nearest bound vertex stands under the water table of tier relief, the sunk basin
    # shape_reference_tiers cuts along the map edge, so the fill leaves it at its own ground.
    is_open_to_basin: np.ndarray


@dataclass(frozen=True, eq=False)
class FrameLimits:
    """What bounds the frame besides the shipped cohort: the stored ground it holds, the reference rim, and the
    least lift of each border vertex (build_border_fill_world of border_lift, for the seed being tried)."""
    held: np.ndarray
    frame_reference: FrameReference | None
    border_fill_world: np.ndarray
    # The play area outside stored channels, over whose median the rim rise is read (census.measure_rim_rise_world_units).
    unchanneled_play_mask: np.ndarray
    border_lift: BorderLift
    # The border zones (build_border_zone_masks) and the rolling share the benches bring each down to.
    border_zones: tuple[np.ndarray, ...]
    border_rolling_aims: tuple[float, ...]
    # The steep share each border zone stays under (choose_border_steep_caps).
    border_steep_caps: tuple[float, ...]
    # Tier relief on the frame ground (census.is_tier_ground): every trial's rim rise is read over the play ground
    # beside it (census.RIM_LOCAL_DATUM_RADIUS_WORLD); read once, since trial views carry no district geometry.
    reads_rim_rise_locally: bool


@dataclass(frozen=True)
class OutwardFace:
    """A straight slope facing away from the play area just outside one playable bound."""
    side: str
    # Along the bound: x for the north and south bounds, y for the east and west ones.
    along_start_world: float
    along_end_world: float
    distance_out_world: float

    @property
    def length_world(self) -> float:
        return self.along_end_world - self.along_start_world


@dataclass(frozen=True)
class BoundStep:
    """A playable bound where the frame made a step steeper than BOUND_STEP_SLOPE_DEGREES across it along this share
    of its length."""
    side: str
    share_ratio: float


@dataclass(frozen=True)
class ReliefTerms:
    """Neighbour-step sums of ground g plus field f over a mask: RMS(h)^2 = ground + 2 * cross * h + field * h^2."""
    ground: float
    cross: float
    field: float

    def measure_rms(self, height_ratio: float) -> float:
        return math.sqrt(max(self.ground + 2 * self.cross * height_ratio + self.field * height_ratio ** 2, 0.0))


@dataclass(frozen=True, eq=False)
class HeightsView:
    """Trial terrain and unchanged border scenery for the same census measurement as the final document."""
    heights: np.ndarray
    height_scale: float
    bounds: object
    passability: np.ndarray | None = None
    water_level_world: float | None = None
    objects: tuple[Any, ...] = ()

    def playable_bounds(self) -> object:
        return self.bounds


@dataclass(frozen=True, eq=False)
class FrameTrial:
    request: frame_builder.FrameRequest
    layout: frame_builder.FrameLayout
    height_ratio: float
    field_world: np.ndarray
    spur_mask: np.ndarray
    heights: np.ndarray
    profile: census.RimProfile
    # Very steep share of the frame's own field in the border band; the ground's own steepness is reported apart.
    frame_very_steep_share: float
    misses: tuple[FrameMiss, ...]
    area_error_ratio: float
    bench_ratio: float
    border_slope_bands: tuple[SlopeBandShares, ...]
    # Read only on trials that pass every check (list_outward_bound_faces); search_layouts tries the next seed on any.
    outward_faces: tuple[OutwardFace, ...] = ()
    # Read with outward_faces (list_bound_steps).
    bound_steps: tuple[BoundStep, ...] = ()


def choose_mass_count(document: MapDocument) -> int:
    side_world: float = (min(document.heights.shape) - 1) * shaping.CELL
    if side_world < SMALL_MAP_SIDE_WORLD:
        return SMALL_MAP_MASS_COUNT
    if side_world < MEDIUM_MAP_SIDE_WORLD:
        return MEDIUM_MAP_MASS_COUNT
    return LARGE_MAP_MASS_COUNT


def read_play_rect(document: MapDocument) -> tuple[frame_builder.PlayRect, np.ndarray]:
    """The census's playable rectangle, so the frame is built exactly where compare_to_census measures it."""
    try:
        # The census owns the band definition (bounds, else an inset interior); reuse it rather than copy it.
        play_mask: np.ndarray = census._build_rim_playable_mask(document)
    except ValueError as error:
        raise AgentToolError(f"{error}; set playable bounds inside the map first") from error
    rows: np.ndarray = np.flatnonzero(play_mask.any(axis=1))
    cols: np.ndarray = np.flatnonzero(play_mask.any(axis=0))
    rect: frame_builder.PlayRect = frame_builder.PlayRect(
        float(cols[0]) * shaping.CELL, float(rows[0]) * shaping.CELL,
        float(cols[-1]) * shaping.CELL, float(rows[-1]) * shaping.CELL)
    return rect, play_mask


def list_marker_points(context: AgentContext) -> tuple[tuple[float, float], ...]:
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    return tuple((float(row.position[0]), float(row.position[1])) for row in report.rows)


def _encode_plane(values: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(values).tobytes())).decode("ascii")


def _decode_plane(text: str, dtype: type, count: int) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype=dtype, count=count)


def _decode_footprint(record: FrameGroundRecord) -> np.ndarray:
    shape: tuple[int, int] = (record["shape"][0], record["shape"][1])
    return np.unpackbits(_decode_plane(record["footprint"], np.uint8, -1),
                         count=shape[0] * shape[1]).astype(bool).reshape(shape)


def read_frame_footprint(document: MapDocument) -> np.ndarray:
    """The vertices the last frame_map write changed; none without a record or on a map resized since. Relief tools
    hold it (tools_terrain.read_kept_ground): an earlier run whole-map smooth_relief took the rim relief ratio 0.786 -> 0.466."""
    record_text: str | None = dict(document.sidecar.extra).get(FRAME_BASE_SIDECAR_KEY)
    if record_text is None:
        return np.zeros(document.heights.shape, dtype=bool)
    record: FrameGroundRecord = json.loads(record_text)
    if tuple(record["shape"]) != document.heights.shape:
        return np.zeros(document.heights.shape, dtype=bool)
    return _decode_footprint(record)


def read_frame_ground(document: MapDocument, play_mask: np.ndarray, held: np.ndarray | None = None) -> FrameGround:
    """Current heights with the recorded previous frame taken away.

    Untouched frame vertices and every border vertex go back to their pre-frame height, so old frames, river cuts and
    plates in the band cannot make each rebuild steeper. Inside the play area an edit made after the frame keeps its
    own change, and only the frame's contribution is removed. Protected and held vertices keep their heights.
    """
    heights: np.ndarray = document.heights
    record_text: str | None = dict(document.sidecar.extra).get(FRAME_BASE_SIDECAR_KEY)
    if record_text is None:
        return FrameGround(heights.copy(), 0, 0)
    record: FrameGroundRecord = json.loads(record_text)
    # A resized map cannot carry the record; the frame is then built on the heights as they are.
    if tuple(record["shape"]) != heights.shape:
        return FrameGround(heights.copy(), 0, 0)
    footprint: np.ndarray = _decode_footprint(record)
    vertex_count: int = int(footprint.sum())
    before: np.ndarray = _decode_plane(record["before"], np.int16, vertex_count).astype(np.int32)
    after: np.ndarray = _decode_plane(record["after"], np.int16, vertex_count).astype(np.int32)
    current: np.ndarray = heights[footprint].astype(np.int32)
    is_untouched: np.ndarray = current == after
    if not vertex_count or is_untouched.mean() < MIN_FRAME_RECORD_AGREEMENT_RATIO:
        return FrameGround(heights.copy(), 0, 0)
    in_play: np.ndarray = play_mask[footprint]
    restored: np.ndarray = np.where(is_untouched | ~in_play, before, current - (after - before))
    ground: np.ndarray = heights.copy()
    ground[footprint] = np.clip(restored, np.iinfo(np.int16).min, np.iinfo(np.int16).max).astype(heights.dtype)
    protected: np.ndarray | None = document.protected
    if protected is not None:
        ground = np.where(protected, heights, ground)
    if held is not None:
        ground = np.where(held, heights, ground)
    return FrameGround(ground, int(np.count_nonzero(ground != heights)),
                       int(np.count_nonzero(~is_untouched & ~in_play)))


def record_frame_ground(document: MapDocument, ground: np.ndarray, written: np.ndarray) -> None:
    """Store the ground under the frame just written, so the next frame_map call can take this frame away."""
    footprint: np.ndarray = written != ground
    extra: dict[str, str] = dict(document.sidecar.extra)
    record: FrameGroundRecord = FrameGroundRecord(
        shape=list(ground.shape), footprint=_encode_plane(np.packbits(footprint.ravel())),
        before=_encode_plane(ground[footprint].astype(np.int16)),
        after=_encode_plane(written[footprint].astype(np.int16)))
    extra[FRAME_BASE_SIDECAR_KEY] = json.dumps(record, sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Frame ground record")


def record_rim_rise_limit(document: MapDocument, frame_reference: FrameReference | None) -> float | None:
    """Store the rim rise the reference allows under census.RIM_RISE_LIMIT_SIDECAR_KEY, so later water edits can warn
    against it, and return it; a frame without a framed reference removes an earlier frame's limit."""
    extra: dict[str, str] = dict(document.sidecar.extra)
    limit_world: float | None = None
    if frame_reference is not None and frame_reference.rim_rise_world > 0:
        limit_world = frame_reference.rim_rise_world * REFERENCE_RIM_FACTOR_RATIO
        extra[census.RIM_RISE_LIMIT_SIDECAR_KEY] = repr(limit_world)
    else:
        extra.pop(census.RIM_RISE_LIMIT_SIDECAR_KEY, None)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Rim rise limit")
    return limit_world


def list_built_rim_rise_warnings(document: MapDocument, limit_world: float | None) -> list[str]:
    """A warning when the written frame's rim rise (as compare_to_census reads it) passes the reference's limit; the
    cap aims under it, so only ground the frame keeps (protected, held, rounded) can carry it over."""
    if limit_world is None:
        return []
    rise_world: float = census.measure_rim_rise_world_units(document)
    if rise_world <= limit_world:
        return []
    return [f"The built rim's {census.RIM_RISE_METRIC} {rise_world:.1f} passes the {limit_world:.1f} the planet "
            "reference allows; the border ground the frame keeps (protected or held) stands too high over the play "
            "median: lower that ground, then call frame_map again."]


def measure_interior(ground: np.ndarray, height_scale: float, play_mask: np.ndarray) -> InteriorRelief:
    world: np.ndarray = ground.astype(np.float64) * height_scale
    playable: np.ndarray = world[play_mask]
    median_world: float = float(np.median(playable))
    return InteriorRelief(median_world, float(np.percentile(playable, INTERIOR_HILL_PERCENTILE)) - median_world,
                          census._measure_masked_neighbour_relief(world, play_mask))


def build_interior_mask(document: MapDocument, play_mask: np.ndarray) -> np.ndarray:
    """The play area without its stored carved channels and their walls, which lend the rim no hills: an earlier run river
    banks read the interior at 4.69 against the 4.72 floor, and the frame was refused after the river."""
    channels: np.ndarray = census._grow_mask(census.rasterize_carved_channels(document),
                                             census.CARVED_CHANNEL_SLOPE_MARGIN_CELLS)
    return play_mask & ~channels


def check_interior(interior: InteriorRelief) -> None:
    """Refuse a mountain frame over a play area too flat to lend the rim its hills."""
    if interior.neighbour_rms_world < SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD:
        raise AgentToolError(
            f"The play area is flatter than any shipped mountain map (playable neighbour RMS "
            f"{interior.neighbour_rms_world:.2f} world units, shipped minimum "
            f"{SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD:.2f}), and mountain rim heights are sized from it; "
            f"{INTERIOR_SHAPING_HINT}")


def open_frame_reference(context: AgentContext, arguments: FrameMapArguments) -> tuple[str, MapDocument] | None:
    """reference_map if named, else the planet's nearest-size map in the document's role;
    None without a configured game or a planet, where only the shipped cohort bounds the frame."""
    if "reference_map" in arguments:
        if context.game is None:
            raise AgentToolError("reference_map reads a shipped map; configure the game first")
        return _open_named_reference(context.game, str(arguments["reference_map"]))
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    return open_planet_reference(
        context.game, planet, read_document_role(context.document), side_world=side_world)


# Opening a shipped map cannot join the tool's single undo entry (document.SCRIPT_REFUSAL), so the prepare hook reads
# the reference before the undo step opens and frame_map takes it from here; never serialized.
_PREPARED_FRAME_REFERENCES: WeakKeyDictionary[MapDocument, FrameReference | None] = WeakKeyDictionary()


def _prepare_frame_map(context: AgentContext, arguments: FrameMapArguments) -> None:
    if context.document.kind == "land" and arguments.get("frame_type") != "none":
        _PREPARED_FRAME_REFERENCES[context.document] = read_frame_reference(context, arguments)
        # The uncovered stretches' fill counts share the C1 budget, which the gate's reference counts set.
        tools_review.prepare_reference_check_counts(context, arguments)


def read_frame_reference(context: AgentContext, arguments: FrameMapArguments) -> FrameReference | None:
    found: tuple[str, MapDocument] | None = open_frame_reference(context, arguments)
    return None if found is None else measure_frame_reference(*found)


def measure_border_rises_world(world: np.ndarray, play_mask: np.ndarray, median_mask: np.ndarray) -> np.ndarray:
    """Every border vertex's height over the median of the play area outside stored channels (median_mask)."""
    return world[~play_mask] - np.median(world[median_mask])


def build_edge_strip_mask(play_mask: np.ndarray) -> np.ndarray:
    rows: np.ndarray = np.flatnonzero(play_mask.any(axis=1))
    cols: np.ndarray = np.flatnonzero(play_mask.any(axis=0))
    depth_cells: int = round(EDGE_STRIP_DEPTH_WORLD / shaping.CELL)
    deep: np.ndarray = np.zeros_like(play_mask)
    deep[rows[0] + depth_cells:rows[-1] + 1 - depth_cells, cols[0] + depth_cells:cols[-1] + 1 - depth_cells] = True
    return play_mask & ~deep


def measure_edge_strip_slope_degrees(world: np.ndarray, height_scale: float, strip: np.ndarray) -> float:
    """In degrees, read on raw height steps (world / height_scale) as slope_rule reads them."""
    return float(np.mean(slope_rule.slope_plane(world / height_scale)[strip]))


def measure_frame_reference(map_path: str, document: MapDocument) -> FrameReference:
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    play_mask: np.ndarray = census._build_rim_playable_mask(document)
    rises_world: np.ndarray = measure_border_rises_world(world, play_mask, census.build_unchanneled_play_mask(document))
    # Read as frame_map reads its candidates on tier relief, so the rim area target is the reference's own.
    profile: census.RimProfile = census.measure_rim_profile(
        document, reads_rim_rise_locally=census.is_rim_rise_read_locally(document))
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    edge_strip: np.ndarray = build_edge_strip_mask(play_mask)
    outside_world: np.ndarray = relief_raster.measure_distance_cells(play_mask) * shaping.CELL
    return FrameReference(map_path, float(np.percentile(rises_world, BORDER_RISE_PERCENTILE)), float(rises_world.mean()),
                          profile["rim_relief_ratio"], profile["rim_area_share"],
                          measure_edge_strip_slope_degrees(world, document.height_scale, edge_strip),
                          measure_border_fade_world(world, play_mask),
                          tuple(measure_slope_band_shares(slopes_degrees, zone)
                                for zone in build_border_zone_masks(play_mask, outside_world)),
                          measure_slope_band_shares(slopes_degrees, edge_strip))


def build_border_zone_masks(play_mask: np.ndarray, outside_world: np.ndarray) -> tuple[np.ndarray, ...]:
    """The border vertices up to each BORDER_SLOPE_ZONE_LIMITS_WORLD distance outside the playable bounds (past the
    previous limit), then those beyond the last; outside_world is every vertex's distance outside the bounds."""
    edges_world: tuple[float, ...] = (0.0, *BORDER_SLOPE_ZONE_LIMITS_WORLD, math.inf)
    return tuple(~play_mask & (outside_world > inner_world) & (outside_world <= outer_world)
                 for inner_world, outer_world in zip(edges_world[:-1], edges_world[1:]))


def measure_slope_band_shares(slopes_degrees: np.ndarray, zone: np.ndarray) -> SlopeBandShares:
    zone_slopes_degrees: np.ndarray = slopes_degrees[zone]
    # A border narrower than a zone's inner limit has no vertex there, and so nothing on any slope.
    if not zone_slopes_degrees.size:
        return SlopeBandShares(0.0, 0.0, 0.0)
    rolling_share: float = float(relief_profile.is_rolling_slope(zone_slopes_degrees).mean())
    flat_share: float = float(np.mean(zone_slopes_degrees < relief_profile.ROLLING_SLOPE_MIN_DEGREES))
    return SlopeBandShares(flat_share, rolling_share, 1.0 - flat_share - rolling_share)


def measure_border_fade_world(world: np.ndarray, play_mask: np.ndarray) -> float:
    """The distance out over which the border falls from the edge strip's rise over the play floor to the floor: the
    least-squares line through every border vertex's lost share of that rise against its distance out. Masses count
    with the ground under them, as they stand on a map's border."""
    floor_world: float = relief_profile.measure_floor_height_world(world, play_mask)
    edge_rise_world: float = float(np.mean(world[build_edge_strip_mask(play_mask)])) - floor_world
    if edge_rise_world < MIN_REFERENCE_EDGE_RISE_WORLD:
        return DEFAULT_BORDER_FADE_WORLD
    outside_world: np.ndarray = relief_raster.measure_distance_cells(play_mask)[~play_mask] * shaping.CELL
    lost_rise_ratio: np.ndarray = 1.0 - (world[~play_mask] - floor_world) / edge_rise_world
    fall_per_world: float = float(np.sum(outside_world * lost_rise_ratio) / np.sum(outside_world ** 2))
    if fall_per_world <= 1.0 / MAX_BORDER_FADE_WORLD:
        return MAX_BORDER_FADE_WORLD
    return float(np.clip(1.0 / fall_per_world, MIN_BORDER_FADE_WORLD, MAX_BORDER_FADE_WORLD))


def is_rim_within_reference(world: np.ndarray, play_mask: np.ndarray, median_mask: np.ndarray,
                            frame_reference: FrameReference, factor_ratio: float) -> bool:
    """Border p90 and mean rise within factor_ratio of the reference's; a reference whose border does not rise over
    its play area (an unframed planet) sets no limit."""
    rises_world: np.ndarray = measure_border_rises_world(world, play_mask, median_mask)
    p90_limit_world: float = frame_reference.border_p90_rise_world * factor_ratio
    rise_limit_world: float = frame_reference.rim_rise_world * factor_ratio
    is_p90_within: bool = p90_limit_world <= 0 or np.percentile(rises_world, BORDER_RISE_PERCENTILE) <= p90_limit_world
    is_rise_within: bool = rise_limit_world <= 0 or rises_world.mean() <= rise_limit_world
    return is_p90_within and is_rise_within


def cap_height_ratio(build_field: Callable[[float], np.ndarray], ground_world: np.ndarray, play_mask: np.ndarray,
                     median_mask: np.ndarray, height_ratio: float,
                     frame_reference: FrameReference) -> tuple[float, np.ndarray]:
    """The largest hill height ratio up to height_ratio whose built frame (build_field of the ratio) keeps the rim
    within REFERENCE_RIM_AIM_FACTOR_RATIO of the reference, and that frame; the rim rises with the ratio, so a
    bisection finds it. Zero when even the frame's foothills and border fill are over it. solved on the hills
    alone, the cap missed the foothills and border fill, and the built rim stood at 49.0 against 46.3 allowed."""
    field_world: np.ndarray = build_field(height_ratio)
    if is_rim_within_reference(ground_world + field_world, play_mask, median_mask, frame_reference,
                               REFERENCE_RIM_AIM_FACTOR_RATIO):
        return height_ratio, field_world
    low_ratio: float = 0.0
    low_field_world: np.ndarray = build_field(low_ratio)
    high_ratio: float = height_ratio
    for _ in range(HEIGHT_RATIO_CAP_SOLVE_STEPS):
        middle_ratio: float = (low_ratio + high_ratio) * HALF_RATIO
        middle_field_world: np.ndarray = build_field(middle_ratio)
        if is_rim_within_reference(ground_world + middle_field_world, play_mask, median_mask, frame_reference,
                                   REFERENCE_RIM_AIM_FACTOR_RATIO):
            low_ratio, low_field_world = middle_ratio, middle_field_world
        else:
            high_ratio = middle_ratio
    return low_ratio, low_field_world


def measure_border_slope_bands(heights_world: np.ndarray, height_scale: float,
                               zones: tuple[np.ndarray, ...]) -> tuple[SlopeBandShares, ...]:
    """Each border zone's slope bands, read on raw height steps as slope_rule reads them."""
    slopes_degrees: np.ndarray = slope_rule.slope_plane(heights_world / height_scale)
    return tuple(measure_slope_band_shares(slopes_degrees, zone) for zone in zones)


def is_border_rolling_within(heights_world: np.ndarray, height_scale: float, limits: FrameLimits) -> bool:
    bands: tuple[SlopeBandShares, ...] = measure_border_slope_bands(heights_world, height_scale, limits.border_zones)
    return all(band.rolling_share <= aim for band, aim in zip(bands, limits.border_rolling_aims, strict=True))


def is_border_steep_within(heights_world: np.ndarray, height_scale: float, limits: FrameLimits) -> bool:
    bands: tuple[SlopeBandShares, ...] = measure_border_slope_bands(heights_world, height_scale, limits.border_zones)
    return is_steep_within_caps(bands, limits.border_steep_caps)


def is_steep_within_caps(bands: tuple[SlopeBandShares, ...], caps: tuple[float, ...]) -> bool:
    return all(band.steep_share <= cap for band, cap in zip(bands, caps, strict=True))


def solve_bench_ratio(build_field: Callable[[float], np.ndarray], ground_world: np.ndarray, height_scale: float,
                      limits: FrameLimits) -> tuple[float, np.ndarray]:
    """The least bench ratio whose built frame (build_field of the ratio) brings every border zone's rolling share to
    its aim, and that frame; MAX_BENCH_RATIO's frame when none does. Levelling the treads takes vertices off the
    rolling band faster than the risers add any, so a bisection finds it."""
    field_world: np.ndarray = build_field(0.0)
    if is_border_rolling_within(ground_world + field_world, height_scale, limits):
        return 0.0, field_world
    high_ratio: float = MAX_BENCH_RATIO
    high_field_world: np.ndarray = build_field(high_ratio)
    if not is_border_rolling_within(ground_world + high_field_world, height_scale, limits):
        return high_ratio, high_field_world
    low_ratio: float = 0.0
    for _ in range(BENCH_SOLVE_STEPS):
        middle_ratio: float = (low_ratio + high_ratio) * HALF_RATIO
        middle_field_world: np.ndarray = build_field(middle_ratio)
        if is_border_rolling_within(ground_world + middle_field_world, height_scale, limits):
            high_ratio, high_field_world = middle_ratio, middle_field_world
        else:
            low_ratio = middle_ratio
    return high_ratio, high_field_world


def cap_bench_ratio(build_field: Callable[[float], np.ndarray], ground_world: np.ndarray, height_scale: float,
                    limits: FrameLimits, bench_ratio: float, field_world: np.ndarray) -> tuple[float, np.ndarray]:
    """The largest bench ratio up to bench_ratio whose built frame (build_field of the ratio) keeps every border zone's
    steep share under its cap, and that frame; none (zero) when even the unbenched hills are over it, which widening
    then answers (calibrate_layout). A riser climbs its step over BENCH_RISER_SHARE_RATIO of a flank's run, so benches
    trade rolling vertices for steep ones and a bisection finds it (benches took a widened forest frame's 400+
    zone from 0.04 to 0.12 steep)."""
    if is_border_steep_within(ground_world + field_world, height_scale, limits):
        return bench_ratio, field_world
    low_ratio: float = 0.0
    low_field_world: np.ndarray = build_field(low_ratio)
    if not is_border_steep_within(ground_world + low_field_world, height_scale, limits):
        return low_ratio, low_field_world
    high_ratio: float = bench_ratio
    for _ in range(BENCH_SOLVE_STEPS):
        middle_ratio: float = (low_ratio + high_ratio) * HALF_RATIO
        middle_field_world: np.ndarray = build_field(middle_ratio)
        if is_border_steep_within(ground_world + middle_field_world, height_scale, limits):
            low_ratio, low_field_world = middle_ratio, middle_field_world
        else:
            high_ratio = middle_ratio
    return low_ratio, low_field_world


def list_border_rolling_warnings(trial: FrameTrial, limits: FrameLimits) -> list[str]:
    """One warning per border zone whose rolling share the chosen frame leaves over REFERENCE_RIM_FACTOR_RATIO times its
    aim (the benches could not level it further)."""
    warnings: list[str] = []
    zone_names: tuple[str, ...] = describe_border_zone_names()
    for name, band, aim in zip(zone_names, trial.border_slope_bands, limits.border_rolling_aims, strict=True):
        if band.rolling_share > aim * REFERENCE_RIM_FACTOR_RATIO:
            warnings.append(f"The border {name} world units outside the playable bounds stands {band.rolling_share:.2f} "
                            f"on rolling slopes ({relief_profile.ROLLING_SLOPE_MIN_DEGREES:g}-"
                            f"{relief_profile.ROLLING_SLOPE_MAX_DEGREES:g} degrees) against the reference's {aim:.2f} "
                            f"(bench ratio {trial.bench_ratio:.2f}); call frame_map with another seed or a lower "
                            "rim_area_target.")
    return warnings


def choose_border_rolling_aims(frame_reference: FrameReference | None) -> tuple[float, ...]:
    """The reference border's rolling share per zone, so a rolling reference border (Kessel 0.27) is followed as a
    benched one (Dagobah 0.10) is; DEFAULT_BORDER_ROLLING_SHARES without a reference, or for a zone its border is too
    narrow to reach."""
    if frame_reference is None:
        return DEFAULT_BORDER_ROLLING_SHARES
    return tuple(default_share if band.is_empty else band.rolling_share
                 for band, default_share in zip(frame_reference.border_slope_bands, DEFAULT_BORDER_ROLLING_SHARES,
                                                strict=True))


def choose_border_steep_caps(frame_reference: FrameReference | None) -> tuple[float, ...]:
    """Per border zone, the reference border's own steep share plus BORDER_STEEP_TOLERANCE_SHARE;
    DEFAULT_BORDER_STEEP_SHARES's without a reference, or for a zone its border is too narrow to reach."""
    reference_shares: tuple[float, ...] = DEFAULT_BORDER_STEEP_SHARES
    if frame_reference is not None:
        reference_shares = tuple(default_share if band.is_empty else band.steep_share
                                 for band, default_share in zip(frame_reference.border_slope_bands,
                                                                DEFAULT_BORDER_STEEP_SHARES, strict=True))
    return tuple(share + BORDER_STEEP_TOLERANCE_SHARE for share in reference_shares)


def list_border_steep_warnings(trial: FrameTrial, limits: FrameLimits) -> list[str]:
    """One warning per border zone the chosen frame leaves over its steep cap (even the widest hills stood steeper)."""
    warnings: list[str] = []
    for name, band, cap in zip(describe_border_zone_names(), trial.border_slope_bands, limits.border_steep_caps,
                               strict=True):
        if band.steep_share > cap:
            warnings.append(f"The border {name} world units outside the playable bounds stands {band.steep_share:.2f} "
                            f"on steep slopes ({relief_profile.ROLLING_SLOPE_MAX_DEGREES:g} degrees and over) against "
                            f"a cap of {cap:.2f}; call frame_map with another seed or a lower "
                            "rim_area_target.")
    return warnings


def describe_border_zone_names() -> tuple[str, ...]:
    edges: tuple[float, ...] = (0.0, *BORDER_SLOPE_ZONE_LIMITS_WORLD)
    return (*(f"{inner:g}-{outer:g}" for inner, outer in zip(edges[:-1], edges[1:])), f"{edges[-1]:g}+")


def choose_target_relief_ratio(frame_reference: FrameReference | None) -> float:
    """TARGET_RIM_RELIEF_RATIO, or the reference's own rim relief ratio when lower: the raise is for play areas flatter
    than shipped ones, and a reference with a gentler rim asks for none."""
    if frame_reference is None:
        return TARGET_RIM_RELIEF_RATIO
    return min(TARGET_RIM_RELIEF_RATIO, frame_reference.rim_relief_ratio)


def lower_play_area_part(field_world: np.ndarray, play_weight: np.ndarray, kept_ratio: float) -> np.ndarray:
    """The field with its play-area part scaled to kept_ratio, fading back to full across the playable edge
    (frame_builder.measure_play_fade_ratio)."""
    lowered_world: np.ndarray = field_world * (1.0 - (1.0 - kept_ratio) * play_weight)
    # Faces steeper than the frame's limit where the fade is narrow settle like every other frame face.
    lowered_world = frame_builder.limit_slope(lowered_world, frame_builder.MAX_FRAME_SLOPE_DEGREES)
    return np.where(lowered_world >= frame_builder.MIN_FIELD_WORLD, lowered_world, 0.0)


def measure_edge_strip_rolling_share(world: np.ndarray, height_scale: float, strip: np.ndarray) -> float:
    return float(relief_profile.is_rolling_slope(slope_rule.slope_plane(world / height_scale)[strip]).mean())


def is_edge_strip_within(world: np.ndarray, height_scale: float, strip: np.ndarray, limit_degrees: float,
                         rolling_limit_share: float) -> bool:
    slopes_degrees: np.ndarray = slope_rule.slope_plane(world / height_scale)[strip]
    is_slope_within: bool = float(np.mean(slopes_degrees)) <= limit_degrees
    return is_slope_within and float(relief_profile.is_rolling_slope(slopes_degrees).mean()) <= rolling_limit_share


def cap_edge_strip_slope(field_world: np.ndarray, ground_world: np.ndarray, height_scale: float,
                         play_mask: np.ndarray, geometry: frame_builder.MapGeometry,
                         frame_reference: FrameReference) -> np.ndarray:
    """The field with its play-area part lowered until the edge strip's mean slope and rolling share are each at most
    the reference strip's times REFERENCE_RIM_FACTOR_RATIO (or the bare ground's, when already over). The kept share
    of the play-area part is bisected: the strip's slope and rolling share grow with it (the strip went
    0.15 -> 0.40 rolling under the frame, Endor's 0.22)."""
    strip: np.ndarray = build_edge_strip_mask(play_mask)
    limit_degrees: float = max(frame_reference.edge_strip_mean_slope_degrees * REFERENCE_RIM_FACTOR_RATIO,
                               measure_edge_strip_slope_degrees(ground_world, height_scale, strip))
    rolling_limit_share: float = max(frame_reference.edge_strip_slope_bands.rolling_share * REFERENCE_RIM_FACTOR_RATIO,
                                     measure_edge_strip_rolling_share(ground_world, height_scale, strip))
    if is_edge_strip_within(ground_world + field_world, height_scale, strip, limit_degrees, rolling_limit_share):
        return field_world
    play_weight: np.ndarray = frame_builder.measure_play_fade_ratio(geometry)
    low_ratio: float = 0.0
    high_ratio: float = 1.0
    for _ in range(PLAY_RAISE_SOLVE_STEPS):
        middle_ratio: float = (low_ratio + high_ratio) * HALF_RATIO
        lowered_world: np.ndarray = lower_play_area_part(field_world, play_weight, middle_ratio)
        if is_edge_strip_within(ground_world + lowered_world, height_scale, strip, limit_degrees,
                                rolling_limit_share):
            low_ratio = middle_ratio
        else:
            high_ratio = middle_ratio
    return lower_play_area_part(field_world, play_weight, low_ratio)


def rasterize_held_ground(document: MapDocument) -> np.ndarray:
    """Stored land-route beds and channels (half width plus bank), which the frame keeps as it keeps protected ground:
    an earlier run frame, built over finished routes, stood under 263 of their 279 over-limit samples."""
    return (playability.rasterize_land_route_reach(document, clearance_world=0.0)
            | playability.rasterize_channel_reach(document, extra_banks=0.0))


def rasterize_base_vehicle_ground(document: MapDocument, provider: TemplateProvider) -> np.ndarray:
    """The playable ground a ground vehicle can cross within BASE_GROUND_HOLD_RADIUS_WORLD of each Team base, as the
    approach guard reads crossability; none without bases or a passability grid, where there is no ring to keep."""
    inputs: balance.BalanceInputs = balance.prepare(document, provider, playability.APPROACH_CLASS)
    held: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    if inputs.passability is None or inputs.block_count is None:
        return held
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(held.shape, dtype=np.float64) * shaping.CELL
    for _, _, base_x, base_y in inputs.starts:
        held |= np.hypot(grid_x - base_x, grid_y - base_y) <= BASE_GROUND_HOLD_RADIUS_WORLD
    crossable: np.ndarray = balance.crossable(inputs.passability, playability.APPROACH_CLASS, inputs.block_count > 0)
    return held & crossable & reference.build_playable_mask(document)


def low_pass_bound_line(line_world: np.ndarray) -> np.ndarray:
    """Heights along one playable bound averaged over BORDER_EDGE_LOWPASS_WORLD, the bound's ends held at their value."""
    half_window_cells: int = max(round(BORDER_EDGE_LOWPASS_WORLD * HALF_RATIO / shaping.CELL), 1)
    window_cells: int = 2 * half_window_cells + 1
    padded_world: np.ndarray = np.pad(line_world, half_window_cells, mode="edge")
    return np.convolve(padded_world, np.full(window_cells, 1.0 / window_cells), mode="valid")


def measure_border_lift(ground_world: np.ndarray, play_mask: np.ndarray, fade_world: float,
                        basin_table_world: float | None) -> BorderLift:
    """The play floor datum (the median flat open ground), each border vertex's distance out and the play edge's rise
    over the floor at its nearest bound vertex, for build_border_fill_world. basin_table_world is the water table on
    tier relief, None elsewhere."""
    floor_world: float = relief_profile.measure_floor_height_world(ground_world, play_mask)
    rows: np.ndarray = np.flatnonzero(play_mask.any(axis=1))
    cols: np.ndarray = np.flatnonzero(play_mask.any(axis=0))
    first_row: int = int(rows[0])
    last_row: int = int(rows[-1])
    first_col: int = int(cols[0])
    last_col: int = int(cols[-1])
    bound_world: np.ndarray = np.zeros_like(ground_world)
    for row in (first_row, last_row):
        bound_world[row, first_col:last_col + 1] = low_pass_bound_line(ground_world[row, first_col:last_col + 1])
    for col in (first_col, last_col):
        bound_world[first_row:last_row + 1, col] = low_pass_bound_line(ground_world[first_row:last_row + 1, col])
    row_indices: np.ndarray = np.arange(ground_world.shape[0])[:, None]
    col_indices: np.ndarray = np.arange(ground_world.shape[1])[None, :]
    nearest_rows: np.ndarray = np.clip(row_indices, first_row, last_row)
    nearest_cols: np.ndarray = np.clip(col_indices, first_col, last_col)
    nearest_bound_world: np.ndarray = bound_world[nearest_rows, nearest_cols]
    edge_rise_world: np.ndarray = np.where(play_mask, 0.0, np.clip(nearest_bound_world - floor_world, 0.0, None))
    outside_rows: np.ndarray = np.maximum.reduce((first_row - row_indices, row_indices - last_row,
                                                  np.zeros_like(row_indices)))
    outside_cols: np.ndarray = np.maximum.reduce((first_col - col_indices, col_indices - last_col,
                                                  np.zeros_like(col_indices)))
    outside_world: np.ndarray = np.hypot(outside_rows, outside_cols) * shaping.CELL
    bound_ground_world: np.ndarray = ground_world[nearest_rows, nearest_cols]
    is_open_to_basin: np.ndarray = (~play_mask & (bound_ground_world < basin_table_world)
                                    if basin_table_world is not None else np.zeros_like(play_mask))
    return BorderLift(play_mask, floor_world, bound_ground_world, edge_rise_world, outside_world, fade_world,
                      is_open_to_basin)


def build_border_fill_world(ground_world: np.ndarray, lift: BorderLift, seed: int) -> np.ndarray:
    """How far each border vertex stands under its least height, zero inside the play area: the frame lifts at least
    that much. The least height is the play edge's ground at the nearest bound vertex, fading to the floor datum over
    a seeded distance that wanders about lift.fade_world, and never under the floor datum (the border stood
    at 0 under a play floor of 13.5, and a River's table flooded 75.6 ha of it); within BORDER_EDGE_EASE_WORLD of the
    bound it eases in from the bound vertex's own ground."""
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(ground_world.shape, dtype=np.float64) * shaping.CELL
    wander: np.ndarray = terrain_noise.fbm(grid_x / BORDER_FADE_WANDER_SCALE_WORLD,
                                           grid_y / BORDER_FADE_WANDER_SCALE_WORLD, seed + SEED_OFFSET_BORDER_FADE)
    fade_world: np.ndarray = lift.fade_world * (1.0 + BORDER_FADE_WANDER_RATIO * wander)
    kept_rise_ratio: np.ndarray = 1.0 - relief_raster.smoothstep(lift.outside_world / fade_world)
    least_world: np.ndarray = lift.floor_world + lift.edge_rise_world * kept_rise_ratio
    ease_ratio: np.ndarray = relief_raster.smoothstep(lift.outside_world / BORDER_EDGE_EASE_WORLD)
    least_world = lift.bound_ground_world + (least_world - lift.bound_ground_world) * ease_ratio
    # lifted to the play floor, a sunk basin's edge became a straight dam the length of the map side;
    # shipped Dantooine's basin water runs out to the map edge.
    return np.where(lift.play_mask | lift.is_open_to_basin, 0.0, np.clip(least_world - ground_world, 0.0, None))


def list_outward_bound_faces(heights_world: np.ndarray, play: frame_builder.PlayRect) -> tuple[OutwardFace, ...]:
    """Per playable bound, the longest straight run of slope facing away from the play area within
    OUTWARD_FACE_REACH_WORLD outside it, when at least MIN_OUTWARD_FACE_LENGTH_WORLD long. Steepness, facing and gaps
    follow find_regular_shapes' slope bands; each line is read with its neighbours, as a face wanders across lines."""
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(heights_world, shaping.CELL)
    is_steep: np.ndarray = (np.degrees(np.arctan(np.hypot(gradient_x, gradient_y)))
                            > regularity.SLOPE_BAND_MIN_SLOPE_DEGREES)
    is_x_facing: np.ndarray = (np.degrees(np.arctan2(np.abs(gradient_y), np.abs(gradient_x)))
                               < regularity.SLOPE_BAND_AXIS_TOLERANCE_DEGREES)
    is_y_facing: np.ndarray = (np.degrees(np.arctan2(np.abs(gradient_x), np.abs(gradient_y)))
                               < regularity.SLOPE_BAND_AXIS_TOLERANCE_DEGREES)
    first_row: int = round(play.min_y / shaping.CELL)
    last_row: int = round(play.max_y / shaping.CELL)
    first_col: int = round(play.min_x / shaping.CELL)
    last_col: int = round(play.max_x / shaping.CELL)
    reach_cells: int = round(OUTWARD_FACE_REACH_WORLD / shaping.CELL)
    # Each strip's lines run outward from the bound, one row per cell out, along the bound's span.
    strips: dict[str, tuple[np.ndarray, int]] = {
        "south": ((is_steep & is_y_facing & (gradient_y > 0))[max(first_row - reach_cells, 0):first_row,
                                                             first_col:last_col + 1][::-1], first_col),
        "north": ((is_steep & is_y_facing & (gradient_y < 0))[last_row + 1:last_row + 1 + reach_cells,
                                                             first_col:last_col + 1], first_col),
        "west": ((is_steep & is_x_facing & (gradient_x > 0))[first_row:last_row + 1,
                                                            max(first_col - reach_cells, 0):first_col][:, ::-1].T,
                 first_row),
        "east": ((is_steep & is_x_facing & (gradient_x < 0))[first_row:last_row + 1,
                                                            last_col + 1:last_col + 1 + reach_cells].T, first_row)}
    faces: list[OutwardFace] = []
    for side, (facing, along_origin_cells) in strips.items():
        face: OutwardFace | None = find_longest_strip_run(side, facing, along_origin_cells)
        if face is not None and face.length_world >= MIN_OUTWARD_FACE_LENGTH_WORLD:
            faces.append(face)
    return tuple(faces)


def find_longest_strip_run(side: str, facing: np.ndarray, along_origin_cells: int) -> OutwardFace | None:
    """The longest run along any band of regularity.SLOPE_BAND_BOUNDS_LINES lines of facing cells (lines outward from
    the bound), split where a gap passes regularity.SLOPE_BAND_MAX_GAP_CELLS; None without facing cells."""
    half_band_lines: int = regularity.SLOPE_BAND_BOUNDS_LINES // 2
    longest: OutwardFace | None = None
    for line_index in range(facing.shape[0]):
        band_line: np.ndarray = facing[max(line_index - half_band_lines, 0):line_index + half_band_lines + 1].any(axis=0)
        occupied: np.ndarray = np.flatnonzero(band_line)
        if not occupied.size:
            continue
        splits: np.ndarray = np.flatnonzero(np.diff(occupied) > regularity.SLOPE_BAND_MAX_GAP_CELLS + 1) + 1
        for run in np.split(occupied, splits):
            face: OutwardFace = OutwardFace(side, float(along_origin_cells + run[0]) * shaping.CELL,
                                            float(along_origin_cells + run[-1]) * shaping.CELL,
                                            float(line_index + 1) * shaping.CELL)
            if longest is None or face.length_world > longest.length_world:
                longest = face
    return longest


def list_outward_face_warnings(faces: tuple[OutwardFace, ...]) -> list[str]:
    """One warning per outward face the chosen frame still leaves on a bound, every seed tried having one too."""
    return [f"A straight outward-facing slope {face.length_world:.0f} world units long stands "
            f"{face.distance_out_world:.0f} outside the {face.side} playable bound (along "
            f"{face.along_start_world:.0f}-{face.along_end_world:.0f}) on every seed tried; call frame_map with another "
            "seed, or move that bound off the high ground with set_playable_bounds and call frame_map again"
            for face in faces]


def list_bound_steps(heights_world: np.ndarray, ground_world: np.ndarray,
                     play: frame_builder.PlayRect) -> tuple[BoundStep, ...]:
    """Each playable bound along which the frame made a step steeper than BOUND_STEP_SLOPE_DEGREES across it, within
    BOUND_STEP_REACH_WORLD either side, on more than MAX_BOUND_STEP_SHARE_RATIO of its length. Steps the ground under
    the frame already had (relief heaps standing on a bound) are the relief's, not the frame's."""
    built_steps: dict[str, np.ndarray] = find_bound_step_stations(heights_world, play)
    ground_steps: dict[str, np.ndarray] = find_bound_step_stations(ground_world, play)
    shares: dict[str, float] = {side: float(np.mean(built_steps[side] & ~ground_steps[side])) for side in built_steps}
    return tuple(BoundStep(side, share) for side, share in shares.items() if share > MAX_BOUND_STEP_SHARE_RATIO)


def find_bound_step_stations(heights_world: np.ndarray, play: frame_builder.PlayRect) -> dict[str, np.ndarray]:
    """Per playable bound, which stations along it have a step steeper than BOUND_STEP_SLOPE_DEGREES across it within
    BOUND_STEP_REACH_WORLD either side."""
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(heights_world, shaping.CELL)
    is_step_across_x: np.ndarray = np.degrees(np.arctan(np.abs(gradient_x))) > BOUND_STEP_SLOPE_DEGREES
    is_step_across_y: np.ndarray = np.degrees(np.arctan(np.abs(gradient_y))) > BOUND_STEP_SLOPE_DEGREES
    rows: slice = slice(round(play.min_y / shaping.CELL), round(play.max_y / shaping.CELL) + 1)
    cols: slice = slice(round(play.min_x / shaping.CELL), round(play.max_x / shaping.CELL) + 1)
    reach_cells: int = round(BOUND_STEP_REACH_WORLD / shaping.CELL)
    return {"west": is_step_across_x[rows, cols.start - reach_cells:cols.start + reach_cells + 1].any(axis=1),
            "east": is_step_across_x[rows, cols.stop - 1 - reach_cells:cols.stop + reach_cells].any(axis=1),
            "south": is_step_across_y[rows.start - reach_cells:rows.start + reach_cells + 1, cols].any(axis=0),
            "north": is_step_across_y[rows.stop - 1 - reach_cells:rows.stop + reach_cells, cols].any(axis=0)}


def list_bound_step_warnings(steps: tuple[BoundStep, ...]) -> list[str]:
    """One warning per bound step the chosen frame still leaves, every seed tried having a face or step too."""
    return [f"The frame leaves a step steeper than {BOUND_STEP_SLOPE_DEGREES:g} degrees across the {step.side} "
            f"playable bound along {step.share_ratio:.0%} of it on every seed tried; call frame_map with another seed, "
            "or move that bound with set_playable_bounds and call frame_map again" for step in steps]


def measure_playable_edge_inset_world(play: frame_builder.PlayRect, x_world: float, y_world: float) -> float:
    """A point's distance inside the playable rectangle from its nearest edge; negative outside it."""
    return min(x_world - play.min_x, play.max_x - x_world, y_world - play.min_y, play.max_y - y_world)


def list_stored_exit_gaps(document: MapDocument, play: frame_builder.PlayRect) -> tuple[frame_builder.OpenGap, ...]:
    """A gap at each river mouth and rim-exit trail end: every stored channel or land-route end within
    STORED_EXIT_END_REACH_WORLD of the playable edge, as wide as the path with its banks. an earlier run hand-set gaps at the
    river mouths were 240-380 wide over a 490 channel, and the frame raised the river's banks."""
    extent_x: float = (document.heights.shape[1] - 1) * shaping.CELL
    extent_y: float = (document.heights.shape[0] - 1) * shaping.CELL
    gaps: list[frame_builder.OpenGap] = []
    for path in document.sidecar.paths:
        is_channel: bool = path.recipe.kind == paths.CORRIDOR_KIND and path.recipe.carve > 0
        if not (is_channel or paths.is_land_route(path.recipe)) or not path.points:
            continue
        width_world: float = path.recipe.width + 2 * path.recipe.bank
        for end_x, end_y in (path.points[0][:2], path.points[-1][:2]):
            if measure_playable_edge_inset_world(play, end_x, end_y) <= STORED_EXIT_END_REACH_WORLD:
                gaps.append(frame_builder.OpenGap(measure_perimeter_position(extent_x, extent_y, end_x, end_y),
                                                  width_world))
    return tuple(gaps)


def list_routes_pushed_over_limit(before: tuple[playability.RouteSlopeRun, ...],
                                  after: tuple[playability.RouteSlopeRun, ...]) -> list[str]:
    """One warning per stored route the frame left with more over-limit runs than it had."""
    warnings: list[str] = []
    for path_name in sorted({run.path_name for run in after}):
        runs: list[playability.RouteSlopeRun] = [run for run in after if run.path_name == path_name]
        if len(runs) <= sum(run.path_name == path_name for run in before):
            continue
        steepest: playability.RouteSlopeRun = max(runs, key=lambda run: run.peak_slope_degrees)
        warnings.append(f"The frame pushed stored route {path_name!r} over the climb limit "
                        f"({steepest.peak_slope_degrees:.1f} degrees at "
                        f"{[round(value) for value in steepest.position_world]}); rebuild the frame with an open_gaps "
                        "entry there or regrade_route it.")
    return warnings


def measure_relief_terms(ground_world: np.ndarray, field_world: np.ndarray, mask: np.ndarray) -> ReliefTerms:
    """The census neighbour-relief sums for ground plus a scaled field, over neighbour pairs inside the mask."""
    ground_steps: list[np.ndarray] = []
    field_steps: list[np.ndarray] = []
    for axis in (0, 1):
        pair_mask: np.ndarray = (mask[:-1] & mask[1:]) if axis == 0 else (mask[:, :-1] & mask[:, 1:])
        ground_steps.append(np.diff(ground_world, axis=axis)[pair_mask])
        field_steps.append(np.diff(field_world, axis=axis)[pair_mask])
    ground_step: np.ndarray = np.concatenate(ground_steps)
    field_step: np.ndarray = np.concatenate(field_steps)
    return ReliefTerms(float(np.mean(ground_step ** 2)), float(np.mean(ground_step * field_step)),
                       float(np.mean(field_step ** 2)))


def solve_height_ratio(ground_world: np.ndarray, relief_world: np.ndarray, play_mask: np.ndarray,
                       target_relief_ratio: float) -> float:
    """The hill height ratio whose rim relief is target_relief_ratio times the playable relief, within bounds.

    The frame is ground + ratio * relief, so both reliefs have closed-form sums in the ratio; their quotient rises
    with it, so a bisection finds it without building trial maps. One (hills at the interior's own height) when
    those are already rugged enough, the cap when even that falls short.
    """
    rim: ReliefTerms = measure_relief_terms(ground_world, relief_world, ~play_mask)
    playable: ReliefTerms = measure_relief_terms(ground_world, relief_world, play_mask)
    low_ratio: float = 1.0
    high_ratio: float = MAX_HILL_HEIGHT_RATIO
    for _ in range(HEIGHT_RATIO_SOLVE_STEPS):
        middle_ratio: float = (low_ratio + high_ratio) * HALF_RATIO
        relief_ratio: float = rim.measure_rms(middle_ratio) / max(playable.measure_rms(middle_ratio),
                                                                  np.finfo(np.float64).tiny)
        if relief_ratio < target_relief_ratio:
            low_ratio = middle_ratio
        else:
            high_ratio = middle_ratio
    return (low_ratio + high_ratio) * HALF_RATIO


def blend_field(document: MapDocument, ground: np.ndarray, field_world: np.ndarray) -> np.ndarray:
    """The heights the field would write over the frame ground, protected vertices kept as the document keeps them."""
    full: tuple[slice, slice] = (slice(0, ground.shape[0]), slice(0, ground.shape[1]))
    target_world: np.ndarray = ground.astype(np.float64) * document.height_scale + field_world
    window: shaping.Window = shaping.Window(*full, (field_world > 0).astype(np.float32), target_world)
    blended: np.ndarray
    blended, _ = shaping.blend(ground, window, document.height_scale)
    protected: np.ndarray | None = document.protected
    if protected is not None:
        blended = np.where(protected, document.heights, blended)
    return blended


def view_trial_heights(document: MapDocument, heights: np.ndarray) -> MapDocument:
    return cast(MapDocument, HeightsView(heights, document.height_scale, document.playable_bounds(),
                                         document.passability, census.read_rim_water_level_world(document),
                                         tuple(document.objects)))


def measure_band_very_steep_share(heights_world: np.ndarray, height_scale: float, play_mask: np.ndarray) -> float:
    slopes: np.ndarray = slope_rule.slope_plane(heights_world / height_scale)
    return float(np.mean(slopes[~play_mask] > census.RIM_VERY_STEEP_SLOPE_DEGREES))


def find_range_misses(values: dict[str, float], ranges: dict[str, MetricRange]) -> tuple[FrameMiss, ...]:
    misses: list[FrameMiss] = []
    for name, metric_range in ranges.items():
        value: float = values[name]
        below_hint: str
        above_hint: str
        below_hint, above_hint = METRIC_MISS_HINTS[name]
        if metric_range.minimum is not None and value < metric_range.minimum:
            misses.append(FrameMiss(f"{name} {value:.3f} below shipped minimum {metric_range.minimum:.3f}", below_hint))
        if metric_range.maximum is not None and value > metric_range.maximum:
            misses.append(FrameMiss(f"{name} {value:.3f} above shipped maximum {metric_range.maximum:.3f}", above_hint))
    return tuple(misses)


def find_area_target_miss(profile: census.RimProfile, area_target_ratio: float) -> tuple[FrameMiss, ...]:
    area_ratio: float = profile["rim_area_share"]
    error_ratio: float = abs(area_ratio - area_target_ratio) / area_target_ratio
    if error_ratio <= RIM_AREA_TARGET_TOLERANCE_RATIO:
        return ()
    # Calibration already bisected the hill size, so a remaining shortfall means the band is saturated.
    direction: str = "lower" if area_ratio < area_target_ratio else "raise"
    return (FrameMiss(f"rim_area_share {area_ratio:.4f} misses target {area_target_ratio:.4f} by {error_ratio:.0%} "
                      f"(tolerance {RIM_AREA_TARGET_TOLERANCE_RATIO:.0%})",
                      f"{direction} rim_area_target toward {area_ratio:.3f}"),)


def find_rim_shape_misses(document: MapDocument, trial: FrameTrial) -> tuple[FrameMiss, ...]:
    """find_regular_shapes height-contour findings that touch the new frame; each would be flagged after the write."""
    findings: list[regularity.Finding] = regularity.find_height_contour_shapes(
        trial.heights.astype(np.float64) * document.height_scale)
    misses: list[FrameMiss] = []
    for finding in findings:
        minimum: list[float]
        maximum: list[float]
        minimum, maximum = finding["location"]["bounding_box_world_units"]
        rows: slice = slice(math.floor(minimum[1] / shaping.CELL), math.ceil(maximum[1] / shaping.CELL) + 1)
        cols: slice = slice(math.floor(minimum[0] / shaping.CELL), math.ceil(maximum[0] / shaping.CELL) + 1)
        if not trial.field_world[rows, cols].any():
            continue
        length_world: float = finding["size"].get("length_world_units", 0.0)
        misses.append(FrameMiss(f"{finding['kind']} on {finding['layer']} ({length_world:.0f} world units) near "
                                f"{[round(value) for value in minimum]}..{[round(value) for value in maximum]}",
                                SHAPE_HINT))
    return tuple(misses)


def has_variation_margin(profile: census.RimProfile, ranges: dict[str, MetricRange]) -> bool:
    for name in ("rim_width_variation_ratio", "rim_height_variation_ratio"):
        minimum: float | None = ranges[name].minimum
        if minimum is not None and profile[name] < minimum * (1 + VARIATION_SAFETY_MARGIN_RATIO):
            return False
    return True


def run_trial(document: MapDocument, ground: np.ndarray, play_mask: np.ndarray, request: frame_builder.FrameRequest,
              geometry: frame_builder.MapGeometry, layout: frame_builder.FrameLayout, scale_ratio: float,
              area_target_ratio: float, limits: FrameLimits, provider: TemplateProvider | None = None) -> FrameTrial:
    spur_field: np.ndarray = frame_builder.build_spur_field(geometry, layout, scale_ratio)
    ground_world: np.ndarray = ground.astype(np.float64) * document.height_scale
    frame_reference: FrameReference | None = limits.frame_reference
    height_ratio: float = 1.0
    relief_world: np.ndarray | None = None
    if request.frame_type == "mountain":
        relief_world = frame_builder.build_hill_relief_field(geometry, layout, scale_ratio, spur_field)
        # The height is solved on the hills as they will stand: confined to the edge strip, over the filled border.
        solved_relief_world: np.ndarray = frame_builder.confine_to_edge_strip(geometry, relief_world)
        filled_world: np.ndarray = ground_world + limits.border_fill_world
        height_ratio = solve_height_ratio(filled_world, solved_relief_world, play_mask,
                                          choose_target_relief_ratio(frame_reference))

    def build_field(ratio: float, bench_ratio: float) -> np.ndarray:
        return frame_builder.build_frame_field(request.frame_type, geometry, layout, scale_ratio, spur_field, ratio,
                                               relief_world, request.seed, limits.held, limits.border_fill_world,
                                               bench_ratio)

    bench_ratio: float = 0.0
    field_world: np.ndarray
    if request.frame_type == "mountain":
        # Benched at the relief-solved height; the reference cap below keeps that bench ratio while it lowers the hills.
        bench_ratio, field_world = solve_bench_ratio(lambda bench: build_field(height_ratio, bench), ground_world,
                                                     document.height_scale, limits)
    else:
        field_world = build_field(height_ratio, bench_ratio)
    if request.frame_type == "mountain" and frame_reference is not None:
        height_ratio, field_world = cap_height_ratio(lambda ratio: build_field(ratio, bench_ratio), ground_world,
                                                     play_mask, limits.unchanneled_play_mask, height_ratio,
                                                     frame_reference)
    if request.frame_type == "mountain":
        # Read at the height the hills will stand at: the relief-solved height stood far steeper than the capped one.
        bench_ratio, field_world = cap_bench_ratio(lambda bench: build_field(height_ratio, bench), ground_world,
                                                   document.height_scale, limits, bench_ratio, field_world)
    if frame_reference is not None:
        field_world = cap_edge_strip_slope(field_world, ground_world, document.height_scale, play_mask, geometry,
                                           frame_reference)
    border_slope_bands: tuple[SlopeBandShares, ...] = measure_border_slope_bands(
        ground_world + field_world, document.height_scale, limits.border_zones)
    heights: np.ndarray = blend_field(document, ground, field_world)
    profile: census.RimProfile = census.measure_rim_profile(view_trial_heights(document, heights), provider,
                                                            limits.reads_rim_rise_locally)
    frame_steep_share: float = measure_band_very_steep_share(field_world, document.height_scale, play_mask)
    # Steepness the frame did not make (river cuts, plates, the agent's own cliffs) is reported, not refused.
    checked_values: dict[str, float] = {**profile, "rim_very_steep_share": frame_steep_share}
    ranges: dict[str, MetricRange] = COHORT_RANGES[request.frame_type]
    cohort_misses: tuple[FrameMiss, ...] = find_range_misses(checked_values, ranges)
    # An area outside the cohort already names its fix; a second, contradictory target hint would only confuse.
    is_area_in_cohort: bool = not find_range_misses(checked_values, {"rim_area_share": ranges["rim_area_share"]})
    target_misses: tuple[FrameMiss, ...] = find_area_target_miss(profile, area_target_ratio) if is_area_in_cohort else ()
    misses: tuple[FrameMiss, ...] = cohort_misses + target_misses + find_range_misses(checked_values, COVERAGE_RANGES)
    error_ratio: float = abs(profile["rim_area_share"] - area_target_ratio) / area_target_ratio
    return FrameTrial(request, layout, height_ratio, field_world, spur_field > 0, heights, profile, frame_steep_share,
                      misses, error_ratio, bench_ratio, border_slope_bands)


def calibrate_layout(document: MapDocument, ground: np.ndarray, play_mask: np.ndarray,
                     request: frame_builder.FrameRequest,
                     geometry: frame_builder.MapGeometry, layout: frame_builder.FrameLayout,
                     area_target_ratio: float, limits: FrameLimits,
                     provider: TemplateProvider | None = None) -> FrameTrial:
    """Bisect the hill size (or shelf depth) scale until the rim area share meets the target; a mountain trial still
    over a border zone's steep cap is then widened (widen_layout)."""
    is_plateau: bool = request.frame_type == "plateau"
    low_ratio: float = MIN_PLATEAU_SCALE_RATIO if is_plateau else frame_builder.MIN_MASS_SCALE_RATIO
    high_ratio: float = MAX_PLATEAU_SCALE_RATIO if is_plateau else frame_builder.MAX_MASS_SCALE_RATIO
    best: FrameTrial | None = None
    best_scale_ratio: float = low_ratio
    for _ in range(CALIBRATION_STEPS):
        middle_ratio: float = (low_ratio + high_ratio) * HALF_RATIO
        trial: FrameTrial = run_trial(document, ground, play_mask, request, geometry, layout, middle_ratio,
                                      area_target_ratio, limits, provider)
        if best is None or (len(trial.misses), trial.area_error_ratio) < (len(best.misses), best.area_error_ratio):
            best, best_scale_ratio = trial, middle_ratio
        if trial.profile["rim_area_share"] < area_target_ratio:
            low_ratio = middle_ratio
        else:
            high_ratio = middle_ratio
    assert best is not None, "calibration runs at least one trial"
    if request.frame_type != "mountain" or is_steep_within_caps(best.border_slope_bands, limits.border_steep_caps):
        return best
    return widen_layout(document, ground, play_mask, request, geometry, layout, area_target_ratio, limits, provider,
                        best, best_scale_ratio)


def measure_steep_excess_share(trial: FrameTrial, limits: FrameLimits) -> float:
    """How far the trial's border zones stand over their steep caps, summed over the zones."""
    return sum(max(band.steep_share - cap, 0.0)
               for band, cap in zip(trial.border_slope_bands, limits.border_steep_caps, strict=True))


def widen_layout(document: MapDocument, ground: np.ndarray, play_mask: np.ndarray,
                 request: frame_builder.FrameRequest, geometry: frame_builder.MapGeometry,
                 layout: frame_builder.FrameLayout, area_target_ratio: float, limits: FrameLimits,
                 provider: TemplateProvider | None, calibrated: FrameTrial, calibrated_scale_ratio: float) -> FrameTrial:
    """The calibrated trial's hills widened, in WIDENING_STEPS even steps up to MAX_WIDENED_MASS_SCALE_RATIO, to the
    first scale ratio whose trial keeps every border zone under its steep cap with no more misses, its rim relief
    within RELIEF_TARGET_SLACK_RATIO of the relief target and no outward face or step on a bound; else the trial under
    the caps with the most relief, one without a face or step first; else the trial (the calibrated one included)
    standing least over the caps.

    run_trial re-solves the height at each scale, so a wider hill keeps the rise the reference cap allows while its
    flanks soften, and the rim area grows only slowly (scale 0.89 -> 1.6 took the area 0.146 -> 0.160 and
    the steep share 0.29 -> 0.15 nearest the bounds at relief 0.85; flattening to the same steep share left 0.77).
    Relief is not monotone in the scale (benches add risers as hills widen), so the steps are walked, not bisected."""
    relief_floor_ratio: float = (choose_target_relief_ratio(limits.frame_reference)
                                 * (1 - RELIEF_TARGET_SLACK_RATIO))
    ground_world: np.ndarray = ground.astype(np.float64) * document.height_scale
    # Trials under the caps, each with whether it leaves an outward face or a step on a bound.
    within_caps: list[tuple[bool, FrameTrial]] = []
    candidates: list[FrameTrial] = [calibrated]
    for scale_ratio in np.linspace(calibrated_scale_ratio, MAX_WIDENED_MASS_SCALE_RATIO, WIDENING_STEPS + 1)[1:]:
        trial: FrameTrial = run_trial(document, ground, play_mask, request, geometry, layout, float(scale_ratio),
                                      area_target_ratio, limits, provider)
        if len(trial.misses) > len(calibrated.misses):
            continue
        candidates.append(trial)
        if not is_steep_within_caps(trial.border_slope_bands, limits.border_steep_caps):
            continue
        # Wider hill feet can reach a bound and stand as a step there, which search_layouts would redraw.
        bounded: FrameTrial = read_bound_defects(document, trial, ground_world, geometry.play, limits)
        has_bound_defect: bool = bool(bounded.outward_faces or bounded.bound_steps)
        if trial.profile["rim_relief_ratio"] >= relief_floor_ratio and not has_bound_defect:
            return trial
        within_caps.append((has_bound_defect, trial))
    if within_caps:
        return min(within_caps, key=lambda defect_and_trial: (
            defect_and_trial[0], -defect_and_trial[1].profile["rim_relief_ratio"]))[1]
    return min(candidates, key=lambda trial: measure_steep_excess_share(trial, limits))


def search_frame(context: AgentContext, ground: np.ndarray, request: frame_builder.FrameRequest,
                 play: frame_builder.PlayRect, play_mask: np.ndarray, area_target_ratio: float,
                 hill_height_world: float, limits: FrameLimits) -> tuple[FrameTrial, int]:
    """Masses kept to the border band when some layout there passes every check; masses straddling the playable edge
    only when the band cannot hold the rim target."""
    band_trial: FrameTrial
    band_attempts: int
    band_trial, band_attempts = search_layouts(context, ground, replace(request, keeps_to_band=True), play,
                                               play_mask, area_target_ratio, hill_height_world, limits)
    if not band_trial.misses:
        return band_trial, band_attempts
    edge_trial: FrameTrial
    edge_attempts: int
    edge_trial, edge_attempts = search_layouts(context, ground, replace(request, keeps_to_band=False), play,
                                               play_mask, area_target_ratio, hill_height_world, limits)
    is_edge_better: bool = ((len(edge_trial.misses), edge_trial.area_error_ratio)
                            < (len(band_trial.misses), band_trial.area_error_ratio))
    return edge_trial if is_edge_better else band_trial, band_attempts + edge_attempts


def read_bound_defects(document: MapDocument, trial: FrameTrial, ground_world: np.ndarray,
                       play: frame_builder.PlayRect, limits: FrameLimits) -> FrameTrial:
    """The trial with its outward faces and bound steps read (search_layouts redraws on either)."""
    trial_world: np.ndarray = trial.heights.astype(np.float64) * document.height_scale
    # Only the reference's edge-strip cap lowers the play-area part into a step on a bound; without one the hills keep
    # their own feet across it.
    bound_steps: tuple[BoundStep, ...] = (() if limits.frame_reference is None
                                          else list_bound_steps(trial_world, ground_world, play))
    return replace(trial, outward_faces=list_outward_bound_faces(trial_world, play), bound_steps=bound_steps)


def search_layouts(context: AgentContext, ground: np.ndarray, request: frame_builder.FrameRequest,
                   play: frame_builder.PlayRect, play_mask: np.ndarray, area_target_ratio: float,
                   hill_height_world: float, limits: FrameLimits) -> tuple[FrameTrial, int]:
    """The first seeded layout passing every census bound and the rim shape check with margin and leaving no outward
    face or step on a bound; else the first passing one with only a step, then with a face (frame_map warns of
    either), else the best one. Each seed draws its own border fill, so the next seed moves the fill's foot as well as the
    masses."""
    document: MapDocument = context.document
    markers: tuple[tuple[float, float], ...] = list_marker_points(context)
    ranges: dict[str, MetricRange] = COHORT_RANGES[request.frame_type]
    ground_world: np.ndarray = ground.astype(np.float64) * document.height_scale
    best: FrameTrial | None = None
    first_stepped: FrameTrial | None = None
    first_faced: FrameTrial | None = None
    attempt: int = 0
    for attempt in range(1, LAYOUT_ATTEMPTS + 1):
        if context.check_cancelled is not None:
            context.check_cancelled()
        attempt_request: frame_builder.FrameRequest = replace(
            request, seed=request.seed + (attempt - 1) * SEED_STRIDE_PER_ATTEMPT)
        attempt_limits: FrameLimits = replace(limits, border_fill_world=build_border_fill_world(
            ground_world, limits.border_lift, attempt_request.seed))
        geometry: frame_builder.MapGeometry = frame_builder.describe_geometry(
            document.heights.shape, play, attempt_request.seed)
        layout: frame_builder.FrameLayout = frame_builder.plan_frame(
            attempt_request, geometry, markers, MARKER_CLEARANCE_WORLD, hill_height_world)
        trial: FrameTrial = calibrate_layout(document, ground, play_mask, attempt_request, geometry, layout,
                                             area_target_ratio, attempt_limits, context.provider)
        # The contour trace is the slowest check, so it only runs on trials that already pass the metrics.
        if not trial.misses:
            trial = replace(trial, misses=find_rim_shape_misses(document, trial))
        if not trial.misses and has_variation_margin(trial.profile, ranges):
            trial = read_bound_defects(document, trial, ground_world, play, limits)
            if not trial.outward_faces and not trial.bound_steps:
                return trial, attempt
            if trial.outward_faces:
                first_faced = first_faced or trial
            else:
                first_stepped = first_stepped or trial
        if best is None or (len(trial.misses), trial.area_error_ratio) < (len(best.misses), best.area_error_ratio):
            best = trial
    assert best is not None, "the search runs at least one attempt"
    return first_stepped or first_faced or best, attempt


def paint_rock_faces(document: MapDocument, changed: np.ndarray, slot: int) -> int:
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if slot >= len(names) or not names[slot]:
        raise AgentToolError(f"texture slot {slot} has no texture name or is out of range")
    if fields.read_value(document, "terrain.layer_lock", {"slot": slot}):
        raise AgentToolError(f"Slot {slot} is locked")
    steep: np.ndarray = changed & (slope_rule.slope_plane(document.heights) > census.CLIFF_SLOPE_DEGREES)
    full: tuple[slice, slice] = (slice(0, steep.shape[0]), slice(0, steep.shape[1]))
    window: shaping.Window = shaping.Window(*full, steep.astype(np.float32), np.zeros(steep.shape))
    try:
        return brushes.fill_window(document, window, "layers", slot, label="Frame rock faces")
    except brushes.BrushRefused as error:
        raise AgentToolError(str(error)) from error


def describe_layout(geometry_extent: tuple[float, float], layout: frame_builder.FrameLayout,
                    frame_type: str) -> dict[str, object]:
    perimeter_world: float = frame_builder.measure_perimeter_world(*geometry_extent)
    masses: list[dict[str, object]] = [] if frame_type == "plateau" else [
        {"perimeter_start_world_units": round(mass.start_world),
         "perimeter_end_world_units": round((mass.start_world + mass.length_world) % perimeter_world),
         "peak_world_units": round(mass.peak_world)}
        for mass in layout.masses]
    spurs: list[dict[str, object]] = [
        {"points": [[round(x), round(y)] for x, y in spur.points], "root_height_world_units": round(spur.root_height_world),
         "reaches_play_area": spur.reaches_play_area} for spur in layout.spurs]
    gaps: list[list[int]] = [] if frame_type == "plateau" else [[round(x), round(y)] for x, y in layout.gap_centres]
    return {"masses": masses, "hill_count": 0 if frame_type == "plateau" else len(layout.hills),
            "spurs": spurs, "gap_centres": gaps,
            "plateau_height_world_units": round(layout.plateau_height_world) if frame_type == "plateau" else None}


def measure_perimeter_position(extent_x: float, extent_y: float, point_x_world: float, point_y_world: float) -> float:
    """The perimeter position (counter-clockwise from (0, 0)) of the map edge nearest a point."""
    x_world: float = float(np.clip(point_x_world, 0., extent_x))
    y_world: float = float(np.clip(point_y_world, 0., extent_y))
    distances: tuple[float, ...] = (y_world, extent_x - x_world, extent_y - y_world, x_world)
    positions: tuple[float, ...] = (x_world, extent_x + y_world, extent_x + extent_y + extent_x - x_world,
                                    frame_builder.measure_perimeter_world(extent_x, extent_y) - y_world)
    return positions[int(np.argmin(distances))]


def list_uncovered_stretches(document: MapDocument, heights: np.ndarray, provider: TemplateProvider | None,
                             budget: tools_review.OutsideBoundsBudget | None,
                             reads_rim_rise_locally: bool) -> list[UncoveredStretch]:
    """Runs of the playable edge with no raised, wet or built border on these heights, each with the fill that would
    cover it."""
    covered: np.ndarray
    positions_world: np.ndarray
    covered, positions_world = census.measure_rim_coverage_samples(view_trial_heights(document, heights), provider,
                                                                   reads_rim_rise_locally)
    extent_x: float = (document.heights.shape[1] - 1) * shaping.CELL
    extent_y: float = (document.heights.shape[0] - 1) * shaping.CELL
    # Start the cyclic samples on a covered one so no run is split across the array seam.
    shift: int = int(np.argmax(covered))
    uncovered: np.ndarray = ~np.roll(covered, -shift)
    positions_world = np.roll(positions_world, -shift, axis=0)
    changes: np.ndarray = np.diff(np.concatenate(([0], uncovered.astype(np.int8), [0])))
    runs: list[tuple[int, int]] = [
        (int(start), int(stop)) for start, stop in zip(np.flatnonzero(changes > 0), np.flatnonzero(changes < 0))
        if float(stop - start) * shaping.CELL >= MIN_DRESSED_STRETCH_WORLD]
    fill_counts: list[int | None] = allot_fill_counts([float(stop - start) * shaping.CELL for start, stop in runs],
                                                      budget)
    fill_types: list[str] = ([] if budget is None else
                             [type_name for type_name, _ in budget.reference_type_counts[:FILL_TYPE_COUNT]])
    stretches: list[UncoveredStretch] = []
    for (start, stop), fill_count in zip(runs, fill_counts):
        perimeter_start_world: float = measure_perimeter_position(extent_x, extent_y, *positions_world[start])
        perimeter_end_world: float = measure_perimeter_position(extent_x, extent_y, *positions_world[stop - 1])
        suggested_fill: str = (f"scatter_objects preset forest_stand with allow_outside_playable, or water, along "
                               f"perimeter {perimeter_start_world:.0f}-{perimeter_end_world:.0f}")
        if fill_count is not None:
            suggested_fill += (f"; at most {fill_count} objects (density_per_hectare = {fill_count} / the polygon's "
                               f"hectares), the reference's outside types {', '.join(fill_types)}")
        stretches.append({
            "start_world_units": positions_world[start].tolist(), "end_world_units": positions_world[stop - 1].tolist(),
            "perimeter_start_world_units": round(perimeter_start_world),
            "perimeter_end_world_units": round(perimeter_end_world),
            "length_world_units": float(stop - start) * shaping.CELL, "fill_count": fill_count,
            "fill_types": fill_types, "suggested_fill": suggested_fill})
    return stretches


def allot_fill_counts(lengths_world: list[float],
                      budget: tools_review.OutsideBoundsBudget | None) -> list[int | None]:
    """Each stretch's share of the outside-bounds budget: the reference's outside objects per length of playable edge
    times its length, all scaled down by one ratio when together they would pass what the budget has left."""
    if budget is None:
        return [None] * len(lengths_world)
    wanted_counts: list[float] = [budget.reference_count_per_world * length_world for length_world in lengths_world]
    wanted_total: float = sum(wanted_counts)
    scale_ratio: float = min(1.0, budget.left_count / wanted_total) if wanted_total else 1.0
    return [math.floor(wanted_count * scale_ratio) for wanted_count in wanted_counts]


def count_frame_fill_reserve(document: MapDocument, provider: TemplateProvider | None,
                             budget: tools_review.OutsideBoundsBudget) -> int:
    """The objects frame_map's fill counts claim on the map as it stands, which generate_woodland's outer margin
    leaves to them."""
    stretches: list[UncoveredStretch] = list_uncovered_stretches(document, document.heights, provider, budget,
                                                                 census.is_rim_rise_read_locally(document))
    return sum(stretch["fill_count"] or 0 for stretch in stretches)


def read_open_gaps(document: MapDocument, entries: list[OpenGapInput]) -> tuple[frame_builder.OpenGap, ...]:
    extent_x: float = (document.heights.shape[1] - 1) * shaping.CELL
    extent_y: float = (document.heights.shape[0] - 1) * shaping.CELL
    perimeter_world: float = frame_builder.measure_perimeter_world(extent_x, extent_y)
    gaps: list[frame_builder.OpenGap] = []
    for entry in entries:
        if ("perimeter_world_units" in entry) == ("point" in entry):
            raise AgentToolError("Each open_gaps entry needs exactly one of perimeter_world_units or point")
        position_world: float = (measure_perimeter_position(extent_x, extent_y, *entry["point"][:2]) if "point" in entry
                                 else float(entry["perimeter_world_units"]))
        gaps.append(frame_builder.OpenGap(position_world % perimeter_world,
                                          float(entry.get("width_world_units", DEFAULT_OPEN_GAP_WIDTH_WORLD))))
    return tuple(gaps)


def frame_request_from(document: MapDocument, arguments: FrameMapArguments) -> frame_builder.FrameRequest:
    frame_type: str = arguments["frame_type"]
    mass_count: int = arguments.get("mass_count", choose_mass_count(document))
    default_spurs: int = (mass_count + DEFAULT_MOUNTAIN_EXTRA_SPURS if frame_type in LOBED_MASS_FRAME_TYPES
                          else DEFAULT_PLATEAU_SPUR_COUNT)
    spur_count: int = arguments.get("spur_count", default_spurs)
    gap_count: int = arguments.get("gap_count", mass_count)
    # Each mountain mass reaches into the play area at least once; that is what separates a frame from a tray.
    if frame_type in LOBED_MASS_FRAME_TYPES and spur_count < mass_count:
        raise AgentToolError(f"spur_count {spur_count} is below mass_count {mass_count}; every mass needs a spur, "
                             f"so raise spur_count to at least {mass_count}")
    if gap_count > mass_count:
        raise AgentToolError(f"gap_count {gap_count} exceeds mass_count {mass_count}; gaps lie between masses, "
                             f"so lower gap_count to at most {mass_count}")
    # Every shipped mountain border leaves part of the edge low; a closed ring cannot reach their variation.
    if frame_type in LOBED_MASS_FRAME_TYPES and gap_count < 1:
        raise AgentToolError("gap_count 0 closes the mountain ring, which no shipped mountain border does; "
                             "raise gap_count to at least 1")
    return frame_builder.FrameRequest(cast(frame_builder.BuiltFrameType, frame_type), mass_count, spur_count,
                                      gap_count, arguments.get("seed", DEFAULT_SEED),
                                      read_open_gaps(document, cast(list[OpenGapInput], arguments.get("open_gaps", []))))


def read_area_target(frame_type: str, arguments: FrameMapArguments, play_mask: np.ndarray,
                     frame_reference: FrameReference | None) -> float:
    area_range: MetricRange = COHORT_RANGES[frame_type]["rim_area_share"]
    default_ratio: float = DEFAULT_PLATEAU_AREA_TARGET_RATIO
    if frame_reference is not None:
        # The reference's own raised area: a rim capped to the reference's height cannot fill a taller rim's area.
        default_ratio = float(np.clip(frame_reference.rim_area_share, area_range.minimum or 0.0,
                                      area_range.maximum or 1.0))
    elif frame_type in LOBED_MASS_FRAME_TYPES:
        band_share_ratio: float = float(np.mean(~play_mask))
        default_ratio = float(np.clip(band_share_ratio * DEFAULT_MOUNTAIN_BAND_FILL_RATIO,
                                      MIN_DEFAULT_MOUNTAIN_AREA_TARGET_RATIO, MAX_DEFAULT_MOUNTAIN_AREA_TARGET_RATIO))
    target_ratio: float = arguments.get("rim_area_target", default_ratio)
    if area_range.minimum is not None and target_ratio < area_range.minimum:
        raise AgentToolError(f"rim_area_target {target_ratio:g} is below the shipped {frame_type} minimum "
                             f"{area_range.minimum:.3f}; raise rim_area_target to at least that")
    if area_range.maximum is not None and target_ratio > area_range.maximum:
        raise AgentToolError(f"rim_area_target {target_ratio:g} is above the shipped {frame_type} maximum "
                             f"{area_range.maximum:.3f}; lower rim_area_target to at most that")
    return target_ratio


def describe_metrics(trial: FrameTrial, frame_type: str) -> dict[str, FrameMetric]:
    values: dict[str, float] = {**trial.profile, "rim_very_steep_share": trial.frame_very_steep_share}
    ranges: dict[str, MetricRange] = {**COHORT_RANGES[frame_type], **COVERAGE_RANGES}
    return {name: {"value": round(float(values[name]), 4), "shipped_minimum": metric_range.minimum,
                   "shipped_maximum": metric_range.maximum} for name, metric_range in ranges.items()}


def describe_relief(document: MapDocument, ground: FrameGround, interior: InteriorRelief | None,
                    trial: FrameTrial, play_mask: np.ndarray) -> dict[str, object]:
    """The interior that sized the rim, the rim's rise over it, and steepness the frame did not make."""
    rise_world: float = census.measure_rim_rise_world_units(document)
    ground_world: np.ndarray = ground.heights.astype(np.float64) * document.height_scale
    peaks_world: list[float] = [trial.height_ratio * mass.peak_world for mass in trial.layout.masses]
    return {
        "interior_hill_height_world_units": None if interior is None else round(interior.hill_height_world, 1),
        "hill_height_ratio": round(trial.height_ratio, 3),
        "mass_peak_range_world_units": [round(min(peaks_world)), round(max(peaks_world))] if peaks_world else [],
        "playable_neighbour_rms_delta_world_units": round(trial.profile["playable_neighbour_rms_delta_world_units"], 2),
        "rim_rise_world_units": round(rise_world, 1),
        "frame_very_steep_share": round(trial.frame_very_steep_share, 4),
        "pre_existing_very_steep_share": round(measure_band_very_steep_share(ground_world, document.height_scale,
                                                                             play_mask), 4),
        "restored_vertices": ground.restored_vertex_count,
        "dropped_band_edit_vertices": ground.dropped_band_edit_count}


def describe_slope_bands(document: MapDocument, trial: FrameTrial, limits: FrameLimits,
                         play_mask: np.ndarray) -> dict[str, object]:
    """The written border's rolling share, its bands per zone against the aims the benches solved for and the steep
    caps, and the edge strip's rolling share."""
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    zones: list[dict[str, object]] = [
        {"zone_world_units_outside_bounds": name, "flat_share": round(band.flat_share, 3),
         "rolling_share": round(band.rolling_share, 3), "steep_share": round(band.steep_share, 3),
         "rolling_aim": round(aim, 3), "steep_cap": round(cap, 3)}
        for name, band, aim, cap in zip(describe_border_zone_names(), trial.border_slope_bands,
                                        limits.border_rolling_aims, limits.border_steep_caps, strict=True)]
    return {"bench_ratio": round(trial.bench_ratio, 3),
            "border_rolling_share": round(float(relief_profile.is_rolling_slope(slopes_degrees[~play_mask]).mean()), 3),
            "border_slope_bands": zones,
            "edge_strip_rolling_share": round(float(relief_profile.is_rolling_slope(
                slopes_degrees[build_edge_strip_mask(play_mask)]).mean()), 3)}


def is_fix_option_available(option: str, request: frame_builder.FrameRequest) -> bool:
    """Whether one alternative of a miss's fix can be followed: a gap_count move stays within the limits
    frame_request_from enforces (at least 1 on a mountain or dune ring, 0 otherwise; at most mass_count)."""
    lowest_gap_count: int = 1 if request.frame_type in LOBED_MASS_FRAME_TYPES else 0
    if option.startswith("lower gap_count"):
        return request.gap_count > lowest_gap_count
    if option.startswith("raise gap_count"):
        return request.gap_count < request.mass_count
    return True


def choose_refusal_fix(trial: FrameTrial) -> str:
    """The first miss's fix that can still be followed, else a new seed. four refusals at gap_count 1 each
    said "lower gap_count"."""
    for miss in trial.misses:
        if any(is_fix_option_available(option, trial.request) for option in miss.fix.split(" or ")):
            return miss.fix
    return SHAPE_HINT


def refuse_frame(trial: FrameTrial, attempts: int, area_target_ratio: float, frame_type: str) -> NoReturn:
    """Raise with the best candidate's metrics and the one change most likely to let it pass."""
    fix: str = choose_refusal_fix(trial)
    summary: str = (f"Frame refused after {attempts} seeded layouts; best candidate: "
                    + "; ".join(miss.message for miss in trial.misses) + f". Fix: {fix}")
    result: ToolResult = ToolResult(summary, {
        "changed": 0, "attempts": attempts, "cohort_misses": [miss.message for miss in trial.misses], "fix": fix,
        "rim_area_target": area_target_ratio, "metrics": describe_metrics(trial, frame_type)})
    raise AgentToolError(summary, result=result)


def refuse_lost_approaches(before: dict[int, playability.BaseApproach],
                           after: dict[int, playability.BaseApproach]) -> None:
    """Raise, abandoning the written frame, when a base has fewer approaches than before: the frame holds the ground
    round each base (rasterize_base_vehicle_ground), so a loss means its slope-limited faces still closed an opening.
    a review only warned, and fit_base_approaches cannot reopen ground."""
    lost: list[str] = [f"base {team}'s approaches {before[team].approach_count} -> {measured.approach_count}"
                       for team, measured in after.items()
                       if team in before and measured.approach_count < before[team].approach_count]
    if lost:
        raise AgentToolError(f"Frame refused: it would close ground beyond a base's openings ({'; '.join(lost)}); "
                             "add an open_gaps entry on the map edge facing that base, or change seed")


def frame_map(context: AgentContext, arguments: FrameMapArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    if arguments["frame_type"] == "none":
        return ToolResult("Frame type none: no frame built; the map edge stays at playable height",
                          {"changed": 0, "frame_type": "none"})
    request: frame_builder.FrameRequest = frame_request_from(document, arguments)
    play: frame_builder.PlayRect
    play_mask: np.ndarray
    play, play_mask = read_play_rect(document)
    request = replace(request, open_gaps=request.open_gaps + list_stored_exit_gaps(document, play))
    frame_reference: FrameReference | None = (_PREPARED_FRAME_REFERENCES.pop(document)
                                               if document in _PREPARED_FRAME_REFERENCES
                                               else read_frame_reference(context, arguments))
    held: np.ndarray = (rasterize_held_ground(document)
                        | rasterize_base_vehicle_ground(document, context.provider))
    area_target_ratio: float = read_area_target(request.frame_type, arguments, play_mask, frame_reference)
    ground: FrameGround = read_frame_ground(document, play_mask, held)
    unchanneled_play_mask: np.ndarray = census.build_unchanneled_play_mask(document)
    ground_world: np.ndarray = ground.heights.astype(np.float64) * document.height_scale
    is_tier: bool = census.is_tier_ground(document, ground_world)
    border_lift: BorderLift = measure_border_lift(
        ground_world, play_mask,
        DEFAULT_BORDER_FADE_WORLD if frame_reference is None else frame_reference.border_fade_world,
        reference.read_water_level_world(document) if is_tier else None)
    border_rolling_aims: tuple[float, ...] = choose_border_rolling_aims(frame_reference)
    # search_layouts redraws the fill for each seed it tries; this one is the first seed's.
    limits: FrameLimits = FrameLimits(held, frame_reference,
                                      build_border_fill_world(ground_world, border_lift, request.seed),
                                      unchanneled_play_mask, border_lift,
                                      build_border_zone_masks(play_mask, border_lift.outside_world),
                                      border_rolling_aims, choose_border_steep_caps(frame_reference),
                                      is_tier)
    interior: InteriorRelief | None = None
    hill_height_world: float = MIN_RIM_HILL_HEIGHT_WORLD
    if request.frame_type == "mountain":
        interior = measure_interior(ground.heights, document.height_scale, build_interior_mask(document, play_mask))
        check_interior(interior)
        hill_height_world = max(interior.hill_height_world, MIN_RIM_HILL_HEIGHT_WORLD)
    trial: FrameTrial
    attempts: int
    trial, attempts = search_frame(context, ground.heights, request, play, play_mask, area_target_ratio,
                                   hill_height_world, limits)
    if trial.misses:
        refuse_frame(trial, attempts, area_target_ratio, request.frame_type)
    outside_budget: tools_review.OutsideBoundsBudget | None = tools_review.read_outside_bounds_budget(document)
    stretches: list[UncoveredStretch] = list_uncovered_stretches(document, trial.heights, context.provider,
                                                                 outside_budget, limits.reads_rim_rise_locally)
    approaches_before: dict[int, playability.BaseApproach] = playability.read_team_approaches(document,
                                                                                             context.provider)
    runs_before: tuple[playability.RouteSlopeRun, ...] = playability.list_over_limit_route_runs(document)
    before: np.ndarray = document.heights.copy()
    full: tuple[slice, slice] = (slice(0, before.shape[0]), slice(0, before.shape[1]))
    slope_heights: np.ndarray = (trial.heights if document.protected is None else
                                  np.where(document.protected, document.heights, trial.heights))
    passability: np.ndarray | None = (None if document.passability is None else
                                       slope_rule.reset_slope_codes(document.passability, slope_heights))
    changed: int = document.apply_shape(*full, trial.heights, label="Frame map", passability=passability,
                                         offsets=document.ground_offsets())
    record_frame_ground(document, ground.heights, document.heights)
    rise_limit_world: float | None = record_rim_rise_limit(document, frame_reference)
    approaches_after: dict[int, playability.BaseApproach] = playability.read_team_approaches(document,
                                                                                            context.provider)
    refuse_lost_approaches(approaches_before, approaches_after)
    warnings: list[str] = (playability.describe_approach_changes(approaches_before, approaches_after)
                           + list_routes_pushed_over_limit(runs_before, playability.list_over_limit_route_runs(document))
                           + list_built_rim_rise_warnings(document, rise_limit_world)
                           + list_outward_face_warnings(trial.outward_faces)
                           + list_bound_step_warnings(trial.bound_steps)
                           + (list_border_rolling_warnings(trial, limits) + list_border_steep_warnings(trial, limits)
                              if request.frame_type == "mountain" else []))
    edited: np.ndarray = document.heights != before
    painted: int = paint_rock_faces(document, edited, arguments["texture_slot"]) if "texture_slot" in arguments else 0
    extent: tuple[float, float] = ((before.shape[1] - 1) * shaping.CELL, (before.shape[0] - 1) * shaping.CELL)
    is_frame: np.ndarray = trial.field_world > 0
    is_restored: np.ndarray = ground.heights != before
    summary: str = (f"Built a {request.frame_type} frame: {changed} changes, rim area "
                    f"{trial.profile['rim_area_share']:.3f} (target {area_target_ratio:.3f}), perimeter coverage "
                    f"{trial.profile['rim_perimeter_coverage']:.2f}; {len(stretches)} low edge stretches to fill")
    if ground.restored_vertex_count:
        summary += f"; replaced the previous frame ({ground.restored_vertex_count} vertices restored first)"
    if request.frame_type == "plateau":
        summary += "; the plateau cohort has only two shipped maps, so compare_to_census reports it unverified"
    if warnings:
        summary += f"; {len(warnings)} warnings"
    return ToolResult(summary, {
        "changed": changed, "frame_type": request.frame_type,
        "comparison_frame_type": "mountain" if request.frame_type == "dunes" else request.frame_type,
        "mass_count": request.mass_count,
        "spur_count": request.spur_count, "gap_count": request.gap_count, "seed": request.seed,
        "attempts": attempts, "rim_area_target": area_target_ratio,
        "rim_area_target_tolerance_ratio": RIM_AREA_TARGET_TOLERANCE_RATIO,
        "metrics": describe_metrics(trial, request.frame_type),
        **describe_relief(document, ground, interior, trial, play_mask),
        "open_gaps": [{"perimeter_world_units": gap.position_world, "width_world_units": gap.width_world}
                      for gap in request.open_gaps],
        "uncovered_stretches": stretches,
        "outside_bounds_budget": describe_fill_budget(outside_budget, stretches),
        "cohort_misses": [miss.message for miss in trial.misses], "rock_face_vertices_painted": painted,
        "play_area_edits_outside_frame": int(np.count_nonzero(edited & play_mask & ~is_frame & ~is_restored)),
        "hill_vertices_in_play_area": int(np.count_nonzero(edited & play_mask & is_frame & ~trial.spur_mask)),
        "spur_vertices_in_play_area": int(np.count_nonzero(edited & play_mask & trial.spur_mask)),
        "held_vertices": int(np.count_nonzero(limits.held)),
        "border_fade_world_units": round(border_lift.fade_world),
        "outward_bound_faces": [asdict(face) for face in trial.outward_faces],
        "bound_steps": [asdict(step) for step in trial.bound_steps],
        **describe_slope_bands(document, trial, limits, play_mask),
        "reference": None if limits.frame_reference is None else asdict(limits.frame_reference),
        "warnings": warnings,
        **describe_layout(extent, trial.layout, request.frame_type)})


def describe_fill_budget(budget: tools_review.OutsideBoundsBudget | None,
                         stretches: list[UncoveredStretch]) -> dict[str, int] | None:
    if budget is None:
        return None
    fill_count: int = sum(stretch["fill_count"] or 0 for stretch in stretches)
    return {"limit": budget.limit_count, "outside_now": budget.outside_count, "frame_fill_count": fill_count,
            "left_after_fills": budget.left_count - fill_count}


class OpenGap(TypedDict, total=False):
    """One road or river exit frame_map leaves through the rim: a point or a perimeter position, and its clear width."""
    point: list[float]
    perimeter_world_units: float
    width_world_units: float


class _FrameMapArgumentsRequired(TypedDict):
    """The keys frame_map's schema requires."""
    frame_type: Literal["mountain", "plateau", "dunes", "none"]


class FrameMapArguments(_FrameMapArgumentsRequired, total=False):
    """The frame_map tool's optional arguments, over the required base (schema in register_frame_tools)."""
    reference_map: str
    mass_count: int
    spur_count: int
    gap_count: int
    open_gaps: list[OpenGap]
    rim_area_target: float
    seed: int
    texture_slot: int


def register_frame_tools() -> None:
    reach_percent: float = frame_builder.MAX_HILL_PLAY_REACH_SIDE_RATIO * 100
    register(ToolSpec("frame_map", "Frame map", (
        "Build the map frame in one undo step. Shape the interior before the frame: mountain rim height is derived "
        "from the play area's relief, and a play area flatter than any shipped mountain map is refused. mountain = "
        "three to five masses of rounded hills 1.0-1.5 times the interior hill height, densest where they straddle "
        "the playable edge, each with a spur of hills reaching into the play area; gap_count low stretches between "
        "masses are left for scenery (uncovered_stretches lists each with its perimeter span and a suggested fill; "
        "with a planet reference, fill_count and fill_types follow the reference's objects outside its playable "
        "bounds per length of edge, within the check_map C1 budget that generate_woodland's outer margin and "
        "scatter_objects share, reported as outside_bounds_budget); "
        "open_gaps leaves road/river exits open; dunes = lobed masses crossing the playable bound with gentle "
        "30-50 world-unit dune detail (compare using the mountain cohort); plateau = a broad raised shelf with an "
        "irregular escarpment; none = "
        "no edits. Calling it again replaces the previous frame_map frame (its ground is recorded in the sidecar). "
        "Edits outside the playable bounds (set them first): masses stand in the border band when it can hold the "
        "rim target, else straddle the playable edge, and hill feet and spurs lift play ground no further than "
        f"{EDGE_STRIP_DEPTH_WORLD:g} world units inside the playable edge (and at most {reach_percent:g}% of the map "
        "side). The border is raised at least to the play edge's own ground at its nearest bound, fading to the play "
        "area's floor datum over the distance the reference's border keeps its edge height (border_fade_world_units), "
        "so relief standing high at a bound does not drop in a straight scarp; a seed that still leaves a straight "
        "outward-facing slope just outside a bound is redrawn, and warnings name one that stays. Keeps protected "
        "regions, stored route beds, channels, gameplay markers and the vehicle ground within "
        f"{BASE_GROUND_HOLD_RADIUS_WORLD:g} world units of each base clear, opens a gap at each river mouth and "
        "rim-exit trail end, and refuses when a base would lose an approach. With a planet reference "
        "(reference_map, else the planet's nearest-size map in the document's role) the rim's border p90 and mean rise "
        f"over the play median stay within {REFERENCE_RIM_AIM_FACTOR_RATIO:g} times the reference's (warned past "
        f"{REFERENCE_RIM_FACTOR_RATIO:g}), and the mean slope and rolling share of the play area's edge strip within "
        f"{REFERENCE_RIM_FACTOR_RATIO:g} times. Mountain hills are benched (level treads, short steeper faces) until "
        "each border zone's rolling-slope share meets the reference border's (border_slope_bands, bench_ratio). "
        "Exits flare and bend toward the map edge. Faces are "
        "lowered to keep the frame under the very steep slope. It checks the result against compare_to_census's "
        "shipped cohort bounds and find_regular_shapes height contours, retrying seeds; when none passes it refuses "
        "without edits and returns the best candidate's metrics and one fix. warnings name other base approach "
        "changes and stored routes it pushed over the climb limit."),
        {"type": "object", "properties": {
            "reference_map": {"type": "string",
                              "description": "Shipped path or filename. Defaults to the planet's nearest-size "
                                             "reference in the document's role."},
            "frame_type": {"type": "string", "enum": list(FRAME_TYPES),
                           "description": "Frame geometry to build. Dunes use the mountain comparison cohort; "
                                          "otherwise pass the same frame_type to compare_to_census."},
            "mass_count": {"type": "integer", "minimum": MIN_MASS_COUNT, "maximum": MAX_MASS_COUNT,
                           "description": f"Mountain masses; default {SMALL_MAP_MASS_COUNT} under "
                                          f"{SMALL_MAP_SIDE_WORLD:g} world units of side, {MEDIUM_MAP_MASS_COUNT} under "
                                          f"{MEDIUM_MAP_SIDE_WORLD:g}, else {LARGE_MAP_MASS_COUNT}."},
            "spur_count": {"type": "integer", "minimum": 0, "maximum": MAX_SPUR_COUNT,
                           "description": "Spurs reaching into the play area; mountain needs at least mass_count "
                                          f"(default mass_count + {DEFAULT_MOUNTAIN_EXTRA_SPURS}); plateau default "
                                          f"{DEFAULT_PLATEAU_SPUR_COUNT}."},
            "gap_count": {"type": "integer", "minimum": 0, "maximum": MAX_MASS_COUNT,
                          "description": "Low foothill stretches between mountain masses, below the "
                                         f"{census.RIM_COVERAGE_RISE_WORLD_UNITS:g}-unit raised rise; default mass_count, "
                                         "mountain needs at least 1. More gaps add width and crest variation and lower "
                                         "perimeter coverage."},
            "open_gaps": {"type": "array", "items": {"type": "object", "properties": {
                "perimeter_world_units": {"type": "number", "description": "Map-edge perimeter position, counter-clockwise from (0,0)."},
                "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                          "description": "World XY point projected to the nearest map edge."},
                "width_world_units": {"type": "number", "exclusiveMinimum": 0,
                                      "description": f"Clear exit width; default {DEFAULT_OPEN_GAP_WIDTH_WORLD:g} world units."}},
                "additionalProperties": False}, "description": "Explicit road/river exits; each entry needs a perimeter position or point."},
            "rim_area_target": {"type": "number", "exclusiveMinimum": 0, "maximum": 1,
                                "description": f"Raised rim area share of the map, aimed at within "
                                               f"{RIM_AREA_TARGET_TOLERANCE_RATIO:.0%}. Mountain default: "
                                               f"{DEFAULT_MOUNTAIN_BAND_FILL_RATIO:g} of the border band outside the "
                                               f"playable bounds (the shipped median), kept within "
                                               f"{MIN_DEFAULT_MOUNTAIN_AREA_TARGET_RATIO:g}-"
                                               f"{MAX_DEFAULT_MOUNTAIN_AREA_TARGET_RATIO:g}; plateau default "
                                               f"{DEFAULT_PLATEAU_AREA_TARGET_RATIO}. Must lie in the shipped cohort "
                                               "range."},
            "seed": {"type": "integer"},
            "texture_slot": {"type": "integer", "minimum": 0,
                             "description": "Optional rock texture slot painted on frame faces steeper than "
                                            f"{census.CLIFF_SLOPE_DEGREES:g} degrees."}},
         "required": ["frame_type"], "additionalProperties": False},
        True, frame_map, prepare=_prepare_frame_map, stage_on_worker=True))
