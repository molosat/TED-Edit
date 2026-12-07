"""shape_reference_relief: read Team markers and generate learned relief with massifs behind their yards.

Owns choosing the profile (measured from the planet's shipped skirmish map, or a family default), the default
playable window, the novelty check against the reference and the before/after report; the profile lives in
tededit.agent.authoring.relief_profile, the synthesis in tededit.agent.authoring.relief_generator, and the height write goes through the agent terrain
window code. Shipped maps are measurement sources only: no reference heights are ever written into the session. It
does not place landforms (shape_landform, place_rock_shelves) or paint. It refuses calls past MAX_RELIEF_RERUNS per
open document, and replace mode over plateau terraces or carved corridors. It records the massif cells it generates in
tools_terrain.GENERATED_HEAP_CELLS (smooth_relief, sink_ponds and place_rock_shelves read them) and the valley skeleton
between them in tools_terrain.GENERATED_VALLEY_SKELETONS (the route planner's corridor floor, via tools_layout), and
stores both in the sidecar under sidecar.AGENT_GENERATED_RELIEF_KEY so a reopened map keeps them.
On a steep-class reference it replans the bases' separator heaps (base_separators) until the predicted approaches match,
and ends with fit_base_approaches' split pass (base_approaches.split_short_bases) for a base still short.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import fields, headless, shaping, slope_rule
from tededit.agent.authoring import landmarks, relief_generator, relief_profile, relief_raster
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.templates import TemplateProvider
from tededit.agent.authoring.landmarks import Family

from . import (base_backing, base_separators, census, layer_profiles, novelty_calibration, playability, reference,
               tools_reference)
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_sites_pockets import measure_reference_approach_range, read_reference_approach_range
from .tools_terrain import (GENERATED_HEAP_CELLS, GENERATED_VALLEY_SKELETONS, KEPT_GROUND_FADE_WORLD, PLATEAU_TITLE,
                            POLYGON, RELIEF_FALLOFF_SCHEMA, _apply_window, _measure_kept_ground_ratio, _relief_window,
                            hold_kept_ground, open_planet_reference, read_generated_heaps,
                            read_generated_valley_skeleton, require_land, write_generated_relief_record)

DEFAULT_STRENGTH_RATIO = 1.0
MAX_STRENGTH_RATIO = 2.0
# Terrace and channel planets keep the heaps as a minor share; their main relief comes from other tools.
TERRACE_PLANET_STRENGTH_RATIO_RANGE = "0.5-0.7"
# an earlier run agents cycled 17 seeds chasing small metric moves; past a couple of reruns the layout only churns, so the
# tool refuses calls after the first plus this many.
MAX_RELIEF_RERUNS = 2
# Calls per open document for that limit; survives undo (an undone call still counts), never serialized.
_RELIEF_CALL_COUNTS: WeakKeyDictionary[MapDocument, int] = WeakKeyDictionary()
# The agent registry labels each mutating step "Agent: <tool title>"; plateau registers with PLATEAU_TITLE.
PLATEAU_UNDO_LABEL = f"Agent: {PLATEAU_TITLE}"
# Replace recentres the window on its mean height (it flattened 120 and 60 unit plateau terraces into
# one plane, height deviation 39.8 to 34.4). A replace that leaves the playable height deviation under this share of
# what it was warns.
MIN_REPLACE_DEVIATION_RATIO = 0.8
# A replace over ground flat to within this height range is untouched (a new map). The generator centres relief on
# zero and heaps rise above a flat floor, so the floor sank below zero (67% of the playable area under
# zero against shipped Tatooine's 7%); untouched ground instead gets its floor set on the learned floor datum.
UNTOUCHED_HEIGHT_RANGE_WORLD = 1.0
# The shelf room keeps a mountain-frame play area this far over frame_map's relief floor, since the steps between
# relief and frame take a little relief back out.
SHELF_ROOM_RELIEF_FLOOR_MARGIN_WORLD = 0.1
DEFAULT_SEED = 0
RELIEF_TITLE = "Shape reference relief"
# Without a polygon the relief fades out over this distance beyond the playable edge, into the frame foot.
DEFAULT_PLAYABLE_FALLOFF_WORLD = 200.0
# Census frame type of a reference without a raised frame: its relief runs to the map edge.
NO_FRAME_TYPE: census.FrameType = "none"
# The family defaults' census frame type, the most common over the maps their profiles are medians of (arid:
# Tatooine none, Saleucami none, Hoth mountain; temperate: Endor mountain, Yavin none, Dagobah none).
FAMILY_FRAME_TYPES: dict[str, census.FrameType] = {"arid": NO_FRAME_TYPE, "temperate": NO_FRAME_TYPE}
DEFAULT_FRAME_TYPE: census.FrameType = FAMILY_FRAME_TYPES["temperate"]
REGION_WHOLE_MAP = "whole map"
REGION_PLAYABLE = "playable area"
REGION_POLYGON = "polygon"
RELIEF_MODE_REPLACE = "replace"
RELIEF_MODES: tuple[str, ...] = (RELIEF_MODE_REPLACE, "add")
# Relief is generated, and the result centred, where the window is at full weight and nothing is held.
FULL_WEIGHT_RATIO = 1.0
# Massif construction checks: the generator places discrete massifs a valley apart, so the measured result
# keeps the largest massif within this multiple of the learned 90th-percentile area, the massif count within this
# factor of the learned count for the area, and the corridor width within this factor of the learned one.
MAX_LARGEST_MASSIF_P90_RATIO = relief_generator.MAX_MASSIF_AREA_P90_RATIO
MASSIF_COUNT_FACTOR_RATIO = 2.0
CORRIDOR_WIDTH_FACTOR_RATIO = 1.5
# Corner quarters: the massifs' corner ratio (relief_profile.measure_corner_ratio) warns outside this
# share of the learned ratio, judged against at least an even ratio so near-empty learned corners (Yavin 0.0) still
# allow a stray massif. A report only: the massif layout does not steer toward it.
CORNER_RATIO_TOLERANCE_RATIO = 0.25
# Needle checks on the generated relief (kurtosis 10.3-14.1 against Tatooine's 5.45, ground over 45 degrees
# 4.4% against 1.6%, which the steep share above 25 degrees does not see): kurtosis over compare_to_census's limit
# (RELIEF_BLOB_KURTOSIS_MAX_REFERENCE_RATIO times the reference, at most RELIEF_BLOB_KURTOSIS_MAX), or a cliff share
# over this multiple of the reference's, warns. Generated Endor seeds stand at 1.4-1.7 times Endor's cliff share.
MAX_CLIFF_SHARE_REFERENCE_RATIO = 2.0


@dataclass(frozen=True)
class ReliefMetrics:
    """The census numbers the relief is judged by: the first four are the gates, the rest information."""
    playable_mean_slope_degrees: float
    playable_steep_share: float
    playable_flat_share: float
    playable_rolling_share: float
    fine_relief_rms_world_units: float
    relief_blob_kurtosis: float
    playable_standard_deviation_world_units: float
    playable_cliff_share: float          # share at or over reference.CLIFF_SLOPE_DEGREES


class ReliefGate(TypedDict):
    value: float
    minimum: float | None
    maximum: float | None
    passed: bool


def _measure_gate(value: float, minimum: float | None = None, maximum: float | None = None) -> ReliefGate:
    return {"value": value, "minimum": minimum, "maximum": maximum,
            "passed": (minimum is None or value >= minimum) and (maximum is None or value <= maximum)}


@dataclass(frozen=True)
class LearnedRelief:
    """A profile and where it came from; the reference fields are None for a family default."""
    profile: relief_profile.ReliefProfile
    source: str
    frame_type: census.FrameType         # census frame type (mountain, plateau or none) of the reference or family
    reference_metrics: ReliefMetrics | None
    reference_heights_world: np.ndarray | None
    reference_region: np.ndarray | None
    # Share of the reference's steep ground in free-standing shelves (tools_shelves.measure_shelf_density; Tatooine
    # 0.379); 0 for a family default, which has no shelf budget to leave room in.
    shelf_steep_share: float = 0.0
    # The reference's fine relief off its massifs, where shelves stand
    # (tools_shelves.measure_reference_fine_relief_rms_world): the shelf budget's fine relief level; 0 for a family
    # default, which has no shelf budget.
    shelf_ground_fine_relief_rms_world: float = 0.0


# Profiles learned from shipped maps per game install and map path; never serialized. The reference heights kept
# here feed only the novelty check.
_LEARNED_RELIEF: WeakKeyDictionary[GameData, dict[str, LearnedRelief]] = WeakKeyDictionary()


def measure_relief_metrics(document: MapDocument) -> ReliefMetrics:
    playable: np.ndarray = census._build_rim_playable_mask(document)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)[playable]
    heights_world: np.ndarray = document.heights[playable].astype(np.float64) * document.height_scale
    return ReliefMetrics(
        float(slopes_degrees.mean()), float(np.mean(slopes_degrees >= reference.STEEP_SLOPE_MIN_DEGREES)),
        float(np.mean(slopes_degrees < relief_profile.FLAT_SLOPE_DEGREES)),
        float(np.mean(relief_profile.is_rolling_slope(slopes_degrees))),
        census.measure_fine_relief_rms_world_units(document), census.measure_relief_blob_kurtosis(document),
        float(heights_world.std()), float(np.mean(slopes_degrees >= reference.CLIFF_SLOPE_DEGREES)))


def _measure_needle_gates(after: ReliefMetrics, reference_metrics: ReliefMetrics | None) -> dict[str, ReliefGate]:
    if reference_metrics is None:
        return {}
    kurtosis_limit: float = min(census.RELIEF_BLOB_KURTOSIS_MAX,
                                census.RELIEF_BLOB_KURTOSIS_MAX_REFERENCE_RATIO * reference_metrics.relief_blob_kurtosis)
    cliff_limit: float = MAX_CLIFF_SHARE_REFERENCE_RATIO * reference_metrics.playable_cliff_share
    return {"relief_blob_kurtosis": _measure_gate(after.relief_blob_kurtosis, maximum=kurtosis_limit),
            "playable_cliff_share": _measure_gate(after.playable_cliff_share, maximum=cliff_limit)}


def list_needle_problems(after: ReliefMetrics, reference_metrics: ReliefMetrics | None) -> list[str]:
    """Where the generated relief stands as needles against the reference: blob kurtosis or cliff share over its
    limit; nothing for a family default, which has no reference map."""
    gates: dict[str, ReliefGate] = _measure_needle_gates(after, reference_metrics)
    if not gates:
        return []
    problems: list[str] = []
    kurtosis_limit: float | None = gates["relief_blob_kurtosis"]["maximum"]
    if not gates["relief_blob_kurtosis"]["passed"]:
        problems.append(f"blob kurtosis {after.relief_blob_kurtosis:.1f} over {kurtosis_limit:.1f}")
    cliff_limit: float | None = gates["playable_cliff_share"]["maximum"]
    if not gates["playable_cliff_share"]["passed"]:
        problems.append(f"ground over {reference.CLIFF_SLOPE_DEGREES:g} degrees {after.playable_cliff_share:.1%} "
                        f"over {cliff_limit:.1%}")
    return problems


def measure_base_massif_share(heights_world: np.ndarray, region: np.ndarray,
                              bases_world: list[tuple[float, float]]) -> float:
    """Share of region's massifs (relief_profile.find_massifs) reaching a base's approach ring and its outer probe:
    the separators and backing. Shipped maps read 0 of 11 (Endor) to 8 of 11 (Felucia); Tatooine 4 of 8."""
    massifs: np.ndarray = relief_profile.find_massifs(heights_world, region)
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(massifs)
    if count == 0:
        return 0.0
    reach_world: float = (playability.BASE_APPROACH_RADIUS_WORLD
                          + playability.APPROACH_RING_PROBE_CELLS * shaping.CELL)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(heights_world.shape)
    near_base: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    for x_world, y_world in bases_world:
        near_base |= np.hypot(cols * shaping.CELL - x_world, rows * shaping.CELL - y_world) <= reach_world
    return float(np.count_nonzero(np.unique(labels[near_base & massifs]))) / count


def learn_from_map(map_path: str, document: MapDocument, frame_type: census.FrameType,
                   provider: TemplateProvider | None = None) -> LearnedRelief:
    """The relief learned from a reference map; with provider, its base massif share is read from its Team markers
    (synthetic references in tests have none, and keep the profile's default)."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    playable: np.ndarray = census._build_rim_playable_mask(document)
    region: np.ndarray = census.build_relief_region(document)
    # A framed reference's band is frame_map's; only an unframed one teaches how the band beyond the playable edge
    # rolls.
    band: np.ndarray | None = ~playable if frame_type == NO_FRAME_TYPE else None
    try:
        profile: relief_profile.ReliefProfile = relief_profile.measure_relief_profile(heights_world, region, band)
    except ValueError as error:
        raise AgentToolError(f"{map_path}: {error}; name another reference_map or a family") from error
    if provider is not None:
        profile = replace(profile, base_massif_share=measure_base_massif_share(
            heights_world, region, base_backing.read_start_marker_positions(document, provider)))
    # tools_shelves imports this module for the reference metrics its budgets read, so it is imported where it is used.
    from . import tools_shelves
    profile = replace(profile, shelf_free_fine_relief_rms_world=(
        tools_shelves.measure_reference_shelf_free_fine_relief_rms_world(document)))
    return LearnedRelief(profile, map_path, frame_type, measure_relief_metrics(document), heights_world, region,
                         tools_shelves.measure_shelf_density(document).steep_share_in_shelves,
                         tools_shelves.measure_reference_fine_relief_rms_world(document))


def build_shelf_room(learned: LearnedRelief) -> relief_generator.ShelfRoom | None:
    """The ceilings that leave place_rock_shelves the reference's shelf share under its steep and fine relief budgets
    (the reference's own steep share and fine relief off its massifs, shelves included); None for a family default,
    whose shelves have no budget.

    The steep share keeps out the shelves' share of steep ground; the fine relief ceiling is the reference's own,
    measured on the same ground with its shelves' ground left out (ReliefProfile.shelf_free_fine_relief_rms_world).
    Scaling the budget by the shelves' share of all steep cells mixed two cell populations: 3.07 on Tatooine against
    its shelf-free 2.71, so the relief spent the shelves' room. Under a mountain frame the play area's relief floor
    wins over both ceilings.
    """
    # Imported here: tools_frame imports this module.
    from .tools_frame import SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD
    if learned.reference_metrics is None:
        return None
    kept_ratio: float = 1.0 - learned.shelf_steep_share
    # Only a mountain frame sizes its rim from the play area's relief and refuses a flatter one.
    relief_floor_world: float = (SHIPPED_MOUNTAIN_MIN_PLAYABLE_RELIEF_WORLD + SHELF_ROOM_RELIEF_FLOOR_MARGIN_WORLD
                                 if learned.frame_type == "mountain" else 0.0)
    return relief_generator.ShelfRoom(kept_ratio * learned.reference_metrics.playable_steep_share,
                                      learned.profile.shelf_free_fine_relief_rms_world,
                                      census.FINE_RELIEF_SCALE_WORLD, relief_floor_world)


def _open_named_reference(game: headless.Game, name: str) -> tuple[str, MapDocument]:
    stock: headless.Game = reference.stock_context(game)
    wanted: str = name.replace("\\", "/").casefold()
    # Reference discovery filters for skirmish player counts, which exclude ordinary campaign style maps.
    for path in stock.data.list("DATA/ART/MAPS/*.TED"):
        if path.casefold() != wanted and Path(path).name.casefold() != wanted:
            continue
        document: MapDocument = MapDocument.from_bytes(stock.data.read(path), persist_cache=False)
        if document.kind == "land":
            return path, document
    raise AgentToolError(f"No shipped land map matches reference_map {name!r}; list_reference_maps names them")


def _family_default(family: str | None) -> LearnedRelief:
    has_family_profile: bool = family in relief_profile.FAMILY_RELIEF_PROFILES
    profile: relief_profile.ReliefProfile = (relief_profile.FAMILY_RELIEF_PROFILES[family] if has_family_profile
                                             else relief_profile.DEFAULT_RELIEF_PROFILE)
    label: str = f"family default ({family})" if has_family_profile else "default (temperate shipped maps)"
    frame_type: census.FrameType = FAMILY_FRAME_TYPES[family] if has_family_profile else DEFAULT_FRAME_TYPE
    return LearnedRelief(profile, label, frame_type, None, None, None)


def read_learned_relief(context: AgentContext, arguments: Mapping[str, Any]) -> LearnedRelief:
    """reference_map if named; else family if named; else the planet's nearest-size map in the role's pool; else
    the planet family's default. A shipped map is measured once and cached in _LEARNED_RELIEF."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    found: tuple[str, MapDocument] | None = None
    if "reference_map" in arguments:
        if context.game is None:
            raise AgentToolError("reference_map reads a shipped map; configure the game first")
        found = _open_named_reference(context.game, str(arguments["reference_map"]))
    elif "family" in arguments:
        return _family_default(str(arguments["family"]))
    elif context.game is not None and planet:
        side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
        found = open_planet_reference(
            context.game, planet, layer_profiles.read_document_role(context.document), side_world=side_world)
    if found is None:
        return _family_default(landmarks.family_for_planet(planet))
    learned: dict[str, LearnedRelief] = _LEARNED_RELIEF.setdefault(context.game.data, {})
    if found[0] not in learned:
        stock: headless.Game = reference.stock_context(context.game)
        learned[found[0]] = learn_from_map(*found, tools_reference.read_census_frame_type(stock, *found),
                                           headless.provider_for(found[1], stock))
    return learned[found[0]]


def _build_playable_window(document: MapDocument) -> shaping.Window:
    """The playable area at full weight, fading out over DEFAULT_PLAYABLE_FALLOFF_WORLD beyond its edge.

    The fade lies outside so every playable vertex, where the census measures, gets the full generated relief.
    """
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(census._build_rim_playable_mask(document))
    min_x_world: float = float(cols.min()) * shaping.CELL
    max_x_world: float = float(cols.max()) * shaping.CELL
    min_y_world: float = float(rows.min()) * shaping.CELL
    max_y_world: float = float(rows.max()) * shaping.CELL
    corners: tuple[tuple[float, float], ...] = ((min_x_world, min_y_world), (max_x_world, min_y_world),
                                                (max_x_world, max_y_world), (min_x_world, max_y_world))
    window: shaping.Window | None = shaping.plateau_window(
        shaping.PlateauSpec(corners, 0.0, DEFAULT_PLAYABLE_FALLOFF_WORLD, "both"), document.heights.shape)
    # Never None: the census playable mask always holds vertices, so its rectangle covers them.
    assert window is not None, "the playable rectangle must cover map vertices"
    return window


def _build_whole_map_window(document: MapDocument) -> shaping.Window:
    shape: tuple[int, int] = document.heights.shape
    return shaping.Window(slice(0, shape[0]), slice(0, shape[1]), np.ones(shape, dtype=np.float32),
                          np.zeros(shape))


def _choose_window(document: MapDocument, arguments: ShapeReferenceReliefArguments,
                   learned: LearnedRelief) -> tuple[str, shaping.Window]:
    """Keep explicit polygons local and let the rim layer follow the campaign's broad ground to the map edge."""
    if "polygon" in arguments or "falloff" in arguments:
        return REGION_POLYGON, _relief_window(document, arguments, "shape_reference_relief")
    if learned.frame_type == NO_FRAME_TYPE:
        return REGION_WHOLE_MAP, _build_whole_map_window(document)
    playable: shaping.Window = _build_playable_window(document)
    has_broad_ground: bool = learned.profile.has_measured_rock and learned.profile.ground_scale_world > 0.0
    is_campaign_replace: bool = (arguments.get("mode", RELIEF_MODE_REPLACE) == RELIEF_MODE_REPLACE
                                 and layer_profiles.read_document_role(document) == layer_profiles.ROLE_CAMPAIGN)
    if has_broad_ground and is_campaign_replace:
        whole_map: shaping.Window = _build_whole_map_window(document)
        current_world: np.ndarray = document.heights * document.height_scale
        if is_untouched_ground(document, current_world, whole_map):
            # The default falloff can turn a broad terrace into a wall beside the playable bounds.
            return REGION_WHOLE_MAP, whole_map
    return REGION_PLAYABLE, playable


def _find_generated_region(document: MapDocument, window: shaping.Window) -> np.ndarray:
    region: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    region[window.rows, window.cols] = window.weight >= FULL_WEIGHT_RATIO
    region &= _measure_kept_ground_ratio(document, KEPT_GROUND_FADE_WORLD) == 0.0
    if not region.any():
        raise AgentToolError("No open ground inside the reshaped area: plates, pavement and corridors are held")
    return region


def _round_profile(profile: relief_profile.ReliefProfile) -> dict[str, float | None]:
    return {name: None if value is None else round(value, 4) for name, value in asdict(profile).items()}


def _round_metrics(metrics: ReliefMetrics | None) -> dict[str, float] | None:
    return None if metrics is None else {name: round(value, 3) for name, value in asdict(metrics).items()}


@dataclass(frozen=True)
class MassifReport:
    """The massifs, valleys and band spectrum of a relief (relief_profile's definitions), measured or learned."""
    massif_count: int
    massif_area_p50_hectares: float
    massif_area_p90_hectares: float
    largest_massif_hectares: float | None    # None for the learned side, which has a distribution, not one map
    corridor_p50_world: float
    fine_band_rms_world: float
    lump_band_rms_world: float
    massif_band_rms_world: float
    corner_ratio: float                       # massif share of the corner quarters over that of the whole region
    # tededit.agent.authoring.massif_shape's measures; reported, not gated: no Hoth seed reaches the learned bend
    # (r57_f probe: 30-57 against 123), so a reseed check would only spend the rerun allowance.
    net_bend_degrees: float                   # net spine bend averaged over the massifs by area
    slenderness_p50: float                    # median spine length over mean width
    solidity_p50: float                       # median area over convex hull area
    enclosed_open_share: float                # open ground held in a basin or bay by massifs


def measure_massif_report(document: MapDocument) -> MassifReport:
    """The document's massifs over its relief region (the playable area minus built ground)."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    region: np.ndarray = census.build_relief_region(document)
    inventory: relief_profile.MassifInventory = relief_profile.measure_massif_inventory(heights_world, region)
    spectrum: relief_profile.BandSpectrum = relief_profile.measure_band_spectrum(heights_world, region)
    # Flat ground has no massif; its sizes then read 0, its shapes 0 and a solidity of 1.
    areas_hectares: np.ndarray = inventory.areas_hectares if inventory.count else np.zeros(1)
    slendernesses: np.ndarray = inventory.shapes.slendernesses if inventory.count else np.zeros(1)
    solidities: np.ndarray = inventory.shapes.solidities if inventory.count else np.ones(1)
    return MassifReport(inventory.count, float(np.median(areas_hectares)),
                        float(np.percentile(areas_hectares, relief_profile.MASSIF_AREA_HIGH_PERCENT)),
                        float(areas_hectares.max()), inventory.corridor_width_p50_world, spectrum.fine_rms_world,
                        spectrum.lump_rms_world, spectrum.massif_rms_world, inventory.corner_ratio,
                        inventory.shapes.measure_area_weighted_bend_degrees(), float(np.median(slendernesses)),
                        float(np.median(solidities)), inventory.enclosed_open_share)


def describe_learned_massifs(profile: relief_profile.ReliefProfile, heap_region: np.ndarray) -> MassifReport:
    """What the profile asks of heap_region: its massif count for that area, sizes, corridor and band spectrum."""
    region_km2: float = float(heap_region.sum()) * shaping.CELL ** 2 / relief_profile.SQUARE_WORLD_PER_KM2
    return MassifReport(round(profile.massifs_per_km2 * region_km2), profile.massif_area_p50_hectares,
                        profile.massif_area_p90_hectares, None, profile.corridor_width_p50_world,
                        profile.fine_band_rms_world, profile.lump_band_rms_world, profile.massif_band_rms_world,
                        profile.massif_corner_ratio, profile.massif_net_bend_degrees, profile.massif_slenderness_p50,
                        profile.massif_solidity_p50, profile.massif_enclosed_open_share)


def _measure_massif_gates(measured: MassifReport, learned: MassifReport) -> dict[str, ReliefGate]:
    gates: dict[str, ReliefGate] = {}
    if measured.largest_massif_hectares is not None:
        gates["largest_massif_hectares"] = _measure_gate(
            measured.largest_massif_hectares, maximum=MAX_LARGEST_MASSIF_P90_RATIO * learned.massif_area_p90_hectares)
    if learned.massif_count > 0:
        gates["massif_count"] = _measure_gate(measured.massif_count, learned.massif_count / MASSIF_COUNT_FACTOR_RATIO,
                                             learned.massif_count * MASSIF_COUNT_FACTOR_RATIO)
    if learned.corridor_p50_world > 0:
        gates["corridor_p50_world"] = _measure_gate(measured.corridor_p50_world,
            learned.corridor_p50_world / CORRIDOR_WIDTH_FACTOR_RATIO, learned.corridor_p50_world * CORRIDOR_WIDTH_FACTOR_RATIO)
    return gates


def list_massif_problems(measured: MassifReport, learned: MassifReport) -> list[str]:
    """The construction checks a measured relief fails against the learned massifs, as readable phrases."""
    problems: list[str] = []
    gates: dict[str, ReliefGate] = _measure_massif_gates(measured, learned)
    largest: ReliefGate | None = gates.get("largest_massif_hectares")
    if largest is not None and not largest["passed"]:
        problems.append(f"largest massif {measured.largest_massif_hectares:.0f} ha against the learned 90th "
                        f"percentile {learned.massif_area_p90_hectares:.0f} ha (limit {largest['maximum']:.0f}): "
                        "massifs merged")
    count: ReliefGate | None = gates.get("massif_count")
    if count is not None and not count["passed"]:
        problems.append(f"{measured.massif_count} massifs against the learned {learned.massif_count} for this area")
    corridor: ReliefGate | None = gates.get("corridor_p50_world")
    if corridor is not None and not corridor["passed"]:
        problems.append(f"valley corridor {measured.corridor_p50_world:.0f} world units against the learned "
                        f"{learned.corridor_p50_world:.0f}")
    return problems


def describe_corner_departure(measured: MassifReport, learned: MassifReport) -> str | None:
    """A warning when the measured massifs' corner ratio stands outside CORNER_RATIO_TOLERANCE_RATIO of the learned
    one; None within it."""
    departure_ratio: float = (abs(measured.corner_ratio - learned.corner_ratio)
                              / max(learned.corner_ratio, relief_profile.EVEN_RATIO))
    if departure_ratio <= CORNER_RATIO_TOLERANCE_RATIO:
        return None
    side: str = "fuller" if measured.corner_ratio > learned.corner_ratio else "emptier"
    return (f"The corner quarters hold {measured.corner_ratio:.2f} of the massifs' overall share against the "
            f"reference's {learned.corner_ratio:.2f}: the corners read {side} than the reference's. Descriptive only: "
            "no seed reliably closes it (Endor seeds 0-4 read 0.57-1.35 against 1.69), so do not reseed for it")


def _round_shelf_room(learned: LearnedRelief) -> dict[str, float] | None:
    room: relief_generator.ShelfRoom | None = build_shelf_room(learned)
    if room is None:
        return None
    return {"reference_shelf_steep_share": round(learned.shelf_steep_share, 3),
            "max_steep_share": round(room.max_steep_share, 3),
            "max_fine_relief_rms_world_units": round(room.max_fine_rms_world, 2),
            "min_play_area_neighbour_rms_world_units": round(room.min_neighbour_rms_world, 2)}


def _round_massifs(report: MassifReport) -> dict[str, float | int | None]:
    return {name: value if value is None or isinstance(value, int) else round(value, 2)
            for name, value in asdict(report).items()}


def record_generated_relief(document: MapDocument, generated: relief_generator.GeneratedRelief, region: np.ndarray,
                            mode: str) -> None:
    """Record (mutating the per-document stores and the sidecar) the new massif and ring scarp cells and the valley
    skeleton.

    A replace drops earlier cells inside its region: flattened massifs must not exclude the new valley floors from
    ponds, shelves or smoothing. Additive calls retain the earlier bodies and skeleton.
    """
    replaceable: np.ndarray = region if document.protected is None else region & ~document.protected
    earlier_heaps: np.ndarray | None = read_generated_heaps(document)
    if earlier_heaps is not None and mode == RELIEF_MODE_REPLACE:
        earlier_heaps = earlier_heaps & ~replaceable
    held_cells: np.ndarray = (generated.massif_mask if generated.ring_scarp_mask is None
                              else generated.massif_mask | generated.ring_scarp_mask)
    new_heaps: np.ndarray = held_cells & replaceable
    GENERATED_HEAP_CELLS[document] = new_heaps if earlier_heaps is None else earlier_heaps | new_heaps
    earlier_skeleton: np.ndarray | None = read_generated_valley_skeleton(document)
    if earlier_skeleton is not None and mode == RELIEF_MODE_REPLACE:
        earlier_skeleton = earlier_skeleton & ~replaceable
    new_skeleton: np.ndarray = generated.valley_skeleton & replaceable
    GENERATED_VALLEY_SKELETONS[document] = (new_skeleton if earlier_skeleton is None
                                            else earlier_skeleton | new_skeleton)
    write_generated_relief_record(document, GENERATED_HEAP_CELLS[document], GENERATED_VALLEY_SKELETONS[document])


def build_relief_raster(document: MapDocument) -> novelty_calibration.Raster:
    return document.heights.astype(np.float64) * document.height_scale, census.build_relief_region(document)


def _measure_novelty(context: AgentContext, learned: LearnedRelief, generated_world: np.ndarray,
                     region: np.ndarray) -> novelty_calibration.NoveltyResult:
    """The generated relief's correlation with the reference, judged against the reference's null (none without a
    game to read the other shipped maps from); empty for a family default."""
    if learned.reference_heights_world is None:
        return {}
    correlation: float = relief_profile.measure_max_reference_correlation(
        generated_world, region, learned.reference_heights_world, learned.reference_region)
    null_correlation: float | None = None
    if context.game is not None:
        null_correlation = novelty_calibration.read_reference_null_correlation(
            context.game, novelty_calibration.RELIEF_HEIGHTS_KIND, learned.source,
            (learned.reference_heights_world, learned.reference_region), build_relief_raster,
            relief_profile.measure_max_reference_correlation, role=layer_profiles.read_document_role(context.document))
    return novelty_calibration.describe_novelty(correlation, null_correlation)


def is_untouched_ground(document: MapDocument, current_world: np.ndarray, window: shaping.Window) -> bool:
    """Whether the window is flat to within UNTOUCHED_HEIGHT_RANGE_WORLD and the map holds no protected or kept ground
    (plates, pavement, corridors, held water): the floor datum moves the whole map, which those must not leave."""
    is_flat: bool = float(np.ptp(current_world[window.weight > 0])) <= UNTOUCHED_HEIGHT_RANGE_WORLD
    is_protected: bool = document.protected is not None and bool(document.protected.any())
    whole: shaping.Window = _build_whole_map_window(document)
    is_held: bool = bool(np.any(hold_kept_ground(document, whole).weight < whole.weight))
    return is_flat and not is_protected and not is_held


def measure_floor_datum_step_world(height_scale: float) -> float:
    """The smallest move that is both whole world units and whole height_scale steps (25 at the land scale 25/512).

    Moving untouched ground by such steps moves every stored height by whole steps, and sink_ponds floors its tables
    to whole units, so every height over the water stays exactly as without the datum (a finer move re-rounded the
    heights and moved route layer gates: Endor seed 1 reach_rim_exit, Yavin seed 2 junction_open_share).
    """
    return float(Fraction(height_scale).numerator)


def measure_floor_datum_offset_world(document: MapDocument, floor_world: float,
                                     profile: relief_profile.ReliefProfile) -> float:
    """How far untouched ground must move, in measure_floor_datum_step_world steps, for a generated floor written at
    floor_world to sit nearest the profile's floor height."""
    step_world: float = measure_floor_datum_step_world(document.height_scale)
    return round((profile.floor_height_world - floor_world) / step_world) * step_world


def has_border_outside_window(document: MapDocument, window: shaping.Window) -> bool:
    """Whether some map vertex lies outside the window's full weight: a border the relief does not generate."""
    full: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    full[window.rows, window.cols] = window.weight >= FULL_WEIGHT_RATIO
    return not bool(full.all())


def build_floor_datum_window(document: MapDocument, window: shaping.Window, target_world: np.ndarray,
                             offset_world: float) -> shaping.Window:
    """The whole map moved by offset_world, with the relief window blended toward target_world at its weight on top;
    kept ground held. Moving every vertex, the falloff ring and the band beyond it included, keeps the map one
    constant away from the relief without the datum, so nothing outside the window is left under a moved table."""
    shape: tuple[int, int] = document.heights.shape
    moved_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale + offset_world
    inside_world: np.ndarray = moved_world[window.rows, window.cols]
    moved_world[window.rows, window.cols] = inside_world + window.weight * (target_world + offset_world - inside_world)
    whole: shaping.Window = shaping.Window(slice(0, shape[0]), slice(0, shape[1]), np.ones(shape, dtype=np.float32),
                                           moved_world)
    return hold_kept_ground(document, whole)


def shift_water_table(document: MapDocument, offset_world: float) -> None:
    """Move a rendered water table (mutating the map field) by offset_world, as the floor datum moved the ground.

    A new map renders water at its starting ground height. Moving the table with the ground keeps every height over
    the water as before the datum, so sink_ponds and River channels, which read heights against the table, see the
    same map (route layer replay: a table left at zero under a raised floor changed which low ground flooded).
    """
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None:
        return
    document.set_field("terrain.water_table_height", None, level_world + offset_world)


def count_relief_calls(document: MapDocument) -> int:
    return _RELIEF_CALL_COUNTS.get(document, 0)


@contextmanager
def replay_with_relief_call_count(document: MapDocument, call_count: int) -> Iterator[None]:
    """Give a replay the same retry allowance it had before the original build."""
    previous_count: int = count_relief_calls(document)
    _RELIEF_CALL_COUNTS[document] = call_count
    try:
        yield
    finally:
        _RELIEF_CALL_COUNTS[document] = previous_count


def _require_rerun_allowed(document: MapDocument) -> None:
    if count_relief_calls(document) > MAX_RELIEF_RERUNS:
        raise AgentToolError(f"shape_reference_relief already ran {MAX_RELIEF_RERUNS + 1} times on this map, in mode "
                             "replace or add alike; keep the current massifs and valleys (its last report names their "
                             "count, largest massif and corridor width against the reference) and build on them")


def _require_replace_allowed(document: MapDocument, window: shaping.Window) -> None:
    """Replace recentres the window on its mean height, so terraces and carved corridors already in it are erased."""
    reshaped: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    reshaped[window.rows, window.cols] = window.weight > 0
    has_plateau: bool = PLATEAU_UNDO_LABEL in document.history.labels
    has_corridor: bool = bool(np.any(census.rasterize_path_corridors(document) & reshaped))
    if has_plateau or has_corridor:
        existing_feature: str = "plateau terraces" if has_plateau else "carved corridors"
        raise AgentToolError(f"The map already holds {existing_feature}, and mode replace recentres the area on its "
                             "mean height, erasing them; call shape_reference_relief with mode add (strength_ratio "
                             f"{TERRACE_PLANET_STRENGTH_RATIO_RANGE} on a terrace planet), or shape the relief before "
                             "plateau and carve_path")


def describe_relief_class(learned: LearnedRelief) -> tuple[str, str | None]:
    """The reference map's measured relief class and, when this generator does not build it, a warning naming the
    generator that suits it. Heap and massif references are built here (massifs at full strength); a family default
    is a heap profile by construction."""
    if learned.reference_heights_world is None:
        return layer_profiles.RELIEF_CLASS_HEAP, None
    relief_class: str = layer_profiles.classify_relief(learned.reference_heights_world, learned.reference_region,
                                                       learned.profile)
    if relief_class in (layer_profiles.RELIEF_CLASS_HEAP, layer_profiles.RELIEF_CLASS_MASSIF):
        return relief_class, None
    return relief_class, (
        f"The reference ({learned.source}) measures relief class {relief_class}, not heap: its main relief comes from "
        f"{layer_profiles.RELIEF_CLASS_TOOL_HINTS[relief_class]}; keep these heaps a minor share (mode add, "
        f"strength_ratio {TERRACE_PLANET_STRENGTH_RATIO_RANGE})")


@dataclass(frozen=True)
class SeparatedRelief:
    """One generation with a separator plan: the relief, the window it would write, and the approaches predicted on
    the written heights (empty without separators, which leave nothing to verify)."""
    generated: relief_generator.GeneratedRelief
    written: shaping.Window
    is_on_floor_datum: bool
    datum_offset_world: float
    predicted_approaches: tuple[playability.BaseApproach, ...]
    separation_misses: int


def _generate_separated_relief(context: AgentContext, learned: LearnedRelief, window: shaping.Window,
                               held: shaping.Window, region: np.ndarray, heap_region: np.ndarray, mode: str,
                               seed: int, strength_ratio: float, base_sites: tuple[base_backing.TeamBaseSite, ...],
                               reserved_yards: tuple[relief_generator.BaseSite, ...],
                               separators: tuple[relief_generator.BaseSeparators, ...],
                               approach_range: tuple[int, int],
                               separation: base_separators.BaseSeparation) -> SeparatedRelief:
    document: MapDocument = context.document
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(region, learned.profile, seed,
        strength_ratio, heap_region, base_sites=tuple(base.site for base in base_sites), yard_sites=reserved_yards,
        separators=separators, shelf_room=build_shelf_room(learned))
    relief_world: np.ndarray = generated.heights_world[window.rows, window.cols]
    current_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
    # Replace keeps the polygon's mean height so the interior neither sinks nor rises against its surroundings.
    base_world: np.ndarray | float = (float(current_world[window.weight > 0].mean()) if mode == RELIEF_MODE_REPLACE
                                      else current_world)
    is_on_floor_datum: bool = mode == RELIEF_MODE_REPLACE and is_untouched_ground(document, current_world, window)
    datum_offset_world: float = 0.0
    if is_on_floor_datum:
        generated_floor_world: float = relief_profile.measure_floor_height_world(generated.heights_world, heap_region)
        # The untouched border outside the window keeps the old ground level (untouched ground is flat, so the window
        # mean is that level), so the generated floor is set on it and the datum moves both onto the learned floor
        # together.
        if has_border_outside_window(document, window):
            base_world -= generated_floor_world
        datum_offset_world = measure_floor_datum_offset_world(document, base_world + generated_floor_world,
                                                              learned.profile)
    written: shaping.Window = (build_floor_datum_window(document, window, base_world + relief_world,
                                                        datum_offset_world) if is_on_floor_datum
                               else replace(held, target=base_world + relief_world))
    if not separators:
        return SeparatedRelief(generated, written, is_on_floor_datum, datum_offset_world, (), 0)
    predicted_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    inside_world: np.ndarray = predicted_world[written.rows, written.cols]
    predicted_world[written.rows, written.cols] = inside_world + written.weight * (written.target - inside_world)
    # Only the separated bases are verified: a wrapped base's wall plans its own one opening.
    approaches: tuple[playability.BaseApproach, ...] = base_separators.measure_approaches(
        base_separators.predict_vehicle_crossable(context, predicted_world),
        tuple(base for base in base_sites if base.site.wrap is None), separation.sliver_max_width_world)
    return SeparatedRelief(generated, written, is_on_floor_datum, datum_offset_world, approaches,
                           base_separators.count_separation_misses(approaches, approach_range, separation))


def shape_reference_relief(context: AgentContext, arguments: ShapeReferenceReliefArguments) -> ToolResult:
    """Replace (or add to) the interior relief with new seeded relief generated from the learned profile.

    Plates, district pavement and stored road, river and canyon corridors are held as smooth_relief holds them;
    objects are reseated; one undo entry.
    """
    document: MapDocument = require_land(context)
    _require_rerun_allowed(document)
    mode: str = str(arguments.get("mode", RELIEF_MODE_REPLACE))
    strength_ratio: float = float(arguments.get("strength_ratio", DEFAULT_STRENGTH_RATIO))
    seed: int = int(arguments.get("seed", DEFAULT_SEED))
    learned: LearnedRelief = read_learned_relief(context, arguments)
    relief_class: str
    relief_class_warning: str | None
    relief_class, relief_class_warning = describe_relief_class(learned)
    scope: str
    window: shaping.Window
    scope, window = _choose_window(document, arguments, learned)
    if mode == RELIEF_MODE_REPLACE:
        _require_replace_allowed(document, window)
    region: np.ndarray = _find_generated_region(document, window)
    # Massifs stay where the profile was learned, the playable area; beyond it the band gets open ground only, as the
    # shipped unframed maps' bands hold rolling billows and swells rather than massifs.
    heap_region: np.ndarray = (region & _find_generated_region(document, _build_playable_window(document))
                               if scope == REGION_WHOLE_MAP else region)
    before: ReliefMetrics = measure_relief_metrics(document)
    massifs_before: MassifReport = measure_massif_report(document)
    held: shaping.Window = hold_kept_ground(document, window)
    planet: str = str(fields.read_value(document, "map.planet_name") or "")
    approach_range: tuple[int, int]
    separation: base_separators.BaseSeparation
    yard: base_backing.ReferenceYard | None
    if "reference_map" in arguments:
        assert context.game is not None, "shape_reference_relief requires a configured game for a named reference"
        map_path: str
        reference_document: MapDocument
        map_path, reference_document = _open_named_reference(context.game, learned.source)
        provider: TemplateProvider = headless.provider_for(reference_document, reference.stock_context(context.game))
        approach_range = measure_reference_approach_range(reference_document, provider)
        separation = (base_separators.measure_base_separation(reference_document, provider, map_path)
                      or base_separators.SHIPPED_BASE_SEPARATION)
        yard = base_backing.measure_reference_yard(map_path, reference_document, provider)
    else:
        approach_range = read_reference_approach_range(context, planet)
        separation = base_separators.read_base_separation(context, planet)
        yard = base_backing.read_reference_yard(context, planet)
    # A base whose reference team stands in a ring keeps that team's yard clear and gets a shelf and rim masses round
    # it; the others keep the shipped median yard and one heap behind.
    rings: dict[int, base_backing.RingPlan] = base_separators.plan_team_rings(context, yard, separation)
    base_sites: tuple[base_backing.TeamBaseSite, ...] = base_backing.read_base_sites(
        context, heap_region, skip_backed=mode != RELIEF_MODE_REPLACE, rings=rings)
    yard_sites: tuple[base_backing.TeamBaseSite, ...] = base_backing.read_base_sites(
        context, heap_region, skip_backed=False, rings=rings)
    reserved_yards: tuple[relief_generator.BaseSite, ...] = tuple(base.site for base in yard_sites)
    arrival_yard: relief_generator.BaseSite | None = base_backing.read_campaign_arrival_yard(document)
    if arrival_yard is not None:
        reserved_yards += (arrival_yard,)
    # A ring base's shelf leaves it the one opening it plans, so separator heaps split only the other bases' rings.
    separated_sites: tuple[base_backing.TeamBaseSite, ...] = tuple(base for base in base_sites if base.site.wrap is None)
    heap_counts: dict[int, int] = base_separators.list_starting_heap_counts(separated_sites, separation, approach_range)
    best: SeparatedRelief | None = None
    plan_attempts: int = 0
    for attempt in range(base_separators.SEPARATOR_PLAN_ATTEMPTS):
        plan_attempts = attempt + 1
        separators: tuple[relief_generator.BaseSeparators, ...] = base_separators.plan_base_separators(
            context, separated_sites, separation, heap_counts, seed, attempt)
        candidate: SeparatedRelief = _generate_separated_relief(context, learned, window, held, region, heap_region,
            mode, seed, strength_ratio, base_sites, reserved_yards, separators, approach_range, separation)
        if best is None or candidate.separation_misses < best.separation_misses:
            best = candidate
        # Without separators every attempt generates the same relief, so one is enough.
        if best.separation_misses == 0 or not separators:
            break
        heap_counts = base_separators.adjust_heap_counts(heap_counts, candidate.predicted_approaches, approach_range,
                                                         separation)
    assert best is not None, "SEPARATOR_PLAN_ATTEMPTS must allow at least one generation"
    generated: relief_generator.GeneratedRelief = best.generated
    short_seats: list[str] = base_backing.list_short_seats(base_sites, generated)
    if short_seats:
        # Refused before anything is written, so the call does not count towards MAX_RELIEF_RERUNS.
        raise AgentToolError(f"{'; '.join(short_seats)}: the base would stand in the open. Nothing was written; rerun "
                             "with another seed or move the marker nearer the playable edge (shipped median inset "
                             f"{base_backing.SHIPPED_BASE_EDGE_INSET_WORLD:g} world units).")
    written: shaping.Window = best.written
    is_on_floor_datum: bool = best.is_on_floor_datum
    datum_offset_world: float = best.datum_offset_world
    # base_approaches imports tools_frame through tools_forest, and tools_frame imports this module, so it is imported
    # where it is used.
    from . import base_approaches
    # Read before the step opens: the reference's rings open a map document, which a step refuses.
    approach_rule: base_approaches.ApproachRule = base_approaches.read_approach_rule(context)
    splits: tuple[base_approaches.BaseFit, ...] = ()
    # One step for the heights, the water table and the split separators: the tool's single undo entry.
    with document.agent_step(f"Agent: {RELIEF_TITLE}"):
        result: ToolResult = _apply_window(document, written, RELIEF_TITLE)
        if is_on_floor_datum and result.data["changed"]:
            shift_water_table(document, datum_offset_world)
        # a base the seating left short stayed short until fit_base_approaches, whose later call met
        # a stored plan's exit on the only split point; the split is free now, before any road.
        if result.data["changed"]:
            splits = base_approaches.split_short_bases(context, approach_rule)
            # In the step, so the sidecar record goes with the heights it describes on undo.
            record_generated_relief(document, generated, region, mode)
    if not result.data["changed"]:
        raise AgentToolError("shape_reference_relief changed no vertex: protect regions hold the whole area or the "
                             "new relief rounds to the current heights; unprotect the area or pick another polygon")
    _RELIEF_CALL_COUNTS[document] = _RELIEF_CALL_COUNTS.get(document, 0) + 1
    after: ReliefMetrics = measure_relief_metrics(document)
    massifs_after: MassifReport = measure_massif_report(document)
    massifs_learned: MassifReport = describe_learned_massifs(learned.profile, heap_region)
    novelty: novelty_calibration.NoveltyResult = _measure_novelty(
        context, learned, generated.heights_world, region)
    backing: list[base_backing.BaseBacking] = base_backing.measure_base_backing(
        context, yard_sites, generated.seated_base_labels, generated.massif_areas_hectares, base_sites, generated.seats,
        sliver_max_width_world=separation.sliver_max_width_world)
    warnings: list[str] = [relief_class_warning] if relief_class_warning else []
    warnings.extend(base_backing.list_base_backing_warnings(context, backing, approach_range))
    warnings.extend(warning for split in splits
                    for warning in base_approaches.list_short_count_warnings(split, approach_rule))
    massif_problems: list[str] = list_massif_problems(massifs_after, massifs_learned)
    corner_warning: str | None = describe_corner_departure(massifs_after, massifs_learned)
    if corner_warning is not None:
        warnings.append(corner_warning)
    needle_problems: list[str] = list_needle_problems(after, learned.reference_metrics)
    if needle_problems:
        warnings.append(f"The relief stands as needles against the reference: {'; '.join(needle_problems)}. Call "
                        "undo_edit and rerun once with another seed")
    if massif_problems:
        warnings.append(f"The massif report is off the reference: {'; '.join(massif_problems)}. Call undo_edit and rerun once "
                        "with another seed; do not reshape it with shape_landform or smooth_relief")
    is_deviation_cut: bool = (after.playable_standard_deviation_world_units
                              < MIN_REPLACE_DEVIATION_RATIO * before.playable_standard_deviation_world_units)
    if mode == RELIEF_MODE_REPLACE and is_deviation_cut:
        warnings.append(f"Replace cut the playable height deviation from "
                        f"{before.playable_standard_deviation_world_units:.1f} to "
                        f"{after.playable_standard_deviation_world_units:.1f} world units; if the earlier relief was "
                        "deliberate (terraces, a raised district), call undo_edit and use mode add")
    if novelty_calibration.is_novelty_exceeded(novelty):
        null_note: str = ("" if novelty["reference_null_correlation"] is None else
                          f" (the best unrelated shipped map reads {novelty['reference_null_correlation']})")
        warnings.append(f"A window of the new relief correlates {novelty['max_reference_correlation']} with the "
                        f"reference, above {novelty['novelty_warning_correlation']}{null_note}; call undo_edit and "
                        "rerun once with another seed")
    summary: str = (f"{result.summary}; relief generated over the {scope} from {learned.source} ({mode}, strength "
                    f"{strength_ratio:g}, {generated.massif_count} massifs, largest "
                    f"{massifs_after.largest_massif_hectares:.0f} ha against a learned 90th percentile of "
                    f"{massifs_learned.massif_area_p90_hectares:.0f}, corridor {massifs_after.corridor_p50_world:.0f} "
                    f"against {massifs_learned.corridor_p50_world:.0f}); mean slope "
                    f"{before.playable_mean_slope_degrees:.2f} -> {after.playable_mean_slope_degrees:.2f} degrees, "
                    f"flat share {before.playable_flat_share:.0%} -> {after.playable_flat_share:.0%}")
    gates: dict[str, ReliefGate] = {**_measure_needle_gates(after, learned.reference_metrics),
                                   **_measure_massif_gates(massifs_after, massifs_learned)}
    correlation: object = novelty.get("max_reference_correlation")
    if correlation is not None:
        gates["max_reference_correlation"] = _measure_gate(float(correlation),
            maximum=float(novelty["novelty_warning_correlation"]))
    data: dict[str, object] = {
        **result.data, "profile_source": learned.source, "relief_class": relief_class, "region": scope,
        "reference_frame_type": learned.frame_type, "base_backing": backing,
        "base_separators": {**asdict(separation), "seated_heaps": generated.seated_separator_count,
                            "plan_attempts": plan_attempts},
        "base_splits": [base_approaches.describe_fit(split) for split in splits],
        "profile": _round_profile(learned.profile),
        "mode": mode, "strength_ratio": strength_ratio, "seed": seed, "massif_count": generated.massif_count,
        "massif_area_share": round(float(generated.massif_mask[region].mean()), 3),
        "before": _round_metrics(before), "after": _round_metrics(after),
        "floor_height_world": {"after": round(relief_profile.measure_floor_height_world(
                                   document.heights.astype(np.float64) * document.height_scale, heap_region), 1),
                               "learned": round(learned.profile.floor_height_world, 1),
                               "set_on_learned_datum": is_on_floor_datum},
        "reference": _round_metrics(learned.reference_metrics), "gates": gates,
        "shelf_room": _round_shelf_room(learned),
        "massifs": {"before": _round_massifs(massifs_before), "after": _round_massifs(massifs_after),
                    "learned": _round_massifs(massifs_learned)}, **novelty}
    if warnings:
        data["warnings"] = warnings
    return ToolResult(summary, data)


class ShapeReferenceReliefArguments(TypedDict, total=False):
    """The shape_reference_relief tool's arguments (schema in register_relief_tools): all optional."""
    reference_map: str
    family: Family
    polygon: list[list[float]]
    falloff: float
    seed: int
    strength_ratio: float
    mode: Literal["replace", "add"]


def register_relief_tools() -> None:
    register(ToolSpec("shape_reference_relief", "Shape reference relief",
        f"Read placed Team markers, reserve their {relief_generator.BASE_YARD_RADIUS_WORLD:g}-world-unit yards and seat "
        f"learned massifs of the shipped backing size ({relief_generator.BACKING_MASSIF_AREA_PERCENTILE_RATIO * 100:.0f}th area "
        "percentile) behind them; a base whose team on the planet's shipped skirmish map stands in a ringed yard (Hoth "
        "Team 0, not Team 1) instead takes that team's yard: a levelled floor raised as a shelf by its step, a scarp "
        "round it, rim masses at its back and a ramp with a mouth guard on its front. Reports base_backing with seating, asked and seated bearings, area against its target and "
        "measured approaches, refusing (nothing written) when a seat is under half its target and warning when the "
        "approach count is outside the reference's range. When the "
        "planet's shipped skirmish map separates its base approaches with steep rock, it also seats small heaps on each "
        "seated base's front arc at the approach ring radius, sized from that map's separator widths and spaced by its "
        "opening width, avoiding stored base-exit roads, so the base gets the reference's approach count; it verifies "
        f"the count and the ring's open share on the predicted heights and replans up to "
        f"{base_separators.SEPARATOR_PLAN_ATTEMPTS} times, reporting base_separators (learned widths, class, seated "
        "heaps, plan attempts). A base still under the reference's fewest approaches then gets fit_base_approaches' "
        "split of its widest opening in the same undo step, reported as base_splits, with a warning naming the "
        "cause when one stays short. Place Team markers before "
        "relief. Generate new interior relief in one step from the planet's learned relief profile: discrete "
        "rock massifs (bodies with lumps on them) of the reference's count, size and spacing, a valley of the "
        "reference's corridor width between every two (where routes run; massifs never merge), open, mostly flat "
        "valley floors with broad soft rises and scattered rolling mounds, plus, on a reference without a frame, a "
        "band of dense rolling billows beyond the playable edge. The massif count, size, elongation, height, flank "
        "and evenness, corridor width, band spectrum (150, 600 and 2400 world units), lump size, open-ground slope, "
        "rolling flank slope, rolling share and band slope are measured on the shipped "
        "reference (by default the planet's skirmish map, as compare_to_census picks it; a family default for "
        "planets without one). Nothing is copied from the reference; the result reports its highest correlation "
        "with it and warns above the best unrelated shipped map's (reference_null_correlation) plus "
        f"{novelty_calibration.NOVELTY_NULL_MARGIN:g}. Reports before, after and reference mean slope, steep share, "
        f"flat share (under {relief_profile.FLAT_SLOPE_DEGREES:g} degrees), rolling share "
        f"({relief_profile.ROLLING_SLOPE_MIN_DEGREES:g}-{relief_profile.ROLLING_SLOPE_MAX_DEGREES:g} degrees), "
        f"fine relief, blob kurtosis, cliff share (over {reference.CLIFF_SLOPE_DEGREES:g} degrees) and height "
        "deviation, warning when kurtosis or cliff share stand over the reference's limits, a massif report (massif count, median, 90th-percentile and largest area, corridor width and band "
        "spectrum, before, after and learned) that warns when the result fails the construction checks, and the "
        "reference's relief_class; on a tier or flat reference it warns and names the generator that suits it "
        "(shape_reference_tiers for tiers); massif references are built here at full strength. Plates, pavement "
        "and stored corridors are held; objects are reseated. Add shelves, canyons and "
        f"fords afterwards. Refused after the first call plus {MAX_RELIEF_RERUNS} reruns on one map in either mode, "
        "in mode replace once plateau terraces or carved corridors exist, and when it would change no vertex.", {
            "type": "object", "additionalProperties": False, "properties": {
                "reference_map": {"type": "string",
                                  "description": "Shipped land map path or file name to learn from, e.g. "
                                                 "_MP_LAND_TATOOINE.TED."},
                "family": {"type": "string", "enum": list(landmarks.FAMILIES),
                           "description": "Use this planet family's default profile instead of a shipped map "
                                          f"({', '.join(relief_profile.FAMILY_RELIEF_PROFILES)} have their own; "
                                          "the others use the temperate one)."},
                "polygon": {**POLYGON, "description": "Area to reshape; default the whole map when the reference "
                            "(or family) has no frame, else the playable area, fading out over "
                            f"{DEFAULT_PLAYABLE_FALLOFF_WORLD:g} world units beyond its edge. The result reports "
                            "the region used."},
                "falloff": {**RELIEF_FALLOFF_SCHEMA, "description": "Smooth border outside the polygon in world "
                            "units; required with a polygon, at least the shape_landform minimum, because a hard "
                            "polygon edge leaves a straight terrain step."},
                "seed": {"type": "integer"},
                "strength_ratio": {"type": "number", "minimum": 0, "maximum": MAX_STRENGTH_RATIO,
                                   "description": "Multiplier on the massif and swell heights (the broad trend is "
                                                  f"kept); default {DEFAULT_STRENGTH_RATIO:g} matches the profile. "
                                                  f"{TERRACE_PLANET_STRENGTH_RATIO_RANGE} suits terrace or channel "
                                                  "planets."},
                "mode": {"type": "string", "enum": list(RELIEF_MODES),
                         "description": "replace (default) swaps the interior relief for the generated one, keeping "
                                        "the polygon's mean height (on untouched flat ground it sets the floor at "
                                        "the reference's floor height instead; refused over plateau terraces or "
                                        "carved corridors, which it would flatten); add lays it over the current "
                                        "relief."}}},
        # Own transaction: learning from a shipped map opens a second MapDocument, which an agent step refuses; the
        # one agent step around the height and water table writes is the tool's single undo entry.
        True, shape_reference_relief, transaction="own"))
