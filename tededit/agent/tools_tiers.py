"""shape_reference_tiers: generate learned tier relief and report the placed Team markers' approaches.

Owns choosing the tier profile (the planet's shipped skirmish map, else its family's tier maps pooled, else the shipped
default), refusing a reference of another relief class with the tool that suits it, the write through the agent
terrain window with plates and corridors held, a learned sunk basin and its water table, the level-share gate, the
edge-variation and surface reports, the connecting-ramps report, the terraces report a district can be placed from,
and the novelty check. Measuring lives in tededit.agent.authoring.tier_profile, synthesis in tededit.agent.authoring.tier_generator and
tededit.agent.authoring.tier_cliffs; shipped maps are measurement sources only. It does not
carve canyons (carve_path River) or build a district's ramparts (build_district).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal, TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import shaping
from tededit.agent.authoring import landmarks, relief_profile, relief_raster, tier_generator, tier_profile
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.agent.authoring.relief_profile import SQUARE_WORLD_PER_HECTARE, ReliefProfile
from tededit.agent.authoring.tier_profile import EdgeVariation, SunkBasin, TierProfile
from tededit.agent.authoring.landmarks import Family

from . import base_backing, census, layer_profiles, playability, reference, tools_water
from .layer_profiles import LayerProfiles, LayerTargets
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_relief import (FULL_WEIGHT_RATIO, ReliefMetrics, _build_playable_window, _build_whole_map_window,
                           _find_generated_region, _round_metrics, measure_relief_metrics)
from .tools_terrain import POLYGON, RELIEF_FALLOFF_SCHEMA, _apply_window, _relief_window, hold_kept_ground, require_land

DEFAULT_SEED = 0
MODE_REPLACE = "replace"
MODES: tuple[str, ...] = (MODE_REPLACE, "add")
REGION_WHOLE_MAP = "whole map"
REGION_POLYGON = "polygon"
# The generated level shares must land this close to the profile's; the cut solves them exactly, so a miss means
# held ground or a polygon left too little room.
MAX_LEVEL_SHARE_DEPARTURE_RATIO = 0.1
# Tier novelty is read on windows this wide: a 1200-unit window holds one cliff, which correlates 0.79-0.89 with any
# stepped map (Endor's included), while a 2400-unit window holds a layout of terraces (Mandalore seed 0: 0.55 against
# Mandalore, 0.40-0.44 against Yavin, Naboo and Endor; the reference against itself 1.0).
TIER_NOVELTY_WINDOW_WORLD = 2400.0
SOURCE_DEFAULT = "default tier profile (the shipped tier maps pooled)"
UNDO_TITLE = "Shape reference tiers"

# Shipped reference heights and relief regions per game install and map path, for the novelty check and the surface
# profile only; never serialized.
_REFERENCE_HEIGHTS: WeakKeyDictionary[GameData, dict[str, tuple[np.ndarray, np.ndarray]]] = WeakKeyDictionary()
# Surface profiles learned per game install and map path (measuring one takes seconds); never serialized.
_SURFACE_PROFILES: WeakKeyDictionary[GameData, dict[str, ReliefProfile]] = WeakKeyDictionary()
# Sunk basins learned per game install and map path (None for a reference without one); never serialized.
_SUNK_BASINS: WeakKeyDictionary[GameData, dict[str, SunkBasin | None]] = WeakKeyDictionary()


@dataclass(frozen=True)
class LearnedTiers:
    profile: TierProfile
    source: str
    reference_maps: tuple[str, ...]      # the tier maps the profile was measured on; empty for the default


@dataclass(frozen=True)
class Terrace:
    """A level's largest connected flat ground: where a district or base can sit on one level."""
    height_world: float
    area_hectares: float
    centre_world: tuple[float, float]


def _build_other_class_error(relief_class: str, source: str) -> AgentToolError:
    return AgentToolError(f"The reference ({source}) measures relief class {relief_class}, not tier; use "
                          f"{layer_profiles.RELIEF_CLASS_TOOL_HINTS[relief_class]}")


def _pool_family_tiers(targets: LayerTargets, source: str) -> LearnedTiers:
    assert targets.pool is not None, "pool targets carry a pool"
    if not targets.pool.profiles:
        return LearnedTiers(tier_profile.DEFAULT_TIER_PROFILE, SOURCE_DEFAULT, ())
    if targets.pool.relief_class != layer_profiles.RELIEF_CLASS_TIER:
        raise _build_other_class_error(targets.pool.relief_class, source)
    members: list[tuple[str, LayerProfiles]] = [(path, profiles) for path, profiles in
                                                zip(targets.maps, targets.pool.profiles) if profiles.tiers is not None]
    pooled: TierProfile = tier_profile.pool_tier_profiles([profiles.tiers for _, profiles in members])
    return LearnedTiers(pooled, f"{source}, tiers pooled over its {len(members)} tier maps",
                        tuple(path for path, _ in members))


def read_learned_tiers(context: AgentContext, arguments: ShapeReferenceTiersArguments) -> LearnedTiers:
    """The planet reference's tiers, a family pool's, or the default; a reference of another class is refused."""
    targets: LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(context, arguments.get("family"),
                                                        arguments.get("reference_map"))
    if targets.reference is None:
        return _pool_family_tiers(targets, source)
    if targets.reference.tiers is None:
        raise _build_other_class_error(targets.reference.relief_class, source)
    return LearnedTiers(targets.reference.tiers, source, targets.maps)


def _read_reference_heights(context: AgentContext, map_path: str) -> tuple[np.ndarray, np.ndarray]:
    assert context.game is not None, "reference maps come from a configured game"
    cached: dict[str, tuple[np.ndarray, np.ndarray]] = _REFERENCE_HEIGHTS.setdefault(context.game.data, {})
    if map_path not in cached:
        stock_data: GameData = reference.stock_context(context.game).data
        document: MapDocument = MapDocument.from_bytes(stock_data.read(map_path), persist_cache=False)
        cached[map_path] = (document.heights.astype(np.float64) * document.height_scale,
                            census.build_relief_region(document))
    return cached[map_path]


def _find_mesa_mask(mesa_masks: list[np.ndarray] | tuple[np.ndarray, ...], shape: tuple[int, int]) -> np.ndarray:
    return np.logical_or.reduce(mesa_masks) if mesa_masks else np.zeros(shape, dtype=bool)


def _measure_surface_profile(heights_world: np.ndarray, region: np.ndarray, profile: TierProfile) -> ReliefProfile:
    mesa_mask: np.ndarray = _find_mesa_mask(tier_profile.find_mesas(heights_world, region,
                                                                    profile.level_heights_world), region.shape)
    residual_world: np.ndarray
    surface: np.ndarray
    residual_world, surface = tier_profile.measure_level_surface(heights_world, region, profile.level_heights_world,
                                                                 mesa_mask)
    try:
        return relief_profile.measure_relief_profile(residual_world, surface)
    except ValueError:
        # Levels without rough outcrops still carry swells: the default heap shapes, rescaled to the learned spread.
        return relief_profile.DEFAULT_RELIEF_PROFILE


def learn_surface_profile(context: AgentContext, learned: LearnedTiers) -> ReliefProfile:
    """The heaps and swells on the reference's level surfaces (its relief once the level step is removed); for a pool
    or the default, the shipped default relief profile. generate_tiers rescales either to the tier profile's
    surface_rms_world, so this only sets the shapes."""
    if len(learned.reference_maps) != 1 or context.game is None:
        return relief_profile.DEFAULT_RELIEF_PROFILE
    map_path: str = learned.reference_maps[0]
    cached: dict[str, ReliefProfile] = _SURFACE_PROFILES.setdefault(context.game.data, {})
    if map_path not in cached:
        cached[map_path] = _measure_surface_profile(*_read_reference_heights(context, map_path), learned.profile)
    return cached[map_path]


def learn_sunk_basin(context: AgentContext, learned: LearnedTiers) -> SunkBasin | None:
    """The planet reference's sunk basin under its water table (tier_profile.measure_sunk_basin); None for a pool, the
    default, a session without a game or a reference whose water is no sunk level, which get no basin and keep the
    current table."""
    if len(learned.reference_maps) != 1 or context.game is None:
        return None
    map_path: str = learned.reference_maps[0]
    cached: dict[str, SunkBasin | None] = _SUNK_BASINS.setdefault(context.game.data, {})
    if map_path not in cached:
        document: MapDocument = MapDocument.from_bytes(reference.stock_context(context.game).data.read(map_path),
                                                       persist_cache=False)
        heights_world: np.ndarray
        region: np.ndarray
        heights_world, region = _read_reference_heights(context, map_path)
        cached[map_path] = tier_profile.measure_sunk_basin(heights_world, region,
                                                           reference.read_water_level_world(document),
                                                           learned.profile.level_heights_world)
    return cached[map_path]


def measure_tier_novelty(context: AgentContext, learned: LearnedTiers, generated_world: np.ndarray,
                         region: np.ndarray) -> float | None:
    """The highest correlation of the generated tiers with any reference tier map; None without one or a game."""
    if not learned.reference_maps or context.game is None:
        return None
    correlations: list[float] = [
        relief_profile.measure_max_reference_correlation(generated_world, region,
                                                         *_read_reference_heights(context, map_path),
                                                         TIER_NOVELTY_WINDOW_WORLD)
        for map_path in learned.reference_maps]
    return max(correlations)


def find_terraces(generated: tier_generator.GeneratedTiers, region: np.ndarray, profile: TierProfile,
                  offset_world: float) -> list[Terrace]:
    """Per level (raised by offset_world), its largest connected ground inside region and off the next level and the
    mesas."""
    mesas: np.ndarray = (np.logical_or.reduce(generated.mesa_masks) if generated.mesa_masks
                         else np.zeros(region.shape, dtype=bool))
    upper_masks: list[np.ndarray] = [*generated.level_masks[1:], np.zeros(region.shape, dtype=bool)]
    terraces: list[Terrace] = []
    for height_world, level_mask, upper_mask in zip(profile.level_heights_world, generated.level_masks, upper_masks):
        labels: np.ndarray
        count: int
        labels, count = relief_raster.label_components(level_mask & ~upper_mask & ~mesas & region)
        if not count:
            continue
        largest: int = int(np.argmax(np.bincount(labels.ravel())[1:])) + 1
        rows: np.ndarray
        cols: np.ndarray
        rows, cols = np.nonzero(labels == largest)
        terraces.append(Terrace(round(height_world + offset_world, 1),
                                round(rows.size * shaping.CELL ** 2 / SQUARE_WORLD_PER_HECTARE, 1),
                                (round(float(cols.mean()) * shaping.CELL), round(float(rows.mean()) * shaping.CELL))))
    return terraces


def build_base_discs(shape: tuple[int, int], bases: tuple[base_backing.TeamBaseSite, ...]) -> np.ndarray:
    """The cells within each Team marker's approach ring (playability.BASE_APPROACH_RADIUS_WORLD)."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    discs: np.ndarray = np.zeros(shape, dtype=bool)
    for base in bases:
        discs |= (np.hypot(cols * shaping.CELL - base.position_world[0], rows * shaping.CELL - base.position_world[1])
                  <= playability.BASE_APPROACH_RADIUS_WORLD)
    return discs


def _choose_window(document: MapDocument, arguments: ShapeReferenceTiersArguments) -> tuple[str, shaping.Window]:
    """A polygon, else the whole map: a playable-area window would fade every tier that reaches the playable edge
    into a straight step along it; levels run on under the band, where frame_map raises the rim."""
    if "polygon" in arguments or "falloff" in arguments:
        return REGION_POLYGON, _relief_window(document, arguments, "shape_reference_tiers")
    return REGION_WHOLE_MAP, _build_whole_map_window(document)


def _find_share_region(document: MapDocument, scope: str, region: np.ndarray) -> np.ndarray:
    """Where level shares are cut and measured: the playable part of a whole-map region, as the profile was learned
    there."""
    if scope != REGION_WHOLE_MAP:
        return region
    return region & _find_generated_region(document, _build_playable_window(document))


def measure_level_offset_world(document: MapDocument, window: shaping.Window, mode: str,
                               profile: TierProfile) -> float:
    """What the levels are raised by: nothing over the whole map (the learned heights stand), the lowest level to the
    current mean height of a polygon's fade ring (so the polygon's border meets its surroundings flush), and in add
    mode the lowest level to zero (levels rise from the current relief)."""
    if mode != MODE_REPLACE:
        return -profile.base_level_world
    fade_ring: np.ndarray = (window.weight > 0) & (window.weight < FULL_WEIGHT_RATIO)
    if not fade_ring.any():
        return 0.0
    current_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
    return float(current_world[fade_ring].mean()) - profile.base_level_world


def _round_profile(profile: TierProfile) -> dict[str, object]:
    return {name: (tuple(round(item, 3) for item in value) if isinstance(value, tuple)
                   else round(value, 3) if isinstance(value, float) else value)
            for name, value in asdict(profile).items()}


def _report_edge_variation(generated: tier_generator.GeneratedTiers, share_region: np.ndarray,
                           profile: TierProfile) -> dict[str, dict[str, float]]:
    """How the cliffs vary along the level edges, generated against the profile: the spread of their run and height,
    how far a run holds, and ramps per km of edge."""
    measured: EdgeVariation = tier_profile.measure_edge_variation(generated.heights_world, share_region,
                                                                  profile.level_heights_world)
    return {"profile": {"run_log_sd": round(profile.edge_run_log_sd, 2),
                        "height_log_sd": round(profile.edge_height_log_sd, 2),
                        "run_correlation_world": round(profile.edge_run_correlation_world),
                        "ramps_per_km": round(profile.ramps_per_edge_km, 2)},
            "generated": {name: round(value, 2) for name, value in asdict(measured).items()}}


def _measure_surface_rms_world(generated: tier_generator.GeneratedTiers, share_region: np.ndarray,
                               profile: TierProfile) -> float:
    residual_world: np.ndarray
    surface: np.ndarray
    residual_world, surface = tier_profile.measure_level_surface(
        generated.heights_world, share_region, profile.level_heights_world,
        _find_mesa_mask(generated.mesa_masks, share_region.shape))
    return float(residual_world[surface].std()) if surface.any() else 0.0


def _report_basin(document: MapDocument, basin: SunkBasin, level_heights_world: list[float]) -> dict[str, float | int]:
    """The sunk basin's water as written against the learned basin: its share of the map and of it inside the
    playable area, the table, and wet cells on the counted levels (ground within half the smallest spacing of one),
    which a basin never floods."""
    table_world: float | None = reference.read_water_level_world(document)
    assert table_world is not None, "a written basin renders water"
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    wet: np.ndarray = heights_world < table_world
    levels_world: np.ndarray = np.asarray(level_heights_world)
    half_spacing_world: float = float(np.min(np.diff(levels_world))) / 2
    is_on_level: np.ndarray = np.abs(heights_world[..., None] - levels_world).min(axis=-1) < half_spacing_world
    return {"table_world": round(table_world, 1), "learned_share": round(basin.map_share, 4),
            "share": round(float(wet.mean()), 4),
            "learned_playable_share": round(basin.map_share * basin.region_share_ratio, 4),
            "playable_share": round(float(np.mean(wet & reference.build_playable_mask(document))), 4),
            "wet_cells_on_levels": int(np.count_nonzero(wet & is_on_level))}


def _report_connecting_ramps(generated: tier_generator.GeneratedTiers) -> dict[str, object]:
    """The ramps laid to join sealed compartments (foot and head in world units) and any compartment none joined."""
    return {"min_compartment_hectares": tier_generator.MIN_CONNECTED_COMPARTMENT_HECTARES,
            "ramps_world": [[[round(end[1] * shaping.CELL), round(end[0] * shaping.CELL)]
                             for end in (ramp.foot, ramp.head)] for ramp in generated.connecting_ramps],
            "unjoined_compartments_hectares": [round(hectares, 1)
                                               for hectares in generated.unjoined_compartments_hectares]}


def _collect_warnings(profile: TierProfile, shares: tuple[float, ...], placed_mesas: int,
                      correlation: float | None) -> list[str]:
    warnings: list[str] = []
    departure: float = max(abs(share - target) for share, target in zip(shares, profile.level_area_shares))
    if departure > MAX_LEVEL_SHARE_DEPARTURE_RATIO:
        warnings.append(f"A level's share departs {departure:.2f} from the profile (gate "
                        f"{MAX_LEVEL_SHARE_DEPARTURE_RATIO:g}): held plates, corridors or a small polygon left too "
                        "little room; give the tiers a larger area")
    if placed_mesas < profile.mesa_count:
        warnings.append(f"Only {placed_mesas} of the profile's {profile.mesa_count} mesas found room on the top level")
    if correlation is not None and correlation > relief_profile.NOVELTY_MAX_CORRELATION:
        warnings.append(f"A {TIER_NOVELTY_WINDOW_WORLD:g}-unit window of the tiers correlates {correlation:.3f} with "
                        f"a reference (warning above {relief_profile.NOVELTY_MAX_CORRELATION:g}); try another seed")
    return warnings


def shape_reference_tiers(context: AgentContext, arguments: ShapeReferenceTiersArguments) -> ToolResult:
    """Replace (or raise on) the relief of the whole map or a polygon with new seeded tiers; plates, district
    pavement and stored corridors are held; objects are reseated; one undo entry."""
    document: MapDocument = require_land(context)
    seed: int = int(arguments.get("seed", DEFAULT_SEED))
    mode: str = str(arguments.get("mode", MODE_REPLACE))
    learned: LearnedTiers = read_learned_tiers(context, arguments)
    profile: TierProfile = learned.profile
    scope: str
    window: shaping.Window
    scope, window = _choose_window(document, arguments)
    region: np.ndarray = _find_generated_region(document, window)
    share_region: np.ndarray = _find_share_region(document, scope, region)
    before: ReliefMetrics = measure_relief_metrics(document)
    # Tier relief seats no backing: holding a level across a yard closed bases in, and a mesa behind them starved
    # the marker planner (urban replay seeds 0-2), so the markers are only read for the approach report.
    bases: tuple[base_backing.TeamBaseSite, ...] = base_backing.read_base_sites(context, share_region, skip_backed=False)
    # A basin is cut along the grid edge and its table set from the learned heights, so only a whole-map replace
    # takes one.
    basin: SunkBasin | None = (learn_sunk_basin(context, learned)
                               if scope == REGION_WHOLE_MAP and mode == MODE_REPLACE else None)
    generated: tier_generator.GeneratedTiers = tier_generator.generate_tiers(
        region, profile, seed, share_region, learn_surface_profile(context, learned), basin,
        build_base_discs(region.shape, bases),
        is_outline_warp_enabled=layer_profiles.read_document_role(document) == layer_profiles.ROLE_CAMPAIGN)
    offset_world: float = measure_level_offset_world(document, window, mode, profile)
    current_world: np.ndarray = document.heights[window.rows, window.cols].astype(np.float64) * document.height_scale
    target_world: np.ndarray = (generated.heights_world[window.rows, window.cols] + offset_world
                                + (0.0 if mode == MODE_REPLACE else current_world))
    written: shaping.Window = replace(hold_kept_ground(document, window), target=target_world)
    result: ToolResult
    if generated.table_world is None:
        result = _apply_window(document, written, UNDO_TITLE)
    else:
        # One step for the heights and the basin's table: the tool's single undo entry.
        with document.agent_step(f"Agent: {UNDO_TITLE}"):
            result = _apply_window(document, written, UNDO_TITLE)
            if result.data["changed"]:
                tools_water.set_basin_water_table(document, generated.table_world + offset_world)
    shares: tuple[float, ...] = tier_profile.measure_level_area_shares(
        generated.heights_world, share_region, profile.level_heights_world,
        _find_mesa_mask(generated.mesa_masks, region.shape))
    correlation: float | None = measure_tier_novelty(context, learned, generated.heights_world, share_region)
    after: ReliefMetrics = measure_relief_metrics(document)
    terraces: list[Terrace] = find_terraces(generated, share_region, profile, offset_world)
    mesa_hectares: list[float] = [round(float(mesa.sum()) * shaping.CELL ** 2 / SQUARE_WORLD_PER_HECTARE, 1)
                                  for mesa in generated.mesa_masks]
    levels: list[dict[str, float]] = [
        {"height_world": round(height_world + offset_world, 1), "target_share": round(target, 3),
         "share": round(share, 3)}
        for height_world, target, share in zip(profile.level_heights_world, profile.level_area_shares, shares)]
    # Tier relief opens no reference, so it counts with the edit guard's shipped sliver width.
    backing: list[base_backing.BaseBacking] = base_backing.measure_base_backing(
        context, bases, (), (), (), sliver_max_width_world=playability.measure_sliver_max_width_world(None))
    warnings: list[str] = _collect_warnings(profile, shares, len(generated.mesa_masks), correlation)
    warnings.extend(base_backing.list_tier_approach_warnings(context, backing))
    if generated.unjoined_compartments_hectares:
        warnings.append(f"No connecting ramp joined sealed compartments of "
                        f"{', '.join(f'{hectares:.0f}' for hectares in generated.unjoined_compartments_hectares)} ha "
                        "to the open map; undo_edit and rerun once with another seed")
    summary: str = (f"{result.summary}; {profile.tier_count} tiers over the {scope} from {learned.source} ({mode}, "
                    f"seed {seed}): level shares {', '.join(f'{share:.2f}' for share in shares)} against "
                    f"{', '.join(f'{share:.2f}' for share in profile.level_area_shares)}, "
                    f"{len(generated.mesa_masks)} mesas")
    data: dict[str, object] = {
        # A write that changed no vertex pushes no undo entry; the own-transaction check accepts that only when
        # changed is False rather than 0.
        **result.data, "changed": result.data["changed"] or False,
        "profile_source": learned.source, "profile": _round_profile(profile), "region": scope, "mode": mode,
        "seed": seed, "levels": levels, "mesa_count": len(generated.mesa_masks), "mesa_area_hectares": mesa_hectares,
        "base_backing": backing,
        "edge_falloff_world": {"profile": round(profile.edge_falloff_world, 1),
                               "generated": round(tier_profile.measure_edge_falloff_world(
                                   generated.heights_world, share_region, profile.level_heights_world), 1)},
        "edge_variation": _report_edge_variation(generated, share_region, profile),
        "surface_rms_world": {"profile": round(profile.surface_rms_world, 1),
                              "generated": round(_measure_surface_rms_world(generated, share_region, profile), 1)},
        "terraces": [asdict(terrace) for terrace in terraces],
        "connecting_ramps": _report_connecting_ramps(generated),
        "before": _round_metrics(before), "after": _round_metrics(after),
        "max_reference_correlation": None if correlation is None else round(correlation, 3),
        "novelty_warning_correlation": relief_profile.NOVELTY_MAX_CORRELATION}
    if basin is not None and generated.table_world is not None and result.data["changed"]:
        data["basin"] = _report_basin(document, basin, [level["height_world"] for level in levels])
    if warnings:
        data["warnings"] = warnings
    return ToolResult(summary, data)


class ShapeReferenceTiersArguments(TypedDict, total=False):
    """The shape_reference_tiers tool's arguments (schema in register_tier_tools): all optional."""
    reference_map: str
    family: Family
    polygon: list[list[float]]
    falloff: float
    seed: int
    mode: Literal["replace", "add"]


def register_tier_tools() -> None:
    register(ToolSpec("shape_reference_tiers", "Shape reference tiers",
        "Reports base_backing: each placed Team marker's measured approach count and ring openness (tier relief "
        "seats no backing; it warns on an open or closed base). Generate new tier relief for a tier-class reference: "
        "levels stacked by natural cliffs with irregular lobed outlines, plus flat-topped mesas on the top level. "
        "The level count, heights and spacing, each level's area share, the cliff run and how it varies along the "
        "edge, the ramps per km of edge, the relief left on the levels (heaps and swells), and the mesa count, size "
        "range and rise are measured on the shipped reference (by default the planet's skirmish map; for a planet "
        "without one, its family's tier maps pooled, or a shipped default). A heap, massif or flat reference is "
        "refused with the tool that suits it. Nothing is copied: the result reports each level's share against the "
        "profile, the generated cliff run, edge variation and surface relief against the profile, the mesas, the "
        "largest terrace per level (height, hectares, centre: place a district "
        "or base wholly on one), and its highest correlation with the reference tier maps over "
        f"{TIER_NOVELTY_WINDOW_WORLD:g}-unit windows, warning above {relief_profile.NOVELTY_MAX_CORRELATION:g}. "
        "Plates, district pavement and stored corridors are held, so a River carved first stays a canyon through the "
        "tiers; carving after works too. Upper levels keep a ledge clear of held ground, so existing plates and "
        "pavement stay on the lowest level. The levels already carry the reference's surface relief; do not add heaps "
        "over them with shape_reference_relief.",
        {"type": "object", "additionalProperties": False, "properties": {
            "reference_map": {"type": "string",
                              "description": "Shipped land map path or file name to learn from, e.g. "
                                             "_MP_LAND_MANDALORE.TED."},
            "family": {"type": "string", "enum": list(landmarks.FAMILIES),
                       "description": "Pool this planet family's shipped tier maps instead of the planet's map."},
            "polygon": {**POLYGON, "description": "Area to reshape; default the whole map (levels run on under the "
                        "band, where frame_map raises the rim). A polygon's border stays on the lowest level, set "
                        "flush with the ground around it."},
            "falloff": {**RELIEF_FALLOFF_SCHEMA, "description": "Smooth border outside the polygon in world units; "
                        "required with a polygon."},
            "seed": {"type": "integer"},
            "mode": {"type": "string", "enum": list(MODES),
                     "description": "replace (default) sets the area to the levels' heights; add raises the levels "
                                    "on the current relief (reported heights are then rises over it)."}}},
        # Own transaction: learning and the novelty check open shipped MapDocuments, which an agent step refuses; the
        # one height write is the tool's single undo entry.
        True, shape_reference_tiers, transaction="own"))
