"""paint_from_reference: generate the ground paint layer from a learned paint profile in one step;
paint_cliff_facings: repaint only the cliffs, channel banks included, in the reference's rock facing set.

Owns choosing the paint profile (the planet's shipped skirmish map, a named reference map, else the median member of
the planet family's or the whole cohort's shipped maps), loading the reference's ground textures into free slots,
composing base ground, slope-band rock split among tilted copies by facing and soft second-ground patch fields,
the single layer write, and the report against the reference (edge contrast, patch tone, carrier attribution, edge
raggedness, round patches, novelty, cliff projection agreement).
Measurement lives in tededit.agent.authoring.paint_profile. It relies on census._build_rim_playable_mask, MapDocument._apply_plane,
tools_paint._land_document and tools_relief._open_named_reference, as the other agent tools do. Shipped maps are measurement sources only: no reference paint is copied.
It never paints stored roads and trails, recorded plates and pavement, locked slots, editor-protected ground or
standing water and its shore; trails come from apply_layout and shores from the water layer. A ground zone
(reference.find_ground_zone) is no trail web: its dirt and sand are patches painted here, on one side of the map. Round sink_ponds'
ponds it holds only the shore their shore textures cover, and paints the rest.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import PurePath
from typing import NotRequired, TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import fields, headless, kernel, openness, paint_rules, seeded, shaping, slope_rule, terrain_noise
from tededit.agent.authoring import (
    landmarks,
    paint_profile,
    relief_generator,
    relief_profile,
    relief_raster,
    sites,
)
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.agent.authoring.landmarks import Family

from . import census, layer_profiles, novelty_calibration, reference
from .layer_profiles import PaintProfile
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_paint import (BAND_FEATURE_SCALE_WORLD, BAND_SLOPE_JITTER_DEGREES, MAX_MOTTLE_SCALE_WORLD,
                          NATURAL_RULE_MIN_SLOPE_DEGREES, _land_document, judge_border_rock_share,
                          list_road_paint_slots, protected_plate_mask, protected_road_mask, record_generated_paint)
from .tools_relief import _open_named_reference, read_learned_relief
from .tools_terrain import open_planet_reference
from .tools_water import rasterize_pond_water, read_pond_shore_textures

PAINT_TITLE = "Paint from reference"
DEFAULT_SEED = 0
# Shipped rock is crisp: a narrow dithered rim, under tools_paint.NATURAL_RULE_MAX_BLEND_WORLD.
ROCK_BLEND_WORLD = 20.0
ROCK_SEED_OFFSET = 307
# A gentler band's rock goes first to ground this close to the rock already chosen, ranked there by jittered slope.
# Ranking by distance alone grew smooth rings: Felucia's relief-only session lost texture_edge_contrast (0.021
# against a 0.025 floor) and its grass patches grew past the p90 gate.
BAND_ROCK_REACH_WORLD = 100.0
# A massif of at least this many hectares holding under this share of the rock all massifs hold together is bare
# (choose_massif_band_rock): shipped Hoth's massifs hold 0.36-0.52 rock, 0.77-1.1 of its 0.47 overall.
BARE_MASSIF_MIN_HECTARES = 10.0
BARE_MASSIF_ROCK_RATIO = 0.5
# Band rock in the play area stops at this share of the reference's rock share. Rock the session's steeper relief
# adds past it takes open ground from the patches, which carry most of a natural map's edge contrast: Felucia's
# relief-only session read texture_edge_contrast 0.0237 at 1.0 (floor 0.0247), 0.0251 at 0.95, 0.0263 under the old
# slope floor. Brief D's floor is 0.9 of the reference share.
MAX_ROCK_SHARE_REFERENCE_RATIO = 0.95
FLAT_ROCK_SEED_OFFSET = 6133
# Band rock is ranked within its band by slope low-passed at this scale (sigma 2 cells), so it gathers into bodies on
# the steeper heaps instead of thin rings along every contour. Shipped rock follows the blurred slope better than the
# raw one (Endor's slope-to-rock AUC 0.949 against 0.930); ranked by raw slope the forest put 0.34 of its rock in
# bands at most 2 cells thick (Endor 0.04), at this scale 0.08 in the offline replay of its relief.
ROCK_BODY_SLOPE_SCALE_WORLD = 80.0
# Border ground this close to the play edge (the first paint_profile.BORDER_DISTANCE_BAND_EDGES_WORLD band) takes the
# paint of its nearest playable vertex, so the edge line shows no change of rule.
EDGE_BAND_WIDTH_WORLD = paint_profile.BORDER_DISTANCE_BAND_EDGES_WORLD[1]
# Past that band the nearest play paint keeps on to this distance, behind a noise front: kept on this share of the
# ground just past the band, falling linearly to none at the reach. A hard switch to the border's own paint at the band
# drew a second seam; this
# blend keeps every line at or under 0.32 and the forest's 40-120 unit rock within 0.08 of Endor's (offline sweep).
EDGE_BLEND_REACH_WORLD = 160.0
EDGE_BLEND_START_KEPT_RATIO = 0.6
EDGE_BLEND_NOISE_SCALE_WORLD = 200.0
EDGE_BLEND_SEED_OFFSET = 6917
# Border rock past that band is placed by low-frequency noise at this feature scale against its distance share, so it
# thickens outward in irregular masses instead of fronts parallel to the edge.
BORDER_ROCK_NOISE_SCALE_WORLD = 300.0
BORDER_ROCK_SEED_OFFSET = 5303
# Shipped maps change paint on the play edge 0.6-0.9 times as often as just inside it (paint_profile.
# measure_edge_seam_ratio); over 1 is a seam.
MAX_EDGE_SEAM_RATIO = 1.0
PATCH_SEED_STRIDE = 7919
# A missing value normally means "keep the slot's own"; a reference slot with no bump texture must clear the normal
# map, or a reused slot keeps the bump of the texture it held before.
CLEARED_WHEN_NONE_FIELDS: frozenset[str] = frozenset({"terrain.layer_normal"})
# Patches in a trail texture (reference.is_trail_texture) stay this many vertex steps off stored road paint: one step
# past the reach at which the census reads a trail-texture slot's paint as a core strip of the trails it touches
# (reference.TRAIL_CORE_STRIP_REACH_VERTICES), so paint never adds stubs to the web apply_layout planned.
TRAIL_PATCH_ROAD_CLEARANCE_STEPS = reference.TRAIL_CORE_STRIP_REACH_VERTICES + 1
EDGE_NOISE_SEED_OFFSET = 4241
# Per-vertex noise mixed into the patch fields, in draw units (0-1): it dithers patch edges until their raggedness
# matches the reference's; each amplitude is tried and the closest is kept.
EDGE_NOISE_AMPLITUDES: tuple[float, ...] = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75)
# Patch fields start at the diameter of the reference's 90th-percentile patch and are rescaled this many times
# toward its measured patch size.
PATCH_SCALE_PASSES = 2
PATCH_SCALE_FACTORS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
PATCH_SHAPE_REFERENCE_LIMIT_RATIO = 2.0
PERIODICITY_REFERENCE_MARGIN_RATIO = 0.05
MIN_PATCH_SCALE_WORLD = shaping.CELL
PATCH_BOUNDARY_DENSITY_WEIGHT_RATIO = 2.0
MAX_EDGE_CONTRAST_REFERENCE_RATIO = census.REFERENCE_DEPARTURE_FACTOR_RATIO
FINE_TO_COARSE_SCALE_RATIO = 0.3
# Weights of the context rank against the noise when placing a patch slot; the one matching the reference's context
# correlation is kept per slot (0 is pure noise, the even mottle an earlier run reviews called a repeated blotch pattern;
# the grid stops below 1 so some noise always keeps the patch outlines ragged).
CONTEXT_WEIGHT_STEP_RATIO = 0.05
CONTEXT_WEIGHT_STEPS = 20
CONTEXT_WEIGHT_RATIOS: tuple[float, ...] = tuple(step * CONTEXT_WEIGHT_STEP_RATIO
                                                 for step in range(CONTEXT_WEIGHT_STEPS))
# Context gate: a slot whose reference correlation reaches CONTEXT_MIN_JUDGED_CORRELATION must land within this band
# of it on the session.
CONTEXT_MIN_JUDGED_CORRELATION = 0.05
CONTEXT_CORRELATION_BAND_RATIOS: tuple[float, float] = (0.5, 1.5)
# Patch families: patch textures linked by a learned adjacency lift of at least this are one family
# (Tatooine: W_Sand00, W_TatRockChannel, W_Desert_Rock05 and W_Desert_Rock01; its unlinked patch pairs read 0.3-1.9).
FAMILY_MIN_LIFT_RATIO = 2.0
# A family's members share one parent noise field, added to each member's draws at this weight: the first member
# takes the parent's lowest ground and each later one the next lowest, beside it (nested thresholds). The parent's
# features are as wide as the family's widest patch (p90 diameter), so a later member rings an earlier one; twice that
# width gathered the desert family into regions (W_Sand00 block spread 2.25 against Tatooine's 1.75).
FAMILY_PARENT_WEIGHT_RATIO = 2.0
FAMILY_PARENT_SCALE_RATIO = 1.0
FAMILY_PARENT_SEED_OFFSET = 8209
# Each family's quota is modulated by a low-frequency region field this many BLOCK_SHARE_BLOCK_CELLS blocks across;
# per texture, the amplitude whose pick spreads over the session's blocks nearest the reference's block share
# coefficient of variation (slot_block_share_cvs) is kept. Tatooine's patch textures read 0.96-2.47; even noise
# patches read about 0.6.
REGION_FIELD_SCALE_BLOCKS = 2.0
REGION_FIELD_SEED_OFFSET = 8737
REGION_AMPLITUDES: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
# The fit draws carry the middle edge noise amplitude: the patch trials' edge jitter evens the pick, and fitting
# without it left the desert's spreads under the reference's (W_Desert_Sand02 1.11 against 1.48).
REGION_FIT_EDGE_NOISE_AMPLITUDE = EDGE_NOISE_AMPLITUDES[len(EDGE_NOISE_AMPLITUDES) // 2]
# Ground-zone paint (PaintProfile.zone_textures) keeps to one side of the map, as shipped Dantooine keeps 0.96 of its
# dirt and sand on one half. The side faces one of this many directions, chosen by seed; its dividing
# line through the playable centre wanders up to ZONE_EDGE_WARP_WORLD either way at ZONE_EDGE_WARP_SCALE_WORLD, so the
# zone's edge does not run straight.
ZONE_SIDE_DIRECTIONS = 8
ZONE_SIDE_SEED_OFFSET = 9811
ZONE_EDGE_WARP_WORLD = 400.0
ZONE_EDGE_WARP_SCALE_WORLD = 1200.0
# Inside a painted zone the zone region places the zone textures, so their per-texture context and patch-size gates
# measure the region, not the paint; the zone is judged whole instead. Its half-map ratio must reach this floor (or
# the reference's own ratio when that is lower), and its largest opened piece must lie in this band of the
# reference's.
ZONE_MIN_HALF_MAP_RATIO = 0.85
ZONE_PIECE_REFERENCE_BAND_RATIOS: tuple[float, float] = (0.5, 2.0)
# Held pavement (plates) gets a ring of its highest-lift learned patch neighbours (Tatooine's W_Concrete00 meets
# W_Desert_Rock02 at lift 5.4 and W_Desert_Rock04 at 3.5): their draws drop by up to this weight within this reach.
PAVEMENT_RING_NEIGHBOURS = 2
PAVEMENT_RING_REACH_WORLD = 60.0
PAVEMENT_RING_WEIGHT_RATIO = 0.5
# The base speck fill draws which excess specks it fills from this stream offset of the paint seed.
SPECK_FILL_SEED_OFFSET = 9533
# Water and the ground this close to it belong to the water layer's shore paint.
SHORE_HOLD_WORLD = paint_profile.SHORE_REACH_WORLD
# Gates against the reference (the texture edge contrast floor is the census one).
MIN_EDGE_RAGGEDNESS_REFERENCE_RATIO = 0.7
# Clean, stair-stepped outlines score
# near 1; every shipped natural land skirmish map scores 1.6 or more (Kessel 1.64, the lowest).
MIN_EDGE_RAGGEDNESS_RATIO = 1.5
MAX_ROUND_PATCHES = 0
# A reference carrier holding this much of the edge contrast is a layer the session must build too.
MAJOR_CARRIER_MIN_SHARE_RATIO = 0.2
# The session's carrier is missing when it holds under this share of the reference carrier's edge contrast.
MISSING_CARRIER_RATIO = 0.5
MATERIAL_FIELD_PREFIX = "terrain.layer_"
LOCK_FIELD = "terrain.layer_lock"
TILT_FIELD = "terrain.layer_tilt_angle"
TEXTURE_FIELD = "terrain.layer_color"
TINT_FIELD = "terrain.layer_diffuse"
# A projection tilted less than this lays its texture nearly flat, so only a copy tilted this far can suit faces
# looking one way (paint_profile.measure_facing).
FACING_MIN_TILT_DEGREES = 20.0
# A texture is laid by facing only with at least this many facing copies: shipped sets are four copies a quarter turn
# apart (Endor, Naboo, Kessel, Ryloth, Mandalore, Geonosis, Alderaan). A lone tilted copy (Tatooine's W_TatRock01 slot
# 6, Corellia's, Dantooine's) suits one face only and must not become the texture's material for every face.
FACING_MIN_COPIES = 3
# Facing distances are divided by each facing's spread; a copy measured on faces all looking exactly one way would
# have none.
MIN_FACING_SPREAD_DEGREES = 1.0
# Cliff projection gate: the session's agreement must reach this share of the reference's own.
CLIFF_AGREEMENT_MIN_REFERENCE_RATIO = 0.8
Z_ANGLE_FIELD = "terrain.layer_z_angle"
# A reference without a facing set
# gets one generated: the shipped sets' technique, not a layout. The steepest rock texture in this many copies a
# quarter turn apart in z, tilted at the session's median cliff slope rounded to the step (so reruns on the same relief
# find the same materials and reuse their slots).
GENERATED_FACING_COPIES = 4
QUARTER_TURN_DEGREES = 90.0
GENERATED_TILT_STEP_DEGREES = 5.0
# A copy tilted positively at z faces ground falling towards this offset minus z (Endor, Naboo and Kessel's sets
# agree within 15 degrees).
FACING_Z_TO_DOWNHILL_OFFSET_DEGREES = 90.0
# The middle of the shipped facing copies' circular spreads (28-54 degrees on Endor, Naboo and Kessel).
GENERATED_FACING_SPREAD_DEGREES = 40.0
# Angles round-trip through the map's float storage (a written tilt of 40 reads back 39.9999988), so a generated
# material matches a slot's when its numbers lie this close (absolute, in each field's own unit).
MATERIAL_MATCH_TOLERANCE = 1e-4
CLIFF_FACINGS_TITLE = "Paint cliff facings"
# The cliff mix swaps textures by smooth noise drawn from this fixed seed (paint_cliff_facings takes no seed).
CLIFF_MIX_SEED = 9349
# A rock texture holding at least this share of the reference's cliff mix gets its own generated facing set in the
# cliff pass: Tatooine lays W_TatRock02 on 0.37 of its cliffs beside W_TatRock01's 0.44, and with only the steepest
# texture tilted the desert's cliff projection agreement fell to 0.39 (gate 0.55); its talus W_Desert_Rock03
# (0.02) stays untilted.
GENERATED_FACING_MIN_CLIFF_SHARE_RATIO = 0.2
# Steep ground this close to the bed (water under the table, stored corridor paint) is a channel bank, judged apart
# from the other cliffs: an earlier forest test's channel walls agreed 0.18 while its other cliffs agreed 0.93, because the shore
# hold kept paint_from_reference off them.
CHANNEL_BANK_REACH_WORLD = 2 * SHORE_HOLD_WORLD
REGION_CHANNEL_BANKS = "channel_banks"
REGION_OPEN_CLIFFS = "open_cliffs"
# Each region's cliff projection agreement must reach this. The seven shipped facing-set maps measure (2026-11-16,
# measure_cliff_region_agreements): banks 0.74 Alderaan, 0.79 Endor, 0.84 Mandalore; open cliffs 0.57 Mandalore to
# 0.88 Naboo. Just under the lowest shipped region, so every shipped map passes and an earlier run 0.18 walls fail.
MIN_REGION_CLIFF_AGREEMENT_RATIO = 0.55
CARRIER_LAYER_TOOLS: dict[str, str] = {
    paint_profile.CARRIER_TRAIL: "apply_layout with trail_mesh and texture_slot set to the trail slot",
    paint_profile.CARRIER_SHORE: "the water layer's shore paint",
    paint_profile.CARRIER_PAVEMENT: "district and base plate tools"}


@dataclass(frozen=True)
class MaterialVariant:
    texture: str
    share_ratio: float
    patch_scale_world: float
    material_fields: dict[str, object]
    facing: paint_profile.Facing | None = None     # a tilted copy laid on faces looking one way


class MaterialVariantReport(TypedDict):
    texture: str
    slot: int
    share_ratio: float
    material: dict[str, object]
    facing_degrees: NotRequired[float]


@dataclass(frozen=True)
class LearnedPaint:
    """A paint profile, where it came from, and what the session is judged against."""
    profile: PaintProfile
    source: str
    reference_edge_contrast: float | None
    reference_patch_tone_contrast: float | None
    slot_materials: dict[str, dict[str, object]]       # texture name -> material field name -> value
    reference_luminance: np.ndarray                    # per-vertex tone, used only by the novelty check
    reference_region: np.ndarray
    material_variants: tuple[MaterialVariant, ...] = ()
    # texture -> facing of its base material, for a texture laid as tilted copies by facing (choose_material_slots)
    base_facings: dict[str, paint_profile.Facing] = field(default_factory=dict)
    reference_cliff_projection_agreement: float | None = None
    reference_map: str = ""                            # the shipped map learned from; empty for a synthetic profile


class PaintGate(TypedDict):
    """One gate of the report: the session value against limits (a minimum, a maximum or both) from the reference."""
    metric: str
    value: float
    reference: NotRequired[float]
    minimum: NotRequired[float]
    maximum: NotRequired[float]
    passed: bool
    # A zone gate names the ground-zone textures whose patch-shape and context gates it stands in for.
    replaces_texture_gates: NotRequired[list[str]]


@dataclass(frozen=True)
class ComposedPaint:
    layers: np.ndarray
    rock_rules: tuple[dict[str, object], ...]
    edge_noise_amplitude: float | None
    patch_scale_world: float | None


# Profiles learned per game install and shipped map path; never serialized.
_LEARNED_PAINT: WeakKeyDictionary[GameData, dict[str, LearnedPaint]] = WeakKeyDictionary()
# Per session map, the gates the last paint_from_reference failed: metric -> side of the miss (-1 under the minimum,
# 1 over the maximum). A gate missed the same way again does not depend on the seed. Never serialized.
_LAST_GATE_MISSES: WeakKeyDictionary[MapDocument, dict[str, int]] = WeakKeyDictionary()


def _read_downhill_degrees(document: MapDocument) -> np.ndarray:
    return paint_profile.measure_downhill_degrees(document.heights.astype(np.float64) * document.height_scale)


def read_slot_facings(document: MapDocument) -> dict[int, paint_profile.Facing]:
    """Each named slot tilted at least FACING_MIN_TILT_DEGREES whose sloped ground faces one way, with its facing,
    for textures with at least FACING_MIN_COPIES such slots."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    downhill_degrees: np.ndarray = _read_downhill_degrees(document)
    facings: dict[int, paint_profile.Facing] = {}
    for slot, name in enumerate(names):
        tilt_degrees: float = float(fields.read_value(document, TILT_FIELD, {"slot": slot}) or 0.0)
        if not name or abs(tilt_degrees) < FACING_MIN_TILT_DEGREES:
            continue
        facing: paint_profile.Facing | None = paint_profile.measure_facing(document.layers == slot, slopes_degrees,
                                                                         downhill_degrees)
        if facing is not None:
            facings[slot] = facing
    copy_counts: Counter[str] = Counter(names[slot].casefold() for slot in facings)
    return {slot: facing for slot, facing in facings.items()
            if copy_counts[names[slot].casefold()] >= FACING_MIN_COPIES}


def choose_material_slots(document: MapDocument, profile: PaintProfile,
                          slot_facings: dict[int, paint_profile.Facing]) -> dict[str, int]:
    """Per profile texture, the slot whose material the session's own slot of it takes: its most-used slot with a
    facing when it has one, else its most-used slot. Endor's most-used rock copy (slot 35, tilt 18) lies mostly on
    flat ground; taking it for the rock left the cliffs to copies placed by noise."""
    folded: list[str] = [name.casefold() for name in (document.layer_names or ())]
    counts: np.ndarray = np.bincount(document.layers.ravel(), minlength=len(folded))
    chosen: dict[str, int] = {}
    for texture, _share in profile.slot_shares:
        family_slots: list[int] = [slot for slot, name in enumerate(folded) if name == texture.casefold()]
        facing_slots: list[int] = [slot for slot in family_slots if slot in slot_facings]
        chosen[texture] = max(facing_slots or family_slots, key=lambda slot: counts[slot])
    return chosen


def _list_material_fields(document: MapDocument) -> list[str]:
    return [spec.name for spec in fields.list_fields(document)
            if spec.name.startswith(MATERIAL_FIELD_PREFIX) and spec.access == "read-write" and spec.name != LOCK_FIELD]


def _read_slot_material(document: MapDocument, slot: int, material_fields: list[str]) -> dict[str, object]:
    return {name: fields.read_value(document, name, {"slot": slot}) for name in material_fields}


def _read_slot_materials(document: MapDocument, material_slots: dict[str, int]) -> dict[str, dict[str, object]]:
    """The writable material fields of each texture's chosen slot (choose_material_slots)."""
    material_fields: list[str] = _list_material_fields(document)
    return {texture: _read_slot_material(document, slot, material_fields) for texture, slot in material_slots.items()}


def read_material_variants(document: MapDocument, profile: PaintProfile, materials: dict[str, dict[str, object]],
                           slot_facings: dict[int, paint_profile.Facing]) -> tuple[MaterialVariant, ...]:
    """Same diffuse with distinct transforms/tints remains a separate material, as the shipped slot census counts it.
    A copy with a facing is laid by facing; in a texture that has such copies, a copy without one takes its share of
    the sloped ground the generator paints that texture on (Endor's slot 35 holds most of its texture's vertices,
    mostly flats, but 6% of its playable sloped ones)."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    region: np.ndarray = paint_profile.exclude_terrain_holes(document, census._build_rim_playable_mask(document))
    sloped: np.ndarray = region & (slope_rule.slope_plane(document.heights) > paint_profile.FACING_MIN_SLOPE_DEGREES)
    counts: np.ndarray = np.bincount(document.layers[region], minlength=len(names))
    sloped_counts: np.ndarray = np.bincount(document.layers[sloped], minlength=len(names))
    variants: list[MaterialVariant] = []
    for texture, _share in profile.slot_shares:
        family_slots: list[int] = [slot for slot, name in enumerate(names) if name.casefold() == texture.casefold()]
        has_facings: bool = any(slot in slot_facings for slot in family_slots)
        share_counts: np.ndarray = sloped_counts if has_facings else counts
        total: int = int(share_counts[family_slots].sum())
        for slot in family_slots:
            if counts[slot] / max(1, int(region.sum())) < paint_profile.SLOT_MIN_SHARE_RATIO:
                continue
            material: dict[str, object] = _read_slot_material(document, slot, list(materials[texture]))
            if material == materials[texture]:
                continue
            shape: paint_profile.PatchShape = paint_profile.measure_patch_shape((document.layers == slot) & region)
            scale_world: float = 2 * math.sqrt(shape.p90_hectares * paint_profile.SQUARE_WORLD_PER_HECTARE / math.pi)
            variants.append(MaterialVariant(texture, float(share_counts[slot] / max(1, total)), scale_world, material,
                                            slot_facings.get(slot)))
    return tuple(variants)


def _measure_cliff_agreement(document: MapDocument, slot_facings: dict[int, paint_profile.Facing],
                             region: np.ndarray) -> float | None:
    return paint_profile.measure_cliff_projection_agreement(document.layers, slope_rule.slope_plane(document.heights),
                                                            _read_downhill_degrees(document), slot_facings, region)


def learn_paint(game: headless.Game, document: MapDocument, source: str) -> LearnedPaint | None:
    """The map's learned paint, None when its slot colours do not read."""
    stock: headless.Game = reference.stock_context(game)
    profile: PaintProfile | None = census.measure_paint_layer(document, stock.data,
                                                              headless.provider_for(document, stock))
    if profile is None:
        return None
    slot_facings: dict[int, paint_profile.Facing] = read_slot_facings(document)
    material_slots: dict[str, int] = choose_material_slots(document, profile, slot_facings)
    materials: dict[str, dict[str, object]] = _read_slot_materials(document, material_slots)
    base_facings: dict[str, paint_profile.Facing] = {texture: slot_facings[slot]
                                                     for texture, slot in material_slots.items() if slot in slot_facings}
    region: np.ndarray = census._build_rim_playable_mask(document)
    cliff_agreement: float | None = (_measure_cliff_agreement(document, slot_facings, region) if base_facings
                                     else None)
    return LearnedPaint(profile, source, census.measure_texture_edge_contrast(document, stock.data),
                        census.measure_patch_tone_contrast(document, stock.data),
                        materials, measure_tone_map(document, stock.data), region,
                        read_material_variants(document, profile, materials, slot_facings), base_facings,
                        cliff_agreement)


def measure_tone_map(document: MapDocument, texture_data: GameData) -> np.ndarray:
    """Per vertex, the luminance of its slot's texture (unreadable slots read the mean): what the novelty check
    correlates."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    luminance: np.ndarray = paint_profile.read_slot_luminance(document, texture_data)
    filled: np.ndarray = np.nan_to_num(luminance, nan=float(np.nanmean(luminance)))
    return filled[np.clip(document.layers, 0, len(names) - 1)]


def read_tone_null_correlation(context: AgentContext, learned: LearnedPaint) -> float | None:
    """The best unrelated shipped map's tone-map correlation with the reference's (novelty_calibration); None for a
    synthetic profile or without a game."""
    if context.game is None or not learned.reference_map:
        return None
    texture_data: GameData = reference.stock_context(context.game).data

    def build_tone_raster(document: MapDocument) -> novelty_calibration.Raster:
        return measure_tone_map(document, texture_data), census._build_rim_playable_mask(document)

    return novelty_calibration.read_reference_null_correlation(
        context.game, novelty_calibration.PAINT_TONE_KIND, learned.reference_map,
        (learned.reference_luminance, learned.reference_region), build_tone_raster,
        relief_profile.measure_max_reference_correlation, role=layer_profiles.read_document_role(context.document))


def _learn_cached(game: headless.Game, map_path: str, document: MapDocument, source: str) -> LearnedPaint | None:
    learned: dict[str, LearnedPaint] = _LEARNED_PAINT.setdefault(game.data, {})
    if map_path not in learned:
        found: LearnedPaint | None = learn_paint(game, document, source)
        if found is None:
            return None
        learned[map_path] = replace(found, reference_map=map_path)
    return learned[map_path]


def _learn_pool(game: headless.Game, family: str | None, role: str) -> LearnedPaint | None:
    """The family's (else the whole cohort's) map with the median texture edge contrast."""
    stock: headless.Game = reference.stock_context(game)
    map_paths: list[str]
    if role == layer_profiles.ROLE_CAMPAIGN:
        map_paths = [row["map"] for row in layer_profiles.read_pool_rows(game, role)
                     if family is None or landmarks.family_for_planet(layer_profiles.pool_planet(row)) == family]
    else:
        map_paths = [item.map for item in reference.list_reference_maps(stock.data, kind="land")
                     if family is None or landmarks.family_for_planet(item.planet or "") == family]
    label: str = (f"{layer_profiles.SOURCE_FAMILY} {family}" if family is not None
                  else layer_profiles.SOURCE_COHORT_TEMPLATE.format(role=role))
    if family is not None and not map_paths:
        return _learn_pool(game, None, role)
    members: list[LearnedPaint] = []
    for map_path in map_paths:
        document: MapDocument = MapDocument.from_bytes(stock.data.read(map_path), persist_cache=False)
        if role == layer_profiles.ROLE_SKIRMISH and (document.num_players() or 0) < reference.MIN_SKIRMISH_PLAYERS:
            continue
        found: LearnedPaint | None = _learn_cached(game, map_path, document,
                                                   f"{layer_profiles.SOURCE_PLANET_REFERENCE} {map_path}")
        if found is not None and found.reference_edge_contrast is not None:
            members.append(found)
    if not members:
        return None
    members.sort(key=lambda member: member.reference_edge_contrast)
    median_member: LearnedPaint = members[len(members) // 2]
    member_map: str = median_member.source.removeprefix(layer_profiles.SOURCE_PLANET_REFERENCE + " ")
    return replace(median_member, source=f"{label} ({len(members)} maps), median-contrast member {member_map}")


def read_learned_paint(context: AgentContext,
                       arguments: PaintFromReferenceArguments | PaintCliffFacingsArguments) -> LearnedPaint | None:
    """reference_map if named; else family if named; else the planet's nearest-size map in the role's pool; else
    the planet family's median member; else the cohort's. None without a configured game."""
    if context.game is None:
        return None
    if "reference_map" in arguments:
        map_path, document = _open_named_reference(context.game, str(arguments["reference_map"]))
        return _learn_cached(context.game, map_path, document, f"{layer_profiles.SOURCE_PLANET_REFERENCE} {map_path}")
    role: str = layer_profiles.read_document_role(context.document)
    if "family" in arguments:
        return _learn_pool(context.game, str(arguments["family"]), role)
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    found: tuple[str, MapDocument] | None = (
        open_planet_reference(context.game, planet, role, side_world=side_world) if planet else None)
    if found is not None:
        return _learn_cached(context.game, found[0], found[1], f"{layer_profiles.SOURCE_PLANET_REFERENCE} {found[0]}")
    return _learn_pool(context.game, landmarks.family_for_planet(planet), role)


def _find_free_slots(document: MapDocument) -> list[int]:
    """Unlocked slots no vertex uses and no stored path paints, empty-named ones first."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    used: np.ndarray = np.bincount(document.layers.ravel(), minlength=len(names)) > 0
    path_slots: set[int] = {path.recipe.texture_slot for path in document.sidecar.paths
                            if path.recipe.texture_slot is not None}
    last_slot: int = min(len(names) - 1, kernel.layer_index_max())
    free: list[int] = [slot for slot in range(last_slot + 1) if not used[slot] and slot not in path_slots
                       and not fields.read_value(document, LOCK_FIELD, {"slot": slot})]
    return sorted(free, key=lambda slot: (bool(names[slot]), slot))


def plan_slot_loads(document: MapDocument, profile: PaintProfile) -> tuple[dict[str, int], list[str]]:
    """Each profile texture's session slot: a slot already holding it, else the next free slot. Returns the slot of
    each texture and the textures that found no free slot."""
    folded: list[str] = [name.casefold() for name in (document.layer_names or ())]
    reserved: set[int] = {folded.index(texture.casefold()) for texture, _share in profile.slot_shares
                          if texture and texture.casefold() in folded}
    free: list[int] = [slot for slot in _find_free_slots(document) if slot not in reserved]
    slots: dict[str, int] = {}
    unplaced: list[str] = []
    for texture, _share in profile.slot_shares:
        if not texture:
            continue
        if texture.casefold() in folded:
            slots[texture] = folded.index(texture.casefold())
        elif free:
            slots[texture] = free.pop(0)
        else:
            unplaced.append(texture)
    return slots, unplaced


def _write_slot_material(document: MapDocument, slot: int, material_fields: dict[str, object]) -> None:
    # The texture goes first: writing it derives a bump name from the texture catalog, as the editor's picker does
    # (Endor's rock read back W_TempRockGrn02.TGA_b), which would replace the reference's own normal map written
    # before it and leave the slot unequal to the learned material.
    texture_first: list[tuple[str, object]] = sorted(material_fields.items(), key=lambda item: item[0] != TEXTURE_FIELD)
    for name, value in texture_first:
        if value is not None or name in CLEARED_WHEN_NONE_FIELDS:
            document.set_field(name, {"slot": slot}, value)


def load_slot_materials(document: MapDocument, learned: LearnedPaint, slots: dict[str, int]) -> list[str]:
    """Apply learned materials to new and existing unlocked slots, including their scale and angles."""
    loaded: list[str] = []
    names: tuple[str, ...] = tuple(document.layer_names or ())
    for texture, slot in slots.items():
        if fields.read_value(document, LOCK_FIELD, {"slot": slot}):
            continue
        _write_slot_material(document, slot, learned.slot_materials[texture])
        if names[slot].casefold() != texture.casefold():
            loaded.append(texture)
    return loaded


def is_same_material(read: dict[str, object], wanted: dict[str, object]) -> bool:
    """Whether a slot's read material is wanted: equal fields, numbers within MATERIAL_MATCH_TOLERANCE."""
    def is_same_value(read_value: object, wanted_value: object) -> bool:
        is_number_pair: bool = isinstance(read_value, float) and isinstance(wanted_value, (int, float))
        if is_number_pair:
            return math.isclose(read_value, wanted_value, abs_tol=MATERIAL_MATCH_TOLERANCE)
        return read_value == wanted_value

    return read.keys() == wanted.keys() and all(is_same_value(read[name], wanted[name]) for name in wanted)


def find_material_slots(document: MapDocument, texture: str, material: dict[str, object]) -> list[int]:
    """The slots holding texture with this material (is_same_material)."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    return [slot for slot, name in enumerate(names) if name.casefold() == texture.casefold()
            and is_same_material(_read_slot_material(document, slot, list(material)), material)]


def _take_variant_slot(document: MapDocument, variant: MaterialVariant, free: list[int], taken: set[int]) -> int | None:
    """A slot for variant, recorded in taken and dropped from free: an unlocked slot already holding its material (an
    earlier run's, which would otherwise be left dead), else the next free slot; None when neither is left."""
    reusable: list[int] = [slot for slot in find_material_slots(document, variant.texture, variant.material_fields)
                           if slot not in taken and not fields.read_value(document, LOCK_FIELD, {"slot": slot})]
    slot: int | None = reusable[0] if reusable else (free[0] if free else None)
    if slot is None:
        return None
    taken.add(slot)
    if slot in free:
        free.remove(slot)
    return slot


def _report_variant(variant: MaterialVariant, slot: int) -> MaterialVariantReport:
    entry: MaterialVariantReport = {"texture": variant.texture, "slot": slot, "share_ratio": variant.share_ratio,
                                    "material": variant.material_fields}
    if variant.facing is not None:
        entry["facing_degrees"] = variant.facing.downhill_degrees
    return entry


def _find_nearest_facings(downhill_degrees: np.ndarray, facings: list[paint_profile.Facing]) -> np.ndarray:
    """Per vertex, the index of the facing nearest its downhill direction, the gap counted in that facing's spreads
    so a copy the reference lays on a narrow range of faces claims a narrow range."""
    gaps: np.ndarray = np.stack([paint_profile.measure_angle_gap_degrees(downhill_degrees, facing.downhill_degrees)
                                 / max(facing.spread_degrees, MIN_FACING_SPREAD_DEGREES) for facing in facings])
    return np.argmin(gaps, axis=0)


def assign_facing_variants(document: MapDocument, layers: np.ndarray, hold: np.ndarray, learned: LearnedPaint,
                           slots: dict[str, int], free: list[int], taken: set[int]) -> list[MaterialVariantReport]:
    """Split each facing texture's unheld vertices between its base material and its facing copies, each vertex to
    the facing nearest its downhill direction (a statistic of the reference, not its layout); mutates layers, free
    and taken. A copy left without a slot leaves its vertices on the base material."""
    downhill_degrees: np.ndarray = _read_downhill_degrees(document)
    report: list[MaterialVariantReport] = []
    for texture, base_facing in learned.base_facings.items():
        copies: list[MaterialVariant] = [variant for variant in learned.material_variants
                                         if variant.texture == texture and variant.facing is not None]
        if texture not in slots or not copies:
            continue
        candidates: np.ndarray = (layers == slots[texture]) & ~hold
        # Index 0 is the base material, whose vertices stay where they are.
        nearest: np.ndarray = _find_nearest_facings(downhill_degrees, [base_facing, *(copy.facing for copy in copies)])
        for index, copy in enumerate(copies, start=1):
            chosen: np.ndarray = candidates & (nearest == index)
            slot: int | None = _take_variant_slot(document, copy, free, taken) if chosen.any() else None
            if slot is None:
                continue
            _write_slot_material(document, slot, copy.material_fields)
            layers[chosen] = slot
            report.append(_report_variant(copy, slot))
    return report


def _choose_cliff_tilt_degrees(document: MapDocument) -> float | None:
    """The session's median slope over the playable cliff ground (paint_profile.CLIFF_SLOPE_DEGREES), rounded to
    GENERATED_TILT_STEP_DEGREES; None without cliff ground."""
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    cliffs: np.ndarray = census._build_rim_playable_mask(document) & (slopes_degrees > paint_profile.CLIFF_SLOPE_DEGREES)
    if not cliffs.any():
        return None
    median_degrees: float = float(np.median(slopes_degrees[cliffs]))
    return GENERATED_TILT_STEP_DEGREES * round(median_degrees / GENERATED_TILT_STEP_DEGREES)


def _build_generated_facing(z_degrees: float) -> paint_profile.Facing:
    spread_radians: float = math.radians(GENERATED_FACING_SPREAD_DEGREES)
    # The circular spread is sqrt(-2 ln concentration), so the concentration it stands for is exp(-spread^2 / 2).
    concentration_ratio: float = math.exp(-spread_radians ** 2 / 2)
    downhill_degrees: float = (FACING_Z_TO_DOWNHILL_OFFSET_DEGREES - z_degrees) % paint_profile.FULL_TURN_DEGREES
    return paint_profile.Facing(downhill_degrees, GENERATED_FACING_SPREAD_DEGREES, round(concentration_ratio, 3))


def add_generated_facing_set(document: MapDocument, learned: LearnedPaint, slots: dict[str, int]) -> LearnedPaint:
    """A copy of learned with a facing set generated for its steepest rock texture when the reference has none: the
    base material tilted at the session's cliff slope (_choose_cliff_tilt_degrees) at z 0 and
    GENERATED_FACING_COPIES - 1 copies a quarter turn apart, each laid by assign_facing_variants. learned itself when
    the reference has a facing set, paints no rock, or the session has no cliff ground."""
    rocks: list[str] = [texture for texture in _textures_with_role(learned.profile, paint_profile.CARRIER_ROCK)
                        if texture in slots]
    tilt_degrees: float | None = _choose_cliff_tilt_degrees(document)
    if learned.base_facings or not rocks or tilt_degrees is None:
        return learned
    texture: str = max(rocks, key=lambda rock: _band_of(learned.profile, rock))
    return _generate_facing_set(learned, texture, tilt_degrees)


def _generate_facing_set(learned: LearnedPaint, texture: str, tilt_degrees: float) -> LearnedPaint:
    """learned with texture's base material tilted at tilt_degrees at z 0 and GENERATED_FACING_COPIES - 1 copies a
    quarter turn apart, each with its facing."""
    materials: list[dict[str, object]] = [
        {**learned.slot_materials[texture], TILT_FIELD: tilt_degrees, Z_ANGLE_FIELD: index * QUARTER_TURN_DEGREES}
        for index in range(GENERATED_FACING_COPIES)]
    copies: tuple[MaterialVariant, ...] = tuple(
        MaterialVariant(texture, 1.0 / GENERATED_FACING_COPIES, 0.0, material,
                        _build_generated_facing(float(material[Z_ANGLE_FIELD])))
        for material in materials[1:])
    return replace(learned, slot_materials={**learned.slot_materials, texture: materials[0]},
                   material_variants=learned.material_variants + copies,
                   base_facings={**learned.base_facings,
                                 texture: _build_generated_facing(float(materials[0][Z_ANGLE_FIELD]))})


def add_cliff_mix_facing_sets(document: MapDocument, learned: LearnedPaint,
                              slots: dict[str, int]) -> tuple[LearnedPaint, set[str]]:
    """learned with a generated facing set (_generate_facing_set) for every loaded rock texture without one that holds
    at least GENERATED_FACING_MIN_CLIFF_SHARE_RATIO of the reference's cliff mix, and those textures. The cliff pass
    lays them in cliff slots of their own, so their gentler ground keeps the untilted material."""
    tilt_degrees: float | None = _choose_cliff_tilt_degrees(document)
    if tilt_degrees is None:
        return learned, set()
    rocks: set[str] = set(_textures_with_role(learned.profile, paint_profile.CARRIER_ROCK))
    mix: dict[str, float] = read_cliff_mix(learned.profile, find_loaded_slots(document, slots))
    added: set[str] = {texture for texture, share in mix.items() if texture in rocks
                       and texture not in learned.base_facings and share >= GENERATED_FACING_MIN_CLIFF_SHARE_RATIO}
    for texture in sorted(added):
        learned = _generate_facing_set(learned, texture, tilt_degrees)
    return learned, added


def apply_material_variants(document: MapDocument, layers: np.ndarray, hold: np.ndarray, learned: LearnedPaint,
                            slots: dict[str, int], seed: int) -> list[MaterialVariantReport]:
    """Load and paint distinct learned materials of one diffuse; mutates layers, preserving held vertices. Copies
    without a facing take their share by patch noise first; assign_facing_variants then splits the rest of a facing
    texture by facing."""
    free: list[int] = [slot for slot in _find_free_slots(document) if slot not in slots.values()]
    taken: set[int] = set(slots.values())
    playable: np.ndarray = census._build_rim_playable_mask(document)
    regions: tuple[np.ndarray, np.ndarray] = (playable, ~playable)
    source_counts: dict[str, tuple[int, ...]] = {
        texture: tuple(int(np.count_nonzero((layers == slot) & ~hold & region)) for region in regions)
        for texture, slot in slots.items()}
    report: list[MaterialVariantReport] = []
    for index, variant in enumerate(learned.material_variants):
        if variant.facing is not None or variant.texture not in slots:
            continue
        candidates: np.ndarray = (layers == slots[variant.texture]) & ~hold
        chosen: np.ndarray = np.zeros_like(candidates)
        for region_index, region in enumerate(regions):
            eligible: np.ndarray = candidates & region
            wanted: int = min(int(eligible.sum()), round(source_counts[variant.texture][region_index]
                                                        * variant.share_ratio))
            if wanted == 0:
                continue
            noise: np.ndarray = _draw_patch_noise(eligible, seed + index * PATCH_SEED_STRIDE,
                                                  variant.patch_scale_world, 0.0)
            chosen |= choose_patch_vertices(eligible, eligible, wanted, noise, None, 0.0)
        slot: int | None = _take_variant_slot(document, variant, free, taken) if chosen.any() else None
        if slot is None:
            continue
        _write_slot_material(document, slot, variant.material_fields)
        layers[chosen] = slot
        report.append(_report_variant(variant, slot))
    return report + assign_facing_variants(document, layers, hold, learned, slots, free, taken)


def build_fixed_paint_hold(document: MapDocument) -> np.ndarray:
    """Vertices neither paint tool here repaints: stored road and trail paint, recorded plates and pavement, holes,
    editor protection and locked slots."""
    hold: np.ndarray = protected_road_mask(document) | protected_plate_mask(document)
    hold |= ~paint_profile.exclude_terrain_holes(document, np.ones_like(hold))
    if document.protected is not None:
        hold |= document.protected.astype(bool)
    names: tuple[str, ...] = tuple(document.layer_names or ())
    locked: list[int] = [slot for slot in range(len(names)) if fields.read_value(document, LOCK_FIELD, {"slot": slot})]
    hold |= np.isin(document.layers, locked)
    return hold


def _find_wet_ground(document: MapDocument) -> np.ndarray:
    """Ground under the rendered water table; none while water does not render."""
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None:
        return np.zeros(document.heights.shape, dtype=bool)
    return document.heights.astype(np.float64) * document.height_scale < level_world


def _find_texture_cells(document: MapDocument, textures: tuple[str, ...]) -> np.ndarray:
    """Vertices painted in a slot holding one of textures (extension and case ignored)."""
    keys: set[str] = {PurePath(name).stem.casefold() for name in textures}
    names: list[str] = list(document.layer_names or ()) or [""]
    is_listed: np.ndarray = np.asarray([bool(name) and PurePath(name).stem.casefold() in keys for name in names])
    return is_listed[np.clip(document.layers, 0, len(names) - 1)]


def build_paint_hold(document: MapDocument) -> np.ndarray:
    """Vertices paint_from_reference never repaints: build_fixed_paint_hold plus standing water with its shore. Round
    the ponds sink_ponds recorded with their shore textures, the shore is held only where those textures cover it:
    sink_ponds paints each shore texture to the reference's cover and leaves the rest of the shore to this tool."""
    wet: np.ndarray = _find_wet_ground(document)
    reach_steps: int = round(SHORE_HOLD_WORLD / shaping.CELL)
    shore_textures: tuple[str, ...] | None = read_pond_shore_textures(document)
    if shore_textures is None:
        return build_fixed_paint_hold(document) | relief_raster.grow_mask(wet, reach_steps)
    ponds: np.ndarray = rasterize_pond_water(document)
    other_water_shore: np.ndarray = relief_raster.grow_mask(wet & ~ponds, reach_steps)
    painted_pond_shore: np.ndarray = (relief_raster.grow_mask(ponds, reach_steps)
                                      & _find_texture_cells(document, shore_textures))
    return build_fixed_paint_hold(document) | wet | other_water_shore | painted_pond_shore


def find_channel_bed(document: MapDocument) -> np.ndarray:
    """The bed band of rivers, fords and canyons: ground under the water table and stored corridor paint."""
    return _find_wet_ground(document) | protected_road_mask(document)


def find_cliff_facing_ground(document: MapDocument) -> np.ndarray:
    """The ground paint_cliff_facings repaints: steeper than paint_profile.CLIFF_SLOPE_DEGREES, outside the bed and
    build_fixed_paint_hold. Channel banks above the bed band are included; shore paint on gentler ground is not."""
    steep: np.ndarray = slope_rule.slope_plane(document.heights) > paint_profile.CLIFF_SLOPE_DEGREES
    return steep & ~find_channel_bed(document) & ~build_fixed_paint_hold(document)


def read_cliff_mix(profile: PaintProfile, slots: dict[str, int]) -> dict[str, float]:
    """The reference's texture shares on its cliff ground (PaintProfile.cliff_texture_shares) for the textures with a
    session slot, summing to 1; empty for a profile measured before them."""
    shares: dict[str, float] = {texture: share for texture, share in profile.cliff_texture_shares
                                if texture in slots and share > 0}
    total: float = sum(shares.values())
    return {texture: share / total for texture, share in shares.items()} if total else {}


def _read_slot_texture_keys(document: MapDocument) -> np.ndarray:
    """Per slot, its texture name folded to lower case, so every material copy of a texture reads as that texture."""
    return np.array([name.casefold() for name in (document.layer_names or ())] or [""], dtype=object)


def repaint_cliffs_to_mix(document: MapDocument, layers: np.ndarray, cliffs: np.ndarray, mix: dict[str, float],
                          slots: dict[str, int]) -> None:
    """Bring the cliffs' textures to mix: each texture keeps its own cliff vertices up to its share, and the rest
    (textures over their share or outside mix) go to the textures under theirs, both picked by smooth noise so the
    swaps come in masses. Mutates layers."""
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(layers.shape, dtype=np.float64) * shaping.CELL / BAND_FEATURE_SCALE_WORLD
    draws: np.ndarray = terrain_noise.value_noise(grid_x, grid_y, CLIFF_MIX_SEED).ravel()
    slot_keys: np.ndarray = _read_slot_texture_keys(document)
    keys: np.ndarray = slot_keys[np.clip(layers, 0, slot_keys.size - 1)]
    cliff_indices: np.ndarray = np.flatnonzero(cliffs)
    cliff_indices = cliff_indices[np.argsort(draws[cliff_indices], kind="stable")]
    wanted_counts: dict[str, int] = {texture: round(share * cliff_indices.size) for texture, share in mix.items()}
    is_kept: np.ndarray = np.zeros(cliff_indices.size, dtype=bool)
    for texture, wanted_count in wanted_counts.items():
        own: np.ndarray = np.flatnonzero(keys.ravel()[cliff_indices] == texture.casefold())[:wanted_count]
        is_kept[own] = True
        wanted_counts[texture] -= own.size
    pooled: np.ndarray = cliff_indices[~is_kept]
    # Rounded shares can ask for a few more vertices than are pooled; the last textures then fall short by those.
    start: int = 0
    for texture, missing_count in wanted_counts.items():
        layers.flat[pooled[start:start + missing_count]] = slots[texture]
        start += missing_count


def find_loaded_slots(document: MapDocument, slots: dict[str, int]) -> dict[str, int]:
    """The textures of slots whose slot already holds them; plan_slot_loads also names free slots for the rest."""
    slot_keys: np.ndarray = _read_slot_texture_keys(document)
    return {name: slot for name, slot in slots.items() if slot_keys[slot] == name.casefold()}


def lay_cliff_facings(document: MapDocument, learned: LearnedPaint, texture: str, slots: dict[str, int],
                      own_cliff_slot_textures: set[str]) -> tuple[np.ndarray, list[MaterialVariantReport]]:
    """The layers with every find_cliff_facing_ground vertex brought to the reference's cliff mix
    (repaint_cliffs_to_mix; before cliff mixes were learned, all moved to texture), then each facing texture's cliff
    vertices moved to its base material and split among its facing copies by assign_facing_variants. A texture of
    own_cliff_slot_textures takes its tilted base material in a slot of its own, so its gentler ground keeps the
    untilted one. Writes those slots' materials, so it runs inside an agent step."""
    layers: np.ndarray = document.layers.copy()
    cliffs: np.ndarray = find_cliff_facing_ground(document)
    slot_keys: np.ndarray = _read_slot_texture_keys(document)
    # Only textures paint_from_reference has loaded can take cliff ground.
    loaded: dict[str, int] = find_loaded_slots(document, slots)
    mix: dict[str, float] = read_cliff_mix(learned.profile, loaded)
    if mix:
        repaint_cliffs_to_mix(document, layers, cliffs, mix, loaded)
    else:
        layers[cliffs] = slots[texture]
    keys: np.ndarray = slot_keys[np.clip(layers, 0, slot_keys.size - 1)]
    facing_slots: dict[str, int] = ({name: loaded[name] for name in learned.base_facings if name in loaded} if mix
                                    else {texture: slots[texture]})
    taken: set[int] = set(loaded.values()) | set(facing_slots.values())
    free: list[int] = [free_slot for free_slot in _find_free_slots(document) if free_slot not in taken]
    for name in own_cliff_slot_textures & facing_slots.keys():
        cliff_base: MaterialVariant = MaterialVariant(name, 0.0, 0.0, learned.slot_materials[name],
                                                      learned.base_facings[name])
        own_slot: int | None = _take_variant_slot(document, cliff_base, free, taken)
        # Without a free slot this texture's cliffs keep its untilted material; the agreement gate reports it.
        if own_slot is None:
            del facing_slots[name]
            continue
        facing_slots[name] = own_slot
    for name, slot in facing_slots.items():
        layers[cliffs & (keys == name.casefold())] = slot
        _write_slot_material(document, slot, learned.slot_materials[name])
    # Everything off the cliffs is held, so each base slot's gentler ground keeps its paint.
    report: list[MaterialVariantReport] = assign_facing_variants(document, layers, ~cliffs, learned, facing_slots,
                                                                 free, taken)
    return layers, report


def measure_cliff_region_agreements(document: MapDocument,
                                    slot_facings: dict[int, paint_profile.Facing]) -> dict[str, float]:
    """Per region (REGION_CHANNEL_BANKS within CHANNEL_BANK_REACH_WORLD of the bed, REGION_OPEN_CLIFFS the rest of the
    playable ground off the bed), its cliff projection agreement; a region without cliff ground is left out."""
    playable: np.ndarray = census._build_rim_playable_mask(document)
    bed: np.ndarray = find_channel_bed(document)
    banks: np.ndarray = relief_raster.grow_mask(bed, round(CHANNEL_BANK_REACH_WORLD / shaping.CELL))
    regions: dict[str, np.ndarray] = {REGION_CHANNEL_BANKS: playable & banks & ~bed,
                                      REGION_OPEN_CLIFFS: playable & ~banks}
    agreements: dict[str, float] = {}
    for name, region in regions.items():
        agreement: float | None = _measure_cliff_agreement(document, slot_facings, region)
        if agreement is not None:
            agreements[name] = agreement
    return agreements


def judge_cliff_region_gates(agreements: dict[str, float]) -> list[PaintGate]:
    return [{"metric": f"cliff_projection_agreement {region}", "value": agreement,
             "minimum": MIN_REGION_CLIFF_AGREEMENT_RATIO, "passed": agreement >= MIN_REGION_CLIFF_AGREEMENT_RATIO}
            for region, agreement in agreements.items()]


def _textures_with_role(profile: PaintProfile, role: str) -> list[str]:
    return [texture for texture, carrier in profile.slot_carriers if carrier == role]


def _share_of(profile: PaintProfile, texture: str) -> float:
    return dict(profile.slot_shares)[texture]


def _band_of(profile: PaintProfile, texture: str) -> tuple[float, float]:
    return next((low, high) for name, low, high in profile.slot_slope_bands if name == texture)


def read_border_rock_ratios(profile: PaintProfile) -> tuple[float, ...]:
    """Per paint_profile slope band, the share of the reference's border painted in its rock textures."""
    rocks: set[str] = set(_textures_with_role(profile, paint_profile.CARRIER_ROCK))
    ratios: list[float] = [0.0] * len(paint_profile.list_slope_bands())
    for texture, low, _high, share in profile.border_band_shares:
        if texture in rocks:
            ratios[paint_profile.PAINT_SLOPE_BAND_EDGES_DEGREES.index(low)] += share
    return tuple(ratios)


def read_border_distance_shares(profile: PaintProfile, textures: set[str]) -> tuple[float, ...]:
    """Per paint_profile border distance band, the share of the reference's border painted in textures."""
    shares: list[float] = [0.0] * len(paint_profile.list_border_distance_bands())
    for texture, low, _high, share in profile.border_distance_shares:
        if texture in textures:
            shares[paint_profile.BORDER_DISTANCE_BAND_EDGES_WORLD.index(low)] += share
    return tuple(shares)


def count_distance_quota_vertices(band_shares: tuple[float, ...], region: np.ndarray,
                                  distance_world: np.ndarray) -> int:
    """The vertices of region band_shares asks for: each distance band's share times region's vertices in it."""
    band_counts: np.ndarray = np.bincount(paint_profile.find_border_distance_bands(distance_world)[region],
                                          minlength=len(band_shares))
    return round(sum(share * count for share, count in zip(band_shares, band_counts)))


def _interpolate_distance_share(band_shares: tuple[float, ...], distance_world: np.ndarray) -> np.ndarray:
    """Per vertex, band_shares read as a smooth trend of distance: linear between band middles (the open last band
    anchors at its low edge)."""
    anchors_world: list[float] = [low if math.isinf(high) else (low + high) / 2
                                  for low, high in paint_profile.list_border_distance_bands()]
    return np.interp(distance_world, anchors_world, band_shares)


def choose_by_distance_shares(candidates: np.ndarray, region: np.ndarray, existing: np.ndarray,
                              distance_world: np.ndarray, band_shares: tuple[float, ...], draws: np.ndarray,
                              slopes_degrees: np.ndarray) -> np.ndarray:
    """The candidates to paint so each border distance band of region holds its band_shares share, existing paint
    counting toward it. In each band, candidates go lowest first by their draw minus the share trend at their distance
    (_interpolate_distance_share): draws are smooth noise uniform over the candidates, so paint thickens with distance
    in irregular masses and no band's quota piles up on one side of it. A steeper slope only breaks ties."""
    bands: np.ndarray = paint_profile.find_border_distance_bands(distance_world)
    keys: np.ndarray = (draws - _interpolate_distance_share(band_shares, distance_world)).ravel()
    chosen: np.ndarray = np.zeros_like(candidates)
    for band_index, share in enumerate(band_shares):
        in_band: np.ndarray = region & (bands == band_index)
        quota_count: int = round(share * np.count_nonzero(in_band)) - int(np.count_nonzero(in_band & existing))
        band_indices: np.ndarray = np.flatnonzero(in_band & candidates)
        taken_count: int = min(max(quota_count, 0), band_indices.size)
        order: np.ndarray = np.lexsort((-slopes_degrees.ravel()[band_indices], keys[band_indices]))
        chosen.flat[band_indices[order[:taken_count]]] = True
    return chosen


def find_outer_border(playable: np.ndarray, distance_world: np.ndarray) -> np.ndarray:
    """The border past the edge band (EDGE_BAND_WIDTH_WORLD): the ground the border's own distance shares paint."""
    return ~playable & (distance_world >= EDGE_BAND_WIDTH_WORLD)


def choose_border_rock(playable: np.ndarray, paintable: np.ndarray, existing_rock: np.ndarray,
                       slopes_degrees: np.ndarray, jittered_degrees: np.ndarray, profile: PaintProfile,
                       seed: int) -> np.ndarray:
    """The border vertices to paint rock: past the edge band by the reference border's rock share per distance band
    (choose_by_distance_shares); for a profile measured before distance shares, by its border's slope band shares;
    for a reference without a border, by the play area's slope band rule."""
    rocks: set[str] = set(_textures_with_role(profile, paint_profile.CARRIER_ROCK))
    if profile.border_distance_shares:
        distance_world: np.ndarray = paint_profile.measure_border_distance_world(playable)
        outer_border: np.ndarray = find_outer_border(playable, distance_world)
        candidates: np.ndarray = outer_border & paintable & ~existing_rock
        draws: np.ndarray = paint_profile.draw_patch_noise(candidates, seed + BORDER_ROCK_SEED_OFFSET,
                                                           coarse_scale_world=BORDER_ROCK_NOISE_SCALE_WORLD)
        return choose_by_distance_shares(candidates, outer_border, existing_rock, distance_world,
                                         read_border_distance_shares(profile, rocks), draws, slopes_degrees)
    border_ratios: tuple[float, ...] = (read_border_rock_ratios(profile) if profile.border_band_shares
                                        else tuple(ratio for _low, _high, ratio in profile.rock_band_ratios))
    return choose_band_rock(~playable, paintable, existing_rock, slopes_degrees, jittered_degrees, border_ratios, None)


def choose_band_rock(region: np.ndarray, paintable: np.ndarray, existing_rock: np.ndarray, slopes_degrees: np.ndarray,
                     jittered_degrees: np.ndarray, band_ratios: tuple[float, ...],
                     max_share_ratio: float | None, massif_labels: np.ndarray | None = None) -> np.ndarray:
    """The paintable vertices of region to paint rock so each paint_profile slope band holds its band_ratios share of
    the region, existing_rock (held ground already in rock) counting toward it. Bands fill steepest first. Rock the
    held ground would have carried moves to the next gentler band, so held banks and plates do not eat the rock
    quota; in each band the vertices within BAND_ROCK_REACH_WORLD of the rock already chosen go first, steepest
    (jittered) first, so gentle-band rock sits beside steep rock as the reference's does. Filling stops once rock
    holds max_share_ratio of the region (None: no cap), so a session steeper than the reference does not take more
    rock than the reference has. With massif_labels (paint_rock's bare-massif case) each band's quota is shared
    among the massifs by their vertices in it (_rank_by_massif_share)."""
    bands: np.ndarray = paint_profile.find_slope_bands(slopes_degrees)
    rock: np.ndarray = np.zeros_like(region)
    carried_count: int = 0
    room_count: float = math.inf
    if max_share_ratio is not None:
        room_count = round(max_share_ratio * np.count_nonzero(region)) - np.count_nonzero(region & existing_rock)
    for band_index in reversed(range(len(band_ratios))):
        in_band: np.ndarray = region & (bands == band_index)
        quota_count: int = (round(band_ratios[band_index] * np.count_nonzero(in_band))
                            - int(np.count_nonzero(in_band & existing_rock)) + carried_count)
        candidates: np.ndarray = in_band & paintable & ~existing_rock
        taken_count: int = min(max(quota_count, 0), int(np.count_nonzero(candidates)))
        carried_count = max(quota_count, 0) - taken_count
        taken_count = int(min(taken_count, max(room_count, 0)))
        room_count -= taken_count
        if taken_count == 0:
            continue
        is_beyond_reach: np.ndarray = openness.chamfer(rock | existing_rock) > BAND_ROCK_REACH_WORLD
        candidate_indices: np.ndarray = np.flatnonzero(candidates)
        order: np.ndarray = np.lexsort((-jittered_degrees.ravel()[candidate_indices],
                                        is_beyond_reach.ravel()[candidate_indices]))
        ranked_indices: np.ndarray = candidate_indices[order]
        if massif_labels is not None:
            ranked_indices = _rank_by_massif_share(ranked_indices, in_band, massif_labels, taken_count)
        rock.flat[ranked_indices[:taken_count]] = True
    return rock


def has_bare_massif(rock: np.ndarray, massif_labels: np.ndarray) -> bool:
    """Whether a massif of at least BARE_MASSIF_MIN_HECTARES holds under BARE_MASSIF_ROCK_RATIO of the rock share all
    the massifs hold together."""
    massifs: np.ndarray = massif_labels > 0
    if not massifs.any():
        return False
    overall_share: float = float(rock[massifs].mean())
    cell_counts: np.ndarray = np.bincount(massif_labels.ravel())
    rock_counts: np.ndarray = np.bincount(massif_labels.ravel(), weights=rock.ravel())
    min_cells: float = BARE_MASSIF_MIN_HECTARES * relief_profile.SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2
    is_large: np.ndarray = cell_counts[1:] >= min_cells
    shares: np.ndarray = rock_counts[1:] / np.maximum(cell_counts[1:], 1)
    return bool(np.any(is_large & (shares < BARE_MASSIF_ROCK_RATIO * overall_share)))


def choose_massif_band_rock(playable: np.ndarray, paintable: np.ndarray, existing_rock: np.ndarray,
                            slopes_degrees: np.ndarray, body_degrees: np.ndarray, band_ratios: tuple[float, ...],
                            max_share_ratio: float, heights_world: np.ndarray) -> np.ndarray:
    """choose_band_rock over the play area; when its steepest-first fill leaves a massif bare (has_bare_massif: an earlier run
    Hoth's 37, 19 and 2.4 ha ridges held 0.01-0.11 rock against shipped Hoth's 0.36-0.52 on every massif), filled
    again with each band's quota shared among the massifs. A map whose massifs all hold rock keeps the first fill."""
    rock: np.ndarray = choose_band_rock(playable, paintable, existing_rock, slopes_degrees, body_degrees, band_ratios,
                                        max_share_ratio)
    massif_labels: np.ndarray = relief_raster.label_components(relief_profile.find_massifs(heights_world,
                                                                                           playable))[0]
    if not has_bare_massif(rock | existing_rock, massif_labels):
        return rock
    return choose_band_rock(playable, paintable, existing_rock, slopes_degrees, body_degrees, band_ratios,
                            max_share_ratio, massif_labels)


def _rank_by_massif_share(ranked_indices: np.ndarray, in_band: np.ndarray, massif_labels: np.ndarray,
                          taken_count: int) -> np.ndarray:
    """ranked_indices (vertex indices, best first) reordered so the first taken_count give each massif (and the
    ground between them, label 0) its share of the band's quota in proportion to its vertices in the band, each in
    its own ranked order; whatever a massif cannot fill follows in the original order."""
    band_labels: np.ndarray = massif_labels[in_band]
    label_count: int = int(massif_labels.max()) + 1
    band_counts: np.ndarray = np.bincount(band_labels, minlength=label_count)
    quotas: np.ndarray = np.floor(taken_count * band_counts / max(int(band_counts.sum()), 1)).astype(int)
    candidate_labels: np.ndarray = massif_labels.ravel()[ranked_indices]
    # A candidate's rank within its own massif: it is chosen first while that rank is under the massif's quota.
    by_label: np.ndarray = np.argsort(candidate_labels, kind="stable")
    sorted_labels: np.ndarray = candidate_labels[by_label]
    ranks_within: np.ndarray = np.empty(ranked_indices.size, dtype=int)
    ranks_within[by_label] = np.arange(sorted_labels.size) - np.searchsorted(sorted_labels, sorted_labels)
    is_within_quota: np.ndarray = ranks_within < quotas[candidate_labels]
    return np.concatenate((ranked_indices[is_within_quota], ranked_indices[~is_within_quota]))


def _read_rock_floor_degrees(profile: PaintProfile, gentlest_rock: str) -> float:
    """Where a profile measured before rock band ratios were learned paints rock from: the reference's rock floor
    (PaintProfile.rock_floor_slope_degrees), or before the floor was learned, the gentlest rock band but never under
    the natural-planet slope floor."""
    if profile.rock_floor_slope_degrees is not None:
        return profile.rock_floor_slope_degrees
    return max(NATURAL_RULE_MIN_SLOPE_DEGREES, _band_of(profile, gentlest_rock)[0])


def _share_out_left_rock(layers: np.ndarray, rock: np.ndarray, left: np.ndarray, slopes_degrees: np.ndarray,
                         jittered_degrees: np.ndarray, rocks: list[str], slots: dict[str, int],
                         shortfall_counts: list[int], limits_flat_rock: bool) -> None:
    """Paint the rock split_rock_textures' band pass left into each texture's shortfall, in the order of the slope
    jitter noise: sloped rock first, then flat rock, with limits_flat_rock only while the texture keeps more sloped
    than flat vertices (more would make it read as a patch by its median playable slope). Flat rock past that stays
    base ground. Mutates layers."""
    jitter_offsets: np.ndarray = (slopes_degrees - jittered_degrees).ravel()
    is_sloped: np.ndarray = slopes_degrees >= paint_profile.ROCK_MIN_MEDIAN_SLOPE_DEGREES
    remaining_counts: list[int] = list(shortfall_counts)
    for is_flat_pass, leftovers in ((False, left & is_sloped), (True, left & ~is_sloped)):
        left_indices: np.ndarray = np.flatnonzero(leftovers)
        ranked: np.ndarray = left_indices[np.argsort(jitter_offsets[left_indices], kind="stable")]
        start: int = 0
        for index, texture in enumerate(rocks):
            room_count: int = remaining_counts[index]
            if is_flat_pass and limits_flat_rock:
                held: np.ndarray = rock & (layers == slots[texture])
                sloped_margin_count: int = (int(np.count_nonzero(held & is_sloped))
                                            - int(np.count_nonzero(held & ~is_sloped)) - 1)
                room_count = min(room_count, sloped_margin_count)
            taken: np.ndarray = ranked[start:start + max(room_count, 0)]
            layers.flat[taken] = slots[texture]
            remaining_counts[index] -= taken.size
            start += taken.size


def split_rock_textures(layers: np.ndarray, rock: np.ndarray, slopes_degrees: np.ndarray,
                        jittered_degrees: np.ndarray, profile: PaintProfile, rocks: list[str], weights: list[float],
                        slots: dict[str, int], limits_flat_rock: bool) -> list[dict[str, object]]:
    """Paint rock's vertices in the rock textures in proportion to weights. Each texture first takes its count from
    the rock on its own reference slope band, never under paint_profile.ROCK_MIN_MEDIAN_SLOPE_DEGREES, gentlest
    jittered slope first so texture boundaries wander as the reference's do; the rock left (flat band rock and slopes
    no band holds) is then shared out by _share_out_left_rock. Band rock reaches flat ground, and a texture holding
    most of it reads as a patch by its median slope: an earlier run W_Mud00 on 6-15 degree ground and the Tatooine session's
    W_TatRock01 fell out of the census rock_texture_share. Mutates layers; returns the rule each texture took."""
    if not rock.any() or not sum(weights):
        return []
    rock_count: int = int(np.count_nonzero(rock))
    wanted_counts: list[int] = [round(weight / sum(weights) * rock_count) for weight in weights]
    left: np.ndarray = rock.copy()
    shortfall_counts: list[int] = []
    for texture, wanted in zip(rocks, wanted_counts):
        low_degrees, high_degrees = _band_of(profile, texture)
        low_degrees = max(low_degrees, paint_profile.ROCK_MIN_MEDIAN_SLOPE_DEGREES)
        band_indices: np.ndarray = np.flatnonzero(left & (slopes_degrees >= low_degrees)
                                                  & (slopes_degrees <= high_degrees))
        taken: np.ndarray = band_indices[np.argsort(jittered_degrees.ravel()[band_indices], kind="stable")][:wanted]
        layers.flat[taken] = slots[texture]
        left.flat[taken] = False
        shortfall_counts.append(wanted - taken.size)
    _share_out_left_rock(layers, rock, left, slopes_degrees, jittered_degrees, rocks, slots, shortfall_counts,
                         limits_flat_rock)
    return describe_rock_rules(layers, rock, slopes_degrees, rocks, slots)


def describe_rock_rules(layers: np.ndarray, rock: np.ndarray, slopes_degrees: np.ndarray, rocks: list[str],
                        slots: dict[str, int]) -> list[dict[str, object]]:
    """Per rock texture painted on rock, the slope range it took, as paint_from_reference reports it."""
    rules: list[dict[str, object]] = []
    for texture in rocks:
        taken_degrees: np.ndarray = slopes_degrees[rock & (layers == slots[texture])]
        if taken_degrees.size:
            rules.append({"texture": texture, "slope_min": round(float(taken_degrees.min()), 1),
                          "slope_max": round(float(taken_degrees.max()), 1), "blend": ROCK_BLEND_WORLD})
    return rules


def scale_band_ratios_to_cap(band_ratios: tuple[float, ...], region: np.ndarray, slopes_degrees: np.ndarray,
                             cap_ratio: float) -> tuple[float, ...]:
    """band_ratios scaled down alike so rock at them holds at most cap_ratio of region. choose_band_rock fills
    steepest first, so on relief steeper than the reference a cap alone left the gentle bands bare (an earlier run
    forest painted rock on 0.01 of its 10-16 degree ground against Endor's 0.30)."""
    band_counts: np.ndarray = np.bincount(paint_profile.find_slope_bands(slopes_degrees)[region],
                                          minlength=len(band_ratios))
    wanted_ratio: float = float(np.dot(band_ratios, band_counts)) / max(1, int(np.count_nonzero(region)))
    if wanted_ratio <= cap_ratio:
        return band_ratios
    return tuple(ratio * cap_ratio / wanted_ratio for ratio in band_ratios)


def choose_flat_rock(rock: np.ndarray, candidates: np.ndarray, region: np.ndarray, slopes_degrees: np.ndarray,
                     heights_world: np.ndarray, profile: PaintProfile, seed: int) -> np.ndarray:
    """The candidates to add to rock so its flat share in region reaches the reference's (rock_flat_share_ratio), on
    paint_profile.find_flat_rock_ground, by the reference's flat rock relative height log ratios mixed with smooth
    noise as patches are (choose_patch_vertices). Slope-band rock alone rings a heap and leaves its top bare (a review
    P2: an earlier forest test 0.01 of its flat tops in rock against Endor's 0.34)."""
    flat_share_ratio: float = profile.rock_flat_share_ratio or 0.0
    is_flat: np.ndarray = slopes_degrees < paint_profile.ROCK_FLAT_MAX_SLOPE_DEGREES
    steep_count: int = int(np.count_nonzero(rock & region & ~is_flat))
    flat_count: int = int(np.count_nonzero(rock & region & is_flat))
    # A reference whose rock is all flat has no slope rock to scale from; slope bands alone place it.
    if flat_share_ratio >= 1:
        return np.zeros_like(rock)
    wanted_count: int = round(flat_share_ratio / (1 - flat_share_ratio) * steep_count) - flat_count
    eligible: np.ndarray = candidates & ~rock & paint_profile.find_flat_rock_ground(rock, region, slopes_degrees)
    wanted_count = min(wanted_count, int(np.count_nonzero(eligible)))
    if wanted_count <= 0:
        return np.zeros_like(rock)
    noise: np.ndarray = paint_profile.draw_patch_noise(eligible, seed + FLAT_ROCK_SEED_OFFSET,
                                                       coarse_scale_world=BAND_FEATURE_SCALE_WORLD)
    if not profile.rock_flat_height_log_ratios:
        return choose_patch_vertices(eligible, eligible, wanted_count, noise, None, 0.0)
    score: np.ndarray = paint_profile.score_context(
        paint_profile.bin_relative_height(heights_world),
        {paint_profile.CONTEXT_RELATIVE_HEIGHT: profile.rock_flat_height_log_ratios})
    return choose_patch_vertices(eligible, eligible, wanted_count, noise, score, profile.rock_flat_height_correlation)


def read_rock_depth_mix(profile: PaintProfile, rocks: list[str]) -> np.ndarray:
    """Per paint_profile rock depth band (rows) and texture of rocks (columns), its share of the band's rock, rows
    summing to 1. A band the reference's rock never reaches takes the textures' playable shares."""
    bands: list[tuple[float, float]] = paint_profile.list_rock_depth_bands()
    mix: np.ndarray = np.zeros((len(bands), len(rocks)))
    for texture, low_cells, _high_cells, share in profile.rock_depth_shares:
        if texture in rocks:
            mix[paint_profile.ROCK_DEPTH_BAND_EDGES_CELLS.index(low_cells), rocks.index(texture)] = share
    playable_shares: np.ndarray = np.array([_share_of(profile, texture) for texture in rocks])
    totals: np.ndarray = mix.sum(axis=1, keepdims=True)
    mix = np.where(totals > 0, mix, playable_shares[None, :])
    return mix / mix.sum(axis=1, keepdims=True)


def split_rock_by_depth(layers: np.ndarray, rock: np.ndarray, body_rock: np.ndarray, region: np.ndarray,
                        slopes_degrees: np.ndarray, draws: np.ndarray, profile: PaintProfile, rocks: list[str],
                        slots: dict[str, int]) -> list[dict[str, object]]:
    """Paint rock's vertices in the rock textures by their reference share of each depth band into the rock body
    (body_rock inside region; paint_profile.measure_rock_depth_cells). Textures that keep to the rim take the lowest
    draws (smooth noise) of each band and those that fill the core the highest, so one noise field carries each
    texture across bands in coherent masses: Tatooine's light rims and dark cores. Mutates layers; returns the slope
    rule each texture took."""
    depth_bands: np.ndarray = paint_profile.find_rock_depth_bands(paint_profile.measure_rock_depth_cells(body_rock,
                                                                                                          region))
    mix: np.ndarray = read_rock_depth_mix(profile, rocks)
    # Textures in order of their mean depth band: rim textures first.
    depth_preference: np.ndarray = mix.T @ np.arange(len(mix)) / np.maximum(mix.sum(axis=0), np.finfo(float).tiny)
    ordered: list[int] = [int(index) for index in np.argsort(depth_preference, kind="stable")]
    for band_index, band_mix in enumerate(mix):
        indices: np.ndarray = np.flatnonzero(rock & (depth_bands == band_index))
        if not indices.size:
            continue
        ranks: np.ndarray = np.argsort(np.argsort(draws.ravel()[indices], kind="stable"), kind="stable")
        # Mid-rank quantile of each vertex's draw within its band.
        rank_ratios: np.ndarray = (ranks + 0.5) / indices.size
        bounds: np.ndarray = np.cumsum(band_mix[ordered])
        picks: np.ndarray = np.minimum(np.searchsorted(bounds, rank_ratios), len(ordered) - 1)
        ordered_slots: np.ndarray = np.array([slots[rocks[index]] for index in ordered])
        layers.flat[indices] = ordered_slots[picks]
    return describe_rock_rules(layers, rock, slopes_degrees, rocks, slots)


def is_merged_into_flat_held_paint(texture: str, layers: np.ndarray, paintable: np.ndarray, playable: np.ndarray,
                                   slopes_degrees: np.ndarray, profile: PaintProfile, slots: dict[str, int]) -> bool:
    """Whether rock painted in texture would read as the held ground's flat paint instead: the census calls a slot rock
    by its median playable slope (paint_profile.ROCK_MIN_MEDIAN_SLOPE_DEGREES), and the texture's held flat vertices
    outnumber its held sloped ones plus its reference share of rock. the water layer's W_Mud00 shores made
    Endor's Mud rock read as shore, so its share was lost from rock_texture_share; the other rock textures take it."""
    held_slopes: np.ndarray = slopes_degrees[playable & ~paintable & (layers == slots[texture])]
    flat_count: int = int(np.count_nonzero(held_slopes < paint_profile.ROCK_MIN_MEDIAN_SLOPE_DEGREES))
    expected_rock_count: float = _share_of(profile, texture) * np.count_nonzero(playable)
    return flat_count > held_slopes.size - flat_count + expected_rock_count


def _read_border_rock_weights(profile: PaintProfile, rocks: list[str], playable: np.ndarray,
                              slopes_degrees: np.ndarray, play_weights: list[float]) -> list[float]:
    """The border's rock textures come in the reference border's proportions (by distance band, else by slope band
    for an older profile), not the play area's; a reference without a border paints it in the play area's."""
    if profile.border_distance_shares:
        distance_world: np.ndarray = paint_profile.measure_border_distance_world(playable)
        outer_border: np.ndarray = find_outer_border(playable, distance_world)
        return [float(count_distance_quota_vertices(read_border_distance_shares(profile, {texture}), outer_border,
                                                    distance_world)) for texture in rocks]
    if profile.border_band_shares:
        return [float(count_border_quota_vertices(profile, texture, ~playable, slopes_degrees)) for texture in rocks]
    return play_weights


def paint_rock(layers: np.ndarray, paintable: np.ndarray, playable: np.ndarray, slopes_degrees: np.ndarray,
               profile: PaintProfile, slots: dict[str, int], seed: int, *,
               heights_world: np.ndarray, shares_rock_by_massif: bool = False) -> tuple[dict[str, object], ...]:
    """Paint the rock slots on paintable ground: the playable area to the reference's rock share per slope band, its
    flat rock topped up beside it (choose_flat_rock), and the border to its border's (choose_border_rock). The
    play area's rock is split among the textures by depth into the rock body (split_rock_by_depth); a profile measured
    before depth shares, and the border, put steeper rock slots on steeper ground in their reference proportions.
    With shares_rock_by_massif (a bent reference) the band rock is choose_massif_band_rock's. Mutates layers and returns
    the slope-band rules it applied."""
    rocks: list[str] = sorted((texture for texture in _textures_with_role(profile, paint_profile.CARRIER_ROCK)
                               if texture in slots and not is_merged_into_flat_held_paint(
                                   texture, layers, paintable, playable, slopes_degrees, profile, slots)),
                              key=lambda texture: _band_of(profile, texture))
    if not rocks:
        return ()
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(layers.shape, dtype=np.float64) * shaping.CELL / BAND_FEATURE_SCALE_WORLD
    # The same jittered threshold auto_paint uses, so rock rims wander instead of tracing one contour.
    jittered_degrees: np.ndarray = slopes_degrees - BAND_SLOPE_JITTER_DEGREES * terrain_noise.value_noise(
        grid_x, grid_y, seed + ROCK_SEED_OFFSET)
    hard: np.ndarray
    # Band-ratio profiles have no slope floor: -inf leaves the clip after claims below doing nothing.
    floor_degrees: float = -math.inf
    existing_rock: np.ndarray = ~paintable & np.isin(layers, [slots[texture] for texture in rocks])
    flat_share_ratio: float = profile.rock_flat_share_ratio or 0.0
    if profile.rock_band_ratios:
        play_ratios: tuple[float, ...] = tuple(ratio for _low, _high, ratio in profile.rock_band_ratios)
        # Every reference rock texture counts, including one skipped here as merged into flat held paint.
        reference_rock_share: float = sum(_share_of(profile, texture)
                                          for texture in _textures_with_role(profile, paint_profile.CARRIER_ROCK))
        # choose_flat_rock paints the flat band's rock, so the sloped bands keep its share of the cap free.
        has_flat_rule: bool = profile.rock_flat_share_ratio is not None
        sloped_ratios: tuple[float, ...] = (0.0, *play_ratios[1:]) if has_flat_rule else play_ratios
        band_cap_ratio: float = reference_rock_share * MAX_ROCK_SHARE_REFERENCE_RATIO * (1 - flat_share_ratio)
        capped_ratios: tuple[float, ...] = scale_band_ratios_to_cap(sloped_ratios, playable, slopes_degrees,
                                                                    band_cap_ratio)
        # The blurred slope keeps the rim jitter on top, as the raw ranking had it.
        body_degrees: np.ndarray = (relief_raster.low_pass_relief(slopes_degrees, ROCK_BODY_SLOPE_SCALE_WORLD)
                                    + jittered_degrees - slopes_degrees)
        band_rock: np.ndarray = (
            choose_massif_band_rock(playable, paintable, existing_rock, slopes_degrees, body_degrees, capped_ratios,
                                    band_cap_ratio, heights_world) if shares_rock_by_massif
            else choose_band_rock(playable, paintable, existing_rock, slopes_degrees, body_degrees, capped_ratios,
                                  band_cap_ratio))
        hard = (band_rock
                | choose_border_rock(playable, paintable, existing_rock, slopes_degrees, jittered_degrees, profile,
                                     seed))
    else:
        floor_degrees = _read_rock_floor_degrees(profile, rocks[0])
        hard = jittered_degrees >= floor_degrees
    rock: np.ndarray = paint_rules.claims(hard, ROCK_BLEND_WORLD,
                                          seeded.rng_for_stream(seed, 0, "paint_from_reference:rock")) & paintable
    if not rock.any():
        return ()
    # claims' blend dithers rock a little past the floor rule's edge; the floor rule paints none under its floor.
    rock &= jittered_degrees >= floor_degrees
    play_weights: list[float] = [_share_of(profile, texture) for texture in rocks]
    if not profile.rock_band_ratios:
        return tuple(split_rock_textures(layers, rock, slopes_degrees, jittered_degrees, profile, rocks,
                                         play_weights, slots, limits_flat_rock=True))
    rock |= choose_flat_rock(rock | existing_rock, paintable, playable, slopes_degrees, heights_world, profile, seed)
    rules: list[dict[str, object]] = []
    if profile.rock_depth_shares:
        # The jitter field doubles as the depth split's smooth draws, so texture masses follow the rim noise.
        draws: np.ndarray = jittered_degrees - slopes_degrees
        rules += split_rock_by_depth(layers, rock & playable, rock | existing_rock, playable, slopes_degrees, draws,
                                     profile, rocks, slots)
    else:
        rules += split_rock_textures(layers, rock & playable, slopes_degrees, jittered_degrees, profile, rocks,
                                     play_weights, slots, limits_flat_rock=True)
    border_weights: list[float] = _read_border_rock_weights(profile, rocks, playable, slopes_degrees, play_weights)
    # The census reads carrier roles over the playable area only, so border rock may lie flat.
    rules += split_rock_textures(layers, rock & ~playable, slopes_degrees, jittered_degrees, profile, rocks,
                                 border_weights, slots, limits_flat_rock=False)
    return tuple(rules)


def _draw_patch_noise(candidates: np.ndarray, seed: int, scale_world: float, amplitude: float) -> np.ndarray:
    """Smooth noise draws, uniform over candidates at the patch scale, plus the per-vertex edge jitter."""
    coarse_world: float = float(np.clip(scale_world, MIN_PATCH_SCALE_WORLD, MAX_MOTTLE_SCALE_WORLD))
    fine_world: float = max(MIN_PATCH_SCALE_WORLD, coarse_world * FINE_TO_COARSE_SCALE_RATIO)
    draws: np.ndarray = paint_profile.draw_patch_noise(candidates, seed, fine_scale_world=fine_world,
                                                  coarse_scale_world=coarse_world)
    jitter: np.ndarray = seeded.rng_for_stream(seed, 0, "paint_from_reference:edges").random(candidates.shape)
    return draws + amplitude * (jitter - 0.5)


def _rank_context(score: np.ndarray, noise: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Per candidate, its rank (0-1) by falling context score, ties broken by the noise; 1 outside candidates."""
    order: np.ndarray = np.lexsort((noise[candidates], -score[candidates]))
    ranks: np.ndarray = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64) / order.size
    ranked: np.ndarray = np.ones(candidates.shape, dtype=np.float64)
    ranked[candidates] = ranks
    return ranked


def choose_patch_vertices(candidates: np.ndarray, ground: np.ndarray, wanted: int, noise: np.ndarray,
                          score: np.ndarray | None, reference_correlation: float) -> np.ndarray:
    """The wanted candidates with the lowest mix of context rank and noise. The context weight is the one of
    CONTEXT_WEIGHT_RATIOS whose pick correlates with the context score over the open ground closest to the reference's
    correlation, so a slot the reference places by context follows it as strongly and no more."""
    def pick(field: np.ndarray) -> np.ndarray:
        threshold: float = float(np.partition(field[candidates], wanted - 1)[wanted - 1])
        return candidates & (field <= threshold)

    if score is None:
        return pick(noise)
    context_rank: np.ndarray = _rank_context(score, noise, candidates)
    best: np.ndarray = pick(noise)
    best_miss: float = math.inf
    for weight in CONTEXT_WEIGHT_RATIOS:
        chosen: np.ndarray = pick(weight * context_rank + (1 - weight) * noise)
        miss: float = abs(paint_profile.measure_context_correlation(chosen, score, ground) - reference_correlation)
        if miss < best_miss:
            best, best_miss = chosen, miss
    return best


def drop_road_patch_textures(profile: PaintProfile, slots: dict[str, int], road_slots: set[int]) -> dict[str, int]:
    """slots without the reference's patch textures this session paints its routes in (list_road_paint_slots): a patch
    of a road's own slot joins the road, so the census read the patches and roads as one trail web (the arid layer
    replay's route web went from 2 dead ends to 65 after paint). Their share of the open ground stays base ground."""
    patches: list[str] = _textures_with_role(profile, paint_profile.CARRIER_PATCH)
    return {texture: slot for texture, slot in slots.items() if not (texture in patches and slot in road_slots)}


def _order_patch_textures(profile: PaintProfile, slots: dict[str, int]) -> list[str]:
    """The loaded patch textures, largest reference share first: the order paint_profile.learn_slot_context learns
    them in, which painting and measuring must both follow."""
    loaded: list[str] = [texture for texture in _textures_with_role(profile, paint_profile.CARRIER_PATCH)
                         if texture in slots]
    return sorted(loaded, key=lambda texture: -_share_of(profile, texture))


def is_within_patch_gates(measured: paint_profile.PatchShape, target: paint_profile.PatchShape) -> bool:
    """Whether every patch quantity _judge_gates checks lies within PATCH_SHAPE_REFERENCE_LIMIT_RATIO of the target."""
    pairs: tuple[tuple[float, float], ...] = ((measured.p50_hectares, target.p50_hectares),
                                              (measured.p90_hectares, target.p90_hectares),
                                              (measured.irregularity_ratio, target.irregularity_ratio))
    return all(wanted / PATCH_SHAPE_REFERENCE_LIMIT_RATIO <= value <= wanted * PATCH_SHAPE_REFERENCE_LIMIT_RATIO
               for value, wanted in pairs)


def is_within_context_gate(chosen: np.ndarray, score: np.ndarray | None, ground: np.ndarray,
                           correlation: float) -> bool:
    """Whether chosen's context correlation over ground lies in the band _judge_gates checks; True when the slot is
    not judged (no score, or a reference correlation under CONTEXT_MIN_JUDGED_CORRELATION)."""
    if score is None or correlation < CONTEXT_MIN_JUDGED_CORRELATION:
        return True
    low_ratio, high_ratio = CONTEXT_CORRELATION_BAND_RATIOS
    measured: float = paint_profile.measure_context_correlation(chosen, score, ground)
    return correlation * low_ratio <= measured <= correlation * high_ratio


def _run_patch_trials(candidates: np.ndarray, ground: np.ndarray, playable: np.ndarray, wanted: int,
                      score: np.ndarray | None, correlation: float, seed: int,
                      target: paint_profile.PatchShape,
                      bias: np.ndarray | float) -> tuple[np.ndarray, tuple[bool, bool, float]]:
    """The best trial of fit_patch_vertices over every edge noise amplitude and patch scale, with its rank: (misses a
    shape gate, misses the context gate, summed shape miss); infinite miss when no trial paints a patch. bias is added
    to every trial's noise."""
    diameter_world: float = 2 * math.sqrt(target.p90_hectares * paint_profile.SQUARE_WORLD_PER_HECTARE / math.pi)
    best: np.ndarray = np.zeros_like(candidates)
    # False sorts first, so a trial inside every gate wins. Among trials the shape gates rank alike, one inside the
    # context gate wins: an earlier desert test's sand patches correlated 0.106-0.138 with their context on noise alone (weight 0)
    # against a 0.130 ceiling, and the shape fit kept a 0.132 trial.
    best_rank: tuple[bool, bool, float] = (True, True, math.inf)
    for amplitude in EDGE_NOISE_AMPLITUDES:
        for factor in PATCH_SCALE_FACTORS:
            scale_world: float = max(MIN_PATCH_SCALE_WORLD, diameter_world * factor)
            noise: np.ndarray = _draw_patch_noise(candidates, seed, scale_world, amplitude) + bias
            chosen: np.ndarray = choose_patch_vertices(candidates, ground, wanted, noise, score, correlation)
            measured: paint_profile.PatchShape = paint_profile.measure_patch_shape(chosen & playable)
            if measured.p50_hectares <= 0:
                continue
            # Both size quantiles constrain the spread; shape prevents size-only fits becoming discs or speckle.
            miss: float = (abs(math.log(measured.p50_hectares / target.p50_hectares))
                           + abs(math.log(measured.p90_hectares / target.p90_hectares))
                           + abs(math.log(measured.irregularity_ratio / target.irregularity_ratio)))
            if target.boundary_edges_per_vertex_ratio > 0:
                miss += PATCH_BOUNDARY_DENSITY_WEIGHT_RATIO * abs(math.log(
                    measured.boundary_edges_per_vertex_ratio / target.boundary_edges_per_vertex_ratio))
            rank: tuple[bool, bool, float] = (not is_within_patch_gates(measured, target),
                                              not is_within_context_gate(chosen, score, ground, correlation), miss)
            if rank < best_rank:
                best, best_rank = chosen, rank
    return best, best_rank


def fit_patch_vertices(candidates: np.ndarray, ground: np.ndarray, playable: np.ndarray, wanted: int,
                       score: np.ndarray | None, correlation: float, seed: int,
                       target: paint_profile.PatchShape, bias: np.ndarray | float = 0.0) -> np.ndarray:
    """Fit size quantiles and outline shape together; every trial uses fresh procedural fields, never source paint.
    A trial whose quantities all pass their gates (is_within_patch_gates) beats any that does not: the summed miss
    alone traded one quantile away for the others. When no
    trial passes every gate, the trials run again without the candidate slivers (drop_pieces_under_patch_floor).
    bias (build_patch_bias: family parent, region field, pavement ring) is added to every trial's noise."""
    best: np.ndarray
    best_rank: tuple[bool, bool, float]
    best, best_rank = _run_patch_trials(candidates, ground, playable, wanted, score, correlation, seed, target, bias)
    kept: np.ndarray = drop_pieces_under_patch_floor(candidates, target) if best_rank[0] else candidates
    if best_rank[0] and kept.any():
        retry: np.ndarray
        retry_rank: tuple[bool, bool, float]
        retry, retry_rank = _run_patch_trials(kept, ground, playable, min(wanted, int(np.count_nonzero(kept))), score,
                                              correlation, seed, target, bias)
        if retry_rank < best_rank:
            best, best_rank = retry, retry_rank
    if best_rank[-1] == math.inf:
        diameter_world: float = 2 * math.sqrt(target.p90_hectares * paint_profile.SQUARE_WORLD_PER_HECTARE / math.pi)
        noise: np.ndarray = _draw_patch_noise(candidates, seed, max(MIN_PATCH_SCALE_WORLD, diameter_world), 0.0) + bias
        return choose_patch_vertices(candidates, ground, wanted, noise, score, correlation)
    return best


def drop_pieces_under_patch_floor(candidates: np.ndarray, target: paint_profile.PatchShape) -> np.ndarray:
    """candidates without their connected pieces smaller than the patch gate's median floor (target p50 over
    PATCH_SHAPE_REFERENCE_LIMIT_RATIO); those stay base ground. A later patch slot's open ground is what the larger
    slots and rock leave: an earlier forest test's W_Forest_Grass00 candidates were 776 pieces with a 0.04 ha median, so every
    trial's patches came out at a 0.32-0.48 ha median against Endor's 1.44."""
    labels: np.ndarray
    labels, _ = relief_raster.label_components(candidates)
    piece_hectares: np.ndarray = (np.bincount(labels.ravel()) * shaping.CELL * shaping.CELL
                                  / paint_profile.SQUARE_WORLD_PER_HECTARE)
    is_kept: np.ndarray = piece_hectares >= target.p50_hectares / PATCH_SHAPE_REFERENCE_LIMIT_RATIO
    # Label 0 is the ground outside candidates.
    is_kept[0] = False
    return is_kept[labels]


def count_border_quota_vertices(profile: PaintProfile, texture: str, border: np.ndarray,
                                slopes_degrees: np.ndarray) -> int:
    """The border vertices texture takes: per paint_profile slope band, the reference border's share of that band in
    texture times the session border's vertices in it."""
    band_counts: np.ndarray = np.bincount(paint_profile.find_slope_bands(slopes_degrees)[border],
                                          minlength=len(paint_profile.list_slope_bands()))
    wanted: float = sum(share * band_counts[paint_profile.PAINT_SLOPE_BAND_EDGES_DEGREES.index(low)]
                        for name, low, _high, share in profile.border_band_shares if name == texture)
    return round(wanted)


def count_border_patch_quota(profile: PaintProfile, texture: str, playable: np.ndarray, slopes_degrees: np.ndarray,
                             distance_world: np.ndarray, play_rule_count: int) -> int:
    """The border vertices a patch texture takes: by the reference border's distance band shares past the edge band,
    else by its slope band shares for an older profile, else (a reference without a border) play_rule_count, its
    play-area share of the border's open ground."""
    if profile.border_distance_shares:
        return count_distance_quota_vertices(read_border_distance_shares(profile, {texture}),
                                             find_outer_border(playable, distance_world), distance_world)
    if profile.border_band_shares:
        return count_border_quota_vertices(profile, texture, ~playable, slopes_degrees)
    return play_rule_count


def choose_border_patch_vertices(profile: PaintProfile, texture: str, rim_candidates: np.ndarray,
                                 playable: np.ndarray, slopes_degrees: np.ndarray, distance_world: np.ndarray,
                                 wanted: int, noise: np.ndarray) -> np.ndarray:
    """A patch texture's border vertices: per distance band as the reference border holds it
    (choose_by_distance_shares, whose band quotas replace wanted), else the wanted rim candidates lowest in noise."""
    if not profile.border_distance_shares:
        return choose_patch_vertices(rim_candidates, rim_candidates, wanted, noise, None, 0.0)
    return choose_by_distance_shares(rim_candidates, find_outer_border(playable, distance_world),
                                     np.zeros_like(rim_candidates), distance_world,
                                     read_border_distance_shares(profile, {texture}), noise, slopes_degrees)


@dataclass(frozen=True)
class FamilyFields:
    """The noise fields one patch family shares (draw_family_fields); parent is None for a texture alone."""
    parent: np.ndarray | None
    region: np.ndarray


def measure_patch_diameter_world(target: paint_profile.PatchShape) -> float:
    """The diameter of a disc as large as the target's p90 patch."""
    return 2 * math.sqrt(target.p90_hectares * paint_profile.SQUARE_WORLD_PER_HECTARE / math.pi)


def group_patch_families(profile: PaintProfile, patches: list[str]) -> list[list[str]]:
    """patches grouped into families: textures joined, directly or through others, by a learned adjacency lift of at
    least FAMILY_MIN_LIFT_RATIO. Members keep patches' order, so a family's first member is painted first."""
    family_ids: dict[str, int] = {texture: index for index, texture in enumerate(patches)}
    for first, second, lift in profile.adjacency_lifts:
        if lift < FAMILY_MIN_LIFT_RATIO or first not in family_ids or second not in family_ids:
            continue
        merged_id: int = family_ids[second]
        family_ids = {texture: family_ids[first] if family_id == merged_id else family_id
                      for texture, family_id in family_ids.items()}
    families: dict[int, list[str]] = {}
    for texture in patches:
        families.setdefault(family_ids[texture], []).append(texture)
    return list(families.values())


def draw_family_fields(families: list[list[str]], shapes: dict[str, paint_profile.PatchShape],
                       grid_shape: tuple[int, ...], seed: int) -> dict[str, FamilyFields]:
    """Per patch texture, its family's fields, drawn once per family: a region field REGION_FIELD_SCALE_BLOCKS blocks
    across and, for a family of two or more, a parent field at FAMILY_PARENT_SCALE_RATIO of its widest patch."""
    everywhere: np.ndarray = np.ones(grid_shape, dtype=bool)
    region_scale_world: float = REGION_FIELD_SCALE_BLOCKS * paint_profile.BLOCK_SHARE_BLOCK_CELLS * shaping.CELL
    fields_by_texture: dict[str, FamilyFields] = {}
    for index, family in enumerate(families):
        family_seed: int = seed + index * PATCH_SEED_STRIDE
        region: np.ndarray = _draw_patch_noise(everywhere, family_seed + REGION_FIELD_SEED_OFFSET, region_scale_world,
                                               0.0)
        parent: np.ndarray | None = None
        if len(family) > 1:
            widest_world: float = max((measure_patch_diameter_world(shapes[texture]) for texture in family
                                       if texture in shapes), default=MIN_PATCH_SCALE_WORLD)
            parent = _draw_patch_noise(everywhere, family_seed + FAMILY_PARENT_SEED_OFFSET,
                                       FAMILY_PARENT_SCALE_RATIO * widest_world, 0.0)
        for texture in family:
            fields_by_texture[texture] = FamilyFields(parent, region)
    return fields_by_texture


def build_pavement_ring_biases(profile: PaintProfile, patches: list[str],
                               held_pavement: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per patch texture among a held pavement texture's PAVEMENT_RING_NEIGHBOURS highest learned adjacency lifts (at
    least FAMILY_MIN_LIFT_RATIO), a draw bias falling linearly to -PAVEMENT_RING_WEIGHT_RATIO on that pavement, so its
    patches ring the plates. held_pavement maps each pavement texture to its held vertices."""
    biases: dict[str, np.ndarray] = {}
    for pavement, pavement_vertices in held_pavement.items():
        lifts: dict[str, float] = {texture: paint_profile.read_adjacency_lift(profile, pavement, texture)
                                   for texture in patches}
        neighbours: list[str] = sorted((texture for texture in patches if lifts[texture] >= FAMILY_MIN_LIFT_RATIO),
                                       key=lambda texture: -lifts[texture])[:PAVEMENT_RING_NEIGHBOURS]
        if not neighbours:
            continue
        proximity: np.ndarray = np.clip(1 - openness.chamfer(pavement_vertices) / PAVEMENT_RING_REACH_WORLD, 0, 1)
        for texture in neighbours:
            biases[texture] = biases.get(texture, 0.0) - PAVEMENT_RING_WEIGHT_RATIO * proximity
    return biases


def fit_region_amplitude(candidates: np.ndarray, playable: np.ndarray, wanted: int, noise: np.ndarray,
                         region: np.ndarray, target_spread: float) -> float:
    """The REGION_AMPLITUDES entry whose pick (the wanted candidates lowest in noise plus amplitude x region) spreads
    over the playable blocks with the coefficient of variation nearest target_spread."""
    best_amplitude: float = 0.0
    best_miss: float = math.inf
    for amplitude in REGION_AMPLITUDES:
        chosen: np.ndarray = choose_patch_vertices(candidates, candidates, wanted, noise + amplitude * region, None, 0.0)
        spread: float | None = paint_profile.measure_block_share_cv(chosen, playable)
        # No whole playable blocks, nothing chosen or a zero spread leave no miss to fit; the amplitude stays off.
        if not spread:
            continue
        miss: float = abs(math.log(spread / target_spread))
        if miss < best_miss:
            best_amplitude, best_miss = amplitude, miss
    return best_amplitude


def build_patch_bias(profile: PaintProfile, texture: str, candidates: np.ndarray, playable: np.ndarray, wanted: int,
                     family: FamilyFields, ring_bias: np.ndarray | float, seed: int,
                     target: paint_profile.PatchShape | None) -> np.ndarray | float:
    """A patch texture's draw bias: its family's parent field at FAMILY_PARENT_WEIGHT_RATIO, its pavement ring, and its
    family's region field at the amplitude fitted to the reference's block share spread (fit_region_amplitude, on
    draws at the texture's patch diameter). A profile measured before block spreads gets no region field."""
    bias: np.ndarray | float = ring_bias
    if family.parent is not None:
        bias = bias + FAMILY_PARENT_WEIGHT_RATIO * family.parent
    target_spread: float | None = dict(profile.slot_block_share_cvs).get(texture)
    if not target_spread:
        return bias
    scale_world: float = measure_patch_diameter_world(target) if target is not None else MIN_PATCH_SCALE_WORLD
    noise: np.ndarray = _draw_patch_noise(candidates, seed, max(MIN_PATCH_SCALE_WORLD, scale_world),
                                          REGION_FIT_EDGE_NOISE_AMPLITUDE) + bias
    amplitude: float = fit_region_amplitude(candidates, playable, wanted, noise, family.region, target_spread)
    return bias + amplitude * family.region


def score_zone_side(playable: np.ndarray, seed: int) -> np.ndarray:
    """Per vertex, how far (world units) it lies toward the side ground-zone paint keeps to: its offset from a line
    through the playable centre, facing one of ZONE_SIDE_DIRECTIONS directions chosen by seed, plus smooth noise up to
    ZONE_EDGE_WARP_WORLD either way so the zone's edge does not run straight."""
    direction_index: int = int(seeded.rng_for_stream(seed, 0, "paint_from_reference:zone_side")
                               .integers(ZONE_SIDE_DIRECTIONS))
    angle_radians: float = 2 * math.pi * direction_index / ZONE_SIDE_DIRECTIONS
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(playable.shape)
    playable_rows: np.ndarray
    playable_cols: np.ndarray
    playable_rows, playable_cols = np.nonzero(playable)
    offsets_world: np.ndarray = ((cols - playable_cols.mean()) * math.cos(angle_radians)
                                 + (rows - playable_rows.mean()) * math.sin(angle_radians)) * shaping.CELL
    warp_draws: np.ndarray = paint_profile.draw_patch_noise(np.ones(playable.shape, dtype=bool),
                                                            seed + ZONE_SIDE_SEED_OFFSET,
                                                            coarse_scale_world=ZONE_EDGE_WARP_SCALE_WORLD)
    # The draws are uniform in [0, 1); centred and doubled they shift the line by up to the warp either way.
    return offsets_world + ZONE_EDGE_WARP_WORLD * (2 * warp_draws - 1)


def choose_zone_region(profile: PaintProfile, open_ground: np.ndarray, slopes_degrees: np.ndarray,
                       playable: np.ndarray, ground_count: int, reference_ground_share: float,
                       seed: int) -> np.ndarray:
    """Where ground-zone paint goes (PaintProfile.zone_textures): the open ground its textures' slope bands allow that
    lies farthest toward the seeded side (score_zone_side), as many vertices as the zone's half-map share of its
    quota. The zone textures then fill one body, as shipped Dantooine's do, instead of scattering patches over half
    the map. Empty without zone textures."""
    if not profile.zone_textures:
        return np.zeros_like(playable)
    steepest_degrees: float = max(_band_of(profile, texture)[1] for texture in profile.zone_textures)
    zone_ground: np.ndarray = open_ground & playable & (slopes_degrees <= steepest_degrees)
    zone_ratio: float = sum(_share_of(profile, texture) for texture in profile.zone_textures) / reference_ground_share
    wanted: int = min(int(np.count_nonzero(zone_ground)),
                      round(profile.zone_half_map_ratio * zone_ratio * ground_count))
    if wanted == 0:
        return np.zeros_like(playable)
    side_world: np.ndarray = score_zone_side(playable, seed)
    threshold_world: float = float(np.partition(side_world[zone_ground], -wanted)[-wanted])
    return zone_ground & (side_world >= threshold_world)


def split_zone_quota(profile: PaintProfile, texture: str, candidates: np.ndarray, wanted: int,
                     zone_region: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """(candidates, wanted) parts to paint a patch texture in. Other patch textures get one part off zone_region, which
    is the zone's own ground. Ground-zone paint (PaintProfile.zone_textures) gets the reference's half-map share of
    its quota inside zone_region and the rest outside, each capped at its candidates, so a share the region cannot
    hold goes outside. A part with nothing wanted is left out."""
    if texture not in profile.zone_textures:
        open_candidates: np.ndarray = candidates & ~zone_region
        return [(open_candidates, min(int(np.count_nonzero(open_candidates)), wanted))] if wanted > 0 else []
    inside: np.ndarray = candidates & zone_region
    outside: np.ndarray = candidates & ~zone_region
    inside_wanted: int = min(int(np.count_nonzero(inside)), round(profile.zone_half_map_ratio * wanted))
    outside_wanted: int = min(int(np.count_nonzero(outside)), wanted - inside_wanted)
    return [(part, part_wanted) for part, part_wanted in ((inside, inside_wanted), (outside, outside_wanted))
            if part_wanted > 0]


def _pick_patch_vertices(candidates: np.ndarray, ground: np.ndarray, playable: np.ndarray, wanted: int,
                         biased_noise: np.ndarray, score: np.ndarray | None, correlation: float, seed: int,
                         target: paint_profile.PatchShape | None, bias: np.ndarray | float) -> np.ndarray:
    """fit_patch_vertices (which draws its own noise and adds bias) when the reference has a patch shape for the
    texture, else the plain pick on biased_noise."""
    if target is not None and target.p50_hectares > 0:
        return fit_patch_vertices(candidates, ground, playable, wanted, score, correlation, seed, target, bias)
    return choose_patch_vertices(candidates, ground, wanted, biased_noise, score, correlation)


def paint_patches(layers: np.ndarray, paintable: np.ndarray, playable: np.ndarray, slopes_degrees: np.ndarray,
                  profile: PaintProfile, slots: dict[str, int], session_context: dict[str, np.ndarray], seed: int,
                  scale_world: float, amplitude: float, road_clearance: np.ndarray,
                  held_pavement: dict[str, np.ndarray] | None = None) -> None:
    """Paint each patch slot, largest first, as soft noise-field patches over base ground within its slope band, placed
    by its learned context (binned context features of the session); mutates layers. Each takes its reference share
    of the open ground (base and patches), since the session's trails, rock and plates differ from the reference's.
    Trail-texture patches keep out of road_clearance (TRAIL_PATCH_ROAD_CLEARANCE_STEPS). Play-area draws carry
    build_patch_bias: family parent fields, regional fields and rings round held_pavement (texture -> held vertices).
    Ground-zone textures keep the reference's half-map share of their quota in one body on one side of the map
    (choose_zone_region, split_zone_quota).
    """
    base_slot: int = slots[profile.base_slot]
    ground_count: int = int(np.count_nonzero(paintable & playable & (layers == base_slot)))
    rim_ground_count: int = int(np.count_nonzero(paintable & ~playable & (layers == base_slot)))
    patches: list[str] = _order_patch_textures(profile, slots)
    reference_ground_share: float = sum(_share_of(profile, texture) for texture in (profile.base_slot, *patches))
    correlations: dict[str, float] = dict(profile.slot_context_correlations)
    densities: dict[str, float] = dict(profile.slot_boundary_densities)
    shapes: dict[str, paint_profile.PatchShape] = {name: paint_profile.PatchShape(middle, high, shape,
                                                                              densities.get(name, 0.0))
                                                   for name, middle, high, shape in profile.slot_patch_shapes}
    distance_world: np.ndarray = paint_profile.measure_border_distance_world(playable)
    # Distance-share border paint leaves the edge band to blend_play_paint_over_edge.
    border_ground: np.ndarray = (find_outer_border(playable, distance_world) if profile.border_distance_shares
                                 else ~playable)
    family_fields: dict[str, FamilyFields] = draw_family_fields(group_patch_families(profile, patches), shapes,
                                                                layers.shape, seed)
    ring_biases: dict[str, np.ndarray] = build_pavement_ring_biases(profile, patches, held_pavement or {})
    zone_region: np.ndarray = choose_zone_region(profile, paintable & (layers == base_slot), slopes_degrees, playable,
                                                 ground_count, reference_ground_share, seed)
    for index, texture in enumerate(patches):
        # The open ground this slot still has, as paint_profile.learn_slot_context measures its context against
        # (judged over the playable part of it, where the reference was measured).
        ground: np.ndarray = paintable & (layers == base_slot)
        candidates: np.ndarray = ground & (slopes_degrees <= _band_of(profile, texture)[1])
        if reference.is_trail_texture(texture):
            candidates &= ~road_clearance
        rim_candidates: np.ndarray = candidates & border_ground
        candidates &= playable
        ground_ratio: float = _share_of(profile, texture) / reference_ground_share
        wanted: int = min(int(np.count_nonzero(candidates)), round(ground_ratio * ground_count))
        if wanted == 0:
            continue
        noise: np.ndarray = _draw_patch_noise(candidates, seed + EDGE_NOISE_SEED_OFFSET + index * PATCH_SEED_STRIDE,
                                              scale_world, amplitude)
        log_ratios: dict[str, tuple[float, ...]] = paint_profile.read_slot_log_ratios(profile, texture)
        score: np.ndarray | None = paint_profile.score_context(session_context, log_ratios) if log_ratios else None
        target: paint_profile.PatchShape | None = shapes.get(texture)
        bias: np.ndarray | float = build_patch_bias(profile, texture, candidates, playable, wanted,
                                                    family_fields[texture], ring_biases.get(texture, 0.0),
                                                    seed + EDGE_NOISE_SEED_OFFSET + index * PATCH_SEED_STRIDE, target)
        for part_candidates, part_wanted in split_zone_quota(profile, texture, candidates, wanted, zone_region):
            chosen: np.ndarray = _pick_patch_vertices(part_candidates, ground & playable, playable, part_wanted,
                noise + bias, score, correlations.get(texture, 0.0),
                seed + EDGE_NOISE_SEED_OFFSET + index * PATCH_SEED_STRIDE, target, bias)
            layers[chosen] = slots[texture]
        # A context-favoured rim must not consume a minor slot's entire playable quota (Felucia grass).
        rim_quota: int = count_border_patch_quota(profile, texture, playable, slopes_degrees, distance_world,
                                                  round(ground_ratio * rim_ground_count))
        rim_wanted: int = min(int(np.count_nonzero(rim_candidates)), rim_quota)
        if rim_wanted > 0:
            rim_scale_world: float = (2 * math.sqrt(target.p90_hectares * paint_profile.SQUARE_WORLD_PER_HECTARE
                                                   / math.pi) if target is not None else scale_world)
            rim_noise: np.ndarray = _draw_patch_noise(rim_candidates,
                seed + EDGE_NOISE_SEED_OFFSET + index * PATCH_SEED_STRIDE, rim_scale_world, amplitude)
            rim_chosen: np.ndarray = choose_border_patch_vertices(profile, texture, rim_candidates, playable,
                                                                  slopes_degrees, distance_world, rim_wanted,
                                                                  rim_noise)
            layers[rim_chosen] = slots[texture]


def _measure_patch_p90_hectares(layers: np.ndarray, playable: np.ndarray, profile: PaintProfile,
                                slots: dict[str, int]) -> float:
    patch_slots: list[int] = [slots[texture] for texture in _textures_with_role(profile, paint_profile.CARRIER_PATCH)
                              if texture in slots]
    return paint_profile.measure_patch_area_hectares(layers, playable, patch_slots)[1]


def find_nearest_play_paint(layers: np.ndarray, paintable: np.ndarray, playable: np.ndarray,
                            reach: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(paint, is_reached): layers with each reach vertex painted as its nearest paintable playable vertex, reached
    one 4-neighbour step at a time through reach, and which reach vertices a step reached."""
    paint: np.ndarray = layers.copy()
    is_filled: np.ndarray = paintable & playable
    has_grown: bool = True
    while has_grown:
        has_grown = False
        # (reached, source): each vertex and its neighbour above, below, left and right.
        for reached, source in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
                                (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])):
            is_reached: np.ndarray = reach[reached] & ~is_filled[reached] & is_filled[source]
            paint[reached][is_reached] = paint[source][is_reached]
            is_filled[reached] |= is_reached
            has_grown = has_grown or bool(is_reached.any())
    return paint, is_filled & reach


def blend_play_paint_over_edge(layers: np.ndarray, paintable: np.ndarray, playable: np.ndarray, seed: int) -> None:
    """Carry the play rule's result over the edge line: every paintable border vertex within EDGE_BAND_WIDTH_WORLD
    takes its nearest play paint, and past it out to EDGE_BLEND_REACH_WORLD a vertex does so where smooth noise beats a
    threshold rising with distance (EDGE_BLEND_START_KEPT_RATIO), so the border's own paint takes over along a
    wandering front instead of a line. Vertices no step reaches keep their paint. Mutates layers."""
    distance_world: np.ndarray = paint_profile.measure_border_distance_world(playable)
    reach: np.ndarray = paintable & ~playable & (distance_world < EDGE_BLEND_REACH_WORLD)
    play_paint: np.ndarray
    is_reached: np.ndarray
    play_paint, is_reached = find_nearest_play_paint(layers, paintable, playable, reach)
    past_band_ratio: np.ndarray = ((distance_world - EDGE_BAND_WIDTH_WORLD)
                                   / (EDGE_BLEND_REACH_WORLD - EDGE_BAND_WIDTH_WORLD))
    dropped_ratio: np.ndarray = np.where(distance_world < EDGE_BAND_WIDTH_WORLD, 0.0,
                                         1 - EDGE_BLEND_START_KEPT_RATIO * (1 - past_band_ratio))
    draws: np.ndarray = paint_profile.draw_patch_noise(reach, seed + EDGE_BLEND_SEED_OFFSET,
                                                       coarse_scale_world=EDGE_BLEND_NOISE_SCALE_WORLD)
    is_kept: np.ndarray = is_reached & (draws >= dropped_ratio)
    layers[is_kept] = play_paint[is_kept]


def compose_paint(document: MapDocument, profile: PaintProfile, slots: dict[str, int], hold: np.ndarray,
                  session_context: dict[str, np.ndarray], seed: int,
                  shares_rock_by_massif: bool = False) -> ComposedPaint:
    """The session's new layers: base ground, rock and patches on every vertex outside hold, with the patch scale
    and edge noise that best match the reference's patch size and edge raggedness; session_context is the session's
    binned context features. shares_rock_by_massif is paint_rock's."""
    playable: np.ndarray = census._build_rim_playable_mask(document)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    names: tuple[str, ...] = tuple(document.layer_names or ())
    paintable: np.ndarray = ~hold
    grounded: np.ndarray = document.layers.copy()
    grounded[paintable] = slots[profile.base_slot]
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    rock_rules: tuple[dict[str, object], ...] = paint_rock(grounded, paintable, playable, slopes_degrees, profile,
                                                           slots, seed, heights_world=heights_world,
                                                           shares_rock_by_massif=shares_rock_by_massif)
    road_clearance: np.ndarray = relief_raster.grow_mask(protected_road_mask(document),
                                                         TRAIL_PATCH_ROAD_CLEARANCE_STEPS)
    target_p90_hectares: float = profile.patch_area_hectares[1]
    held_pavement: dict[str, np.ndarray] = {texture: hold & _find_texture_cells(document, (texture,))
                                            for texture in _textures_with_role(profile, paint_profile.CARRIER_PAVEMENT)}
    if profile.slot_patch_shapes:
        layers: np.ndarray = grounded.copy()
        paint_patches(layers, paintable, playable, slopes_degrees, profile, slots, session_context, seed,
                      MIN_PATCH_SCALE_WORLD, 0.0, road_clearance, held_pavement)
        if profile.border_distance_shares:
            blend_play_paint_over_edge(layers, paintable, playable, seed)
        return ComposedPaint(layers, rock_rules, None, None)
    best: ComposedPaint | None = None
    best_miss: float = math.inf
    for amplitude in EDGE_NOISE_AMPLITUDES:
        scale_world: float = 2 * math.sqrt(target_p90_hectares * paint_profile.SQUARE_WORLD_PER_HECTARE / math.pi)
        for _ in range(PATCH_SCALE_PASSES + 1):
            layers: np.ndarray = grounded.copy()
            paint_patches(layers, paintable, playable, slopes_degrees, profile, slots, session_context, seed,
                          scale_world, amplitude, road_clearance)
            measured_p90_hectares: float = _measure_patch_p90_hectares(layers, playable, profile, slots)
            if not measured_p90_hectares or not target_p90_hectares:
                break
            # Patch area grows with the square of the noise feature scale.
            scale_world *= math.sqrt(target_p90_hectares / measured_p90_hectares)
        raggedness: float = paint_profile.measure_edge_raggedness_ratio(layers, names, playable)
        miss: float = abs(math.log(raggedness / profile.edge_raggedness_ratio))
        if miss < best_miss:
            best, best_miss = ComposedPaint(layers, rock_rules, amplitude, scale_world), miss
    assert best is not None, "EDGE_NOISE_AMPLITUDES must not be empty"
    if profile.border_distance_shares:
        blend_play_paint_over_edge(best.layers, paintable, playable, seed)
    return best


@dataclass(frozen=True)
class SessionPaint:
    """The session's paint measured as the reference's is."""
    profile: PaintProfile | None
    edge_contrast: float | None
    patch_tone_contrast: float | None
    round_patch_count: int
    max_reference_correlation: float
    context_correlations: dict[str, float]    # patch texture -> correlation with its learned context score
    substantial_material_slots: int = 0
    cliff_projection_agreement: float | None = None
    # texture -> (p50 hectares, p90 hectares, irregularity) over the ground the tool paints (measure_open_patch_shapes)
    open_patch_shapes: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    edge_seam_ratio: float | None = None        # paint_profile.measure_edge_seam_ratio; None without a border


def build_session_context(document: MapDocument) -> dict[str, np.ndarray]:
    """The session's binned context features before painting: routes are its stored road paint and painted trail web,
    water is ground under the rendered water table."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    playable: np.ndarray = census._build_rim_playable_mask(document)
    routes: np.ndarray = protected_road_mask(document) | reference.find_trail_web(document)
    level_world: float | None = reference.read_water_level_world(document)
    wet: np.ndarray = (heights_world < level_world) & playable if level_world is not None else np.zeros_like(playable)
    return paint_profile.bin_context(paint_profile.measure_context_features(heights_world, playable, routes, wet))


def measure_session_context_correlations(document: MapDocument, profile: PaintProfile, slots: dict[str, int],
                                         session_context: dict[str, np.ndarray],
                                         hold: np.ndarray) -> dict[str, float]:
    """Per painted patch slot, its correlation with its learned context score over the open playable ground the larger
    slots leave, as paint_profile.learn_slot_context measures the reference's. Held ground is left out: a road
    painted in a patch texture is the route layer's, not a patch."""
    playable: np.ndarray = census._build_rim_playable_mask(document)
    patches: list[str] = _order_patch_textures(profile, slots)
    canonical: np.ndarray = sites.canonical_texture_layers(document.layers, tuple(document.layer_names or ()))
    ground: np.ndarray = playable & ~hold & np.isin(canonical,
                                            [slots[texture] for texture in (profile.base_slot, *patches)])
    correlations: dict[str, float] = {}
    for texture in patches:
        held: np.ndarray = ground & (canonical == slots[texture])
        log_ratios: dict[str, tuple[float, ...]] = paint_profile.read_slot_log_ratios(profile, texture)
        if log_ratios:
            correlations[texture] = round(paint_profile.measure_context_correlation(
                held, paint_profile.score_context(session_context, log_ratios), ground), 4)
        ground = ground & ~held
    return correlations


def read_session_facings(document: MapDocument, learned: LearnedPaint) -> dict[int, paint_profile.Facing]:
    """The session's slots holding one of the reference's facing materials (a base material or a facing copy), with
    that material's facing."""
    facings: dict[int, paint_profile.Facing] = {}
    for texture, facing in learned.base_facings.items():
        facings.update(dict.fromkeys(find_material_slots(document, texture, learned.slot_materials[texture]), facing))
    for variant in learned.material_variants:
        if variant.facing is not None:
            facings.update(dict.fromkeys(find_material_slots(document, variant.texture, variant.material_fields),
                                         variant.facing))
    return facings


def measure_open_patch_shapes(document: MapDocument, hold: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Per texture, its patch shape over the playable ground outside hold: held road, ford, channel and plate paint
    is another layer's strip or pad, not a patch (the 15 ha W_Sand_Smth00 ford and plate paint and the
    W_TatRockChannel canyon bed failed the patch gates)."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    canonical: np.ndarray = sites.canonical_texture_layers(document.layers, names)
    open_ground: np.ndarray = census._build_rim_playable_mask(document) & ~hold
    shapes: dict[str, tuple[float, float, float]] = {}
    for slot in np.unique(canonical[open_ground]):
        if not names[slot]:
            continue
        shape: paint_profile.PatchShape = paint_profile.measure_patch_shape((canonical == slot) & open_ground)
        shapes[names[slot]] = (shape.p50_hectares, shape.p90_hectares, shape.irregularity_ratio)
    return shapes


def measure_session_paint(context: AgentContext, learned: LearnedPaint, slots: dict[str, int],
                          session_context: dict[str, np.ndarray], hold: np.ndarray) -> SessionPaint:
    document: MapDocument = context.document
    stock: headless.Game = reference.stock_context(context.game)
    profile: PaintProfile | None = census.measure_paint_layer(document, stock.data, context.provider)
    playable: np.ndarray = census._build_rim_playable_mask(document)
    names: tuple[str, ...] = tuple(document.layer_names or ())
    luminance: np.ndarray = paint_profile.read_slot_luminance(document, stock.data)
    filled: np.ndarray = np.nan_to_num(luminance, nan=float(np.nanmean(luminance)))
    correlation: float = relief_profile.measure_max_reference_correlation(
        filled[np.clip(document.layers, 0, len(names) - 1)], playable, learned.reference_luminance,
        learned.reference_region)
    counts: np.ndarray = np.bincount(document.layers[playable], minlength=len(names))
    substantial: int = int(np.count_nonzero(counts / max(1, int(playable.sum())) >= paint_profile.SLOT_MIN_SHARE_RATIO))
    cliff_agreement: float | None = (_measure_cliff_agreement(document, read_session_facings(document, learned),
                                                              playable) if learned.base_facings else None)
    return SessionPaint(profile, census.measure_texture_edge_contrast(document, stock.data),
                        census.measure_patch_tone_contrast(document, stock.data),
                        paint_profile.count_round_patches(document.layers, names, playable, learned.profile.base_slot),
                        correlation,
                        measure_session_context_correlations(document, learned.profile, slots, session_context,
                                                             hold), substantial, cliff_agreement,
                        measure_open_patch_shapes(document, hold),
                        paint_profile.measure_edge_seam_ratio(document.layers, playable))


def shows_base_texture(learned: LearnedPaint, texture: str) -> bool:
    """Whether texture is the base ground's image under another slot name with the same tint (Endor's w_grndmoss00,
    its W_GrndMoss00.tga copy for another surface type): invisible in a render, so its patches are not judged."""
    base: str = learned.profile.base_slot
    is_same_image: bool = PurePath(texture).stem.casefold() == PurePath(base).stem.casefold()
    is_same_tint: bool = learned.slot_materials[texture].get(TINT_FIELD) == learned.slot_materials[base].get(TINT_FIELD)
    return is_same_image and is_same_tint


def _judge_gates(session: SessionPaint, learned: LearnedPaint, novelty: novelty_calibration.NoveltyReading,
                 route_textures: frozenset[str] = frozenset(),
                 zone_textures: frozenset[str] = frozenset()) -> list[PaintGate]:
    """Each gate: metric, value, the limit against the reference, and whether it passed. route_textures are patch
    textures left unpainted because the session's routes carry them (drop_road_patch_textures): their paint is the
    route layer's, so their patch shapes are not judged. zone_textures are painted in the zone region, so their
    patch shapes and context are not judged either; judge_zone_gates judges the zone whole."""
    gates: list[PaintGate] = []
    if session.edge_contrast is not None and learned.reference_edge_contrast is not None:
        floor: float = learned.reference_edge_contrast * census.TEXTURE_EDGE_CONTRAST_MIN_REFERENCE_RATIO
        ceiling: float = learned.reference_edge_contrast * MAX_EDGE_CONTRAST_REFERENCE_RATIO
        gates.append({"metric": "texture_edge_contrast", "value": round(session.edge_contrast, 4),
                      "reference": round(learned.reference_edge_contrast, 4), "minimum": round(floor, 4),
                      "maximum": round(ceiling, 4), "passed": floor <= session.edge_contrast <= ceiling})
    if session.profile is not None:
        reference_raggedness: float = learned.profile.edge_raggedness_ratio
        floor = reference_raggedness * MIN_EDGE_RAGGEDNESS_REFERENCE_RATIO
        # A reference under the absolute floor (Bespin's built tiles, 1.03) is judged by its own ratio alone.
        if reference_raggedness >= MIN_EDGE_RAGGEDNESS_RATIO:
            floor = max(floor, MIN_EDGE_RAGGEDNESS_RATIO)
        gates.append({"metric": "edge_raggedness_ratio", "value": session.profile.edge_raggedness_ratio,
                      "reference": learned.profile.edge_raggedness_ratio, "minimum": round(floor, 3),
                      "passed": session.profile.edge_raggedness_ratio >= floor})
        patch_textures: set[str] = set(_textures_with_role(learned.profile, paint_profile.CARRIER_PATCH))
        for texture, middle, high, shape in learned.profile.slot_patch_shapes:
            is_judged: bool = (texture in patch_textures and texture not in route_textures | zone_textures
                               and not shows_base_texture(learned, texture))
            if not is_judged:
                continue
            measured: tuple[float, float, float] = session.open_patch_shapes.get(texture, (0.0, 0.0, 0.0))
            for metric, value, target in zip(("patch_p50_hectares", "patch_p90_hectares", "patch_irregularity"),
                                              measured, (middle, high, shape)):
                minimum: float = target / PATCH_SHAPE_REFERENCE_LIMIT_RATIO
                maximum: float = target * PATCH_SHAPE_REFERENCE_LIMIT_RATIO
                gates.append({"metric": f"{metric} {texture}", "value": round(value, 4), "reference": target,
                              "minimum": minimum, "maximum": maximum, "passed": minimum <= value <= maximum})
        maximum_periodicity: float = learned.profile.patch_periodicity_ratio + PERIODICITY_REFERENCE_MARGIN_RATIO
        gates.append({"metric": "patch_periodicity_ratio", "value": session.profile.patch_periodicity_ratio,
                      "reference": learned.profile.patch_periodicity_ratio, "maximum": maximum_periodicity,
                      "passed": session.profile.patch_periodicity_ratio <= maximum_periodicity})
        expected: set[str] = {name for name, _share in learned.profile.slot_shares}
        active: set[str] = {name for name, _share in session.profile.slot_shares}
        gates.append({"metric": "substantial_reference_slots", "value": len(expected & active),
                      "reference": len(expected), "minimum": len(expected),
                      "passed": expected <= active})
        material_count: int = len(expected) + len(learned.material_variants)
        gates.append({"metric": "substantial_material_slots", "value": session.substantial_material_slots,
                      "reference": material_count, "minimum": material_count,
                      "passed": session.substantial_material_slots >= material_count})
    reference_agreement: float | None = learned.reference_cliff_projection_agreement
    if reference_agreement is not None and session.cliff_projection_agreement is not None:
        minimum_agreement: float = round(reference_agreement * CLIFF_AGREEMENT_MIN_REFERENCE_RATIO, 4)
        gates.append({"metric": "cliff_projection_agreement", "value": session.cliff_projection_agreement,
                      "reference": reference_agreement, "minimum": minimum_agreement,
                      "passed": session.cliff_projection_agreement >= minimum_agreement})
    if session.edge_seam_ratio is not None:
        gates.append({"metric": "edge_seam_ratio", "value": round(session.edge_seam_ratio, 3),
                      "maximum": MAX_EDGE_SEAM_RATIO, "passed": session.edge_seam_ratio <= MAX_EDGE_SEAM_RATIO})
    gates.append({"metric": "round_patch_count", "value": session.round_patch_count, "maximum": MAX_ROUND_PATCHES,
                  "passed": session.round_patch_count <= MAX_ROUND_PATCHES})
    gates.append({"metric": "max_reference_correlation", "value": novelty["max_reference_correlation"],
                  "maximum": novelty["novelty_warning_correlation"],
                  "passed": not novelty_calibration.is_novelty_exceeded(novelty)})
    low_ratio, high_ratio = CONTEXT_CORRELATION_BAND_RATIOS
    for texture, reference_correlation in learned.profile.slot_context_correlations:
        value: float | None = session.context_correlations.get(texture)
        if value is None or reference_correlation < CONTEXT_MIN_JUDGED_CORRELATION or texture in zone_textures:
            continue
        minimum: float = round(reference_correlation * low_ratio, 4)
        maximum: float = round(reference_correlation * high_ratio, 4)
        gates.append({"metric": f"context_correlation {texture}", "value": value, "reference": reference_correlation,
                      "minimum": minimum, "maximum": maximum, "passed": minimum <= value <= maximum})
    return gates


def read_miss_side(gate: PaintGate) -> int:
    """-1 when the gate's value is under its minimum, 1 when over its maximum, 0 when it passed."""
    if gate["passed"]:
        return 0
    return -1 if "minimum" in gate and gate["value"] < gate["minimum"] else 1


def describe_gate_failures(gates: list[PaintGate], previous_misses: dict[str, int]) -> list[str]:
    """A warning per failed gate; one missed the same way by the previous run on this map is named seed-independent,
    since an earlier run three reruns with fresh seeds missed the same two patch gates the same way."""
    warnings: list[str] = []
    for gate in gates:
        if gate["passed"]:
            continue
        warning: str = (f"Gate {gate['metric']} failed: {gate['value']} against limits "
                        f"{gate.get('minimum', '-')} to {gate.get('maximum', '-')}")
        if previous_misses.get(gate["metric"]) == read_miss_side(gate):
            warning += "; it missed the same way on the previous run, so it is seed-independent: do not rerun"
        warnings.append(warning)
    return warnings


def measure_carrier_contrast(edge_contrast: float | None, profile: PaintProfile | None) -> dict[str, float]:
    """Per carrier, the edge contrast it holds in absolute terms: its share times the map's texture_edge_contrast."""
    if edge_contrast is None or profile is None:
        return {}
    return {carrier: round(share * edge_contrast, 5) for carrier, share in profile.edge_carrier_shares.items()}


def warn_missing_carriers(session: SessionPaint, learned: LearnedPaint, slots: dict[str, int]) -> list[str]:
    """A warning per major reference carrier, painted by another layer, that holds under MISSING_CARRIER_RATIO of the
    reference's edge contrast on the session; it names the layer's tool and the reference's slots for it."""
    session_contrast: dict[str, float] = measure_carrier_contrast(session.edge_contrast, session.profile)
    reference_contrast: dict[str, float] = measure_carrier_contrast(learned.reference_edge_contrast, learned.profile)
    warnings: list[str] = []
    for carrier, tool in CARRIER_LAYER_TOOLS.items():
        reference_share: float = learned.profile.edge_carrier_shares.get(carrier, 0.0)
        reference_value: float = reference_contrast.get(carrier, 0.0)
        is_missing: bool = (reference_share >= MAJOR_CARRIER_MIN_SHARE_RATIO
                            and session_contrast.get(carrier, 0.0) < MISSING_CARRIER_RATIO * reference_value)
        if not is_missing:
            continue
        carrier_slots: str = ", ".join(f"{texture} (slot {slots[texture]}, share {_share_of(learned.profile, texture):.0%})"
                                       for texture in _textures_with_role(learned.profile, carrier) if texture in slots)
        warnings.append(f"The reference's {carrier} paint holds {reference_value:.4f} of edge contrast "
                        f"({reference_share:.0%} of it) and this map's {session_contrast.get(carrier, 0.0):.4f}; the "
                        f"{carrier} layer must close this gap with {tool}, using the reference's {carrier} slots "
                        f"{carrier_slots}, not with more patches.")
    return warnings


def _summarize_profile(profile: PaintProfile) -> dict[str, object]:
    return {"base_slot": profile.base_slot, "trail_slot": profile.trail_slot, "plate_slot": profile.plate_slot,
            "slot_shares": dict(profile.slot_shares), "slot_luminance": dict(profile.slot_luminance),
            "slot_carriers": dict(profile.slot_carriers),
            "slot_slope_bands": {name: [low, high] for name, low, high in profile.slot_slope_bands},
            "edge_carrier_shares": profile.edge_carrier_shares, "patch_area_hectares": list(profile.patch_area_hectares),
            "edge_raggedness_ratio": profile.edge_raggedness_ratio,
            "slot_patch_shapes": {name: [middle, high, shape]
                                  for name, middle, high, shape in profile.slot_patch_shapes},
            "patch_periodicity_ratio": profile.patch_periodicity_ratio,
            "slot_boundary_densities": dict(profile.slot_boundary_densities)}


def choose_majority_neighbour(layers: np.ndarray, hold: np.ndarray, row: int, column: int) -> int | None:
    """The slot most of the vertex's unheld four-neighbours hold (the first listed on a tie); None when all are held
    or off the grid. Held neighbours (trails, plates, shores) never spread into it."""
    neighbour_slots: list[int] = []
    for row_step, column_step in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        neighbour_row: int = row + row_step
        neighbour_column: int = column + column_step
        is_inside: bool = 0 <= neighbour_row < layers.shape[0] and 0 <= neighbour_column < layers.shape[1]
        if is_inside and not hold[neighbour_row, neighbour_column]:
            neighbour_slots.append(int(layers[neighbour_row, neighbour_column]))
    if not neighbour_slots:
        return None
    return Counter(neighbour_slots).most_common(1)[0][0]


def fill_base_specks(layers: np.ndarray, names: tuple[str, ...], hold: np.ndarray, speck_ground: np.ndarray,
                     profile: PaintProfile, slots: dict[str, int], seed: int) -> int:
    """Repaint isolated base vertices on unheld speck_ground (paint_profile.find_speck_ground) to their majority
    unheld neighbour until the base holds the reference's specks per 1000 (slot_speck_rates); mutates layers and
    returns the vertices filled. The patch trials' edge jitter pins base holes into every patch and rock body alike
   ; only base vertices change. A profile measured before speck rates
    is left as painted. Isolation is judged by texture (paint_profile.merge_texture_stems), as the rate was learned."""
    rates: dict[str, float] = dict(profile.slot_speck_rates)
    if profile.base_slot not in rates:
        return 0
    merged: np.ndarray = paint_profile.merge_texture_stems(layers, names)
    base_texture_slot: int = int(paint_profile.merge_texture_stems(np.array(slots[profile.base_slot]), names))
    base_specks: np.ndarray = (paint_profile.find_isolated_vertices(merged) & speck_ground
                               & (merged == base_texture_slot))
    budget: int = round(rates[profile.base_slot] * np.count_nonzero(speck_ground)
                        / paint_profile.SPECKS_PER_VERTICES_UNIT)
    excess: int = int(np.count_nonzero(base_specks)) - budget
    fillable: np.ndarray = np.argwhere(base_specks & ~hold)
    if excess <= 0 or not fillable.size:
        return 0
    order: np.ndarray = seeded.rng_for_stream(seed, SPECK_FILL_SEED_OFFSET, "paint_from_reference:specks").permutation(
        len(fillable))
    filled: int = 0
    for row, column in fillable[order]:
        if filled == excess:
            break
        neighbour_slot: int | None = choose_majority_neighbour(layers, hold, int(row), int(column))
        if neighbour_slot is None:
            continue
        layers[row, column] = neighbour_slot
        filled += 1
    return filled


@dataclass(frozen=True)
class ZonePaint:
    """The session's ground-zone paint, measured as the reference's is (PaintProfile.zone_*)."""
    textures: tuple[str, ...]
    half_map_ratio: float
    largest_piece_hectares: float


def measure_session_zone(document: MapDocument, profile: PaintProfile, slots: dict[str, int]) -> ZonePaint | None:
    """The session's paint in the reference's zone textures; None when the reference paints no zone."""
    if not profile.zone_textures:
        return None
    playable: np.ndarray = census._build_rim_playable_mask(document)
    zone_paint: np.ndarray = np.isin(document.layers, [slots[texture] for texture in profile.zone_textures
                                                       if texture in slots]) & playable
    return ZonePaint(profile.zone_textures, paint_profile.measure_half_map_ratio(zone_paint, playable),
                     paint_profile.measure_largest_opened_piece_hectares(zone_paint))


def judge_zone_gates(zone: ZonePaint, profile: PaintProfile) -> list[PaintGate]:
    """The zone's own gates (ZONE_MIN_HALF_MAP_RATIO, ZONE_PIECE_REFERENCE_BAND_RATIOS), standing in for its
    textures' context and patch-size gates."""
    replaced: list[str] = list(zone.textures)
    minimum_ratio: float = min(ZONE_MIN_HALF_MAP_RATIO, profile.zone_half_map_ratio)
    low_ratio, high_ratio = ZONE_PIECE_REFERENCE_BAND_RATIOS
    minimum_hectares: float = round(profile.zone_largest_piece_hectares * low_ratio, 1)
    maximum_hectares: float = round(profile.zone_largest_piece_hectares * high_ratio, 1)
    return [{"metric": "zone_half_map_ratio", "value": round(zone.half_map_ratio, 3),
             "reference": profile.zone_half_map_ratio, "minimum": minimum_ratio,
             "passed": zone.half_map_ratio >= minimum_ratio, "replaces_texture_gates": replaced},
            {"metric": "zone_largest_piece_hectares", "value": round(zone.largest_piece_hectares, 1),
             "reference": profile.zone_largest_piece_hectares, "minimum": minimum_hectares,
             "maximum": maximum_hectares,
             "passed": minimum_hectares <= zone.largest_piece_hectares <= maximum_hectares,
             "replaces_texture_gates": replaced}]


def describe_ground_zone(zone: ZonePaint | None, profile: PaintProfile) -> dict[str, object] | None:
    """The session's ground-zone paint against the reference's; None when the reference paints no zone."""
    if zone is None:
        return None
    return {"textures": list(zone.textures),
            "half_map_ratio": {"session": round(zone.half_map_ratio, 3), "reference": profile.zone_half_map_ratio},
            "largest_piece_hectares": {"session": round(zone.largest_piece_hectares, 1),
                                       "reference": profile.zone_largest_piece_hectares}}


def paint_from_reference(context: AgentContext, arguments: PaintFromReferenceArguments) -> ToolResult:
    """Repaint every unheld vertex from the learned paint profile; one undo entry."""
    document: MapDocument = _land_document(context)
    seed: int = int(arguments.get("seed", DEFAULT_SEED))
    learned: LearnedPaint | None = read_learned_paint(context, arguments)
    if learned is None:
        return ToolResult("No paint profile to learn from: no shipped land skirmish map reads (configure the game)",
                          {"changed": False, "profile_source": layer_profiles.SOURCE_NONE})
    profile: PaintProfile = learned.profile
    slots: dict[str, int]
    unplaced: list[str]
    slots, unplaced = plan_slot_loads(document, profile)
    if profile.base_slot not in slots:
        raise AgentToolError(f"No free texture slot for the base ground {profile.base_slot}; free one first")
    # The session paints with the generated facing set, if any; the gates stay the reference's own.
    painting: LearnedPaint = add_generated_facing_set(document, learned, slots)
    # Only a bent reference's relief (Hoth) draws ridges the steepest-first rock fill leaves bare; Tatooine's, Endor's
    # and Dantooine's paint stays as it was. Read before the agent step,
    # which a reference map cannot be opened inside.
    is_bent_reference: bool = relief_generator.is_bent_relief(read_learned_relief(context, arguments).profile)
    with document.agent_step(f"Agent: {PAINT_TITLE}"):
        loaded: list[str] = load_slot_materials(document, painting, slots)
        session_context: dict[str, np.ndarray] = build_session_context(document)
        hold: np.ndarray = build_paint_hold(document)
        painted_slots: dict[str, int] = drop_road_patch_textures(profile, slots, list_road_paint_slots(document))
        composed: ComposedPaint = compose_paint(document, profile, painted_slots, hold, session_context, seed,
                                                is_bent_reference)
        speck_ground: np.ndarray = paint_profile.find_speck_ground(census._build_rim_playable_mask(document),
                                                                   reference.find_trail_web(document),
                                                                   slope_rule.slope_plane(document.heights))
        specks_filled: int = fill_base_specks(composed.layers, tuple(document.layer_names or ()), hold, speck_ground,
                                              profile, painted_slots, seed)
        variants: list[MaterialVariantReport] = apply_material_variants(document, composed.layers, hold, painting,
                                                                  painted_slots, seed)
        changed: int = document._apply_plane("layers", slice(0, document.height), slice(0, document.width),
                                             composed.layers, label=PAINT_TITLE)
        record_generated_paint(document, learned.source, label=PAINT_TITLE)
    session: SessionPaint = measure_session_paint(context, painting, painted_slots, session_context, hold)
    novelty: novelty_calibration.NoveltyReading = novelty_calibration.describe_novelty(
        session.max_reference_correlation, read_tone_null_correlation(context, learned))
    zone: ZonePaint | None = measure_session_zone(document, profile, painted_slots)
    zone_textures: frozenset[str] = frozenset(zone.textures) if zone is not None else frozenset()
    gates: list[PaintGate] = _judge_gates(session, learned, novelty, frozenset(slots) - frozenset(painted_slots),
                                          zone_textures)
    gates += judge_zone_gates(zone, profile) if zone is not None else []
    gates += judge_border_rock_share(document, profile)
    warnings: list[str] = warn_missing_carriers(session, learned, slots)
    warnings += describe_gate_failures(gates, _LAST_GATE_MISSES.get(document, {}))
    _LAST_GATE_MISSES[document] = {gate["metric"]: read_miss_side(gate) for gate in gates if not gate["passed"]}
    if unplaced:
        warnings.append(f"No free texture slot for {', '.join(unplaced)}; they were not painted")
    generated_copies: int = len(painting.material_variants) - len(learned.material_variants)
    # A generated set exists only for a reference without facing copies, so every laid facing copy is generated.
    laid_copies: int = sum("facing_degrees" in variant for variant in variants)
    if generated_copies and laid_copies < generated_copies:
        warnings.append(f"The generated facing set laid {laid_copies} of {generated_copies} copies: free texture "
                        "slots for the rest, or their cliff faces keep the base rock's projection")
    summary: str = (f"Painted {changed:,} vertices from {learned.source}: base {profile.base_slot}, "
                    f"{len(composed.rock_rules)} rock bands, "
                    f"{len(_textures_with_role(profile, paint_profile.CARRIER_PATCH))} patch grounds; "
                    f"{sum(bool(gate['passed']) for gate in gates)}/{len(gates)} gates pass")
    data: dict[str, object] = {
        "changed": changed or False, "profile_source": learned.source, "seed": seed,
        "base_specks_filled": specks_filled,
        "slots": slots, "slots_loaded": loaded, "material_variants": variants,
        "expected_material_variant_count": len(learned.material_variants), "rock_rules": list(composed.rock_rules),
        "generated_facing_set": ({texture: {"tilt_degrees": painting.slot_materials[texture][TILT_FIELD],
                                            "cliff_projection_agreement": session.cliff_projection_agreement}
                                  for texture in painting.base_facings} if generated_copies else None),
        "patch_scale_world": round(composed.patch_scale_world, 1) if composed.patch_scale_world is not None else None,
        "edge_noise_amplitude": composed.edge_noise_amplitude, "gates": gates,
        "texture_edge_contrast": {"session": session.edge_contrast, "reference": learned.reference_edge_contrast},
        "context_correlations": {"session": session.context_correlations,
                                 "reference": dict(profile.slot_context_correlations)},
        "patch_tone_contrast": {"session": session.patch_tone_contrast,
                                "reference": learned.reference_patch_tone_contrast},
        "edge_carrier_shares": {"session": session.profile.edge_carrier_shares if session.profile else None,
                                "reference": profile.edge_carrier_shares},
        "edge_carrier_contrast": {"session": measure_carrier_contrast(session.edge_contrast, session.profile),
                                  "reference": measure_carrier_contrast(learned.reference_edge_contrast, profile)},
        **novelty,
        "reference_profile": _summarize_profile(profile),
        "session_profile": _summarize_profile(session.profile) if session.profile else None,
        "missing_substantial_textures": sorted(set(dict(profile.slot_shares)) -
            set(dict(session.profile.slot_shares) if session.profile else {})),
        "ground_zone": describe_ground_zone(zone, profile)}
    if warnings:
        data["warnings"] = warnings
    return ToolResult(summary, data, warning=" ".join(warnings) or None)


def paint_cliff_facings(context: AgentContext, arguments: PaintCliffFacingsArguments) -> ToolResult:
    """Repaint every unheld cliff vertex, channel banks included, in the reference's rock facing set; one undo
    entry."""
    document: MapDocument = _land_document(context)
    learned: LearnedPaint | None = read_learned_paint(context, arguments)
    if learned is None:
        return ToolResult("No paint profile to learn from: no shipped land skirmish map reads (configure the game)",
                          {"changed": False, "profile_source": layer_profiles.SOURCE_NONE})
    slots: dict[str, int]
    slots, _unplaced = plan_slot_loads(document, learned.profile)
    painting: LearnedPaint = add_generated_facing_set(document, learned, slots)
    own_cliff_slot_textures: set[str]
    painting, own_cliff_slot_textures = add_cliff_mix_facing_sets(document, painting, slots)
    facing_textures: list[str] = [texture for texture in painting.base_facings if texture in slots]
    if not facing_textures:
        raise AgentToolError(f"{learned.source} has no rock facing set and none could be generated: it paints no "
                             "rock, this map has no ground steeper than "
                             f"{paint_profile.CLIFF_SLOPE_DEGREES:g} degrees, or no texture slot is free for its rock")
    # The rock with the steepest slope band is the one the reference lays on its cliffs.
    texture: str = max(facing_textures, key=lambda rock: _band_of(learned.profile, rock))
    with document.agent_step(f"Agent: {CLIFF_FACINGS_TITLE}"):
        layers: np.ndarray
        variants: list[MaterialVariantReport]
        layers, variants = lay_cliff_facings(document, painting, texture, slots, own_cliff_slot_textures)
        changed: int = document._apply_plane("layers", slice(0, document.height), slice(0, document.width), layers,
                                             label=CLIFF_FACINGS_TITLE)
    agreements: dict[str, float] = measure_cliff_region_agreements(document, read_session_facings(document, painting))
    gates: list[PaintGate] = judge_cliff_region_gates(agreements)
    warnings: list[str] = describe_gate_failures(gates, {})
    copies: int = sum(variant.texture == texture and variant.facing is not None
                      for variant in painting.material_variants)
    if len(variants) < copies:
        warnings.append(f"Laid {len(variants)} of {copies} facing copies of {texture}: free texture slots for the "
                        "rest, or their cliff faces keep the base rock's projection")
    summary: str = (f"Relaid {changed:,} cliff vertices in {texture} by facing from {learned.source}; "
                    f"{sum(gate['passed'] for gate in gates)}/{len(gates)} region gates pass")
    data: dict[str, object] = {
        "changed": changed or False, "profile_source": learned.source, "texture": texture, "slot": slots[texture],
        "material_variants": variants, "generated_facing_set": painting is not learned,
        "cliff_projection_agreement": agreements, "gates": gates}
    if warnings:
        data["warnings"] = warnings
    return ToolResult(summary, data, warning=" ".join(warnings) or None)


class PaintFromReferenceArguments(TypedDict, total=False):
    """The paint_from_reference tool's arguments (schema in register_paint_reference_tools): all optional."""
    reference_map: str
    family: Family
    seed: int


class PaintCliffFacingsArguments(TypedDict, total=False):
    """The paint_cliff_facings tool's arguments (schema in register_paint_reference_tools): all optional."""
    reference_map: str
    family: Family


def register_paint_reference_tools() -> None:
    reference_choice: dict[str, object] = {
        "reference_map": {"type": "string",
                          "description": "Shipped land map path or file name to learn from, e.g. _MP_LAND_ENDOR.TED."},
        "family": {"type": "string", "enum": list(landmarks.FAMILIES),
                   "description": "Learn from this planet family's median shipped map instead."}}
    register(ToolSpec("paint_from_reference", PAINT_TITLE,
        "Generate the ground paint layer in one step from the learned paint profile of the reference (by default the "
        "planet's nearest-size map in the document's role; else the median member of the planet family's maps, labelled a family "
        "gate). Loads the reference's ground textures into free slots, repaints the open ground with its base, "
        "paints its rock slots to the reference's rock share in each slope band (rock that held ground blocks moves "
        f"to gentler ground beside other rock; crisp {ROCK_BLEND_WORLD:g}-unit rims), the border from the reference "
        "border's own shares by distance from the play edge (the first band continuing the play area's paint), and "
        "its second grounds as soft-edged noise patches at the reference's patch "
        "size, share and edge raggedness: never hand discs. Stored roads and trails, recorded plates and pavement, "
        "locked slots and water with its shore are left alone. Reports texture_edge_contrast, patch_tone_contrast, "
        "the edge-carrier attribution (trail, rock, patch, shore, pavement) and edge raggedness against the "
        f"reference, round patches over {paint_profile.ROUND_PATCH_MIN_RADIUS_WORLD:g} radius, edge_seam_ratio "
        f"(paint changes on the play edge against just inside it, at most {MAX_EDGE_SEAM_RATIO:g}), and "
        "max_reference_correlation of the tone map (passing up to the best unrelated shipped map's correlation, "
        f"reference_null_correlation, plus {novelty_calibration.NOVELTY_NULL_MARGIN:g}), with a pass flag per gate. "
        "A reference carrier this tool does not paint (trails, shores) is named with the tool that does. Run it "
        "after relief, water and routes.", {
            "type": "object", "additionalProperties": False, "properties": {
                **reference_choice, "seed": {"type": "integer",
                                             "description": f"Patch and rim seed; default {DEFAULT_SEED}."}}},
        # Own transaction: learning opens shipped MapDocuments, which an agent step refuses; the tool's writes share
        # one agent step.
        True, paint_from_reference, transaction="own"))
    register(ToolSpec("paint_cliff_facings", CLIFF_FACINGS_TITLE,
        "Repaint only the cliffs: every vertex steeper than "
        f"{paint_profile.CLIFF_SLOPE_DEGREES:g} degrees, including river and canyon banks above the bed band that "
        "paint_from_reference leaves to the shore, takes the reference's rock as tilted copies each laid on the faces "
        "looking its way (a generated set of four when the reference has none), so cliff texture is not stretched. "
        "The bed band (water and stored corridor paint), shore paint on gentler ground, roads, plates, locked slots "
        "and protected ground are left alone. Reports cliff_projection_agreement per region (channel_banks within "
        f"{CHANNEL_BANK_REACH_WORLD:g} units of the bed, open_cliffs) with a gate at "
        f"{MIN_REGION_CLIFF_AGREEMENT_RATIO:g}, under every shipped map's own. Use it for a stretched cliff texture "
        "review defect instead of hand-painted polygons; run it after any carve or relief edit that follows "
        "paint_from_reference.", {
            "type": "object", "additionalProperties": False, "properties": reference_choice},
        True, paint_cliff_facings, transaction="own"))
