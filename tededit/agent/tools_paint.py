"""Qt-free agent painting and generated-plate protection; editor protection is unchanged.
Registration is explicit and presets only read the existing rule-set library."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import json
from typing import Any, cast

import numpy as np

from tededit import (
    balance,
    brushes,
    fields,
    generators,
    kernel,
    masking,
    paint_rules,
    paths,
    raster,
    seeded,
    shaping,
    slope_rule,
    symmetry_check,
    terrain_noise,
)
from tededit.agent.authoring import landmarks, paint_profile, sites
from tededit.document import MapDocument
from tededit.paint_rules import PaintRule
from tededit.progress import Cancelled, Progress
from . import reference
# Re-exported: tools_sites, tools_terrain, tools_water, tools_paint_reference and tests import these from here.
from .reference import BASE_PLATE_AREAS_KEY, ROUTE_CORE_SLOT_KEY, protected_plate_mask
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_chokes import LANE_CLASSES

POINT_COORDINATES = 2
MIN_POLYGON_CORNERS = 3
PAINT_WEIGHT_THRESHOLD_RATIO = 0.5
DEFAULT_SEED = 1
AUTO_PAINT_TITLE = "Auto-paint"
DEFAULT_BAND_JITTER_RATIO = 1.0
BAND_HEIGHT_JITTER_WORLD = 64.0
BAND_SLOPE_JITTER_DEGREES = 12.0
BAND_FEATURE_SCALE_WORLD = 400.0
BAND_SLOPE_SEED_OFFSET = 101
# Urban calibration contours measure 42 and 65 units; broad steep rock measures 81.
THIN_BAND_WIDTH_WORLD = 75.0
AREA_TO_HALF_PERIMETER_RATIO = 2.0
RGBA_CHANNELS = 4
MIN_MOTTLE_SLOTS = 2
MAX_MOTTLE_SLOTS = 3
# Shipped minor ground slots measure 120-240 world-unit patch diameters (quartiles over 23 land
# skirmish maps); these defaults give three-slot mottle patches near 280 with almost no lone vertices.
DEFAULT_MOTTLE_FINE_SCALE_WORLD = 80.0
DEFAULT_MOTTLE_COARSE_SCALE_WORLD = 280.0
DEFAULT_MOTTLE_STRENGTH_RATIO = 0.4
MIN_MOTTLE_SCALE_WORLD = 3 * shaping.CELL
MAX_MOTTLE_SCALE_WORLD = 4000.0
MOTTLE_SEED_OFFSET = 709
WALKABLE_APPEARANCE_MAX_SLOPE_DEGREES = 25.0
# blend 100 rock rules and mottle 0.5-0.7 over three near-identical slots turned an earlier run ground into
# one blurred tone; shipped natural maps paint rock and second grounds as hard-edged patches.
NATURAL_RULE_MAX_BLEND_WORLD = 40.0
# a slope_min 12 rock rule traced every fine crest of an earlier run desert relief. On 11 of the 17
# shipped natural maps with slope-driven rock, rock rises past half-way to its steep share only at 18-35 degrees;
# gentler shipped rock is hand-painted flat patches (W12-terrain calibration).
NATURAL_RULE_MIN_SLOPE_DEGREES = 18.0
MOTTLE_MAX_NATURAL_STRENGTH_RATIO = 0.4
# Height bands over ground this gentle follow the hill contours.
CONTOUR_BAND_MAX_SLOPE_MEDIAN_DEGREES = 8.0
MOTTLE_WARNED_ATTRIBUTE = "_agent_mottle_strength_warned"
# an earlier run mottle over W_GrndMoss00 and W_GrndMoss02 (tone step 0.017) was invisible; a mottle slot
# must differ from the first slot's luminance (paint_profile.read_slot_luminance, 0-1) by at least this.
MIN_MOTTLE_TONE_STEP = 0.04
# after paint_from_reference the agent repainted four border strips to ground and
# then 15.8 % of the playable area to base moss at opacity 0.35; base rose from 27 % to 38 % (Endor 21.6 %) and the
# border rock fell from 85 % to 40 %. Once the generator has painted, a partial-opacity or slope/height-rule pass may
# change at most this share of the playable area's vertex count.
MAX_OVERPAINT_PLAYABLE_SHARE_RATIO = 0.02
# Sidecar key paint_from_reference sets (to its profile source) when it paints; undo of that step clears it.
GENERATED_PAINT_KEY = "generated_paint_source"
# The border_rock_share gate passes within this share (0-1) either side of the reference border's rock share.
BORDER_ROCK_SHARE_TOLERANCE_RATIO = 0.15
INCLUDE_PROTECTED_SCHEMA: dict[str, object] = {
    "type": "boolean", "description": "Paint recorded base plates, district pavement and stored road paint too; "
                                      "default false. Editor protection still applies."}


def protected_road_mask(document: MapDocument) -> np.ndarray:
    """Vertices of every stored textured corridor (roads, trails, river and ford beds) still holding its slot.

    a 17-trail apply_layout mesh almost vanished under later auto_paint and mottle. Only the painted
    band is held, and only where the road slot (or the recorded trail core slot) survives, so ground beside a road
    stays paintable."""
    protected: np.ndarray = np.zeros(document.layers.shape, dtype=bool)
    core_slot: str | None = dict(document.sidecar.extra).get(ROUTE_CORE_SLOT_KEY)
    core_slots: list[int] = [int(core_slot)] if core_slot is not None else []
    for path in document.sidecar.paths:
        recipe: paths.Recipe = path.recipe
        is_painted_corridor: bool = recipe.kind == "Corridor" and bool(recipe.texture) and recipe.texture_slot is not None
        if not is_painted_corridor:
            continue
        # The widest the corridor rule ever paints: edge roughness and width variation both widen the band.
        reach_world: float = (recipe.texture_width * paths.DIAMETER_TO_RADIUS_RATIO
                              * (1 + getattr(recipe, "edge_roughness", 0.0))
                              * (1 + getattr(recipe, "width_variation", 0.0)))
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = paths.curve_of(path.points)
        field: paths.PathField | None = paths.path_field(curve, arc, protected.shape, reach_world)
        if field is None:
            continue  # A stored path wholly off the map paints nothing to hold.
        holds_slot: np.ndarray = np.isin(document.layers[field.rows, field.cols], [recipe.texture_slot, *core_slots])
        protected[field.rows, field.cols] |= field.inside & holds_slot
    return protected


def list_road_paint_slots(document: MapDocument) -> set[int]:
    """The slots the stored textured corridors (roads, trails, river and ford beds) paint, and the recorded trail core
    slot: the ground carriers of this session's routes, whatever role their textures play on a reference."""
    core_slot: str | None = dict(document.sidecar.extra).get(ROUTE_CORE_SLOT_KEY)
    slots: set[int] = {int(core_slot)} if core_slot is not None else set()
    for path in document.sidecar.paths:
        recipe: paths.Recipe = path.recipe
        if recipe.kind == "Corridor" and recipe.texture and recipe.texture_slot is not None:
            slots.add(recipe.texture_slot)
    return slots


def record_route_core_slot(document: MapDocument, slot: int) -> None:
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[ROUTE_CORE_SLOT_KEY] = str(slot)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Apply layout")


def record_carved_trail_slot(document: MapDocument, slot: int, *, label: str) -> None:
    # Joins the carve's agent step, so undo forgets the slot with the trails it painted.
    extra: dict[str, str] = dict(document.sidecar.extra)
    slots: list[int] = json.loads(extra.get(reference.CARVED_TRAIL_SLOTS_KEY, "[]"))
    if slot in slots:
        return
    extra[reference.CARVED_TRAIL_SLOTS_KEY] = json.dumps(sorted([*slots, slot]))
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label=label)


def record_generated_paint(document: MapDocument, source: str, *, label: str) -> None:
    # Joins paint_from_reference's agent step, so undoing the generator also lifts the overpaint limit.
    extra: dict[str, str] = dict(document.sidecar.extra)
    # Sidecar extra values are JSON text: the sidecar file writes each one parsed.
    source_json: str = json.dumps(source)
    if extra.get(GENERATED_PAINT_KEY) == source_json:
        return
    extra[GENERATED_PAINT_KEY] = source_json
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label=label)


def has_generated_paint(document: MapDocument) -> bool:
    return GENERATED_PAINT_KEY in dict(document.sidecar.extra)


def measure_playable_share(document: MapDocument, vertex_count: int) -> float:
    """vertex_count as a share of the playable area's vertex count. Callers count changed border vertices too: the
    generator paints the border, so a border strip is as much a second pass as an interior one."""
    from . import census

    return vertex_count / max(1, int(np.count_nonzero(census._build_rim_playable_mask(document))))


def refuse_wide_overpaint(document: MapDocument, playable_share_changed: float, tool: str) -> None:
    """Raise when paint_from_reference has painted this map and a partial-opacity or rule-driven pass would change
    more than MAX_OVERPAINT_PLAYABLE_SHARE_RATIO of the playable area."""
    if not has_generated_paint(document) or playable_share_changed <= MAX_OVERPAINT_PLAYABLE_SHARE_RATIO:
        return
    raise AgentToolError(
        f"{tool} would change {playable_share_changed:.1%} of the playable area's vertex count (border included) "
        f"after paint_from_reference; a partial-opacity or slope/height-rule pass may change at most "
        f"{MAX_OVERPAINT_PLAYABLE_SHARE_RATIO:.0%} (MAX_OVERPAINT_PLAYABLE_SHARE_RATIO). paint_from_reference owns the "
        "whole paint layer, border included: repair small local areas only, and report a wrong texture balance as a "
        "profile defect instead of painting a second pass.")


def judge_border_rock_share(document: MapDocument, profile: paint_profile.PaintProfile) -> list[dict[str, object]]:
    """The border_rock_share gate for paint_from_reference's report: the share of the border (outside the playable
    area) painted in the profile's rock textures, against the reference border's rock share per distance band
    (border_distance_shares) weighted by this border's own band sizes. Empty for a profile without distance shares or
    a map without a border."""
    from . import census

    playable: np.ndarray = census._build_rim_playable_mask(document)
    border: np.ndarray = ~playable
    if not profile.border_distance_shares or not border.any():
        return []
    rocks: set[str] = {texture.casefold() for texture, carrier in profile.slot_carriers
                       if carrier == paint_profile.CARRIER_ROCK}
    band_rock_shares: np.ndarray = np.zeros(len(paint_profile.list_border_distance_bands()))
    for texture, low_world, _high_world, share in profile.border_distance_shares:
        if texture.casefold() in rocks:
            band_rock_shares[paint_profile.BORDER_DISTANCE_BAND_EDGES_WORLD.index(low_world)] += share
    bands: np.ndarray = paint_profile.find_border_distance_bands(paint_profile.measure_border_distance_world(playable))
    reference_share: float = float(band_rock_shares[bands[border]].mean())
    rock_slots: list[int] = [slot for slot, name in enumerate(document.layer_names or ()) if name.casefold() in rocks]
    value: float = float(np.isin(document.layers[border], rock_slots).mean())
    minimum: float = round(reference_share - BORDER_ROCK_SHARE_TOLERANCE_RATIO, 4)
    maximum: float = round(reference_share + BORDER_ROCK_SHARE_TOLERANCE_RATIO, 4)
    return [{"metric": "border_rock_share", "value": round(value, 4), "reference": round(reference_share, 4),
             "minimum": minimum, "maximum": maximum, "passed": minimum <= value <= maximum}]


def record_base_plate_area(document: MapDocument, polygon: tuple[tuple[float, float], ...], *,
                             material: tuple[str, sites.PlateMaterial] | None = None) -> None:
    # Sidecar writes join the same agent step as the paint, including live sessions and undo/redo.
    extra: dict[str, str] = dict(document.sidecar.extra)
    polygons: list[list[list[float]]] = json.loads(extra.get(BASE_PLATE_AREAS_KEY, "[]"))
    area: list[list[float]] = [list(point) for point in polygon]
    if area in polygons and material is None:
        return
    if area not in polygons:
        polygons.append(area)
    extra[BASE_PLATE_AREAS_KEY] = json.dumps(polygons)
    if material is not None:
        materials: dict[str, object] = json.loads(extra.get(sites.PLATE_MATERIALS_KEY, "{}"))
        materials[material[0]] = asdict(material[1])
        extra[sites.PLATE_MATERIALS_KEY] = json.dumps(materials, sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Base plate protection")


@dataclass(frozen=True)
class MottleSpec:
    slots: tuple[int, ...]
    fine_scale_world: float
    coarse_scale_world: float
    strength_ratio: float


@dataclass(frozen=True, eq=False)
class BandPaintPreview(generators.PaintPreview):
    widths_world: tuple[float | None, ...]
    textures: tuple[str, ...]
    mottled: int
    protected_vertices_skipped: int
    # The share of protected_vertices_skipped that lay on stored road paint.
    protected_road_vertices_skipped: int = 0
    natural_ground_warnings: tuple[str, ...] = ()
    # Commit marks the document so the strong-mottle warning is given once per session.
    has_strong_mottle_warning: bool = False


def choose_mottle_slots(family: np.ndarray, mottle: MottleSpec, seed: int) -> np.ndarray:
    """A mottle slot per vertex, meaningful where ``family`` is True: the first slot
    keeps ``1 - strength`` of the family and later slots split the rest in soft patches."""
    secondary_count: int = len(mottle.slots) - 1
    chosen: np.ndarray = np.full(family.shape, mottle.slots[0], dtype=np.uint8)
    remaining: np.ndarray = family.copy()
    wanted: int = round(np.count_nonzero(family) * mottle.strength_ratio / secondary_count)
    for index, slot in enumerate(mottle.slots[1:]):
        if wanted == 0 or not remaining.any():
            break
        # Independent fields avoid nested contour rings from dividing one draw into several bands.
        draws: np.ndarray = paint_profile.draw_patch_noise(remaining, seed + MOTTLE_SEED_OFFSET * (index + 1),
            fine_scale_world=mottle.fine_scale_world, coarse_scale_world=mottle.coarse_scale_world)
        selected: np.ndarray = remaining & (draws < min(1.0, wanted / np.count_nonzero(remaining)))
        chosen[selected] = slot
        remaining &= ~selected
    return chosen


def measure_band_width_world(region: np.ndarray) -> float | None:
    area_vertices: int = int(np.count_nonzero(region))
    if not area_vertices:
        return None
    padded: np.ndarray = np.pad(region, 1)
    perimeter_edges: int = int(np.count_nonzero(padded[1:] != padded[:-1])
                               + np.count_nonzero(padded[:, 1:] != padded[:, :-1]))
    # 2A/P approaches the cross-section width of a long strip; include map edges.
    return AREA_TO_HALF_PERIMETER_RATIO * area_vertices * shaping.CELL / perimeter_edges


# A jittered fork of paint_rules.plan and generators.paint_job; keep its rule loop in step with plan.
def _paint_bands(snapshot: generators.Snapshot, inputs: generators.JobInputs,
                 jitter_ratio: float, mottle: MottleSpec | None,
                 protected: np.ndarray | None = None, protected_roads: np.ndarray | None = None) -> BandPaintPreview:
    """``protected`` vertices are never painted; ``protected_roads`` (part of it) only splits the skipped count."""
    rules: tuple[PaintRule, ...]
    seed: int
    rules, seed = inputs.params
    if snapshot.layers is None:
        raise ValueError("This map has no texture layers")
    slots: tuple[int, ...] = paint_rules.resolve(rules, snapshot.layer_names, snapshot.locked_slots)
    slots_of_name: dict[str, frozenset[int]] = paint_rules.slots_by_name(snapshot.layer_names)
    editable: np.ndarray = generators.editable_mask(snapshot, inputs.polygon, inputs.filters)
    editable &= ~np.isin(snapshot.layers, tuple(snapshot.locked_slots))
    protected = np.zeros_like(editable) if protected is None else protected
    skipped: np.ndarray = np.zeros_like(editable)
    world: np.ndarray = snapshot.heights.astype(np.float64) * snapshot.height_scale
    slope: np.ndarray = slope_rule.slope_plane(snapshot.heights)
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(world.shape, dtype=np.float64) * shaping.CELL / BAND_FEATURE_SCALE_WORLD
    layers: np.ndarray = snapshot.layers.copy()
    owner: np.ndarray = np.full(world.shape, -1, dtype=np.int64)
    region_owner: np.ndarray = owner.copy()
    progress: Progress = Progress(len(rules))
    for index, rule in enumerate(rules):
        progress.step()
        # Translate both ends together so jitter cannot invert a narrow range.
        height_offset: np.ndarray = jitter_ratio * BAND_HEIGHT_JITTER_WORLD * terrain_noise.value_noise(
            grid_x, grid_y, seed + index)
        slope_offset: np.ndarray = jitter_ratio * BAND_SLOPE_JITTER_DEGREES * terrain_noise.value_noise(
            grid_x, grid_y, seed + index + BAND_SLOPE_SEED_OFFSET)
        jittered_slope: np.ndarray = np.clip(slope - slope_offset, 0, paint_rules.MAX_SLOPE)
        hard: np.ndarray = paint_rules.match(rule, world - height_offset, jittered_slope,
            snapshot.passability, snapshot.layers, slots_of_name)
        take: np.ndarray = paint_rules.claims(hard, rule.blend,
            seeded.rng_for_stream(seed, 0, f"autopaint:{index}")) & editable
        skipped |= take & protected
        take &= ~protected
        layers[take] = slots[index]
        owner[take] = index
        region_owner[hard & editable & ~protected] = index
    # Measure coherent final bands, not the single-vertex holes introduced by blend dithering.
    widths_world: tuple[float | None, ...] = tuple(
        measure_band_width_world(region_owner == index) for index in range(len(rules)))
    mottled: int = 0
    if mottle is not None:
        # Mottle re-splits the family after the rules, so it varies rule-painted ground too.
        family: np.ndarray = np.isin(layers, mottle.slots) & editable
        skipped |= family & protected
        family &= ~protected
        mottle_layers: np.ndarray = choose_mottle_slots(family, mottle, seed)
        mottled = int(np.count_nonzero(family & (mottle_layers != layers)))
        layers[family] = mottle_layers[family]
    counts: tuple[int, ...] = tuple(int(np.count_nonzero(owner == index)) for index in range(len(rules)))
    differ: np.ndarray = layers != snapshot.layers
    rgba: np.ndarray = np.zeros(world.shape + (RGBA_CHANNELS,), np.uint8)
    rgba[differ] = raster.slot_palette()[layers[differ]]
    changed: int = int(np.count_nonzero(differ))
    if progress.cancelled():
        raise Cancelled()
    layers.flags.writeable = False
    road_skipped: int = int(np.count_nonzero(skipped & protected_roads)) if protected_roads is not None else 0
    return BandPaintPreview(inputs, layers, changed, counts, rgba, symmetry_check.symmetry_tint(rgba),
        f"Auto-paint preview: {changed:,} vertices change texture", widths_world,
        tuple(rule.texture for rule in rules), mottled, int(np.count_nonzero(skipped)), road_skipped)

POINT_SCHEMA: dict[str, object] = {
    "type": "array", "items": {"type": "number"}, "minItems": POINT_COORDINATES,
    "maxItems": POINT_COORDINATES, "description": "[x, y] coordinates in world units."}
POLYGON_SCHEMA: dict[str, object] = {
    "type": "array", "items": POINT_SCHEMA, "minItems": MIN_POLYGON_CORNERS,
    "description": "Polygon corners as [x, y] pairs in world units."}
RULE_PROPERTIES: dict[str, object] = {
    "texture": {"type": "string", "description": "Named texture already assigned a map slot."},
    "height_min": {"type": "number", "description": "Minimum height in world units."},
    "height_max": {"type": "number", "description": "Maximum height in world units."},
    "slope_min": {"type": "number", "minimum": 0, "maximum": paint_rules.MAX_SLOPE,
                  "description": "Minimum slope in degrees; auto_paint on natural planets refuses values between 0 and "
                                 f"{NATURAL_RULE_MIN_SLOPE_DEGREES:g}."},
    "slope_max": {"type": "number", "exclusiveMinimum": 0, "maximum": paint_rules.MAX_SLOPE,
                  "description": "Maximum slope in degrees."},
    "codes": {"type": "array", "items": {"type": "integer"},
              "description": "Accepted passability code values."},
    "on_textures": {"type": "array", "items": {"type": "string"},
                    "description": "Accepted current texture names."},
    "invert": {"type": "boolean", "description": "Invert the texture and code mask."},
    "blend": {"type": "number", "minimum": 0, "maximum": paint_rules.MAX_BLEND,
              "description": "Dithered edge width in world units; slope and height rules on natural planets are "
                             f"clamped to {NATURAL_RULE_MAX_BLEND_WORLD:g} with a warning."}}
RULE_SCHEMA: dict[str, object] = {
    "type": "object", "properties": RULE_PROPERTIES, "additionalProperties": False}
MOTTLE_SCALE_SCHEMA: dict[str, object] = {
    "type": "number", "minimum": MIN_MOTTLE_SCALE_WORLD, "maximum": MAX_MOTTLE_SCALE_WORLD}
MOTTLE_SCHEMA: dict[str, object] = {"type": "object", "properties": {
    "slots": {"type": "array", "items": {"type": "integer", "minimum": 0},
              "minItems": MIN_MOTTLE_SLOTS, "maxItems": MAX_MOTTLE_SLOTS,
              "description": "Two or three same-family ground texture slots; the first is the base."},
    "fine_scale": {**MOTTLE_SCALE_SCHEMA, "description":
        f"Small patch feature scale in world units; default {DEFAULT_MOTTLE_FINE_SCALE_WORLD:g}."},
    "coarse_scale": {**MOTTLE_SCALE_SCHEMA, "description":
        f"Large patch feature scale in world units; default {DEFAULT_MOTTLE_COARSE_SCALE_WORLD:g}."},
    "strength": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "description":
        f"Share of the family's ground given to the later slots; default {DEFAULT_MOTTLE_STRENGTH_RATIO}."}},
    "required": ["slots"], "additionalProperties": False}


def _land_document(context: AgentContext) -> MapDocument:
    document: MapDocument = context.document
    if document.kind != "land" or document.heights is None or not document.editable:
        raise AgentToolError("Open an editable land map")
    return document


def _polygon(arguments: dict[str, object]) -> tuple[tuple[float, float], ...] | None:
    if "polygon" not in arguments:
        return None
    polygon: tuple[tuple[float, float], ...] = tuple(
        (float(point[0]), float(point[1])) for point in cast(list[list[float]], arguments["polygon"]))
    if not masking.polygon_valid(polygon):
        raise AgentToolError("Polygon needs at least three distinct finite corners")
    return polygon


def _rule(arguments: dict[str, Any], *, texture: str | None = None) -> PaintRule:
    selected: dict[str, Any] = dict(arguments)
    if texture is not None:
        selected["texture"] = texture
    if "texture" not in selected:
        raise AgentToolError("Rule texture is required")
    if "codes" in selected:
        selected["codes"] = frozenset(selected["codes"])
    if "on_textures" in selected:
        selected["on_textures"] = tuple(selected["on_textures"])
    rule: PaintRule = PaintRule(
        texture=selected["texture"], height_min=selected.get("height_min"), height_max=selected.get("height_max"),
        slope_min=selected.get("slope_min"), slope_max=selected.get("slope_max"), codes=selected.get("codes"),
        on_textures=selected.get("on_textures"), invert=selected.get("invert", False), blend=selected.get("blend", 0.0))
    reason: str = paint_rules.rule_refusal(rule)
    if reason:
        raise AgentToolError(reason)
    return rule


def _mottle(document: MapDocument, arguments: dict[str, object],
            locked_slots: frozenset[int]) -> MottleSpec | None:
    if "mottle" not in arguments:
        return None
    options: dict[str, Any] = cast(dict[str, Any], arguments["mottle"])
    slots: tuple[int, ...] = tuple(options["slots"])
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if len(set(slots)) != len(slots):
        raise AgentToolError("Mottle slots must be distinct")
    for slot in slots:
        if slot >= len(names) or not names[slot]:
            raise AgentToolError(f"Mottle slot {slot} has no texture name or is out of range")
        if slot in locked_slots:
            raise AgentToolError(f"Mottle slot {slot} is locked")
    mottle: MottleSpec = MottleSpec(
        slots, float(options.get("fine_scale", DEFAULT_MOTTLE_FINE_SCALE_WORLD)),
        float(options.get("coarse_scale", DEFAULT_MOTTLE_COARSE_SCALE_WORLD)),
        float(options.get("strength", DEFAULT_MOTTLE_STRENGTH_RATIO)))
    if mottle.coarse_scale_world < mottle.fine_scale_world:
        raise AgentToolError("Mottle coarse_scale must be at least fine_scale")
    return mottle


def is_natural_planet(document: MapDocument) -> bool:
    """A known non-urban planet family; unknown planets get no natural-ground limits."""
    family: str | None = landmarks.family_for_planet(str(fields.read_value(document, "map.planet_name") or ""))
    return family is not None and family != landmarks.FAMILY_URBAN


def _is_terrain_rule(rule: PaintRule) -> bool:
    return any(value is not None for value in (rule.height_min, rule.height_max, rule.slope_min, rule.slope_max))


def clamp_natural_rule_blends(document: MapDocument,
                              rules: tuple[PaintRule, ...]) -> tuple[tuple[PaintRule, ...], list[str]]:
    """Slope and height rules on a natural planet with blend capped at NATURAL_RULE_MAX_BLEND_WORLD, plus warnings."""
    if not is_natural_planet(document):
        return rules, []
    clamped: list[PaintRule] = []
    warnings: list[str] = []
    for index, rule in enumerate(rules, 1):
        if not _is_terrain_rule(rule) or rule.blend <= NATURAL_RULE_MAX_BLEND_WORLD:
            clamped.append(rule)
            continue
        clamped.append(replace(rule, blend=NATURAL_RULE_MAX_BLEND_WORLD))
        warnings.append(f"Rule {index} ({rule.texture}): blend {rule.blend:g} clamped to "
                        f"NATURAL_RULE_MAX_BLEND_WORLD {NATURAL_RULE_MAX_BLEND_WORLD:g} on a natural planet; wide "
                        "blends dither soft mush where shipped maps have crisp patches.")
    return tuple(clamped), warnings


def refuse_gentle_natural_slope_rules(document: MapDocument, rules: tuple[PaintRule, ...]) -> None:
    """Raise for a natural-planet rule whose slope_min lies between zero and NATURAL_RULE_MIN_SLOPE_DEGREES."""
    if not is_natural_planet(document):
        return
    for index, rule in enumerate(rules, 1):
        is_gentle_slope_rule: bool = rule.slope_min is not None and 0 < rule.slope_min < NATURAL_RULE_MIN_SLOPE_DEGREES
        if is_gentle_slope_rule:
            raise AgentToolError(f"Rule {index} ({rule.texture}): slope_min {rule.slope_min:g} is under "
                f"NATURAL_RULE_MIN_SLOPE_DEGREES {NATURAL_RULE_MIN_SLOPE_DEGREES:g} on a natural planet; a gentle slope "
                "rule traces the fine relief as parallel lines. Rock on gentle ground is paint_texture patches, not a "
                "slope rule.")


def warn_contour_height_bands(document: MapDocument, rules: tuple[PaintRule, ...],
                              polygon: tuple[tuple[float, float], ...] | None) -> list[str]:
    """A warning per height-band rule when the painted region's median slope is gentle (natural planets only)."""
    from . import census

    banded: list[tuple[int, PaintRule]] = [(index, rule) for index, rule in enumerate(rules, 1)
                                           if rule.height_min is not None or rule.height_max is not None]
    if not banded or not is_natural_planet(document):
        return []
    region: np.ndarray = (masking.polygon_plane(polygon, document.heights.shape) if polygon is not None
                          else census._build_rim_playable_mask(document))
    slopes: np.ndarray = slope_rule.slope_plane(document.heights)[region]
    if not slopes.size:
        return []
    median_slope_degrees: float = float(np.median(slopes))
    if median_slope_degrees >= CONTOUR_BAND_MAX_SLOPE_MEDIAN_DEGREES:
        return []
    return [f"Rule {index} ({rule.texture}): height bands on rolling ground paint contour lines (median slope "
            f"{median_slope_degrees:.1f} degrees, under {CONTOUR_BAND_MAX_SLOPE_MEDIAN_DEGREES:g}); use slope rules "
            "or paint_texture patches." for index, rule in banded]


def warn_thin_bands(document: MapDocument, rules: tuple[PaintRule, ...],
                    widths_world: tuple[float | None, ...]) -> list[str]:
    """A warning per rule whose painted band is narrower than THIN_BAND_WIDTH_WORLD, except slope-only rules on
    natural planets: shipped rock follows narrow steep faces as crisp patches (W11-tools calibration)."""
    is_natural: bool = is_natural_planet(document)
    warnings: list[str] = []
    for index, (rule, width_world) in enumerate(zip(rules, widths_world), 1):
        if width_world is None or width_world >= THIN_BAND_WIDTH_WORLD:
            continue
        is_slope_only: bool = (rule.slope_min is not None or rule.slope_max is not None) \
            and rule.height_min is None and rule.height_max is None
        if is_natural and is_slope_only:
            continue
        # an earlier run read "widen the band" as "raise the blend"; wide blends dither the mush the blend clamp prevents.
        warnings.append(f"Rule {index} ({rule.texture}): its band is only {width_world:.1f} world units across "
                        f"(under {THIN_BAND_WIDTH_WORLD:g}) and reads as a contour line; widen its height or slope "
                        "range or paint patches with paint_texture. A wider blend does not help.")
    return warnings


def refuse_flat_mottle(context: AgentContext, mottle: MottleSpec | None) -> None:
    """Raise when a later mottle slot's luminance is within MIN_MOTTLE_TONE_STEP of the first slot's; a slot whose
    colour does not read has no measurable step and passes."""
    # Without a game no slot colour reads, so the tone step cannot be measured and the mottle is allowed.
    if mottle is None or context.game is None:
        return
    luminance: np.ndarray = paint_profile.read_slot_luminance(context.document, context.game.data)
    names: tuple[str, ...] = tuple(context.document.layer_names or ())
    first: int = mottle.slots[0]
    for slot in mottle.slots[1:]:
        step: float = abs(float(luminance[slot] - luminance[first]))
        if step < MIN_MOTTLE_TONE_STEP:
            raise AgentToolError(f"Mottle slots {first} ({names[first]}) and {slot} ({names[slot]}) differ by tone step "
                                 f"{step:.3f}, under MIN_MOTTLE_TONE_STEP {MIN_MOTTLE_TONE_STEP:g}: the mottle would be "
                                 "invisible. Use slots with a larger luminance step, or paint_from_reference.")


def warn_erased_slots(before: np.ndarray, after: np.ndarray, rules: tuple[PaintRule, ...],
                      names: tuple[str, ...]) -> list[str]:
    """A warning per on_textures rule texture whose every vertex the paint repaints, erasing that slot."""
    warnings: list[str] = []
    for index, rule in enumerate(rules, 1):
        for texture in rule.on_textures or ():
            slots: list[int] = [slot for slot, name in enumerate(names) if name.casefold() == texture.casefold()]
            is_erased: bool = bool(np.isin(before, slots).any()) and not np.isin(after, slots).any()
            if is_erased:
                warnings.append(f"Rule {index} ({rule.texture}): on_textures {texture} repaints every {texture} "
                                "vertex, erasing that slot from the map; "
                                "narrow the rule with slope, height or a polygon.")
    return warnings


def warn_strong_natural_mottle(document: MapDocument, mottle: MottleSpec | None) -> list[str]:
    """Once per document: mottle stronger than MOTTLE_MAX_NATURAL_STRENGTH_RATIO on a natural planet."""
    is_strong: bool = mottle is not None and mottle.strength_ratio > MOTTLE_MAX_NATURAL_STRENGTH_RATIO
    if not is_strong or getattr(document, MOTTLE_WARNED_ATTRIBUTE, False) or not is_natural_planet(document):
        return []
    assert mottle is not None
    return [f"Mottle strength {mottle.strength_ratio:g} is above MOTTLE_MAX_NATURAL_STRENGTH_RATIO "
            f"{MOTTLE_MAX_NATURAL_STRENGTH_RATIO:g}: strong mottle over similar slots blurs the ground into one tone; "
            "use it at most once, and paint second grounds as patches."]


def _paint_window(document: MapDocument, arguments: dict[str, object], *, organic: bool = False) -> shaping.Window:
    polygon: tuple[tuple[float, float], ...] | None = _polygon(arguments)
    has_brush: bool = "centre" in arguments or "radius" in arguments
    if polygon is not None and has_brush:
        raise AgentToolError("Supply polygon or centre and radius, not both")
    if polygon is not None:
        rows: slice = slice(0, document.height)
        cols: slice = slice(0, document.width)
        roughness_ratio: float = float(cast(float, arguments.get("edge_roughness", terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO))) if organic else 0.0
        weight: np.ndarray = (terrain_noise.polygon_paint_weight(
            polygon, document.heights.shape, roughness_ratio, int(cast(int, arguments.get("seed", DEFAULT_SEED))))
            if roughness_ratio else masking.polygon_plane(polygon, document.heights.shape).astype(np.float32))
    else:
        if "centre" not in arguments or "radius" not in arguments:
            raise AgentToolError("Supply polygon or both centre and radius in world units")
        brush: brushes.Brush = brushes.Brush(radius=float(cast(float, arguments["radius"])))
        rows, cols, weight = brushes.weights(brush, arguments["centre"], document.width, document.height)
        weight = (weight > PAINT_WEIGHT_THRESHOLD_RATIO).astype(np.float32)
    return shaping.Window(rows, cols, weight, np.zeros(weight.shape, dtype=np.float64))


def paint_texture(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    document: MapDocument = _land_document(context)
    slot: int = cast(int, arguments["slot"])
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if slot > kernel.layer_index_max() or slot >= len(names) or not names[slot]:
        raise AgentToolError(f"texture slot {slot} has no texture name or is out of range")
    if fields.read_value(document, "terrain.layer_lock", {"slot": slot}):
        raise AgentToolError(f"Slot {slot} is locked")
    window: shaping.Window = _paint_window(document, arguments, organic=True)
    opacity: float = float(cast(float, arguments.get("opacity", 1.0)))
    coverage: np.ndarray = window.weight * opacity
    blend_warnings: list[str] = []
    is_partial_or_terrain_rule_pass: bool = opacity < 1.0
    if "rule" in arguments:
        clamped: tuple[PaintRule, ...]
        clamped, blend_warnings = clamp_natural_rule_blends(
            document, (_rule(cast(dict[str, Any], arguments["rule"]), texture=str(names[slot])),))
        rule: PaintRule = clamped[0]
        is_partial_or_terrain_rule_pass = is_partial_or_terrain_rule_pass or _is_terrain_rule(rule)
        matched: np.ndarray = paint_rules.match(
            rule, document.heights.astype(np.float64) * document.height_scale,
            slope_rule.slope_plane(document.heights), document.passability, document.layers,
            paint_rules.slots_by_name(names))
        coverage = coverage * paint_rules.claim_ratio(matched, rule.blend)[window.rows, window.cols]
    # A vertex holds one slot and the engine blends it over about two cells, so
    # per-vertex random coverage renders as a regular pox; smooth draws keep partial
    # coverage (opacity, feathered edges, rule blends) in soft patches instead.
    region: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    region[window.rows, window.cols] = coverage > 0
    draws: np.ndarray = terrain_noise.patch_draws(region, int(cast(int, arguments.get("seed", DEFAULT_SEED))))
    weight: np.ndarray = (draws[window.rows, window.cols] < coverage).astype(np.float32)
    protected_vertices_skipped: int = 0
    protected_road_vertices_skipped: int = 0
    if not arguments.get("include_protected", False):
        roads: np.ndarray = protected_road_mask(document)[window.rows, window.cols]
        protected: np.ndarray = protected_plate_mask(document)[window.rows, window.cols] | roads
        protected_vertices_skipped = int(np.count_nonzero(protected & (weight > 0)))
        protected_road_vertices_skipped = int(np.count_nonzero(roads & (weight > 0)))
        weight[protected] = 0
    if is_partial_or_terrain_rule_pass:
        repainted_count: int = int(np.count_nonzero((weight > 0) & (document.layers[window.rows, window.cols] != slot)))
        refuse_wide_overpaint(document, measure_playable_share(document, repainted_count), "paint_texture")
    window = shaping.Window(window.rows, window.cols, weight, window.target)
    try:
        changed: int = brushes.fill_window(document, window, "layers", slot, label="Paint texture")
    except brushes.BrushRefused as error:
        raise AgentToolError(str(error)) from error
    return ToolResult(f"Painted texture on {changed:,} vertices",
                      {"changed": changed, "playable_share_changed": round(measure_playable_share(document, changed), 4),
                       "protected_vertices_skipped": protected_vertices_skipped,
                       "protected_road_vertices_skipped": protected_road_vertices_skipped},
                      warning=" ".join(blend_warnings) or None)


def paint_passability(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    document: MapDocument = _land_document(context)
    window: shaping.Window = _paint_window(document, arguments)
    try:
        changed: int = brushes.fill_window(document, window, "passability", cast(int, arguments["code"]),
                                           label="Paint passability")
    except brushes.BrushRefused as error:
        raise AgentToolError(str(error)) from error
    warnings: list[str] = _passability_honesty_warnings(document, window, cast(int, arguments["code"]))
    return ToolResult(f"Painted passability on {changed:,} vertices", {"changed": changed, "warnings": warnings},
                      warning="; ".join(warnings) if warnings else None)


def _passability_honesty_warnings(document: MapDocument, window: shaping.Window, code: int) -> list[str]:
    if any(code in balance.passable_codes(locomotor) for locomotor in LANE_CLASSES):
        return []
    painted: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    painted[window.rows, window.cols] = window.weight > PAINT_WEIGHT_THRESHOLD_RATIO
    if not painted.any():
        return []
    vertical: np.ndarray
    horizontal: np.ndarray
    vertical, horizontal = np.gradient(document.heights.astype(float) * document.height_scale,
                                       reference.GRID_SPACING_WORLD_UNITS)
    slopes: np.ndarray = np.degrees(np.arctan(np.hypot(horizontal, vertical)))
    if not np.all(slopes[painted] < WALKABLE_APPEARANCE_MAX_SLOPE_DEGREES):
        return []
    for placed in document.objects:
        if any(0 <= row < painted.shape[0] and 0 <= column < painted.shape[1] and painted[row, column]
               for column, row in document.object_cells(placed.objectid)):
            return []
    return [f"Impassable paint covers ground with slope under {WALKABLE_APPEARANCE_MAX_SLOPE_DEGREES:g} degrees and no blocking props: "
            "the player sees no reason the ground is blocked. Use blocking props, steeper walls or water instead."]


def compute_auto_paint(context: AgentContext, arguments: dict[str, object]) -> generators.PaintPreview:
    document: MapDocument = _land_document(context)
    rules: tuple[PaintRule, ...]
    seed: int = DEFAULT_SEED
    if "preset" in arguments:
        if "rules" in arguments:
            raise AgentToolError("Supply rules or preset, not both")
        library: paint_rules.Library
        library, _ = paint_rules.load()
        preset: paint_rules.RuleSet | None = library.get(cast(str, arguments["preset"]))
        if preset is None:
            raise AgentToolError(f"Unknown auto-paint preset {arguments['preset']!r}; choose {library.names()}; or supply rules")
        rules, seed = preset.rules, preset.seed
    else:
        rules = tuple(_rule(item) for item in cast(list[dict[str, Any]], arguments.get("rules", [])))
    polygon: tuple[tuple[float, float], ...] | None = _polygon(arguments)
    locked_slots: frozenset[int] = frozenset(slot for slot in range(len(document.layer_names or ()))
        if fields.read_value(document, "terrain.layer_lock", {"slot": slot}))
    mottle: MottleSpec | None = _mottle(document, arguments, locked_slots)
    refuse_flat_mottle(context, mottle)
    if not rules and mottle is None:
        raise AgentToolError("Add a rule or a mottle first")
    refuse_gentle_natural_slope_rules(document, rules)
    natural_ground_warnings: list[str]
    rules, natural_ground_warnings = clamp_natural_rule_blends(document, rules)
    natural_ground_warnings += warn_contour_height_bands(document, rules, polygon)
    mottle_warnings: list[str] = warn_strong_natural_mottle(document, mottle)
    natural_ground_warnings += mottle_warnings
    inputs: generators.JobInputs = generators.make_job_inputs(
        document, "autopaint", "Polygon" if polygon else "Whole map",
        polygon, masking.MASK_OFF, (rules, cast(int, arguments.get("seed", seed))))
    snapshot: generators.Snapshot = generators.take_snapshot(document, locked_slots)
    is_protecting: bool = not arguments.get("include_protected", False)
    roads: np.ndarray | None = protected_road_mask(document) if is_protecting else None
    protected: np.ndarray | None = protected_plate_mask(document) | roads if roads is not None else None
    try:
        preview: BandPaintPreview = _paint_bands(snapshot, inputs,
            float(cast(float, arguments.get("band_jitter", DEFAULT_BAND_JITTER_RATIO))), mottle, protected, roads)
    except (paint_rules.RuleRefusal, ValueError) as error:
        raise AgentToolError(str(error)) from error
    # Every auto_paint pass is rule- or mottle-driven, so after the generator it is held to the overpaint limit.
    refuse_wide_overpaint(document, measure_playable_share(document, preview.changed), "auto_paint")
    natural_ground_warnings += warn_erased_slots(document.layers, preview.layers, rules, tuple(document.layer_names or ()))
    return replace(preview, natural_ground_warnings=tuple(natural_ground_warnings),
                   has_strong_mottle_warning=bool(mottle_warnings))


def commit_auto_paint(context: AgentContext, computed: object) -> ToolResult:
    document: MapDocument = _land_document(context)
    if not isinstance(computed, generators.PaintPreview):
        raise AgentToolError("The job returned no auto-paint preview")
    if computed.inputs.document() is not document or computed.inputs.revision != document.revision:
        raise AgentToolError("The map changed while this ran; try again")
    reason: str = generators.preview_mismatch("autopaint", computed, document)
    if reason:
        raise AgentToolError(reason)
    label: str = f"Agent: {AUTO_PAINT_TITLE}"
    with nullcontext() if document.script_running else document.agent_step(label):
        changed: int = generators.apply_preview(document, computed, label=label)
    widths_world: tuple[float | None, ...] = ()
    mottled: int = 0
    warnings: list[str] = []
    if isinstance(computed, BandPaintPreview):
        widths_world = computed.widths_world
        mottled = computed.mottled
        warnings.extend(computed.natural_ground_warnings)
        if computed.has_strong_mottle_warning:
            setattr(document, MOTTLE_WARNED_ATTRIBUTE, True)
        rules: tuple[PaintRule, ...]
        rules, _seed = computed.inputs.params
        warnings.extend(warn_thin_bands(document, rules, widths_world))
    # Painting is the first stage where untextured steep faces are actionable, even without a rock rule.
    from . import census

    steep_non_rock_share: float = census.measure_steep_non_rock_share(document)
    playable: np.ndarray = census._build_rim_playable_mask(document)
    active_counts: np.ndarray = np.bincount(document.layers[playable], minlength=len(document.layer_names or ()))
    substantial_slots: list[int] = [int(slot) for slot in np.flatnonzero(
        active_counts / max(1, np.count_nonzero(playable)) >= paint_profile.SLOT_MIN_SHARE_RATIO)]
    if steep_non_rock_share > census.MAX_EDIT_STEEP_NON_ROCK_SHARE_RATIO:
        warnings.append(f"steep_non_rock_share {steep_non_rock_share:.1%} above "
            f"{census.MAX_EDIT_STEEP_NON_ROCK_SHARE_RATIO:.1%} at slopes over "
            f"{census.CLIFF_SLOPE_DEGREES:g} degrees; {census.CLIFF_TEXTURE_HINT}")
    return ToolResult(f"Auto-painted {changed:,} vertices",
        {"changed": changed, "counts": list(computed.counts), "rule_widths_world": list(widths_world),
         "mottled": mottled, "steep_non_rock_share": steep_non_rock_share,
         "substantial_slots": substantial_slots,
         "patch_periodicity_ratio": paint_profile.measure_patch_periodicity(document.layers, playable),
         "protected_vertices_skipped": computed.protected_vertices_skipped if isinstance(computed, BandPaintPreview) else 0,
         "protected_road_vertices_skipped":
             computed.protected_road_vertices_skipped if isinstance(computed, BandPaintPreview) else 0},
        warning=" ".join(warnings) or None)


def auto_paint(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return commit_auto_paint(context, compute_auto_paint(context, arguments))


def auto_paint_preset_schema() -> dict[str, object]:
    library: paint_rules.Library
    library, _ = paint_rules.load()
    return {"preset": {"type": "string", "enum": list(library.names()),
                       "description": "Name from the current auto-paint rule-set library; or supply rules."}}


def register_paint_tools() -> None:
    register(ToolSpec("paint_texture", "Paint texture", "Paint named texture slots by world area and optional rule. "
        "Recorded base plates and district pavement are preserved unless include_protected is true; returns protected_vertices_skipped "
        "and playable_share_changed (changed vertices, border included, over the playable vertex count). After "
        "paint_from_reference, a partial-opacity or slope/height-rule call changing more than "
        f"{MAX_OVERPAINT_PLAYABLE_SHARE_RATIO:.0%} of it is refused.",
        {"type": "object", "properties": {
            "slot": {"type": "integer", "minimum": 0, "description": "Map texture slot index."},
            "polygon": POLYGON_SCHEMA, "centre": POINT_SCHEMA,
            "include_protected": INCLUDE_PROTECTED_SCHEMA,
            "radius": {"type": "number", "exclusiveMinimum": 0, "description": "Brush radius in world units."},
            "opacity": {"type": "number", "minimum": 0, "maximum": 1,
                        "description": "Coverage ratio from 0 to 1; partial coverage lands in soft seeded patches "
                                       f"({terrain_noise.PATCH_FINE_SCALE_WORLD:g} and {terrain_noise.PATCH_COARSE_SCALE_WORLD:g} world-unit noise), not per-vertex speckle."},
            "edge_roughness": {"type": "number", "minimum": 0, "maximum": 1,
                "description": f"Polygon edge warp and varying feather; default {terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO}. Natural planets should keep the default; built settings (cities, platforms, walls) should pass 0 for exact edges."},
            "seed": {"type": "integer", "description": f"Deterministic polygon and coverage seed; default {DEFAULT_SEED}."},
            "rule": RULE_SCHEMA}, "required": ["slot"], "additionalProperties": False}, True, paint_texture))
    register(ToolSpec("auto_paint", AUTO_PAINT_TITLE,
        "Apply ordered height, slope and mask rules on a snapshot, then an optional ground mottle. "
        "Recorded base plates and district pavement are preserved unless include_protected is true; returns protected_vertices_skipped.",
        {"type": "object", "properties": {
            "rules": {"type": "array", "items": {**RULE_SCHEMA, "required": ["texture"]}, "minItems": 1},
            "preset": {"type": "string", "description": "Name from the existing auto-paint rule-set library (case insensitive)."},
            "polygon": POLYGON_SCHEMA,
            "include_protected": INCLUDE_PROTECTED_SCHEMA,
            "mottle": {**MOTTLE_SCHEMA, "description": "After the rules, re-split vertices holding any of these "
                "slots between them by seeded two-scale noise, for natural same-family ground variation."},
            "band_jitter": {"type": "number", "minimum": 0, "maximum": 1,
                "description": f"Threshold jitter ratio; default {DEFAULT_BAND_JITTER_RATIO}. Full jitter shifts height by up to {BAND_HEIGHT_JITTER_WORLD:g} world units and slope by {BAND_SLOPE_JITTER_DEGREES:g} degrees at {BAND_FEATURE_SCALE_WORLD:g} world-unit feature scale. Built settings may pass 0 for exact thresholds."},
            "seed": {"type": "integer", "minimum": 0, "maximum": paint_rules.MAX_SEED,
                     "description": "Deterministic random seed, unitless integer."}}, "additionalProperties": False},
        True, auto_paint, compute=compute_auto_paint, commit=commit_auto_paint,
        dynamic_properties=auto_paint_preset_schema))
    register(ToolSpec("paint_passability", "Paint passability", "Paint an authorable code inside a world polygon.",
        {"type": "object", "properties": {
            "code": {"type": "integer", "description": "Kernel passability code value."},
            "polygon": POLYGON_SCHEMA}, "required": ["code", "polygon"], "additionalProperties": False},
        True, paint_passability))
