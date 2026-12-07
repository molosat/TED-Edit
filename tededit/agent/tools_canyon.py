"""Register generate_canyon and adapt its terrain, holds, paint and drainage records.
Existing sidecar paths carry channels; extra metadata identifies their measured crossing and route semantics.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Literal, NotRequired, TypedDict, cast
from weakref import WeakKeyDictionary

import numpy as np

from tededit import balance, fields, masking, paint_rules, paths, shaping, slope_rule, terrain_noise
from tededit.agent.authoring import (
    canyon_generator,
    canyon_measurements,
    layout_planner,
    paint_profile,
    relief_raster,
    route_profile,
    sites,
    water_profile,
)
from tededit.agent.authoring.canyon_generator import CanyonParameters, CanyonResult, DrainageReach
from tededit.agent.authoring.canyon_measurements import CrossingSuggestion
from tededit.document import MapDocument
from tededit.terrain import sample_heights

from .layer_profiles import read_document_role
from . import census, reference, regularity, tools_terrain
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_objects import OverlapObject, _collect_overlap_objects
from .tools_paint import protected_plate_mask, protected_road_mask
from .tools_terrain import (
    POINT,
    mint_path_names,
    open_planet_reference,
    require_land,
)

# Census reads each record's footprint, so it owns the key.
CANYON_RECORDS_KEY = census.CANYON_RECORDS_SIDECAR_KEY
OBJECT_HOLD_RADIUS_WORLD = 80.0
BASE_HOLD_RADIUS_WORLD = 400.0
TEAM_BASE_COUNT = 2
# A narrow within one course sample of its aim stood at the nearest sample; only a longer slide moved it.
NARROW_SLIDE_WARNING_WORLD: float = canyon_generator.REACH_SAMPLE_WORLD
# One narrow has no other to stand across the line between the bases from.
MIN_NARROWS_FOR_SIDE_CHECK = 2
# A tributary that with the main channel seals more than this much ground off from both bases is left out (an earlier run
# desert: a suggested bridge landed its far ramp in such a pocket). Smaller pockets are reported only.
MAX_TRIBUTARY_SEALED_HECTARES = 2.0
# Sealed ground under this is a sliver between rocks, too small to report.
MIN_REPORTED_SEALED_POCKET_HECTARES = 0.5
VERTEX_HECTARES: float = shaping.CELL**2 / route_profile.HECTARE_SQUARE_WORLD
HOLD_HALO_CELLS = 2
# canyon_generator refuses a main channel that comes this near held ground (its _intersects_reservation reach).
CHANNEL_HOLD_REACH_WORLD: float = (
    canyon_generator.RESERVATION_FADE_WORLD
    + canyon_generator.BED_HOLD_CELLS * shaping.CELL
)
# Must match the ValueError text canyon_generator.generate_canyon raises when the main channel meets reserved ground.
HELD_GROUND_REFUSAL_TEXT = "intersects held ground"
# The agent-facing rewording of that refusal; map_layers retries the next canyon course when it sees this text.
HELD_GROUND_AGENT_TEXT = "meets held ground"
MIN_CHANNEL_POINTS = 2
MAX_TRIBUTARIES = 12
MAX_DEPTH_WORLD = 1000.0
MAX_FLOOR_WIDTH_WORLD = 2000.0
DEEP_FORD_LIMIT_WORLD = 40.0
TITLE = "Generate canyon"
SEDIMENT_TEXTURE_TERMS: tuple[str, ...] = ("sand", "dirt", "ground", "grnd", "channel")
DEBRIS_TEXTURE_TERMS: tuple[str, ...] = ("gravel", "rubble", "debris", "rck")
WALL_EXCLUDED_TEXTURE_TERMS: tuple[str, ...] = ("sand", "channel")
PAINT_PATCH_SCALE_WORLD = 240.0
PAINT_RIM_INCISE_WORLD = 45.0
PAINT_ROCK_SLOPE_DEGREES = 32.0
PAINT_RIM_RUBBLE_SHARE_RATIO = 0.12
PAINT_RIM_PATCH_SCALE_WORLD = 80.0
PAINT_ROCK_TEXTURE_COUNT = 2
PAINT_SEDIMENT_TEXTURE_COUNT = 3
PAINT_SEDIMENT_MAX_SLOPE_DEGREES = 18.0
SMOOTH_SEDIMENT_TEXTURE_TERMS: tuple[str, ...] = ("smth", "sand00", "channel")
# An 80-world full ramp gives the two vertices flanking an edge 75% / 25% claims.
PAINT_EDGE_BLEND_WORLD = 80.0
PAINT_CLIFF_MIN_SLOPE_DEGREES = 45.0
PAINT_REFERENCE_MIN_CLIFF_SHARE_RATIO = 0.05
PAINT_REFERENCE_SHARE_FLOOR_RATIO = 0.001
# Untagged generated maps retain the planet's distinctive palette from paint_from_reference.
REFERENCE_PALETTE_MARKERS: tuple[tuple[str, str], ...] = (
    ("tatrock", "Tatooine"),
    ("moonrock", "Kessel"),
    ("geonosis_tower", "Geonosis"),
)


class NarrowSiteReport(TypedDict):
    aimed_at: list[int]
    at: list[int] | None         # None when no site within NARROW_MAX_SLIDE_WORLD of the aim fitted
    slide_world: float | None    # along the channel, downstream positive


class CanyonRecord(TypedDict):
    landform_class: str
    tributaries: list[list[list[float]]]
    narrows_along_world: NotRequired[list[float]]
    # census.CANYON_FOOTPRINT_RUNS_FIELD: the vertices the canyon cut, as census.encode_footprint_runs row runs.
    footprint_runs: NotRequired[list[list[int]]]


class SealedPocketReport(TypedDict):
    hectares: float
    seal_at: list[int] | None


class CrossingReport(TypedDict):
    tool: str
    start: list[float]
    end: list[float]
    bank_heights: list[float]
    channel: str
    width_at_deck_world: float
    deck_height_world: float
    approach_grade_degrees: float


@dataclass(frozen=True)
class CanyonHold:
    """One named source of held ground, so a refusal can say what the channel ran into."""

    label: str
    mask: np.ndarray


@dataclass(frozen=True)
class CanyonReference:
    """The planet reference generate_canyon paints from and sizes its default depth by; None fields without one."""

    document: MapDocument | None
    playable_height_range_world: float | None


# Reference-map reads belong in the prepare hook, which leaves the reference here for generate_canyon to take; never
# serialized.
_PREPARED_CANYON_REFERENCES: WeakKeyDictionary[MapDocument, CanyonReference] = WeakKeyDictionary()


@dataclass(frozen=True)
class CanyonPalette:
    sediment_slots: tuple[int, ...]
    rock_slots: tuple[int, ...]
    debris_slots: tuple[int, ...]


def read_canyon_records(document: MapDocument) -> dict[str, CanyonRecord]:
    records: dict[str, CanyonRecord] = json.loads(
        dict(document.sidecar.extra).get(CANYON_RECORDS_KEY, "{}")
    )
    live_names: set[str] = {path.name for path in document.sidecar.paths}
    return {name: record for name, record in records.items() if name in live_names}


def read_canyon_reach(document: MapDocument, path: paths.StoredPath) -> DrainageReach:
    curve_world: np.ndarray = np.asarray(path.points)
    arc_world: np.ndarray = np.r_[
        0.0, np.cumsum(np.linalg.norm(np.diff(curve_world, axis=0), axis=1))
    ]
    ground_world: np.ndarray = document.heights.astype(float) * document.height_scale
    bed_world: np.ndarray = sample_heights(
        ground_world, curve_world[:, 0], curve_world[:, 1]
    )
    return DrainageReach(
        curve_world,
        arc_world,
        bed_world,
        np.full(len(curve_world), path.recipe.width),
        None,
        None,
        tuple(
            read_canyon_records(document)
            .get(path.name, {})
            .get("narrows_along_world", ())
        ),
    )


def read_canyon_valley_skeleton(document: MapDocument) -> np.ndarray:
    skeleton: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for record in read_canyon_records(document).values():
        for points in record["tributaries"]:
            curve_world: np.ndarray = np.asarray(points)
            arc_world: np.ndarray = np.r_[
                0.0, np.cumsum(np.linalg.norm(np.diff(curve_world, axis=0), axis=1))
            ]
            field: paths.PathField | None = paths.path_field(
                curve_world, arc_world, skeleton.shape, shaping.CELL
            )
            if field is not None:
                skeleton[field.rows, field.cols] |= field.inside
    return skeleton


def iter_canyon_holds(context: AgentContext) -> Iterator[CanyonHold]:
    """Every ground generate_canyon keeps, one named mask at a time, without the halo build_canyon_holds adds."""
    from . import river_crossings, tools_layout

    document: MapDocument = context.document
    yield CanyonHold("a base or pad plate", protected_plate_mask(document))
    yield CanyonHold("a stored path corridor", census.rasterize_path_corridors(document))
    yield CanyonHold("a painted road", protected_road_mask(document))
    yield CanyonHold(
        "a route crossing hold",
        river_crossings.rasterize_route_holds(document).held_ground,
    )
    if document.protected is not None:
        yield CanyonHold("a protect_region polygon", document.protected)
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(document.heights.shape) * shaping.CELL
    # A plan whose terrain moved on describes ground that is no longer there.
    if tools_layout.is_stored_plan_current(document):
        stored: tools_layout.StoredLayoutPlan = cast(
            tools_layout.StoredLayoutPlan, document._agent_layout_plan
        )
        for route_number, route in enumerate(stored.plan.routes, start=1):
            yield CanyonHold(
                f"planned {route.kind} route {route_number} of the stored layout plan",
                tools_layout.rasterize_planned_web(
                    replace(stored.plan, routes=(route,)),
                    stored.request,
                    document.heights.shape,
                ),
            )
        for base_number, base_world in enumerate(stored.request.bases, start=1):
            yield CanyonHold(
                f"the planned base {base_number} disc of the stored layout plan",
                np.hypot(cols_world - base_world[0], rows_world - base_world[1])
                <= BASE_HOLD_RADIUS_WORLD,
            )
    for placed in document.objects:
        name: str = context.provider.type_name(placed)
        radius_world: float = (
            BASE_HOLD_RADIUS_WORLD
            if name.upper().startswith("TEAM_")
            else OBJECT_HOLD_RADIUS_WORLD
        )
        yield CanyonHold(
            f"object {placed.objectid} ({name})",
            np.hypot(cols_world - placed.position[0], rows_world - placed.position[1])
            <= radius_world,
        )
    footprints: list[OverlapObject]
    unreadable: list[str]
    footprints, unreadable = _collect_overlap_objects(context)
    if unreadable:
        raise AgentToolError(
            "Cannot establish reserved object footprints: " + "; ".join(unreadable)
        )
    for footprint in footprints:
        yield CanyonHold(
            f"the footprint of object {footprint.id} ({footprint.type})",
            masking.polygon_plane(footprint.footprint, document.heights.shape),
        )


def build_canyon_holds(context: AgentContext) -> np.ndarray:
    held: np.ndarray = np.zeros(context.document.heights.shape, dtype=bool)
    for hold in iter_canyon_holds(context):
        held |= hold.mask
    # Two diamond steps cover the diagonal samples in the editor's normal stencil.
    return relief_raster.grow_mask(held, HOLD_HALO_CELLS)


def find_channel_hold_contact(points_world: np.ndarray, held: np.ndarray) -> np.ndarray:
    """The first point along the drawn course within CHANNEL_HOLD_REACH_WORLD of held ground; the course point
    nearest it when the generator's fairing or bend moved the refused channel off the drawn line."""
    samples: list[np.ndarray] = [
        start + np.outer(np.arange(0.0, length, shaping.CELL) / length, end - start)
        for start, end, length in zip(
            points_world[:-1],
            points_world[1:],
            np.linalg.norm(np.diff(points_world, axis=0), axis=1),
        )
        if length > 0
    ]
    course_world: np.ndarray = np.vstack([*samples, points_world[-1:]])
    distance_world: np.ndarray = relief_raster.measure_distance_cells(held) * shaping.CELL
    cells: np.ndarray = np.clip(
        np.rint(course_world / shaping.CELL).astype(int), 0, np.array(held.shape[::-1]) - 1
    )
    course_distance_world: np.ndarray = distance_world[cells[:, 1], cells[:, 0]]
    touching: np.ndarray = np.flatnonzero(course_distance_world < CHANNEL_HOLD_REACH_WORLD)
    first: int = int(touching[0]) if len(touching) else int(np.argmin(course_distance_world))
    return course_world[first]


def name_nearest_hold(context: AgentContext, point_world: np.ndarray) -> str:
    """The label of the hold whose nearest held vertex is closest to a point."""
    nearest_label: str = ""
    nearest_world: float = np.inf
    for hold in iter_canyon_holds(context):
        held_cells: np.ndarray = np.argwhere(hold.mask)
        if not len(held_cells):
            continue
        distance_world: float = float(
            np.min(
                np.hypot(
                    held_cells[:, 1] * shaping.CELL - point_world[0],
                    held_cells[:, 0] * shaping.CELL - point_world[1],
                )
            )
        )
        if distance_world < nearest_world:
            nearest_label, nearest_world = hold.label, distance_world
    return nearest_label


def describe_held_ground_refusal(
    context: AgentContext, points_world: np.ndarray, held: np.ndarray
) -> str:
    contact_world: np.ndarray = find_channel_hold_contact(points_world, held)
    return (
        f"The main channel {HELD_GROUND_AGENT_TEXT} near {[round(value) for value in contact_world]}: "
        f"{name_nearest_hold(context, contact_world)}. Choose a channel around it"
    )


def _open_canyon_paint_reference(context: AgentContext) -> MapDocument | None:
    if context.game is None:
        return None
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if not planet:
        names: str = " ".join(context.document.layer_names).casefold()
        planet = next(
            (planet for marker, planet in REFERENCE_PALETTE_MARKERS if marker in names),
            "",
        )
    if not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, read_document_role(context.document), side_world=side_world)
    return found[1] if found is not None else None


def _prepare_generate_canyon(context: AgentContext, arguments: GenerateCanyonArguments) -> None:
    """generate_canyon's prepare hook: open the planet reference and measure its playable relief once."""
    reference_document: MapDocument | None = _open_canyon_paint_reference(context)
    height_range_world: float | None = None
    if reference_document is not None:
        height_range_world = canyon_measurements.measure_playable_height_range_world(
            reference_document.heights * reference_document.height_scale,
            reference.build_playable_mask(reference_document),
        )
    _PREPARED_CANYON_REFERENCES[context.document] = CanyonReference(reference_document, height_range_world)


def _rank_wall_textures(
    document: MapDocument, source: MapDocument, available: tuple[int, ...]
) -> tuple[int, ...]:
    slopes_degrees: np.ndarray = slope_rule.slope_plane(source.heights)
    bands: tuple[canyon_measurements.SlopePaintMeasurements, ...] = (
        canyon_measurements.measure_paint_by_slope(
            slopes_degrees,
            source.layers,
            tuple(source.layer_names),
            (),
            np.ones(source.heights.shape, dtype=bool),
        )
    )
    cliff_shares: dict[str, float] = bands[-1].texture_shares
    flat_shares: dict[str, float] = bands[0].texture_shares
    candidates: list[int] = [
        slot
        for slot in available
        if cliff_shares.get(document.layer_names[slot].casefold(), 0)
        >= PAINT_REFERENCE_MIN_CLIFF_SHARE_RATIO
        and not any(
            term in document.layer_names[slot].casefold()
            for term in WALL_EXCLUDED_TEXTURE_TERMS
        )
    ]
    # Cliff-to-flat enrichment finds the planet's face material, including Geonosis's non-'rock' tower texture.
    candidates.sort(
        key=lambda slot: (
            -cliff_shares[document.layer_names[slot].casefold()]
            / max(
                flat_shares.get(document.layer_names[slot].casefold(), 0),
                PAINT_REFERENCE_SHARE_FLOOR_RATIO,
            )
        )
    )
    chosen: dict[str, int] = {}
    for slot in candidates:
        chosen.setdefault(document.layer_names[slot].casefold(), slot)
    return tuple(chosen.values())[:PAINT_ROCK_TEXTURE_COUNT]


def _disable_unintended_canyon_water(
    document: MapDocument, reference_document: MapDocument | None
) -> bool:
    if reference_document is None or reference.read_water_level_world(document) is None:
        return False
    if reference.read_water_level_world(reference_document) is not None:
        return False
    has_authored_water: bool = bool(np.any(document.passability == paths.WATER))
    has_river: bool = any(
        path.recipe.track == paths.RIVER_TRACK for path in document.sidecar.paths
    )
    if has_authored_water or has_river:
        return False
    # A stale template water plane reflects cut massifs as orange floating slabs on otherwise dry planets.
    document.set_field("terrain.water_render_mode", None, "None")
    return True


def choose_canyon_palette(
    document: MapDocument, reference_document: MapDocument | None = None
) -> CanyonPalette:
    names: tuple[str, ...] = tuple(document.layer_names or ())
    available: tuple[int, ...] = tuple(
        index
        for index, name in enumerate(names)
        if name
        and not fields.read_value(document, "terrain.layer_lock", {"slot": index})
        and not sites.is_pavement_texture(name)
    )
    masks: paint_profile.PaintMasks = paint_profile.PaintMasks(
        np.ones(document.heights.shape, dtype=bool),
        protected_road_mask(document),
        document.passability == paths.WATER,
    )
    roles: dict[int, str] = paint_profile.classify_slot_carriers(
        document.layers, slope_rule.slope_plane(document.heights), masks, names
    )
    rocks: tuple[int, ...] = tuple(
        index
        for index in available
        if roles.get(index) == paint_profile.CARRIER_ROCK
        or any(
            term in names[index].casefold()
            for term in census.ROCK_TEXTURE_NAME_FAMILIES
        )
    )
    rocks = tuple(
        index
        for index in rocks
        if not any(
            term in names[index].casefold() for term in WALL_EXCLUDED_TEXTURE_TERMS
        )
    )
    ranked_rocks: tuple[int, ...] = _rank_wall_textures(
        document, reference_document or document, available
    )
    sediment: tuple[int, ...] = tuple(
        index
        for index in available
        if index not in rocks
        and any(term in names[index].casefold() for term in SEDIMENT_TEXTURE_TERMS)
    )
    smooth_sediment: tuple[int, ...] = tuple(
        index
        for index in sediment
        if any(
            term in names[index].casefold() for term in SMOOTH_SEDIMENT_TEXTURE_TERMS
        )
    )
    # Quiet sand carriers keep flat beds legible beside rock; dirt remains the fallback for other palettes.
    sediment = smooth_sediment or sediment
    debris: tuple[int, ...] = tuple(
        index
        for index in available
        if any(term in names[index].casefold() for term in DEBRIS_TEXTURE_TERMS)
    )
    # Duplicate slots and unused palette swatches should not give a rare pink texture most of the cut.
    rocks = ranked_rocks or _choose_textures_by_usage(
        document, rocks, PAINT_ROCK_TEXTURE_COUNT
    )
    sediment = _choose_textures_by_usage(
        document, sediment, PAINT_SEDIMENT_TEXTURE_COUNT
    )
    debris = _choose_textures_by_usage(document, debris, 1)
    return CanyonPalette(sediment, rocks, debris or rocks)


def _choose_textures_by_usage(
    document: MapDocument, slots: tuple[int, ...], count: int
) -> tuple[int, ...]:
    usage: np.ndarray = np.bincount(
        document.layers.ravel(), minlength=len(document.layer_names)
    )
    ordered: list[int] = sorted(slots, key=lambda slot: -int(usage[slot]))
    chosen: dict[str, int] = {}
    for slot in ordered:
        name: str = document.layer_names[slot].casefold()
        if name not in chosen:
            chosen[name] = slot
    return tuple(chosen.values())[:count]


def _paint_canyon(
    document: MapDocument,
    result: CanyonResult,
    palette: CanyonPalette,
    held: np.ndarray,
    seed: int,
) -> int:
    layers: np.ndarray = document.layers.copy()
    heights_world: np.ndarray = document.heights.astype(float) * document.height_scale
    cut_faces: np.ndarray = canyon_measurements.find_cut_face_vertices(
        heights_world, result.changed
    )
    editable: np.ndarray = (
        (result.changed | (result.rim_weathering > 0) | cut_faces)
        & ~held
        & ~protected_road_mask(document)
    )
    locked_slots: list[int] = [
        slot
        for slot in range(len(document.layer_names or ()))
        if fields.read_value(document, "terrain.layer_lock", {"slot": slot})
    ]
    editable &= ~np.isin(layers, locked_slots)
    rng: np.random.Generator = np.random.default_rng(seed)
    coverage: np.ndarray = np.maximum(
        result.rim_weathering,
        np.clip(
            (result.parent_world - result.heights_world) / PAINT_RIM_INCISE_WORLD, 0, 1
        ),
    )
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(layers.shape) * shaping.CELL
    rim_threshold: np.ndarray = canyon_generator.HALF_RATIO * (
        1
        + terrain_noise.value_noise(
            cols_world / PAINT_RIM_PATCH_SCALE_WORLD,
            rows_world / PAINT_RIM_PATCH_SCALE_WORLD,
            seed,
        )
    )
    editable &= (rim_threshold < coverage) | cut_faces
    patches: np.ndarray = terrain_noise.value_noise(
        cols_world / PAINT_PATCH_SCALE_WORLD, rows_world / PAINT_PATCH_SCALE_WORLD, seed
    )
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    steep: np.ndarray = slopes_degrees >= PAINT_ROCK_SLOPE_DEGREES
    wall: np.ndarray = (steep & result.changed) | cut_faces
    rock_weight: np.ndarray = paint_rules.claim_ratio(wall, PAINT_EDGE_BLEND_WORLD)
    blended_rock: np.ndarray = rng.random(layers.shape) < rock_weight
    selected_slots: np.ndarray
    if palette.rock_slots:
        # The strongest cliff-associated material covers tall risers; secondary rock belongs on gentler shoulders.
        selected_slots = np.asarray(palette.rock_slots)[
            np.where(
                slopes_degrees >= PAINT_CLIFF_MIN_SLOPE_DEGREES,
                0,
                len(palette.rock_slots) - 1,
            )
        ]
        selected_slots[cut_faces] = palette.rock_slots[0]
        rock: np.ndarray = editable & (wall | blended_rock)
        layers[rock] = selected_slots[rock]
    if palette.sediment_slots:
        # Depositional patches cross strata; selecting by elevation would paint contour stripes on the floor.
        selected_slots = np.asarray(palette.sediment_slots)[
            np.minimum(
                (
                    (patches + 1)
                    * canyon_generator.HALF_RATIO
                    * len(palette.sediment_slots)
                ).astype(int),
                len(palette.sediment_slots) - 1,
            )
        ]
        sediment: np.ndarray = (
            editable
            & result.changed
            & ~wall
            & ~blended_rock
            & (
                (slopes_degrees <= PAINT_SEDIMENT_MAX_SLOPE_DEGREES)
                | ((result.sediment | result.fans) & ~steep)
            )
        )
        layers[sediment] = selected_slots[sediment]
    if palette.debris_slots:
        selected_slots = np.asarray(palette.debris_slots)[
            result.layer_indices % len(palette.debris_slots)
        ]
        # Talus must not overwrite the shaded risers or the light, level bench tops.
        debris: np.ndarray = (
            editable
            & ~steep
            & ~cut_faces
            & (
                (result.talus & (slopes_degrees > PAINT_SEDIMENT_MAX_SLOPE_DEGREES))
                | (
                    (result.rim_weathering > 0)
                    & (rng.random(layers.shape) < PAINT_RIM_RUBBLE_SHARE_RATIO)
                )
            )
        )
        layers[debris] = selected_slots[debris]
    return document._apply_plane(
        "layers",
        slice(0, document.height),
        slice(0, document.width),
        layers,
        label=TITLE,
    )


def _store_canyon_network(
    document: MapDocument,
    result: CanyonResult,
    landform_class: str,
    parameters: CanyonParameters,
) -> str:
    name: str = mint_path_names(document, 1)[0]
    main: DrainageReach = result.reaches[0]
    path: paths.StoredPath = paths.StoredPath(
        name,
        tuple(map(tuple, main.points_world.tolist())),
        paths.Recipe(
            width=float(np.median(main.width_world)),
            carve=parameters.depth_world,
            bank=parameters.bench_width_world,
        ),
    )
    records: dict[str, CanyonRecord] = read_canyon_records(document)
    stored_along_world: np.ndarray = np.r_[
        0.0, np.cumsum(np.linalg.norm(np.diff(main.points_world, axis=0), axis=1))
    ]
    records[name] = {
        "landform_class": landform_class,
        "tributaries": [reach.points_world.tolist() for reach in result.reaches[1:]],
        # The stored polyline uses chord distances, so retain the same sampled crossing points.
        "narrows_along_world": np.interp(
            main.narrows_along_world, main.along_world, stored_along_world
        ).tolist(),
        "footprint_runs": census.encode_footprint_runs(result.changed),
    }
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[CANYON_RECORDS_KEY] = json.dumps(records)
    document.set_sidecar(
        replace(
            document.sidecar,
            paths=(*document.sidecar.paths, path),
            extra=tuple(extra.items()),
        ),
        label=TITLE,
    )
    return name


def report_crossing(site: CrossingSuggestion, path_name: str) -> CrossingReport:
    return {
        "tool": "place_bridge",
        "start": list(site.start),
        "end": list(site.end),
        "bank_heights": list(site.bank_heights_world),
        "channel": path_name,
        "width_at_deck_world": site.width_at_deck_world,
        "deck_height_world": site.deck_height_world,
        "approach_grade_degrees": site.approach_grade_degrees,
    }


def refuse_canyon_ford(
    document: MapDocument, points: tuple[tuple[float, float], ...], width_world: float
) -> None:
    records: dict[str, CanyonRecord] = read_canyon_records(document)
    if not records:
        return
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(points)
    ford: paths.PathField | None = paths.path_field(
        curve, arc, document.heights.shape, width_world
    )
    if ford is None:
        return
    for path in document.sidecar.paths:
        if path.name not in records or path.recipe.carve <= DEEP_FORD_LIMIT_WORLD:
            continue
        channel: DrainageReach = read_canyon_reach(document, path)
        cells: np.ndarray = np.rint(channel.points_world / shaping.CELL).astype(int)
        band: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
        band[ford.rows, ford.cols] = ford.inside
        if np.any(band[cells[:, 1], cells[:, 0]]):
            raise AgentToolError(
                "Ford would fill a deep generated canyon. Use its suggested place_bridge site or route through a tributary valley."
            )


def read_team_bases(context: AgentContext) -> np.ndarray | None:
    """The two team bases, from the stored layout plan's request else the placed team base markers; None unless
    exactly two are known."""
    from . import tools_layout, tools_reference

    stored: tools_layout.StoredLayoutPlan | None = cast(
        tools_layout.StoredLayoutPlan | None, context.document._agent_layout_plan
    )
    bases_world: np.ndarray = (
        np.asarray(stored.request.bases, dtype=float)
        if stored is not None
        else tools_reference.read_team_base_positions(context)
    )
    return bases_world if len(bases_world) == TEAM_BASE_COUNT else None


def measure_axis_sides(bases_world: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """Which side of the line from base 0 to base 1 each point lies on: the sign of the cross product."""
    axis_world: np.ndarray = bases_world[1] - bases_world[0]
    offsets_world: np.ndarray = points_world - bases_world[0]
    return np.sign(axis_world[0] * offsets_world[:, 1] - axis_world[1] * offsets_world[:, 0])


def report_narrow_sites(result: CanyonResult) -> list[NarrowSiteReport]:
    main: DrainageReach = result.reaches[0]

    def locate(along_world: float) -> list[int]:
        return [
            round(float(np.interp(along_world, main.along_world, main.points_world[:, axis])))
            for axis in range(main.points_world.shape[1])
        ]

    return [
        {
            "aimed_at": locate(placement.target_along_world),
            "at": None
            if placement.placed_along_world is None
            else locate(placement.placed_along_world),
            "slide_world": placement.slide_world,
        }
        for placement in result.narrow_placements
    ]


def list_narrow_warnings(
    sites: list[NarrowSiteReport], main: DrainageReach, bases_world: np.ndarray | None
) -> list[str]:
    """Narrows that slid from their aim, and all narrows on one flank of the line between the bases: an earlier desert test's
    narrows both fell north of it, so a lane on each deck came out 16.5-19.8% unfair and the lanes shared one deck."""
    warnings: list[str] = []
    for site in sites:
        slide_world: float | None = site["slide_world"]
        if slide_world is None:
            warnings.append(
                f"No bridge narrow fits within {canyon_generator.NARROW_MAX_SLIDE_WORLD:.0f} units along the "
                f"canyon of its aim at {site['aimed_at']}; pass crossing_points elsewhere."
            )
        elif abs(slide_world) > NARROW_SLIDE_WARNING_WORLD:
            warnings.append(
                f"The bridge narrow aimed at {site['aimed_at']} slid {abs(slide_world):.0f} units along the canyon "
                f"to {site['at']}: held ground, tributary beds or the bridge span ruled out nearer sites."
            )
    placed_world: np.ndarray = np.array(
        [site["at"] for site in sites if site["at"] is not None], dtype=float
    ).reshape(-1, canyon_generator.COORDINATE_DIMENSIONS)
    if bases_world is None or len(placed_world) < MIN_NARROWS_FOR_SIDE_CHECK:
        return warnings
    if len(set(measure_axis_sides(bases_world, placed_world))) > 1:
        return warnings
    course_sides: np.ndarray = measure_axis_sides(bases_world, main.points_world)
    side_changes: np.ndarray = np.flatnonzero(np.diff(course_sides) != 0)
    meeting: str = (
        f", which meets the canyon near {[round(value) for value in main.points_world[side_changes[0]]]}"
        if len(side_changes)
        else ""
    )
    warnings.append(
        f"All {len(placed_world)} bridge narrows stand on one side of the line between the bases "
        f"{[[round(value) for value in base] for base in bases_world]}{meeting}; a lane on the far flank must "
        "detour to a deck, so plans come out unfair. Pass crossing_points on both sides of that line."
    )
    return warnings


def refuse_straight_canyon_course(course: water_profile.ChannelCourse) -> None:
    """AgentToolError when the cut course falls under the natural channel floors find_regular_shapes judges by, so a
    ruler canyon is redrawn before relief, paint and bridges are built on it (found after paint, 32 steps
    undone)."""
    if not regularity.is_straight_channel_course(course):
        return
    raise AgentToolError(
        f"This canyon's course reads ruler straight: sinuosity {course.sinuosity_ratio:.2f} and a swing of "
        f"{course.excursion_chord_ratio:.0%} of its {course.chord_world:.0f} world-unit chord, under the shipped "
        f"natural floors {regularity.MIN_NATURAL_CHANNEL_SINUOSITY_RATIO:.2f} and "
        f"{regularity.MIN_NATURAL_CHANNEL_EXCURSION_CHORD_RATIO:.0%}. Nothing was changed; redraw points with one or "
        "two broad bends that swing the course well aside of the line between its ends."
    )


@dataclass(frozen=True)
class CutCanyon:
    """A generated canyon blended into the document's stored heights, not yet written."""

    result: CanyonResult
    course: water_profile.ChannelCourse
    window: shaping.Window
    heights: np.ndarray        # stored heights
    passability: np.ndarray    # slope codes reset round the cut, held ground kept


@dataclass(frozen=True)
class SealedPocket:
    """Ground a canyon cut off from both team bases (canyon_measurements.find_sealed_pockets)."""

    vertices: np.ndarray
    hectares: float
    seal_at: list[int] | None  # where the thinnest wall toward a base starts (layout_planner.find_seal_cell)


def _cut_canyon(
    context: AgentContext,
    arguments: GenerateCanyonArguments,
    parameters: CanyonParameters,
    held: np.ndarray,
    crossing_count: int,
    bridge_usable_span_world: float | None,
    dropped_tributary_numbers: frozenset[int],
) -> CutCanyon:
    """Generate the canyon generate_canyon was asked for, less the dropped tributaries, and blend it; AgentToolError
    when the generator refuses, the course reads ruler straight or the heights overflow storage."""
    document: MapDocument = context.document
    parent_world: np.ndarray = document.heights.astype(float) * document.height_scale
    landform_class: str = arguments["landform_class"]
    crossing_points: list[list[float]] | None = arguments.get("crossing_points")
    result: CanyonResult
    try:
        result = canyon_generator.generate_canyon(
            parent_world,
            np.asarray(arguments["points"]),
            landform_class,
            arguments["seed"],
            parameters,
            held,
            arguments.get("tributary_count", canyon_generator.TRIBUTARY_COUNT),
            crossing_count=crossing_count,
            bridge_usable_span_world=bridge_usable_span_world,
            narrow_points_world=None
            if crossing_points is None
            else np.asarray(crossing_points, dtype=float),
            play_area=reference.build_playable_mask(document),
            dropped_tributary_numbers=dropped_tributary_numbers,
        )
    except ValueError as error:
        if HELD_GROUND_REFUSAL_TEXT in str(error):
            raise AgentToolError(
                describe_held_ground_refusal(
                    context, np.asarray(arguments["points"], dtype=float), held
                )
            ) from error
        raise AgentToolError(str(error)) from error
    course: water_profile.ChannelCourse = regularity.measure_stored_channel_course(
        result.reaches[0].points_world, document.heights.shape
    )
    refuse_straight_canyon_course(course)
    heights: np.ndarray
    clamps: int
    window: shaping.Window = shaping.Window(
        slice(0, document.height),
        slice(0, document.width),
        result.changed.astype(np.float32),
        result.heights_world,
    )
    heights, clamps = shaping.blend(document.heights, window, document.height_scale)
    if clamps:
        raise AgentToolError(
            "Canyon exceeds TED height storage; reduce depth or raise the parent plateau"
        )
    passability: np.ndarray = slope_rule.reset_slope_codes(
        document.passability, heights
    )
    reset_region: np.ndarray = (
        relief_raster.grow_mask(result.changed, HOLD_HALO_CELLS) & ~held
    )
    passability[~reset_region] = document.passability[~reset_region]
    return CutCanyon(result, course, window, heights, passability)


def _find_sealed_pockets(context: AgentContext, cut: CutCanyon) -> list[SealedPocket]:
    """The pockets of at least MIN_REPORTED_SEALED_POCKET_HECTARES the cut would seal off from both team bases,
    judged on ground vehicles' crossable ground as place_bridge judges its banks; none before both bases stand."""
    bases_world: np.ndarray | None = read_team_bases(context)
    if bases_world is None:
        return []
    document: MapDocument = context.document
    assert document.passability is not None, "a land map carries a passability plane"
    playable: np.ndarray = reference.build_playable_mask(document)
    hubs: np.ndarray = np.logical_or.reduce(
        [
            tools_terrain._build_vertex_disc_mask(
                document.heights.shape, base, layout_planner.BASE_HUB_RADIUS_WORLD
            )
            for base in bases_world
        ]
    )
    mobility: str = tools_terrain.BRIDGE_CROSSING_CLASS
    crossable_before: np.ndarray = balance.crossable(document.passability, mobility) & playable
    crossable_after: np.ndarray = balance.crossable(cut.passability, mobility) & playable
    pocket_masks: list[np.ndarray] = canyon_measurements.find_sealed_pockets(
        crossable_before,
        crossable_after,
        cut.result.changed,
        hubs,
        math.ceil(MIN_REPORTED_SEALED_POCKET_HECTARES / VERTEX_HECTARES),
    )
    # The ground joined to a hub, as find_sealed_pockets reads it, is where a seal toward a base opens.
    labels: np.ndarray
    labels, _ = relief_raster.label_components(crossable_after | hubs)
    beyond: np.ndarray = np.isin(labels, sorted(set(labels[hubs].tolist()) - {0}))
    wall: np.ndarray = ~crossable_after & playable
    pockets: list[SealedPocket] = []
    for vertices in pocket_masks:
        seal: tuple[int, int] | None = layout_planner.find_seal_cell(wall, vertices, beyond)
        seal_at: list[int] | None = (
            None if seal is None else [round(seal[1] * shaping.CELL), round(seal[0] * shaping.CELL)]
        )
        pockets.append(
            SealedPocket(vertices, int(np.count_nonzero(vertices)) * VERTEX_HECTARES, seal_at)
        )
    return pockets


def _measure_oversized_sealed_hectares(pockets: list[SealedPocket]) -> float:
    return sum(
        pocket.hectares
        for pocket in pockets
        if pocket.hectares > MAX_TRIBUTARY_SEALED_HECTARES
    )


def _list_tributaries_nearest_first(result: CanyonResult, pockets: list[SealedPocket]) -> list[int]:
    """The tributary numbers (CanyonResult.tributary_numbers), nearest a pocket over MAX_TRIBUTARY_SEALED_HECTARES
    first, by the gap from its centreline to the pocket less its half width."""
    oversized: np.ndarray = np.logical_or.reduce(
        [pocket.vertices for pocket in pockets if pocket.hectares > MAX_TRIBUTARY_SEALED_HECTARES]
    )
    distance_world: np.ndarray = relief_raster.measure_distance_cells(oversized) * shaping.CELL
    gaps_world: list[float] = []
    for reach in result.reaches[1:]:
        cells: np.ndarray = np.clip(
            np.rint(reach.points_world / shaping.CELL).astype(int), 0, np.array(oversized.shape[::-1]) - 1
        )
        gaps_world.append(
            float(np.min(distance_world[cells[:, 1], cells[:, 0]] - reach.width_world * canyon_generator.HALF_RATIO))
        )
    return [number for _, number in sorted(zip(gaps_world, result.tributary_numbers))]


def _drop_sealing_tributaries(
    context: AgentContext, cut_with_dropped: Callable[[frozenset[int]], CutCanyon]
) -> tuple[CutCanyon, frozenset[int], list[SealedPocket]]:
    """The cut with the tributaries left out that sealed pockets over MAX_TRIBUTARY_SEALED_HECTARES off from both
    bases, their numbers and the
    cut's sealed pockets.
    Leaves out, nearest the pockets first, the first tributary whose loss shrinks that sealed ground, and repeats
    until none does: a pocket the main channel seals with the map edge or a massif no tributary drop opens."""
    dropped: frozenset[int] = frozenset()
    cut: CutCanyon = cut_with_dropped(dropped)
    pockets: list[SealedPocket] = _find_sealed_pockets(context, cut)
    sealed_hectares: float = _measure_oversized_sealed_hectares(pockets)
    while sealed_hectares > 0:
        opened: tuple[int, CutCanyon, list[SealedPocket]] | None = _find_opening_drop(
            context, cut_with_dropped, dropped, _list_tributaries_nearest_first(cut.result, pockets), sealed_hectares
        )
        if opened is None:
            return cut, dropped, pockets
        number, cut, pockets = opened
        dropped = dropped | {number}
        sealed_hectares = _measure_oversized_sealed_hectares(pockets)
    return cut, dropped, pockets


def _find_opening_drop(
    context: AgentContext,
    cut_with_dropped: Callable[[frozenset[int]], CutCanyon],
    dropped: frozenset[int],
    numbers: list[int],
    sealed_hectares: float,
) -> tuple[int, CutCanyon, list[SealedPocket]] | None:
    """The first of numbers whose drop, beside those dropped, seals less than sealed_hectares in oversized pockets,
    with that cut and its pockets; None when none does."""
    for number in numbers:
        trial: CutCanyon = cut_with_dropped(dropped | {number})
        trial_pockets: list[SealedPocket] = _find_sealed_pockets(context, trial)
        if _measure_oversized_sealed_hectares(trial_pockets) < sealed_hectares:
            return number, trial, trial_pockets
    return None


def _drop_cut_off_crossings(
    context: AgentContext, crossings: tuple[CrossingSuggestion, ...]
) -> tuple[list[CrossingSuggestion], list[str]]:
    """The suggested crossings whose ramp feet, a default approach out from each bank, reach a team base by ground
    (place_bridge's cut-off bank check), and a warning per crossing dropped: an earlier desert test's second suggestion landed
    its far ramp in a pocket between the gorge and a tributary."""
    reached: list[CrossingSuggestion] = []
    warnings: list[str] = []
    for site in crossings:
        start_world: np.ndarray = np.asarray(site.start, dtype=float)
        end_world: np.ndarray = np.asarray(site.end, dtype=float)
        outward: np.ndarray = (end_world - start_world) / np.linalg.norm(end_world - start_world)
        ramp_feet: tuple[np.ndarray, np.ndarray] = (
            start_world - outward * tools_terrain.DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD,
            end_world + outward * tools_terrain.DEFAULT_BRIDGE_APPROACH_LENGTH_WORLD,
        )
        foot_warnings: list[str] = tools_terrain._list_cut_off_bank_warnings(context, ramp_feet)
        if not foot_warnings:
            reached.append(site)
            continue
        span: str = f"{[round(value) for value in site.start]}-{[round(value) for value in site.end]}"
        warnings.append(f"Dropped the suggested crossing {span}: {' '.join(foot_warnings)}")
    return reached, warnings


def _list_sealed_ground_warnings(
    pockets: list[SealedPocket], dropped_tributary_numbers: frozenset[int]
) -> list[str]:
    warnings: list[str] = []
    if dropped_tributary_numbers:
        warnings.append(
            f"Left out {len(dropped_tributary_numbers)} tributaries that sealed ground off from both bases "
            f"(over {MAX_TRIBUTARY_SEALED_HECTARES:g} ha)."
        )
    for pocket in pockets:
        if pocket.hectares > MAX_TRIBUTARY_SEALED_HECTARES:
            warnings.append(
                f"The canyon seals {pocket.hectares:.1f} ha off from both bases (thinnest wall at "
                f"{pocket.seal_at}); undo and redraw the channel so it does not close ground against the map edge "
                "or a massif."
            )
    return warnings


def generate_canyon(context: AgentContext, arguments: GenerateCanyonArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    landform_class: str = arguments["landform_class"]
    prepared: CanyonReference = _PREPARED_CANYON_REFERENCES.pop(document)
    reference_document: MapDocument | None = prepared.document
    parameters: CanyonParameters = canyon_generator.choose_class_parameters(
        landform_class, prepared.playable_height_range_world
    )
    parameters = replace(
        parameters,
        depth_world=arguments.get("depth_world", parameters.depth_world),
        floor_width_world=arguments.get(
            "floor_width_world", parameters.floor_width_world
        ),
        layer_thickness_world=arguments.get(
            "layer_thickness_world", parameters.layer_thickness_world
        ),
        bench_width_world=arguments.get(
            "bench_width_world", parameters.bench_width_world
        ),
    )
    held: np.ndarray = build_canyon_holds(context)
    palette: CanyonPalette = choose_canyon_palette(document, reference_document)
    parent_world: np.ndarray = document.heights.astype(float) * document.height_scale
    crossing_points: list[list[float]] | None = arguments.get("crossing_points")
    crossing_count: int = arguments.get(
        "crossing_count",
        canyon_generator.DEFAULT_CROSSING_COUNT
        if crossing_points is None
        else len(crossing_points),
    )
    bridge: tools_terrain.BridgeMeasurement | None = (
        tools_terrain.find_widest_accepted_bridge(context) if crossing_count else None
    )
    bridge_usable_span_world: float | None = (
        bridge.usable_span_world_units if bridge else None
    )
    cut_with_dropped: Callable[[frozenset[int]], CutCanyon] = partial(
        _cut_canyon, context, arguments, parameters, held, crossing_count, bridge_usable_span_world
    )
    cut: CutCanyon
    dropped_tributary_numbers: frozenset[int]
    sealed_pockets: list[SealedPocket]
    cut, dropped_tributary_numbers, sealed_pockets = _drop_sealing_tributaries(context, cut_with_dropped)
    result: CanyonResult = cut.result
    course: water_profile.ChannelCourse = cut.course
    window: shaping.Window = cut.window
    heights: np.ndarray = cut.heights
    passability: np.ndarray = cut.passability
    with document.agent_step(f"Agent: {TITLE}"):
        disabled_unintended_water: bool = _disable_unintended_canyon_water(
            document, reference_document
        )
        changed: int = document.apply_shape(
            window.rows,
            window.cols,
            heights,
            label=TITLE,
            passability=passability,
            offsets=document.ground_offsets(),
        )
        before_layers: np.ndarray = document.layers.copy()
        painted: int = _paint_canyon(document, result, palette, held, arguments["seed"])
        path_name: str = _store_canyon_network(
            document, result, landform_class, parameters
        )
    actual_world: np.ndarray = document.heights.astype(float) * document.height_scale
    checks: list[dict[str, object]] = [
        asdict(
            canyon_measurements.summarize_sections(
                canyon_measurements.measure_sections(actual_world, reach, parent_world)
            )
        )
        for reach in result.reaches
    ]
    crossings: tuple[CrossingSuggestion, ...] = canyon_measurements.suggest_crossings(
        actual_world, result.reaches[0], parent_world, bridge_usable_span_world
    )
    # Exact float membership holds because measure_sections passes the stored narrow positions through unchanged.
    narrows: list[CrossingSuggestion] = [
        site
        for site in crossings
        if site.along_world in result.reaches[0].narrows_along_world
    ]
    warnings: list[str] = list(result.warnings)
    if crossing_count and bridge_usable_span_world is None:
        warnings.append(
            "No bridge narrows were made: no accepted bridge has a measurable usable span."
        )
    elif len(narrows) < crossing_count:
        warnings.append(
            "Some bridge narrows could not fit the usable span, end margins, held ground or tributary beds."
        )
    reached_crossings: list[CrossingSuggestion]
    cut_off_warnings: list[str]
    reached_crossings, cut_off_warnings = _drop_cut_off_crossings(context, crossings)
    warnings.extend(cut_off_warnings)
    warnings.extend(_list_sealed_ground_warnings(sealed_pockets, dropped_tributary_numbers))
    narrow_sites: list[NarrowSiteReport] = report_narrow_sites(result)
    warnings.extend(
        list_narrow_warnings(narrow_sites, result.reaches[0], read_team_bases(context))
    )
    if result.drawn_straight_reach_world > canyon_generator.MAX_CANYON_STRAIGHT_REACH_WORLD:
        warnings.append(
            f"The drawn channel runs straight for {result.drawn_straight_reach_world:.0f} world units, past the "
            f"{canyon_generator.MAX_CANYON_STRAIGHT_REACH_WORLD:.0f}-unit ceiling of natural channels; river meanders "
            "were added, keeping its ends. Stored points show the bent centreline."
        )
    if regularity.has_long_straight_reach(course):
        warnings.append(
            f"One reach of this canyon runs straight for {course.longest_straight_reach_world:.0f} world units, "
            f"past the {water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD:.0f}-unit ceiling of shipped rivers; undo it "
            "and generate again with a bend in that reach."
        )
    if result.centreline_adjusted:
        warnings.append(
            "Channel bends were smoothed or simplified to fit the terrain grid, or shifted toward lower saddles within the channel band; stored points show the adjusted centreline."
        )
    if not palette.rock_slots or not palette.sediment_slots:
        warnings.append(
            "Missing unlocked rock or sediment texture roles; unavailable causes kept their existing paint."
        )
    if len(result.reaches) - 1 + len(dropped_tributary_numbers) < arguments.get(
        "tributary_count", canyon_generator.TRIBUTARY_COUNT
    ):
        warnings.append(
            "Some tributaries did not fit around reservations or map boundaries."
        )
    rock_names: set[str] = {
        document.layer_names[slot].casefold() for slot in palette.rock_slots
    }
    return ToolResult(
        f"Generated {landform_class}: {changed} terrain and {painted} paint changes",
        {
            "changed": changed,
            "painted": painted,
            "disabled_unintended_water": disabled_unintended_water,
            "path": path_name,
            "parameters": asdict(parameters),
            "size": asdict(result.size),
            "centreline_adjusted": result.centreline_adjusted,
            "course": regularity.describe_channel_course(course),
            "drawn_straight_reach_world": result.drawn_straight_reach_world,
            "longest_straight_reach_world": result.longest_straight_reach_world,
            "max_natural_straight_reach_world": canyon_generator.MAX_CANYON_STRAIGHT_REACH_WORLD,
            "reach_checks": checks,
            "rim_outline": asdict(
                canyon_measurements.measure_rim_outline(
                    parent_world - actual_world
                    > canyon_measurements.RIM_OUTLINE_INCISE_WORLD
                )
            ),
            "outlet_shape": asdict(
                canyon_measurements.measure_outlet_shape(result, actual_world)
            ),
            "paint_contrast": asdict(
                canyon_measurements.measure_paint_contrast(
                    result, actual_world, document.layers, palette.rock_slots, held
                )
            ),
            "paint_by_slope": [
                asdict(band)
                for band in canyon_measurements.measure_paint_by_slope(
                    slope_rule.slope_plane(document.heights),
                    document.layers,
                    tuple(document.layer_names),
                    palette.rock_slots,
                    result.changed & ~held,
                )
            ],
            "reference_paint_by_slope": [
                asdict(band)
                for band in canyon_measurements.measure_paint_by_slope(
                    slope_rule.slope_plane(reference_document.heights),
                    reference_document.layers,
                    tuple(reference_document.layer_names),
                    tuple(
                        slot
                        for slot, name in enumerate(reference_document.layer_names)
                        if name.casefold() in rock_names
                    ),
                    np.ones(reference_document.heights.shape, dtype=bool),
                )
            ]
            if reference_document is not None
            else [],
            "unpainted_cut_face_vertices": int(
                np.count_nonzero(
                    canyon_measurements.find_cut_face_vertices(
                        actual_world, result.changed
                    )
                    & ~held
                    & ~np.isin(document.layers, palette.rock_slots)
                )
            ),
            "tributary_shapes": [
                asdict(item)
                for item in canyon_measurements.measure_tributary_shapes(
                    result, actual_world
                )
            ],
            "bench_width_variation_ratio": canyon_measurements.measure_bench_width_variation(
                result, actual_world
            ),
            "rim_paint_coverage_ratio": canyon_measurements.measure_rim_paint_coverage(
                result.changed, before_layers, document.layers, held
            ),
            "bench_persistence_ratio": canyon_measurements.measure_bench_persistence(
                result, actual_world
            ),
            "tributaries_connected": canyon_measurements.measure_tributary_connectivity(
                result, actual_world
            ),
            "tributary_count": len(result.reaches) - 1,
            "remnant_count": result.remnant_count,
            "layers": [asdict(layer) for layer in result.layers],
            "reserved_vertices": int(held.sum()),
            "bridge_usable_span_world": bridge_usable_span_world,
            "narrows": {
                "count": len(narrows),
                "widths_at_deck_world": [site.width_at_deck_world for site in narrows],
                "sites": narrow_sites,
            },
            "suggested_crossings": [
                report_crossing(site, path_name) for site in reached_crossings
            ],
            "sealed_pockets": [
                SealedPocketReport(hectares=round(pocket.hectares, 2), seal_at=pocket.seal_at)
                for pocket in sealed_pockets
            ],
            "warnings": warnings,
            "ford_fill_vertices": 0,
        },
    )


class _GenerateCanyonArgumentsRequired(TypedDict):
    """The keys generate_canyon's schema requires."""
    landform_class: Literal["broad_desert_valley", "narrow_bedrock_gorge", "stepped_canyon"]
    points: list[list[float]]
    seed: int


class GenerateCanyonArguments(_GenerateCanyonArgumentsRequired, total=False):
    """The generate_canyon tool's optional arguments, over the required base (schema in register_canyon_tools)."""
    depth_world: float
    floor_width_world: float
    layer_thickness_world: float
    bench_width_world: float
    crossing_count: int
    crossing_points: list[list[float]]
    tributary_count: int


def register_canyon_tools() -> None:
    register(
        ToolSpec(
            "generate_canyon",
            TITLE,
            "Cut a broad_desert_valley, narrow_bedrock_gorge or stepped_canyon into current terrain using shared strata, "
            "a descending main channel and seeded tributaries. Last point must be a map-edge outlet. Keeps base plates, "
            "objects, planned routes and protected ground. Reports measured bridge sites; never fills a ford. "
            "Leaves bridgeable narrows at suggested crossings so the canyon can stay deep and wide; "
            "crossing_points aims them, and narrows.sites says where each was aimed and cut. "
            "A course running straight past shipped rivers' longest straight reach gets river meanders added; "
            "longest_straight_reach_world reports the cut centreline at any heading, and course the numbers "
            "find_regular_shapes judges it by; a course under the natural sinuosity or swing floors is refused. "
            "Use before final plan_layout; roads can seek tributary valleys, and bridges must be placed separately.",
            {
                "type": "object",
                "properties": {
                    "landform_class": {
                        "type": "string",
                        "enum": list(canyon_generator.CLASS_DEFAULTS),
                    },
                    "points": {
                        "type": "array",
                        "minItems": MIN_CHANNEL_POINTS,
                        "items": POINT,
                    },
                    "seed": {"type": "integer", "minimum": 0},
                    "depth_world": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": MAX_DEPTH_WORLD,
                    },
                    "floor_width_world": {
                        "type": "number",
                        "minimum": shaping.CELL,
                        "maximum": MAX_FLOOR_WIDTH_WORLD,
                    },
                    "layer_thickness_world": {
                        "type": "number",
                        "minimum": shaping.CELL,
                        "maximum": MAX_DEPTH_WORLD,
                    },
                    "bench_width_world": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": MAX_FLOOR_WIDTH_WORLD,
                    },
                    "crossing_count": {
                        "type": "integer",
                        "minimum": 0,
                        "description": f"Number of bridge narrows (default {canyon_generator.DEFAULT_CROSSING_COUNT}); 0 disables them.",
                    },
                    "crossing_points": {
                        "type": "array",
                        "minItems": 1,
                        "items": POINT,
                        "description": "Aim one bridge narrow near each point on the course instead of spreading them evenly.",
                    },
                    "tributary_count": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_TRIBUTARIES,
                    },
                },
                "required": ["landform_class", "points", "seed"],
                "additionalProperties": False,
            },
            True,
            generate_canyon,
            transaction="own",
            prepare=_prepare_generate_canyon,
        )
    )
