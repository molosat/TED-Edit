"""place_rock_shelves: short bent steep-faced ridges, dark rock on the face and a rock or tree anchor at its foot.

Owns the shelf shape, its face paint, its foot dressing and the budgets that stop it at the planet reference's
playable steep share and fine relief; the height, paint and object writes go through the existing agent terrain, paint and document
placement code. It does not measure shelves for review (census does).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from weakref import WeakKeyDictionary

import numpy as np

from tededit import fields, paths, shaping, slope_rule, terrain_noise
from tededit.agent.authoring import district, landmarks, relief_profile, relief_raster
from tededit.document import MapDocument
from tededit.templates import TemplateChoice

from . import bridge_decks, census, playability, reference, regularity, tools_relief
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_objects import TREE_NAME_PARTS, ReferenceDressing, learn_reference_dressing, measure_model_reach_world
from .tools_paint import paint_texture
from .tools_terrain import (KEPT_GROUND_FADE_WORLD, POLYGON, _apply_window, _measure_kept_ground_ratio,
                            hold_kept_ground, polygon_points, read_generated_heaps, require_land)

# Steep components of 4-120 cells per 100 hectares of playable ground on each shipped land skirmish map
# (the design notes recorded test results, W10-terrain); the median covers planets without a shipped map.
REFERENCE_SHELVES_PER_100_HECTARES: dict[str, float] = {
    "alderaan": 2.2, "bespin": 0.3, "bothawui": 1.4, "corellia": 2.2, "dagobah": 6.5, "dantooine": 2.4,
    "dathomir": 1.6, "endor": 2.3, "felucia": 0.3, "geonosis": 1.8, "honoghr": 1.5, "hoth": 2.4, "hypori": 0.9,
    "kamino": 0.1, "kessel": 0.3, "mandalore": 0.8, "naboo": 0.8, "polus": 1.7, "ryloth": 1.2,
    "saleucami": 1.6, "shola": 1.3, "tatooine": 3.5, "utapau": 0.7, "yavin": 2.6,
}
DEFAULT_SHELVES_PER_100_HECTARES = 1.6
# an earlier run accepted count 65 on Endor and reached 6.4 per 100 ha against 2.3. The densest shipped map (Dagobah 6.5)
# is 1.9 times the next (Tatooine 3.5), so twice the planet reference already passes every step in the shipped
# spread; nothing may pass the densest shipped map.
SHELF_MAX_REFERENCE_RATIO = 2.0
SHELF_MAX_SHIPPED_PER_100_HECTARES = max(REFERENCE_SHELVES_PER_100_HECTARES.values())
SQUARE_METRES_PER_HECTARE = 10_000.0
HECTARES_PER_DENSITY_UNIT = 100.0
SHELF_MIN_CELLS = 4
SHELF_MAX_CELLS = 120
# Shelf shape (report r28 C7): bent ridges 150-400 long and 25-45 high with one steep face.
SHELF_MIN_LENGTH_WORLD = 150.0
SHELF_MAX_LENGTH_WORLD = 400.0
SHELF_MIN_AMPLITUDE_WORLD = 25.0
SHELF_MAX_AMPLITUDE_WORLD = 45.0
SHELF_BEND_RATIO = 0.25
SHELF_FACE_WIDTH_WORLD = 40.0
# The back slope stays under the 25-degree steep band at the highest amplitude, so only the face reads steep.
SHELF_BACK_WIDTH_WORLD = 160.0
SHELF_END_TAPER_RATIO = 0.25
SHELF_EDGE_ROUGHNESS_RATIO = 0.5
SHELF_FACE_JITTER_WORLD = 30.0
SHELF_MIN_SPACING_WORLD = 250.0
SHELF_PLACEMENT_ATTEMPTS_PER_SHELF = 40
# Shelves stay off ground the relief tools hold (plates, roads, carved corridors).
SHELF_MAX_KEPT_GROUND_RATIO = 0.5
# Generated massifs reach this many cells past their mask with their softened feet; steep ground there is theirs.
SHELF_HEAP_CLEARANCE_STEPS = 4
# A shelf's steep face stands at its crest and its back slope falls away this far beyond it (_build_shelf_window):
# how far a shelf reshapes the ground past its steep face.
SHELF_REACH_CELLS: int = round(SHELF_BACK_WIDTH_WORLD / shaping.CELL)
SHELF_ROCK_BLEND_WORLD = 20.0
SHELF_PAINT_MARGIN_WORLD = 20.0
# Foot dressing: one anchor and a small cluster of props a little beyond the face.
SHELF_FOOT_OFFSET_WORLD = 30.0
SHELF_FOOT_JITTER_WORLD = 25.0
SHELF_MIN_CLUSTER_PROPS = 3
SHELF_MAX_CLUSTER_PROPS = 8
FULL_TURN_DEGREES = 360.0
SMOOTH_CUBIC = 3.0
SMOOTH_QUADRATIC = 2.0
HALF_RATIO = 0.5
# The foot dressing takes at most this many of the planet reference's rock types, most placed first.
REFERENCE_ROCK_TYPE_COUNT = 4
# shelves anchored with every tree in the catalogue (Felucia, Endor and Tatooine trees, snow pines,
# story props) and desert boulders; the agent replaced 133 by hand. The dressing now takes the planet reference's own
# types, and the family pool it falls back to drops other planets' names, story props and other climates' types.
# Campaign mission props carry their mission's prefix (UM05_PROP_WOOKTREE, EM09_...).
STORY_PROP_NAME_PATTERN = re.compile(r"^[A-Z]{1,2}M\d{2}_")
# Planets without a shipped land skirmish map (so not in landmarks.PLANET_FAMILIES) whose props carry their name.
OTHER_PLANET_NAME_PARTS: tuple[str, ...] = ("KASHYY", "WOOKIE", "YSALAMIRI", "MYRKR")
# Words in a type's name or editor category that tie it to one family's climate (PROP_TREE_PINESNOW00, Prop_Desert).
FAMILY_CLIMATE_WORDS: dict[str, tuple[str, ...]] = {
    landmarks.FAMILY_ARID: ("DESERT", "SAND"), landmarks.FAMILY_FROZEN: ("SNOW", "ICE"),
    landmarks.FAMILY_SWAMP: ("SWAMP",), landmarks.FAMILY_VOLCANIC: ("VOLCAN", "LAVA")}
REFLECTION_NAME_PART = "REFLECTION"
NEIGHBOUR_OFFSETS: tuple[tuple[int, int], ...] = (
    (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
# The learned steep share already holds the reference's shelves, and generated massifs spend it first, so shelves
# stop once the map's playable steep share (outside carved channels) reaches the reference's (30 shelves
# over a fresh relief and a canyon left the steep share at 0.172 against the reference's 0.087). They also stop at the
# reference's fine relief RMS: an earlier forest test's relief alone matched Endor's (3.54 against 3.59) and its shelves added
# 1.1; read on the open ground off the massifs on both sides (measure_shelf_ground_fine_relief_rms_world). Per open
# document, read by the prepare hook (None without a planet reference); never serialized.
_SHELF_BUDGETS: WeakKeyDictionary[MapDocument, ShelfBudget | None] = WeakKeyDictionary()


@dataclass(frozen=True)
class ShelfBudget:
    """The planet reference's levels place_rock_shelves stops at."""
    playable_steep_share: float
    fine_relief_rms_world: float


@dataclass(frozen=True)
class ShelfDensity:
    shelf_count: int
    shelves_per_100_hectares: float
    steep_share_in_shelves: float


@dataclass(frozen=True)
class Shelf:
    points: tuple[tuple[float, float], ...]
    centre: tuple[float, float]
    amplitude_world: float
    # +1 puts the steep face on the left of the centreline's direction of travel, -1 on the right.
    steep_side: int


@dataclass(frozen=True)
class FootDressing:
    anchors: tuple[TemplateChoice, ...]
    cluster: tuple[TemplateChoice, ...]
    # The planet reference's count per playable hectare of each anchor tree type, which caps it
    # (measure_tree_anchor_budgets).
    anchor_trees_per_hectare: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ReferenceTypes:
    """What the planet's reference maps place, as the foot dressing draws on it."""
    placed_names: frozenset[str]
    rocks: tuple[TemplateChoice, ...]
    # Each reference tree type (upper case) by count per playable hectare; empty without a learned reference.
    trees_per_hectare: dict[str, float] = field(default_factory=dict)


def _find_free_components(region: np.ndarray, excluded: np.ndarray) -> list[list[tuple[int, int]]]:
    """The cells of each 8-connected component of region that holds no excluded cell."""
    seen: np.ndarray = np.zeros(region.shape, dtype=bool)
    components: list[list[tuple[int, int]]] = []
    for start in zip(*np.nonzero(region)):
        if seen[start]:
            continue
        seen[start] = True
        frontier: list[tuple[int, int]] = [start]
        cells: list[tuple[int, int]] = []
        is_excluded: bool = False
        while frontier:
            row, col = frontier.pop()
            cells.append((row, col))
            is_excluded |= bool(excluded[row, col])
            for row_step, col_step in NEIGHBOUR_OFFSETS:
                neighbour: tuple[int, int] = (row + row_step, col + col_step)
                is_on_map: bool = 0 <= neighbour[0] < region.shape[0] and 0 <= neighbour[1] < region.shape[1]
                if is_on_map and region[neighbour] and not seen[neighbour]:
                    seen[neighbour] = True
                    frontier.append(neighbour)
        if not is_excluded:
            components.append(cells)
    return components


def _find_generated_heap_ground(document: MapDocument) -> np.ndarray:
    """The massifs shape_reference_relief generated, grown by SHELF_HEAP_CLEARANCE_STEPS; none before it ran."""
    heaps: np.ndarray | None = read_generated_heaps(document)
    if heaps is None:
        return np.zeros(document.heights.shape, dtype=bool)
    return relief_raster.grow_mask(heaps, SHELF_HEAP_CLEARANCE_STEPS)


def measure_shelf_density(document: MapDocument, area: np.ndarray | None = None) -> ShelfDensity:
    """Free-standing steep components of SHELF_MIN_CELLS-SHELF_MAX_CELLS cells per 100 hectares of playable ground
    (within area).

    The density was calibrated on shipped maps, whose steep pieces stand free; the steep faces of generated massifs
    are relief, not shelves, so steep
    components touching them are left out.
    """
    playable: np.ndarray = census._build_rim_playable_mask(document)
    if area is not None:
        playable &= area
    sizes: np.ndarray = np.asarray([len(component) for component in _find_free_steep_components(document, playable)],
                                   dtype=np.int64)
    is_shelf: np.ndarray = (sizes >= SHELF_MIN_CELLS) & (sizes <= SHELF_MAX_CELLS)
    hectares: float = float(np.count_nonzero(playable)) * shaping.CELL ** 2 / SQUARE_METRES_PER_HECTARE
    density: float = float(np.count_nonzero(is_shelf)) / hectares * HECTARES_PER_DENSITY_UNIT if hectares else 0.0
    steep_share: float = float(sizes[is_shelf].sum() / sizes.sum()) if sizes.size else 0.0
    return ShelfDensity(int(np.count_nonzero(is_shelf)), density, steep_share)


def _find_free_steep_components(document: MapDocument, playable: np.ndarray) -> list[list[tuple[int, int]]]:
    steep: np.ndarray = (slope_rule.slope_plane(document.heights) >= reference.STEEP_SLOPE_MIN_DEGREES) & playable
    return _find_free_components(steep, _find_generated_heap_ground(document))


def _read_reference_density(document: MapDocument) -> float:
    planet: str = str(fields.read_value(document, "map.planet_name") or "").strip().casefold()
    return REFERENCE_SHELVES_PER_100_HECTARES.get(planet, DEFAULT_SHELVES_PER_100_HECTARES)


def refuse_dense_shelves(document: MapDocument, arguments: dict[str, object], before: ShelfDensity,
                         hectares: float) -> None:
    """Raise when an explicit count or density would pass the planet reference by SHELF_MAX_REFERENCE_RATIO."""
    if "count" not in arguments and "shelves_per_100_hectares" not in arguments:
        return
    reference_density: float = _read_reference_density(document)
    limit_density: float = min(reference_density * SHELF_MAX_REFERENCE_RATIO, SHELF_MAX_SHIPPED_PER_100_HECTARES)
    if "shelves_per_100_hectares" in arguments:
        requested_density: float = float(arguments["shelves_per_100_hectares"])
    else:
        shelf_count: int = before.shelf_count + int(arguments["count"])
        requested_density = shelf_count / hectares * HECTARES_PER_DENSITY_UNIT if hectares else math.inf
    if requested_density <= limit_density:
        return
    raise AgentToolError(
        f"That would reach {requested_density:.1f} shelves per 100 ha; the planet reference is {reference_density:g} "
        f"and the limit is {limit_density:.1f} ({SHELF_MAX_REFERENCE_RATIO:g} x reference, at most the densest "
        f"shipped map's {SHELF_MAX_SHIPPED_PER_100_HECTARES:g}). Omit count to top up to the reference.")


def _choose_shelf(rng: np.random.Generator, candidates: np.ndarray, centres: list[tuple[float, float]]) -> Shelf | None:
    """A bent shelf whose ends and middle lie on candidate ground, clear of earlier shelves; None when none fits."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(candidates)
    for _ in range(SHELF_PLACEMENT_ATTEMPTS_PER_SHELF):
        pick: int = int(rng.integers(len(rows)))
        centre: np.ndarray = np.array((cols[pick], rows[pick]), dtype=np.float64) * shaping.CELL
        if any(np.linalg.norm(centre - np.asarray(other)) < SHELF_MIN_SPACING_WORLD for other in centres):
            continue
        length_world: float = float(rng.uniform(SHELF_MIN_LENGTH_WORLD, SHELF_MAX_LENGTH_WORLD))
        heading_radians: float = float(rng.uniform(0.0, 2.0 * math.pi))
        along: np.ndarray = np.array((math.cos(heading_radians), math.sin(heading_radians)))
        across: np.ndarray = np.array((-along[1], along[0]))
        bend_world: float = float(rng.uniform(-1.0, 1.0)) * SHELF_BEND_RATIO * length_world
        points: np.ndarray = np.array((centre - along * length_world * HALF_RATIO, centre + across * bend_world,
                                       centre + along * length_world * HALF_RATIO))
        cells: np.ndarray = np.rint(points / shaping.CELL).astype(int)
        is_on_map: bool = bool(np.all(cells >= 0) and np.all(cells[:, 0] < candidates.shape[1])
                               and np.all(cells[:, 1] < candidates.shape[0]))
        if not is_on_map or not np.all(candidates[cells[:, 1], cells[:, 0]]):
            continue
        return Shelf(tuple(map(tuple, points)), (float(centre[0]), float(centre[1])),
                     float(rng.uniform(SHELF_MIN_AMPLITUDE_WORLD, SHELF_MAX_AMPLITUDE_WORLD)), int(rng.choice((-1, 1))))
    return None


def _smoothstep(ratio: np.ndarray) -> np.ndarray:
    clipped: np.ndarray = np.clip(ratio, 0.0, 1.0)
    return clipped * clipped * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * clipped)


def _build_shelf_window(document: MapDocument, shelf: Shelf, seed: int) -> shaping.Window | None:
    """Crest on the bent centreline, a steep face on the steep side and a gentle back, tapering at both ends."""
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(shelf.points)
    reach_world: float = SHELF_BACK_WIDTH_WORLD + SHELF_FACE_WIDTH_WORLD + SHELF_FACE_JITTER_WORLD
    field: paths.PathField | None = paths.path_field(curve, arc, document.heights.shape, reach_world)
    if field is None:
        return None
    # Edge roughness moves the face in and out along the shelf so it never reads as a ruled line.
    jitter_world: np.ndarray = (SHELF_EDGE_ROUGHNESS_RATIO * SHELF_FACE_JITTER_WORLD
                                * terrain_noise.fbm_1d(field.along, SHELF_MIN_LENGTH_WORLD, seed))
    # Vertices outside the reach carry an infinite distance; clamp it so the profile stays finite there.
    distance_world: np.ndarray = np.minimum(field.distance, reach_world)
    toward_face_world: np.ndarray = shelf.steep_side * field.side * distance_world - jitter_world
    face_ratio: np.ndarray = np.clip(1.0 - toward_face_world / SHELF_FACE_WIDTH_WORLD, 0.0, 1.0)
    back_ratio: np.ndarray = _smoothstep(1.0 + toward_face_world / SHELF_BACK_WIDTH_WORLD)
    profile: np.ndarray = np.where(toward_face_world >= 0, face_ratio, back_ratio)
    end_distance_world: np.ndarray = np.minimum(field.along, arc[-1] - field.along)
    taper: np.ndarray = _smoothstep(end_distance_world / (arc[-1] * SHELF_END_TAPER_RATIO))
    base_world: np.ndarray = document.heights[field.rows, field.cols].astype(np.float64) * document.height_scale
    weight: np.ndarray = (field.inside & (profile * taper > 0)).astype(np.float32)
    return shaping.Window(field.rows, field.cols, weight, base_world + shelf.amplitude_world * profile * taper)


def _footprint_polygon(shelf: Shelf) -> list[list[float]]:
    curve: np.ndarray
    curve, _arc = paths.curve_of(shelf.points)
    reach_world: float = SHELF_FACE_WIDTH_WORLD + SHELF_FACE_JITTER_WORLD + SHELF_PAINT_MARGIN_WORLD
    face_edge: np.ndarray = paths.offset_polyline(curve, shelf.steep_side * reach_world)
    crest_edge: np.ndarray = paths.offset_polyline(curve, -shelf.steep_side * SHELF_PAINT_MARGIN_WORLD)
    return np.vstack((face_edge, crest_edge[::-1])).tolist()


def _read_foot_dressing(context: AgentContext) -> FootDressing:
    """The planet-family rock forms (on temperate planets, trees) that the planet reference places as anchors, else its
    own rock types, and those rock types as the cluster; a side the reference cannot fill takes the family pool kept
    to this planet (select_planet_types)."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    family: str | None = landmarks.family_for_planet(planet)
    available: dict[str, TemplateChoice] = {choice.name.upper(): choice for choice in context.provider.choices()}
    recipes: tuple[landmarks.LandmarkRecipe, ...] = landmarks.recipes_for_family(family) if family else ()
    rock_recipes: list[landmarks.LandmarkRecipe] = [recipe for recipe in recipes if recipe.kind == "rock_formation"]
    anchor_names: list[str] = [name.upper() for recipe in rock_recipes for name in recipe.centre_types]
    cluster_names: list[str] = [name.upper() for recipe in rock_recipes for name in recipe.satellite_types]
    if family == landmarks.FAMILY_TEMPERATE:
        anchor_names = sorted(name for name in available if any(part in name for part in TREE_NAME_PARTS))
    own: ReferenceTypes = _read_reference_types(context, planet, available)
    own_anchors: tuple[TemplateChoice, ...] = tuple(available[name] for name in anchor_names
                                                    if name in own.placed_names and name in available)
    anchors: tuple[TemplateChoice, ...] = (
        own_anchors or own.rocks or select_planet_types(context, planet, family, anchor_names, available))
    cluster: tuple[TemplateChoice, ...] = own.rocks or select_planet_types(context, planet, family, cluster_names,
                                                                         available)
    anchor_trees_per_hectare: dict[str, float] = {choice.name.upper(): own.trees_per_hectare[choice.name.upper()]
                                                  for choice in anchors if choice.name.upper() in own.trees_per_hectare}
    return FootDressing(anchors, cluster, anchor_trees_per_hectare)


def select_planet_types(context: AgentContext, planet: str, family: str | None, names: list[str],
                      available: dict[str, TemplateChoice]) -> tuple[TemplateChoice, ...]:
    """The catalogued names that carry no other planet's name, no story mission prefix and no other family's climate
    word in their name or editor category."""
    other_planets: list[str] = [name.upper() for name in landmarks.PLANET_FAMILIES if name != planet.casefold()]
    foreign_parts: tuple[str, ...] = (*other_planets, *OTHER_PLANET_NAME_PARTS)
    other_climate_words: tuple[str, ...] = tuple(word for climate, words in FAMILY_CLIMATE_WORDS.items()
                                                 if climate != family for word in words)
    kept: list[TemplateChoice] = []
    for name in (name for name in names if name in available):
        labels: str = name + " " + context.provider.category(available[name]).upper()
        is_foreign: bool = any(part in name for part in foreign_parts) or bool(STORY_PROP_NAME_PATTERN.match(name))
        if not is_foreign and not any(word in labels for word in other_climate_words):
            kept.append(available[name])
    return tuple(kept)


def _cache_reference_rocks(context: AgentContext, arguments: dict[str, object]) -> None:
    """place_rock_shelves' prepare hook: profile the planet's reference maps before the undo step refuses to read them."""
    if arguments.get("dress", True) and context.document.kind == "land":
        _read_foot_dressing(context)


def _prepare_shelves(context: AgentContext, arguments: dict[str, object]) -> None:
    """place_rock_shelves' prepare hook: read the reference maps before the undo step refuses to open them."""
    _cache_reference_rocks(context, arguments)
    if context.document.kind == "land":
        learned: tools_relief.LearnedRelief = tools_relief.read_learned_relief(context, {})
        metrics: tools_relief.ReliefMetrics | None = learned.reference_metrics
        _SHELF_BUDGETS[context.document] = (None if metrics is None else ShelfBudget(
            metrics.playable_steep_share, learned.shelf_ground_fine_relief_rms_world))


def is_steep_budget_reached(document: MapDocument) -> bool:
    budget: ShelfBudget | None = _SHELF_BUDGETS.get(document)
    return (budget is not None
            and census.measure_playable_slope(document)["playable_steep_share"] >= budget.playable_steep_share)


def find_reference_massif_ground(document: MapDocument) -> np.ndarray:
    """A shipped map's massifs as relief_profile defines them, the reference side's counterpart of generated heaps."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return relief_profile.find_massifs(heights_world, census.build_relief_region(document))


def find_session_massif_ground(document: MapDocument) -> np.ndarray:
    """The massifs shape_reference_relief generated; on a map without them, its massifs read as on a reference."""
    heaps: np.ndarray | None = read_generated_heaps(document)
    return find_reference_massif_ground(document) if heaps is None else heaps


def measure_shelf_ground_fine_relief_rms_world(document: MapDocument, massifs: np.ndarray,
                                               left_out_ground: np.ndarray | None = None) -> float:
    """census.measure_fine_relief_rms_world_units read only on the ground a shelf may stand on: off massifs grown by
    SHELF_HEAP_CLEARANCE_STEPS (and off left_out_ground).

    Map-wide, the census reading follows exposed massif flanks: it leaves out ground near cliffs, so a relief with
    gentler lumps let its flanks in (4.52 against Tatooine's 4.11, while the ground off the massifs
    read 2.8-3.3 against Tatooine's 3.9). The residual and exclusions copy the census function, which this module may
    not change; keep the two in step."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    residual_world: np.ndarray = world - terrain_noise.low_pass_world(world, census.FINE_RELIEF_SCALE_WORLD)
    cliffs: np.ndarray = slope_rule.slope_plane(document.heights) > census.CLIFF_SLOPE_DEGREES
    near_cliff: np.ndarray = census._grow_mask(cliffs, round(census.FINE_RELIEF_CLIFF_CLEARANCE_WORLD / shaping.CELL))
    # The low-pass carries a canyon's depth half its scale onto the rim, so the residual there reads the cut.
    canyon_footprints: np.ndarray = np.zeros(world.shape, dtype=bool)
    for footprint in census.read_canyon_footprints(document).values():
        canyon_footprints |= footprint
    canyon_rims: np.ndarray = census._grow_mask(
        canyon_footprints, round(census.FINE_RELIEF_SCALE_WORLD * district.HALF_RATIO / shaping.CELL))
    recorded: np.ndarray = (regularity._district_geometry_mask(document)
                            | census.rasterize_path_corridors(document, include_ground_following=False) | canyon_rims)
    near_massif: np.ndarray = relief_raster.grow_mask(massifs, SHELF_HEAP_CLEARANCE_STEPS)
    shelf_ground: np.ndarray = census._build_rim_playable_mask(document) & ~near_cliff & ~recorded & ~near_massif
    if left_out_ground is not None:
        shelf_ground &= ~left_out_ground
    # No ground off the massifs means no shelf can stand: a 0 budget on the reference side stops shelves at once.
    if not shelf_ground.any():
        return 0.0
    return float(np.sqrt(np.mean(np.square(residual_world[shelf_ground]))))


def measure_session_fine_relief_rms_world(document: MapDocument) -> float:
    return measure_shelf_ground_fine_relief_rms_world(document, find_session_massif_ground(document))


def measure_reference_fine_relief_rms_world(document: MapDocument) -> float:
    return measure_shelf_ground_fine_relief_rms_world(document, find_reference_massif_ground(document))


def measure_reference_shelf_free_fine_relief_rms_world(document: MapDocument) -> float:
    """measure_reference_fine_relief_rms_world with the reference's own shelves' ground (its free shelf-sized steep
    components and the ground within SHELF_REACH_CELLS of them) left out: its open ground before shelves, the level
    the generated relief leaves for place_rock_shelves (Tatooine about 2.7 against 3.9 with its shelves)."""
    shelves: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for component in _find_free_steep_components(document, census._build_rim_playable_mask(document)):
        if SHELF_MIN_CELLS <= len(component) <= SHELF_MAX_CELLS:
            shelves[tuple(np.transpose(component))] = True
    shelf_reach: np.ndarray = relief_raster.measure_distance_cells(shelves) <= SHELF_REACH_CELLS
    return measure_shelf_ground_fine_relief_rms_world(document, find_reference_massif_ground(document), shelf_reach)


def is_fine_relief_budget_reached(document: MapDocument) -> bool:
    budget: ShelfBudget | None = _SHELF_BUDGETS.get(document)
    return budget is not None and measure_session_fine_relief_rms_world(document) >= budget.fine_relief_rms_world


def _read_reference_types(context: AgentContext, planet: str, available: dict[str, TemplateChoice]) -> ReferenceTypes:
    """Every type the planet's reference maps place, and its rock types: reference_dressing's own pool
    (learn_reference_dressing) when the planet has a shipped skirmish map, else the reference maps' most placed."""
    if context.game is None or not planet:
        return ReferenceTypes(frozenset(), ())
    try:
        profiles: tuple[reference.ReferenceProfile, ...] = reference.profile_document_planet(
            context.game, context.document, planet, "both" if context.game.mod else "stock")
    except ValueError:
        # A planet without reference maps has nothing of its own to learn; the family pool dresses the shelves.
        return ReferenceTypes(frozenset(), ())
    placed_counts: dict[str, float] = {}
    for population in (item for profile in profiles if profile.kind == "land" for item in profile.prop_types):
        placed_counts[population.name.upper()] = placed_counts.get(population.name.upper(), 0) + population.count
    learned: ReferenceDressing | None = learn_reference_dressing(context)
    rock_weights: dict[str, float] = placed_counts if learned is None else {
        dressing_type.type_name.upper(): dressing_type.reference_per_hectare for dressing_type in learned.types}
    trees_per_hectare: dict[str, float] = {} if learned is None else learned.trees_per_hectare
    return ReferenceTypes(frozenset(placed_counts), _rank_rock_types(rock_weights, available), trees_per_hectare)


def _rank_rock_types(weights: dict[str, float], available: dict[str, TemplateChoice]) -> tuple[TemplateChoice, ...]:
    """The catalogued rock types among weights (placement counts or densities per hectare), heaviest first."""
    # Reflection variants are the water-surface copies placed beside rocks in channels, not ground rocks.
    rocks: list[str] = [name for name in weights if name in available and REFLECTION_NAME_PART not in name
                        and any(family.upper() in name for family in census.ROCK_TYPE_NAME_FAMILIES)]
    ranked: list[str] = sorted(rocks, key=lambda name: (-weights[name], name))[:REFERENCE_ROCK_TYPE_COUNT]
    return tuple(available[name] for name in ranked)


def measure_tree_anchor_budgets(context: AgentContext, dressing: FootDressing) -> dict[str, int]:
    """How many more of each anchor tree type a shelf pass may add: the planet reference's count per playable hectare
    over this map's playable area, plus one Poisson standard deviation, less those already standing there."""
    document: MapDocument = context.document
    playable: np.ndarray = census._build_rim_playable_mask(document)
    rows: int
    columns: int
    rows, columns = playable.shape
    hectares: float = float(np.count_nonzero(playable)) * shaping.CELL ** 2 / SQUARE_METRES_PER_HECTARE
    standing_counts: dict[str, int] = {}
    for placed in document.objects:
        name: str = context.provider.type_name(placed).upper()
        column: int = min(max(round(placed.position[0] / shaping.CELL), 0), columns - 1)
        row: int = min(max(round(placed.position[1] / shaping.CELL), 0), rows - 1)
        if name in dressing.anchor_trees_per_hectare and playable[row, column]:
            standing_counts[name] = standing_counts.get(name, 0) + 1
    budgets: dict[str, int] = {}
    for name, per_hectare in dressing.anchor_trees_per_hectare.items():
        expected_count: float = per_hectare * hectares
        # A count drawn at the reference's density spreads by about its square root (Poisson), the tolerance allowed.
        budgets[name] = math.floor(expected_count + math.sqrt(expected_count)) - standing_counts.get(name, 0)
    return budgets


def _list_open_anchors(dressing: FootDressing, budgets: dict[str, int]) -> tuple[TemplateChoice, ...]:
    """The anchors whose tree budget is not spent, or the rock cluster types once every anchor is capped."""
    open_anchors: tuple[TemplateChoice, ...] = tuple(
        choice for choice in dressing.anchors if choice.name.upper() not in budgets or budgets[choice.name.upper()] > 0)
    return open_anchors or dressing.cluster


def _plan_foot_objects(rng: np.random.Generator, shelf: Shelf, anchors: tuple[TemplateChoice, ...],
                       cluster: tuple[TemplateChoice, ...], bounds: tuple[float, float, float, float]
                       ) -> list[tuple[TemplateChoice, tuple[float, float]]]:
    """One anchor at the middle of the face's foot, then a cluster of props spread along the foot."""
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(shelf.points)
    foot: np.ndarray = paths.offset_polyline(curve, shelf.steep_side * (SHELF_FACE_WIDTH_WORLD + SHELF_FOOT_OFFSET_WORLD))
    cluster_count: int = int(rng.integers(SHELF_MIN_CLUSTER_PROPS, SHELF_MAX_CLUSTER_PROPS + 1))
    fractions: list[float] = [HALF_RATIO, *rng.uniform(0.0, 1.0, cluster_count).tolist()]
    planned: list[tuple[TemplateChoice, tuple[float, float]]] = []
    for index, fraction in enumerate(fractions):
        pool: tuple[TemplateChoice, ...] = anchors if index == 0 else cluster
        if not pool:
            continue
        along_world: float = fraction * float(arc[-1])
        position: np.ndarray = np.array([np.interp(along_world, arc, foot[:, axis]) for axis in (0, 1)])
        position += rng.uniform(-SHELF_FOOT_JITTER_WORLD, SHELF_FOOT_JITTER_WORLD, 2)
        is_inside_bounds: bool = bounds[0] <= position[0] <= bounds[1] and bounds[2] <= position[1] <= bounds[3]
        if is_inside_bounds:
            planned.append((pool[int(rng.integers(len(pool)))], (float(position[0]), float(position[1]))))
    return planned


def _drop_dressing_over_decks(context: AgentContext, planned: list[tuple[TemplateChoice, tuple[float, float]]]
                              ) -> list[tuple[TemplateChoice, tuple[float, float]]]:
    """The planned foot dressing whose models stay off every recorded bridge deck; check_map refuses dressing that
    stands on a deck or reaches over it."""
    decks: list[bridge_decks.BridgeDeck] = bridge_decks.find_recorded_decks(context.document)
    reaches_world: dict[str, float] = {}
    return [(choice, position) for choice, position in planned
            if all(bridge_decks.measure_deck_distance_world(deck, position)
                   > measure_model_reach_world(context, choice.name, reaches_world) for deck in decks)]


def _find_candidate_ground(document: MapDocument, polygon: tuple[tuple[float, float], ...]) -> np.ndarray:
    inside: shaping.Window | None = shaping.polygon_window(polygon, document.heights.shape)
    if inside is None:
        raise AgentToolError("The polygon contains no map vertices")
    candidates: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    candidates[inside.rows, inside.cols] = inside.weight > 0
    candidates &= census._build_rim_playable_mask(document)
    candidates &= _measure_kept_ground_ratio(document, KEPT_GROUND_FADE_WORLD) < SHELF_MAX_KEPT_GROUND_RATIO
    # Shelves stand free on open ground, where measure_shelf_density counts them, not on generated massifs.
    candidates &= ~_find_generated_heap_ground(document)
    if document.protected is not None:
        candidates &= ~document.protected
    return candidates


def place_rock_shelves(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    document: MapDocument = require_land(context)
    if "count" in arguments and "shelves_per_100_hectares" in arguments:
        raise AgentToolError("Pass count or shelves_per_100_hectares, not both")
    polygon: tuple[tuple[float, float], ...] = polygon_points(arguments["polygon"])
    candidates: np.ndarray = _find_candidate_ground(document, polygon)
    if not candidates.any():
        raise AgentToolError("No open playable ground inside the polygon: plates, roads and corridors are held")
    area: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    window: shaping.Window | None = shaping.polygon_window(polygon, document.heights.shape)
    area[window.rows, window.cols] = window.weight > 0
    before: ShelfDensity = measure_shelf_density(document, area)
    target_density: float = float(arguments.get("shelves_per_100_hectares", _read_reference_density(document)))
    hectares: float = float(np.count_nonzero(area & census._build_rim_playable_mask(document))) \
        * shaping.CELL ** 2 / SQUARE_METRES_PER_HECTARE
    refuse_dense_shelves(document, arguments, before, hectares)
    # By density the tool tops the polygon up to the target, counting shelves already there.
    requested: int = (int(arguments["count"]) if "count" in arguments else
                      max(0, round(target_density * hectares / HECTARES_PER_DENSITY_UNIT) - before.shelf_count))
    seed: int = int(arguments.get("seed", 0))
    slot: int = int(arguments["texture_slot"])
    rng: np.random.Generator = np.random.default_rng(seed)
    dressing: FootDressing = _read_foot_dressing(context) if arguments.get("dress", True) else FootDressing((), ())
    centres: list[tuple[float, float]] = []
    shelves: list[Shelf] = []
    approaches_before: dict[int, playability.BaseApproach] = playability.read_team_approaches(document,
                                                                                              context.provider)
    is_budget_reached: bool = False
    is_fine_budget_reached: bool = False
    for index in range(requested):
        is_budget_reached = is_steep_budget_reached(document)
        is_fine_budget_reached = not is_budget_reached and is_fine_relief_budget_reached(document)
        if is_budget_reached or is_fine_budget_reached:
            break
        shelf: Shelf | None = _choose_shelf(rng, candidates, centres)
        if shelf is None:
            break
        centres.append(shelf.centre)
        shelf_window: shaping.Window | None = _build_shelf_window(document, shelf, seed + index)
        # Never None: all three shelf points lie on candidate map vertices, so the field covers them.
        assert shelf_window is not None, "a shelf on candidate ground must cover map vertices"
        _apply_window(document, hold_kept_ground(document, shelf_window), "Rock shelf")
        shelves.append(shelf)
    for index, shelf in enumerate(shelves):
        paint_texture(context, {"polygon": _footprint_polygon(shelf), "slot": slot, "edge_roughness": 0.0,
                                "seed": seed + index, "rule": {"slope_min": reference.STEEP_SLOPE_MIN_DEGREES,
                                                               "blend": SHELF_ROCK_BLEND_WORLD}})
    # one maple per shelf stood 38 maples against the reference's 7; capped trees give way to rocks.
    anchor_budgets: dict[str, int] = measure_tree_anchor_budgets(context, dressing)
    planned: list[tuple[TemplateChoice, tuple[float, float]]] = []
    for shelf in shelves:
        shelf_objects: list[tuple[TemplateChoice, tuple[float, float]]] = _plan_foot_objects(
            rng, shelf, _list_open_anchors(dressing, anchor_budgets), dressing.cluster, document.placement_bounds())
        # _plan_foot_objects returns the anchor first; an anchor off the map leaves a cluster rock, never budgeted.
        anchor_name: str = shelf_objects[0][0].name.upper() if shelf_objects else ""
        if anchor_name in anchor_budgets:
            anchor_budgets[anchor_name] -= 1
        planned.extend(shelf_objects)
    planned_count: int = len(planned)
    planned = _drop_dressing_over_decks(context, planned)
    object_ids: list[int] = []
    if planned:
        object_ids = list(document.place_objects(
            context.provider, planned[0][0], [position for _, position in planned],
            choices=[choice for choice, _ in planned],
            headings=rng.uniform(0.0, FULL_TURN_DEGREES, len(planned)).tolist(), label="Dress rock shelves"))
    after: ShelfDensity = measure_shelf_density(document, area)
    warnings: list[str] = []
    budget: ShelfBudget | None = _SHELF_BUDGETS.get(document)
    assert budget is not None or not (is_budget_reached or is_fine_budget_reached), "a reached budget was learned"
    if is_budget_reached:
        warnings.append(f"Placed {len(shelves)} of {requested} shelves, steep budget reached: playable_steep_share "
                        f"{census.measure_playable_slope(document)['playable_steep_share']:.3f} is at the planet "
                        f"reference's {budget.playable_steep_share:.3f}; the relief already has its steep ground")
    elif is_fine_budget_reached:
        warnings.append(f"Placed {len(shelves)} of {requested} shelves, fine relief budget reached: fine relief "
                        f"off the massifs {measure_session_fine_relief_rms_world(document):.2f} is at the planet "
                        f"reference's {budget.fine_relief_rms_world:.2f}; the open ground already has its "
                        "small-scale roughness")
    elif len(shelves) < requested:
        warnings.append(f"Placed {len(shelves)} of {requested} shelves: the polygon has no more open ground at "
                        f"{SHELF_MIN_SPACING_WORLD:g} world-unit spacing")
    if arguments.get("dress", True) and not (dressing.anchors or dressing.cluster):
        warnings.append("No planet-family rock forms, trees or boulders and no reference-map rock types in the catalogue; "
                        "shelves left undressed")
    data: dict[str, object] = {
        "changed": len(shelves), "shelves_placed": len(shelves), "dressing_ids": object_ids,
        "target_shelves_per_100_hectares": target_density,
        "shelves_per_100_hectares_before": round(before.shelves_per_100_hectares, 2),
        "shelves_per_100_hectares_after": round(after.shelves_per_100_hectares, 2),
        "steep_share_in_shelves_before": round(before.steep_share_in_shelves, 3),
        "steep_share_in_shelves_after": round(after.steep_share_in_shelves, 3),
        "steep_budget_reached": is_budget_reached, "fine_relief_budget_reached": is_fine_budget_reached,
        "deck_clipped_count": planned_count - len(planned)}
    warnings.extend(playability.describe_approach_changes(
        approaches_before, playability.read_team_approaches(document, context.provider)))
    if warnings:
        data["warnings"] = warnings
    return ToolResult(f"Placed {len(shelves)} rock shelves; shelves per 100 ha "
                      f"{before.shelves_per_100_hectares:.1f} -> {after.shelves_per_100_hectares:.1f} "
                      f"(target {target_density:g})", data)


def register_shelf_tools() -> None:
    register(ToolSpec("place_rock_shelves", "Place rock shelves",
        "Add the reference planet's short steep features (Tatooine's rock shelves, Endor's wooded ridges): bent "
        f"ridges {SHELF_MIN_LENGTH_WORLD:g}-{SHELF_MAX_LENGTH_WORLD:g} world units long and "
        f"{SHELF_MIN_AMPLITUDE_WORLD:g}-{SHELF_MAX_AMPLITUDE_WORLD:g} high with one steep face painted in "
        "texture_slot, a rock form (arid) or tree (temperate) anchor and a few boulders at the foot. By default "
        "tops the polygon up to the planet's shipped shelves_per_100_hectares; plates, roads and corridors are held. "
        "Shelves stand on open ground off the massifs shape_reference_relief generated, and the density counts only "
        "free-standing steep pieces, so a fresh massif relief reads 0 shelves. Stops early, reporting placed n of m "
        "with steep budget reached, once playable_steep_share (outside carved channels) reaches the planet "
        "reference's, or with fine relief budget reached, once fine relief on the open ground off the massifs (the "
        "fine_relief_rms_world_units reading, massifs left out on both sides) reaches the reference's. "
        f"Refuses a count or density past {SHELF_MAX_REFERENCE_RATIO:g} times the planet reference "
        f"(never past {SHELF_MAX_SHIPPED_PER_100_HECTARES:g}).", {
            "type": "object", "additionalProperties": False, "required": ["polygon", "texture_slot"], "properties": {
                "polygon": POLYGON,
                "count": {"type": "integer", "minimum": 1, "description": "Exact number of shelves to add."},
                "shelves_per_100_hectares": {"type": "number", "exclusiveMinimum": 0,
                    "description": "Target density inside the polygon; default the planet's shipped value "
                                   f"(Tatooine {REFERENCE_SHELVES_PER_100_HECTARES['tatooine']:g}, "
                                   f"Endor {REFERENCE_SHELVES_PER_100_HECTARES['endor']:g})."},
                "texture_slot": {"type": "integer", "minimum": 0,
                                 "description": "The planet's dark rock slot, painted on each steep face."},
                "seed": {"type": "integer"},
                "dress": {"type": "boolean", "description": "Place the foot anchor and boulders; default true."}}},
        True, place_rock_shelves, prepare=_prepare_shelves))
