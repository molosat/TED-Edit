"""Generate canopy between trails and on dry outer margins; scatter still owns accents.

Registration is called by agent.__init__; reference reads precede the undo transaction.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import fields, headless, shaping, slope_rule
from tededit.agent.authoring import forest_ground, relief_raster, woodland
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, TemplateProvider

from .layer_profiles import read_document_role
from . import census, playability, reference, tools_forest, tools_frame, tools_objects, tools_review
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_relief import _open_named_reference
from .tools_terrain import open_planet_reference, require_land

TERRAIN_INSET_WORLD = 140.0
OCCUPIED_CLEARANCE_WORLD = 60.0
PLACEMENT_CLEARANCE_WORLD = 40.0
# Endor's measured relief corridor width p50 is 481 world units; reserve openings that wide for vehicles.
MIN_BROAD_VEHICLE_RADIUS_WORLD = 240.0
# close_forest_ground reopens five-cell approach lanes. Only necks between authored woods need this extra hold;
# narrow clear strips beside actual rock are plantable ground, not proof of an authored vehicle approach.
OPEN_LANE_HALF_WIDTH_CELLS: int = forest_ground.APPROACH_LANE_HALF_WIDTH_CELLS + 1
FULL_TURN_DEGREES = 360.0
XY_DIMENSIONS = 2
WATER_CODE = 0x20
IMPASSABLE_CODE = 0x100


@dataclass(frozen=True)
class LearnedWoodland:
    source: str
    profile: woodland.WoodlandProfile
    forest: forest_ground.ForestProfile
    species: tuple[tuple[str, int], ...]


# Only bridges the prepare/transaction boundary; consumed on use, never serialized.
_PREPARED_WOODLAND: WeakKeyDictionary[MapDocument, LearnedWoodland] = (
    WeakKeyDictionary()
)


def read_learned_woodland(
    context: AgentContext, arguments: GenerateWoodlandArguments
) -> LearnedWoodland:
    require_land(context)
    if context.game is None:
        raise AgentToolError("generate_woodland requires a configured game reference")
    found: tuple[str, MapDocument] | None
    if arguments.get("reference_map"):
        found = _open_named_reference(context.game, str(arguments["reference_map"]))
    else:
        planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
        side_world: float = max(context.document.heights.shape) * shaping.CELL
        found = open_planet_reference(
            context.game, planet, read_document_role(context.document), side_world=side_world)
    if found is None:
        raise AgentToolError("No forest reference found; supply reference_map")
    source: str
    document: MapDocument
    source, document = found
    provider: TemplateProvider = headless.provider_for(
        document, reference.stock_context(context.game)
    )
    populations: Counter[str] = Counter(
        provider.type_name(placed)
        for placed in document.objects
        if tools_objects.classify_dressing_category(provider.type_name(placed))
        == "trees"
    )
    if not populations:
        raise AgentToolError(f"{source} has no forest_stand tree types")
    return LearnedWoodland(
        source,
        census.measure_woodland_layer(document, provider),
        census.measure_forest_layer(document, provider)
        or forest_ground.NO_FOREST_PROFILE,
        tuple(sorted(populations.items())),
    )


def prepare_woodland(context: AgentContext, arguments: GenerateWoodlandArguments) -> None:
    _PREPARED_WOODLAND[context.document] = read_learned_woodland(context, arguments)
    # The outer margin shares the C1 budget, which the gate's reference counts set.
    tools_review.prepare_reference_check_counts(context, arguments)


def find_kept_vehicle_ground(context: AgentContext) -> np.ndarray:
    document: MapDocument = context.document
    passability: np.ndarray = np.asarray(document.passability)
    clear: np.ndarray = passability == slope_rule.CLEAR
    broad_radius_cells: int = round(MIN_BROAD_VEHICLE_RADIUS_WORLD / shaping.CELL)
    broad: np.ndarray = relief_raster.grow_mask(
        relief_raster.shrink_mask(clear, broad_radius_cells), broad_radius_cells,
    )
    rock: np.ndarray = slope_rule.steep_mask(
        document.heights, slice(0, clear.shape[0]), slice(0, clear.shape[1]))
    closed: np.ndarray = np.isin(passability, (slope_rule.STEEP, forest_ground.INFANTRY_ONLY_CODE)) & ~rock
    # A neck: a clear cell with closed non-rock ground exactly neck_half_width_cells away on both opposite
    # sides along a row or a column; such necks are reopened lanes and stay kept vehicle ground.
    neck_half_width_cells: int = OPEN_LANE_HALF_WIDTH_CELLS
    padded: np.ndarray = np.pad(closed, neck_half_width_cells)
    row_count: int
    column_count: int
    row_count, column_count = clear.shape
    across_rows: np.ndarray = (padded[:row_count, neck_half_width_cells:neck_half_width_cells + column_count]
                               & padded[-row_count:, neck_half_width_cells:neck_half_width_cells + column_count])
    across_columns: np.ndarray = (padded[neck_half_width_cells:neck_half_width_cells + row_count, :column_count]
                                  & padded[neck_half_width_cells:neck_half_width_cells + row_count, -column_count:])
    reopened: np.ndarray = relief_raster.grow_mask(clear & (across_rows | across_columns), neck_half_width_cells)
    return clear & (broad | reopened)


def find_rock_stands(document: MapDocument, profile: woodland.WoodlandProfile) -> woodland.RockStands:
    """Playable rule-Steep ground the reference plants; rock outside the play area stays bare, as the reference's
    frame does. Rock never carries vehicles, so trees on it cannot close a vehicle route."""
    rows_count: int
    columns_count: int
    rows_count, columns_count = document.heights.shape
    rock: np.ndarray = slope_rule.steep_mask(document.heights, slice(0, rows_count), slice(0, columns_count))
    return woodland.build_rock_stands(rock & reference.build_playable_mask(document),
                                      slope_rule.slope_plane(document.heights), profile)


def build_woodland_regions(
    context: AgentContext,
    learned: LearnedWoodland,
    seed: int,
    include_outer_margin: bool,
) -> np.ndarray:
    document: MapDocument = context.document
    if not learned.profile.tree_count and not learned.species:
        raise AgentToolError(
            f"Reference {learned.source} has no trees, so there is no woodland to learn; skip generate_woodland "
            "and dress this map with scatter_objects presets"
        )
    closed: np.ndarray = tools_objects.find_forest_ground(document)
    closes_no_forest: bool = forest_ground.choose_forest_mode(learned.forest) == forest_ground.FOREST_MODE_NONE
    if not closed.any() and not closes_no_forest:
        raise AgentToolError("Call close_forest_ground before generate_woodland")
    # The reference closes no forest but has trees (Tatooine): its stands grow on open plantable ground.
    plants_open_ground: bool = not closed.any()
    # Canopy reaches closer to trails than vehicle-blocking forest; learn its own shoulders.
    shoulder_profile: forest_ground.ForestProfile = (
        replace(
            learned.forest,
            shoulder_p10_world=learned.profile.shoulder_p10_world,
            shoulder_p50_world=learned.profile.shoulder_p50_world,
            shoulder_p90_world=learned.profile.shoulder_p90_world,
        )
        if learned.profile.tree_count
        else learned.forest
    )
    places: tools_forest.ForestPlaces = tools_forest.read_forest_places(
        context, shoulder_profile, np.random.default_rng(seed)
    )
    protected_ground: np.ndarray = reference.protected_plate_mask(document)
    # Open ground is all vehicle ground; small stands on it leave it open, and the base approach check still holds.
    if not plants_open_ground:
        protected_ground |= find_kept_vehicle_ground(context)
    if document.protected is not None:
        protected_ground |= document.protected
    keep_open: np.ndarray = (
        places.keep_open
        | census.rasterize_path_corridors(document)
        | tools_forest.find_bridge_ground(document, learned.forest.shoulder_p90_world)
        | (
            forest_ground.measure_distance_world(protected_ground)
            <= PLACEMENT_CLEARANCE_WORLD
        )
    )
    # Stored road banks already reserve space; use their fallback shoulder only without a painted web.
    if not places.trail_web.any():
        keep_open |= (
            forest_ground.measure_distance_world(
                census.rasterize_path_corridors(document)
            )
            <= shoulder_profile.shoulder_p50_world
        )
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(closed.shape)
    inset_world: np.ndarray = (
        np.minimum.reduce(
            (rows, cols, closed.shape[0] - 1 - rows, closed.shape[1] - 1 - cols)
        )
        * shaping.CELL
    )
    keep_open |= inset_world < TERRAIN_INSET_WORLD
    for placed in document.objects:
        name: str = context.provider.type_name(placed)
        if tools_objects.classify_dressing_category(name) in ("trees", "undergrowth"):
            continue
        keep_open |= (
            forest_ground.measure_grid_distances_world(
                closed.shape, placed.position[:XY_DIMENSIONS]
            )
            < OCCUPIED_CLEARANCE_WORLD
        )
    playable: np.ndarray = reference.build_playable_mask(document)
    outer: np.ndarray = ~playable if include_outer_margin else np.zeros_like(closed)
    passability: np.ndarray = np.asarray(document.passability)
    # Authored Steep can mean flat closed forest; actual steep rock is determined from heights. Rock the reference
    # plants joins the gentle ground it borders, so heap flanks belong to the woods inside or beside them.
    rock: np.ndarray = slope_rule.steep_mask(
        document.heights, slice(0, closed.shape[0]), slice(0, closed.shape[1])
    )
    dry: np.ndarray = ~np.isin(passability, (WATER_CODE, IMPASSABLE_CODE))
    dry &= ~rock | find_rock_stands(document, learned.profile).cells
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is not None:
        dry &= document.heights * document.height_scale >= level_world
    # Roads and markers already include clearance; buffering every exclusion would erase narrow trail faces.
    regions: np.ndarray = woodland.derive_regions(playable | closed, outer, keep_open, dry)
    if not plants_open_ground:
        return regions
    return woodland.build_sparse_stands(regions, playable, learned.profile, np.random.default_rng(seed))


def measure_outside_distances_world(document: MapDocument, points_world: np.ndarray) -> np.ndarray:
    """Each point's distance outside the playable bounds; 0 inside them."""
    min_x, min_y, max_x, max_y = tools_review.read_playable_rect(document)
    outside_x_world: np.ndarray = np.maximum.reduce((min_x - points_world[:, 0], points_world[:, 0] - max_x,
                                                     np.zeros(len(points_world))))
    outside_y_world: np.ndarray = np.maximum.reduce((min_y - points_world[:, 1], points_world[:, 1] - max_y,
                                                     np.zeros(len(points_world))))
    return np.hypot(outside_x_world, outside_y_world)


def select_points_within_outer_limit(document: MapDocument, points_world: np.ndarray,
                                     outer_limit: int) -> np.ndarray:
    """The planned points with at most outer_limit outside the playable bounds: the outer trees nearest the bounds
    stay, so the margin keeps continuing the woods at the playable edge."""
    outside_world: np.ndarray = measure_outside_distances_world(document, points_world)
    outer_indices: np.ndarray = np.flatnonzero(outside_world > 0)
    dropped: np.ndarray = outer_indices[np.argsort(outside_world[outer_indices], kind="stable")][outer_limit:]
    return np.delete(points_world, dropped, axis=0)


@dataclass(frozen=True)
class OuterMarginBudget:
    """The C1 budget as the outer margin meets it: frame_map's fill counts keep their share first."""
    budget: tools_review.OutsideBoundsBudget
    frame_fill_reserve: int

    @property
    def outer_limit(self) -> int:
        return max(self.budget.left_count - self.frame_fill_reserve, 0)


def read_outer_margin_budget(context: AgentContext) -> OuterMarginBudget | None:
    """None without a planet reference, where the outer margin is not budgeted."""
    budget: tools_review.OutsideBoundsBudget | None = tools_review.read_outside_bounds_budget(context.document)
    if budget is None:
        return None
    return OuterMarginBudget(budget, tools_frame.count_frame_fill_reserve(context.document, context.provider, budget))


def generate_woodland(context: AgentContext, arguments: GenerateWoodlandArguments) -> ToolResult:
    learned: LearnedWoodland = _PREPARED_WOODLAND.pop(context.document)
    seed: int = int(arguments["seed"])
    regions: np.ndarray = build_woodland_regions(
        context, learned, seed, bool(arguments.get("include_outer_margin", True))
    )
    approaches_before: list[playability.BaseApproach] = (
        tools_forest.list_base_approaches(context)
    )
    existing: np.ndarray = census.read_tree_positions_world(
        context.document, context.provider
    )
    try:
        plan: woodland.WoodlandPlan = woodland.build_woodland_plan(
            regions,
            learned.profile,
            seed,
            existing,
            reference.build_playable_mask(context.document),
            find_rock_stands(context.document, learned.profile),
        )
    except ValueError as error:
        raise AgentToolError(str(error)) from error
    margin_budget: OuterMarginBudget | None = read_outer_margin_budget(context)
    points_world: np.ndarray = (plan.points_world if margin_budget is None else select_points_within_outer_limit(
        context.document, plan.points_world, margin_budget.outer_limit))
    choices: tuple[TemplateChoice, ...] = tuple(
        tools_objects.resolve_type(context, name) for name, _ in learned.species
    )
    weights: np.ndarray = np.asarray(
        [count for _, count in learned.species], dtype=float
    )
    generator: np.random.Generator = np.random.default_rng(seed)
    picks: np.ndarray = generator.choice(
        len(choices), size=len(points_world), p=weights / weights.sum()
    )
    selected: tuple[TemplateChoice, ...] = tuple(choices[index] for index in picks)
    headings: tuple[float, ...] = tuple(
        float(value) for value in generator.uniform(0, FULL_TURN_DEGREES, len(selected))
    )
    ids: list[int] = []
    if selected:
        ids = context.document.place_objects(
            context.provider,
            selected[0],
            points_world,
            headings=headings,
            choices=selected,
        )
    approaches_after: list[playability.BaseApproach] = (
        tools_forest.list_base_approaches(context)
    )
    previous_counts: dict[int, int] = {
        base.team: base.approach_count for base in approaches_before
    }
    if any(
        base.approach_count < previous_counts[base.team] for base in approaches_after
    ):
        raise AgentToolError(
            "Woodland would block a base approach; nothing changed. Reopen forest ground before planting."
        )
    after: np.ndarray = census.read_tree_positions_world(
        context.document, context.provider
    )
    checks: dict[str, object] = {
        "reference": asdict(learned.profile),
        "after": asdict(
            census.measure_woodland_layer(context.document, context.provider)
        ),
        "connectivity_before": {
            str(distance): asdict(woodland.measure_connectivity(existing, distance))
            for distance in woodland.CONNECTION_DISTANCES_WORLD
        },
        "connectivity_after": {
            str(distance): asdict(woodland.measure_connectivity(after, distance))
            for distance in woodland.CONNECTION_DISTANCES_WORLD
        },
    }
    return ToolResult(
        f"Generated {len(ids)} woodland trees in connected regions",
        {
            "changed": bool(ids),
            "ids": ids,
            "count": len(ids),
            "seed": seed,
            "reference_map": learned.source,
            "region_hectares": woodland.measure_region_sizes_hectares(regions).tolist(),
            "glade_hectares": float(plan.glades.sum() * forest_ground.CELL_HECTARES),
            "spacing_world": plan.spacing_world,
            "species_counts": dict(Counter(choice.name for choice in selected)),
            "base_approaches_before": tools_forest.describe_approaches(
                approaches_before
            ),
            "base_approaches_after": tools_forest.describe_approaches(approaches_after),
            "woodland_checks": checks,
            "outside_bounds_budget": describe_outer_margin(context.document, points_world, plan.points_world,
                                                           margin_budget),
        },
    )


def describe_outer_margin(document: MapDocument, kept_world: np.ndarray, planned_world: np.ndarray,
                          margin_budget: OuterMarginBudget | None) -> dict[str, int] | None:
    if margin_budget is None:
        return None
    outer_count: int = int(np.count_nonzero(measure_outside_distances_world(document, kept_world) > 0))
    return {"limit": margin_budget.budget.limit_count, "outside_before": margin_budget.budget.outside_count,
            "frame_fill_reserve": margin_budget.frame_fill_reserve, "outer_margin_limit": margin_budget.outer_limit,
            "outer_margin_count": outer_count, "outer_margin_dropped": len(planned_world) - len(kept_world),
            "left_after_margin": margin_budget.budget.left_count - outer_count}


class _GenerateWoodlandArgumentsRequired(TypedDict):
    """The keys generate_woodland's schema requires."""
    seed: int


class GenerateWoodlandArguments(_GenerateWoodlandArgumentsRequired, total=False):
    """The generate_woodland tool's optional arguments, over the required base (schema in register_woodland_tools)."""
    reference_map: str
    include_outer_margin: bool


def register_woodland_tools() -> None:
    register(
        ToolSpec(
            "generate_woodland",
            "Generate woodland",
            "After close_forest_ground, populate the faces between trails, including suitable Clear ground, "
            "and dry outer margins. A reference that closes no forest ground but has trees gets its sparse stands "
            "(trees per playable hectare, median stand size) on open plantable ground instead. Playable rock up to "
            "the reference's steepest planted slope (p99) is "
            "planted at the reference's trees per hectare for its slope band, so heap flanks carry woods. "
            "Keeps reopened base approaches, roads and shoulders, plates, "
            "capture clearings, water, bridges and crossing approaches open. Learns forest_stand tree species, "
            "canopy density and glades from reference_map or the planet reference. Dense interiors feather at edges; "
            "region and 100/200-unit connectivity statistics are descriptive checks, never fitting targets. With a "
            "planet reference the outer margin keeps within the check_map C1 budget less frame_map's fill counts "
            "(the trees nearest the playable bounds stay; outside_bounds_budget reports it). Seeded, "
            "one undo step. Use scatter_objects forest_floor for small understory clusters and accents.",
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["seed"],
                "properties": {
                    "seed": {"type": "integer"},
                    "reference_map": {"type": "string"},
                    "include_outer_margin": {"type": "boolean"},
                },
            },
            True,
            generate_woodland,
            prepare=prepare_woodland,
        )
    )
