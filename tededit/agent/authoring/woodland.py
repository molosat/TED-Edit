"""Connected woodland footprints, canopy sampling and descriptive reference measurements.

Pure array geometry; the agent owns map exclusions, species, transactions and placement.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from tededit import shaping
from . import forest_ground, relief_raster

CANOPY_REACH_WORLD = 100.0
CONNECTION_DISTANCES_WORLD = (100.0, 200.0)
REGION_PERCENTILES = (10.0, 50.0, 90.0)
MIN_REGION_CELLS = 25
MIN_GLADE_CELLS = 9
FEATHER_WIDTH_WORLD = 100.0
EDGE_DENSITY_RATIO = 0.35
MIDDLE_DENSITY_RATIO = 0.7
EDGE_BAND_RATIO = 0.5
LATTICE_JITTER_RATIO = 0.75
TRIANGLE_ROW_RATIO = math.sqrt(3.0) / 2.0
ALTERNATE_ROW_PERIOD = 2
HALF_RATIO = 0.5
MIN_SPACING_WORLD = 55.0
MAX_SPACING_WORLD = 200.0
SQUARE_WORLD_PER_HECTARE = 10000.0
NEAREST_TO_LATTICE_RATIO = 1.25
MAX_GLADE_SHARE_RATIO = 0.12
GLADE_SEPARATION_RATIO = 3.0
MIN_NEIGHBOUR_SPACING_RATIO = 0.5
MAX_CANOPY_OBJECTS = 5000
SPATIAL_DIMENSIONS = 2
# Apply Endor's measured playable/outer densities (0.272/0.049 trees/ha) locally too.
# Four quadrants prevent the east-heavy eligible footprint from consuming the west's population target.
DENSITY_ZONE_AXIS_COUNT = 2
# Slope bands (degrees) trees per hectare are learned in; Endor plants heap flanks at about 0.29, 0.20 and 0.09
# trees/ha in the 15-25, 25-35 and 35+ bands, against 0.28 on flat ground.
SLOPE_BAND_EDGES_DEGREES: tuple[float, ...] = (0.0, 8.0, 15.0, 25.0, 35.0, 90.0)
# The steepest planted slope is this percentile of the reference's tree slopes, so a stray tree on a cliff
# does not license planting cliffs.
PLANTED_SLOPE_PERCENTILE = 99.0
# Sparse stands stand at least this many stand radii apart, centre to centre, so they read as separate groups.
STAND_SEPARATION_RATIO = 3.0


@dataclass(frozen=True)
class Connectivity:
    components: int
    isolated: int
    largest: tuple[int, ...]
    largest_share_ratio: float
    isolated_share_ratio: float


@dataclass(frozen=True)
class WoodlandProfile:
    woodland_share_ratio: float = 0.0
    region_p10_hectares: float = 0.0
    region_p50_hectares: float = 0.0
    region_p90_hectares: float = 0.0
    edge_world_per_square_world: float = 0.0
    interior_spacing_world: float = 0.0
    glade_radius_world: float = 0.0
    glade_share_ratio: float = 0.0
    components_100: int = 0
    components_200: int = 0
    largest_share_100_ratio: float = 0.0
    largest_share_200_ratio: float = 0.0
    isolated_share_100_ratio: float = 0.0
    isolated_share_200_ratio: float = 0.0
    tree_count: int = 0
    trees_per_terrain_hectare: float = 0.0
    trees_per_woodland_hectare: float = 0.0
    trees_per_playable_hectare: float = 0.0
    trees_per_outer_hectare: float = 0.0
    shoulder_p10_world: float = 0.0
    shoulder_p50_world: float = 0.0
    shoulder_p90_world: float = 0.0
    outer_tree_distance_p50_world: float = 0.0
    # Playable trees per hectare of playable ground in each SLOPE_BAND_EDGES_DEGREES band; empty when unmeasured.
    slope_band_trees_per_playable_hectare: tuple[float, ...] = ()
    # PLANTED_SLOPE_PERCENTILE of the playable trees' slopes.
    planted_slope_max_degrees: float = 0.0


@dataclass(frozen=True)
class RockStands:
    """Rule-Steep cells planted at their slope band's reference density instead of sharing the gentle population."""
    cells: np.ndarray
    density_per_hectare: np.ndarray


@dataclass(frozen=True)
class WoodlandPlan:
    regions: np.ndarray
    glades: np.ndarray
    points_world: np.ndarray
    spacing_world: float


def measure_connectivity(
    points_world: np.ndarray, distance_world: float
) -> Connectivity:
    count: int = len(points_world)
    labels: np.ndarray = np.arange(count)
    for index, point in enumerate(points_world):
        neighbours: np.ndarray = np.flatnonzero(
            np.linalg.norm(points_world - point, axis=1) <= distance_world
        )
        joined: np.ndarray = np.unique(labels[neighbours])
        labels[np.isin(labels, joined)] = labels[index]
    sizes: np.ndarray = np.sort(np.unique(labels, return_counts=True)[1])[::-1]
    isolated: int = int(np.count_nonzero(sizes == 1))
    return Connectivity(
        len(sizes),
        isolated,
        tuple(int(size) for size in sizes[:3]),
        float(sizes[0] / count) if count else 0.0,
        isolated / count if count else 0.0,
    )


def measure_interior_distance_world(regions: np.ndarray) -> np.ndarray:
    # Padding makes the terrain boundary an edge even when the whole array is wooded.
    return forest_ground.measure_distance_world(~np.pad(regions, 1))[1:-1, 1:-1]


def build_canopy_mask(shape: tuple[int, int], points_world: np.ndarray) -> np.ndarray:
    occupied: np.ndarray = np.zeros(shape, dtype=bool)
    col: int
    row: int
    for point in points_world:
        col, row = np.rint(point / shaping.CELL).astype(int)
        if 0 <= row < shape[0] and 0 <= col < shape[1]:
            occupied[row, col] = True
    return forest_ground.measure_distance_world(occupied) <= CANOPY_REACH_WORLD


def measure_region_sizes_hectares(regions: np.ndarray) -> np.ndarray:
    labels: np.ndarray
    labels, _ = relief_raster.label_components(regions)
    return np.bincount(labels.ravel())[1:] * forest_ground.CELL_HECTARES


def measure_woodland_profile(
    shape: tuple[int, int],
    points_world: np.ndarray,
    playable: np.ndarray | None = None,
) -> WoodlandProfile:
    if not len(points_world):
        return WoodlandProfile()
    canopy: np.ndarray = build_canopy_mask(shape, points_world)
    regions: np.ndarray = relief_raster.drop_small_components(canopy, MIN_REGION_CELLS)
    sizes_hectares: np.ndarray = measure_region_sizes_hectares(regions)
    quantiles: np.ndarray = (
        np.percentile(sizes_hectares, REGION_PERCENTILES)
        if len(sizes_hectares)
        else np.zeros(len(REGION_PERCENTILES))
    )
    padded: np.ndarray = np.pad(regions.astype(int), 1)
    edge_world: float = float(
        sum(np.abs(np.diff(padded, axis=axis)).sum() for axis in (0, 1)) * shaping.CELL
    )
    area_square_world: float = float(np.count_nonzero(regions) * shaping.CELL**2)
    holes: np.ndarray = relief_raster.drop_small_components(
        relief_raster.fill_holes(regions) & ~regions, MIN_GLADE_CELLS
    )
    holes_hectares: np.ndarray = measure_region_sizes_hectares(holes)
    glade_radius_world: float = (
        float(
            np.median(
                np.sqrt(
                    holes_hectares
                    / forest_ground.CELL_HECTARES
                    * shaping.CELL**2
                    / math.pi
                )
            )
        )
        if holes.any()
        else 0.0
    )
    depth_world: np.ndarray = measure_interior_distance_world(regions)
    outer_distance_world: np.ndarray = (
        forest_ground.measure_distance_world(playable)
        if playable is not None
        else np.zeros(shape)
    )
    outer_reaches_world: list[float] = []
    nearest_world: list[float] = []
    col: int
    row: int
    for index, point in enumerate(points_world):
        col, row = np.rint(point / shaping.CELL).astype(int)
        if not (0 <= row < shape[0] and 0 <= col < shape[1]):
            continue
        if outer_distance_world[row, col] > 0:
            outer_reaches_world.append(float(outer_distance_world[row, col]))
        if depth_world[row, col] < FEATHER_WIDTH_WORLD:
            continue
        distances_world: np.ndarray = np.linalg.norm(points_world - point, axis=1)
        distances_world[index] = np.inf
        if len(points_world) > 1:
            nearest_world.append(float(distances_world.min()))
    near: Connectivity = measure_connectivity(
        points_world, CONNECTION_DISTANCES_WORLD[0]
    )
    far: Connectivity = measure_connectivity(
        points_world, CONNECTION_DISTANCES_WORLD[1]
    )
    return WoodlandProfile(
        float(regions.mean()),
        *(float(value) for value in quantiles),
        edge_world / area_square_world if area_square_world else 0.0,
        float(np.median(nearest_world)) if nearest_world else 0.0,
        glade_radius_world,
        float(holes.sum() / max(1, regions.sum())),
        near.components,
        far.components,
        near.largest_share_ratio,
        far.largest_share_ratio,
        near.isolated_share_ratio,
        far.isolated_share_ratio,
        tree_count=len(points_world),
        trees_per_terrain_hectare=len(points_world)
        / (regions.size * forest_ground.CELL_HECTARES),
        trees_per_woodland_hectare=len(points_world)
        / (regions.sum() * forest_ground.CELL_HECTARES)
        if regions.any()
        else 0.0,
        trees_per_playable_hectare=count_points_in_mask(points_world, playable)
        / (playable.sum() * forest_ground.CELL_HECTARES)
        if playable is not None and playable.any()
        else 0.0,
        trees_per_outer_hectare=count_points_in_mask(points_world, ~playable)
        / ((~playable).sum() * forest_ground.CELL_HECTARES)
        if playable is not None and (~playable).any()
        else 0.0,
        outer_tree_distance_p50_world=float(np.median(outer_reaches_world))
        if outer_reaches_world
        else 0.0,
    )


def sample_point_slopes_degrees(points_world: np.ndarray, slopes_degrees: np.ndarray,
                                mask: np.ndarray) -> np.ndarray:
    """Slopes at the nearest vertex of each point that lies inside mask."""
    cells: np.ndarray = np.rint(points_world / shaping.CELL).astype(int)
    inside: np.ndarray = np.all(cells >= 0, axis=1) & np.all(cells < np.asarray(mask.shape[::-1]), axis=1)
    cells = cells[inside]
    cells = cells[mask[cells[:, 1], cells[:, 0]]]
    return slopes_degrees[cells[:, 1], cells[:, 0]]


def measure_slope_band_densities_per_hectare(points_world: np.ndarray, slopes_degrees: np.ndarray,
                                             playable: np.ndarray) -> tuple[float, ...]:
    tree_counts: np.ndarray = np.histogram(sample_point_slopes_degrees(points_world, slopes_degrees, playable),
                                           SLOPE_BAND_EDGES_DEGREES)[0]
    band_hectares: np.ndarray = (np.histogram(slopes_degrees[playable], SLOPE_BAND_EDGES_DEGREES)[0]
                                 * forest_ground.CELL_HECTARES)
    return tuple(float(count / hectares) if hectares else 0.0
                 for count, hectares in zip(tree_counts, band_hectares))


def measure_planted_slope_degrees(points_world: np.ndarray, slopes_degrees: np.ndarray,
                                  playable: np.ndarray) -> float:
    tree_slopes_degrees: np.ndarray = sample_point_slopes_degrees(points_world, slopes_degrees, playable)
    if not len(tree_slopes_degrees):
        return 0.0
    return float(np.percentile(tree_slopes_degrees, PLANTED_SLOPE_PERCENTILE))


def build_empty_rock_stands(shape: tuple[int, int]) -> RockStands:
    return RockStands(np.zeros(shape, dtype=bool), np.zeros(shape))


def build_rock_stands(rock: np.ndarray, slopes_degrees: np.ndarray, profile: WoodlandProfile) -> RockStands:
    """The rock cells no steeper than the reference's steepest planted slope, each at its band's density.
    A profile without slope bands (no trees, or measured before bands) plants no rock."""
    if not profile.slope_band_trees_per_playable_hectare:
        return build_empty_rock_stands(rock.shape)
    cells: np.ndarray = rock & (slopes_degrees <= profile.planted_slope_max_degrees)
    band_indices: np.ndarray = np.digitize(slopes_degrees, SLOPE_BAND_EDGES_DEGREES[1:-1])
    band_density_per_hectare: np.ndarray = np.asarray(profile.slope_band_trees_per_playable_hectare)[band_indices]
    return RockStands(cells, np.where(cells, band_density_per_hectare, 0.0))


def derive_regions(
    inter_trail_ground: np.ndarray,
    outer_margin: np.ndarray,
    keep_open: np.ndarray,
    dry_ground: np.ndarray,
) -> np.ndarray:
    # Route shoulders split candidate ground into faces; passability alone does not define tree cover.
    allowed: np.ndarray = (inter_trail_ground | outer_margin) & dry_ground & ~keep_open
    return relief_raster.drop_small_components(allowed, MIN_REGION_CELLS)


def build_sparse_stands(
    regions: np.ndarray,
    playable: np.ndarray,
    profile: WoodlandProfile,
    generator: np.random.Generator,
) -> np.ndarray:
    """Seeded stand discs inside regions, for a reference whose trees stand in groups on open ground rather than in
    closed forest (Tatooine). Each population zone gets as many stands of the reference's median canopy region as its
    learned trees per hectare fill; build_woodland_plan then spreads each zone's population over its stands alone."""
    trees_per_stand: float = profile.trees_per_woodland_hectare * profile.region_p50_hectares
    # A reference whose trees stand alone has no canopy region of MIN_REGION_CELLS; its trees stay scattered.
    if trees_per_stand <= 0:
        return regions
    # Each stand is a disc of the median canopy region's area, planted at the reference's trees per canopy hectare.
    stand_radius_world: float = math.sqrt(
        profile.region_p50_hectares * SQUARE_WORLD_PER_HECTARE / math.pi
    )
    centres_world: list[tuple[float, float]] = []
    zone: np.ndarray
    trees_per_hectare: float
    for zone, trees_per_hectare in iter_density_zones(playable, profile):
        stand_count: int = math.ceil(
            trees_per_hectare * zone.sum() * forest_ground.CELL_HECTARES / trees_per_stand
        )
        add_stand_centres(regions & zone, stand_count, stand_radius_world, centres_world, generator)
    stands: np.ndarray = np.zeros_like(regions)
    for centre_world in centres_world:
        stands |= (
            forest_ground.measure_grid_distances_world(regions.shape, centre_world)
            <= stand_radius_world
        )
    return stands & regions


def add_stand_centres(
    candidates: np.ndarray,
    stand_count: int,
    stand_radius_world: float,
    centres_world: list[tuple[float, float]],
    generator: np.random.Generator,
) -> None:
    """Append up to stand_count seeded centres on candidate cells to centres_world, each STAND_SEPARATION_RATIO stand
    radii from every centre already there."""
    cells: np.ndarray = np.argwhere(candidates)
    added_count: int = 0
    row: int
    col: int
    for index in generator.permutation(len(cells)):
        if added_count >= stand_count:
            return
        row, col = cells[index]
        centre_world: tuple[float, float] = (col * shaping.CELL, row * shaping.CELL)
        if any(
            math.dist(centre_world, existing) < stand_radius_world * STAND_SEPARATION_RATIO
            for existing in centres_world
        ):
            continue
        centres_world.append(centre_world)
        added_count += 1


def build_glades(
    regions: np.ndarray, profile: WoodlandProfile, generator: np.random.Generator
) -> np.ndarray:
    glades: np.ndarray = np.zeros_like(regions)
    if profile.glade_radius_world <= 0 or profile.glade_share_ratio <= 0:
        return glades
    radius_world: float = profile.glade_radius_world
    depth_world: np.ndarray = measure_interior_distance_world(regions)
    candidates: np.ndarray = np.argwhere(
        depth_world > radius_world + FEATHER_WIDTH_WORLD
    )
    target_cells: float = regions.sum() * min(
        profile.glade_share_ratio, MAX_GLADE_SHARE_RATIO
    )
    centres_world: list[tuple[float, float]] = []
    row: int
    col: int
    for index in generator.permutation(len(candidates)):
        row, col = candidates[index]
        centre_world: tuple[float, float] = (col * shaping.CELL, row * shaping.CELL)
        if any(
            math.dist(centre_world, existing) < radius_world * GLADE_SEPARATION_RATIO
            for existing in centres_world
        ):
            continue
        if glades.sum() >= target_cells:
            break
        glades |= (
            forest_ground.measure_grid_distances_world(regions.shape, centre_world)
            <= radius_world
        )
        centres_world.append(centre_world)
    return glades & regions


def count_points_in_mask(points_world: np.ndarray, mask: np.ndarray) -> int:
    cells: np.ndarray = np.rint(points_world / shaping.CELL).astype(int)
    inside: np.ndarray = np.all(cells >= 0, axis=1) & np.all(
        cells < np.asarray(mask.shape[::-1]), axis=1
    )
    cells = cells[inside]
    return int(mask[cells[:, 1], cells[:, 0]].sum())


def build_sampling_density_per_hectare(
    weights: np.ndarray,
    profile: WoodlandProfile,
    playable: np.ndarray | None,
    existing_world: np.ndarray,
    rock_density_per_hectare: np.ndarray,
) -> np.ndarray:
    fallback_spacing_world: float = float(
        np.clip(
            profile.interior_spacing_world * NEAREST_TO_LATTICE_RATIO,
            MIN_SPACING_WORLD,
            MAX_SPACING_WORLD,
        )
    )
    fallback_density_per_hectare: float = profile.trees_per_woodland_hectare or (
        SQUARE_WORLD_PER_HECTARE
        / (fallback_spacing_world**SPATIAL_DIMENSIONS * TRIANGLE_ROW_RATIO)
    )
    has_zone_densities: bool = (
        profile.trees_per_playable_hectare > 0 or profile.trees_per_outer_hectare > 0
    )
    if playable is None or not has_zone_densities:
        return weights * fallback_density_per_hectare + rock_density_per_hectare
    if profile.outer_tree_distance_p50_world > 0:
        # Reference outer trees extend playable stands; distant flat margins should not become isolated scatter.
        distance_world: np.ndarray = forest_ground.measure_distance_world(playable)
        weights = weights * np.exp(
            math.log(HALF_RATIO)
            * distance_world
            / profile.outer_tree_distance_p50_world
        )
    density_per_hectare: np.ndarray = rock_density_per_hectare.copy()
    zone: np.ndarray
    trees_per_hectare: float
    # Scale the population by each zone's area, then distribute what rock stands and existing trees leave of it
    # over safe gentle ground with feathered edges.
    for zone, trees_per_hectare in iter_density_zones(playable, profile):
        weighted_hectares: float = float(weights[zone].sum() * forest_ground.CELL_HECTARES)
        if weighted_hectares == 0:
            continue
        rock_population: float = float(rock_density_per_hectare[zone].sum() * forest_ground.CELL_HECTARES)
        population: float = max(
            0.0, trees_per_hectare * zone.sum() * forest_ground.CELL_HECTARES
            - count_points_in_mask(existing_world, zone) - rock_population)
        density_per_hectare[zone] += weights[zone] * population / weighted_hectares
    return density_per_hectare


def iter_population_zones(area: np.ndarray) -> Iterator[np.ndarray]:
    if not area.any():
        return
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.nonzero(area)
    row_edges: np.ndarray = np.linspace(rows.min(), rows.max() + 1, DENSITY_ZONE_AXIS_COUNT + 1, dtype=int)
    column_edges: np.ndarray = np.linspace(columns.min(), columns.max() + 1, DENSITY_ZONE_AXIS_COUNT + 1, dtype=int)
    row_start: int
    row_end: int
    column_start: int
    column_end: int
    for row_start, row_end in zip(row_edges, row_edges[1:]):
        for column_start, column_end in zip(column_edges, column_edges[1:]):
            zone: np.ndarray = np.zeros_like(area)
            zone[row_start:row_end, column_start:column_end] = area[row_start:row_end, column_start:column_end]
            yield zone


def iter_density_zones(playable: np.ndarray, profile: WoodlandProfile) -> Iterator[tuple[np.ndarray, float]]:
    zone: np.ndarray
    for zone in iter_population_zones(playable):
        yield zone, profile.trees_per_playable_hectare
    # Keep the outer margin pooled: subdividing it would force trees into distant corners despite the learned falloff.
    yield ~playable, profile.trees_per_outer_hectare


def cap_local_tree_populations(points_world: np.ndarray, existing_world: np.ndarray,
                               playable: np.ndarray | None, profile: WoodlandProfile,
                               generator: np.random.Generator) -> np.ndarray:
    has_zone_densities: bool = profile.trees_per_playable_hectare > 0 or profile.trees_per_outer_hectare > 0
    if playable is None or not has_zone_densities:
        return points_world
    cells: np.ndarray = np.rint(points_world / shaping.CELL).astype(int)
    kept: np.ndarray = np.ones(len(points_world), dtype=bool)
    # Bernoulli sampling can overshoot small local budgets; trim uniformly to retain the feathered distribution.
    zone: np.ndarray
    density_per_hectare: float
    for zone, density_per_hectare in iter_density_zones(playable, profile):
        indices: np.ndarray = np.flatnonzero(zone[cells[:, 1], cells[:, 0]])
        budget_count: int = max(0, round(density_per_hectare * zone.sum() * forest_ground.CELL_HECTARES)
                                - count_points_in_mask(existing_world, zone))
        if len(indices) > budget_count:
            kept[generator.choice(indices, len(indices) - budget_count, replace=False)] = False
    return points_world[kept]


def build_woodland_plan(
    regions: np.ndarray,
    profile: WoodlandProfile,
    seed: int,
    existing_world: np.ndarray,
    playable: np.ndarray | None = None,
    rock_stands: RockStands | None = None,
) -> WoodlandPlan:
    generator: np.random.Generator = np.random.default_rng(seed)
    glades: np.ndarray = build_glades(regions, profile, generator)
    planted: np.ndarray = regions & ~glades
    stands: RockStands = rock_stands or build_empty_rock_stands(regions.shape)
    planted_rock: np.ndarray = planted & stands.cells
    rock_density_per_hectare: np.ndarray = np.where(planted_rock, stands.density_per_hectare, 0.0)
    depth_world: np.ndarray = measure_interior_distance_world(planted)
    weights: np.ndarray = (
        np.where(
            depth_world < FEATHER_WIDTH_WORLD * EDGE_BAND_RATIO,
            EDGE_DENSITY_RATIO,
            np.where(depth_world < FEATHER_WIDTH_WORLD, MIDDLE_DENSITY_RATIO, 1.0),
        )
        * (planted & ~planted_rock)
    )
    density_per_hectare: np.ndarray = build_sampling_density_per_hectare(
        weights, profile, playable, existing_world, rock_density_per_hectare
    )
    peak_density_per_hectare: float = float(density_per_hectare.max())
    if peak_density_per_hectare == 0:
        return WoodlandPlan(
            regions, glades, np.empty((0, SPATIAL_DIMENSIONS)), MAX_SPACING_WORLD
        )
    learned_spacing_world: float = math.sqrt(
        SQUARE_WORLD_PER_HECTARE / (peak_density_per_hectare * TRIANGLE_ROW_RATIO)
    )
    spacing_world: float = float(
        np.clip(
            learned_spacing_world,
            MIN_SPACING_WORLD,
            MAX_SPACING_WORLD,
        )
    )
    lattice_density_per_hectare: float = SQUARE_WORLD_PER_HECTARE / (
        spacing_world**SPATIAL_DIMENSIONS * TRIANGLE_ROW_RATIO
    )
    points_world: list[tuple[float, float]] = []
    row_step_world: float = spacing_world * TRIANGLE_ROW_RATIO
    offset_world: np.ndarray = generator.uniform(0.0, spacing_world, size=2)
    col: int
    row: int
    for row_index, y_world in enumerate(
        np.arange(
            offset_world[1], (regions.shape[0] - 1) * shaping.CELL, row_step_world
        )
    ):
        start_world: float = (
            offset_world[0]
            + (row_index % ALTERNATE_ROW_PERIOD) * spacing_world * HALF_RATIO
        )
        for x_world in np.arange(
            start_world, (regions.shape[1] - 1) * shaping.CELL, spacing_world
        ):
            point: np.ndarray = (
                np.array((x_world, y_world))
                + generator.uniform(-LATTICE_JITTER_RATIO, LATTICE_JITTER_RATIO, size=2)
                * spacing_world
            )
            col, row = np.rint(point / shaping.CELL).astype(int)
            if not (0 <= row < regions.shape[0] and 0 <= col < regions.shape[1]):
                continue
            if not planted[row, col]:
                continue
            probability: float = min(
                1.0, float(density_per_hectare[row, col] / lattice_density_per_hectare)
            )
            if generator.random() > probability:
                continue
            if (
                len(existing_world)
                and np.linalg.norm(existing_world - point, axis=1).min()
                < spacing_world * MIN_NEIGHBOUR_SPACING_RATIO
            ):
                continue
            points_world.append((float(point[0]), float(point[1])))
    sampled_world: np.ndarray = cap_local_tree_populations(
        np.asarray(points_world).reshape(-1, SPATIAL_DIMENSIONS), existing_world, playable, profile, generator)
    if len(sampled_world) > MAX_CANOPY_OBJECTS:
        raise ValueError(
            f"Woodland exceeds {MAX_CANOPY_OBJECTS} trees; reduce the closed forest or outer margin"
        )
    return WoodlandPlan(
        regions, glades, sampled_world, spacing_world
    )
