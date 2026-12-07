"""Feature-bound props: prop types a planet's skirmish map stands beside one water feature.

Shipped Dantooine stands its waterfall spray a median 20 from a waterfall track, where a random playable point lies
2,125 away, and its cattails 40 from the river ribbon against 1,077; its rock clusters and other ground cover lie 60%
to 100% of the random distance from either. This module owns the feature distance fields (river ribbon tracks,
waterfall tracks, standing water), learning which prop types are bound to which feature and how near it they stand
(their reach and the distance bins they fill), and the acceptance that places them at those distances in a session.
It does not scatter (tools_objects does) and lays no feature.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tededit import shaping
from tededit.agent.authoring import relief_raster
from tededit.document import MapDocument

from . import reference

# The features a prop type can be bound to, in the order a tie between their ratios is broken.
FEATURE_WATERFALL = "waterfall"
FEATURE_RIVER = "river ribbon"
FEATURE_STANDING_WATER = "standing water"
# Track texture names that mark a waterfall and a river ribbon (shipped W_waterfall_01, W_River_12).
FEATURE_TRACK_NAME_PARTS: dict[str, str] = {FEATURE_WATERFALL: "waterfall", FEATURE_RIVER: "river"}
# A type is bound to a feature when its objects' median distance to it is under this share of a random playable
# point's median distance to it. Shipped Dantooine: spray 0.009 to its waterfalls, cattails 0.037 and ground cover C
# 0.063 to its ribbon; every other type there 0.6 to 1.0.
MAX_BOUND_DISTANCE_RATIO = 0.25
# A bound type stands within this percentile of its reference objects' distances to the feature...
BOUND_REACH_PERCENT = 90.0
# ...and fills that reach as they do: their distances within it split into this many equally filled bins, each bin
# accepted in proportion to its reference share over the session area's share of it (tools_objects' slope bins work
# the same way). by reach alone Dantooine's spray stood a median 135 from its waterfall against the
# reference's 20, which reads as spray on dry ground.
DISTANCE_BIN_COUNT = 4
# Tracks are rasterized by sampling their segments this finely, so no grid vertex along them is skipped.
TRACK_SAMPLE_SPACING_WORLD = shaping.CELL / 2


@dataclass(frozen=True)
class FeatureBinding:
    """The feature a prop type stands beside on its reference, and how near: the session places it only within
    reach_world of that feature, filling the distance bins as the reference does."""
    feature: str
    distance_ratio: float
    reach_world: float
    # DISTANCE_BIN_COUNT quantile bins of the type's distances within reach; outer edges 0 and reach_world.
    distance_bin_edges_world: tuple[float, ...]
    # The reference's share of the type in each bin: equal unless tied distances merge quantiles.
    distance_bin_shares: tuple[float, ...]


def _rasterize_tracks(document: MapDocument, name_part: str) -> np.ndarray:
    """Grid vertices under the centre line of every track whose texture names name_part."""
    rows: int
    columns: int
    rows, columns = document.heights.shape
    covered: np.ndarray = np.zeros((rows, columns), dtype=bool)
    for track in document.tracks or ():
        if name_part not in str(track.texture).casefold() or len(track.points) < 2:
            continue
        xy: np.ndarray = np.asarray(track.points, dtype=np.float64)[:, :2]
        for start, end in zip(xy[:-1], xy[1:]):
            step_count: int = max(1, int(np.ceil(np.linalg.norm(end - start) / TRACK_SAMPLE_SPACING_WORLD)))
            samples: np.ndarray = start + np.linspace(0.0, 1.0, step_count + 1)[:, None] * (end - start)
            column_indices: np.ndarray = np.rint(samples[:, 0] / shaping.CELL).astype(int)
            row_indices: np.ndarray = np.rint(samples[:, 1] / shaping.CELL).astype(int)
            is_on_grid: np.ndarray = ((column_indices >= 0) & (column_indices < columns)
                                      & (row_indices >= 0) & (row_indices < rows))
            covered[row_indices[is_on_grid], column_indices[is_on_grid]] = True
    return covered


def measure_feature_distances_world(document: MapDocument) -> dict[str, np.ndarray]:
    """Per feature the map holds, the distance from every grid vertex to it; a feature the map lacks is absent."""
    feature_masks: dict[str, np.ndarray] = {feature: _rasterize_tracks(document, name_part)
                                            for feature, name_part in FEATURE_TRACK_NAME_PARTS.items()}
    water_level_world: float | None = reference.read_water_level_world(document)
    if water_level_world is not None:
        feature_masks[FEATURE_STANDING_WATER] = document.heights * document.height_scale < water_level_world
    return {feature: relief_raster.measure_distance_cells(mask) * shaping.CELL
            for feature, mask in feature_masks.items() if mask.any()}


def sample_plane_at_points(plane: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """The plane's value (a feature distance, a plate mask) at the grid vertex nearest each (x, y) point, clipped to
    the grid."""
    rows: int
    columns: int
    rows, columns = plane.shape
    column_indices: np.ndarray = np.clip(np.rint(points_world[:, 0] / shaping.CELL).astype(int), 0, columns - 1)
    row_indices: np.ndarray = np.clip(np.rint(points_world[:, 1] / shaping.CELL).astype(int), 0, rows - 1)
    return plane[row_indices, column_indices]


def find_distance_bins(edges_world: tuple[float, ...], distances_world: np.ndarray) -> np.ndarray:
    """Each distance's bin among the DISTANCE_BIN_COUNT bins edges_world bound; a distance on an inner edge falls in
    the bin above it."""
    return np.clip(np.digitize(distances_world, np.asarray(edges_world)[1:-1]), 0, DISTANCE_BIN_COUNT - 1)


def build_feature_binding(feature: str, distance_ratio: float, type_distances_world: np.ndarray) -> FeatureBinding:
    """A binding with the type's reach (BOUND_REACH_PERCENT of its distances) and the bins its distances fill."""
    reach_world: float = float(np.percentile(type_distances_world, BOUND_REACH_PERCENT))
    within_reach_world: np.ndarray = type_distances_world[type_distances_world <= reach_world]
    edges_world: np.ndarray = np.quantile(within_reach_world, np.linspace(0.0, 1.0, DISTANCE_BIN_COUNT + 1))
    # The outer bins run to the feature itself and to the reach, so every distance within reach falls in a bin.
    edges_world[0] = 0.0
    edges_world[-1] = reach_world
    edges: tuple[float, ...] = tuple(float(edge) for edge in edges_world)
    shares: np.ndarray = (np.bincount(find_distance_bins(edges, within_reach_world), minlength=DISTANCE_BIN_COUNT)
                          / within_reach_world.size)
    return FeatureBinding(feature, distance_ratio, reach_world, edges, tuple(float(share) for share in shares))


def build_distance_acceptance(binding: FeatureBinding, area_distances_world: np.ndarray) -> np.ndarray:
    """Per distance bin, the share of candidate points to accept: the reference's share of the type in the bin over
    the scatter area's share of it, scaled so the likeliest bin accepts every point. An area with no vertex within
    reach, or none in a bin the reference fills, accepts none."""
    within_reach_world: np.ndarray = area_distances_world[area_distances_world <= binding.reach_world]
    if not within_reach_world.size:
        return np.zeros(DISTANCE_BIN_COUNT)
    area_shares: np.ndarray = (np.bincount(find_distance_bins(binding.distance_bin_edges_world, within_reach_world),
                                           minlength=DISTANCE_BIN_COUNT) / within_reach_world.size)
    weights: np.ndarray = np.divide(np.asarray(binding.distance_bin_shares), area_shares,
                                    out=np.zeros(DISTANCE_BIN_COUNT), where=area_shares > 0)
    if weights.max() <= 0:
        return np.zeros(DISTANCE_BIN_COUNT)
    return weights / weights.max()


def measure_distance_acceptance(binding: FeatureBinding, bin_acceptance: np.ndarray,
                                distances_world: np.ndarray) -> np.ndarray:
    """Per distance to the feature, the share of points at it to accept: its bin's acceptance, none past the reach."""
    bins: np.ndarray = find_distance_bins(binding.distance_bin_edges_world, distances_world)
    return np.where(distances_world <= binding.reach_world, bin_acceptance[bins], 0.0)


def learn_feature_bindings(document: MapDocument, playable_objects: reference.PlayableObjects,
                           type_names: set[str]) -> dict[str, FeatureBinding]:
    """The bound types among type_names on a reference map, by type (learn_feature_binding)."""
    feature_distances_world: dict[str, np.ndarray] = measure_feature_distances_world(document)
    if not feature_distances_world:
        return {}
    playable: np.ndarray = reference.build_playable_mask(document)
    bindings: dict[str, FeatureBinding] = {}
    for object_type in playable_objects.types:
        if object_type.name not in type_names:
            continue
        binding: FeatureBinding | None = learn_feature_binding(list(object_type.positions_world),
                                                               feature_distances_world, playable)
        if binding is not None:
            bindings[object_type.name] = binding
    return bindings


def learn_feature_binding(positions_world: list[tuple[float, float]], feature_distances_world: dict[str, np.ndarray],
                          playable: np.ndarray) -> FeatureBinding | None:
    """The feature the type's objects stand nearest relative to a random playable point, when that ratio is under
    MAX_BOUND_DISTANCE_RATIO; None for a type the reference scatters regardless of its features."""
    points_world: np.ndarray = np.asarray(positions_world, dtype=np.float64)
    best: FeatureBinding | None = None
    for feature, distances_world in feature_distances_world.items():
        random_median_world: float = float(np.median(distances_world[playable]))
        if random_median_world <= 0:
            # The feature covers most of the playable area, so nearness to it says nothing.
            continue
        type_distances_world: np.ndarray = sample_plane_at_points(distances_world, points_world)
        ratio: float = float(np.median(type_distances_world)) / random_median_world
        if ratio < MAX_BOUND_DISTANCE_RATIO and (best is None or ratio < best.distance_ratio):
            best = build_feature_binding(feature, ratio, type_distances_world)
    return best
