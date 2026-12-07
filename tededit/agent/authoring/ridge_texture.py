"""Ridge texture measures: how ragged a map's rock bands are. On
the Steep bodies (Steep closed by one cell, at least RIDGE_MIN_HECTARES): outline raggedness, spurs, bays and thin
share, and width and crest variation along each body's spine; on the massifs, how far their crest heights spread.

Owns only these measures; relief_profile stores them in a ReliefProfile and relief_generator draws bent massifs to
them. Pure numpy: scipy is not a dependency (see relief_raster).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tededit import shaping, slope_rule
from . import massif_shape, relief_raster

# A Steep body is Steep closed by one cell, so a one-cell notch does not split a band; under half a hectare it is a
# fragment, not a ridge.
RIDGE_CLOSE_STEPS = 1
RIDGE_MIN_HECTARES = 0.5
# relief_profile's value; importing it from there would be circular (relief_profile imports this module).
SQUARE_WORLD_PER_HECTARE = 10_000.0
WORLD_PER_KM = 1_000.0
# Raggedness: the outline's length at the cell scale over its length once the body is low-passed at this scale.
RIDGE_OUTLINE_SMOOTH_WORLD = 200.0
# The smooth outline is where the low-passed body covers half a cell.
SMOOTH_OUTLINE_LEVEL_RATIO = 0.5
# Spurs and bays: pieces at least this many cells that an opening (closing) by a disc of SPUR_RADIUS_WORLD takes off
# (fills in), per km of the opened core's outline. Thin share: the share of body an opening by THIN_RADIUS_WORLD
# removes, the parts of a band narrower than twice that.
SPUR_RADIUS_WORLD = 40.0
THIN_RADIUS_WORLD = 80.0
MIN_SPUR_CELLS = 3
# Width and crest along the spine skip this share of its stations at each end, where the spine swings to a corner.
SPINE_END_TRIM_RATIO = 0.1
# The crest at a spine station is the highest height within this many cells of it.
CREST_REACH_CELLS = 2
# Crest heights are read over the open ground's median (the floor); a crest at or under it counts as this, so a
# sunken body does not break the logarithm.
MIN_CREST_WORLD = 1.0


@dataclass(frozen=True)
class RidgeTexture:
    """Area-weighted means over the Steep bodies, plus the massifs' crest spread. All 0 without any body."""
    perimeter_ratio: float      # outline at the cell scale over outline at RIDGE_OUTLINE_SMOOTH_WORLD
    spurs_per_km: float
    bays_per_km: float
    thin_share: float           # share of Steep-body area thinner than twice THIN_RADIUS_WORLD
    width_cv: float             # coefficient of variation of the body width along its spine
    crest_cv: float             # coefficient of variation of the crest height along its spine
    massif_peak_log_sd: float   # standard deviation of the log crest median over the massifs


EMPTY_RIDGE_TEXTURE: RidgeTexture = RidgeTexture(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _measure_perimeter_cells(mask: np.ndarray) -> int:
    return (int(np.count_nonzero(mask[1:, :] != mask[:-1, :]))
            + int(np.count_nonzero(mask[:, 1:] != mask[:, :-1])))


def _open_mask(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """mask opened by a disc of radius_cells: every cell within reach of a cell whose disc lies inside mask."""
    core: np.ndarray = relief_raster.measure_distance_cells(~mask) > radius_cells
    if not core.any():
        return core
    return relief_raster.measure_distance_cells(core) <= radius_cells


def _close_mask(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    grown: np.ndarray = relief_raster.measure_distance_cells(mask) <= radius_cells
    return relief_raster.measure_distance_cells(~grown) > radius_cells


def _count_pieces(mask: np.ndarray) -> int:
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(mask)
    return int(np.count_nonzero(np.bincount(labels.ravel(), minlength=count + 1)[1:] >= MIN_SPUR_CELLS))


def _find_ridge_bodies(heights_world: np.ndarray, region: np.ndarray) -> np.ndarray:
    steep: np.ndarray = slope_rule.steep_plane_world(heights_world) & region
    closed: np.ndarray = relief_raster.shrink_mask(relief_raster.grow_mask(steep, RIDGE_CLOSE_STEPS),
                                                   RIDGE_CLOSE_STEPS)
    min_cells: int = math.ceil(RIDGE_MIN_HECTARES * SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2)
    return relief_raster.drop_small_components(closed, min_cells)


def _measure_spine_profiles(body: np.ndarray, crest_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Width and crest height at each spine station of one body, its end runs trimmed. Read on the body's bounding
    box plus one empty cell, so the spine search costs the body's size, not the map's."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(body)
    window: tuple[slice, slice] = (slice(max(rows.min() - 1, 0), rows.max() + 2),
                                   slice(max(cols.min() - 1, 0), cols.max() + 2))
    cropped: np.ndarray = body[window]
    spine: np.ndarray = massif_shape.find_spine_cells(cropped).astype(int)
    widths_world: np.ndarray = (2.0 * relief_raster.measure_distance_cells(~cropped)[spine[:, 0], spine[:, 1]]
                                * shaping.CELL)
    crests_world: np.ndarray = crest_world[window][spine[:, 0], spine[:, 1]]
    trim: int = max(1, int(len(spine) * SPINE_END_TRIM_RATIO))
    # A spine too short to trim keeps all its stations.
    if len(spine) <= 2 * trim + 1:
        return widths_world, crests_world
    return widths_world[trim:-trim], crests_world[trim:-trim]


def _measure_cv(values: np.ndarray) -> float:
    mean: float = float(values.mean())
    return float(values.std()) / mean if mean > 0.0 else 0.0


def _measure_peak_log_sd(massifs: np.ndarray, crest_world: np.ndarray) -> float:
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(massifs)
    medians_world: list[float] = []
    for label in range(1, count + 1):
        massif: np.ndarray = labels == label
        _widths, crests_world = _measure_spine_profiles(massif, crest_world)
        medians_world.append(max(float(np.median(crests_world)), MIN_CREST_WORLD))
    return float(np.log(medians_world).std()) if medians_world else 0.0


def measure_ridge_texture(heights_world: np.ndarray, region: np.ndarray, massifs: np.ndarray,
                          floor_world: float) -> RidgeTexture:
    """The ridge texture of heights_world over region; massifs is relief_profile.find_massifs' mask, floor_world the
    open ground's datum the crests are read over."""
    bodies: np.ndarray = _find_ridge_bodies(heights_world, region)
    if not bodies.any():
        return EMPTY_RIDGE_TEXTURE
    crest_world: np.ndarray = relief_raster.reduce_window(heights_world, CREST_REACH_CELLS, np.maximum) - floor_world
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(bodies)
    areas: list[float] = []
    perimeter_ratios: list[float] = []
    width_cvs: list[float] = []
    crest_cvs: list[float] = []
    for label in range(1, count + 1):
        body: np.ndarray = labels == label
        smooth: np.ndarray = (relief_raster.low_pass_relief(body.astype(np.float64), RIDGE_OUTLINE_SMOOTH_WORLD)
                              >= SMOOTH_OUTLINE_LEVEL_RATIO)
        # A body too thin to survive the low-pass has no smooth outline to compare with.
        if not smooth.any():
            continue
        widths_world, crests_world = _measure_spine_profiles(body, crest_world)
        areas.append(float(body.sum()))
        perimeter_ratios.append(_measure_perimeter_cells(body) / _measure_perimeter_cells(smooth))
        width_cvs.append(_measure_cv(widths_world))
        crest_cvs.append(_measure_cv(np.maximum(crests_world, MIN_CREST_WORLD)))
    if not areas:
        return EMPTY_RIDGE_TEXTURE
    spur_core: np.ndarray = _open_mask(bodies, SPUR_RADIUS_WORLD / shaping.CELL)
    core_km: float = max(_measure_perimeter_cells(spur_core) * shaping.CELL / WORLD_PER_KM, shaping.CELL / WORLD_PER_KM)
    thin_core: np.ndarray = _open_mask(bodies, THIN_RADIUS_WORLD / shaping.CELL)
    return RidgeTexture(
        perimeter_ratio=float(np.average(perimeter_ratios, weights=areas)),
        spurs_per_km=_count_pieces(bodies & ~spur_core) / core_km,
        bays_per_km=_count_pieces(_close_mask(bodies, SPUR_RADIUS_WORLD / shaping.CELL) & ~bodies) / core_km,
        thin_share=float(np.count_nonzero(bodies & ~thin_core)) / float(bodies.sum()),
        width_cv=float(np.average(width_cvs, weights=areas)),
        crest_cv=float(np.average(crest_cvs, weights=areas)),
        massif_peak_log_sd=_measure_peak_log_sd(massifs, crest_world))
