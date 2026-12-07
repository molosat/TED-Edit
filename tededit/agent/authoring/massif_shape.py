"""Massif shape measures: each massif's spine (its medial line, tip to tip), how far that spine bends,
how slender the massif is along it and how convex it is, and how much open ground the massifs enclose.

Owns only these measures on a massif mask; finding massifs lives in relief_profile, drawing them in relief_generator.
Pure numpy: scipy is not a dependency (see relief_raster).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tededit import shaping
from . import relief_raster

# Spine: a minimum-cost path between the massif's two geodesically farthest cells, each step costing its length over
# the inset (distance to the massif edge) squared, so the path keeps to the middle of the body instead of hugging the
# inside of a bend as the plain shortest path does.
SPINE_CENTRING_POWER = 2.0
# The eight neighbour steps of the grid.
NEIGHBOUR_STEPS: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
# Net bend: the spine's heading is read on chords this long, sampled this often along it. Within one body half-width
# (the spine's deepest inset) of each tip the spine swings out to an outline corner, where a medial axis would fork,
# so that run is trimmed before the first and last headings are read: a trim of the local inset alone read a
# 120-degree synthetic arc as 26. A spine shorter than one chord after trimming has no axis to bend and reads 0.
SPINE_HEADING_CHORD_WORLD = 200.0
SPINE_SAMPLE_STEP_WORLD = 20.0
# Enclosed open ground: an open cell counts as enclosed when at least this many of its rays hit a
# massif within the reach.
ENCLOSURE_RAY_COUNT = 16
ENCLOSURE_BLOCKED_RAY_COUNT = 10
ENCLOSURE_REACH_WORLD = 900.0
# Convex hulls are taken over cell corners, so a full rectangle of cells reads a solidity of exactly 1.
CELL_HALF_WIDTH_CELLS = 0.5
# A spine runs between tip cell centres; half a cell beyond each tip reaches the massif's edge.
SPINE_TIP_ALLOWANCE_CELLS = 1.0
# Below this many cells a massif has no measurable spine (one cell has no direction).
MIN_SPINE_CELLS = 2


@dataclass(frozen=True)
class MassifShapes:
    """Per massif of a mask (in label order): area, spine length tip to tip, net spine bend and solidity (area over
    convex hull area)."""
    areas_world2: np.ndarray
    spine_lengths_world: np.ndarray
    net_bends_degrees: np.ndarray
    solidities: np.ndarray

    @property
    def count(self) -> int:
        return len(self.areas_world2)

    @property
    def slendernesses(self) -> np.ndarray:
        """Spine length over mean width (area over spine length), which is spine length squared over area: a disc
        reads about 1.6 (its corner-to-corner spine runs a little past the diameter), a straight super-ellipse about
        1.4 times its axis ratio (relief_generator.SLENDERNESS_PER_ELONGATION_RATIO)."""
        return np.square(self.spine_lengths_world) / self.areas_world2

    def measure_area_weighted_slenderness(self) -> float:
        """Slenderness averaged over the massifs by area, geometrically (a ratio); 0 without any. The big ridges that
        carry a map's bend are its slender ones (shipped Hoth: 7.1 against a median of 3.9)."""
        if not self.count:
            return 0.0
        return float(np.exp(np.dot(self.areas_world2, np.log(self.slendernesses)) / self.areas_world2.sum()))

    def measure_area_weighted_bend_degrees(self) -> float:
        """Net spine bend averaged over the massifs by area, so a large arc outweighs a small lump; 0 without any."""
        if not self.count:
            return 0.0
        return float(np.dot(self.areas_world2, self.net_bends_degrees) / self.areas_world2.sum())


def _measure_step_lengths() -> np.ndarray:
    return np.hypot(*np.array(NEIGHBOUR_STEPS, dtype=np.float64).T)


def _shift_values(field: np.ndarray, row_step: int, col_step: int, fill: float) -> np.ndarray:
    """field[row - row_step, col - col_step] at every cell, fill where that lies off the grid."""
    padded: np.ndarray = np.pad(field, 1, constant_values=fill)
    return padded[1 - row_step:padded.shape[0] - 1 - row_step, 1 - col_step:padded.shape[1] - 1 - col_step]


def measure_path_costs(cells: np.ndarray, cell_costs: np.ndarray, source: tuple[int, int]) -> np.ndarray:
    """Least cost from source to every cell of cells over eight-neighbour steps inside cells, each step costing its
    length times the mean of its two cells' costs (inf outside cells). Relaxed to convergence (Bellman-Ford on the
    grid), which numpy does faster than a heap would in Python."""
    costs: np.ndarray = np.full(cells.shape, np.inf)
    costs[source] = 0.0
    step_lengths: np.ndarray = _measure_step_lengths()
    while True:
        best: np.ndarray = costs.copy()
        for (row_step, col_step), step_length in zip(NEIGHBOUR_STEPS, step_lengths):
            neighbour_costs: np.ndarray = _shift_values(costs, row_step, col_step, np.inf)
            neighbour_cell_costs: np.ndarray = _shift_values(cell_costs, row_step, col_step, np.inf)
            best = np.minimum(best, neighbour_costs + step_length * (cell_costs + neighbour_cell_costs) / 2.0)
        best = np.where(cells, best, np.inf)
        if np.array_equal(best, costs):
            return costs
        costs = best


def _trace_back(costs: np.ndarray, cell_costs: np.ndarray, end: tuple[int, int]) -> np.ndarray:
    """The least-cost path from measure_path_costs' source to end, as (row, col) cells from end back to the source."""
    path: list[tuple[int, int]] = [end]
    step_lengths: np.ndarray = _measure_step_lengths()
    current: tuple[int, int] = end
    while costs[current] > 0.0:
        options: list[tuple[float, tuple[int, int]]] = []
        for (row_step, col_step), step_length in zip(NEIGHBOUR_STEPS, step_lengths):
            neighbour: tuple[int, int] = (current[0] + row_step, current[1] + col_step)
            is_on_grid: bool = 0 <= neighbour[0] < costs.shape[0] and 0 <= neighbour[1] < costs.shape[1]
            if is_on_grid and np.isfinite(costs[neighbour]):
                arrival: float = float(costs[neighbour]
                                       + step_length * (cell_costs[current] + cell_costs[neighbour]) / 2.0)
                options.append((arrival, neighbour))
        current = min(options)[1]
        path.append(current)
    return np.array(path, dtype=np.float64)


def _find_farthest(costs: np.ndarray) -> tuple[int, int]:
    finite: np.ndarray = np.where(np.isfinite(costs), costs, -1.0)
    return tuple(int(index) for index in np.unravel_index(int(np.argmax(finite)), costs.shape))


def find_spine_cells(massif: np.ndarray) -> np.ndarray:
    """The spine of one connected massif: (row, col) cells of the centred least-cost path between its two
    geodesically farthest cells (tip to tip)."""
    inset_cells: np.ndarray = relief_raster.measure_distance_cells(~massif)
    deepest: tuple[int, int] = tuple(int(index)
                                     for index in np.unravel_index(int(np.argmax(inset_cells)), massif.shape))
    unit_costs: np.ndarray = np.ones(massif.shape)
    first_tip: tuple[int, int] = _find_farthest(measure_path_costs(massif, unit_costs, deepest))
    second_tip: tuple[int, int] = _find_farthest(measure_path_costs(massif, unit_costs, first_tip))
    centring_costs: np.ndarray = 1.0 / np.maximum(inset_cells, 1.0) ** SPINE_CENTRING_POWER
    costs: np.ndarray = measure_path_costs(massif, centring_costs, first_tip)
    return _trace_back(costs, centring_costs, second_tip)


def _resample(path_cells: np.ndarray, step_cells: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every step_cells along the path and their arc length from its start, in cells."""
    arc_cells: np.ndarray = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(path_cells, axis=0).T))))
    stations: np.ndarray = np.arange(0.0, arc_cells[-1] + step_cells / 2.0, step_cells)
    stations = np.minimum(stations, arc_cells[-1])
    points: np.ndarray = np.column_stack((np.interp(stations, arc_cells, path_cells[:, 0]),
                                          np.interp(stations, arc_cells, path_cells[:, 1])))
    return points, stations


def _trim_tip_runs(points: np.ndarray, stations: np.ndarray, inset_cells: np.ndarray) -> np.ndarray:
    """points without the run within one body half-width of each tip (see SPINE_HEADING_CHORD_WORLD)."""
    half_width_cells: float = float(inset_cells[np.rint(points[:, 0]).astype(int),
                                                np.rint(points[:, 1]).astype(int)].max())
    keep: np.ndarray = (stations >= half_width_cells) & (stations[-1] - stations >= half_width_cells)
    return points[keep]


def measure_net_bend_degrees(path_cells: np.ndarray, inset_cells: np.ndarray) -> float:
    """How far the spine's heading turns from its first chord to its last, through every turn between (so a ridge
    curling round a basin can read over 180)."""
    step_cells: float = SPINE_SAMPLE_STEP_WORLD / shaping.CELL
    points: np.ndarray
    stations: np.ndarray
    points, stations = _resample(path_cells, step_cells)
    trimmed: np.ndarray = _trim_tip_runs(points, stations, inset_cells)
    chord_steps: int = round(SPINE_HEADING_CHORD_WORLD / SPINE_SAMPLE_STEP_WORLD)
    if len(trimmed) <= chord_steps:
        return 0.0
    chords: np.ndarray = trimmed[chord_steps:] - trimmed[:-chord_steps]
    headings_radians: np.ndarray = np.unwrap(np.arctan2(chords[:, 0], chords[:, 1]))
    return float(abs(math.degrees(headings_radians[-1] - headings_radians[0])))


def _measure_hull_area_cells(cells: np.ndarray) -> float:
    """Area of the convex hull of the cells' corners (Andrew's monotone chain)."""
    corners: np.ndarray = (cells[:, None, :] + np.array([[-CELL_HALF_WIDTH_CELLS, -CELL_HALF_WIDTH_CELLS],
                                                         [-CELL_HALF_WIDTH_CELLS, CELL_HALF_WIDTH_CELLS],
                                                         [CELL_HALF_WIDTH_CELLS, -CELL_HALF_WIDTH_CELLS],
                                                         [CELL_HALF_WIDTH_CELLS, CELL_HALF_WIDTH_CELLS]])).reshape(-1, 2)
    points: list[tuple[float, float]] = sorted(set(map(tuple, corners.tolist())))

    def cross(origin: tuple[float, float], first: tuple[float, float], second: tuple[float, float]) -> float:
        return ((first[0] - origin[0]) * (second[1] - origin[1])
                - (first[1] - origin[1]) * (second[0] - origin[0]))

    def build_chain(ordered: list[tuple[float, float]]) -> list[tuple[float, float]]:
        chain: list[tuple[float, float]] = []
        for point in ordered:
            while len(chain) >= 2 and cross(chain[-2], chain[-1], point) <= 0.0:
                chain.pop()
            chain.append(point)
        return chain[:-1]

    hull: np.ndarray = np.array(build_chain(points) + build_chain(points[::-1]))
    # Shoelace formula.
    return float(abs(np.dot(hull[:, 0], np.roll(hull[:, 1], -1)) - np.dot(hull[:, 1], np.roll(hull[:, 0], -1))) / 2.0)


def _crop_to_bounds(mask: np.ndarray) -> np.ndarray:
    """mask cut to its bounding box with one empty cell of margin, so the distance to its edge reads true."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(mask)
    return np.pad(mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1], 1)


def measure_massif_shapes(massifs: np.ndarray) -> MassifShapes:
    """The spine length, net bend and solidity of every four-connected massif of the mask."""
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(massifs)
    areas: list[float] = []
    lengths: list[float] = []
    bends: list[float] = []
    solidities: list[float] = []
    for label in range(1, count + 1):
        massif: np.ndarray = _crop_to_bounds(labels == label)
        cell_count: int = int(massif.sum())
        areas.append(cell_count * shaping.CELL ** 2)
        solidities.append(cell_count / _measure_hull_area_cells(np.argwhere(massif).astype(np.float64)))
        if cell_count < MIN_SPINE_CELLS:
            lengths.append(shaping.CELL)
            bends.append(0.0)
            continue
        spine_cells: np.ndarray = find_spine_cells(massif)
        lengths.append(float(np.hypot(*np.diff(spine_cells, axis=0).T).sum() + SPINE_TIP_ALLOWANCE_CELLS) * shaping.CELL)
        bends.append(measure_net_bend_degrees(spine_cells, relief_raster.measure_distance_cells(~massif)))
    return MassifShapes(np.array(areas), np.array(lengths), np.array(bends), np.array(solidities))


def measure_enclosed_open_share(massifs: np.ndarray, region: np.ndarray) -> float:
    """Share of region's open ground (no massif) from which at least ENCLOSURE_BLOCKED_RAY_COUNT of
    ENCLOSURE_RAY_COUNT rays meet a massif within ENCLOSURE_REACH_WORLD: ground held in a basin or bay; 0 without
    open ground."""
    open_ground: np.ndarray = region & ~massifs
    if not open_ground.any():
        return 0.0
    reach_cells: int = round(ENCLOSURE_REACH_WORLD / shaping.CELL)
    blocked_rays: np.ndarray = np.zeros(massifs.shape, dtype=np.int32)
    for angle_radians in np.linspace(0.0, 2.0 * math.pi, ENCLOSURE_RAY_COUNT, endpoint=False):
        is_hit: np.ndarray = np.zeros(massifs.shape, dtype=bool)
        for distance_cells in range(1, reach_cells + 1):
            row_step: int = round(math.sin(angle_radians) * distance_cells)
            col_step: int = round(math.cos(angle_radians) * distance_cells)
            # A massif cell at (row + row_step, col + col_step) blocks this ray from (row, col).
            is_hit |= _shift_far(massifs, row_step, col_step)
        blocked_rays += is_hit
    return float(np.mean(blocked_rays[open_ground] >= ENCLOSURE_BLOCKED_RAY_COUNT))


def _shift_far(mask: np.ndarray, row_step: int, col_step: int) -> np.ndarray:
    """mask[row + row_step, col + col_step] at every cell, False where that lies off the grid."""
    shifted: np.ndarray = np.zeros(mask.shape, dtype=bool)
    rows: int
    cols: int
    rows, cols = mask.shape
    target_rows: slice = slice(max(-row_step, 0), rows - max(row_step, 0))
    target_cols: slice = slice(max(-col_step, 0), cols - max(col_step, 0))
    source_rows: slice = slice(max(row_step, 0), rows - max(-row_step, 0))
    source_cols: slice = slice(max(col_step, 0), cols - max(-col_step, 0))
    shifted[target_rows, target_cols] = mask[source_rows, source_cols]
    return shifted
