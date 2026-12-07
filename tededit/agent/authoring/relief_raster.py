"""Raster primitives for learned relief: smooth lattice noise, domain warp, Gaussian low-pass, slope cap, mask
morphology, connected components, boundary tracing, distance transform and FFT convolution, all on numpy grids of
map vertices.

Owns only these grid operations (scipy is not a dependency, so they are written here). It knows nothing about
profiles, documents or tools; relief_profile measures with them and relief_generator synthesizes with them.
"""
from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from tededit import shaping
from tededit.terrain_noise import low_pass_world

# Relief scales are Gaussian scales with sigma = scale / 2 (the W13 design pass tuned them so); low_pass_world takes
# a wavelength with sigma = wavelength / pi, so a relief scale is this much longer as a low_pass_world wavelength.
RELIEF_SCALE_TO_WAVELENGTH_RATIO = math.pi / 2.0
# Catmull-Rom needs one lattice node before and two after every sample.
LATTICE_PAD_NODES = 3
LATTICE_LEAD_NODES = 1.0
FBM_GAIN_RATIO = 0.5
# Avoids dividing by zero when a noise field or a sum is exactly flat.
NORMALIZE_EPSILON = 1e-9
# Squared-distance columns are reduced in blocks of this many columns to bound memory.
DISTANCE_BLOCK_COLUMNS = 32
# A slope cap relaxes toward its cone envelope at most this many passes; each pass carries a cut one cell farther.
CAP_RELAXATION_MAX_PASSES = 40
CROSS_STEPS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
# trace_boundaries works on a doubled lattice so cell corners and edge midpoints are integers.
BOUNDARY_COORDINATE_SCALE = 2
PATH_INTERIOR_DEGREE = 2
MIN_BOUNDARY_PATH_POINTS = 3


def low_pass_relief(field: np.ndarray, scale_world: float) -> np.ndarray:
    """Gaussian low-pass with sigma = scale_world / 2, through terrain_noise.low_pass_world."""
    return low_pass_world(field, scale_world * RELIEF_SCALE_TO_WAVELENGTH_RATIO)


def measure_slope_degrees(heights_world: np.ndarray) -> np.ndarray:
    gradient_rows: np.ndarray
    gradient_cols: np.ndarray
    gradient_rows, gradient_cols = np.gradient(heights_world, shaping.CELL)
    return np.degrees(np.arctan(np.hypot(gradient_rows, gradient_cols)))


def smoothstep(position_ratio: np.ndarray) -> np.ndarray:
    clipped: np.ndarray = np.clip(position_ratio, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def normalize(field: np.ndarray) -> np.ndarray:
    """Zero mean, unit standard deviation."""
    return (field - field.mean()) / (field.std() + NORMALIZE_EPSILON)


def _build_cubic_upsampler(fine_count: int, spacing_cells: float) -> np.ndarray:
    """Matrix (fine x coarse) of Catmull-Rom weights: fine sample i sits at lattice coordinate i / spacing + 1."""
    coarse_count: int = int(math.ceil(fine_count / spacing_cells)) + LATTICE_PAD_NODES
    coordinates: np.ndarray = np.arange(fine_count) / spacing_cells + LATTICE_LEAD_NODES
    base: np.ndarray = np.floor(coordinates).astype(int)
    fraction: np.ndarray = coordinates - base
    weights: tuple[np.ndarray, ...] = (
        0.5 * (-fraction ** 3 + 2 * fraction ** 2 - fraction),
        0.5 * (3 * fraction ** 3 - 5 * fraction ** 2 + 2),
        0.5 * (-3 * fraction ** 3 + 4 * fraction ** 2 + fraction),
        0.5 * (fraction ** 3 - fraction ** 2))
    matrix: np.ndarray = np.zeros((fine_count, coarse_count))
    rows: np.ndarray = np.arange(fine_count)
    for node_offset, node_weights in enumerate(weights):
        matrix[rows, base - 1 + node_offset] += node_weights
    return matrix


def lattice_noise(shape: tuple[int, int], scale_world: float, generator: np.random.Generator) -> np.ndarray:
    """Smooth zero-mean unit-std noise: normals on a lattice of spacing scale_world, cubic-interpolated."""
    spacing_cells: float = max(scale_world / shaping.CELL, 1.0)
    row_upsampler: np.ndarray = _build_cubic_upsampler(shape[0], spacing_cells)
    col_upsampler: np.ndarray = _build_cubic_upsampler(shape[1], spacing_cells)
    coarse: np.ndarray = generator.standard_normal((row_upsampler.shape[1], col_upsampler.shape[1]))
    return normalize(row_upsampler @ coarse @ col_upsampler.T)


def fbm(shape: tuple[int, int], scale_world: float, octaves: int, generator: np.random.Generator,
        gain_ratio: float = FBM_GAIN_RATIO) -> np.ndarray:
    """Octaves of lattice noise, each half the scale and gain_ratio the weight of the last; unit std."""
    total: np.ndarray = np.zeros(shape)
    weight: float = 1.0
    for octave in range(octaves):
        total += weight * lattice_noise(shape, scale_world / 2 ** octave, generator)
        weight *= gain_ratio
    return normalize(total)


def sample_bilinear(field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """field read at fractional (rows, cols), clamped to the grid edge."""
    rows = np.clip(rows, 0.0, field.shape[0] - 1.0)
    cols = np.clip(cols, 0.0, field.shape[1] - 1.0)
    row_low: np.ndarray = np.minimum(np.floor(rows).astype(int), field.shape[0] - 2)
    col_low: np.ndarray = np.minimum(np.floor(cols).astype(int), field.shape[1] - 2)
    row_fraction: np.ndarray = rows - row_low
    col_fraction: np.ndarray = cols - col_low
    top: np.ndarray = (field[row_low, col_low] * (1 - col_fraction) + field[row_low, col_low + 1] * col_fraction)
    bottom: np.ndarray = (field[row_low + 1, col_low] * (1 - col_fraction)
                          + field[row_low + 1, col_low + 1] * col_fraction)
    return top * (1 - row_fraction) + bottom * row_fraction


def warp(field: np.ndarray, generator: np.random.Generator, scale_world: float, amplitude_world: float) -> np.ndarray:
    """field sampled at coordinates displaced by smooth noise, so straight or round outlines turn irregular."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(field.shape, dtype=np.float64)
    shift_cells: float = amplitude_world / shaping.CELL
    shift_rows: np.ndarray = lattice_noise(field.shape, scale_world, generator) * shift_cells
    shift_cols: np.ndarray = lattice_noise(field.shape, scale_world, generator) * shift_cells
    return sample_bilinear(field, rows + shift_rows, cols + shift_cols)


def _relax_toward_cone(heights: np.ndarray, rise_per_cell: float, lower: bool) -> np.ndarray:
    """The cone envelope of heights, by repeated eight-neighbour relaxation: lower (each cell at most its neighbour
    plus the rise over their distance) or upper (at least the neighbour minus it)."""
    envelope: np.ndarray = heights.copy()
    offsets: list[tuple[int, int, float]] = [(row_step, col_step, rise_per_cell * math.hypot(row_step, col_step))
                                             for row_step in (-1, 0, 1) for col_step in (-1, 0, 1)
                                             if row_step or col_step]
    for _ in range(CAP_RELAXATION_MAX_PASSES):
        before: np.ndarray = envelope
        for row_step, col_step, rise in offsets:
            padded: np.ndarray = np.pad(envelope, 1, mode="edge")
            neighbour: np.ndarray = padded[1 + row_step:1 + row_step + envelope.shape[0],
                                           1 + col_step:1 + col_step + envelope.shape[1]]
            envelope = np.minimum(envelope, neighbour + rise) if lower else np.maximum(envelope, neighbour - rise)
        if np.allclose(envelope, before):
            break
    return envelope


def cap_slopes(heights_world: np.ndarray, cap_degrees: float) -> np.ndarray:
    """heights_world with every slope limited to cap_degrees: peaks cut down to cones, then hollows filled up to
    inverted cones. Relaxation stops after CAP_RELAXATION_MAX_PASSES; wider forms than that keep a slightly steeper
    flank."""
    rise_per_cell: float = math.tan(math.radians(cap_degrees)) * shaping.CELL
    peaks_cut: np.ndarray = _relax_toward_cone(heights_world, rise_per_cell, lower=True)
    return _relax_toward_cone(peaks_cut, rise_per_cell, lower=False)


def _shift(mask: np.ndarray, row_step: int, col_step: int, fill: bool) -> np.ndarray:
    """mask moved by (row_step, col_step) cells, with fill entering at the edge it leaves."""
    padded: np.ndarray = np.pad(mask, 1, constant_values=fill)
    return padded[1 - row_step:padded.shape[0] - 1 - row_step, 1 - col_step:padded.shape[1] - 1 - col_step]


def grow_mask(mask: np.ndarray, steps: int) -> np.ndarray:
    """mask dilated by steps four-neighbour steps (a diamond)."""
    grown: np.ndarray = mask.copy()
    for _ in range(steps):
        grown = grown | np.logical_or.reduce([_shift(grown, *step, fill=False) for step in CROSS_STEPS])
    return grown


def shrink_mask(mask: np.ndarray, steps: int) -> np.ndarray:
    """mask eroded by steps four-neighbour steps; cells beyond the grid count as outside."""
    shrunk: np.ndarray = mask.copy()
    for _ in range(steps):
        shrunk = shrunk & np.logical_and.reduce([_shift(shrunk, *step, fill=False) for step in CROSS_STEPS])
    return shrunk


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Four-connected components of mask labelled 1..count (0 outside), by min-label propagation with jumps."""
    size: int = mask.size
    labels: np.ndarray = np.where(mask.ravel(), np.arange(size), size)
    while True:
        grid: np.ndarray = labels.reshape(mask.shape)
        padded: np.ndarray = np.pad(grid, 1, constant_values=size)
        neighbour_min: np.ndarray = np.minimum.reduce(
            [padded[1 - row_step:padded.shape[0] - 1 - row_step, 1 - col_step:padded.shape[1] - 1 - col_step]
             for row_step, col_step in CROSS_STEPS])
        updated: np.ndarray = np.where(mask, np.minimum(grid, neighbour_min), size).ravel()
        # Pointer jumping: a cell's label names a cell of the same component, whose own label is at least as small.
        inside: np.ndarray = updated < size
        updated[inside] = updated[updated[inside]]
        if np.array_equal(updated, labels):
            break
        labels = updated
    roots: np.ndarray
    compact: np.ndarray
    roots, compact = np.unique(labels, return_inverse=True)
    # The sentinel (outside the mask) sorts last; every real root takes 1..count.
    has_outside: bool = bool(roots[-1] == size)
    compact = np.where(labels == size, 0, compact + 1)
    return compact.reshape(mask.shape), len(roots) - int(has_outside)


def drop_small_components(mask: np.ndarray, min_cells: int) -> np.ndarray:
    labels: np.ndarray
    count: int
    labels, count = label_components(mask)
    sizes: np.ndarray = np.bincount(labels.ravel(), minlength=count + 1)
    keep: np.ndarray = sizes >= min_cells
    keep[0] = False
    return keep[labels]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """mask plus every outside region that does not reach the grid edge."""
    outside_labels: np.ndarray
    outside_labels, _ = label_components(~mask)
    edge_labels: np.ndarray = np.unique(np.concatenate((outside_labels[0], outside_labels[-1],
                                                        outside_labels[:, 0], outside_labels[:, -1])))
    return mask | ((outside_labels > 0) & ~np.isin(outside_labels, edge_labels))


def _trace_and_mark_path(start: tuple[int, int], neighbour: tuple[int, int],
                         adjacency: dict[tuple[int, int], list[tuple[int, int]]],
                         visited: set[frozenset[tuple[int, int]]]) -> np.ndarray:
    path: list[tuple[int, int]] = [start]
    previous: tuple[int, int] = start
    current: tuple[int, int] = neighbour
    while True:
        visited.add(frozenset((previous, current)))
        path.append(current)
        if current == start or len(adjacency[current]) != PATH_INTERIOR_DEGREE:
            break
        following: tuple[int, int] = next(point for point in adjacency[current] if point != previous)
        previous, current = current, following
    return np.asarray(path, dtype=float) / BOUNDARY_COORDINATE_SCALE


def trace_boundaries(plane: np.ndarray) -> Iterator[np.ndarray]:
    """Trace interfaces once, splitting at junctions instead of inventing connectivity."""
    adjacency: dict[tuple[int, int], list[tuple[int, int]]] = {}
    rows: np.ndarray
    columns: np.ndarray
    for axis in (0, 1):
        rows, columns = np.nonzero(np.diff(plane, axis=axis) != 0)
        for row, column in zip(rows.tolist(), columns.tolist()):
            if axis == 0:
                start: tuple[int, int] = (column * BOUNDARY_COORDINATE_SCALE - 1, row * BOUNDARY_COORDINATE_SCALE + 1)
                end: tuple[int, int] = (column * BOUNDARY_COORDINATE_SCALE + 1, row * BOUNDARY_COORDINATE_SCALE + 1)
            else:
                start = (column * BOUNDARY_COORDINATE_SCALE + 1, row * BOUNDARY_COORDINATE_SCALE - 1)
                end = (column * BOUNDARY_COORDINATE_SCALE + 1, row * BOUNDARY_COORDINATE_SCALE + 1)
            adjacency.setdefault(start, []).append(end)
            adjacency.setdefault(end, []).append(start)
    visited: set[frozenset[tuple[int, int]]] = set()
    # Open paths must start at a junction/end; remaining degree-two paths are rings.
    starts: list[tuple[int, int]] = sorted(adjacency, key=lambda point: len(adjacency[point]) == PATH_INTERIOR_DEGREE)
    for start in starts:
        for neighbour in adjacency[start]:
            if frozenset((start, neighbour)) in visited:
                continue
            points: np.ndarray = _trace_and_mark_path(start, neighbour, adjacency, visited)
            if len(points) >= MIN_BOUNDARY_PATH_POINTS:
                yield points


def measure_distance_cells(targets: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance in cells from every cell to the nearest target cell (inf when there is none)."""
    cols: np.ndarray = np.broadcast_to(np.arange(targets.shape[1], dtype=np.float64), targets.shape)
    # Along each row: the nearest target column to the left and to the right.
    left: np.ndarray = np.maximum.accumulate(np.where(targets, cols, -np.inf), axis=1)
    right: np.ndarray = np.minimum.accumulate(np.where(targets, cols, np.inf)[:, ::-1], axis=1)[:, ::-1]
    row_distance_squared: np.ndarray = np.square(np.minimum(cols - left, right - cols))
    row_offsets_squared: np.ndarray = np.square(np.arange(targets.shape[0])[:, None]
                                                - np.arange(targets.shape[0])[None, :]).astype(np.float64)
    distance_squared: np.ndarray = np.empty(targets.shape)
    # Then down each column: the squared distance is the best row offset squared plus that row's distance squared.
    for start in range(0, targets.shape[1], DISTANCE_BLOCK_COLUMNS):
        block: np.ndarray = row_distance_squared[:, start:start + DISTANCE_BLOCK_COLUMNS]
        distance_squared[:, start:start + DISTANCE_BLOCK_COLUMNS] = np.min(
            row_offsets_squared[:, :, None] + block[None, :, :], axis=1)
    return np.sqrt(distance_squared)


def find_local_maxima(field: np.ndarray) -> np.ndarray:
    """Cells at least as high as their eight neighbours (the grid edge repeats outward)."""
    padded: np.ndarray = np.pad(field, 1, mode="edge")
    neighbourhood_max: np.ndarray = np.max([padded[1 + row_step:padded.shape[0] - 1 + row_step,
                                                   1 + col_step:padded.shape[1] - 1 + col_step]
                                            for row_step in (-1, 0, 1) for col_step in (-1, 0, 1)], axis=0)
    return field >= neighbourhood_max


def reduce_window(field: np.ndarray, radius_cells: int, reducer: np.ufunc) -> np.ndarray:
    """field reduced by reducer (np.maximum or np.minimum) over the square of radius_cells around every cell, one axis
    at a time; the grid edge repeats outward."""
    window_cells: int = 2 * radius_cells + 1
    padded: np.ndarray = np.pad(field, radius_cells, mode="edge")
    along_rows: np.ndarray = reducer.reduce(np.lib.stride_tricks.sliding_window_view(padded, window_cells, axis=0),
                                            axis=-1)
    return reducer.reduce(np.lib.stride_tricks.sliding_window_view(along_rows, window_cells, axis=1), axis=-1)


def convolve(field: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """field convolved with an odd-sized centred kernel by FFT, zero beyond the grid; same shape as field."""
    full_shape: tuple[int, int] = (field.shape[0] + kernel.shape[0] - 1, field.shape[1] + kernel.shape[1] - 1)
    full: np.ndarray = np.fft.irfft2(np.fft.rfft2(field, full_shape) * np.fft.rfft2(kernel, full_shape), full_shape)
    half_rows: int = kernel.shape[0] // 2
    half_cols: int = kernel.shape[1] // 2
    return full[half_rows:half_rows + field.shape[0], half_cols:half_cols + field.shape[1]]
