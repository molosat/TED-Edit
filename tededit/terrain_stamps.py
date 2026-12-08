"""Generate terrain stamp targets from handles and measure mesa cliffs, without Qt."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import shaping, slope_rule
from .terrain import sample_height

STAMP_SHAPES = ("Crater", "Mesa", "Hill", "Basin")
MESA_BLOCKING_EDGE_SHARE_RATIO = 0.5
MESA_MIN_CLIFF_WIDTH_WORLD = shaping.CELL
STAMP_FOOT_HEIGHT_RATIO = 0.03
NOISE_CELL_RADIUS_RATIO = 0.25


@dataclass(frozen=True)
class StampSpec:
    shape: str
    centre: tuple[float, float]
    radius_world: float
    height_world: float
    rim_height_world: float
    rim_width_ratio: float
    top_ratio: float
    cliff_steepness_ratio: float
    falloff_ratio: float
    roughness_ratio: float
    seed: int
    blend_world: float
    angle_deg: float


def _calculate_cliff_width_world(spec: StampSpec) -> float:
    available_world: float = spec.radius_world * (1 - spec.top_ratio)
    return min(available_world, max(MESA_MIN_CLIFF_WIDTH_WORLD, available_world * (1 - spec.cliff_steepness_ratio)))


def _sample_value_noise(spec: StampSpec, local_x: np.ndarray, local_y: np.ndarray) -> np.ndarray:
    # Anchor the lattice to the stamp, so clipping or moving it keeps the same pattern.
    cell_world: float = spec.radius_world * NOISE_CELL_RADIUS_RATIO
    extent_cells: int = math.ceil(1 / NOISE_CELL_RADIUS_RATIO)
    side: int = extent_cells + extent_cells + 1
    lattice: np.ndarray = np.random.default_rng(spec.seed).uniform(-1, 1, (side, side))
    col: np.ndarray = np.clip(local_x / cell_world + extent_cells, 0, side - 1)
    row: np.ndarray = np.clip(local_y / cell_world + extent_cells, 0, side - 1)
    left: np.ndarray = np.minimum(col.astype(np.intp), side - 2)
    top: np.ndarray = np.minimum(row.astype(np.intp), side - 2)
    col_weight: np.ndarray = 1 - shaping._smoothstep_falloff(col - left, 1)
    row_weight: np.ndarray = 1 - shaping._smoothstep_falloff(row - top, 1)
    upper: np.ndarray = lattice[top, left] * (1 - col_weight) + lattice[top, left + 1] * col_weight
    lower: np.ndarray = lattice[top + 1, left] * (1 - col_weight) + lattice[top + 1, left + 1] * col_weight
    return upper * (1 - row_weight) + lower * row_weight


def stamp_window(spec: StampSpec, stored_heights: np.ndarray, *, height_scale: float = 1.0) -> shaping.Window | None:
    """Build a clipped world-height target from stored map heights; height_scale converts them to world units."""
    centre_x, centre_y = spec.centre
    reach_world: float = spec.radius_world + spec.blend_world
    box: tuple[slice, slice] | None = shaping._box(centre_x - reach_world, centre_x + reach_world,
                                                   centre_y - reach_world, centre_y + reach_world, stored_heights.shape)
    if box is None:
        return None
    rows: slice
    cols: slice
    rows, cols = box
    x: np.ndarray
    y: np.ndarray
    x, y = shaping._grid(rows, cols)
    offset_x: np.ndarray = x - centre_x
    offset_y: np.ndarray = y - centre_y
    distance: np.ndarray = np.hypot(offset_x, offset_y)
    weight: np.ndarray = shaping._smoothstep_falloff(distance - spec.radius_world, spec.blend_world)
    if not (weight > 0).any():
        return None
    ground: np.ndarray = stored_heights[rows, cols].astype(np.float64) * height_scale
    roughness: np.ndarray | float = 0.0
    if spec.roughness_ratio:
        angle_rad: float = math.radians(spec.angle_deg)
        cosine: float = math.cos(angle_rad)
        sine: float = math.sin(angle_rad)
        roughness = spec.height_world * spec.roughness_ratio * _sample_value_noise(
            spec, offset_x * cosine + offset_y * sine, offset_y * cosine - offset_x * sine)
    foot_height_world: float = spec.height_world * STAMP_FOOT_HEIGHT_RATIO
    target: np.ndarray
    if spec.shape == "Mesa":
        top_radius_world: float = spec.radius_world * spec.top_ratio
        top_height_world: float = sample_height(stored_heights, *spec.centre) * height_scale + spec.height_world
        top_share: np.ndarray = shaping._smoothstep_falloff(distance - top_radius_world, _calculate_cliff_width_world(spec))
        # The foot blends into local ground, while roughness leaves the top level.
        target = top_share * top_height_world + (1 - top_share) * (ground + foot_height_world + roughness)
    elif spec.shape == "Crater":
        rim_width_world: float = spec.radius_world * spec.rim_width_ratio
        bowl: np.ndarray = shaping._smoothstep_falloff(distance, spec.radius_world - rim_width_world)
        rim: np.ndarray = shaping._smoothstep_falloff(spec.radius_world - distance, rim_width_world)
        target = ground - spec.height_world * bowl + spec.rim_height_world * rim + roughness
    else:
        # Falloff is the fraction of the radius over which the centre tapers away.
        taper_world: float = spec.radius_world * spec.falloff_ratio
        profile: np.ndarray = shaping._smoothstep_falloff(distance - (spec.radius_world - taper_world), taper_world)
        direction: int = -1 if spec.shape == "Basin" else 1
        # Keep a shallow shoulder at the radius for the outer blend band.
        target = ground + direction * (foot_height_world + (spec.height_world - foot_height_world) * profile) + roughness
    return shaping.Window(rows, cols, weight.astype(np.float32), target)


def mesa_cliff_blocks(spec: StampSpec, heights: np.ndarray, height_scale: float,
                      *, window: shaping.Window | None = None) -> bool:
    """Measure the Mesa's cliff against the passability slope rule after clamping."""
    if window is None:
        window = stamp_window(spec, heights, height_scale=height_scale)
    if window is None:
        return False
    top_radius_world: float = spec.radius_world * spec.top_ratio
    cliff_edge_world: float = top_radius_world + _calculate_cliff_width_world(spec)
    centre_x, centre_y = spec.centre
    box: tuple[slice, slice] | None = shaping._box(centre_x - cliff_edge_world, centre_x + cliff_edge_world,
                                                   centre_y - cliff_edge_world, centre_y + cliff_edge_world, heights.shape)
    if box is None:
        return False
    cliff_rows, cliff_cols = box
    # The caller can supply the mirrored union. Read only the primary cliff and its normal stencil.
    local_rows: slice = slice(max(window.rows.start, cliff_rows.start - 1), min(window.rows.stop, cliff_rows.stop + 1))
    local_cols: slice = slice(max(window.cols.start, cliff_cols.start - 1), min(window.cols.stop, cliff_cols.stop + 1))
    source_rows: slice = slice(local_rows.start - window.rows.start, local_rows.stop - window.rows.start)
    source_cols: slice = slice(local_cols.start - window.cols.start, local_cols.stop - window.cols.start)
    window = shaping.Window(local_rows, local_cols, window.weight[source_rows, source_cols],
                            window.target[source_rows, source_cols])
    x: np.ndarray
    y: np.ndarray
    x, y = shaping._grid(window.rows, window.cols)
    distance: np.ndarray = np.hypot(x - spec.centre[0], y - spec.centre[1])
    cliff: np.ndarray = (distance >= top_radius_world) & (distance <= cliff_edge_world)
    cliff &= window.weight > 0
    if not cliff.any():
        return False
    # Keep one vertex of untouched terrain for the slope rule's normal stencil.
    expanded: shaping.Window = shaping.expand(window, heights.shape)
    new: np.ndarray
    new, _ = shaping.blend(heights[expanded.rows, expanded.cols], expanded, height_scale)
    first_row: int = window.rows.start - expanded.rows.start
    first_col: int = window.cols.start - expanded.cols.start
    rows: slice = slice(first_row, first_row + cliff.shape[0])
    cols: slice = slice(first_col, first_col + cliff.shape[1])
    rule_scale, _, _ = slope_rule._constants()
    rule_heights: np.ndarray = new * (height_scale / float(rule_scale))
    steep: np.ndarray = slope_rule.steep_mask(rule_heights, rows, cols, border=False)
    return bool(np.mean(steep[cliff]) >= MESA_BLOCKING_EDGE_SHARE_RATIO)
