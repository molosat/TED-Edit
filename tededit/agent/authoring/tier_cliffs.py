"""Tier cliffs (layered map method, layer 2): turning a level's outline into a cliff whose run varies along the edge,
with ramps, from a TierProfile.

Owns the cliff run field (the learned median run, varied log-normally by a smooth noise whose scale follows the learned
along-edge correlation), the blur whose width follows that field, and the ramps: short inclines laid across the edge
at seeded edge points, as many per km as the reference has (lay_incline also lays tier_generator's connecting
ramps). It never reads reference heights; tier_generator draws the outlines and stacks the steps; tier_profile measures
the numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tededit import shaping
from . import relief_raster
from .tier_profile import METRES_PER_KM, TierProfile

# A Gaussian-blurred step of gap G and sigma s has its steepest gradient G / (s sqrt(2 pi)); tier_profile reads the
# cliff run at the 90th percentile slope of the cliff's middle half, about 0.998 of that gradient, so the run is this
# many sigmas.
CLIFF_RUN_PER_SIGMA_RATIO = math.sqrt(2.0 * math.pi) / 0.998
# relief_raster.low_pass_relief's sigma is half its scale.
LOW_PASS_SCALE_PER_SIGMA_RATIO = 2.0
# Below one cell of sigma a blurred step turns into a one-cell staircase.
MIN_CLIFF_SIGMA_WORLD = shaping.CELL
# The run varies by smooth noise of this many learned correlation lengths per lattice step: lattice noise stops
# correlating at about half its lattice spacing, so twice the learned length holds the run as far as the reference's.
RUN_NOISE_SCALE_PER_CORRELATION_RATIO = 2.0
# The cell floor on sigma, the blur and the measuring window damp the spread of runs; the noise is this many times the
# learned spread so the generated spread lands near it.
RUN_SPREAD_GAIN_RATIO = 2.0
# Without a learned correlation the run varies over this distance.
DEFAULT_RUN_CORRELATION_WORLD = 150.0
# The blur of varying width is interpolated between this many fixed blurs spaced evenly in log sigma.
BLUR_LADDER_STEPS = 7
# Ramps: an incline of RAMP_MEAN_SLOPE_DEGREES laid across the edge at a seeded edge point, straight down the edge's
# normal (read from the outline blurred over RAMP_NORMAL_SCALE_WORLD). It eases in and out of both levels (a
# smoothstep, steepest at 1.5 times its mean, so under tier_profile.RAMP_MAX_SLOPE_DEGREES with room for the surface
# relief laid over it: at 9 degrees the heaps tipped Mandalore's ramps past the measuring rule) so neither end draws a
# crease. It is RAMP_HALF_WIDTH_WORLD wide each side with RAMP_SIDE_FADE_WORLD of fade, its sides wobbling by
# RAMP_WOBBLE_WORLD so they never run ruler-straight; the half width keeps the wobbling sides outside
# tier_profile.EDGE_WINDOW_WORLD, or the cliff beside the ramp reads in its window (at 110 Mandalore read 3 of 9).
# Ramp points are at least RAMP_MIN_SPACING_WORLD apart; a point whose incline would not start within
# RAMP_END_TOLERANCE_RATIO of the gap on the level below and end as close to the level itself (a tight bend, or the
# cliff of another part of the level) is skipped, since the incline would cut a crease where it meets the ground; so
# is one whose foot is not on the level below, clear of that level's cliff, or whose head runs into the ground above
# (the next level or a mesa).
RAMP_MEAN_SLOPE_DEGREES = 7.0
RAMP_HALF_WIDTH_WORLD = 160.0
RAMP_SIDE_FADE_WORLD = 100.0
RAMP_WOBBLE_WORLD = 40.0
RAMP_WOBBLE_SCALE_WORLD = 150.0
RAMP_NORMAL_SCALE_WORLD = 300.0
RAMP_MIN_SPACING_WORLD = 600.0
RAMP_END_TOLERANCE_RATIO = 0.05
# A ramp end off the grid reads as half-way up the step, which fails both end checks.
OFF_GRID_STEP_RATIO = 0.5

# Every stage draws from its own stream, so stages stay independent and one seed is fully deterministic.
SEED_RUN_NOISE = 2601
SEED_RAMPS = 2701
SEED_RAMP_WOBBLE = 2711


def solve_cliff_sigma_world(run_world: float) -> float:
    return max(run_world / CLIFF_RUN_PER_SIGMA_RATIO, MIN_CLIFF_SIGMA_WORLD)


def find_outline_cells(mask: np.ndarray) -> np.ndarray:
    return mask & ~relief_raster.shrink_mask(mask, 1)


def build_sigma_field(shape: tuple[int, int], profile: TierProfile, seed: int) -> np.ndarray:
    """The blur sigma per cell for one level's cliff: the learned median run varied log-normally along the edge."""
    correlation_world: float = profile.edge_run_correlation_world or DEFAULT_RUN_CORRELATION_WORLD
    noise: np.ndarray = relief_raster.lattice_noise(shape, correlation_world * RUN_NOISE_SCALE_PER_CORRELATION_RATIO,
                                                    np.random.default_rng(seed + SEED_RUN_NOISE))
    log_sigma: np.ndarray = (math.log(solve_cliff_sigma_world(profile.edge_falloff_world))
                             + RUN_SPREAD_GAIN_RATIO * profile.edge_run_log_sd * noise)
    return np.exp(np.maximum(log_sigma, math.log(MIN_CLIFF_SIGMA_WORLD)))


def blur_with_sigma_field(mask: np.ndarray, sigma_world: np.ndarray) -> np.ndarray:
    """mask blurred with a per-cell sigma: blurs at BLUR_LADDER_STEPS fixed sigmas, interpolated in log sigma."""
    log_low: float = math.log(float(sigma_world.min()))
    log_high: float = math.log(float(sigma_world.max()))
    as_float: np.ndarray = mask.astype(np.float64)
    if log_high - log_low < np.finfo(float).eps:
        return relief_raster.low_pass_relief(as_float, LOW_PASS_SCALE_PER_SIGMA_RATIO * math.exp(log_low))
    ladder_log_sigmas: np.ndarray = np.linspace(log_low, log_high, BLUR_LADDER_STEPS)
    blurs: np.ndarray = np.stack([relief_raster.low_pass_relief(as_float,
                                                                LOW_PASS_SCALE_PER_SIGMA_RATIO * math.exp(log_sigma))
                                  for log_sigma in ladder_log_sigmas])
    position: np.ndarray = (np.log(sigma_world) - log_low) / (log_high - log_low) * (BLUR_LADDER_STEPS - 1)
    lower: np.ndarray = np.clip(np.floor(position).astype(int), 0, BLUR_LADDER_STEPS - 2)
    fraction: np.ndarray = position - lower
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(mask.shape)
    return (1.0 - fraction) * blurs[lower, rows, cols] + fraction * blurs[lower + 1, rows, cols]


@dataclass(frozen=True)
class Ramp:
    """An incline across a level edge: from foot (on the level below) to head (on the level), in cells."""
    foot: tuple[float, float]
    head: tuple[float, float]


@dataclass(frozen=True)
class StepRatios:
    """blur_cliff of a level (0 below its cliff, 1 on it), of the level below (all ones for the first upper level),
    and of the ground above it (the next level and the mesas; all zeros for none): what a ramp must meet flush."""
    own: np.ndarray
    below: np.ndarray
    above: np.ndarray


def plan_ramps(mask: np.ndarray, steps: StepRatios, share_region: np.ndarray, gap_world: float, profile: TierProfile,
               seed: int) -> list[Ramp]:
    """Seeded ramps on mask's outline inside share_region, as many per km of outline as the profile has."""
    outline: np.ndarray = find_outline_cells(mask)
    candidates: np.ndarray = np.flatnonzero(outline & share_region)
    wanted: int = round(profile.ramps_per_edge_km * candidates.size * shaping.CELL / METRES_PER_KM)
    if not wanted:
        return []
    smooth_mask: np.ndarray = relief_raster.low_pass_relief(mask.astype(np.float64), RAMP_NORMAL_SCALE_WORLD)
    gradient_rows: np.ndarray
    gradient_cols: np.ndarray
    gradient_rows, gradient_cols = np.gradient(smooth_mask)
    half_run_cells: float = gap_world / math.tan(math.radians(RAMP_MEAN_SLOPE_DEGREES)) / 2 / shaping.CELL
    spacing_cells: float = RAMP_MIN_SPACING_WORLD / shaping.CELL
    ramps: list[Ramp] = []
    for flat_index in np.random.default_rng(seed + SEED_RAMPS).permutation(candidates):
        if len(ramps) == wanted:
            break
        row: int
        col: int
        row, col = (int(index) for index in np.unravel_index(flat_index, mask.shape))
        if any(math.hypot(row - ramp.head[0], col - ramp.head[1]) < spacing_cells for ramp in ramps):
            continue
        # The blurred mask rises into the level, so its gradient points up the ramp.
        length: float = math.hypot(gradient_rows[row, col], gradient_cols[row, col])
        if length < np.finfo(float).eps:
            continue
        up: tuple[float, float] = (gradient_rows[row, col] / length, gradient_cols[row, col] / length)
        foot: tuple[float, float] = (row - up[0] * half_run_cells, col - up[1] * half_run_cells)
        head: tuple[float, float] = (row + up[0] * half_run_cells, col + up[1] * half_run_cells)
        is_foot_flush: bool = (_read_step_ratio(steps.own, foot) <= RAMP_END_TOLERANCE_RATIO
                               and _read_step_ratio(steps.below, foot) >= 1.0 - RAMP_END_TOLERANCE_RATIO)
        is_head_flush: bool = (_read_step_ratio(steps.own, head) >= 1.0 - RAMP_END_TOLERANCE_RATIO
                               and _read_step_ratio(steps.above, head) <= RAMP_END_TOLERANCE_RATIO)
        if is_foot_flush and is_head_flush:
            ramps.append(Ramp(foot, head))
    return ramps


def _read_step_ratio(step_ratio: np.ndarray, point: tuple[float, float]) -> float:
    """The blurred mask at point; off the grid reads as half-way, which fails both end checks."""
    row: int = round(point[0])
    col: int = round(point[1])
    if not (0 <= row < step_ratio.shape[0] and 0 <= col < step_ratio.shape[1]):
        return OFF_GRID_STEP_RATIO
    return float(step_ratio[row, col])


def lay_ramps(step_world: np.ndarray, ramps: list[Ramp], gap_world: float, seed: int) -> np.ndarray:
    """step_world with each ramp's incline blended in: along the ramp the height climbs the gap at an even slope
    (meeting each level flush), across it the incline fades into the cliff beside it."""
    if not ramps:
        return step_world
    wobble_world: np.ndarray = build_ramp_wobble_world(step_world.shape, seed + SEED_RAMP_WOBBLE)
    result: np.ndarray = step_world
    for ramp in ramps:
        result = lay_incline(result, ramp, 0.0, gap_world, wobble_world)
    return result


def build_ramp_wobble_world(shape: tuple[int, int], seed: int) -> np.ndarray:
    """How far a ramp's sides wander off straight (RAMP_WOBBLE_WORLD)."""
    return RAMP_WOBBLE_WORLD * relief_raster.lattice_noise(shape, RAMP_WOBBLE_SCALE_WORLD,
                                                           np.random.default_rng(seed))


def lay_incline(heights_world: np.ndarray, ramp: Ramp, foot_world: float, head_world: float,
                wobble_world: np.ndarray) -> np.ndarray:
    """heights_world with one ramp's incline blended in: along the ramp the height climbs from foot_world to
    head_world, easing in and out of both ends; across it the incline fades into the ground beside it."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(heights_world.shape, dtype=np.float64)
    axis: np.ndarray = np.subtract(ramp.head, ramp.foot)
    axis_length: float = float(np.hypot(*axis))
    along_ratio: np.ndarray = ((rows - ramp.foot[0]) * axis[0] + (cols - ramp.foot[1]) * axis[1]) / axis_length ** 2
    across_world: np.ndarray = (np.abs((rows - ramp.foot[0]) * axis[1] - (cols - ramp.foot[1]) * axis[0])
                                / axis_length * shaping.CELL + wobble_world)
    side_weight: np.ndarray = relief_raster.smoothstep(1.0 - (across_world - RAMP_HALF_WIDTH_WORLD)
                                                       / RAMP_SIDE_FADE_WORLD)
    # The incline only replaces the ground between foot and head, where the two differ.
    on_ramp: np.ndarray = side_weight * ((along_ratio >= 0.0) & (along_ratio <= 1.0))
    incline_world: np.ndarray = foot_world + (head_world - foot_world) * relief_raster.smoothstep(along_ratio)
    return (1.0 - on_ramp) * heights_world + on_ramp * incline_world


def blur_cliff(mask: np.ndarray, profile: TierProfile, seed: int) -> np.ndarray:
    """1 on mask, falling to 0 off it over a cliff whose run varies along the edge."""
    return blur_with_sigma_field(mask, build_sigma_field(mask.shape, profile, seed))


def build_ramped_step(mask: np.ndarray, steps: StepRatios, share_region: np.ndarray, gap_world: float,
                      profile: TierProfile, seed: int) -> np.ndarray:
    """gap_world times the level's blur_cliff with the profile's ramps laid across its edge."""
    ramps: list[Ramp] = plan_ramps(mask, steps, share_region, gap_world, profile, seed)
    return lay_ramps(gap_world * steps.own, ramps, gap_world, seed)
