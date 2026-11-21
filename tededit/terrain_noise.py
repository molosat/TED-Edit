"""Deterministic multiscale landforms in world units; document writes belong to callers."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from . import shaping, paths, slope_rule

LANDFORM_AMPLITUDE_SOLVE_STEPS = 20
DEFAULT_EDGE_ROUGHNESS_RATIO = 0.3
PLATEAU_FALLOFF_VARIATION_RATIO = 0.6
PLATEAU_FALLOFF_FEATURE_SCALE_WORLD = 720.0
PLATEAU_FALLOFF_SEED_OFFSET = 419
CANYON_MEANDER_RATIO = 0.65
CANYON_WIDTH_VARIATION_RATIO = 0.35
PATH_WAVELENGTH_WIDTHS = 3.0
PATH_WIDTH_SEED_OFFSET = 307
# A river's learned bends (meander_curve bend_excursion_world) are one broad swing over the whole curve, a half-sine
# or an S, as shipped Naboo and Dantooine rivers make over a map side (heading ranges 76-202 degrees). Noise at this
# share of the curve's length adds up to RIVER_BEND_DETAIL_EXCURSION_RATIO of the swing on top.
RIVER_BEND_WAVELENGTH_LENGTH_RATIO = 0.5
RIVER_BEND_SEED_OFFSET = 709
RIVER_BEND_DETAIL_EXCURSION_RATIO = 0.35
# The bend offset may change by at most this much per unit of drawn arc (45 degrees off the drawn course). an earlier run
# noise-only bends changed 2.52 per unit: the course ran along the drawn line's constant normal, a 1,097-unit ruler reach.
RIVER_BEND_MAX_OFFSET_RATE_RATIO = 1.0
HALF_SINE_SWINGS = 1
S_CURVE_SWINGS = 2
# A river also meanders across its bent course (meander_curve with_river_meanders): a sine of this wavelength and
# swing, measured along the bent course, its phase warped by this share of a turn. Broad bends alone keep curvature so
# low that reaches of 800-1,000 stay within 20 units of their chord; shipped natural river tracks top out at 696
# (water_profile.MAX_NATURAL_STRAIGHT_REACH_WORLD). On an earlier run drawn course these values gave longest reaches of p50
# 525-555 over 20 seeds at bend excursions 0-1,138, and a steepest swing rate of 0.56 per unit of course.
RIVER_MEANDER_WAVELENGTH_WORLD = 900.0
RIVER_MEANDER_SWING_WORLD = 80.0
RIVER_MEANDER_PHASE_WARP_RATIO = 0.1
RIVER_MEANDER_SEED_OFFSET = 911
RIVER_MEANDER_EASE_WAVELENGTH_RATIO = 0.5
RIVER_MEANDER_WARP_WAVELENGTHS = 2.0
# A road's wiggle fades back in over this many road widths past each foot of a straight span (a bridge or ford leg):
# the deck stays on its axis and the road eases into its meander off the ramp.
STRAIGHT_SPAN_FADE_WIDTHS = 1.0
POLYGON_EDGE_SCALE_RATIO = 0.2
POLYGON_DISPLACEMENT_RATIO = 0.12
NOISE_OCTAVES = 4
FREQUENCY_MULTIPLIER = 2.0
OCTAVE_GAIN_RATIO = 0.5
HASH_X = 374761393
HASH_Y = 668265263
HASH_SEED = 1442695041
HASH_MIX = 1274126177
HASH_SHIFT_BITS = 13
HASH_MASK = 0xFFFFFFFF
SMOOTH_CUBIC = 3.0
SMOOTH_QUADRATIC = 2.0
NOISE_RANGE_SPAN = 2.0
DIAMETER_TO_RADIUS_RATIO = 0.5
WARP_SCALE_RATIO = 0.35
WARP_Y_SEED_OFFSET = 101
RIM_WIDTH_RATIO = 0.18
EDGE_INSET_RATIO = 0.25
TOP_VARIATION_RATIO = 0.06
RIDGE_STRETCH_RATIO = 0.55
REGION_INSET_VARIATION_RATIO = 0.45
REGION_INSET_RATIO = 0.04
EDGE_NOISE_SMOOTHING_RATIO = 0.1
BOUNDARY_GUARD_CELLS = 1.5
BOUNDARY_FADE_CELLS = 2.0
EDGE_WAVELENGTH_RATIO = 0.6
EDGE_DETAIL_NOISE_RATIO = 0.65
RIM_VARIATION_RATIO = 0.8
# Relief warp displacement is this x feature scale x max(MIN_RELIEF_WARP_RATIO, roughness): 0.52 x feature scale at
# default roughness still lobes hills; 1.8 (1.17 x) bent ridge crests into arcs the slope paint traced.
RELIEF_WARP_RATIO = 0.8
MIN_RELIEF_WARP_RATIO = 0.65
RELIEF_SEED_OFFSET = 211
# Standard fbm gain: the base octave carries the slope. At 0.9 the finest octave (feature_scale / 8) carried
# several times the base octave's slope and every hill was covered in fine diagonal ripples.
RELIEF_OCTAVE_GAIN_RATIO = 0.5
RIDGE_SHARPNESS_POWER = 2.0
RIDGED_OCTAVE_GAIN_RATIO = 0.5
# Ridged noise is never negative; subtracting its mean gives a ridges polygon zero mean lift like hills instead of a
# pedestal with the polygon's outline. Measured mean of the ridges
# relief at the gains above: 0.36 (0.33-0.41 over 14 seeds, feature scales 300-750, three directions).
RIDGES_MEAN_LIFT_RATIO = 0.36
CREST_HEIGHT_VARIATION_RATIO = 0.45
OCTAVE_ROTATION_RADIANS = 0.61
# Partial texture coverage comes in soft patches at about 6x and 20x the vertex grid.
PATCH_FINE_SCALE_WORLD = 6 * shaping.CELL
PATCH_COARSE_SCALE_WORLD = 20 * shaping.CELL
PATCH_FINE_WEIGHT_RATIO = 0.5
PATCH_FINE_SEED_OFFSET = 613
PATCH_FINE_ROTATION_RADIANS = 1.13
DUNES_MIN_FEATURE_SCALE_WORLD = 400.0
DUNE_CREST_LENGTH_WAVELENGTHS = 8.0
DUNE_WINDWARD_LENGTH_RATIO = 0.8
DUNE_PHASE_WARP_RATIO = 1.5
CANYON_MIN_CORNER_RADIUS_WIDTHS = 0.75
CANYON_FAIRING_PASSES = 512
CANYON_FAIRING_KERNEL_RATIO = 0.25
CANYON_FOOT_RADIUS_RATIO = 0.5
CANYON_FOOT_SLOPE_DEGREES = 30.0
CANYON_FOOT_HEIGHT_DEPTH_RATIO = 0.15
CANYON_PROFILE_POWER = 2.0
CANYON_TERRACE_WALL_RATIO = 0.5
# Arid shipped wall p95 slopes span 59.7–72.2 degrees; stay below their steep tail.
CANYON_WALL_SLOPE_LIMIT_DEGREES = 60.0
CANYON_SLOPE_QUANTIZATION_MARGIN_DEGREES = 0.1
TERRAIN_FACE_SIDE_VERTICES = 2
# A Gaussian of sigma = wavelength / pi keeps exp(-2), about 14%, of a wave at the feature scale, so the low-pass
# removes that wavelength rather than merely softening it.
LOW_PASS_SIGMA_WAVELENGTH_RATIO = 1 / math.pi
LOW_PASS_KERNEL_SIGMAS = 3.0
GAUSSIAN_EXPONENT_RATIO = 0.5
# Under this share of open ground in its kernel a cell's open-only average is noise from the far kernel tail.
OPEN_WEIGHT_MIN_RATIO = 1e-3


class CanyonShapeError(ValueError):
    """Canyon control points the agent supplied cannot form a valid corridor."""


@dataclass(frozen=True)
class LandformSpec:
    kind: str
    amplitude_world: float
    feature_scale_world: float
    edge_roughness: float
    seed: int
    direction_degrees: float = 0.0
    height_world: float | None = None



def canyon_curve(points: tuple[tuple[float, float], ...], width_world: float,
                 roughness: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fair the interpolating spline when narrow bends would fold the canyon walls.

    Endpoints stay exact; interior controls are guides when their curvature conflicts
    with the width-relative radius. This affects agent landforms only.
    """
    if points[0] == points[-1]:
        raise CanyonShapeError("Canyon needs an open polyline with distinct endpoints")
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = meander_curve(points, width_world, CANYON_MEANDER_RATIO * roughness, seed)
    minimum_radius_world: float = width_world * CANYON_MIN_CORNER_RADIUS_WIDTHS
    kernel_cells: int = max(1, int(minimum_radius_world / paths.STEP * CANYON_FAIRING_KERNEL_RATIO))
    kernel: np.ndarray = np.full(kernel_cells * 2 + 1, 1.0 / (kernel_cells * 2 + 1))
    for _ in range(CANYON_FAIRING_PASSES):
        before: np.ndarray = np.diff(curve, axis=0)
        chords: np.ndarray = curve[2:] - curve[:-2]
        cross: np.ndarray = np.abs(before[:-1, 0] * before[1:, 1] - before[:-1, 1] * before[1:, 0])
        product: np.ndarray = (np.linalg.norm(before[:-1], axis=1)
                               * np.linalg.norm(before[1:], axis=1) * np.linalg.norm(chords, axis=1))
        curvature: np.ndarray = np.divide(2 * cross, product, out=np.zeros_like(cross), where=product > 0)
        # Collinear reversals have zero cross product but are cusps, not straight reaches.
        has_reversal: bool = bool(np.any(np.sum(before[:-1] * before[1:], axis=1) <= 0))
        if not has_reversal and not np.any(curvature > 1.0 / minimum_radius_world):
            arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(before, axis=1))))
            return curve, arc
        # Odd reflection preserves endpoint tangents instead of introducing a kink at the map edge.
        padded: np.ndarray = np.pad(curve, ((kernel_cells, kernel_cells), (0, 0)), mode="reflect", reflect_type="odd")
        curve = np.column_stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)])
        curve[0], curve[-1] = points[0], points[-1]
    raise CanyonShapeError("Canyon points cannot satisfy the minimum corner radius; spread the bends farther apart")


def canyon_profile(distance_world: np.ndarray, radius_world: np.ndarray,
                   depth_world: float) -> np.ndarray:
    """Carve weight with a shallow talus foot and a steeper upper wall.

    The transverse foot derivative is bounded at CANYON_FOOT_SLOPE_DEGREES on a flat input;
    existing terrain slopes and endpoint transitions are not flattened.
    """
    fraction: np.ndarray = np.clip(distance_world / radius_world, 0, 1)
    foot_height_world: np.ndarray = np.minimum(
        depth_world * CANYON_FOOT_HEIGHT_DEPTH_RATIO,
        np.tan(np.deg2rad(CANYON_FOOT_SLOPE_DEGREES)) * radius_world
        * CANYON_FOOT_RADIUS_RATIO / CANYON_PROFILE_POWER)
    foot_rise_world: np.ndarray = foot_height_world * (fraction / CANYON_FOOT_RADIUS_RATIO) ** CANYON_PROFILE_POWER
    wall_fraction: np.ndarray = np.clip(
        (fraction - CANYON_FOOT_RADIUS_RATIO) / (1 - CANYON_FOOT_RADIUS_RATIO), 0, 1)
    foot_tangent_world: np.ndarray = (foot_height_world * CANYON_PROFILE_POWER
                                      * (1 - CANYON_FOOT_RADIUS_RATIO) / CANYON_FOOT_RADIUS_RATIO)
    lower_fraction: np.ndarray = np.clip(wall_fraction / CANYON_TERRACE_WALL_RATIO, 0, 1)
    upper_fraction: np.ndarray = np.clip((wall_fraction - CANYON_TERRACE_WALL_RATIO)
                                        / (1 - CANYON_TERRACE_WALL_RATIO), 0, 1)
    # Two rounded rises leave a horizontal terrace that interrupts a single stretched face.
    wall_rise_world: np.ndarray = foot_height_world + (depth_world - foot_height_world) * (
        CANYON_TERRACE_WALL_RATIO * lower_fraction ** CANYON_PROFILE_POWER * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * lower_fraction)
        + (1 - CANYON_TERRACE_WALL_RATIO) * upper_fraction ** CANYON_PROFILE_POWER * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * upper_fraction)
    ) + foot_tangent_world * CANYON_TERRACE_WALL_RATIO * lower_fraction * (1 - lower_fraction) ** CANYON_PROFILE_POWER
    rise_world: np.ndarray = np.where(fraction <= CANYON_FOOT_RADIUS_RATIO, foot_rise_world, wall_rise_world)
    return 1 - rise_world / depth_world if depth_world > 0 else np.zeros_like(fraction)


def limit_canyon_depth_world(heights_world: np.ndarray, weight: np.ndarray, requested_depth_world: float) -> float:
    if min(weight.shape) < TERRAIN_FACE_SIDE_VERTICES:
        return 0.0
    slope_limit: float = float(np.tan(np.deg2rad(
        CANYON_WALL_SLOPE_LIMIT_DEGREES - CANYON_SLOPE_QUANTIZATION_MARGIN_DEGREES)))
    base_x: np.ndarray = np.diff(heights_world, axis=1) / shaping.CELL
    base_y: np.ndarray = np.diff(heights_world, axis=0) / shaping.CELL
    carve_x: np.ndarray = -np.diff(weight, axis=1) / shaping.CELL
    carve_y: np.ndarray = -np.diff(weight, axis=0) / shaping.CELL
    depth_world: float = requested_depth_world
    # Solve |base + depth * carve| <= limit on every possible terrain triangle.
    # Existing steeper terrain may remain, but a repeated carve cannot steepen it further.
    for base_dx, carve_dx in ((base_x[:-1], carve_x[:-1]), (base_x[1:], carve_x[1:])):
        for base_dy, carve_dy in ((base_y[:, :-1], carve_y[:, :-1]), (base_y[:, 1:], carve_y[:, 1:])):
            carve_squared: np.ndarray = carve_dx ** 2 + carve_dy ** 2
            base_squared: np.ndarray = base_dx ** 2 + base_dy ** 2
            dot: np.ndarray = base_dx * carve_dx + base_dy * carve_dy
            allowance: np.ndarray = np.maximum(slope_limit ** 2 - base_squared, 0)
            limits_world: np.ndarray = np.divide(
                -dot + np.sqrt(dot ** 2 + carve_squared * allowance), carve_squared,
                out=np.full_like(dot, np.inf), where=carve_squared > 0)
            depth_world = min(depth_world, float(limits_world.min()))
    return max(0.0, depth_world)


def dune_relief(grid_x: np.ndarray, grid_y: np.ndarray, spec: LandformSpec) -> np.ndarray:
    """Wind travels up the long windward face and drops over the short lee face."""
    scale_world: float = max(DUNES_MIN_FEATURE_SCALE_WORLD, spec.feature_scale_world)
    angle_radians: float = float(np.deg2rad(spec.direction_degrees))
    downwind: np.ndarray = (grid_x * np.cos(angle_radians) + grid_y * np.sin(angle_radians)) / scale_world
    crosswind: np.ndarray = (-grid_x * np.sin(angle_radians) + grid_y * np.cos(angle_radians)) / (
        scale_world * DUNE_CREST_LENGTH_WAVELENGTHS)
    phase: np.ndarray = downwind + DUNE_PHASE_WARP_RATIO * fbm(
        downwind / PATH_WAVELENGTH_WIDTHS, crosswind, spec.seed)
    fraction: np.ndarray = phase % 1.0
    profile: np.ndarray = np.where(
        fraction < DUNE_WINDWARD_LENGTH_RATIO, fraction / DUNE_WINDWARD_LENGTH_RATIO,
        (1 - fraction) / (1 - DUNE_WINDWARD_LENGTH_RATIO))
    envelope: np.ndarray = 1 - CREST_HEIGHT_VARIATION_RATIO * (
        1 + value_noise(downwind, crosswind, spec.seed + RELIEF_SEED_OFFSET)) / NOISE_RANGE_SPAN
    return profile * envelope




def value_noise(grid_x: np.ndarray, grid_y: np.ndarray, seed: int) -> np.ndarray:
    cell_x: np.ndarray = np.floor(grid_x).astype(np.int64)
    cell_y: np.ndarray = np.floor(grid_y).astype(np.int64)
    fraction_x: np.ndarray = grid_x - cell_x
    fraction_y: np.ndarray = grid_y - cell_y
    blend_x: np.ndarray = fraction_x * fraction_x * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * fraction_x)
    blend_y: np.ndarray = fraction_y * fraction_y * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * fraction_y)
    corners: list[np.ndarray] = []
    for offset_y, offset_x in ((0, 0), (0, 1), (1, 0), (1, 1)):
        hashed: np.ndarray = ((cell_x + offset_x) * HASH_X + (cell_y + offset_y) * HASH_Y
                              + (seed & HASH_MASK) * HASH_SEED) & HASH_MASK
        hashed = ((hashed ^ (hashed >> HASH_SHIFT_BITS)) * HASH_MIX) & HASH_MASK
        corners.append(hashed.astype(np.float64) / HASH_MASK * NOISE_RANGE_SPAN - 1.0)
    lower: np.ndarray = corners[0] * (1.0 - blend_x) + corners[1] * blend_x
    upper: np.ndarray = corners[2] * (1.0 - blend_x) + corners[3] * blend_x
    return lower * (1.0 - blend_y) + upper * blend_y


def fbm(grid_x: np.ndarray, grid_y: np.ndarray, seed: int, *,
        gain_ratio: float = OCTAVE_GAIN_RATIO) -> np.ndarray:
    total: np.ndarray = np.zeros(np.broadcast_shapes(grid_x.shape, grid_y.shape), dtype=np.float64)
    frequency = 1.0
    gain = 1.0
    normalization = 0.0
    for octave in range(NOISE_OCTAVES):
        total += gain * value_noise(grid_x * frequency, grid_y * frequency, seed + octave)
        normalization += gain
        gain *= gain_ratio
        frequency *= FREQUENCY_MULTIPLIER
    return total / normalization


def fbm_1d(distance_world: np.ndarray, wavelength_world: float, seed: int) -> np.ndarray:
    return fbm(distance_world / wavelength_world, np.zeros_like(distance_world), seed)


def _measure_offset_rate_ratio(offsets_world: np.ndarray, arc_world: np.ndarray) -> float:
    """The steepest change of offsets_world per unit of arc_world."""
    return float(np.max(np.abs(np.gradient(offsets_world, arc_world))))


def _choose_river_swing_count(excursion_world: float, length_world: float, seed: int) -> int:
    """An S for an odd seed when its steepest change (2 pi excursion / length) stays under the rate cap; a half-sine
    otherwise."""
    s_curve_rate_ratio: float = S_CURVE_SWINGS * math.pi * excursion_world / length_world
    # Odd and even seeds split rivers about evenly between the two shapes.
    is_odd_seed: bool = seed % 2 == 1
    if is_odd_seed and s_curve_rate_ratio <= RIVER_BEND_MAX_OFFSET_RATE_RATIO:
        return S_CURVE_SWINGS
    return HALF_SINE_SWINGS


def compute_river_bend_offsets_world(arc_world: np.ndarray, excursion_world: float, seed: int) -> np.ndarray:
    """Sideways offsets along arc_world for broad river bends whose farthest swing is excursion_world: a half-sine or
    S over the whole length carries the swing, noise adds detail, and both ends stay where the caller drew them. The
    offset never changes faster than RIVER_BEND_MAX_OFFSET_RATE_RATIO per unit of arc; a swing too large for that over
    this length comes out smaller."""
    if excursion_world == 0 or arc_world[-1] == 0:
        return np.zeros_like(arc_world)
    length_world: float = float(arc_world[-1])
    swing_count: int = _choose_river_swing_count(abs(excursion_world), length_world, seed)
    swing_shape: np.ndarray = np.sin(swing_count * np.pi * arc_world / length_world)
    envelope: np.ndarray = np.sin(np.pi * arc_world / length_world)
    detail_shape: np.ndarray = envelope * fbm_1d(arc_world, length_world * RIVER_BEND_WAVELENGTH_LENGTH_RATIO,
                                                 seed + RIVER_BEND_SEED_OFFSET)
    offsets_world: np.ndarray = swing_shape + RIVER_BEND_DETAIL_EXCURSION_RATIO * detail_shape
    offsets_world *= excursion_world / float(np.max(np.abs(offsets_world)))
    rate_ratio: float = _measure_offset_rate_ratio(offsets_world, arc_world)
    if rate_ratio <= RIVER_BEND_MAX_OFFSET_RATE_RATIO:
        return offsets_world
    return offsets_world * (RIVER_BEND_MAX_OFFSET_RATE_RATIO / rate_ratio)


def compute_river_meander_offsets_world(arc_world: np.ndarray, seed: int) -> np.ndarray:
    """Sideways offsets along a bent course's arc_world for a river's meanders: a sine of
    RIVER_MEANDER_WAVELENGTH_WORLD swinging RIVER_MEANDER_SWING_WORLD, its phase warped so the loops are not evenly
    spaced, easing in over half a wavelength at each end so the ends stay where they were drawn."""
    length_world: float = float(arc_world[-1])
    ramp: np.ndarray = np.clip(np.minimum(arc_world, length_world - arc_world)
                               / (RIVER_MEANDER_WAVELENGTH_WORLD * RIVER_MEANDER_EASE_WAVELENGTH_RATIO), 0.0, 1.0)
    warp_turns: np.ndarray = RIVER_MEANDER_PHASE_WARP_RATIO * fbm_1d(
        arc_world, RIVER_MEANDER_WAVELENGTH_WORLD * RIVER_MEANDER_WARP_WAVELENGTHS, seed + RIVER_MEANDER_SEED_OFFSET)
    phase_radians: np.ndarray = 2 * np.pi * (arc_world / RIVER_MEANDER_WAVELENGTH_WORLD + warp_turns)
    return RIVER_MEANDER_SWING_WORLD * ramp * np.sin(phase_radians)


def measure_straight_weight(curve: np.ndarray, arc_world: np.ndarray,
                            straight_spans: tuple[tuple[tuple[float, float], tuple[float, float]], ...],
                            fade_world: float) -> np.ndarray:
    """Per curve sample, how much of the meander it takes: 0 between the feet of each straight span (the samples
    nearest its two end points), easing up to 1 (smoothstep) over fade_world of arc past each foot."""
    weight: np.ndarray = np.ones_like(arc_world)
    for span in straight_spans:
        foot_arcs_world: list[float] = [
            float(arc_world[np.argmin(np.hypot(curve[:, 0] - foot[0], curve[:, 1] - foot[1]))]) for foot in span]
        beyond_world: np.ndarray = np.maximum(min(foot_arcs_world) - arc_world, arc_world - max(foot_arcs_world))
        eased: np.ndarray = np.clip(beyond_world / fade_world, 0.0, 1.0)
        weight *= eased * eased * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * eased)
    return weight


def meander_curve(points: tuple[tuple[float, float], ...], width_world: float,
                  meander_ratio: float, seed: int, bend_excursion_world: float = 0.0,
                  straight_spans: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (),
                  with_river_meanders: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The path's curve wandering sideways: for a river, broad bends swinging up to bend_excursion_world
    (compute_river_bend_offsets_world) and, with_river_meanders, a river's meanders across the bent curve
    (compute_river_meander_offsets_world); then small wiggles of meander_ratio x width across it. Between the feet of
    each straight span (a road's bridge or ford leg, Route.crossing_spans) it does not wander, so a deck's road keeps
    the deck axis."""
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = paths.curve_of(points)
    is_still: bool = meander_ratio == 0 and bend_excursion_world == 0 and not with_river_meanders
    if is_still or len(curve) < 2:
        return curve, arc
    straight_weight: np.ndarray = measure_straight_weight(curve, arc, straight_spans,
                                                          width_world * STRAIGHT_SPAN_FADE_WIDTHS)
    bends_world: np.ndarray = compute_river_bend_offsets_world(arc, bend_excursion_world, seed) * straight_weight
    curve += _measure_unit_normals(curve) * bends_world[:, None]
    if with_river_meanders:
        bent_arc: np.ndarray = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))))
        meanders_world: np.ndarray = compute_river_meander_offsets_world(bent_arc, seed) * straight_weight
        curve += _measure_unit_normals(curve) * meanders_world[:, None]
    taper: np.ndarray = np.minimum(1.0, np.minimum(arc, arc[-1] - arc) / width_world)
    wiggles_world: np.ndarray = width_world * meander_ratio * taper * fbm_1d(
        arc, width_world * PATH_WAVELENGTH_WIDTHS, seed)
    wiggles_world *= straight_weight
    # Wiggles go across the bent curve: along the drawn line's normals they slid along a course that the bends had
    # turned sideways, leaving that reach ruler straight.
    curve += _measure_unit_normals(curve) * wiggles_world[:, None]
    return curve, np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))))


def _measure_unit_normals(curve: np.ndarray) -> np.ndarray:
    tangent: np.ndarray = np.gradient(curve, axis=0)
    normals: np.ndarray = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    return normals / np.linalg.norm(normals, axis=1)[:, None]


def width_factors(along_world: np.ndarray, width_world: float, variation_ratio: float,
                  seed: int) -> np.ndarray:
    return 1.0 + variation_ratio * fbm_1d(
        along_world, width_world * PATH_WAVELENGTH_WIDTHS, seed + PATH_WIDTH_SEED_OFFSET)


def polygon_paint_weight(polygon: tuple[tuple[float, float], ...], shape: tuple[int, int],
                         roughness_ratio: float, seed: int) -> np.ndarray:
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(slice(0, shape[0]), slice(0, shape[1]))
    outline: np.ndarray = np.asarray(polygon)
    size_world: float = float(np.min(np.ptp(outline, axis=0)))
    scale_world: float = max(shaping.CELL, size_world * POLYGON_EDGE_SCALE_RATIO)
    warped_x: np.ndarray
    warped_y: np.ndarray
    warped_x, warped_y = warp_domain(
        grid_x, grid_y, scale_world, roughness_ratio, seed)
    inside: np.ndarray = shaping.inside_polygon(list(polygon), warped_x, warped_y)
    distance_world: np.ndarray = shaping._segment_distance(list(polygon), warped_x, warped_y)
    feather_world: np.ndarray = shaping.CELL + size_world * POLYGON_DISPLACEMENT_RATIO * roughness_ratio * (
        1.0 + fbm(grid_x / scale_world, grid_y / scale_world, seed + WARP_Y_SEED_OFFSET))
    return np.where(inside, np.clip(distance_world / feather_world, 0, 1), 0).astype(np.float32)


def _rotated_noise(grid_x: np.ndarray, grid_y: np.ndarray, scale_world: float,
                   angle_radians: float, seed: int) -> np.ndarray:
    # Rotating the lattice keeps value-noise blobs from lining up with the vertex rows.
    cos_angle: float = float(np.cos(angle_radians))
    sin_angle: float = float(np.sin(angle_radians))
    return value_noise((grid_x * cos_angle - grid_y * sin_angle) / scale_world,
                       (grid_x * sin_angle + grid_y * cos_angle) / scale_world, seed)


def patch_draws(region: np.ndarray, seed: int, *,
                fine_scale_world: float = PATCH_FINE_SCALE_WORLD,
                coarse_scale_world: float = PATCH_COARSE_SCALE_WORLD) -> np.ndarray:
    """Per-vertex draws on ``region``'s whole grid: uniform in [0, 1) across the
    True vertices of ``region`` but spatially smooth, and 1 outside it, so
    ``draws < coverage`` keeps ``coverage`` of the region in soft two-octave
    patches instead of single-vertex speckle."""
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(slice(0, region.shape[0]), slice(0, region.shape[1]))
    field: np.ndarray = (
        _rotated_noise(grid_x, grid_y, coarse_scale_world, OCTAVE_ROTATION_RADIANS, seed)
        + PATCH_FINE_WEIGHT_RATIO * _rotated_noise(
            grid_x, grid_y, fine_scale_world, PATCH_FINE_ROTATION_RADIANS, seed + PATCH_FINE_SEED_OFFSET))
    # Ranking inside the region makes the draws uniform there, so a coverage
    # ratio keeps that share even when the region is smaller than a noise feature.
    inside: np.ndarray = field[region]
    ranks: np.ndarray = np.empty(inside.size, dtype=np.float64)
    ranks[np.argsort(inside, kind="stable")] = np.arange(inside.size, dtype=np.float64) / inside.size
    draws: np.ndarray = np.ones(region.shape, dtype=np.float64)
    draws[region] = ranks
    return draws


def ridged_noise(grid_x: np.ndarray, grid_y: np.ndarray, seed: int) -> np.ndarray:
    # Folding each octave preserves branching crests at several scales.
    total: np.ndarray = np.zeros(np.broadcast_shapes(grid_x.shape, grid_y.shape), dtype=np.float64)
    gain = 1.0
    normalization = 0.0
    for octave in range(NOISE_OCTAVES):
        crest: np.ndarray = 1.0 - np.abs(value_noise(grid_x, grid_y, seed + octave))
        total += gain * crest ** RIDGE_SHARPNESS_POWER
        normalization += gain
        rotated_x: np.ndarray = grid_x * np.cos(OCTAVE_ROTATION_RADIANS) - grid_y * np.sin(OCTAVE_ROTATION_RADIANS)
        grid_y = FREQUENCY_MULTIPLIER * (grid_x * np.sin(OCTAVE_ROTATION_RADIANS) + grid_y * np.cos(OCTAVE_ROTATION_RADIANS))
        grid_x = FREQUENCY_MULTIPLIER * rotated_x
        gain *= RIDGED_OCTAVE_GAIN_RATIO
    return total / normalization


def warp_domain(grid_x: np.ndarray, grid_y: np.ndarray, scale_world: float,
                roughness: float, seed: int, *,
                max_displacement_world: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    displacement_world: float = scale_world * WARP_SCALE_RATIO * roughness
    if max_displacement_world is not None:
        displacement_world = min(displacement_world, max_displacement_world)
    return (grid_x + displacement_world * fbm(grid_x / scale_world, grid_y / scale_world, seed),
            grid_y + displacement_world * fbm(grid_x / scale_world, grid_y / scale_world, seed + WARP_Y_SEED_OFFSET))


def _distance_to_polyline(points: list[tuple[float, float]], grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    distance: np.ndarray = np.full(np.broadcast_shapes(grid_x.shape, grid_y.shape), np.inf)
    for start, end in zip(points, points[1:]):
        delta_x: float = end[0] - start[0]
        delta_y: float = end[1] - start[1]
        span: float = delta_x * delta_x + delta_y * delta_y
        if span == 0:
            continue
        along: np.ndarray = np.clip(((grid_x - start[0]) * delta_x + (grid_y - start[1]) * delta_y) / span, 0, 1)
        distance = np.minimum(distance, np.hypot(grid_x - start[0] - along * delta_x,
                                                grid_y - start[1] - along * delta_y))
    return distance


def _polygon_weight(outline: list[tuple[float, float]], grid_x: np.ndarray, grid_y: np.ndarray,
                    spec: LandformSpec, region_width_world: float) -> np.ndarray:
    allowed: np.ndarray = shaping.inside_polygon(outline, grid_x, grid_y)
    boundary_distance_world: np.ndarray = shaping._segment_distance(outline, grid_x, grid_y)
    # Concave regions need an inset scaled to their usable thickness, not their bounding box.
    interior_radius_world: float = float(np.max(np.where(allowed, boundary_distance_world, 0)))
    region_width_world = min(region_width_world, interior_radius_world / DIAMETER_TO_RADIUS_RATIO)
    if region_width_world == 0:
        return np.zeros_like(boundary_distance_world)
    edge_scale_world: float = region_width_world * EDGE_WAVELENGTH_RATIO
    rim_scale_world: float = min(spec.feature_scale_world, edge_scale_world)
    edge_noise: np.ndarray = fbm(grid_x / edge_scale_world, grid_y / edge_scale_world, spec.seed)
    edge_noise += EDGE_DETAIL_NOISE_RATIO * fbm(
        grid_x / rim_scale_world, grid_y / rim_scale_world, spec.seed + RELIEF_SEED_OFFSET)
    inset_ratio: np.ndarray = REGION_INSET_RATIO + REGION_INSET_VARIATION_RATIO * np.hypot(
        edge_noise, EDGE_NOISE_SMOOTHING_RATIO)
    # A positive noisy offset creates bays inside the region instead of clipping outward lobes.
    distance_world: np.ndarray = (boundary_distance_world - BOUNDARY_GUARD_CELLS * shaping.CELL
                                  - region_width_world * spec.edge_roughness * inset_ratio)
    rim_variation: np.ndarray = fbm(grid_x / rim_scale_world, grid_y / rim_scale_world,
                                    spec.seed + RELIEF_SEED_OFFSET)
    rim_world: np.ndarray = np.maximum(shaping.CELL, rim_scale_world * RIM_WIDTH_RATIO * (
        1.0 + RIM_VARIATION_RATIO * spec.edge_roughness * rim_variation))
    weight: np.ndarray = np.clip(distance_world / rim_world, 0, 1)
    return np.where(allowed, weight * weight * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * weight), 0)


def _landform_relief(grid_x: np.ndarray, grid_y: np.ndarray, spec: LandformSpec) -> np.ndarray:
    if spec.kind == "dunes":
        return dune_relief(grid_x, grid_y, spec)
    if spec.kind == "canyon":
        return np.ones(np.broadcast_shapes(grid_x.shape, grid_y.shape))
    warped_x: np.ndarray
    warped_y: np.ndarray
    # Even smooth-edged regions need aperiodic interior relief.
    warped_x, warped_y = warp_domain(
        grid_x, grid_y, spec.feature_scale_world,
        RELIEF_WARP_RATIO / WARP_SCALE_RATIO * max(MIN_RELIEF_WARP_RATIO, spec.edge_roughness), spec.seed)
    noise: np.ndarray = fbm(warped_x / spec.feature_scale_world, warped_y / spec.feature_scale_world,
                            spec.seed + RELIEF_SEED_OFFSET, gain_ratio=RELIEF_OCTAVE_GAIN_RATIO)
    if spec.kind == "hills":
        return noise
    if spec.kind != "ridges":
        return 1.0 - TOP_VARIATION_RATIO * np.abs(noise)
    angle_radians: float = float(np.deg2rad(spec.direction_degrees))
    along: np.ndarray = (warped_x * np.cos(angle_radians) + warped_y * np.sin(angle_radians)) / spec.feature_scale_world
    across: np.ndarray = (-warped_x * np.sin(angle_radians) + warped_y * np.cos(angle_radians)) / spec.feature_scale_world
    relief: np.ndarray = ridged_noise(along * RIDGE_STRETCH_RATIO, across, spec.seed + RELIEF_SEED_OFFSET)
    return relief * (1.0 - CREST_HEIGHT_VARIATION_RATIO * (1.0 + noise) / NOISE_RANGE_SPAN)


def canyon_window(heights_world: np.ndarray, spec: LandformSpec,
                  points: tuple[tuple[float, float], ...], width_world: float) -> shaping.Window | None:
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = canyon_curve(points, width_world, spec.edge_roughness, spec.seed)
    reach_world: float = width_world * DIAMETER_TO_RADIUS_RATIO
    field: paths.PathField | None = paths.path_field(curve, arc, heights_world.shape, reach_world)
    if field is None:
        return None
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(field.rows, field.cols)
    width_ratio: np.ndarray = width_factors(
        field.along, width_world, CANYON_WIDTH_VARIATION_RATIO * spec.edge_roughness, spec.seed)
    end_taper: np.ndarray = np.ones_like(field.along)
    map_max_world: np.ndarray = (np.asarray(heights_world.shape[::-1]) - 1) * shaping.CELL
    for endpoint, distance, direction in (
        (curve[0], field.along, curve[1] - curve[0]),
        (curve[-1], arc[-1] - field.along, curve[-2] - curve[-1]),
    ):
        if np.all(endpoint > 0) and np.all(endpoint < map_max_world):
            direction = direction / np.linalg.norm(direction)
            # A closed end must die out before its endpoint plane, including off-axis vertices.
            projected_world: np.ndarray = ((grid_x - endpoint[0]) * direction[0]
                                          + (grid_y - endpoint[1]) * direction[1])
            # Endpoint planes must not cut a distant returning bend in a U-shaped canyon.
            cap_distance_world: np.ndarray = np.where(distance < width_world,
                                                      np.minimum(distance, projected_world), distance)
            end_taper *= np.clip(cap_distance_world / width_world, 0, 1)
    radius_world: np.ndarray = np.maximum(shaping.CELL, (
        reach_world - BOUNDARY_GUARD_CELLS * shaping.CELL)
        * width_ratio / (1 + CANYON_WIDTH_VARIATION_RATIO) * end_taper)
    weight: np.ndarray = canyon_profile(field.distance, radius_world, spec.amplitude_world) * end_taper
    if len(points) == 2:
        # Straight two-point corridors retain their original outer limit for existing callers.
        boundary_world: np.ndarray = reach_world - _distance_to_polyline(list(points), grid_x, grid_y)
        boundary_weight: np.ndarray = np.clip((boundary_world - BOUNDARY_GUARD_CELLS * shaping.CELL)
                                              / (BOUNDARY_FADE_CELLS * shaping.CELL), 0, 1)
        weight *= boundary_weight * boundary_weight * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * boundary_weight)
    # Width is an outer limit. Reduce depth rather than spill walls into adjacent lanes.
    depth_world: float = limit_canyon_depth_world(heights_world[field.rows, field.cols], weight, spec.amplitude_world)
    target: np.ndarray = heights_world[field.rows, field.cols] - depth_world
    return shaping.Window(field.rows, field.cols, weight.astype(np.float32), target)


def landform_window(heights_world: np.ndarray, spec: LandformSpec,
                    polygon: tuple[tuple[float, float], ...] | None = None,
                    points: tuple[tuple[float, float], ...] | None = None,
                    width_world: float = 0.0) -> shaping.Window | None:
    if spec.kind == "dunes":
        spec = replace(spec, feature_scale_world=max(DUNES_MIN_FEATURE_SCALE_WORLD, spec.feature_scale_world))
    if spec.kind == "canyon" and points is not None:
        return canyon_window(heights_world, spec, points, width_world)
    outline: list[tuple[float, float]] = list(polygon if polygon is not None else points or ())
    reach_world: float = width_world * DIAMETER_TO_RADIUS_RATIO if polygon is None else 0.0
    xs: tuple[float, ...]
    ys: tuple[float, ...]
    xs, ys = zip(*outline)
    bounds: tuple[slice, slice] | None = shaping._box(
        min(xs) - reach_world, max(xs) + reach_world,
        min(ys) - reach_world, max(ys) + reach_world, heights_world.shape)
    if bounds is None:
        return None
    rows: slice
    cols: slice
    rows, cols = bounds
    grid_x: np.ndarray
    grid_y: np.ndarray
    warped_x: np.ndarray
    warped_y: np.ndarray
    grid_x, grid_y = shaping._grid(rows, cols)
    region_width_world: float = (width_world if polygon is None
                                 else min(max(xs) - min(xs), max(ys) - min(ys)))
    edge_scale_world: float = min(spec.feature_scale_world, region_width_world)
    distance_world: np.ndarray
    if polygon is not None:
        weight: np.ndarray = _polygon_weight(outline, grid_x, grid_y, spec, region_width_world)
    else:
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = meander_curve(tuple(outline), width_world, CANYON_MEANDER_RATIO * spec.edge_roughness, spec.seed)
        field: paths.PathField | None = paths.path_field(curve, arc, heights_world.shape, reach_world)
        if field is None:
            return None
        # Measure the meandering channel on the existing window to preserve corridor limits.
        channel_distance: np.ndarray = _distance_to_polyline(list(map(tuple, curve)), grid_x, grid_y)
        along_world: np.ndarray = np.zeros_like(grid_x + grid_y)
        shared_rows: slice = slice(max(rows.start, field.rows.start), min(rows.stop, field.rows.stop))
        shared_cols: slice = slice(max(cols.start, field.cols.start), min(cols.stop, field.cols.stop))
        local: tuple[slice, slice] = (slice(shared_rows.start - rows.start, shared_rows.stop - rows.start),
                                     slice(shared_cols.start - cols.start, shared_cols.stop - cols.start))
        source: tuple[slice, slice] = (slice(shared_rows.start - field.rows.start, shared_rows.stop - field.rows.start),
                                      slice(shared_cols.start - field.cols.start, shared_cols.stop - field.cols.start))
        along_world[local] = field.along[source]
        width_ratio: np.ndarray = width_factors(
            along_world, width_world, CANYON_WIDTH_VARIATION_RATIO * spec.edge_roughness, spec.seed)
        end_taper: np.ndarray = np.ones_like(along_world)
        map_max: np.ndarray = (np.asarray(heights_world.shape[::-1]) - 1) * shaping.CELL
        for endpoint, distance in ((curve[0], along_world), (curve[-1], arc[-1] - along_world)):
            if np.all(endpoint > 0) and np.all(endpoint < map_max):
                end_taper *= np.clip(distance / width_world, 0, 1)
        boundary_distance_world: np.ndarray = reach_world - _distance_to_polyline(outline, grid_x, grid_y)
        distance_world = reach_world * width_ratio * end_taper - channel_distance
        inset_world: float = edge_scale_world * EDGE_INSET_RATIO * spec.edge_roughness
        rim_world: float = max(shaping.CELL, edge_scale_world * RIM_WIDTH_RATIO)
        weight = np.clip((distance_world - inset_world) / rim_world, 0, 1)
        # Warped channels must settle back to the input surface before the corridor ends.
        boundary_weight: np.ndarray = np.clip(
            (boundary_distance_world - BOUNDARY_GUARD_CELLS * shaping.CELL)
            / (BOUNDARY_FADE_CELLS * shaping.CELL), 0, 1)
        boundary_weight *= boundary_weight * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * boundary_weight)
        weight = weight * weight * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * weight) * boundary_weight * end_taper
    if not np.any(weight):
        return None
    base: np.ndarray = heights_world[rows, cols]
    relief: np.ndarray = _landform_relief(grid_x, grid_y, spec)
    if spec.kind == "ridges" and polygon is not None:
        # A ridges polygon fills a region and must not raise it; a polyline ridge is a raised lane separator.
        relief = relief - RIDGES_MEAN_LIFT_RATIO
    target: np.ndarray = base + spec.amplitude_world * relief
    if spec.kind in ("basin", "canyon"):
        target = base - spec.amplitude_world * relief
    if spec.height_world is not None:
        noise: np.ndarray = fbm(grid_x / spec.feature_scale_world, grid_y / spec.feature_scale_world, spec.seed)
        varied: np.ndarray = spec.amplitude_world * TOP_VARIATION_RATIO * np.abs(noise)
        if spec.kind == "mesa":
            target = np.maximum(base, spec.height_world - varied)
        elif spec.kind == "basin":
            target = np.minimum(base, spec.height_world + varied)
        # Absolute targets still obey the amplitude bound relative to the input surface.
        target = np.clip(target, base - spec.amplitude_world, base + spec.amplitude_world)
    return shaping.Window(rows, cols, weight.astype(np.float32), target)


def rough_plateau_window(spec: shaping.PlateauSpec, shape: tuple[int, int],
                         roughness: float, seed: int) -> shaping.Window | None:
    window: shaping.Window | None = shaping.plateau_window(spec, shape)
    if window is None or roughness == 0:
        return window
    scale_world: float = max(spec.border, shaping.CELL)
    # Domain warping can move falloff beyond its original box; keep the whole warped edge.
    expanded: shaping.Window | None = shaping.plateau_window(replace(
        spec, border=spec.border * (1.0 + PLATEAU_FALLOFF_VARIATION_RATIO)
        + scale_world * WARP_SCALE_RATIO * roughness), shape)
    assert expanded is not None
    window = expanded
    grid_x: np.ndarray
    grid_y: np.ndarray
    warped_x: np.ndarray
    warped_y: np.ndarray
    grid_x, grid_y = shaping._grid(window.rows, window.cols)
    warped_x, warped_y = warp_domain(grid_x, grid_y, scale_world, roughness, seed)
    outline: list[tuple[float, float]] = list(spec.polygon)
    inside: np.ndarray = shaping.inside_polygon(outline, warped_x, warped_y)
    falloff_world: np.ndarray = calculate_plateau_falloff_world(spec.border, grid_x, grid_y, roughness, seed)
    # The width changes on a broader scale than the edge displacement, breaking uniform slope rings.
    distance_world: np.ndarray = shaping._segment_distance(outline, warped_x, warped_y)
    outside_weight: np.ndarray
    if spec.border == 0:
        outside_weight = (distance_world <= 0).astype(np.float64)
    else:
        fraction: np.ndarray = np.clip(1.0 - distance_world / falloff_world, 0, 1)
        outside_weight = fraction * fraction * (SMOOTH_CUBIC - SMOOTH_QUADRATIC * fraction)
    weight: np.ndarray = np.where(inside, 1.0, outside_weight)
    return shaping.Window(window.rows, window.cols, weight.astype(np.float32), window.target)


def calculate_plateau_falloff_world(
    border_world: float, grid_x: np.ndarray, grid_y: np.ndarray, roughness: float, seed: int,
) -> np.ndarray:
    noise: np.ndarray = value_noise(
        grid_x / PLATEAU_FALLOFF_FEATURE_SCALE_WORLD,
        grid_y / PLATEAU_FALLOFF_FEATURE_SCALE_WORLD, seed + PLATEAU_FALLOFF_SEED_OFFSET,
    )
    strength_ratio: float = min(1.0, roughness / DEFAULT_EDGE_ROUGHNESS_RATIO)
    return border_world * (1.0 + PLATEAU_FALLOFF_VARIATION_RATIO * strength_ratio * noise)


@dataclass(frozen=True)
class SteepShareLimit:
    """An additive landform window scaled so the playable steep share stays within its limit."""
    window: shaping.Window
    amplitude_ratio: float
    playable_steep_share_before: float
    playable_steep_share_after: float
    limit_share: float


def limit_landform_steep_share(
    heights: np.ndarray, window: shaping.Window, height_scale_world: float,
    reference_limit_ratio: float, steep_threshold_degrees: float, playable: np.ndarray,
) -> SteepShareLimit:
    """Scale additive relief so the edit itself never pushes the playable steep share above its limit.

    The share is measured over the whole playable area after blending, protection and height quantization.
    The limit is the reference limit or the share before the edit, whichever is higher, so canyon walls and
    plateau rims already on the map never block a hill beside them.
    """
    base_world: np.ndarray = heights[window.rows, window.cols].astype(np.float64) * height_scale_world
    delta_world: np.ndarray = window.target - base_world
    trial_heights: np.ndarray = heights.copy()

    def measure_share(amplitude_ratio: float) -> float:
        trial_window: shaping.Window = replace(window, target=base_world + amplitude_ratio * delta_world)
        values: np.ndarray = shaping.blend(heights[window.rows, window.cols], trial_window, height_scale_world)[0]
        trial_heights[window.rows, window.cols] = values
        return float(np.mean(slope_rule.slope_plane(trial_heights)[playable] > steep_threshold_degrees))

    before_ratio: float = float(np.mean(slope_rule.slope_plane(heights)[playable] > steep_threshold_degrees))
    limit_ratio: float = max(reference_limit_ratio, before_ratio)
    share_ratio: float = measure_share(1.0)
    if share_ratio <= limit_ratio:
        return SteepShareLimit(window, 1.0, before_ratio, share_ratio, limit_ratio)
    low_ratio: float = 0.0
    high_ratio: float = 1.0
    share_ratio = before_ratio
    # Retain a measured passing bound: combined old and new relief need not have monotone slopes.
    for _ in range(LANDFORM_AMPLITUDE_SOLVE_STEPS):
        middle_ratio: float = (low_ratio + high_ratio) * DIAMETER_TO_RADIUS_RATIO
        candidate_share_ratio: float = measure_share(middle_ratio)
        if candidate_share_ratio <= limit_ratio:
            low_ratio, share_ratio = middle_ratio, candidate_share_ratio
        else:
            high_ratio = middle_ratio
    return SteepShareLimit(replace(window, target=base_world + low_ratio * delta_world), low_ratio,
                           before_ratio, share_ratio, limit_ratio)


def _gaussian_matrix(count: int, sigma_cells: float) -> np.ndarray:
    offsets_cells: np.ndarray = (np.arange(count)[:, None] - np.arange(count)[None, :]).astype(np.float64)
    weights: np.ndarray = np.exp(-GAUSSIAN_EXPONENT_RATIO * np.square(offsets_cells / sigma_cells))
    weights[np.abs(offsets_cells) > LOW_PASS_KERNEL_SIGMAS * sigma_cells] = 0.0
    # Each row is renormalised where the map edge truncates the kernel, so a flat edge stays flat.
    return weights / weights.sum(axis=1, keepdims=True)


def low_pass_world(heights_world: np.ndarray, feature_scale_world: float) -> np.ndarray:
    """Separable Gaussian low-pass of a height grid that removes wavelengths at and below the feature scale."""
    sigma_cells: float = feature_scale_world * LOW_PASS_SIGMA_WAVELENGTH_RATIO / shaping.CELL
    row_kernel: np.ndarray = _gaussian_matrix(heights_world.shape[0], sigma_cells)
    column_kernel: np.ndarray = _gaussian_matrix(heights_world.shape[1], sigma_cells)
    return row_kernel @ heights_world @ column_kernel.T


def low_pass_open_world(heights_world: np.ndarray, feature_scale_world: float, held: np.ndarray) -> np.ndarray:
    """low_pass_world averaging only cells outside held (normalised convolution), so held heights (heaps, corridors,
    plates) never bleed into the open ground around them; a cell with no open ground within reach keeps its height.

    smooth_relief's plain low-pass pulled open ground toward the heaps and channel walls beside it
    and raised its fine relief from 4.5 to 5.0 world units."""
    open_ratio: np.ndarray = (~held).astype(np.float64)
    open_weight: np.ndarray = low_pass_world(open_ratio, feature_scale_world)
    open_sum_world: np.ndarray = low_pass_world(heights_world * open_ratio, feature_scale_world)
    has_open_ground: np.ndarray = open_weight > OPEN_WEIGHT_MIN_RATIO
    return np.where(has_open_ground, open_sum_world / np.where(has_open_ground, open_weight, 1.0), heights_world)
