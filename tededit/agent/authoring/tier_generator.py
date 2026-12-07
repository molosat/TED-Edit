"""Tier relief synthesis (layered map method, layer 2 for tier planets): flat levels stacked by natural cliffs, with
mesas on top and relief on the level surfaces, from a TierProfile and a seed, plus a sunk water basin along the grid
edge when a SunkBasin is learned, and connecting ramps until no compartment of climbable ground is sealed off.

Owns the level outlines (each level a lobed signed distance cut to its learned area share, inside the level below),
the mesa outlines, and stacking them into heights: every outline becomes a blurred-indicator cliff (tier_cliffs varies
its run and adds ramps), never a multiplicative mask, a ring of one field's contours or a straight band; a learned
surface ReliefProfile, when given, adds heaps and swells on top through relief_generator. It never reads reference
heights, only the profiles' numbers. Measuring lives in tier_profile; writing documents in tededit.agent.tools_tiers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tededit import shaping, slope_rule
from . import relief_generator, relief_raster
from .relief_profile import SQUARE_WORLD_PER_HECTARE, ReliefProfile
from .tier_cliffs import (RAMP_MEAN_SLOPE_DEGREES, RAMP_MIN_SPACING_WORLD, Ramp, StepRatios, blur_cliff,
                          build_ramp_wobble_world, build_ramped_step, find_outline_cells, lay_incline)
from .tier_profile import SunkBasin, TierProfile, measure_level_surface

# Each level's outline starts as the upper part of its own warped fbm: a few broad irregular patches per map.
LEVEL_FIELD_SCALE_WORLD = 1800.0
LEVEL_FIELD_OCTAVES = 3
LEVEL_FIELD_WARP_SCALE_WORLD = 700.0
LEVEL_FIELD_WARP_WORLD = 160.0
# An upper level grows inside the one below, pulled toward its interior so it rarely hugs the lower cliff; it keeps a
# ledge of at least LEDGE_MIN_WORLD (or one cliff run, if longer) so two cliffs never merge into one taller face.
INTERIOR_PULL_RATIO = 1.0
INTERIOR_PULL_REACH_WORLD = 500.0
LEDGE_MIN_WORLD = 100.0
# The outline is then the patch's signed distance displaced by two lobe noises, as the W15 rolling band's edge is:
# broad bays and headlands plus a jagged fine edge, so a cliff line never reads as a contour of a smooth field. The
# distance is first rounded over OUTLINE_ROUNDING_WORLD: its creases (the straight ridges midway between two patches)
# otherwise cut straight cliff segments where the threshold meets them.
OUTLINE_ROUNDING_WORLD = 300.0
LOBE_SCALE_WORLD = 600.0
LOBE_WORLD = 160.0
LOBE_FINE_SCALE_WORLD = 160.0
LOBE_FINE_WORLD = 45.0
LEVEL_OUTLINE_WARP_SCALE_WORLD = 200.0
LEVEL_OUTLINE_WARP_AMPLITUDE_WORLD = 200.0
# The first upper level keeps clear of the generated region's own edge (held plates and corridors, a polygon's border)
# by a ledge widened by broad lobes of this median size, so a level filling a polygon never traces its straight sides.
HOST_LOBE_SCALE_WORLD = 1200.0
HOST_LOBE_WORLD = 350.0
# A ledge's widening (the host lobes, or an upper level's own lobes) is log-normal with this spread, so always
# positive: an additive lobe clamped at zero left stretches where the ledge sat at its minimum width and the cliff ran
# parallel to the edge below it.
LEDGE_WIDENING_LOG_SD = 0.7
# Patches and holes smaller than this are speckle, not tiers; they are dropped or filled.
MIN_PATCH_HECTARES = 3.0
# Mesas: stretched, lobed discs on the top level. Each is stretched up to MESA_MAX_ASPECT_RATIO along a random heading,
# then its edge moves by lobes of this share of its radius (broad at the radius, fine at a third of it): round discs
# read as rings in the overview. Areas are drawn log-uniformly between the profile's smallest and largest. A mesa
# reaching past the top level's edge is trimmed there, and a ledge narrower than MESA_MERGE_GAP_LEDGES ledges between
# a mesa and that edge is filled, so the two cliffs become one taller face instead of running side by side.
MESA_MAX_ASPECT_RATIO = 2.0
MESA_LOBE_RATIO = 0.5
MESA_LOBE_FINE_RATIO = 0.15
MESA_LOBE_FINE_SCALE_RATIO = 1.0 / 3.0
MESA_MERGE_GAP_LEDGES = 2.0
# Surface relief fades out onto mesa tops over this scale.
MESA_TOP_FADE_WORLD = 100.0
# Mesas take room from the top level, so the levels are cut twice: once to place mesas, once with their area known.
SHARE_SOLVE_PASSES = 2
SHARE_SOLVE_STEPS = 24

# Every stage draws from its own stream, so stages stay independent and one seed is fully deterministic.
SEED_LEVEL_FIELD = 2101
SEED_LEVEL_WARP = 2201
SEED_LEVEL_LOBE = 2301
SEED_MESA = 2401
SEED_MESA_LOBE = 2501
SEED_HOST_LOBE = 2801
SEED_SURFACE = 2901
# Each level's cliff (and the mesas' after them) draws its run noise and ramps from the seed plus this times its index.
SEED_CLIFF_STRIDE = 37
# A sunk basin (tier_profile.SunkBasin) is lowest-level ground along the grid edge, a ledge clear of the first upper
# level, sunk by its learned depth through a cliff of the profile's run. Its reach inland from the edge varies
# log-normally along it by a warped fbm of the level field's scale, and its outline carries the levels' lobes; the
# reach's log spread is solved (bisection up to BASIN_MAX_REACH_LOG_SD over BASIN_REACH_SOLVE_STEPS) so the learned
# part of the basin lies inside the share region. Only pieces touching the grid edge stay, as all four of shipped
# Dantooine's do, joined to it by necks at least BASIN_MIN_NECK_WORLD wide: the cliff blur leaves a narrower neck too
# shallow to hold water, and the water beyond it a pool cut off from the edge. Its floor stays flat, as shipped
# Dantooine's is (wet ground p10 and p50 within 2 units), so surface relief fades out over it. The cliff toe below the
# table widens the water past the cut and the neck rule trims it, so the cut's size is bisected over
# BASIN_SHARE_SOLVE_STEPS against the measured wet share.
BASIN_REACH_SOLVE_STEPS = 16
BASIN_MAX_REACH_LOG_SD = 4.0
BASIN_MIN_NECK_WORLD = 2 * LEDGE_MIN_WORLD
BASIN_SHARE_SOLVE_STEPS = 10
SEED_BASIN_FIELD = 3001
SEED_BASIN_WARP = 3101
SEED_BASIN_LOBE = 3201
SEED_BASIN_CLIFF = 3301
# Compartments: once the levels, basin and surface stand, every piece of dry ground under the climb
# limit inside the share region that is cut off from the largest piece (the open map) and holds at least
# MIN_CONNECTED_COMPARTMENT_HECTARES gets a connecting ramp. Dantooine seed 11 sealed a 483 ha lower terrace behind a
# 63-unit barrier while the level ramps already ran at three times the learned density, so that density is a floor,
# not a cap. The Team markers' approach discs are left out of the reading, as base approaches read the ring beyond
# them: ground joined to the open map only through a base is sealed. A connecting ramp runs from the compartment's
# outline cell nearest the open map to the open cell nearest that, lengthened at both ends so it climbs at
# tier_cliffs.RAMP_MEAN_SLOPE_DEGREES. One that joins nothing is undone and the next nearest outline cell at least
# tier_cliffs.RAMP_MIN_SPACING_WORLD from the tried ones is tried, up to CONNECTING_RAMP_TRIES per compartment and
# MAX_CONNECTING_RAMPS in all; a compartment no try joins, or one the cap leaves, is reported.
MIN_CONNECTED_COMPARTMENT_HECTARES = 20.0
CONNECTING_RAMP_TRIES = 6
MAX_CONNECTING_RAMPS = 12
SEED_CONNECTING_RAMPS = 3401
SEED_LEVEL_OUTLINE_WARP = 3501


@dataclass(frozen=True)
class GeneratedTiers:
    heights_world: np.ndarray            # absolute heights: the profile's levels, mesas and surface relief
    level_masks: tuple[np.ndarray, ...]  # ground at or above each level, lowest (everything) first
    mesa_masks: tuple[np.ndarray, ...]
    surface_world: np.ndarray            # the surface relief alone (zero without a surface profile)
    basin_mask: np.ndarray | None = None  # the sunk basin's cut, None without a learned basin
    table_world: float | None = None      # the basin's water table, None without a learned basin
    connecting_ramps: tuple[Ramp, ...] = ()                  # laid to join sealed compartments, in cells
    unjoined_compartments_hectares: tuple[float, ...] = ()   # sealed compartments no connecting ramp joined


def _measure_signed_distance_world(mask: np.ndarray) -> np.ndarray:
    """Distance to the mask's edge in world units: positive inside, negative outside."""
    inside_world: np.ndarray = relief_raster.measure_distance_cells(~mask) * shaping.CELL
    outside_world: np.ndarray = relief_raster.measure_distance_cells(mask) * shaping.CELL
    return np.where(mask, inside_world, -outside_world)


def _cut_share(field: np.ndarray, candidates: np.ndarray, region: np.ndarray, target_cells: float) -> np.ndarray:
    """The candidate cells whose field is above the level that puts target_cells of region above it (bisection)."""
    values: np.ndarray = field[candidates & region]
    if values.size <= target_cells:
        return candidates.copy()
    low: float = float(values.min())
    high: float = float(values.max())
    for _ in range(SHARE_SOLVE_STEPS):
        middle: float = 0.5 * (low + high)
        if np.count_nonzero(values > middle) > target_cells:
            low = middle
        else:
            high = middle
    return candidates & (field > 0.5 * (low + high))


def _drop_speckle(mask: np.ndarray) -> np.ndarray:
    min_cells: int = math.ceil(MIN_PATCH_HECTARES * SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2)
    kept: np.ndarray = relief_raster.drop_small_components(mask, min_cells)
    return ~relief_raster.drop_small_components(~kept, min_cells)


@dataclass(frozen=True)
class LevelFields:
    """Per upper level, the seeded outline field and lobe offset, plus the ledge widening along the region's edge;
    fixed across share passes so outlines only grow or shrink."""
    outline_fields: tuple[np.ndarray, ...]
    lobes_world: tuple[np.ndarray, ...]
    host_widening_world: np.ndarray


def build_level_fields(shape: tuple[int, int], level_count: int, seed: int) -> LevelFields:
    outline_fields: list[np.ndarray] = []
    lobes_world: list[np.ndarray] = []
    for level in range(1, level_count):
        noise: np.ndarray = relief_raster.fbm(shape, LEVEL_FIELD_SCALE_WORLD, LEVEL_FIELD_OCTAVES,
                                              np.random.default_rng(seed + SEED_LEVEL_FIELD + level))
        outline_fields.append(relief_raster.warp(noise, np.random.default_rng(seed + SEED_LEVEL_WARP + level),
                                                 LEVEL_FIELD_WARP_SCALE_WORLD, LEVEL_FIELD_WARP_WORLD))
        lobe_generator: np.random.Generator = np.random.default_rng(seed + SEED_LEVEL_LOBE + level)
        lobes_world.append(LOBE_WORLD * relief_raster.lattice_noise(shape, LOBE_SCALE_WORLD, lobe_generator)
                           + LOBE_FINE_WORLD * relief_raster.lattice_noise(shape, LOBE_FINE_SCALE_WORLD,
                                                                           lobe_generator))
    host_widening_world: np.ndarray = HOST_LOBE_WORLD * np.exp(LEDGE_WIDENING_LOG_SD * relief_raster.lattice_noise(
        shape, HOST_LOBE_SCALE_WORLD, np.random.default_rng(seed + SEED_HOST_LOBE)))
    return LevelFields(tuple(outline_fields), tuple(lobes_world), host_widening_world)


def cut_level_masks(fields: LevelFields, region: np.ndarray, share_region: np.ndarray, target_cells: list[float],
                    ledge_world: float, *, outline_warp_seed: int | None = None) -> list[np.ndarray]:
    """Ground at or above each level: the whole grid, then each upper level's lobed outline inside the one below,
    holding target_cells of share_region.

    The first upper level grows inside region too, a lobed ledge clear of its edge: held plates and corridors, and a
    polygon's border, stay on the lowest level, so no window edge ever cuts a tier into a straight step.
    """
    masks: list[np.ndarray] = [np.ones(region.shape, dtype=bool)]
    for outline_field, lobes_world, cells in zip(fields.outline_fields, fields.lobes_world, target_cells):
        is_first: bool = len(masks) == 1
        host_depth_world: np.ndarray = _measure_signed_distance_world(region if is_first else masks[-1])
        pulled: np.ndarray = outline_field + INTERIOR_PULL_RATIO * relief_raster.smoothstep(
            host_depth_world / INTERIOR_PULL_REACH_WORLD)
        # The ledge widens by lobes, so a level filling its host never runs parallel to the host's edge (a polygon's
        # straight border would come back as a straight cliff). Along the region's edge the level's own lobes jag the
        # widened ledge too: broad widening alone still left long, gently tilted straight cliffs in a small polygon.
        widening_world: np.ndarray = (fields.host_widening_world - lobes_world if is_first
                                      else LOBE_WORLD * np.exp(LEDGE_WIDENING_LOG_SD * lobes_world / LOBE_WORLD))
        room: np.ndarray = host_depth_world > ledge_world + np.maximum(widening_world, 0.0)
        patch: np.ndarray = _cut_share(pulled, room, share_region, cells)
        lobed_world: np.ndarray = relief_raster.low_pass_relief(_measure_signed_distance_world(patch),
                                                                OUTLINE_ROUNDING_WORLD) + lobes_world
        if outline_warp_seed is not None:
            # Mid-scale displacement bends straight stretches left between the broad and fine lobes.
            generator: np.random.Generator = np.random.default_rng(
                outline_warp_seed + SEED_LEVEL_OUTLINE_WARP + len(masks))
            lobed_world = relief_raster.warp(lobed_world, generator, LEVEL_OUTLINE_WARP_SCALE_WORLD,
                                             LEVEL_OUTLINE_WARP_AMPLITUDE_WORLD)
        masks.append(_drop_speckle(_cut_share(lobed_world, room, share_region, cells)))
    return masks


@dataclass(frozen=True)
class MesaOutline:
    """One drawn mesa shape, before it is fitted to the top level."""
    radius_world: float
    aspect_ratio: float
    heading_radians: float
    lobes: np.ndarray            # unit-free edge displacement, a share of the radius


def draw_mesa_outline(shape: tuple[int, int], smallest_hectares: float, largest_hectares: float,
                      generator: np.random.Generator, lobe_generator: np.random.Generator) -> MesaOutline:
    area_hectares: float = math.exp(generator.uniform(math.log(smallest_hectares), math.log(largest_hectares)))
    radius_world: float = math.sqrt(area_hectares * SQUARE_WORLD_PER_HECTARE / math.pi)
    lobes: np.ndarray = (MESA_LOBE_RATIO * relief_raster.lattice_noise(shape, radius_world, lobe_generator)
                         + MESA_LOBE_FINE_RATIO * relief_raster.lattice_noise(
                             shape, radius_world * MESA_LOBE_FINE_SCALE_RATIO, lobe_generator))
    return MesaOutline(radius_world, generator.uniform(1.0, MESA_MAX_ASPECT_RATIO), generator.uniform(0.0, math.pi),
                       lobes)


def fit_mesa(outline: MesaOutline, centre: tuple[int, int], top_level: np.ndarray,
             top_depth_world: np.ndarray, merge_gap_world: float) -> np.ndarray:
    """The outline at centre, trimmed to top_level, with any narrower ledge to the top level's edge filled."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(top_level.shape, dtype=np.float64)
    row_offsets_world: np.ndarray = (rows - centre[0]) * shaping.CELL
    col_offsets_world: np.ndarray = (cols - centre[1]) * shaping.CELL
    along_world: np.ndarray = (row_offsets_world * math.cos(outline.heading_radians)
                               + col_offsets_world * math.sin(outline.heading_radians))
    across_world: np.ndarray = (col_offsets_world * math.cos(outline.heading_radians)
                                - row_offsets_world * math.sin(outline.heading_radians))
    # Lengthening one axis by sqrt(aspect) and shortening the other keeps the drawn area.
    stretched_world: np.ndarray = np.hypot(along_world / math.sqrt(outline.aspect_ratio),
                                           across_world * math.sqrt(outline.aspect_ratio))
    drawn: np.ndarray = stretched_world < outline.radius_world * (1.0 + outline.lobes)
    labels: np.ndarray = relief_raster.label_components(drawn & top_level)[0]
    # Deep bays can cut a lobe off; only the part around the centre is the mesa.
    mesa: np.ndarray = (labels == labels[centre]) & (labels > 0)
    # A cell lies on a narrow ledge between the mesa and the top level's edge when its distances to both add up to
    # no more than the merge gap.
    to_mesa_world: np.ndarray = relief_raster.measure_distance_cells(mesa) * shaping.CELL
    return mesa | (top_level & (to_mesa_world + top_depth_world <= merge_gap_world))


def place_mesas(top_level: np.ndarray, region: np.ndarray, share_region: np.ndarray, profile: TierProfile,
                ledge_world: float, seed: int) -> list[np.ndarray]:
    """Up to the profile's mesa count of stretched, lobed discs centred in share_region on top_level ground inside
    region, a ledge plus their radius clear of its edge and of each other."""
    generator: np.random.Generator = np.random.default_rng(seed + SEED_MESA)
    lobe_generator: np.random.Generator = np.random.default_rng(seed + SEED_MESA_LOBE)
    host: np.ndarray = top_level & region
    depth_world: np.ndarray = _measure_signed_distance_world(host)
    taken: np.ndarray = np.zeros(region.shape, dtype=bool)
    mesas: list[np.ndarray] = []
    for _ in range(profile.mesa_count):
        outline: MesaOutline = draw_mesa_outline(region.shape, *profile.mesa_area_hectares, generator, lobe_generator)
        clear_of_taken_world: np.ndarray = relief_raster.measure_distance_cells(taken) * shaping.CELL
        reach_world: float = outline.radius_world + ledge_world
        centres: np.ndarray = np.flatnonzero((depth_world > reach_world) & (clear_of_taken_world > reach_world)
                                             & share_region)
        if not centres.size:
            continue
        centre: tuple[int, int] = np.unravel_index(generator.choice(centres), region.shape)
        mesa: np.ndarray = fit_mesa(outline, centre, host & ~taken, depth_world,
                                    MESA_MERGE_GAP_LEDGES * ledge_world)
        mesas.append(mesa)
        taken |= mesa
    return mesas


def _measure_level_cells(profile: TierProfile, region: np.ndarray, mesa_cells: int) -> list[float]:
    """Target region cells at or above each upper level, the mesas' cells counted on top of the shares."""
    shares: np.ndarray = np.asarray(profile.level_area_shares)
    open_cells: float = float(region.sum() - mesa_cells)
    return [open_cells * float(shares[level:].sum()) + mesa_cells for level in range(1, profile.tier_count)]


def stack_cliffs(level_masks: list[np.ndarray], mesas: list[np.ndarray], share_region: np.ndarray,
                 profile: TierProfile, seed: int) -> np.ndarray:
    """The profile's base level plus each upper level's and the mesas' cliff steps (tier_cliffs)."""
    level_seeds: list[int] = [seed + index * SEED_CLIFF_STRIDE for index in range(len(profile.tier_spacing_world))]
    level_ratios: list[np.ndarray] = [blur_cliff(mask, profile, level_seed)
                                      for mask, level_seed in zip(level_masks[1:], level_seeds)]
    mesa_seed: int = seed + len(profile.tier_spacing_world) * SEED_CLIFF_STRIDE
    # Mesas get no ramps: the shipped ramp count is read on level edges only.
    mesa_ratio: np.ndarray = (blur_cliff(np.logical_or.reduce(mesas), profile, mesa_seed) if mesas
                              else np.zeros(share_region.shape))
    below_ratios: list[np.ndarray] = [np.ones(share_region.shape), *level_ratios[:-1]]
    above_ratios: list[np.ndarray] = [np.maximum(upper, mesa_ratio) for upper in level_ratios[1:]] + [mesa_ratio]
    heights_world: np.ndarray = profile.base_level_world + profile.mesa_rise_world * mesa_ratio
    for spacing_world, mask, own, below, above, level_seed in zip(profile.tier_spacing_world, level_masks[1:],
                                                                  level_ratios, below_ratios, above_ratios,
                                                                  level_seeds):
        heights_world += build_ramped_step(mask, StepRatios(own, below, above), share_region, spacing_world, profile,
                                           level_seed)
    return heights_world


@dataclass(frozen=True)
class BasinFields:
    """The seeded fields a sunk basin is cut from; fixed across share passes so the basin only grows or shrinks."""
    reach_noise: np.ndarray            # unit-std warped fbm read at each cell's nearest grid-edge cell
    lobes_world: np.ndarray
    edge_distance_world: np.ndarray    # to the grid edge


def build_basin_fields(shape: tuple[int, int], seed: int) -> BasinFields:
    noise: np.ndarray = relief_raster.fbm(shape, LEVEL_FIELD_SCALE_WORLD, LEVEL_FIELD_OCTAVES,
                                          np.random.default_rng(seed + SEED_BASIN_FIELD))
    reach_noise: np.ndarray = relief_raster.warp(noise, np.random.default_rng(seed + SEED_BASIN_WARP),
                                                 LEVEL_FIELD_WARP_SCALE_WORLD, LEVEL_FIELD_WARP_WORLD)
    lobe_generator: np.random.Generator = np.random.default_rng(seed + SEED_BASIN_LOBE)
    lobes_world: np.ndarray = (LOBE_WORLD * relief_raster.lattice_noise(shape, LOBE_SCALE_WORLD, lobe_generator)
                               + LOBE_FINE_WORLD * relief_raster.lattice_noise(shape, LOBE_FINE_SCALE_WORLD,
                                                                               lobe_generator))
    # Each cell reads the noise at its nearest grid-edge cell, so the reach varies along the edge only and the basin
    # deepens monotonically toward the edge: a cut of it always joins the edge.
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    side_distances: np.ndarray = np.stack((rows, shape[0] - 1 - rows, cols, shape[1] - 1 - cols))
    nearest_side: np.ndarray = np.argmin(side_distances, axis=0)
    edge_rows: np.ndarray = np.choose(nearest_side, (np.zeros(shape, dtype=int), np.full(shape, shape[0] - 1), rows,
                                                     rows))
    edge_cols: np.ndarray = np.choose(nearest_side, (cols, cols, np.zeros(shape, dtype=int),
                                                     np.full(shape, shape[1] - 1)))
    edge_noise: np.ndarray = relief_raster.normalize(reach_noise)[edge_rows, edge_cols]
    return BasinFields(edge_noise, lobes_world, side_distances.min(axis=0) * shaping.CELL)


def _score_basin_cells(fields: BasinFields, reach_log_sd: float) -> np.ndarray:
    """A cell is in the basin when its lobed edge distance is under the local reach, which varies log-normally with
    spread reach_log_sd along the edge: the log reach less the log distance is the score, and a cut's threshold sets
    the median reach."""
    lobed_distance_world: np.ndarray = np.maximum(fields.edge_distance_world + fields.lobes_world, shaping.CELL)
    return reach_log_sd * fields.reach_noise - np.log(lobed_distance_world)


def solve_reach_log_sd(fields: BasinFields, room: np.ndarray, share_region: np.ndarray, target_cells: float,
                       region_share_ratio: float) -> float:
    """The reach spread that puts region_share_ratio of a target_cells cut inside share_region: a wider spread gathers
    the basin into fewer, deeper bays, so the share inside rises with it."""
    everywhere: np.ndarray = np.ones(room.shape, dtype=bool)
    low_log_sd: float = 0.0
    high_log_sd: float = BASIN_MAX_REACH_LOG_SD
    for _ in range(BASIN_REACH_SOLVE_STEPS):
        middle_log_sd: float = 0.5 * (low_log_sd + high_log_sd)
        cut: np.ndarray = _cut_share(_score_basin_cells(fields, middle_log_sd), room, everywhere, target_cells)
        inside_ratio: float = float(np.count_nonzero(cut & share_region)) / max(int(np.count_nonzero(cut)), 1)
        if inside_ratio < region_share_ratio:
            low_log_sd = middle_log_sd
        else:
            high_log_sd = middle_log_sd
    return 0.5 * (low_log_sd + high_log_sd)


def cut_basin_mask(score: np.ndarray, room: np.ndarray, target_cells: float) -> np.ndarray:
    """The target_cells best-scoring room cells, in pieces joined to the grid edge by necks at least
    BASIN_MIN_NECK_WORLD wide."""
    cut: np.ndarray = _drop_speckle(_cut_share(score, room, np.ones(room.shape, dtype=bool), target_cells))
    neck_steps: int = round(BASIN_MIN_NECK_WORLD / 2 / shaping.CELL)
    opened: np.ndarray = cut & relief_raster.grow_mask(relief_raster.shrink_mask(cut, neck_steps), neck_steps)
    labels: np.ndarray = relief_raster.label_components(opened)[0]
    edge_labels: np.ndarray = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return opened & np.isin(labels, edge_labels[edge_labels > 0])


@dataclass(frozen=True)
class SunkGround:
    heights_world: np.ndarray     # the stacked levels with the basin sunk
    basin_mask: np.ndarray
    basin_ratio: np.ndarray       # blur_cliff of the basin: 1 on its floor, 0 off its cliff
    table_world: float

    @property
    def wet_cells(self) -> int:
        return int(np.count_nonzero(self.heights_world < self.table_world))


def sink_basin(stacked_world: np.ndarray, level_masks: list[np.ndarray], region: np.ndarray,
               share_region: np.ndarray, profile: TierProfile, basin: SunkBasin, ledge_world: float,
               base_discs: np.ndarray, seed: int) -> SunkGround:
    """The stacked levels with a sunk basin of the learned share cut along the grid edge on the lowest level, a
    ledge clear of the first upper level and of base_discs, its floor floor_depth_spacings lowest spacings down and its
    table water_depth_world over that floor."""
    fields: BasinFields = build_basin_fields(region.shape, seed)
    clear_of_upper_world: np.ndarray = relief_raster.measure_distance_cells(level_masks[1]) * shaping.CELL
    clear_of_bases_world: np.ndarray = relief_raster.measure_distance_cells(base_discs) * shaping.CELL
    room: np.ndarray = region & (clear_of_upper_world > ledge_world) & (clear_of_bases_world > ledge_world)
    floor_depth_world: float = basin.floor_depth_spacings * profile.tier_spacing_world[0]
    table_world: float = profile.base_level_world - floor_depth_world + basin.water_depth_world
    wanted_cells: float = basin.map_share * region.size
    score: np.ndarray = _score_basin_cells(fields, solve_reach_log_sd(fields, room, share_region, wanted_cells,
                                                                      basin.region_share_ratio))
    # More cut cells never flood less, so the cut's size is bisected on the water it holds.
    low_cells: float = 0.0
    high_cells: float = float(np.count_nonzero(room))
    sunk: SunkGround | None = None
    for _ in range(BASIN_SHARE_SOLVE_STEPS):
        target_cells: float = 0.5 * (low_cells + high_cells)
        basin_mask: np.ndarray = cut_basin_mask(score, room, target_cells)
        basin_ratio: np.ndarray = blur_cliff(basin_mask, profile, seed + SEED_BASIN_CLIFF)
        sunk_world: np.ndarray = stacked_world - floor_depth_world * basin_ratio
        candidate: SunkGround = SunkGround(sunk_world, basin_mask, basin_ratio, table_world)
        wet_cells: int = candidate.wet_cells
        if sunk is None or abs(wet_cells - wanted_cells) < abs(sunk.wet_cells - wanted_cells):
            sunk = candidate
        if wet_cells < wanted_cells:
            low_cells = target_cells
        else:
            high_cells = target_cells
    assert sunk is not None, "BASIN_SHARE_SOLVE_STEPS must allow at least one cut"
    return sunk


def generate_tiers(region: np.ndarray, profile: TierProfile, seed: int, share_region: np.ndarray | None = None,
                   surface: ReliefProfile | None = None, basin: SunkBasin | None = None,
                   base_discs: np.ndarray | None = None, *, is_outline_warp_enabled: bool = False) -> GeneratedTiers:
    """New seeded tier relief over the whole grid: upper levels inside region, their shares cut to the profile's over
    share_region (default region: the area the profile was learned on), where the mesas stand too; with a surface
    profile (learned on a reference's level surfaces), its heaps and swells on top; with a sunk basin, that basin
    along the grid edge (sink_basin) and its water table, kept off base_discs (the Team markers' approach discs)."""
    shared: np.ndarray = region if share_region is None else share_region
    ledge_world: float = max(LEDGE_MIN_WORLD, profile.edge_falloff_world)
    fields: LevelFields = build_level_fields(region.shape, profile.tier_count, seed)
    mesas: list[np.ndarray] = []
    level_masks: list[np.ndarray] = []
    for _ in range(SHARE_SOLVE_PASSES):
        mesa_cells: int = int(np.count_nonzero(np.logical_or.reduce(mesas) & shared)) if mesas else 0
        level_masks = cut_level_masks(fields, region, shared, _measure_level_cells(profile, shared, mesa_cells),
                                      ledge_world, outline_warp_seed=seed if is_outline_warp_enabled else None)
        mesas = (place_mesas(level_masks[-1], region, shared, profile, ledge_world, seed) if profile.mesa_count
                 else [])
    stacked_world: np.ndarray = stack_cliffs(level_masks, mesas, shared, profile, seed)
    discs: np.ndarray = np.zeros(region.shape, dtype=bool) if base_discs is None else base_discs
    sunk: SunkGround | None = (sink_basin(stacked_world, level_masks, region, shared, profile, basin, ledge_world,
                                          discs, seed) if basin is not None else None)
    if sunk is not None:
        stacked_world = sunk.heights_world
    surface_world: np.ndarray = (build_surface(stacked_world, shared, mesas, profile, surface, seed)
                                 if surface is not None else np.zeros(region.shape))
    if sunk is not None:
        surface_world = surface_world * (1.0 - sunk.basin_ratio)
    table_world: float | None = None if sunk is None else sunk.table_world
    connected: ConnectedGround = connect_compartments(stacked_world + surface_world,
                                                      OpenGroundReading(shared, discs, table_world), seed)
    return GeneratedTiers(connected.heights_world, tuple(level_masks), tuple(mesas), surface_world,
                          None if sunk is None else sunk.basin_mask, table_world, connected.ramps,
                          connected.unjoined_hectares)


@dataclass(frozen=True)
class OpenGroundReading:
    """Where label_open_ground reads ground: the share region, less the Team markers' approach discs and the water
    under the table (None without one)."""
    share_region: np.ndarray
    base_discs: np.ndarray
    table_world: float | None


def label_open_ground(heights_world: np.ndarray, reading: OpenGroundReading) -> tuple[np.ndarray, int]:
    """(labels, open label) of the dry ground under the climb limit the reading covers: the open label is the
    largest piece's, 0 when there is none."""
    # The kernel's quantised rule, as the written map's passability will read: a plain slope threshold left 49 and
    # 31 ha pieces that Reset Passability seals (Dantooine seed 11).
    is_climbable: np.ndarray = ~slope_rule.steep_plane_world(heights_world)
    is_dry: np.ndarray = (np.ones(heights_world.shape, dtype=bool) if reading.table_world is None
                          else heights_world >= reading.table_world)
    labels: np.ndarray = relief_raster.label_components(reading.share_region & ~reading.base_discs & is_climbable
                                                        & is_dry)[0]
    sizes: np.ndarray = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels, int(np.argmax(sizes))


def find_nearest_cell(mask: np.ndarray, cell: tuple[int, int]) -> tuple[int, int]:
    """The cell of mask nearest cell; mask holds at least one cell."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(mask)
    nearest: int = int(np.argmin(np.hypot(rows - cell[0], cols - cell[1])))
    return int(rows[nearest]), int(cols[nearest])


@dataclass(frozen=True)
class ConnectingRamp:
    ramp: Ramp              # foot and head in cells
    foot_world: float       # ground height at the foot
    head_world: float       # ground height at the head


def plan_connecting_ramp(heights_world: np.ndarray, sealed_cell: tuple[int, int],
                         open_cell: tuple[int, int]) -> ConnectingRamp:
    """A ramp from sealed_cell to open_cell, lengthened equally at both ends until it climbs at
    RAMP_MEAN_SLOPE_DEGREES; each end stands at the ground's height there."""
    axis: np.ndarray = np.subtract(open_cell, sealed_cell).astype(np.float64)
    gap_cells: float = max(float(np.hypot(*axis)), 1.0)
    unit: np.ndarray = axis / gap_cells
    rise_world: float = abs(float(heights_world[open_cell] - heights_world[sealed_cell]))
    run_cells: float = max(rise_world / math.tan(math.radians(RAMP_MEAN_SLOPE_DEGREES)) / shaping.CELL, gap_cells)
    extension_cells: float = (run_cells - gap_cells) / 2
    foot: np.ndarray = np.asarray(sealed_cell, dtype=np.float64) - unit * extension_cells
    head: np.ndarray = np.asarray(open_cell, dtype=np.float64) + unit * extension_cells
    ends_world: np.ndarray = relief_raster.sample_bilinear(heights_world, np.array([foot[0], head[0]]),
                                                           np.array([foot[1], head[1]]))
    return ConnectingRamp(Ramp((float(foot[0]), float(foot[1])), (float(head[0]), float(head[1]))),
                          float(ends_world[0]), float(ends_world[1]))


@dataclass(frozen=True)
class ConnectedGround:
    heights_world: np.ndarray
    ramps: tuple[Ramp, ...]                 # in cells
    unjoined_hectares: tuple[float, ...]    # compartments still sealed: no try joined them, or the ramp cap came first


def join_compartment(heights_world: np.ndarray, compartment: np.ndarray, open_ground: np.ndarray,
                     reading: OpenGroundReading, wobble_world: np.ndarray) -> tuple[np.ndarray, Ramp] | None:
    """heights_world with one connecting ramp that joins compartment to open_ground, and the ramp; None when no try
    joins it."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(find_outline_cells(compartment))
    distance_cells: np.ndarray = relief_raster.measure_distance_cells(open_ground)
    spacing_cells: float = RAMP_MIN_SPACING_WORLD / shaping.CELL
    tried: list[tuple[int, int]] = []
    for index in np.argsort(distance_cells[rows, cols], kind="stable"):
        if len(tried) == CONNECTING_RAMP_TRIES:
            break
        sealed_cell: tuple[int, int] = (int(rows[index]), int(cols[index]))
        if any(math.dist(sealed_cell, earlier) < spacing_cells for earlier in tried):
            continue
        tried.append(sealed_cell)
        planned: ConnectingRamp = plan_connecting_ramp(heights_world, sealed_cell,
                                                       find_nearest_cell(open_ground, sealed_cell))
        laid_world: np.ndarray = lay_incline(heights_world, planned.ramp, planned.foot_world, planned.head_world,
                                             wobble_world)
        labels: np.ndarray
        open_label: int
        labels, open_label = label_open_ground(laid_world, reading)
        if open_label and np.any(labels[compartment] == open_label):
            return laid_world, planned.ramp
    return None


def connect_compartments(heights_world: np.ndarray, reading: OpenGroundReading, seed: int) -> ConnectedGround:
    """heights_world with connecting ramps until every compartment over MIN_CONNECTED_COMPARTMENT_HECTARES joins the
    open map, or MAX_CONNECTING_RAMPS are laid."""
    min_cells: float = MIN_CONNECTED_COMPARTMENT_HECTARES * SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2
    wobble_world: np.ndarray = build_ramp_wobble_world(heights_world.shape, seed + SEED_CONNECTING_RAMPS)
    unjoined: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    unjoined_hectares: list[float] = []
    ramps: list[Ramp] = []
    while len(ramps) < MAX_CONNECTING_RAMPS:
        labels: np.ndarray
        open_label: int
        labels, open_label = label_open_ground(heights_world, reading)
        sizes: np.ndarray = np.bincount(labels.ravel())
        # Background, the open map and compartments no try joined are never picked.
        sizes[[0, open_label]] = 0
        sizes[np.unique(labels[unjoined])] = 0
        largest: int = int(np.argmax(sizes))
        if sizes[largest] < min_cells:
            break
        compartment: np.ndarray = labels == largest
        joined: tuple[np.ndarray, Ramp] | None = join_compartment(heights_world, compartment, labels == open_label,
                                                                  reading, wobble_world)
        if joined is None:
            unjoined |= compartment
            unjoined_hectares.append(float(sizes[largest]) * shaping.CELL ** 2 / SQUARE_WORLD_PER_HECTARE)
            continue
        heights_world = joined[0]
        ramps.append(joined[1])
    return ConnectedGround(heights_world, tuple(ramps),
                           (*unjoined_hectares, *measure_sealed_hectares(heights_world, reading, unjoined, min_cells)))


def measure_sealed_hectares(heights_world: np.ndarray, reading: OpenGroundReading, counted: np.ndarray,
                            min_cells: float) -> tuple[float, ...]:
    """The hectares of every compartment of at least min_cells still sealed and not in counted: what the
    MAX_CONNECTING_RAMPS cap left unjoined."""
    labels: np.ndarray
    open_label: int
    labels, open_label = label_open_ground(heights_world, reading)
    sizes: np.ndarray = np.bincount(labels.ravel())
    sizes[[0, open_label]] = 0
    sizes[np.unique(labels[counted])] = 0
    return tuple(float(size) * shaping.CELL ** 2 / SQUARE_WORLD_PER_HECTARE for size in sizes if size >= min_cells)


def build_surface(stacked_world: np.ndarray, share_region: np.ndarray, mesas: list[np.ndarray], profile: TierProfile,
                  surface: ReliefProfile, seed: int) -> np.ndarray:
    """Heaps and swells from the surface profile, scaled so their spread on the level surfaces is the profile's
    surface_rms_world: the surface profile's own amplitudes include the broad trend of the reference's levels, which
    at full strength tripled Mandalore's surface relief and washed out its cliffs."""
    relief_world: np.ndarray = relief_generator.generate_relief(np.ones(share_region.shape, dtype=bool), surface,
                                                                seed + SEED_SURFACE,
                                                                heap_region=share_region).heights_world
    mesa_mask: np.ndarray = np.logical_or.reduce(mesas) if mesas else np.zeros(share_region.shape, dtype=bool)
    level_surface: np.ndarray = measure_level_surface(stacked_world, share_region, profile.level_heights_world,
                                                      mesa_mask)[1]
    spread_world: float = float(relief_world[level_surface].std()) if level_surface.any() else 0.0
    # No level ground clear of the edges (a tiny polygon) or flat relief leaves nothing to scale; the tool's
    # surface_rms_world report then shows the generated surface at 0 against the profile.
    if spread_world < np.finfo(float).eps:
        return np.zeros(share_region.shape)
    # Mesa tops stay flat, as shipped mesas are (tier_profile counts a plateau as a mesa only when it is).
    on_mesa_ratio: np.ndarray = relief_raster.low_pass_relief(mesa_mask.astype(np.float64), MESA_TOP_FADE_WORLD)
    return relief_world * (profile.surface_rms_world / spread_world) * (1.0 - on_mesa_ratio)
