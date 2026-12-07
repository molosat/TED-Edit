"""Learned relief profiles (W13-relief): what a planet's rock heaps and open ground look like, in numbers.

Owns the outcrop definition every profile field hangs on, measuring a ReliefProfile from a heightfield, the per-family
default profiles, and the novelty check of generated relief against a reference. Shipped maps are measurement
sources only: nothing here returns reference heights for reuse. Synthesis lives in relief_generator; documents and
tools in tededit.agent.tools_relief.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tededit import shaping, slope_rule
from . import massif_shape, relief_raster, ridge_texture
from tededit.terrain_noise import low_pass_world

# Outcrops are read by their knobbly texture: heights minus a 120-unit low-pass, its magnitude averaged over 80
# units, at least 6 world units. Slope- or rise-based masks also caught smooth broad rises (Tatooine's crater ring).
OUTCROP_TEXTURE_SCALE_WORLD = 120.0
OUTCROP_TEXTURE_SMOOTH_WORLD = 80.0
OUTCROP_ROUGHNESS_WORLD = 6.0
OUTCROP_CLOSE_STEPS = 2
OUTCROP_MIN_CELLS = 4
# An outcrop's rise is its height above the 600-unit low-pass of its surroundings.
OUTCROP_LOCAL_SCALE_WORLD = 600.0
# Lumps on a heap are local peaks of the heights minus a 200-unit low-pass that stand at least 2 world units.
KNOB_HIGH_PASS_WORLD = 200.0
KNOB_MIN_RISE_WORLD = 2.0
# Open ground is everything this many steps clear of an outcrop.
OPEN_GROUND_CLEARANCE_STEPS = 4
TREND_SCALE_WORLD = 2400.0
# Ground under this slope is flat (the census and review "flat share").
FLAT_SLOPE_DEGREES = 3.0
# Rolling ground: billow and swell flanks. These edges are also the census "rolling" slope band
# (reference.SLOPE_BAND_EDGES_DEGREES is built from them) and the census steep share's lower edge.
ROLLING_SLOPE_MIN_DEGREES = 10.0
ROLLING_SLOPE_MAX_DEGREES = 25.0
SQUARE_WORLD_PER_HECTARE = 10_000.0
# A cell is a unit square, not a point: its own variance keeps a one-cell-wide blob from reading infinitely thin.
CELL_SELF_VARIANCE = 1.0 / 12.0
ELONGATION_MIN_CELLS = 3
# A blob's rise below one world unit is noise; it is clamped there before taking logarithms.
MIN_BLOB_RISE_WORLD = 1.0
# Novelty: session windows of this size are correlated with the whole reference, in all eight square symmetries,
# after removing the 900-unit low-pass so a shared broad tilt does not count.
NOVELTY_WINDOW_WORLD = 1200.0
NOVELTY_WINDOW_COUNT_PER_SIDE = 3
NOVELTY_DETREND_SCALE_WORLD = 900.0
# Above this the result warns: copied terrain reads 0.95+, while heap terrain sits at 0.55-0.8 against any heap map
# (a 1200-unit window of heap chains correlates with some heap chain), so it is a warning, not a refusal.
NOVELTY_MAX_CORRELATION = 0.8
DIHEDRAL_TRANSFORM_COUNT = 8
QUARTER_TURNS = 4
CORRELATION_EPSILON = 1e-12
RISE_P50_PERCENT = 50.0
RISE_P90_PERCENT = 90.0
# Band spectrum: the RMS of successive low-pass differences at these scales splits relief into fine
# texture (under 150), lumps (150-600) and massif bodies (600-2400); above 2400 is the trend.
FINE_BAND_SCALE_WORLD = 150.0
LUMP_BAND_SCALE_WORLD = 600.0
MASSIF_BAND_SCALE_WORLD = TREND_SCALE_WORLD
# Massifs are outcrops joined across the gaps between their lumps: the outcrop mask low-passed at this scale and cut
# at half. a review 600 erased all but one to five blobs on every shipped map; 150 keeps Endor at 11 and Felucia at 11.
MASSIF_JOIN_SCALE_WORLD = 150.0
MASSIF_JOIN_LEVEL_RATIO = 0.5
# A joined blob under one hectare is a lone lump, not a massif.
MASSIF_MIN_HECTARES = 1.0
SQUARE_WORLD_PER_KM2 = 1_000_000.0
MASSIF_AREA_HIGH_PERCENT = 90.0
# A massif's flank ends where its body (height over the 2400-unit trend) first reaches this share of the body rise.
FLANK_TOP_RATIO = 0.5
# Valley floors: open ground whose 600-unit low-pass lies under the region median of that low-pass.
VALLEY_FLOOR_SCALE_WORLD = LUMP_BAND_SCALE_WORLD
# Valley medial cells are open cells at least this far from a massif that are local maxima of that distance along a
# row or a column; twice the distance there is the corridor width.
CORRIDOR_MIN_CLEARANCE_CELLS = 2.0
# Evenness: massif share of the inner third of the region (distance from the centre in half-extents) over the outer
# third, as census.measure_relief_evenness_ratio reads heaps; a region without massifs in its outer third reads even.
EVENNESS_INNER_MAX_RADIUS_RATIO = 1 / 3
EVENNESS_OUTER_MIN_RADIUS_RATIO = 2 / 3
EVEN_RATIO = 1.0
# Corner quarters: cells past half the half-extent from the centre on both axes, a quarter of the region's box. The
# rings above give them no weight of their own, so a layout can meet the evenness with empty corners (a review gap
# 5: Endor's corner heap share 0.528 against 0.319 overall; an earlier run 0.185).
CORNER_MIN_RADIUS_RATIO = 0.5
# Recover the broad ground under rock from neighbouring open cells at the same 600-world-unit scale
# used to separate lumps from massif bodies. The normalized convolution does not treat rock as zero height.
GROUND_INTERPOLATION_SCALE_WORLD = LUMP_BAND_SCALE_WORLD
# Measured on unit Catmull-Rom noise: its height RMS / gradient RMS is 0.42 lattice spacings.
LATTICE_CORRELATION_LENGTH_RATIO = 0.42
# Open ground within this height of the floor datum stands on the floor; further over it is a terrace, further under
# it a basin. About one shipped pond depth (Endor 20.2): a River's or pond's table may stand that far under the floor.
FLOOR_LEVEL_TOLERANCE_WORLD = 20.0


@dataclass(frozen=True)
class ReliefProfile:
    """Measured by measure_relief_profile; the generator reads the first fifteen fields and the massif, spectrum and
    corridor fields (R5a), the rest are for reports.

    The band fields describe every cell beyond the playable edge of a reference without a census frame, read with the
    census slope; they are None for a framed reference, whose band is frame_map's.
    """
    outcrop_area_share: float            # outcrop cells over measured cells
    heap_width_world: float              # area-weighted mean over blobs of twice the deepest inset: heap thickness
    heap_area_world2: float              # sum(area^2) / sum(area) over blobs: the typical big heap
    blobs_per_hectare: float
    blob_radius_log_sd: float            # std of ln(equivalent radius) over blobs
    knob_spacing_world: float            # sqrt(outcrop area per lump peak): the lump size
    outcrop_rise_p90_world: float        # 90th percentile of the rise over outcrop cells: how tall heaps stand
    blob_rise_log_sd: float              # std of ln(highest rise per blob): how much heaps differ in height
    trend_rms_world: float               # std of the 2400-unit low-pass
    open_slope_mean_degrees: float       # mean slope of open ground (clear of outcrops)
    blob_elongation_mean: float          # mean sqrt of a blob's major over minor cell variance
    playable_rolling_share: float        # share of the region on rolling slopes, heaps included
    open_rolling_slope_mean_degrees: float  # mean slope of the rolling open ground: how steep the flanks stand
    open_rolling_share: float            # share of open ground on rolling slopes: rolling ground where high enough
    band_mean_slope_degrees: float | None   # how strongly the band beyond the playable edge rolls
    outcrop_rise_p50_world: float
    flat_share: float
    open_flat_share: float
    band_rolling_share: float | None
    band_flat_share: float | None
    fine_band_rms_world: float           # RMS of the heights minus their 150 low-pass: grain
    lump_band_rms_world: float           # RMS of the 150 minus the 600 low-pass: lumps on the massifs
    massif_band_rms_world: float         # RMS of the 600 minus the 2400 low-pass: massif bodies and valleys
    massifs_per_km2: float
    massif_area_p50_hectares: float
    massif_area_p90_hectares: float
    massif_elongation_p50: float
    massif_body_rise_world: float        # 90th percentile over massif cells of the height over the 2400 trend
    massif_flank_width_world: float      # inset from a massif's edge to where its body reaches half the body rise
    massif_evenness_ratio: float         # massif share of the inner third over the outer third
    corridor_width_p50_world: float      # median width of the open ground between massifs, on its medial line
    valley_floor_share: float            # open ground below the median 600 low-pass: where routes run
    floor_height_world: float            # median height of the flat open ground: the datum the floor sits at
    massif_area_share: float = 0.0     # joined rock cores; distinct from the rough outcrop support
    rock_fine_rms_world: float = 0.0    # fine-band spread on rock cells, excluding open-ground energy
    ground_rms_world: float = 0.0        # broad rises and basins, measured with rock removed
    ground_scale_world: float = 0.0      # lattice spacing inferred from their height / gradient RMS
    # Open ground more than FLOOR_LEVEL_TOLERANCE_WORLD over / under the floor datum: terraces and basins
    # (Endor 0.268 and 0.006: one floor with terraces over it).
    ground_over_floor_share: float = 0.0
    ground_under_floor_share: float = 0.0
    massif_corner_ratio: float = EVEN_RATIO  # massif share of the corner quarters over that of the whole region
    # Massif shapes: 0 for a family default, which then draws straight massifs.
    massif_net_bend_degrees: float = 0.0     # net spine bend averaged over the massifs by area
    massif_slenderness_p50: float = 0.0      # median spine length over mean width
    massif_slenderness_area_weighted: float = 0.0  # its geometric mean over the massifs by area: what arcs are drawn at
    massif_solidity_p50: float = 1.0         # median area over convex hull area (report only)
    massif_enclosed_open_share: float = 0.0  # open ground held in a basin or bay by massifs (report only)
    # Ridge texture on the Steep bodies: 0 for a family default. A bent
    # reference's chains spread their link widths by ridge_width_cv and their massif peaks by massif_peak_log_sd;
    # the rest are for reports.
    ridge_perimeter_ratio: float = 0.0
    ridge_spurs_per_km: float = 0.0
    ridge_bays_per_km: float = 0.0
    ridge_thin_share: float = 0.0
    ridge_width_cv: float = 0.0
    ridge_crest_cv: float = 0.0
    massif_peak_log_sd: float = 0.0
    # Share of the massifs that reach a base's approach ring, as separators or backing (agent.tools_relief measures it
    # from the reference's Team markers): of the learned massifs, the share base-seated heaps stand in for. 1 for a
    # family default, whose seated heaps all take learned massifs' places.
    base_massif_share: float = 1.0
    # Fine relief (agent.tools_shelves.measure_reference_shelf_free_fine_relief_rms_world) on the ground shelves stand
    # on, the reference's own shelves' ground left out: what its open ground reads before shelves (Tatooine about
    # 2.7), the ceiling the relief keeps under for place_rock_shelves. 0 for a family default, which has no shelf room.
    shelf_free_fine_relief_rms_world: float = 0.0

    @property
    def has_measured_rock(self) -> bool:
        """Rock roughness and massif rise were measured, so lumps use the bounded-carrier solve."""
        return self.rock_fine_rms_world > 0.0 and self.massif_body_rise_world > 0.0


# Medians of the shipped land skirmish maps per family, measured with this module's definitions (W13 design pass:
# arid = Tatooine, Saleucami, Hoth; temperate = Endor, Yavin, Dagobah). The temperate median also serves every planet
# without a profile of its own. The band fields are medians of the unframed maps only (W15: arid Tatooine and
# Saleucami, temperate Yavin and Dagobah; Hoth and Endor are framed).
# The spectrum, massif and corridor fields (R5a) are medians of all three maps per family.
# The floor height (D6) too: arid Tatooine 75.0, Saleucami 300.0, Hoth 19.4; temperate Endor 2.5, Yavin 30.0,
# Dagobah 8.6. The massif corner ratio too: arid Tatooine 0.778, Saleucami 0.239, Hoth 1.503;
# temperate Endor 1.692, Yavin 0.0, Dagobah 1.273.
FAMILY_RELIEF_PROFILES: dict[str, ReliefProfile] = {
    "arid": ReliefProfile(
        outcrop_area_share=0.2649, heap_width_world=455.93, heap_area_world2=554961.0, blobs_per_hectare=0.011446,
        blob_radius_log_sd=0.6622, knob_spacing_world=157.99, outcrop_rise_p90_world=47.73, blob_rise_log_sd=1.1823,
        trend_rms_world=5.359, open_slope_mean_degrees=3.602, blob_elongation_mean=2.530, outcrop_rise_p50_world=10.27,
        flat_share=0.4700, open_flat_share=0.6578, open_rolling_share=0.1168,
        open_rolling_slope_mean_degrees=14.122, playable_rolling_share=0.1996, band_mean_slope_degrees=14.6,
        band_rolling_share=0.46, band_flat_share=0.16,
        fine_band_rms_world=9.50, lump_band_rms_world=17.45, massif_band_rms_world=18.18, massifs_per_km2=0.913,
        massif_area_p50_hectares=18.68, massif_area_p90_hectares=48.82, massif_elongation_p50=1.791,
        massif_body_rise_world=57.57, massif_flank_width_world=200.0, massif_evenness_ratio=2.457,
        corridor_width_p50_world=280.0, valley_floor_share=0.4174, floor_height_world=75.0,
        massif_corner_ratio=0.778),
    "temperate": ReliefProfile(
        outcrop_area_share=0.2730, heap_width_world=334.60, heap_area_world2=408402.0, blobs_per_hectare=0.021542,
        blob_radius_log_sd=0.8633, knob_spacing_world=162.84, outcrop_rise_p90_world=38.88, blob_rise_log_sd=1.2525,
        trend_rms_world=11.996, open_slope_mean_degrees=3.180, blob_elongation_mean=2.079, outcrop_rise_p50_world=9.87,
        flat_share=0.5735, open_flat_share=0.6644, open_rolling_share=0.0926,
        open_rolling_slope_mean_degrees=13.822, playable_rolling_share=0.1690, band_mean_slope_degrees=6.2,
        band_rolling_share=0.16, band_flat_share=0.58,
        fine_band_rms_world=8.23, lump_band_rms_world=10.35, massif_band_rms_world=17.43, massifs_per_km2=0.546,
        massif_area_p50_hectares=11.56, massif_area_p90_hectares=47.48, massif_elongation_p50=1.811,
        massif_body_rise_world=49.75, massif_flank_width_world=180.0, massif_evenness_ratio=0.866,
        corridor_width_p50_world=400.0, valley_floor_share=0.4465, floor_height_world=8.6,
        massif_corner_ratio=1.273),
}
DEFAULT_RELIEF_PROFILE: ReliefProfile = FAMILY_RELIEF_PROFILES["temperate"]


def is_rolling_slope(slopes_degrees: np.ndarray) -> np.ndarray:
    return (slopes_degrees >= ROLLING_SLOPE_MIN_DEGREES) & (slopes_degrees < ROLLING_SLOPE_MAX_DEGREES)


def find_outcrops(heights_world: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Cells of region that read as rock heaps: rough at the 120-unit scale, small hollows inside a heap filled."""
    texture_world: np.ndarray = heights_world - relief_raster.low_pass_relief(heights_world,
                                                                              OUTCROP_TEXTURE_SCALE_WORLD)
    roughness_world: np.ndarray = relief_raster.low_pass_relief(np.abs(texture_world), OUTCROP_TEXTURE_SMOOTH_WORLD)
    rough: np.ndarray = roughness_world >= OUTCROP_ROUGHNESS_WORLD
    closed: np.ndarray = relief_raster.shrink_mask(relief_raster.grow_mask(rough, OUTCROP_CLOSE_STEPS),
                                                   OUTCROP_CLOSE_STEPS)
    # Fill only hollows within the closing reach of a rough cell; anything farther is open ground.
    filled: np.ndarray = relief_raster.fill_holes(closed) & relief_raster.grow_mask(rough, OUTCROP_CLOSE_STEPS)
    return relief_raster.drop_small_components((closed | filled) & region, OUTCROP_MIN_CELLS)


def _measure_elongation(cells: np.ndarray) -> float:
    if len(cells) < ELONGATION_MIN_CELLS:
        return 1.0
    eigenvalues: np.ndarray = np.linalg.eigvalsh(np.cov(cells.T.astype(np.float64))
                                                 + np.eye(2) * CELL_SELF_VARIANCE)
    return float(math.sqrt(eigenvalues[1] / eigenvalues[0]))


@dataclass(frozen=True)
class _BlobStatistics:
    areas_world2: np.ndarray
    widths_world: np.ndarray
    rises_world: np.ndarray
    elongations: np.ndarray


def _measure_blobs(outcrops: np.ndarray, rise_world: np.ndarray) -> _BlobStatistics:
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(outcrops)
    inset_cells: np.ndarray = relief_raster.measure_distance_cells(~outcrops)
    flat_labels: np.ndarray = labels.ravel()
    areas_world2: np.ndarray = np.bincount(flat_labels, minlength=count + 1)[1:] * shaping.CELL ** 2
    widths_world: np.ndarray = np.zeros(count)
    rises_world: np.ndarray = np.full(count, -np.inf)
    np.maximum.at(widths_world, flat_labels[flat_labels > 0] - 1,
                  2.0 * inset_cells.ravel()[flat_labels > 0] * shaping.CELL)
    np.maximum.at(rises_world, flat_labels[flat_labels > 0] - 1, rise_world.ravel()[flat_labels > 0])
    elongations: np.ndarray = np.array([_measure_elongation(np.argwhere(labels == blob))
                                        for blob in range(1, count + 1)])
    return _BlobStatistics(areas_world2, widths_world, np.maximum(rises_world, MIN_BLOB_RISE_WORLD), elongations)


@dataclass(frozen=True)
class BandSpectrum:
    """RMS over a region of the successive low-pass differences at FINE, LUMP and MASSIF_BAND_SCALE_WORLD."""
    fine_rms_world: float
    lump_rms_world: float
    massif_rms_world: float


def measure_band_spectrum(heights_world: np.ndarray, region: np.ndarray) -> BandSpectrum:
    fine_pass: np.ndarray = relief_raster.low_pass_relief(heights_world, FINE_BAND_SCALE_WORLD)
    lump_pass: np.ndarray = relief_raster.low_pass_relief(heights_world, LUMP_BAND_SCALE_WORLD)
    massif_pass: np.ndarray = relief_raster.low_pass_relief(heights_world, MASSIF_BAND_SCALE_WORLD)
    return BandSpectrum(float((heights_world - fine_pass)[region].std()), float((fine_pass - lump_pass)[region].std()),
                        float((lump_pass - massif_pass)[region].std()))


def find_massifs(heights_world: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Cells of region in a massif: outcrops joined over the gaps between their lumps, at least MASSIF_MIN_HECTARES."""
    outcrops: np.ndarray = find_outcrops(heights_world, region)
    joined: np.ndarray = (relief_raster.low_pass_relief(outcrops.astype(np.float64), MASSIF_JOIN_SCALE_WORLD)
                          >= MASSIF_JOIN_LEVEL_RATIO) & region
    min_cells: int = math.ceil(MASSIF_MIN_HECTARES * SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2)
    return relief_raster.drop_small_components(joined, min_cells)


def measure_corridor_width_p50_world(massifs: np.ndarray, region: np.ndarray) -> float:
    """Median width of the open ground of region between massifs, read on its medial cells; 0 without any."""
    open_ground: np.ndarray = region & ~massifs
    clearance_cells: np.ndarray = relief_raster.measure_distance_cells(~open_ground)
    padded: np.ndarray = np.pad(clearance_cells, 1, mode="edge")
    is_row_crest: np.ndarray = (clearance_cells >= padded[:-2, 1:-1]) & (clearance_cells >= padded[2:, 1:-1])
    is_col_crest: np.ndarray = (clearance_cells >= padded[1:-1, :-2]) & (clearance_cells >= padded[1:-1, 2:])
    medial: np.ndarray = (open_ground & (is_row_crest | is_col_crest)
                          & (clearance_cells >= CORRIDOR_MIN_CLEARANCE_CELLS))
    if not medial.any():
        return 0.0
    return float(np.median(clearance_cells[medial])) * 2.0 * shaping.CELL


def _measure_axis_radius_ratios(region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per cell, the row and column distance from the centre of region's box in half-extents (1 on the box edge)."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(region)
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    grid_rows, grid_cols = np.indices(region.shape)
    # A one-cell-thin region still has a half-extent of one cell, so nothing divides by zero.
    half_rows: float = max((rows.max() - rows.min()) / 2.0, 1.0)
    half_cols: float = max((cols.max() - cols.min()) / 2.0, 1.0)
    return (np.abs(grid_rows - (rows.min() + rows.max()) / 2.0) / half_rows,
            np.abs(grid_cols - (cols.min() + cols.max()) / 2.0) / half_cols)


def measure_centre_radius_ratio(region: np.ndarray) -> np.ndarray:
    """Per cell, the distance from the centre of region's box in half-extents along each axis (1 on the box edge)."""
    return np.maximum(*_measure_axis_radius_ratios(region))


def measure_evenness_ratio(mask: np.ndarray, region: np.ndarray) -> float:
    """Share of mask in the inner third of region's box over that in its outer third (EVEN_RATIO without any there)."""
    radius_ratio: np.ndarray = measure_centre_radius_ratio(region)
    outer_share: float = float(mask[region & (radius_ratio >= EVENNESS_OUTER_MIN_RADIUS_RATIO)].mean())
    if outer_share == 0.0:
        return EVEN_RATIO
    return float(mask[region & (radius_ratio < EVENNESS_INNER_MAX_RADIUS_RATIO)].mean()) / outer_share


def find_corner_quarters(region: np.ndarray) -> np.ndarray:
    """Cells of region past CORNER_MIN_RADIUS_RATIO of its box's half-extent from the centre along both axes."""
    row_ratio: np.ndarray
    col_ratio: np.ndarray
    row_ratio, col_ratio = _measure_axis_radius_ratios(region)
    return region & (row_ratio > CORNER_MIN_RADIUS_RATIO) & (col_ratio > CORNER_MIN_RADIUS_RATIO)


def measure_corner_ratio(mask: np.ndarray, region: np.ndarray) -> float:
    """Share of mask in region's corner quarters over its share of all of region (EVEN_RATIO without any mask)."""
    overall_share: float = float(mask[region].mean())
    if overall_share == 0.0:
        return EVEN_RATIO
    return float(mask[find_corner_quarters(region)].mean()) / overall_share


def _measure_flank_width_world(body_world: np.ndarray, massifs: np.ndarray, body_rise_world: float) -> float:
    """The smallest inset from the massif edges at which the median body reaches FLANK_TOP_RATIO of the body rise."""
    inset_cells: np.ndarray = np.rint(relief_raster.measure_distance_cells(~massifs)[massifs]).astype(int)
    bodies_world: np.ndarray = body_world[massifs]
    for inset in range(1, int(inset_cells.max()) + 1):
        at_inset: np.ndarray = bodies_world[inset_cells == inset]
        if at_inset.size and np.median(at_inset) >= FLANK_TOP_RATIO * body_rise_world:
            return inset * shaping.CELL
    return float(inset_cells.max()) * shaping.CELL


@dataclass(frozen=True)
class MassifInventory:
    """The massifs of a heightfield over a region (find_massifs) and the valleys between them."""
    mask: np.ndarray
    areas_hectares: np.ndarray           # one per massif
    elongations: np.ndarray              # one per massif
    region_km2: float
    body_rise_world: float
    flank_width_world: float
    evenness_ratio: float
    corridor_width_p50_world: float
    valley_floor_share: float
    corner_ratio: float
    shapes: massif_shape.MassifShapes    # spine, bend and solidity per massif
    enclosed_open_share: float

    @property
    def count(self) -> int:
        return len(self.areas_hectares)


def measure_massif_inventory(heights_world: np.ndarray, region: np.ndarray) -> MassifInventory:
    massifs: np.ndarray = find_massifs(heights_world, region)
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(massifs)
    areas_hectares: np.ndarray = (np.bincount(labels.ravel(), minlength=count + 1)[1:] * shaping.CELL ** 2
                                  / SQUARE_WORLD_PER_HECTARE)
    elongations: np.ndarray = np.array([_measure_elongation(np.argwhere(labels == massif))
                                        for massif in range(1, count + 1)])
    body_world: np.ndarray = heights_world - relief_raster.low_pass_relief(heights_world, TREND_SCALE_WORLD)
    body_rise_world: float = float(np.percentile(body_world[massifs], RISE_P90_PERCENT)) if count else 0.0
    valley_pass: np.ndarray = relief_raster.low_pass_relief(heights_world, VALLEY_FLOOR_SCALE_WORLD)
    valley_floor: np.ndarray = region & ~massifs & (valley_pass < np.median(valley_pass[region]))
    return MassifInventory(
        massifs, areas_hectares, elongations, float(region.sum()) * shaping.CELL ** 2 / SQUARE_WORLD_PER_KM2,
        body_rise_world, _measure_flank_width_world(body_world, massifs, body_rise_world) if count else 0.0,
        measure_evenness_ratio(massifs, region), measure_corridor_width_p50_world(massifs, region),
        float(valley_floor[region].mean()), measure_corner_ratio(massifs, region),
        massif_shape.measure_massif_shapes(massifs), massif_shape.measure_enclosed_open_share(massifs, region))


def measure_relief_profile(heights_world: np.ndarray, region: np.ndarray,
                           band: np.ndarray | None = None) -> ReliefProfile:
    """The profile of heights_world over region (the playable area minus built ground); band is every cell beyond the
    playable edge when the reference has no frame, else None."""
    outcrops: np.ndarray = find_outcrops(heights_world, region)
    if not outcrops.any():
        raise ValueError("The reference has no rough outcrops to learn heaps from")
    rise_world: np.ndarray = heights_world - relief_raster.low_pass_relief(heights_world, OUTCROP_LOCAL_SCALE_WORLD)
    blobs: _BlobStatistics = _measure_blobs(outcrops, rise_world)
    knob_world: np.ndarray = heights_world - relief_raster.low_pass_relief(heights_world, KNOB_HIGH_PASS_WORLD)
    knob_peaks: np.ndarray = relief_raster.find_local_maxima(knob_world) & outcrops & (knob_world > KNOB_MIN_RISE_WORLD)
    slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    open_ground: np.ndarray = region & ~relief_raster.grow_mask(outcrops, OPEN_GROUND_CLEARANCE_STEPS)
    radii_log: np.ndarray = np.log(np.sqrt(blobs.areas_world2 / math.pi))
    rolling: np.ndarray = is_rolling_slope(slopes_degrees)
    open_rolling: np.ndarray = open_ground & rolling
    region_hectares: float = float(region.sum()) * shaping.CELL ** 2 / SQUARE_WORLD_PER_HECTARE
    has_band: bool = band is not None and bool(band.any())
    band_slopes_degrees: np.ndarray = slope_rule.slope_plane_world(heights_world)[band] if has_band else np.zeros(0)
    spectrum: BandSpectrum = measure_band_spectrum(heights_world, region)
    massifs: MassifInventory = measure_massif_inventory(heights_world, region)
    has_massifs: bool = massifs.count > 0
    ground_rms_world: float
    ground_scale_world: float
    ground_rms_world, ground_scale_world = measure_broad_ground(heights_world, region, outcrops)
    floor_height_world: float = measure_floor_height_world(heights_world, region, outcrops)
    ground_over_floor_share: float
    ground_under_floor_share: float
    ground_over_floor_share, ground_under_floor_share = measure_floor_level_shares(heights_world, region, outcrops,
                                                                                    floor_height_world)
    ridges: ridge_texture.RidgeTexture = ridge_texture.measure_ridge_texture(heights_world, region, massifs.mask,
                                                                             floor_height_world)
    return ReliefProfile(
        outcrop_area_share=float(outcrops[region].mean()),
        heap_width_world=float(np.dot(blobs.widths_world, blobs.areas_world2) / blobs.areas_world2.sum()),
        heap_area_world2=float(np.dot(blobs.areas_world2, blobs.areas_world2) / blobs.areas_world2.sum()),
        blobs_per_hectare=len(blobs.areas_world2) / region_hectares,
        blob_radius_log_sd=float(radii_log.std()),
        knob_spacing_world=math.sqrt(outcrops.sum() / max(int(knob_peaks.sum()), 1)) * shaping.CELL,
        outcrop_rise_p90_world=float(np.percentile(rise_world[outcrops], RISE_P90_PERCENT)),
        blob_rise_log_sd=float(np.log(blobs.rises_world).std()),
        trend_rms_world=float(relief_raster.low_pass_relief(heights_world, TREND_SCALE_WORLD)[region].std()),
        # A reference whose heaps fill the whole region leaves no open ground; its open slope is then flat.
        open_slope_mean_degrees=float(slopes_degrees[open_ground].mean()) if open_ground.any() else 0.0,
        blob_elongation_mean=float(blobs.elongations.mean()),
        outcrop_rise_p50_world=float(np.percentile(rise_world[outcrops], RISE_P50_PERCENT)),
        flat_share=float(np.mean(slopes_degrees[region] < FLAT_SLOPE_DEGREES)),
        open_flat_share=float(np.mean(slopes_degrees[open_ground] < FLAT_SLOPE_DEGREES)) if open_ground.any() else 1.0,
        open_rolling_share=float(open_rolling.sum() / open_ground.sum()) if open_ground.any() else 0.0,
        # Without rolling open ground the flank slope is unused (no flanks are drawn); the band's lower edge stands in.
        open_rolling_slope_mean_degrees=(float(slopes_degrees[open_rolling].mean()) if open_rolling.any()
                                         else ROLLING_SLOPE_MIN_DEGREES),
        playable_rolling_share=float(rolling[region].mean()),
        band_mean_slope_degrees=float(band_slopes_degrees.mean()) if has_band else None,
        band_rolling_share=float(is_rolling_slope(band_slopes_degrees).mean()) if has_band else None,
        band_flat_share=float(np.mean(band_slopes_degrees < FLAT_SLOPE_DEGREES)) if has_band else None,
        fine_band_rms_world=spectrum.fine_rms_world, lump_band_rms_world=spectrum.lump_rms_world,
        massif_band_rms_world=spectrum.massif_rms_world,
        massifs_per_km2=massifs.count / massifs.region_km2,
        # Outcrops too small to join into any massif leave the massif fields at zero: the generator then draws none.
        massif_area_p50_hectares=float(np.median(massifs.areas_hectares)) if has_massifs else 0.0,
        massif_area_p90_hectares=(float(np.percentile(massifs.areas_hectares, MASSIF_AREA_HIGH_PERCENT))
                                  if has_massifs else 0.0),
        massif_elongation_p50=float(np.median(massifs.elongations)) if has_massifs else 1.0,
        massif_body_rise_world=massifs.body_rise_world, massif_flank_width_world=massifs.flank_width_world,
        massif_evenness_ratio=massifs.evenness_ratio, corridor_width_p50_world=massifs.corridor_width_p50_world,
        massif_corner_ratio=massifs.corner_ratio,
        valley_floor_share=massifs.valley_floor_share,
        floor_height_world=floor_height_world,
        ground_rms_world=ground_rms_world, ground_scale_world=ground_scale_world,
        ground_over_floor_share=ground_over_floor_share, ground_under_floor_share=ground_under_floor_share,
        massif_area_share=float(massifs.mask[region].mean()),
        massif_net_bend_degrees=massifs.shapes.measure_area_weighted_bend_degrees(),
        massif_slenderness_p50=float(np.median(massifs.shapes.slendernesses)) if has_massifs else 0.0,
        massif_slenderness_area_weighted=massifs.shapes.measure_area_weighted_slenderness(),
        massif_solidity_p50=float(np.median(massifs.shapes.solidities)) if has_massifs else 1.0,
        massif_enclosed_open_share=massifs.enclosed_open_share,
        ridge_perimeter_ratio=ridges.perimeter_ratio, ridge_spurs_per_km=ridges.spurs_per_km,
        ridge_bays_per_km=ridges.bays_per_km, ridge_thin_share=ridges.thin_share, ridge_width_cv=ridges.width_cv,
        ridge_crest_cv=ridges.crest_cv, massif_peak_log_sd=ridges.massif_peak_log_sd,
        rock_fine_rms_world=float((heights_world - relief_raster.low_pass_relief(
            heights_world, FINE_BAND_SCALE_WORLD))[outcrops].std()))


def measure_broad_ground(heights_world: np.ndarray, region: np.ndarray,
                         outcrops: np.ndarray) -> tuple[float, float]:
    """Height spread and spatial scale of the ground supporting the rock, without reference coordinates.

    The old 2400-unit trend discarded broad basins and raised floors along with massif energy. Reading only
    open cells before smoothing separates those features from the rock that will be generated independently.
    """
    open_ground: np.ndarray = region & ~relief_raster.grow_mask(outcrops, OPEN_GROUND_CLEARANCE_STEPS)
    if not open_ground.any():
        return 0.0, 0.0
    weight: np.ndarray = relief_raster.low_pass_relief(open_ground.astype(float), GROUND_INTERPOLATION_SCALE_WORLD)
    ground: np.ndarray = relief_raster.low_pass_relief(
        np.where(open_ground, heights_world, 0.0), GROUND_INTERPOLATION_SCALE_WORLD)
    ground /= np.maximum(weight, relief_raster.NORMALIZE_EPSILON)
    measured: np.ndarray = region & (weight > relief_raster.NORMALIZE_EPSILON)
    gradient_rows: np.ndarray
    gradient_cols: np.ndarray
    gradient_rows, gradient_cols = np.gradient(ground, shaping.CELL)
    gradient_rms: float = float(np.sqrt(np.mean((gradient_rows ** 2 + gradient_cols ** 2)[measured])))
    height_rms_world: float = float(ground[measured].std())
    if gradient_rms <= relief_raster.NORMALIZE_EPSILON:
        return 0.0, 0.0
    scale_world: float = height_rms_world / gradient_rms / LATTICE_CORRELATION_LENGTH_RATIO
    return float(heights_world[open_ground].std()), scale_world


def measure_floor_height_world(heights_world: np.ndarray, region: np.ndarray,
                               outcrops: np.ndarray | None = None) -> float:
    """Median height of region's flat open ground (under FLAT_SLOPE_DEGREES, clear of outcrops); the region's median
    when none is both. outcrops defaults to find_outcrops of the heights."""
    found_outcrops: np.ndarray = find_outcrops(heights_world, region) if outcrops is None else outcrops
    open_ground: np.ndarray = region & ~relief_raster.grow_mask(found_outcrops, OPEN_GROUND_CLEARANCE_STEPS)
    flat_open: np.ndarray = open_ground & (relief_raster.measure_slope_degrees(heights_world) < FLAT_SLOPE_DEGREES)
    floor: np.ndarray = flat_open if flat_open.any() else region
    return float(np.median(heights_world[floor]))


def measure_floor_level_shares(heights_world: np.ndarray, region: np.ndarray, outcrops: np.ndarray,
                               floor_height_world: float) -> tuple[float, float]:
    """The shares of region's open ground standing more than FLOOR_LEVEL_TOLERANCE_WORLD over and under
    floor_height_world (terraces, basins); both 0 without open ground."""
    open_ground: np.ndarray = region & ~relief_raster.grow_mask(outcrops, OPEN_GROUND_CLEARANCE_STEPS)
    if not open_ground.any():
        return 0.0, 0.0
    open_heights_world: np.ndarray = heights_world[open_ground]
    over_share: float = float(np.mean(open_heights_world > floor_height_world + FLOOR_LEVEL_TOLERANCE_WORLD))
    under_share: float = float(np.mean(open_heights_world < floor_height_world - FLOOR_LEVEL_TOLERANCE_WORLD))
    return over_share, under_share


def _normalized_correlation(image: np.ndarray, template: np.ndarray) -> float:
    """Highest normalised cross-correlation of template over every full placement in image (FFT)."""
    window_rows, window_cols = template.shape
    centred: np.ndarray = template - template.mean()
    norm: float = float(np.sqrt(np.sum(np.square(centred))))
    if norm <= 0.0:
        return 0.0
    padded_shape: tuple[int, int] = (image.shape[0] + window_rows, image.shape[1] + window_cols)
    product: np.ndarray = np.fft.irfft2(np.fft.rfft2(image, padded_shape)
                                        * np.conj(np.fft.rfft2(centred, padded_shape)), padded_shape)
    valid_rows: int = image.shape[0] - window_rows + 1
    valid_cols: int = image.shape[1] - window_cols + 1
    numerator: np.ndarray = product[:valid_rows, :valid_cols]
    sums: np.ndarray = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    squares: np.ndarray = np.pad(np.square(image), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def window_sum(table: np.ndarray) -> np.ndarray:
        return (table[window_rows:window_rows + valid_rows, window_cols:window_cols + valid_cols]
                - table[:valid_rows, window_cols:window_cols + valid_cols]
                - table[window_rows:window_rows + valid_rows, :valid_cols] + table[:valid_rows, :valid_cols])

    count: int = window_rows * window_cols
    variance_sum: np.ndarray = window_sum(squares) - np.square(window_sum(sums)) / count
    denominator: np.ndarray = np.sqrt(np.maximum(variance_sum, CORRELATION_EPSILON)) * norm
    return float(np.max(numerator / denominator))


def measure_max_reference_correlation(session_world: np.ndarray, session_region: np.ndarray,
                                      reference_world: np.ndarray, reference_region: np.ndarray,
                                      window_world: float = NOVELTY_WINDOW_WORLD) -> float:
    """Highest normalised cross-correlation of any sampled session window (window_world square) with any reference
    window, any symmetry."""
    session_detail: np.ndarray = session_world - low_pass_world(session_world, NOVELTY_DETREND_SCALE_WORLD)
    reference_detail: np.ndarray = reference_world - low_pass_world(reference_world, NOVELTY_DETREND_SCALE_WORLD)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(reference_region)
    reference_box: np.ndarray = reference_detail[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    rows, cols = np.nonzero(session_region)
    # A small map or reference gets windows as large as both boxes allow.
    window_cells: int = min(round(window_world / shaping.CELL), *reference_box.shape,
                            int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1))
    starts_row: np.ndarray = np.linspace(rows.min(), rows.max() + 1 - window_cells, NOVELTY_WINDOW_COUNT_PER_SIDE)
    starts_col: np.ndarray = np.linspace(cols.min(), cols.max() + 1 - window_cells, NOVELTY_WINDOW_COUNT_PER_SIDE)
    best: float = 0.0
    for start_row in starts_row.astype(int):
        for start_col in starts_col.astype(int):
            window: np.ndarray = session_detail[start_row:start_row + window_cells, start_col:start_col + window_cells]
            for transform in range(DIHEDRAL_TRANSFORM_COUNT):
                turned: np.ndarray = np.rot90(window, transform % QUARTER_TURNS)
                template: np.ndarray = turned[:, ::-1] if transform >= QUARTER_TURNS else turned
                best = max(best, _normalized_correlation(reference_box, template))
    return best
