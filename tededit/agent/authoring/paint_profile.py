"""Learned paint profiles (layered map method, layer 5): what a map's ground paint is made of, in numbers.

Owns slot luminance, the carrier role of each texture (base, trail, rock, patch, shore, pavement), which carriers hold
the map's texture edge contrast (by repainting each carrier to the base and measuring what is lost), patch sizes,
slope bands, border shares by distance from the play edge, the edge seam ratio, edge raggedness, the round-patch
(hand disc) count, and where each second ground sits relative to its context (heaps, routes, water, slope, local
height), which way a slot's sloped ground faces and how well cliff paint agrees with it. Shipped maps are measurement sources only: nothing
here returns reference paint for reuse. Callers pass the masks (playable area, trail web, water) that the agent
census owns; whole-layer composition lives in tededit.agent.tools_paint_reference. Shared paint-only noise draws
live here so mottle and reference patches use the same generator without changing relief.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import PurePath

import numpy as np

from tededit import fields, openness, shaping, slope_rule, terrain_noise
from . import relief_profile, relief_raster, sites
from tededit.document import MapDocument
from tededit.gamedata import GameData

# Same weights as the census texture_edge_contrast (ITU-R BT.601 luma).
LUMINANCE_WEIGHTS: tuple[float, float, float] = (0.299, 0.587, 0.114)
# Slots under this playable share are left out of the profile's tables, as the census texture slot count does.
SLOT_MIN_SHARE_RATIO = 0.005
CARRIER_BASE = "base"
CARRIER_TRAIL = "trail"
CARRIER_ROCK = "rock"
CARRIER_PATCH = "patch"
CARRIER_SHORE = "shore"
CARRIER_PAVEMENT = "pavement"
# The carriers whose edge-contrast share is measured; the base carries no edges of its own.
EDGE_CARRIERS: tuple[str, ...] = (CARRIER_TRAIL, CARRIER_ROCK, CARRIER_PATCH, CARRIER_SHORE, CARRIER_PAVEMENT)
# A slot is a trail or shore slot when at least this share of its playable vertices lies in the trail web or the
# shore reach.
CARRIER_MEMBERSHIP_MIN_RATIO = 0.5
# Shore paint lies within this distance of standing water (Endor's pond shores: Mud00 within 100 units).
SHORE_REACH_WORLD = 100.0
# Where the shore reach covers more of the playable area than this (Dagobah's swamp), water is everywhere and no
# slot is a shore band of its own.
SHORE_MAX_REACH_SHARE_RATIO = 0.3
# Rock is paint on slopes: a slot whose median playable slope reaches this. Shipped rock slots sit at 13-56 degrees;
# flat "rock"-named grounds (Tatooine W_Desert_Rock05, median 2) are patches.
ROCK_MIN_MEDIAN_SLOPE_DEGREES = 10.0
# A slot's slope band is these percentiles of its playable slopes.
SLOPE_BAND_LOW_PERCENT = 25.0
SLOPE_BAND_HIGH_PERCENT = 90.0
PATCH_AREA_PERCENTS: tuple[float, float] = (50.0, 90.0)
# Components under this many vertices are edge dither, not patches.
PATCH_MIN_CELLS = 4
SQUARE_WORLD_PER_HECTARE = 10_000.0
# Raggedness compares slot boundaries with those left after a majority vote over this window: clean, smooth outlines
# (hand polygons, discs) barely change and score near 1; shipped dithered edges score 1.6-4.1 (natural maps).
RAGGEDNESS_WINDOW_CELLS = 5
MAJORITY_RATIO = 0.5
# A hand disc: a second-ground patch at least this large (equal-area radius) whose outline is nearly a circle
# (sites.measure_outline_irregularity: 1.27 for a rasterised disc, 1.13 for a square). Squarer outlines are built
# pads (Hypori's girder deck, 1.19); shipped natural patches over the 250-unit radius a review gate names
# measure 1.7 and more. Calibration table in tests/test_agent_paint_profile.py.
ROUND_PATCH_MIN_RADIUS_WORLD = 250.0
ROUND_PATCH_MIN_IRREGULARITY_RATIO = 1.22
ROUND_PATCH_MAX_IRREGULARITY_RATIO = 1.5
# Context of a vertex: what a second ground's patches are placed by. Endor's darker greens ring the heaps and line
# the trails while lighter ground fills open lows; a patch slot learns, per feature bin, how much more (or less)
# often its vertices fall there than open ground does.
CONTEXT_HEAP_DISTANCE = "heap_distance_world"
CONTEXT_ROUTE_DISTANCE = "route_distance_world"
CONTEXT_WATER_DISTANCE = "water_distance_world"
CONTEXT_SLOPE = "slope_degrees"
CONTEXT_RELATIVE_HEIGHT = "relative_height_world"
# Interior bin edges per feature, in the feature's unit; distances saturate at openness.MAX_DISTANCE.
CONTEXT_BIN_EDGES: dict[str, tuple[float, ...]] = {
    CONTEXT_HEAP_DISTANCE: (10.0, 40.0, 80.0, 160.0, 320.0, 640.0),
    CONTEXT_ROUTE_DISTANCE: (10.0, 40.0, 80.0, 160.0, 320.0, 640.0),
    CONTEXT_WATER_DISTANCE: (10.0, 40.0, 80.0, 160.0, 320.0, 640.0),
    CONTEXT_SLOPE: (3.0, 6.0, 10.0, 15.0, 20.0, 30.0),
    CONTEXT_RELATIVE_HEIGHT: (-20.0, -8.0, -3.0, 3.0, 8.0, 20.0)}
# Local height is measured against the relief low-passed at this scale (about a heap and its surroundings).
RELATIVE_HEIGHT_TREND_SCALE_WORLD = 600.0
# A bin holding under this share of the open ground says nothing (a map without trails has every vertex in the last
# route bin); its log ratio is 0. A slot's bin shares are shrunk toward the ground's by this many prior vertices, and
# one bin's log ratio is capped, so a thinly painted slot cannot dominate.
CONTEXT_MIN_BIN_SHARE_RATIO = 0.01
CONTEXT_PRIOR_VERTICES = 50.0
CONTEXT_MAX_LOG_RATIO = 2.0
# Ignore the map-wide trend and grid-scale dither when testing repeated patch spacing.
PERIODICITY_MIN_CYCLES = 2.0
PERIODICITY_MIN_WAVELENGTH_CELLS = 4.0
CIRCLE_PERIMETER_FACTOR = 4.0
# Paint owns this domain warp; relief and layout keep their existing generators.
PATCH_WARP_SCALE_RATIO = 2.7
PATCH_WARP_DISPLACEMENT_RATIO = 0.8
PATCH_WARP_SEED_OFFSET = 1777
PATCH_WARP_Y_SEED_OFFSET = 3511
# Shipped rock is often several copies of one texture whose tilted projections each suit faces looking one way
# (Endor's W_TempRockGrn02 at z angles 1, 93, 189 and 274; Naboo, Kessel, Ryloth and Mandalore alike). A slot's
# facing is the circular mean downhill direction of its vertices this steep, read only when enough of them exist.
FACING_MIN_SLOPE_DEGREES = 20.0
FACING_MIN_SLOPED_VERTICES = 100
# Shipped tilted copies laid by facing concentrate at 0.6-0.9; flat and untilted copies at 0.02-0.4 (all 24 land
# skirmish maps, 2026-11-14), so a slot under this concentration has no facing.
FACING_MIN_CONCENTRATION_RATIO = 0.5
# Cliff projection agreement: of the ground this steep, the share whose slot faces within this angle of its downhill
# direction (a projection further off stretches the texture visibly).
CLIFF_SLOPE_DEGREES = 35.0
CLIFF_FACING_TOLERANCE_DEGREES = 60.0
FULL_TURN_DEGREES = 360.0
HALF_TURN_DEGREES = 180.0
# The slope bands rock and border paint are learned and painted in. 16.26 is the Reset rule's
# Steep threshold (slope_map.threshold_degrees). Endor paints rock on 4% of its 0-10 degree ground, 29% of 10-16 and
# 49% of 16-25, so one slope floor cannot hold its rock.
PAINT_SLOPE_BAND_EDGES_DEGREES: tuple[float, ...] = (0.0, 10.0, 16.26, 25.0, 35.0, 45.0, 90.0)
# Rock also rises with slope: some paint slope band steeper than band ROCK_RISE_GENTLE_BAND_INDEX (10-16 degrees) must
# hold at least the share of its ground the slot holds of that band. Endor's hollow W_Mud00 (median slope 11.9) holds
# 0.14 of its 10-16 degree ground and less on every steeper band, so it is shore or patch paint; W_TempRockGrn02 rises
# from 0.17 to 0.91. Mid-slope rock (Tatooine's talus W_Desert_Rock03, Shola's lava rock) peaks at 16-45
# degrees and stays rock. Of the 24 shipped land maps only Endor's mud and Hypori's W_TatRock02 change role.
ROCK_RISE_GENTLE_BAND_INDEX = 1
# The distance bands outside the play edge the border is learned and painted in. Endor grades its
# border rock over about 400 units (0.25 just outside the edge, 0.81 at 200-400, 0.99 past 400); one share for the
# whole border stepped from 0.23 to 0.85 rock on the edge line.
BORDER_DISTANCE_BAND_EDGES_WORLD: tuple[float, ...] = (0.0, 40.0, 80.0, 120.0, 200.0, 400.0, math.inf)
# The edge seam compares texture boundaries on the play edge with their density this far inside it.
EDGE_SEAM_INSIDE_BAND_WORLD: tuple[float, float] = (40.0, 200.0)
# Rock bodies: rock closed over this many four-neighbour steps is one body, and each rock vertex lies in one
# of these bands of depth into its body (cells to the nearest vertex outside it; a rim vertex is 1). Tatooine's dark
# W_TatRock01 holds 0.12 of the rim band and 0.54 past 4 cells: light rims, dark cores.
ROCK_BODY_CLOSING_STEPS = 1
ROCK_DEPTH_BAND_EDGES_CELLS: tuple[float, ...] = (0.0, 1.5, 2.5, 4.0, math.inf)
# Rock on ground gentler than this is flat rock (the top of a heap or the floor of a rock field). Flat rock is learned
# and painted on the flat ground within FLAT_ROCK_REACH_WORLD of sloped rock, placed by its height above the local
# trend: Endor's flat rock sits a median 16 units above it where its flat ground sits 9 under, while Tatooine's
# follows its flat ground (shipped flat rock lies a median 1-2 cells from sloped rock, 90% within 10).
ROCK_FLAT_MAX_SLOPE_DEGREES = PAINT_SLOPE_BAND_EDGES_DEGREES[1]
FLAT_ROCK_REACH_WORLD = 300.0
# Regional families: a texture's share is measured per square block of this many cells, over blocks at
# least this share playable; the spread of those shares (coefficient of variation) says how regionally it is painted.
# Tatooine's W_Desert_Sand02 reads 1.48 (empty in half the blocks), an evenly spread one about 0.5.
BLOCK_SHARE_BLOCK_CELLS = 16
BLOCK_SHARE_MIN_PLAYABLE_RATIO = 0.9
# Specks: a vertex none of whose four neighbours shares its texture, counted on the speck ground (flat
# playable ground off the trail web) per SPECKS_PER_VERTICES_UNIT vertices of it. Endor's base W_GrndMoss00 reads 2.3
# per 1000 where its W_TempGrnd08 reads 15: shipped dither belongs to some textures, not every edge alike.
SPECK_MAX_SLOPE_DEGREES = PAINT_SLOPE_BAND_EDGES_DEGREES[1]
SPECKS_PER_VERTICES_UNIT = 1000
# Ground zones: a patch slot is zone paint when at least
# CARRIER_MEMBERSHIP_MIN_RATIO of it lies in the zone. Shipped Dantooine keeps 0.96 of its zone paint on its best half
# of the playable area, read over this many lines through the playable centre, and its largest piece left after an
# opening that removes strips narrower than ZONE_OPENING_WIDTH_WORLD is 259 ha.
HALF_MAP_LINE_DIRECTIONS = 36
ZONE_OPENING_WIDTH_WORLD = 200.0


@dataclass(frozen=True)
class PaintProfile:
    """The paint layer's measurement, by texture name (duplicate slots of one texture merged); measure_paint_profile
    measures it and paint_from_reference generates from it. Carriers are the CARRIER_* roles."""
    slot_shares: tuple[tuple[str, float], ...]               # (texture, share of the playable area), largest first
    slot_luminance: tuple[tuple[str, float], ...]            # (texture, plate colour x diffuse luminance, 0-1)
    slot_slope_bands: tuple[tuple[str, float, float], ...]   # (texture, low, high slope degrees of its ground)
    slot_carriers: tuple[tuple[str, str], ...]               # (texture, carrier role)
    # Share of texture_edge_contrast each carrier holds: the contrast lost when its slots are repainted to the base.
    edge_carrier_shares: dict[str, float]
    patch_area_hectares: tuple[float, float]                 # median and 90th percentile second-ground patch area
    base_slot: str
    trail_slot: str | None
    plate_slot: str | None
    # Slot-boundary edges over those left after a majority smoothing: high means ragged, dithered edges.
    edge_raggedness_ratio: float
    # (patch texture, context feature, log ratio per CONTEXT_BIN_EDGES bin) and (patch texture, correlation of its
    # vertices with that context score over open ground): how strongly context places each second ground.
    slot_context_log_ratios: tuple[tuple[str, str, tuple[float, ...]], ...] = ()
    slot_context_correlations: tuple[tuple[str, float], ...] = ()
    # The gentlest slope the map paints rock down to (measure_rock_floor_slope_degrees); None without rock slots.
    rock_floor_slope_degrees: float | None = None
    # Per texture: component area p50/p90 (hectares), median perimeter / equal-area circle perimeter.
    slot_patch_shapes: tuple[tuple[str, float, float, float], ...] = ()
    patch_periodicity_ratio: float = 0.0
    slot_boundary_densities: tuple[tuple[str, float], ...] = ()
    # Per PAINT_SLOPE_BAND_EDGES_DEGREES band of the playable area: (low, high degrees, share painted in rock slots).
    rock_band_ratios: tuple[tuple[float, float, float], ...] = ()
    # Per listed texture and band of the border (the ground outside the playable area): (texture, low, high degrees,
    # share of the band's border vertices). The border is painted from these, not from the play area's rules.
    border_band_shares: tuple[tuple[str, float, float, float], ...] = ()
    # Per listed texture and BORDER_DISTANCE_BAND_EDGES_WORLD band outside the play edge: (texture, low, high world
    # units, share of the band's border vertices). Border paint follows these; border_band_shares only serves profiles
    # measured before them.
    border_distance_shares: tuple[tuple[str, float, float, float], ...] = ()
    # Per rock texture and ROCK_DEPTH_BAND_EDGES_CELLS band: (texture, low, high cells, share of the band's rock body
    # vertices). paint_from_reference splits rock among its textures by these.
    rock_depth_shares: tuple[tuple[str, float, float, float], ...] = ()
    # Per listed texture: (texture, share of the playable ground steeper than CLIFF_SLOPE_DEGREES). The cliff pass
    # repaints cliffs to this mix.
    cliff_texture_shares: tuple[tuple[str, float], ...] = ()
    # The share of the playable rock on ground gentler than ROCK_FLAT_MAX_SLOPE_DEGREES; None without rock.
    rock_flat_share_ratio: float | None = None
    # Flat rock's CONTEXT_RELATIVE_HEIGHT log ratios over the flat ground within FLAT_ROCK_REACH_WORLD of sloped rock,
    # and its correlation with that score (learn_flat_rock_height_context).
    rock_flat_height_log_ratios: tuple[float, ...] = ()
    rock_flat_height_correlation: float = 0.0
    # Per listed texture: (texture, coefficient of variation of its share over BLOCK_SHARE_BLOCK_CELLS blocks of the
    # playable area); patch textures are painted with a regional field fitted to it.
    slot_block_share_cvs: tuple[tuple[str, float], ...] = ()
    # Per pair of listed textures: (texture, texture, adjacency lift), the pair's share of the playable texture boundary
    # edges over the share its textures' boundary edges predict by chance (measure_adjacency_lifts). Patch textures
    # linked by a high lift are painted as one family.
    adjacency_lifts: tuple[tuple[str, str, float], ...] = ()
    # Per listed texture: (texture, isolated vertices per SPECKS_PER_VERTICES_UNIT vertices of the speck ground,
    # measure_speck_rates). paint_from_reference fills the base's specks down to its rate.
    slot_speck_rates: tuple[tuple[str, float], ...] = ()
    # Ground-zone paint (PaintMasks.ground_zone): the patch textures painted mostly in the zone, the share of their
    # paint on its best half of the playable area (measure_half_map_ratio) and their largest opened piece
    # (measure_largest_opened_piece_hectares). Empty and zero on a map without a zone.
    zone_textures: tuple[str, ...] = ()
    zone_half_map_ratio: float = 0.0
    zone_largest_piece_hectares: float = 0.0


@dataclass(frozen=True)
class PaintMasks:
    """Where a map's paint is measured, from the census: playable area, painted trail web, standing water and the
    ground zone the inferred dirt and sand slots paint (reference.find_ground_zone; empty without one). None is kept
    for callers that classify carriers only (tools_canyon) and never read a zone."""
    playable: np.ndarray
    trail_web: np.ndarray
    wet: np.ndarray
    ground_zone: np.ndarray | None = None


@dataclass(frozen=True)
class PatchShape:
    p50_hectares: float
    p90_hectares: float
    irregularity_ratio: float
    boundary_edges_per_vertex_ratio: float = 0.0


def read_plate_luminance(names: tuple[str, ...], data: GameData) -> np.ndarray:
    """Per slot, the luminance of the texture's mean colour (NaN where unreadable): the census texture_edge_contrast
    tone, which ignores the slot's diffuse tint."""
    return sites.read_plate_colours(names, data) @ np.asarray(LUMINANCE_WEIGHTS)


def read_slot_luminance(document: MapDocument, data: GameData) -> np.ndarray:
    """Per slot, the luminance of the texture's mean colour tinted by the slot's diffuse colour (NaN where
    unreadable): the tone the slot shows."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    colours: np.ndarray = sites.read_plate_colours(names, data)
    for slot in range(len(names)):
        diffuse: object = fields.read_value(document, "terrain.layer_diffuse", {"slot": slot})
        if diffuse is not None:
            colours[slot] *= np.asarray(diffuse, dtype=np.float64)[:len(LUMINANCE_WEIGHTS)]
    return colours @ np.asarray(LUMINANCE_WEIGHTS)


def exclude_terrain_holes(document: MapDocument, region: np.ndarray) -> np.ndarray:
    """Terrain holes have no ground surface; their borders must not teach patches or ground tone."""
    holes: list[int] = [slot for slot in np.unique(document.layers)
                        if fields.read_value(document, "terrain.layer_hole", {"slot": int(slot)})]
    return region & ~np.isin(document.layers, holes)


def measure_edge_contrast(slot_luminance: np.ndarray, layers: np.ndarray, region: np.ndarray) -> float | None:
    """Mean absolute luminance step between 4-neighbour vertices of region, as census.measure_texture_edge_contrast
    measures it; None when no slot tone reads."""
    if np.isnan(slot_luminance).all():
        return None
    # An unreadable slot takes the mean tone, so it adds no contrast rather than an invented one.
    filled: np.ndarray = np.where(np.isnan(slot_luminance), np.nanmean(slot_luminance), slot_luminance)
    vertex_luminance: np.ndarray = filled[np.clip(layers, 0, len(filled) - 1)]
    steps: np.ndarray = np.concatenate((
        np.abs(np.diff(vertex_luminance, axis=0))[region[:-1] & region[1:]],
        np.abs(np.diff(vertex_luminance, axis=1))[region[:, :-1] & region[:, 1:]]))
    return float(steps.mean()) if steps.size else None


def _count_boundary_edges(mask: np.ndarray, region: np.ndarray) -> int:
    across_columns: np.ndarray = (mask[:, 1:] != mask[:, :-1]) & region[:, 1:] & region[:, :-1]
    across_rows: np.ndarray = (mask[1:, :] != mask[:-1, :]) & region[1:, :] & region[:-1, :]
    return int(np.count_nonzero(across_columns) + np.count_nonzero(across_rows))


def _vote_majority(mask: np.ndarray) -> np.ndarray:
    """mask after a majority vote over a RAGGEDNESS_WINDOW_CELLS square (edge vertices repeat outward)."""
    reach_cells: int = RAGGEDNESS_WINDOW_CELLS // 2
    padded: np.ndarray = np.pad(mask.astype(np.float64), reach_cells, mode="edge")
    windows: np.ndarray = np.lib.stride_tricks.sliding_window_view(
        padded, (RAGGEDNESS_WINDOW_CELLS, RAGGEDNESS_WINDOW_CELLS))
    return windows.mean(axis=(-2, -1)) > MAJORITY_RATIO


def measure_edge_raggedness_ratio(layers: np.ndarray, names: tuple[str, ...], region: np.ndarray) -> float:
    """Slot-boundary edges in region over those left after a majority vote, summed over slots holding at least
    SLOT_MIN_SHARE_RATIO of region; 1.0 without boundaries."""
    canonical: np.ndarray = sites.canonical_texture_layers(layers, names)
    raw_edges: int = 0
    smoothed_edges: int = 0
    for slot in np.unique(canonical[region]):
        held: np.ndarray = canonical == slot
        if np.mean(held[region]) < SLOT_MIN_SHARE_RATIO:
            continue
        raw_edges += _count_boundary_edges(held, region)
        smoothed_edges += _count_boundary_edges(_vote_majority(held), region)
    return raw_edges / smoothed_edges if smoothed_edges else 1.0


def count_round_patches(layers: np.ndarray, names: tuple[str, ...], region: np.ndarray, base_texture: str) -> int:
    """Second-ground patches in region (any texture but base_texture and pavement) as large and round as a
    hand-painted disc."""
    canonical: np.ndarray = sites.canonical_texture_layers(layers, names)
    min_cells: float = math.pi * (ROUND_PATCH_MIN_RADIUS_WORLD / shaping.CELL) ** 2
    count: int = 0
    for slot in np.unique(canonical[region]):
        name: str = names[slot]
        if name.casefold() == base_texture.casefold() or sites.is_pavement_texture(name):
            continue
        labels: np.ndarray
        labels, _ = relief_raster.label_components((canonical == slot) & region)
        sizes: np.ndarray = np.bincount(labels.ravel())
        large_labels: np.ndarray = np.nonzero(sizes >= min_cells)[0]
        for label in large_labels[large_labels > 0]:
            irregularity: float = sites.measure_outline_irregularity(labels == label)
            if ROUND_PATCH_MIN_IRREGULARITY_RATIO <= irregularity <= ROUND_PATCH_MAX_IRREGULARITY_RATIO:
                count += 1
    return count


def _share_inside(held: np.ndarray, inside: np.ndarray) -> float:
    return float(np.mean(inside[held])) if held.any() else 0.0


def measure_half_map_ratio(painted: np.ndarray, playable: np.ndarray) -> float:
    """The largest share of painted's playable cells on one side of a line through the playable centre, over
    HALF_MAP_LINE_DIRECTIONS directions: 0.5 for paint spread evenly, 1 for paint wholly on one side; 0 without
    paint."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(painted & playable)
    if rows.size == 0:
        return 0.0
    playable_rows: np.ndarray
    playable_cols: np.ndarray
    playable_rows, playable_cols = np.nonzero(playable)
    best_ratio: float = 0.0
    for angle_radians in np.linspace(0.0, math.pi, HALF_MAP_LINE_DIRECTIONS, endpoint=False):
        offsets: np.ndarray = ((cols - playable_cols.mean()) * math.cos(angle_radians)
                               + (rows - playable_rows.mean()) * math.sin(angle_radians))
        above_ratio: float = float(np.mean(offsets > 0))
        best_ratio = max(best_ratio, above_ratio, 1 - above_ratio)
    return best_ratio


def measure_largest_opened_piece_hectares(painted: np.ndarray) -> float:
    """The area of painted's largest piece once strips narrower than ZONE_OPENING_WIDTH_WORLD are opened away;
    0 when nothing survives."""
    steps: int = round(ZONE_OPENING_WIDTH_WORLD / 2 / shaping.CELL)
    opened: np.ndarray = relief_raster.grow_mask(relief_raster.shrink_mask(painted, steps), steps)
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(opened)
    if count == 0:
        return 0.0
    largest_cells: int = int(np.bincount(labels[opened]).max())
    return largest_cells * shaping.CELL * shaping.CELL / SQUARE_WORLD_PER_HECTARE


def find_zone_slots(canonical: np.ndarray, masks: PaintMasks, roles: dict[int, str]) -> list[int]:
    """The patch slots painted mostly in the ground zone (CARRIER_MEMBERSHIP_MIN_RATIO); none without a zone."""
    if masks.ground_zone is None or not masks.ground_zone.any():
        return []
    return [slot for slot, role in roles.items() if role == CARRIER_PATCH
            and _share_inside((canonical == slot) & masks.playable, masks.ground_zone) >= CARRIER_MEMBERSHIP_MIN_RATIO]


def is_rising_with_slope(held: np.ndarray, playable: np.ndarray, slopes_degrees: np.ndarray) -> bool:
    """Whether some paint slope band steeper than the ROCK_RISE_GENTLE_BAND_INDEX band holds at least the share of its
    playable ground that held covers of that band: rock thickens on steeper ground, hollow and bank paint thins."""
    band_shares: tuple[float, ...] = measure_band_shares(held, playable, slopes_degrees)
    return max(band_shares[ROCK_RISE_GENTLE_BAND_INDEX + 1:]) >= band_shares[ROCK_RISE_GENTLE_BAND_INDEX]


def classify_slot_carriers(canonical: np.ndarray, slopes_degrees: np.ndarray, masks: PaintMasks,
                           names: tuple[str, ...]) -> dict[int, str]:
    """The carrier role of each canonical slot painted in the playable area. Pavement, trail, rock and shore are
    decided in that order; the largest remaining slot is the base and the rest are patches. Rock must also rise with
    slope (is_rising_with_slope), so pond-shore paint on banks steep enough to pass the rock median slope falls through
    to shore. Shore is not tested first: Mandalore's coastal cliff rock lies within the
    shore reach."""
    playable: np.ndarray = masks.playable
    # Shore paint often runs down into the pond bed, so the reach includes the wet ground.
    shore_reach: np.ndarray = relief_raster.grow_mask(masks.wet, round(SHORE_REACH_WORLD / shaping.CELL)) & playable
    has_shore_band: bool = 0 < _share_inside(playable, shore_reach) <= SHORE_MAX_REACH_SHARE_RATIO
    roles: dict[int, str] = {}
    counts: np.ndarray = np.bincount(canonical[playable], minlength=len(names))
    for slot in np.nonzero(counts)[0]:
        held: np.ndarray = (canonical == slot) & playable
        is_steep: bool = float(np.median(slopes_degrees[held])) >= ROCK_MIN_MEDIAN_SLOPE_DEGREES
        if sites.is_pavement_texture(names[slot]):
            roles[int(slot)] = CARRIER_PAVEMENT
        elif _share_inside(held, masks.trail_web) >= CARRIER_MEMBERSHIP_MIN_RATIO:
            roles[int(slot)] = CARRIER_TRAIL
        elif is_steep and is_rising_with_slope(held, playable, slopes_degrees):
            roles[int(slot)] = CARRIER_ROCK
        elif has_shore_band and _share_inside(held, shore_reach) >= CARRIER_MEMBERSHIP_MIN_RATIO:
            roles[int(slot)] = CARRIER_SHORE
    # A painted slot without a texture name (Utapau, Kamino) cannot be loaded into a session, so it is never the base.
    ground: list[int] = [int(slot) for slot in np.nonzero(counts)[0] if int(slot) not in roles and names[slot]]
    # A map painted only with carriers (a city of pavement) still has a base: its largest slot.
    base_slot: int = max(ground or [int(slot) for slot in np.nonzero(counts)[0]], key=lambda slot: counts[slot])
    for slot in np.nonzero(counts)[0]:
        roles.setdefault(int(slot), CARRIER_PATCH)
    roles[base_slot] = CARRIER_BASE
    return roles


def measure_edge_carrier_shares(plate_luminance: np.ndarray, canonical: np.ndarray, region: np.ndarray,
                                roles: dict[int, str]) -> dict[str, float]:
    """Per edge carrier, the share of the region's edge contrast lost when its slots are repainted to the base
   . Zero for a carrier the map does not paint."""
    full: float | None = measure_edge_contrast(plate_luminance, canonical, region)
    shares: dict[str, float] = {carrier: 0.0 for carrier in EDGE_CARRIERS}
    if not full:
        return shares
    base_slot: int = next(slot for slot, role in roles.items() if role == CARRIER_BASE)
    for carrier in EDGE_CARRIERS:
        slots: list[int] = [slot for slot, role in roles.items() if role == carrier]
        if not slots:
            continue
        ablated: np.ndarray = np.where(np.isin(canonical, slots), base_slot, canonical)
        remaining: float = measure_edge_contrast(plate_luminance, ablated, region) or 0.0
        shares[carrier] = round((full - remaining) / full, 4)
    return shares


def measure_patch_area_hectares(canonical: np.ndarray, region: np.ndarray, patch_slots: list[int]) -> tuple[float, float]:
    """Median and 90th percentile area of the patch slots' connected patches in region; zeros without patches."""
    cell_hectares: float = shaping.CELL * shaping.CELL / SQUARE_WORLD_PER_HECTARE
    areas_hectares: list[float] = []
    for slot in patch_slots:
        labels: np.ndarray
        labels, _ = relief_raster.label_components((canonical == slot) & region)
        sizes: np.ndarray = np.bincount(labels.ravel())[1:]
        areas_hectares.extend(float(size) * cell_hectares for size in sizes if size >= PATCH_MIN_CELLS)
    if not areas_hectares:
        return 0.0, 0.0
    median_hectares, high_hectares = np.percentile(areas_hectares, PATCH_AREA_PERCENTS)
    return round(float(median_hectares), 3), round(float(high_hectares), 3)


def measure_patch_shape(held: np.ndarray) -> PatchShape:
    """Size/shape excludes tiny components; boundary density includes their dither edges."""
    labels: np.ndarray
    labels, _ = relief_raster.label_components(held)
    sizes: np.ndarray = np.bincount(labels.ravel())
    kept: np.ndarray = np.flatnonzero(sizes >= PATCH_MIN_CELLS)
    kept = kept[kept > 0]
    if not kept.size:
        return PatchShape(0.0, 0.0, 0.0)
    padded: np.ndarray = np.pad(labels, 1)
    perimeter: np.ndarray = np.zeros(len(sizes), dtype=np.float64)
    for neighbour in (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]):
        perimeter += np.bincount(labels[labels != neighbour], minlength=len(sizes))
    areas: np.ndarray = sizes[kept] * shaping.CELL ** 2 / SQUARE_WORLD_PER_HECTARE
    middle_hectares: float
    high_hectares: float
    middle_hectares, high_hectares = np.percentile(areas, PATCH_AREA_PERCENTS)
    irregularity: np.ndarray = perimeter[kept] / np.sqrt(CIRCLE_PERIMETER_FACTOR * math.pi * sizes[kept])
    boundary_density_ratio: float = float(perimeter[1:].sum() / sizes[1:].sum())
    return PatchShape(float(middle_hectares), float(high_hectares), float(np.median(irregularity)),
                       boundary_density_ratio)


def measure_patch_periodicity(layers: np.ndarray, region: np.ndarray) -> float:
    """Largest non-trend spectral peak share per slot; tiled patches concentrate power at their pitch.

    This complements census texture_repeat_score, which measures local correlation even on nonperiodic ground.
    """
    frequency_y: np.ndarray = np.fft.fftfreq(layers.shape[0])[:, None]
    frequency_x: np.ndarray = np.fft.fftfreq(layers.shape[1])[None, :]
    frequency: np.ndarray = np.hypot(frequency_x, frequency_y)
    band: np.ndarray = ((frequency >= PERIODICITY_MIN_CYCLES / min(layers.shape))
                        & (frequency <= 1 / PERIODICITY_MIN_WAVELENGTH_CELLS))
    scores: list[float] = []
    for slot in np.unique(layers[region]):
        coverage: np.ndarray = (layers == slot).astype(np.float64)
        share: float = float(coverage[region].mean())
        if share < SLOT_MIN_SHARE_RATIO or share == 1:
            continue
        centred: np.ndarray = np.where(region, coverage - share, 0)
        power: np.ndarray = np.abs(np.fft.fft2(centred)) ** 2
        total: float = float(power[band].sum())
        if total > 0:
            scores.append(float(power[band].max() / total))
    return max(scores, default=0.0)


def measure_paint_profile(document: MapDocument, masks: PaintMasks, plate_luminance: np.ndarray,
                          slot_luminance: np.ndarray, plate_texture: str | None) -> PaintProfile:
    """The PaintProfile of a land map. plate_luminance is read_plate_luminance (edge contrast, as the census
    measures it), slot_luminance read_slot_luminance (the shown tone); plate_texture is the most common base pad
    texture, None without bases."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    canonical: np.ndarray = sites.canonical_texture_layers(document.layers, names)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    playable: np.ndarray = masks.playable
    roles: dict[int, str] = classify_slot_carriers(canonical, slopes_degrees, masks, names)
    counts: np.ndarray = np.bincount(canonical[playable], minlength=len(names))
    shares: np.ndarray = counts / max(1, int(np.count_nonzero(playable)))
    # An unnamed hole (Bespin slot 56) is absent ground, not a material the painter can load.
    listed: list[int] = [int(slot) for slot in np.argsort(-shares, kind="stable")
                        if names[slot] and shares[slot] >= SLOT_MIN_SHARE_RATIO]
    bands: list[tuple[str, float, float]] = []
    for slot in listed:
        slopes: np.ndarray = slopes_degrees[(canonical == slot) & playable]
        low, high = np.percentile(slopes, (SLOPE_BAND_LOW_PERCENT, SLOPE_BAND_HIGH_PERCENT))
        bands.append((names[slot], round(float(low), 1), round(float(high), 1)))
    trail_slots: list[int] = [slot for slot in listed if roles[slot] == CARRIER_TRAIL]
    patch_slots: list[int] = [slot for slot in listed if roles[slot] == CARRIER_PATCH]
    base_slot: int = next(slot for slot, role in roles.items() if role == CARRIER_BASE)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    rock_slots: list[int] = [slot for slot, role in roles.items() if role == CARRIER_ROCK]
    rock_share: float = float(sum(shares[slot] for slot in rock_slots))
    border: np.ndarray = exclude_terrain_holes(document, ~playable)
    context_log_ratios: tuple[tuple[str, str, tuple[float, ...]], ...]
    context_correlations: tuple[tuple[str, float], ...]
    context_log_ratios, context_correlations = learn_slot_context(canonical, names, heights_world, masks, roles)
    shapes: dict[int, PatchShape] = {slot: measure_patch_shape((canonical == slot) & playable) for slot in listed}
    flat_height_log_ratios: tuple[float, ...]
    flat_height_correlation: float
    flat_height_log_ratios, flat_height_correlation = learn_flat_rock_height_context(
        np.isin(canonical, rock_slots) & playable, playable, slopes_degrees, heights_world)
    zone_slots: list[int] = [slot for slot in find_zone_slots(canonical, masks, roles) if slot in listed]
    zone_paint: np.ndarray = np.isin(canonical, zone_slots) & playable
    return PaintProfile(
        slot_shares=tuple((names[slot], round(float(shares[slot]), 4)) for slot in listed),
        slot_luminance=tuple((names[slot], round(float(slot_luminance[slot]), 4)) for slot in listed
                             if not np.isnan(slot_luminance[slot])),
        slot_slope_bands=tuple(bands),
        slot_carriers=tuple((names[slot], roles[slot]) for slot in listed),
        edge_carrier_shares=measure_edge_carrier_shares(plate_luminance, canonical, playable, roles),
        patch_area_hectares=measure_patch_area_hectares(canonical, playable, patch_slots),
        base_slot=names[base_slot],
        trail_slot=names[trail_slots[0]] if trail_slots else None,
        plate_slot=plate_texture or None,
        edge_raggedness_ratio=round(measure_edge_raggedness_ratio(document.layers, names, playable), 3),
        slot_context_log_ratios=context_log_ratios, slot_context_correlations=context_correlations,
        rock_floor_slope_degrees=measure_rock_floor_slope_degrees(slopes_degrees[playable], rock_share),
        slot_patch_shapes=tuple((names[slot], shapes[slot].p50_hectares, shapes[slot].p90_hectares,
                                 shapes[slot].irregularity_ratio)
                               for slot in listed),
        slot_boundary_densities=tuple((names[slot], shapes[slot].boundary_edges_per_vertex_ratio) for slot in listed),
        patch_periodicity_ratio=measure_patch_periodicity(canonical, playable),
        rock_band_ratios=measure_rock_band_ratios(np.isin(canonical, rock_slots), playable, slopes_degrees),
        border_band_shares=measure_border_band_shares(canonical, border, slopes_degrees, names, listed),
        border_distance_shares=measure_border_distance_shares(canonical, border, measure_border_distance_world(playable),
                                                              names, listed),
        rock_depth_shares=measure_rock_depth_shares(canonical, names, rock_slots, playable),
        cliff_texture_shares=measure_cliff_texture_shares(canonical, names, listed, playable, slopes_degrees),
        rock_flat_share_ratio=measure_rock_flat_share_ratio(np.isin(canonical, rock_slots) & playable, slopes_degrees),
        rock_flat_height_log_ratios=flat_height_log_ratios, rock_flat_height_correlation=flat_height_correlation,
        slot_block_share_cvs=measure_block_share_cvs(canonical, names, listed, playable),
        adjacency_lifts=measure_adjacency_lifts(canonical, names, listed, playable),
        slot_speck_rates=measure_speck_rates(canonical, names, listed,
                                             find_speck_ground(playable, masks.trail_web, slopes_degrees)),
        zone_textures=tuple(names[slot] for slot in zone_slots),
        zone_half_map_ratio=round(measure_half_map_ratio(zone_paint, playable), 4),
        zone_largest_piece_hectares=round(measure_largest_opened_piece_hectares(zone_paint), 1))


def measure_rock_depth_cells(rock: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Per vertex, its depth into the rock body (rock closed over ROCK_BODY_CLOSING_STEPS, inside region): cells to the
    nearest vertex outside the body; 0 off the body."""
    closed: np.ndarray = relief_raster.shrink_mask(relief_raster.grow_mask(rock, ROCK_BODY_CLOSING_STEPS),
                                                   ROCK_BODY_CLOSING_STEPS)
    body: np.ndarray = closed & region
    if not body.any():
        return np.zeros(rock.shape)
    return np.where(body, relief_raster.measure_distance_cells(~body), 0.0)


def find_rock_depth_bands(depth_cells: np.ndarray) -> np.ndarray:
    """Per vertex, the index of its ROCK_DEPTH_BAND_EDGES_CELLS band (bands are (low, high]); -1 off the body."""
    bands: np.ndarray = np.searchsorted(ROCK_DEPTH_BAND_EDGES_CELLS, depth_cells, side="left") - 1
    return np.where(depth_cells > 0, bands, -1)


def list_rock_depth_bands() -> list[tuple[float, float]]:
    return list(zip(ROCK_DEPTH_BAND_EDGES_CELLS, ROCK_DEPTH_BAND_EDGES_CELLS[1:]))


def measure_rock_depth_shares(canonical: np.ndarray, names: tuple[str, ...], rock_slots: list[int],
                              region: np.ndarray) -> tuple[tuple[str, float, float, float], ...]:
    """Per rock slot and rock depth band, the share of the band's body vertices the slot holds."""
    bands: np.ndarray = find_rock_depth_bands(measure_rock_depth_cells(np.isin(canonical, rock_slots), region))
    shares: list[tuple[str, float, float, float]] = []
    for band_index, (low_cells, high_cells) in enumerate(list_rock_depth_bands()):
        in_band: np.ndarray = bands == band_index
        if not in_band.any():
            continue
        for slot in rock_slots:
            share: float = float(np.mean(canonical[in_band] == slot))
            shares.append((names[slot], low_cells, high_cells, round(share, 4)))
    return tuple(shares)


def measure_cliff_texture_shares(canonical: np.ndarray, names: tuple[str, ...], listed: list[int], region: np.ndarray,
                                 slopes_degrees: np.ndarray) -> tuple[tuple[str, float], ...]:
    """Per listed slot, its share of region's ground steeper than CLIFF_SLOPE_DEGREES; empty without such ground."""
    cliffs: np.ndarray = region & (slopes_degrees > CLIFF_SLOPE_DEGREES)
    if not cliffs.any():
        return ()
    return tuple((names[slot], round(float(np.mean(canonical[cliffs] == slot)), 4)) for slot in listed)


def measure_block_share_cv(held: np.ndarray, region: np.ndarray) -> float | None:
    """The coefficient of variation of held's share of region over the BLOCK_SHARE_BLOCK_CELLS blocks at least
    BLOCK_SHARE_MIN_PLAYABLE_RATIO in region; None without such blocks or with nothing held in them."""
    rows: int = region.shape[0] // BLOCK_SHARE_BLOCK_CELLS
    columns: int = region.shape[1] // BLOCK_SHARE_BLOCK_CELLS

    def sum_blocks(mask: np.ndarray) -> np.ndarray:
        cropped: np.ndarray = mask[:rows * BLOCK_SHARE_BLOCK_CELLS, :columns * BLOCK_SHARE_BLOCK_CELLS]
        return cropped.reshape(rows, BLOCK_SHARE_BLOCK_CELLS, columns, BLOCK_SHARE_BLOCK_CELLS).sum(axis=(1, 3))

    region_counts: np.ndarray = sum_blocks(region.astype(np.float64))
    is_counted: np.ndarray = region_counts >= BLOCK_SHARE_MIN_PLAYABLE_RATIO * BLOCK_SHARE_BLOCK_CELLS ** 2
    if not is_counted.any():
        return None
    shares: np.ndarray = sum_blocks((held & region).astype(np.float64))[is_counted] / region_counts[is_counted]
    mean_share: float = float(shares.mean())
    if mean_share == 0:
        return None
    return float(shares.std() / mean_share)


def measure_block_share_cvs(canonical: np.ndarray, names: tuple[str, ...], listed: list[int],
                            region: np.ndarray) -> tuple[tuple[str, float], ...]:
    """Per listed slot, its measure_block_share_cv over region; slots without a measurable spread are left out."""
    rows: list[tuple[str, float]] = []
    for slot in listed:
        spread: float | None = measure_block_share_cv(canonical == slot, region)
        if spread is not None:
            rows.append((names[slot], round(spread, 3)))
    return tuple(rows)


def measure_adjacency_lifts(canonical: np.ndarray, names: tuple[str, ...], listed: list[int],
                            region: np.ndarray) -> tuple[tuple[str, str, float], ...]:
    """Per pair of listed slots, how much more often their textures meet across a four-neighbour boundary edge inside
    region than chance predicts: the pair's edge count over (edges of the first x edges of the second / all edges).
    Tatooine's W_Desert_Rock02 meets its W_Concrete00 5.4 times as often; 0 for a pair that never meets."""
    slot_count: int = int(canonical.max()) + 1
    pair_edges: np.ndarray = np.zeros((slot_count, slot_count), dtype=np.float64)
    for first, second, inside in ((canonical[1:], canonical[:-1], region[1:] & region[:-1]),
                                  (canonical[:, 1:], canonical[:, :-1], region[:, 1:] & region[:, :-1])):
        is_boundary: np.ndarray = (first != second) & inside
        np.add.at(pair_edges, (first[is_boundary], second[is_boundary]), 1)
        np.add.at(pair_edges, (second[is_boundary], first[is_boundary]), 1)
    slot_edges: np.ndarray = pair_edges.sum(axis=1)
    total_edges: float = float(pair_edges.sum())
    lifts: list[tuple[str, str, float]] = []
    for index, first_slot in enumerate(listed):
        for second_slot in listed[index + 1:]:
            expected: float = (slot_edges[first_slot] * slot_edges[second_slot] / total_edges if total_edges
                               else 0.0)
            lift: float = pair_edges[first_slot, second_slot] / expected if expected else 0.0
            lifts.append((names[first_slot], names[second_slot], round(float(lift), 3)))
    return tuple(lifts)


def find_isolated_vertices(layers: np.ndarray) -> np.ndarray:
    """Vertices none of whose four neighbours holds their slot; the grid's outside counts as a different slot."""
    padded: np.ndarray = np.pad(layers.astype(np.int64), 1, constant_values=-1)
    same_neighbours: np.ndarray = sum((padded[1 + row_step:padded.shape[0] - 1 + row_step,
                                              1 + column_step:padded.shape[1] - 1 + column_step] == layers)
                                      for row_step, column_step in ((-1, 0), (1, 0), (0, -1), (0, 1)))
    return same_neighbours == 0


def find_speck_ground(playable: np.ndarray, trail_web: np.ndarray, slopes_degrees: np.ndarray) -> np.ndarray:
    """Where specks are counted: playable ground gentler than SPECK_MAX_SLOPE_DEGREES off the trail web."""
    return playable & (slopes_degrees < SPECK_MAX_SLOPE_DEGREES) & ~trail_web


def merge_texture_stems(layers: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """layers with every slot replaced by the first slot of its texture's file stem, case folded: Endor paints its
    base as both W_GrndMoss00.tga and w_grndmoss00, which canonical_texture_layers keeps apart and a speck count
    must not (2.9 base specks per 1000 apart, 2.2 merged)."""
    first_slot: dict[str, int] = {}
    remap: np.ndarray = np.arange(max(len(names), int(layers.max()) + 1))
    for slot, name in enumerate(names):
        remap[slot] = first_slot.setdefault(PurePath(name).stem.casefold(), slot)
    return remap[layers]


def measure_speck_rates(canonical: np.ndarray, names: tuple[str, ...], listed: list[int],
                        speck_ground: np.ndarray) -> tuple[tuple[str, float], ...]:
    """Per listed slot, the isolated vertices of its texture (find_isolated_vertices over merge_texture_stems) on
    speck_ground per SPECKS_PER_VERTICES_UNIT vertices of it; empty without speck ground."""
    ground_count: int = int(np.count_nonzero(speck_ground))
    if not ground_count:
        return ()
    merged: np.ndarray = merge_texture_stems(canonical, names)
    isolated: np.ndarray = find_isolated_vertices(merged) & speck_ground
    texture_slots: np.ndarray = merge_texture_stems(np.arange(len(names)), names)
    return tuple((names[slot], round(SPECKS_PER_VERTICES_UNIT
                                     * int(np.count_nonzero(isolated & (merged == texture_slots[slot])))
                                     / ground_count, 3)) for slot in listed)


def read_adjacency_lift(profile: PaintProfile, first: str, second: str) -> float:
    """The learned adjacency lift of two textures; 0 for a pair the profile does not list."""
    return next((lift for one, other, lift in profile.adjacency_lifts if {one, other} == {first, second}), 0.0)


def find_flat_rock_ground(rock: np.ndarray, region: np.ndarray, slopes_degrees: np.ndarray) -> np.ndarray:
    """The ground of region flat rock is learned and painted on: gentler than ROCK_FLAT_MAX_SLOPE_DEGREES and within
    FLAT_ROCK_REACH_WORLD of rock on steeper ground."""
    is_flat: np.ndarray = slopes_degrees < ROCK_FLAT_MAX_SLOPE_DEGREES
    return region & is_flat & (openness.chamfer(rock & ~is_flat) <= FLAT_ROCK_REACH_WORLD)


def bin_relative_height(heights_world: np.ndarray) -> dict[str, np.ndarray]:
    """The CONTEXT_RELATIVE_HEIGHT bin of every vertex, keyed as bin_context keys it."""
    trend_world: np.ndarray = relief_raster.low_pass_relief(heights_world, RELATIVE_HEIGHT_TREND_SCALE_WORLD)
    return bin_context({CONTEXT_RELATIVE_HEIGHT: heights_world - trend_world})


def learn_flat_rock_height_context(rock: np.ndarray, region: np.ndarray, slopes_degrees: np.ndarray,
                                   heights_world: np.ndarray) -> tuple[tuple[float, ...], float]:
    """Flat rock's log ratios per relative height bin over find_flat_rock_ground, and its correlation with that score;
    empty and 0 without flat rock ground."""
    ground: np.ndarray = find_flat_rock_ground(rock, region, slopes_degrees)
    held: np.ndarray = ground & rock
    if not held.any():
        return (), 0.0
    binned: dict[str, np.ndarray] = bin_relative_height(heights_world)
    log_ratios: dict[str, tuple[float, ...]] = learn_context_log_ratios(binned, held, ground)
    correlation: float = measure_context_correlation(held, score_context(binned, log_ratios), ground)
    return log_ratios[CONTEXT_RELATIVE_HEIGHT], round(correlation, 4)


def measure_rock_flat_share_ratio(rock: np.ndarray, slopes_degrees: np.ndarray) -> float | None:
    if not rock.any():
        return None
    return round(float(np.mean(slopes_degrees[rock] < ROCK_FLAT_MAX_SLOPE_DEGREES)), 4)


def list_slope_bands() -> list[tuple[float, float]]:
    return list(zip(PAINT_SLOPE_BAND_EDGES_DEGREES, PAINT_SLOPE_BAND_EDGES_DEGREES[1:]))


def find_slope_bands(slopes_degrees: np.ndarray) -> np.ndarray:
    """Per vertex, the index of its PAINT_SLOPE_BAND_EDGES_DEGREES band."""
    return np.digitize(slopes_degrees, PAINT_SLOPE_BAND_EDGES_DEGREES[1:-1])


def measure_band_shares(held: np.ndarray, region: np.ndarray, slopes_degrees: np.ndarray) -> tuple[float, ...]:
    """Per slope band (find_slope_bands), the share of region's vertices in it that held covers; 0 for an empty band."""
    return _measure_shares_per_band(held, region, find_slope_bands(slopes_degrees), len(list_slope_bands()))


def _measure_shares_per_band(held: np.ndarray, region: np.ndarray, bands: np.ndarray,
                             band_count: int) -> tuple[float, ...]:
    totals: np.ndarray = np.bincount(bands[region], minlength=band_count)
    covered: np.ndarray = np.bincount(bands[region & held], minlength=band_count)
    return tuple(round(float(count / total), 4) if total else 0.0 for count, total in zip(covered, totals))


def measure_rock_band_ratios(rock: np.ndarray, playable: np.ndarray,
                             slopes_degrees: np.ndarray) -> tuple[tuple[float, float, float], ...]:
    shares: tuple[float, ...] = measure_band_shares(rock, playable, slopes_degrees)
    return tuple((low, high, share) for (low, high), share in zip(list_slope_bands(), shares))


def measure_border_band_shares(canonical: np.ndarray, border: np.ndarray, slopes_degrees: np.ndarray,
                               names: tuple[str, ...],
                               listed: list[int]) -> tuple[tuple[str, float, float, float], ...]:
    """Per listed slot painted on the border and slope band, the share of the band's border vertices it holds."""
    rows: list[tuple[str, float, float, float]] = []
    for slot in listed:
        held: np.ndarray = canonical == slot
        if not (held & border).any():
            continue
        shares: tuple[float, ...] = measure_band_shares(held, border, slopes_degrees)
        rows.extend((names[slot], low, high, share) for (low, high), share in zip(list_slope_bands(), shares))
    return tuple(rows)


def list_border_distance_bands() -> list[tuple[float, float]]:
    return list(zip(BORDER_DISTANCE_BAND_EDGES_WORLD, BORDER_DISTANCE_BAND_EDGES_WORLD[1:]))


def measure_border_distance_world(playable: np.ndarray) -> np.ndarray:
    """Per vertex outside playable, its world distance from the play edge, taken as the line halfway between the last
    playable vertex and the first border one (the first border ring reads half a cell); playable vertices read
    negative."""
    return openness.chamfer(playable) - shaping.CELL / 2


def find_border_distance_bands(distance_world: np.ndarray) -> np.ndarray:
    """Per vertex, the index of its BORDER_DISTANCE_BAND_EDGES_WORLD band."""
    return np.digitize(distance_world, BORDER_DISTANCE_BAND_EDGES_WORLD[1:-1])


def measure_border_distance_shares(canonical: np.ndarray, border: np.ndarray, distance_world: np.ndarray,
                                   names: tuple[str, ...],
                                   listed: list[int]) -> tuple[tuple[str, float, float, float], ...]:
    """Per listed slot painted on the border and distance band, the share of the band's border vertices it holds."""
    bands: np.ndarray = find_border_distance_bands(distance_world)
    band_count: int = len(list_border_distance_bands())
    rows: list[tuple[str, float, float, float]] = []
    for slot in listed:
        held: np.ndarray = canonical == slot
        if not (held & border).any():
            continue
        shares: tuple[float, ...] = _measure_shares_per_band(held, border, bands, band_count)
        rows.extend((names[slot], low, high, share) for (low, high), share in zip(list_border_distance_bands(), shares))
    return tuple(rows)


def measure_edge_seam_ratio(layers: np.ndarray, playable: np.ndarray) -> float | None:
    """Share of the play edge's neighbour pairs (one vertex each side) that cross a slot boundary, over the share of
    neighbour pairs EDGE_SEAM_INSIDE_BAND_WORLD inside the edge that do: over 1 means paint changes on the edge line
    more often than inside, a seam. Shipped maps read 0.6-0.9. None
    without a play edge or inside ground."""
    inside_world: np.ndarray = measure_border_distance_world(~playable)
    low_world, high_world = EDGE_SEAM_INSIDE_BAND_WORLD
    is_inside_band: np.ndarray = playable & (inside_world > low_world) & (inside_world < high_world)
    edge_count: int = 0
    edge_boundary_count: int = 0
    inside_count: int = 0
    inside_boundary_count: int = 0
    # Each 4-neighbour pair, as the vertex below or right of it (first) and the vertex itself (second).
    for first, second in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        is_boundary: np.ndarray = layers[first] != layers[second]
        is_edge_pair: np.ndarray = playable[first] != playable[second]
        is_inside_pair: np.ndarray = is_inside_band[first] & is_inside_band[second]
        edge_count += int(np.count_nonzero(is_edge_pair))
        edge_boundary_count += int(np.count_nonzero(is_edge_pair & is_boundary))
        inside_count += int(np.count_nonzero(is_inside_pair))
        inside_boundary_count += int(np.count_nonzero(is_inside_pair & is_boundary))
    if not edge_count or not inside_count:
        return None
    # A uniform inside band counts as holding one boundary, so any paint change on the edge line still reads as a seam.
    inside_boundary_count = max(inside_boundary_count, 1)
    return (edge_boundary_count / edge_count) / (inside_boundary_count / inside_count)


def measure_rock_floor_slope_degrees(playable_slopes_degrees: np.ndarray, rock_share: float) -> float | None:
    """The slope at and over which the playable ground is the map's rock share: rock painted on all ground that steep
    holds the share the map's rock slots hold. Shipped maps paint rock well under the steepest
    ground (Endor 24% rock with 22% of its ground at 18 degrees or more: floor 16.1; Tatooine 14.6; Felucia 13.2), so
    paint_from_reference learns this floor instead of a fixed one. None without rock."""
    if rock_share <= 0 or not playable_slopes_degrees.size:
        return None
    return round(float(np.quantile(playable_slopes_degrees, 1.0 - min(rock_share, 1.0))), 1)


@dataclass(frozen=True)
class Facing:
    """Circular statistics of the downhill directions under one slot's sloped vertices (measure_downhill_degrees)."""
    downhill_degrees: float
    spread_degrees: float          # circular standard deviation, sqrt(-2 ln concentration)
    concentration_ratio: float     # mean resultant length: 0 when the faces look every way, 1 when all look one way


def measure_downhill_degrees(heights_world: np.ndarray) -> np.ndarray:
    """Per vertex, the direction the ground falls toward, in degrees from +x (columns) toward +y (rows), 0-360."""
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(heights_world.astype(np.float64), shaping.CELL)
    return np.degrees(np.arctan2(-gradient_y, -gradient_x)) % FULL_TURN_DEGREES


def measure_angle_gap_degrees(first_degrees: np.ndarray | float, second_degrees: np.ndarray | float) -> np.ndarray:
    """The unsigned angle between two directions, 0-180 degrees."""
    difference: np.ndarray = np.asarray(first_degrees) - np.asarray(second_degrees)
    return np.abs((difference + HALF_TURN_DEGREES) % FULL_TURN_DEGREES - HALF_TURN_DEGREES)


def measure_facing(held: np.ndarray, slopes_degrees: np.ndarray, downhill_degrees: np.ndarray) -> Facing | None:
    """The facing of the held vertices steeper than FACING_MIN_SLOPE_DEGREES; None when too few are that steep or
    their downhill directions do not concentrate (FACING_MIN_CONCENTRATION_RATIO)."""
    sloped: np.ndarray = held & (slopes_degrees > FACING_MIN_SLOPE_DEGREES)
    if np.count_nonzero(sloped) < FACING_MIN_SLOPED_VERTICES:
        return None
    radians: np.ndarray = np.radians(downhill_degrees[sloped])
    mean_cos: float = float(np.cos(radians).mean())
    mean_sin: float = float(np.sin(radians).mean())
    concentration: float = math.hypot(mean_cos, mean_sin)
    if concentration < FACING_MIN_CONCENTRATION_RATIO:
        return None
    return Facing(round(math.degrees(math.atan2(mean_sin, mean_cos)) % FULL_TURN_DEGREES, 1),
                  round(math.degrees(math.sqrt(-2 * math.log(concentration))), 1), round(concentration, 3))


def measure_cliff_projection_agreement(layers: np.ndarray, slopes_degrees: np.ndarray, downhill_degrees: np.ndarray,
                                       slot_facings: dict[int, Facing], region: np.ndarray) -> float | None:
    """Of the region's ground steeper than CLIFF_SLOPE_DEGREES, the share painted in a slot whose facing lies within
    CLIFF_FACING_TOLERANCE_DEGREES of its downhill direction; None without such ground."""
    steep: np.ndarray = region & (slopes_degrees > CLIFF_SLOPE_DEGREES)
    steep_count: int = int(np.count_nonzero(steep))
    if steep_count == 0:
        return None
    agreeing: np.ndarray = np.zeros_like(steep)
    for slot, facing in slot_facings.items():
        on_slot: np.ndarray = steep & (layers == slot)
        agreeing |= on_slot & (measure_angle_gap_degrees(downhill_degrees, facing.downhill_degrees)
                               <= CLIFF_FACING_TOLERANCE_DEGREES)
    return round(float(np.count_nonzero(agreeing)) / steep_count, 4)


def measure_context_features(heights_world: np.ndarray, region: np.ndarray, routes: np.ndarray,
                             wet: np.ndarray) -> dict[str, np.ndarray]:
    """Per vertex, each CONTEXT_* feature: distance to heaps (relief_profile outcrops in region), to routes and to
    water (openness.MAX_DISTANCE where there are none), slope, and height above the local trend."""
    heaps: np.ndarray = relief_profile.find_outcrops(heights_world, region)
    trend_world: np.ndarray = relief_raster.low_pass_relief(heights_world, RELATIVE_HEIGHT_TREND_SCALE_WORLD)
    return {CONTEXT_HEAP_DISTANCE: openness.chamfer(heaps), CONTEXT_ROUTE_DISTANCE: openness.chamfer(routes),
            CONTEXT_WATER_DISTANCE: openness.chamfer(wet),
            CONTEXT_SLOPE: relief_raster.measure_slope_degrees(heights_world),
            CONTEXT_RELATIVE_HEIGHT: heights_world - trend_world}


def bin_context(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: np.digitize(values, CONTEXT_BIN_EDGES[name]) for name, values in features.items()}


def learn_context_log_ratios(binned: dict[str, np.ndarray], held: np.ndarray,
                             ground: np.ndarray) -> dict[str, tuple[float, ...]]:
    """Per feature bin, log(share of held vertices in the bin / share of ground vertices in it); see
    CONTEXT_MIN_BIN_SHARE_RATIO, CONTEXT_PRIOR_VERTICES and CONTEXT_MAX_LOG_RATIO."""
    ratios: dict[str, tuple[float, ...]] = {}
    held_count: int = int(np.count_nonzero(held))
    for name, bins in binned.items():
        bin_count: int = len(CONTEXT_BIN_EDGES[name]) + 1
        ground_shares: np.ndarray = np.bincount(bins[ground], minlength=bin_count) / max(1, np.count_nonzero(ground))
        held_counts: np.ndarray = np.bincount(bins[held], minlength=bin_count)
        held_shares: np.ndarray = ((held_counts + CONTEXT_PRIOR_VERTICES * ground_shares)
                                   / (held_count + CONTEXT_PRIOR_VERTICES))
        is_informative: np.ndarray = ground_shares >= CONTEXT_MIN_BIN_SHARE_RATIO
        log_ratio: np.ndarray = np.zeros(bin_count)
        log_ratio[is_informative] = np.log(held_shares[is_informative] / ground_shares[is_informative])
        ratios[name] = tuple(round(float(value), 3)
                             for value in np.clip(log_ratio, -CONTEXT_MAX_LOG_RATIO, CONTEXT_MAX_LOG_RATIO))
    return ratios


def score_context(binned: dict[str, np.ndarray], log_ratios: dict[str, tuple[float, ...]]) -> np.ndarray:
    """Per vertex, the summed log ratio of its bins: high where the slot's patches are more likely than open ground."""
    score: np.ndarray = np.zeros(next(iter(binned.values())).shape, dtype=np.float64)
    for name, ratios in log_ratios.items():
        score += np.asarray(ratios)[binned[name]]
    return score


def measure_context_correlation(held: np.ndarray, score: np.ndarray, ground: np.ndarray) -> float:
    """Pearson correlation over ground of being held with the context score; 0 when either is constant there."""
    held_values: np.ndarray = held[ground].astype(np.float64)
    score_values: np.ndarray = score[ground]
    if held_values.std() == 0 or score_values.std() == 0:
        return 0.0
    return float(np.corrcoef(held_values, score_values)[0, 1])


def read_slot_log_ratios(profile: PaintProfile, texture: str) -> dict[str, tuple[float, ...]]:
    return {feature: ratios for name, feature, ratios in profile.slot_context_log_ratios if name == texture}


def learn_slot_context(canonical: np.ndarray, names: tuple[str, ...], heights_world: np.ndarray, masks: PaintMasks,
                       roles: dict[int, str]) -> tuple[tuple[tuple[str, str, tuple[float, ...]], ...],
                                                       tuple[tuple[str, float], ...]]:
    """Each listed patch slot's context log ratios and context correlation, largest slot first, each against the open
    playable ground (base and patch vertices) the larger slots leave: paint_from_reference paints the slots in that
    order, so each learns where it sits among the ground still open to it. Routes are the trail web."""
    open_slots: list[int] = [slot for slot, role in roles.items() if role in (CARRIER_BASE, CARRIER_PATCH)]
    ground: np.ndarray = masks.playable & np.isin(canonical, open_slots)
    binned: dict[str, np.ndarray] = bin_context(measure_context_features(heights_world, masks.playable,
                                                                         masks.trail_web, masks.wet))
    min_cells: float = SLOT_MIN_SHARE_RATIO * np.count_nonzero(masks.playable)
    counts: np.ndarray = np.bincount(canonical[masks.playable], minlength=len(names))
    patch_slots: list[int] = sorted((slot for slot, role in roles.items()
                                     if role == CARRIER_PATCH and counts[slot] >= min_cells),
                                    key=lambda slot: (-counts[slot], slot))
    log_ratio_rows: list[tuple[str, str, tuple[float, ...]]] = []
    correlations: list[tuple[str, float]] = []
    for slot in patch_slots:
        held: np.ndarray = ground & (canonical == slot)
        log_ratios: dict[str, tuple[float, ...]] = learn_context_log_ratios(binned, held, ground)
        log_ratio_rows.extend((names[slot], feature, ratios) for feature, ratios in log_ratios.items())
        correlation: float = measure_context_correlation(held, score_context(binned, log_ratios), ground)
        correlations.append((names[slot], round(correlation, 4)))
        ground = ground & ~held
    return tuple(log_ratio_rows), tuple(correlations)


def describe_edge_carriers(profile: PaintProfile) -> str:
    """One sentence naming the carriers that hold a reference's edge contrast, largest first."""
    held: list[tuple[str, float]] = sorted(((carrier, share) for carrier, share in profile.edge_carrier_shares.items()
                                            if share > 0), key=lambda item: -item[1])
    if not held:
        return "The reference's edge contrast has no single carrier."
    listed: str = ", ".join(f"{carrier} {share:.0%}" for carrier, share in held)
    return f"The reference's edge contrast is carried by {listed} (share lost when that layer is repainted to base)."


def draw_patch_noise(region: np.ndarray, seed: int, *,
                fine_scale_world: float = terrain_noise.PATCH_FINE_SCALE_WORLD,
                coarse_scale_world: float = terrain_noise.PATCH_COARSE_SCALE_WORLD) -> np.ndarray:
    """Per-vertex draws on ``region``'s whole grid: uniform in [0, 1) across the
    True vertices of ``region`` but spatially smooth, and 1 outside it, so
    ``draws < coverage`` keeps ``coverage`` of the region in soft two-octave
    patches instead of single-vertex speckle."""
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = shaping._grid(slice(0, region.shape[0]), slice(0, region.shape[1]))
    warp_scale_world: float = coarse_scale_world * PATCH_WARP_SCALE_RATIO
    warp_world: float = coarse_scale_world * PATCH_WARP_DISPLACEMENT_RATIO
    warped_x: np.ndarray = grid_x + warp_world * _patch_lattice_noise(
        grid_x / warp_scale_world, grid_y / warp_scale_world, seed + PATCH_WARP_SEED_OFFSET)
    warped_y: np.ndarray = grid_y + warp_world * _patch_lattice_noise(
        grid_x / warp_scale_world, grid_y / warp_scale_world, seed + PATCH_WARP_Y_SEED_OFFSET)
    field: np.ndarray = (
        _patch_lattice_noise(warped_x / coarse_scale_world, warped_y / coarse_scale_world, seed)
        + terrain_noise.PATCH_FINE_WEIGHT_RATIO * _patch_lattice_noise(
            (warped_x * math.cos(terrain_noise.PATCH_FINE_ROTATION_RADIANS) - warped_y * math.sin(terrain_noise.PATCH_FINE_ROTATION_RADIANS))
            / fine_scale_world,
            (warped_x * math.sin(terrain_noise.PATCH_FINE_ROTATION_RADIANS) + warped_y * math.cos(terrain_noise.PATCH_FINE_ROTATION_RADIANS))
            / fine_scale_world, seed + terrain_noise.PATCH_FINE_SEED_OFFSET))
    # Ranking inside the region makes the draws uniform there, so a coverage
    # ratio keeps that share even when the region is smaller than a noise feature.
    inside: np.ndarray = field[region]
    ranks: np.ndarray = np.empty(inside.size, dtype=np.float64)
    ranks[np.argsort(inside, kind="stable")] = np.arange(inside.size, dtype=np.float64) / inside.size
    draws: np.ndarray = np.ones(region.shape, dtype=np.float64)
    draws[region] = ranks
    return draws


def _patch_lattice_noise(grid_x: np.ndarray, grid_y: np.ndarray, seed: int) -> np.ndarray:
    """Independent random lattice corners; paint never wraps or tiles the lattice."""
    cell_x: np.ndarray = np.floor(grid_x).astype(np.int64)
    cell_y: np.ndarray = np.floor(grid_y).astype(np.int64)
    minimum_x: int = int(cell_x.min())
    minimum_y: int = int(cell_y.min())
    lattice: np.ndarray = np.random.default_rng(seed & terrain_noise.HASH_MASK).uniform(
        -1, 1, (int(cell_y.max()) - minimum_y + 2, int(cell_x.max()) - minimum_x + 2))
    fraction_x: np.ndarray = grid_x - cell_x
    fraction_y: np.ndarray = grid_y - cell_y
    blend_x: np.ndarray = fraction_x ** 2 * (terrain_noise.SMOOTH_CUBIC - terrain_noise.SMOOTH_QUADRATIC * fraction_x)
    blend_y: np.ndarray = fraction_y ** 2 * (terrain_noise.SMOOTH_CUBIC - terrain_noise.SMOOTH_QUADRATIC * fraction_y)
    cell_x = cell_x - minimum_x
    cell_y = cell_y - minimum_y
    lower: np.ndarray = lattice[cell_y, cell_x] * (1 - blend_x) + lattice[cell_y, cell_x + 1] * blend_x
    upper: np.ndarray = lattice[cell_y + 1, cell_x] * (1 - blend_x) + lattice[cell_y + 1, cell_x + 1] * blend_x
    return lower * (1 - blend_y) + upper * blend_y

