"""The water layer's learned profile: what a land map's ponds, channels and pond shores look like, in numbers.

Owns WaterProfile and measuring it from a heightfield, its water level, its ground paint and its vehicle codes: wet
ground splits into ponds (closed basins) and channels (long thin beds, or water running off the map edge), and ponds
are read for how shallow they are, how their shore slots cover the ring round them and how their water is coded.
It also measures a channel
centreline's course (measure_channel_course: its bends and its longest straight reach) for callers holding one, and
the straight reaches of any line (canyon_generator and canyon_measurements read canyon centrelines and rims), and how
river ribbons lie on the ground (measure_ribbon_profile, for tededit.agent.draped_streams). It
does not read documents or games (census.measure_layer_profiles calls it), generate water
(tededit.agent.tools_water.sink_ponds) or judge it (census).
"""
from __future__ import annotations

from collections import Counter
import math
from dataclasses import dataclass, replace
from pathlib import PurePath

import numpy as np

from tededit import shaping, slope_map, slope_rule
from . import relief_raster

HECTARE_SQUARE_WORLD = 10_000.0
SQUARE_KILOMETRE_SQUARE_WORLD = 1_000_000.0
# Wet specks smaller than this are puddles left by flat ground a hair under the table, not ponds or channels.
MIN_WET_COMPONENT_HECTARES = 0.4
# A component's elongation is its area over the square of its widest point: a disc measures 0.79, shipped Endor
# ponds 1.0-3.2, Corellia, Saleucami and Dantooine channels 5.5-8.9.
CHANNEL_MIN_ELONGATION_RATIO = 4.5
POND_AREA_PERCENTILES: tuple[float, float] = (10.0, 90.0)
CHANNEL_WIDTH_PERCENTILES: tuple[float, float] = (10.0, 90.0)
# Shores are read on dry playable ground this close to a pond, slope and paint alike.
SHORE_RING_WORLD = 60.0
# The pond bed slot is the most common texture under the water (shipped Endor: Mud on 79% of pond beds). A shore
# slot is a texture this much more common on the shore ring than on the playable area, holding at least this share
# of the ring (shipped Endor: Mud 4.5x and Sand 1.4x).
SHORE_SLOT_MIN_ENRICHMENT_RATIO = 1.3
SHORE_SLOT_MIN_RING_SHARE = 0.05
# A pond cell this little under the table is shallow (pond_shallow_share): shipped Endor keeps 13-22% of each pond's
# cells there, the rest falling steeply to its depth.
POND_SHALLOW_DEPTH_WORLD = 5.0
# Each shore slot's cover is read in bands this wide out from the water to SHORE_RING_WORLD (shore_cover).
SHORE_COVER_BAND_WORLD = 20.0
# Pond water's vehicle codes are read in these (over, up to) depth bands (wet_blocked_shares): shipped Endor blocks 71%
# of its slope-Clear wet cells 0-5 deep, 85% 5-15 deep and 92% deeper.
WET_BLOCKED_DEPTH_BANDS_WORLD: tuple[tuple[float, float], ...] = ((0.0, 5.0), (5.0, 15.0), (15.0, math.inf))
# Rock on a shore comes from the slope paint rules (the paint layer), not from the water layer.
ROCK_TEXTURE_NAME_PARTS: tuple[str, ...] = ("rock", "cliff")
# A pond is interior when its centre lies within this share of the playable half-extent of the middle on both axes
#.
INTERIOR_HALF_EXTENT_RATIO = 0.4
# A channel course is read on its centreline resampled at the spacing of shipped river track control points (Naboo,
# Bothawui and Dantooine medians 139-203 world units), so a dense carved curve's small wiggles do not count as bends.
COURSE_SAMPLE_SPACING_WORLD = 200.0
# The median excursion over chord of the six shipped natural river tracks of at least 600 world units (Naboo four,
# Bothawui, Dantooine: 0.13-0.34 by measure_channel_course): the bend size for a river whose planet reference holds no
# river track (Endor, for one).
NATURAL_RIVER_EXCURSION_CHORD_RATIO = 0.22
# A straight reach is a stretch of centreline whose every point stays within this distance of the reach's own chord,
# read on the centreline resampled every STRAIGHT_REACH_SAMPLE_SPACING_WORLD (one height cell, so carved wiggles count).
STRAIGHT_REACH_TOLERANCE_WORLD = 20.0
STRAIGHT_REACH_SAMPLE_SPACING_WORLD = shaping.CELL
# Ceiling for a natural river's longest straight reach: those six shipped tracks measure 462-696 world units (Naboo
# 533/696/632/657, Bothawui 462, Dantooine 575), 4-11 track widths. an earlier run carved river held a 1,097-unit ruler reach.
MAX_NATURAL_STRAIGHT_REACH_WORLD = 700.0
# A river ribbon (measure_ribbon_profile) is read at points this far apart along its track, its widths at these
# percentiles, and its swale as the ground this far out on both sides over the ground under it (shipped Dantooine
# 5, 13 and 18: a shallow trough, not a walled bed).
RIBBON_SAMPLE_SPACING_WORLD = shaping.CELL
RIBBON_WIDTH_PERCENTILES: tuple[float, float, float] = (10.0, 50.0, 90.0)
RIBBON_SWALE_OFFSETS_WORLD: tuple[float, ...] = (40.0, 80.0, 200.0)


@dataclass(frozen=True)
class WaterProfile:
    """One land map's water layer; a dry map measures zero ponds, no shore slots and no channels.

    The whole map's share below the water table is the terrain metric water_bed_share; pond_bed_share is the ponds'
    part of it, named apart so the two census metrics never collide."""
    pond_count_per_km2: float                       # ponds touching the playable area, per playable square km
    pond_area_hectares: tuple[float, float]         # POND_AREA_PERCENTILES of pond areas; (0, 0) without ponds
    pond_depth_world: float                         # median depth of a pond's deepest point below the table
    shore_slope_degrees: float                      # median slope of dry ground within SHORE_RING_WORLD
    shore_slots: tuple[str, ...]                    # pond bed texture, then textures enriched on the shore ring
    interior_pond_share: float                      # share of ponds centred in the inner INTERIOR_HALF_EXTENT_RATIO
    pond_bed_share: float                           # share of the whole map inside ponds
    channel_width_world: tuple[float, float] | None  # CHANNEL_WIDTH_PERCENTILES of channel widths; None without
    pond_shallow_share: float = 0.0                 # share of pond cells less than POND_SHALLOW_DEPTH_WORLD deep
    # Per shore slot: its share of the dry ring in each SHORE_COVER_BAND_WORLD band out from the water.
    shore_cover: tuple[tuple[str, tuple[float, ...]], ...] = ()
    # Per WET_BLOCKED_DEPTH_BANDS_WORLD band: share of the pond cells the slope rule calls Clear that are coded
    # anything but Clear (Steep or Water); () when measured without passability.
    wet_blocked_shares: tuple[float, ...] = ()


DRY_WATER_PROFILE = WaterProfile(0.0, (0.0, 0.0), 0.0, 0.0, (), 0.0, 0.0, None)


@dataclass(frozen=True)
class RibbonTrack:
    """One river track as measure_ribbon_profile reads it: its points (n, 3) in world units, its point widths and its
    z_adjust (how far the game lifts the ribbon over its points)."""
    points_world: np.ndarray
    widths_world: tuple[float, ...]
    lift_world: float


@dataclass(frozen=True)
class RibbonProfile:
    """How a map's river ribbons lie on the ground, over all its river tracks (shipped Dantooine: 44/44/122 wide,
    swale 5/13/18, Clear under 91% of the ribbon, lift 2)."""
    width_world: tuple[float, float, float]         # RIBBON_WIDTH_PERCENTILES of the point widths
    swale_depths_world: tuple[float, ...]           # median shoulder rise at each RIBBON_SWALE_OFFSETS_WORLD
    clear_share: float                              # share of ribbon samples on slope_rule.CLEAR ground
    lift_world: float                               # median z_adjust


def _sample_ribbon_centreline(points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The track's (x, y) every RIBBON_SAMPLE_SPACING_WORLD and the unit left normal there."""
    xy: np.ndarray = points_world[:, :2]
    arc_world: np.ndarray = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))))
    along_world: np.ndarray = np.arange(0.0, arc_world[-1], RIBBON_SAMPLE_SPACING_WORLD)
    samples: np.ndarray = np.stack([np.interp(along_world, arc_world, xy[:, axis]) for axis in (0, 1)], axis=1)
    tangent: np.ndarray = np.gradient(samples, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), np.finfo(float).tiny)
    return samples, np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)


def measure_ribbon_profile(tracks: list[RibbonTrack], heights_world: np.ndarray,
                           passability: np.ndarray) -> RibbonProfile | None:
    """The ribbon profile of tracks laid over heights_world and passability; None without a track two samples long."""
    from tededit.terrain import sample_heights  # deferred: terrain imports the model stack this pure module avoids

    widths_world: list[float] = []
    lifts_world: list[float] = []
    rises_world: list[list[np.ndarray]] = [[] for _ in RIBBON_SWALE_OFFSETS_WORLD]
    codes: list[np.ndarray] = []
    for track in tracks:
        samples, normals = _sample_ribbon_centreline(track.points_world)
        if len(samples) < 2:
            continue
        widths_world.extend(track.widths_world)
        lifts_world.append(track.lift_world)
        centre_world: np.ndarray = sample_heights(heights_world, samples[:, 0], samples[:, 1])
        for index, offset_world in enumerate(RIBBON_SWALE_OFFSETS_WORLD):
            left: np.ndarray = samples + normals * offset_world
            right: np.ndarray = samples - normals * offset_world
            shoulders_world: np.ndarray = (sample_heights(heights_world, left[:, 0], left[:, 1])
                                           + sample_heights(heights_world, right[:, 0], right[:, 1])) / 2
            rises_world[index].append(shoulders_world - centre_world)
        cells: np.ndarray = np.rint(samples / shaping.CELL).astype(np.intp)
        rows: np.ndarray = np.clip(cells[:, 1], 0, passability.shape[0] - 1)
        cols: np.ndarray = np.clip(cells[:, 0], 0, passability.shape[1] - 1)
        codes.append(passability[rows, cols])
    if not codes:
        return None
    low_world, middle_world, high_world = (float(value) for value in
                                           np.percentile(widths_world, RIBBON_WIDTH_PERCENTILES))
    return RibbonProfile(
        width_world=(low_world, middle_world, high_world),
        swale_depths_world=tuple(float(np.median(np.concatenate(rises))) for rises in rises_world),
        clear_share=float(np.mean(np.concatenate(codes) == slope_rule.CLEAR)),
        lift_world=float(np.median(lifts_world)))


@dataclass(frozen=True)
class WetComponents:
    """Wet ground split by component: ponds and channels as masks, plus each pond's own mask."""
    ponds: np.ndarray
    channels: np.ndarray
    pond_masks: tuple[np.ndarray, ...]


def _touches_map_edge(component: np.ndarray) -> bool:
    return bool(component[0].any() or component[-1].any() or component[:, 0].any() or component[:, -1].any())


def split_wet_components(wet: np.ndarray, playable: np.ndarray) -> WetComponents:
    """Wet components that reach the playable area, split into closed basins (ponds) and channels."""
    min_cells: float = MIN_WET_COMPONENT_HECTARES * HECTARE_SQUARE_WORLD / shaping.CELL ** 2
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(wet)
    # Distance to dry ground is each wet cell's half width; one transform serves every component.
    half_width_cells: np.ndarray = relief_raster.measure_distance_cells(~wet)
    ponds: np.ndarray = np.zeros(wet.shape, dtype=bool)
    channels: np.ndarray = np.zeros(wet.shape, dtype=bool)
    pond_masks: list[np.ndarray] = []
    for label in range(1, count + 1):
        component: np.ndarray = labels == label
        cells: int = int(component.sum())
        if cells < min_cells or not (component & playable).any():
            continue
        widest_cells: float = 2.0 * float(half_width_cells[component].max())
        is_long: bool = cells / widest_cells ** 2 >= CHANNEL_MIN_ELONGATION_RATIO
        if is_long or _touches_map_edge(component):
            channels |= component
            continue
        ponds |= component
        pond_masks.append(component)
    return WetComponents(ponds, channels, tuple(pond_masks))


def build_inner_mask(playable: np.ndarray) -> np.ndarray:
    """Vertices within INTERIOR_HALF_EXTENT_RATIO of the playable half-extents of its middle, on both axes."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(playable)
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    grid_rows, grid_cols = np.indices(playable.shape)
    half_rows: float = (rows.max() - rows.min()) / 2
    half_cols: float = (cols.max() - cols.min()) / 2
    return ((np.abs(grid_rows - (rows.min() + rows.max()) / 2) <= INTERIOR_HALF_EXTENT_RATIO * half_rows)
            & (np.abs(grid_cols - (cols.min() + cols.max()) / 2) <= INTERIOR_HALF_EXTENT_RATIO * half_cols))


def _is_interior(component: np.ndarray, inner: np.ndarray) -> bool:
    """True when the component's centre lies in the inner mask (build_inner_mask)."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(component)
    return bool(inner[int(round(rows.mean())), int(round(cols.mean()))])


def _texture_key(name: str) -> str:
    return PurePath(name).stem.casefold()


def _is_rock(key: str) -> bool:
    return any(part in key for part in ROCK_TEXTURE_NAME_PARTS)


def measure_shore_slots(layers: np.ndarray, layer_names: tuple[str, ...], bed: np.ndarray, ring: np.ndarray,
                        playable: np.ndarray, distance_world: np.ndarray) -> tuple[str, ...]:
    """The pond bed's most common texture, then textures enriched on the shore ring (SHORE_SLOT_MIN_ENRICHMENT_RATIO)
    nearest the water first; rock is never a shore slot.

    Slots are grouped by texture name, since a map may load one texture into several slots."""
    names_by_key: dict[str, str] = {}
    for name in layer_names:
        if name:
            names_by_key.setdefault(_texture_key(name), name)
    slot_keys: np.ndarray = np.asarray([_texture_key(name) for name in layer_names] or [""])
    bed_keys: np.ndarray = slot_keys[np.clip(layers[bed], 0, len(slot_keys) - 1)]
    ring_keys: np.ndarray = slot_keys[np.clip(layers[ring], 0, len(slot_keys) - 1)]
    playable_keys: np.ndarray = slot_keys[np.clip(layers[playable], 0, len(slot_keys) - 1)]
    bed_counts: Counter[str] = Counter(key for key in bed_keys.tolist() if key in names_by_key and not _is_rock(key))
    bed_slots: list[str] = [names_by_key[key] for key, _ in bed_counts.most_common(1)]
    ring_distances_world: np.ndarray = distance_world[ring]
    enriched: list[tuple[float, str]] = []
    for key, name in names_by_key.items():
        on_ring: np.ndarray = ring_keys == key
        ring_share: float = float(on_ring.mean()) if on_ring.size else 0.0
        is_enriched: bool = ring_share >= SHORE_SLOT_MIN_ENRICHMENT_RATIO * float(np.mean(playable_keys == key))
        is_shore_slot: bool = (not _is_rock(key) and name not in bed_slots
                               and ring_share >= SHORE_SLOT_MIN_RING_SHARE and is_enriched)
        if not is_shore_slot:
            continue
        enriched.append((float(ring_distances_world[on_ring].mean()), name))
    return tuple(bed_slots) + tuple(name for _, name in sorted(enriched))


def measure_shore_cover(layers: np.ndarray, layer_names: tuple[str, ...], shore_slots: tuple[str, ...],
                        ring: np.ndarray, distance_world: np.ndarray) -> tuple[tuple[str, tuple[float, ...]], ...]:
    """Each shore slot's share of the ring's cells in every SHORE_COVER_BAND_WORLD band out from the water, slots
    grouped by texture name as measure_shore_slots groups them; a band without ring cells reads 0."""
    slot_keys: np.ndarray = np.asarray([_texture_key(name) for name in layer_names] or [""])
    cell_keys: np.ndarray = slot_keys[np.clip(layers, 0, len(slot_keys) - 1)]
    band_count: int = round(SHORE_RING_WORLD / SHORE_COVER_BAND_WORLD)
    bands: list[np.ndarray] = [ring & (distance_world > index * SHORE_COVER_BAND_WORLD)
                               & (distance_world <= (index + 1) * SHORE_COVER_BAND_WORLD) for index in range(band_count)]
    cover: list[tuple[str, tuple[float, ...]]] = []
    for name in shore_slots:
        on_slot: np.ndarray = cell_keys == _texture_key(name)
        cover.append((name, tuple(float(on_slot[band].mean()) if band.any() else 0.0 for band in bands)))
    return tuple(cover)


def measure_wet_blocked_shares(heights_world: np.ndarray, ponds: np.ndarray, water_level_world: float,
                               passability: np.ndarray) -> tuple[float, ...]:
    """Per WET_BLOCKED_DEPTH_BANDS_WORLD band, the share of pond cells the slope rule alone calls Clear that are
    stored with any other code; a band without such cells reads 0."""
    is_slope_clear: np.ndarray = slope_rule.slope_plane_world(heights_world) < slope_map.threshold_degrees()
    depths_world: np.ndarray = water_level_world - heights_world
    shares: list[float] = []
    for low_world, high_world in WET_BLOCKED_DEPTH_BANDS_WORLD:
        judged: np.ndarray = ponds & is_slope_clear & (depths_world > low_world) & (depths_world <= high_world)
        shares.append(float(np.mean(passability[judged] != slope_rule.CLEAR)) if judged.any() else 0.0)
    return tuple(shares)


@dataclass(frozen=True)
class ChannelCourse:
    """How a channel centreline bends: arc over chord, its farthest point from the chord over the chord, and the
    length of its longest straight reach (STRAIGHT_REACH_TOLERANCE_WORLD)."""
    chord_world: float
    sinuosity_ratio: float
    excursion_chord_ratio: float
    longest_straight_reach_world: float


def _resample_polyline(points_world: np.ndarray, spacing_world: float) -> np.ndarray:
    arc_world: np.ndarray = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points_world, axis=0), axis=1))))
    sample_count: int = max(2, round(arc_world[-1] / spacing_world) + 1)
    along_world: np.ndarray = np.linspace(0.0, arc_world[-1], sample_count)
    return np.column_stack((np.interp(along_world, arc_world, points_world[:, 0]),
                            np.interp(along_world, arc_world, points_world[:, 1])))


def _measure_reach_end_index(samples: np.ndarray, start_index: int, tolerance_world: float) -> int:
    """The last sample a straight reach from start_index can run to: the reach grows one sample at a time and stops
    before the first end whose chord leaves a sample between farther than tolerance_world away."""
    # Matching ends are searched in windows that start at the first end with a sample between and double until one
    # breaks, so a long reach costs a few windows, not one per sample.
    window_count: int = 2
    while True:
        ahead: np.ndarray = samples[start_index:start_index + window_count + 1] - samples[start_index]
        chord_lengths_world: np.ndarray = np.linalg.norm(ahead, axis=1)
        # deviations_world[end, between]: distance of sample `between` from the chord to sample `end`.
        crosses: np.ndarray = np.abs(ahead[:, None, 0] * ahead[None, :, 1] - ahead[:, None, 1] * ahead[None, :, 0])
        deviations_world: np.ndarray = crosses / np.maximum(chord_lengths_world, np.finfo(float).tiny)[:, None]
        is_between: np.ndarray = np.tri(len(ahead), dtype=bool)
        worst_world: np.ndarray = np.where(is_between, deviations_world, 0.0).max(axis=1)
        broken: np.ndarray = np.flatnonzero(worst_world[1:] > tolerance_world)
        if broken.size:
            return start_index + int(broken[0])
        if start_index + window_count >= len(samples) - 1:
            return len(samples) - 1
        window_count *= 2


@dataclass(frozen=True)
class StraightReach:
    """The longest straight stretch of a centreline: where it starts and ends, and its chord length."""
    start_world: tuple[float, float]
    end_world: tuple[float, float]
    length_world: float


def find_longest_straight_reach(points_world: np.ndarray,
                                tolerance_world: float = STRAIGHT_REACH_TOLERANCE_WORLD) -> StraightReach:
    """The longest stretch of the centreline (n, 2) that stays within tolerance_world of its own chord, at any
    heading."""
    samples: np.ndarray = _resample_polyline(np.asarray(points_world, dtype=np.float64),
                                             STRAIGHT_REACH_SAMPLE_SPACING_WORLD)
    longest_start_index: int = 0
    longest_end_index: int = 0
    longest_world: float = 0.0
    for start_index in range(len(samples) - 1):
        end_index: int = _measure_reach_end_index(samples, start_index, tolerance_world)
        length_world: float = float(np.linalg.norm(samples[end_index] - samples[start_index]))
        if length_world > longest_world:
            longest_start_index, longest_end_index, longest_world = start_index, end_index, length_world
        # Reaches from later starts end at the same last sample at best, so they are shorter.
        if end_index == len(samples) - 1:
            break
    start_x, start_y = samples[longest_start_index].tolist()
    end_x, end_y = samples[longest_end_index].tolist()
    return StraightReach((start_x, start_y), (end_x, end_y), longest_world)


def measure_longest_straight_reach_world(points_world: np.ndarray) -> float:
    """The chord length of find_longest_straight_reach."""
    return find_longest_straight_reach(points_world).length_world


def measure_straight_reach_lengths_world(points_world: np.ndarray, tolerance_world: float) -> np.ndarray:
    """Chord lengths of straight reaches laid end to end along the line (n, 2): each runs as far as it stays within
    tolerance_world of its chord, and the next starts where it ended."""
    samples: np.ndarray = _resample_polyline(np.asarray(points_world, dtype=np.float64),
                                             STRAIGHT_REACH_SAMPLE_SPACING_WORLD)
    lengths_world: list[float] = []
    start_index: int = 0
    while start_index < len(samples) - 1:
        end_index: int = _measure_reach_end_index(samples, start_index, tolerance_world)
        lengths_world.append(float(np.linalg.norm(samples[end_index] - samples[start_index])))
        start_index = end_index
    return np.asarray(lengths_world)


def measure_channel_course(points_world: np.ndarray) -> ChannelCourse:
    """The course of a channel centreline (n, 2), its bends read at COURSE_SAMPLE_SPACING_WORLD; a closed or
    single-point line has chord 0 and measures as straight."""
    course: np.ndarray = _resample_polyline(np.asarray(points_world, dtype=np.float64), COURSE_SAMPLE_SPACING_WORLD)
    chord: np.ndarray = course[-1] - course[0]
    chord_world: float = float(np.linalg.norm(chord))
    longest_reach_world: float = measure_longest_straight_reach_world(points_world)
    if chord_world == 0.0:
        return ChannelCourse(0.0, 1.0, 0.0, longest_reach_world)
    arc_world: float = float(np.linalg.norm(np.diff(course, axis=0), axis=1).sum())
    offsets: np.ndarray = course - course[0]
    excursion_world: float = float(np.max(np.abs(offsets[:, 0] * chord[1] - offsets[:, 1] * chord[0]))) / chord_world
    return ChannelCourse(chord_world, arc_world / chord_world, excursion_world / chord_world, longest_reach_world)


def _measure_channel_widths_world(channels: np.ndarray, playable: np.ndarray) -> tuple[float, float] | None:
    in_play: np.ndarray = channels & playable
    if not in_play.any():
        return None
    half_width_cells: np.ndarray = relief_raster.measure_distance_cells(~channels)
    # A channel's width is read across its middle: cells at least as far from the banks as their neighbours.
    middle: np.ndarray = in_play & relief_raster.find_local_maxima(np.where(channels, half_width_cells, 0.0))
    widths_world: np.ndarray = 2.0 * half_width_cells[middle] * shaping.CELL
    # Water over the whole grid has no banks to measure a width between.
    widths_world = widths_world[np.isfinite(widths_world)]
    if not widths_world.size:
        return None
    low_world: float
    high_world: float
    low_world, high_world = (float(value) for value in np.percentile(widths_world, CHANNEL_WIDTH_PERCENTILES))
    return low_world, high_world


def measure_water_profile(heights_world: np.ndarray, playable: np.ndarray, water_level_world: float | None,
                          layers: np.ndarray, layer_names: tuple[str, ...],
                          passability: np.ndarray | None = None) -> WaterProfile:
    """The water layer of a map; water_level_world is None while water does not render (a dry map). Without
    passability the ponds' vehicle codes are not read (wet_blocked_shares ())."""
    if water_level_world is None:
        return DRY_WATER_PROFILE
    wet: np.ndarray = heights_world < water_level_world
    split: WetComponents = split_wet_components(wet, playable)
    channel_widths_world: tuple[float, float] | None = _measure_channel_widths_world(split.channels, playable)
    if not split.pond_masks:
        return replace(DRY_WATER_PROFILE, channel_width_world=channel_widths_world)
    playable_km2: float = float(playable.sum()) * shaping.CELL ** 2 / SQUARE_KILOMETRE_SQUARE_WORLD
    areas_hectares: np.ndarray = np.asarray([mask.sum() for mask in split.pond_masks]) * (
        shaping.CELL ** 2 / HECTARE_SQUARE_WORLD)
    depths_world: list[float] = [water_level_world - float(heights_world[mask].min()) for mask in split.pond_masks]
    distance_world: np.ndarray = relief_raster.measure_distance_cells(split.ponds) * shaping.CELL
    dry_playable: np.ndarray = playable & ~wet
    ring: np.ndarray = dry_playable & (distance_world <= SHORE_RING_WORLD)
    inner: np.ndarray = build_inner_mask(playable)
    slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    area_low: float
    area_high: float
    area_low, area_high = (float(value) for value in np.percentile(areas_hectares, POND_AREA_PERCENTILES))
    shore_slots: tuple[str, ...] = measure_shore_slots(layers, layer_names, split.ponds & playable, ring, playable,
                                                       distance_world)
    pond_depths_world: np.ndarray = water_level_world - heights_world[split.ponds]
    return WaterProfile(
        pond_count_per_km2=len(split.pond_masks) / playable_km2,
        pond_area_hectares=(area_low, area_high),
        pond_depth_world=float(np.median(depths_world)),
        # The ring's median: shipped Endor's ring is half lowland and a quarter massif flank (slope quartiles 0.5, 7.9,
        # 37 degrees), and its mean of 18.1 cut every generated pond into a crater.
        shore_slope_degrees=float(np.median(slopes_degrees[ring])) if ring.any() else 0.0,
        shore_slots=shore_slots,
        interior_pond_share=float(np.mean([_is_interior(mask, inner) for mask in split.pond_masks])),
        pond_bed_share=float(split.ponds.mean()),
        channel_width_world=channel_widths_world,
        pond_shallow_share=float(np.mean(pond_depths_world < POND_SHALLOW_DEPTH_WORLD)),
        shore_cover=measure_shore_cover(layers, layer_names, shore_slots, ring, distance_world),
        wet_blocked_shares=(measure_wet_blocked_shares(heights_world, split.ponds, water_level_world, passability)
                            if passability is not None else ()))
