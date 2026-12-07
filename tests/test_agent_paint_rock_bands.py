"""Rock and border paint by slope band: paint_from_reference paints rock to the reference's share
of each slope band, moving the rock held ground would have carried to the next gentler band beside existing rock, and
paints the border from the reference border's own band shares. Rock bodies: rock textures split by depth
into the body and flat rock topped up on heap tops. Synthetic slope grids; no game needed.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from tededit import openness, shaping
from tededit.agent.authoring import paint_profile, relief_raster
from tededit.agent import tools_paint_reference
from tededit.agent.layer_profiles import PaintProfile

SIDE_CELLS = 100
GENTLE_DEGREES = 5.0
MIDDLE_DEGREES = 20.0
STEEP_DEGREES = 40.0
# Bands of paint_profile.PAINT_SLOPE_BAND_EDGES_DEGREES the slopes above fall in.
GENTLE_BAND = 0
MIDDLE_BAND = 2
STEEP_BAND = 4
BAND_COUNT = len(paint_profile.PAINT_SLOPE_BAND_EDGES_DEGREES) - 1
MIDDLE_COLUMNS = slice(50, 75)
STEEP_COLUMNS = slice(75, 100)
HELD_STEEP_COLUMNS = slice(80, 100)
# Two 25 ha massifs side by side in the steep columns (a 100 x 12 or 13 cell strip each); the upper one ranks steeper.
LOWER_MASSIF_COLUMNS = slice(75, 88)
UPPER_MASSIF_COLUMNS = slice(88, 100)
STEEPER_JITTER_DEGREES = 1.0
# Floor rounding of each massif's quota.
MASSIF_SHARE_TOLERANCE_RATIO = 0.01
# Brief D's acceptance: the play rock share within this ratio of the reference's.
MIN_REFERENCE_SHARE_RATIO = 0.9
BLOB_CENTRE_CELLS = (50, 50)
BLOB_RADIUS_CELLS = 8
GENTLE_ROCK_RATIO = 0.1
# Small enough for the gentle rock to fit within BAND_ROCK_REACH_WORLD of the steep blob.
RIM_ROCK_RATIO = 0.02
MIDDLE_ROCK_RATIO = 0.5
STEEP_ROCK_RATIO = 1.0
CAPPED_ROCK_SHARE_RATIO = 0.3
BORDER_WIDTH_CELLS = 20
PLAY_ROCK_RATIO = 0.3
BORDER_ROCK_RATIO = 0.85
BORDER_PATCH_RATIO = 0.25
# The dithered rock rim (ROCK_BLEND_WORLD) moves a region's rock share by about this much.
RIM_SHARE_TOLERANCE = 0.05
SEED = 3
# A 40x40-cell piece is 64 ha and a 1x10 sliver 0.4 ha, against a 1.44 ha target median (floor 0.72 ha).
SLIVER_TARGET_P50_HECTARES = 1.44
LARGE_PIECE_CELLS = slice(10, 50)
SLIVER_ROW = 80
SLIVER_COLUMNS = slice(10, 20)
# Flat rock: a fifth of the rock in the shared-out test, with a gentle rock texture banded at 15-30 degrees.
FLAT_ROCK_COLUMNS = slice(0, 15)
GENTLE_ROCK_BAND_DEGREES = (15.0, 30.0)
STEEP_ROCK_BAND_DEGREES = (30.0, 60.0)
GENTLE_ROCK_WEIGHT = 0.1
STEEP_ROCK_WEIGHT = 0.2
BASE = "W_GrndMoss00.tga"
ROCK = "W_TempRockGrn02.TGA"
PATCH = "W_Forest_Grass00.tga"
GENTLE_ROCK = "W_Mud00.tga"
SLOTS: dict[str, int] = {BASE: 0, ROCK: 1, PATCH: 2, GENTLE_ROCK: 3}
# Rock bodies: a square rock field whose rim texture holds RIM_TEXTURE_SHARES of each depth band (rim to core) and
# the core texture the rest, as Tatooine's light W_TatRock02 and dark W_TatRock01 do (0.12 dark at the rim, 0.54 deep).
BODY_CELLS = slice(20, 80)
RIM_TEXTURE_SHARES: tuple[float, ...] = (0.88, 0.79, 0.57, 0.46)
# the core texture's share past 4 cells at least twice its rim share.
MIN_CORE_DEEP_TO_RIM_RATIO = 2.0
DEPTH_SHARE_TOLERANCE = 0.02
# A heap: a cone of HEAP_SLOPE_DEGREES flanks round a flat top HEAP_TOP_RADIUS_CELLS in radius, rock on its flanks only;
# the reference keeps FLAT_ROCK_SHARE_RATIO of its rock under 10 degrees.
HEAP_CENTRE_CELLS = 50
HEAP_TOP_RADIUS_CELLS = 6
HEAP_FOOT_RADIUS_CELLS = 16
HEAP_SLOPE_DEGREES = 30.0
FLAT_ROCK_SHARE_RATIO = 0.25
FLAT_SHARE_TOLERANCE = 0.01
# Flat rock that favours ground well above its local trend (the last two paint_profile relative height bins).
HIGH_GROUND_LOG_RATIOS: tuple[float, ...] = (-1.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0)
HIGH_GROUND_CORRELATION = 0.4


def _ratios(by_band: dict[int, float]) -> tuple[float, ...]:
    return tuple(by_band.get(band, 0.0) for band in range(BAND_COUNT))


def _column_slopes() -> np.ndarray:
    slopes_degrees: np.ndarray = np.full((SIDE_CELLS, SIDE_CELLS), GENTLE_DEGREES)
    slopes_degrees[:, MIDDLE_COLUMNS] = MIDDLE_DEGREES
    slopes_degrees[:, STEEP_COLUMNS] = STEEP_DEGREES
    return slopes_degrees


def test_rock_share_reaches_reference_with_held_banks() -> None:
    """Held banks cover most of the steep band; their rock moves down a band instead of being lost."""
    slopes_degrees: np.ndarray = _column_slopes()
    region: np.ndarray = np.ones(slopes_degrees.shape, dtype=bool)
    paintable: np.ndarray = region.copy()
    paintable[:, HELD_STEEP_COLUMNS] = False
    ratios: tuple[float, ...] = _ratios({GENTLE_BAND: GENTLE_ROCK_RATIO, MIDDLE_BAND: MIDDLE_ROCK_RATIO,
                                         STEEP_BAND: STEEP_ROCK_RATIO})
    bands: np.ndarray = paint_profile.find_slope_bands(slopes_degrees)
    reference_share: float = sum(ratios[band] * float(np.mean(bands == band)) for band in range(BAND_COUNT))
    rock: np.ndarray = tools_paint_reference.choose_band_rock(region, paintable, np.zeros_like(region),
                                                               slopes_degrees, slopes_degrees, ratios, None)
    assert not (rock & ~paintable).any()
    assert rock.mean() >= MIN_REFERENCE_SHARE_RATIO * reference_share
    assert rock.mean() <= reference_share
    # The moved rock fills the middle band before reaching the gentle one.
    assert rock[:, MIDDLE_COLUMNS].all()


def test_gentle_band_rock_sits_beside_steep_rock() -> None:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_CELLS, SIDE_CELLS))
    steep: np.ndarray = np.hypot(rows - BLOB_CENTRE_CELLS[0], columns - BLOB_CENTRE_CELLS[1]) <= BLOB_RADIUS_CELLS
    slopes_degrees: np.ndarray = np.where(steep, STEEP_DEGREES, GENTLE_DEGREES)
    region: np.ndarray = np.ones(steep.shape, dtype=bool)
    ratios: tuple[float, ...] = _ratios({GENTLE_BAND: RIM_ROCK_RATIO, STEEP_BAND: STEEP_ROCK_RATIO})
    rock: np.ndarray = tools_paint_reference.choose_band_rock(region, region, np.zeros_like(region), slopes_degrees,
                                                               slopes_degrees, ratios, None)
    assert rock[steep].all()
    gentle_rock: np.ndarray = rock & ~steep
    assert gentle_rock.sum() == round(RIM_ROCK_RATIO * np.count_nonzero(~steep))
    # The gentle quota fits inside the reach, so none of it is scattered over the open ground.
    assert openness.chamfer(steep)[gentle_rock].max() <= tools_paint_reference.BAND_ROCK_REACH_WORLD


def test_massif_share_leaves_no_massif_bare() -> None:
    """Two massifs in the steep band, one jittered a little steeper: steepest-first gives all the half quota to it;
    shared by massif, each takes its half."""
    slopes_degrees: np.ndarray = np.full((SIDE_CELLS, SIDE_CELLS), GENTLE_DEGREES)
    slopes_degrees[:, STEEP_COLUMNS] = STEEP_DEGREES
    jittered_degrees: np.ndarray = slopes_degrees.copy()
    massif_labels: np.ndarray = np.zeros(slopes_degrees.shape, dtype=int)
    massif_labels[:, LOWER_MASSIF_COLUMNS] = 1
    massif_labels[:, UPPER_MASSIF_COLUMNS] = 2
    jittered_degrees[:, UPPER_MASSIF_COLUMNS] += STEEPER_JITTER_DEGREES
    region: np.ndarray = np.ones(slopes_degrees.shape, dtype=bool)
    ratios: tuple[float, ...] = _ratios({STEEP_BAND: MIDDLE_ROCK_RATIO})
    steepest_first: np.ndarray = tools_paint_reference.choose_band_rock(
        region, region, np.zeros_like(region), slopes_degrees, jittered_degrees, ratios, None)
    assert tools_paint_reference.has_bare_massif(steepest_first, massif_labels)
    shared: np.ndarray = tools_paint_reference.choose_band_rock(
        region, region, np.zeros_like(region), slopes_degrees, jittered_degrees, ratios, None, massif_labels)
    assert shared.sum() == steepest_first.sum()
    assert not tools_paint_reference.has_bare_massif(shared, massif_labels)
    assert shared[massif_labels == 1].mean() == pytest.approx(MIDDLE_ROCK_RATIO, abs=MASSIF_SHARE_TOLERANCE_RATIO)


def _border_profile() -> PaintProfile:
    lows: list[float] = [low for low, _high in paint_profile.list_slope_bands()]
    highs: list[float] = [high for _low, high in paint_profile.list_slope_bands()]
    play_ratios: tuple[float, ...] = _ratios({STEEP_BAND: PLAY_ROCK_RATIO})
    border_rock: tuple[float, ...] = _ratios({STEEP_BAND: BORDER_ROCK_RATIO})
    border_patch: tuple[float, ...] = _ratios({STEEP_BAND: BORDER_PATCH_RATIO})
    return PaintProfile(
        slot_shares=((BASE, 0.6), (ROCK, 0.3), (PATCH, 0.1)), slot_luminance=(),
        slot_slope_bands=((BASE, 0.0, 90.0), (ROCK, 20.0, 60.0), (PATCH, 0.0, 90.0)),
        slot_carriers=((BASE, paint_profile.CARRIER_BASE), (ROCK, paint_profile.CARRIER_ROCK),
                       (PATCH, paint_profile.CARRIER_PATCH)),
        edge_carrier_shares={carrier: 0.0 for carrier in paint_profile.EDGE_CARRIERS}, patch_area_hectares=(0.0, 0.0),
        base_slot=BASE, trail_slot=None, plate_slot=None, edge_raggedness_ratio=2.0,
        rock_band_ratios=tuple(zip(lows, highs, play_ratios)),
        border_band_shares=(tuple((ROCK, low, high, share) for low, high, share in zip(lows, highs, border_rock))
                            + tuple((PATCH, low, high, share) for low, high, share in zip(lows, highs, border_patch))))


def test_border_paint_follows_reference_border() -> None:
    """The border takes the reference border's rock share, not the play area's (Endor's border 0.85 rock,
    the session's 0.32 under the play area's rule)."""
    slopes_degrees: np.ndarray = np.full((SIDE_CELLS, SIDE_CELLS), STEEP_DEGREES)
    playable: np.ndarray = np.zeros(slopes_degrees.shape, dtype=bool)
    playable[BORDER_WIDTH_CELLS:-BORDER_WIDTH_CELLS, BORDER_WIDTH_CELLS:-BORDER_WIDTH_CELLS] = True
    layers: np.ndarray = np.zeros(slopes_degrees.shape, dtype=np.int16)
    profile: PaintProfile = _border_profile()
    tools_paint_reference.paint_rock(layers, np.ones_like(playable), playable, slopes_degrees, profile, SLOTS, SEED,
                                     heights_world=np.zeros(slopes_degrees.shape))
    rock: np.ndarray = layers == SLOTS[ROCK]
    assert rock[~playable].mean() == pytest.approx(BORDER_ROCK_RATIO, abs=RIM_SHARE_TOLERANCE)
    assert rock[playable].mean() == pytest.approx(PLAY_ROCK_RATIO, abs=RIM_SHARE_TOLERANCE)
    patch_count: int = tools_paint_reference.count_border_quota_vertices(profile, PATCH, ~playable, slopes_degrees)
    assert patch_count == round(BORDER_PATCH_RATIO * np.count_nonzero(~playable))


def test_border_band_shares_are_learned_apart_from_the_play_area() -> None:
    slopes_degrees: np.ndarray = _column_slopes()
    border: np.ndarray = np.zeros(slopes_degrees.shape, dtype=bool)
    border[:, STEEP_COLUMNS] = True
    canonical: np.ndarray = np.zeros(slopes_degrees.shape, dtype=np.int16)
    canonical[::2, STEEP_COLUMNS] = SLOTS[ROCK]
    names: tuple[str, ...] = (BASE, ROCK, PATCH)
    rows: tuple[tuple[str, float, float, float], ...] = paint_profile.measure_border_band_shares(
        canonical, border, slopes_degrees, names, [SLOTS[BASE], SLOTS[ROCK], SLOTS[PATCH]])
    steep_low: float = paint_profile.PAINT_SLOPE_BAND_EDGES_DEGREES[STEEP_BAND]
    shares: dict[tuple[str, float], float] = {(name, low): share for name, low, _high, share in rows}
    assert shares[(ROCK, steep_low)] == pytest.approx(0.5)
    assert shares[(BASE, steep_low)] == pytest.approx(0.5)
    assert all(name != PATCH for name, _low, _high, _share in rows)


def test_patch_candidates_drop_pieces_under_the_median_floor() -> None:
    """Forest Grass's open ground was hundreds of slivers, so its patches came out a third of Endor's
    median; pieces under the gate's median floor stay base ground."""
    target: paint_profile.PatchShape = paint_profile.PatchShape(SLIVER_TARGET_P50_HECTARES, 4.0, 1.5)
    candidates: np.ndarray = np.zeros((SIDE_CELLS, SIDE_CELLS), dtype=bool)
    candidates[LARGE_PIECE_CELLS, LARGE_PIECE_CELLS] = True
    candidates[SLIVER_ROW, SLIVER_COLUMNS] = True
    kept: np.ndarray = tools_paint_reference.drop_pieces_under_patch_floor(candidates, target)
    assert kept[LARGE_PIECE_CELLS, LARGE_PIECE_CELLS].all()
    assert not kept[SLIVER_ROW, SLIVER_COLUMNS].any()


def test_band_rock_stops_at_the_reference_share() -> None:
    """A session steeper than the reference fills its steep bands first and takes no more rock than the reference
    share (Felucia's relief-only session read 0.48 rock against 0.38 without the cap)."""
    slopes_degrees: np.ndarray = _column_slopes()
    region: np.ndarray = np.ones(slopes_degrees.shape, dtype=bool)
    ratios: tuple[float, ...] = _ratios({GENTLE_BAND: GENTLE_ROCK_RATIO, MIDDLE_BAND: MIDDLE_ROCK_RATIO,
                                         STEEP_BAND: STEEP_ROCK_RATIO})
    rock: np.ndarray = tools_paint_reference.choose_band_rock(region, region, np.zeros_like(region), slopes_degrees,
                                                               slopes_degrees, ratios, CAPPED_ROCK_SHARE_RATIO)
    assert rock.mean() == pytest.approx(CAPPED_ROCK_SHARE_RATIO)
    assert rock[:, STEEP_COLUMNS].all()
    assert not rock[:, :MIDDLE_COLUMNS.start].any()


def test_flat_band_rock_is_shared_so_every_rock_texture_keeps_its_role() -> None:
    """Band rock reaching flat ground is shared among the rock textures, so none reads as a patch by its median slope
    (the Tatooine session's last rock texture took every flat rock vertex and fell out of rock_texture_share)."""
    slopes_degrees: np.ndarray = _column_slopes()
    rock: np.ndarray = np.zeros(slopes_degrees.shape, dtype=bool)
    for columns in (FLAT_ROCK_COLUMNS, MIDDLE_COLUMNS, STEEP_COLUMNS):
        rock[:, columns] = True
    profile: PaintProfile = replace(_border_profile(),
                                    slot_slope_bands=((GENTLE_ROCK, *GENTLE_ROCK_BAND_DEGREES),
                                                      (ROCK, *STEEP_ROCK_BAND_DEGREES)))
    layers: np.ndarray = np.zeros(slopes_degrees.shape, dtype=np.int16)
    tools_paint_reference.split_rock_textures(layers, rock, slopes_degrees, slopes_degrees, profile,
                                              [GENTLE_ROCK, ROCK], [GENTLE_ROCK_WEIGHT, STEEP_ROCK_WEIGHT], SLOTS,
                                              limits_flat_rock=True)
    assert not (layers[rock] == SLOTS[BASE]).any()
    for texture in (GENTLE_ROCK, ROCK):
        median_degrees: float = float(np.median(slopes_degrees[layers == SLOTS[texture]]))
        assert median_degrees >= paint_profile.ROCK_MIN_MEDIAN_SLOPE_DEGREES, texture


def _depth_profile() -> PaintProfile:
    depth_bands: list[tuple[float, float]] = paint_profile.list_rock_depth_bands()
    depth_shares: tuple[tuple[str, float, float, float], ...] = tuple(
        (texture, low, high, share if texture == ROCK else 1 - share)
        for (low, high), share in zip(depth_bands, RIM_TEXTURE_SHARES) for texture in (ROCK, GENTLE_ROCK))
    return replace(_border_profile(), slot_shares=((BASE, 0.6), (ROCK, 0.2), (GENTLE_ROCK, 0.2)),
                   rock_depth_shares=depth_shares)


def test_rock_splits_by_depth_into_light_rims_and_dark_cores() -> None:
    """Tatooine's dark rock fills the cores of its rock bodies and its light rock their rims; the session
    split rock gentlest slope first, so dark rock held 0.9x its rim share at depth (reference 4.5x)."""
    region: np.ndarray = np.ones((SIDE_CELLS, SIDE_CELLS), dtype=bool)
    rock: np.ndarray = np.zeros_like(region)
    rock[BODY_CELLS, BODY_CELLS] = True
    slopes_degrees: np.ndarray = np.full(region.shape, STEEP_DEGREES)
    draws: np.ndarray = np.random.default_rng(SEED).random(region.shape)
    layers: np.ndarray = np.zeros(region.shape, dtype=np.int16)
    tools_paint_reference.split_rock_by_depth(layers, rock, rock, region, slopes_degrees, draws, _depth_profile(),
                                              [ROCK, GENTLE_ROCK], SLOTS)
    assert np.isin(layers[rock], [SLOTS[ROCK], SLOTS[GENTLE_ROCK]]).all()
    bands: np.ndarray = paint_profile.find_rock_depth_bands(paint_profile.measure_rock_depth_cells(rock, region))
    core_shares: list[float] = [float(np.mean(layers[bands == band] == SLOTS[GENTLE_ROCK]))
                                for band in range(len(RIM_TEXTURE_SHARES))]
    for band, rim_share in enumerate(RIM_TEXTURE_SHARES):
        assert core_shares[band] == pytest.approx(1 - rim_share, abs=DEPTH_SHARE_TOLERANCE)
    assert core_shares[-1] >= MIN_CORE_DEEP_TO_RIM_RATIO * core_shares[0]


def test_flat_rock_follows_the_learned_relative_height() -> None:
    """slope-band rock rings a heap and leaves its top bare (0.01 of flat tops in rock against
    Endor's 0.34); flat rock tops rock up to the reference's flat share, on the heights it favours (here the top)."""
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_CELLS, SIDE_CELLS))
    radius_cells: np.ndarray = np.hypot(rows - HEAP_CENTRE_CELLS, columns - HEAP_CENTRE_CELLS)
    flank_cells: np.ndarray = np.clip(HEAP_FOOT_RADIUS_CELLS - np.maximum(radius_cells, HEAP_TOP_RADIUS_CELLS), 0, None)
    heights_world: np.ndarray = flank_cells * shaping.CELL * math.tan(math.radians(HEAP_SLOPE_DEGREES))
    slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(heights_world)
    rock: np.ndarray = slopes_degrees >= paint_profile.ROCK_FLAT_MAX_SLOPE_DEGREES
    region: np.ndarray = np.ones_like(rock)
    profile: PaintProfile = replace(_border_profile(), rock_flat_share_ratio=FLAT_ROCK_SHARE_RATIO,
                                    rock_flat_height_log_ratios=HIGH_GROUND_LOG_RATIOS,
                                    rock_flat_height_correlation=HIGH_GROUND_CORRELATION)
    added: np.ndarray = tools_paint_reference.choose_flat_rock(rock, region, region, slopes_degrees, heights_world,
                                                               profile, SEED)
    painted: np.ndarray = rock | added
    flat_share: float = float(np.mean(slopes_degrees[painted] < paint_profile.ROCK_FLAT_MAX_SLOPE_DEGREES))
    assert flat_share == pytest.approx(FLAT_ROCK_SHARE_RATIO, abs=FLAT_SHARE_TOLERANCE)
    is_flat: np.ndarray = slopes_degrees < paint_profile.ROCK_FLAT_MAX_SLOPE_DEGREES
    top: np.ndarray = is_flat & (radius_cells < HEAP_TOP_RADIUS_CELLS)
    foot: np.ndarray = is_flat & (radius_cells > HEAP_FOOT_RADIUS_CELLS)
    assert added[top].mean() > added[foot].mean()


def test_capped_band_rock_keeps_every_band() -> None:
    """on relief steeper than the reference the rock cap is reached on the steep bands first, and an earlier run
    forest kept rock off its 10-16 degree ground (0.01 against Endor's 0.30); the band ratios scale down alike."""
    slopes_degrees: np.ndarray = _column_slopes()
    region: np.ndarray = np.ones(slopes_degrees.shape, dtype=bool)
    ratios: tuple[float, ...] = _ratios({MIDDLE_BAND: MIDDLE_ROCK_RATIO, STEEP_BAND: STEEP_ROCK_RATIO})
    scaled: tuple[float, ...] = tools_paint_reference.scale_band_ratios_to_cap(ratios, region, slopes_degrees,
                                                                              CAPPED_ROCK_SHARE_RATIO)
    assert scaled[MIDDLE_BAND] / scaled[STEEP_BAND] == pytest.approx(MIDDLE_ROCK_RATIO / STEEP_ROCK_RATIO)
    rock: np.ndarray = tools_paint_reference.choose_band_rock(region, region, np.zeros_like(region), slopes_degrees,
                                                               slopes_degrees, scaled, CAPPED_ROCK_SHARE_RATIO)
    assert rock.mean() == pytest.approx(CAPPED_ROCK_SHARE_RATIO, abs=RIM_SHARE_TOLERANCE)
    assert rock[:, MIDDLE_COLUMNS].any()
