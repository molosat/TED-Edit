"""Border paint by distance from the play edge: paint_from_reference learns each texture's border
share per distance band, grades border rock outward from the edge, continues the play area's paint over the first
band so the edge line shows no seam, and paints a reference without a border like its play area. Synthetic grids;
no game needed.
"""
from __future__ import annotations

import numpy as np
import pytest

from tededit import shaping, terrain_noise
from tededit.agent.authoring import paint_profile
from tededit.agent import tools_paint_reference
from tededit.agent.layer_profiles import PaintProfile

SIDE_CELLS = 160
BORDER_WIDTH_CELLS = 40
STEEP_DEGREES = 40.0
FLAT_DEGREES = 2.0
BASE = "W_GrndMoss00.tga"
ROCK = "W_TempRockGrn02.TGA"
PATCH = "W_Forest_Grass00.tga"
SLOTS: dict[str, int] = {BASE: 0, ROCK: 1, PATCH: 2}
SEED = 3
PLAY_ROCK_RATIO = 0.3
BASE_SHARE_RATIO = 0.6
PATCH_SHARE_RATIO = 0.1
# Endor's border rock per distance band: 0-40, 40-80, 80-120, 120-200, 200-400, 400+ units out.
ENDOR_BORDER_ROCK_RATIOS: tuple[float, ...] = (0.25, 0.40, 0.58, 0.67, 0.81, 0.99)
BORDER_PATCH_RATIO = 0.05
# Brief A's acceptance: rock share in every band within this of the reference's.
BAND_SHARE_TOLERANCE = 0.10
# The dithered rock rim (ROCK_BLEND_WORLD) moves a region's rock share by about this much.
RIM_SHARE_TOLERANCE = 0.05
# Slope noise for a play area whose rock forms patches: this feature scale, slopes spread over this range.
SLOPE_NOISE_SCALE_WORLD = 300.0
SLOPE_RANGE_DEGREES = 40.0
# Any count: a borderless profile's patch quota is the play rule's count passed in.
PLAY_RULE_PATCH_COUNT = 123


def _playable() -> np.ndarray:
    playable: np.ndarray = np.zeros((SIDE_CELLS, SIDE_CELLS), dtype=bool)
    playable[BORDER_WIDTH_CELLS:-BORDER_WIDTH_CELLS, BORDER_WIDTH_CELLS:-BORDER_WIDTH_CELLS] = True
    return playable


def _noise_slopes() -> np.ndarray:
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices((SIDE_CELLS, SIDE_CELLS), dtype=np.float64) * shaping.CELL / SLOPE_NOISE_SCALE_WORLD
    noise: np.ndarray = terrain_noise.value_noise(grid_x, grid_y, SEED)
    return (noise - noise.min()) / (noise.max() - noise.min()) * SLOPE_RANGE_DEGREES


def _profile(border_rock_ratios: tuple[float, ...] | None) -> PaintProfile:
    """A three-texture profile painting PLAY_ROCK_RATIO rock in every slope band of the play area; border_rock_ratios
    per distance band, or None for a reference without a border."""
    slope_bands: list[tuple[float, float]] = paint_profile.list_slope_bands()
    distance_bands: list[tuple[float, float]] = paint_profile.list_border_distance_bands()
    border_distance_shares: tuple[tuple[str, float, float, float], ...] = ()
    if border_rock_ratios is not None:
        border_distance_shares = (tuple((ROCK, low, high, ratio)
                                        for (low, high), ratio in zip(distance_bands, border_rock_ratios))
                                  + tuple((PATCH, low, high, BORDER_PATCH_RATIO) for low, high in distance_bands))
    return PaintProfile(
        slot_shares=((BASE, BASE_SHARE_RATIO), (ROCK, PLAY_ROCK_RATIO), (PATCH, PATCH_SHARE_RATIO)), slot_luminance=(),
        slot_slope_bands=((BASE, 0.0, 90.0), (ROCK, 0.0, 90.0), (PATCH, 0.0, 90.0)),
        slot_carriers=((BASE, paint_profile.CARRIER_BASE), (ROCK, paint_profile.CARRIER_ROCK),
                       (PATCH, paint_profile.CARRIER_PATCH)),
        edge_carrier_shares={carrier: 0.0 for carrier in paint_profile.EDGE_CARRIERS}, patch_area_hectares=(0.0, 0.0),
        base_slot=BASE, trail_slot=None, plate_slot=None, edge_raggedness_ratio=2.0,
        rock_band_ratios=tuple((low, high, PLAY_ROCK_RATIO) for low, high in slope_bands),
        border_distance_shares=border_distance_shares)


def _paint_rock(slopes_degrees: np.ndarray, profile: PaintProfile) -> np.ndarray:
    playable: np.ndarray = _playable()
    layers: np.ndarray = np.full(playable.shape, SLOTS[BASE], dtype=np.int16)
    tools_paint_reference.paint_rock(layers, np.ones_like(playable), playable, slopes_degrees, profile, SLOTS, SEED,
                                     heights_world=np.zeros(slopes_degrees.shape))
    return layers


def test_border_rock_grades_with_distance_from_edge() -> None:
    """Rock thickens outward band by band as Endor's does, whatever the slope (one share stepped from 0.23 to
    0.85 on the edge line)."""
    slopes_degrees: np.ndarray = np.full((SIDE_CELLS, SIDE_CELLS), FLAT_DEGREES)
    layers: np.ndarray = _paint_rock(slopes_degrees, _profile(ENDOR_BORDER_ROCK_RATIOS))
    playable: np.ndarray = _playable()
    bands: np.ndarray = paint_profile.find_border_distance_bands(paint_profile.measure_border_distance_world(playable))
    rock: np.ndarray = layers == SLOTS[ROCK]
    # The first band is the play area's to continue (blend_play_paint_over_edge), so it is judged there.
    for band_index in range(1, len(ENDOR_BORDER_ROCK_RATIOS)):
        in_band: np.ndarray = ~playable & (bands == band_index)
        assert rock[in_band].mean() == pytest.approx(ENDOR_BORDER_ROCK_RATIOS[band_index], abs=BAND_SHARE_TOLERANCE)


def test_no_texture_seam_on_playable_edge() -> None:
    """With the first band continuing the play area's paint, the edge line changes texture no more often than the
    ground inside does; a border painted on its own rule from the edge line reads as a seam."""
    playable: np.ndarray = _playable()
    layers: np.ndarray = _paint_rock(_noise_slopes(), _profile(ENDOR_BORDER_ROCK_RATIOS))
    tools_paint_reference.blend_play_paint_over_edge(layers, np.ones_like(playable), playable, SEED)
    seam_ratio: float | None = paint_profile.measure_edge_seam_ratio(layers, playable)
    assert seam_ratio is not None and seam_ratio <= tools_paint_reference.MAX_EDGE_SEAM_RATIO
    stepped: np.ndarray = layers.copy()
    stepped[~playable] = SLOTS[ROCK]
    stepped_ratio: float | None = paint_profile.measure_edge_seam_ratio(stepped, playable)
    assert stepped_ratio is not None and stepped_ratio > tools_paint_reference.MAX_EDGE_SEAM_RATIO


def test_frameless_reference_paints_border_like_play() -> None:
    """A reference without a border learns no border shares; the session's border takes the play area's rules
    instead of no rock at all."""
    slopes_degrees: np.ndarray = np.full((SIDE_CELLS, SIDE_CELLS), STEEP_DEGREES)
    profile: PaintProfile = _profile(None)
    layers: np.ndarray = _paint_rock(slopes_degrees, profile)
    playable: np.ndarray = _playable()
    rock: np.ndarray = layers == SLOTS[ROCK]
    assert rock[~playable].mean() == pytest.approx(PLAY_ROCK_RATIO, abs=RIM_SHARE_TOLERANCE)
    distance_world: np.ndarray = paint_profile.measure_border_distance_world(playable)
    assert tools_paint_reference.count_border_patch_quota(profile, PATCH, playable, slopes_degrees, distance_world,
                                                          PLAY_RULE_PATCH_COUNT) == PLAY_RULE_PATCH_COUNT


def test_border_distance_shares_are_learned_per_band() -> None:
    playable: np.ndarray = _playable()
    distance_world: np.ndarray = paint_profile.measure_border_distance_world(playable)
    bands: np.ndarray = paint_profile.find_border_distance_bands(distance_world)
    canonical: np.ndarray = np.full(playable.shape, SLOTS[BASE], dtype=np.int16)
    outermost_band: int = len(paint_profile.list_border_distance_bands()) - 1
    canonical[~playable & (bands == outermost_band)] = SLOTS[ROCK]
    names: tuple[str, ...] = (BASE, ROCK, PATCH)
    rows: tuple[tuple[str, float, float, float], ...] = paint_profile.measure_border_distance_shares(
        canonical, ~playable, distance_world, names, [SLOTS[BASE], SLOTS[ROCK], SLOTS[PATCH]])
    shares: dict[tuple[str, float], float] = {(name, low): share for name, low, _high, share in rows}
    assert shares[(ROCK, paint_profile.BORDER_DISTANCE_BAND_EDGES_WORLD[outermost_band])] == pytest.approx(1.0)
    assert shares[(ROCK, 0.0)] == 0.0
    assert shares[(BASE, 0.0)] == pytest.approx(1.0)
    assert all(name != PATCH for name, _low, _high, _share in rows)
