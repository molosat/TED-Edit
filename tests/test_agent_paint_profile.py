"""Paint layer (layered map method, verification criteria): the learned PaintProfile, paint_from_reference, the auto_paint mottle and
on_textures guards, and the census texture_edge_contrast hint. Synthetic maps where no game is needed; the learned
profiles and the generator need the stock game (skipped without it).

Calibration on the 24 shipped land skirmish maps (census.measure_paint_layer, 2026-11-11): edge carrier shares of
texture_edge_contrast (contrast lost when the carrier is repainted to the base), edge raggedness and round patches.

| Planet    | Edge   | Trail | Rock  | Patch | Shore | Pavement | Raggedness | Round patches |
|-----------|--------|-------|-------|-------|-------|----------|------------|---------------|
| Alderaan  | 0.0271 | 0     | 0.126 | 0.720 | 0.034 | 0.022    | 2.85       | 0             |
| Bespin    | 0.0049 | 0     | 0     | 0.423 | 0     | 0.023    | 1.03       | 0             |
| Bothawui  | 0.0322 | 0     | 0.145 | 0.546 | 0.005 | 0.003    | 3.52       | 0             |
| Corellia  | 0.0230 | 0     | 0.469 | 0.173 | 0.152 | 0        | 2.13       | 0             |
| Dagobah   | 0.0343 | 0     | 0.584 | 0.247 | 0     | 0.001    | 2.49       | 0             |
| Dantooine | 0.0296 | 0     | 0.221 | 0.406 | 0     | 0        | 3.68       | 0             |
| Dathomir  | 0.0396 | 0     | 0.254 | 0.617 | 0     | -0.009   | 2.42       | 0             |
| Endor     | 0.0255 | 0.479 | 0.166 | 0.142 | 0     | 0        | 2.13       | 0             |
| Felucia   | 0.0354 | 0     | 0.141 | 0.802 | 0.011 | 0        | 2.23       | 0             |
| Geonosis  | 0.0109 | 0     | 0.431 | 0.541 | 0     | 0        | 1.81       | 0             |
| Honoghr   | 0.0223 | 0     | 0.523 | 0.029 | 0.179 | 0        | 2.53       | 0             |
| Hoth      | 0.0288 | 0     | 0.600 | 0.321 | 0     | 0.008    | 3.21       | 0             |
| Hypori    | 0.0200 | 0     | 0.209 | 0.547 | 0     | 0        | 4.09       | 0             |
| Kamino    | 0.0053 | 0     | -0.001| 0.117 | 0     | 0.254    | 1.74       | 0             |
| Kessel    | 0.0096 | 0     | 0.262 | 0.571 | 0     | 0.078    | 1.64       | 0             |
| Mandalore | 0.0176 | 0     | 0.170 | 0.392 | 0.252 | 0.031    | 2.51       | 0             |
| Naboo     | 0.0242 | 0     | 0.404 | 0.572 | 0     | 0.001    | 2.62       | 0             |
| Polus     | 0.0342 | 0     | 0.497 | 0.189 | 0     | 0.139    | 2.58       | 0             |
| Ryloth    | 0.0216 | 0     | 0.303 | 0.684 | 0     | 0        | 2.47       | 0             |
| Saleucami | 0.0173 | 0     | 0.362 | 0.236 | 0     | 0        | 1.81       | 0             |
| Shola     | 0.0306 | 0     | 0.332 | 0.222 | 0     | 0.247    | 3.52       | 0             |
| Tatooine  | 0.0271 | 0     | 0.444 | 0.380 | 0     | 0.058    | 4.14       | 0             |
| Utapau    | 0.0148 | 0     | 0.395 | 0.313 | 0     | -0.007   | 2.49       | 0             |
| Yavin     | 0.0268 | 0     | 0.001 | 0.997 | 0     | 0        | 3.01       | 0             |

Agent sessions: an earlier run desert (Tatooine) raggedness 1.88, an earlier run-era forest (Endor) 1.83 with one round patch.
Hypori's girder deck (1.19 outline irregularity) is a square pad, not a disc.
"""
from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from editing_helpers import make_editable_map
from tededit import fields, headless, shaping, slope_rule
from tededit.agent.authoring import landmarks, paint_profile, relief_profile, route_profile
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import (AgentContext, AgentToolError, ToolResult, census, layer_profiles, reference, regularity,
                           run_tool)
from tededit.agent import novelty_calibration, tools_paint, tools_paint_reference
from tededit.agent.layer_profiles import LayerProfiles, PaintProfile
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from test_agent_look_w10 import far_metrics, tone_row
from test_agent_routes_layer import plan_with_fair_markers
from test_agent_sites import stock_game as stock_game

ENDOR_REFERENCE = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
TATOOINE_PLANET = "Tatooine"
ENDOR_PLANET = "Endor"
SHIPPED_SIDE_WORLD = 6200.0
# repainting Endor's trail slots to its base takes 0.0255 to 0.0133, about half the edge contrast.
ENDOR_TRAIL_SHARE = 0.5
ENDOR_TRAIL_SHARE_TOLERANCE = 0.1
MIN_TATOOINE_ROCK_SHARE = 0.3
TATOOINE_DARK_ROCK = "W_TatRock01.tga"
MIN_DARK_CORE_TO_RIM_RATIO = 4.0
MAX_TATOOINE_CLIFF_TOP_SHARE = 0.5
MIN_TATOOINE_FLAT_ROCK_RATIO = 0.25
# The session map: an earlier run forest layout on a 9x9-patch map (5580 world units), water lowered out of the way so
# the relief is dry ground.
SESSION_PATCHES = "9x9"
SESSION_SIDE_WORLD = 5580.0
DRY_WATER_TABLE_WORLD = -500.0
TRAIL_SLOT = 2
TRAIL_TEXTURE = "W_SmoothDirt00.tga"
LAYOUT_ARGUMENTS: dict[str, Any] = {
    "bases": [[1080., 1620.], [3960., 3420.]],
    "captures": [[1845., 1008.], [2151., 1836.], [3033., 1332.], [3510., 2151.], [1449., 3159.], [2151., 3870.],
                 [2898., 3240.], [2790., 4068.]],
    # Point-mirrored through the map's middle, as the bases are: Endor's routes serve its reinforcement points.
    "reinforcements": [[2400., 1100.], [1300., 2400.], [2640., 3940.], [3740., 2640.]],
    "lane_count": 2, "choke_count": 2, "seed": 1444, "trail_mesh": True, "trail_width": 170}
NOVELTY_SEEDS: tuple[int, ...] = (0, 1, 2)
ENDOR_ROUTES_HANG_LIMIT_SECONDS = 1500
# The rock and patch carriers are paint_from_reference's own; together they must hold at least this share of what
# the reference's rock and patches hold (trail and shore contrast belong to other layers).
MIN_OWN_CARRIER_CONTRAST_RATIO = 0.7
OWN_CARRIERS: tuple[str, ...] = (paint_profile.CARRIER_ROCK, paint_profile.CARRIER_PATCH)
MOSS_BASE = "W_GrndMoss00.tga"
MOSS_SECOND = "W_GrndMoss02.tga"
DIRT = "W_SmoothDirt00.tga"
FAMILY_ONLY_PLANET = "Mustafar"
# build_base_site's plate round each base on the real every base exit meets inside
# it, so it held over a third of that map's trail web.
BASE_PLATE_SIDE_WORLD = 1000.0
CAPTURE_PLATE_SIDE_WORLD = 400.0

SYNTHETIC_SIDE_VERTICES = 101
SYNTHETIC_BOUNDS_WORLD = ((100., 100.), (1900., 1900.))
DISC_RADIUS_WORLD = 300.0
SQUARE_SIDE_CELLS = 30
DISC_CENTRE_CELLS = (35, 35)
SQUARE_CORNER_CELLS = (60, 60)
SYNTHETIC_NAMES: list[str] = ["W_GrndMoss00.tga", "W_GrndMoss02.tga", "W_Concrete00.TGA"]
DITHER_SEED = 5
DITHER_RATIO = 0.5
SECOND_SLOT = 1
ERASED_SLOT = 1
# Synthetic context: a slot that sits on the lowest slope bins, half of them, against a uniform spread of slopes.
CONTEXT_SEED = 11
CONTEXT_SIDE_VERTICES = 120
CONTEXT_MAX_SLOPE_DEGREES = 40.0
CONTEXT_HELD_BINS = 2
CONTEXT_HELD_RATIO = 0.5
CONTEXT_WANTED_RATIO = 0.2
CONTEXT_TARGET_CORRELATION = 0.3
CONTEXT_CORRELATION_TOLERANCE = 0.05
# R5b paint: the learned rock floor reproduces the reference's rock share to this tolerance (quantile ties on flat
# ground), and a synthetic sand-and-gravel paint on a flat square with a road band down its middle.
ROCK_FLOOR_SHARE_TOLERANCE = 0.01
# Rock rises with slope: a synthetic slope ramp, one column per slope, where rock thickens toward the
# steep end and hollow mud thins out past the 10-16 degree band. Shares are per column within each slope range.
RISE_SIDE_VERTICES = 60
RISE_MAX_SLOPE_DEGREES = 50.0
RISE_ROCK_SHARES: dict[tuple[float, float], float] = {(10.0, 16.0): 0.2, (16.0, 25.0): 0.5, (25.0, 90.0): 0.9}
RISE_MUD_SHARES: dict[tuple[float, float], float] = {(10.0, 16.0): 0.6, (16.0, 25.0): 0.3, (25.0, 90.0): 0.05}
ENDOR_MUD = "W_Mud00.tga"
ROAD_PATCH_SIDE_VERTICES = 80
ROAD_PATCH_BAND_COLUMNS = (36, 44)
ROAD_PATCH_SCALE_WORLD = 200.0
ROAD_PATCH_NOISE_AMPLITUDE = 0.2
ROAD_PATCH_SEED = 3
ROAD_PATCH_SAND = "W_Sand00.tga"
ROAD_PATCH_GRAVEL = "W_Gravel00.tga"
# Patch families and regional fields: a 4 x 4 grid of BLOCK_SHARE_BLOCK_CELLS blocks.
FAMILY_SIDE_VERTICES = 4 * paint_profile.BLOCK_SHARE_BLOCK_CELLS
FAMILY_STRIPE_CELLS = 8
FAMILY_LONE_COLUMN = 40
FAMILY_PATCH_SIDE_VERTICES = 120
FAMILY_PATCH_SHARE_RATIO = 0.15
FAMILY_LINKED_LIFT_RATIO = 3.0
FAMILY_UNLINKED_LIFT_RATIO = 1.0
FAMILY_MIN_LINKED_OVER_UNLINKED_RATIO = 2.0
FAMILY_SEED = 13
REGION_LOW_SPREAD_RATIO = 0.3
REGION_HIGH_SPREAD_RATIO = 3.0
RING_TEXTURES: tuple[str, ...] = ("W_Desert_Rock02.tga", "W_Desert_Rock04.tga", "W_Sand00.tga", "W_Gravel00.tga")
RING_LIFTS: tuple[float, ...] = (5.4, 3.5, 2.2, 1.0)
RING_PAVEMENT = "W_Concrete00.TGA"
RING_PLATE_CELLS = (slice(20, 30), slice(20, 30))
# Base specks: a patch field pinned with lone base vertices every SPECK_PITCH_CELLS.
SPECK_SIDE_VERTICES = 40
SPECK_PITCH_CELLS = 4
SPECK_HELD_ROWS = slice(0, 8)
SPECK_RATE_PER_1000 = 20.0
ENDOR_LOWER_CASE_BASE = "w_grndmoss00"
PATCH_FIT_SHAPE = paint_profile.PatchShape(0.4, 1.6, 1.8, 1.4)
PATCH_FIT_SIDE_CELLS = 120
PATCH_FIT_SHARE_RATIO = 0.2
PATCH_FIT_SEEDS: tuple[int, ...] = (7, 31)
PERIODIC_PITCH_CELLS = 12
PERIODIC_MAX_NOISE_PEAK_RATIO = 0.08
PERIODIC_MIN_TILE_PEAK_RATIO = 0.12
MATERIAL_SCALE_WORLD = 215.0
MATERIAL_ANGLE_DEGREES = 65.0
MATERIAL_VARIANT_SCALE_WORLD = 430.0
PATCH_BOUNDARY_DENSITY_TOLERANCE_RATIO = 0.3
MATERIAL_SHARE_TOLERANCE_RATIO = 0.01
MATERIAL_SLOT_COUNT = 64
# Tilted rock copies laid by facing (T10-T12): a synthetic pyramid with one copy per face, and shipped Endor's rock.
ROCK_TEXTURE = "W_TempRockGrn02.TGA"
PYRAMID_FACE_COUNT = 4
PYRAMID_SLOPE_DEGREES = 45.0
PYRAMID_TILT_DEGREES = 40.0
PYRAMID_FACE_Z_DEGREES: tuple[float, ...] = (90.0, 0.0, 270.0, 180.0)
PYRAMID_QUARTER_TURN_DEGREES = 90.0
FACING_TOLERANCE_DEGREES = 5.0
# The second paint run must reuse the slots the first one loaded.
RERUN_COUNT = 2
MIN_PYRAMID_CLIFF_AGREEMENT_RATIO = 0.9
# Shipped Endor's own cliff projection agreement measured 0.735 (2026-11-14).
MIN_ENDOR_CLIFF_AGREEMENT_RATIO = 0.7
# The generated facing set's tilt: the pyramid's 45-degree faces rounded to the tilt step.
GENERATED_PYRAMID_TILT_DEGREES = 45.0
ROCK_BAND_DEGREES: tuple[float, float] = (30.0, 90.0)
# paint_cliff_facings: a river channel down the map's middle, its bed under the water table and painted
# with the shore texture, its 45-degree walls (some inside the shore hold) painted in untilted, stretched rock.
CHANNEL_BED_HALF_WIDTH_CELLS = 4
CHANNEL_WALL_CELLS = 8
CHANNEL_WALL_SLOPE_DEGREES = 45.0
# The two walls look opposite ways, so each takes its own facing material.
CHANNEL_WALL_FACINGS = 2
CHANNEL_ROCK_SHARE_RATIO = 0.3
CHANNEL_BASE_BAND_DEGREES: tuple[float, float] = (0.0, 20.0)
CHANNEL_SHORE_TEXTURE = "W_Mud00.tga"
CHANNEL_BASE_SLOT = 0
CHANNEL_SHORE_SLOT = 1
CHANNEL_ROCK_SLOT = 2
# The water table sits this share of one wall step above the bed, so only the bed is wet.
CHANNEL_WATER_STEP_RATIO = 0.5
# the reference's cliffs hold this share of its base ground; the cliff pass keeps that mix.
CLIFF_SECOND_ROCK = "W_TatRock01.tga"
CLIFF_SECOND_ROCK_SLOT = 3
CLIFF_SECOND_ROCK_GENTLE_COLUMNS = 3
CLIFF_MIX_SHARES: dict[str, float] = {MOSS_BASE: 0.2, ROCK_TEXTURE: 0.45, CLIFF_SECOND_ROCK: 0.35}
CLIFF_MIX_TOLERANCE = 0.01
# Patch gates over held paint: a road strip across the map in a patch texture, a patch beside it.
HELD_PATCH_SIDE_VERTICES = 60
HELD_ROAD_ROWS = (28, 32)
OPEN_PATCH_CORNER_CELLS = (5, 5)
OPEN_PATCH_SIDE_CELLS = 6
# A patch quantity this many times off its target lies outside the gate's PATCH_SHAPE_REFERENCE_LIMIT_RATIO.
OFF_GATE_FACTOR = 4.0
# Endor's copy of its base moss for another surface type: same image and tint under another slot name.
BASE_SURFACE_COPY = "w_grndmoss00"
QUOTA_PLAYABLE_ROWS = slice(20, 60)
# A carved trail grid between ground blocks: dirt lanes this wide around moss blocks this wide hold most of the map.
TRAIL_GRID_LANE_CELLS = 12
TRAIL_GRID_BLOCK_CELLS = 10
TRAIL_GRID_SLOT = 3
# Two 120-unit-wide strips, 800 units apart: both look like trails until authored route records disambiguate them.
RECORDED_TRAIL_COLUMNS = slice(20, 26)
UNRELATED_SAND_COLUMNS = slice(60, 66)
UNRELATED_SAND_SLOT = 4
RECORDED_CORE_SLOT = 5
# Ground zones: a 4-cell trail against a half-grid blob; the zone region on a flat map is one body
# (its largest opened piece holds most of it) on one side (near 1 on the half-map measure).
ZONE_TEST_TRAIL_CELLS = 4
ZONE_TEST_SEED = 4
ZONE_TEST_MIN_BODY_RATIO = 0.7
ZONE_TEST_HALF_MAP_RATIO = 0.96
ZONE_TEST_MIN_ONE_SIDE_RATIO = 0.9
# Shipped Dantooine's largest opened zone piece; a context correlation the texture gates would judge.
ZONE_TEST_PIECE_HECTARES = 259.0
ZONE_TEST_CONTEXT_CORRELATION = 0.4
DANTOOINE_PLANET = "Dantooine"
# Shipped Dantooine's zone: DirtMatt, Sand_Smth, Sand00 and Sand_Rdg, 0.96 of it on its best half.
DANTOOINE_MIN_ZONE_TEXTURES = 4
DANTOOINE_MIN_HALF_MAP_RATIO = 0.9


def _synthetic_document(tmp_path: Path, layers: np.ndarray) -> MapDocument:
    names: list[str] = SYNTHETIC_NAMES + [""] * (64 - len(SYNTHETIC_NAMES))
    heights: np.ndarray = np.zeros((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=np.int16)
    return make_editable_map(tmp_path, heights, layers=layers, names=names, bounds=SYNTHETIC_BOUNDS_WORLD)


def _disc_and_square_layers() -> np.ndarray:
    layers: np.ndarray = np.zeros((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=np.int16)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(layers.shape)
    radius_cells: float = DISC_RADIUS_WORLD / paint_profile.shaping.CELL
    layers[np.hypot(rows - DISC_CENTRE_CELLS[0], cols - DISC_CENTRE_CELLS[1]) <= radius_cells] = SECOND_SLOT
    row, col = SQUARE_CORNER_CELLS
    layers[row:row + SQUARE_SIDE_CELLS, col:col + SQUARE_SIDE_CELLS] = SECOND_SLOT
    return layers


def test_hand_disc_is_counted_and_a_square_pad_is_not(tmp_path: Path) -> None:
    document: MapDocument = _synthetic_document(tmp_path, _disc_and_square_layers())
    playable: np.ndarray = census._build_rim_playable_mask(document)
    names: tuple[str, ...] = tuple(document.layer_names)
    assert paint_profile.count_round_patches(document.layers, names, playable, MOSS_BASE) == 1


def test_clean_outlines_are_less_ragged_than_dithered_ones(tmp_path: Path) -> None:
    clean: np.ndarray = _disc_and_square_layers()
    names: tuple[str, ...] = tuple(SYNTHETIC_NAMES + [""] * (64 - len(SYNTHETIC_NAMES)))
    region: np.ndarray = np.ones(clean.shape, dtype=bool)
    clean_ratio: float = paint_profile.measure_edge_raggedness_ratio(clean, names, region)
    # Dither the vertices on patch rims, as shipped edges are.
    rim: np.ndarray = np.zeros(clean.shape, dtype=bool)
    rim[1:] |= clean[1:] != clean[:-1]
    rim[:, 1:] |= clean[:, 1:] != clean[:, :-1]
    flipped: np.ndarray = rim & (np.random.default_rng(DITHER_SEED).random(clean.shape) < DITHER_RATIO)
    dithered: np.ndarray = np.where(flipped, SECOND_SLOT - clean, clean)
    assert clean_ratio < tools_paint_reference.MIN_EDGE_RAGGEDNESS_RATIO
    assert paint_profile.measure_edge_raggedness_ratio(dithered, names, region) > clean_ratio


def _sample_paint_profile() -> PaintProfile:
    return PaintProfile(slot_shares=((MOSS_BASE, 0.6), (DIRT, 0.2)), slot_luminance=((MOSS_BASE, 0.36), (DIRT, 0.46)),
                        slot_slope_bands=((MOSS_BASE, 0.0, 20.0), (DIRT, 0.0, 4.0)),
                        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE), (DIRT, paint_profile.CARRIER_TRAIL)),
                        edge_carrier_shares={**{carrier: 0.0 for carrier in paint_profile.EDGE_CARRIERS},
                                             paint_profile.CARRIER_TRAIL: 0.48},
                        patch_area_hectares=(0.5, 2.9), base_slot=MOSS_BASE, trail_slot=DIRT, plate_slot=None,
                        edge_raggedness_ratio=2.1,
                        slot_context_log_ratios=((MOSS_SECOND, paint_profile.CONTEXT_SLOPE,
                                                  (0.4, 0.2, 0.0, -0.1, -0.3, -0.5, -0.8)),),
                        slot_context_correlations=((MOSS_SECOND, 0.27),))


def _paint_rows_by_slope(layers: np.ndarray, slopes_degrees: np.ndarray, slot: int,
                         shares: dict[tuple[float, float], float]) -> None:
    """Paint slot over the given share of the rows of every column whose slope falls in each range; mutates layers."""
    for (low_degrees, high_degrees), share in shares.items():
        columns: np.ndarray = np.flatnonzero((slopes_degrees[0] >= low_degrees) & (slopes_degrees[0] < high_degrees))
        painted_rows: int = round(share * layers.shape[0])
        start_row: int = int(np.count_nonzero(layers[:, columns[0]]))
        layers[start_row:start_row + painted_rows, columns] = slot


def test_rock_must_rise_with_slope() -> None:
    """Endor's pond mud has a rock-like median slope but thins out on steeper ground; it is not rock, the
    rock that thickens with slope is."""
    shape: tuple[int, int] = (RISE_SIDE_VERTICES, RISE_SIDE_VERTICES)
    slopes_degrees: np.ndarray = np.broadcast_to(np.linspace(0.0, RISE_MAX_SLOPE_DEGREES, RISE_SIDE_VERTICES),
                                                 shape).copy()
    layers: np.ndarray = np.zeros(shape, dtype=np.uint8)
    rock_slot: int = 1
    mud_slot: int = 2
    _paint_rows_by_slope(layers, slopes_degrees, rock_slot, RISE_ROCK_SHARES)
    _paint_rows_by_slope(layers, slopes_degrees, mud_slot, RISE_MUD_SHARES)
    everywhere: np.ndarray = np.ones(shape, dtype=bool)
    masks: paint_profile.PaintMasks = paint_profile.PaintMasks(everywhere, ~everywhere, ~everywhere)
    roles: dict[int, str] = paint_profile.classify_slot_carriers(layers, slopes_degrees, masks,
                                                                 (MOSS_BASE, ROCK_TEXTURE, ENDOR_MUD))
    assert float(np.median(slopes_degrees[layers == mud_slot])) >= paint_profile.ROCK_MIN_MEDIAN_SLOPE_DEGREES
    assert roles == {0: paint_profile.CARRIER_BASE, rock_slot: paint_profile.CARRIER_ROCK,
                     mud_slot: paint_profile.CARRIER_PATCH}


def test_rock_texture_share_counts_rock_carriers() -> None:
    """compare_to_census counts rock by carrier role, as paint_from_reference paints it: a rock-named slot painted as
    flat patches is not rock, a ground-named slot on the slopes is (Felucia's reference)."""
    profile: PaintProfile = replace(
        _sample_paint_profile(), slot_shares=((MOSS_BASE, 0.6), ("W_Desert_Rock03.tga", 0.1), ("w_ground_01", 0.3)),
        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE), ("W_Desert_Rock03.tga", paint_profile.CARRIER_PATCH),
                       ("w_ground_01", paint_profile.CARRIER_ROCK)))
    row: dict[str, Any] = json.loads(json.dumps(
        {"layers": asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, paint=profile)),
         "texture_palette": [{"name": "W_Desert_Rock03.tga", "share": 0.1}]}))
    assert census.measure_rock_texture_share(row) == pytest.approx(0.3)
    # Without a paint layer the share is not measured: a whole-map name count is not the same measure.
    assert census.measure_rock_texture_share({"texture_palette": row["texture_palette"]}) is None


def _make_paint_row(shares: tuple[tuple[str, float], ...], carriers: tuple[tuple[str, str], ...],
                    map_path: str) -> dict[str, Any]:
    profile: PaintProfile = replace(_sample_paint_profile(), slot_shares=shares, slot_carriers=carriers)
    return json.loads(json.dumps({"map": map_path, "texture_palette": [],
                                  "layers": asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, paint=profile))}))


def test_session_rock_share_counts_the_reference_rock_carriers() -> None:
    """heap slopes made the session's base moss a rock carrier (0.50 against Endor's 0.24); the planet
    reference judges the session's share of the textures it paints rock with."""
    rock: str = "W_TempRockGrn02.TGA"
    reference_row: dict[str, Any] = _make_paint_row(
        ((MOSS_BASE, 0.75), (rock, 0.25)),
        ((MOSS_BASE, paint_profile.CARRIER_BASE), (rock, paint_profile.CARRIER_ROCK)), "endor.ted")
    session_row: dict[str, Any] = _make_paint_row(
        ((MOSS_BASE, 0.25), (rock, 0.25), (DIRT, 0.5)),
        ((MOSS_BASE, paint_profile.CARRIER_ROCK), (rock, paint_profile.CARRIER_ROCK),
         (DIRT, paint_profile.CARRIER_TRAIL)), "session.ted")
    comparison: dict[str, Any] = {"value": census.measure_rock_texture_share(session_row)}
    assert comparison["value"] == pytest.approx(0.5)
    census._replace_rock_value_with_reference_carriers(session_row, reference_row, comparison)
    assert comparison["value"] == pytest.approx(0.25)


def test_block_spread_and_adjacency_lift_are_learned() -> None:
    """a texture painted in one region spreads unevenly over the blocks where an even one does not, and two
    textures painted side by side meet far more often than chance while a lone one never meets them."""
    side: int = FAMILY_SIDE_VERTICES
    layers: np.ndarray = np.zeros((side, side), dtype=np.uint8)
    layers[:, :FAMILY_STRIPE_CELLS] = 1
    layers[:, FAMILY_STRIPE_CELLS:2 * FAMILY_STRIPE_CELLS] = 2
    layers[:, FAMILY_LONE_COLUMN:FAMILY_LONE_COLUMN + FAMILY_STRIPE_CELLS] = 3
    names: tuple[str, ...] = (MOSS_BASE, MOSS_SECOND, ROAD_PATCH_SAND, ROAD_PATCH_GRAVEL)
    everywhere: np.ndarray = np.ones(layers.shape, dtype=bool)
    even: np.ndarray = (np.add.outer(np.arange(side), np.arange(side)) % 2).astype(bool)
    regional_spread: float | None = paint_profile.measure_block_share_cv(layers == 1, everywhere)
    even_spread: float | None = paint_profile.measure_block_share_cv(even, everywhere)
    assert regional_spread is not None and even_spread is not None
    assert regional_spread > 1 > even_spread
    profile: PaintProfile = replace(_sample_paint_profile(), adjacency_lifts=paint_profile.measure_adjacency_lifts(
        layers, names, [0, 1, 2, 3], everywhere))
    assert (paint_profile.read_adjacency_lift(profile, ROAD_PATCH_SAND, MOSS_SECOND)
            > tools_paint_reference.FAMILY_MIN_LIFT_RATIO)
    assert paint_profile.read_adjacency_lift(profile, MOSS_SECOND, ROAD_PATCH_GRAVEL) == 0


def test_linked_patch_textures_paint_as_one_family() -> None:
    """patch textures linked by a high learned lift share a parent field, so the later one rings the earlier
    one; an unlinked texture keeps its own field and meets them less."""
    patches: list[str] = [MOSS_SECOND, ROAD_PATCH_SAND, ROAD_PATCH_GRAVEL]
    profile: PaintProfile = replace(
        _sample_paint_profile(),
        slot_shares=((MOSS_BASE, 1 - len(patches) * FAMILY_PATCH_SHARE_RATIO),
                     *((texture, FAMILY_PATCH_SHARE_RATIO) for texture in patches)),
        slot_slope_bands=tuple((texture, 0.0, CONTEXT_MAX_SLOPE_DEGREES) for texture in (MOSS_BASE, *patches)),
        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE),
                       *((texture, paint_profile.CARRIER_PATCH) for texture in patches)),
        slot_context_log_ratios=(), slot_context_correlations=(),
        slot_patch_shapes=tuple((texture, PATCH_FIT_SHAPE.p50_hectares, PATCH_FIT_SHAPE.p90_hectares,
                                 PATCH_FIT_SHAPE.irregularity_ratio) for texture in patches),
        adjacency_lifts=((MOSS_SECOND, ROAD_PATCH_SAND, FAMILY_LINKED_LIFT_RATIO),
                         (MOSS_SECOND, ROAD_PATCH_GRAVEL, FAMILY_UNLINKED_LIFT_RATIO),
                         (ROAD_PATCH_SAND, ROAD_PATCH_GRAVEL, FAMILY_UNLINKED_LIFT_RATIO)))
    assert tools_paint_reference.group_patch_families(profile, patches) == [[MOSS_SECOND, ROAD_PATCH_SAND],
                                                                             [ROAD_PATCH_GRAVEL]]
    shape: tuple[int, int] = (FAMILY_PATCH_SIDE_VERTICES, FAMILY_PATCH_SIDE_VERTICES)
    layers: np.ndarray = np.zeros(shape, dtype=np.uint8)
    everywhere: np.ndarray = np.ones(shape, dtype=bool)
    slots: dict[str, int] = {MOSS_BASE: 0, MOSS_SECOND: 1, ROAD_PATCH_SAND: 2, ROAD_PATCH_GRAVEL: 3}
    tools_paint_reference.paint_patches(layers, everywhere, everywhere, np.zeros(shape), profile, slots, {},
                                        FAMILY_SEED, ROAD_PATCH_SCALE_WORLD, 0.0, np.zeros(shape, dtype=bool))
    names: tuple[str, ...] = (MOSS_BASE, *patches)
    painted: PaintProfile = replace(profile, adjacency_lifts=paint_profile.measure_adjacency_lifts(
        layers, names, [0, 1, 2, 3], everywhere))
    # Without the shared parent field the linked pair reads 1.11 against the unlinked 0.97 on this seed.
    assert (paint_profile.read_adjacency_lift(painted, MOSS_SECOND, ROAD_PATCH_SAND)
            > FAMILY_MIN_LINKED_OVER_UNLINKED_RATIO
            * paint_profile.read_adjacency_lift(painted, MOSS_SECOND, ROAD_PATCH_GRAVEL))


def test_region_amplitude_follows_the_learned_block_spread() -> None:
    shape: tuple[int, int] = (FAMILY_PATCH_SIDE_VERTICES, FAMILY_PATCH_SIDE_VERTICES)
    everywhere: np.ndarray = np.ones(shape, dtype=bool)
    fields_by_texture: dict[str, tools_paint_reference.FamilyFields] = tools_paint_reference.draw_family_fields(
        [[MOSS_SECOND]], {}, shape, FAMILY_SEED)
    noise: np.ndarray = paint_profile.draw_patch_noise(everywhere, FAMILY_SEED,
                                                       coarse_scale_world=ROAD_PATCH_SCALE_WORLD)
    wanted: int = round(FAMILY_PATCH_SHARE_RATIO * everywhere.size)

    def fit(target_spread: float) -> float:
        return tools_paint_reference.fit_region_amplitude(everywhere, everywhere, wanted, noise,
                                                          fields_by_texture[MOSS_SECOND].region, target_spread)

    assert fit(REGION_LOW_SPREAD_RATIO) < fit(REGION_HIGH_SPREAD_RATIO)


def test_held_pavement_rings_with_its_highest_lift_neighbours() -> None:
    """Tatooine's concrete meets W_Desert_Rock02 and W_Desert_Rock04 most; they, and no others, are drawn to
    the session's plates."""
    profile: PaintProfile = replace(_sample_paint_profile(), adjacency_lifts=tuple(
        (RING_PAVEMENT, texture, lift) for texture, lift in zip(RING_TEXTURES, RING_LIFTS)))
    plate: np.ndarray = np.zeros((FAMILY_SIDE_VERTICES, FAMILY_SIDE_VERTICES), dtype=bool)
    plate[RING_PLATE_CELLS] = True
    biases: dict[str, np.ndarray] = tools_paint_reference.build_pavement_ring_biases(
        profile, list(RING_TEXTURES), {RING_PAVEMENT: plate})
    assert sorted(biases) == sorted(RING_TEXTURES[:tools_paint_reference.PAVEMENT_RING_NEIGHBOURS])
    for bias in biases.values():
        assert bias[plate].min() == pytest.approx(-tools_paint_reference.PAVEMENT_RING_WEIGHT_RATIO)
        assert bias[0, 0] == 0


def test_base_specks_fill_down_to_the_learned_rate() -> None:
    """lone base vertices inside patches are filled with the patch until the base holds the reference's
    specks per 1000; held specks and every other texture stay as painted."""
    shape: tuple[int, int] = (SPECK_SIDE_VERTICES, SPECK_SIDE_VERTICES)
    layers: np.ndarray = np.ones(shape, dtype=np.uint8)
    layers[::SPECK_PITCH_CELLS, ::SPECK_PITCH_CELLS] = 0
    hold: np.ndarray = np.zeros(shape, dtype=bool)
    hold[SPECK_HELD_ROWS] = True
    everywhere: np.ndarray = np.ones(shape, dtype=bool)
    rates: tuple[tuple[str, float], ...] = paint_profile.measure_speck_rates(layers, (MOSS_BASE, MOSS_SECOND),
                                                                             [0, 1], everywhere)
    assert rates == ((MOSS_BASE, paint_profile.SPECKS_PER_VERTICES_UNIT / SPECK_PITCH_CELLS ** 2), (MOSS_SECOND, 0.0))
    profile: PaintProfile = replace(_sample_paint_profile(), slot_speck_rates=((MOSS_BASE, SPECK_RATE_PER_1000),))
    before: np.ndarray = layers.copy()
    filled: int = tools_paint_reference.fill_base_specks(layers, (MOSS_BASE, MOSS_SECOND), hold, everywhere, profile,
                                                         {MOSS_BASE: 0}, FAMILY_SEED)
    assert filled > 0
    remaining_per_1000: float = paint_profile.SPECKS_PER_VERTICES_UNIT * np.count_nonzero(layers == 0) / layers.size
    assert remaining_per_1000 == pytest.approx(SPECK_RATE_PER_1000,
                                                   abs=paint_profile.SPECKS_PER_VERTICES_UNIT / layers.size)
    assert (layers[hold] == before[hold]).all()
    assert not ((before == 1) & (layers != 1)).any()
    # Endor paints its base under two names of one texture; a speck is judged by texture.
    assert (paint_profile.merge_texture_stems(np.arange(2), (MOSS_BASE, ENDOR_LOWER_CASE_BASE)) == 0).all()


def test_road_carriers_stay_out_of_the_patches() -> None:
    """R5b (arid layer replay): a reference patch texture this session paints its roads in is not painted as patches,
    and trail-texture patches keep off the road paint, so the census reads the roads alone as the trail web."""
    profile: PaintProfile = replace(
        _sample_paint_profile(), slot_shares=((MOSS_BASE, 0.6), (ROAD_PATCH_SAND, 0.2), (ROAD_PATCH_GRAVEL, 0.2)),
        slot_slope_bands=((MOSS_BASE, 0.0, 90.0), (ROAD_PATCH_SAND, 0.0, 90.0), (ROAD_PATCH_GRAVEL, 0.0, 90.0)),
        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE), (ROAD_PATCH_SAND, paint_profile.CARRIER_PATCH),
                       (ROAD_PATCH_GRAVEL, paint_profile.CARRIER_PATCH)),
        slot_context_log_ratios=(), slot_context_correlations=())
    slots: dict[str, int] = {MOSS_BASE: 0, ROAD_PATCH_SAND: 1, ROAD_PATCH_GRAVEL: 2}
    assert tools_paint_reference.drop_road_patch_textures(profile, slots, {1}) == {MOSS_BASE: 0, ROAD_PATCH_GRAVEL: 2}
    shape: tuple[int, int] = (ROAD_PATCH_SIDE_VERTICES, ROAD_PATCH_SIDE_VERTICES)
    road_clearance: np.ndarray = np.zeros(shape, dtype=bool)
    road_clearance[:, slice(*ROAD_PATCH_BAND_COLUMNS)] = True
    layers: np.ndarray = np.zeros(shape, dtype=np.uint8)
    everywhere: np.ndarray = np.ones(shape, dtype=bool)
    tools_paint_reference.paint_patches(layers, everywhere, everywhere, np.zeros(shape), profile, slots, {},
                                        ROAD_PATCH_SEED, ROAD_PATCH_SCALE_WORLD, ROAD_PATCH_NOISE_AMPLITUDE,
                                        road_clearance)
    assert not (layers[road_clearance] == slots[ROAD_PATCH_SAND]).any()
    assert (layers[~road_clearance] == slots[ROAD_PATCH_SAND]).any()
    assert (layers[road_clearance] == slots[ROAD_PATCH_GRAVEL]).any()


def test_paint_profile_round_trips_through_a_census_row() -> None:
    profiles: LayerProfiles = LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, paint=_sample_paint_profile())
    stored: dict[str, Any] = json.loads(json.dumps({"layers": asdict(profiles)}))
    assert layer_profiles.read_row_layers(stored) == profiles
    assert layer_profiles.list_layer_metrics(profiles) == {"paint_edge_raggedness_ratio": 2.1,
                                                          "paint_patch_periodicity_ratio": 0.0,
                                                          "paint_rock_flat_height_correlation": 0.0,
                                                          "paint_zone_half_map_ratio": 0.0,
                                                          "paint_zone_largest_piece_hectares": 0.0}


def _slope_context() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Binned slope context, all-open ground, and a slot holding half the vertices of the lowest slope bins."""
    rng: np.random.Generator = np.random.default_rng(CONTEXT_SEED)
    shape: tuple[int, int] = (CONTEXT_SIDE_VERTICES, CONTEXT_SIDE_VERTICES)
    slopes_degrees: np.ndarray = rng.uniform(0.0, CONTEXT_MAX_SLOPE_DEGREES, shape)
    binned: dict[str, np.ndarray] = paint_profile.bin_context({paint_profile.CONTEXT_SLOPE: slopes_degrees})
    ground: np.ndarray = np.ones(shape, dtype=bool)
    is_low_slope: np.ndarray = binned[paint_profile.CONTEXT_SLOPE] < CONTEXT_HELD_BINS
    held: np.ndarray = is_low_slope & (rng.random(shape) < CONTEXT_HELD_RATIO)
    return binned, ground, held


def test_context_log_ratios_favour_the_held_bins() -> None:
    binned, ground, held = _slope_context()
    log_ratios: dict[str, tuple[float, ...]] = paint_profile.learn_context_log_ratios(binned, held, ground)
    slope_ratios: tuple[float, ...] = log_ratios[paint_profile.CONTEXT_SLOPE]
    assert min(slope_ratios[:CONTEXT_HELD_BINS]) > 0 > max(slope_ratios[CONTEXT_HELD_BINS:])
    score: np.ndarray = paint_profile.score_context(binned, log_ratios)
    assert paint_profile.measure_context_correlation(held, score, ground) > CONTEXT_TARGET_CORRELATION


def test_patch_placement_matches_the_reference_context_correlation() -> None:
    binned, ground, held = _slope_context()
    log_ratios: dict[str, tuple[float, ...]] = paint_profile.learn_context_log_ratios(binned, held, ground)
    score: np.ndarray = paint_profile.score_context(binned, log_ratios)
    noise: np.ndarray = np.random.default_rng(CONTEXT_SEED + 1).random(ground.shape)
    wanted: int = round(CONTEXT_WANTED_RATIO * ground.size)
    for target in (0.0, CONTEXT_TARGET_CORRELATION):
        chosen: np.ndarray = tools_paint_reference.choose_patch_vertices(ground, ground, wanted, noise, score, target)
        assert np.count_nonzero(chosen) == wanted
        correlation: float = paint_profile.measure_context_correlation(chosen, score, ground)
        assert abs(correlation - target) <= CONTEXT_CORRELATION_TOLERANCE


def test_edge_contrast_hint_names_the_reference_carrier() -> None:
    reference_row: census.CensusRow = tone_row(0.0255, 1.0)
    reference_row["layers"] = asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, paint=_sample_paint_profile()))
    reference_row["layers"]["paint"] = json.loads(json.dumps(reference_row["layers"]["paint"]))
    current: census.CensusRow = deepcopy(tone_row(0.0133, 1.0))
    current.update(source="document", map="unsaved", layers=deepcopy(reference_row["layers"]))
    result: census.CensusComparison = census.compare_rows(current, [reference_row], {})
    assert "texture_edge_contrast" in far_metrics(result)
    hint: str = next(item["hint"] for item in result["far_outside_iqr"] if item["metric"] == "texture_edge_contrast")
    assert "trail 48%" in hint and "paint_from_reference" in hint
    assert result["metrics"]["paint_edge_raggedness_ratio"]["verdict"] == "descriptive"


def test_on_textures_erasure_warns(tmp_path: Path) -> None:
    layers: np.ndarray = np.zeros((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=np.int16)
    layers[:, :SYNTHETIC_SIDE_VERTICES // 2] = ERASED_SLOT
    document: MapDocument = _synthetic_document(tmp_path, layers)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    result: ToolResult = run_tool(context, "auto_paint", {"rules": [
        {"texture": SYNTHETIC_NAMES[0], "on_textures": [SYNTHETIC_NAMES[ERASED_SLOT]]}]})
    assert result.warning is not None and "erasing that slot" in result.warning
    kept: ToolResult = run_tool(context, "auto_paint", {"rules": [{"texture": SYNTHETIC_NAMES[0], "slope_max": 5}]})
    assert "erasing" not in (kept.warning or "")


def test_paint_without_a_game_does_nothing() -> None:
    document: MapDocument = MapDocument.new("land", patches=SESSION_PATCHES)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    before: np.ndarray = document.layers.copy()
    result: ToolResult = run_tool(context, "paint_from_reference", {})
    assert result.data["changed"] is False
    assert result.data["profile_source"] == layer_profiles.SOURCE_NONE
    np.testing.assert_array_equal(document.layers, before)


def _game_context(game: headless.Game, planet: str | None) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=SESSION_PATCHES)
    headless.attach_game(document, game)
    context: AgentContext = AgentContext(document, game, headless.provider_for(document, game))
    changes: list[dict[str, object]] = [{"name": "terrain.water_table_height", "target": None,
                                         "value": DRY_WATER_TABLE_WORLD}]
    if planet is not None:
        changes.append({"name": "map.planet_name", "target": None, "value": planet})
    run_tool(context, "set_map_fields", {"fields": changes})
    return context


def _reference_profile(game: headless.Game, planet: str) -> PaintProfile:
    found: tuple[str, MapDocument] | None = open_planet_reference(
        game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None, planet
    stock: headless.Game = reference.stock_context(game)
    profile: PaintProfile | None = census.measure_paint_layer(found[1], stock.data,
                                                              headless.provider_for(found[1], stock))
    assert profile is not None
    return profile


def test_endor_paint_learned(stock_game: headless.Game) -> None:
    profile: PaintProfile = _reference_profile(stock_game, ENDOR_PLANET)
    trail_share: float = profile.edge_carrier_shares[paint_profile.CARRIER_TRAIL]
    assert abs(trail_share - ENDOR_TRAIL_SHARE) <= ENDOR_TRAIL_SHARE_TOLERANCE
    assert profile.base_slot == MOSS_BASE
    assert profile.trail_slot == DIRT
    carriers: dict[str, str] = dict(profile.slot_carriers)
    assert carriers["W_Temperate_Sand00.tga"] == paint_profile.CARRIER_TRAIL
    assert carriers[MOSS_SECOND] == paint_profile.CARRIER_PATCH
    # the pond mud thins out on steep ground, so it is shore paint, not rock.
    assert carriers[ENDOR_MUD] == paint_profile.CARRIER_SHORE
    assert carriers[ROCK_TEXTURE] == paint_profile.CARRIER_ROCK
    # Endor's second grounds are organised by context (they line trails and ring heaps), not an even mottle.
    correlations: dict[str, float] = dict(profile.slot_context_correlations)
    assert correlations[MOSS_SECOND] >= tools_paint_reference.CONTEXT_MIN_JUDGED_CORRELATION
    assert paint_profile.read_slot_log_ratios(profile, MOSS_SECOND).keys() == paint_profile.CONTEXT_BIN_EDGES.keys()


@pytest.mark.parametrize("planet", (ENDOR_PLANET, TATOOINE_PLANET))
def test_rock_floor_is_learned_from_the_reference(stock_game: headless.Game, planet: str) -> None:
    """rock painted on all the reference's ground at or over its learned floor holds the share its
    rock slots hold, and shipped rock reaches well under the old fixed 18-degree floor."""
    found: tuple[str, MapDocument] | None = open_planet_reference(
        stock_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None, planet
    profile: PaintProfile = _reference_profile(stock_game, planet)
    floor_degrees: float | None = profile.rock_floor_slope_degrees
    assert floor_degrees is not None
    # Endor's floor was 16.1 while its pond mud counted as rock; its rock alone starts at 19.9.
    if planet == TATOOINE_PLANET:
        assert floor_degrees < tools_paint.NATURAL_RULE_MIN_SLOPE_DEGREES
    playable: np.ndarray = census._build_rim_playable_mask(found[1])
    over_floor_share: float = float(np.mean(slope_rule.slope_plane(found[1].heights)[playable] >= floor_degrees))
    rock_share: float = sum(share for texture, share in profile.slot_shares
                            if dict(profile.slot_carriers)[texture] == paint_profile.CARRIER_ROCK)
    assert over_floor_share == pytest.approx(rock_share, abs=ROCK_FLOOR_SHARE_TOLERANCE)


def test_tatooine_rock_bodies_and_cliff_mix_are_learned(stock_game: headless.Game) -> None:
    """Tatooine's dark rock fills the cores of its rock bodies (0.12 of the rim band, 0.54 past 4 cells), no
    one texture holds its cliffs, and over a fifth of its rock lies on flat ground."""
    profile: PaintProfile = _reference_profile(stock_game, TATOOINE_PLANET)
    dark_by_band: list[float] = [share for texture, _low, _high, share in profile.rock_depth_shares
                                 if texture == TATOOINE_DARK_ROCK]
    assert dark_by_band[-1] >= MIN_DARK_CORE_TO_RIM_RATIO * dark_by_band[0]
    assert max(share for _texture, share in profile.cliff_texture_shares) <= MAX_TATOOINE_CLIFF_TOP_SHARE
    assert profile.rock_flat_share_ratio is not None and profile.rock_flat_share_ratio >= MIN_TATOOINE_FLAT_ROCK_RATIO


def test_trail_free_reference_has_no_trail_carrier(stock_game: headless.Game) -> None:
    profile: PaintProfile = _reference_profile(stock_game, TATOOINE_PLANET)
    assert profile.trail_slot is None
    assert profile.edge_carrier_shares[paint_profile.CARRIER_TRAIL] == 0.0
    assert profile.edge_carrier_shares[paint_profile.CARRIER_ROCK] >= MIN_TATOOINE_ROCK_SHARE


def test_shipped_natural_maps_pass_the_edge_gates(stock_game: headless.Game) -> None:
    stock: headless.Game = reference.stock_context(stock_game)
    for candidate in reference.list_reference_maps(stock.data, kind="land"):
        if landmarks.family_for_planet(candidate.planet or "") in (None, landmarks.FAMILY_URBAN):
            continue
        document: MapDocument = MapDocument.from_bytes(stock.data.read(candidate.map), persist_cache=False)
        if (document.num_players() or 0) < reference.MIN_SKIRMISH_PLAYERS:
            continue
        profile: PaintProfile | None = census.measure_paint_layer(document, stock.data, None)
        assert profile is not None, candidate.map
        assert profile.edge_raggedness_ratio >= tools_paint_reference.MIN_EDGE_RAGGEDNESS_RATIO, candidate.map
        playable: np.ndarray = census._build_rim_playable_mask(document)
        assert paint_profile.count_round_patches(document.layers, tuple(document.layer_names), playable,
                                                 profile.base_slot) == 0, candidate.map


def test_mottle_refused_under_tone_step(stock_game: headless.Game) -> None:
    context: AgentContext = _game_context(stock_game, ENDOR_PLANET)
    run_tool(context, "set_map_fields", {"fields": [
        {"name": "terrain.layer_color", "target": {"slot": slot}, "value": texture}
        for slot, texture in enumerate((MOSS_BASE, MOSS_SECOND, DIRT))]})
    with pytest.raises(AgentToolError, match="MIN_MOTTLE_TONE_STEP"):
        run_tool(context, "auto_paint", {"mottle": {"slots": [0, 1]}})
    run_tool(context, "auto_paint", {"mottle": {"slots": [0, 2]}})


def _build_endor_routes(stock_game: headless.Game, has_relief: bool) -> AgentContext:
    """An Endor map with an earlier run trail mesh at the carved width, after shape_reference_relief when has_relief."""
    context: AgentContext = _game_context(stock_game, ENDOR_PLANET)
    # Relief reserves the bases' yards only when their markers already exist, as in the layer replay.
    for team, position in enumerate(LAYOUT_ARGUMENTS["bases"]):
        run_tool(context, "place_marker", {"kind": "team", "player": team, "position": position})
    if has_relief:
        run_tool(context, "shape_reference_relief", {})
    run_tool(context, "set_map_fields", {"fields": [{"name": "terrain.layer_color", "target": {"slot": TRAIL_SLOT},
                                                     "value": TRAIL_TEXTURE}]})
    # plan_layout learns Endor's route profile from the census; conftest's empty cache would rebuild it for every
    # shipped map, so the routes see only Endor's described row.
    endor_rows: list[census.CensusRow] = [census.describe_map(reference.stock_context(stock_game), ENDOR_REFERENCE)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: endor_rows)
        arguments: dict[str, Any] = plan_with_fair_markers(context, LAYOUT_ARGUMENTS)[0]
        run_tool(context, "apply_layout", {**arguments, "recipe": "Dirt road", "width": 170,
                                           "texture_slot": TRAIL_SLOT})
    return context


@pytest.fixture(scope="module")
def endor_session(stock_game: headless.Game) -> AgentContext:
    return _build_endor_routes(stock_game, has_relief=True)


@pytest.fixture(scope="module")
def endor_flat_routes(stock_game: headless.Game) -> AgentContext:
    """The trail mesh on flat ground: the routes, and so where the plates cut them, do not move with the relief
    generator."""
    return _build_endor_routes(stock_game, has_relief=False)


def _own_carrier_contrast(carrier_contrast: dict[str, float]) -> float:
    return sum(carrier_contrast[carrier] for carrier in OWN_CARRIERS)


# The first seed pays the Endor routes setup (369 s serially) and the novelty null over every shipped map (49 s); two
# xdist workers each paying both ran past the default 600 s guard.
@pytest.mark.hang_timeout(ENDOR_ROUTES_HANG_LIMIT_SECONDS)
@pytest.mark.xdist_group("endor_paint_seeds")
@pytest.mark.parametrize("seed", NOVELTY_SEEDS)
def test_paint_from_reference_on_endor_after_routes(endor_session: AgentContext, seed: int) -> None:
    document: MapDocument = endor_session.document
    before: np.ndarray = document.layers.copy()
    trail: np.ndarray = tools_paint.protected_road_mask(document)
    assert trail.any()
    result: ToolResult = run_tool(endor_session, "paint_from_reference", {"seed": seed})
    try:
        assert result.data["profile_source"] == f"{layer_profiles.SOURCE_PLANET_REFERENCE} {ENDOR_REFERENCE}"
        np.testing.assert_array_equal(document.layers[trail], before[trail])
        gates: dict[str, dict[str, object]] = {gate["metric"]: gate for gate in result.data["gates"]}
        assert gates["round_patch_count"]["value"] == 0
        assert gates["edge_raggedness_ratio"]["passed"]
        assert gates["max_reference_correlation"]["value"] < relief_profile.NOVELTY_MAX_CORRELATION
        context_gates: list[dict[str, object]] = [gate for metric, gate in gates.items()
                                                  if metric.startswith("context_correlation ")]
        assert context_gates and all(gate["passed"] for gate in context_gates), context_gates
        contrast: dict[str, dict[str, float]] = result.data["edge_carrier_contrast"]
        assert (_own_carrier_contrast(contrast["session"])
                >= MIN_OWN_CARRIER_CONTRAST_RATIO * _own_carrier_contrast(contrast["reference"]))
        # Endor's trails hold half its edges; a single-slot trail web is the route layer's gap, named with its tool.
        trail_contrast: float = contrast["session"][paint_profile.CARRIER_TRAIL]
        if trail_contrast < tools_paint_reference.MISSING_CARRIER_RATIO * contrast["reference"]["trail"]:
            assert "apply_layout" in (result.warning or "")
    finally:
        document.undo()
    np.testing.assert_array_equal(document.layers, before)


def test_trails_read_as_a_network_after_paint_and_base_plates(endor_flat_routes: AgentContext) -> None:
    """Real the census read the agent's carved web as no network once build_base_site recorded its
    plates, since cutting the plates out split the web into pieces under the network rule's length. Plates stay out
    of the verdict, not out of the pieces: after paint_from_reference and plates where the trails meet (both bases and
    every capture, which the lanes run by way of) the junctions stay."""
    document: MapDocument = endor_flat_routes.document
    run_tool(endor_flat_routes, "paint_from_reference", {"seed": NOVELTY_SEEDS[0]})
    plates: list[tuple[list[float], float]] = (
        [(base, BASE_PLATE_SIDE_WORLD) for base in LAYOUT_ARGUMENTS["bases"]]
        + [(capture, CAPTURE_PLATE_SIDE_WORLD) for capture in LAYOUT_ARGUMENTS["captures"]])
    try:
        with document.agent_step("Record plates"):
            for (middle_x, middle_y), side_world in plates:
                half_world: float = side_world / 2
                tools_paint.record_base_plate_area(document, (
                    (middle_x - half_world, middle_y - half_world), (middle_x + half_world, middle_y - half_world),
                    (middle_x + half_world, middle_y + half_world), (middle_x - half_world, middle_y + half_world)))
        web: np.ndarray = reference.find_trail_network(document)
        assert web.any()
        open_web: np.ndarray = web & ~reference.protected_plate_mask(document)
        open_skeleton: np.ndarray = route_profile.prune_spurs(regularity.thin_road_mask(open_web))
        # The case the map hit: without the plates the rest of the web is no network by itself.
        assert not route_profile.is_trail_network(open_web, open_skeleton, reference.build_playable_mask(document))
        assert census.measure_route_layer(document).junctions_per_km > 0
        assert census.measure_route_purpose_layer(document, endor_flat_routes.provider).junction_count > 0
    finally:
        document.undo()  # the recorded plates
        document.undo()  # paint_from_reference


def test_recorded_carved_slot_is_a_trail_even_as_the_most_common_ground(tmp_path: Path) -> None:
    layers: np.ndarray = np.full((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), TRAIL_GRID_SLOT, dtype=np.int16)
    pitch_cells: int = TRAIL_GRID_LANE_CELLS + TRAIL_GRID_BLOCK_CELLS
    for row in range(TRAIL_GRID_LANE_CELLS, SYNTHETIC_SIDE_VERTICES, pitch_cells):
        for col in range(TRAIL_GRID_LANE_CELLS, SYNTHETIC_SIDE_VERTICES, pitch_cells):
            layers[row:row + TRAIL_GRID_BLOCK_CELLS, col:col + TRAIL_GRID_BLOCK_CELLS] = 0
    names: list[str] = SYNTHETIC_NAMES + [DIRT]
    document: MapDocument = make_editable_map(tmp_path, np.zeros_like(layers), layers=layers,
                                              names=names + [""] * (MATERIAL_SLOT_COUNT - len(names)),
                                              bounds=SYNTHETIC_BOUNDS_WORLD)
    playable: np.ndarray = reference.build_playable_mask(document)
    assert np.argmax(np.bincount(document.layers[playable])) == TRAIL_GRID_SLOT
    # Unrecorded, the dirt grid is the most common playable slot and reads as base ground, as on shipped maps.
    assert TRAIL_GRID_SLOT not in reference.find_trail_slots(document)
    with document.agent_step("Carve trails"):
        tools_paint.record_carved_trail_slot(document, TRAIL_GRID_SLOT, label="Carve trails")
    assert reference.find_trail_slots(document) == {TRAIL_GRID_SLOT: DIRT}
    document.undo()
    assert TRAIL_GRID_SLOT not in reference.find_trail_slots(document)


def test_recorded_routes_exclude_other_long_sand_patches_and_keep_the_core(tmp_path: Path) -> None:
    layers: np.ndarray = np.zeros((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=np.int16)
    layers[:, RECORDED_TRAIL_COLUMNS] = TRAIL_GRID_SLOT
    layers[:, UNRELATED_SAND_COLUMNS] = UNRELATED_SAND_SLOT
    names: list[str] = [*SYNTHETIC_NAMES, DIRT, ROAD_PATCH_SAND, ROAD_PATCH_GRAVEL]
    document: MapDocument = make_editable_map(tmp_path, np.zeros_like(layers), layers=layers,
        names=names + [""] * (MATERIAL_SLOT_COUNT - len(names)), bounds=SYNTHETIC_BOUNDS_WORLD)
    assert set(reference.find_trail_slots(document)) == {TRAIL_GRID_SLOT, UNRELATED_SAND_SLOT}
    with document.agent_step("Record road and core"):
        tools_paint.record_carved_trail_slot(document, TRAIL_GRID_SLOT, label="Carve trails")
        tools_paint.record_route_core_slot(document, RECORDED_CORE_SLOT)
    assert reference.find_trail_slots(document) == {TRAIL_GRID_SLOT: DIRT, RECORDED_CORE_SLOT: ROAD_PATCH_GRAVEL}
    road_paint: np.ndarray = reference.find_trail_slot_mask(document)
    assert road_paint[:, RECORDED_TRAIL_COLUMNS].any()
    assert not road_paint[:, UNRELATED_SAND_COLUMNS].any()
    document.undo()
    assert UNRELATED_SAND_SLOT in reference.find_trail_slots(document)


def test_thick_share_tells_a_ground_zone_from_trails() -> None:
    """a 4-cell (80-unit) trail has no cell deep inside it; a blob half the grid wide is mostly depth."""
    trails: np.ndarray = np.zeros((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=bool)
    trails[:, RECORDED_TRAIL_COLUMNS.start:RECORDED_TRAIL_COLUMNS.start + ZONE_TEST_TRAIL_CELLS] = True
    zone: np.ndarray = np.zeros_like(trails)
    zone[:, :SYNTHETIC_SIDE_VERTICES // 2] = True
    assert route_profile.measure_thick_share(trails) == 0
    assert not route_profile.is_ground_zone(trails)
    assert route_profile.is_ground_zone(zone)
    # Only the counted cells are judged, but depth reads the whole web.
    assert route_profile.measure_thick_share(zone, ~zone) == 0


def test_zone_paint_fills_one_body_on_one_side() -> None:
    """ground-zone paint takes one compact region on a seeded side, sized to its quota, and keeps the
    reference's half-map share of each texture inside it."""
    playable: np.ndarray = np.ones((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=bool)
    flat_degrees: np.ndarray = np.zeros(playable.shape)
    profile: PaintProfile = replace(_sample_paint_profile(), zone_textures=(DIRT,),
                                    zone_half_map_ratio=ZONE_TEST_HALF_MAP_RATIO)
    ground_count: int = int(playable.sum())
    ground_share: float = sum(share for _, share in profile.slot_shares)
    region: np.ndarray = tools_paint_reference.choose_zone_region(profile, playable, flat_degrees, playable,
                                                                  ground_count, ground_share, ZONE_TEST_SEED)
    dirt_share: float = dict(profile.slot_shares)[DIRT]
    assert region.sum() == round(ZONE_TEST_HALF_MAP_RATIO * dirt_share / ground_share * ground_count)
    assert paint_profile.measure_half_map_ratio(region, playable) >= ZONE_TEST_MIN_ONE_SIDE_RATIO
    region_hectares: float = float(region.sum()) * shaping.CELL ** 2 / paint_profile.SQUARE_WORLD_PER_HECTARE
    assert (paint_profile.measure_largest_opened_piece_hectares(region)
            >= ZONE_TEST_MIN_BODY_RATIO * region_hectares)
    wanted: int = int(region.sum())
    parts: list[tuple[np.ndarray, int]] = tools_paint_reference.split_zone_quota(profile, DIRT, playable, wanted,
                                                                                 region)
    assert [part_wanted for _, part_wanted in parts] == [round(ZONE_TEST_HALF_MAP_RATIO * wanted),
                                                         wanted - round(ZONE_TEST_HALF_MAP_RATIO * wanted)]
    assert np.array_equal(parts[0][0], region)
    # A texture outside the zone keeps one part, off the zone's region.
    other_parts: list[tuple[np.ndarray, int]] = tools_paint_reference.split_zone_quota(profile, MOSS_SECOND, playable,
                                                                                       wanted, region)
    assert len(other_parts) == 1 and np.array_equal(other_parts[0][0], ~region) and other_parts[0][1] == wanted


@pytest.mark.parametrize("planet", (DANTOOINE_PLANET, ENDOR_PLANET))
def test_dantooine_paints_a_ground_zone_and_endor_a_trail_web(stock_game: headless.Game, planet: str) -> None:
    """Shipped Dantooine's dirt and sand half reads as patch ground with no route profile; Endor keeps its web."""
    found: tuple[str, MapDocument] | None = open_planet_reference(
        stock_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None, planet
    document: MapDocument = found[1]
    profile: PaintProfile = _reference_profile(stock_game, planet)
    if planet == ENDOR_PLANET:
        assert reference.find_trail_network(document).any()
        assert not reference.find_ground_zone(document).any()
        assert profile.zone_textures == ()
        return
    assert not reference.find_trail_network(document).any()
    assert reference.find_ground_zone(document).any()
    assert census.measure_route_layer(document) == route_profile.NO_ROUTE_PROFILE
    carriers: dict[str, str] = dict(profile.slot_carriers)
    assert len(profile.zone_textures) >= DANTOOINE_MIN_ZONE_TEXTURES
    assert all(carriers[texture] == paint_profile.CARRIER_PATCH for texture in profile.zone_textures)
    assert profile.zone_half_map_ratio >= DANTOOINE_MIN_HALF_MAP_RATIO


def test_family_paint_without_reference(stock_game: headless.Game) -> None:
    context: AgentContext = _game_context(stock_game, FAMILY_ONLY_PLANET)
    result: ToolResult = run_tool(context, "paint_from_reference", {})
    family: str | None = landmarks.family_for_planet(FAMILY_ONLY_PLANET)
    assert str(result.data["profile_source"]).startswith(f"{layer_profiles.SOURCE_FAMILY} {family}")
    assert result.data["changed"]
    base_slot: int = result.data["slots"][result.data["reference_profile"]["base_slot"]]
    playable: np.ndarray = census._build_rim_playable_mask(context.document)
    assert np.mean(context.document.layers[playable] == base_slot) > 0
    assert math.isfinite(result.data["max_reference_correlation"])


@pytest.mark.parametrize("seed", PATCH_FIT_SEEDS)
def test_patch_fit_keeps_size_distribution_and_shape(seed: int) -> None:
    ground: np.ndarray = np.ones((PATCH_FIT_SIDE_CELLS, PATCH_FIT_SIDE_CELLS), dtype=bool)
    wanted: int = round(ground.size * PATCH_FIT_SHARE_RATIO)
    chosen: np.ndarray = tools_paint_reference.fit_patch_vertices(
        ground, ground, ground, wanted, None, 0.0, seed, PATCH_FIT_SHAPE)
    assert np.count_nonzero(chosen) == wanted
    measured: paint_profile.PatchShape = paint_profile.measure_patch_shape(chosen)
    values: tuple[float, ...] = (measured.p50_hectares, measured.p90_hectares, measured.irregularity_ratio)
    targets: tuple[float, ...] = (PATCH_FIT_SHAPE.p50_hectares, PATCH_FIT_SHAPE.p90_hectares,
                                 PATCH_FIT_SHAPE.irregularity_ratio)
    for value, target in zip(values, targets):
        assert target / tools_paint_reference.PATCH_SHAPE_REFERENCE_LIMIT_RATIO <= value
        assert value <= target * tools_paint_reference.PATCH_SHAPE_REFERENCE_LIMIT_RATIO
    assert measured.boundary_edges_per_vertex_ratio == pytest.approx(
        PATCH_FIT_SHAPE.boundary_edges_per_vertex_ratio, rel=PATCH_BOUNDARY_DENSITY_TOLERANCE_RATIO)


def test_periodicity_detects_tiled_patches_and_rejects_warped_noise() -> None:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((PATCH_FIT_SIDE_CELLS, PATCH_FIT_SIDE_CELLS))
    ground: np.ndarray = np.ones(rows.shape, dtype=bool)
    tiled: np.ndarray = ((rows % PERIODIC_PITCH_CELLS < PERIODIC_PITCH_CELLS // 2)
                         & (columns % PERIODIC_PITCH_CELLS < PERIODIC_PITCH_CELLS // 2)).astype(np.uint8)
    assert paint_profile.measure_patch_periodicity(tiled, ground) > PERIODIC_MIN_TILE_PEAK_RATIO
    noise: np.ndarray = paint_profile.draw_patch_noise(ground, PATCH_FIT_SEEDS[0])
    np.testing.assert_array_equal(noise, paint_profile.draw_patch_noise(ground, PATCH_FIT_SEEDS[0]))
    painted: np.ndarray = (noise < PATCH_FIT_SHARE_RATIO).astype(np.uint8)
    assert paint_profile.measure_patch_periodicity(painted, ground) < PERIODIC_MAX_NOISE_PEAK_RATIO


def test_existing_texture_receives_reference_material_and_undo() -> None:
    document: MapDocument = MapDocument.new("land", patches="3x3")
    document.set_field("terrain.layer_color", {"slot": 0}, MOSS_BASE)
    profile: PaintProfile = _sample_paint_profile()
    materials: dict[str, dict[str, object]] = {MOSS_BASE: {
        "terrain.layer_texture_scale": MATERIAL_SCALE_WORLD,
        "terrain.layer_z_angle": MATERIAL_ANGLE_DEGREES}}
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        profile, "synthetic", None, None, materials, np.zeros(document.layers.shape),
        np.ones(document.layers.shape, dtype=bool))
    original_scale: object = fields.read_value(document, "terrain.layer_texture_scale", {"slot": 0})
    with document.agent_step("Learn material"):
        tools_paint_reference.load_slot_materials(document, learned, {MOSS_BASE: 0})
    assert fields.read_value(document, "terrain.layer_texture_scale", {"slot": 0}) == MATERIAL_SCALE_WORLD
    assert fields.read_value(document, "terrain.layer_z_angle", {"slot": 0}) == pytest.approx(MATERIAL_ANGLE_DEGREES)
    document.undo()
    assert fields.read_value(document, "terrain.layer_texture_scale", {"slot": 0}) == original_scale


def test_loading_a_new_texture_reserves_later_existing_slots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = _synthetic_document(tmp_path, np.zeros(
        (SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=np.uint8))
    profile: PaintProfile = replace(_sample_paint_profile(),
        slot_shares=((ROAD_PATCH_GRAVEL, PATCH_FIT_SHARE_RATIO), (MOSS_SECOND, PATCH_FIT_SHARE_RATIO)))
    monkeypatch.setattr(tools_paint_reference, "_find_free_slots", lambda _document: [1, 2])
    slots: dict[str, int]
    unplaced: list[str]
    slots, unplaced = tools_paint_reference.plan_slot_loads(document, profile)
    assert not unplaced
    assert slots[MOSS_SECOND] == 1
    assert slots[ROAD_PATCH_GRAVEL] == 2


def test_same_diffuse_material_variants_keep_their_scale_and_slot_share(tmp_path: Path) -> None:
    source: MapDocument = MapDocument.new("land", patches="3x3")
    source.set_field("terrain.layer_color", {"slot": 0}, MOSS_BASE)
    source.set_field("terrain.layer_color", {"slot": 1}, MOSS_BASE)
    source.set_field("terrain.layer_texture_scale", {"slot": 0}, MATERIAL_SCALE_WORLD)
    source.set_field("terrain.layer_texture_scale", {"slot": 1}, MATERIAL_VARIANT_SCALE_WORLD)
    source_layers: np.ndarray = source.layers.copy()
    source_layers[:, :source.width // 2] = 1
    source._apply_plane("layers", slice(0, source.height), slice(0, source.width), source_layers, label="Two materials")
    profile: PaintProfile = replace(_sample_paint_profile(), slot_shares=((MOSS_BASE, 1.0),))
    materials: dict[str, dict[str, object]] = tools_paint_reference._read_slot_materials(
        source, tools_paint_reference.choose_material_slots(source, profile, {}))
    variants: tuple[tools_paint_reference.MaterialVariant, ...] = tools_paint_reference.read_material_variants(
        source, profile, materials, {})
    assert len(variants) == 1
    destination: MapDocument = MapDocument.new("land", patches="3x3")
    destination.set_field("terrain.layer_color", {"slot": 0}, MOSS_BASE)
    layers: np.ndarray = destination.layers.copy()
    hold: np.ndarray = np.zeros_like(layers, dtype=bool)
    hold[0] = True
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(profile, "synthetic", None,
        None, materials, np.zeros_like(layers, dtype=float), ~hold, variants)
    with destination.agent_step("Material variants"):
        tools_paint_reference.load_slot_materials(destination, learned, {MOSS_BASE: 0})
        report: list[tools_paint_reference.MaterialVariantReport] = tools_paint_reference.apply_material_variants(
            destination, layers, hold, learned, {MOSS_BASE: 0}, ROAD_PATCH_SEED)
        destination._apply_plane("layers", slice(0, destination.height), slice(0, destination.width), layers,
                                  label="Variants")
    assert len(report) == 1
    json.dumps(report)
    variant_slot: int = int(report[0]["slot"])
    assert not np.any(layers[hold])
    assert np.mean(layers[~hold] == variant_slot) == pytest.approx(
        variants[0].share_ratio, abs=MATERIAL_SHARE_TOLERANCE_RATIO)
    destination.save(tmp_path / "variants.ted", backup=False)
    saved: MapDocument = MapDocument.open(tmp_path / "variants.ted", persist_cache=False)
    assert fields.read_value(saved, "terrain.layer_texture_scale", {"slot": variant_slot}) == MATERIAL_VARIANT_SCALE_WORLD


def test_patch_quota_is_kept_inside_playable_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    shape: tuple[int, int] = (ROAD_PATCH_SIDE_VERTICES, ROAD_PATCH_SIDE_VERTICES)
    ground: np.ndarray = np.ones(shape, dtype=bool)
    playable: np.ndarray = np.zeros(shape, dtype=bool)
    playable[QUOTA_PLAYABLE_ROWS] = True
    layers: np.ndarray = np.zeros(shape, dtype=np.uint8)
    profile: PaintProfile = replace(_sample_paint_profile(),
        slot_shares=((MOSS_BASE, 1 - PATCH_FIT_SHARE_RATIO), (MOSS_SECOND, PATCH_FIT_SHARE_RATIO)),
        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE), (MOSS_SECOND, paint_profile.CARRIER_PATCH)),
        slot_slope_bands=((MOSS_BASE, 0.0, CONTEXT_MAX_SLOPE_DEGREES),
                          (MOSS_SECOND, 0.0, CONTEXT_MAX_SLOPE_DEGREES)),
        slot_context_log_ratios=(), slot_context_correlations=())

    def prefer_outer_ground(candidates: np.ndarray, seed: int, scale_world: float, amplitude: float) -> np.ndarray:
        return np.arange(candidates.size).reshape(shape) / candidates.size

    monkeypatch.setattr(tools_paint_reference, "_draw_patch_noise", prefer_outer_ground)
    tools_paint_reference.paint_patches(layers, ground, playable, np.zeros(shape), profile,
        {MOSS_BASE: 0, MOSS_SECOND: 1}, {}, ROAD_PATCH_SEED, ROAD_PATCH_SCALE_WORLD, 0.0, np.zeros(shape, dtype=bool))
    assert np.mean(layers[playable] == 1) == pytest.approx(PATCH_FIT_SHARE_RATIO)


def test_context_measurement_merges_material_variants(tmp_path: Path) -> None:
    layers: np.ndarray = np.zeros((SYNTHETIC_SIDE_VERTICES, SYNTHETIC_SIDE_VERTICES), dtype=np.uint8)
    layers[:SYNTHETIC_SIDE_VERTICES // 2] = 1
    names: list[str] = SYNTHETIC_NAMES.copy()
    names[2] = MOSS_SECOND
    names += [""] * (MATERIAL_SLOT_COUNT - len(names))
    document: MapDocument = make_editable_map(tmp_path, np.zeros_like(layers, dtype=np.int16), layers=layers,
                                              names=names, bounds=SYNTHETIC_BOUNDS_WORLD)
    profile: PaintProfile = replace(_sample_paint_profile(),
        slot_shares=((MOSS_BASE, 1 - PATCH_FIT_SHARE_RATIO), (MOSS_SECOND, PATCH_FIT_SHARE_RATIO)),
        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE), (MOSS_SECOND, paint_profile.CARRIER_PATCH)))
    binned: dict[str, np.ndarray] = {paint_profile.CONTEXT_SLOPE: np.where(layers == 1, 0,
        len(paint_profile.CONTEXT_BIN_EDGES[paint_profile.CONTEXT_SLOPE]))}
    hold: np.ndarray = np.zeros_like(layers, dtype=bool)
    slots: dict[str, int] = {MOSS_BASE: 0, MOSS_SECOND: 1}
    before: dict[str, float] = tools_paint_reference.measure_session_context_correlations(
        document, profile, slots, binned, hold)
    layers[:, :SYNTHETIC_SIDE_VERTICES // 2] = np.where(layers[:, :SYNTHETIC_SIDE_VERTICES // 2] == 1, 2, 0)
    document._apply_plane("layers", slice(0, document.height), slice(0, document.width), layers, label="Alias")
    after: dict[str, float] = tools_paint_reference.measure_session_context_correlations(
        document, profile, slots, binned, hold)
    assert before[MOSS_SECOND] > 0
    assert after == before


def test_unnamed_holes_are_never_loaded_as_patches(stock_game: headless.Game, tmp_path: Path) -> None:
    reference_map: str = "DATA/ART/MAPS/_MP_LAND_BESPIN.TED"
    document: MapDocument = MapDocument.from_bytes(stock_game.data.read(reference_map), persist_cache=False)
    learned: tools_paint_reference.LearnedPaint | None = tools_paint_reference.learn_paint(
        stock_game, document, reference_map)
    assert learned is not None
    holes: np.ndarray = ~paint_profile.exclude_terrain_holes(document, np.ones_like(document.layers, dtype=bool))
    assert holes.any()
    assert tools_paint_reference.build_paint_hold(document)[holes].all()
    assert all(name for name, _share in learned.profile.slot_shares)
    assert learned.profile.patch_area_hectares == (0.0, 0.0)
    context: AgentContext = _game_context(stock_game, "Bespin")
    result: ToolResult = run_tool(context, "paint_from_reference", {"reference_map": reference_map})
    assert "" not in result.data["slots"]
    context.document.save(tmp_path / "bespin.ted", backup=False)


def _pyramid_document(has_face_slots: bool) -> MapDocument:
    """A square pyramid at PYRAMID_SLOPE_DEGREES whose first PYRAMID_FACE_COUNT slots are ROCK_TEXTURE copies tilted
    to PYRAMID_FACE_Z_DEGREES; with has_face_slots each face is painted in the slot numbered by its downhill
    direction (+x, +y, -x, -y), else everything is slot 0."""
    document: MapDocument = MapDocument.new("land", patches="3x3")
    rows: int
    columns: int
    rows, columns = document.heights.shape
    row_offsets: np.ndarray = np.arange(rows)[:, None] - rows // 2 + np.zeros((1, columns), dtype=np.int64)
    column_offsets: np.ndarray = np.arange(columns)[None, :] - columns // 2 + np.zeros((rows, 1), dtype=np.int64)
    rise_raw: float = shaping.CELL * math.tan(math.radians(PYRAMID_SLOPE_DEGREES)) / document.height_scale
    steps_from_top: np.ndarray = np.maximum(np.abs(row_offsets), np.abs(column_offsets))
    heights: np.ndarray = np.round((steps_from_top.max() - steps_from_top) * rise_raw).astype(np.int16)
    faces: np.ndarray = np.where(np.abs(column_offsets) >= np.abs(row_offsets), np.where(column_offsets >= 0, 0, 2),
                                 np.where(row_offsets >= 0, 1, 3))
    layers: np.ndarray = (faces if has_face_slots else np.zeros_like(faces)).astype(document.layers.dtype)
    document._apply_plane("heights", slice(0, rows), slice(0, columns), heights, label="Pyramid")
    document._apply_plane("layers", slice(0, rows), slice(0, columns), layers, label="Pyramid faces")
    for slot, z_degrees in enumerate(PYRAMID_FACE_Z_DEGREES):
        document.set_field("terrain.layer_color", {"slot": slot}, ROCK_TEXTURE)
        document.set_field("terrain.layer_tilt_angle", {"slot": slot}, PYRAMID_TILT_DEGREES)
        document.set_field("terrain.layer_z_angle", {"slot": slot}, z_degrees)
    return document


def test_tilted_copies_are_laid_by_facing_and_reruns_reuse_their_slots() -> None:
    source: MapDocument = _pyramid_document(has_face_slots=True)
    profile: PaintProfile = replace(_sample_paint_profile(), slot_shares=((ROCK_TEXTURE, 1.0),))
    facings: dict[int, paint_profile.Facing] = tools_paint_reference.read_slot_facings(source)
    assert sorted(facings) == list(range(PYRAMID_FACE_COUNT))
    for slot, facing in facings.items():
        assert paint_profile.measure_angle_gap_degrees(facing.downhill_degrees,
                                                       slot * PYRAMID_QUARTER_TURN_DEGREES) <= FACING_TOLERANCE_DEGREES
    material_slots: dict[str, int] = tools_paint_reference.choose_material_slots(source, profile, facings)
    materials: dict[str, dict[str, object]] = tools_paint_reference._read_slot_materials(source, material_slots)
    variants: tuple[tools_paint_reference.MaterialVariant, ...] = tools_paint_reference.read_material_variants(
        source, profile, materials, facings)
    assert len(variants) == PYRAMID_FACE_COUNT - 1
    assert all(variant.facing is not None for variant in variants)
    destination: MapDocument = _pyramid_document(has_face_slots=False)
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        profile, "synthetic", None, None, materials, np.zeros(source.layers.shape), source.layers >= 0, variants,
        {ROCK_TEXTURE: facings[material_slots[ROCK_TEXTURE]]})
    hold: np.ndarray = np.zeros_like(source.layers, dtype=bool)
    runs: list[list[int]] = []
    for _run in range(RERUN_COUNT):
        layers: np.ndarray = np.zeros_like(source.layers)
        with destination.agent_step("Facing copies"):
            tools_paint_reference.load_slot_materials(destination, learned, {ROCK_TEXTURE: 0})
            report: list[tools_paint_reference.MaterialVariantReport] = tools_paint_reference.apply_material_variants(
                destination, layers, hold, learned, {ROCK_TEXTURE: 0}, ROAD_PATCH_SEED)
            destination._apply_plane("layers", slice(0, destination.height), slice(0, destination.width), layers,
                                      label="Facing copies")
        json.dumps(report)
        runs.append(sorted(int(entry["slot"]) for entry in report))
    assert len(runs[0]) == PYRAMID_FACE_COUNT - 1
    assert runs[0] == runs[1]
    agreement: float | None = tools_paint_reference._measure_cliff_agreement(
        destination, tools_paint_reference.read_session_facings(destination, learned), source.layers >= 0)
    assert agreement is not None and agreement >= MIN_PYRAMID_CLIFF_AGREEMENT_RATIO


def test_a_lone_tilted_copy_is_not_laid_by_facing() -> None:
    document: MapDocument = _pyramid_document(has_face_slots=True)
    for slot in range(1, PYRAMID_FACE_COUNT):
        document.set_field("terrain.layer_tilt_angle", {"slot": slot}, 0.0)
    assert tools_paint_reference.read_slot_facings(document) == {}


def test_endor_rock_learns_its_tilted_copies_and_not_its_flat_copy(stock_game: headless.Game) -> None:
    document: MapDocument = MapDocument.from_bytes(stock_game.data.read(ENDOR_REFERENCE), persist_cache=False)
    learned: tools_paint_reference.LearnedPaint | None = tools_paint_reference.learn_paint(
        stock_game, document, ENDOR_REFERENCE)
    assert learned is not None
    rock: str = next(texture for texture in learned.base_facings if texture.casefold() == ROCK_TEXTURE.casefold())
    assert learned.slot_materials[rock]["terrain.layer_tilt_angle"] >= tools_paint_reference.FACING_MIN_TILT_DEGREES
    facing_copies: list[tools_paint_reference.MaterialVariant] = [
        variant for variant in learned.material_variants if variant.texture == rock and variant.facing is not None]
    assert len(facing_copies) == PYRAMID_FACE_COUNT - 1
    assert learned.reference_cliff_projection_agreement is not None
    assert learned.reference_cliff_projection_agreement >= MIN_ENDOR_CLIFF_AGREEMENT_RATIO


def test_patch_fit_and_gate_warnings_follow_the_gates() -> None:
    assert tools_paint_reference.is_within_patch_gates(PATCH_FIT_SHAPE, PATCH_FIT_SHAPE)
    assert not tools_paint_reference.is_within_patch_gates(
        replace(PATCH_FIT_SHAPE, p50_hectares=PATCH_FIT_SHAPE.p50_hectares / OFF_GATE_FACTOR), PATCH_FIT_SHAPE)
    under: tools_paint_reference.PaintGate = {"metric": "patch_p50_hectares grass", "value": 0.4, "minimum": 0.7,
                                              "maximum": 2.8, "passed": False}
    assert "seed-independent" in tools_paint_reference.describe_gate_failures([under], {under["metric"]: -1})[0]
    assert "seed-independent" not in tools_paint_reference.describe_gate_failures([under], {under["metric"]: 1})[0]
    tint: list[float] = [1.0, 1.0, 1.0, 1.0]
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        _sample_paint_profile(), "synthetic", None, None,
        {MOSS_BASE: {"terrain.layer_diffuse": tint}, BASE_SURFACE_COPY: {"terrain.layer_diffuse": tint},
         MOSS_SECOND: {"terrain.layer_diffuse": tint}}, np.zeros(1), np.ones(1, dtype=bool))
    assert tools_paint_reference.shows_base_texture(learned, BASE_SURFACE_COPY)
    assert not tools_paint_reference.shows_base_texture(learned, MOSS_SECOND)



def test_single_copy_rock_gets_a_generated_facing_set_and_reruns_reuse_its_slots() -> None:
    """Tatooine has no facing set, so 65% of the ground over 45 degrees took its rock at tilt 0
    (stretched); a generated set of four copies a quarter turn apart faces every cliff, in three extra slots."""
    destination: MapDocument = _pyramid_document(has_face_slots=False)
    destination.set_field("terrain.layer_tilt_angle", {"slot": 0}, 0.0)
    for slot in range(1, PYRAMID_FACE_COUNT):
        destination.set_field("terrain.layer_color", {"slot": slot}, MOSS_BASE)
    profile: PaintProfile = replace(_sample_paint_profile(), slot_shares=((ROCK_TEXTURE, 1.0),),
                                    slot_slope_bands=((ROCK_TEXTURE, *ROCK_BAND_DEGREES),),
                                    slot_carriers=((ROCK_TEXTURE, paint_profile.CARRIER_ROCK),))
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        profile, "synthetic", None, None, tools_paint_reference._read_slot_materials(destination, {ROCK_TEXTURE: 0}),
        np.zeros(destination.layers.shape), destination.layers >= 0)
    painting: tools_paint_reference.LearnedPaint = tools_paint_reference.add_generated_facing_set(
        destination, learned, {ROCK_TEXTURE: 0})
    assert painting.slot_materials[ROCK_TEXTURE][tools_paint_reference.TILT_FIELD] == GENERATED_PYRAMID_TILT_DEGREES
    assert len(painting.material_variants) == PYRAMID_FACE_COUNT - 1 and ROCK_TEXTURE in painting.base_facings
    hold: np.ndarray = np.zeros_like(destination.layers, dtype=bool)
    runs: list[list[int]] = []
    for _run in range(RERUN_COUNT):
        layers: np.ndarray = np.zeros_like(destination.layers)
        with destination.agent_step("Generated facing set"):
            tools_paint_reference.load_slot_materials(destination, painting, {ROCK_TEXTURE: 0})
            report: list[tools_paint_reference.MaterialVariantReport] = tools_paint_reference.apply_material_variants(
                destination, layers, hold, painting, {ROCK_TEXTURE: 0}, ROAD_PATCH_SEED)
            destination._apply_plane("layers", slice(0, destination.height), slice(0, destination.width), layers,
                                      label="Generated facing set")
        json.dumps(report)
        runs.append(sorted(int(entry["slot"]) for entry in report))
    assert len(runs[0]) == PYRAMID_FACE_COUNT - 1
    assert runs[0] == runs[1]
    agreement: float | None = tools_paint_reference._measure_cliff_agreement(
        destination, tools_paint_reference.read_session_facings(destination, painting), destination.layers >= 0)
    assert agreement is not None and agreement >= MIN_PYRAMID_CLIFF_AGREEMENT_RATIO
    with_facings: tools_paint_reference.LearnedPaint = replace(learned, base_facings=painting.base_facings)
    assert tools_paint_reference.add_generated_facing_set(destination, with_facings, {ROCK_TEXTURE: 0}) is with_facings


def _channel_document() -> MapDocument:
    """A straight river channel down the middle column (see CHANNEL_* constants), base ground on its rims."""
    document: MapDocument = MapDocument.new("land", patches="3x3")
    rows: int
    columns: int
    rows, columns = document.heights.shape
    steps_from_axis: np.ndarray = np.abs(np.arange(columns) - columns // 2)[None, :] + np.zeros((rows, 1), dtype=np.int64)
    wall_steps: np.ndarray = np.clip(steps_from_axis - CHANNEL_BED_HALF_WIDTH_CELLS, 0, CHANNEL_WALL_CELLS)
    rise_raw: float = shaping.CELL * math.tan(math.radians(CHANNEL_WALL_SLOPE_DEGREES)) / document.height_scale
    heights: np.ndarray = np.round(wall_steps * rise_raw).astype(np.int16)
    layers: np.ndarray = np.full(heights.shape, CHANNEL_BASE_SLOT, dtype=document.layers.dtype)
    layers[(wall_steps > 0) & (wall_steps < CHANNEL_WALL_CELLS)] = CHANNEL_ROCK_SLOT
    layers[wall_steps == 0] = CHANNEL_SHORE_SLOT
    document._apply_plane("heights", slice(0, rows), slice(0, columns), heights, label="Channel")
    document._apply_plane("layers", slice(0, rows), slice(0, columns), layers, label="Channel paint")
    for slot, texture in ((CHANNEL_BASE_SLOT, MOSS_BASE), (CHANNEL_SHORE_SLOT, CHANNEL_SHORE_TEXTURE),
                          (CHANNEL_ROCK_SLOT, ROCK_TEXTURE)):
        document.set_field("terrain.layer_color", {"slot": slot}, texture)
    document.set_field("terrain.layer_tilt_angle", {"slot": CHANNEL_ROCK_SLOT}, 0.0)
    document.set_field("terrain.water_render_mode", None, "Water")
    document.set_field("terrain.water_table_height", None, CHANNEL_WATER_STEP_RATIO * rise_raw * document.height_scale)
    return document


def test_paint_cliff_facings_lays_channel_walls_by_facing_and_keeps_the_bed(monkeypatch: pytest.MonkeyPatch) -> None:
    """the shore hold kept paint_from_reference's facing set off the channel walls (agreement 0.18 against
    0.93 on other cliffs); paint_cliff_facings lays every wall by facing and leaves the bed band's paint alone."""
    document: MapDocument = _channel_document()
    bed: np.ndarray = tools_paint_reference.find_channel_bed(document)
    walls: np.ndarray = tools_paint_reference.find_cliff_facing_ground(document)
    assert bed.any() and walls.any() and not (bed & walls).any()
    assert (tools_paint_reference.build_paint_hold(document) & walls).any()
    bed_paint_before: np.ndarray = document.layers[bed].copy()
    profile: PaintProfile = replace(_sample_paint_profile(),
                                    slot_shares=((MOSS_BASE, 1 - CHANNEL_ROCK_SHARE_RATIO),
                                                 (ROCK_TEXTURE, CHANNEL_ROCK_SHARE_RATIO)),
                                    slot_slope_bands=((MOSS_BASE, *CHANNEL_BASE_BAND_DEGREES),
                                                      (ROCK_TEXTURE, *ROCK_BAND_DEGREES)),
                                    slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE),
                                                   (ROCK_TEXTURE, paint_profile.CARRIER_ROCK)))
    material_slots: dict[str, int] = {MOSS_BASE: CHANNEL_BASE_SLOT, ROCK_TEXTURE: CHANNEL_ROCK_SLOT}
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        profile, "synthetic", None, None, tools_paint_reference._read_slot_materials(document, material_slots),
        np.zeros(document.layers.shape), document.layers >= 0)
    monkeypatch.setattr(tools_paint_reference, "read_learned_paint", lambda _context, _arguments: learned)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    result: ToolResult = run_tool(context, "paint_cliff_facings", {})
    gates: list[tools_paint_reference.PaintGate] = result.data["gates"]
    bank_metric: str = f"cliff_projection_agreement {tools_paint_reference.REGION_CHANNEL_BANKS}"
    assert any(gate["metric"] == bank_metric for gate in gates)
    assert all(gate["passed"] for gate in gates), gates
    assert len(np.unique(document.layers[walls])) == CHANNEL_WALL_FACINGS
    assert not np.isin(document.layers[walls], [CHANNEL_BASE_SLOT, CHANNEL_SHORE_SLOT]).any()
    assert np.array_equal(document.layers[bed], bed_paint_before)


def test_paint_cliff_facings_keeps_the_reference_cliff_mix(monkeypatch: pytest.MonkeyPatch) -> None:
    """the desert's cliff pass moved every cliff to W_TatRock01 (0.91 of its ground over 35 degrees
    against Tatooine's 0.44); cliffs keep the reference's texture mix, and each rock texture holding a substantial
    share of it is laid by facing in cliff slots of its own, its gentler ground keeping the untilted material."""
    document: MapDocument = _channel_document()
    document.set_field("terrain.layer_color", {"slot": CLIFF_SECOND_ROCK_SLOT}, CLIFF_SECOND_ROCK)
    document.set_field("terrain.layer_tilt_angle", {"slot": CLIFF_SECOND_ROCK_SLOT}, 0.0)
    rows: int = document.heights.shape[0]
    gentle_rock: np.ndarray = np.zeros(document.layers.shape, dtype=bool)
    gentle_rock[:, :CLIFF_SECOND_ROCK_GENTLE_COLUMNS] = True
    flat_paint: np.ndarray = np.where(gentle_rock, CLIFF_SECOND_ROCK_SLOT, document.layers)
    document._apply_plane("layers", slice(0, rows), slice(0, document.layers.shape[1]), flat_paint,
                          label="Gentle second rock")
    walls: np.ndarray = tools_paint_reference.find_cliff_facing_ground(document)
    profile: PaintProfile = replace(_sample_paint_profile(),
                                    slot_shares=((MOSS_BASE, 1 - CHANNEL_ROCK_SHARE_RATIO),
                                                 (ROCK_TEXTURE, CHANNEL_ROCK_SHARE_RATIO),
                                                 (CLIFF_SECOND_ROCK, CHANNEL_ROCK_SHARE_RATIO)),
                                    slot_slope_bands=((MOSS_BASE, *CHANNEL_BASE_BAND_DEGREES),
                                                      (ROCK_TEXTURE, *ROCK_BAND_DEGREES),
                                                      (CLIFF_SECOND_ROCK, *CHANNEL_BASE_BAND_DEGREES)),
                                    slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE),
                                                   (ROCK_TEXTURE, paint_profile.CARRIER_ROCK),
                                                   (CLIFF_SECOND_ROCK, paint_profile.CARRIER_ROCK)),
                                    cliff_texture_shares=tuple(CLIFF_MIX_SHARES.items()))
    material_slots: dict[str, int] = {MOSS_BASE: CHANNEL_BASE_SLOT, ROCK_TEXTURE: CHANNEL_ROCK_SLOT,
                                      CLIFF_SECOND_ROCK: CLIFF_SECOND_ROCK_SLOT}
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        profile, "synthetic", None, None, tools_paint_reference._read_slot_materials(document, material_slots),
        np.zeros(document.layers.shape), document.layers >= 0)
    monkeypatch.setattr(tools_paint_reference, "read_learned_paint", lambda _context, _arguments: learned)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    result: ToolResult = run_tool(context, "paint_cliff_facings", {})
    assert all(gate["passed"] for gate in result.data["gates"]), result.data["gates"]
    names: list[str] = list(document.layer_names or ())
    wall_textures: np.ndarray = np.array([names[slot] for slot in document.layers[walls]])
    for texture, share in CLIFF_MIX_SHARES.items():
        assert np.mean(wall_textures == texture) == pytest.approx(share, abs=CLIFF_MIX_TOLERANCE), texture
    for rock in (ROCK_TEXTURE, CLIFF_SECOND_ROCK):
        assert len(np.unique(document.layers[walls][wall_textures == rock])) == CHANNEL_WALL_FACINGS, rock
    assert (document.layers[gentle_rock & ~walls] == CLIFF_SECOND_ROCK_SLOT).all()
    assert fields.read_value(document, "terrain.layer_tilt_angle", {"slot": CLIFF_SECOND_ROCK_SLOT}) == 0.0


def test_patch_gates_leave_held_route_and_plate_paint_out() -> None:
    """the 15 ha W_Sand_Smth00 ford and plate paint and the W_TatRockChannel canyon bed were judged as
    patches; patch shapes are measured outside held paint, and a patch texture the routes carry is not judged."""
    document: MapDocument = MapDocument.new("land", patches="2x2")
    document.set_field("terrain.layer_color", {"slot": 0}, MOSS_BASE)
    document.set_field("terrain.layer_color", {"slot": 1}, ROAD_PATCH_SAND)
    layers: np.ndarray = np.zeros_like(document.layers)
    layers[slice(*HELD_ROAD_ROWS), :] = 1
    rows: slice = slice(OPEN_PATCH_CORNER_CELLS[0], OPEN_PATCH_CORNER_CELLS[0] + OPEN_PATCH_SIDE_CELLS)
    columns: slice = slice(OPEN_PATCH_CORNER_CELLS[1], OPEN_PATCH_CORNER_CELLS[1] + OPEN_PATCH_SIDE_CELLS)
    layers[rows, columns] = 1
    document._apply_plane("layers", slice(0, document.height), slice(0, document.width), layers, label="Road")
    hold: np.ndarray = np.zeros_like(layers, dtype=bool)
    hold[slice(*HELD_ROAD_ROWS), :] = True
    patch_hectares: float = OPEN_PATCH_SIDE_CELLS ** 2 * shaping.CELL ** 2 / paint_profile.SQUARE_WORLD_PER_HECTARE
    with_road: float = tools_paint_reference.measure_open_patch_shapes(document, np.zeros_like(hold))[ROAD_PATCH_SAND][1]
    open_only: float = tools_paint_reference.measure_open_patch_shapes(document, hold)[ROAD_PATCH_SAND][1]
    assert with_road > patch_hectares * tools_paint_reference.PATCH_SHAPE_REFERENCE_LIMIT_RATIO
    assert open_only == pytest.approx(patch_hectares, rel=tools_paint_reference.PATCH_SHAPE_REFERENCE_LIMIT_RATIO - 1)
    profile: PaintProfile = replace(
        _sample_paint_profile(), slot_shares=((MOSS_BASE, 0.9), (ROAD_PATCH_SAND, 0.1)),
        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE), (ROAD_PATCH_SAND, paint_profile.CARRIER_PATCH)),
        slot_patch_shapes=((ROAD_PATCH_SAND, patch_hectares, patch_hectares, 1.0),), slot_context_correlations=())
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        profile, "synthetic", None, None, {MOSS_BASE: {}, ROAD_PATCH_SAND: {}}, np.zeros(1), np.ones(1, dtype=bool))
    session: tools_paint_reference.SessionPaint = tools_paint_reference.SessionPaint(
        profile, None, None, 0, 0.0, {}, open_patch_shapes={ROAD_PATCH_SAND: (with_road, with_road, 1.0)})
    novelty: novelty_calibration.NoveltyReading = novelty_calibration.describe_novelty(0.0, None)
    patch_metric: str = f"patch_p90_hectares {ROAD_PATCH_SAND}"
    judged: list[tools_paint_reference.PaintGate] = tools_paint_reference._judge_gates(session, learned, novelty)
    assert not next(gate for gate in judged if gate["metric"] == patch_metric)["passed"]
    skipped: list[tools_paint_reference.PaintGate] = tools_paint_reference._judge_gates(
        session, learned, novelty, frozenset({ROAD_PATCH_SAND}))
    assert all(gate["metric"] != patch_metric for gate in skipped)


def test_zone_textures_are_judged_as_one_zone() -> None:
    """the zone region places the zone textures, so their patch-shape and context gates are left out
    and the zone's half-map ratio and largest opened piece are judged against the reference instead."""
    profile: PaintProfile = replace(
        _sample_paint_profile(), slot_shares=((MOSS_BASE, 0.8), (DIRT, 0.2)),
        slot_carriers=((MOSS_BASE, paint_profile.CARRIER_BASE), (DIRT, paint_profile.CARRIER_PATCH)),
        slot_patch_shapes=((DIRT, 1.0, 1.0, 1.0),), slot_context_correlations=((DIRT, ZONE_TEST_CONTEXT_CORRELATION),),
        zone_textures=(DIRT,), zone_half_map_ratio=ZONE_TEST_HALF_MAP_RATIO,
        zone_largest_piece_hectares=ZONE_TEST_PIECE_HECTARES)
    learned: tools_paint_reference.LearnedPaint = tools_paint_reference.LearnedPaint(
        profile, "synthetic", None, None, {MOSS_BASE: {}, DIRT: {}}, np.zeros(1), np.ones(1, dtype=bool))
    # Patches far off the reference's size and no context: both texture gates would fail.
    session: tools_paint_reference.SessionPaint = tools_paint_reference.SessionPaint(
        profile, None, None, 0, 0.0, {DIRT: 0.0}, open_patch_shapes={DIRT: (0.01, 0.01, 1.0)})
    novelty: novelty_calibration.NoveltyReading = novelty_calibration.describe_novelty(0.0, None)
    judged: list[str] = [gate["metric"] for gate in tools_paint_reference._judge_gates(session, learned, novelty)]
    assert f"patch_p90_hectares {DIRT}" in judged and f"context_correlation {DIRT}" in judged
    zoned: list[str] = [gate["metric"] for gate in tools_paint_reference._judge_gates(session, learned, novelty,
                                                                                      zone_textures=frozenset({DIRT}))]
    assert all(DIRT not in metric for metric in zoned)
    inside: tools_paint_reference.ZonePaint = tools_paint_reference.ZonePaint((DIRT,), ZONE_TEST_HALF_MAP_RATIO,
                                                                              ZONE_TEST_PIECE_HECTARES)
    gates: list[tools_paint_reference.PaintGate] = tools_paint_reference.judge_zone_gates(inside, profile)
    assert all(gate["passed"] and gate["replaces_texture_gates"] == [DIRT] for gate in gates)
    scattered: tools_paint_reference.ZonePaint = replace(inside, half_map_ratio=paint_profile.MAJORITY_RATIO,
                                                         largest_piece_hectares=ZONE_TEST_PIECE_HECTARES / 4)
    assert not any(gate["passed"] for gate in tools_paint_reference.judge_zone_gates(scattered, profile))
