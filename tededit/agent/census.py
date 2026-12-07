"""Build and search the disk-cached all-map census; CLI: python -m tededit.agent.census."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import re
from pathlib import Path
from statistics import median
import tempfile
from typing import Any, Literal, NotRequired, TypedDict, cast, get_args

import numpy as np

from tededit import (
    balance,
    game_templates,
    gamedata,
    gameplay,
    headless,
    kernel,
    paths,
    shaping,
    slope_rule,
    terrain_noise,
)
from tededit.agent.authoring import (
    district,
    forest_ground,
    landmarks,
    paint_profile,
    relief_profile,
    route_profile,
    sites,
    tier_profile,
    water_profile,
    woodland,
)
from tededit.catalogue import build_xml_catalogue
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.model import ObjectInfo
from tededit.progress import Progress
from tededit.sidecar import Sidecar
from tededit.templates import TemplateChoice, TemplateProvider
from . import bridge_decks, compositions, layer_profiles, reference, regularity, tools_objects
from .census_symmetry import XY_DIMENSIONS, REFLECTIONS, SymmetryResult, compute_symmetry, transform_points
from .regularity import RegularityMetrics, find_regular_shapes
from .reference_spatial import nearest_distances

CACHE_VERSION = 53
ALL_MAPS_PATTERN = "DATA/ART/MAPS/*.TED"
# Uncached maps are described in worker processes from this many on: each worker first
# loads the install's names and XML (~5 s), which a short build does not repay.
PARALLEL_MIN_UNCACHED_MAPS = 8
REFERENCE_DEPARTURE_FACTOR_RATIO = 1.3
# A flat outer border dilutes a steep play area in whole-map slope metrics (whole-map steep band
# 12.07% against Tatooine's 12.08%, playable 17.3% against 8.7%), so the planet reference judges slope on the
# playable mask, measured as compare_views' strip does; the whole-map metrics stay for the IQR and rim checks.
PLAYABLE_SLOPE_METRICS = ("playable_mean_slope_degrees", "playable_steep_share")
# Stored carved channels (river beds, dry canyons, carved trenches) have no counterpart on the planet reference, so
# playable slope is measured outside them and their playable share reported beside it, only on maps holding one
#.
CARVED_CHANNEL_SHARE_METRIC = "playable_carved_channel_share"
# The slope plane reads each vertex's neighbours, so the vertex just outside a channel's reach reads its wall.
CARVED_CHANNEL_SLOPE_MARGIN_CELLS = 1
# generate_canyon's records (tools_canyon.CanyonRecord), keyed by stored path name. A canyon's walls and benches reach
# past its recipe's half width plus bank, so each record keeps the
# vertices the canyon cut as row runs [row, first column, end column), and census reads a canyon by that footprint.
# A river keeps its recipe reach.
CANYON_RECORDS_SIDECAR_KEY = "agent_canyon_networks_v1"
CANYON_FOOTPRINT_RUNS_FIELD = "footprint_runs"
# The same border dilution flattens height spread: a flat district plate read 34 against Mandalore's 86 (u31 report).
PLAYABLE_RELIEF_METRICS = ("playable_standard_deviation_world_units",)
# Share of the map below the water table while water renders: Mandalore's water canyons hold 9% (u31 report). It is
# judged against the planet reference, else the median of the planet's family pool (or of the shipped cohort).
WATER_BED_METRIC = "water_bed_share"
# A target at or under this share is a dry map, which allows the session no more than this share either: a new map
# renders water at table 0, which flooded 62% of the arid layer replay's low relief.
DRY_MAP_MAX_WATER_BED_SHARE = 0.005
# The water layer's metrics (water_profile.WaterProfile) describe the map; only the planet reference judges them, and
# only the pond count, since a cohort of mostly dry maps would ask every pond to go. A pond reference asks for at
# least this share of its pond density (the gate the pond tool is built to: half the reference's count).
WATER_LAYER_METRICS = ("pond_count_per_km2", "pond_depth_world", "shore_slope_degrees", "interior_pond_share",
                       "pond_bed_share", "pond_shallow_share")
POND_COUNT_METRIC = "pond_count_per_km2"
# Share of the map under water inside a stored River's reach (bed and flooded banks). On a map storing a River it is
# reported apart and taken off water_bed_share before that is judged, so a requested river does not use up the
# reference's pond water (r49b forest: the river alone held 4.1% of a 4.2% cap and no pond was sunk).
CHANNEL_BED_METRIC = "channel_bed_share"
# Share of the map under water in pieces no water tool recorded (tools_water.find_unrecorded_water), on a map that
# records some water. The water gate counts recorded water only, so it is taken off water_bed_share too: an earlier run
# Dantooine's wreck crater held 0.0102 of its 0.0264. check_map warns of each such piece.
UNRECORDED_WATER_METRIC = "unrecorded_water_share"
MIN_POND_COUNT_REFERENCE_RATIO = 0.5
# A River stored with this passability is a draped stream;
# every other River keeps a river rule or water in its bed, and a dry bed stores no river track.
DRAPED_STREAM_PASSABILITY = "Off"
POND_COUNT_HINT = "Too few ponds against the reference: call sink_ponds, which sinks its learned pond count."
# The route layer's metrics (route_profile.RouteProfile, named "route_...") describe the map, since all shipped land
# maps but Endor measure no trail web; a planet reference with a web judges its density metrics within
# REFERENCE_DEPARTURE_FACTOR_RATIO, and a reference without one sets no bound.
ROUTE_METRIC_PREFIX = layer_profiles.LAYER_TYPES_AND_METRIC_PREFIXES["routes"][1]
ROUTE_REFERENCE_METRICS = ("route_junctions_per_km", "route_enclosed_cells_per_km2")
# The route purpose census (route_profile.PurposeProfile, "purpose_...") only describes the map here; the purpose
# gate that judges it belongs to apply_layout (plan Task R4).
PURPOSE_METRIC_PREFIX = layer_profiles.LAYER_TYPES_AND_METRIC_PREFIXES["route_purpose"][1]
# The forest census (forest_ground.ForestProfile, "forest_...") only describes the map here; close_forest_ground's
# forest_gate judges it against the planet reference.
FOREST_METRIC_PREFIX = layer_profiles.LAYER_TYPES_AND_METRIC_PREFIXES["forest"][1]
# The tier census (tier_profile.TierProfile, "tier_...", measured only for tier-class relief) only describes the map
# here; the relief layer's gate judges the tier level shares against the planet reference.
TIER_METRIC_PREFIX = layer_profiles.LAYER_TYPES_AND_METRIC_PREFIXES["tiers"][1]
# The absolute height bands (reference.HEIGHT_BAND_EDGES_WORLD_UNITS) follow each map's floor datum, which the relief
# layer sets from the planet reference's learned floor, so a mixed-planet IQR judges the datum, not the relief (an earlier run
# desert: middle band 84.7% against an IQR of 17-34%, Tatooine itself 75.7%). They only describe the map.
HEIGHT_BAND_METRIC_PREFIX = "height_band_"
ROUTE_WEB_HINT = ("Replan the trail web with plan_layout (it learns the reference's route profile and closes eyelets "
                  "and rungs to its junction and cell densities), then apply_layout.")
ROCK_TEXTURE_SHARE_METRIC = "rock_texture_share"
REFERENCE_TERRAIN_METRICS = (*PLAYABLE_SLOPE_METRICS, *PLAYABLE_RELIEF_METRICS, "slope_band_flat_share",
    "standard_deviation_world_units", ROCK_TEXTURE_SHARE_METRIC, "straight_band_slope_count", "fine_relief_rms_world_units",
    WATER_BED_METRIC)
BUILT_FRAME_MIN_TEXTURE_SHARE_RATIO = 0.20
BUILT_FRAME_MIN_BUILDING_SHARE_RATIO = 0.50
BUILT_FRAME_MIN_BUILDING_COUNT = 3
BASE_DRESSING_RADIUS_WORLD_UNITS = 300.0
LANDMARK_LINK_WORLD_UNITS = 180.0
LANDMARK_MIN_SPAN_WORLD_UNITS = 120.0
LANDMARK_MIN_OBJECTS = 3
# These named families identify substantial scenery without loading renderer/model bounds.
LARGE_PROP_TYPE_FAMILIES = ("ruin", "wreck", "temple", "fortress", "arch", "statue", "tower", "building", "hangar")
# Debris counts towards a landmark only beside a large prop: place_landmark's crashed ship is one wreck and five
# PROP_DEBRIS_GEN pieces, which read as no landmark when only the wreck counted.
LANDMARK_DEBRIS_TYPE_FAMILIES = ("debris",)
# place_landmark's records (kind, object ids, radius), written by views.record_landmark under views.AUTHORED_LANDMARKS_KEY;
# census cannot import views, which imports census.
AUTHORED_LANDMARKS_SIDECAR_KEY = "agent_landmarks_v1"
TEXTURE_SHORT_LAGS_VERTICES = (1, 2, 3)
TEXTURE_LONG_LAG_START_VERTICES = 7
TEXTURE_LONG_LAG_STOP_VERTICES = 20
TEXTURE_LONG_LAGS_VERTICES = tuple(range(TEXTURE_LONG_LAG_START_VERTICES, TEXTURE_LONG_LAG_STOP_VERTICES))
TEXTURE_REPEAT_SLOT_COUNT = 2
MIN_ROAD_TRACK_SAMPLES = 3
MIN_ROAD_TRACK_LENGTH_SIDE_RATIO = 0.10
# Planet metadata, rather than a guessed texture palette, determines the cohort.
BIOME_PLANETS: dict[str, tuple[str, ...]] = {
    "temperate": ("alderaan", "bothawui", "dantooine", "endor", "naboo", "yavin", "forest", "temperate"),
    "arid": ("geonosis", "hypori", "kessel", "ryloth", "saleucami", "tatooine", "utapau", "desert", "arid"),
    "swamp": ("dagobah", "dathomir", "felucia", "honoghr", "swamp"),
    "volcanic": ("shola", "mustafar", "volcanic"),
    "ice": ("hoth", "polus", "ice"),
    "built": ("bespin", "corellia", "kamino", "mandalore", "coruscant", "urban", "built"),
}
CENSUS_DETAIL_METRICS = ("layout_mirror_ratio", "texture_repeat_score", "landmark_count",
                         "base_dressing_density", "lane_width_variation_ratio", "base_plate_contrast")
LOWER_BOUND_METRICS = ("landmark_count", "base_dressing_density", "lane_width_variation_ratio", "base_plate_contrast")
UPPER_BOUND_METRICS = ("layout_mirror_ratio", "texture_repeat_score")
BIOME_METRICS = ("texture_slots_above_min_share", "top_texture_share", "top_three_texture_share",
                 "texture_transition_share", "texture_repeat_score", "object_clustering_ratio",
                 "object_clustering_worst_ratio", "density_per_hectare", "base_dressing_density")
# Central edge transects exclude the corners where two border bands overlap.
RIM_EDGE_SAMPLE_START_RATIO = 0.30
RIM_EDGE_SAMPLE_END_RATIO = 0.70
FLAT_PLAYABLE_RIM_RELIEF_RATIO = 1.0
MIN_COMPARISON_MAPS = 4
# Shipped non-frames have absent transects or width variation >= 2.265;
# mountain frames span 0.706..1.732, plateaus 0.016..0.050 and area >= 0.364.
NO_FRAME_MIN_WIDTH_VARIATION_RATIO = 2.0
PLATEAU_MIN_AREA_SHARE_RATIO = 0.30
PLATEAU_MAX_WIDTH_VARIATION_RATIO = 0.35
RIM_HEIGHT_VARIATION_MARGIN_RATIO = 0.005
# Catalogue families include TREE/PALM, ROCK/BOULDER and planet abbreviations.
TREE_TYPE_NAME_FAMILIES = ("tree", "palm")
ROCK_TYPE_NAME_FAMILIES = ("rock", "boulder")
# object_clustering_worst_ratio swung on 2-3 stray palms and pines (2 far-apart objects read 2.01).
# The smallest category on a shipped land skirmish map is Polus's 15 other props (Naboo's single tree aside, which
# has no ratio), so a smaller category cannot set the worst value; shipped rows keep theirs.
MIN_WORST_CLUSTERING_CATEGORY_OBJECTS = 15
RIM_HIGH_RISE_WORLD_UNITS = 60.0
# on tier relief the whole play median sits on one level, so a rim beside the lower level had to rise a
# whole tier spacing more to count (the west rim beside the -89 level counted 0.000 of the map against
# 0.039 over its own ground). frame_map reads a tier map's rim rise over the play ground beside it instead: the
# median of the play area within this distance of the vertex's nearest playable-bound vertex. Census rows keep the
# whole play median: 13 of the 24 shipped land maps count two flat levels, and read locally Utapau's plateau, Naboo's
# and Polus's mountain frames would change class.
RIM_LOCAL_DATUM_RADIUS_WORLD = 400.0
# The raised/wet/built ray rule uses the same visible rise as rim area, not terrain noise.
RIM_COVERAGE_RISE_WORLD_UNITS = RIM_HIGH_RISE_WORLD_UNITS
CITY_EDGE_RADIUS_WORLD_UNITS = 100.0
CITY_EDGE_TYPE_FAMILIES = ("buildfacade", "building", "city", "wall", "platform")
RIM_COVERAGE_METRICS = ("rim_perimeter_coverage", "longest_uncovered_rim_world")
# A play area flatter than its frame cohort's flattest map reads as a tray under any rim, so these
# gate on the cohort floor like the rim metrics.
INTERIOR_RELIEF_METRICS = ("playable_neighbour_rms_delta_world_units", "standard_deviation_world_units")
INTERIOR_RELIEF_HINT = ("Add broad hills (amplitude 80-150, feature scale 500-900) over a third of the play area, "
                        "then smaller hills at 200-300.")
INTERIOR_RELIEF_ABOVE_HINT = "Lower the tallest relief with smooth_relief; never add hills."
# whole-map height deviation read 70.8 against Endor's 44.7 while the play area's own deviation passed,
# because the frame doubled the rim; the hint said "Add broad hills". A whole-map excess the play area does not
# share lies in the rim, which only frame_map can lower.
RIM_DEVIATION_HINT = ("The play area's own height deviation matches the reference, so the excess is the rim: rebuild "
                      "it with frame_map, which keeps the rim within the reference's height; relief tools cannot "
                      "lower it.")
# a frameless desert's whole-map excess was its border relief, and RIM_DEVIATION_HINT sent the agent to
# frame_map, which a frame_type none map does not use.
BORDER_RELIEF_DEVIATION_HINT = ("The play area's own height deviation matches the reference, so the excess is the "
                                "border relief outside the play area: lower it there with smooth_relief or "
                                "offset_heights; this map has no frame for frame_map to rebuild.")
RIM_RISE_METRIC = "rim_rise_world_units"
RIM_RISE_HINT = ("The rim stands taller over the play area than the reference's: rebuild it with frame_map, which caps "
                 "rim heights at the reference's.")
# frame_map records here the rim rise its planet reference allows (REFERENCE_DEPARTURE_FACTOR_RATIO times the
# reference's), so later water edits can warn when they push the rise past it without reopening the shipped map.
RIM_RISE_LIMIT_SIDECAR_KEY = "agent_rim_rise_limit_v1"
RIM_VERY_STEEP_SLOPE_DEGREES = 60.0
CLIFF_SLOPE_DEGREES = 35.0
MAX_EDIT_STEEP_NON_ROCK_SHARE_RATIO = 0.95
# Embedded shipped diffuse names include EndrRock, TatRockChannel and Temperate_Cliff.
ROCK_TEXTURE_NAME_FAMILIES = ("rock", "cliff")
CLIFF_TEXTURE_HINT = "auto_paint a cliff texture on steep slopes and add rock props at the foot."
# Busy relief is short-wavelength folding of open ground. Cliffs, outcrops and canyon walls are meant to be sharp and
# hold most of a shipped map's fine relief (Tatooine 8.1 world units with them, 4.1 without), so ground within the
# clearance of a cliff is left out, as are recorded districts and stored path corridors that reshape the ground
# (carved or graded: rivers, canyons), which smooth_relief keeps. A road that follows the terrain uncarved stays open
# ground, as shipped maps' roads are: left out, a road web along smooth valley floors raised the open ground's RMS by
# a sixth with no relief changed (R5b, the temperate layer replay's 4.62 to 5.44 at the routes layer).
# W9 calibration: the design notes recorded test results.
FINE_RELIEF_SCALE_WORLD = 300.0
FINE_RELIEF_CLIFF_CLEARANCE_WORLD = 80.0
FINE_RELIEF_HINT_ABOVE = ("Many small folds or rills on open ground: run smooth_relief at its defaults over the busy "
                          "area (a polygon needs falloff), twice if needed, and do not erode again; erosion adds rills.")
FINE_RELIEF_HINT_BELOW = "Open ground is smoother than the reference: add low hills at feature scale 200-300."
# Tonal structure and relief shape: shipped natural ground is crisp dark patches between pale ground
# and moderate mounds between flats; soft rules, heavy mottle and sculpt blobs give one blurred tone and a few big
# blobs. W10 calibration: the design notes recorded test results.
# Rec. 601 luma weights for red, green and blue.
TEXTURE_LUMINANCE_WEIGHTS = (0.299, 0.587, 0.114)
RELIEF_BLOB_BAND_LOW_WORLD = 250.0
RELIEF_BLOB_BAND_HIGH_WORLD = 900.0
TEXTURE_EDGE_CONTRAST_MIN_REFERENCE_RATIO = 0.7
RELIEF_BLOB_KURTOSIS_MAX_REFERENCE_RATIO = 1.3
# The proposed cap of 7.0 flagged shipped Bothawui (7.74), Utapau (7.92) and Hypori (10.29), so the cap sits at the
# first clean value and the planet-reference ratio carries the check (Tatooine 5.45, Endor 5.22).
RELIEF_BLOB_KURTOSIS_MAX = 10.3
# Relief evenness: heap share in the inner third of the playable area over the outer third, by distance
# from the centre in half-extents. an earlier run smoothed the middle flat after shape_reference_relief and left heaps only
# by the rim. Judged against the reference's own ratio within this band.
RELIEF_EVENNESS_METRIC = "relief_evenness_ratio"
RELIEF_EVENNESS_INNER_MAX_RADIUS_RATIO = 1 / 3
RELIEF_EVENNESS_OUTER_MIN_RADIUS_RATIO = 2 / 3
RELIEF_EVENNESS_MIN_REFERENCE_RATIO = 0.7
RELIEF_EVENNESS_MAX_REFERENCE_RATIO = 1.4
# Judged only against the planet reference and the absolute blob cap: the all-biome IQR mixes one-slot moons with
# four-tone forests, so it says nothing about either.
TONE_AND_SHAPE_METRICS = ("texture_edge_contrast", "relief_blob_kurtosis", RELIEF_EVENNESS_METRIC)
# paint_from_reference regenerates rock and patch paint; trails and shores are painted by their own layers.
PAINT_FROM_REFERENCE_HINT = ("paint_from_reference rebuilds the rock and patch paint from the reference; a trail "
                             "carrier comes from apply_layout's trail web and a shore carrier from the water layer.")
PAINT_METRIC_PREFIX: str
_, PAINT_METRIC_PREFIX = layer_profiles.LAYER_TYPES_AND_METRIC_PREFIXES["paint"]
TEXTURE_EDGE_CONTRAST_HINT = (
    "Ground reads as one blurred tone: paint rock and the darker ground as crisp patches (auto_paint blend at most "
    "30 world units, paint_texture polygons with the default edge roughness), keep the planet's dark slot in the set, "
    "and use mottle at most once at strength 0.35; height-band rules on rolling ground paint contour lines.")
# Relief hints name shape_reference_relief's massif report, the one tool that controls massif count, size
# and spacing; shape_landform is steep-capped and smooth_relief flattens the interior, so neither can repair them.
RELIEF_BLOB_KURTOSIS_HINT = (
    "Relief is a few large blobs: read shape_reference_relief's massif report (largest massif against the learned "
    "90th percentile, massif count, corridor width); if relief was sculpted by hand, regenerate it with "
    "shape_reference_relief mode replace; do not add shape_landform ridges or smooth_relief.")
RELIEF_EVENNESS_HINT_BELOW = (
    "The middle of the play area holds fewer heaps than the reference: do not smooth_relief across the interior; "
    "shape_reference_relief places massifs by the reference's evenness and its massif report shows where they stand. "
    "A River's graded corridor levels the heaps it crosses: carve_path reports heap_levelled_hectares and the "
    "evenness before and after; route a River between massifs rather than through the middle's heaps.")
RELIEF_EVENNESS_HINT_ABOVE = (
    "Heaps crowd the middle while the outer play area is flatter than the reference: shape_reference_relief places "
    "massifs by the reference's evenness; check its massif report before adding relief by hand.")
# Similarity uses typed, symmetric nearest neighbours in normalised map coordinates.
# Built planets. A city is judged by its urban modules per hectare of recorded district against the
# planet reference's city (the bounding box of its dense module cells); maps without a recorded district skip the check. Open-ground
# patches must step clearly in tone from the base ground: four mid tones within 0.1 luminance read as a repeating
# blotch pattern. W12-city calibration: the design notes recorded test results.
# Fence and building densities are judged apart (u31 report): a walls-only plate matched the combined density.
URBAN_DENSITY_METRICS = ("urban_modules_per_district_hectare", "urban_fence_modules_per_district_hectare",
                         "urban_building_modules_per_district_hectare")
# Terrain under crest modules above terrain under tunnels; a flat plate of walls reads as a walled yard.
RAMPART_HEIGHT_METRIC = "rampart_height_world"
BUILT_PLANET_METRICS = (*URBAN_DENSITY_METRICS, RAMPART_HEIGHT_METRIC, "patch_tone_contrast")
URBAN_DISTRICT_BASIS_RECORDED = "recorded district"
URBAN_DISTRICT_BASIS_CITY_EXTENT = "dense-cell city extent"
# a review 7 proposed 0.08; shipped Corellia measures 0.064 and Hypori 0.066, so the floor sits below them.
PATCH_MIN_TONE_STEP = 0.06
URBAN_MODULES_HINT_BELOW = (
    "The city is thin: read reference_profile urban_modules, build_district with composition walled on a wall-and-tunnel "
    "reference and keep block_size_range at its wall_row_spacing_world; add a smaller facade or wall type, never larger blocks.")
URBAN_MODULES_HINT_ABOVE = "The district is denser than the reference city: enlarge the district or lower density."
URBAN_BUILDING_MODULES_HINT_BELOW = (
    "The district has fewer buildings than the reference city: supply the reference's own facade types in "
    "building_types (square BUILDFACADE types stand on rampart crests in composition walled).")
RAMPART_HEIGHT_HINT_BELOW = (
    "The city walls stand on flat ground: build_district composition walled with rampart_height and rampart_width at "
    "reference_profile urban_modules rampart_height_world and rampart_width_world.")
RAMPART_HEIGHT_HINT_ABOVE = "The ramparts are taller than the reference's: lower build_district rampart_height."
WATER_BED_HINT_BELOW = (
    "Too little ground lies below the water table: set water_render_mode Water and cut water channels with carve_path "
    "recipe River so their beds sit below terrain.water_table_height.")
# A reference with ponds is short of pond water, not of channels: an earlier forest test's later edits took its ponds under the
# floor and the River hint sent the agent to the wrong tool.
WATER_BED_HINT_BELOW_PONDS = (
    "Too little ground lies below the water table: call sink_ponds again; it tops the ponds up to the reference's "
    "pond share and keeps the ponds already sunk.")
WATER_BED_HINT_ABOVE = "Too much ground lies below the water table: raise flooded low ground or narrow the channels."
WATER_BED_HINT_DRY = ("The target is dry, so no water may show: sink_ponds sets the water the way a dry reference "
                      "has it, or set terrain.water_render_mode None with set_map_fields.")
PLAYABLE_RELIEF_HINT_BELOW = "The play area is flatter than the reference: raise terraces, ramparts or mesas."
PLAYABLE_RELIEF_HINT_ABOVE = "The play area varies more in height than the reference: flatten tiers or lower peaks."
PATCH_TONE_CONTRAST_HINT = (
    "Second-ground patches are too close in tone to the base: paint them in one dark slot that differs clearly from "
    "the base, not several mid tones of equal size.")
LAYOUT_MATCH_DISTANCE_RATIO = 0.04
LAYOUT_SIMILARITY_MARGIN_RATIO = 0.02
MIN_LAYOUT_SIMILARITY_RATIO = 0.25
PROFILE_RANGE_MARGIN_RATIO = 0.02
RIM_WIDTH_VARIATION_MARGIN_RATIO = 0.005
FAR_OUTSIDE_IQR_RATIO = 1.0
TOP_TYPES_PER_CATEGORY = 5
DEFAULT_LIMIT_MAPS = 30
TEXTURE_SLOT_MIN_SHARE_RATIO = 0.005
TOP_TEXTURE_SLOT_COUNT = 3
DEFAULT_COMPARISON_SIZE_RATIO = 1.5
# A missing gameplay object always ranks as a far departure: the map cannot play like a shipped one.
GAMEPLAY_SHORTFALL_DISTANCE_RATIO = FAR_OUTSIDE_IQR_RATIO + 1
# The reason a pool departure is listed near although it lies far outside the pool: the planet reference's own value
# is within FAR_OUTSIDE_IQR_RATIO IQR of the map's (_anchor_departures_to_reference).
NEAR_REFERENCE_REASON = "near_reference"
# Where the pool's IQR collapses (object_row_count: most shipped maps 0), an IQR has no width to measure closeness by,
# and the one-unit floor of distance_outside_iqr_ratio would wave a small ratio metric through; closeness to the
# reference is then the reference-judged metrics' factor band around the reference's own value.
COLLAPSED_IQR_REFERENCE_FACTOR_RATIO = REFERENCE_DEPARTURE_FACTOR_RATIO
COMPARISON_QUANTILES = (0.25, 0.50, 0.75)
# Team layouts are keyed "team:NN" (gameplay.start_markers); EaW-layout starts ("owner:N") have no Team points.
TEAM_KEY_PREFIX = "team:"
TEAM_REINFORCEMENT_CATEGORY = "team_{team:02d}_reinforcement_points"
FrameType = Literal["mountain", "plateau", "none"]


class RimCoverage(TypedDict):
    rim_perimeter_coverage: float
    longest_uncovered_rim_world: float


class RimProfile(RimCoverage):
    rim_area_share: float
    rim_built_texture_share: float
    rim_building_object_share: float
    rim_width_variation_ratio: float
    rim_height_variation_ratio: float
    rim_mean_width_world_units: float
    rim_neighbour_rms_delta_world_units: float
    playable_neighbour_rms_delta_world_units: float
    rim_relief_ratio: float
    rim_very_steep_share: float


class LayoutSimilarityMatch(TypedDict):
    map: str
    similarity: float


class LayoutPoint(TypedDict):
    family: str
    type: str
    position_ratio: list[float]


class PlayableInsetRow(TypedDict):
    # Distances in from each map edge (reference.PlayableInset), not coordinates: max_x is the far-edge inset.
    min_x: float
    min_y: float
    max_x: float
    max_y: float


class CensusRow(TypedDict):
    map: str
    kind: str
    planet: str | None
    environments: list[str]
    skydomes: list[str]
    source: str
    role: str
    size_world_units: list[float]
    playable_inset_world: NotRequired[PlayableInsetRow | None]
    area_hectares: float
    num_players: int | None
    terrain: dict[str, Any] | None
    gameplay_layout: dict[str, Any]
    symmetry: SymmetryResult
    landform_descriptors: list[str]
    texture_palette: list[dict[str, Any]]
    categories: list[dict[str, Any]]
    field_types: list[str]
    backdrop_types: list[str]
    planet_types: list[str]
    density_per_hectare: float
    distinct_type_count: int
    object_clustering_ratio: float | None
    object_clustering_by_category: dict[str, float | None]
    object_clustering_worst_ratio: float | None
    # The category that sets object_clustering_worst_ratio; None with no category large enough to judge.
    object_clustering_worst_category: NotRequired[str | None]
    space_metrics: dict[str, float]
    straight_edge_ratio: float
    regular_arc_ratio: float
    object_row_count: int
    straight_band_slope_count: int
    layout_points: list[LayoutPoint]
    layout_mirror_ratio: NotRequired[float]
    layout_mirror_axis: NotRequired[str]
    texture_repeat_score: NotRequired[float]
    landmark_count: NotRequired[int]
    base_dressing_density: NotRequired[float | None]
    base_dressing_by_base: NotRequired[dict[str, float]]
    base_dressing_worst_base: NotRequired[str | None]
    base_plate_contrast: NotRequired[float | None]
    lane_width_variation_ratio: NotRequired[float | None]
    urban_modules_per_district_hectare: NotRequired[float | None]
    urban_fence_modules_per_district_hectare: NotRequired[float | None]
    urban_building_modules_per_district_hectare: NotRequired[float | None]
    urban_district_basis: NotRequired[str]
    rampart_height_world: NotRequired[float | None]
    # asdict of layer_profiles.LayerProfiles for land maps; read it with layer_profiles.read_row_layers.
    layers: NotRequired[dict[str, Any]]


class CensusFilters(TypedDict, total=False):
    source: str
    kind: str
    role: str
    planet: str
    descriptor: str
    min_players: float
    max_players: float
    min_size_world_units: float
    max_size_world_units: float
    target_size_world_units: float
    min_symmetry: float
    max_symmetry: float
    min_captures: float
    max_captures: float
    min_density_per_hectare: float
    max_density_per_hectare: float
    limit: int


class NumericRange(TypedDict):
    minimum: float
    median: float
    maximum: float


class CensusSummary(TypedDict):
    count: int
    kind: dict[str, int]
    role: dict[str, int]
    num_players: dict[str, int]
    sizes_world_units: dict[str, int]
    symmetry_types: dict[str, int]
    capture_counts: dict[str, int]
    size_world_units: NumericRange | None
    density_per_hectare: NumericRange | None


class CensusResult(TypedDict):
    maps: list[CensusRow]
    summary: CensusSummary


def measure_rim_rise_world_units(document: MapDocument) -> float:
    """The border's mean height over the play median read outside stored carved channels (build_unchanneled_play_mask):
    a review's River alone took the play median 7.1 -> 3.5 and the rise past its reference limit."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    interior: np.ndarray = _build_rim_playable_mask(document)
    return float(world[~interior].mean() - np.median(world[build_unchanneled_play_mask(document)]))


def build_unchanneled_play_mask(document: MapDocument) -> np.ndarray:
    """The playable vertices outside stored carved channels and their walls, as measure_playable_slope reads them."""
    channels: np.ndarray = _grow_mask(rasterize_carved_channels(document), CARVED_CHANNEL_SLOPE_MARGIN_CELLS)
    return _build_rim_playable_mask(document) & ~channels


def read_rim_rise_limit_world(document: MapDocument) -> float | None:
    """The rim rise limit the last frame_map stored (RIM_RISE_LIMIT_SIDECAR_KEY); None without a referenced frame."""
    stored: str | None = dict(document.sidecar.extra).get(RIM_RISE_LIMIT_SIDECAR_KEY)
    return None if stored is None else float(stored)


def measure_limited_rim_rise_world_units(document: MapDocument) -> float | None:
    """The rim rise when frame_map stored a limit for it, else None: without a limit nothing is warned, and the
    measurement rasterizes every stored channel."""
    return None if read_rim_rise_limit_world(document) is None else measure_rim_rise_world_units(document)


def list_rim_rise_warnings(document: MapDocument, rise_before_world: float | None, tool_name: str) -> list[str]:
    """A warning when an edit raised the rim rise (measured before it by measure_limited_rim_rise_world_units) past
    the limit frame_map stored; none without one."""
    limit_world: float | None = read_rim_rise_limit_world(document)
    if limit_world is None or rise_before_world is None:
        return []
    rise_after_world: float = measure_rim_rise_world_units(document)
    if rise_after_world <= limit_world or rise_after_world <= rise_before_world:
        return []
    return [f"{tool_name} raised {RIM_RISE_METRIC} {rise_before_world:.1f} -> {rise_after_world:.1f}, past the "
            f"{limit_world:.1f} the planet reference allows (it lowered the play median under the rim); rerun "
            "frame_map, which rebuilds the rim over the play area as it now stands."]


# The playable mask moved to reference, which measures trail webs on it; census call sites keep this name.
_build_rim_playable_mask = reference.build_playable_mask


def measure_playable_slope(document: MapDocument) -> dict[str, float]:
    """PLAYABLE_SLOPE_METRICS: mean slope and the share at or above the steep band's floor (cliffs included), outside
    stored carved channels; plus CARVED_CHANNEL_SHARE_METRIC on a map holding any."""
    playable: np.ndarray = _build_rim_playable_mask(document)
    channels: np.ndarray = _grow_mask(rasterize_carved_channels(document), CARVED_CHANNEL_SLOPE_MARGIN_CELLS) & playable
    slopes: np.ndarray = slope_rule.slope_plane(document.heights)[playable & ~channels]
    measured: dict[str, float] = {"playable_mean_slope_degrees": float(slopes.mean()),
                                  "playable_steep_share": float(np.mean(slopes >= reference.STEEP_SLOPE_MIN_DEGREES))}
    if channels.any():
        measured[CARVED_CHANNEL_SHARE_METRIC] = float(channels[playable].mean())
    return measured


def measure_playable_height_deviation_world_units(document: MapDocument) -> float:
    """Height spread outside stored carved channels, which the planet reference does not have (a gorge
    took the spread from 36.6 to 95.5)."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return float(world[build_unchanneled_play_mask(document)].std())


def measure_unchanneled_height_deviation_world_units(document: MapDocument) -> float | None:
    """Whole-map height spread outside stored carved channels and their walls, off the play area too; None on a map
    storing none, which keeps the reference profile's own whole-map reading (53.6 with its canyon against
    Tatooine's 49.6 limit)."""
    channels: np.ndarray = rasterize_carved_channels(document)
    if not channels.any():
        return None
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return float(world[~_grow_mask(channels, CARVED_CHANNEL_SLOPE_MARGIN_CELLS)].std())


def measure_steep_non_rock_share(document: MapDocument, mask: np.ndarray | None = None) -> float:
    steep: np.ndarray = slope_rule.slope_plane(document.heights) > CLIFF_SLOPE_DEGREES
    if mask is not None:
        steep &= mask
    if not np.any(steep):
        return 0.0
    rock_slots: list[int] = [slot for slot, name in enumerate(document.layer_names)
        if any(family in name.casefold() for family in ROCK_TEXTURE_NAME_FAMILIES)]
    return float(np.mean(~np.isin(document.layers[steep], rock_slots)))


def _grow_mask(mask: np.ndarray, reach_cells: int) -> np.ndarray:
    """The mask dilated by a square of reach_cells on every side, one separable pass per axis."""
    window_cells: int = 2 * reach_cells + 1
    padded: np.ndarray = np.pad(mask, reach_cells)
    grown_rows: np.ndarray = np.lib.stride_tricks.sliding_window_view(padded, window_cells, axis=0).any(axis=-1)
    return np.lib.stride_tricks.sliding_window_view(grown_rows, window_cells, axis=1).any(axis=-1)


def is_ground_following(recipe: paths.Recipe) -> bool:
    """Whether a stored path keeps the ground's own shape: an uncarved corridor that follows the terrain (a road)."""
    return recipe.kind == "Corridor" and recipe.grade == paths.GRADE_FOLLOW_TERRAIN and recipe.carve == 0


def _read_stored_paths(document: MapDocument) -> tuple[paths.StoredPath, ...]:
    # Census also describes bare map views that carry no sidecar, as regularity's district mask allows.
    return tuple(getattr(getattr(document, "sidecar", None), "paths", ()))


def rasterize_carved_channels(document: MapDocument) -> np.ndarray:
    """The ground of every stored corridor cut below the ground that is not a land route (paths.is_land_route): river
    beds, dry canyons and carved trenches. A canyon with a recorded footprint reads as it; the rest read as their
    recipe reach, half the width plus the bank."""
    footprints: dict[str, np.ndarray] = read_canyon_footprints(document)
    channels: list[paths.StoredPath] = [path for path in _read_stored_paths(document)
                                        if path.recipe.kind == paths.CORRIDOR_KIND
                                        and not paths.is_land_route(path.recipe)]
    carved: np.ndarray = rasterize_path_reach(document, [path for path in channels if path.name not in footprints])
    for path in channels:
        if path.name in footprints:
            carved |= footprints[path.name]
    return carved


def encode_footprint_runs(footprint: np.ndarray) -> list[list[int]]:
    """A boolean vertex mask as CANYON_FOOTPRINT_RUNS_FIELD's row runs: [row, first column, end column)."""
    runs: list[list[int]] = []
    for row in np.flatnonzero(footprint.any(axis=1)):
        edges: np.ndarray = np.flatnonzero(np.diff(np.r_[0, footprint[row].astype(np.int8), 0]))
        runs.extend([int(row), int(first), int(end)] for first, end in zip(edges[::2], edges[1::2]))
    return runs


def rasterize_footprint_runs(runs: list[list[int]], shape: tuple[int, ...]) -> np.ndarray:
    footprint: np.ndarray = np.zeros(shape, dtype=bool)
    for row, first, end in runs:
        footprint[row, first:end] = True
    return footprint


def read_canyon_footprints(document: MapDocument) -> dict[str, np.ndarray]:
    """Each live stored canyon's recorded footprint by path name; canyons recorded before footprint_runs existed
    have none and read as their recipe reach."""
    # Census also describes bare map views whose sidecar is missing or partial, as _read_stored_paths allows.
    extra: tuple[tuple[str, str], ...] = tuple(getattr(getattr(document, "sidecar", None), "extra", ()))
    records: dict[str, dict[str, Any]] = json.loads(dict(extra).get(CANYON_RECORDS_SIDECAR_KEY, "{}"))
    live_names: set[str] = {path.name for path in _read_stored_paths(document)}
    return {name: rasterize_footprint_runs(record[CANYON_FOOTPRINT_RUNS_FIELD], document.heights.shape)
            for name, record in records.items()
            if name in live_names and CANYON_FOOTPRINT_RUNS_FIELD in record}


def rasterize_path_corridors(document: MapDocument, *, include_ground_following: bool = True) -> np.ndarray:
    """Vertices within half the width plus the bank of any stored path: carved rivers, canyons and roads; without
    the roads that follow the terrain uncarved (is_ground_following) when include_ground_following is False."""
    return rasterize_path_reach(document, [path for path in _read_stored_paths(document)
                                           if include_ground_following or not is_ground_following(path.recipe)])


def rasterize_river_channels(document: MapDocument) -> np.ndarray:
    """Vertices within the reach of any stored River channel (a corridor carrying the river track). A draped stream
    (the river track with passability DRAPED_STREAM_PASSABILITY, as draped_streams.is_draped_stream reads it) is a
    ribbon on dry ground with no channel water, so it is left out: its reach would take a tier basin's water off
    water_bed_share where it enters the basin."""
    return rasterize_path_reach(document, [path for path in _read_stored_paths(document)
                                           if path.recipe.kind == paths.CORRIDOR_KIND
                                           and path.recipe.track == paths.RIVER_TRACK
                                           and path.recipe.passability != DRAPED_STREAM_PASSABILITY])


def measure_river_channel_bed_share(document: MapDocument) -> dict[str, float]:
    """CHANNEL_BED_METRIC on a map storing a River while water renders; empty otherwise."""
    level_world: float | None = reference.read_water_level_world(document)
    channels: np.ndarray = rasterize_river_channels(document)
    if level_world is None or not channels.any():
        return {}
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return {CHANNEL_BED_METRIC: float(np.mean(channels & (heights_world < level_world)))}


def measure_unrecorded_water_share(document: MapDocument) -> dict[str, float]:
    """UNRECORDED_WATER_METRIC on a map recording some water; empty otherwise (shipped maps record none, and a map
    with no record is judged on all its water)."""
    from .tools_water import find_unrecorded_water, has_recorded_water  # deferred: tools_water imports this module

    # Census also describes bare map views without a sidecar (_read_stored_paths); they record no water.
    is_bare_view: bool = not isinstance(getattr(document, "sidecar", None), Sidecar)
    if is_bare_view or not has_recorded_water(document):
        return {}
    return {UNRECORDED_WATER_METRIC: float(np.mean(find_unrecorded_water(document).mask))}


def measure_path_reach_world(recipe: paths.Recipe) -> float:
    """How far a stored path's ground reaches from its centreline: half its width plus its bank."""
    return recipe.width * district.HALF_RATIO + recipe.bank


def rasterize_path_reach(document: MapDocument, stored_paths: list[paths.StoredPath]) -> np.ndarray:
    corridors: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(document.heights.shape, dtype=np.float64) * shaping.CELL
    for path in stored_paths:
        reach_world: float = measure_path_reach_world(path.recipe)
        distance_world: np.ndarray = terrain_noise._distance_to_polyline(list(path.points), grid_x, grid_y)
        corridors |= distance_world <= reach_world
    return corridors


def measure_fine_relief_rms_world_units(document: MapDocument) -> float:
    """RMS of playable open-ground heights minus their low-pass at FINE_RELIEF_SCALE_WORLD."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    residual_world: np.ndarray = world - terrain_noise.low_pass_world(world, FINE_RELIEF_SCALE_WORLD)
    cliffs: np.ndarray = slope_rule.slope_plane(document.heights) > CLIFF_SLOPE_DEGREES
    near_cliff: np.ndarray = _grow_mask(cliffs, round(FINE_RELIEF_CLIFF_CLEARANCE_WORLD / shaping.CELL))
    # The low-pass carries a canyon's depth half its scale onto the rim, so the residual there reads the cut, not
    # folds.
    canyon_footprints: np.ndarray = np.zeros(world.shape, dtype=bool)
    for footprint in read_canyon_footprints(document).values():
        canyon_footprints |= footprint
    canyon_rims: np.ndarray = _grow_mask(canyon_footprints,
                                         round(FINE_RELIEF_SCALE_WORLD * district.HALF_RATIO / shaping.CELL))
    recorded: np.ndarray = (regularity._district_geometry_mask(document)
                            | rasterize_path_corridors(document, include_ground_following=False) | canyon_rims)
    open_ground: np.ndarray = _build_rim_playable_mask(document) & ~near_cliff & ~recorded
    if not open_ground.any():
        return 0.0
    return float(np.sqrt(np.mean(np.square(residual_world[open_ground]))))


def measure_texture_edge_contrast(document: MapDocument, texture_data: GameData) -> float | None:
    """Mean absolute slot-luminance step between 4-neighbour playable vertices; None when no slot colour reads."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if document.layers is None or not names:
        return None
    luminance: np.ndarray = sites.read_plate_colours(names, texture_data) @ np.asarray(TEXTURE_LUMINANCE_WEIGHTS)
    if np.isnan(luminance).all():
        return None
    # An unreadable slot takes the mean tone, so it adds no contrast rather than an invented one.
    luminance = np.where(np.isnan(luminance), np.nanmean(luminance), luminance)
    vertex_luminance: np.ndarray = luminance[np.clip(document.layers, 0, len(names) - 1)]
    mask: np.ndarray = paint_profile.exclude_terrain_holes(document, _build_rim_playable_mask(document))
    steps: np.ndarray = np.concatenate((
        np.abs(np.diff(vertex_luminance, axis=0))[mask[:-1] & mask[1:]],
        np.abs(np.diff(vertex_luminance, axis=1))[mask[:, :-1] & mask[:, 1:]]))
    return float(steps.mean()) if steps.size else None


def measure_patch_tone_contrast(document: MapDocument, texture_data: GameData) -> float | None:
    """Share-weighted mean |luminance step| from the base ground slot to every other non-paving slot in the playable
    area; None when no second ground slot or no base colour reads."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    if document.layers is None or not names:
        return None
    luminance: np.ndarray = sites.read_plate_colours(names, texture_data) @ np.asarray(TEXTURE_LUMINANCE_WEIGHTS)
    slots: np.ndarray = np.clip(document.layers[_build_rim_playable_mask(document)], 0, len(names) - 1)
    shares: np.ndarray = np.bincount(slots, minlength=len(names)) / max(1, slots.size)
    # District paving carries its own contrast; only open-ground slots form the patch pattern.
    ground: list[int] = [slot for slot, name in enumerate(names) if not sites.is_pavement_texture(name)
                         and shares[slot] > TEXTURE_SLOT_MIN_SHARE_RATIO]
    if not ground:
        return None
    base_slot: int = max(ground, key=lambda slot: shares[slot])
    patches: list[int] = [slot for slot in ground if slot != base_slot and not np.isnan(luminance[slot])]
    if not patches or np.isnan(luminance[base_slot]):
        return None
    steps: np.ndarray = np.abs(luminance[patches] - luminance[base_slot])
    return float(np.average(steps, weights=shares[patches]))


@dataclass(frozen=True)
class UrbanDensity:
    """URBAN_DENSITY_METRICS per hectare of district (None without a city) and the area they are measured over."""

    modules_per_hectare: float | None
    fence_modules_per_hectare: float | None
    building_modules_per_hectare: float | None
    basis: str


def _calculate_urban_density(class_counts: Counter[str], hectares: float, basis: str) -> UrbanDensity:
    fence_count: int = sum(class_counts[label] for label in reference.URBAN_FENCE_CLASSES)
    building_count: int = sum(class_counts[label] for label in reference.URBAN_BUILDING_CLASSES)
    return UrbanDensity(sum(class_counts.values()) / hectares, fence_count / hectares, building_count / hectares, basis)


def measure_urban_density(document: MapDocument, provider: TemplateProvider,
                          urban: reference.UrbanModules | None) -> UrbanDensity:
    """Urban modules per hectare of recorded district, else per hectare of the dense-cell city extent (shipped maps)."""
    districts: list[district.Polygon] = [tuple(tuple(point) for point in record["area"])
                                         for record in compositions.read_compositions(document) if record["kind"] == "district"]
    if not districts:
        if urban is None or urban.city_extent_hectares <= 0:
            return UrbanDensity(None, None, None, URBAN_DISTRICT_BASIS_CITY_EXTENT)
        return _calculate_urban_density(Counter(urban.city_extent_class_counts), urban.city_extent_hectares,
                                        URBAN_DISTRICT_BASIS_CITY_EXTENT)
    class_counts: Counter[str] = Counter()
    for placed in document.objects:
        label: str | None = reference.classify_urban_module(provider.type_name(placed))
        if label is not None and any(district.contains_point(polygon, placed.position[:2]) for polygon in districts):
            class_counts[label] += 1
    hectares: float = sum(district.area(polygon) for polygon in districts) / reference.HECTARE_SQUARE_WORLD_UNITS
    return _calculate_urban_density(class_counts, hectares, URBAN_DISTRICT_BASIS_RECORDED)


def measure_relief_blob_kurtosis(document: MapDocument) -> float:
    """Kurtosis of the playable mound band (low-pass 250 minus low-pass 900) outside stored carved channels: high
    means a few big blobs."""
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    band: np.ndarray = (terrain_noise.low_pass_world(world, RELIEF_BLOB_BAND_LOW_WORLD)
                        - terrain_noise.low_pass_world(world, RELIEF_BLOB_BAND_HIGH_WORLD))
    # A requested canyon is not relief blobs (cells near its centreline were 11% of the playable area and
    # 91% of the fourth moment, 9.60 against Tatooine's 5.45; 5.02 without them), and regenerating relief cannot fix it.
    measured: np.ndarray = _build_rim_playable_mask(document) & ~rasterize_carved_channels(document)
    inside: np.ndarray = band[measured]
    second_moment: float = float(np.mean(inside ** 2))
    # Perfectly flat ground has no blobs; report zero rather than divide by zero.
    if second_moment <= 0.0:
        return 0.0
    return float(np.mean(inside ** 4) / second_moment ** 2)


def measure_relief_evenness_ratio(document: MapDocument) -> float | None:
    """RELIEF_EVENNESS_METRIC: the heap share (relief_profile outcrops) of the inner third of the playable area over
    that of its outer third; None when the outer third holds no heap, as the ratio then says nothing."""
    playable: np.ndarray = _build_rim_playable_mask(document)
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    heaps: np.ndarray = relief_profile.find_outcrops(world, playable)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(playable)
    centre_row: float = (rows.min() + rows.max()) * district.HALF_RATIO
    centre_col: float = (cols.min() + cols.max()) * district.HALF_RATIO
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    grid_rows, grid_cols = np.indices(playable.shape)
    half_rows: float = (rows.max() - rows.min()) * district.HALF_RATIO
    half_cols: float = (cols.max() - cols.min()) * district.HALF_RATIO
    # Distance from the centre in half-extents along each axis, so the thirds follow a rectangular play area.
    radius_ratio: np.ndarray = np.maximum(np.abs(grid_rows - centre_row) / half_rows,
                                          np.abs(grid_cols - centre_col) / half_cols)
    outer_share: float = float(heaps[playable & (radius_ratio >= RELIEF_EVENNESS_OUTER_MIN_RADIUS_RATIO)].mean())
    if outer_share == 0.0:
        return None
    return float(heaps[playable & (radius_ratio < RELIEF_EVENNESS_INNER_MAX_RADIUS_RATIO)].mean()) / outer_share


@dataclass(frozen=True)
class EvennessBand:
    """The relief evenness a planet reference allows: RELIEF_EVENNESS_MIN/MAX_REFERENCE_RATIO of its own, as
    compare_rows judges it. carve_path River warns when its corridor moves a map out of it."""
    reference_map: str
    reference_ratio: float
    min_ratio: float
    max_ratio: float


def read_relief_evenness_band(row: CensusRow) -> EvennessBand | None:
    """row's evenness band; None when its terrain was not measured or holds no evenness (no heap in its outer
    third)."""
    terrain: dict[str, Any] | None = row["terrain"]
    reference_ratio: float | None = terrain.get(RELIEF_EVENNESS_METRIC) if terrain is not None else None
    if reference_ratio is None:
        return None
    return EvennessBand(row["map"], reference_ratio, reference_ratio * RELIEF_EVENNESS_MIN_REFERENCE_RATIO,
                        reference_ratio * RELIEF_EVENNESS_MAX_REFERENCE_RATIO)


def _measure_masked_neighbour_relief(world: np.ndarray, mask: np.ndarray) -> float:
    differences: list[np.ndarray] = [np.diff(world, axis=0)[mask[:-1] & mask[1:]],
                                    np.diff(world, axis=1)[mask[:, :-1] & mask[:, 1:]]]
    joined: np.ndarray = np.concatenate(differences)
    return float(np.sqrt(np.mean(joined ** 2))) if joined.size else 0.0


def is_tier_ground(document: MapDocument, heights_world: np.ndarray) -> bool:
    """Whether heights_world holds tier relief over the document's relief region: the flat-level count classify_relief
    tests for the tier class, without the relief profile that only tells featureless ground apart (2.5 s a map)."""
    return layer_profiles.count_tiers(heights_world, build_relief_region(document)) >= tier_profile.MIN_TIER_LEVELS


def is_rim_rise_read_locally(document: MapDocument) -> bool:
    """Whether frame_map reads this map's rim rise over the play ground beside it (RIM_LOCAL_DATUM_RADIUS_WORLD)."""
    return is_tier_ground(document, document.heights.astype(np.float64) * document.height_scale)


def measure_rim_datum_world(world: np.ndarray, playable: np.ndarray, reads_locally: bool) -> float | np.ndarray:
    """The height each border vertex's rise is read over: the whole play median, or when reads_locally the median
    of the play ground near each vertex's nearest playable-bound vertex."""
    if not reads_locally:
        return float(np.median(world[playable]))
    return measure_local_play_median_world(world, playable)


def measure_local_play_median_world(world: np.ndarray, playable: np.ndarray) -> np.ndarray:
    """Per border vertex, the median play height within RIM_LOCAL_DATUM_RADIUS_WORLD of its nearest playable-bound
    vertex; the whole play median inside the play area, where no rim is read. The bound vertex, not the border vertex
    itself, centres the disc so corner and outer-edge vertices still reach play ground."""
    rows: np.ndarray = np.flatnonzero(playable.any(axis=1))
    cols: np.ndarray = np.flatnonzero(playable.any(axis=0))
    first_row: int = int(rows[0])
    last_row: int = int(rows[-1])
    first_col: int = int(cols[0])
    last_col: int = int(cols[-1])
    radius_cells: int = round(RIM_LOCAL_DATUM_RADIUS_WORLD / shaping.CELL)
    offsets: np.ndarray = np.arange(-radius_cells, radius_cells + 1)
    disc: np.ndarray = offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius_cells ** 2
    padded_world: np.ndarray = np.pad(world, radius_cells)
    padded_playable: np.ndarray = np.pad(playable, radius_cells)
    bound_median_world: np.ndarray = np.zeros_like(world)
    perimeter: np.ndarray = np.zeros_like(playable)
    perimeter[[first_row, last_row], first_col:last_col + 1] = True
    perimeter[first_row:last_row + 1, [first_col, last_col]] = True
    for row, col in zip(*np.nonzero(perimeter)):
        # Padding shifts the window so it starts radius_cells before (row, col) and stays inside the array.
        window: tuple[slice, slice] = (slice(row, row + 2 * radius_cells + 1), slice(col, col + 2 * radius_cells + 1))
        bound_median_world[row, col] = np.median(padded_world[window][disc & padded_playable[window]])
    nearest_rows: np.ndarray = np.clip(np.arange(world.shape[0]), first_row, last_row)[:, None]
    nearest_cols: np.ndarray = np.clip(np.arange(world.shape[1]), first_col, last_col)[None, :]
    return np.where(playable, np.median(world[playable]), bound_median_world[nearest_rows, nearest_cols])


def read_rim_water_level_world(document: MapDocument) -> float | None:
    # Rim tests pass a stand-in that carries its water level directly.
    if not isinstance(document, MapDocument):
        return getattr(document, "water_level_world", None)
    return reference.read_water_level_world(document)


def measure_rim_coverage(document: MapDocument, provider: TemplateProvider | None = None,
                         reads_rim_rise_locally: bool = False) -> RimCoverage:
    """Sample every playable perimeter cell; a normal ray must meet raised, water or city scenery."""
    covered: np.ndarray = measure_rim_coverage_samples(document, provider, reads_rim_rise_locally)[0]
    if not covered.any():
        longest_cells: int = len(covered)
    else:
        covered_indices: np.ndarray = np.flatnonzero(covered)
        cyclic_indices: np.ndarray = np.append(covered_indices, covered_indices[0] + len(covered))
        longest_cells = int(np.max(np.diff(cyclic_indices) - 1))
    return dict(rim_perimeter_coverage=float(covered.mean()),
                longest_uncovered_rim_world=longest_cells * shaping.CELL)


def measure_rim_coverage_samples(document: MapDocument, provider: TemplateProvider | None = None,
                                 reads_rim_rise_locally: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Covered flag and playable-edge world XY of every perimeter sample, cyclic south/east/north/west;
    reads_rim_rise_locally as frame_map passes it for tier relief (RIM_LOCAL_DATUM_RADIUS_WORLD)."""
    playable: np.ndarray = _build_rim_playable_mask(document)
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    border: np.ndarray = (world >= measure_rim_datum_world(world, playable, reads_rim_rise_locally)
                          + RIM_COVERAGE_RISE_WORLD_UNITS)
    passability: np.ndarray | None = getattr(document, "passability", None)
    if passability is not None:
        border |= (passability & paths.WATER) != 0
    water_level_world: float | None = read_rim_water_level_world(document)
    if water_level_world is not None:
        border |= world < water_level_world
    if provider is not None:
        _add_city_edge_samples(document, provider, border, ~playable)
    rows: np.ndarray = np.flatnonzero(playable.any(axis=1))
    cols: np.ndarray = np.flatnonzero(playable.any(axis=0))
    min_row: int = int(rows[0])
    max_row: int = int(rows[-1])
    min_col: int = int(cols[0])
    max_col: int = int(cols[-1])
    # Half-open edges count each corner once, in cyclic south/east/north/west order.
    covered: np.ndarray = np.concatenate((
        border[:min_row, min_col:max_col].any(axis=0),
        border[min_row:max_row, max_col + 1:].any(axis=1),
        border[max_row + 1:, min_col + 1:max_col + 1].any(axis=0)[::-1],
        border[min_row + 1:max_row + 1, :min_col].any(axis=1)[::-1]))
    south_cols: np.ndarray = np.arange(min_col, max_col)
    east_rows: np.ndarray = np.arange(min_row, max_row)
    north_cols: np.ndarray = np.arange(max_col, min_col, -1)
    west_rows: np.ndarray = np.arange(max_row, min_row, -1)
    sample_cells: np.ndarray = np.concatenate((
        np.column_stack((south_cols, np.full_like(south_cols, min_row))),
        np.column_stack((np.full_like(east_rows, max_col), east_rows)),
        np.column_stack((north_cols, np.full_like(north_cols, max_row))),
        np.column_stack((np.full_like(west_rows, min_col), west_rows))))
    return covered, sample_cells.astype(np.float64) * shaping.CELL


def _add_city_edge_samples(document: MapDocument, provider: TemplateProvider,
                           border: np.ndarray, band: np.ndarray) -> None:
    # A local scenery proxy avoids counting an entire paved but empty edge as a city wall.
    radius_cells: int = int(np.ceil(CITY_EDGE_RADIUS_WORLD_UNITS / shaping.CELL))
    for placed in document.objects:
        name: str = provider.type_name(placed).casefold()
        if not any(family in name for family in CITY_EDGE_TYPE_FAMILIES):
            continue
        col: int = round(placed.position[0] / shaping.CELL)
        row: int = round(placed.position[1] / shaping.CELL)
        start_row: int = max(0, row - radius_cells)
        end_row: int = min(border.shape[0], row + radius_cells + 1)
        start_col: int = max(0, col - radius_cells)
        end_col: int = min(border.shape[1], col + radius_cells + 1)
        if start_row >= end_row or start_col >= end_col:
            continue
        grid_y: np.ndarray
        grid_x: np.ndarray
        grid_y, grid_x = np.ogrid[start_row:end_row, start_col:end_col]
        nearby: np.ndarray = ((grid_x - col) ** 2 + (grid_y - row) ** 2) <= radius_cells ** 2
        border[start_row:end_row, start_col:end_col] |= nearby & band[start_row:end_row, start_col:end_col]


def measure_rim_profile(document: MapDocument, provider: TemplateProvider | None = None,
                        reads_rim_rise_locally: bool = False) -> RimProfile:
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    playable: np.ndarray = _build_rim_playable_mask(document)
    band: np.ndarray = ~playable
    datum_world: float | np.ndarray = measure_rim_datum_world(world, playable, reads_rim_rise_locally)
    high: np.ndarray = band & (world > datum_world + RIM_HIGH_RISE_WORLD_UNITS)
    height: int
    width: int
    height, width = world.shape
    rows: slice = slice(int(height * RIM_EDGE_SAMPLE_START_RATIO), int(height * RIM_EDGE_SAMPLE_END_RATIO))
    cols: slice = slice(int(width * RIM_EDGE_SAMPLE_START_RATIO), int(width * RIM_EDGE_SAMPLE_END_RATIO))
    # Corner rays intersect two edges and make even a perfectly uniform tray look variable.
    widths: np.ndarray = np.concatenate((high[:height // 2, cols].sum(axis=0),
        high[height // 2:, cols].sum(axis=0), high[rows, :width // 2].sum(axis=1),
        high[rows, width // 2:].sum(axis=1))).astype(np.float64)
    # Keep the same transects as width: a gap has no elevated crest and contributes zero.
    elevated: np.ndarray = np.where(high, world, -np.inf)
    crests: np.ndarray = np.concatenate((elevated[:height // 2, cols].max(axis=0),
        elevated[height // 2:, cols].max(axis=0), elevated[rows, :width // 2].max(axis=1),
        elevated[rows, width // 2:].max(axis=1)))
    crests = np.where(np.isfinite(crests), crests, 0.0)
    rim_relief: float = _measure_masked_neighbour_relief(world, band)
    playable_relief: float = _measure_masked_neighbour_relief(world, playable)
    slopes: np.ndarray = slope_rule.slope_plane(document.heights)
    band_object_count = 0
    building_count = 0
    if provider is not None:
        placed: ObjectInfo
        for placed in document.objects:
            column: int = round(placed.position[0] / shaping.CELL)
            row: int = round(placed.position[1] / shaping.CELL)
            if not (0 <= row < height and 0 <= column < width) or not band[row, column]:
                continue
            band_object_count += 1
            name: str = provider.type_name(placed).casefold()
            building_count += any(family in name for family in CITY_EDGE_TYPE_FAMILIES)
    building_share: float = (building_count / band_object_count
        if building_count >= BUILT_FRAME_MIN_BUILDING_COUNT else 0.0)
    return dict(rim_area_share=float(high.mean()),
        rim_built_texture_share=float(regularity.built_texture_mask(document)[band].mean()),
        rim_building_object_share=building_share,
        rim_width_variation_ratio=float(widths.std() / widths.mean()) if widths.mean() else 0.0,
        rim_height_variation_ratio=float(crests.std() / abs(crests.mean())) if crests.size and crests.mean() else 0.0,
        rim_mean_width_world_units=float(widths.mean()) * shaping.CELL,
        rim_neighbour_rms_delta_world_units=rim_relief,
        playable_neighbour_rms_delta_world_units=playable_relief,
        rim_relief_ratio=rim_relief / playable_relief if playable_relief else FLAT_PLAYABLE_RIM_RELIEF_RATIO,
        rim_very_steep_share=float(np.mean(slopes[band] > RIM_VERY_STEEP_SLOPE_DEGREES)),
        **measure_rim_coverage(document, provider, reads_rim_rise_locally))


def infer_frame_type(terrain: dict[str, Any]) -> FrameType:
    """Exclude built and undersized rims, then distinguish broad, uniform plateaus from mountains."""
    from .tools_frame import SHIPPED_MOUNTAIN_EXTREMA  # tools_frame uses census ranges at import time

    is_built: bool = (terrain.get("rim_built_texture_share", 0.0) >= BUILT_FRAME_MIN_TEXTURE_SHARE_RATIO or
        terrain.get("rim_building_object_share", 0.0) >= BUILT_FRAME_MIN_BUILDING_SHARE_RATIO)
    if is_built:
        return "none"
    width: float = terrain.get("rim_mean_width_world_units", 0.0)
    variation: float = terrain.get("rim_width_variation_ratio", 0.0)
    if width == 0 or variation >= NO_FRAME_MIN_WIDTH_VARIATION_RATIO:
        return "none"
    rim_area_share_ratio: float = terrain.get("rim_area_share", 0.0)
    minimum_rim_share_ratio, _ = SHIPPED_MOUNTAIN_EXTREMA["rim_area_share"]
    if rim_area_share_ratio < minimum_rim_share_ratio:
        return "none"
    is_broad: bool = rim_area_share_ratio >= PLATEAU_MIN_AREA_SHARE_RATIO
    if is_broad and variation <= PLATEAU_MAX_WIDTH_VARIATION_RATIO:
        return "plateau"
    return "mountain"


def measure_category_clustering(document: MapDocument, provider: TemplateProvider,
                                area_square_world_units: float) -> dict[str, float | None]:
    return {family: reference.compute_clustering_ratio(np.asarray(points), area_square_world_units)
            for family, points in group_prop_positions(document, provider).items()}


def find_worst_clustering_category(clustering: dict[str, float | None], object_counts: dict[str, int]) -> str | None:
    """The category with the highest clustering ratio among those holding at least
    MIN_WORST_CLUSTERING_CATEGORY_OBJECTS objects; None when none does."""
    judged: dict[str, float] = {family: ratio for family, ratio in clustering.items()
                                if ratio is not None and object_counts[family] >= MIN_WORST_CLUSTERING_CATEGORY_OBJECTS}
    return max(judged, key=judged.__getitem__) if judged else None


def group_prop_positions(document: MapDocument, provider: TemplateProvider) -> dict[str, list[tuple[float, float]]]:
    """The (x, y) of every prop, by category: trees, rocks and other props."""
    positions: dict[str, list[tuple[float, float]]] = {"trees": [], "rocks": [], "other_props": []}
    for placed in document.objects:
        name: str = provider.type_name(placed)
        category: str = provider.category(TemplateChoice(name, "map", placed.type_crc)).casefold()
        if "prop" not in category:
            continue
        folded_name: str = name.casefold()
        family: str = "other_props"
        if any(token in folded_name for token in TREE_TYPE_NAME_FAMILIES):
            family = "trees"
        elif any(token in folded_name for token in ROCK_TYPE_NAME_FAMILIES):
            family = "rocks"
        positions[family].append(placed.position[:2])
    return positions


def measure_layout_points(document: MapDocument, provider: TemplateProvider,
                          profile: reference.ReferenceProfile) -> list[LayoutPoint]:
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_x, max_x, min_y, max_y = document.placement_bounds()
    points: list[LayoutPoint] = []
    for placed in document.objects:
        name: str = provider.type_name(placed)
        category: str = provider.category(TemplateChoice(name, "map", placed.type_crc)).casefold()
        family: str = ""
        if name in profile.field_types:
            family = "field"
        elif name in profile.planet_types:
            family = "planet"
        elif "marker" in category or "marker" in name.casefold():
            family = "marker"
        elif "bridge" in name.casefold() or any(tag in category for tag in ("structure", "building", "buildable")):
            family = "structure"
        if family:
            position_ratio: list[float] = [(placed.position[0] - min_x) / (max_x - min_x),
                (placed.position[1] - min_y) / (max_y - min_y)]
            if document.kind == "space":
                position_ratio.append(placed.position[2] / max(max_x - min_x, max_y - min_y))
            points.append(dict(family=family, type=name.casefold(), position_ratio=position_ratio))
    return points


def measure_layout_similarity(current: CensusRow, candidate: CensusRow) -> float:
    current_points: list[LayoutPoint] = current.get("layout_points", [])
    candidate_points: list[LayoutPoint] = candidate.get("layout_points", [])
    families: set[str] = {point["family"] for point in current_points + candidate_points}
    scores: list[float] = []
    # Per family: each shared type scores its count ratio times the summed linear falloff of every point's
    # nearest same-type match, in both directions, divided by the family's total point count; a family
    # present on only one map scores 0. The map score is the mean over families (0 unrelated, 1 identical).
    for family in sorted(families):
        current_family_points: list[LayoutPoint] = [point for point in current_points if point["family"] == family]
        candidate_family_points: list[LayoutPoint] = [point for point in candidate_points if point["family"] == family]
        if not current_family_points or not candidate_family_points:
            scores.append(0.0)
            continue
        total_score: float = 0.0
        types: set[str] = {point["type"] for point in current_family_points + candidate_family_points}
        for name in sorted(types):
            current_positions: np.ndarray = np.asarray(
                [point["position_ratio"] for point in current_family_points if point["type"] == name])
            candidate_positions: np.ndarray = np.asarray(
                [point["position_ratio"] for point in candidate_family_points if point["type"] == name])
            if not current_positions.size or not candidate_positions.size:
                continue
            current_distances: np.ndarray = nearest_distances(current_positions, candidate_positions)
            candidate_distances: np.ndarray = nearest_distances(candidate_positions, current_positions)
            count_ratio: float = (min(len(current_positions), len(candidate_positions))
                                  / max(len(current_positions), len(candidate_positions)))
            total_score += count_ratio * float(np.maximum(0, 1 - candidate_distances / LAYOUT_MATCH_DISTANCE_RATIO).sum()
                + np.maximum(0, 1 - current_distances / LAYOUT_MATCH_DISTANCE_RATIO).sum())
        scores.append(total_score / (len(current_family_points) + len(candidate_family_points)))
    return float(np.mean(scores)) if scores else 0.0


def measure_road_layout(document: MapDocument) -> tuple[list[LayoutPoint], float | None]:
    if document.kind != "land":
        return [], None
    height: int
    width: int
    height, width = document.layers.shape
    extent: np.ndarray = np.array([width - 1, height - 1]) * reference.GRID_SPACING_WORLD_UNITS
    rows: np.ndarray = np.linspace(0, height - 1, min(height, regularity.MAX_TRACE_SIDE_VERTICES), dtype=int)
    columns: np.ndarray = np.linspace(0, width - 1, min(width, regularity.MAX_TRACE_SIDE_VERTICES), dtype=int)
    layers: np.ndarray = document.layers[np.ix_(rows, columns)]
    scale: np.ndarray = extent / [max(1, len(columns) - 1), max(1, len(rows) - 1)]
    slots: np.ndarray
    counts: np.ndarray
    slots, counts = np.unique(layers, return_counts=True)
    background_slot: int = int(slots[np.argmax(counts)])
    # Like the regularity band tracer, include dirt/sand lanes whose diffuse name never says road.
    road_slots: set[int] = {int(slot) for slot in slots if slot != background_slot}
    stored_paths: tuple[paths.StoredPath, ...] = getattr(getattr(document, "sidecar", None), "paths", ())
    stored: list[paths.StoredPath] = [path for path in stored_paths
        if paths.is_land_route(path.recipe) and (path.recipe.texture or path.recipe.track == "Road track")]
    road_slots.update(path.recipe.texture_slot for path in stored if path.recipe.texture_slot is not None)
    points: list[LayoutPoint] = []
    variations: list[float] = []
    for slot in sorted(road_slots):
        coverage: np.ndarray = regularity._smooth_plane(layers == slot) >= regularity.TEXTURE_COVERAGE_THRESHOLD_RATIO
        slot_points: list[LayoutPoint]
        slot_variations: list[float]
        slot_points, slot_variations = _measure_road_bands(coverage, scale, extent, slot)
        points.extend(slot_points)
        variations.extend(slot_variations)
    # Stored curves preserve authored routes even when their painted coverage is too narrow to trace.
    if stored:
        points = []
        min_x: float
        max_x: float
        min_y: float
        max_y: float
        min_x, max_x, min_y, max_y = document.placement_bounds()
        for path in stored:
            curve: np.ndarray = reference._sample_polyline(paths.curve_of(path.points)[0])
            points.extend(dict(family="road", type="road", position_ratio=list(
                (centre[:XY_DIMENSIONS] - [min_x, min_y]) / [max_x - min_x, max_y - min_y])) for centre in curve)
    return points, float(np.mean(variations)) if variations else None


def _measure_road_bands(coverage: np.ndarray, scale: np.ndarray, extent: np.ndarray,
                        slot: int) -> tuple[list[LayoutPoint], list[float]]:
    points: list[LayoutPoint] = []
    variations: list[float] = []
    side_world_units: float = float(extent.min())
    for transposed in (False, True):
        tracks: list[list[tuple[float, float, float]]] = regularity._trace_band_centres(
            coverage.T if transposed else coverage, scale[::-1] if transposed else scale,
            side_world_units, regularity._keep_running)
        for track in tracks:
            if len(track) < MIN_ROAD_TRACK_SAMPLES:
                continue
            samples: np.ndarray = np.asarray(track)
            if np.ptp(samples[:, 0]) < side_world_units * MIN_ROAD_TRACK_LENGTH_SIDE_RATIO:
                continue
            centres: np.ndarray = samples[:, :XY_DIMENSIONS][:, ::-1] if transposed else samples[:, :XY_DIMENSIONS]
            widths: np.ndarray = samples[:, XY_DIMENSIONS]
            variations.append(float(widths.std() / widths.mean()))
            points.extend(dict(family="road", type=f"slot:{slot}", position_ratio=list(centre / extent)) for centre in centres)
    return points, variations


def measure_layout_mirror(points: list[LayoutPoint]) -> tuple[float, str]:
    if not points:
        return 0.0, "none"
    # Reflection concerns composition in XY; space-object altitude does not change the visible layout.
    # Team numbers are dropped so the two teams' bases count as the same type and a mirrored pair matches.
    planar: list[LayoutPoint] = [dict(point, type=re.sub(r"team_\d\d_", "team_", point["type"]),
        position_ratio=point["position_ratio"][:XY_DIMENSIONS]) for point in points if point["family"] not in ("field", "planet")]
    if not planar:
        return 0.0, "none"
    original: CensusRow = cast(CensusRow, {"layout_points": planar})
    scores: dict[str, float] = {}
    for axis in REFLECTIONS:
        positions: np.ndarray = transform_points(np.asarray([point["position_ratio"] for point in planar]), axis)
        reflected: CensusRow = cast(CensusRow, {"layout_points": [dict(point, position_ratio=list(position))
            for point, position in zip(planar, positions)]})
        scores[axis] = measure_layout_similarity(original, reflected)
    best: str = max(scores, key=scores.__getitem__)
    return scores[best], best


def measure_texture_repeat(layers: np.ndarray) -> float:
    slots: np.ndarray
    counts: np.ndarray
    slots, counts = np.unique(layers, return_counts=True)
    dominant: np.ndarray = slots[np.argsort(counts)[-TEXTURE_REPEAT_SLOT_COUNT:]]
    scores: list[float] = []
    for slot in dominant:
        coverage: np.ndarray = (layers == slot).astype(float)
        variance: float = float(coverage.var())
        if variance == 0:
            continue
        # Remove broad patches before comparing pitches, so a large clearing cannot resemble pox.
        centred: np.ndarray = coverage - regularity._smooth_plane(coverage)
        variance = float(np.mean(centred ** 2))
        if variance == 0:
            continue
        correlations: dict[int, list[float]] = {}
        for lag in (*TEXTURE_SHORT_LAGS_VERTICES, *TEXTURE_LONG_LAGS_VERTICES):
            pairs: list[float] = [float(np.mean(centred[:-lag] * centred[lag:]) / variance),
                                  float(np.mean(centred[:, :-lag] * centred[:, lag:]) / variance)] if lag < min(layers.shape) else []
            if pairs:
                correlations[lag] = pairs
        for coordinate_axis in range(XY_DIMENSIONS):
            short: list[float] = [correlations[lag][coordinate_axis] for lag in TEXTURE_SHORT_LAGS_VERTICES if lag in correlations]
            longer: list[float] = [correlations[lag][coordinate_axis] for lag in TEXTURE_LONG_LAGS_VERTICES if lag in correlations]
            if short and longer:
                # Keep directions separate: positive vertical correlation must not cancel horizontal alternation.
                scores.append(max(0.0, max(abs(value) for value in short) - float(np.mean(longer))))
    return max(scores, default=0.0)


def measure_base_dressing(document: MapDocument, provider: TemplateProvider) -> dict[str, float]:
    report: gameplay.MarkerReport = gameplay.marker_report(document, provider)
    starts: tuple[gameplay.StartMarkers, ...] = gameplay.start_markers(document, report.factions)
    points: np.ndarray = np.asarray([placed.position[:2] for placed in document.objects
        if not _is_layout_marker(provider.type_name(placed), provider.category(
            TemplateChoice(provider.type_name(placed), "map", placed.type_crc)))])
    area_hectares: float = np.pi * BASE_DRESSING_RADIUS_WORLD_UNITS ** 2 / reference.HECTARE_SQUARE_WORLD_UNITS
    return {start.key: float(np.count_nonzero(np.linalg.norm(points - [start.start.x, start.start.y], axis=1)
        <= BASE_DRESSING_RADIUS_WORLD_UNITS) / area_hectares) if points.size else 0.0 for start in starts}


def _is_layout_marker(name: str, category: str) -> bool:
    folded: str = name.casefold()
    return ("marker" in category.casefold() or "marker" in folded or folded.startswith("team_")
            or "pad" in folded or "reinforcement_point" in folded)


def read_recorded_landmark_ids(document: MapDocument) -> list[set[int]]:
    """The object ids of each place_landmark record that still has an object on the map."""
    # Census also describes bare map views whose sidecar is missing, as read_canyon_footprints allows.
    extra: tuple[tuple[str, str], ...] = tuple(getattr(getattr(document, "sidecar", None), "extra", ()))
    records: list[dict[str, Any]] = json.loads(dict(extra).get(AUTHORED_LANDMARKS_SIDECAR_KEY, "[]"))
    alive_ids: set[int] = {placed.objectid for placed in document.objects}
    surviving: list[set[int]] = [set(record["object_ids"]) & alive_ids for record in records]
    return [ids for ids in surviving if ids]


def measure_landmarks(document: MapDocument, provider: TemplateProvider) -> int:
    """Recorded landmarks, one each, plus clusters of large props or structures outside the bases. Debris joins a
    cluster's object count only when the cluster holds a large prop."""
    recorded: list[set[int]] = read_recorded_landmark_ids(document)
    recorded_ids: set[int] = set().union(*recorded)
    starts: tuple[gameplay.StartMarkers, ...] = gameplay.start_markers(document)
    bases: np.ndarray = np.asarray([(start.start.x, start.start.y) for start in starts])
    positions: list[tuple[float, float]] = []
    is_debris: list[bool] = []
    is_large: list[bool] = []
    for placed in document.objects:
        name: str = provider.type_name(placed)
        category: str = provider.category(TemplateChoice(name, "map", placed.type_crc))
        is_structure: bool = any(token in category.casefold() for token in ("structure", "building"))
        is_large_prop: bool = any(token in name.casefold() for token in LARGE_PROP_TYPE_FAMILIES)
        is_debris_prop: bool = any(token in name.casefold() for token in LANDMARK_DEBRIS_TYPE_FAMILIES)
        is_candidate: bool = is_structure or is_large_prop or is_debris_prop
        if placed.objectid in recorded_ids or _is_layout_marker(name, category) or not is_candidate:
            continue
        position: tuple[float, float] = placed.position[:2]
        if bases.size and float(np.linalg.norm(bases - position, axis=1).min()) <= BASE_DRESSING_RADIUS_WORLD_UNITS:
            continue
        positions.append(position)
        is_debris.append(is_debris_prop and not (is_structure or is_large_prop))
        is_large.append(is_large_prop)
    return len(recorded) + _count_landmark_clusters(np.asarray(positions), np.asarray(is_debris, dtype=bool),
                                                    np.asarray(is_large, dtype=bool))


def _count_landmark_clusters(points: np.ndarray, is_debris: np.ndarray, is_large: np.ndarray) -> int:
    """Clusters of points linked within LANDMARK_LINK_WORLD_UNITS that hold LANDMARK_MIN_OBJECTS objects and span
    LANDMARK_MIN_SPAN_WORLD_UNITS; debris counts only in a cluster with a large prop."""
    remaining: set[int] = set(range(len(points)))
    count = 0
    while remaining:
        cluster: list[int] = [remaining.pop()]
        frontier: list[int] = cluster.copy()
        while frontier:
            anchor: int = frontier.pop()
            neighbours: list[int] = [index for index in remaining
                if np.linalg.norm(points[index] - points[anchor]) <= LANDMARK_LINK_WORLD_UNITS]
            remaining.difference_update(neighbours)
            cluster.extend(neighbours)
            frontier.extend(neighbours)
        counted: list[int] = cluster if is_large[cluster].any() else [index for index in cluster if not is_debris[index]]
        if not counted:
            continue
        is_big_enough: bool = len(counted) >= LANDMARK_MIN_OBJECTS
        if is_big_enough and float(np.linalg.norm(np.ptp(points[counted], axis=0))) >= LANDMARK_MIN_SPAN_WORLD_UNITS:
            count += 1
    return count


def choose_biome_cohort(current: CensusRow, rows: list[CensusRow]) -> tuple[list[CensusRow], str]:
    shipped: list[CensusRow] = [row for row in rows if _is_shipped_peer(row, current)]
    if current["kind"] != "land":
        return shipped, "all shipped space"
    planet: str = (current["planet"] or "").casefold()
    biome: str | None = next((name for name, planets in BIOME_PLANETS.items() if planet in planets), None)
    cohort: list[CensusRow] = [row for row in shipped if (row["planet"] or "").casefold() in BIOME_PLANETS[biome]] if biome else []
    if len(cohort) >= MIN_COMPARISON_MAPS:
        return cohort, str(biome)
    return shipped, f"all shipped land (fallback from {biome or 'unknown'}; {len(cohort)} biome maps)"


def measure_base_plate_contrast(document: MapDocument, provider: TemplateProvider) -> float | None:
    if document.kind != "land" or document.layers is None:
        return None
    starts: tuple[gameplay.StartMarkers, ...] = tuple(start for start in gameplay.start_markers(document)
                                                     if start.layout == "team")
    if not starts:
        return None
    layers: np.ndarray = sites.canonical_texture_layers(document.layers, tuple(document.layer_names or ()))
    contrasts: list[float] = []
    materials: dict[str, sites.PlateMaterial] = sites.read_plate_materials(document)
    # Total variation compares texture coverage directly, so inspection needs no renderer or game texture IO.
    # The visual RGB audit uses the same footprint and ring; this proxy also catches same-colour repainting.
    for start in starts:
        footprints: tuple[district.Polygon, ...] = sites.find_placed_base_footprints(
            document, provider, (start.start.x, start.start.y), int(start.key.split(":")[1]))
        # a contrast verdict before any structure existed sent the agent to paint a concrete lot.
        if not footprints:
            continue
        area: np.ndarray = sites.plate_footprint_mask(layers.shape, footprints)
        ring: np.ndarray = sites.plate_footprint_mask(layers.shape, footprints,
            sites.PLATE_MARGIN_WORLD + sites.PLATE_RING_WIDTH_WORLD) & ~area
        if not area.any() or not ring.any():
            continue
        plate_shares: np.ndarray = np.bincount(layers[area], minlength=len(document.layer_names)) / int(area.sum())
        ring_shares: np.ndarray = np.bincount(layers[ring], minlength=len(document.layer_names)) / int(ring.sum())
        contrast: float = float(np.abs(plate_shares - ring_shares).sum() * district.HALF_RATIO)
        material: sites.PlateMaterial | None = materials.get(start.key)
        if material is not None:
            matching_slots: list[int] = [slot for slot, name in enumerate(document.layer_names)
                                         if name.casefold() == material.pad_texture.casefold()]
            retained_share_ratio: float = float(plate_shares[matching_slots].sum())
            # A mottled repaint can retain histogram contrast while erasing the authored pad entirely.
            contrast *= min(1.0, retained_share_ratio / max(material.pad_share_ratio, np.finfo(float).eps))
        contrasts.append(contrast)
    return float(np.mean(contrasts)) if contrasts else None


def build_relief_region(document: MapDocument) -> np.ndarray:
    """The playable area minus built ground: bases, plates and corridors are built, not relief, so relief is learned
    and classified without them."""
    built: np.ndarray = regularity._district_geometry_mask(document) | rasterize_path_corridors(document)
    return _build_rim_playable_mask(document) & ~built


def measure_paint_layer(document: MapDocument, texture_data: GameData,
                        provider: TemplateProvider | None) -> layer_profiles.PaintProfile | None:
    """The map's PaintProfile; None when no slot colour reads. provider finds base pads for the plate slot."""
    names: tuple[str, ...] = tuple(document.layer_names or ())
    plate_luminance: np.ndarray = paint_profile.read_plate_luminance(names, texture_data)
    if np.isnan(plate_luminance).all():
        return None
    level_world: float | None = reference.read_water_level_world(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    playable: np.ndarray = paint_profile.exclude_terrain_holes(document, _build_rim_playable_mask(document))
    if not playable.any() or not any(names[int(slot)] for slot in np.unique(document.layers[playable])):
        return None
    wet: np.ndarray = (heights_world < level_world) & playable if level_world is not None else np.zeros_like(playable)
    masks: paint_profile.PaintMasks = paint_profile.PaintMasks(playable, reference.find_trail_web(document), wet,
                                                               reference.find_ground_zone(document))
    pads: Counter[str] = Counter(fact.pad_texture for fact in sites.measure_base_plate_facts(document, provider)
                                 if fact.pad_texture) if provider is not None else Counter()
    plate_texture: str | None = pads.most_common(1)[0][0] if pads else None
    return paint_profile.measure_paint_profile(document, masks, plate_luminance,
                                               paint_profile.read_slot_luminance(document, texture_data), plate_texture)


def measure_layer_profiles(document: MapDocument, texture_data: GameData | None = None,
                           provider: TemplateProvider | None = None) -> layer_profiles.LayerProfiles:
    """The layered method's profiles of a land map; a layer whose measurer has not landed yet stays None, and paint
    needs texture_data to read slot colours."""
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    region: np.ndarray = build_relief_region(document)
    relief: relief_profile.ReliefProfile | None
    try:
        relief = relief_profile.measure_relief_profile(heights_world, region)
    except ValueError:
        # measure_relief_profile refuses a region without rough outcrops; classify_relief reads None as no relief.
        relief = None
    water: water_profile.WaterProfile = water_profile.measure_water_profile(
        heights_world, reference.build_playable_mask(document), reference.read_water_level_world(document),
        document.layers, tuple(document.layer_names or ()), document.passability)
    paint: layer_profiles.PaintProfile | None = (measure_paint_layer(document, texture_data, provider)
                                                 if texture_data is not None else None)
    relief_class: str = layer_profiles.classify_relief(heights_world, region, relief)
    tiers: tier_profile.TierProfile | None = (tier_profile.measure_tier_profile(heights_world, region)
                                              if relief_class == layer_profiles.RELIEF_CLASS_TIER else None)
    # Places come from markers and object categories, so the purpose census needs the provider.
    route_purpose: route_profile.PurposeProfile | None = (measure_route_purpose_layer(document, provider)
                                                          if provider is not None else None)
    # Forest is read under tree and undergrowth props, so it needs the provider too.
    forest: forest_ground.ForestProfile | None = (measure_forest_layer(document, provider)
                                                  if provider is not None else None)
    return layer_profiles.LayerProfiles(relief_class, water=water, routes=measure_route_layer(document), paint=paint,
                                        tiers=tiers, route_purpose=route_purpose, forest=forest,
                                        woodland=measure_woodland_layer(document, provider) if provider is not None else None)


def read_tree_positions_world(document: MapDocument, provider: TemplateProvider) -> np.ndarray:
    return np.asarray([placed.position[:XY_DIMENSIONS] for placed in document.objects
                       if tools_objects.classify_dressing_category(provider.type_name(placed)) == "trees"],
                      dtype=float).reshape(-1, XY_DIMENSIONS)


def measure_woodland_layer(
    document: MapDocument, provider: TemplateProvider
) -> woodland.WoodlandProfile:
    """Canopy geometry across the terrain, including the outer frame, and how playable trees spread over slope
    bands; no gameplay passability inference."""
    points_world: np.ndarray = read_tree_positions_world(document, provider)
    playable: np.ndarray = reference.build_playable_mask(document)
    profile: woodland.WoodlandProfile = woodland.measure_woodland_profile(
        document.heights.shape, points_world, playable
    )
    if not len(points_world):
        return profile
    web: np.ndarray = reference.find_trail_network(document)
    centre: np.ndarray = route_profile.prune_spurs(regularity.thin_road_mask(web))
    canopy: np.ndarray = woodland.build_canopy_mask(
        document.heights.shape, points_world
    )
    shoulders_world: tuple[float, float, float] = forest_ground.measure_shoulders_world(
        web, centre, canopy
    )
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    return replace(
        profile,
        shoulder_p10_world=max(0.0, shoulders_world[0]),
        shoulder_p50_world=max(0.0, shoulders_world[1]),
        shoulder_p90_world=max(0.0, shoulders_world[2]),
        slope_band_trees_per_playable_hectare=woodland.measure_slope_band_densities_per_hectare(
            points_world, slopes_degrees, playable),
        planted_slope_max_degrees=woodland.measure_planted_slope_degrees(points_world, slopes_degrees, playable),
    )


def count_vegetation_cells(document: MapDocument, provider: TemplateProvider) -> tuple[np.ndarray, np.ndarray]:
    """(cells holding a tree or undergrowth prop, trees per cell), each prop at its nearest vertex
    (tools_objects.classify_dressing_category)."""
    vegetation: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    tree_counts: np.ndarray = np.zeros(document.heights.shape, dtype=np.int32)
    rows_count, cols_count = document.heights.shape
    for placed in document.objects:
        name: str = provider.type_name(placed)
        if "prop" not in provider.category(TemplateChoice(name, "map", placed.type_crc)).casefold():
            continue
        dressing: str = tools_objects.classify_dressing_category(name)
        col: int = round(placed.position[0] / shaping.CELL)
        row: int = round(placed.position[1] / shaping.CELL)
        is_on_grid: bool = 0 <= row < rows_count and 0 <= col < cols_count
        if not is_on_grid or dressing not in ("trees", "undergrowth"):
            continue
        vegetation[row, col] = True
        if dressing == "trees":
            tree_counts[row, col] += 1
    return vegetation, tree_counts


def read_forest_planes(document: MapDocument, provider: TemplateProvider) -> forest_ground.ForestPlanes:
    """The planes forest_ground measures document's forest on."""
    passability: np.ndarray = np.asarray(document.passability)
    playable: np.ndarray = reference.build_playable_mask(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    level_world: float | None = reference.read_water_level_world(document)
    wet: np.ndarray = heights_world < level_world if level_world is not None else np.zeros_like(playable)
    names: tuple[str, ...] = tuple(document.layer_names or ())
    unnamed_slots: list[int] = [slot for slot, name in enumerate(names) if not name]
    web: np.ndarray = reference.find_trail_network(document)
    vegetation, tree_counts = count_vegetation_cells(document, provider)
    return forest_ground.ForestPlanes(
        passability=passability,
        rule_steep=slope_rule.reset_slope_codes(np.ones_like(passability), document.heights) == slope_rule.STEEP,
        playable=playable, wet=wet, unnamed_slot=np.isin(document.layers, unnamed_slots),
        vegetation_cells=vegetation, tree_counts=tree_counts, trail_web=web,
        trail_centre=route_profile.prune_spurs(regularity.thin_road_mask(web)),
        vehicle_crossable=balance.crossable(passability, reference.CORRIDOR_MOBILITY),
        infantry_crossable=balance.crossable(passability, reference.OPEN_GROUND_MOBILITY))


def measure_forest_layer(document: MapDocument, provider: TemplateProvider) -> forest_ground.ForestProfile | None:
    """The map's ForestProfile; None without a passability plane (read as reference.find_crossable_mask does)."""
    if getattr(document, "passability", None) is None:
        return None
    # Forest is closed ground near vegetation, so a map without trees or undergrowth has none; skipping the planes
    # spares every compare_to_census on an undressed session the slope rule's whole-map pass.
    vegetation, _ = count_vegetation_cells(document, provider)
    if not vegetation.any():
        return forest_ground.NO_FOREST_PROFILE
    return forest_ground.measure_forest_profile(read_forest_planes(document, provider))


def rasterize_recorded_decks(document: MapDocument) -> np.ndarray:
    """Vertices under the footprint of every place_bridge deck still on the map (bridge_decks.find_recorded_decks)."""
    footprints: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for deck in bridge_decks.find_recorded_decks(document):
        footprints |= bridge_decks.measure_vertex_deck_distances_world(footprints.shape, deck) == 0
    return footprints


def measure_route_layer(document: MapDocument) -> route_profile.RouteProfile:
    """The route layer of a land map: its painted trail network (reference.find_trail_network) measured by
    route_profile; the census, plan_layout's targets and its route report all read it here."""
    playable: np.ndarray = reference.build_playable_mask(document)
    painted: np.ndarray = reference.find_trail_slot_mask(document)
    web: np.ndarray = reference.find_trail_network(document)
    if not web.any():
        return route_profile.NO_ROUTE_PROFILE
    # A trail crosses a river on its bridge deck, whose ground stays unpainted: the planner counts the crossing strip
    # in its web, so a loop closed over a deck must close here too. Widths and
    # the trail share still read paint only. Shipped references record no decks, so their web is unchanged.
    decks: np.ndarray = rasterize_recorded_decks(document) & playable
    if decks.any():
        web = route_profile.clean_trail_web(painted | decks, playable)
    share: float = float(np.count_nonzero(painted & web) / np.count_nonzero(playable))
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    level_world: float | None = reference.read_water_level_world(document)
    water: np.ndarray = heights_world < level_world if level_world is not None else np.zeros_like(playable)
    measured: route_profile.RouteProfile = route_profile.measure_route_profile(
        painted, web, regularity.thin_road_mask(web), share, heights_world, playable, water,
        relief_profile.find_outcrops(heights_world, playable), document.layers, reference.find_trail_slots(document),
        reference.protected_plate_mask(document))
    # Base-to-base lane loops are not exempt here: references have no planned bases, so neither side gets one.
    rings: list[regularity.Finding] = regularity.find_closed_routes(
        web, np.array([shaping.CELL, shaping.CELL]), heights_world=heights_world, playable_mask=playable)
    return replace(measured, ring_road_count=len(rings))


def measure_route_purpose_layer(document: MapDocument, provider: TemplateProvider,
                                planned_places: dict[str, tuple[tuple[float, float], ...]] | None = None,
                                core_texture: str = "",
                                planned_rim_exit_cells: tuple[tuple[int, int], ...] | None = None
                                ) -> route_profile.PurposeProfile:
    """The route layer's purpose census (route_profile.measure_purpose_profile): what its trail ends and junctions
    serve, which places its trails reach, and its corridor graph, with the route layer's network rule
    (reference.find_trail_network). planned_places (by place kind) stand in for places later layers build, such as
    the bases that rank the tiers; core_texture names a core the caller painted. planned_rim_exit_cells, the rim
    exits the routes were planned against, stand in for document's own when given."""
    painted: np.ndarray = reference.find_trail_slot_mask(document)
    # Empty without a network, which then measures only its places and corridors.
    web: np.ndarray = reference.find_trail_network(document)
    corridor: route_profile.CorridorSkeleton = reference.find_corridor_skeleton(document)
    # Carving the routes moves the corridor's medial axis in wide open ground, so a rim exit a road was carved to can
    # stop being a corridor dead end (Endor seed 1 lost both served rim exits and kept the two unserved ones).
    if planned_rim_exit_cells is not None:
        corridor = replace(corridor, rim_exit_cells=planned_rim_exit_cells)
    profile: route_profile.PurposeProfile = route_profile.measure_purpose_profile(
        painted, web, regularity.thin_road_mask(web), document.layers, reference.find_trail_slots(document),
        reference.read_destination_map(document, provider, corridor, planned_places), corridor,
        has_network=bool(web.any()), core_texture=core_texture)
    return replace(profile,
                   relief_corridor_width_p50_world=reference.measure_relief_corridor_width_world(document))


def read_layer_metrics(row: CensusRow) -> dict[str, float]:
    """The row's per-layer numeric metrics (layer_profiles.list_layer_metrics); none for space or unmeasured rows."""
    layers: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(row)
    return layer_profiles.list_layer_metrics(layers) if layers is not None else {}


def describe_map(game: headless.Game, path: str) -> CensusRow:
    document: MapDocument = MapDocument.from_bytes(game.data.read(path), persist_cache=False)
    source: str = "mod" if game.data.source_layer(path) in game.data.mods else "shipped"
    return describe_document(document, headless.provider_for(document, game), path, source, game.data)


def describe_document(document: MapDocument, provider: TemplateProvider,
                      path: str = "<open document>", source: str = "document",
                      texture_data: GameData | None = None) -> CensusRow:
    """``texture_data`` reads slot colours for texture_edge_contrast; without it that metric is left out."""
    metadata: reference.ReferenceMap = reference.read_reference_map(document, path, source)
    profile: reference.ReferenceProfile = reference.compute_profile(document, provider, metadata)
    type_categories: dict[str, str] = {provider.type_name(placed): provider.category(
        TemplateChoice(provider.type_name(placed), "map", placed.type_crc)) for placed in document.objects}
    categories: list[dict[str, Any]] = []
    for category in profile.categories:
        types: list[reference.Population] = [population for population in profile.prop_types
            if type_categories[population.name] == category.name]
        top_types: list[reference.Population] = sorted(types, key=lambda item: (-item.count, item.name))[:TOP_TYPES_PER_CATEGORY]
        categories.append({**asdict(category), "top_types": [{"name": item.name, "count": item.count,
            "count_per_hectare": item.count_per_hectare} for item in top_types]})
    players: int | None = document.num_players()
    # The player header is the reliable skirmish discriminator; a planet-tagged
    # single-player map is a campaign reference, without guessing its mission.
    role: str = "skirmish" if (players or 0) >= reference.MIN_SKIRMISH_PLAYERS else "campaign" if metadata.planet else "other"
    terrain: dict[str, Any] | None = asdict(profile.terrain) if profile.terrain else None
    palette: list[dict[str, Any]] = [{"name": item.name, "share": item.share} for item in profile.terrain.textures
                                    if item.share > 0] if profile.terrain else []
    if terrain is not None:
        terrain.pop("textures")
        terrain["rim_rise_world_units"] = measure_rim_rise_world_units(document)
        terrain.update(measure_rim_profile(document, provider))
        terrain["steep_non_rock_share"] = measure_steep_non_rock_share(document)
        terrain.update(measure_playable_slope(document))
        terrain.update(measure_river_channel_bed_share(document))
        terrain.update(measure_unrecorded_water_share(document))
        terrain["playable_standard_deviation_world_units"] = measure_playable_height_deviation_world_units(document)
        unchanneled_deviation_world: float | None = measure_unchanneled_height_deviation_world_units(document)
        if unchanneled_deviation_world is not None:
            terrain["standard_deviation_world_units"] = unchanneled_deviation_world
        terrain["fine_relief_rms_world_units"] = measure_fine_relief_rms_world_units(document)
        terrain["relief_blob_kurtosis"] = measure_relief_blob_kurtosis(document)
        evenness: float | None = measure_relief_evenness_ratio(document)
        if evenness is not None:
            terrain[RELIEF_EVENNESS_METRIC] = evenness
        edge_contrast: float | None = (measure_texture_edge_contrast(document, texture_data)
                                       if texture_data is not None else None)
        if edge_contrast is not None:
            terrain["texture_edge_contrast"] = edge_contrast
        patch_contrast: float | None = (measure_patch_tone_contrast(document, texture_data)
                                        if texture_data is not None else None)
        if patch_contrast is not None:
            terrain["patch_tone_contrast"] = patch_contrast
    assert profile.gameplay_layout is not None
    space_metrics: dict[str, float] = {}
    if metadata.kind == "space":
        field_populations: list[reference.Population] = [item for item in profile.prop_types
                                                        if item.name in profile.field_types]
        space_metrics = {
            "field_type_count": len(profile.field_types),
            "field_count": sum(item.count for item in field_populations),
            "field_density_per_hectare": sum(item.count_per_hectare for item in field_populations),
        }
        if profile.prop_types:
            placement: reference.PlacementDistribution = reference._merge_placements(list(profile.prop_types))
            space_metrics.update({name: value for name, value in asdict(placement).items()
                                  if name.startswith("z_") and value is not None})
            space_metrics["z_range_world_units"] = placement.z_maximum_world_units - placement.z_minimum_world_units
    # Pool non-marker placements so the ratio measures dressing layout across types.
    points: np.ndarray = np.asarray([placed.position[:2] for placed in document.objects
        if "MARKER" not in type_categories[provider.type_name(placed)].upper()])
    area_square_world_units: float = metadata.size_world_units[0] * metadata.size_world_units[1]
    clustering_ratio: float | None = reference.compute_clustering_ratio(points, area_square_world_units)
    category_clustering: dict[str, float | None] = measure_category_clustering(document, provider, area_square_world_units)
    category_counts: dict[str, int] = {family: len(points)
                                       for family, points in group_prop_positions(document, provider).items()}
    worst_category: str | None = find_worst_clustering_category(category_clustering, category_counts)
    worst_clustering: float | None = None if worst_category is None else category_clustering[worst_category]
    symmetry: SymmetryResult = compute_symmetry(document)
    regularity: RegularityMetrics = find_regular_shapes(document, symmetry=symmetry)["metrics"]
    layout_points: list[LayoutPoint] = measure_layout_points(document, provider, profile)
    road_points: list[LayoutPoint]
    lane_variation: float | None
    road_points, lane_variation = measure_road_layout(document)
    mirror_ratio: float
    mirror_axis: str
    mirror_ratio, mirror_axis = measure_layout_mirror(layout_points + road_points)
    base_dressing: dict[str, float] = measure_base_dressing(document, provider) if metadata.kind == "land" else {}
    urban: reference.UrbanModules | None = profile.urban_modules[0] if profile.urban_modules else None
    urban_density: UrbanDensity = measure_urban_density(document, provider, urban)
    inset: reference.PlayableInset | None = (reference.measure_playable_inset_world(document)
                                             if metadata.kind == "land" else None)
    return CensusRow(map=path, kind=metadata.kind, planet=metadata.planet,
        environments=list(metadata.environments), skydomes=list(metadata.skydomes), source=source,
        role=role, size_world_units=list(metadata.size_world_units), area_hectares=profile.area_hectares,
        playable_inset_world=cast(PlayableInsetRow, asdict(inset)) if inset is not None else None,
        num_players=players, terrain=terrain, gameplay_layout=asdict(profile.gameplay_layout.maps[0]),
        symmetry=symmetry, texture_palette=palette, categories=categories,
        layout_points=layout_points,
        layout_mirror_ratio=mirror_ratio, layout_mirror_axis=mirror_axis,
        **(dict(texture_repeat_score=measure_texture_repeat(document.layers),
                landmark_count=measure_landmarks(document, provider), base_dressing_by_base=base_dressing,
                base_dressing_worst_base=min(base_dressing, key=base_dressing.__getitem__) if base_dressing else None,
                base_dressing_density=min(base_dressing.values()) if base_dressing else None,
                base_plate_contrast=measure_base_plate_contrast(document, provider),
                lane_width_variation_ratio=lane_variation,
                urban_modules_per_district_hectare=urban_density.modules_per_hectare,
                urban_fence_modules_per_district_hectare=urban_density.fence_modules_per_hectare,
                urban_building_modules_per_district_hectare=urban_density.building_modules_per_hectare,
                urban_district_basis=urban_density.basis,
                rampart_height_world=urban.rampart_height_world if urban is not None else None,
                layers=asdict(measure_layer_profiles(document, texture_data, provider)))
           if metadata.kind == "land" else {}),
        landform_descriptors=[band.name for band in (*profile.terrain.slope_bands, *profile.terrain.height_bands)
                              if band.area_share > 0] if profile.terrain else [],
        field_types=list(profile.field_types), backdrop_types=list(profile.backdrop_types),
        planet_types=list(profile.planet_types),
        density_per_hectare=sum(item.count_per_hectare for item in profile.categories),
        distinct_type_count=len(profile.prop_types), object_clustering_ratio=clustering_ratio,
        object_clustering_by_category=category_clustering, object_clustering_worst_ratio=worst_clustering,
        object_clustering_worst_category=worst_category, space_metrics=space_metrics, **regularity)


def _write_cached_row(path: Path, row: CensusRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each worker publishes a complete JSON file; interrupted writes stay invisible.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary: Path = Path(output.name)
        json.dump(row, output, ensure_ascii=False, separators=(",", ":"))
    try:
        temporary.replace(path)
    except PermissionError:
        # Windows refuses the swap while another agent server reads the published file. Rows are keyed by
        # content, so that file already holds this row; keep it rather than fail the census.
        if not path.exists():
            raise
    finally:
        temporary.unlink(missing_ok=True)


@dataclass
class SkippedMap:
    map: str
    reason: str


@dataclass
class CensusBuild:
    rows: list[CensusRow]
    # Maps the format kernel refuses to analyse (for example an unusual space
    # object list in a campaign map); reported, never silently dropped.
    skipped: list[SkippedMap] = field(default_factory=list)


def _analysis_refusals() -> tuple[type[Exception], ...]:
    populate: Any = kernel.import_kernel_module("ted_populate")
    formats: Any = kernel.import_kernel_module("ted_format")
    canvas: Any = kernel.import_kernel_module("ted_canvas")
    return (populate.PopulateRefusal, formats.TedParseError, canvas.CanvasRefusal, kernel.WriteRefusal)


def build_census(game: headless.Game, source: str = "stock", *, progress: Progress | None = None,
                 check_cancelled: Callable[[], None] | None = None,
                 map_pattern: str = ALL_MAPS_PATTERN) -> CensusBuild:
    """Rows for the maps matching map_pattern; a narrower pattern shares the full census's cached rows."""
    if source not in ("stock", "mod", "both"):
        raise ValueError("source must be stock, mod or both")
    if check_cancelled is not None:
        check_cancelled()
    contexts: list[headless.Game] = []
    if source in ("stock", "both"):
        contexts.append(reference.stock_context(game))
    if source in ("mod", "both"):
        contexts.append(game)
    selected: list[tuple[headless.Game, str]] = [(context, path) for context in contexts
        for path in context.data.list(map_pattern)
        if context is not game or source == "stock" or context.data.source_layer(path) in context.data.mods]
    progress = progress if progress is not None else Progress(len(selected))
    progress.total = len(selected)
    build: CensusBuild = CensusBuild([])
    refusals: tuple[type[Exception], ...] = _analysis_refusals()
    rows_to_read: list[tuple[headless.Game, str, Path]] = []
    for context in contexts:
        # Classification depends on XML too. Content hashes preserve cached maps
        # when an archive is repacked but their bytes and definitions stay unchanged.
        definitions: list[tuple[str, str | None]] = []
        for path in context.data.list("DATA/XML/*.XML"):
            if check_cancelled is not None:
                check_cancelled()
            definitions.append((path, context.data.content_hash(path)))
        definition_key: str = hashlib.sha256(json.dumps(definitions).encode("utf-8")).hexdigest()
        for selected_context, path in selected:
            if selected_context is not context:
                continue
            identity: tuple[object, ...] = (CACHE_VERSION, path, context.data.content_hash(path), definition_key,
                                            "mod" if context.data.source_layer(path) in context.data.mods else "shipped")
            key: str = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()
            rows_to_read.append((context, path, context.data.cache_root / "map-census" / f"{key}.json"))
    uncached: list[tuple[headless.Game, str, Path]] = [row for row in rows_to_read if not row[2].is_file()]
    described: set[Path] = set()
    if len(uncached) >= PARALLEL_MIN_UNCACHED_MAPS:
        described = _describe_in_workers(game, uncached, progress, check_cancelled)
    for context, path, cached in rows_to_read:
        if check_cancelled is not None:
            check_cancelled()
        if progress.cancelled():
            progress.step()
        outcome: CensusRow | SkippedMap = _load_or_describe_row(context, path, cached, refusals, check_cancelled)
        if isinstance(outcome, SkippedMap):
            build.skipped.append(outcome)
        else:
            build.rows.append(outcome)
        if cached not in described:
            progress.step()
    return build


def _describe_in_workers(game: headless.Game, uncached: list[tuple[headless.Game, str, Path]], progress: Progress,
                         check_cancelled: Callable[[], None] | None) -> set[Path]:
    """Describe and cache the ``uncached`` rows in worker processes (a cold census is ~3 s
    per map, serial otherwise). Returns the rows written; refused maps are left for the
    caller, which reports them. A worker's failure raises here, as it would in process."""
    install: tuple[str, list[str], bool, str] = (str(game.data.root), [str(mod) for mod in game.data.mods],
                                                 game.data.patches, str(game.data.cache_root))
    described: set[Path] = set()
    with ProcessPoolExecutor(game_templates.worker_count(), initializer=_start_census_worker,
                             initargs=install) as pool:
        futures: dict[Future[bool], Path] = {
            pool.submit(_describe_in_worker, context is not game, path, str(cached)): cached
            for context, path, cached in uncached}
        try:
            for future in as_completed(futures):
                if check_cancelled is not None:
                    check_cancelled()
                if future.result():
                    described.add(futures[future])
                    progress.step()   # a refused map counts when the caller reports it
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return described


# The install a census worker process describes maps from, loaded once per process.
_worker_game: headless.Game | None = None


def _start_census_worker(root: str, mods: list[str], patches: bool, cache_root: str) -> None:
    global _worker_game
    data: GameData = GameData(root, mods=mods, patches=patches, cache_root=cache_root)
    _worker_game = headless.Game(data, gamedata.type_names(data), build_xml_catalogue(root, tuple(mods)),
                                 Path(mods[0]) if mods else None)


def _describe_in_worker(is_stock: bool, path: str, cached: str) -> bool:
    """In a worker process: whether the map's row is now cached (False: the kernel refused it)."""
    assert _worker_game is not None, "census worker started without its install"
    context: headless.Game = reference.stock_context(_worker_game) if is_stock else _worker_game
    return not isinstance(_load_or_describe_row(context, path, Path(cached), _analysis_refusals(), None), SkippedMap)


def _load_or_describe_row(context: headless.Game, path: str, cached: Path,
                          refusals: tuple[type[Exception], ...],
                          check_cancelled: Callable[[], None] | None) -> CensusRow | SkippedMap:
    """The cached row, else a freshly described and cached one; a kernel refusal is never cached."""
    try:
        return cast(CensusRow, json.loads(cached.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass  # No usable cache entry: describe the map below.
    try:
        row: CensusRow = cast(CensusRow, json.loads(json.dumps(describe_map(context, path))))
    except refusals as error:
        return SkippedMap(path, f"{type(error).__name__}: {error}")
    if check_cancelled is not None:
        check_cancelled()
    _write_cached_row(cached, row)
    return row


def _matches(row: CensusRow, filters: CensusFilters) -> bool:
    for name in ("kind", "role", "planet"):
        if name in filters and str(row[name]).casefold() != str(filters[name]).casefold():
            return False
    measurements: dict[str, float] = {"players": float(row["num_players"] or 0),
        "size_world_units": max(row["size_world_units"]), "symmetry": row["symmetry"]["score"],
        "captures": row["gameplay_layout"]["capture_point_count"], "density_per_hectare": row["density_per_hectare"]}
    for name, value in measurements.items():
        if value < filters.get("min_" + name, float("-inf")) or value > filters.get("max_" + name, float("inf")):
            return False
    if "descriptor" in filters:
        tags: list[str] = [row["map"], row["planet"] or "", *row["environments"], *row["skydomes"],
            *row["landform_descriptors"], *row["field_types"], *row["backdrop_types"], *row["planet_types"]]
        tags.extend(item["name"] for item in row["texture_palette"])
        for category in row["categories"]:
            tags.append(category["name"])
            tags.extend(item["name"] for item in category["top_types"])
        searchable: str = " ".join(tags).casefold()
        if str(filters["descriptor"]).casefold() not in searchable:
            return False
    return True


def search_census(rows: list[CensusRow], filters: CensusFilters) -> CensusResult:
    selected: list[CensusRow] = [row for row in rows if _matches(row, filters)]
    target: float | None = filters.get("target_size_world_units")
    selected.sort(key=lambda row: (abs(max(row["size_world_units"]) - target) if target is not None else 0,
                                    -row["symmetry"]["score"], row["map"], row["source"]))
    summary: CensusSummary = {"count": len(selected), "kind": {}, "role": {}, "num_players": {},
        "sizes_world_units": {}, "symmetry_types": {}, "capture_counts": {},
        "size_world_units": None, "density_per_hectare": None}
    for name in ("kind", "role", "num_players"):
        summary[name] = dict(Counter(str(row[name]) for row in selected))
    summary["sizes_world_units"] = dict(Counter("x".join(map(str, row["size_world_units"])) for row in selected))
    summary["symmetry_types"] = dict(Counter(row["symmetry"]["best"] for row in selected))
    summary["capture_counts"] = dict(Counter(str(row["gameplay_layout"]["capture_point_count"]) for row in selected))
    for name, values in (("size_world_units", [max(row["size_world_units"]) for row in selected]),
                         ("density_per_hectare", [row["density_per_hectare"] for row in selected])):
        summary[name] = {"minimum": min(values), "median": median(values), "maximum": max(values)} if values else None
    return {"maps": selected[:filters.get("limit", DEFAULT_LIMIT_MAPS)], "summary": summary}


class ComparisonOptions(TypedDict, total=False):
    source: str
    role: str
    planet: str
    num_players: int
    match_size: bool
    size_ratio: float
    min_size_world_units: float
    max_size_world_units: float
    frame_type: FrameType
    reference_map: str


class MetricComparison(TypedDict):
    value: float
    p25: float | None
    p50: float | None
    p75: float | None
    verdict: str | None
    comparison_count: int
    minimum_allowed: NotRequired[float | None]
    maximum_allowed: NotRequired[float | None]
    cohort: NotRequired[str]
    # On object_clustering_worst_ratio: the dressing category that sets it.
    category: NotRequired[str]
    reference_map: NotRequired[str]
    reference_value: NotRequired[float]
    reference_minimum_allowed: NotRequired[float]
    reference_maximum_allowed: NotRequired[float | None]
    # The part of value a gate judged when it judged less than the whole (water_bed_share less CHANNEL_BED_METRIC).
    judged_value: NotRequired[float]


class MetricDeparture(TypedDict):
    metric: str
    verdict: str
    distance_outside_iqr_ratio: float
    hint: str
    reason: NotRequired[str]    # NEAR_REFERENCE_REASON on a far pool departure the planet reference shares


class ContributorMap(TypedDict):
    map: str
    source: str
    size_world_units: list[float]
    num_players: int | None
    planet: str | None


class GameplayRequirement(TypedDict):
    category: str
    count: int
    p25: float
    p50: float
    p75: float
    present_share_ratio: float
    required_count: int
    missing_count: int
    optional: bool
    type_names: list[str]
    hint: str


class GameplayComparison(TypedDict):
    is_complete: bool
    comparison_maps: list[str]
    requirements: list[GameplayRequirement]
    limitation: str | None


class CensusComparison(TypedDict):
    comparison_count: int
    maps: list[ContributorMap]
    filters: CensusFilters
    texture_slot_min_share_ratio: float
    metrics: dict[str, MetricComparison]
    far_outside_iqr: list[MetricDeparture]
    near_outside_iqr: list[MetricDeparture]
    gameplay_completeness: GameplayComparison
    layout_similarity_matches: list[LayoutSimilarityMatch]
    frame_type: FrameType | None
    unverified_metrics: list[UnverifiedMetric]


class UnverifiedMetric(TypedDict):
    metric: str
    comparison_count: int


def measure_row(row: CensusRow) -> dict[str, float]:
    measurements: dict[str, float] = {
        "density_per_hectare": row["density_per_hectare"],
        "category_count": len(row["categories"]),
        "distinct_type_count": row["distinct_type_count"],
        "symmetry_score": row["symmetry"]["score"],
        **row["space_metrics"],
    }
    measurements.update({name: float(row[name]) for name in CENSUS_DETAIL_METRICS if row.get(name) is not None})
    measurements.update({name: float(row[name]) for name in (*URBAN_DENSITY_METRICS, RAMPART_HEIGHT_METRIC)
                         if row.get(name) is not None})
    measurements.update(read_layer_metrics(row))
    clustering_ratio: float | None = row["object_clustering_ratio"]
    if clustering_ratio is not None:
        measurements["object_clustering_ratio"] = clustering_ratio
    worst_clustering: float | None = row.get("object_clustering_worst_ratio")
    if worst_clustering is not None:
        measurements["object_clustering_worst_ratio"] = worst_clustering
    terrain: dict[str, Any] | None = row["terrain"]
    if terrain is None:
        return measurements
    for name in ("straight_edge_ratio", "regular_arc_ratio", "object_row_count", "straight_band_slope_count"):
        if name in row:
            measurements[name] = row[name]
    shares: list[float] = sorted((item["share"] for item in row["texture_palette"]), reverse=True)
    measurements.update({
        "texture_slots_above_min_share": sum(share > TEXTURE_SLOT_MIN_SHARE_RATIO for share in shares),
        "top_texture_share": max(shares, default=0.0),
        "top_three_texture_share": sum(shares[:TOP_TEXTURE_SLOT_COUNT]),
    })
    rock_share: float | None = measure_rock_texture_share(row)
    if rock_share is not None:
        measurements[ROCK_TEXTURE_SHARE_METRIC] = rock_share
    for name in ("texture_transition_share", "neighbour_rms_delta_world_units",
                 "mean_slope_degrees", "standard_deviation_world_units", "rim_rise_world_units",
                 "fine_relief_rms_world_units", "patch_tone_contrast", *TONE_AND_SHAPE_METRICS, *PLAYABLE_SLOPE_METRICS,
                 CARVED_CHANNEL_SHARE_METRIC, *PLAYABLE_RELIEF_METRICS, WATER_BED_METRIC, CHANNEL_BED_METRIC,
                 UNRECORDED_WATER_METRIC):
        if name in terrain:
            measurements[name] = terrain[name]
    for name in ("rim_area_share", "rim_width_variation_ratio", "rim_height_variation_ratio", "rim_relief_ratio",
                 "rim_very_steep_share", "steep_non_rock_share", "playable_neighbour_rms_delta_world_units",
                 *RIM_COVERAGE_METRICS):
        if name in terrain:
            measurements[name] = terrain[name]
    for band_kind in ("slope", "height"):
        for band in terrain[band_kind + "_bands"]:
            measurements[f"{band_kind}_band_{band['name']}_share"] = band["area_share"]
    return measurements


def list_rock_carrier_textures(paint: layer_profiles.PaintProfile) -> set[str]:
    return {texture for texture, role in paint.slot_carriers if role == paint_profile.CARRIER_ROCK}


def measure_rock_texture_share(row: CensusRow, rock_textures: set[str] | None = None) -> float | None:
    """The playable share of the row's rock-carrier slots (paint_profile.classify_slot_carriers: slots on slopes),
    the role paint_from_reference paints rock by; ``rock_textures`` (another row's carriers) replaces the row's own.
    None for a row without a measured paint layer: a whole-map name count is no measure of the same thing (it read
    Endor 0.48 against its carrier share 0.24). Felucia's reference paints rock bands in ground-named slots and
    scatters a rock-named slot as flat patches, so a name count judged the generated rock against the wrong slots
   ."""
    layers: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(row)
    if layers is None or layers.paint is None:
        return None
    counted: set[str] = rock_textures if rock_textures is not None else list_rock_carrier_textures(layers.paint)
    return float(sum(share for texture, share in layers.paint.slot_shares if texture in counted))


def _replace_rock_value_with_reference_carriers(current: CensusRow, reference_row: CensusRow,
                                                comparison: MetricComparison) -> None:
    """Set the comparison's value to the current map's share of the reference's rock-carrier textures. A session's
    own carriers follow its relief: the forest's heap slopes made Endor's base moss a rock carrier and read 0.50
    against Endor's 0.24, while the textures Endor paints rock with covered 0.24 of it."""
    reference_layers: layer_profiles.LayerProfiles | None = layer_profiles.read_row_layers(reference_row)
    if reference_layers is None or reference_layers.paint is None:
        return  # Without the reference's carriers the session's own classification is the only measure.
    share: float | None = measure_rock_texture_share(current, list_rock_carrier_textures(reference_layers.paint))
    assert share is not None, "the rock metric exists only for a row with a paint layer"
    comparison["value"] = share


def _comparison_hint(metric: str, verdict: str) -> str:
    is_below: bool = verdict == "below"
    if metric == "base_plate_contrast":
        return ("Give the base a worn dirt or gravel clearing with build_base_site (natural planets) or district pavement "
                "(built planets); broad paint skips recorded plates unless include_protected is true.")
    if metric == "layout_mirror_ratio":
        return "Place the landmark off the base-to-base axis and vary the ground between bases."
    if metric == "texture_repeat_score":
        return "Replace fine repeating blotches with broad, irregular patches of related ground textures."
    if metric == "landmark_count":
        return "Add a substantial cluster of ruins, structures or large landmark props outside the base clearings."
    if metric == "base_dressing_density":
        return f"Dress the bare base with clustered props, walls and an approach road within {BASE_DRESSING_RADIUS_WORLD_UNITS:g} world units."
    if metric == "lane_width_variation_ratio":
        return "Vary road width along the route with wider clearings and narrower approaches."
    if metric in INTERIOR_RELIEF_METRICS:
        return INTERIOR_RELIEF_HINT if is_below else INTERIOR_RELIEF_ABOVE_HINT
    if metric == "rim_relief_ratio" and not is_below:
        return "The rim is far more rugged than the play area: add interior hills and lower the rim peaks."
    if metric == "rim_rise_world_units":
        return "Shape ridges with spurs on the border band, vary its width, and keep it under the calibrated area share."
    if metric in RIM_COVERAGE_METRICS:
        return ("Join the border masses with raised saddles; keep only deliberate river or road exits open. Only a map "
                "whose planet reference has no frame is exempt, and frame_type none alone does not exempt it.")
    if metric.startswith("rim_"):
        return "Shape ridges with spurs on the border band, vary its width, and keep it under the calibrated area share; soften very steep faces and retain local relief."
    if metric == "straight_band_slope_count":
        return regularity.SLOPE_BAND_HINT
    if metric == ROCK_TEXTURE_SHARE_METRIC:
        return "Match the reference rock coverage; keep broad gentle ground in its soil or sand textures."
    if metric == "steep_non_rock_share":
        return CLIFF_TEXTURE_HINT
    if metric in ("straight_edge_ratio", "regular_arc_ratio", "object_row_count", "straight_band_slope_count"):
        return ("Fewer regular shapes than the comparison maps; preserve intentional natural variation." if is_below else
                "Review find_regular_shapes locations; wander edges and arcs, offset or vary object rows.")
    if metric == "texture_slots_above_min_share":
        return "Use more texture slots above the share threshold." if is_below else "Consolidate minor texture slots."
    if metric in ("top_texture_share", "top_three_texture_share"):
        return "Give the main ground textures more coverage." if is_below else "Spread coverage across more texture slots."
    if metric == "texture_transition_share":
        return "Break up broad texture patches with smaller blends." if is_below else "Join fragmented texture patches."
    if metric == "fine_relief_rms_world_units":
        return FINE_RELIEF_HINT_BELOW if is_below else FINE_RELIEF_HINT_ABOVE
    if metric == "texture_edge_contrast":
        return TEXTURE_EDGE_CONTRAST_HINT
    if metric == "relief_blob_kurtosis":
        return RELIEF_BLOB_KURTOSIS_HINT
    if metric == RELIEF_EVENNESS_METRIC:
        return RELIEF_EVENNESS_HINT_BELOW if is_below else RELIEF_EVENNESS_HINT_ABOVE
    if metric == "urban_building_modules_per_district_hectare" and is_below:
        return URBAN_BUILDING_MODULES_HINT_BELOW
    if metric in URBAN_DENSITY_METRICS:
        return URBAN_MODULES_HINT_BELOW if is_below else URBAN_MODULES_HINT_ABOVE
    if metric == RAMPART_HEIGHT_METRIC:
        return RAMPART_HEIGHT_HINT_BELOW if is_below else RAMPART_HEIGHT_HINT_ABOVE
    if metric == WATER_BED_METRIC:
        return WATER_BED_HINT_BELOW if is_below else WATER_BED_HINT_ABOVE
    if metric in PLAYABLE_RELIEF_METRICS:
        return PLAYABLE_RELIEF_HINT_BELOW if is_below else PLAYABLE_RELIEF_HINT_ABOVE
    if metric == "patch_tone_contrast":
        return PATCH_TONE_CONTRAST_HINT
    if metric == "neighbour_rms_delta_world_units":
        return "Add micro-relief with shape_landform hills or erode." if is_below else "Soften abrupt neighbouring height changes."
    if metric in ("mean_slope_degrees", "playable_mean_slope_degrees"):
        return "Add hills and slopes around playable routes." if is_below else "Open more gentle slopes and flats."
    if metric == "playable_steep_share":
        return (f"{'Add' if is_below else 'Reduce'} ground at {reference.STEEP_SLOPE_MIN_DEGREES:g} degrees or more "
                "inside the playable area; the border frame and stored carved channels "
                f"({CARVED_CHANNEL_SHARE_METRIC}) do not count.")
    if metric.startswith("slope_band_"):
        band: str = metric.removeprefix("slope_band_").removesuffix("_share")
        return f"{'Add' if is_below else 'Reduce'} {band} terrain; preserve playable routes."
    if metric.startswith(HEIGHT_BAND_METRIC_PREFIX):
        band = metric.removeprefix(HEIGHT_BAND_METRIC_PREFIX).removesuffix("_share")
        return f"Spread heights: {'move more' if is_below else 'move some'} ground {'into' if is_below else 'out of'} the {band} band."
    if metric in ("object_clustering_ratio", "object_clustering_worst_ratio"):
        return ("Spread some dressing out from dense clumps." if is_below else
                "Gather dressing into dense stands and clumps with open ground between.")
    if metric == "density_per_hectare":
        return "Add clustered dressing around landmarks and edges." if is_below else "Use fewer but more varied objects."
    if metric in ("category_count", "distinct_type_count"):
        return "Use more varied object categories and types." if is_below else "Concentrate dressing on fewer categories and types."
    if metric == "symmetry_score":
        return "Balance typed placements and terrain across the map." if is_below else "Break exact terrain and dressing symmetry."
    if metric.startswith("field_"):
        return "Add varied space fields while preserving travel lanes." if is_below else "Thin space fields while preserving travel lanes."
    if metric == "z_mean_world_units":
        return "Raise the mean space-object Z." if is_below else "Lower the mean space-object Z."
    if metric == "z_minimum_world_units":
        return "Raise the lowest space objects." if is_below else "Lower some space objects."
    if metric == "z_maximum_world_units":
        return "Raise some space objects." if is_below else "Lower the highest space objects."
    if metric in ("z_standard_deviation_world_units", "z_range_world_units"):
        return "Increase space-object Z spread." if is_below else "Reduce space-object Z spread."
    raise ValueError(f"No comparison hint for metric {metric!r}")


def _profile_samples(current: CensusRow, rows: list[CensusRow], name: str,
                     frame_type: FrameType | None = None) -> list[float]:
    shipped: list[CensusRow] = []
    for row in rows:
        if _is_shipped_peer(row, current) and name in (row["terrain"] or {}):
            shipped.append(row)
    same_planet: list[CensusRow] = [row for row in shipped if current["planet"]
        and (row["planet"] or "").casefold() == current["planet"].casefold()]
    cohort: list[CensusRow] = same_planet or shipped
    if name in RIM_COVERAGE_METRICS:
        return [float(row["terrain"][name]) for row in shipped]
    if name.startswith("rim_") or name in INTERIOR_RELIEF_METRICS:
        chosen_frame: FrameType = frame_type or infer_frame_type(current["terrain"] or {})
        cohort = [row for row in shipped if infer_frame_type(row["terrain"]) == chosen_frame]
    return [float(row["terrain"][name]) for row in cohort]


def measure_allowed_range(name: str, shipped_minimum: float, shipped_maximum: float) -> tuple[float, float]:
    """The census acceptance interval for a profile metric, given its shipped cohort extrema.

    frame_map builds against these same bounds, so a frame it accepts cannot depart here.
    """
    lower: float = shipped_minimum
    upper: float = shipped_maximum
    # More width variation only makes a rim more rugged, and more interior relief is never a fault, so they have no
    # upper bound. Rim relief does: far above the play area's relief is the tray rim.
    if name in LOWER_BOUND_METRICS or name in ("rim_width_variation_ratio", "rim_height_variation_ratio", "rim_perimeter_coverage", *INTERIOR_RELIEF_METRICS):
        upper = float("inf")
    # Less very steep or untextured steep ground is never a fault, so those shares have no lower bound.
    elif name in UPPER_BOUND_METRICS or name in ("rim_very_steep_share", "steep_non_rock_share", "object_clustering_worst_ratio", "longest_uncovered_rim_world"):
        lower = 0.0
    # Census detail metrics gate on the strict shipped extrema: any margin would let the reviewed faults pass.
    margin: float = 0.0 if name in (*CENSUS_DETAIL_METRICS, *RIM_COVERAGE_METRICS) else PROFILE_RANGE_MARGIN_RATIO
    if name == "rim_width_variation_ratio":
        # Shipped width variation goes as low as 0.016 (Utapau), so the general margin would let a zero-variation tray pass.
        margin = RIM_WIDTH_VARIATION_MARGIN_RATIO
    elif name == "rim_height_variation_ratio":
        margin = RIM_HEIGHT_VARIATION_MARGIN_RATIO
    return lower - margin, upper + margin


def _update_profile_comparison(name: str, value: float, values: list[float],
                               comparison: MetricComparison) -> list[MetricDeparture]:
    comparison["comparison_count"] = len(values)
    if len(values) < MIN_COMPARISON_MAPS:
        comparison["verdict"] = "unverified"
        return []
    minimum_allowed: float
    maximum_allowed: float
    minimum_allowed, maximum_allowed = measure_allowed_range(name, min(values), max(values))
    verdict: str = "below" if value < minimum_allowed else "above" if value > maximum_allowed else "within"
    quartiles: np.ndarray = np.quantile(values, COMPARISON_QUANTILES, method="linear")
    comparison.update(p25=float(quartiles[0]), p50=float(quartiles[1]), p75=float(quartiles[2]),
        minimum_allowed=minimum_allowed, maximum_allowed=maximum_allowed if np.isfinite(maximum_allowed) else None,
        comparison_count=len(values), verdict=verdict)
    if verdict == "within":
        return []
    return [dict(metric=name, verdict=verdict, distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                 hint=_comparison_hint(name, verdict))]


def _is_gameplay_peer(current: CensusRow, candidate: CensusRow) -> bool:
    # The campaign pool includes maps whose player headers are missing or inaccurate.
    is_same_layout: bool = (_is_land_campaign(current) or candidate["num_players"] == current["num_players"])
    side_world_units: float = max(current["size_world_units"])
    candidate_side_world_units: float = max(candidate["size_world_units"])
    is_similar_size: bool = (side_world_units / DEFAULT_COMPARISON_SIZE_RATIO <= candidate_side_world_units
                            <= side_world_units * DEFAULT_COMPARISON_SIZE_RATIO)
    has_measurements: bool = "objects" in candidate["gameplay_layout"]
    return all((_is_shipped_peer(candidate, current), is_same_layout, is_similar_size, has_measurements))


def compare_gameplay(current: CensusRow, rows: list[CensusRow]) -> GameplayComparison:
    cohort: list[CensusRow] = [row for row in rows if _is_gameplay_peer(current, row)]
    if len(cohort) < MIN_COMPARISON_MAPS:
        return dict(is_complete=False, comparison_maps=[row["map"] for row in cohort], requirements=[],
            limitation=f"Only {len(cohort)} shipped gameplay comparison maps; at least {MIN_COMPARISON_MAPS} required. Completeness is unverified.")
    measured: dict[str, reference.GameplayObjects] = {item["category"]: reference.GameplayObjects(**item)
        for item in current["gameplay_layout"].get("objects", ())}
    cohort_objects: list[dict[str, reference.GameplayObjects]] = [
        {item["category"]: reference.GameplayObjects(**item) for item in row["gameplay_layout"]["objects"]}
        for row in cohort]
    requirements: list[GameplayRequirement] = []
    categories: set[str] = set(measured).union(*(set(objects) for objects in cohort_objects))
    for category in sorted(categories):
        empty: reference.GameplayObjects = reference.GameplayObjects(category, 0, {})
        objects: reference.GameplayObjects = measured.get(category, empty)
        samples: list[reference.GameplayObjects] = [objects.get(category, empty) for objects in cohort_objects]
        if not samples:
            continue
        counts: list[int] = [sample.count for sample in samples]
        lower: float
        middle: float
        upper: float
        lower, middle, upper = map(float, np.quantile(counts, COMPARISON_QUANTILES, method="linear"))
        present_share_ratio: float = sum(count > 0 for count in counts) / len(counts)
        # Require what every shipped peer carries (the cohort minimum), so a design choice one shipped
        # map makes, such as Mandalore having no bunkers, is never forced on another map.
        required_count: int = min(counts)
        missing_count: int = max(0, required_count - objects.count)
        optional: bool = category in reference.OPTIONAL_GAMEPLAY_CATEGORIES
        type_names: list[str] = sorted({name for sample in samples for name in sample.type_counts})
        placement: list[str] = []
        for attribute, label in (("nearest_base_distances_world_units", "nearest base"),
                                 ("lane_distances_world_units", "straight base-to-base lane"),
                                 ("nearest_capture_distances_world_units", "nearest capture")):
            distances: list[float] = [distance for sample in samples for distance in getattr(sample, attribute)]
            if distances:
                placement.append(f"{label} median {median(distances):.0f} world units")
        hint: str = (f"{category}: {objects.count} present; add {missing_count} to reach {required_count} "
                     f"(shipped p25/p50/p75 {lower:g}/{middle:g}/{upper:g}); place "
                     f"{', '.join(type_names) or 'the reference types'}. Measured shipped placement: "
                     f"{'; '.join(placement) or 'no base or lane anchors available'}. "
                     "Spread placements across accessible routes on both sides; inspect reference_profile for the individual layout.")
        requirements.append(dict(category=category, count=objects.count, p25=lower, p50=middle, p75=upper,
            present_share_ratio=present_share_ratio, required_count=required_count, missing_count=missing_count,
            optional=optional, type_names=type_names, hint=hint))
    requirements += _require_team_reinforcement_points(current, cohort)
    limitation: str | None = None
    if not cohort or not requirements:
        limitation = "No measured shipped gameplay cohort matched kind, player count and size; completeness is unverified."
    is_complete: bool = limitation is None and not any(
        requirement["missing_count"] and not requirement["optional"] for requirement in requirements)
    return dict(is_complete=is_complete, comparison_maps=[row["map"] for row in cohort],
                requirements=requirements, limitation=limitation)


def _count_team_reinforcement_points(row: CensusRow) -> dict[str, int]:
    return {team["team"]: int(team["reinforcement_point_count"]) for team in row["gameplay_layout"].get("teams", ())
            if team["team"].startswith(TEAM_KEY_PREFIX)}


def _require_team_reinforcement_points(current: CensusRow, cohort: list[CensusRow]) -> list[GameplayRequirement]:
    """One requirement per team key of the cohort (team:00, ...): the neutral categories never count a team's own
    points, yet at game start a team's Team_NN reinforcement point is its only drop point and its unit cap (an earlier run in
    game: 0/0 without one). Every team of every shipped land skirmish map carries exactly one."""
    if current["kind"] != "land":
        return []
    current_counts: dict[str, int] = _count_team_reinforcement_points(current)
    cohort_counts: list[dict[str, int]] = [_count_team_reinforcement_points(row) for row in cohort]
    team_keys: set[str] = set().union(*cohort_counts)
    requirements: list[GameplayRequirement] = []
    for team_key in sorted(team_keys):
        counts: list[int] = [counts_by_team.get(team_key, 0) for counts_by_team in cohort_counts]
        # A team only some peers seat (Dagobah's Team_02) is a design choice, not a requirement.
        if min(counts) == 0:
            continue
        lower: float
        middle: float
        upper: float
        lower, middle, upper = map(float, np.quantile(counts, COMPARISON_QUANTILES, method="linear"))
        team_number: int = int(team_key.removeprefix(TEAM_KEY_PREFIX))
        category: str = TEAM_REINFORCEMENT_CATEGORY.format(team=team_number)
        type_name: str = gameplay.marker_type_name(None, "land", gameplay.Kind.REINFORCEMENT.value, team_number)
        count: int = current_counts.get(team_key, 0)
        required_count: int = min(counts)
        missing_count: int = max(0, required_count - count)
        hint: str = (f"{category}: {count} present; add {missing_count} to reach {required_count} "
                     f"(shipped p25/p50/p75 {lower:g}/{middle:g}/{upper:g}); place {type_name}. build_base_site "
                     f"places it on open base-edge ground; by hand, keep its {sites.TEAM_DROP_RADIUS_WORLD:g}-unit drop "
                     f"ring Clear and at least {sites.MIN_TEAM_DROP_STRUCTURE_CLEARANCE_WORLD:g} world units from "
                     "the team's structures.")
        requirements.append(dict(category=category, count=count, p25=lower, p50=middle, p75=upper,
            present_share_ratio=sum(value > 0 for value in counts) / len(counts), required_count=required_count,
            missing_count=missing_count, optional=False, type_names=[type_name], hint=hint))
    return requirements


def _is_land_campaign(row: CensusRow) -> bool:
    return row["kind"] == "land" and row["role"] == layer_profiles.ROLE_CAMPAIGN


def _is_shipped_peer(row: CensusRow, current: CensusRow) -> bool:
    if row["source"] != "shipped" or row["kind"] != current["kind"]:
        return False
    if _is_land_campaign(current):
        return layer_profiles.planet_from_map_name(row["map"]) is not None
    return row["role"] == layer_profiles.ROLE_SKIRMISH


def _select_cohort_values(name: str, current: CensusRow, rows: list[CensusRow],
                          measured_peers: dict[int, dict[str, float]], comparison: MetricComparison) -> list[float]:
    """Pick the biome cohort for look metrics and all shipped peers for the rest; records the label used."""
    peers: list[CensusRow]
    label: str
    if name in BIOME_METRICS:
        measured_rows: list[CensusRow] = [row for row in rows if name in measured_peers[id(row)]]
        peers, label = choose_biome_cohort(current, measured_rows)
    else:
        peers = [row for row in rows if _is_shipped_peer(row, current)]
        label = "all shipped " + current["kind"]
    values: list[float] = [measured_peers[id(row)][name] for row in peers if name in measured_peers[id(row)]]
    comparison["cohort"] = label
    comparison["comparison_count"] = len(values)
    return values


def _compare_detail_metric(name: str, value: float, values: list[float], comparison: MetricComparison,
                           current: CensusRow) -> list[MetricDeparture]:
    found: list[MetricDeparture] = _update_profile_comparison(name, value, values, comparison)
    if name == "layout_mirror_ratio" and found:
        axis: str = current.get("layout_mirror_axis", "unknown")
        found[0]["hint"] = f"Layout mirrors across {axis} axis. " + found[0]["hint"]
    worst_category: str | None = current.get("object_clustering_worst_category")
    if name == "object_clustering_worst_ratio" and worst_category is not None:
        comparison["category"] = worst_category
        if found:
            found[0]["hint"] = f"The {worst_category} category sets this value. " + found[0]["hint"]
    return found


def _select_planet_reference(current: CensusRow, rows: list[CensusRow],
                             reference_map: str | None) -> CensusRow | None:
    shipped: list[CensusRow] = [row for row in rows if _is_shipped_peer(row, current)]
    if reference_map is not None:
        normalized: str = reference_map.replace("\\", "/").casefold()
        matches: list[CensusRow] = [row for row in shipped
            if row["map"].casefold() == normalized or Path(row["map"]).name.casefold() == normalized]
        if not matches:
            raise ValueError(f"No shipped reference_map matches {reference_map!r}")
    else:
        planet: str = (current["planet"] or "").casefold()
        matches = [row for row in shipped if planet and (row["planet"] or "").casefold() == planet]
    return min(matches, key=lambda row: (abs(max(row["size_world_units"]) - max(current["size_world_units"])),
                                         row["map"])) if matches else None


def _is_border_open_by_design(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                              frame_type: FrameType | None) -> bool:
    """True when the requested frame_type is none and the planet reference has no census frame either.

    Unframed shipped maps cover 4-100% of their border by water and city edges, not raised rims, so asking such a map
    for raised saddles contradicts its reference. A framed reference keeps the coverage
    gate, so passing frame_type none cannot silence it."""
    if frame_type != "none":
        return False
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    if reference_row is None or reference_row["terrain"] is None:
        return False
    return infer_frame_type(reference_row["terrain"]) == "none"


def _apply_rim_rise_reference(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                              frame_type: FrameType | None, metrics: dict[str, MetricComparison],
                              departures: list[MetricDeparture]) -> None:
    """Judge the rim's mean rise over the play median against a framed planet reference, above only: a low rim is
    the coverage and area gates' to catch, and an unframed reference (no rise) sets no height. an earlier run rim rose 62.3
    against Endor's 35.6 and the frame layer passed."""
    comparison: MetricComparison | None = metrics.get(RIM_RISE_METRIC)
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    if comparison is None or reference_row is None or frame_type == "none":
        return
    reference_value: float | None = measure_row(reference_row).get(RIM_RISE_METRIC)
    if reference_value is None or reference_value <= 0:
        return
    upper: float = reference_value * REFERENCE_DEPARTURE_FACTOR_RATIO
    is_above: bool = comparison["value"] > upper
    comparison.update(reference_map=reference_row["map"], reference_value=reference_value,
                      reference_maximum_allowed=upper, verdict="above" if is_above else "within")
    if is_above:
        departures.append(dict(metric=RIM_RISE_METRIC, verdict="above",
                               distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                               hint=f"Reference {reference_row['map']} has {RIM_RISE_METRIC} {reference_value:.3g}; "
                                    f"current {comparison['value']:.3g}. {RIM_RISE_HINT}"))


def _name_rim_for_whole_map_deviation(metrics: dict[str, MetricComparison], departures: list[MetricDeparture],
                                      frame_type: FrameType | None) -> None:
    """Point a whole-map height deviation above the reference at the rim when the play area's own deviation is
    within its reference limits (RIM_DEVIATION_HINT), or at the border relief on a frameless map
    (BORDER_RELIEF_DEVIATION_HINT)."""
    whole: MetricComparison | None = metrics.get("standard_deviation_world_units")
    playable: MetricComparison | None = metrics.get(PLAYABLE_RELIEF_METRICS[0])
    if whole is None or playable is None or whole["verdict"] != "above":
        return
    is_playable_within: bool = "reference_value" in playable and playable["verdict"] not in ("above", "below")
    if not is_playable_within or "reference_value" not in whole:
        return
    outer_hint: str = BORDER_RELIEF_DEVIATION_HINT if frame_type == "none" else RIM_DEVIATION_HINT
    for departure in departures:
        if departure["metric"] == "standard_deviation_world_units":
            departure["hint"] = (f"Reference {whole['reference_map']} has standard_deviation_world_units "
                                 f"{whole['reference_value']:g}; current {whole['value']:g}. {outer_hint}")


def _apply_pond_reference(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                          metrics: dict[str, MetricComparison], departures: list[MetricDeparture]) -> None:
    """Judge the pond count against a planet reference with ponds; a dry reference, or none, asks for no ponds."""
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    reference_value: float = (read_layer_metrics(reference_row).get(POND_COUNT_METRIC, 0.0)
                              if reference_row is not None else 0.0)
    comparison: MetricComparison | None = metrics.get(POND_COUNT_METRIC)
    if comparison is None or not reference_value:
        return
    assert reference_row is not None
    lower: float = reference_value * MIN_POND_COUNT_REFERENCE_RATIO
    is_short: bool = comparison["value"] < lower
    comparison.update(reference_map=reference_row["map"], reference_value=reference_value,
                      reference_minimum_allowed=lower, verdict="below" if is_short else "within")
    if is_short:
        departures.append(dict(metric=POND_COUNT_METRIC, verdict="below",
                               distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                               hint=f"Reference {reference_row['map']} has {POND_COUNT_METRIC} {reference_value:.3g}; "
                                    f"current {comparison['value']:.3g}. {POND_COUNT_HINT}"))


def _apply_route_reference(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                           metrics: dict[str, MetricComparison], departures: list[MetricDeparture]) -> None:
    """Judge the trail web's ROUTE_REFERENCE_METRICS against a planet reference with a web."""
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    reference_values: dict[str, float] = read_layer_metrics(reference_row) if reference_row is not None else {}
    for name in ROUTE_REFERENCE_METRICS:
        comparison: MetricComparison | None = metrics.get(name)
        reference_value: float = reference_values.get(name, 0.0)
        if comparison is None or not reference_value:
            continue
        assert reference_row is not None, "a reference value comes from a reference row"
        lower: float = reference_value / REFERENCE_DEPARTURE_FACTOR_RATIO
        upper: float = reference_value * REFERENCE_DEPARTURE_FACTOR_RATIO
        value: float = comparison["value"]
        verdict: str = "below" if value < lower else "above" if value > upper else "within"
        comparison.update(reference_map=reference_row["map"], reference_value=reference_value,
                          reference_minimum_allowed=lower, reference_maximum_allowed=upper, verdict=verdict)
        if verdict != "within":
            departures.append(dict(metric=name, verdict=verdict,
                                   distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                                   hint=f"Reference {reference_row['map']} has {name} {reference_value:.3g}; current "
                                        f"{value:.3g}. Keep within a factor of {REFERENCE_DEPARTURE_FACTOR_RATIO:g}. "
                                        + ROUTE_WEB_HINT))


def _apply_planet_reference(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                            metrics: dict[str, MetricComparison], departures: list[MetricDeparture]) -> None:
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    reference_values: dict[str, float] = measure_row(reference_row) if reference_row is not None else {}
    if reference_row is not None and ROCK_TEXTURE_SHARE_METRIC in metrics:
        _replace_rock_value_with_reference_carriers(current, reference_row, metrics[ROCK_TEXTURE_SHARE_METRIC])
    name: str
    for name in REFERENCE_TERRAIN_METRICS:
        if name not in metrics:
            continue
        comparison: MetricComparison = metrics[name]
        value: float = comparison["value"]
        reference_value: float | None = reference_values.get(name)
        is_cut: bool = name == "straight_band_slope_count" and value > 0
        if name == WATER_BED_METRIC:
            _judge_water_bed_share(current, rows, reference_row, comparison, metrics.get(CHANNEL_BED_METRIC),
                                   metrics.get(UNRECORDED_WATER_METRIC), departures)
            continue
        if reference_value is None and not is_cut:
            continue
        verdict: str = "above"
        is_reference_far: bool = False
        hint: str = regularity.SLOPE_BAND_HINT
        if reference_value is not None:
            assert reference_row is not None
            lower: float = reference_value / REFERENCE_DEPARTURE_FACTOR_RATIO
            upper: float = reference_value * REFERENCE_DEPARTURE_FACTOR_RATIO
            comparison.update(reference_map=reference_row["map"], reference_value=reference_value,
                reference_minimum_allowed=lower, reference_maximum_allowed=upper)
            is_reference_far = value < lower or value > upper
            verdict = "below" if value < lower else "above"
            hint = (f"Reference {reference_row['map']} has {name} {reference_value:g}; current {value:g}. "
                    f"Keep departure within a factor of {REFERENCE_DEPARTURE_FACTOR_RATIO:g}. " +
                    _comparison_hint(name, verdict))
        if not (is_reference_far or is_cut):
            # Inside the planet reference's range outranks the cohort (forest spread 40.8 sat in Endor's
            # 34.4-58.1 and still failed on its frame cohort's 63-93).
            departures[:] = [departure for departure in departures if departure["metric"] != name]
            comparison["verdict"] = "within"
            continue
        far_distance: float = max([GAMEPLAY_SHORTFALL_DISTANCE_RATIO] +
            [departure["distance_outside_iqr_ratio"] for departure in departures if departure["metric"] == name])
        departures[:] = [departure for departure in departures if departure["metric"] != name]
        comparison["verdict"] = verdict
        departures.append(dict(metric=name, verdict=verdict,
            distance_outside_iqr_ratio=far_distance, hint=hint))


def _anchor_departures_to_reference(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                                    metrics: dict[str, MetricComparison], departures: list[MetricDeparture]) -> None:
    """Mark NEAR_REFERENCE_REASON on each far pool departure whose value lies within FAR_OUTSIDE_IQR_RATIO IQR of the
    planet reference's own value. A shipped map is acceptable by definition, so a value its reference has is never a
    far departure.
    Without a planet reference the pool's verdicts stand."""
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    if reference_row is None:
        return
    reference_values: dict[str, float] = measure_row(reference_row)
    for departure in departures:
        comparison: MetricComparison | None = metrics.get(departure["metric"])
        reference_value: float | None = reference_values.get(departure["metric"])
        # Gameplay shortfalls have no metric entry; reference-judged metrics already carry their reference's bounds.
        if comparison is None or "reference_map" in comparison:
            continue
        has_quartiles: bool = comparison["p25"] is not None
        if not has_quartiles or reference_value is None or departure["distance_outside_iqr_ratio"] <= FAR_OUTSIDE_IQR_RATIO:
            continue
        if not is_near_reference_value(comparison, reference_value):
            continue
        comparison.update(reference_map=reference_row["map"], reference_value=reference_value)
        departure["reason"] = NEAR_REFERENCE_REASON
        departure["hint"] = (f"Reference {reference_row['map']} has {departure['metric']} {reference_value:g}, close "
                             f"to current {comparison['value']:g}; no fix needed. " + departure["hint"])


def is_near_reference_value(comparison: MetricComparison, reference_value: float) -> bool:
    """Within FAR_OUTSIDE_IQR_RATIO pool IQR of the reference's value; within a factor of
    COLLAPSED_IQR_REFERENCE_FACTOR_RATIO of it where the IQR collapses."""
    lower: float = cast(float, comparison["p25"])
    upper: float = cast(float, comparison["p75"])
    value: float = comparison["value"]
    if upper > lower:
        return abs(value - reference_value) <= FAR_OUTSIDE_IQR_RATIO * (upper - lower)
    # min/max keep the band ordered for a negative reference value.
    band: tuple[float, float] = (reference_value / COLLAPSED_IQR_REFERENCE_FACTOR_RATIO,
                                 reference_value * COLLAPSED_IQR_REFERENCE_FACTOR_RATIO)
    return min(band) <= value <= max(band)


def measure_iqr_scale(lower: float, middle: float, upper: float) -> float:
    """The unit of distance_outside_iqr_ratio: the IQR; a collapsed IQR uses the median magnitude (at least one unit)
    so ties stay finite."""
    return upper - lower if upper > lower else max(abs(middle), 1.0)


def _is_far_departure(departure: MetricDeparture) -> bool:
    is_reference_anchored: bool = departure.get("reason") == NEAR_REFERENCE_REASON
    return departure["distance_outside_iqr_ratio"] > FAR_OUTSIDE_IQR_RATIO and not is_reference_anchored


def _choose_water_bed_target(current: CensusRow, rows: list[CensusRow],
                             reference_row: CensusRow | None) -> tuple[float, str] | None:
    """The water bed share to judge against and its source (a map path or a pool label): the planet reference's, else
    the median over the shipped skirmish maps of the planet's family, else over all of them; None when no map
    measures it."""
    if reference_row is not None:
        reference_share: float | None = measure_row(reference_row).get(WATER_BED_METRIC)
        return (reference_share, reference_row["map"]) if reference_share is not None else None
    peers: list[CensusRow] = [row for row in rows if _is_shipped_peer(row, current)]
    family: str | None = landmarks.family_for_planet(current["planet"])
    family_peers: list[CensusRow] = [row for row in peers
                                     if family is not None and landmarks.family_for_planet(row["planet"]) == family]
    pool: list[CensusRow] = family_peers or peers
    shares: list[float] = [measured[WATER_BED_METRIC] for measured in map(measure_row, pool)
                           if WATER_BED_METRIC in measured]
    if not shares:
        return None
    label: str = f"family {family}" if family_peers else "shipped cohort"
    return median(shares), f"{label} median ({len(shares)} maps)"


def _judge_water_bed_share(current: CensusRow, rows: list[CensusRow], reference_row: CensusRow | None,
                           comparison: MetricComparison, channel_comparison: MetricComparison | None,
                           unrecorded_comparison: MetricComparison | None,
                           departures: list[MetricDeparture]) -> None:
    """A wet target allows a factor of REFERENCE_DEPARTURE_FACTOR_RATIO either way; a dry one (at most
    DRY_MAP_MAX_WATER_BED_SHARE) allows no more than that share. On a map storing a River (channel_comparison, its
    CHANNEL_BED_METRIC) the water outside the channel is judged: ponds and any flood beside it. On a map recording
    water (unrecorded_comparison, its UNRECORDED_WATER_METRIC) only the recorded water is judged."""
    target: tuple[float, str] | None = _choose_water_bed_target(current, rows, reference_row)
    if target is None:
        return
    target_share: float
    source: str
    target_share, source = target
    is_dry: bool = target_share <= DRY_MAP_MAX_WATER_BED_SHARE
    lower: float = 0.0 if is_dry else target_share / REFERENCE_DEPARTURE_FACTOR_RATIO
    upper: float = DRY_MAP_MAX_WATER_BED_SHARE if is_dry else target_share * REFERENCE_DEPARTURE_FACTOR_RATIO
    comparison.update(reference_map=source, reference_value=target_share, reference_minimum_allowed=lower,
                      reference_maximum_allowed=upper)
    value: float = comparison["value"]
    judged_note: str = ""
    if channel_comparison is not None:
        value -= channel_comparison["value"]
        comparison["judged_value"] = value
        judged_note = (f" outside the stored River's channel ({CHANNEL_BED_METRIC} "
                        f"{channel_comparison['value']:g} apart)")
    if unrecorded_comparison is not None:
        value -= unrecorded_comparison["value"]
        comparison["judged_value"] = value
        judged_note += (f" less unrecorded standing water ({UNRECORDED_WATER_METRIC} "
                         f"{unrecorded_comparison['value']:g}; check_map names it)")
    if lower <= value <= upper:
        return
    verdict: str = "below" if value < lower else "above"
    comparison["verdict"] = verdict
    has_reference_ponds: bool = (reference_row is not None
                                 and measure_row(reference_row).get(POND_COUNT_METRIC, 0.0) > 0.0)
    hint: str = (WATER_BED_HINT_BELOW_PONDS if verdict == "below" and has_reference_ponds
                 else _comparison_hint(WATER_BED_METRIC, verdict))
    bound: str = (WATER_BED_HINT_DRY if is_dry
                  else f"Keep departure within a factor of {REFERENCE_DEPARTURE_FACTOR_RATIO:g}. " + hint)
    departures.append(dict(metric=WATER_BED_METRIC, verdict=verdict,
                           distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                           hint=f"Target {source} has {WATER_BED_METRIC} {target_share:g}; current {value:g}"
                                f"{judged_note}. {bound}"))


def _apply_tone_and_shape_rules(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                                metrics: dict[str, MetricComparison], departures: list[MetricDeparture]) -> None:
    """Far departures for blurred texture tone (below the reference ratio), blob relief (above ratio or cap) and
    uneven relief (outside the reference's evenness band)."""
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    reference_values: dict[str, float] = measure_row(reference_row) if reference_row is not None else {}
    for name in TONE_AND_SHAPE_METRICS:
        if name not in metrics:
            continue
        comparison: MetricComparison = metrics[name]
        value: float = comparison["value"]
        reference_value: float | None = reference_values.get(name)
        # Tone has no absolute floor (a one-slot moon is legitimately flat) and evenness differs by planet, so both
        # need a reference to judge.
        if name != "relief_blob_kurtosis" and reference_value is None:
            continue
        lower: float = 0.0
        upper: float = float("inf")
        if name == "relief_blob_kurtosis":
            upper = RELIEF_BLOB_KURTOSIS_MAX
            if reference_value is not None:
                upper = min(upper, reference_value * RELIEF_BLOB_KURTOSIS_MAX_REFERENCE_RATIO)
        elif name == RELIEF_EVENNESS_METRIC:
            lower = reference_value * RELIEF_EVENNESS_MIN_REFERENCE_RATIO
            upper = reference_value * RELIEF_EVENNESS_MAX_REFERENCE_RATIO
        else:
            lower = reference_value * TEXTURE_EDGE_CONTRAST_MIN_REFERENCE_RATIO
        if reference_value is not None:
            assert reference_row is not None
            comparison.update(reference_map=reference_row["map"], reference_value=reference_value)
        comparison.update(reference_minimum_allowed=lower,
                          reference_maximum_allowed=upper if np.isfinite(upper) else None)
        verdict: str = "below" if value < lower else "above" if value > upper else "within"
        comparison["verdict"] = verdict
        if verdict == "within":
            continue
        reference_text: str = (f"Reference {reference_row['map']} has {name} {reference_value:.3g}; "
                               if reference_row is not None and reference_value is not None else "")
        departures.append(dict(metric=name, verdict=verdict, distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
            hint=f"{reference_text}current {value:.3g}. {_describe_reference_edge_carriers(name, reference_row)}"
                 f"{_comparison_hint(name, verdict)}"))


def _describe_reference_edge_carriers(metric: str, reference_row: CensusRow | None) -> str:
    """For texture_edge_contrast, which layer holds the reference's edges (paint_profile attribution), so the agent
    fixes that layer; empty otherwise."""
    layers: layer_profiles.LayerProfiles | None = (layer_profiles.read_row_layers(reference_row)
                                                   if reference_row is not None else None)
    if metric != "texture_edge_contrast" or layers is None or layers.paint is None:
        return ""
    return paint_profile.describe_edge_carriers(layers.paint) + " " + PAINT_FROM_REFERENCE_HINT + " "


def is_built_planet(row: CensusRow) -> bool:
    return (row["planet"] or "").casefold() in BIOME_PLANETS["built"]


def _apply_built_planet_rules(current: CensusRow, rows: list[CensusRow], reference_map: str | None,
                              metrics: dict[str, MetricComparison], departures: list[MetricDeparture]) -> None:
    """Far departures for a thin or overfull district (factor of the reference city) and blotchy open-ground patches."""
    if "patch_tone_contrast" in metrics and is_built_planet(current):
        comparison: MetricComparison = metrics["patch_tone_contrast"]
        comparison.update(reference_minimum_allowed=PATCH_MIN_TONE_STEP, reference_maximum_allowed=None)
        is_blotchy: bool = comparison["value"] < PATCH_MIN_TONE_STEP
        comparison["verdict"] = "below" if is_blotchy else "within"
        if is_blotchy:
            departures.append(dict(metric="patch_tone_contrast", verdict="below",
                distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                hint=f"current {comparison['value']:.3g}, minimum {PATCH_MIN_TONE_STEP:g}. "
                     + _comparison_hint("patch_tone_contrast", "below")))
    # Only a recorded district has a known extent; a map's own dense cells would judge the city by itself.
    is_recorded_district: bool = current.get("urban_district_basis") == URBAN_DISTRICT_BASIS_RECORDED
    reference_row: CensusRow | None = _select_planet_reference(current, rows, reference_map)
    if reference_row is None:
        return
    judged_names: list[str] = list(URBAN_DENSITY_METRICS) if is_recorded_district else []
    # A reference without ramparts sets no bound: its crests stand at floor level.
    if reference_row.get(RAMPART_HEIGHT_METRIC):
        judged_names.append(RAMPART_HEIGHT_METRIC)
    for name in judged_names:
        reference_value: float | None = reference_row.get(name)
        if name in metrics and reference_value is not None:
            _judge_against_reference_city(name, reference_row["map"], reference_value, metrics[name], departures)


def _judge_against_reference_city(name: str, reference_map: str, reference_value: float, comparison: MetricComparison,
                                  departures: list[MetricDeparture]) -> None:
    value: float = comparison["value"]
    lower: float = reference_value / REFERENCE_DEPARTURE_FACTOR_RATIO
    upper: float = reference_value * REFERENCE_DEPARTURE_FACTOR_RATIO
    verdict: str = "below" if value < lower else "above" if value > upper else "within"
    comparison.update(reference_map=reference_map, reference_value=reference_value,
                      reference_minimum_allowed=lower, reference_maximum_allowed=upper, verdict=verdict)
    if verdict == "within":
        return
    departures.append(dict(metric=name, verdict=verdict,
        distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
        hint=f"Reference {reference_map} city has {name} {reference_value:.3g}; current district {value:.3g}. "
             f"Keep within a factor of {REFERENCE_DEPARTURE_FACTOR_RATIO:g}. " + _comparison_hint(name, verdict)))


def compare_rows(current: CensusRow, rows: list[CensusRow], options: ComparisonOptions, *,
                 document_role: str = layer_profiles.ROLE_SKIRMISH) -> CensusComparison:
    current = dict(current, role=document_role)
    if _is_land_campaign(current):
        # The file-name pool defines campaign membership even if the map header says otherwise.
        rows = [dict(row, role=document_role, planet=layer_profiles.pool_planet(row))
                for row in rows if _is_shipped_peer(row, current)]
    frame_type: FrameType | None = options.get("frame_type")
    if frame_type is not None and frame_type not in get_args(FrameType):
        raise ValueError("frame_type must be mountain, plateau or none")
    if current["terrain"] is not None:
        frame_type = frame_type or infer_frame_type(current["terrain"])
    longer_side_world_units: float = max(current["size_world_units"])
    size_ratio: float = options.get("size_ratio", DEFAULT_COMPARISON_SIZE_RATIO)
    if size_ratio < 1:
        raise ValueError("size_ratio must be at least 1")
    filters: CensusFilters = {"kind": current["kind"], "role": options.get("role", document_role)}
    if options.get("match_size", True):
        filters.update(min_size_world_units=longer_side_world_units / size_ratio,
                       max_size_world_units=longer_side_world_units * size_ratio)
    for name in ("planet", "min_size_world_units", "max_size_world_units"):
        if name in options:
            filters[name] = options[name]
    if "num_players" in options:
        filters.update(min_players=options["num_players"], max_players=options["num_players"])
    source: str = options.get("source", "both")
    if source not in ("stock", "mod", "both"):
        raise ValueError("source must be stock, mod or both")
    selected: list[CensusRow] = [row for row in rows if _matches(row, filters)
        and (source == "both" or row["source"] == ("shipped" if source == "stock" else "mod"))]
    selected.sort(key=lambda row: (row["map"], row["source"]))
    references: list[dict[str, float]] = [measure_row(row) for row in selected]
    measured_peers: dict[int, dict[str, float]] = {id(row): measure_row(row) for row in rows}
    is_border_open_by_design: bool = _is_border_open_by_design(current, rows, options.get("reference_map"), frame_type)
    metrics: dict[str, MetricComparison] = {}
    departures: list[MetricDeparture] = []
    for name, value in measure_row(current).items():
        values: list[float] = [item[name] for item in references if name in item]
        comparison: MetricComparison = dict(value=value, p25=None, p50=None, p75=None,
                                            verdict=None, comparison_count=len(values))
        metrics[name] = comparison
        if name in CENSUS_DETAIL_METRICS or name in BIOME_METRICS:
            values = _select_cohort_values(name, current, rows, measured_peers, comparison)
            # A shipped map whose roads cannot be traced measures zero variation, so no lower bound holds.
            if name == "lane_width_variation_ratio" and values and min(values) == 0:
                comparison["verdict"] = "descriptive"
                continue
            if name in CENSUS_DETAIL_METRICS or name == "object_clustering_worst_ratio":
                departures.extend(_compare_detail_metric(name, value, values, comparison, current))
                continue
        is_descriptive_layer: bool = name.startswith((ROUTE_METRIC_PREFIX, PURPOSE_METRIC_PREFIX, FOREST_METRIC_PREFIX,
                                                      TIER_METRIC_PREFIX, HEIGHT_BAND_METRIC_PREFIX))
        if name in (*WATER_LAYER_METRICS, CHANNEL_BED_METRIC, UNRECORDED_WATER_METRIC) or is_descriptive_layer:
            comparison["verdict"] = "descriptive"
            continue
        # Playable slope is judged only against the planet reference, like tone and shape.
        # Paint layer metrics are judged against the reference by paint_from_reference; the census only reports them.
        is_reference_only: bool = (name in (*TONE_AND_SHAPE_METRICS, *PLAYABLE_SLOPE_METRICS, *PLAYABLE_RELIEF_METRICS,
                                            CARVED_CHANNEL_SHARE_METRIC, WATER_BED_METRIC, *BUILT_PLANET_METRICS)
                                   or name.startswith(PAINT_METRIC_PREFIX))
        # Rim rise is judged only against a framed planet reference (_apply_rim_rise_reference).
        if name == RIM_RISE_METRIC or is_reference_only:
            comparison["verdict"] = "descriptive"
            continue
        if name.startswith("rim_") or name in ("steep_non_rock_share", *RIM_COVERAGE_METRICS, *INTERIOR_RELIEF_METRICS):
            is_unframed_rim_shape: bool = (name.startswith("rim_") and name not in RIM_COVERAGE_METRICS
                                           and frame_type == "none")
            if is_unframed_rim_shape or (name in RIM_COVERAGE_METRICS and is_border_open_by_design):
                comparison["verdict"] = "descriptive"
                continue
            shipped_values: list[float] = _profile_samples(current, rows, name, frame_type)
            departures.extend(_update_profile_comparison(name, value, shipped_values, comparison))
            continue
        if name == "object_clustering_worst_ratio":
            values = [row[name] for row in rows if _is_shipped_peer(row, current) and row.get(name) is not None]
            departures.extend(_update_profile_comparison(name, value, values, comparison))
            continue
        if len(values) < MIN_COMPARISON_MAPS:
            comparison["verdict"] = "unverified"
            continue
        lower: float
        middle: float
        upper: float
        lower, middle, upper = map(float, np.quantile(values, COMPARISON_QUANTILES, method="linear"))
        verdict: str = "below" if value < lower else "above" if value > upper else "within"
        comparison.update(p25=lower, p50=middle, p75=upper, verdict=verdict)
        if verdict == "within":
            continue
        scale: float = measure_iqr_scale(lower, middle, upper)
        distance: float = (lower - value if verdict == "below" else value - upper) / scale
        departures.append(dict(metric=name, verdict=verdict, distance_outside_iqr_ratio=distance,
                               hint=_comparison_hint(name, verdict)))
    _apply_planet_reference(current, rows, options.get("reference_map"), metrics, departures)
    _name_rim_for_whole_map_deviation(metrics, departures, frame_type)
    _apply_rim_rise_reference(current, rows, options.get("reference_map"), frame_type, metrics, departures)
    _apply_pond_reference(current, rows, options.get("reference_map"), metrics, departures)
    _apply_route_reference(current, rows, options.get("reference_map"), metrics, departures)
    _apply_tone_and_shape_rules(current, rows, options.get("reference_map"), metrics, departures)
    _apply_built_planet_rules(current, rows, options.get("reference_map"), metrics, departures)
    _anchor_departures_to_reference(current, rows, options.get("reference_map"), metrics, departures)
    calibration_peers: list[CensusRow] = [row for row in rows if row["source"] == "shipped"
        and _matches(row, filters) and row.get("layout_points")]
    layout_peers: list[CensusRow] = [row for row in calibration_peers
        if current["source"] != "shipped" or row["map"] != current["map"]]
    layout_matches: list[LayoutSimilarityMatch] = []
    if current.get("layout_points") and layout_peers:
        pair_scores: list[float] = [measure_layout_similarity(first, second)
            for index, first in enumerate(calibration_peers) for second in calibration_peers[index + 1:]]
        # The cap is the closest pair of shipped peers plus a margin, so shipped maps never flag each other.
        threshold: float = max(MIN_LAYOUT_SIMILARITY_RATIO,
            max(pair_scores, default=0.0) + LAYOUT_SIMILARITY_MARGIN_RATIO)
        layout_matches = sorted([dict(map=row["map"], similarity=measure_layout_similarity(current, row))
            for row in layout_peers], key=lambda item: (-item["similarity"], item["map"]))
        nearest_name: str = layout_matches[0]["map"]
        similarity: float = layout_matches[0]["similarity"]
        metrics["layout_similarity"] = dict(value=similarity, p25=None, p50=None, p75=threshold,
            verdict="above" if similarity > threshold else "within", comparison_count=len(layout_peers))
        if len(layout_peers) < MIN_COMPARISON_MAPS:
            metrics["layout_similarity"]["verdict"] = "unverified"
        elif similarity > threshold:
            departures.append(dict(metric="layout_similarity", verdict="above",
                distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                hint=f"Layout reproduces {nearest_name} (similarity {similarity:.3f}, cap {threshold:.3f}); redesign structure, marker and space-field positions and the backdrop planet."))
    gameplay_comparison: GameplayComparison = compare_gameplay(current, rows)
    unverified_metrics: list[UnverifiedMetric] = [dict(metric=name, comparison_count=metric["comparison_count"])
        for name, metric in metrics.items() if metric["verdict"] == "unverified"]
    if len(gameplay_comparison["comparison_maps"]) < MIN_COMPARISON_MAPS:
        unverified_metrics.append(dict(metric="gameplay_completeness",
            comparison_count=len(gameplay_comparison["comparison_maps"])))
    for requirement in gameplay_comparison["requirements"]:
        if requirement["missing_count"] and not requirement["optional"]:
            departures.append(dict(metric="gameplay_" + requirement["category"], verdict="below",
                distance_outside_iqr_ratio=GAMEPLAY_SHORTFALL_DISTANCE_RATIO,
                hint=requirement["hint"]))
    departures.sort(key=lambda item: (-item["distance_outside_iqr_ratio"], item["metric"]))
    return dict(comparison_count=len(selected),
                maps=[{"map": row["map"], "source": row["source"], "size_world_units": row["size_world_units"],
                       "num_players": row["num_players"], "planet": row["planet"]} for row in selected],
                gameplay_completeness=gameplay_comparison, layout_similarity_matches=layout_matches,
                filters=filters, texture_slot_min_share_ratio=TEXTURE_SLOT_MIN_SHARE_RATIO,
                metrics=metrics, frame_type=frame_type, unverified_metrics=unverified_metrics,
                far_outside_iqr=[item for item in departures if _is_far_departure(item)],
                near_outside_iqr=[item for item in departures if not _is_far_departure(item)])


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mod", type=Path)
    parser.add_argument("--source", choices=("stock", "mod", "both"), default="stock")
    arguments: argparse.Namespace = parser.parse_args()
    game: headless.Game = headless.load_game(arguments.game_folder, arguments.mod)
    build: CensusBuild = build_census(game, arguments.source)
    report: dict[str, object] = {**search_census(build.rows, {"limit": len(build.rows)}),
                                 "skipped": [asdict(item) for item in build.skipped]}
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
