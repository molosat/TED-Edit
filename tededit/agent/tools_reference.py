"""Reference and census tool registration; analysis stays in the Qt-free reference modules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import PurePosixPath
from typing import Any, cast

import numpy as np

from tededit import gameplay
from tededit.agent.authoring import route_profile, tier_profile
from tededit.document import MapDocument
from tededit.headless import Game, provider_for

from . import layer_profiles, reference, regularity
from .census import (DEFAULT_COMPARISON_SIZE_RATIO, FAR_OUTSIDE_IQR_RATIO, RELIEF_BLOB_KURTOSIS_MAX,
                     RELIEF_BLOB_KURTOSIS_MAX_REFERENCE_RATIO, TEXTURE_EDGE_CONTRAST_MIN_REFERENCE_RATIO,
                     FrameType, infer_frame_type, measure_layer_profiles, measure_rim_profile)
from .map_brief import BRIEF_INPUT_SCHEMA, preview_brief
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_review import CENSUS_GATE_SOURCE, read_census_gates, remember_gates

FIELD_DESCRIPTIONS: dict[str, str] = {
    "profiles": "Planet queries pool by kind and source separately; source defaults to stock, or select mod/both. Terrain statistics use map area weights.",
    "maps": "Contributing maps; planet queries use skirmish maps (header num_players >=2), direct queries also accept campaign/story. Metadata records every environment and skydome.",
    "map": "Virtual GameData path usable by compare_views; mod files override shipped files in map queries.",
    "kind": "Land or space; planet aggregates keep the two kinds separate.",
    "size_world_units": "Full placement rectangle width and height in world units, including the terrain border.",
    "planet": "Map header planet tag, or null when absent; environment names are also searchable tags.",
    "environments": "Environment names stored in the map.",
    "skydomes": "Primary and secondary skydome names across the map environments.",
    "source": "Map/profile source layer: shipped or mod. Planet queries default to stock; explicit stock/mod/both also select map-query contexts. Map queries without source retain winning overrides.",
    "area_hectares": "Full map area divided by 10,000 square world units, matching scatter density units.",
    "terrain": "Land height and texture statistics; null for space.",
    "playable_inset_world": ("Each land map's world units from each map edge in to its playable bound (min_x, min_y, "
                             "max_x, max_y sides); null when the bounds are unset. Pass the same insets to "
                             "set_playable_bounds."),
    "frame_type": "Census frame type (mountain, plateau or none) of each land map and, under terrain, the most common one; pass it to frame_map and compare_to_census.",
    "layers": ("Each land map's learned layer profiles (layered map method), and the profile's own when it holds one "
               "map: relief_class plus the water, routes, paint and tiers measurements (null until measured)."),
    "relief_class": (f"Measured relief class, one of {', '.join(layer_profiles.RELIEF_CLASSES)}, of each land map and, "
                     "under terrain, the most common one. tier: at least "
                     f"{tier_profile.MIN_TIER_LEVELS} flat levels each holding "
                     f"{tier_profile.TIER_MIN_PEAK_SHARE:g} of the playable area, "
                     f"{tier_profile.TIER_MIN_SPACING_WORLD:g}+ world units apart; massif: one level with heaps "
                     f"rising {layer_profiles.MASSIF_MIN_RISE_WORLD:g}+ (90th percentile); none: no rough outcrops; "
                     "heap otherwise."),
    "minimum_world_units": "Lowest terrain vertex after height-scale conversion.",
    "maximum_world_units": "Highest terrain vertex after height-scale conversion.",
    "mean_world_units": "Mean scaled terrain height; aggregates weight each map by area.",
    "standard_deviation_world_units": "Population height deviation, including between-map variation in aggregates.",
    "neighbour_rms_delta_world_units": "RMS height change between horizontal and vertical neighbouring vertices; larger means rougher.",
    "mean_slope_degrees": "Mean editor unquantised vertex-normal slope, in degrees.",
    "slope_bands": "Half-open slope bands in degrees; the final band includes all remaining slopes.",
    "height_bands": "Half-open absolute height bands in world units, including a below-zero band.",
    "lower": "Inclusive band edge in the band's units; null means unbounded.",
    "upper": "Exclusive band edge in the band's units; null means unbounded.",
    "area_share": "Terrain: vertex fraction weighted by map area; placement distance bands: object fraction weighted by count among maps with that feature. Bands are half-open.",
    "textures": "Each material slot including unused slots; aggregates combine equal texture names AND material settings.",
    "slot": "Zero-based source slot; null for an aggregate combined by texture name and material settings.",
    "name": "Texture, object category, type, or band name as appropriate; empty textures are unnamed slots.",
    "share": "Fraction of vertices assigned this slot; TED stores slot indices and rendering interpolates them; all shares sum to one.",
    "by_slope_band": "Textures: conditional vertex share within slope band (null if empty); placement: fraction of objects on nearest terrain vertices in each band.",
    "by_height_band": "Textures: conditional vertex share within height band (null if empty); placement: fraction of objects by nearest terrain vertex height.",
    "categories": "Placed objects grouped by the editor's XML category; unresolved categories stay Unknown.",
    "prop_types": "Every placed object type with density and clustering, including gameplay and background objects.",
    "count": "Number of placed objects in this category or type.",
    "count_per_hectare": "Count divided by full map area in hectares; absent types count as zero in aggregates.",
    "clustering_ratio": "Mean XY nearest-neighbour distance / (1 / (2 sqrt(count/area))); below 1 clusters, above 1 spreads; null below two objects; no boundary correction; aggregates count-weight measurable per-map ratios.",
    "field_types": "Space types with inherited asteroid-field, nebula or ion-storm XML flags; density is in prop_types.",
    "backdrop_types": "Space types whose inherited In_Background is true; sky names are in maps.skydomes.",
    "planet_types": "Background planets, moons, black holes and Death Star types classified by the existing backdrop helper.",
    "road_path_types": "Road path names and explicitly road-labelled track textures; rivers, waves and lights are excluded. Stored road paths use the editor spline.",
    "material": "Renderer material settings; aggregate keys preserve distinct settings, including unnamed visible and hole slots.",
    "hole": "Hidden terrain slot; assigned vertices do not contribute to visible_share.",
    "hard_edge": "Renderer fills touched cells for this slot rather than interpolating the normal soft edge.",
    "texture_scale_world_units": "Texture repeat scale in world units; renderer default 100 when absent.",
    "z_angle_degrees": "Texture orientation around Z in degrees; default zero.",
    "tilt_angle_degrees": "Texture projection tilt in degrees; default zero.",
    "diffuse": "RGB material diffuse multiplier; renderer default (1,1,1).",
    "specular": "RGB material specular multiplier; renderer default (0.7,0.7,0.7).",
    "normal_texture": "Material normal texture name, empty if unset.",
    "visible_share": "Fraction of non-hole vertices assigned this material, zero for holes; a visible coverage proxy, not rendered pixel coverage (interpolation and hard edges affect that).",
    "texture_transition_share": "Fraction of horizontal/vertical vertex neighbours with different slots, including holes; zero is contiguous uniform terrain, one is a checkerboard. Aggregates area-weight map values.",
    "water_bed_share": "Fraction of map vertices below the water table while water renders (ponds, canyons); zero for a dry map. compare_to_census judges it against the planet reference, else the family (or cohort) median; a dry target allows almost none.",
    "trail_web_share": f"Fraction of playable vertices in the trail web: dirt and sand slots (not rock-named, not the most common ground, painted mostly in pieces of {route_profile.TRAIL_SLOT_MIN_PIECE_WORLD:g}+ world units) under {reference.TRAIL_MAX_SLOPE_DEGREES:g} degrees, counted only when {route_profile.TRAIL_NETWORK_MIN_LONG_PIECE_RATIO:.0%} of the trail paint lies in pieces of {route_profile.TRAIL_NETWORK_MIN_PIECE_WORLD:g}+ world units; zero without a web. plan_layout's trail mesh uses it as its default trail_share_ratio.",
    "placement": "Per category/type terrain context, count-weighted across maps; XY nearest terrain vertex is clamped at edges. Space instead reports pooled Z statistics.",
    "road_distances": "Object distance bands to road centreline samples spaced at most 10 world units; empty when no roads exist. Aggregate shares condition on maps with this feature.",
    "cliff_distances": "Object distance bands to vertices with slope >=45 degrees and stored cliff spline samples; empty when absent. Aggregate shares condition on maps with cliffs.",
    "z_mean_world_units": "Mean object Z for space, null for land.",
    "z_standard_deviation_world_units": "Population object Z deviation, pooled including between-map variation; null for land.",
    "z_minimum_world_units": "Minimum space object Z, null for land.",
    "z_maximum_world_units": "Maximum space object Z, null for land.",
    "track_textures": "Track textures for rivers, waterfalls, waves and lights; shipped land roads are painted terrain textures with dressing, not inferred from tracks.",
    "gameplay_layout": f"Per-map gameplay layouts and planet summary: FoC land players share two team bases (Team_00/Team_01), with multiple {gameplay.TEAM_SPAWN_TYPE_NAME} objects; extra players do not imply extra bases. Follow the actual reference counts. Per-map objects record neutral gameplay families, concrete type counts and distances to bases, straight base-to-base lanes and captures; native houses are optional.",
    "player_counts": "Distinct map.num_players values across contributing maps.",
    "team_counts": "Distinct counts of starts from gameplay.start_markers, including owner-based EaW layouts.",
    "teams": "Per-map counts; summary counts are arithmetic means among maps containing this team/start key. Unassigned reinforcement points and pads are not attributed to a team.",
    "base_markers": "Base/start object type names; owner-based EaW starts may use a faction reinforcement point or spawn instead.",
    "capture_type_names": "Types classified CAPTURE_POINT by gameplay.marker_report, excluding separately classified pads and reinforcement points.",
    "base_distances_world_units": "All unordered base pairs measured in XY world units for this map.",
    "base_to_capture_distances_world_units": "All base/capture pairs measured in XY world units for this map.",
    "typical_base_distance_world_units": "Median of all contributing base-pair XY distances; null without pairs.",
    "typical_base_to_capture_distance_world_units": "Median of all contributing base/capture XY distances; null without pairs.",
    "nearby_dressing": "Placed types less than 100 world units from roads/cliffs, with counts, full-map density and mean offset; includes all placed types without guessing decorative intent.",
    "feature": "Feature measured: road or cliff.",
    "urban_modules": (f"Per land map with urban props: class_counts of facade, tunnel, halfwall, corner and wall modules; "
                      f"dense_cell_share_ratio of {reference.URBAN_DENSE_CELL_WORLD:g}-unit cells holding at least "
                      f"{reference.URBAN_DENSE_CELL_MIN_MODULES} modules; city_extent_hectares and city_extent_module_count over "
                      "the bounding box of those cells (compare with a district outline); wall_row_spacing_world is "
                      "the median spacing of fence rows across x and y, ascending: the reference block size for "
                      "build_district block_size_range. Mandalore's city is wall, half-wall and tunnel modules (composition walled). "
                      "city_extent_class_counts splits the extent's modules by class; district_area_share_ratio is the "
                      "module bounding box over the map area and edge_contact (corner, edge_band or interior, from "
                      "touched_edges) where it sits: size and place a new district outline by them. "
                      "rampart_height_world is the median terrain under halfwall, wall and facade modules above the "
                      "median under tunnels, rampart_width_world the crest cross-section at half that height: pass "
                      "both to build_district composition walled. module_centroid_world is the city's centre. rampart_layout "
                      "is how the ramparts run: line_counts (lines along x, along y), line_length_ratio of the city "
                      "extent, dash_length_range_world, gap_length_world, parapet, centre and tunnel module spacing, "
                      "centre_facade_share_ratio and modules stacked per spot; build_district walled builds new lines "
                      "with it."),
    "mean_offset_world_units": "Mean XY distance of nearby objects to road/cliff samples; centreline sampling error is at most 5 world units on straight segments.",
}


def _configured_game(context: AgentContext) -> Game:
    if context.game is None:
        raise AgentToolError("Reference maps need a configured game folder")
    return context.game


def list_reference_maps(
    context: AgentContext, arguments: dict[str, object]
) -> ToolResult:
    game: Game = _configured_game(context)
    maps: tuple[reference.ReferenceMap, ...] = reference.list_reference_maps(
        game.data,
        str(arguments["kind"]) if "kind" in arguments else None,
        str(arguments["planet"]) if "planet" in arguments else None,
    )
    return ToolResult(
        f"Found {len(maps)} reference maps",
        {
            "maps": [asdict(item) for item in maps],
            "field_descriptions": FIELD_DESCRIPTIONS,
        },
    )


def reference_profile(
    context: AgentContext, arguments: dict[str, object]
) -> ToolResult:
    game: Game = _configured_game(context)
    if ("map" in arguments) == ("planet" in arguments):
        raise AgentToolError("Provide exactly one of map or planet")
    profiles: tuple[reference.ReferenceProfile, ...]
    if "map" in arguments:
        requested: str = str(arguments["map"]).replace("\\", "/").upper()
        source: str | None = cast(str | None, arguments.get("source"))
        contexts: list[Game] = [game]
        if source == "stock":
            contexts = [reference.stock_context(game)]
        elif source == "both":
            contexts = [reference.stock_context(game), game]
        selected: list[reference.ReferenceProfile] = []
        for analysis_game in contexts:
            paths: tuple[str, ...] = tuple(analysis_game.data.list("DATA/ART/MAPS/*.TED"))
            matches: list[str] = [path for path in paths if path.upper() == requested
                                  or PurePosixPath(path).name.upper() == requested]
            if len(matches) > 1:
                raise AgentToolError("Ambiguous reference map; use its full census path")
            if not matches:
                continue
            is_mod: bool = analysis_game.data.source_layer(matches[0]) in analysis_game.data.mods
            if source in ("mod", "both") and analysis_game is game and not is_mod:
                continue
            selected.append(reference.profile_map(analysis_game, matches[0]))
        if not selected:
            raise AgentToolError("Reference map not found in selected source; use map_census")
        profiles = tuple(selected)
    else:
        try:
            profiles = reference.profile_planet(game, str(arguments["planet"]), str(arguments.get("source", "stock")))
        except ValueError as error:
            raise AgentToolError(str(error)) from error
    return ToolResult(
        f"Reference profile from {sum(len(profile.maps) for profile in profiles)} maps",
        {
            "profiles": [describe_profile(game, profile) for profile in profiles],
            "field_descriptions": FIELD_DESCRIPTIONS,
        },
    )


def read_census_frame_type(game: Game, map_path: str, document: MapDocument | None = None) -> FrameType:
    """The census frame type of a land map in game, cached per map path; document saves rereading it."""
    cache: reference.ReferenceCache = reference.get_or_create_cache(game.data)
    if map_path not in cache.frame_types:
        # Read as reference.profile_map reads it, so the frame type describes the same file as the statistics.
        map_document: MapDocument = document or MapDocument.from_bytes(game.data.read(map_path), persist_cache=False)
        cache.frame_types[map_path] = infer_frame_type(dict(measure_rim_profile(
            map_document, provider_for(map_document, game))))
    return cache.frame_types[map_path]


def read_playable_inset_world(game: Game, map_path: str,
                              document: MapDocument | None = None) -> reference.PlayableInset | None:
    """The playable inset per side of a land map in game, cached per map path; document saves rereading it."""
    cache: reference.ReferenceCache = reference.get_or_create_cache(game.data)
    if map_path not in cache.playable_insets:
        map_document: MapDocument = document or MapDocument.from_bytes(game.data.read(map_path), persist_cache=False)
        cache.playable_insets[map_path] = reference.measure_playable_inset_world(map_document)
    return cache.playable_insets[map_path]


def read_map_layers(game: Game, map_path: str) -> layer_profiles.LayerProfiles:
    """The layer profiles of a land map in game, cached per map path."""
    cache: reference.ReferenceCache = reference.get_or_create_cache(game.data)
    if map_path not in cache.layers:
        # Read as reference.profile_map reads it, so the layers describe the same file as the statistics.
        map_document: MapDocument = MapDocument.from_bytes(game.data.read(map_path), persist_cache=False)
        cache.layers[map_path] = measure_layer_profiles(map_document, game.data, provider_for(map_document, game))
    return cache.layers[map_path]


def describe_profile(game: Game, profile: reference.ReferenceProfile) -> dict[str, object]:
    """The profile as JSON, with each land map's census frame type and layer profiles (cached per map) so agents can
    pass the frame type to frame_map and pick generators by relief class."""
    if profile.terrain is None:
        return asdict(profile)
    map_layers: list[layer_profiles.LayerProfiles] = [read_map_layers(game, item.map) for item in profile.maps]
    if len(map_layers) == 1:
        profile = replace(profile, layers=map_layers[0])
    described: dict[str, Any] = asdict(profile)
    frame_types: list[str] = []
    for map_row, reference_map, layers in zip(described["maps"], profile.maps, map_layers):
        map_row["frame_type"] = read_census_frame_type(game, reference_map.map)
        inset: reference.PlayableInset | None = read_playable_inset_world(game, reference_map.map)
        map_row["playable_inset_world"] = asdict(inset) if inset is not None else None
        map_row["layers"] = asdict(layers)
        frame_types.append(map_row["frame_type"])
    relief_classes: list[str] = [layers.relief_class for layers in map_layers]
    # A planet profile pools maps; its frame type and relief class are the most common, ties going to the first map's.
    described["terrain"]["frame_type"] = max(frame_types, key=frame_types.count)
    described["terrain"]["relief_class"] = max(relief_classes, key=relief_classes.count)
    return described


CENSUS_FIELD_DESCRIPTIONS: dict[str, str] = {
    **FIELD_DESCRIPTIONS,
    "maps": "All TED maps, including campaign/story; rows capped by limit, summary includes every match.",
    "role": "skirmish for >=2 players; otherwise campaign when planet-tagged, other when untagged. This is a metadata heuristic, not mission detection.",
    "symmetry": "Centred normalized XY comparisons: x_axis reflects Y, y_axis reflects X; diagonals exchange normalized axes (rectangles are resampled); rotation_180 reverses both. Heights use 1 minus mean absolute error / height range, textures use matching slot fraction, objects use 1 minus mean nearest same-type normalized XY distance (clipped at 1). Mean of available components; empty maps score 1. Object facing, scale and Z are excluded.",
    "axes": "Scores for each named transform; heights/textures are null for space, objects is null when empty. Ties follow X, Y, diagonal, anti-diagonal, half-turn order.",
    "best": "Transform with the highest combined score; tied modes do not imply unique symmetry.",
    "score": "Mean of measurable component scores, from 0 to 1; 1 means no measured magnitude error. Read departure_ratio alongside it.",
    "top_types": "Up to five types per category, ranked by count then name, with full-map densities.",
    "departure_ratio": "Mean fraction of unequal heights, texture slots and unmatched typed XY positions for each transform; 0 is exact. Object overlap uses multisets and nine decimal normalized coordinate precision. Score measures error magnitude; departure measures how widely symmetry is broken.",
    "landform_descriptors": "Slope and absolute-height band names with nonzero area; no guessed geological labels.",
    "texture_palette": "Used material slot names and vertex shares; duplicate texture names can occupy distinct slots.",
    "categories": "Category density, placement statistics (including space Z spread) and five most frequent types per category; full types available from reference_profile.",
    "density_per_hectare": "All placed objects divided by full map area in hectares.",
    "object_clustering_ratio": f"Clark-Evans mean XY nearest-neighbour distance / (0.5 / sqrt(non-marker count / placement area)); lower means more clustered, 1 is uniform random. Null below {reference.MIN_CLUSTERING_OBJECTS} non-marker objects; no boundary correction. Marker XML categories are excluded. Stock land maps measure about 0.63 to 0.90 (median about 0.74).",
    "straight_edge_ratio": "Total reported straight boundary/contour length divided by terrain perimeter; land only, may exceed 1.",
    "regular_arc_ratio": "Total reported circle/ellipse arc length divided by terrain perimeter; land only, may exceed 1.",
    "object_row_count": "Number of disjoint same-type evenly spaced collinear object runs on land.",
    "distinct_type_count": "Exact number of placed object types, including those beyond category top_types.",
    "space_metrics": "Field type count, object count and density; pooled all-object Z mean, deviation, extrema and range. Empty maps omit Z metrics.",
    "summary": "Distributions over every filtered row before limit: kind, role, players, best symmetry, captures; size and density minimum/median/maximum.",
    "size_world_units": "Placement width and height; filters and relevance use the longer side. target_size_world_units sorts by absolute size difference, then descending symmetry, path and source.",
    "descriptor": "Case-insensitive substring across path, planet, active landform bands, environments, skydomes, texture, category, field, backdrop and top object names.",
    "source": "stock (default) excludes mods; mod includes winning mod maps; both keeps separate labelled stock and mod rows even at the same virtual path.",
}


def map_census(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    from . import census

    build: census.CensusBuild = census.build_census(
        _configured_game(context), str(arguments.get("source", "stock")), check_cancelled=context.check_cancelled)
    return ToolResult(f"Census searched {len(build.rows)} maps, skipped {len(build.skipped)}", {
        **census.search_census(build.rows, cast(census.CensusFilters, arguments)),
        "skipped": [asdict(item) for item in build.skipped], "field_descriptions": CENSUS_FIELD_DESCRIPTIONS})


COMPARISON_FIELD_DESCRIPTIONS: dict[str, str] = {
    **CENSUS_FIELD_DESCRIPTIONS,
    "maps": "Every contributing map, labelled shipped or mod; no result limit or pooling of overrides.",
    "source": "stock excludes mods; mod selects mod maps; default both when mods are configured, otherwise stock.",
    "filters": "Effective same-kind, role and optional planet/player/longer-side bounds; default role skirmish.",
    "texture_slot_min_share_ratio": "Slots count only when vertex share strictly exceeds this ratio (0.005 = 0.5 percent).",
    "metrics": "Per-map numeric measurements compared with unweighted census map quartiles; each band's share is a separate metric.",
    "value": "Current unsaved document measurement, using the same profiler as census rows.",
    "p25": "25th percentile with linear interpolation; null without measurable comparison maps.",
    "p50": "50th percentile (median) with linear interpolation; null without measurable comparison maps.",
    "p75": "75th percentile with linear interpolation; null without measurable comparison maps.",
    "verdict": "below, within (inclusive quartile boundaries), or above; null without comparison measurements.",
    "comparison_count": "Number of comparison maps; per metric excludes maps without that measurement (empty space maps have no Z statistics).",
    "gameplay_completeness": f"Independent shipped cohort of the same kind and player count, with longest side within {DEFAULT_COMPARISON_SIZE_RATIO:g} times the current map. Requirements give category counts, p25/p50/p75, deficits, concrete types and measured placement hints. is_complete is false for any required shortfall or an unavailable cohort; native_spawn_houses is optional. Clear every gameplay shortfall before saving.",
    "far_outside_iqr": f"Gameplay shortfalls are always far departures and must be cleared before saving. Other departures strictly more than {FAR_OUTSIDE_IQR_RATIO} IQR beyond the nearest quartile: fix each or explain why the requested design needs it. Shipped maps typically have at most about two (special built settings can have more). Ordered by descending distance, then metric name. No matches cannot establish G4.",
    "near_outside_iqr": f"Other departures outside the quartiles, up to and including {FAR_OUTSIDE_IQR_RATIO} IQR: normal variation needing no chasing; shipped maps typically have several. Also lists, with reason near_reference, departures farther out whose value lies within {FAR_OUTSIDE_IQR_RATIO} IQR of the planet reference's own value. Ordered by descending distance, then metric name.",
    "metric": "Metric name in the metrics table, or gameplay_<category> from gameplay_completeness; terrain height deviation and Z measurements use world units, slopes degrees, shares ratios.",
    "distance_outside_iqr_ratio": "Distance from nearest quartile divided by IQR; collapsed IQR uses max(abs(median), 1 unit). Gameplay shortfalls use a fixed far-priority value rather than a statistical distance.",
    "hint": "Suggested edit direction; explain intentional design exceptions before claiming G4.",
    "texture_slots_above_min_share": "Number of slots exceeding texture_slot_min_share_ratio, including unnamed or hole slots like the census palette.",
    "top_texture_share": "Largest used-slot vertex share.",
    "top_three_texture_share": "Sum of the three largest used-slot vertex shares (all slots when fewer than three).",
    "category_count": "Number of populated XML object categories.",
    "symmetry_score": CENSUS_FIELD_DESCRIPTIONS["score"],
    "field_type_count": "Number of distinct space field types identified by inherited XML flags.",
    "field_count": "Number of placed space field objects.",
    "field_density_per_hectare": "Space field objects divided by full map area in hectares.",
    "z_range_world_units": "Maximum minus minimum Z across all placed space objects.",
    "slope_band_<name>_share": "Vertex share in the named reference slope band: flat, rolling, steep or cliff.",
    "height_band_<name>_share": "Vertex share in the named absolute height band: below_zero, low, middle or high.",
    "playable_mean_slope_degrees": ("Mean slope over the playable area only, as compare_views' strip reads it; judged "
        "against the planet reference, where whole-map slope lets a flat border hide a steep play area."),
    "playable_steep_share": (f"Playable-area vertex share at {reference.STEEP_SLOPE_MIN_DEGREES:g} degrees or more, "
        "cliffs included, as compare_views' strip reads it; judged against the planet reference."),
    "texture_edge_contrast": ("Mean absolute texture-luminance step between neighbouring playable vertices (0-1). Far below "
        f"when under {TEXTURE_EDGE_CONTRAST_MIN_REFERENCE_RATIO:g} times the planet reference: ground reads as one blurred tone."),
    "relief_blob_kurtosis": ("Kurtosis of the playable mound band (250-900 world-unit wavelengths). Far above when over "
        f"{RELIEF_BLOB_KURTOSIS_MAX_REFERENCE_RATIO:g} times the planet reference or over {RELIEF_BLOB_KURTOSIS_MAX:g}: "
        "relief is a few big blobs."),
}


def compare_to_census(context: AgentContext, arguments: dict[str, object], *,
                      pool: Sequence[Mapping[str, Any]] | None = None) -> ToolResult:
    from . import census

    game: Game = _configured_game(context)
    options: census.ComparisonOptions = cast(census.ComparisonOptions, dict(arguments))
    options.setdefault("source", "both" if game.data.mods else "stock")
    if context.check_cancelled is not None:
        context.check_cancelled()
    current: census.CensusRow = census.describe_document(context.document, context.provider,
                                                         texture_data=game.data)
    role: str = layer_profiles.read_document_role(context.document)
    is_land_campaign: bool = role == layer_profiles.ROLE_CAMPAIGN and context.document.kind == "land"
    if pool is None and is_land_campaign:
        pool = layer_profiles.read_pool_rows(game, role)
    build: census.CensusBuild
    comparison_rows: list[census.CensusRow]
    if pool is None:
        build = census.build_census(game, options["source"], check_cancelled=context.check_cancelled)
        comparison_rows = list(build.rows)
        # The gameplay cohort needs shipped maps even when comparing against mods.
        if options["source"] == "mod":
            comparison_rows.extend(census.build_census(game, "stock", check_cancelled=context.check_cancelled).rows)
    else:
        comparison_rows = cast(list[census.CensusRow], list(pool))
        build = census.CensusBuild(comparison_rows)
    comparison: census.CensusComparison = census.compare_rows(current, comparison_rows, options, document_role=role)
    descriptions: dict[str, str] = COMPARISON_FIELD_DESCRIPTIONS
    if is_land_campaign:
        descriptions = {**descriptions,
            "filters": "Effective kind and role with optional planet, player and longer-side bounds. "
                       "Campaign pool planets come from the map filenames.",
            "gameplay_completeness": f"Independent shipped campaign cohort with longest side within "
                                     f"{DEFAULT_COMPARISON_SIZE_RATIO:g} times the current map. Requirements give "
                                     "category counts, quartiles, deficits, concrete types and placement hints."}
    result_data: dict[str, object] = {**comparison, "source": options["source"],
        "skipped": [asdict(item) for item in build.skipped], "field_descriptions": descriptions}
    limitation: str | None = comparison["gameplay_completeness"]["limitation"]
    result_data["gameplay_limitation"] = limitation
    count: int = comparison["comparison_count"]
    summary: str = (f"Compared with {count} maps; {len(comparison['far_outside_iqr'])} far departures to fix "
                    f"(or explain why the requested design needs them); "
                    f"{len(comparison['near_outside_iqr'])} near departures are normal variation")
    if not count:
        summary = "No comparison maps matched; broaden filters before claiming G4"
    for departure in comparison["far_outside_iqr"]:
        summary += f"\n{departure['metric']} ({departure['verdict']}): {departure['hint']}"
    if limitation is not None:
        summary += "\n" + limitation
    return ToolResult(summary, result_data)


REGULARITY_FIELD_DESCRIPTIONS: dict[str, str] = {
    "findings": "Land-only geometric evidence; built settings may intentionally contain regular shapes. Empty space results are unsupported, not a naturalness verdict.",
    "kind": "straight_edge, straight_band, convex_blob, regular_arc, rectangular_patch, mirrored_layout, object_row or edge_overhang.",
    "layer": "textures (dominant vertex slot), base_plates (recorded build_base_site outlines), heights:<contour world height>, heights or objects.",
    "object_ids": "edge_overhang only: ids of the objects whose measured model hangs past the terrain edge.",
    "location": "XY world coordinates: start/end or centre/radii, and bounding_box_world_units [minimum, maximum]. Arc axis_directions are matrix columns; objects include type_crc; symmetry includes transform.",
    "size": "Measured lengths, extents and spacing in world units, count, arc angle in radians, fitted radial residual, straight-side share (rectangular_patch straight_share_ratio) or symmetry score ratios.",
    "hint": "Suggested local edit; inspect the setting before changing intentional architecture.",
    "metrics": "The same straight_edge_ratio, regular_arc_ratio and object_row_count stored in census rows; length ratios use terrain perimeter.",
    "finding_counts": "This map's finding count per kind.",
    "reference_finding_counts": "With reference_map only: that shipped map's own finding count per kind, measured the same way. A shipped map is acceptable by definition, so a kind at or below its count is the reference's style, not a defect.",
    "symmetry": CENSUS_FIELD_DESCRIPTIONS["symmetry"],
    "thresholds": (f"Named constants in regularity.py, calibrated on shipped land skirmish maps; tracing uses at most "
                   f"{regularity.MAX_TRACE_SIDE_VERTICES} vertices per side; object rows sample {regularity.MAX_ROW_ANCHORS} "
                   f"anchors and {regularity.MAX_ROW_NEIGHBOURS} nearest directions per type."),
}


def read_team_base_positions(context: AgentContext) -> np.ndarray:
    report: gameplay.MarkerReport = gameplay.marker_report(context.document, context.provider)
    positions: list[tuple[float, float]] = [tuple(row.position[:2]) for row in report.rows
                                            if row.kind is gameplay.Kind.START and row.team is not None]
    return np.array(positions, dtype=float).reshape(-1, 2)


def count_findings_by_kind(result: regularity.RegularityResult) -> dict[str, int]:
    counts: dict[str, int] = {}
    for finding in result["findings"]:
        counts[finding["kind"]] = counts.get(finding["kind"], 0) + 1
    return dict(sorted(counts.items()))


def measure_regular_shapes(context: AgentContext) -> regularity.RegularityResult:
    # Space maps have no lanes to trace, so their markers are not read.
    bases: np.ndarray | None = read_team_base_positions(context) if context.document.kind == "land" else None
    return regularity.find_regular_shapes(context.document, context.check_cancelled, team_base_positions=bases,
                                          look_up_model_extent=regularity.build_model_extent_lookup(context))


def count_reference_findings(context: AgentContext, reference_map: str) -> tuple[str, dict[str, int]]:
    """The named shipped map's (path, finding count per kind), measured as the session map is."""
    # Imported here: tools_relief imports tools_reference at module level.
    from .tools_relief import _open_named_reference

    if context.game is None:
        raise AgentToolError("reference_map needs a configured game")
    stock: Game = reference.stock_context(context.game)
    map_path: str
    reference_document: MapDocument
    map_path, reference_document = _open_named_reference(context.game, reference_map)
    reference_context: AgentContext = replace(context, document=reference_document,
                                              provider=provider_for(reference_document, stock))
    return map_path, count_findings_by_kind(measure_regular_shapes(reference_context))


def find_regular_shapes(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    result: regularity.RegularityResult = measure_regular_shapes(context)
    finding_counts: dict[str, int] = count_findings_by_kind(result)
    result_data: dict[str, object] = {**result, "finding_counts": finding_counts,
                                      "field_descriptions": REGULARITY_FIELD_DESCRIPTIONS}
    summary: str = (f"Found {len(result['findings'])} regular layout features" if result["findings"] else
        "No findings of the kinds checked: straight edges, regular arcs, convex blobs, elongated bands, "
        "straight and parallel bands, rectangular patches, object rows, props over the terrain edge "
        "and plane mirror symmetry (land only).")
    if "reference_map" in arguments:
        reference_path: str
        reference_counts: dict[str, int]
        reference_path, reference_counts = count_reference_findings(context, str(arguments["reference_map"]))
        result_data.update(reference_map=reference_path, reference_finding_counts=reference_counts)
        beside: str = ", ".join(f"{kind} {count} (reference {reference_counts.get(kind, 0)})"
                                for kind, count in finding_counts.items())
        summary += f"; by kind against {reference_path}: {beside or 'none'}"
    return ToolResult(summary, result_data)


def _commit_reference_result(context: AgentContext, outcome: object) -> ToolResult:
    return cast(ToolResult, outcome)


def _commit_census_result(context: AgentContext, outcome: object) -> ToolResult:
    # The worker measured a snapshot; its gates belong to the live document, which record_review reads.
    result: ToolResult = cast(ToolResult, outcome)
    remember_gates(context.document, CENSUS_GATE_SOURCE, read_census_gates(result.data))
    return result


def _run_compare_to_census(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return _commit_census_result(context, compare_to_census(context, arguments))


def register_reference_tools() -> None:
    register(ToolSpec(
        "find_regular_shapes", "Find regular shapes",
        "Find long straight terrain/texture edges and bands, convex oval blobs, fitted circles/ellipses, square plates and texture patches, props hanging past the terrain edge, per-layer symmetry and evenly spaced same-type object rows on land. Read-only cancellable snapshot worker analysis; returns world locations and editing hints.",
        {"type": "object", "properties": {
            "reference_map": {"type": "string", "description": "Optional shipped map path or filename; its own finding count per kind is reported beside this map's."}},
         "additionalProperties": False},
        False, find_regular_shapes, compute=find_regular_shapes, commit=_commit_reference_result))
    register(ToolSpec(
        "compare_to_census", "Compare to census",
        "Measure the open unsaved document against shipped/mod maps before claiming G4. Read-only worker analysis; returns quartiles, verdicts and ordered editing hints.",
        {"type": "object", "properties": {
            "source": {"type": "string", "enum": ["stock", "mod", "both"],
                       "description": "Default both with a configured mod, otherwise stock."},
            "role": {"type": "string", "enum": [layer_profiles.ROLE_SKIRMISH, layer_profiles.ROLE_CAMPAIGN, "other"],
                     "description": "Defaults to the open document's role."},
            "planet": {"type": "string", "description": "Optional exact planet tag, case-insensitive."},
            "reference_map": {"type": "string", "description": "Shipped reference path or filename; defaults to the current planet's nearest-size shipped map."},
            "num_players": {"type": "integer", "minimum": 0, "description": "Optional exact header player count."},
            "match_size": {"type": "boolean", "description": "Default true; false removes automatic size bounds."},
            "size_ratio": {"type": "number", "minimum": 1,
                           "description": f"Default {DEFAULT_COMPARISON_SIZE_RATIO}; longer side in [current/ratio, current*ratio]."},
            "min_size_world_units": {"type": "number", "minimum": 0, "description": "Override lower longer-side bound."},
            "max_size_world_units": {"type": "number", "minimum": 0, "description": "Override upper longer-side bound."},
            # Mirrors census.FrameType; census is imported lazily, so the enum is spelled out here.
            "frame_type": {"type": "string", "enum": ["mountain", "plateau", "none"],
                           "description": "Intended map frame; rim metrics compare against shipped maps of this frame type. With none, rim shape metrics "
                                          "are descriptive, and rim coverage is too when the planet reference also has no frame. "
                                          "Default: inferred from the current rim. Choose it before shaping; never change it to silence a departure."},
        }, "additionalProperties": False},
        False, _run_compare_to_census, compute=compare_to_census, commit=_commit_census_result))
    census_properties: dict[str, object] = {
        "source": {"type": "string", "enum": ["stock", "mod", "both"]},
        "kind": {"type": "string", "enum": ["land", "space"]},
        "role": {"type": "string", "enum": ["skirmish", "campaign", "other"]},
        "planet": {"type": "string"}, "descriptor": {"type": "string"},
        "limit": {"type": "integer", "minimum": 1},
        "target_size_world_units": {"type": "number", "minimum": 0},
    }
    for measurement in ("players", "size_world_units", "symmetry", "captures", "density_per_hectare"):
        for bound in ("min", "max"):
            census_properties[bound + "_" + measurement] = {
                "type": "integer" if measurement in ("players", "captures") else "number", "minimum": 0}
            if measurement == "symmetry":
                census_properties[bound + "_" + measurement]["maximum"] = 1
    register(ToolSpec(
        "map_census", "Map census",
        "Search every shipped or mod TED map, including campaign/story, for design references. Lazy disk cache; filter by kind, role, planet, players, size, symmetry, captures, density or descriptor. Read-only worker analysis.",
        {"type": "object", "properties": census_properties, "additionalProperties": False},
        False, map_census, compute=map_census, commit=_commit_reference_result))
    register(
        ToolSpec(
            "list_reference_maps",
            "List reference maps",
            "Find shipped and mod skirmish maps by kind and exact planet or environment tag.",
            {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["land", "space"]},
                    "planet": {"type": "string"},
                },
                "additionalProperties": False,
            },
            False,
            list_reference_maps,
            compute=list_reference_maps,
            commit=_commit_reference_result,
        )
    )
    register(ToolSpec(
        "preview_brief",
        "Preview map brief",
        "Resolve a Galactic Conquest land map brief against shipped campaign maps and show its defaults. Read-only.",
        {
            "type": "object",
            "properties": {"brief": BRIEF_INPUT_SCHEMA},
            "required": ["brief"],
            "additionalProperties": False,
        },
        False,
        preview_brief,
        compute=preview_brief,
        commit=_commit_reference_result,
    ))
    register(
        ToolSpec(
            "reference_profile",
            "Reference profile",
            "Learn Petroglyph texture blends, terrain, dressing, density and clustering; supply exactly one map or planet. Read-only and memory-cached.",
            {
                "type": "object",
                "properties": {"map": {"type": "string"}, "planet": {"type": "string"},
                               "source": {"type": "string", "enum": ["stock", "mod", "both"]}},
                "additionalProperties": False,
            },
            False,
            reference_profile,
            compute=reference_profile,
            commit=_commit_reference_result,
        )
    )
