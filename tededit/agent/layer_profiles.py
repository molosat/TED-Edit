"""Per-layer learned profiles of land maps for the layered map method, and the targets a session is judged against.

Owns LayerProfiles with its per-layer profile dataclasses, the measured relief class, pooling per-map profiles into
family targets (median and interquartile range per field), reading the shipped land pools (skirmish maps, or the
numbered campaign maps), and choosing a session's targets: its planet's shipped map, else the planet family's pool,
else the whole pool. It does not measure layers: census
measures every land row's LayerProfiles, and each layer's measurer lives with that layer.
"""
from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from tededit import fields as map_fields, gameplay, headless, kernel, shaping
from tededit.agent.authoring import landmarks, relief_profile, relief_raster, tier_profile
from tededit.document import MapDocument
from tededit.agent.authoring.forest_ground import NO_FOREST_PROFILE, ForestProfile
from tededit.agent.authoring.route_profile import PurposeProfile, RouteProfile
from tededit.agent.authoring.tier_profile import TierProfile
from tededit.agent.authoring.water_profile import WaterProfile
from tededit.agent.authoring.woodland import WoodlandProfile
# The paint layer's profile lives with its measurer; it is re-exported here with the other layers.
from tededit.agent.authoring.paint_profile import PaintProfile

from .registry import AgentContext, AgentToolError

RELIEF_CLASS_HEAP = "heap"
RELIEF_CLASS_TIER = "tier"
RELIEF_CLASS_MASSIF = "massif"
RELIEF_CLASS_NONE = "none"
RELIEF_CLASSES: tuple[str, ...] = (RELIEF_CLASS_HEAP, RELIEF_CLASS_TIER, RELIEF_CLASS_MASSIF, RELIEF_CLASS_NONE)
# The relief generator each class's maps are built with, and why; the relief tools name it when a reference's class
# is not theirs.
RELIEF_CLASS_TOOL_HINTS: dict[str, str] = {
    RELIEF_CLASS_HEAP: "shape_reference_relief (rock heaps on open ground)",
    RELIEF_CLASS_TIER: "shape_reference_tiers (flat levels stacked by cliffs, with mesas)",
    RELIEF_CLASS_MASSIF: "shape_reference_relief (tall massifs; no strength change needed)",
    RELIEF_CLASS_NONE: "no relief generator: keep the ground gentle and shape only features (smooth_relief)"}
# Without any measured map the relief generator's family defaults are heap profiles, so heap is the default class.
DEFAULT_RELIEF_CLASS = RELIEF_CLASS_HEAP
# One-level relief whose heaps stand this tall is massif (Corellia 82, the lowest; Geonosis 68 stays heap).
MASSIF_MIN_RISE_WORLD = 75.0
# Below both of these a map has no relief to learn (every shipped map has rise 22+, Dagobah the lowest).
NONE_MAX_RISE_WORLD = 15.0
NONE_MAX_TREND_RMS_WORLD = 5.0
POOL_QUARTILES_PERCENT: tuple[float, float, float] = (25.0, 50.0, 75.0)
# Every shipped land skirmish map is named _MP_LAND_*. Describing only these keeps a cold first call to about a
# tenth of the full stock census, under the agent tool timeout; rows are still filtered by kind, role and source.
SHIPPED_LAND_SKIRMISH_PATTERN = "DATA/ART/MAPS/_MP_LAND_*.TED"
SHIPPED_LAND_CAMPAIGN_PATTERN = "DATA/ART/MAPS/_LAND_PLANET_*.TED"
ROLE_SKIRMISH = "skirmish"
ROLE_CAMPAIGN = "campaign"
# Numbered maps form the campaign pool because their role and planet tags can be missing or inaccurate.
CAMPAIGN_LAND_MAP_NAME: re.Pattern[str] = re.compile(r"_LAND_PLANET_([A-Z]+)_(\d+)\.TED", re.IGNORECASE)
SOURCE_PLANET_REFERENCE = "planet reference"
SOURCE_FAMILY = "family"
SOURCE_COHORT_TEMPLATE = "cohort of all shipped land {role} maps"
SOURCE_NONE_TEMPLATE = ("no measured shipped land {role} maps (is a game configured?); relief class defaults to "
                        + DEFAULT_RELIEF_CLASS)
SOURCE_COHORT = SOURCE_COHORT_TEMPLATE.format(role=ROLE_SKIRMISH)
SOURCE_NONE = SOURCE_NONE_TEMPLATE.format(role=ROLE_SKIRMISH)


@dataclass(frozen=True)
class LayerProfiles:
    """One land map's learned layers. A None layer is unmeasured; an empty layer (a dry map) measures zeros."""
    relief_class: str                    # one of RELIEF_CLASSES
    water: WaterProfile | None = None
    routes: RouteProfile | None = None
    paint: PaintProfile | None = None
    tiers: TierProfile | None = None
    # What the routes serve (the route layer's purpose census); None when measured without a template provider.
    route_purpose: PurposeProfile | None = None
    # Gentle ground closed to vehicles under trees; None when measured without a template provider.
    forest: ForestProfile | None = None
    woodland: WoodlandProfile | None = None


@dataclass(frozen=True)
class FieldTarget:
    median: float
    p25: float
    p75: float


@dataclass(frozen=True)
class FamilyLayerTargets:
    """A pool of maps' layers: the most common relief class and, per layer metric, the median and IQR."""
    relief_class: str
    fields: dict[str, FieldTarget]       # keyed by list_layer_metrics names
    profiles: tuple[LayerProfiles, ...]


@dataclass(frozen=True)
class LayerTargets:
    """What a session's layers are judged against: exactly one of a planet reference map's profiles or a pool."""
    reference: LayerProfiles | None
    pool: FamilyLayerTargets | None
    maps: tuple[str, ...] = ()           # the shipped maps measured: the reference, or the pool's members

    @property
    def relief_class(self) -> str:
        if self.reference is not None:
            return self.reference.relief_class
        assert self.pool is not None, "layer targets need a reference or a pool"
        return self.pool.relief_class


# Each LayerProfiles layer field: its profile type and the prefix of its metric names ("<prefix><field>"), which
# keeps metric names unique across layers.
LAYER_TYPES_AND_METRIC_PREFIXES: dict[str, tuple[type, str]] = {
    "water": (WaterProfile, ""), "routes": (RouteProfile, "route_"), "paint": (PaintProfile, "paint_"),
    "tiers": (TierProfile, "tier_"), "route_purpose": (PurposeProfile, "purpose_"),
    "forest": (ForestProfile, "forest_"), "woodland": (WoodlandProfile, "forest_woodland_")}
# Layers whose table fields (dicts of numbers by kind or tier) pool per entry. The paint layer's carrier-share table
# stays out, so the paint metrics the census and the review read are unchanged.
TABLE_METRIC_LAYERS: tuple[str, ...] = ("route_purpose",)


def count_tiers(heights_world: np.ndarray, region: np.ndarray) -> int:
    """Flat levels of region (tier_profile.find_flat_levels)."""
    return len(tier_profile.find_flat_levels(heights_world, region))


def classify_relief(heights_world: np.ndarray, region: np.ndarray,
                    profile: relief_profile.ReliefProfile | None) -> str:
    """The relief class of heights_world over region (the playable area minus built ground). profile is the region's
    ReliefProfile, None when it has no rough outcrops."""
    if profile is None:
        return RELIEF_CLASS_NONE
    is_featureless: bool = (profile.outcrop_rise_p90_world < NONE_MAX_RISE_WORLD
                            and profile.trend_rms_world < NONE_MAX_TREND_RMS_WORLD)
    if is_featureless:
        return RELIEF_CLASS_NONE
    if count_tiers(heights_world, region) >= tier_profile.MIN_TIER_LEVELS:
        return RELIEF_CLASS_TIER
    if profile.outcrop_rise_p90_world >= MASSIF_MIN_RISE_WORLD:
        return RELIEF_CLASS_MASSIF
    return RELIEF_CLASS_HEAP


def list_layer_metrics(profiles: LayerProfiles) -> dict[str, float]:
    """Every numeric field of the measured layers, named by LAYER_TYPES_AND_METRIC_PREFIXES, and, for
    TABLE_METRIC_LAYERS, every entry of a table field (a dict of numbers, such as PurposeProfile.reach_shares) as
    "<prefix><field>_<key>"; text, flags, tuples, other tables and unmeasured (None) fields stay with their layer."""
    metrics: dict[str, float] = {}
    for layer, (_, prefix) in LAYER_TYPES_AND_METRIC_PREFIXES.items():
        measured: object | None = getattr(profiles, layer)
        if measured is None:
            continue
        for field in fields(measured):
            value: object = getattr(measured, field.name)
            is_table: bool = layer in TABLE_METRIC_LAYERS and isinstance(value, dict)
            entries: dict[str, object] = ({f"{field.name}_{key}": item for key, item in value.items()}
                                          if is_table else {field.name: value})
            metrics.update({prefix + name: float(item) for name, item in entries.items() if _is_number(item)})
    return metrics


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def read_row_layers(row: Mapping[str, Any]) -> LayerProfiles | None:
    """A census row's LayerProfiles, None for space and for rows cached before layers were measured."""
    stored: dict[str, Any] | None = row.get("layers")
    if stored is None:
        return None
    layers: dict[str, object | None] = {
        layer: None if stored.get(layer) is None else profile_type(**{name: _restore_tuples(value)
                                                                      for name, value in stored[layer].items()})
        for layer, (profile_type, _) in LAYER_TYPES_AND_METRIC_PREFIXES.items()}
    return LayerProfiles(stored["relief_class"], **layers)


def _restore_tuples(value: object) -> object:
    """JSON stores a profile's tuple fields as lists; the frozen profiles compare and hash them as tuples."""
    if isinstance(value, list):
        return tuple(_restore_tuples(item) for item in value)
    return value


def pool_family_profiles(profiles: Sequence[LayerProfiles]) -> FamilyLayerTargets:
    """Per layer metric over the maps measuring it, the median and IQR; the relief class is the most common one,
    ties going to the earlier of RELIEF_CLASSES."""
    class_counts: Counter[str] = Counter(profile.relief_class for profile in profiles)
    relief_class: str = DEFAULT_RELIEF_CLASS
    if profiles:
        relief_class = max(RELIEF_CLASSES, key=lambda name: (class_counts[name], -RELIEF_CLASSES.index(name)))
    samples: dict[str, list[float]] = {}
    for profile in profiles:
        for name, value in list_layer_metrics(profile).items():
            samples.setdefault(name, []).append(value)
    targets: dict[str, FieldTarget] = {}
    for name, values in samples.items():
        p25, middle, p75 = (float(value) for value in np.percentile(values, POOL_QUARTILES_PERCENT))
        targets[name] = FieldTarget(middle, p25, p75)
    return FamilyLayerTargets(relief_class, targets, tuple(profiles))


def pool_forest_profile(pool: FamilyLayerTargets) -> ForestProfile:
    """The pool's median forest layer; bands when most measured members band their forest."""
    measured: list[ForestProfile] = [profile.forest for profile in pool.profiles if profile.forest is not None]
    if not measured:
        return NO_FOREST_PROFILE
    prefix: str = LAYER_TYPES_AND_METRIC_PREFIXES["forest"][1]
    medians: dict[str, float] = {field.name: pool.fields[prefix + field.name].median for field in fields(ForestProfile)
                                 if prefix + field.name in pool.fields}
    banded_count: int = sum(profile.has_trail_bands for profile in measured)
    is_mostly_banded: bool = banded_count > len(measured) / 2
    return ForestProfile(**medians, has_trail_bands=is_mostly_banded)


def choose_forest_profile(targets: LayerTargets) -> ForestProfile:
    """The reference's forest layer (none measured reads as no forest), else the pool's (pool_forest_profile)."""
    if targets.reference is not None:
        return targets.reference.forest or NO_FOREST_PROFILE
    assert targets.pool is not None, "layer targets without a reference carry a pool"
    return pool_forest_profile(targets.pool)


def planet_from_map_name(map_path: str) -> str | None:
    match: re.Match[str] | None = CAMPAIGN_LAND_MAP_NAME.fullmatch(Path(map_path.replace("\\", "/")).name)
    return match.group(1).casefold() if match is not None else None


def pool_planet(row: Mapping[str, Any]) -> str:
    # A campaign map's file name names its planet; its planet tag can be blank or misspelled.
    return planet_from_map_name(row["map"]) or row["planet"] or ""


def find_planet_pool_row(rows: Sequence[Mapping[str, Any]], planet: str,
                         side_world: float) -> Mapping[str, Any] | None:
    planet_key: str = planet.strip().casefold()
    matches: list[Mapping[str, Any]] = [row for row in rows if planet_key and pool_planet(row).casefold() == planet_key]
    return min(matches, key=lambda row: (abs(max(row["size_world_units"]) - side_world), row["map"]),
               default=None)


def _find_reference_row(rows: Sequence[Mapping[str, Any]], planet: str, side_world: float,
                        reference_map: str | None, role: str) -> Mapping[str, Any] | None:
    """The named reference_map's row, else the planet's map nearest in size, as compare_to_census picks it."""
    if reference_map is not None:
        wanted: str = reference_map.replace("\\", "/").casefold()
        named: list[Mapping[str, Any]] = [row for row in rows if row["map"].casefold() == wanted
                                          or Path(row["map"]).name.casefold() == wanted]
        if not named:
            raise AgentToolError(f"No shipped land {role} map matches reference_map {reference_map!r}; "
                                 "list_reference_maps names them")
        return named[0]
    return find_planet_pool_row(rows, planet, side_world)


def choose_layer_targets(rows: Sequence[Mapping[str, Any]], planet: str, side_world: float,
                         family: str | None = None, reference_map: str | None = None, *,
                         role: str = ROLE_SKIRMISH) -> tuple[LayerTargets, str]:
    """Targets from a shipped land census pool plus their source label. A named reference_map wins, then a named
    family, then the planet's map, then the planet's family pool, then the whole cohort. A planet without a
    reference never raises; an unknown named reference_map does."""
    measured: list[Mapping[str, Any]] = [row for row in rows if read_row_layers(row) is not None]
    planet_key: str = planet.strip().casefold()
    found: Mapping[str, Any] | None = (
        _find_reference_row(measured, planet_key, side_world, reference_map, role)
        if reference_map is not None or family is None else None)
    if found is not None:
        return (LayerTargets(read_row_layers(found), None, (found["map"],)),
                f"{SOURCE_PLANET_REFERENCE} {found['map']}")
    pool_family: str | None = family or landmarks.family_for_planet(planet_key)
    members: list[Mapping[str, Any]] = [row for row in measured if pool_family is not None
                                        and landmarks.family_for_planet(pool_planet(row)) == pool_family]
    label: str = f"{SOURCE_FAMILY} {pool_family} ({len(members)} maps)"
    if not members:
        members = measured
        cohort: str = SOURCE_COHORT_TEMPLATE.format(role=role)
        label = f"{cohort} ({len(members)} maps)" if members else SOURCE_NONE_TEMPLATE.format(role=role)
    pool: FamilyLayerTargets = pool_family_profiles([read_row_layers(row) for row in members])
    return LayerTargets(None, pool, tuple(row["map"] for row in members)), label


def read_shipped_land_rows(game: headless.Game | None) -> list[Mapping[str, Any]]:
    """The stock census rows of shipped land skirmish maps; none without a game."""
    if game is None:
        return []
    # census imports this module to measure each row's layers, so it is imported where it is used.
    from . import census

    rows: list[census.CensusRow] = census.build_census(game, "stock",
                                                       map_pattern=SHIPPED_LAND_SKIRMISH_PATTERN).rows
    return [row for row in rows if row["kind"] == "land" and row["role"] == ROLE_SKIRMISH and row["source"] == "shipped"]


def read_campaign_pool_rows(game: headless.Game | None) -> list[Mapping[str, Any]]:
    if game is None:
        return []
    # Census uses layer profiles to measure rows, so importing it here avoids a circular import.
    from . import census

    rows: list[census.CensusRow] = census.build_census(game, "stock", map_pattern=SHIPPED_LAND_CAMPAIGN_PATTERN).rows
    shipped_land: list[census.CensusRow] = [row for row in rows if row["kind"] == "land" and row["source"] == "shipped"]
    return [row for row in shipped_land if planet_from_map_name(row["map"]) is not None]


def read_pool_rows(game: headless.Game | None, role: str) -> list[Mapping[str, Any]]:
    if role == ROLE_SKIRMISH:
        return read_shipped_land_rows(game)
    if role == ROLE_CAMPAIGN:
        return read_campaign_pool_rows(game)
    raise ValueError(f"Unsupported land map pool role: {role!r}")


@functools.cache
def _read_attacker_entry_crc() -> int:
    # Placed types store the CRC of their canonical name even when no game catalogue is configured.
    return kernel.import_kernel_module("crc").eaw_crc32(gameplay.ENTRY_NAME)


def read_document_role(document: MapDocument) -> str:
    attacker_entry_crc: int = _read_attacker_entry_crc()
    # The attacker entry marker (gameplay.ENTRY_NAME) identifies a campaign map, which switches every reference pool
    # to campaign maps.
    return ROLE_CAMPAIGN if any(placed.type_crc == attacker_entry_crc for placed in document.objects) else ROLE_SKIRMISH


def read_layer_targets(context: AgentContext, family: str | None = None,
                       reference_map: str | None = None) -> tuple[LayerTargets, str]:
    """The open map's layer targets and source label: "planet reference <map>", "family <name> (n maps)" or the
    cohort; see choose_layer_targets."""
    planet: str = str(map_fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = read_document_role(context.document)
    return choose_layer_targets(read_pool_rows(context.game, role), planet, side_world, family, reference_map, role=role)
