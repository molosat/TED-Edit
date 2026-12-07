"""Validate GC land map briefs and resolve campaign defaults for preview and build.
Resolution reads the shipped census without creating or editing a map.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import PureWindowsPath
from statistics import median
from typing import Any, cast

import numpy as np

from tededit import headless, kernel
from tededit.agent.authoring import landmarks
from tededit.gameplay import REINFORCEMENT_PREFIX

from .layer_profiles import ROLE_CAMPAIGN, pool_planet, read_pool_rows
from .registry import AgentContext, AgentToolError, _validate
from .results import ToolResult

BRIEF_SCHEMA_VERSION = 1
MAP_TYPES = ("gc_land",)
FEATURE_KINDS = ("canyon", "river", "lake")
FEATURE_PLACES = ("centre", "north", "south", "east", "west", "between_entry_and_base", "off_centre", "anywhere")
SIZE_NAMES = ("small", "medium", "large")
LAYER_NAMES = ("frame", "relief", "rim", "water", "paint", "gameplay", "routes", "dressing", "look")
SIZE_PERCENTILES: dict[str, int] = dict(zip(SIZE_NAMES, (25, 50, 75), strict=True))
WORLD_UNITS_PER_PATCH = kernel.LAND_PATCH_CELLS * kernel.TERRAIN_CELL_WORLD_UNITS
DEFAULT_SIZE = "medium"
DEFAULT_WHERE = "anywhere"
DEFAULT_SEED = 0

# Extend gameplay counts here using type prefixes from census.measure_layout_points.
GAMEPLAY_LAYOUT_PREFIXES: dict[str, str] = {
    "reinforcement_points": REINFORCEMENT_PREFIX.casefold(),
    "building_slots": "in base special structure position",
    "garrisons": "garrison position",
    "bunkers": "garrison_bunker_capturable",
    "build_pads": "skirmish_build_pad",
    "defender_positions": "defending forces position",
}

BRIEF_INPUT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "schema_version": {"type": "integer", "enum": [BRIEF_SCHEMA_VERSION]},
        "map_type": {"enum": list(MAP_TYPES)},
        "planet": {"description": "Planet name. Supply a planet or an environment family."},
        "family": {"enum": [*landmarks.FAMILIES, None]},
        "size": {"description": f"A positive side in patches or one of {', '.join(SIZE_NAMES)}. Defaults to medium."},
        "features": {"type": "array", "items": {
            "type": "object",
            "properties": {"kind": {"enum": list(FEATURE_KINDS)}, "where": {"enum": list(FEATURE_PLACES)}},
            "required": ["kind"],
            "additionalProperties": False,
        }},
        "gameplay": {"type": "object", "properties": {
            key: {"type": "integer", "minimum": 0} for key in GAMEPLAY_LAYOUT_PREFIXES
        }},
        "style_map": {"description": "Shipped style map path. Defaults to a seeded pick from the pool."},
        "seed": {"type": "integer", "description": f"Map seed. Defaults to {DEFAULT_SEED}."},
        "layer_seeds": {"type": "object", "properties": {layer: {"type": "integer"} for layer in LAYER_NAMES}},
        "name": {"description": "Name of the new map."},
    },
    "required": ["map_type"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Feature:
    kind: str
    where: str = DEFAULT_WHERE


@dataclass(frozen=True)
class MapBrief:
    schema_version: int
    map_type: str
    planet: str | None
    family: str | None
    size: str | int | None
    features: tuple[Feature, ...]
    gameplay: Mapping[str, int]
    style_map: str | None
    seed: int
    layer_seeds: Mapping[str, int]
    name: str | None


@dataclass(frozen=True)
class ResolvedBrief:
    brief: MapBrief
    pool_label: str
    pool_maps: tuple[str, ...]
    style_map: str
    family: str | None
    planet_tag: str
    side_patches: int
    map_name: str
    layer_seeds: Mapping[str, int]
    gameplay: Mapping[str, int]
    notes: tuple[str, ...]


def _read_optional_text(document: Mapping[str, object], field: str) -> str | None:
    value: object = document.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AgentToolError(f"brief.{field} must be a non-empty string")
    return value.strip()


def parse_brief(document: Mapping[str, object]) -> MapBrief:
    _validate(dict(document), BRIEF_INPUT_SCHEMA, "brief")
    planet: str | None = _read_optional_text(document, "planet")
    family: str | None = cast(str | None, document.get("family"))
    if planet is None and family is None:
        raise AgentToolError(f"brief needs a planet or a family ({', '.join(landmarks.FAMILIES)})")
    size: object = document.get("size")
    is_patch_count: bool = type(size) is int and size > 0
    if size is not None and not (is_patch_count or size in SIZE_NAMES):
        raise AgentToolError(f"brief.size must be a positive integer in patches or one of {', '.join(SIZE_NAMES)}")

    gameplay: dict[str, int] = cast(dict[str, int], document.get("gameplay", {}))
    layer_seeds: dict[str, int] = cast(dict[str, int], document.get("layer_seeds", {}))
    for field, supplied, allowed in (
        ("gameplay", gameplay, tuple(GAMEPLAY_LAYOUT_PREFIXES)), ("layer_seeds", layer_seeds, LAYER_NAMES),
    ):
        unknown: str | None = next((key for key in supplied if key not in allowed), None)
        if unknown is not None:
            raise AgentToolError(f"brief.{field}.{unknown} is unsupported. Allowed keys are {', '.join(allowed)}.")

    features: list[dict[str, str]] = cast(list[dict[str, str]], document.get("features", []))
    return MapBrief(
        schema_version=cast(int, document.get("schema_version", BRIEF_SCHEMA_VERSION)),
        map_type=cast(str, document["map_type"]),
        planet=planet,
        family=family,
        size=cast(str | int | None, size),
        features=tuple(Feature(feature["kind"], feature.get("where", DEFAULT_WHERE)) for feature in features),
        gameplay=dict(gameplay),
        style_map=_read_optional_text(document, "style_map"),
        seed=cast(int, document.get("seed", DEFAULT_SEED)),
        layer_seeds=dict(layer_seeds),
        name=_read_optional_text(document, "name"),
    )


def brief_to_document(brief: MapBrief) -> dict[str, object]:
    return {
        "schema_version": brief.schema_version,
        "map_type": brief.map_type,
        "planet": brief.planet,
        "family": brief.family,
        "size": brief.size,
        "features": [{"kind": feature.kind, "where": feature.where} for feature in brief.features],
        "gameplay": dict(sorted(brief.gameplay.items())),
        "style_map": brief.style_map,
        "seed": brief.seed,
        "layer_seeds": dict(sorted(brief.layer_seeds.items())),
        "name": brief.name,
    }


def derive_seed(brief_seed: int, layer: str, attempt: int) -> int:
    return zlib.crc32(f"{brief_seed}:{layer}:{attempt}".encode())


def resolve_brief(game: headless.Game, brief: MapBrief) -> ResolvedBrief:
    from .tools_water import read_pond_profiles  # tools_water loads map_brief through tools_reference.

    campaign_rows: list[Mapping[str, Any]] = read_pool_rows(game, ROLE_CAMPAIGN)
    if not campaign_rows:
        raise AgentToolError("No shipped campaign maps are available to resolve the brief")

    planet_key: str = brief.planet.casefold() if brief.planet else ""
    family: str | None = brief.family or landmarks.family_for_planet(brief.planet)
    pool: list[Mapping[str, Any]] = [
        row for row in campaign_rows if planet_key and pool_planet(row).casefold() == planet_key
    ]
    uses_planet_pool: bool = bool(pool)
    pool_label: str = f"{brief.planet} campaign"
    if not pool:
        pool = [row for row in campaign_rows if family and landmarks.family_for_planet(pool_planet(row)) == family]
        pool_label = f"{family} family" if pool else "full campaign"
        pool = pool or campaign_rows
    pool_maps: tuple[str, ...] = tuple(sorted(row["map"] for row in pool))
    map_count: str = "map" if len(pool_maps) == 1 else "maps"
    pool_description: str = f"the {pool_label} pool of {len(pool_maps)} {map_count}"
    if brief.planet and not uses_planet_pool:
        pool_note: str = f"{brief.planet} has no campaign map of its own, so the brief uses {pool_description}."
    elif not brief.planet and pool_label == "full campaign":
        pool_note = f"The {family} family has no campaign maps, so the brief uses {pool_description}."
    else:
        pool_note = f"The brief uses {pool_description}."

    style_map_choice: str = brief.style_map or pool_maps[derive_seed(brief.seed, "style", 0) % len(pool_maps)]
    style_key: str = style_map_choice.casefold()
    style_row: Mapping[str, Any] | None = next((row for row in campaign_rows if row["map"].casefold() == style_key), None)
    if style_row is None:
        style_row = next((row for row in campaign_rows if PureWindowsPath(row["map"]).name.casefold() == style_key), None)
    if style_row is None:
        pool_file_names: str = ", ".join(PureWindowsPath(path).name for path in pool_maps)
        raise AgentToolError(f"brief.style_map {style_map_choice!r} matches no shipped campaign map. "
                             f"Pool maps are {pool_file_names}.")
    planet_tag: str = brief.planet or pool_planet(style_row)
    if not planet_tag:
        raise AgentToolError("brief.style_map must identify a campaign planet when brief.planet is omitted")

    side_patches: int
    if isinstance(brief.size, int):
        side_patches = brief.size
    else:
        sides_world: list[float] = [max(row["size_world_units"]) for row in pool]
        percentile: int = SIZE_PERCENTILES[brief.size or DEFAULT_SIZE]
        side_patches = round(float(np.percentile(sides_world, percentile)) / WORLD_UNITS_PER_PATCH)

    gameplay: dict[str, int] = dict(brief.gameplay)
    for key, type_prefix in GAMEPLAY_LAYOUT_PREFIXES.items():
        if key not in gameplay:
            counts: list[int] = [
                sum(point["type"].startswith(type_prefix) for point in row["layout_points"]) for row in pool
            ]
            gameplay[key] = round(median(counts))
    name_source: str = brief.family or planet_tag
    notes: tuple[str, ...] = (pool_note,)
    requests_lake: bool = any(feature.kind == "lake" for feature in brief.features)
    needs_campaign_ponds: bool = requests_lake and not read_pond_profiles([style_row, *pool])
    if needs_campaign_ponds and read_pond_profiles(campaign_rows):
        notes += ("The lake uses campaign pond maps outside the brief pool.",)
    return ResolvedBrief(
        brief=brief,
        pool_label=pool_label,
        pool_maps=pool_maps,
        style_map=style_row["map"],
        family=family,
        planet_tag=planet_tag,
        side_patches=side_patches,
        map_name=brief.name or f"{name_source.title()} {brief.seed}",
        layer_seeds={layer: brief.layer_seeds.get(layer, derive_seed(brief.seed, layer, 0)) for layer in LAYER_NAMES},
        gameplay=gameplay,
        notes=notes,
    )


def preview_brief(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    brief: MapBrief = parse_brief(cast(Mapping[str, object], arguments["brief"]))
    if context.game is None:
        raise AgentToolError("Previewing a map brief needs a configured game folder")
    resolved: ResolvedBrief = resolve_brief(context.game, brief)
    filled_brief: MapBrief = replace(
        brief, family=resolved.family, size=resolved.side_patches,
        gameplay=resolved.gameplay, style_map=resolved.style_map, layer_seeds=resolved.layer_seeds,
        name=resolved.map_name,
    )
    family_description: str = f" ({resolved.family})" if resolved.family else ""
    summary: str = (
        f"{resolved.map_name} is a Galactic Conquest land map for {resolved.planet_tag}{family_description}, "
        f"{resolved.side_patches} patches per side, styled after {PureWindowsPath(resolved.style_map).name}."
    )
    features: str = ", ".join(f"{feature.kind} {feature.where.replace('_', ' ')}" for feature in brief.features)
    if features:
        summary += f" It includes {features}."
    counts: str = ", ".join(f"{count} {key.replace('_', ' ')}" for key, count in resolved.gameplay.items())
    seeds: str = ", ".join(f"{layer} {seed}" for layer, seed in resolved.layer_seeds.items())
    summary += (f" The build places one attacker entry and {counts}."
                f" The map seed is {brief.seed}, with layer seeds {seeds}.")
    return ToolResult(f"{summary} {' '.join(resolved.notes)}", {
        "brief": brief_to_document(filled_brief),
        "pool_label": resolved.pool_label,
        "pool_maps": list(resolved.pool_maps),
        "planet_tag": resolved.planet_tag,
        "notes": list(resolved.notes),
    })
