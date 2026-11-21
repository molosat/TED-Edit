"""Which crossing a planet gets: place_bridge places a bridge prop only where the map planet's own stock land maps place
that bridge type (the census layout points of every role, since Dathomir's one bridge stands on a campaign map), and
otherwise grades a natural crossing. Also reads the planet reference's ground and rock carrier textures a land bridge
is painted with. Read-only and cached per game; it grades nothing (tools_terrain does)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from tededit import fields, shaping

from . import census, layer_profiles
from .registry import AgentContext

BRIDGE_NAME_PART = "BRIDGE"


@dataclass(frozen=True)
class PlanetCrossingEvidence:
    """What the map planet's own maps say about crossings: the bridge types they place (None when no stock land map
    names the planet, which is no evidence either way) and its reference's ground and rock carrier textures (None
    without a measured reference paint layer)."""
    planet: str
    bridge_types: frozenset[str] | None
    ground_texture: str | None
    rock_texture: str | None


@dataclass(frozen=True)
class CrossingChoice:
    """place_bridge's decision: the bridge type to place (None: a natural crossing) and the requested type it refused
    because the planet's maps never place it (None when nothing was refused)."""
    bridge_type: str | None
    off_planet_type: str | None


# Keyed by game data identity, planet and map side: the reference's carriers depend on the nearest-size map.
_EVIDENCE_CACHE: dict[tuple[int, str, float], PlanetCrossingEvidence] = {}


def list_planet_bridge_types(rows: Sequence[Mapping[str, Any]], planet: str) -> frozenset[str] | None:
    """The BRIDGE-named types placed on the stock land maps whose planet is ``planet``, upper case; None when no land
    row names the planet."""
    planet_key: str = planet.strip().casefold()
    planet_rows: list[Mapping[str, Any]] = [row for row in rows if row["kind"] == "land"
                                            and (row["planet"] or "").strip().casefold() == planet_key]
    if not planet_rows:
        return None
    return frozenset(point["type"].upper() for row in planet_rows for point in row.get("layout_points", [])
                     if BRIDGE_NAME_PART in point["type"].upper())


def choose_crossing(requested_type: str | None, planet_bridge_types: frozenset[str] | None,
                    walkable_spans_world: dict[str, float]) -> CrossingChoice:
    """Rule 1 of the crossing note: a crossing uses a bridge prop only if the planet's own maps place
    that type. With no evidence for the planet a requested type stands; with no type the widest walkable type the
    planet places is chosen, else the crossing is natural. ``walkable_spans_world`` maps upper-case type names to deck
    spans."""
    if planet_bridge_types is None:
        return CrossingChoice(requested_type, None)
    if requested_type is not None:
        if requested_type.upper() in planet_bridge_types:
            return CrossingChoice(requested_type, None)
        return CrossingChoice(None, requested_type)
    own_spans_world: dict[str, float] = {name: span_world for name, span_world in walkable_spans_world.items()
                                         if name in planet_bridge_types}
    if not own_spans_world:
        return CrossingChoice(None, None)
    return CrossingChoice(max(own_spans_world, key=own_spans_world.__getitem__), None)


def read_planet_crossing_evidence(context: AgentContext) -> PlanetCrossingEvidence:
    """The open map planet's crossing evidence, cached; place_bridge's prepare reads it before its undo step opens,
    since a cold census or reference read constructs documents, which a step refuses."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "").strip()
    if context.game is None or not planet:
        return PlanetCrossingEvidence(planet, None, None, None)
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    key: tuple[int, str, float] = (id(context.game.data), planet.casefold(), side_world)
    if key not in _EVIDENCE_CACHE:
        rows: list[census.CensusRow] = census.build_census(context.game, "stock").rows
        ground_texture: str | None
        rock_texture: str | None
        ground_texture, rock_texture = _read_reference_carriers(context)
        _EVIDENCE_CACHE[key] = PlanetCrossingEvidence(planet, list_planet_bridge_types(rows, planet), ground_texture,
                                                      rock_texture)
    return _EVIDENCE_CACHE[key]


def prepare_planet_crossing_evidence(context: AgentContext, arguments: dict[str, object]) -> None:
    """place_bridge's prepare: fills the evidence cache outside the undo step."""
    if context.document.kind == "land":
        read_planet_crossing_evidence(context)


def _read_reference_carriers(context: AgentContext) -> tuple[str | None, str | None]:
    """The planet reference's base ground texture and its widest rock-carrier texture; (None, None) when the targets
    come from a pool rather than the planet's own map, or it has no measured paint layer."""
    targets: layer_profiles.LayerTargets
    targets, _source = layer_profiles.read_layer_targets(context)
    if targets.reference is None or targets.reference.paint is None:
        return None, None
    paint: layer_profiles.PaintProfile = targets.reference.paint
    rock_textures: set[str] = census.list_rock_carrier_textures(paint)
    rock_shares: list[tuple[float, str]] = [(share, texture) for texture, share in paint.slot_shares
                                            if texture in rock_textures]
    return paint.base_slot, max(rock_shares)[1] if rock_shares else None
