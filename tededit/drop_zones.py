"""Reinforcement zones (in-game session 2, E4 and E12): the drop and capture
circles round reinforcement points on land and the no-arrival circle round each
station and merchant dock on space. Qt-free.

The radius is each type's own game XML, read along its variant chain: on
land ``Reinforcement_Enabling_Radius`` and ``Capture_Point_Radius`` (250 and 100
on every shipped reinforcement point), on space ``Reinforcement_Prevention_Radius`` (2000 on the
starbases, 800 on ``Skirmish_Merchant_Dock``, 1000 on
``Skirmish_Hutt_Asteroid_Base``, others on asteroid bases and the
gravity-well station). A marker type the game replaces
(``Marker_For_Specific_Object_Type``: ``Team_NN_Space_Station``,
``Team_NN_Reinforcement_Point_Plus2_Cap``) takes the first listed type that
has the radius. A type with no readable radius has no zone: it is never
guessed.

In game: a unit dragged from the reinforcement palette landed about 245
from an owned point (OBSERVED, E4, FoC land; only a Rebel player dropped);
space arrival was refused within about 1750 to 1850 of an enemy
``Team_01_Space_Station`` marker and 745 to 815 of a merchant dock
(OBSERVED, E12, one FoC space skirmish), and within about 1000 to 1300 of
a Neutral ``Skirmish_Hutt_Asteroid_Base`` (OBSERVED approximately, session
3, FoC space). The game draws only the rings of the player's own points and
refuses arrival near enemy stations and these neutral structures (session
2 saw no refusal round the player's own base); this layer draws every zone,
whoever owns it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .document import MapDocument
    from .gameplay import TypeTable
    from .templates import XmlCatalogue

DROP, NO_ARRIVAL = "drop", "no-arrival"
CAPTURE = "capture"
CAPTURE_TAG = "CAPTURE_POINT_RADIUS"
TAGS = {"land": "REINFORCEMENT_ENABLING_RADIUS", "space": "REINFORCEMENT_PREVENTION_RADIUS"}
MARKER_TAG = "MARKER_FOR_SPECIFIC_OBJECT_TYPE"
# The ring colours (2D "#rrggbb"; the 3D views use the same RGB): the game's
# green drop rings and a magenta apart from the arrival lines' red.
COLOURS = {DROP: "#40e060", NO_ARRIVAL: "#e050e0"}
COLOURS[CAPTURE] = COLOURS[DROP]
NOTE = ("Land: each reinforcement point's drop ring, its type's Reinforcement_Enabling_Radius (250 in the shipped "
        "XML; a drop landed about 245 from an owned point, OBSERVED E4), and its dashed capture circle, "
        "Capture_Point_Radius (100 in the shipped XML). Space: each station's and merchant dock's "
        "no-arrival circle, its type's Reinforcement_Prevention_Radius (2000 and 800 in the shipped XML; arrival "
        "was refused inside them, OBSERVED E12 on one FoC space skirmish; a Hutt asteroid base's 1000 roughly, "
        "about 1000 to 1300, OBSERVED in session 3; other types THEORY). The game shows only its own points' "
        "rings and refuses arrival near enemy stations and neutral structures, not round its own base (session "
        "2); every zone is drawn here")


@dataclass(frozen=True)
class Zone:
    objectid: int
    name: str
    x: float
    y: float
    radius: float
    kind: str          # DROP, CAPTURE or NO_ARRIVAL


@dataclass(frozen=True, eq=False)
class ZoneOverlay:
    """What the views draw; equal by identity, like ArrivalOverlay."""
    zones: tuple[Zone, ...]


def _value(synth, chain, tag):
    """A positive plain decimal (``space_props._number``'s XML number rule:
    no "1_000", "nan", "inf" or hex), else None."""
    from .space_props import _number
    node = synth._nearest(chain, tag)
    value = None if node is None else _number(node.text, minimum=0)
    return value if value is not None and value > 0 else None


def radius(xml: XmlCatalogue, name: str, map_kind: str, tag: str | None = None) -> float | None:
    """The zone radius of type ``name`` on a ``map_kind`` map, or None: its
    own tag, else the first type its Marker_For_Specific_Object_Type list
    names that has one."""
    from . import templates
    if tag is None:
        tag = TAGS["space" if map_kind == "space" else "land"]
    synth, chain = templates._type_chain(xml, name)
    if chain is None:
        return None
    value = _value(synth, chain, tag)
    if value is not None:
        return value
    node = synth._nearest(chain, MARKER_TAG)
    for target in (node.text or "").replace(",", " ").split() if node is not None else ():
        synth, target_chain = templates._type_chain(xml, target)
        if target_chain is not None:
            value = _value(synth, target_chain, tag)
            if value is not None:
                return value
    return None


def zones(document: MapDocument, types: TypeTable) -> tuple[Zone, ...]:
    """Every object's zone (hidden ones too), in object order, from a
    gameplay.TypeTable (each type read once)."""
    kind: str = NO_ARRIVAL if document.kind == "space" else DROP
    found: list[Zone] = []
    for map_object in document.objects:
        value: float | None = types.zone_radius(map_object.type_crc)
        capture_radius: float | None = types.capture_radius(map_object.type_crc) if kind == DROP else None
        # A zero or missing drop radius draws no drop ring, but the capture circle still applies.
        has_drop_ring: bool = value is not None and value > 0
        if not has_drop_ring and capture_radius is None:
            continue
        x_world, y_world = float(map_object.position[0]), float(map_object.position[1])
        if not (math.isfinite(x_world) and math.isfinite(y_world)):
            continue
        object_id: int = int(map_object.objectid)
        name: str = types.lookup(map_object.type_crc)[0]
        if has_drop_ring:
            found.append(Zone(object_id, name, x_world, y_world, value, kind))
        if capture_radius is not None:
            found.append(Zone(object_id, name, x_world, y_world, capture_radius, CAPTURE))
    return tuple(found)


def overlay(document, types):
    """The ZoneOverlay of ``document``, None without a zone."""
    found = zones(document, types)
    return ZoneOverlay(found) if found else None
