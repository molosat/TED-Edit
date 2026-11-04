"""Reinforcement zones (in-game session 2, E4 and E12): the drop ring round
each reinforcement point on land and the no-arrival circle round each
station and merchant dock on space. Qt-free.

The radius is each type's own game XML, read along its variant chain: on
land ``Reinforcement_Enabling_Radius`` (250 on every shipped reinforcement
point), on space ``Reinforcement_Prevention_Radius`` (2000 on the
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
from dataclasses import dataclass
import math

DROP, NO_ARRIVAL = "drop", "no-arrival"
TAGS = {"land": "REINFORCEMENT_ENABLING_RADIUS", "space": "REINFORCEMENT_PREVENTION_RADIUS"}
MARKER_TAG = "MARKER_FOR_SPECIFIC_OBJECT_TYPE"
# The ring colours (2D "#rrggbb"; the 3D views use the same RGB): the game's
# green drop rings and a magenta apart from the arrival lines' red.
COLOURS = {DROP: "#40e060", NO_ARRIVAL: "#e050e0"}
NOTE = ("Land: each reinforcement point's drop ring, its type's Reinforcement_Enabling_Radius (250 in the shipped "
        "XML; a drop landed about 245 from an owned point, OBSERVED E4). Space: each station's and merchant dock's "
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
    kind: str          # DROP or NO_ARRIVAL


@dataclass(frozen=True, eq=False)
class ZoneOverlay:
    """What the views draw; equal by identity, like ArrivalOverlay."""
    zones: tuple


def _value(synth, chain, tag):
    """A positive plain decimal (``space_props._number``'s XML number rule:
    no "1_000", "nan", "inf" or hex), else None."""
    from .space_props import _number
    node = synth._nearest(chain, tag)
    value = None if node is None else _number(node.text, minimum=0)
    return value if value is not None and value > 0 else None


def radius(xml, name, map_kind):
    """The zone radius of type ``name`` on a ``map_kind`` map, or None: its
    own tag, else the first type its Marker_For_Specific_Object_Type list
    names that has one."""
    from . import templates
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


def zones(document, types):
    """Every object's zone (hidden ones too), in object order, from a
    gameplay.TypeTable (each type read once)."""
    kind = NO_ARRIVAL if getattr(document, "kind", "land") == "space" else DROP
    found = []
    for obj in document.objects:
        value = types.zone_radius(obj.type_crc)
        if value is None:
            continue
        x, y = float(obj.position[0]), float(obj.position[1])
        if math.isfinite(x) and math.isfinite(y):
            found.append(Zone(int(obj.objectid), types.lookup(obj.type_crc)[0], x, y, value, kind))
    return tuple(found)


def overlay(document, types):
    """The ZoneOverlay of ``document``, None without a zone."""
    found = zones(document, types)
    return ZoneOverlay(found) if found else None
