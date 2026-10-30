"""A type's space facts and the layer depth (Phase 8 M9, Decision 2).

The one owner of what the game XML says about a space type (X9, E10, E11):
whether it sits in the background, is a space obstacle, its obstacle
radius, its asteroid flags, its decoration flag and Scale_Factor, read along
its variant chain. `hazard` is the one blocking / damaging / unknown
classifier the arrival lines and the Z spread share. `layer_depth` and
`field_z` are the one path from a type's Layer_Z_Adjust to a space z.

An unknown means don't touch: an unparseable flag or radius reads None and
is never guessed. Qt-free (P7-D9).
"""
from dataclasses import dataclass
import math
import re

import numpy as np

from . import templates

_TRUE = frozenset(("yes", "true", "1"))
_FALSE = frozenset(("no", "false", "0"))
# A plain decimal with an optional exponent: no "1_000", "nan", "inf" or hex.
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class SpaceProps:
    in_background: bool | None
    obstacle: bool
    radius: float | None
    impassable: bool | None
    field: bool | None
    decoration: bool | None
    scale_factor: float | None
    layer_z_adjust: float
    # A Space_Obstacle_Radius tag that is present but unusable (not a
    # plain finite number of at least 0): unknown, unlike a missing tag.
    radius_unreadable: bool = False


def _flag(text):
    """True for yes/true/1, False for no/false/0 (casefold, stripped),
    None for anything else (unknown)."""
    value = (text or "").strip().casefold()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return None


def _number(text, *, minimum=None):
    """A plain decimal number (at least ``minimum``), else None."""
    text = (text or "").strip()
    if not _NUMBER.fullmatch(text):
        return None
    value = float(text)
    if not math.isfinite(value) or (minimum is not None and value < minimum):
        return None
    return value


def in_background(catalogue, name) -> bool | None:
    """The type's In_Background flag alone (False when unset, None when
    unreadable or the type is unknown): for a type whose other facts are
    unknown (``read`` gives None)."""
    synth, chain = templates._type_chain(catalogue, name)
    if chain is None:
        return None
    node = synth._nearest(chain, "IN_BACKGROUND")
    return False if node is None else _flag(node.text)


def read(catalogue, name) -> SpaceProps | None:
    """The space facts of ``name`` along its variant chain; None when the
    type is not in the catalogue."""
    synth, chain = templates._type_chain(catalogue, name)
    if chain is None:
        return None

    def text(tag):
        node = synth._nearest(chain, tag)
        return None if node is None else (node.text or "")

    def flag(tag):
        value = text(tag)
        return False if value is None else _flag(value)

    behaviours = set()
    for tag in ("BEHAVIOR", "SPACEBEHAVIOR"):
        value = text(tag)
        if value is not None:
            behaviours.update(synth._tokens(value))
    radius, scale = text("SPACE_OBSTACLE_RADIUS"), text("SCALE_FACTOR")
    # None for a non-finite value: a Layer_Z_Adjust the catalogue cannot
    # give, so the type's facts are unknown (never guessed).
    depth = templates.layer_z_adjust(catalogue, name)
    if depth is None:
        return None
    radius_value = None if radius is None else _number(radius, minimum=0.)
    return SpaceProps(
        in_background=flag("IN_BACKGROUND"),
        obstacle="SPACE_OBSTACLE" in behaviours,
        radius=radius_value,
        impassable=flag("IS_IMPASSABLE_ASTEROID"),
        field=flag("IS_ASTEROID_FIELD"),
        decoration=flag("IS_DECORATION"),
        scale_factor=None if scale is None else _number(scale),
        layer_z_adjust=float(depth),
        radius_unreadable=radius is not None and radius_value is None,
    )


def hazard(props) -> str | None:
    """"blocking" (impassable by XML), "damaging" (an asteroid field),
    "unknown" (an unparseable flag, or an unreadable radius on a type
    whose flags are not both False), or None (no props, no radius tag, a
    radius of 0, a nebula or anything else)."""
    if props is None:
        return None
    if props.radius_unreadable:
        return None if props.impassable is False and props.field is False else "unknown"
    if props.radius is None or props.radius <= 0:
        return None
    if props.impassable is None or props.field is None:
        return "unknown"
    if props.impassable:
        return "blocking"
    if props.field:
        return "damaging"
    return None


def layer_depth(document, type_crc) -> float | None:
    """The type's Layer_Z_Adjust through the document's cached reader
    (built on `templates.layer_z_adjust`); None when it cannot be given."""
    return document.layer_z_adjust(type_crc)


def field_z(depth, offset) -> float:
    """A space z: the layer depth plus an offset, as the file stores it (binary32)."""
    return float(np.float32(depth + offset))
