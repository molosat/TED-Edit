"""The backdrop and planet helper's logic (Phase 8 M9, Decision 7; X9, E11).

Which types are backdrops (the background, non-obstacle space types, read
through `space_props.read`, the one owner of a type's space facts), each
group's default placement, where a bearing and a distance put a backdrop,
its z (`space_props.field_z`, the one Layer_Z_Adjust path) and the camera
the Preview shows it from.

An unknown means don't touch: a type whose In_Background flag is unreadable
is left out and counted, and a position outside the space extent refuses.
Qt-free (P7-D9).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from . import space_props
from .d3d.camera import SPACE_FAR, SPACE_NEAR, EditorCamera

if TYPE_CHECKING:
    from .document import MapDocument

GROUPS = ("planet", "moon", "black hole", "death star", "other")
# OBSERVED (E9, M11): the game's camera at yaw 0 looks from -y toward +y
# (the shipped planets sit toward +y, E11). The dialog says so. In EditorCamera's
# convention (editor_view_basis: the eye is target - d*(sin yaw, cos yaw))
# that is yaw 0, which is also Space_Mode's Yaw_Default; the plan's -90
# came from orbit_eye's convention and would look toward -x.
GAME_SPACE_YAW = 0.0
SPACE_ONLY = "Backdrops and planets are space map objects"


def map_frame(document: MapDocument) -> tuple[tuple[float, float], float, tuple[float, float]]:
    from . import gameplay, kernel
    from .space_guides import centre_of

    if document.kind != "space":
        raise BackdropRefusal(SPACE_ONLY)
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = gameplay._bounds(document)
    extent: tuple[float, float] = tuple(float(value) for value in kernel.space_extent(document.tree))
    return centre_of(bounds, extent), half_extent(bounds, extent), extent


def placement_for(
    document: MapDocument, backdrop: BackdropType, *, bearing: float, distance: float, offset: float,
) -> tuple[float, float, float]:
    centre: tuple[float, float]
    half: float
    extent: tuple[float, float]
    centre, half, extent = map_frame(document)
    return placement(backdrop, centre, half, extent, bearing, distance, offset)


class BackdropRefusal(ValueError):
    """A placement the helper will not stage (the message says why)."""


@dataclass(frozen=True)
class BackdropType:
    name: str
    group: str
    scale_factor: float | None
    layer_z_adjust: float
    decoration: bool | None


@dataclass(frozen=True)
class Defaults:
    bearing: float          # degrees; 0 is +y, 90 is +x
    distance: float         # a fraction of the playable half-extent
    offset: float           # world units below (negative) or above the layer depth


DEFAULTS = {
    "planet": Defaults(0.0, 0.5, -1500.0),
    "moon": Defaults(0.0, 1.2, -1500.0),
    "black hole": Defaults(0.0, 1.2, 0.0),
    "death star": Defaults(0.0, 1.2, -3500.0),
    "other": Defaults(0.0, 0.5, -1500.0),
}
NAME_DEFAULTS = {"MOON_SMALL": Defaults(0.0, 1.2, -3000.0)}


def group_of(name) -> str:
    folded = name.casefold()
    if "_backdrop" in folded:
        return "planet"
    if folded.startswith("moon_"):
        return "moon"
    if folded.startswith("black_hole"):
        return "black hole"
    if folded == "death_star_position":
        return "death star"
    return "other"


def backdrop_types(catalogue) -> tuple[tuple[BackdropType, ...], int]:
    """Every definition that sits in the background and is no space
    obstacle, by group (planet, moon, black hole, death star, other) then
    casefold name; and the number of types left out because their
    In_Background flag is unreadable, or because they sit (or may sit) in
    the background but their space facts are unknown (an empty or
    non-finite Layer_Z_Adjust)."""
    found, unknown = [], 0
    for key in catalogue.definitions:
        attrib = getattr(catalogue.definitions[key], "attrib", None) or {}
        # The definition's own spelling (the catalogue keys it upper case).
        name = next((value for tag, value in attrib.items() if tag.casefold() == "name"), None) or key
        props = space_props.read(catalogue, name)
        if props is None:
            if space_props.in_background(catalogue, name) is not False:
                unknown += 1              # never listed, but the dialog's note counts it
            continue
        if props.obstacle:
            continue
        if props.in_background is None:
            unknown += 1
            continue
        if props.in_background:
            found.append(BackdropType(name, group_of(name), props.scale_factor, props.layer_z_adjust,
                                      props.decoration))
    found.sort(key=lambda t: (GROUPS.index(t.group), t.name.casefold()))
    return tuple(found), unknown


def defaults_for(name) -> Defaults:
    return NAME_DEFAULTS.get(name.upper()) or DEFAULTS[group_of(name)]


def half_extent(bounds, extent) -> float:
    """The smaller half side of the playable rectangle, else of the space extent."""
    if bounds is not None:
        (x0, y0), (x1, y1) = bounds
        return min(abs(float(x1) - float(x0)), abs(float(y1) - float(y0))) / 2
    width, height = extent
    return min(float(width), float(height)) / 2


def position(centre, half, bearing, distance) -> tuple[float, float]:
    """Bearing 0 is +y and 90 is +x (clockwise), at ``distance`` half-extents."""
    d = float(distance) * float(half)
    b = math.radians(float(bearing))
    return float(centre[0]) + d * math.sin(b), float(centre[1]) + d * math.cos(b)


def placement(backdrop, centre, half, extent, bearing, distance, offset) -> tuple[float, float, float]:
    """The binary32 (x, y, z) the file will hold; refuses a position outside
    the space extent (the kernel's own inclusive test)."""
    x, y = position(centre, half, bearing, distance)
    x, y = float(np.float32(x)), float(np.float32(y))
    width, height = extent
    if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > width / 2 or abs(y) > height / 2:
        raise BackdropRefusal(f"The position ({x:.0f}, {y:.0f}) lies outside the map's space extent; "
                              "lower the distance")
    return x, y, space_props.field_z(backdrop.layer_z_adjust, offset)


def preview_camera(centre, table, yaw=GAME_SPACE_YAW) -> EditorCamera:
    """The game's space camera (pitch, fov and distance from the table)
    aimed at the playable centre on the play plane."""
    return EditorCamera((float(centre[0]), float(centre[1]), 0.0), table.pitch, yaw, table.distance,
                        fov_deg=table.fov, near=SPACE_NEAR, far=SPACE_FAR)
