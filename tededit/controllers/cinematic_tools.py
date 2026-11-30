"""Transient cinematic marker gestures (Phase 5 M1; the recorded test results).

Nothing here is document state: a marker drag writes once, at its end,
through the Cinematics or Events controller, and cancelling one discards it.
The overlay state is what every view draws for the cinematic; the controller
computes it and the router replaces ``drag`` while a marker moves.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..overlay_shapes import PointWorld


@dataclass(frozen=True)
class Marker:
    """A pickable cinematic marker: the current camera or target (``row``
    None), a typed Camera/Target key, or the selected Move event's
    destination (``slot`` -1)."""
    kind: str          # "camera", "target", "key" or "event"
    slot: int
    row: int | None
    position: tuple[float, float, float]


@dataclass
class MarkerDrag:
    """Moving one Camera/Target key (I3); ``row`` None adds the key on release
    (Auto Key Frame, I17)."""
    slot: int
    row: int | None
    origin: tuple[float, float, float]
    position: tuple[float, float, float]
    linked: int = -1
    base_z: float = 0.0   # the key's z, moved only by Shift; Preserve Z takes max(base_z, ground)


@dataclass
class DestinationDrag:
    """Moving the selected Move event's destination (I5)."""
    row: int
    origin: tuple[float, float, float]
    position: tuple[float, float, float]


@dataclass(frozen=True)
class CinematicOverlays:
    """What the views draw for the cinematic: the evaluated camera and target,
    the sampled paths (one polyline per continuous run; cuts break them), the
    typed key markers, the selected key, the dragged marker and the selected
    Move event's destination. View state, never document state."""
    camera: "PointWorld | None" = None
    target: "PointWorld | None" = None
    camera_path: "tuple[tuple[PointWorld, ...], ...]" = ()  # tuple of polylines; each a tuple of (x, y, z)
    target_path: "tuple[tuple[PointWorld, ...], ...]" = ()
    keys: "tuple[tuple[int, int, PointWorld], ...]" = ()   # ((slot, row, (x, y, z)), ...)
    selected: tuple[int, int] | None = None         # (slot, row)
    drag: "PointWorld | None" = None                # (x, y, z) of the dragged marker
    event: "PointWorld | None" = None               # (x, y, z) of the selected Move destination
    hover_key: tuple[int, int] | None = None
    hover_marker: "PointWorld | None" = None

    def has_guides(self) -> bool:
        return any((self.camera, self.target, self.camera_path, self.target_path, self.keys, self.drag, self.event))

    def active_key(self) -> tuple[int, int] | None:
        if self.drag is not None or self.hover_marker is not None:
            return None
        return self.hover_key or self.selected
