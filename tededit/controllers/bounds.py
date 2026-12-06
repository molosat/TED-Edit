"""Playable-bounds edge handles (Phase 8 X6): with "Drag playable bounds" on,
the Select tool's Select mode drags an edge of the playable rectangle in 2D
or 3D; the release writes one "Playable bounds" entry, and objects outside
the bounds are ringed.

A drag edits only a draft computed from the committed rectangle; the
release commits it through ``MapDocument.set_playable_bounds``. Turning the
mode off, a tool or mode change, Esc, focus loss, a map replacement and any
edit (an Undo) cancel the drag without a write. The corner fields are read
at idle (``prepare``) so a press reads no field; they are read again only
after a settings change that idle has not caught up with."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Signal

from .. import bounds_edit, kernel
from .base import ToolController
from .schema import Applicability, Command, Setting, StateSource

if TYPE_CHECKING:
    from ..overlay_shapes import PointXY, WorldBounds
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument
    from .schema import GestureEntry

TOOLTIP = ("In the Select tool, drag an edge of the playable bounds in 2D or 3D (one undo entry per drag); "
           "objects outside the bounds are ringed while this is on")
NO_MAP = "Open a map"
NOT_EDITABLE = "Settings editing is unavailable on this map"
OUTSIDE = "The playable bounds lie outside the map (fix them in the map's settings)"


@dataclass(frozen=True)
class BoundsOverlay:
    """What the views draw for the handles: the committed rectangle, the
    draft of an open drag, the hovered edge and the outside objects' world
    positions (from the draft while dragging)."""
    rect: "WorldBounds"
    draft: "WorldBounds | None"
    hover_edge: str | None
    outside: "tuple[PointXY, ...]"
    drag_edge: str | None = None


def _bounds_editable(controller: BoundsController) -> Applicability:
    reason = controller.refusal()
    return Applicability.when(not reason, reason)


class BoundsController(ToolController):
    id = "bounds"
    title = "Playable bounds"
    attribute = "bounds"
    rail = None
    overlay_changed = Signal()
    gesture_cancelled = Signal()

    SETTINGS = (
        Setting("handles", bool, False, "Drag playable bounds", "Playable bounds", 0,
                state_source=StateSource.SESSION, applicability=_bounds_editable, tooltip=TOOLTIP),
    )
    COMMANDS = (
        Command("bounds.toggle", "Drag playable bounds", "toggle", availability=_bounds_editable,
                tooltip=TOOLTIP),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.hover_edge = None
        self.edge = None          # the dragged edge while a drag is open
        self.draft = None
        self._corners = None       # (key, (old_min, old_max)) read at idle
        self._frame = (None, "")    # (frame, why not) read with the corners
        self._positions = None    # (objects tuple, (n, 2) array)
        self._outside = None      # (objects tuple, rect, outside tuple)
        self._overlay = None
        self._committing = False

    def attached(self) -> None:
        self.changed.connect(self._setting_changed)
        self.session.document_edited.connect(self._edited)
        self.session.document_replaced.connect(self._replaced)
        self.hub.session_controller.changed.connect(self._session_changed)
        self.hub.objects.changed.connect(self._objects_changed)

    # -- state ---------------------------------------------------------------

    def _key(self, doc: MapDocument) -> tuple[MapDocument, object, object]:
        revision = doc.settings_revision
        return doc, revision[0], revision[1]

    def _same_key(self, a: tuple[MapDocument, object, object] | None,
                  b: tuple[MapDocument, object, object] | None) -> bool:
        return a is not None and b is not None and len(a) == len(b) and all(x is y for x, y in zip(a, b))

    def corners(self, *, read: bool = True,
                ) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None] | None:
        """(old_min, old_max) of the corner fields (each None in an unknown
        form), or None without a map. The idle read is reused while the
        settings are unchanged; a stale one is read again only if ``read``."""
        doc = self.session.map_document
        if doc is None:
            return None
        key = self._key(doc)
        if self._corners is not None and self._same_key(self._corners[0], key):
            return self._corners[1]
        if not read:
            return None
        try:
            values = doc.playable_corners()
        except Exception:
            values = (None, None)
        try:
            self._frame = (doc.bounds_frame(), "")
        except Exception as exc:
            self._frame = (None, kernel.error_message(exc))
        self._corners = (key, values)
        return values

    def frame(self) -> WorldBounds | None:
        """((x lo, y lo), (x hi, y hi)) the handles work in, read with the
        corners; None when the map's frame is unreadable."""
        return self._frame[0] if self.corners() is not None else None

    def prepare(self) -> None:
        """Read the corner fields and the object positions at idle, so a
        press, a move or a release reads neither."""
        doc = self.session.map_document
        if doc is None:
            return
        self.corners()
        self._object_positions(doc)
        self.request_refresh()
        self._push()

    def _schedule_prepare(self) -> None:
        from ..ui.timers import call_later
        call_later(0, self, self.prepare)

    def refusal(self) -> str:
        doc = self.session.map_document
        if doc is None:
            return NO_MAP
        if not doc.settings_editable:
            return NOT_EDITABLE
        corners = self.corners()
        frame, why = self._frame
        if corners is not None and frame is None:
            return why                  # the outer extent or the grid unreadable: never unlimited
        if corners is None or corners[0] is None or corners[1] is None:
            return doc.BOUNDS_FORM
        (x0, y0), (x1, y1) = bounds_edit.rect_of(*corners)
        if x0 >= x1 or y0 >= y1:
            return doc.BOUNDS_FORM      # an inverted or zero-span rectangle: an unknown, not touched
        if not bounds_edit.within(((x0, y0), (x1, y1)), frame):
            return OUTSIDE
        return ""

    def active(self) -> bool:
        return bool(self.get("handles")) and not self.refusal()

    def rect(self) -> WorldBounds | None:
        """The committed rectangle, or None when it cannot be dragged."""
        corners = self.corners()
        if corners is None or corners[0] is None or corners[1] is None:
            return None
        return bounds_edit.rect_of(*corners)

    def dragging(self) -> bool:
        return self.edge is not None

    def _limits(self, doc: MapDocument) -> tuple[tuple[float, float, float, float], float]:
        """(x lo, x hi, y lo, y hi) from the frame read with the corners
        (the handles are unavailable without one), and the snap."""
        (x0, y0), (x1, y1) = self.frame()
        return (x0, x1, y0, y1), bounds_edit.SPACE_SNAP if doc.kind == "space" else bounds_edit.LAND_SNAP

    # -- triggers ------------------------------------------------------------

    def _setting_changed(self, name: str) -> None:
        if name != "handles":
            return
        if self.get("handles"):
            self._schedule_prepare()
        else:
            self.cancel()
            self.hover_edge = None
        self._push()

    def _session_changed(self, name: str) -> None:
        if name == "tool":
            self.cancel()
            self.set_hover(None)

    def _objects_changed(self, name: str) -> None:
        if name == "mode":
            self.cancel()
            self.set_hover(None)

    def _edited(self, kind: str, document) -> None:
        if kind != "map" or getattr(document, "saving", False):
            return
        if not self._committing:
            self.cancel()       # an Undo, or any edit mid-drag: the committed rectangle may have moved
        change = getattr(document, "change", None)
        if change is None or change.full or change.settings_changed:
            if self.get("handles"):
                self._schedule_prepare()
        if change is None or change.full or change.objects:
            self._outside = None
        self._push()

    def _replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind != "map":
            return
        self.cancel()
        self.hover_edge = None
        self._corners = self._positions = self._outside = None
        if self.get("handles"):
            self._schedule_prepare()
        self._push()
        self.request_refresh()

    def close_transients(self) -> None:
        super().close_transients()
        self.cancel()

    # -- commands and gestures -------------------------------------------------

    def toggle(self):
        return self.set("handles", not self.get("handles"))

    def gesture_available(self, entry: GestureEntry) -> bool:
        if entry.operation_id == "bounds.edge":
            return self.hover_edge is not None and self.active()
        return True

    def set_hover(self, edge: str | None) -> None:
        if edge != self.hover_edge:
            self.hover_edge = edge
            self._push()

    def begin(self, edge: str, origin: tuple[float, float] | None = None) -> bool:
        """Start dragging ``edge``. With ``origin`` (the press's world x, y)
        the edge moves by the pointer's travel from it, so a release where
        the press was writes nothing; without it the edge follows the
        pointer's position."""
        if edge not in bounds_edit.EDGES or not self.active() or self.rect() is None:
            return False
        self.edge = edge
        self.draft = self.rect()
        self._origin = None if origin is None else (float(origin[0]), float(origin[1]))
        self._push()
        return True

    def drag(self, x: float, y: float) -> bool:
        doc = self.session.map_document
        rect = self.rect()
        if self.edge is None or doc is None or rect is None:
            return False
        origin = getattr(self, "_origin", None)
        if origin is not None:
            dx, dy = float(x) - origin[0], float(y) - origin[1]
            if (dx if self.edge in ("left", "right") else dy) == 0:
                self.draft = rect            # no travel along the edge's axis: unchanged
                self._push()
                return True
            value = bounds_edit.edge_value(rect, self.edge)
            x, y = (value + dx, y) if self.edge in ("left", "right") else (x, value + dy)
        limits, snap = self._limits(doc)
        self.draft = bounds_edit.drag_rect(rect, self.edge, x, y, limits=limits, snap=snap)
        self._push()
        return True

    def end(self) -> bool:
        """Commit the draft: one "Playable bounds" entry; False with no entry
        when it equals the committed rectangle or the write is refused."""
        edge, draft = self.edge, self.draft
        self.edge = self.draft = None
        doc = self.session.map_document
        rect = self.rect()
        if edge is None or draft is None or doc is None or rect is None or draft == rect:
            self._push()
            return False
        self._committing = True
        try:
            changed = doc.set_playable_bounds(draft)
        except Exception as exc:
            self.report("warning", f"Playable bounds: {kernel.error_message(exc)}")
            changed = False
        finally:
            self._committing = False
            self._push()
        if changed:
            self.report("info", f"Playable bounds: {edge} edge at {bounds_edit.edge_value(draft, edge):g}")
            self.hub.notify_actions()
        return changed

    def cancel(self) -> bool:
        """Drop an open drag without a write."""
        if self.edge is None:
            return False
        self.edge = self.draft = None
        self._push()
        self.gesture_cancelled.emit()
        return True

    # -- overlay -------------------------------------------------------------

    def _object_positions(self, doc: MapDocument) -> np.ndarray:
        objects = doc.objects
        cached = self._positions
        if cached is None or cached[0] is not objects:
            array = np.array([o.position[:2] for o in objects], dtype=np.float64).reshape(-1, 2)
            cached = self._positions = (objects, array)
        return cached[1]

    def outside_positions(self, rect: WorldBounds | None) -> tuple[PointXY, ...]:
        """World (x, y) of every object outside ``rect`` (hidden ones too,
        P8-D11), at most OUTSIDE_LIMIT."""
        doc = self.session.map_document
        if doc is None or rect is None:
            return ()
        cached = self._outside
        if cached is not None and cached[0] is doc.objects and cached[1] == rect:
            return cached[2]
        positions = self._object_positions(doc)
        found = positions[bounds_edit.outside(positions, rect)][:bounds_edit.OUTSIDE_LIMIT]
        result = tuple((float(x), float(y)) for x, y in found.tolist())
        self._outside = (doc.objects, rect, result)
        return result

    def overlay(self) -> BoundsOverlay | None:
        """The handles' BoundsOverlay, None while the mode is off and no drag
        is open."""
        if not (self.get("handles") or self.edge is not None):
            return None
        rect = self.rect() if self.session.map_document is not None and not self.refusal() else None
        if rect is None:
            return None
        shown = self.draft if self.draft is not None else rect
        return BoundsOverlay(rect, self.draft, self.hover_edge, self.outside_positions(shown), self.edge)

    def _push(self) -> None:
        overlay = self.overlay()
        if overlay != self._overlay:
            self._overlay = overlay
            self.overlay_changed.emit()

    def current_overlay(self) -> BoundsOverlay | None:
        return self._overlay
