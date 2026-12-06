"""The tactical camera preview (Phase 8 M11, Decision 7; X11, E8, E9).

One controller owns the preview's lifecycle: entering, leaving and every
end; the tactical state (target, yaw, zoom) and the camera it poses through
``hub.camera.set_pose``; the cached footprint and openings. The preview is
view state: it reads the map and never writes it, its stored camera or any
setting.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal

from .. import camera_math, tactical
from .base import ToolController
from .schema import Applicability, Command

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..d3d.camera import EditorCamera
    from ..document import MapDocument
    from ..replay import ReplayDocument
    from ..tactical import Footprint, TacticalState, TacticalTable

OPEN_MAP = "Open a map to preview the tactical camera"
NO_STARTS = "This map has no starts"
GONE = "That start is no longer on the map"
ENDED = "Tactical preview ended"
FOREIGN = "the camera was moved by another command"
RENDERER_SWITCH = "renderer switch"
_REPORTED_KEEP = 64   # failure keys remembered so one failure reports once


def _ready(controller: TacticalController) -> Applicability:
    return Applicability.when(controller.map_document is not None, "Open a map")


def _inside(footprint: Footprint | None) -> str:
    """The status clause for the share inside the bounds: the share when it
    is known; "no playable bounds" only when the map stores none; else the
    view footprint is unavailable, with its reason."""
    if footprint is not None and footprint.inside is not None:
        return f"{footprint.inside:.0%} of the view inside the playable bounds"
    if footprint is not None and footprint.polygon and footprint.reason == tactical.NO_BOUNDS:
        return "no playable bounds"
    reason = footprint.reason if footprint is not None and footprint.reason else "not computed"
    return f"no view footprint ({reason})"


class TacticalController(ToolController):
    id = attribute = "tactical"
    title = "Tactical preview"
    rail = None

    state_changed = Signal()       # on, off, an opening
    footprint_changed = Signal()

    DEFAULT_SIZE = (800, 600)

    COMMANDS = (
        Command("tactical.preview", "Tactical preview", "toggle", target_document="none",
                availability=_ready,
                tooltip="Preview the game's tactical camera (view only)"),
        Command("tactical.next_opening", "Next opening camera", "next_opening", target_document="none",
                availability=_ready,
                tooltip="Show the next start's opening camera in the tactical preview"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._active = False
        self._state = None       # TacticalState while active
        self._saved = None       # the pose held before entering
        self._posed = None       # the camera last posed
        self._opening = None     # the shown opening's key; None once navigated away
        self._last_opening = None    # the last shown opening's key: Next continues from it
        self._table = None       # (game_data, kind, TacticalTable)
        self._openings = None    # (key, openings)
        self._shown = None       # (key, Footprint)
        self._reported = []      # [(reason, document, table, size)] said while on

    def attached(self) -> None:
        self.session.document_edited.connect(self._edited)
        self.session.document_replaced.connect(self._replaced)
        cinematics = getattr(self.hub, "cinematics", None)
        if cinematics is not None:
            cinematics.changed.connect(self._cinematics_changed)

    # --- Reads ---

    def active(self) -> bool:
        return self._active

    def table(self) -> TacticalTable:
        game_data = getattr(self.host, "game_data", None)
        doc = self.map_document
        kind = getattr(doc, "kind", None)
        cached = self._table
        if cached is None or cached[0] is not game_data or cached[1] != kind:
            cached = self._table = (game_data, kind, tactical.table(game_data, kind == "space"))
        return cached[2]

    def _factions(self) -> tuple[str, str, str] | None:
        """The loaded catalogue's faction list (None without one): the
        openings judge spawn markers' owners by its Neutral (E2 a)."""
        objects = getattr(self.hub, "objects", None)
        xml = getattr(getattr(objects, "provider", None), "xml", None)
        factions = getattr(xml, "factions", None)
        return None if factions is None else tuple(factions)

    def openings(self) -> tuple:
        doc = self.map_document
        if doc is None:
            return ()
        factions = self._factions()
        key = (weakref.ref(doc), doc.revision, factions)
        if self._openings is None or self._openings[0] != key:
            self._openings = (key, tactical.openings(doc, factions))
        return self._openings[1]

    def footprint(self) -> Footprint | None:
        if not self._active:
            return None
        self._refresh_footprint()
        return self._shown[1] if self._shown is not None else None

    def opening(self) -> str | None:
        """The shown opening's key, or None (off, or not at an opening)."""
        return self._opening if self._active else None

    def camera(self) -> EditorCamera | None:
        return replace(self._posed) if self._posed is not None else None

    def owns(self, pose: EditorCamera) -> bool:
        """Whether ``pose`` is the camera this preview posed while on. A
        tactical (Hor+) pose is applied only then: no retained pose
        re-applies one after an end (CameraController.set_pose)."""
        return self._active and camera_math.same_pose(pose, self._posed)

    def _size(self) -> tuple[int, int]:
        widget = None
        view_host = getattr(self.host, "view_host", None)
        if view_host is not None:
            widget = view_host.widget_3d()
        size = getattr(widget, "view_size", None) if widget is not None else None
        if callable(size):
            return tuple(int(v) for v in size())
        return self.DEFAULT_SIZE

    # --- Entering and openings ---

    def set_preview(self, on: bool) -> bool:
        if not on:
            return self.end(True)
        if self._active:
            return True
        if not self._enter(None):
            return False
        self._report_pose()
        return True

    def _report_pose(self) -> None:
        """The entry and re-pose status; a fallback table says so and why."""
        table = self.table()
        zoom = self._state.zoom
        self.report("info", f"Tactical preview: {table.kind.capitalize()} camera at distance "
                            f"{tactical.distance_at(table, zoom):.0f}, pitch {tactical.pitch_at(table, zoom):.0f}; "
                            f"{_inside(self.footprint())}" + tactical.built_in_note(table))

    def _enter(self, state: TacticalState | None, opening: str | None = None) -> bool:
        """Enter at ``state`` (the opening ``opening``'s), or at the current
        pose's target, yaw and zoom 1. state_changed carries the opening's
        key: the menu syncs from it."""
        if self.map_document is None:
            self.report("warning", OPEN_MAP)
            return False
        camera = self.hub.camera
        if not camera.navigable():
            return False
        camera.leaving()          # ends a Game camera hold or latch
        view_host = getattr(self.host, "view_host", None)
        if view_host is not None:
            from ..ui.view_host import WORKSPACE_3D
            # The 3D view first: its lazy document setup resets the camera,
            # which would end a preview already posed as a foreign move.
            view_host.show_workspace(WORKSPACE_3D)
        self._saved = camera.current()
        target = self._saved.target
        self._state = state if state is not None else tactical.TacticalState(
            float(target[0]), float(target[1]), float(self._saved.yaw_deg), 1.0)
        self._opening = self._last_opening = opening
        self._active = True
        self._pose()
        self.state_changed.emit()
        return True

    def toggle(self) -> bool:
        return self.set_preview(not self._active)

    def next_opening(self) -> bool:
        if self.map_document is None:
            self.report("warning", OPEN_MAP)
            return False
        found = self.openings()
        if not found:
            self.report("warning", NO_STARTS)
            return False
        keys = [opening.key for opening in found]
        last = self._last_opening
        index = keys.index(last) + 1 if self._active and last in keys else 0
        return self.show_opening(keys[index % len(keys)])

    def show_opening(self, key: str) -> bool:
        if self.map_document is None:
            self.report("warning", OPEN_MAP)
            return False
        opening = next((item for item in self.openings() if item.key == key), None)
        if opening is None:
            self.report("warning", GONE)
            return False
        if not self._active:
            # One pose, one footprint and one status: the opening's, never the old target's.
            if not self._enter(opening.state, key):
                return False
        else:
            self._state = opening.state
            self._opening = self._last_opening = key
            self._pose()
            self.state_changed.emit()
        table = self.table()
        zoom = self._state.zoom
        self.report("info", f"Opening camera, {opening.label}: distance {tactical.distance_at(table, zoom):.0f}, "
                            f"pitch {tactical.pitch_at(table, zoom):.0f}, yaw 0 ({opening.confidence}); "
                            f"{_inside(self.footprint())}" + tactical.built_in_note(table))
        return True

    # --- Posing and the footprint ---

    def _pose(self) -> None:
        camera = tactical.tactical_camera(self._state, self.table(), self.map_document)
        self._posed = camera
        self.hub.camera.set_pose(camera)
        self._refresh_footprint()

    def _refresh_footprint(self) -> None:
        """The one footprint owner: computed when its key (exactly its inputs)
        changes, a failure shown as no polygon. A failure reports once per
        (reason, document, table, size), not per state: every navigation
        step near a horizon would warn again (the EaW land spline starts at
        pitch 17). Ending the preview forgets what was said."""
        doc = self.map_document
        if not self._active or self._state is None or doc is None:
            return
        table = self.table()
        key = (weakref.ref(doc), doc.revision, self._state, table, self._size())
        if self._shown is not None and self._shown[0] == key:
            return
        result = tactical.view_footprint(self._state, table, doc, key[4])
        self._shown = (key, result)
        self.footprint_changed.emit()
        if not result.polygon and result.reason:
            said = (result.reason, key[0], table, key[4])
            if said not in self._reported:
                self._reported.append(said)
                del self._reported[:-_REPORTED_KEEP]
                self.report("warning", f"Tactical preview: no view footprint ({result.reason})")

    # --- Navigation (the camera lock keeps what the game allows) ---

    def _move(self, state: TacticalState) -> bool:
        if not self._active or state == self._state:
            return False
        self._state = state
        self._pose()
        if self._opening is not None:
            self._opening = None        # navigated away: the menu no longer checks it
            self.state_changed.emit()
        return True

    def zoom(self, notches: float) -> bool:
        if not self._active:
            return False
        step = self.table().wheel_step
        zoom = min(max(self._state.zoom - notches * step, 0.), 1.)
        return self._move(replace(self._state, zoom=zoom))

    def pan(self, dx: float, dy: float, width: int) -> bool:
        if not self._active:
            return False
        moved = camera_math.pan(self._posed, dx, dy, width)
        return self._move(replace(self._state, x=float(moved.target[0]), y=float(moved.target[1])))

    def orbit(self, dx: float, dy: float) -> bool:
        if not self._active:
            return False
        moved = camera_math.orbit(self._posed, dx, dy)
        return self._move(replace(self._state, yaw_deg=float(moved.yaw_deg)))

    def arrow(self, names: str | tuple[str, ...], ctrl: bool, elapsed: float) -> bool:
        """One hold tick of the arrows ``names`` (one name or several held
        together): their steps compose into one move, so the camera is
        posed and the footprint recomputed once per tick."""
        if not self._active:
            return False
        moved = self._posed
        for name in ((names,) if isinstance(names, str) else names):
            moved = camera_math.arrow(moved, name, ctrl, elapsed)
        if ctrl:
            return self._move(replace(self._state, yaw_deg=float(moved.yaw_deg)))
        return self._move(replace(self._state, x=float(moved.target[0]), y=float(moved.target[1])))

    def centre_on(self, x: float, y: float) -> bool:
        if not self._active or not (math.isfinite(x) and math.isfinite(y)):
            return False
        self._move(replace(self._state, x=float(x), y=float(y)))
        return True

    # --- Ends ---

    def end(self, restore: bool = True, reason: str = "") -> bool:
        if not self._active:
            return False
        saved = self._saved
        # Cleared before the restore: set_pose calls camera_moved, a no-op now.
        self._active = False
        self._posed = self._opening = self._last_opening = self._state = self._saved = None
        self._shown = None
        self._reported = []
        self.footprint_changed.emit()
        self.state_changed.emit()
        if restore and saved is not None:
            self.hub.camera.set_pose(saved)
        self.report("info", ENDED + (f" ({reason})" if reason else ""))
        return True

    def escape(self) -> bool:
        return self.end() if self._active else False

    def close_transients(self) -> None:
        super().close_transients()
        self.end(True, "interface switch")

    def configure(self, document) -> None:
        self.end(False, "map switch")
        self._forget()
        super().configure(document)

    def _replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self.end(False, "map switch")
            self._forget()

    def _forget(self) -> None:
        self._openings = None
        self._reported = []

    def game_changed(self) -> None:
        self._table = None
        gameplay = getattr(self.hub, "gameplay", None)
        if gameplay is not None:
            gameplay.inputs_changed()      # Check map's C12 read the old table: shown findings go stale
        if self._active:
            self._pose()
            self._report_pose()         # the re-pose says its table (a fallback and why)

    def viewport_changed(self) -> None:
        self._refresh_footprint()

    def _edited(self, kind: str, document) -> None:
        if kind == "map" and self._active and document is self.map_document:
            self._pose()

    def _cinematics_changed(self, name: str) -> None:
        cinematics = getattr(self.hub, "cinematics", None)
        if name == "look_through" and cinematics is not None and cinematics.get("look_through"):
            self.end(True, "cinematic look-through")

    def camera_moved(self, pose: EditorCamera) -> None:
        """CameraController.set_pose and _adopt call this before applying a
        pose: another command's move ends the preview and keeps its pose."""
        if self._active and not camera_math.same_pose(pose, self._posed):
            self.end(False, FOREIGN)
