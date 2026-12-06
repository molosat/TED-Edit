"""Analysis overlays (Phase 8 P8-D6): layers that are off by default, computed
in the background and drawn in 2D and 3D. M2 adds the slope heat map (X2),
M3 the footprints (X3), M6 the Openness (chokes) and Symmetry differences
layers (X6), M8 the checkpoint differences (X8, shown while
``hub.checkpoints.diff_target`` is set).

The computation runs on the host's ``run_background`` from copies of the
planes taken on the GUI thread. A result is kept only when it is the latest
request, for the session's current map, while the layer is on; anything
else is dropped, so a view never shows one map's overlay on another. Edits
recompute once, DEBOUNCE_MS after the last one, and never while a stroke is
open (its closing change triggers the recompute).

The footprints read each type's obstacle dims only from the host's cache
(``cached_footprints``), which starts resolving the missing types on a
worker and calls ``footprints_arrived`` when they land: the GUI thread never
resolves a footprint. A selection change rebuilds only the highlight."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QTimer, Signal

from .. import kernel, lint
from .base import ToolController
from .requests import Request as _Request

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..footprints import FootprintMap
    from ..gameplay import TypeTable
    from ..openness import OpennessMap
    from ..replay import ReplayDocument
    from ..symmetry_check import SymmetryReport
    from PySide6.QtCore import SignalInstance
    from PySide6.QtGui import QImage

DEBOUNCE_MS = 300
SLOPE_PLANES = frozenset({"heights", "passability"})
FOOTPRINT_PLANES = frozenset({"heights"})     # the 3D mesh sits on the terrain
OPENNESS_PLANES = frozenset({"heights", "passability"})
SYMMETRY_PLANES = frozenset({"heights", "layers"})
SYMMETRY_SETTINGS = ("symmetry_tolerance", "symmetry_height_tolerance")
CATALOGUE_TINTS = ("openness", "symmetry")     # the tints that read the game catalogue


class _Tint:
    """One background tint layer's state (X6): the serial of the latest
    request, the debounce timer, the result shown and its 2D image, and
    whether the next delivery reports its summary."""

    def __init__(self, owner: OverlayController, key: str, label: str, debounced: Callable[..., Any]) -> None:
        self.key, self.label = key, label
        self.serial = 0
        self.result = self.image = None
        self.identity = None       # (game generation, type table) the latest request read
        self.shown = None          # the inputs the displayed result was computed for
        self.unknown = ""          # the reason last reported for unreadable inputs
        self.announce = False
        self.timer = QTimer(owner)
        self.timer.setSingleShot(True)
        self.timer.setInterval(DEBOUNCE_MS)
        self.timer.timeout.connect(debounced)


class OverlayController(ToolController):
    id = "overlays"
    title = "Overlays"
    attribute = "overlays"
    slope_changed = Signal()
    footprints_changed = Signal()
    footprint_selection_changed = Signal()
    openness_changed = Signal()
    symmetry_changed = Signal()
    checkpoint_changed = Signal()

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._serial = 0
        self._slope = None
        self._image = None
        self._announce = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self._debounced)
        self._footprint_serial = 0
        self._footprints = self._footprint_image = None
        self._footprint_selection = ()
        self._footprint_announce = False
        self._footprint_timer = QTimer(self)
        self._footprint_timer.setSingleShot(True)
        self._footprint_timer.setInterval(DEBOUNCE_MS)
        self._footprint_timer.timeout.connect(self._footprints_debounced)
        self._tints = {"openness": _Tint(self, "openness", "Openness", self._openness_debounced),
                       "symmetry": _Tint(self, "symmetry", "Symmetry differences", self._symmetry_debounced),
                       "checkpoint": _Tint(self, "checkpoint", "Checkpoint differences",
                                           self._checkpoint_debounced)}
        self._requests = {}        # layer -> its latest _Request (the host holds the delivery weakly)
        # The checkpoint diff's freshness: its inputs are
        # (target, document revision), and the document's own notifications,
        # every stamp of a stroke and saves included, are what moves them.
        self._watched_map = None
        self._map_listener = self._map_notified

    def attached(self) -> None:
        self.hub.view.changed.connect(self._view_changed)
        self.hub.session_controller.changed.connect(self._session_changed)
        self.hub.gameplay.changed.connect(self._gameplay_changed)
        self.session.document_replaced.connect(self._replaced)
        self.session.document_edited.connect(self._edited)
        self.session.selection_changed.connect(self._selection_changed)
        self.hub.checkpoints.diff_changed.connect(self._checkpoint_target_changed)
        self._watch_map(self.session.map_document)

    # -- state ---------------------------------------------------------------

    def slope(self):
        return self._slope

    def slope_image(self):
        return self._image

    def slope_visible(self) -> bool:
        doc = self.session.map_document
        return (bool(self.hub.view.get("slope_visible")) and doc is not None and doc.kind == "land"
                and doc.heights is not None)

    def clear_slope(self) -> None:
        """Drop the shown result and any computation in flight."""
        self._serial += 1
        self._timer.stop()
        had = self._slope is not None or self._image is not None
        self._slope = self._image = None
        if had:
            self.slope_changed.emit()

    # -- triggers ------------------------------------------------------------

    def _view_changed(self, name: str) -> None:
        if name in ("openness_visible", "symmetry_visible"):
            key = name[:-len("_visible")]
            if self.hub.view.get(name):
                self._tints[key].announce = True
                self._request(key)
            else:
                self._clear(key)
            return
        if name == "openness_class":
            if self.openness_visible():
                self.request_openness()
            return
        if name == "footprints_visible":
            if self.hub.view.get("footprints_visible"):
                self._footprint_announce = True
                self.request_footprints()
            else:
                self.clear_footprints()
            return
        if name != "slope_visible":
            return
        if self.hub.view.get("slope_visible"):
            self._announce = True
            self.request_slope()
        else:
            self.clear_slope()

    def _replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind != "map":
            return
        self._watch_map(self.session.map_document)
        self.clear_slope()
        if self.slope_visible():
            self.request_slope()
        self.clear_footprints()
        if self.footprints_visible():
            self.request_footprints()
        for key in self._tints:
            self._clear(key)
            if self._visible(key):
                self._request(key)

    def _edited(self, kind: str, document) -> None:
        if kind != "map":
            return
        self._footprints_edited(document)
        self._tints_edited(document)
        if not self.slope_visible():
            return
        change = getattr(document, "change", None)
        if change is not None and not (change.full or change.planes & SLOPE_PLANES):
            return
        self._serial += 1       # a computation in flight read the planes before this edit
        if change is not None and change.stroke_active:
            return              # the stroke's closing change schedules the recompute
        self._timer.start()

    def _debounced(self) -> None:
        doc = self.session.map_document
        if doc is not None and doc.history.stroke is not None:
            self._timer.start()      # a stroke is open: wait for its end
            return
        if self.slope_visible():
            self.request_slope()

    # -- compute -------------------------------------------------------------

    def request_slope(self):
        """Start a computation for the current map (on the host's background
        pool, or at once without a host); False when there is nothing to do."""
        if not self.slope_visible():
            return False
        doc = self.session.map_document
        self._timer.stop()
        self._serial += 1
        serial = self._serial
        heights = doc.heights.copy()
        passability = None if doc.passability is None else doc.passability.copy()

        def operation():
            from .. import slope_map
            try:
                result = slope_map.compute(heights, passability)
                return result, _image(result.rgba)
            except Exception as exc:      # delivered as a failure with its reason
                return exc
        return self._launch("slope", _Request(self._slope_delivered, serial, doc), operation)

    def _launch(self, name: str, request: _Request, operation: Callable[..., Any]) -> bool:
        """Run ``operation`` for ``request`` on the host's background pool
        (at once without a host); its result or failure reaches the layer's
        handler with the request's identity."""
        self._requests[name] = request
        runner = getattr(self.host, "run_background", None)
        if callable(runner):
            runner(name, operation, request.deliver)
        else:
            try:
                result = operation()
            except Exception as exc:
                result = exc
            request.deliver(result)
        return True

    def _slope_delivered(self, result, request) -> bool:
        document = request.document
        if request.serial != self._serial or document is not self.session.map_document or not self.slope_visible():
            return False
        if document.history.stroke is not None:
            # A stroke opened after the request: its stamps never reach the
            # controllers, so the planes this read may already be stale.
            # Drop it; the debounce waits for the stroke's end to recompute.
            self._serial += 1
            self._timer.start()
            return False
        if isinstance(result, Exception):
            self.report("error", f"Slope heat map failed: {kernel.error_message(result)}")
            return False
        self._slope, self._image = result
        self.slope_changed.emit()
        if self._announce:
            self._announce = False
            self.report("info", self._slope.summary)
        return True


    # -- footprints (X3) -----------------------------------------------------

    def footprints(self) -> FootprintMap | None:
        return self._footprints

    def footprint_image(self) -> QImage | None:
        return self._footprint_image

    def footprint_selection(self) -> tuple:
        """The selected objects' footprint cell centres in world units (at
        most footprints.SELECTION_CELLS); empty while the layer is off."""
        return self._footprint_selection

    def footprints_visible(self) -> bool:
        doc = self.session.map_document
        return bool(self.hub.view.get("footprints_visible")) and doc is not None and doc.kind == "land"

    def clear_footprints(self) -> None:
        """Drop the shown footprints, their highlight and any computation in flight."""
        self._footprint_serial += 1
        self._footprint_timer.stop()
        had = self._footprints is not None or self._footprint_image is not None
        self._footprints = self._footprint_image = None
        if had:
            self.footprints_changed.emit()
        self._set_footprint_selection(())

    def footprints_arrived(self) -> None:
        """The host resolved more types' footprints: recompute when shown
        (the footprints and Openness, whose obstacles they are)."""
        if self.footprints_visible():
            self.request_footprints()
        if self.openness_visible():
            self.request_openness()

    def _footprints_edited(self, document) -> None:
        if not self.footprints_visible():
            return
        change = getattr(document, "change", None)
        if change is not None and not (change.full or change.objects or change.planes & FOOTPRINT_PLANES):
            return
        self._footprint_serial += 1   # a computation in flight read the objects before this edit
        if change is not None and change.stroke_active:
            return                    # the stroke's closing change schedules the recompute
        self._footprint_timer.start()

    def _footprints_debounced(self) -> None:
        doc = self.session.map_document
        if doc is not None and doc.history.stroke is not None:
            self._footprint_timer.start()     # a stroke or drag is open: wait for its end
            return
        if self.footprints_visible():
            self.request_footprints()

    def _selection_changed(self, *_) -> None:
        if self._footprints is not None:
            self._set_footprint_selection(self._selection_cells(self._footprints))

    def _selection_cells(self, shown: FootprintMap) -> tuple:
        cells = shown.cells_of(tuple(self.session.selection))
        return tuple((float(x) * 20.0, float(y) * 20.0) for x, y in cells.tolist())

    def _set_footprint_selection(self, cells: tuple) -> None:
        if cells != self._footprint_selection:
            self._footprint_selection = cells
            self.footprint_selection_changed.emit()

    def _footprint_dims(self, types: set) -> tuple[dict, int]:
        """(dims, missing count): the host's cache only, or the document's
        lookup without a host."""
        cached = getattr(self.host, "cached_footprints", None)
        if callable(cached):
            return cached(types)
        doc = self.session.map_document
        return {t: doc.footprint_state(t) for t in types}, 0

    def request_footprints(self) -> bool:
        """Start a computation for the current map (on the host's background
        pool, or at once without a host); False when there is nothing to do."""
        if not self.footprints_visible():
            return False
        doc = self.session.map_document
        self._footprint_timer.stop()
        self._footprint_serial += 1
        serial = self._footprint_serial
        rows = [(o.objectid, o.type_crc, float(o.position[0]), float(o.position[1]), float(o.rotation[2]), o.owner)
                for o in doc.objects]
        dims, _missing = self._footprint_dims({row[1] for row in rows})
        identity = self._game_identity()     # the obstacle dims are the game catalogue's
        shape = (doc.height, doc.width) if doc.heights is None else doc.heights.shape

        def operation() -> tuple[FootprintMap, QImage]:
            from .. import footprints
            try:
                result = footprints.compute(rows, dims, shape)
                return result, _image(result.rgba)
            except Exception as exc:      # delivered as a failure with its reason
                return exc
        return self._launch("footprints", _Request(self._footprints_delivered, serial, doc, identity), operation)

    def _footprints_delivered(self, result: RuntimeError | tuple[FootprintMap, QImage], request: _Request) -> bool:
        document = request.document
        if (request.serial != self._footprint_serial or document is not self.session.map_document
                or not self.footprints_visible() or request.inputs != self._game_identity()):
            return False
        if document.history.stroke is not None:
            # A stroke or drag opened after the request: its edits never
            # reach the controllers until it ends, so the objects this read
            # may already be stale. Drop it; the debounce waits for its end.
            self._footprint_serial += 1
            self._footprint_timer.start()
            return False
        if isinstance(result, Exception):
            self.report("error", f"Footprints failed: {kernel.error_message(result)}")
            return False
        self._footprints, self._footprint_image = result
        self.footprints_changed.emit()
        self._set_footprint_selection(self._selection_cells(self._footprints))
        if self._footprint_announce:
            self._footprint_announce = False
            self.report("info", self._footprints.summary)
        return True


    # -- Openness and Symmetry differences (X6) -------------------------------

    def openness(self) -> OpennessMap | None:
        return self._tints["openness"].result

    def openness_image(self) -> QImage | None:
        return self._tints["openness"].image

    def symmetry(self) -> SymmetryReport | None:
        return self._tints["symmetry"].result

    def symmetry_image(self) -> QImage | None:
        return self._tints["symmetry"].image

    def openness_visible(self) -> bool:
        doc = self.session.map_document
        return (bool(self.hub.view.get("openness_visible")) and doc is not None and doc.kind == "land"
                and doc.heights is not None and doc.passability is not None)

    def symmetry_visible(self) -> bool:
        doc = self.session.map_document
        return (bool(self.hub.view.get("symmetry_visible")) and doc is not None and doc.kind == "land"
                and doc.heights is not None and self.hub.session_controller.mirror_mode() != "Off")

    def _visible(self, key: str) -> bool:
        return {"openness": self.openness_visible, "symmetry": self.symmetry_visible,
                "checkpoint": self.checkpoint_visible}[key]()

    def _request(self, key: str) -> bool:
        return {"openness": self.request_openness, "symmetry": self.request_symmetry,
                "checkpoint": self.request_checkpoint}[key]()

    def _clear(self, key: str) -> None:
        """Drop the shown result and any computation in flight."""
        tint = self._tints[key]
        tint.serial += 1
        tint.timer.stop()
        had = tint.result is not None or tint.image is not None
        tint.result = tint.image = tint.shown = None
        if had:
            self._tint_signal(key).emit()

    def _tint_failed(self, key: str, exc: RuntimeError) -> bool:
        """The latest request's replacement failed: a map
        edit keeps the shown result until its replacement arrives, so a
        failed replacement clears it (2D and 3D) rather than leave a tint
        older than the map, and says why."""
        tint = self._tints[key]
        had = tint.result is not None or tint.image is not None
        tint.result = tint.image = tint.shown = None
        if had:
            self._tint_signal(key).emit()
        self.report("error", f"{tint.label} failed: {kernel.error_message(exc)}")
        return False

    def _tint_signal(self, key: str) -> SignalInstance:
        return {"openness": self.openness_changed, "symmetry": self.symmetry_changed,
                "checkpoint": self.checkpoint_changed}[key]

    def _session_changed(self, name: str) -> None:
        if name != "mirror":
            return
        if self.symmetry_visible():
            self.request_symmetry()
        else:
            self._clear("symmetry")

    def _gameplay_changed(self, name: str) -> None:
        if name in SYMMETRY_SETTINGS and self.symmetry_visible():
            self.request_symmetry()

    def _tints_edited(self, document) -> None:
        change = getattr(document, "change", None)
        # The checkpoint diff is not here: _map_notified sees every change.
        for key, planes in (("openness", OPENNESS_PLANES), ("symmetry", SYMMETRY_PLANES)):
            if not self._visible(key):
                continue
            if change is not None and not (change.full or change.objects or change.planes & planes
                                           or (key == "openness" and change.settings_changed)):
                continue
            tint = self._tints[key]
            tint.serial += 1      # a computation in flight read the map before this edit
            if change is not None and change.stroke_active:
                continue          # the stroke's closing change schedules the recompute
            tint.timer.start()

    def _openness_debounced(self) -> None:
        self._tint_debounced("openness")

    def _symmetry_debounced(self) -> None:
        self._tint_debounced("symmetry")

    def _tint_debounced(self, key: str) -> None:
        doc = self.session.map_document
        if doc is not None and doc.history.stroke is not None:
            self._tints[key].timer.start()     # a stroke or drag is open: wait for its end
            return
        if self._visible(key):
            self._request(key)

    def _checkpoint_debounced(self) -> None:
        self._tint_debounced("checkpoint")

    def _start(self, key: str, serial: int, document: MapDocument, inputs: tuple[float | str | TypeTable, ...],
               operation: Callable[..., Any]) -> bool:
        delivered = {"openness": self._openness_delivered, "symmetry": self._symmetry_delivered,
                     "checkpoint": self._checkpoint_delivered}[key]
        return self._launch(key, _Request(delivered, serial, document, inputs), operation)

    def tint_unknown(self, key: str) -> str:
        """Why the ``key`` layer's result would be unknown on this map (""
        when its inputs read): an unreadable frame or object list (C11's guard) and,
        for Openness while it is on, unreadable playable bounds (read once
        per settings revision). Unknown is never drawn as a result."""
        doc = self.session.map_document
        if doc is None:
            return ""
        reason = lint.input_unreadable(doc, "frame", "objects")
        if reason or key != "openness" or not self.hub.view.get("openness_visible"):
            return reason
        try:
            doc.playable_bounds()
        except Exception as exc:
            return f"the playable bounds are unreadable ({kernel.error_message(exc)})"
        return ""

    def _unknown(self, key: str, reason: str) -> bool:
        """Unreadable inputs: drop the shown result and anything in flight,
        and say why (once per reason)."""
        tint = self._tints[key]
        self._clear(key)
        if tint.unknown != reason:
            tint.unknown = reason
            self.report("warning", f"{tint.label} unavailable: {reason}")
        return False

    def _game_identity(self) -> tuple[int | None, TypeTable]:
        """(game generation, type table): the game and catalogue a request
        reads (the type table is renewed on every catalogue change, the
        generation on every game switch). A delivery read under another is
        stale, whatever its serial."""
        return (getattr(self.host, "game_generation", None),
                self.hub.gameplay.type_table(self.session.map_document))

    def game_changed(self) -> None:
        """The window switched games: every layer read from the previous
        game's catalogue is stale (Footprints: the obstacle dims; Openness:
        those and the classes; Symmetry: the match keys). Drop each now;
        recompute at idle, never inside the switch. The slope reads only
        the map's planes."""
        self.clear_footprints()
        if self.footprints_visible():
            self._footprint_timer.start()
        for key in CATALOGUE_TINTS:
            self._clear(key)
            if self._visible(key):
                self._tints[key].timer.start()

    def _next_serial(self, key: str, inputs: tuple[float | str | TypeTable, ...]) -> int:
        """A new request for ``inputs``: anything in flight is stale, and a
        displayed result computed for other inputs goes at once (it would
        otherwise show the old class, mirror or tolerance until the
        replacement lands, or for good should it fail)."""
        tint = self._tints[key]
        tint.timer.stop()
        tint.serial += 1
        if tint.result is not None and tint.shown != inputs:
            tint.result = tint.image = tint.shown = None
            self._tint_signal(key).emit()
        return tint.serial

    def request_openness(self) -> bool:
        """Start an Openness computation for the current map and class (on
        the host's background pool, or at once without a host); False when
        there is nothing to do. Footprints come from the host's cache only."""
        if not self.openness_visible():
            return False
        reason = self.tint_unknown("openness")
        if reason:
            return self._unknown("openness", reason)
        doc = self.session.map_document
        tint = self._tints["openness"]
        tint.unknown = ""
        tint.identity = identity = self._game_identity()
        cls = self.hub.view.get("openness_class")
        inputs = (cls, *identity)
        serial = self._next_serial("openness", inputs)
        passability = doc.passability.copy()
        rows = [(o.objectid, o.type_crc, float(o.position[0]), float(o.position[1]), float(o.rotation[2]), o.owner)
                for o in doc.objects]
        dims, _missing = self._footprint_dims({row[1] for row in rows})
        bounds = doc.playable_bounds()       # read by tint_unknown: None only when the map stores none

        def operation() -> RuntimeError | tuple[OpennessMap, QImage]:
            from .. import openness
            try:
                result = openness.compute(passability, cls, rows, dims, bounds)
                return result, _image(result.rgba)
            except Exception as exc:      # delivered as a failure with its reason
                return exc
        return self._start("openness", serial, doc, inputs, operation)

    def _openness_inputs(self) -> tuple[str, int, TypeTable]:
        return (self.hub.view.get("openness_class"), *self._game_identity())

    def _symmetry_inputs(self) -> tuple[float | str | TypeTable, ...]:
        """The mirror mode, the two tolerances, and the game generation and
        type table the match keys were read from."""
        gameplay = self.hub.gameplay
        return (self.hub.session_controller.mirror_mode(), gameplay.get("symmetry_tolerance"),
                gameplay.get("symmetry_height_tolerance"), *self._game_identity())

    def catalogue_changed(self) -> None:
        """Names or the XML catalogue arrived or changed: the Symmetry
        layer's match keys and Openness's obstacle footprints come from
        them. Recomputes a shown layer (after the debounce) only when the game identity differs
        from the one its latest request read (the window also calls this
        after edits that keep the catalogue)."""
        identity = None
        for key in CATALOGUE_TINTS:
            tint = self._tints[key]
            if not self._visible(key):
                continue
            identity = identity or self._game_identity()
            if tint.identity is None or any(a is not b for a, b in zip(identity, tint.identity)):
                tint.serial += 1          # in flight under the old catalogue
                tint.timer.start()        # recompute at idle, never inside the catalogue's arrival

    def request_symmetry(self) -> bool:
        """Start a Symmetry differences computation under the live mirror
        mode; every object counts, hidden ones too (P8-D11)."""
        if not self.symmetry_visible():
            return False
        from .. import symmetry_check
        reason = self.tint_unknown("symmetry")
        if reason:
            return self._unknown("symmetry", reason)
        doc = self.session.map_document
        inputs = self._symmetry_inputs()
        serial = self._next_serial("symmetry", inputs)
        mode, tolerance, height_tolerance, generation, types = inputs
        tint = self._tints["symmetry"]
        tint.unknown = ""
        tint.identity = (generation, types)
        # The type names are read on the worker (M6 minor): the first request
        # after a catalogue change fills the table's entries off the GUI
        # thread, once per distinct type. The table's reads are pure lookups
        # of the catalogue, cached per CRC; a delivery under another table is
        # dropped by its identity.
        placed = [(o.objectid, o.type_crc, float(o.position[0]), float(o.position[1])) for o in doc.objects]
        heights = doc.heights.copy()
        layers = None if doc.layers is None else doc.layers.copy()

        def operation() -> RuntimeError | tuple[SymmetryReport, QImage]:
            try:
                names = {crc: types.lookup(crc)[0] for crc in {row[1] for row in placed}}
                rows = [(oid, symmetry_check.match_key(names[crc], crc), x, y) for oid, crc, x, y in placed]
                result = symmetry_check.compute(heights, layers, rows, mode, object_tolerance=tolerance,
                                                height_tolerance=height_tolerance)
                return result, _image(result.rgba)
            except Exception as exc:      # delivered as a failure with its reason
                return exc
        return self._start("symmetry", serial, doc, inputs, operation)

    def _openness_delivered(self, result: RuntimeError | tuple[OpennessMap, QImage], request: _Request) -> bool:
        return self._tint_delivered("openness", result, request, self._openness_inputs())

    def _symmetry_delivered(self, result: RuntimeError | tuple[SymmetryReport, QImage], request: _Request) -> bool:
        return self._tint_delivered("symmetry", result, request, self._symmetry_inputs())

    def _tint_delivered(self, key: str, result: RuntimeError | tuple[OpennessMap | SymmetryReport, QImage],
                        request: _Request, current: tuple[float | str | TypeTable, ...]) -> bool:
        """Keep a result only when ``request`` is the latest, for the
        session's map and the ``current`` inputs, the layer on and no stroke
        open (M3's rule). A failure (the computation's or the worker's own)
        is judged by the same check: only the latest request's clears the
        shown result."""
        tint = self._tints[key]
        document, inputs = request.document, request.inputs
        if (request.serial != tint.serial or document is not self.session.map_document or not self._visible(key)
                or inputs != current):
            if (key == "checkpoint" and request.serial == tint.serial and document is self.session.map_document
                    and self._visible(key)):
                tint.timer.start()     # the latest request missed its inputs: never left without a pending one
            return False
        if document.history.stroke is not None:
            # A stroke or drag opened after the request: its edits never
            # reach the controllers until it ends. Drop it; the debounce
            # waits for its end.
            tint.serial += 1
            tint.timer.start()
            return False
        if isinstance(result, Exception):
            return self._tint_failed(key, result)
        tint.result, tint.image = result
        tint.shown = inputs
        self._tint_signal(key).emit()
        if tint.announce or key == "checkpoint":     # the diff's summary at each fresh delivery
            tint.announce = False
            self.report("info", tint.result.summary)
        return True

    # -- checkpoint differences (X8) --------------------------------------------

    def checkpoint_diff(self):
        return self._tints["checkpoint"].result

    def checkpoint_image(self):
        return self._tints["checkpoint"].image

    def checkpoint_visible(self) -> bool:
        return self.session.map_document is not None and self.hub.checkpoints.diff_target is not None

    def _checkpoint_target_changed(self) -> None:
        if self.checkpoint_visible():
            self._clear("checkpoint")
            self.request_checkpoint()
        else:
            self._clear("checkpoint")

    def _watch_map(self, document: MapDocument | None) -> None:
        """Listen to ``document``'s own notifications (and stop listening to
        the previous map's): the session holds a stroke's stamps back until
        release, but a shown diff must go at the first one."""
        old = self._watched_map
        if old is document:
            return
        callbacks = getattr(old, "callbacks", None)
        if callbacks is not None and self._map_listener in callbacks:
            callbacks.remove(self._map_listener)
        self._watched_map = None
        callbacks = getattr(document, "callbacks", None)
        if callbacks is not None:
            callbacks.append(self._map_listener)
            self._watched_map = document

    def _map_notified(self, document: MapDocument) -> None:
        """Every notification moves the revision, so the diff's inputs: the
        shown diff is cleared in both views and anything in flight is stale;
        the recompute is debounced, and the debounce waits for a stroke's end."""
        if document is not self.session.map_document or not self.checkpoint_visible():
            return
        tint = self._tints["checkpoint"]
        tint.serial += 1
        if tint.result is not None or tint.image is not None:
            tint.result = tint.image = tint.shown = None
            self.checkpoint_changed.emit()
        tint.timer.start()

    def _checkpoint_inputs(self):
        doc = self.session.map_document
        return (id(self.hub.checkpoints.diff_target), None if doc is None else doc.revision)

    def request_checkpoint(self):
        """Compare the shown checkpoint's snapshot with the map now: the
        current state is copied here, on the GUI thread, and compared on
        the host's background pool."""
        if not self.checkpoint_visible():
            return False
        from .. import checkpoints
        doc = self.session.map_document
        target = self.hub.checkpoints.diff_target
        inputs = self._checkpoint_inputs()
        serial = self._next_serial("checkpoint", inputs)
        after = checkpoints.capture(doc)
        before, name = target.snapshot, target.name

        def operation():
            try:
                result = checkpoints.compute_diff(before, after, name=name)
                return result, (_image(result.rgba) if result.rgba.size else None)
            except Exception as exc:      # delivered as a failure with its reason
                return exc
        return self._start("checkpoint", serial, doc, inputs, operation)

    def _checkpoint_delivered(self, result, request):
        return self._tint_delivered("checkpoint", result, request, self._checkpoint_inputs())


def _image(rgba: np.ndarray) -> QImage:
    """The 2D map's QImage of ``rgba``, rows flipped to the raster's order;
    built off the GUI thread."""
    from PySide6.QtGui import QImage
    data = np.ascontiguousarray(rgba[::-1])
    height, width = data.shape[:2]
    return QImage(data.data, width, height, width * 4, QImage.Format.Format_RGBA8888).copy()
