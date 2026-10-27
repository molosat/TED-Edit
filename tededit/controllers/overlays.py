"""Analysis overlays (Phase 8 P8-D6): layers that are off by default, computed
in the background and drawn in 2D and 3D. M2 adds the slope heat map (X2),
M3 the footprints (X3).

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

import numpy as np
from PySide6.QtCore import QTimer, Signal

from .. import kernel
from .base import ToolController

DEBOUNCE_MS = 300
SLOPE_PLANES = frozenset({"heights", "passability"})
FOOTPRINT_PLANES = frozenset({"heights"})     # the 3D mesh sits on the terrain


class OverlayController(ToolController):
    id = "overlays"
    title = "Overlays"
    attribute = "overlays"
    slope_changed = Signal()
    footprints_changed = Signal()
    footprint_selection_changed = Signal()

    def __init__(self, hub):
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

    def attached(self):
        self.hub.view.changed.connect(self._view_changed)
        self.session.document_replaced.connect(self._replaced)
        self.session.document_edited.connect(self._edited)
        self.session.selection_changed.connect(self._selection_changed)

    # -- state ---------------------------------------------------------------

    def slope(self):
        return self._slope

    def slope_image(self):
        return self._image

    def slope_visible(self):
        doc = self.session.map_document
        return (bool(self.hub.view.get("slope_visible")) and doc is not None and doc.kind == "land"
                and doc.heights is not None)

    def clear_slope(self):
        """Drop the shown result and any computation in flight."""
        self._serial += 1
        self._timer.stop()
        had = self._slope is not None or self._image is not None
        self._slope = self._image = None
        if had:
            self.slope_changed.emit()

    # -- triggers ------------------------------------------------------------

    def _view_changed(self, name):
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

    def _replaced(self, kind, _document):
        if kind != "map":
            return
        self.clear_slope()
        if self.slope_visible():
            self.request_slope()
        self.clear_footprints()
        if self.footprints_visible():
            self.request_footprints()

    def _edited(self, kind, document):
        if kind != "map":
            return
        self._footprints_edited(document)
        if not self.slope_visible():
            return
        change = getattr(document, "change", None)
        if change is not None and not (change.full or change.planes & SLOPE_PLANES):
            return
        self._serial += 1       # a computation in flight read the planes before this edit
        if change is not None and change.stroke_active:
            return              # the stroke's closing change schedules the recompute
        self._timer.start()

    def _debounced(self):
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
        scale = doc.height_scale

        def operation():
            from .. import slope_map
            try:
                result = slope_map.compute(heights, scale, passability)
                return serial, doc, result, _image(result.rgba)
            except Exception as exc:      # delivered as a failure with its reason
                return serial, doc, exc
        runner = getattr(self.host, "run_background", None)
        if callable(runner):
            runner("slope", operation, self._slope_delivered)
        else:
            self._slope_delivered(operation())
        return True

    def _slope_delivered(self, result):
        if isinstance(result, Exception):
            self.report("error", f"Slope heat map failed: {kernel.error_message(result)}")
            return False
        serial, document, *value = result
        if serial != self._serial or document is not self.session.map_document or not self.slope_visible():
            return False
        if document.history.stroke is not None:
            # A stroke opened after the request: its stamps never reach the
            # controllers, so the planes this read may already be stale.
            # Drop it; the debounce waits for the stroke's end to recompute.
            self._serial += 1
            self._timer.start()
            return False
        if isinstance(value[0], Exception):
            self.report("error", f"Slope heat map failed: {kernel.error_message(value[0])}")
            return False
        self._slope, self._image = value
        self.slope_changed.emit()
        if self._announce:
            self._announce = False
            self.report("info", self._slope.summary)
        return True


    # -- footprints (X3) -----------------------------------------------------

    def footprints(self):
        return self._footprints

    def footprint_image(self):
        return self._footprint_image

    def footprint_selection(self):
        """The selected objects' footprint cell centres in world units (at
        most footprints.SELECTION_CELLS); empty while the layer is off."""
        return self._footprint_selection

    def footprints_visible(self):
        doc = self.session.map_document
        return bool(self.hub.view.get("footprints_visible")) and doc is not None and doc.kind == "land"

    def clear_footprints(self):
        """Drop the shown footprints, their highlight and any computation in flight."""
        self._footprint_serial += 1
        self._footprint_timer.stop()
        had = self._footprints is not None or self._footprint_image is not None
        self._footprints = self._footprint_image = None
        if had:
            self.footprints_changed.emit()
        self._set_footprint_selection(())

    def footprints_arrived(self):
        """The host resolved more types' footprints: recompute when shown."""
        if self.footprints_visible():
            self.request_footprints()

    def _footprints_edited(self, document):
        if not self.footprints_visible():
            return
        change = getattr(document, "change", None)
        if change is not None and not (change.full or change.objects or change.planes & FOOTPRINT_PLANES):
            return
        self._footprint_serial += 1   # a computation in flight read the objects before this edit
        if change is not None and change.stroke_active:
            return                    # the stroke's closing change schedules the recompute
        self._footprint_timer.start()

    def _footprints_debounced(self):
        doc = self.session.map_document
        if doc is not None and doc.history.stroke is not None:
            self._footprint_timer.start()     # a stroke or drag is open: wait for its end
            return
        if self.footprints_visible():
            self.request_footprints()

    def _selection_changed(self, *_):
        if self._footprints is not None:
            self._set_footprint_selection(self._selection_cells(self._footprints))

    def _selection_cells(self, shown):
        cells = shown.cells_of(tuple(self.session.selection))
        return tuple((float(x) * 20.0, float(y) * 20.0) for x, y in cells.tolist())

    def _set_footprint_selection(self, cells):
        if cells != self._footprint_selection:
            self._footprint_selection = cells
            self.footprint_selection_changed.emit()

    def _footprint_dims(self, types):
        """(dims, missing count): the host's cache only, or the document's
        lookup without a host."""
        cached = getattr(self.host, "cached_footprints", None)
        if callable(cached):
            return cached(types)
        doc = self.session.map_document
        return {t: doc.obstacle_footprint(t) for t in types}, 0

    def request_footprints(self):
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
        heights = None if doc.heights is None else doc.heights.copy()
        shape = (doc.height, doc.width) if heights is None else heights.shape
        scale = doc.height_scale

        def operation():
            from .. import footprints
            try:
                world = None if heights is None else heights.astype(np.float32) * np.float32(scale)
                result = footprints.compute(rows, dims, shape, world)
                return serial, doc, result, _image(result.rgba)
            except Exception as exc:      # delivered as a failure with its reason
                return serial, doc, exc
        runner = getattr(self.host, "run_background", None)
        if callable(runner):
            runner("footprints", operation, self._footprints_delivered)
        else:
            self._footprints_delivered(operation())
        return True

    def _footprints_delivered(self, result):
        if isinstance(result, Exception):
            self.report("error", f"Footprints failed: {kernel.error_message(result)}")
            return False
        serial, document, *value = result
        if (serial != self._footprint_serial or document is not self.session.map_document
                or not self.footprints_visible()):
            return False
        if document.history.stroke is not None:
            # A stroke or drag opened after the request: its edits never
            # reach the controllers until it ends, so the objects this read
            # may already be stale. Drop it; the debounce waits for its end.
            self._footprint_serial += 1
            self._footprint_timer.start()
            return False
        if isinstance(value[0], Exception):
            self.report("error", f"Footprints failed: {kernel.error_message(value[0])}")
            return False
        self._footprints, self._footprint_image = value
        self.footprints_changed.emit()
        self._set_footprint_selection(self._selection_cells(self._footprints))
        if self._footprint_announce:
            self._footprint_announce = False
            self.report("info", self._footprints.summary)
        return True


def _image(rgba):
    """The 2D map's QImage of ``rgba``, rows flipped to the raster's order;
    built off the GUI thread."""
    from PySide6.QtGui import QImage
    data = np.ascontiguousarray(rgba[::-1])
    height, width = data.shape[:2]
    return QImage(data.data, width, height, width * 4, QImage.Format.Format_RGBA8888).copy()
