"""Analysis overlays (Phase 8 P8-D6): layers that are off by default, computed
in the background and drawn in 2D and 3D. M2 adds the slope heat map (X2).

The computation runs on the host's ``run_background`` from copies of the
planes taken on the GUI thread. A result is kept only when it is the latest
request, for the session's current map, while the layer is on; anything
else is dropped, so a view never shows one map's overlay on another. Edits
recompute once, DEBOUNCE_MS after the last one, and never while a stroke is
open (its closing change triggers the recompute)."""

import numpy as np
from PySide6.QtCore import QTimer, Signal

from .. import kernel
from .base import ToolController

DEBOUNCE_MS = 300
SLOPE_PLANES = frozenset({"heights", "passability"})


class OverlayController(ToolController):
    id = "overlays"
    title = "Overlays"
    attribute = "overlays"
    slope_changed = Signal()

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

    def attached(self):
        self.hub.view.changed.connect(self._view_changed)
        self.session.document_replaced.connect(self._replaced)
        self.session.document_edited.connect(self._edited)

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

    def _edited(self, kind, document):
        if kind != "map" or not self.slope_visible():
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


def _image(rgba):
    """The 2D map's QImage of ``rgba``, rows flipped to the raster's order;
    built off the GUI thread."""
    from PySide6.QtGui import QImage
    data = np.ascontiguousarray(rgba[::-1])
    height, width = data.shape[:2]
    return QImage(data.data, width, height, width * 4, QImage.Format.Format_RGBA8888).copy()
