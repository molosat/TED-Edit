"""The Measure tool (W2): a polyline over the terrain, never a document edit.

Clicks add points; Backspace removes the last and Esc clears (Decision 4a).
The text gives the total and the last segment: horizontal length (units and
cells), draped length, rise, grade and the steepest slope along the profile.
The segment table (Tool Details in Modern, the Tools dock in Legacy) lists
every segment and the total.
"""

from PySide6.QtCore import Signal

from .. import measure
from .base import ToolController
from .schema import Applicability, Command, Setting

TOOL = "Measure"


def _measured(controller):
    return Applicability.when(bool(controller.points), "Nothing measured")


class MeasureController(ToolController):
    id = "measure"
    title = "Measure"
    attribute = "measure"
    rail = "Measure"
    session_tools = (TOOL,)
    points_changed = Signal()

    SETTINGS = (
        # A read-only view: the editor reads the controller's measurement.
        Setting("segments", object, None, "Segments", "Measure", 0, editor_id="measure_segments",
                surface="details"),
    )
    COMMANDS = (
        Command("measure.tool", "Measure", "choose", target_document="none", shortcut=("M",), scope="viewport",
                transaction_boundary="none",
                tooltip="Measure lengths, rise, grade and slope over the terrain (M)"),
        Command("measure.clear", "Clear measurement", "clear", target_document="none", availability=_measured,
                transaction_boundary="none", tooltip="Remove every measured point (Esc)"),
    )

    def __init__(self, hub):
        super().__init__(hub)
        self.points = []
        self._text = None          # cached: the readout appends it on every cursor move
        self._table = None

    def attached(self):
        self.hub.session_controller.changed.connect(self._session_changed)
        self.session.document_replaced.connect(self._document_replaced)
        self.session.document_edited.connect(self._document_edited)

    def _document_edited(self, kind, _document):
        if kind == "map" and self.points:
            self._text = self._table = None
            self.points_changed.emit()     # the table follows the terrain

    def _session_changed(self, name):
        if name == "tool" and self.hub.tool() != TOOL:
            self.clear()

    def _document_replaced(self, kind, _document):
        if kind == "map":
            self.clear()

    def close_transients(self):
        super().close_transients()
        self.clear()

    def pending(self):
        return bool(self.points)

    def choose(self):
        return self.hub.session_controller.set("tool", TOOL)

    def _changed(self):
        self._text = self._table = None
        self.points_changed.emit()
        self.request_refresh()

    def add_point(self, x, y):
        if self.session.map_document is None:
            return False
        self.points.append((float(x), float(y)))
        self._changed()
        return True

    def remove_last(self):
        if not self.points:
            return False
        self.points.pop()
        self._changed()
        return True

    def clear(self):
        if not self.points:
            return False
        self.points.clear()
        self._changed()
        return True

    def measurement(self):
        doc = self.session.map_document
        heights = None
        if doc is not None and doc.heights is not None:
            heights = doc.heights.astype("float32") * doc.height_scale
        return measure.measure(self.points, heights)

    def table(self):
        """The segment table rows (measure.TABLE_COLUMNS), cached with the text."""
        if self._table is None:
            self._table = measure.segment_table(self.measurement()) if len(self.points) > 1 else ()
        return self._table

    def text(self):
        if self._text is None:
            if not self.points:
                self._text = ""
            elif len(self.points) == 1:
                self._text = "Measure: click the next point (Backspace removes the last, Esc clears)"
            else:
                self._text = measure.measure_text(self.measurement())
        return self._text
