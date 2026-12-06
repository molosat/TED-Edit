"""The Measure tool (W2): a polyline over the terrain, never a document edit.

Clicks add points; Backspace removes the last and Esc clears (Decision 4a).
The text gives the total and the last segment: horizontal length (units and
cells), draped length, rise, grade and the steepest slope along the profile.
The segment table (Tool Details in Modern, the Tools dock in Legacy) lists
every segment and the total.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal

from .. import measure
from .base import ToolController
from .schema import Applicability, Command, Setting

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..measure import Measurement
    from ..replay import ReplayDocument

TOOL = "Measure"


def _measured(controller: MeasureController) -> Applicability:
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
                tooltip="Measure lengths, rise, grade and slope over the terrain (M)"),
        Command("measure.clear", "Clear measurement", "clear", target_document="none", availability=_measured,
                tooltip="Remove every measured point (Esc)"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.points = []
        self._text = None          # cached: the readout appends it on every cursor move
        self._table = None

    def attached(self) -> None:
        self.hub.session_controller.changed.connect(self._session_changed)
        self.session.document_replaced.connect(self._document_replaced)
        self.session.document_edited.connect(self._document_edited)

    def _document_edited(self, kind: str, _document) -> None:
        if kind == "map" and self.points:
            self._text = self._table = None
            self.points_changed.emit()     # the table follows the terrain

    def _session_changed(self, name: str) -> None:
        if name == "tool" and self.hub.tool() != TOOL:
            self.clear()

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self.clear()

    def close_transients(self) -> None:
        super().close_transients()
        self.clear()

    def pending(self) -> bool:
        return bool(self.points)

    def choose(self) -> bool:
        return self.hub.session_controller.set("tool", TOOL)

    def _changed(self) -> None:
        self._text = self._table = None
        self.points_changed.emit()
        self.request_refresh()

    def add_point(self, x: float, y: float) -> bool:
        if self.session.map_document is None:
            return False
        self.points.append((float(x), float(y)))
        self._changed()
        return True

    def remove_last(self) -> bool:
        if not self.points:
            return False
        self.points.pop()
        self._changed()
        return True

    def clear(self) -> bool:
        if not self.points:
            return False
        self.points.clear()
        self._changed()
        return True

    def measurement(self) -> Measurement:
        doc = self.session.map_document
        heights = None
        if doc is not None and doc.heights is not None:
            heights = doc.heights.astype("float32") * doc.height_scale
        return measure.measure(self.points, heights)

    def table(self) -> tuple:
        """The segment table rows (measure.TABLE_COLUMNS), cached with the text."""
        if self._table is None:
            self._table = measure.segment_table(self.measurement()) if len(self.points) > 1 else ()
        return self._table

    def text(self) -> str:
        if self._text is None:
            if not self.points:
                self._text = ""
            elif len(self.points) == 1:
                self._text = "Measure: click the next point (Backspace removes the last, Esc clears)"
            else:
                self._text = measure.measure_text(self.measurement())
        return self._text
