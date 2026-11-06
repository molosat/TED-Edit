"""Classic colour faces use the existing live-preview transaction lifecycle.
Out-of-range vectors stay numeric; painting never clamps their stored values.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QPushButton, QStyle, QStyleOption, QWidget

from ..colour_dialog import ColourPreviewer, LiveColourDialog
from .float_spin import STORED_VALUE_LABEL

if TYPE_CHECKING:
    from ...controllers.base import ToolController

SWATCH_WIDTH_PX = 64
SWATCH_HEIGHT_PX = 24
FRAME_INSET_PX = 3
RGB = tuple[float, float, float]
NUMERIC_REASON = "Outside 0..1; click to edit the exact numeric components"


class SwatchButton(QPushButton):
    # Without a commit callback, acceptance signals the schema binder; ClassicField uses the callback path.
    colour_selected = Signal()

    def __init__(self, controller: ToolController, field: str, parent: QWidget, *,
                 commit: Callable[[RGB], None] | None = None,
                 numeric: Callable[[], None] | None = None) -> None:
        super().__init__(parent)
        self._value: RGB | None = None
        self._painted: RGB | None = None
        self._numeric: Callable[[], None] | None = numeric
        self._commit: Callable[[RGB], None] | None = commit
        self.previewer: ColourPreviewer = ColourPreviewer(self, controller, field, paint=self._paint_colour,
                                         commit=self._commit_colour, restore=self._restore_colour)
        self.setFixedSize(SWATCH_WIDTH_PX, SWATCH_HEIGHT_PX)
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.clicked.connect(self._on_swatch_clicked)

    def binding_value(self) -> RGB | None:
        return self._value

    # bindings.display_matches calls value() when checking unchanged pending edits.
    value = binding_value

    def matches_value(self, value: object) -> bool:
        return self._value == value

    def set_binding_value(self, value: RGB | None) -> None:
        self._value = tuple(value) if value is not None else None
        self._paint_colour(self._value)
        self.setToolTip(NUMERIC_REASON if self.is_out_of_range() else f"Choose colour\n{STORED_VALUE_LABEL} {self._value!r}")

    def is_out_of_range(self) -> bool:
        return self._value is not None and any(not math.isfinite(component) or not 0 <= component <= 1
                                               for component in self._value)

    @property
    def dialog(self) -> LiveColourDialog | None:
        return self.previewer.dialog

    def _on_swatch_clicked(self, _checked: bool = False) -> None:
        if self.is_out_of_range():
            assert self._numeric is not None, "Out-of-range colours require a numeric editor"
            self._numeric()
            return
        self.previewer.open(self._value or (0., 0., 0.), self.accessibleName())

    def _paint_colour(self, rgb: RGB | None) -> None:
        self._painted = rgb
        self.update()

    def _commit_colour(self, rgb: RGB) -> None:
        self._value = tuple(rgb)
        self._paint_colour(self._value)
        if self._commit is not None:
            self._commit(self._value)
        else:
            self.colour_selected.emit()

    def _restore_colour(self) -> None:
        self._paint_colour(self._value)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        frame: QStyleOption = QStyleOption()
        frame.initFrom(self)
        frame.state |= QStyle.StateFlag.State_Sunken
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Frame, frame, painter, self)
        rect: QRect = self.rect().adjusted(FRAME_INSET_PX, FRAME_INSET_PX, -FRAME_INSET_PX, -FRAME_INSET_PX)
        if self._painted is not None and not self.is_out_of_range():
            painter.fillRect(rect, QColor.fromRgbF(*self._painted))
        else:
            painter.fillRect(rect, self.palette().base())
            painter.setPen(self.palette().text().color())
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "!" if self.is_out_of_range() else "—")
        painter.end()

    def release(self) -> None:
        self.previewer.close()
