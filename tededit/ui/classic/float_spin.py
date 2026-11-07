"""Classic float presentation preserves stored precision and explicit typed edits.
The shared binder and field codecs still own validation and commits.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QFont

from ..settings_dock import FloatSpin
from ..bindings import values_equal

DISPLAY_DECIMAL_PLACES = 2
DISPLAY_WIDTH_PX = 96
MINIMUM_WIDTH_PX = 0
SPIN_FONT_SIZE_PT = 5
STORED_VALUE_LABEL = "Stored value:"


class ClassicFloatSpin(FloatSpin):
    def __init__(self, parent: QWidget | None = None, *, decimals: int | None = None) -> None:
        self._base_tooltip = ""
        self._unit = ""
        self._typed = False
        self._user_edited = False
        self._loaded_value = 0.0
        self.display_decimals: int = max(DISPLAY_DECIMAL_PLACES, decimals or 0)
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFont(QFont("MS Shell Dlg", SPIN_FONT_SIZE_PT))
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.lineEdit().textEdited.connect(self._on_line_edit_text_edited)
        self.valueChanged.connect(self._on_spin_value_changed)
        self.editingFinished.connect(self._on_spin_editing_finished)

    def _on_line_edit_text_edited(self, _text: str) -> None:
        self._typed = True
        self._user_edited = True

    def _on_spin_value_changed(self, _value: float) -> None:
        self._typed = False
        self._refresh_tooltip()

    def _on_spin_editing_finished(self) -> None:
        self._typed = False

    def setValue(self, value: float) -> None:
        self._typed = False
        self._user_edited = False
        self._loaded_value = float(value)
        super().setValue(value)
        self.lineEdit().setModified(False)
        self._refresh_tooltip()

    def textFromValue(self, value: float) -> str:
        return f"{value:.{self.display_decimals}f}"

    def sizeHint(self) -> QSize:
        # Extreme range ends must not size the pane for forty displayed digits.
        hint: QSize = super().sizeHint()
        hint.setWidth(DISPLAY_WIDTH_PX)
        return hint

    def minimumSizeHint(self) -> QSize:
        hint: QSize = self.sizeHint()
        hint.setWidth(MINIMUM_WIDTH_PX)
        return hint

    def stepBy(self, steps: int) -> None:
        self._user_edited = True
        super().stepBy(steps)

    def valueFromText(self, text: str) -> float:
        # Qt interprets its display on focus loss and before stepping. An untouched
        # two-decimal string represents the precise stored number, not a new value.
        untouched: bool = not self._typed and not self.lineEdit().isModified()
        if untouched and text.strip() == self.textFromValue(self.value()):
            return self.value()
        return super().valueFromText(text)

    def matches_value(self, value: object) -> bool:
        # Comparing formatted strings would swallow a small step or an explicit
        # typed edit that happens to have the same rounded display.
        unchanged_text: bool = self.cleanText() == self.textFromValue(self.value())
        untouched: bool = not self._user_edited and unchanged_text
        if untouched and values_equal(value, self._loaded_value):
            # Existing files can exceed a field's edit range. Displaying Qt's
            # bounded value is not permission to repair the stored number.
            return True
        return value is not None and self.valueFromText(self.cleanText()) == value

    def setSuffix(self, suffix: str) -> None:
        self._unit = suffix.strip()
        super().setSuffix("")
        self._refresh_tooltip()

    def setToolTip(self, text: str) -> None:
        text = text.split(f"\n{STORED_VALUE_LABEL}", 1)[0]
        self._base_tooltip = text
        self._refresh_tooltip()

    def _refresh_tooltip(self) -> None:
        exact: str = f"{STORED_VALUE_LABEL} {self._loaded_value!r}"
        if self._unit:
            exact += f" {self._unit}"
        tooltip: str = "\n".join(filter(None, (self._base_tooltip, exact)))
        if self.toolTip() != tooltip:
            super().setToolTip(tooltip)
