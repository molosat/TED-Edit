"""The import options dialogs (Phase 8 X7). Each is the import's last cancel
point; it reads what it shows from the request's info and returns the
options, or None when cancelled. The controller remembers the last values
for the session (never in QSettings)."""

from __future__ import annotations

import re

import numpy as np
from PySide6.QtCore import QLocale, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout, QLabel,
    QVBoxLayout,
)

from .. import grey_images, raster_import, region_import
from ..raster_import import HeightImportOptions
from ..region_import import RegionOptions

_INTEGER = re.compile(r"[+-]?[0-9]+")
_DECIMAL = re.compile(r"[+-]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][+-]?[0-9]+)?")


class NumberBox(QAbstractSpinBox):
    """Every number box of the import dialogs. Its text is the only state:
    ``value()`` is the number the text names now (C locale, no grouping,
    the whole text) when it lies in the range, else None, and a dialog
    reads nothing else. Typing never loses a character that can be part of
    a number (an empty box, ``-``, ``.``, ``1e``, ``1e-`` and numbers out of
    the range are kept and shown), nothing is ever corrected or put back
    (``fixup`` returns the text as typed; there is no stored value), and
    ``changed`` fires on every change of the text, a step and the end of
    an edit, so the dialog judges the text it shows.

    ``kind`` is "int", "decimal" (``decimals`` places) or "world" (a
    binary32 world height shown as ``raster_import.world_text``)."""

    changed = Signal()

    def __init__(self, kind, minimum, maximum, value, *, decimals=1, special="", parent=None):
        super().__init__(parent)
        self.kind, self._decimals, self._special = kind, decimals, special
        self.setLocale(QLocale.c())
        self.setRange(minimum, maximum)
        self.lineEdit().textChanged.connect(self.changed)
        self.editingFinished.connect(self.changed)
        self.setValue(value)

    # -- the number --------------------------------------------------------

    def _cast(self, number):
        if self.kind == "int":
            return int(number)
        if self.kind == "world":
            with np.errstate(over="ignore"):
                number = np.float32(number)
            return float(number) if np.isfinite(number) else None
        return float(number) if np.isfinite(number) else None

    def number(self, text=None):
        """The number the whole text names (in range or not), or None."""
        body = (self.lineEdit().text() if text is None else text).strip()
        if self._special and body == self._special:
            return self._min
        if _INTEGER.fullmatch(body):
            return self._cast(int(body))
        if self.kind != "int" and _DECIMAL.fullmatch(body):
            return self._cast(float(body))
        return None

    def value(self):
        number = self.number()
        return number if number is not None and self._min <= number <= self._max else None

    def setRange(self, minimum, maximum):
        self._min, self._max = self._cast(minimum), self._cast(maximum)

    def minimum(self):
        return self._min

    def maximum(self):
        return self._max

    def setValue(self, value):
        self.lineEdit().setText(self.textFromValue(min(max(self._cast(value), self._min), self._max)))

    def textFromValue(self, value):
        if self._special and value == self._min:
            return self._special
        if self.kind == "int":
            return str(int(value))
        if self.kind == "world":
            return raster_import.world_text(value)
        return f"{value:.{self._decimals}f}"

    def cleanText(self):
        return self.lineEdit().text()

    # -- QAbstractSpinBox --------------------------------------------------

    def validate(self, text, pos):
        if self.number(text) is not None and self._min <= self.number(text) <= self._max:
            return QValidator.State.Acceptable, text, pos
        body = text.strip()
        allowed = "+-0123456789" if self.kind == "int" else "+-0123456789.eE"
        if all(ch in allowed for ch in body) or (self._special and self._special.startswith(body)):
            return QValidator.State.Intermediate, text, pos      # kept and shown; OK stays disabled
        return QValidator.State.Invalid, text, pos

    def fixup(self, text):
        return text                                              # never substitute a value

    def stepEnabled(self):
        return QAbstractSpinBox.StepEnabledFlag.StepUpEnabled | QAbstractSpinBox.StepEnabledFlag.StepDownEnabled

    def stepBy(self, steps):
        """One step from the number shown (into the range when it is outside;
        from the near end when the text is not a number yet)."""
        number = self.number()
        if number is None:
            number = self._min if steps > 0 else self._max
            steps = 0
        self.setValue(min(max(number + steps, self._min), self._max))
        self.changed.emit()


class _CheckedDialog(QDialog):
    """A dialog whose OK needs every box's text to be a complete in-range
    number (``NumberBox.value``): OK is disabled otherwise, and ``accept``
    judges the text again."""

    def _boxes(self):
        """((box, label), ...) the dialog reads now."""
        return ()

    def _watch(self):
        for box, _label in self._boxes():
            box.changed.connect(self._update)

    def input_reason(self) -> str:
        for box, label in self._boxes():
            if box.value() is None:
                return (f"{label}: type a number from {box.textFromValue(box.minimum())} "
                        f"to {box.textFromValue(box.maximum())}")
        return ""

    def reason_now(self) -> str:
        return self.input_reason()

    def _update(self, *_):
        reason = self.reason_now()
        self.reason.setText(reason)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not reason)

    def accept(self):
        self._update()
        if self.reason_now():
            return
        super().accept()


def _buttons(dialog, layout):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return buttons


class HeightImportDialog(_CheckedDialog):
    """The file's name, size, bits and sample range; Min and Max in world
    units (the map's range by default); the target; an R16's width."""

    def __init__(self, info, bounds, remembered=None, parent=None):
        super().__init__(parent)
        remembered = remembered or {}
        self.info = info
        self.setWindowTitle("Import height map")
        layout = QVBoxLayout(self)
        size = f"{info.width} × {info.height}" if info.width else f"{info.count} samples"
        layout.addWidget(QLabel(f"{info.name}: {size}, {info.bits}-bit, samples {info.low} to {info.high}"))
        form = QFormLayout()
        self.hmin = NumberBox("world", *bounds, info.map_min)
        self.hmax = NumberBox("world", *bounds, info.map_max)
        form.addRow("Min (world height of the lowest sample)", self.hmin)
        form.addRow("Max (world height of the highest sample)", self.hmax)
        self.target = QComboBox()
        for name in raster_import.TARGETS:
            self.target.addItem(name)
        polygon_item = self.target.model().item(1)
        if info.polygon is None:
            polygon_item.setEnabled(False)
            polygon_item.setToolTip(raster_import.NO_POLYGON)
        wanted = remembered.get("target", "Whole map")
        self.target.setCurrentText(wanted if info.polygon is not None else "Whole map")
        form.addRow("Target", self.target)
        self.target_note = QLabel("" if info.polygon is not None else raster_import.NO_POLYGON)
        form.addRow("", self.target_note)
        self.width = NumberBox("int", 0, grey_images.MAX_SIDE,
                               remembered.get("r16_width", 0) if info.kind == "r16" else 0, special="square")
        if info.kind == "r16":
            form.addRow("R16 width", self.width)
        layout.addLayout(form)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.buttons = _buttons(self, layout)
        self._watch()
        self._update()

    def _boxes(self):
        boxes = [(self.hmin, "Min"), (self.hmax, "Max")]
        if self.info.kind == "r16":
            boxes.append((self.width, "R16 width"))
        return tuple(boxes)

    def shape_reason(self) -> str:
        """Why the R16's shape is impossible ("" when it is fine)."""
        if self.info.kind != "r16":
            return ""
        width, count = self.width.value(), self.info.count
        if width == 0:
            side = self.info.width
            return "" if side else f"{count} samples are not a square: type the width"
        if count % width:
            return f"The width {width} does not divide the {count} samples"
        if width < 2 or count // width < 2:
            return "Each side must be at least 2"
        return ""

    def reason_now(self) -> str:
        return self.input_reason() or self.shape_reason()

    def values(self) -> HeightImportOptions:
        return HeightImportOptions(self.hmin.value(), self.hmax.value(), self.target.currentText(),
                                   self.width.value() if self.info.kind == "r16" else 0)


class MaskImportDialog(_CheckedDialog):
    """A texture slot (named slots only) or a passability code (the map's
    known codes), and the threshold."""

    PLANES = (("texture", "Texture slot"), ("passability", "Passability code"))

    def __init__(self, image, slots, codes, defaults, remembered=None, parent=None):
        super().__init__(parent)
        remembered = remembered or {}
        self.setWindowTitle("Import mask")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"{image.name}: {image.values.shape[1]} × {image.values.shape[0]}, "
                                f"{image.bits}-bit, stretched to the whole map"))
        form = QFormLayout()
        self.plane = QComboBox()
        for key, text in self.PLANES:
            self.plane.addItem(text, key)
        self.slot, self.code = QComboBox(), QComboBox()
        for value, text in slots:
            self.slot.addItem(text, value)
        for value, text in codes:
            self.code.addItem(text, value)
        for combo, value in ((self.slot, defaults.get("texture")), (self.code, defaults.get("passability"))):
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)
        self.threshold = NumberBox("decimal", 0.0, 100.0, remembered.get("threshold", 50.0), decimals=1)
        form.addRow("Write", self.plane)
        form.addRow("Texture slot", self.slot)
        form.addRow("Passability code", self.code)
        form.addRow("Threshold (%)", self.threshold)
        layout.addLayout(form)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.buttons = _buttons(self, layout)
        index = self.plane.findData(remembered.get("plane", "texture"))
        self.plane.setCurrentIndex(max(index, 0))
        self.plane.currentIndexChanged.connect(self._update)
        self._watch()
        self._update()

    def _boxes(self):
        return ((self.threshold, "Threshold"),)

    def reason_now(self) -> str:
        texture = self.plane.currentData() == "texture"
        self.slot.setEnabled(texture)
        self.code.setEnabled(not texture)
        combo = self.slot if texture else self.code
        if not combo.count():
            return "This map has no named texture slot" if texture else "This map knows no passability code"
        return self.input_reason()

    def values(self):
        texture = self.plane.currentData() == "texture"
        combo = self.slot if texture else self.code
        return raster_import.MaskImportOptions(self.plane.currentData(), int(combo.currentData()),
                                               float(self.threshold.value()))


class RegionImportDialog(_CheckedDialog):
    """The source rectangle (x, y, width, height in vertices) and the target
    origin, copied one to one; the parts, each disabled with its reason when
    either map cannot supply it; the seam. OK is disabled while the
    rectangle lies off either grid."""

    def __init__(self, source, target, remembered=None, parent=None):
        super().__init__(parent)
        remembered = remembered or {}
        self.source, self.target_map = source, target
        self.setWindowTitle("Import region")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"{source.path.name}: {source.width} × {source.height} vertices; "
                                f"this map {target.width} × {target.height}"))
        grid = QGridLayout()
        x0, y0, w, h = remembered.get("rect", (0, 0, min(source.width, target.width),
                                               min(source.height, target.height)))
        tx, ty = remembered.get("target", (0, 0))
        self.x, self.y = NumberBox("int", 0, max(source.width, 0), x0), NumberBox("int", 0, max(source.height, 0), y0)
        self.width = NumberBox("int", 0, max(source.width, 0), w)
        self.height = NumberBox("int", 0, max(source.height, 0), h)
        self.target_x = NumberBox("int", 0, max(target.width, 0), tx)
        self.target_y = NumberBox("int", 0, max(target.height, 0), ty)
        for row, (text, first, second) in enumerate((("Source corner (x, y)", self.x, self.y),
                                                     ("Size (width, height)", self.width, self.height),
                                                     ("Target corner (x, y)", self.target_x, self.target_y))):
            grid.addWidget(QLabel(text), row, 0)
            grid.addWidget(first, row, 1)
            grid.addWidget(second, row, 2)
        layout.addLayout(grid)
        reasons = region_import.parts(source, target)
        self.part_boxes = {}
        wanted = remembered.get("parts", dict.fromkeys(region_import.PARTS, True))
        for part in region_import.PARTS:
            box = QCheckBox(region_import.PART_LABELS[part])
            reason = reasons[part]
            box.setChecked(not reason and wanted.get(part, True))
            box.setEnabled(not reason)
            if reason:
                box.setToolTip(reason)
                box.setText(f"{region_import.PART_LABELS[part]} (unavailable: {reason})")
            self.part_boxes[part] = box
            layout.addWidget(box)
        form = QFormLayout()
        self.seam = QComboBox()
        for name in region_import.SEAMS:
            self.seam.addItem(name)
        self.seam.setCurrentText(remembered.get("seam", region_import.SEAMS[0]))
        form.addRow("Seam", self.seam)
        layout.addLayout(form)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.buttons = _buttons(self, layout)
        for box in self.part_boxes.values():
            box.toggled.connect(self._update)
        self._watch()
        self._update()

    def _boxes(self):
        return ((self.x, "Source x"), (self.y, "Source y"), (self.width, "Width"), (self.height, "Height"),
                (self.target_x, "Target x"), (self.target_y, "Target y"))

    def reason_now(self) -> str:
        reason = self.input_reason()
        if reason:
            return reason
        options = self.values()
        reason = region_import.rect_refusal(options, self.source, self.target_map)
        if not reason and not any(getattr(options, part) for part in region_import.PARTS):
            reason = "Choose at least one part to import"
        return reason

    def values(self) -> RegionOptions:
        parts = {part: box.isEnabled() and box.isChecked() for part, box in self.part_boxes.items()}
        x, y, width, height, tx, ty = (box.value() for box, _label in self._boxes())
        return RegionOptions((x, y, width, height), (tx, ty), seam=self.seam.currentText(), **parts)
