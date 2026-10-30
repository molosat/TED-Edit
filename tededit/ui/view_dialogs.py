"""View dialogs (Phase 8 X8): the custom grid's units and the reference
image's placement. Every number is a transfer_dialogs.NumberBox in a
_CheckedDialog: the text is the only state, OK is gated on the live text,
nothing is corrected, and the C locale is used."""

from __future__ import annotations

from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout

from .transfer_dialogs import NumberBox, _buttons, _CheckedDialog

GRID_UNITS_RANGE = (1.0, 100000.0)


class GridUnitsDialog(_CheckedDialog):
    """View > Grid > Custom grid...: the custom grid's step in world units."""

    def __init__(self, units, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom grid")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.units_box = NumberBox("decimal", *GRID_UNITS_RANGE, units, decimals=1)
        form.addRow("Grid every (world units)", self.units_box)
        layout.addLayout(form)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.buttons = _buttons(self, layout)
        self._watch()
        self._update()

    def _boxes(self):
        return ((self.units_box, "Grid every"),)

    def units(self) -> float | None:
        return self.units_box.value()


WORLD_RANGE = (-1000000.0, 1000000.0)
SCALE_RANGE = (0.001, 1000.0)
ROTATION_RANGE = (-360.0, 360.0)


class ReferenceDialog(_CheckedDialog):
    """View > Reference image > Place reference image...: the centre in
    world units, the scale in world units per source pixel, the rotation
    in degrees counter-clockwise and the opacity in percent. A box whose
    text is not edited keeps the recorded number exactly."""

    def __init__(self, placement, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Place reference image")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.x_box = NumberBox("world", *WORLD_RANGE, placement.x)
        self.y_box = NumberBox("world", *WORLD_RANGE, placement.y)
        self.scale_box = NumberBox("decimal", *SCALE_RANGE, placement.scale, decimals=3)
        self.rotation_box = NumberBox("decimal", *ROTATION_RANGE, placement.rotation, decimals=1)
        self.opacity_box = NumberBox("int", 0, 100, round(placement.opacity * 100))
        for label, box in (("Centre x", self.x_box), ("Centre y", self.y_box),
                           ("Scale (world units per pixel)", self.scale_box),
                           ("Rotation (degrees)", self.rotation_box), ("Opacity (%)", self.opacity_box)):
            form.addRow(label, box)
        layout.addLayout(form)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.buttons = _buttons(self, layout)
        recorded = (placement.x, placement.y, placement.scale, placement.rotation, round(placement.opacity * 100))
        self._initial = [(box, box.lineEdit().text(), value) for box, value in zip(self._ordered(), recorded)]
        self._watch()
        self._update()

    def _ordered(self):
        return (self.x_box, self.y_box, self.scale_box, self.rotation_box, self.opacity_box)

    def _boxes(self):
        return ((self.x_box, "Centre x"), (self.y_box, "Centre y"), (self.scale_box, "Scale"),
                (self.rotation_box, "Rotation"), (self.opacity_box, "Opacity"))

    def values(self):
        """(x, y, scale, rotation, opacity percent), or None while any box
        does not hold a number in its range."""
        found = []
        for box, text, recorded in self._initial:
            value = box.value()
            if value is None:
                return None
            found.append(recorded if box.lineEdit().text() == text else value)
        return tuple(found)
