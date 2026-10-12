"""Whole-map transform parameters and editor behaviour notes."""

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QLabel, QSpinBox, QVBoxLayout,
)


def _buttons(dialog, layout):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)


class ShiftMapDialog(QDialog):
    def __init__(self, grid_size, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Shift Map")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.dx, self.dy = QSpinBox(), QSpinBox()
        for spin in (self.dx, self.dy):
            spin.setRange(-grid_size, grid_size)
            spin.setSuffix(" vertices")
        form.addRow("Shift x", self.dx)
        form.addRow("Shift y", self.dy)
        layout.addLayout(form)
        self.move_tracks = QCheckBox("Move tracks")
        self.move_decals = QCheckBox("Move decals")
        layout.addWidget(self.move_tracks)
        layout.addWidget(self.move_decals)
        note = QLabel("One vertex is 20 world units. Terrain and hint cells wrap around. "
                      "Petroglyph's editor leaves tracks and decals in place; moving them is a TED-Edit extra.")
        note.setWordWrap(True)
        layout.addWidget(note)
        _buttons(self, layout)


class RotateMapDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Rotate Map")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.angle = QDoubleSpinBox()
        self.angle.setDecimals(1)
        self.angle.setRange(.1, 359.9)
        self.angle.setSingleStep(.5)
        self.angle.setValue(90.)
        self.angle.setSuffix(" degrees")
        form.addRow("Angle", self.angle)
        layout.addLayout(form)
        warning = QLabel("Rotation is lossy: terrain is resampled, passability is regenerated from slope, "
                         "objects near the edge are deleted, and lighting is re-baked. "
                         "Hints, tracks and decals stay in place. Undo reverts the rotation.")
        warning.setWordWrap(True)
        layout.addWidget(warning)
        _buttons(self, layout)
