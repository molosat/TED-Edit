"""Whole-map transform parameters and editor behaviour notes."""

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QLabel, QSpinBox, QVBoxLayout, QWidget,
)


from .. import kernel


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


class ResizeMapDialog(QDialog):
    def __init__(self, width: int, height: int, parent: QWidget | None = None,
                 *, space: bool = False) -> None:
        super().__init__(parent)
        self.space: bool = space
        self.setWindowTitle("Resize Map")
        layout = QVBoxLayout(self)
        if space:
            self._build_space(layout, width, height)
            return
        layout.addWidget(QLabel(
            f"Current size: {(width - 1) / 31:g} × {(height - 1) / 31:g} patches "
            f"({width} × {height} vertices)"))
        form = QFormLayout()
        self.width_patches, self.height_patches = QSpinBox(), QSpinBox()
        for spin, vertices in ((self.width_patches, width), (self.height_patches, height)):
            spin.setRange(1, kernel.LAND_PATCH_LIMIT)
            spin.setValue(round((vertices - 1) / 31))
        form.addRow("Width (patches)", self.width_patches)
        form.addRow("Height (patches)", self.height_patches)
        layout.addLayout(form)
        self.result_size = QLabel()
        layout.addWidget(self.result_size)
        self.width_patches.valueChanged.connect(self._update_size)
        self.height_patches.valueChanged.connect(self._update_size)
        self._update_size()
        note = QLabel("Grows or shrinks from the bottom-left corner like Petroglyph's editor. "
                      "Objects and AI zones keep their positions even outside a smaller map. Undo reverts it.")
        note.setWordWrap(True)
        layout.addWidget(note)
        _buttons(self, layout)

    def _build_space(self, layout: QVBoxLayout, width: int, height: int) -> None:
        form: QFormLayout = QFormLayout()
        self.width_patches, self.height_patches = QSpinBox(), QSpinBox()
        for name, spin, extent in (("Width", self.width_patches, width), ("Height", self.height_patches, height)):
            spin.setRange(kernel.SPACE_MIN_EXTENT_WORLD_UNITS, kernel.SPACE_MAX_EXTENT_WORLD_UNITS)
            spin.setSingleStep(kernel.SPACE_MIN_EXTENT_WORLD_UNITS)
            spin.setValue(extent)
            form.addRow(name + " (world units)", spin)
        layout.addLayout(form)
        note: QLabel = QLabel("Resizes around the map centre while preserving playable edge insets. "
                              "Objects keep their positions. Undo reverts it.")
        note.setWordWrap(True)
        layout.addWidget(note)
        _buttons(self, layout)

    def _update_size(self) -> None:
        width = 31 * self.width_patches.value() + 1
        height = 31 * self.height_patches.value() + 1
        self.result_size.setText(f"Result: {width} × {height} vertices; "
                                 f"{width * 20} × {height * 20} world units")
