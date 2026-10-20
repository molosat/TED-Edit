"""Bespoke editors for Decals, Tracks and AI Zones, shared by both shells."""

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..controllers.features import ATLAS_CELLS, ATLAS_MISSING
from .bindings import Links

PICKER_WIDTH = 192


class DecalPicker(QWidget):
    """The decal atlas as a 4 x 4 grid; a click picks the column and row (H1).

    The editor's picker reads a loose TGA that a stock install lacks, so it is
    black; this one draws D_MASTER_DECAL from the game data, or an empty grid
    with the reason when the atlas is missing. The chosen cell is outlined in
    green, as the editor does (inventory §13)."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._image = None
        self._links = Links()
        self.setObjectName("decals.picker")
        self.setAccessibleName("Decal picker")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedSize(PICKER_WIDTH, PICKER_WIDTH)
        self._links.connect(controller.changed, self._changed)
        self._load_atlas()

    def release(self):
        self._links.release()

    def sizeHint(self):
        return QSize(PICKER_WIDTH, PICKER_WIDTH)

    def _changed(self, name):
        if name == "atlas":
            self._load_atlas()
        elif name in ("column", "row"):
            self.update()

    def _load_atlas(self):
        atlas = self.controller.atlas()
        self._image = None
        if atlas is not None:
            pixels = np.ascontiguousarray(atlas, dtype=np.uint8)
            self._image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                                 QImage.Format.Format_RGBA8888).copy()
        self.setToolTip("Click a cell to choose the decal texture" if self._image is not None else ATLAS_MISSING)
        self.update()

    def cell_at(self, x, y):
        size = self.width() / ATLAS_CELLS
        column, row = int(x // size), int(y // size)
        if 0 <= column < ATLAS_CELLS and 0 <= row < ATLAS_CELLS:
            return column, row
        return None

    def mousePressEvent(self, event):
        cell = self.cell_at(event.position().x(), event.position().y())
        if cell is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        self.choose(*cell)
        event.accept()

    def keyPressEvent(self, event):
        step = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}.get(event.key())
        if step is None:
            return super().keyPressEvent(event)
        column = min(max(0, (self.controller.get("column") or 0) + step[0]), ATLAS_CELLS - 1)
        row = min(max(0, (self.controller.get("row") or 0) + step[1]), ATLAS_CELLS - 1)
        self.choose(column, row)
        event.accept()

    def choose(self, column, row):
        self.controller.set("column", column)
        self.controller.set("row", row)

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = QRectF(0, 0, self.width(), self.height())
        painter.fillRect(rect, QColor(48, 48, 52))
        if self._image is not None:
            painter.drawImage(rect, self._image)
        size = self.width() / ATLAS_CELLS
        painter.setPen(QPen(QColor(0, 0, 0, 160), 1))
        for i in range(1, ATLAS_CELLS):
            painter.drawLine(int(i * size), 0, int(i * size), self.height())
            painter.drawLine(0, int(i * size), self.width(), int(i * size))
        column, row = self.controller.get("column") or 0, self.controller.get("row") or 0
        painter.setPen(QPen(QColor(0, 220, 0), 2))
        painter.drawRect(QRectF(column * size + 1, row * size + 1, size - 2, size - 2))
        painter.end()


def decal_picker(scope, key, setting, parent):
    """The BESPOKE entry for editor id decal_picker; released with its host scope."""
    picker = DecalPicker(scope._binder.registry.setting(key)[0], parent)

    def release(*_, destroyed=False):
        if release in scope._releases:
            scope._releases.discard(release)
            picker.release()
    scope._releases.add(release)
    picker.destroyed.connect(lambda *_: release(destroyed=True))
    return picker
