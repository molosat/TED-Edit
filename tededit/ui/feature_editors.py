"""Bespoke editors for Decals, Tracks and AI Zones, shared by both shells."""

from functools import partial

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QLabel, QSizePolicy, QTableWidget, QTableWidgetItem,
                               QToolButton, QVBoxLayout, QWidget)

from ..controllers.features import ATLAS_CELLS, ATLAS_MISSING, FeatureController
from .bindings import Links

PICKER_WIDTH = 192
BAR_RECORD_WIDTH_CHARACTERS = 12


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
            self._image = _rgba_image(atlas)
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


def _rgba_image(pixels):
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    return QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                  QImage.Format.Format_RGBA8888).copy()


def _labels(combo):
    return [combo.itemText(i) for i in range(combo.count())]


class FeatureRecordList(QWidget):
    """The family's records with the controller's notice below (H1, H10, H18).
    Choosing one selects it in every view, as the Legacy dock's list does."""

    def __init__(self, controller: FeatureController, parent: QWidget | None = None, *, compact: bool = False) -> None:
        super().__init__(parent)
        self.controller = controller
        self._links = Links()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox(self)
        self.combo.setAccessibleName(f"{controller.title} list")
        layout.addWidget(self.combo)
        self.notice: QLabel | None = None
        if compact:
            self.combo.setMinimumContentsLength(BAR_RECORD_WIDTH_CHARACTERS)
            self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        else:
            self.notice = QLabel(self)
            self.notice.setWordWrap(True)
            self.notice.setProperty("role", "muted")
            layout.addWidget(self.notice)
        self.setFocusProxy(self.combo)
        self.combo.activated.connect(self._activated)
        self._links.connect(controller.record_loaded, self.sync)
        self._links.connect(controller.availability_changed, self.sync)
        self.sync()

    def release(self):
        self._links.release()

    def sync(self) -> None:
        labels = self.controller.labels()
        blocked = self.combo.blockSignals(True)
        if _labels(self.combo) != labels:
            self.combo.clear()
            self.combo.addItems(labels)
        self.combo.setCurrentIndex(self.controller.record)
        self.combo.setEnabled(bool(labels))
        self.combo.setToolTip(self.controller.error())
        self.combo.blockSignals(blocked)
        if self.notice is not None:
            notice: str = self.controller.notice().strip()
            self.notice.setText(notice)
            self.notice.setVisible(bool(notice))

    def _activated(self, index):
        self.controller.choose(index)


class TrackPoints(QWidget):
    """The current track's control points; choosing one selects it in every view."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._links = Links()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox(self)
        self.combo.setAccessibleName("Current control point")
        layout.addWidget(self.combo)
        self.setFocusProxy(self.combo)
        self.combo.activated.connect(self._activated)
        self._links.connect(controller.record_loaded, self.sync)
        self._links.connect(controller.availability_changed, self.sync)
        self.sync()

    def release(self):
        self._links.release()

    def sync(self):
        record = self.controller.current()
        labels = [str(i) for i in range(len(record.points))] if record else []
        blocked = self.combo.blockSignals(True)
        if _labels(self.combo) != labels:
            self.combo.clear()
            self.combo.addItems(labels)
        self.combo.setCurrentIndex(self.controller.point)
        self.combo.setEnabled(bool(labels))
        self.combo.blockSignals(blocked)

    def _activated(self, index):
        self.controller.choose_point(index)


class ZoneHints(QTableWidget):
    """The selected zone's hints; choosing a row loads its token and value."""

    def __init__(self, controller, parent=None):
        super().__init__(0, 2, parent)
        self.controller = controller
        self._links = Links()
        self.setAccessibleName("Zone hints")
        self.setHorizontalHeaderLabels(["Hint Token", "Hint Value"])
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setTabKeyNavigation(False)   # read-only rows: Tab leaves the table (arrows move rows)
        self.horizontalHeader().setStretchLastSection(True)
        self.setMinimumHeight(120)
        self.currentCellChanged.connect(self._row_changed)
        self._links.connect(controller.record_loaded, self.sync)
        self._links.connect(controller.availability_changed, self.sync)
        self.sync()

    def release(self):
        self._links.release()

    def sync(self):
        record = self.controller.current()
        hints = tuple(record.hints) if record is not None else ()
        blocked = self.blockSignals(True)
        if self.rowCount() != len(hints) or any(
                self.item(row, 0) is None or self.item(row, 0).text() != str(token)
                or self.item(row, 1).text() != str(value) for row, (token, value) in enumerate(hints)):
            self.setRowCount(len(hints))
            for row, hint in enumerate(hints):
                for column, value in enumerate(hint):
                    self.setItem(row, column, QTableWidgetItem(str(value)))
        if 0 <= self.controller.hint < len(hints):
            self.setCurrentCell(self.controller.hint, 0)
        else:
            self.clearSelection()
        self.blockSignals(blocked)

    def _row_changed(self, row, *_):
        if row >= 0:
            self.controller.set("hints", row)


class DecalCell(QToolButton):
    """The context bar's view of the chosen atlas cell; a click opens the
    picker in Tool Details."""
    details_requested = Signal(str)

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._links = Links()
        self.setObjectName("decals.picker")
        self.setAccessibleName("Decal texture")
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setIconSize(QSize(24, 24))
        self.clicked.connect(self._request_details)
        self._links.connect(controller.changed, self._changed)
        self.sync()

    def _request_details(self, _checked=False):
        self.details_requested.emit("decals.picker")

    def release(self):
        self._links.release()

    def _changed(self, name):
        if name in ("column", "row", "atlas"):
            self.sync()

    def sync(self):
        column, row = self.controller.get("column") or 0, self.controller.get("row") or 0
        cell = self.controller.atlas_cell(column, row)
        self.setText(f"Decal {column},{row}")
        if cell is None:
            self.setIcon(QIcon())
            self.setToolTip(ATLAS_MISSING)
        else:
            self.setIcon(QIcon(QPixmap.fromImage(_rgba_image(cell))))
            self.setToolTip("Choose the decal texture in Tool Details")


def _scoped(cls):
    """A BESPOKE builder for an editor bound to its controller: it is
    registered for its key and released with its host scope or when it dies."""
    def build(scope, key, setting, parent):
        editor = cls(scope._binder.registry.setting(key)[0], parent)
        scope.register_editor(key, editor)

        def release(*_, destroyed=False):
            if release in scope._releases:
                scope._releases.discard(release)
                editor.release()
        scope._releases.add(release)
        editor.destroyed.connect(lambda *_: release(destroyed=True))
        return editor
    return build


class MeasureSegments(QTableWidget):
    """The Measure tool's read-only segment table (W2): every segment's
    length, cells, draped length, rise, grade and steepest slope, and the
    total. Both shells show it."""

    def __init__(self, controller, parent=None):
        from ..measure import TABLE_COLUMNS
        super().__init__(0, len(TABLE_COLUMNS), parent)
        self.controller = controller
        self._rows = None
        self._links = Links()
        self.setObjectName("measure.segments")
        self.setAccessibleName("Measured segments")
        self.setHorizontalHeaderLabels(list(TABLE_COLUMNS))
        self.verticalHeader().hide()
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setTabKeyNavigation(False)
        self.horizontalHeader().setStretchLastSection(True)
        self.setMinimumHeight(120)
        self._links.connect(controller.points_changed, self.sync)
        self.sync()

    def release(self):
        self._links.release()

    def sync(self):
        rows = self.controller.table()
        if rows == self._rows:
            return
        self._rows = rows
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(r, c, item)


decal_picker = _scoped(DecalPicker)
decal_cell = _scoped(DecalCell)
feature_record = _scoped(FeatureRecordList)
compact_feature_record = _scoped(partial(FeatureRecordList, compact=True))
track_points = _scoped(TrackPoints)
zone_hints = _scoped(ZoneHints)
measure_segments = _scoped(MeasureSegments)
