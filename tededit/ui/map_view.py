"""Stored-grid raster view and constant-size object markers."""

import math

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainterPath, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsView

from ..model import MapModel
from ..raster import RGBA, world_to_grid


class ObjectMarker(QGraphicsPathItem):
    def __init__(self, row: int, model: MapModel) -> None:
        obj = model.objects[row]
        path = QPainterPath()
        if obj.has_team_entry:
            path.addRect(-4, -4, 8, 8)
        else:
            path.addEllipse(-4, -4, 8, 8)
        heading = math.radians(obj.rotation[2])
        path.moveTo(0, 0)
        path.lineTo(11 * math.cos(heading), 11 * math.sin(heading))
        super().__init__(path)
        self.setData(0, row)
        self.setPos(*world_to_grid(*obj.position[:2]))
        self.setBrush(QColor("#f5a742" if obj.has_team_entry else "#e9eff7"))
        self.setPen(QPen(QColor("#20252d"), 1.5))
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setZValue(10)
        self.setToolTip(f"Object {obj.objectid} | 0x{obj.type_crc:08X}")

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: object) -> object:
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.setPen(QPen(QColor("#ffff00" if value else "#20252d"), 2.5 if value else 1.5))
            self.setZValue(11 if value else 10)
        return super().itemChange(change, value)


class MapView(QGraphicsView):
    cursor_moved = Signal(float, float)
    object_selected = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#30353d"))
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._content_rect = QRectF(-50, -50, 100, 100)
        self._pan_position = None
        self._raster = None
        self.markers: list[ObjectMarker] = []
        self.scene().selectionChanged.connect(self._selection_changed)

    def show_model(self, model: MapModel) -> None:
        self.markers = []
        self.scene().clear()
        self._raster = self.scene().addPixmap(QPixmap())
        for row in range(len(model.objects)):
            marker = ObjectMarker(row, model)
            self.scene().addItem(marker)
            self.markers.append(marker)
        if model.heights is not None:
            bounds = QRectF(0, 0, model.width, model.height)
        elif self.markers:
            positions = [marker.pos() for marker in self.markers]
            left, right = min(p.x() for p in positions), max(p.x() for p in positions)
            top, bottom = min(p.y() for p in positions), max(p.y() for p in positions)
            bounds = QRectF(left, top, max(right - left, 1), max(bottom - top, 1)).adjusted(-20, -20, 20, 20)
        else:
            bounds = QRectF(-50, -50, 100, 100)
        self.scene().setSceneRect(bounds)
        self._content_rect = bounds
        self._set_navigation_bounds()

    def _set_navigation_bounds(self) -> None:
        # Leave room to centre edge objects and to pan beyond the map when fitted.
        scale = self.transform().m11()
        margin = max(self._content_rect.width(), self._content_rect.height(),
                     self.viewport().width() / scale, self.viewport().height() / scale) * 2
        self.setSceneRect(self._content_rect.adjusted(-margin, -margin, margin, margin))

    def set_raster(self, rgba: RGBA) -> None:
        if self._raster is None:
            return
        data = np.ascontiguousarray(rgba)
        if data.size == 0:
            self._raster.setPixmap(QPixmap())
            return
        height, width, _ = data.shape
        image = QImage(data.data, width, height, data.strides[0], QImage.Format.Format_RGBA8888)
        self._raster.setPixmap(QPixmap.fromImage(image.copy()))

    def set_objects_visible(self, visible: bool, opacity: float) -> None:
        for marker in self.markers:
            marker.setVisible(visible)
            marker.setOpacity(opacity)

    def select_object(self, row: int) -> None:
        if 0 <= row < len(self.markers):
            self.scene().blockSignals(True)
            self.scene().clearSelection()
            marker = self.markers[row]
            marker.setSelected(True)
            self.scene().blockSignals(False)
            self.centerOn(marker.pos())

    def _selection_changed(self) -> None:
        for item in self.scene().selectedItems():
            if isinstance(item, ObjectMarker):
                self.object_selected.emit(item.data(0))
                break

    def fit(self) -> None:
        self.fitInView(self._content_rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._set_navigation_bounds()

    def wheelEvent(self, event: QWheelEvent) -> None:
        before = self.mapToScene(event.position().toPoint())
        factor = 1.2 ** (event.angleDelta().y() / 120)
        scale = self.transform().m11()
        target = min(256.0, max(0.02, scale * factor))
        self.scale(target / scale, target / scale)
        self._set_navigation_bounds()
        after = self.mapToScene(event.position().toPoint())
        delta = after - before
        self.translate(delta.x(), delta.y())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_position is not None:
            delta = event.position() - self._pan_position
            self._pan_position = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(delta.y()))
        point = self.mapToScene(event.position().toPoint())
        self.cursor_moved.emit(point.x(), point.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan_position = None
            self.unsetCursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)
