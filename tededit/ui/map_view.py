"""Stored-grid raster view and constant-size object markers."""

import math

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QWheelEvent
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
        self.setData(1, obj)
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
    stroke_started = Signal(float, float)
    stroke_moved = Signal(float, float)
    stroke_finished = Signal()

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
        self._outline = None
        self._brush = None
        self._drawing = False
        self._cursor_point = None
        self.markers: list[ObjectMarker] = []
        self.scene().selectionChanged.connect(self._selection_changed)

    def show_model(self, model: MapModel) -> None:
        self.markers = []
        self.scene().clear()
        self._raster = self.scene().addPixmap(QPixmap())
        self._outline = QGraphicsPathItem()
        pen = QPen(QColor("white"), 1)
        pen.setCosmetic(True)
        self._outline.setPen(pen)
        self._outline.setZValue(20)
        self._outline.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene().addItem(self._outline)
        self.set_brush(self._brush)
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

    def set_brush(self, brush) -> None:
        self._brush = brush
        if self._outline is None:
            return
        self._outline.setVisible(brush is not None and self._cursor_point is not None)
        if brush is not None:
            radius = brush.radius / 20
            path = QPainterPath()
            if brush.shape == "circle":
                path.addEllipse(-radius, -radius, radius * 2, radius * 2)
            else:
                path.addRect(-radius, -radius, radius * 2, radius * 2)
            self._outline.setPath(path)

    def set_type_names(self, names) -> None:
        for marker in self.markers:
            obj = marker.data(1)
            marker.setToolTip(f"Object {obj.objectid} | {names.get(obj.type_crc, f'0x{obj.type_crc:08X}')}")

    def _set_navigation_bounds(self) -> None:
        # Leave room to centre edge objects and to pan beyond the map when fitted.
        scale = self.transform().m11()
        margin = max(self._content_rect.width(), self._content_rect.height(),
                     self.viewport().width() / scale, self.viewport().height() / scale) * 2
        self.setSceneRect(self._content_rect.adjusted(-margin, -margin, margin, margin))

    def set_raster(self, rgba: RGBA, window=None) -> None:
        if self._raster is None:
            return
        data = np.ascontiguousarray(rgba)
        if data.size == 0:
            self._raster.setPixmap(QPixmap())
            return
        height, width, _ = data.shape
        image = QImage(data.data, width, height, data.strides[0], QImage.Format.Format_RGBA8888)
        if window is None:
            self._raster.setPixmap(QPixmap.fromImage(image.copy()))
        else:
            pixmap = self._raster.pixmap()
            painter = QPainter(pixmap)
            # Source composition also replaces pixels when all layers are off.
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.drawImage(window[1].start, window[0].start, image)
            painter.end()
            self._raster.setPixmap(pixmap)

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
            if self._drawing:
                self._drawing = False
                self.stroke_finished.emit()
            self._pan_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        elif event.button() == Qt.MouseButton.LeftButton and self._brush is not None:
            self.setFocus()
            self._drawing = True
            point = self.mapToScene(event.position().toPoint())
            self.stroke_started.emit(point.x(), point.y())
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
        self._cursor_point = point
        if self._outline is not None:
            self._outline.setPos(point)
            self._outline.setVisible(self._brush is not None)
        self.cursor_moved.emit(point.x(), point.y())
        if self._drawing and self._pan_position is None:
            self.stroke_moved.emit(point.x(), point.y())
            event.accept()
        elif self._pan_position is not None:
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            point = self.mapToScene(event.position().toPoint())
            self.stroke_moved.emit(point.x(), point.y())
            self._drawing = False
            self.stroke_finished.emit()
            event.accept()
        elif event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan_position = None
            self.unsetCursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self._cursor_point = None
        if self._outline is not None:
            self._outline.hide()
        super().leaveEvent(event)
