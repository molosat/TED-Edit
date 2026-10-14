"""Native child HWND hosting the optional D3D9 renderer."""

import math
from time import monotonic

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QWidget

from ..d3d.camera import look_at_rh, orbit_eye, perspective_fov_rh
from ..d3d.renderer import Renderer


class D3DView(QWidget):
    """Orbit with left drag, zoom with the wheel. All native calls stay in Qt."""

    failed = Signal(str)
    frame_rate = Signal(float)
    frame_status = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        for attribute in (Qt.WidgetAttribute.WA_NativeWindow,
                          Qt.WidgetAttribute.WA_PaintOnScreen,
                          Qt.WidgetAttribute.WA_NoSystemBackground,
                          Qt.WidgetAttribute.WA_OpaquePaintEvent):
            self.setAttribute(attribute)
        self.setMinimumSize(160, 120)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.renderer = None
        self.draw_list = []
        self.initialize_renderer = None
        self.before_render = None
        self.target = np.zeros(3, dtype=np.float32)
        self.yaw, self.pitch, self.distance = -math.pi / 2, math.radians(55), 500.0
        self._radius = 100.0
        self._mouse = None
        self._failed = False
        self._frames = 0
        self._fps_start = monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self.render)
        # The top-level close can destroy the child without sending it closeEvent.
        QApplication.instance().aboutToQuit.connect(self.cleanup)

    def paintEngine(self):
        return None

    def paintEvent(self, event):
        # D3D owns the surface; no QPainter may target this QWidget.
        pass

    def _pixel_size(self):
        ratio = self.devicePixelRatioF()
        return max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio))

    def frame_bounds(self, bounds):
        bounds = np.asarray(bounds, dtype=np.float32)
        self.target = bounds.mean(axis=0)
        self._radius = max(float(np.linalg.norm(bounds[1] - bounds[0])) / 2, 20.0)
        self.distance = self._radius / math.sin(math.radians(55) / 2) * 1.2

    def camera_matrices(self):
        eye = orbit_eye(self.target, self.yaw, self.pitch, self.distance)
        view = look_at_rh(eye, self.target, (0, 0, 1))
        width, height = self._pixel_size()
        projection = perspective_fov_rh(math.radians(55), width / height, 1.0, 10000.0)
        return eye, view, projection

    def showEvent(self, event):
        super().showEvent(event)
        if self._failed:
            return
        try:
            if self.renderer is None:
                self.renderer = Renderer(int(self.winId()), *self._pixel_size())
                if self.initialize_renderer is not None:
                    self.initialize_renderer(self.renderer)
            self._frames, self._fps_start = 0, monotonic()
            self._timer.start()
        except Exception as exc:
            self._fail(exc)

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.renderer is not None:
            try:
                self.renderer.resize(*self._pixel_size())
            except Exception as exc:
                self._fail(exc)

    def render(self):
        if self.renderer is None or not self.isVisible() or self._failed:
            return
        try:
            if self.before_render is not None:
                self.before_render(self.renderer)
            rendered = self.renderer.render(0.12, 0.16, 0.20, self.draw_list)
            self._frames += int(rendered)
            self.frame_status.emit("Presented" if rendered else f"Frame skipped: {self.renderer.last_error()}")
            elapsed = monotonic() - self._fps_start
            if elapsed >= 1.0:
                self.frame_rate.emit(self._frames / elapsed)
                self._frames, self._fps_start = 0, monotonic()
        except Exception as exc:
            self._fail(exc)

    def _fail(self, exc):
        self._failed = True
        self.cleanup()
        self.failed.emit(str(exc))

    def cleanup(self):
        self._timer.stop()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def closeEvent(self, event):
        self.cleanup()
        super().closeEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._mouse = event.position()
            self.setFocus()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mouse is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.position() - self._mouse
            self._mouse = event.position()
            self.yaw -= delta.x() * 0.008
            self.pitch = float(np.clip(self.pitch + delta.y() * 0.008,
                                       math.radians(5), math.radians(89)))
            event.accept()

    def mouseReleaseEvent(self, event):
        self._mouse = None
        event.accept()

    def wheelEvent(self, event):
        self.distance = float(np.clip(self.distance * math.exp(-event.angleDelta().y() / 120 * 0.15),
                                      self._radius * 0.05, self._radius * 100))
        event.accept()
