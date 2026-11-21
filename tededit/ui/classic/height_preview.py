"""Asynchronous greyscale height preview; camera changes only repaint its marker.
No terrain rendering or normalization runs while switching tool pages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPaintEvent, QMouseEvent
from PySide6.QtWidgets import QWidget

from ...d3d.camera import EditorCamera, LookThroughCamera
from ..bindings import Links
from ..timers import call_later

if TYPE_CHECKING:
    from .pane import ClassicPage
    from ..shells.legacy import LegacyShell
    from ...document import MapDocument

PREVIEW_WIDTH_PX = round(241 / 1.5)
PREVIEW_HEIGHT_PX = round(230 / 1.5)
GREY_MAX = 255
MARKER_SIZE_PX = 3
CELL_SIZE_WORLD_UNITS = 20


@dataclass(frozen=True)
class PreviewKey:
    document: MapDocument
    revision: int
    reference_range: tuple[float, float]


class PreviewSignals(QObject):
    # The worker delivers an owned image; HeightPreview accepts only its current revision.
    rendered = Signal(object, object)


class HeightPreviewJob(QRunnable):
    def __init__(self, heights: np.ndarray, key: PreviewKey, signals: PreviewSignals) -> None:
        super().__init__()
        self.heights: np.ndarray = heights
        self.key: PreviewKey = key
        self.signals: PreviewSignals = signals

    def run(self) -> None:
        heights: np.ndarray = np.nan_to_num(self.heights.astype(float))
        low, high = self.key.reference_range
        span: float = high - low
        grey: np.ndarray = np.ascontiguousarray(np.flipud((heights - low) / (span or 1) * GREY_MAX), dtype=np.uint8)
        image: QImage = QImage(grey.data, grey.shape[1], grey.shape[0], grey.strides[0], QImage.Format.Format_Grayscale8).copy()
        self.signals.rendered.emit(self.key, image)


class HeightPreview(QWidget):
    def __init__(self, page: ClassicPage | None, parent: QWidget, controllers: object = None) -> None:
        super().__init__(parent)
        self.page: ClassicPage | None = page
        self.controllers = controllers if controllers is not None else page.pane.shell.window.controllers
        self.window_host = self.controllers.host
        self.setMinimumSize(PREVIEW_WIDTH_PX, PREVIEW_HEIGHT_PX)
        self.image: QImage = QImage()
        self._key: PreviewKey | None = None
        self._job: HeightPreviewJob | None = None
        self._camera: EditorCamera | LookThroughCamera | None = getattr(self.window_host.terrain_view, "effective_camera", None)
        self._links: Links = Links()
        self.camera_links: Links = Links()
        self._released = False
        self._scheduled = False
        self.signals: PreviewSignals = PreviewSignals()
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.camera_links.connect(self.window_host.view_host.camera_changed, self._on_view_host_camera_changed)
        self._links.connect(self.signals.rendered, self._on_preview_rendered)

    def refresh(self) -> None:
        self._camera = getattr(self.window_host.terrain_view, "effective_camera", None)
        if not self._scheduled:
            self._scheduled = True
            call_later(0, self, self._render_current_revision)

    def _render_current_revision(self) -> None:
        self._scheduled = False
        shell = self.window_host.shell
        if self._released:
            return
        if getattr(shell, "_parked", False) or self.window_host.interface_switcher.pending is not None:
            return
        document: MapDocument | None = self.controllers.session.map_document
        if document is None or document.heights is None:
            self._key = None
            self.image = QImage()
            self.update()
            return
        key: PreviewKey = PreviewKey(document, document.revision, document.height_reference_range)
        if key == self._key:
            return
        self._key = key
        self._job = HeightPreviewJob(document.heights.copy(), key, self.signals)
        QThreadPool.globalInstance().start(self._job)

    def _on_preview_rendered(self, key: PreviewKey, image: QImage) -> None:
        if key == self._key:
            self.image = image
            self.update()

    def _on_view_host_camera_changed(self, camera: EditorCamera | LookThroughCamera) -> None:
        self._camera = camera
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        document: MapDocument | None = self.controllers.session.map_document
        if event.button() != Qt.MouseButton.LeftButton or document is None or document.heights is None:
            return
        x_ratio: float = min(1.0, max(0.0, event.position().x() / max(1, self.width()-1)))
        y_ratio: float = 1.0-min(1.0, max(0.0, event.position().y() / max(1, self.height()-1)))
        self.controllers.camera.centre_on(x_ratio*(document.width-1)*CELL_SIZE_WORLD_UNITS,
                                         y_ratio*(document.height-1)*CELL_SIZE_WORLD_UNITS)
        self.refresh()
        event.accept()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        painter.fillRect(self.rect(), QColor("black"))
        if not self.image.isNull():
            painter.drawImage(self.rect(), self.image)
            target: tuple[float, float, float] = tuple(self._camera.target) if self._camera is not None else (0., 0., 0.)
            assert self._key is not None
            document: MapDocument = self._key.document
            rows: int
            columns: int
            rows, columns = document.heights.shape
            x_px: int = round(target[0] / (max(1, columns - 1) * CELL_SIZE_WORLD_UNITS) * self.width())
            y_px: int = round((1 - target[1] / (max(1, rows - 1) * CELL_SIZE_WORLD_UNITS)) * self.height())
            painter.fillRect(max(0, min(self.width() - MARKER_SIZE_PX, x_px)),
                max(0, min(self.height() - MARKER_SIZE_PX, y_px)), MARKER_SIZE_PX, MARKER_SIZE_PX, QColor("yellow"))
        painter.end()

    def release(self) -> None:
        self._released = True
        self.camera_links.release()
        self._links.release()
