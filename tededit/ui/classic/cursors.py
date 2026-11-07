"""Original code-drawn Legacy tool cursors; no source-editor art is used.
Rasterisation is cached per device ratio outside timed shell transactions.
"""

from functools import lru_cache

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QCursor, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

CURSOR_SIZE_PX = 32
CURSOR_HOTSPOTS_PX = {"raise": (14, 3), "lower": (14, 29), "brush": (4, 27), "bucket": (5, 16)}
OUTLINE_WIDTH_PX = 3.5
INK_WIDTH_PX = 1.5
# Coordinates are independent drawings in a logical 32 px square.
ARROW_POINTS_PX = ((9, 25), (9, 13), (4, 13), (14, 3), (24, 13), (19, 13), (19, 25))
BRUSH_POINTS_PX = ((4, 27), (6, 18), (20, 4), (25, 9), (11, 23))
BUCKET_POINTS_PX = ((5, 16), (15, 6), (26, 17), (16, 27))
BUCKET_HANDLE_PX = ((9, 12), (6, 6), (11, 3), (20, 12))


@lru_cache(maxsize=None)
def rasterise_legacy_cursors(device_ratio: float) -> dict[str, QCursor]:
    cursors: dict[str, QCursor] = {}
    for name in CURSOR_HOTSPOTS_PX:
        pixmap: QPixmap = QPixmap(round(CURSOR_SIZE_PX * device_ratio), round(CURSOR_SIZE_PX * device_ratio))
        pixmap.setDevicePixelRatio(device_ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter: QPainter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        points: tuple[tuple[int, int], ...] = ARROW_POINTS_PX
        if name == "lower":
            points = tuple((x, CURSOR_SIZE_PX - y) for x, y in ARROW_POINTS_PX)
        elif name == "brush":
            points = BRUSH_POINTS_PX
        elif name == "bucket":
            points = BUCKET_POINTS_PX
        path: QPainterPath = QPainterPath()
        path.addPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
        path.closeSubpath()
        if name == "bucket":
            path.moveTo(QPointF(*BUCKET_HANDLE_PX[0]))
            for point in BUCKET_HANDLE_PX[1:]:
                path.lineTo(QPointF(*point))
        # A white halo keeps the black silhouette legible over any terrain.
        painter.setBrush(QColor("white"))
        painter.setPen(QPen(QColor("white"), OUTLINE_WIDTH_PX))
        painter.drawPath(path)
        painter.setPen(QPen(QColor("black"), INK_WIDTH_PX))
        painter.drawPath(path)
        painter.end()
        cursors[name] = QCursor(pixmap, *CURSOR_HOTSPOTS_PX[name])
    return cursors
