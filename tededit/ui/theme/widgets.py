"""Custom-painted Modern widgets used by the Phase 1 shell."""

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QWidget

from . import tokens as tk


def _tokens(widget):
    # style() is Qt's stylesheet wrapper under a sheet, so read the variant property.
    return tk.tokens(widget.property("tedThemeVariant") or "dark")


class RailButton(QAbstractButton):
    """A 56 px rail entry: a two-letter mark, the active bar, a deferred dot."""

    def __init__(self, name, key, parent=None):
        super().__init__(parent)
        self.name, self.key = name, key
        self.deferred = False
        self.setCheckable(True)
        self.setToolTip(f"{name} ({key})" if key else name)
        self.setAccessibleName(name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setObjectName(f"rail{name.replace(' ', '')}")

    def sizeHint(self):
        return QSize(tk.RAIL_WIDTH, 48)

    def paintEvent(self, event):
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(t.spacing[2], t.spacing[1], -t.spacing[2], -t.spacing[1])
        fill = p.rail_active if self.isChecked() or self.underMouse() else p.rail
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(rect, t.radii["medium"], t.radii["medium"])
        if self.isChecked():
            painter.setBrush(QColor(p.accent))
            painter.drawRect(QRectF(0, rect.top() + 6, 3, rect.height() - 12))
        if self.hasFocus():
            painter.setPen(QPen(QColor(p.focus), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, t.radii["medium"], t.radii["medium"])
        font = QFont(t.font_family)
        font.setPixelSize(t.type_scale["title"])
        painter.setFont(font)
        painter.setPen(QColor(p.text if self.isEnabled() else p.text_muted))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.name[:2])
        if self.deferred:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.warning))
            painter.drawEllipse(QRectF(rect.right() - 8, rect.top() + 3, 5, 5))
        painter.end()


class StatusStrip(QWidget):
    """The Modern status bar: ordered text segments painted in one row."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.segments = {}
        self.setObjectName("modernStatus")

    def set_segment(self, key, text):
        self.segments[key] = text
        self.update()

    def segment(self, key):
        return self.segments.get(key, "")

    def sizeHint(self):
        return QSize(400, tk.STATUS_HEIGHT)

    def minimumSizeHint(self):
        return QSize(0, tk.STATUS_HEIGHT)

    def paintEvent(self, event):
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(p.surface))
        painter.setPen(QColor(p.border))
        painter.drawLine(0, 0, self.width(), 0)
        font = QFont(t.font_family)
        font.setPixelSize(t.type_scale["caption"])
        painter.setFont(font)
        painter.setPen(QColor(p.text_muted))
        x = t.spacing[4]
        for text in self.segments.values():
            if not text:
                continue
            width = painter.fontMetrics().horizontalAdvance(text)
            painter.drawText(x, 0, width, self.height(), Qt.AlignmentFlag.AlignVCenter, text)
            x += width + t.spacing[6]
        painter.end()
