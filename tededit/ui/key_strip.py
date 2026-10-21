"""The cinematic key-tick strip under the timeline (Phase 5 M1, I2; inventory §7.2).

A black band with a 2 px tick per key of the current track in the track's
colour and a green line at the current frame; a click jumps to that frame.
The horizontal form follows the slider; the editor's strip is vertical.
"""

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

# Inventory §7.2 brushes (BGR converted): Camera, Target, Events, FOV, Roll, Shake, Fog.
TRACK_COLOURS = {0: "#0000FF", 1: "#FF0000", 2: "#FFFF00", 3: "#00FFFF", 6: "#7F3F7F", 8: "#7F7F7F"}
EVENT_COLOUR = "#FFFFFF"
FRAME_COLOUR = "#00FF00"
STRIP_HEIGHT = 14


class KeyStrip(QWidget):
    frame_clicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("keyStrip")
        self.setFixedHeight(STRIP_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)   # Tab reaches it; Left/Right/Home/End step frames
        self._low, self._high = 0, 600
        self._keys = ()
        self._colour = QColor(TRACK_COLOURS[0])
        self._frame = 0

    def set_range(self, low, high):
        low, high = int(low), int(high)
        if high <= low:
            high = low + 1
        if (low, high) != (self._low, self._high):
            self._low, self._high = low, high
            self.update()

    def set_keys(self, frames, colour):
        frames = tuple(int(f) for f in frames)
        colour = QColor(colour)
        if frames != self._keys or colour != self._colour:
            self._keys, self._colour = frames, colour
            self.update()

    def set_frame(self, frame):
        frame = int(frame)
        if frame != self._frame:
            self._frame = frame
            self.update()

    @property
    def range(self):
        return self._low, self._high

    @property
    def keys(self):
        return self._keys

    @property
    def colour(self):
        return QColor(self._colour)

    def tick_x(self, frame):
        """The x pixel of a frame: (frame - low) / (high - low) across the width."""
        span = self._high - self._low
        return int(round((frame - self._low) / span * max(1, self.width() - 1)))

    def frame_at(self, x):
        span = self._high - self._low
        frame = self._low + round(x / max(1, self.width() - 1) * span)
        return max(self._low, min(self._high, int(frame)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("black"))
        height = self.height()
        for frame in self._keys:
            x = self.tick_x(frame)
            painter.fillRect(QRect(x, 0, 2, height), self._colour)
        x = self.tick_x(self._frame)
        if 0 <= x < self.width():
            painter.fillRect(QRect(x, 0, 1, height), QColor(FRAME_COLOUR))
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.frame_clicked.emit(self.frame_at(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Home: None, Qt.Key.Key_End: None}
        if event.key() in step and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_Home:
                frame = self._low
            elif event.key() == Qt.Key.Key_End:
                frame = self._high
            else:
                frame = max(self._low, min(self._high, self._frame + step[event.key()]))
            self.frame_clicked.emit(frame)
            event.accept()
            return
        super().keyPressEvent(event)
