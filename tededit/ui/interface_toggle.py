"""The one-click Modern/Legacy switch: a "Modern" caption beside a painted pill switch.
It paints itself and runs the existing interface.modern / interface.legacy command;
each shell places its own toggle and sets its state when it mounts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .theme import tokens as theme_tokens

if TYPE_CHECKING:
    from .main_window import MainWindow

CAPTION = "Modern"
ACCESSIBLE_NAME = "Modern interface"
TOOLTIP = "Switch interface (Ctrl+Shift+L)"
CAPTION_GAP_PX = 6            # between the caption and the track
# The track is one text line tall, so Legacy's menu bar keeps its height.
TRACK_HEIGHT_RATIO = 1.0      # of the font's line height
TRACK_WIDTH_RATIO = 2.0       # of the track's height
KNOB_INSET_PX = 2             # between the track's edge and the knob
OUTLINE_WIDTH_PX = 1.0
FOCUS_OUTLINE_WIDTH_PX = 2.0  # drawn over the track's edge in the focus colour
KNOB_ON_COLOUR = "#ffffff"    # the knob on a filled (on) track, in every look


@dataclass(frozen=True)
class ToggleColours:
    caption: str
    track_on: str
    track_off: str
    outline: str
    knob_on: str
    knob_off: str
    focus: str


# Legacy's light classic look: a white track with a grey outline and knob while off.
CLASSIC_COLOURS = ToggleColours(caption="#000000", track_on="#0078d7", track_off="#ffffff", outline="#7a7a7a",
                                knob_on=KNOB_ON_COLOUR, knob_off="#505050", focus="#000000")


def modern_colours(variant: str) -> ToggleColours:
    """On is the Modern theme's accent; off uses its surface and border."""
    palette = theme_tokens.tokens(variant).palette
    return ToggleColours(caption=palette.text, track_on=palette.accent, track_off=palette.surface,
                         outline=palette.border, knob_on=KNOB_ON_COLOUR, knob_off=palette.text_muted,
                         focus=palette.focus)


class InterfaceToggle(QWidget):
    """Checked means Modern. A click anywhere on it, or Space, flips it and asks for
    the other interface; set_checked only shows a state and requests nothing."""

    def __init__(self, window: MainWindow, is_classic: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.main_window: MainWindow = window
        self.is_classic: bool = is_classic
        self._checked: bool = not is_classic
        self.setObjectName("interfaceToggle")
        self.setAccessibleName(ACCESSIBLE_NAME)
        self.setToolTip(TOOLTIP)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def is_checked(self) -> bool:
        return self._checked

    def set_checked(self, checked: bool) -> None:
        if checked != self._checked:
            self._checked = checked
            self.update()

    def request_interface_swap(self) -> None:
        """Shows the other state and runs that interface's command; a refused
        swap (a modal dialog, say) leaves this shell up, so its state comes back."""
        self.set_checked(not self._checked)
        requested_interface: str = "modern" if self._checked else "legacy"
        self.main_window.command_actions["interface." + requested_interface].trigger()
        if self._swap_was_refused(requested_interface):
            self.set_checked(not self._checked)

    def _swap_was_refused(self, requested_interface: str) -> bool:
        # A swap still pending is running, and one that finished at once put up the
        # requested shell (this toggle's shell is parked; its next mount sets it).
        # Only a refusal leaves no swap pending and the other shell up.
        window: MainWindow = self.main_window
        return window.interface_switcher.pending is None and window.shell.name != requested_interface

    def sizeHint(self) -> QSize:
        metrics: QFontMetrics = self.fontMetrics()
        track_width_px, track_height_px = self._track_size_px()
        margins = self.contentsMargins()
        width_px: int = (metrics.horizontalAdvance(CAPTION) + CAPTION_GAP_PX + round(track_width_px)
                         + margins.left() + margins.right())
        height_px: int = max(metrics.height(), round(track_height_px)) + margins.top() + margins.bottom()
        return QSize(width_px, height_px)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.request_interface_swap()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space:
            self.request_interface_swap()
            return
        super().keyPressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        colours: ToggleColours = (CLASSIC_COLOURS if self.is_classic
                                  else modern_colours(self.property("tedThemeVariant") or "dark"))
        track: QRectF = self._track_rect()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(colours.caption))
        content: QRectF = QRectF(self.contentsRect())
        caption_rect: QRectF = QRectF(content.left(), content.top(), track.left() - CAPTION_GAP_PX - content.left(),
                                      content.height())
        painter.drawText(caption_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), CAPTION)
        radius_px: float = track.height() / 2
        # The on track is filled edge to edge, so only the off track needs its outline.
        outline: QPen = QPen(QColor(colours.track_on if self._checked else colours.outline), OUTLINE_WIDTH_PX)
        painter.setPen(outline)
        painter.setBrush(QColor(colours.track_on if self._checked else colours.track_off))
        painter.drawRoundedRect(track, radius_px, radius_px)
        knob_diameter_px: float = track.height() - 2 * KNOB_INSET_PX
        knob_left_px: float = (track.right() - KNOB_INSET_PX - knob_diameter_px if self._checked
                               else track.left() + KNOB_INSET_PX)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colours.knob_on if self._checked else colours.knob_off))
        painter.drawEllipse(QRectF(knob_left_px, track.top() + KNOB_INSET_PX, knob_diameter_px, knob_diameter_px))
        if self.hasFocus():
            painter.setPen(QPen(QColor(colours.focus), FOCUS_OUTLINE_WIDTH_PX))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(track, radius_px, radius_px)
        painter.end()

    def _track_size_px(self) -> tuple[float, float]:
        track_height_px: float = round(self.fontMetrics().height() * TRACK_HEIGHT_RATIO)
        return track_height_px * TRACK_WIDTH_RATIO, track_height_px

    def _track_rect(self) -> QRectF:
        track_width_px, track_height_px = self._track_size_px()
        content: QRectF = QRectF(self.contentsRect())
        left_px: float = content.right() + 1 - track_width_px
        top_px: float = content.top() + (content.height() - track_height_px) / 2
        # Half-pixel offsets keep the 1 px outline on whole device pixels.
        return QRectF(left_px + OUTLINE_WIDTH_PX / 2, top_px + OUTLINE_WIDTH_PX / 2,
                      track_width_px - OUTLINE_WIDTH_PX, track_height_px - OUTLINE_WIDTH_PX)
