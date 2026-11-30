"""Token-painted controls used by the Modern editing shell."""

import math
import re
from decimal import Decimal, DecimalException

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QCursor, QFocusEvent, QFont, QFontMetrics, QKeyEvent, QMouseEvent, QPainter, QPainterPath,
                           QPaintEvent, QPalette, QPen)
from PySide6.QtWidgets import (QAbstractButton, QComboBox,
                              QHBoxLayout, QLabel, QLayout, QLineEdit, QMenu, QPushButton, QSizePolicy,
                              QSlider, QStyle, QStyleOptionFrame, QTabBar, QToolTip, QVBoxLayout, QWidget, QWidgetAction)

from . import tokens as tk
from . import THEME_PROPERTY, apply_theme
from .icons import paint_icon
from ...budget import UNKNOWN_COUNT
from ...controllers.schema import NumericPresentation, ValueState


DISPLAY_MINUS = "−"
EDIT_NUMBER_PATTERN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
EDIT_INTEGER_PATTERN = re.compile(r"[+-]?[0-9]+")
SLIDER_SAMPLE_COUNT = 1000
QT_SLIDER_MAXIMUM = 2**31 - 1
QT_WIDGET_MAX_PX = 2**24 - 1
NUMERIC_CURSOR_PADDING_PX = 4
COMPACT_NUMBER_GAP_PX = 4
COMPACT_TRACK_MIN_PX = 32
COMPACT_NUMBER_MAX_PX = 172
COMPACT_NUMBER_TRACK_ALLOWANCE_PX = 36
DECIMAL_BASE = 10
STEPPER_DIRECTIONS = {Qt.Key.Key_Up: 1, Qt.Key.Key_Down: -1}
SLIDER_DIRECTIONS = {**STEPPER_DIRECTIONS, Qt.Key.Key_Right: 1, Qt.Key.Key_Left: -1}


def format_display(value: float, presentation: NumericPresentation) -> str:
    if value == 0 and presentation.zero_label:
        return presentation.zero_label
    scaled: Decimal = Decimal(str(value)) * Decimal(str(presentation.display_factor))
    text: str = format(scaled, f".{presentation.display_decimals}f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return text.replace("-", DISPLAY_MINUS) + presentation.suffix


def format_edit(value: float, presentation: NumericPresentation) -> str:
    scaled: Decimal = Decimal(str(value)) * Decimal(str(presentation.display_factor))
    text: str = format(scaled.normalize(), "f")
    return text + presentation.suffix


def parse_edit(text: str, presentation: NumericPresentation) -> float:
    text = text.strip()
    if presentation.zero_label and text.casefold() == presentation.zero_label.casefold():
        return 0.
    number: str = text.removesuffix(presentation.suffix).strip().replace(DISPLAY_MINUS, "-")
    if not EDIT_NUMBER_PATTERN.fullmatch(number):
        raise ValueError("Expected a number")
    try:
        value: float = float(Decimal(number) / Decimal(str(presentation.display_factor)))
    except DecimalException as exc:
        raise ValueError("Expected a number") from exc
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _tokens(widget):
    # style() is Qt's stylesheet wrapper under a sheet, so read the variant property.
    return tk.tokens(widget.property("tedThemeVariant") or "dark")


class RailButton(QAbstractButton):
    """A 56 px rail entry: the tool's line icon (theme.icons), the active bar,
    a deferred dot; the name and key show on hover."""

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
        colour = (p.accent if self.isChecked() else p.text) if self.isEnabled() else p.text_muted
        side = 22
        icon = QRectF(rect.center().x() - side/2, rect.center().y() - side/2, side, side)
        if not paint_icon(painter, self.name, icon, colour):
            font = QFont(t.font_family)
            font.setPixelSize(t.type_scale["title"])
            painter.setFont(font)
            painter.setPen(QColor(colour))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.name[:2])
        if self.deferred:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.warning))
            painter.drawEllipse(QRectF(rect.right() - 8, rect.top() + 3, 5, 5))
        painter.end()


class IconTabBar(QTabBar):
    """The right panel's tabs (Modern): equal-width tabs that always fit the
    panel, with no scroll arrows. Each shows its line icon (theme.icons); the
    names show beside the icons when every tab has room for its own, else in
    the tooltips. The tab texts stay the tab names (the shell reads them)."""
    HEIGHT = 34
    MIN_TAB = 28
    ICON = 18

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("modernPanelTabs")
        self.setUsesScrollButtons(False)
        self.setExpanding(False)
        self.setDrawBase(False)
        self.setElideMode(Qt.TextElideMode.ElideNone)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setMouseTracking(True)
        self._watched = None

    def _available(self) -> int:
        parent = self.parentWidget()
        width = parent.width() if parent is not None else self.width()
        return max(self.MIN_TAB * max(1, self.count()), width)

    def _tab_width(self, index: int) -> int:
        count = max(1, self.count())
        base, extra = divmod(self._available(), count)
        return base + (index < extra)

    def labels_fit(self) -> bool:
        """Whether every tab has room for its icon and its name."""
        metrics = self.fontMetrics()
        width = self._available() // max(1, self.count())
        return all(self.ICON + 6 + metrics.horizontalAdvance(self.tabText(i)) + 16 <= width
                   for i in range(self.count()))

    def tabSizeHint(self, index: int) -> QSize:
        return QSize(self._tab_width(index), self.HEIGHT)

    def minimumTabSizeHint(self, index: int) -> QSize:
        return self.tabSizeHint(index)

    def tabInserted(self, index: int) -> None:
        super().tabInserted(index)
        self.setTabToolTip(index, self.tabText(index))
        self._relayout()

    def tabRemoved(self, index: int) -> None:
        super().tabRemoved(index)
        self._relayout()

    def _relayout(self) -> None:
        # setIconSize marks the layout dirty and asks the tab widget for a
        # new geometry: the tab widths follow its width.
        self.setIconSize(self.iconSize())

    def showEvent(self, event: QEvent) -> None:
        parent = self.parentWidget()
        if parent is not None and parent is not self._watched:
            self._watched = parent
            parent.installEventFilter(self)
        self._relayout()
        super().showEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._watched and event.type() == QEvent.Type.Resize:
            self._relayout()
        return super().eventFilter(watched, event)

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        super().mouseMoveEvent(event)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(p.surface))
        painter.setPen(QColor(p.border))
        painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
        hovered = self.tabAt(self.mapFromGlobal(QCursor.pos())) if self.underMouse() else -1
        labels = self.labels_fit()
        font = QFont(t.font_family)
        font.setPixelSize(t.type_scale["body"])
        painter.setFont(font)
        for index in range(self.count()):
            rect = self.tabRect(index)
            current = index == self.currentIndex()
            if index == hovered and not current:
                painter.fillRect(rect.adjusted(2, 3, -2, -3), QColor(p.surface_raised))
            colour = (p.accent if current else p.text if index == hovered else p.text_muted)
            if not self.isTabEnabled(index):
                colour = p.border
            name = self.tabText(index)
            text_width = painter.fontMetrics().horizontalAdvance(name) if labels else 0
            content = self.ICON + (6 + text_width if labels else 0)
            left = rect.center().x() - content / 2
            icon = QRectF(left, rect.center().y() - self.ICON / 2, self.ICON, self.ICON)
            if not paint_icon(painter, name, icon, colour):
                painter.setPen(QColor(colour))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter,
                                 painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, rect.width() - 4))
            elif labels:
                painter.setPen(QColor(colour))
                painter.drawText(QRectF(icon.right() + 6, rect.top(), text_width + 2, rect.height()),
                                 Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, name)
            if current:
                painter.fillRect(QRect(rect.left() + 4, rect.bottom() - 2, rect.width() - 8, 2), QColor(p.accent))
                if self.hasFocus():
                    painter.setPen(QPen(QColor(p.focus), 1))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    radius = t.radii["small"]
                    painter.drawRoundedRect(QRectF(rect).adjusted(1.5, 2.5, -1.5, -3.5), radius, radius)
        painter.end()


class ElidedLabel(QLabel):
    """One line of text that shortens with an ellipsis at its right end
    instead of being cut when its row runs out of room (the context bar's
    key hints); the full text stays in the tooltip."""
    MINIMUM = 48

    def setText(self, text: str) -> None:
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(min(self.MINIMUM, super().sizeHint().width()), super().minimumSizeHint().height())

    def elided_text(self) -> str:
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width())

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        self.style().drawItemText(painter, self.contentsRect(), int(self.alignment() | Qt.AlignmentFlag.AlignVCenter),
                                  self.palette(), self.isEnabled(), self.elided_text(), self.foregroundRole())
        painter.end()


class ProgressPill(QLabel):
    """The title bar's progress pill (thumbnails, captures): a rounded pill
    with the text and a thin progress fill, with a margin from the window
    edge. Its width is fixed by TEMPLATE, never by the text: QMenuBar lays
    out its corner only on resize, show/hide or setCornerWidget, and setting
    the corner again closes keyboard navigation between open menus, so a
    pill that grew would clip. Text wider than the template is elided; the
    tooltip always shows the whole current text."""
    TEMPLATE = "Thumbnails 00000 / 00000"
    TEXT_INSET_PX = 12  # each side, between the pill's edge and its text
    MARGIN = 10        # from the menu bar's right end
    HEIGHT = 20
    PADDING_PX = 4     # beyond the pill: past its margin, and above the text's line height

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.fraction: float | None = None
        # The menu bar asks its corner widget for a size hint dozens of times
        # per window relayout (a right-panel tab switch is one), so the hint
        # is measured once per font, not at every ask.
        self._measured_hint: tuple[QFont, QSize] | None = None

    def set_progress(self, text: str, fraction: float | None = None) -> None:
        self.fraction = None if fraction is None else max(0., min(1., float(fraction)))
        self.setText(text)
        self.update()

    def event(self, event: QEvent) -> bool:
        # Read at show time, so text set by any path (setText, a property
        # write) is the tooltip; a stored tooltip would go stale.
        if event.type() == QEvent.Type.ToolTip:
            if not self.text():
                event.ignore()      # Qt's rule for no tooltip: the parent may show its own
                return True
            QToolTip.showText(event.globalPos(), self.text(), self)
            return True
        return super().event(event)

    def _pill_width(self) -> int:
        return self.fontMetrics().horizontalAdvance(self.TEMPLATE) + 2 * self.TEXT_INSET_PX

    def sizeHint(self) -> QSize:
        # No taller than the bar's own items, so the bar keeps one height
        # whichever corner widget it holds (a rolled-back switch leaves none).
        font = self.font()
        if self._measured_hint is not None:
            cached_font, cached_hint = self._measured_hint
            if cached_font == font:
                return cached_hint
        hint = QSize(self._pill_width() + self.MARGIN + self.PADDING_PX,
                     max(self.HEIGHT, self.fontMetrics().height() + self.PADDING_PX))
        self._measured_hint = (font, hint)
        return hint

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def pill_rect(self) -> QRectF:
        width = self._pill_width()
        return QRectF(self.width() - self.MARGIN - width, (self.height() - self.HEIGHT) / 2, width, self.HEIGHT)

    def _painted_rect(self) -> QRectF:
        # Inset half a pixel so the 1 px border lands on whole pixels.
        return self.pill_rect().adjusted(.5, .5, -.5, -.5)

    def _text_font(self) -> QFont:
        t = _tokens(self)
        font = QFont(t.font_family)
        font.setPixelSize(t.type_scale["caption"])
        return font

    def shown_text(self) -> str:
        """The text as painted: elided to the pill's inner width."""
        text_width = int(self._painted_rect().width()) - 2 * self.TEXT_INSET_PX
        return QFontMetrics(self._text_font()).elidedText(self.text(), Qt.TextElideMode.ElideRight, text_width)

    def paintEvent(self, event: QPaintEvent) -> None:
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self._painted_rect()
        radius = rect.height() / 2
        painter.setPen(QPen(QColor(p.border), 1))
        painter.setBrush(QColor(p.surface_raised))
        painter.drawRoundedRect(rect, radius, radius)
        if self.fraction:
            fill = QPainterPath()
            fill.addRoundedRect(rect, radius, radius)
            painter.save()
            painter.setClipRect(QRectF(rect.left(), rect.top(), rect.width() * self.fraction, rect.height()))
            accent = QColor(p.accent)
            accent.setAlpha(70)
            painter.fillPath(fill, accent)
            painter.restore()
        painter.setFont(self._text_font())
        painter.setPen(QColor(p.text))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.shown_text())
        painter.end()


class StatusStrip(QWidget):
    """Paint operational status in one row and show cached diagnostics on request."""

    # Display priority: the strip shows only the first non-empty tool result in this order.
    _TOOL_RESULTS = ("capture", "track", "spline", "measure", "ruler", "message", "progress")
    _STATISTICS_FIELDS = (
        ("renderer", "Renderer"),
        ("render", "Frame"),
        ("budget", "Map totals"),
        ("selection", "Selection"),
        ("cursor_details", "Cursor"),
        ("hover", "Object under cursor"),
        ("modifiers", "Modifiers"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("modernStatus")
        self.segments: dict[str, str] = {}
        self.segment_tooltips: dict[str, str] = {}
        self.warning_level = ""
        self.statistics_rows: dict[str, QLabel] = {}
        self.statistics_popup: QMenu | None = None
        self.statistics_button = QPushButton("Statistics", self)
        self.statistics_button.setObjectName("statisticsButton")
        self.setFocusProxy(self.statistics_button)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, tk.PANEL_INSET_PX, 0)
        layout.addStretch()
        layout.addWidget(self.statistics_button)
        self.statistics_button.clicked.connect(self._on_statistics_clicked)

    def sizeHint(self) -> QSize:
        size: QSize = super().sizeHint()
        size.setHeight(tk.STATUS_HEIGHT)
        return size

    def set_segment_tooltip(self, key: str, text: str) -> None:
        self.segment_tooltips[key] = text
        if key in self.statistics_rows:
            self.statistics_rows[key].setToolTip(text)

    def segment_tooltip(self, key: str) -> str:
        return self.segment_tooltips.get(key, "")

    def _font(self) -> tuple[tk.Tokens, QFont]:
        tokens = _tokens(self)
        font = QFont(tokens.font_family)
        font.setPixelSize(tokens.type_scale["body"])
        return tokens, font

    def _format_segment(self, key: str) -> str:
        text: str = self.segment(key)
        if key == "warning" and self.warning_level:
            return f"{self.warning_level.capitalize()} · {text}"
        return text

    def _segment_rects(self, metrics: QFontMetrics) -> dict[str, QRect]:
        gap_px: int = tk.STATUS_SEGMENT_GAP_PX
        start_px: int = tk.PANEL_INSET_PX
        end_px: int = self.width() - self.statistics_button.sizeHint().width() - start_px - gap_px
        room_px: int = max(0, end_px - start_px)
        result_key: str = next((key for key in self._TOOL_RESULTS if self.segment(key)), "")
        keys: list[str] = [key for key in ("warning", result_key) if self.segment(key)]
        widths: dict[str, int] = {key: metrics.horizontalAdvance(self._format_segment(key)) for key in keys}
        required_px: int = sum(widths.values()) + max(0, len(widths) - 1) * gap_px
        # Warning and tool result always show; selection, then the cursor slot, only while they fit.
        # Whatever is dropped stays readable in the Statistics popup.
        for key, width_px in (("selection", metrics.horizontalAdvance(self.segment("selection"))),
                              ("cursor", tk.STATUS_CURSOR_WIDTH_PX)):
            extra_px: int = width_px + (gap_px if widths else 0)
            if self.segment(key) and required_px + extra_px <= room_px:
                widths[key] = width_px
                required_px += extra_px

        rects: dict[str, QRect] = {}
        for key, width_px in widths.items():
            if key == "cursor":
                start_px = end_px - width_px
            elif key == "warning" and required_px > room_px and result_key:
                # A long diagnostic and a tool result must both get room to start.
                remaining_px: int = max(0, room_px - gap_px)
                width_px = min(width_px, max(remaining_px // len(keys), remaining_px - widths[result_key]))
            width_px = min(width_px, end_px - start_px)
            if width_px > 0:
                rects[key] = QRect(start_px, 0, width_px, self.height())
                start_px += width_px + gap_px
        return rects

    def segment_rect(self, key: str) -> QRect | None:
        _, font = self._font()
        return self._segment_rects(QFontMetrics(font, self)).get(key)

    def event(self, event: QEvent) -> bool:
        if event.type() != QEvent.Type.ToolTip:
            return super().event(event)
        _, font = self._font()
        metrics = QFontMetrics(font, self)
        for key, rect in self._segment_rects(metrics).items():
            text: str = self._format_segment(key)
            if rect.contains(event.pos()) and metrics.horizontalAdvance(text) > rect.width():
                QToolTip.showText(event.globalPos(), text, self, rect)
                return True
        event.ignore()
        return True

    def set_warning(self, level: str, text: str) -> None:
        if self.warning_level != level:
            self.warning_level = level
            self.update()
        self.set_segment("warning", text)

    def set_segment(self, key: str, text: str) -> None:
        if self.segment(key) == text:
            return
        self.segments[key] = text
        if self.statistics_popup is not None and self.statistics_popup.isVisible():
            self._sync_statistics()
        # Only these keys are painted on the strip; the rest live in the Statistics popup.
        if key in ("warning", "selection", "cursor", *self._TOOL_RESULTS):
            self.update()

    def segment(self, key: str) -> str:
        return self.segments.get(key, "")

    def _build_statistics_popup(self) -> QMenu:
        menu = QMenu(self.statistics_button)
        menu.setAccessibleName("Statistics")
        content = QWidget(menu)
        content.setFixedWidth(tk.STATISTICS_WIDTH_PX)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(tk.PANEL_INSET_PX, tk.PANEL_INSET_PX, tk.PANEL_INSET_PX, tk.PANEL_INSET_PX)
        layout.setSpacing(tk.PANEL_ROW_GAP_PX)
        for key, _ in self._STATISTICS_FIELDS:
            row = QLabel(content)
            row.setWordWrap(True)
            row.setTextFormat(Qt.TextFormat.PlainText)
            row.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row.setToolTip(self.segment_tooltip(key))
            self.statistics_rows[key] = row
            layout.addWidget(row)
        action = QWidgetAction(menu)
        action.setDefaultWidget(content)
        menu.addAction(action)
        apply_theme(menu)
        return menu

    def _sync_statistics(self) -> None:
        for key, title in self._STATISTICS_FIELDS:
            row: QLabel = self.statistics_rows[key]
            text: str = self.segment(key)
            # Selection is listed only when the strip had no room for it.
            if key == "selection" and self.segment_rect(key) is not None:
                text = ""
            if key == "budget":
                text = text.replace(f"{UNKNOWN_COUNT} lights", "Light count unavailable")
            row.setText(f"{title} · {text}" if text else "")
            row.setVisible(bool(text))

    def _on_statistics_clicked(self) -> None:
        if self.statistics_popup is None:
            self.statistics_popup = self._build_statistics_popup()
        self._sync_statistics()
        menu: QMenu = self.statistics_popup
        size: QSize = menu.sizeHint()
        origin = self.statistics_button.mapToGlobal(QPoint(self.statistics_button.width() - size.width(),
                                                            -size.height()))
        menu.popup(origin)

    def close_statistics(self) -> None:
        if self.statistics_popup is not None:
            self.statistics_popup.hide()

    def paintEvent(self, event: QPaintEvent) -> None:
        tokens, font = self._font()
        palette = tokens.palette
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(palette.surface))
        painter.setPen(QColor(palette.border))
        painter.drawLine(0, 0, self.width(), 0)
        painter.setFont(font)
        metrics: QFontMetrics = painter.fontMetrics()
        for index, (key, rect) in enumerate(self._segment_rects(metrics).items()):
            if index:
                separator_x: int = rect.left() - tk.STATUS_SEGMENT_GAP_PX // 2
                painter.setPen(QColor(palette.border))
                inset_px: int = tokens.spacing[2]
                painter.drawLine(separator_x, inset_px, separator_x, self.height() - inset_px)
            colour: str = palette.text
            if key == "warning":
                colour = palette.danger if self.warning_level == "error" else palette.warning
            painter.setPen(QColor(colour))
            text: str = metrics.elidedText(self._format_segment(key), Qt.ElideRight, rect.width())
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter, text)
        painter.end()


class BoundControl(QWidget):
    """Composite value editor. Draft capture never asks Qt to finish editing."""
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._draft = False
        self._value = None
        from ...controllers.schema import ValueState
        self._state = ValueState.CONCRETE
        self.edited.connect(self._mark_draft)

    def _mark_draft(self):
        self._draft = True

    def clear_draft(self):
        self._draft = False

    def draft_focus_widget(self):
        return self

    def capture_draft(self, key):
        from ..bindings import ControlDraft, freeze_value
        if not self._draft:
            return None
        try:
            return ControlDraft(freeze_value(self.binding_value()), self._state, None)
        except (ValueError, TypeError) as exc:
            return ControlDraft(None, self._state, str(exc))

    def set_value_state(self, state):
        self._state = state
        self.setProperty("valueState", state.value)
        self.update()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            return True
        return super().eventFilter(watched, event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(_tokens(self).palette.window))


def rounded_path(rect: QRectF, radius: float, corners: frozenset[str] | set[str]) -> QPainterPath:
    """A rectangle path rounding only ``corners`` (of "tl", "tr", "bl", "br")."""
    path = QPainterPath()
    r = min(radius, rect.width()/2, rect.height()/2)
    left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
    path.moveTo(left + (r if "tl" in corners else 0), top)
    path.lineTo(right - (r if "tr" in corners else 0), top)
    if "tr" in corners:
        path.quadTo(right, top, right, top + r)
    path.lineTo(right, bottom - (r if "br" in corners else 0))
    if "br" in corners:
        path.quadTo(right, bottom, right - r, bottom)
    path.lineTo(left + (r if "bl" in corners else 0), bottom)
    if "bl" in corners:
        path.quadTo(left, bottom, left, bottom - r)
    path.lineTo(left, top + (r if "tl" in corners else 0))
    if "tl" in corners:
        path.quadTo(left, top, left + r, top)
    path.closeSubpath()
    return path


def join_segments(buttons: list["_SegmentButton"], columns: int | None = None) -> None:
    """Join a row (or a grid of ``columns``) of abutting segments into one
    control: only the outer corners are round, and each inner border is
    drawn once (a segment leaves its left and top edges to its neighbours)."""
    count = len(buttons)
    columns = max(1, columns or count)
    rows = (count + columns - 1) // columns
    for index, button in enumerate(buttons):
        row, column = divmod(index, columns)
        right = column == columns - 1 or index == count - 1
        below_empty = row == rows - 2 and index + columns >= count
        corners = {name for name, on in (("tl", row == 0 and column == 0), ("tr", row == 0 and right),
                                         ("bl", column == 0 and row == rows - 1),
                                         ("br", right and (row == rows - 1 or below_empty))) if on}
        shared = {name for name, on in (("left", column > 0), ("top", row > 0)) if on}
        button.set_joint(corners, shared)


class _SegmentButton(QAbstractButton):
    """Token-painted segment/swatch with Qt's keyboard and accessibility behavior."""
    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self):
        return QSize(max(28, self.fontMetrics().horizontalAdvance(self.text())+20), 28)

    # Alone, a segment rounds every corner. In a joined SegmentedControl
    # (join_segments) it rounds only the outer corners of its row or grid,
    # and leaves its left or top border to the neighbour that draws it.
    corners = frozenset(("tl", "tr", "bl", "br"))
    shared = frozenset()

    def set_joint(self, corners: set[str], shared: set[str]) -> None:
        corners, shared = frozenset(corners), frozenset(shared)
        if (corners, shared) != (self.corners, self.shared):
            self.corners, self.shared = corners, shared
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.property(THEME_PROPERTY) != "modern":
            # Outside the Modern theme (a Legacy dock's shared panel): the
            # separate rounded segment, unchanged.
            painter.setPen(QPen(QColor(p.focus if self.hasFocus() else p.accent if self.isChecked() else p.border)))
            painter.setBrush(QColor(p.rail_active if self.isChecked() or self.underMouse() else p.surface))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), t.radii["small"], t.radii["small"])
            self._paint_content(painter, p)
            return
        path = rounded_path(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), t.radii["small"], self.corners)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.rail_active if self.isChecked() or self.underMouse() else p.surface))
        painter.drawPath(path)
        marked = self.hasFocus() or self.isChecked()
        clip = self.rect()
        if "left" in self.shared and not marked:
            clip.setLeft(1)
        if "top" in self.shared and not marked:
            clip.setTop(1)
        painter.save()
        painter.setClipRect(clip)
        painter.setPen(QPen(QColor(p.focus if self.hasFocus() else p.accent if self.isChecked() else p.border)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.restore()
        self._paint_content(painter, p)

    def _paint_content(self, painter: QPainter, p: tk.Palette) -> None:
        if not self.icon().isNull():
            self.icon().paint(painter, self.rect().adjusted(5, 5, -5, -5))
        else:
            painter.setPen(QColor(p.text if self.isEnabled() else p.text_muted))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())


class ValueSlider(BoundControl):
    def __init__(
        self, minimum: float, maximum: float, decimals: int = 2, parent: QWidget | None = None,
        *, logarithmic: bool = False, presentation: NumericPresentation | None = None,
        track: bool = True, integer: bool = False, keyboard_step: bool = True,
    ) -> None:
        super().__init__(parent)
        self.minimum, self.maximum, self.decimals = minimum, maximum, decimals
        self.presentation: NumericPresentation | None = presentation
        self._is_integer = integer
        self._can_step = keyboard_step
        self._is_editing = False
        self._gesture_value: float | int | None = None
        self._logarithmic = presentation.response == "log" if presentation else logarithmic
        self._working_range: tuple[float, float] = (minimum, maximum)
        self._uses_step_positions = False
        self.slider: QSlider | None = QSlider(Qt.Orientation.Horizontal, self) if track else None
        self.inner = QLineEdit(self)
        self.inner.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._is_details_pair = False
        self.value_width_hint_px = 0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(COMPACT_NUMBER_GAP_PX)
        layout.addWidget(self.inner)
        if self.slider is not None:
            self.slider.setRange(0, SLIDER_SAMPLE_COUNT)
            self.slider.setMinimumWidth(COMPACT_TRACK_MIN_PX)
            layout.addWidget(self.slider)
        if presentation is not None:
            self.inner.setAlignment(Qt.AlignmentFlag.AlignRight)
            self._sync_working_range()
        self._register_input_handlers()
        self._size_value_field()

    def _register_input_handlers(self) -> None:
        self.inner.installEventFilter(self)
        if self.presentation is None:
            self.inner.textEdited.connect(self.edited)
        else:
            self.inner.textEdited.connect(self._on_field_edited)
        self.inner.editingFinished.connect(self.finish)
        if self.slider is not None:
            self.slider.valueChanged.connect(self._slide)
            self.slider.installEventFilter(self)
            self.slider.sliderReleased.connect(self.finish)

    def sizeHint(self):
        # Overflow budgeting must let the track shrink before moving the whole
        # setting into More. The numeric field remains at its measured width.
        return QSize(self.minimumSizeHint().width(), super().sizeHint().height())

    def _size_value_field(self) -> None:
        if self.presentation is None:
            samples = tuple(f"{bound:.{self.decimals}f}" for bound in (self.minimum, self.maximum))
        else:
            samples = self.display_width_samples()
        width_px: int = self.measure_value_width(samples)
        if self._is_details_pair:
            if self.value_width_hint_px != width_px:
                self.value_width_hint_px = width_px
                self.updateGeometry()
            return
        self.value_width_hint_px = width_px
        self.inner.setFixedWidth(width_px)
        self.setMinimumWidth(width_px)
        self.setMaximumWidth(max(COMPACT_NUMBER_MAX_PX, width_px + COMPACT_NUMBER_TRACK_ALLOWANCE_PX))

    def measure_value_width(self, samples: tuple[str, ...]) -> int:
        field: QLineEdit = self.inner
        option = QStyleOptionFrame()
        field.initStyleOption(option)
        margins = field.textMargins()
        width_px: int = max(field.fontMetrics().horizontalAdvance(text) for text in samples)
        size = field.style().sizeFromContents(QStyle.CT_LineEdit, option,
            QSize(width_px + margins.left() + margins.right() + NUMERIC_CURSOR_PADDING_PX,
                  field.fontMetrics().height()), field)
        return size.width()

    def display_width_samples(self) -> tuple[str, ...]:
        presentation = self.presentation
        assert presentation is not None
        fraction: float = DECIMAL_BASE ** -presentation.display_decimals / presentation.display_factor
        # Just inside a whole-number bound the legal text can have more glyphs.
        nearby: tuple[float, ...] = (self.minimum, self.minimum + fraction,
                                     self.maximum - fraction, self.maximum)
        samples: tuple[str, ...] = tuple(format_display(value, presentation) for value in nearby
                                         if math.isfinite(value) and self.minimum <= value <= self.maximum)
        return (*samples, presentation.zero_label, "Mixed", "Unset", format_display(0, presentation))

    def arrange_details_pair(self) -> None:
        self._is_details_pair = True
        self.setMinimumWidth(0)
        self.setMaximumWidth(QT_WIDGET_MAX_PX)
        layout: QHBoxLayout = self.layout()
        layout.setSpacing(tk.PANEL_ROW_GAP_PX)
        if self.slider is None:
            layout.insertStretch(0, 1)
        else:
            layout.insertWidget(0, self.slider, 1)
            self.slider.setMinimumWidth(tk.DETAILS_TRACK_MIN_PX)
        self.inner.setFixedWidth(tk.DETAILS_VALUE_MIN_PX)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.inner and event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange,
                                                     QEvent.Type.Polish, QEvent.Type.ContentsRectChange):
            self._size_value_field()
        if self.presentation is not None:
            if watched is self.inner and event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
                self._is_editing = event.type() == QEvent.Type.FocusIn
                if not self._draft:
                    self._show_binding_value()
            if event.type() == QEvent.Type.KeyPress and self._can_step:
                directions: dict[Qt.Key, int] = SLIDER_DIRECTIONS if watched is self.slider else STEPPER_DIRECTIONS
                direction: int = directions.get(event.key(), 0)
                if direction and self.presentation.step is not None:
                    self._step_value(direction)
                    return True
        return super().eventFilter(watched, event)

    def _slide(self, position: int) -> None:
        if self.presentation is not None:
            self._show_slider_draft(position)
            return
        ratio: float = position / self.slider.maximum()
        if self._logarithmic:
            value: float = self.minimum * (self.maximum / self.minimum) ** ratio
        else:
            value = self.minimum + (self.maximum - self.minimum) * ratio
        self.inner.setText(f"{value:.{self.decimals}f}")
        self.edited.emit()
        if not self.slider.isSliderDown():
            self.finish()

    def _show_slider_draft(self, position: int) -> None:
        slider, presentation = self.slider, self.presentation
        assert slider is not None and presentation is not None
        low, high = self._working_range
        if position == slider.maximum():
            shown: float = high
        elif self._uses_step_positions:
            shown = float(Decimal(str(low)) + position * Decimal(str(presentation.step)))
        elif self._logarithmic:
            offset: float = presentation.log_offset
            shifted_low: float = low + offset
            shifted_high: float = high + offset
            shown = shifted_low * (shifted_high / shifted_low) ** (position / slider.maximum()) - offset
        else:
            shown = low + (high - low) * position / slider.maximum()
        value: float = float(Decimal(str(shown)) / Decimal(str(presentation.display_factor)))
        if self._logarithmic:
            value = round(value, self.decimals)
        self._edit_gesture_value(value)
        if not slider.isSliderDown():
            self.finish()

    def _step_value(self, direction: int) -> None:
        presentation = self.presentation
        assert presentation is not None and presentation.step is not None
        try:
            current: float | None = self.binding_value()
        except ValueError:
            return  # An arrow does not overwrite unfinished input.
        uses_current: bool = self._draft or self._state is ValueState.CONCRETE
        value: float = current if uses_current and current is not None else 0
        stored_step: Decimal = Decimal(str(presentation.step)) / Decimal(str(presentation.display_factor))
        stepped: float = float(Decimal(str(value)) + direction * stored_step)
        stepped = min(self.maximum, max(self.minimum, stepped))
        self._edit_gesture_value(stepped)
        self.finish()

    def _edit_gesture_value(self, value: float) -> None:
        self._gesture_value = int(value) if self._is_integer else value
        self.inner.setText(self._format_number(value))
        self.edited.emit()

    def _on_field_edited(self, _text: str) -> None:
        self._gesture_value = None
        self.edited.emit()

    def text(self) -> str:
        return self.inner.text()

    def set_text(self, text: str) -> None:
        self.inner.setText(text)
        self._on_field_edited(text)

    def finish(self) -> None:
        if self._draft:
            self.committed.emit()

    def binding_value(self) -> float | int | None:
        if self.presentation is not None:
            if not self._draft:
                return self._value
            if self._gesture_value is not None:
                return self._gesture_value
            if self._is_integer:
                number: str = self.text().strip().removesuffix(self.presentation.suffix).strip()
                if not EDIT_INTEGER_PATTERN.fullmatch(number):
                    raise ValueError("Expected a whole number")
                return int(number)
            return parse_edit(self.text(), self.presentation)
        value = float(self.text())
        if not math.isfinite(value):
            raise ValueError("Expected a finite number")
        return int(value) if self.decimals == 0 else value

    def set_binding_value(self, value: float | int | None) -> None:
        self._value = value
        if self.presentation is not None:
            self._show_binding_value()
            self._sync_slider(value)
            return
        self.inner.setText("" if value is None else f"{value:.{self.decimals}f}")
        self._sync_slider(value)

    def lineEdit(self) -> QLineEdit:
        return self.inner

    def clear_draft(self) -> None:
        super().clear_draft()
        if self.presentation is not None:
            self._gesture_value = None
            self._show_binding_value()

    def _format_number(self, value: float) -> str:
        presentation = self.presentation
        assert presentation is not None
        formatter = format_edit if self._is_editing else format_display
        return formatter(value, presentation)

    def _show_binding_value(self) -> None:
        text = ""
        if self._state is ValueState.CONCRETE and self._value is not None:
            text = self._format_number(self._value)
        if self.inner.text() != text:
            self.inner.setText(text)

    def set_binding_range(self, minimum: float, maximum: float) -> None:
        # Bindings resynchronise every range on each mount; measuring the
        # field is only needed when the bounds actually change.
        changed = (minimum, maximum) != (self.minimum, self.maximum)
        if self.presentation is not None and not changed:
            return
        self.minimum, self.maximum = minimum, maximum
        if self.presentation is not None:
            self._sync_working_range()
            self._size_value_field()
            self._sync_slider(self._value)
            return
        if changed:
            self._size_value_field()
        try:
            value = self.binding_value()
        except ValueError:
            value = self._value
        self._sync_slider(value)

    def _sync_working_range(self) -> None:
        if self.slider is None:
            return
        presentation = self.presentation
        assert presentation is not None and presentation.slider_range is not None
        work_low, work_high = presentation.slider_range
        low: float = max(work_low, self.minimum * presentation.display_factor)
        high: float = min(work_high, self.maximum * presentation.display_factor)
        self._working_range = low, high
        can_drag: bool = low < high and (not self._logarithmic or low > 0)
        self.slider.setEnabled(can_drag)
        positions: int = SLIDER_SAMPLE_COUNT
        step: float | None = presentation.step
        self._uses_step_positions = can_drag and not self._logarithmic and step is not None
        if self._uses_step_positions and step is not None:
            span: Decimal = Decimal(str(high)) - Decimal(str(low))
            positions = math.ceil(span / Decimal(str(step)))
            if positions > QT_SLIDER_MAXIMUM:
                self._uses_step_positions = False
                positions = SLIDER_SAMPLE_COUNT
        blocked: bool = self.slider.blockSignals(True)
        self.slider.setRange(0, positions if can_drag else 0)
        self.slider.blockSignals(blocked)

    def _sync_slider(self, value: float | None) -> None:
        if self.presentation is not None:
            self._park_thumb(value)
            return
        if value is None or self.maximum <= self.minimum:
            return
        if self._logarithmic:
            ratio: float = math.log(max(value, self.minimum) / self.minimum, self.maximum / self.minimum)
        else:
            ratio = (value - self.minimum) / (self.maximum - self.minimum)
        blocked: bool = self.slider.blockSignals(True)
        self.slider.setValue(round(ratio * self.slider.maximum()))
        self.slider.blockSignals(blocked)

    def _park_thumb(self, value: float | None) -> None:
        if self.slider is None or value is None or not self.slider.maximum():
            return
        presentation: NumericPresentation = self.presentation
        low, high = self._working_range
        shown: float = min(high, max(low, value * presentation.display_factor))
        if shown == high:
            position: int = self.slider.maximum()
        elif self._uses_step_positions:
            position = round((shown - low) / presentation.step)
        elif self._logarithmic:
            offset: float = presentation.log_offset
            shifted_low: float = low + offset
            shifted_high: float = high + offset
            ratio: float = math.log((shown + offset) / shifted_low, shifted_high / shifted_low)
            position = round(ratio * self.slider.maximum())
        else:
            position = round((shown - low) / (high - low) * self.slider.maximum())
        blocked: bool = self.slider.blockSignals(True)
        self.slider.setValue(position)
        self.slider.blockSignals(blocked)

    def set_value_state(self, state: ValueState) -> None:
        super().set_value_state(state)
        if self.presentation is not None:
            self.inner.setPlaceholderText("" if state is ValueState.CONCRETE else state.value.title())
            if not self._draft:
                self._show_binding_value()
            return
        if state.value != "concrete":
            self.inner.clear()
            self.inner.setPlaceholderText(state.value.title())

    def draft_focus_widget(self) -> QLineEdit:
        return self.inner


class ToggleSwitch(BoundControl):
    def __init__(self, parent: QWidget | None = None, *, caption: str | None = None,
                 wrap_caption: bool = True) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.installEventFilter(self)
        self.caption: QLabel | None = None
        if caption is None:
            self.setFixedSize(tk.SWITCH_INDICATOR_WIDTH_PX, tk.SWITCH_HEIGHT_PX)
            return
        self.setMinimumHeight(tk.SWITCH_HEIGHT_PX)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.caption = QLabel(self)
        self.caption.setObjectName("switchCaption")
        self.caption.setTextFormat(Qt.TextFormat.PlainText)
        self.caption.setWordWrap(wrap_caption)
        self.caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.set_caption(caption)
        layout: QHBoxLayout = QHBoxLayout(self)
        layout.setContentsMargins(tk.SWITCH_INDICATOR_WIDTH_PX, 0, tk.SWITCH_INSET_PX, 0)
        layout.addWidget(self.caption)

    def set_caption(self, text: str) -> None:
        assert self.caption is not None, "A captionless switch has no visible text to update"
        self.caption.setText(text)
        self.setAccessibleName(text)

    def binding_value(self):
        return bool(self._value)

    def set_binding_value(self, value):
        self._value = value
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._toggle()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            if self.caption is None or not event.isAutoRepeat():
                self._toggle()
            event.accept()
        else:
            super().keyPressEvent(event)

    def _toggle(self):
        self._value = not self._value
        self.edited.emit()
        self.committed.emit()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self.caption is not None:
            self._paint_captioned_switch()
            return
        p = _tokens(self).palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(p.focus if self.hasFocus() else p.border)))
        painter.setBrush(QColor(p.accent if self._value else p.surface))
        painter.drawRoundedRect(QRectF(1, 3, 39, 18), 9, 9)
        painter.setBrush(QColor(p.text))
        if self._state.value == "mixed":
            painter.drawRoundedRect(QRectF(14, 10, 14, 4), 2, 2)
        else:
            painter.drawEllipse(QRectF(23 if self._value else 4, 6, 12, 12))

    def _paint_captioned_switch(self) -> None:
        tokens: tk.Tokens = _tokens(self)
        palette: tk.Palette = tokens.palette
        painter: QPainter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        radius: int = tokens.radii["small"]
        is_enabled: bool = self.isEnabled()
        ring_inset_px: float = tk.FOCUS_RING_WIDTH_PX / 2
        outline: QRectF = QRectF(self.rect()).adjusted(ring_inset_px, ring_inset_px, -ring_inset_px, -ring_inset_px)
        if is_enabled and self.underMouse():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.surface_raised))
            painter.drawRoundedRect(outline, radius, radius)
        if self.hasFocus():
            painter.setPen(QPen(QColor(palette.focus), tk.FOCUS_RING_WIDTH_PX))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(outline, radius, radius)
        self._paint_captioned_track(painter, palette, is_enabled)

    def _paint_captioned_track(self, painter: QPainter, palette: tk.Palette, is_enabled: bool) -> None:
        track_top_px: float = (self.height() - tk.SWITCH_TRACK_HEIGHT_PX) / 2
        track: QRectF = QRectF(tk.SWITCH_INSET_PX, track_top_px, tk.SWITCH_TRACK_WIDTH_PX, tk.SWITCH_TRACK_HEIGHT_PX)
        track_radius_px: float = track.height() / 2
        painter.setPen(QColor(palette.track if is_enabled else palette.border))
        checked_fill: str = palette.accent if self._value and is_enabled else palette.surface
        painter.setBrush(QColor(checked_fill))
        painter.drawRoundedRect(track, track_radius_px, track_radius_px)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.text if is_enabled else palette.text_muted))
        if self._state.value == "mixed":
            mark_width_px: int = tk.SWITCH_THUMB_DIAMETER_PX
            mark_height_px: int = tk.FOCUS_RING_WIDTH_PX
            mark: QRectF = QRectF(track.center().x() - mark_width_px / 2, track.center().y() - mark_height_px / 2,
                                mark_width_px, mark_height_px)
            mark_radius_px: float = mark_height_px / 2
            painter.drawRoundedRect(mark, mark_radius_px, mark_radius_px)
            return
        thumb_center_x_px: float = track.right() - track_radius_px if self._value else track.left() + track_radius_px
        thumb_radius_px: float = tk.SWITCH_THUMB_DIAMETER_PX / 2
        thumb: QRectF = QRectF(thumb_center_x_px - thumb_radius_px, track.center().y() - thumb_radius_px,
                             tk.SWITCH_THUMB_DIAMETER_PX, tk.SWITCH_THUMB_DIAMETER_PX)
        painter.drawEllipse(thumb)
        if self._value and is_enabled:
            paint_icon(painter, "Check", thumb, palette.window)


class _ChoiceCombo(QComboBox):
    """SearchableChoice's combo. Its list promises uniform item sizes, and
    Qt then gives every row the width of one measured item, at least the
    viewport's: a long type name would be cut at the popup's edge. The popup
    opens at least as wide as its widest row (measured once per item set,
    font and screen density, a few ms for the 2222 object types)."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._row_width = None

    def forget_row_width(self):
        self._row_width = None

    def showPopup(self):
        view = self.view()
        screen = self.screen()
        # Text widths in pixels follow the font and the screen's density: a
        # window moved to another monitor measures again.
        key = (view.font().key(), screen.logicalDotsPerInch() if screen is not None else 0.,
               self.devicePixelRatioF())
        if self._row_width is None or self._row_width[0] != key:
            metrics = view.fontMetrics()
            widest = max(range(self.count()), key=lambda i: metrics.horizontalAdvance(self.itemText(i)), default=None)
            width = 0 if widest is None else view.sizeHintForIndex(self.model().index(widest, 0)).width()
            self._row_width = (key, width)
        view.setMinimumWidth(self._row_width[1] + view.verticalScrollBar().sizeHint().width() + 2 * view.frameWidth())
        super().showPopup()


class _ElidingLineEdit(QLineEdit):
    """A searchable choice's text. In the Modern theme, while it has no focus,
    a name wider than the field shows its start and an ellipsis at the right
    (a QLineEdit would scroll to the end and cut the name's start off);
    editing shows the whole text as usual. Legacy paints it unchanged."""

    def eliding(self) -> bool:
        if self.hasFocus() or self.property(THEME_PROPERTY) != "modern" or not self.text():
            return False
        return self.fontMetrics().horizontalAdvance(self.text()) > self._text_rect().width()

    def _text_rect(self) -> QRect:
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        rect = self.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, self)
        margins = self.textMargins()
        return rect.adjusted(margins.left() + 2, margins.top(), -margins.right() - 2, -margins.bottom())

    def displayed_text(self) -> str:
        """The text as painted: elided at the right while eliding()."""
        if not self.eliding():
            return self.text()
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self._text_rect().width())

    def paintEvent(self, event: QPaintEvent) -> None:
        if not self.eliding():
            super().paintEvent(event)
            return
        painter = QPainter(self)
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_PanelLineEdit, option, painter, self)
        painter.setPen(self.palette().color(QPalette.ColorRole.Text))
        painter.drawText(self._text_rect(), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                         self.displayed_text())
        painter.end()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        if self.property(THEME_PROPERTY) == "modern":
            self.setCursorPosition(0)


class SearchableChoice(BoundControl):
    def __init__(self, choices=(), parent=None):
        super().__init__(parent)
        self.combo = _ChoiceCombo(self)
        self.combo.setEditable(True)
        # Long names keep their start: elided at the right, never cut from the left.
        self.combo.setLineEdit(_ElidingLineEdit(self.combo))
        self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo.setMinimumContentsLength(6)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        # Every item is one line of text in one font. Without the promise the
        # list measures each item again at every style change: with the
        # 2222 object types, a reparent or re-theme of the Objects bar page
        # cost about 135 ms (natively; 7 ms with it), 70 ms of each theme
        # switch's park and again at its reattach.
        self.combo.view().setUniformItemSizes(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.combo)
        self._choices = ()
        self.replace_choices(tuple(choices), None)
        self.combo.activated.connect(self._activate)
        self.combo.lineEdit().textEdited.connect(self.edited)
        self.combo.lineEdit().editingFinished.connect(self.committed)
        self.combo.lineEdit().installEventFilter(self)

    def _activate(self, index):
        if 0 <= index < len(self._choices) and self._choices[index].enabled:
            self.set_binding_value(self._choices[index].value)
            self.edited.emit()
            self.committed.emit()
        else:
            self.set_binding_value(self._value)

    def choice_items(self):
        return self._choices

    def replace_choices(self, choices, current):
        text = self.combo.currentText() if self._draft else None
        blocked = self.combo.blockSignals(True)
        choices = tuple(choices)
        # Thousands of object types: refill the combo only when they changed.
        if choices != self._choices or self.combo.count() != len(choices):
            self._choices = choices
            self.combo.clear()
            self.combo.forget_row_width()
            for choice in self._choices:
                self.combo.addItem(choice.label, choice.value)
                item = self.combo.model().item(self.combo.count()-1)
                item.setEnabled(choice.enabled)
                item.setToolTip(choice.reason)
        self.set_binding_value(current)
        if text is not None:
            self.combo.setEditText(text)
        self.combo.blockSignals(blocked)

    def binding_value(self):
        text = self.combo.currentText()
        match = next((c for c in self._choices if c.label == text), None)
        if match is None:
            raise ValueError("Choose an available value")
        if not match.enabled and self._draft:
            raise ValueError(match.reason or "This choice is unavailable")
        return match.value

    def set_binding_value(self, value):
        self._value = value
        self.combo.setCurrentIndex(next((i for i, c in enumerate(self._choices) if c.value == value), -1))
        if self.combo.currentIndex() < 0:
            self.combo.setEditText("")

    def draft_focus_widget(self):
        return self.combo.lineEdit()

    def set_value_state(self, state):
        super().set_value_state(state)
        if state.value != "concrete":
            self.combo.setCurrentIndex(-1)
            self.combo.setEditText("")
            self.combo.lineEdit().setPlaceholderText(state.value.title())


LOOSE_GRID_SPACING = 4   # px between wrapped segments outside the Modern theme


class _SegmentGrid(QLayout):
    """Height-for-width grid: one natural row, then compact wrapped columns."""
    def __init__(self):
        super().__init__()
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(LOOSE_GRID_SPACING)   # SegmentedControl joins it (0) in the Modern theme

    def addItem(self, item):
        self.items.append(item)
        self.invalidate()

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        item = self.items.pop(index) if 0 <= index < len(self.items) else None
        self.invalidate()
        return item

    def _sizes(self):
        return [item.sizeHint() for item in self.items if not item.isEmpty()]

    def sizeHint(self):
        sizes = self._sizes()
        return QSize(sum(s.width() for s in sizes) + max(0, len(sizes)-1)*self.spacing(),
                     max((s.height() for s in sizes), default=0))

    def minimumSize(self):
        sizes = self._sizes()
        return QSize(max((s.width() for s in sizes), default=0),
                     max((s.height() for s in sizes), default=0))

    def hasHeightForWidth(self):
        return True

    def _columns(self, width):
        return self._grid(width)[0]

    def _grid(self, width: int) -> tuple[int, bool]:
        """(columns, regular): the most columns that fit ``width`` in regular
        cells (each as wide as the widest segment), else in columns as wide
        as their own widest segment (a narrow panel)."""
        sizes = self._sizes()
        if not sizes or self.sizeHint().width() <= width:
            return max(1, len(sizes)), False
        parent = self.parentWidget()
        modern = parent is not None and parent.property(THEME_PROPERTY) == "modern"
        for regular in ((True, False) if modern else (False,)):
            for columns in range((len(sizes)+1)//2, 1, -1):
                if sum(self._column_widths(columns, regular)) + (columns-1)*self.spacing() <= width:
                    return columns, regular
        return 1, False

    def _column_widths(self, columns: int, regular: bool = False) -> list[int]:
        sizes = self._sizes()
        if regular:
            return [max((size.width() for size in sizes), default=0)]*columns
        widths = [0]*columns
        for index, size in enumerate(sizes):
            column = index % columns
            widths[column] = max(widths[column], size.width())
        return widths

    def heightForWidth(self, width):
        count = len(self._sizes())
        rows = (count+self._columns(width)-1) // self._columns(width)
        return rows*self.minimumSize().height() + max(0, rows-1)*self.spacing()

    def setGeometry(self, rect):
        super().setGeometry(rect)
        items = [item for item in self.items if not item.isEmpty()]
        columns, regular = self._grid(rect.width())
        natural = self.sizeHint().width() <= rect.width()
        widths = ([item.sizeHint().width() for item in items] if natural
                  else self._column_widths(columns, regular))
        if not natural:
            extra = max(0, rect.width()-sum(widths)-(columns-1)*self.spacing())
            widths = [width + extra//columns + (column < extra % columns)
                      for column, width in enumerate(widths)]
        height = self.minimumSize().height()
        for index, item in enumerate(items):
            row, column = divmod(index, columns)
            x = rect.x()+sum(widths[:column])+column*self.spacing()
            item.setGeometry(QRect(x, rect.y()+row*(height+self.spacing()), widths[column], height))
        join_segments([item.widget() for item in items if isinstance(item.widget(), _SegmentButton)], columns)


class SegmentedControl(SearchableChoice):
    """Visible segments share stable-value choice semantics with searchable choices."""
    def __init__(self, choices=(), parent=None):
        self.buttons = []
        super().__init__(choices, parent)
        self.combo.hide()
        self._loose_spacing = self.layout().spacing()

    def event(self, event: QEvent) -> bool:
        if (event.type() == QEvent.Type.DynamicPropertyChange
                and bytes(event.propertyName()) == THEME_PROPERTY.encode()):
            self._sync_joint()
        return super().event(event)

    def _sync_joint(self) -> None:
        """In the Modern theme the segments abut as one joined control
        (join_segments); elsewhere (a Legacy dock) they keep their gaps."""
        modern = self.property(THEME_PROPERTY) == "modern"
        layout = self.layout()
        loose = LOOSE_GRID_SPACING if isinstance(layout, _SegmentGrid) else self._loose_spacing
        spacing = 0 if modern else loose
        if layout.spacing() != spacing:
            layout.setSpacing(spacing)

    def set_wrapping(self):
        old = self.layout()
        items = [old.takeAt(0) for _ in range(old.count())]
        # Moving the old layout to a temporary owner releases this widget's
        # layout without deleting the bound controls or their signal links.
        owner = QWidget()
        owner.setLayout(old)
        layout = _SegmentGrid()
        self.setLayout(layout)
        for item in items:
            layout.addItem(item)
        owner.deleteLater()
        self._sync_joint()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if isinstance(self.layout(), _SegmentGrid):
            # QFormLayout can retain the previous row height while its scroll
            # viewport changes width. Publish the new grid height as a minimum.
            self.setMinimumHeight(self.layout().heightForWidth(self.width()))

    def replace_choices(self, choices, current):
        super().replace_choices(choices, current)
        for button in self.buttons:
            self.layout().removeWidget(button)
            button.deleteLater()
        self.buttons = []
        for index, choice in enumerate(self._choices):
            button = _SegmentButton(choice.label, self)
            button.setCheckable(True)
            button.setChecked(choice.value == current)
            button.setEnabled(choice.enabled)
            button.setToolTip(choice.reason)
            button.clicked.connect(lambda _checked=False, i=index: self._activate(i))
            self.layout().addWidget(button)
            self.buttons.append(button)
            apply_theme(button)
        if not isinstance(self.layout(), _SegmentGrid):
            join_segments(self.buttons)

    def set_binding_value(self, value):
        super().set_binding_value(value)
        for button, choice in zip(self.buttons, self._choices):
            button.setChecked(choice.value == value)

    def _activate(self, index):
        if 0 <= index < len(self._choices) and self._choices[index].enabled:
            self.set_binding_value(self._choices[index].value)
            self.edited.emit()
            self.committed.emit()

    def draft_focus_widget(self):
        return next((b for b in self.buttons if b.isChecked()), self)

    def set_value_state(self, state):
        super().set_value_state(state)
        if state.value != "concrete":
            for button in self.buttons:
                button.setChecked(False)


class SwatchStrip(SearchableChoice):
    """A bounded row of swatches with all named slots in the searchable picker."""
    def __init__(self, choices=(), parent=None):
        self.buttons = []
        self._thumbnail_source = None
        self._decorated = None
        super().__init__(choices, parent)
        self.setMinimumWidth(150)
        self.setMaximumWidth(260)
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QCompleter
        self.combo.setIconSize(QSize(32, 16))
        # Search (X2): typing part of a slot's name lists every match.
        completer = self.combo.completer()
        completer.setFilterMode(Qt.MatchContains)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)

    def set_thumbnail_source(self, controller):
        """The controller whose slot thumbnails decorate the list (X2); the
        three quick-pick buttons keep the colour swatch."""
        self._thumbnail_source = controller
        self.redecorate()

    def redecorate(self):
        from ..bindings import _swatch, decoration_generation
        source = self._thumbnail_source
        generation = decoration_generation(source) if source is not None else None
        if generation == self._decorated:
            return
        self._decorated = generation
        for index, choice in enumerate(self._choices):
            self.combo.setItemIcon(index, _swatch(choice.value, source))

    def replace_choices(self, choices, current):
        super().replace_choices(choices, current)
        from ..bindings import _swatch
        for button in self.buttons:
            self.layout().removeWidget(button)
            button.deleteLater()
        self.buttons = []
        for index, choice in enumerate(self._choices[:3]):
            button = _SegmentButton(parent=self)
            button.setFixedSize(26, 26)
            button.setIcon(_swatch(choice.value))
            button.setToolTip(choice.reason or choice.label)
            button.setEnabled(choice.enabled)
            button.setCheckable(True)
            button.setChecked(choice.value == current)
            button.clicked.connect(lambda _checked=False, i=index: self._activate(i))
            self.layout().insertWidget(index, button)
            self.buttons.append(button)
            apply_theme(button)
        source = getattr(self, "_thumbnail_source", None)
        for index, choice in enumerate(self._choices):
            self.combo.setItemIcon(index, _swatch(choice.value, source))
        if source is not None:
            from ..bindings import decoration_generation
            self._decorated = decoration_generation(source)

    def set_binding_value(self, value):
        super().set_binding_value(value)
        for button, choice in zip(self.buttons, self._choices):
            button.setChecked(choice.value == value)


class ColourSwatch(BoundControl):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.button = QPushButton("Colour…", self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button)
        self.button.clicked.connect(self.choose_colour)
        self.button.installEventFilter(self)

    def binding_value(self):
        return self._value

    def set_binding_value(self, value):
        self._value = tuple(value) if value is not None else None
        if value is not None:
            self.button.setIcon(self._icon(QColor.fromRgbF(*value)))
        else:
            from PySide6.QtGui import QIcon
            self.button.setIcon(QIcon())

    def set_value_state(self, state):
        super().set_value_state(state)
        self.button.setText("Colour…" if state.value == "concrete" else state.value.title())

    @staticmethod
    def _icon(colour):
        from PySide6.QtGui import QIcon, QPixmap
        pixmap = QPixmap(18, 18)
        pixmap.fill(colour)
        return QIcon(pixmap)

    def set_preview_source(self, controller, field):
        """The controller and kernel field a live preview routes through
        (build_control sets it); None previews the swatch alone."""
        self._preview_source = (controller, field)

    def choose_colour(self):
        """Open the live-preview colour dialog (I11): OK commits one entry
        through the binding, Cancel restores the bound value."""
        from ..colour_dialog import ColourPreviewer
        controller, field = getattr(self, "_preview_source", (None, None))
        self._previewer = ColourPreviewer(self, controller, field, paint=self._paint, commit=self._commit,
                                          restore=self._restore)
        self._previewer.open(self._value or (0., 0., 0.))

    @property
    def dialog(self):
        previewer = getattr(self, "_previewer", None)
        return previewer.dialog if previewer is not None else None

    def _paint(self, rgb):
        self.button.setIcon(self._icon(QColor.fromRgbF(*rgb)))

    def _commit(self, rgb):
        self._value = tuple(rgb)
        self.edited.emit()
        self.committed.emit()

    def _restore(self):
        self.set_binding_value(self._value)

    def draft_focus_widget(self):
        return self.button
