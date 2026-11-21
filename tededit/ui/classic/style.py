"""The Classic style (the recorded test results): Qt's windowsvista style and its own
light palette, set widget by widget on Legacy's trees and, while Legacy is
mounted, on the shared chrome and the main window's top-level windows.

Never set on QApplication, never on a Modern-themed tree and never on the
window's workspace stack (the 3D view's render widget and native host).
Hidden wiring: while Legacy is mounted and no interface swap is running,
TopLevels is an application event filter (start_watching / stop_watching):
a widget polished under a Classic parent, and a window of the main window
polished or shown, takes Classic then. It is off during swaps, where every
widget gets several events and a Python call each cost tens of milliseconds;
the Legacy shell restyles what was built meanwhile (restyle_unstyled_descendants).
TopLevels also connects the menu bar's menus' aboutToShow, so a bar menu is
styled before it computes its size.
"""

from __future__ import annotations

import weakref
from math import ceil
from collections.abc import Iterator
from dataclasses import dataclass

import shiboken6
from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QAction, QTransform, QColor, QFont, QIcon, QKeySequence, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QAbstractItemView, QApplication, QCommonStyle, QLineEdit, QAbstractSpinBox, QMenu, QMenuBar, QProxyStyle, QStyle, QStyleFactory, QStyleHintReturn, QStyleOption, QStyleOptionComplex, QStyleOptionMenuItem, QStyleOptionToolButton, QStyleOptionViewItem, QTabBar, QTabWidget, QToolBar, QTreeView, QWidget

from ..theme import THEME_PENDING_PROPERTY

# LC-D12: the native Windows look Qt ships; the fallbacks keep the walk usable
# where the Windows style plugin is missing (never the application's style).
CLASSIC_STYLE_NAMES = ("windowsvista", "Windows", "Fusion")
# windowsvista reads its metrics from the OS theme through a window handle; on
# the offscreen platform (the test suite) a shown window has no real handle,
# the theme lookup fails and every metric becomes 0 (a checkbox indicator of
# 0x0 that no click can hit). There the plain Windows style stands in.
THEMELESS_PLATFORMS = frozenset({"offscreen", "minimal"})
THEME_PROPERTY = "tedTheme"            # shared with the Modern theme ("modern")
CLASSIC_MARK = "classic"
PRIOR_PROPERTY = "tedClassicPrior"     # the widget's style and palette before apply_classic
EXEMPT_PROPERTY = "tedClassicExempt"   # a subtree the walk never enters (the workspace stack)
OWNER_PROPERTY = "tedClassicOwner"     # "legacy": a Legacy-owned tree (keeps Classic while parked)
LEGACY_OWNER = "legacy"
READOUT_PROPERTY = "legacyReadout"
HEIGHT_PAGE_OBJECT_NAME = "classicPage_height"
ZONE_CONNECTIONS_KEY = "zones.connections"
# The original editor's light face (the reference captures), set explicitly:
# windowsvista's standardPalette() follows the OS colour scheme, so under the
# Windows dark scheme it is dark (seen in the M1 captures; offscreen it is light).
FACE_COLOUR = "#f0f0f0"
HIGHLIGHT_COLOUR = "#0078d7"
BASE_COLOUR = "#ffffff"
TEXT_COLOUR = "#000000"
DISABLED_TEXT_COLOUR = "#838383"
TOOLTIP_COLOUR = "#ffffe1"
# LF9: all capture measurements are physical pixels at 150%; Qt geometry is integral.
CHROME_REFERENCE_SCALE_RATIO = 1.5
CENTRE_RATIO = 0.5
COMMAND_ICON_SIZE_PX = round(16 / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_FACE_HEIGHT_PX = round(22 / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_BAR_HEIGHT_PX = round(27 / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_BUTTON_PITCH_PX = round(24 / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_FONT_SIZE_PX = round(12 / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_TEXT_GAP_PX = round(3 / CHROME_REFERENCE_SCALE_RATIO)
# These two reference captions start beside narrow marks inside the icon cell.
COMMAND_COMPACT_CAPTION_INSETS_PX: dict[str, int] = {
    "Animation": round(3 / CHROME_REFERENCE_SCALE_RATIO),
    "Cinematic": round(6 / CHROME_REFERENCE_SCALE_RATIO),
}
# The nine-letter reference captions span 49 and 47 physical pixels at 150%.
COMMAND_COMPACT_CAPTION_SPACING_PX: dict[str, float] = {
    "Animation": 2.5 / (8 * CHROME_REFERENCE_SCALE_RATIO),
    "Cinematic": 1 / (8 * CHROME_REFERENCE_SCALE_RATIO),
}
COMMAND_COMPACT_CAPTION_TOP_INSET_PX = 1 / CHROME_REFERENCE_SCALE_RATIO
COMMAND_CONTENT_INSET_PX = 0
COMMAND_SEPARATOR_HEIGHT_PX = 18 / CHROME_REFERENCE_SCALE_RATIO
COMMAND_SEPARATOR_WIDTH_PX = round(4 / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_PANEL_CAPTURE_PITCH_PX = 65
COMMAND_PANEL_PITCH_PX = round(COMMAND_PANEL_CAPTURE_PITCH_PX / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_CAPTION_WIDTH_PX = (COMMAND_PANEL_PITCH_PX - COMMAND_SEPARATOR_WIDTH_PX
    - COMMAND_CONTENT_INSET_PX - COMMAND_ICON_SIZE_PX - COMMAND_TEXT_GAP_PX - 1)
COMMAND_HANDLE_WIDTH_PX = round(11 / CHROME_REFERENCE_SCALE_RATIO)
COMMAND_GRIP_PITCH_PX = 4 / CHROME_REFERENCE_SCALE_RATIO
COMMAND_GRIP_DOT_PX = 1 / CHROME_REFERENCE_SCALE_RATIO
COMMAND_GRIP_BACKING_HEIGHT_PX = 22 / CHROME_REFERENCE_SCALE_RATIO
COMMAND_GRIP_BACKING_TOP_PX = 2 / CHROME_REFERENCE_SCALE_RATIO
COMMAND_SELECTED_FACE_COLOUR = "#e5f3ff"
COMMAND_SELECTED_EDGE_COLOUR = "#cce8ff"
COMBO_DISABLED_FRAME_COLOUR = "#c8c8c8"
EDIT_BOTTOM_INNER_COLOUR = "#e3e3e3"
COMMAND_GRIP_COLOUR = "#c3c3c3"
COMMAND_GRIP_LIGHT_COLOUR = "#e4e4e4"
CHROME_STROKE_WIDTH_PX = 1 / CHROME_REFERENCE_SCALE_RATIO
MENU_BAR_CONTENT_HEIGHT_PX = round(28 / CHROME_REFERENCE_SCALE_RATIO)
MENU_BAR_HEIGHT_PX = round(30 / CHROME_REFERENCE_SCALE_RATIO)
MENU_BAR_JUNCTION_COLOUR = "#f2f2f2"
MENU_BAR_ITEM_PADDING_PX = round(21 / CHROME_REFERENCE_SCALE_RATIO)
STATUS_BAR_HEIGHT_PX = round(27 / CHROME_REFERENCE_SCALE_RATIO)
STATUS_DIVIDER_HEIGHT_PX = 22 / CHROME_REFERENCE_SCALE_RATIO
STATUS_DIVIDER_TOP_PX = (STATUS_BAR_HEIGHT_PX - STATUS_DIVIDER_HEIGHT_PX) * CENTRE_RATIO
STATUS_TEXT_INSET_PX = round(1 / CHROME_REFERENCE_SCALE_RATIO)
STATUS_TEXT_TOP_INSET_PX = round(2 / CHROME_REFERENCE_SCALE_RATIO)
STATUS_TRAILING_EDGE_PX = 1
STATUS_REFERENCE_PANE_WIDTHS_PX = (160, 288, 582, 96, 118, 54, 60, 41, 49, 48)
STATUS_PANE_WIDTHS_PX: tuple[int, ...] = tuple(
    round(sum(STATUS_REFERENCE_PANE_WIDTHS_PX[:index + 1]) / CHROME_REFERENCE_SCALE_RATIO)
    - round(sum(STATUS_REFERENCE_PANE_WIDTHS_PX[:index]) / CHROME_REFERENCE_SCALE_RATIO)
    for index in range(len(STATUS_REFERENCE_PANE_WIDTHS_PX) - 1)) + (
        round(STATUS_REFERENCE_PANE_WIDTHS_PX[-1] / CHROME_REFERENCE_SCALE_RATIO) + STATUS_TRAILING_EDGE_PX,)
STATUS_NUM_TEXT_INSET_PX = round(3 / CHROME_REFERENCE_SCALE_RATIO)
GROUP_LABEL_INSET_PX = round(6 / CHROME_REFERENCE_SCALE_RATIO)
ITEM_TEXT_SHIFT_PX = round(2 / CHROME_REFERENCE_SCALE_RATIO)
MENU_REFERENCE_WIDTHS_PX = {"File": 448, "Edit": 310, "View": 368, "Tools": 421, "Help": 297}
SCROLL_THUMB_WIDTH_PX = 5 / CHROME_REFERENCE_SCALE_RATIO
SCROLL_EXTENT_PX = round(26 / CHROME_REFERENCE_SCALE_RATIO)
HEIGHT_SCROLL_EXTENT_PX = round(5 / CHROME_REFERENCE_SCALE_RATIO)
CONTROL_INDICATOR_CAPTURE_SIZE_PX = 20
CONTROL_INDICATOR_SIZE_PX = round(CONTROL_INDICATOR_CAPTURE_SIZE_PX / CHROME_REFERENCE_SCALE_RATIO)
COMBO_HEIGHT_PX = round(27 / CHROME_REFERENCE_SCALE_RATIO)
EDIT_HEIGHT_PX = round(34 / CHROME_REFERENCE_SCALE_RATIO)
SPIN_BUTTON_WIDTH_PX = round(15 / CHROME_REFERENCE_SCALE_RATIO)
SPIN_BUTTON_BEVEL_ROTATION_DEGREES = 180
TREE_ROW_HEIGHT_PX = round(22 / CHROME_REFERENCE_SCALE_RATIO)
LIST_ROW_HEIGHT_PX = round(19 / CHROME_REFERENCE_SCALE_RATIO)
VIEWPORT_FRAME_WIDTH_PX = round(2 / CHROME_REFERENCE_SCALE_RATIO)
DOCK_SEPARATOR_WIDTH_PX = round(6 / CHROME_REFERENCE_SCALE_RATIO)
BEVEL_OUTER_COLOUR = "#a0a0a0"
BEVEL_INNER_COLOUR = "#646464"
EDIT_BEVEL_INNER_COLOUR = "#696969"
SEPARATOR_COLOUR = "#848484"
SEPARATOR_LIGHT_COLOUR = "#f5f5f5"
TOOLBAR_BEVEL_COLOUR = "#dcdcdc"
STATUS_DIVIDER_COLOUR = "#d7d7d7"
SCROLL_THUMB_COLOUR = "#858585"
# LF8 measurements are logical pixels, converted from the 150% reference captures.
MENU_REFERENCE_SCALE_RATIO = 1.5
MENU_ROW_HEIGHT_PX = round(35 / MENU_REFERENCE_SCALE_RATIO)
MENU_LABEL_INSET_PX = 56 / MENU_REFERENCE_SCALE_RATIO
MENU_SHORTCUT_INSET_PX = 36 / MENU_REFERENCE_SCALE_RATIO
MENU_SHORTCUT_BEARING_PX = 1
MENU_COLUMN_GAP_PX = round(12 / MENU_REFERENCE_SCALE_RATIO)
MENU_SEPARATOR_INSET_PX = 13 / MENU_REFERENCE_SCALE_RATIO
MENU_SEPARATOR_HEIGHT_PX = 8
MENU_VERTICAL_MARGIN_PX = 1
MENU_LINE_WIDTH_PX = 1 / MENU_REFERENCE_SCALE_RATIO
MENU_FRAME_WIDTH_PX = 2 / MENU_REFERENCE_SCALE_RATIO
MENU_HIGHLIGHT_INSET_PX = 8 / MENU_REFERENCE_SCALE_RATIO
MENU_CHECK_LEFT_PX = 19 / MENU_REFERENCE_SCALE_RATIO
MENU_CHECK_WIDTH_PX = 13 / MENU_REFERENCE_SCALE_RATIO
MENU_CHECK_HEIGHT_PX = 9 / MENU_REFERENCE_SCALE_RATIO
MENU_CHECK_CORNER_RATIO = 0.35
MENU_CHECK_STROKE_PX = 1.5 / CHROME_REFERENCE_SCALE_RATIO
CONTROL_FRAME_COLOUR = "#838383"
COMBO_FRAME_COLOUR = "#8d8d8d"
CONTROL_ARROW_DISABLED_COLOUR = "#6d6d6d"
CONTROL_ARROW_TAPER_PX = 2
COMMAND_GRIP_DOT_COUNT = 5
COMMAND_GRIP_SHADE_SIZE_PX = 2 / CHROME_REFERENCE_SCALE_RATIO
# The reference's narrow film edge and compact inset fit Cinematic in one pitch.
COMMAND_FINAL_CAPTION_EXTENSION_PX = 0
COMMAND_FINAL_PANEL_CAPTION = "Cinematic"
CONTROL_TOP_EDGE_COLOUR = "#ececec"
CONTROL_DISABLED_FACE_COLOUR = "#f9f9f9"
CONTROL_DISABLED_BORDER_COLOUR = "#c3c3c3"
CONTROL_EMPTY_FACE_COLOUR = "#f3f3f3"
CONTROL_CHECK_WIDTH_PX = 10 / CHROME_REFERENCE_SCALE_RATIO
CONTROL_CHECK_HEIGHT_PX = 7 / CHROME_REFERENCE_SCALE_RATIO
CONTROL_CHECK_STROKE_PX = 1.5 / CHROME_REFERENCE_SCALE_RATIO
CONTROL_CAPTION_GAP_PX = round(5 / CHROME_REFERENCE_SCALE_RATIO)
CONTROL_TRAILING_CAPTION_GAP_PX = round(18 / CHROME_REFERENCE_SCALE_RATIO)
CONTROL_CAPTION_BEARING_PX = 1
CONTROL_LIGHT_COLOUR = "#fefefe"
CONTROL_CHECK_COLOUR = "#005fb8"
CONTROL_ARROW_WIDTH_PX = 5 / CHROME_REFERENCE_SCALE_RATIO
CONTROL_ARROW_HEIGHT_PX = 3 / CHROME_REFERENCE_SCALE_RATIO
COMBO_ARROW_WIDTH_PX = 11 / CHROME_REFERENCE_SCALE_RATIO
COMBO_ARROW_HEIGHT_PX = 6 / CHROME_REFERENCE_SCALE_RATIO
CONTROL_EMBOSS_OFFSET_PX = 1 / CHROME_REFERENCE_SCALE_RATIO
VIEWPORT_BOTTOM_INSET_PX = round(1 / CHROME_REFERENCE_SCALE_RATIO)
CONTROL_CORNER_RADIUS_PX = 2 / CHROME_REFERENCE_SCALE_RATIO
SCROLL_END_INSET_PX = round(26 / CHROME_REFERENCE_SCALE_RATIO)
ITEM_FRAME_COLOUR = "#828790"
INDICATOR_BORDER_COLOUR = "#626262"
FRAME_EDGE_COUNT = 2
MENU_ARROW_WIDTH_PX = 6 / MENU_REFERENCE_SCALE_RATIO
MENU_ARROW_HEIGHT_PX = 9 / MENU_REFERENCE_SCALE_RATIO
MENU_ARROW_INSET_PX = 29 / MENU_REFERENCE_SCALE_RATIO
MENU_FACE_COLOUR = "#f9f9f9"
MENU_FRAME_COLOUR = "#e5e5e5"
MENU_SEPARATOR_COLOUR = "#d7d7d7"
MENU_DISABLED_TEXT_COLOUR = "#9f9f9f"
MNEMONICS_VISIBLE_PROPERTY = "tedClassicMnemonicsVisible"
MENU_WATCHED_PROPERTY = "tedClassicMenuWatched"   # the menu's aboutToShow reaches TopLevels
DIALOG_WINDOW_TYPES = frozenset({Qt.WindowType.Window, Qt.WindowType.Dialog, Qt.WindowType.Tool,
                                 Qt.WindowType.Sheet})

CHROME_PIXEL_METRICS_PX: dict[QStyle.PixelMetric, int] = {
    QStyle.PixelMetric.PM_DockWidgetSeparatorExtent: DOCK_SEPARATOR_WIDTH_PX,
    QStyle.PixelMetric.PM_RadioButtonLabelSpacing: CONTROL_CAPTION_GAP_PX,
    QStyle.PixelMetric.PM_IndicatorWidth: CONTROL_INDICATOR_SIZE_PX,
    QStyle.PixelMetric.PM_IndicatorHeight: CONTROL_INDICATOR_SIZE_PX,
    QStyle.PixelMetric.PM_ExclusiveIndicatorWidth: CONTROL_INDICATOR_SIZE_PX,
    QStyle.PixelMetric.PM_ExclusiveIndicatorHeight: CONTROL_INDICATOR_SIZE_PX,
    QStyle.PixelMetric.PM_ScrollBarExtent: SCROLL_EXTENT_PX,
    QStyle.PixelMetric.PM_ToolBarIconSize: COMMAND_ICON_SIZE_PX,
    QStyle.PixelMetric.PM_ToolBarItemMargin: 0,
    QStyle.PixelMetric.PM_ToolBarItemSpacing: 0,
    QStyle.PixelMetric.PM_ToolBarFrameWidth: 0,
    QStyle.PixelMetric.PM_ToolBarHandleExtent: COMMAND_HANDLE_WIDTH_PX,
    QStyle.PixelMetric.PM_ToolBarSeparatorExtent: COMMAND_SEPARATOR_WIDTH_PX,
    QStyle.PixelMetric.PM_MenuBarVMargin: 0,
    QStyle.PixelMetric.PM_MenuBarHMargin: 0,
    QStyle.PixelMetric.PM_MenuBarItemSpacing: 0,
    QStyle.PixelMetric.PM_MenuBarPanelWidth: 0,
}

_style: QStyle | None = None
_style_pointer: int | None = None      # the C++ style; outlives its Python wrapper (see classic_style)
_palette: QPalette | None = None       # built once per Legacy mount; a swap sets it on many widgets


@dataclass(frozen=True)
class _Prior:
    """What apply_classic changed on one widget, so remove_classic can put it back."""
    had_style: bool
    style: QStyle | None
    had_palette: bool
    palette: QPalette
    palette_set: bool          # apply_classic set the Classic palette on it
    viewport_role: QPalette.ColorRole | None = None
    height_bounds_px: tuple[int, int] | None = None
    readout_style_sheet: str | None = None
    window_flags: Qt.WindowType | None = None
    auto_fill_background: bool | None = None


class ClassicStyle(QProxyStyle):
    """Own Legacy control skins, compact command buttons and fixed selection colours."""

    def drawPrimitive(self, element: QStyle.PrimitiveElement, option: QStyleOption,
                      painter: QPainter, widget: QWidget | None = None) -> None:
        if element in (QStyle.PrimitiveElement.PE_IndicatorCheckBox, QStyle.PrimitiveElement.PE_IndicatorRadioButton):
            self._draw_indicator(element, option, painter)
            return
        if element == QStyle.PrimitiveElement.PE_PanelLineEdit:
            readout: bool = isinstance(widget, QLineEdit) and widget.isReadOnly()
            face: str = FACE_COLOUR if readout or not option.state & QStyle.StateFlag.State_Enabled else BASE_COLOUR
            painter.fillRect(option.rect, QColor(face))
            if option.lineWidth:
                if widget is not None and isinstance(widget.parentWidget(), QAbstractSpinBox):
                    self._draw_sunken_frame(painter, QRectF(option.rect), EDIT_BEVEL_INNER_COLOUR)
                else:
                    self._draw_field_frame(painter, QRectF(option.rect))
                    inset_px: float = CHROME_STROKE_WIDTH_PX * FRAME_EDGE_COUNT
                    painter.fillRect(QRectF(option.rect).adjusted(inset_px, inset_px, -inset_px, -inset_px), QColor(face))
            return
        if element == QStyle.PrimitiveElement.PE_Frame and isinstance(widget, QAbstractItemView):
            if _item_view_face(widget) == FACE_COLOUR:
                self._draw_field_frame(painter, QRectF(option.rect))
                return
            painter.save()
            painter.setPen(QPen(QColor(ITEM_FRAME_COLOUR), CHROME_STROKE_WIDTH_PX))
            inset_px: float = CHROME_STROKE_WIDTH_PX * CENTRE_RATIO
            painter.drawRect(QRectF(option.rect).adjusted(inset_px, inset_px, -inset_px, -inset_px))
            painter.restore()
            return
        if element == QStyle.PrimitiveElement.PE_PanelItemViewRow:
            painter.fillRect(option.rect, QColor(_item_view_face(widget)))
            return
        if element == QStyle.PrimitiveElement.PE_FrameTabWidget:
            self._draw_sunken_frame(painter, QRectF(option.rect), BEVEL_INNER_COLOUR)
            edge_width_px: float = 1 / painter.deviceTransform().m11()
            painter.fillRect(QRectF(option.rect.left(), option.rect.bottom() + 1 - edge_width_px,
                                    option.rect.width(), edge_width_px), QColor(FACE_COLOUR))
            painter.fillRect(QRectF(option.rect.right() + 1 - edge_width_px * FRAME_EDGE_COUNT,
                                    option.rect.top(), edge_width_px, option.rect.height()), QColor(FACE_COLOUR))
            return
        if element == QStyle.PrimitiveElement.PE_FrameLineEdit:
            is_numeric: bool = widget is not None and isinstance(widget.parentWidget(), QAbstractSpinBox)
            if is_numeric:
                self._draw_sunken_frame(painter, QRectF(option.rect), EDIT_BEVEL_INNER_COLOUR)
            else:
                self._draw_field_frame(painter, QRectF(option.rect))
            return
        if element == QStyle.PrimitiveElement.PE_PanelButtonTool:
            # The original selected command has a pale blue face and perimeter.
            painter.fillRect(option.rect, QColor(FACE_COLOUR))
            if option.state & (QStyle.StateFlag.State_On | QStyle.StateFlag.State_Sunken):
                painter.fillRect(option.rect, QColor(COMMAND_SELECTED_EDGE_COLOUR))
                inset_px: float = CHROME_STROKE_WIDTH_PX
                painter.fillRect(QRectF(option.rect).adjusted(inset_px, inset_px, -inset_px, -inset_px),
                                 QColor(COMMAND_SELECTED_FACE_COLOUR))
            return
        if isinstance(widget, QMenu) and element in (
            QStyle.PrimitiveElement.PE_PanelMenu, QStyle.PrimitiveElement.PE_FrameMenu,
        ):
            frame: QRectF = QRectF(option.rect)
            painter.fillRect(frame, QColor(MENU_FRAME_COLOUR))
            # Snap the inner edges at the paint device's scale: half-pixel widget
            # widths at 150% must not leave a one-pixel frame on just one side.
            scale_ratio: float = painter.deviceTransform().m11()
            frame_px: int = round(MENU_FRAME_WIDTH_PX * scale_ratio)
            interior: QRectF = QRectF((round(frame.left() * scale_ratio) + frame_px) / scale_ratio,
                                      (round(frame.top() * scale_ratio) + frame_px) / scale_ratio,
                                      (round(frame.width() * scale_ratio) - 2 * frame_px) / scale_ratio,
                                      (round(frame.height() * scale_ratio) - 2 * frame_px) / scale_ratio)
            painter.fillRect(interior, QColor(MENU_FACE_COLOUR))
            return
        if element == QStyle.PrimitiveElement.PE_PanelItemViewItem:
            colour: str = HIGHLIGHT_COLOUR if option.state & QStyle.StateFlag.State_Selected else _item_view_face(widget)
            painter.fillRect(option.rect, QColor(colour))
            return
        if element == QStyle.PrimitiveElement.PE_IndicatorToolBarHandle:
            top_px: float = option.rect.center().y() - COMMAND_SEPARATOR_HEIGHT_PX * CENTRE_RATIO
            backing: QRectF = QRectF(option.rect)
            backing.setTop(option.rect.top() + COMMAND_GRIP_BACKING_TOP_PX)
            backing.setHeight(COMMAND_GRIP_BACKING_HEIGHT_PX)
            painter.fillRect(backing, QColor(BASE_COLOUR))
            dot_count: int = COMMAND_GRIP_DOT_COUNT
            for index in range(dot_count):
                for size_px, colour in ((COMMAND_GRIP_SHADE_SIZE_PX, COMMAND_GRIP_COLOUR),
                                        (COMMAND_GRIP_DOT_PX, COMMAND_GRIP_LIGHT_COLOUR)):
                    painter.fillRect(QRectF(option.rect.center().x(),
                        top_px + index * COMMAND_GRIP_PITCH_PX, size_px, size_px), QColor(colour))
            return
        if element == QStyle.PrimitiveElement.PE_IndicatorToolBarSeparator:
            # windowsvista can omit separators when the toolbar has no themed
            # background. Legacy's reference rebar always draws a vertical line.
            painter.save()
            left_px: float = option.rect.center().x()
            if isinstance(widget, QToolBar) and isinstance(option.styleObject, QWidget):
                bar: QToolBar = widget
                separator: QWidget = option.styleObject
                separators: list[QWidget] = [bar.widgetForAction(action) for action in bar.actions() if action.isSeparator()]
                if bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon:
                    # Qt translates the painter to styleObject but passes its toolbar as widget.
                    transform: QTransform = painter.deviceTransform()
                    scale_ratio: float = transform.m11()
                    bar_left_px: float = transform.dx() - separator.x() * scale_ratio
                    first: QWidget = separators[0]
                    first_left_px: int = round(bar_left_px + (first.x() + first.rect().center().x()) * scale_ratio)
                    target_px: int = round(first_left_px + separators.index(separator) * COMMAND_PANEL_CAPTURE_PITCH_PX * scale_ratio / CHROME_REFERENCE_SCALE_RATIO)
                    left_px = (target_px - transform.dx()) / scale_ratio
            top_px: float = option.rect.center().y() - COMMAND_SEPARATOR_HEIGHT_PX * CENTRE_RATIO
            # Keep both strokes visible at 100% as well as the 150% reference scale.
            stroke_width_px: float = 1 / painter.deviceTransform().m11()
            for offset_px, colour in ((0, SEPARATOR_COLOUR), (stroke_width_px, SEPARATOR_LIGHT_COLOUR)):
                painter.fillRect(QRectF(left_px + offset_px, top_px, stroke_width_px,
                                        COMMAND_SEPARATOR_HEIGHT_PX), QColor(colour))
            painter.restore()
            return
        if element == QStyle.PrimitiveElement.PE_FrameStatusBarItem:
            # LF9 panes draw their own boundaries; QStatusBar's item frames add unwanted gaps.
            return
        super().drawPrimitive(element, option, painter, widget)

    def drawItemText(self, painter: QPainter, rect: QRect, flags: int, palette: QPalette,
                     enabled: bool, text: str, textRole: QPalette.ColorRole = QPalette.ColorRole.NoRole) -> None:
        if not enabled:
            painter.save()
            painter.setPen(QColor(BASE_COLOUR))
            painter.drawText(QRectF(rect).translated(CONTROL_EMBOSS_OFFSET_PX, CONTROL_EMBOSS_OFFSET_PX), flags, text)
            painter.setPen(QColor(DISABLED_TEXT_COLOUR))
            painter.drawText(rect, flags, text)
            painter.restore()
            return
        super().drawItemText(painter, rect, flags, palette, enabled, text, textRole)

    def _draw_field_frame(self, painter: QPainter, rect: QRectF) -> None:
        painter.fillRect(rect, QColor(CONTROL_FRAME_COLOUR))
        painter.fillRect(QRectF(rect.left(), rect.top(), rect.width(), CHROME_STROKE_WIDTH_PX),
                         QColor(CONTROL_TOP_EDGE_COLOUR))
        painter.fillRect(QRectF(rect.left(), rect.top(), CHROME_STROKE_WIDTH_PX, rect.height()),
                         QColor(CONTROL_TOP_EDGE_COLOUR))
        inset_px: float = CHROME_STROKE_WIDTH_PX
        painter.fillRect(rect.adjusted(inset_px, inset_px, -inset_px, -inset_px), QColor(CONTROL_LIGHT_COLOUR))
        painter.fillRect(rect.adjusted(inset_px * FRAME_EDGE_COUNT, inset_px * FRAME_EDGE_COUNT, -inset_px * FRAME_EDGE_COUNT, -inset_px * FRAME_EDGE_COUNT), QColor(FACE_COLOUR))

    def _draw_indicator(self, element: QStyle.PrimitiveElement, option: QStyleOption, painter: QPainter) -> None:
        inset_px: float = CHROME_STROKE_WIDTH_PX * CENTRE_RATIO
        # Native indicator metrics round 20/1.5 to 13 logical pixels. Snap the
        # painted footprint independently so alternating device origins keep 20 pixels.
        scale_ratio: float = painter.deviceTransform().m11()
        indicator_size_px: int = round(CONTROL_INDICATOR_CAPTURE_SIZE_PX / CHROME_REFERENCE_SCALE_RATIO * scale_ratio)
        transform: QTransform = painter.deviceTransform()
        rect: QRectF = QRectF((round(option.rect.x() * scale_ratio + transform.dx()) - transform.dx()) / scale_ratio,
                             (round(option.rect.y() * scale_ratio + transform.dy()) - transform.dy()) / scale_ratio,
                             indicator_size_px / scale_ratio, indicator_size_px / scale_ratio)
        rect.adjust(inset_px, inset_px, -inset_px, -inset_px)
        checked: bool = bool(option.state & QStyle.StateFlag.State_On)
        enabled: bool = bool(option.state & QStyle.StateFlag.State_Enabled)
        border: str = INDICATOR_BORDER_COLOUR if enabled else CONTROL_DISABLED_BORDER_COLOUR
        face: str = CONTROL_EMPTY_FACE_COLOUR if enabled else CONTROL_DISABLED_FACE_COLOUR
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(CONTROL_CHECK_COLOUR if checked and enabled else border), CHROME_STROKE_WIDTH_PX))
        painter.setBrush(QColor(CONTROL_CHECK_COLOUR if checked and enabled else face))
        if element == QStyle.PrimitiveElement.PE_IndicatorRadioButton:
            painter.setBrush(QColor(face))
            painter.drawEllipse(rect)
            if checked:
                painter.setBrush(QColor(CONTROL_CHECK_COLOUR))
                painter.drawEllipse(rect.adjusted(CONTROL_CORNER_RADIUS_PX, CONTROL_CORNER_RADIUS_PX,
                                                   -CONTROL_CORNER_RADIUS_PX, -CONTROL_CORNER_RADIUS_PX))
        else:
            painter.drawRoundedRect(rect, CONTROL_CORNER_RADIUS_PX, CONTROL_CORNER_RADIUS_PX)
            if checked:
                check: QPainterPath = QPainterPath()
                check_left_px: float = rect.center().x() - CONTROL_CHECK_WIDTH_PX * CENTRE_RATIO
                check_top_px: float = rect.center().y() - CONTROL_CHECK_HEIGHT_PX * CENTRE_RATIO
                check.moveTo(check_left_px, check_top_px + CONTROL_CHECK_HEIGHT_PX * CENTRE_RATIO)
                check.lineTo(check_left_px + CONTROL_CHECK_WIDTH_PX * MENU_CHECK_CORNER_RATIO,
                             check_top_px + CONTROL_CHECK_HEIGHT_PX)
                check.lineTo(check_left_px + CONTROL_CHECK_WIDTH_PX, check_top_px)
                painter.setPen(QPen(QColor(BASE_COLOUR), CONTROL_CHECK_STROKE_PX))
                painter.drawPath(check)
        painter.restore()

    def _draw_control_arrow(self, painter: QPainter, rect: QRect, upwards: bool, enabled: bool, *, chevron: bool = False) -> None:
        centre: QRectF = QRectF(rect)
        width_px: float = COMBO_ARROW_WIDTH_PX if chevron else CONTROL_ARROW_WIDTH_PX
        height_px: float = COMBO_ARROW_HEIGHT_PX if chevron else CONTROL_ARROW_HEIGHT_PX
        colour: QColor = QColor(TEXT_COLOUR if enabled else CONTROL_ARROW_DISABLED_COLOUR)
        if chevron:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(colour, CHROME_STROKE_WIDTH_PX))
            chevron_path: QPainterPath = QPainterPath()
            chevron_path.moveTo(centre.center().x() - width_px * CENTRE_RATIO, centre.center().y() - height_px * CENTRE_RATIO)
            chevron_path.lineTo(centre.center().x(), centre.center().y() + height_px * CENTRE_RATIO)
            chevron_path.lineTo(centre.center().x() + width_px * CENTRE_RATIO, centre.center().y() - height_px * CENTRE_RATIO)
            painter.drawPath(chevron_path)
            painter.restore()
            return
        # The original spinner is a 5/3/1 device-pixel triangle, not a scaled path.
        # Fractional centres otherwise drop its first row and narrow it to four pixels.
        scale_ratio: float = painter.deviceTransform().m11()
        arrow_width_px: int = round(width_px * scale_ratio)
        arrow_height_px: int = round(height_px * scale_ratio)
        left_px: int = round(centre.center().x() * scale_ratio - arrow_width_px * CENTRE_RATIO)
        top_px: int = round(centre.center().y() * scale_ratio - arrow_height_px * CENTRE_RATIO)
        for row_index in range(arrow_height_px):
            row_width_px: int = max(1, arrow_width_px - CONTROL_ARROW_TAPER_PX * row_index)
            row_top_px: int = top_px + (arrow_height_px - 1 - row_index if upwards else row_index)
            painter.fillRect(QRectF((left_px + row_index) / scale_ratio, row_top_px / scale_ratio,
                                    row_width_px / scale_ratio, 1 / scale_ratio), colour)

    def _draw_sunken_frame(self, painter: QPainter, rect: QRectF, inner_colour: str) -> None:
        scale_ratio: float = painter.deviceTransform().m11()
        transform: QTransform = painter.deviceTransform()
        frame_rect: QRectF = QRectF((round(rect.left() * scale_ratio + transform.dx()) - transform.dx()) / scale_ratio,
            (round(rect.top() * scale_ratio + transform.dy()) - transform.dy()) / scale_ratio, round(rect.width() * scale_ratio) / scale_ratio,
            round(rect.height() * scale_ratio) / scale_ratio)
        painter.save()
        for colour in (BEVEL_OUTER_COLOUR, inner_colour):
            light_colour: str = EDIT_BOTTOM_INNER_COLOUR if colour == EDIT_BEVEL_INNER_COLOUR else BASE_COLOUR
            painter.fillRect(QRectF(frame_rect.left(), frame_rect.top(), frame_rect.width(), CHROME_STROKE_WIDTH_PX), QColor(colour))
            painter.fillRect(QRectF(frame_rect.left(), frame_rect.top(), CHROME_STROKE_WIDTH_PX, frame_rect.height()), QColor(colour))
            painter.fillRect(QRectF(frame_rect.left(), frame_rect.bottom() - CHROME_STROKE_WIDTH_PX,
                                    frame_rect.width(), CHROME_STROKE_WIDTH_PX), QColor(light_colour))
            painter.fillRect(QRectF(frame_rect.right() - CHROME_STROKE_WIDTH_PX, frame_rect.top(),
                                    CHROME_STROKE_WIDTH_PX, frame_rect.height()), QColor(light_colour))
            frame_rect.adjust(CHROME_STROKE_WIDTH_PX, CHROME_STROKE_WIDTH_PX,
                        -CHROME_STROKE_WIDTH_PX, -CHROME_STROKE_WIDTH_PX)
        painter.restore()

    def drawComplexControl(self, control: QStyle.ComplexControl, option: QStyleOptionComplex,
                           painter: QPainter, widget: QWidget | None = None) -> None:
        is_toolbar_button: bool = widget is not None and isinstance(widget.parentWidget(), QToolBar)
        if control == QStyle.ComplexControl.CC_ToolButton and is_toolbar_button:
            if option.features & QStyleOptionToolButton.ToolButtonFeature.Arrow:
                # Overflow arrows retain their native hit target and glyph.
                super().drawComplexControl(control, option, painter, widget)
                return
            # Vista paints a white native command face and insets its label again.
            # The original rebar has a flat gray face with only pressed commands recessed.
            self.drawPrimitive(QStyle.PrimitiveElement.PE_PanelButtonTool, option, painter, widget)
            self._draw_command_label(option, painter)
            return
        if control == QStyle.ComplexControl.CC_GroupBox:
            QCommonStyle.drawComplexControl(self, control, option, painter, widget)
            return
        if control == QStyle.ComplexControl.CC_ScrollBar:
            painter.fillRect(option.rect, QColor(FACE_COLOUR))
            thumb: QRectF = QRectF(self.subControlRect(control, option, QStyle.SubControl.SC_ScrollBarSlider, widget))
            if option.orientation == Qt.Orientation.Vertical:
                thumb.setLeft(thumb.center().x() - SCROLL_THUMB_WIDTH_PX * CENTRE_RATIO)
                thumb.setWidth(SCROLL_THUMB_WIDTH_PX)
            else:
                thumb.setTop(thumb.center().y() - SCROLL_THUMB_WIDTH_PX * CENTRE_RATIO)
                thumb.setHeight(SCROLL_THUMB_WIDTH_PX)
            # Align both edges to physical pixels; antialiasing widened the five-pixel thumb to six.
            scale_ratio: float = painter.deviceTransform().m11()
            transform: QTransform = painter.deviceTransform()
            thumb.moveLeft((round(thumb.left() * scale_ratio + transform.dx()) - transform.dx()) / scale_ratio)
            thumb.moveTop((round(thumb.top() * scale_ratio + transform.dy()) - transform.dy()) / scale_ratio)
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(SCROLL_THUMB_COLOUR))
            painter.drawRoundedRect(thumb, SCROLL_THUMB_WIDTH_PX * CENTRE_RATIO, SCROLL_THUMB_WIDTH_PX * CENTRE_RATIO)
            painter.restore()
            return
        if control == QStyle.ComplexControl.CC_ComboBox:
            # A device-pixel inset avoids diluting the reference grey at fractional DPI.
            frame_width_px: float = 1 / painter.deviceTransform().m11()
            enabled: bool = bool(option.state & QStyle.StateFlag.State_Enabled)
            painter.fillRect(option.rect, QColor(COMBO_FRAME_COLOUR if enabled else COMBO_DISABLED_FRAME_COLOUR))
            painter.fillRect(QRectF(option.rect).adjusted(frame_width_px, frame_width_px,
                -frame_width_px, -frame_width_px),
                QColor(BASE_COLOUR if option.state & QStyle.StateFlag.State_Enabled else FACE_COLOUR))
            if not enabled:
                interior: QRectF = QRectF(option.rect).adjusted(frame_width_px, frame_width_px, -frame_width_px, -frame_width_px)
                painter.fillRect(interior, QColor(CONTROL_LIGHT_COLOUR))
                painter.fillRect(interior.adjusted(frame_width_px, frame_width_px, -frame_width_px, -frame_width_px), QColor(FACE_COLOUR))
            arrow: QRect = self.subControlRect(control, option, QStyle.SubControl.SC_ComboBoxArrow, widget)
            self._draw_control_arrow(painter, arrow, False, bool(option.state & QStyle.StateFlag.State_Enabled), chevron=True)
            return
        if control == QStyle.ComplexControl.CC_SpinBox:
            painter.fillRect(option.rect, QColor(BASE_COLOUR if option.state & QStyle.StateFlag.State_Enabled else FACE_COLOUR))
            self._draw_sunken_frame(painter, QRectF(option.rect), EDIT_BEVEL_INNER_COLOUR)
            for sub_control in (QStyle.SubControl.SC_SpinBoxUp, QStyle.SubControl.SC_SpinBoxDown):
                button: QRect = self.subControlRect(control, option, sub_control, widget)
                painter.fillRect(button, QColor(FACE_COLOUR))
                # Reversing the sunken bevel gives the original raised spinner buttons.
                painter.save()
                button_centre: QPointF = QRectF(button).center()
                painter.translate(button_centre)
                painter.rotate(SPIN_BUTTON_BEVEL_ROTATION_DEGREES)
                painter.translate(-button_centre)
                self._draw_sunken_frame(painter, QRectF(button), BEVEL_INNER_COLOUR)
                painter.restore()
                step_enabled: QAbstractSpinBox.StepEnabledFlag = (
                    widget.stepEnabled() if isinstance(widget, QAbstractSpinBox) else option.stepEnabled)
                self._draw_control_arrow(painter, button, sub_control == QStyle.SubControl.SC_SpinBoxUp,
                                         bool(option.state & QStyle.StateFlag.State_Enabled) and bool(step_enabled &
                                             (QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
                                              if sub_control == QStyle.SubControl.SC_SpinBoxUp
                                              else QAbstractSpinBox.StepEnabledFlag.StepDownEnabled)))
            return
        super().drawComplexControl(control, option, painter, widget)

    def subControlRect(self, control: QStyle.ComplexControl, option: QStyleOptionComplex,
                       sub_control: QStyle.SubControl, widget: QWidget | None = None) -> QRect:
        rect: QRect = QRect(option.rect)
        inset_px: int = round(CHROME_STROKE_WIDTH_PX * FRAME_EDGE_COUNT)
        if control == QStyle.ComplexControl.CC_GroupBox:
            group_rect: QRect = QCommonStyle.subControlRect(self, control, option, sub_control, widget)
            if sub_control == QStyle.SubControl.SC_GroupBoxLabel:
                group_rect.moveLeft(rect.left() + GROUP_LABEL_INSET_PX)
            return group_rect
        if control == QStyle.ComplexControl.CC_ComboBox:
            if sub_control == QStyle.SubControl.SC_ComboBoxArrow:
                return QRect(rect.right() - SCROLL_EXTENT_PX, rect.top(), SCROLL_EXTENT_PX, rect.height())
            if sub_control == QStyle.SubControl.SC_ComboBoxEditField:
                return rect.adjusted(inset_px, inset_px, -SCROLL_EXTENT_PX, -inset_px)
        if control == QStyle.ComplexControl.CC_ScrollBar:
            if sub_control in (QStyle.SubControl.SC_ScrollBarAddLine, QStyle.SubControl.SC_ScrollBarSubLine):
                return QRect()
            if sub_control == QStyle.SubControl.SC_ScrollBarSlider:
                vertical: bool = option.orientation == Qt.Orientation.Vertical
                length_px: int = rect.height() if vertical else rect.width()
                available_px: int = max(0, length_px - SCROLL_END_INSET_PX * FRAME_EDGE_COUNT)
                range_units: int = option.maximum - option.minimum
                thumb_px: int = round(available_px * option.pageStep / max(1, range_units + option.pageStep))
                offset_px: int = SCROLL_END_INSET_PX + round((available_px - thumb_px) *
                    (option.sliderPosition - option.minimum) / max(1, range_units))
                return (QRect(rect.left(), rect.top() + offset_px, rect.width(), thumb_px) if vertical
                        else QRect(rect.left() + offset_px, rect.top(), thumb_px, rect.height()))
        if control == QStyle.ComplexControl.CC_SpinBox:
            # A child edit must not erase the second physical bevel stroke at 150%.
            inset_px = ceil(CHROME_STROKE_WIDTH_PX * FRAME_EDGE_COUNT)
            if sub_control in (QStyle.SubControl.SC_SpinBoxUp, QStyle.SubControl.SC_SpinBoxDown):
                interior: QRect = rect.adjusted(inset_px, inset_px, -inset_px, -inset_px)
                height_px: int = round(interior.height() * CENTRE_RATIO)
                is_up: bool = sub_control == QStyle.SubControl.SC_SpinBoxUp
                top_px: int = interior.top() if is_up else interior.top() + height_px
                button_height_px: int = height_px if is_up else interior.height() - height_px
                return QRect(interior.right() + 1 - SPIN_BUTTON_WIDTH_PX, top_px,
                             SPIN_BUTTON_WIDTH_PX, button_height_px)
            if sub_control == QStyle.SubControl.SC_SpinBoxEditField:
                return rect.adjusted(inset_px, inset_px, -SPIN_BUTTON_WIDTH_PX - inset_px, -inset_px)
        return super().subControlRect(control, option, sub_control, widget)

    def subElementRect(self, element: QStyle.SubElement, option: QStyleOption,
                       widget: QWidget | None = None) -> QRect:
        if element in (QStyle.SubElement.SE_CheckBoxIndicator, QStyle.SubElement.SE_CheckBoxContents,
                       QStyle.SubElement.SE_CheckBoxFocusRect, QStyle.SubElement.SE_RadioButtonIndicator,
                       QStyle.SubElement.SE_RadioButtonContents, QStyle.SubElement.SE_RadioButtonFocusRect):
            contents: QRect = QCommonStyle.subElementRect(self, element, option, widget)
            caption_first: bool = widget is not None and widget.layoutDirection() == Qt.LayoutDirection.RightToLeft
            if element == QStyle.SubElement.SE_CheckBoxContents and caption_first:
                # RTL captions align on the right; room on the left alone cannot
                # restore Fog Enabled's clipped leading bearing under windowsvista.
                contents.setLeft(option.rect.left())
                contents.setRight(contents.right() + CONTROL_CAPTION_BEARING_PX)
            return contents
        is_plain_tree_text: bool = (element == QStyle.SubElement.SE_ItemViewItemText
            and isinstance(widget, QTreeView) and not widget.rootIsDecorated())
        if is_plain_tree_text:
            text_rect: QRect = QCommonStyle.subElementRect(self, element, option, widget)
            return text_rect.translated(-ITEM_TEXT_SHIFT_PX, 0)
        if isinstance(widget, QTabWidget) and element == QStyle.SubElement.SE_TabWidgetTabContents:
            # The command bar owns the top bevel; reserve the measured side and bottom surround.
            return option.rect.adjusted(VIEWPORT_FRAME_WIDTH_PX, 0, -VIEWPORT_FRAME_WIDTH_PX, -VIEWPORT_BOTTOM_INSET_PX)
        return super().subElementRect(element, option, widget)

    def styleHint(self, hint: QStyle.StyleHint, option: QStyleOption | None = None,
                  widget: QWidget | None = None, returnData: QStyleHintReturn | None = None) -> int:
        if hint == QStyle.StyleHint.SH_EtchDisabledText:
            return 1
        if hint == QStyle.StyleHint.SH_UnderlineShortcut:
            if QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier:
                return 1
            owner: QWidget | None = widget
            while owner is not None:
                if owner.property(MNEMONICS_VISIBLE_PROPERTY):
                    return 1
                owner = owner.parentWidget()
            if QApplication.platformName() in THEMELESS_PLATFORMS:
                return 0
            return super().styleHint(hint, option, widget, returnData)
        if hint == QStyle.StyleHint.SH_Menu_Mask:
            return 0
        if isinstance(widget, QMenu) and hint == QStyle.StyleHint.SH_Menu_Scrollable:
            # LF-D1 keeps long lists inline; scroll them rather than splitting columns.
            return 1
        return super().styleHint(hint, option, widget, returnData)

    def pixelMetric(self, metric: QStyle.PixelMetric, option: QStyleOption | None = None,
                    widget: QWidget | None = None) -> int:
        if metric == QStyle.PixelMetric.PM_ScrollBarExtent:
            owner: QWidget | None = widget
            while owner is not None:
                if owner.objectName() == HEIGHT_PAGE_OBJECT_NAME:
                    return HEIGHT_SCROLL_EXTENT_PX
                owner = owner.parentWidget()
        if metric == QStyle.PixelMetric.PM_CheckBoxLabelSpacing:
            caption_first: bool = widget is not None and widget.layoutDirection() == Qt.LayoutDirection.RightToLeft
            return CONTROL_TRAILING_CAPTION_GAP_PX if caption_first else CONTROL_CAPTION_GAP_PX
        if metric == QStyle.PixelMetric.PM_DefaultFrameWidth and isinstance(widget, QTabWidget):
            return VIEWPORT_FRAME_WIDTH_PX
        if metric in CHROME_PIXEL_METRICS_PX:
            return CHROME_PIXEL_METRICS_PX[metric]
        if isinstance(widget, QMenu):
            if metric == QStyle.PixelMetric.PM_MenuScrollerHeight:
                # Reserve a complete row so clamped popups cannot expose two pixels of a caption.
                return MENU_ROW_HEIGHT_PX
            if metric == QStyle.PixelMetric.PM_MenuPanelWidth:
                return round(MENU_FRAME_WIDTH_PX)
            if metric == QStyle.PixelMetric.PM_MenuVMargin:
                return MENU_VERTICAL_MARGIN_PX
            if metric == QStyle.PixelMetric.PM_MenuHMargin:
                return 0
        return super().pixelMetric(metric, option, widget)

    def drawControl(self, element: QStyle.ControlElement, option: QStyleOption,
                    painter: QPainter, widget: QWidget | None = None) -> None:
        if element == QStyle.ControlElement.CE_MenuScroller:
            painter.fillRect(option.rect, QColor(MENU_FACE_COLOUR))
            self._draw_control_arrow(painter, option.rect, bool(option.state & QStyle.StateFlag.State_UpArrow), True)
            return
        if element == QStyle.ControlElement.CE_ComboBoxLabel:
            QCommonStyle.drawControl(self, element, option, painter, widget)
            return
        if element == QStyle.ControlElement.CE_RadioButtonLabel:
            caption_first: bool = widget is not None and widget.layoutDirection() == Qt.LayoutDirection.RightToLeft
            if caption_first:
                # Win32 right-button radios keep the caption at the left edge;
                # QCommonStyle's RTL right alignment hides List in the narrow pane.
                flags: int = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter) | int(Qt.TextFlag.TextHideMnemonic)
                self.drawItemText(painter, option.rect, flags, option.palette,
                                  bool(option.state & QStyle.StateFlag.State_Enabled), option.text,
                                  QPalette.ColorRole.WindowText)
                return
        if element in (QStyle.ControlElement.CE_CheckBox, QStyle.ControlElement.CE_RadioButton):
            QCommonStyle.drawControl(self, element, option, painter, widget)
            return
        is_command_label: bool = (element == QStyle.ControlElement.CE_ToolButtonLabel
                and isinstance(option, QStyleOptionToolButton) and widget is not None
                and isinstance(widget.parentWidget(), QToolBar))
        if is_command_label and not option.features & QStyleOptionToolButton.ToolButtonFeature.Arrow:
            self._draw_command_label(option, painter)
            return
        if element == QStyle.ControlElement.CE_ToolBar:
            painter.fillRect(option.rect, QColor(FACE_COLOUR))
            # The original menu/rebar junction consumes two physical rows above the flat face.
            for offset_px, colour in ((0, BEVEL_OUTER_COLOUR), (CHROME_STROKE_WIDTH_PX, BASE_COLOUR)):
                painter.fillRect(QRectF(option.rect.left(), option.rect.top() + offset_px,
                                        option.rect.width(), CHROME_STROKE_WIDTH_PX), QColor(colour))
            bottom_px: float = option.rect.bottom() + 1
            for colour in (BEVEL_INNER_COLOUR, BEVEL_OUTER_COLOUR, TOOLBAR_BEVEL_COLOUR):
                bottom_px -= CHROME_STROKE_WIDTH_PX
                painter.fillRect(QRectF(option.rect.left(), bottom_px, option.rect.width(),
                                        CHROME_STROKE_WIDTH_PX), QColor(colour))
            return
        if element == QStyle.ControlElement.CE_MenuBarItem and isinstance(option, QStyleOptionMenuItem):
            menu_item: QStyleOptionMenuItem = QStyleOptionMenuItem(option)
            menu_item.rect.setHeight(MENU_BAR_CONTENT_HEIGHT_PX)
            # QCommonStyle fills Button even when QMenuBar's Window role is white.
            painter.fillRect(option.rect, QColor(BASE_COLOUR))
            flags: int = int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextHideMnemonic)
            if self.styleHint(QStyle.StyleHint.SH_UnderlineShortcut, option, widget):
                flags = int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextShowMnemonic)
            painter.setPen(QColor(TEXT_COLOUR if option.state & QStyle.StateFlag.State_Enabled else DISABLED_TEXT_COLOUR))
            painter.drawText(menu_item.rect, flags, menu_item.text)
            self._draw_menu_bar_junction(painter, option.rect)
            return
        if element == QStyle.ControlElement.CE_MenuBarEmptyArea:
            painter.fillRect(option.rect, QColor(BASE_COLOUR))
            self._draw_menu_bar_junction(painter, option.rect)
            return
        if element == QStyle.ControlElement.CE_ItemViewItem and isinstance(option, QStyleOptionViewItem):
            item: QStyleOptionViewItem = QStyleOptionViewItem(option)
            if item.state & QStyle.StateFlag.State_Selected:
                # Native vista delegates can use Text instead of HighlightedText.
                item.palette.setColor(QPalette.ColorRole.Text, QColor(BASE_COLOUR))
                item.palette.setColor(QPalette.ColorRole.HighlightedText, QColor(BASE_COLOUR))
            QCommonStyle.drawControl(self, element, item, painter, widget)
            return
        if element != QStyle.ControlElement.CE_MenuItem or not isinstance(option, QStyleOptionMenuItem):
            super().drawControl(element, option, painter, widget)
            return
        row: QRectF = QRectF(option.rect)
        if isinstance(widget, QMenu) and widget.height() < widget.sizeHint().height():
            # QMenu scrolls by rows, but can offer a fragment beneath its scroll button.
            # Leave that fragment blank until keyboard/wheel scrolling reveals the whole command.
            frame_width_px: int = self.pixelMetric(QStyle.PixelMetric.PM_MenuPanelWidth, option, widget)
            last_row: QRect = widget.actionGeometry(widget.actions()[-1])
            has_more_below: bool = last_row.bottom() >= widget.height() - frame_width_px
            bottom_inset_px: int = MENU_ROW_HEIGHT_PX if has_more_below else frame_width_px
            if row.bottom() > widget.height() - bottom_inset_px:
                return
        # QMenu's item rectangles exclude its frame; offsets were measured from the popup edge.
        left_px: float = row.left() - self.pixelMetric(QStyle.PixelMetric.PM_MenuPanelWidth, option, widget)
        right_px: float = left_px + (widget.width() if widget is not None else row.width())
        painter.save()
        if option.menuItemType == QStyleOptionMenuItem.MenuItemType.Separator:
            painter.fillRect(QRectF(left_px + MENU_SEPARATOR_INSET_PX, row.center().y(),
                                    right_px - left_px - 2 * MENU_SEPARATOR_INSET_PX,
                                    MENU_LINE_WIDTH_PX), QColor(MENU_SEPARATOR_COLOUR))
            painter.restore()
            return
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(QRectF(left_px + MENU_HIGHLIGHT_INSET_PX, row.top(),
                                    right_px - left_px - 2 * MENU_HIGHLIGHT_INSET_PX, row.height()),
                             QColor(FACE_COLOUR))
        enabled: bool = bool(option.state & QStyle.StateFlag.State_Enabled)
        colour: QColor = QColor(TEXT_COLOUR if enabled else MENU_DISABLED_TEXT_COLOUR)
        painter.setPen(colour)
        painter.setFont(option.font)
        label: str
        separator: str
        shortcut: str
        label, separator, shortcut = option.text.partition("\t")
        text_rect: QRectF = QRectF(left_px + MENU_LABEL_INSET_PX, row.top(),
                                  right_px - left_px - MENU_LABEL_INSET_PX - MENU_SHORTCUT_INSET_PX,
                                  row.height())
        flags: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        mnemonic: Qt.TextFlag = Qt.TextFlag.TextShowMnemonic
        if not self.styleHint(QStyle.StyleHint.SH_UnderlineShortcut, option, widget):
            mnemonic = Qt.TextFlag.TextHideMnemonic
        painter.drawText(text_rect, int(flags) | int(mnemonic), label)
        if separator:
            painter.drawText(text_rect.adjusted(0, 0, MENU_SHORTCUT_BEARING_PX, 0),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, shortcut)
        if option.checked:
            check: QPainterPath = QPainterPath()
            check_left_px: float = left_px + MENU_CHECK_LEFT_PX
            check_top_px: float = row.center().y() - MENU_CHECK_HEIGHT_PX / 2
            check.moveTo(check_left_px, check_top_px + MENU_CHECK_HEIGHT_PX / 2)
            check.lineTo(check_left_px + MENU_CHECK_WIDTH_PX * MENU_CHECK_CORNER_RATIO,
                         check_top_px + MENU_CHECK_HEIGHT_PX)
            check.lineTo(check_left_px + MENU_CHECK_WIDTH_PX, check_top_px)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(colour, MENU_CHECK_STROKE_PX))
            painter.drawPath(check)
        elif not option.icon.isNull():
            icon_size_px: int = round(MENU_CHECK_WIDTH_PX)
            option.icon.paint(painter, round(left_px + MENU_CHECK_LEFT_PX),
                              round(row.center().y() - icon_size_px / 2), icon_size_px, icon_size_px,
                              Qt.AlignmentFlag.AlignCenter,
                              option.icon.Mode.Normal if enabled else option.icon.Mode.Disabled)
        if option.menuItemType == QStyleOptionMenuItem.MenuItemType.SubMenu:
            arrow_left_px: float = right_px - MENU_ARROW_INSET_PX
            arrow: QPainterPath = QPainterPath()
            arrow.moveTo(arrow_left_px, row.center().y() - MENU_ARROW_HEIGHT_PX / 2)
            arrow.lineTo(arrow_left_px + MENU_ARROW_WIDTH_PX, row.center().y())
            arrow.lineTo(arrow_left_px, row.center().y() + MENU_ARROW_HEIGHT_PX / 2)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(colour, MENU_LINE_WIDTH_PX))
            painter.drawPath(arrow)
        painter.restore()

    def _draw_menu_bar_junction(self, painter: QPainter, rect: QRect) -> None:
        bottom_px: float = rect.bottom() + 1
        for offset_px, colour in ((CHROME_STROKE_WIDTH_PX * FRAME_EDGE_COUNT, MENU_BAR_JUNCTION_COLOUR),
                                  (CHROME_STROKE_WIDTH_PX, FACE_COLOUR)):
            painter.fillRect(QRectF(rect.left(), bottom_px - offset_px, rect.width(), CHROME_STROKE_WIDTH_PX), QColor(colour))

    def _draw_command_label(self, option: QStyleOptionToolButton, painter: QPainter) -> None:
        # Native tool labels reserve DPI-scaled margins and elide these smaller
        # captions. Use the same compact content geometry as sizeFromContents.
        beside_icon: bool = option.toolButtonStyle == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        icon_left_px: float = (option.rect.left() + COMMAND_CONTENT_INSET_PX if beside_icon
            else option.rect.left() + (option.rect.width() - option.iconSize.width()) * CENTRE_RATIO)
        icon_top_px: float = option.rect.top() + (option.rect.height() - option.iconSize.height()) * CENTRE_RATIO
        enabled: bool = bool(option.state & QStyle.StateFlag.State_Enabled)
        icon_mode: QIcon.Mode = option.icon.Mode.Normal if enabled else option.icon.Mode.Disabled
        is_compact_caption: bool = beside_icon and option.text in COMMAND_COMPACT_CAPTION_INSETS_PX
        if not is_compact_caption:
            option.icon.paint(painter, round(icon_left_px), round(icon_top_px),
                              option.iconSize.width(), option.iconSize.height(), Qt.AlignmentFlag.AlignCenter,
                              icon_mode)
        if not beside_icon:
            return
        text_left_px: float = icon_left_px + COMMAND_COMPACT_CAPTION_INSETS_PX.get(
            option.text, option.iconSize.width() + COMMAND_TEXT_GAP_PX
        )
        text_rect: QRectF = QRectF(text_left_px, option.rect.top(),
                                   option.rect.right() + 1 - text_left_px, option.rect.height())
        if is_compact_caption:
            text_rect.translate(0, COMMAND_COMPACT_CAPTION_TOP_INSET_PX)
        painter.save()
        caption_font: QFont = QFont(option.font)
        caption_font.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
        if is_compact_caption:
            caption_font.setLetterSpacing(
                QFont.SpacingType.AbsoluteSpacing, COMMAND_COMPACT_CAPTION_SPACING_PX[option.text]
            )
        painter.setFont(caption_font)
        painter.setPen(QColor(TEXT_COLOUR if enabled else DISABLED_TEXT_COLOUR))
        # Keep glyph proportions intact; toolbar labels use the full button face.
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, option.text)
        painter.restore()
        if is_compact_caption:
            # Preserve the asterisk over the caption bearing, and avoid resampling
            # its 17-pixel SVG cell into an 11-logical-pixel (16.5 physical) face.
            painter.drawPixmap(QPointF(icon_left_px, icon_top_px), option.icon.pixmap(
                option.iconSize, painter.device().devicePixelRatioF(), icon_mode
            ))

    def sizeFromContents(self, kind: QStyle.ContentsType, option: QStyleOption,
                         size: QSize, widget: QWidget | None = None) -> QSize:
        if kind in (QStyle.ContentsType.CT_CheckBox, QStyle.ContentsType.CT_RadioButton):
            return QCommonStyle.sizeFromContents(self, kind, option, size, widget)
        if kind == QStyle.ContentsType.CT_MenuBarItem:
            return QSize(size.width() + MENU_BAR_ITEM_PADDING_PX, MENU_BAR_HEIGHT_PX)
        if kind == QStyle.ContentsType.CT_ItemViewItem:
            return QSize(size.width(), TREE_ROW_HEIGHT_PX if isinstance(widget, QTreeView) else LIST_ROW_HEIGHT_PX)
        if kind == QStyle.ContentsType.CT_ComboBox:
            native_size: QSize = super().sizeFromContents(kind, option, size, widget)
            return QSize(native_size.width(), COMBO_HEIGHT_PX)
        if kind in (QStyle.ContentsType.CT_SpinBox, QStyle.ContentsType.CT_LineEdit):
            native_size = super().sizeFromContents(kind, option, size, widget)
            return QSize(native_size.width(), EDIT_HEIGHT_PX)
        if kind == QStyle.ContentsType.CT_MenuItem and isinstance(option, QStyleOptionMenuItem):
            if option.menuItemType == QStyleOptionMenuItem.MenuItemType.Separator:
                return QSize(size.width(), MENU_SEPARATOR_HEIGHT_PX)
            # QMenu adds its widest shortcut to every row after this call.
            label: str = option.text.split("\t")[0].replace("&", "")
            width_px: float = (MENU_LABEL_INSET_PX + option.fontMetrics.horizontalAdvance(label)
                               + MENU_COLUMN_GAP_PX + MENU_SHORTCUT_INSET_PX)
            if isinstance(widget, QMenu):
                reference_width_px: int = MENU_REFERENCE_WIDTHS_PX.get(widget.title().replace("&", ""), 0)
                # Qt 6.12 leaves reservedShortcutWidth zero during its sizing pass,
                # then adds the widest visible action's shortcut to every row.
                shortcut_width_px: int = max((option.fontMetrics.horizontalAdvance(
                    action.text().partition("\t")[2] or action.shortcut().toString(QKeySequence.SequenceFormat.NativeText))
                    for action in widget.actions() if action.isVisible() and not action.isSeparator()), default=0)
                reference_content_width_px: float = (reference_width_px / MENU_REFERENCE_SCALE_RATIO
                    - shortcut_width_px - MENU_FRAME_WIDTH_PX * FRAME_EDGE_COUNT)
                if reference_width_px:
                    width_px = reference_content_width_px
            return QSize(round(width_px), MENU_ROW_HEIGHT_PX)
        is_command_button: bool = (kind == QStyle.ContentsType.CT_ToolButton
            and isinstance(option, QStyleOptionToolButton) and widget is not None
            and isinstance(widget.parentWidget(), QToolBar))
        if not is_command_button:
            return super().sizeFromContents(kind, option, size, widget)
        width_px: int = COMMAND_BUTTON_PITCH_PX
        if option.toolButtonStyle == Qt.ToolButtonStyle.ToolButtonTextBesideIcon:
            bar: QToolBar = widget.parentWidget()
            actions: list[QAction] = [action for action in bar.actions() if not action.isSeparator()]
            index: int = actions.index(widget.defaultAction()) if widget.defaultAction() in actions else 0
            # Round cumulative origins so fractional pitches do not accumulate error.
            pitch_px: float = COMMAND_PANEL_CAPTURE_PITCH_PX / CHROME_REFERENCE_SCALE_RATIO
            width_px = round((index + 1) * pitch_px) - round(index * pitch_px) - COMMAND_SEPARATOR_WIDTH_PX
            # The last panel caption can use trailing space without shifting another panel.
            if option.text == COMMAND_FINAL_PANEL_CAPTION:
                width_px += COMMAND_FINAL_CAPTION_EXTENSION_PX
        return QSize(width_px, COMMAND_FACE_HEIGHT_PX)


def classic_style() -> QStyle:
    """The one shared Classic QStyle instance (created at first use).

    PySide's QWidget.setStyle makes the style a child of the widget's Python
    wrapper, so the wrapper is invalidated when the last widget styled with it
    is destroyed, while the C++ style lives on in every other widget. The style
    is parented to the application (C++ owns it, so it is never deleted early)
    and a lost wrapper is rebuilt from the pointer, never replaced by a second
    style: two Classic styles would make "is this widget Classic" ambiguous."""
    global _style, _style_pointer
    if _style is not None and shiboken6.isValid(_style):
        return _style
    if _style_pointer is not None:
        _style = shiboken6.wrapInstance(_style_pointer, QStyle)
        return _style
    available = {name.lower(): name for name in QStyleFactory.keys()}
    names = CLASSIC_STYLE_NAMES
    if QApplication.platformName() in THEMELESS_PLATFORMS:
        names = tuple(name for name in names if name != "windowsvista")
    name = next(available[key.lower()] for key in names if key.lower() in available)
    _style = ClassicStyle(QStyleFactory.create(name))
    _style.setParent(QApplication.instance())
    _style_pointer = shiboken6.getCppPointer(_style)[0]
    return _style


def has_classic_style(widget: QWidget) -> bool:
    """True when the widget's actual style is the Classic style (compared by
    the C++ object, since its Python wrapper can be rebuilt)."""
    classic_style()
    return shiboken6.getCppPointer(widget.style())[0] == _style_pointer


def classic_palette() -> QPalette:
    """The Classic palette: a light grey face, white bases, black text and the
    blue highlight, whatever the OS colour scheme. Built at first use after
    refresh_classic_palette."""
    global _palette
    if _palette is None:
        _palette = _build_classic_palette()
    return _palette


def refresh_classic_palette() -> bool:
    """Rebuild the fixed Legacy palette. Returns whether it changed, so the caller
    sets it again only on the widgets that keep Classic while parked."""
    global _palette
    previous: QPalette | None = _palette
    _palette = _build_classic_palette()
    return previous is not None and _palette != previous


def reapply_classic_palette(root: QWidget) -> None:
    """Set the current Classic palette again wherever apply_classic set it in
    ``root``'s tree (its root and its separate windows); the style stays."""
    for widget in (root, *root.findChildren(QWidget)):
        prior = widget.property(PRIOR_PROPERTY)
        if is_classic(widget) and isinstance(prior, _Prior) and prior.palette_set:
            widget.setPalette(_widget_palette(widget))


def _item_view_face(widget: QWidget | None) -> str:
    view: QWidget | None = widget
    if view is not None and not isinstance(view, QAbstractItemView):
        view = view.parentWidget()
    # Connections are a readout in the reference; the editable zone and hint lists are white.
    return FACE_COLOUR if getattr(view, "key", None) == ZONE_CONNECTIONS_KEY else BASE_COLOUR


def _widget_palette(widget: QWidget) -> QPalette:
    is_viewport: bool = isinstance(widget.parentWidget(), QAbstractItemView) and widget.parentWidget().viewport() is widget
    if isinstance(widget, QMenuBar):
        palette: QPalette = QPalette(classic_palette())
        palette.setColor(QPalette.ColorRole.Button, QColor(BASE_COLOUR))
        palette.setColor(QPalette.ColorRole.Window, QColor(BASE_COLOUR))
        return palette
    if isinstance(widget, QLineEdit) and widget.isReadOnly():
        palette = QPalette(classic_palette())
        palette.setColor(QPalette.ColorRole.Base, QColor(FACE_COLOUR))
        palette.setColor(QPalette.ColorRole.Text, QColor(TEXT_COLOUR))
        return palette
    if not isinstance(widget, QAbstractItemView) and not is_viewport:
        return classic_palette()
    palette = QPalette(classic_palette())
    # Unavailable lists still represent white list fields, not grey dialog faces.
    palette.setColor(QPalette.ColorRole.Base, QColor(_item_view_face(widget)))
    if is_viewport or isinstance(widget, QAbstractItemView):
        # Native scroll areas can restore Window as their viewport role after polishing.
        # Both roles retain the measured field face when windowsvista repolishes the child.
        palette.setColor(QPalette.ColorRole.Window, QColor(_item_view_face(widget)))
    return palette


def _build_classic_palette() -> QPalette:
    face, base, text = QColor(FACE_COLOUR), QColor(BASE_COLOUR), QColor(TEXT_COLOUR)
    # QPalette(button, window) derives the bevel shades (light, mid, dark, shadow) from the face.
    palette = QPalette(face, face)
    roles = QPalette.ColorRole
    for role, colour in ((roles.WindowText, text), (roles.Text, text), (roles.ButtonText, text),
                         (roles.Base, base), (roles.AlternateBase, face.lighter(108)),
                         (roles.ToolTipBase, QColor(TOOLTIP_COLOUR)), (roles.ToolTipText, text),
                         (roles.PlaceholderText, QColor(DISABLED_TEXT_COLOUR)),
                         (roles.BrightText, base)):
        palette.setColor(role, colour)
    disabled = QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(disabled, role, QColor(DISABLED_TEXT_COLOUR))
    palette.setColor(disabled, roles.Base, face)
    system = classic_style().standardPalette()
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive, disabled):
        for role in (roles.Highlight, roles.HighlightedText, roles.Link, roles.LinkVisited):
            palette.setColor(group, role, system.color(group, role))
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive, disabled):
        palette.setColor(group, roles.Highlight, QColor(HIGHLIGHT_COLOUR))
        palette.setColor(group, roles.HighlightedText, base)
    return palette


def mark_exempt(widget: QWidget) -> None:
    widget.setProperty(EXEMPT_PROPERTY, True)


def mark_legacy_owned(widget: QWidget) -> None:
    widget.setProperty(OWNER_PROPERTY, LEGACY_OWNER)


def is_exempt(widget: QWidget) -> bool:
    """A tree Classic never enters: the workspace stack, a Modern tree, or one
    a theme batch has queued for Modern and not yet themed."""
    return (bool(widget.property(EXEMPT_PROPERTY)) or widget.property(THEME_PROPERTY) == "modern"
            or bool(widget.property(THEME_PENDING_PROPERTY)))


def _is_in_exempt_tree(widget: QWidget) -> bool:
    current = widget
    while current is not None:
        if is_exempt(current):
            return True
        current = current.parentWidget()
    return False


def _is_deferred_window(widget: QWidget) -> bool:
    """A hidden separate window not yet Classic waits for its own show (a menu,
    a popup, a new dialog: TopLevels styles it then). A hidden dialog already
    Classic (a dialog inside a dialog) is entered like the rest of the tree;
    a closed menu, even a Classic one, waits for its next show (§5.2)."""
    is_classic_dialog = is_classic(widget) and widget.windowType() in DIALOG_WINDOW_TYPES
    return widget.isWindow() and not widget.isVisible() and not is_classic_dialog


def is_classic(widget: QWidget) -> bool:
    return widget.property(THEME_PROPERTY) == CLASSIC_MARK


def is_legacy_owned(widget: QWidget) -> bool:
    """True when the widget, or an ancestor, is a root the Legacy shell owns (§5.3)."""
    current = widget
    while current is not None:
        if current.property(OWNER_PROPERTY) == LEGACY_OWNER:
            return True
        current = current.parentWidget()
    return False


def _style_widget(widget: QWidget, palette: bool) -> None:
    """The per-widget step: record the prior state once, then set the Classic
    style and, on a root or a separate window, the Classic palette (a palette
    does not propagate into a separate window)."""
    is_viewport: bool = isinstance(widget.parentWidget(), QAbstractItemView) and widget.parentWidget().viewport() is widget
    set_palette: bool = palette or widget.isWindow() or isinstance(widget, QAbstractItemView) or is_viewport or bool(widget.property(READOUT_PROPERTY))
    viewport_role: QPalette.ColorRole | None = (widget.viewport().backgroundRole()
        if isinstance(widget, QAbstractItemView) else None)
    had_style = widget.testAttribute(Qt.WidgetAttribute.WA_SetStyle)
    widget.setProperty(PRIOR_PROPERTY, _Prior(
        had_style, widget.style() if had_style else None,
        widget.testAttribute(Qt.WidgetAttribute.WA_SetPalette), QPalette(widget.palette()), set_palette, viewport_role,
        (widget.minimumHeight(), widget.maximumHeight()) if isinstance(widget, QMenuBar) else None,
        widget.styleSheet() if widget.property(READOUT_PROPERTY) else None,
        widget.windowFlags() if isinstance(widget, QMenu) else None,
        widget.autoFillBackground() if is_viewport else None))
    widget.setProperty(THEME_PROPERTY, CLASSIC_MARK)
    if widget.property(READOUT_PROPERTY):
        # A background-only stylesheet lets the application's dark Text role leak into readouts.
        widget.setStyleSheet("")
    is_open_menu: bool = isinstance(widget, QMenu) and widget.isVisible()
    if isinstance(widget, QMenu):
        # Native popup borders live outside QWidget.grab; let the proxy own every edge.
        widget.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
    widget.setStyle(classic_style())
    if isinstance(widget, QMenuBar):
        widget.setFixedHeight(MENU_BAR_HEIGHT_PX)
    if set_palette:
        widget.setPalette(_widget_palette(widget))
    if isinstance(widget, QAbstractItemView):
        # Scroll-area viewports can inherit the pane's face background role.
        widget.viewport().setBackgroundRole(QPalette.ColorRole.Base)
    if is_viewport:
        widget.setAutoFillBackground(True)
    if is_open_menu:
        # Changing native window flags hides a popup, including one retained through rollback.
        widget.show()


def restyle_unstyled_descendants(root: QWidget) -> list[QWidget]:
    """Style the descendants of a Classic tree that were built or shown while
    nothing watched it (Legacy away, or a swap running), as TopLevels would
    have. One flat listing (the docks hold about three thousand widgets); only
    a widget not yet Classic pays the walk up to ``root``. Returns the widgets
    styled."""
    styled: list[QWidget] = []
    for widget in root.findChildren(QWidget):
        if is_classic(widget) or _is_left_out(widget, root):
            continue
        styled.extend(apply_classic(widget, palette=False, skip_hidden_windows=True))
    return styled


def _is_left_out(widget: QWidget, root: QWidget) -> bool:
    """True when the widget, or an ancestor below ``root``, is exempt or a
    deferred window: the same two rules apply_classic's walk applies."""
    current = widget
    while current is not None and current is not root:
        if is_exempt(current) or _is_deferred_window(current):
            return True
        current = current.parentWidget()
    return False


def apply_classic(root: QWidget, *, palette: bool = True, skip_hidden_windows: bool = False) -> list[QWidget]:
    """Style ``root`` and its descendants, skipping exempt subtrees and widgets
    already Classic. The root gets the palette when ``palette``; every
    separate window in the walk always does. With ``skip_hidden_windows`` a
    deferred window below the root (_is_deferred_window: a closed menu) and
    its subtree are left for TopLevels to style when first shown: the shared
    chrome's thirty menus cost a swap more than everything else in it.
    Returns the widgets styled."""
    styled: list[QWidget] = []
    pending = [root]
    first = True
    while pending:
        widget = pending.pop()
        is_deferred = skip_hidden_windows and widget is not root and _is_deferred_window(widget)
        if is_exempt(widget) or is_deferred:
            first = False
            continue
        if not is_classic(widget):
            _style_widget(widget, palette and first)
            styled.append(widget)
        first = False
        # setStyle can materialise helpers (combo popups): list children after it.
        pending.extend(widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly))
    return styled


def _unstyle_widget(widget: QWidget) -> None:
    prior = widget.property(PRIOR_PROPERTY)
    widget.setProperty(THEME_PROPERTY, None)
    widget.setProperty(PRIOR_PROPERTY, None)
    if not isinstance(prior, _Prior):
        return
    # setStyle(None) gives the application's style back and clears WA_SetStyle,
    # so the widget follows a later application style again.
    if isinstance(widget, QAbstractItemView) and prior.viewport_role is not None:
        widget.viewport().setBackgroundRole(prior.viewport_role)
    is_open_menu: bool = isinstance(widget, QMenu) and widget.isVisible()
    if prior.window_flags is not None:
        widget.setWindowFlags(prior.window_flags)
    if prior.auto_fill_background is not None:
        widget.setAutoFillBackground(prior.auto_fill_background)
    if prior.height_bounds_px is not None:
        widget.setMinimumHeight(prior.height_bounds_px[0])
        widget.setMaximumHeight(prior.height_bounds_px[1])
    widget.setStyle(prior.style if prior.had_style else None)
    if prior.readout_style_sheet is not None:
        widget.setStyleSheet(prior.readout_style_sheet)
    if prior.had_palette:
        widget.setPalette(prior.palette)
    elif prior.palette_set:
        widget.setPalette(QPalette())     # an empty resolve mask clears WA_SetPalette
    if is_open_menu:
        widget.show()
    widget.update()


WINDOW_PALETTE_PROPERTY = "tedClassicWindowPalette"   # the main window's palette before Legacy mounted


def apply_classic_palette(window: QWidget) -> None:
    """The Classic palette alone on the main window, while Legacy is mounted.
    Docks and the status bar do not fill their own background, so the main
    window's face shows through them and between them; under the OS dark
    scheme that face is dark. The window keeps the application's style."""
    if window.property(WINDOW_PALETTE_PROPERTY) is not None:
        return
    had_palette = window.testAttribute(Qt.WidgetAttribute.WA_SetPalette)
    window.setProperty(WINDOW_PALETTE_PROPERTY, _Prior(False, None, had_palette, QPalette(window.palette()), True))
    window.setPalette(classic_palette())


def remove_classic_palette(window: QWidget) -> None:
    prior = window.property(WINDOW_PALETTE_PROPERTY)
    if not isinstance(prior, _Prior):
        return
    window.setProperty(WINDOW_PALETTE_PROPERTY, None)
    window.setPalette(prior.palette if prior.had_palette else QPalette())


def remove_classic(root: QWidget) -> list[QWidget]:
    """Restore every Classic widget of ``root``'s tree to its recorded state.
    A Legacy-owned tree inside it (the status panes, the profile combo in the
    menu bar) keeps Classic, as the docks do (§5.3)."""
    restored: list[QWidget] = []
    pending = [root]
    while pending:
        widget = pending.pop()
        if is_exempt(widget):            # never styled, so never walked (Modern's trees are large)
            continue
        if widget is not root and widget.property(OWNER_PROPERTY) == LEGACY_OWNER:
            continue
        pending.extend(widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly))
        if is_classic(widget):
            _unstyle_widget(widget)
            restored.append(widget)
    return restored


def _walk(root: QWidget, exempt: tuple[QWidget, ...]) -> Iterator[QWidget]:
    skipped: set[QWidget] = set()
    for widget in exempt:
        if widget is not None:
            skipped.add(widget)
            skipped.update(widget.findChildren(QWidget))
    for widget in (root, *root.findChildren(QWidget)):
        if widget in skipped or bool(widget.property(EXEMPT_PROPERTY)) or widget.property(THEME_PROPERTY) == "modern":
            continue
        yield widget


def classic_widgets(root: QWidget, exempt: tuple[QWidget, ...] = ()) -> list[QWidget]:
    """The non-exempt widgets of root's tree whose actual style is NOT the Classic style."""
    return [widget for widget in _walk(root, exempt) if not has_classic_style(widget)]


def unclassic_widgets(root: QWidget, exempt: tuple[QWidget, ...] = ()) -> list[QWidget]:
    """The non-exempt widgets of root's tree whose actual style IS the Classic style."""
    return [widget for widget in _walk(root, exempt) if has_classic_style(widget)]


def _belongs_to(widget: QWidget, window: QWidget) -> bool:
    """True when the widget's parent chain, or its transient parent, leads to ``window``."""
    current = widget.parentWidget()
    while current is not None:
        if current is window:
            return True
        current = current.parentWidget()
    handle = widget.windowHandle()
    transient = handle.transientParent() if handle is not None else None
    return transient is not None and transient is window.windowHandle()


class TopLevels(QObject):
    """The main window's top-level windows follow the mounted shell (§5.3):
    styled after each Legacy mount (style_windows) and when polished or
    shown under Legacy, unstyled at each Legacy unmount. Windows inside Legacy-owned trees are
    never tracked here; as children of Classic widgets they are styled with
    their tree.

    The application filter runs only between start_watching (after a swap to
    Legacy settles) and stop_watching (the start of Legacy's unmount): Modern
    never pays it, and a swap does not pay a Python call per event."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self.window = window
        self.classic = False
        # The top-level windows this object styled, by C++ pointer: the
        # destroyed signal carries a plain QObject wrapper, never the widget's.
        self._styled: dict[int, weakref.ref] = {}
        # Windows whose destroyed signal already reaches _forget: connected
        # once per window lifetime, however many swaps restyle it.
        self._watching: set[int] = set()
        self.is_watching = False

    def _candidates(self, *, include_hidden_dialogs: bool) -> list[QWidget]:
        """The main window's top-level windows outside Legacy's trees: the open
        ones, and with ``include_hidden_dialogs`` the hidden dialogs and tool
        windows. Hidden popups (menus, combo lists, tooltips) are most of the
        application's top-level widgets and are left out: a menu is styled
        as it opens (aboutToShow), a combo list with its combo."""
        candidates: list[QWidget] = []
        for widget in QApplication.topLevelWidgets():
            is_listed = widget.isVisible() or (include_hidden_dialogs and widget.windowType() in DIALOG_WINDOW_TYPES)
            if is_listed and self._is_candidate(widget):
                candidates.append(widget)
        return candidates

    def _is_candidate(self, widget: QWidget) -> bool:
        """A window of the main window itself: parented to it (or to a dialog
        of it), or parentless and tied to it. A window parented to another
        widget (a combo's list, a tool button's menu) follows that widget
        instead (_style_arrived): a Modern tree built while Legacy is mounted
        (the idle prebuild) is not themed yet, and its popups must never take
        Classic."""
        is_other_window = widget is not self.window and shiboken6.isValid(widget)
        return (is_other_window and self._is_window_owned(widget) and _belongs_to(widget, self.window)
                and not is_legacy_owned(widget) and not is_exempt(widget))

    def _is_window_owned(self, widget: QWidget) -> bool:
        """Parented to the main window or to nothing, directly or through a
        chain of dialogs (a dialog opened from a dialog); never through a
        Modern-themed dialog, whose own dialogs stay Modern."""
        owner = widget.parentWidget()
        while owner is not None and owner is not self.window:
            is_dialog = owner.isWindow() and owner.windowType() in DIALOG_WINDOW_TYPES
            if not is_dialog or is_exempt(owner):
                return False
            owner = owner.parentWidget()
        return True

    def _watch_menus(self, menus: list[QMenu]) -> None:
        """Connect aboutToShow once per menu (the mark is a property, so it dies
        with the menu). Only the menu bar's own menus are listed at mount
        (walking every submenu's actions cost more than the rest of
        TopLevels); a submenu is connected when its parent opens."""
        for menu in menus:
            if not menu.property(MENU_WATCHED_PROPERTY):
                menu.setProperty(MENU_WATCHED_PROPERTY, True)
                menu.aboutToShow.connect(self._on_menu_about_to_show)

    def _on_menu_about_to_show(self) -> None:
        menu = self.sender()
        assert isinstance(menu, QMenu), "only _watch_menus connects this slot, to menus"
        if not self.classic:      # the connections stay while Modern is mounted; a menu opens plain there
            return
        self._watch_menus([action.menu() for action in menu.actions() if action.menu() is not None])
        if self._is_candidate(menu):
            self._style_window(menu)

    def start_watching(self) -> None:
        if not self.is_watching:
            QApplication.instance().installEventFilter(self)
            self.is_watching = True

    def stop_watching(self) -> None:
        if self.is_watching:
            QApplication.instance().removeEventFilter(self)
            self.is_watching = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        # Called for every event in the application: the type test comes first.
        kind = event.type()
        show_mnemonics: bool | None = None
        if kind == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Alt:
                show_mnemonics = True
            elif event.key() == Qt.Key.Key_Escape:
                show_mnemonics = False
        elif kind == QEvent.Type.MouseButtonPress:
            show_mnemonics = False
        elif kind == QEvent.Type.WindowDeactivate and watched is self.window:
            show_mnemonics = False
        if show_mnemonics is not None and shiboken6.isValid(self.window):
            if bool(self.window.property(MNEMONICS_VISIBLE_PROPERTY)) != show_mnemonics:
                self.window.setProperty(MNEMONICS_VISIBLE_PROPERTY, show_mnemonics)
                self.window.menuBar().update()
        if kind != QEvent.Type.Polish and kind != QEvent.Type.Show:
            return False
        if isinstance(watched, QWidget) and self.classic and not is_classic(watched):
            self._style_arrived(watched)
        return False

    def _style_arrived(self, widget: QWidget) -> None:
        """A widget polished or shown under Legacy takes Classic when its owner
        is Classic (a control's context menu; a completer popup, which has no
        parent and names its line edit as focus proxy), when it is a dock tab
        strip QMainWindow made (it shows only Legacy's docks), or when it is
        another window of the main window (a dialog, a QMenu(window)). A
        window outside Legacy's trees is tracked, so unmount removes it."""
        parent = widget.parentWidget()
        owner = parent if parent is not None else widget.focusProxy()
        # A Classic owner inside a Modern or pending-Modern tree (a dialog a
        # theme batch has queued) does not pass Classic on.
        is_in_modern_tree = is_exempt(widget) or (owner is not None and _is_in_exempt_tree(owner))
        if is_in_modern_tree:
            return
        is_owner_classic = owner is not None and is_classic(owner)
        is_dock_tab_strip = isinstance(widget, QTabBar) and parent is self.window
        is_own_top_level = widget.isWindow() and self._is_candidate(widget)
        if not (is_owner_classic or is_dock_tab_strip or is_own_top_level):
            return
        if widget.isWindow() and not is_legacy_owned(widget):
            self._style_window(widget)
        else:
            apply_classic(widget, palette=False, skip_hidden_windows=True)

    def _style_window(self, widget: QWidget) -> None:
        if not is_classic(widget):
            apply_classic(widget, skip_hidden_windows=True)      # its closed menus wait for their show
            pointer = shiboken6.getCppPointer(widget)[0]
            self._styled[pointer] = weakref.ref(widget)
            if pointer not in self._watching:
                # Drop the entry when the window goes, not only at the next unmount.
                self._watching.add(pointer)
                widget.destroyed.connect(self._forget)

    def _forget(self, destroyed: QObject) -> None:
        pointer = shiboken6.getCppPointer(destroyed)[0]
        self._styled.pop(pointer, None)
        self._watching.discard(pointer)

    def mount(self) -> None:
        """Legacy mounted: style each menu bar menu as it opens. The open
        windows and hidden dialogs wait for style_windows, which the shell
        runs once the swap ends (at once outside a swap): a swap's timing
        then never pays the scan of every top-level widget."""
        self.classic = True
        self.window.setProperty(MNEMONICS_VISIBLE_PROPERTY, False)
        bar_menus = [action.menu() for action in self.window.menuBar().actions() if action.menu() is not None]
        self._watch_menus(bar_menus)

    def style_windows(self) -> None:
        """Style the open windows and hidden dialogs of the main window, and
        the children added meanwhile to windows already Classic; the Legacy
        shell runs it after each mount, once the swap ends."""
        for widget in self._candidates(include_hidden_dialogs=True):
            if is_classic(widget):
                # A dialog inside it is scanned with it (_is_left_out enters hidden Classic windows).
                restyle_unstyled_descendants(widget)
            else:
                self._style_window(widget)

    def unmount(self) -> None:
        """Legacy unmounted (or rolled back): remove Classic from every window
        this object styled, open or hidden, and from any open one it did not."""
        self.stop_watching()
        self.classic = False
        self.window.setProperty(MNEMONICS_VISIBLE_PROPERTY, None)
        windows = {id(widget): widget for widget in self._candidates(include_hidden_dialogs=False)}
        for ref in self._styled.values():
            widget = ref()
            if widget is not None and shiboken6.isValid(widget) and not is_legacy_owned(widget):
                windows[id(widget)] = widget
        self._styled.clear()
        for widget in windows.values():
            if is_classic(widget):
                remove_classic(widget)

    def tracked(self) -> list[QWidget]:
        return [widget for widget in (ref() for ref in self._styled.values())
                if widget is not None and shiboken6.isValid(widget)]
