"""Legacy cinematic tabs and editor homes; documents remain session-owned.
The existing dock editors move intact, preserving their pending edits and tables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QSignalBlocker, Qt, QRect, QRectF, QSize, QPointF
from PySide6.QtWidgets import QLayoutItem, QLayout, QTabBar, QVBoxLayout, QWidget, QStyle, QSlider

from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPolygonF, QFont, QPen

from ..bindings import Links
from ..key_strip import KeyStrip, FRAME_COLOUR
from .pages import CINEMATIC_TRACK_TABS as TRACK_TABS
from .template_tracks import CinematicTemplatePage
from .template_layout import (CINEMATIC_TAB_WIDTH_PX, CINEMATIC_TAB_ROW_COUNT, CINEMATIC_TAB_ROW_HEIGHT_PX, CINEMATIC_TAB_LEFT_PX,
    CINEMATIC_EDITOR_VISIBLE_HEIGHT_PX, CINEMATIC_BEVEL_WIDTH_PX, TIMELINE_THUMB_WIDTH_PX, TIMELINE_THUMB_HEIGHT_PX, CAPTURE_SCALE_RATIO)
from ..timers import call_later

if TYPE_CHECKING:
    from ..cinematics import CinematicsEditor
    from ..events_dock import EventsEditor
    from .lazy_dock import LazyDock
    from .pane import ClassicPage


TAB_PAGE_WIDTH_PX = round(206 / CAPTURE_SCALE_RATIO)
TAB_PAGE_HEIGHT_PX = 290
MAX_WIDGET_SIZE_PX = (1 << 24) - 1
KEY_TICK_THICKNESS_PX = 2
TIMELINE_POINT_WIDTH_PX = 4
TAB_BORDER_WIDTH_PX = 1 / CAPTURE_SCALE_RATIO
TIMELINE_TOP_INSET_PX = 9 / CAPTURE_SCALE_RATIO
TIMELINE_EDGE_WIDTH_PX = 1 / CAPTURE_SCALE_RATIO
TIMELINE_THUMB_TOP_INSET_PX = 2 / CAPTURE_SCALE_RATIO
TIMELINE_THUMB_BOTTOM_INSET_PX = 1 / CAPTURE_SCALE_RATIO
TAB_INACTIVE_COLOUR = "#f3f3f3"
TAB_SELECTED_COLOUR = "#f9f9f9"
TAB_FONT_STRETCH_PERCENT = 109
TAB_FONT_SIZE_PT = 9
TAB_SEAM_COLOUR = "#e5e5e5"
TIMELINE_THUMB_FACE_COLOUR = "#cccccc"
TIMELINE_THUMB_EDGE_COLOUR = "#cccccc"
TIMELINE_RAIL_WIDTH_PX = 6 / CAPTURE_SCALE_RATIO
TIMELINE_CENTRE_RATIO = 0.5
TIMELINE_RAIL_EDGE_COLOUR = "#d6d6d6"
TIMELINE_RAIL_FACE_COLOUR = "#e7eaea"
STRIP_OUTER_LIGHT_COLOUR = "white"
STRIP_FACE_COLOUR = "#e3e3e3"
STRIP_BEVEL_COLOUR = "#696969"
STRIP_OUTER_SHADE_COLOUR = "#a0a0a0"
STRIP_RECESS_COLOUR = "black"
STRIP_OUTER_SHADE_WIDTH_PX = 2 / CAPTURE_SCALE_RATIO
STRIP_MARKER_TOP_GAP_PX = 3 / CAPTURE_SCALE_RATIO
STRIP_MARKER_HEIGHT_PX = 2 / CAPTURE_SCALE_RATIO
STRIP_EDGE_COUNT = 2
# Each entry is (row, column, columns in that row), in controller slot order.
TAB_POSITIONS: tuple[tuple[int, int, int], ...] = (
    (2, 0, 3), (2, 1, 3), (2, 2, 3),
    (0, 0, 2), (0, 1, 2), (1, 0, 2), (1, 1, 2),
)


def collect_layout_widgets(layout: QLayout) -> list[QWidget]:
    widgets: list[QWidget] = []
    for index in range(layout.count()):
        item: QLayoutItem = layout.itemAt(index)
        if item.widget() is not None:
            widgets.append(item.widget())
        elif item.layout() is not None:
            widgets.extend(collect_layout_widgets(item.layout()))
    return widgets


def hide_non_key_widgets(editor: CinematicsEditor) -> list[QWidget]:
    # The Classic page owns frame, file, capture and playback controls.
    key_widgets: tuple[QWidget, ...] = (editor.table, editor.add_button, editor.delete_button,
        editor.link_button, editor.unlink_button, editor.notice, editor.warning, editor.actor_note)
    hidden_widgets: list[QWidget] = [widget for widget in collect_layout_widgets(editor.layout())
                                   if widget not in key_widgets and not widget.isHidden()]
    for widget in hidden_widgets:
        widget.hide()
    return hidden_widgets


class MultilineTabBar(QTabBar):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setUsesScrollButtons(False)
        self.setExpanding(False)

    def tabRect(self, index: int) -> QRect:
        # Win32 wraps the scalar tabs above the Camera/Target/Events row.
        row: int
        column: int
        columns: int
        row, column, columns = TAB_POSITIONS[index]
        left_px: int = round(column * CINEMATIC_TAB_WIDTH_PX / columns)
        right_px: int = round((column + 1) * CINEMATIC_TAB_WIDTH_PX / columns)
        return QRect(left_px, row * CINEMATIC_TAB_ROW_HEIGHT_PX, right_px - left_px, CINEMATIC_TAB_ROW_HEIGHT_PX)

    def sizeHint(self) -> QSize:
        return QSize(CINEMATIC_TAB_WIDTH_PX, CINEMATIC_TAB_ROW_HEIGHT_PX * CINEMATIC_TAB_ROW_COUNT)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        for index in range(self.count()):
            rectangle: QRect = self.tabRect(index)
            # Native tab labels consult Qt's single-row geometry and clip wrapped captions.
            painter.fillRect(rectangle, QColor(TAB_SELECTED_COLOUR if index == self.currentIndex() else TAB_INACTIVE_COLOUR))
            painter.setPen(QPen(QColor(TAB_SEAM_COLOUR), TAB_BORDER_WIDTH_PX))
            inset_px: float = TAB_BORDER_WIDTH_PX / 2
            # Shared edges are drawn once, so adjacent rows retain one physical seam.
            painter.drawLine(QPointF(rectangle.left(), rectangle.top() + inset_px),
                QPointF(rectangle.right() + 1, rectangle.top() + inset_px))
            painter.drawLine(QPointF(rectangle.left() + inset_px, rectangle.top()),
                QPointF(rectangle.left() + inset_px, rectangle.bottom() + 1))
            painter.setPen(QColor("black"))
            painter.drawText(rectangle, Qt.AlignmentFlag.AlignCenter, self.tabText(index))
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        for index in range(self.count()):
            if self.tabRect(index).contains(event.position().toPoint()):
                self.setCurrentIndex(index)
                event.accept()
                return


class CinematicTracks(QWidget):
    def __init__(self, page: ClassicPage, parent: QWidget) -> None:
        super().__init__(parent)
        self.page: ClassicPage = page
        self._links: Links = Links()
        self.tabs: QTabBar = MultilineTabBar(self)
        tab_font: QFont = QFont("MS Shell Dlg", TAB_FONT_SIZE_PT)
        # Original tab lettering is wider than the body font at the same glyph height.
        tab_font.setStretch(TAB_FONT_STRETCH_PERCENT)
        self.tabs.setFont(tab_font)
        self.tabs.setExpanding(False)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.setElideMode(Qt.TextElideMode.ElideNone)
        self.homes: dict[str, QWidget] = {}
        self.tabs.setGeometry(CINEMATIC_TAB_LEFT_PX, 0, CINEMATIC_TAB_WIDTH_PX, CINEMATIC_TAB_ROW_HEIGHT_PX * CINEMATIC_TAB_ROW_COUNT)
        self.template_page: CinematicTemplatePage = CinematicTemplatePage(page, self)
        self.template_page.setGeometry(CINEMATIC_TAB_LEFT_PX, CINEMATIC_TAB_ROW_HEIGHT_PX * CINEMATIC_TAB_ROW_COUNT,
            TAB_PAGE_WIDTH_PX, CINEMATIC_EDITOR_VISIBLE_HEIGHT_PX)
        self.extra_body: QWidget = QWidget(page.widget())
        layout: QVBoxLayout = QVBoxLayout(self.extra_body)
        layout.setContentsMargins(0, 0, 0, 0)
        for label, _slot in TRACK_TABS:
            self.tabs.addTab(label)
        for name in ("cinematics", "events"):
            home: QWidget = QWidget(self.extra_body)
            home_layout: QVBoxLayout = QVBoxLayout(home)
            home_layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(home)
            self.homes[name] = home
            page.pane.shell.docks[name].set_page_home(home)
        # ClassicPage owns controller refreshes: a slot listener here can reenter
        # the dock factory while its first editor is still attaching.
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.tabs.currentChanged, self._on_tabs_current_changed)
        self._links.connect(self.page.pane.shell.window.session.record_changed, self._on_session_record_changed)
        for name in self.homes:
            self._links.connect(self.page.pane.shell.docks[name].visibilityChanged, self._on_panel_visibility_changed)

    def _on_session_record_changed(self, key: str, _value: object) -> None:
        if key in ("cinematic.row", "replay.row") and self.page._built and self.page.can_refresh():
            call_later(0, self, self._refresh_template)

    def _on_panel_visibility_changed(self, visible: bool) -> None:
        if visible:
            self.template_page.restore_editors()
        elif self.page._built and self.page.can_refresh():
            self._refresh_template()

    def _refresh_template(self) -> None:
        selected: str = "events" if TRACK_TABS[self.tabs.currentIndex()][1] is None else "cinematics"
        dock: LazyDock = self.page.pane.shell.docks[selected]
        if dock.isHidden() and dock.is_built:
            editor: CinematicsEditor | EventsEditor = dock.editor
            if not self.template_page.refresh(self.tabs.currentIndex(), editor):
                return
            editor.layout().activate()
            editor.setMinimumHeight(editor.layout().minimumSize().height())
            self.extra_body.layout().invalidate()
            if self.page._built:
                self.page.template_layout.apply()

    def _on_tabs_current_changed(self, index: int) -> None:
        self.template_page.restore_editors()
        slot: int | None = TRACK_TABS[index][1]
        if slot is not None:
            self.page.pane.shell.window.controllers.cinematics.set("slot", slot)
        self._show_home()

    def select_events(self) -> None:
        self.tabs.setCurrentIndex(next(index for index, (_label, slot) in enumerate(TRACK_TABS) if slot is None))
        self._show_home()

    def refresh(self) -> None:
        if TRACK_TABS[self.tabs.currentIndex()][1] is not None:
            slot: int | None = self.page.pane.shell.window.controllers.cinematics.get("slot")
            index: int = next((index for index, (_label, value) in enumerate(TRACK_TABS) if value is not None and value == slot), 0)
            with QSignalBlocker(self.tabs):
                self.tabs.setCurrentIndex(index)
        self._show_home()

    def _show_home(self) -> None:
        selected: str = "events" if TRACK_TABS[self.tabs.currentIndex()][1] is None else "cinematics"
        for name, home in self.homes.items():
            home.setVisible(name == selected)
        if self.page.can_refresh():
            self.page.pane.shell.docks[selected].move_editor_home()
            self._refresh_template()

    def release(self) -> None:
        self.template_page.release()
        for name in self.homes:
            self.page.pane.shell.docks[name].clear_page_home()
        self._links.release()


class VerticalTimeline(QSlider):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setInvertedAppearance(True)
        self.setInvertedControls(True)

    def thumb_rectangle(self) -> QRect:
        travel_px: int = max(0, self.height() - TIMELINE_THUMB_HEIGHT_PX - round(TIMELINE_TOP_INSET_PX))
        top_px: int = round(TIMELINE_TOP_INSET_PX) + QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), self.value(), travel_px)
        return QRect((self.width() - TIMELINE_THUMB_WIDTH_PX) // 2, top_px,
            TIMELINE_THUMB_WIDTH_PX, TIMELINE_THUMB_HEIGHT_PX)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        rail: QRectF = QRectF((self.width() - TIMELINE_RAIL_WIDTH_PX) * TIMELINE_CENTRE_RATIO, 0, TIMELINE_RAIL_WIDTH_PX, self.height())
        painter.fillRect(rail, QColor(TIMELINE_RAIL_EDGE_COLOUR))
        painter.fillRect(rail.adjusted(TIMELINE_EDGE_WIDTH_PX, 0, -TIMELINE_EDGE_WIDTH_PX, 0),
            QColor(TIMELINE_RAIL_FACE_COLOUR))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        inset_px: float = TIMELINE_EDGE_WIDTH_PX / 2
        rectangle: QRectF = QRectF(self.thumb_rectangle()).adjusted(inset_px, inset_px + TIMELINE_THUMB_TOP_INSET_PX,
            -inset_px, -inset_px - TIMELINE_THUMB_BOTTOM_INSET_PX)
        thumb: QPolygonF = QPolygonF([rectangle.topLeft(),
            QPointF(rectangle.right() - TIMELINE_POINT_WIDTH_PX, rectangle.top()),
            QPointF(rectangle.right(), rectangle.center().y()),
            QPointF(rectangle.right() - TIMELINE_POINT_WIDTH_PX, rectangle.bottom()), rectangle.bottomLeft()])
        painter.setBrush(QColor(TIMELINE_THUMB_FACE_COLOUR))
        painter.setPen(QPen(QColor(TIMELINE_THUMB_EDGE_COLOUR), TIMELINE_EDGE_WIDTH_PX))
        painter.drawPolygon(thumb)
        painter.end()

    def _set_frame_from_pointer(self, event: QMouseEvent) -> None:
        travel_px: int = max(1, self.height() - TIMELINE_THUMB_HEIGHT_PX - round(TIMELINE_TOP_INSET_PX))
        top_px: int = round(event.position().y() - TIMELINE_THUMB_HEIGHT_PX / 2 - TIMELINE_TOP_INSET_PX)
        self.setValue(QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), top_px, travel_px))
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._set_frame_from_pointer(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._set_frame_from_pointer(event)
        else:
            super().mouseMoveEvent(event)


class VerticalKeyStrip(KeyStrip):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setMinimumHeight(0)
        self.setMaximumHeight(MAX_WIDGET_SIZE_PX)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        # Filled bands cover the outermost physical column at fractional scales.
        bounds: QRectF = QRectF(self.rect())
        painter.fillRect(bounds, QColor(STRIP_OUTER_LIGHT_COLOUR))
        painter.fillRect(bounds.adjusted(0, 0, -STRIP_OUTER_SHADE_WIDTH_PX, -STRIP_OUTER_SHADE_WIDTH_PX), QColor(STRIP_FACE_COLOUR))
        painter.fillRect(QRectF(0, 0, bounds.width(), CINEMATIC_BEVEL_WIDTH_PX), QColor(STRIP_BEVEL_COLOUR))
        painter.fillRect(QRectF(0, 0, CINEMATIC_BEVEL_WIDTH_PX, bounds.height()), QColor(STRIP_BEVEL_COLOUR))
        painter.fillRect(QRectF(0, 0, bounds.width(), STRIP_OUTER_SHADE_WIDTH_PX), QColor(STRIP_OUTER_SHADE_COLOUR))
        painter.fillRect(QRectF(0, 0, STRIP_OUTER_SHADE_WIDTH_PX, bounds.height()), QColor(STRIP_OUTER_SHADE_COLOUR))
        painter.fillRect(bounds.adjusted(CINEMATIC_BEVEL_WIDTH_PX, CINEMATIC_BEVEL_WIDTH_PX,
            -CINEMATIC_BEVEL_WIDTH_PX, -CINEMATIC_BEVEL_WIDTH_PX), QColor(STRIP_RECESS_COLOUR))
        low: int
        high: int
        low, high = self.range
        # Markers stay inside the recess instead of erasing its top and right edges.
        painter.setClipRect(self.rect().adjusted(CINEMATIC_BEVEL_WIDTH_PX, CINEMATIC_BEVEL_WIDTH_PX,
            -CINEMATIC_BEVEL_WIDTH_PX, -CINEMATIC_BEVEL_WIDTH_PX))
        interior_height_px: int = max(1, self.height() - CINEMATIC_BEVEL_WIDTH_PX * STRIP_EDGE_COUNT - 1)
        for frame in self.keys:
            y_px: int = CINEMATIC_BEVEL_WIDTH_PX + round((frame - low) / (high - low) * interior_height_px)
            painter.fillRect(QRect(0, y_px, self.width(), KEY_TICK_THICKNESS_PX), self.colour)
        marker_top_px: float = CINEMATIC_BEVEL_WIDTH_PX + STRIP_MARKER_TOP_GAP_PX
        marker_travel_px: float = max(0, self.height() - marker_top_px - CINEMATIC_BEVEL_WIDTH_PX - STRIP_MARKER_HEIGHT_PX)
        marker_y_px: float = marker_top_px + (self._frame - low) / (high - low) * marker_travel_px
        painter.fillRect(QRectF(0, marker_y_px, self.width(), STRIP_MARKER_HEIGHT_PX), QColor(FRAME_COLOUR))
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            low: int
            high: int
            low, high = self.range
            interior_height_px: int = max(1, self.height() - CINEMATIC_BEVEL_WIDTH_PX * STRIP_EDGE_COUNT - 1)
            frame: int = low + round((event.position().y() - CINEMATIC_BEVEL_WIDTH_PX) / interior_height_px * (high - low))
            self.frame_clicked.emit(max(low, min(high, frame)))
            event.accept()
            return
        super().mousePressEvent(event)
