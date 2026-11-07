"""Legacy cinematic tabs and editor homes; documents remain session-owned.
The existing dock editors move intact, preserving their pending edits and tables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QSignalBlocker, Qt, QRect
from PySide6.QtWidgets import QLayoutItem, QLayout, QTabBar, QVBoxLayout, QWidget

from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent

from ..bindings import Links
from ..key_strip import KeyStrip, FRAME_COLOUR
from .pages import CINEMATIC_TRACK_TABS as TRACK_TABS
from .template_tracks import CinematicTemplatePage
from ..timers import call_later

if TYPE_CHECKING:
    from ..cinematics import CinematicsEditor
    from ..events_dock import EventsEditor
    from .lazy_dock import LazyDock
    from .pane import ClassicPage


TAB_PAGE_WIDTH_PX = 207
TAB_PAGE_HEIGHT_PX = 290
MAX_WIDGET_SIZE_PX = (1 << 24) - 1
KEY_TICK_THICKNESS_PX = 2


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


class CinematicTracks(QWidget):
    def __init__(self, page: ClassicPage, parent: QWidget) -> None:
        super().__init__(parent)
        self.page: ClassicPage = page
        self._links: Links = Links()
        self.tabs: QTabBar = QTabBar(self)
        self.tabs.setExpanding(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideNone)
        self.homes: dict[str, QWidget] = {}
        layout: QVBoxLayout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs)
        self.template_page: CinematicTemplatePage = CinematicTemplatePage(page, self)
        self.template_page.setFixedSize(TAB_PAGE_WIDTH_PX, TAB_PAGE_HEIGHT_PX)
        layout.addWidget(self.template_page, alignment=Qt.AlignmentFlag.AlignRight)
        for label, _slot in TRACK_TABS:
            self.tabs.addTab(label)
        for name in ("cinematics", "events"):
            home: QWidget = QWidget(self)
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
            self.layout().invalidate()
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


class VerticalKeyStrip(KeyStrip):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setMinimumHeight(0)
        self.setMaximumHeight(MAX_WIDGET_SIZE_PX)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        painter.fillRect(self.rect(), QColor("black"))
        low: int
        high: int
        low, high = self.range
        for frame in self.keys:
            y_px: int = round((frame - low) / (high - low) * max(1, self.height() - 1))
            painter.fillRect(QRect(0, y_px, self.width(), KEY_TICK_THICKNESS_PX), self.colour)
        y_px = round((self._frame - low) / (high - low) * max(1, self.height() - 1))
        painter.fillRect(QRect(0, y_px, self.width(), 1), QColor(FRAME_COLOUR))
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            low: int
            high: int
            low, high = self.range
            frame: int = low + round(event.position().y() / max(1, self.height() - 1) * (high - low))
            self.frame_clicked.emit(max(low, min(high, frame)))
            event.accept()
            return
        super().mousePressEvent(event)
