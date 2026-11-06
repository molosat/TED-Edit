"""Legacy cinematic tabs and editor homes; documents remain session-owned.
The existing dock editors move intact, preserving their pending edits and tables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QLayoutItem, QLayout, QTabBar, QVBoxLayout, QWidget

from ..bindings import Links
from .pages import CINEMATIC_TRACK_TABS as TRACK_TABS

if TYPE_CHECKING:
    from ..cinematics import CinematicsEditor
    from .pane import ClassicPage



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
        self._links.connect(self.tabs.currentChanged, self._on_tabs_current_changed)
        self.refresh()

    def _on_tabs_current_changed(self, index: int) -> None:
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

    def release(self) -> None:
        for name in self.homes:
            self.page.pane.shell.docks[name].clear_page_home()
        self._links.release()
