"""Lightweight Classic dock envelopes preserve Qt layout identities.
widget(), forwarded reads/writes (including Properties/Events x/y and provider assignment) build the body; passive refreshes only see built docks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QDockWidget, QWidget

from ..bindings import Links
from .pages import CINEMATIC_PAGE_ID
from .style import apply_classic, mark_legacy_owned

if TYPE_CHECKING:
    from ...session import Session
    from ..shells.legacy import LegacyShell


@dataclass(frozen=True)
class EditorSessionState:
    records: dict[str, object]
    selection: tuple[int, ...]
    playback: tuple[tuple[str, int], ...]
    target: str


class LazyDock(QDockWidget):
    def __init__(self, shell: LegacyShell, name: str, title: str, object_name: str,
                 factory: Callable[[], QDockWidget]) -> None:
        super().__init__(title, shell.window)
        self.setObjectName(object_name)
        self.shell = shell
        self.name = name
        self.factory = factory
        self.body_dock: QDockWidget | None = None
        self.page_home: QWidget | None = None
        self._page_hidden_widgets: list[QWidget] = []
        self.visibilityChanged.connect(self._on_panel_visibility_changed)
        self.initialization_links: Links = Links()
        mark_legacy_owned(self)
        apply_classic(self)
        self.hide()

    @property
    def is_built(self) -> bool:
        return self.body_dock is not None

    def ensure_built(self) -> QDockWidget:
        if self.body_dock is not None:
            return self.body_dock
        session: Session = self.shell.window.session
        session_before: EditorSessionState = EditorSessionState(
            dict(session.records), session.selection, tuple(session.playback.items()), session.target,
        )
        body: QDockWidget | None = None
        try:
            body = self.factory()
            self.body_dock = body
            # Keep the existing editor's ownership, signals and show events.
            # Only the envelope participates in QMainWindow's saved dock layout.
            body.setObjectName("")
            body.setParent(self, Qt.WindowType.Widget)
            body.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
            body.setTitleBarWidget(QWidget(body))
            self.setWidget(body)
            self.shell.initialize_dock(self.name, body)
            apply_classic(self)
            body.setVisible(self.isVisible())
        except Exception:
            self.body_dock = None
            self.initialization_links.release()
            if body is not None:
                release: Callable[[], None] | None = getattr(body, "release", None)
                if release is not None:
                    release()
                self.setWidget(None)
                body.hide()
                body.setParent(None)
                body.deleteLater()
            self._restore_failed_editor_session(session_before)
            raise
        self.shell.window._prepare_first_switch()
        return body

    def can_refresh_editor(self) -> bool:
        if self.shell._parked or self.shell.window.interface_switcher.pending is not None:
            return False
        # Before a page claims it, retain the dock editor's existing refresh policy.
        if self.page_home is None or not self.isHidden():
            return True
        is_current_home: bool = (not self.page_home.isHidden()
                                 and self.shell.tool_pane.current_page_id == CINEMATIC_PAGE_ID)
        return is_current_home

    def catch_up_editor(self) -> None:
        if self.name not in ("cinematics", "events") or not self.is_built:
            return
        editor: QWidget = self.body_dock.editor
        if editor._classic_stale and self.can_refresh_editor():
            editor.refresh()

    def clear_page_home(self) -> None:
        if self.page_home is None:
            return
        if self.is_built:
            editor: QWidget = self.body_dock.editor
            scroll: QWidget = self.body_dock.widget()
            if scroll.widget() is not editor:
                self.page_home.layout().removeWidget(editor)
                scroll.setWidget(editor)
            for widget in self._page_hidden_widgets:
                widget.show()
            self._page_hidden_widgets.clear()
        self.page_home = None

    def set_page_home(self, home: QWidget) -> None:
        self.page_home = home

    def _on_panel_visibility_changed(self, _visible: bool) -> None:
        if self.page_home is not None and not self.shell._parked:
            if self.shell.window.interface_switcher.pending is None:
                self.move_editor_home()

    def move_editor_home(self) -> None:
        if self.page_home is None:
            return
        body: QDockWidget = self.ensure_built()
        editor: QWidget = body.editor
        scroll: QWidget = body.widget()
        in_panel: bool = not self.isHidden()
        destination: QWidget = scroll if in_panel else self.page_home
        if editor.parentWidget() is destination or (in_panel and scroll.widget() is editor):
            self.catch_up_editor()
            return
        if in_panel:
            self.page_home.layout().removeWidget(editor)
            scroll.setWidget(editor)
            for widget in self._page_hidden_widgets:
                widget.show()
            self._page_hidden_widgets.clear()
        else:
            scroll.takeWidget()
            self.page_home.layout().addWidget(editor)
            if self.name == "cinematics":
                # Lazy import keeps cinematic presentation out of other dock construction.
                from .cinematic import hide_non_key_widgets
                self._page_hidden_widgets = hide_non_key_widgets(editor)
        editor.show()
        self.catch_up_editor()

    def _restore_failed_editor_session(self, saved: EditorSessionState) -> None:
        session: Session = self.shell.window.session
        records: dict[str, object] = dict(saved.records)
        changed_keys: set[str] = {
            key for key in session.records.keys() | records.keys()
            if session.records.get(key) != records.get(key) or (key in session.records) != (key in records)
        }
        # Sidecar editors initialize row/track selection while attaching. A
        # failed first visit must leave those session-owned identities intact.
        session.records.clear()
        session.records.update(records)
        for key in changed_keys:
            session.record_changed.emit(key, records.get(key))
        session.set_selection(saved.selection)
        for kind, frame in saved.playback:
            session.set_playback(kind, frame)
        session.set_target(saved.target)

    def widget(self) -> QWidget:
        return self.ensure_built()

    def showEvent(self, event: QShowEvent) -> None:
        # restoreState may expose an envelope during a swap. Its body waits
        # for finished, after the switcher's timing and rollback decision.
        if self.shell.window.interface_switcher.pending is None:
            self.ensure_built().show()
        super().showEvent(event)

    def __getattribute__(self, name: str) -> Any:
        if name in ("x", "y"):
            state: dict[str, Any] = self.__dict__
            if state.get("name") in ("properties", "events"):
                # The editors' X/Y spin fields intentionally shadow Qt's
                # geometric x()/y(); preserve that existing public surface.
                return getattr(self.ensure_built(), name)
        return super().__getattribute__(name)

    def __getattr__(self, name: str) -> Any:
        body: QDockWidget | None = self.__dict__.get("body_dock")
        if body is None and (name.startswith("_") or name in ("document", "editor")):
            raise AttributeError(name)
        return getattr(self.ensure_built(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        body: QDockWidget | None = self.__dict__.get("body_dock")
        if name == "provider" and body is None and "body_dock" in self.__dict__:
            # The placement editor must receive its provider, never an envelope-only attribute.
            body = self.ensure_built()
        if body is not None and name not in self.__dict__ and hasattr(body, name):
            setattr(body, name, value)
            return
        super().__setattr__(name, value)

    def release(self) -> None:
        # Shell.create_widget retains even a constructor that failed before
        # its body or links were assigned.
        links: Links | None = self.__dict__.get("initialization_links")
        if links is not None:
            links.release()
        body: QDockWidget | None = self.__dict__.get("body_dock")
        if body is not None:
            release: Callable[[], None] | None = getattr(body, "release", None)
            if release is not None:
                release()
