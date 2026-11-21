"""Shells lay widgets around the main window's views and bind them to the
controllers; they own nothing that must survive a swap (§2.3)."""

from PySide6.QtCore import QByteArray, QEvent, QObject, Qt
from PySide6.QtGui import QAction, QCursor, QShortcut
from PySide6.QtWidgets import QTabBar, QWidget
import shiboken6

from ..bindings import Binder, Links

DEFERRED_REASON = "Not in the Modern interface yet. Switch to Legacy to use it."
# Settings the shared window menus show (both shells keep the menu bar).
MENU_SETTINGS = ("session.renderer", "session.autosave_minutes", "session.recompute_lighting", "camera.mode", "view.key_hints",
                 "session.theme",   # View > Theme (theme.dark / theme.light)
                 "view.grid", "view.compass",   # View > Grid and View > Compass (X8)
                 "view.grid_units",            # View > Grid > Custom grid... (X8)
                 "view.shader_lod", "view.water_lod", "view.detail", "view.original_limits")


class Shell(QObject):
    name = ""
    LAYOUT_KEY = ""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.binder = Binder(window.controllers.registry, self)
        # Bindings refresh requested inside a map notification wait for the
        # window's coalesced chrome turn (one refresh per edit).
        self.binder.hold = getattr(window, "_binder_held", None)
        self.binder.schedule = getattr(window, "_binder_requested", None)
        self.links = Links()
        self.docks = {}
        self._allocations = []
        self._parked = False
        # A shell can be built and parked before its first bind (the idle
        # Modern prebuild). Until bound it holds no document state to go stale.
        self.ever_bound = False
        self._parked_links = []
        self._document_callbacks = []
        # These cheap counters stay connected while widget producers are paused.
        # A notification is a revision even if an undo restores identical values.
        self._generations = {}
        self._parked_generations = None
        self._revision_links = Links()
        session = window.session
        self._revision_links.connect(session.document_edited,
                                     lambda kind, _doc: self._changed("document." + kind))
        self._revision_links.connect(session.selection_changed, lambda *_: self._changed("selection"))
        self._revision_links.connect(session.record_changed, lambda *_: self._changed("records"))
        self._revision_links.connect(session.playback_changed, lambda *_: self._changed("playback"))
        for controller in window.controllers.all():
            self._revision_links.connect(controller.changed,
                                         lambda _name, key=controller.id: self._changed(key))
            loaded = getattr(controller, "record_loaded", None)
            if loaded is not None:
                self._revision_links.connect(loaded, lambda key=controller.id: self._changed(key))

    def _changed(self, key):
        self._generations[key] = self._generations.get(key, 0) + 1

    def needs_refresh(self, *keys):
        return (self._parked_generations is None or any(
            self._generations.get(key, 0) != self._parked_generations.get(key, 0) for key in keys))

    def create_widget(self, widget_class, *args, **kwargs):
        if not isinstance(widget_class, type):
            # A factory can raise after allocating a parented widget. Capture
            # its new ownership roots even when it never returns the widget.
            before = set(self.window.findChildren(QWidget))
            try:
                widget = widget_class(*args, **kwargs)
            finally:
                added = set(self.window.findChildren(QWidget)) - before
                self._allocations.extend(child for child in added if child.parentWidget() not in added)
            if widget not in self._allocations:
                self._allocations.append(widget)
            return widget
        # Keep ownership even when __init__ raises after connecting callbacks
        # or attaching a document, before the caller can store the widget.
        widget = widget_class.__new__(widget_class)
        self._allocations.append(widget)
        widget_class.__init__(widget, *args, **kwargs)
        return widget

    # Lifecycle (the switcher calls these in this order; rollback reverses them).
    def build(self):
        raise NotImplementedError

    def bind(self):
        pass

    def unbind(self):
        self.links.release()
        self.binder.release()
        for dock in self._owned_widgets():
            if not shiboken6.isValid(dock):
                continue
            release = getattr(dock, "release", None)
            if callable(release):
                release()

    def mount(self):
        pass

    def unmount(self):
        pass

    def reclaim_chrome(self) -> None:
        """After a rolled-back switch: take back the window chrome shared
        with other shells (the menu bar's corner) that the destination's
        bind() changed, whether or not this shell was unmounted."""

    def layout_ready(self):
        pass

    def park(self):
        """Disconnect external producers, retaining widgets and registrations."""
        if self._parked:
            return
        self._parked_configuration = self.configuration()
        self._parked_generations = dict(self._generations)
        self._parked = True
        self.binder.suspend()
        self._parked_links = [self.links]
        for dock in self.docks.values():
            links = getattr(dock, "_links", None)
            if links is not None:
                self._parked_links.append(links)
        for links in self._parked_links:
            links.pause()
        for name, callback_name, document_name in (("settings", "refresh", "document"),
                                                    ("cinematics", "_document_changed", "_attached"),
                                                    ("events", "_document_changed", "_attached")):
            dock = self.docks.get(name)
            document = getattr(dock, document_name, None)
            if document is None:
                continue
            callback = getattr(dock, callback_name, None)
            if document is not None and callback in document.callbacks:
                document.callbacks.remove(callback)
                self._document_callbacks.append((document, callback))
        for widget in self._owned_widgets():
            widget.installEventFilter(self)
        # Disable entire ownership roots, including floating windows. Block
        # their producers too: bespoke callbacks and generated bindings must
        # not write even if a stale widget is changed programmatically.
        self._parked_ui = []
        objects = {obj for root in self._owned_widgets()
                   for obj in (root, *root.findChildren(QObject))}
        # QWidget.addAction() can register an action parented outside the dock.
        objects.update(action for obj in tuple(objects) if isinstance(obj, QWidget) for action in obj.actions())
        for obj in objects:
            self._parked_ui.append((obj, obj.blockSignals(True)))
        owned = set(self._owned_widgets())
        roots = []
        for widget in self._owned_widgets():
            parent = widget.parentWidget()
            while parent is not None and parent not in owned:
                parent = parent.parentWidget()
            if parent is None or widget.isWindow():
                roots.append(widget)
        self._parked_enabled = [(widget, not widget.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled))
                                for widget in roots]
        self._parked_actions = [(obj, obj.isEnabled()) for obj in objects if isinstance(obj, (QAction, QShortcut))]
        for obj, enabled in self._parked_actions:
            if enabled:
                obj.setEnabled(False)
        for widget, enabled in self._parked_enabled:
            if enabled:
                widget.setEnabled(False)
        for dock in self.docks.values():
            dock.toggleViewAction().setVisible(False)
        for widget in self._owned_widgets():
            widget.hide()
        if self.docks:
            # QMainWindow owns the tab strips separately from the docks.
            self.window.installEventFilter(self)
            self._parked_tabs = set()
            self._hide_dock_tabs()

    def prepare_park(self):
        """Create the Python wrappers park() walks, while idle. PySide wraps
        each C++ child the first time findChildren returns it (about 20 ms for
        Legacy's docks); later walks reuse the wrappers."""
        for root in self._owned_widgets():
            if shiboken6.isValid(root):
                root.findChildren(QObject)

    def _hide_dock_tabs(self):
        for bar in self.window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly):
            bar.installEventFilter(self)
            self._parked_tabs.add(bar)
            bar.hide()

    def eventFilter(self, widget, event):
        if self._parked and widget is self.window:
            if event.type() == QEvent.Type.ChildPolished:
                self._hide_dock_tabs()
            return False
        if self._parked and event.type() in (QEvent.Type.Show, QEvent.Type.ShowToParent):
            # show(), restoreState(), floating windows and tab activation all
            # come through here. A parked ownership root must stay hidden.
            widget.hide()
            return True
        return False

    def resume_parked(self):
        """Resume a parked shell for bind(). True when it was bound before and
        only needs the short path; a prebuilt shell resumes, then binds fully."""
        if not self._parked:
            return False
        bound = self.ever_bound
        self.resume()
        if not bound:
            self._parked_generations = None  # as stale as a new shell
        return bound

    def resume(self):
        if not self._parked:
            return
        self._parked = False
        self._release_parked_filters()
        for obj, blocked in self._parked_ui:
            if shiboken6.isValid(obj):
                obj.blockSignals(blocked)
        for obj, enabled in self._parked_actions:
            if shiboken6.isValid(obj) and obj.isEnabled() != enabled:
                obj.setEnabled(enabled)
        # Parents before children, so inherited disabled states do not become
        # explicit on Modern chrome which lives under another ownership root.
        for widget, enabled in self._parked_enabled:
            if widget.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled) == enabled:
                widget.setEnabled(enabled)
        for dock in self.docks.values():
            dock.toggleViewAction().setVisible(True)
        self._parked_ui.clear()
        self._parked_actions.clear()
        self._parked_enabled.clear()
        self.binder.resume()
        for links in self._parked_links:
            links.resume()
        self._parked_links.clear()
        for document, callback in self._document_callbacks:
            if callback not in document.callbacks:
                document.callbacks.append(callback)
        self._document_callbacks.clear()

    def _release_parked_filters(self):
        self.window.removeEventFilter(self)
        for bar in getattr(self, "_parked_tabs", ()):
            if shiboken6.isValid(bar):
                bar.removeEventFilter(self)
        self._parked_tabs = set()
        for widget in self._owned_widgets():
            if shiboken6.isValid(widget):
                widget.removeEventFilter(self)

    def configuration(self):
        window = self.window
        return (tuple(window.session.documents.values()), window._game_generation, window.game_data)

    def reusable(self):
        return (self._parked and (not self.ever_bound or self._parked_configuration == self.configuration())
                and all(shiboken6.isValid(widget) for widget in self._owned_widgets()))

    def retire(self):
        self._release_parked_filters()
        self.unbind()
        self._revision_links.release()
        self._document_callbacks.clear()
        self._parked_links.clear()
        for widget in self._owned_widgets():
            if shiboken6.isValid(widget):
                widget.hide()
                widget.deleteLater()
        self.docks = {}
        self._allocations = []
        self.deleteLater()

    def _owned_widgets(self):
        return list(self._allocations)

    # Layout.
    def save_layout(self):
        return QByteArray()

    def restore_layout(self, data):
        return False

    # Transaction support.
    def wants_3d(self):
        return False

    # The cursor readout (the recorded test results): a status message here;
    # Legacy draws it in its context pane instead.
    def show_readout(self, text: str, hit: tuple[float, float, float] | None = None) -> None:
        self.window.statusBar().showMessage(text)

    def tool_cursor(self, tool: str | None, mode: str, device_ratio: float,
                    default: Qt.CursorShape | QCursor) -> Qt.CursorShape | QCursor:
        # ViewportInput asks the active shell when refreshing tool feedback.
        return default

    def validate_pending(self):
        found = self.binder.pending_invalid()
        return None if found is None else (found[0], found[2])

    def commit_pending(self):
        return self.binder.commit_pending()

    def focus_pending(self, widget):
        widget.setFocus()

    # Coverage (§8.2).
    def reachable(self):
        """Keys this shell exposes: its own bindings plus the shared menu bar."""
        from ..checkpoint_list import KEYS as CHECKPOINT_KEYS     # built at the first use (X8)
        return (set(self.binder.widgets) | set(self.binder.editors) | set(self.binder.triggers)
                | set(self.window.command_actions) | set(MENU_SETTINGS) | set(CHECKPOINT_KEYS))

    def deferred(self):
        return {}

    def theme_roots(self):
        return ()


def shell_classes():
    from .legacy import LegacyShell
    from .modern import ModernShell
    return {"legacy": LegacyShell, "modern": ModernShell}


def shell_class(name):
    """The shell class for "legacy" or "modern" (imported lazily: the shells import the docks)."""
    return shell_classes()[name]
