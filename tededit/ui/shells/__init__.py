"""Shells lay widgets around the main window's views and bind them to the
controllers; they own nothing that must survive a swap (§2.3)."""

from PySide6.QtCore import QByteArray, QObject
from PySide6.QtWidgets import QWidget
import shiboken6

from ..bindings import Binder, Links

DEFERRED_REASON = "Not in the Modern interface yet. Switch to Legacy to use it."
# Settings the shared window menus show (both shells keep the menu bar).
MENU_SETTINGS = ("session.renderer", "session.autosave_minutes", "session.recompute_lighting")


class Shell(QObject):
    name = ""
    LAYOUT_KEY = ""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.binder = Binder(window.controllers.registry, self)
        self.links = Links()
        self.docks = {}
        self._allocations = []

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

    def retire(self):
        self.unbind()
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

    def validate_pending(self):
        found = self.binder.pending_invalid()
        return None if found is None else (found[0], found[2])

    def commit_pending(self):
        return self.binder.commit_pending()

    # Coverage (§8.2).
    def reachable(self):
        """Keys this shell exposes: its own bindings plus the shared menu bar."""
        return (set(self.binder.widgets) | set(self.binder.editors) | set(self.binder.triggers)
                | set(self.window.command_actions) | set(MENU_SETTINGS))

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
