"""Variant S: a permanent ShellFrame is the central widget; its centre (the
window's tabs, with both views) never changes parent. Shells only place chrome
in the frame's top, left, right and bottom regions."""

from PySide6.QtCore import QCoreApplication, QEvent, QObject
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

REGIONS = {"top": (0, 0, 1, 3), "left": (1, 0, 1, 1), "right": (1, 2, 1, 1), "bottom": (2, 0, 1, 3)}


def _replace_tab(tabs, widget):
    old = tabs.widget(1)
    blocked = tabs.blockSignals(True)
    tabs.removeTab(1)
    tabs.addTab(widget, "3D View")
    tabs.setCurrentIndex(1)
    tabs.blockSignals(blocked)
    return old


class ShellFrame(QWidget):
    def __init__(self, centre, parent=None):
        super().__init__(parent)
        self.setObjectName("shellFrame")
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        self.regions = {}
        for name, position in REGIONS.items():
            region = QWidget(self)
            region.setObjectName(f"shellRegion_{name}")
            layout = QHBoxLayout(region) if name in ("top", "bottom") else QVBoxLayout(region)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            region.hide()
            grid.addWidget(region, *position)
            self.regions[name] = region
        grid.addWidget(centre, 1, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(1, 1)
        self.centre = centre

    def place(self, chrome):
        grid = self.layout()
        grid.setEnabled(False)
        try:
            for name, widget in chrome.items():
                self.regions[name].layout().addWidget(widget)
            for name, widget in chrome.items():
                widget.show()
                self.regions[name].show()
        finally:
            grid.setEnabled(True)
            grid.activate()

    def take(self, name, widget):
        region = self.regions[name]
        # Keep parked chrome in its region: no reparent/polish on a round trip.
        region.hide()


class ViewportPage(QWidget):
    """Stable shortcut boundary containing only the current render child."""

    def __init__(self):
        super().__init__()
        self.setObjectName("viewportPage")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.render_widget = None

    def set_render_widget(self, widget):
        old = self.render_widget
        if old is widget:
            return old
        if old is not None:
            self.layout().removeWidget(old)
            old.hide()
            old.setParent(None)
        self.render_widget = widget
        if widget is not None:
            self.layout().addWidget(widget)
            widget.show()
        return old

    def text(self):
        return self.render_widget.text() if hasattr(self.render_widget, "text") else ""


class ViewHost(QObject):
    strategy = "stable-host"

    def __init__(self, window, tabs):
        super().__init__(window)
        self.window, self.tabs = window, tabs
        self.frame = ShellFrame(tabs)
        self._legacy_index = tabs.currentIndex()
        self._viewport_stack = tabs.widget(0).parentWidget()
        self._page = ViewportPage()
        initial = tabs.widget(1)
        workspace = tabs.currentIndex()
        _replace_tab(tabs, self._page)
        self._page.set_render_widget(initial)
        tabs.setCurrentIndex(workspace)
        self._held_layout = None
        window.setCentralWidget(self.frame)

    def suspend_layout(self):
        # Hold the shared viewport's geometry while ancestors lay out chrome
        # and docks. Disabling paints alone still delivers every resize to Qt.
        if self._held_layout is None:
            layout = self._viewport_stack.layout()
            self._held_layout = (layout, layout.isEnabled())
            layout.setEnabled(False)

    def resume_layout(self):
        if self._held_layout is None:
            return
        # Drain chrome size-hint requests before releasing the viewport. Both
        # renderers remain suspended until it has its one final geometry.
        layout, enabled = self._held_layout
        try:
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        finally:
            self._held_layout = None
            layout.setEnabled(enabled)
            if enabled:
                # Disabled layouts miss ancestor resizes without becoming dirty.
                # activate() alone can therefore leave the current page unchanged.
                layout.invalidate()
                layout.activate()
                # QStackedLayout in StackOne mode only sizes the current page.
                # Size hidden pages too, before rendering resumes or a later show
                # delivers their deferred resize event.
                rect = self._viewport_stack.contentsRect()
                for index in range(self.tabs.count()):
                    page = self.tabs.widget(index)
                    if page.geometry() != rect:
                        page.setGeometry(rect)

    def three_d_active(self):
        return self.tabs.currentIndex() == 1

    def current_workspace(self):
        return self.tabs.currentIndex()

    def show_workspace(self, index):
        self.tabs.setCurrentIndex(index)

    def widget_3d(self):
        return self._page.render_widget

    def shortcut_owner(self):
        return self._page

    def set_3d_widget(self, widget):
        if self._held_layout is not None:
            suspend = getattr(widget, "suspend_rendering", None)
            if callable(suspend):
                suspend()
        old = self._page.set_render_widget(widget)
        blocked = self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(1)
        self.tabs.blockSignals(blocked)
        return old

    def view_widgets(self):
        return (self.tabs,)

    def mount(self, shell, workspace=None):
        if shell.name != "modern":
            if workspace is not None:
                self.tabs.setCurrentIndex(workspace)
            return
        self._legacy_index = self.tabs.currentIndex()
        shell.root.setParent(self.window)
        shell.root.hide()  # storage only in S; the visible frame owns mounted chrome
        self.frame.place(shell.chrome())
        self.tabs.tabBar().hide()
        if self.tabs.currentIndex() != 1:
            self.tabs.setCurrentIndex(1)       # _tab_changed(1) creates the 3D view
        elif self.window.terrain_view is None:
            self.window._activate_3d()

    def unmount(self, shell):
        if shell.name != "modern":
            return
        for name, widget in shell.chrome().items():
            self.frame.take(name, widget)
        self.tabs.tabBar().show()
        blocked = self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self._legacy_index)
        self.tabs.blockSignals(blocked)
