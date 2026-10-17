"""Variant S: a permanent ShellFrame is the central widget; its centre (the
window's tabs, with both views) never changes parent. Shells only place chrome
in the frame's top, left, right and bottom regions."""

from PySide6.QtCore import QObject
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
        region.layout().removeWidget(widget)
        region.hide()


class ViewHost(QObject):
    strategy = "stable-host"

    def __init__(self, window, tabs):
        super().__init__(window)
        self.window, self.tabs = window, tabs
        self.frame = ShellFrame(tabs)
        self._legacy_index = tabs.currentIndex()
        window.setCentralWidget(self.frame)

    def three_d_active(self):
        return self.tabs.currentIndex() == 1

    def current_workspace(self):
        return self.tabs.currentIndex()

    def show_workspace(self, index):
        self.tabs.setCurrentIndex(index)

    def widget_3d(self):
        return self.tabs.widget(1)

    def set_3d_widget(self, widget):
        return _replace_tab(self.tabs, widget)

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
        shell.restore_chrome()
        self.tabs.tabBar().show()
        blocked = self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self._legacy_index)
        self.tabs.blockSignals(blocked)
