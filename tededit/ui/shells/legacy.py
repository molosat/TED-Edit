"""The Legacy shell: today's docks and tabs, re-bound to the controllers."""

from PySide6.QtCore import QByteArray, Qt

from ..cinematics import CinematicsDock
from ..docks import LayersDock, ObjectsDock, PlacementDock, PropertiesDock, ToolsDock
from ..events_dock import EventsDock
from ..features_dock import FeaturesDock
from ..settings_dock import SettingsDock
from . import Shell

LEFT, RIGHT, BOTTOM = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
                       Qt.DockWidgetArea.BottomDockWidgetArea)
# Construction and placement order of today's window (the saved layouts depend on the object names).
DOCKS = (("layers", LEFT), ("tools", LEFT), ("objects", RIGHT), ("properties", RIGHT), ("placement", LEFT),
         ("cinematics", BOTTOM), ("events", BOTTOM), ("settings", RIGHT), ("features", RIGHT))


class LegacyShell(Shell):
    name = "legacy"
    LAYOUT_KEY = "windowState"
    DOCKS = DOCKS

    def build(self):
        window = self.window
        hub, binder = window.controllers, self.binder
        factories = {
            "layers": LayersDock, "tools": ToolsDock, "objects": ObjectsDock,
            "properties": PropertiesDock, "placement": PlacementDock,
            "cinematics": CinematicsDock, "events": EventsDock,
            "settings": SettingsDock, "features": FeaturesDock,
        }
        for name, _area in DOCKS:
            options = {} if name == "objects" else {"controllers": hub, "binder": binder}
            if name in ("cinematics", "events"):
                options.update(settings=window.settings, session=window.session)
            dock = self.create_widget(factories[name], window, **options)
            dock.hide()
            self.docks[name] = dock

    def bind(self):
        window, docks, links = self.window, self.docks, self.links
        links.connect(docks["tools"].height_map.message, window.statusBar().showMessage)
        links.connect(docks["features"].selected, window._feature_dock_selected)
        links.connect(docks["features"].requested, window._feature_command)
        links.connect(docks["objects"].selection_changed, window._dock_selection)
        links.connect(docks["properties"].move_requested, window._property_move)
        links.connect(docks["properties"].heading_requested, window._property_rotate)
        links.connect(docks["placement"].changed, window._update_object_actions)

    def mount(self):
        window = self.window
        for name, area in DOCKS:
            dock = self.docks[name]
            window.addDockWidget(area, dock)
            dock.show()
        window.tabifyDockWidget(self.docks["cinematics"], self.docks["events"])
        for name, _area in DOCKS:
            window.view_menu.addAction(self.docks[name].toggleViewAction())

    def unmount(self):
        window = self.window
        for name, _area in DOCKS:
            dock = self.docks[name]
            window.view_menu.removeAction(dock.toggleViewAction())
            window.removeDockWidget(dock)
            dock.hide()

    def save_layout(self):
        from ..main_window import WINDOW_STATE_VERSION
        return self.window.saveState(WINDOW_STATE_VERSION)

    def restore_layout(self, data):
        from ..main_window import WINDOW_STATE_VERSION
        if not isinstance(data, (QByteArray, bytes)) or not len(data):
            return False
        return bool(self.window.restoreState(QByteArray(data), WINDOW_STATE_VERSION))

    def wants_3d(self):
        return self.window.view_host.current_workspace() == 1
