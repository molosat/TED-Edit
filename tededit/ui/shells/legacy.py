"""The Legacy shell: today's docks and tabs, re-bound to the controllers."""

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtWidgets import QComboBox, QStyle
import shiboken6

from ..check_panel import CheckDock
from ..cinematics import CinematicsDock
from ..console_panel import ConsoleDock
from ..docks import LayersDock, ObjectsDock, PlacementDock, PrefabsDock, PropertiesDock, ToolsDock
from ..events_dock import EventsDock
from ..features_dock import FeaturesDock
from ..game_log import GameLogDock
from ..gameplay_panel import GameplayDock
from ..settings_dock import SettingsDock
from . import Shell

LEFT, RIGHT, BOTTOM = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
                       Qt.DockWidgetArea.BottomDockWidgetArea)
# Construction and placement order of today's window (the saved layouts depend on the object names).
DOCKS = (("layers", LEFT), ("tools", LEFT), ("objects", RIGHT), ("properties", RIGHT), ("placement", LEFT),
         ("cinematics", BOTTOM), ("events", BOTTOM), ("settings", RIGHT), ("features", RIGHT),
         ("gameplay", RIGHT), ("check", RIGHT), ("game_log", RIGHT), ("prefabs", LEFT), ("console", BOTTOM))
# Phase 7 docks, the Prefabs dock (Phase 8 X5, tabbed with Place type) and
# the Python Console (M12 X12) start hidden (the View menu or Tools > Python
# console shows them), so the default and saved layouts of today's docks are
# unchanged; a saved layout that shows one restores it by its object name.
HIDDEN_BY_DEFAULT = frozenset({"gameplay", "check", "game_log", "prefabs", "console"})


class CornerCombo(QComboBox):
    """A menu-bar corner combo that never makes the bar taller than its
    menus (QMenuBar sizes itself to the corner widget's hint)."""
    limit = 0

    def sizeHint(self):
        hint = super().sizeHint()
        if self.limit > 0:
            hint.setHeight(min(hint.height(), self.limit))
        return hint

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        if self.limit > 0:
            hint.setHeight(min(hint.height(), self.limit))
        return hint


class LegacyShell(Shell):
    name = "legacy"
    LAYOUT_KEY = "windowState"
    DOCKS = DOCKS

    def reachable(self):
        # The Tools dock's lazy groups (the brush image, X7) expose their keys
        # before they are built, as Modern's lazy pages do.
        return super().reachable() | set(ToolsDock.LAZY_KEYS) | set(PlacementDock.LAZY_KEYS)

    def build(self):
        window = self.window
        hub, binder = window.controllers, self.binder
        factories = {
            "layers": LayersDock, "tools": ToolsDock, "objects": ObjectsDock,
            "properties": PropertiesDock, "placement": PlacementDock,
            "cinematics": CinematicsDock, "events": EventsDock,
            "settings": SettingsDock, "features": FeaturesDock, "gameplay": GameplayDock,
            "check": CheckDock, "game_log": GameLogDock, "prefabs": PrefabsDock,
            "console": ConsoleDock,
        }
        for name, _area in DOCKS:
            options = {"controllers": hub, "binder": binder}
            if name in ("cinematics", "events"):
                options.update(settings=window.settings, session=window.session)
            dock = self.create_widget(factories[name], window, **options)
            dock.hide()
            self.docks[name] = dock
        # The profile switcher (X6): a menu-bar corner combo, never a toolbar (A10).
        self.profile_combo = self.create_widget(CornerCombo, window)
        self.profile_combo.setObjectName("legacyProfile")
        self.profile_combo.setAccessibleName("Profile")
        self.profile_combo.hide()

    def bind(self):
        if self.resume_parked():
            return
        self.ever_bound = True
        window, docks, links = self.window, self.docks, self.links
        self.binder.bind(self.profile_combo, "profiles.active")
        links.connect(docks["tools"].height_map.message, window.statusBar().showMessage)
        links.connect(docks["features"].selected, window._feature_dock_selected)
        links.connect(docks["features"].requested, window._feature_command)
        links.connect(docks["objects"].selection_changed, window._dock_selection)
        links.connect(docks["properties"].move_requested, window._property_move)
        links.connect(docks["properties"].heading_requested, window._property_rotate)
        links.connect(docks["placement"].changed, window._request_object_actions)
        links.connect(docks["prefabs"].visibilityChanged, self._prefabs_shown)
        self.binder.register_editor("session.modifiers", window.modifier_status)   # the status bar pane (D16)

    def reclaim_chrome(self) -> None:
        self._show_profile_corner()

    def _show_profile_corner(self) -> None:
        bar, combo = self.window.menuBar(), self.profile_combo
        # The bar's height without a corner, less its vertical margins:
        # the combo fits inside it, so Legacy's chrome keeps its height.
        bar.setCornerWidget(None, Qt.TopRightCorner)
        style = bar.style()
        margin = (style.pixelMetric(QStyle.PixelMetric.PM_MenuBarVMargin, None, bar)
                  + style.pixelMetric(QStyle.PixelMetric.PM_MenuBarPanelWidth, None, bar))
        combo.limit = max(1, bar.sizeHint().height() - 2 * margin)
        combo.setMaximumHeight(combo.limit)
        bar.setCornerWidget(combo, Qt.TopRightCorner)
        combo.show()

    def sync(self):
        """Bespoke views missed notifications while parked; controllers stayed live."""
        docks = self.docks
        if self.needs_refresh("document.map", "session", "height", "texture", "passability", "water"):
            docks["tools"].sync()
        if self.needs_refresh("document.map", "selection", "records", "decals", "tracks", "zones"):
            docks["features"].sync()
        if self.needs_refresh("document.map", "environment", "water", "texture"):
            docks["settings"].refresh()
        for name, kind in (("cinematics", "cinematic"), ("events", "replay")):
            if not self.needs_refresh("document." + kind, name, "records", "playback"):
                continue
            dock = docks[name]
            # Reattach using the session's selected row rather than a stale row.
            blocked = dock.table.blockSignals(True)
            dock.table.setRowCount(0)
            dock.table.blockSignals(blocked)
            dock._attach(dock.document, keep_position=True)

    def mount(self):
        window = self.window
        # Here, not in bind(): the previous shell's unmount has just given the
        # bar back its Legacy style, which the combo's fit measures, and one
        # fit per swap keeps the corner off the swap's cost.
        self._show_profile_corner()
        installed = getattr(self, "_docks_installed", False)
        for name, area in DOCKS:
            dock = self.docks[name]
            if not installed:
                window.addDockWidget(area, dock)
            dock.setVisible(getattr(self, "_dock_visibility", {}).get(name, name not in HIDDEN_BY_DEFAULT))
        if not installed:
            window.tabifyDockWidget(self.docks["cinematics"], self.docks["events"])
            # The Prefabs dock joins Place type's tab group when first shown
            # (_prefabs_shown): a group with a hidden member still costs a
            # tab strip that every interface switch shows and hides again.
        self._docks_installed = True
        self._layout_restored = False
        from ..controls import FactionMenu
        if not hasattr(self, "faction_menu"):
            self.faction_menu = self.create_widget(FactionMenu, self.binder.scope(self.window), self.window)
        window.view_menu.addMenu(self.faction_menu)
        for name, _area in DOCKS:
            action = self.docks[name].toggleViewAction()
            action.setStatusTip(f"Show or hide the {self.docks[name].windowTitle()} dock")   # A21
            window.view_menu.addAction(action)

    def _prefabs_shown(self, visible):
        """The first time the Prefabs dock shows (the View menu), it joins
        Place type's tab group and is placed (MainWindow.prefabs_placed,
        saved in the layout). A placed dock is never moved: later shows,
        and a restored layout that carries the flag, leave it where it is."""
        window = self.window
        if not visible or self._parked or window.restoring_state or window.prefabs_placed:
            return
        window.prefabs_placed = True
        dock = self.docks["prefabs"]
        window.tabifyDockWidget(self.docks["placement"], dock)
        dock.raise_()

    def layout_ready(self):
        if not self._layout_restored:
            self.restore_layout(getattr(self, "_unmounted_layout", None))
        self.window.layout().activate()

    def unmount(self):
        window = self.window
        self.docks["properties"].invalidate_drafts()
        # Capture before hiding any dock or changing the central chrome. Dock
        # sizes alone cannot describe splitters, tab groups or floating docks.
        self._unmounted_layout = self.save_layout()
        self._floating_geometries = {name: dock.geometry() for name, dock in self.docks.items()
                                     if dock.isFloating()}
        self._dock_visibility = {name: not self.docks[name].isHidden() for name, _ in DOCKS}
        window.view_menu.removeAction(self.faction_menu.menuAction())
        if window.menuBar().cornerWidget(Qt.TopRightCorner) is self.profile_combo:
            window.menuBar().setCornerWidget(None, Qt.TopRightCorner)
        self.profile_combo.hide()
        self.profile_combo.setParent(window)
        for name, _area in DOCKS:
            dock = self.docks[name]
            window.view_menu.removeAction(dock.toggleViewAction())
            # Retain QMainWindow's dock geometry, tab groups and floating state.
            dock.hide()

    def retire(self):
        # A retired Legacy must not leave its combo in the bar's corner: the
        # shell that stays keeps its own bar.
        # A build that failed early has no combo yet.
        combo, bar = getattr(self, "profile_combo", None), self.window.menuBar()
        if combo is not None and shiboken6.isValid(combo) and bar.cornerWidget(Qt.TopRightCorner) is combo:
            bar.setCornerWidget(None, Qt.TopRightCorner)
        for dock in self.docks.values():
            if shiboken6.isValid(dock):
                self.window.removeDockWidget(dock)
                # restoreState searches child docks by objectName. Retired
                # widgets must not shadow a replacement before DeferredDelete.
                dock.hide()
                dock.setParent(None)
        super().retire()

    def save_layout(self):
        from ..main_window import WINDOW_STATE_VERSION
        if self._parked:
            return QByteArray(self._unmounted_layout)
        if self.window.updatesEnabled():
            self._raised_docks = [name for name, dock in self.docks.items()
                                  if self.window.tabifiedDockWidgets(dock) and not dock.visibleRegion().isEmpty()]
        self.window.layout().activate()
        return self.window.layout_snapshot(WINDOW_STATE_VERSION)     # with the Prefabs placed flag

    def restore_layout(self, data):
        from ..main_window import WINDOW_STATE_VERSION
        if not isinstance(data, (QByteArray, bytes)) or not len(data):
            return False
        if bytes(data) == bytes(getattr(self, "_unmounted_layout", b"")):
            # Showing docks in construction order can select the other tab.
            # Re-expose the live tab after activation before comparing state.
            for name in getattr(self, "_raised_docks", ()):
                self.docks[name].raise_()
        # Compare only after the destination's final outer layout activation.
        # A redundant restore redistributes docks and resizes the viewport;
        # rearranged splitters must still restore when Qt retained stale sizes.
        split = self.window.split_layout(data)
        if split is None:
            return False                            # a damaged envelope: keep the live layout and flag
        placed, state = split
        if self.window.saveState(WINDOW_STATE_VERSION) == state:
            restored = True
            self.window.prefabs_placed = placed     # what restoreState would take back
        else:
            restored = bool(self.window.restoreState(QByteArray(data), WINDOW_STATE_VERSION))
        if restored:
            if bytes(data) == bytes(getattr(self, "_unmounted_layout", b"")):
                # Qt clamps floating windows to the current screen on restore.
                # For the same parked layout, retain their exact live geometry
                # (including a window straddling screens) after restoring docks.
                for name, geometry in self._floating_geometries.items():
                    self.docks[name].setGeometry(geometry)
            self._layout_restored = True
        return restored

    def wants_3d(self):
        return self.window.view_host.current_workspace() == 1
