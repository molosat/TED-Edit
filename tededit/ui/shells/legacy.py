"""The Legacy shell: today's docks and tabs, re-bound to the controllers, in
the original editor's classic look, menus and status bar (the recorded test results)."""

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QComboBox, QMainWindow, QStyle, QTabBar, QWidget
import shiboken6

from ..check_panel import CheckDock
from ..classic.menus import ClassicMenus
from ..classic.status import ClassicStatusBar
from ..classic.style import (TopLevels, apply_classic, apply_classic_palette, mark_legacy_owned,
                             reapply_classic_palette, refresh_classic_palette, remove_classic,
                             remove_classic_palette, restyle_unstyled_descendants)
from ..view_host import WORKSPACE_3D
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
LEGACY_TITLE_SEPARATOR = " - "     # LC-D9: a plain hyphen while Legacy is mounted


def top_levels(window: QMainWindow) -> TopLevels:
    """The window's one TopLevels reconciler (window.classic_top_levels),
    created at the first Legacy mount and shared by every Legacy shell."""
    existing = window.classic_top_levels
    if existing is None or not shiboken6.isValid(existing):
        existing = window.classic_top_levels = TopLevels(window)
    return existing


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
            # Legacy-owned trees take the Classic style once, when built (LC-D11).
            mark_legacy_owned(dock)
            apply_classic(dock)
        # The profile switcher (X6): a menu-bar corner combo, never a toolbar (A10).
        self.profile_combo = self.create_widget(CornerCombo, window)
        self.profile_combo.setObjectName("legacyProfile")
        self.profile_combo.setAccessibleName("Profile")
        self.profile_combo.hide()
        mark_legacy_owned(self.profile_combo)
        apply_classic(self.profile_combo)
        # The view host's tab bar shows only under Legacy (Modern hides it), so
        # it keeps Classic: restyling it changed the 3D page's height every swap.
        workspace_tabs = window.view_host.tabs.tabBar()
        mark_legacy_owned(workspace_tabs)
        apply_classic(workspace_tabs)
        self.status = ClassicStatusBar(self)       # the eleven panes (§4.3), parented to the status bar
        self._allocations.extend(self.status.widgets())
        # Modern hides the status bar for as long as it is mounted, so the bar
        # is Legacy's like its panes: Classic once, never restyled per swap.
        status_bar = window.statusBar()
        mark_legacy_owned(status_bar)
        apply_classic(status_bar, skip_hidden_windows=True)
        self.classic_menus = None                  # built at the first mount (it places the faction menu)
        self._corner_fit: tuple[tuple[int, str, int, int], int] | None = None   # (bar style, font, DPI, top-left corner height px), limit
        self._active_menu_at_unmount: QAction | None = None   # the bar's open menu when Legacy last unmounted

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
        links.connect(window.interface_switcher.started, self._on_interface_switcher_started)
        links.connect(window.interface_switcher.finished, self._on_interface_switcher_finished)
        self.binder.register_editor("session.modifiers", window.modifier_status)   # the status bar pane (D16)

    def reclaim_chrome(self) -> None:
        self._fit_profile_corner()
        # A rollback that remounts Legacy rebuilt the bar (style, corner, menu
        # order), which drops its active menu: give the open menu its place
        # back so the arrow keys still move along the bar.
        bar, action = self.window.menuBar(), self._active_menu_at_unmount
        self._active_menu_at_unmount = None
        menu = action.menu() if action is not None and shiboken6.isValid(action) else None
        is_menu_still_open = menu is not None and action in bar.actions() and menu.isVisible()
        if is_menu_still_open and bar.activeAction() is None:
            bar.setActiveAction(action)

    def _fit_profile_corner(self) -> None:
        """Place the corner combo, sized for the bar's Classic metrics (mount
        runs after the style; a rolled back switch refits through
        reclaim_chrome). A combo already in the corner is only resized:
        setting the corner again drops the bar's active menu, which ends
        keyboard navigation of an open menu."""
        bar, combo = self.window.menuBar(), self.profile_combo
        is_installed = bar.cornerWidget(Qt.TopRightCorner) is combo
        # The fit depends only on the bar's style, font and DPI, and on a
        # top-left corner widget taller than the menus (none ships); measuring
        # it (two menu-bar size hints) cost every swap about 2 ms natively.
        # The styles in use (the application's and the Classic one) live as
        # long as the application, so a style's address names it.
        other_corner = bar.cornerWidget(Qt.TopLeftCorner)
        other_corner_height = other_corner.sizeHint().height() if other_corner is not None else 0
        fit_key = (shiboken6.getCppPointer(bar.style())[0], bar.font().key(), bar.logicalDpiY(), other_corner_height)
        if self._corner_fit is not None and self._corner_fit[0] == fit_key:
            combo.limit = self._corner_fit[1]
            combo.setMaximumHeight(combo.limit)
            if not is_installed:
                bar.setCornerWidget(combo, Qt.TopRightCorner)
            combo.show()
            return
        # The bar's height without the corner, less its vertical margins: the
        # combo fits inside it, so Legacy's chrome keeps its height. An
        # installed combo is shrunk to a one-pixel hint rather than hidden
        # (hiding it also drops the active menu); Modern's pill leaves the corner.
        if is_installed:
            combo.limit = 1
            combo.updateGeometry()
        else:
            bar.setCornerWidget(None, Qt.TopRightCorner)
        style = bar.style()
        margin = (style.pixelMetric(QStyle.PixelMetric.PM_MenuBarVMargin, None, bar)
                  + style.pixelMetric(QStyle.PixelMetric.PM_MenuBarPanelWidth, None, bar))
        without = bar.sizeHint().height()
        combo.limit = max(1, without - 2 * margin)
        combo.setMaximumHeight(combo.limit)
        if not is_installed:
            bar.setCornerWidget(combo, Qt.TopRightCorner)
        combo.show()
        # Some styles frame the corner with more than those margins (the
        # Classic style adds a pixel): take any excess off the combo.
        excess = bar.sizeHint().height() - without
        if excess > 0:
            combo.limit = max(1, combo.limit - excess)
            combo.setMaximumHeight(combo.limit)
            bar.updateGeometry()
        self._corner_fit = (fit_key, combo.limit)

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
        pending = window.interface_switcher.pending
        if pending is None or pending.destination == self.name:
            self._active_menu_at_unmount = None      # mounted as the destination, not by a rollback
        if refresh_classic_palette():           # the system highlight changed while Legacy was away
            for root in self._legacy_owned_roots():
                reapply_classic_palette(root)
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
        for name, _area in DOCKS:
            action = self.docks[name].toggleViewAction()
            action.setStatusTip(f"Show or hide the {self.docks[name].windowTitle()} dock")   # A21
        if self.classic_menus is None:
            self.classic_menus = ClassicMenus(self)
        # The Classic menus, the status panes and title, then the shared chrome's style (§5.2).
        self.classic_menus.apply()
        window.title_separator = LEGACY_TITLE_SEPARATOR
        window.update_title()
        apply_classic_palette(window)          # the face behind and between the docks
        for root in self._shared_chrome():
            apply_classic(root, skip_hidden_windows=True)    # menus are styled as they open (TopLevels)
        self._fit_profile_corner()
        # Only the tab widget draws anything under Legacy (its pane frame): the
        # shell frame, its hidden regions and the splitter do not, and restyling
        # them cost a swap about 6 ms. Never the views.
        apply_classic(window.view_host.tabs, palette=False)
        self._style_dock_tab_strips()
        top_levels(window).mount()       # its windows are styled by _watch_new_widgets, after any swap
        self.status.mount()
        if window.interface_switcher.pending is None:      # mounted outside a swap (startup): nothing to wait for
            self._watch_new_widgets()

    def _on_interface_switcher_started(self, _destination: str) -> None:
        # Every widget gets several events in a swap; a Python call each cost tens of milliseconds.
        top_levels(self.window).stop_watching()
        self._active_menu_at_unmount = None      # this swap's unmount, if any, records it afresh

    def _on_interface_switcher_finished(self, _destination: str, _ok: bool, _message: str) -> None:
        """A swap ended, done or rolled back. If Legacy is the mounted shell,
        watch new widgets from now on (never during the swap itself)."""
        if self.window.shell is self and top_levels(self.window).classic:
            self._watch_new_widgets()

    def _watch_new_widgets(self) -> None:
        """Style what was built or shown while nothing watched (Legacy away, or
        the swap running, whose late steps can open a window or add a status
        bar child) and the main window's open windows and hidden dialogs, then
        let TopLevels style each widget as it is polished or shown. The scan
        (about 3 ms) runs once the swap is timed and done, before a 2D swap
        paints; a 3D swap can paint first, so a widget built meanwhile may show
        one frame unstyled."""
        window = self.window
        for root in (*self.docks.values(), window.statusBar(), *self._shared_chrome()):
            restyle_unstyled_descendants(root)
        top_levels(window).style_windows()
        top_levels(window).start_watching()

    def _legacy_owned_roots(self) -> list[QWidget]:
        """The trees that keep Classic while Legacy is parked (§5.1), with the
        docks' tab strips (QMainWindow's, styled by _style_dock_tab_strips)."""
        window = self.window
        dock_tab_strips = window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly)
        return [*self.docks.values(), *dock_tab_strips, self.profile_combo, window.view_host.tabs.tabBar(),
                window.statusBar()]

    def _shared_chrome(self) -> tuple[QWidget, ...]:
        """The shared surfaces that follow the mounted shell (§5.1): the menu
        bar and its menus. The status bar is Legacy's (build)."""
        return (self.window.menuBar(),)

    def show_readout(self, text: str, hit: tuple[float, float, float] | None = None) -> None:
        self.status.show_readout(text, hit)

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

    def _style_dock_tab_strips(self) -> None:
        """The docks' tab strips belong to QMainWindow but show only Legacy's
        docks: they keep Classic like the docks. A restored layout can create
        new strips, and their height is part of the dock geometry, so they are
        styled before the final activation."""
        for bar in self.window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly):
            apply_classic(bar)

    def layout_ready(self):
        if not self._layout_restored:
            self.restore_layout(getattr(self, "_unmounted_layout", None))
        self._style_dock_tab_strips()
        self.window.layout().activate()

    def unmount(self):
        window = self.window
        self._active_menu_at_unmount = window.menuBar().activeAction()   # for a rollback (reclaim_chrome)
        top_levels(window).stop_watching()     # before the docks are hidden, then parked
        self.docks["properties"].invalidate_drafts()
        # Capture before hiding any dock or changing the central chrome. Dock
        # sizes alone cannot describe splitters, tab groups or floating docks.
        self._unmounted_layout = self.save_layout()
        self._floating_geometries = {name: dock.geometry() for name, dock in self.docks.items()
                                     if dock.isFloating()}
        self._dock_visibility = {name: not self.docks[name].isHidden() for name, _ in DOCKS}
        # The shared chrome loses Classic before the destination mounts (§5.2, §5.3).
        self.status.unmount()
        top_levels(window).unmount()
        for root in self._shared_chrome():
            remove_classic(root)
        remove_classic_palette(window)
        remove_classic(window.view_host.tabs)
        if self.classic_menus is not None:
            self.classic_menus.remove()
        from ..main_window import TITLE_SEPARATOR
        window.title_separator = TITLE_SEPARATOR
        window.update_title()
        if window.menuBar().cornerWidget(Qt.TopRightCorner) is self.profile_combo:
            window.menuBar().setCornerWidget(None, Qt.TopRightCorner)
        self.profile_combo.hide()
        self.profile_combo.setParent(window)
        for name, _area in DOCKS:
            # Retain QMainWindow's dock geometry, tab groups and floating state.
            self.docks[name].hide()

    def unbind(self) -> None:
        """The window closes (or the shell retires): Legacy's live hooks stop
        with it, since a closed window can outlive its event loop's other windows.
        A retiring shell that another Legacy shell replaced leaves them running."""
        if self.window.shell is self:
            top_levels(self.window).stop_watching()
        status = getattr(self, "status", None)      # a build that failed part-way never set it
        if status is not None:
            status.unmount()
        super().unbind()

    def retire(self):
        # getattr: a build that failed part-way never set classic_menus.
        menus = getattr(self, "classic_menus", None)
        if menus is not None and shiboken6.isValid(menus):
            menus.release()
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
        return self.window.view_host.current_workspace() == WORKSPACE_3D
