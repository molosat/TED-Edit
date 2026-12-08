"""The Legacy shell: today's docks and tabs, re-bound to the controllers, in
the original editor's classic look, menus and status bar (the recorded test results)."""

from functools import partial
from typing import Callable, TYPE_CHECKING

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QAction, QCursor
from PySide6.QtWidgets import QComboBox, QDockWidget, QMainWindow, QTabBar, QWidget
import shiboken6

from ...controllers.objects import LEGACY_SCATTER_SHAPES, ObjectsController
from ...features import TOOLS as FEATURE_TOOLS
from ..bindings import Binder, Links, _BindingScope
from ..check_panel import CheckDock
from ..classic.height_preview import HeightPreview
from ..classic.cursors import rasterise_legacy_cursors
from ..classic.menus import ClassicMenus
from ..classic.lazy_dock import LazyDock
from ..classic.pane import ClassicPage, ToolPane
from ..classic.pages import CINEMATIC_PAGE_ID, PAGES
from ..classic.status import ClassicStatusBar
from ..classic.toolbars import ClassicToolbars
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
from ..interface_toggle import InterfaceToggle
from ..settings_dock import SettingsDock
from . import Shell

if TYPE_CHECKING:
    from ..main_window import MainWindow

LEFT, RIGHT, BOTTOM = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
                       Qt.DockWidgetArea.BottomDockWidgetArea)
# Construction and placement order of today's window (the saved layouts depend on the object names).
DOCKS = (("tool_pane", LEFT), ("layers", LEFT), ("tools", LEFT), ("objects", RIGHT), ("properties", RIGHT), ("placement", LEFT),
         ("cinematics", BOTTOM), ("events", BOTTOM), ("settings", RIGHT), ("features", RIGHT),
         ("gameplay", RIGHT), ("check", RIGHT), ("game_log", RIGHT), ("prefabs", LEFT), ("console", BOTTOM))
HIDDEN_BY_DEFAULT = frozenset(name for name, _area in DOCKS if name != "tool_pane")
# Existing object names are the persistence contract, independent of lazy bodies.
DOCK_TITLES = {"layers": ("Layers", "layersDock"), "tools": ("Tool list", "toolsDock"),
               "objects": ("Objects", "objectsDock"), "properties": ("Properties", "propertiesDock"),
               "placement": ("Place type", "placementDock"), "cinematics": ("Cinematics", "cinematicsDock"),
               "events": ("Events", "eventsDock"), "settings": ("Settings", "settingsDock"),
               "features": ("Decals, Tracks and AI Zones", "featuresDock"),
               "gameplay": ("Gameplay", "gameplayDock"), "check": ("Check Map", "checkDock"),
               "game_log": ("Game Log", "gameLogDock"), "prefabs": ("Prefabs", "prefabsDock"),
               "console": ("Python Console", "consoleDock")}
# Auxiliary docks and chrome expose these six schemas outside the nine page declarations.
DOCK_SCHEMA_CONTROLLERS: frozenset[str] = frozenset({"view", "profiles", "gameplay", "scripting", "object_layers", "bounds"})
# Wide enough for a whole 278 px page body plus its vertical scroll bar and frame (17 px measured)
# with slack for fractional scales. The original editor's 186 px pane (classic.pane.PANE_WIDTH_PX)
# hid a third of every page behind a sideways scroll bar; a design decision.
DEFAULT_PANE_DOCK_WIDTH_PX = 300
LEGACY_TITLE_SEPARATOR = " - "     # LC-D9: a plain hyphen while Legacy is mounted
CORNER_TOGGLE_RIGHT_MARGIN_PX = 6   # the interface toggle's gap from the menu bar's right end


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

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        # MainWindow._restore_layout writes the saved state for first-show reconciliation.
        self._initial_layout: QByteArray | None = None
        self._default_pane_width_pending = False
        self._active_menu_was_visible: bool = False
        self._toolbar_layout: QByteArray | bytes | None = None

    def show_tool_page(self, page: str) -> bool:
        if page != "events":
            return False
        if not self.tool_pane.select_page(CINEMATIC_PAGE_ID):
            return False
        cinematic_page: ClassicPage | None = self.tool_pane.pages.get(CINEMATIC_PAGE_ID)
        assert cinematic_page is not None, "Selected Cinematic page must be built"
        self.tool_pane.show()
        self.tool_pane.raise_()
        cinematic_page.controls["cinematics.slot"][0].select_events()
        return True

    def reachable(self) -> set[str]:
        # The Tools dock's lazy groups (the brush image, X7) expose their keys
        # before they are built, as Modern's lazy pages do.
        # Lazy controls retain the same reachability contract before first show.
        # The inventory is declared with the dock bodies, never by building them.
        page_keys: set[str] = {row.key for page in PAGES for group in page.groups for row in group.rows if row.key}
        page_keys.update(key for page in PAGES for group in page.groups for row in group.rows
                         for _tool, key in row.bind_by_tool)
        page_keys.update(key for page in PAGES for group in page.groups for row in group.rows for key in row.editor_keys)
        return (super().reachable() | {key for key, (controller, _setting) in self.window.controllers.registry.settings()
                if controller.id in DOCK_SCHEMA_CONTROLLERS}
                | {key for key, (controller, _command) in self.window.controllers.registry.commands()
                   if controller.id in DOCK_SCHEMA_CONTROLLERS}
                 | page_keys | set(ToolsDock.LAZY_KEYS) | set(PlacementDock.LAZY_KEYS))

    def build(self) -> None:
        window = self.window
        factories = {
            "layers": LayersDock, "tools": ToolsDock, "objects": ObjectsDock,
            "properties": PropertiesDock, "placement": PlacementDock,
            "cinematics": CinematicsDock, "events": EventsDock,
            "settings": SettingsDock, "features": FeaturesDock, "gameplay": GameplayDock,
            "check": CheckDock, "game_log": GameLogDock, "prefabs": PrefabsDock,
            "console": ConsoleDock,
        }
        for name, _area in DOCKS:
            if name == "tool_pane":
                dock = self.tool_pane = self.create_widget(ToolPane, self)
            else:
                title, object_name = DOCK_TITLES[name]
                factory: Callable[[], QDockWidget] = partial(self._create_dock_body, name, factories[name])
                dock = self.create_widget(LazyDock, self, name, title, object_name, factory)
            self.docks[name] = dock
        self.reset_layout_action = QAction("Reset layout", self)
        self.reset_layout_action.setObjectName("classicResetLayout")
        self.reset_layout_action.setToolTip("Restore the Classic default dock layout")
        self.reset_layout_action.setStatusTip(self.reset_layout_action.toolTip())
        self._register_handlers()
        self.tool_pane.sync()
        self.toolbars: ClassicToolbars = ClassicToolbars(self)
        # A replacement shell can be constructed inside a timed transaction;
        # its bars wait for finished, just like the lazy page bodies.
        if not self.binder.deferred:
            self.toolbars.ensure_built()
            # Fill the per-ratio cache outside the timed swap.
            rasterise_legacy_cursors(window.devicePixelRatioF())
        # Retain the bound profile editor for schema reachability; LF-D3 exposes View > Profiles.
        self.profile_combo = self.create_widget(CornerCombo, window)
        self.profile_combo.setObjectName("legacyProfile")
        self.profile_combo.setAccessibleName("Profile")
        self.profile_combo.hide()
        mark_legacy_owned(self.profile_combo)
        apply_classic(self.profile_combo)
        # The one-click way to Modern, at the menu bar's right end while Legacy is up.
        self.interface_toggle = self.create_widget(InterfaceToggle, window, is_classic=True, parent=window)
        self.interface_toggle.setContentsMargins(0, 0, CORNER_TOGGLE_RIGHT_MARGIN_PX, 0)    # off the window's edge
        self.interface_toggle.hide()
        # The retained tab bar stays hidden; styling it once avoids repolish on swaps.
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
        self._active_menu_at_unmount: QAction | None = None   # the bar's open menu when Legacy last unmounted

    def _register_handlers(self) -> None:
        self.links.connect(self.reset_layout_action.triggered, self._on_reset_layout_triggered)

    def _create_dock_body(self, name: str, factory: type[QDockWidget]) -> QDockWidget:
        window = self.window
        first_allocation: int = len(self._allocations)
        try:
            binder: Binder | _BindingScope = (self.binder.scope(self.docks[name], active=self.docks[name].can_refresh_editor)
                      if name in ("events", "cinematics") else self.binder)
            if name == "events":
                body: QDockWidget = self.create_widget(factory, window, controllers=window.controllers,
                    binder=binder,
                    settings=window.settings, session=window.session, compact=True)
            elif name == "cinematics":
                body = self.create_widget(factory, window, controllers=window.controllers,
                                                      binder=binder, settings=window.settings,
                                                      session=window.session)
            else:
                body = self.create_widget(factory, window, controllers=window.controllers, binder=self.binder)
        except Exception:
            # A lazy failure must release its partial editor immediately; the
            # mounted shell and the other panels remain usable.
            for widget in self._allocations[first_allocation:]:
                if not shiboken6.isValid(widget):
                    continue
                release: Callable[[], None] | None = getattr(widget, "release", None)
                if release is not None:
                    release()
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
            del self._allocations[first_allocation:]
            raise
        self._allocations.remove(body)
        return body

    def initialize_dock(self, name: str, dock: QDockWidget) -> None:
        window = self.window
        links: Links = self.docks[name].initialization_links
        if name == "tools":
            links.connect(dock.height_map.message, window.statusBar().showMessage)
            dock.height_map.configure(window.document)
            dock.sync()
        elif name == "features":
            links.connect(dock.selected, window._feature_dock_selected)
            links.connect(dock.requested, window._feature_command)
            tool: str = window.controllers.tool()
            if tool in FEATURE_TOOLS:
                dock.tabs.setCurrentIndex(tuple(FEATURE_TOOLS).index(tool))
            dock.sync()
        elif name == "objects":
            links.connect(dock.selection_changed, window._dock_selection)
            dock.set_type_names(window.type_names)
            if window.model is not None:
                dock.configure(window.model)
                dock._layers_changed("rows")
                dock.select_objectids(window.session.selection)
        elif name == "properties":
            links.connect(dock.move_requested, window._property_move)
            links.connect(dock.heading_requested, window._property_rotate)
            window._sync_object_actions()
        elif name == "placement":
            links.connect(dock.changed, window._request_object_actions)
            dock.provider = window.template_provider
            dock.refresh()
            dock._template_inputs = window._template_inputs()
        elif name == "layers" and window.model is not None:
            dock.configure(window.model, configure_controller=False)

    def _on_reset_layout_triggered(self, _checked: bool = False) -> None:
        self.reset_layout()

    def reset_layout(self) -> None:
        window = self.window
        for name, area in DOCKS:
            dock: QDockWidget = self.docks[name]
            dock.setFloating(False)
            window.removeDockWidget(dock)
            window.addDockWidget(area, dock)
            dock.setVisible(name == "tool_pane")
        window.tabifyDockWidget(self.docks["cinematics"], self.docks["events"])
        self.toolbars.reset_layout()
        self._toolbar_layout = None
        window.prefabs_placed = False
        self._dock_visibility = {name: name == "tool_pane" for name, _area in DOCKS}
        self._default_pane_width_pending = True
        self.apply_default_pane_width()
        window.layout().activate()
        self._layout_restored = True

    def apply_initial_layout(self) -> None:
        if self.window.shell is not self or self.window.interface_switcher.pending is not None:
            return
        saved: QByteArray | None = self._initial_layout
        self._initial_layout = None
        if saved is not None:
            # First-show events build floating bodies and can redistribute dock
            # sizes. Restore only after those bodies have their final hints.
            self.restore_layout(saved)
            self.widen_narrow_restored_pane()
        else:
            self.apply_default_pane_width()
        self._prefabs_shown(not self.docks["prefabs"].isHidden())

    def apply_default_pane_width(self) -> None:
        if not self._default_pane_width_pending:
            return
        self.window.resizeDocks([self.tool_pane], [DEFAULT_PANE_DOCK_WIDTH_PX], Qt.Orientation.Horizontal)
        if self.window.isVisible():
            self._default_pane_width_pending = False

    def widen_narrow_restored_pane(self) -> None:
        """Layouts saved before 0.1.1 hold the original's narrow pane: open them at the default width.
        Runs only at startup: a pane the user narrows keeps that width for the session."""
        if self.tool_pane.isFloating() or self.tool_pane.width() >= DEFAULT_PANE_DOCK_WIDTH_PX:
            return
        self.window.resizeDocks([self.tool_pane], [DEFAULT_PANE_DOCK_WIDTH_PX], Qt.Orientation.Horizontal)

    def bind(self) -> None:
        if self.resume_parked():
            map_context: tuple[int, bool] = (self.window._map_generation, self.window.document is not None)
            if map_context != self._parked_faction_map or self.needs_refresh("document.map", "view"):
                self.faction_menu.refresh()
            return
        self.ever_bound = True
        window, docks, links = self.window, self.docks, self.links
        self.binder.bind(self.profile_combo, "profiles.active")
        self.binder.register_editor("profiles.active", window.profiles_menu.menuAction())
        links.connect(docks["prefabs"].visibilityChanged, self._prefabs_shown)
        links.connect(window.interface_switcher.started, self._on_interface_switcher_started)
        links.connect(window.interface_switcher.finished, self._on_interface_switcher_finished)
        self.binder.register_editor("session.modifiers", self.status.panes["classicShiftPane"])   # the status bar pane (D16)

    def reclaim_chrome(self) -> None:
        self._hide_profile_corner()
        self._show_interface_corner()
        # A rollback that remounts Legacy rebuilt the bar (style, corner, menu
        # order), which drops its active menu: give the open menu its place
        # back so the arrow keys still move along the bar.
        bar, action = self.window.menuBar(), self._active_menu_at_unmount
        self._active_menu_at_unmount = None
        menu = action.menu() if action is not None and shiboken6.isValid(action) else None
        was_visible: bool = self._active_menu_was_visible
        self._active_menu_was_visible = False
        is_retained_menu: bool = menu is not None and action in bar.actions()
        if not is_retained_menu or not was_visible:
            return
        if not menu.isVisible():
            # Restoring popup flags can close a menu while a failed switch remounts Legacy.
            menu.popup(bar.mapToGlobal(bar.actionGeometry(action).bottomLeft()))
        if bar.activeAction() is None:
            # A recreated native popup must release its old grab before the bar can reclaim it.
            menu.hide()
            bar.setActiveAction(action)

    def _hide_profile_corner(self) -> None:
        """LF-D3 keeps the retained profile editor off screen; View owns the choice."""
        bar = self.window.menuBar()
        if bar.cornerWidget(Qt.TopRightCorner) is self.profile_combo:
            bar.setCornerWidget(None, Qt.TopRightCorner)
        self.profile_combo.hide()

    def _show_interface_corner(self) -> None:
        """The toggle shows off (Legacy) in the menu bar's top-right corner, in the
        bar's own Windows UI font rather than the classic caption font."""
        bar = self.window.menuBar()
        self.interface_toggle.setFont(bar.font())
        self.interface_toggle.set_checked(False)
        if bar.cornerWidget(Qt.TopRightCorner) is not self.interface_toggle:
            bar.setCornerWidget(self.interface_toggle, Qt.TopRightCorner)
        self.interface_toggle.show()

    def _hide_interface_corner(self) -> None:
        """The bar's corner goes back to the next shell (Modern's progress pill)."""
        self._clear_interface_corner()
        self.interface_toggle.hide()
        self.interface_toggle.setParent(self.window)

    def _clear_interface_corner(self) -> None:
        """Takes the toggle out of the menu bar's corner. Retire also calls this:
        a build that failed early has no toggle, and a retiring one may be deleted."""
        toggle: InterfaceToggle | None = getattr(self, "interface_toggle", None)
        bar = self.window.menuBar()
        if toggle is not None and shiboken6.isValid(toggle) and bar.cornerWidget(Qt.TopRightCorner) is toggle:
            bar.setCornerWidget(None, Qt.TopRightCorner)

    def sync(self) -> None:
        """Bespoke views missed notifications while parked; controllers stayed live."""
        docks = self.docks
        self.tool_pane.sync()
        self.toolbars.sync()
        if self.needs_refresh("document.map", "session", "height", "texture", "passability", "water"):
            if docks["tools"].is_built:
                docks["tools"].sync()
        if self.needs_refresh("document.map", "selection", "records", "decals", "tracks", "zones"):
            if docks["features"].is_built:
                docks["features"].sync()
        if self.needs_refresh("document.map", "environment", "water", "texture"):
            if docks["settings"].is_built:
                docks["settings"].refresh()
        for name, kind in (("cinematics", "cinematic"), ("events", "replay")):
            if not self.needs_refresh("document." + kind, name, "records", "playback"):
                continue
            dock = docks[name]
            if not dock.is_built:
                continue
            # Reattach using the session's selected row rather than a stale row.
            blocked = dock.table.blockSignals(True)
            dock.table.setRowCount(0)
            dock.table.blockSignals(blocked)
            dock._attach(dock.document, keep_position=True)

    def mount(self) -> None:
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
        self.toolbars.mount()
        self._layout_restored = False
        from ..controls import FactionMenu
        if not hasattr(self, "faction_menu"):
            self.faction_menu = self.create_widget(FactionMenu, self.binder.scope(self.window), self.window, self.links)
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
        self._hide_profile_corner()
        self._show_interface_corner()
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

    def _on_interface_switcher_finished(self, _destination: str, ok: bool, _message: str) -> None:
        """A swap ended, done or rolled back. If Legacy is the mounted shell,
        watch new widgets from now on (never during the swap itself)."""
        if self.window.shell is self and top_levels(self.window).classic:
            objects: ObjectsController = self.window.controllers.objects
            has_unsupported_shape: bool = objects.get("scatter_shape") not in LEGACY_SCATTER_SHAPES
            if ok and has_unsupported_shape:
                objects.set("scatter_shape", "Brush")
            if not self.window.interface_switcher.is_cursor_rasterisation_blocked:
                # Fill the per-ratio cache outside the timed swap.
                rasterise_legacy_cursors(self.window.devicePixelRatioF())
            self.tool_pane.sync()
            if not self.toolbars.bars:
                self.toolbars.ensure_built()
                self.toolbars.mount()
                if self._toolbar_layout is not None and not self.restore_layout(self._toolbar_layout):
                    self.reset_layout()
                    # Commit preserved the pending snapshot before bars existed;
                    # replace a rejected snapshot with the actual default state.
                    self.window.settings.setValue(self.LAYOUT_KEY, self.save_layout())
                self._toolbar_layout = None
            self.toolbars.sync()
            for dock in self.docks.values():
                if not isinstance(dock, LazyDock):
                    continue
                if not dock.isHidden():
                    dock.ensure_built()
                if dock.is_built:
                    dock.move_editor_home()
                    dock.catch_up_editor()
            self._prefabs_shown(not self.docks["prefabs"].isHidden())
            self._watch_new_widgets()

    def tool_cursor(self, tool: str | None, mode: str, device_ratio: float,
                    default: Qt.CursorShape | QCursor) -> Qt.CursorShape | QCursor:
        # Gesture cancellation can refresh cursors after timing starts but before pending exists.
        if self.window.interface_switcher.is_cursor_rasterisation_blocked:
            return default
        name: str | None = {"Raise": "raise", "Lower": "lower"}.get(tool)
        if tool == "Paint texture" and mode in ("Draw", "Fill"):
            name = "bucket" if mode == "Fill" else "brush"
        return rasterise_legacy_cursors(device_ratio)[name] if name is not None else default

    def _watch_new_widgets(self) -> None:
        """Style what was built or shown while nothing watched (Legacy away, or
        the swap running, whose late steps can open a window or add a status
        bar child) and the main window's open windows and hidden dialogs, then
        let TopLevels style each widget as it is polished or shown. The scan
        (about 3 ms) runs once the swap is timed and done, before a 2D swap
        paints; a 3D swap can paint first, so a widget built meanwhile may show
        one frame unstyled."""
        window = self.window
        for root in (*self.docks.values(), *self.toolbars.bars, window.statusBar(), *self._shared_chrome()):
            restyle_unstyled_descendants(root)
        top_levels(window).style_windows()
        top_levels(window).start_watching()

    def _legacy_owned_roots(self) -> list[QWidget]:
        """The trees that keep Classic while Legacy is parked (§5.1), with the
        docks' tab strips (QMainWindow's, styled by _style_dock_tab_strips)."""
        window = self.window
        dock_tab_strips = window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly)
        return [*self.docks.values(), *self.toolbars.bars, *dock_tab_strips, self.profile_combo, window.view_host.tabs.tabBar(),
                window.statusBar()]

    def _shared_chrome(self) -> tuple[QWidget, ...]:
        """The shared surfaces that follow the mounted shell (§5.1): the menu
        bar and its menus. The status bar is Legacy's (build)."""
        return (self.window.menuBar(),)

    def focus_pending(self, widget: QWidget) -> None:
        for page_id, page in self.tool_pane.pages.items():
            if not page.isAncestorOf(widget):
                continue
            self.tool_pane.select_page(page_id)
            # A pending editor already exists, but its group may have been collapsed since editing.
            for row in page.rows:
                if row.control is widget or row.control.isAncestorOf(widget):
                    group_label: str = next(group.label for group in page.spec.groups
                                            if any(declared is row.spec for declared in group.rows))
                    page.reveal_setting(row.spec.widget_id or row.key, group_label=group_label)
                    break
            break
        super().focus_pending(widget)

    def show_readout(self, text: str, hit: tuple[float, float, float] | None = None) -> None:
        self.status.show_readout(text, hit)

    def _prefabs_shown(self, visible: bool) -> None:
        """The first time the Prefabs dock shows (the View menu), it joins
        Place type's tab group and is placed (MainWindow.prefabs_placed,
        saved in the layout). A placed dock is never moved: later shows,
        and a restored layout that carries the flag, leave it where it is."""
        window = self.window
        if not visible or self._parked or window.restoring_state or window.prefabs_placed:
            return
        if window.interface_switcher.pending is not None:
            return
        dock: QDockWidget = self.docks["prefabs"]
        placement: QDockWidget = self.docks["placement"]
        # Prefabs complements the type picker: opening both companions
        # makes their existing first-visit tab group immediately usable.
        placement.show()
        window.tabifyDockWidget(placement, dock)
        dock.raise_()
        window.prefabs_placed = True

    def _style_dock_tab_strips(self) -> None:
        """The docks' tab strips belong to QMainWindow but show only Legacy's
        docks: they keep Classic like the docks. A restored layout can create
        new strips, and their height is part of the dock geometry, so they are
        styled before the final activation."""
        for bar in self.window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly):
            apply_classic(bar)

    def layout_ready(self) -> None:
        if not self._layout_restored:
            if not self.restore_layout(getattr(self, "_unmounted_layout", None)):
                self.reset_layout()
        self._style_dock_tab_strips()
        self.window.layout().activate()

    def unmount(self) -> None:
        window = self.window
        self._active_menu_at_unmount = window.menuBar().activeAction()   # for a rollback (reclaim_chrome)
        active_action: QAction | None = self._active_menu_at_unmount
        self._active_menu_was_visible = bool(active_action is not None and active_action.menu() is not None
                                             and active_action.menu().isVisible())
        top_levels(window).stop_watching()     # before the docks are hidden, then parked
        if self.docks["properties"].is_built:
            self.docks["properties"].invalidate_drafts()
        # Capture before hiding any dock or changing the central chrome. Dock
        # sizes alone cannot describe splitters, tab groups or floating docks.
        self._unmounted_layout = self.save_layout()
        self.toolbars.unmount()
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
        self._hide_interface_corner()
        for name, _area in DOCKS:
            # Retain QMainWindow's dock geometry, tab groups and floating state.
            self.docks[name].hide()

    def park(self) -> None:
        if self._parked:
            return
        self._parked_faction_map: tuple[int, bool] = (self.window._map_generation, self.window.document is not None)
        super().park()
        self.toolbars.links.pause()
        self._parked_links.append(self.toolbars.links)
        for dock in self.docks.values():
            if isinstance(dock, LazyDock):
                dock.initialization_links.pause()
                self._parked_links.append(dock.initialization_links)
        for page in self.tool_pane.pages.values():
            # Paused producers cannot mark edits stale until this shell resumes.
            page.mark_stale()
            page._links.pause()
            self._parked_links.append(page._links)
            for preview in page.findChildren(HeightPreview):
                preview.camera_links.pause()
                self._parked_links.append(preview.camera_links)

    def unbind(self) -> None:
        """The window closes (or the shell retires): Legacy's live hooks stop
        with it, since a closed window can outlive its event loop's other windows.
        A retiring shell that another Legacy shell replaced leaves them running."""
        if self.window.shell is self:
            top_levels(self.window).stop_watching()
        status = getattr(self, "status", None)      # a build that failed part-way never set it
        if status is not None:
            status.unmount()
        toolbars: ClassicToolbars | None = getattr(self, "toolbars", None)
        if toolbars is not None:
            toolbars.release()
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
        self._clear_interface_corner()
        toolbars: ClassicToolbars | None = getattr(self, "toolbars", None)
        if toolbars is not None:
            toolbars.unmount()
            for bar in toolbars.bars:
                bar.setParent(None)
        for dock in self.docks.values():
            if shiboken6.isValid(dock):
                self.window.removeDockWidget(dock)
                # restoreState searches child docks by objectName. Retired
                # widgets must not shadow a replacement before DeferredDelete.
                dock.hide()
                dock.setParent(None)
        super().retire()

    def save_layout(self) -> QByteArray:
        from ..main_window import WINDOW_STATE_VERSION
        if self._parked:
            return QByteArray(self._unmounted_layout)
        if not self.toolbars.bars and self._toolbar_layout is not None:
            return QByteArray(self._toolbar_layout)
        if self.window.updatesEnabled():
            self._raised_docks = [name for name, dock in self.docks.items()
                                  if self.window.tabifiedDockWidgets(dock) and not dock.visibleRegion().isEmpty()]
        self.window.layout().activate()
        return self.window.layout_snapshot(WINDOW_STATE_VERSION)     # with the Prefabs placed flag

    def restore_layout(self, data: QByteArray | bytes | None) -> bool:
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
        if not self.toolbars.bars:
            # Restore once, with every named bar present, after finished.
            # Persist the original snapshot if the transaction saves sooner.
            self._toolbar_layout = data
            self._layout_restored = True
            return True
        if self._toolbar_layout is None and self.window.saveState(WINDOW_STATE_VERSION) == state:
            restored = True
            self.window.prefabs_placed = placed     # what restoreState would take back
        else:
            restored = bool(self.window.restoreState(QByteArray(data), WINDOW_STATE_VERSION))
        if restored:
            self._default_pane_width_pending = False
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
