"""The Classic menu layout (the recorded test results, LC-D14).

The window creates every command action once; Modern's menus are the tree it
builds (_make_menus). While Legacy is mounted, ClassicMenus rearranges the
File, Edit, View and Tools menus and the menu-bar order into the original
editor's arrangement, overrides a few labels, and adds its own entries (the
inline recent files, the layer toggles that have no command, Status Bar,
Object Overview, Panels and the trailing TED-Edit submenus). remove() puts back the exact tree,
labels and check states it found. Its one document edit is Tools > Remove All Teams.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import shiboken6
from PySide6.QtCore import QObject
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QDockWidget, QMenu, QWidget

from .template_layout import UNAVAILABLE_REASON
from ...d3d.members import memberless_team_ids
from ..bindings import Links
from ..view_host import WORKSPACE_3D, WORKSPACE_2D

if TYPE_CHECKING:
    from ...controllers.schema import Applicability, Command
    from ...controllers.view import ViewController
    from ...d3d.objects import ObjectAssets
    from ...document import MapDocument
    from ...model import MapModel
    from ..shells.legacy import LegacyShell

INLINE_RECENT = 4                # the original's MRU list in File; the rest go to More recent files
STATUS_BAR_SHORTCUT = "Ctrl+B"   # View > Status Bar; Legacy only, no registry binding uses it
TOOLBAR_SHORTCUT = "Ctrl+T"      # View > Toolbar; Legacy only
RAIL_TOOL_COUNT = 10
REMOVE_TEAMS_LABEL = "Remove All Teams"   # the action's text and its undo entry
# These menu entries retain the former Advanced buttons' schema gates rather
# than the main window's additional live-viewport gate on letter shortcuts.
LOCAL_CINEMATIC_COMMANDS: frozenset[str] = frozenset((
    "cinematic.toggle_look_through", "cinematic.camera_track", "cinematic.target_track",
))
# These formerly had only shortcuts, but Classic's exposure contract includes them.
ADDITIONAL_COMMANDS = ("brush.smaller", "brush.larger", "camera.centre_on", "objects.rotate_left",
                       "objects.rotate_right", "palette.open", "measure.tool", "measure.clear",
                       "cinematic.toggle_look_through", "cinematic.camera_track", "cinematic.target_track",
                       *(f"rail.{index}" for index in range(RAIL_TOOL_COUNT)))

# The original's labels for shared actions (applied at mount, restored at unmount).
LABELS = {
    "file.new_land": "&New Land",
    "file.new_space": "New S&pace\tCtrl+P",
    "file.save_as": "Save &As...",
    "map.properties": "&Map Properties",
    "passability.reset": "Reset Passability",
    "water.convert": "Convert Water",
    "view.toggle_passability": "View &Passability",
    "view.toggle_water": "V&iew Water",
    "view.toggle_fog": "View &Fog",
    "map.compute_shadows": "Compute T&errain Shadows",
    "file.export_map_preview": "Generate Map Preview Image",
    "file.test_in_game": "Test Map In &Game",
    "app.quit": "E&xit",
    "objects.cut": "Cu&t",
    "objects.copy": "&Copy",
    "objects.paste": "&Paste",
    "tool.texture": "Texture View",
    "tool.height": "Height View",
    "tool.environment": "Scene View",
    "tool.objects": "Object View",
    "view.toggle_wireframe": "&Wireframe",
    "view.toggle_objects": "&Hide Objects",
    "settings.thumbnails": "Thumbnails...",
    "help.about": "&About TerrainEditor...",
}
# Shared camera commands the View list shows under the original's names. They
# also sit in View > Camera under TED-Edit's names, so the list holds a proxy
# action (the shared action keeps its label and its one shortcut).
PROXIES = {"camera.overhead": "View Map Overhea&d", "camera.game": "Lock Camera", "camera.home": "Reset Camera"}
# Shared layer commands shown checked in the Classic View list: the view
# setting each reads, and whether the check means the layer is off.
CHECKED_COMMANDS = {
    "view.toggle_wireframe": ("wireframe_visible", False),
    "view.toggle_objects": ("objects_visible", True),       # Hide Objects: checked while the layer is off
    "view.toggle_passability": ("passability_visible", False),
    "view.toggle_water": ("water_visible", False),
    "view.toggle_fog": ("fog_visible", False),
}
# View toggles for layers with no command: (view setting, label).
LAYER_TOGGLES = (("ranges_visible", "Show Object Ranges"), ("soft_shadows_visible", "Soft Shadows"),
                 ("bloom_visible", "Bloom"))
HEAT_TOGGLES = (("heat_visible", "Heat Distortions"), ("heat_debug_visible", "Heat Debug"))
# The Panels submenu's order (§4.2); docks M2 adds join it then.
SHORTCUTS: dict[str, tuple[str, ...]] = {
    "edit.undo": ("Ctrl+Z", "Alt+Backspace"), "edit.redo": ("Ctrl+Y",),
    "objects.cut": ("Ctrl+X", "Shift+Delete"), "objects.copy": ("Ctrl+C", "Ctrl+Insert"),
    "objects.paste": ("Ctrl+V", "Shift+Insert"),
    "file.new_land": ("Ctrl+L", "Ctrl+N"), "file.new_space": (),
    "file.save_as": ("Ctrl+A",), "file.revert": ("Ctrl+R",),
    "map.properties": ("Ctrl+M",), "file.test_in_game": ("Ctrl+G",),
    "map.compute_shadows": ("Ctrl+E",), "camera.overhead": ("Ctrl+D",),
    "camera.home": ("Home",),
}
UNAVAILABLE_TOOLTIP = UNAVAILABLE_REASON
PANEL_ORDER = ("tool_pane", "tools", "layers", "objects", "properties", "placement", "cinematics", "events", "settings",
               "features", "gameplay", "check", "game_log", "prefabs", "console")


def _arrange_actions(widget: QWidget, target_actions: list[QAction]) -> None:
    """Give ``widget`` exactly ``target_actions``, in that order, moving
    only the actions out of place: every add or remove makes a menu or the menu
    bar lay itself out again, and the swap pays for each. Never clear(): it
    deletes the actions a menu owns, such as its separators."""
    current: list[QAction] = list(widget.actions())
    for index, action in enumerate(target_actions):
        if index < len(current) and current[index] is action:
            continue
        if index < len(current):
            widget.insertAction(current[index], action)    # moves the action if the widget has it
        else:
            widget.addAction(action)
        if action in current:
            current.remove(action)
        current.insert(index, action)
    for action in current[len(target_actions):]:
        widget.removeAction(action)


class ClassicMenus(QObject):
    """Owned by the Legacy shell; apply() at mount, remove() at unmount."""

    def __init__(self, shell: LegacyShell) -> None:
        super().__init__(shell)
        self.shell = shell
        self.window = shell.window
        self.applied = False
        self._snapshot: dict[QMenu, tuple[QAction, ...]] = {}
        self._bar_order: tuple[QAction, ...] = ()
        self._labels: dict[QAction, str] = {}
        self._shortcuts: dict[QAction, list[QKeySequence]] = {}
        self._checkable: dict[QAction, tuple[bool, bool]] = {}
        self._separators: list[QAction] = []
        self._recent_actions: list[QAction] = []
        self.ted_edit_menus: dict[str, QMenu] = {}
        self._links = Links()
        # The window owns these menus, as it owns the shared ones (MainWindow._add_window_menu):
        # a style sheet set on the bar repolishes every child of it.
        window = self.window
        self.more_recent_menu = QMenu("More recent files", window)
        self.more_recent_menu.setObjectName("classicMoreRecent")
        self.panels_menu = QMenu("Panels", window)
        self.panels_menu.setObjectName("classicPanels")
        self.panel_separator = QAction(self)
        self.panel_separator.setSeparator(True)
        self.additional_menu = QMenu("Additional commands", window)
        self.additional_menu.setObjectName("classicAdditionalCommands")
        self.additional_actions: dict[str, QAction] = {}
        for command_id in ADDITIONAL_COMMANDS:
            action: QAction | None = (None if command_id in LOCAL_CINEMATIC_COMMANDS
                                      else window.command_actions.get(command_id))
            if action is None:
                command: Command = window.controllers.registry.command(command_id)[1]
                action = QAction(command.label, self.additional_menu)
                shell.binder.bind_command(action, command_id)
            self.additional_actions[command_id] = action
            self.additional_menu.addAction(action)
        self.pages_menu = QMenu("Tool pages", window)
        self.pages_menu.setObjectName("classicPageChooser")
        for action in shell.tool_pane.page_actions.values():
            self.pages_menu.addAction(action)
        self.heat_menu = QMenu("Heat Distortions", window)
        self.heat_menu.setObjectName("classicHeat")
        self.status_bar_action = QAction("Status &Bar", self)
        self.status_bar_action.setObjectName("classicStatusBarAction")
        self.status_bar_action.setShortcut(QKeySequence(STATUS_BAR_SHORTCUT))
        self.status_bar_action.setStatusTip("Show or hide the status bar")
        self.status_bar_action.setCheckable(True)
        self.object_overview_action = QAction("Object Overview Dialog", self)
        self.object_overview_action.setObjectName("classicObjectOverview")
        self.object_overview_action.setStatusTip("Show or hide the Objects panel")
        self.object_overview_action.setCheckable(True)
        self.layer_actions: dict[str, QAction] = {}
        view: ViewController = self.window.controllers.view
        for key, label in (*LAYER_TOGGLES, *HEAT_TOGGLES):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setData(key)
            action.setStatusTip(view.setting(key).tooltip or f"Show or hide {view.setting(key).label}")
            self.layer_actions[key] = action
        for key, _label in HEAT_TOGGLES:
            self.heat_menu.addAction(self.layer_actions[key])
        self.graphics_menus = window.graphics_menus
        self.render_menus: list[QMenu] = self.graphics_menus.menus
        self.anti_aliasing_action = QAction("Anti-Aliasing", self)
        self.anti_aliasing_action.setEnabled(False)
        self.anti_aliasing_action.setToolTip(UNAVAILABLE_TOOLTIP)
        self.anti_aliasing_action.setStatusTip(UNAVAILABLE_TOOLTIP)
        self.remove_teams_action = QAction(REMOVE_TEAMS_LABEL, self)
        # static-surfaces section 5: always enabled, as in the original.
        self.remove_teams_action.setStatusTip("Delete the teams that have no members")
        self.workspace_actions: dict[str, QAction] = {}
        group: QActionGroup = QActionGroup(self)
        for workspace, label in ((WORKSPACE_3D, "3D View"), (WORKSPACE_2D, "2D Map")):
            action = QAction(label, self)
            action.setData(workspace)
            action.setStatusTip(f"Show {label}")
            action.setCheckable(True)
            group.addAction(action)
            self.workspace_actions[workspace] = action
        self.proxies: dict[str, QAction] = {}
        for command_id, label in PROXIES.items():
            proxy = QAction(self)
            proxy.setData(command_id)
            proxy.setProperty("classicLabel", label)
            self.proxies[command_id] = proxy

        overrides: dict[QAction, list[QKeySequence]] = {
            self._command(command_id): [QKeySequence(key) for key in keys]
            for command_id, keys in SHORTCUTS.items()
        }
        reserved: set[str] = {key.toString() for keys in overrides.values() for key in keys}
        reserved.update((STATUS_BAR_SHORTCUT, TOOLBAR_SHORTCUT))
        self._shortcut_targets: dict[QAction, list[QKeySequence]] = {}
        for action in window.command_actions.values():
            keys: list[QKeySequence] = action.shortcuts()
            target: list[QKeySequence] = overrides.get(action, [key for key in keys if key.toString() not in reserved])
            if keys != target:
                self._shortcut_targets[action] = target

        self._register_handlers("construction")

    # -- the layout ---------------------------------------------------------

    def _command(self, command_id: str) -> QAction:
        return self.window.command_actions[command_id]

    def _separator(self, index: int) -> QAction:
        """The index-th Classic separator (the layout reuses them at every mount)."""
        while len(self._separators) <= index:
            separator = QAction(self)
            separator.setSeparator(True)
            self._separators.append(separator)
        return self._separators[index]

    def _layout(self) -> dict[QMenu, list[QAction | QMenu | None]]:
        """Each rearranged menu's entries in order: a QAction, a QMenu, or None for a separator."""
        from ..object_menu import GROUP_COMMANDS
        window, command = self.window, self._command
        docks = self.shell.docks
        additional: dict[str, QAction] = self.additional_actions
        file_menu = [command("file.new_land"), command("file.new_space"), command("file.open"),
                     window.import_menu, command("file.save"), window.lighting_action,
                     command("file.save_as"), window.export_menu, command("file.revert"), None,
                     command("map.properties"), None, *self._recent_actions, self.more_recent_menu,
                     None, command("app.quit")]
        edit_menu = [command("edit.undo"), command("edit.redo"),
                     command("checkpoints.create"), command("checkpoints.list"), None,
                     command("objects.cut"), command("objects.copy"), command("objects.paste"),
                     command("objects.delete"), window.delete_decal_action,
                     command("objects.duplicate"), command("objects.rotate"),
                     additional["objects.rotate_left"], additional["objects.rotate_right"], command("objects.replace_type"),
                     command("favourites.pin"), command("favourites.unpin"), window.arrange_menu,
                     command("objects.drop_to_terrain"), command("objects.raise_by"), window.select_by_menu,
                     *(command(c) for c in GROUP_COMMANDS), command("prefabs.save"),
                     window.object_layers_menu, window.scatter_field_menu, None,
                     command("passability.reset"), command("passability.reset_slopes"), command("water.convert")]
        view_menu = [self.shell.toolbars.toolbar_action, self.status_bar_action, None,
                     command("view.toggle_wireframe"), command("view.toggle_objects"),
                     command("view.toggle_passability"), command("view.toggle_water"), command("view.toggle_fog"),
                     self.proxies["camera.overhead"], additional["camera.centre_on"], self.shell.faction_menu, self.layer_actions["ranges_visible"],
                     None, self.proxies["camera.game"], self.proxies["camera.home"], None,
                     *self.render_menus,
                     self.layer_actions["soft_shadows_visible"], self.layer_actions["bloom_visible"],
                     self.heat_menu, self.anti_aliasing_action, None,
                     *self.workspace_actions.values(), window.profiles_menu, None,
                     window.camera_menu, command("view.fit"), command("view.map_camera"), window.key_hints_action,
                     window.grid_menu, window.compass_action, window.reference_menu, window.interface_menu,
                     window.theme_menu, window.original_limits_action, self.panels_menu]
        tools_menu = [command("tool.texture"), additional["brush.smaller"], additional["brush.larger"],
                      command("generators.autopaint"), window.brush_presets_menu,
                      command("tool.height"), command("generators.erosion"), command("tool.environment"),
                      command("tool.objects"), additional["measure.tool"], additional["measure.clear"],
                      *(additional[f"rail.{index}"] for index in range(RAIL_TOOL_COUNT)), None, command("map.compute_shadows"), self.remove_teams_action, None,
                      command("file.export_map_preview"), command("map.rotate"),
                      command("file.export_preview"), command("map.shift"), command("map.resize"), command("map.mirror_half"),
                      command("bounds.toggle"), command("space.backdrop"), None,
                      command("file.test_in_game"), command("file.test_again"), command("map.check"), None,
                      self.object_overview_action, command("tool.events"), window.animation_action,
                      *(additional[key] for key in ADDITIONAL_COMMANDS if key in LOCAL_CINEMATIC_COMMANDS), None,
                      additional["palette.open"], command("scripting.console"), window.macros_menu,
                      command("agent.bridge"), command("agent.setup")]
        original_file: list[QAction | QMenu | None] = [command("file.new_land"), command("file.new_space"),
            command("file.open"), command("file.save"), command("file.save_as"), command("file.revert"), None,
            command("map.properties"), None, *self._recent_actions,
            *([None] if self._recent_actions else []), command("app.quit")]
        original_edit: list[QAction | QMenu | None] = [command("edit.undo"), command("edit.redo"), None,
            command("objects.cut"), command("objects.copy"), command("objects.paste"), None,
            command("passability.reset"), command("water.convert")]
        original_view: list[QAction | QMenu | None] = [self.shell.toolbars.toolbar_action, self.status_bar_action, None,
            command("view.toggle_wireframe"), command("view.toggle_objects"), command("view.toggle_passability"),
            command("view.toggle_water"), command("view.toggle_fog"), self.proxies["camera.overhead"],
            self.shell.faction_menu, self.layer_actions["ranges_visible"], None, self.proxies["camera.game"],
            self.proxies["camera.home"], None, *self.render_menus, self.layer_actions["soft_shadows_visible"],
            self.layer_actions["bloom_visible"], self.heat_menu, self.anti_aliasing_action]
        original_tools: list[QAction | QMenu | None] = [command("tool.texture"), command("tool.height"),
            command("tool.environment"), command("tool.objects"), None, command("map.compute_shadows"),
            self.remove_teams_action, None, command("file.export_map_preview"), command("map.rotate"), None,
            command("file.test_in_game"), None, self.object_overview_action]
        original_help: list[QAction | QMenu | None] = [command("help.about")]
        help_menu: list[QAction | QMenu | None] = [command("help.about"), command("help.show_logs")]
        # LF-D4 keeps the original popup intact. Bookmarks has the same View path in both shells.
        layout: dict[QMenu, list[QAction | QMenu | None]] = {}
        for name, original, current in (("file", original_file, file_menu),
                                         ("edit", original_edit, edit_menu),
                                         ("view", original_view, view_menu),
                                         ("tools", original_tools, tools_menu),
                                         ("help", original_help, help_menu)):
            additions: list[QAction | QMenu | None] = [
                entry for entry in current if entry is not None and entry not in original]
            menu: QMenu = getattr(window, f"{name}_menu")
            layout[menu] = original
            if not additions:
                continue
            if name not in self.ted_edit_menus:
                submenu: QMenu = QMenu("TED-Edit", window)
                submenu.setObjectName(f"classicTedEdit{name.title()}")
                submenu.setToolTipsVisible(True)
                self.ted_edit_menus[name] = submenu
            submenu = self.ted_edit_menus[name]
            layout[submenu] = additions
            layout[menu] = [*original, None, window.bookmarks_menu, submenu] if name == "view" else [*original, None, submenu]
        panel_toggles = [docks[name].toggleViewAction() for name in PANEL_ORDER if name in docks]
        _arrange_actions(self.panels_menu, [*panel_toggles, self.pages_menu.menuAction(),
                                                   self.panel_separator,
                                                   self.shell.reset_layout_action])
        return layout

    def _place(self, layout: dict[QMenu, list[QAction | QMenu | None]]) -> None:
        """Give each menu its entries: None becomes the next Classic separator,
        a QMenu its menuAction()."""
        separators = 0
        for menu, entries in layout.items():
            target_actions: list[QAction] = []
            for entry in entries:
                if entry is None:
                    target_actions.append(self._separator(separators))
                    separators += 1
                elif isinstance(entry, QMenu):
                    target_actions.append(entry.menuAction())
                else:
                    target_actions.append(entry)
            _arrange_actions(menu, target_actions)

    def apply(self) -> None:
        if self.applied:
            return
        window = self.window
        bar = window.menuBar()
        self._bar_order = tuple(bar.actions())
        self.refresh_recent(rebuild_menu=False)
        layout = self._layout()
        self._snapshot = {menu: tuple(menu.actions()) for menu in layout}
        self._place(layout)
        # Keep Help at the original anchor; Settings follows the original menus.
        order = [window.file_menu, window.edit_menu, window.view_menu, window.tools_menu,
                 window.help_menu, window.settings_menu]
        placed = [menu.menuAction() for menu in order]
        others = [action for action in self._bar_order if action not in placed]
        _arrange_actions(bar, placed + others)
        for command_id, label in LABELS.items():
            action: QAction = self._command(command_id)
            self._labels[action] = action.text()
            action.setText(label)
        for command_id in CHECKED_COMMANDS:
            action: QAction = self._command(command_id)
            self._checkable[action] = (action.isCheckable(), action.isChecked())
            action.setCheckable(True)
        for action, target in self._shortcut_targets.items():
            self._shortcuts[action] = action.shortcuts()
            action.setShortcuts(target)
        self._view_tooltips_visible: bool = window.view_menu.toolTipsVisible()
        window.view_menu.setToolTipsVisible(True)
        self._register_handlers("mount")
        self._on_view_host_viewport_changed()
        window.addAction(self.shell.toolbars.toolbar_action)
        window.addAction(self.status_bar_action)
        self.status_bar_action.setChecked(not window.statusBar().isHidden())
        objects: QDockWidget | None = self.shell.docks.get("objects")
        if objects is not None:
            self.object_overview_action.setChecked(objects.toggleViewAction().isChecked())
        self._on_view_availability_changed()
        self._on_shared_command_changed()
        self.applied = True

    def remove(self) -> None:
        if not self.applied:
            return
        window = self.window
        self._links.release()
        window.view_menu.setToolTipsVisible(self._view_tooltips_visible)
        window.removeAction(self.shell.toolbars.toolbar_action)
        window.removeAction(self.status_bar_action)
        # Legacy's own menus leave with their entries: one open across the swap
        # would stay up in Modern, unthemed and no longer reachable.
        for menu in (*self._own_menus(), *self.render_menus):
            menu.hide()
        for menu, actions in self._snapshot.items():
            if not shiboken6.isValid(menu):
                continue
            _arrange_actions(menu, [action for action in actions if shiboken6.isValid(action)])
        bar_actions = [action for action in self._bar_order if shiboken6.isValid(action)]
        _arrange_actions(window.menuBar(), bar_actions)
        for action, text in self._labels.items():
            if shiboken6.isValid(action):
                action.setText(text)
        for action, (checkable, checked) in self._checkable.items():
            if shiboken6.isValid(action):
                action.setChecked(checked)
                action.setCheckable(checkable)
        for action, keys in self._shortcuts.items():
            action.setShortcuts(keys)
        self._shortcuts.clear()
        self._snapshot, self._labels, self._checkable = {}, {}, {}
        self.applied = False

    def release(self) -> None:
        """The shell retires: remove the layout, then delete its own menus (the window would keep them)."""
        self.remove()
        for menu in self._own_menus():
            menu.deleteLater()

    def _own_menus(self) -> list[QMenu]:
        # Graphics popups belong to MainWindow and survive failed shell candidates.
        return [menu for menu in (self.more_recent_menu, self.panels_menu, self.pages_menu, self.additional_menu, self.heat_menu, *self.ted_edit_menus.values())
                if shiboken6.isValid(menu)]

    # -- dynamic parts ------------------------------------------------------

    def refresh_recent(self, rebuild_menu: bool = True) -> None:
        """The first four recent files inline in File, the rest under More recent files."""
        window = self.window
        paths = window._recent_paths()
        for action in self._recent_actions:
            action.deleteLater()
        self._recent_actions = []
        for number, path in enumerate(paths[:INLINE_RECENT], start=1):
            action = QAction(f"&{number} {Path(path).name}", self)
            action.setStatusTip(f"Open {path}")
            action.setData(path)
            self._recent_actions.append(action)
        self.more_recent_menu.clear()
        for path in paths[INLINE_RECENT:]:
            action = self.more_recent_menu.addAction(path)
            action.setStatusTip(f"Open {path}")
            action.setData(path)
        self._register_handlers("recent")
        self.more_recent_menu.setEnabled(len(paths) > INLINE_RECENT)
        if rebuild_menu and self.applied:
            self._place(self._layout())

    def _register_handlers(self, lifetime: Literal["construction", "mount", "recent"]) -> None:
        # Owned actions live with the shell; shared producers connect only while mounted.
        if lifetime == "construction":
            self.status_bar_action.toggled.connect(self._on_status_bar_action_toggled)
            self.object_overview_action.triggered.connect(self._on_object_overview_action_triggered)
            self.remove_teams_action.triggered.connect(self._on_remove_teams_action_triggered)
            for action in self.layer_actions.values():
                action.triggered.connect(self._on_layer_action_triggered)
            for action in self.workspace_actions.values():
                action.triggered.connect(self._on_workspace_action_triggered)
            for proxy in self.proxies.values():
                proxy.triggered.connect(self._on_proxy_action_triggered)
            return
        if lifetime == "recent":
            for action in (*self._recent_actions, *self.more_recent_menu.actions()):
                action.triggered.connect(self.window._open_recent)
            return
        self._links.connect(self.window.view_host.viewport_changed, self._on_view_host_viewport_changed)
        objects: QDockWidget | None = self.shell.docks.get("objects")
        if objects is not None:
            self._links.connect(objects.toggleViewAction().toggled, self.object_overview_action.setChecked)
        view: ViewController = self.window.controllers.view
        self._links.connect(view.changed, self._on_view_changed)
        self._links.connect(view.availability_changed, self._on_view_availability_changed)
        self._links.connect(self.window.file_menu.aboutToShow, self._on_file_menu_about_to_show)
        for command_id in PROXIES:
            self._links.connect(self._command(command_id).changed, self._on_shared_command_changed)

    def _on_proxy_action_triggered(self, _checked: bool = False) -> None:
        self._command(self.sender().data()).trigger()
        self._on_shared_command_changed()

    def _on_file_menu_about_to_show(self) -> None:
        self.refresh_recent()

    def _on_shared_command_changed(self) -> None:
        """Mirror each shared action's state; the shortcut is shown, not bound
        (after a tab, as QMenu draws shortcut text), so it fires only once."""
        for command_id, proxy in self.proxies.items():
            shared: QAction = self._command(command_id)
            # The original menu shows SpaceBar without an accelerator (static-surfaces section 2).
            keys: str = "SpaceBar" if command_id == "camera.game" else shared.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            proxy.setText(proxy.property("classicLabel") + (f"\t{keys}" if keys else ""))
            proxy.setEnabled(shared.isEnabled())
            proxy.setCheckable(shared.isCheckable())
            proxy.setChecked(shared.isChecked())
            proxy.setStatusTip(shared.statusTip())
            proxy.setToolTip(shared.toolTip())

    def _on_workspace_action_triggered(self, _checked: bool = False) -> None:
        self.window.view_host.show_workspace(self.sender().data())

    def _on_view_host_viewport_changed(self) -> None:
        workspace: str | None = self.window.view_host.current_workspace()
        for key, action in self.workspace_actions.items():
            action.setChecked(key == workspace)

    def _on_status_bar_action_toggled(self, checked: bool) -> None:
        self.window.statusBar().setVisible(checked)

    def _on_object_overview_action_triggered(self, _checked: bool = False) -> None:
        objects: QDockWidget | None = self.shell.docks.get("objects")
        if objects is not None:
            objects.toggleViewAction().trigger()

    def _on_remove_teams_action_triggered(self, _checked: bool = False) -> None:
        """Delete the companies that spawn no member (button_parity 32883). Unlike
        the original (ui-inventory README section 19), the delete is one undo entry
        and dirties the map, and Save never runs it (ui_parity K3)."""
        window = self.window
        document: MapDocument | None = window.session.map_document
        # Only the Direct3D view loads object assets; members cannot be spawned without them.
        assets: ObjectAssets | None = getattr(window.terrain_view, "object_assets", None)
        if document is None or assets is None:
            window.statusBar().showMessage("Remove All Teams needs the map's objects loaded")
            return
        model: MapModel = window.model
        team_ids: list[int] = memberless_team_ids(model.objects, assets, model.heights, model.passability)
        if not team_ids:
            window.statusBar().showMessage("No memberless teams to remove")
            return
        removed: bool | None = window.controllers.objects.guarded(
            "Remove All Teams refused", lambda: document.delete_objects(team_ids, label=REMOVE_TEAMS_LABEL))
        if removed:
            window.statusBar().showMessage(f"Removed {len(team_ids)} memberless teams")

    def _on_layer_action_triggered(self, checked: bool) -> None:
        action: QAction = self.sender()
        if not self.window.controllers.view.set(action.data(), checked):
            self._on_view_availability_changed()            # a refusal puts the check back

    def _on_view_changed(self, _name: str) -> None:
        self._on_view_availability_changed()

    def _on_view_availability_changed(self, *_args: object) -> None:
        view: ViewController = self.window.controllers.view
        for command_id, (key, inverted) in CHECKED_COMMANDS.items():
            action: QAction = self._command(command_id)
            action.setChecked(bool(view.get(key)) != inverted)
        for key, action in self.layer_actions.items():
            action.setChecked(bool(view.get(key)))
            applicability: Applicability = view.applicability(key)
            action.setEnabled(applicability.enabled)
            if applicability.reason:
                action.setToolTip(applicability.reason)
