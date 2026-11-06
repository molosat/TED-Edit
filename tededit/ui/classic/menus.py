"""The Classic menu layout (the recorded test results, LC-D14).

The window creates every command action once; Modern's menus are the tree it
builds (_make_menus). While Legacy is mounted, ClassicMenus rearranges the
File, Edit, View and Tools menus and the menu-bar order into the original
editor's arrangement, overrides a few labels, and adds its own entries (the
inline recent files, the layer toggles that have no command, Status Bar,
Object Overview, the Panels submenu). remove() puts back the exact tree,
labels and check states it found. It never edits a document.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import QObject
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QMenu, QWidget

from ..bindings import Links

if TYPE_CHECKING:
    from ...controllers.schema import Command
    from ..shells.legacy import LegacyShell

INLINE_RECENT = 4                # the original's MRU list in File; the rest go to More recent files
STATUS_BAR_SHORTCUT = "Ctrl+B"   # View > Status Bar; Legacy only, no registry binding uses it
TOOLBAR_SHORTCUT = "Ctrl+T"      # View > Toolbar; Legacy only
RAIL_TOOL_COUNT = 10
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
    "app.quit": "E&xit",
    "tool.texture": "&Texture View",
    "tool.height": "&Height View",
    "tool.environment": "&Scene View",
    "tool.objects": "&Object View",
    "view.toggle_wireframe": "&Wireframe",
    "view.toggle_objects": "&Hide Objects",
    "settings.thumbnails": "Thumbnails...",
    "help.about": "&About TED-Edit",
}
# Shared camera commands the View list shows under the original's names. They
# also sit in View > Camera under TED-Edit's names, so the list holds a proxy
# action (the shared action keeps its label and its one shortcut).
PROXIES = {"camera.overhead": "View &Map Overhead", "camera.game": "&Lock Camera", "camera.home": "&Reset Camera"}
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
LAYER_TOGGLES = (("ranges_visible", "Show Object &Ranges"), ("soft_shadows_visible", "&Soft Shadows"),
                 ("bloom_visible", "&Bloom"))
HEAT_TOGGLES = (("heat_visible", "Heat &Distortions"), ("heat_debug_visible", "Heat De&bug"))
# The Panels submenu's order (§4.2); docks M2 adds join it then.
PANEL_ORDER = ("tool_pane", "tools", "layers", "objects", "properties", "placement", "cinematics", "events", "settings",
               "features", "gameplay", "check", "game_log", "prefabs", "console")
EDIT_EXTRAS = ("passability.reset_slopes", "checkpoints.create", "checkpoints.list", "objects.delete")
TOOLS_EXTRAS = ("map.shift", "map.resize", "map.mirror_half", "map.check", "bounds.toggle", "space.backdrop",
                "generators.erosion", "generators.autopaint", "tool.events")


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
        self._checkable: dict[QAction, tuple[bool, bool]] = {}
        self._separators: list[QAction] = []
        self._recent_actions: list[QAction] = []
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
        for command_id in ADDITIONAL_COMMANDS:
            action: QAction | None = (None if command_id in LOCAL_CINEMATIC_COMMANDS
                                      else window.command_actions.get(command_id))
            if action is None:
                command: Command = window.controllers.registry.command(command_id)[1]
                action = QAction(command.label, self.additional_menu)
                shell.binder.bind_command(action, command_id)
            self.additional_menu.addAction(action)
        self.pages_menu = QMenu("Tool pages", window)
        self.pages_menu.setObjectName("classicPageChooser")
        for action in shell.tool_pane.page_actions.values():
            self.pages_menu.addAction(action)
        self.heat_menu = QMenu("Heat Distortions", window)
        self.heat_menu.setObjectName("classicHeat")
        self.status_bar_action = QAction("&Status Bar", self)
        self.status_bar_action.setObjectName("classicStatusBarAction")
        self.status_bar_action.setShortcut(QKeySequence(STATUS_BAR_SHORTCUT))
        self.status_bar_action.setStatusTip("Show or hide the status bar")
        self.status_bar_action.setCheckable(True)
        self.status_bar_action.toggled.connect(self._status_bar_toggled)
        self.object_overview_action = QAction("Object &Overview", self)
        self.object_overview_action.setObjectName("classicObjectOverview")
        self.object_overview_action.setStatusTip("Show or hide the Objects panel")
        self.object_overview_action.setCheckable(True)
        self.object_overview_action.triggered.connect(self._object_overview_triggered)
        self.layer_actions: dict[str, QAction] = {}
        view = self.window.controllers.view
        for key, label in (*LAYER_TOGGLES, *HEAT_TOGGLES):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setData(key)
            action.setStatusTip(view.setting(key).tooltip or f"Show or hide {view.setting(key).label}")
            action.triggered.connect(self._layer_triggered)
            self.layer_actions[key] = action
        for key, _label in HEAT_TOGGLES:
            self.heat_menu.addAction(self.layer_actions[key])
        self.proxies: dict[str, QAction] = {}
        for command_id, label in PROXIES.items():
            proxy = QAction(self)
            proxy.setData(command_id)
            proxy.setProperty("classicLabel", label)
            proxy.triggered.connect(self._proxy_triggered)
            self.proxies[command_id] = proxy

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

    def _layout(self) -> dict[QMenu, list]:
        """Each rearranged menu's entries in order: a QAction, a QMenu, or None for a separator."""
        from ..object_menu import GROUP_COMMANDS
        window, command = self.window, self._command
        docks = self.shell.docks
        file_menu = [command("file.new_land"), command("file.new_space"), command("file.open"),
                     command("file.save"), command("file.save_as"), command("file.revert"), None,
                     command("map.properties"), None, *self._recent_actions, None,
                     self.more_recent_menu, window.import_menu, window.export_menu, window.lighting_action,
                     None, command("app.quit")]
        edit_menu = [command("edit.undo"), command("edit.redo"), None,
                     command("objects.cut"), command("objects.copy"), command("objects.paste"), None,
                     command("passability.reset"), command("water.convert"), None,
                     *(command(c) for c in EDIT_EXTRAS), window.delete_decal_action,
                     command("objects.duplicate"), command("objects.rotate"), command("objects.replace_type"),
                     command("favourites.pin"), command("favourites.unpin"), window.arrange_menu,
                     command("objects.drop_to_terrain"), command("objects.raise_by"), window.select_by_menu,
                     *(command(c) for c in GROUP_COMMANDS), command("prefabs.save"),
                     window.object_layers_menu, window.scatter_field_menu]
        view_menu = [self.shell.toolbars.toolbar_action, self.status_bar_action, None,
                     command("view.toggle_wireframe"), command("view.toggle_objects"),
                     command("view.toggle_passability"), command("view.toggle_water"), command("view.toggle_fog"),
                     self.proxies["camera.overhead"], self.shell.faction_menu, self.layer_actions["ranges_visible"],
                     None, self.proxies["camera.game"], self.proxies["camera.home"], None,
                     self.layer_actions["soft_shadows_visible"], self.layer_actions["bloom_visible"],
                     self.heat_menu, None,
                     window.camera_menu, command("view.fit"), command("view.map_camera"), window.key_hints_action,
                     window.grid_menu, window.compass_action, window.reference_menu, window.interface_menu,
                     window.theme_menu, self.panels_menu]
        tools_menu = [command("tool.texture"), command("tool.height"), command("tool.environment"),
                      command("tool.objects"), None, command("map.compute_shadows"), None,
                      command("file.export_preview"), command("map.rotate"), None,
                      command("file.test_in_game"), command("file.test_again"), None,
                      self.object_overview_action, None,
                      *(command(c) for c in TOOLS_EXTRAS), window.brush_presets_menu,
                      command("scripting.console"), window.macros_menu]
        panel_toggles = [docks[name].toggleViewAction() for name in PANEL_ORDER if name in docks]
        _arrange_actions(self.panels_menu, [*panel_toggles, self.pages_menu.menuAction(),
                                                   self.additional_menu.menuAction(), self.panel_separator,
                                                   self.shell.reset_layout_action])
        return {window.file_menu: file_menu, window.edit_menu: edit_menu,
                window.view_menu: view_menu, window.tools_menu: tools_menu}

    def _place(self, layout: dict[QMenu, list]) -> None:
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
        # Menu-bar order: File Edit View Tools Settings Help.
        order = [window.file_menu, window.edit_menu, window.view_menu, window.tools_menu,
                 window.settings_menu, window.help_menu]
        placed = [menu.menuAction() for menu in order]
        others = [action for action in self._bar_order if action not in placed]
        _arrange_actions(bar, placed + others)
        for command_id, label in LABELS.items():
            action = self._command(command_id)
            self._labels[action] = action.text()
            action.setText(label)
        for command_id in CHECKED_COMMANDS:
            action = self._command(command_id)
            self._checkable[action] = (action.isCheckable(), action.isChecked())
            action.setCheckable(True)
        window.addAction(self.shell.toolbars.toolbar_action)
        window.addAction(self.status_bar_action)
        self.status_bar_action.setChecked(not window.statusBar().isHidden())
        objects = self.shell.docks.get("objects")
        if objects is not None:
            self._links.connect(objects.toggleViewAction().toggled, self.object_overview_action.setChecked)
            self.object_overview_action.setChecked(objects.toggleViewAction().isChecked())
        view = window.controllers.view
        self._links.connect(view.changed, self._view_changed)
        self._links.connect(view.availability_changed, self._sync_layers)
        self._links.connect(window.file_menu.aboutToShow, self.refresh_recent)
        for command_id in PROXIES:
            self._links.connect(self._command(command_id).changed, self._sync_proxies)
        self._sync_layers()
        self._sync_proxies()
        self.applied = True

    def remove(self) -> None:
        if not self.applied:
            return
        window = self.window
        self._links.release()
        window.removeAction(self.shell.toolbars.toolbar_action)
        window.removeAction(self.status_bar_action)
        # Legacy's own menus leave with their entries: one open across the swap
        # would stay up in Modern, unthemed and no longer reachable.
        for menu in self._own_menus():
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
        self._snapshot, self._labels, self._checkable = {}, {}, {}
        self.applied = False

    def release(self) -> None:
        """The shell retires: remove the layout, then delete its own menus (the window would keep them)."""
        self.remove()
        for menu in self._own_menus():
            menu.deleteLater()

    def _own_menus(self) -> list[QMenu]:
        return [menu for menu in (self.more_recent_menu, self.panels_menu, self.pages_menu, self.additional_menu, self.heat_menu)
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
            action.triggered.connect(window._open_recent)
            self._recent_actions.append(action)
        self.more_recent_menu.clear()
        for path in paths[INLINE_RECENT:]:
            action = self.more_recent_menu.addAction(path)
            action.setStatusTip(f"Open {path}")
            action.setData(path)
            action.triggered.connect(window._open_recent)
        self.more_recent_menu.setEnabled(len(paths) > INLINE_RECENT)
        if rebuild_menu and self.applied:
            self._place(self._layout())

    def _proxy_triggered(self, _checked: bool = False) -> None:
        self._command(self.sender().data()).trigger()
        self._sync_proxies()

    def _sync_proxies(self) -> None:
        """Mirror each shared action's state; the shortcut is shown, not bound
        (after a tab, as QMenu draws shortcut text), so it fires only once."""
        for command_id, proxy in self.proxies.items():
            shared = self._command(command_id)
            keys = shared.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            proxy.setText(proxy.property("classicLabel") + (f"\t{keys}" if keys else ""))
            proxy.setEnabled(shared.isEnabled())
            proxy.setCheckable(shared.isCheckable())
            proxy.setChecked(shared.isChecked())
            proxy.setStatusTip(shared.statusTip())
            proxy.setToolTip(shared.toolTip())

    def _status_bar_toggled(self, checked: bool) -> None:
        self.window.statusBar().setVisible(checked)

    def _object_overview_triggered(self, _checked: bool = False) -> None:
        objects = self.shell.docks.get("objects")
        if objects is not None:
            objects.toggleViewAction().trigger()

    def _layer_triggered(self, checked: bool) -> None:
        action = self.sender()
        if not self.window.controllers.view.set(action.data(), checked):
            self._sync_layers()            # a refusal puts the check back

    def _view_changed(self, _name: str) -> None:
        self._sync_layers()

    def _sync_layers(self, *_args) -> None:
        view = self.window.controllers.view
        for command_id, (key, inverted) in CHECKED_COMMANDS.items():
            action = self._command(command_id)
            action.setChecked(bool(view.get(key)) != inverted)
        for key, action in self.layer_actions.items():
            action.setChecked(bool(view.get(key)))
            applicability = view.applicability(key)
            action.setEnabled(applicability.enabled)
            if applicability.reason:
                action.setToolTip(applicability.reason)
