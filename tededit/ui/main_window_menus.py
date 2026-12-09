# MainWindow's menu bar: building the menus and their command actions, and the menus filled on demand
# (profiles, macros, tactical openings). Does not own the commands themselves (controllers) or their dispatch.

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QMenu
from ..camera_bookmarks import BOOKMARK_SLOTS, Bookmark
from ..controllers.schema import Applicability, Command
from ..controllers.session_controller import RENDERERS
from ..controllers.view import OUTSIDE_DIM_LABEL
from .object_menu import GROUP_COMMANDS, LAYER_MENU, SELECT_BY_MENU
# Names tests patch on main_window are read as main_window.NAME so the patch reaches this code.
# Import main_window first; this module is its mixin.
from . import main_window, renderer_crash_guard

# The QAction property holding the gating reason _show_gate_reason last wrote as a tooltip.
GATE_TOOLTIP_PROPERTY = "gateTooltip"
# Edit > Scatter field (M9 Decision 8).
SCATTER_FIELD_MENU = ("objects.field_apply", "objects.field_cancel", "objects.z_spread_50")
# The Edit menu's Arrange submenu (Phase 8 X3), in order.
ARRANGE_MENU = ("objects.align", "objects.distribute", "objects.arrange_circle", "objects.arrange_grid",
                "objects.snap_headings", "objects.face_point")
# The File menu's Import and Export submenus (Phase 8 X7), in order.
IMPORT_MENU = ("transfer.import_heights", "transfer.import_mask", "height.load_tip", "transfer.import_objects",
               "transfer.import_region")
EXPORT_MENU = ("transfer.export_heights_png", "transfer.export_heights_r16", "transfer.export_selected_objects",
               "transfer.export_all_objects")


class MainWindowMenus:
    """The menu bar half of MainWindow; mixed into MainWindow, never used alone."""

    def _fill_opening_menu(self):
        """View > Camera > Opening camera, rebuilt at every show: one
        checkable action per opening (its key in data), the shown one
        checked; the menu owns them, so clear() deletes the last show's."""
        menu, tactical = self.opening_menu, self.controllers.tactical
        menu.clear()
        openings = tactical.openings()
        if not openings:
            # No map reads as the commands' own reason, not as a map without starts.
            text = "Open a map" if tactical.map_document is None else "No starts on this map"
            action = QAction(text, menu)
            action.setEnabled(False)
            menu.addAction(action)
            return
        shown = tactical.opening()
        for opening in openings:
            action = QAction(opening.label, menu)
            action.setStatusTip(f"Show {opening.start_label}'s opening camera in the tactical preview")
            action.setData(opening.key)
            action.setCheckable(True)
            action.setChecked(opening.key == shown)
            menu.addAction(action)

    def _choose_opening(self, action):
        key = action.data()
        if key is not None:
            self.controllers.tactical.show_opening(key)

    @staticmethod
    def _key_sequence(key):
        """A "std:" key names a platform standard key (the old menus used them); others are literal."""
        if key.startswith("std:"):
            return QKeySequence(getattr(QKeySequence.StandardKey, key[4:]))
        return QKeySequence(key)

    def _command_action(self, menu, command_id):
        _, command = self.controllers.registry.command(command_id)
        action = QAction(command.label, self)
        action.setStatusTip(command.description)     # A21: the status bar's fly-by prompt
        if command.shortcut:
            action.setShortcuts([self._key_sequence(key) for key in command.shortcut])
        action.setData(command_id)
        action.triggered.connect(self._dispatch_command_action)
        if command.scope == "viewport":
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.view_host.shortcut_owner().addAction(action)
        else:
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            self.addAction(action)
            if command.scope == "window":
                action.installEventFilter(self)
        if menu is not None:
            menu.addAction(action)
        self.command_actions[command_id] = action
        return action

    def _dispatch_command_action(self, _checked=False):
        self.command_dispatcher.dispatch(self.sender().data())

    def _sync_command(self, command_id: str) -> None:
        state: Applicability = self.controllers.registry.state(command_id)
        action: QAction = self.command_actions[command_id]
        command: Command = self.controllers.registry.command(command_id)[1]
        viewport_ready: bool = self.view_host.three_d_active() and self.terrain_view is not None and not getattr(self.terrain_view, "rendering_suspended", False)
        action.setEnabled(state.enabled and (command.scope != "viewport" or viewport_ready))
        # Applicability leaves action-owned tooltips intact unless it supplies one.
        if state.tooltip is not None and action.toolTip() != state.tooltip:
            action.setToolTip(state.tooltip)
        self._show_gate_reason(action, "" if state.enabled else state.reason)

    @staticmethod
    def _show_gate_reason(action: QAction, reason: str) -> None:
        """A disabled entry's reason lives in its tooltip, which menus never show:
        the status tips (Modern's status strip, the menu golden) stay as they were."""
        last_gate: str = action.property(GATE_TOOLTIP_PROPERTY) or ""
        current: str = action.toolTip()
        # Qt's unset tooltip equals the stripped text (iconText); anything else
        # that is not our last reason belongs to other code and is left alone.
        if current not in (last_gate, action.iconText()):
            return
        wanted: str = reason or ""
        # QAction emits changed() even for an equal tooltip; swaps refresh every action.
        if current != (wanted or action.iconText()):
            action.setToolTip(wanted)
        action.setProperty(GATE_TOOLTIP_PROPERTY, reason)

    def _action(self, menu, text, slot, shortcuts=None, status_tip=None):
        action = QAction(text, self)
        action.setStatusTip(status_tip or text.replace("&", ""))
        if shortcuts:
            action.setShortcuts(shortcuts if isinstance(shortcuts, list) else [shortcuts])
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def _add_window_menu(self, title: str) -> QMenu:
        # The window owns the menu, not the bar: the Modern shell restyles the
        # bar at every interface swap, and a style sheet on the bar repolishes
        # every child of it (each menu and submenu) inside the swap.
        menu = QMenu(title, self)
        self.menuBar().addMenu(menu)
        return menu

    def _make_menus(self):
        self.command_actions = {}
        file_menu = self._add_window_menu("&File")
        self.file_menu = file_menu
        self.new_land_action = self._command_action(file_menu, "file.new_land")
        self.new_space_action = self._command_action(file_menu, "file.new_space")
        self._command_action(file_menu, "file.open")
        self.recent_menu = file_menu.addMenu("Recent files")
        self._refresh_recent()
        self.save_action = self._command_action(file_menu, "file.save")
        self.save_as_action = self._command_action(file_menu, "file.save_as")
        self.revert_action = self._command_action(file_menu, "file.revert")
        self.map_preview_action = self._command_action(file_menu, "file.export_map_preview")
        self.export_preview_action = self._command_action(file_menu, "file.export_preview")
        # Import and export (Phase 8 X7): File submenus only, no always-visible widget.
        self.import_menu = file_menu.addMenu("Import")
        for command in IMPORT_MENU:
            self._command_action(self.import_menu, command)
        self.export_menu = file_menu.addMenu("Export")
        for command in EXPORT_MENU:
            self._command_action(self.export_menu, command)
        self.test_game_action = self._command_action(file_menu, "file.test_in_game")
        self.test_again_action = self._command_action(file_menu, "file.test_again")
        self.lighting_action = QAction("Recompute lighting on save", self)
        self.lighting_action.setStatusTip("Bake the terrain lighting through the kernel at the next save")
        self.lighting_action.setCheckable(True)
        file_menu.addAction(self.lighting_action)
        session = self.controllers.session_controller
        self.lighting_action.setChecked(session.get("recompute_lighting"))
        self.lighting_action.toggled.connect(self._set_recompute_lighting)
        file_menu.addSeparator()
        self._command_action(file_menu, "app.quit")
        edit_menu = self._add_window_menu("&Edit")
        self.edit_menu = edit_menu
        self.undo_action = self._command_action(edit_menu, "edit.undo")
        self.redo_action = self._command_action(edit_menu, "edit.redo")
        # Phase 8 X8: named session checkpoints.
        self._command_action(edit_menu, "checkpoints.create")
        self._command_action(edit_menu, "checkpoints.list")
        self.delete_action = self._command_action(edit_menu, "objects.delete")
        self.delete_decal_action = self._action(edit_menu, "Delete decal",
            self._delete_decal, "Delete")
        self.cut_action = self._command_action(edit_menu, "objects.cut")
        self.copy_action = self._command_action(edit_menu, "objects.copy")
        self.paste_action = self._command_action(edit_menu, "objects.paste")
        self.duplicate_action = self._command_action(edit_menu, "objects.duplicate")
        self.rotate_action = self._command_action(edit_menu, "objects.rotate")
        # Object editing (Phase 8 X3).
        edit_menu.addSeparator()
        self._command_action(edit_menu, "objects.replace_type")
        # Phase 8 X8: type favourites.
        self._command_action(edit_menu, "favourites.pin")
        self._command_action(edit_menu, "favourites.unpin")
        self.arrange_menu = edit_menu.addMenu("Arrange")
        for command in ARRANGE_MENU:
            self._command_action(self.arrange_menu, command)
        for command in ("objects.drop_to_terrain", "objects.raise_by"):
            self._command_action(edit_menu, command)
        self.select_by_menu = edit_menu.addMenu("Select by")
        for command in SELECT_BY_MENU:
            self._command_action(self.select_by_menu, command)
        # Groups, prefabs and layers (X5).
        edit_menu.addSeparator()
        for command in GROUP_COMMANDS:
            self._command_action(edit_menu, command)
        self._command_action(edit_menu, "prefabs.save")
        self.object_layers_menu = edit_menu.addMenu("Layers")
        for command in LAYER_MENU:
            self._command_action(self.object_layers_menu, command)
        # The Density fill's field commands (M9): hidden commands with menu reach.
        self.scatter_field_menu = edit_menu.addMenu("Scatter field")
        for command in SCATTER_FIELD_MENU:
            self._command_action(self.scatter_field_menu, command)
        tools_menu = self._add_window_menu("&Tools")
        self.tools_menu = tools_menu
        self.agent_bridge_action: QAction = self._command_action(tools_menu, "agent.bridge")
        self.agent_bridge_action.setCheckable(True)
        self._command_action(tools_menu, "agent.setup")
        self.animation_action: QAction = QAction("Animation", self)
        self.animation_action.setObjectName("animation.open")
        self.animation_action.setStatusTip("Browse model animations and edit the shared frame-event file")
        self.animation_action.setToolTip(self.animation_action.statusTip())
        self.animation_action.triggered.connect(self.show_animation_tool)
        tools_menu.addAction(self.animation_action)
        self.shift_map_action = self._command_action(tools_menu, "map.shift")
        self.rotate_map_action = self._command_action(tools_menu, "map.rotate")
        self.resize_map_action = self._command_action(tools_menu, "map.resize")
        self.mirror_half_action = self._command_action(tools_menu, "map.mirror_half")
        self.check_map_action = self._command_action(tools_menu, "map.check")
        self.bounds_handles_action = self._command_action(tools_menu, "bounds.toggle")
        # The backdrop and planet helper (M9 Decision 8), after Drag playable
        # bounds (which stays right after Check map).
        self._command_action(tools_menu, "space.backdrop")
        # Erosion and auto-paint (M10 X10), right after it.
        self._command_action(tools_menu, "generators.erosion")
        self._command_action(tools_menu, "generators.autopaint")
        self.map_properties_action = self._command_action(tools_menu, "map.properties")
        self.compute_shadows_action = self._command_action(tools_menu, "map.compute_shadows")
        self._command_action(tools_menu, "tool.events")
        # Named brush presets (X8): saved and deleted here, applied from each family's Presets group;
        # before the passability and water resets, which stay last.
        self.brush_presets_menu = tools_menu.addMenu("Brush presets")
        self._command_action(self.brush_presets_menu, "presets.save")
        self._command_action(self.brush_presets_menu, "presets.delete")
        # The Python console and the Macros submenu (M12 X12), right after
        # Brush presets: the snippets are listed on aboutToShow, above a
        # separator and Batch run... (created once, always last).
        self._command_action(tools_menu, "scripting.console")
        self.macros_menu = tools_menu.addMenu("Macros")
        self._command_action(self.macros_menu, "scripting.batch")
        self.macros_menu.aboutToShow.connect(self._fill_macros_menu)
        self.reset_slopes_action = self._command_action(tools_menu, "passability.reset_slopes")
        self.reset_passability_action = self._command_action(tools_menu, "passability.reset")
        self.convert_water_action = self._command_action(tools_menu, "water.convert")
        view_menu = self._add_window_menu("&View")
        self.view_menu = view_menu
        from .graphics_quality import GraphicsMenus
        self.graphics_menus = GraphicsMenus(self.controllers.view, self)
        graphics_menu: QMenu = view_menu.addMenu("Graphics quality")
        for menu in self.graphics_menus.menus:
            graphics_menu.addMenu(menu)
        self.original_limits_action = QAction("Original numeric limits", self)
        self.original_limits_action.setObjectName("originalNumericLimits")
        self.original_limits_action.setStatusTip("Use the original editor's numeric bounds and angle wrapping")
        self.original_limits_action.setCheckable(True)
        self.original_limits_action.setChecked(self.controllers.view.get("original_limits"))
        self.original_limits_action.toggled.connect(self._on_original_limits_toggled)
        view_menu.addAction(self.original_limits_action)
        self.key_hints_action = QAction("Key hints", self)
        self.key_hints_action.setStatusTip("Show the key hint strip under the view")
        self.key_hints_action.setCheckable(True)
        self.key_hints_action.setChecked(self.controllers.view.get("key_hints"))
        self.key_hints_action.toggled.connect(self._set_key_hints)
        view_menu.addAction(self.key_hints_action)
        self._command_action(view_menu, "view.fit")
        self.map_camera_action = self._command_action(view_menu, "view.map_camera")
        self.bookmarks_menu: QMenu = view_menu.addMenu("Bookmarks")
        for slot in BOOKMARK_SLOTS:
            slot_menu: QMenu = self.bookmarks_menu.addMenu(str(slot))
            slot_menu.setToolTipsVisible(True)
            for operation, label in (("go", "Go to"), ("save", "Save here"), ("clear", "Clear")):
                action: QAction = self._command_action(slot_menu, f"view.bookmark_{operation}_{slot}")
                action.setText(label)
        self.bookmarks_menu.aboutToShow.connect(self._on_bookmarks_menu_about_to_show)
        camera_menu = view_menu.addMenu("Camera")
        self.camera_menu = camera_menu
        self.camera_mode_actions = {}
        self.camera_mode_group = QActionGroup(self)
        self.camera_mode_group.setExclusive(True)
        for mode, command in (("Perspective", "camera.perspective"), ("Overhead", "camera.overhead"),
                              ("Game camera", "camera.game")):
            action = self._command_action(camera_menu, command)
            action.setCheckable(True)
            self.camera_mode_group.addAction(action)
            self.camera_mode_actions[mode] = action
        self._command_action(camera_menu, "camera.home")
        self._sync_camera_mode("mode")
        # The tactical preview (M11, Decision 9): no shortcut (P8-Q5).
        camera_menu.addSeparator()
        preview = self._command_action(camera_menu, "tactical.preview")
        preview.setCheckable(True)
        preview.triggered.connect(self._sync_tactical)      # after the dispatch: a refusal unchecks it
        self._command_action(camera_menu, "tactical.next_opening")
        self.opening_menu = camera_menu.addMenu("Opening camera")
        self.opening_menu.aboutToShow.connect(self._fill_opening_menu)
        self.opening_menu.triggered.connect(self._choose_opening)
        interface_menu = view_menu.addMenu("Interface")
        self.interface_menu = interface_menu
        self._command_action(interface_menu, "interface.legacy")
        self._command_action(interface_menu, "interface.modern")
        interface_menu.addSeparator()
        self._command_action(interface_menu, "interface.toggle")
        theme_menu = view_menu.addMenu("Theme")           # Decision 14 (D10): a window action, never a swap
        self.theme_menu = theme_menu
        self._command_action(theme_menu, "theme.dark")
        self._command_action(theme_menu, "theme.light")
        # Phase 8 X8: View > Grid (four exclusive modes, Custom grid...) and Compass.
        from ..controllers.view import GRID_MODES
        self.grid_menu = view_menu.addMenu("Grid")
        self.grid_actions = {}
        self.grid_group = QActionGroup(self)
        self.grid_group.setExclusive(True)
        for mode in GRID_MODES:
            action = self._action(self.grid_menu, mode, self._choose_grid)
            action.setData(mode)
            action.setCheckable(True)
            self.grid_group.addAction(action)
            self.grid_actions[mode] = action
        self.grid_menu.addSeparator()
        self._command_action(self.grid_menu, "view.grid_custom")
        self.compass_action = QAction("Compass", self)
        self.compass_action.setCheckable(True)
        self.compass_action.setToolTip(self.controllers.view.setting("compass").tooltip)
        self.compass_action.setStatusTip(self.controllers.view.setting("compass").tooltip)
        self.compass_action.toggled.connect(self._set_compass)
        view_menu.addAction(self.compass_action)
        self.outside_dim_action = QAction(OUTSIDE_DIM_LABEL, self)
        self.outside_dim_action.setObjectName("viewOutsideDim")
        self.outside_dim_action.setCheckable(True)
        self.outside_dim_action.triggered.connect(self._on_outside_dim_action_triggered)
        view_menu.addAction(self.outside_dim_action)
        # Phase 8 X8: View > Reference image.
        self.reference_menu = view_menu.addMenu("Reference image")
        for command in ("reference.load", "reference.place", "reference.fit", "reference.lock", "reference.remove"):
            self._command_action(self.reference_menu, command)
        self.command_actions["reference.lock"].setCheckable(True)
        self._sync_grid_actions()
        view_menu.addSeparator()
        settings_menu = self._add_window_menu("&Settings")
        self.settings_menu = settings_menu
        self._command_action(settings_menu, "hints.reset")
        self._command_action(settings_menu, "settings.thumbnails")
        self._command_action(settings_menu, "thumbnails.retry_failed")
        self._command_action(settings_menu, "thumbnails.rebuild")
        self._command_action(settings_menu, "settings.game_folder")
        self.mod_folder_action = self._command_action(settings_menu, "settings.mod_folder")
        self.clear_mod_folder_action = self._command_action(settings_menu, "settings.clear_mod_folder")
        self._make_profiles_menu(settings_menu)
        renderer_menu = settings_menu.addMenu("3D renderer")
        self.renderer_menu = renderer_menu
        self.renderer_actions = {}
        self.renderer_group = QActionGroup(self)
        self.renderer_group.setExclusive(True)
        selected: str = renderer_crash_guard.saved_renderer(self.settings)
        known_renderers: tuple[str, ...] = tuple(key for key, _label in RENDERERS)
        effective_renderer: str = selected if selected in known_renderers else renderer_crash_guard.DEFAULT_RENDERER
        for key, text in RENDERERS:
            action = self._action(renderer_menu, text,
                                  self._choose_terrain_renderer)
            action.setData(key)
            action.setCheckable(True)
            self.renderer_group.addAction(action)
            action.setChecked(key == effective_renderer)
            self.renderer_actions[key] = action
        self._command_action(settings_menu, "renderer.retry_3d")
        settings_interface = settings_menu.addMenu("Interface")
        settings_interface.addAction(self.command_actions["interface.legacy"])
        settings_interface.addAction(self.command_actions["interface.modern"])
        self.controllers.session_controller.set("renderer", effective_renderer)
        variant = self.settings.value("themeVariant", "dark")
        self.controllers.session_controller.set("theme", variant if variant in ("dark", "light") else "dark")
        self._command_action(settings_menu, "settings.template_index")
        autosave_menu = settings_menu.addMenu("Autosave")
        self.autosave_actions = {}
        self.autosave_group = QActionGroup(self)
        self.autosave_group.setExclusive(True)
        for minutes in main_window.AUTOSAVE_MINUTES:
            action = self._action(autosave_menu, f"Every {minutes} minutes" if minutes else "Off",
                                  self._choose_autosave_minutes)
            action.setData(minutes)
            action.setCheckable(True)
            self.autosave_group.addAction(action)
            self.autosave_actions[minutes] = action
        self._apply_autosave_minutes(self.autosave_minutes())
        help_menu = self._add_window_menu("&Help")
        self.help_menu = help_menu
        self.about_action = self._command_action(help_menu, "help.about")
        self._command_action(help_menu, "help.show_logs")
        self._command_action(None, "brush.smaller")
        self._command_action(None, "brush.larger")
        for command_id, (_, command) in self.controllers.registry.commands():
            if command_id not in self.command_actions and (command.shortcut or command_id.startswith("camera.")):
                self._command_action(None, command_id)

    def _on_bookmarks_menu_about_to_show(self) -> None:
        bookmarks: tuple[Bookmark, ...] = () if self.document is None else self.document.sidecar.bookmarks
        filled_slots: set[int] = {mark.slot for mark in bookmarks}
        slot_action: QAction
        for slot, slot_action in zip(BOOKMARK_SLOTS, self.bookmarks_menu.actions()):
            slot_action.setText(f"{slot} (saved)" if slot in filled_slots else str(slot))

    def _make_profiles_menu(self, settings_menu):
        """Settings > Profiles (X6): one checkable action per profile (an
        exclusive group that sets profiles.active), then the four commands.
        Rebuilt when the library changes."""
        self.profiles_menu = settings_menu.addMenu("Profiles")
        self.profile_group = QActionGroup(self)
        self.profile_group.setExclusive(True)
        self._profile_actions = []
        self._profile_separator = self.profiles_menu.addSeparator()
        for command_id in ("profiles.save_as", "profiles.update", "profiles.rename", "profiles.delete"):
            self._command_action(self.profiles_menu, command_id)
        self._sync_profiles_menu()

    def _sync_profiles_menu(self):
        names = self.controllers.profiles.library.names()
        if tuple(a.data() for a in self._profile_actions) != names:
            for action in self._profile_actions:
                self.profile_group.removeAction(action)
                self.profiles_menu.removeAction(action)
                action.deleteLater()
            self._profile_actions = []
            for name in names:
                action = QAction(name, self)
                action.setData(name)
                action.setCheckable(True)
                action.setStatusTip(f"Switch to the profile {name}")
                action.triggered.connect(self._choose_profile)
                self.profile_group.addAction(action)
                self.profiles_menu.insertAction(self._profile_separator, action)
                self._profile_actions.append(action)
        self._sync_profile_checks("active")

    def _sync_profile_checks(self, name):
        if name != "active":
            return
        active = self.controllers.profiles.get("active")
        for action in self._profile_actions:
            action.setChecked(action.data() == active)

    def _choose_profile(self, _checked=False):
        self.controllers.profiles.set("active", self.sender().data())
        self._sync_profile_checks("active")          # a refused switch unchecks the choice

    def _fill_macros_menu(self):
        """Tools > Macros on aboutToShow: one entry per snippet in the
        library's order (data = the name), "No saved snippets" when there
        are none, the library's read-only reason as a disabled entry, then a
        separator and Batch run... (created once, kept last)."""
        menu = self.macros_menu
        for action in self._macro_actions:
            menu.removeAction(action)
            action.deleteLater()
        self._macro_actions = []
        library = self.controllers.scripting.snippets()
        batch_action = self.command_actions["scripting.batch"]

        def add(text, data=None):
            action = QAction(text.replace("&", "&&"), menu)
            if data is None:
                action.setEnabled(False)
            else:
                action.setData(data)
                action.triggered.connect(self._macro_triggered)
            menu.insertAction(batch_action, action)
            self._macro_actions.append(action)

        names = library.names()
        for name in names:
            add(name, name)
        if library.reason:
            add(library.reason)
        elif not names:
            add("No saved snippets")
        self._macro_actions.append(menu.insertSeparator(batch_action))

    def _macro_triggered(self, _checked=False):
        self.controllers.scripting.run_snippet(self.sender().data())
