"""Document editor, asynchronous game data, and two terrain views."""

import math
from dataclasses import replace
from datetime import datetime
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QSettings, QThreadPool, QTimer, Qt, Slot
from PySide6.QtGui import QAction, QActionGroup, QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QComboBox, QDialog, QFileDialog, QLabel, QMainWindow, QMessageBox, QTabWidget

from .. import brushes, kernel
from ..autosave import AutosaveStore
from ..document import MapDocument, SaveRefused
from ..gamedata import find_game_roots, texture_stems
from ..kernel import error_message
from ..feature_preview import composite_features, decal_image
from ..model import MapModel
from ..preview import export_preview, preview_path, render_preview
from ..templates import TemplateProvider, IN_MAP_NOTICE
from ..raster import (PASSABILITY_NAMES, composite, elevation_ramp, grid_to_world,
                      hillshade, layer_rgba, light_rgba, passability_rgba)
from .background import (Task, index_install, load_slot_images, load_feature_textures,
                         build_object_templates, build_xml_catalogue)
from .docks import LayersDock, ObjectsDock, ToolsDock, PropertiesDock, PlacementDock
from .settings_dock import SettingsDock
from .features_dock import FeaturesDock
from .map_view import MapView
from .preview_dialog import PreviewDialog
from .test_game import TestGameDialog
from .cinematics import CinematicsDock
from .events_dock import EventsDock
from .transform_dialogs import ShiftMapDialog, RotateMapDialog, ResizeMapDialog
from .new_map_dialog import NewMapDialog

AUTOSAVE_MINUTES = (0, 2, 5, 10)
DEFAULT_AUTOSAVE_MINUTES = 10
WINDOW_STATE_VERSION = 1


def create_terrain_view(parent):
    """Use the chosen renderer, with a reported OpenGL fallback if unavailable."""
    from PySide6.QtGui import QGuiApplication
    settings = getattr(parent, "settings", None) or QSettings("tededit", "tededit")
    reason = ""
    if settings.value("terrainRenderer", "OpenGL") == "Direct3D9":
        try:
            from ..d3d.renderer import load_dll
            load_dll()
            if QGuiApplication.platformName().lower() != "windows":
                raise RuntimeError(f"Direct3D 9 requires Qt's windows platform (current: {QGuiApplication.platformName()})")
            from .d3d_view import D3DTerrainView
            return D3DTerrainView(parent)
        except (ImportError, OSError, RuntimeError) as exc:
            reason = f"Using OpenGL (approximate): {exc}"
            if hasattr(parent, "statusBar"):
                parent.statusBar().showMessage(reason)
    try:
        view = _create_opengl_terrain_view(parent)
    except Exception as exc:
        raise RuntimeError(f"{reason}\n{exc}" if reason else str(exc)) from exc
    view.renderer_fallback_reason = reason
    return view


def _create_opengl_terrain_view(parent):
    """Probe before constructing a widget which needs desktop GL."""
    from PySide6.QtGui import QGuiApplication, QOpenGLContext, QSurfaceFormat
    if QGuiApplication.platformName() in ("offscreen", "minimal"):
        raise RuntimeError("The current Qt platform cannot display an OpenGL widget")
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    probe = QOpenGLContext()
    probe.setFormat(fmt)
    if not probe.create() or probe.isOpenGLES():
        raise RuntimeError("A desktop OpenGL 3.3 context could not be created")
    actual = probe.format()
    if (actual.majorVersion(), actual.minorVersion()) < (3, 3):
        raise RuntimeError("OpenGL 3.3 or newer is required")
    from .terrain3d import Terrain3DView
    return Terrain3DView(parent)


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.resize(1100, 750)
        self.setAcceptDrops(True)
        self.settings = QSettings("tededit", "tededit")
        self.document = self.model = None
        self._rasters = {}
        self._elevation_limits = self._pending_window = self._stroke_settings = None
        self._stroke_position = None
        self._stroke_distance = 0.0
        self._height_stale = False
        self.type_names = {}
        self.template_provider = TemplateProvider(None)
        self.object_clipboard = []
        self._selection_order = []
        self._track_selection = (-1, -1)
        self._object_drag_origin = self._object_drag_positions = None
        self.game_data = self._game_root = None
        self._mods = ()
        self.texture_catalog = None
        self._game_generation = self._map_generation = 0
        self._tasks = {}
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._object_asset_cache = None
        self._particle_asset_cache = None
        self._feature_textures_requested = None
        self._feature_composite_serial = 0
        self._feature_composite_signature = None
        self._feature_composite = None
        self._terrain_dirty = True
        self.terrain_view = None
        self._terrain_failure_message = ""
        self._terrain_failure_timer = QTimer(self)
        self._terrain_failure_timer.setSingleShot(True)
        self._terrain_failure_timer.timeout.connect(lambda: self._terrain_failed(self._terrain_failure_message))
        self.tabs = QTabWidget(self)
        self.view = MapView(self)
        self.tabs.addTab(self.view, "2D Map")
        self.tabs.addTab(QLabel("Select this tab to load the 3D terrain view."), "3D View")
        self.setCentralWidget(self.tabs)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.layers_dock = LayersDock(self)
        self.objects_dock = ObjectsDock(self)
        self.tools_dock = ToolsDock(self)
        self.tools_dock.height_map.message.connect(self.statusBar().showMessage)
        self.properties_dock = PropertiesDock(self)
        self.placement_dock = PlacementDock(self)
        self.cinematics_dock = CinematicsDock(self, self.settings)
        self.cinematics_dock.changed.connect(self._update_cinematic)
        self.cinematics_dock.frame_changed.connect(self._update_cinematic)
        self.events_dock = EventsDock(self, self.settings)
        self.events_dock.changed.connect(self._update_replay)
        self.events_dock.frame_changed.connect(self._update_replay)
        self.settings_dock = SettingsDock(self)
        self.features_dock = FeaturesDock(self)
        for area, dock in ((Qt.DockWidgetArea.LeftDockWidgetArea, self.layers_dock),
                           (Qt.DockWidgetArea.LeftDockWidgetArea, self.tools_dock),
                           (Qt.DockWidgetArea.RightDockWidgetArea, self.objects_dock),
                           (Qt.DockWidgetArea.RightDockWidgetArea, self.properties_dock),
                           (Qt.DockWidgetArea.LeftDockWidgetArea, self.placement_dock),
                           (Qt.DockWidgetArea.BottomDockWidgetArea, self.cinematics_dock),
                           (Qt.DockWidgetArea.BottomDockWidgetArea, self.events_dock),
                           (Qt.DockWidgetArea.RightDockWidgetArea, self.settings_dock),
                           (Qt.DockWidgetArea.RightDockWidgetArea, self.features_dock)):
            self.addDockWidget(area, dock)
        self.tabifyDockWidget(self.cinematics_dock, self.events_dock)
        self.layers_dock.changed.connect(self.update_layers)
        self.features_dock.selected.connect(self._feature_dock_selected)
        self.view.feature_selected.connect(self.features_dock.select)
        self.features_dock.requested.connect(self._feature_command)
        self.view.decal_place_requested.connect(self._place_decal)
        self.view.decal_move_requested.connect(self._move_decal)
        self.cancel_track_shortcut = QShortcut(QKeySequence("Escape"), self)
        self.cancel_track_shortcut.setEnabled(False)
        self.cancel_track_shortcut.activated.connect(self.view.clear_track_placement)
        self.view.track_placement_changed.connect(self._track_placement_changed)
        self.features_dock.zone_mode_changed.connect(self._zone_mode_changed)
        self.view.zone_cells_requested.connect(self._zone_cells)
        self.view.zone_connect_requested.connect(self._zone_connect)
        self.view.zone_centre_requested.connect(self._zone_centre)
        self.features_dock.controls["zones"]["brush"].currentTextChanged.connect(self._zone_brush_changed)
        self.features_dock.controls["zones"]["cell_radius"].valueChanged.connect(self._zone_brush_changed)
        self.tools_dock.changed.connect(self._tool_changed)
        self.objects_dock.selection_changed.connect(self._dock_selection)
        self.view.selection_changed.connect(self._set_selection)
        self.view.cursor_moved.connect(self.update_readout)
        self.view.stroke_started.connect(self._begin_stroke)
        self.view.stroke_moved.connect(self._move_stroke)
        self.view.stroke_finished.connect(self._end_stroke)
        self.view.object_drag_started.connect(self._begin_object_drag)
        self.view.object_drag_moved.connect(self._move_object_drag)
        self.view.object_drag_finished.connect(self._end_stroke)
        self.view.place_requested.connect(self._place_object)
        self.view.placement_preview_requested.connect(self._preview_placement)
        self.view.placement_gesture_requested.connect(self._place_gesture)
        self.view.rotation_requested.connect(self.rotate_selected)
        self.properties_dock.move_requested.connect(self._property_move)
        self.properties_dock.heading_requested.connect(self._property_rotate)
        self.placement_dock.changed.connect(self._update_object_actions)
        self.progress = QLabel()
        self.statusBar().addPermanentWidget(self.progress)
        self.autosave = AutosaveStore()
        self._autosave_revision = 0
        self._autosaved_revision = None
        self._autosave_task = None
        self._autosave_running = set()
        self._autosave_serial = 0
        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self.autosave_now)
        self._make_menus()
        self._load_template_setting()
        self._restore_layout()
        self.statusBar().showMessage("Open a .ted map")
        self._update_actions()
        self._find_game()

    def _action(self, menu, text, slot, shortcuts=None):
        action = QAction(text, self)
        if shortcuts:
            action.setShortcuts(shortcuts if isinstance(shortcuts, list) else [shortcuts])
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def _make_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        self.new_land_action = self._action(file_menu, "New &Land...", self.new_land, "Ctrl+L")
        self.new_space_action = self._action(file_menu, "New &Space...", self.new_space, "Ctrl+P")
        self._action(file_menu, "&Open…", self.choose_map, QKeySequence.StandardKey.Open)
        self.recent_menu = file_menu.addMenu("Recent files")
        self._refresh_recent()
        self.save_action = self._action(file_menu, "&Save", self.save_map, "Ctrl+S")
        self.save_as_action = self._action(file_menu, "Save &As…", self.save_as, "Ctrl+Shift+S")
        self.revert_action = self._action(file_menu, "&Revert", self.revert_map, "Ctrl+R")
        self.export_preview_action = self._action(file_menu, "Export lobby preview…", self.export_lobby_preview)
        self.test_game_action = self._action(file_menu, "Test in game…", self.test_in_game, "Ctrl+G")
        self.lighting_action = QAction("Recompute lighting on save", self)
        self.lighting_action.setCheckable(True)
        file_menu.addAction(self.lighting_action)
        self.lighting_action.toggled.connect(self.tools_dock.recompute_lighting.setChecked)
        self.tools_dock.recompute_lighting.toggled.connect(self.lighting_action.setChecked)
        file_menu.addSeparator()
        self._action(file_menu, "&Quit", self.close, QKeySequence.StandardKey.Quit)
        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = self._action(edit_menu, "Undo", self.undo, "Ctrl+Z")
        self.redo_action = self._action(edit_menu, "Redo", self.redo, ["Ctrl+Y", "Ctrl+Shift+Z"])
        self.delete_action = self._action(edit_menu, "Delete objects", self.delete_selected, "Delete")
        self.delete_decal_action = self._action(edit_menu, "Delete decal",
            lambda: self._feature_command("decals", "delete"), "Delete")
        self.cut_action = self._action(edit_menu, "Cut objects", self.cut_selected, "Ctrl+X")
        self.copy_action = self._action(edit_menu, "Copy objects", self.copy_selected, "Ctrl+C")
        self.paste_action = self._action(edit_menu, "Paste objects", self.paste_selected, "Ctrl+V")
        self.duplicate_action = self._action(edit_menu, "Duplicate objects", self.duplicate_selected, "Ctrl+D")
        self.rotate_action = self._action(edit_menu, "Rotate heading +15°", lambda: self.rotate_selected(15.), "R")
        tools_menu = self.menuBar().addMenu("&Tools")
        self.shift_map_action = self._action(tools_menu, "Shift Map...", self.shift_map)
        self.rotate_map_action = self._action(tools_menu, "Rotate Map...", self.rotate_map)
        self.resize_map_action = self._action(tools_menu, "Resize Map...", self.resize_map)
        self.reset_passability_action = self._action(tools_menu, "Reset Passability", self.reset_passability)
        self.convert_water_action = self._action(tools_menu, "Convert Water", self.convert_water)
        view_menu = self.menuBar().addMenu("&View")
        self._action(view_menu, "&Fit", self.view.fit, "F")
        self.map_camera_action = self._action(view_menu, "Map camera", self._reset_map_camera)
        for dock in (self.layers_dock, self.objects_dock, self.tools_dock, self.properties_dock, self.placement_dock,
                     self.cinematics_dock, self.events_dock, self.settings_dock, self.features_dock):
            view_menu.addAction(dock.toggleViewAction())
        settings_menu = self.menuBar().addMenu("&Settings")
        self._action(settings_menu, "Game folder…", self.choose_game_folder)
        self.mod_folder_action = self._action(settings_menu, "Choose mod folder…", self.choose_mod_folder)
        self.clear_mod_folder_action = self._action(settings_menu, "Clear mod folder", self.clear_mod_folder)
        renderer_menu = settings_menu.addMenu("3D renderer")
        self.renderer_actions = {}
        self.renderer_group = QActionGroup(self)
        self.renderer_group.setExclusive(True)
        selected = self.settings.value("terrainRenderer", "OpenGL")
        for key, text in (("OpenGL", "OpenGL (approximate)"),
                          ("Direct3D9", "Direct3D 9 (game shaders, experimental)")):
            action = self._action(renderer_menu, text,
                                  lambda _checked=False, choice=key: self.set_terrain_renderer(choice))
            action.setCheckable(True)
            self.renderer_group.addAction(action)
            action.setChecked(key == selected or key == "OpenGL" and selected not in ("OpenGL", "Direct3D9"))
            self.renderer_actions[key] = action
        self._action(settings_menu, "Template index…", self.choose_template_index)
        autosave_menu = settings_menu.addMenu("Autosave")
        self.autosave_actions = {}
        self.autosave_group = QActionGroup(self)
        self.autosave_group.setExclusive(True)
        for minutes in AUTOSAVE_MINUTES:
            action = self._action(autosave_menu, f"Every {minutes} minutes" if minutes else "Off",
                                  lambda _checked=False, m=minutes: self.set_autosave_minutes(m))
            action.setCheckable(True)
            self.autosave_group.addAction(action)
            self.autosave_actions[minutes] = action
        self._apply_autosave_minutes(self.autosave_minutes())
        help_menu = self.menuBar().addMenu("&Help")
        self.about_action = self._action(help_menu, "&About", self.show_about)
        for text, key, factor in (("Smaller brush", "[", 1 / 1.25), ("Larger brush", "]", 1.25)):
            action = QAction(text, self)
            action.setShortcut(key)
            action.triggered.connect(lambda _checked=False, f=factor:
                                     self.tools_dock.radius.setValue(self.tools_dock.radius.value() * f))
            self.addAction(action)

    def show_about(self):
        try:
            app_version = version("tededit")
        except PackageNotFoundError:
            from .. import __version__
            app_version = __version__
        if getattr(sys, "frozen", False):
            try:
                kernel_version = (Path(sys._MEIPASS) / "kernel" / "KERNEL_VERSION").read_text(
                    encoding="utf-8").strip() or "unknown"
            except (OSError, AttributeError):
                kernel_version = "unknown"
            detail = f"Bundled kernel version: {kernel_version}"
        else:
            try:
                detail = f"Kernel path: {kernel.locate_kernel()}"
            except kernel.KernelNotFound as exc:
                detail = str(exc)
        QMessageBox.about(self, "About TED-Edit", f"TED-Edit {app_version}\n\n{detail}")

    def new_land(self, _checked=False):
        return self.new_map("land")

    def new_space(self, _checked=False):
        return self.new_map("space")

    def new_map(self, kind):
        dialog = NewMapDialog(kind, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            document = MapDocument.new(kind, **dialog.options())
        except Exception as exc:
            self.statusBar().showMessage(error_message(exc))
            return False
        self._end_stroke()
        if not self._confirm_unsaved():
            return False
        self.show_document(document)
        message = "New map is unlit."
        if kind == "land":
            message += " Enable Recompute lighting on save to compute terrain shadows."
        self.statusBar().showMessage(message)
        return True

    def choose_map(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open map", "", "TED maps (*.ted *.TED)")
        if path:
            self.open_map(path)

    def open_map(self, path):
        self._end_stroke()
        if not self._confirm_unsaved():
            return False
        try:
            document = MapDocument.open(path)
        except Exception as exc:
            QMessageBox.critical(self, "Map load failed", error_message(exc))
            return False
        self.show_document(document)
        self._remember(path)
        if self.model.errors:
            details = "; ".join(f"{layer}: {message}" for layer, message in self.model.errors.items())
            self.statusBar().showMessage(f"{self.layers_dock.notice.text()} Some layers are unavailable. {details}")
        return True

    def revert_map(self, *_):
        """Reload the current map from disk, discarding edits and Undo history."""
        doc = self.document
        if doc is None or doc.path is None:
            return False
        self._end_stroke()
        if doc.dirty and QMessageBox.question(
                self, "Revert map", "Discard all unsaved changes and reload the map from disk?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return False
        try:
            document = MapDocument.open(doc.path)
        except Exception as exc:
            QMessageBox.critical(self, "Map load failed", error_message(exc))
            return False
        self.show_document(document)
        self.statusBar().showMessage("Reverted to the saved map")
        return True

    def _detach_document(self):
        self._selection_order = []
        self._track_selection = (-1, -1)
        self.view.clear_track_placement()
        self.settings_dock.configure(None)
        self.features_dock.configure(None)
        self.features_dock.clear_zone_mode()
        if self.document is not None and self._document_changed in self.document.callbacks:
            self.document.callbacks.remove(self._document_changed)
        self.document = None

    def show_document(self, document):
        self._detach_document()
        # The previous map was saved, unchanged or discarded on the way here.
        self._clear_autosave()
        self.document = document
        self.settings_dock.configure(document)
        document.callbacks.append(self._document_changed)
        self._show_snapshot(document.to_model())
        self._height_stale = document.lighting_stale
        self.tools_dock.recompute_lighting.setChecked(document.lighting_stale)
        self.tools_dock.configure(document, kernel.known_passability_codes())
        self.template_provider.document = document
        document.texture_catalog = self.texture_catalog
        document.obstacle_footprint = self._obstacle_footprint
        document.shield_occupation = self._shield_occupation
        document.occupancy = self._occupancy
        self._refresh_templates()
        if not document.editable and document.heights is not None:
            self.layers_dock.notice.setText("This is not a land map; editing is read-only.")
        self._update_actions()

    def show_model(self, model: MapModel):
        """Keep the viewer snapshot entry point for read-only callers and tests."""
        self._detach_document()
        self._show_snapshot(model)
        self.tools_dock.configure(None, {})
        self.template_provider.document = None
        self._refresh_templates()
        self._update_actions()

    def _show_snapshot(self, model):
        self.model = model
        self._map_generation += 1
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._feature_textures_requested = None
        self._rasters = {}
        self._render_rasters()
        self._clear_terrain_features()
        self.view.set_feature_textures(None, {})
        self.view.show_model(model)
        self.features_dock.configure(model, editable_land=self.document is not None and self.document.editable)
        self._refresh_track_textures()
        self.features_dock.clear_zone_mode()
        self.view.set_type_names(self.type_names)
        self.layers_dock.configure(model)
        self.objects_dock.configure(model)
        self._terrain_dirty = True
        if self.terrain_view is not None:
            self.terrain_view.set_textures({})
        self.update_layers()
        self.view.fit()
        self.setWindowTitle(f"{model.path.name} — TED-Edit")
        self.statusBar().showMessage(self.layers_dock.notice.text() or f"{model.width} × {model.height} vertices")
        self._request_feature_textures()

    @staticmethod
    def _expand(window, halo, shape):
        rows, columns = window
        return (slice(max(0, rows.start - halo), min(shape[0], rows.stop + halo)),
                slice(max(0, columns.start - halo), min(shape[1], columns.stop + halo)))

    def _render_rasters(self, window=None, plane=None):
        """Return the composite's affected window, or None for full refresh."""
        model = self.model
        affected = window
        if model.heights is not None and plane in (None, "heights"):
            limits = (float(model.heights.min()), float(model.heights.max()))
            output = ((slice(0, model.height), slice(0, model.width)) if window is None
                      else self._expand(window, 1, model.heights.shape))
            source = self._expand(output, 1, model.heights.shape)
            shade = hillshade(model.heights[source])
            r, c = output
            sr, sc = source
            shade = shade[r.start-sr.start:r.stop-sr.start, c.start-sc.start:c.stop-sc.start]
            if "height" not in self._rasters:
                self._rasters["height"] = np.empty(model.heights.shape + (4,), np.uint8)
            self._rasters["height"][output] = light_rgba(np.rint(shade * 255).astype(np.uint8))
            # New extrema change normalization everywhere; other rasters keep
            # their local window. Otherwise colour only the gradient halo.
            if limits != self._elevation_limits or window is None:
                colour = elevation_ramp(model.heights, limits=limits)
                full_shade = hillshade(model.heights) if window is not None else shade
                colour[..., :3] = np.rint(colour[..., :3] * full_shade[..., None]).astype(np.uint8)
                self._rasters["elevation"] = colour
                if self.layers_dock.elevation.isChecked():
                    affected = None
            else:
                colour = elevation_ramp(model.heights[output], limits=limits)
                colour[..., :3] = np.rint(colour[..., :3] * shade[..., None]).astype(np.uint8)
                self._rasters["elevation"][output] = colour
            self._elevation_limits = limits
            if affected is not None:
                affected = output
        for key, name, values, render in (("light", "light", model.light, light_rgba),
                                         ("texture", "layers", model.layers, layer_rgba),
                                         ("passability", "passability", model.passability, passability_rgba)):
            if values is not None and plane in (None, name):
                if window is None or key not in self._rasters:
                    self._rasters[key] = render(values)
                else:
                    self._rasters[key][window] = render(values[window])
        return affected

    def update_layers(self, window=None):
        if self.model is None:
            return
        planes = []
        for key in ("height", "light", "texture", "passability"):
            visible, opacity = self.layers_dock.state(key)
            raster_key = "elevation" if key == "height" and self.layers_dock.elevation.isChecked() else key
            if visible and raster_key in self._rasters:
                raster = self._rasters[raster_key]
                planes.append((raster if window is None else raster[window], opacity))
        shape = (self.model.height, self.model.width)
        if window is not None:
            shape = (window[0].stop-window[0].start, window[1].stop-window[1].start)
        rgba = composite(planes) if planes else np.zeros(shape + (4,), np.uint8)
        self.view.set_raster(rgba, window)
        self.view.set_objects_visible(*self.layers_dock.state("objects"))
        for family in self.view.feature_items:
            self.view.set_features_visible(family, *self.layers_dock.state(family))
        self._rebuild_terrain_features()
        if self.tabs.currentIndex() == 1:
            self._sync_terrain()

    def _document_changed(self, document):
        if document is not self.document:
            return
        self._autosave_revision += 1
        self.tools_dock.height_map.refresh()
        if (self.model.width, self.model.height) != (document.width, document.height):
            # Recreate dimension-dependent rasters, scene bounds, feature grids
            # and the 3D mesh rather than updating the old sample windows.
            self._show_snapshot(document.to_model())
            self._set_selection(document.selection)
            if document.lighting_stale and not self._height_stale:
                self.tools_dock.recompute_lighting.setChecked(True)
            self._height_stale = document.lighting_stale
            self._update_actions()
            return
        previous_objects = self.model.objects
        previous_features = (self.model.decals, self.model.tracks, self.model.zones)
        self.model = document.to_model()
        if previous_features != (self.model.decals, self.model.tracks, self.model.zones):
            self.view.sync_features(self.model)
            self._request_feature_textures()
            self.features_dock.configure(self.model, editable_land=document.editable)
            if self.tools_dock.tool == "AI Zones":
                self.view.select_feature("zones", self.features_dock.selectors["zones"].currentIndex(), center=False)
        if previous_objects != self.model.objects:
            self.view.sync_objects(self.model, document.selection)
            self.view.set_type_names(self.type_names)
            self.objects_dock.configure(self.model)
            self._set_selection(document.selection)
            self._refresh_templates()
        window, plane = self._pending_window or (None, None)
        if plane in (None, "layers"):
            self.layers_dock.configure(self.model)
        affected = self._render_rasters(window, plane)
        self._terrain_dirty = True
        self.update_layers(affected)
        if document.lighting_stale and not self._height_stale:
            self.tools_dock.recompute_lighting.setChecked(True)
        self._height_stale = document.lighting_stale
        self._update_actions()

    def _tool_changed(self):
        self.view._placement_drag = None
        self.view.clear_placement_preview()
        from ..features import TOOLS
        self.view.set_brush(self.tools_dock.brush() if self.document is not None
                            and self.document.editable and self.tools_dock.tool not in ("Select", "Place", *TOOLS) else None)
        self.view.clear_track_placement()
        self.view.object_tool = self.tools_dock.tool
        self.view.decal_placement = False
        self._sync_terrain_tool()
        if self.tools_dock.tool != "AI Zones":
            self.features_dock.clear_zone_mode()
            self.view._zone_drag = None
        if self.tools_dock.tool in TOOLS:
            self.features_dock.tabs.setCurrentIndex(tuple(TOOLS).index(self.tools_dock.tool))
            self.features_dock.show()
            self.features_dock.raise_()
            if self.tools_dock.tool == "AI Zones":
                self.view.select_feature("zones", self.features_dock.selectors["zones"].currentIndex(), center=False)
        self._update_object_actions()

    def _begin_stroke(self, gx, gy):
        if self.document is None or not self.document.editable:
            return
        tool = self.tools_dock.tool
        self._stroke_settings = (tool, self.tools_dock.brush(), self.tools_dock.target.value(),
                                 self.tools_dock.seed.value(), self.tools_dock.texture.currentData(),
                                 self.tools_dock.passability.currentData())
        self.document.begin_stroke(tool)
        self._update_actions()
        self._stroke_position = np.array(grid_to_world(gx, gy), dtype=float)
        self._stroke_distance = 0
        self._stroke_step(self._stroke_position)
        self._update_actions()

    def _stroke_step(self, centre):
        tool, brush, target, seed, slot, code = self._stroke_settings
        plane = "layers" if tool == "Paint texture" else "passability" if tool == "Paint passability" else "heights"
        rows, columns, _ = brushes.weights(brush, centre, self.document.width, self.document.height)
        operations = {"Raise": brushes.raise_height, "Lower": brushes.lower_height,
                      "Smooth": brushes.smooth, "Flatten": brushes.flatten,
                      "Set height": brushes.set_height, "Noise": brushes.noise,
                      "Paint texture": brushes.paint_texture_slot, "Paint passability": brushes.paint_passability}
        kwargs = {"Set height": {"target": target}, "Noise": {"seed": seed},
                  "Paint texture": {"slot": slot}, "Paint passability": {"code": code}}.get(tool, {})
        self._pending_window = ((rows, columns), plane)
        try:
            operations[tool](self.document, brush, centre, **kwargs)
        except Exception as exc:
            self._end_stroke()
            QMessageBox.critical(self, "Brush refused", error_message(exc))
        finally:
            self._pending_window = None

    def _move_stroke(self, gx, gy):
        if self._stroke_settings is None:
            return
        end = np.array(grid_to_world(gx, gy), dtype=float)
        start = self._stroke_position.copy()
        delta = end - start
        length = float(np.linalg.norm(delta))
        spacing = self._stroke_settings[1].radius / 4
        travel = spacing - self._stroke_distance
        while length > 0 and travel <= length:
            self._stroke_step(start + delta * (travel / length))
            if self._stroke_settings is None:
                return
            travel += spacing
        self._stroke_distance = (self._stroke_distance + length) % spacing
        self._stroke_position = end

    def _end_stroke(self):
        if self.document is not None and self.document.history.stroke is not None:
            self.document.end_stroke()
        self._stroke_settings = None
        self.view._drawing = False
        self.view._zone_drag = None
        self.view._object_drag = False
        self._object_drag_origin = self._object_drag_positions = None
        if hasattr(self, "undo_action"):
            self._update_actions()

    def undo(self):
        self._end_stroke()
        if self.document is not None:
            self.document.undo()

    def redo(self):
        self._end_stroke()
        if self.document is not None:
            self.document.redo()

    def _update_actions(self):
        doc = self.document
        self.tools_dock.height_map.set_available()
        dirty = doc is not None and doc.dirty
        path = doc.path if doc is not None else self.model.path if self.model else None
        name = path.name if path else "Untitled" if doc is not None else None
        self.setWindowTitle(f"{name}{' *' if dirty else ''} — TED-Edit" if name else "TED-Edit")
        can_save = doc is not None and (doc.editable or getattr(doc, "objects_editable", False))
        self.save_action.setEnabled(can_save)
        self.save_as_action.setEnabled(can_save)
        self.test_game_action.setEnabled(can_save or (doc is not None and not doc.dirty and doc.path is not None))
        self.revert_action.setEnabled(doc is not None and doc.path is not None)
        self.lighting_action.setEnabled(doc is not None and doc.editable)
        for action in (self.shift_map_action, self.rotate_map_action, self.resize_map_action):
            action.setEnabled(doc is not None and doc.editable and doc.kind == "land")
        for action in (self.reset_passability_action, self.convert_water_action):
            action.setEnabled(doc is not None and doc.editable and doc.kind == "land"
                              and doc.history.stroke is None)
        self.export_preview_action.setEnabled(self.model is not None and self.model.heights is not None
                                             and (doc is None or doc.path is not None))
        for action, available, label, verb in (
                (self.undo_action, doc is not None and doc.can_undo, doc.history.undo_label if doc else None, "Undo"),
                (self.redo_action, doc is not None and doc.can_redo, doc.history.redo_label if doc else None, "Redo")):
            action.setEnabled(available)
            action.setText(f"{verb} {label}" if label else verb)
        self._update_object_actions()

    def reset_passability(self, _checked=False):
        self._passability_command("reset_passability", "Reset Passability", confirm=True)

    def convert_water(self, _checked=False):
        self._passability_command("convert_water", "Convert Water")

    def _passability_command(self, kind, label, *, confirm=False):
        doc = self.document
        if (doc is None or not doc.editable or doc.kind != "land"
                or doc.history.stroke is not None):
            return
        if confirm and QMessageBox.question(
                self, label, "Replace every passability code, including painted codes? This can be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        before = doc.passability.copy()
        try:
            self._pending_window = (None, "passability")
            getattr(doc, kind)()
            count = int(np.count_nonzero(before != doc.passability))
            self.statusBar().showMessage(f"{label}: {count} cells changed")
        except Exception as exc:
            self.statusBar().showMessage(error_message(exc))
        finally:
            self._pending_window = None

    def shift_map(self, _checked=False):
        doc = self.document
        if doc is None or not self.shift_map_action.isEnabled():
            return
        dialog = ShiftMapDialog(doc.width, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            changed = doc.shift_map(dialog.dx.value(), dialog.dy.value(),
                                   move_tracks=dialog.move_tracks.isChecked(),
                                   move_decals=dialog.move_decals.isChecked())
            self.statusBar().showMessage("Map shifted" if changed else "Map unchanged")
        except Exception as exc:
            self.statusBar().showMessage(error_message(exc))

    def resize_map(self, _checked=False):
        doc = self.document
        if doc is None or not self.resize_map_action.isEnabled():
            return
        dialog = ResizeMapDialog(doc.width, doc.height, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            changed = doc.resize_map(dialog.width_patches.value(), dialog.height_patches.value())
            self.statusBar().showMessage("Map resized" if changed else "Map unchanged")
        except Exception as exc:
            self.statusBar().showMessage(error_message(exc))

    def rotate_map(self, _checked=False):
        doc = self.document
        if doc is None or not self.rotate_map_action.isEnabled():
            return
        dialog = RotateMapDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            deleted = doc.rotate_map(dialog.angle.value())
            noun = "object" if len(deleted) == 1 else "objects"
            self.statusBar().showMessage(f"Map rotated; {len(deleted)} {noun} deleted")
        except Exception as exc:
            self.statusBar().showMessage(error_message(exc))

    def _set_selection(self, ids):
        if self.model is None:
            return
        incoming = list(ids)
        ids = set(incoming) & {obj.objectid for obj in self.model.objects}
        self._selection_order = [oid for oid in self._selection_order if oid in ids]
        self._selection_order.extend(oid for oid in incoming
                                     if oid in ids and oid not in self._selection_order)
        if self.document is not None:
            self.document.selection = ids
        rows = [i for i, obj in enumerate(self.model.objects) if obj.objectid in ids]
        self.view.select_objects(rows)
        self.objects_dock.select_rows(rows)
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_selection"):
            self.terrain_view.set_selection(self._selection_order)
        self._update_object_actions()

    def _dock_selection(self, rows):
        if self.model is not None:
            self._set_selection([self.model.objects[row].objectid for row in rows])
            if len(rows) == 1:
                self.view.centerOn(self.view.markers[rows[0]].pos())

    def _feature_dock_selected(self, family, index, point=-1):
        from ..features import TOOLS
        self._set_selection(())
        tool = next(name for name, value in TOOLS.items() if value == family)
        if self.tools_dock.buttons[tool].isEnabled() and self.tools_dock.tool != tool:
            self.tools_dock.set_tool(tool)
        self.view.select_feature(family, index, point)
        self.view.decal_placement = False
        if family == "tracks":
            self._track_selection = (index, point)
            if self.terrain_view is not None and hasattr(self.terrain_view, "set_track_selection"):
                self.terrain_view.set_track_selection(index, point)

    def _sync_terrain_tool(self):
        """The 3D view's tool, brush, selection and track selection (pass48)."""
        view = self.terrain_view
        if view is None or not hasattr(view, "set_tool"):
            return
        from ..features import TOOLS
        tool = self.tools_dock.tool
        editable = self.document is not None and self.document.editable
        view.set_tool(tool)
        view.set_brush(self.tools_dock.brush() if editable and tool not in ("Select", "Place", *TOOLS) else None)
        view.set_selection(self._selection_order)
        view.set_track_selection(*self._track_selection)
        self._push_obstacles()

    def _push_obstacles(self):
        """Occupied cells show as obstacles in the 3D overlay (pass48). Types
        whose footprint is not cached yet resolve on a worker (they read
        game XML and models); the cells are pushed again when they arrive."""
        view = self.terrain_view
        if view is None or not hasattr(view, "set_obstacles"):
            return
        document = self.document
        if document is None or document.kind != "land" or not view.terrain_overlay_active:
            view.set_obstacles(())
            return
        missing = self._uncached_footprints({obj.type_crc for obj in document.objects})
        if missing:
            self._resolve_footprints(missing)
        self._footprints_cached_only = True
        try:
            # The runtime occupancy (pass52); types still resolving occupy nothing yet.
            view.set_obstacles(document.occupied_cells(), document.shield_cells())
        finally:
            self._footprints_cached_only = False

    def _footprint_key(self, type_crc):
        return id(self.game_data), id(self.template_provider.xml), type_crc

    def _uncached_footprints(self, types):
        if self.game_data is None or self.template_provider.xml is None:
            return ()
        # The runtime occupancy arrives only from the worker (the 2D
        # footprint may already be cached by a synchronous placement lookup).
        cache = getattr(self, "_occupancies", {})
        return tuple(sorted(t for t in types if self._footprint_key(t) not in cache))

    def _resolve_footprints(self, types):
        from ..gamedata import GameData
        from ..placement_tools import obstacle_footprint, occupancy
        catalogue, root, mods = self.template_provider.xml, getattr(self.game_data, "root", None), self._mods
        if root is None:
            return
        key = ("footprints", self._game_generation, id(self.game_data), id(catalogue), types)
        if key in self._tasks:
            return
        crc = kernel.import_kernel_module("crc").eaw_crc32

        def resolve():
            # Its own GameData: the window's is used on the GUI thread. Each
            # type's 2D footprint and its runtime occupancy (models parsed).
            data = GameData(root, mods=list(mods)) if mods else GameData(root)
            names = {crc(name): name for name in catalogue.definitions}
            return {t: (obstacle_footprint(data, catalogue, names, t), occupancy(data, catalogue, names, t))
                    for t in types}
        self._start_task(key, resolve)

    def _terrain_objects_picked(self, ids, additive):
        """A click in the 3D view with the Select tool (Ctrl toggles)."""
        if self.model is None:
            return
        if additive:
            current = list(self._selection_order)
            for oid in ids:
                if oid in current:
                    current.remove(oid)
                else:
                    current.append(oid)
            ids = current
        self._set_selection(ids)

    def _terrain_feature_picked(self, family, index, point):
        self.features_dock.select(family, index, point)
        self._feature_dock_selected(family, index, point)

    def _connect_terrain_view(self, view):
        """Route the D3D view's editing input to the same handlers as the 2D view."""
        for signal, slot in (("stroke_started", self._begin_stroke), ("stroke_moved", self._move_stroke),
                             ("stroke_finished", self._end_stroke), ("objects_picked", self._terrain_objects_picked),
                             ("feature_picked", self._terrain_feature_picked), ("cursor_moved", self.update_readout)):
            if hasattr(view, signal):
                getattr(view, signal).connect(slot)

    def _run_feature(self, command):
        try:
            return command()
        except Exception as exc:
            self.statusBar().showMessage(f"Feature edit refused: {error_message(exc)}")
            return None

    def _place_decal(self, gx, gy):
        if self.document is None:
            return
        x, y = grid_to_world(gx, gy)
        settings = self.features_dock.decal_settings()
        if self._run_feature(lambda: self.document.add_decal(x, y, **settings)):
            self.features_dock.select("decals", len(self.document.decals)-1)

    def _move_decal(self, index, dx, dy):
        if self.document is None or not 0 <= index < len(self.document.decals or ()):
            return
        x, y = self.document.decals[index].position[:2]
        wx, wy = grid_to_world(dx, dy)
        self._run_feature(lambda: self.document.move_decal(index, x+wx, y+wy))

    def _zone_brush_changed(self, *_):
        controls = self.features_dock.controls["zones"]
        self.view.zone_brush = controls["brush"].currentText()
        self.view.zone_radius = controls["cell_radius"].value()

    def _zone_mode_changed(self, mode):
        self.view.set_zone_mode("")
        if not mode or self.document is None:
            return

        def activate():
            gate = self.document.feature_capability("zones", mode)
            if not gate.enabled:
                self.features_dock.clear_zone_mode()
                raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
            index = self.features_dock.selectors["zones"].currentIndex()
            if index < 0:
                return
            self._set_selection(())
            self.tools_dock.set_tool("AI Zones")
            self.layers_dock.checkboxes["zones"].setChecked(True)
            self.view.select_feature("zones", index, center=False)
            self._zone_brush_changed()
            self.view.set_zone_mode(mode)
            self.statusBar().showMessage({"paint_cells": "Drag to paint unowned cells into the selected zone",
                "erase_cells": "Drag to erase cells from the selected zone", "connect": "Click another zone to toggle the selected connection type",
                "set_centre": "Click to set the selected zone centre"}[mode])
        self._run_feature(activate)

    def _zone_cells(self, index, mode, cells):
        if self.document is not None:
            command = self.document.paint_zone_cells if mode == "paint_cells" else self.document.erase_zone_cells
            self._run_feature(lambda: command(index, cells))

    def _zone_connect(self, index, other):
        if self.document is None:
            return

        def execute():
            from ..features import connection_code
            type_name = self.features_dock.controls["zones"]["connection_type"].currentText()
            code = connection_code(type_name)
            zone, target = self.document.zones[index], self.document.zones[other]
            connected = dict(zone.connections).get(target.zone_id, 0) & code
            command = self.document.disconnect_zones if connected else self.document.connect_zones
            return command(index, other, type_name)
        self._run_feature(execute)

    def _zone_centre(self, index, gx, gy):
        if self.document is not None:
            def execute():
                x, y = grid_to_world(gx, gy)
                centre = kernel.object_position(self.document.tree, self.document.heights, x, y, 0.)
                return self.document.set_zone_centre(index, centre)
            self._run_feature(execute)

    def _track_placement_changed(self, active, count):
        self.cancel_track_shortcut.setEnabled(active)
        self.features_dock.set_track_placement(active, count)
        self.statusBar().showMessage(
            f"New track: {count} points placed; at least three needed. Click to add, Finish track to create, Escape to cancel."
            if active else "Track placement cleared")

    def _set_texture_catalog(self, catalog):
        self.texture_catalog = catalog
        if self.document is not None:
            self.document.texture_catalog = catalog

    def _refresh_track_textures(self):
        names = []
        if self.game_data is not None:
            for path in self.game_data.list("DATA/ART/TEXTURES/*"):
                name = Path(path).name
                if name.casefold().startswith("w_"):
                    names.append(Path(name).stem + ".tga")
        self.features_dock.set_track_textures(names)

    def _feature_command(self, family, command):
        doc, dock = self.document, self.features_dock
        if doc is None:
            return
        if family == "tracks" and command == "cancel_track":
            self.view.clear_track_placement()
            return
        index = dock.selectors[family].currentIndex()
        point = dock.point_selector.currentIndex()
        c = dock.controls[family]

        def position(key):
            return tuple(float(v.strip()) for v in c[key].text().strip("()[] ").split(","))

        def execute():
            gate = doc.feature_capability(family, "new_track" if command == "finish_track" else command)
            if not gate.enabled:
                raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
            if family == "zones" and command in dock.ZONE_MODES:
                label = next(label for label, value in dock.BUTTONS["zones"].items() if value == command)
                button = dock.commands["zones"][label]
                if button.isChecked():
                    self._zone_mode_changed(command)
                else:
                    button.setChecked(True)
                return
            if family == "decals":
                if command == "add":
                    self.tools_dock.set_tool("Decals")
                    self.layers_dock.checkboxes[family].setChecked(True)
                    self.view.decal_placement = True
                    self.statusBar().showMessage("Click to place a decal with the current settings")
                    return
                settings = dock.decal_settings()
                if command == "move":
                    return doc.move_decal(index, *position("position")[:2])
                if command == "rotate":
                    return doc.rotate_decal(index, settings["angle"])
                if command == "scale":
                    return doc.scale_decal(index, *settings["scale"])
                if command == "set":
                    return doc.set_decal_fields(index, **settings)
                return doc.delete_decal(index)
            if family == "tracks":
                if command == "apply_river_passability":
                    self._pending_window = (None, "passability")
                    try:
                        count = doc.apply_river_passability(index)
                    finally:
                        self._pending_window = None
                    self.statusBar().showMessage(f"Apply river passability: {int(count)} cells became Water")
                    return count
                if command == "new_track":
                    self.tools_dock.set_tool("Tracks")
                    self.layers_dock.checkboxes[family].setChecked(True)
                    self.view.start_track_placement()
                    return
                if command == "finish_track":
                    if not self.view.track_placement:
                        return
                    result = doc.new_track(tuple(self.view.pending_track_points))
                    if result:
                        self.view.clear_track_placement()
                        new_index = len(doc.tracks) - 1
                        dock.select("tracks", new_index)
                        self.view.select_feature("tracks", new_index, center=False)
                    return result
                if command == "set_texture":
                    return doc.set_track_texture(index, c["texture"].currentText())
                if command == "add":
                    tree = kernel.import_kernel_module("ted_format").parse(doc.preview_bytes)
                    tracks = kernel.import_kernel_module("ted_tracks").read_tracks(tree).tracks
                    return doc.add_track(record=tracks[index].to_bytes())
                if command == "add_point":
                    return doc.add_control_point(index, *position("point_position"), width=c["point_width"].value())
                if command == "move_point":
                    return doc.move_control_point(index, point, *position("point_position"))
                if command == "delete_point":
                    return doc.delete_control_point(index, point)
                if command == "delete":
                    return doc.delete_track(index)
                if command == "set_point":
                    return doc.set_control_point_properties(index, point, width=c["point_width"].value())
                if command == "set_width":
                    return doc.set_track_width(index, point, c["track_width"].value())
                props = dict(doc.tracks[index].properties)
                values = {key: control.currentIndex() if isinstance(control, QComboBox) else control.value()
                          for key, control in c.items() if key in props and key not in ("texture", "counts")}
                values["segment_width"] = int(values["segment_width"])
                # Z Adjust has a river-only kernel constraint.
                if values.get("track_type") != 2:
                    values.pop("z_adjust", None)
                return doc.set_track_properties(index, **values)
            if command == "reset_connections":
                return doc.reset_zone_connections()
            if command == "auto_connect":
                return doc.auto_connect_zones()
            if command == "generate":
                if not doc.editable or doc.kind != "land":
                    raise kernel.WriteRefusal("read-only-map", "Zone generation requires editable land")
                results = doc.generate_zones(preserve=c["preserve"].isChecked())
                self.statusBar().showMessage(f"Generate zones: {len(doc.zones or ())} zones")
                guards = tuple(dict.fromkeys(guard for result in results for guard in result.guards))
                if guards:
                    QMessageBox.warning(self, "AI zone generation safe fallbacks",
                        "Petroglyph's editor would crash on this map. "
                        f"Crash guards: {', '.join(guards)}. TED-Edit applied safe fallbacks.")
                return results
            hint = dock.hints.currentRow()
            if command == "set":
                return doc.set_zone_parameters(index, name=c["name"].text())
            if command == "add_hint":
                return doc.add_hint(index, c["token"].currentText(), c["value"].value())
            if command == "set_hint_value":
                return doc.set_hint_value(index, hint, c["value"].value())
            if command == "replace_hint":
                return doc.replace_hint_token(index, hint, c["token"].currentText())
            if command == "remove_hint":
                return doc.remove_hint(index, hint)
            if command == "delete":
                return doc.delete_zone(index)
            # Pass 29: the editor names a new zone New Zone N and centres it on the
            # ground point under the viewport centre; rename it with Apply parameters.
            view_centre = self.view.mapToScene(self.view.viewport().rect().center())
            x, y = grid_to_world(view_centre.x(), -view_centre.y())
            return doc.add_zone(None, kernel.object_position(doc.tree, doc.heights, x, y, 0.))

        if self._run_feature(execute) and family == "zones" and command == "add":
            self.features_dock.select("zones", len(doc.zones) - 1)
            self.view.select_feature("zones", len(doc.zones) - 1, center=False)

    def _update_object_actions(self, *_):
        if not hasattr(self, "delete_action"):
            return
        from .. import templates
        doc = self.document
        feature_capability = getattr(doc, "feature_capability", None)
        decal_gate = feature_capability("decals", "delete") if callable(feature_capability) else None
        self.delete_decal_action.setEnabled(bool(doc is not None and self.tools_dock.tool == "Decals"
            and doc.history.stroke is None and self.features_dock.selectors["decals"].currentIndex() >= 0
            and decal_gate is not None and decal_gate.enabled))
        self.delete_decal_action.setToolTip(decal_gate.reason if decal_gate else "Open a map")
        # Sidecar docks use the map's on-disk path for folders and recordings.
        # Attach after the first save rather than inventing an on-disk source.
        saved_doc = doc if doc is not None and doc.path is not None else None
        self.cinematics_dock.set_map_document(saved_doc)
        self.events_dock.set_map_document(saved_doc)
        editable = doc is not None and getattr(doc, "objects_editable", False)
        writes = deletes = False
        if editable:
            try:
                writes, deletes = kernel.object_capabilities(getattr(doc, "kind", "land"))
            except Exception:
                editable = False
        ids = self.view.selected_ids()
        active = doc is not None and doc.history.stroke is not None
        selected = editable and bool(ids) and not active and self.tools_dock.tool == "Select"
        self.delete_action.setEnabled(selected and deletes)
        self.rotate_action.setEnabled(selected and writes)
        self.duplicate_action.setEnabled(selected and templates.IN_MAP_DUPLICATE_VERIFIED)
        self.copy_action.setEnabled(selected and templates.IN_MAP_DUPLICATE_VERIFIED)
        self.cut_action.setEnabled(selected and deletes and templates.IN_MAP_DUPLICATE_VERIFIED)
        self.paste_action.setEnabled(bool(editable and not active and self.tools_dock.tool == "Select"
                                         and self.object_clipboard and templates.IN_MAP_DUPLICATE_VERIFIED))
        self.duplicate_action.setToolTip("Duplicate selected objects" if templates.IN_MAP_DUPLICATE_VERIFIED else IN_MAP_NOTICE)
        choice = self.placement_dock.choice
        can_place = editable and choice is not None and self.template_provider.enabled(choice) and not active
        self.tools_dock.buttons["Place"].setEnabled(can_place)
        self.tools_dock.buttons["Place"].setToolTip("Click to place the selected type" if can_place else IN_MAP_NOTICE)
        self.view.objects_editable = bool(editable and writes)
        if self.tools_dock.tool == "Place":
            self.view.objects_editable = bool(can_place)
        obj = next((obj for obj in self.model.objects if obj.objectid in ids), None) if self.model and len(ids) == 1 else None
        self.properties_dock.configure(obj, self.type_names, bool(editable and not active),
                                       move_enabled=writes, space=doc is not None and getattr(doc, "kind", None) == "space")
        self.placement_dock.search.setEnabled(editable)
        self.placement_dock.types.setEnabled(editable)
        self._update_cinematic()
        self._update_replay()

    def _update_replay(self, *_):
        self.view.set_replay(self.events_dock.document, self.events_dock.frame)
        self._update_cinematic()

    def _update_cinematic(self, *_):
        dock = self.cinematics_dock
        dock.set_actor_context(self.game_data, self.events_dock.document,
                               self.template_provider.type_name, self.type_names)
        try:
            self.view.set_cinematic(dock.document, dock.frame, dock.resolver)
            if self.terrain_view is not None and hasattr(self.terrain_view, "set_cinematic_camera"):
                self.terrain_view.set_cinematic_camera(dock.sample() if dock.look_through.isChecked() else None)
        except Exception as exc:
            self.view.set_cinematic(None)
            if self.terrain_view is not None and hasattr(self.terrain_view, "set_cinematic_camera"):
                self.terrain_view.set_cinematic_camera(None)
            dock.notice.setText(f"Camera preview unavailable: {exc}")

    def _object_command(self, command):
        try:
            return command()
        except Exception as exc:
            self.statusBar().showMessage(f"Object edit refused: {error_message(exc)}")
            self._update_object_actions()
            return None

    def _begin_object_drag(self, gx, gy):
        if self.document is None or not self.document.objects_editable:
            return
        self._object_drag_origin = np.array(grid_to_world(gx, gy))
        self._object_drag_positions = {oid: self.document.object(oid).position[:2]
                                       for oid in self.document.selection}

    def _move_object_drag(self, gx, gy, keep_z):
        if self._object_drag_origin is None:
            return
        delta = np.array(grid_to_world(gx, gy)) - self._object_drag_origin
        if not np.any(delta):
            return
        if self.document.history.stroke is None:
            self.document.begin_stroke("Move objects")
            self._update_actions()
        positions = {oid: tuple(np.asarray(position)+delta) for oid, position in self._object_drag_positions.items()}
        self._object_command(lambda: self.document.move_objects(positions, keep_z=keep_z,
            cell_snap=self.placement_dock.cell_snap.isChecked()))

    def delete_selected(self, *_):
        if self.document is not None and self.tools_dock.tool == "Decals":
            self._feature_command("decals", "delete")
            return
        if self.document is not None and self.delete_action.isEnabled():
            self._object_command(lambda: self.document.delete_objects(sorted(self.document.selection)))

    def rotate_selected(self, delta=15.):
        if self.document is not None and self.rotate_action.isEnabled():
            headings = {oid: self.document.object(oid).rotation[2]+delta for oid in self.document.selection}
            self._object_command(lambda: self.document.rotate_objects(headings))

    def copy_selected(self, *_):
        if self.document is not None and self.copy_action.isEnabled():
            ids = [oid for oid in self._selection_order if oid in self.document.selection]
            clipboard = self._object_command(lambda: self.document.copy_objects(
                ids, provider=self.template_provider))
            if clipboard is not None:
                self.object_clipboard = clipboard
                self._update_object_actions()

    def cut_selected(self, *_):
        # Petroglyph's Cut runs its Copy snapshot, then its Delete; same here.
        if self.document is not None and self.cut_action.isEnabled():
            ids = [oid for oid in self._selection_order if oid in self.document.selection]
            clipboard = self._object_command(lambda: self.document.copy_objects(
                ids, provider=self.template_provider))
            if clipboard is None:
                return
            self.object_clipboard = clipboard
            self._object_command(lambda: self.document.delete_objects(sorted(self.document.selection)))
            self._update_object_actions()

    def paste_selected(self, *_):
        if self.document is not None and self.paste_action.isEnabled():
            point = self.view.cursor_world_position
            if point is None:
                centre = self.view.mapToScene(self.view.viewport().rect().center())
                point = (*grid_to_world(centre.x(), -centre.y()), 0.)
            ids = self._object_command(lambda: self.document.paste_objects(
                self.template_provider, self.object_clipboard, *point))
            if ids is not None:
                # The document callback receives a set; restore clipboard order
                # before selecting so a subsequent Copy keeps paste order.
                self._selection_order = list(ids)
                self._set_selection(ids)
                message = f"Pasted {len(ids)} objects; skipped {len(self.object_clipboard) - len(ids)}"
                if self.document.paste_clone_count:
                    message += (f"; cloned {self.document.paste_clone_count} objects"
                                " because game XML was unavailable for their types")
                self.statusBar().showMessage(message)

    def duplicate_selected(self, *_):
        if self.document is not None and self.duplicate_action.isEnabled():
            ids = self._object_command(lambda: self.document.duplicate_objects(self.template_provider,
                                                                             sorted(self.document.selection)))
            if ids:
                self._set_selection(ids)

    def _property_move(self, oid, x, y, z=None):
        self._object_command(lambda: self.document.move_object(oid, x, y, z=z))

    def _property_rotate(self, oid, heading):
        self._object_command(lambda: self.document.rotate_object(oid, heading))

    def _occupancy(self, type_crc):
        """A type's runtime occupancy (placement_tools.occupancy) once the
        footprint worker has resolved it, else None (nothing occupied yet:
        it parses models, so it never runs on the GUI thread)."""
        if self.game_data is None or self.template_provider.xml is None:
            return None
        return getattr(self, "_occupancies", {}).get(self._footprint_key(type_crc))

    def _shield_occupation(self, type_crc):
        """A raised base shield's (radius, passability bits) from game XML,
        cached by catalogue and type (XML lookups only, no file reads)."""
        from ..placement_tools import shield_occupation
        catalogue = self.template_provider.xml
        if catalogue is None:
            return None
        key = (id(catalogue), type_crc)
        cache = getattr(self, "_shield_occupations", {})
        if key not in cache:
            names = getattr(self, "_obstacle_names", None)
            if names is None or names[0] is not catalogue:
                crc = kernel.import_kernel_module("crc").eaw_crc32
                names = (catalogue, {crc(name): name for name in catalogue.definitions})
                self._obstacle_names = names
            cache[key] = shield_occupation(catalogue, names[1], type_crc)
            self._shield_occupations = cache
        return cache[key]

    def _obstacle_footprint(self, type_crc):
        """Resolve land obstacles from game XML; cache by catalogue and type."""
        from ..placement_tools import obstacle_footprint
        if self.game_data is None or self.template_provider.xml is None:
            return None
        catalogue = self.template_provider.xml
        key = (id(self.game_data), id(catalogue), type_crc)
        cache = getattr(self, "_obstacle_footprints", {})
        if key not in cache:
            if getattr(self, "_footprints_cached_only", False):
                return None  # resolving on a worker (_push_obstacles)
            names = getattr(self, "_obstacle_names", None)
            if names is None or names[0] is not catalogue:
                crc = kernel.import_kernel_module("crc").eaw_crc32
                names = (catalogue, {crc(name): name for name in catalogue.definitions})
                self._obstacle_names = names
            cache[key] = obstacle_footprint(self.game_data, catalogue, names[1], type_crc)
            self._obstacle_footprints = cache
        return cache[key]

    def _placement_geometry(self, gx, gy, endx, endy, line):
        from ..placement_tools import facing_angle, line_positions, alo_x_extent
        press, cursor = grid_to_world(gx, gy), grid_to_world(endx, endy)
        heading = facing_angle(press, cursor)
        fallback = False
        if line:
            choice = self.placement_dock.choice
            key = (id(self.game_data), id(self.template_provider.xml), choice.name, self.document.kind)
            cache = getattr(self, "_placement_extents", {})
            if key not in cache:
                extent = None
                if self.game_data is not None and self.template_provider.xml is not None:
                    try:
                        synth = kernel.import_kernel_module("ted_object_synth")
                        chain = synth._type_chain(self.template_provider.xml.definitions, choice.name)
                        tag = "LAND_MODEL_NAME" if self.document.kind == "land" else "SPACE_MODEL_NAME"
                        node = synth._nearest(chain, tag)
                        name = node.text.strip() if node is not None else ""
                        if name:
                            if not name.lower().endswith(".alo"):
                                name += ".alo"
                            extent = alo_x_extent(self.game_data.read("DATA/ART/MODELS/" + name))
                    except (OSError, ValueError, KeyError):
                        pass
                cache[key] = extent
                self._placement_extents = cache
            extent = cache[key]
            fallback = extent is None or extent + self.placement_dock.spacing.value() <= 0
            step = self.placement_dock.spacing.value() + (20. if fallback else extent)
            points = line_positions(press, cursor, step)
        else:
            points = [press]
        return points, heading, fallback

    def _preview_placement(self, gx, gy, endx, endy, line):
        if self.document is None or self.placement_dock.choice is None:
            return
        points, heading, fallback = self._placement_geometry(gx, gy, endx, endy, line)
        crc = kernel.import_kernel_module("crc").eaw_crc32(self.placement_dock.choice.name)
        positions = self.document.placement_positions(
            points, cell_snap=self.placement_dock.cell_snap.isChecked(), type_crc=crc, heading=heading)
        self.view.preview_placement(positions, heading)
        message = f"Placement preview: {len(points)} objects"
        if fallback:
            message += "; model bounds unavailable, using Spacing + 20 world units"
        self.statusBar().showMessage(message)

    def _place_gesture(self, gx, gy, endx, endy, line):
        choice = self.placement_dock.choice
        if self.document is None or choice is None or not self.tools_dock.buttons["Place"].isEnabled():
            return
        points, heading, fallback = self._placement_geometry(gx, gy, endx, endy, line)
        ids = self._object_command(lambda: self.document.place_objects(
            self.template_provider, choice, points, heading=heading,
            label="Place line" if line else "Place object",
            cell_snap=self.placement_dock.cell_snap.isChecked()))
        if ids:
            self._set_selection(ids)
            message = f"Placed {len(ids)} objects"
            if fallback:
                message += "; model bounds unavailable, using Spacing + 20 world units"
            self.statusBar().showMessage(message)

    def _place_object(self, gx, gy):
        self._place_gesture(gx, gy, gx, gy, False)

    def _refresh_templates(self):
        self.placement_dock.provider = self.template_provider
        self.placement_dock.refresh()

    def choose_template_index(self):
        path, _ = QFileDialog.getOpenFileName(self, "Template index", "", "Template indexes (*.json)")
        if path:
            self.load_template_index(path)

    def _load_template_setting(self):
        path = self.settings.value("templateIndex", "")
        if path:
            self.load_template_index(path)

    def load_template_index(self, path):
        try:
            self.template_provider.load_index(path)
        except Exception as exc:
            self.statusBar().showMessage(f"Template index refused: {error_message(exc)}")
            return False
        self.settings.setValue("templateIndex", str(path))
        self.set_type_names(self.type_names)
        return True

    def save_map(self, _checked=False, *, path=None):
        self._end_stroke()
        if self.document is None or not (self.document.editable or self.document.objects_editable):
            return False
        if path is None and self.document.path is None:
            return self.save_as()
        try:
            options = {"recompute_lighting": self.tools_dock.recompute_lighting.isChecked()}
            result = self.document.save(**options) if path is None else self.document.save_copy(path, **options)
        except SaveRefused as exc:
            QMessageBox.critical(self, "Save refused", error_message(exc))
            self._update_actions()
            return False
        cells = ", ".join(f"{plane}: {count}" for plane, count in result.cell_counts.items()) or "0"
        lighting = "recomputed" if result.lighting_recomputed else "stale" if result.lighting_stale else "unchanged"
        self.statusBar().showMessage(
            f"{'Saved' if result.written else 'Unchanged'} {result.path.name} | "
            f"planes: {', '.join(result.changed_planes) or 'none'} | cells: {cells} | "
            f"clamps: {result.clamps} | objects: {result.object_operations} | lighting: {lighting} | backup: {result.backup_path or 'none'}")
        self._remember(result.path)
        self._clear_autosave()
        self._update_actions()
        return True

    def save_as(self, _checked=False):
        if self.document is None:
            return False
        path, _ = QFileDialog.getSaveFileName(self, "Save map as", str(self.document.path or ""), "TED maps (*.ted)")
        return self.save_map(path=path) if path else False

    def _confirm_unsaved(self):
        if self.document is None or not self.document.dirty:
            return True
        answer = QMessageBox.question(self, "Unsaved map changes", "Save changes before continuing?",
                                      QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                      | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            return self.save_map()
        if answer == QMessageBox.StandardButton.Discard:
            self._clear_autosave()
            return True
        return False

    def closeEvent(self, event):
        if not self.events_dock.confirm_unsaved():
            event.ignore()
            return
        if not self.cinematics_dock.confirm_unsaved():
            event.ignore()
            return
        self._end_stroke()
        if self._confirm_unsaved():
            self._save_layout()
            self.autosave_timer.stop()
            # The map is saved, unchanged or explicitly discarded here, so the
            # recovery copy has no edits left to protect.
            try:
                self.autosave.close()
            except OSError as exc:
                # Closing still proceeds; a leftover copy is offered at the next launch.
                print(f"TED-Edit: could not remove the autosave copy: {exc}", file=sys.stderr)
            if self.terrain_view is not None and hasattr(self.terrain_view, "cleanup"):
                self.terrain_view.cleanup()
            self._detach_document()
            event.accept()
        else:
            event.ignore()

    def _find_game(self):
        try:
            roots = find_game_roots()
            selected = self.settings.value("gameFolder", "")
            root = Path(selected) if selected and Path(selected).is_dir() else next(iter(roots), None)
            if root is not None:
                self.set_game_folder(root)
        except Exception as exc:
            self.statusBar().showMessage(f"Game data unavailable; showing CRCs. {exc}")

    def choose_game_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Choose game folder (contains Data)", str(self._game_root or ""))
        if path:
            self.set_game_folder(path)

    def choose_mod_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Choose mod folder (contains Data)",
                                                str(self.settings.value("modFolder", "")))
        if path:
            self.settings.setValue("modFolder", path)
            if self._game_root is not None:
                self.set_game_folder(self._game_root)
        return path

    def clear_mod_folder(self):
        self.settings.remove("modFolder")
        if self._game_root is not None:
            self.set_game_folder(self._game_root)
        else:
            self.statusBar().showMessage("Mod folder cleared")

    def set_terrain_renderer(self, choice):
        self.settings.setValue("terrainRenderer", choice)
        self.renderer_actions[choice].setChecked(True)
        if self.terrain_view is None:
            return
        selected = self.tabs.currentIndex()
        self._terrain_failure_timer.stop()
        old = self.terrain_view
        if hasattr(old, "cleanup"):
            old.cleanup()
        self.terrain_view = None
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._terrain_dirty = True
        self._tab_changed(1)
        self.tabs.setCurrentIndex(selected)

    def _reset_map_camera(self):
        self.tabs.setCurrentIndex(1)
        view = self.terrain_view
        if view is not None and hasattr(view, "reset_map_camera"):
            view.reset_map_camera()
        else:
            self.statusBar().showMessage("Map camera requires the Direct3D 9 renderer")

    def test_in_game(self, _checked=False):
        self._end_stroke()
        doc = self.document
        if doc is None:
            return False
        if doc.dirty or doc.path is None:
            answer = QMessageBox.question(self, "Map Has Been Modified",
                "You must save before testing in game. Save?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Save or not self.save_map():
                return False
        dialog = TestGameDialog(doc, self.settings, self.game_data, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        self.statusBar().showMessage(f"Installed {dialog.installed_path}; launched {dialog.executable.name}")
        return True

    def export_lobby_preview(self):
        self._end_stroke()
        if self.model is None or self.model.heights is None:
            return False
        # Choosing a destination can start a mod reindex. Keep the currently
        # loaded data snapshot for this preview while that worker completes.
        game_data = self.game_data
        folder = self.choose_mod_folder()
        if not folder:
            return False
        try:
            source = self.document if self.document is not None else self.model
            path = preview_path(source, folder)
            image = render_preview(source, self.game_data or game_data)
            dialog = PreviewDialog(image, path, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            written = export_preview(source, path=path, rgba=image, overwrite=dialog.overwrite)
        except Exception as exc:
            QMessageBox.critical(self, "Lobby preview export failed", error_message(exc))
            return False
        self.statusBar().showMessage(f"Lobby preview written: {written}")
        return True

    def _start_task(self, key, operation):
        task = Task(key, operation)
        self._tasks[key] = task
        task.signals.finished.connect(self._task_finished)
        self._update_progress()
        QThreadPool.globalInstance().start(task)

    def _update_progress(self):
        active = [key[0] for key in self._tasks if key[1] == self._game_generation
                  and (key[0] in ("names", "templates", "xml") or key[2] == self._map_generation)]
        self.progress.setText("Indexing object names…" if "names" in active else
                              "Loading terrain textures…" if "textures" in active else
                              "Loading map objects…" if "object_assets" in active else
                              "Loading particles…" if "particle_assets" in active else
                              "Loading feature textures…" if "feature_textures" in active else
                              "Building object templates…" if "templates" in active else
                              "Loading XML object catalogue…" if "xml" in active else "")

    def set_game_folder(self, root):
        self._game_generation += 1
        self._game_root = Path(root) if root else None
        self.game_data = None
        # Parsed object types, ALOs and textures are shared by one installation's loads.
        self._object_asset_cache = None
        self._particle_asset_cache = None
        mod = self.settings.value("modFolder", "")
        self._mods = (Path(mod),) if mod else ()
        self.template_provider.game = {}
        self.template_provider.xml = None
        self._set_texture_catalog(None)
        self._refresh_track_textures()
        self.set_type_names({})
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._feature_textures_requested = None
        self.view.set_feature_textures(None, {})
        self._clear_terrain_features()
        if self.terrain_view is not None:
            self.terrain_view.set_textures({})
            if hasattr(self.terrain_view, "set_game_data"):
                self.terrain_view.set_game_data(None)
        if self._game_root is None:
            self.settings.remove("gameFolder")
            self.statusBar().showMessage("Game folder cleared")
            return
        self.statusBar().showMessage("Indexing game object type names…")
        selected = self._game_root
        options = {"mods": self._mods} if self._mods else {}
        self._start_task(("names", self._game_generation), lambda: index_install(selected, **options))

    @Slot(object, object)
    def _task_finished(self, key, result):
        self._tasks.pop(key, None)
        self._update_progress()
        if key[1] != self._game_generation:
            return
        if key[0] == "names":
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"Game data unavailable; showing CRCs. {result}")
                return
            self.game_data, names = result
            root = self.game_data.root
            options = {"mods": self._mods} if self._mods else {}
            self._start_task(("templates", self._game_generation),
                             lambda: build_object_templates(root, names, **options))
            self._set_texture_catalog(texture_stems(self.game_data))
            self._refresh_track_textures()
            self.settings.setValue("gameFolder", str(self.game_data.root))
            self.set_type_names(names)
            if self.terrain_view is not None and hasattr(self.terrain_view, "set_game_data"):
                self.terrain_view.set_game_data(self.game_data)
            self.statusBar().showMessage(f"Game data ready: {len(names)} object type names{self._mod_status()}")
            self._request_textures()
            self._request_object_assets()
            self._request_feature_textures()
        elif key[0] == "templates":
            root = self._game_root
            options = {"mods": self._mods} if self._mods else {}
            self._start_task(("xml", self._game_generation), lambda: build_xml_catalogue(root, **options))
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"Object templates unavailable. {result}")
                return
            self.template_provider.game = result
            self._refresh_templates()
            land = len(result["land"].templates) if "land" in result else 0
            space = len(result["space"].templates) if "space" in result else 0
            self.statusBar().showMessage(f"Object templates ready: {land} land, {space} space{self._mod_status()}")
        elif key[0] == "xml":
            self.template_provider.xml = None if isinstance(result, Exception) else result
            cache = getattr(self, "_object_asset_cache", None)
            if cache is not None and not isinstance(result, Exception):
                # The Add Object catalogue reads the same unpatched XML (pass38 section 7).
                # Never wait on a running object load (it holds the lock for
                # seconds); that load reads the definitions itself.
                if cache._lock.acquire(blocking=False):
                    try:
                        if cache.definitions is None:
                            cache.definitions = result.definitions
                    finally:
                        cache._lock.release()
            self._refresh_templates()
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"XML object catalogue unavailable. {result}")
            else:
                self.statusBar().showMessage(f"XML object catalogue ready: {len(result.names)} types{self._mod_status()}")
        elif key[0] == "footprints":
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"Obstacle footprints unavailable. {result}")
                # No footprint for the batch, so a persistent failure is not re-queued on every edit.
                result = {t: (None, None) for t in key[4]}
            if key[2:4] == (id(self.game_data), id(self.template_provider.xml)):
                cache = getattr(self, "_obstacle_footprints", {})
                cache.update({self._footprint_key(t): footprint for t, (footprint, _) in result.items()})
                self._obstacle_footprints = cache
                runtime = getattr(self, "_occupancies", {})
                runtime.update({self._footprint_key(t): value for t, (_, value) in result.items()})
                self._occupancies = runtime
                self._push_obstacles()
        elif key[0] == "feature_composite":
            if key[2] != self._map_generation or key[3] != self._feature_composite_serial:
                return
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"3D feature preview unavailable. {result}")
                return
            self._feature_composite = result
            self._apply_terrain_features()
        elif key == self._feature_textures_requested:
            if key[2] != self._map_generation:
                return
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"Feature textures unavailable. {result}")
                return
            atlas, images, failures = result
            self.view.set_feature_textures(atlas, images)
            self._rebuild_terrain_features()
            if failures:
                self.statusBar().showMessage("Feature texture fallbacks: " + "; ".join(failures))
        elif key[0] == "object_assets":
            if key != self._object_assets_requested or self.terrain_view is None:
                return
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"Map objects unavailable in the 3D view. {result}")
                return
            if hasattr(self.terrain_view, "set_object_assets"):
                self.terrain_view.set_object_assets(result)
            self._request_particle_assets()
        elif key[0] == "particle_assets":
            if key != self._particle_assets_requested or self.terrain_view is None:
                return
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"Particles unavailable in the 3D view. {result}")
                return
            if hasattr(self.terrain_view, "set_particle_assets"):
                self.terrain_view.set_particle_assets(result)
        elif key == self._textures_requested and self.terrain_view is not None:
            if isinstance(result, Exception):
                self.statusBar().showMessage(f"Textures unavailable; using palette colours. {result}")
                return
            images, failures = result
            if getattr(self.terrain_view, "raw_texture_slots", None) is not None:
                self.terrain_view.set_texture_bytes(images)
                self._request_particle_assets()
            else:
                self.terrain_view.set_textures(images)
            self.statusBar().showMessage(f"Loaded {len(images)} terrain textures; {len(failures)} fallbacks{self._mod_status()}")

    def _mod_status(self):
        return f"; active mod: {self._mods[-1]}" if self._mods else ""

    def set_type_names(self, names):
        resolved = {}
        if self.template_provider.index is not None:
            crc = kernel.import_kernel_module("crc").eaw_crc32
            resolved.update({crc(name): name for name in self.template_provider.index.templates})
        resolved.update(names)
        self.type_names = resolved
        self.objects_dock.set_type_names(resolved)
        self.view.set_type_names(resolved)
        self.template_provider.names = dict(resolved)
        self._refresh_templates()
        self._update_cinematic()

    def _tab_changed(self, index):
        if index != 1:
            return
        self._end_stroke()
        if self.terrain_view is None:
            try:
                view = create_terrain_view(self)
                if hasattr(view, "message"):
                    view.message.connect(self.statusBar().showMessage)
                if hasattr(view, "set_game_data"):
                    view.set_game_data(self.game_data)
                if hasattr(view, "failed"):
                    view.failed.connect(self._defer_terrain_failure)
                self._connect_terrain_view(view)
                old = self.tabs.widget(1)
                self.tabs.blockSignals(True)
                self.tabs.removeTab(1)
                self.terrain_view = view
                self.tabs.addTab(view, "3D View")
                self.tabs.setCurrentIndex(1)
                self.tabs.blockSignals(False)
                old.deleteLater()
                self._terrain_dirty = True
                QTimer.singleShot(100, self._check_terrain_context)
            except Exception as exc:
                self._terrain_failed(str(exc))
                return
        self._sync_terrain()
        reason = getattr(self.terrain_view, "renderer_fallback_reason", "")
        if reason:
            self.statusBar().showMessage(reason)

    @Slot(str)
    def _defer_terrain_failure(self, message):
        if self.sender() is self.terrain_view:
            self._terrain_failure_message = message
            self._terrain_failure_timer.start(0)

    def _terrain_failed(self, message):
        self._terrain_failure_timer.stop()
        if self.terrain_view is not None and hasattr(self.terrain_view, "cleanup"):
            self.terrain_view.cleanup()
        self.terrain_view = None
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._terrain_dirty = True
        old = self.tabs.widget(1)
        label = QLabel(f"3D view unavailable.\n{message}\nThe 2D map remains available.")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tabs.blockSignals(True)
        self.tabs.removeTab(1)
        self.tabs.addTab(label, "3D View")
        self.tabs.setCurrentIndex(1)
        self.tabs.blockSignals(False)
        old.deleteLater()
        self.statusBar().showMessage(f"3D view unavailable: {message}")

    def _check_terrain_context(self):
        view = self.terrain_view
        if view is not None and hasattr(view, "context"):
            context = view.context()
            if context is None or not context.isValid():
                self._terrain_failed("A desktop OpenGL 3.3 context could not be created")

    def _sync_terrain(self):
        if self.terrain_view is None or self.model is None:
            return
        try:
            if self._terrain_dirty:
                self.terrain_view.set_model(self.model)
                if hasattr(self.terrain_view, "set_document"):
                    self.terrain_view.set_document(self.document)
                self._terrain_dirty = False
                self._apply_terrain_features()
            visible, opacity = self.layers_dock.state("passability")
            self.terrain_view.set_overlay(self._rasters.get("passability") if visible else None, opacity)
            if hasattr(self.terrain_view, "set_wireframe"):
                self.terrain_view.set_wireframe(self.layers_dock.state("wireframe")[0])
                self._sync_terrain_tool()
            self.terrain_view.set_show_objects(self.layers_dock.state("objects")[0])
            if hasattr(self.terrain_view, "set_show_light"):
                self.terrain_view.set_show_light(self.layers_dock.state("light")[0])
            if hasattr(self.terrain_view, "set_show_water"):
                self.terrain_view.set_show_water(self.layers_dock.state("water")[0])
            if hasattr(self.terrain_view, "set_show_fog"):
                self.terrain_view.set_show_fog(self.layers_dock.state("fog")[0])
            if hasattr(self.terrain_view, "set_show_shadows"):
                self.terrain_view.set_show_shadows(self.layers_dock.state("shadows")[0],
                                                   self.layers_dock.state("soft_shadows")[0])
            if hasattr(self.terrain_view, "set_post"):
                self.terrain_view.set_post(self.layers_dock.state("heat")[0], self.layers_dock.state("bloom")[0])
            if hasattr(self.terrain_view, "set_heat_debug"):
                self.terrain_view.set_heat_debug(self.layers_dock.state("heat_debug")[0])
            if hasattr(self.terrain_view, "set_show_ranges"):
                self.terrain_view.set_show_ranges(self.layers_dock.state("ranges")[0])
            if hasattr(self.terrain_view, "set_show_particles"):
                self.terrain_view.set_show_particles(self.layers_dock.state("particles")[0])
        except Exception as exc:
            self._terrain_failed(str(exc))
            return
        self._rebuild_terrain_features()
        self._request_textures()
        self._request_object_assets()
        self._request_particle_assets()

        self._update_cinematic()

    def _clear_terrain_features(self):
        self._feature_composite_serial += 1
        self._feature_composite_signature = None
        self._feature_composite = None
        self._apply_terrain_features()
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_tracks"):
            self.terrain_view.set_tracks((), {})
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_decals"):
            self.terrain_view.set_decals(())

    def _apply_terrain_features(self):
        view = self.terrain_view
        if view is not None and hasattr(view, "set_features"):
            if self._feature_composite is None:
                view.set_features(None)
            else:
                layers = self._feature_composite
                view.set_features(layers.over, layers.origin, layers.step,
                                  multiply=layers.multiply, additive=layers.additive)

    def _rebuild_terrain_features(self):
        model = self.model
        if model is None:
            return
        atlas, textures, shared_cache = self.view.feature_preview_data()
        states = tuple(self.layers_dock.state(family) for family in ("decals", "tracks"))
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_tracks"):
            self.terrain_view.set_tracks(model.tracks, textures, *states[1])
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_decals"):
            # The D3D view draws decals as game prims rather than the baked raster.
            self.terrain_view.set_decals(model.decals, *states[0])
        shape = model.heights.shape if model.heights is not None else None
        signature = (self._game_generation, self._map_generation, shape,
                     model.decals, model.tracks, states, id(shared_cache),
                     id(atlas), tuple(sorted(textures)))
        if signature == self._feature_composite_signature:
            return
        self._feature_composite_signature = signature
        self._feature_composite_serial += 1
        self._feature_composite = None
        self._apply_terrain_features()
        decals = model.decals if states[0][0] and states[0][1] > 0 else ()
        if shape is None or not decals or atlas is None:
            return
        # Tracks are drawn by the animated GL pass, never baked into the 3D drape.
        snapshot = replace(model, decals=decals, tracks=())
        # The GUI owns its cache. A worker receives a shallow snapshot; only
        # opacity-adjusted arrays are copied, never altered in the shared cache.
        cache, textures = dict(shared_cache), dict(textures)

        def build():
            opacity = states[0][1]
            for feature in decals:
                key = ("decals", feature)
                if key not in cache:
                    cache[key] = decal_image(atlas, feature)
                result = cache[key]
                if result is not None and opacity != 1:
                    rgba, origin, step = result
                    rgba = rgba.copy()
                    rgba[..., 3] = np.rint(rgba[..., 3]*opacity).astype(np.uint8)
                    cache[key] = rgba, origin, step
            return composite_features(snapshot, atlas, textures, cache=cache)

        # Decal compositing scales with map/feature area. Keep rebuilds off Qt.
        key = ("feature_composite", self._game_generation, self._map_generation,
               self._feature_composite_serial)
        self._start_task(key, build)

    def _request_feature_textures(self):
        if self.game_data is None or self.model is None:
            return
        root = getattr(self.game_data, "root", None)
        if root is None:
            return
        if not (self.model.decals or self.model.tracks):
            self._feature_textures_requested = None
            return
        names = tuple(sorted({track.texture.lower() for track in self.model.tracks or () if track.texture}))
        key = ("feature_textures", self._game_generation, self._map_generation, names)
        if self._feature_textures_requested == key:
            return
        self._feature_textures_requested = key
        options = {"mods": self._mods} if self._mods else {}
        self._start_task(key, lambda: load_feature_textures(root, names, **options))

    def _request_textures(self):
        if self.game_data is None or self.model is None or self.terrain_view is None or self.tabs.currentIndex() != 1:
            return
        raw_slots = getattr(self.terrain_view, "raw_texture_slots", None)
        used = (tuple(raw_slots) if raw_slots is not None else
                tuple(sorted(map(int, np.unique(self.model.layers)))) if self.model.layers is not None else ())
        names = tuple(name if slot in used else "" for slot, name in enumerate(self.model.layer_names))
        if raw_slots is not None and hasattr(self.terrain_view, "raw_texture_names"):
            names = self.terrain_view.raw_texture_names(self.model, self.document)
        name_key = tuple(names.items()) if isinstance(names, dict) else names
        sky = None
        if raw_slots is not None and hasattr(self.terrain_view, "sky_request"):
            sky = self.terrain_view.sky_request(self.document)
        key = ("textures", self._game_generation, self._map_generation, used, raw_slots is not None, name_key, sky)
        if self._textures_requested == key:
            return
        self._textures_requested = key
        root = self.game_data.root
        options = {"mods": self._mods} if self._mods else {}
        self.statusBar().showMessage("Loading terrain slot textures…")
        if raw_slots is not None:
            from ..d3d.scene import load_texture_bytes
            from ..d3d.sky import SKY_ASSETS_KEY, load_sky_assets
            from ..gamedata import GameData

            def load():
                # ALOs are parsed here, off the GUI thread (pass43).
                gamedata = GameData(root, **options)
                textures, failures = load_texture_bytes(gamedata, names)
                if sky is None:  # a view without a sky scene
                    return textures, failures
                assets = load_sky_assets(gamedata, sky)
                textures[SKY_ASSETS_KEY] = assets
                return textures, failures + list(assets.failures)
            self._start_task(key, load)
        else:
            self._start_task(key, lambda: load_slot_images(root, names, **options))

    def _request_object_assets(self):
        """Resolve the map's object types, ALOs and textures off the GUI thread
        (pass44); only a new set of types starts a load, and the shared cache
        parses each model and texture once per installation."""
        view = self.terrain_view
        if (self.game_data is None or self.model is None or view is None or self.tabs.currentIndex() != 1
                or not hasattr(view, "object_request")):
            return
        request = view.object_request(self.model, self.document)
        key = ("object_assets", self._game_generation, self._map_generation, request)
        if self._object_assets_requested == key:
            return
        self._object_assets_requested = key
        from ..d3d.objects import ObjectAssetCache, load_object_assets
        from ..gamedata import GameData
        if getattr(self, "_object_asset_cache", None) is None:
            catalogue = self.template_provider.xml
            self._object_asset_cache = ObjectAssetCache(catalogue.definitions if catalogue is not None else None)
        cache, root = self._object_asset_cache, self.game_data.root
        options = {"mods": self._mods} if self._mods else {}

        def load():
            # Types come from the unpatched XML, as the Add Object list (pass38 section 7).
            return load_object_assets(GameData(root, **options), request, cache,
                                      xml_gamedata=GameData(root, patches=False, **options))
        self._start_task(key, load)

    def _request_particle_assets(self):
        """Resolve the particle systems the objects' and domes' proxies and
        the weather name, off the GUI thread (pass53), once the object and
        sky assets they come from have arrived; the shared cache parses each
        system and texture once per installation."""
        view = self.terrain_view
        if (self.game_data is None or self.model is None or view is None or self.tabs.currentIndex() != 1
                or not hasattr(view, "particle_request")):
            return
        request = view.particle_request()
        if request is None:
            return
        key = ("particle_assets", self._game_generation, self._map_generation, request)
        if self._particle_assets_requested == key:
            return
        self._particle_assets_requested = key
        from ..d3d.particle_scene import ParticleAssetCache, load_particle_assets
        from ..gamedata import GameData
        if self._particle_asset_cache is None:
            self._particle_asset_cache = ParticleAssetCache()
        cache, root = self._particle_asset_cache, self.game_data.root
        options = {"mods": self._mods} if self._mods else {}

        def load():
            return load_particle_assets(GameData(root, **options), request, cache,
                                        xml_gamedata=GameData(root, patches=False, **options))
        self._start_task(key, load)

    def update_readout(self, gx, gy):
        model = self.model
        if model is None:
            return
        ix, iy = math.floor(gx + 0.5), math.floor(gy + 0.5)
        x, y = grid_to_world(gx, gy)
        parts = [f"grid {ix} {iy}", f"world {x:.1f} {y:.1f}"]
        if 0 <= ix < model.width and 0 <= iy < model.height:
            if model.heights is not None:
                parts.append(f"height {model.heights[iy, ix]:.3f}")
            if model.layers is not None:
                slot = int(model.layers[iy, ix])
                name = model.layer_names[slot] if slot < len(model.layer_names) else "unknown"
                parts.append(f"layer {slot} {name or '(unnamed)'}")
            if model.passability is not None:
                code = int(model.passability[iy, ix])
                parts.append(f"passability 0x{code:X} {PASSABILITY_NAMES.get(code, 'Unknown')}")
        else:
            parts.append("No terrain sample")
        if self.view.track_placement:
            self._track_placement_changed(True, len(self.view.pending_track_points))
        else:
            self.statusBar().showMessage(" | ".join(parts))

    def _remember(self, path):
        recent = self._recent_paths()
        name = str(Path(path).resolve())
        self.settings.setValue("recentFiles", [name] + [p for p in recent if p != name][:9])
        self._refresh_recent()

    def _recent_paths(self):
        value = self.settings.value("recentFiles", [])
        return [value] if isinstance(value, str) else list(value or [])

    def _refresh_recent(self):
        self.recent_menu.clear()
        paths = self._recent_paths()
        self.recent_menu.setEnabled(bool(paths))
        for path in paths:
            action = self.recent_menu.addAction(path)
            action.triggered.connect(lambda _checked=False, p=path: self.open_map(p))

    @staticmethod
    def _drop_paths(event: QDragEnterEvent | QDropEvent):
        return [Path(url.toLocalFile()) for url in event.mimeData().urls()
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".ted"]

    def dragEnterEvent(self, event):
        if self._drop_paths(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = self._drop_paths(event)
        if paths and self.open_map(paths[0]):
            event.acceptProposedAction()

    def _restore_layout(self):
        geometry = self.settings.value("windowGeometry")
        state = self.settings.value("windowState")
        restored = [False, False]
        if isinstance(geometry, (QByteArray, bytes)) and geometry:
            restored[0] = self.restoreGeometry(QByteArray(geometry))
        if isinstance(state, (QByteArray, bytes)) and state:
            restored[1] = self.restoreState(QByteArray(state), WINDOW_STATE_VERSION)
        # A stored layout Qt cannot read leaves the default one in place.
        self.layout_restored = tuple(restored)

    def _save_layout(self):
        self.settings.setValue("windowGeometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState(WINDOW_STATE_VERSION))

    def autosave_minutes(self):
        try:
            minutes = int(self.settings.value("autosaveMinutes", DEFAULT_AUTOSAVE_MINUTES))
        except (TypeError, ValueError):
            minutes = DEFAULT_AUTOSAVE_MINUTES
        return minutes if minutes in AUTOSAVE_MINUTES else DEFAULT_AUTOSAVE_MINUTES

    def set_autosave_minutes(self, minutes):
        self.settings.setValue("autosaveMinutes", minutes)
        self._apply_autosave_minutes(minutes)

    def _apply_autosave_minutes(self, minutes):
        self.autosave_actions[minutes].setChecked(True)
        if minutes:
            self.autosave_timer.start(minutes * 60_000)
        else:
            self.autosave_timer.stop()

    def _clear_autosave(self):
        self._autosaved_revision = None
        # A staging job still running belongs to the state being left behind.
        self._autosave_task = None
        try:
            self.autosave.clear()
        except OSError as exc:
            self.statusBar().showMessage(f"Could not remove the autosave copy: {exc}")

    def autosave_now(self):
        """Stage the unsaved map on a worker and keep it as a recovery copy.

        The map file, the dirty state and the history are left alone.
        """
        doc = self.document
        if doc is None or self._autosave_task is not None:
            return False
        if not doc.dirty:
            self._clear_autosave()
            return False
        if self._autosaved_revision == self._autosave_revision and self.autosave.exists():
            return False
        if doc.history.stroke is not None:
            QTimer.singleShot(2000, self, self.autosave_now)
            return False
        try:
            job = doc.autosave_job()
        except Exception as exc:
            self.statusBar().showMessage(f"Autosave failed: {error_message(exc)}")
            return False
        self._autosave_serial += 1
        task = Task(("autosave", self._autosave_serial), job)
        task.signals.finished.connect(self._autosave_finished)
        self._autosave_running.add(task)
        self._autosave_task = (task, doc, self._autosave_revision, doc.path, doc.lighting_stale,
                               doc.source_digest)
        QThreadPool.globalInstance().start(task)
        return True

    def _autosave_finished(self, key, result):
        self._autosave_running = {task for task in self._autosave_running if task.key != key}
        pending = self._autosave_task
        if pending is None or key != pending[0].key:
            return
        self._autosave_task = None
        _, doc, revision, path, lighting_stale, digest = pending
        if doc is not self.document or not doc.dirty:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Autosave failed: {error_message(result)}")
            return
        try:
            self.autosave.write(result, path, lighting_stale=lighting_stale, source_digest=digest)
        except Exception as exc:
            self.statusBar().showMessage(f"Autosave failed: {error_message(exc)}")
            return
        self._autosaved_revision = revision
        self.statusBar().showMessage(f"Autosaved a recovery copy at {datetime.now():%H:%M}", 5000)

    def offer_recovery(self):
        """Offer the copies left by sessions that did not exit cleanly."""
        try:
            orphans = self.autosave.orphans()
        except OSError as exc:
            self.statusBar().showMessage(f"Could not check for autosaved maps: {exc}")
            return False
        recovered = False
        for orphan in orphans:
            if recovered:
                orphan.release()
                continue
            box = QMessageBox(QMessageBox.Icon.Question, "Recover unsaved map",
                              f"TED-Edit did not close normally. An autosaved copy of {orphan.name} "
                              f"from {orphan.saved_at_local} holds changes that were not saved.\n\n"
                              "Recover it? The recovered map opens unsaved; the file on disk is not changed.",
                              parent=self)
            recover = box.addButton("Recover", QMessageBox.ButtonRole.AcceptRole)
            discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
            later = box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(recover)
            box.setEscapeButton(later)
            box.exec()
            clicked = box.clickedButton()
            if clicked is discard:
                orphan.discard()
            elif clicked is recover:
                recovered = self._recover(orphan)
            else:
                orphan.release()
        return recovered

    def _recover(self, orphan):
        try:
            data = orphan.read()
            document = MapDocument.recover(data, orphan.map_path, source_digest=orphan.source_digest,
                                           lighting_stale=orphan.lighting_stale)
        except Exception as exc:
            orphan.release()
            QMessageBox.critical(self, "Recovery failed", error_message(exc))
            return False
        self._end_stroke()
        if not self._confirm_unsaved():
            orphan.release()
            return False
        self.show_document(document)
        try:
            # Take the copy over before removing the orphan, so that a crash
            # in between still leaves one.
            self.autosave.write(data, orphan.map_path, lighting_stale=orphan.lighting_stale,
                                source_digest=orphan.source_digest)
            self._autosaved_revision = self._autosave_revision
        except Exception as exc:
            orphan.release()
            self.statusBar().showMessage(f"Recovered {orphan.name}, but could not keep a recovery copy: "
                                         f"{error_message(exc)}")
            return True
        orphan.discard()
        if document.source_changed:
            QMessageBox.warning(self, "Map changed on disk",
                                f"{orphan.name} changed on disk after this copy was made. Saving over it "
                                "is refused so that neither version is lost; use Save As to keep the "
                                "recovered map.")
        self.statusBar().showMessage(f"Recovered {orphan.name} from its autosave; it is not saved yet")
        return True
