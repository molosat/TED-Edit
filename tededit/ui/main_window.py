"""Document editor, asynchronous game data, and two terrain views."""

import html
import logging
import math
import os
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from functools import partial
from dataclasses import replace
from datetime import datetime
from enum import StrEnum
import struct
import sys
import weakref
import zlib
from threading import Event
from time import monotonic
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent_bridge import AgentBridge
    from ..d3d.objects import ObjectAssets, ObjectRequest
    from ..d3d.particle_scene import ParticleAssets
    from ..d3d.sky import SkyAssets
    from ..gamedata import GameData
    from .shells.right_panel import RightPanel

import numpy as np
import shiboken6
from PySide6.QtCore import QByteArray, QEvent, QSettings, QSignalBlocker, QThreadPool, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (QDockWidget, QApplication, QComboBox, QDialog, QFileDialog, QLabel, QMainWindow, QMenu,
                               QMessageBox, QPushButton, QTabWidget)

from .. import brushes, collector, grid_lines, kernel, terrain_surface
from .. import reference_image
from .. import sidecar as sidecars
from ..changes import FULL, object_delta
from ..autosave import AutosaveDeferred, AutosaveStore
from ..document import UNVERIFIED, MapDocument, SaveRefused
from ..definitions import forget_parsed_xml
from ..gamedata import LooseWalks, find_game_roots
from ..kernel import error_message
from ..feature_preview import composite_features, decal_image, feature_previews
from ..model import MapModel
from ..overlay_style import OverlayStyleName
from ..preview import export_preview, preview_path, render_preview
from ..map_preview import export_map_preview, map_preview_path, render_map_preview
from ..rendered_preview import RenderedPreviewUnavailable, render_rendered_preview
from ..session import Session
from ..controllers import Controllers
from ..controllers.objects import OBJECT_COMMANDS
from ..controllers.schema import Applicability, Command
from ..controllers.cinematic_tools import CinematicOverlays
from ..controllers.features import ZONE_MODE_STATUS
from ..features import PendingTrack
from ..controllers.tactical import RENDERER_SWITCH
from ..controllers.view import OUTSIDE_DIM_LABEL, OUTSIDE_DIM_SETTING
from ..overlay_shapes import RangeRing, WorldBounds
from .shells import shell_class
from .view_host import WORKSPACE_2D, WORKSPACE_3D, WORKSPACE_ORDER, WORKSPACE_TITLES, ViewHost, workspace_at
from .activity import InputWatch
from .idle_verify import VERIFICATION_INDICATOR, VERIFICATION_TOOLTIP, IdleVerifier
from .bindings import Links
from .command_dispatch import CommandDispatcher
from .interface_switch import InterfaceSwitcher
from .recovery import RendererRecovery
from .timers import call_later
from ..controllers.terrain import BRUSH_SETTINGS
# The brush image (X7) changes the brush the views draw.
TIP_VIEW_KEYS = ("tip", "tip_enabled", "tip_angle")
# The QAction property holding the gating reason _show_gate_reason last wrote as a tooltip.
GATE_TOOLTIP_PROPERTY = "gateTooltip"
from .prompts import QtPrompts
from ..templates import TemplateProvider, IN_MAP_NOTICE, layer_z_adjust
from ..raster import (PASSABILITY_NAMES, composite, elevation_ramp, grid_to_world,
                      hillshade, layer_rgba, light_rgba, passability_rgba)
from .background import (Task, index_install, load_slot_images, load_slot_thumbnails, load_feature_textures,
                         build_object_templates, build_xml_catalogue, cancel_object_templates)
from .map_view import MapView
from .preview_dialog import PreviewDialog
from .map_properties_dialog import MapPropertiesDialog
from .game_log import TestLoop
from .test_game import TestGameDialog, close_running_setting, export_preview_setting
from .. import testgame
from .transform_dialogs import ShiftMapDialog, RotateMapDialog, ResizeMapDialog
from .new_map_dialog import NewMapDialog
from .object_menu import GROUP_COMMANDS, LAYER_MENU, SELECT_BY_MENU
# Edit > Scatter field (M9 Decision 8).
SCATTER_FIELD_MENU = ("objects.field_apply", "objects.field_cancel", "objects.z_spread_50")

AUTOSAVE_MINUTES = (0, 2, 5, 10)
DEFAULT_AUTOSAVE_MINUTES = 10
AUTOSAVE_STRIKES = 3           # deferred autosave cycles in a row before the persistent warning
RENDER_STATS_MS = 250          # the 3D view's draw-call and frame-time readout, polled at 4 Hz (D11)
BLOCKER_IDLE_MS = 150          # the cursor at rest this long builds the "blocked by" index (X2)
# While a mouse button is held the cursor readout refreshes at most this often
# (update_readout). Its status-bar repaint made each OpenGL frame's window
# composition cost about 17 ms instead of 7 on a maximized window.
READOUT_DRAG_INTERVAL_MS = 100
# Work parked behind a map load (the thumbnails, the held tasks) starts by
# then even if the 3D view stopped presenting (its uploads end only while
# it presents).
LOAD_RESUME_FALLBACK_MS = 10_000
# The Loading map overlay holds map input until the load ends, but never
# longer than this, so a slow cold load cannot trap the user.
MAP_LOAD_OVERLAY_MAX_MS = 5000
# Thumbnail fingerprinting holds the GIL: it pauses for a stroke in the 3D
# view and resumes this long after the last one ends, so a run of strokes
# does not restart it between each.
THUMBNAIL_RESUME_AFTER_GESTURE_MS = 1500
# A map open pauses it too, until this long after the load ends: the GUI
# thread's own post-load work (dock rebuild, water bake, scene index) takes
# the GIL thousands of times and each take waits behind a busy worker.
THUMBNAIL_RESUME_AFTER_LOAD_MS = 3000
WINDOW_STATE_VERSION = 2
# The window title's separator (A2): Modern keeps the em dash; Legacy sets a
# plain hyphen while it is mounted (the recorded test results LC-D9, LC-D15).
TITLE_SEPARATOR = " \u2014 "
# Commands outside objects.* whose state follows the object selection (X5).
SELECTION_COMMANDS = frozenset({"prefabs.save", "object_layers.assign", "object_layers.unassign",
                                "transfer.export_selected_objects"})
# The Edit menu's Arrange submenu (Phase 8 X3), in order.
ARRANGE_MENU = ("objects.align", "objects.distribute", "objects.arrange_circle", "objects.arrange_grid",
                "objects.snap_headings", "objects.face_point")
# The File menu's Import and Export submenus (Phase 8 X7), in order.
IMPORT_MENU = ("transfer.import_heights", "transfer.import_mask", "height.load_tip", "transfer.import_objects",
               "transfer.import_region")
EXPORT_MENU = ("transfer.export_heights_png", "transfer.export_heights_r16", "transfer.export_selected_objects",
               "transfer.export_all_objects")
FLAT_NEEDS_HEIGHTFIELD_REASON = "Flat needs a terrain heightfield"
MAP_CHECK_ERROR_PREFIX = "Map check failed:"
SAVE_CHECK_WARNING = "Save refused: the map failed its whole-file check"

_LOG: logging.Logger = logging.getLogger(__name__)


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


# Notification rounds one shell refresh release may run while each round raises
# new action requests; one more pass then updates actions without notifying.
_SHELL_REFRESH_PASSES = 8


class TaskKind(StrEnum):
    """The first element of every background task key: which loader it is and which
    MainWindow._apply_<kind>_result installs its result. Members equal their strings,
    so keys built elsewhere with plain strings still match."""
    CALLBACK = "callback"
    NAMES = "names"
    ENVIRONMENT_CHOICES = "environment_choices"
    TEMPLATES = "templates"
    XML = "xml"
    THUMBNAILS = "thumbnails"
    THUMBNAIL_SOURCES = "thumbnail_sources"
    RANGE_RADII = "range_radii"
    FOOTPRINTS = "footprints"
    FEATURE_COMPOSITE = "feature_composite"
    SLOT_THUMBNAILS = "slot_thumbnails"
    FEATURE_TEXTURES = "feature_textures"
    TEXTURES = "textures"
    OBJECT_ASSETS = "object_assets"
    PARTICLE_ASSETS = "particle_assets"
    TERRAIN_PREP = "terrain_prep"


# The open map's asset tasks, in load order: the keys of the tasks whose
# results the 3D view takes up once the map is shown.
MAP_LOAD_TASKS = (TaskKind.TEXTURES, TaskKind.OBJECT_ASSETS, TaskKind.PARTICLE_ASSETS, TaskKind.FEATURE_TEXTURES)
# Queued tasks that wait while the 3D view's objects are on their way: the
# feature previews are a second of background Python on a big map, and
# the view's placement and uploads are Python on the GUI thread; run
# together they share the GIL and the objects appear later.
HELD_TASKS = (TaskKind.FEATURE_TEXTURES, TaskKind.SLOT_THUMBNAILS)
# Map-load tasks that go to the lane as they are requested, behind the
# terrain prep, rather than after the quiet period: the objects wait on them.
LANE_AT_ONCE = (TaskKind.TEXTURES, TaskKind.OBJECT_ASSETS)
_load_pool = None


def map_load_pool():
    """One worker for the open map's asset tasks (MAP_LOAD_TASKS), started in
    load order: textures before objects before feature previews.
    Their Python shares the GIL with the GUI thread, and four of them at
    once starved it (the first frame waited 0.6 s for the GIL behind them);
    one at a time costs nothing where the GIL serializes them anyway."""
    global _load_pool
    if _load_pool is None:
        _load_pool = QThreadPool()
        _load_pool.setMaxThreadCount(1)
    return _load_pool


def _plane_has(plane, name):
    """Whether a pending window's plane (None for every plane, one plane name,
    or a tuple of names, as a Ramp or Plateau commit sets) covers ``name``."""
    return plane is None or plane == name or (isinstance(plane, tuple) and name in plane)


class MainWindow(QMainWindow):
    # The Prefabs dock joins Place type's tab group the first time it is
    # shown (LegacyShell._prefabs_shown); from then on it is placed, and no
    # show moves it, hidden, split, floating or in another area. Qt saves
    # every installed dock, shown or not, so a layout's mention of the dock
    # says nothing about where the user put it: the placed flag travels in
    # the layout itself (layout_snapshot), so every write of the layout
    # (exit, an interface switch, its rollback) writes the flag with it, and
    # every successful restore takes it back.
    #
    # The envelope: LAYOUT_MAGIC, a version byte, the flag byte (0 or 1),
    # the payload's length and CRC-32 (little-endian uint32 each), then the
    # payload, the Qt state. Anything that starts with the magic and does
    # not validate exactly is rejected whole (split_layout returns None).
    LAYOUT_MAGIC = b"TEDEditLayout"
    LAYOUT_VERSION = 2
    LAYOUT_HEADER = struct.Struct("<BBII")     # version, flag, length, crc32
    prefabs_placed = False
    restoring_state = False
    # The budget readout (X6): its text and tooltip, "" without a map.
    budget_changed = Signal(str, str)

    def layout_snapshot(self, version):
        """The window's dock layout with the Prefabs placed flag."""
        payload = bytes(super().saveState(version))
        header = self.LAYOUT_HEADER.pack(self.LAYOUT_VERSION, int(bool(self.prefabs_placed)),
                                         len(payload), zlib.crc32(payload))
        return QByteArray(self.LAYOUT_MAGIC + header + payload)

    @classmethod
    def split_layout(cls, data):
        """(placed, Qt state) of a stored layout. A plain Qt state (saved
        before the flag existed, or by saveState) carries no flag: (False,
        it). An envelope that does not validate (version, a flag other than
        0 or 1, a length or CRC-32 that does not match the payload, a
        truncation anywhere) is None: restore nothing."""
        raw, magic = bytes(data), cls.LAYOUT_MAGIC
        if not raw.startswith(magic):
            return False, QByteArray(raw)
        head = cls.LAYOUT_HEADER
        if len(raw) < len(magic) + head.size:
            return None
        version, flag, length, crc = head.unpack_from(raw, len(magic))
        payload = raw[len(magic) + head.size:]
        if (version != cls.LAYOUT_VERSION or flag not in (0, 1) or length != len(payload)
                or crc != zlib.crc32(payload)):
            return None
        return bool(flag), QByteArray(payload)

    def restoreState(self, state, version=0):
        """Every layout restore (startup, a shell's restore_layout, a
        rollback) comes here. A dock the layout shows during the restore is
        the layout's; a successful restore takes the layout's placed flag.
        An envelope that does not validate is refused before Qt sees it:
        the live layout and flag stay."""
        split = self.split_layout(state)
        if split is None:
            return False
        placed, state = split
        self.restoring_state = True
        try:
            restored = super().restoreState(state, version)
        finally:
            self.restoring_state = False
        if restored:
            self.prefabs_placed = placed
        return restored

    def createPopupMenu(self):
        menu = super().createPopupMenu()
        if menu is not None:
            active = {dock.toggleViewAction() for dock in self.shell.docks.values()}
            # Qt includes hidden child docks in its default menu, even when
            # their shell is parked (or retired pending DeferredDelete).
            from PySide6.QtWidgets import QDockWidget
            for dock in self.findChildren(QDockWidget):
                if dock.toggleViewAction() not in active:
                    menu.removeAction(dock.toggleViewAction())
        return menu

    def _dock(self, name):
        shell = self.__dict__.get("shell")
        return None if shell is None else shell.docks.get(name)

    def _built_dock(self, name: str) -> QDockWidget | None:
        dock: QDockWidget | None = self._dock(name)
        if dock is not None and not getattr(dock, "is_built", True):
            return None
        return dock

    layers_dock = property(lambda self: self._dock("layers"))
    objects_dock = property(lambda self: self._dock("objects"))
    tools_dock = property(lambda self: self._dock("tools"))
    properties_dock = property(lambda self: self._dock("properties"))
    placement_dock = property(lambda self: self._dock("placement"))
    cinematics_dock = property(lambda self: self._dock("cinematics"))
    events_dock = property(lambda self: self._dock("events"))
    settings_dock = property(lambda self: self._dock("settings"))
    features_dock = property(lambda self: self._dock("features"))
    gameplay_dock = property(lambda self: self._dock("gameplay"))
    check_dock = property(lambda self: self._dock("check"))
    game_log_dock = property(lambda self: self._dock("game_log"))
    console_dock = property(lambda self: self._dock("console"))
    binder = property(lambda self: self.shell.binder)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Python's cyclic collector runs only on this thread while the window
        # is open, before any worker starts: a worker's collection could
        # destroy a dropped Qt object off the GUI thread (collector module).
        self._gui_collection_owner: int = collector.take_automatic_collection()
        gui_collection_owner: int = self._gui_collection_owner   # a local: the lambda must not keep the window alive
        self.destroyed.connect(lambda: collector.return_automatic_collection(gui_collection_owner))
        self._gui_collection_timer = QTimer(self)
        self._gui_collection_timer.setInterval(collector.GUI_COLLECTION_POLL_MS)
        self._gui_collection_timer.timeout.connect(collector.collect_due_generation)
        self._gui_collection_timer.start()
        self.resize(1100, 750)
        self.setAcceptDrops(True)
        self.settings = QSettings("tededit", "tededit")
        self.agent_bridge: AgentBridge | None = None
        self._agent_connected = False
        self._agent_tool_title = ""
        kernel.prepare_editor_modules()
        self.session = Session(self)
        self.model = None
        self.controllers = Controllers(self.session, host=self, prompts=QtPrompts(self))
        # Phase 7 W7: Test again's running part and the Game Log's source.
        self.test_loop = TestLoop(self)
        self._rasters = {}
        self._elevation_limits = None
        self._height_stale = False
        self.type_names = {}
        self.template_provider = TemplateProvider(None)
        self._track_selection = (-1, -1)
        self.game_data = self._game_root = None
        self._mods = ()
        self._loose_walks = LooseWalks()
        self.texture_catalog = None
        self._game_generation = self._map_generation = 0
        self._tasks = {}
        from ..thumbnails.cache import ThumbnailCache
        from ..thumbnails.manager import ThumbnailManager
        self.thumbnail_manager = ThumbnailManager(
            ThumbnailCache(), os.environ.get('TEDEDIT_THUMBNAIL_BACKEND', 'd3d'))
        self.thumbnail_manager.setParent(self)
        self.thumbnail_progress = (0, 0)
        self.thumbnail_manager.task_starter = self._start_thumbnail_task
        self._background_ready = Event()
        self._background_ready.set()
        self._queued_tasks = []
        self._tasks_held_since = None
        self._task_start_timer = QTimer(self)
        self._task_start_timer.setSingleShot(True)
        # The held tasks' fallback has its own timer, so the short start timer
        # stays free for every other task queued meanwhile.
        self._task_hold_timer = QTimer(self)
        self._task_hold_timer.setSingleShot(True)
        self._deferred_task_results = []
        self._task_delivery_timer = QTimer(self)
        self._task_delivery_timer.setSingleShot(True)
        # (manager generation, thumbnail sources) whose fingerprinting waits
        # for the open map's load (_map_loading).
        self._thumbnails_parked = None
        self._thumbnail_resume_timer = QTimer(self)
        self._thumbnail_resume_timer.setSingleShot(True)
        # Its own timer: the parked-thumbnail launch fallback above must
        # neither launch nor be cancelled by a stroke's or a map load's hold.
        # A stroke during a load replaces the load's hold with its own.
        self._thumbnail_hold_timer = QTimer(self)
        self._thumbnail_hold_timer.setSingleShot(True)
        self._map_load_overlay_timer = QTimer(self)
        self._map_load_overlay_timer.setSingleShot(True)
        # Set once the window accepts its close: no worker starts or reports after it.
        self._closed = False
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._object_asset_cache = None
        self._particle_asset_cache = None
        self._feature_textures_requested = None
        self._slot_thumbnails_requested = None
        self._feature_composite_serial = 0
        self._feature_composite_signature = None
        self._feature_composite = None
        self._terrain_dirty = True
        self.terrain_view = None
        self.renderer_failure = ""
        self._terrain_failure_message = ""
        self._terrain_failure_timer = QTimer(self)
        self._terrain_failure_timer.setSingleShot(True)
        self.tabs = QTabWidget(self)
        self.view = MapView(self)
        self.view.objects_controller = self.controllers.objects
        self.view.pending_track = self.controllers.tracks.pending
        self.view.pending_track_edited = self.controllers.tracks.pending_edited
        pages = {WORKSPACE_2D: self.view, WORKSPACE_3D: QLabel("Select this tab to load the 3D terrain view.")}
        for workspace in WORKSPACE_ORDER:
            self.tabs.addTab(pages[workspace], WORKSPACE_TITLES[workspace])
        # The window starts on the 2D Map: the 3D view is created when first
        # shown (apply_saved_interface shows it for Legacy at startup, LC-D7).
        self.tabs.setCurrentWidget(self.view)
        self.title_separator = TITLE_SEPARATOR
        # (x, y, z) of the last cursor readout, for Legacy's 3D Hit pane.
        self._readout_hit: tuple[float, float, float] | None = None
        # Legacy's top-level window reconciler (classic/style.py TopLevels),
        # made at the first Legacy mount and kept across rebuilt Legacy shells.
        self.classic_top_levels: "TopLevels | None" = None
        self.view_host = ViewHost(self, self.tabs)
        self.command_dispatcher = CommandDispatcher(self)
        self.cancel_track_shortcut = QShortcut(QKeySequence("Escape"), self)
        self.cancel_track_shortcut.setEnabled(False)
        self.shell = None
        self._shell_refresh_depth = 0
        self._shell_refresh_tokens = []
        self._shell_refresh_anonymous = []
        self._shell_refresh_notifications = 0
        self._shell_refresh_actions = 0
        self._actions_requested = self._object_actions_requested = False
        self._shell_refresh_timer = QTimer(self)
        self._shell_refresh_timer.setSingleShot(True)
        # The chrome (actions, Properties, controllers, bindings) refreshes
        # once per event-loop turn, and after an open stroke closes.
        self._chrome_pending = set()
        self._chrome_timer = QTimer(self)
        self._chrome_timer.setSingleShot(True)
        self._object_types = None
        self._tool_view_keys = {}
        # "mask_draw": a family's mask polygon gesture starts or ends (row 1.7).
        for name, keys in (("height", (*BRUSH_SETTINGS, *TIP_VIEW_KEYS, "mask_draw")),
                           ("texture", ("shape", "radius", "strength", "falloff", "slot", "mode", "mask_draw")),
                           ("passability", ("shape", "radius", "code", "mode", "mask_draw"))):
            controller = getattr(self.controllers, name)
            self._tool_view_keys[controller] = keys
        self._generator_windows = {}     # kind -> its open Erosion or Auto-paint window (built at first use)
        self._batch_dialog = None        # the modeless Batch dialog (M12), built at first use
        self._macro_actions = []         # Tools > Macros' snippet entries, rebuilt on aboutToShow
        self._range_radii = {}           # _range_context identity + (CRC,) -> range radius or None (X8)
        # View > Grid (X8): the 3D mesh is rebuilt at idle, never in a stroke.
        self._grid_dirty, self._grid_scheduled, self._grid_used = True, False, None
        # The reference image (X8): its 3D drape is rebuilt at idle, never in a stroke.
        self._reference_dirty, self._reference_scheduled, self._reference_key = True, False, None
        self.progress = QLabel()
        self.statusBar().addPermanentWidget(self.progress)
        self.object_status = QLabel(self)
        self.object_status.setObjectName("objectStatus")
        self.statusBar().addPermanentWidget(self.object_status)
        # The budget readout (X6): objects, decals, zones, tracks and lights.
        self.budget_status = QLabel(self)
        self.budget_status.setObjectName("budgetStatus")
        self.statusBar().addPermanentWidget(self.budget_status)
        self._budget = None
        self._budget_scheduled = False
        # D11 and D16 (Decision 12): draw calls and frame time of the shown 3D
        # view, polled at 4 Hz while one is shown, and the held modifiers.
        self.render_status = QLabel(self)
        self.render_status.setObjectName("renderStatus")
        self.render_status.setToolTip("Draw calls and frame time of the 3D view")
        self.statusBar().addPermanentWidget(self.render_status)
        self.modifier_status = QLabel(self)
        self.modifier_status.setObjectName("modifierStatus")
        self.modifier_status.setToolTip("Modifier keys held while the viewport has focus")
        self.statusBar().addPermanentWidget(self.modifier_status)
        self.render_stats_timer = QTimer(self)
        self.render_stats_timer.setInterval(RENDER_STATS_MS)
        self._view_move_pending = False   # _view_moved re-checks view-reading commands once a turn
        self._update_object_status()
        self.autosave = AutosaveStore()
        self.autosave_failure = ""
        self._autosave_revision = 0
        self._autosaved_revision = None
        self._autosave_task = None
        self._autosave_running = set()
        self._autosave_serial = 0
        self.autosave_timer = QTimer(self)
        # The "blocked by" readout's index is built once the cursor rests,
        # never inside a move or a drag (X2; about 7 ms on the real map).
        self._blocker_timer = QTimer(self)
        self._blocker_timer.setSingleShot(True)
        self._blocker_timer.setInterval(BLOCKER_IDLE_MS)
        # The latest cursor position of a drag whose readout is not shown yet.
        self._pending_readout_point: tuple[float, float] | None = None
        self._readout_timer = QTimer(self)
        self._readout_timer.setSingleShot(True)
        self._readout_timer.setInterval(READOUT_DRAG_INTERVAL_MS)
        # Freezes the heap once edits go quiet (collector.settle).
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        # The periodic full sweep waits for a long idle (collector.idle_sweep).
        self._idle_sweep_timer = QTimer(self)
        self._idle_sweep_timer.setSingleShot(True)
        self._input_watch = InputWatch(self)   # pointer and key input during the idle wait
        # An overdue sweep (collector.overdue_in_ms): edits never restart
        # this one, so editing that never pauses still reaches it.
        self._overdue_sweep_timer = QTimer(self)
        self._overdue_sweep_timer.setSingleShot(True)
        # Dropped undo entries a gesture or dialog held at the settle.
        self._release_timer = QTimer(self)
        self._release_timer.setSingleShot(True)
        # The whole-file checks local edits defer, run at real idle (RT3).
        self.idle_verifier = IdleVerifier(self)
        self._verification_reported = None
        # Legacy's persistent indicator (Modern shows its own in the context
        # bar, since it hides this status bar); both offer the replay.
        self.verification_status = QPushButton(VERIFICATION_INDICATOR)
        self.verification_status.setFlat(True)
        # A label's height: a taller status bar would shift the window's layout
        # (and the Modern goldens) even while the indicator is hidden.
        self.verification_status.setMaximumHeight(QLabel(VERIFICATION_INDICATOR).sizeHint().height())
        self.verification_status.setToolTip(VERIFICATION_TOOLTIP)
        self.verification_status.hide()
        self.statusBar().addPermanentWidget(self.verification_status)
        # Autosave that keeps deferring (AUTOSAVE_STRIKES cycles in a row)
        # warns until a write succeeds: it never stops in silence.
        self.autosave_warning = QLabel()
        self.autosave_warning.setObjectName("autosaveWarning")
        self.autosave_warning.hide()
        self.statusBar().addPermanentWidget(self.autosave_warning)
        self._autosave_deferred = 0
        # Before the connects: _prefab_armed_changed reads it from the first armed_changed on.
        self._warmed_prefab: tuple = ()
        self._connect_signals()
        self._make_menus()
        self._connect_menu_signals()
        # Before the first shell: the Legacy shell follows the switcher's transactions from its first mount.
        self.interface_switcher = InterfaceSwitcher(self)
        self._replace_shell("legacy")
        self._connect_shell_signals()
        self.renderer_recovery = RendererRecovery(self)
        self._load_template_setting()
        self._restore_layout()
        self.statusBar().showMessage("Open a .ted map")
        self._request_actions()
        self.flush_chrome()          # the window opens with its chrome in step
        self._find_game()
        call_later(0, self, self._warm_chrome_glyphs)
        call_later(0, self, self._warm_open_modules)
        call_later(0, self, self._prepare_first_switch)
        call_later(0, self, self.controllers.prefabs.reload)
        # The profile library (X6) too: a combo change never reads the file.
        call_later(0, self, self.controllers.profiles.load_library)
        # So are the brush presets (X8).
        call_later(0, self, self.controllers.presets.load_library)
        # And the type favourites (X8).
        call_later(0, self, self.controllers.favourites.load_library)
        if self.settings.value("agentBridge", False, type=bool):
            self.set_agent_bridge(True)

    # -- signal wiring ---------------------------------------------------------------------
    # Every signal of an object that lives as long as the window is connected in the
    # _connect_* methods below, called from __init__ only. Three call points, because Qt calls
    # a signal's slots in connection order: _connect_signals before the menus exist,
    # _connect_menu_signals once their actions do, _connect_shell_signals once the first shell
    # has connected its own slots. Exceptions: the collector hand-off at the top of __init__,
    # and objects made later (menu actions, dialogs, background tasks, the 3D view, the agent
    # bridge), whose signals are connected where they are made.

    def _connect_signals(self) -> None:
        self._connect_background_signals()
        self._connect_timers()
        self._connect_map_view_signals()
        self._connect_controller_signals()
        self._connect_session_signals()
        self._connect_view_host_signals()

    def _connect_background_signals(self) -> None:
        for controller in self.controllers.all():
            controller.status.connect(self._controller_status)
        self.test_loop.reported.connect(self._test_loop_changed)
        self.thumbnail_manager.progress.connect(self._thumbnail_progress_changed)
        self.thumbnail_manager.status.connect(self._controller_status)
        self.destroyed.connect(self._background_ready.set)
        self.idle_verifier.finished.connect(self._sync_verification)
        self.verification_status.clicked.connect(self.request_replay)

    def _connect_timers(self) -> None:
        self._task_start_timer.timeout.connect(self._start_queued_tasks)
        self._task_hold_timer.timeout.connect(self._hold_expired)
        self._task_delivery_timer.timeout.connect(self._deliver_task_results)
        self._thumbnail_resume_timer.timeout.connect(self._launch_parked_thumbnails)
        self._thumbnail_hold_timer.timeout.connect(self._on_thumbnail_hold_timer_timeout)
        self._map_load_overlay_timer.timeout.connect(self._on_map_load_overlay_timer_timeout)
        self._terrain_failure_timer.timeout.connect(self._deliver_terrain_failure)
        self._shell_refresh_timer.timeout.connect(self._drain_shell_refresh)
        self._chrome_timer.timeout.connect(self._run_chrome)
        self.render_stats_timer.timeout.connect(self._poll_render_stats)
        self.autosave_timer.timeout.connect(self.autosave_now)
        self._blocker_timer.timeout.connect(self._build_blocker_index)
        self._readout_timer.timeout.connect(self._show_pending_readout)
        self._settle_timer.timeout.connect(self._settled)
        self._idle_sweep_timer.timeout.connect(self._idle_sweep)
        self._overdue_sweep_timer.timeout.connect(self._overdue_sweep)
        self._release_timer.timeout.connect(self._release_dropped)

    def _connect_map_view_signals(self) -> None:
        """The 2D map's input requests. Runs before _connect_controller_signals: the
        view's object visibility setters hear hidden_changed before the status bar does."""
        view: MapView = self.view
        view.centre_camera_requested.connect(self.controllers.camera.centre_on)
        view.terrain_pick_requested.connect(self._terrain_pick)
        view.brush_wheel_requested.connect(self._brush_wheel)
        view.feature_selected.connect(self._select_feature)
        view.decal_place_requested.connect(self._place_decal)
        view.decal_move_requested.connect(self._move_decal)
        view.decal_select_requested.connect(self._select_decal)
        self.cancel_track_shortcut.activated.connect(self._cancel_track)
        view.track_point_requested.connect(self._track_point)
        view.track_placement_changed.connect(self._track_placement_changed)
        view.zone_cells_requested.connect(self._zone_cells)
        view.zone_connect_requested.connect(self._zone_connect)
        view.zone_centre_requested.connect(self._zone_centre)
        view.zone_ctrl_requested.connect(self._zone_ctrl)
        view.selection_changed.connect(self.controllers.objects.select)
        self._bind_object_visibility(view)
        view.cursor_moved.connect(self.update_readout)
        view.stroke_started.connect(self._begin_stroke)
        view.original_stroke_started.connect(self._begin_stroke)
        view.original_repeat_requested.connect(self.controllers.strokes.hold)
        view.stroke_moved.connect(self._move_stroke)
        view.stroke_finished.connect(self._end_stroke)
        view.brush_resize_requested.connect(self._resize_brush)
        view.object_drag_started.connect(self._begin_object_drag)
        view.object_drag_moved.connect(self._move_object_drag)
        view.object_drag_finished.connect(self._end_stroke)
        view.place_requested.connect(self._place_object)
        view.placement_preview_requested.connect(self._preview_placement)
        view.placement_gesture_requested.connect(self._place_gesture)
        view.rotation_requested.connect(self.rotate_selected)
        for bar in (view.horizontalScrollBar(), view.verticalScrollBar()):
            bar.valueChanged.connect(self._view_moved)
            bar.rangeChanged.connect(self._view_moved)

    def _connect_controller_signals(self) -> None:
        controllers: Controllers = self.controllers
        controllers.cinematics.updated.connect(self._update_cinematic)
        controllers.events.updated.connect(self._update_replay)
        controllers.view.changed.connect(self._view_setting_changed)
        controllers.decals.selection_changed.connect(self.view.set_decal_selection)
        controllers.tracks.pending_changed.connect(self.view.sync_pending_track)
        controllers.measure.points_changed.connect(self._measure_changed)
        controllers.zones.changed.connect(self._zone_setting_changed)
        controllers.zones.record_loaded.connect(self._push_zones)
        controllers.session_controller.changed.connect(self._session_setting_changed)
        for controller in self._tool_view_keys:
            controller.changed.connect(self._tool_view_setting_changed)
        controllers.zones.changed.connect(self._zone_mode_setting_changed)
        controllers.overlays.slope_changed.connect(self._push_slope)
        controllers.overlays.footprints_changed.connect(self._push_footprints)
        controllers.overlays.openness_changed.connect(self._push_tints)
        controllers.overlays.symmetry_changed.connect(self._push_tints)
        controllers.overlays.checkpoint_changed.connect(self._push_tints)
        controllers.generators.preview_changed.connect(self._push_generators)
        controllers.objects.changed.connect(self._object_setting_changed)
        # The tactical preview (M11, Decision 9): its footprint in 2D; its viewport
        # shape comes from the 3D pane (_connect_view_host_signals).
        controllers.tactical.footprint_changed.connect(self._push_tactical)
        controllers.session_controller.changed.connect(self._sync_modifier_status)
        controllers.objects.readout_changed.connect(self._update_object_status)
        controllers.objects.hidden_changed.connect(self._update_object_status)
        controllers.objects.hidden_changed.connect(self._push_ranges)
        controllers.objects.draft_members_changed.connect(self._push_ranges)
        for controller in controllers.all():
            controller.colour_override.connect(self._colour_override)   # live colour preview (I11)

    def _connect_session_signals(self) -> None:
        self.session.selection_changed.connect(self._set_selection)
        self.session.selection_changed.connect(self._update_object_status)
        self.session.document_edited.connect(self._budget_edited)
        self.session.document_replaced.connect(self._budget_replaced)

    def _connect_view_host_signals(self) -> None:
        """Commands that read the view (Place at view centre) re-check once a turn after it
        moves: 3D navigation and look-through playback (the effective camera), a view switch
        or resize; the 2D scroll bars are connected with the map view."""
        self.tabs.currentChanged.connect(self._tab_changed)
        self.view_host.viewport_changed.connect(self._sync_render_poll)
        self.view_host.viewport_changed.connect(self.controllers.tactical.viewport_changed)
        self.view_host.camera_changed.connect(self._view_moved)
        self.view_host.viewport_changed.connect(self._view_moved)

    def _connect_menu_signals(self) -> None:
        """Controller changes that the menus' checkable actions follow."""
        controllers: Controllers = self.controllers
        controllers.session_controller.changed.connect(self._sync_recompute_lighting)
        controllers.favourites.availability_changed.connect(self._sync_favourite_commands)
        controllers.presets.availability_changed.connect(self._sync_preset_commands)
        controllers.view.changed.connect(self._on_original_limits_changed)
        controllers.view.changed.connect(self._sync_key_hints)
        controllers.camera.changed.connect(self._sync_camera_mode)
        controllers.tactical.state_changed.connect(self._sync_tactical)
        controllers.reference.image_changed.connect(self._reference_changed)
        controllers.view.changed.connect(self._grid_setting_changed)
        controllers.profiles.library_changed.connect(self._sync_profiles_menu)
        controllers.profiles.changed.connect(self._sync_profile_checks)

    def _connect_shell_signals(self) -> None:
        self.interface_switcher.finished.connect(self._schedule_task_delivery)
        self.interface_switcher.finished.connect(self._schedule_task_starts)
        # Undo and Redo act on the last edited document (Session.target); the
        # map's own edits already refresh the actions through _document_changed.
        self.session.target_changed.connect(self._undo_target_changed)
        self.session.history_changed.connect(self._sequence_history_changed)
        self.session.document_edited.connect(self._sequence_history_changed)
        self.interface_switcher.finished.connect(self._refresh_viewport_commands)
        self.interface_switcher.finished.connect(self._on_interface_switcher_finished)
        # A newly armed prefab and the backdrop helper's ghost type load their 3D assets at idle (X5, M9).
        self.controllers.prefabs.armed_changed.connect(self._prefab_armed_changed)
        self.controllers.backdrop.ghost_changed.connect(self._backdrop_ghost_changed)

    def toggle_agent_bridge(self) -> None:
        self.set_agent_bridge(not self.settings.value("agentBridge", False, type=bool))

    def set_up_agent(self) -> None:
        from ..agent.register_clients import installed_server_executable, production_roaming_root
        from .agent_setup_dialog import AgentSetupDialog

        executable: Path = installed_server_executable()
        AgentSetupDialog(self, exe=executable, config_root=Path.home(),
                         roaming_root=production_roaming_root()).exec()

    def set_agent_bridge(self, enabled: bool) -> None:
        from .agent_bridge import AgentBridge
        from ..agent.registry import AgentToolError

        if enabled:
            if self.agent_bridge is None:
                self.agent_bridge = AgentBridge(self)
                self._register_agent_bridge_handlers()
            try:
                self.agent_bridge.start()
            except (AgentToolError, OSError) as error:
                self.settings.setValue("agentBridge", False)
                self.agent_bridge_action.setChecked(False)
                self.statusBar().showMessage(f"Agent bridge unavailable: {error}")
                return
        elif self.agent_bridge is not None:
            self.agent_bridge.stop()
        self.settings.setValue("agentBridge", enabled)
        self.agent_bridge_action.setChecked(enabled)

    def _register_agent_bridge_handlers(self) -> None:
        bridge: AgentBridge = self.agent_bridge
        bridge.agent_connected.connect(self._on_agent_bridge_connected)
        bridge.agent_disconnected.connect(self._on_agent_bridge_disconnected)
        bridge.agent_call_started.connect(self._on_agent_bridge_call_started)
        bridge.agent_call_finished.connect(self._on_agent_bridge_call_finished)

    def stop_agent(self) -> None:
        self.set_agent_bridge(False)

    def _refresh_agent_indicators(self) -> None:
        from .agent_indicator import AgentIndicator

        for indicator in self.findChildren(AgentIndicator):
            indicator.refresh()

    def _on_agent_bridge_connected(self) -> None:
        self._agent_connected = True
        self._refresh_agent_indicators()

    def _on_agent_bridge_disconnected(self) -> None:
        self._agent_connected = False
        self._agent_tool_title = ""
        self._refresh_agent_indicators()

    def _on_agent_bridge_call_started(self, title: str) -> None:
        self._agent_tool_title = title
        self._refresh_agent_indicators()

    def _on_agent_bridge_call_finished(self, _title: str) -> None:
        self._agent_tool_title = ""
        self._refresh_agent_indicators()

    def _prefab_armed_changed(self, armed):
        """A newly armed prefab's ghost assets and footprints load at idle
        (X5), so the first move after arming draws warm."""
        crcs = self.controllers.prefabs.armed_crcs() if armed else ()
        if crcs and crcs != self._warmed_prefab:
            call_later(0, self, self._warm_prefab)

    def _backdrop_ghost_changed(self):
        if self.controllers.backdrop.ghost:
            call_later(0, self, self._request_object_assets)

    def _warm_prefab(self):
        crcs = self.controllers.prefabs.armed_crcs()
        if not crcs:
            return
        self._warmed_prefab = crcs
        self._request_object_assets()
        warm = getattr(self.terrain_view, "warm_ghost_types", None)
        if callable(warm):
            warm(crcs)
        document = self.document
        if document is not None and getattr(document, "kind", None) == "land":
            missing = self._uncached_footprints(set(crcs))
            if missing:
                self._resolve_footprints(missing)

    def prefab_thumbnail(self, ids):
        """PNG bytes of the 2D map over the objects ``ids`` (their box grown
        by 40 world units, squared), THUMBNAIL pixels square; None without a
        2D view."""
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF
        from PySide6.QtGui import QImage, QPainter
        from ..prefabs import THUMBNAIL
        view, document = getattr(self, "view", None), self.document
        if view is None or document is None or not ids or view.scene() is None:
            return None
        objects = [document.object(oid) for oid in ids]
        xs = [o.position[0] for o in objects]
        ys = [o.position[1] for o in objects]
        side = max(max(xs) - min(xs), max(ys) - min(ys)) + 80.0
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        source = QRectF((cx - side / 2) / 20, -(cy + side / 2) / 20, side / 20, side / 20)
        image = QImage(THUMBNAIL, THUMBNAIL, QImage.Format.Format_ARGB32)
        image.fill(0xff1d232c)
        painter = QPainter(image)
        view.scene().render(painter, QRectF(0, 0, THUMBNAIL, THUMBNAIL), source)
        painter.end()
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "PNG")
        buffer.close()
        return bytes(data)

    def _prepare_first_switch(self):
        """Idle work that keeps first-switch costs out of the transaction: the
        parked Modern shell, and the wrappers the current shell's park walks."""
        if self._closed or self.shell is None or self.interface_switcher.pending is not None:
            return
        self._prebuild_modern()
        self.shell.prepare_park()

    def _prebuild_modern(self):
        """Build the Modern shell parked, while idle.

        Constructing Modern's chrome is most of what the first switch costs
        over later ones. Built here and parked unbound, the switcher takes it
        like a shell an earlier switch parked, then binds it fully."""
        switcher = self.interface_switcher
        if (self._closed or self.shell is None or self.shell.name != "legacy" or switcher.pending is not None
                or "modern" in switcher.parked):
            return
        shell = None
        try:
            shell = shell_class("modern")(self)
            shell.binder.deferred = True
            shell.build()
            shell.prewarm()
            switcher._park(shell)
        except Exception:
            # The first switch builds it again and reports the failure itself.
            if shell is not None and switcher.parked.get("modern") is not shell:
                shell.retire()

    def _warm_chrome_glyphs(self):
        """Resolve the Modern chrome's symbol glyphs once, while idle.

        The UI font lacks the arrows and diamond the Modern chrome draws, and
        the first text layout using one loads a fallback font: 120-230 ms
        natively. Paid here, it stays out of the first switch to Modern."""
        from PySide6.QtGui import QFontMetrics
        QFontMetrics(self.font()).horizontalAdvance("▾▸◇")

    def _warm_open_modules(self) -> None:
        kernel.prepare_open_modules()

    def _warm_slope_rule(self):
        """Build the slope rule's kernel table while idle after a land map is
        shown: since Phase 7 the 3D readout runs on every move, and its first
        call would otherwise pay ~24 ms inside a timed drag."""
        from .. import slope_rule
        try:
            slope_rule.warm()
        except Exception:
            pass   # the first readout reports a missing kernel itself
        # The "blocked by" readout's module (X2): its first import compiles
        # and builds dataclasses, ~3 ms that would land in the first hover
        # or a timed drag's first move.
        from .. import blockers  # noqa: F401

    @property
    def document(self):
        """The map document; the session owns it."""
        return self.session.documents["map"]

    @document.setter
    def document(self, value):
        # A temporary stand-in (tests use one) is stored without the session's
        # change listener; real documents go through show_document().
        self.session.documents["map"] = value

    @property
    def _selection_order(self):
        return list(self.session.selection)

    @_selection_order.setter
    def _selection_order(self, ids):
        self.session.set_selection(ids)

    @property
    def object_clipboard(self):
        return self.controllers.objects.clipboard

    @object_clipboard.setter
    def object_clipboard(self, entries):
        self.controllers.objects.clipboard = entries

    def _thumbnail_progress_changed(self, done: int, total: int) -> None:
        self.thumbnail_progress = done, total
        if self.shell.name == "legacy" and done < total:
            self.shell.status.show_progress(f"Thumbnails: {done} / {total}")

    def _colour_override(self, field, rgb):
        """Route a live colour preview to the 3D view that is live now (I11)."""
        view = self.terrain_view
        apply = getattr(view, "set_colour_override", None) if view is not None else None
        if callable(apply):
            apply(field, rgb)

    def _sync_modifier_status(self, name):
        if name == "modifiers":
            self.modifier_status.setText(self.controllers.session_controller.get("modifiers"))

    def _sync_render_poll(self, *_):
        """Poll the 3D view's frame statistics while one is shown; stop and
        clear the readout otherwise (D11)."""
        if self.view_host.three_d_active() and self.terrain_view is not None:
            if not self.render_stats_timer.isActive():
                self.render_stats_timer.start()
            self._poll_render_stats()
        else:
            self.render_stats_timer.stop()
            self._show_render_stats("")

    def _poll_render_stats(self):
        view = self.terrain_view
        if not self.view_host.three_d_active() or view is None:
            self._sync_render_poll()
            return
        stats = getattr(view, "frame_stats", None)
        if not callable(stats) or getattr(view, "rendering_suspended", False):
            self._show_render_stats("")      # a view without statistics, or one that is not rendering
            return
        draws, milliseconds = stats()
        self._show_render_stats(f"{int(draws)} draws · {milliseconds:.1f} ms")

    def _show_render_stats(self, text):
        if self.render_status.text() != text:
            self.render_status.setText(text)
        status = getattr(self.shell, "status", None)
        if status is not None and hasattr(status, "set_segment"):
            status.set_segment("render", text)

    # -- the budget readout (X6) ------------------------------------------------

    def budget(self):
        """The Budget shown, None before the first update."""
        return self._budget

    def cached_light_counts(self, crcs):
        """({crc: lights}, missing) from the loaded object models, or None
        without an object-asset cache; never waits for a running load."""
        cache = getattr(self, "_object_asset_cache", None)
        document = self.document
        if cache is None or document is None:
            return None
        from ..d3d.objects import type_light_counts
        return type_light_counts(cache, document.kind, crcs)

    def schedule_budget(self):
        """Update the budget at idle, once however many requests arrive."""
        if not self._budget_scheduled:
            self._budget_scheduled = True
            call_later(0, self, self.update_budget)

    def _budget_edited(self, kind, document):
        if kind != "map" or document is not self.document:
            return
        change = getattr(document, "change", None)
        if change is not None and (change.stroke_active
                                   or not (change.full or change.objects or change.families)):
            return
        self.schedule_budget()

    def _budget_replaced(self, kind, _document):
        if kind == "map":
            self.schedule_budget()

    def update_budget(self):
        from .. import budget
        self._budget_scheduled = False
        document = self.document
        if document is None:
            self._budget = None
            text = tooltip = ""
        else:
            lights = self.cached_light_counts({o.type_crc for o in document.objects})
            self._budget = budget.count(document, lights)
            text, tooltip = self._budget.text, self._budget.tooltip
        if self.budget_status.text() != text:
            self.budget_status.setText(text)
        self.budget_status.setToolTip(tooltip)
        self.budget_changed.emit(text, tooltip)

    def _update_object_status(self, *_):
        c = self.controllers.objects
        ruler = c.ruler_text()
        previous = getattr(self, "_last_ruler_text", "")
        if previous and previous != ruler and self.statusBar().currentMessage() == previous:
            self.statusBar().clearMessage()
        self._last_ruler_text = ruler
        self.object_status.setText(" | ".join(filter(None, (c.hover_text(c.hovered_id), c.count_text(), ruler))))

    def open_thumbnail_settings(self):
        from PySide6.QtWidgets import QVBoxLayout
        from .settings_thumbnails import ThumbnailSettingsPage
        if not hasattr(self, "thumbnail_settings_dialog"):
            self.thumbnail_settings_dialog = QDialog(self)
            self.thumbnail_settings_dialog.setWindowTitle("Settings > Thumbnails")
            self.thumbnail_settings_page = ThumbnailSettingsPage(self, self.thumbnail_settings_dialog)
            layout = QVBoxLayout(self.thumbnail_settings_dialog)
            layout.addWidget(self.thumbnail_settings_page)
            self.thumbnail_settings_dialog.resize(640, 360)
            from .theme import apply_theme
            apply_theme(self.thumbnail_settings_dialog)
        else:
            from .theme import apply_theme, default_variant
            if self.thumbnail_settings_dialog.property("tedThemeVariant") != default_variant():
                apply_theme(self.thumbnail_settings_dialog, default_variant(), independent=True)   # re-shown after a theme change made from Legacy
        self.thumbnail_settings_page.refresh()
        self.thumbnail_settings_dialog.show()
        self.thumbnail_settings_dialog.raise_()
        return True

    def rebuild_thumbnails(self):
        if QMessageBox.question(self, "Rebuild Thumbnails",
                "Regenerate every thumbnail, including successful and failed cards?") != QMessageBox.Yes:
            return False
        self.thumbnail_manager.rebuild()
        return True

    def _controller_status(self, level, text):
        # "notice" failures stay in the owning panel, as Legacy shows them today.
        if text and level in ("info", "warning", "error"):
            self.statusBar().showMessage(text)

    def _deliver_terrain_failure(self):
        self._terrain_failed(self._terrain_failure_message)

    def _on_original_limits_toggled(self, checked: bool) -> None:
        self.controllers.view.set("original_limits", checked)

    def _on_original_limits_changed(self, name: str) -> None:
        if name == "original_limits":
            self.original_limits_action.setChecked(self.controllers.view.get(name))

    def _view_setting_changed(self, name: str) -> None:
        if name == OUTSIDE_DIM_SETTING:
            self._sync_outside_dim()
            return
        self.update_layers()

    def _on_outside_dim_action_triggered(self, checked: bool) -> None:
        self.controllers.view.set(OUTSIDE_DIM_SETTING, checked)
        self._sync_outside_dim()

    def _sync_outside_dim(self) -> None:
        controller = self.controllers.view
        visible: bool = bool(controller.get(OUTSIDE_DIM_SETTING))
        self.outside_dim_action.setChecked(visible)
        self.outside_dim_action.setEnabled(controller.layer_available("outside_dim"))
        layer_menu = getattr(self.shell, "layer_menu", None)
        if layer_menu is not None:
            layer_menu.refresh()
        self.view.set_outside_dim_visible(visible)
        setter: Callable[[bool], None] | None = getattr(
            self.terrain_view, "set_outside_dim_visible", None
        )
        if callable(setter):
            setter(visible)

    def _zone_setting_changed(self, name):
        if name in ("brush", "cell_radius"):
            self._zone_brush_changed()

    def _tool_view_setting_changed(self, key):
        if key in self._tool_view_keys[self.sender()]:
            self._sync_tool_views()

    def _zone_mode_setting_changed(self, name):
        if name == "zone_mode":
            self._zone_mode_changed(self.controllers.zones.get("zone_mode"))

    def _object_setting_changed(self, name):
        if name in ("placement_type", "spacing", "cell_snap"):
            self._request_object_actions()
        if name == "placement_type":
            self._request_object_assets()

    def _resize_brush(self, direction):
        self.command_dispatcher.dispatch("brush.smaller" if direction < 0 else "brush.larger")

    def _set_recompute_lighting(self, checked):
        self.controllers.session_controller.set("recompute_lighting", checked)

    def _sync_recompute_lighting(self, name):
        if name == "recompute_lighting":
            self.lighting_action.setChecked(self.controllers.session_controller.get(name))

    def _delete_decal(self, _checked=False):
        self._feature_command("decals", "delete")

    def _set_key_hints(self, checked):
        self.controllers.view.set("key_hints", checked)

    def _sync_key_hints(self, name):
        if name == "key_hints":
            self.key_hints_action.setChecked(self.controllers.view.get(name))

    # -- Grid and compass (Phase 8 X8) ---------------------------------------

    def _choose_grid(self):
        action = self.sender()
        if action is not None:
            self.controllers.view.set("grid", action.data())
        self._sync_grid_actions()       # a refused mode is unchecked again

    def _set_compass(self, checked):
        if self.controllers.view.get("compass") != checked:
            self.controllers.view.set("compass", checked)
        self._sync_grid_actions()

    def _sync_grid_actions(self) -> None:
        view = self.controllers.view
        land = self._grid_land()
        mode = view.get("grid")
        reason: str = view.applicability("grid").reason
        for key, action in self.grid_actions.items():
            action.setChecked(key == mode)
            action.setEnabled(land)
            self._show_gate_reason(action, "" if land else reason)
        with QSignalBlocker(self.compass_action):
            self.compass_action.setChecked(bool(view.get("compass")))

    def _grid_setting_changed(self, name):
        """update_layers (every view setting) pushed the 2D step and the
        compass already; a new step also rebuilds the 3D mesh at idle."""
        if name in ("grid", "grid_units"):
            self._grid_dirty = True
            self._schedule_grid()
        if name in ("grid", "grid_units", "compass"):
            self._sync_grid_actions()

    def _grid_land(self):
        model = self.model
        return model is not None and model.kind == "land" and model.heights is not None

    _checkpoint_dialog = None

    def show_checkpoints(self):
        """Edit > Checkpoints...: Modern's History tab, or Legacy's dialog
        (non-modal, built at the first use under the Legacy shell's binder)."""
        shell = self.shell
        if shell is None:
            return False
        if shell.name == "modern":
            panel = shell.right_panel
            panel.tabs.setCurrentWidget(panel.history)
            return True
        dialog = self._checkpoint_dialog
        if dialog is None or dialog.binder is not shell.binder:
            self._drop_checkpoint_dialog()
            from .checkpoint_list import CheckpointDialog
            dialog = self._checkpoint_dialog = CheckpointDialog(self, shell.binder)
        dialog.show()
        dialog.raise_()
        return True

    def _drop_checkpoint_dialog(self):
        dialog, self._checkpoint_dialog = self._checkpoint_dialog, None
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()

    def ask_reference(self, placement):
        """Place reference image...: (x, y, scale, rotation, opacity percent),
        or None when cancelled."""
        from .view_dialogs import ReferenceDialog
        dialog = ReferenceDialog(placement, self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            return dialog.values()
        finally:
            dialog.deleteLater()

    def _reference_changed(self):
        placement = self.controllers.reference.placement()
        with QSignalBlocker(self.command_actions["reference.lock"]):
            self.command_actions["reference.lock"].setChecked(bool(placement is not None and placement.locked))
        self._push_reference()

    def _push_reference(self, *_):
        """The reference image to the 2D map now, and its 3D drape at idle
        when the image, the placement, the layer or the ground changed."""
        shown = self.controllers.reference.shown()
        visible = bool(self._layer_state("reference")[0])
        if shown is None or not visible:
            self.view.set_reference(None, None)
        else:
            self.view.set_reference(shown[0].image_2d, shown[1])
        key = (None, None) if shown is None or not visible else (id(shown[0]), shown[1])
        if key != self._reference_key:
            self._reference_key = key
            self._reference_dirty = True
        self._schedule_reference()

    def _schedule_reference(self):
        if self._reference_dirty and not self._reference_scheduled:
            self._reference_scheduled = True
            call_later(0, self, self._rebuild_reference)

    def _rebuild_reference(self):
        """The 3D drape from the latest heights and placement, at idle. An
        open stroke leaves it dirty: the stroke's close resumes it (_resume_after_stroke)."""
        self._reference_scheduled = False
        terrain, document = self.terrain_view, self.document
        if terrain is None or not hasattr(terrain, "set_reference"):
            return                      # stays dirty: the 3D view's creation pushes it
        history = getattr(document, "history", None)
        if history is not None and history.stroke is not None:
            return
        self._reference_dirty = False
        shown = self.controllers.reference.shown()
        if (shown is None or not self._layer_state("reference")[0] or document is None
                or document.heights is None):
            terrain.set_reference(None, None, None, 0.0)
            return
        decoded, placement = shown
        world = document.heights.astype(np.float64) * document.height_scale
        vertices, quads = reference_image.drape(world, placement)
        terrain.set_reference(decoded.rgba_3d, vertices, quads, placement.opacity)

    def ask_grid_units(self, units):
        """View > Grid > Custom grid...: the units, or None when cancelled."""
        from .view_dialogs import GridUnitsDialog
        dialog = GridUnitsDialog(units, self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            return dialog.units()
        finally:
            dialog.deleteLater()

    def grid_step_3d(self):
        """The step the 3D grid is drawn at (doubled over its segment cap)."""
        return self._grid_used

    def _push_grid(self, *_):
        """View > Grid and Compass (X8): the 2D step now, the 3D mesh at idle."""
        view = self.controllers.view
        step = (grid_lines.step_for(view.get("grid"), view.get("grid_units"))
                if self._grid_land() else None)
        self.view.set_grid(step)
        terrain = self.terrain_view
        if terrain is not None and hasattr(terrain, "set_compass"):
            terrain.set_compass(bool(view.get("compass")))
        self._schedule_grid()

    def _schedule_grid(self):
        if self._grid_dirty and not self._grid_scheduled:
            self._grid_scheduled = True
            call_later(0, self, self._rebuild_grid)

    def _rebuild_grid(self):
        """The 3D grid mesh from the latest heights, at idle, on the 3D view's
        own terrain triangles (terrain_surface). An open stroke leaves it
        dirty: the stroke's close resumes it (_resume_after_stroke)."""
        self._grid_scheduled = False
        terrain, document = self.terrain_view, self.document
        if terrain is None or not hasattr(terrain, "set_grid_lines"):
            return                      # stays dirty: the 3D view's creation pushes it
        history = getattr(document, "history", None)
        if history is not None and history.stroke is not None:
            return
        self._grid_dirty = False
        step = self.view.grid_step()
        if step is None or document is None or document.heights is None:
            self._grid_used = None
            terrain.set_grid_lines(None)
            return
        world = document.heights.astype(np.float64) * document.height_scale
        segments, self._grid_used = grid_lines.segments(world, step, surface=terrain_surface.of(terrain))
        terrain.set_grid_lines(segments)

    def _sync_camera_mode(self, name):
        if name == "mode":
            for mode, action in self.camera_mode_actions.items():
                action.setChecked(self.controllers.camera.get("mode") == mode)

    def _sync_tactical(self, *_):
        with QSignalBlocker(self.command_actions["tactical.preview"]):
            self.command_actions["tactical.preview"].setChecked(self.controllers.tactical.active())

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

    def _push_tactical(self, *_):
        """The tactical preview's view footprint in 2D (M11): hidden while it
        is off or has no polygon."""
        footprint = self.controllers.tactical.footprint()
        self.view.show_view_footprint(footprint.polygon if footprint is not None and footprint.polygon else None)

    def _choose_terrain_renderer(self, _checked=False):
        self.set_terrain_renderer(self.sender().data())

    def _choose_autosave_minutes(self, _checked=False):
        self.set_autosave_minutes(self.sender().data())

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

    def _on_interface_switcher_finished(self, _destination: str, _ok: bool, _message: str) -> None:
        from .viewport_input import ViewportInput

        # During the transaction Legacy returns the existing cursor to avoid
        # rasterisation in the timed path. Reapply once the active shell is final.
        for view in self.views():
            interaction: ViewportInput | None = getattr(view, "object_input", None) or getattr(view, "input", None)
            if isinstance(interaction, ViewportInput):
                interaction.refresh_cursor()

    def _refresh_viewport_commands(self, *_):
        # Shell binding can run while the renderer is suspended. Restore the
        # viewport shortcuts only after the transaction resumes the live view.
        for command_id in self.command_actions:
            _, command = self.controllers.registry.command(command_id)
            if command.scope == "viewport":
                self._sync_command(command_id)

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
        selected = self.settings.value("terrainRenderer", "OpenGL")
        for key, text in (("OpenGL", "OpenGL (approximate)"),
                          ("Direct3D9", "Direct3D 9 (game shaders, experimental)")):
            action = self._action(renderer_menu, text,
                                  self._choose_terrain_renderer)
            action.setData(key)
            action.setCheckable(True)
            self.renderer_group.addAction(action)
            action.setChecked(key == selected or key == "OpenGL" and selected not in ("OpenGL", "Direct3D9"))
            self.renderer_actions[key] = action
        self._command_action(settings_menu, "renderer.retry_3d")
        settings_interface = settings_menu.addMenu("Interface")
        settings_interface.addAction(self.command_actions["interface.legacy"])
        settings_interface.addAction(self.command_actions["interface.modern"])
        self.controllers.session_controller.set("renderer", selected if selected in ("OpenGL", "Direct3D9") else "OpenGL")
        variant = self.settings.value("themeVariant", "dark")
        self.controllers.session_controller.set("theme", variant if variant in ("dark", "light") else "dark")
        self._command_action(settings_menu, "settings.template_index")
        autosave_menu = settings_menu.addMenu("Autosave")
        self.autosave_actions = {}
        self.autosave_group = QActionGroup(self)
        self.autosave_group.setExclusive(True)
        for minutes in AUTOSAVE_MINUTES:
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
        self._command_action(None, "brush.smaller")
        self._command_action(None, "brush.larger")
        for command_id, (_, command) in self.controllers.registry.commands():
            if command_id not in self.command_actions and (command.shortcut or command_id.startswith("camera.")):
                self._command_action(None, command_id)


    def _alt_family_controller(self):
        from ..controllers.terrain import alt_family
        family = alt_family(self.view.object_tool)
        return self.controllers.by_id(family) if family else None

    def _terrain_pick(self, x, y):
        """The 2D Alt+click (P8-D10 a): the family's value under the cursor."""
        controller = self._alt_family_controller()
        if controller is not None:
            controller.pick(x, y)

    def _brush_wheel(self, notches, size):
        """The 2D Alt+wheel (P8-D10 b): strength, or size with Shift."""
        controller = self._alt_family_controller()
        if controller is not None:
            controller.wheel_adjust(notches, size)

    def _sync_favourite_commands(self):
        """Pin and Unpin follow the type to place and the library without a
        full action pass (choosing a type is a click)."""
        if not self._closed:
            for command_id in ("favourites.pin", "favourites.unpin"):
                self._sync_command(command_id)

    def _sync_preset_commands(self):
        """The presets commands follow the tool family and the library
        without a full action pass (a tool change is a click)."""
        if not self._closed:
            for command_id in ("presets.save", "presets.delete"):
                self._sync_command(command_id)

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

    def current_profile_values(self):
        """The live mod folder, game folder and test slot, as a profile named Default."""
        from ..profiles import DEFAULT, Profile
        settings = self.settings
        return Profile(DEFAULT, *(str(settings.value(key, "") or "")
                                  for key in ("modFolder", "gameFolder", "testGameSlot")))

    def apply_profile(self, profile):
        """Write a profile's values to QSettings (an empty one is removed)
        and reload the game data in the background. The caller checked its
        folders first (ProfileController.switch). set_game_folder bumps the
        game generation, so a catalogue still loading for an earlier switch
        is dropped."""
        settings = self.settings
        for key, value in (("modFolder", profile.mod_folder), ("gameFolder", profile.game_folder),
                           ("testGameSlot", profile.test_slot)):
            if value:
                settings.setValue(key, value)
            else:
                settings.remove(key)
        self.controllers.gameplay.mod_folder_changed()
        if profile.game_folder:
            self.set_game_folder(profile.game_folder)
        else:
            generation = self._game_generation
            self._find_game()
            if self._game_generation == generation:
                self.set_game_folder(None)     # no install found: the previous one's data must not stay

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
        self._opening()
        try:
            document = MapDocument.open(path)
        except Exception as exc:
            QMessageBox.critical(self, "Map load failed", error_message(exc))
            return False
        self.show_document(document, map_open=True)
        self._remember(path)
        if self.model.errors:
            details = "; ".join(f"{layer}: {message}" for layer, message in self.model.errors.items())
            warning: str = f"{self.controllers.view.notice} Some layers are unavailable. {details}"
            if self.shell.name == "modern":
                self.controllers.view.report("warning", warning)
            else:
                self.statusBar().showMessage(warning)
        return True

    def _opening(self):
        """Freeze the heap before a parse (collector.opening): the open's
        own collections skip what was built before it. The settle that
        sweeps it is armed now, so an open whose parse fails still reclaims
        what died frozen; a successful open restarts it."""
        collector.opening()
        self._settle_timer.start(collector.delay_ms())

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
        self._opening()
        try:
            document = MapDocument.open(doc.path)
        except Exception as exc:
            QMessageBox.critical(self, "Map load failed", error_message(exc))
            return False
        self.show_document(document, map_open=True)
        self.statusBar().showMessage("Reverted to the saved map")
        return True

    def _detach_document(self):
        self._hide_map_load_overlay()
        tactical = getattr(self.controllers, "tactical", None)
        if tactical is not None:
            tactical.end(False, "map switch")    # before leaving(): the old map's pose is never re-posed
        self.controllers.camera.leaving()
        self.controllers.end_stroke()
        for controller in self.controllers.all():     # a map replacement ends any live colour preview (I11)
            controller.cancel_colour_preview()
        self._selection_order = []
        self._track_selection = (-1, -1)
        self.view.clear_track_placement()
        self._configure_settings_panel(None)
        self._configure_features(None, False)
        self.controllers.zones.set("zone_mode", "")
        self.test_loop.map_replaced()     # no pending close or relaunch survives the map (W7)
        if self.document is not None and self._document_changed in self.document.callbacks:
            self.document.callbacks.remove(self._document_changed)
        hooks = getattr(self.document, "recovery_hooks", None)
        if hooks is not None and self._recovery_needed in hooks:
            hooks.remove(self._recovery_needed)
        self.session.set_document("map", None)

    def _commit_pending_edits(self):
        """Validate and commit the shell's pending panel drafts, the first
        half of the save gate: (True, "") or (False, the reason, shown)."""
        if self.shell is None:
            return True, ""
        invalid = self.shell.validate_pending()
        if invalid is not None:
            widget, reason = invalid
            self.controllers.objects.report("warning", reason)
            self.shell.focus_pending(widget)
            return False, reason
        try:
            self.shell.commit_pending()
        except Exception as exc:
            reason = error_message(exc)
            self.controllers.objects.report("warning", reason)
            return False, reason
        return True, ""

    def show_document(self, document: MapDocument, *, map_open: bool = False) -> None:
        # Every controller the open reconfigures signals a change, and each
        # change re-synced every bound control (76 full binder passes,
        # 0.35 s of the real map's open): the passes collect and run once
        # at the end, which leaves the controls as the separate passes did.
        with self.binder.batched() if self.shell is not None else nullcontext():
            self._show_document(document)
        # New maps and programmatic replacements don't start an input hold.
        if map_open and self._map_loading():
            variant: str | None = self.shell.variant if self.shell.name == "modern" else None
            self.view_host.show_map_load_overlay(self.progress.text(), variant)
            self._map_load_overlay_timer.start(MAP_LOAD_OVERLAY_MAX_MS)

    def _hide_map_load_overlay(self) -> None:
        self._map_load_overlay_timer.stop()
        self.view_host.hide_map_load_overlay()

    def _on_map_load_overlay_timer_timeout(self) -> None:
        self._hide_map_load_overlay()

    def _dismiss_loaded_map_overlay(self) -> None:
        if self._map_load_overlay_timer.isActive() and not self._map_loading():
            self._hide_map_load_overlay()

    def _show_document(self, document: MapDocument) -> None:
        self.controllers.end_stroke()
        self._detach_document()
        # Each Data folder's first walk supplies its loose paths to this map's
        # jobs. The next map load walks the folders again.
        self._loose_walks = LooseWalks()
        # The previous map was saved, unchanged or discarded on the way here.
        self._clear_autosave()
        collector.sweep_soon()
        self.session.set_document("map", document)
        # Tests substitute stand-in documents without source bytes.
        kernel.forget_readonly_parses(keep=[raw for raw in (getattr(document, "original_bytes", None),
                                                            getattr(document, "preview_bytes", None)) if raw])
        self.controllers.camera.configure(document)
        self._camera_document = document
        self.idle_verifier.stop_wait()
        self._sync_verification()
        self._configure_settings_panel(document)
        document.callbacks.append(self._document_changed)
        hooks = getattr(document, "recovery_hooks", None)
        if hooks is not None and self._recovery_needed not in hooks:
            hooks.append(self._recovery_needed)
        self._show_snapshot(document.to_model())
        self._height_stale = document.lighting_stale
        self.controllers.session_controller.set("recompute_lighting", document.lighting_stale)
        self._configure_tools(document, kernel.known_passability_codes())
        self.template_provider.document = document
        document.texture_catalog = self.texture_catalog
        document.obstacle_footprint = self._obstacle_footprint
        document.footprint_revision = self._footprint_revision
        document.layer_z_adjust = self._layer_z_adjust
        document.shield_occupation = self._shield_occupation
        document.occupancy = self._occupancy
        self._refresh_templates()
        if not document.editable and document.heights is not None:
            self.controllers.view.notice = "This is not a land map; editing is read-only."
            layers: QDockWidget | None = self._built_dock("layers")
            if layers is not None:
                layers.notice.setText(self.controllers.view.notice)
        # A replaced map's chrome is refreshed at once: none of it may show
        # the previous map once the new one is on screen.
        self._request_actions()
        self.flush_chrome()
        call_later(0, self, self._prepare_first_switch)   # the docks gained children for this map
        if document.heights is not None:
            call_later(0, self, self._warm_slope_rule)
        messages = getattr(document, "sidecar_messages", ())
        if messages:
            self.statusBar().showMessage("; ".join(messages))
        self._settle_timer.start(collector.delay_ms())

    def show_animation_tool(self) -> None:
        from .animation import AnimationDialog
        dialog: AnimationDialog | None = getattr(self, "animation_dialog", None)
        if dialog is None:
            dialog = AnimationDialog(self, self.game_data)
            self.animation_dialog = dialog
        dialog.set_game(self.game_data)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def show_model(self, model: MapModel) -> None:
        """Keep the viewer snapshot entry point for read-only callers and tests."""
        self._detach_document()
        self._loose_walks = LooseWalks()
        self._show_snapshot(model)
        self._configure_tools(None, {})
        self.template_provider.document = None
        self._refresh_templates()
        self._request_actions()
        self.flush_chrome()

    def _show_snapshot(self, model):
        self.model = model
        self._grid_dirty = self._reference_dirty = True
        self._model_settings_revision = getattr(self.document, 'settings_revision', None)
        self._map_generation += 1
        self._drop_stale_map_tasks()
        # Resumed by _load_progressed once the load ends, or by the fallback
        # should the 3D view stop presenting first.
        self.thumbnail_manager.set_paused(True)
        self._thumbnail_hold_timer.start(LOAD_RESUME_FALLBACK_MS)
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._feature_textures_requested = None
        self._slot_thumbnails_requested = None
        self._prepare_terrain_scene(model)
        self._rasters = {}
        self._render_rasters()
        self._clear_terrain_features()
        self.view.set_feature_textures(None, {})
        self.controllers.decals.set_atlas(None)
        self.controllers.tracks.set_texture_images({})
        self.view.show_model(model)
        self._push_generators()
        self._push_bounds()
        self._push_tactical()          # the cleared scene lost the footprint item (M11)
        self._configure_features(model, self.document is not None and self.document.editable)
        self._refresh_track_textures()
        self.controllers.zones.set("zone_mode", "")
        self.view.set_type_names(self.type_names)
        self._configure_layers(model)
        objects: QDockWidget | None = self._built_dock("objects")
        if objects is not None:
            objects.configure(model)
        self._terrain_dirty = True
        if self.terrain_view is not None:
            self.terrain_view.set_textures({})
        self.update_layers()
        self.view.fit()
        self.update_title()
        self.statusBar().showMessage(self.controllers.view.notice or f"{model.width} × {model.height} vertices")
        self._request_feature_textures()
        self._request_slot_thumbnails()

    def _prepare_terrain_scene(self, model):
        """Compute what the native view's first frame of this map reads from
        caches (the editor normals, every chunk's passes: 0.15 s of the GUI
        thread otherwise) on the map-load lane, now, while the GUI thread
        is still showing the map. Only for a native 3D view, present or
        chosen; the OpenGL view reads neither."""
        if model.heights is None:
            return
        view = self.terrain_view
        native = (hasattr(view, "raw_texture_slots") if view is not None
                  else self.settings.value("terrainRenderer", "OpenGL") == "Direct3D9")
        if not native:
            return
        from ..d3d.scene import prepare_terrain
        document = self.document
        self._start_task((TaskKind.TERRAIN_PREP, self._game_generation, self._map_generation),
                         lambda: prepare_terrain(model, document), at_once=True)

    @staticmethod
    def _expand(window, halo, shape):
        rows, columns = window
        return (slice(max(0, rows.start - halo), min(shape[0], rows.stop + halo)),
                slice(max(0, columns.start - halo), min(shape[1], columns.stop + halo)))

    def _render_rasters(self, window=None, plane=None):
        """Return the composite's affected window, or None for full refresh."""
        model = self.model
        affected = window
        if model.heights is not None and _plane_has(plane, "heights"):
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
                if self.controllers.view.get("elevation"):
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
            if values is not None and _plane_has(plane, name):
                if window is None or key not in self._rasters:
                    self._rasters[key] = render(values)
                else:
                    self._rasters[key][window] = render(values[window])
        return affected

    def _layer_state(self, key):
        dock = self._built_dock("layers")
        return dock.state(key) if dock is not None else self.controllers.view.state(key)

    def _update_raster(self, window=None):
        """Composite the visible rasters (of ``window``) into the 2D view."""
        if self.model is None:
            return
        planes = []
        for key in ("height", "light", "texture", "passability"):
            visible, opacity = self._layer_state(key)
            raster_key = "elevation" if key == "height" and self.controllers.view.get("elevation") else key
            if visible and raster_key in self._rasters:
                raster = self._rasters[raster_key]
                planes.append((raster if window is None else raster[window], opacity))
        shape = (self.model.height, self.model.width)
        if window is not None:
            shape = (window[0].stop-window[0].start, window[1].stop-window[1].start)
        rgba = composite(planes) if planes else np.zeros(shape + (4,), np.uint8)
        self.view.set_raster(rgba, window)

    def update_layers(self, window=None):
        if self.model is None:
            return
        self._sync_outside_dim()
        self._push_ranges()
        self._sync_grid_actions()
        self._push_grid()
        self._push_reference()
        self._update_raster(window)
        self.view.set_objects_visible(*self._layer_state("objects"))
        for family in self.view.feature_items:
            self.view.set_features_visible(family, *self._layer_state(family))
        self._rebuild_terrain_features()
        if self.view_host.three_d_active():
            self._sync_terrain()

    # How often an overdue sweep looks again while a gesture or dialog holds it off.
    GESTURE_POLL_MS = 50

    def _settled(self):
        self._release_dropped()             # undo entries dropped since the last settle
        self.idle_verifier.settled()
        if not collector.settle(may_sweep=not self._sweep_blocked()):
            # The sweep after an open waits for the gesture or dialog to end.
            self._settle_timer.start(collector.delay_ms())
            self._schedule_overdue_sweep()
            return
        if not collector.sweep_due():
            return
        if collector.sweep_overdue() and not self._sweep_blocked():
            self._stop_idle_wait()      # overdue at a settle, nothing open
            collector.idle_sweep()
            return
        self._schedule_overdue_sweep()
        self._arm_idle_sweep()

    def _release_dropped(self):
        """Free the undo entries dropped since the last settle, and the
        parses the read-only cache displaced, once no gesture or dialog is
        open: freeing a length-changing pair's tree, or a displaced parse, is
        a few ms of GUI-thread work. A lighting copy the replay base owes past
        document.ROOT_COPIES_HELD is made here too, one per turn (about 0.4 s
        on a large map, which a baking save no longer pays)."""
        history = getattr(self.document, "history", None)
        dropped = history is not None and getattr(history, "dropped_pending", False)
        # A replay base owing more lighting copies than it holds (RT9): one
        # copy per settle, never in a save.
        copies = getattr(self.document, "replay_base_pending", False)
        if not dropped and not copies and not kernel.retired_parses_pending():
            return
        if self._sweep_blocked():
            self._release_timer.start(self.GESTURE_POLL_MS)
            return
        if dropped:
            history.release_dropped()
        kernel.release_retired_parses()
        if copies and self.document.settle_replay_base():
            self._release_timer.start(self.GESTURE_POLL_MS)

    def _schedule_overdue_sweep(self):
        """Run the due sweep when it becomes overdue, whatever edits come
        between: only a gesture or a dialog defers it (``_overdue_sweep``)."""
        delay = collector.overdue_in_ms()
        if delay is None:
            return
        delay = math.ceil(delay)
        timer = self._overdue_sweep_timer
        if timer.isActive() and timer.remainingTime() <= delay:
            return
        timer.start(delay)

    def _overdue_sweep(self):
        delay = collector.overdue_in_ms()
        if delay is None:
            return                   # swept meanwhile
        if delay > 0:
            self._overdue_sweep_timer.start(math.ceil(delay))   # due again since, later
        elif self._sweep_blocked():
            self._overdue_sweep_timer.start(self.GESTURE_POLL_MS)   # only while overdue
        else:
            self._stop_idle_wait()
            collector.idle_sweep()

    def _arm_idle_sweep(self):
        self._input_watch.watch()
        self._idle_sweep_timer.start(collector.IDLE_SWEEP_MS)

    def _stop_idle_wait(self):
        self._idle_sweep_timer.stop()
        self._input_watch.stop()

    def _user_busy(self):
        """Input or a gesture since the idle wait began: any pointer, wheel
        or key event, a held button, an open stroke or drag, or a modal
        dialog or popup still open."""
        return self._sweep_blocked() or self._input_watch.seen

    def _sweep_blocked(self):
        """Whether a sweep (0.3-1 s on the GUI thread) must wait: a gesture
        is open, or a modal dialog or a popup has the user, whose nested
        event loop runs these timers too, or an interface switch waits for
        its first frame (the timers run between its request and present)."""
        switcher = getattr(self, "interface_switcher", None)
        return (self._user_gesture() or QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None
                or (switcher is not None and switcher.pending is not None))

    def _user_gesture(self):
        document = self.document
        return (QApplication.mouseButtons() != Qt.MouseButton.NoButton
                or (document is not None and getattr(document, "history", None) is not None
                    and document.history.stroke is not None))

    def _idle_sweep(self):
        """After IDLE_SWEEP_MS with no edit: sweep, unless the user is busy."""
        if not collector.sweep_due():
            self._input_watch.stop()
            return
        if self._user_busy():
            self._arm_idle_sweep()
            return
        self._input_watch.stop()
        collector.idle_sweep()

    def _document_changed(self, document):
        if document is not self.document:
            return
        change = getattr(document, "change", None) or FULL
        self._autosave_revision += 1
        self._settle_timer.start(collector.delay_ms())
        self._stop_idle_wait()       # editing: the next settle waits again
        self.idle_verifier.stop_wait()
        # Undo and redo bring back a pair's own state: the indicator follows
        # at the coalesced chrome turn (a stroke's at its release).
        self._defer_chrome("verification")
        self._schedule_overdue_sweep()
        if change.resync:
            self._resync_display(document)
            return
        if (change.full or change.settings_changed
                or (self.model.width, self.model.height) != (document.width, document.height)):
            self._full_document_changed(document)
            return
        stamp = change.stroke_active
        if stamp and not (change.objects or change.families):
            # A brush stamp: the raster window and the 3D upload now, the
            # rest once, at the stroke's closing change.
            if change.planes:
                self.model = document.to_model()
                self.view.set_feature_model(self.model)
                self._apply_planes(document, change, stamp=True)
            return
        if not change.content:
            self._request_actions()      # a save, or a paste's count
            return
        self.model = document.to_model()
        self.view.set_feature_model(self.model)
        self._model_settings_revision = getattr(document, "settings_revision", None)
        if change.families:
            if "tracks" in change.families:
                tracks_available: bool = self.model.tracks is not None and not self.model.errors.get("tracks")
                if tracks_available != self.controllers.view.layer_available("tracks"):
                    self._configure_layers(self.model)
            self.view.sync_features(self.model, families=change.families)
            for family in change.families:
                self.view.set_features_visible(family, *self._layer_state(family))
            self._request_feature_textures()
            self._configure_features(self.model, document.editable)
            # sync_features restyled every item for the view's selection, then
            # the selected decals' outlines, as a full resync does: the same
            # selection again changes nothing. Another one restyles every
            # family, so the decal outlines are put back after it.
            if (self.controllers.tool() == "AI Zones"
                    and self.view._feature_selection != ("zones", self.controllers.zones.record, -1)):
                self.view.select_feature("zones", self.controllers.zones.record, center=False)
                self.view.set_decal_selection(self.view.decal_selection)
        if change.objects:
            self.view.sync_objects(self.model, self.session.selection, changed=change.objects)
            objects: QDockWidget | None = self._built_dock("objects")
            if objects is not None:
                objects.sync_objects(self.model, change.objects)
            self._set_selection(self.session.selection)
            if change.objects_added or change.objects_removed or change.objects_changed:
                # The baseline is set whenever the catalogue is refreshed
                # (every displayed document): the first edit compares too.
                if frozenset(o.type_crc for o in self.model.objects) != self._object_types:
                    self._refresh_templates()
        if change.planes:
            self._apply_planes(document, change, stamp=stamp)
        if not stamp and (not change.planes or change.stroke_end):
            self._terrain_dirty = True
            self._rebuild_terrain_features()
            if self.view_host.three_d_active():
                self._sync_terrain()
        self._request_actions()

    def _apply_planes(self, document, change, *, stamp):
        """A plane change: re-render the raster window it names. A stamp
        stops at the 2D raster and the 3D upload; the closing change of a
        stroke (already drawn stamp by stamp) refreshes the rest once."""
        plane = tuple(change.planes)
        if not stamp:
            if "heights" in change.planes:
                self._grid_dirty = self._reference_dirty = True     # rebuilt at idle (X8), pushed below or here
                with self.binder.batched() if self.shell is not None else nullcontext():
                    self._refresh_height_map()
            if "layers" in change.planes:
                self._configure_layers(self.model)
        if stamp or not change.stroke_end:
            affected = self._render_rasters(change.window, plane)
            self._terrain_dirty = True
            if stamp:
                self._update_raster(affected)
                if self.view_host.three_d_active():
                    self._sync_terrain_model()
            else:
                self.update_layers(affected)
        if not stamp:
            if document.lighting_stale and not self._height_stale:
                self.controllers.session_controller.set("recompute_lighting", True)
            self._height_stale = document.lighting_stale
            self._push_grid()
            self._schedule_reference()

    def _recovery_needed(self, document):
        """A consumer raised during a notification: the chrome turn resyncs
        the ones it missed (MapDocument.redeliver), with no further edit."""
        if document is self.document:
            self._defer_chrome("recover")
            self._sync_verification()     # not after a recovery that may fail again

    def _resync_display(self, document):
        """Rebuild the views, docks and rasters from ``document`` without
        comparing against the shown model (recovery after a consumer raised:
        the shown state may have advanced before the failure). Keeps the
        view's transform, the selection and the tool."""
        view = self.view
        zone_mode, zone_index = view.zone_mode, view.zone_index
        self.model = document.to_model()
        self._model_settings_revision = getattr(document, "settings_revision", None)
        view.show_model(self.model)
        view.zone_mode, view.zone_index = zone_mode, zone_index
        view.set_type_names(self.type_names)
        view.set_hidden_objects(view.hidden_objects)
        self._rasters, self._elevation_limits = {}, None
        self._render_rasters()
        self._configure_layers(self.model)
        self._configure_features(self.model, document.editable)
        self._request_feature_textures()
        self.update_layers()
        objects: QDockWidget | None = self._built_dock("objects")
        if objects is not None:
            objects.configure(self.model)
        self._refresh_height_map()
        self._refresh_templates()
        self._set_selection(self.session.selection)
        self._terrain_dirty = True
        if self.view_host.three_d_active():
            self._sync_terrain()
        self._height_stale = document.lighting_stale
        self._request_actions()

    def _full_document_changed(self, document):
        """Resync every view and the chrome from ``document`` (a full
        change: a transform, a settings edit or an unspecified notification)."""
        if (self.model.width, self.model.height) != (document.width, document.height):
            self._refresh_height_map()
            # Recreate dimension-dependent rasters, scene bounds, feature grids
            # and the 3D mesh rather than updating the old sample windows.
            self._show_snapshot(document.to_model())
            self._set_selection(self.session.selection)
            if document.lighting_stale and not self._height_stale:
                self.controllers.session_controller.set("recompute_lighting", True)
            self._height_stale = document.lighting_stale
            self._request_actions()
            return
        previous_objects = self.model.objects
        previous_features = (self.model.decals, self.model.tracks, self.model.zones)
        previous_model = self.model
        self.model = document.to_model()
        self.view.set_feature_model(self.model)
        settings_revision = getattr(document, 'settings_revision', None)
        object_only = (previous_objects != self.model.objects
                       and self._model_settings_revision is not None and settings_revision is not None
                       and all(a is b for a, b in zip(self._model_settings_revision, settings_revision))
                       and previous_features == (self.model.decals, self.model.tracks, self.model.zones)
                       and previous_model.layer_names == self.model.layer_names
                       and all(np.array_equal(getattr(previous_model, name), getattr(self.model, name))
                               for name in ("heights", "layers", "passability", "light")))
        self._model_settings_revision = settings_revision
        if not object_only:
            self._grid_dirty = self._reference_dirty = True
            self._refresh_height_map()
            self.view.refresh_ground_bounds(document)   # settings may have moved the bounds
            self._push_bounds()
        # A material load or slot edit changes names: the pickers' thumbnails
        # follow (X2; the request is a no-op when the names are unchanged).
        self._request_slot_thumbnails()
        if previous_features != (self.model.decals, self.model.tracks, self.model.zones):
            self.view.sync_features(self.model)
            self._request_feature_textures()
            self._configure_features(self.model, document.editable)
            if self.controllers.tool() == "AI Zones":
                self.view.select_feature("zones", self.controllers.zones.record, center=False)
        if previous_objects != self.model.objects:
            self.view.sync_objects(self.model, self.session.selection)
            objects: QDockWidget | None = self._built_dock("objects")
            if objects is not None:
                added, removed, changed = object_delta(previous_objects, self.model.objects)
                objects.sync_objects(self.model, added | removed | changed)
            self._set_selection(self.session.selection)
            if frozenset(o.type_crc for o in self.model.objects) != self._object_types:
                self._refresh_templates()
        if object_only:
            self._terrain_dirty = True
            self._rebuild_terrain_features()
            if self.view_host.three_d_active():
                self._sync_terrain()
            self._request_actions()
            return
        window, plane = self._pending_window or (None, None)
        if _plane_has(plane, "layers"):
            self._configure_layers(self.model)
        affected = self._render_rasters(window, plane)
        self._terrain_dirty = True
        self.update_layers(affected)
        if document.lighting_stale and not self._height_stale:
            self.controllers.session_controller.set("recompute_lighting", True)
        self._height_stale = document.lighting_stale
        self._request_actions()

    def _tool_changed(self):
        self.view._placement_drag = None
        self.view.clear_placement_preview()
        self.view.clear_track_placement()
        self.view.decal_placement = False
        if self.controllers.tool() != "AI Zones":
            self.controllers.zones.set("zone_mode", "")
            self.view._zone_drag = None
        self._sync_tool_views()

    def _sync_tool_views(self) -> None:
        from ..features import TOOLS
        from ..controllers.terrain import view_tool

        # A paint tool in Polygon mode routes its fill pseudo-tool (X2).
        tool = view_tool(self.controllers)
        self.view.set_brush(self.controllers.brush_for(tool) if self.document is not None
                            and self.document.editable and tool not in ("Select", "Place", *TOOLS) else None)
        self.view.object_tool = tool
        self._sync_terrain_tool()
        dock = self._built_dock("features")
        if tool in TOOLS and dock is not None:
            dock.tabs.setCurrentIndex(tuple(TOOLS).index(tool))
        if tool == "AI Zones":
            self.view.select_feature("zones", self.controllers.zones.record, center=False)
        self._route_session_tool()
        self._request_object_actions()

    def _route_session_tool(self) -> None:
        if self.shell is None or self.shell.name != "legacy":
            return
        self.shell.tool_pane.sync()

    def _end_stroke(self):
        ended = self.controllers.end_stroke()
        self._show_pending_readout()
        return ended

    def _clear_stroke_gestures(self):
        self.view.stroke_gestures_closed()
        self.controllers.objects.end_drag()
        cancel = getattr(self.terrain_view, "cancel_gestures", None)
        if callable(cancel):
            cancel()

    def undo(self):
        self.controllers.session_controller.undo()

    def redo(self):
        self.controllers.session_controller.redo()

    def _undo_target_changed(self, *_):
        # Only Undo and Redo change: a full _update_actions refreshes the hub
        # (about 6 ms per cinematic key edit on a real map).
        if self._closed:
            return
        session = self.controllers.session_controller
        session.request_refresh()   # binder-bound Undo/Redo triggers
        for command_id in ("edit.undo", "edit.redo"):
            self._sync_command(command_id)
        self.undo_action.setText(session.undo_text())
        self.redo_action.setText(session.redo_text())

    def _sequence_history_changed(self, kind, _document):
        # Cinematic and replay edits and undos; the map's refresh through
        # _document_changed. A map stroke that closed resumes what waited for it.
        if kind != "map":
            self._undo_target_changed()
        else:
            self._resume_after_stroke()

    def _resume_after_stroke(self):
        """The one resume path for the window's work deferred until a stroke
        ends: held chrome, the 3D grid and the reference drape. History
        notifies at every stroke close, a stroke that changed nothing (and
        so sent no closing change) included. The overlay
        debounces need none: their timers re-arm while a stroke is open."""
        if self._chrome_pending and not self._closed and not self._chrome_held():
            if not self._chrome_timer.isActive():
                self._chrome_timer.start(0)
        if getattr(getattr(self.document, "history", None), "stroke", None) is None:
            self._schedule_grid()
            self._schedule_reference()

    def _request_actions(self):
        if self._shell_refresh_depth or self._shell_refresh_notifications:
            self._actions_requested = True
        else:
            self._defer_chrome("actions")

    def _request_object_actions(self, *_):
        if self._shell_refresh_depth or self._shell_refresh_notifications:
            self._object_actions_requested = True
        else:
            self._defer_chrome("objects")

    def _defer_chrome(self, part):
        """Ask for one chrome refresh at the next event-loop turn; while a
        stroke is open, at its close."""
        self._chrome_pending.add(part)
        if not self._closed and not self._chrome_held() and not self._chrome_timer.isActive():
            self._chrome_timer.start(0)

    def _binder_held(self):
        """A map notification is being sent: binder refreshes wait."""
        return getattr(self.document, "change", None) is not None and not self._closed

    def _binder_requested(self):
        self._defer_chrome("bindings")

    def _chrome_held(self):
        doc = self.document
        history = getattr(doc, "history", None)
        return history is not None and history.stroke is not None

    def flush_chrome(self):
        """Run a pending chrome refresh now (the timer's work)."""
        self._chrome_timer.stop()
        self._run_chrome()

    @Slot()
    def _run_chrome(self):
        if self._closed or not self._chrome_pending:
            return
        if self._chrome_held():
            return                       # the stroke's close asks again
        # First, and whatever a consumer does: the indicator depends on no
        # recovery or refresh succeeding.
        self._sync_verification()
        redeliver = getattr(self.document, "redeliver", None)
        if redeliver is not None:
            redeliver()                  # consumers a failed dispatch missed
        parts, self._chrome_pending = self._chrome_pending, set()
        if self._shell_refresh_depth or self._shell_refresh_notifications:
            # A shell refresh scope drains the requests when it ends.
            self._actions_requested |= "actions" in parts
            self._object_actions_requested |= "objects" in parts
            return
        self._refresh_chrome(parts)

    def _refresh_chrome(self, parts):
        binder = self.binder if self.shell is not None else None
        batch = binder.batched() if binder is not None else nullcontext()
        with batch:
            if "actions" in parts:
                self._sync_actions()
            else:
                # The selection decides the object commands' states (Q / E
                # rotate in the 3D view) and the other selection commands':
                # they follow it without a full pass.
                for command_id in self.command_actions:
                    if command_id.startswith("objects.") or command_id in SELECTION_COMMANDS:
                        self._sync_command(command_id)
            self._sync_object_actions()
            self.controllers.refresh()
            self._update_cinematic()
            self._update_replay_view()
            self._sync_verification()

    def _sync_refresh_deferral(self):
        self._shell_refresh_depth = len(self._shell_refresh_tokens)
        self.controllers.defer_refresh = bool(self._shell_refresh_depth or self._shell_refresh_actions)
        if self.shell is not None:
            self.binder.deferred = bool(self._shell_refresh_depth or self._shell_refresh_notifications)

    def _begin_shell_refresh(self, token=None):
        if token is None:
            token = object()
            self._shell_refresh_anonymous.append(token)
        if token not in self._shell_refresh_tokens:
            self._shell_refresh_tokens.append(token)
        self._sync_refresh_deferral()
        return token

    def _end_shell_refresh(self, token=None):
        if token is None:
            if not self._shell_refresh_anonymous:
                return
            token = self._shell_refresh_anonymous[-1]
        self._release_shell_refresh(token)

    def _release_shell_refresh(self, token):
        """Consume this opening before callbacks, which may open another scope."""
        if token not in self._shell_refresh_tokens:
            return
        self._shell_refresh_tokens.remove(token)
        if token in self._shell_refresh_anonymous:
            self._shell_refresh_anonymous.remove(token)
        self._sync_refresh_deferral()
        if self._shell_refresh_depth or self._shell_refresh_notifications:
            return
        # Controller notifications invalidate many bindings. Count this batch
        # separately so re-entrant releases leave the drain to this caller and
        # the binder refreshes once after all action/notification batches settle.
        self._shell_refresh_notifications += 1
        self._sync_refresh_deferral()
        try:
            try:
                passes = 0
                while not self._shell_refresh_depth:
                    passes += 1
                    self._shell_refresh_actions += 1
                    self._sync_refresh_deferral()
                    try:
                        if self._actions_requested:
                            self._actions_requested = False
                            self._update_actions()
                        if not self._shell_refresh_depth and self._object_actions_requested:
                            self._object_actions_requested = False
                            self._update_object_actions()
                    finally:
                        self._shell_refresh_actions -= 1
                        self._sync_refresh_deferral()
                    if self._shell_refresh_depth:
                        break
                    if passes > _SHELL_REFRESH_PASSES:
                        break  # the final pass updated actions without another notification round
                    self.controllers.refresh()
                    # Requests from either updates or notifications belong to the
                    # next batch; clearing each flag before its update preserves them.
                    if not (self._actions_requested or self._object_actions_requested):
                        break
            finally:
                self._shell_refresh_notifications -= 1
                self._sync_refresh_deferral()
            if not self._shell_refresh_depth:
                self.binder.refresh()
        finally:
            # Even the capped action-only pass emits Qt signals. Preserve any
            # requests they raise, with at most one bounded drain per event turn.
            if (not self._closed and not self._shell_refresh_depth
                    and (self._actions_requested or self._object_actions_requested)
                    and not self._shell_refresh_timer.isActive()):
                self._shell_refresh_timer.start(0)

    @Slot()
    def _drain_shell_refresh(self):
        if (self._closed or self._shell_refresh_depth or self._shell_refresh_notifications
                or not (self._actions_requested or self._object_actions_requested)):
            return
        self._end_shell_refresh(self._begin_shell_refresh())

    def _update_actions(self):
        self._chrome_pending.discard("actions")
        self._chrome_pending.discard("objects")
        self._refresh_chrome({"actions"})

    def _sync_actions(self):
        doc = self.document
        tools: QDockWidget | None = self._built_dock("tools")
        if tools is not None:
            tools.height_map.set_available()
        self.update_title()
        for command_id in self.command_actions:
            self._sync_command(command_id)
        self.lighting_action.setEnabled(doc is not None and doc.editable)
        self._show_gate_reason(self.lighting_action,
                               self.controllers.session_controller.applicability("recompute_lighting").reason)
        session = self.controllers.session_controller
        self.undo_action.setText(session.undo_text())
        self.redo_action.setText(session.redo_text())


    def shift_map(self, _checked=False):
        doc = self.document
        if doc is None or not self.controllers.registry.state("map.shift").enabled:
            return
        dialog = ShiftMapDialog(doc.width, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.controllers.session_controller.shift(dialog.dx.value(), dialog.dy.value(),
                                                      move_tracks=dialog.move_tracks.isChecked(),
                                                      move_decals=dialog.move_decals.isChecked())

    def resize_map(self, _checked=False):
        doc = self.document
        if doc is None or not self.controllers.registry.state("map.resize").enabled:
            return
        if doc.kind == "space":
            width: float = kernel.read_map_information(doc.preview_bytes).size_world_units[0]
            height: float = kernel.read_map_information(doc.preview_bytes).size_world_units[1]
            dialog = ResizeMapDialog(round(width), round(height), self, space=True)
        else:
            dialog = ResizeMapDialog(doc.width, doc.height, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.controllers.session_controller.resize(dialog.width_patches.value(), dialog.height_patches.value())

    def mirror_map_half(self, _checked=False):
        """Mirror map half (W4, J13): the dialog states the counts first; a
        progress indicator stays up while the planes and objects are written."""
        from PySide6.QtWidgets import QProgressDialog
        from .mirror_dialog import MirrorDialog
        doc = self.document
        if doc is None or not self.controllers.registry.state("map.mirror_half").enabled:
            return None
        dialog = MirrorDialog(doc, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        values = dialog.values()
        progress = QProgressDialog("Mirroring the map", "", 0, 0, self)
        progress.setWindowTitle("Mirror Map Half")
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        progress.repaint()

        def stage(text):
            progress.setLabelText(text)
            progress.repaint()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return self.controllers.session_controller.mirror_half(
                values["mode"], values["source"], values["seam"], values["renumber"], progress=stage)
        finally:
            QApplication.restoreOverrideCursor()
            progress.close()
            progress.deleteLater()

    def height_import_dialog(self, info):
        """The height map import's options (X7), or None when cancelled."""
        from .transfer_dialogs import HeightImportDialog
        from ..raster_import import world_bounds
        transfer = self.controllers.transfer
        dialog = HeightImportDialog(info, world_bounds(self.controllers.height.map_document.height_scale),
                                    transfer.remembered.get("height"), self.window())
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            options = dialog.values()
        finally:
            dialog.deleteLater()
        transfer.remembered["height"] = {"target": options.target, "r16_width": options.r16_width}
        return options

    def mask_import_dialog(self, image):
        """The mask import's options (X7): the named slots and the map's
        known codes, read from the controllers; None when cancelled."""
        from .transfer_dialogs import MaskImportDialog
        from ..controllers.terrain import _slot_choices
        hub = self.controllers
        document = hub.session.map_document
        known = set(getattr(document, "known_codes", ()) or ())
        codes = tuple((code, f"{name} (0x{code:X})") for code, name in hub.passability.codes.items()
                      if code in known)
        defaults = {"texture": hub.texture.get("slot"), "passability": hub.passability.get("code")}
        transfer = hub.transfer
        dialog = MaskImportDialog(image, _slot_choices(hub.texture), codes, defaults,
                                  transfer.remembered.get("mask"), self.window())
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            options = dialog.values()
        finally:
            dialog.deleteLater()
        transfer.remembered["mask"] = {"plane": options.plane, "threshold": options.threshold}
        return options

    def region_import_dialog(self, source, target):
        """The region import's options (X7), or None when cancelled."""
        from .transfer_dialogs import RegionImportDialog
        from .. import region_import
        transfer = self.controllers.transfer
        dialog = RegionImportDialog(source, target, transfer.remembered.get("region"), self.window())
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            options = dialog.values()
        finally:
            dialog.deleteLater()
        transfer.remembered["region"] = {
            "rect": options.source_rect, "target": options.target, "seam": options.seam,
            "parts": {part: getattr(options, part) for part in region_import.PARTS}}
        return options

    def backdrop_dialog(self):
        """The backdrop and planet helper's dialog (M9 Decision 7): it runs
        Preview, Place and Cancel through the controller itself."""
        from .backdrop_dialog import BackdropDialog
        dialog = BackdropDialog(self.controllers.backdrop, self.window())
        try:
            dialog.exec()
        finally:
            dialog.release()
            dialog.deleteLater()

    def generator_window(self, kind):
        """The Erosion or Auto-paint window (M10 Decision 7): modeless, one
        per kind, built at the first command and raised by the next. Closing
        it ends its preview (its ``release``) and drops it."""
        window = self._generator_windows.get(kind)
        if window is None:
            from .generator_windows import WINDOWS
            window = WINDOWS[kind](self.controllers.generators, self)
            window.finished.connect(self._generator_window_closed)
            self._generator_windows[kind] = window
        window.show()        # show(), not open() or exec(): the window is modeless
        window.raise_()
        window.activateWindow()
        return window

    def show_console(self):
        """The Python console (M12 X12): Legacy shows and raises its dock;
        Modern adds the Console tab at the first call and selects it. The
        library is read again (another window may have saved). Returns the
        panel."""
        shell = self.shell
        if shell is None:
            return None
        if shell.name == "legacy":
            dock = shell.docks["console"]
            dock.show()
            dock.raise_()
            panel = dock.panel
        else:
            panel = shell.right_panel.show_console()
        panel.reread()
        panel.editor.setFocus(Qt.FocusReason.OtherFocusReason)
        return panel

    def batch_dialog(self):
        """The modeless Batch dialog (M12 X12): one instance, built at the
        first command and raised by the next. Closing it cancels a running
        batch (its ``release``) and drops it."""
        dialog = self._batch_dialog
        if dialog is None:
            from .batch_dialog import BatchDialog
            dialog = BatchDialog(self.controllers.scripting, self)
            dialog.finished.connect(self._batch_dialog_closed)
            self._batch_dialog = dialog
        else:
            dialog.reread_library()
        dialog.show()        # modeless
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _batch_dialog_closed(self, _result):
        dialog = self.sender()
        if self._batch_dialog is dialog:
            self._batch_dialog = None
            dialog.deleteLater()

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

    def _close_generator_windows(self):
        """The window is closing: each open Erosion or Auto-paint window is
        released (its Preview off, its job cancelled) and closed."""
        windows, self._generator_windows = list(self._generator_windows.values()), {}
        for window in windows:
            window.release()
            window.hide()
            window.deleteLater()

    def _generator_window_closed(self, _result):
        window = self.sender()
        kind = getattr(window, "kind", None)
        if self._generator_windows.get(kind) is window:
            del self._generator_windows[kind]
            window.deleteLater()

    def replace_type_dialog(self):
        """Replace type (X3, G30): the dialog chooses From, To and the scope
        and shows the count; Replace runs the command."""
        from .replace_type_dialog import ReplaceTypeDialog
        dialog = ReplaceTypeDialog(self.controllers.objects, self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            from_crc, to, scope = dialog.values()
        finally:
            dialog.deleteLater()
        return self.controllers.objects.replace_type(from_crc=from_crc, to=to, scope=scope)

    def rotate_map(self, _checked=False):
        if self.document is None or not self.controllers.registry.state("map.rotate").enabled:
            return
        dialog = RotateMapDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.controllers.session_controller.rotate(dialog.angle.value())

    def show_map_properties(self) -> bool:
        if self.document is None:
            return False
        dialog: MapPropertiesDialog = MapPropertiesDialog(self.document, self)
        return dialog.exec() == QDialog.DialogCode.Accepted

    def _set_selection(self, ids):
        if self.model is None:
            return
        if tuple(ids) != self.session.selection:
            self.controllers.objects.select(ids)
            return
        ids = set(ids)
        rows = [i for i, obj in enumerate(self.model.objects) if obj.objectid in ids]
        self.view.select_objects(rows)
        objects: QDockWidget | None = self._built_dock("objects")
        if objects is not None:
            objects.select_objectids(ids)
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_selection"):
            self.terrain_view.set_selection(self._selection_order)
        if ids and self.shell is not None and self.shell.name == "modern":
            self._request_object_assets()
        self._push_ranges()          # "Selection only", and moved objects' rings (X8)
        self._request_object_actions()

    def _dock_selection(self, objectids):
        if self.model is not None:
            self.controllers.objects.select(objectids)
            if len(objectids) == 1:
                row = next(i for i, obj in enumerate(self.model.objects) if obj.objectid == objectids[0])
                self.view.centerOn(self.view.markers[row].pos())

    def _feature_dock_selected(self, family, index, point=-1):
        from ..features import TOOLS
        self._set_selection(())
        tool = next(name for name, value in TOOLS.items() if value == family)
        if self._tool_enabled(tool) and self.controllers.tool() != tool:
            self.controllers.session_controller.set("tool", tool, force=True)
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
        from ..controllers.terrain import MASK_POLYGON_TOOL, POLYGON_FILLS, view_tool
        tool = view_tool(self.controllers)
        if self.shell is not None and self.shell.name == "modern":
            from ..controllers.terrain import HEIGHT_TOOLS, SHAPE_TOOLS
            if tool not in (*HEIGHT_TOOLS, *SHAPE_TOOLS, *POLYGON_FILLS.values(), MASK_POLYGON_TOOL, "Measure", "Paint texture", "Paint passability", "Water", "Select", "Place",
                            "Decals", "Tracks", "AI Zones", "Cinematics"):
                tool = None
        editable = self.document is not None and self.document.editable
        view.set_tool(tool)
        view.set_brush(self.controllers.brush_for(tool) if editable else None)
        view.set_selection(self._selection_order)
        view.set_track_selection(*self._track_selection)
        self._push_zones()
        self._push_obstacles()

    def _push_slope(self):
        """The slope heat map (X2) to the 2D map and the 3D view: the result
        the overlay controller holds, or None."""
        overlays = self.controllers.overlays
        self.view.set_slope_image(overlays.slope_image())
        view = self.terrain_view
        if view is not None and hasattr(view, "set_slope_overlay"):
            view.set_slope_overlay(overlays.slope())

    def _push_footprints(self):
        """The footprints (X3) to the 2D map and the 3D view: the result the
        overlay controller holds, or None."""
        overlays = self.controllers.overlays
        self.view.set_footprint_image(overlays.footprint_image())
        view = self.terrain_view
        if view is not None and hasattr(view, "set_footprint_overlay"):
            view.set_footprint_overlay(overlays.footprints())

    def _push_bounds(self) -> None:
        """Refresh the playable limits used by the 2D map and OpenGL view."""
        document = self.document
        bounds = None
        if document is not None:
            try:
                bounds = document.playable_bounds()
            except Exception:
                bounds = None
        self.view.show_playable_bounds(bounds)
        setter: Callable[[WorldBounds | None], None] | None = getattr(
            self.terrain_view, "set_playable_bounds", None
        )
        if callable(setter):
            setter(bounds)

    def _push_tints(self):
        """The Openness and Symmetry differences layers (X6) and the
        checkpoint differences (X8) to the 2D map and the 3D view: the
        results the overlay controller holds, or None."""
        overlays = self.controllers.overlays
        view = self.terrain_view
        for key, overlay, image in (("openness", overlays.openness(), overlays.openness_image()),
                                    ("symmetry", overlays.symmetry(), overlays.symmetry_image()),
                                    ("checkpoint", overlays.checkpoint_diff(), overlays.checkpoint_image())):
            self.view.set_tint_image(key, image)
            if view is not None and hasattr(view, "set_tint_overlay"):
                view.set_tint_overlay(key, overlay)

    def _push_generators(self, *_):
        """The generator previews (X10, Decision 8) to the 2D map and the 3D
        view: each kind's 2D tint image (built on the worker), the auto-paint
        tint and the erosion surface the controller shows, or None. A 2D
        image is set only when it is not the one the map holds (each set
        converts it to a pixmap)."""
        generators = self.controllers.generators
        view = self.terrain_view
        for kind in generators.KINDS:
            image = generators.image(kind)
            if image is not self.view._tint_images.get(kind):
                self.view.set_tint_image(kind, image)
        if view is not None and hasattr(view, "set_tint_overlay"):
            view.set_tint_overlay("autopaint", generators.preview("autopaint"))
        if view is not None and hasattr(view, "set_generator_surface"):
            view.set_generator_surface(generators.preview("erosion"))

    # -- Object ranges in 2D (Phase 8 X8) ----------------------------------

    def _push_ranges(self, *_ignored: object) -> None:
        """Send resolved rings to the map and OpenGL, and selection ids to D3D9."""
        from .. import range_rings
        from ..d3d.terrain_lighting import _read

        document, model = self.document, self.model
        view = self.terrain_view
        set_range_rings: Callable[[tuple[RangeRing, ...], float], None] | None = getattr(view, "set_range_rings", None)
        hub = self.controllers
        selection_only = bool(hub.view.get("ranges_selection"))
        ids = frozenset(self.session.selection) if selection_only else None
        if view is not None and hasattr(view, "set_range_ids"):
            view.set_range_ids(ids)
        if document is None or model is None or not self._layer_state("ranges")[0]:
            self.view.set_range_rings(())
            if set_range_rings is not None:
                set_range_rings((), 0.0)
            return
        objects = document.objects
        radii, unknown = self.cached_range_radii({o.type_crc for o in objects if o.type_crc is not None})
        hidden: frozenset[int] = hub.objects.hidden_ids() | hub.objects.spline.draft_member_ids
        rings: tuple[RangeRing, ...] = range_rings.rings(objects, radii, hidden=hidden, ids=ids)
        self.view.set_range_rings(rings)
        if set_range_rings is not None:
            water_world: float = float(_read(document, "terrain.water_table_height", None, 0.0)) if model.heights is not None else 0.0
            set_range_rings(rings, water_world)
        if unknown and self._ranges_reported is not document:
            self._ranges_reported = document
            self.statusBar().showMessage(f"{unknown} types' ranges unknown (no game data)")

    _ranges_reported = None      # the document whose unknown ranges were reported

    def _range_context(self):
        """(identity, catalogue, kind): everything the range resolver reads
        besides the type: the game, its XML catalogue and the map kind
        (land-only behaviours such as TURRET give no ring in space). The
        cache key, the job key and the delivery check are all built from
        ``identity`` alone, so an input cannot be left out of one of them
       .
        The game generation leads, as every job key's second item."""
        catalogue = self.template_provider.xml
        kind = getattr(self.document, "kind", "land")
        return (self._game_generation, id(catalogue), kind), catalogue, kind

    def _range_key(self, type_crc, identity=None):
        if identity is None:
            identity = self._range_context()[0]
        return identity + (type_crc,)

    def cached_range_radii(self, types):
        """(CRC -> range radius, unknown count) for the 2D Object ranges
        rings: cached types only. A type with no name, no catalogue or an
        XML error is unknown (no ring, counted); the missing ones resolve on
        a worker (_resolve_range_radii). Nothing is resolved here."""
        identity, catalogue, _kind = self._range_context()
        if catalogue is None:
            return {}, len(types)
        cache = self._range_radii
        radii, unknown, missing = {}, 0, []
        for type_crc in types:
            key = self._range_key(type_crc, identity)
            if key not in cache:
                missing.append(type_crc)
            elif cache[key] is None:
                unknown += 1
            else:
                radii[type_crc] = cache[key]
        if missing:
            self._resolve_range_radii(tuple(sorted(missing)))
        return radii, unknown

    def _resolve_range_radii(self, types):
        identity, catalogue, kind = self._range_context()
        key = (TaskKind.RANGE_RADII, *identity, types)
        if key in self._tasks:
            return
        crc = kernel.import_kernel_module("crc").eaw_crc32

        def resolve():
            from ..d3d import objects as d3d_objects
            synth = kernel.import_kernel_module("ted_object_synth")
            names = {crc(name): name for name in catalogue.definitions}
            out = {}
            for type_crc in types:
                name = names.get(type_crc)
                try:
                    otype = (d3d_objects.resolve_type(synth, catalogue.definitions, name, type_crc, kind)
                             if name is not None else None)
                except Exception:
                    otype = None            # an XML error: unknown
                out[type_crc] = None if otype is None else float(otype.range_radius)
            return out
        self._start_task(key, resolve)

    def _footprint_cached(self, type_crc):
        """Whether ``type_crc``'s obstacle footprint is in the window's cache."""
        if self.game_data is None or self.template_provider.xml is None:
            return False
        return self._footprint_key(type_crc) in getattr(self, "_obstacle_footprints", {})

    def cached_footprints(self, types):
        """(CRC -> dims, None or Unresolved, missing count) for the
        Footprints and Openness layers (X3, X6): cached types only, a failed
        one as a placement_tools.Unresolved (unknown, not empty). The missing
        ones start resolving on a worker (ensure_occupancy), whose arrival
        recomputes the layers; nothing is resolved on the GUI thread."""
        dims, missing = {}, 0
        self._footprints_cached_only = True
        try:
            for type_crc in types:
                if self._footprint_cached(type_crc):
                    dims[type_crc] = self._obstacle_footprint(type_crc)
                else:
                    missing += 1
        finally:
            self._footprints_cached_only = False
        if missing:
            self.ensure_occupancy()
        return dims, missing

    def _push_zones(self, *_):
        """The 3D view's AI zone tint: shown while the zones layer is on or the
        AI Zones tool is active (the recorded test results), the selected zone
        in magenta."""
        view = self.terrain_view
        if view is None or not hasattr(view, "set_zones"):
            return
        document = self.document
        zones = getattr(document, "zones", None) if document is not None else None
        if zones is None and self.model is not None:
            zones = self.model.zones
        shown, opacity = self._layer_state("zones") if self.model is not None else (False, 0)
        visible = (shown and opacity > 0) or self.controllers.tool() == "AI Zones"
        view.set_zones(zones or (), self.controllers.zones.record, visible)

    def _push_obstacles(self):
        """Occupied cells show as obstacles in the 3D overlay (pass48). Types
        whose footprint is not cached yet resolve on a worker (they read
        game XML and models); the cells are pushed again when they arrive."""
        view = self.terrain_view
        if view is None or not hasattr(view, "set_obstacles"):
            return
        document = self.document
        if document is None or document.kind != "land" or not getattr(view, "terrain_overlay_active", False):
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

    def _resolve_footprints(self, types: tuple[int, ...]) -> None:
        from ..gamedata import GameData
        from ..placement_tools import obstacle_footprint, occupancy
        catalogue, root, mods = self.template_provider.xml, getattr(self.game_data, "root", None), self._mods
        if root is None:
            return
        key = (TaskKind.FOOTPRINTS, self._game_generation, id(self.game_data), id(catalogue), types)
        if key in self._tasks:
            return
        crc = kernel.import_kernel_module("crc").eaw_crc32
        loose_walks = self._loose_walks

        def resolve() -> dict[int, tuple[object, object]]:
            # Its own GameData: the window's is used on the GUI thread. Each
            # type's 2D footprint and its runtime occupancy (models parsed).
            data = GameData(root, mods=mods, loose_walks=loose_walks)
            names = {crc(name): name for name in catalogue.definitions}
            return {t: (obstacle_footprint(data, catalogue, names, t), occupancy(data, catalogue, names, t))
                    for t in types}
        self._start_task(key, resolve)

    def _terrain_objects_picked(self, ids, additive):
        """A click in the 3D view with the Select tool (Ctrl toggles)."""
        if self.model is None:
            return
        self.controllers.objects.pick(ids, mode="toggle" if additive else "primary")

    def _bind_object_visibility(self, view: object) -> None:
        setter: Callable[[frozenset[int]], None] | None = getattr(view, "set_hidden_objects", None)
        if callable(setter):
            setter(self.controllers.objects.hidden_ids())
            self.controllers.objects.hidden_changed.connect(setter)
        draft_setter: Callable[[frozenset[int]], None] | None = getattr(view, "set_draft_hidden_objects", None)
        if callable(draft_setter):
            draft_setter(self.controllers.objects.spline.draft_member_ids)
            self.controllers.objects.draft_members_changed.connect(draft_setter)
        locker: Callable[[frozenset[int]], None] | None = getattr(view, "set_locked_objects", None)
        if callable(locker):
            locker(self.controllers.objects.locked_ids())
            self.controllers.objects.locked_changed.connect(locker)

    def _terrain_feature_picked(self, family, index, point):
        self._select_feature(family, index, point)
        self._feature_dock_selected(family, index, point)

    def show_tool_page(self, page):
        """Host hook: show a tool page with no rail entry of its own (the replay
        events): Modern's Tool Details page, or Legacy's Cinematic Events tab."""
        show = getattr(self.shell, "show_tool_page", None)
        if callable(show):
            return show(page)
        dock = getattr(self, f"{page}_dock", None)
        if dock is None:
            return False
        dock.show()
        dock.raise_()
        return True

    def feature_chosen(self, family, index, point=-1):
        """Host hook: a record or point list chose a record (Modern Tool Details)."""
        self._feature_dock_selected(family, index, point)

    def _connect_terrain_view(self, view):
        """Route the D3D view's editing input to the same handlers as the 2D view."""
        if hasattr(self, "_terrain_edit_links"):
            self._terrain_edit_links.release()
            # A view retired mid-stroke never reports the stroke's end.
            self._thumbnail_hold_timer.start(THUMBNAIL_RESUME_AFTER_GESTURE_MS)
        self._terrain_edit_links = Links()
        self._bind_object_visibility(view)
        if self.shell is not None:
            self._set_view_overlay_style(view, self.shell.name)
        from .viewport_input import ViewportInput
        if isinstance(getattr(view, "input", None), ViewportInput):
            view.input.bind_controllers(self.controllers)
            self.controllers.camera.attach_surface(view)
            self._sync_terrain_tool()
        for signal, slot in (("stroke_started", self._begin_stroke), ("stroke_moved", self._move_stroke),
                             ("stroke_finished", self._end_stroke), ("objects_picked", self._terrain_objects_picked),
                             ("feature_picked", self._terrain_feature_picked), ("cursor_moved", self.update_readout),
                             ("cycle_placement", self.controllers.objects.cycle_placement),
                             ("objects_uploaded", self._objects_uploaded),
                             # A stroke also holds the thumbnails (their fingerprinting holds the GIL).
                             ("stroke_started", self._on_terrain_view_stroke_started),
                             ("stroke_finished", self._on_terrain_view_stroke_finished)):
            if hasattr(view, signal):
                self._terrain_edit_links.connect(getattr(view, signal), slot)

    def _on_terrain_view_stroke_started(self, *_stroke: object) -> None:
        self._thumbnail_hold_timer.stop()
        self.thumbnail_manager.set_paused(True)

    def _on_terrain_view_stroke_finished(self) -> None:
        self._thumbnail_hold_timer.start(THUMBNAIL_RESUME_AFTER_GESTURE_MS)

    def _on_thumbnail_hold_timer_timeout(self) -> None:
        # An orbit or pan held past the hold keeps the thumbnails paused too.
        if self._user_gesture():
            self._thumbnail_hold_timer.start(THUMBNAIL_RESUME_AFTER_GESTURE_MS)
            return
        self.thumbnail_manager.set_paused(False)

    def _map_loading(self):
        """The open map's assets are still arriving, or the 3D view is still
        uploading its objects' materials."""
        # A shell switch can park already finished tasks before they install
        # their results and start the renderer's uploads.
        load_keys: Iterator[tuple[Any, ...]] = chain(self._tasks, (key for key, _ in self._deferred_task_results))
        if any(key[0] in MAP_LOAD_TASKS and key[1] == self._game_generation
               and key[2] == self._map_generation for key in load_keys):
            return True
        view = self.terrain_view
        pending = getattr(view, "uploads_pending", None)
        return view is not None and self.view_host.three_d_active() and pending is not None and bool(pending())

    def _after_task(self, key):
        """A map-load delivery: the settle sweep waits for the load to end
        (a full collection is ~0.2 s on the GUI thread), and the thumbnails
        parked behind the load start once it is over."""
        if key[0] in MAP_LOAD_TASKS and key[1] == self._game_generation and key[2] == self._map_generation:
            self._load_progressed()

    def _objects_uploaded(self):
        self._load_progressed()

    def _load_progressed(self):
        if self._settle_timer.isActive():
            self._settle_timer.start(collector.delay_ms())
        if self._queued_tasks:
            self._task_start_timer.start(100)   # the held tasks look again
        if not self._map_loading():
            self._settle_under_map_load_overlay()
            self._build_slow_pages_under_map_load_overlay()
            self._hide_map_load_overlay()
            self._thumbnail_hold_timer.start(THUMBNAIL_RESUME_AFTER_LOAD_MS)
        self._resume_thumbnails()

    def _settle_under_map_load_overlay(self) -> None:
        # The open's full sweep (~0.2 s on the real map) otherwise lands a
        # couple of seconds after the overlay lifts, often under the first
        # gesture; while the overlay still ignores map input it costs nothing
        # the user can feel. A gesture or dialog makes settle decline, and the
        # timer retries as before.
        if self._map_load_overlay_timer.isActive() and self._settle_timer.isActive():
            self._settle_timer.stop()
            self._settled()

    def _build_slow_pages_under_map_load_overlay(self) -> None:
        # The idle prebuild would otherwise build these right after the overlay
        # lifts, both pages about 0.45 s on a big map, just as the user reaches
        # for it. Legacy has no right panel.
        panel: "RightPanel | None" = getattr(self.shell, "right_panel", None)
        if self._map_load_overlay_timer.isActive() and panel is not None:
            panel.build_slow_pages()

    def _objects_arriving(self):
        """The 3D view's objects are on their way: their assets are loading,
        or the view is still placing and uploading them."""
        view = self.terrain_view
        if view is None or not self.view_host.three_d_active():
            return False
        if any(key[0] == TaskKind.OBJECT_ASSETS and key[1] == self._game_generation
               and key[2] == self._map_generation for key in self._tasks):
            return True
        pending = getattr(view, "uploads_pending", None)
        return pending is not None and bool(pending())


    def format_track_placement_progress(self) -> str:
        pending: PendingTrack = self.controllers.tracks.pending
        if not pending.active:
            return ""
        return (f"New track: {len(pending.points)} points placed; at least three needed. "
                "Click to add, Finish track to create, Escape to cancel.")

    def _track_placement_changed(self, active: bool, _count: int) -> None:
        self.cancel_track_shortcut.setEnabled(active)
        self.controllers.tracks.request_refresh()
        progress: str = self.format_track_placement_progress()
        if self.shell is not None and self.shell.name == "modern":
            self.shell.show_track_progress(progress)
        self.statusBar().showMessage(progress or "Track placement cleared")

    def _set_texture_catalog(self, catalog):
        self.texture_catalog = catalog
        if self.document is not None:
            self.document.texture_catalog = catalog

    def _refresh_track_textures(self):
        names = getattr(self.game_data, "track_textures", ())
        self.controllers.tracks.set_textures(names)


    def _update_object_actions(self, *_):
        self._chrome_pending.discard("objects")
        self._refresh_chrome({"objects"})

    def _sync_object_actions(self):
        if not hasattr(self, "delete_action"):
            return
        doc = self.document
        feature_capability = getattr(doc, "feature_capability", None)
        decal_gate = feature_capability("decals", "delete") if callable(feature_capability) else None
        self.delete_decal_action.setEnabled(bool(doc is not None and self.controllers.tool() == "Decals"
            and doc.history.stroke is None and self.controllers.decals.record >= 0
            and decal_gate is not None and decal_gate.enabled))
        self.delete_decal_action.setToolTip(decal_gate.reason if decal_gate else "Open a map")
        # Sidecar docks use the map's on-disk path for folders and recordings.
        # Attach after the first save rather than inventing an on-disk source.
        saved_doc = doc if doc is not None and doc.path is not None else None
        self.controllers.cinematics.set_sidecar(saved_doc)
        self.controllers.events.set_sidecar(saved_doc)
        objects = self.controllers.objects
        editable, writes, _ = objects.capabilities()
        for command_id in OBJECT_COMMANDS:
            self._sync_command(command_id)
        can_place = objects.can_place()
        self.view.objects_editable = bool(editable and writes)
        if self.controllers.tool() == "Place":
            self.view.objects_editable = bool(can_place)
        ids = objects.selected_ids()
        obj = next((obj for obj in self.model.objects if obj.objectid in ids), None) if self.model and len(ids) == 1 else None
        properties: QDockWidget | None = self._built_dock("properties")
        if properties is not None:
            properties.configure(obj, self.type_names, bool(editable and not objects.active()),
                                           move_enabled=writes, space=objects.space())

    def _update_replay_view(self):
        self.view.set_replay(self.session.replay_document, self.session.playback["replay"],
                             self.controllers.events.preview_state())

    def _update_replay(self, *_):
        self._update_replay_view()
        self._update_cinematic()


    def _begin_object_drag(self, gx, gy):
        self.controllers.objects.begin_drag(gx, gy)

    def _move_object_drag(self, gx, gy, keep_z):
        self.controllers.objects.move_drag(gx, gy, keep_z)

    def delete_selected(self, *_):
        if self.document is not None and self.controllers.tool() == "Decals":
            self._feature_command("decals", "delete")
            return
        if self.document is not None and self.controllers.registry.state("objects.delete").enabled:
            self.controllers.objects.delete()

    def rotate_selected(self, delta=15.):
        if self.document is not None and self.controllers.registry.state("objects.rotate").enabled:
            self.controllers.objects.rotate(delta)

    def copy_selected(self, *_):
        if self.document is not None and self.controllers.registry.state("objects.copy").enabled:
            self.controllers.objects.copy()

    def view_centre_hit(self):
        """Cheap availability check: no kernel height lookup (refreshes call it often)."""
        return self.view_centre_point(resolve_z=False) is not None

    def view_centre_point(self, *, resolve_z=True):
        doc = self.document
        if doc is None: return None
        if self.view_host.three_d_active() and self.terrain_view is not None:
            from PySide6.QtCore import QPointF
            surface = self.terrain_view
            try:
                if doc.kind == "space":
                    from ..d3d.overlays import view_ray
                    width,height = surface.width(),surface.height()
                    ray = view_ray(surface.effective_camera,width,height,width/2,height/2)
                    if ray is None or abs(ray[1][2]) < 1e-9: return None
                    distance = -ray[0][2]/ray[1][2]
                    if distance < 0: return None
                    x,y,_ = ray[0]+distance*ray[1]
                else:
                    pick = getattr(surface,"pick_terrain",None)
                    if not callable(pick): return None
                    hit = pick(QPointF(surface.width()/2, surface.height()/2))
                    if hit is None: return None
                    x,y = grid_to_world(*hit)
            except Exception:
                return None
        else:
            centre = self.view.mapToScene(self.view.viewport().rect().center())
            x, y = grid_to_world(centre.x(), -centre.y())
        if doc.kind == "land" and not (0 <= x <= (doc.width-1)*20 and 0 <= y <= (doc.height-1)*20):
            return None
        try:
            bounds = doc.playable_bounds() if doc.kind == "space" else None
            if bounds is not None and not all(min(lo,hi) <= value <= max(lo,hi)
                                               for value,lo,hi in zip((x,y),*bounds)):
                return None
            if not resolve_z:
                return float(x), float(y), 0.
            return kernel.object_position(doc.tree, doc.heights, x, y, 0.)
        except Exception:
            return None

    def _paste_point(self):
        point = self.view.cursor_world_position
        if point is None:
            centre = self.view.mapToScene(self.view.viewport().rect().center())
            point = (*grid_to_world(centre.x(), -centre.y()), 0.)
        return point

    def paste_selected(self, *_):
        if self.document is not None and self.controllers.registry.state("objects.paste").enabled:
            self.controllers.objects.paste(self._paste_point())

    def duplicate_selected(self, *_):
        if self.document is not None and self.controllers.registry.state("objects.duplicate").enabled:
            self.controllers.objects.duplicate()

    def _property_move(self, oid, x, y, z=None):
        if self.controllers.objects.move_object(oid, x, y, z) is not None:
            self._built_dock("properties").refresh_values()

    def _property_rotate(self, oid, heading):
        if self.controllers.objects.rotate_object(oid, heading) is not None:
            self._built_dock("properties").refresh_values()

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
        """The document's hook: a land obstacle's footprint from game XML
        (placement_tools.obstacle_footprint: dims, None or Unresolved, kept
        as it is: MapDocument.known_footprint refuses an edit that consults
        a failed one), cached by game, catalogue and type."""
        from ..placement_tools import obstacle_footprint
        if self.game_data is None or self.template_provider.xml is None:
            return None
        catalogue = self.template_provider.xml
        key = (id(self.game_data), id(catalogue), type_crc)
        cache = getattr(self, "_obstacle_footprints", {})
        if key not in cache:
            if getattr(self, "_footprints_cached_only", False):
                return None  # resolving on a worker (_push_obstacles)
            names = self._catalogue_names(catalogue)
            cache[key] = obstacle_footprint(self.game_data, catalogue, names, type_crc)
            self._obstacle_footprints = cache
        return cache[key]

    def _footprint_revision(self):
        """The revision of _obstacle_footprint's answers (the document's
        footprint_revision hook): the deliveries counted, and the game and
        catalogue they are keyed by."""
        return (getattr(self, "_footprint_deliveries", 0), id(self.game_data), id(self.template_provider.xml))

    def _catalogue_names(self, catalogue):
        """CRC -> type name of the catalogue's definitions, built once per catalogue."""
        names = getattr(self, "_obstacle_names", None)
        if names is None or names[0] is not catalogue:
            crc = kernel.import_kernel_module("crc").eaw_crc32
            names = (catalogue, {crc(name): name for name in catalogue.definitions})
            self._obstacle_names = names
        return names[1]

    def _layer_z_adjust(self, type_crc):
        """The type's Layer_Z_Adjust for the Vertical Offset field (pass54 §3)."""
        catalogue = self.template_provider.xml
        if catalogue is None:
            return None
        # Kept per catalogue object, as _catalogue_names is (an XmlCatalogue
        # is immutable): the Properties panel asks for every selected object.
        held = getattr(self, "_layer_z_values", None)
        if held is None or held[0] is not catalogue:
            held = self._layer_z_values = (catalogue, {})
        if type_crc not in held[1]:
            name = self._catalogue_names(catalogue).get(type_crc)
            held[1][type_crc] = None if name is None else layer_z_adjust(catalogue, name)
        return held[1][type_crc]

    def _placement_geometry(self, gx, gy, endx, endy, line):
        return self.controllers.objects.placement_geometry(gx, gy, endx, endy, line)

    def _preview_placement(self, gx, gy, endx, endy, line):
        objects = self.controllers.objects
        if self.document is None or objects.get("placement_type") is None:
            return
        points, heading, fallback = self._placement_geometry(gx, gy, endx, endy, line)
        self.view.preview_placement(objects.preview_positions(points, heading, fallback), heading)

    def _place_gesture(self, gx, gy, endx, endy, line):
        objects = self.controllers.objects
        if self.document is None or objects.get("placement_type") is None or not objects.can_place():
            return
        points, heading, fallback = self._placement_geometry(gx, gy, endx, endy, line)
        objects.place(points, heading, fallback, line)

    def _place_object(self, gx, gy):
        self._place_gesture(gx, gy, gx, gy, False)

    def _refresh_templates(self):
        # The object types the catalogue was built for; a delta that
        # changes them refreshes it again.
        self._object_types = frozenset(o.type_crc for o in getattr(self.document, "objects", ()))
        placement: QDockWidget | None = self._built_dock("placement")
        if placement is not None:
            placement.provider = self.template_provider
            placement.refresh()
            placement._template_inputs = self._template_inputs()
        self.controllers.objects.catalogue_changed()
        self.controllers.gameplay.catalogue_changed()
        self.controllers.overlays.catalogue_changed()      # the Symmetry layer's match keys (M6)
        self.controllers.request_refresh(self.controllers.objects)
        # Each map type's automatic layer (X5), at idle: never inside the
        # open, the catalogue load or the edit that brought a new type.
        call_later(0, self, self._sync_automatic_layers)

    def _sync_automatic_layers(self):
        """Set the document's {type CRC: automatic layer} from the catalogue
        (None without the game XML), keeping the entries already resolved
        against the same catalogue; a type the XML does not define maps to
        None (unknown: no automatic layer). Then the layers re-read it."""
        from .. import object_layers
        from ..templates import TemplateChoice
        doc = self.document
        if doc is None or not hasattr(doc, "automatic_layers"):
            return
        provider = self.template_provider
        xml = getattr(provider, "xml", None)
        if xml is None:
            mapping = None
        else:
            source = getattr(self, "_automatic_source", None)
            held = doc.automatic_layers if source is not None and source[0] == id(doc) and source[1] is xml else None
            mapping = dict(held or {})
            first = {}
            for obj in doc.objects:
                if obj.type_crc not in mapping:
                    first.setdefault(obj.type_crc, obj)
            for crc, obj in first.items():
                choice = TemplateChoice(provider.type_name(obj), "map", crc)
                known = provider.category(choice) != "Unknown"
                mapping[crc] = object_layers.CHIP_LAYER.get(provider.chip(choice)) if known else None
            if held is not None and mapping == held:
                mapping = held
            self._automatic_source = (id(doc), xml)
        if mapping is doc.automatic_layers:
            return
        doc.automatic_layers = mapping
        self.controllers.objects.layers_resolved()
        self.controllers.object_layers.layers_resolved()

    def _request_catalog_actions(self):
        """Coalesce availability changes from install/catalogue completions."""
        self._actions_requested = self._object_actions_requested = True
        if not self._shell_refresh_timer.isActive():
            self._shell_refresh_timer.start(0)

    def _template_inputs(self):
        provider = self.template_provider
        objects = self.controllers.objects
        return (provider, frozenset(o.type_crc for o in getattr(self.document,"objects",())), dict(provider.names), provider.index,
                dict(provider.game), provider.xml, objects.get("type_search"))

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
        self.controllers.camera.leaving()
        self._end_stroke()
        if self.document is None or not (self.document.editable or self.document.objects_editable):
            return False
        if not self._commit_pending_edits()[0]:
            return False
        if path is None and self.document.path is None:
            return self.save_as()
        try:
            options = {"recompute_lighting": self.controllers.session_controller.get("recompute_lighting")}
            result = self.document.save(**options) if path is None else self.document.save_copy(path, **options)
        except SaveRefused as exc:
            if exc.error_class == UNVERIFIED:
                self._sync_verification()
                self._offer_replay(error_message(exc))
            else:
                QMessageBox.critical(self, "Save refused", error_message(exc))
            self._request_actions()
            return False
        cells = ", ".join(f"{plane}: {count}" for plane, count in result.cell_counts.items()) or "0"
        lighting = "recomputed" if result.lighting_recomputed else "stale" if result.lighting_stale else "unchanged"
        error = getattr(result, "sidecar_error", None)
        sidecar = (f" | sidecar: not written ({error})" if error
                   else " | sidecar: written" if getattr(result, "sidecar_written", False) else "")
        self.statusBar().showMessage(
            f"{'Saved' if result.written else 'Unchanged'} {result.path.name} | "
            f"planes: {', '.join(result.changed_planes) or 'none'} | cells: {cells} | "
            f"clamps: {result.clamps} | objects: {result.object_operations} | lighting: {lighting} | backup: {result.backup_path or 'none'}"
            + sidecar)
        if error:
            # A partial save is a failed save: the recovery copy stays and
            # close or quit stops here (P8-D4).
            QMessageBox.warning(self, "Sidecar not saved",
                                f"The map was saved, but its editor sidecar was not: {error}. "
                                "The protect regions are still unsaved; save again or use Save As.")
            self._remember(result.path)
            self._request_actions()
            self.flush_chrome()
            return False
        self._remember(result.path)
        self._clear_autosave()
        # The title and Save state follow a save at once.
        self._request_actions()
        self.flush_chrome()
        self._settle_timer.start(collector.delay_ms())
        self.controllers.gameplay.saved()       # Check map on save, when the option is on
        return True

    def _sync_verification(self):
        """Show whether the map failed its whole-file check (RT3); report each
        failed pair once, as kernel refusals are reported (status bar, and
        a toast in the Modern shell)."""
        document = self.document
        failed = self.verification_failed
        self.verification_status.setVisible(failed)
        show = getattr(self.shell, "show_verification", None)
        if show is not None:
            show(failed)
        if not failed:
            if self.shell.name == "modern":
                self.shell.clear_warning(MAP_CHECK_ERROR_PREFIX, SAVE_CHECK_WARNING)
            return
        cause = document.verification_check.cause    # later pairs staged on it share it
        reported = self._verification_reported
        if reported is not None and reported() is cause:
            return
        self._verification_reported = weakref.ref(cause)
        self.controllers.session_controller.report(
            "error", f"{MAP_CHECK_ERROR_PREFIX} {document.verification_error}. Saving is blocked until "
                     "the edits are replayed from the last verified state (Save offers it).")

    @property
    def verification_failed(self):
        """Whether the map shown failed its whole-file check (saving blocked)."""
        return getattr(self.document, "verification", None) == "failed"

    def request_replay(self, _checked=False):
        """The Unverified indicator: offer the replay from the last verified
        state. Returns whether it replayed."""
        if not self.verification_failed:
            return False
        return self._offer_replay(f"the edited map failed the kernel's whole-file check "
                                  f"({self.document.verification_error})")

    def _offer_replay(self, reason):
        """A save refused because the map failed verification: offer the
        replay from the last verified state. Returns whether it replayed."""
        answer = QMessageBox.question(
            self, "Map check failed",
            f"Saving is blocked: {reason}.\n\nReplay every edit since the map was opened or last saved "
            "through the kernel's full checks? The replayed map replaces the current one as one "
            "undoable step; review it, then save again.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes:
            if self.shell.name == "modern":
                self.controllers.session_controller.report("warning", SAVE_CHECK_WARNING)
            else:
                self.statusBar().showMessage(SAVE_CHECK_WARNING)
            return False
        return self.replay_from_checkpoint()

    def replay_from_checkpoint(self):
        """Replay the map's edits from the last verified state (RT3)."""
        self._end_stroke()
        document = self.document
        if document is None:
            return False
        try:
            changed = document.replay_from_checkpoint()
        except Exception as exc:
            QMessageBox.critical(self, "Replay failed", error_message(exc))
            return False
        self._sync_verification()
        self.statusBar().showMessage("Replayed the edits from the last verified state"
                                     + (" (the map changed)" if changed else "")
                                     + "; review the map and save again")
        return True

    def _finish_verification(self):
        """At close, before the unsaved-changes prompt: run the owed check
        now, so a failure is known before Save is offered."""
        document = self.document
        if document is None or not document.dirty:
            return
        state = getattr(document, "verification", None)
        if state == "pending":
            self.idle_verifier.stop_wait()
            document.verify_now()
        if state not in (None, "verified"):
            self._sync_verification()     # the prompt and the indicator agree

    def save_as(self, _checked=False):
        if self.document is None:
            return False
        path, _ = QFileDialog.getSaveFileName(self, "Save map as", str(self.document.path or ""), "TED maps (*.ted)")
        return self.save_map(path=path) if path else False

    def _confirm_unsaved(self):
        if self.document is None or not self.document.dirty:
            return True
        text = "Save changes before continuing?"
        if self.verification_failed:
            text += ("\n\nThe edited map failed the kernel's whole-file check "
                     f"({self.document.verification_error}): Save offers to replay the edits "
                     "from the last verified state first.")
        answer = QMessageBox.question(self, "Unsaved map changes", text,
                                      QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                      | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            return self.save_map()
        if answer == QMessageBox.StandardButton.Discard:
            self._clear_autosave()
            return True
        return False

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and not getattr(self, "_closed", False):
            if not self.isActiveWindow() and getattr(self, "_input_watch", None) is not None:
                # Another application has the user: a due sweep cannot stall
                # a gesture. Not for a dialog or window of this one, which a
                # sweep would freeze on the GUI thread.
                active = QApplication.activeWindow()
                if (active is None or active is self) and collector.sweep_due() and not self._sweep_blocked():
                    self._stop_idle_wait()
                    collector.idle_sweep()
            # Back from another application: C10's lobby preview may have
            # been written or removed outside the editor (no file watcher).
            controllers = getattr(self, "controllers", None)
            if controllers is not None:
                controllers.gameplay.recheck_inputs()
            loop = getattr(self, "test_loop", None)
            if loop is not None:
                loop.recheck()          # the game's log folder, after a run (W7)

    def closeEvent(self, event):
        from .console_panel import ConsolePanel
        from .theme import set_default_variant
        self.renderer_recovery.cancel_retry()
        if self.interface_switcher.pending is not None:
            self.interface_switcher.abort("The window is closing")

        if not self.controllers.events.confirm_unsaved():
            event.ignore()
            return
        if not self.controllers.cinematics.confirm_unsaved():
            event.ignore()
            return
        animation_dialog: Any = getattr(self, "animation_dialog", None)   # created on first open
        if animation_dialog is not None and not animation_dialog.confirm_unsaved():
            event.ignore()
            return
        self._end_stroke()
        for panel in self.findChildren(ConsolePanel):
            panel.commit_limit()      # a time limit still being typed is saved, not lost
        if self._batch_dialog is not None:
            self._batch_dialog.commit_limit()
        self._finish_verification()
        if self._confirm_unsaved():
            # The theme default belongs to a live session: back to dark only
            # when this was the last window (tests open several at once).
            if not any(isinstance(other, MainWindow) and other is not self and not other._closed
                       for other in QApplication.topLevelWidgets()):
                set_default_variant("dark")
            self.renderer_recovery.cancel_recovery()
            if self.agent_bridge is not None:
                self.agent_bridge.stop()
            self._save_layout()
            self.thumbnail_manager.stop()
            self.thumbnail_manager.task_starter = None
            self.autosave_timer.stop()
            self._shell_refresh_timer.stop()
            self._chrome_timer.stop()
            self._settle_timer.stop()
            self._stop_idle_wait()
            self.idle_verifier.detach()
            self._overdue_sweep_timer.stop()
            self._release_timer.stop()
            collector.release()
            self._gui_collection_timer.stop()
            collector.return_automatic_collection(self._gui_collection_owner)
            kernel.forget_readonly_parses()
            self.test_loop.stop()       # follows no game further; closes or launches nothing
            self._close_generator_windows()
            self._detach_tasks()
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
            self.interface_switcher.release_parked()
            self.shell.unbind()
            self.binder.release()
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
            self.controllers.gameplay.mod_folder_changed()     # Check map's C10 input
            if self._game_root is not None:
                self.set_game_folder(self._game_root)
            else:
                self._loose_walks = LooseWalks()
        return path

    def mod_folder(self):
        """The mod folder Settings > Choose mod folder set, None without one."""
        folder = self.settings.value("modFolder", "")
        return Path(folder) if folder else None

    def show_check_panel(self):
        """Show Check map's findings: the Legacy dock or the Modern tab."""
        if self.shell is None:
            return
        if self.shell.name == "legacy":
            dock = self.check_dock
            if dock is not None:
                dock.show()
                dock.raise_()
            return
        panel = getattr(self.shell, "right_panel", None)
        if panel is not None and hasattr(panel, "check"):
            panel.tabs.setCurrentWidget(panel.check)

    def clear_mod_folder(self):
        self.settings.remove("modFolder")
        self.controllers.gameplay.mod_folder_changed()
        if self._game_root is not None:
            self.set_game_folder(self._game_root)
        else:
            self._loose_walks = LooseWalks()
            self.statusBar().showMessage("Mod folder cleared")

    def set_terrain_renderer(self, choice):
        # The tactical preview ends with its restore and says why (M11).
        self.controllers.tactical.end(True, RENDERER_SWITCH)
        self._retire_terrain_input()
        if self.renderer_recovery.retry_pending:
            self.renderer_recovery.cancel_retry()
        self.settings.setValue("terrainRenderer", choice)
        self.renderer_actions[choice].setChecked(True)
        self.controllers.session_controller.set("renderer", choice)
        failed = bool(self.renderer_failure)
        selected = self.view_host.current_workspace()
        self._terrain_failure_timer.stop()
        old = self.terrain_view
        if old is not None and hasattr(old, "cleanup"):
            old.cleanup()
        self.terrain_view = None
        self._textures_requested = self._object_assets_requested = self._particle_assets_requested = None
        self._terrain_dirty = True
        if failed:
            return self.renderer_recovery.retry()
        if old is not None:
            self._activate_3d()
            self.view_host.show_workspace(selected)
        self._dismiss_loaded_map_overlay()

    def _reset_map_camera(self):
        self.view_host.show_workspace(WORKSPACE_3D)
        view = self.terrain_view
        if view is not None and hasattr(view, "reset_map_camera"):
            view.reset_map_camera()
        else:
            self.statusBar().showMessage("The map camera is unavailable")

    def test_in_game(self, _checked=False):
        """Test in game (Ctrl+G): ask to save, let the dialog choose and store
        the game, mod and slot, then run Test again with them, so a running
        game is closed (or kept) and waited for exactly as on F5."""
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
        folder = self.settings.value("modFolder", "")
        dialog = TestGameDialog(doc, self.settings, self.game_data, self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._mod_folder_may_have_changed(folder)
        if not accepted:
            return False
        return self.test_again()

    def _mod_folder_may_have_changed(self, before: str) -> None:
        """The Test in Game dialog stores the mod folder Settings > Choose
        mod folder sets too; Check map's C10 reads it."""
        if self.settings.value("modFolder", "") != before:
            self._loose_walks = LooseWalks()
            self.controllers.gameplay.mod_folder_changed()

    def _test_again_settings(self, doc):
        """The remembered game folder, mod folder, slot and Windowed choice,
        or None and why they cannot be used for this map."""
        settings = self.settings
        root, mod = str(settings.value("gameFolder", "") or ""), str(settings.value("modFolder", "") or "")
        slot = str(settings.value("testGameSlot", "") or "").strip().upper()
        if not slot:
            return None, "no skirmish slot is remembered"
        if not root:
            return None, "no game folder is remembered"
        if not mod:
            return None, "no mod folder is remembered"
        try:
            testgame.game_executable(root)
            testgame.check_destination(root, mod, slot)
        except ValueError as exc:
            return None, str(exc)
        kind = str(getattr(doc, "kind", "") or "").upper()
        if not slot.startswith(f"_MP_{kind}_"):
            return None, f"the remembered slot {slot} is not a {kind.lower() or 'matching'} slot"
        windowed = settings.value("testGameWindowed", True, type=bool)
        return (Path(root), Path(mod), slot, windowed), ""

    def test_again(self, _checked=False):
        """Test again (F5, Phase 7 W7): save, install to the remembered slot
        and mod, export the slot's lobby preview, then close a running game if
        allowed and launch. The closing, the wait and the launch run from
        ``test_loop``'s timers, never a wait on this thread. Without
        remembered settings the Test in Game dialog asks for them first."""
        self._end_stroke()
        doc = self.document
        if doc is None:
            return False
        loop = self.test_loop
        loop.advance()            # a launcher that exited since the last poll is in the hand-over now
        if loop.busy:
            self.statusBar().showMessage(loop.busy_reason())
            return False
        remembered, reason = self._test_again_settings(doc)
        if remembered is None:
            folder = self.settings.value("modFolder", "")
            dialog = TestGameDialog(doc, self.settings, self.game_data, self, title="Test again")
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            self._mod_folder_may_have_changed(folder)
            if not accepted:
                self.statusBar().showMessage(f"Test again cancelled ({reason})")
                return False
            remembered, reason = self._test_again_settings(doc)
            if remembered is None:
                self.statusBar().showMessage(f"Test again stopped: {reason}")
                return False
        root, mod, slot, windowed = remembered
        # The save gate, always: panel drafts can be pending on a clean map,
        # and only committing them makes it dirty.
        ok, reason = self._commit_pending_edits()
        if not ok:
            self.statusBar().showMessage(f"Test again stopped: {reason}")
            return False
        if (doc.dirty or doc.path is None) and not self.save_map():
            self.statusBar().showMessage("Test again stopped: the map was not saved")
            return False
        try:
            installed = testgame.install_test_map(doc.path, root, mod, slot)
        except Exception as exc:
            return self._test_again_failed(error_message(exc))
        notes = [f"installed {installed.name}"]
        if export_preview_setting(self.settings):
            notes.append(self._export_slot_preview(doc, root, mod, slot))
        try:
            # Held handles, validated through themselves (P7-K4): the
            # process asked about is the process closed, whatever its id
            # names by the time the answer comes.
            running = loop.detect(root)
        except Exception as exc:
            return self._test_again_failed(f"Could not check for a running game: {error_message(exc)}. "
                                           f"The map was installed; nothing was launched.")
        try:
            close = False
            if running:
                policy = close_running_setting(self.settings)
                if policy == "Ask":
                    answer = QMessageBox.question(
                        self, "Close the running game?",
                        f"The game is running (process {', '.join(str(p.pid) for p in running)}). Close it "
                        f"and launch the test? It is asked to close, and terminated if it has not closed "
                        f"after {loop.close_timeout:g} s.",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No)
                    close = answer == QMessageBox.StandardButton.Yes
                else:
                    close = policy == "Always"
            if self._closed or self.document is not doc:
                for process in running:
                    process.release()
                self.statusBar().showMessage("Test again stopped: the map was replaced while it asked; "
                                             "nothing was closed or launched")
                return False
        except BaseException:
            for process in running:
                process.release()
            raise
        loop.start(root, mod, windowed, running, close, notes)     # takes the handles over
        return True

    def _test_again_failed(self, text):
        self.statusBar().showMessage(f"Test again failed: {text}")
        QMessageBox.critical(self, "Test again failed", text)
        return False

    def _export_slot_preview(self, doc, root, mod, slot):
        """Write the slot's lobby preview; the status note it leaves. A
        preview TED-Edit did not write is kept as .bak first; a failure leaves
        the old file and is reported, and the test still runs."""
        if getattr(doc, "heights", None) is None:
            return "no map preview (a space map has no terrain to draw)"
        key = f"testGame/previewHash/{slot}"
        try:
            path = testgame.slot_preview_path(mod, slot, game_root=root)
            backup = testgame.preview_backup(path, str(self.settings.value(key, "") or "") or None)
            image = render_preview(doc, self.game_data)
            written, digest = testgame.write_slot_preview(path, image)
        except Exception as exc:
            return f"the map preview was not written: {error_message(exc)}"
        self.settings.setValue(key, digest)
        self.controllers.gameplay.inputs_changed()     # C10 reads whether a preview exists
        note = f"map preview {written.name}"
        if backup is not None:
            note += f" (the preview TED-Edit had not written was kept as {backup.name})"
        return note

    def _test_loop_changed(self):
        loop = self.test_loop
        self.statusBar().showMessage("Test again: " + "; ".join((*loop.notes, loop.message)))

    def export_original_map_preview(self) -> bool:
        self._end_stroke()
        source: MapDocument | MapModel | None = self.document if self.document is not None else self.model
        if source is None:
            return False
        game_data: GameData | None = self.game_data
        folder: str | None = self.choose_mod_folder()
        if not folder:
            return False
        try:
            path: Path = map_preview_path(source, folder)
            image: np.ndarray = render_map_preview(source, self.game_data or game_data)
            dialog: PreviewDialog = PreviewDialog(image, path, self)
            dialog.setWindowTitle("Generate Map Preview Image")
            dialog.replace.setText("Replace the existing map preview")
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            written: Path = export_map_preview(path, image, overwrite=dialog.overwrite)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Map preview export failed", error_message(exc))
            return False
        self.statusBar().showMessage(f"Map preview written: {written}")
        return True

    def export_lobby_preview(self) -> bool:
        self._end_stroke()
        if self.model is None:
            return False
        # A space map has no heightfield and exports Rendered only.
        is_space: bool = self.document is not None and self.document.kind == "space"
        if self.model.heights is None and not is_space:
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
            flat, rendered, rendered_unavailable = self._render_lobby_sources(source, self.game_data or game_data)
            if flat is None and rendered is None:
                QMessageBox.information(self, "Export map preview", rendered_unavailable)
                return False
            flat_unavailable: str = "" if flat is not None else FLAT_NEEDS_HEIGHTFIELD_REASON
            dialog = PreviewDialog(flat, path, self, rendered_rgba=rendered,
                                   rendered_unavailable=rendered_unavailable, flat_unavailable=flat_unavailable)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            written = export_preview(source, path=path, rgba=dialog.image, overwrite=dialog.overwrite)
        except Exception as exc:
            QMessageBox.critical(self, "Map preview export failed", error_message(exc))
            return False
        self.statusBar().showMessage(f"Map preview written: {written}")
        self.controllers.gameplay.inputs_changed()   # C10 reads whether the preview exists
        return True

    def _render_lobby_sources(self, source: "MapDocument | MapModel", game_data: "GameData | None"
                              ) -> tuple[np.ndarray | None, np.ndarray | None, str]:
        """The Flat image (None without a heightfield), the Rendered image (None
        when it cannot be made) and the reason Rendered is unavailable."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            flat: np.ndarray | None = None if self.model.heights is None else render_preview(source, game_data)
            rendered, rendered_unavailable = self._try_rendered_preview(source)
        finally:
            QApplication.restoreOverrideCursor()
        return flat, rendered, rendered_unavailable

    def _try_rendered_preview(self, source: "MapDocument | MapModel") -> tuple[np.ndarray | None, str]:
        """The Rendered image and "", or None and why it is unavailable."""
        # Flat export worked before Rendered existed; an optional source failing
        # must not take it away, so any Rendered error becomes a greyed-out reason.
        try:
            return render_rendered_preview(self.terrain_view, source), ""
        except RenderedPreviewUnavailable as reason:
            return None, str(reason)
        except Exception as error:
            _LOG.exception("Rendered map preview failed")
            return None, f"Rendered failed: {error}"

    def _detach_tasks(self):
        """Cancel queued workers and cut running ones off from the closing window.

        A running QRunnable cannot be stopped; it finishes on its own and its
        result is dropped, so it can neither reach the released docks nor
        chain a further load (templates -> xml) after the window closed.
        """
        self._closed = True
        animation_dialog: Any = getattr(self, "animation_dialog", None)
        if animation_dialog is not None:
            animation_dialog.close()
        self._background_ready.set()  # let in-flight jobs finish and drop their results
        self.controllers.gameplay.stop_runs()   # a running balance report stops at its next check
        self.controllers.generators.stop_runs()     # an erosion or auto-paint job stops at its next iteration
        self.controllers.scripting.stop_runs()      # a batch is cancelled and joined (CLOSE_WAIT_S)
        getattr(self, "_task_callbacks", {}).clear()
        cancel_object_templates()  # a templates job blocked on its workers returns at once
        pool = QThreadPool.globalInstance()
        for task in (*self._tasks.values(), *self._autosave_running):
            if not isinstance(task, Task):
                continue   # tests substitute _start_task and record bare operations
            # A finished task whose result is still queued was already
            # auto-deleted by the pool, possibly between the check and the
            # take; only its signals object remains. A taken task stays
            # parented to the pool until exit, which closing this window is.
            if shiboken6.isValid(task):
                try:
                    pool.tryTake(task) or map_load_pool().tryTake(task)
                except RuntimeError:
                    pass
            task.signals.finished.disconnect()
        self._tasks.clear()
        self._task_start_timer.stop()
        self._task_hold_timer.stop()
        self._queued_tasks.clear()
        self._tasks_held_since = None
        self._task_delivery_timer.stop()
        self._deferred_task_results.clear()
        self._autosave_running.clear()
        self._autosave_task = None

    def run_background(self, name, operation, deliver):
        """Run ``operation`` on the task pool and hand its result (or the
        exception it raised) to ``deliver`` on the GUI thread. The window
        keeps only a weak reference to ``deliver``; a result arriving after
        its owner or the window is gone is dropped."""
        import weakref
        self._background_serial = getattr(self, "_background_serial", 0) + 1
        key = (TaskKind.CALLBACK, self._game_generation, self._map_generation, name, self._background_serial)
        callbacks = getattr(self, "_task_callbacks", None)
        if callbacks is None:
            callbacks = self._task_callbacks = {}
        callbacks[key] = weakref.WeakMethod(deliver)
        self._start_task(key, operation)
        return key

    def ensure_occupancy(self):
        """True when every type on the land map has its obstacle footprint
        and runtime occupancy; otherwise starts reading the missing ones on
        a worker (the gameplay controller hears when they arrive)."""
        document = self.document
        if document is None or document.kind != "land":
            return True
        missing = self._uncached_footprints({obj.type_crc for obj in document.objects})
        if missing:
            self._resolve_footprints(missing)
            return False
        return True

    def _start_task(self, key, operation, *, at_once=False):
        if self._closed:
            return
        task = Task(key, operation, self._background_ready)
        self._tasks[key] = task
        task.signals.finished.connect(self._task_finished)
        self._update_progress()
        if at_once or key[0] in LANE_AT_ONCE:
            # Work the GUI thread's own open overlaps with (its numpy and Qt
            # parts release the GIL): on the map-load lane, ahead of the
            # asset tasks the quiet period queues.
            map_load_pool().start(task)
            return
        self._queued_tasks.append(task)
        # Begin the quiet period on an event-loop turn, after startup/show work.
        call_later(0, self, self._schedule_task_starts)

    def _schedule_task_starts(self, *_):
        if not self._closed and self._queued_tasks and not self._task_start_timer.isActive():
            self._task_start_timer.start(100)

    @Slot()
    def _start_queued_tasks(self):
        if self._closed:
            return
        if not self._background_ready.is_set() or self._shell_refresh_depth:
            # Switch completion schedules another quiet turn. A standalone
            # refresh scope has no finished signal, so retry it at idle.
            if self.interface_switcher.pending is None:
                self._task_start_timer.start(25)
            return
        tasks, self._queued_tasks = self._queued_tasks, []
        held = [task for task in tasks if task.key[0] in HELD_TASKS]
        if held and self._objects_arriving() and not self._held_too_long():
            # Kept queued until the objects are up (_load_progressed looks
            # again), or until the fallback delay from the first hold.
            if self._tasks_held_since is None:
                self._tasks_held_since = monotonic()
                self._task_hold_timer.start(LOAD_RESUME_FALLBACK_MS)
            self._queued_tasks = held
            tasks = [task for task in tasks if task.key[0] not in HELD_TASKS]
        else:
            self._tasks_held_since = None
            self._task_hold_timer.stop()
        pool = QThreadPool.globalInstance()
        lane = {name: rank for rank, name in enumerate(MAP_LOAD_TASKS)}
        for task in tasks:
            if task.key[0] not in lane:
                pool.start(task)
        for task in sorted((task for task in tasks if task.key[0] in lane), key=lambda task: lane[task.key[0]]):
            map_load_pool().start(task)

    def _drop_stale_map_tasks(self):
        """A new map or game: the previous one's lane tasks that have not
        started never run (their results would only be dropped), so the new
        map's textures do not wait behind them on the one-worker lane."""
        current = (self._game_generation, self._map_generation)
        lane = map_load_pool()
        for key, task in list(self._tasks.items()):
            if key[0] not in MAP_LOAD_TASKS or tuple(key[1:3]) == current:
                continue
            if task in self._queued_tasks:
                self._queued_tasks.remove(task)
            else:
                try:
                    taken = shiboken6.isValid(task) and lane.tryTake(task)
                except RuntimeError:
                    taken = False
                if not taken:
                    continue   # running or done: its delivery is dropped as stale
            del self._tasks[key]
            task.signals.finished.disconnect()
        self._update_progress()

    @Slot()
    def _hold_expired(self):
        # The timer's own timeout ends the hold: a coarse timer may fire a
        # little before the clock says the fallback delay has passed.
        if self._tasks_held_since is not None:
            self._tasks_held_since = monotonic() - LOAD_RESUME_FALLBACK_MS / 1000
        self._start_queued_tasks()

    def _held_too_long(self):
        since = self._tasks_held_since
        return since is not None and monotonic() - since >= LOAD_RESUME_FALLBACK_MS / 1000

    def _update_progress(self) -> None:
        # Only map-load keys carry a map generation; catalogue jobs belong to the game.
        active: list[str] = []
        for key in self._tasks:
            if key[0] in (TaskKind.THUMBNAILS, TaskKind.THUMBNAIL_SOURCES) or key[1] != self._game_generation:
                continue
            if key[0] in MAP_LOAD_TASKS and key[2] != self._map_generation:
                continue
            active.append(key[0])
        self.progress.setText("Indexing object names…" if TaskKind.NAMES in active else
                              "Loading terrain textures…" if TaskKind.TEXTURES in active else
                              "Loading map objects…" if TaskKind.OBJECT_ASSETS in active else
                              "Loading particles…" if TaskKind.PARTICLE_ASSETS in active else
                              "Loading feature textures…" if TaskKind.FEATURE_TEXTURES in active else
                              "Building object templates…" if TaskKind.TEMPLATES in active else
                              "Loading XML object catalogue…" if TaskKind.XML in active else "")

        if self.shell.name == "legacy":
            self.shell.status.show_progress(self.progress.text())
        if self._map_load_overlay_timer.isActive():
            self.view_host.map_load_overlay.progress.setText(self.progress.text())

    @property
    def game_generation(self):
        """Bumped by every game switch: background results read under an
        earlier one are stale (the analysis layers compare it at delivery)."""
        return self._game_generation

    def set_game_folder(self, root: str | Path | None) -> None:
        self._loose_walks = LooseWalks()
        self._hide_map_load_overlay()
        self.thumbnail_manager.reset_install()
        self._game_generation += 1
        self.controllers.overlays.game_changed()      # an earlier game's Openness or Symmetry is stale (M6)
        self.controllers.transfer.game_changed()      # an import planned under the old game is stale (M7)
        self.controllers.backdrop.game_changed()      # the backdrop type list read under it too (M9)
        self._drop_stale_map_tasks()
        cancel_object_templates()
        previous = self._game_root, self._mods
        self._game_root = Path(root) if root else None
        self.game_data = None
        self.controllers.environment.set_resource_choices({})
        self.controllers.tactical.game_changed()       # the camera table is the built-in one until the next is read (M11)
        # Parsed object types, ALOs and textures are shared by one installation's loads.
        self._object_asset_cache = None
        self._set_selection_assets(None)
        self._particle_asset_cache = None
        mod = self.settings.value("modFolder", "")
        self._mods = (Path(mod),) if mod else ()
        if (self._game_root, self._mods) != previous:
            # The previous install's XML (~100 MB on FoC) is never read again;
            # re-applying the same one keeps a parse that may be in flight.
            forget_parsed_xml()
        self.template_provider.game = {}
        self.template_provider.xml = None
        self._thumbnails_parked = None
        self._thumbnail_resume_timer.stop()
        self._request_catalog_actions()
        self._set_texture_catalog(None)
        self._refresh_track_textures()
        self.set_type_names({})
        self.schedule_budget()          # the lights were the previous install's models (now "?")
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._feature_textures_requested = None
        self._slot_thumbnails_requested = None
        self.controllers.texture.clear_thumbnails()   # read from the previous install (QOL 2.5)
        self.view.set_feature_textures(None, {})
        self.controllers.decals.set_atlas(None)
        self.controllers.tracks.set_texture_images({})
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
        self._start_task((TaskKind.NAMES, self._game_generation), lambda: index_install(selected, **options))

    @Slot(object, object)
    def _task_finished(self, key: tuple[Any, ...], result: Any) -> None:
        # A result posted just before close can still arrive after the disconnect.
        if self._closed:
            return
        self._tasks.pop(key, None)
        # Qt can deliver finished jobs while waiting for the first native frame.
        # Install/asset completion may rebuild panels or chain more jobs; keep
        # that work outside the entire switch, including rollback and recovery.
        if self.interface_switcher.pending is not None or self._shell_refresh_depth:
            self._deferred_task_results.append((key, result))
            self._schedule_task_delivery()
            return
        try:
            self._apply_task_result(key, result)
        finally:
            self._after_task(key)

    def _schedule_task_delivery(self, *_):
        if not self._closed and self._deferred_task_results and not self._task_delivery_timer.isActive():
            # Leave a quiet turn after native presentation. A rapid next switch
            # keeps the batch parked, instead of rebuilding the just-parked UI.
            self._task_delivery_timer.start(100)

    @Slot()
    def _deliver_task_results(self):
        if self._closed:
            return
        if self.interface_switcher.pending is not None or self._shell_refresh_depth:
            # No repeated polling during a switch: finished schedules delivery.
            if self.interface_switcher.pending is None:
                self._task_delivery_timer.start(25)
            return
        token = self._begin_shell_refresh()
        try:
            while self._deferred_task_results and not self._closed:
                if self.interface_switcher.pending is not None:
                    self._schedule_task_delivery()
                    break
                key, result = self._deferred_task_results.pop(0)
                try:
                    self._apply_task_result(key, result)
                except Exception as exc:
                    self.statusBar().showMessage(f"Background {key[0]} installation failed. {error_message(exc)}")
                finally:
                    self._after_task(key)
        finally:
            self._end_shell_refresh(token)

    def _apply_task_result(self, key: tuple[Any, ...], result: Any) -> None:
        """Installs one background task's result through the handler for its TaskKind (key[0])."""
        self._update_progress()
        if key[0] == TaskKind.CALLBACK:
            # run_background: the owner checks its own inputs, whatever the
            # game or map generation now is.
            deliver = getattr(self, "_task_callbacks", {}).pop(key, None)
            method = None if deliver is None else deliver()
            if method is not None:
                method(result)
            return
        if key[1] != self._game_generation:
            return
        # MainWindow, not self: tests deliver results to stand-in windows.
        handler: Callable[[MainWindow, tuple[Any, ...], Any], None] | None = (
            MainWindow._TASK_RESULT_HANDLERS.get(key[0]))
        # A kind without a handler (terrain_prep) only warms caches in the worker: no result to install.
        if handler is not None:
            handler(self, key, result)

    def _apply_thumbnails_result(self, key: tuple[Any, ...], result: Any) -> None:
        self.thumbnail_manager.accept_fingerprints(key[2], result)

    def _apply_thumbnail_sources_result(self, key: tuple[Any, ...], result: Any) -> None:
        if key[2] != self.thumbnail_manager.generation:
            return
        if isinstance(result, Exception):
            self.thumbnail_manager.drop_last_session_cards()
            self.statusBar().showMessage(f'Thumbnails unavailable. {result}')
        elif self._map_loading():
            # Fingerprinting is seconds of background Python: started now
            # it would share the GIL with the map's own asset uploads. It
            # starts when the load ends (_load_progressed), or after the
            # fallback delay should the 3D view stop presenting first.
            self._thumbnails_parked = (key[2], result)
            self._thumbnail_resume_timer.start(LOAD_RESUME_FALLBACK_MS)
        else:
            self._launch_thumbnails(key[2], result)

    def _apply_names_result(self, key: tuple[Any, ...], result: Any) -> None:
        self._request_catalog_actions()
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Game data unavailable; showing CRCs. {result}")
            return
        self.game_data, names = result
        # Cached cards show now; the thumbnail pass confirms them once the XML catalogue arrives.
        self.thumbnail_manager.load_last_session_cards(self.game_data)
        from ..gamedata import GameData, load_environment_choices
        environment_data: GameData = self.game_data
        self._start_task((TaskKind.ENVIRONMENT_CHOICES, self._game_generation),
                         lambda: load_environment_choices(environment_data))
        self.controllers.tactical.game_changed()   # its TACTICALCAMERAS table (M11)
        root = self.game_data.root
        options = {"mods": self._mods} if self._mods else {}
        self._start_task((TaskKind.TEMPLATES, self._game_generation),
                         lambda: build_object_templates(root, names, **options))
        self._set_texture_catalog(getattr(self.game_data, "texture_catalog", None))
        self._refresh_track_textures()
        self.settings.setValue("gameFolder", str(self.game_data.root))
        self.set_type_names(names)
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_game_data"):
            self.terrain_view.set_game_data(self.game_data)
        self.statusBar().showMessage(f"Game data ready: {len(names)} object type names{self._mod_status()}")
        self._request_textures()
        self._request_object_assets()
        self._request_feature_textures()
        self._request_slot_thumbnails()

    def _apply_environment_choices_result(self, key: tuple[Any, ...], result: Any) -> None:
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Environment choices unavailable: {result}")
        else:
            self.controllers.environment.set_resource_choices(result)

    def _apply_templates_result(self, key: tuple[Any, ...], result: Any) -> None:
        self._request_catalog_actions()
        root = self._game_root
        options = {"mods": self._mods} if self._mods else {}
        self._start_task((TaskKind.XML, self._game_generation), lambda: build_xml_catalogue(root, **options))
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Object templates unavailable. {result}")
            return
        self.template_provider.game = result
        self._refresh_templates()
        land = len(result["land"].templates) if "land" in result else 0
        space = len(result["space"].templates) if "space" in result else 0
        self.statusBar().showMessage(f"Object templates ready: {land} land, {space} space{self._mod_status()}")

    def _apply_xml_result(self, key: tuple[Any, ...], result: Any) -> None:
        self._request_catalog_actions()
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
        # The Footprints layer's types can resolve now (X3).
        self.controllers.overlays.footprints_arrived()
        if isinstance(result, Exception):
            self.thumbnail_manager.drop_last_session_cards()
            self.statusBar().showMessage(f"XML object catalogue unavailable. {result}")
        else:
            # Every DATA/XML tree (definitions.parsed_xml, about 500k
            # objects) lives for the session. It usually arrives after the
            # opening settle froze the heap, and left young every later
            # full collection rescans it: about 150 ms on the GUI thread,
            # wherever the allocation count happens to trigger one (an
            # interface switch, a brush stamp). Freeze it with the heap,
            # as a published read-only parse is (collector.retain).
            collector.retain()
            objects: QDockWidget | None = self._built_dock("objects")
            if objects is not None:
                objects.sync_categories()
            self.statusBar().showMessage(f"XML object catalogue ready: {len(result.names)} types{self._mod_status()}")
            self._start_thumbnails(result)

    def _apply_range_radii_result(self, key: tuple[Any, ...], result: Any) -> None:
        # Installed only for the inputs it was resolved from: the whole
        # identity (game, catalogue, map kind) must still be current.
        identity, types = key[1:-1], key[-1]
        if identity == self._range_context()[0]:
            if isinstance(result, Exception):
                result = dict.fromkeys(types)           # unknown, not empty
            self._range_radii.update({self._range_key(t, identity): r for t, r in result.items()})
            self._push_ranges()

    def _apply_footprints_result(self, key: tuple[Any, ...], result: Any) -> None:
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Obstacle footprints unavailable. {result}")
            # Unresolved, not empty: the layers count them as unknown. Cached
            # for this game and catalogue, so a persistent failure is not
            # re-queued on every edit; a game or catalogue change retries.
            from ..placement_tools import Unresolved
            catalogue, failure = self.template_provider.xml, result
            names = self._catalogue_names(catalogue) if catalogue is not None else {}
            result = {t: (Unresolved(names.get(t), f"the footprint worker failed: {failure}"), None)
                      for t in key[4]}
        if key[2:4] == (id(self.game_data), id(self.template_provider.xml)):
            cache = getattr(self, "_obstacle_footprints", {})
            cache.update({self._footprint_key(t): footprint for t, (footprint, _) in result.items()})
            self._obstacle_footprints = cache
            runtime = getattr(self, "_occupancies", {})
            runtime.update({self._footprint_key(t): value for t, (_, value) in result.items()})
            self._occupancies = runtime
            # Every delivery, success or failure, moves the revision:
            # the tools drop their previews' footprints.
            self._footprint_deliveries = getattr(self, "_footprint_deliveries", 0) + 1
            self._push_obstacles()
            self.controllers.objects.footprints_changed()
            self.controllers.gameplay.occupancy_arrived()
            self.controllers.overlays.footprints_arrived()

    def _apply_feature_composite_result(self, key: tuple[Any, ...], result: Any) -> None:
        if key[2] != self._map_generation or key[3] != self._feature_composite_serial:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"3D feature preview unavailable. {result}")
            return
        self._feature_composite = result
        self._apply_terrain_features()

    def _apply_slot_thumbnails_result(self, key: tuple[Any, ...], result: Any) -> None:
        # Only the latest request: an older one (other slot names)
        # delivered late must not replace the newer thumbnails.
        if key != self._slot_thumbnails_requested or key[2] != self._map_generation:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Slot thumbnails unavailable. {result}")
            return
        images, _failures = result
        self.controllers.texture.set_thumbnails(key[3], images)

    def _apply_feature_textures_result(self, key: tuple[Any, ...], result: Any) -> None:
        # Only the latest request: an older one delivered late must not replace it.
        if key != self._feature_textures_requested or key[2] != self._map_generation:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Feature textures unavailable. {result}")
            return
        atlas, images, failures, *previews = result
        self.view.set_feature_textures(atlas, images, previews[0] if previews else None)
        self.controllers.decals.set_atlas(atlas)
        self.controllers.tracks.set_texture_images(images)
        self._rebuild_terrain_features()
        if failures:
            self.statusBar().showMessage("Feature texture fallbacks: " + "; ".join(failures))

    def _apply_object_assets_result(self, key: tuple[Any, ...], result: Any) -> None:
        if key != self._object_assets_requested:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Map objects unavailable in the 3D view. {result}")
            return
        _family, _game_generation, _map_generation, _request, is_selection_only = (
            key
        )
        if not is_selection_only and hasattr(
            self.terrain_view, "set_object_assets"
        ):
            self.terrain_view.set_object_assets(result)
        self._set_selection_assets(result)
        self.schedule_budget()          # the lights of the models now loaded
        self._request_particle_assets()

    def _apply_particle_assets_result(self, key: tuple[Any, ...], result: Any) -> None:
        if key != self._particle_assets_requested or self.terrain_view is None:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Particles unavailable in the 3D view. {result}")
            return
        if hasattr(self.terrain_view, "set_particle_assets"):
            self.terrain_view.set_particle_assets(result)

    def _apply_textures_result(self, key: tuple[Any, ...], result: Any) -> None:
        # Only the latest request, and only while a 3D view can take it.
        if key != self._textures_requested or self.terrain_view is None:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Textures unavailable; using palette colours. {result}")
            if hasattr(self.terrain_view, "expect_textures"):
                self.terrain_view.expect_textures(0)
            return
        images, failures = result
        if getattr(self.terrain_view, "raw_texture_slots", None) is not None:
            self.terrain_view.set_texture_bytes(images)
            self._request_particle_assets()
        else:
            self.terrain_view.set_textures(images)
        self.statusBar().showMessage(f"Loaded {len(images)} terrain textures; {len(failures)} fallbacks{self._mod_status()}")

    _TASK_RESULT_HANDLERS: dict[TaskKind, Callable[..., None]] = {
        TaskKind.THUMBNAILS: _apply_thumbnails_result,
        TaskKind.THUMBNAIL_SOURCES: _apply_thumbnail_sources_result,
        TaskKind.NAMES: _apply_names_result,
        TaskKind.ENVIRONMENT_CHOICES: _apply_environment_choices_result,
        TaskKind.TEMPLATES: _apply_templates_result,
        TaskKind.XML: _apply_xml_result,
        TaskKind.RANGE_RADII: _apply_range_radii_result,
        TaskKind.FOOTPRINTS: _apply_footprints_result,
        TaskKind.FEATURE_COMPOSITE: _apply_feature_composite_result,
        TaskKind.SLOT_THUMBNAILS: _apply_slot_thumbnails_result,
        TaskKind.FEATURE_TEXTURES: _apply_feature_textures_result,
        TaskKind.OBJECT_ASSETS: _apply_object_assets_result,
        TaskKind.PARTICLE_ASSETS: _apply_particle_assets_result,
        TaskKind.TEXTURES: _apply_textures_result,
    }

    def _mod_status(self):
        return f"; active mod: {self._mods[-1]}" if self._mods else ""

    def _start_thumbnail_task(self, generation, operation):
        self._start_task((TaskKind.THUMBNAILS, self._game_generation, generation), operation)

    def _start_thumbnails(self, catalogue):
        from .background import thumbnail_sources
        if self.game_data is None:
            return
        self._thumbnails_parked = None
        self._thumbnail_resume_timer.stop()
        # Resolver construction and fingerprinting both stay on the task pool.
        # The asset browser shows the open map's kind: index those types first.
        shown = getattr(self.session.map_document, 'kind', 'land')
        kinds = sorted(('land', 'space'), key=lambda kind: kind != shown)
        choices = [(name, kind) for kind in kinds for name in catalogue.offered[kind]]
        manager = self.thumbnail_manager
        manager.stop()
        data = self.game_data
        root, mods, cache_root = data.root, tuple(getattr(data, 'mods', ()) or ()), getattr(data, 'cache_root', None)
        def prepare():
            assets, xml = thumbnail_sources(root, mods, cache_root)
            return assets, xml, choices
        self._start_task((TaskKind.THUMBNAIL_SOURCES, self._game_generation, manager.generation), prepare)

    def set_type_names(self, names):
        resolved = {}
        if self.template_provider.index is not None:
            crc = kernel.import_kernel_module("crc").eaw_crc32
            resolved.update({crc(name): name for name in self.template_provider.index.templates})
        resolved.update(names)
        self.type_names = resolved
        objects: QDockWidget | None = self._built_dock("objects")
        if objects is not None:
            objects.set_type_names(resolved)
        self.view.set_type_names(resolved)
        self.template_provider.names = dict(resolved)
        self._refresh_templates()
        self._update_cinematic()
        # Hover and selection readouts name types; refresh them for the new names.
        self.controllers.objects.readout_changed.emit()

    def _launch_thumbnails(self, generation, sources):
        self._thumbnails_parked = None
        self._thumbnail_resume_timer.stop()
        if generation != self.thumbnail_manager.generation or self.game_data is None:
            return   # stopped (a game change) since the sources were prepared
        assets, xml, choices = sources
        try:
            self.thumbnail_manager.start(assets, xml, choices)
        except Exception as exc:  # thumbnails never break a game load (§6)
            self.thumbnail_manager.stop()
            self.thumbnail_manager.drop_last_session_cards()
            self.statusBar().showMessage(f'Thumbnails unavailable. {exc}')

    def _launch_parked_thumbnails(self):
        if self._thumbnails_parked is not None:
            self._launch_thumbnails(*self._thumbnails_parked)

    def _resume_thumbnails(self):
        """Start the thumbnails parked behind a map load once it is over."""
        if self._thumbnails_parked is not None and not self._map_loading():
            self._launch_thumbnails(*self._thumbnails_parked)

    def update_title(self) -> None:
        """``<map> * <separator> TED-Edit``, or ``TED-Edit`` with no map; the
        separator is the mounted shell's (title_separator)."""
        doc = self.document
        dirty = doc is not None and doc.dirty
        path = doc.path if doc is not None else self.model.path if self.model else None
        name = path.name if path else "Untitled" if doc is not None else None
        self.setWindowTitle(f"{name}{' *' if dirty else ''}{self.title_separator}TED-Edit" if name else "TED-Edit")

    def _tab_changed(self, index: int) -> None:
        if workspace_at(index) == WORKSPACE_3D:
            self._activate_3d()
        self._request_actions()
        self._resume_thumbnails()
        # The renderer can't finish uploading while the 2D workspace is active.
        self._dismiss_loaded_map_overlay()

    def _activate_3d(self, *, retry: bool = False) -> None:
        self._end_stroke()
        if self.terrain_view is None and self.renderer_failure and not retry:
            return  # Retry 3D, or choosing a 3D renderer, starts it again (§2.5)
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
                self.terrain_view = view
                self._push_bounds()
                self._push_ranges()
                self._sync_outside_dim()
                self._set_selection_assets(self.view.selection_assets)
                self._grid_dirty = self._reference_dirty = True
                self._push_grid()
                self._schedule_reference()
                self._sync_terrain_tool()
                old = self.view_host.set_3d_widget(view)
                if old is not None:
                    old.deleteLater()
                self._terrain_dirty = True
                call_later(100, self, self._check_new_terrain_context, view)
            except Exception as exc:
                self._terrain_failed(str(exc))
                return
        self._sync_terrain()
        self._update_cinematic()
        if (self.terrain_view is not None and hasattr(self.terrain_view, 'expect_first_present')
                and self.interface_switcher.pending is None and not self.renderer_recovery.retry_pending):
            candidate = self.terrain_view
            if hasattr(self, "_terrain_ready_links"):
                self._terrain_ready_links.release()
            links = self._terrain_ready_links = Links()
            links.connect(candidate.first_presented, self._terrain_first_presented)
            candidate.expect_first_present()
        reason = getattr(self.terrain_view, "renderer_fallback_reason", "")
        if reason:
            self.statusBar().showMessage(reason)

    def _terrain_first_presented(self, _moment):
        candidate = self.sender()
        self._terrain_ready_links.release()
        self._terrain_editing_ready(candidate)

    @Slot(str)
    def _defer_terrain_failure(self, message):
        if self.sender() is self.terrain_view:
            self._terrain_failure_message = message
            self._terrain_failure_timer.start(0)

    def _terrain_failed(self, message):
        self._retire_terrain_input()
        self._terrain_failure_timer.stop()
        if self.terrain_view is not None and hasattr(self.terrain_view, "cleanup"):
            self.terrain_view.cleanup()
        self.terrain_view = None
        self._textures_requested = None
        self._object_assets_requested = None
        self._particle_assets_requested = None
        self._terrain_dirty = True
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setText(f"3D view unavailable.<br>{html.escape(message)}<br>The 2D map remains available.<br><br>"
                      '<a href="retry">Retry 3D</a> &nbsp;·&nbsp; <a href="renderer">3D renderer settings</a>')
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.linkActivated.connect(self._failure_link)
        old = self.view_host.set_3d_widget(label)
        self._dismiss_loaded_map_overlay()
        if old is not None:
            old.deleteLater()
        self.statusBar().showMessage(f"3D view unavailable: {message}")
        self.renderer_recovery.renderer_failed(message)

    def _retire_terrain_input(self):
        """Finish edits and disconnect an adapter before any rendering cleanup."""
        self.controllers.end_stroke()
        self.controllers.camera.leaving()
        self.controllers.camera.attach_surface(None)
        if hasattr(self, "_terrain_ready_links"):
            self._terrain_ready_links.release()
        if hasattr(self, "_terrain_edit_links"):
            self._terrain_edit_links.release()

    def _terrain_editing_ready(self, view):
        if view is not self.terrain_view:
            return
        if self.interface_switcher.pending is not None or self.renderer_recovery.retry_pending:
            return  # those transactions check their matching candidate at readiness
        reason = self.renderer_recovery.check_editing(view)
        if reason:
            self._terrain_failure_message = reason
            self._terrain_failure_timer.start(0)

    def _check_new_terrain_context(self, candidate):
        if candidate is self.terrain_view:
            self._check_terrain_context()

    def _check_terrain_context(self):
        view = self.terrain_view
        if view is not None and hasattr(view, "context"):
            context = view.context()
            if context is None or not context.isValid():
                self._terrain_failed("A desktop OpenGL 3.3 context could not be created")

    def _upload_terrain_model(self):
        if self._terrain_dirty:
            retained = self.controllers.camera.current()
            retain = getattr(self, "_camera_document", None) is self.document
            self.terrain_view.set_model(self.model)
            if hasattr(self.terrain_view, "set_document"):
                self.terrain_view.set_document(self.document)
            self._camera_document = self.document
            if retain:
                self.controllers.camera.set_pose(retained)
            self._terrain_dirty = False
            self._apply_terrain_features()
        visible, opacity = self._layer_state("passability")
        self.terrain_view.set_overlay(self._rasters.get("passability") if visible else None, opacity)

    def _sync_terrain_model(self):
        """A brush stamp's 3D part: the model (the view uploads the changed
        window) and the passability overlay; nothing else a stamp changes."""
        if self.terrain_view is None or self.model is None:
            return
        try:
            self._upload_terrain_model()
        except Exception as exc:
            self._terrain_failed(str(exc))

    def _sync_terrain(self):
        if self.terrain_view is None or self.model is None:
            return
        try:
            quality_controller = self.controllers.view
            if hasattr(self.terrain_view, "set_graphics_quality"):
                levels = self.terrain_view.set_graphics_quality(quality_controller.graphics_quality)
                if levels is not None:
                    quality_controller.current_shader_lod, quality_controller.current_water_lod = levels
            self._upload_terrain_model()
            if hasattr(self.terrain_view, "set_wireframe"):
                self.terrain_view.set_wireframe(self._layer_state("wireframe")[0])
            self._sync_terrain_tool()
            self.terrain_view.set_show_objects(self._layer_state("objects")[0])
            if hasattr(self.terrain_view, "set_show_light"):
                self.terrain_view.set_show_light(self._layer_state("light")[0])
            if hasattr(self.terrain_view, "set_show_water"):
                self.terrain_view.set_show_water(self._layer_state("water")[0])
            if hasattr(self.terrain_view, "set_show_fog"):
                self.terrain_view.set_show_fog(self._layer_state("fog")[0])
            if hasattr(self.terrain_view, "set_show_shadows"):
                self.terrain_view.set_show_shadows(self._layer_state("shadows")[0],
                                                   self._layer_state("soft_shadows")[0])
            if hasattr(self.terrain_view, "set_post"):
                self.terrain_view.set_post(self._layer_state("heat")[0], self._layer_state("bloom")[0])
            if hasattr(self.terrain_view, "set_heat_debug"):
                self.terrain_view.set_heat_debug(self._layer_state("heat_debug")[0])
            if hasattr(self.terrain_view, "set_show_ranges"):
                self.terrain_view.set_show_ranges(self._layer_state("ranges")[0])
            if hasattr(self.terrain_view, "set_show_particles"):
                self.terrain_view.set_show_particles(self._layer_state("particles")[0])
            self._push_slope()
            self._push_footprints()
            self._push_tints()
            self._push_generators()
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
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_zones"):
            self.terrain_view.set_zones((), -1, False)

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
        states = tuple(self._layer_state(family) for family in ("decals", "tracks"))
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_tracks"):
            self.terrain_view.set_tracks(model.tracks, textures, *states[1])
        if self.terrain_view is not None and hasattr(self.terrain_view, "set_decals"):
            # The D3D view draws decals as game prims rather than the baked raster.
            self.terrain_view.set_decals(model.decals, *states[0])
        self._push_zones()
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
        key = (TaskKind.FEATURE_COMPOSITE, self._game_generation, self._map_generation,
               self._feature_composite_serial)
        self._start_task(key, build)

    def _request_slot_thumbnails(self):
        """The slot pickers' thumbnails (X2): every named slot's texture,
        downscaled off the GUI thread. Queued after the map-load tasks (it is
        not one of them); needs game data and an editable land map."""
        doc = self.document
        if (self.game_data is None or doc is None or not getattr(doc, "editable", False)
                or getattr(doc, "kind", None) != "land" or getattr(doc, "layers", None) is None):
            return      # unknown: never request
        root = getattr(self.game_data, "root", None)
        if root is None:
            return
        names = tuple(doc.layer_names)
        key = (TaskKind.SLOT_THUMBNAILS, self._game_generation, self._map_generation, names)
        if self._slot_thumbnails_requested == key:
            return
        self._slot_thumbnails_requested = key
        options = {"mods": self._mods} if self._mods else {}
        self._start_task(key, partial(load_slot_thumbnails, root, names, **options))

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
        key = (TaskKind.FEATURE_TEXTURES, self._game_generation, self._map_generation, names)
        if self._feature_textures_requested == key:
            return
        self._feature_textures_requested = key
        options = {"mods": self._mods} if self._mods else {}
        decals, tracks = self.model.decals, self.model.tracks

        def load():
            atlas, images, failures = load_feature_textures(root, names, **options)
            # The 2D previews of the frozen features are rendered here, not
            # by sync_features on the GUI thread when the textures arrive.
            return atlas, images, failures, feature_previews(atlas, images, decals, tracks)
        self._start_task(key, load)

    def _request_textures(self) -> None:
        if self.game_data is None or self.model is None or self.terrain_view is None or not self.view_host.three_d_active():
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
        key = (TaskKind.TEXTURES, self._game_generation, self._map_generation, used, raw_slots is not None, name_key, sky)
        if self._textures_requested == key:
            return
        self._textures_requested = key
        root = self.game_data.root
        mods, loose_walks = self._mods, self._loose_walks
        self.statusBar().showMessage("Loading terrain slot textures…")
        if raw_slots is not None:
            from ..d3d.scene import load_texture_bytes
            from ..d3d.sky import SKY_ASSETS_KEY, load_sky_assets
            from ..gamedata import GameData

            def load() -> "tuple[dict[int | str | tuple[int, str], bytes | SkyAssets], list[str]]":
                # ALOs are parsed here, off the GUI thread (pass43).
                gamedata = GameData(root, mods=mods, loose_walks=loose_walks)
                textures, failures = load_texture_bytes(gamedata, names)
                if sky is None:  # a view without a sky scene
                    return textures, failures
                assets = load_sky_assets(gamedata, sky)
                textures[SKY_ASSETS_KEY] = assets
                return textures, failures + list(assets.failures)
            self._start_task(key, load)
            if hasattr(self.terrain_view, "expect_textures"):
                self.terrain_view.expect_textures()
        else:
            self._start_task(key, partial(load_slot_images, root, names, mods, loose_walks=loose_walks))

    def _request_object_assets(self) -> None:
        """Resolve the map's object types, ALOs and textures off the GUI thread
        (pass44); only a new set of types starts a load, and the shared cache
        parses each model and texture once per installation."""
        view = self.terrain_view
        if self.game_data is None or self.model is None:
            return
        if not self.view_host.three_d_active() or not hasattr(view, "object_request"):
            if (
                self.shell is None
                or self.shell.name != "modern"
                or not self.session.selection
            ):
                return
            from ..d3d.objects import ObjectRequest

            selected: set[int] = set(self.session.selection)
            selected_types: tuple[int, ...] = tuple(
                sorted(
                    {
                        entry.type_crc
                        for entry in self.model.objects
                        if entry.objectid in selected
                    }
                )
            )
            if not selected_types:
                return
            request = ObjectRequest(self.model.kind, selected_types)
            self._load_requested_object_assets(request, is_selection_only=True)
            return
        choice = self.controllers.objects.get("placement_type")
        extra = ()
        if choice is not None:
            from zlib import crc32
            extra = (choice.type_crc if choice.type_crc is not None else crc32(choice.name.upper().encode("ascii")) & 0xffffffff,)
        # The armed prefab's types (X5) load with the map's.
        extra = tuple(dict.fromkeys((*extra, *self.controllers.prefabs.armed_crcs(),
                                     *(ghost[0] for ghost in self.controllers.backdrop.ghost))))
        request = view.object_request(self.model, self.document, extra_types=extra)
        self._load_requested_object_assets(request)

    def _set_selection_assets(self, assets: "ObjectAssets | None") -> None:
        self.view.set_selection_assets(assets)
        setter: Callable[[ObjectAssets | None], None] | None = getattr(
            self.terrain_view, "set_selection_assets", None
        )
        if callable(setter):
            setter(assets)

    def _load_requested_object_assets(
        self, request: "ObjectRequest | None", *, is_selection_only: bool = False
    ) -> None:
        key = (
            TaskKind.OBJECT_ASSETS,
            self._game_generation,
            self._map_generation,
            request,
            is_selection_only,
        )
        if self._object_assets_requested == key:
            return
        self._object_assets_requested = key
        from ..d3d.objects import ObjectAssetCache, load_object_assets
        from ..gamedata import GameData
        if getattr(self, "_object_asset_cache", None) is None:
            catalogue = self.template_provider.xml
            self._object_asset_cache = ObjectAssetCache(catalogue.definitions if catalogue is not None else None)
        cache, root = self._object_asset_cache, self.game_data.root
        mods, loose_walks = self._mods, self._loose_walks

        def load() -> "ObjectAssets":
            # Types come from the unpatched XML, as the Add Object list (pass38 section 7).
            gamedata = GameData(root, mods=mods, loose_walks=loose_walks)
            xml_gamedata = GameData(root, patches=False, mods=mods, loose_walks=loose_walks)
            return load_object_assets(gamedata, request, cache, xml_gamedata=xml_gamedata)
        self._start_task(key, load)

    def _request_particle_assets(self) -> None:
        """Resolve the particle systems the objects' and domes' proxies and
        the weather name, off the GUI thread (pass53), once the object and
        sky assets they come from have arrived; the shared cache parses each
        system and texture once per installation."""
        view = self.terrain_view
        if (self.game_data is None or self.model is None or view is None or not self.view_host.three_d_active()
                or not hasattr(view, "particle_request")):
            return
        request = view.particle_request()
        if request is None:
            return
        key = (TaskKind.PARTICLE_ASSETS, self._game_generation, self._map_generation, request)
        if self._particle_assets_requested == key:
            return
        self._particle_assets_requested = key
        from ..d3d.particle_scene import ParticleAssetCache, load_particle_assets
        from ..gamedata import GameData
        if self._particle_asset_cache is None:
            self._particle_asset_cache = ParticleAssetCache()
        cache, root = self._particle_asset_cache, self.game_data.root
        mods, loose_walks = self._mods, self._loose_walks

        def load() -> "ParticleAssets":
            gamedata = GameData(root, mods=mods, loose_walks=loose_walks)
            xml_gamedata = GameData(root, patches=False, mods=mods, loose_walks=loose_walks)
            return load_particle_assets(gamedata, request, cache, xml_gamedata=xml_gamedata)
        self._start_task(key, load)

    def update_readout(self, gx: float, gy: float) -> None:
        if self.model is None:
            return
        # The brush preview's masked and protected vertices (X1) follow every move.
        self.controllers.protect.hover(*grid_to_world(gx, gy))
        # During a drag the text waits for the readout timer, so a stroke
        # repaints the status bar at most every READOUT_DRAG_INTERVAL_MS.
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            self._pending_readout_point = (gx, gy)
            if not self._readout_timer.isActive():
                self._readout_timer.start()
            return
        self._readout_timer.stop()
        self._pending_readout_point = None
        self._show_readout_at(gx, gy)

    def _show_pending_readout(self) -> None:
        """The drag's latest readout, from the readout timer or a stroke's release."""
        point: tuple[float, float] | None = self._pending_readout_point
        self._readout_timer.stop()
        self._pending_readout_point = None
        if point is not None and self.model is not None:
            self._show_readout_at(*point)

    def _show_readout_at(self, gx: float, gy: float) -> None:
        model = self.model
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
            if self.shell.name == "modern":
                self.shell.show_cursor_readout(x, y, " | ".join(parts))
            return
        text = " | ".join(parts) + self._readout_fields(x, y)
        if 0 <= ix < model.width and 0 <= iy < model.height:
            text += self._readout_blockers(ix, iy)
        measured = self.controllers.measure.text() if self.controllers.tool() == "Measure" else ""
        if self.shell.name == "modern":
            self.shell.show_cursor_readout(x, y, text)
            if measured:
                self.shell.show_measure_readout(measured)
        else:
            self.shell.show_readout(f"{text} || {measured}" if measured else text, self._readout_hit)

    def _measure_changed(self) -> None:
        """A Measure click shows the result at once; the readout keeps it after."""
        text = self.controllers.measure.text()
        if self.shell.name == "modern":
            self.shell.show_measure_readout(text if self.controllers.tool() == "Measure" else "")
        elif text:
            self.shell.show_readout(text, self._readout_hit)

    def _blocker_generation(self):
        # The catalogue too: footprints and shields resolve only once it has
        # arrived, so an index built before it has no reach (review I1).
        return (id(self.game_data), id(self.template_provider.xml),
                len(getattr(self, "_obstacle_footprints", {})), len(getattr(self, "_occupancies", {})))

    def _readout_blockers(self, ix, iy):
        """X2: the objects and shields that block vertex (ix, iy), after the
        W2 fields. Land maps only; only footprints already resolved count
        (never resolved here, on the GUI thread), so a type still resolving
        names nothing until the worker delivers it. A move only queries an
        index already built: a missing or stale one names nothing and is
        built once the cursor rests (_build_blocker_index), and a drag (any
        mouse button held) does no blocker work at all."""
        doc = self.document
        if doc is None or doc.kind != "land" or QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            return ""
        from .. import blockers       # warmed while idle (_warm_slope_rule)
        index = blockers.current(doc, self._blocker_generation())
        if index is None:
            self._blocker_timer.start()       # restarted by every move: built at rest
            return ""
        self._footprints_cached_only = True
        try:
            found = blockers.blockers_at(doc, index, ix, iy)
        finally:
            self._footprints_cached_only = False
        if not found:
            return ""
        catalogue = self.template_provider.xml
        names = self._catalogue_names(catalogue) if catalogue is not None else {}
        return blockers.describe(found, names)

    def _build_blocker_index(self):
        """The readout's index for the current objects and footprints, built
        while the cursor rests; starts resolving what is missing (once per
        new index) and warms the catalogue's names. Waits out a drag."""
        from .. import blockers
        doc = self.document
        if self._closed or doc is None or doc.kind != "land":
            return
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            self._blocker_timer.start()
            return
        generation = self._blocker_generation()
        if blockers.current(doc, generation) is not None:
            return
        self._footprints_cached_only = True
        try:
            blockers.index_for(doc, generation)
            self.ensure_occupancy()
        finally:
            self._footprints_cached_only = False
        catalogue = self.template_provider.xml
        if catalogue is not None:
            self._catalogue_names(catalogue)

    def _readout_fields(self, x, y):
        """W2: the surface height, slope, Steep by rule and water depth, after
        today's fields (their place, order and wording unchanged)."""
        from ..measure import format_readout, readout
        self._readout_hit = None
        doc = self.document
        if doc is None or doc.heights is None or doc.heights.shape != (self.model.height, self.model.width):
            return ""
        water = self.controllers.water.record_value("table_height") if doc.kind == "land" else None
        result = readout(doc.heights, doc.height_scale, doc.layers, doc.layer_names, doc.passability,
                         water if isinstance(water, (int, float)) else None, x, y)
        if result is None:
            return ""
        self._readout_hit = (result.x, result.y, result.height)
        return format_readout(result)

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
            action.setStatusTip(f"Open {path}")
            action.setData(path)
            action.triggered.connect(self._open_recent)
        classic = getattr(self.shell, "classic_menus", None)
        if classic is not None and classic.applied:
            classic.refresh_recent()      # Legacy's inline recent files (the recorded test results)

    def _open_recent(self, _checked=False):
        self.open_map(self.sender().data())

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
            restored[1] = self.shell.restore_layout(QByteArray(state))
            if restored[1] and self.shell.name == "legacy":
                self.shell._initial_layout = QByteArray(state)
        if not restored[1] and self.shell.name == "legacy":
            self.shell.reset_layout()
        # A stored layout Qt cannot read leaves the default one in place.
        self.layout_restored = tuple(restored)

    def _save_layout(self):
        self.settings.setValue("windowGeometry", self.saveGeometry())
        if self.shell is not None:
            self.settings.setValue(self.shell.LAYOUT_KEY, self.shell.save_layout())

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
        self.controllers.session_controller.set("autosave_minutes", minutes)
        self.autosave_actions[minutes].setChecked(True)
        if minutes:
            self.autosave_timer.start(minutes * 60_000)
        else:
            self.autosave_timer.stop()

    def _report_autosave_failure(self, reason: str) -> None:
        self.autosave_failure = f"Autosave failed: {reason}"
        if self.shell.name == "modern":
            self.shell.sync_autosave_warning()
        self.statusBar().showMessage(self.autosave_failure)

    def _clear_autosave_warning(self) -> None:
        self._autosave_deferred = 0
        self.autosave_warning.hide()
        if self.autosave_failure:
            self.autosave_failure = ""
            if self.shell.name == "modern":
                self.shell.sync_autosave_warning()

    def _clear_autosave(self):
        self._clear_autosave_warning()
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
            call_later(2000, self, self.autosave_now)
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
                               doc.source_digest, self._sidecar_json(doc))
        QThreadPool.globalInstance().start(task)
        return True

    @staticmethod
    def _sidecar_json(doc):
        """The document's sidecar as autosave keeps it (P8-D4); None for a
        stand-in document without one."""
        value = getattr(doc, "sidecar", None)
        return None if value is None else sidecars.to_json(value, roster=doc.objects)

    def _autosave_finished(self, key, result):
        if self._closed:
            return
        self._autosave_running = {task for task in self._autosave_running if task.key != key}
        pending = self._autosave_task
        if pending is None or key != pending[0].key:
            return
        self._autosave_task = None
        _, doc, revision, path, lighting_stale, digest, map_sidecar = pending
        if doc is not self.document or not doc.dirty:
            return
        if isinstance(result, Exception):
            self._sync_verification()       # the worker may have run the check
            self._report_autosave_failure(error_message(result))
            return
        try:
            self.autosave.write(result, path, lighting_stale=lighting_stale, source_digest=digest,
                                map_sidecar=map_sidecar)
        except AutosaveDeferred as exc:
            self._autosave_deferred += 1
            self._report_autosave_failure(str(exc))
            if self._autosave_deferred >= AUTOSAVE_STRIKES:
                text = (f"Autosave has failed {self._autosave_deferred} times: {exc}. "
                        "Save your work.")
                self.autosave_warning.setText(text)
                self.autosave_warning.setToolTip(text)
                self.autosave_warning.show()
            return
        except Exception as exc:
            self._report_autosave_failure(error_message(exc))
            return
        self._clear_autosave_warning()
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
                                           lighting_stale=orphan.lighting_stale,
                                           map_sidecar=orphan.map_sidecar,
                                           map_sidecar_sha256=orphan.map_sidecar_sha256)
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
                                source_digest=orphan.source_digest,
                                map_sidecar=sidecars.to_json(document.sidecar,     # held if unproven
                                                             roster=document.objects))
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

    @property
    def _pending_window(self):
        """The raster window the running edit touches (read by _document_changed)."""
        return self.controllers.pending_window

    @_pending_window.setter
    def _pending_window(self, value):
        self.controllers.pending_window = value

    def _begin_stroke(self, gx, gy, mode="primary"):
        from ..controllers.terrain import view_tool
        if view_tool(self.controllers) != self.controllers.tool():
            return False        # a fill polygon is pending input, never a stroke (X2)
        if self.controllers.tool() == "Paint texture":
            texture = self.controllers.texture
            if texture.get("mode") == "Sample":
                texture.sample(gx, gy)
                return False
            if texture.get("mode") == "Fill":
                return bool(texture.fill(gx, gy))
        return self.controllers.strokes.begin(gx, gy, mode=mode)

    def _move_stroke(self, gx, gy):
        self.controllers.strokes.move(gx, gy)

    def reset_passability(self, _checked=False):
        self.controllers.registry.run("passability.reset")

    def convert_water(self, _checked=False):
        self.controllers.registry.run("water.convert")

    def begin_decal_placement(self):
        self.view.decal_placement = True

    def start_track_placement(self):
        self.view.start_track_placement()

    def clear_track_placement(self):
        self.view.clear_track_placement()

    def select_feature_record(self, family, index, in_view=False):
        self._select_feature(family, index)
        if in_view:
            self.view.select_feature(family, index, center=False)

    def view_centre_world(self):
        hit = self._terrain_centre_hit()
        if hit is not None:
            return hit
        centre = self.view.mapToScene(self.view.viewport().rect().center())
        return grid_to_world(centre.x(), -centre.y())

    def _terrain_centre_hit(self):
        """The ground under the 3D view centre when the 3D workspace is shown (Decision 9)."""
        view = self.terrain_view
        if view is None or not view.isVisible() or not hasattr(view, "pick_ground"):
            return None
        from PySide6.QtCore import QPointF
        width, height = view.view_size()
        hit = view.pick_ground(QPointF(width / 2, height / 2))
        return None if hit is None else (float(hit[0]), float(hit[1]))

    def view_centre_ground(self):
        """The ground point under the view centre, or None off the map."""
        doc = self.document
        if doc is None:
            return None
        if self.terrain_view is not None and self.terrain_view.isVisible():
            return self._terrain_centre_hit()
        x, y = self.view_centre_world()
        if not (0 <= x <= doc.width * 20 and 0 <= y <= doc.height * 20):
            return None
        return x, y

    def _run_feature(self, command):
        return self.controllers.decals._run(command)

    def _place_decal(self, gx, gy):
        self.controllers.decals.place_at(gx, gy)

    def _move_decal(self, index, dx, dy):
        self.controllers.decals.move_by(index, dx, dy)

    def _cancel_track(self):
        self.controllers.registry.run("tracks.cancel_track")

    def _track_point(self, x, y, start):
        tracks = self.controllers.tracks
        tracks.start_at(x, y) if start else tracks.extend_at(x, y)

    def _select_decal(self, index, toggle):
        self.controllers.decals.select_decal(None if index < 0 else index, toggle=toggle)

    def _zone_brush_changed(self, *_):
        zones = self.controllers.zones
        self.view.zone_brush = zones.get("brush")
        self.view.zone_radius = zones.get("cell_radius")

    def _zone_mode_changed(self, mode):
        self.view.set_zone_mode("")
        zones = self.controllers.zones
        if not mode or self.document is None or not zones.activate_mode(mode):
            return
        self._set_selection(())
        self.controllers.session_controller.set("tool", "AI Zones", force=True)
        self.controllers.view.show_layer("zones")
        self.view.select_feature("zones", zones.record, center=False)
        self._zone_brush_changed()
        self.view.set_zone_mode(mode)
        self.statusBar().showMessage(ZONE_MODE_STATUS[mode])

    def _zone_cells(self, index, mode, cells):
        if self.document is not None:
            self.controllers.zones.paint(index, mode, cells)

    def _zone_connect(self, index, other):
        if self.document is not None:
            self.controllers.zones.connect(index, other)

    def _zone_ctrl(self, x, y):
        if self.document is not None:
            self.controllers.zones.ctrl_click(x, y)

    def _zone_centre(self, index, gx, gy):
        if self.document is not None:
            self.controllers.zones.set_centre(index, gx, gy)

    def _feature_command(self, family, command):
        return self.controllers.by_id(family).execute(command)

    def _update_cinematic(self, *_):
        cinematics = self.controllers.cinematics
        cinematics.set_actor_context(self.game_data, self.session.replay_document,
                                     self.template_provider.type_name, self.type_names)
        try:
            self.view.set_cinematic(self.session.cinematic_document, self.session.playback["cinematic"],
                                    cinematics.resolver, paths=cinematics.paths())
            if self.terrain_view is not None and hasattr(self.terrain_view, "set_cinematic_camera"):
                self.terrain_view.set_cinematic_camera(cinematics.sample() if cinematics.get("look_through") else None)
            self._push_cinematic_overlays(cinematics.overlay_state())
        except Exception as exc:
            self.view.set_cinematic(None)
            if self.terrain_view is not None and hasattr(self.terrain_view, "set_cinematic_camera"):
                self.terrain_view.set_cinematic_camera(None)
            self._push_cinematic_overlays(CinematicOverlays())
            cinematics.report("notice", f"Camera preview unavailable: {exc}")

    def _view_moved(self, *_):
        if not self._closed and not self._view_move_pending:
            self._view_move_pending = True
            call_later(0, self, self._announce_view_moved)

    def _announce_view_moved(self):
        self._view_move_pending = False
        if not self._closed:        # a close released the binders after the move was posted
            self.controllers.view_moved()

    def _push_cinematic_overlays(self, state):
        """Every view draws the cinematic from one state, so the markers follow
        undo, redo, table edits, the selected key and the frame (Decision 5)."""
        for view in self.views():
            setter = getattr(view, "set_cinematic_overlays", None)
            if callable(setter):
                setter(state)

    def _session_setting_changed(self, name):
        session = self.controllers.session_controller
        if name == "tool":
            self._tool_changed()
        elif name == "renderer" and session.get("renderer") != self.settings.value("terrainRenderer", "OpenGL"):
            self.set_terrain_renderer(session.get("renderer"))   # chosen in the Modern Settings entry
        elif name == "theme":
            from .theme import set_default_variant
            variant = session.get("theme")
            self.settings.setValue("themeVariant", variant)
            set_default_variant(variant)     # Modern-themed windows built from Legacy (the palette) follow it
            apply = getattr(self.shell, "apply_variant", None)      # Legacy has none; a parked Modern re-themes on mount
            if callable(apply):
                apply(variant)

    def _replace_shell(self, name, workspace=None):
        """Replace the shell without a transaction (startup and tests). The
        InterfaceSwitcher (verification criteria) runs the same steps with rollback."""
        switcher = getattr(self, "interface_switcher", None)
        if switcher is not None:
            switcher.release_parked()
        shell = shell_class(name)(self)
        try:
            shell.build()
            shell.bind()
        except Exception:
            shell.retire()
            raise
        old = self.shell
        if old is not None:
            old.unmount()
            self.view_host.unmount(old)
        self.view_host.mount(shell, workspace)
        shell.mount()
        self.shell = shell
        if old is not None:
            old.retire()
        self._sync_shell_panels()
        return shell

    @staticmethod
    def _set_view_overlay_style(view: object, style: str) -> None:
        setter: Callable[[str], None] | None = getattr(view, "set_overlay_style", None)
        if callable(setter):
            setter(style)

    def _sync_shell_panels(self) -> None:
        """Fill a newly mounted shell's unbound panels from the live session;
        no controller is reconfigured."""
        previous_style: OverlayStyleName = self.view.overlay_style
        self._set_view_overlay_style(self.view, self.shell.name)
        self._set_view_overlay_style(self.terrain_view, self.shell.name)
        self._dismiss_loaded_map_overlay()
        if self._map_load_overlay_timer.isActive():
            variant: str | None = self.shell.variant if self.shell.name == "modern" else None
            self.view_host.map_load_overlay.set_theme(variant)
        if self.model is not None and self.view.overlay_style != previous_style:
            self.view.set_features_visible("tracks", *self._layer_state("tracks"))
            self._rebuild_terrain_features()
        self._sync_outside_dim()
        if self.shell.name == "modern" and self.session.selection:
            self._request_object_assets()
        if self._checkpoint_dialog is not None and self._checkpoint_dialog.binder is not self.shell.binder:
            self._drop_checkpoint_dialog()      # bound to the shell that left (X8)
        if self.shell.name == "legacy":
            self.shell.sync()
        elif self.shell.entry != "Settings":
            self.shell.sync_tool_presentation()
        objects = self._built_dock("objects")
        if objects is not None:
            names_changed = objects.names != self.type_names
            if names_changed:
                objects.names = dict(self.type_names)
            previous = objects.model
            if self.model is None:
                pass
            elif (names_changed or previous is None
                    or previous.errors.get("objects") != self.model.errors.get("objects")
                    or objects.shown_ids() != [obj.objectid for obj in self.model.objects]):
                # New names, or the table's rows are not the model's objects
                # in the model's order (rows added, removed or reordered).
                objects.configure(self.model)
                objects.select_objectids(self.session.selection)   # a rebuild clears the table's selection
            elif previous is not self.model:
                # Every edit makes a new model; one that kept the roster's
                # rows (a height stroke, a move, a team change) must not
                # rebuild 2000 rows in the switch: only the rows whose
                # fields changed are rewritten. With the legend's own check
                # this took a Legacy mount after an edit from 155-180 ms to
                # about 15 on the real map.
                # (Records sharing an id are rebuilt by sync_objects.)
                _added, _removed, changed = object_delta(previous.objects, self.model.objects)
                objects.sync_objects(self.model, changed)
            objects.sync_categories()     # a catalogue that arrived while the roster was parked
        layers = self._built_dock("layers")
        if layers is not None and self.model is not None:
            notice = self.controllers.view.notice   # show_document may have set a read-only notice
            if getattr(layers, "_legend_model", None) is not self.model:
                layers.configure(self.model, configure_controller=False)
            self.controllers.view.notice = notice
            layers.notice.setText(notice)
        placement = self._built_dock("placement")
        if placement is not None and getattr(placement, "_template_inputs", None) != self._template_inputs():
            self._refresh_templates()
        if self.model is not None and self.shell.needs_refresh("document.map", "selection", "objects"):
            self._set_selection(self.session.selection)
        self._sync_tool_views()
        self._request_actions()

    def views(self):
        return tuple(view for view in (self.view, self.terrain_view) if view is not None)

    def _select_feature(self, family, index, point=-1):
        dock = self._built_dock("features")
        if dock is not None:
            dock.select(family, index, point)
            return
        self.controllers.by_id(family).select_record(index)
        if family == "tracks" and point >= 0:
            self.controllers.tracks.select_point(point)

    def _configure_tools(self, document, codes):
        dock = self._built_dock("tools")
        if dock is not None:
            dock.configure(document, codes)
        else:
            self.controllers.configure_tools(document, codes)
        self._tool_changed()  # the old dock's changed signal did this after every configure

    def _configure_features(self, model, editable_land):
        dock = self._built_dock("features")
        if dock is not None:
            dock.configure(model, editable_land=editable_land)
        else:
            for family in ("decals", "tracks", "zones"):
                self.controllers.by_id(family).configure_model(model, editable_land)

    def _configure_layers(self, model):
        dock = self._built_dock("layers")
        if dock is not None:
            dock.configure(model)
        else:
            self.controllers.view.configure_model(model)

    def _configure_settings_panel(self, document):
        dock = self._built_dock("settings")
        if dock is not None:
            dock.configure(document, defer=dock.isHidden())
        else:
            self.controllers.environment.configure(document)

    def _refresh_height_map(self):
        # Called only by _document_changed; shell sync uses panel.refresh().
        self.controllers.height.refresh_range()
        dock = self._built_dock("tools")
        if dock is not None:
            dock.height_map.refresh()

    def _tool_enabled(self, tool):
        return any(choice.value == tool and choice.enabled
                   for choice in self.controllers.session_controller.choices("tool"))

    def request_interface(self, name):
        return self.interface_switcher.request(name)

    def open_palette(self):
        from .palette import CommandPalette
        from .theme import apply_theme, default_variant
        if getattr(self, "command_palette", None) is None:
            self.command_palette = CommandPalette(self)
        elif self.command_palette.property("tedThemeVariant") != default_variant():
            apply_theme(self.command_palette, default_variant(), independent=True)   # closed during a theme change
        return self.command_palette.open()

    def reset_hints(self):
        from .hints import HintBook
        from .shells.modern import BANNER_SEEN_KEY
        HintBook(self.settings).reset()
        self.settings.remove(BANNER_SEEN_KEY)          # the first-run banner shows again (Decision 15)
        hint = getattr(self.shell, "hint", None)
        if hint is not None:
            hint.close_hint()
        sync_banner = getattr(self.shell, "sync_banner", None)
        if callable(sync_banner):
            sync_banner()
        return True

    def apply_saved_interface(self):
        """Startup: Legacy is built first; enter the saved interface without
        rewriting the saved choice. Modern is the default (D6, Decision 16 of
        the Phase 5 plan): an unset preference enters Modern and stays unset,
        so a recovery that lands in Legacy never writes it; "legacy" keeps
        Legacy; unknown values keep Legacy (§2.4, §2.5)."""
        if self.settings.value("interface", "modern") == "modern":
            accepted = self.interface_switcher.request("modern", persist=False)
            if self.shell.name == "modern":
                self.view_host.remember_legacy_workspace(WORKSPACE_3D)   # Legacy opens on 3D (LC-D7)
            return accepted
        if self.shell.name == "legacy" and not self.view_host.three_d_active():
            # Legacy opens on the 3D View (LC-D7); a renderer that cannot start
            # takes the recovery path to Legacy 2D (the recorded test results).
            self.view_host.show_workspace(WORKSPACE_3D)
        return True

    def retry_3d(self):
        return self.renderer_recovery.retry()

    def _failure_link(self, link):
        if link == "retry":
            self.controllers.registry.run("renderer.retry_3d")
        elif link == "renderer":
            self.renderer_menu.popup(self.mapToGlobal(self.rect().center()))
