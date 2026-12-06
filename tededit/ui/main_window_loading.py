# MainWindow's game data and background loading: finding and switching the game install, the task lane
# (start, hold, deliver, the per-kind result handlers), the map's asset requests and the map-load progress.
# Does not own the work itself (ui/background.py, gamedata.py) or the thumbnails (main_window_thumbnails.py).

from collections.abc import Callable, Iterator
from functools import partial
from enum import StrEnum
from time import monotonic
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any
import numpy as np
import shiboken6
from PySide6.QtCore import Slot
from PySide6.QtWidgets import QDockWidget, QFileDialog
from .. import collector
from ..gamedata import LooseWalks
from ..kernel import error_message
from ..feature_preview import feature_previews
from .timers import call_later
from .background import Task, load_slot_images
# Names tests patch on main_window are read as main_window.NAME so the patch reaches this code.
# Import main_window first; this module is its mixin.
from . import main_window

if TYPE_CHECKING:
    from ..d3d.objects import ObjectAssets
    from ..d3d.objects import ObjectRequest
    from ..d3d.particle_scene import ParticleAssets
    from ..d3d.sky import SkyAssets
    from ..gamedata import GameData
    from .shells.right_panel import RightPanel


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


class MainWindowLoading:
    """The game data and background loading half of MainWindow; mixed into MainWindow, never used alone."""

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
            self._thumbnail_hold_timer.start(main_window.THUMBNAIL_RESUME_AFTER_LOAD_MS)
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

    def _find_game(self):
        try:
            roots = main_window.find_game_roots()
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

    def clear_mod_folder(self):
        self.settings.remove("modFolder")
        self.controllers.gameplay.mod_folder_changed()
        if self._game_root is not None:
            self.set_game_folder(self._game_root)
        else:
            self._loose_walks = LooseWalks()
            self.statusBar().showMessage("Mod folder cleared")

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
        main_window.cancel_object_templates()  # a templates job blocked on its workers returns at once
        pool = main_window.QThreadPool.globalInstance()
        for task in (*self._tasks.values(), *self._autosave_running):
            if not isinstance(task, Task):
                continue   # tests substitute _start_task and record bare operations
            # A finished task whose result is still queued was already
            # auto-deleted by the pool, possibly between the check and the
            # take; only its signals object remains. A taken task stays
            # parented to the pool until exit, which closing this window is.
            if shiboken6.isValid(task):
                try:
                    pool.tryTake(task) or main_window.map_load_pool().tryTake(task)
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
            main_window.map_load_pool().start(task)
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
                self._task_hold_timer.start(main_window.LOAD_RESUME_FALLBACK_MS)
            self._queued_tasks = held
            tasks = [task for task in tasks if task.key[0] not in HELD_TASKS]
        else:
            self._tasks_held_since = None
            self._task_hold_timer.stop()
        pool = main_window.QThreadPool.globalInstance()
        lane = {name: rank for rank, name in enumerate(MAP_LOAD_TASKS)}
        for task in tasks:
            if task.key[0] not in lane:
                pool.start(task)
        for task in sorted((task for task in tasks if task.key[0] in lane), key=lambda task: lane[task.key[0]]):
            main_window.map_load_pool().start(task)

    def _drop_stale_map_tasks(self):
        """A new map or game: the previous one's lane tasks that have not
        started never run (their results would only be dropped), so the new
        map's textures do not wait behind them on the one-worker lane."""
        current = (self._game_generation, self._map_generation)
        lane = main_window.map_load_pool()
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
            self._tasks_held_since = monotonic() - main_window.LOAD_RESUME_FALLBACK_MS / 1000
        self._start_queued_tasks()

    def _held_too_long(self):
        since = self._tasks_held_since
        return since is not None and monotonic() - since >= main_window.LOAD_RESUME_FALLBACK_MS / 1000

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
        main_window.cancel_object_templates()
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
            main_window.forget_parsed_xml()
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
        self._start_task((TaskKind.NAMES, self._game_generation), lambda: main_window.index_install(selected, **options))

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
        handler: Callable[[main_window.MainWindow, tuple[Any, ...], Any], None] | None = (
            main_window.MainWindow._TASK_RESULT_HANDLERS.get(key[0]))
        # A kind without a handler (terrain_prep) only warms caches in the worker: no result to install.
        if handler is not None:
            handler(self, key, result)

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
                         lambda: main_window.build_object_templates(root, names, **options))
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
        self._start_task((TaskKind.XML, self._game_generation), lambda: main_window.build_xml_catalogue(root, **options))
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

    def _mod_status(self):
        return f"; active mod: {self._mods[-1]}" if self._mods else ""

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
            atlas, images, failures = main_window.load_feature_textures(root, names, **options)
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
