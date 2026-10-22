"""The open map's load keeps the GIL and the GUI thread: thumbnail
fingerprinting and the collector's sweep wait until its assets are delivered
and uploaded."""

from pathlib import Path
from types import SimpleNamespace

from PySide6.QtTest import QTest

from tededit import collector
from tededit.ui import main_window
from test_ui_shells import app, fake_3d, make_map, make_window  # noqa: F401


def loading_window(make_window, monkeypatch):
    window = make_window()
    window.game_data = SimpleNamespace(root=Path("game"), mods=(), cache_root=None)
    started = []
    monkeypatch.setattr(window.thumbnail_manager, "start", lambda *sources: started.append(sources))
    sources = (object(), object(), [("TYPE", "land")])
    key = ("object_assets", window._game_generation, window._map_generation, ())
    window._tasks[key] = object()
    return window, sources, key, started


def deliver_sources(window, sources):
    window._apply_task_result(("thumbnail_sources", window._game_generation, window.thumbnail_manager.generation),
                              sources)


def test_fingerprinting_waits_for_the_map_load_tasks(make_window, monkeypatch):
    window, sources, key, started = loading_window(make_window, monkeypatch)
    deliver_sources(window, sources)
    assert started == [] and window._thumbnails_parked == (window.thumbnail_manager.generation, sources)
    assert window._thumbnail_resume_timer.isActive()
    # Another map's or another game's task is not this load.
    window._tasks.clear()
    window._tasks[("object_assets", window._game_generation, window._map_generation + 1, ())] = object()
    window._after_task(key)
    assert started == [sources] and window._thumbnails_parked is None
    assert not window._thumbnail_resume_timer.isActive()
    window._after_task(key)
    assert started == [sources]   # started once


def test_fingerprinting_waits_for_the_object_uploads(make_window, monkeypatch):
    window, sources, key, started = loading_window(make_window, monkeypatch)
    window._tasks.clear()
    pending = [True]
    window.terrain_view = SimpleNamespace(uploads_pending=lambda: pending[0])
    window.view_host.tabs.setCurrentIndex(1)
    assert window._map_loading()
    deliver_sources(window, sources)
    assert started == []
    pending[0] = False
    window._objects_uploaded()
    assert started == [sources]
    # With the 2D tab active the 3D view does not present: its uploads do not gate.
    pending[0] = True
    window.view_host.tabs.setCurrentIndex(0)
    assert not window._map_loading()


def test_sources_start_at_once_outside_a_load(make_window, monkeypatch):
    window, sources, key, started = loading_window(make_window, monkeypatch)
    window._tasks.clear()
    deliver_sources(window, sources)
    assert started == [sources] and window._thumbnails_parked is None


def test_parked_fingerprinting_starts_by_the_fallback_delay(make_window, monkeypatch, app):
    window, sources, key, started = loading_window(make_window, monkeypatch)
    monkeypatch.setattr(main_window, "LOAD_RESUME_FALLBACK_MS", 50)
    deliver_sources(window, sources)
    assert started == []
    QTest.qWait(150)
    assert started == [sources] and window._thumbnails_parked is None


def test_a_stopped_manager_retires_the_parked_sources(make_window, monkeypatch):
    window, sources, key, started = loading_window(make_window, monkeypatch)
    deliver_sources(window, sources)
    window.thumbnail_manager.stop()   # a game change, or Rebuild thumbnails
    window._tasks.clear()
    window._after_task(key)
    assert started == [] and window._thumbnails_parked is None
    assert not window._thumbnail_resume_timer.isActive()


def test_a_native_map_open_prepares_the_terrain_at_once(make_window, make_map, monkeypatch):
    window = make_window()
    started = []
    monkeypatch.setattr(window, "_start_task",
                        lambda key, operation, at_once=False: started.append((key[0], at_once)))
    doc, _ = make_map(14, 14, lighting=True)
    window.settings.setValue("terrainRenderer", "OpenGL")
    window.show_document(doc)
    assert "terrain_prep" not in [key for key, _ in started]   # the OpenGL view reads no cache
    window.settings.setValue("terrainRenderer", "Direct3D9")
    window.show_document(doc)
    assert ("terrain_prep", True) in started
    # A present native view decides, whatever the setting says.
    window.settings.setValue("terrainRenderer", "OpenGL")

    class NativeView:
        raw_texture_slots = (1,)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    window.terrain_view = NativeView()
    del started[:]
    window.show_document(doc)
    assert ("terrain_prep", True) in started
    window.terrain_view = None


def test_the_settle_sweep_waits_for_the_map_load(make_window, monkeypatch):
    window, sources, key, started = loading_window(make_window, monkeypatch)
    window._settle_timer.start(collector.SWEEP_MS)
    QTest.qWait(50)
    remaining = window._settle_timer.remainingTime()
    window._after_task(key)
    assert window._settle_timer.isActive()
    assert window._settle_timer.remainingTime() > remaining
    assert window._settle_timer.interval() == collector.delay_ms()
    # A load delivery after the heap settled does not schedule another settle.
    window._settle_timer.stop()
    window._objects_uploaded()
    assert not window._settle_timer.isActive()


def test_the_feature_previews_wait_for_the_objects(make_window, monkeypatch):
    """A queued feature_textures task (a second of background Python on a big
    map) stays queued while the 3D view's objects are on their way: their
    assets' task, then the view's placement and uploads."""
    window = make_window()
    started = []
    monkeypatch.setattr(main_window, "map_load_pool", lambda: SimpleNamespace(start=started.append))
    pending = [False]
    window.terrain_view = SimpleNamespace(uploads_pending=lambda: pending[0])
    window.view_host.tabs.setCurrentIndex(1)
    generation = window._game_generation, window._map_generation
    assets_key = ("object_assets", *generation, ())
    previews_key = ("feature_textures", *generation, ("track",))
    window._start_task(assets_key, lambda: None)
    window._start_task(previews_key, lambda: None)
    window._start_queued_tasks()
    assert [task.key for task in started] == [assets_key]
    assert [task.key for task in window._queued_tasks] == [previews_key]
    assert window._task_hold_timer.isActive() and not window._task_start_timer.isActive()
    assert window._task_hold_timer.interval() == main_window.LOAD_RESUME_FALLBACK_MS
    # The assets landed: the view is placing and uploading them.
    pending[0] = True
    del window._tasks[assets_key]
    window._after_task(assets_key)
    assert window._task_start_timer.interval() == 100   # looks again at the next quiet turn
    window._start_queued_tasks()
    assert len(started) == 1 and len(window._queued_tasks) == 1
    # The objects are up.
    pending[0] = False
    window._objects_uploaded()
    window._start_queued_tasks()
    assert [task.key for task in started] == [assets_key, previews_key] and window._queued_tasks == []
    assert window._tasks_held_since is None
    # A view that stopped presenting never finishes uploading: the fallback
    # delay from the first hold starts the task anyway.
    pending[0] = True
    held_key = ("feature_textures", *generation, ("other",))
    window._start_task(held_key, lambda: None)
    window._start_queued_tasks()
    assert len(started) == 2 and window._tasks_held_since is not None
    monkeypatch.setattr(main_window, "LOAD_RESUME_FALLBACK_MS", 0)
    window._start_queued_tasks()
    assert [task.key for task in started][-1] == held_key and window._tasks_held_since is None
    # With the 2D tab active the 3D view's uploads do not hold anything.
    window.view_host.tabs.setCurrentIndex(0)
    other_key = ("feature_textures", *generation, ("third",))
    window._start_task(other_key, lambda: None)
    window._start_queued_tasks()
    assert [task.key for task in started][-1] == other_key
    window._tasks.clear()
    window.terrain_view = None


def test_a_held_task_never_delays_the_other_tasks(make_window, monkeypatch):
    # The hold's fallback has its own timer: a task queued meanwhile starts at the next quiet turn.
    window = make_window()
    started = []
    monkeypatch.setattr(main_window, "map_load_pool", lambda: SimpleNamespace(start=started.append))
    window.terrain_view = SimpleNamespace(uploads_pending=lambda: True)
    window.view_host.tabs.setCurrentIndex(1)
    generation = window._game_generation, window._map_generation
    window._start_task(("feature_textures", *generation, ("track",)), lambda: None)
    window._start_queued_tasks()
    assert window._task_hold_timer.isActive() and window._queued_tasks
    window._start_task(("footprints", "other"), lambda: None)
    window._schedule_task_starts()
    assert window._task_start_timer.isActive() and window._task_start_timer.interval() == 100


def test_a_new_map_drops_the_previous_maps_waiting_lane_tasks(make_window, monkeypatch):
    # The one-worker lane must not run the old map's asset tasks before the new map's textures.
    window = make_window()
    taken = []
    monkeypatch.setattr(main_window, "map_load_pool",
                        lambda: SimpleNamespace(start=lambda task: None, tryTake=lambda task: taken.append(task) or True))
    old = window._game_generation, window._map_generation
    window._start_task(("object_assets", *old, ()), lambda: None, at_once=True)   # waiting on the lane
    window._start_task(("feature_textures", *old, ()), lambda: None)              # still queued
    window._start_task(("footprints", "other"), lambda: None)                     # not a lane task
    window._map_generation += 1
    window._drop_stale_map_tasks()
    assert [task.key[0] for task in taken] == ["object_assets"]
    assert list(window._tasks) == [("footprints", "other")]
    assert [task.key for task in window._queued_tasks] == [("footprints", "other")]


def test_the_hold_timer_itself_ends_the_hold(make_window, monkeypatch):
    # A coarse timer can fire just before the clock reaches the fallback delay.
    window = make_window()
    started = []
    monkeypatch.setattr(main_window, "map_load_pool", lambda: SimpleNamespace(start=started.append))
    window.terrain_view = SimpleNamespace(uploads_pending=lambda: True)
    window.view_host.tabs.setCurrentIndex(1)
    key = ("feature_textures", window._game_generation, window._map_generation, ("track",))
    window._start_task(key, lambda: None)
    window._start_queued_tasks()
    assert not started and window._task_hold_timer.isActive()
    window._hold_expired()   # the clock has not reached 10 s, the timer has fired
    assert [task.key for task in started] == [key] and window._tasks_held_since is None
