"""The open map's load keeps the GIL and the GUI thread: thumbnail
fingerprinting and the collector's sweep wait until its assets are delivered
and uploaded."""

from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit import collector, gamedata
from tededit.d3d.particle_scene import ParticleRequest
from tededit.d3d.sky import SKY_ASSETS_KEY, SkyRequest
from tededit.document import MapDocument
from tededit.ui import background, main_window
from test_ui_shells import FakeTerrainView, app, fake_3d, make_map, make_window  # noqa: F401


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


@pytest.mark.parametrize("raw_slots", [False, True])
def test_map_jobs_keep_the_loose_walks_from_their_open(
    make_window: Callable[[], main_window.MainWindow],
    make_map: Callable[..., tuple[MapDocument, bytes]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raw_slots: bool,
) -> None:
    root = tmp_path / "game"
    (root / "Data").mkdir(parents=True)
    window = make_window()
    window.view_host.show_workspace("3d")
    view = window.terrain_view
    if raw_slots:
        monkeypatch.setattr(view, "raw_texture_slots", (), raising=False)
        monkeypatch.setattr(view, "sky_request", lambda document: SkyRequest("land", ("", "")), raising=False)
    monkeypatch.setattr(view, "object_request", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(view, "particle_request", lambda: ParticleRequest(()), raising=False)
    window.game_data = gamedata.GameData(root)
    map_side_vertices = 14
    document, _ = make_map(map_side_vertices, map_side_vertices, lighting=True)
    queued: dict[str, Callable[[], object]] = {}

    def capture_task(key: tuple[object, ...], operation: Callable[[], object], *, at_once: bool = False) -> None:
        queued[str(key[0])] = operation

    monkeypatch.setattr(window, "_start_task", capture_task)
    constructed: list[tuple[gamedata.LooseWalks | None, bool]] = []
    game_data = gamedata.GameData

    def record_game_data(
        root: str | Path, *, patches: bool = True, mods: Iterable[str | Path] | None = None,
        loose_walks: gamedata.LooseWalks | None = None,
    ) -> gamedata.GameData:
        constructed.append((loose_walks, patches))
        return game_data(root, patches=patches, mods=mods, loose_walks=loose_walks)

    monkeypatch.setattr(gamedata, "GameData", record_game_data)
    monkeypatch.setattr(background, "GameData", record_game_data)
    map_jobs = {"textures": (True,), "object_assets": (True, False),
                "particle_assets": (True, False), "footprints": (True,)}
    opens: list[tuple[gamedata.LooseWalks, dict[str, Callable[[], object]]]] = []
    for _ in ("first open", "second open"):
        queued.clear()
        assert window.open_map(document.path)
        # This fixture has no placed objects, so request the footprint job directly.
        with monkeypatch.context() as footprint:
            footprint.setattr(window.template_provider, "xml", SimpleNamespace(definitions={}))
            window._resolve_footprints(())
        opens.append((window._loose_walks, queued.copy()))

    assert opens[0][0] is not opens[-1][0]
    for memo, jobs in opens:
        for name, policies in map_jobs.items():
            constructed.clear()
            result = jobs[name]()
            assert constructed == [(memo, patches) for patches in policies]
            if name == "textures" and raw_slots:
                assert isinstance(result, tuple)
                assert SKY_ASSETS_KEY in result[0]
        constructed.clear()
        jobs["slot_thumbnails"]()
        assert constructed == [(None, True)]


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
    window.view_host.show_workspace("3d")
    assert window._map_loading()
    deliver_sources(window, sources)
    assert started == []
    pending[0] = False
    window._objects_uploaded()
    assert started == [sources]
    # With the 2D tab active the 3D view does not present: its uploads do not gate.
    pending[0] = True
    window.view_host.show_workspace("2d")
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


class StrokingView(FakeTerrainView):
    stroke_started = Signal(float, float, str)
    stroke_finished = Signal()


# The stroke test's hold, long enough that its shorter waits stay inside it on a busy machine.
TEST_GESTURE_HOLD_MS = 400
INSIDE_THE_HOLD_MS = TEST_GESTURE_HOLD_MS // 4
PAST_THE_HOLD_MS = TEST_GESTURE_HOLD_MS + 200


def test_a_stroke_in_the_3d_view_pauses_the_thumbnails_until_the_hold_ends(
        make_window: Callable[[], main_window.MainWindow], monkeypatch: pytest.MonkeyPatch, app: QApplication) -> None:
    monkeypatch.setattr(main_window, "create_terrain_view", StrokingView)
    monkeypatch.setattr(main_window, "THUMBNAIL_RESUME_AFTER_GESTURE_MS", TEST_GESTURE_HOLD_MS)
    window = make_window()
    pauses: list[bool] = []
    monkeypatch.setattr(window.thumbnail_manager, "set_paused", pauses.append)
    window.view_host.show_workspace("3d")
    view = window.terrain_view
    view.stroke_started.emit(1.0, 1.0, "primary")
    assert pauses == [True]
    view.stroke_finished.emit()
    QTest.qWait(INSIDE_THE_HOLD_MS)
    # A second stroke inside the hold keeps the thumbnails paused.
    view.stroke_started.emit(1.0, 1.0, "primary")
    view.stroke_finished.emit()
    QTest.qWait(INSIDE_THE_HOLD_MS)
    assert pauses == [True, True]
    QTest.qWait(PAST_THE_HOLD_MS)
    assert pauses == [True, True, False]


# The open test's quiet period after the load, short enough to wait out in a test.
TEST_LOAD_HOLD_MS = 200
PAST_THE_LOAD_HOLD_MS = TEST_LOAD_HOLD_MS * 2


def test_a_map_open_pauses_the_thumbnails_until_after_the_load(
        make_window: Callable[[], main_window.MainWindow], make_map: Callable, monkeypatch: pytest.MonkeyPatch,
        app: QApplication) -> None:
    monkeypatch.setattr(main_window, "THUMBNAIL_RESUME_AFTER_LOAD_MS", TEST_LOAD_HOLD_MS)
    window = make_window()
    pauses: list[bool] = []
    monkeypatch.setattr(window.thumbnail_manager, "set_paused", pauses.append)
    monkeypatch.setattr(window, "_start_task", lambda key, operation, at_once=False: None)
    doc, _ = make_map(14, 14)
    window.show_document(doc)
    key = ("object_assets", window._game_generation, window._map_generation, ())
    window._tasks[key] = object()
    window._after_task(key)   # a delivery while the load goes on keeps the pause
    QTest.qWait(PAST_THE_LOAD_HOLD_MS)
    assert pauses == [True]
    del window._tasks[key]
    window._after_task(key)   # the last delivery ends the load
    QTest.qWait(PAST_THE_LOAD_HOLD_MS)
    assert pauses == [True, False]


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
    window.view_host.show_workspace("3d")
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
    window.view_host.show_workspace("2d")
    other_key = ("feature_textures", *generation, ("third",))
    window._start_task(other_key, lambda: None)
    window._start_queued_tasks()
    assert [task.key for task in started][-1] == other_key
    window._tasks.clear()
    window.terrain_view = None


def test_the_objects_load_tasks_go_to_the_lane_at_once(make_window, monkeypatch):
    """The terrain textures and the object assets go to the one-worker lane
    as they are requested, behind the terrain prep: the quiet period had
    them wait ~0.25 s after the open on the real map. The other tasks keep
    the quiet period."""
    window = make_window()
    lane = []
    monkeypatch.setattr(main_window, "map_load_pool", lambda: SimpleNamespace(start=lane.append))
    generation = window._game_generation, window._map_generation
    for name in ("textures", "object_assets", "particle_assets", "feature_textures"):
        window._start_task((name, *generation, ()), lambda: None)
    assert [task.key[0] for task in lane] == ["textures", "object_assets"]
    assert [task.key[0] for task in window._queued_tasks] == ["particle_assets", "feature_textures"]
    window._tasks.clear()
    window._queued_tasks.clear()


def test_the_slot_thumbnails_wait_for_the_objects(make_window, monkeypatch):
    """Slot thumbnails are seconds of background Python on a big map: run
    beside the object load and the view's uploads they share the GIL and the
    objects appear later, so they wait as the feature previews do."""
    window = make_window()
    started = []
    monkeypatch.setattr(main_window, "map_load_pool", lambda: SimpleNamespace(start=started.append))
    monkeypatch.setattr(main_window, "QThreadPool", SimpleNamespace(globalInstance=lambda: SimpleNamespace(start=started.append)))
    pending = [True]
    window.terrain_view = SimpleNamespace(uploads_pending=lambda: pending[0])
    window.view_host.show_workspace("3d")
    key = ("slot_thumbnails", window._game_generation, window._map_generation, ("slot",))
    window._start_task(key, lambda: None)
    window._start_queued_tasks()
    assert not started and [task.key for task in window._queued_tasks] == [key]
    pending[0] = False
    window._objects_uploaded()
    window._start_queued_tasks()
    assert [task.key for task in started] == [key] and not window._queued_tasks
    window._tasks.clear()
    window.terrain_view = None


def test_a_held_task_never_delays_the_other_tasks(make_window, monkeypatch):
    # The hold's fallback has its own timer: a task queued meanwhile starts at the next quiet turn.
    window = make_window()
    started = []
    monkeypatch.setattr(main_window, "map_load_pool", lambda: SimpleNamespace(start=started.append))
    window.terrain_view = SimpleNamespace(uploads_pending=lambda: True)
    window.view_host.show_workspace("3d")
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
    window.view_host.show_workspace("3d")
    key = ("feature_textures", window._game_generation, window._map_generation, ("track",))
    window._start_task(key, lambda: None)
    window._start_queued_tasks()
    assert not started and window._task_hold_timer.isActive()
    window._hold_expired()   # the clock has not reached 10 s, the timer has fired
    assert [task.key for task in started] == [key] and window._tasks_held_since is None


def test_an_open_freezes_the_heap_before_it_parses(make_window, make_map, monkeypatch):
    """The first open's own allocations trigger full collections; frozen
    first (collector.opening), they skip the startup heap. Revert too."""
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    order = []
    monkeypatch.setattr(collector, "opening", lambda: order.append("opening"))
    parse = main_window.MapDocument.open.__func__

    def opened(cls, path, *args, **kwargs):
        order.append("parse")
        return parse(cls, path, *args, **kwargs)
    monkeypatch.setattr(main_window.MapDocument, "open", classmethod(opened))
    assert window.open_map(doc.path)
    assert order[:2] == ["opening", "parse"]
    del order[:]
    assert window.revert_map()
    assert order[:2] == ["opening", "parse"]


def bound_state(binder):
    """Every bound control's and command trigger's visible state."""
    from PySide6.QtWidgets import QComboBox
    rows = []
    for binding in binder._bindings:
        widget = binding.widget
        items = tuple(widget.itemText(i) for i in range(widget.count())) if isinstance(widget, QComboBox) else ()
        rows.append((binding.key, widget.isEnabled(), widget.toolTip(), repr(binding.read()), items))
    rows += [(command.id, trigger.objectName(), trigger.text(), trigger.isEnabled(), trigger.toolTip())
             for trigger, _, command in binder._commands]
    return rows


def test_an_open_refreshes_the_bound_controls_once_to_the_same_state(make_window, make_map, monkeypatch):
    """Each controller an open reconfigures signals a change, and each
    change re-synced every bound control (76 full passes, 0.35 s of the
    real map's open). They now collect into one pass at the end, which
    must leave every control as the separate passes did."""
    from contextlib import nullcontext
    from tededit.ui import bindings
    window = make_window()
    binder = window.binder
    window.show_document(make_map(14, 14, lighting=True)[0])
    passes = []
    refresh = bindings.Binder.refresh

    def counted(self, *args):
        passes.append(self)
        return refresh(self, *args)
    monkeypatch.setattr(bindings.Binder, "refresh", counted)
    binder.batched = lambda: nullcontext()      # as before: a pass per change
    try:
        window.show_document(make_map(14, 14, lighting=True)[0])
    finally:
        del binder.batched
    separate = bound_state(binder)
    assert passes.count(binder) > 10
    del passes[:]
    window.show_document(make_map(14, 14, lighting=True)[0])
    assert passes.count(binder) == 1
    assert bound_state(binder) == separate


def test_a_failed_open_still_schedules_the_sweep_of_the_frozen_heap(make_window, make_map, monkeypatch):
    """collector.opening freezes the heap before the parse; an open (or a
    revert) whose parse fails must still arm the settle that sweeps it, or
    the cycles frozen with it outlive the session."""
    from PySide6.QtWidgets import QMessageBox
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)

    def broken(cls, path, *args, **kwargs):
        raise ValueError("unreadable map")
    monkeypatch.setattr(main_window.MapDocument, "open", classmethod(broken))
    for attempt in (lambda: window.open_map(doc.path), window.revert_map):
        window._settle_timer.stop()
        assert not attempt()
        assert window._settle_timer.isActive()
        assert window._settle_timer.interval() == collector.delay_ms()
