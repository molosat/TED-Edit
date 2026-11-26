"""Native Windows verification of the Phase 1 swap contract (§8.4). Native only:
run without QT_QPA_PLATFORM and collect only tests/test_native_*.py."""

import json
import os
import statistics
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.native_windows

if sys.platform != "win32":
    pytest.skip("Windows only", allow_module_level=True)

from test_document_save import make_map  # noqa: F401,E402  (synthetic kernel fixture, temp dir)

from collections.abc import Callable
from time import perf_counter

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication, QTabBar, QWidget

from parked_churn import IdleTurns, ParkedChurnCounter
from tededit.ui.main_window import MainWindow
from tededit.tools.hotswap_spike import (FRAME_MS, TARGET_MS, Probe, continuity_errors, interruption_frames,
                                         percentile, swap_record)
SIZES = {"small": (33, 33), "large": (257, 257)}
RESULTS = {}
# The OpenGL swap gate (assert_swap_gate). Modern and Legacy swaps are separate
# populations (Modern runs 20-30 ms slower), and the nearest-rank p95 of 20
# swaps is the second-worst one, so a single scheduler hitch decided it. The
# gate is instead each destination's median under TARGET_MS, the typical swap,
# stable to a few ms within a run, and every swap under this ceiling, a stall
# a user would see. Steady swaps measured at most 316 ms in 60 runs. The
# ceiling covers the untimed warm-up swaps too (first Modern bind 206-297 ms).
SWAP_HITCH_CEILING_MS = 400.0
# The parked-shell idle gate (test_parked_shell_leaves_an_idle_window_idle).
# An idle Modern window measured 0.21-0.31 ms of GUI-thread CPU per turn; a
# parked Legacy that re-hid QMainWindow's dock tab strip on every Show kept
# the window relaying out forever, at 14-15.6 ms per turn.
IDLE_TURN_MS = 15                    # one single-shot timer per turn, as the real-input stroke driver steps
IDLE_TURNS = 200
IDLE_TURN_CPU_BUDGET_MS = 1.0
BACKGROUND_TASKS_TIMEOUT_MS = 60000  # the catalogue's thumbnail sources took about 11 s
SAVED_INTERFACE_TIMEOUT_MS = 20000   # make_window's startup switch into the saved interface


@pytest.fixture(scope="module", autouse=True)
def report():
    yield
    print("\nPHASE1_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


@pytest.fixture(scope="module")
def app():
    from tededit.tools import hotswap_spike
    hotswap_spike.keep_display_awake()
    application = hotswap_spike.application()
    if application.platformName().lower() != "windows":
        pytest.skip(f"Qt's windows platform is required (current: {application.platformName()})")
    return application


def wait_for(condition, timeout_ms=8000):
    from tededit.tools import hotswap_spike
    return hotswap_spike.wait_for(condition, timeout_ms)


def keep_on_top(window):
    """Hold the test window above other windows without activating it.
    Unattended, Windows' foreground lock can leave activateWindow() behind
    another application's window: Direct3D9 then stops presenting and screen
    captures read that window's pixels. HWND_TOPMOST with SWP_NOACTIVATE
    (and no Qt flag, which would recreate the native window) avoids both."""
    import ctypes
    user32 = ctypes.windll.user32
    SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE, GWL_EXSTYLE, WS_EX_TOPMOST = 0x1, 0x2, 0x10, -20, 0x8
    hwnd = ctypes.c_void_p(int(window.winId()))
    assert user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0,   # HWND_TOPMOST
                               SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)
    assert user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOPMOST


@pytest.fixture
def game_root(app):
    try:
        from tededit.d3d.renderer import load_dll
        load_dll()
    except (ImportError, OSError) as exc:
        RESULTS["d3d_qualification"] = "UNVERIFIED: native DLL unavailable"
        pytest.skip(f"tedrender.dll unavailable: {exc}")
    from tededit.gamedata import GameData, find_game_roots
    from tededit.d3d.effects import EffectLibrary
    from tededit.d3d.scene import TERRAIN_EFFECT
    roots = [Path(os.environ["TEDEDIT_GAME"])] if os.environ.get("TEDEDIT_GAME") else list(find_game_roots())
    if not roots:
        RESULTS["d3d_qualification"] = "UNVERIFIED: game shaders unavailable"
        pytest.skip("Native scene qualification requires game shaders")
    library = None
    try:
        library = EffectLibrary(GameData(roots[0]))
        assert library.resolve(TERRAIN_EFFECT).data
    except (OSError, AssertionError):
        RESULTS["d3d_qualification"] = "UNVERIFIED: terrain shader unavailable"
        pytest.skip("Native scene qualification requires the compiled terrain shader")
    finally:
        if library is not None:
            library.deleteLater()
    return roots[0]


@pytest.fixture
def make_window(app, monkeypatch, request, isolated_session_state):
    # isolated_session_state (tests/conftest.py) points main_window.QSettings
    # at a temporary ini store: these windows, and the terrainRenderer and
    # gameFolder written below, never reach the user's registry key.
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QMessageBox
    from tededit.ui import main_window
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(f"Unexpected dialog: {args[2]}"))
    windows = []

    def make(renderer: str = "Direct3D9", *, stay_in_legacy: bool = False) -> MainWindow:
        """A window started as tededit/__main__.py starts one: built in Legacy,
        shown, then entering the saved interface (unset: Modern, where a real
        user starts). ``stay_in_legacy`` skips that last step, for tests about
        the Legacy shell or a swap out of it."""
        settings = main_window.QSettings("tededit", "tededit")
        settings.setValue("terrainRenderer", renderer)
        if renderer == "Direct3D9":
            settings.setValue("gameFolder", str(request.getfixturevalue("game_root")))
        window = main_window.MainWindow()
        window.resize(1280, 800)
        window.show()
        windows.append(window)
        assert wait_for(lambda: window.isVisible(), 2000)
        if not stay_in_legacy:
            assert window.apply_saved_interface(), window.interface_switcher.last_failure_stage
            assert wait_for(lambda: window.interface_switcher.pending is None, SAVED_INTERFACE_TIMEOUT_MS), \
                "the saved interface never finished mounting"
            assert window.shell.name == window.settings.value("interface", "modern"), window.renderer_failure
        # Keep the frame on screen (800 px is too tall at 150% on 1080p). The
        # D3D back buffer starts monitor-sized, so an on-screen view fits it.
        available = window.screen().availableGeometry()
        frame = window.frameGeometry().size() - window.size()
        window.resize(min(1280, available.width() - frame.width()), min(800, available.height() - frame.height()))
        window.move(available.topLeft())
        fits = lambda: available.contains(window.frameGeometry())  # noqa: E731
        assert wait_for(fits, 2000), (window.frameGeometry(), available, window.minimumSizeHint())
        keep_on_top(window)
        return window
    yield make
    for window in windows:
        if window.interface_switcher.pending is not None:
            window.interface_switcher.abort("test teardown")
        if window.terrain_view is not None and hasattr(window.terrain_view, "cleanup"):
            window.terrain_view.cleanup()
        window._detach_tasks()
        window._detach_document()
        window.autosave.close()
        window.close()
        window.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def switch(window, name, **options):
    switcher = window.interface_switcher
    results = []
    slot = lambda destination, ok, message: results.append((ok, message))  # noqa: E731
    switcher.finished.connect(slot)
    try:
        started = switcher.request(name, **options)
        if started and switcher.pending is not None:
            assert wait_for(lambda: switcher.pending is None), f"switch to {name} never finished"
    finally:
        switcher.finished.disconnect(slot)
    return results[-1] if results else (started, "")


def presents_again(view, timeout_ms=3000):
    seen = []

    def slot(moment):
        seen.append(moment)
    view.first_presented.connect(slot)
    try:
        view.expect_first_present()
        return wait_for(lambda: seen, timeout_ms)
    finally:
        view.first_presented.disconnect(slot)


def current_assets_ready(window):
    if window.game_data is None:
        return False
    # Wait for indexing, textures, object/particle assets and feature work for this generation.
    # Thumbnail keys carry the manager's batch ids, not a map generation
    # (MainWindow._update_progress): batch 1 of map 1 is not map work, and
    # counting it made a fingerprint batch queued just after the assets
    # landed turn a met wait false again.
    pending = [key for key in window._tasks if key[1] == window._game_generation
               and key[0] not in ("thumbnails", "thumbnail_sources")
               and (len(key) < 3 or key[0] in ("names", "templates", "xml") or key[2] == window._map_generation)]
    requested = (window._textures_requested, window._object_assets_requested, window._particle_assets_requested)
    view = window.terrain_view
    return (not pending and all(key is not None and key not in window._tasks for key in requested)
            and view is not None and view._object_assets is not None and view._particle_assets is not None
            and bool(view._raw_textures))


def scene_resources(view):
    assert view.renderer is not None and view._effects is not None
    scene = view._scene
    assert scene is not None and scene.renderer is view.renderer
    assert scene.effect is not None and scene.mesh is not None and scene.texture is not None
    assert scene._meshes and scene._textures and scene._blocks and scene.chunk_meshes
    assert scene.draws and any(draw[3] > 0 for draw in scene.draws)  # (effect, mesh, start, primitive_count, ...)
    assert all(getattr(view, name) is not None for name in
               ("_prims", "_water", "_sky", "_objects", "_shadows", "_post", "_overlays", "_particles"))
    assert view.draw_list  # a successful Present of a clear colour is insufficient
    return scene


def qualify_d3d_scene(window):
    from tededit.ui.d3d_view import D3DTerrainView
    # Real game data: indexing, textures and object/particle assets take tens of seconds.
    assert wait_for(lambda: current_assets_ready(window), 60000), "current-generation assets did not become ready"
    view = window.terrain_view
    assert isinstance(view, D3DTerrainView), "D3D qualification cannot use the OpenGL fallback"
    assert presents_again(view), "no successful presentation after asset readiness"
    scene = scene_resources(view)
    assert scene._document is window.document and scene._model is view._model
    RESULTS["d3d_qualification"] = "game shader loaded; terrain meshes, textures, blocks and draws populated"
    RESULTS["synthetic_texture_fallbacks"] = len(scene.failures)
    return view


def open_map(window, make_map, size):
    doc, _ = make_map(*SIZES[size], lighting=True)
    assert window.open_map(doc.path)
    # Dock minimums after a map opens must not push the window past the screen.
    from PySide6.QtWidgets import QApplication
    QApplication.processEvents()
    available = window.screen().availableGeometry()
    assert available.contains(window.frameGeometry()), (window.frameGeometry(), available, window.minimumSizeHint())
    if window.controllers.session_controller.get("renderer") == "Direct3D9":
        window.view_host.show_workspace("3d")
        qualify_d3d_scene(window)  # all asset work and populated-scene presentation precede timing


def dirty(window):
    from tededit import brushes
    from tededit.brushes import Brush
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    window._document_changed(window.document)
    return list(window.document.history.labels)


def summarize(timings, samples=()):
    """samples: one swap_record() per timing, in the same order (verification criteria's rules)."""
    values = sorted(t["ms"] for t in timings)
    destinations: list[str] = sorted({t["destination"] for t in timings})
    shown = [t["shown_to_present_ms"] for t in timings if t["three_d"]]
    constant = [t["ms"] for t, s in zip(timings, samples) if not s["resized"]]
    resized = [t["ms"] for t, s in zip(timings, samples) if s["resized"]]
    return {"swaps": len(values), "median_ms": values[len(values) // 2] if values else None,
            "p95_ms": percentile(values, 0.95),
            "max_ms": values[-1] if values else None,
            "destination_median_ms": {d: statistics.median(t["ms"] for t in timings if t["destination"] == d)
                                      for d in destinations},
            "constant_size_swaps": len(constant), "constant_size_p95_ms": percentile(constant, 0.95),
            "resized_swaps": len(resized), "resized_p95_ms": percentile(resized, 0.95),
            "max_shown_to_present_frames": interruption_frames(max(shown)) if shown else None,
            "continuity_errors": continuity_errors(samples) if samples else []}


def assert_swap_gate(summary: dict) -> None:
    """summary: summarize()'s report of the timed swaps; SWAP_HITCH_CEILING_MS states the rule."""
    medians_ms: dict[str, float] = summary["destination_median_ms"]
    assert medians_ms and all(median_ms < TARGET_MS for median_ms in medians_ms.values()), summary
    assert summary["max_ms"] < SWAP_HITCH_CEILING_MS, summary


@pytest.mark.native_timing
@pytest.mark.parametrize("size", ["small", "large"])
def test_d3d_round_trips_meet_the_targets(make_window, make_map, size):
    window = make_window()
    open_map(window, make_map, size)
    labels = dirty(window)
    window.view_host.show_workspace("3d")
    view = window.terrain_view
    assert qualify_d3d_scene(window) is view
    probe = Probe(view)
    samples = []
    renderer = view.renderer
    resets_before = renderer.reset_count()
    growths = 0
    window.interface_switcher.timings.clear()
    for _ in range(10):
        for name in ("legacy", "modern"):   # round trips out of Modern, where the window starts
            probe.events.clear()
            buffer = renderer.back_buffer_size
            visible, size_before, start = view.isVisible(), view.size(), perf_counter()
            assert switch(window, name) == (True, "")
            samples.append(swap_record(probe, start, visible, size_before))
            pixel = view._pixel_size()
            # The buffer starts monitor-sized and only grows; the window fits
            # the screen, so neither shell's view may outgrow it.
            growths += pixel[0] > buffer[0] or pixel[1] > buffer[1]
            scene_resources(view)
    timings = list(window.interface_switcher.timings)
    summary = summarize(timings, samples)
    summary["device_resets"] = renderer.reset_count() - resets_before
    summary["back_buffer_growths"] = growths
    RESULTS[f"d3d_round_trips_{size}"] = summary
    assert summary["swaps"] == 20 and summary["continuity_errors"] == [], summary
    # Both shells resize the viewport within the existing back buffer. Every
    # swap counts toward latency; none may replace or reset the device.
    assert view.renderer is renderer and growths == 0, summary
    assert summary["device_resets"] == 0, summary
    assert summary["p95_ms"] < TARGET_MS, summary
    assert list(window.document.history.labels) == labels and window.document.dirty


# Variant S: stable host, stable HWND and renderer.
def test_native_window_across_swaps(make_window, make_map):
    window = make_window()
    open_map(window, make_map, "small")
    window.view_host.show_workspace("3d")
    view = window.terrain_view
    assert qualify_d3d_scene(window) is view
    hwnd, renderer = int(view.winId()), view.renderer
    for _ in range(5):
        for name in ("legacy", "modern"):   # out of Modern and back, where the window starts
            assert switch(window, name) == (True, "")
            assert int(view.winId()) == hwnd and view.renderer is renderer
            assert presents_again(view)
            scene_resources(view)
    RESULTS["variant_s_hwnd_changes"] = 0
    assert view.native_window_generation == 0


def test_resize_and_device_reset_keep_presenting(make_window, make_map):
    window = make_window()
    open_map(window, make_map, "small")
    assert switch(window, "modern") == (True, "")
    view = window.terrain_view
    generation = view.native_window_generation
    for width, height in ((1100, 780), (1600, 1000), (1280, 800)):
        window.resize(width, height)
        assert presents_again(view)
    pixel = view._pixel_size()
    renderer = view.renderer
    count = renderer.reset_count()
    buffer_width, _ = renderer.back_buffer_size
    assert renderer.resize(buffer_width + 2, pixel[1])  # ResetEx on the same HWND
    assert renderer.resize(*pixel)                     # within-buffer resize only
    assert renderer.reset_count() == count + 1
    assert presents_again(view)
    assert renderer.view_size == pixel and view.renderer is renderer
    scene_resources(view)
    assert view.native_window_generation == generation   # the reset path, not a replacement


def test_hwnd_replacement_rebuilds_the_scene_in_modern(make_window, make_map):
    from tededit.tools import hotswap_spike
    window = make_window()
    open_map(window, make_map, "small")
    assert switch(window, "modern") == (True, "")
    view = window.terrain_view
    assert qualify_d3d_scene(window) is view
    old_renderer, old_scene = view.renderer, scene_resources(view)
    document, model = old_scene._document, old_scene._model
    textures = dict(view._raw_textures)
    pose = view.camera
    pose.yaw_deg = 63.0
    view.camera = pose
    assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg
    generation = view.native_window_generation
    method = hotswap_spike.force_new_native_window(view)
    assert method is not None
    assert presents_again(view)
    rebuilt = scene_resources(view)
    assert view.native_window_generation == generation + 1 and view.camera.yaw_deg == 63.0
    assert view.renderer is not old_renderer and rebuilt is not old_scene
    assert rebuilt.renderer is view.renderer and rebuilt.effect is not None
    assert rebuilt._document is document and rebuilt._model is model
    assert view._raw_textures == textures and rebuilt._meshes and rebuilt._textures and rebuilt._blocks
    RESULTS["hwnd_replacement_method"] = method


def test_rollback_resumes_rendering_with_unsaved_state(make_window, make_map):
    window: MainWindow = make_window(stay_in_legacy=True)   # a failed swap out of Legacy
    open_map(window, make_map, "small")
    labels = dirty(window)
    window.view_host.show_workspace("3d")
    view = window.terrain_view
    assert qualify_d3d_scene(window) is view
    window.interface_switcher.faults["layout"] = "injected layout failure"
    ok, message = switch(window, "modern")
    assert not ok and "injected layout failure" in message and window.shell.name == "legacy"
    assert not view.rendering_suspended and presents_again(view)
    assert list(window.document.history.labels) == labels and window.document.dirty
    assert window.settings.value("interface") is None


def test_recovery_and_retry_with_unsaved_state(make_window, make_map):
    window = make_window()
    open_map(window, make_map, "small")
    labels = dirty(window)
    # Modern is the unset default (make_window): the recovery to Legacy and the
    # retry must leave the saved choice unset (apply_saved_interface).
    window.terrain_view.failed.emit("simulated device loss")
    assert wait_for(lambda: window.shell.name == "legacy" and window.view_host.current_workspace() == "2d")
    assert window.renderer_failure and window.settings.value("interface") is None
    assert list(window.document.history.labels) == labels and window.document.dirty
    assert window.retry_3d()
    view = window.terrain_view
    assert presents_again(view) and window.renderer_failure == ""
    assert qualify_d3d_scene(window) is view and not window.renderer_recovery.retry_pending
    assert window.settings.value("interface") is None


@pytest.mark.native_timing
def test_modern_to_legacy_2d_with_and_without_a_renderer(make_window, make_map, monkeypatch):
    from tededit.ui import main_window
    window = make_window()
    open_map(window, make_map, "large")
    assert switch(window, "modern") == (True, "")
    window.interface_switcher.timings.clear()
    assert switch(window, "legacy", workspace="2d") == (True, "")
    readiness = window.interface_switcher.timings[-1]
    RESULTS["legacy_2d_readiness_ms_with_renderer"] = readiness["ms"]
    assert not readiness["three_d"] and readiness["ms"] < TARGET_MS

    def no_renderer(parent):
        raise RuntimeError("no renderer")
    monkeypatch.setattr(main_window, "create_terrain_view", no_renderer)
    window.set_terrain_renderer("Direct3D9")      # the view goes; recreating it fails → recovery
    assert wait_for(lambda: bool(window.renderer_failure))
    ok, _ = switch(window, "modern")
    assert not ok
    assert wait_for(lambda: window.shell.name == "legacy" and window.view_host.current_workspace() == "2d")
    RESULTS["legacy_2d_without_renderer"] = "recovered"


@pytest.mark.native_timing
def test_opengl_swaps_with_a_real_context(make_window, make_map):
    # Legacy start: the warm-up gate below covers the first bind of the
    # idle-prebuilt Modern shell, which only a Legacy user's first swap does.
    window: MainWindow = make_window("OpenGL", stay_in_legacy=True)
    open_map(window, make_map, "small")
    window.view_host.show_workspace("3d")
    view = window.terrain_view
    if view is None or not hasattr(view, "context"):
        pytest.skip(f"OpenGL 3.3 unavailable: {window.renderer_failure}")
    assert presents_again(view)
    # One warm-up round trip first: the first swap to Modern binds the
    # idle-prebuilt shell (once per session, 206-297 ms). It is held to the
    # hitch ceiling only, so every swap in the medians is a steady one.
    assert switch(window, "modern") == (True, "")
    assert switch(window, "legacy") == (True, "")
    warm_up_ms: list[float] = [timing["ms"] for timing in window.interface_switcher.timings[-2:]]
    window.interface_switcher.timings.clear()
    for _ in range(10):
        assert switch(window, "modern") == (True, "")
        assert switch(window, "legacy") == (True, "")
    summary = summarize(window.interface_switcher.timings)
    summary["warm_up_ms"] = warm_up_ms
    summary["first_modern_ms"] = warm_up_ms[0]
    RESULTS["opengl_swap_timings"] = list(window.interface_switcher.timings)
    RESULTS["opengl_round_trips"] = summary
    assert_swap_gate(summary)
    assert max(warm_up_ms) < SWAP_HITCH_CEILING_MS, summary


def parked_widgets(window: MainWindow) -> set[QWidget]:
    """Every widget of the parked shells, with the window's dock tab strips
    (QMainWindow owns them, but they show only Legacy's docks)."""
    roots: list[QWidget] = [widget for shell in window.interface_switcher.parked.values()
                            for widget in shell._owned_widgets()]
    roots += window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly)
    return {*roots, *(child for root in roots for child in root.findChildren(QWidget))}


def measure_idle_turns(window: MainWindow) -> IdleTurns:
    """GUI-thread CPU per turn of an IDLE_TURN_MS single-shot timer, over
    IDLE_TURNS turns, and the churn events the parked widgets got meanwhile."""
    from test_native_phase7 import cpu_ms, quiet     # late: test_native_phase7 imports this module
    # Catalogue thumbnails render for minutes and repaint the progress pill
    # a few times a second; that is background work, not an idle window's.
    assert wait_for(lambda: not window._tasks, BACKGROUND_TASKS_TIMEOUT_MS), sorted(window._tasks)
    window.thumbnail_manager.stop()
    quiet(window)
    clock: Callable[[], float] = cpu_ms()
    counter = ParkedChurnCounter(parked_widgets(window))
    application: QApplication = QApplication.instance()
    application.installEventFilter(counter)
    try:
        cpu_before_ms, started = clock(), perf_counter()
        for _ in range(IDLE_TURNS):
            turn = QEventLoop()
            QTimer.singleShot(IDLE_TURN_MS, turn.quit)
            turn.exec()
        cpu_per_turn_ms: float = (clock() - cpu_before_ms) / IDLE_TURNS
        wall_per_turn_ms: float = (perf_counter() - started) * 1000 / IDLE_TURNS
    finally:
        application.removeEventFilter(counter)
    return IdleTurns(cpu_per_turn_ms=round(cpu_per_turn_ms, 2), wall_per_turn_ms=round(wall_per_turn_ms, 2),
                     parked_churn_events=counter.counts)


@pytest.mark.native_timing
def test_parked_shell_leaves_an_idle_window_idle(make_window: Callable[..., MainWindow]) -> None:
    """Modern entered as startup enters it (Legacy built, then parked), and
    again after a Legacy round trip: an idle turn costs at most
    IDLE_TURN_CPU_BUDGET_MS of GUI-thread CPU, and nothing of the parked
    shell is shown, hidden or laid out. No map is open, as at startup: a 3D
    view's own frames would cost more than the budget, and the parked shell
    needs no map to churn."""
    window: MainWindow = make_window("OpenGL")
    assert "legacy" in window.interface_switcher.parked
    at_startup: IdleTurns = measure_idle_turns(window)
    assert switch(window, "legacy") == (True, "")
    assert switch(window, "modern") == (True, "")
    after_round_trip: IdleTurns = measure_idle_turns(window)
    RESULTS["parked_shell_idle"] = dict(at_startup=at_startup, after_round_trip=after_round_trip)
    for measured in (at_startup, after_round_trip):
        assert measured["parked_churn_events"] == {}, measured
        assert measured["cpu_per_turn_ms"] <= IDLE_TURN_CPU_BUDGET_MS, measured
