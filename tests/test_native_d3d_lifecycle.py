"""Native HWND loss and replacement on real D3D9. Native only."""

import ctypes
import sys
from time import perf_counter

import pytest

pytestmark = pytest.mark.native_windows

if sys.platform != "win32":
    pytest.skip("Windows only", allow_module_level=True)


from test_document_save import make_map  # noqa: F401  (synthetic land map fixture)


@pytest.fixture(scope="module")
def app():
    from tededit.tools import hotswap_spike
    hotswap_spike.keep_display_awake()
    return hotswap_spike.application()


@pytest.fixture
def presenting_view(app):
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QWidget
    from tededit.d3d.renderer import load_dll
    from tededit.tools import hotswap_spike
    from tededit.ui.d3d_view import D3DView

    try:
        load_dll()
    except (ImportError, OSError) as exc:
        pytest.skip(f"tedrender.dll unavailable: {exc}")
    # A child can grow beyond a monitor's width without the window manager
    # clamping a top-level window's geometry to its maximum tracking size.
    host = QWidget()
    host.resize(800, 600)
    view = D3DView(host)
    view.resize(640, 480)
    failures, presented = [], []
    view.failed.connect(failures.append)
    view.first_presented.connect(presented.append)
    try:
        view.expect_first_present()
        host.show()
        view.show()
        assert hotswap_spike.wait_for(lambda: presented or failures, 3000)
        assert presented and failures == []
        yield view
    finally:
        view.cleanup()
        view.close()
        host.close()
        host.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_resize_within_back_buffer_does_not_reset_and_presents_new_size(presenting_view):
    from tededit.tools import hotswap_spike

    view = presenting_view
    renderer = view.renderer
    count, generation, allocation = renderer.reset_count(), renderer.reset_generation, renderer.back_buffer_size
    presented = []
    view.first_presented.connect(presented.append)
    view.expect_first_present()
    start = perf_counter()
    view.resize(320, 240)
    assert hotswap_spike.wait_for(lambda: presented, 3000)
    assert renderer.view_size == view._pixel_size()
    assert all(v <= b for v, b in zip(renderer.view_size, allocation))
    assert renderer.reset_count() == count and renderer.reset_generation == generation
    assert renderer.back_buffer_size == allocation and view.renderer is renderer
    print(f"WITHIN_BUFFER_RESIZE_MS {(presented[0] - start) * 1000:.6f}")


def test_resize_past_back_buffer_resets_exactly_once(presenting_view):
    from tededit.tools import hotswap_spike

    view = presenting_view
    renderer = view.renderer
    count, generation = renderer.reset_count(), renderer.reset_generation
    buffer_w, buffer_h = renderer.back_buffer_size
    ratio = view.devicePixelRatioF()
    presented = []
    view.first_presented.connect(presented.append)
    view.expect_first_present()
    # Grow one dimension only, by more than the DPI rounding error.
    view.resize(int(buffer_w / ratio) + 2, 240)
    assert hotswap_spike.wait_for(lambda: presented, 3000)
    assert renderer.view_size == view._pixel_size()
    assert renderer.view_size[0] > buffer_w
    assert renderer.back_buffer_size[0] >= renderer.view_size[0]
    assert renderer.back_buffer_size[1] >= buffer_h
    assert renderer.reset_count() == count + 1 and renderer.reset_generation == generation + 1
    assert view.renderer is renderer and view.native_window_generation == 0
    # A failed allocation must not poison the retained buffer size and prevent
    # recovery on this same HWND when Qt subsequently supplies a valid size.
    allocation = renderer.back_buffer_size
    _pend_reset(renderer)
    assert renderer.reset_count() == count + 1
    assert renderer.resize(*view._pixel_size())
    assert renderer.back_buffer_size == allocation
    assert renderer.reset_count() == count + 2
    presented.clear()
    view.expect_first_present()
    assert hotswap_spike.wait_for(lambda: presented, 3000)


def test_main_window_opens_land_map_and_presents_d3d_terrain(app, monkeypatch, tmp_path, make_map):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
    from tededit.tools import hotswap_spike
    from tededit.ui import main_window
    from tededit.ui.d3d_view import D3DTerrainView

    settings = QSettings(str(tmp_path / "native-ui.ini"), QSettings.Format.IniFormat)
    settings.setValue("terrainRenderer", "Direct3D9")
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setenv("TEDEDIT_AUTOSAVE_DIR", str(tmp_path / "autosave"))
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda *args: pytest.fail(f"Unexpected dialog: {args[2]}"))
    document, _ = make_map(14, 14, lighting=True)
    window = main_window.MainWindow()
    view = None
    try:
        window.show()
        app.processEvents()
        assert window.open_map(document.path)
        window.view_host.show_workspace("3d")
        view = window.terrain_view
        assert isinstance(view, D3DTerrainView), window.statusBar().currentMessage()
        assert window.tabs.currentWidget() is window.view_host.shortcut_owner()
        assert window.view_host.widget_3d() is view
        assert window.document is not None and window.model.heights is not None
        assert view._model is window.model
        failures, presented = [], []
        view.failed.connect(failures.append)
        view.first_presented.connect(presented.append)
        view.expect_first_present()
        assert hotswap_spike.wait_for(lambda: bool(presented) or bool(failures), 3000), \
            window.statusBar().currentMessage()
        assert failures == [] and presented, window.statusBar().currentMessage()
        assert window.terrain_view is view and window.view_host.widget_3d() is view
        assert window.tabs.currentWidget() is window.view_host.shortcut_owner()
        assert view.renderer is not None and not view._failed
        assert view._hwnd == int(view.winId()) and hotswap_spike.native_window_alive(view._hwnd)
    finally:
        if view is not None:
            view.cleanup()
        window._detach_document()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_destroyed_window_returns_window_lost(app):
    from tededit.d3d.renderer import Renderer, WindowLostError
    user32 = ctypes.windll.user32
    user32.CreateWindowExW.restype = ctypes.c_void_p
    user32.CreateWindowExW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    user32.DestroyWindow.argtypes = [ctypes.c_void_p]
    hwnd = user32.CreateWindowExW(0, "STATIC", "tededit-lifecycle", 0, 0, 0, 64, 64, None, None, None, None)
    assert hwnd
    renderer = Renderer(hwnd, 64, 64)
    try:
        renderer.render(0.1, 0.1, 0.1, [])
        assert user32.DestroyWindow(hwnd)
        with pytest.raises(WindowLostError):
            renderer.render(0.1, 0.1, 0.1, [])
        with pytest.raises(WindowLostError):
            renderer.resize(80, 80)
    finally:
        renderer.close()


@pytest.fixture
def native_windows():
    user32 = ctypes.windll.user32
    user32.CreateWindowExW.restype = ctypes.c_void_p
    user32.CreateWindowExW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    user32.DestroyWindow.argtypes = [ctypes.c_void_p]
    user32.IsWindow.argtypes = [ctypes.c_void_p]
    windows = set()

    def create():
        hwnd = user32.CreateWindowExW(0, "STATIC", "tededit-pending-reset", 0x10000000,
                                     0, 0, 200, 150, None, None, None, None)
        assert hwnd
        windows.add(hwnd)
        return hwnd

    def destroy(hwnd):
        assert user32.DestroyWindow(hwnd)
        windows.remove(hwnd)
        assert not user32.IsWindow(hwnd)

    try:
        yield create, destroy
    finally:
        for hwnd in windows:
            assert user32.DestroyWindow(hwnd)


def _pend_reset(renderer):
    from tededit.d3d.renderer import NOT_READY, RendererError

    generation = renderer.reset_generation
    # Beyond D3D9's back-buffer caps, but a valid positive C int. ResetEx
    # rejects the size, leaving reset_pending set before we destroy the HWND.
    try:
        assert not renderer.resize((1 << 31) - 1, 64)
    except RendererError as exc:
        assert exc.status == -1 and "ResetEx" in str(exc)
    assert renderer.reset_generation == generation
    with pytest.raises(RendererError) as caught:
        renderer.create_target(1, 1)
    assert caught.value.status == NOT_READY, "the regression needs an actual pending native reset"


def _auxiliary_render(renderer, operation, target):
    if operation == "capture":
        return renderer.capture(8, 6, [])
    return renderer.render_target(target, [])


@pytest.mark.parametrize("operation", ["capture", "render_target"])
def test_pending_reset_with_destroyed_window_returns_window_lost(app, native_windows, operation):
    from tededit.d3d.renderer import WINDOW_LOST, Renderer, WindowLostError

    create, destroy = native_windows
    hwnd = create()
    renderer = Renderer(hwnd, 200, 150)
    try:
        target = renderer.create_target(8, 6)
        _pend_reset(renderer)
        destroy(hwnd)
        with pytest.raises(WindowLostError, match="Renderer window was destroyed") as caught:
            _auxiliary_render(renderer, operation, target)
        assert caught.value.status == WINDOW_LOST
        # The early rejection leaves the reset pending and remains safe to retry.
        with pytest.raises(WindowLostError):
            _auxiliary_render(renderer, operation, target)
    finally:
        renderer.close()


@pytest.mark.parametrize("operation", ["capture", "render_target"])
def test_pending_reset_auxiliary_window_loss_recovers_and_presents(app, native_windows, monkeypatch, operation):
    from tededit.d3d.renderer import WINDOW_LOST, WindowLostError
    from tededit.tools import hotswap_spike
    from tededit.ui.d3d_view import D3DView

    create, destroy = native_windows
    # Real device windows controlled by the test let us destroy the old HWND
    # inside before_render, after the view's check, without Qt's surface watcher
    # releasing the device first.
    current, replacement = [create()], None
    view = D3DView()
    monkeypatch.setattr(view, "winId", lambda: current[0])
    view.resize(200, 150)
    losses, failures, replaced, presented, rebuilt = [], [], [], [], []
    view.failed.connect(failures.append)
    view.native_window_replaced.connect(replaced.append)
    view.first_presented.connect(presented.append)
    view.initialize_renderer = rebuilt.append
    try:
        view.show()
        assert view.renderer is not None, failures
        view._timer.stop()
        old = view.renderer
        target = old.create_target(8, 6)
        pose = view.camera
        pose.yaw_deg, pose.distance = 41.0, 777.0
        view.camera = pose
        assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg

        def before_render(renderer):
            nonlocal replacement
            if renderer is old:
                _pend_reset(renderer)
                # Show the replacement above the Qt host, before destroying the
                # old window so Windows cannot reuse its HWND.
                replacement = create()
                destroy(current[0])
                current[0] = replacement
                try:
                    _auxiliary_render(renderer, operation, target)
                except WindowLostError as exc:
                    losses.append(exc.status)
                    raise

        view.before_render = before_render
        view.expect_first_present()
        view.render()
        assert losses == [WINDOW_LOST] and failures == [] and presented == []
        assert old._closed and view.renderer is not old and not view._failed
        assert replaced == [replacement] and view._hwnd == replacement
        assert rebuilt == [old, view.renderer] and view.native_window_generation == 1
        assert (view.camera.yaw_deg, view.camera.distance) == (41.0, 777.0)
        assert hotswap_spike.wait_for(lambda: bool(presented), 3000)
        assert failures == [] and not view._failed
    finally:
        view.cleanup()
        view.close()
        view.deleteLater()
        app.processEvents()


def test_forced_hwnd_replacement_recreates_and_presents(app):
    from PySide6.QtWidgets import QMainWindow
    from tededit.tools import hotswap_spike
    from tededit.ui.d3d_view import D3DView
    window = QMainWindow()
    window.resize(800, 600)
    view = D3DView()
    window.setCentralWidget(view)
    window.show()
    try:
        assert hotswap_spike.wait_for(lambda: view.renderer is not None)
        pose = view.camera
        pose.yaw_deg = 41.0
        view.camera = pose
        assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg
        replaced, presented, failures = [], [], []
        view.native_window_replaced.connect(replaced.append)
        view.first_presented.connect(presented.append)
        view.failed.connect(failures.append)
        before = int(view.winId())
        method = hotswap_spike.force_new_native_window(view)
        assert method is not None, "no way to force a new HWND on this Qt build (see the spike record)"
        view.expect_first_present()
        assert hotswap_spike.wait_for(lambda: presented, 3000)
        assert failures == []
        assert int(view.winId()) != before and replaced and replaced[-1] == int(view.winId())
        assert view.native_window_generation >= 1 and view.camera.yaw_deg == 41.0
    finally:
        view.cleanup()
        window.close()
        window.deleteLater()
        app.processEvents()
