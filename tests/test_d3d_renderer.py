"""Optional native smoke check; CPU/error-path checks need no native DLL."""

import os
import sys

import numpy as np
import pytest

from tededit.d3d import renderer as module


def test_missing_dll_has_actionable_import_error(monkeypatch):
    path = module.DLL_PATH.parent / "missing-test-tedrender.dll"
    assert not path.exists()
    monkeypatch.setattr(module, "DLL_PATH", path)
    with pytest.raises(ImportError, match=r"missing.*tedrender\.dll.*build\.cmd.*June 2010"):
        module.Renderer(0, 320, 240)


def test_absent_installed_dll_is_reported():
    if module.DLL_PATH.is_file():
        pytest.skip("DLL is installed; use the native test")
    with pytest.raises(ImportError, match="VS 2022 x64"):
        module.Renderer(0, 320, 240)


def test_numpy_conversion_preserves_row_vector_matrix_and_sliced_arrays():
    matrix = np.arange(16, dtype=np.float64).reshape(4, 4)
    converted = module._floats(matrix, (4, 4))
    np.testing.assert_array_equal(converted, matrix)
    assert converted.dtype == np.float32 and converted.flags.c_contiguous
    sliced = np.arange(24).reshape(4, 6)[:, :3]
    converted = module._floats(sliced, (4, 3))
    np.testing.assert_array_equal(converted, sliced)
    assert converted.flags.c_contiguous
    with pytest.raises(ValueError):
        module._uints([-1, 0, 1])
    with pytest.raises(ValueError):
        module._uints([2**32])
    with pytest.raises(ValueError):
        module._floats([np.nan])


def test_native_renderer_on_hidden_child_hwnd():
    if not module.DLL_PATH.is_file():
        pytest.skip("Build native/tedrender/build.cmd to enable the native smoke test")
    if sys.platform != "win32":
        pytest.skip("D3D9 requires Windows")
    # Do not change the process platform for this test or create an offscreen HWND.
    if os.environ.get("QT_QPA_PLATFORM", "").lower().split(":", 1)[0] in ("offscreen", "minimal"):
        pytest.skip("A real native Qt Windows platform is required")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    if app.platformName().lower() != "windows":
        pytest.skip("Run under Qt's default Windows platform")
    parent = QWidget()
    widget = QWidget(parent)
    widget.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
    widget.resize(320, 240)
    try:
        with module.Renderer(int(widget.winId()), 320, 240) as renderer:
            # Capture must succeed on an occluded hidden HWND and use its own
            # size; the BGRA readback becomes top-down RGBA in the wrapper.
            rgba = renderer.capture(80, 60, [], (0.1, 0.2, 0.3))
            assert rgba.shape == (60, 80, 4) and rgba.dtype == np.uint8
            np.testing.assert_allclose(rgba[0, 0], (25, 51, 76, 255), atol=1)
            # Hidden-window presentation may be skipped as occluded, but must not fail.
            assert isinstance(renderer.render(0.1, 0.2, 0.3, []), bool)
            assert isinstance(renderer.resize(400, 300), bool)
            assert renderer.capture(96, 72, [], (0.3, 0.2, 0.1)).shape == (72, 96, 4)
            assert isinstance(renderer.render(0.1, 0.2, 0.3, []), bool)
    finally:
        widget.close()
        parent.close()


def test_qt_lifecycle_and_orbit_without_dll(monkeypatch):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication
    from tededit.ui import d3d_view

    created = []

    class FakeRenderer:
        def __init__(self, hwnd, width, height):
            self.calls = []
            self.closed = False
            created.append(self)

        def resize(self, width, height):
            self.calls.append(("resize", width, height))
            return True

        def render(self, r, g, b, draws):
            self.calls.append(("render", draws))
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    # CPU widget checks do not need a default-platform HWND.
    if QApplication.instance() is None:
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    view = d3d_view.D3DView()
    initialized = []
    view.initialize_renderer = initialized.append
    assert view.renderer is None
    try:
        view.show()
        app.processEvents()

        assert initialized == created and len(created) == 1
        assert view.paintEngine() is None and view._timer.isActive()
        view.render()
        assert any(call[0] == "render" for call in created[0].calls)
        view.resize(400, 300)
        app.processEvents()
        assert any(call[0] == "resize" for call in created[0].calls)
        original_yaw, original_distance = view.yaw, view.distance
        view._mouse = QPointF(10, 10)
        move = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(30, 20), QPointF(30, 20),
                           Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier)
        view.mouseMoveEvent(move)
        assert view.yaw < original_yaw
        wheel = QWheelEvent(QPointF(30, 20), QPointF(30, 20),
                            QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        view.wheelEvent(wheel)
        assert view.distance < original_distance
        view.hide()
        assert not view._timer.isActive()
        view.show()
        assert len(created) == 1
    finally:
        view.close()
        assert created[0].closed
        app.processEvents()


def test_capture_wrapper_without_dll():
    import threading
    from types import SimpleNamespace
    calls = []
    def capture(width, height, draws, count, r, g, b, output):
        calls.append((width, height, count, r, g, b))
        rgba = np.ctypeslib.as_array(output, shape=(height * width * 4,)).reshape(height, width, 4)
        rgba[:] = (10, 20, 30, 255)
        return 0
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_capture=capture)
    rgba = renderer.capture(8, 6, [(0, 1)], (0.1, 0.2, 0.3))
    assert rgba.shape == (6, 8, 4) and rgba.flags.c_contiguous and rgba.dtype == np.uint8
    np.testing.assert_array_equal(rgba[-1, -1], (10, 20, 30, 255))
    assert calls[0][:3] == (8, 6, 1)
    with pytest.raises(ValueError):
        renderer.capture(0, 6, [])
    with pytest.raises(ValueError):
        renderer.capture(8, 6, [(0, -1)])


def test_draw_abi_ranges_blocks_and_legacy_pairs():
    import ctypes
    assert ctypes.sizeof(module.Draw) == 24
    assert [getattr(module.Draw, name).offset for name, _ in module.Draw._fields_] == list(range(0, 24, 4))
    legacy = module.Renderer._draws([(0, 4)])[0]
    assert (legacy.effect, legacy.mesh, legacy.start_index, legacy.primitive_count,
            legacy.block, legacy.preset) == (0, 4, 0, -1, -1, -1)
    draws = module.Renderer._draws([(2, 3, 90, 20, 7, 0)])
    assert (draws[0].start_index, draws[0].primitive_count, draws[0].block) == (90, 20, 7)
    assert len(module.Renderer._draws([])) == 0
    for invalid in ([(0, 1, -1, 1, -1, -1)], [(0, 1, 0, 1, -2, 0)], [(0, 1, 0)], [(0., 1.)]):
        with pytest.raises(ValueError):
            module.Renderer._draws(invalid)


def test_alpha_texture_wrapper_passes_contiguous_bytes():
    import threading
    from types import SimpleNamespace
    calls = []
    def create(w, h, alpha):
        calls.append((w, h, np.ctypeslib.as_array(alpha, shape=(w*h,)).copy()))
        return 5
    renderer = module.Renderer.__new__(module.Renderer)
    renderer._closed = False
    renderer._thread = threading.get_ident()
    renderer._dll = SimpleNamespace(tr_create_alpha_texture=create)
    alpha = np.array(((0, 255, 0), (255, 0, 255)), dtype=np.uint8)[:, ::-1]
    assert renderer.create_alpha_texture(alpha) == 5
    assert calls[0][:2] == (3, 2)
    np.testing.assert_array_equal(calls[0][2], alpha.ravel())
    with pytest.raises(ValueError):
        renderer.create_alpha_texture(alpha.astype(np.float32))


def test_capture_command_missing_dll_is_clear(monkeypatch, capsys, tmp_path):
    from tededit.tools import render_capture
    monkeypatch.setattr(render_capture, "DLL_PATH", tmp_path / "missing-tedrender.dll")
    assert render_capture.main(["absent.ted", "--out", str(tmp_path / "out.png")]) == 1
    error = capsys.readouterr().err
    assert "missing" in error and "build.cmd" in error and "June 2010" in error
    assert not (tmp_path / "out.png").exists()
