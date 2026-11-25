"""Pure terrain tests always run; only GL tests depend on Qt/OpenGL support."""

import os
from pathlib import Path

import numpy as np
import pytest

from tededit.model import MapModel, ObjectInfo
from tededit.raster import slot_palette
from tededit.terrain import (TEXTURE_REPEAT_CELLS, build_mesh, corner_slots,
                             compact_slot_remap, mesh_bounds, object_markers, resize_rgba, sample_height,
                             texture_array)


def model(heights=None, layers=None, light=None, objects=()):
    h, w = heights.shape if heights is not None else (0, 0)
    return MapModel(Path("synthetic.ted"), w, h, heights, layers, light, None, objects=objects)


def test_indexed_mesh_positions_winding_and_light():
    heights = np.array([[0, 20, 40], [40, 60, 80]], dtype=np.float32)
    slots = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)
    mesh = build_mesh(model(heights, slots, np.array([[0, 51, 102], [153, 204, 255]], np.uint8)))
    assert mesh.vertices.shape == (6, 8)
    assert mesh.vertices.dtype == np.float32 and mesh.vertices.flags.c_contiguous
    assert mesh.indices.dtype == np.uint32
    np.testing.assert_array_equal(mesh.vertices[:, :3],
                                  [[0, 0, 0], [20, 0, 20], [40, 0, 40],
                                   [0, 20, 40], [20, 20, 60], [40, 20, 80]])
    np.testing.assert_array_equal(mesh.indices, [0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4])
    np.testing.assert_allclose(mesh.vertices[:, 6], np.linspace(0, 1, 6), atol=1e-7)
    np.testing.assert_array_equal(mesh.vertices[:, 7], slots.ravel())
    expected_normal = np.array([-1, -2, 1]) / np.sqrt(6)
    np.testing.assert_allclose(mesh.vertices[:, 3:6], np.tile(expected_normal, (6, 1)), atol=1e-7)
    triangles = mesh.vertices[mesh.indices.reshape(-1, 3), :3]
    assert np.all(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])[:, 2] > 0)
    assert mesh.has_light and not mesh.flat
    np.testing.assert_array_equal(mesh.bounds, [[0, 0, 0], [40, 20, 80]])


def test_corner_slot_order_and_shared_borders():
    corners = corner_slots(np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], np.uint8))
    np.testing.assert_array_equal(corners, [[[0, 1, 3, 4], [1, 2, 4, 5]],
                                           [[3, 4, 6, 7], [4, 5, 7, 8]]])
    np.testing.assert_array_equal(corners[:, 0, [1, 3]], corners[:, 1, [0, 2]])


@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (3, 1)])
def test_singleton_height_axes(shape):
    mesh = build_mesh(model(np.zeros(shape, np.float32)))
    assert mesh.vertices.shape == (np.prod(shape), 8)
    assert mesh.indices.size == 0
    assert mesh.corners.shape == (max(shape[0] - 1, 1), max(shape[1] - 1, 1), 4)
    np.testing.assert_array_equal(mesh.vertices[:, 3:6], np.tile([0, 0, 1], (np.prod(shape), 1)))
    assert not mesh.has_light


def test_flat_canvas_covers_negative_and_positive_object_bounds():
    objects = (ObjectInfo(1, 1, (-400, 800, 999), (0, 0, 0), False),
               ObjectInfo(2, 2, (200, -600, -999), (0, 0, 0), True))
    snapshot = model(objects=objects)
    mesh = build_mesh(snapshot)
    assert mesh.flat and not mesh.has_light
    np.testing.assert_array_equal(mesh.bounds, [[-420, -620, 0], [220, 820, 0]])
    markers = object_markers(snapshot)
    np.testing.assert_array_equal(markers[:, 2], [1000, 1020, -998, -978])
    assert markers.shape == (4, 6)
    assert np.any(markers[0, 3:] != markers[2, 3:])


def test_mesh_bounds_equal_the_built_mesh_bounds():
    rng = np.random.default_rng(7)
    objects = (ObjectInfo(1, 1, (-400, 800, 999), (0, 0, 0), False),)
    for snapshot in (model(rng.normal(0, 300, (17, 23)).astype(np.float32)), model(np.zeros((1, 5), np.float32)),
                     model(np.full((4, 4), -12.5, np.float32)), model(objects=objects), model()):
        np.testing.assert_array_equal(mesh_bounds(snapshot), build_mesh(snapshot).bounds)
    with pytest.raises(ValueError):
        mesh_bounds(model(np.array([[np.nan, 0.0]], np.float32)))


def test_empty_space_still_has_a_plane():
    mesh = build_mesh(model())
    assert mesh.vertices.shape == (4, 8) and mesh.indices.size == 6
    assert np.all(mesh.bounds[1, :2] > mesh.bounds[0, :2])


def test_bilinear_height_and_marker_base_uses_object_z():
    heights = np.array([[0, 20], [40, 100]], np.float32)
    assert sample_height(heights, 10, 10) == 40
    assert sample_height(heights, 5, 10) == 30
    assert sample_height(heights, -100, 100) == 40
    assert sample_height(heights, 20, 20) == 100
    obj = ObjectInfo(1, 1, (10, 10, 1000), (0, 0, 0), False)
    markers = object_markers(model(heights, objects=(obj,)))
    np.testing.assert_array_equal(markers[:, :3], [[10, 10, 1001], [10, 10, 1021]])
    without_z = ObjectInfo(2, 1, (10, 10), (0, 0, 0), False)
    fallback = object_markers(model(heights, objects=(without_z,)))
    np.testing.assert_array_equal(fallback[:, :3], [[10, 10, 41], [10, 10, 61]])


def test_bilinear_texture_resize_identity_and_centre():
    rgba = np.array([[[0, 10, 20, 30], [100, 110, 120, 130]],
                     [[200, 210, 220, 230], [100, 110, 120, 130]]], np.uint8)
    np.testing.assert_array_equal(resize_rgba(rgba, 2), rgba)
    np.testing.assert_array_equal(resize_rgba(rgba, 3)[1, 1], [100, 110, 120, 130])
    np.testing.assert_array_equal(resize_rgba(rgba, 1)[0, 0], [100, 110, 120, 130])
    assert resize_rgba(rgba[:, ::-1], 4).flags.c_contiguous


def test_texture_array_missing_palette_and_provided_slot():
    rgba = np.array([[[1, 2, 3, 4]]], np.uint8)
    used = [0, 7, 40, 63]
    images = texture_array({7: rgba}, size=3, slots=used)
    assert images.shape == (4, 3, 3, 4) and images.dtype == np.uint8
    for layer, slot in enumerate(used):
        np.testing.assert_array_equal(images[layer], np.broadcast_to(rgba[0, 0] if slot == 7 else slot_palette()[slot], (3, 3, 4)))
    assert TEXTURE_REPEAT_CELLS == 8


@pytest.mark.parametrize("image", [np.zeros((2, 2, 3), np.uint8),
                                   np.zeros((0, 2, 4), np.uint8), np.zeros((2, 2, 4), np.float32)])
def test_texture_validation(image):
    with pytest.raises(ValueError, match="RGBA"):
        resize_rgba(image)


def test_mesh_validation():
    with pytest.raises(ValueError, match="heightfield"):
        build_mesh(model(np.array([[np.nan]], np.float32)))
    with pytest.raises(ValueError, match="match"):
        build_mesh(model(np.zeros((2, 2), np.float32), np.zeros((3, 3), np.uint8)))
    with pytest.raises(ValueError, match="0..63"):
        corner_slots(np.array([[64]], np.uint8))
    with pytest.raises(ValueError, match="slots"):
        texture_array({64: np.zeros((1, 1, 4), np.uint8)})


def test_sparse_high_slots_have_compact_vertices_corners_and_textures():
    slots = np.array([[63, 17], [40, 63]], np.uint8)
    remap = compact_slot_remap(slots)
    assert remap == {17: 0, 40: 1, 63: 2}
    np.testing.assert_array_equal(corner_slots(slots), [[[63, 17, 40, 63]]])
    mesh = build_mesh(model(np.zeros((2, 2), np.float32), slots))
    assert mesh.slot_remap == remap
    np.testing.assert_array_equal(mesh.vertices[:, 7], [2, 0, 1, 2])
    np.testing.assert_array_equal(mesh.corners, [[[2, 0, 1, 2]]])
    unused_image = np.full((1, 1, 4), 255, np.uint8)
    images = texture_array({0: unused_image}, size=2, slots=remap)
    assert images.shape == (3, 2, 2, 4)
    for slot, layer in remap.items():
        np.testing.assert_array_equal(images[layer], np.broadcast_to(slot_palette()[slot], (2, 2, 4)))


def test_texture_array_without_map_is_compact():
    images = texture_array({63: np.zeros((1, 1, 4), np.uint8)}, size=2)
    assert images.shape == (1, 2, 2, 4)
    assert texture_array({}, size=2).shape == (1, 2, 2, 4)


def test_cleanup_handler_with_deleted_wrappers(monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("OpenGL")
    from types import SimpleNamespace
    from tededit.ui import terrain3d

    class Deleted:
        def isValid(self):
            raise RuntimeError("Internal C++ object already deleted")

        makeCurrent = doneCurrent = destroy = isValid

    def unexpected_release():
        pytest.fail("Deleted wrappers cannot be used for GL cleanup")

    owner = SimpleNamespace(_release_resources=unexpected_release)
    # Deleted wrappers must be rejected without accessing any Qt methods.
    monkeypatch.setattr(terrain3d.shiboken6, "isValid", lambda obj: False)
    terrain3d.Terrain3DView._cleanup_context(owner, Deleted(), Deleted())
    # Simulate deletion between isValid and the method call.
    monkeypatch.setattr(terrain3d.shiboken6, "isValid", lambda obj: True)
    terrain3d.Terrain3DView._cleanup_context(owner, Deleted(), Deleted())
    terrain3d.Terrain3DView._cleanup_context(owner, SimpleNamespace(isValid=lambda: True), Deleted())


def test_widget_texture_array_rebuilds_for_high_slots(cpu_view):
    view, _ = cpu_view
    slots = np.array([[63, 40], [40, 63]], np.uint8)
    view.set_model(model(np.zeros((2, 2), np.float32), slots))
    assert view._mesh.slot_remap == {40: 0, 63: 1}
    assert view._textures.shape == (2, 256, 256, 4)
    rgba = np.array([[[1, 2, 3, 255]]], np.uint8)
    view.set_textures({40: rgba, 7: rgba})
    np.testing.assert_array_equal(view._textures[0, 0, 0], rgba[0, 0])
    np.testing.assert_array_equal(view._textures[1, 0, 0], slot_palette()[63])
    view.set_model(model(np.zeros((2, 2), np.float32), np.full((2, 2), 7, np.uint8)))
    assert view._mesh.slot_remap == {7: 0} and len(view._textures) == 1
    np.testing.assert_array_equal(view._textures[0, 0, 0], rgba[0, 0])


def test_close_disconnects_cleanup_signal(cpu_view, monkeypatch):
    from types import SimpleNamespace
    from tededit.ui import terrain3d
    view, _ = cpu_view
    calls = []
    callback = lambda: None
    context = SimpleNamespace(aboutToBeDestroyed=SimpleNamespace(disconnect=lambda fn: calls.append(fn)))
    surface = SimpleNamespace(destroy=lambda: calls.append("surface destroyed"))
    view._gl_context, view._cleanup_surface = context, surface
    view._context_destroyed_callback = callback
    monkeypatch.setattr(terrain3d.shiboken6, "isValid", lambda obj: True)
    monkeypatch.setattr(view, "cleanup", lambda: None)
    view.close()
    assert calls == [callback, "surface destroyed"]
    assert view._context_destroyed_callback is None and view._cleanup_surface is None


@pytest.fixture
def cpu_view():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    pytest.importorskip("PySide6", reason="PySide6 is unavailable")
    pytest.importorskip("OpenGL", reason="PyOpenGL is unavailable")
    from PySide6.QtWidgets import QApplication
    from tededit.ui.terrain3d import Terrain3DView
    from PySide6.QtCore import QCoreApplication, QEvent
    app = QApplication.instance() or QApplication([])
    view = Terrain3DView()
    view.resize(320, 240)
    view.set_model(model(np.array([[0, 0, 0], [0, 20, 0], [0, 0, 0]], np.float32),
                         np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]], np.uint8)))
    view.set_textures({0: np.array([[[255, 0, 0, 255]]], np.uint8),
                       1: np.array([[[0, 255, 0, 255]]], np.uint8)})
    try:
        yield view, app
    finally:
        view.close()
        view.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


@pytest.fixture
def gl_view(cpu_view):
    from PySide6.QtGui import QOpenGLContext
    view, app = cpu_view
    # Probe before invoking initializeGL so unsupported contexts skip cleanly.
    probe = QOpenGLContext()
    probe.setFormat(view.format())
    if not probe.create():
        pytest.skip("Qt offscreen platform cannot create an OpenGL context")
    fmt = probe.format()
    if probe.isOpenGLES() or (fmt.majorVersion(), fmt.minorVersion()) < (3, 3):
        pytest.skip("Offscreen context does not support desktop OpenGL 3.3")
    view.show()
    app.processEvents()
    if view.context() is None or not view.context().isValid():
        pytest.skip("Qt offscreen platform cannot create a QOpenGLWidget context")
    return view, app


def framebuffer(view):
    from PySide6.QtGui import QImage
    image = view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
    assert not image.isNull(), "A valid GL context must produce a framebuffer"
    data = np.frombuffer(image.constBits(), np.uint8, count=image.sizeInBytes())
    return data.reshape(image.height(), image.bytesPerLine())[:, :image.width() * 4].reshape(image.height(), image.width(), 4).copy()


def test_offscreen_render_overlay_model_change_and_cleanup(gl_view, monkeypatch):
    from OpenGL import GL
    view, app = gl_view
    before = framebuffer(view)
    # More than background/one flat colour: slot blending must produce variation.
    assert len(np.unique(before[..., :3].reshape(-1, 3), axis=0)) > 10
    old_vbo, old_ebo, old_corners = view._vbo, view._ebo, view._corners_tex
    # A normal repaint must keep the uploaded geometry.
    framebuffer(view)
    assert (view._vbo, view._ebo, view._corners_tex) == (old_vbo, old_ebo, old_corners)
    overlay = np.full((3, 3, 4), [255, 0, 255, 255], np.uint8)
    view.set_overlay(overlay, opacity=1)
    after = framebuffer(view)
    assert np.any(before != after)
    view.set_overlay(None)
    view.set_show_objects(False)
    deleted = []
    original_delete = view._delete_mesh

    def check_mesh_deletion():
        original_delete()
        # Check before the driver can reuse these names for the next mesh.
        assert not GL.glIsBuffer(old_vbo) and not GL.glIsBuffer(old_ebo)
        assert not GL.glIsTexture(old_corners)
        deleted.append(True)

    monkeypatch.setattr(view, "_delete_mesh", check_mesh_deletion)
    view.set_model(model(objects=(ObjectInfo(1, 1, (-10, 20, 900), (0, 0, 0), False),)))
    flat = framebuffer(view)
    assert np.any(flat[..., :3] != flat[0, 0, :3])
    assert deleted
    monkeypatch.setattr(view, "_delete_mesh", original_delete)
    view.makeCurrent()
    try:
        handles = (view._vbo, view._ebo, view._terrain_tex, view._program)
    finally:
        view.doneCurrent()
    view.cleanup()
    view.makeCurrent()
    try:
        assert not GL.glIsBuffer(handles[0]) and not GL.glIsBuffer(handles[1])
        assert not GL.glIsTexture(handles[2]) and not GL.glIsProgram(handles[3])
    finally:
        view.doneCurrent()
    app.processEvents()


def test_camera_controls_and_overlay_validation(cpu_view, monkeypatch):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    view, _ = cpu_view
    # This CPU-only widget stays hidden to avoid initializing OpenGL.
    monkeypatch.setattr(view, "hasFocus", lambda: True)
    with pytest.raises(ValueError, match="match"):
        view.set_overlay(np.zeros((2, 2, 4), np.uint8))
    with pytest.raises(ValueError, match="opacity"):
        view.set_overlay(None, opacity=2)
    initial_distance, initial_yaw = view.camera.distance, view.camera.yaw_deg
    point = QPoint(100, 100)
    QTest.mousePress(view, Qt.MouseButton.MiddleButton, pos=point)
    event = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(120, 110), QPointF(120, 110),
                        Qt.MouseButton.NoButton, Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(view, event)
    QTest.mouseRelease(view, Qt.MouseButton.MiddleButton, pos=QPoint(120, 110))
    assert view.camera.yaw_deg != initial_yaw
    for button, modifiers in [(Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier),
                               (Qt.MouseButton.RightButton, Qt.KeyboardModifier.ShiftModifier)]:
        target = view.camera.target.copy()
        QTest.mousePress(view, button, modifiers, point)
        move = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(130, 120), QPointF(130, 120),
                           Qt.MouseButton.NoButton, button, modifiers)
        QApplication.sendEvent(view, move)
        QTest.mouseRelease(view, button, modifiers, QPoint(130, 120))
        assert np.any(target != view.camera.target)
    wheel = QWheelEvent(QPointF(point), QPointF(point), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(view, wheel)
    assert view.camera.distance < initial_distance
    before_r = view.camera.yaw_deg, view.camera.distance
    QTest.keyClick(view, Qt.Key.Key_R)
    assert (view.camera.yaw_deg, view.camera.distance) == before_r
    view.reset_camera()
    assert view.camera.yaw_deg == initial_yaw and view.camera.distance == initial_distance


def test_camera_frames_whole_map_in_portrait_and_landscape(cpu_view):
    view, _ = cpu_view
    for width, height in ((600, 200), (200, 600)):
        view.resize(width, height)
        view.reset_camera()
        lo, hi = view._mesh.bounds
        corners = np.array([[x, y, z, 1] for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float32)
        clip = (view._mvp().T @ corners.T).T
        ndc = clip[:, :3] / clip[:, 3:4]
        assert np.all(np.abs(ndc) < 1)


def test_gl_lobby_preview_orientation_bounds_and_no_objects(cpu_view):
    from dataclasses import replace
    from tededit.ui.terrain3d import render_gl_preview
    _, app = cpu_view
    slots = np.zeros((8, 8), np.uint8)
    slots[4:] = 40
    snapshot = model(np.zeros((8, 8), np.float32), slots, np.full((8, 8), 255, np.uint8))
    textures = {0: np.array([[[0, 0, 255, 255]]], np.uint8),
                40: np.array([[[255, 0, 0, 255]]], np.uint8)}
    before = render_gl_preview(snapshot, textures, 64)
    if before is None:
        pytest.skip("No desktop OpenGL 3.3 context for offscreen lobby preview")
    assert before.shape == (64, 64, 4) and before.dtype == np.uint8
    assert np.all(before[0, :, 0] > 250) and np.all(before[-1, :, 2] > 250)
    with_object = replace(snapshot, objects=(ObjectInfo(1, 1, (100000, -100000, 0),
                                                       (0, 0, 90), True),))
    after = render_gl_preview(with_object, textures, 64)
    np.testing.assert_array_equal(before, after)


def test_feature_validation_rect_copy_and_clear(cpu_view):
    view, _ = cpu_view
    rgba = np.full((3, 5, 4), 255, np.uint8)
    view.set_features(rgba, (40., -20.), 2., opacity=.4)
    assert view._features_rect == (2., -1., .5, .3)
    assert view._features_opacity == .4 and view._features_dirty
    rgba[:] = 0
    assert np.all(view._features == 255)
    for bad in (np.zeros((0, 1, 4), np.uint8), np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 4))):
        with pytest.raises(ValueError, match="raster"):
            view.set_features(bad, (0, 0), 2)
    for origin, step in (((0,), 1), ((np.nan, 0), 1), ((0, 0), 0), ((0, 0), np.inf), ((0, 0), None)):
        with pytest.raises(ValueError, match="origin"):
            view.set_features(rgba, origin, step)
    for opacity in (-1, 2, np.nan):
        with pytest.raises(ValueError, match="opacity"):
            view.set_features(None, opacity=opacity)
    view.set_features(None)
    assert view._features is None and view._features_dirty
    view.set_features(rgba, (0, 0), 2)
    view.set_model(view._model)
    assert view._features is None


def test_feature_blend_texture_upload_and_cleanup(cpu_view, monkeypatch):
    from tededit.ui import terrain3d
    view, _ = cpu_view
    over = np.zeros((2, 5, 4), np.uint8)
    multiply = np.full((2, 5, 3), 128, np.uint8)
    additive = np.full((2, 5, 3), 32, np.uint8)
    view.set_features(over, (0, 0), 2, multiply=multiply, additive=additive)
    multiply[:] = 0
    additive[:] = 0
    assert np.all(view._features_multiply == 128)
    assert np.all(view._features_additive == 32)
    for bad in (np.zeros((2, 4, 3), np.uint8), np.zeros((2, 5, 4), np.uint8),
                np.zeros((2, 5, 3), np.float32)):
        with pytest.raises(ValueError, match="blend layers"):
            view.set_features(over, (0, 0), 2, multiply=bad)
        with pytest.raises(ValueError, match="blend layers"):
            view.set_features(over, (0, 0), 2, additive=bad)
    gl = terrain3d.GL
    uploads, deleted, units, alignment = [], [], [], []
    handles = iter(range(101, 107))
    monkeypatch.setattr(gl, "glGenTextures", lambda n: next(handles))
    monkeypatch.setattr(gl, "glActiveTexture", units.append)
    monkeypatch.setattr(gl, "glBindTexture", lambda *args: None)
    monkeypatch.setattr(gl, "glTexParameteri", lambda *args: None)
    monkeypatch.setattr(gl, "glPixelStorei", lambda param, value: alignment.append(value))
    monkeypatch.setattr(gl, "glTexImage2D", lambda *args: uploads.append(args))
    monkeypatch.setattr(gl, "glDeleteTextures", lambda names: deleted.extend(names))
    view._upload_features()
    assert units == [gl.GL_TEXTURE3, gl.GL_TEXTURE4, gl.GL_TEXTURE5]
    assert alignment == [1, 4, 1, 4, 1, 4]
    assert [args[2] for args in uploads] == [gl.GL_RGBA8, gl.GL_RGB8, gl.GL_RGB8]
    np.testing.assert_array_equal(uploads[1][-1], np.full((2, 5, 3), 128, np.uint8))
    np.testing.assert_array_equal(uploads[2][-1], np.full((2, 5, 3), 32, np.uint8))
    view.set_features(None)
    view._upload_features()
    assert deleted == [101, 102, 103]
    assert np.all(uploads[-2][-1] == 255) and not uploads[-1][-1].any()
    view._release_resources()
    assert deleted == [101, 102, 103, 104, 105, 106]
    assert view._features_multiply_tex == view._features_additive_tex == 0


def test_feature_shader_blend_order_and_gating():
    from tededit.ui.terrain3d import _FRAGMENT
    assert "if (has_features && !flat_plane)" in _FRAGMENT
    multiply = _FRAGMENT.index("base.rgb *= mix(vec3(1.0), texture(features_multiply")
    additive = _FRAGMENT.index("base.rgb += texture(features_additive")
    over = _FRAGMENT.index("base.rgb = mix(base.rgb, drape.rgb, drape.a * features_opacity)")
    assert multiply < additive < over


def test_fog_parameters_without_gl():
    from dataclasses import replace
    pytest.importorskip("PySide6")
    pytest.importorskip("OpenGL")
    from tededit.cinematic_eval import CinematicSample, FogSample
    from tededit.ui.terrain3d import fog_parameters
    fog = FogSample(1234., 5678., (-.1, .25, 2.))
    sample = CinematicSample((20., 40., 60.), (0., 0., 0.), 55., 0., fog)
    assert fog_parameters(sample) == (1234., 5678., (0., .25, 1.))
    assert fog.colour == (-.1, .25, 2.)
    assert fog_parameters(None) is None
    assert fog_parameters(replace(sample, camera=None)) is None
    assert fog_parameters(replace(sample, target=None)) is None
    assert fog_parameters(replace(sample, fog=None)) is None
    for near, far in ((2, 1), (1, 1), (np.nan, 2), (1, np.inf), (None, 2)):
        assert fog_parameters(replace(sample, fog=FogSample(near, far, fog.colour))) is None
    for colour in (None, (1, 2), (0, np.nan, 0), "bad"):
        assert fog_parameters(replace(sample, fog=FogSample(1., 100., colour)))[2] == (1., 1., 1.)
    assert fog_parameters(replace(sample, camera=(np.inf, 0, 0))) is None


def test_features_and_cinematic_fog_render_and_cleanup(gl_view):
    from OpenGL import GL
    from tededit.cinematic_eval import CinematicSample, FogSample
    view, _ = gl_view
    before = framebuffer(view)
    view.set_features(np.full((20, 20, 4), [255, 0, 255, 255], np.uint8), (0., 0.), 2.)
    draped = framebuffer(view)
    assert np.any(before != draped)
    view.set_features(None)
    np.testing.assert_array_equal(framebuffer(view), before)
    # Keep the orbit projection identical, so the only changed pixels are fog.
    direction, _, _ = view._camera_basis()
    eye = tuple(view.camera.target + view.camera.distance * direction)
    fog = FogSample(0., 1., (1., 1., 1.))
    import math
    vertical = math.degrees(2*math.atan(math.tan(math.radians(view.camera.fov_deg)/2)/(view.width()/view.height())))
    view.set_cinematic_camera(CinematicSample(eye, tuple(view.camera.target), vertical, 0., fog))
    fogged = framebuffer(view)
    assert np.any(fogged != before)
    assert np.any(np.all(fogged[..., :3] == 255, axis=-1))
    view.set_cinematic_camera(None)
    np.testing.assert_array_equal(framebuffer(view), before)
    view.set_features(np.full((2, 2, 4), 255, np.uint8), (0., 0.), 20.)
    framebuffer(view)
    handles = (view._features_tex, view._features_multiply_tex, view._features_additive_tex)
    view.cleanup()
    view.makeCurrent()
    try:
        assert all(not GL.glIsTexture(handle) for handle in handles)
    finally:
        view.doneCurrent()


def preview_track(**properties):
    from tededit.features import TrackInfo
    return TrackInfo("track.tga", ((10., 0., 99.), (10., 40., -99.)),
                     (10., 10.), tuple(properties.items()))


@pytest.mark.parametrize("scroll,seconds,expected", [
    ((.25, .5), 3., (.75, .5)), ((-.25, -.5), 3., (.25, .5)),
    ((-1., 2.), 1., (0., 0.)), ((.5, -.5), 0., (0., 0.)),
    ((.25, -.125), 1000003., (.75, .625)),
])
def test_track_scroll_fraction_without_gl(scroll, seconds, expected):
    from tededit.ui.terrain3d import track_scroll_offset
    assert track_scroll_offset(*scroll, seconds) == pytest.approx(expected)


def test_draped_track_height_scale_and_shared_attributes():
    from tededit.feature_preview import track_mesh
    from tededit.ui.terrain3d import draped_track_vertices
    heights = np.array([[0, 20, 40], [20, 60, 80], [40, 80, 120]], np.float32)
    ribbon = track_mesh(preview_track(spacing=10, u_stretch=20, opacity=.4))
    vertices = draped_track_vertices(heights, ribbon)
    assert vertices.dtype == np.float32 and vertices.flags.c_contiguous
    np.testing.assert_allclose(vertices[:, :2], ribbon.xy)
    np.testing.assert_allclose(vertices[:, 2],
        [sample_height(heights, x, y)+.05 for x, y in ribbon.xy], atol=1e-5)
    np.testing.assert_allclose(vertices[:, 3:5], ribbon.uv)
    np.testing.assert_allclose(vertices[:, 5], ribbon.alpha)


def test_track_animation_decision_and_timer_without_gl(cpu_view, monkeypatch):
    from tededit.ui.terrain3d import track_animation_needed
    view, _ = cpu_view
    moving = preview_track(u_scroll=-.25)
    static = preview_track()
    assert not track_animation_needed((static,), True)
    assert not track_animation_needed((), True)
    assert track_animation_needed((static, moving), True)
    for visible, layer, opacity in ((False, True, 1), (True, False, 1), (True, True, 0)):
        assert not track_animation_needed((moving,), visible, layer, opacity)
    monkeypatch.setattr(view, "isVisible", lambda: True)
    image = np.full((2, 2, 4), 255, np.uint8)
    view.set_tracks((moving,), {"track.tga": image}, True, .4)
    assert view._track_timer.isActive() and view._track_timer.interval() == 33
    updates = []
    monkeypatch.setattr(view, "update", lambda: updates.append(True))
    view._animate_tracks()
    assert updates == [True]
    view.set_tracks((moving,), {"track.tga": image}, False, .4)
    assert not view._track_timer.isActive()
    view.set_tracks((moving,), {"track.tga": image}, True, 0)
    assert not view._track_timer.isActive()
    monkeypatch.setattr(view, "isVisible", lambda: False)
    view.set_tracks((moving,), {"track.tga": image})
    updates.clear()
    view._animate_tracks()
    assert not updates and not view._track_timer.isActive()
    monkeypatch.setattr(view, "isVisible", lambda: True)
    view.set_tracks((static,), {"track.tga": image})
    assert not view._track_timer.isActive()
    view.set_tracks((moving,), {})
    assert not view._tracks and not view._track_timer.isActive()
    view.set_tracks((preview_track(u_scroll=1, opacity=0),), {"track.tga": image})
    assert not view._tracks and not view._track_timer.isActive()
    view.set_tracks((moving,), {"track.tga": image})
    view.set_model(view._model)
    assert not view._tracks and not view._track_timer.isActive()


def test_track_upload_draw_order_scroll_and_cleanup_without_gl(cpu_view, monkeypatch):
    from types import SimpleNamespace
    from tededit.ui import terrain3d
    view, _ = cpu_view
    gl = terrain3d.GL
    first = preview_track(u_scroll=-.25, clamp_u=True)
    second = preview_track(v_scroll=.5, clamp_v=True)
    image = np.full((2, 3, 4), 255, np.uint8)
    view.set_tracks((first, second), {"track.tga": image}, True, .3)
    names = iter(range(100, 200))
    uploads, parameters, deleted, depths, draws, uniforms, blends, enabled = [], [], [], [], [], [], [], []
    monkeypatch.setattr(gl, "glGenTextures", lambda n: next(names))
    monkeypatch.setattr(gl, "glGenVertexArrays", lambda n: next(names))
    monkeypatch.setattr(gl, "glGenBuffers", lambda n: [next(names) for _ in range(n)])
    for name in ("glActiveTexture", "glBindTexture", "glBindVertexArray", "glBindBuffer",
                 "glBufferData", "glEnableVertexAttribArray", "glVertexAttribPointer",
                 "glUseProgram", "glUniformMatrix4fv", "glUniform1i", "glUniform2i",
                 "glUniform3f", "glDisable", "glPolygonOffset"):
        monkeypatch.setattr(gl, name, lambda *a: None)
    monkeypatch.setattr(gl, "glTexImage2D", lambda *a: uploads.append(a))
    monkeypatch.setattr(gl, "glTexParameteri", lambda *a: parameters.append(a))
    monkeypatch.setattr(gl, "glDeleteTextures", lambda handles: deleted.extend(handles))
    monkeypatch.setattr(gl, "glDeleteBuffers", lambda n, handles: deleted.extend(handles))
    monkeypatch.setattr(gl, "glDeleteVertexArrays", lambda n, handles: deleted.extend(handles))
    monkeypatch.setattr(gl, "glDeleteProgram", deleted.append)
    monkeypatch.setattr(gl, "glDepthMask", depths.append)
    monkeypatch.setattr(gl, "glEnable", enabled.append)
    monkeypatch.setattr(gl, "glBlendFuncSeparate", lambda *a: blends.append(a))
    monkeypatch.setattr(gl, "glGetUniformLocation", lambda program, name: name)
    monkeypatch.setattr(gl, "glUniform2f", lambda *a: uniforms.append(a))
    monkeypatch.setattr(gl, "glUniform1f", lambda *a: uniforms.append(a))
    monkeypatch.setattr(gl, "glDrawElements", lambda *a: draws.append(a))
    monkeypatch.setattr(view, "_compile", lambda *a: 300)
    monkeypatch.setattr(terrain3d, "monotonic", lambda: 100.)
    view._draw_tracks(np.eye(4, dtype=np.float32), None)
    assert len(draws) == 2 and depths == [False, True]
    assert blends == [(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA)]
    assert gl.GL_DEPTH_TEST in enabled and gl.GL_POLYGON_OFFSET_FILL in enabled
    assert [item.track for item in view._tracks] == [first, second]
    assert [item.started for item in view._tracks] == [100., 100.]
    assert ("family_opacity", .3) in uniforms
    assert [value for value in uniforms if value[0] == "scroll"] == [("scroll", 0., 0.)]*2
    assert uploads[0][2] == gl.GL_RGBA32F
    np.testing.assert_array_equal(uploads[0][-1], view._mesh.vertices[:, 3:7].reshape(3, 3, 4))
    assert [value[2] for value in parameters if value[1] == gl.GL_TEXTURE_WRAP_S] == [
        gl.GL_CLAMP_TO_EDGE, gl.GL_CLAMP_TO_EDGE, gl.GL_REPEAT]
    assert [value[2] for value in parameters if value[1] == gl.GL_TEXTURE_WRAP_T] == [
        gl.GL_CLAMP_TO_EDGE, gl.GL_REPEAT, gl.GL_CLAMP_TO_EDGE]
    monkeypatch.setattr(terrain3d, "monotonic", lambda: 103.)
    uniforms.clear()
    view._draw_tracks(np.eye(4, dtype=np.float32), None)
    assert [value for value in uniforms if value[0] == "scroll"] == [
        ("scroll", .25, 0.), ("scroll", 0., .5)]
    assert len(uploads) == 3  # Animation changes uniforms, never reuploads meshes/textures.
    view.set_tracks((first, second), {"track.tga": image}, False, .3)
    assert [item.started for item in view._tracks] == [100., 100.]
    handles = [view._surface_tex] + [handle for item in view._track_gl for handle in item.values()]
    monkeypatch.setattr(view, "context", lambda: SimpleNamespace(isValid=lambda: True))
    monkeypatch.setattr(view, "makeCurrent", lambda: None)
    monkeypatch.setattr(view, "doneCurrent", lambda: None)
    view.set_model(view._model)
    assert sorted(deleted) == sorted(handles)
    assert not view._track_gl and not view._surface_tex
    view._release_resources()
    assert 300 in deleted and not view._track_program


def test_track_shader_illumination_specular_alpha_and_fog():
    from tededit.ui.terrain3d import _TRACK_FRAGMENT, _TRACK_VERTEX
    assert "track_uv + scroll" in _TRACK_FRAGMENT
    assert "vec3(gl_Position.x, gl_Position.y, gl_Position.w)" in _TRACK_VERTEX
    assert "has_light ? terrain_surface.w : max(dot(N, L), 0.0)" in _TRACK_FRAGMENT
    assert "terrain_surface_at(grid)" in _TRACK_FRAGMENT
    assert "if (t.x+t.y <= 1.0) return bl*(1.0-t.x-t.y)+br*t.x+tl*t.y" in _TRACK_FRAGMENT
    assert "return tr*(t.x+t.y-1.0)+br*(1.0-t.y)+tl*(1.0-t.x)" in _TRACK_FRAGMENT
    assert "normalize(vec3(-0.4,-0.6,1.0))" in _TRACK_FRAGMENT
    assert "rgb += 0.15 * pow(max(dot(N, H), 0.0), 32.0)" in _TRACK_FRAGMENT
    assert "texel.a * vertex_alpha * family_opacity" in _TRACK_FRAGMENT
    assert "rgb = mix(rgb, fog_colour, factor)" in _TRACK_FRAGMENT


def _gl_noop(*args, **kwargs):
    return 0


class _NullGL:
    """Every gl* call does nothing and every GL_* constant is 0."""
    def __getattr__(self, name):
        return _gl_noop if name.startswith("gl") else 0


def test_offscreen_preview_draw_has_the_widget_counters(monkeypatch):
    """The lobby/CLI preview shares the widget's _draw_gl, which counts draw
    calls: the offscreen renderer must carry that counter, or every GL
    preview raises and falls back to software (found by the M6 CLI native)."""
    from tededit.ui import terrain3d
    monkeypatch.setattr(terrain3d, "GL", _NullGL())
    slots = np.zeros((8, 8), np.uint8)
    snapshot = model(np.zeros((8, 8), np.float32), slots, np.full((8, 8), 255, np.uint8))
    renderer = terrain3d._OffscreenTerrain(snapshot, {0: np.array([[[0, 0, 255, 255]]], np.uint8)})
    renderer._compile = _gl_noop
    for name in ("_upload_mesh", "_upload_textures", "_upload_overlay", "_upload_features"):
        setattr(renderer, name, _gl_noop)
    renderer._mesh_dirty = renderer._textures_dirty = renderer._overlay_dirty = renderer._features_dirty = False
    renderer._draw_gl(np.eye(4, dtype=np.float32), preview=True)
    assert renderer._draw_calls == 1
