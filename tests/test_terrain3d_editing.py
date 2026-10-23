"""OpenGL CPU adapter contract; GPU qualification runs on a real display."""
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPointF

from editing_helpers import app, flat_map, hub, make_editable_map, fx, event_pixel, settings_map  # noqa: F401
from tededit.d3d.camera import EditorCamera
from tededit.d3d.overlays import view_ray
from tededit.ui.terrain3d import Terrain3DView
from test_terrain_view_camera import (test_camera_aliases_frame_reset_and_notifications,
    test_both_adapters_cinematic_effective_camera_and_restore, test_fallback_reset_notifies_once,
    test_fog_only_sample_requests_frame_without_camera_signals,
    test_hover_geometry_cached_until_heightfield_refresh)


@pytest.fixture
def adapter(app, hub, flat_map):
    view = Terrain3DView()
    view.resize(800, 600)
    view.set_model(flat_map.to_model()); view.set_document(flat_map)
    view.input.bind_controllers(hub); hub.camera.attach_surface(view)
    view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    yield view
    hub.camera.attach_surface(None)
    view.cleanup(); view.deleteLater(); app.processEvents()


@pytest.mark.parametrize("size", [(800, 600), (1200, 600)])
def test_gl_unproject_and_picking_match_d3d(adapter, flat_map, size):
    from tededit.d3d.overlays import pick_terrain
    view = adapter; view.resize(*size)
    width, height = size
    for pos in ((width/2, height/2), (width*.4, height*.4), (width*.6, height*.4),
                (width*.4, height*.6), (width*.6, height*.6)):
        ray = view.unproject(QPointF(*pos))
        expected = view_ray(view.camera, width, height, *pos)
        assert np.asarray(ray) == pytest.approx(np.asarray(expected), abs=1e-4)
        point = pick_terrain(flat_map.to_model().heights, *expected)
        assert view.pick_terrain(QPointF(*pos)) == pytest.approx(np.asarray(point[:2])/20, abs=1e-4)


def test_gl_document_refresh_preserves_pose_and_track_selection(adapter, flat_map):
    view = adapter
    pose = replace(view.camera, yaw_deg=63, distance=777)
    view.camera = pose
    view.set_model(flat_map.to_model()); view.set_document(flat_map)
    assert view.camera.distance == 777 and view.camera.yaw_deg == 63
    view.set_track_selection(2, 4)
    assert view._track_selection == (2, 4)
    assert not view.pick_track(QPointF(400, 300))


def test_gl_pick_track_nearest_point(adapter, tmp_path, settings_map):
    from test_features import build_feature_map
    doc, _ = build_feature_map(settings_map)
    view = adapter
    view.set_model(doc.to_model()); view.set_document(doc)
    picked = []
    view.feature_picked.connect(lambda *args: picked.append(args))
    x, y = doc.tracks[0].points[1][:2]
    view.camera = EditorCamera((x, y, 0), 80, 0, 900)
    target = view.project(np.array([(x, y, view.ground_height_at(x, y))]))[0]
    assert view.pick_track(QPointF(target[0] + 8, target[1]))          # within 12 px
    assert picked == [("tracks", 0, 1)]
    assert not view.pick_track(QPointF(target[0] + 40, target[1] + 40))
    assert picked == [("tracks", 0, 1)]


def test_gl_feature_edit_keeps_the_texture_array(adapter, flat_map, monkeypatch):
    # An edit that keeps the layer slots (a feature or object edit) reuses the
    # resized texture array instead of resizing every slot again.
    from tededit.ui import terrain3d
    view = adapter
    calls = []
    original = terrain3d.texture_array
    monkeypatch.setattr(terrain3d, "texture_array", lambda *a, **k: calls.append(1) or original(*a, **k))
    view.set_model(flat_map.to_model())
    view.set_model(flat_map.to_model())
    assert len(calls) <= 1 and view._textures is not None
    view.set_textures({0: np.zeros((4, 4, 4), np.uint8)})
    count = len(calls)
    view.set_model(flat_map.to_model())
    assert len(calls) == count


def test_gl_capabilities_match_delivered(adapter, monkeypatch):
    from types import SimpleNamespace
    from tededit.ui.recovery import DELIVERED_EDITING
    view = adapter
    monkeypatch.setattr(view, "context", lambda: SimpleNamespace(isValid=lambda: True))
    assert view.editing_capabilities() >= DELIVERED_EDITING


def test_gl_picks_visible_marker_of_elevated_object(adapter, tmp_path):
    doc = make_editable_map(tmp_path, np.full((33, 33), 2048, np.int16), objects=(
        fx.modern_object_record(11, 123, (320, 320, 900), (0, 0, 0)),))
    view = adapter
    view.set_model(doc.to_model()); view.set_document(doc)
    view.camera = EditorCamera((320, 320, 900), 40, 0, 900)
    picked = []
    view.objects_picked.connect(lambda ids, additive: picked.append((ids, additive)))
    midpoint = view._markers[:, :3].mean(axis=0)
    assert midpoint == pytest.approx((320, 320, 911))
    assert doc.objects[0].position[2] == 900
    view.pick_object(QPointF(event_pixel(view, midpoint)), False)
    view.pick_object(QPointF(event_pixel(view, midpoint)), True)
    assert picked == [([11], False), ([11], True)]
    view.set_show_objects(False)
    view.pick_object(QPointF(event_pixel(view, midpoint)), False)
    assert len(picked) == 2


def test_gl_outline_uploads_reference_arrays(adapter, monkeypatch):
    from tededit.brushes import Brush
    from tededit.brush_outline import brush_outline
    from tededit.ui.terrain3d import GL
    view = adapter
    view.set_brush(Brush(radius=100, shape="square")); view.set_hover((16, 16))
    reference = brush_outline(view._model.heights, (320, 320), view._brush)
    uploads = []
    for name in ("glBindVertexArray", "glBindBuffer", "glUseProgram", "glUniformMatrix4fv", "glDrawArrays"):
        monkeypatch.setattr(GL, name, lambda *args: None)
    monkeypatch.setattr(GL, "glGenVertexArrays", lambda n: 1)
    monkeypatch.setattr(GL, "glGenBuffers", lambda n: 2)
    monkeypatch.setattr(GL, "glGetUniformLocation", lambda *args: 0)
    monkeypatch.setattr(GL, "glBufferData", lambda target, size, data, usage: uploads.append(data.copy()))
    monkeypatch.setattr(view, "_attributes", lambda sizes: None)
    calls = view._draw_calls
    view._draw_brush(view._mvp())
    assert view._draw_calls == calls + 1          # the D11 readout counts this path's glDraw* calls
    expected = np.concatenate([np.stack((p[:-1], p[1:]), axis=1).reshape(-1, 3) for p in reference])
    assert uploads[0][:, :3] == pytest.approx(expected)
    view._brush_vao = view._brush_vbo = 0


class HeightStrokeRefresh:
    """Drive the real GL CPU refresh at each real document notification."""
    def __init__(self, view):
        self.view = view

    def changed(self, doc):
        self.view.set_model(doc.to_model())


@pytest.mark.parametrize("offset", [0., 17.])
@pytest.mark.parametrize("x", [320., 327.])
def test_gl_markers_follow_active_height_stroke(adapter, hub, tmp_path, monkeypatch, offset, x):
    from tededit.terrain import sample_height
    doc = make_editable_map(tmp_path, np.zeros((33, 33), np.int16), objects=(
        fx.modern_object_record(11, 123, (x, 320, offset), (0, 0, 0)),
        fx.modern_object_record(12, 123, (40, 40, 31), (0, 0, 0))))
    hub.session.set_document("map", doc); hub.configure_tools(doc, ())
    view = adapter; view.set_model(doc.to_model()); view.set_document(doc)
    refresh = HeightStrokeRefresh(view); doc.callbacks.append(refresh.changed)
    hub.session_controller.set("tool", "Raise")
    for name, value in (("radius", 50.), ("strength", 25.), ("falloff", "constant"), ("build_up", True)):
        hub.height.set(name, value)
    before = doc.preview_bytes
    unchanged = view._markers[2:].copy()
    markers = view._markers
    with monkeypatch.context() as held:
        def forbidden(*args, **kwargs):
            raise AssertionError("height motion rebuilt all object markers")
        held.setattr(view, "_refresh_markers", forbidden)
        assert hub.strokes.begin(16, 16)
        for expected in (25., 50., 75., 100.):
            assert hub.strokes.active and doc.history.stroke is not None
            assert sample_height(view._model.heights, x, 320) == pytest.approx(expected)
            assert view._markers[0, 2] - 1 == pytest.approx(expected + offset)
            assert view._markers[1, 2] - 21 == pytest.approx(expected + offset)
            assert view._markers is markers
            np.testing.assert_array_equal(view._markers[2:], unchanged)
            assert doc.object(11).position[2] == offset
            assert not doc.history.labels
            if expected != 100.: assert hub.strokes.hold(100.) == 1
    preview_z = float(view._markers[0, 2] - 1)
    assert hub.end_stroke()
    assert doc.history.labels == ("Raise",)
    assert preview_z == doc.object(11).position[2] == pytest.approx(100. + offset)
    assert view._markers[0, 2] - 1 == doc.object(11).position[2]
    assert doc.undo() and doc.preview_bytes == before
    assert view._markers[0, 2] - 1 == doc.object(11).position[2] == offset
    np.testing.assert_array_equal(view._markers[2:], unchanged)


def test_gl_height_marker_preview_restored_after_cancel(adapter, hub, tmp_path):
    doc = make_editable_map(tmp_path, np.zeros((33, 33), np.int16), objects=(
        fx.modern_object_record(11, 123, (320, 320, 17), (0, 0, 0)),))
    hub.session.set_document("map", doc); hub.configure_tools(doc, ())
    view = adapter; view.set_model(doc.to_model()); view.set_document(doc)
    refresh = HeightStrokeRefresh(view); doc.callbacks.append(refresh.changed)
    hub.session_controller.set("tool", "Raise")
    hub.height.set("strength", 100.)
    before = view._markers.copy(), doc.preview_bytes
    assert hub.strokes.begin(16, 16)
    assert view._markers[0, 2] == 118.
    # A visibility refresh between stamps must retain the held preview.
    view.set_hidden_objects(frozenset())
    assert view._markers[0, 2] == 118.
    # Mirrors cancellation after a refused later stamp, before engine cleanup.
    hub.pending_window = None; hub.strokes.bounds = None
    doc.history.cancel_stroke(); hub.end_stroke()
    np.testing.assert_array_equal(view._markers, before[0])
    assert doc.preview_bytes == before[1] and not doc.history.labels


class GLRecorder:
    """Stands in for PyOpenGL: records every call in order, keeps the real
    enum values and returns ids for the Gen calls."""
    def __init__(self):
        from OpenGL import GL as real
        self._real, self.calls = real, []

    def __getattr__(self, name):
        if name.startswith("GL_"):
            return getattr(self._real, name)
        def call(*args):
            self.calls.append((name, args))
            if name == "glGenBuffers":
                return (7, 8) if args[0] == 2 else 7
            if name == "glGetUniformLocation":
                return args[1]
            return 5
        return call


def shape_preview_overlays(heights):
    from tededit import shaping
    from tededit.ui.viewport_input import FeatureOverlays
    hs = 25 / 512
    spec = shaping.RampSpec((100.0, 320.0), (500.0, 320.0), 120.0, 40.0, "linear", 0.0, 40.0)
    window = shaping.ramp_window(spec, heights.shape)
    new, _ = shaping.blend(np.zeros(window.weight.shape, np.int16), window, hs)
    surface = shaping.predicted_surface(window, new, hs)
    return FeatureOverlays(shape=shaping.ShapeOverlay(outline=shaping.ramp_outline(spec), surface=surface))


def recorded_frame(view, monkeypatch, *, capture):
    from tededit.ui import terrain3d
    recorder = GLRecorder()
    monkeypatch.setattr(terrain3d, "GL", recorder)
    monkeypatch.setattr(view, "_attributes", lambda sizes: None)
    view._program = view._marker_program = 3
    view._draw_gl(view._mvp(), capture=capture)
    view._program = view._marker_program = 0
    view._shape_vao = view._shape_vbo = view._shape_ebo = 0
    view._zone_vao = view._zone_vbo = view._zone_ebo = 0
    view._brush_vao = view._brush_vbo = 0
    return recorder.calls


def test_gl_shape_surface_draws_as_an_xray_at_lower_alpha(adapter, monkeypatch):
    from OpenGL import GL as real
    from tededit.d3d import overlays as ov
    view = adapter
    view.set_feature_overlays(shape_preview_overlays(view._model.heights))
    calls = recorded_frame(view, monkeypatch, capture=False)
    draws = [i for i, (name, args) in enumerate(calls) if name == "glDrawElements"
             and args[1] == shape_index_count(view)]
    assert len(draws) == 1
    [draw] = draws
    depth = [name for name, args in calls[:draw] if name in ("glEnable", "glDisable") and args[0] == real.GL_DEPTH_TEST]
    assert depth[-1] == "glDisable"                       # x-ray: the surface is never hidden by the terrain
    opacity = [args[1] for name, args in calls[:draw] if name == "glUniform1f" and args[0] == "opacity"]
    assert opacity[-1] == pytest.approx(ov.SHAPE_SURFACE_ALPHA) and ov.SHAPE_SURFACE_ALPHA < 0.35
    after = [name for name, args in calls[draw:] if name in ("glEnable", "glDisable") and args[0] == real.GL_DEPTH_TEST]
    assert after[0] == "glEnable"                         # later draws are depth-tested again


def shape_index_count(view):
    from tededit.d3d.overlays import shape_surface_mesh
    from tededit.ui.terrain3d import gl_quad_indices
    return len(gl_quad_indices(shape_surface_mesh(view._feature_overlays.shape.surface)[1]))


def test_gl_capture_submits_no_shape_preview(adapter, monkeypatch):
    view = adapter
    view.set_feature_overlays(shape_preview_overlays(view._model.heights))
    count = shape_index_count(view)
    calls = recorded_frame(view, monkeypatch, capture=False)
    assert any(name == "glDrawElements" and args[1] == count for name, args in calls)
    calls = recorded_frame(view, monkeypatch, capture=True)
    assert not any(name == "glDrawElements" and args[1] == count for name, args in calls)
    assert not any(name == "glDrawArrays" for name, _ in calls)    # nor the shape's outline lines
