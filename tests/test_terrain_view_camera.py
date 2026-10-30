"""CPU camera and gesture contracts exercised on the actual D3D adapter."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from editing_helpers import (app, flat_map, bumpy_map, hub, TerrainPickingD3DView, event_pixel)
from tededit.brushes import Brush
from tededit.brush_outline import brush_outline
from tededit.d3d.camera import EditorCamera, LookThroughCamera
from tededit import terrain_surface
from test_d3d_view_lifecycle import fake


@pytest.fixture
def adapter(app, fake, hub, flat_map):
    view = TerrainPickingD3DView()
    view.resize(800, 600)
    view.set_model(flat_map.to_model()); view.set_document(flat_map)
    view.input.bind_controllers(hub)
    hub.camera.attach_surface(view)
    view.stroke_started.connect(lambda x, y, mode: hub.strokes.begin(x, y, mode=mode))
    view.stroke_moved.connect(hub.strokes.move); view.stroke_finished.connect(hub.end_stroke)
    view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    view.show(); app.processEvents()
    yield view
    hub.camera.attach_surface(None)
    view.cleanup(); view.close(); view.deleteLater(); app.processEvents()


def test_d3d_real_pick_stroke_undo_and_navigation(adapter, hub, flat_map):
    view = adapter
    assert view.pick_terrain(QPointF(400, 300)) == pytest.approx((16, 16), abs=1)
    assert view.pick_terrain(QPointF(-2000, -2000)) is None
    hub.session_controller.set("tool", "Raise"); view.set_tool("Raise"); view.set_brush(hub.height.brush())
    before = flat_map.heights.copy()
    QTest.mouseClick(view, Qt.LeftButton, pos=event_pixel(view, (320, 320, 0)))
    assert np.any(flat_map.heights != before) and len(flat_map.history.labels) == 1
    flat_map.undo(); assert np.array_equal(flat_map.heights, before)
    before = view.camera
    QTest.mousePress(view, Qt.RightButton, pos=event_pixel(view, (320, 320, 0)))
    from test_viewport_input import mouse_move
    view.input.move(mouse_move(500, 300, Qt.RightButton))
    QTest.mouseRelease(view, Qt.RightButton)
    assert not np.array_equal(view.camera.target, before.target) and view.camera.yaw_deg == before.yaw_deg


def test_camera_aliases_frame_reset_and_notifications(adapter, hub):
    view = adapter
    view.camera = EditorCamera((100, 200, 30), 42, 63, 777)
    orbit = []; effective = []
    view.orbit_changed.connect(orbit.append); view.camera_changed.connect(effective.append)
    detached = view.camera; detached.target[0] = -999; detached.distance = 10
    target = view.target; target[0] = -999
    assert view.camera.target == pytest.approx((100, 200, 30)) and view.distance == 777
    assert not orbit and not effective
    for name, value in (("target", (101, 201, 31)), ("yaw", .7), ("pitch", .6), ("distance", 778)):
        setattr(view, name, value)
        assert len(orbit) == len(effective)
        count = len(orbit); setattr(view, name, value)
        assert len(orbit) == count
    assert len(orbit) == 4
    view.frame_bounds(((0, 0, 0), (640, 640, 200)))
    assert view.camera.target == pytest.approx((320, 320, 100))
    assert view.distance == pytest.approx(np.linalg.norm((640, 640, 200))/2/math.sin(math.radians(55)/2)*1.2)
    assert len(orbit) == 5


def test_fallback_reset_notifies_once(adapter):
    from tededit.camera_math import same_pose
    view = adapter
    view.camera = EditorCamera((100, 200, 30), 42, 63, 777)
    orbit = []; effective = []
    view.orbit_changed.connect(orbit.append); view.camera_changed.connect(effective.append)
    view.reset_camera()
    assert len(orbit) == len(effective) == 1
    view.set_model(view._model)
    assert len(orbit) == len(effective) == 1


def test_both_adapters_cinematic_effective_camera_and_restore(adapter, hub):
    view = adapter
    before = view.camera; before_matrices = view.camera_matrices()
    orbit = []; effective = []
    view.orbit_changed.connect(orbit.append); view.camera_changed.connect(effective.append)
    view.resize(200, 100)
    sample = SimpleNamespace(camera=(0, -10, 0), target=(0, 0, 0), fov=90, roll=0)
    view.set_cinematic_camera(sample)
    assert isinstance(view.effective_camera, LookThroughCamera)
    def project(point):
        _, matrix, projection = view.effective_camera.matrices(200, 100)
        clip = np.array((*point, 1.)) @ matrix @ projection
        return clip[:2]/clip[3]
    assert project((0, 0, 10)) == pytest.approx((0, 1), abs=1e-6)
    assert project((10, 0, 0)) == pytest.approx((.5, 0), abs=1e-6)
    sample = SimpleNamespace(**{**sample.__dict__, "roll": 90})
    view.set_cinematic_camera(sample); view.set_cinematic_camera(sample)
    assert project((10, 0, 0)) == pytest.approx((0, -1), abs=1e-6)
    assert len(effective) == 2 and not orbit
    assert not hub.camera.centre_on(100, 100)
    hub.camera.hold_game(True)
    assert view.camera.target == pytest.approx(before.target)
    view.set_cinematic_camera(None)
    assert len(effective) == 3 and not orbit
    assert view.camera.distance == before.distance
    assert hub.camera.current().distance == before.distance


def test_fog_only_sample_requests_frame_without_camera_signals(adapter, monkeypatch):
    from tededit.cinematic_eval import CinematicSample, FogSample
    view = adapter
    sample = CinematicSample((320, -200, 400), (320, 320, 0), 55, 0,
                             FogSample(10, 1000, (.1, .2, .3)))
    view.set_cinematic_camera(sample)
    frames = []; orbit = []; effective = []
    monkeypatch.setattr(view, "request_frame", lambda: frames.append(True))
    view.orbit_changed.connect(orbit.append); view.camera_changed.connect(effective.append)
    for fog in (FogSample(20, 1000, (.1, .2, .3)), FogSample(20, 1000, (.4, .5, .6)), None):
        sample = replace(sample, fog=fog)
        view.set_cinematic_camera(sample)
        count = len(frames)
        view.set_cinematic_camera(replace(sample))
        assert len(frames) == count
    assert len(frames) == 3 and not orbit and not effective


def test_hover_geometry_cached_until_heightfield_refresh(adapter, flat_map, monkeypatch):
    from tededit import terrain
    from tededit import brush_outline as outline_module
    from test_viewport_input import mouse_move
    view = adapter
    view.set_tool("Raise"); view.set_brush(Brush(radius=100, shape="square"))
    scans = []; outlines = []
    original_init = terrain.HeightfieldGeometry.__init__
    original_outline = outline_module.brush_outline
    def scan(self, heights):
        scans.append(heights)
        original_init(self, heights)
    def outline(*args):
        outlines.append(args)
        return original_outline(*args)
    monkeypatch.setattr(terrain.HeightfieldGeometry, "__init__", scan)
    monkeypatch.setattr(outline_module, "brush_outline", outline)
    view._heightfield_cache = None
    for _ in range(50):
        view.input.move(mouse_move(400, 300, Qt.NoButton))
    assert len(scans) == len(outlines) == 1
    first = view._outline
    assert view._heightfield_geometry().heights is view._model.heights
    assert view._heightfield_geometry().heights.dtype == np.float32
    # Distinct rays also reuse bounds; subcell motion still moves the outline.
    for x in range(401, 451):
        assert view.pick_terrain(QPointF(x, 300)) is not None
    assert len(scans) == len(outlines) == 1
    view.set_hover((16.1, 16))
    assert len(outlines) == 2 and view._outline is not first
    view.set_hover((16, 16))
    before_refresh = len(outlines)
    # Real edits and Undo supply fresh snapshots, invalidating both caches.
    flat_map.begin_stroke("Raise")
    from tededit.brushes import raise_height
    raise_height(flat_map, Brush(radius=100, strength=50), (320, 320))
    flat_map.end_stroke()
    view.set_model(flat_map.to_model())
    assert len(scans) == 2 and len(outlines) == before_refresh+1
    assert not np.array_equal(view._outline[0], first[0])
    for _ in range(50):
        view.input.move(mouse_move(400, 300, Qt.NoButton))
    assert len(scans) == 2
    flat_map.undo(); view.set_model(flat_map.to_model())
    assert len(scans) == 3
    view.set_hover((16, 16))
    # Back where it was, on the undone ground (point counts may differ: an
    # edge exactly on a vertex column has no diagonal crossings).
    again = view._outline[0]
    assert again[:, :2].min(axis=0) == pytest.approx(first[0][:, :2].min(axis=0), abs=1e-3)
    assert again[:, :2].max(axis=0) == pytest.approx(first[0][:, :2].max(axis=0), abs=1e-3)
    ground = terrain_surface.of(view).heights_at(view._model.heights, again[:, 0], again[:, 1])
    assert again[:, 2] == pytest.approx(ground + .1, abs=1e-3)
    before = len(outlines)
    view.set_brush(Brush(radius=120, shape="circle"))
    assert len(outlines) == before+1 and len(scans) == 3
    view.set_tool(None)
    before = len(outlines)
    for _ in range(50):
        view.input.move(mouse_move(400, 300, Qt.NoButton))
    assert len(outlines) == before and not view._outline


@pytest.mark.parametrize("shape", ["circle", "square"])
@pytest.mark.parametrize("falloff", ["constant", "linear", "smooth", "spherical"])
def test_outline_shape_support_and_uploads(shape, falloff):
    heights = np.arange(33*33, dtype=float).reshape(33, 33)/10
    brush = Brush(radius=100, shape=shape, falloff=falloff)
    lines = brush_outline(heights, (320, 320), brush)
    assert len(lines) == 1
    line = lines[0]; offsets = abs(line[:, :2]-320)
    radii = offsets.max(axis=1) if shape == "square" else np.linalg.norm(offsets, axis=1)
    # On the outline: the square's edges, or the circle's 128 chords (the
    # split points lie between the samples on the circle).
    inner = 100 if shape == "square" else 100 * np.cos(np.pi / 128)
    assert np.all(radii <= 100 + 1e-4) and np.all(radii >= inner - 1e-4)
    assert line[0] == pytest.approx(line[-1])
    assert line[:, 2] == pytest.approx(terrain_surface.D3D.heights_at(heights, line[:, 0], line[:, 1])+.1, abs=1e-4)
    for centre in ((0, 320), (640, 320), (320, 0), (320, 640)):
        for path in brush_outline(heights, centre, brush):
            assert np.all(path[:, :2] >= 0) and np.all(path[:, :2] <= 640)
            assert not np.array_equal(path[0], path[-1])


def test_d3d_outline_uploads_reference_arrays(adapter, monkeypatch):
    from test_d3d_overlays import overlay_scene, CAMERA
    from tededit.d3d.renderer import TOPOLOGY_LINES
    scene, renderer, _ = overlay_scene(monkeypatch, model=adapter._model)
    adapter._overlays = scene
    adapter.set_brush(Brush(radius=100, shape="square"))
    adapter.set_hover((16, 16))
    reference = brush_outline(adapter._model.heights, (320, 320), adapter._brush)
    scene.sync(CAMERA, 800, 600)
    draw, = scene.brush_draws
    vertices, fvf, indices = renderer.prim_meshes[draw[1]]
    expected = np.concatenate([np.stack((p[:-1], p[1:]), axis=1).reshape(-1, 3) for p in reference])
    assert vertices.dtype.names == ("position", "colour", "uv")
    assert vertices["position"] == pytest.approx(expected)
    assert draw[8] == TOPOLOGY_LINES and draw[3] == len(expected)//2
    adapter._overlays = None
