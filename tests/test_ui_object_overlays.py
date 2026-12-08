"""CPU geometry and draw-state acceptance for the M3 adapters."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from editing_helpers import app, object_map, fake_provider, event_pixel
from test_ui_shells import make_window, fake_3d
from test_d3d_objects import assets_for, obj, make_scene, objects_model, camera
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.viewport_input import ObjectOverlays
from tededit.d3d import overlays, objects_scene
from tededit.d3d.objects import object_request
from tededit.d3d.renderer import TOPOLOGY_LINES
from tededit.object_layers import LayerFocus
from tededit.overlay_style import COLOUR_COLUMN, MODERN_STYLE, VERTEX_COLUMNS, WORLD_AXES


def filtered_hidden(doc=None):
    from tededit.controllers import Controllers
    from tededit.session import Session
    hub = Controllers(Session())
    hub.session.set_document("map", doc if doc is not None else object_map())
    hub.view.set("faction_filter", frozenset({0}))
    return hub.objects.hidden_ids()


@pytest.fixture
def d3d(app):
    view = D3DTerrainView(); view.resize(800, 600)
    yield view
    view.renderer = None
    view.cleanup(); view.deleteLater(); app.processEvents()


def test_ghost_draws_are_separate(d3d):
    assets = assets_for(names=("HOUSE",))
    scene, renderer = make_scene([obj(11, "HOUSE")], assets)
    d3d._objects = scene; d3d.renderer = renderer
    d3d._effects = scene.effects; d3d.set_object_assets(assets)
    scene.sync(camera(), 800, 600, budget=None)
    crc = next(iter(assets.types))
    d3d.set_object_overlays(ObjectOverlays(ghost=(crc, (40., 60., 0.), 90.)))
    d3d._sync_ghost(camera(), 800, 600)
    assert -1 not in scene._draws and -1 not in scene.object_boxes()
    assert d3d.ghost_draws
    d3d.set_object_overlays(ObjectOverlays())
    d3d._sync_ghost(camera(), 800, 600)
    assert not d3d.ghost_draws
    # Fake renderer is owned here; the QWidget's lifecycle has no native device.
    d3d.renderer = None


@pytest.mark.parametrize("with_primary", [True, False])
def test_modern_placement_models_and_mirrors_use_ghost_opacity(
    d3d: D3DTerrainView, with_primary: bool,
) -> None:
    assets = assets_for(names=("HOUSE",))
    scene, renderer = make_scene([obj(11, "HOUSE")], assets)
    renderer.back_buffer_alpha = True
    d3d._objects = scene
    d3d.renderer = renderer
    d3d._effects = scene.effects
    d3d.set_object_assets(assets)
    crc: int = next(iter(assets.types))
    primary = (crc, (40.0, 60.0, 0.0), 90.0)
    mirror = (crc, (100.0, 80.0, 0.0), 45.0)
    d3d.set_object_overlays(ObjectOverlays(ghost=primary if with_primary else None, mirror_ghosts=(mirror,)))
    d3d._sync_ghost(camera(), *d3d.view_size())
    legacy_draws: list[tuple[int, ...]] = d3d.ghost_draws
    assert legacy_draws

    d3d.set_overlay_style("modern")
    d3d._sync_ghost(camera(), *d3d.view_size())
    ghosts = d3d._ghost_scene
    assert ghosts is not None
    expected = (primary, mirror) if with_primary else (mirror,)
    assert [model.position for model in ghosts._objects.values()] == [entry[1] for entry in expected]
    assert ghosts._opacity_ratio == MODERN_STYLE.ghost_opacity_ratio
    assert d3d.ghost_draws != legacy_draws

    d3d.set_overlay_style("legacy")
    d3d._sync_ghost(camera(), *d3d.view_size())
    assert d3d.ghost_draws == legacy_draws


def test_ghost_not_pickable(d3d):
    model = replace(objects_model([obj(11, "HOUSE", position=(320, 320, 0))]), layers=None, light=None)
    d3d.set_model(model); d3d.camera = replace(camera(), target=np.array((320, 320, 0)))
    point = QPointF(event_pixel(d3d, (320, 320, 0)))
    expected = d3d.pick_object_at(point)
    d3d.set_object_overlays(ObjectOverlays(ghost=(123, (320, 320, 0), 0)))
    assert d3d.pick_object_at(point) == expected == 11


def test_scatter_ghost_draws_are_separate(d3d):
    assets = assets_for(names=("HOUSE",))
    scene, renderer = make_scene([obj(11, "HOUSE")], assets)
    d3d._objects = scene; d3d.renderer = renderer
    d3d._effects = scene.effects; d3d.set_object_assets(assets)
    scene.sync(camera(), 800, 600, budget=None)
    map_boxes = set(scene.object_boxes())
    crc = next(iter(assets.types))
    ghosts = ((crc, (40., 60., 0.), 90.), (crc, (100., 80., 0.), 45.))
    d3d.set_object_overlays(ObjectOverlays(scatter_ghosts=ghosts))
    d3d._sync_ghost(camera(), 800, 600)
    assert set(d3d._ghost_scene._objects) == {-1, -2}
    assert [o.position for o in d3d._ghost_scene._objects.values()] == [g[1] for g in ghosts]
    assert [o.rotation[2] for o in d3d._ghost_scene._objects.values()] == [90., 45.]
    assert d3d.ghost_draws and not d3d._ghost_scene.object_boxes()
    assert set(scene._draws) == {11} and set(scene.object_boxes()) == map_boxes
    # Append and clear exercise the reused transient scene and its cleanup.
    d3d.set_object_overlays(ObjectOverlays(scatter_ghosts=ghosts + ((crc, (160., 80., 0.), 0.),)))
    d3d._sync_ghost(camera(), 800, 600)
    assert set(d3d._ghost_scene._objects) == {-1, -2, -3}
    d3d.set_object_overlays(ObjectOverlays())
    d3d._sync_ghost(camera(), 800, 600)
    assert not d3d.ghost_draws and not d3d._ghost_scene._objects
    d3d.renderer = None


@pytest.mark.parametrize("backend", ["d3d", "gl"])
def test_scatter_ghosts_never_pickable_or_saved(app, backend, tmp_path):
    from tededit.ui.terrain3d import Terrain3DView
    from tededit.document import MapDocument
    doc = object_map(); doc.rotate_objects({11: 90.})
    view = D3DTerrainView() if backend == "d3d" else Terrain3DView()
    view.resize(800, 600); view.set_model(doc.to_model()); view.set_document(doc)
    view.camera = replace(camera(), target=np.array((80, 60, 0)), pitch_deg=89.9)
    boxes = dict(view.object_pick_boxes()) if backend == "gl" else None
    point = QPointF(event_pixel(view, doc.object(11).position))
    before_pick = view.pick_object_at(point)
    before = doc.preview_bytes; entries = doc.history.entries()
    ghosts = ((doc.object(11).type_crc, doc.object(11).position, 45.),
              (doc.object(11).type_crc, (300., 300., 0.), 180.))
    try:
        view.set_object_overlays(ObjectOverlays(scatter_ghosts=ghosts))
        assert view.pick_object_at(point) == before_pick == 11
        assert view.pick_object_at(QPointF(event_pixel(view, (300., 300., 0.)))) is None
        if backend == "gl":
            assert set(view.object_pick_boxes()) == set(boxes)
            some = [view._marker_ids[0], view._marker_ids[-1], -999]       # a subset, and an id with no marker
            subset = view.object_pick_boxes(some)
            assert list(subset) == some[:2]
            assert all(np.allclose(subset[oid][0], boxes[oid][0]) and np.allclose(subset[oid][1], boxes[oid][1])
                       for oid in subset)
            assert view._marker_ids == tuple(o.objectid for o in doc.objects)
            lines = view.object_overlay_vertices()
            view.set_object_overlays(ObjectOverlays(ghost=ghosts[0]))
            single = view.object_overlay_vertices()
            assert len(lines) == 2 * len(single) == 16
        doc.save(tmp_path / "scatter-preview.ted")
        assert len(MapDocument(tmp_path / "scatter-preview.ted").objects) == 6
        assert doc.preview_bytes == before and doc.history.entries() == entries
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


def test_overlay_geometry():
    quad, indices = overlays.marquee_quad((10, 20, 100, 200))
    assert quad[:, :2].tolist() == [[10, 20], [100, 20], [100, 200], [10, 200]]
    assert indices.tolist() == [0, 1, 2, 0, 2, 3]
    assert quad[:, 3].copy().view(np.uint32).tolist() == [0x1AFF00FF]*4
    state = ObjectOverlays(ruler=((1., 2., 3.), (4., 5., 6.)))
    lines = overlays.object_overlay_lines(state)
    assert lines[:, :3].tolist() == [[1, 2, 13], [4, 5, 16]]


def test_focus_ring_batch_caps_and_orders_by_distance() -> None:
    count = overlays.MAX_FOCUS_RINGS + 1
    positions = np.zeros((count, WORLD_AXES), np.float32)
    positions[:, 0] = np.arange(count, 0, -1)
    colours = np.arange(count, dtype=np.uint32) | 0xFF000000
    eye = np.zeros(WORLD_AXES, np.float32)
    vertices_per_ring = len(overlays.FOCUS_RING_LINE_OFFSETS)
    lines = overlays.focus_ring_lines(positions, colours, eye)
    rings = lines.reshape(overlays.MAX_FOCUS_RINGS, vertices_per_ring, VERTEX_COLUMNS)
    blocks = rings.view(np.uint32)[:, :, COLOUR_COLUMN]
    np.testing.assert_array_equal(blocks[:, 0], colours[:0:-1])
    assert np.all(blocks == blocks[:, :1])
    np.testing.assert_allclose(rings[0, 0, :WORLD_AXES],
                               (1 + overlays.FOCUS_RING_RADIUS_WORLD, 0, overlays.FOCUS_RING_LIFT_WORLD))
    np.testing.assert_allclose(rings[:, 0, :WORLD_AXES], rings[:, -1, :WORLD_AXES], atol=1e-5)
    one_ring = overlays.focus_ring_lines(positions[:1], colours[:1], eye)
    assert one_ring.shape == (vertices_per_ring, VERTEX_COLUMNS)


def test_focus_ring_overlays_draw_one_batch_in_each_backend(
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_d3d_overlays import overlay_scene, CAMERA
    from tededit.ui.terrain3d import Terrain3DView

    objects = object_map().objects[:3]
    colours = {(placed.objectid, placed.type_crc): "#123456" for placed in objects}
    focus = LayerFocus(frozenset({(False, "Props")}), colours, objects,
                       frozenset(placed.objectid for placed in objects))
    rings = overlays.FocusRings(focus, frozenset({objects[0].objectid}))
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_object_overlays(None, focus_rings=rings)
    scene.sync(CAMERA, 800, 600)
    (draw,) = scene.object_draws
    assert draw[-2] == TOPOLOGY_LINES
    vertices_per_ring = len(overlays.FOCUS_RING_LINE_OFFSETS)
    uploaded = renderer.prim_meshes[draw[1]][0]
    assert len(uploaded) == (len(objects) - 1) * vertices_per_ring
    assert set(uploaded["colour"]) == {0xFF123456}
    scene.set_object_overlays(None)
    scene.sync(CAMERA, 800, 600)
    assert scene.object_draws == []
    assert ("mesh", draw[1]) in renderer.released
    scene.clear()

    view = Terrain3DView()
    draws: list[np.ndarray] = []

    def record_lines(vertices: np.ndarray, _mvp: np.ndarray) -> None:
        if len(vertices):
            draws.append(vertices)

    monkeypatch.setattr(view, "_draw_object_lines", record_lines)
    view.set_focus_rings(rings)
    view._draw_object_overlays(np.eye(4, dtype=np.float32))
    (batch,) = draws
    assert len(batch) == len(uploaded)
    np.testing.assert_allclose(batch[:, WORLD_AXES:], np.broadcast_to(np.array([0x12, 0x34, 0x56]) / 255,
                                                                     batch[:, WORLD_AXES:].shape))
    view.deleteLater()
    app.processEvents()


def test_overlay_scene_uploads_and_releases(monkeypatch):
    from test_d3d_overlays import overlay_scene, CAMERA
    scene, renderer, _ = overlay_scene(monkeypatch)
    state = ObjectOverlays(marquee=(10,20,100,200), ruler=((0,0,0),(20,20,0)),
                           ghost=(123, (100,100,0), 0))
    scene.set_object_overlays(state, ghost_marker=True)
    scene.sync(CAMERA, 800, 600)
    assert len(scene.object_draws) == 3 and not scene._object_failures
    uploaded = [renderer.prim_meshes[row[1]][0] for row in scene.object_draws]
    # The device's vertex layout, with the marquee's 10 percent magenta intact.
    assert all(v.dtype.names == ("position", "colour", "uv") for v in uploaded)
    assert 0x1AFF00FF in {int(c) for v in uploaded for c in v["colour"]}
    meshes = {row[1] for row in scene.object_draws}
    scene.set_object_overlays(ObjectOverlays())
    scene.sync(CAMERA, 800, 600)
    assert not scene.object_draws
    assert all(("mesh", mesh) in renderer.released for mesh in meshes)
    scene.clear()


def test_modern_select_and_place_reach_3d(make_window):
    window = make_window(); window.show_document(object_map()); window._replace_shell("modern")
    for tool in ("Select", "Place"):
        window.controllers.session_controller.set("tool", tool)
        window._sync_terrain_tool()
        assert window.terrain_view.tool == tool


def test_browser_only_type_ghost_on_empty_map(d3d, make_window, monkeypatch):
    window = make_window(); doc = object_map(count=0); window.show_document(doc)
    provider = fake_provider(doc); window.controllers.objects.provider = provider
    choice = next(c for c in provider.choices() if c.source == "index")
    crc = __import__("zlib").crc32(choice.name.upper().encode("ascii")) & 0xffffffff
    window.controllers.objects.set("placement_type", choice)
    request = object_request(doc.to_model(), doc, extra_types=(crc,))
    assert request.types == (crc,)
    # MainWindow must pass this exact extra type to its view request too.
    window.view_host.show_workspace("3d")
    window.game_data = SimpleNamespace(root=None)
    calls = []
    monkeypatch.setattr(window.terrain_view, "object_request", lambda m, d, **kw: calls.append(kw) or request, raising=False)
    monkeypatch.setattr(window, "_start_task", lambda *args: None)
    window._request_object_assets()
    assert calls[-1] == {"extra_types": (crc,)}
    assets = assets_for(names=("HOUSE",))
    house_crc = next(iter(assets.types))
    assets = replace(assets, types={crc: replace(assets.types[house_crc], crc=crc)})
    scene, renderer = make_scene([], assets)
    d3d._objects = scene; d3d.renderer = renderer; d3d._effects = scene.effects
    d3d.set_object_assets(assets)
    d3d.set_object_overlays(ObjectOverlays(ghost=(crc, (0, 0, 0), 0)))
    d3d._sync_ghost(camera(), 800, 600)
    assert d3d.ghost_draws and not doc.objects and not doc.history.labels
    d3d.renderer = None


def test_hidden_foreground_does_not_block_visible_behind(d3d):
    front, back = obj(12, "HOUSE", position=(320, 320, 50), owner=1), obj(11, "HOUSE", position=(320, 320, 0), owner=0)
    model = replace(objects_model((front, back)), layers=None, light=None)
    scene, renderer = make_scene((front, back), assets_for(names=("HOUSE",)))
    d3d.set_model(model); d3d._objects = scene
    d3d.camera = replace(camera(), target=np.array((320, 320, 0)), pitch_deg=89.9)
    d3d.set_hidden_objects(filtered_hidden())
    scene.sync(d3d.camera, 800, 600, budget=None)
    assert 12 not in scene.object_boxes()
    assert all(key[0] != 12 for key, kept in zip(scene._flat.keys, scene._flat.selected) if kept)
    assert d3d.pick_object_at(QPointF(event_pixel(d3d, back.position))) == 11


def member_view(d3d, placed, camera_pose):
    """The view over a members scene (test_d3d_members) posed at ``camera_pose``."""
    from test_d3d_members import scene_for
    scene, _ = scene_for(placed)
    d3d.set_model(replace(scene._model, layers=None, light=None)); d3d._objects = scene
    d3d.camera = camera_pose
    scene.sync(d3d.camera, 800, 600, budget=None)
    return scene


def test_d3d_member_pick_resolves_company_and_placed_object_in_front_wins(d3d):
    """G19: a pick on a member selects its company; members are never ids of their own."""
    from test_d3d_members import SQUAD, HOUSE
    overhead = replace(camera(), target=np.array((154.8, 200., 0.)), pitch_deg=89.9, distance=300.)
    scene = member_view(d3d, (SQUAD, HOUSE), overhead)
    member = scene.members[30][1]            # the second member, beside the company's own box
    at_member = QPointF(event_pixel(d3d, member.position))
    assert d3d.pick_object_at(at_member) == 30
    assert d3d.member_anchors() == [(30, scene.members[30][0].position), (30, member.position)]
    d3d.set_hidden_objects(frozenset({30}))
    assert d3d.pick_object_at(at_member) is None and d3d.member_anchors() == []
    d3d.set_hidden_objects(frozenset())
    d3d.set_show_objects(False)
    assert d3d.pick_object_at(at_member) is None and d3d.member_anchors() == []
    d3d.set_show_objects(True)
    # A placed object between the eye and the member wins; one behind the member does not.
    oblique = replace(camera(), target=np.array((154.8, 200., 0.)), pitch_deg=30., distance=300.)
    towards_eye = np.asarray(oblique.eye[:2]) - np.array((154.8, 200.))
    towards_eye /= np.linalg.norm(towards_eye)
    for sign, expected in ((1., 8), (-1., 30)):
        x, y = np.array((154.8, 200.)) + sign * 20. * towards_eye
        house = replace(HOUSE, position=(float(x), float(y), 0.))
        scene = member_view(d3d, (SQUAD, house), oblique)
        assert scene.members[30][1].position == member.position
        assert d3d.pick_object_at(QPointF(event_pixel(d3d, member.position))) == expected


def test_hidden_owner_particles_removed(d3d, monkeypatch):
    from tededit.d3d import particle_scene as p
    from test_d3d_particle_scene import FakeRenderer, EFFECTS, assets, spread, system
    from test_d3d_objects import library
    doc = object_map(); model = doc.to_model()
    # Real proxy resolution with one proxy per owner, plus independently sourced sky/weather.
    object_assets = assets_for(names=("HOUSE",))
    house = next(iter(object_assets.types.values()))
    alo = next(iter(object_assets.models.values()))
    alo = replace(alo, proxies=(("P_TEST", None),), proxy_flags=())
    object_assets = replace(object_assets, types={o.type_crc: house for o in doc.objects}, models={house.model.upper(): alo})
    sky = p.ParticleSource(("sky", 0), "P_TEST.ALO", np.eye(4))
    monkeypatch.setattr(p, "sky_sources", lambda *args: [sky])
    particle_assets = replace(assets(**{"P_TEST.ALO": system(spread())}),
        scenario=p.WeatherScenario("RAIN", "P_TEST.ALO", ((1, 1, 1),)))
    scene = p.ParticleScene(FakeRenderer(), EFFECTS)
    scene.set_model(model); scene.set_object_assets(object_assets); scene.set_assets(particle_assets)
    d3d._particles = scene
    scene._set_sources(force=True)
    assert len([s for s in scene.sources() if s.key[0] == "object"]) == 6
    hidden = filtered_hidden(doc)
    d3d.set_hidden_objects(hidden); scene._set_sources(force=True)
    sources = scene.sources()
    assert {s.key[1] for s in sources if s.key[0] == "object"} == {11, 13, 15}
    assert {s.key[0] for s in sources} == {"object", "sky", "weather"}
    live = [s for group in scene.sim.groups for s in group.sources]
    assert {s.key for s in live} == {s.key for s in sources}


@pytest.mark.parametrize("backend", ["d3d", "gl"])
@pytest.mark.parametrize("gesture", ["drag", "marquee", "double_click", "place", "eyedropper", "scatter", "ruler"])
def test_gl_matches_d3d_object_gestures(app, monkeypatch, backend, gesture):
    from tededit.ui.terrain3d import Terrain3DView
    from tededit.controllers import Controllers
    from tededit.session import Session
    from tededit.d3d.camera import EditorCamera
    from test_viewport_input import mouse, mouse_move
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QMouseEvent
    doc = object_map(); hub = Controllers(Session()); hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    view = D3DTerrainView() if backend == "d3d" else Terrain3DView()
    view.resize(800, 600); view.set_model(doc.to_model()); view.set_document(doc)
    view.input.bind_controllers(hub)
    monkeypatch.setattr(view.input, "_focused", lambda: True)
    view.camera = EditorCamera((80, 60, 0), 89.9, 0, 700)
    router = view.input
    selected_mode = {"place": "Place", "eyedropper": "Eyedropper", "scatter": "Scatter", "ruler": "Ruler"}.get(gesture, "Select")
    hub.objects.set("mode", selected_mode); view.set_tool(hub.tool())
    point = QPointF(*view.project(np.array([doc.object(11).position]))[0])
    x, y = point.x(), point.y()
    before = doc.preview_bytes
    try:
        if gesture == "double_click":
            router.double_click(mouse(Qt.LeftButton, x=x, y=y, kind=QMouseEvent.Type.MouseButtonDblClick))
            assert set(hub.session.selection) == {11, 12, 13}
        elif gesture == "marquee":
            xy = view.project(np.array([o.position for o in doc.objects]))
            left, top = xy.min(axis=0)-30; right, bottom = xy.max(axis=0)+30
            router.press(mouse(Qt.LeftButton, x=left, y=top))
            router.move(mouse_move(right, bottom))
            assert view._object_overlays.marquee is not None
            router.release(mouse(Qt.LeftButton, x=right, y=bottom, kind=QMouseEvent.Type.MouseButtonRelease))
            assert len(hub.session.selection) == 6
        else:
            if gesture == "drag": hub.objects.select((11, 12))
            router.move(mouse_move(x, y, Qt.NoButton))
            if gesture == "place": assert view._object_overlays.ghost is not None and doc.preview_bytes == before
            router.press(mouse(Qt.LeftButton, x=x, y=y))
            router.move(mouse_move(x+40, y+20))
            router.release(mouse(Qt.LeftButton, x=x+40, y=y+20, kind=QMouseEvent.Type.MouseButtonRelease))
            if gesture in ("drag", "place", "scatter"):
                assert len(doc.history.labels) == 1 and doc.preview_bytes != before
                if gesture in ("place", "scatter"): assert view.cursor().shape() == Qt.CrossCursor
            elif gesture == "eyedropper": assert hub.objects.get("mode") == "Select"
            else: assert hub.objects.ruler.start is not None and doc.preview_bytes == before
    finally:
        router.focus_out(); view.cleanup(); view.deleteLater(); app.processEvents()


def test_gl_selection_highlight_drawn(app, monkeypatch):
    from tededit.ui.terrain3d import Terrain3DView
    view = Terrain3DView(); view.set_model(object_map().to_model()); view.set_selection((11, 12))
    try:
        vertices = view.object_overlay_vertices()
        assert len(vertices) == 48
        assert np.all(vertices[:, 3:] == (1, 0, 1))
        captured = []
        monkeypatch.setattr(view, "_draw_object_lines", lambda vertices, mvp: captured.append(vertices.copy()))
        view._draw_object_overlays(view._mvp())
        assert len(captured) == 1 and np.array_equal(captured[0], vertices)
        view.set_object_overlays(ObjectOverlays(ghost=(123, (200, 200, 0), 0), marquee=(10, 20, 100, 200)))
        view._draw_object_overlays(view._mvp())
        assert len(captured) == 3
        assert len(captured[1]) > len(vertices) and len(captured[2]) == 8
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


def test_hidden_foreground_does_not_block_visible_behind_gl(app):
    from tededit.ui.terrain3d import Terrain3DView
    from tededit.d3d.camera import EditorCamera
    doc = object_map(); model = doc.to_model()
    model = replace(model, objects=(replace(model.objects[0], position=(320, 320, 0)),
                                  replace(model.objects[1], position=(320, 320, 50))))
    view = Terrain3DView(); view.resize(800, 600); view.set_model(model)
    view.camera = EditorCamera((320, 320, 0), 89.9, 0, 900)
    try:
        view.set_hidden_objects(filtered_hidden(doc))
        assert view._marker_ids == (11,)
        assert len(view._markers) == 2 and set(view.object_pick_boxes()) == {11}
        assert view.pick_object_at(QPointF(event_pixel(view, (320, 320, 11)))) == 11
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


@pytest.mark.parametrize("backend", ["d3d", "gl"])
def test_drag_preview_is_incremental_and_never_calls_kernel(app, monkeypatch, backend):
    from tededit import kernel
    from tededit.controllers import Controllers
    from tededit.session import Session
    from tededit.ui.terrain3d import Terrain3DView
    from test_viewport_input import mouse, mouse_move
    from PySide6.QtCore import Qt
    doc = object_map(); hub = Controllers(Session()); hub.session.set_document("map", doc)
    view = D3DTerrainView() if backend == "d3d" else Terrain3DView()
    view.resize(800, 600); view.set_model(doc.to_model()); view.set_document(doc)
    view.input.bind_controllers(hub); view.set_tool("Select")
    view.camera = replace(camera(), target=np.array((80, 60, 0)), pitch_deg=89.9)
    monkeypatch.setattr(view.input, "_focused", lambda: True)
    hub.objects.select((11, 12)); view.set_selection((11, 12))
    x, y = view.project(np.array([doc.object(11).position]))[0]
    view.input.press(mouse(Qt.LeftButton, x=x, y=y))
    before = doc.preview_bytes
    with monkeypatch.context() as patch:
        def forbidden(*args, **kwargs): pytest.fail("kernel called from mouse motion")
        patch.setattr(kernel, "import_kernel_module", forbidden)
        patch.setattr(kernel, "height_grid", forbidden, raising=False)
        for delta in (10, 20, 40): view.input.move(mouse_move(x+delta, y+20))
    assert doc.preview_bytes == before and not doc.history.labels
    assert set(view._drag_preview) == {11, 12}
    assert view._drag_preview[11][:2] != doc.object(11).position[:2]
    view.input.focus_out()
    assert not view._drag_preview and doc.history.stroke is None
    view.cleanup(); view.deleteLater(); app.processEvents()


@pytest.mark.parametrize("backend", ["d3d", "gl"])
@pytest.mark.parametrize("kind", ["land", "space"])
@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("alt", [False, True])
def test_drag_preview_matches_commit(app, monkeypatch, space_object_fields, backend, kind, snap, alt):
    import inspect
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QMouseEvent
    from tededit import kernel
    from tededit.controllers import Controllers
    from tededit.session import Session
    from tededit.ui.terrain3d import Terrain3DView
    from test_viewport_input import mouse, mouse_move
    doc = object_map(kind)
    if kind == "land":
        yy, xx = np.indices(doc.heights.shape)
        doc.heights[:] = xx*27 + yy*13
        doc.passability[4, 5] = 2
        doc.move_object(11, 630, 620, keep_z=True)
        monkeypatch.setattr(doc, "playable_bounds", lambda: ((20., 20.), (620., 620.)))
        doc.obstacle_footprint = lambda crc: (1, 1, 0, 0)
    hub = Controllers(Session()); hub.session.set_document("map", doc)
    hub.objects.set("cell_snap", snap); hub.objects.select((11, 12))
    view = D3DTerrainView() if backend == "d3d" else Terrain3DView()
    view.resize(800, 600); view.set_model(doc.to_model()); view.set_document(doc)
    view.input.bind_controllers(hub); view.set_tool("Select")
    monkeypatch.setattr(view.input, "_focused", lambda: True)
    monkeypatch.setattr(view, "pick_object_at", lambda pos: 12)
    monkeypatch.setattr(view, "pick_ground", lambda pos: (pos.x(), pos.y(), view.ground_height_at(pos.x(), pos.y())))
    mods = Qt.AltModifier if alt else Qt.NoModifier
    try:
        view.input.press(mouse(Qt.LeftButton, x=60, y=60))
        before = doc.preview_bytes
        calls = []
        def forbidden(*args, **kwargs):
            calls.append(True)
            raise AssertionError("kernel or scene rebuild called from drag motion")
        with monkeypatch.context() as motion:
            for name, value in vars(kernel).items():
                if inspect.isfunction(value) and value.__module__ == kernel.__name__:
                    motion.setattr(kernel, name, forbidden)
            motion.setattr(view, "set_model", forbidden)
            view.input.move(mouse_move(100, 80, mods=mods))
        preview = dict(view._drag_preview)
        assert not calls and doc.preview_bytes == before and set(preview) == {11, 12}
        if backend == "gl":
            for oid, (x, y, z) in preview.items():
                row = view._marker_rows[oid]
                assert view._markers[2*row, :3] == pytest.approx((x, y, z+1))
        view.input.release(mouse(Qt.LeftButton, mods, 100, 80, QMouseEvent.Type.MouseButtonRelease))
        assert preview == {oid: doc.object(oid).position for oid in preview}
        assert not view._drag_preview and doc.history.labels[-1] == "Move objects"
    finally:
        view.input.focus_out(); view.cleanup(); view.deleteLater(); app.processEvents()


class MarkerModelRefresh:
    def __init__(self, view):
        self.view = view

    def changed(self, document):
        self.view.set_model(document.to_model())


@pytest.mark.parametrize("alt", [False, True])
def test_gl_marker_position_matches_preview_after_commit(app, monkeypatch, alt):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QMouseEvent
    from tededit.controllers import Controllers
    from tededit.session import Session
    from tededit.ui.terrain3d import Terrain3DView
    from test_viewport_input import mouse, mouse_move
    doc = object_map(); hub = Controllers(Session()); hub.session.set_document("map", doc)
    view = Terrain3DView(); view.resize(800, 600)
    view.set_model(doc.to_model()); view.set_document(doc)
    view.input.bind_controllers(hub); view.set_tool("Select")
    receiver = MarkerModelRefresh(view); doc.callbacks.append(receiver.changed)
    monkeypatch.setattr(view.input, "_focused", lambda: True)
    monkeypatch.setattr(view, "pick_object_at", lambda pos: 12)
    monkeypatch.setattr(view, "pick_ground", lambda pos: (pos.x(), pos.y(), 0.))
    hub.objects.select((12,))
    mods = Qt.AltModifier if alt else Qt.NoModifier
    try:
        view.input.press(mouse(Qt.LeftButton, x=60, y=60))
        view.input.move(mouse_move(100, 80, mods=mods))
        preview = view._markers.copy()
        resolved = view._drag_preview[12]
        assert resolved[2] == (5 if alt else 0)
        view.input.release(mouse(Qt.LeftButton, mods, 100, 80, QMouseEvent.Type.MouseButtonRelease))
        assert resolved == doc.object(12).position
        assert np.array_equal(view._markers, preview)
        view.set_model(doc.to_model())
        assert np.array_equal(view._markers, preview)
        view.set_object_drag_preview({})
        assert np.array_equal(view._markers, preview)
        row = view._marker_rows[12]
        x, y, z = doc.object(12).position
        assert view._markers[2*row:2*row+2, :3] == pytest.approx(np.array(((x,y,z+1), (x,y,z+21))))
    finally:
        doc.callbacks.remove(receiver.changed)
        view.input.focus_out(); view.cleanup(); view.deleteLater(); app.processEvents()
