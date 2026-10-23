"""Decal, track and AI zone overlays in the 3D views (Phase 4 verification criteria and 7)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit.d3d import overlay_scene as scene_module
from tededit.d3d import overlays as ov
from tededit.d3d.prims import LINE_VERTEX
from tededit.d3d.renderer import TOPOLOGY_LINES, TOPOLOGY_TRIANGLES
from tededit.features import ZoneInfo
from tededit.ui.viewport_input import FeatureOverlays
from test_d3d_overlays import CAMERA, overlay_scene
from test_features import feature_map, settings_map, zone_geometry_map  # noqa: F401
from test_ui_d3d_wiring import editing_window, switch  # noqa: F401
from test_ui_editor import app  # noqa: F401
from editing_helpers import flat_map, seated_map  # noqa: F401
from test_ui_shells import make_window, fake_3d  # noqa: F401


def zone(cells, colour=None, centre=(30., 30., 0.)):
    return ZoneInfo(1, "Zone", centre, (), (), tuple((x, y, 0) for x, y in cells), 0, 8, colour)


def colours(rows):
    return rows[:, 3].view(np.uint32)


def test_zone_tint_mesh_cells_and_selected_colour():
    heights = np.full((8, 8), 4.0, np.float32)
    zones = (zone([(0, 0), (1, 0)], colour=(0., 1., 0., 1.)), zone([(3, 3)]))
    vertices, indices = ov.zone_tint_mesh(zones, 0, heights)
    assert vertices.shape == (12, 6) and len(indices) == 18          # one quad per owned cell
    np.testing.assert_allclose(vertices[:, 2], 4.5)                  # draped at terrain + 0.5
    tint = colours(vertices)
    # The selected zone draws last, in magenta at 35% alpha; the other in its
    # own colour (none here: the 2D view's default violet).
    assert set(tint[:4]) == {ov.argb(ov.ZONE_DEFAULT_COLOUR, .35)}
    assert set(tint[4:]) == {ov.argb((1., .5, 1.), .35)} and tint[4] >> 24 == 89
    np.testing.assert_allclose(vertices[4:8, :2], [(0, 0), (20, 0), (20, 20), (0, 20)])
    vertices, _ = ov.zone_tint_mesh(zones, None, heights)
    assert set(colours(vertices)[:8]) == {ov.argb((0., 1., 0.), .35)}  # the record's colour
    assert ov.zone_tint_mesh((), None, heights)[0].shape == (0, 6)


def test_gl_zone_tint_follows_the_gl_terrain_diagonal():
    """A saddle cell, where the two diagonals disagree by 10 units: the
    OpenGL tint's triangles are build_mesh's terrain triangles lifted 0.5, so
    no part of the tint sinks under the terrain."""
    from tededit.terrain import build_mesh
    from tededit.ui.terrain3d import gl_quad_indices
    heights = np.zeros((2, 2), np.float32)
    heights[0, 0] = heights[1, 1] = 10.
    vertices, indices = ov.zone_tint_mesh((zone([(0, 0)]),), 0, heights)
    tint = {frozenset(map(tuple, vertices[t, :3].round(3))) for t in gl_quad_indices(indices).reshape(-1, 3)}
    mesh = build_mesh(SimpleNamespace(heights=heights, layers=None, light=None, objects=()))
    lifted = mesh.vertices[:, :3] + (0, 0, ov.ZONE_LIFT)
    terrain = {frozenset(map(tuple, lifted[t].round(3))) for t in mesh.indices.reshape(-1, 3)}
    assert tint == terrain
    assert gl_quad_indices(np.zeros(0, np.uint32)).size == 0


def test_zone_overlay_scene_draws_tint_before_objects_and_rebuilds_on_change(monkeypatch):
    scene, renderer, _ = overlay_scene(monkeypatch)
    zones = (zone([(1, 1), (2, 1)]), zone([(5, 5)]))
    scene.set_zones(zones, 1, True)
    scene.sync(CAMERA, 640, 480)
    [draw] = scene.zone_draws
    assert draw[8] == TOPOLOGY_TRIANGLES and draw[3] == 6 and draw[5] == scene_module.PRESET_SELECTION
    vertices, _, indices = renderer.prim_meshes[draw[1]]
    assert vertices.dtype == LINE_VERTEX and len(indices) == 18
    [lines] = scene.feature_draws                                    # two centre markers
    assert lines[8] == TOPOLOGY_LINES and lines[3] == 6
    meshes = len(renderer.prim_meshes)
    scene.sync(CAMERA, 640, 480)
    scene.sync(CAMERA.__class__((300, 300, 0), 30, 60, 400), 640, 480)
    assert len(renderer.prim_meshes) == meshes                       # never rebuilt per frame
    scene.set_zones(zones, 0, True)                                  # a selection change rebuilds
    scene.sync(CAMERA, 640, 480)
    assert scene.zone_draws[0][1] != draw[1]
    scene.set_zones(zones, 0, False)
    scene.sync(CAMERA, 640, 480)
    assert scene.zone_draws == [] and scene.feature_draws == []
    scene.clear()


def test_feature_overlay_lines_colours():
    state = FeatureOverlays(decal_footprint=((0., 0.), (10., 0.), (10., 10.), (0., 10.)),
                            decal_selection=(((20., 20.), (30., 20.), (30., 30.), (20., 30.)),),
                            zone_footprint=frozenset({(1, 1)}), zone_preview=frozenset({(2, 2), (3, 2)}),
                            zone_preview_mode="erase", pending_track=((0., 0., 0.), (40., 0., 0.), (40., 40., 0.)),
                            track_drag=(5., 5., 0.))
    rows = ov.feature_overlay_lines(state, SimpleNamespace(heights=np.zeros((8, 8), np.float32)))
    found = colours(rows)
    assert {ov.MAGENTA, ov.WHITE, ov.RED, ov.GREEN, ov.YELLOW} <= set(found)
    assert (found == ov.MAGENTA).sum() == 16                       # two closed four-sided loops
    assert (found == ov.RED).sum() == 12                           # the two-cell preview's outline
    assert (found == ov.YELLOW).sum() == 6                         # a cross and a flag
    paint = ov.feature_overlay_lines(FeatureOverlays(zone_preview=frozenset({(2, 2)}), zone_preview_mode="paint"))
    assert set(colours(paint)) == {ov.GREEN}
    assert ov.feature_overlay_lines(FeatureOverlays()).shape == (0, 6)


def test_zone_chip_toggles_tint(app, feature_map):
    from tededit.controllers import Controllers
    from tededit.controllers.base import Prompts
    from tededit.session import Session
    from tededit.ui.shells.chips import LayerChips
    doc, _ = feature_map
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.view.configure_model(doc.to_model())
    pushed = []
    chips = LayerChips(hub, renderer=lambda: SimpleNamespace(set_zones=lambda *args: pushed.append(args)))
    chips.set_active(True)
    chips.refresh()
    button = chips.buttons["zones"]
    assert button.isEnabled() and "Phase 4" not in button.toolTip()
    before = hub.view.get("zones_visible")
    button.click()
    assert hub.view.get("zones_visible") is not before
    chips.deleteLater()


@pytest.mark.parametrize("editing_window", ["d3d"], indirect=True)
def test_modern_passes_feature_tools_and_zones_to_3d(editing_window, feature_map, app):
    doc, _ = feature_map
    window = editing_window
    window.show_document(doc)
    hub = window.controllers
    hub.view.set("zones_visible", False)
    assert switch(window, app, "modern") == (True, "")
    view = window.terrain_view
    for tool in ("Decals", "Tracks", "AI Zones"):
        assert hub.session_controller.set("tool", tool)
        app.processEvents()
        assert view.input.effective_tool == tool
    zones, selected, visible = view._zones
    assert visible and len(zones) == len(doc.zones)          # the AI Zones tool shows the tint
    hub.zones.select_record(0)
    assert view._zones[1] == 0
    assert hub.session_controller.set("tool", "Raise")
    app.processEvents()
    assert not view._zones[2]                                # hidden again with the layer off


def test_feature_overlays_are_view_state(app, zone_geometry_map, monkeypatch, tmp_path):
    from tededit.controllers import Controllers
    from tededit.controllers.base import Prompts
    from tededit.session import Session
    doc, _ = zone_geometry_map
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    for family in ("decals", "tracks", "zones"):
        hub.by_id(family).configure_model(doc.to_model(), editable_land=doc.editable)
    hub.zones.select_record(0)
    hub.zones.set("brush", "Square")
    hub.zones.set("cell_radius", 1)
    assert hub.zones.begin_stroke("paint")
    hub.zones.stroke_to(1.5, 2.5)
    assert hub.zones.end_stroke()                            # a real edit
    before = (doc.preview_bytes, tuple(doc.pending_operations), doc.history.labels)
    scene, renderer, _ = overlay_scene(monkeypatch, model=doc.to_model())
    scene.set_zones(doc.zones, 0, True)
    scene.set_feature_overlays(FeatureOverlays(
        decal_footprint=((0., 0.), (10., 0.), (10., 10.), (0., 10.)), zone_footprint=frozenset({(1, 1)}),
        zone_preview=frozenset({(2, 2)}), pending_track=((0., 0., 0.), (40., 0., 0.)), track_drag=(5., 5., 0.)))
    scene.sync(CAMERA, 640, 480)
    assert scene.zone_draws and scene.feature_draws
    assert (doc.preview_bytes, tuple(doc.pending_operations), doc.history.labels) == before
    saved = doc.save(tmp_path / "saved.ted")
    assert saved.written and (tmp_path / "saved.ted").read_bytes() == doc.original_bytes
    assert doc.history.labels == before[2]
    scene.clear()


def test_gl_feature_vertices_match_d3d_rows(app, feature_map):
    from tededit.ui.terrain3d import Terrain3DView, rgb_rows
    doc, _ = feature_map
    view = Terrain3DView()
    view.set_model(doc.to_model()); view.set_document(doc)
    rows = ov.feature_overlay_lines(FeatureOverlays(track_drag=(5., 5., 0.)))
    converted = rgb_rows(rows)
    assert converted.shape == (len(rows), 6) and np.allclose(converted[:, 3:], (1., 1., 0.))   # yellow
    view.set_feature_overlays(FeatureOverlays(track_drag=(5., 5., 0.)))
    assert len(view.feature_overlay_vertices()) == len(rows)
    view._zone_dirty = False
    view.set_zones(doc.zones, 0, True)
    assert view._zone_dirty and len(view.feature_overlay_vertices()) == len(rows) + 6 * len(
        [z for z in doc.zones if z.centre is not None])
    view.set_zones(doc.zones, 0, True)                       # unchanged: no rebuild requested
    view._zone_dirty = False
    view.set_zones(doc.zones, 0, True)
    assert not view._zone_dirty
    view.cleanup(); view.deleteLater(); app.processEvents()



def test_gl_feature_rows_rebuild_on_change_not_per_frame(app, feature_map, monkeypatch):
    # The GL view keeps its feature rows across frames, as the Direct3D scene
    # keeps its line mesh: the zone centres cost ~8 ms on a 96-zone map.
    from tededit.ui import terrain3d
    doc, _ = feature_map
    view = terrain3d.Terrain3DView()
    view.set_model(doc.to_model()); view.set_document(doc)
    view.set_zones(doc.zones, 0, True)
    builds = []
    original = ov.zone_centre_lines
    monkeypatch.setattr(ov, "zone_centre_lines", lambda *a, **k: builds.append(1) or original(*a, **k))
    first = view.feature_overlay_vertices()
    assert view.feature_overlay_vertices() is first and len(builds) == 1      # frames reuse the rows
    view.set_feature_overlays(FeatureOverlays(track_drag=(5., 5., 0.)))
    assert len(view.feature_overlay_vertices()) > len(first) and len(builds) == 2
    view.set_zones(doc.zones, -1, True)               # the centres ignore the selection (the tint shows it)
    view.feature_overlay_vertices()
    assert len(builds) == 2
    view.set_model(doc.to_model())                    # new heights re-drape the centres
    view.feature_overlay_vertices()
    assert len(builds) == 3
    view.set_zones(doc.zones, -1, False)
    assert len(view.feature_overlay_vertices()) == len(ov.feature_overlay_lines(
        FeatureOverlays(track_drag=(5., 5., 0.)))) and len(builds) == 3
    view.cleanup(); view.deleteLater(); app.processEvents()


# Phase 5 M1: the cinematic overlay (paths, markers, the selected and dragged marker).

def _replace_state(state, **changes):
    from dataclasses import replace
    return replace(state, **changes)


def test_cinematic_overlay_lines_colours_and_box():
    from tededit.ui.viewport_input import CinematicOverlays
    state = CinematicOverlays(camera=(10., 10., 50.), target=(40., 10., 0.),
                              camera_path=(((10., 10., 50.), (20., 10., 50.), (30., 10., 50.)),),
                              target_path=(((40., 10., 0.), (50., 10., 0.)), ((70., 10., 0.), (80., 10., 0.))),
                              keys=((0, 0, (10., 10., 50.)), (0, 1, (30., 10., 50.)), (1, 0, (40., 10., 0.))),
                              selected=(0, 1), drag=None, event=(60., 60., 0.))
    rows = ov.cinematic_overlay_lines(state, SimpleNamespace(heights=np.zeros((8, 8), np.float32)))
    found = colours(rows)
    assert (found == ov.CAMERA_PATH).sum() == 4 + 2 * 4          # two segments plus two key crosses
    assert (found == ov.TARGET_PATH).sum() == 2 + 2 + 4           # two broken runs plus one key cross
    assert (found == ov.GREEN).sum() == 2 * 5                     # a drop line per key and per current marker
    assert (found == ov.MAGENTA).sum() == 2                       # the camera-to-target line
    assert (found == ov.YELLOW).sum() == 8                        # two current-marker crosses
    assert (found == ov.ORANGE).sum() == 6                        # the Move destination cross and flag
    assert (found == ov.WHITE).sum() == 24                        # one wire box: the selected key only
    box = rows[found == ov.WHITE, :3]
    assert box.min(axis=0) == pytest.approx((24., 4., 44.)) and box.max(axis=0) == pytest.approx((36., 16., 56.))
    dragged = ov.cinematic_overlay_lines(_replace_state(state, selected=None, drag=(5., 5., 5.)))
    assert (colours(dragged) == ov.WHITE).sum() == 24             # the dragged marker's box
    assert ov.cinematic_overlay_lines(CinematicOverlays()).shape == (0, 6)


def test_gl_cinematic_rows_rebuild_on_change_not_per_frame(app, feature_map, monkeypatch):
    from tededit.ui import terrain3d
    from tededit.ui.viewport_input import CinematicOverlays
    doc, _ = feature_map
    view = terrain3d.Terrain3DView()
    view.set_model(doc.to_model()); view.set_document(doc)
    builds = []
    paths, markers = ov.cinematic_path_lines, ov.cinematic_marker_lines
    monkeypatch.setattr(ov, "cinematic_path_lines", lambda *a, **k: builds.append("paths") or paths(*a, **k))
    monkeypatch.setattr(ov, "cinematic_marker_lines", lambda *a, **k: builds.append("markers") or markers(*a, **k))
    first = view.feature_overlay_vertices()
    assert view.feature_overlay_vertices() is first and builds == ["paths"]
    state = CinematicOverlays(camera=(10., 10., 50.), target=(40., 10., 0.), keys=((0, 0, (10., 10., 50.)),))
    view.set_cinematic_overlays(state)
    rows, marks = view.feature_overlay_vertices(), view.cinematic_marker_vertices()
    assert len(rows) == len(first) + len(paths(state)) and len(marks) == len(markers(state))
    assert builds == ["paths", "paths", "markers"]
    view.set_cinematic_overlays(state)                           # unchanged: no rebuild
    assert view.feature_overlay_vertices() is rows and view.cinematic_marker_vertices() is marks
    # A frame change moves the markers and leaves the path rows alone (Decision 5).
    view.set_cinematic_overlays(_replace_state(state, camera=(12., 10., 50.)))
    assert view.feature_overlay_vertices() is rows and view.cinematic_marker_vertices() is not marks
    assert builds == ["paths", "paths", "markers", "markers"]
    view.cleanup(); view.deleteLater(); app.processEvents()


def test_d3d_overlay_scene_draws_cinematic_lines(monkeypatch):
    from tededit.ui.viewport_input import CinematicOverlays
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_feature_overlays(FeatureOverlays())
    scene.set_cinematic_overlays(CinematicOverlays(camera=(10., 10., 50.), target=(40., 10., 0.)))
    scene.sync(CAMERA, 640, 480)
    [lines] = scene.feature_draws
    assert lines[8] == TOPOLOGY_LINES and lines[3] == 1 + 1 + 2 + 2 + 1   # drops, crosses and the sight line
    meshes = len(renderer.prim_meshes)
    scene.sync(CAMERA, 640, 480)
    assert len(renderer.prim_meshes) == meshes                              # never rebuilt per frame
    scene.set_cinematic_overlays(CinematicOverlays(camera=(10., 10., 50.), target=(40., 10., 0.),
                                                   keys=((0, 0, (10., 10., 50.)),)))
    scene.sync(CAMERA, 640, 480)
    paths, markers = scene.feature_draws
    assert paths[3] == 1 + 2 and markers[3] == 7                            # a drop line and cross per key
    scene.set_cinematic_overlays(CinematicOverlays(camera=(12., 10., 50.), target=(40., 10., 0.),
                                                   keys=((0, 0, (10., 10., 50.)),)))
    scene.sync(CAMERA, 640, 480)
    assert scene.feature_draws[0][1] == paths[1] and scene.feature_draws[1][1] != markers[1]   # the frame moved
    scene.set_cinematic_overlays(CinematicOverlays())
    scene.sync(CAMERA, 640, 480)
    assert scene.feature_draws == []
    scene.clear()


def test_legacy_2d_seed_and_drag(make_window, app):
    """Decision 13: the Legacy 2D view seeds and drags cinematic markers with
    the Cinematics tool through the shared router."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from editing_helpers import object_map
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers
    assert hub.session_controller.set("tool", "Cinematics")
    hub.registry.run("cinematic.new")
    tec = hub.session.cinematic_document
    view = window.view
    app.processEvents()

    def at(gx, gy):
        scene = view.grid_to_scene(gx, gy)
        view.centerOn(scene)
        app.processEvents()
        return view.mapFromScene(scene)

    map_before = (doc.preview_bytes, doc.history.labels, doc.dirty)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=at(10, 10))
    app.processEvents()
    # The click lands on the nearest pixel, within a world unit of grid cell (10, 10).
    assert tec.key(0, 0).position == pytest.approx((200., 200., 50.), abs=1.)
    assert tec.key(1, 0).position == pytest.approx((200., 250., 0.), abs=1.)
    assert len(view.cinematic_key_markers) == 2 and len(tec._undo) == 1
    start = at(10, 10)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    moved = QPointF(start) + QPointF(10, 0)
    view.object_input.move(QMouseEvent(QMouseEvent.Type.MouseMove, moved, moved, Qt.NoButton, Qt.LeftButton,
                                       Qt.NoModifier))
    assert hub.cinematics.drag is not None and view._cinematic_drag_item is not None
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(10, 0))
    app.processEvents()
    assert len(tec._undo) == 2 and tec.key(0, 0).position[0] > 205.
    assert view._cinematic_drag_item is None
    assert (doc.preview_bytes, doc.history.labels, doc.dirty) == map_before


def test_shape_surface_mesh_drapes_predicted_heights_and_skips_untouched_cells():
    from tededit import shaping
    hs = 25 / 512
    heights = np.zeros((33, 41), dtype=np.int16)
    spec = shaping.RampSpec((200.0, 320.0), (600.0, 320.0), 120.0, 40.0, "linear", 0.0, 40.0)
    window = shaping.ramp_window(spec, heights.shape)
    new, _ = shaping.blend(heights[window.rows, window.cols], window, hs)
    surface = shaping.predicted_surface(window, new, hs)
    vertices, indices = ov.shape_surface_mesh(surface)
    assert len(vertices) % 4 == 0 and len(indices) == len(vertices) // 4 * 6
    # Oracle: every vertex sits ZONE_LIFT above blend's predicted height at
    # its grid vertex.
    for x, y, z in vertices[:, :3]:
        iy, ix = int(round(y / 20)), int(round(x / 20))
        expected = float(new[iy - window.rows.start, ix - window.cols.start]) * hs + ov.ZONE_LIFT
        assert z == pytest.approx(expected, abs=1e-4)
    assert (colours(vertices) >> 24 == round(ov.SHAPE_SURFACE_ALPHA * 255)).all()
    # A cell whose four corners the ramp leaves alone is not drawn.
    quads = vertices[:, :2].reshape(-1, 4, 2)
    touched = window.weight > 0
    for quad in quads:
        corners = {(int(round(y / 20)) - window.rows.start, int(round(x / 20)) - window.cols.start) for x, y in quad}
        assert any(touched[r, c] for r, c in corners)
    assert ov.shape_surface_mesh(None)[0].shape == (0, 6)


def test_shape_surface_scene_draw_rebuilds_only_for_a_new_surface(monkeypatch):
    from tededit import shaping
    scene, renderer, _ = overlay_scene(monkeypatch)
    hs = 25 / 512
    spec = shaping.RampSpec((100.0, 200.0), (500.0, 200.0), 120.0, 40.0, "linear", 0.0, 40.0)
    window = shaping.ramp_window(spec, (40, 40))
    new, _ = shaping.blend(np.zeros(window.weight.shape, np.int16), window, hs)
    surface = shaping.predicted_surface(window, new, hs)
    state = FeatureOverlays(shape=shaping.ShapeOverlay(outline=shaping.ramp_outline(spec), surface=surface))
    scene.set_feature_overlays(state)
    scene.sync(CAMERA, 640, 480)
    [draw] = scene.zone_draws
    assert draw[8] == TOPOLOGY_TRIANGLES and draw[3] == len(ov.shape_surface_mesh(surface)[1]) // 3
    meshes = len(renderer.prim_meshes)
    scene.set_feature_overlays(FeatureOverlays(shape=shaping.ShapeOverlay(outline=state.shape.outline,
                                                                           steep=((0.0, 0.0),), surface=surface)))
    scene.sync(CAMERA, 640, 480)
    assert scene.zone_draws[0][1] == draw[1]          # the same surface: no rebuild
    scene.set_feature_overlays(FeatureOverlays())
    scene.sync(CAMERA, 640, 480)
    assert scene.zone_draws == []
    assert len(renderer.prim_meshes) >= meshes
    scene.clear()


def test_shape_surface_scene_draw_is_an_xray_and_the_zone_tint_is_not(monkeypatch):
    # Re-review 3: a lowering preview sits under the terrain, so the surface
    # draws with no depth test and no depth write (after BeginPass, so the
    # effect cannot turn them back on); the zone tint keeps the depth test.
    from tededit import shaping
    from tededit.d3d.prims import RS
    scene, renderer, _ = overlay_scene(monkeypatch)
    hs = 25 / 512
    spec = shaping.RampSpec((100.0, 200.0), (500.0, 200.0), 120.0, 40.0, "linear", 0.0, -40.0)   # a lowering ramp
    window = shaping.ramp_window(spec, (40, 40))
    new, _ = shaping.blend(np.zeros(window.weight.shape, np.int16), window, hs)
    surface = shaping.predicted_surface(window, new, hs)
    scene.set_zones((zone([(1, 1)]),), 0, True)
    scene.set_feature_overlays(FeatureOverlays(shape=shaping.ShapeOverlay(outline=shaping.ramp_outline(spec),
                                                                          surface=surface)))
    scene.sync(CAMERA, 640, 480)
    tint, shape = scene.zone_draws
    assert tint[5:7] == (scene_module.PRESET_SELECTION, scene_module.PRESET_BLOB_AFTER)
    assert shape[5:7] == (scene_module.PRESET_SELECTION, scene_module.PRESET_SHAPE_XRAY_AFTER)
    states = {(kind, state): value for kind, _, state, value in renderer.state_presets[shape[6]]}
    render = {state: value for (kind, state), value in states.items() if kind == ov.STATE_RENDER}
    assert render[RS["ZENABLE"]] == 0 and render[RS["ZWRITEENABLE"]] == 0 and render[RS["ZFUNC"]] == 8
    # Otherwise the blob's after-pass states: unfogged and unlit.
    assert render[RS["FOGENABLE"]] == 0 and render[RS["LIGHTING"]] == 0
    assert RS["ZENABLE"] not in {state for kind, _, state, _ in renderer.state_presets[tint[6]]}
    assert (colours(renderer.prim_meshes[shape[1]][0].view(np.float32).reshape(-1, 6)) >> 24
            == round(ov.SHAPE_SURFACE_ALPHA * 255)).all() and ov.SHAPE_SURFACE_ALPHA < 0.35
    scene.clear()
