"""Renderer selection and the native view's editor contract without a GPU."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtWidgets import QWidget

from tededit.d3d import renderer
from tededit.d3d.overlays import FocusRings
from tededit.ui import main_window
from tededit.ui.d3d_view import D3DTerrainView
from test_ui_smoke import app, isolated_settings, synthetic_model


class StubTerrainView(QWidget):
    """The smallest 3D view MainWindow accepts in place of a real renderer."""

    def set_focus_rings(self, rings: FocusRings | None) -> None:
        pass  # MainWindow hands every new 3D view the layer focus rings


def test_renderer_default_and_missing_dll_fallback(app, monkeypatch):
    monkeypatch.setattr(main_window, "_create_opengl_terrain_view", StubTerrainView)
    monkeypatch.setattr(renderer, "DLL_PATH", Path("missing-phase0-tedrender.dll"))
    window = main_window.MainWindow()
    assert window.settings.value("terrainRenderer", "OpenGL") == "OpenGL"
    assert window.renderer_actions["OpenGL"].isChecked()
    window.renderer_actions["Direct3D9"].trigger()
    window.view_host.show_workspace("3d")
    assert not isinstance(window.terrain_view, D3DTerrainView)
    assert "OpenGL (approximate)" in window.statusBar().currentMessage()
    assert "missing" in window.statusBar().currentMessage()
    window.close()


def test_renderer_non_windows_platform_falls_back(app, monkeypatch):
    monkeypatch.setattr(renderer, "load_dll", lambda: object())
    monkeypatch.setattr(main_window, "_create_opengl_terrain_view", StubTerrainView)
    window = main_window.MainWindow()
    window.set_terrain_renderer("Direct3D9")
    window.view_host.show_workspace("3d")
    assert "windows platform" in window.statusBar().currentMessage()
    assert "offscreen" in window.statusBar().currentMessage()
    window.close()


def test_renderer_selects_d3d_when_dll_loads_on_windows(app, monkeypatch):
    from PySide6.QtGui import QGuiApplication
    monkeypatch.setattr(renderer, "load_dll", lambda: object())
    monkeypatch.setattr(QGuiApplication, "platformName", lambda: "windows")
    window = main_window.MainWindow()
    window.set_terrain_renderer("Direct3D9")
    view = main_window.create_terrain_view(window)
    assert isinstance(view, D3DTerrainView) and view.renderer is None
    view.close()
    window.close()


def test_switch_replaces_existing_widget_and_preserves_tab(app, monkeypatch):
    class FakeView(StubTerrainView):
        def cleanup(self):
            self.cleaned = True
    monkeypatch.setattr(main_window, "create_terrain_view", FakeView)
    window = main_window.MainWindow()
    window.view_host.show_workspace("3d")
    original = window.terrain_view
    window.view_host.show_workspace("2d")
    window.renderer_actions["Direct3D9"].trigger()
    assert original.cleaned
    assert window.terrain_view is not original
    assert window.view_host.page("3d") is window.view_host.shortcut_owner()
    assert window.view_host.widget_3d() is window.terrain_view
    assert window.view_host.current_workspace() == "2d"
    assert window.settings.value("terrainRenderer") == "Direct3D9"
    window.close()


def test_native_view_exposes_all_mainwindow_terrain_methods(app):
    tree = ast.parse(Path(main_window.__file__).read_text(encoding="utf-8-sig"))
    methods = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute)
               and isinstance(node.func.value, ast.Attribute)
               and isinstance(node.func.value.value, ast.Name)
               and node.func.value.value.id == "self" and node.func.value.attr == "terrain_view"}
    methods.update(("set_features", "set_tracks", "set_cinematic_camera", "reset_camera",
                    "cleanup", "reset_map_camera", "set_game_data", "set_document"))
    view = D3DTerrainView()
    assert all(callable(getattr(view, name, None)) for name in methods)
    assert hasattr(view, "failed") and hasattr(view, "message")
    # All unimplemented Phase 0 inputs accept the application's signatures.
    view.set_features(None, multiply=None, additive=None)
    view.set_tracks((), {}, True, 0.5)
    view.set_decals((), True, 0.5)
    view.set_overlay(None, 0.5)
    view.set_show_objects(False)
    view.set_show_light(False)
    view.set_cinematic_camera(None)
    view.set_model(synthetic_model())
    view.set_textures({})
    view.set_texture_bytes({0: b"raw DDS"})
    view.cleanup()
    assert view.renderer is None
    view.close()


def test_native_map_camera_resets_and_keeps_orbit_pose_during_edits(app, monkeypatch):
    from tededit.d3d.camera import EditorCamera
    from tededit.ui import d3d_view
    saved = EditorCamera((10, 20, 30), 34, 70, 460)
    monkeypatch.setattr(d3d_view, "map_camera", lambda document: saved)
    view = D3DTerrainView()
    view.set_model(synthetic_model())
    view.set_document(object())
    assert view.camera.pitch_deg == 34 and view.camera.yaw_deg == 70
    pose = view.camera
    pose.pitch_deg = 60
    view.camera = pose
    assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg
    pose = view.camera
    pose.target[0] = 999
    view.camera = pose
    assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg
    view.set_model(synthetic_model())
    assert view.camera.pitch_deg == 60
    view.reset_map_camera()
    assert view.camera.pitch_deg == 34
    np.testing.assert_allclose(view.camera.target, (10, 20, 30))
    np.testing.assert_allclose(saved.target, (10, 20, 30))
    view.close()


def test_shader_reload_reports_error_and_keeps_draw_list(app):
    from tededit.d3d.scene import TERRAIN_EFFECT
    from test_d3d_scene import prepared_scene
    scene, camera = prepared_scene()
    view = D3DTerrainView()
    view._scene = scene
    view.draw_list = scene.draws
    original = list(view.draw_list)
    messages = []
    view.message.connect(messages.append)
    scene.effects.data = b"invalid"
    view._reload_effect(TERRAIN_EFFECT)
    assert view.draw_list == original
    assert "keeping previous" in messages[-1] and "D3DXCreateEffect" in messages[-1]
    scene.effects.data = b"fixed effect"
    view._reload_effect(TERRAIN_EFFECT)
    assert view.draw_list != original and "Reloaded" in messages[-1]
    view.close()


def test_native_view_feeds_decals_tracks_and_prim_textures(app):
    from dataclasses import replace
    from tededit.d3d.prim_scene import ATLAS_KEY
    from tededit.d3d.prims import DECAL_ATLAS
    from tededit.features import DecalInfo
    from test_d3d_scene import prepared_scene
    scene, camera = prepared_scene()
    view = D3DTerrainView()
    decals = (DecalInfo((60., 60., 0.), 0., (25., 25.), 0, 1., (0, 0)),)
    model = replace(synthetic_model(), decals=decals)
    assert view.raw_texture_names(model, None)[ATLAS_KEY] == DECAL_ATLAS
    view.set_decals(decals, True, 0.5)
    view.set_tracks((), {}, False, 1.0)
    prims = []
    class Prims:
        water_track_draws = []
        effect_names = ()
        failures = []
        draws = [("prim",)]
        def __getattr__(self, name):
            return lambda *args: prims.append((name, args))
    view._scene, view._prims = scene, Prims()
    view.set_texture_bytes({1: b"raw texture", ATLAS_KEY: b"atlas"})
    assert scene._texture_bytes == {1: b"raw texture"}
    assert ("set_texture_bytes", ({1: b"raw texture", ATLAS_KEY: b"atlas"},)) in prims
    view.set_decals(decals, False, 1.0)
    assert ("set_decals", (decals, False, 1.0)) in prims
    assert view._scene_draws()[-1] == ("prim",) and view._scene_draws()[:-1] == scene.draws
    view._scene = view._prims = None
    view.close()


def test_prim_failure_keeps_terrain_drawing(app):
    from test_d3d_scene import prepared_scene
    scene, camera = prepared_scene()
    view = D3DTerrainView()
    class Prims:
        water_track_draws = []
        effect_names = ()
        failures = []
        draws = []
        def set_lighting(self, lighting):
            assert lighting is scene.lighting
        def sync(self, *args):
            raise ValueError("Decal mode 0 exceeds 65536 vertices")
    view._scene, view._prims = scene, Prims()
    view._textures_delivered = True
    messages = []
    view.message.connect(messages.append)
    view._sync_scene(None)
    assert view.draw_list == scene.draws and view.draw_list
    assert "Decals and tracks not drawn" in messages[-1]
    view._scene = view._prims = None
    view.close()


def test_native_view_routes_water_textures_toggle_and_failures(app, monkeypatch):
    from tededit.ui import d3d_view
    from test_d3d_scene import prepared_scene
    scene, camera = prepared_scene()
    view = D3DTerrainView()
    monkeypatch.setattr(d3d_view, "water_texture_names", lambda document: {("water", "bump_high"): "W_Bump.tga"})
    assert view.raw_texture_names(synthetic_model(), object())[("water", "bump_high")] == "W_Bump.tga"
    calls = []
    class Water:
        effect_names = ("TerrainWater.fx",)
        failures = []
        draws = [("water",)]
        def __getattr__(self, name):
            return lambda *args: calls.append((name, args))
    view._scene, view._water = scene, Water()
    view.set_texture_bytes({1: b"raw texture", ("water", "bump_high"): b"bump"})
    assert scene._texture_bytes == {1: b"raw texture"}
    assert ("set_texture_bytes", ({1: b"raw texture", ("water", "bump_high"): b"bump"},)) in calls
    view.set_show_water(False)
    assert ("set_visible", (False,)) in calls and view._show_water is False
    assert view._scene_draws()[-1] == ("water",)
    # A failing water sync keeps the terrain drawing and reports once.
    class Broken(Water):
        def sync(self, *args):
            raise ValueError("TerrainWater.fx missing")
    view._water = Broken()
    view._textures_delivered = True
    messages = []
    view.message.connect(messages.append)
    view._sync_scene(None)
    assert ("suspend", ()) in calls
    assert "Water not drawn: TerrainWater.fx missing" in messages[-1]
    assert view.draw_list[:len(scene.draws)] == scene.draws
    view._scene = view._water = None
    view.close()


def test_native_view_orders_the_sky_and_uses_the_maps_clear_colour(app):
    from tededit.d3d.sky import SKY_ASSETS_KEY
    from tededit.ui.d3d_view import DEFAULT_CLEAR
    from test_d3d_scene import prepared_scene
    scene, camera = prepared_scene()
    view = D3DTerrainView()
    calls = []
    class Sky:
        effect_names = ("Skydome.fx",)
        failures = []
        background_draws, opaque_draws, transparent_draws = [("background",)], [("dome",)], [("sun",)]
        clear_colour = (.7, .73, .85)
        def __getattr__(self, name):
            return lambda *args: calls.append((name, args))
    class Water:
        effect_names = ()
        failures = []
        draws = [("water",)]
        suspended = False
        def __getattr__(self, name):
            return lambda *args: None
    view._scene, view._sky, view._water = scene, Sky(), Water()
    view._model = synthetic_model()  # land: the sky shares the terrain's lighting
    assets = object()
    view.set_texture_bytes({1: b"raw texture", SKY_ASSETS_KEY: assets})
    assert scene._texture_bytes == {1: b"raw texture"}
    assert ("set_texture_bytes", ({1: b"raw texture", SKY_ASSETS_KEY: assets},)) in calls
    assert view.clear_colour == DEFAULT_CLEAR
    view._sync_scene(None)
    assert view.clear_colour == (.7, .73, .85)
    assert ("set_lighting", (scene.lighting,)) in calls
    assert view.draw_list == [("background",)] + scene.draws + [("dome",), ("water",), ("sun",)]
    # A space map (no terrain) never keeps the previous land map's lighting.
    view._model = SimpleNamespace(heights=None)
    view._sync_sky()
    assert calls[-2] == ("set_lighting", (None,))
    view._model = synthetic_model()
    # A failing sky keeps everything else drawing and reports it.
    class Broken(Sky):
        def sync(self, *args):
            raise ValueError("Skydome.fx missing")
    view._sky = Broken()
    view._textures_delivered = True
    messages = []
    view.message.connect(messages.append)
    view._sync_scene(None)
    assert "Sky not drawn: Skydome.fx missing" in messages[-1]
    assert scene.draws and set(map(tuple, scene.draws)) <= set(map(tuple, view.draw_list))
    view._scene = view._sky = view._water = None
    view.close()


def test_native_view_puts_shadows_after_the_opaque_sky_and_before_water(app):
    from test_d3d_scene import prepared_scene
    scene, _ = prepared_scene()
    view = D3DTerrainView()
    calls = []
    class Sky:
        effect_names = ()
        failures = []
        background_draws, opaque_draws, transparent_draws = [], [("dome",)], [("sun",)]
        clear_colour = None
        def __getattr__(self, name):
            return lambda *args: None
    class Water:
        effect_names = ()
        failures = []
        draws = [("water",)]
        suspended = False
        def __getattr__(self, name):
            return lambda *args: None
    class Objects:
        effect_names = ()
        status = []
        background_draws, opaque_draws, transparent_draws = [], [("house",)], [("tree",)]
        shadow_draws = [("volume",)]
        silhouette_draws = []
        def set_shadows(self, value):
            calls.append(("objects shadows", value))
        def __getattr__(self, name):
            return lambda *args: None
    class Shadows:
        effect_names = ("StencilDarken",)
        failures = ["Soft shadows unavailable; drawing hard shadows"]
        def draws(self, volumes):
            return [("darken", len(volumes))]
        def set_soft(self, soft):
            calls.append(("soft", soft))
        def __getattr__(self, name):
            return lambda *args: calls.append((name, args))
    view._scene, view._sky, view._water, view._objects, view._shadows = scene, Sky(), Water(), Objects(), Shadows()
    view._model = synthetic_model()
    view._object_assets = object()
    messages = []
    view.message.connect(messages.append)
    view._sync_scene(None)
    assert view.draw_list == scene.draws + [("house",), ("dome",), ("volume",), ("darken", 1), ("water",),
                                            ("sun",), ("tree",)]
    assert ("sync", ()) in calls and ("objects shadows", True) in calls
    assert "drawing hard shadows" in messages[-1]
    # The Layers dock's toggles reach both scenes; space maps never cast.
    view.set_show_shadows(False, True)
    assert calls[-2:] == [("objects shadows", False), ("soft", True)]
    view.set_show_shadows(True)
    view._model = SimpleNamespace(heights=None)
    assert not view._shadows_drawn()
    view._scene = view._sky = view._water = view._objects = view._shadows = None
    view.close()


def test_native_view_ends_with_heat_and_bloom_and_follows_the_layers(app):
    from test_d3d_scene import prepared_scene
    scene, _ = prepared_scene()
    view = D3DTerrainView()
    calls = []
    class Objects:
        effect_names = ()
        status = []
        background_draws, opaque_draws, transparent_draws, shadow_draws = [], [("house",)], [("tree",)], []
        heat_draws = [("bacta",)]
        silhouette_draws = []
        def __getattr__(self, name):
            return lambda *args: None
    class Post:
        effect_names = ("SceneHeat",)
        failures = ["Bloom unavailable (SceneBloom: no ps_1_3)"]
        def draws(self, heat_draws=()):
            return [("post", tuple(heat_draws))]
        def sync(self, width, height):
            calls.append(("sync", width, height))
        def __getattr__(self, name):
            return lambda *args: calls.append((name, args))
    view._scene, view._objects, view._post = scene, Objects(), Post()
    view._model = synthetic_model()
    view._textures_delivered = True
    messages = []
    view.message.connect(messages.append)
    view._sync_scene(None)
    assert view.draw_list[-3:] == [("house",), ("tree",), ("post", (("bacta",),))]
    assert any(c[0] == "sync" for c in calls) and "Bloom unavailable" in messages[-1]
    # The Layers dock's Heat and Bloom (the editor's View defaults: on, off).
    assert (view._heat, view._bloom) == (True, False)
    view.set_post(False, True)
    assert calls[-2:] == [("set_heat", (False,)), ("set_bloom", (True,))]
    view._scene = view._objects = view._post = None
    view.close()


def test_native_view_places_the_overlays_and_follows_the_tool(app):
    from test_d3d_scene import prepared_scene
    scene, _ = prepared_scene()
    view = D3DTerrainView()
    calls = []
    class Objects:
        effect_names = ()
        status = []
        background_draws, opaque_draws, transparent_draws = [], [("house",)], [("tree",)]
        shadow_draws, heat_draws = [], []
        silhouette_draws = []
        def object_boxes(self, ids=None, select=False):
            return {7: np.array(((1., 2., 3.), (4., 5., 6.)))}
        def __getattr__(self, name):
            return lambda *args: None
    class Prims:
        water_track_draws = []
        effect_names = ()
        failures = []
        draws = [("ribbon",)]
        def __getattr__(self, name):
            return lambda *args, **kwargs: calls.append((name, args))
    class Overlays:
        effect_names = ("TerrainPassability",)
        failures = ["Overlay texture editor_select_overlay.tga missing; drawing white"]
        terrain_draws, brush_draws, selection_draws, boundary_draws = [("pass",)], [("blob",)], [("ring",)], [("line",)]
        object_draws = zone_draws = feature_draws = []   # Phase 4 lists, empty here
        grid_draws = reference_draws = compass_draws = []   # Phase 8 M8 lists, empty here
        outside_dim_draws: list[tuple[int, ...]] = []
        ground_screen_draws: list[tuple[int, ...]] = []
        def __getattr__(self, name):
            return lambda *args, **kwargs: calls.append((name, args))
    view._scene, view._objects, view._prims, view._overlays = scene, Objects(), Prims(), Overlays()
    view._model = synthetic_model()
    view._textures_delivered = True
    messages = []
    view.message.connect(messages.append)
    view.set_selection([7])
    view._sync_scene(None)
    # The overlay terrain replaces the terrain passes; the blob follows the
    # prims, the highlight the transparent objects, the boundary closes the frame.
    assert view.draw_list == [("pass",), ("ribbon",), ("blob",), ("house",), ("tree",), ("ring",), ("line",)]
    selection = [c for c in calls if c[0] == "set_selection"][-1][1][0]
    assert len(selection) == 1 and np.asarray(selection[0][:2]).tolist() == [[1, 2, 3], [4, 5, 6]]
    assert selection[0][2] == 0. and [c for c in calls if c[0] == "set_ranges"][-1][1][0] == ()
    # A SELECTABLE type's Scale_Factor x Select_Box_Scale; the Object ranges
    # toggle (off by default) gives the rings, the map's last object first.
    view.set_object_assets(SimpleNamespace(types={
        0xABCD: SimpleNamespace(select_box=48., range_radius=240.),
        0x1234: SimpleNamespace(select_box=0., range_radius=550.)}))
    view.set_show_ranges(True)
    view._sync_scene(None)
    assert [c for c in calls if c[0] == "set_selection"][-1][1][0][0][2] == 48.
    assert [c for c in calls if c[0] == "set_ranges"][-1][1][0] == (((80, 20, 0), 550.), ((40, 60, 5), 240.))
    assert "editor_select_overlay" in messages[-1]
    # The Tracks tool hides the boundary and shows the track display; the
    # passability brush shows the overlay (DECOMPILED 0x1400a4520).
    view.set_track_selection(1, 2)
    view.set_tool("Tracks")
    assert ("set_boundary_visible", (False,)) in calls and ("set_track_tool", (True, 1, 2)) in calls
    view.set_tool("Paint passability")
    assert calls[-1] == ("set_boundary_visible", (True,)) and ("set_terrain_overlay", (True, False)) in calls
    assert view.terrain_overlay_active
    view.set_wireframe(True)
    assert calls[-1] == ("set_terrain_overlay", (True, True))
    # A cinematic capture (editing False) submits no pending shape preview:
    # neither its predicted surface (a zone draw) nor its outline lines.
    Overlays.zone_draws, Overlays.feature_draws = [("shape surface",)], [("shape outline",)]
    assert ("shape surface",) in view._scene_draws() and ("shape outline",) in view._scene_draws()
    captured = view._scene_draws(editing=False)
    assert ("shape surface",) not in captured and ("shape outline",) not in captured
    Overlays.zone_draws = Overlays.feature_draws = []
    # With no overlay terrain the game terrain draws.
    Overlays.terrain_draws = []
    view._sync_scene(None)
    assert view.draw_list[:len(scene.draws)] == scene.draws
    view._scene = view._objects = view._prims = view._overlays = None
    view.close()


def test_native_view_looks_through_the_cinematic_camera(app):
    from tededit.cinematic_eval import CinematicSample
    from tededit.d3d.camera import look_at_rh, perspective_fov_rh, prim_projection
    view = D3DTerrainView()
    orbit = view.camera
    sample = CinematicSample(camera=(100., 0., 50.), target=(100., 200., 50.), fov=40., roll=0.)
    view.set_cinematic_camera(sample)
    camera = view.view_camera
    from tededit.camera_math import same_pose
    assert camera is not orbit and same_pose(view.camera, orbit)
    eye, matrix, projection = view.camera_matrices()
    np.testing.assert_allclose(eye, (100, 0, 50))
    np.testing.assert_allclose(matrix, look_at_rh((100, 0, 50), (100, 200, 50)), atol=1e-6)
    width, height = view._pixel_size()
    np.testing.assert_allclose(projection, perspective_fov_rh(np.radians(40.), width / height, 1., 60000.))
    # The prims keep the engine's depth bias through the look-through camera.
    biased = prim_projection(camera, width, height)
    assert biased[0, 0] == projection[0, 0] and biased[3, 2] / biased[2, 2] == np.float32(1.3)
    # Roll turns the up vector about the sight line.
    view.set_cinematic_camera(CinematicSample((100., 0., 50.), (100., 200., 50.), 40., 90.))
    up = view.camera_matrices()[1][:3, 1]
    np.testing.assert_allclose(np.abs(up), (1, 0, 0), atol=1e-6)
    # A degenerate sample or clearing it restores the orbit view.
    view.set_cinematic_camera(CinematicSample((1., 1., 1.), (1., 1., 1.), 40., 0.))
    assert same_pose(view.view_camera, orbit)
    view.set_cinematic_camera(sample)
    view.set_cinematic_camera(None)
    assert same_pose(view.view_camera, orbit)
    view.close()


def test_native_view_view_fog_water_tracks_and_the_scene_clock(app, monkeypatch):
    from tededit.ui import d3d_view
    """pass49: View Fog (on) and Wireframe both turn fog off; water tracks
    follow the water and hide with it; a new map restarts the scene clock."""
    from test_d3d_scene import prepared_scene
    scene, _ = prepared_scene()
    view = D3DTerrainView()
    fog = []
    scene.set_fog_off = fog.append
    class Prims:
        effect_names = ()
        failures = []
        draws = [("ribbon",)]
        water_track_draws = [("water ribbon",)]
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    class Water:
        effect_names = ()
        failures = []
        draws = [("water",)]
        suspended = False
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    view._scene, view._prims, view._water = scene, Prims(), Water()
    view.set_show_fog(False)
    view.set_show_fog(True)
    view.set_wireframe(True)
    assert fog == [True, False, True]
    draws = view._scene_draws()
    assert draws.index(("water ribbon",)) == draws.index(("water",)) + 1
    assert draws.index(("ribbon",)) < draws.index(("water",))
    view.set_show_water(False)
    assert ("water ribbon",) not in view._scene_draws()
    view._scene = view._prims = view._water = None
    monkeypatch.setattr(d3d_view, "map_camera", lambda document: None)
    times = iter((100., 250.))
    monkeypatch.setattr(d3d_view, "monotonic", lambda: next(times))
    view.set_document(object())
    assert view._clock == 100.
    clock = view._clock
    document = view._document
    view.set_document(document)  # the same document keeps the clock
    assert view._clock == clock
    view.close()


def test_native_view_hands_the_terrain_cloud_texture_to_the_objects(app):
    from test_d3d_scene import prepared_scene
    scene, _ = prepared_scene()
    view = D3DTerrainView()
    calls = []

    class Objects:
        def __getattr__(self, name):
            return lambda *args: calls.append((name, args))
    view._scene, view._objects = scene, Objects()
    view.set_texture_bytes({1: b"raw texture", "cloud": b"clouds"})
    assert ("set_cloud_texture", (b"clouds",)) in calls
    view.set_texture_bytes({1: b"raw texture"})
    assert calls[-1] == ("set_cloud_texture", (None,))
    view._scene = view._objects = None
    view.close()


def test_native_view_waits_briefly_for_a_texture_load_before_building(app, monkeypatch):
    """expect_textures: clear-colour frames until the textures land or the
    wait runs out, so the terrain (and the water bake) is built once, not
    first with placeholders and again with the delivered textures."""
    from time import perf_counter
    from test_d3d_scene import prepared_scene
    scene, _ = prepared_scene()
    view = D3DTerrainView()
    synced = []
    monkeypatch.setattr(scene, "sync", lambda *args: synced.append(args))
    view._scene = scene
    view.set_texture_bytes({})           # a new map: nothing delivered yet
    assert not view.waiting_for_textures()
    view.expect_textures(10)             # the window started the load
    assert view.waiting_for_textures()
    view._sync_scene(None)
    assert view.draw_list == [] and synced == []
    view.set_texture_bytes({1: b"raw texture"})
    assert not view.waiting_for_textures()
    view._sync_scene(None)
    assert len(synced) == 1
    # The wait has a deadline: a slow (cold) load gets placeholders.
    view.set_texture_bytes({})
    view.expect_textures(0.01)
    assert view.waiting_for_textures()
    deadline = perf_counter() + 0.05
    while perf_counter() < deadline:
        pass
    assert not view.waiting_for_textures()
    view._sync_scene(None)
    assert len(synced) == 2
    # A failed load, or textures already delivered, means no wait at all.
    view.expect_textures(10)
    view.expect_textures(0)
    assert not view.waiting_for_textures()
    view.set_texture_bytes({1: b"raw texture"})
    view.expect_textures(10)
    assert not view.waiting_for_textures()
    view._scene = None
    view.close()


def test_native_view_announces_each_run_of_uploads(app):
    """objects_uploaded once each time the uploads of the assets set run
    out: after the assets land, and after an edit's placement and uploads
    (a task held behind them waits for the announcement)."""
    from types import SimpleNamespace
    view = D3DTerrainView()
    announced = []
    view.objects_uploaded.connect(lambda: announced.append(True))
    scene = SimpleNamespace(uploads_pending=False, set_assets=lambda assets: None)
    view._objects = scene
    view._announce_uploads()
    assert announced == []            # no assets yet: nothing to announce
    view.set_object_assets(SimpleNamespace())
    scene.uploads_pending = True       # placing
    view._announce_uploads()
    assert announced == []
    scene.uploads_pending = False
    view._announce_uploads()
    view._announce_uploads()
    assert len(announced) == 1
    scene.uploads_pending = True       # an edit: new materials to upload
    view._announce_uploads()
    scene.uploads_pending = False
    view._announce_uploads()
    assert len(announced) == 2
    view.set_object_assets(None)
    scene.uploads_pending = False
    view._announce_uploads()
    assert len(announced) == 2
    view._objects = None
    view.close()


class _UploadScene:
    """An ObjectScene stand-in that records the upload budget of each sync."""
    def __init__(self):
        self.uploads_pending, self.status, self.budgets = True, (), []

    def set_assets(self, assets):
        pass

    def set_document(self, document):
        pass

    def set_lighting(self, lighting):
        pass

    def set_shadows(self, shadows):
        pass

    def sync(self, camera, width, height, seconds=0., budget=None):
        from tededit.d3d.objects_scene import BUDGET
        self.budgets.append(BUDGET if budget is None else budget)


def _map_document():
    from tededit.document import MapDocument
    from test_objects import fx
    return MapDocument.from_bytes(fx.land_map())


FRAME = (object(), (64, 64))


def test_a_new_maps_objects_upload_with_the_arrival_budget(app):
    """A newly opened map's object materials upload ARRIVAL_UPLOAD_BUDGET a
    frame until they first run out (the real map's 70 took four frames at
    the per-frame budget, ~0.3 s more before its objects showed); an
    edit's new materials on that map keep the per-frame budget."""
    from tededit.d3d.objects_scene import BUDGET
    from tededit.ui import d3d_view
    view = D3DTerrainView()
    scene = view._objects = _UploadScene()
    view.set_document(_map_document())
    view._sync_objects(*FRAME)                  # no assets yet
    view.set_object_assets(SimpleNamespace())
    view._sync_objects(*FRAME)
    view._sync_objects(*FRAME)
    scene.uploads_pending = False
    view._sync_objects(*FRAME)                  # the last of them: announced
    scene.uploads_pending = True                # an edit's new type on the same map
    view.set_object_assets(SimpleNamespace())
    view._sync_objects(*FRAME)
    assert scene.budgets == [BUDGET] + [d3d_view.ARRIVAL_UPLOAD_BUDGET] * 3 + [BUDGET]
    view.set_document(_map_document())          # another map opened
    del scene.budgets[:]
    view._sync_objects(*FRAME)
    assert scene.budgets == [d3d_view.ARRIVAL_UPLOAD_BUDGET]
    assert d3d_view.ARRIVAL_UPLOAD_BUDGET > BUDGET
    view._objects = None
    view.close()


def test_the_upload_bookkeeping_keeps_no_replaced_document(app):
    """What marks a map's uploads done must not hold the map: a replaced
    document (and its history) stays reachable otherwise until the next map
    finishes uploading, which may be never."""
    view = D3DTerrainView()
    scene = view._objects = _UploadScene()
    first = _map_document()
    view.set_document(first)
    view.set_object_assets(SimpleNamespace())
    scene.uploads_pending = False
    view._sync_objects(*FRAME)                  # announced for the first map
    view.set_document(_map_document())
    assert not any(value is first for value in vars(view).values())
    view._objects = None
    view.close()


def test_the_previous_maps_uploads_never_end_the_next_maps_arrival(app):
    """The previous map's assets stay set after an open until the new map's
    arrive; their uploads running out then must not count as the new map's
   . Only the assets delivered
    for the open map end its arrival."""
    from tededit.ui import d3d_view
    view = D3DTerrainView()
    scene = view._objects = _UploadScene()
    view.set_document(_map_document())
    view.set_object_assets(SimpleNamespace())
    scene.uploads_pending = False
    view._sync_objects(*FRAME)                  # the first map's objects are up
    view.set_document(_map_document())
    scene.uploads_pending = True                # the old assets re-placed on the new map
    view._sync_objects(*FRAME)
    scene.uploads_pending = False
    view._sync_objects(*FRAME)                  # ...and their uploads run out
    view.set_object_assets(SimpleNamespace())   # the new map's own assets
    scene.uploads_pending = True
    del scene.budgets[:]
    view._sync_objects(*FRAME)
    assert scene.budgets == [d3d_view.ARRIVAL_UPLOAD_BUDGET]
    scene.uploads_pending = False
    view._sync_objects(*FRAME)
    scene.uploads_pending = True                # an edit afterwards
    view._sync_objects(*FRAME)
    assert scene.budgets[-1] < d3d_view.ARRIVAL_UPLOAD_BUDGET
    view._objects = None
    view.close()
