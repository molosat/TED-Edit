"""Exercise the CLI's shared setup and QImage output without a native device."""

import argparse
import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QWidget

from tededit.tools import render_capture
from test_d3d_scene import FakeRenderer
from test_ui_smoke import app


def test_capture_object_fits_model_and_releases_scene():
    from types import SimpleNamespace
    from test_d3d_objects import ObjectRenderer, assets_for
    assets = assets_for(names=('HOUSE',))
    class Capture(ObjectRenderer):
        def capture(self, width, height, draws, clear):
            assert width == height == 192 and draws
            self.captured = True
            return np.zeros((height, width, 4), dtype=np.uint8)
    renderer = Capture()
    effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=name.encode()))
    images = render_capture.capture_object(renderer, effects, assets, 'HOUSE', [(192, 90), (192, 180)])
    assert len(images) == 2
    assert all(image.shape == (192, 192, 4) and (image[..., 3] == 255).all() for image in images)
    assert renderer.captured
    for kind, resources in (('effect', renderer.effects), ('mesh', renderer.meshes),
                            ('texture', renderer.textures), ('block', renderer.blocks)):
        assert set(resources) <= {resource for released_kind, resource in renderer.released if released_kind == kind}


class StubPost:
    """PostScene's interface: the tail is a marker after the scene's draws."""
    calls = []
    failures = []

    def __init__(self, *args):
        pass

    def set_heat(self, on):
        StubPost.calls.append(("heat", on))

    def set_bloom(self, on):
        StubPost.calls.append(("bloom", on))

    def set_heat_debug(self, on):
        StubPost.calls.append(("heat_debug", on))

    def set_lighting(self, lighting):
        pass

    def sync(self, width, height):
        StubPost.calls.append(("sync", width, height))

    def draws(self, heat_draws=()):
        return [("post", tuple(heat_draws))]


@pytest.fixture(autouse=True)
def stub_post(monkeypatch):
    StubPost.calls = []
    monkeypatch.setattr(render_capture, "PostScene", StubPost)


def test_capture_scene_ends_with_heat_and_bloom_and_their_flags():
    from types import SimpleNamespace
    from tededit.d3d.camera import EditorCamera
    from test_ui_smoke import synthetic_model
    captured = []
    class Capture(FakeRenderer):
        def capture(self, width, height, draws, clear=(0.12, 0.16, 0.20)):
            captured[:] = draws
            return np.zeros((height, width, 4), dtype=np.uint8)
    effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect"))
    camera = EditorCamera((50, 60, 7), 34, 70, 460)
    render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera, 64, 48,
                                 prims=False, water=False, sky=False)
    assert captured[-1] == ("post", ()) and StubPost.calls == [("heat", True), ("bloom", False),
                                                                 ("heat_debug", False), ("sync", 64, 48)]
    StubPost.calls = []
    render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera, 64, 48,
                                 prims=False, water=False, sky=False, heat=False, bloom=True)
    assert StubPost.calls[:2] == [("heat", False), ("bloom", True)]
    StubPost.calls = []
    render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera, 64, 48,
                                 prims=False, water=False, sky=False, heat=False)
    assert StubPost.calls == [] and ("post", ()) not in captured
    render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera, 64, 48,
                                 prims=False, water=False, sky=False, heat_debug=True)
    assert ("heat_debug", True) in StubPost.calls


def test_capture_uses_shared_scene_on_hidden_widget(app, monkeypatch, tmp_path):
    from test_ui_smoke import synthetic_model
    root = tmp_path / "game"
    shader = root / "Data/Art/Shaders/Terrain/TerrainRenderBump.fxo"
    shader.parent.mkdir(parents=True)
    shader.write_bytes(b"effect")
    texture = root / "Data/Art/Textures/texture1.dds"
    texture.parent.mkdir(parents=True)
    texture.write_bytes(b"raw texture")
    source = tmp_path / "map.ted"
    source.write_bytes(b"synthetic input")
    dll = tmp_path / "tedrender.dll"
    dll.write_bytes(b"only existence is needed for the fake")
    output = tmp_path / "out.png"
    monkeypatch.setattr(render_capture, "DLL_PATH", dll)
    monkeypatch.setattr(QApplication, "platformName", lambda *args: "windows")
    model = synthetic_model()
    document = type("Document", (), {"to_model": lambda self: model})()
    monkeypatch.setattr(render_capture.MapDocument, "from_bytes", lambda *args, **options: document)
    widgets, renderers = [], []
    class HiddenWidget(QWidget):
        def __init__(self):
            super().__init__()
            widgets.append(self)
        def show(self):
            pytest.fail("Capture must not show its device window")
    class CaptureRenderer(FakeRenderer):
        def __init__(self, hwnd, width, height):
            super().__init__()
            renderers.append(self)
            assert hwnd and width == 80 and height == 60
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.closed = True
        def capture(self, width, height, draws, clear=(0.12, 0.16, 0.20)):
            assert draws and not widgets[0].isVisible()
            return np.full((height, width, 4), (10, 20, 30, 255), dtype=np.uint8)
    monkeypatch.setattr(render_capture, "QWidget", HiddenWidget)
    monkeypatch.setattr(render_capture, "Renderer", CaptureRenderer)
    assert render_capture.main([str(source), "--game", str(root), "--out", str(output),
        "--width", "80", "--height", "60", "--camera", "34,70,50,60,7,460", "--fov", "55"]) == 0
    image = QImage(str(output))
    assert image.width() == 80 and image.height() == 60
    assert image.pixelColor(0, 0).getRgb() == (10, 20, 30, 255)
    assert renderers[0].closed and not widgets[0].isVisible()
    assert any(key == "WORLDVIEWPROJECTION" for effect, key in renderers[0].values)


def test_capture_also_without_particles_draws_the_loaded_scene_twice(app, monkeypatch, tmp_path):
    """`--also-no-particles PNG` draws the second frame from the same device, assets and camera,
    with `particles=None` and every other option equal, and writes both PNGs."""
    from test_ui_smoke import synthetic_model
    root = tmp_path / "game"
    (root / "Data/Art/Shaders/Terrain").mkdir(parents=True)
    (root / "Data/Art/Shaders/Terrain/TerrainRenderBump.fxo").write_bytes(b"effect")
    source = tmp_path / "map.ted"
    source.write_bytes(b"synthetic input")
    dll = tmp_path / "tedrender.dll"
    dll.write_bytes(b"fake")
    monkeypatch.setattr(render_capture, "DLL_PATH", dll)
    monkeypatch.setattr(QApplication, "platformName", lambda *args: "windows")
    model = synthetic_model()
    document = type("Document", (), {"to_model": lambda self: model})()
    monkeypatch.setattr(render_capture.MapDocument, "from_bytes", lambda *args, **options: document)
    particles = object()
    monkeypatch.setattr(render_capture, "load_particle_assets", lambda *args, **options: particles)
    monkeypatch.setattr(render_capture, "object_sources", lambda *args: ())
    monkeypatch.setattr(render_capture, "sky_sources", lambda *args: ())
    monkeypatch.setattr(render_capture, "particle_request", lambda *args: None)
    monkeypatch.setattr(render_capture, "weather_scenario_name", lambda *args: None)
    renderers = []
    class CaptureRenderer(FakeRenderer):
        def __init__(self, hwnd, width, height):
            super().__init__()
            renderers.append(self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.closed = True
    monkeypatch.setattr(render_capture, "Renderer", CaptureRenderer)
    calls = []
    def capture_scene(renderer, effects, model_, document_, textures, camera, width, height, **options):
        calls.append((renderer, effects, model_, document_, textures, camera, width, height, options))
        value = 200 if options["particles"] is None else 50
        return np.full((height, width, 4), (value, value, value, 255), dtype=np.uint8)
    monkeypatch.setattr(render_capture, "capture_scene", capture_scene)
    first, second = tmp_path / "with.png", tmp_path / "without.png"
    assert render_capture.main([str(source), "--game", str(root), "--out", str(first), "--width", "8",
                                "--height", "6", "--camera", "34,70,50,60,7,460", "--bloom",
                                "--also-no-particles", str(second)]) == 0
    assert len(calls) == 2 and len(renderers) == 1 and renderers[0].closed
    assert calls[0][8]["particles"] is particles and calls[1][8]["particles"] is None
    assert {k: v for k, v in calls[0][8].items() if k != "particles"} == \
        {k: v for k, v in calls[1][8].items() if k != "particles"}
    assert calls[0][:8] == calls[1][:8]  # the same device, effects, assets and camera
    assert calls[0][8]["bloom"] is True
    assert QImage(str(first)).pixelColor(0, 0).getRgb() == (50, 50, 50, 255)
    assert QImage(str(second)).pixelColor(0, 0).getRgb() == (200, 200, 200, 255)
    # Without the flag the scene is drawn once.
    calls.clear()
    assert render_capture.main([str(source), "--game", str(root), "--out", str(first), "--width", "8",
                                "--height", "6", "--camera", "34,70,50,60,7,460"]) == 0
    assert len(calls) == 1


def test_capture_camera_argument():
    camera = render_capture.camera_argument("34,70,50,60,7,460")
    assert camera.pitch_deg == 34 and camera.yaw_deg == 70 and camera.distance == 460
    assert render_capture.camera_argument("map") == "map"
    with pytest.raises(argparse.ArgumentTypeError, match="pitch,yaw"):
        render_capture.camera_argument("34,70,50")


def test_capture_scene_draws_prims_after_terrain():
    from dataclasses import replace
    from types import SimpleNamespace
    from tededit.d3d.camera import EditorCamera
    from tededit.d3d.prim_scene import ATLAS_KEY
    from tededit.features import DecalInfo
    from test_ui_smoke import synthetic_model
    model = replace(synthetic_model(), decals=(DecalInfo((60., 60., 0.), 0., (25., 25.), 2, 1., (0, 0)),))
    captured = []
    class Capture(FakeRenderer):
        def capture(self, width, height, draws, clear=(0.12, 0.16, 0.20)):
            captured.extend(draws)
            return np.zeros((height, width, 4), dtype=np.uint8)
    effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect"))
    textures = {1: b"raw texture", ATLAS_KEY: b"atlas"}
    camera = EditorCamera((50, 60, 7), 34, 70, 460)
    render_capture.capture_scene(Capture(), effects, model, None, textures, camera, 64, 48, heat=False)
    assert len(captured[0]) == 6 and len(captured[-1]) == 10
    terrain_only = []
    class TerrainOnly(Capture):
        def capture(self, width, height, draws, clear=(0.12, 0.16, 0.20)):
            terrain_only.extend(draws)
            return np.zeros((height, width, 4), dtype=np.uint8)
    render_capture.capture_scene(TerrainOnly(), effects, model, None, textures, camera, 64, 48, prims=False,
                                 heat=False)
    assert all(len(d) == 6 for d in terrain_only) and len(terrain_only) == len(captured) - 1


def test_capture_scene_puts_shadows_after_the_opaque_sky_and_forces_opaque_alpha(monkeypatch):
    from types import SimpleNamespace
    from tededit.d3d.camera import EditorCamera
    from test_ui_smoke import synthetic_model
    calls = []
    class Objects:
        status = []
        background_draws, opaque_draws, transparent_draws = [], [("house",)], [("tree",)]
        heat_draws, silhouette_draws = [], []
        def __init__(self, *args):
            self.shadows = None
        def set_shadows(self, value):
            self.shadows = value
            calls.append(("shadows", value))
        @property
        def shadow_draws(self):
            return [("volume",)] if self.shadows else []
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    class Shadows:
        failures = []
        def __init__(self, *args):
            pass
        def set_soft(self, soft):
            calls.append(("soft", soft))
        def draws(self, volumes):
            return [("darken",)]
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    monkeypatch.setattr(render_capture, "ObjectScene", Objects)
    monkeypatch.setattr(render_capture, "ShadowScene", Shadows)
    captured = []
    class Capture(FakeRenderer):
        def capture(self, width, height, draws, clear=(0.12, 0.16, 0.20)):
            captured[:] = draws
            return np.zeros((height, width, 4), dtype=np.uint8)
    effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect"))
    camera = EditorCamera((50, 60, 7), 34, 70, 460)
    rgba = render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera,
                                        64, 48, prims=False, water=False, sky=False, objects=object(),
                                        soft_shadows=True)
    assert (rgba[..., 3] == 255).all()
    assert captured[-5:] == [("house",), ("volume",), ("darken",), ("tree",), ("post", ())]
    assert ("shadows", True) in calls and ("soft", True) in calls
    render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera,
                                 64, 48, prims=False, water=False, sky=False, objects=object(), shadows=False)
    assert captured[-3:-1] == [("house",), ("tree",)] and calls[-1] == ("shadows", False)


def test_capture_scene_view_fog_and_water_tracks_after_the_water(monkeypatch):
    """pass49: --no-fog is View Fog off; track_type 0 tracks draw right after
    the water chunks."""
    from types import SimpleNamespace
    from tededit.d3d.camera import EditorCamera
    from test_ui_smoke import synthetic_model
    fog_off = []
    real_fog_off = render_capture.TerrainScene.set_fog_off
    def record(self, off):
        fog_off.append(off)
        return real_fog_off(self, off)
    monkeypatch.setattr(render_capture.TerrainScene, "set_fog_off", record)
    class Prims:
        failures = []
        draws, water_track_draws = [("prim",)], [("water track",)]
        def __init__(self, *args):
            pass
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    class Water(Prims):
        draws = [("water",)]
    monkeypatch.setattr(render_capture, "PrimScene", Prims)
    monkeypatch.setattr(render_capture, "WaterScene", Water)
    captured = []
    class Capture(FakeRenderer):
        def capture(self, width, height, draws, clear=(0.12, 0.16, 0.20)):
            captured[:] = draws
            return np.zeros((height, width, 4), dtype=np.uint8)
    effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect"))
    camera = EditorCamera((50, 60, 7), 34, 70, 460)
    render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera,
                                 64, 48, sky=False, heat=False)
    assert fog_off[-1] is False
    assert captured[-3:] == [("prim",), ("water",), ("water track",)]
    render_capture.capture_scene(Capture(), effects, synthetic_model(), None, {1: b"raw texture"}, camera,
                                 64, 48, sky=False, heat=False, water=False, fog=False)
    assert fog_off[-1] is True
    assert ("water track",) not in captured and captured[-1] == ("prim",)
