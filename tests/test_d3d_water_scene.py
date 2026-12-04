"""Water scene targets, bake, draws and failures with a fake native renderer."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import water as water_module
from tededit.d3d import water_scene as module
from tededit.d3d.camera import EditorCamera
from tededit.d3d.quality import SHADER_LEVEL_MAX, WATER_LOD_LOW
from tededit.d3d.renderer import QualityLevels, RendererError
from tededit.d3d.scene import TerrainScene
from test_d3d_scene import FakeRenderer
from test_d3d_water import settings as make_settings
from test_ui_smoke import synthetic_model


class WaterRenderer(FakeRenderer):
    def __init__(self):
        super().__init__()
        self.targets, self.passes, self.baked, self.techniques = {}, [], [], {}
        self.presets = {}

    def load_texture(self, data):
        resource = self._id()
        self.texture_data[resource] = data
        return resource

    def load_effect(self, data):
        if data == b"invalid":
            raise RendererError("D3DXCreateEffect: bad edited bytecode")
        return self._id()

    def set_technique(self, effect, name):
        self.techniques[effect] = name

    def set_render_state_preset(self, preset, pairs):
        self.preset = dict(pairs)
        self.presets[preset] = dict(pairs)

    def create_target(self, width, height, cube=False):
        resource = self._id()
        self.targets[resource] = (width, height, cube)
        return resource

    def render_target(self, target, draws, argb=0xFF000000, face=0):
        bound = {key: value.copy() for key, value in self.values.items()}
        self.passes.append((target, face, argb, list(draws), bound))
        return True

    def bake_texture(self, target):
        resource = self._id()
        self.baked.append(resource)
        return resource


def build(mode=water_module.MODE_WATER, textures=None, monkeypatch=None, **changes):
    renderer = WaterRenderer()
    loaded = []
    library = SimpleNamespace(resolve=lambda name: loaded.append(name) or SimpleNamespace(data=b"effect"))
    model = replace(synthetic_model(), heights=np.fromfunction(lambda r, c: (c - 20.) * 2, (63, 63),
                                                               dtype=np.float32))
    terrain = TerrainScene(renderer, library)
    terrain.set_model(model)
    terrain.set_texture_bytes({1: b"raw texture"})
    camera = EditorCamera((300, 300, 0), 35, 0, 900)
    terrain.sync(camera, 640, 480)
    settings = make_settings(mode, level=1., **changes)
    monkeypatch.setattr(module, "water_settings", lambda document, env=None: settings)
    scene = module.WaterScene(renderer, library)
    scene.set_model(model)
    scene.set_document(object())
    scene.set_lighting(terrain.lighting)
    scene.set_terrain(terrain)
    if textures is None:
        textures = {module.water_texture_key(role): name.encode() for role, name in settings.texture_names.items()}
    scene.set_texture_bytes(textures)
    scene.sync(camera, 640, 480, seconds=2.)
    return scene, renderer, terrain, camera, loaded, settings


def test_water_targets_bake_and_draws(monkeypatch):
    scene, renderer, terrain, camera, loaded, settings = build(monkeypatch=monkeypatch)
    assert loaded[-2:] == ["TerrainWater.fx", "TerrainRenderBaked.fx"]
    assert renderer.techniques[scene._effect] == "t0" and renderer.techniques[scene._baked] == "t0"
    chunks = water_module.water_chunks(terrain._model.heights, settings)
    assert len(scene.draws) == len(chunks) > 0
    for draw, (cx, cy, vertices, indices) in zip(scene.draws, chunks):
        mesh_vertices, fvf, mesh_indices = renderer.prim_meshes[draw[1]]
        assert fvf == water_module.FVF_WATER and mesh_vertices.tobytes() == vertices.tobytes()
        np.testing.assert_array_equal(mesh_indices, indices)
        assert draw[0] == scene._effect and draw[5] == module.WATER_PRESET and draw[3] == len(indices) // 3
    sizes = sorted(renderer.targets.values())
    assert sizes == [(128, 128, True), (256, 256, False), (512, 512, False), (512, 512, False)]
    # Six cube faces in the sky colour, the bake (one pass per chunk), then
    # reflection (white) and refraction (sky) passes of the baked chunks.
    cube = [p for p in renderer.passes if renderer.targets[p[0]][2]]
    assert [p[1] for p in cube] == list(range(6)) and {p[2] for p in cube} == {0xFFB3BAD9}
    bakes = [p for p in renderer.passes if renderer.targets[p[0]][0] == 256]
    assert len(bakes) == len(terrain.chunk_meshes) == len(renderer.baked) and {p[2] for p in bakes} == {0xFF999999}
    reflection, refraction = [p for p in renderer.passes if renderer.targets[p[0]][0] == 512]
    assert reflection[2] == module.WHITE and refraction[2] == 0xFFB3BAD9
    assert {d[5] for d in reflection[3]} == {module.REFLECTION_PRESET}
    assert {d[5] for d in refraction[3]} == {module.REFRACTION_PRESET}
    assert renderer.presets[module.REFLECTION_PRESET][22] == 3 and renderer.presets[module.REFRACTION_PRESET][22] == 2
    mesh, start, count = terrain.chunk_meshes[0, 0]
    assert count == 1922 and reflection[3][0][1:4] == (mesh, start, 1922)
    # Each pass binds its own camera on the baked effect.
    mirrored = reflection[4][scene._baked, "VIEW"]
    assert np.linalg.det(mirrored[:3, :3]) < 0
    assert np.linalg.det(refraction[4][scene._baked, "VIEW"][:3, :3]) > 0
    # The bake leaves the terrain effect's globals as the terrain set them.
    np.testing.assert_array_equal(renderer.values[terrain.effect, "m_sphFill"], terrain.lighting.constants["m_sphFill"])
    _, view, projection = camera.matrices(640, 480)
    np.testing.assert_allclose(renderer.values[terrain.effect, "VIEW"], view)
    # Water constants, textures and the main camera on the water effect.
    values = {key: value for (effect, key), value in renderer.values.items() if effect == scene._effect}
    np.testing.assert_array_equal(values["WaterReflectC"], (.5, .5, .5, 1))
    np.testing.assert_allclose(values["WORLDVIEWPROJECTION"], view @ projection)
    textures = {role: values[parameter] for parameter, role in
                water_module.water_texture_parameters(water_module.MODE_WATER).items()}
    assert renderer.texture_data[int(textures["bump_high"])] == b"W_WaterBump00.tga"
    assert renderer.targets[int(textures["sky_cube"])] == (128, 128, True)
    assert renderer.targets[int(textures["reflection"])][:2] == (512, 512)
    # Another frame re-renders the targets but does not bake again.
    count = len(renderer.baked)
    scene.sync(camera, 640, 480, seconds=3.)
    assert len(renderer.baked) == count
    terrain.set_texture_bytes({1: b"raw texture", 0: b"raw texture"})
    terrain.sync(camera, 640, 480)
    scene.sync(camera, 640, 480)
    assert len(renderer.baked) == 2 * count
    assert all(("texture", t) in renderer.released for t in renderer.baked[:count])


def test_lava_has_no_targets_and_reports_missing_textures(monkeypatch):
    scene, renderer, terrain, camera, loaded, settings = build(
        water_module.MODE_LAVA, textures={}, monkeypatch=monkeypatch, texture2="w_lava00_bc.tga")
    assert "TerrainRenderBaked.fx" not in loaded and loaded[-1] == "TerrainLava.fx"
    assert not renderer.targets and not renderer.passes
    assert len(scene.failures) == 3 and all("using white" in f for f in scene.failures)
    assert scene.draws


def test_ice_reflects_onto_the_sky_colour(monkeypatch):
    scene, renderer, *_ = build(water_module.MODE_ICE, monkeypatch=monkeypatch, sky_colour=(1., 1., 1.))
    sizes = sorted(renderer.targets.values())
    assert sizes == [(256, 256, False), (512, 512, False)]
    reflection = [p for p in renderer.passes if renderer.targets[p[0]][0] == 512]
    assert len(reflection) == 1 and reflection[0][2] == 0xFFFFFFFF


@pytest.mark.parametrize("mode", [water_module.MODE_WATER, water_module.MODE_ICE])
def test_low_water_draws_without_baking(monkeypatch: pytest.MonkeyPatch, mode: int) -> None:
    def quality_levels(renderer: WaterRenderer) -> QualityLevels:
        return QualityLevels(SHADER_LEVEL_MAX, WATER_LOD_LOW, SHADER_LEVEL_MAX, WATER_LOD_LOW)

    monkeypatch.setattr(WaterRenderer, "quality_levels", quality_levels, raising=False)
    scene, renderer, *_ = build(mode, monkeypatch=monkeypatch)

    assert scene.draws
    assert not renderer.targets
    assert not renderer.passes
    assert not renderer.baked


def test_visibility_suspension_and_reload(monkeypatch):
    scene, renderer, terrain, camera, loaded, settings = build(monkeypatch=monkeypatch)
    draws = scene.draws
    scene.set_visible(False)
    passes = len(renderer.passes)
    scene.sync(camera, 640, 480)
    assert scene.draws == [] and len(renderer.passes) == passes
    scene.set_visible(True)
    assert scene.draws == draws
    scene.suspend()
    scene.sync(camera, 640, 480)
    assert scene.draws == [] and len(renderer.passes) == passes
    scene.set_texture_bytes({})
    scene.sync(camera, 640, 480)
    assert scene.draws and len(renderer.passes) > passes
    assert set(scene.effect_names) == {"TerrainWater.fx", "TerrainRenderBaked.fx"}
    old = scene._effect
    scene.effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"invalid"))
    with pytest.raises(RendererError):
        scene.reload_effect("TerrainWater.fx")
    assert scene._effect == old
    scene.effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect"))
    assert scene.reload_effect("TerrainWater.fx")
    assert scene._effect != old and ("effect", old) in renderer.released
    assert {d[0] for d in scene.draws} == {scene._effect}
    assert not scene.reload_effect("TerrainLava.fx")


def test_no_water_releases_everything(monkeypatch):
    scene, renderer, terrain, camera, *_ = build(monkeypatch=monkeypatch)
    targets = list(scene._targets.values())
    monkeypatch.setattr(module, "water_settings", lambda document, env=None: None)
    scene.set_document(object())
    scene.sync(camera, 640, 480)
    assert scene.draws == [] and all(("texture", t) in renderer.released for t in targets)
    assert module.water_texture_names(None) == {}
    assert module.is_water_texture_key(("water", "bump_high")) and not module.is_water_texture_key(("track", "x"))


def test_pending_reset_during_rebuild_is_retried(monkeypatch):
    scene, renderer, terrain, camera, *_ = build(monkeypatch=monkeypatch)
    real = renderer.set_prim_mesh
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RendererError("device lost", status=-4)
        return real(*args, **kwargs)

    monkeypatch.setattr(renderer, "set_prim_mesh", flaky)
    scene.set_texture_bytes(dict(scene._texture_bytes))
    scene._mark_dirty()
    with pytest.raises(RendererError):
        scene.sync(camera, 640, 480)
    scene.sync(camera, 640, 480)
    assert scene.draws and calls["n"] > 1


class SkyStub:
    def __init__(self):
        self.faces, self.reflections = [], []

    def cube_draws(self, face):
        self.faces.append(face)
        return [("sky", face)]

    def reflection_draws(self, camera, width, height, seconds=0.):
        self.reflections.append((camera, seconds))
        return [("sky", "reflection")]


@pytest.mark.parametrize("mode", [water_module.MODE_WATER, water_module.MODE_ICE])
def test_sky_domes_draw_into_the_cube_and_the_ice_reflection(monkeypatch, mode):
    scene, renderer, terrain, camera, loaded, settings = build(mode, monkeypatch=monkeypatch)
    sky = SkyStub()
    scene.set_sky(sky)
    renderer.passes.clear()
    # A moved camera: the reflection and refraction passes render again.
    scene.sync(replace(camera, distance=camera.distance + 10), 640, 480, seconds=2.)
    cube = [p for p in renderer.passes if renderer.targets[p[0]][2]]
    reflection = [p for p in renderer.passes if renderer.targets[p[0]][:2] == (512, 512)][:1]
    if mode == water_module.MODE_WATER:
        # pass43: the domes after the clear; Water at LOD 2 hides them in its reflection.
        assert [p[3] for p in cube] == [[("sky", face)] for face in range(6)] and sky.faces == list(range(6))
        assert ("sky", "reflection") not in reflection[0][3] and not sky.reflections
    else:
        assert reflection[0][3][-1] == ("sky", "reflection") and sky.reflections[0][1] == 2.


def test_hole_layers_rebuild_the_water_and_cut_the_baked_chunks(monkeypatch):
    """pass49: hole corners add water cells; all-hole cells leave the baked
    reflection chunks; a changed hole set rebuilds the water."""
    from tededit.d3d.terrain_passes import baked_chunk_indices
    scene, renderer, terrain, camera, _, settings = build(monkeypatch=monkeypatch)
    before = len(scene.draws)
    layers = np.zeros((63, 63), dtype=np.uint8)
    layers[30:40, 50:60] = 1
    model = replace(terrain._model, layers=layers)
    monkeypatch.setattr(module, "hole_vertices", lambda layers, lighting: water_module.hole_vertices(
        layers, SimpleNamespace(layers={0: SimpleNamespace(hidden=False), 1: SimpleNamespace(hidden=True)})))
    scene.set_model(model)
    scene.sync(camera, 640, 480)
    holes = layers == 1
    assert len(scene.draws) == len(water_module.water_chunks(model.heights, settings, holes)) > before
    # Painting a layer that is not a hole keeps the water meshes.
    painted = layers.copy()
    painted[0:5, 0:5] = 2
    scene.set_model(replace(model, layers=painted))
    assert not scene._dirty
    # The terrain's baked list drops the all-hole cells.
    from tededit.d3d.terrain_lighting import terrain_lighting
    base = terrain_lighting(None, [0, 1])
    hidden_terrain = replace(base, layers={0: base.layers[0], 1: replace(base.layers[1], hidden=True)})
    monkeypatch.setattr("tededit.d3d.scene.terrain_lighting", lambda *args: hidden_terrain)
    terrain.set_model(model)
    terrain.sync(camera, 640, 480)
    mesh, start, count = terrain.chunk_meshes[1, 1]
    assert count * 3 == baked_chunk_indices(layers, 1, 1, {1}).size < 1922 * 3
    np.testing.assert_array_equal(renderer.mesh_data[mesh][3][start:], baked_chunk_indices(layers, 1, 1, {1}))


def test_a_new_hole_set_rebuilds_the_water_once(monkeypatch):
    """pass49: a lighting change that adds a hole layer rebuilds the water, and
    the next set_model of the same map does not rebuild it again."""
    scene, renderer, terrain, camera, _, _ = build(monkeypatch=monkeypatch)
    layers = np.zeros((63, 63), dtype=np.uint8)
    layers[30:40, 50:60] = 1
    model = replace(terrain._model, layers=layers)
    scene.set_model(model)
    scene.sync(camera, 640, 480)
    lighting = scene.lighting
    holes = replace(lighting, layers={**lighting.layers,
                                      1: SimpleNamespace(hidden=True)})
    scene.set_lighting(holes)
    assert scene._dirty
    scene.sync(camera, 640, 480)
    scene.set_model(model)
    assert not scene._dirty


def test_a_new_sky_or_terrain_drops_the_cached_target_keys(monkeypatch):
    # The cube and the passes drew the old scene: a swap must render them again.
    scene, renderer, terrain, camera, _loaded, _settings = build(monkeypatch=monkeypatch)
    scene._cube_key = scene._pass_key = ("cached",)
    scene.set_terrain(terrain)
    assert scene._pass_key == ("cached",)                  # the same terrain keeps them
    scene.set_terrain(SimpleNamespace())
    assert scene._cube_key is None and scene._pass_key is None
    scene._cube_key = scene._pass_key = ("cached",)
    sky = SimpleNamespace()
    scene.set_sky(sky)
    assert scene._cube_key is None and scene._pass_key is None
    scene._cube_key = ("cached",)
    scene.set_sky(sky)
    assert scene._cube_key == ("cached",)
