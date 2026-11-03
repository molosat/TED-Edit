"""SkyScene resources, passes, failures and retry with a fake native renderer."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import sky
from tededit.d3d import sky_scene as module
from tededit.d3d.camera import EditorCamera
from tededit.d3d.renderer import RendererError
from tededit.d3d.terrain_lighting import terrain_lighting
from test_d3d_scene import FakeRenderer
from test_d3d_sky import game_files, settings as make_settings
from test_settings import settings_map  # noqa: F401  (a map with every land field)
from test_ui_smoke import synthetic_model


class SkyRenderer(FakeRenderer):
    def __init__(self):
        super().__init__()
        self.effects, self.presets = {}, {}
        self.fail_mesh = None

    def load_effect(self, data):
        resource = self._id()
        self.effects[resource] = data
        return resource

    def load_texture(self, data):
        resource = self._id()
        self.texture_data[resource] = data
        return resource

    def set_render_state_preset(self, preset, pairs):
        self.presets[preset] = dict(pairs)

    def set_prim_mesh(self, vertices, fvf, indices=None):
        if self.fail_mesh is not None:
            error, self.fail_mesh = self.fail_mesh, None
            raise error
        return super().set_prim_mesh(vertices, fvf, indices)


def library(missing=()):
    def resolve(name):
        if name in missing:
            raise FileNotFoundError(name)
        return SimpleNamespace(data=name.encode())
    return SimpleNamespace(resolve=resolve)


def build(monkeypatch, settings=None, assets=None, renderer=None, effects=None, background=False):
    settings = settings or make_settings()
    monkeypatch.setattr(module, "sky_settings", lambda document, env=None: settings)
    renderer = renderer or SkyRenderer()
    if assets is None:
        request = settings.request
        assets = sky.load_sky_assets(game_files(), request)
        if background:
            assets = replace(assets, types=tuple(t and replace(t, in_background=True) for t in assets.types))
    scene = module.SkyScene(renderer, effects or library())
    model = replace(synthetic_model(), heights=np.zeros((20, 30), dtype=np.float32))
    scene.set_model(model)
    scene.set_document(object())
    scene.set_lighting(terrain_lighting(None))
    scene.set_texture_bytes({sky.SKY_ASSETS_KEY: assets})
    camera = EditorCamera((300, 200, 0), 34, 0, 900)
    scene.sync(camera, 640, 480, 3.)
    return scene, renderer, camera


def test_main_frame_draws_opaque_then_transparent_with_their_own_effects(monkeypatch):
    scene, renderer, camera = build(monkeypatch)
    opaque, transparent = scene.opaque_draws, scene.transparent_draws
    assert len(opaque) == 1 and len(transparent) == 1 and scene.background_draws == []
    dome, sun = opaque[0], transparent[0]
    assert renderer.effects[dome[0]] == b"Skydome.fx" and renderer.effects[sun[0]] == b"MeshAdditive.fx"
    # The opaque main dome writes RGB only (pass46), the sun keeps the plain preset.
    assert dome[3] == 2 and dome[5] == module.SKY_OPAQUE_PRESET and dome[6] == -1 and sun[5] == module.SKY_PRESET
    assert renderer.presets[module.SKY_PRESET] == {22: 2} and renderer.presets[module.SKY_CUBE_PRESET] == {22: 3}
    assert renderer.presets[module.SKY_OPAQUE_PRESET] == {22: 2, 168: 7}
    vertices, fvf, indices = renderer.prim_meshes[dome[1]]
    assert fvf == 338 and indices.dtype == np.uint16
    values = renderer.values
    _, view, projection = camera.matrices(640, 480)
    world = values[dome[0], "WORLD"]
    np.testing.assert_allclose(world[3, :3], (300, 200, 360 + 12.5), atol=1e-3)
    np.testing.assert_allclose(values[dome[0], "WORLDVIEWPROJECTION"], world @ view @ projection, rtol=1e-5)
    assert values[dome[0], "TIME"].tolist() == [3.]
    assert values[dome[0], "CloudScale"].tolist() == [5.]
    textures = {renderer.texture_data[values[dome[0], k].item()] for k in ("BaseTexture", "CloudTexture")}
    assert textures == {b"sky", b"clouds"}
    # The sun faces the eye from along the light.
    sun_world = values[sun[0], "WORLD"]
    direction = np.asarray(scene.lighting.sun[2])
    np.testing.assert_allclose(sun_world[3, :3], camera.eye + 4000 * direction / np.linalg.norm(direction),
                               rtol=1e-5)
    assert scene.clear_colour == (.7, .73, .85) and not scene.failures


def test_cube_faces_bind_their_own_instances(monkeypatch):
    scene, renderer, _ = build(monkeypatch)
    main = scene.opaque_draws[0][0]
    main_wvp = renderer.values[main, "WORLDVIEWPROJECTION"].copy()
    draws = scene.cube_draws(4)
    assert [d[5] for d in draws] == [module.SKY_CUBE_PRESET] * 2
    dome = draws[0][0]
    assert dome != main and renderer.effects[dome] == b"Skydome.fx"
    assert renderer.values[dome, "TIME"].tolist() == [0.]
    np.testing.assert_allclose(renderer.values[dome, "WORLD"][3, :3], (0, 0, 360))
    np.testing.assert_allclose(renderer.values[dome, "SPH_LIGHT_ALL"], sky.sky_sph(scene.lighting, "cube"))
    np.testing.assert_allclose(renderer.values[main, "WORLDVIEWPROJECTION"], main_wvp)  # untouched
    assert scene.cube_draws(5)[0][0] == dome  # one instance for all faces


def test_reflection_draws_opaque_then_transparent(monkeypatch):
    """OBSERVED trace_ice_sun (pass49): the sun's mesh is in Ice's reflection."""
    scene, renderer, camera = build(monkeypatch)
    draws = scene.reflection_draws(camera, 512, 512, 1.)
    assert len(draws) == 2 and {d[5] for d in draws} == {module.SKY_REFLECTION_PRESET}
    assert [renderer.effects[d[0]] for d in draws] == [b"Skydome.fx", b"MeshAdditive.fx"]


def test_fixed_function_items_get_engine_transforms_fog_and_lights(monkeypatch):
    """pass49: a technique without a vertex shader (MeshAlpha's sph_t1) draws
    with the item's world and the pass's view and projection as device
    transforms, the environment's vertex fog in the main frame (none in the
    cube) and the frame's fixed-function lights."""
    from tededit.d3d import prims
    from tededit.d3d.renderer import D3DTS_PROJECTION, D3DTS_VIEW, D3DTS_WORLD, STATE_TRANSFORM

    class FixedRenderer(SkyRenderer):
        def effect_fixed_function(self, effect):
            return self.effects[effect] == b"MeshAdditive.fx"

    lighting = replace(terrain_lighting(None), fog_enabled=True, fog_colour=(1., .5, 0.))
    renderer = FixedRenderer()
    scene, renderer, camera = build(monkeypatch, renderer=renderer)
    scene.set_lighting(lighting)
    scene.sync(camera, 640, 480, 3.)
    sun = scene.transparent_draws[0]
    index = next(i for i, (item, _) in enumerate(scene._items) if item.transparent)
    assert scene._fixed == {index} and sun[5] == module.SKY_FF_PRESET + 3 * index
    assert scene.opaque_draws[0][5] == module.SKY_OPAQUE_PRESET  # shader items unchanged
    preset = renderer.state_presets[sun[5]]
    base = module.SKY_FF_MATRIX + 9 * index
    assert [(q[2], q[3]) for q in preset if q[0] == STATE_TRANSFORM] == [
        (D3DTS_WORLD, base), (D3DTS_VIEW, base + 1), (D3DTS_PROJECTION, base + 2)]
    states = {q[2]: q[3] for q in preset if q[0] == prims.STATE_RENDER}
    assert states[prims.RS["FOGENABLE"]] == 1 and states[prims.RS["FOGCOLOR"]] == 0xFFFF7F00
    assert states[22] == 2 and prims.RS["COLORWRITEENABLE"] not in states
    _, view, projection = camera.matrices(640, 480)
    np.testing.assert_allclose(renderer.texture_transforms[base], renderer.values[sun[0], "WORLD"])
    np.testing.assert_allclose(renderer.texture_transforms[base + 1], view)
    np.testing.assert_allclose(renderer.texture_transforms[base + 2], projection)
    assert renderer.fixed_function[3] == prims.prim_lights(lighting)
    cube = [d for d in scene.cube_draws(2) if d[0] == scene._instance(index, "cube")][0]
    cube_states = {q[2]: q[3] for q in renderer.state_presets[cube[5]] if q[0] == prims.STATE_RENDER}
    assert cube[5] == module.SKY_FF_PRESET + 3 * index + 1
    assert cube_states[prims.RS["FOGENABLE"]] == 0 and cube_states[22] == 3
    assert cube_states[prims.RS["COLORWRITEENABLE"]] == 7


def test_failed_technique_probe_draws_the_item_as_a_shader_technique(monkeypatch):
    class ProbeFails(SkyRenderer):
        def effect_fixed_function(self, effect):
            raise RendererError("no pass", status=-1)

    scene, _, _ = build(monkeypatch, renderer=ProbeFails())
    assert scene._fixed == frozenset() and len(scene.draws) == 2
    assert any("technique probe failed" in f for f in scene.failures)


def test_background_domes_draw_first_without_depth_writes(monkeypatch):
    scene, renderer, _ = build(monkeypatch, settings=make_settings("space", ("", "STAR_BACKDROP")),
                               background=True)
    assert scene.opaque_draws == [] and scene.transparent_draws == []
    assert [d[6] for d in scene.background_draws] == [module.SKY_BACKGROUND_POST] * 2
    assert renderer.presets[module.SKY_BACKGROUND_POST] == {14: 0}
    dome = scene.background_draws[0][0]
    np.testing.assert_allclose(renderer.values[dome, "SPH_LIGHT_ALL"], sky.sky_sph(scene.lighting, "background"))


def test_missing_inputs_are_reported_per_item(monkeypatch):
    gamedata = game_files()
    del gamedata.files["DATA/ART/TEXTURES/W_SKY.DDS"]
    assets = sky.load_sky_assets(gamedata, make_settings().request)
    scene, renderer, _ = build(monkeypatch, assets=assets, effects=library(missing=("MeshAdditive.fx",)))
    assert len(scene.opaque_draws) == 1 and scene.transparent_draws == []
    assert any("MeshAdditive.fx unavailable" in f for f in scene.failures)
    assert any("W_Sky.tga" in f for f in scene.failures)
    base = renderer.values[scene.opaque_draws[0][0], "BaseTexture"].item()
    assert len(renderer.texture_data[base]) == 22  # the white fallback


def test_assets_for_other_names_draw_nothing_until_delivered(monkeypatch):
    stale = sky.load_sky_assets(game_files(), sky.SkyRequest("land", ("OTHER", "")))
    scene, _, camera = build(monkeypatch, assets=stale)
    assert scene.draws == []
    scene.set_texture_bytes({sky.SKY_ASSETS_KEY: sky.load_sky_assets(game_files(), make_settings().request)})
    scene.sync(camera, 640, 480)
    assert len(scene.draws) == 2


def test_pending_reset_keeps_the_scene_dirty_for_a_retry(monkeypatch):
    renderer = SkyRenderer()
    renderer.fail_mesh = RendererError("device lost", status=-4)
    with pytest.raises(RendererError):
        build(monkeypatch, renderer=renderer)


def test_pending_reset_then_retry(monkeypatch):
    scene, renderer, camera = build(monkeypatch)
    scene.set_texture_bytes({sky.SKY_ASSETS_KEY: sky.load_sky_assets(game_files(), make_settings().request)})
    renderer.fail_mesh = RendererError("device lost", status=-4)
    with pytest.raises(RendererError):
        scene.sync(camera, 640, 480)
    assert scene._dirty
    scene.sync(camera, 640, 480)
    assert len(scene.draws) == 2 and not scene._dirty


def test_unchanged_inputs_do_not_rebuild(monkeypatch):
    scene, renderer, camera = build(monkeypatch)
    meshes = dict(renderer.prim_meshes)
    scene.set_document(object())  # same names and angles
    scene.sync(camera, 640, 480)
    assert renderer.prim_meshes == meshes and not renderer.released


class BrokenEffectRenderer(SkyRenderer):
    """Fails the second load of one effect (after one instance loaded)."""

    def __init__(self, broken):
        super().__init__()
        self.broken, self.loads = broken, 0

    def load_effect(self, data):
        if data == self.broken:
            self.loads += 1
            if self.loads == 2:
                raise RendererError("bad effect", status=-1)
        return super().load_effect(data)


def test_an_effect_that_fails_to_load_drops_only_its_items(monkeypatch):
    renderer = BrokenEffectRenderer(b"MeshAdditive.fx")
    scene, renderer, camera = build(monkeypatch, renderer=renderer)
    assert len(scene.opaque_draws) == 1 and scene.transparent_draws == []
    assert any("MeshAdditive.fx failed to load" in f for f in scene.failures)
    # The instance loaded before the failure is released, and the cube and
    # reflection passes keep working for the remaining dome.
    sun_instances = [e for e, data in renderer.effects.items() if data == b"MeshAdditive.fx"]
    assert sun_instances and all(("effect", e) in renderer.released for e in sun_instances)
    assert len(scene.cube_draws(0)) == 1 and len(scene.reflection_draws(camera, 640, 480)) == 1


class PresetFailRenderer(SkyRenderer):
    fail_presets = False

    def set_render_state_preset(self, preset, pairs):
        if self.fail_presets:
            raise RuntimeError("preset rejected")
        super().set_render_state_preset(preset, pairs)


def test_a_failed_rebuild_releases_the_sky_and_waits_for_new_inputs(monkeypatch):
    renderer = PresetFailRenderer()
    scene, renderer, camera = build(monkeypatch, renderer=renderer)
    old_meshes = list(renderer.prim_meshes)
    renderer.fail_presets = True
    scene.set_texture_bytes({sky.SKY_ASSETS_KEY: sky.load_sky_assets(game_files(), make_settings().request)})
    with pytest.raises(RuntimeError):
        scene.sync(camera, 640, 480)
    # Nothing from the previous build is drawn or kept.
    assert scene.draws == [] and scene.cube_draws(0) == []
    assert all(("mesh", m) in renderer.released for m in old_meshes)
    assert scene.failures == ["Sky not drawn: preset rejected"]
    meshes = len(renderer.prim_meshes)
    scene.sync(camera, 640, 480)  # suspended: no retry every frame
    assert len(renderer.prim_meshes) == meshes and scene.draws == []
    renderer.fail_presets = False
    scene.set_texture_bytes({sky.SKY_ASSETS_KEY: sky.load_sky_assets(game_files(), make_settings().request)})
    scene.sync(camera, 640, 480)
    assert len(scene.draws) == 2 and not scene._dirty


def test_the_scene_reads_the_document_s_own_sky_settings(settings_map):
    """No stub: sync reads sky_settings from a real MapDocument, as the 3D
    view does (a later change broke this path while every scene test patched
    sky_settings)."""
    from tededit.d3d.terrain_lighting import current_environment
    doc, _raw = settings_map
    env = current_environment(doc)
    assert doc.set_field("env.skydome_primary", {"env": env}, "EVENING_DESERT_SKY")
    scene = module.SkyScene(SkyRenderer(), library())
    scene.set_model(replace(synthetic_model(), heights=np.zeros((20, 30), dtype=np.float32)))
    scene.set_document(doc)
    scene.set_lighting(terrain_lighting(doc))
    request = sky.sky_settings(doc).request
    scene.set_texture_bytes({sky.SKY_ASSETS_KEY: sky.load_sky_assets(game_files(), request)})
    scene.sync(EditorCamera((300, 200, 0), 34, 0, 900), 640, 480, 3.)
    assert scene.settings.names[0] == "EVENING_DESERT_SKY" and scene.settings.env == env
    assert scene.opaque_draws
