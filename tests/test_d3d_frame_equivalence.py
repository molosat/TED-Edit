"""Frame equivalence: the device state every draw sees, frame after frame
of the native view's per-frame path (terrain, decals and tracks, sky, objects,
shadows, water, post, overlays and particles), is the same with the frame
caches on and off.

One scripted scenario runs three times on the recording fake (fake_d3d):
the reference with binding.FRAME_CACHE off on a plain recorder, the scenes'
caches on, and the caches on behind Renderer's own device-state shadows
(ShadowedRecorder borrows Renderer's setters, so the skip code under test is
the shipped one). The frames' resolved draws must match draw for draw (a
draw that samples a render target carries the target's contents, so a
skipped target pass counts only when the target still holds the same
picture), and the cached runs must reach the device with fewer uploads."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import binding, objects_scene, sky, sky_scene, water_scene
from tededit.d3d import renderer as renderer_module
from tededit.d3d.binding import ParameterShadow, TableShadow
from tededit.d3d.camera import EditorCamera
from tededit.d3d.prim_scene import ATLAS_KEY
from tededit.d3d.renderer import D3DLIGHT9_SIZE, D3DMATERIAL9_SIZE, Renderer, UnknownParameterError, _floats, _uints
from tededit.d3d.scene import TERRAIN_EFFECT
from tededit.ui import d3d_view
from tededit.ui.d3d_view import D3DTerrainView
from fake_d3d import RecordingRenderer, first_difference
from test_d3d_objects import ObjectRenderer, assets_for, obj
from test_d3d_particle_scene import assets as particle_assets, place, spread
from test_d3d_prim_scene import decal, kernel_or_skip, track
from test_d3d_sky import game_files, settings as sky_settings_for
from test_d3d_water import settings as water_settings_for
from test_particle_alo import system
from test_ui_smoke import app, synthetic_model  # noqa: F401


class ShadowedRecorder(RecordingRenderer):
    """The recording fake behind Renderer's device-state shadows: the float
    setters, set_texture, the releases and the block bracket are Renderer's
    own methods, whose native calls land in the fake; the table setters
    carry Renderer's tokens."""

    _SETTERS = {"tr_set_matrix": RecordingRenderer.set_matrix, "tr_set_matrix_array": RecordingRenderer.set_matrix_array,
                "tr_set_vector": RecordingRenderer.set_vector, "tr_set_float_array": RecordingRenderer.set_float_array}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._shadow, self._tables = ParameterShadow(), TableShadow()
        self._recording = None       # Renderer's: the effect whose block is being recorded
        base = RecordingRenderer
        self._dll = SimpleNamespace(
            tr_set_texture=lambda effect, key, texture: base.set_texture(self, effect, key.decode(), texture) or 0,
            tr_release_effect=lambda effect: base.release_effect(self, effect) or 0,
            tr_release_texture=lambda texture: base.release_texture(self, texture) or 0,
            tr_begin_param_block=lambda effect: base.begin_param_block(self, effect) or 0,
            tr_end_param_block=lambda effect: base.end_param_block(self, effect))

    def _guard(self):
        pass

    def _check(self, status, message=None):
        return status

    _key = staticmethod(Renderer._key)
    _matrix, _matrices = staticmethod(Renderer._matrix), staticmethod(Renderer._matrices)
    _vector, _vector_n = staticmethod(Renderer._vector), staticmethod(Renderer._vector_n)
    _upload = Renderer._upload
    set_matrix, set_matrix_array = Renderer.set_matrix, Renderer.set_matrix_array
    set_vector, set_float_array = Renderer.set_vector, Renderer.set_float_array
    set_texture = Renderer.set_texture
    release_effect, release_texture = Renderer.release_effect, Renderer.release_texture
    begin_param_block, end_param_block = Renderer.begin_param_block, Renderer.end_param_block

    def _set_array(self, function, effect, key, array, count=None):
        self._SETTERS[function](self, effect, key, array)

    def load_effect(self, data):
        effect = super().load_effect(data)
        self._shadow.forget_effect(effect)
        return effect

    def record_block_row(self, effect, layout, row):
        self._shadow.forget_keys(effect, layout.keys)
        return super().record_block_row(effect, layout, row)

    def set_values(self, effect, layout, row):
        self._shadow.forget_keys(effect, layout.keys)
        return super().set_values(effect, layout, row)

    def record_block_rows(self, effects, layout, table, ids=None):
        for effect in set(np.asarray(effects, dtype=np.int32).reshape(-1).tolist()):
            self._shadow.forget_keys(effect, layout.keys)
        return super().record_block_rows(effects, layout, table, ids)

    def set_render_state_preset(self, preset, pairs):
        token = (0, _uints(pairs).tobytes())
        if self._tables.holds("preset", preset, token):
            return
        super().set_render_state_preset(preset, pairs)
        self._tables.set("preset", preset, token)

    def set_state_preset(self, preset, quads):
        token = (1, (_uints(quads) if len(quads) else np.empty((0, 4), dtype=np.uint32)).tobytes())
        if self._tables.holds("preset", preset, token):
            return
        super().set_state_preset(preset, quads)
        self._tables.set("preset", preset, token)

    def set_texture_transform(self, transform, matrix):
        token = _floats(matrix, (4, 4)).tobytes()
        if self._tables.holds("transform", transform, token):
            return
        super().set_texture_transform(transform, matrix)
        self._tables.set("transform", transform, token)

    def set_fixed_function(self, world, view, projection, lights, materials):
        materials = [materials] if isinstance(materials, (bytes, bytearray)) else list(materials)
        token = (b"".join(_floats(m, (4, 4)).tobytes() for m in (world, view, projection))
                 + b"".join(map(bytes, lights)) + b"".join(map(bytes, materials)))
        if self._tables.holds("fixed", 0, token):
            return
        super().set_fixed_function(world, view, projection, lights, materials)
        self._tables.set("fixed", 0, token)


# --- the scenario --------------------------------------------------------------

SIZE = (640, 480)
FRAME = 1 / 30


def effect_strings(data, key):
    value = ObjectRenderer.STRINGS.get(data, {}).get(key)
    if value is None:
        raise UnknownParameterError(f"Unknown effect parameter: {key}", -2)
    return value


def fixed_function(data):
    return data == b"MeshAdditive.fx"    # the sky's sun draws fixed-function (pass49)


def ramp():
    return np.fromfunction(lambda r, c: (c - 20.) * 2, (63, 63), dtype=np.float32)


def scene_model(objects):
    shape = (63, 63)
    return replace(synthetic_model(), width=63, height=63, heights=ramp(), layers=np.ones(shape, dtype=np.uint8),
                   light=np.full(shape, 128, dtype=np.uint8), passability=np.full(shape, 0x20, dtype=np.uint16),
                   objects=tuple(objects), decals=(), tracks=())


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


class Scenario:
    """The native view on a recorder, driven frame by frame with a scripted
    clock; ``frame`` syncs the scenes as the view does and renders."""

    def __init__(self, monkeypatch, recorder, app):
        self.clock = Clock()
        monkeypatch.setattr(d3d_view, "monotonic", self.clock)
        monkeypatch.setattr(d3d_view, "map_camera", lambda document: None)
        self.sky_settings = [sky_settings_for()]
        self.water_settings = [water_settings_for(level=1.)]
        monkeypatch.setattr(sky_scene, "sky_settings", lambda document, env=None: self.sky_settings[0])
        monkeypatch.setattr(d3d_view, "sky_settings", lambda document, env=None: self.sky_settings[0])
        monkeypatch.setattr(water_scene, "water_settings", lambda document, env=None: self.water_settings[0])
        # Every pending material uploads at once: the budget is wall-clock time.
        upload = objects_scene.ObjectScene._upload
        monkeypatch.setattr(objects_scene.ObjectScene, "_upload", lambda scene, budget=None: upload(scene, float("inf")))
        self.renderer = recorder(strings=effect_strings, fixed_function=fixed_function)
        self.view = view = D3DTerrainView()
        view._capture_size = SIZE
        view._effects = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=name.encode()))
        self.document = object()
        view.set_document(self.document)
        self.objects = [obj(7, "PAD", (100., 200., 5.), owner=1), obj(8, "HOUSE", (300., 250., 0.))]
        self.model = scene_model(self.objects)
        view.set_model(self.model)
        view.camera = EditorCamera((300, 300, 0), 35, 0, 900)
        view.set_decals([decal(200, 200, 3), decal(260, 180, 1, .5)])
        view.set_tracks([track("w_road.tga", 0)])
        settings = self.water_settings[0]
        textures = {1: b"raw texture", "cloud": b"clouds", ATLAS_KEY: b"atlas", ("track", "w_road.tga"): b"track",
                    sky.SKY_ASSETS_KEY: sky.load_sky_assets(game_files(), self.sky_settings[0].request)}
        textures.update({water_scene.water_texture_key(role): name.encode()
                         for role, name in settings.texture_names.items()})
        view.set_texture_bytes(textures)
        view.set_object_assets(assets_for())
        view.set_particle_assets(particle_assets(**{"P_A.ALO": system(spread())}))
        view.renderer = self.renderer
        view._initialize_scene(self.renderer)
        particles = view._particles
        particles.set_worker(False)
        particles.step_budget = None
        particles.sources = lambda: [place("one", "P_A.ALO", 300.), place("two", "P_A.ALO", 350.)]

    def frame(self, count=1, dt=FRAME):
        for _ in range(count):
            self.clock.now += dt
            self.view._sync_frame(self.renderer)
            self.renderer.render(*self.view.clear_colour, self.view.draw_list)

    def close(self):
        self.view.cleanup()
        self.view.close()


def play(scenario):
    view, s = scenario.view, scenario
    s.frame(3)                                          # idle: the clock advances
    view.camera = replace(view.camera, yaw_deg=view.camera.yaw_deg + 10)
    s.frame(2)
    view.camera = replace(view.camera, distance=600)
    s.frame()
    view.set_show_fog(False)
    s.frame()
    view.set_show_fog(True)
    s.frame()
    view._capture_size = (800, 600)                     # a resize
    s.frame(2)
    view._capture_size = SIZE
    s.frame()
    s.renderer.reset_device()                           # the targets lose their contents
    s.frame(2)
    heights = s.model.heights.copy()
    heights[10:20, 10:20] += 8
    s.model = replace(s.model, heights=heights)
    view.set_model(s.model)
    s.frame(2)
    s.model.heights[0:10, 0:10] -= 50                   # an in-place edit that lowers the minimum (the dome z)
    view.set_model(s.model)
    s.frame(2)
    s.objects = [obj(7, "PAD", (140., 220., 5.), owner=1)] + s.objects[1:]   # an object move
    s.model = replace(s.model, objects=tuple(s.objects))
    view.set_model(s.model)
    s.frame(2)
    view.set_hidden_objects(frozenset({8}))
    s.frame()
    view.set_hidden_objects(frozenset())
    s.frame()
    s.water_settings[0] = replace(s.water_settings[0], colour1=(.5, .6, .7), level=3.)
    view.set_document(s.document)                       # the settings are re-read
    s.frame(2)
    s.sky_settings[0] = replace(s.sky_settings[0], angles=((10., 20.), (0., 0.)))
    view.set_document(s.document)
    s.frame(2)
    for name in (TERRAIN_EFFECT, view._sky.effect_names[0], view._water.effect_names[0],
                 view._objects.effect_names[0], view._particles.effect_names[0]):
        view._reload_effect(name)
        s.frame()
    view.set_show_objects(False)
    s.frame()
    view.set_show_objects(True)
    s.frame()
    view.set_show_particles(False)
    s.frame()
    view.set_show_particles(True)
    s.frame()
    view.set_show_water(False)
    s.frame()
    view.set_show_water(True)
    s.frame(2)
    s.frame(2, dt=100.)                                 # a long gap: the trees' clock
    view.set_wireframe(True)
    s.frame()
    view.set_wireframe(False)
    s.frame(3)


def run(monkeypatch, app, recorder, frame_cache):
    monkeypatch.setattr(binding, "FRAME_CACHE", frame_cache)
    scenario = Scenario(monkeypatch, recorder, app)
    try:
        play(scenario)
    finally:
        scenario.close()
    return scenario.renderer


@pytest.fixture
def reference(monkeypatch, app):
    kernel_or_skip()
    return run(monkeypatch, app, RecordingRenderer, False)


def frames(stream):
    """The presented frames (the target passes feed them by content)."""
    return [entry for entry in stream if entry[0] == "frame"]


def sampled(renderer, draws, kind):
    """The draws whose effect samples a texture holding a ``kind`` content."""
    return [record for record in draws if record[0] != "op" and any(
        k == "texture" and type(value) is tuple and value[0] == kind for _, k, value in renderer.detail[record[3]])]


def test_the_reference_run_draws_every_scene_and_samples_the_targets(reference):
    presented = frames(reference.stream)
    assert len(presented) == reference.frames > 30
    assert reference.counts["render_target"] > reference.frames * 6   # the sky cube every frame, uncached
    draws = presented[-1][-1]
    effects = {record[0] for record in draws if record[0] != "op"}
    assert len(effects) >= 12 and len(draws) > 30
    # The water reads its sky cube and its reflection and refraction passes.
    assert sampled(reference, draws, "cube") and sampled(reference, draws, "rendered")
    assert reference.counts["set_matrix"] > reference.frames * 20


def test_the_scene_caches_keep_every_draws_state(monkeypatch, app, reference):
    cached = run(monkeypatch, app, RecordingRenderer, True)
    assert first_difference(frames(reference.stream), frames(cached.stream)) == (reference.frames, None, "length",
                                                                                 reference.frames, cached.frames)
    assert cached.counts["render_target"] < reference.counts["render_target"] / 2
    assert cached.counts["set_matrix"] < reference.counts["set_matrix"]


def test_the_renderer_shadows_keep_every_draws_state(monkeypatch, app, reference):
    shadowed = run(monkeypatch, app, ShadowedRecorder, True)
    assert first_difference(frames(reference.stream), frames(shadowed.stream)) == (
        reference.frames, None, "length", reference.frames, shadowed.frames)
    for method in ("set_matrix", "set_vector", "set_float_array", "set_matrix_array", "set_texture",
                   "set_render_state_preset", "set_texture_transform"):
        assert shadowed.counts[method] < reference.counts[method] / 2, method
