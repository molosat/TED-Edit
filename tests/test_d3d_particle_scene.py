"""Particle scene: sources, weather scenarios, systems and draws on a fake renderer."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import particle_scene as S
from tededit.d3d.camera import EditorCamera
from tededit.d3d.particles import batch_indices
from tededit.d3d.renderer import RendererError
from tededit.particle_alo import GROUP_BOX, GROUP_EXACT, parse_particle_alo
from test_particle_alo import emitter, f32, group, system, u32


class FakeRenderer:
    def __init__(self):
        self.next_id = 0
        self.released = []
        self.state_presets, self.render_presets, self.transforms = {}, {}, {}
        self.meshes = {}
        self.fail_effect = False

    def _id(self):
        self.next_id += 1
        return self.next_id

    def load_effect(self, data):
        if self.fail_effect:
            raise RendererError("D3DXCreateEffect failed")
        return self._id()

    def load_texture(self, data):
        return self._id()

    def release_effect(self, effect):
        self.released.append(("effect", effect))

    def release_texture(self, texture):
        self.released.append(("texture", texture))

    def release_mesh(self, mesh):
        self.released.append(("mesh", mesh))

    def set_state_preset(self, preset, quads):
        self.state_presets[preset] = [tuple(map(int, q)) for q in quads]

    def set_render_state_preset(self, preset, pairs):
        self.render_presets[preset] = dict(pairs)

    def set_texture_transform(self, slot, matrix):
        self.transforms[slot] = np.array(matrix)

    def set_prim_mesh(self, vertices, fvf, indices=None):
        resource = self._id()
        self.meshes[resource] = (vertices.copy(), fvf, None if indices is None else indices.copy())
        return resource

    def set_matrix(self, effect, key, value):
        pass

    set_vector = set_float_array = set_matrix_array = set_matrix


EFFECTS = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"fx " + name.encode()))
CAMERA = EditorCamera((0, 0, 0), 30, 0, 400)


def spread(blend=2, props=None, name="e"):
    base = {0x04: u32(blend), 0x0F: f32(100.), 0x2A: u32(20)}
    base.update(props or {})
    return emitter(name, props=base, life=group(GROUP_EXACT, value=(100., 0., 0.)),
                   position=group(GROUP_BOX, low=(-20., -20., -20.), high=(20., 20., 20.)))


def assets(**systems):
    parsed = {file: parse_particle_alo(data) for file, data in systems.items()}
    return S.ParticleAssets(S.ParticleRequest(tuple(sorted(parsed))), parsed, {"p_test.tga": b"tex"})


def place(key, file, x=0., phase=S.TRANSPARENT):
    world = np.eye(4)
    world[3, :3] = (x, 0., 0.)
    return S.ParticleSource((key,), file, world, phase)


def scene_with(sources, particle_assets, renderer=None):
    """A scene whose sync runs every queued step at once (no step budget):
    these tests check what a frame draws, and the view's 3 ms wall-clock
    budget would let a loaded machine defer a system to a later frame (the
    M13 flake of test_draws_by_phase_far_to_near)."""
    scene = S.ParticleScene(renderer or FakeRenderer(), EFFECTS)
    scene.step_budget = None
    scene.sources = lambda: sources
    scene.set_assets(particle_assets)
    return scene


def test_particle_file_strips_alt_and_lod():
    assert S.particle_file("p_smoke_small01_ALT1") == "P_SMOKE_SMALL01.ALO"
    assert S.particle_file("Data\\Art\\p_fire_LOD2.alo") == "P_FIRE.ALO"
    assert S.particle_file("p_steam.ALO") == "P_STEAM.ALO"
    assert S.particle_file("") == ""


def test_parse_weather_scenarios_upper_cases_names():
    xml = b"""<Weather_Scenarios>
      <Weather_Scenario Name="Ash_Random" emitter_name="p_ash_fall">
        <Phase><Emitter_Intensity>0.5</Emitter_Intensity><Duration>30</Duration>
               <Ease_Out_Duration>10</Ease_Out_Duration></Phase>
        <Phase><Emitter_Intensity>bad</Emitter_Intensity><Duration>20</Duration></Phase>
      </Weather_Scenario></Weather_Scenarios>"""
    scenario = S.parse_weather_scenarios(xml)["ASH_RANDOM"]
    assert scenario.file == "P_ASH_FALL.ALO"
    assert scenario.phases == ((.5, 30., 10.), (0., 20., 0.))


def test_merge_far_first_is_stable():
    merged = S.merge_far_first(["a", "b"], [10., 5.], ["x", "y"], [10., 7.])
    assert merged == ["a", "x", "y", "b"]
    assert S.merge_far_first([], [], ["x"], [1.]) == ["x"]


def test_model_proxies_skip_hidden_other_variants_and_hidden_bones():
    bones = [SimpleNamespace(visible=True, parent=None), SimpleNamespace(visible=False, parent=0)]
    model = SimpleNamespace(
        proxies=(("p_a", 0), ("p_b", 0), ("p_c_ALT1", 0), ("p_d", 1), ("p_e_ALT0", None)),
        proxy_flags=((False, False), (True, False), (False, False), (False, False), (False, False)),
        bones=bones, bone_world=lambda i: np.eye(4) * (i + 2))
    got = S.model_proxies(model)
    assert [(i, f) for i, f, _ in got] == [(0, "P_A.ALO"), (4, "P_E.ALO")]
    assert [(i, f) for i, f, _ in S.model_proxies(model, alt=1)] == [(0, "P_A.ALO"), (2, "P_C.ALO")]


def test_systems_keep_live_placements_and_start_new_ones():
    a = assets(**{"P_A.ALO": system(spread())})
    sim = S.ParticleSystems().set_sources([place("one", "P_A.ALO"), place("two", "P_A.ALO", 50.)], a)
    assert len(sim.groups) == 1 and sim.groups[0].batch.instances == 2
    for _ in range(10):
        sim.advance(.1)
    before = sim.groups[0].batch.emitters[0].count
    sim.set_sources([place("two", "P_A.ALO", 50.), place("three", "P_A.ALO")], a)
    assert sim.keys == [("two",), ("three",)]
    assert len(sim.groups) == 2 and sim.groups[0].batch.emitters[0].count == before // 2
    sim.set_sources([place("x", "P_MISSING.ALO")], a)
    assert sim.groups == [] and sim.failures == ["Particle system P_MISSING.ALO not loaded (1 placements)"]


def test_seed_changes_the_stream_but_not_the_shape():
    a = assets(**{"P_A.ALO": system(spread())})
    runs = []
    for seed in (0, 1):
        sim = S.ParticleSystems(seed).set_sources([place("one", "P_A.ALO")], a)
        sim.warm(1.)
        runs.append(sim.groups[0].batch.emitters[0])
    assert runs[0].count == runs[1].count
    assert not np.allclose(runs[0].pos[runs[0].age >= 0], runs[1].pos[runs[1].age >= 0])


def test_presets_follow_the_observed_states():
    scene = scene_with([place("one", "P_A.ALO")], assets(**{"P_A.ALO": system(spread())}))
    scene.sync(CAMERA, 640, 480, .1)
    rs = S.RS
    for phase, base in S.PARTICLE_PHASE_PRESETS.items():
        for offset, zfunc in ((0, 4), (1, 8)):
            states = {(kind, state): value for kind, _, state, value in scene.renderer.state_presets[base + offset]}
            assert states[(S.STATE_RENDER, rs["COLORWRITEENABLE"])] == (7 if phase == "background" else 15)
            assert states[(S.STATE_RENDER, rs["ZFUNC"])] == zfunc
            assert states[(S.STATE_RENDER, rs["ZWRITEENABLE"])] == 0
            assert states[(S.STATE_RENDER, rs["CULLMODE"])] == 1
            assert states[(S.STATE_RENDER, S._ALPHATESTENABLE)] == 0
    assert scene.renderer.render_presets[S.PARTICLE_AFTER_PRESET] == {rs["FOGENABLE"]: 0, rs["LIGHTING"]: 0}


@pytest.mark.parametrize("clock", ["real", "slow"])
def test_draws_by_phase_far_to_near(monkeypatch, clock):
    if clock == "slow":
        # A loaded machine: every clock read is 10 ms after the last, so a
        # wall-clock step budget would defer all but the first system.
        ticks = iter(range(10**9))
        monkeypatch.setattr(S, "perf_counter", lambda: next(ticks) * .01)
    a = assets(**{"P_A.ALO": system(spread(2), spread(1, {0x46: b"\x01"}, "nodepth")),
                  "P_H.ALO": system(spread(2, {0x3B: b"\x01"}, "heat")),
                  "P_B.ALO": system(spread(1))})
    sources = [place("near", "P_A.ALO", 0.), place("far", "P_A.ALO", 150.), place("heat", "P_H.ALO"),
               place("sky", "P_B.ALO", 0., S.BACKGROUND)]
    scene = scene_with(sources, a)
    scene.sync(CAMERA, 640, 480, .5)
    assert len(scene.background_draws) == 1 and len(scene.heat_draws) == 1
    transparent = scene.transparent_draws
    assert len(transparent) == 4
    assert scene.transparent_distances == sorted(scene.transparent_distances, reverse=True)
    presets = sorted(d[5] for d in transparent)
    assert presets == [5000, 5000, 5001, 5001]
    assert scene.background_draws[0][5] == 5002 and scene.heat_draws[0][5] == 5004
    # One mesh with every draw's vertices, FVF 0x142.
    (vertices, fvf, indices) = next(iter(scene.renderer.meshes.values()))
    assert fvf == S.FVF_LINE == 0x142 and len(indices) == sum(d[3] for d in transparent + scene.background_draws
                                                               + scene.heat_draws) * 3
    assert scene.failures == []


def test_layer_toggle_clears_and_restarts():
    scene = scene_with([place("one", "P_A.ALO")], assets(**{"P_A.ALO": system(spread())}))
    scene.sync(CAMERA, 640, 480, .5)
    assert scene.transparent_draws
    old = scene.sim
    scene.set_visible(False)
    scene.sync(CAMERA, 640, 480, .5)
    assert scene.transparent_draws == [] and any(r[0] == "mesh" for r in scene.renderer.released)
    scene.set_visible(True)
    assert scene.sim is not old
    scene.sync(CAMERA, 640, 480, .1)
    assert scene.transparent_draws


def test_missing_texture_and_effect_are_reported_per_item():
    a = assets(**{"P_A.ALO": system(spread())})
    a = S.ParticleAssets(a.request, a.systems, {})
    renderer = FakeRenderer()
    scene = scene_with([place("one", "P_A.ALO")], a, renderer)
    scene.sync(CAMERA, 640, 480, .5)
    assert scene.transparent_draws
    assert any("Missing particle texture p_test.tga" in f for f in scene.failures)
    renderer.fail_effect = True
    scene.clear()
    scene._frame_key = None
    scene.sync(CAMERA, 640, 480, .1)
    assert scene.transparent_draws == []
    assert any("effect" in f and "unavailable" in f for f in scene.failures)


def test_frames_without_a_step_reuse_the_mesh():
    scene = scene_with([place("one", "P_A.ALO")], assets(**{"P_A.ALO": system(spread())}))
    scene.sync(CAMERA, 640, 480, .5)
    meshes = len(scene.renderer.meshes)
    scene.sync(CAMERA, 640, 480, .01)       # below the throttle: nothing stepped
    assert len(scene.renderer.meshes) == meshes
    scene.sync(CAMERA, 640, 480, .2)
    assert len(scene.renderer.meshes) == meshes + 1


def test_water_table_needs_water():
    assert S.water_table(None) is None


def test_a_systems_emitters_draw_together_in_file_order():
    """OBSERVED (pass53): one place in the sorted list per system, emitters in file order."""
    def at(x, name):
        return emitter(name, props={0x04: u32(2), 0x0F: f32(100.), 0x2A: u32(20)},
                       life=group(GROUP_EXACT, value=(100., 0., 0.)),
                       position=group(GROUP_BOX, low=(x - 5., -5., -5.), high=(x + 5., 5., 5.)))
    a = assets(**{"P_A.ALO": system(at(-60., "near"), at(60., "far"), at(0., "mid"))})
    scene = scene_with([place("one", "P_A.ALO"), place("two", "P_A.ALO", 50.)], a)
    scene.sync(CAMERA, 640, 480, .5)
    draws = scene.transparent_draws
    assert len(draws) == 6
    distances = scene.transparent_distances
    assert distances[:3] == [distances[0]] * 3 and distances[3:] == [distances[3]] * 3
    starts = [d[2] for d in draws]
    # Within a system the vertex ranges follow the file order (spawned in that order).
    assert starts[:3] == sorted(starts[:3]) and starts[3:] == sorted(starts[3:])


def test_mixed_quads_and_triangles_share_one_index_list():
    a = assets(**{"P_A.ALO": system(spread(2), spread(1, {0x05: u32(0)}, "tri"), spread(5))})
    scene = scene_with([place("one", "P_A.ALO"), place("two", "P_A.ALO", 30.)], a)
    scene.sync(CAMERA, 640, 480, .5)
    vertices, _, indices = next(iter(scene.renderer.meshes.values()))
    expected, first = [], 0
    for _, batch in scene.sim.batches(S.Camera.from_matrices(*[np.asarray(m, float) for m in CAMERA.matrices(640, 480)[1:]])):
        expected.append(batch_indices(batch.per_particle, batch.count, first))
        first += len(batch.vertices)
    assert len(vertices) == first
    assert indices.tolist() == np.concatenate(expected).tolist()
    for draw in scene.transparent_draws:
        start, primitives = draw[2], draw[3]
        assert 0 <= start and start + 3 * primitives <= len(indices)


def _states(sim):
    out = []
    for g in sim.groups:
        b = g.batch
        out.append((b.rng.state, b.pending, b.intensity, b.changes))
        for s in b.emitters:
            out.append(tuple(a.tobytes() for a in (s.pos, s.base_velocity, s.velocity, s.age, s.life, s.angle,
                                                   s.colour_offset, s.enabled, s.free, s.top))
                       + (s.clock, s.last))
    return out


def _queued_run(mode, frames=90):
    a = assets(**{"P_A.ALO": system(spread(2), spread(1, {0x05: u32(0)}, "tri")),
                  "P_B.ALO": system(spread(5))})
    sim = S.ParticleSystems(4).set_sources([place("one", "P_A.ALO"), place("two", "P_A.ALO", 50.),
                                            place("three", "P_B.ALO")], a)
    if mode == "worker":
        sim.start_worker()
    dts = np.random.default_rng(6).uniform(1 / 140, 1 / 25, frames)
    for dt in dts:
        sim.advance(dt, 0. if mode == "budget" else None)
    sim.flush()
    sim.stop_worker()
    return sim


def test_queued_steps_reach_the_same_states():
    """The view's queue (on a budget or on the worker) runs each system's
    steps in order with the same times: the same particles as at once."""
    now = _queued_run("now")
    camera = S.Camera.from_matrices(*[np.asarray(m, float) for m in CAMERA.matrices(640, 480)[1:]])
    expected = [(s.key, b.instance, b.vertices.tobytes()) for s, b in now.batches(camera)]
    assert expected
    for mode in ("budget", "worker"):
        sim = _queued_run(mode)
        assert sim.pending == 0 and _states(sim) == _states(now), mode
        assert [(s.key, b.instance, b.vertices.tobytes()) for s, b in sim.batches(camera)] == expected, mode


def test_a_budget_spreads_the_steps_and_holds_their_systems():
    a = assets(**{"P_A.ALO": system(spread()), "P_B.ALO": system(spread(1))})
    sim = S.ParticleSystems().set_sources([place("one", "P_A.ALO"), place("two", "P_B.ALO")], a)
    sim.advance(.1, 0.)              # the first op only: P_A's step
    first, second = (g.batch for g in sim.groups)
    assert sim.pending == 3 and first.held and second.held     # P_A snapshot, P_B step and snapshot
    version = sim.version
    for _ in range(S.MAX_STEP_LAG):
        sim.advance(.001, 0.)
    assert sim.pending == 0 and not first.held and not second.held
    assert sim.version > version
    assert all(s.cache["key"] == g.batch.changes for g in sim.groups for s in g.batch.emitters)


def test_the_worker_waits_for_the_frame_and_flush_overrides():
    a = assets(**{"P_A.ALO": system(spread())})
    sim = S.ParticleSystems().set_sources([place("one", "P_A.ALO")], a)
    sim.start_worker()
    try:
        sim.frame_begin()
        sim.advance(.1)
        assert sim.pending == 2                 # step, snapshot: the frame is still running
        sim.flush()                             # no deadlock: a flush runs the work now
        assert sim.pending == 0 and not sim.groups[0].batch.held
        sim.frame_end(1e30)
        sim.advance(.1)
        sim.flush()
        assert sim.pending == 0
    finally:
        sim.stop_worker()
    sim.advance(.1)                             # without the worker: at once
    assert sim.pending == 0


def test_a_worker_failure_reaches_the_frame():
    scene = scene_with([place("one", "P_A.ALO")], assets(**{"P_A.ALO": system(spread())}))
    scene.set_worker(True)
    scene.sync(CAMERA, 640, 480, .1)
    scene.sim.flush()

    def broken(dt):
        raise ValueError("boom")
    scene.sim.groups[0].batch.step = broken
    scene.sync(CAMERA, 640, 480, .2)
    with pytest.raises(RuntimeError, match="boom"):
        scene.sim.flush()
    with pytest.raises(RuntimeError, match="boom"):
        scene.sync(CAMERA, 640, 480, .1)
    scene.close()
    assert scene.sim._worker is None


def test_a_held_systems_changes_show_when_its_work_is_done():
    a = assets(**{"P_A.ALO": system(spread())})
    sim = S.ParticleSystems().set_sources([place("one", "P_A.ALO")], a)
    batch_ = sim.groups[0].batch
    batch_.queued, batch_.held = 2, True
    version = sim.version
    sim._finish(batch_, True)                   # a snapshot that changed what is shown
    assert sim.version == version and batch_.held
    sim._finish(batch_, False)                  # then work that changed nothing
    assert sim.version == version + 1 and not batch_.held


def test_hidden_water_leaves_the_particles_ground(monkeypatch):
    """pass53 section 14 (DECOMPILED): the editor's water flag also gates
    the water plane in the particles' ground test. Hiding the Water layer
    gives the systems a ground without it at the next frame, and showing it
    again brings it back, without restarting the systems."""
    monkeypatch.setattr(S, "water_table", lambda document: 12.5)
    levels = []
    monkeypatch.setattr(S, "ground_collider", lambda heights, level=None: levels.append(level) or ("ground", level))
    scene = scene_with([place("one", "P_A.ALO")], assets(**{"P_A.ALO": system(spread())}))
    scene.sync(CAMERA, 640, 480, .1)
    assert levels == [12.5] and scene.sim._ground == ("ground", 12.5)
    sim = scene.sim
    scene.set_water_visible(True)            # unchanged: no new ground
    scene.sync(CAMERA, 640, 480, .1)
    assert levels == [12.5]
    scene.set_water_visible(False)
    assert scene.water_level() is None
    scene.sync(CAMERA, 640, 480, .1)
    assert levels == [12.5, None] and scene.sim._ground == ("ground", None) and scene.sim is sim
    scene.set_water_visible(True)
    scene.sync(CAMERA, 640, 480, .1)
    assert levels == [12.5, None, 12.5] and scene.sim is sim
