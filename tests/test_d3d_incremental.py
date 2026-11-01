"""Edits rebuild only the terrain chunks, water chunks and particle work they
touch, and leave the same device content as a full rebuild (fake renderers)."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import particle_scene as S
from tededit.d3d import scene as scene_module
from tededit.d3d import terrain_passes
from tededit.d3d import water as water_module
from tededit.d3d import water_scene as water_scene_module
from tededit.d3d.camera import EditorCamera
from tededit.d3d.renderer import RendererError
from tededit.d3d.scene import TerrainScene
from tededit.d3d.terrain_lighting import terrain_lighting
from tededit.model import ObjectInfo
from test_d3d_particle_scene import CAMERA, assets, place, scene_with, spread
from test_d3d_water import settings as water_settings
from test_d3d_water_scene import WaterRenderer
from test_particle_alo import system
from test_ui_smoke import synthetic_model

CAMERA_D3D = EditorCamera((300, 300, 0), 35, 0, 900)
COUNTED = ("set_mesh", "create_alpha_texture", "load_texture", "set_prim_mesh", "bake_texture", "render_target",
           "release_mesh", "release_texture", "delete_param_block")


class CountingRenderer(WaterRenderer):
    """Counts the calls that build or release device content."""

    def __init__(self):
        super().__init__()
        self.calls = Counter()
        for name in COUNTED:
            method = getattr(self, name)
            setattr(self, name, self._counted(name, method))

    def _counted(self, name, method):
        def call(*args, **kwargs):
            self.calls[name] += 1
            return method(*args, **kwargs)
        return call


def land_model(heights=None, layers=None):
    """A 63 x 63 map: 2 x 2 chunks, slot 1 under a patch of slot 2."""
    if heights is None:
        heights = np.fromfunction(lambda r, c: (c - 20.) * 2 + np.sin(r), (63, 63), dtype=np.float32)
    if layers is None:
        layers = np.ones((63, 63), dtype=np.uint8)
        layers[5:12, 40:50] = 2
    return replace(synthetic_model(), width=63, height=63, heights=heights, layers=layers)


LIBRARY = SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect"))
TEXTURES = {1: b"one", 2: b"two", (1, "normal"): b"n1", "cloud": b"cloud"}


def terrain(model, renderer=None):
    renderer = renderer or CountingRenderer()
    scene = TerrainScene(renderer, LIBRARY)
    scene.set_model(model)
    scene.set_texture_bytes(TEXTURES)
    scene.sync(CAMERA_D3D, 640, 480)
    return scene, renderer


def content(scene, renderer):
    """The scene's device content by value: per chunk its mesh arrays and
    whole-chunk list, per draw its range and its block's bound values."""
    def resource(value):
        value = int(value)
        if value in renderer.alpha_data:
            return ("alpha", renderer.alpha_data[value].tobytes())
        return ("texture", renderer.texture_data.get(value))
    chunks = {key: (tuple(a.tobytes() for a in renderer.mesh_data[mesh]), start, count)
              for key, (mesh, start, count) in scene.chunk_meshes.items()}
    draws = []
    for effect, mesh, start, count, block, preset in scene.draws:
        values = {key: (resource(v) if key.endswith("Texture") else np.asarray(v).tobytes())
                  for key, v in renderer.block_values[block].items()}
        draws.append((list(scene.chunk_meshes).index(next(k for k, v in scene.chunk_meshes.items() if v[0] == mesh)),
                      start, count, preset, sorted(values.items())))
    return list(chunks), chunks, draws


def raised(model, row, col, amount=7.):
    heights = model.heights.copy()
    heights[row, col] += amount
    return replace(model, heights=heights)


def test_incremental_normals_match_the_whole_map(monkeypatch):
    monkeypatch.setattr(terrain_passes, "_NORMALS_CACHE", [])
    monkeypatch.setattr(terrain_passes, "NORMALS_STATS", {"full": 0, "partial": 0})
    rng = np.random.default_rng(7)
    z = (rng.random((94, 125)) * 300).astype(np.float32)
    terrain_passes.editor_normals(z)
    for r, c in ((0, 0), (93, 124), (40, 60), (31, 62), (0, 70)):
        z = z.copy()
        z[max(r - 2, 0):r + 2, max(c - 3, 0):c + 1] += 11.
        expected = terrain_passes.quantize_normals(terrain_passes.stencil_normals(z))
        assert terrain_passes.editor_normals(z).tobytes() == expected.tobytes()
    assert terrain_passes.NORMALS_STATS == {"full": 1, "partial": 5}
    assert terrain_passes.editor_normals(z.copy()) is terrain_passes.editor_normals(z)  # a cache hit


def test_terrain_passes_read_slot_iterables_once():
    """The trace verifiers pass generators; every chunk takes the same sets."""
    slots = land_model().layers.copy()
    slots[40:50, 3:9] = 3
    def key(passes):
        return [(p.cx, p.cy, p.slot, p.alpha.tobytes()) for p in passes]
    expected = key(terrain_passes.terrain_passes(slots, {3}, {2}))
    assert key(terrain_passes.terrain_passes(slots, (s for s in [3]), (s for s in [2]))) == expected
    assert len({p[:2] for p in expected}) == 4


def test_chunks_touching_counts_shared_edges():
    changed = np.zeros((63, 63), dtype=bool)
    changed[10, 10] = True
    assert terrain_passes.chunks_touching(changed) == [(0, 0)]
    changed[31, 45] = True  # chunk rows 0 and 1 share row 31
    assert terrain_passes.chunks_touching(changed) == [(0, 0), (1, 0), (1, 1)]
    assert terrain_passes.chunks_touching(np.zeros((63, 63), dtype=bool)) == []


def test_a_height_edit_rebuilds_only_the_chunks_it_touches():
    model = land_model()
    scene, renderer = terrain(model)
    assert renderer.calls["set_mesh"] == 4 and scene.rebuilt_chunks == ((0, 0), (1, 0), (0, 1), (1, 1))
    lighting, generation, serials = scene.lighting, scene.generation, dict(scene.chunk_serials)
    passes = len(scene.chunk_pass_inputs((0, 0)))
    renderer.calls.clear()
    model = raised(model, 10, 10)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.rebuilt_chunks == ((0, 0),)
    assert renderer.calls["set_mesh"] == 1 and renderer.calls["release_mesh"] == 1
    assert renderer.calls["create_alpha_texture"] == renderer.calls["release_texture"] == passes
    assert renderer.calls["load_texture"] == 0  # the shared colour, normal and cloud textures stay
    assert scene.lighting is lighting and scene.generation == generation + 1
    assert {k: v for k, v in scene.chunk_serials.items() if v != serials[k]}.keys() == {(0, 0)}
    # A height beside a chunk edge moves the neighbour's normals too.
    renderer.calls.clear()
    model = raised(model, 30, 10)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.rebuilt_chunks == ((0, 0), (0, 1)) and renderer.calls["set_mesh"] == 2
    fresh, fresh_renderer = terrain(model)
    assert content(scene, renderer) == content(fresh, fresh_renderer)


def test_an_object_edit_rebuilds_no_terrain():
    model = land_model()
    scene, renderer = terrain(model)
    lighting, generation, draws = scene.lighting, scene.generation, scene.draws
    renderer.calls.clear()
    moved = replace(model, objects=(ObjectInfo(7, 0xABCD, (300, 200, 5), (0, 0, 90), True),),
                    heights=model.heights.copy(), layers=model.layers.copy())
    scene.set_model(moved)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.rebuilt_chunks == () and not renderer.calls
    assert scene.lighting is lighting and scene.generation == generation and scene.draws == draws


def test_texture_paint_rebuilds_only_its_chunks_and_a_new_slot_rebuilds_all():
    model = land_model()
    scene, renderer = terrain(model)
    renderer.calls.clear()
    layers = model.layers.copy()
    layers[40:44, 40:44] = 2
    model = replace(model, layers=layers)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.rebuilt_chunks == ((1, 1),) and renderer.calls["set_mesh"] == 1
    fresh, fresh_renderer = terrain(model)
    assert content(scene, renderer) == content(fresh, fresh_renderer)
    # A slot the map did not hold needs its textures and the layer lighting.
    layers = layers.copy()
    layers[50, 5] = 3
    scene.set_model(replace(model, layers=layers))
    scene.sync(CAMERA_D3D, 640, 480)
    assert len(scene.rebuilt_chunks) == 4


def placeholders(model, renderer=None):
    """The first frame's scene: built before the textures arrive."""
    renderer = renderer or CountingRenderer()
    scene = TerrainScene(renderer, LIBRARY)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.failures and renderer.calls["set_mesh"] == 4
    renderer.calls.clear()
    return scene, renderer


def test_a_texture_delivery_keeps_the_chunks_and_records_the_blocks_again():
    model = land_model()
    scene, renderer = placeholders(model)
    generation, serials, blocks = scene.generation, dict(scene.chunk_serials), len(scene.draws)
    released = len(renderer.released)
    scene.set_texture_bytes(TEXTURES)
    scene.sync(CAMERA_D3D, 640, 480)
    assert renderer.calls["set_mesh"] == renderer.calls["create_alpha_texture"] == renderer.calls["release_mesh"] == 0
    # The device refuses to release a texture a block still holds (tr_release_texture).
    assert [kind for kind, _ in renderer.released[released:]] == ["block"] * blocks + ["texture"] * 5
    # The cloud and slots 1 and 2's colour and normal maps, and nothing else.
    assert renderer.calls["load_texture"] == renderer.calls["release_texture"] == 5
    assert renderer.calls["delete_param_block"] == blocks and len(scene.draws) == blocks
    assert scene.failures == [] and scene.generation == generation + 1 and scene.rebuilt_chunks == ()
    assert all(scene.chunk_serials[key] != serials[key] for key in serials)   # the water bake draws them again
    fresh, fresh_renderer = terrain(model)
    assert content(scene, renderer) == content(fresh, fresh_renderer)
    renderer.calls.clear()
    scene.sync(CAMERA_D3D, 640, 480)
    assert not renderer.calls
    # The same bytes again change nothing.
    scene.set_texture_bytes(dict(TEXTURES))
    scene.sync(CAMERA_D3D, 640, 480)
    assert not renderer.calls and scene.generation == generation + 1


def test_a_texture_delivery_with_a_paint_or_a_new_document_matches_a_full_rebuild():
    model = land_model()
    scene, renderer = placeholders(model)
    layers = model.layers.copy()
    layers[40:44, 40:44] = 2
    model = replace(model, layers=layers)
    scene.set_model(model)
    scene.set_texture_bytes(TEXTURES)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.rebuilt_chunks == ((1, 1),) and renderer.calls["set_mesh"] == 1
    fresh, fresh_renderer = terrain(model)
    assert content(scene, renderer) == content(fresh, fresh_renderer)
    # Another document reads every input again: the textures ride on the full rebuild.
    renderer.calls.clear()
    scene.set_document(object())
    scene.set_texture_bytes({1: b"one"})
    scene.sync(CAMERA_D3D, 640, 480)
    assert renderer.calls["set_mesh"] == 4 and not scene._retexture


def test_a_failed_texture_delivery_keeps_the_placeholders_and_is_retried():
    model = land_model()
    scene, renderer = placeholders(model)
    before = content(scene, renderer)
    load = renderer.load_texture
    failing = [True]

    def flaky(data):
        if failing[0] and data == b"two":
            failing[0] = False
            raise RendererError("device lost", -1)
        return load(data)

    renderer.load_texture = flaky
    scene.set_texture_bytes(TEXTURES)
    with pytest.raises(RendererError):
        scene.sync(CAMERA_D3D, 640, 480)
    assert content(scene, renderer) == before and scene.failures
    assert renderer.calls["release_texture"] == renderer.calls["load_texture"] == 3   # the partial set is released
    scene.sync(CAMERA_D3D, 640, 480)
    fresh, fresh_renderer = terrain(model)
    assert content(scene, renderer) == content(fresh, fresh_renderer)


def test_a_texture_delivery_rebakes_every_water_chunk(monkeypatch):
    model = land_model()
    renderer = CountingRenderer()
    settings = water_settings(water_module.MODE_WATER, level=1.)
    monkeypatch.setattr(water_scene_module, "water_settings", lambda document, env=None: settings)
    land, _ = placeholders(model, renderer)
    scene = water_scene_module.WaterScene(renderer, LIBRARY)
    scene.set_model(model)
    scene.set_document(object())
    scene.set_lighting(land.lighting)
    scene.set_terrain(land)
    scene.set_texture_bytes({water_scene_module.water_texture_key(role): name.encode()
                             for role, name in settings.texture_names.items()})
    scene.sync(CAMERA_D3D, 640, 480, seconds=2.)
    assert renderer.calls["bake_texture"] == 4
    renderer.calls.clear()
    land.set_texture_bytes(TEXTURES)
    land.sync(CAMERA_D3D, 640, 480)
    scene.set_lighting(land.lighting)
    scene.sync(CAMERA_D3D, 640, 480, seconds=3.)
    assert renderer.calls["bake_texture"] == 4 and renderer.calls["set_prim_mesh"] == 0
    fresh, _, fresh_renderer = water(model, monkeypatch)
    assert water_content(scene, renderer) == water_content(fresh, fresh_renderer)


def test_hole_painting_matches_a_full_rebuild(monkeypatch):
    base = terrain_lighting(None, [1, 2])
    holes = replace(base, layers={1: base.layers[1], 2: replace(base.layers[2], hidden=True)})
    monkeypatch.setattr(scene_module, "terrain_lighting", lambda *args: holes)
    model = land_model()
    scene, renderer = terrain(model)
    layers = model.layers.copy()
    layers[33:40, 3:9] = 2
    model = replace(model, layers=layers)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.rebuilt_chunks == ((0, 1),)
    fresh, fresh_renderer = terrain(model)
    assert content(scene, renderer) == content(fresh, fresh_renderer)


def test_lighting_is_read_again_only_for_a_new_settings_revision(monkeypatch):
    reads = []
    real = scene_module.terrain_lighting
    monkeypatch.setattr(scene_module, "terrain_lighting", lambda *args: reads.append(args) or real(None, *args[1:]))
    document = SimpleNamespace(settings_revision=(object(), b"opened"))
    model = land_model()
    scene = TerrainScene(CountingRenderer(), LIBRARY)
    reads.clear()  # the constructor's default lighting
    scene.set_document(document)
    scene.set_model(model)
    scene.set_texture_bytes(TEXTURES)
    scene.sync(CAMERA_D3D, 640, 480)
    lighting = scene.lighting
    assert len(reads) == 1
    scene.set_document(document)
    scene.set_model(raised(model, 5, 5))
    scene.sync(CAMERA_D3D, 640, 480)
    assert len(reads) == 1 and scene.lighting is lighting
    # A settings edit reads again; equal values keep the lighting and every chunk.
    document.settings_revision = (object(), b"opened")
    scene.set_document(document)
    scene.sync(CAMERA_D3D, 640, 480)
    assert len(reads) == 2 and scene.lighting is lighting and scene.rebuilt_chunks == ()
    changed = replace(lighting, fog_enabled=not lighting.fog_enabled)
    monkeypatch.setattr(scene_module, "terrain_lighting", lambda *args: changed)
    document.settings_revision = (object(), b"opened")
    scene.set_document(document)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.lighting is changed and len(scene.rebuilt_chunks) == 4


def water(model, monkeypatch, renderer=None):
    renderer = renderer or CountingRenderer()
    settings = water_settings(water_module.MODE_WATER, level=1.)
    monkeypatch.setattr(water_scene_module, "water_settings", lambda document, env=None: settings)
    land, _ = terrain(model, renderer)
    scene = water_scene_module.WaterScene(renderer, LIBRARY)
    scene.set_model(model)
    scene.set_document(object())
    scene.set_lighting(land.lighting)
    scene.set_terrain(land)
    scene.set_texture_bytes({water_scene_module.water_texture_key(role): name.encode()
                             for role, name in settings.texture_names.items()})
    scene.sync(CAMERA_D3D, 640, 480, seconds=2.)
    return scene, land, renderer


def water_content(scene, renderer):
    meshes = [(renderer.prim_meshes[d[1]][0].tobytes(), renderer.prim_meshes[d[1]][2].tobytes(), d[2:])
              for d in scene.draws]
    baked = [(tuple(a.tobytes() for a in renderer.mesh_data[d[1]]), d[2:4], d[5:]) for d in scene._baked_draws]
    return meshes, baked


def test_a_height_edit_rebuilds_and_rebakes_only_its_water_chunks(monkeypatch):
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    assert renderer.calls["bake_texture"] == 4
    renderer.calls.clear()
    model = raised(model, 10, 10, -40.)
    for each in (land, scene):
        each.set_model(model)
    land.sync(CAMERA_D3D, 640, 480)
    scene.set_lighting(land.lighting)
    scene.sync(CAMERA_D3D, 640, 480, seconds=3.)
    assert renderer.calls["bake_texture"] == 1 and renderer.calls["load_texture"] == 0
    assert renderer.calls["set_prim_mesh"] == 1  # chunk (0, 0)'s water only
    fresh, _, fresh_renderer = water(model, monkeypatch)
    assert water_content(scene, renderer) == water_content(fresh, fresh_renderer)
    # The rest of the frame: its targets render again, the bake does not.
    renderer.calls.clear()
    scene.sync(CAMERA_D3D, 640, 480, seconds=4.)
    assert renderer.calls["bake_texture"] == 0 and renderer.calls["set_prim_mesh"] == 0


def test_an_object_edit_rebuilds_no_water(monkeypatch):
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    renderer.calls.clear()
    moved = replace(model, objects=(), heights=model.heights.copy())
    for each in (land, scene):
        each.set_model(moved)
    land.sync(CAMERA_D3D, 640, 480)
    scene.set_lighting(land.lighting)
    scene.sync(CAMERA_D3D, 640, 480, seconds=3.)
    built = {name: n for name, n in renderer.calls.items() if name != "render_target"}
    assert built == {} and not scene._dirty


def particle_scene(model):
    scene = scene_with([place("one", "P_A.ALO")], assets(**{"P_A.ALO": system(spread())}))
    scene.step_budget = S.STEP_BUDGET       # the view's queued steps (these tests count flushes)
    scene.set_model(model)
    scene.sync(CAMERA, 640, 480, .1)
    flushes = []
    real = scene.sim.flush
    scene.sim.flush = lambda: flushes.append(1) or real()
    sources = []
    real_sources = scene.sim.set_sources
    scene.sim.set_sources = lambda *args: sources.append(args) or real_sources(*args)
    return scene, flushes, sources


def test_particles_wait_for_no_step_after_an_unrelated_edit():
    model = land_model()
    scene, flushes, sources = particle_scene(model)
    scene.set_model(replace(model, heights=model.heights.copy()))
    scene.sync(CAMERA, 640, 480, .1)
    assert flushes == [] and sources == []
    # New heights move the ground; the placements are unchanged.
    model = raised(model, 3, 3)
    scene.set_model(model)
    scene.sync(CAMERA, 640, 480, .1)
    assert flushes == [] and sources == []
    assert all(group.batch.ground is scene.sim._ground for group in scene.sim.groups)
    assert scene.sim._ground(np.zeros((1, 3)), np.zeros((1, 3))) is not None
    # Moved objects re-place the sources.
    scene.set_model(replace(model, objects=model.objects[:1]))
    scene.sources = lambda: [place("one", "P_A.ALO", 30.)]
    scene.sync(CAMERA, 640, 480, .1)
    assert len(sources) == 1


def test_a_new_ground_waits_behind_queued_steps():
    sim = S.ParticleSystems().set_sources([place("one", "P_A.ALO")], assets(**{"P_A.ALO": system(spread())}))
    old, new = object(), object()
    sim.set_ground(old)
    batch = sim.groups[0].batch
    assert batch.ground is old and not sim.pending
    sim.advance(.2, budget=0.)        # a step runs now, its snapshot stays queued
    assert sim.pending == 1 and batch.queued == 1
    sim.set_ground(new)
    assert batch.ground is old and sim.pending == 2
    sim.flush()
    assert batch.ground is new and batch.queued == 0 and not batch.held


def test_a_pending_reset_in_a_geometry_rebuild_retries_the_targets(monkeypatch):
    from tededit.d3d.renderer import RendererError
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    scene.set_model(replace(model, heights=None))
    scene.sync(CAMERA_D3D, 640, 480)
    assert not scene._targets and not scene.draws
    real = renderer.create_target
    calls = []
    def flaky(*args):
        calls.append(1)
        if len(calls) == 1:
            raise RendererError("device lost", status=-4)
        return real(*args)
    monkeypatch.setattr(renderer, "create_target", flaky)
    scene.set_model(model)
    with pytest.raises(RendererError):
        scene.sync(CAMERA_D3D, 640, 480)
    scene.sync(CAMERA_D3D, 640, 480)
    assert scene.draws and set(scene._targets) == {"sky_cube", "reflection", "refraction"}


def test_returning_to_the_built_map_resumes_suspended_water(monkeypatch):
    from tededit.d3d.renderer import RendererError
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    draws = len(scene.draws)
    real = renderer.load_texture
    monkeypatch.setattr(renderer, "load_texture",
                        lambda data: (_ for _ in ()).throw(RendererError("device lost", status=-4)))
    scene.set_model(replace(model, heights=np.zeros((94, 94), dtype=np.float32), layers=None))
    with pytest.raises(RendererError):
        scene.sync(CAMERA_D3D, 640, 480)
    scene.suspend()  # as the view does after a failure
    monkeypatch.setattr(renderer, "load_texture", real)
    scene.set_model(model)  # Undo
    scene.sync(CAMERA_D3D, 640, 480)
    assert not scene.suspended and len(scene.draws) == draws


def test_a_failed_water_chunk_is_retried_by_the_next_edit(monkeypatch):
    from tededit.d3d.renderer import RendererError
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    real = renderer.set_prim_mesh
    monkeypatch.setattr(renderer, "set_prim_mesh", lambda *args: (_ for _ in ()).throw(RendererError("busy")))
    model = raised(model, 10, 10, -40.)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert any("(0, 0) skipped" in f for f in scene.failures)
    monkeypatch.setattr(renderer, "set_prim_mesh", real)
    model = raised(model, 50, 50, -40.)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert not scene.failures
    fresh, _, fresh_renderer = water(model, monkeypatch)
    assert water_content(scene, renderer)[0] == water_content(fresh, fresh_renderer)[0]


def test_a_reloaded_terrain_effect_rebakes_even_with_a_reused_id(monkeypatch):
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    effect = land.effect
    monkeypatch.setattr(renderer, "load_effect", lambda data: effect)  # the native id comes back
    land.reload_effect()
    assert land.effect == effect
    renderer.calls.clear()
    scene.sync(CAMERA_D3D, 640, 480)
    assert renderer.calls["bake_texture"] == 4


def test_heights_changed_in_place_still_reach_the_water_and_the_particles(monkeypatch):
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    model.heights[10, 10] -= 40.
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    fresh, _, fresh_renderer = water(model, monkeypatch)
    assert water_content(scene, renderer)[0] == water_content(fresh, fresh_renderer)[0]
    particles = land_model()
    sim_scene, flushes, sources = particle_scene(particles)
    ground = sim_scene.sim._ground
    particles.heights[3, 3] += 50.
    sim_scene.set_model(replace(particles))  # a new model sharing the changed array
    sim_scene.sync(CAMERA, 640, 480, .1)
    assert sim_scene.sim._ground is not ground and flushes == []


def test_the_same_model_with_heights_changed_in_place_moves_the_ground():
    model = land_model()
    scene, flushes, sources = particle_scene(model)
    ground = scene.sim._ground
    model.heights[3, 3] += 50.
    scene.set_model(model)
    scene.sync(CAMERA, 640, 480, .1)
    assert scene.sim._ground is not ground and flushes == []


def test_failed_water_chunks_and_textures_are_retried_by_any_later_change(monkeypatch):
    from tededit.d3d.renderer import RendererError
    model = land_model()
    scene, land, renderer = water(model, monkeypatch)
    draws = len(scene.draws)
    real_mesh, real_texture = renderer.set_prim_mesh, renderer.load_texture
    monkeypatch.setattr(renderer, "set_prim_mesh", lambda *args: (_ for _ in ()).throw(RendererError("busy")))
    model = raised(model, 10, 10, -40.)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert len(scene.draws) == draws - 1
    monkeypatch.setattr(renderer, "set_prim_mesh", real_mesh)
    scene.set_model(replace(model, objects=()))  # an object edit: no geometry changed
    scene.sync(CAMERA_D3D, 640, 480)
    assert len(scene.draws) == draws and not scene.failures
    # A texture that failed to load is loaded again by the next height edit.
    def failing(data):
        if data != solid_texture(255, 255, 255):
            raise RendererError("busy")
        return real_texture(data)
    from tededit.d3d.scene import solid_texture
    monkeypatch.setattr(renderer, "load_texture", failing)
    textures = dict(scene._texture_bytes)
    first = next(iter(textures))
    scene.set_texture_bytes({**textures, first: textures[first] + b"2"})
    scene.sync(CAMERA_D3D, 640, 480)
    assert any("failed to load" in f for f in scene.failures)
    monkeypatch.setattr(renderer, "load_texture", real_texture)
    model = raised(model, 50, 50, -40.)
    scene.set_model(model)
    scene.sync(CAMERA_D3D, 640, 480)
    assert not scene.failures
    assert set(scene._role_textures.values()) != {scene._role_textures["fow"]}
