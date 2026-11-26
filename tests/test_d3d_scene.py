"""Shared scene setup and transactional reload using a fake native renderer."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d.camera import EditorCamera, TopDownCamera
from tededit.d3d.renderer import RendererError, UnknownParameterError
from tededit.d3d.scene import TerrainScene
from tededit.terrain import CELL_SIZE
from test_ui_smoke import synthetic_model


class FakeRenderer:
    def __init__(self):
        self.next_id = 0
        self.values = {}
        self.released = []
        self.reject_bind = False
        self.mesh_data = {}
        self.texture_data = {}
        self.alpha_data = {}
        self.block_values = {}

    def _id(self):
        self.next_id += 1
        return self.next_id

    def load_effect(self, data):
        if data == b"invalid":
            raise RendererError("D3DXCreateEffect: bad edited bytecode")
        return self._id()

    def load_texture(self, data):
        assert data in (b"raw texture", b"atlas", b"track") or (len(data) == 22 and data[2] == 2)
        resource = self._id()
        self.texture_data[resource] = data
        return resource

    def create_alpha_texture(self, alpha):
        assert alpha.shape == (32, 32) and alpha.dtype == np.uint8
        resource = self._id()
        self.alpha_data[resource] = alpha.copy()
        return resource

    def set_technique(self, effect, name):
        assert name == "bump"

    def begin_param_block(self, effect):
        assert getattr(self, "recording", None) is None
        self.recording = effect
        self.recorded = {}

    def end_param_block(self, effect):
        assert self.recording == effect
        self.recording = None
        resource = self._id()
        self.block_values[resource] = self.recorded.copy()
        return resource

    def delete_param_block(self, block):
        self.released.append(("block", block))
        self.block_values.pop(block, None)

    def set_render_state_preset(self, preset, pairs):
        self.preset = dict(pairs)

    def set_matrix_array(self, effect, key, value):
        self.set_vector(effect, key, value)

    def set_mesh(self, positions, normals, colors, indices):
        assert positions.shape == normals.shape and len(colors) == len(positions)
        resource = self._id()
        self.mesh_data[resource] = tuple(a.copy() for a in (positions, normals, colors, indices))
        return resource

    def set_matrix(self, effect, key, value):
        if self.reject_bind and key == "VIEW":
            self.reject_bind = False
            raise RendererError("SetMatrix failed")
        self.values[effect, key] = np.array(value)

    def set_vector(self, effect, key, value):
        self.values[effect, key] = np.array(value)
        if getattr(self, "recording", None) == effect:
            self.recorded[key] = np.array(value)

    set_float_array = set_vector
    set_texture = set_vector

    def set_state_preset(self, preset, quads):
        self.state_presets = getattr(self, "state_presets", {})
        self.state_presets[preset] = [tuple(map(int, q)) for q in quads]

    def set_prim_mesh(self, vertices, fvf, indices=None):
        # The real renderer's contract (Renderer.set_prim_mesh), so a caller
        # passing plain float rows fails here as it does on the device.
        vertices = np.ascontiguousarray(vertices)
        if vertices.ndim != 1 or not len(vertices) or vertices.dtype.names is None:
            raise ValueError("Prim vertices must be a nonempty structured array")
        if indices is not None and len(indices):
            indices = np.asarray(indices)
            if indices.dtype not in (np.uint16, np.uint32) or indices.ndim != 1 or indices.size % 3:
                raise ValueError("Prim indices must be a flat uint16/uint32 triangle list")
        resource = self._id()
        self.prim_meshes = getattr(self, "prim_meshes", {})
        self.prim_meshes[resource] = (vertices.copy(), fvf, None if indices is None else indices.copy())
        return resource

    def set_fixed_function(self, world, view, projection, lights, materials):
        materials = [materials] if isinstance(materials, bytes) else list(materials)
        self.fixed_function = (world, view, projection, list(lights), materials)

    def set_texture_transform(self, transform, matrix):
        self.texture_transforms = getattr(self, "texture_transforms", {})
        self.texture_transforms[transform] = np.array(matrix)

    def create_target(self, width, height, cube=False):
        resource = self._id()
        self.targets = getattr(self, "targets", {})
        self.targets[resource] = (width, height)
        return resource

    def release_effect(self, resource):
        self.released.append(("effect", resource))

    def release_mesh(self, resource):
        self.released.append(("mesh", resource))

    def release_texture(self, resource):
        # The device's rule (tr_release_texture): blocks go before their textures.
        for values in self.block_values.values():
            if any(key.endswith("Texture") and int(value) == resource for key, value in values.items()):
                raise RendererError("Delete parameter blocks before their textures", -3)
        self.released.append(("texture", resource))


def prepared_scene():
    renderer = FakeRenderer()
    library = SimpleNamespace(data=b"effect")
    library.resolve = lambda name: SimpleNamespace(data=library.data)
    scene = TerrainScene(renderer, library)
    camera = EditorCamera((50, 60, 7), 34, 70, 460)
    scene.set_model(synthetic_model())
    scene.set_texture_bytes({1: b"raw texture"})
    scene.sync(camera, 640, 480)
    return scene, camera


def test_scene_binds_camera_and_replaces_resources():
    scene, camera = prepared_scene()
    renderer = scene.renderer
    assert scene.draws[0][:2] == (scene.effect, scene.mesh)
    assert scene.draws[0][2:4] == (0, 31*31*2)
    world, view, projection = camera.matrices(640, 480)
    np.testing.assert_allclose(renderer.values[scene.effect, "WORLDVIEWPROJECTION"], world @ view @ projection)
    np.testing.assert_allclose(renderer.values[scene.effect, "EYE_POSITION"], (*camera.eye, 1))
    old = scene.mesh
    scene.set_model(synthetic_model())
    scene.sync(camera, 640, 480)
    assert scene.mesh == old and not renderer.released  # an equal model rebuilds nothing
    model = synthetic_model()
    model.heights[3, 4] += 5
    scene.set_model(model)
    scene.sync(camera, 640, 480)
    assert ("mesh", old) in renderer.released
    assert scene.mesh != old
    old_texture = scene.texture
    scene.set_texture_bytes({})
    scene.sync(camera, 640, 480)
    assert scene.draws and "using grey" in scene.failures[0]
    assert ("texture", old_texture) in renderer.released


def test_effect_reload_rebinds_and_failed_edits_keep_old_effect():
    scene, camera = prepared_scene()
    renderer = scene.renderer
    original = scene.effect
    scene.effects.data = b"invalid"
    with pytest.raises(RendererError, match="D3DXCreateEffect"):
        scene.reload_effect()
    assert scene.effect == original and ("effect", original) not in renderer.released
    scene.effects.data = b"new effect"
    renderer.reject_bind = True
    with pytest.raises(RendererError, match="SetMatrix"):
        scene.reload_effect()
    assert scene.effect == original and ("effect", original) not in renderer.released
    scene.reload_effect()
    assert scene.effect != original and ("effect", original) in renderer.released
    assert (scene.effect, "diffuseTexture") in renderer.values
    assert (scene.effect, "WORLDVIEWPROJECTION") in renderer.values


def test_unknown_optional_parameter_does_not_prevent_rendering():
    scene, camera = prepared_scene()
    def absent(effect, key, value):
        raise UnknownParameterError("Optional semantic absent", -2)
    scene.renderer.set_vector = absent
    scene.reload_effect()
    assert scene.draws
    assert (scene.effect, "EYE_POSITION") in scene._missing


def test_scene_chunk_pass_order_and_distinct_blocks():
    from dataclasses import replace
    from tededit.d3d.terrain_passes import terrain_passes
    scene, camera = prepared_scene()
    model = synthetic_model()
    slots = np.zeros((63, 63), dtype=np.uint8)
    slots[2:5, 2:5] = 1
    model = replace(model, heights=np.zeros((63, 63), dtype=np.float32), layers=slots)
    scene.set_model(model)
    scene.set_texture_bytes({0: b"raw texture", 1: b"raw texture"})
    scene.sync(camera, 640, 480)
    expected = list(terrain_passes(slots))
    assert len(scene.draws) == len(expected) == 5
    assert len({draw[1] for draw in scene.draws}) == 4
    renderer = scene.renderer
    for draw, p in zip(scene.draws, expected):
        effect, mesh, start, count, block, preset = draw
        values = renderer.block_values[block]
        np.testing.assert_array_equal(renderer.alpha_data[int(values["blendTexture"])], p.alpha)
        np.testing.assert_array_equal(renderer.mesh_data[mesh][-1][start:start+count*3], p.indices)
        np.testing.assert_array_equal(values["blendTexOffset"], p.blendTexOffset[:2])
        assert np.all(renderer.mesh_data[mesh][2] == 0xFFFFFFFF)
        assert renderer.mesh_data[mesh][0].shape == (1024, 3)
    assert scene.draws[1][2] == expected[0].indices.size
    assert renderer.preset[27] == 1 and renderer.preset[168] == 7 and renderer.preset[22] == 2
    old_blocks = [d[4] for d in scene.draws]
    scene.reload_effect()
    assert all(("block", b) in renderer.released for b in old_blocks)
    assert len(scene.draws) == 5 and not set(old_blocks) & {d[4] for d in scene.draws}


def test_generated_flat_normal_grey_and_cloud_fallbacks():
    from tededit.dds import decode_tga
    scene, _ = prepared_scene()
    pixels = [tuple(decode_tga(data)[0, 0]) for data in scene.renderer.texture_data.values() if data != b"raw texture"]
    assert (128, 128, 255, 255) in pixels and (255, 255, 255, 255) in pixels
    scene.set_texture_bytes({})
    scene.sync(EditorCamera((50, 60, 7), 34, 70, 460), 640, 480)
    assert any(tuple(decode_tga(data)[0, 0]) == (128, 128, 128, 255)
               for data in scene.renderer.texture_data.values() if data != b"raw texture")
    assert scene.failures and scene.draws


def test_cloud_planes_follow_the_scene_clock():
    """pass49: m_cloudTexU/V carry -velocity * seconds / size in w."""
    from dataclasses import replace
    scene, camera = prepared_scene()
    renderer = scene.renderer
    scene.lighting = scene._environment_lighting = replace(scene.lighting, cloud=(1000., (40., -20.)))
    scene.sync(camera, 640, 480, 2.5)
    np.testing.assert_allclose(renderer.values[scene.effect, "m_cloudTexU"], (.001, 0, 0, -.1))
    np.testing.assert_allclose(renderer.values[scene.effect, "m_cloudTexV"], (0, .001, 0, .05))
    scene.reload_effect()  # a reloaded effect gets the same clock
    np.testing.assert_allclose(renderer.values[scene.effect, "m_cloudTexU"], (.001, 0, 0, -.1))


# A 311 x 311 grid is 10 x 10 chunks of 31 cells.
CULL_GRID_VERTICES = 311
CULL_MAP_SIZE = (CULL_GRID_VERTICES - 1) * CELL_SIZE
CULL_CHUNK_COUNT = 100
VIEW_SIZE_PX = (640, 480)
# A corner camera sees under this share of the map's passes.
MAX_CORNER_VISIBLE_PASS_RATIO = 0.25
RANDOM_CAMERA_COUNT = 40
# Random cameras: targets up to this far off the map, and their pose ranges.
RANDOM_TARGET_MARGIN = 500.0
RANDOM_PITCH_DEG_RANGE = (10.0, 89.0)
RANDOM_YAW_DEG_RANGE = (0.0, 360.0)
RANDOM_DISTANCE_RANGE = (100.0, 4000.0)
CORNER_CAMERA = EditorCamera((150, 150, 0), 62, 30, 600)


def large_scene(seed: int = 3) -> TerrainScene:
    """A 10 x 10-chunk scene with rolling heights and three slots in patches,
    so every chunk has several passes and a real height range."""
    from dataclasses import replace
    rows, cols = np.mgrid[:CULL_GRID_VERTICES, :CULL_GRID_VERTICES]
    heights = (40 * np.sin(rows / 17) * np.cos(cols / 23)).astype(np.float32)
    slots = np.random.default_rng(seed).integers(0, 3, (CULL_GRID_VERTICES, CULL_GRID_VERTICES)).astype(np.uint8)
    library = SimpleNamespace(data=b"effect")
    library.resolve = lambda name: SimpleNamespace(data=library.data)
    scene = TerrainScene(FakeRenderer(), library)
    scene.set_model(replace(synthetic_model(), heights=heights, layers=slots))
    scene.set_texture_bytes({slot: b"raw texture" for slot in range(3)})
    return scene


def meshes_with_a_vertex_in_view(scene: TerrainScene, camera: EditorCamera | TopDownCamera) -> set[int]:
    """The chunk meshes with at least one vertex inside the frustum: the
    chunks a conservative cull must keep."""
    world, view, projection = camera.matrices(*VIEW_SIZE_PX)
    matrix = np.asarray(world, dtype=np.float64) @ view @ projection
    kept: set[int] = set()
    for mesh, *_ in scene.chunk_meshes.values():
        positions = scene.renderer.mesh_data[mesh][0].astype(np.float64)
        x, y, z, w = (np.c_[positions, np.ones(len(positions))] @ matrix).T
        if ((-w <= x) & (x <= w) & (-w <= y) & (y <= w) & (0 <= z) & (z <= w)).any():
            kept.add(mesh)
    return kept


def is_in_order_subset(part: list[tuple], whole: list[tuple]) -> bool:
    remaining = iter(whole)
    return all(any(item is candidate for candidate in remaining) for item in part)


def test_corner_camera_draws_only_the_chunks_it_sees() -> None:
    scene = large_scene()
    scene.sync(CORNER_CAMERA, *VIEW_SIZE_PX)
    every_pass = scene._draws
    assert len(scene.pass_inputs) == len(every_pass)
    assert len(scene.chunk_meshes) == len(scene.chunk_serials) == CULL_CHUNK_COUNT
    assert 0 < len(scene.draws) < len(every_pass) * MAX_CORNER_VISIBLE_PASS_RATIO
    assert is_in_order_subset(scene.draws, every_pass)
    assert meshes_with_a_vertex_in_view(scene, CORNER_CAMERA) <= {draw[1] for draw in scene.draws}


def test_whole_map_camera_draws_every_pass_in_chunk_order() -> None:
    scene = large_scene()
    scene.sync(TopDownCamera(0., CULL_MAP_SIZE, 0., CULL_MAP_SIZE, -60., 60.), *VIEW_SIZE_PX)
    assert [draw[1:3] for draw in scene.draws] == [entry[:2] for entry in scene.pass_inputs]
    assert scene.draws == scene._draws


def test_cull_keeps_every_chunk_with_a_vertex_in_view() -> None:
    scene = large_scene()
    rng = np.random.default_rng(11)
    for _ in range(RANDOM_CAMERA_COUNT):
        target = (*rng.uniform(-RANDOM_TARGET_MARGIN, CULL_MAP_SIZE + RANDOM_TARGET_MARGIN, 2), 0.)
        camera = EditorCamera(target, rng.uniform(*RANDOM_PITCH_DEG_RANGE), rng.uniform(*RANDOM_YAW_DEG_RANGE),
                              rng.uniform(*RANDOM_DISTANCE_RANGE))
        scene.sync(camera, *VIEW_SIZE_PX)
        assert meshes_with_a_vertex_in_view(scene, camera) <= {draw[1] for draw in scene.draws}


def test_camera_moving_within_the_visible_set_keeps_the_list() -> None:
    scene = large_scene()
    scene.sync(CORNER_CAMERA, *VIEW_SIZE_PX)
    # The same list object: the frame's draw list cache then hits at once.
    visible = scene._visible_draws
    scene.sync(EditorCamera((150.5, 150, 0), 62, 30, 600), *VIEW_SIZE_PX)
    assert scene._visible_draws is visible


def test_rebuilt_chunk_is_drawn_with_its_new_mesh() -> None:
    from dataclasses import replace
    scene = large_scene()
    scene.sync(CORNER_CAMERA, *VIEW_SIZE_PX)
    old_mesh = scene.chunk_meshes[0, 0][0]
    assert old_mesh in {draw[1] for draw in scene.draws}
    heights = scene._model.heights.copy()
    heights[5, 5] += 10
    scene.set_model(replace(scene._model, heights=heights))
    scene.sync(CORNER_CAMERA, *VIEW_SIZE_PX)
    new_mesh = scene.chunk_meshes[0, 0][0]
    drawn = {draw[1] for draw in scene.draws}
    assert new_mesh != old_mesh and new_mesh in drawn and old_mesh not in drawn
