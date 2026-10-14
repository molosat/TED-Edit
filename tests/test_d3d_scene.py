"""Shared scene setup and transactional reload using a fake native renderer."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d.camera import EditorCamera
from tededit.d3d.renderer import RendererError, UnknownParameterError
from tededit.d3d.scene import TerrainScene
from test_ui_smoke import synthetic_model


class FakeRenderer:
    def __init__(self):
        self.next_id = 0
        self.values = {}
        self.released = []
        self.reject_bind = False

    def _id(self):
        self.next_id += 1
        return self.next_id

    def load_effect(self, data):
        if data == b"invalid":
            raise RendererError("D3DXCreateEffect: bad edited bytecode")
        return self._id()

    def load_texture(self, data):
        assert data == b"raw texture"
        return self._id()

    def set_mesh(self, positions, normals, colors, indices):
        assert positions.shape == normals.shape and len(colors) == len(positions)
        return self._id()

    def set_matrix(self, effect, key, value):
        if self.reject_bind and key == "VIEW":
            self.reject_bind = False
            raise RendererError("SetMatrix failed")
        self.values[effect, key] = np.array(value)

    def set_vector(self, effect, key, value):
        self.values[effect, key] = np.array(value)

    set_float_array = set_vector
    set_texture = set_vector

    def release_effect(self, resource):
        self.released.append(("effect", resource))

    def release_mesh(self, resource):
        self.released.append(("mesh", resource))

    def release_texture(self, resource):
        self.released.append(("texture", resource))


def prepared_scene():
    renderer = FakeRenderer()
    library = SimpleNamespace(data=b"effect")
    library.resolve = lambda name: SimpleNamespace(data=library.data)
    scene = TerrainScene(renderer, library)
    camera = EditorCamera((50, 60, 7), 34, 70, 460)
    scene.set_model(synthetic_model())
    scene.set_texture_bytes({0: b"raw texture"})
    scene.sync(camera, 640, 480)
    return scene, camera


def test_scene_binds_camera_and_replaces_resources():
    scene, camera = prepared_scene()
    renderer = scene.renderer
    assert scene.draws == [(scene.effect, scene.mesh)]
    world, view, projection = camera.matrices(640, 480)
    np.testing.assert_allclose(renderer.values[scene.effect, "WORLDVIEWPROJECTION"], world @ view @ projection)
    np.testing.assert_allclose(renderer.values[scene.effect, "EYE_POSITION"], (*camera.eye, 1))
    old = scene.mesh
    scene.set_model(synthetic_model())
    scene.sync(camera, 640, 480)
    assert ("mesh", old) in renderer.released
    assert scene.mesh != old
    old_texture = scene.texture
    scene.set_texture_bytes({})
    scene.sync(camera, 640, 480)
    assert scene.draws == []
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
