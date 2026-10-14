"""The shadow darken pass (pass46) without a device."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import shadows as module
from tededit.d3d.prims import FVF_LINE
from tededit.d3d.renderer import COPY_FRAME_DRAW, FRAME_TEXTURE, TOPOLOGY_SCREEN, RendererError
from tededit.d3d.terrain_lighting import terrain_lighting


class ShadowRenderer:
    def __init__(self):
        self.next_id = 0
        self.effects, self.meshes, self.presets, self.matrices, self.released = {}, {}, {}, {}, []
        self.fail = {}

    def _id(self):
        self.next_id += 1
        return self.next_id

    def load_effect(self, data):
        if data in self.fail:
            raise self.fail[data]
        resource = self._id()
        self.effects[resource] = data
        return resource

    def select_engine_technique(self, effect):
        assert effect in self.effects

    def set_matrix(self, effect, key, value):
        self.matrices[effect, key] = np.asarray(value)

    def set_state_preset(self, preset, quads):
        self.presets[preset] = list(quads)

    def set_prim_mesh(self, vertices, fvf, indices=None):
        resource = self._id()
        self.meshes[resource] = (vertices.copy(), fvf, indices)
        return resource

    def release_effect(self, effect):
        self.released.append(("effect", effect))

    def release_mesh(self, mesh):
        self.released.append(("mesh", mesh))


def library():
    return SimpleNamespace(resolve=lambda name: SimpleNamespace(data=name.encode()))


def scene_for(lighting=None, soft=False):
    renderer = ShadowRenderer()
    scene = module.ShadowScene(renderer, library())
    scene.set_lighting(lighting or terrain_lighting(None))
    scene.set_soft(soft)
    scene.sync()
    return scene, renderer


def test_darken_colour_truncates_and_clears_alpha():
    lighting = replace(terrain_lighting(None), shadow_colour=(0.4, 0.4157, 0.6))
    assert module.darken_colour(lighting) == 0x666a99
    assert module.darken_colour(terrain_lighting(None)) == 0x7f7f7f    # 0.5 -> 127
    assert module.darken_colour(replace(lighting, shadow_colour=(2., -1., 1.))) == 0xff00ff
    vertices = module.darken_vertices(0x666a99)
    assert len(vertices) == 12 and set(vertices["colour"].tolist()) == {0x666a99}
    np.testing.assert_array_equal(vertices["position"][:6], vertices["position"][6:])
    assert set(map(tuple, vertices["position"][:, :2].tolist())) == {(-1, -1), (1, -1), (1, 1), (-1, 1)}
    assert not vertices["uv"][:6].any()
    # The blur quad's uv maps the frame copy top-down (v = 1 at the bottom).
    for position, uv in zip(vertices["position"][6:], vertices["uv"][6:]):
        assert tuple(uv) == ((position[0] + 1) / 2, (1 - position[1]) / 2)


def test_hard_darken_follows_the_volumes():
    scene, renderer = scene_for()
    assert sorted(renderer.effects.values()) == [b"StencilDarken"]
    assert scene.draws([]) == []          # no volumes, no darken (OBSERVED)
    draws = scene.draws([(1, 2, 0, 3, 4, -1, -1, -1, 0, -1)])
    effect, mesh = draws[0][:2]
    assert len(draws) == 1 and renderer.effects[effect] == b"StencilDarken"
    assert draws[0] == (effect, mesh, 0, 2, -1, module.DARKEN_PRESET, -1, -1, TOPOLOGY_SCREEN, -1)
    vertices, fvf, indices = renderer.meshes[mesh]
    assert fvf == FVF_LINE and indices is None and vertices["colour"][0] == 0x7f7f7f
    assert renderer.presets[module.DARKEN_PRESET] == list(module.DARKEN_STATES)
    assert scene.failures == [] and not scene.soft


def test_soft_darken_writes_alpha_copies_and_blurs():
    scene, renderer = scene_for(soft=True)
    assert scene.soft
    to_alpha, copy, blur = scene.draws([(1, 2, 0, 3, 4, -1, -1, -1, 0, -1)])
    assert renderer.effects[to_alpha[0]] == b"StencilDarkenToAlpha" and to_alpha[2:4] == (0, 2)
    assert copy == COPY_FRAME_DRAW
    assert renderer.effects[blur[0]] == b"StencilDarkenFinalBlur" and blur[2:4] == (6, 2)
    assert blur[7] == FRAME_TEXTURE and blur[8] == TOPOLOGY_SCREEN
    np.testing.assert_array_equal(renderer.matrices[blur[0], "WORLDVIEWPROJECTION"], np.eye(4))
    # Without destination alpha the darken stays hard, and says so.
    scene.set_destination_alpha(False)
    assert len(scene.draws([(1,)])) == 1 and "A8R8G8B8" in scene.failures[0]


def test_failures_fall_back_and_reset_propagates():
    renderer = ShadowRenderer()
    renderer.fail[b"StencilDarkenFinalBlur"] = RendererError("no ps_2_0")
    scene = module.ShadowScene(renderer, library())
    scene.set_lighting(terrain_lighting(None))
    scene.set_soft(True)
    scene.sync()
    assert not scene.soft and len(scene.draws([(1,)])) == 1
    assert any("StencilDarkenFinalBlur" in f and "no ps_2_0" in f for f in scene.failures)
    assert any("hard shadows" in f for f in scene.failures)
    # A pending device reset propagates; the effect is retried next time.
    reset = ShadowRenderer()
    reset.fail[b"StencilDarken"] = RendererError("reset", -4)
    scene = module.ShadowScene(reset, library())
    scene.set_lighting(terrain_lighting(None))
    with pytest.raises(RendererError):
        scene.sync()
    reset.fail.clear()
    scene.sync()
    assert scene.draws([(1,)]) and scene.failures == []


def test_colour_change_replaces_the_mesh_and_clear_releases_everything():
    scene, renderer = scene_for()
    first = scene.draws([(1,)])[0][1]
    scene.sync()
    assert scene.draws([(1,)])[0][1] == first      # unchanged colour: same mesh
    scene.set_lighting(replace(terrain_lighting(None), shadow_colour=(0.2, 0.2, 0.2)))
    scene.sync()
    second = scene.draws([(1,)])[0][1]
    assert second != first and ("mesh", first) in renderer.released
    assert renderer.meshes[second][0]["colour"][0] == 0x333333
    assert scene.reload_effect("StencilDarken") and not scene.reload_effect("Nothing")
    scene.clear()
    assert ("mesh", second) in renderer.released and scene.draws([(1,)]) == []
