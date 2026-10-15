"""Heat and bloom (pass47) without a device."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import post as module
from tededit.d3d.renderer import (CLEAR_DEPTH_DRAW, TOPOLOGY_CLEAR_COLOUR, TOPOLOGY_COPY_TARGET, TOPOLOGY_SCREEN,
                                  TOPOLOGY_SET_TARGET, Renderer, RendererError, UnknownParameterError,
                                  clear_colour_draw, copy_target_draw, set_target_draw)
from tededit.d3d.terrain_lighting import terrain_lighting


class PostRenderer:
    def __init__(self):
        self.next_id = 0
        self.effects, self.passes, self.targets, self.bindings = {}, {}, {}, {}
        self.blocks, self.presets, self.released = {}, {}, []
        self.recording = None
        self.fail = {}

    def _id(self):
        self.next_id += 1
        return self.next_id

    def load_effect(self, data):
        if data in self.fail:
            raise self.fail[data]
        effect = self._id()
        self.effects[effect] = data
        return effect

    def select_engine_technique(self, effect):
        assert effect in self.effects

    def set_effect_pass(self, effect, index):
        self.passes[effect] = index

    def set_prim_mesh(self, vertices, fvf, indices=None):
        self.quad = vertices.copy()
        return self._id()

    def set_state_preset(self, preset, quads):
        self.presets[preset] = list(quads)

    def create_target(self, width, height, cube=False):
        if "target" in self.fail:
            raise self.fail["target"]
        target = self._id()
        self.targets[target] = (width, height)
        return target

    def set_texture(self, effect, key, texture):
        if self.recording is not None:
            self.recording[1][key] = texture
        else:
            self.bindings[effect, key] = texture

    def begin_param_block(self, effect):
        self.recording = (effect, {})

    def set_vector(self, effect, key, value):
        self.recording[1][key] = np.asarray(value, dtype=np.float32)

    def set_float_array(self, effect, key, value):
        if key == "Missing":
            raise UnknownParameterError("no such key")
        self.recording[1][key] = np.asarray(value, dtype=np.float32)

    def end_param_block(self, effect):
        block = self._id()
        self.blocks[block] = self.recording
        self.recording = None
        return block

    def delete_param_block(self, block):
        self.released.append(("block", block))
        del self.blocks[block]

    def release_texture(self, texture):
        self.released.append(("texture", texture))

    def release_effect(self, effect):
        self.released.append(("effect", effect))

    def release_mesh(self, mesh):
        self.released.append(("mesh", mesh))


def library():
    return SimpleNamespace(resolve=lambda name: SimpleNamespace(data=name.encode()))


def scene_for(heat=True, bloom=False, lighting=None, size=(2271, 1250)):
    renderer = PostRenderer()
    scene = module.PostScene(renderer, library())
    scene.set_heat(heat)
    scene.set_bloom(bloom)
    scene.set_lighting(lighting or terrain_lighting(None))
    scene.sync(*size)
    return scene, renderer


def test_sizes_constants_and_quad():
    assert module.bloom_size(2271, 1250) == (567, 312)       # OBSERVED trace_p_bloomvar
    assert module.bloom_size(3, 2) == (1, 1)
    np.testing.assert_allclose(module.resolution_constants(567, 312), (567, 312, .5 / 567, .5 / 312))
    quad = module.quad_vertices()
    # The engine's strip (-1.005 .. 1.005) as two triangles.
    assert len(quad) == 6 and set(np.abs(quad["position"][:, :2]).ravel().tolist()) == {np.float32(1.005)}


def test_defaults_are_the_editors_view_menu():
    scene = module.PostScene(PostRenderer(), library())
    assert scene.heat and not scene.bloom


def test_heat_tail_copies_clears_and_composites():
    scene, renderer = scene_for()
    assert sorted(renderer.effects.values()) == [b"SceneHeat"]
    t = scene._targets
    assert renderer.targets[t["scene"]] == renderer.targets[t["distortion"]] == (2271, 1250)
    heat_draw = (9, 9, 0, 3, 4, 18, -1, -1, 0, -1)
    draws = scene.draws([heat_draw])
    assert draws[:3] == [copy_target_draw(t["scene"]), clear_colour_draw(0x008080FF), heat_draw]
    assert draws[3] == copy_target_draw(t["distortion"]) and len(draws) == 5
    effect, mesh, start, count, block, preset, _, _, topology, _ = draws[4]
    assert renderer.effects[effect] == b"SceneHeat" and (start, count, topology) == (0, 2, TOPOLOGY_SCREEN)
    assert preset == module.HEAT_PRESET and renderer.presets[preset] == list(module.HEAT_STATES)
    assert renderer.bindings[effect, "SceneTexture"] == t["scene"]
    assert renderer.bindings[effect, "DistortionTexture"] == t["distortion"]
    np.testing.assert_allclose(renderer.blocks[block][1]["m_resolutionConstants"],
                               module.resolution_constants(2271, 1250))
    # Heat Debug keeps only the scene copy (OBSERVED trace_c_heatdebug: one
    # StretchRect, no 0x008080FF clear, no SceneHeat quad).
    assert not scene.heat_debug
    scene.set_heat_debug(True)
    assert scene.draws([]) == [copy_target_draw(t["scene"])]
    scene.set_heat_debug(False)
    scene.set_heat(False)
    assert scene.draws([heat_draw]) == []
    scene.set_heat_debug(True)
    assert scene.draws([]) == []


def test_bloom_chain_ping_pongs_with_the_env_constants():
    lighting = replace(terrain_lighting(None), bloom=(0.55, 0.7, 0.35))
    scene, renderer = scene_for(heat=False, bloom=True, lighting=lighting)
    t = scene._targets
    assert renderer.targets[t["bloom0"]] == renderer.targets[t["bloom1"]] == (567, 312)
    draws = scene.draws([(9,)])          # heat draws are ignored while Heat is off
    assert draws[0] == copy_target_draw(t["scene"]) and (9,) not in draws
    assert draws[1] == set_target_draw(t["bloom0"])
    roles = {effect: role for role, effect in scene._effects.items()}
    assert {renderer.passes[e] for e in roles} == {0, 1, 2}
    bright = draws[2]
    assert roles[bright[0]] == module.BRIGHT
    values = renderer.blocks[bright[4]][1]
    assert values["BloomCutoff"][0] == np.float32(0.55)
    np.testing.assert_allclose(values["m_resolutionConstants"], module.resolution_constants(567, 312))
    blurs = [d for d in draws if d[8] == TOPOLOGY_SCREEN and roles[d[0]] == module.BLUR]
    switches = [d[7] for d in draws if d[8] == TOPOLOGY_SET_TARGET]
    assert len(blurs) == module.BLOOM_ITERATIONS
    assert switches == [t["bloom0"], t["bloom1"], t["bloom0"], t["bloom1"], t["bloom0"], -1]
    for i, blur in enumerate(blurs):
        values = renderer.blocks[blur[4]][1]
        assert values["BloomIteration"][0] == i and values["BloomSize"][0] == np.float32(0.35)
        assert values["SceneTexture"] == (t["bloom1"] if i % 2 else t["bloom0"])
    assert draws[-2] == CLEAR_DEPTH_DRAW and roles[draws[-1][0]] == module.COMBINE
    assert renderer.blocks[draws[-1][4]][1]["BloomStrength"][0] == np.float32(0.7)
    assert renderer.bindings[draws[-1][0], "SceneTexture"] == t["bloom0"]
    assert renderer.bindings[bright[0], "SceneTexture"] == t["scene"]


def test_resize_and_env_changes_rebuild_only_what_changed():
    scene, renderer = scene_for(bloom=True)
    blocks, targets = dict(scene._blocks), dict(scene._targets)
    scene.sync(2271, 1250)
    assert scene._blocks == blocks and scene._targets == targets
    scene.set_lighting(replace(terrain_lighting(None), bloom=(0.2, 0.3, 0.4)))
    scene.sync(2271, 1250)
    assert scene._targets == targets and set(scene._blocks.values()).isdisjoint(blocks.values())
    scene.sync(640, 480)
    assert renderer.targets[scene._targets["bloom0"]] == (160, 120)
    assert all(("texture", t) in renderer.released for t in targets.values())
    scene.clear()
    assert scene.draws() == [] and not renderer.blocks


def test_failures_are_reported_and_reset_propagates():
    renderer = PostRenderer()
    renderer.fail[b"SceneBloom"] = RendererError("no ps_1_3")
    scene = module.PostScene(renderer, library())
    scene.set_bloom(True)
    scene.sync(100, 80)
    draws = scene.draws()
    assert any(d[8] == TOPOLOGY_SCREEN for d in draws) and not any(d[8] == TOPOLOGY_SET_TARGET for d in draws)
    assert scene.failures == ["Bloom unavailable (SceneBloom: no ps_1_3)"]
    assert scene.failures == scene.failures          # reported on every frame
    scene.set_bloom(False)
    assert scene.failures == []
    reset = PostRenderer()
    reset.fail["target"] = RendererError("reset", -4)
    scene = module.PostScene(reset, library())
    with pytest.raises(RendererError):
        scene.sync(100, 80)
    assert scene.draws() == []          # nothing marked current
    reset.fail.clear()
    scene.sync(100, 80)
    assert scene.draws() and scene.failures == []


def test_reload_replaces_the_effect():
    scene, renderer = scene_for(bloom=True)
    old = dict(scene._effects)
    assert scene.reload_effect("SceneBloom") and not scene.reload_effect("Missing")
    assert scene._effects[module.HEAT] == old[module.HEAT]
    assert all(scene._effects[r] != old[r] for r in (module.BRIGHT, module.BLUR, module.COMBINE))
    scene.sync(2271, 1250)
    assert scene.draws()[-1][0] == scene._effects[module.COMBINE]


def test_draw_records_pack_clear_colours_as_d3dcolor():
    packed = Renderer._draws([clear_colour_draw(0xFF8080FF), copy_target_draw(3), set_target_draw()])
    assert packed[0].start_index == np.int32(np.uint32(0xFF8080FF).view(np.int32))
    assert packed[0].topology == TOPOLOGY_CLEAR_COLOUR and packed[1].topology == TOPOLOGY_COPY_TARGET
    assert packed[1].texture == 3 and packed[2].texture == -1
    with pytest.raises(ValueError):
        clear_colour_draw(1 << 32)
    with pytest.raises(ValueError):
        Renderer._draws([(0, 0, -5, -1, -1, -1, -1, -1, TOPOLOGY_CLEAR_COLOUR, -1)])
