"""The editor's full-frame passes after the transparent phase (pass47).

DECOMPILED FUN_1400ed350 / FUN_1400effc0, OBSERVED in every trace:

1. When Heat or Bloom is on, the frame is copied into the scene copy
   (StretchRect, point filter; a full-size A8R8G8B8 target).
2. Heat: the frame's colour is cleared to 0x008080FF (a neutral distortion,
   alpha 0), the heat phase draws (MeshHeat/RSkinHeat objects, farthest
   first), the frame is copied into the distortion copy, and SceneHeat.fx
   draws one full-screen quad: the scene copy sampled at an offset read from
   the distortion copy (DistortionAmount, the effect's default 0.25).
3. Bloom: SceneBloom.fx pass 0 (bright filter) draws the scene copy into a
   quarter-size target (truncated: 2271 x 1250 gives 567 x 312), pass 1 blurs
   it four times between that target and a second one (BloomIteration 0..3),
   depth and stencil are cleared and pass 2 adds the result to the frame
   (ONE, INVSRCCOLOR) scaled by BloomStrength. The env fields give
   BloomCutoff, BloomStrength and BloomSize.

The View menu defaults are the editor's: Heat on, Bloom off (pass47
section 7). View > Heat Distortions > Heat Debug (off) keeps the scene copy
but skips the clear, the distortion copy and the SceneHeat quad; the heat
items draw with the transparent phase instead (DECOMPILED FUN_1400ed350,
FUN_1400eff20, FUN_1400f0310; OBSERVED trace_c_heatdebug, pass51). Each draw's m_resolutionConstants is (w, h, 0.5 / w, 0.5 / h) of
the target it draws into. The quads are clip-space triangles drawn with
identity transforms (topology 3), where the engine draws a four-vertex strip
with float2 positions at +-1.005: the same pixels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .prims import FVF_LINE, LINE_VERTEX
from .renderer import (CLEAR_DEPTH_DRAW, STATE_SAMPLER, TOPOLOGY_SCREEN, RendererError, UnknownParameterError,
                       clear_colour_draw, copy_target_draw, set_target_draw)

if TYPE_CHECKING:
    from .terrain_lighting import TerrainLighting

HEAT, BLOOM = "SceneHeat", "SceneBloom"
# Bloom roles: one SceneBloom instance per pass (tr_set_effect_pass).
BRIGHT, BLUR, COMBINE = "bright", "blur", "combine"
BLOOM_PASSES = {BRIGHT: 0, BLUR: 1, COMBINE: 2}
# DECOMPILED FUN_1400ed350: the heat phase's clear colour (alpha 0).
HEAT_CLEAR = 0x008080FF
# DECOMPILED DAT_140f09244: blur passes; DAT_140bd6968: bloom target scale.
BLOOM_ITERATIONS = 4
BLOOM_SCALE = 0.25
# Render state preset id (terrain 0, prims 1..5, water 6/8/9, objects 7/14/18,
# sky 10..13 and 16, shadows 15, tracks from 32).
HEAT_PRESET = 17
# OBSERVED (trace_p_default draw 919): SceneHeat's samplers 0 (distortion)
# and 1 (scene) filter LINEAR, as the editor's earlier draws left them; the
# effect sets only stage 1's CLAMP addressing. D3DSAMP_MAGFILTER 5,
# MINFILTER 6, MIPFILTER 7, LINEAR 2.
HEAT_STATES = tuple((STATE_SAMPLER, stage, state, 2) for stage in (0, 1) for state in (5, 6, 7))
_NOT_READY = -4
# The engine's strip corners (OBSERVED vertex buffer: -1.005, 1.005) as two
# triangles: strip (0, 1, 2), (2, 1, 3).
_EDGE = np.float32(1.005)
_CORNERS = ((-_EDGE, -_EDGE), (_EDGE, -_EDGE), (-_EDGE, _EDGE),
            (-_EDGE, _EDGE), (_EDGE, -_EDGE), (_EDGE, _EDGE))


def bloom_size(width: int, height: int) -> tuple[int, int]:
    """The bloom targets' size: the frame's scaled by 0.25, truncated
    (DECOMPILED FUN_1400ea210; OBSERVED 567 x 312 for 2271 x 1250)."""
    return max(1, int(width * BLOOM_SCALE)), max(1, int(height * BLOOM_SCALE))


def resolution_constants(width: int, height: int) -> np.ndarray:
    """m_resolutionConstants for a target: (w, h, 0.5 / w, 0.5 / h)."""
    return np.array((width, height, .5 / width, .5 / height), dtype=np.float32)


def quad_vertices() -> np.ndarray:
    vertices = np.zeros(6, dtype=LINE_VERTEX)
    vertices["position"][:, :2] = _CORNERS
    return vertices


def _recoverable(exc: RendererError) -> bool:
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


class PostScene:
    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self.heat, self.bloom = True, False     # the editor's View defaults
        self.heat_debug = False
        self.lighting = None
        self._effects = {}           # role -> effect id
        self._failed = {}            # effect name -> error
        self._mesh = None
        self._size = None            # the frame size the targets and blocks are for
        self._targets = {}           # "scene", "distortion", "bloom0", "bloom1" -> target id
        self._blocks = {}            # role (and iteration) -> block id
        self._block_key = None
        self._bound = None           # (targets, effects) the texture bindings are for
        self._preset = False

    # --- inputs -----------------------------------------------------------

    def set_heat(self, on: bool) -> None:
        """View > Heat (on by default)."""
        self.heat = bool(on)

    def set_heat_debug(self, on: bool) -> None:
        """View > Heat Distortions > Heat Debug (off by default)."""
        self.heat_debug = bool(on)

    def set_bloom(self, on: bool) -> None:
        """View > Bloom (off by default)."""
        self.bloom = bool(on)

    def set_lighting(self, lighting: TerrainLighting) -> None:
        self.lighting = lighting

    @property
    def effect_names(self) -> tuple[str, ...]:
        return tuple(name for name in (HEAT, BLOOM)
                     if name in self._failed or any(self._name(role) == name for role in self._effects))

    @staticmethod
    def _name(role: str) -> str:
        return HEAT if role == HEAT else BLOOM

    @property
    def failures(self) -> list:
        out = []
        if self.heat and HEAT in self._failed:
            out.append(f"Heat distortion unavailable ({HEAT}: {self._failed[HEAT]})")
        if self.bloom and BLOOM in self._failed:
            out.append(f"Bloom unavailable ({BLOOM}: {self._failed[BLOOM]})")
        return out

    # --- device resources ---------------------------------------------------

    def _roles(self) -> tuple[str, ...]:
        return ((HEAT,) if self.heat else ()) + ((BRIGHT, BLUR, COMBINE) if self.bloom else ())

    def _load(self, role: str) -> None:
        name = self._name(role)
        if role in self._effects or name in self._failed:
            return
        effect = None
        try:
            effect = self.renderer.load_effect(self.effects.resolve(name).data)
            self.renderer.select_engine_technique(effect)
            if role in BLOOM_PASSES:
                self.renderer.set_effect_pass(effect, BLOOM_PASSES[role])
        except Exception as exc:
            if effect is not None:
                self.renderer.release_effect(effect)
            if not _recoverable(exc):
                raise
            self._failed[name] = str(exc)
            for other in [r for r in self._effects if self._name(r) == name]:
                self._release_role(other)
            return
        self._effects[role] = effect
        self._bound = self._block_key = None

    def _release_role(self, role: str) -> None:
        self._drop_blocks()
        self.renderer.release_effect(self._effects.pop(role))
        self._bound = None

    def reload_effect(self, name: str) -> bool:
        if name not in self.effect_names:
            return False
        for role in [r for r in self._effects if self._name(r) == name]:
            self._release_role(role)
        self._failed.pop(name, None)
        for role in self._roles():
            self._load(role)
        return True

    def _drop_blocks(self) -> None:
        for block in self._blocks.values():
            self.renderer.delete_param_block(block)
        self._blocks, self._block_key = {}, None

    def _drop_targets(self) -> None:
        for target in self._targets.values():
            self.renderer.release_texture(target)
        self._targets, self._size, self._bound = {}, None, None

    def clear(self) -> None:
        """Release every device resource (the renderer is being replaced)."""
        self._drop_blocks()
        for effect in self._effects.values():
            self.renderer.release_effect(effect)
        self._effects, self._failed = {}, {}
        self._drop_targets()
        if self._mesh is not None:
            self.renderer.release_mesh(self._mesh)
        self._mesh = None
        self._preset = False

    def _ensure_targets(self, width: int, height: int) -> None:
        if self._size == (width, height) and self._targets:
            return
        small = bloom_size(width, height)
        sizes = {"scene": (width, height), "distortion": (width, height), "bloom0": small, "bloom1": small}
        created = {}
        try:
            for key, (w, h) in sizes.items():
                created[key] = self.renderer.create_target(w, h)
        except Exception:
            for target in created.values():
                self.renderer.release_texture(target)
            raise
        self._drop_blocks()
        self._drop_targets()
        self._targets, self._size = created, (width, height)

    def _bind(self) -> None:
        """Each instance samples fixed targets: the heat quad the scene and
        distortion copies, the bright pass the scene copy, the combine the
        last blur target; the blur's source alternates, so it is a block
        value instead."""
        key = (tuple(sorted(self._targets.items())), tuple(sorted(self._effects.items())))
        if key == self._bound:
            return
        t = self._targets
        for role, values in ((HEAT, (("SceneTexture", t["scene"]), ("DistortionTexture", t["distortion"]))),
                             (BRIGHT, (("SceneTexture", t["scene"]),)),
                             (COMBINE, (("SceneTexture", t["bloom0"]),))):
            if role in self._effects:
                for name, target in values:
                    self.renderer.set_texture(self._effects[role], name, target)
        self._bound = key

    def _record(self, effect: int, values: tuple[tuple[str, float | np.ndarray], ...], textures: tuple = ()) -> int:
        """A D3DX parameter block (textures need one) of float values and
        texture ids; keys the effect lacks are skipped."""
        self.renderer.begin_param_block(effect)
        try:
            for name, texture in textures:
                self.renderer.set_texture(effect, name, texture)
            for name, value in values:
                try:
                    if np.size(value) == 4:
                        self.renderer.set_vector(effect, name, value)
                    else:
                        self.renderer.set_float_array(effect, name, np.atleast_1d(np.float32(value)))
                except UnknownParameterError:
                    pass
        finally:
            block = self.renderer.end_param_block(effect)
        return block

    def _record_blocks(self) -> None:
        cutoff, strength, size = self.lighting.bloom if self.lighting is not None else (1., .1, .25)
        key = (self._size, (cutoff, strength, size), tuple(sorted(self._effects.items())),
               tuple(sorted(self._targets.items())))
        if key == self._block_key:
            return
        self._drop_blocks()
        full, small = resolution_constants(*self._size), resolution_constants(*bloom_size(*self._size))
        blocks = {}
        try:
            if HEAT in self._effects:
                blocks[HEAT] = self._record(self._effects[HEAT], (("m_resolutionConstants", full),))
            if BRIGHT in self._effects:
                blocks[BRIGHT] = self._record(self._effects[BRIGHT], (("m_resolutionConstants", small),
                                                                     ("BloomCutoff", cutoff)))
            if BLUR in self._effects:
                for iteration in range(BLOOM_ITERATIONS):
                    source = self._targets["bloom1" if iteration % 2 else "bloom0"]
                    blocks[(BLUR, iteration)] = self._record(
                        self._effects[BLUR], (("m_resolutionConstants", small), ("BloomIteration", iteration),
                                              ("BloomSize", size)), (("SceneTexture", source),))
            if COMBINE in self._effects:
                blocks[COMBINE] = self._record(self._effects[COMBINE], (("m_resolutionConstants", full),
                                                                       ("BloomStrength", strength)))
        except Exception:
            for block in blocks.values():
                self.renderer.delete_param_block(block)
            raise
        self._blocks, self._block_key = blocks, key

    def sync(self, width: int, height: int) -> None:
        """Load the effects in use, size the targets to the frame and record
        the blocks. A pending device reset (-4) raises and is retried; other
        failures are reported by ``failures`` and leave that pass out.
        State is marked current only after each step succeeds."""
        if not self.heat and not self.bloom:
            return
        for role in self._roles():
            self._load(role)
        if self._mesh is None:
            self._mesh = self.renderer.set_prim_mesh(quad_vertices(), FVF_LINE)
        if not self._preset:
            self.renderer.set_state_preset(HEAT_PRESET, HEAT_STATES)
            self._preset = True
        self._ensure_targets(int(width), int(height))
        self._bind()
        self._record_blocks()

    def _quad(self, role: str, block: int, preset: int = -1) -> tuple[int, ...]:
        return (self._effects[role], self._mesh, 0, 2, block, preset, -1, -1, TOPOLOGY_SCREEN, -1)

    def draws(self, heat_draws: list | tuple = ()) -> list:
        """The frame's tail after the transparent phase: ``heat_draws`` are
        the heat phase's (drawn only while Heat is on and Heat Debug off)."""
        heat = self.heat and HEAT in self._blocks and not self.heat_debug
        debug = self.heat and self.heat_debug
        bloom = (self.bloom and all(role in self._effects for role in (BRIGHT, BLUR, COMBINE))
                 and COMBINE in self._blocks)
        if not (heat or debug or bloom) or self._mesh is None or not self._targets:
            return []
        t = self._targets
        out = [copy_target_draw(t["scene"])]
        if heat:
            out += [clear_colour_draw(HEAT_CLEAR), *heat_draws, copy_target_draw(t["distortion"]),
                    self._quad(HEAT, self._blocks[HEAT], HEAT_PRESET)]
        if bloom:
            out += [set_target_draw(t["bloom0"]), self._quad(BRIGHT, self._blocks[BRIGHT])]
            for iteration in range(BLOOM_ITERATIONS):
                into = t["bloom0" if iteration % 2 else "bloom1"]
                out += [set_target_draw(into), self._quad(BLUR, self._blocks[(BLUR, iteration)])]
            out += [set_target_draw(-1), CLEAR_DEPTH_DRAW, self._quad(COMBINE, self._blocks[COMBINE])]
        return out
