"""The shadow darken pass (pass46), drawn after the shadow volumes.

The volumes (ObjectScene.shadow_draws) leave a nonzero stencil count where a
pixel lies in shadow. One full-screen quad then darkens those pixels with the
environment's shadow colour:

- Hard shadows (the editor's default, Soft Shadows off): StencilDarken.fx,
  fixed function, stencil NOTEQUAL 0 under mask 0x4f, blend ZERO/SRCCOLOR.
- Soft shadows: StencilDarkenToAlpha.fx writes alpha 0 where the stencil is
  set, the frame is copied (StretchRect), and StencilDarkenFinalBlur.fx
  averages four alpha taps of the copy and multiplies the frame by the
  shadow colour in proportion. It needs destination alpha: an A8R8G8B8
  back buffer (Renderer.back_buffer_alpha) or a capture.

The quads are drawn with identity transforms (clip-space vertices), where the
editor sets a view and projection that give the same pixels (ZFUNC ALWAYS).
Deliberate deviation: texture stage 0 is SELECTARG1 DIFFUSE for colour and
alpha; the editor leaves stage 0 as the previous draw set it (pass46 section
3), so its darken depends on what was drawn before it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .prims import FVF_LINE, LINE_VERTEX
from .renderer import (COPY_FRAME_DRAW, FRAME_TEXTURE, STATE_RENDER, STATE_SAMPLER, STATE_STAGE,
                       TOPOLOGY_SCREEN, RendererError)

if TYPE_CHECKING:
    from .terrain_lighting import TerrainLighting

DARKEN, TO_ALPHA, FINAL_BLUR = "StencilDarken", "StencilDarkenToAlpha", "StencilDarkenFinalBlur"
# Render state preset ids: terrain 0, prims 1..5, water 6/8/9, objects 7/14,
# sky 10..13 and 16, tracks from 32.
DARKEN_PRESET = 15
_NOT_READY = -4
# Quad corners as two triangles, and the blur quad's texture coordinates
# (OBSERVED trace_naboo_soft: the second quad's uv).
_CORNERS = ((-1., -1.), (1., -1.), (1., 1.), (-1., -1.), (1., 1.), (-1., 1.))
BLUR_UV = ((0., 1.), (1., 1.), (1., 0.), (0., 1.), (1., 0.), (0., 0.))
# D3DRS_FOGENABLE, LIGHTING, CULLMODE; D3DTSS_COLOROP 1, COLORARG1 2,
# ALPHAOP 4, ALPHAARG1 5 (SELECTARG1 2, DISABLE 1, D3DTA_DIFFUSE 0);
# D3DSAMP_ADDRESSU 1, ADDRESSV 2 (WRAP 1), MAGFILTER 5, MINFILTER 6
# (LINEAR 2), MIPFILTER 7 (NONE 0). OBSERVED (trace_naboo_soft): the blur's
# four samplers LINEAR and WRAP; the darken FOGENABLE 0, CULL NONE, LIGHTING 0.
DARKEN_STATES = ((STATE_RENDER, 0, 28, 0), (STATE_RENDER, 0, 137, 0), (STATE_RENDER, 0, 22, 1),
                 (STATE_STAGE, 0, 1, 2), (STATE_STAGE, 0, 2, 0), (STATE_STAGE, 0, 4, 2), (STATE_STAGE, 0, 5, 0),
                 (STATE_STAGE, 1, 1, 1), (STATE_STAGE, 1, 4, 1)) + tuple(
    (STATE_SAMPLER, stage, state, value) for stage in range(4)
    for state, value in ((1, 1), (2, 1), (5, 2), (6, 2), (7, 0)))


def darken_colour(lighting: TerrainLighting) -> int:
    """The darken quads' D3DCOLOR: trunc(c * 255) per channel, alpha 0
    (DECOMPILED FUN_1401054a0 / FUN_140105510; OBSERVED Naboo 0x666a99,
    Bothawui 0x7f7f7f for 0.5)."""
    r, g, b = (int(np.float32(min(max(float(c), 0.), 1.)) * np.float32(255.)) for c in lighting.shadow_colour[:3])
    return (r << 16) | (g << 8) | b


def darken_vertices(colour: int) -> np.ndarray:
    """Twelve FVF 0x142 vertices: the darken quad (uv 0) then the blur quad."""
    vertices = np.zeros(12, dtype=LINE_VERTEX)
    vertices["position"][:, :2] = np.tile(_CORNERS, (2, 1))
    vertices["colour"] = colour
    vertices["uv"][6:] = BLUR_UV
    return vertices


def _recoverable(exc: RendererError) -> bool:
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


class ShadowScene:
    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self.lighting = None
        self._soft = False
        self._alpha = True
        self._effects = {}           # name -> effect id
        self._failed_effects = {}    # name -> error
        self._mesh = None
        self._colour = None          # the colour the mesh holds
        self._preset = False

    # --- inputs -----------------------------------------------------------

    def set_lighting(self, lighting: TerrainLighting) -> None:
        self.lighting = lighting

    def set_soft(self, soft: bool) -> None:
        """The editor's View > Soft Shadows (off by default)."""
        self._soft = bool(soft)

    def set_destination_alpha(self, alpha: bool) -> None:
        """Whether the frame keeps alpha (soft shadows need it)."""
        self._alpha = bool(alpha)

    @property
    def soft(self) -> bool:
        """Soft shadows as drawn: asked for, destination alpha, both effects."""
        return (self._soft and self._alpha and TO_ALPHA in self._effects and FINAL_BLUR in self._effects)

    @property
    def effect_names(self) -> tuple[str, ...]:
        return tuple(self._effects) + tuple(self._failed_effects)

    @property
    def failures(self) -> list:
        out = [f"Shadow effect {name} unavailable: {error}" for name, error in self._failed_effects.items()
               if name == DARKEN or self._soft]
        if self._soft and not self._alpha:
            out.append("Soft shadows need an A8R8G8B8 back buffer; drawing hard shadows")
        elif self._soft and not self.soft and DARKEN in self._effects:
            out.append("Soft shadows unavailable; drawing hard shadows")
        return out

    # --- device resources ---------------------------------------------------

    def _load(self, name: str) -> None:
        if name in self._effects or name in self._failed_effects:
            return
        effect = None
        try:
            effect = self.renderer.load_effect(self.effects.resolve(name).data)
            self.renderer.select_engine_technique(effect)
            if name == FINAL_BLUR:
                self.renderer.set_matrix(effect, "WORLDVIEWPROJECTION", np.eye(4, dtype=np.float32))
        except Exception as exc:
            if effect is not None:
                self.renderer.release_effect(effect)
            if not _recoverable(exc):
                raise
            self._failed_effects[name] = str(exc)
            return
        self._effects[name] = effect

    def reload_effect(self, name: str) -> bool:
        if name not in self.effect_names:
            return False
        old = self._effects.pop(name, None)
        self._failed_effects.pop(name, None)
        if old is not None:
            self.renderer.release_effect(old)
        self._load(name)
        return True

    def clear(self) -> None:
        """Release every device resource (the renderer is being replaced)."""
        for effect in self._effects.values():
            self.renderer.release_effect(effect)
        if self._mesh is not None:
            self.renderer.release_mesh(self._mesh)
        self._effects, self._failed_effects = {}, {}
        self._mesh = self._colour = None
        self._preset = False

    def sync(self) -> None:
        """Load the effects in use, the quad mesh for the current shadow
        colour and the darken preset. A pending device reset (-4) raises and
        the work is retried on the next frame."""
        if self.lighting is None:
            return
        self._load(DARKEN)
        if self._soft:
            self._load(TO_ALPHA)
            self._load(FINAL_BLUR)
        if not self._preset:
            self.renderer.set_state_preset(DARKEN_PRESET, DARKEN_STATES)
            self._preset = True
        colour = darken_colour(self.lighting)
        if colour != self._colour or self._mesh is None:
            mesh = self.renderer.set_prim_mesh(darken_vertices(colour), FVF_LINE)
            if self._mesh is not None:
                self.renderer.release_mesh(self._mesh)
            self._mesh, self._colour = mesh, colour

    def draws(self, volumes: list) -> list:
        """The darken draws after ``volumes`` (the frame's shadow volume
        draws). OBSERVED: the editor darkens only when the shadow phase drew
        (no darken under Hide Objects or on space maps)."""
        if not volumes or self._mesh is None:
            return []
        if self.soft:
            return [(self._effects[TO_ALPHA], self._mesh, 0, 2, -1, DARKEN_PRESET, -1, -1, TOPOLOGY_SCREEN, -1),
                    COPY_FRAME_DRAW,
                    (self._effects[FINAL_BLUR], self._mesh, 6, 2, -1, DARKEN_PRESET, -1, FRAME_TEXTURE,
                     TOPOLOGY_SCREEN, -1)]
        if DARKEN not in self._effects:
            return []
        return [(self._effects[DARKEN], self._mesh, 0, 2, -1, DARKEN_PRESET, -1, -1, TOPOLOGY_SCREEN, -1)]
