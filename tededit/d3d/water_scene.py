"""Water, lava and ice drawn after the terrain and prims (pass42).

Per frame the editor clears a 128x128 sky cube, renders a 512x512 reflection
(Water, Ice) and refraction (Water) of the baked terrain chunks, then draws
the water chunks through the mode's game effect. The sky scene (pass43) draws
its domes into the cube faces and the Ice reflection; objects are a later phase.
"""

from dataclasses import replace

import numpy as np

from .renderer import RendererError, UnknownParameterError
from .scene import TERRAIN_PRESET, solid_texture
from .terrain_lighting import terrain_lighting
from . import water as water_module
from .water import (BAKE_CLEAR, BAKE_SIZE, BAKED_EFFECT, BAKED_TECHNIQUE, CUBE_SIZE, FVF_WATER,
                    MODE_WATER, REFLECTION_SIZE, WATER_TECHNIQUE, bake_camera, bake_lighting, baked_texgen,
                    d3dcolor, hole_vertices, reflection_camera, refraction_camera, water_chunks, water_constants,
                    water_settings, water_texture_parameters)

# Render state presets beside the prims' 1..5 (tracks start at 32): env fog
# and the editor's cull mode, CW for the main and refraction passes and CCW
# for the mirrored reflection (OBSERVED, pass42 section 5).
WATER_PRESET, REFLECTION_PRESET, REFRACTION_PRESET = 6, 8, 9
_CULL_CW, _CULL_CCW = 2, 3
_NOT_READY = -4
# DAT_140f0ce48 (OBSERVED 0xFFFFFFFF): Water's reflection clear at LOD 2.
WHITE = 0xFFFFFFFF


def _recoverable(exc):
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


def water_texture_key(role):
    return ("water", role)


def is_water_texture_key(key):
    return isinstance(key, tuple) and key[:1] == ("water",)


def water_texture_names(document):
    """Raw texture requests for the map's water, lava or ice textures."""
    if document is None:
        return {}
    return {water_texture_key(role): name for role, name in water_module.water_texture_names(document).items()}


def _holes(lighting):
    return frozenset(slot for slot, layer in lighting.layers.items() if layer.hidden)


class WaterScene:
    def __init__(self, renderer, effects):
        self.renderer, self.effects = renderer, effects
        self._model = self._document = None
        self.settings = None
        self.lighting = terrain_lighting(None)
        self._terrain = None
        self._sky = None
        self._visible = True
        self._texture_bytes = {}
        self._heights_key = None
        self._dirty = True
        self._settings_stale = False
        self._suspended = False
        self._effect = self._effect_name = self._baked = None
        self._missing = set()
        self._meshes, self._textures, self._draws = [], [], []
        self._role_textures = {}
        self._targets = {}
        # Bake: (terrain generation, baked effect) -> per-chunk textures/blocks.
        self._bake_key = None
        self._baked_textures, self._baked_blocks, self._baked_draws = [], [], []
        self._bake_target = None
        self.failures = []

    # --- inputs -----------------------------------------------------------

    def _mark_dirty(self):
        self._dirty = True
        self._suspended = False

    def _model_key(self, model):
        heights = None if model is None else model.heights
        key = None if heights is None else (heights.shape, hash(np.ascontiguousarray(heights).tobytes()))
        layers = None if model is None else model.layers
        # Hole layers cut the terrain and show the water (pass49). Only the hole
        # mask matters, so painting other layers does not rebuild the water.
        holes = hole_vertices(layers, self.lighting)
        return key, None if holes is None else hash(np.packbits(holes).tobytes())

    def set_model(self, model):
        key = self._model_key(model)
        if key != self._heights_key:
            self._heights_key = key
            self._mark_dirty()
        self._model = model

    def set_document(self, document):
        """Settings are read at the next sync, with the lighting's environment."""
        self._document = document
        self._settings_stale = True

    def set_lighting(self, lighting):
        """The terrain's lighting: env constants, fog and the current environment."""
        if lighting is not self.lighting:
            if _holes(lighting) != _holes(self.lighting):
                self._mark_dirty()
                self.lighting = lighting
                self._heights_key = self._model_key(self._model)
            self.lighting = lighting
            self._settings_stale = True

    def _refresh_settings(self):
        if not self._settings_stale:
            return
        self._settings_stale = False
        document = self._document
        settings = water_settings(document, self.lighting.env) if document is not None else None
        if settings != self.settings:
            self.settings = settings
            self._mark_dirty()

    def set_terrain(self, terrain):
        """The TerrainScene whose chunk passes the reflections bake."""
        self._terrain = terrain

    def set_sky(self, sky):
        """The SkyScene whose domes the sky cube and the Ice reflection draw."""
        self._sky = sky

    def set_visible(self, visible):
        self._visible = bool(visible)

    def set_texture_bytes(self, textures):
        textures = {k: v for k, v in dict(textures).items() if is_water_texture_key(k)}
        if textures != self._texture_bytes:
            self._texture_bytes = textures
            self._mark_dirty()

    @property
    def draws(self):
        return list(self._draws) if self._visible else []

    @property
    def effect_names(self):
        """Loaded water effects, which a changed loose file may reload."""
        names = (self._effect_name,) if self._effect is not None else ()
        return names + ((BAKED_EFFECT,) if self._baked is not None else ())

    @property
    def suspended(self):
        return self._suspended

    def suspend(self):
        """Draw nothing after a failure until an input changes."""
        self._draws = []
        self._suspended = True

    def reload_effect(self, name):
        """Replace a water effect; a failed load raises and keeps the previous one."""
        if name == self._effect_name and self._effect is not None:
            candidate = self._load_effect(name, WATER_TECHNIQUE)
            old, self._effect = self._effect, candidate
            self._draws = [(candidate, *draw[1:]) for draw in self._draws]
        elif name == BAKED_EFFECT and self._baked is not None:
            candidate = self._load_effect(name, BAKED_TECHNIQUE)
            self._release_bake()
            old, self._baked = self._baked, candidate
        else:
            return False
        self.renderer.release_effect(old)
        self._missing = {entry for entry in self._missing if entry[0] != old}
        return True

    # --- helpers ----------------------------------------------------------

    def _bind(self, effect, method, key, value):
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            self._missing.add((effect, key))

    def _bind_value(self, effect, key, value):
        value = np.asarray(value, dtype=np.float32)
        method = ("set_matrix_array" if value.ndim == 3 else "set_vector" if value.shape == (4,)
                  else "set_float_array")
        self._bind(effect, method, key, value)

    def _bind_camera(self, effect, camera, width, height):
        world, view, projection = camera.matrices(width, height)
        for key, value in (("WORLD", world), ("VIEW", view), ("PROJECTION", projection),
                           ("WORLDVIEW", world @ view), ("VIEWPROJECTION", view @ projection),
                           ("WORLDVIEWPROJECTION", world @ view @ projection)):
            self._bind(effect, "set_matrix", key, value)
        for key in ("EYE_POSITION", "EYE_OBJ_POSITION"):
            self._bind(effect, "set_vector", key, (*camera.eye, 1))

    def _release(self, meshes=(), textures=(), blocks=()):
        for block in blocks:
            self.renderer.delete_param_block(block)
        for mesh in meshes:
            self.renderer.release_mesh(mesh)
        for texture in textures:
            self.renderer.release_texture(texture)

    def _release_bake(self):
        self._release(blocks=self._baked_blocks)
        self._release(textures=self._baked_textures)
        self._baked_textures, self._baked_blocks, self._baked_draws = [], [], []
        self._bake_key = None

    def _load_effect(self, name, technique):
        effect = self.renderer.load_effect(self.effects.resolve(name).data)
        try:
            self.renderer.set_technique(effect, technique)
        except Exception:
            self.renderer.release_effect(effect)
            raise
        self._missing = {entry for entry in self._missing if entry[0] != effect}
        return effect

    def clear(self):
        """Release every device resource (the renderer is being replaced)."""
        self._release_bake()
        self._release(self._meshes, self._textures + list(self._targets.values()))
        if self._bake_target is not None:
            self.renderer.release_texture(self._bake_target)
        for effect in (self._effect, self._baked):
            if effect is not None:
                self.renderer.release_effect(effect)
        self._meshes, self._textures, self._draws, self._role_textures = [], [], [], {}
        self._targets, self._bake_target = {}, None
        self._effect = self._effect_name = self._baked = None
        self._dirty = True

    # --- building ---------------------------------------------------------

    def _rebuild(self):
        settings, model = self.settings, self._model
        failures, meshes, textures, draws = [], [], [], []
        if settings is None or model is None or model.heights is None or min(model.heights.shape) < 2:
            self._release_bake()
            self._release(self._meshes, self._textures + list(self._targets.values()))
            self._meshes, self._textures, self._draws, self._role_textures, self._targets = [], [], [], {}, {}
            self.failures = []
            self._dirty = False
            return
        name = settings.effect
        if name != self._effect_name:
            if self._effect is not None:
                self.renderer.release_effect(self._effect)
                self._effect = self._effect_name = None
                self._draws = []  # they referenced the released effect
            self._effect = self._load_effect(name, WATER_TECHNIQUE)
            self._effect_name = name
        try:
            roles = {}
            white = self.renderer.load_texture(solid_texture(255, 255, 255))
            textures.append(white)
            # OBSERVED: a 128x128 all-white DXT1 fog-of-war texture in the editor.
            roles["fow"] = white
            for role, texture_name in settings.texture_names.items():
                data = self._texture_bytes.get(water_texture_key(role))
                if data is None:
                    failures.append(f"Missing water texture {texture_name}; using white")
                    roles[role] = white
                    continue
                try:
                    roles[role] = self.renderer.load_texture(data)
                    textures.append(roles[role])
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Water texture {texture_name} failed to load ({exc}); using white")
                    roles[role] = white
            holes = hole_vertices(model.layers, self.lighting)
            for cx, cy, vertices, indices in water_chunks(model.heights, settings, holes):
                try:
                    mesh = self.renderer.set_prim_mesh(vertices, FVF_WATER, indices)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Water chunk ({cx}, {cy}) skipped: {exc}")
                    continue
                meshes.append(mesh)
                draws.append((self._effect, mesh, 0, len(indices) // 3, -1, WATER_PRESET, -1, -1, 0, -1))
        except Exception:
            self._release(meshes, textures)
            raise
        self._release(self._meshes, self._textures)
        self._meshes, self._textures, self._draws, self._role_textures = meshes, textures, draws, roles
        self.failures = failures
        self._ensure_targets(settings)
        # Cleared only after a complete rebuild, so a pending reset (-4) retries it.
        self._dirty = False

    def _ensure_targets(self, settings):
        wanted = {"sky_cube": (CUBE_SIZE, True)} if settings.mode == MODE_WATER else {}
        if settings.needs_reflection:
            wanted["reflection"] = (REFLECTION_SIZE, False)
        if settings.needs_refraction:
            wanted["refraction"] = (REFLECTION_SIZE, False)
        for role in list(self._targets):
            if role not in wanted:
                self.renderer.release_texture(self._targets.pop(role))
        for role, (size, cube) in wanted.items():
            if role not in self._targets:
                self._targets[role] = self.renderer.create_target(size, size, cube)
        if settings.needs_reflection or settings.needs_refraction:
            if self._baked is None:
                try:
                    self._baked = self._load_effect(BAKED_EFFECT, BAKED_TECHNIQUE)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    self.failures.append(f"Water reflections not drawn: {BAKED_EFFECT} unavailable ({exc})")

    def _bake(self):
        """Render each terrain chunk top-down into 256x256, as FUN_14012ebc0."""
        terrain = self._terrain
        key = (terrain.generation, terrain.effect, self._baked)
        if key == self._bake_key:
            return
        self._release_bake()
        effect = terrain.effect
        if effect is None or self._baked is None or not terrain.chunk_meshes:
            return
        if self._bake_target is None:
            self._bake_target = self.renderer.create_target(BAKE_SIZE, BAKE_SIZE)
        white = self._role_textures["fow"]
        inputs = [(*entry[:7], white) for entry in terrain.pass_inputs]  # W_Generic_White clouds
        bake_blocks, bake_draws = terrain._make_blocks(effect, inputs)
        baked, blocks, draws = [], [], []
        try:
            for key_name, value in bake_lighting().items():
                self._bind_value(effect, key_name, value)
            by_chunk = {}
            for entry, draw in zip(inputs, bake_draws):
                by_chunk.setdefault((entry[2].cx, entry[2].cy), []).append(draw)
            clear = d3dcolor(BAKE_CLEAR)
            for (cx, cy), (mesh, start, count) in sorted(terrain.chunk_meshes.items(), key=lambda item: item[0][::-1]):
                self._bind_camera(effect, bake_camera(self._model.heights, cx, cy), BAKE_SIZE, BAKE_SIZE)
                self.renderer.render_target(self._bake_target, by_chunk.get((cx, cy), []), clear)
                texture = self.renderer.bake_texture(self._bake_target)
                baked.append(texture)
                self.renderer.begin_param_block(self._baked)
                try:
                    u, v = baked_texgen(cx, cy)
                    self._bind(self._baked, "set_vector", "diffuseTexU", u)
                    self._bind(self._baked, "set_vector", "diffuseTexV", v)
                    self._bind(self._baked, "set_texture", "diffuseTexture", texture)
                finally:
                    block = self.renderer.end_param_block(self._baked)
                blocks.append(block)
                draws.append((self._baked, mesh, start, count, block, WATER_PRESET, -1, -1, 0, -1))
        except Exception:
            self._release(blocks=blocks)
            self._release(textures=baked)
            raise
        finally:
            self._release(blocks=bake_blocks)
            terrain._bind_globals(effect)
        self._baked_textures, self._baked_blocks, self._baked_draws = baked, blocks, draws
        self._bake_key = key

    # --- per frame --------------------------------------------------------

    def sync(self, camera, width, height, seconds=0.):
        self._refresh_settings()
        if self._suspended:
            return
        if self._dirty:
            self._rebuild()
        settings = self.settings
        if not self._visible or settings is None or not self._draws:
            return
        fog = self.lighting
        r, g, b = (int(np.clip(c, 0, 1) * 255) for c in fog.fog_colour)
        fog_states = ((28, int(fog.fog_enabled)), (34, 0xFF000000 | (r << 16) | (g << 8) | b))
        for preset, cull in ((WATER_PRESET, _CULL_CW), (REFLECTION_PRESET, _CULL_CCW),
                             (REFRACTION_PRESET, _CULL_CW)):
            self.renderer.set_render_state_preset(preset, fog_states + ((22, cull),))
        effect = self._effect
        rows, cols = self._model.heights.shape
        for key, value in fog.constants.items():
            self._bind_value(effect, key, value)
        for key, value in water_constants(settings, seconds, rows, cols).items():
            self._bind_value(effect, key, value)
        self._bind_camera(effect, camera, width, height)
        textures = {**self._role_textures, **self._targets}
        for parameter, role in water_texture_parameters(settings.mode).items():
            if role in textures:
                self._bind(effect, "set_texture", parameter, textures[role])
        self._render_targets(settings, camera, width, height, seconds)

    def _render_targets(self, settings, camera, width, height, seconds=0.):
        sky = d3dcolor(settings.sky_colour)
        cube = self._targets.get("sky_cube")
        if cube is not None:
            for face in range(6):
                # DECOMPILED FUN_1401e9d90: cleared to the water sky colour, then the domes.
                draws = self._sky.cube_draws(face) if self._sky is not None else []
                self.renderer.render_target(cube, draws, sky, face)
        if not (settings.needs_reflection or settings.needs_refraction):
            return
        if self._baked is not None and self._terrain is not None:
            self._bake()
        _, view, projection = camera.matrices(width, height)
        passes = []
        if "reflection" in self._targets:
            passes.append((self._targets["reflection"], reflection_camera(view, projection, camera.eye, settings.level),
                           WHITE if settings.mode == MODE_WATER else sky, REFLECTION_PRESET))
        if "refraction" in self._targets:
            passes.append((self._targets["refraction"], refraction_camera(view, projection, camera.eye, settings.level),
                           sky, REFRACTION_PRESET))
        for target, pass_camera, clear, preset in passes:
            draws = [draw[:5] + (preset,) + draw[6:] for draw in self._baked_draws]
            if self._baked is not None and draws:
                for key in ("m_sphAll", "m_fogVals"):
                    self._bind_value(self._baked, key, self.lighting.constants[key])
                self._bind_camera(self._baked, pass_camera, width, height)
            if (preset == REFLECTION_PRESET and settings.mode != MODE_WATER and self._sky is not None):
                # OBSERVED trace_ice #22: the dome after the chunks. Water at LOD 2
                # hides the domes and clears white (FUN_1401e9250, pass42 section 2).
                draws = draws + self._sky.reflection_draws(pass_camera, width, height, seconds)
            self.renderer.render_target(target, draws, clear)
