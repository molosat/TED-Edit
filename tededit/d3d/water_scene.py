"""Water, lava and ice drawn after the terrain and prims (pass42).

Per frame the editor clears a 128x128 sky cube, renders a 512x512 reflection
(Water, Ice) and refraction (Water) of the baked terrain chunks, then draws
the water chunks through the mode's game effect. The sky scene (pass43) draws
its domes into the cube faces and the Ice reflection; objects are a later phase.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from . import binding
from .quality import WATER_LOD_LOW, WATER_LOD_MEDIUM, WATER_LOD_HIGH
from .camera import EditorCamera
from .renderer import (D3DTS_PROJECTION, D3DTS_VIEW, D3DTS_WORLD, STATE_RENDER, STATE_TRANSFORM,
                       RendererError, UnknownParameterError)
from .scene import TERRAIN_PRESET, solid_texture
from .terrain_lighting import terrain_lighting
from . import water as water_module
from .water import (BAKE_CLEAR, BAKE_SIZE, BAKED_EFFECT, BAKED_TECHNIQUE, CUBE_SIZE, FVF_WATER,
                    MODE_WATER, REFLECTION_SIZE, WATER_TECHNIQUE, bake_cameras, bake_lighting, baked_texgen,
                    chunk_counts, d3dcolor, hole_vertices, reflection_camera, refraction_camera, water_chunk,
                    water_constants, water_settings, water_texture_parameters)
from .terrain_passes import chunks_touching

if TYPE_CHECKING:
    from ..model import MapModel
    from .terrain_lighting import TerrainLighting
    from .water import PassCamera, WaterSettings

# Render state presets beside the prims' 1..5 (tracks start at 32): env fog
# and the editor's cull mode, CW for the main and refraction passes and CCW
# for the mirrored reflection (OBSERVED, pass42 section 5).
WATER_PRESET, REFLECTION_PRESET, REFRACTION_PRESET = 6, 8, 9
D3DRS_CULLMODE = 22
_CULL_CW, _CULL_CCW = 2, 3
_NOT_READY = -4
# DAT_140f0ce48 (OBSERVED 0xFFFFFFFF): Water's reflection clear at LOD 2.
WHITE = 0xFFFFFFFF
# Particle matrices end at 4099; sky matrices start at 8192.
WATER_CAMERA_MATRIX_BASE = 4103


def _recoverable(exc: RendererError) -> bool:
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


def water_texture_key(role: str) -> tuple[str, str]:
    return ("water", role)


def is_water_texture_key(key: int | str | tuple[str, str]) -> bool:
    return isinstance(key, tuple) and key[:1] == ("water",)


def water_texture_names(document) -> dict:
    """Raw texture requests for the map's water, lava or ice textures."""
    if document is None:
        return {}
    return {water_texture_key(role): name for role, name in water_module.water_texture_names(document).items()}


def _holes(lighting: TerrainLighting) -> frozenset | frozenset[int]:
    return frozenset(slot for slot, layer in lighting.layers.items() if layer.hidden)


class WaterScene:
    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self._model = self._document = None
        self.settings = None
        self.lighting = terrain_lighting(None)
        self._terrain = None
        self._sky = None
        self._visible = True
        query = getattr(renderer, "quality_levels", None)
        self.water_lod: int = query().current_water if query is not None else WATER_LOD_HIGH
        self._texture_bytes = {}
        # _dirty rebuilds everything; _geometry_dirty only the water chunks
        # whose heights or hole vertices changed since _built (heights, holes).
        self._dirty = True
        self._geometry_dirty = False
        self._built = None
        self._suspended_key = None
        self._settings_stale = False
        self._suspended = False
        self._effect = self._effect_name = self._baked = None
        self._missing = set()
        self._meshes, self._textures, self._draws = [], [], []
        self._chunks = {}             # (cx, cy) -> (mesh, triangle count), row-major
        self._chunk_failures = {}     # (cx, cy) -> why the chunk is not drawn
        self._texture_failures, self._target_failures = [], []
        self._role_textures = {}
        self._targets = {}
        # Bake: (terrain effect, baked effect, white) -> per-chunk textures and
        # blocks, each kept until the terrain rebuilds its chunk.
        self._bake_key = None
        self._bake_chunks = {}        # (cx, cy) -> (terrain chunk serial, texture, block, draw)
        self._baked_textures, self._baked_blocks, self._baked_draws = [], [], []
        self._bake_target = None
        self.failures = []
        # The target passes already rendered (binding.FRAME_CACHE): the sky
        # cube's key and the reflection/refraction passes' key. A target
        # keeps its contents until the device resets (reset_generation), so a
        # pass whose inputs are unchanged is not rendered again. _bake_serial
        # counts the bakes (the baked draws the passes read).
        self._cube_key = self._pass_key = None
        self._bake_serial = 0

    # --- inputs -----------------------------------------------------------

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._suspended = False

    def set_model(self, model: MapModel) -> None:
        """The next sync rebuilds the water chunks whose heights or hole
        vertices changed. Hole layers cut the terrain and show the water
        (pass49); only the hole mask matters, so painting other layers does
        not rebuild the water."""
        self._model = model
        self._geometry_dirty = True  # the arrays may have changed in place
        if self._suspended and self._input_key() != self._suspended_key:
            self._mark_dirty()

    def _input_key(self) -> tuple[tuple[tuple, int], None]:
        """The heights and hole mask, hashed: a suspended scene resumes when they change."""
        model = self._model
        heights = None if model is None else model.heights
        key = None if heights is None else (heights.shape, hash(np.ascontiguousarray(heights).tobytes()))
        holes = None if model is None else hole_vertices(model.layers, self.lighting)
        return key, None if holes is None else hash(np.packbits(holes).tobytes())

    def _changed_vertices(self) -> bool | np.ndarray | None:
        """The vertices whose height or hole flag changed since the water
        chunks were built (None: none; True: the grid itself changed)."""
        model, built = self._model, self._built
        heights = None if model is None else model.heights
        if built is None or heights is None or heights.shape != built[0].shape:
            return True
        holes = hole_vertices(model.layers, self.lighting)
        if (holes is None) != (built[1] is None) or (holes is not None and holes.shape != built[1].shape):
            return True
        changed = heights != built[0]
        if holes is not None:
            changed |= holes != built[1]
        return changed if changed.any() else None

    def set_document(self, document) -> None:
        """Settings are read at the next sync, with the lighting's environment."""
        self._document = document
        self._settings_stale = True

    def set_lighting(self, lighting: TerrainLighting) -> None:
        """The terrain's lighting: env constants, fog and the current environment."""
        if lighting is not self.lighting:
            if _holes(lighting) != _holes(self.lighting):
                self._mark_dirty()
            self.lighting = lighting
            self._settings_stale = True

    def _refresh_settings(self) -> None:
        if not self._settings_stale:
            return
        self._settings_stale = False
        document = self._document
        settings = water_settings(document, self.lighting.env) if document is not None else None
        if settings != self.settings:
            self.settings = settings
            self._mark_dirty()

    def set_terrain(self, terrain) -> None:
        """The TerrainScene whose chunk passes the reflections bake."""
        if terrain is not self._terrain:
            self._cube_key = self._pass_key = None    # the passes drew the old scene
        self._terrain = terrain

    def set_sky(self, sky) -> None:
        """The SkyScene whose domes the sky cube and the Ice reflection draw."""
        if sky is not self._sky:
            self._cube_key = self._pass_key = None    # the cube and the Ice passes drew the old sky
        self._sky = sky

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)

    def set_texture_bytes(self, textures: dict) -> None:
        textures = {k: v for k, v in dict(textures).items() if is_water_texture_key(k)}
        if textures != self._texture_bytes:
            self._texture_bytes = textures
            self._mark_dirty()

    @property
    def draws(self) -> list:
        return list(self._draws) if self._visible else []

    @property
    def effect_names(self) -> tuple[str, str]:
        """Loaded water effects, which a changed loose file may reload."""
        names = (self._effect_name,) if self._effect is not None else ()
        return names + ((BAKED_EFFECT,) if self._baked is not None else ())

    @property
    def suspended(self) -> bool:
        return self._suspended

    def suspend(self) -> None:
        """Draw nothing after a failure until an input changes."""
        self._draws = []
        self._suspended = True
        self._suspended_key = self._input_key()

    def reload_effect(self, name: str) -> bool:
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

    def _bind(self, effect: int, method: str, key: str,
              value: int | np.ndarray | tuple[float, float, float, int]) -> None:
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            self._missing.add((effect, key))

    def _bind_value(self, effect: int, key: str, value: np.ndarray) -> None:
        value = np.asarray(value, dtype=np.float32)
        method = ("set_matrix_array" if value.ndim == 3 else "set_vector" if value.shape == (4,)
                  else "set_float_array")
        self._bind(effect, method, key, value)

    def _bind_camera(self, effect: int, camera: EditorCamera | PassCamera, width: int, height: int) -> None:
        world, view, projection = camera.matrices(width, height)
        for key, value in (("WORLD", world), ("VIEW", view), ("PROJECTION", projection),
                           ("WORLDVIEW", world @ view), ("VIEWPROJECTION", view @ projection),
                           ("WORLDVIEWPROJECTION", world @ view @ projection)):
            self._bind(effect, "set_matrix", key, value)
        for key in ("EYE_POSITION", "EYE_OBJ_POSITION"):
            self._bind(effect, "set_vector", key, (*camera.eye, 1))

    def _release(self, meshes: list | tuple = (), textures: list | tuple = (), blocks: list | tuple = ()) -> None:
        for block in blocks:
            self.renderer.delete_param_block(block)
        for mesh in meshes:
            self.renderer.release_mesh(mesh)
        for texture in textures:
            self.renderer.release_texture(texture)

    def _release_bake(self) -> None:
        self._release(blocks=self._baked_blocks)
        self._release(textures=self._baked_textures)
        self._bake_chunks = {}
        self._baked_textures, self._baked_blocks, self._baked_draws = [], [], []
        self._bake_key = None
        self._bake_serial += 1

    def _load_effect(self, name: str, technique: str) -> int:
        effect = self.renderer.load_effect(self.effects.resolve(name).data)
        try:
            self.renderer.set_technique(effect, technique)
        except Exception:
            self.renderer.release_effect(effect)
            raise
        self._missing = {entry for entry in self._missing if entry[0] != effect}
        return effect

    def clear(self) -> None:
        """Release every device resource (the renderer is being replaced)."""
        self._release_bake()
        self._release(self._meshes, self._textures + list(self._targets.values()))
        if self._bake_target is not None:
            self.renderer.release_texture(self._bake_target)
        for effect in (self._effect, self._baked):
            if effect is not None:
                self.renderer.release_effect(effect)
        self._meshes, self._textures, self._draws, self._role_textures = [], [], [], {}
        self._chunks, self._chunk_failures, self._built = {}, {}, None
        self._targets, self._bake_target = {}, None
        self._cube_key = self._pass_key = None
        self._effect = self._effect_name = self._baked = None
        self._dirty = True

    # --- building ---------------------------------------------------------

    def _rebuild(self) -> None:
        # Until it completes: a failure (a pending reset) retries all of it.
        self._dirty = True
        settings, model = self.settings, self._model
        if settings is None or model is None or model.heights is None or min(model.heights.shape) < 2:
            self._release_bake()
            self._release(self._meshes, self._textures + list(self._targets.values()))
            self._meshes, self._textures, self._draws, self._role_textures, self._targets = [], [], [], {}, {}
            self._chunks, self._chunk_failures, self._built = {}, {}, None
            self._texture_failures, self._target_failures, self.failures = [], [], []
            self._dirty = self._geometry_dirty = False
            return
        name = settings.effect
        if name != self._effect_name:
            if self._effect is not None:
                self.renderer.release_effect(self._effect)
                self._effect = self._effect_name = None
                self._draws = []  # they referenced the released effect
            self._effect = self._load_effect(name, WATER_TECHNIQUE)
            self._effect_name = name
        failures, textures, meshes = [], [], []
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
            ny, nx = chunk_counts(model.heights.shape)
            keys = [(cx, cy) for cy in range(ny) for cx in range(nx)]
            chunks, chunk_failures = self._build_chunks(keys, holes, meshes)
        except Exception:
            self._release(meshes, textures)
            raise
        self._release(self._meshes, self._textures)
        self._textures, self._role_textures = textures, roles
        self._chunks, self._chunk_failures = chunks, chunk_failures
        self._texture_failures = failures
        self._built = (model.heights.copy(), None if holes is None else holes.copy())
        self._assemble()
        self._ensure_targets(settings)
        # Cleared only after a complete rebuild, so a pending reset (-4) retries it.
        self._dirty = self._geometry_dirty = False

    def _build_chunks(self, keys: list[tuple[int, int]], holes: np.ndarray | None, meshes: list) -> tuple[dict, dict]:
        """({key: (mesh, triangle count)}, {key: failure}) for the chunks
        ``keys`` that have water; their meshes are added to ``meshes``."""
        settings, heights = self.settings, self._model.heights
        chunks, failures = {}, {}
        for cx, cy in keys:
            mesh = water_chunk(heights, settings.level, cx, cy, settings.edge_fade_depth,
                               settings.edge_fade_opacity, holes)
            if mesh is None:
                continue
            vertices, indices = mesh
            try:
                resource = self.renderer.set_prim_mesh(vertices, FVF_WATER, indices)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                failures[cx, cy] = f"Water chunk ({cx}, {cy}) skipped: {exc}"
                continue
            meshes.append(resource)
            chunks[cx, cy] = (resource, len(indices) // 3)
        return chunks, failures

    def _update_geometry(self) -> None:
        """Rebuild only the water chunks whose heights or hole vertices
        changed, and those whose upload failed. While a texture or effect
        has failed, every change rebuilds it all, which retries them."""
        changed = self._changed_vertices()
        if changed is True or self._texture_failures or self._target_failures:
            self._rebuild()
            return
        keys = set() if changed is None else set(chunks_touching(changed))
        keys = sorted(keys | set(self._chunk_failures), key=lambda key: key[::-1])
        if keys:
            model = self._model
            holes = hole_vertices(model.layers, self.lighting)
            meshes = []
            try:
                chunks, failures = self._build_chunks(keys, holes, meshes)
            except Exception:
                self._release(meshes)
                raise
            self._release([self._chunks.pop(k)[0] for k in keys if k in self._chunks])
            for key in keys:
                self._chunk_failures.pop(key, None)
            self._chunks.update(chunks)
            self._chunk_failures.update(failures)
            self._built = (model.heights.copy(), None if holes is None else holes.copy())
            self._assemble()
        self._geometry_dirty = False

    def _assemble(self) -> None:
        """The meshes, draws and failures from the chunks, row-major."""
        row_major = lambda item: item[0][::-1]
        self._chunks = dict(sorted(self._chunks.items(), key=row_major))
        self._meshes = [mesh for mesh, _ in self._chunks.values()]
        self._draws = [(self._effect, mesh, 0, count, -1, WATER_PRESET, -1, -1, 0, -1)
                       for mesh, count in self._chunks.values()]
        self.failures = (self._texture_failures + [f for _, f in sorted(self._chunk_failures.items(), key=row_major)]
                         + self._target_failures)

    def _ensure_targets(self, settings: WaterSettings) -> None:
        wanted = {"sky_cube": (CUBE_SIZE, True)} if settings.mode == MODE_WATER and self.water_lod == WATER_LOD_HIGH else {}
        if settings.needs_reflection and self.water_lod > WATER_LOD_LOW:
            wanted["reflection"] = (REFLECTION_SIZE, False)
        if settings.needs_refraction and self.water_lod == WATER_LOD_HIGH:
            wanted["refraction"] = (REFLECTION_SIZE, False)
        for role in list(self._targets):
            if role not in wanted:
                self.renderer.release_texture(self._targets.pop(role))
                self._cube_key = self._pass_key = None
        for role, (size, cube) in wanted.items():
            if role not in self._targets:
                self._targets[role] = self.renderer.create_target(size, size, cube)
                self._cube_key = self._pass_key = None     # a new (or reused) id holds nothing yet
        self._target_failures = []
        if settings.needs_reflection or settings.needs_refraction:
            if self._baked is None:
                try:
                    self._baked = self._load_effect(BAKED_EFFECT, BAKED_TECHNIQUE)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    self._target_failures = [f"Water reflections not drawn: {BAKED_EFFECT} unavailable ({exc})"]
        self._assemble()

    def _bake(self) -> None:
        """Render each terrain chunk top-down into 256x256, as FUN_14012ebc0.
        A chunk bakes again only when the terrain rebuilds it."""
        terrain = self._terrain
        key = (terrain.effect, terrain.effect_generation, self._baked, self._role_textures.get("fow"))
        serials = terrain.chunk_serials
        if key != self._bake_key:
            self._release_bake()
        elif {chunk: entry[0] for chunk, entry in self._bake_chunks.items()} == serials:
            return
        effect = terrain.effect
        if effect is None or self._baked is None or not terrain.chunk_meshes:
            self._release_bake()
            return
        if self._bake_target is None:
            self._bake_target = self.renderer.create_target(BAKE_SIZE, BAKE_SIZE)
        white = self._role_textures["fow"]
        row_major = lambda chunk: chunk[::-1]
        stale = [chunk for chunk in sorted(terrain.chunk_meshes, key=row_major)
                 if chunk not in self._bake_chunks or self._bake_chunks[chunk][0] != serials[chunk]]
        inputs = [(*entry[:7], white)  # W_Generic_White clouds
                  for chunk in stale for entry in terrain.chunk_pass_inputs(chunk)]
        bake_blocks, bake_draws = terrain._make_blocks(effect, inputs)
        baked = {}
        try:
            for key_name, value in bake_lighting().items():
                self._bind_value(effect, key_name, value)
            by_chunk = {}
            for entry, draw in zip(inputs, bake_draws):
                by_chunk.setdefault((entry[2].cx, entry[2].cy), []).append(draw)
            clear = d3dcolor(BAKE_CLEAR)
            cameras = bake_cameras(self._model.heights, stale)
            for cx, cy in stale:
                mesh, start, count = terrain.chunk_meshes[cx, cy]
                self._bind_camera(effect, cameras[cx, cy], BAKE_SIZE, BAKE_SIZE)
                self.renderer.render_target(self._bake_target, by_chunk.get((cx, cy), []), clear)
                texture = self.renderer.bake_texture(self._bake_target)
                baked[cx, cy] = (serials[cx, cy], texture, None, None)
                self.renderer.begin_param_block(self._baked)
                try:
                    u, v = baked_texgen(cx, cy)
                    self._bind(self._baked, "set_vector", "diffuseTexU", u)
                    self._bind(self._baked, "set_vector", "diffuseTexV", v)
                    self._bind(self._baked, "set_texture", "diffuseTexture", texture)
                finally:
                    block = self.renderer.end_param_block(self._baked)
                    baked[cx, cy] = (serials[cx, cy], texture, block,
                                     (self._baked, mesh, start, count, block, WATER_PRESET, -1, -1, 0, -1))
        except Exception:
            self._release(blocks=[entry[2] for entry in baked.values() if entry[2] is not None])
            self._release(textures=[entry[1] for entry in baked.values()])
            raise
        finally:
            self._release(blocks=bake_blocks)
            terrain._bind_globals(effect)
        gone = [chunk for chunk in self._bake_chunks if chunk not in terrain.chunk_meshes or chunk in baked]
        self._release(blocks=[self._bake_chunks[chunk][2] for chunk in gone])
        self._release(textures=[self._bake_chunks[chunk][1] for chunk in gone])
        entries = {chunk: entry for chunk, entry in self._bake_chunks.items() if chunk not in gone}
        entries.update(baked)
        self._bake_chunks = dict(sorted(entries.items(), key=lambda item: row_major(item[0])))
        self._baked_textures = [entry[1] for entry in self._bake_chunks.values()]
        self._baked_blocks = [entry[2] for entry in self._bake_chunks.values()]
        self._baked_draws = [entry[3] for entry in self._bake_chunks.values()]
        self._bake_key = key
        self._bake_serial += 1

    # --- per frame --------------------------------------------------------

    def sync(self, camera: EditorCamera, width: int, height: int, seconds: float = 0.) -> None:
        self._refresh_settings()
        if self._suspended:
            return
        if self._dirty:
            self._rebuild()
        elif self._geometry_dirty:
            self._update_geometry()
        settings = self.settings
        if not self._visible or settings is None or not self._draws:
            return
        fog = self.lighting
        r, g, b = (int(np.clip(c, 0, 1) * 255) for c in fog.fog_colour)
        fog_states = ((28, int(fog.fog_enabled)), (34, 0xFF000000 | (r << 16) | (g << 8) | b))
        for preset, cull in ((WATER_PRESET, _CULL_CW), (REFLECTION_PRESET, _CULL_CCW),
                             (REFRACTION_PRESET, _CULL_CW)):
            self.renderer.set_render_state_preset(preset, fog_states + ((D3DRS_CULLMODE, cull),))
        effect = self._effect
        rows, cols = self._model.heights.shape
        for key, value in fog.constants.items():
            self._bind_value(effect, key, value)
        for key, value in water_constants(settings, seconds, rows, cols, self.water_lod).items():
            self._bind_value(effect, key, value)
        self._bind_camera(effect, camera, width, height)
        if self.water_lod == WATER_LOD_LOW:
            self._bind_fixed_water_camera(effect, camera, width, height, seconds, fog_states)
        textures = {**self._role_textures, **self._targets}
        texture_parameters = water_texture_parameters(settings.mode)
        if settings.mode == MODE_WATER and self.water_lod < WATER_LOD_HIGH:
            texture_parameters = {**texture_parameters, "BaseTexture": "bump_low", "Bump0Texture": "bump_low"}
        for parameter, role in texture_parameters.items():
            if role in textures:
                self._bind(effect, "set_texture", parameter, textures[role])
        self._render_targets(settings, camera, width, height, seconds)

    def _bind_fixed_water_camera(self, effect: int, camera: EditorCamera, width: int, height: int,
                                 seconds: float, fog_states: tuple[tuple[int, int], ...]) -> None:
        """The low-water effect generates texture coordinates from camera-space positions."""
        world, view, projection = camera.matrices(width, height)
        inverse_view: np.ndarray = np.linalg.inv(view).astype(np.float32)
        self._bind(effect, "set_matrix", "VIEWINVERSE", inverse_view)
        constants: dict[str, np.ndarray] = water_constants(self.settings, seconds, lod=0)
        texgen: np.ndarray = np.eye(4, dtype=np.float32)
        texgen[:, 0], texgen[:, 1] = constants["BaseTexU"], constants["BaseTexV"]
        self._bind(effect, "set_matrix", "BaseFFTM", (inverse_view @ texgen).T)
        states: list[tuple[int, int, int, int]] = [(STATE_RENDER, 0, key, value) for key, value in fog_states]
        states.append((STATE_RENDER, 0, D3DRS_CULLMODE, _CULL_CW))
        for offset, (kind, matrix) in enumerate(((D3DTS_WORLD, world), (D3DTS_VIEW, view),
                                                 (D3DTS_PROJECTION, projection))):
            number: int = WATER_CAMERA_MATRIX_BASE + offset
            self.renderer.set_texture_transform(number, np.asarray(matrix, dtype=np.float32))
            states.append((STATE_TRANSFORM, 0, kind, number))
        self.renderer.set_state_preset(WATER_PRESET, states)

    def _render_targets(self, settings: WaterSettings, camera: EditorCamera, width: int, height: int,
                        seconds: float = 0.) -> None:
        """Render the sky cube and the reflection and refraction targets. A
        target keeps its contents until a device reset, so a pass is rendered
        again only when what it draws changed: the sky (its cube_signature),
        the clear colour, the camera, the baked chunks, the lighting or the
        device; the Ice reflection draws the time-animated domes every frame."""
        sky = d3dcolor(settings.sky_colour)
        cube = self._targets.get("sky_cube")
        generation = getattr(self.renderer, "reset_generation", None)
        dome = self._sky
        if cube is not None:
            # A sky without a signature (a stub) is drawn afresh every frame.
            signature = None if dome is None else getattr(dome, "cube_signature", None) or (object(), None)
            key = (cube, sky, generation, None if signature is None else signature[0],
                   None if signature is None else signature[1])
            cached = self._cube_key
            if not (binding.FRAME_CACHE and cached is not None and cached[4] is key[4] and cached == key):
                self._cube_key = None
                for face in range(6):
                    # DECOMPILED FUN_1401e9d90: cleared to the water sky colour, then the domes.
                    draws = dome.cube_draws(face) if dome is not None else []
                    self.renderer.render_target(cube, draws, sky, face)
                self._cube_key = key
        # Only reflection and refraction target draws sample the baked terrain.
        if "reflection" not in self._targets and "refraction" not in self._targets:
            return
        if self._baked is not None and self._terrain is not None:
            self._bake()
        _, view, projection = camera.matrices(width, height)
        eye = np.asarray(camera.eye, dtype=np.float64)
        with_sky = settings.mode != MODE_WATER and dome is not None and "reflection" in self._targets
        key = (tuple(sorted(self._targets.items())), view.tobytes(), projection.tobytes(), eye.tobytes(), settings,
               generation, self._baked, self._bake_serial, self.lighting, seconds if with_sky else None)
        cached = self._pass_key
        if binding.FRAME_CACHE and cached is not None and cached[8] is key[8] and cached == key:
            return
        self._pass_key = None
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
                for name in ("m_sphAll", "m_fogVals"):
                    self._bind_value(self._baked, name, self.lighting.constants[name])
                self._bind_camera(self._baked, pass_camera, width, height)
            if (preset == REFLECTION_PRESET and (settings.mode != MODE_WATER or self.water_lod == WATER_LOD_MEDIUM) and self._sky is not None):
                # OBSERVED trace_ice #22: the dome after the chunks. Water at LOD 2
                # hides the domes and clears white (FUN_1401e9250, pass42 section 2).
                draws = draws + self._sky.reflection_draws(pass_camera, width, height, seconds)
            self.renderer.render_target(target, draws, clear)
        self._pass_key = key
