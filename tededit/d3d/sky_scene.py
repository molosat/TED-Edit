"""Sky domes in the native view and render_capture (pass43).

Dome types, ALOs and textures arrive already parsed from the background
texture request (``SKY_ASSETS_KEY``); this module only uploads them and binds
per-frame constants. Each item owns one effect instance per pass (main frame,
sky-cube faces, Ice reflection), so their constants never overwrite each other;
all three load during the rebuild, so a broken effect drops only its items.
Failures are reported per item; a pending device reset (-4) propagates and the
rebuild is retried on the next frame. Any other rebuild failure releases the
sky and suspends it until an input changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import binding
from .prims import RS, STATE_RENDER, STATE_SAMPLER, d3d_material, prim_lights
from .renderer import (D3DTS_PROJECTION, D3DTS_VIEW, D3DTS_WORLD, STATE_TRANSFORM, TOPOLOGY_TRIANGLES,
                       RendererError, UnknownParameterError)
from .scene import solid_texture
from .sky import (SKY_ASSETS_KEY, cube_projection, cube_views, engine_constants, item_world,
                  material_values, sky_items, sky_settings, sky_sph, sun_vector)
from .terrain_lighting import terrain_lighting

if TYPE_CHECKING:
    from ..model import MapModel
    from .camera import EditorCamera
    from .sky import SkyItem
    from .terrain_lighting import TerrainLighting

# Render state presets after water's 6, 8 and 9 (tracks start at 32).
# OBSERVED: CULL CW in the main frame, CCW in the cube faces and the mirrored
# Ice reflection (D3DRS_CULLMODE 22). The effects set Z and blend states.
SKY_PRESET, SKY_CUBE_PRESET, SKY_REFLECTION_PRESET = 10, 11, 12
# Opaque main-frame sky meshes: CULL CW and colour writes RGB, as the
# editor's Opaque phase (OBSERVED pass46: COLORWRITEENABLE 7), so the frame
# alpha stays the clear's for the soft-shadow pass.
SKY_OPAQUE_PRESET = 16
# In_Background domes (space) draw before a depth-only clear (OBSERVED
# trace_space Clear flags 6 after the nebula); TED-Edit instead stops them
# writing depth (D3DRS_ZWRITEENABLE 14), which leaves the same depth buffer.
SKY_BACKGROUND_POST = 13
# Fixed-function items (a technique whose pass has no vertex shader, as the
# shipped MeshAlpha and MeshAlphaScroll, whose shader techniques are
# commented out): one preset and three stored matrices (world, view,
# projection) per item and role, from these ids up.
SKY_FF_PRESET, SKY_FF_MATRIX = 8192, 8192
_NOT_READY = -4
ROLES = ("main", "cube", "reflection")
# Engine fixed-function states (OBSERVED trace_domes_a and trace_domes_b,
# pass49): vertex range fog and the material sources the prims also use,
# trilinear filtering on stage 0.
_FF_STATES = (("COLORVERTEX", 0), ("LOCALVIEWER", 0), ("NORMALIZENORMALS", 1),
              ("DIFFUSEMATERIALSOURCE", 0), ("SPECULARMATERIALSOURCE", 0),
              ("FOGVERTEXMODE", 3), ("RANGEFOGENABLE", 1))
_SAMP_MAGFILTER, _SAMP_MINFILTER, _SAMP_MIPFILTER, _LINEAR = 5, 6, 7, 2
_CUBE_VIEWS, _CUBE_PROJECTION = cube_views(), cube_projection()


def _terrain_bounds(heights: np.ndarray | None) -> tuple[tuple[int, int], float, float] | None:
    """What dome_position reads of the heights (shape, float32 min and max):
    the world cache's key, so an edit in place is seen at the next set_model."""
    if heights is None or not np.size(heights):
        return None
    return heights.shape, float(np.float32(np.min(heights))), float(np.float32(np.max(heights)))


def _float_bits(value: float) -> int:
    return int(np.array(value, dtype=np.float32).view(np.uint32))


def _recoverable(exc: RuntimeError | RendererError) -> bool:
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


def is_sky_texture_key(key: int | str | tuple[str, str]) -> bool:
    return key == SKY_ASSETS_KEY


class SkyScene:
    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self._model = self._document = None
        self._heights = None
        self._terrain_bounds = None
        self.settings = None
        self._settings_stale = True
        self._external_lighting = None
        self.lighting = terrain_lighting(None)
        self._assets = None
        self._dirty = True
        self._effect_bytes = {}
        self._missing = set()
        self._items = []           # (SkyItem, mesh id)
        # Bumped whenever the items are rebuilt or dropped (cube renderers
        # re-render their faces only when it or the device changes).
        self.version = 0
        self._instances = {}       # (item index, role) -> effect id
        self._fixed = frozenset()  # item indices drawn through the fixed-function pipeline
        self._materials = {}       # item index -> [(binding, ...)]
        self._meshes, self._textures = [], []
        self._failed = {}          # effect name -> error
        self._suspended = False
        self.failures = []
        self._camera = None
        # Per-frame caches (binding.FRAME_CACHE), all keyed by the items'
        # version and the lighting object: the sph matrices per role, each
        # item's world matrix and the constants bound per (item, role). An
        # instance's parameters persist on the device, so a pass whose inputs
        # are unchanged binds nothing but TIME. (The cube faces share one
        # instance per item, so a face's draws are never kept: each face must
        # be bound right before it is rendered.)
        self._sph_cache = (None, {})
        self._worlds = {}
        self._bound = {}

    # --- inputs -----------------------------------------------------------

    def set_model(self, model: MapModel | None) -> None:
        self._model = model
        self._heights = None if model is None else model.heights
        self._terrain_bounds = _terrain_bounds(self._heights)

    def set_document(self, document) -> None:
        """Settings are re-read at the next sync (a design decisions this after edits);
        resources are rebuilt only when the dome names or the kind change."""
        self._document = document
        self._settings_stale = True

    def set_lighting(self, lighting: TerrainLighting) -> None:
        """The terrain's lighting (land); without it the scene reads its own."""
        if lighting is not self._external_lighting:
            self._external_lighting = lighting
            self._settings_stale = True

    def set_texture_bytes(self, textures) -> None:
        assets = dict(textures).get(SKY_ASSETS_KEY)
        if assets is not self._assets:
            self._assets = assets
            self._mark_dirty()

    @property
    def clear_colour(self) -> tuple[float, float, float] | None:
        """The main frame's clear colour, or None when no map supplies one."""
        return None if self.settings is None else self.settings.clear

    @property
    def effect_names(self) -> tuple[str, str]:
        return tuple(sorted({Path(item.shader).name for item, _ in self._items} | set(self._failed)))

    def reload_effect(self, name: str) -> bool:
        if name not in self.effect_names:
            return False
        self._effect_bytes.pop(name.upper(), None)
        self._mark_dirty()
        return True

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._suspended = False

    # --- helpers ----------------------------------------------------------

    def _refresh_settings(self) -> None:
        if not self._settings_stale:
            return
        self._settings_stale = False
        document = self._document
        lighting = self._external_lighting
        if lighting is None or document is None:
            lighting = terrain_lighting(document)
        self.lighting = lighting
        settings = sky_settings(document, lighting.env) if document is not None else None
        if settings != self.settings:
            if self.settings is None or settings is None or settings.request != self.settings.request:
                self._mark_dirty()
            self.settings = settings

    def _bind(self, effect: int, method: str, key: str, value: np.ndarray) -> None:
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            self._missing.add((effect, key))

    def _bind_constants(self, effect: int, constants: dict[str, np.ndarray]) -> None:
        for key, value in constants.items():
            value = np.asarray(value, dtype=np.float32)
            method = ("set_matrix_array" if value.ndim == 3 else "set_matrix" if value.shape == (4, 4)
                      else "set_vector" if value.shape == (4,) else "set_float_array")
            self._bind(effect, method, key, value)

    def _effect_data(self, shader: str) -> bytes:
        key = Path(shader).name.upper()
        if key not in self._effect_bytes:
            self._effect_bytes[key] = self.effects.resolve(shader).data
        return self._effect_bytes[key]

    def _release(self, meshes: list | tuple = (), textures: list | tuple = (), effects=()) -> None:
        for effect in effects:
            self.renderer.release_effect(effect)
        for mesh in meshes:
            self.renderer.release_mesh(mesh)
        for texture in textures:
            self.renderer.release_texture(texture)

    def clear(self) -> None:
        """Release every device resource (the renderer is being replaced)."""
        self._drop()
        self._mark_dirty()

    def _drop(self) -> None:
        self._release(self._meshes, self._textures, self._instances.values())
        self._items, self._instances, self._materials, self._meshes, self._textures = [], {}, {}, [], []
        self.version += 1
        self._missing = set()
        self._camera = None
        self._worlds, self._bound = {}, {}

    # --- building ---------------------------------------------------------

    def _rebuild(self) -> None:
        assets = self._assets
        settings = self.settings
        failures = []
        if settings is not None and assets is not None and assets.request == settings.request:
            items, failures = sky_items(assets)
            failures = list(assets.failures) + failures
        else:
            items = []
        meshes, textures, built, materials, failed, instances, fixed = [], [], [], {}, {}, {}, set()
        white = []
        loaded = {}

        def texture(name: str) -> int:
            key = name.lower()
            if key in loaded:
                return loaded[key]
            data = assets.textures.get(key)
            resource = None
            if data is not None:
                try:
                    resource = self.renderer.load_texture(data)
                    textures.append(resource)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Sky texture {name} failed to load ({exc}); using white")
            else:
                failures.append(f"Missing sky texture {name}; using white")
            if resource is None:
                if not white:
                    white.append(self.renderer.load_texture(solid_texture(255, 255, 255)))
                    textures.append(white[0])
                resource = white[0]
            loaded[key] = resource
            return resource

        missing = set()
        try:
            for item in items:
                name = Path(item.shader).name
                if name in failed:
                    continue
                try:
                    data = self._effect_data(item.shader)
                except Exception as exc:
                    failed[name] = str(exc)
                    failures.append(f"Sky effect {name} unavailable: {exc}")
                    continue
                material = (material_values(item.params),
                            [(p.name, texture(p.value)) for p in item.params if p.kind == "texture" and p.value])
                index = len(built)
                loaded_roles = {}
                try:
                    for role in ROLES:
                        loaded_roles[index, role] = self._load_instance(data, material, missing)
                except Exception as exc:
                    self._release(effects=loaded_roles.values())
                    if not _recoverable(exc):
                        raise
                    failed[name] = str(exc)
                    failures.append(f"Sky effect {name} failed to load: {exc}")
                    continue
                try:
                    mesh = self.renderer.set_prim_mesh(item.vertices, item.fvf, item.indices)
                except Exception as exc:
                    self._release(effects=loaded_roles.values())
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Sky dome {item.dome.name} mesh {item.mesh} skipped: {exc}")
                    continue
                meshes.append(mesh)
                instances.update(loaded_roles)
                try:
                    if self._fixed_function(loaded_roles[index, "main"]):
                        fixed.add(index)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Sky dome {item.dome.name}: technique probe failed, "
                                    f"drawn as a shader technique: {exc}")
                built.append((item, mesh))
                materials[index] = material
        except Exception:
            self._release(meshes, textures, instances.values())
            raise
        self._release(self._meshes, self._textures, self._instances.values())
        self._items, self._meshes, self._textures, self._materials = built, meshes, textures, materials
        self.version += 1
        self._instances, self._failed, self._missing = instances, failed, missing
        self._fixed = frozenset(fixed)
        self.failures = failures
        self.renderer.set_render_state_preset(SKY_PRESET, ((22, 2),))
        self.renderer.set_render_state_preset(SKY_OPAQUE_PRESET, ((22, 2), (168, 7)))
        self.renderer.set_render_state_preset(SKY_CUBE_PRESET, ((22, 3),))
        self.renderer.set_render_state_preset(SKY_REFLECTION_PRESET, ((22, 3),))
        self.renderer.set_render_state_preset(SKY_BACKGROUND_POST, ((14, 0),))
        # Cleared only after a complete rebuild, so a pending reset (-4) retries it.
        self._dirty = False

    def _load_instance(self, data: bytes, material: tuple[list[tuple], list[tuple]], missing: set) -> int:
        """One effect instance with the item's material bound; released on failure."""
        effect = self.renderer.load_effect(data)
        try:
            values, textures = material
            bindings = [("set_vector" if kind == "vector" else "set_float_array", name, value)
                        for name, kind, value in values]
            bindings += [("set_texture", name, resource) for name, resource in textures]
            for method, name, value in bindings:
                try:
                    getattr(self.renderer, method)(effect, name, value)
                except UnknownParameterError:
                    missing.add((effect, name))
        except Exception:
            self.renderer.release_effect(effect)
            raise
        return effect

    def _fixed_function(self, effect: int) -> bool:
        probe = getattr(self.renderer, "effect_fixed_function", None)
        return bool(probe(effect)) if probe is not None else False

    def _instance(self, index: int, role: str) -> int:
        return self._instances[index, role]

    def _draw(self, index: int, role: str, preset: int, post: int = -1) -> tuple[int, ...]:
        item, mesh = self._items[index]
        if index in self._fixed:
            preset = SKY_FF_PRESET + 3 * index + ROLES.index(role)
        return (self._instance(index, role), mesh, 0, item.primitive_count, -1, preset, post, -1,
                TOPOLOGY_TRIANGLES, -1)

    def _sph(self, role: str) -> np.ndarray:
        lighting, cache = self._sph_cache
        if lighting is not self.lighting:
            cache = {}
            self._sph_cache = (self.lighting, cache)
        sph = cache.get(role)
        if sph is None:
            sph = cache[role] = sky_sph(self.lighting, role)
        return sph

    def _world(self, index: int, role: str | tuple[str, int], item: SkyItem, eye: np.ndarray | None, view: np.ndarray,
               sun: np.ndarray, cube: bool = False) -> np.ndarray:
        """item_world, kept while the pose, the sun, the settings and the
        heights it reads stay (a billboard's needs the eye and the view)."""
        key = (self.version, self.settings, self._terrain_bounds, None if eye is None else eye.tobytes(),
               view.tobytes(), sun.tobytes())
        cached = self._worlds.get((index, role))
        if binding.FRAME_CACHE and cached is not None and cached[0] == key:
            return cached[1]
        world = item_world(item, self.settings, self._heights, eye, view, sun, cube=cube)
        self._worlds[index, role] = (key, world)
        return world

    def _bind_pass(self, index: int, role: str, world: np.ndarray, view: np.ndarray, projection: np.ndarray,
                   eye: np.ndarray, seconds: float, sph: np.ndarray) -> None:
        """Bind one pass of one item. The instance keeps its parameters, so
        when everything but the clock is as last bound only TIME is set."""
        effect = self._instance(index, role)
        key = (self.version, self.lighting, np.asarray(world).tobytes(), view.tobytes(), projection.tobytes(),
               np.asarray(eye).tobytes(), np.asarray(sph).tobytes())
        bound = self._bound.get((index, role))
        if binding.FRAME_CACHE and bound is not None and bound[1] is key[1] and bound == key:
            self._bind(effect, "set_float_array", "TIME", np.array((seconds,), dtype=np.float32))
            return
        self._bound.pop((index, role), None)
        constants = engine_constants(world, view, projection, eye, seconds, sph, self.lighting)
        self._bind_constants(effect, constants)
        if index in self._fixed:
            self._bind_fixed_function(index, role, world, view, projection)
        self._bound[index, role] = key

    def _bind_fixed_function(self, index: int, role: str, world: np.ndarray, view: np.ndarray,
                             projection: np.ndarray) -> None:
        """A fixed-function item: the engine sets the transforms and the fog
        the technique leaves out (OBSERVED trace_domes_a / trace_domes_b,
        pass49). World is the item's (bone only in the cube), view and
        projection the pass's; the main frame fogs with the environment's
        linear vertex range fog; the cube fogs nothing and writes RGB.
        Colour writes otherwise follow the shader items' presets this replaces
        (RGB for opaque main items, SKY_OPAQUE_PRESET; untraced for FF). The technique sets the material, texture, blending and
        MeshAlphaScroll's texture transform. Lights are the frame's
        (prim_lights, OBSERVED equal in the main frame); the cube's (sun
        colour * 0.5, fills * 0.1) are not reproduced: deviation D6, pass49."""
        slot = ROLES.index(role)
        base = SKY_FF_MATRIX + 3 * (3 * index + slot)
        for offset, matrix in enumerate((world, view, projection)):
            self.renderer.set_texture_transform(base + offset, np.asarray(matrix, dtype=np.float32))
        item = self._items[index][0]
        fog = role != "cube" and self.lighting.fog_enabled
        r, g, b = (int(np.clip(c, 0, 1) * 255) for c in self.lighting.fog_colour)
        states = [(STATE_RENDER, 0, 22, 2 if role == "main" else 3),
                  (STATE_RENDER, 0, RS["FOGENABLE"], int(fog)),
                  (STATE_RENDER, 0, RS["FOGCOLOR"], 0xFF000000 | r << 16 | g << 8 | b),
                  (STATE_RENDER, 0, RS["FOGSTART"], _float_bits(self.lighting.fog_start)),
                  (STATE_RENDER, 0, RS["FOGEND"], _float_bits(self.lighting.fog_end))]
        states += [(STATE_RENDER, 0, RS[name], value) for name, value in _FF_STATES]
        if role == "cube" or (role == "main" and not item.transparent and not item.in_background):
            states.append((STATE_RENDER, 0, RS["COLORWRITEENABLE"], 7))
        states += [(STATE_SAMPLER, 0, state, _LINEAR) for state in (_SAMP_MAGFILTER, _SAMP_MINFILTER, _SAMP_MIPFILTER)]
        states += [(STATE_TRANSFORM, 0, kind, base + offset)
                   for offset, kind in enumerate((D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION))]
        self.renderer.set_state_preset(SKY_FF_PRESET + 3 * index + slot, states)

    # --- per frame --------------------------------------------------------

    def sync(self, camera: EditorCamera, width: int, height: int, seconds: float = 0.) -> None:
        """Rebuild when inputs changed, then bind the main frame's constants."""
        self._camera = None
        self._refresh_settings()
        if self._dirty and not self._suspended:
            try:
                self._rebuild()
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                # Never keep drawing the previous build; retry when an input changes.
                self._drop()
                self._suspended = True
                self.failures = [f"Sky not drawn: {exc}"]
                raise
        if not self._items:
            return
        world0, view, projection = camera.matrices(width, height)
        if self._fixed:
            # Fixed-function items light with the frame's lights, the same
            # per-frame inputs PrimScene sets (pass41 D4).
            self.renderer.set_fixed_function(world0, view, projection, prim_lights(self.lighting), d3d_material())
        eye = np.asarray(camera.eye, dtype=float)
        sun = sun_vector(self.lighting)
        sph_main, sph_background = self._sph("main"), self._sph("background")
        for index, (item, _) in enumerate(self._items):
            world = self._world(index, "main", item, eye, view, sun)
            sph = sph_background if item.in_background else sph_main
            self._bind_pass(index, "main", world, view, projection, eye, seconds, sph)
        self._camera = (view, projection, eye, seconds)

    def _main_draws(self, background: bool, transparent: bool) -> list:
        if self._camera is None:
            return []
        preset = SKY_OPAQUE_PRESET if not background and not transparent else SKY_PRESET
        return [self._draw(i, "main", preset, SKY_BACKGROUND_POST if background else -1)
                for i, (item, _) in enumerate(self._items)
                if item.in_background == background and item.transparent == transparent]

    @property
    def background_draws(self) -> list:
        """In_Background domes, opaque then transparent, before everything else."""
        return self._main_draws(True, False) + self._main_draws(True, True)

    @property
    def opaque_draws(self) -> list:
        """Opaque sky meshes, after the terrain and prims (the editor's Opaque phase)."""
        return self._main_draws(False, False)

    @property
    def transparent_draws(self) -> list:
        """Transparent sky meshes (the sun), after the water."""
        return self._main_draws(False, True)

    @property
    def draws(self) -> list:
        return self.background_draws + self.opaque_draws + self.transparent_draws

    @property
    def cube_signature(self) -> tuple[int, TerrainLighting]:
        """What the cube faces' draws depend on: (version, lighting object).
        A cube renderer re-renders its faces when this changes (compare the
        lighting by identity) or the device was reset."""
        return self.version, self.lighting

    def cube_draws(self, face: int) -> list:
        """Bind one sky-cube face (time 0, the cube's light context) and return
        its draws, opaque then transparent; render them into the face at once
        (the faces share each item's cube instance)."""
        if not self._items:
            return []
        view, projection = _CUBE_VIEWS[face], _CUBE_PROJECTION
        sph = self._sph("cube")
        sun = sun_vector(self.lighting)
        order = sorted(range(len(self._items)), key=lambda i: self._items[i][0].transparent)
        for index in order:
            item, _ = self._items[index]
            world = self._world(index, ("cube", face), item, None, view, sun, cube=True)
            self._bind_pass(index, "cube", world, view, projection, np.zeros(3), 0., sph)
        return [self._draw(index, "cube", SKY_CUBE_PRESET) for index in order]

    def reflection_draws(self, camera: EditorCamera, width: int, height: int,
                         seconds: float = 0.) -> list[tuple[int, ...]]:
        """Bind the Ice reflection pass and return its sky draws.

        OBSERVED (trace_ice #22): the dome after the baked chunks, culled CCW.
        OBSERVED (trace_ice_sun, pass49): Transparent-phase sky meshes draw
        too, after the opaque ones (Day_Snow's MeshAdditive after its dome).
        """
        if not self._items:
            return []
        _, view, projection = camera.matrices(width, height)
        eye = np.asarray(camera.eye, dtype=float)
        sun = sun_vector(self.lighting)
        sph = self._sph("main")
        out = []
        order = sorted(range(len(self._items)), key=lambda i: self._items[i][0].transparent)
        for index in order:
            item, _ = self._items[index]
            if item.in_background:
                continue
            world = self._world(index, "reflection", item, eye, view, sun)
            self._bind_pass(index, "reflection", world, view, projection, eye, seconds, sph)
            out.append(self._draw(index, "reflection", SKY_REFLECTION_PRESET))
        return out
