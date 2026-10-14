"""Map objects as static ALO meshes in the native view and render_capture (pass44).

Types, ALOs and texture bytes arrive already parsed from the background
loader (``ObjectAssets``); this module uploads them and binds constants.

- One effect instance per material (model, mesh, sub-mesh, background), its
  ALO material bound once; the per-object values (world, eye and light in
  object space, team colour) and the frame's camera and lighting go into one
  parameter block per draw, recorded in a single native call and re-recorded
  only when the camera, the lighting or the object changes.
- Materials are uploaded a few at a time within a per-frame budget, so a
  large map never stalls the GUI thread; objects appear as their materials
  become ready.
- Object edits re-place only the changed objects; new models or textures
  arrive through a new asset set.
- Failures are reported per material; a pending device reset (-4)
  propagates and the work is retried on the next frame.
"""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from ..alo import AloError, declaration_vertices
from .objects import (DRAW_KEYS, OPAQUE_PHASES, SKIPPED_PHASES, TRANSPARENT_PHASE, back_to_front,
                      draw_constant_rows, frame_constants, object_draws, skipped_summary, visible)
from .renderer import TOPOLOGY_TRIANGLES, RendererError, UnknownParameterError
from .scene import solid_texture
from .terrain_lighting import _read, terrain_lighting
from .water import CUBE_SIZE, d3dcolor, fow_texgen

# Render state presets (sky 10..13, water 6/8/9, tracks from 16). OBSERVED on
# every object draw: CULL CW, the environment's fog, colour writes RGB for
# opaque and RGBA for transparent effects; the effects set Z and blending.
OBJECT_PRESET, OBJECT_TRANSPARENT_PRESET = 7, 14
_NOT_READY = -4
# Effect-loading budget per frame (seconds).
BUDGET = 0.025


def _recoverable(exc):
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


@dataclass
class Material:
    effect: int
    mesh: int
    primitives: int
    phase: str
    shader: str


class ObjectScene:
    def __init__(self, renderer, effects):
        self.renderer, self.effects = renderer, effects
        self._model = self._document = None
        self._assets = None
        self._external_lighting = None
        self.lighting = terrain_lighting(None)
        self._wind = 0.
        self._fow = None
        self._settings_stale = True
        self._visible = True
        self._sky = None
        self._objects = {}         # objectid -> ObjectInfo placed
        self._draws = {}           # objectid -> [ObjectDraw]
        self._skipped = {}         # objectid -> {reason: count}
        self._materials = {}       # (model, mesh, sub, background) -> Material, or None (failed)
        self._pending = []         # material keys awaiting upload
        self._material_failures = {}
        self._textures = {}        # texture name (lower case) -> id
        self._texture_sources = {} # texture name -> the asset bytes it was made from (None: white)
        self._material_models = {} # material key -> the AloModel it was built from
        self._white = None
        self._cube = None
        self._cube_users = set()
        self._blocks = {}          # (objectid, index) -> (block id, frame key, material key)
        self._object_blocks = {}   # objectid -> {(objectid, index)}
        self._effect_bytes = {}
        self._failed_effects = {}
        self._time_missing = set()
        self._dirty = True
        self._frame_key = None
        self.failures = []
        self._lists = ([], [], [])

    # --- inputs -----------------------------------------------------------

    def set_model(self, model):
        self._model = model
        if model is not None and model.heights is not None:
            fow = fow_texgen(*model.heights.shape)
        else:
            fow = None
        if (fow is None) != (self._fow is None) or (fow is not None and not all(
                np.array_equal(a, b) for a, b in zip(fow, self._fow))):
            self._fow = fow
            self._frame_key = None
        self._place()

    def set_document(self, document):
        self._document = document
        self._settings_stale = True

    def set_lighting(self, lighting):
        if lighting is not self._external_lighting:
            self._external_lighting = lighting
            self._settings_stale = True

    def set_assets(self, assets):
        if assets is not self._assets:
            self._assets = assets
            self._dirty = True

    def set_visible(self, visible):
        self._visible = bool(visible)

    def set_sky(self, sky):
        """The sky scene whose cube faces feed SKY_CUBE_TEXTURE (reflective effects)."""
        self._sky = sky

    @property
    def effect_names(self):
        names = {Path(m.shader).name for m in self._materials.values() if m is not None}
        return tuple(sorted(names | set(self._failed_effects)))

    def reload_effect(self, name):
        if name not in self.effect_names:
            return False
        self._effect_bytes.pop(name.upper(), None)
        self._failed_effects.pop(name, None)
        for key, material in list(self._materials.items()):
            if material is None or Path(material.shader).name == name:
                self._release_material(key)
        # Every failed material is retried, so only texture and other effects'
        # failures still stand.
        self._material_failures = {k: v for k, v in self._material_failures.items()
                                   if k.startswith("texture ") or k in self._failed_effects}
        self._frame_key = None
        self._queue_missing()
        return True

    # --- helpers ----------------------------------------------------------

    def _refresh_settings(self):
        if not self._settings_stale:
            return
        self._settings_stale = False
        lighting = self._external_lighting
        if lighting is None:
            lighting = terrain_lighting(self._document)
        self.lighting = lighting
        wind = float(_read(self._document, "env.wind_heading", {"env": lighting.env}, 0.) or 0.)
        if wind != self._wind:
            self._wind = wind
            self._place(force=True)
        self._frame_key = None

    def _place(self, force=False):
        """Re-place changed objects only (all when the assets or wind change)."""
        objects = {} if self._model is None else {o.objectid: o for o in self._model.objects}
        assets = self._assets
        for oid in list(self._draws):
            if oid not in objects:
                self._drop_object(oid)
        for oid, obj in objects.items():
            if not force and self._objects.get(oid) == obj and oid in self._draws:
                continue
            self._drop_object(oid)
            draws, skipped = object_draws(obj, assets, self._wind) if assets is not None else ([], {})
            self._objects[oid], self._draws[oid], self._skipped[oid] = obj, draws, skipped
        self._queue_missing()

    def _drop_object(self, oid):
        for key in list(self._object_blocks.pop(oid, ())):
            self._delete_block(key)
        self._objects.pop(oid, None)
        self._draws.pop(oid, None)
        self._skipped.pop(oid, None)

    def _delete_block(self, key):
        entry = self._blocks.pop(key, None)
        if entry is None:
            return
        self._object_blocks.get(key[0], set()).discard(key)
        block = entry[0]
        try:
            self.renderer.delete_param_block(block)
        except RendererError:
            pass  # the block went with its effect

    def _queue_missing(self):
        queued = set(self._pending)
        for draws in self._draws.values():
            for draw in draws:
                key = (*draw.material, draw.background)
                if key not in self._materials and key not in queued:
                    self._pending.append(key)
                    queued.add(key)

    def _effect_data(self, shader):
        key = Path(shader).name.upper()
        if key not in self._effect_bytes:
            self._effect_bytes[key] = self.effects.resolve(shader).data
        return self._effect_bytes[key]

    def _texture(self, name):
        key = name.lower()
        if key in self._textures:
            return self._textures[key]
        data = self._assets.textures.get(key) if self._assets is not None else None
        resource = None
        if data is not None:
            try:
                resource = self.renderer.load_texture(data)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._material_failures[f"texture {name}"] = f"Object texture {name} failed to load ({exc}); using white"
        else:
            self._material_failures[f"texture {name}"] = f"Missing object texture {name}; using white"
        if resource is None:
            resource = self._white_texture()
        self._textures[key] = resource
        self._texture_sources[key] = data
        return resource

    def _white_texture(self):
        if self._white is None:
            self._white = self.renderer.load_texture(solid_texture(255, 255, 255))
        return self._white

    def _cube_texture(self):
        if self._cube is None:
            self._cube = self.renderer.create_target(CUBE_SIZE, CUBE_SIZE, True)
        return self._cube

    def _release_material(self, key):
        material = self._materials.pop(key, None)
        self._material_models.pop(key, None)
        for block_key in [k for k, entry in self._blocks.items() if entry[2] == key]:
            self._delete_block(block_key)
        if material is None:
            return
        self._cube_users.discard(material.effect)
        self._time_missing.discard(material.effect)
        self.renderer.release_effect(material.effect)
        self.renderer.release_mesh(material.mesh)

    def clear(self):
        """Release every device resource (the renderer is being replaced)."""
        self._drop_all()
        self._dirty = True

    def _drop_all(self):
        for key in list(self._blocks):
            self._delete_block(key)
        for key in list(self._materials):
            self._release_material(key)
        for texture in set(self._textures.values()) | {self._white, self._cube} - {None}:
            self.renderer.release_texture(texture)
        self._textures, self._white, self._cube, self._texture_sources = {}, None, None, {}
        self._materials, self._pending, self._material_failures = {}, [], {}
        self._cube_users, self._time_missing, self._failed_effects = set(), set(), {}
        self._frame_key = None
        self._lists = ([], [], [])

    # --- building ---------------------------------------------------------

    def _rebuild(self):
        """New assets: keep the materials whose ALO and textures are the same
        objects (the loader's cache shares them), drop the rest, and re-place
        every object."""
        assets = self._assets
        textures_kept = assets is not None and all(
            assets.textures.get(name) is source for name, source in self._texture_sources.items())
        if not textures_kept:
            self._drop_all()
        else:
            for key in list(self._materials):
                if self._materials[key] is None or assets.models.get(key[0]) is not self._material_models.get(key):
                    self._release_material(key)
            self._pending = []
            self._material_failures = {k: v for k, v in self._material_failures.items() if k.startswith("texture ")}
            self._failed_effects = {}
        for oid in list(self._draws):
            self._drop_object(oid)
        self._place(force=True)
        self.renderer.set_render_state_preset(OBJECT_PRESET, self._preset_states(7))
        self.renderer.set_render_state_preset(OBJECT_TRANSPARENT_PRESET, self._preset_states(15))
        # Cleared only after a complete rebuild, so a pending reset (-4) retries it.
        self._dirty = False

    def _preset_states(self, colour_writes):
        r, g, b = (int(np.clip(c, 0, 1) * 255) for c in self.lighting.fog_colour)
        fog_colour = 0xFF000000 | (r << 16) | (g << 8) | b
        # D3DRS_CULLMODE CW, FOGENABLE, FOGCOLOR, COLORWRITEENABLE.
        return ((22, 2), (28, int(self.lighting.fog_enabled)), (34, fog_colour), (168, colour_writes))

    def _upload(self, budget=BUDGET):
        start = time.perf_counter()
        while self._pending and time.perf_counter() - start < budget:
            key = self._pending.pop(0)
            if key in self._materials:
                continue
            self._materials[key] = self._load_material(key)

    def _load_material(self, key):
        model_key, mesh_index, sub_index, background = key
        model = self._assets.models.get(model_key) if self._assets is not None else None
        if model is None:
            return None
        sub = model.meshes[mesh_index].submeshes[sub_index]
        name = Path(sub.shader.replace("\\", "/")).name
        label = f"{model_key}/{model.meshes[mesh_index].name}"
        if name in self._failed_effects:
            return None
        try:
            data = self._effect_data(sub.shader)
        except Exception as exc:
            self._failed_effects[name] = str(exc)
            self._material_failures[name] = f"Object effect {name} unavailable: {exc}"
            return None
        effect = mesh = None
        try:
            effect = self.renderer.load_effect(data)
            self.renderer.select_engine_technique(effect)
            phase = self._string(effect, "_ALAMO_RENDER_PHASE", "Opaque").upper()
            if phase in SKIPPED_PHASES:
                self.renderer.release_effect(effect)
                return None
            if phase not in OPAQUE_PHASES + (TRANSPARENT_PHASE,):
                phase = "OPAQUE"  # DECOMPILED FUN_1401293c0: unknown names are Opaque
            vertex_type = self._string(effect, "_ALAMO_VERTEX_TYPE", sub.vertex_format)
            vertices, elements = declaration_vertices(sub, vertex_type)
            mesh = self.renderer.set_decl_mesh(vertices, elements, sub.indices)
            self._bind_material(effect, sub)
            self._material_models[key] = model
            return Material(effect, mesh, len(sub.indices) // 3, phase, sub.shader)
        except (AloError, Exception) as exc:
            if effect is not None:
                self.renderer.release_effect(effect)
            if mesh is not None:
                self.renderer.release_mesh(mesh)
            if not _recoverable(exc):
                self._pending.insert(0, key)
                raise
            self._material_failures[label] = f"Object {label} ({name}) not drawn: {exc}"
            return None

    def _string(self, effect, key, default):
        try:
            return self.renderer.effect_string(effect, key) or default
        except UnknownParameterError:
            return default

    def _bind_material(self, effect, sub):
        from .sky import material_values
        for name, kind, value in material_values(sub.params):
            try:
                if kind == "vector":
                    self.renderer.set_vector(effect, name, value)
                else:
                    self.renderer.set_float_array(effect, name, value)
            except UnknownParameterError:
                pass
        for p in sub.params:
            if p.kind == "texture" and p.value:
                try:
                    self.renderer.set_texture(effect, p.name, self._texture(p.value))
                except UnknownParameterError:
                    pass
        try:
            self.renderer.set_texture(effect, "FOW_TEXTURE", self._white_texture())
        except UnknownParameterError:
            pass
        try:
            self.renderer.set_texture(effect, "SKY_CUBE_TEXTURE", self._cube_texture())
            self._cube_users.add(effect)
        except UnknownParameterError:
            pass

    # --- per frame --------------------------------------------------------

    def sync(self, camera, width, height, seconds=0., budget=BUDGET):
        """Upload pending materials within the budget (None: all of them), then
        record the visible draws' parameter blocks when the camera or lighting
        changed."""
        self._refresh_settings()
        if self._dirty:
            self._rebuild()
        self._upload(float("inf") if budget is None else budget)
        self._lists = ([], [], [])
        if not self._visible or not self._draws:
            return
        _, view, projection = camera.matrices(width, height)
        eye = np.asarray(camera.eye, dtype=float)
        frame_key = (view.tobytes(), projection.tobytes(), id(self.lighting),
                     None if self._fow is None else self._fow[0].tobytes() + self._fow[1].tobytes())
        if frame_key != self._frame_key:
            self._frame_key = frame_key
            self.renderer.set_render_state_preset(OBJECT_PRESET, self._preset_states(7))
            self.renderer.set_render_state_preset(OBJECT_TRANSPARENT_PRESET, self._preset_states(15))
        ready = []
        for oid, draws in self._draws.items():
            for index, draw in enumerate(draws):
                material = self._materials.get((*draw.material, draw.background))
                if material is not None:
                    ready.append(((oid, index), draw, material))
        mask = visible([d for _, d, _ in ready], view, projection)
        shown = [entry for entry, keep in zip(ready, mask) if keep]
        self._record([e for e in shown if self._blocks.get(e[0], (None, None))[1] != frame_key],
                     view, projection, eye, frame_key)
        # A material whose block failed was dropped (and reported) by _record.
        shown = [e for e in shown if self._materials.get(self._blocks.get(e[0], (None, None, None))[2]) is e[2]]
        background, opaque, transparent = [], [], []
        for key, draw, material in shown:
            entry = (draw, material, self._blocks[key][0])
            if draw.background:
                background.append(entry)
            elif material.phase == TRANSPARENT_PHASE:
                transparent.append(entry)
            else:
                opaque.append(entry)
        # TerrainMesh-phase effects draw before the Opaque ones (FUN_1401293c0 phase 1).
        opaque.sort(key=lambda e: e[1].phase != "TERRAINMESH")
        order = back_to_front([e[0] for e in transparent], eye)
        transparent = [transparent[i] for i in order]
        background.sort(key=lambda e: e[1].phase == TRANSPARENT_PHASE)
        for effect in {e[1].effect for e in background + opaque + transparent} - self._time_missing:
            try:
                self.renderer.set_float_array(effect, "TIME", np.array((seconds,), dtype=np.float32))
            except UnknownParameterError:
                self._time_missing.add(effect)
        self._lists = tuple([self._draw(e) for e in group] for group in (background, opaque, transparent))
        self._render_cube()

    def _record(self, entries, view, projection, eye, frame_key):
        """Record the parameter blocks of the given (key, draw, material)
        entries: the frame's constants and the per-object ones, computed for
        all of them at once and passed to the device one row per draw."""
        groups = {}
        for entry in entries:
            draw = entry[1]
            groups.setdefault((draw.background, tuple(name for name, _ in draw.overrides)), []).append(entry)
        for (background, names), group in groups.items():
            frame = frame_constants(view, projection, eye, self.lighting, self._fow, background)
            frame_keys = [(k, np.asarray(v).size) for k, v in frame.items()]
            frame_row = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1) for v in frame.values()])
            layout = self.renderer.block_layout(frame_keys + list(DRAW_KEYS) + [(n, 4) for n in names])
            rows = draw_constant_rows([e[1].world for e in group], view, projection, eye, self.lighting)
            overrides = np.array([[v for _, v in e[1].overrides] for e in group], dtype=np.float32).reshape(
                len(group), -1)
            table = np.hstack((np.broadcast_to(frame_row, (len(group), frame_row.size)), rows, overrides))
            table = np.ascontiguousarray(table, dtype=np.float32)
            for (key, draw, material), row in zip(group, table):
                if key in self._blocks:
                    self._delete_block(key)
                material_key = (*draw.material, draw.background)
                if self._materials.get(material_key) is not material:
                    continue        # dropped earlier in this pass
                try:
                    block = self.renderer.record_block_row(material.effect, layout, row)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    # Drop only this material (its other draws too) and report it.
                    self._release_material(material_key)
                    self._materials[material_key] = None
                    label = f"{material_key[0]}/{material_key[1]}.{material_key[2]}"
                    self._material_failures[label] = f"Object {label} ({Path(material.shader).name}) not drawn: {exc}"
                    continue
                self._blocks[key] = (block, frame_key, material_key)
                self._object_blocks.setdefault(key[0], set()).add(key)

    def _draw(self, entry):
        draw, material, block = entry
        preset = OBJECT_TRANSPARENT_PRESET if material.phase == TRANSPARENT_PHASE else OBJECT_PRESET
        return (material.effect, material.mesh, 0, material.primitives, block, preset, -1, -1,
                TOPOLOGY_TRIANGLES, -1)

    def _render_cube(self):
        """THEORY: reflective effects sample the water's sky cube (cleared to
        the water sky colour, then the domes), rendered here when used."""
        if self._cube is None or not self._cube_users:
            return
        colour = (0., 0., 0.)
        if self._sky is not None and self._sky.clear_colour is not None:
            colour = self._sky.clear_colour
        for face in range(6):
            draws = self._sky.cube_draws(face) if self._sky is not None else []
            self.renderer.render_target(self._cube, draws, d3dcolor(colour), face)

    @property
    def pending(self):
        return len(self._pending)

    @property
    def background_draws(self):
        """In_Background objects (space), before the depth-only clear."""
        return list(self._lists[0])

    @property
    def opaque_draws(self):
        return list(self._lists[1])

    @property
    def transparent_draws(self):
        """Transparent-phase objects, farthest first."""
        return list(self._lists[2])

    @property
    def draws(self):
        return self.background_draws + self.opaque_draws + self.transparent_draws

    @property
    def status(self):
        """Failures and deferred families for the status line."""
        skipped = {}
        for reasons in self._skipped.values():
            for key, value in reasons.items():
                skipped[key] = skipped.get(key, 0) + value
        assets = list(self._assets.failures) if self._assets is not None else []
        return assets + list(self._material_failures.values()) + skipped_summary(skipped)
