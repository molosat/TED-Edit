"""Phase 1 land terrain shared by the native viewport and offscreen capture."""

import struct
from dataclasses import replace

import numpy as np

from ..gamedata import texture_path
from .renderer import UnknownParameterError
from .terrain_lighting import cloud_planes, terrain_lighting
from .terrain_passes import baked_chunk_indices, chunk_geometry, editor_normals, terrain_passes

TERRAIN_EFFECT = "TerrainRenderBump.fx"
TERRAIN_PRESET = 0
# Every cell of a 32x32 chunk, row-major, (a, a+1, b+1), (a, b+1, b): the
# 1922-triangle list of the editor's TerrainRenderBaked draws (pass42).
_r, _c = np.divmod(np.arange(31 * 31), 31)
_a = _r * 32 + _c
WHOLE_CHUNK = np.stack((_a, _a + 1, _a + 33, _a, _a + 33, _a + 32), axis=-1).ravel().astype(np.uint32)
del _r, _c, _a


def terrain_texture_names(model, document=None):
    slots = np.unique(model.layers) if model.layers is not None else (0,)
    lighting = terrain_lighting(document, slots, model.layer_names)
    names = {}
    for slot, layer in lighting.layers.items():
        if not layer.hidden:
            names[slot] = layer.colour
            names[slot, "normal"] = layer.normal
    names["cloud"] = lighting.cloud_texture
    return names


def load_texture_bytes(gamedata, names):
    """Resolve original DDS/TGA bytes; D3DX, rather than Python, decodes them.

    An iterable retains the old colour-slot API. A mapping also resolves
    (slot, "normal") and "cloud", with the same mount precedence.
    """
    textures, failures = {}, []
    entries = names.items() if isinstance(names, dict) else enumerate(names)
    for slot, name in entries:
        if not name:
            continue
        try:
            path = texture_path(gamedata, name)
            if path is None:
                raise FileNotFoundError(name)
            textures[slot] = gamedata.read(path)
        except Exception as exc:
            failures.append(f"{slot}: {exc}")
    return textures, failures


def solid_texture(r, g, b, a=255):
    """One-pixel uncompressed top-origin BGRA TGA, decoded by D3DX."""
    return struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 0x28) + bytes((b, g, r, a))


class TerrainScene:
    def __init__(self, renderer, effects):
        self.renderer, self.effects = renderer, effects
        self.effect = None
        self._model = self._document = None
        self._texture_bytes = {}
        self._dirty = True
        self._camera_args = None
        self._seconds = 0.
        self._missing = set()
        self._meshes, self._textures, self._blocks, self._draws = [], [], [], []
        self._pass_inputs = []
        # (cx, cy) -> (mesh, first index of the whole-chunk triangle list,
        # its triangle count), which the water bake and reflections draw
        # (pass42 section 6; hole cells left out, pass49).
        self.chunk_meshes = {}
        # Bumped whenever meshes, textures, blocks or the effect change.
        self.generation = 0
        self.lighting = self._environment_lighting = terrain_lighting(None)
        self._fog_off = False
        self.failures = []

    @property
    def draws(self):
        return list(self._draws)

    @property
    def mesh(self):
        return next(iter(self._meshes), None)

    @property
    def texture(self):
        return next(iter(self._textures), None)

    def set_fog_off(self, off):
        """View > Wireframe turns fog off for every draw of the frame
        (OBSERVED pass48 §2). The other scenes take this lighting, so the
        switch reaches them without a terrain rebuild."""
        if bool(off) != self._fog_off:
            self._fog_off = bool(off)
            self.lighting = self._frame_lighting(self._environment_lighting)

    def _frame_lighting(self, lighting):
        return replace(lighting, fog_enabled=False) if self._fog_off and lighting.fog_enabled else lighting

    def set_model(self, model):
        self._model = model
        self._dirty = True

    def set_document(self, document):
        self._document = document
        self._dirty = True

    def set_texture_bytes(self, textures):
        textures = dict(textures)
        if textures != self._texture_bytes:
            self._texture_bytes = textures
            self._dirty = True

    def _bind(self, effect, method, key, value):
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            # A mod may intentionally omit a parameter the retail effect uses.
            self._missing.add((effect, key))

    def _bind_camera(self, effect, camera, width, height):
        world, view, projection = camera.matrices(width, height)
        for key, value in (("WORLD", world), ("VIEW", view), ("PROJECTION", projection),
                           ("WORLDVIEW", world @ view), ("VIEWPROJECTION", view @ projection),
                           ("WORLDVIEWPROJECTION", world @ view @ projection)):
            self._bind(effect, "set_matrix", key, value)
        for key in ("EYE_POSITION", "EYE_OBJ_POSITION"):
            self._bind(effect, "set_vector", key, (*camera.eye, 1))

    def _bind_globals(self, effect):
        for key, value in self.lighting.constants.items():
            method = ("set_matrix_array" if value.ndim == 3 else
                      "set_float_array" if len(value) == 2 else "set_vector")
            self._bind(effect, method, key, value)
        # The cloud layer scrolls with the scene clock (pass49).
        for key, value in zip(("m_cloudTexU", "m_cloudTexV"), cloud_planes(self.lighting, self._seconds)):
            self._bind(effect, "set_vector", key, value)
        if self._camera_args is not None:
            self._bind_camera(effect, *self._camera_args)

    @property
    def pass_inputs(self):
        return list(self._pass_inputs)

    def _make_blocks(self, effect, inputs):
        blocks, draws = [], []
        try:
            for mesh, start, terrain_pass, layer, colour, normal, blend, cloud in inputs:
                self.renderer.begin_param_block(effect)
                try:
                    for key, value in (("diffuseTexU", layer.diffuseTexU), ("diffuseTexV", layer.diffuseTexV),
                                       ("materialDiffuse", layer.materialDiffuse), ("materialSpecular", layer.materialSpecular)):
                        self._bind(effect, "set_vector", key, value)
                    for key, value in (("blendTexScale", terrain_pass.blendTexScale),
                                       ("blendTexOffset", terrain_pass.blendTexOffset)):
                        self._bind(effect, "set_float_array", key, value[:2])
                    for key, value in (("diffuseTexture", colour), ("normalTexture", normal),
                                       ("blendTexture", blend), ("m_cloudTexture", cloud)):
                        self._bind(effect, "set_texture", key, value)
                except Exception:
                    # End even failed recordings so a later reload can start again.
                    block = self.renderer.end_param_block(effect)
                    self.renderer.delete_param_block(block)
                    raise
                block = self.renderer.end_param_block(effect)
                blocks.append(block)
                draws.append((effect, mesh, start, terrain_pass.primitive_count, block, TERRAIN_PRESET))
        except Exception:
            for block in blocks:
                self.renderer.delete_param_block(block)
            raise
        return blocks, draws

    def reload_effect(self, name=TERRAIN_EFFECT):
        """Load and rebuild every pass block before committing a replacement."""
        candidate = None
        blocks = []
        try:
            candidate = self.renderer.load_effect(self.effects.resolve(name).data)
            self._missing = {entry for entry in self._missing if entry[0] != candidate}
            self.renderer.set_technique(candidate, "bump")
            self._bind_globals(candidate)
            blocks, draws = self._make_blocks(candidate, self._pass_inputs)
        except Exception:
            for block in blocks:
                self.renderer.delete_param_block(block)
            if candidate is not None:
                self.renderer.release_effect(candidate)
            if self.effect is not None:
                self._bind_globals(self.effect)
            raise
        old = self.effect
        for block in self._blocks:
            self.renderer.delete_param_block(block)
        self.effect, self._blocks, self._draws = candidate, blocks, draws
        self.generation += 1
        if old is not None:
            self.renderer.release_effect(old)
            self._missing = {entry for entry in self._missing if entry[0] != old}

    def _release_resources(self, blocks, meshes, textures):
        for block in blocks:
            self.renderer.delete_param_block(block)
        for mesh in meshes:
            self.renderer.release_mesh(mesh)
        for texture in textures:
            self.renderer.release_texture(texture)

    def _rebuild(self):
        meshes, textures, blocks, inputs, failures = [], [], [], [], []
        model = self._model
        slots = (np.zeros_like(model.heights, dtype=np.uint8) if model.layers is None else model.layers)
        lighting = terrain_lighting(self._document, np.unique(slots), model.layer_names)
        normals = editor_normals(model.heights)
        hidden = [s for s, l in lighting.layers.items() if l.hidden]
        passes = list(terrain_passes(slots, hidden, (s for s, l in lighting.layers.items() if l.hard)))
        try:
            def texture(key, fallback):
                data = self._texture_bytes.get(key)
                if data is None and isinstance(key, int):
                    failures.append(f"Missing colour texture for slot {key}: {lighting.layers[key].colour}; using grey")
                resource = self.renderer.load_texture(data if data is not None else fallback)
                textures.append(resource)
                return resource
            cloud = texture("cloud", solid_texture(255, 255, 255))
            per_slot = {}
            for slot in sorted({p.slot for p in passes}):
                per_slot[slot] = (texture(slot, solid_texture(128, 128, 128)),
                                  texture((slot, "normal"), solid_texture(128, 128, 255)))
            chunks = {}
            for p in passes:
                chunks.setdefault((p.cx, p.cy), []).append(p)
            chunk_meshes = {}
            for (cx, cy), chunk_passes in chunks.items():
                positions, n = chunk_geometry(model.heights, normals, cx, cy)
                whole = baked_chunk_indices(slots, cx, cy, hidden) if hidden else WHOLE_CHUNK
                indices = np.concatenate([p.indices for p in chunk_passes] + [whole])
                mesh = self.renderer.set_mesh(positions, n, np.full(1024, 0xFFFFFFFF, dtype=np.uint32), indices)
                meshes.append(mesh)
                chunk_meshes[cx, cy] = (mesh, indices.size - whole.size, whole.size // 3)
                start = 0
                for p in chunk_passes:
                    blend = self.renderer.create_alpha_texture(p.alpha)
                    textures.append(blend)
                    colour, normal = per_slot[p.slot]
                    inputs.append((mesh, start, p, lighting.layers[p.slot], colour, normal, blend, cloud))
                    start += p.indices.size
            if self.effect is not None:
                blocks, draws = self._make_blocks(self.effect, inputs)
            else:
                draws = []
        except Exception:
            self._release_resources(blocks, meshes, textures)
            raise
        self._release_resources(self._blocks, self._meshes, self._textures)
        self._meshes, self._textures, self._blocks = meshes, textures, blocks
        self._pass_inputs, self._draws, self.failures = inputs, draws, failures
        self._environment_lighting, self.lighting = lighting, self._frame_lighting(lighting)
        self.chunk_meshes = chunk_meshes
        self.generation += 1
        self._dirty = False

    def sync(self, camera, width, height, seconds=0.):
        """``seconds`` is the scene clock since the map opened (cloud scroll)."""
        self._camera_args, self._seconds = (camera, width, height), float(seconds)
        if self._model is None or self._model.heights is None or min(self._model.heights.shape) < 2:
            if self._dirty:
                self._release_resources(self._blocks, self._meshes, self._textures)
                self._blocks, self._meshes, self._textures, self._pass_inputs, self._draws = [], [], [], [], []
                self.chunk_meshes = {}
                self.generation += 1
                self._dirty = False
            return
        if self._dirty:
            self._rebuild()
        if not self._pass_inputs:
            return
        if self.effect is None:
            self.reload_effect()
        self._bind_globals(self.effect)
        r, g, b = (int(np.clip(c, 0, 1)*255) for c in self.lighting.fog_colour)
        fog_colour = 0xFF000000 | (r << 16) | (g << 8) | b
        # D3DRS_*: alpha blend SRCALPHA/INVSRCALPHA, CW, env fog, RGB only.
        self.renderer.set_render_state_preset(TERRAIN_PRESET,
            ((27, 1), (19, 5), (20, 6), (22, 2), (28, int(self.lighting.fog_enabled)),
             (34, fog_colour), (168, 7)))
