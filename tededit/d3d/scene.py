"""Phase 1 land terrain shared by the native viewport and offscreen capture.

TerrainScene builds every chunk's passes and draws only the chunks the camera
can see; it does not cull water, overlay or object draws (their scenes own them).
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..gamedata import texture_path
from .prims import track_samples
from .renderer import UnknownParameterError
from .terrain_lighting import cloud_planes, same_lighting, settings_revision, terrain_lighting
from .terrain_passes import (baked_chunk_indices, changed_box, chunk_counts, chunk_geometry, chunk_pass_table,
                             chunk_passes, chunks_touching, editor_normals, present_slots)

if TYPE_CHECKING:
    from ..document import MapDocument
    from ..gamedata import GameData
    from ..model import MapModel
    from .camera import EditorCamera, LookThroughCamera, TopDownCamera
    from .camera import EditorCamera, TopDownCamera
    from .terrain_lighting import LayerLighting, TerrainLighting
    from .terrain_passes import TerrainPass

TERRAIN_EFFECT = "TerrainRenderBump.fx"
TERRAIN_PRESET = 0
# Every cell of a 32x32 chunk, row-major, (a, a+1, b+1), (a, b+1, b): the
# 1922-triangle list of the editor's TerrainRenderBaked draws (pass42).
_r, _c = np.divmod(np.arange(31 * 31), 31)
_a = _r * 32 + _c
WHOLE_CHUNK = np.stack((_a, _a + 1, _a + 33, _a, _a + 33, _a + 32), axis=-1).ravel().astype(np.uint32)
del _r, _c, _a
# A box's eight corners as (min = 0, max = 1) picks per axis x, y, z.
BOX_CORNER_PICKS: np.ndarray = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
# Where a loaded texture is used: a layer slot's colour texture (the slot number), that slot's
# normal map ((slot, "normal")), a named texture ("cloud", "decal_atlas", the overlay textures), or a
# role-and-name pair from another scene (("track", name), ("water", role)).
type TextureKey = int | str | tuple[int, Literal["normal"]] | tuple[str, str]


def terrain_texture_names(model: "MapModel", document: "MapDocument | None" = None) -> dict[TextureKey, str]:
    """The texture file name of every visible layer slot's colour and normal map and of the clouds;
    a hidden slot has no entry, and an unset name is ""."""
    slots = np.unique(model.layers) if model.layers is not None else (0,)
    lighting = terrain_lighting(document, slots, model.layer_names)
    names = {}
    for slot, layer in lighting.layers.items():
        if not layer.hidden:
            names[slot] = layer.colour
            names[slot, "normal"] = layer.normal
    names["cloud"] = lighting.cloud_texture
    return names


def load_texture_bytes(gamedata: "GameData", names: dict[TextureKey, str] | Iterable[str],
                       ) -> tuple[dict[TextureKey, bytes], list[str]]:
    """Resolve original DDS/TGA bytes; D3DX, rather than Python, decodes them.

    An iterable of file names retains the old colour-slot API (keys are their
    positions). A dict resolves each of its TextureKey keys the same way, with the
    same mount precedence; any other mapping counts as an iterable. Returns the
    bytes by the same keys, and one "key: error" line per name that failed.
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


def prepare_terrain(model, document: MapDocument | None) -> None:
    """Fill, off the GUI thread, the caches the first frame of ``model``
    reads: the editor normals of its heights, every chunk's passes for
    the document's hole and hard layers (TerrainScene._rebuild asks for the
    same keys) and every track's spline samples (on the GUI thread they cost
    ~0.45 s of the real map's first frame, mostly waiting for the GIL).
    Nothing is returned; a model without terrain needs nothing."""
    if model is None or model.heights is None or min(model.heights.shape) < 2:
        return
    slots = np.zeros_like(model.heights, dtype=np.uint8) if model.layers is None else model.layers
    lighting = terrain_lighting(document, present_slots(slots), model.layer_names)
    editor_normals(model.heights)
    chunk_pass_table(slots, *TerrainScene._hole_and_hard(lighting), grid_shape=model.heights.shape)
    for track in model.tracks or ():
        try:
            track_samples(track)
        except ValueError:
            pass   # A track that cannot be sampled: PrimScene reports it when it builds the ribbon.


def box_corners(bounds: np.ndarray) -> np.ndarray:
    """(n, 8, 4) homogeneous corners of n boxes given as (n, 2, 3) min and max."""
    corners: np.ndarray = bounds[:, BOX_CORNER_PICKS, [0, 1, 2]]
    return np.concatenate((corners, np.ones((*corners.shape[:2], 1))), axis=-1)


def boxes_in_view(corners: np.ndarray, world_view_projection: np.ndarray) -> np.ndarray:
    """Per box, False only when all eight corners lie outside one clip plane.

    Conservative: a box that straddles two planes but misses the frustum is
    kept, so a dropped box can never have held a visible pixel. Clip space is
    Direct3D's (-w <= x, y <= w, 0 <= z <= w).
    """
    clip: np.ndarray = corners @ world_view_projection
    x, y, z, w = np.moveaxis(clip, -1, 0)
    is_outside_one_plane: np.ndarray = ((x < -w).all(axis=1) | (x > w).all(axis=1)
                                        | (y < -w).all(axis=1) | (y > w).all(axis=1)
                                        | (z < 0).all(axis=1) | (z > w).all(axis=1))
    return ~is_outside_one_plane


def solid_texture(r: int, g: int, b: int, a: int = 255) -> bytes:
    """One-pixel uncompressed top-origin BGRA TGA, decoded by D3DX."""
    return struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 0x28) + bytes((b, g, r, a))


@dataclass
class _Chunk:
    """A chunk's device resources: its mesh, its passes' blend textures,
    inputs, parameter blocks and draws, its whole-chunk triangle list
    (first index, triangle count), and the (2, 3) min and max corner of its
    vertices, which view culling tests."""
    mesh: int
    blends: list
    inputs: list
    whole: tuple
    serial: int
    bounds: np.ndarray
    blocks: list = field(default_factory=list)
    draws: list = field(default_factory=list)


class TerrainScene:
    def __init__(self, renderer, effects) -> None:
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
        # Per built chunk, row-major: its draws and its bounding box corners
        # (n, 8, 4); the draws of the chunks in view, and which those were
        # (None until a camera has culled the current chunks).
        self._chunk_draws: list[list[tuple]] = []
        self._chunk_corners: np.ndarray = np.zeros((0, 8, 4))
        self._visible_draws: list[tuple] = []
        self._visible_chunks: np.ndarray | None = None
        # Per chunk, row-major, and the cloud and per-slot textures they share.
        self._chunks, self._shared, self._per_slot, self._cloud = {}, [], {}, None
        # The heights, slots and normals the chunks were built from; _full
        # marks an input every chunk reads (the document, the textures).
        self._built = None
        self._full = True
        # A new texture set for built chunks: the shared textures and the
        # pass blocks are replaced, the meshes and blend textures kept.
        self._retexture = False
        self._lighting_key = None
        self._serial = 0
        # (cx, cy) -> (mesh, first index of the whole-chunk triangle list,
        # its triangle count), which the water bake and reflections draw
        # (pass42 section 6; hole cells left out, pass49).
        self.chunk_meshes = {}
        # (cx, cy) -> a serial that changes whenever the chunk is rebuilt.
        self.chunk_serials = {}
        # The chunks the last update rebuilt, row-major.
        self.rebuilt_chunks = ()
        # Bumped whenever meshes, textures, blocks or the effect change;
        # effect_generation whenever the effect does (native ids are reused).
        self.generation = 0
        self.effect_generation = 0
        self.lighting = self._environment_lighting = terrain_lighting(None)
        self._fog_off = False
        self.failures = []

    @property
    def draws(self) -> list[tuple]:
        """The passes of the chunks the last sync's camera can see, in
        row-major chunk order; pass_inputs and chunk_meshes stay complete."""
        return list(self._visible_draws)

    @property
    def mesh(self) -> int | None:
        return next(iter(self._meshes), None)

    @property
    def texture(self) -> int | None:
        return next(iter(self._textures), None)

    def set_fog_off(self, off: bool) -> None:
        """View > Wireframe turns fog off for every draw of the frame
        (OBSERVED pass48 §2). The other scenes take this lighting, so the
        switch reaches them without a terrain rebuild."""
        if bool(off) != self._fog_off:
            self._fog_off = bool(off)
            self.lighting = self._frame_lighting(self._environment_lighting)

    def _frame_lighting(self, lighting: TerrainLighting) -> TerrainLighting:
        return replace(lighting, fog_enabled=False) if self._fog_off and lighting.fog_enabled else lighting

    def set_model(self, model) -> None:
        """The next sync rebuilds only the chunks whose heights, normals or
        slots changed: none for an object edit."""
        self._model = model
        self._dirty = True

    def set_document(self, document) -> None:
        if document is not self._document:
            self._full = True
        self._document = document
        self._dirty = True

    def set_texture_bytes(self, textures: dict) -> None:
        textures = dict(textures)
        if textures != self._texture_bytes:
            self._texture_bytes = textures
            self._dirty = self._retexture = True

    def _bind(self, effect: int, method: str, key: str,
              value: int | np.ndarray | tuple[float, float, float, int]) -> None:
        if (effect, key) in self._missing:
            return
        try:
            getattr(self.renderer, method)(effect, key, value)
        except UnknownParameterError:
            # A mod may intentionally omit a parameter the retail effect uses.
            self._missing.add((effect, key))

    def _bind_camera(self, effect: int, camera: EditorCamera | TopDownCamera, width: int, height: int) -> None:
        world, view, projection = camera.matrices(width, height)
        for key, value in (("WORLD", world), ("VIEW", view), ("PROJECTION", projection),
                           ("WORLDVIEW", world @ view), ("VIEWPROJECTION", view @ projection),
                           ("WORLDVIEWPROJECTION", world @ view @ projection)):
            self._bind(effect, "set_matrix", key, value)
        for key in ("EYE_POSITION", "EYE_OBJ_POSITION"):
            self._bind(effect, "set_vector", key, (*camera.eye, 1))

    def _bind_globals(self, effect: int) -> None:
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
    def pass_inputs(self) -> list[tuple[int | LayerLighting | TerrainPass, ...]]:
        return list(self._pass_inputs)

    def chunk_pass_inputs(self, key: tuple[int, int]) -> list[tuple[int | LayerLighting | TerrainPass, ...]]:
        """Chunk ``key``'s (cx, cy) pass inputs, in draw order."""
        chunk = self._chunks.get(key)
        return [] if chunk is None else list(chunk.inputs)

    def _make_blocks(self, effect: int,
                     inputs: list[tuple[int | LayerLighting | TerrainPass, ...]]) -> tuple[list[int], list[tuple]]:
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

    def _chunk_blocks(self, effect: int, chunks) -> list:
        """[(blocks, draws)] per chunk; a failure deletes them all."""
        made = []
        try:
            for chunk in chunks:
                made.append(self._make_blocks(effect, chunk.inputs))
        except Exception:
            for blocks, _ in made:
                for block in blocks:
                    self.renderer.delete_param_block(block)
            raise
        return made

    def reload_effect(self, name: str = TERRAIN_EFFECT) -> None:
        """Load and rebuild every pass block before committing a replacement."""
        candidate = None
        try:
            candidate = self.renderer.load_effect(self.effects.resolve(name).data)
            self._missing = {entry for entry in self._missing if entry[0] != candidate}
            self.renderer.set_technique(candidate, "bump")
            self._bind_globals(candidate)
            made = self._chunk_blocks(candidate, self._chunks.values())
        except Exception:
            if candidate is not None:
                self.renderer.release_effect(candidate)
            if self.effect is not None:
                self._bind_globals(self.effect)
            raise
        old = self.effect
        for block in self._blocks:
            self.renderer.delete_param_block(block)
        for chunk, (blocks, draws) in zip(self._chunks.values(), made):
            chunk.blocks, chunk.draws = blocks, draws
        self.effect = candidate
        self._assemble()
        self.generation += 1
        self.effect_generation += 1
        if old is not None:
            self.renderer.release_effect(old)
            self._missing = {entry for entry in self._missing if entry[0] != old}

    def _release_resources(self, blocks: list | tuple, meshes: list | tuple, textures: list | tuple) -> None:
        for block in blocks:
            self.renderer.delete_param_block(block)
        for mesh in meshes:
            self.renderer.release_mesh(mesh)
        for texture in textures:
            self.renderer.release_texture(texture)

    def _release_chunks(self, chunks) -> None:
        for chunk in chunks:
            self._release_resources(chunk.blocks, [chunk.mesh], chunk.blends)

    def _assemble(self) -> None:
        """The scene's lists from the chunks, in row-major chunk order."""
        self._chunks = dict(sorted(self._chunks.items(), key=lambda item: item[0][::-1]))
        chunks = list(self._chunks.values())
        self._meshes = [chunk.mesh for chunk in chunks]
        self._textures = self._shared + [blend for chunk in chunks for blend in chunk.blends]
        self._blocks = [block for chunk in chunks for block in chunk.blocks]
        self._pass_inputs = [entry for chunk in chunks for entry in chunk.inputs]
        self._draws = [draw for chunk in chunks for draw in chunk.draws]
        self._chunk_draws = [chunk.draws for chunk in chunks]
        bounds: np.ndarray = np.array([chunk.bounds for chunk in chunks], dtype=np.float64).reshape(-1, 2, 3)
        self._chunk_corners = box_corners(bounds)
        # Every pass until the next sync culls the new chunks to its camera.
        self._visible_draws, self._visible_chunks = self._draws, None
        self.chunk_meshes = {key: (chunk.mesh, *chunk.whole) for key, chunk in self._chunks.items()}
        self.chunk_serials = {key: chunk.serial for key, chunk in self._chunks.items()}

    def _slots(self) -> np.ndarray:
        model = self._model
        return np.zeros_like(model.heights, dtype=np.uint8) if model.layers is None else model.layers

    def _current_lighting(self, slots: np.ndarray) -> tuple[TerrainLighting, tuple]:
        """(lighting, key). The current object while the document's settings
        revision, the slots present and the layer names are unchanged (a
        brush stroke), or when a new read equals it: the other scenes take
        this object and skip their own work while it stays."""
        model, document = self._model, self._document
        present = present_slots(slots)
        key = (document, settings_revision(document), present.tobytes(), tuple(model.layer_names))
        old = self._lighting_key
        if (old is not None and old[0] is document and len(old[1]) == len(key[1])
                and all(a is b for a, b in zip(old[1], key[1])) and old[2:] == key[2:]):
            return self._environment_lighting, key
        lighting = terrain_lighting(document, present, model.layer_names)
        if same_lighting(lighting, self._environment_lighting):
            lighting = self._environment_lighting
        return lighting, key

    @staticmethod
    def _hole_and_hard(lighting: TerrainLighting) -> tuple[list, list]:
        return ([s for s, l in lighting.layers.items() if l.hidden],
                [s for s, l in lighting.layers.items() if l.hard])

    def _build_chunks(self, keys: list, heights: np.ndarray, normals: np.ndarray, slots: np.ndarray,
                      lighting: TerrainLighting, per_slot: dict[int, tuple[int, int]], cloud: int,
                      created: tuple[list, list, list],
                      table: dict[tuple[int, int], list[TerrainPass]] | None = None) -> dict:
        """{key: new chunk, or None where every slot is a hole} for the
        chunks ``keys``; the resources are also added to ``created``
        (blocks, meshes, textures). ``table`` holds every chunk's passes
        (chunk_pass_table); without it each chunk's are computed here."""
        hidden, hard = self._hole_and_hard(lighting)
        chunks = {}
        for cx, cy in keys:
            passes = list(chunk_passes(slots, cx, cy, hidden, hard)) if table is None else table[cx, cy]
            if not passes:
                chunks[cx, cy] = None
                continue
            positions, n = chunk_geometry(heights, normals, cx, cy)
            whole = baked_chunk_indices(slots, cx, cy, hidden) if hidden else WHOLE_CHUNK
            indices = np.concatenate([p.indices for p in passes] + [whole])
            mesh = self.renderer.set_mesh(positions, n, np.full(1024, 0xFFFFFFFF, dtype=np.uint32), indices)
            created[1].append(mesh)
            self._serial += 1
            bounds: np.ndarray = np.stack((positions.min(axis=0), positions.max(axis=0)))
            chunk = chunks[cx, cy] = _Chunk(mesh, [], [], (indices.size - whole.size, whole.size // 3),
                                            self._serial, bounds)
            start = 0
            for p in passes:
                blend = self.renderer.create_alpha_texture(p.alpha)
                created[2].append(blend)
                chunk.blends.append(blend)
                colour, normal = per_slot[p.slot]
                chunk.inputs.append((mesh, start, p, lighting.layers[p.slot], colour, normal, blend, cloud))
                start += p.indices.size
        if self.effect is not None:
            built = [chunk for chunk in chunks.values() if chunk is not None]
            for chunk, (blocks, draws) in zip(built, self._chunk_blocks(self.effect, built)):
                chunk.blocks, chunk.draws = blocks, draws
                created[0].extend(blocks)
        return chunks

    def _shared_textures(self, lighting: TerrainLighting, slots: np.ndarray, created: tuple[list, list, list],
                         failures: list) -> tuple[int, dict[int, tuple], list[int]]:
        """(cloud, {slot: (colour, normal)}, [every texture loaded]) for the
        slots present; the resources are also added to ``created[2]``."""
        def texture(key: int | str | tuple[int, str], fallback: bytes) -> int:
            data = self._texture_bytes.get(key)
            if data is None and isinstance(key, int):
                failures.append(f"Missing colour texture for slot {key}: {lighting.layers[key].colour}; using grey")
            resource = self.renderer.load_texture(data if data is not None else fallback)
            created[2].append(resource)
            return resource
        cloud = texture("cloud", solid_texture(255, 255, 255))
        hidden = {s for s, l in lighting.layers.items() if l.hidden}
        per_slot = {}
        # Every slot present has a pass in each chunk holding it, unless a hole.
        for slot in sorted(int(s) for s in present_slots(slots) if int(s) not in hidden):
            per_slot[slot] = (texture(slot, solid_texture(128, 128, 128)),
                              texture((slot, "normal"), solid_texture(128, 128, 255)))
        return cloud, per_slot, list(created[2])

    def _rebuild(self, lighting: TerrainLighting, key: tuple) -> None:
        """Rebuild every chunk and the textures they share."""
        model = self._model
        slots = self._slots()
        normals = editor_normals(model.heights)
        table = chunk_pass_table(slots, *self._hole_and_hard(lighting), grid_shape=model.heights.shape)
        created, failures = ([], [], []), []
        try:
            cloud, per_slot, shared = self._shared_textures(lighting, slots, created, failures)
            ny, nx = chunk_counts(model.heights.shape)
            keys = [(cx, cy) for cy in range(ny) for cx in range(nx)]
            chunks = self._build_chunks(keys, model.heights, normals, slots, lighting, per_slot, cloud, created,
                                        table)
        except Exception:
            self._release_resources(*created)
            raise
        self._release_chunks(self._chunks.values())
        self._release_resources((), (), self._shared)
        self._chunks = {k: chunk for k, chunk in chunks.items() if chunk is not None}
        self._shared, self._per_slot, self._cloud = shared, per_slot, cloud
        self.failures = failures
        self._commit(lighting, key, slots, normals, keys)
        self._full = self._retexture = False

    def _reload_textures(self, lighting: TerrainLighting, slots: np.ndarray) -> None:
        """A new texture set for the built chunks (the delivery after the
        first frame): load the shared textures again and record every pass
        block again; the meshes, passes and blend textures stay. The chunk
        serials change, so the water bake draws the new textures."""
        chunks = list(self._chunks.values())
        kept = [chunk.inputs for chunk in chunks]
        created, failures = ([], [], []), []
        try:
            cloud, per_slot, shared = self._shared_textures(lighting, slots, created, failures)
            for chunk in chunks:
                chunk.inputs = [(mesh, start, terrain_pass, layer, *per_slot[terrain_pass.slot], blend, cloud)
                                for mesh, start, terrain_pass, layer, _, _, blend, _ in chunk.inputs]
            made = self._chunk_blocks(self.effect, chunks) if self.effect is not None else None
        except Exception:
            for chunk, inputs in zip(chunks, kept):
                chunk.inputs = inputs
            self._release_resources(*created)
            raise
        for chunk in chunks:
            if made is not None:
                blocks, draws = made.pop(0)
                self._release_resources(chunk.blocks, (), ())   # the device: blocks go before their textures
                chunk.blocks, chunk.draws = blocks, draws
            self._serial += 1
            chunk.serial = self._serial
        self._release_resources((), (), self._shared)
        self._shared, self._per_slot, self._cloud = shared, per_slot, cloud
        self.failures = failures
        self._assemble()
        self.generation += 1
        self._retexture = False

    def _rebuild_changed(self, lighting: TerrainLighting, key: tuple) -> None:
        """Rebuild only the chunks whose heights, normals or slots changed."""
        heights, slots = self._model.heights, self._slots()
        built_heights, built_slots, built_normals = self._built
        changed = slots != built_slots
        box = changed_box(heights != built_heights)
        normals = built_normals
        if box is not None:
            normals = editor_normals(heights)
            rows, cols = heights.shape
            # A normal reads its 3x3 neighbourhood: it changes within a vertex of a height.
            window = (slice(max(box[0] - 1, 0), min(box[1] + 1, rows - 1) + 1),
                      slice(max(box[2] - 1, 0), min(box[3] + 1, cols - 1) + 1))
            changed[window] |= ((heights[window] != built_heights[window])
                                | (normals[window] != built_normals[window]).any(axis=-1))
        keys = chunks_touching(changed)
        created = ([], [], [])
        try:
            chunks = self._build_chunks(keys, heights, normals, slots, lighting, self._per_slot, self._cloud,
                                        created)
        except Exception:
            self._release_resources(*created)
            raise
        self._release_chunks([self._chunks.pop(k) for k in keys if k in self._chunks])
        self._chunks.update((k, chunk) for k, chunk in chunks.items() if chunk is not None)
        self._commit(lighting, key, slots, normals, keys)

    def _commit(self, lighting: TerrainLighting, key: tuple, slots: np.ndarray, normals: np.ndarray,
                keys: list) -> None:
        if keys:
            self._assemble()
            self.generation += 1
        self.rebuilt_chunks = tuple(keys)
        # Copies: a caller may change its arrays in place before the next set_model.
        self._built = (np.array(self._model.heights, copy=True), np.array(slots, copy=True), normals)
        if lighting is not self._environment_lighting:
            self._environment_lighting, self.lighting = lighting, self._frame_lighting(lighting)
        self._lighting_key = key
        # Cleared only after a complete rebuild, so a pending reset (-4) retries it.
        self._dirty = False

    def clear(self) -> None:
        self._release_all()
        if self.effect is not None:
            self.renderer.release_effect(self.effect)
            self.effect = None

    def _release_all(self) -> None:
        self._release_chunks(self._chunks.values())
        self._release_resources((), (), self._shared)
        self._chunks, self._shared, self._per_slot, self._cloud = {}, [], {}, None
        self._built, self._full, self.rebuilt_chunks = None, True, ()
        self._assemble()

    def _cull_to_view(self, camera: "EditorCamera | LookThroughCamera | TopDownCamera", width: float,
                      height: float) -> None:
        """Keep the draws of the chunks ``camera`` can see. The list is rebuilt
        only when that set changes, so the frame's DrawListCache keeps hitting
        while the camera moves within it."""
        world, view, projection = camera.matrices(width, height)
        world_view_projection: np.ndarray = np.asarray(world, dtype=np.float64) @ view @ projection
        visible: np.ndarray = boxes_in_view(self._chunk_corners, world_view_projection)
        if self._visible_chunks is not None and np.array_equal(visible, self._visible_chunks):
            return
        self._visible_chunks = visible
        self._visible_draws = [draw for chunk_draws, is_visible in zip(self._chunk_draws, visible) if is_visible
                               for draw in chunk_draws]

    def sync(self, camera: EditorCamera | TopDownCamera, width: int, height: int, seconds: float = 0.) -> None:
        """``seconds`` is the scene clock since the map opened (cloud scroll)."""
        self._camera_args, self._seconds = (camera, width, height), float(seconds)
        if self._model is None or self._model.heights is None or min(self._model.heights.shape) < 2:
            if self._dirty:
                self._release_all()
                self.generation += 1
                self._dirty = False
            return
        if self._dirty:
            slots = self._slots()
            lighting, key = self._current_lighting(slots)
            if (self._full or self._built is None or lighting is not self._environment_lighting
                    or self._built[0].shape != self._model.heights.shape or self._built[1].shape != slots.shape):
                self._rebuild(lighting, key)
            else:
                if self._retexture:
                    self._reload_textures(lighting, slots)
                self._rebuild_changed(lighting, key)
        if not self._pass_inputs:
            return
        if self.effect is None:
            self.reload_effect()
        self._bind_globals(self.effect)
        self._cull_to_view(camera, width, height)
        r, g, b = (int(np.clip(c, 0, 1)*255) for c in self.lighting.fog_colour)
        fog_colour = 0xFF000000 | (r << 16) | (g << 8) | b
        # D3DRS_*: alpha blend SRCALPHA/INVSRCALPHA, CW, env fog, RGB only.
        self.renderer.set_render_state_preset(TERRAIN_PRESET,
            ((27, 1), (19, 5), (20, 6), (22, 2), (28, int(self.lighting.fog_enabled)),
             (34, fog_colour), (168, 7)))
