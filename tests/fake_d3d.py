"""A device model standing in for tedrender.dll: the state every draw sees.

RecordingRenderer answers the whole Renderer API the scenes use, keeps the
device state the DLL keeps (each effect's parameters, parameter blocks,
presets, stored transforms, the fixed-function inputs, meshes, textures and
render targets) and, for every draw of render, render_target and capture,
records the state that draw resolves to: the effect's parameters with the
draw's block applied, textures by content rather than id, presets with their
stored transforms, the mesh by content. Two runs whose ``stream`` lists are
equal issue frames the device cannot tell apart, whatever calls they skipped.

Ids are allocated as the DLL does (the lowest free slot), so a scene that
keeps a stale id after a release records a different stream.
"""

import hashlib

import numpy as np

from tededit.d3d.quality import GraphicsQuality, SHADER_LEVEL_MAX, WATER_LOD_HIGH, WATER_LOD_LOW, WATER_LOD_MEDIUM

from tededit.d3d.renderer import (D3DLIGHT9_SIZE, D3DMATERIAL9_SIZE, D3DTS_PROJECTION, D3DTS_VIEW, D3DTS_WORLD,
                                  FRAME_TEXTURE, STATE_TRANSFORM, TOPOLOGY_CLEAR_COLOUR, TOPOLOGY_CLEAR_DEPTH, TOPOLOGY_COPY_FRAME,
                                  TOPOLOGY_COPY_TARGET, TOPOLOGY_SET_TARGET, BlockLayout, Renderer,
                                  QualityLevels, RendererError, UnknownParameterError, _floats)

_OPS = (TOPOLOGY_CLEAR_DEPTH, TOPOLOGY_COPY_FRAME, TOPOLOGY_COPY_TARGET, TOPOLOGY_CLEAR_COLOUR, TOPOLOGY_SET_TARGET)


def digest(*parts):
    h = hashlib.blake2b(digest_size=12)
    for part in parts:
        if isinstance(part, np.ndarray):
            part = np.ascontiguousarray(part).tobytes()
        elif not isinstance(part, (bytes, bytearray)):
            part = repr(part).encode("utf-8")
        h.update(part)
        h.update(b"\0")
    return h.digest()


def _no_strings(data, key):
    raise UnknownParameterError(f"Unknown effect parameter: {key}", -2)


class _Layout(BlockLayout):
    def __init__(self, names, sizes):
        super().__init__(names, len(names), list(sizes), int(sum(sizes)))


class RecordingRenderer:
    """``strings(effect_data, key)`` answers effect_string (raise
    UnknownParameterError for an undeclared string); ``known(effect_data,
    key)`` says whether an effect declares a parameter (default: all);
    ``fixed_function(effect_data)`` answers effect_fixed_function. With
    ``record`` False only the counters are kept (benchmarks)."""

    def __init__(self, hwnd=0, width=1, height=1, *, strings=None, known=None, fixed_function=None, record=True,
                 keep_detail=True):
        self.width, self.height = int(width), int(height)
        self.graphics_quality = GraphicsQuality()
        self.strings = strings or _no_strings
        self.known = known or (lambda data, key: True)
        self.fixed_function = fixed_function or (lambda data: False)
        self.record, self.keep_detail = bool(record), bool(keep_detail)
        self._effects, self._blocks, self._meshes, self._textures = [], [], [], []
        self.presets, self.transforms = {}, {}      # one table, as the DLL's presets[]
        self._fixed = None         # (world, view, projection, lights, materials) bytes once set
        self._block_recording = None
        self._reset_generation = 0
        self._frame_copy = ("no frame copy",)
        self.closed = False
        self.stream = []           # ("frame" | "target" | "capture", ..., (draw records))
        self.detail = {}           # params digest -> the resolved parameters (keep_detail)
        self.counts = {}           # method -> calls
        self.frames = 0

    # --- bookkeeping ------------------------------------------------------

    def _count(self, name):
        self.counts[name] = self.counts.get(name, 0) + 1

    @staticmethod
    def _store(slots, value):
        for i, slot in enumerate(slots):
            if slot is None:
                slots[i] = value
                return i
        slots.append(value)
        return len(slots) - 1

    @staticmethod
    def _get(slots, index, what):
        index = int(index)
        if not 0 <= index < len(slots) or slots[index] is None:
            raise RendererError(f"Invalid {what} id {index}", -3)
        return slots[index]

    def _effect(self, effect):
        return self._get(self._effects, effect, "effect")

    def _texture(self, texture):
        return self._get(self._textures, texture, "texture")

    # --- lifecycle --------------------------------------------------------

    def resize(self, width, height):
        self._count("resize")
        self.width, self.height = int(width), int(height)
        return True

    def close(self):
        self.closed = True

    destroy = close

    def last_error(self):
        return ""

    def reset_device(self):
        """A device reset: targets lose their contents; effect values stay."""
        self._reset_generation += 1
        for texture in self._textures:
            if texture is not None and texture.get("target") is not None:
                texture["content"] = ("lost", self._reset_generation)

    @property
    def reset_generation(self):
        return self._reset_generation

    def reset_count(self):
        return self._reset_generation

    @property
    def view_size(self):
        return self.width, self.height

    back_buffer_size = view_size
    back_buffer_alpha = True
    adapter_vendor = 0x10DE

    # The native loader requires quality exports; recording views use the same API.
    def quality_levels(self) -> QualityLevels:
        quality: GraphicsQuality = self.graphics_quality
        shader: int = min(quality.requested_shader, quality.shader_limit)
        water_limit: int = WATER_LOD_HIGH if shader == SHADER_LEVEL_MAX else (
            WATER_LOD_MEDIUM if shader > WATER_LOD_LOW else WATER_LOD_LOW)
        return QualityLevels(quality.requested_shader, quality.requested_water,
                             shader, min(quality.requested_water, water_limit))

    def set_graphics_quality(self, quality: GraphicsQuality) -> tuple[int, int]:
        self.graphics_quality = quality
        levels: QualityLevels = self.quality_levels()
        return levels.current_shader, levels.current_water

    # --- effects ------------------------------------------------------------

    def load_effect(self, data):
        self._count("load_effect")
        data = bytes(data)
        if not data:
            raise RendererError("Empty effect binary", -3)
        return self._store(self._effects, {"data": data, "digest": digest(data), "params": {},
                                           "technique": "", "pass": -1})

    def release_effect(self, effect):
        self._count("release_effect")
        self._effect(effect)
        for i, block in enumerate(self._blocks):
            if block is not None and block[0] == int(effect):
                self._blocks[i] = None
        self._effects[int(effect)] = None

    def effect_technique(self, effect):
        return self._effect(effect)["technique"]

    def set_technique(self, effect, name):
        self._count("set_technique")
        self._effect(effect)["technique"] = str(name)

    def select_engine_technique(self, effect, max_lod=3):
        self._effect(effect)["technique"] = "engine"

    def set_effect_pass(self, effect, pass_index=-1):
        self._effect(effect)["pass"] = int(pass_index)

    def effect_string(self, effect, key):
        return self.strings(self._effect(effect)["data"], key)

    def effect_fixed_function(self, effect):
        return bool(self.fixed_function(self._effect(effect)["data"]))

    # --- parameters ----------------------------------------------------------

    def _set(self, effect, key, kind, value):
        entry = self._effect(effect)
        if not self.known(entry["data"], key):
            raise UnknownParameterError(f"Unknown effect parameter: {key}", -2)
        entry["params"][key] = (kind, value)
        if self._block_recording is not None and self._block_recording[0] == int(effect):
            self._block_recording[1][key] = (kind, value)

    def set_matrix(self, effect, key, matrix):
        self._count("set_matrix")
        self._set(effect, key, "matrix", _floats(matrix, (4, 4)).tobytes())

    def set_matrix_array(self, effect, key, matrices):
        self._count("set_matrix_array")
        array = _floats(matrices)
        if array.ndim != 3 or array.shape[1:] != (4, 4) or not len(array):
            raise ValueError("Expected nonempty (n, 4, 4) matrices")
        self._set(effect, key, "matrices", array.tobytes())

    def set_vector(self, effect, key, vector):
        self._count("set_vector")
        self._set(effect, key, "vector", _floats(vector, (4,)).tobytes())

    def set_float_array(self, effect, key, values):
        self._count("set_float_array")
        array = _floats(values)
        if array.ndim != 1 or not array.size:
            raise ValueError("Expected a nonempty float vector")
        self._set(effect, key, "floats", array.tobytes())

    def set_texture(self, effect, key, texture):
        self._count("set_texture")
        self._texture(texture)
        self._set(effect, key, "texture", int(texture))

    @staticmethod
    def _kind(size):
        return "matrix" if size == 16 else "matrices" if size % 16 == 0 else "vector" if size == 4 else "floats"

    def block_layout(self, keys):
        names, sizes = [], []
        for key, size in keys:
            if not 1 <= int(size) <= 1024:
                raise ValueError("Block values hold 1..1024 floats")
            Renderer._key(key)
            names.append(key)
            sizes.append(int(size))
        if not names or len(names) > 256:
            raise ValueError("Expected 1..256 block values")
        return _Layout(names, sizes)

    def _row_values(self, data, layout, row):
        row = _floats(row).reshape(-1)
        if row.shape != (layout.total,):
            raise ValueError(f"Expected {layout.total} floats, got {row.shape}")
        values, at = {}, 0
        for key, size in zip(layout.keys, layout.sizes):
            if self.known(data, key):
                values[key] = (self._kind(size), row[at:at + size].tobytes())
            at += size
        return values

    def set_values(self, effect, layout, row):
        self._count("set_values")
        entry = self._effect(effect)
        entry["params"].update(self._row_values(entry["data"], layout, row))

    def begin_param_block(self, effect):
        self._count("begin_param_block")
        if self._block_recording is not None:
            raise RendererError("Already recording", -3)
        self._effect(effect)
        self._block_recording = (int(effect), {})

    def end_param_block(self, effect):
        if self._block_recording is None or self._block_recording[0] != int(effect):
            raise RendererError("Not recording this effect", -3)
        recording, self._block_recording = self._block_recording, None
        return self._store(self._blocks, recording)

    def record_block(self, effect, values):
        values = [(key, _floats(value).reshape(-1)) for key, value in values]
        layout = self.block_layout([(key, value.size) for key, value in values])
        return self.record_block_row(effect, layout, np.concatenate([value for _, value in values]))

    def record_block_row(self, effect, layout, row):
        self._count("record_block_row")
        entry = self._effect(effect)
        values = self._row_values(entry["data"], layout, row)
        entry["params"].update(values)
        return self._store(self._blocks, (int(effect), values))

    def record_block_rows(self, effects, layout, table, ids=None):
        self._count("record_block_rows")
        effects = np.ascontiguousarray(effects, dtype=np.int32).reshape(-1)
        table = _floats(table)
        rows = len(effects)
        if table.shape != (rows, layout.total):
            raise ValueError(f"Expected {rows} x {layout.total} block floats, got {table.shape}")
        ids = (np.full(rows, -1, dtype=np.int32) if ids is None
               else np.array(ids, dtype=np.int32).reshape(-1).copy())
        if ids.shape != (rows,):
            raise ValueError("Expected one block id per row")
        previous = None
        for i in range(rows):
            effect = int(effects[i])
            entry = self._effect(effect)
            values = self._row_values(entry["data"], layout, table[i])
            if previous != effect:
                entry["params"].update(values)   # the run's first row is set on the effect
                previous = effect
            if ids[i] >= 0:
                block = self._get(self._blocks, ids[i], "block")
                if block[0] != effect:
                    raise RendererError("A block of another effect", -3)
                self._blocks[int(ids[i])] = (effect, values)
            else:
                ids[i] = self._store(self._blocks, (effect, values))
        return ids, rows, None

    def delete_param_block(self, block):
        self._count("delete_param_block")
        self._get(self._blocks, block, "block")
        self._blocks[int(block)] = None

    # --- presets, transforms, fixed function ----------------------------------

    def set_render_state_preset(self, preset, pairs):
        self._count("set_render_state_preset")
        self.presets[int(preset)] = ("render", tuple((int(a), int(b)) for a, b in pairs))

    def set_state_preset(self, preset, quads):
        self._count("set_state_preset")
        self.presets[int(preset)] = ("state", tuple(tuple(int(v) for v in q) for q in quads))

    def set_texture_transform(self, transform, matrix):
        self._count("set_texture_transform")
        self.transforms[int(transform)] = _floats(matrix, (4, 4)).tobytes()

    def set_fixed_function(self, world, view, projection, lights, materials):
        self._count("set_fixed_function")
        matrices = [_floats(m, (4, 4)) for m in (world, view, projection)]
        lights = list(lights)
        materials = [materials] if isinstance(materials, (bytes, bytearray)) else list(materials)
        if len(lights) > 8 or any(len(light) != D3DLIGHT9_SIZE for light in lights):
            raise ValueError("Expected up to eight 104-byte D3DLIGHT9 records")
        if not 1 <= len(materials) <= 16 or any(len(m) != D3DMATERIAL9_SIZE for m in materials):
            raise ValueError("Expected one to sixteen 68-byte D3DMATERIAL9 records")
        self._fixed = (*(m.tobytes() for m in matrices), b"".join(map(bytes, lights)), b"".join(map(bytes, materials)))

    def _fixed_state(self, effect, preset):
        """The fixed-function inputs a draw of ``effect`` reads: none for a
        shader effect; for a fixed-function one the lights, the materials and
        the transforms its preset does not set (STATE_TRANSFORM entries
        replace D3DTS_WORLD, D3DTS_VIEW or D3DTS_PROJECTION for the draw)."""
        if not self.fixed_function(effect["data"]):
            return None
        if self._fixed is None:
            return "no fixed function"
        world, view, projection, lights, materials = self._fixed
        overridden = {row[2] for row in (preset[1] if preset is not None and preset[0] == "state" else ())
                      if row[0] == STATE_TRANSFORM}
        return (None if D3DTS_WORLD in overridden else world, None if D3DTS_VIEW in overridden else view,
                None if D3DTS_PROJECTION in overridden else projection, lights, materials)

    # --- meshes and textures ---------------------------------------------------

    def set_mesh(self, positions, normals, colors, indices):
        self._count("set_mesh")
        return self._store(self._meshes, digest("mesh", np.asarray(positions, dtype=np.float32),
                                                np.asarray(normals, dtype=np.float32),
                                                np.asarray(colors, dtype=np.uint32), np.asarray(indices)))

    def set_prim_mesh(self, vertices, fvf, indices=None):
        self._count("set_prim_mesh")
        vertices = np.ascontiguousarray(vertices)
        if vertices.ndim != 1 or not len(vertices) or vertices.dtype.names is None:
            raise ValueError("Prim vertices must be a nonempty structured array")
        return self._store(self._meshes, digest("prim", str(vertices.dtype), vertices.view(np.uint8), int(fvf),
                                                b"" if indices is None else np.asarray(indices)))

    def set_decl_mesh(self, vertices, elements, indices):
        self._count("set_decl_mesh")
        vertices = np.ascontiguousarray(vertices)
        return self._store(self._meshes, digest("decl", str(vertices.dtype), vertices.view(np.uint8),
                                                np.asarray(elements), np.asarray(indices)))

    def release_mesh(self, mesh):
        self._count("release_mesh")
        self._get(self._meshes, mesh, "mesh")
        self._meshes[int(mesh)] = None

    def load_texture(self, data):
        self._count("load_texture")
        data = bytes(data)
        if not data:
            raise ValueError("Binary data must be nonempty")
        return self._store(self._textures, {"content": ("texture", digest(data)), "target": None})

    def create_alpha_texture(self, alpha):
        self._count("create_alpha_texture")
        array = np.asarray(alpha)
        if array.ndim != 2 or not array.size or array.dtype != np.uint8:
            raise ValueError("Alpha must be a nonempty uint8 (h, w) array")
        return self._store(self._textures, {"content": ("alpha", digest(array)), "target": None})

    def create_target(self, width, height, cube=False):
        self._count("create_target")
        shape = (int(width), int(height), bool(cube))
        return self._store(self._textures, {"content": ("empty", shape), "target": shape})

    def bake_texture(self, target):
        self._count("bake_texture")
        return self._store(self._textures, {"content": ("baked", self._texture(target)["content"]), "target": None})

    def read_texture(self, texture, width, height, face=0, level=0):
        self._texture(texture)
        return np.zeros((int(height), int(width), 4), dtype=np.uint8)

    def release_texture(self, texture):
        self._count("release_texture")
        self._texture(texture)
        self._textures[int(texture)] = None

    # --- frames ----------------------------------------------------------------

    def _resolve_params(self, params):
        out = []
        for key in sorted(params):
            kind, value = params[key]
            if kind == "texture":
                value = self._texture(value)["content"]
            out.append((key, kind, value))
        return tuple(out)

    def _preset(self, preset):
        if preset < 0:
            return None
        entry = self.presets.get(int(preset))
        if entry is None:
            raise RendererError(f"Invalid preset {preset}", -3)
        kind, rows = entry
        if kind == "state":
            rows = tuple((k, stage, state, self.transforms[value] if k == STATE_TRANSFORM else value)
                         for k, stage, state, value in rows)
        return kind, rows

    def _draw_records(self, draws, bound):
        """One record per draw; ops (clears, copies, target switches) as
        records of their own. ``bound`` is the render target drawn into (-1:
        the frame), which a draw must not sample (the DLL refuses it)."""
        records = []
        for d in draws:
            if d.topology in _OPS:
                if d.topology == TOPOLOGY_COPY_FRAME:
                    self._frame_copy = ("frame copy", digest(*records))
                elif d.topology == TOPOLOGY_COPY_TARGET:
                    self._texture(d.texture)["content"] = ("copy", digest(*records))
                elif d.topology == TOPOLOGY_SET_TARGET:
                    bound = int(d.texture)
                    if d.texture >= 0:
                        self._texture(d.texture)["content"] = ("drawn into", len(records), digest(*records))
                records.append(("op", int(d.topology), int(d.start_index) & 0xFFFFFFFF, int(d.texture)))
                continue
            effect = self._effect(d.effect)
            mesh = self._get(self._meshes, d.mesh, "mesh")
            params = dict(effect["params"])
            if d.block >= 0:
                block = self._get(self._blocks, d.block, "block")
                if block[0] != int(d.effect):
                    raise RendererError("A block of another effect", -3)
                params.update(block[1])
            if bound >= 0 and any(v[1] == bound for v in params.values() if v[0] == "texture"):
                raise RendererError("A draw samples the render target it draws into", -3)
            resolved = self._resolve_params(params)
            key = digest(*resolved)
            if self.keep_detail:
                self.detail[key] = resolved
            if d.texture == FRAME_TEXTURE:
                texture = self._frame_copy
            elif d.texture >= 0:
                if bound >= 0 and d.texture == bound:
                    raise RendererError("A draw samples the render target it draws into", -3)
                texture = self._texture(d.texture)["content"]
            else:
                texture = None
            preset = self._preset(d.preset)
            records.append((effect["digest"], effect["technique"], effect["pass"], key, mesh,
                            int(d.start_index), int(d.primitive_count),
                            preset, self._preset(d.post_preset),
                            texture, int(d.topology),
                            None if d.texture_transform < 0 else self.transforms[int(d.texture_transform)],
                            self._fixed_state(effect, preset)))
        return tuple(records)

    def render(self, r, g, b, draw_list):
        self._count("render")
        self.frames += 1
        draws = Renderer._draws(draw_list)
        if not self.record:
            return True
        colour = tuple(float(v) for v in _floats((r, g, b), (3,)))
        self.stream.append(("frame", colour, self._draw_records(draws, -1)))
        return True

    def capture(self, width, height, draw_list, clear=(0.12, 0.16, 0.20)):
        self._count("capture")
        draws = Renderer._draws(draw_list)
        if self.record:
            colour = tuple(float(v) for v in _floats(clear, (3,)))
            self.stream.append(("capture", int(width), int(height), colour, self._draw_records(draws, -1)))
        return np.zeros((int(height), int(width), 4), dtype=np.uint8)

    def render_target(self, target, draw_list, argb=0xFF000000, face=0):
        self._count("render_target")
        entry = self._texture(target)
        if entry["target"] is None:
            raise RendererError("Not a render target", -3)
        draws = Renderer._draws(draw_list)
        if not self.record:
            return True
        records = self._draw_records(draws, int(target))
        content = ("rendered", entry["target"], int(face), int(argb), digest(*records))
        if entry["target"][2]:
            faces = dict(entry["content"][1]) if entry["content"][0] == "cube" else {}
            faces[int(face)] = content
            entry["content"] = ("cube", tuple(sorted(faces.items())))
        else:
            entry["content"] = content
        self.stream.append(("target", entry["target"], int(face), int(argb), records))
        return True


def first_difference(a, b):
    """Where two streams first differ: (index, entry a, entry b), draw by draw."""
    for index, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if x[0] == y[0] and x[:-1] == y[:-1]:
            for draw, (p, q) in enumerate(zip(x[-1], y[-1])):
                if p != q:
                    fields = [i for i, (u, v) in enumerate(zip(p, q)) if u != v]
                    return index, draw, fields, p, q
            return index, min(len(x[-1]), len(y[-1])), "length", len(x[-1]), len(y[-1])
        return index, None, "header", x[:-1], y[:-1]
    return len(a), None, "length", len(a), len(b)
