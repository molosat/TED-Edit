"""ctypes owner of the single-device tedrender C ABI. Use on the GUI thread."""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import threading
from typing import Any, NamedTuple
from collections.abc import Callable

import numpy as np

from .quality import GraphicsQuality
from .binding import DrawListCache, ParameterShadow, TableShadow, float_token

DLL_PATH = Path(__file__).resolve().parents[1] / "native" / "tedrender.dll"
RENDERER_VERSION = '2'  # Bump when shader binding or the capture path changes.
UNKNOWN_KEY = -2
NOT_READY = -4
WINDOW_LOST = -5
FRAME_SKIPPED = 1
_INT_MAX = 2**31 - 1
_FLOAT = ct.POINTER(ct.c_float)
_UINT = ct.POINTER(ct.c_uint32)
_INT = ct.POINTER(ct.c_int)


DRAW_FIELDS = ("effect", "mesh", "start_index", "primitive_count", "block", "preset",
               "post_preset", "texture", "topology", "texture_transform")
TOPOLOGY_TRIANGLES, TOPOLOGY_LINES, TOPOLOGY_CLEAR_DEPTH = 0, 1, 2
TOPOLOGY_SCREEN, TOPOLOGY_COPY_FRAME = 3, 4
# Phase 7 (post-processing): copy the render target into a 2D target, clear
# the colour only, and switch the render target to a 2D target (or back).
TOPOLOGY_COPY_TARGET, TOPOLOGY_CLEAR_COLOUR, TOPOLOGY_SET_TARGET = 5, 6, 7
_TOPOLOGIES = (TOPOLOGY_TRIANGLES, TOPOLOGY_LINES, TOPOLOGY_CLEAR_DEPTH, TOPOLOGY_SCREEN, TOPOLOGY_COPY_FRAME,
               TOPOLOGY_COPY_TARGET, TOPOLOGY_CLEAR_COLOUR, TOPOLOGY_SET_TARGET)
# A draw texture that binds the last frame copy to stages 0..3.
FRAME_TEXTURE = -2
# Engine shader LOD (FUN_1400be490): FIXEDFUNCTION 0, DX8 1, DX8ATI 2, DX9 3.
SHADER_LOD_DX9 = 3
STATE_RENDER, STATE_STAGE, STATE_SAMPLER, STATE_MATERIAL, STATE_TRANSFORM = 0, 1, 2, 3, 4
D3DTS_VIEW, D3DTS_PROJECTION, D3DTS_WORLD = 2, 3, 256
D3DLIGHT9_SIZE, D3DMATERIAL9_SIZE = 104, 68


class Draw(ct.Structure):
    """Ten int32 fields. topology 1 draws a non-indexed line list whose
    start_index is the first vertex; topology 2 draws nothing and clears depth
    and stencil (see CLEAR_DEPTH_DRAW); topology 3 draws a non-indexed
    triangle list with identity transforms (clip-space screen quads);
    topology 4 draws nothing and copies the render target into the frame
    copy (see COPY_FRAME_DRAW), which a later draw binds to stages 0..3 with
    texture FRAME_TEXTURE; topology 5 copies the render target into the 2D
    target ``texture``, 6 clears the colour only to the D3DCOLOR in
    start_index, and 7 draws later records into the 2D target ``texture``
    (no depth, its own viewport) or, with texture -1, back into the frame
    (see copy_target_draw, clear_colour_draw, set_target_draw);
    post_preset applies after BeginPass; texture binds device stage 0;
    texture_transform sets D3DTS_TEXTURE0."""
    _fields_ = [(name, ct.c_int32) for name in DRAW_FIELDS]


_DRAW = ct.POINTER(Draw)
# A draw record that clears depth and stencil mid-frame (no effect or mesh).
CLEAR_DEPTH_DRAW = (0, 0, 0, -1, -1, -1, -1, -1, TOPOLOGY_CLEAR_DEPTH, -1)
# A draw record that copies the render target into the frame copy mid-frame.
COPY_FRAME_DRAW = (0, 0, 0, -1, -1, -1, -1, -1, TOPOLOGY_COPY_FRAME, -1)


def copy_target_draw(target: float) -> tuple[int, ...]:
    """A record that copies the render target into the 2D target ``target``."""
    return (0, 0, 0, -1, -1, -1, -1, int(target), TOPOLOGY_COPY_TARGET, -1)


def clear_colour_draw(argb: int) -> tuple[int, ...]:
    """A record that clears the render target's colour (not depth) to ``argb``."""
    argb = int(argb)
    if not 0 <= argb <= 0xFFFFFFFF:
        raise ValueError("argb must be a 32-bit D3DCOLOR")
    return (0, 0, argb, -1, -1, -1, -1, -1, TOPOLOGY_CLEAR_COLOUR, -1)


def set_target_draw(target: float = -1) -> tuple[int, ...]:
    """A record that draws the following records into the 2D target
    ``target`` (no depth surface, its own viewport), or back into the frame
    with -1."""
    return (0, 0, 0, -1, -1, -1, -1, int(target), TOPOLOGY_SET_TARGET, -1)


# Bytes per D3DDECLTYPE, FLOAT1 (0) .. FLOAT16_4 (16).
_DECL_TYPE_SIZE = (4, 8, 12, 16, 4, 4, 4, 8, 4, 4, 8, 4, 8, 4, 4, 4, 8)


class BlockLayout:
    """Keys and float counts of a parameter block, validated once; ``names``
    are the keys as given (the shadow forgets them when a block is recorded)."""

    def __init__(self, keys, count: int, sizes: list[int] | np.ndarray, total: int, names: tuple = ()) -> None:
        self.keys, self.count, self.sizes, self.total = keys, count, sizes, total
        self.names = tuple(names)


class QualityLevels(NamedTuple):
    requested_shader: int
    requested_water: int
    current_shader: int
    current_water: int


class RendererError(RuntimeError):
    def __init__(self, message: str, status: int = -1) -> None:
        super().__init__(message)
        self.status = status


class WindowLostError(RendererError):
    """The HWND the device presents to was destroyed (Qt replaced the native window).
    The view recreates the renderer on its new window; this is not a renderer failure."""


class UnknownParameterError(RendererError, KeyError):
    """The effect has neither a matching semantic nor a matching name."""


def _floats(value: list[float | list[float]] | np.ndarray | tuple[float, ...],
            shape: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.ascontiguousarray(value, dtype=np.float32)
    if shape is not None and array.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Float arrays must be finite")
    if array.size > _INT_MAX:
        raise ValueError("Array exceeds the C ABI size limit")
    return array


def _uints(value: list[int | tuple[int, ...]] | tuple[tuple[int, ...], ...], shape=None) -> np.ndarray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.integer) or np.any(array < 0) or np.any(array > 0xFFFFFFFF):
        raise ValueError("Expected unsigned 32-bit integers")
    if shape is not None and array.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {array.shape}")
    if array.size > _INT_MAX:
        raise ValueError("Array exceeds the C ABI size limit")
    return np.ascontiguousarray(array, dtype=np.uint32)


# Entry points that can take long (presenting waits for the display, a
# capture or a texture read waits for the GPU, an effect compiles, a
# texture decodes, a model's buffers upload): they release the GIL for the
# call (ctypes.CDLL). Every other call takes microseconds to a millisecond
# (a chunk's bake renders a few draws to a 256x256 target and reads it back)
# and keeps it (ctypes.PyDLL): releasing the GIL around a brief call lets a
# busy background thread take it, and the GUI thread then waits up to a
# switch interval per call, thousands of times per terrain rebuild and
# hundreds per frame. tr_render_target releases too: after a lost device
# it is the call that resets the device (every mesh, texture and effect
# rebuilt, seconds on a big map), and it runs only a few times a frame.
RELEASING_CALLS = frozenset((
    "tr_create", "tr_resize", "tr_destroy", "tr_load_effect", "tr_load_texture", "tr_set_decl_mesh",
    "tr_set_prim_mesh", "tr_render", "tr_render_target", "tr_read_texture", "tr_capture"))


class _Library:
    """The DLL's entry points, each bound from the handle that fits its GIL
    policy, with its signature set."""

    def __init__(self, releasing, held, signatures) -> None:
        for name, args in signatures.items():
            function = getattr(releasing if name in RELEASING_CALLS else held, name)
            function.argtypes, function.restype = args, ct.c_int
            setattr(self, name, function)


def held_handle(path):
    """The DLL loaded again as a PyDLL: the same module, calls keep the GIL."""
    return ct.PyDLL(str(path))


def load_dll():
    """Probe DLL/runtime availability without creating the single D3D device."""
    if not DLL_PATH.is_file():
        raise ImportError(f"Native D3D9 renderer is missing: {DLL_PATH}. "
                          "Build it with native\\tedrender\\build.cmd "
                          "(VS 2022 x64 Build Tools and June 2010 DirectX SDK).")
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        raise ImportError("tedrender.dll requires 64-bit Python on Windows")
    try:
        dll = ct.CDLL(str(DLL_PATH))
        # A spike-era DLL can load successfully but cannot support the scene's
        # capture and replacement lifecycle. Fall back before creating a HWND.
        for export in ("tr_create", "tr_capture", "tr_release_effect",
                       "tr_release_mesh", "tr_release_texture", "tr_create_alpha_texture",
                       "tr_begin_param_block", "tr_end_param_block", "tr_delete_param_block",
                       "tr_set_render_state_preset", "tr_set_technique",
                       "tr_set_state_preset", "tr_set_prim_mesh", "tr_set_fixed_function",
                       "tr_set_texture_transform", "tr_create_target", "tr_render_target",
                       "tr_bake_texture", "tr_read_texture", "tr_set_decl_mesh",
                       "tr_effect_string", "tr_select_engine_technique", "tr_record_block",
                       "tr_record_blocks", "tr_reset_generation", "tr_set_values",
                       "tr_back_buffer_alpha", "tr_set_effect_pass", "tr_adapter_vendor",
                       "tr_effect_fixed_function", "tr_reset_count", "tr_get_sizes", "tr_set_quality", "tr_get_quality"):
            getattr(dll, export)
        return dll
    except (OSError, AttributeError) as exc:
        raise ImportError(f"Cannot load native D3D9 renderer {DLL_PATH}: {exc}. "
                          "Rebuild native\\tedrender\\build.cmd and install "
                          "the June 2010 DirectX runtime (D3DX9_43.dll) "
                          "and VC++ x64 runtime.") from exc


class Renderer:
    """One native renderer per process, explicitly closed before HWND destruction.

    Load methods return nonnegative resource IDs. Setters raise on failure;
    render and resize return False for transient lost/occluded frames.
    """

    def __new__(cls, *args, **kwargs) -> Renderer:
        # Shadows of the device state (binding.py), so uploads of values the
        # device holds are skipped; set here so a DLL-less instance has them.
        self = super().__new__(cls)
        self._shadow, self._tables, self._draw_cache = ParameterShadow(), TableShadow(), DrawListCache()
        self._recording = None
        self.graphics_quality = GraphicsQuality()
        return self

    def __init__(self, hwnd: int, width: int, height: int) -> None:
        self._closed = True
        self._thread = threading.get_ident()
        try:
            self._dll = load_dll()  # C ABI is cdecl, not stdcall.
            self._bind()
        except (OSError, AttributeError) as exc:
            raise ImportError(f"Cannot load native D3D9 renderer {DLL_PATH}: {exc}. "
                              "Rebuild for x64 and install the June 2010 DirectX "
                              "runtime (D3DX9_43.dll) and VC++ x64 runtime.") from exc
        self._check(self._dll.tr_create(ct.c_void_p(int(hwnd)), self._dimension(width),
                                        self._dimension(height)))
        self._closed = False
        self.set_graphics_quality(self.graphics_quality)

    def _bind(self) -> None:
        signatures = {
            "tr_create": [ct.c_void_p, ct.c_int, ct.c_int],
            "tr_resize": [ct.c_int, ct.c_int], "tr_destroy": [],
            "tr_load_effect": [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int],
            "tr_effect_technique": [ct.c_int, ct.c_void_p, ct.c_int],
            "tr_effect_string": [ct.c_int, ct.c_char_p, ct.c_void_p, ct.c_int],
            "tr_effect_fixed_function": [ct.c_int],
            "tr_select_engine_technique": [ct.c_int, ct.c_int],
            "tr_set_quality": [ct.c_int, ct.c_int, ct.c_int],
            "tr_get_quality": [_INT],
            "tr_set_decl_mesh": [ct.c_void_p, ct.c_int, ct.c_int, _INT, ct.c_int,
                                 ct.c_void_p, ct.c_int, ct.c_int],
            "tr_load_texture": [ct.c_void_p, ct.c_int],
            "tr_create_alpha_texture": [ct.c_int, ct.c_int, ct.POINTER(ct.c_ubyte)],
            "tr_begin_param_block": [ct.c_int], "tr_end_param_block": [ct.c_int],
            "tr_delete_param_block": [ct.c_int],
            "tr_record_block": [ct.c_int, ct.c_int, ct.c_char_p, _INT, _FLOAT],
            "tr_record_blocks": [ct.c_int, _INT, ct.c_int, ct.c_char_p, _INT, _FLOAT, _INT, _INT],
            "tr_reset_generation": [], "tr_back_buffer_alpha": [],
            "tr_reset_count": [], "tr_get_sizes": [_INT, _INT, _INT, _INT],
            "tr_set_effect_pass": [ct.c_int, ct.c_int], "tr_adapter_vendor": [],
            "tr_set_values": [ct.c_int, ct.c_int, ct.c_char_p, _INT, _FLOAT],
            "tr_set_render_state_preset": [ct.c_int, _UINT, ct.c_int],
            "tr_set_technique": [ct.c_int, ct.c_char_p],
            "tr_set_mesh": [_FLOAT, _FLOAT, _UINT, ct.c_int, _UINT, ct.c_int],
            "tr_set_state_preset": [ct.c_int, _UINT, ct.c_int],
            "tr_set_prim_mesh": [ct.c_void_p, ct.c_int, ct.c_int, ct.c_uint32,
                                 ct.c_void_p, ct.c_int, ct.c_int],
            "tr_set_fixed_function": [_FLOAT, _FLOAT, _FLOAT, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int],
            "tr_set_texture_transform": [ct.c_int, _FLOAT],
            "tr_set_matrix": [ct.c_int, ct.c_char_p, _FLOAT],
            "tr_set_matrix_array": [ct.c_int, ct.c_char_p, _FLOAT, ct.c_int],
            "tr_set_vector": [ct.c_int, ct.c_char_p, _FLOAT],
            "tr_set_float_array": [ct.c_int, ct.c_char_p, _FLOAT, ct.c_int],
            "tr_set_texture": [ct.c_int, ct.c_char_p, ct.c_int],
            "tr_render": [ct.c_float, ct.c_float, ct.c_float, _DRAW, ct.c_int],
            "tr_capture": [ct.c_int, ct.c_int, _DRAW, ct.c_int,
                           ct.c_float, ct.c_float, ct.c_float, ct.POINTER(ct.c_ubyte)],
            "tr_release_effect": [ct.c_int], "tr_release_mesh": [ct.c_int],
            "tr_release_texture": [ct.c_int],
            "tr_create_target": [ct.c_int, ct.c_int, ct.c_int],
            "tr_render_target": [ct.c_int, ct.c_int, ct.c_uint32, _DRAW, ct.c_int],
            "tr_bake_texture": [ct.c_int],
            "tr_read_texture": [ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_ubyte)],
            "tr_last_error": [ct.c_void_p, ct.c_int],
        }
        self._dll = _Library(self._dll, held_handle(self._dll._name), signatures)

    @staticmethod
    def _dimension(value: int) -> int:
        value = int(value)
        if not 1 <= value <= _INT_MAX:
            raise ValueError("Window dimensions must be positive C integers")
        return value

    @staticmethod
    def _key(key: str) -> bytes:
        encoded = key.encode("ascii")
        if not encoded or b"\0" in encoded:
            raise ValueError("Parameter key must be nonempty ASCII without NUL")
        return encoded

    def _guard(self) -> None:
        if threading.get_ident() != self._thread:
            raise RendererError("Use the renderer on its creating GUI thread")
        if self._closed:
            raise RendererError("Renderer is closed")

    def _check(self, status: int, message: str | None = None) -> int:
        if status < 0:
            error = {UNKNOWN_KEY: UnknownParameterError, WINDOW_LOST: WindowLostError}.get(status, RendererError)
            raise error(message or self.last_error() or f"Native renderer status {status}", status)
        return status

    def last_error(self) -> str:
        buffer = ct.create_string_buffer(4096)
        self._dll.tr_last_error(buffer, len(buffer))
        return buffer.value.decode("utf-8", errors="replace")

    def resize(self, width, height) -> bool:
        self._guard()
        return self._check(self._dll.tr_resize(self._dimension(width), self._dimension(height))) == 0

    def reset_count(self) -> int:
        """Actual successful ResetEx calls (ordinary within-buffer resizes do none)."""
        self._guard()
        return self._check(self._dll.tr_reset_count())

    def _sizes(self) -> tuple[int, int, int, int]:
        self._guard()
        sizes = [ct.c_int() for _ in range(4)]
        self._check(self._dll.tr_get_sizes(*(ct.byref(value) for value in sizes)))
        return tuple(value.value for value in sizes)

    @property
    def view_size(self) -> tuple[int, int]:
        """Current native view size in pixels, independent of allocation size."""
        return self._sizes()[:2]

    @property
    def back_buffer_size(self) -> tuple[int, int]:
        """Allocated swap-chain size in pixels, for lifecycle diagnostics."""
        return self._sizes()[2:]

    def close(self) -> None:
        if not self._closed:
            self._guard()
            self._check(self._dll.tr_destroy())
            self._closed = True
            self._shadow.clear()
            self._tables.clear()
            self._draw_cache.clear()

    destroy = close

    def __enter__(self):
        self._guard()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @staticmethod
    def _bytes(data: bytes):
        data = bytes(data)
        if not data or len(data) > _INT_MAX:
            raise ValueError("Binary data must be nonempty and fit a C integer")
        return ct.create_string_buffer(data, len(data))

    def load_effect(self, data: bytes) -> int:
        self._guard()
        data = self._bytes(data)
        error = ct.create_string_buffer(4096)
        status = self._dll.tr_load_effect(data, len(data), error, len(error))
        effect = self._check(status, error.value.decode("utf-8", errors="replace"))
        self._shadow.forget_effect(effect)
        return effect

    def effect_technique(self, effect):
        self._guard()
        name = ct.create_string_buffer(1024)
        self._check(self._dll.tr_effect_technique(effect, name, len(name)))
        return name.value.decode("utf-8", errors="replace")

    def effect_string(self, effect: int, key: str) -> str:
        """A global string parameter such as _ALAMO_RENDER_PHASE; raises
        UnknownParameterError when the effect does not declare it."""
        self._guard()
        value = ct.create_string_buffer(1024)
        self._check(self._dll.tr_effect_string(effect, self._key(key), value, len(value)))
        return value.value.decode("utf-8", errors="replace")

    def effect_fixed_function(self, effect) -> bool:
        """True when the effect's technique draws through the fixed-function
        vertex pipeline (its first pass has no vertex shader)."""
        self._guard()
        return self._check(self._dll.tr_effect_fixed_function(effect)) == 1

    def set_graphics_quality(self, quality: GraphicsQuality) -> tuple[int, int]:
        self._guard()
        self._check(self._dll.tr_set_quality(quality.requested_shader, quality.requested_water, quality.shader_limit))
        self.graphics_quality = quality
        levels: QualityLevels = self.quality_levels()
        return levels.current_shader, levels.current_water

    def quality_levels(self) -> QualityLevels:
        self._guard()
        levels: ct.Array[ct.c_int] = (ct.c_int * len(QualityLevels._fields))()
        self._check(self._dll.tr_get_quality(levels))
        return QualityLevels(*levels)

    def select_engine_technique(self, effect: int, max_lod: int = SHADER_LOD_DX9) -> None:
        """Select the technique the engine would (skip max_viewport and LOD
        annotations above max_lod; first that validates)."""
        self._guard()
        self._check(self._dll.tr_select_engine_technique(effect, int(max_lod)))

    def load_texture(self, data):
        self._guard()
        data = self._bytes(data)
        return self._check(self._dll.tr_load_texture(data, len(data)))

    def set_mesh(self, positions, normals, colors, indices):
        self._guard()
        positions = _floats(positions)
        if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
            raise ValueError("Positions must be nonempty (n, 3)")
        normals = _floats(normals, positions.shape)
        colors = _uints(colors, (len(positions),))
        indices = _uints(indices)
        if indices.ndim != 1 or not indices.size or indices.size % 3:
            raise ValueError("Indices must be a nonempty flat triangle list")
        if indices.max() >= len(positions):
            raise ValueError("Mesh index out of bounds")
        return self._check(self._dll.tr_set_mesh(positions.ctypes.data_as(_FLOAT),
            normals.ctypes.data_as(_FLOAT), colors.ctypes.data_as(_UINT), len(positions),
            indices.ctypes.data_as(_UINT), indices.size))

    def create_alpha_texture(self, alpha: np.ndarray) -> int:
        self._guard()
        array = np.asarray(alpha)
        if array.ndim != 2 or not array.size or array.dtype != np.uint8:
            raise ValueError("Alpha must be a nonempty uint8 (h, w) array")
        array = np.ascontiguousarray(array)
        h, w = array.shape
        return self._check(self._dll.tr_create_alpha_texture(self._dimension(w), self._dimension(h),
            array.ctypes.data_as(ct.POINTER(ct.c_ubyte))))

    def begin_param_block(self, effect: int) -> None:
        self._guard()
        self._check(self._dll.tr_begin_param_block(effect))
        # Nothing is skipped while recording: the block must hold every value.
        self._recording = effect

    def end_param_block(self, effect: int) -> int:
        self._guard()
        try:
            return self._check(self._dll.tr_end_param_block(effect))
        finally:
            self._recording = None

    def record_block(self, effect: int, values: list[tuple[str, np.ndarray] | tuple[str, tuple]]) -> int:
        """Record a parameter block from (key, floats) pairs in one native call:
        16 floats set a matrix, a multiple of 16 a matrix array, 4 a vector,
        any other count a float array; keys the effect lacks are skipped.
        Returns the block id."""
        values = [(key, _floats(value).reshape(-1)) for key, value in values]
        layout = self.block_layout([(key, value.size) for key, value in values])
        return self.record_block_row(effect, layout, np.concatenate([value for _, value in values]))

    def block_layout(self, keys: list[tuple[str, int]]) -> BlockLayout:
        """Validate (key, float count) pairs once for many record_block_row calls."""
        names, sizes = [], []
        for key, size in keys:
            if not 1 <= int(size) <= 1024:
                raise ValueError("Block values hold 1..1024 floats")
            names.append(self._key(key))
            sizes.append(int(size))
        if not names or len(names) > 256:
            raise ValueError("Expected 1..256 block values")
        blob = b"\0".join(names) + b"\0"
        layout = BlockLayout(ct.create_string_buffer(blob, len(blob)), len(names),
                             np.ascontiguousarray(sizes, dtype=np.int32), int(sum(sizes)))
        layout.names = tuple(key for key, _ in keys)
        return layout

    def record_block_row(self, effect: int, layout: BlockLayout, row: np.ndarray) -> int:
        """Record one block from a float row laid out as ``layout``."""
        self._guard()
        row = _floats(row)
        if row.shape != (layout.total,):
            raise ValueError(f"Expected {layout.total} block floats, got {row.shape}")
        self._shadow.forget_keys(effect, layout.names)
        return self._check(self._dll.tr_record_block(effect, layout.count, layout.keys,
                                                     layout.sizes.ctypes.data_as(_INT), row.ctypes.data_as(_FLOAT)))

    def set_values(self, effect: int, layout: BlockLayout, row: np.ndarray) -> None:
        """Set a float row laid out as ``layout`` on the effect itself (no
        block); keys the effect lacks are skipped."""
        self._guard()
        row = _floats(row)
        if row.shape != (layout.total,):
            raise ValueError(f"Expected {layout.total} floats, got {row.shape}")
        self._shadow.forget_keys(effect, layout.names)
        self._check(self._dll.tr_set_values(effect, layout.count, layout.keys, layout.sizes.ctypes.data_as(_INT),
                                            row.ctypes.data_as(_FLOAT)))

    def record_block_rows(self, effects: list[int], layout: BlockLayout, table: np.ndarray,
                          ids: list[int] | None = None) -> tuple[np.ndarray, int, RendererError | None]:
        """Record one block per row of ``table`` (rows x layout.total floats)
        in one native call; row i belongs to ``effects[i]``. ``ids[i]`` is -1
        for a new block or a block of the same effect to replace in place
        (its id is kept). Returns (ids, done, error): the block ids, the rows
        recorded, and the RendererError that stopped row ``done`` (None when
        every row was recorded; that row's old block is left as it was).
        A pending device reset raises."""
        self._guard()
        effects = np.ascontiguousarray(effects, dtype=np.int32).reshape(-1)
        table = _floats(table)
        rows = len(effects)
        if table.shape != (rows, layout.total):
            raise ValueError(f"Expected {rows} x {layout.total} block floats, got {table.shape}")
        ids = (np.full(rows, -1, dtype=np.int32) if ids is None
               else np.array(ids, dtype=np.int32).reshape(-1).copy())
        if ids.shape != (rows,):
            raise ValueError("Expected one block id per row")
        done = ct.c_int(0)
        for effect in np.unique(effects).tolist():
            self._shadow.forget_keys(effect, layout.names)
        status = self._dll.tr_record_blocks(rows, effects.ctypes.data_as(_INT), layout.count, layout.keys,
                                            layout.sizes.ctypes.data_as(_INT), table.ctypes.data_as(_FLOAT),
                                            ids.ctypes.data_as(_INT), ct.byref(done))
        if status >= 0:
            return ids, rows, None
        error = UnknownParameterError if status == UNKNOWN_KEY else RendererError
        exc = error(self.last_error() or f"Native renderer status {status}", status)
        if status == -4:
            raise exc
        return ids, int(done.value), exc

    @property
    def reset_generation(self):
        """Successful device resets so far; render-target contents are lost on each."""
        self._guard()
        return self._check(self._dll.tr_reset_generation())

    @property
    def back_buffer_alpha(self) -> bool:
        """True when the window back buffer keeps destination alpha (A8R8G8B8),
        which soft shadows need; captures and targets always do."""
        self._guard()
        return self._check(self._dll.tr_back_buffer_alpha()) == 1

    @property
    def adapter_vendor(self):
        """The device adapter's PCI vendor id (VENDOR_FILTER_n compares it)."""
        self._guard()
        return self._check(self._dll.tr_adapter_vendor())

    def set_effect_pass(self, effect, pass_index: int = -1) -> None:
        """Draw only pass ``pass_index`` of the effect's technique (-1: every
        pass but a trailing AlamoCleanup pass)."""
        self._guard()
        self._check(self._dll.tr_set_effect_pass(int(effect), int(pass_index)))

    def delete_param_block(self, block) -> None:
        self._guard()
        self._check(self._dll.tr_delete_param_block(block))

    def set_technique(self, effect, name: str) -> None:
        self._guard()
        self._check(self._dll.tr_set_technique(effect, self._key(name)))

    def set_render_state_preset(self, preset: int,
                                pairs: list[tuple[int, int]] | tuple[tuple[int, int], tuple[int, int]]) -> None:
        self._guard()
        pairs = _uints(pairs)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not 0 <= preset <= _INT_MAX:
            raise ValueError("Expected preset id and (state, value) pairs")
        token = (0, pairs.tobytes())
        if self._tables.holds("preset", preset, token):
            return
        self._check(self._dll.tr_set_render_state_preset(preset, pairs.ctypes.data_as(_UINT), len(pairs)))
        self._tables.set("preset", preset, token)

    def set_state_preset(self, preset: int,
                         quads: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int]]) -> None:
        """quads: (kind, stage, state, value) rows; kind STATE_RENDER,
        STATE_STAGE (texture stage state), STATE_SAMPLER, STATE_MATERIAL
        (value indexes set_fixed_function's materials) or STATE_TRANSFORM
        (state D3DTS_VIEW, D3DTS_PROJECTION or D3DTS_WORLD set to the matrix
        stored by set_texture_transform under id value)."""
        self._guard()
        quads = _uints(quads) if len(quads) else np.empty((0, 4), dtype=np.uint32)
        if quads.ndim != 2 or quads.shape[1] != 4 or not 0 <= preset <= _INT_MAX:
            raise ValueError("Expected preset id and (kind, stage, state, value) rows")
        if np.any(quads[:, 0] > STATE_TRANSFORM) or np.any(quads[:, 1] > 15):
            raise ValueError("Invalid state kind or stage")
        transforms = quads[quads[:, 0] == STATE_TRANSFORM]
        if np.any(~np.isin(transforms[:, 2], (D3DTS_VIEW, D3DTS_PROJECTION, D3DTS_WORLD))):
            raise ValueError("A transform entry must set VIEW, PROJECTION or WORLD")
        token = (1, quads.tobytes())
        if self._tables.holds("preset", preset, token):
            return
        self._check(self._dll.tr_set_state_preset(preset, quads.ctypes.data_as(_UINT), len(quads)))
        self._tables.set("preset", preset, token)

    def set_prim_mesh(self, vertices: np.ndarray, fvf: int, indices: np.ndarray | None = None) -> int:
        """vertices: a structured array whose itemsize is the FVF stride.
        indices: uint16 or uint32 triangle-list indices, or None for line lists."""
        self._guard()
        vertices = np.ascontiguousarray(vertices)
        if vertices.ndim != 1 or not len(vertices) or vertices.dtype.names is None:
            raise ValueError("Prim vertices must be a nonempty structured array")
        stride = vertices.dtype.itemsize
        if indices is None or not len(indices):
            pointer, count, size = None, 0, 4
        else:
            indices = np.asarray(indices)
            if indices.dtype not in (np.uint16, np.uint32) or indices.ndim != 1 or indices.size % 3:
                raise ValueError("Prim indices must be a flat uint16/uint32 triangle list")
            if indices.max() >= len(vertices):
                raise ValueError("Prim index out of bounds")
            indices = np.ascontiguousarray(indices)
            pointer, count, size = indices.ctypes.data_as(ct.c_void_p), indices.size, indices.itemsize
        return self._check(self._dll.tr_set_prim_mesh(vertices.ctypes.data_as(ct.c_void_p),
            len(vertices), stride, int(fvf), pointer, count, size))

    def set_decl_mesh(self, vertices: np.ndarray, elements: list[tuple[int, int, int, int]],
                      indices: np.ndarray) -> int:
        """vertices: a structured array whose itemsize is the stride.
        elements: (offset, D3DDECLTYPE, D3DDECLUSAGE, usage_index) rows on
        stream 0. indices: a flat uint16/uint32 triangle list."""
        self._guard()
        vertices = np.ascontiguousarray(vertices)
        if vertices.ndim != 1 or not len(vertices) or vertices.dtype.names is None:
            raise ValueError("Vertices must be a nonempty structured array")
        quads = np.ascontiguousarray(elements, dtype=np.int32)
        if quads.ndim != 2 or quads.shape[1] != 4 or not 1 <= len(quads) <= 16:
            raise ValueError("Expected one to sixteen (offset, type, usage, index) elements")
        if any(not 0 <= t < len(_DECL_TYPE_SIZE) or o < 0 or o + _DECL_TYPE_SIZE[t] > vertices.dtype.itemsize
               for o, t, _, _ in quads.tolist()):
            raise ValueError("A vertex element lies outside the vertex stride")
        indices = np.asarray(indices)
        if (indices.dtype not in (np.uint16, np.uint32) or indices.ndim != 1 or not indices.size
                or indices.size % 3):
            raise ValueError("Indices must be a nonempty flat uint16/uint32 triangle list")
        if indices.max() >= len(vertices):
            raise ValueError("Mesh index out of bounds")
        indices = np.ascontiguousarray(indices)
        return self._check(self._dll.tr_set_decl_mesh(vertices.ctypes.data_as(ct.c_void_p),
            len(vertices), vertices.dtype.itemsize, quads.ctypes.data_as(_INT), len(quads),
            indices.ctypes.data_as(ct.c_void_p), indices.size, indices.itemsize))

    def set_fixed_function(self, world: np.ndarray, view: np.ndarray, projection: np.ndarray, lights: list,
                           materials: bytes | list) -> None:
        """Per-frame D3D transforms (row-vector 4x4), raw D3DLIGHT9 byte
        records (enabled as lights 0..n-1) and raw D3DMATERIAL9 records (one
        bytes object or a list). Draws start with material 0; a STATE_MATERIAL
        preset entry selects another."""
        self._guard()
        matrices = [_floats(m, (4, 4)) for m in (world, view, projection)]
        lights = list(lights)
        materials = [materials] if isinstance(materials, (bytes, bytearray)) else list(materials)
        if len(lights) > 8 or any(len(light) != D3DLIGHT9_SIZE for light in lights):
            raise ValueError("Expected up to eight 104-byte D3DLIGHT9 records")
        if not 1 <= len(materials) <= 16 or any(len(m) != D3DMATERIAL9_SIZE for m in materials):
            raise ValueError("Expected one to sixteen 68-byte D3DMATERIAL9 records")
        lights, materials = b"".join(map(bytes, lights)), b"".join(map(bytes, materials))
        token = b"".join(m.tobytes() for m in matrices) + lights + materials
        if self._tables.holds("fixed", 0, token):
            return
        light_bytes = ct.create_string_buffer(lights or b"\0", max(1, len(lights)))
        material_bytes = ct.create_string_buffer(materials, len(materials))
        self._check(self._dll.tr_set_fixed_function(*(m.ctypes.data_as(_FLOAT) for m in matrices),
            light_bytes, len(lights) // D3DLIGHT9_SIZE, material_bytes, len(materials) // D3DMATERIAL9_SIZE))
        self._tables.set("fixed", 0, token)

    def set_texture_transform(self, transform: int, matrix: np.ndarray) -> None:
        self._guard()
        array = _floats(matrix, (4, 4))
        if not 0 <= transform <= 65535:
            raise ValueError("Texture transform id must be 0..65535")
        token = array.tobytes()
        if self._tables.holds("transform", transform, token):
            return
        self._check(self._dll.tr_set_texture_transform(transform, array.ctypes.data_as(_FLOAT)))
        self._tables.set("transform", transform, token)

    def _set_array(self, function: str, effect: int, key: str, array: np.ndarray, count: int | None = None) -> None:
        self._guard()
        args = [effect, self._key(key), array.ctypes.data_as(_FLOAT)]
        if count is not None:
            args.append(count)
        self._check(getattr(self._dll, function)(*args))

    def _upload(self, function: str, effect: int, key: str,
                value: list[float | list[float]] | np.ndarray | tuple[float, float, float, float],
                shape: tuple[int, ...] | None, ndim: int, convert: Callable[..., Any], counted: bool = False) -> None:
        """Set a float parameter unless the effect already holds the value
        (binding.py); a value recorded into a block is always set."""
        shadow = self._shadow
        token = None
        if self._recording != effect:
            token = float_token(value, shape, ndim)
            if token is not None and (shadow.holds(effect, key, token[1]) if token[0] == "f"
                                      else shadow.holds_input(effect, key, token[1])):
                return
        array = convert(value)
        held = array.tobytes()
        if self._recording == effect:
            self._set_array(function, effect, key, array, array.shape[0] if counted else None)
            shadow.forget_keys(effect, (key,))
            return
        source = token[1] if token is not None and token[0] == "d" else None
        if not shadow.holds(effect, key, held):
            self._set_array(function, effect, key, array, array.shape[0] if counted else None)
        shadow.set(effect, key, held, source)

    @staticmethod
    def _matrix(value: list[list[float]] | np.ndarray) -> np.ndarray:
        return _floats(value, (4, 4))

    @staticmethod
    def _matrices(value: np.ndarray) -> np.ndarray:
        array = _floats(value)
        if array.ndim != 3 or array.shape[1:] != (4, 4) or not len(array):
            raise ValueError("Expected nonempty (n, 4, 4) matrices")
        return array

    @staticmethod
    def _vector(value: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
        return _floats(value, (4,))

    @staticmethod
    def _vector_n(value: list[float] | np.ndarray) -> np.ndarray:
        array = _floats(value)
        if array.ndim != 1 or not array.size:
            raise ValueError("Expected a nonempty float vector")
        return array

    def set_matrix(self, effect: int, key: str, matrix: list[list[float]] | np.ndarray) -> None:
        self._upload("tr_set_matrix", effect, key, matrix, (4, 4), 2, self._matrix)

    def set_matrix_array(self, effect: int, key: str, matrices: np.ndarray) -> None:
        self._upload("tr_set_matrix_array", effect, key, matrices, None, 3, self._matrices, counted=True)

    def set_vector(self, effect: int, key: str, vector: np.ndarray | tuple[float, float, float, float]) -> None:
        self._upload("tr_set_vector", effect, key, vector, (4,), 1, self._vector)

    def set_float_array(self, effect: int, key: str, values: list[float] | np.ndarray) -> None:
        self._upload("tr_set_float_array", effect, key, values, None, 1, self._vector_n, counted=True)

    def set_texture(self, effect: int, key: str, texture: int) -> None:
        self._guard()
        texture = int(texture)
        if self._recording != effect and self._shadow.holds(effect, key, texture):
            return
        self._check(self._dll.tr_set_texture(effect, self._key(key), texture))
        if self._recording == effect:
            self._shadow.forget_keys(effect, (key,))
        else:
            self._shadow.set(effect, key, texture)

    def release_effect(self, effect: int) -> None:
        self._guard()
        self._check(self._dll.tr_release_effect(effect))
        self._shadow.forget_effect(effect)

    def release_mesh(self, mesh) -> None:
        self._guard()
        self._check(self._dll.tr_release_mesh(mesh))

    def release_texture(self, texture: int) -> None:
        self._guard()
        self._check(self._dll.tr_release_texture(texture))
        self._shadow.forget_texture(int(texture))

    @staticmethod
    def _draws(draw_list: list | np.ndarray):
        """Accept (effect, mesh), the six-field terrain records or full
        ten-field Draw records; shorter rows get the no-op defaults."""
        defaults = (0, -1, -1, -1, -1, -1, TOPOLOGY_TRIANGLES, -1)
        try:
            # The common case, converted at once: ten-field integer records.
            draws = np.asarray(draw_list)
        except (ValueError, TypeError):
            draws = None
        if (draws is not None and draws.ndim == 2 and draws.shape[1] == 10
                and np.issubdtype(draws.dtype, np.integer)):
            return Renderer._draw_array(draws)
        rows = []
        for row in draw_list if not isinstance(draw_list, np.ndarray) or draw_list.ndim == 2 else (draw_list,):
            if not isinstance(row, tuple) or len(row) not in (2, 6, 10):
                row = tuple(np.asarray(row).tolist()) if np.ndim(row) == 1 else ()
            if len(row) not in (2, 6, 10):
                raise ValueError("Expected (effect, mesh), six- or ten-field integer draw records")
            rows.append(row + defaults[len(row) - 2:])
        draws = np.array(rows).reshape(-1, 10) if rows else np.zeros((0, 10), dtype=np.int64)
        if not np.issubdtype(draws.dtype, np.integer):
            raise ValueError("Expected (effect, mesh), six- or ten-field integer draw records")
        return Renderer._draw_array(draws)

    @staticmethod
    def _draw_array(draws: np.ndarray):
        draws = np.array(draws, dtype=np.int64).reshape(-1, 10)
        # A colour clear's start_index is a D3DCOLOR (uint32), passed as int32.
        clears = draws[:, 8] == TOPOLOGY_CLEAR_COLOUR
        colours = draws[clears, 2].copy()
        if np.any((colours < 0) | (colours > 0xFFFFFFFF)):
            raise ValueError("A colour clear needs a 32-bit D3DCOLOR")
        draws[clears, 2] = 0
        if np.any(draws > _INT_MAX) or draws.size > _INT_MAX:
            raise ValueError("Draw field exceeds the C ABI")
        fields = np.delete(draws[:, 3:], 7 - 3, axis=1)
        if (np.any(draws[:, :3] < 0) or np.any(fields < -1) or np.any(draws[:, 7] < FRAME_TEXTURE)
                or np.any(~np.isin(draws[:, 8], _TOPOLOGIES))):
            raise ValueError("Invalid negative draw field or topology")
        draws[clears, 2] = np.where(colours > _INT_MAX, colours - 2**32, colours)
        packed = np.ascontiguousarray(draws, dtype=np.int32)
        return (Draw * len(packed)).from_buffer_copy(packed.tobytes())

    def render(self, r: int, g: int, b: int, draw_list: list[tuple[int, ...]]) -> bool:
        self._guard()
        colour = _floats((r, g, b), (3,))
        draws = self._draw_cache.packed(draw_list, self._draws)
        status = self._dll.tr_render(*map(float, colour), draws, len(draws))
        return self._check(status) == 0

    def capture(self, width: int, height: int, draw_list: list,
                clear: tuple[float, float, float] = (0.12, 0.16, 0.20)) -> np.ndarray:
        """Render without Present; return tightly packed, top-down uint8 RGBA."""
        self._guard()
        width, height = self._dimension(width), self._dimension(height)
        colour = _floats(clear, (3,))
        draws = self._draw_cache.packed(draw_list, self._draws)
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        status = self._dll.tr_capture(width, height, draws, len(draws),
            *map(float, colour), rgba.ctypes.data_as(ct.POINTER(ct.c_ubyte)))
        self._check(status)
        if status != 0:
            raise RendererError(self.last_error() or "Capture skipped: device is not ready", status)
        return rgba

    # --- render targets (Phase 3) -------------------------------------------

    def create_target(self, width, height, cube: bool = False):
        """A8R8G8B8 render target (cube: six width x width faces) with its own
        D24S8 depth; its id binds like any texture id. Contents are lost on a
        device reset, so callers re-render targets every frame."""
        self._guard()
        width, height = self._dimension(width), self._dimension(height)
        return self._check(self._dll.tr_create_target(width, height, int(bool(cube))))

    def render_target(self, target: float, draw_list: list, argb: int = 0xFF000000, face: int = 0) -> bool:
        """Clear a target (or cube face 0..5) to the D3DCOLOR argb, depth 1,
        then draw into it; returns False for a skipped (lost/occluded) frame."""
        self._guard()
        argb = int(argb)
        if not 0 <= argb <= 0xFFFFFFFF:
            raise ValueError("argb must be a 32-bit D3DCOLOR")
        draws = self._draw_cache.packed(draw_list, self._draws)
        return self._check(self._dll.tr_render_target(int(target), int(face), argb, draws, len(draws))) == 0

    def bake_texture(self, target):
        """Copy a 2D target into a new mipmapped texture filtered by D3DX."""
        self._guard()
        return self._check(self._dll.tr_bake_texture(int(target)))

    def read_texture(self, texture, width, height, face: int = 0, level: int = 0):
        """Read a target face or a baked mip level (its size given) as RGBA."""
        self._guard()
        width, height = self._dimension(width), self._dimension(height)
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        self._check(self._dll.tr_read_texture(int(texture), int(face), int(level), width, height,
                                              rgba.ctypes.data_as(ct.POINTER(ct.c_ubyte))))
        return rgba
