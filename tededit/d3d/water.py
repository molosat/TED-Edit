"""Water, lava and ice inputs from kernel fields, following pass42 (no Qt, no GPU).

Everything here is float32 where the editor computes in float32. Section
numbers refer to the design notes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .terrain_lighting import _read, current_environment, sph_matrices

MODE_NONE, MODE_WATER, MODE_LAVA, MODE_ICE = 0, 1, 2, 3
MODE_NAMES = {"none": MODE_NONE, "water": MODE_WATER, "lava": MODE_LAVA, "ice": MODE_ICE}
MODE_EFFECTS = {MODE_WATER: "TerrainWater.fx", MODE_LAVA: "TerrainLava.fx", MODE_ICE: "TerrainIce.fx"}
# Water LOD 2 (pass42 section 2): technique t0 of each effect.
WATER_TECHNIQUE = "t0"
BAKED_EFFECT = "TerrainRenderBaked.fx"
BAKED_TECHNIQUE = "t0"
# DECOMPILED FUN_1400b3b00: an empty texture name loads this instead.
EMPTY_TEXTURE = "w_generic_white.tga"
CELL = 20.0
CHUNK_CELLS = 31
CHUNK_SIZE = CELL * CHUNK_CELLS  # 620 world units
# OBSERVED (pass42 section 5): per-frame render target sizes.
REFLECTION_SIZE = 512
CUBE_SIZE = 128
BAKE_SIZE = 256
# DECOMPILED FUN_14012ebc0: bake camera and clear (pass42 section 6).
BAKE_HEIGHT = 1000.0
BAKE_NEAR, BAKE_FAR = 10.0, 2000.0
BAKE_EXTENT = 0.999999
BAKE_CLEAR = (0.6, 0.6, 0.6)
BAKE_AMBIENT = 0.5
# FVF 0xD2 = XYZ | NORMAL | DIFFUSE | SPECULAR, 32 bytes (pass42 section 3).
FVF_WATER = 0xD2
WATER_VERTEX = np.dtype({"names": ["position", "normal", "colour", "specular"],
                         "formats": [("<f4", 3), ("<f4", 3), "<u4", "<u4"],
                         "offsets": [0, 12, 24, 28], "itemsize": 32})
_F = np.float32
_QUARTER_PI = _F(0.7853982)  # DAT_140bde2e0; -DAT_140bde2ec


@dataclass(frozen=True)
class ScrollBank:
    """Size, tilt (radians), velocity and direction (radians): +0x280 or +0x290."""
    size: float = 150.
    tilt: float = 0.
    velocity: float = .05
    direction: float = 0.


@dataclass(frozen=True)
class WaterSettings:
    mode: int
    level: float
    opacity: float
    reflection_distortion: float
    refraction_distortion: float
    colour1: tuple
    colour2: tuple
    bump_high: str
    bump_low: str
    texture2: str
    edge_fade_depth: float
    edge_fade_opacity: float
    bump_bank: ScrollBank
    water_bank: ScrollBank
    sky_colour: tuple
    fallback_opacity: float = 1.0

    @property
    def effect(self) -> str:
        return MODE_EFFECTS[self.mode]

    @property
    def needs_reflection(self) -> bool:
        """FUN_1400fdb80: Water or Ice (with a ReflectionTexture handle)."""
        return self.mode in (MODE_WATER, MODE_ICE)

    @property
    def needs_refraction(self) -> bool:
        """FUN_1400fdbd0: Water only."""
        return self.mode == MODE_WATER

    @property
    def texture_names(self) -> dict[str, str]:
        """Raw texture requests: +0x208, +0x210 and (lava) +0x218."""
        names = {"bump_high": self.bump_high, "bump_low": self.bump_low}
        if self.mode == MODE_LAVA:
            names["texture2"] = self.texture2
        return names


def water_mode(document) -> int:
    """terrain +0x204 as an integer; the kernel surfaces the enum's name."""
    value = _read(document, "terrain.water_render_mode", None, MODE_NONE)
    if isinstance(value, str):
        return MODE_NAMES.get(value.strip().lower(), MODE_NONE)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return MODE_NONE
    return value if value in MODE_EFFECTS else MODE_NONE


def _bank(document, name: str) -> ScrollBank:
    def f(field: str, default: float) -> float:
        return _read(document, f"terrain.{name}_scroll_{field}", None, default)
    return ScrollBank(float(f("size", 150.)), math.radians(f("tilt", 0.)),
                      float(f("velocity", .05)), math.radians(f("direction", 0.)))


def _texture_name(document, field: str, default: str) -> str:
    name = _read(document, f"terrain.{field}", None, default)
    return name if name else EMPTY_TEXTURE


def water_texture_names(document) -> dict:
    """Texture role -> name, without the environment read water_settings needs."""
    mode = water_mode(document)
    if mode == MODE_NONE:
        return {}
    names = {"bump_high": _texture_name(document, "water_bump_high", "W_WaterBump00.tga"),
             "bump_low": _texture_name(document, "water_bump_low", "")}
    if mode == MODE_LAVA:
        names["texture2"] = _texture_name(document, "water_texture_2", "")
    return names


def water_settings(document, env: int | None = None) -> WaterSettings | None:
    """The map's water, lava or ice, or None for render mode None (pass42 section 1).

    Pass the current environment when it is known: reading it costs ~0.5 s.
    """
    mode = water_mode(document)
    if mode == MODE_NONE:
        return None
    if env is None:
        env = current_environment(document)
    def t(name: str, default: float | tuple[float, float, float]) -> float | tuple[float, float, float]:
        return _read(document, "terrain." + name, None, default)
    sky = _read(document, "env.water_sky_color", {"env": env}, (1., 1., 1.))
    return WaterSettings(
        mode, float(t("water_table_height", 0.)), float(t("water_opacity", .5)),
        float(t("water_reflection_distortion", .5)), float(t("water_refraction_distortion", .5)),
        tuple(map(float, t("water_color_1", (1., 1., 1.)))), tuple(map(float, t("water_color_2", (1., 1., 1.)))),
        _texture_name(document, "water_bump_high", "W_WaterBump00.tga"),
        _texture_name(document, "water_bump_low", ""), _texture_name(document, "water_texture_2", ""),
        float(t("water_edge_fade_depth", 10.)), float(t("water_edge_fade_opacity", 0.)),
        _bank(document, "bump"), _bank(document, "water"), tuple(map(float, sky)), float(t("water_fallback_opacity", 1.0)))


# --- constants (pass42 section 4) --------------------------------------------

def _cos_sin(angle: float) -> tuple[float, float]:
    """FUN_140aa2950/2e50, skipped for |angle| below 2**-69 (cos 1, sin angle)."""
    angle = _F(angle)
    if (int(np.array(angle, dtype=np.float32).view(np.uint32)) & 0x7F800000) <= 0x1D000000:
        return _F(1), angle
    return _F(math.cos(angle)), _F(math.sin(angle))


def scroll_texgen(bank: ScrollBank, time: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    """DECOMPILED FUN_1400e5f90: U, V texgen rows from a scroll bank at time."""
    scale = _F(1) / _F(bank.size)
    cos_tilt, sin_tilt = _cos_sin(bank.tilt)
    cos_dir, sin_dir = _cos_sin(bank.direction)
    velocity, time = _F(bank.velocity), _F(time)
    u = np.array((scale * cos_tilt, scale * sin_tilt, 0, velocity * cos_dir * time), dtype=np.float32)
    v = np.array((-0., scale * cos_tilt, 0, velocity * sin_dir * time), dtype=np.float32)
    return u, v


def _turned(bank: ScrollBank, angle: float) -> ScrollBank:
    return ScrollBank(bank.size, bank.tilt, bank.velocity, float(_F(bank.direction) + angle))


def fow_texgen(rows: int, cols: int, cell: float = CELL) -> tuple[np.ndarray, np.ndarray]:
    """OBSERVED m_FOWTexU/V: x / (cols*20), 1 - y / (rows*20) (pass42 section 4.4).

    THEORY: the 1 is computed as extent * (1/extent) in float32, which gives
    the observed 0.99999994 for 311 samples and 1 for 187.
    """
    width, height = _F(cols * cell), _F(rows * cell)
    inv_w, inv_h = _F(1) / width, _F(1) / height
    return (np.array((inv_w, 0, 0, 0), dtype=np.float32),
            np.array((0, -inv_h, 0, height * inv_h), dtype=np.float32))


def _rgb1(rgb: tuple[float, float, float], scale: float = 1.) -> np.ndarray:
    return np.array((*(_F(c) * _F(scale) for c in rgb), 1), dtype=np.float32)


def water_constants(settings: WaterSettings, time: float = 0.0, rows: int = 2, cols: int = 2, lod: int = 2) -> dict[str, np.ndarray]:
    """Vectors the editor sets on the mode's effect each frame (FUN_140101070,
    FUN_140100c90, FUN_140101930), keyed by parameter name."""
    out = {}
    out["m_FOWTexU"], out["m_FOWTexV"] = fow_texgen(rows, cols)
    base_u, base_v = scroll_texgen(settings.bump_bank, time)
    if settings.mode == MODE_WATER:
        out["BaseTexU"], out["BaseTexV"] = base_u, base_v
        out["Bump0TexU"], out["Bump0TexV"] = scroll_texgen(_turned(settings.bump_bank, _QUARTER_PI), time)
        out["Bump1TexU"], out["Bump1TexV"] = scroll_texgen(_turned(settings.bump_bank, -_QUARTER_PI), time)
        out["WaterColor"] = np.array((*settings.colour1, settings.fallback_opacity if lod == 0 else settings.opacity), dtype=np.float32)
        opacity = _F(settings.opacity)
        out["WaterReflectC"] = _rgb1(settings.colour1, opacity)
        out["WaterRefractC"] = _rgb1(settings.colour1, _F(1) - opacity)
        out["ReflectionDistortionScale"] = np.array(
            (_F(settings.reflection_distortion) * _F(.02),) * 2, dtype=np.float32)
        out["RefractionDistortionScale"] = np.array(
            (_F(settings.refraction_distortion) * _F(.02),) * 2, dtype=np.float32)
    elif settings.mode == MODE_LAVA:
        out["BaseTexU"], out["BaseTexV"] = base_u, base_v
        out["CrustTexU"], out["CrustTexV"] = scroll_texgen(settings.water_bank, time)
        out["CrustSpecular"] = _rgb1(settings.colour1)
    elif settings.mode == MODE_ICE:
        out["BaseTexU"], out["BaseTexV"] = base_u, base_v
        out["BumpTexU"], out["BumpTexV"] = scroll_texgen(settings.water_bank, time)
        out["IceDiffuse"] = _rgb1(settings.colour1)
        out["IceReflectionDistortion"] = np.array((settings.reflection_distortion,), dtype=np.float32)
    return out


def water_texture_parameters(mode: int) -> dict[str, str]:
    """Effect texture parameter -> texture role: a texture_names key, or one of
    "reflection", "refraction", "sky_cube" and "fow"."""
    if mode == MODE_WATER:
        return {"Bump0Texture": "bump_high", "Bump1Texture": "bump_high", "ReflectionTexture": "reflection",
                "RefractionTexture": "refraction", "m_skyCubeTexture": "sky_cube", "m_FOWTexture": "fow"}
    if mode == MODE_LAVA:
        return {"BaseTexture": "bump_high", "CrustTexture": "bump_low", "CrustBumpTexture": "texture2",
                "m_FOWTexture": "fow"}
    if mode == MODE_ICE:
        return {"IceTexture": "bump_high", "BumpTexture": "bump_low", "ReflectionTexture": "reflection",
                "m_FOWTexture": "fow"}
    return {}


def d3dcolor(rgb: tuple[float, float, float], alpha: float = 1.) -> int:
    """D3DCOLOR from float RGB by truncation, as the editor's clears (pass42 section 5)."""
    def byte(value: float) -> int:
        return int(_F(min(max(float(value), 0.), 1.)) * _F(255))
    r, g, b = (byte(c) for c in rgb)
    return (byte(alpha) << 24) | (r << 16) | (g << 8) | b


# --- geometry (pass42 section 3) --------------------------------------------

def chunk_counts(shape: tuple[int, int]) -> tuple[int, int]:
    rows, cols = shape
    return (rows - 2) // CHUNK_CELLS + 1, (cols - 2) // CHUNK_CELLS + 1


def edge_alpha(depth: list[float] | np.ndarray, fade_depth: float, fade_opacity: float) -> np.ndarray:
    """OBSERVED on every water vertex of three traces: trunc(255 * lerp)."""
    inverse = _F(1) / _F(fade_depth) if fade_depth else _F(0)
    t = np.clip(np.asarray(depth, dtype=np.float32) * inverse, 0, 1).astype(np.float32)
    value = (_F(fade_opacity) + _F(1 - fade_opacity) * t).astype(np.float32)
    return (np.clip(value, 0, 1) * _F(255)).astype(np.float32).astype(np.uint32)


def hole_vertices(layers: np.ndarray | None, lighting) -> np.ndarray | None:
    """Vertices whose layer slot is a hole layer (layer_hole, record +0x82),
    as a boolean grid, or None when the map has none."""
    hidden = [slot for slot, layer in lighting.layers.items() if layer.hidden]
    if layers is None or not hidden:
        return None
    return np.isin(np.asarray(layers), hidden)


def water_chunk(heights: np.ndarray, level: float, cx: int, cy: int, fade_depth: float = 10., fade_opacity: float = 0.,
                holes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """One chunk's water mesh: (vertices, uint16 indices), or None when no cell
    has a corner below the level or on a hole layer. Cells and used vertices
    are row-major; each cell is (a, a+1, b+1), (a, b+1, b) with b the next row.

    DECOMPILED FUN_14014d1c0 (pass49): a cell is water when any corner's
    height is below the level or that corner's layer slot (the vertex
    record's byte 2) has the hole flag (+0x82), so holes show the water
    plane wherever the terrain is cut away. ``holes`` is hole_vertices'."""
    z = np.asarray(heights, dtype=np.float32)
    rows, cols = z.shape
    level = _F(level)
    r0, c0 = CHUNK_CELLS * cy, CHUNK_CELLS * cx
    r1, c1 = min(r0 + CHUNK_CELLS, rows - 1), min(c0 + CHUNK_CELLS, cols - 1)
    if r1 <= r0 or c1 <= c0:
        return None
    block = z[r0:r1 + 1, c0:c1 + 1]
    corners = np.minimum(np.minimum(block[:-1, :-1], block[:-1, 1:]), np.minimum(block[1:, :-1], block[1:, 1:]))
    cells = corners < level
    if holes is not None:
        hole = np.asarray(holes, dtype=bool)[r0:r1 + 1, c0:c1 + 1]
        cells |= hole[:-1, :-1] | hole[:-1, 1:] | hole[1:, :-1] | hole[1:, 1:]
    if not cells.any():
        return None
    used = np.zeros(block.shape, dtype=bool)
    used[:-1, :-1] |= cells
    used[:-1, 1:] |= cells
    used[1:, :-1] |= cells
    used[1:, 1:] |= cells
    remap = np.full(block.shape, -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    r, c = np.nonzero(used)
    vertices = np.zeros(len(r), dtype=WATER_VERTEX)
    vertices["position"][:, 0] = ((c + c0) * CELL).astype(np.float32)
    vertices["position"][:, 1] = ((r + r0) * CELL).astype(np.float32)
    vertices["position"][:, 2] = level
    vertices["normal"][:, 2] = 1
    alpha = edge_alpha(level - block[used], fade_depth, fade_opacity)
    vertices["colour"] = (alpha << 24) | 0xFFFFFF
    vertices["specular"] = 0xFFFFFFFF
    qr, qc = np.nonzero(cells)
    a, a1 = remap[qr, qc], remap[qr, qc + 1]
    b, b1 = remap[qr + 1, qc], remap[qr + 1, qc + 1]
    indices = np.stack((a, a1, b1, a, b1, b), axis=-1).ravel()
    if len(vertices) > 65536:
        raise ValueError("Water chunk exceeds 16-bit indices")
    return vertices, indices.astype(np.uint16)


def water_chunks(heights: np.ndarray | None, settings: WaterSettings, holes: np.ndarray | None = None,
                 ) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Row-major (cx, cy, vertices, indices) for every chunk with water."""
    if heights is None or min(np.shape(heights)) < 2:
        return []
    out = []
    ny, nx = chunk_counts(np.shape(heights))
    for cy in range(ny):
        for cx in range(nx):
            mesh = water_chunk(heights, settings.level, cx, cy, settings.edge_fade_depth,
                               settings.edge_fade_opacity, holes)
            if mesh is not None:
                out.append((cx, cy, *mesh))
    return out


# --- reflection and refraction cameras (pass42 section 5) ---------------------

def mirror_view(view: np.ndarray, level: float) -> np.ndarray:
    """OBSERVED: the reflection view is the main view mirrored about z = level."""
    mirror = np.diag((1., 1., -1., 1.))
    mirror[3, 2] = 2 * float(level)
    return np.ascontiguousarray(mirror @ np.asarray(view, dtype=np.float64), dtype=np.float32)


def oblique_projection(projection: np.ndarray, view: np.ndarray, level: float) -> np.ndarray:
    """OBSERVED: the main projection with column 2 replaced by the water plane
    in view space, oriented so the eye lies on its negative side.

    The editor's column differs by up to 5e-5 in the normal and 1e-5 relative
    in the distance (camera reconstruction noise, pass42 section 5.3).
    """
    plane = np.linalg.inv(np.asarray(view, dtype=np.float64)) @ np.array((0., 0., 1., -float(level)))
    if plane[3] > 0:
        plane = -plane
    result = np.array(projection, dtype=np.float64)
    result[:, 2] = plane
    return np.ascontiguousarray(result, dtype=np.float32)


def reflection_eye(eye: np.ndarray, level: float) -> np.ndarray:
    return np.array((eye[0], eye[1], 2 * float(level) - eye[2]), dtype=np.float32)


@dataclass
class PassCamera:
    """A camera with fixed matrices, matching EditorCamera's interface."""
    view: np.ndarray
    projection: np.ndarray
    eye: np.ndarray

    def matrices(self, width: int = 1, height: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.eye(4, dtype=np.float32), self.view, self.projection


def reflection_camera(view: np.ndarray, projection: np.ndarray, eye: np.ndarray, level: float) -> PassCamera:
    mirrored = mirror_view(view, level)
    return PassCamera(mirrored, oblique_projection(projection, mirrored, level), reflection_eye(eye, level))


def refraction_camera(view: np.ndarray, projection: np.ndarray, eye: np.ndarray, level: float) -> PassCamera:
    return PassCamera(np.asarray(view, dtype=np.float32), oblique_projection(projection, view, level),
                      np.asarray(eye, dtype=np.float32))


# --- chunk bake (pass42 section 6) -------------------------------------------

def baked_texgen(cx: int, cy: int) -> tuple[np.ndarray, np.ndarray]:
    """OBSERVED diffuseTexU/V of TerrainRenderBaked: the chunk's 620-unit square."""
    inv = _F(1) / _F(CHUNK_SIZE)
    x0, y0 = _F(cx * CHUNK_SIZE), _F(cy * CHUNK_SIZE)
    return (np.array((inv, 0, 0, -(x0 * inv)), dtype=np.float32),
            np.array((0, -inv, 0, (y0 + _F(CHUNK_SIZE)) * inv), dtype=np.float32))


def ortho_off_center_rh(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    """D3DXMatrixOrthoOffCenterRH."""
    return np.array(((2 / (right - left), 0, 0, 0), (0, 2 / (top - bottom), 0, 0),
                     (0, 0, 1 / (near - far), 0),
                     ((left + right) / (left - right), (top + bottom) / (bottom - top), near / (near - far), 1)),
                    dtype=np.float32)


def bake_camera(heights: np.ndarray, cx: int, cy: int) -> PassCamera:
    """DECOMPILED FUN_14012ebc0: top-down orthographic camera 1000 above the
    chunk's height centre, near 10, far 2000, 0.999999 of the half extents."""
    z = np.asarray(heights, dtype=np.float32)
    rows = np.minimum(CHUNK_CELLS * cy + np.arange(CHUNK_CELLS + 1), z.shape[0] - 1)
    cols = np.minimum(CHUNK_CELLS * cx + np.arange(CHUNK_CELLS + 1), z.shape[1] - 1)
    block = z[rows[:, None], cols]
    return _bake_camera(cx, cy, float(block.min()), float(block.max()))


def chunk_extents(heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lowest, highest) heights per chunk, each (rows, columns) of chunks:
    the 32x32 vertex block bake_camera reads, clamped at the map's edge, for
    every chunk in one pass."""
    z = np.ascontiguousarray(heights, dtype=np.float32)
    ny, nx = chunk_counts(z.shape)
    padded = np.pad(z, ((0, ny * CHUNK_CELLS + 1 - z.shape[0]), (0, nx * CHUNK_CELLS + 1 - z.shape[1])), mode="edge")
    s0, s1 = padded.strides
    blocks = np.lib.stride_tricks.as_strided(padded, (ny, nx, CHUNK_CELLS + 1, CHUNK_CELLS + 1),
                                             (CHUNK_CELLS * s0, CHUNK_CELLS * s1, s0, s1), writeable=False)
    return blocks.min(axis=(2, 3)), blocks.max(axis=(2, 3))


# (cx, cy, lowest, highest) -> its bake camera: a bake after a texture
# change, or of a chunk an edit left alone, finds its camera here.
_BAKE_CAMERAS = {}
_BAKE_CAMERAS_SIZE = 4096
_BAKE_PROJECTION = None


def bake_cameras(heights: np.ndarray, keys: list) -> dict:
    """{(cx, cy): bake_camera(heights, cx, cy)} for the chunks ``keys``."""
    keys = list(keys)
    if not keys:
        return {}
    lowest, highest = chunk_extents(heights)
    return {(cx, cy): _bake_camera(cx, cy, float(lowest[cy, cx]), float(highest[cy, cx])) for cx, cy in keys}


def _bake_camera(cx: int, cy: int, lowest: float, highest: float) -> PassCamera:
    global _BAKE_PROJECTION
    from .camera import look_at_rh
    key = (cx, cy, lowest, highest)
    camera = _BAKE_CAMERAS.get(key)
    if camera is not None:
        return camera
    if _BAKE_PROJECTION is None:
        half = CHUNK_SIZE / 2 * BAKE_EXTENT
        _BAKE_PROJECTION = ortho_off_center_rh(-half, half, -half, half, BAKE_NEAR, BAKE_FAR)
        _BAKE_PROJECTION.flags.writeable = False
    centre = np.array(((cx + .5) * CHUNK_SIZE, (cy + .5) * CHUNK_SIZE, (lowest + highest) / 2), dtype=np.float64)
    eye = centre + (0, 0, BAKE_HEIGHT)
    view, eye = look_at_rh(eye, centre, (0, 1, 0)), eye.astype(np.float32)
    view.flags.writeable = eye.flags.writeable = False   # shared by every bake of this chunk
    if len(_BAKE_CAMERAS) >= _BAKE_CAMERAS_SIZE:
        _BAKE_CAMERAS.clear()
    camera = _BAKE_CAMERAS[key] = PassCamera(view, _BAKE_PROJECTION, eye)
    return camera


def bake_lighting() -> dict[str, np.ndarray]:
    """DECOMPILED: the bake's light context is ambient 0.5 with zero lights."""
    zero = np.zeros(4, dtype=np.float32)
    sph = sph_matrices([], (BAKE_AMBIENT,) * 3)
    return {"m_sphFill": sph, "m_sphAll": sph, "m_light0Diffuse": zero, "m_light0Specular": zero}
