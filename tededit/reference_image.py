"""The reference image (Phase 8 X8, P8-D4), Qt-free: its placement as the
sidecar records it, its world corners, the fit to a map, the map
transforms, the draped 3D mesh and the texture the 3D views upload.

A placement is the image's centre (x, y) in world units, ``scale`` world
units per source pixel, ``rotation`` degrees counter-clockwise in
[-360, 360] and ``opacity`` in [0, 1]. At rotation 0 the image's top row
lies toward +y (north), as M7 orients images. ``width`` and ``height`` are
the source's pixel size when it was placed: a file whose size changed is
drawn stretched to the recorded rectangle.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace

import numpy as np

REFERENCE_FORMAT = 1
REFERENCE_UNREADABLE = ("This map's reference image record was written by a newer TED-Edit or cannot be read; "
                        "it is kept as it is and cannot be changed")
MAX_SOURCE_PIXELS = 8192 * 8192
DISPLAY_MAX_SIDE = 4096          # the 2D pixmap
TEXTURE_MAX_SIDE = 2048          # the 3D textures
DRAPE_LIFT = 0.4                 # the depth bias: the drape is the terrain surface raised this much
# The drape's quads are corners (0,0) (1,0) (1,1) (0,1) of a cell; each view
# splits them along its own terrain's diagonal (terrain_surface), so the
# drape is exactly the surface it draws.
CELL = 20.0
KEYS = ("format", "path", "width", "height", "x", "y", "scale", "rotation", "opacity", "locked")


@dataclass(frozen=True)
class Placement:
    path: str
    width: int
    height: int
    x: float
    y: float
    scale: float
    rotation: float
    opacity: float
    locked: bool


def placement_to_json(p: Placement) -> dict:
    return {"format": REFERENCE_FORMAT, "path": p.path, "width": p.width, "height": p.height,
            "x": p.x, "y": p.y, "scale": p.scale, "rotation": p.rotation, "opacity": p.opacity,
            "locked": p.locked}


def _int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def placement_from_json(value) -> Placement | None:
    """The placement, or None when any value lacks its type or range, a key
    is unknown or the format is newer (the section is then kept verbatim)."""
    if not isinstance(value, dict) or set(value) != set(KEYS):
        return None
    version = value["format"]
    if not (_int(version) and 1 <= version <= REFERENCE_FORMAT):
        return None
    path, width, height = value["path"], value["width"], value["height"]
    if not (isinstance(path, str) and path and _int(width) and _int(height) and width >= 1 and height >= 1):
        return None
    numbers = [value[key] for key in ("x", "y", "scale", "rotation", "opacity")]
    if not all(_number(n) for n in numbers) or not isinstance(value["locked"], bool):
        return None
    x, y, scale, rotation, opacity = numbers
    if not (scale > 0 and -360 <= rotation <= 360 and 0 <= opacity <= 1):
        return None
    return Placement(path, width, height, x, y, scale, rotation, opacity, value["locked"])


def _axes(p: Placement):
    """The image's right (+u) and down (+v) unit vectors in world units."""
    theta = math.radians(p.rotation)
    c, s = math.cos(theta), math.sin(theta)
    return np.array((c, s)), np.array((s, -c))


def corners(p: Placement) -> np.ndarray:
    """(4, 2) world corners: top-left, top-right, bottom-right, bottom-left."""
    right, down = _axes(p)
    half_w, half_h = p.width * p.scale / 2, p.height * p.scale / 2
    centre = np.array((p.x, p.y), dtype=np.float64)
    return np.array([centre - right * half_w - down * half_h, centre + right * half_w - down * half_h,
                     centre + right * half_w + down * half_h, centre - right * half_w + down * half_h])


def uv_of(p: Placement, x, y):
    """(u, v) of world (x, y): 0..1 across the image, v = 0 on the top row."""
    right, down = _axes(p)
    dx, dy = np.asarray(x, np.float64) - p.x, np.asarray(y, np.float64) - p.y
    u = (dx * right[0] + dy * right[1]) / (p.width * p.scale) + 0.5
    v = (dx * down[0] + dy * down[1]) / (p.height * p.scale) + 0.5
    return u, v


def fit(width, height, shape) -> tuple[float, float, float]:
    """(x, y, scale): the image centred on a ``shape`` (rows, cols) map and
    as large as fits inside it."""
    rows, cols = shape
    world_w, world_h = (cols - 1) * CELL, (rows - 1) * CELL
    return world_w / 2, world_h / 2, min(world_w / width, world_h / height)


def normal_rotation(angle) -> float:
    angle = float(angle)
    while angle > 360:
        angle -= 360
    while angle < -360:
        angle += 360
    return angle


def moved(p: Placement, kind, *, dx=0, dy=0, angle=0.0, old_shape) -> Placement:
    """The placement after a whole-map transform, as protect regions move:
    Shift translates by (dx*20, dy*20); Rotate turns the centre about the
    grid centre and adds the angle; everything else keeps it."""
    if kind == "shift":
        return replace(p, x=p.x + dx * CELL, y=p.y + dy * CELL)
    if kind == "rotate":
        from .sidecar import rotate_point
        cx = old_shape[0] * CELL / 2
        theta = math.radians(angle)
        x, y = rotate_point(p.x, p.y, cx, math.cos(theta), math.sin(theta))
        return replace(p, x=x, y=y, rotation=normal_rotation(p.rotation + angle))
    return p


def off_grid(p: Placement, shape) -> bool:
    """True when the image lies wholly outside a ``shape`` (rows, cols) map."""
    rows, cols = shape
    points = corners(p)
    low, high = points.min(axis=0), points.max(axis=0)
    return bool(high[0] < 0 or high[1] < 0 or low[0] > (cols - 1) * CELL or low[1] > (rows - 1) * CELL)


def drape(world_heights, p: Placement, *, lift=DRAPE_LIFT):
    """(float32 (n, 5) x, y, z, u, v vertices, uint32 (m, 4) quads): every
    grid vertex over the image's bounding box at full resolution (no stride,
    so no peak is cut under), each at its ground height plus ``lift``, and
    one quad per cell whose (u, v) box meets [0, 1]^2, corners (0,0) (1,0)
    (1,1) (0,1). The views split the quads with ``triangles`` along their
    own terrain diagonal and discard what falls outside the image."""
    heights = np.asarray(world_heights, dtype=np.float64)
    rows, cols = heights.shape
    empty = np.zeros((0, 5), np.float32), np.zeros((0, 4), np.uint32)
    points = corners(p)
    low, high = points.min(axis=0) / CELL, points.max(axis=0) / CELL
    i0, j0 = max(0, math.floor(low[0])), max(0, math.floor(low[1]))
    i1, j1 = min(cols - 1, math.ceil(high[0])), min(rows - 1, math.ceil(high[1]))
    if i1 <= i0 or j1 <= j0:
        return empty
    xs, ys = np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)
    gi, gj = np.meshgrid(xs, ys)                       # (len(ys), len(xs))
    x, y = gi * CELL, gj * CELL
    u, v = uv_of(p, x, y)
    vertices = np.stack((x, y, heights[gj, gi] + lift, u, v), axis=-1).reshape(-1, 5).astype(np.float32)
    nx = len(xs)
    a = (np.arange(len(ys) - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).reshape(-1)
    quads = np.stack((a, a + 1, a + nx + 1, a + nx), axis=1)
    qu, qv = u.reshape(-1)[quads], v.reshape(-1)[quads]
    keep = (qu.max(axis=1) >= 0) & (qu.min(axis=1) <= 1) & (qv.max(axis=1) >= 0) & (qv.min(axis=1) <= 1)
    if keep.all():                                     # the whole box (the usual unrotated case)
        return vertices, quads.astype(np.uint32)
    quads = quads[keep]
    if not len(quads):
        return empty
    used = np.zeros(len(vertices), bool)               # a mask, not np.unique: no sort
    used[quads.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    return np.ascontiguousarray(vertices[used]), remap[quads].astype(np.uint32)


def _power_of_two(n):
    return 1 << max(0, int(n) - 1).bit_length()


def padded(rgba):
    """(canvas, (su, ou, sv, ov)): ``rgba`` (h, w, 4) at (1, 1) on a clear
    power-of-two canvas at least two texels larger each way, and the map
    from image (u, v) to canvas coordinates, u' = ou + su * u. With CLAMP
    addressing every coordinate outside [0, 1] samples a clear texel."""
    rgba = np.asarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    ch, cw = _power_of_two(h + 2), _power_of_two(w + 2)
    canvas = np.zeros((ch, cw, 4), np.uint8)
    canvas[1:h + 1, 1:w + 1] = rgba
    return canvas, (w / cw, 1 / cw, h / ch, 1 / ch)


def tga_bytes(rgba) -> bytes:
    """Uncompressed top-origin 32-bit BGRA TGA bytes of ``rgba`` (h, w, 4),
    as scene.solid_texture writes one pixel, for Renderer.load_texture."""
    rgba = np.asarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, w, h, 32, 0x28)
    return header + np.ascontiguousarray(rgba[..., [2, 1, 0, 3]]).tobytes()
