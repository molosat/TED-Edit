"""Pure NumPy geometry and texture preparation for the standalone 3D viewer."""

from dataclasses import dataclass

import numpy as np

from .model import MapModel
from .kernel import layer_index_max
from .raster import slot_palette

CELL_SIZE = 20.0
TEXTURE_REPEAT_CELLS = 8.0
TEXTURE_SIZE = 256


class HeightfieldGeometry:
    """Validation and ray bounds for one view's heightfield snapshot.

    Recreate when the model is refreshed, including after in-place edits.
    Keep the source dtype for brush sampling; cache a float64 picking snapshot.
    """
    def __init__(self, heights):
        self.heights = np.asarray(heights)
        self.valid = (self.heights.ndim == 2 and min(self.heights.shape) >= 2
                      and bool(np.isfinite(self.heights).all()))
        self.bounds = None
        if self.valid:
            rows, cols = self.heights.shape
            self.bounds = np.array(((0., 0., float(self.heights.min())-1.),
                ((cols-1)*CELL_SIZE, (rows-1)*CELL_SIZE, float(self.heights.max())+1.)))
            # Ray traversal uses only crossed cells. Build these once per snapshot,
            # alongside validation/bounds, never on each hover.
            self.pick_heights = self.heights.astype(np.float64)
            z = self.pick_heights
            self.cell_max = np.maximum(np.maximum(z[:-1, :-1], z[:-1, 1:]),
                                       np.maximum(z[1:, :-1], z[1:, 1:]))
            self.grid_x = np.arange(1, cols-1)*CELL_SIZE
            self.grid_y = np.arange(1, rows-1)*CELL_SIZE


@dataclass(frozen=True)
class TerrainMesh:
    # Interleaved position xyz, normal xyz, baked light, compact array layer.
    vertices: np.ndarray
    indices: np.ndarray
    corners: np.ndarray
    bounds: np.ndarray  # [minimum xyz, maximum xyz]
    has_light: bool
    flat: bool
    slot_remap: dict[int, int]  # TED slot -> compact texture-array layer


def compact_slot_remap(layers: np.ndarray) -> dict[int, int]:
    """Allocate array layers only for the sorted slots actually in the map."""
    slots = np.asarray(layers)
    maximum = layer_index_max()
    if (not np.issubdtype(slots.dtype, np.integer) or not slots.size
            or np.any((slots < 0) | (slots > maximum))):
        raise ValueError(f"Expected integer slots 0..{maximum}")
    return {int(slot): i for i, slot in enumerate(np.unique(slots))}


def corner_slots(layers: np.ndarray) -> np.ndarray:
    """Cell slots in (bottom-left, bottom-right, top-left, top-right) order.

    'Bottom/top' here mean increasing stored iy, without flipping the grid.
    The result is an RGBA integer texture: four slots per cell. It lets the
    fragment shader blend each cell independently while sharing mesh vertices.
    Singleton axes are repeated so shader lookups remain well-defined.
    """
    slots = np.asarray(layers)
    maximum = layer_index_max()
    if (slots.ndim != 2 or 0 in slots.shape or not np.issubdtype(slots.dtype, np.integer)
            or np.any((slots < 0) | (slots > maximum))):
        raise ValueError(f"Expected a nonempty 2D array of slots 0..{maximum}")
    if slots.shape[0] == 1:
        slots = np.repeat(slots, 2, axis=0)
    if slots.shape[1] == 1:
        slots = np.repeat(slots, 2, axis=1)
    return np.ascontiguousarray(np.stack((slots[:-1, :-1], slots[:-1, 1:],
                                         slots[1:, :-1], slots[1:, 1:]), axis=-1), dtype=np.uint8)


def build_mesh(model: MapModel) -> TerrainMesh:
    """One vertex per sample, two counterclockwise indexed triangles per cell."""
    flat = model.heights is None
    if flat:
        xy = np.array([obj.position[:2] for obj in model.objects], dtype=np.float32).reshape(-1, 2)
        lo = xy.min(axis=0) - CELL_SIZE if len(xy) else np.zeros(2, dtype=np.float32)
        hi = xy.max(axis=0) + CELL_SIZE if len(xy) else np.full(2, 100.0, dtype=np.float32)
        x, y = np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]])
        z = np.zeros((2, 2), dtype=np.float32)
        slots = np.zeros((2, 2), dtype=np.uint8)
        light = np.ones((2, 2), dtype=np.float32)
    else:
        z = np.asarray(model.heights, dtype=np.float32)
        if z.ndim != 2 or 0 in z.shape or not np.isfinite(z).all():
            raise ValueError("Expected a finite nonempty 2D heightfield")
        h, w = z.shape
        x, y = np.meshgrid(np.arange(w) * CELL_SIZE, np.arange(h) * CELL_SIZE)
        slots = np.zeros(z.shape, dtype=np.uint8) if model.layers is None else np.asarray(model.layers)
        if slots.shape != z.shape:
            raise ValueError("Layer slots must match the heightfield shape")
        light = np.ones(z.shape, dtype=np.float32)
        if model.light is not None:
            if model.light.shape != z.shape:
                raise ValueError("Baked light must match the heightfield shape")
            light = np.asarray(model.light, dtype=np.float32) / 255.0
    h, w = z.shape
    remap = compact_slot_remap(slots)
    lookup = np.zeros(layer_index_max() + 1, dtype=np.uint8)
    for slot, array_layer in remap.items():
        lookup[slot] = array_layer
    compact_slots = lookup[slots]
    dx = np.gradient(z, CELL_SIZE, axis=1) if w > 1 else np.zeros_like(z)
    dy = np.gradient(z, CELL_SIZE, axis=0) if h > 1 else np.zeros_like(z)
    normals = np.stack((-dx, -dy, np.ones_like(z)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    positions = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    vertices = np.ascontiguousarray(np.column_stack((positions, normals.reshape(-1, 3),
                                                     light.ravel(), compact_slots.ravel())), dtype=np.float32)
    base = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)).ravel()
    indices = np.ascontiguousarray(np.stack((base, base + 1, base + w,
                                            base + 1, base + w + 1, base + w), axis=-1).ravel(), dtype=np.uint32)
    return TerrainMesh(vertices, indices, corner_slots(compact_slots),
                       np.stack((positions.min(axis=0), positions.max(axis=0))),
                       not flat and model.light is not None, flat, remap)


def mesh_bounds(model: MapModel) -> np.ndarray:
    """build_mesh(model).bounds, [minimum xyz, maximum xyz], without building the
    mesh: a Direct3D 9 stamp needs only the bounds (the camera radius), and building
    the whole mesh cost about 9.5 ms per stamp on a 249 x 249 map. A map without
    heights builds its small flat mesh."""
    if model.heights is None:
        return build_mesh(model).bounds
    heights = np.asarray(model.heights, dtype=np.float32)
    if heights.ndim != 2 or 0 in heights.shape or not np.isfinite(heights).all():
        raise ValueError("Expected a finite nonempty 2D heightfield")
    rows, cols = heights.shape
    return np.array(((0.0, 0.0, float(heights.min())),
                     ((cols - 1) * CELL_SIZE, (rows - 1) * CELL_SIZE, float(heights.max()))))


def sample_height(heights: np.ndarray | None, x: float, y: float) -> float:
    """Bilinear terrain height; out-of-bounds markers use the closest edge."""
    if heights is None:
        return 0.0
    h, w = heights.shape
    gx, gy = np.clip(x / CELL_SIZE, 0, w - 1), np.clip(y / CELL_SIZE, 0, h - 1)
    ix, iy = int(gx), int(gy)
    jx, jy = min(ix + 1, w - 1), min(iy + 1, h - 1)
    tx, ty = gx - ix, gy - iy
    return float((1 - ty) * ((1 - tx) * heights[iy, ix] + tx * heights[iy, jx])
                 + ty * ((1 - tx) * heights[jy, ix] + tx * heights[jy, jx]))


def sample_heights(heights: np.ndarray | None, x, y) -> np.ndarray:
    """Broadcast bilinear samples, with the same arithmetic/edges as sample_height."""
    x, y = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    if heights is None:
        return np.zeros(x.shape, dtype=np.float64)
    h, w = heights.shape
    gx, gy = np.clip(x / CELL_SIZE, 0, w - 1), np.clip(y / CELL_SIZE, 0, h - 1)
    ix, iy = gx.astype(np.intp), gy.astype(np.intp)
    jx, jy = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
    # Scalar NumPy coordinates subtract Python integer indices without dtype
    # promotion; array integer indices would otherwise promote float32 to float64.
    tx, ty = gx - ix.astype(gx.dtype), gy - iy.astype(gy.dtype)
    return ((1 - ty) * ((1 - tx) * heights[iy, ix] + tx * heights[iy, jx])
            + ty * ((1 - tx) * heights[jy, ix] + tx * heights[jy, jx]))


def object_markers(model: MapModel) -> np.ndarray:
    """GL_LINES vertices, position xyz plus RGB; bases follow object Z when present."""
    result = np.empty((len(model.objects) * 2, 6), dtype=np.float32)
    for i, obj in enumerate(model.objects):
        x, y = obj.position[:2]
        z = (obj.position[2] if len(obj.position) > 2 else sample_height(model.heights, x, y)) + 1.0
        colour = (1.0, 0.85, 0.2) if obj.has_team_entry else (0.2, 1.0, 1.0)
        result[2 * i] = (x, y, z, *colour)
        result[2 * i + 1] = (x, y, z + CELL_SIZE, *colour)
    return result


def resize_rgba(image: np.ndarray, size: int = TEXTURE_SIZE) -> np.ndarray:
    """Bilinear resize with pixel-centre coordinates and clamped image edges."""
    src = np.asarray(image)
    if src.ndim != 3 or src.shape[2] != 4 or 0 in src.shape or src.dtype != np.uint8:
        raise ValueError("Expected a nonempty uint8 (h, w, 4) RGBA texture")
    if size < 1:
        raise ValueError("Texture size must be positive")
    h, w = src.shape[:2]
    x = np.clip((np.arange(size) + 0.5) * w / size - 0.5, 0, w - 1)
    y = np.clip((np.arange(size) + 0.5) * h / size - 0.5, 0, h - 1)
    ix, iy = x.astype(int), y.astype(int)
    jx, jy = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
    tx, ty = (x - ix)[None, :, None], (y - iy)[:, None, None]
    top = src[iy[:, None], ix] * (1 - tx) + src[iy[:, None], jx] * tx
    bottom = src[jy[:, None], ix] * (1 - tx) + src[jy[:, None], jx] * tx
    return np.ascontiguousarray(np.rint(top * (1 - ty) + bottom * ty), dtype=np.uint8)


def texture_array(slot_images: dict[int, np.ndarray], size: int = TEXTURE_SIZE,
                  *, slots=None) -> np.ndarray:
    """Resize only used slots in remap order; missing textures use their palette.

    Without a map's slots, use the supplied keys (or slot zero for an empty canvas).
    """
    maximum = layer_index_max()
    if any(isinstance(slot, bool) or not isinstance(slot, (int, np.integer))
           or not 0 <= slot <= maximum for slot in slot_images):
        raise ValueError(f"Texture slots must be in 0..{maximum}")
    used = sorted(slot_images) if slots is None else list(slots)
    if not used:
        used = [0]
    compact_slot_remap(np.asarray(used))
    palette = slot_palette()
    return np.stack([resize_rgba(slot_images.get(i, palette[i].reshape(1, 1, 4)), size)
                     for i in used])
