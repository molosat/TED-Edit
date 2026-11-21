"""Pure NumPy brush steps in the stored grid frame (20 world units/sample).

Weights are normalized geometry; strength is a world-height amount for
raise/lower/noise and a [0, 1] blend (saturated at 1) for smooth/flatten/set.
Paint uses geometric weight > 0.5. Brush boundaries have zero weight for
every falloff, including constant, so adjacent windows do not double-paint.
"""

from dataclasses import dataclass
from collections import deque
import math

import numpy as np
from .original_brushes import TED_EDIT_STYLE

from .kernel import layer_index_max

CELL_WORLD_UNITS = 20.0


class BrushRefused(ValueError):
    def __init__(self, error_class, message):
        super().__init__(message)
        self.error_class = error_class


@dataclass(frozen=True, eq=False)
class BrushTip:
    """A brush image (Phase 8 X7): float32 values in [0, 1], top row first,
    at most TIP_MAX_SIDE per side (raster_import.tip_from). Compared by
    identity: one load is one tip."""
    values: np.ndarray
    name: str


@dataclass(frozen=True)
class Brush:
    shape: str = "circle"
    radius: float = 100.0
    strength: float = 1.0
    falloff: str = "smooth"
    # The brush image for the height brushes (X7): it replaces the shape and
    # the falloff; tip_angle turns it counter-clockwise, in degrees.
    tip: BrushTip | None = None
    tip_angle: float = 0.0
    original_style: str = TED_EDIT_STYLE

    def __post_init__(self):
        if self.tip is not None and not isinstance(self.tip, BrushTip):
            raise ValueError("tip must be a BrushTip")
        if not math.isfinite(self.tip_angle):
            raise ValueError("tip_angle must be finite")
        if self.shape not in ("circle", "square"):
            raise ValueError("shape must be circle or square")
        if self.falloff not in ("constant", "linear", "smooth", "spherical"):
            raise ValueError("unknown falloff")
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("radius must be positive and finite")
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("strength must be nonnegative and finite")


def tip_weights(brush: Brush, centre_world, width: int, height: int):
    """The brush image's stamp (X7): the bilinear sample of ``brush.tip`` at
    each vertex's place in the square of half-size ``radius`` turned
    counter-clockwise by ``tip_angle`` (the image's top toward +y at 0); 0
    outside the square. Rows then columns, clipped, float32."""
    x, y = centre_world
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("brush centre must be finite")
    if width < 0 or height < 0:
        raise ValueError("negative grid size")
    radius = brush.radius
    reach = radius * math.sqrt(2.0)
    c0 = max(0, min(width, math.ceil((x-reach) / CELL_WORLD_UNITS)))
    c1 = max(c0, min(width, math.floor((x+reach) / CELL_WORLD_UNITS)+1))
    r0 = max(0, min(height, math.ceil((y-reach) / CELL_WORLD_UNITS)))
    r1 = max(r0, min(height, math.floor((y+reach) / CELL_WORLD_UNITS)+1))
    dx = (np.arange(c0, c1, dtype=np.float64)*CELL_WORLD_UNITS-x)[None, :]
    dy = (np.arange(r0, r1, dtype=np.float64)*CELL_WORLD_UNITS-y)[:, None]
    angle = math.radians(brush.tip_angle)
    cos, sin = math.cos(angle), math.sin(angle)
    u = (dx*cos + dy*sin) / radius
    v = (dy*cos - dx*sin) / radius
    inside = (np.abs(u) <= 1.0 + 1e-9) & (np.abs(v) <= 1.0 + 1e-9)
    values = brush.tip.values
    rows_n, cols_n = values.shape
    col = np.clip((np.clip(u, -1.0, 1.0)+1.0) / 2.0 * (cols_n-1), 0.0, cols_n-1)
    row = np.clip((1.0-(np.clip(v, -1.0, 1.0)+1.0) / 2.0) * (rows_n-1), 0.0, rows_n-1)
    c_lo = np.floor(col).astype(np.intp)
    r_lo = np.floor(row).astype(np.intp)
    c_hi = np.minimum(c_lo+1, cols_n-1)
    r_hi = np.minimum(r_lo+1, rows_n-1)
    fc, fr = col-c_lo, row-r_lo
    top = values[r_lo, c_lo] + (values[r_lo, c_hi]-values[r_lo, c_lo])*fc
    bottom = values[r_hi, c_lo] + (values[r_hi, c_hi]-values[r_hi, c_lo])*fc
    w = np.where(inside, top + (bottom-top)*fr, 0.0)
    return slice(r0, r1), slice(c0, c1), w.astype(np.float32)


def weights(brush: Brush, centre_world, width: int, height: int):
    """Return only the clipped brush bounding window, rows then columns."""
    from .original_brushes import MASK_ROWS, mask_weights
    if brush.original_style in MASK_ROWS:
        return mask_weights(brush.original_style, centre_world, width, height)
    if brush.tip is not None:
        return tip_weights(brush, centre_world, width, height)
    x, y = centre_world
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("brush centre must be finite")
    if width < 0 or height < 0:
        raise ValueError("negative grid size")
    radius = brush.radius
    c0 = max(0, min(width, math.ceil((x-radius) / CELL_WORLD_UNITS)))
    c1 = max(c0, min(width, math.floor((x+radius) / CELL_WORLD_UNITS)+1))
    r0 = max(0, min(height, math.ceil((y-radius) / CELL_WORLD_UNITS)))
    r1 = max(r0, min(height, math.floor((y+radius) / CELL_WORLD_UNITS)+1))
    dx = np.abs(np.arange(c0, c1, dtype=np.float64)*CELL_WORLD_UNITS-x)[None, :]
    dy = np.abs(np.arange(r0, r1, dtype=np.float64)*CELL_WORLD_UNITS-y)[:, None]
    distance = np.hypot(dx, dy) if brush.shape == "circle" else np.maximum(dx, dy)
    t = np.clip(1-distance/radius, 0, 1)
    if brush.falloff == "constant":
        w = (distance < radius).astype(np.float64)
    elif brush.falloff == "linear":
        w = t
    elif brush.falloff == "smooth":
        w = t*t*(3-2*t)
    else:
        w = np.sqrt(np.clip(1-(distance/radius)**2, 0, 1))
    return slice(r0, r1), slice(c0, c1), w.astype(np.float32)


def mirrored_stamp(brush: Brush, centre_world, width: int, height: int, mode: str):
    """A stamp and its live-mirror images (Phase 7 W4): (rows, cols, weight,
    canonical) over the union window. Each image's weights are the stamp's,
    remapped vertex for vertex, and they combine by maximum, so the axis
    band never gets double strength (P7-K2). ``canonical`` is (ix, iy) of
    the source vertex each union vertex takes its weight from (ties go to
    the smallest, so the choice mirrors too): Noise samples its field there.
    """
    from . import symmetry
    rows, cols, w = weights(brush, centre_world, width, height)
    if mode == "Off" or not w.size:
        return rows, cols, w, None
    ix = np.broadcast_to(np.arange(cols.start, cols.stop, dtype=np.int64)[None, :], w.shape)
    iy = np.broadcast_to(np.arange(rows.start, rows.stop, dtype=np.int64)[:, None], w.shape)
    windows = symmetry.mirrored_windows(mode, rows, cols, (w, ix, iy), width, height)
    union_rows, union_cols = symmetry.union(windows)
    shape = (union_rows.stop - union_rows.start, union_cols.stop - union_cols.start)
    weight = np.zeros(shape, np.float32)
    canon_x = np.broadcast_to(np.arange(union_cols.start, union_cols.stop, dtype=np.int64)[None, :], shape).copy()
    canon_y = np.broadcast_to(np.arange(union_rows.start, union_rows.stop, dtype=np.int64)[:, None], shape).copy()
    assigned = np.zeros(shape, bool)
    for r, c, (iw, jx, jy) in windows:
        at = (slice(r.start - union_rows.start, r.stop - union_rows.start),
              slice(c.start - union_cols.start, c.stop - union_cols.start))
        old, ox, oy, seen = weight[at], canon_x[at], canon_y[at], assigned[at]
        smaller = (jy < oy) | ((jy == oy) & (jx < ox))
        take = (iw > old) | ((iw == old) & (iw > 0) & (~seen | smaller))
        weight[at] = np.where(take, iw, old)
        canon_x[at] = np.where(take, jx, ox)
        canon_y[at] = np.where(take, jy, oy)
        assigned[at] = seen | (iw > 0)
    return union_rows, union_cols, weight, (canon_x, canon_y)


def mirrored_window(brush: Brush, centre_world, width: int, height: int, mode: str):
    """(rows, cols, weight): the union window of a stamp and its mirrored
    images with the weights combined by maximum per vertex."""
    rows, cols, weight, _canonical = mirrored_stamp(brush, centre_world, width, height, mode)
    return rows, cols, weight


def _window(document, brush, centre_world, plane="heights", window=None):
    if getattr(document, plane) is None:
        raise BrushRefused("plane-unavailable", f"{plane} is not readable on this map")
    if window is not None:
        return window
    return weights(brush, centre_world, document.width, document.height)


def _height_step(document, brush, rows, columns, w, target, label):
    old = document.heights[rows, columns]
    # The original editor truncates heights when converting to stored samples.
    rounded = np.trunc(target) if brush.original_style != TED_EDIT_STYLE else np.rint(target)
    selected = w > 0
    clamps = int(np.count_nonzero(selected & ((rounded < -32768) | (rounded > 32767))))
    new = np.where(selected, np.clip(rounded, -32768, 32767), old).astype(np.int16)
    return document._apply_plane("heights", rows, columns, new, label=label, clamps=clamps)


def raise_height(document, brush: Brush, centre_world, *, window=None):
    r, c, w = _window(document, brush, centre_world, window=window)
    target = document.heights[r, c].astype(np.float64) + w.astype(np.float64)*brush.strength/document.height_scale
    return _height_step(document, brush, r, c, w, target, "Raise")


def water_floor(table_raw) -> int:
    """The water table in raw units as the one stored height Lower stops at
    and mark_water compares with: the lowest int16 sample at or above it."""
    return int(math.ceil(float(table_raw) - 1e-9))


def lower_height(document, brush: Brush, centre_world, *, window=None, floor=None):
    """``floor`` (raw height units; Lower respects water, X1): no vertex is
    lowered below it, and one already below stays where it is. The floor is
    quantised by ``water_floor``, as mark_water quantises it."""
    r, c, w = _window(document, brush, centre_world, window=window)
    old = document.heights[r, c].astype(np.float64)
    target = old - w.astype(np.float64)*brush.strength/document.height_scale
    if floor is not None:
        target = np.maximum(target, np.minimum(old, float(water_floor(floor))))
    return _height_step(document, brush, r, c, w, target, "Lower")


def mark_water(document, rows, cols, weight, floor_raw, code=0x20):
    """Lower respects water (X1): the Water code at the window's vertices
    with weight > 0 whose height is at or below the water table, as an
    explicit passability write (P7-D6). Returns the cells changed."""
    if document.passability is None:
        return 0
    at_floor = (np.asarray(weight) > 0) & (document.heights[rows, cols] <= water_floor(floor_raw))
    if not at_floor.any():
        return 0
    new = np.where(at_floor, code, document.passability[rows, cols]).astype(document.passability.dtype)
    return document._apply_plane("passability", rows, cols, new, label="Lower")


def smooth(document, brush: Brush, centre_world, *, window=None):
    r, c, w = _window(document, brush, centre_world, window=window)
    if not w.size:
        return 0
    # A one-sample halo supplies neighbours outside the brush, without writing
    # them. Missing neighbours at the map border contribute neither sum nor count.
    halo = document.heights[max(0, r.start-1):min(document.height, r.stop+1),
                            max(0, c.start-1):min(document.width, c.stop+1)].astype(np.float64)
    padded = np.pad(halo, 1)
    valid = np.pad(np.ones_like(halo), 1)
    total, count = np.zeros_like(halo), np.zeros_like(halo)
    for dy in range(3):
        for dx in range(3):
            total += padded[dy:dy+halo.shape[0], dx:dx+halo.shape[1]]
            count += valid[dy:dy+halo.shape[0], dx:dx+halo.shape[1]]
    y0, x0 = int(r.start > 0), int(c.start > 0)
    mean = (total/count)[y0:y0+w.shape[0], x0:x0+w.shape[1]]
    old = document.heights[r, c].astype(np.float64)
    target = old + (mean-old)*np.clip(w.astype(np.float64)*brush.strength, 0, 1)
    return _height_step(document, brush, r, c, w, target, "Smooth")


def set_height(document, brush: Brush, centre_world, target: float, *, window=None):
    if not math.isfinite(target):
        raise ValueError("target height must be finite")
    r, c, w = _window(document, brush, centre_world, window=window)
    old = document.heights[r, c].astype(np.float64)
    target_plane = old + (target/document.height_scale-old)*np.clip(w.astype(np.float64)*brush.strength, 0, 1)
    return _height_step(document, brush, r, c, w, target_plane, "Set height")


def flatten(document, brush: Brush, centre_world, *, window=None):
    _window(document, brush, centre_world, window=window)
    x, y = centre_world
    ix, iy = round(x/CELL_WORLD_UNITS), round(y/CELL_WORLD_UNITS)
    stroke = document.history.stroke
    if stroke is not None and stroke.flatten_height is not None:
        target = stroke.flatten_height
    else:
        if not (0 <= ix < document.width and 0 <= iy < document.height):
            raise BrushRefused("invalid-grid-index", "flatten start is outside the map")
        target = float(document.heights[iy, ix])*document.height_scale
        if stroke is not None:
            stroke.flatten_height = target
    return set_height(document, brush, centre_world, target, window=window)


def _value_noise(rows, columns, seed, canonical=None):
    """Smooth interpolated lattice values, independent of window or step order.
    ``canonical`` (ix, iy arrays of the window's shape) samples the field at
    those vertices instead (a mirrored stamp's source vertices)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("noise seed must be an integer")
    if canonical is None:
        x = np.arange(columns.start, columns.stop, dtype=np.float64)[None, :]/4
        y = np.arange(rows.start, rows.stop, dtype=np.float64)[:, None]/4
    else:
        x = np.asarray(canonical[0], dtype=np.float64)/4
        y = np.asarray(canonical[1], dtype=np.float64)/4
    ix, iy = np.floor(x).astype(np.uint64), np.floor(y).astype(np.uint64)
    tx, ty = x-np.floor(x), y-np.floor(y)
    tx, ty = tx*tx*(3-2*tx), ty*ty*(3-2*ty)

    def lattice(dx, dy):
        h = ((ix+dx)*np.uint64(0x1F123BB5)) ^ ((iy+dy)*np.uint64(0x5F356495)) ^ np.uint64(seed & 0xFFFFFFFF)
        h = ((h ^ (h >> np.uint64(16)))*np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
        h = ((h ^ (h >> np.uint64(16)))*np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
        h ^= h >> np.uint64(16)
        return h.astype(np.float64)/0xFFFFFFFF*2-1

    a = lattice(0, 0)*(1-tx)+lattice(1, 0)*tx
    b = lattice(0, 1)*(1-tx)+lattice(1, 1)*tx
    return a*(1-ty)+b*ty


def noise(document, brush: Brush, centre_world, *, seed: int = 0, window=None, canonical=None):
    r, c, w = _window(document, brush, centre_world, window=window)
    old = document.heights[r, c].astype(np.float64)
    target = old + _value_noise(r, c, seed, canonical)*w*brush.strength/document.height_scale
    return _height_step(document, brush, r, c, w, target, "Noise")


def terrace_levels(step, jitter, rng, height_scale):
    """The Terrace levels (X1): ``(k0, offsets)`` for every level index k
    covering the int16 world range plus one level each side. Level k is at
    ``k * step + offsets[k - k0]``; each offset is ``(u - 0.5) * jitter *
    step`` from the seeded stream ``rng``, so one seed gives the same levels
    to every stroke and process."""
    if not math.isfinite(step) or step <= 0:
        raise ValueError("terrace step must be positive and finite")
    low, high = -32768 * float(height_scale), 32767 * float(height_scale)
    k0 = math.floor(low / step) - 1
    k1 = math.ceil(high / step) + 1
    u = rng.random(k1 - k0 + 1)
    return k0, (u - 0.5) * float(jitter) * float(step)


def terrace(document, brush: Brush, centre_world, *, levels, step, corner, window=None):
    """Pull heights toward the nearest terrace level (X1). ``corner`` 0 makes
    sharp steps; toward 1 the outer fraction of each step blends back to
    the original height (a sloped edge)."""
    r, c, w = _window(document, brush, centre_world, window=window)
    if not w.size:
        return 0
    k0, offsets = levels
    scale = float(document.height_scale)
    old = document.heights[r, c].astype(np.float64)
    h = old * scale
    base = np.floor(h / step).astype(np.int64)
    best, distance = None, None
    for dk in (-1, 0, 1, 2):
        k = base + dk
        level = k * step + offsets[np.clip(k - k0, 0, len(offsets) - 1)]
        d = np.abs(h - level)
        if best is None:
            best, distance = level, d
        else:
            closer = d < distance
            best, distance = np.where(closer, level, best), np.where(closer, d, distance)
    f = np.minimum(distance / (step / 2), 1.0)
    if corner > 0:
        t = np.clip((f - (1 - corner)) / corner, 0.0, 1.0)
        s = t * t * (3 - 2 * t)
    else:
        s = 0.0
    target = (best + (h - best) * s) / scale
    new = old + (target - old) * np.clip(w.astype(np.float64) * brush.strength, 0, 1)
    return _height_step(document, brush, r, c, w, new, "Terrace")


def paint_texture_slot(document, brush: Brush, centre_world, slot: int, *, window=None):
    maximum = layer_index_max()
    if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot <= maximum:
        raise BrushRefused("layer-slot-out-of-range", f"texture slot must be an integer in [0, {maximum}]")
    if slot >= len(document.layer_names) or not document.layer_names[slot]:
        raise BrushRefused("layer-slot-empty", f"texture slot {slot} has no texture name")
    r, c, w = _window(document, brush, centre_world, "layers", window)
    new = np.where(w > 0.5, slot, document.layers[r, c]).astype(np.uint8)
    return document._apply_plane("layers", r, c, new, label="Paint texture")


def paint_passability(document, brush: Brush, centre_world, code: int, *, window=None):
    if isinstance(code, bool) or not isinstance(code, int) or code not in document.known_codes:
        raise BrushRefused("invalid-passability-code", "only kernel KNOWN_CODES are authorable")
    r, c, w = _window(document, brush, centre_world, "passability", window)
    new = np.where(w > 0.5, code, document.passability[r, c]).astype(np.uint16)
    return document._apply_plane("passability", r, c, new, label="Paint passability")


def fill_window(document, window, plane, value, *, label):
    """Write ``value`` to ``plane`` wherever ``window.weight > 0``: the polygon
    fills (X2). Validated as the paint brushes validate; one plane write
    through the protection hook. Returns the changed vertex count."""
    if plane == "layers":
        maximum = layer_index_max()
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
            raise BrushRefused("layer-slot-out-of-range", f"texture slot must be an integer in [0, {maximum}]")
        if value >= len(document.layer_names) or not document.layer_names[value]:
            raise BrushRefused("layer-slot-empty", f"texture slot {value} has no texture name")
    elif plane == "passability":
        if isinstance(value, bool) or not isinstance(value, int) or value not in document.known_codes:
            raise BrushRefused("invalid-passability-code", "only kernel KNOWN_CODES are authorable")
    else:
        raise ValueError(f"fill_window writes layers or passability, not {plane}")
    current = getattr(document, plane)
    if current is None:
        raise BrushRefused("plane-unavailable", f"{plane} is not readable on this map")
    old = current[window.rows, window.cols]
    new = np.where(window.weight > 0, value, old).astype(old.dtype)
    return document._apply_plane(plane, window.rows, window.cols, new, label=label)


def flood_fill_layer(document, cell, slot, *, mirrored=(), allowed=None):
    """Fill the 4-connected region of the clicked cell's slot with ``slot``.
    ``mirrored`` (live mirror, W4) adds the click's images as seeds: each
    floods its own region of the unfilled plane, and the union is one
    plane write (one undo entry, one notification). ``allowed`` (the mask
    filters, X1) is a plane of the cells the fill may enter: it floods only
    through admitted cells."""
    if document is None or not document.editable or document.layers is None:
        raise BrushRefused("read-only-map", "Open an editable land map")
    if (isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot <= layer_index_max()
            or slot >= len(document.layer_names) or not document.layer_names[slot]):
        raise BrushRefused("layer-slot-empty", "Choose a named texture slot")
    x, y = map(int, cell)
    if not (0 <= x < document.width and 0 <= y < document.height):
        return 0
    old = document.layers
    filled = np.zeros(old.shape, dtype=bool)
    for sx, sy in ((x, y), *((int(a), int(b)) for a, b in mirrored)):
        if not (0 <= sx < document.width and 0 <= sy < document.height) or filled[sy, sx]:
            continue          # off the grid, or inside a region already filled
        if allowed is not None and not allowed[sy, sx]:
            continue          # a masked seed fills nothing
        source = int(old[sy, sx])
        if source == slot:
            continue
        queue = deque([(sx, sy)]); filled[sy, sx] = True
        while queue:
            px, py = queue.popleft()
            for nx, ny in ((px-1, py), (px+1, py), (px, py-1), (px, py+1)):
                if (0 <= nx < document.width and 0 <= ny < document.height and not filled[ny, nx]
                        and old[ny, nx] == source and (allowed is None or allowed[ny, nx])):
                    filled[ny, nx] = True; queue.append((nx, ny))
    if not filled.any():
        return 0
    new = np.where(filled, slot, old).astype(old.dtype)
    return document._apply_plane("layers", slice(0, document.height), slice(0, document.width), new, label="Fill texture")
