"""CPU geometry for 3D editor overlays and picking (no Qt, no DLL).

The geometry, colours and states of the editor's View > Passability and View >
Wireframe terrain overlay, the playable-area boundary, the terrain brush blob
and the selected-object highlight, plus the ray picking the view's tools use.
pass48 records the evidence for each value: OBSERVED in d3d9trace captures,
DECOMPILED from the editor, or THEORY.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .. import drop_zones, space_guides, terrain_surface
from ..overlay_style import ALPHA_MAX, ALPHA_SHIFT, COLOUR_COLUMN, DISC_DIRECTIONS, VERTEX_COLUMNS, WORLD_AXES

if TYPE_CHECKING:
    from ..controllers.object_tools import PlacedSplineOverlay
    from ..controllers.cinematic_tools import CinematicOverlays
    from ..features import ZoneInfo
    from ..object_layers import LayerFocus
    from ..shaping import PredictedSurface
    from ..terrain import HeightfieldGeometry
    from ..terrain_surface import Surface
    from ..ui.viewport_input import FeatureOverlays, ObjectOverlays
    from .camera import EditorCamera, LookThroughCamera
    from .terrain_lighting import TerrainLighting

FIELD_MIDPOINT_HALF_WIDTH_WORLD = 5.0
PLACED_SPLINE_COLOUR = 0x66FFFF00  # ARGB, shared by the 2D and 3D spline guides.
PLACED_SPLINE_OPACITY = (PLACED_SPLINE_COLOUR >> 24) / 0xFF
MAX_FOCUS_RINGS = 512
FOCUS_RING_RADIUS_WORLD = 14.0
FOCUS_RING_LIFT_WORLD = 1.0
FOCUS_RING_XY_AXES = 2
FOCUS_RING_Z_COLUMN = FOCUS_RING_XY_AXES
FOCUS_RING_LINE_OFFSETS: np.ndarray = (
    np.stack((DISC_DIRECTIONS[:-1], DISC_DIRECTIONS[1:]), axis=1).reshape(-1, FOCUS_RING_XY_AXES)
    * FOCUS_RING_RADIUS_WORLD
)


def focus_ring_lines(positions: np.ndarray, colours: np.ndarray, eye: np.ndarray) -> np.ndarray:
    """Build one line list. Over the cap, keep the nearest bases to the camera eye."""
    if len(positions) > MAX_FOCUS_RINGS:
        offsets = positions - eye
        distances = np.einsum("ij,ij->i", offsets, offsets)
        cutoff = np.partition(distances, MAX_FOCUS_RINGS - 1)[MAX_FOCUS_RINGS - 1]
        nearer = np.flatnonzero(distances < cutoff)
        tied = np.flatnonzero(distances == cutoff)[:MAX_FOCUS_RINGS - len(nearer)]
        selected = np.concatenate((nearer, tied))
        selected = selected[np.argsort(distances[selected], kind="stable")]
        positions, colours = positions[selected], colours[selected]
    vertices_per_ring = len(FOCUS_RING_LINE_OFFSETS)
    rows = np.zeros((len(positions), vertices_per_ring, VERTEX_COLUMNS), dtype=np.float32)
    rows[:, :, :WORLD_AXES] = positions[:, None, :]
    rows[:, :, :FOCUS_RING_XY_AXES] += FOCUS_RING_LINE_OFFSETS
    rows[:, :, FOCUS_RING_Z_COLUMN] += FOCUS_RING_LIFT_WORLD
    rows.view(np.uint32)[:, :, COLOUR_COLUMN] = colours[:, None]
    return rows.reshape(-1, VERTEX_COLUMNS)


class FocusRings:
    """Snapshot visible bases once and retain the batch across stationary frames."""

    def __init__(self, focus: LayerFocus, hidden: frozenset[int]) -> None:
        positions: list[tuple[float, float, float]] = []
        colours: list[int] = []
        for placed in focus.objects:
            if placed.objectid in hidden or not all(map(math.isfinite, placed.position)):
                continue
            positions.append(placed.position)
            colour = focus.colours[placed.objectid, placed.type_crc]
            colours.append((ALPHA_MAX << ALPHA_SHIFT) | int(colour[1:], 16))
        self.positions = np.asarray(positions, dtype=np.float32).reshape(-1, WORLD_AXES)
        self.colours = np.asarray(colours, dtype=np.uint32)
        self._eye: tuple[float, ...] | None = None
        self._lines: np.ndarray | None = None

    @property
    def is_capped(self) -> bool:
        return len(self.positions) > MAX_FOCUS_RINGS

    def lines(self, eye: np.ndarray) -> np.ndarray:
        eye_key = tuple(eye) if self.is_capped else None
        if self._lines is None or eye_key != self._eye:
            self._lines = focus_ring_lines(self.positions, self.colours, eye)
            self._eye = eye_key
        return self._lines


def marquee_quad(rect: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-space magenta fill, with the shared fixed-function vertex layout."""
    left, top, right, bottom = rect
    vertices = np.zeros((4, 6), np.float32)
    vertices[:, :2] = ((left, top), (right, top), (right, bottom), (left, bottom))
    vertices[:, 3] = np.array([0x1AFF00FF], np.uint32).view(np.float32)[0]
    return vertices, np.array((0, 1, 2, 0, 2, 3), np.uint32)


LASSO_COLOUR = 0xFFFF00FF


def lasso_lines(points: list[tuple[float, float]] | tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
                ) -> np.ndarray:
    """The object lasso's closed outline (X3) as pixel-space magenta line
    rows, two per segment, in the marquee's vertex layout."""
    points = np.asarray(points, np.float32).reshape(-1, 2)
    if len(points) < 2:
        return np.zeros((0, 6), np.float32)
    ends = np.roll(points, -1, axis=0)
    rows = np.zeros((2 * len(points), 6), np.float32)
    rows[0::2, :2] = points
    rows[1::2, :2] = ends
    rows[:, 3] = np.array([LASSO_COLOUR], np.uint32).view(np.float32)[0]
    return rows


def ghost_list(state: ObjectOverlays) -> tuple:
    """Every ghost the object overlays draw: the hover ghost and its live-mirror
    images (W4), the scatter ghosts, the armed prefab's (X5), the backdrop
    helper's (M9) and the pending spline's (W3), as (type crc, (x, y, z), heading)."""
    ghosts = (((state.ghost,) if state.ghost is not None else ()) + tuple(getattr(state, "mirror_ghosts", ()))
              + tuple(state.scatter_ghosts) + tuple(getattr(state, "prefab_ghosts", ()))
              + tuple(getattr(state, "backdrop_ghost", ())))
    spline = getattr(state, "spline", None)
    return ghosts + spline.ghosts if spline is not None else ghosts


def object_overlay_lines(state: ObjectOverlays, geometry=None, *, ghost_marker: bool = False,
                         surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """World-space ruler, line-placement points, scatter outline and the
    spline guides and pending handles, CPU only.
    With heights, the spline and the scatter ring lie on ``surface``, the
    view's terrain triangles."""
    segments = []
    heights = getattr(geometry, "heights", None)
    spline = getattr(state, "spline", None)
    if spline is not None:
        curve = np.asarray(spline.curve, dtype=np.float64).reshape(-1, 3)
        points = np.asarray(spline.points, dtype=np.float64).reshape(-1, 3)
        if heights is not None:
            lift = getattr(spline, "lift", 0.0)
            if len(curve) > 1:
                curve = surface.polyline(heights, curve[:, :2], lift)
            points = np.c_[points[:, :2], surface.heights_at(heights, points[:, 0], points[:, 1]) + lift]
        segments.extend(zip(map(tuple, curve[:-1]), map(tuple, curve[1:])))
        for x, y, z in points:
            segments.extend((((x-6, y, z), (x+6, y, z)), ((x, y-6, z), (x, y+6, z)), ((x, y, z), (x, y, z+12))))
    if state.ruler is not None:
        a, b = np.asarray(state.ruler, dtype=float)
        segments.append((a+(0, 0, 10), b+(0, 0, 10)))
    if state.line_preview:
        for x, y, z in state.line_preview:
            segments.extend((((x-5, y, z+2), (x+5, y, z+2)), ((x, y-5, z+2), (x, y+5, z+2))))
    if state.scatter_ring is not None:
        centre, radius = state.scatter_ring
        if geometry is not None:
            from ..brush_outline import brush_outline
            from ..brushes import Brush
            paths = brush_outline(geometry, centre[:2], Brush(radius=radius, shape="circle"), surface)
            for points in paths: segments.extend(zip(points[:-1], points[1:]))
        else:
            theta = np.linspace(0., 2*np.pi, 65)
            points = np.c_[centre[0]+radius*np.cos(theta), centre[1]+radius*np.sin(theta), np.full(65, centre[2]+2)]
            segments.extend(zip(points[:-1], points[1:]))
    for _, (x,y,z), _ in ghost_list(state) if ghost_marker else ():
        corners = [(x+dx, y+dy, z+dz) for dx, dy, dz in
            ((-10,-10,0),(10,-10,0),(10,10,0),(-10,10,0),(-10,-10,20),(10,-10,20),(10,10,20),(-10,10,20))]
        segments.extend((corners[a], corners[b]) for a,b in
            ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)))
    vertices = np.zeros((len(segments)*2, 6), np.float32)
    if segments: vertices[:, :3] = np.asarray(segments).reshape(-1, 3)
    vertices[:, 3] = np.array([0xFFFFFF00], np.uint32).view(np.float32)[0]
    field = getattr(state, "field", None)
    if field is not None:
        # The pending field: its outlines draped on the
        # view's own triangles on land, flat at FEATURE_LIFT on space; its
        # handles as the path tool's.
        parts = [vertices]
        for outline in field.outlines:
            parts.append(draped_polyline(outline, heights, FIELD, surface=surface))
        for x, y in field.handles:
            parts.append(_cross((x, y, float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0])), 8, YELLOW,
                                flag=20.0))
        for midpoint_x, midpoint_y in field.midpoints:
            midpoint_height: float = float(_ground(heights, (midpoint_x, midpoint_y), FEATURE_LIFT, surface)[0])
            parts.append(_cross((midpoint_x, midpoint_y, midpoint_height), FIELD_MIDPOINT_HALF_WIDTH_WORLD, FIELD))
        vertices = np.concatenate(parts)
    placed_splines: tuple["PlacedSplineOverlay", ...] = getattr(state, "placed_splines", ())
    if placed_splines:
        curves: list[np.ndarray] = [draped_polyline(placed.curve, heights, PLACED_SPLINE_COLOUR,
                                                  placed.lift, surface) for placed in placed_splines]
        vertices = np.concatenate([vertices, *curves])
    return vertices

from .prims import LINE_VERTEX, PRIM_VERTEX, RS, STATE_RENDER, STATE_SAMPLER, STATE_STAGE, prim_render_states
from .terrain_passes import chunk_geometry, chunk_grid

F = np.float32
CELL = 20.0

PASSABILITY_EFFECT = "TerrainPassability.fx"
# The brush blob's texture ("editor_select_overlay.tga", 0x140bd0c40, the
# Terrain_Editor_Brush material) and the selection highlight's
# ("select_overlay.tga", 0x140bd0c28, PTR 0x140f08768 in FUN_14007a2a0). The
# game ships them as EDITOR_SELECT_OVERLAY.DDS and SELECT_OVERLAY.DDS, which
# texture_path prefers; OBSERVED byte-equal to the traced textures.
BRUSH_TEXTURE = "editor_select_overlay.tga"
HIGHLIGHT_TEXTURE = "select_overlay.tga"

# Overlay colours (D3DCOLOR ARGB).
BOUNDARY_COLOUR = 0xFFFFFF00     # playable area (OBSERVED, FUN_140068590)
EXTENT_COLOUR = 0xFFFF00FF       # space map extent (OBSERVED, FUN_140068b80)
RANGE_COLOUR = 0xFFFFFF00        # object range rings (OBSERVED trace_c_ranges, FUN_140064720)
BLOB_COLOUR = 0xFFFF00FF         # FUN_14006ced0 tint (255, 0, 255, 255)
SELECTION_COLOUR = 0xFFFF00FF    # FUN_14007a2a0 tint (255, 0, 255, 255)
WIRE_COLOUR = 0xFF00FF00         # Wireframe's fresh vertex colour (OBSERVED trace_o_wire3)
OBSTACLE_COLOUR = 0xFFFF00FF     # an object-occupied vertex in Wireframe (OBSERVED)

# TerrainPassability's materialDiffuse/materialSpecular as the editor binds
# them (OBSERVED material: diffuse = ambient (1, 0.5, 1, 1), specular 0).
PASSABILITY_DIFFUSE = (1.0, 0.5, 1.0, 1.0)
PASSABILITY_SPECULAR = (0.0, 0.0, 0.0, 0.0)

BOUNDARY_LIFT = F(0.01)    # land boundary: max(terrain, water) + 0.01 (OBSERVED)
BLOB_LIFT = F(0.1)         # brush blob: terrain + 0.1 (OBSERVED trace_o_brush2)
SELECTION_FALLBACK = 10.0  # extents of an object without a box (DECOMPILED FUN_14007a2a0)

# Bits of the editor's per-cell flags (FUN_1401e48c0 reads +0x14 of the 0x1c cell).
_CLEAR, _STEEP, _OBSTACLE, _BIT3, _BIT4, _WATER, _INFANTRY, _IMPASSABLE = (
    0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x80, 0x100)


def passability_colours(flags: np.ndarray) -> np.ndarray:
    """FUN_1401e48c0 per vertex, in its test order (DECOMPILED).

    The first set bit of 0x2, 0x4, 0x8, 0x10, 0x80 decides; otherwise
    Impassable (0x100) is white and anything else the Clear green (or 0);
    Water (0x20) adds blue to Steep, Shallow-water (0x10), Infantry-only and
    the default branch.
    """
    flags = np.asarray(flags).astype(np.uint32)
    clear = np.where(flags & _CLEAR, np.uint32(0xFF00FF00), np.uint32(0))
    water = (flags & _WATER) != 0
    out = np.where(flags & _IMPASSABLE, np.uint32(0xFFFFFFFF), clear)
    out = np.where(water, out | np.uint32(0xFF0000FF), out)
    out = np.where(flags & _INFANTRY, np.where(water, clear | np.uint32(0xFF0080FF),
                                               clear | np.uint32(0xFF008000)), out)
    out = np.where(flags & _BIT4, np.where(water, np.uint32(0xFF00FFFF), clear | np.uint32(0x0000FFFF)), out)
    out = np.where(flags & _BIT3, np.uint32(0xFF00FFFF), out)
    out = np.where(flags & _OBSTACLE, clear | np.uint32(0xFFFF00FF), out)
    out = np.where(flags & _STEEP, np.where(water, clear | np.uint32(0xFFFF00FF),
                                            clear | np.uint32(0xFFFF0000)), out)
    return out.astype(np.uint32)


def obstacle_mask(shape: tuple[int, int],
                  cells: frozenset | frozenset[tuple[int, int]] | set[tuple[int, int]]) -> np.ndarray:
    """A (rows, columns) mask of the obstacle cells (x, y) inside the grid."""
    mask = np.zeros(shape, dtype=bool)
    if cells:
        xy = np.array(sorted(cells), dtype=np.int64).reshape(-1, 2)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < shape[0])
        mask[xy[inside, 1], xy[inside, 0]] = True
    return mask


def shield_mask(shape: tuple[int, int], cells: dict) -> tuple[np.ndarray, np.ndarray]:
    """(bits, mask) arrays of the base-shield ring cells {(x, y): bits}
    inside the grid (Document.shield_cells)."""
    bits = np.zeros(shape, dtype=np.uint32)
    mask = np.zeros(shape, dtype=bool)
    for (x, y), value in (cells or {}).items():
        if 0 <= x < shape[1] and 0 <= y < shape[0]:
            bits[y, x] |= np.uint32(value)
            mask[y, x] = True
    return bits, mask


def overlay_flags(codes: np.ndarray, obstacles: np.ndarray,
                  shields: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """The editor's runtime cell flags: the map's passability codes, with an
    object-occupied cell losing Clear and gaining Obstacle (0x4).

    ``shields`` (shield_mask) adds each base-shield ring cell's secondary
    occupants' bits, the cell then losing Clear when any other bit is set
    (DECOMPILED FUN_14038c380, pass52; OBSERVED trace_c_passwire).

    OBSERVED on Naboo (trace_o_pass2, trace_o_wire3): every occupied vertex
    draws as code & ~1 | 4 would. THEORY: the editor's occupancy pass makes
    exactly that change; its occupied set is a subset of TED-Edit's
    obstacle_cells (Fine_Tune_Occupied_Passability, see placement_tools).
    """
    flags = np.asarray(codes).astype(np.uint32).copy()
    flags[obstacles] = (flags[obstacles] & ~np.uint32(_CLEAR)) | np.uint32(_OBSTACLE)
    if shields is not None:
        bits, mask = shields
        merged = flags | bits
        stripped = np.where(merged & ~np.uint32(_CLEAR), merged & ~np.uint32(_CLEAR), merged)
        flags = np.where(mask, stripped, flags).astype(np.uint32)
    return flags


def wireframe_colours(obstacles: np.ndarray) -> np.ndarray:
    """View > Wireframe on a freshly opened map: green, occupied vertices
    magenta (OBSERVED trace_o_wire3). The editor keeps the last passability
    colours instead once View > Passability has been on (trace_o_wire2);
    TED-Edit does not copy that (pass48 D2)."""
    return np.where(obstacles, np.uint32(OBSTACLE_COLOUR), np.uint32(WIRE_COLOUR)).astype(np.uint32)


def chunk_vertices(heights: np.ndarray, normals: np.ndarray, colours: np.ndarray, cx: int, cy: int) -> np.ndarray:
    """One 32 x 32 overlay chunk (FVF 338): the terrain chunk's positions and
    normals with the per-vertex overlay colour; uv is the world x, y
    (OBSERVED, unused: the technique samples no texture)."""
    positions, chunk_normals = chunk_geometry(heights, normals, cx, cy)
    out = np.zeros(1024, dtype=PRIM_VERTEX)
    out["position"] = positions
    out["normal"] = chunk_normals
    out["colour"] = chunk_grid(colours, cx, cy).reshape(-1)
    out["uv"] = positions[:, :2]
    return out


def chunk_keys(shape: tuple[int, int]) -> list[tuple[int, int]]:
    """Every chunk (cx, cy) of a heightfield, row by row."""
    rows, columns = shape
    return [(cx, cy) for cy in range(max(1, math.ceil((rows - 1) / 31)))
            for cx in range(max(1, math.ceil((columns - 1) / 31)))]


# --- Boundary lines -------------------------------------------------------

def _segment(out: list, a: tuple[float, float, float], b: tuple[float, float, float], colour: int) -> None:
    out.append((a, colour, (0., 0.)))
    out.append((b, colour, (0., 0.)))


def land_boundary(heights: np.ndarray, bounds: tuple[tuple[float, float], tuple[float, float]] | None,
                  water: float = 0.) -> np.ndarray:
    """FUN_140064b60: the playable rectangle draped per 20-unit segment at
    max(terrain at the segment end's cell, water level) + 0.01 (OBSERVED on
    four land maps: top and bottom per x step, then left and right per y step).
    """
    if bounds is None:
        return np.zeros(0, dtype=LINE_VERTEX)
    (x0, y0), (x1, y1) = ((F(v) for v in point) for point in bounds)
    heights = np.asarray(heights, dtype=np.float32)
    rows, columns = heights.shape
    level = F(water)

    def z(x: float, y: float) -> float:
        r = min(max(int(float(y) / CELL), 0), rows - 1)
        c = min(max(int(float(x) / CELL), 0), columns - 1)
        return F(max(heights[r, c], level) + BOUNDARY_LIFT)

    out = []
    step = F(CELL)
    for x in np.arange(x0, x1, step, dtype=np.float32):
        for y in (y1, y0):
            _segment(out, (x, y, z(x, y)), (x + step, y, z(x + step, y)), BOUNDARY_COLOUR)
    for y in np.arange(y0, y1, step, dtype=np.float32):
        for x in (x0, x1):
            _segment(out, (x, y, z(x, y)), (x, y + step, z(x, y + step)), BOUNDARY_COLOUR)
    return np.array(out, dtype=LINE_VERTEX)


def space_rectangle(bounds: tuple[tuple[float, float], tuple[float, float]], colour: int) -> np.ndarray:
    """FUN_140068b80 / FUN_140068590 on space: four lines at z = 0 (OBSERVED)."""
    (x0, y0), (x1, y1) = bounds
    out = []
    for a, b in (((x0, y0), (x0, y1)), ((x0, y1), (x1, y1)), ((x1, y0), (x1, y1)), ((x0, y0), (x1, y0))):
        _segment(out, (*a, 0.), (*b, 0.), colour)
    return np.array(out, dtype=LINE_VERTEX)


def map_bounds(document) -> dict[str, tuple[tuple, tuple]] | None:
    """The document's c:1/c:103 bounds (MapDocument.map_bounds: land playable
    5/6; space extent 4/5 and playable 7/8), read from its settings preview.
    None without a document or a bounds record."""
    return None if document is None else document.map_bounds()


def boundary_lines(kind: str, bounds: dict[str, None] | dict[str, tuple[tuple, tuple]] | None,
                   heights: np.ndarray | None = None, water: float = 0.) -> list:
    """The frame's boundary line list: land, the draped playable rectangle;
    space, the magenta extent then the yellow playable rectangle (one draw
    each in the editor; TED-Edit keeps the two ranges)."""
    if not bounds:
        return []
    if kind == "space":
        return [space_rectangle(bounds[key], colour)
                for key, colour in (("extent", EXTENT_COLOUR), ("playable", BOUNDARY_COLOUR))
                if bounds.get(key) is not None]
    if heights is None or bounds.get("playable") is None:
        return []
    lines = land_boundary(heights, bounds["playable"], water)
    return [lines] if len(lines) else []


# --- Object range rings ------------------------------------------------------

RANGE_STEP = 5.0                    # degrees per segment (DAT_140bd3af4)
RANGE_LIFT = F(1.0)                 # land: max(terrain, water) + 1 per end (DAT_140bca2c8)
_DEGREES = F(0.017453292)           # DAT_140bd3acc
_COS5, _SIN5 = F(0.9961947), F(0.08715574)   # DAT_140bd3ae4, DAT_140bd3ad8


def editor_height(heights: np.ndarray, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    """FUN_1400b6220: the bilinear terrain height at (x, y) in float32, each
    corner's index clamped to the grid on its own and the fractions taken
    from the unclamped cell (DECOMPILED)."""
    heights = np.asarray(heights, dtype=np.float32)
    rows, columns = heights.shape
    inv = F(1.0 / CELL)
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    ix, iy = np.floor(inv * x).astype(np.int64), np.floor(inv * y).astype(np.int64)
    tx = (x - ix.astype(np.float32) * F(CELL)) * inv
    ty = (y - iy.astype(np.float32) * F(CELL)) * inv

    def h(r: int | np.ndarray, c: int | np.ndarray) -> float | np.ndarray:
        return heights[np.clip(r, 0, rows - 1), np.clip(c, 0, columns - 1)]
    a = (h(iy + 1, ix) - h(iy, ix)) * ty + h(iy, ix)
    b = (h(iy + 1, ix + 1) - h(iy, ix + 1)) * ty + h(iy, ix + 1)
    return ((b - a) * tx + a).astype(np.float32)


def range_rings(rings: list | tuple[tuple[tuple, float], ...], heights: np.ndarray | None = None,
                water: float = 0.) -> np.ndarray:
    """FUN_140064720: one line list of 72 five-degree segments per (centre,
    radius), in the given order (the editor walks its object list, which
    holds the map's objects last first, OBSERVED). A segment runs from
    c + r(cos a, sin a) to that offset turned by five degrees; on land each
    end sits at max(terrain + 1, water + 1), on space at the object's z
    (DECOMPILED; OBSERVED trace_c_ranges2)."""
    out = []
    angles = np.arange(0, 360, RANGE_STEP, dtype=np.float32) * _DEGREES
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    level = F(water) + RANGE_LIFT
    for centre, radius in rings:
        cx, cy, cz = (F(v) for v in centre)
        r = F(radius)
        if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(cz) and np.isfinite(r) and r > 0):
            continue
        dx, dy = cos * r, sin * r
        ax, ay = cx + dx, cy + dy
        bx = (dx * _COS5 - dy * _SIN5) + cx
        by = dx * _SIN5 + dy * _COS5 + cy
        if heights is not None:
            az = np.maximum(editor_height(heights, ax, ay) + RANGE_LIFT, level)
            bz = np.maximum(editor_height(heights, bx, by) + RANGE_LIFT, level)
        else:
            az = bz = np.full(len(angles), cz, dtype=np.float32)
        ring = np.zeros(2 * len(angles), dtype=LINE_VERTEX)
        ring["position"][0::2] = np.stack((ax, ay, az), axis=-1)
        ring["position"][1::2] = np.stack((bx, by, bz), axis=-1)
        ring["colour"] = RANGE_COLOUR
        out.append(ring)
    return np.concatenate(out) if out else np.zeros(0, dtype=LINE_VERTEX)


# --- Brush blob and selection highlight -------------------------------------

def brush_blob(heights: np.ndarray, centre: tuple[float, float], radius: float) -> tuple[np.ndarray, np.ndarray]:
    """The terrain blob FUN_1400cf8d0 builds for a 2r x 2r square at the
    cursor: every terrain vertex from floor((c - r) * 0.05) to
    floor((c + r) * 0.05) + 1 on each axis (FUN_1400b7400, float32 multiply,
    DECOMPILED), z = terrain + 0.1, uv across the square, two triangles per
    cell (OBSERVED trace_o_brush2). The editor clamps the range to [0,
    columns], one vertex past the grid, and draws that column at x = 20 *
    columns with the edge heights (FUN_1400b6b50); TED-Edit stops at the last
    grid vertex and draws nothing off the map (a recorded deviation, pass51)."""
    heights = np.asarray(heights, dtype=np.float32)
    rows, columns = heights.shape
    cx, cy, r = F(centre[0]), F(centre[1]), F(radius)
    if not (np.isfinite(cx) and np.isfinite(cy) and r > 0):
        return np.zeros(0, LINE_VERTEX), np.zeros(0, np.uint16)
    left, bottom = cx - r, cy - r
    inv = F(1.0 / CELL)
    x0 = max(int(math.floor(float(left * inv))), 0)
    x1 = min(int(math.floor(float((cx + r) * inv))) + 1, columns - 1)
    y0 = max(int(math.floor(float(bottom * inv))), 0)
    y1 = min(int(math.floor(float((cy + r) * inv))) + 1, rows - 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(0, LINE_VERTEX), np.zeros(0, np.uint16)
    xs, ys = np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)
    gx, gy = np.meshgrid(xs, ys)
    x, y = (gx * CELL).astype(np.float32), (gy * CELL).astype(np.float32)
    out = np.zeros(gx.size, dtype=LINE_VERTEX)
    out["position"] = np.stack((x, y, heights[gy, gx] + BLOB_LIFT), axis=-1).reshape(-1, 3)
    out["colour"] = BLOB_COLOUR
    size = F(2) * r
    out["uv"] = np.stack(((x - left) / size, (y - bottom) / size), axis=-1).reshape(-1, 2)
    nx = len(xs)
    r_, c_ = np.divmod(np.arange((len(ys) - 1) * (nx - 1)), nx - 1)
    a = r_ * nx + c_
    indices = np.stack((a, a + 1, a + 1 + nx, a, a + 1 + nx, a + nx), axis=-1).ravel()
    return out, indices.astype(np.uint16 if gx.size <= 65536 else np.uint32)


# The highlight quad: a unit square fan (OBSERVED vertices and uv).
_QUAD = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
_QUAD_UV = ((0., 1.), (1., 1.), (1., 0.), (0., 0.))


def selection_size(extents: tuple[float, float, float], select_box: float = 0.) -> float:
    """2 * |extents| (OBSERVED 108.220963 for extents (34.81, 32.91, 25.16));
    an object without a box uses extents 10. A SELECTABLE type's
    Scale_Factor x Select_Box_Scale replaces it when above 1 (DECOMPILED
    FUN_14007a2a0 and FUN_140080ab0; OBSERVED 48 = 1.6 x 30 for an AT-ST,
    trace_c_select_atst)."""
    if F(select_box) > F(1):
        return F(select_box)
    extents = np.asarray(extents, dtype=np.float64)
    if not np.any(extents):
        extents = np.full(3, SELECTION_FALLBACK)
    return F(2) * F(np.linalg.norm(extents))


def selection_quad(centre: tuple[float, float, float], extents: tuple[float, float, float],
                   select_box: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    """The highlight of one selected object: a flat square at the box centre's
    height, the editor's world matrix (scale s, translation centre - s/2 in
    x and y) baked into the vertices. Returns 4 vertices and 6 indices (the
    fan's two triangles)."""
    size = selection_size(extents, select_box)
    cx, cy, cz = (F(v) for v in centre)
    ox, oy = cx - size / F(2), cy - size / F(2)
    out = np.zeros(4, dtype=LINE_VERTEX)
    out["position"] = [(ox + size * F(u), oy + size * F(v), cz) for u, v in _QUAD]
    out["colour"] = SELECTION_COLOUR
    out["uv"] = _QUAD_UV
    return out, np.array((0, 1, 2, 0, 2, 3), dtype=np.uint16)


# --- Render states ----------------------------------------------------------
# Each overlay's engine states (applied before BeginPass) and the states that
# follow BeginPass; together with the technique they give the traced states.

_LINEAR_FILTERS = [(STATE_SAMPLER, 0, state, 2) for state in (5, 6, 7)]
_TSS_COLOROP, _TSS_COLORARG1, _TSS_COLORARG2, _TSS_ALPHAOP, _TSS_ALPHAARG1 = 1, 2, 3, 4, 5
AMBIENTMATERIALSOURCE = 147


def _replace(quads: list[tuple[int, int, int, int]], name: int | str, value: int) -> list[tuple[int, int, int, int]]:
    state = RS[name] if isinstance(name, str) else name
    return [q for q in quads if not (q[0] == STATE_RENDER and q[2] == state)] + [(STATE_RENDER, 0, state, value)]


def passability_states(lighting: TerrainLighting, wire: bool = False, fog: bool = True,
                       ) -> list[tuple[int, int, int, int]]:
    """The terrain's engine states for the overlay chunks (OBSERVED): cull CW,
    the environment's fog values, RGB writes. Fog is enabled as the scene's
    under View Passability and off under View Wireframe alone (OBSERVED in
    every pass48 capture). The wire draws run TerrainPassability's pass 1
    alone, so they also carry pass 0's AmbientMaterialSource = COLOR1, which
    the editor's pass loop leaves set."""
    before, _ = prim_render_states(lighting)
    drop = {RS[name] for name in ("COLORVERTEX", "DIFFUSEMATERIALSOURCE", "ZFUNC", "ZWRITEENABLE")}
    quads = [q for q in before if q[2] not in drop]
    quads = _replace(quads, "CULLMODE", 2)
    quads = _replace(quads, "FOGENABLE", int(bool(fog) and lighting.fog_enabled))
    if wire:
        quads = _replace(quads, AMBIENTMATERIALSOURCE, 1)
    return quads


def boundary_states(lighting: TerrainLighting) -> tuple[list[tuple], list[tuple]]:
    """PrimOpaque lines with the line overrides (OBSERVED). The editor leaves
    the alpha write bit as the frame last set it (RGBA on most land frames,
    RGB on space, Hide Objects and Soft Shadows frames); it is inert, since
    nothing reads the frame's alpha after the boundary. TED-Edit writes RGBA."""
    before, after = prim_render_states(lighting, lines=True)
    return _replace(before, "COLORWRITEENABLE", 15), after


def blob_states(lighting: TerrainLighting, selection: bool = False) -> tuple[list[tuple], list[tuple]]:
    """PrimAlpha, unlit and unfogged: the brush blob (CLAMP, RGB writes) and
    the selection highlight (WRAP, RGBA writes), OBSERVED."""
    before, _ = prim_render_states(lighting, unlit=True)
    address = 1 if selection else 3
    before = before + [(STATE_SAMPLER, 0, 1, address), (STATE_SAMPLER, 0, 2, address)] + _LINEAR_FILTERS
    if not selection:
        # OBSERVED: the editor loads the brush texture with one level, so
        # nothing below level 0 bleeds into the clamped edge; TED-Edit's loader
        # builds mips, and MIPFILTER NONE samples level 0 alone (pass48 D5).
        before = before + [(STATE_SAMPLER, 0, 7, 0)]
    if selection:
        before = _replace(before, "COLORWRITEENABLE", 15)
    after = [(STATE_RENDER, 0, RS["FOGENABLE"], 0), (STATE_RENDER, 0, RS["LIGHTING"], 0)]
    return before, after


def reference_states(lighting: TerrainLighting) -> list[tuple[int, int, int, int]]:
    """The reference image (X8): the brush blob's PrimAlpha states (CLAMP,
    linear filters, unlit, unfogged) with mips, without the blob's
    projected texture coordinates: the drape carries its own."""
    before, _ = prim_render_states(lighting, unlit=True)
    return before + [(STATE_SAMPLER, 0, 1, 3), (STATE_SAMPLER, 0, 2, 3)] + _LINEAR_FILTERS


def tint_states(lighting: TerrainLighting) -> tuple[list[tuple], list[tuple]]:
    """The analysis tints on their drape (tint_drape), (before, after
    BeginPass): the selection highlight's PrimAlpha states (unlit, unfogged,
    RGBA writes) with CLAMP and POINT filters on level 0, so each cell reads
    its block's texel; after, the blob's with no depth write, as the drape
    spans whole rows of cells, clear blocks included."""
    before, _ = prim_render_states(lighting, unlit=True)
    before = _replace(before, "COLORWRITEENABLE", 15)
    before = before + [(STATE_SAMPLER, 0, 1, 3), (STATE_SAMPLER, 0, 2, 3)] + [
        (STATE_SAMPLER, 0, state, value) for state, value in ((5, 1), (6, 1), (7, 0))]
    _, after = blob_states(lighting)
    return before, after + [(STATE_RENDER, 0, RS["ZWRITEENABLE"], 0)]


def shape_xray_states(lighting: TerrainLighting) -> list[tuple[int, int, int, int]]:
    """The blob's after-BeginPass states with no depth test or depth write:
    the pending shape's predicted surface draws as an x-ray, so a lowering
    preview under the current terrain shows as well as a raising one."""
    _, after = blob_states(lighting)
    return after + [(STATE_RENDER, 0, RS["ZENABLE"], 0), (STATE_RENDER, 0, RS["ZWRITEENABLE"], 0),
                    (STATE_RENDER, 0, RS["ZFUNC"], 8)]


def expected_render_states(quads: list[tuple[int, int, int, int]]) -> dict[str, int]:
    """{D3DRS name: value} that a state list sets, for the trace verifier."""
    names = {value: name for name, value in RS.items()}
    names[AMBIENTMATERIALSOURCE] = "AMBIENTMATERIALSOURCE"
    return {names.get(state, str(state)): value for kind, _, state, value in quads if kind == STATE_RENDER}


# --- Picking ----------------------------------------------------------------

def view_ray(camera: EditorCamera | LookThroughCamera, width: int, height: int, px: float, py: float,
             ) -> tuple[np.ndarray, np.ndarray] | None:
    """World ray (origin, unit direction) through pixel (px, py)."""
    _, view, projection = camera.matrices(width, height)
    inverse = np.linalg.inv(np.asarray(view, dtype=np.float64) @ np.asarray(projection, dtype=np.float64))
    x, y = 2.0 * px / max(width, 1) - 1.0, 1.0 - 2.0 * py / max(height, 1)
    near = np.array((x, y, 0.0, 1.0)) @ inverse
    far = np.array((x, y, 1.0, 1.0)) @ inverse
    near, far = near[:3] / near[3], far[:3] / far[3]
    direction = far - near
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length == 0:
        return None
    return near, direction / length


def _bilinear(heights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    rows, columns = heights.shape
    fx = np.clip(x / CELL, 0, columns - 1)
    fy = np.clip(y / CELL, 0, rows - 1)
    ix = np.minimum(np.floor(fx).astype(np.int64), columns - 2)
    iy = np.minimum(np.floor(fy).astype(np.int64), rows - 2)
    tx, ty = fx - ix, fy - iy
    h00, h10 = heights[iy, ix], heights[iy, ix + 1]
    h01, h11 = heights[iy + 1, ix], heights[iy + 1, ix + 1]
    return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty


def _slab(origin: np.ndarray, direction: np.ndarray, low: np.ndarray, high: np.ndarray,
          ) -> tuple[float | np.ndarray, float | np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = 1.0 / direction
        t0, t1 = (low - origin) * inverse, (high - origin) * inverse
    near = np.nanmax(np.minimum(t0, t1), axis=-1)
    far = np.nanmin(np.maximum(t0, t1), axis=-1)
    return near, far


def pick_terrain(heights: np.ndarray | HeightfieldGeometry, origin: np.ndarray, direction: np.ndarray,
                 step: float = 5.0) -> np.ndarray | None:
    """First intersection of the ray with the bilinear heightfield, or None."""
    from ..terrain import HeightfieldGeometry
    geometry = heights if isinstance(heights, HeightfieldGeometry) else HeightfieldGeometry(heights)
    if not geometry.valid:
        return None
    heights = geometry.pick_heights
    origin, direction = np.asarray(origin, dtype=np.float64), np.asarray(direction, dtype=np.float64)
    low, high = geometry.bounds
    near, far = _slab(origin, direction, low, high)
    near = max(float(near), 0.0)
    if not far >= near:
        return None
    # Traverse only cells crossed by this ray. A bilinear patch cannot exceed
    # its highest corner, so cells wholly below the ray need no samples.
    crossings = [np.array([near, far])]
    for axis, grid in enumerate((geometry.grid_x, geometry.grid_y)):
        if direction[axis] != 0:
            times = (grid-origin[axis])/direction[axis]
            crossings.append(times[(times > near) & (times < far)])
    edges = np.unique(np.concatenate(crossings))
    mid = (edges[:-1]+edges[1:])*.5
    rows, cols = heights.shape
    ix = np.clip(((origin[0]+mid*direction[0])/CELL).astype(np.intp), 0, cols-2)
    iy = np.clip(((origin[1]+mid*direction[1])/CELL).astype(np.intp), 0, rows-2)
    z = origin[2]+edges*direction[2]
    maximum = geometry.cell_max[iy, ix]
    possible = np.minimum(z[:-1], z[1:]) <= maximum+1e-9*(1+abs(maximum))
    # Keep the original step lattice (including np.arange's rounded stride)
    # and far endpoint: narrow crossings it used to miss must stay misses.
    count = int(np.ceil((far-near)/step))
    stride = (near+step)-near
    if count and possible.any():
        left = np.maximum(0, np.floor((edges[:-1][possible]-near)/stride).astype(np.intp)-1)
        right = np.minimum(count-1, np.ceil((edges[1:][possible]-near)/stride).astype(np.intp)+1)
        lengths = np.maximum(0, right-left+1)
        offsets = np.cumsum(lengths)-lengths
        indices = np.unique(np.repeat(left, lengths)+np.arange(lengths.sum())-np.repeat(offsets, lengths))
        t = np.append(near+indices*stride, far)
    else:
        t = np.array([far])
    points = origin + t[:, None] * direction
    above = points[:, 2] - _bilinear(heights, points[:, 0], points[:, 1])
    hits = np.flatnonzero(above <= 0)
    if not len(hits):
        return None
    i = int(hits[0])
    if t[i] == near:
        return points[0]
    b = t[i]
    # Pruned samples were above the terrain. Refine the immediately preceding
    # lattice interval, rather than the potentially much larger pruned gap.
    a = near+(count-1)*stride if i == len(t)-1 else b-stride
    a = max(near, a)
    for _ in range(30):
        mid = (a + b) / 2
        x, y, z = origin + mid * direction
        fx, fy = min(max(x/CELL, 0.), cols-1), min(max(y/CELL, 0.), rows-1)
        ix, iy = min(int(fx), cols-2), min(int(fy), rows-2)
        tx, ty = fx-ix, fy-iy
        h00, h10 = float(heights[iy, ix]), float(heights[iy, ix+1])
        h01, h11 = float(heights[iy+1, ix]), float(heights[iy+1, ix+1])
        height = (h00*(1-tx)+h10*tx)*(1-ty)+(h01*(1-tx)+h11*tx)*ty
        if z-height <= 0:
            b = mid
        else:
            a = mid
    return origin + b * direction


def pick_boxes(origin: np.ndarray | tuple[float, float, float], direction: np.ndarray | tuple[float, float, float],
               boxes: list | np.ndarray, *, distance: bool = False) -> int | tuple[int, float] | None:
    """Index of the nearest (centre, extents) box the ray enters, or None;
    with ``distance`` the (index, entry distance along the ray) pair."""
    if not len(boxes):
        return None
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 2, 3)
    extents = np.maximum(boxes[:, 1], 1.0)
    near, far = _slab(np.asarray(origin, dtype=np.float64), np.asarray(direction, dtype=np.float64),
                      boxes[:, 0] - extents, boxes[:, 0] + extents)
    near = np.maximum(near, 0.0)
    hit = far >= near
    if not hit.any():
        return None
    candidates = np.flatnonzero(hit)
    index = int(candidates[np.argmin(near[candidates])])
    return (index, float(near[index])) if distance else index


# --- AI zones and feature gestures (Phase 4, H4/H5/H8/H15/H21) ---------------
#
# No editor capture covers these: the editor draws AI zones as a wireframe
# grid, which TED-Edit replaces with a cell tint (the recorded test results).
# Both renderers draw the same float rows (x, y, z, ARGB as float, u, v).

ZONE_TINT_ALPHA = 0.35
ZONE_DEFAULT_COLOUR = (181 / 255, 149 / 255, 1.0)   # the 2D view's #b595ff
ZONE_SELECTED_COLOUR = (1.0, 0.5, 1.0)
ZONE_LIFT = 0.5
FEATURE_LIFT = 1.0
MAGENTA, GREEN, YELLOW, WHITE, RED = 0xFFFF00FF, 0xFF00FF00, 0xFFFFFF00, 0xFFFFFFFF, 0xFFFF4040
CYAN = 0xFF40E0FF          # Ramp and Plateau outlines (W1)
FIELD = 0xFF80FF40         # a pending Ring or Polygon density field's outline (M9)
ORANGE = 0xFFFF9020        # the live mirror axes (W4)
GREY = 0xFFB0B0B0          # the playable bounds' own centre, when not symmetric (W4); masked vertices (X1)
PROTECT = 0xFFFFB000       # protect region outlines (X1)
MASK_POLYGON = 0xFF40A0FF  # the active family's mask polygon (row 1.7)
PATH_START = 0xFFFF60D0    # balance report: start-to-start paths (W6)
PATH_PAD = 0xFF60FFB0      # balance report: each start's path to its nearest pad (W6)
PATH_CURVE = 0xFF40FFA0    # a stored or pending path's curve (X4)
PATH_EDGE = 0xFF208060     # its recipe's edges (X4)
BOUNDS_DRAFT = 0xFFFFFFFF  # a playable-bounds drag's draft rectangle (X6)
OUTSIDE = 0xFFFF2828       # an object outside the playable bounds while the handles are on (X6)
# The space arrival lines (M9): space_guides.COLOURS as ARGB, by guide state or hazard kind.
ARRIVAL = {key: 0xFF000000 | int(value[1:], 16) for key, value in space_guides.COLOURS.items()}
# The reinforcement zones (E4, E12): drop_zones.COLOURS as ARGB, by zone kind.
ZONES = {key: 0xFF000000 | int(value[1:], 16) for key, value in drop_zones.COLOURS.items()}
CAPTURE_DASH_PERIOD_SEGMENTS = 2  # One circle segment drawn, then one gap in the Legacy line list.
SHAPE_SURFACE_ALPHA = 0.2  # the predicted Ramp and Plateau surface (W1), drawn as an x-ray
# Cinematic overlays (inventory §16 Overlays, §20 C9): dark-blue camera and
# dark-red target paths, the orange Move destination.
CAMERA_PATH, TARGET_PATH, ORANGE = 0xFF2040C0, 0xFFC02020, 0xFFFF963C
MARKER_BOX = 6.0
_QUAD_INDICES = np.array((0, 1, 2, 0, 2, 3), np.uint32)


def argb(rgb: tuple[float, float, float], alpha: float = 1.0) -> int:
    """D3DCOLOR from (r, g, b) floats in 0..1."""
    r, g, b = (int(round(max(0.0, min(1.0, float(v))) * 255)) for v in rgb[:3])
    return (int(round(max(0.0, min(1.0, alpha)) * 255)) << 24) | (r << 16) | (g << 8) | b


SHAPE_SURFACE_COLOUR = argb(tuple(((CYAN >> s) & 255) / 255 for s in (16, 8, 0)), SHAPE_SURFACE_ALPHA)


def zone_colour(zone: ZoneInfo) -> tuple[float, float, float]:
    colour = getattr(zone, "colour", None)
    if colour is not None and len(colour) >= 3 and all(math.isfinite(v) for v in colour[:3]):
        return tuple(float(v) for v in colour[:3])
    return ZONE_DEFAULT_COLOUR


def _ground(heights: np.ndarray | None, xy: np.ndarray | tuple[float, float], lift: float,
            surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """The height of ``surface``, the triangles a view draws, at world
    (x, y) plus ``lift`` (feature lines and markers sat on
    bilinear heights, under uneven cells)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if heights is None or not len(xy):
        return np.full(len(xy), lift, np.float32)
    return (surface.heights_at(heights, xy[:, 0], xy[:, 1]) + lift).astype(np.float32)


def _draped(a: np.ndarray, b: np.ndarray, heights: np.ndarray | None, lift: float, colour: int,
            surface: Surface) -> np.ndarray:
    """Rows of the segments a[i] -> b[i] (world x, y) on ``surface``: each
    split at the rows, columns and diagonals it crosses, so every piece lies
    on one of the view's terrain triangles (flat at ``lift`` with no heights)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
    if heights is None:
        ends = np.stack([a, b], axis=1).reshape(-1, 2)
        points = np.c_[ends, np.full(len(ends), lift)]
    else:
        points = surface.pieces(heights, a, b, lift).reshape(-1, 3)
    return _rows(points, np.full(len(points), colour, np.uint32))


def _rows(points: np.ndarray, colours: list[int] | np.ndarray) -> np.ndarray:
    """Vertex rows for points (n, 3) and one ARGB per point."""
    rows = np.zeros((len(points), 6), np.float32)
    if len(points):
        rows[:, :3] = points
        rows[:, 3] = np.asarray(colours, np.uint32).view(np.float32)
    return rows


def zone_tint_mesh(zones: tuple, selected: int | None, heights: np.ndarray,
                   step: float = CELL) -> tuple[np.ndarray, np.ndarray]:
    """One quad per owned cell, draped at terrain height plus ZONE_LIFT, in
    the zone colour at 35% alpha; the selected zone draws last, in magenta."""
    order = [i for i, _ in enumerate(zones or ()) if i != selected]
    if selected is not None and 0 <= selected < len(zones or ()):
        order.append(selected)
    cells, colours = [], []
    for index in order:
        own = zones[index].cells or ()
        if not own:
            continue
        rgb = ZONE_SELECTED_COLOUR if index == selected else zone_colour(zones[index])
        cells.append(np.array([(c[0], c[1]) for c in own], dtype=np.float64))
        colours.append(np.full(len(own), argb(rgb, ZONE_TINT_ALPHA), np.uint32))
    if not cells:
        return np.zeros((0, 6), np.float32), np.zeros(0, np.uint32)
    xy, colour = np.concatenate(cells), np.concatenate(colours)
    corners = np.array(((0, 0), (1, 0), (1, 1), (0, 1)), dtype=np.float64)
    points = ((xy[:, None, :] + corners[None]) * step).reshape(-1, 2)
    vertices = _rows(np.c_[points, _ground(heights, points, ZONE_LIFT)], np.repeat(colour, 4))
    indices = (np.arange(len(xy), dtype=np.uint32)[:, None] * 4 + _QUAD_INDICES).reshape(-1)
    return vertices, indices


def shape_surface_mesh(surface: PredictedSurface | None,
                       argb: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The pending Ramp or Plateau's predicted terrain as translucent cyan
    quads (corners 0,0 1,0 1,1 0,1, as the zone tint) ZONE_LIFT above the
    predicted heights; a cell whose four corners the shape leaves alone is
    skipped. ``argb``, a uint32 colour per sampled vertex (``surface.z``'s
    shape), colours each corner instead of the cyan (the erosion preview's
    cut and fill); any other shape raises ValueError."""
    empty = np.zeros((0, 6), np.float32), np.zeros(0, np.uint32)
    if surface is None:
        return empty
    if argb is not None:
        argb = np.asarray(argb, np.uint32)
        if argb.shape != surface.z.shape:
            raise ValueError(f"argb has shape {argb.shape}; the surface's is {surface.z.shape}")
    if surface.z.shape[0] < 2 or surface.z.shape[1] < 2:
        return empty
    touched = surface.weight > 0
    cells = touched[:-1, :-1] | touched[1:, :-1] | touched[1:, 1:] | touched[:-1, 1:]
    rows, cols = np.nonzero(cells)
    if not len(rows):
        return empty
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    points = np.empty((len(rows), 4, 3), np.float64)
    colours = np.full((len(rows), 4), SHAPE_SURFACE_COLOUR, np.uint32)
    for k, (dx, dy) in enumerate(corners):
        points[:, k, 0] = surface.x[cols + dx]
        points[:, k, 1] = surface.y[rows + dy]
        points[:, k, 2] = surface.z[rows + dy, cols + dx] + ZONE_LIFT
        if argb is not None:
            colours[:, k] = argb[rows + dy, cols + dx]
    vertices = _rows(points.reshape(-1, 3), colours.reshape(-1))
    indices = (np.arange(len(rows), dtype=np.uint32)[:, None] * 4 + _QUAD_INDICES).reshape(-1)
    return vertices, indices


def zone_centre_lines(zones: tuple[ZoneInfo, ...], heights: np.ndarray,
                      surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """A cross marker per zone centre plus a 40-unit vertical flag."""
    segments, colours = [], []
    for zone in zones or ():
        centre = zone.centre
        if centre is None or len(centre) < 2 or not all(math.isfinite(v) for v in centre[:2]):
            continue
        x, y = float(centre[0]), float(centre[1])
        z = float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0])
        segments += [((x - 10, y, z), (x + 10, y, z)), ((x, y - 10, z), (x, y + 10, z)),
                     ((x, y, z), (x, y, z + 40))]
        colours += [argb(zone_colour(zone))] * 6
    return _rows(np.asarray(segments, dtype=np.float64).reshape(-1, 3), colours)


def cell_outline_lines(cells: frozenset[tuple[int, int]], heights: np.ndarray | None, colour: int,
                       step: float = CELL) -> np.ndarray:
    """The outer edges of a set of grid cells, for the brush footprint and the
    stroke preview: cell edges, so on both views' triangle edges at the
    vertex heights."""
    cells = {(int(c[0]), int(c[1])) for c in cells or ()}
    ends = []
    for x, y in cells:
        if (x, y - 1) not in cells: ends.append(((x, y), (x + 1, y)))
        if (x, y + 1) not in cells: ends.append(((x, y + 1), (x + 1, y + 1)))
        if (x - 1, y) not in cells: ends.append(((x, y), (x, y + 1)))
        if (x + 1, y) not in cells: ends.append(((x + 1, y), (x + 1, y + 1)))
    points = np.asarray(ends, dtype=np.float64).reshape(-1, 2) * step
    return _rows(np.c_[points, _ground(heights, points, FEATURE_LIFT)], np.full(len(points), colour, np.uint32))


def _squares(centres: tuple[tuple[float, float], ...], heights: np.ndarray | None, half: float, colour: int,
             surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """A draped square of side 2 * ``half`` round each world (x, y) centre:
    four sides, each split on the terrain triangles, built at once."""
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    corners = np.array(((-half, -half), (half, -half), (half, half), (-half, half)), np.float64)
    a = (centres[:, None, :] + corners[None, :, :]).reshape(-1, 2)
    b = (centres[:, None, :] + np.roll(corners, -1, axis=0)[None, :, :]).reshape(-1, 2)
    return _draped(a, b, heights, FEATURE_LIFT, colour, surface)


def _loop(corners: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
          heights: np.ndarray | None, colour: int, surface: Surface = terrain_surface.D3D) -> np.ndarray:
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if not len(corners):
        return np.zeros((0, 6), np.float32)
    return _draped(corners, np.roll(corners, -1, axis=0), heights, FEATURE_LIFT, colour, surface)


def _cross(point: np.ndarray | tuple[float, float, float], size: int, colour: int, flag: float = 0.0) -> np.ndarray:
    x, y, z = point
    segments = [((x - size, y, z), (x + size, y, z)), ((x, y - size, z), (x, y + size, z))]
    if flag:
        segments.append(((x, y, z), (x, y, z + flag)))
    return _rows(np.asarray(segments, dtype=np.float64).reshape(-1, 3), np.full(len(segments) * 2, colour, np.uint32))


def _crosses(points: tuple[tuple[float, float], ...], heights: np.ndarray | None, size: int, colour: int,
             surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """``_cross`` at many world (x, y) points on the ground, built at once."""
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    z = np.asarray(_ground(heights, xy, FEATURE_LIFT, surface), dtype=np.float64)
    x, y = xy[:, 0], xy[:, 1]
    ends = np.stack([np.stack([x - size, y, z], 1), np.stack([x + size, y, z], 1),
                     np.stack([x, y - size, z], 1), np.stack([x, y + size, z], 1)], axis=1).reshape(-1, 3)
    return _rows(ends, np.full(len(ends), colour, np.uint32))


def feature_overlay_lines(state: FeatureOverlays, geometry=None, surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """Line rows for a FeatureOverlays: decal footprints and selection rings
    in magenta, the zone brush footprint (white) and stroke preview (green to
    paint, red to erase), the pending track polyline and markers in green and
    the dragged control point in yellow. Ground heights and draped lines are
    on ``surface``, the triangles of the view that draws them."""
    heights = getattr(geometry, "heights", None)
    parts = []
    if state.decal_footprint:
        parts.append(_loop(state.decal_footprint, heights, MAGENTA, surface))
    for corners in state.decal_selection:
        parts.append(_loop(corners, heights, MAGENTA, surface))
    if state.zone_footprint:
        parts.append(cell_outline_lines(state.zone_footprint, heights, WHITE))
    if state.zone_preview:
        parts.append(cell_outline_lines(state.zone_preview, heights, RED if state.zone_preview_mode == "erase" else GREEN))
    if state.pending_track:
        points = np.asarray([tuple(p[:3]) + (0.0,) * (3 - len(p[:3])) for p in state.pending_track], np.float64)
        points[:, 2] = np.maximum(points[:, 2], _ground(heights, points[:, :2], FEATURE_LIFT, surface))
        if len(points) > 1:
            ends = np.stack([points[:-1], points[1:]], axis=1).reshape(-1, 3)
            parts.append(_rows(ends, np.full(len(ends), GREEN, np.uint32)))
        parts += [_cross(p, 5, GREEN) for p in points]
    if state.track_drag is not None:
        x, y, z = (tuple(state.track_drag[:3]) + (0.0,) * 3)[:3]
        parts.append(_cross((x, y, max(z, float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0]))), 8, YELLOW, flag=20.0))
    measured = getattr(state, "measure", ())
    if measured:
        parts.append(draped_polyline(measured, heights, YELLOW, surface=surface))
        for x, y in measured:
            parts.append(_cross((x, y, float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0])), 5, YELLOW))
    if state.stroke_line is not None:
        parts.append(draped_polyline(state.stroke_line, heights, YELLOW, surface=surface))
    mirror = getattr(state, "mirror", None)
    if mirror is not None:
        for a, b in mirror.axes:
            parts.append(draped_polyline((a, b), heights, ORANGE, surface=surface))
        for a, b in mirror.bounds_axes:
            parts.append(draped_polyline((a, b), heights, GREY, surface=surface))
    paths = getattr(state, "balance", None)
    if paths is not None:
        # The balance report's paths (W6), draped; rebuilt only with the overlay.
        for path in paths.starts:
            parts.append(draped_polyline(path, heights, PATH_START, surface=surface))
        for path in paths.pads:
            parts.append(draped_polyline(path, heights, PATH_PAD, surface=surface))
    for outline in getattr(state, "protect", ()):
        parts.append(draped_polyline(outline, heights, PROTECT, surface=surface))
    for outline in getattr(state, "mask_polygon", ()):
        parts.append(draped_polyline(outline, heights, MASK_POLYGON, surface=surface))
    masked = getattr(state, "masked", ())
    if masked:
        parts.append(_crosses(masked, heights, 3, GREY, surface))
    selected = getattr(state, "footprint_selection", ())
    if selected:
        parts.append(_squares(selected, heights, CELL / 2, YELLOW, surface))
    shape = getattr(state, "shape", None)
    if shape is not None:
        for outline in (shape.outline, *shape.contours, *shape.images):
            parts.append(draped_polyline(outline, heights, CYAN, surface=surface))
        for x, y in shape.steep:
            parts.append(_cross((x, y, float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0])), 4, RED))
        for x, y in shape.handles:
            parts.append(_cross((x, y, float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0])), 8, YELLOW, flag=20.0))
    path = getattr(state, "path", None)
    if path is not None:
        # The Path tool (X4): the curve and its edges draped, the points as handles.
        if len(path.curve) > 1:
            for edge in path.edges:
                parts.append(draped_polyline(edge, heights, PATH_EDGE, surface=surface))
            parts.append(draped_polyline(path.curve, heights, PATH_CURVE, surface=surface))
        for x, y in path.points:
            parts.append(_cross((x, y, float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0])), 8, YELLOW, flag=20.0))
    arrival = getattr(state, "arrival", None)
    if arrival is not None:
        # The space arrival lines (M9): each guide and each crossed circle,
        # draped (flat at FEATURE_LIFT on space, which has no heights).
        for guide in arrival.guides:
            parts.append(draped_polyline((guide.start, guide.end), heights, ARRIVAL[arrival.state_of(guide)],
                                         surface=surface))
        for hazard in arrival.crossed:
            parts.append(draped_polyline(space_guides.circle(hazard), heights, ARRIVAL[hazard.kind], surface=surface))
    zones = getattr(state, "drop_zones", None)
    if zones is not None:
        # The reinforcement zones (E4, E12): each circle draped (flat on space).
        for zone in zones.zones:
            circle: np.ndarray = space_guides.circle(zone)
            colour: int = ZONES[zone.kind]
            if zone.kind == drop_zones.CAPTURE:
                starts: np.ndarray = circle[:-1:CAPTURE_DASH_PERIOD_SEGMENTS]
                ends: np.ndarray = circle[1::CAPTURE_DASH_PERIOD_SEGMENTS]
                parts.append(_draped(starts, ends, heights, FEATURE_LIFT, colour, surface))
            else:
                parts.append(draped_polyline(circle, heights, colour, surface=surface))
    handles = getattr(state, "bounds", None)
    if handles is not None:
        # The playable-bounds handles (X6): crosses at the edge midpoints,
        # the draft draped, a red cross at each object outside the bounds.
        (x0, y0), (x1, y1) = handles.rect
        for x, y in (((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)):
            parts.append(_cross((x, y, float(_ground(heights, (x, y), FEATURE_LIFT, surface)[0])), 8, YELLOW))
        if handles.draft is not None:
            (dx0, dy0), (dx1, dy1) = handles.draft
            parts.append(draped_polyline(((dx0, dy0), (dx1, dy0), (dx1, dy1), (dx0, dy1), (dx0, dy0)), heights,
                                         BOUNDS_DRAFT, surface=surface))
        if handles.outside:
            parts.append(_crosses(handles.outside, heights, 12, OUTSIDE, surface))
    return np.concatenate(parts) if parts else np.zeros((0, 6), np.float32)


def draped_polyline(points: np.ndarray | tuple[tuple[float, float], ...], heights: np.ndarray | None, colour: int,
                    lift: float = FEATURE_LIFT, surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """A polyline draped on the terrain (ground + ``lift``): split at every
    row, column and diagonal of ``surface`` it crosses, so it lies on the
    view's triangles (a review; it was sampled every 10 units on the
    bilinear ground, which sank under uneven cells)."""
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(xy) < 2:
        return np.zeros((0, 6), np.float32)
    return _draped(xy[:-1], xy[1:], heights, lift, colour, surface)


def _polyline(points: tuple[tuple[float, float, float], ...], colour: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) < 2:
        return np.zeros((0, 6), np.float32)
    ends = np.stack([points[:-1], points[1:]], axis=1).reshape(-1, 3)
    return _rows(ends, np.full(len(ends), colour, np.uint32))


def _drop_line(point: tuple[float, float, float], heights: np.ndarray | None, colour: int,
               surface: Surface = terrain_surface.D3D) -> np.ndarray:
    x, y, z = point
    ground = float(_ground(heights, (x, y), 0.0, surface)[0])
    return _rows(np.asarray(((x, y, z), (x, y, ground)), dtype=np.float64), np.full(2, colour, np.uint32))


def _box(point: tuple[float, float, float], size: float, colour: int) -> np.ndarray:
    """A wire cube of half-size ``size`` around ``point`` (12 edges)."""
    x, y, z = point
    corners = [(x + sx * size, y + sy * size, z + sz * size) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    edges = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))
    ends = np.asarray([corners[i] for edge in edges for i in edge], dtype=np.float64)
    return _rows(ends, np.full(len(ends), colour, np.uint32))


def cinematic_path_part(state: CinematicOverlays) -> tuple[tuple, tuple, tuple, tuple[int, int] | None]:
    """The fields of a CinematicOverlays that change with the document, not
    the frame: the views key their path mesh on this (Decision 5)."""
    return (state.camera_path, state.target_path, state.keys, state.selected)


def cinematic_marker_part(state: CinematicOverlays) -> tuple[tuple[float, float, float] | None, ...]:
    """The per-frame fields: the current camera and target, the dragged
    marker and the selected Move destination."""
    return (state.camera, state.target, state.drag, state.event)


def cinematic_path_lines(state: CinematicOverlays, geometry=None, surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """Line rows that follow the document: the camera path in dark blue and the
    target path in dark red, a green drop line and a small cross per key, and
    a white wire box around the selected key's marker."""
    heights = getattr(geometry, "heights", None)
    parts = []
    for lines, colour in ((state.camera_path, CAMERA_PATH), (state.target_path, TARGET_PATH)):
        for line in lines:
            parts.append(_polyline(line, colour))
    for slot, row, position in state.keys:
        parts.append(_drop_line(position, heights, GREEN, surface))
        parts.append(_cross(position, 4, CAMERA_PATH if slot == 0 else TARGET_PATH))
        if state.selected is not None and (slot, row) == tuple(state.selected):
            parts.append(_box(position, MARKER_BOX, WHITE))
    return np.concatenate(parts) if parts else np.zeros((0, 6), np.float32)


def cinematic_marker_lines(state: CinematicOverlays, geometry=None,
                           surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """Line rows that follow the frame: green drop lines from the current
    camera and target, a magenta camera-to-target line, yellow crosses for the
    current camera and target, a white wire box around the dragged marker and
    the selected Move destination in orange."""
    heights = getattr(geometry, "heights", None)
    parts = []
    for point in (state.camera, state.target):
        if point is not None:
            parts.append(_drop_line(point, heights, GREEN, surface))
            parts.append(_cross(point, 8, YELLOW))
    if state.camera is not None and state.target is not None:
        parts.append(_rows(np.asarray((state.camera, state.target), dtype=np.float64), np.full(2, MAGENTA, np.uint32)))
    if state.event is not None:
        parts.append(_cross(state.event, 8, ORANGE, flag=20.0))
    if state.drag is not None:
        parts.append(_box(state.drag, MARKER_BOX, WHITE))
    return np.concatenate(parts) if parts else np.zeros((0, 6), np.float32)


def cinematic_overlay_lines(state: CinematicOverlays, geometry=None,
                            surface: Surface = terrain_surface.D3D) -> np.ndarray:
    """Line rows for a CinematicOverlays (inventory §16 Overlays): the path
    part and the marker part together."""
    return np.concatenate([cinematic_path_lines(state, geometry, surface),
                           cinematic_marker_lines(state, geometry, surface)])
