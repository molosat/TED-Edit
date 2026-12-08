"""OpenGL 3.3 terrain widget with a recoverable initialization failure signal.

All uploads happen with the widget context current. Setters retain CPU data and
mark it dirty, allowing callers to set a model before Qt creates the context.
"""

import ctypes
import math
from dataclasses import dataclass, replace
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

import numpy as np
import shiboken6
from OpenGL import GL
from PySide6.QtCore import QEvent, QTimer, Qt, Signal
from PySide6.QtGui import QOffscreenSurface, QResizeEvent, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QWidget

from .. import terrain_surface
from ..model import MapModel
from ..overlay_shapes import (
    BrushRings,
    CinematicGuideCache,
    EMPTY_GAMEPLAY_GUIDES,
    GameplayGuideCache,
    Marker,
    PointWorld,
    Polyline,
    RangeRing,
    SelectionBox,
    WorldBounds,
    boundary_shapes,
    brush_overlay_shapes,
    build_brush_rings,
    feature_tool_guide_key,
    feature_tool_shapes,
    gameplay_guide_key,
    ground_screen_triangles,
    has_object_tool_guides,
    object_tool_shapes,
    ordered_bounds,
    placement_ghost_shapes,
    selection_gesture_screen_triangles,
    selection_box_for_object,
    selection_shapes,
    spline_screen_triangles,
    spline_shapes,
    static_guides_match_heights,
    without_feature_tool_lines,
    without_object_tool_lines,
)
from ..overlay_style import (ALPHA_MAX, ALPHA_SHIFT, COLOUR_COLUMN, GHOST_UV_STRIDE, HALF_RATIO, MODERN_STYLE, UV_COLUMN,
                             VERTEX_COLUMNS, OverlayStyle, OverlayStyleName, apply_opacity, validate_overlay_style)
from ..feature_preview import track_mesh, _texture
from ..terrain import (CELL_SIZE, TEXTURE_REPEAT_CELLS, TEXTURE_SIZE,
                       build_mesh, object_markers, texture_array)

if TYPE_CHECKING:
    from ..brushes import Brush
    from ..d3d.camera import LookThroughCamera
    from ..d3d.objects import ObjectAssets
    from ..terrain import HeightfieldGeometry


@dataclass(frozen=True)
class _StaticGroundScreen:
    key: tuple[object, ...]
    geometry: "HeightfieldGeometry"
    shapes: tuple[Polyline, ...]
    rows: np.ndarray


@dataclass
class _ScreenOverlayBuffer:
    vertex_array: int = 0
    vertex_buffer: int = 0
    uploaded_rows: np.ndarray | None = None


@dataclass
class _ContextCleanup:
    """A Python receiver that remains callable during QObject destruction."""

    view: object
    context: object
    surface: object

    def run(self):
        self.view._cleanup_context(self.context, self.surface)


def track_scroll_offset(u_scroll, v_scroll, seconds):
    """FUN_1400d62f0: frac(scroll * elapsed), including negative scroll."""
    return tuple(value - math.floor(value) for value in
                 (u_scroll * seconds, v_scroll * seconds))


def track_animation_needed(tracks, widget_visible, layer_visible=True, opacity=1.):
    if not widget_visible or not layer_visible or opacity <= 0:
        return False
    for track in tracks:
        props = dict(track.properties)
        if any(float(props.get(name, 0)) != 0 for name in ("u_scroll", "v_scroll")):
            return True
    return False


def draped_track_vertices(heights, ribbon):
    """Bilinear height in the terrain mesh's world units, plus a small lift."""
    h, w = heights.shape
    grid = np.clip(ribbon.xy / CELL_SIZE, (0, 0), (w-1, h-1))
    x, y = grid.T
    ix, iy = np.floor(grid).astype(int).T
    jx, jy = np.minimum(ix+1, w-1), np.minimum(iy+1, h-1)
    tx, ty = x-ix, y-iy
    z = ((1-ty)*((1-tx)*heights[iy, ix]+tx*heights[iy, jx])
         + ty*((1-tx)*heights[jy, ix]+tx*heights[jy, jx]))
    return np.ascontiguousarray(np.column_stack((ribbon.xy, z+.05, ribbon.uv,
                                                 ribbon.alpha)), dtype=np.float32)


@dataclass
class _TrackDraw:
    track: object
    vertices: np.ndarray
    indices: np.ndarray
    image: np.ndarray
    started: float | None = None


def fog_parameters(sample):
    """Validated clip-space distance fog, or None without a cinematic eye/target.

    FUN_14034f830: near/far come from vector3; colour from position
    (mini 0x01, DECOMPILED). The shader uses clip x/y and w for D3D depth.
    """
    if sample is None or sample.fog is None or sample.camera is None or sample.target is None:
        return None
    try:
        near, far = float(sample.fog.near), float(sample.fog.far)
        eye = np.asarray(sample.camera, dtype=float)
        if not math.isfinite(near) or not math.isfinite(far) or near >= far:
            return None
        if eye.shape != (3,) or not np.isfinite(eye).all():
            return None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    colour = np.ones(3)
    try:
        candidate = np.asarray(sample.fog.colour, dtype=float)
        if candidate.shape == (3,) and np.isfinite(candidate).all():
            colour = np.clip(candidate, 0, 1)
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return near, far, tuple(colour)


_VERTEX = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in float baked_light;
layout(location=3) in float slot;
uniform mat4 mvp;
out vec2 grid;
out vec3 fog_position;
out vec3 surface_normal;
out float light_byte;
out float vertex_slot;
void main() {
    gl_Position = mvp * vec4(position, 1.0);
    grid = position.xy / 20.0;
    fog_position = vec3(gl_Position.x, gl_Position.y, gl_Position.w);
    surface_normal = normal;
    light_byte = baked_light;
    vertex_slot = slot;
}
"""

_FRAGMENT = """#version 330 core
in vec2 grid;
in vec3 fog_position;
in vec3 surface_normal;
in float light_byte;
in float vertex_slot;
uniform sampler2DArray terrain;
uniform usampler2D corners;
uniform sampler2D overlay;
uniform sampler2D features;
uniform sampler2D features_multiply;
uniform sampler2D features_additive;
uniform vec4 features_rect;
uniform float features_opacity;
uniform bool has_features;
uniform bool has_fog;
uniform float fog_near;
uniform float fog_far;
uniform vec3 fog_colour;
uniform vec2 grid_extent;
uniform float repeat_cells;
uniform float overlay_opacity;
uniform bool has_overlay;
uniform bool has_light;
uniform bool flat_plane;
uniform vec4 playable_bounds;
uniform float outside_dim_ratio;
out vec4 colour;
void main() {
    vec2 uv = grid / repeat_cells;
    vec4 base;
    if (flat_plane) {
        base = vec4(0.5, 0.5, 0.5, 1.0);
    } else if (min(grid_extent.x, grid_extent.y) < 1.0) {
        base = texture(terrain, vec3(uv, round(vertex_slot)));
    } else {
        ivec2 cell = clamp(ivec2(floor(grid)), ivec2(0), textureSize(corners, 0)-1);
        vec2 t = clamp(grid - vec2(cell), 0.0, 1.0);
        uvec4 s = texelFetch(corners, cell, 0);
        // All four lookups share UVs/derivatives; only the array layer differs.
        vec4 bottom = mix(texture(terrain, vec3(uv, float(s.r))),
                          texture(terrain, vec3(uv, float(s.g))), t.x);
        vec4 top = mix(texture(terrain, vec3(uv, float(s.b))),
                       texture(terrain, vec3(uv, float(s.a))), t.x);
        base = mix(bottom, top, t.y);
    }
    if (has_features && !flat_plane) {
        vec2 feature_uv = (grid - features_rect.xy) / features_rect.zw;
        if (all(greaterThanEqual(feature_uv, vec2(0.0))) &&
            all(lessThanEqual(feature_uv, vec2(1.0)))) {
            vec4 drape = texture(features, feature_uv);
            base.rgb *= mix(vec3(1.0), texture(features_multiply, feature_uv).rgb, features_opacity);
            base.rgb += texture(features_additive, feature_uv).rgb * features_opacity;
            base.rgb = mix(base.rgb, drape.rgb, drape.a * features_opacity);
        }
    }
    float lambert = max(dot(normalize(surface_normal), normalize(vec3(-0.4,-0.6,1.0))), 0.0);
    float illumination = flat_plane ? 1.0 : (has_light ? light_byte : lambert);
    base.rgb *= illumination;
    if (has_overlay && !flat_plane) {
        // Align raster pixel centres with the corresponding height samples.
        vec2 overlay_uv = (grid + vec2(0.5)) / (grid_extent + vec2(1.0));
        vec4 drape = texture(overlay, overlay_uv);
        base.rgb = mix(base.rgb, drape.rgb, drape.a * overlay_opacity);
    }
    if (has_fog) {
        float factor = clamp((length(fog_position) - fog_near) /
                             (fog_far - fog_near), 0.0, 1.0);
        base.rgb = mix(base.rgb, fog_colour, factor);
    }
    if (outside_dim_ratio > 0.0 &&
        (any(lessThan(grid, playable_bounds.xy)) || any(greaterThan(grid, playable_bounds.zw)))) {
        base.rgb *= 1.0 - outside_dim_ratio;
    }
    colour = vec4(base.rgb, 1.0);
}
"""

_MARKER_VERTEX = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 rgb;
uniform mat4 mvp;
out vec3 marker_colour;
void main() { gl_Position = mvp * vec4(position,1.0); marker_colour = rgb; }
"""
_MARKER_FRAGMENT = """#version 330 core
in vec3 marker_colour;
uniform float opacity;  // 0 (never set) draws opaque; the zone tint sets 0.35, the shape surface less
out vec4 colour;
void main() { colour = vec4(marker_colour, opacity > 0.0 ? opacity : 1.0); }
"""

_SCREEN_OVERLAY_VERTEX = """#version 330 core
layout(location=0) in vec2 position;
layout(location=1) in vec4 packed_bgra;
layout(location=2) in vec2 local_position;
uniform float ghost_uv_stride;
out vec4 vertex_colour;
out vec2 ghost_position;
flat out float ghost_shape;
void main() {
    gl_Position = vec4(position, 0.0, 1.0);
    vertex_colour = packed_bgra.bgra;
    ghost_shape = round(local_position.x / ghost_uv_stride);
    ghost_position = local_position;
    ghost_position.x -= ghost_shape * ghost_uv_stride;
}
"""

_SCREEN_OVERLAY_FRAGMENT = """#version 330 core
in vec4 vertex_colour;
in vec2 ghost_position;
flat in float ghost_shape;
uniform vec4 ghost_rim_colour;
uniform float disc_fill_radius;
uniform float disc_feather;
uniform vec2 tick_feather;
out vec4 colour;
void main() {
    colour = vertex_colour;
    if (ghost_shape > 0.0) {
        float radius = length(ghost_position);
        float rim = smoothstep(disc_fill_radius, disc_fill_radius + disc_feather, radius);
        colour = mix(vertex_colour, ghost_rim_colour, rim);
        colour.a *= clamp((1.0 - radius) / disc_feather, 0.0, 1.0);
    } else if (ghost_shape < 0.0) {
        vec2 coverage = clamp((1.0 - abs(ghost_position)) / tick_feather, 0.0, 1.0);
        colour.a *= min(coverage.x, coverage.y);
    }
}
"""

SCREEN_POSITION_COMPONENTS = 2
SCREEN_COLOUR_COMPONENTS = 4
SCREEN_UV_COMPONENTS = 2
SCREEN_UV_ATTRIBUTE = 2
RGBA_CHANNEL_SHIFTS = (16, 8, 0, ALPHA_SHIFT)
FLOAT32_BYTES = np.dtype(np.float32).itemsize
EMPTY_SCREEN_ROWS = np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
EMPTY_CINEMATIC_ROWS = (EMPTY_SCREEN_ROWS, EMPTY_SCREEN_ROWS, EMPTY_SCREEN_ROWS, EMPTY_SCREEN_ROWS)

# Phase 8 X8: the reference image draped on the terrain; fragments outside
# the image (its (u, v) outside [0, 1]) are discarded.
_REFERENCE_VERTEX = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec2 uv;
uniform mat4 mvp;
out vec2 image_uv;
void main() { gl_Position = mvp * vec4(position,1.0); image_uv = uv; }
"""
_REFERENCE_FRAGMENT = """#version 330 core
in vec2 image_uv;
uniform sampler2D image;
uniform float opacity;
out vec4 colour;
void main() {
    if (image_uv.x < 0.0 || image_uv.x > 1.0 || image_uv.y < 0.0 || image_uv.y > 1.0) discard;
    vec4 texel = texture(image, image_uv);
    colour = vec4(texel.rgb, texel.a * opacity);
}
"""
REFERENCE_UNIT = 6

# The analysis tints (tint_drape) on the terrain's own vertex and index
# buffers, raised by ``lift``: each fragment takes the texel of the block of
# cells it lies in, and a clear texel draws nothing.
_TINT_VERTEX = """#version 330 core
layout(location=0) in vec3 position;
uniform mat4 mvp;
uniform float lift;
out vec2 cell;
void main() { gl_Position = mvp * vec4(position.xy, position.z + lift, 1.0); cell = position.xy / 20.0; }
"""
_TINT_FRAGMENT = """#version 330 core
in vec2 cell;
uniform sampler2D blocks;
uniform float block_cells;
uniform float opacity;
out vec4 colour;
void main() {
    ivec2 block = clamp(ivec2(floor(cell / block_cells)), ivec2(0), textureSize(blocks, 0) - 1);
    vec4 texel = texelFetch(blocks, block, 0);
    if (texel.a == 0.0) discard;
    colour = vec4(texel.rgb, opacity);
}
"""
TINT_UNIT = 7


def gl_quad_indices(indices):
    """Re-split zone_tint_mesh's quads (corners 0,0 1,0 1,1 0,1) along this
    view's terrain diagonal, (1,0) to (0,1) as build_mesh draws it. The
    shared split, 0,0 to 1,1, matches the Direct3D terrain; on a sloped cell
    half of it would sink under this mesh and fail the depth test."""
    base = np.asarray(indices, np.uint32).reshape(-1, 6)[:, :1]
    return np.ascontiguousarray((base + np.array((0, 1, 3, 1, 2, 3), np.uint32)).reshape(-1), np.uint32)


def rgb_rows(rows):
    """The shared overlay rows (x, y, z, ARGB as float, u, v) as the marker
    program's (x, y, z, r, g, b)."""
    rows = np.asarray(rows, np.float32).reshape(-1, 6)
    argb = rows[:, 3].copy().view(np.uint32)
    rgb = np.c_[(argb >> 16) & 255, (argb >> 8) & 255, argb & 255].astype(np.float32) / 255
    return np.ascontiguousarray(np.c_[rows[:, :3], rgb], dtype=np.float32)


_TRACK_VERTEX = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec2 uv;
layout(location=2) in float alpha;
uniform mat4 mvp;
out vec2 grid;
out vec2 track_uv;
out float vertex_alpha;
out vec3 world_position;
out vec3 fog_position;
void main() {
    gl_Position = mvp * vec4(position, 1.0);
    grid = position.xy / 20.0;
    track_uv = uv;
    vertex_alpha = alpha;
    world_position = position;
    fog_position = vec3(gl_Position.x, gl_Position.y, gl_Position.w);
}
"""

_TRACK_FRAGMENT = """#version 330 core
in vec2 grid;
in vec2 track_uv;
in float vertex_alpha;
in vec3 world_position;
in vec3 fog_position;
uniform sampler2D track_texture;
uniform sampler2D surface;
uniform vec2 grid_extent;
uniform vec2 scroll;
uniform bvec2 clamp_uv;
uniform vec3 eye;
uniform bool has_light;
uniform float family_opacity;
uniform bool has_fog;
uniform float fog_near;
uniform float fog_far;
uniform vec3 fog_colour;
out vec4 colour;
vec4 terrain_surface_at(vec2 coordinate) {
    ivec2 size = textureSize(surface, 0);
    if (min(size.x, size.y) < 2)
        return texture(surface, (coordinate+vec2(0.5))/vec2(size));
    ivec2 cell = clamp(ivec2(floor(coordinate)), ivec2(0), size-2);
    vec2 t = clamp(coordinate-vec2(cell), 0.0, 1.0);
    vec4 bl = texelFetch(surface, cell, 0);
    vec4 br = texelFetch(surface, cell+ivec2(1,0), 0);
    vec4 tl = texelFetch(surface, cell+ivec2(0,1), 0);
    vec4 tr = texelFetch(surface, cell+ivec2(1,1), 0);
    // Same diagonal and linear attributes as build_mesh's terrain triangles.
    if (t.x+t.y <= 1.0) return bl*(1.0-t.x-t.y)+br*t.x+tl*t.y;
    return tr*(t.x+t.y-1.0)+br*(1.0-t.y)+tl*(1.0-t.x);
}
void main() {
    if (any(lessThan(grid, vec2(0.0))) || any(greaterThan(grid, grid_extent))) discard;
    vec2 uv = track_uv + scroll;
    // Match the raster's endpoint-to-texel-centre mapping on clamped axes.
    vec2 size = vec2(textureSize(track_texture, 0));
    if (clamp_uv.x) uv.x = (clamp(uv.x, 0.0, 1.0)*(size.x-1.0)+0.5)/size.x;
    if (clamp_uv.y) uv.y = (clamp(uv.y, 0.0, 1.0)*(size.y-1.0)+0.5)/size.y;
    vec4 texel = texture(track_texture, uv);
    vec4 terrain_surface = terrain_surface_at(grid);
    vec3 N = normalize(terrain_surface.xyz);
    vec3 L = normalize(vec3(-0.4,-0.6,1.0));
    float illumination = has_light ? terrain_surface.w : max(dot(N, L), 0.0);
    vec3 H = normalize(L + normalize(eye-world_position));
    vec3 rgb = texel.rgb * illumination;
    rgb += 0.15 * pow(max(dot(N, H), 0.0), 32.0);
    if (has_fog) {
        float factor = clamp((length(fog_position)-fog_near)/(fog_far-fog_near), 0.0, 1.0);
        rgb = mix(rgb, fog_colour, factor);
    }
    colour = vec4(rgb, clamp(texel.a * vertex_alpha * family_opacity, 0.0, 1.0));
}
"""


from ..d3d.camera import EditorCamera, map_camera, for_document, editor_view_basis
from ..d3d.overlays import FocusRings, pick_terrain as terrain_hit, pick_boxes
from .viewport_input import (CameraSurface, CinematicOverlays, FeatureOverlays, ViewportInput, ObjectOverlays,
                             TRACK_PICK_PIXELS)


# The analysis tints (_draw_tint), each held in <prefix>_tex (its block
# colours), _count (the indices it draws) and _for (the overlay uploaded).
_TINT_PREFIXES = ("_slope", "_openness", "_footprint", "_symmetry", "_checkpoint", "_autopaint")


class Terrain3DView(CameraSurface, QOpenGLWidget):
    """OpenGL terrain presentation and the shared viewport editing adapter."""

    TERRAIN_SURFACE = terrain_surface.GL     # build_mesh's diagonal: overlays on the terrain follow it

    orbit_changed = Signal(object)
    camera_changed = Signal(object)
    stroke_started = Signal(float, float, str)
    stroke_moved = Signal(float, float)
    stroke_finished = Signal()
    objects_picked = Signal(object, bool)
    feature_picked = Signal(str, int, int)
    cursor_moved = Signal(float, float)
    cycle_placement = Signal(int)
    failed = Signal(str)
    first_presented = Signal(float)
    native_window_replaced = Signal(int)  # Never emitted: no device is bound to an HWND here.
    native_window_generation = 0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model = None
        self._mesh = None
        # Render readout (D11): glDraw* calls of the frame being painted, and
        # the last presented frame's count and time (frame_stats). Tests call
        # the _draw_* helpers outside paintGL, so the counter starts here.
        self._draw_calls = 0
        self._last_draw_calls = 0
        self._frame_ms = 0.
        self._markers = np.empty((0, 6), dtype=np.float32)
        self._marker_ids = ()
        self._marker_rows = {}
        self._markers_dirty = True
        self._object_overlays = ObjectOverlays()
        self._focus_rings: FocusRings | None = None
        self._feature_overlays = FeatureOverlays()
        self._feature_line_state: FeatureOverlays = self._feature_overlays
        self._cinematic_overlays = CinematicOverlays()
        self._cinematic_guides = CinematicGuideCache(self.TERRAIN_SURFACE)
        self._gameplay_guides = GameplayGuideCache(self.TERRAIN_SURFACE)
        self._range_rings: tuple[RangeRing, ...] = ()
        self._range_water_world = 0.0
        self._zones = ((), -1, False)          # (zones, selected index, visible)
        self._zone_vao = self._zone_vbo = self._zone_ebo = 0
        self._zone_count, self._zone_dirty = 0, True
        # Phase 8 X2 and X3: the slope heat map and the footprints; X6: the
        # Openness and Symmetry differences tints, by key; X8's checkpoint
        # differences and X10's auto-paint tint. Each is drawn on the terrain's
        # own buffers with its block colours, uploaded once per result.
        self._slope_overlay = self._footprint_overlay = None
        self._tint_overlays = {}
        self._tint_program = 0
        for prefix in _TINT_PREFIXES:
            setattr(self, prefix + "_tex", 0)
            setattr(self, prefix + "_count", 0)
            setattr(self, prefix + "_for", None)
        # X10's erosion surface: the worker's mesh, uploaded once per preview.
        self._generator_surface = None
        self._generator_vao = self._generator_vbo = self._generator_ebo = 0
        self._generator_count, self._generator_for = 0, None
        # Phase 7 W1: the pending shape's predicted surface, rebuilt for a new
        # PredictedSurface only (identity), as the Direct3D overlay scene does.
        self._shape_vao = self._shape_vbo = self._shape_ebo = 0
        self._shape_count, self._shape_surface_for = 0, None
        self._feature_rows = None              # (key, held objects, rows)
        self._cinematic_marker_rows = None     # (key, geometry, rows): the per-frame cinematic markers
        self._drag_preview = {}
        self._object_vao = self._object_vbo = 0
        # Phase 8 X8: View > Grid's draped lines (uploaded once per segments
        # array) and View > Compass (drawn from each frame's matrices).
        self._grid_lines = None
        self._grid_vao = self._grid_vbo = 0
        self._grid_count, self._grid_for = 0, None
        self._compass_visible = False
        self._compass_vao = self._compass_vbo = 0
        self._compass_count, self._compass_for = 0, None  # the uploaded compass: its rows, compass.key()
        # The reference image (X8): (rgba, vertices, triangles, opacity) as set,
        # its texture (uploaded once per rgba) and mesh (once per vertices).
        self._reference = None
        self._reference_program = self._reference_tex = 0
        self._reference_tex_for = None
        self._reference_vao = self._reference_vbo = self._reference_ebo = 0
        self._reference_count, self._reference_for = 0, None
        self._textures = None
        self._slot_images = {}
        self._overlay = None
        self._features = None
        self._features_multiply = self._features_additive = None
        self._features_rect = (0., 0., 1., 1.)
        self._features_opacity = 1.0
        self._features_dirty = True
        self._overlay_opacity = 0.5
        self._show_objects = True
        self._draft_hidden_objects: frozenset[int] = frozenset()
        self._overlay_style: OverlayStyleName = "legacy"
        self._object_guide_key: tuple[object, ...] | None = None
        self._object_guide_rows: np.ndarray = EMPTY_SCREEN_ROWS
        self._feature_guide_key: tuple[object, ...] | None = None
        self._feature_guide_rows: np.ndarray = EMPTY_SCREEN_ROWS
        self._gameplay_screen_key: tuple[object, ...] | None = None
        self._gameplay_screen_shapes: tuple[tuple[Polyline | Marker, ...], ...] = EMPTY_GAMEPLAY_GUIDES
        self._gameplay_screen_rows: tuple[np.ndarray, ...] = tuple(EMPTY_SCREEN_ROWS for _ in EMPTY_GAMEPLAY_GUIDES)
        self._selection_gesture_key: tuple[object, ...] | None = None
        self._selection_gesture_rows: np.ndarray = EMPTY_SCREEN_ROWS
        self._object_screen_rows: np.ndarray = EMPTY_SCREEN_ROWS
        self._screen_guides = _ScreenOverlayBuffer()
        self._screen_cinematic_lines = _ScreenOverlayBuffer()
        self._screen_cinematic_keys = _ScreenOverlayBuffer()
        self._screen_cinematic_markers = _ScreenOverlayBuffer()
        self._ground_screen_key: tuple[object, ...] | None = None
        self._ground_screen_rows: np.ndarray = EMPTY_SCREEN_ROWS
        self._static_ground_screen: _StaticGroundScreen | None = None
        self._brush_rings: BrushRings | None = None
        self._combined_screen_sources: tuple[np.ndarray, ...] = ()
        self._cinematic_screen_key: tuple[object, ...] | None = None
        self._cinematic_screen_shapes: tuple[tuple[Polyline | Marker, ...], ...] = ((), (), (), ())
        self._cinematic_screen_rows: tuple[np.ndarray, ...] = EMPTY_CINEMATIC_ROWS
        self._combined_screen_rows: np.ndarray = EMPTY_SCREEN_ROWS
        self._selection_assets: ObjectAssets | None = None
        self._selection_ground_boxes: tuple[tuple[int, ...], tuple[SelectionBox, ...]] | None = None
        self._playable_bounds: WorldBounds | None = None
        self._outside_dim_visible = False
        self._screen_spline_program = 0
        self._show_light = True
        self._mesh_dirty = self._textures_dirty = self._overlay_dirty = True
        self._program = self._marker_program = 0
        self._vao = self._vbo = self._ebo = 0
        self._marker_vao = self._marker_vbo = 0
        self._terrain_tex = self._corners_tex = self._overlay_tex = self._features_tex = 0
        self._features_multiply_tex = self._features_additive_tex = 0
        self._gl_context = None
        self._cleanup_surface = None
        self._context_destroyed_callback = None
        self._last_mouse = None
        self._camera = EditorCamera((0, 0, 0), 55, -90, 500)
        self.look_through = None
        self._document = None
        self._tool = self._brush = self._hover = None
        self._selection = ()
        self._track_selection = (-1, -1)
        self._outline = ()
        self._brush_vao = self._brush_vbo = 0
        self._brush_dirty = True
        self._overlay_requested = (None, .5)
        from ..controllers import Controllers
        from ..session import Session
        # Parented, so Qt deletes it with the view: dropped parentless, it and
        # its Qt children sat in a cycle the collector finalized later.
        self._input_controllers = Controllers(Session(self))
        self.input = ViewportInput(self, self._input_controllers)
        self._radius = 100.0
        self._framed = True
        self._failure = None
        self._cinematic_camera = None
        self._tracks = []
        self._track_signature = None
        self._tracks_visible = True
        self._tracks_opacity = 1.
        self._tracks_dirty = True
        self._track_gl = []
        self._track_program = self._surface_tex = 0
        self._track_timer = QTimer(self)
        self._track_timer.setInterval(33)
        self._track_timer.timeout.connect(self._animate_tracks)
        self._suspended = False
        self._awaiting_present = False
        self._resume_needs_frame = False
        self._pending_resize = False
        self._framebuffer_geometry = None
        # Configure Qt only once lifecycle callbacks can use all view state.
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        self.setFormat(fmt)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.frameSwapped.connect(self._frame_swapped)
        self.setMouseTracking(True)

    def _sync_track_timer(self):
        running = (self._failure is None and not self._suspended and track_animation_needed(
            (item.track for item in self._tracks), self.isVisible(),
            self._tracks_visible, self._tracks_opacity))
        if running:
            if not self._track_timer.isActive():
                self._track_timer.start()
        else:
            self._track_timer.stop()

    def _animate_tracks(self):
        self._sync_track_timer()
        if self._track_timer.isActive():
            self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if self._pending_resize and not self._suspended:
            self.resizeEvent(QResizeEvent(self.size(), self.size()))
        self._sync_track_timer()

    def hideEvent(self, event):
        self._track_timer.stop()
        super().hideEvent(event)

    def _frame_swapped(self):
        if (self._awaiting_present and not self._suspended and not self._resume_needs_frame
                and self._failure is None):
            self._awaiting_present = False
            self.first_presented.emit(perf_counter())

    def expect_first_present(self):
        self._awaiting_present = True
        self.update()

    @property
    def rendering_suspended(self):
        return self._suspended

    def suspend_rendering(self):
        self._suspended = True
        self.cancel_gestures()
        self._resume_needs_frame = True
        self._track_timer.stop()
        self.setUpdatesEnabled(False)

    def resume_rendering(self):
        # Resolve posted chrome requests while resize events still coalesce.
        self.setUpdatesEnabled(False)
        QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        self._suspended = False
        if self._pending_resize and self.isVisible():
            # Qt's resize handler also sends a paint event. Keep updates off
            # until the final FBO exists, then request one asynchronous frame.
            self.resizeEvent(QResizeEvent(self.size(), self.size()))
        self.setUpdatesEnabled(True)
        self._sync_track_timer()
        self.update()

    @property
    def tracks_visible(self) -> bool:
        return self._tracks_visible and self._tracks_opacity > 0

    def resizeEvent(self, event):
        if self._suspended:
            # Qt's resizeEvent recreates the FBO even with updates disabled.
            # Only deliver the final size, after all destination layout work.
            self._pending_resize = True
            return
        self._pending_resize = False
        geometry = (event.size(), self.devicePixelRatioF())
        if self.isValid() and geometry == self._framebuffer_geometry:
            return
        super().resizeEvent(event)
        self._framebuffer_geometry = geometry

    def cancel_gestures(self) -> None:
        self.input.cancel()
        self.set_hover(None)
        self._last_mouse = None
        if QWidget.mouseGrabber() is self:
            self.releaseMouse()

    def set_tracks(self, tracks, textures=None, visible=True, opacity=1.):
        if not math.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("Track opacity must be in 0..1")
        textures = textures or {}
        tracks = tuple(tracks or ())
        signature = (tracks, tuple((name, id(image)) for name, image in sorted(textures.items())))
        if signature != self._track_signature:
            previous = {item.track: item.started for item in self._tracks}
            prepared = []
            if self._model is not None and self._model.heights is not None:
                for track in tracks:
                    ribbon = track_mesh(track)
                    image = _texture(textures.get(track.texture.lower()))
                    if ribbon is None or image is None or not np.any(ribbon.alpha > 0):
                        continue
                    prepared.append(_TrackDraw(track, draped_track_vertices(self._model.heights, ribbon),
                        np.ascontiguousarray(ribbon.triangles.ravel()),
                        np.ascontiguousarray(np.clip(image, 0, 255), dtype=np.uint8), previous.get(track)))
            self._tracks = prepared
            self._track_signature = signature
            self._tracks_dirty = True
        self._tracks_visible, self._tracks_opacity = bool(visible), float(opacity)
        self._sync_track_timer()
        self.update()

    def set_document(self, document):
        self._cache_ground_bounds(document)
        if document is self._document:
            return
        self._document = document
        self.reset_map_camera()

    def reset_map_camera(self):
        pose = map_camera(self._document)
        if pose is not None:
            self.camera = pose
        else:
            self.reset_camera()

    def set_tool(self, tool):
        self._tool = tool
        self.input.set_effective_tool(tool)
        self._apply_overlay()

    def set_brush(self, brush: "Brush | None") -> None:
        if self._brush == brush:
            return
        self._brush = brush
        self._brush_rings = None
        self._push_brush()

    @property
    def hidden_objects(self):
        return getattr(self, "_hidden_objects", frozenset())

    @property
    def locked_objects(self):
        return getattr(self, "_locked_objects", frozenset())

    def set_locked_objects(self, ids: frozenset[int]):
        """Locked layers' objects (P8-D11): drawn, never picked."""
        self._locked_objects = frozenset(ids)

    def warm_ghost_types(self, crcs):
        """The GL view draws ghosts as markers: nothing to warm (X5)."""

    def set_hidden_objects(self, ids: frozenset[int]) -> None:
        self._hidden_objects = frozenset(ids)
        self._refresh_markers()
        self.request_frame()

    def set_draft_hidden_objects(self, ids: frozenset[int]) -> None:
        if ids == self._draft_hidden_objects:
            return
        self._draft_hidden_objects = ids
        self._refresh_markers()
        self.request_frame()

    def set_selection(self, ids):
        self._selection = tuple(ids or ())
        self.request_frame()

    def set_object_overlays(self, overlays: ObjectOverlays):
        if overlays != self._object_overlays:
            self._object_overlays = overlays
            self.request_frame()

    def set_focus_rings(self, rings: FocusRings | None) -> None:
        if self._focus_rings is not rings:
            self._focus_rings = rings
            self.request_frame()

    @property
    def overlay_style(self) -> OverlayStyleName:
        return self._overlay_style

    def set_overlay_style(self, name: str) -> None:
        style: OverlayStyleName = validate_overlay_style(name)
        if style == self._overlay_style:
            return
        self._overlay_style = style
        self._cache_feature_line_state()
        self._push_brush()
        self.request_frame()

    def _refresh_markers(self) -> None:
        self._selection_ground_boxes = None
        model = self._model
        hidden: frozenset[int] = self.hidden_objects | self._draft_hidden_objects
        visible = tuple(o for o in model.objects if o.objectid not in hidden) if model else ()
        self._marker_ids = tuple(o.objectid for o in visible)
        self._marker_rows = {oid: i for i, oid in enumerate(self._marker_ids)}
        self._markers = object_markers(replace(model, objects=visible)) if model else np.empty((0, 6), np.float32)
        self._base_markers = self._markers.copy()
        self._markers_dirty = True
        strokes = self.input.controllers.strokes
        if model is not None and strokes.active and strokes.document is self._document:
            self._preview_height_markers(strokes)

    def _preview_height_markers(self, strokes):
        from ..terrain import sample_height
        window, plane = self.input.controllers.pending_window or (None, None)
        bounds = strokes.bounds
        if plane == "heights" and window is not None:
            rows, columns = window
            bounds = (rows.start, rows.stop, columns.start, columns.stop)
        if bounds is None:
            return
        # The same bilinear support/edge clamp as the release-time reseat.
        for obj in strokes.document._reseat_candidates(strokes.offsets, bounds):
            i = self._marker_rows.get(obj.objectid)
            if i is None:
                continue
            z = float(np.float32(sample_height(self._model.heights, *obj.position[:2])
                                 + strokes.offsets[obj.objectid]))
            self._markers[2*i:2*i+2, 2] = (z+1, z+21)
            self._base_markers[2*i:2*i+2, 2] = (z+1, z+21)
            self._markers_dirty = True

    def set_object_drag_preview(self, positions: dict[int, PointWorld]) -> None:
        if positions != self._drag_preview:
            self._selection_ground_boxes = None
            changed = set(positions) | set(self._drag_preview)
            self._drag_preview = dict(positions)
            for oid in changed:
                i = getattr(self, "_marker_rows", {}).get(oid)
                if i is None: continue
                self._markers[2*i:2*i+2] = self._base_markers[2*i:2*i+2]
                if oid in positions:
                    x, y, z = positions[oid]
                    self._markers[2*i:2*i+2, :3] = ((x,y,z+1), (x,y,z+21))
            self._markers_dirty = True
            self.request_frame()

    def object_pick_boxes(self, oids=None):
        """Centre and half extents of each object's marker line, for every
        object or only ``oids``: one array pass, not one numpy call per object
        (1971 objects on a real map cost about 30 ms per frame that way)."""
        if oids is None:
            ids, lines = self._marker_ids, self._markers[:, :3].reshape(-1, 2, 3)
        else:
            pairs = [(oid, row) for oid in oids if (row := self._marker_rows.get(oid)) is not None]
            ids = [oid for oid, _row in pairs]
            lines = self._markers[:, :3].reshape(-1, 2, 3)[[row for _oid, row in pairs]]
        centres = lines.mean(axis=1)
        extents = np.maximum((lines.max(axis=1)-lines.min(axis=1))/2, 10.)
        return dict(zip(ids, zip(centres, extents)))

    def object_overlay_vertices(self) -> np.ndarray:
        from ..d3d.overlays import ghost_list, object_overlay_lines
        state: ObjectOverlays = self._object_overlays
        if self._overlay_style == "modern":
            state = without_object_tool_lines(state)
        elif state.placed_splines:
            state = replace(state, placed_splines=())
        parts = []
        if self._show_objects and self._overlay_style == "legacy":
            for oid, (centre, extents) in self.object_pick_boxes(self._selection).items():
                corners = np.array([centre+extents*np.array((x, y, z)) for x, y, z in
                    ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))])
                edges = (0,1,1,2,2,3,3,0,4,5,5,6,6,7,7,4,0,4,1,5,2,6,3,7)
                points = corners[list(edges)]
                parts.append(np.c_[points, np.tile((1., 0., 1.), (24, 1))])
        lines = object_overlay_lines(state, self._heightfield_geometry() if self._model is not None
                                      and self._model.heights is not None else None, surface=self.TERRAIN_SURFACE)
        if len(lines): parts.append(np.c_[lines[:, :3], np.tile((1., 1., 0.), (len(lines), 1))])
        for _, (x, y, z), heading in ghost_list(state):
            angle = math.radians(heading)
            points = ((x-8,y,z+2),(x+8,y,z+2),(x,y-8,z+2),(x,y+8,z+2),
                      (x,y,z+2),(x,y,z+22),(x,y,z+2),(x-20*math.sin(angle),y+20*math.cos(angle),z+2))
            parts.append(np.c_[points, np.tile((1., 1., 0.), (8, 1))])
        return np.ascontiguousarray(np.concatenate(parts) if parts else np.empty((0, 6)), dtype=np.float32)

    def object_overlay_screen_rows(self, width_px: int, height_px: int, ratio: float) -> np.ndarray:
        if self._overlay_style != "modern":
            return EMPTY_SCREEN_ROWS
        state: ObjectOverlays = self._object_overlays
        features: FeatureOverlays = self._feature_overlays
        if not self.tracks_visible and features.selected_track is not None:
            features = replace(features, selected_track=None, track_active_index=None, track_drag=None)
        feature_key: tuple[object, ...] = feature_tool_guide_key(features)
        gameplay_key: tuple[object, ...] = gameplay_guide_key(features)
        rings: tuple[RangeRing, ...] = self._range_rings if self.input.effective_tool != "Tracks" else ()
        has_object_guides: bool = has_object_tool_guides(state)
        if not (has_object_guides or any(feature_key) or any(gameplay_key) or rings):
            return EMPTY_SCREEN_ROWS
        has_heights: bool = self._model is not None and self._model.heights is not None
        geometry: HeightfieldGeometry | None = self._heightfield_geometry() if has_heights else None
        if geometry is not None and not geometry.valid:
            geometry = None
        camera: EditorCamera | LookThroughCamera = self.look_through or self._camera
        _world, view, projection = camera.matrices(*self.view_size())
        screen_key: tuple[object, ...] = width_px, height_px, ratio, view.tobytes(), projection.tobytes()
        guides: ObjectOverlays = replace(state, marquee=None, lasso=()) if state.marquee or state.lasso else state
        object_key: tuple[object, ...] | None = (guides, geometry, screen_key) if has_object_guides else None
        feature_screen_key: tuple[object, ...] | None = (
            (feature_key, geometry, screen_key) if any(feature_key) else None
        )
        gameplay: tuple[tuple[Polyline | Marker, ...], ...] = self._gameplay_guides.parts(
            features, geometry, rings, self._range_water_world if rings else 0.0,
        )
        gesture_key: tuple[object, ...] = (state.marquee, state.lasso, width_px, height_px, ratio)
        objects_changed: bool = object_key != self._object_guide_key
        features_changed: bool = feature_screen_key != self._feature_guide_key
        projection_changed: bool = screen_key != self._gameplay_screen_key
        gameplay_changed: bool = projection_changed or gameplay is not self._gameplay_screen_shapes
        gesture_changed: bool = gesture_key != self._selection_gesture_key
        if objects_changed:
            self._object_guide_rows = self._project_object_guides(
                guides, geometry, view, projection, width_px, height_px, ratio,
            ) if object_key is not None else EMPTY_SCREEN_ROWS
            self._object_guide_key = object_key
        if features_changed:
            heights: np.ndarray | None = geometry.heights if geometry is not None else None
            self._feature_guide_rows = ground_screen_triangles(
                feature_tool_shapes(features, heights, self.TERRAIN_SURFACE), view, projection, width_px, height_px, ratio,
            ) if feature_screen_key is not None else EMPTY_SCREEN_ROWS
            self._feature_guide_key = feature_screen_key
        if gameplay_changed:
            self._gameplay_screen_rows = tuple(
                (ground_screen_triangles(shapes, view, projection, width_px, height_px, ratio)
                 if shapes else EMPTY_SCREEN_ROWS)
                if projection_changed or shapes is not previous else rows
                for shapes, previous, rows in zip(
                    gameplay, self._gameplay_screen_shapes, self._gameplay_screen_rows,
                )
            )
            self._gameplay_screen_shapes = gameplay
            self._gameplay_screen_key = screen_key
        if gesture_changed:
            self._selection_gesture_rows = selection_gesture_screen_triangles(state, width_px, height_px, ratio)
            self._selection_gesture_key = gesture_key
        if objects_changed or features_changed or gameplay_changed or gesture_changed:
            parts: tuple[np.ndarray, ...] = (self._object_guide_rows, self._feature_guide_rows,
                                             *self._gameplay_screen_rows, self._selection_gesture_rows)
            populated: list[np.ndarray] = [rows for rows in parts if len(rows)]
            self._object_screen_rows = np.concatenate(populated) if populated else EMPTY_SCREEN_ROWS
        return self._object_screen_rows

    def _project_object_guides(
        self, state: ObjectOverlays, geometry: "HeightfieldGeometry | None", view: np.ndarray,
        projection: np.ndarray, width_px: int, height_px: int, ratio: float,
    ) -> np.ndarray:
        spline_and_ghosts: tuple[Polyline | Marker, ...] = (
            *spline_shapes(state, geometry, self.TERRAIN_SURFACE), *placement_ghost_shapes(state),
        )
        spline: np.ndarray = spline_screen_triangles(
            spline_and_ghosts, view, projection, width_px, height_px, ratio, analytic_ghosts=True,
        )
        ground: np.ndarray = ground_screen_triangles(
            object_tool_shapes(state, geometry, self.TERRAIN_SURFACE), view, projection, width_px, height_px, ratio,
        )
        if not len(ground):
            return spline
        return np.concatenate((spline, ground)) if len(spline) else ground

    def ground_overlay_screen_rows(
        self, width_px: int, height_px: int, ratio: float
    ) -> np.ndarray:
        if self._overlay_style != "modern":
            return EMPTY_SCREEN_ROWS
        selected: tuple[SelectionBox, ...] = self._selected_ground_boxes()
        centre: PointWorld | None = (
            (*self._hover, 0.0) if self._hover is not None else None
        )
        has_brush: bool = centre is not None and self._brush is not None
        has_ground_guides: bool = (
            bool(selected) or has_brush or self._playable_bounds is not None
        )
        if not has_ground_guides:
            return EMPTY_SCREEN_ROWS
        mirror = self._feature_overlays.mirror
        geometry: HeightfieldGeometry = self._heightfield_geometry()
        camera: EditorCamera | LookThroughCamera = self.look_through or self._camera
        _world, view, projection = camera.matrices(*self.view_size())
        static_key: tuple[object, ...] = (
            selected,
            self._playable_bounds,
            width_px,
            height_px,
            ratio,
            view.tobytes(),
            projection.tobytes(),
        )
        key: tuple[object, ...] = (*static_key, id(geometry), self._hover, self._brush, mirror)
        if key == self._ground_screen_key:
            return self._ground_screen_rows
        heights: np.ndarray | None = geometry.pick_heights if geometry.valid else None
        cached: _StaticGroundScreen | None = self._static_ground_screen
        if cached is not None and self._static_guides_match(cached, static_key, geometry):
            if cached.geometry is not geometry:
                cached = replace(cached, geometry=geometry)
        else:
            rings: tuple[Polyline, ...] = selection_shapes(selected, heights, self.TERRAIN_SURFACE)
            boundary: tuple[Polyline, ...] = boundary_shapes(
                self._playable_bounds, heights, self.TERRAIN_SURFACE
            )
            shapes: tuple[Polyline, ...] = (*boundary, *rings)
            rows: np.ndarray = ground_screen_triangles(
                shapes, view, projection, width_px, height_px, ratio
            )
            cached = _StaticGroundScreen(static_key, geometry, shapes, rows)
        self._static_ground_screen = cached
        brush: "Brush | None" = self._brush
        if self._brush_rings is None and brush is not None:
            self._brush_rings = build_brush_rings(brush, brush.radius, brush.falloff)
        brush_shapes: tuple[Polyline | Marker, ...] = brush_overlay_shapes(
            centre, brush, mirror, heights, self.TERRAIN_SURFACE, rings=self._brush_rings
        )
        brush_rows: np.ndarray = ground_screen_triangles(
            brush_shapes, view, projection, width_px, height_px, ratio
        )
        self._ground_screen_rows = brush_rows if len(brush_rows) else cached.rows
        if len(cached.rows) and len(brush_rows):
            self._ground_screen_rows = np.concatenate((cached.rows, brush_rows))
        self._ground_screen_key = key
        return self._ground_screen_rows

    def _static_guides_match(
        self,
        cached: _StaticGroundScreen,
        key: tuple[object, ...],
        geometry: "HeightfieldGeometry",
    ) -> bool:
        if cached.key != key:
            return False
        if cached.geometry is geometry:
            return True
        if cached.geometry.valid != geometry.valid:
            return False
        if not geometry.valid:
            return True
        return static_guides_match_heights(cached.shapes, geometry.pick_heights, self.TERRAIN_SURFACE)

    def set_selection_assets(self, assets: "ObjectAssets | None") -> None:
        if assets is self._selection_assets:
            return
        self._selection_assets = assets
        self._selection_ground_boxes = None
        self.request_frame()

    def set_playable_bounds(self, bounds: WorldBounds | None) -> None:
        if bounds != self._playable_bounds:
            self._playable_bounds = bounds
            self.request_frame()

    def set_outside_dim_visible(self, visible: bool) -> None:
        if visible != self._outside_dim_visible:
            self._outside_dim_visible = visible
            self.request_frame()

    def _selected_ground_boxes(self) -> tuple[SelectionBox, ...]:
        has_visible_selection: bool = self._show_objects and bool(self._selection)
        if not has_visible_selection or self._model is None:
            return ()
        cached_boxes: tuple[tuple[int, ...], tuple[SelectionBox, ...]] | None = (
            self._selection_ground_boxes
        )
        if cached_boxes is not None and cached_boxes[0] == self._selection:
            return cached_boxes[1]
        wanted: set[int] = set(self._selection).intersection(self._marker_rows)
        boxes: tuple[SelectionBox, ...] = ()
        if wanted:
            boxes = tuple(
                selection_box_for_object(
                    selected,
                    self._drag_preview.get(selected.objectid, selected.position),
                    self._selection_assets,
                )
                for selected in self._model.objects
                if selected.objectid in wanted
            )
        self._selection_ground_boxes = self._selection, boxes
        return boxes

    def set_track_selection(self, index: int = -1, point: int = -1) -> None:
        self._track_selection = (int(index), int(point))
        self.input.sync_track_guides()
        self.request_frame()

    def set_feature_overlays(self, overlays: FeatureOverlays) -> None:
        if overlays != self._feature_overlays:
            mirrored = overlays.mirror != self._feature_overlays.mirror
            self._feature_overlays = overlays
            self._cache_feature_line_state()
            if mirrored:
                self._push_brush()     # the brush outline's mirrored images (W4)
            self.request_frame()

    def _cache_feature_line_state(self) -> None:
        state: FeatureOverlays = self._feature_overlays
        self._feature_line_state = without_feature_tool_lines(state) if self._overlay_style == "modern" else state

    def set_range_rings(self, rings: tuple[RangeRing, ...], water_world: float = 0.0) -> None:
        if (rings, water_world) != (self._range_rings, self._range_water_world):
            self._range_rings, self._range_water_world = rings, water_world
            if self.overlay_style == "modern":
                self.request_frame()

    def set_cinematic_overlays(self, overlays: CinematicOverlays) -> None:
        overlays = self.input.refresh_cinematic_hover_overlay(overlays)
        if overlays != self._cinematic_overlays:
            self._cinematic_overlays = overlays
            self.request_frame()

    def set_slope_overlay(self, overlay):
        """The slope heat map (X2): a ``slope_map.SlopeMap`` or None (which
        forgets the uploaded one, as ``set_tint_overlay``)."""
        if overlay is not self._slope_overlay:
            self._slope_overlay = overlay
            if overlay is None:
                self._slope_count, self._slope_for = 0, None
            self.request_frame()

    def set_footprint_overlay(self, overlay):
        """The footprints (X3): a ``footprints.FootprintMap`` or None (which
        forgets the uploaded one, as ``set_tint_overlay``)."""
        if overlay is not self._footprint_overlay:
            self._footprint_overlay = overlay
            if overlay is None:
                self._footprint_count, self._footprint_for = 0, None
            self.request_frame()

    def set_grid_lines(self, segments):
        """View > Grid (X8): float32 (n, 2, 3) draped segments, or None."""
        if segments is not self._grid_lines:
            self._grid_lines = segments
            self.request_frame()

    def grid_line_count(self):
        return 0 if self._grid_lines is None else len(self._grid_lines)

    def set_reference(self, rgba, vertices, quads, opacity):
        """The reference image (X8): an RGBA texture draped on the terrain
        (reference_image.drape's vertices and quads, split here along this
        view's terrain diagonal, build_mesh's); ``rgba`` None draws nothing."""
        if rgba is None:
            self._reference = None
        else:
            self._reference = (rgba, vertices, self.TERRAIN_SURFACE.triangles(quads), float(opacity))
        self.request_frame()

    def reference_triangle_count(self):
        return 0 if self._reference is None else len(self._reference[2]) // 3

    def set_compass(self, visible):
        """View > Compass (X8): drawn last in each frame, depth test off."""
        if bool(visible) != self._compass_visible:
            self._compass_visible = bool(visible)
            self.request_frame()

    def compass_visible(self):
        return self._compass_visible

    def set_tint_overlay(self, key, overlay):
        """A tint ("openness", "symmetry", "checkpoint" or X10's "autopaint"):
        its result or None. None also forgets the uploaded one (its count and
        the overlay it was built from, which can hold whole-map arrays); the
        texture is kept for the next one."""
        if overlay is not self._tint_overlays.get(key):
            if overlay is None:
                self._tint_overlays.pop(key, None)
                prefix = "_" + key
                if prefix in _TINT_PREFIXES:
                    setattr(self, prefix + "_count", 0)
                    setattr(self, prefix + "_for", None)
            else:
                self._tint_overlays[key] = overlay
            self.request_frame()

    def set_generator_surface(self, preview):
        """The erosion preview (X10): its surface mesh, built on the worker,
        drawn as the predicted-surface x-ray; None removes it (the buffers
        are kept for the next preview and freed with the view's resources)."""
        if preview is not self._generator_surface:
            self._generator_surface = preview
            if preview is None:
                self._generator_count, self._generator_for = 0, None
            self.request_frame()

    def set_zones(self, zones, selected=-1, visible=False):
        """AI zones as a 35% cell tint with centre markers, the selected zone in
        magenta: the same geometry the Direct3D view draws."""
        state = (tuple(zones or ()), int(selected), bool(visible))
        if state != self._zones:
            self._zones = state
            self._zone_dirty = True
            self.request_frame()

    def _track_selection_rows(self):
        """The current track's spline and control points in the Tracks tool,
        the selected point in yellow."""
        from ..d3d.overlays import GREEN, YELLOW, _cross, _rows
        index, point = getattr(self, "_track_selection", (-1, -1))
        model = self._model
        if self.input.effective_tool != "Tracks" or model is None or not 0 <= index < len(model.tracks or ()):
            return np.zeros((0, 6), np.float32)
        points = np.asarray([(tuple(p[:3]) + (0., 0., 0.))[:3] for p in model.tracks[index].points], np.float64)
        if not len(points):
            return np.zeros((0, 6), np.float32)
        if model.heights is not None:          # the markers' ground: this view's triangles
            ground = self.TERRAIN_SURFACE.heights_at(self._heightfield_geometry().heights, points[:, 0], points[:, 1])
            points[:, 2] = np.maximum(points[:, 2], ground + 1.)
        parts = [_cross(p, 6, YELLOW if i == point else GREEN, flag=12.) for i, p in enumerate(points)]
        if len(points) > 1:
            ends = np.stack([points[:-1], points[1:]], axis=1).reshape(-1, 3)
            parts.append(_rows(ends, np.full(len(ends), GREEN, np.uint32)))
        return np.concatenate(parts)

    def feature_overlay_vertices(self):
        """The feature lines as marker rows, rebuilt only when the gesture state,
        the zones, the track selection or the terrain change, as the Direct3D
        scene keys its line mesh: never per frame."""
        from ..d3d import overlays
        geometry = (self._heightfield_geometry() if self._model is not None
                    and self._model.heights is not None else None)
        zones, _, visible = self._zones
        zones = zones if visible else ()
        # The entry holds the objects whose ids it keys on, so no id is reused.
        held = (zones, geometry, self._model)
        state: FeatureOverlays = self._feature_line_state
        is_legacy: bool = self.overlay_style == "legacy"
        cinematic: tuple[object, ...] = overlays.cinematic_path_part(self._cinematic_overlays) if is_legacy else ()
        key = (state, cinematic, tuple(map(id, held)),
               self.input.effective_tool, self._overlay_style, getattr(self, "_track_selection", (-1, -1)))
        cached = self._feature_rows
        if cached is not None and cached[0] == key:
            return cached[2]
        surface = self.TERRAIN_SURFACE
        parts: list[np.ndarray] = [overlays.feature_overlay_lines(state, geometry, surface)]
        if is_legacy:
            parts.extend((self._track_selection_rows(),
                          overlays.cinematic_path_lines(self._cinematic_overlays, geometry, surface)))
        if zones:
            parts.append(overlays.zone_centre_lines(zones, None if geometry is None else geometry.heights, surface))
        rows = rgb_rows(np.concatenate(parts))
        self._feature_rows = (key, held, rows)
        return rows

    def cinematic_marker_vertices(self) -> np.ndarray:
        """The per-frame cinematic markers (current camera and target, the
        dragged marker, the Move destination), keyed on the frame part alone so
        playback never rebuilds the paths."""
        from ..d3d import overlays
        if self.overlay_style == "modern":
            return EMPTY_SCREEN_ROWS
        geometry = (self._heightfield_geometry() if self._model is not None
                    and self._model.heights is not None else None)
        key = (overlays.cinematic_marker_part(self._cinematic_overlays), id(geometry))
        cached = self._cinematic_marker_rows
        if cached is not None and cached[0] == key:
            return cached[2]
        rows = rgb_rows(overlays.cinematic_marker_lines(self._cinematic_overlays, geometry, self.TERRAIN_SURFACE))
        self._cinematic_marker_rows = (key, geometry, rows)
        return rows

    def cinematic_overlay_screen_rows(
        self, width_px: int, height_px: int, ratio: float,
    ) -> tuple[np.ndarray, ...]:
        state: CinematicOverlays = self._cinematic_overlays
        if self.overlay_style == "legacy" or not state.has_guides():
            return EMPTY_CINEMATIC_ROWS
        geometry: HeightfieldGeometry | None = self._heightfield_geometry() if self._model is not None else None
        shapes: tuple[tuple[Polyline | Marker, ...], ...] = self._cinematic_guides.shapes(
            state, geometry if geometry is not None and geometry.valid else None,
        )
        if not any(shapes):
            return EMPTY_CINEMATIC_ROWS
        _, view, projection = self.effective_camera.matrices(*self.view_size())
        key: tuple[object, ...] = (width_px, height_px, ratio, view.tobytes(), projection.tobytes())
        camera_changed: bool = key != self._cinematic_screen_key
        self._cinematic_screen_rows = tuple(
            ground_screen_triangles(part, view, projection, width_px, height_px, ratio)
            if camera_changed or part is not previous else rows
            for part, previous, rows in zip(shapes, self._cinematic_screen_shapes, self._cinematic_screen_rows)
        )
        self._cinematic_screen_key = key
        self._cinematic_screen_shapes = shapes
        return self._cinematic_screen_rows

    def pick_track(self, pos):
        """The control point nearest the click on screen, within 12 px: emits
        feature_picked("tracks", track, point) as the Direct3D view does."""
        model = self._model
        if model is None or not model.tracks:
            return False
        click, best = np.array((pos.x(), pos.y())), None
        for index, track in enumerate(model.tracks):
            if not track.points:
                continue
            points = np.asarray([(tuple(p[:3]) + (0., 0., 0.))[:3] for p in track.points], np.float64)
            points[:, 2] = [self.ground_height_at(x, y) for x, y, _ in points]
            distance = np.linalg.norm(self.project(points) - click, axis=1)
            distance[np.isnan(distance)] = np.inf
            point = int(np.argmin(distance))
            if distance[point] <= TRACK_PICK_PIXELS and (best is None or distance[point] < best[0]):
                best = (distance[point], index, point)
        if best is None:
            return False
        self.feature_picked.emit("tracks", best[1], best[2])
        return True

    def editing_capabilities(self):
        context = self.context()
        return frozenset({"pick_terrain", "stroke", "brush_ring", "pick_objects", "drag_objects",
                          "place_objects", "marquee", "object_overlays", "pick_tracks", "pick_decals",
                          "decal_overlays", "track_overlays", "pick_zones", "zone_overlays", "pick_cinematics",
                          "cinematic_overlays"}) if (
            context is not None and context.isValid() and self._failure is None) else frozenset()

    def camera_matrices(self):
        camera = self.effective_camera
        _, view, projection = camera.matrices(*self.view_size())
        return camera.eye, view, projection

    def unproject(self, pos):
        width, height = self.view_size()
        inverse = np.linalg.inv(self._mvp().astype(np.float64))
        x, y = 2*pos.x()/width-1, 1-2*pos.y()/height
        near = np.array((x, y, -1., 1.)) @ inverse
        far = np.array((x, y, 1., 1.)) @ inverse
        near, far = near[:3]/near[3], far[:3]/far[3]
        direction = far-near
        length = np.linalg.norm(direction)
        return (near, direction/length) if np.isfinite(length) and length > 0 else None

    def pick_terrain(self, pos):
        if self._model is None or self._model.heights is None:
            return None
        ray = self.unproject(pos)
        point = terrain_hit(self._heightfield_geometry(), *ray) if ray is not None else None
        return None if point is None else (float(point[0]/20), float(point[1]/20))

    def pick_object(self, pos, additive):
        if self._model is None or not self._show_objects:
            return
        hit = self.pick_object_at(pos)
        self.objects_picked.emit([hit] if hit is not None else [], additive)

    def pick_object_at(self, pos):
        if self._model is None or not self._show_objects:
            return None
        ray = self.unproject(pos)
        if ray is None:
            return
        boxes = self.object_pick_boxes()
        locked = self.locked_objects
        ids = tuple(oid for oid in boxes if oid not in locked)
        hit = pick_boxes(*ray, [boxes[oid] for oid in ids]) if ids else None
        return ids[hit] if hit is not None else None

    def set_hover(self, point):
        hover = None if point is None else (point[0]*20, point[1]*20)
        if self._hover == hover:
            return
        self._hover = hover
        self._push_brush()

    def _push_brush(self) -> None:
        if self._overlay_style == "modern":
            if not self._suspended:
                self.update()
            return
        outline = self._brush_paths(self._hover)
        if outline is getattr(self, "_outline", None):
            return
        self._outline = outline
        self._brush_dirty = True
        if not self._suspended:
            self.update()

    @property
    def terrain_overlay_active(self):
        return self._tool in ("Paint passability", "Fill passability") or self._overlay_requested[0] is not None

    def _apply_overlay(self):
        rgba, opacity = self._overlay_requested
        if self._tool in ("Paint passability", "Fill passability") and self._model is not None and self._model.passability is not None:
            from ..raster import passability_rgba
            rgba, opacity = passability_rgba(self._model.passability), 1.
        self._overlay, self._overlay_opacity = rgba, opacity
        self._overlay_dirty = True
        self.update()

    def set_model(self, model: MapModel) -> None:
        self._heightfield_cache = None
        self._object_guide_key = None
        self._ground_screen_key = None
        self._selection_ground_boxes = None
        self._zone_dirty = True   # the tint drapes on the new heights
        if model is None:
            self._static_ground_screen = None
            self._model = self._mesh = self._feature_rows = self._cinematic_marker_rows = None
            self._push_brush()
            return
        first = self._model is None
        mesh = build_mesh(model)
        strokes = self.input.controllers.strokes
        window, plane = self.input.controllers.pending_window or (None, None)
        preview_heights = (plane == "heights" and window is not None
                           and strokes.active and strokes.document is self._document
                           and bool(strokes.offsets) and self._model is not None
                           and self._model.objects == model.objects)
        # Delete old per-model resources immediately if the context is available;
        # otherwise the next upload deletes them while current.
        if self._track_gl or self._surface_tex:
            context = self.context()
            if context is not None and context.isValid():
                self.makeCurrent()
                try:
                    self._delete_tracks()
                finally:
                    self.doneCurrent()
        self._tracks = []
        self._track_signature = None
        self._tracks_dirty = True
        self._track_timer.stop()
        self._model, self._mesh = model, mesh
        if preview_heights:
            self._preview_height_markers(strokes)
        else:
            self._refresh_markers()
        self._mesh_dirty = True
        # Feature and object edits keep the layer slots: reuse the resized array.
        texture_key = (id(self._slot_images), tuple(mesh.slot_remap.items()))
        if texture_key != getattr(self, "_texture_key", None) or self._textures is None:
            self._textures = texture_array(self._slot_images, slots=mesh.slot_remap)
            self._texture_key = texture_key
            self._textures_dirty = True
        # An overlay belongs to the previous model's grid.
        self._overlay = None
        self._features = None
        self._features_multiply = self._features_additive = None
        self._features_rect = (0., 0., 1., 1.)
        self._features_opacity = 1.0
        self._features_dirty = True
        self._overlay_dirty = True
        if first and map_camera(self._document) is None:
            self.reset_camera()
        self._push_brush()
        self._apply_overlay()
        self.update()

    def set_textures(self, slot_images: dict[int, np.ndarray]) -> None:
        slots = self._mesh.slot_remap if self._mesh is not None else None
        self._textures = texture_array(slot_images, slots=slots)
        self._slot_images = dict(slot_images)
        self._texture_key = (id(self._slot_images), tuple(slots.items()) if slots is not None else None)
        self._textures_dirty = True
        self.update()

    def set_features(self, rgba, origin_world_xy=None, world_per_pixel=None, opacity=1.0,
                     *, multiply=None, additive=None):
        if not math.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("Features opacity must be in 0..1")
        rect = (0., 0., 1., 1.)
        if rgba is not None:
            rgba = np.asarray(rgba)
            if rgba.ndim != 3 or rgba.shape[2] != 4 or 0 in rgba.shape or rgba.dtype != np.uint8:
                raise ValueError("Features must be a nonempty uint8 (h, w, 4) raster")
            try:
                origin = np.asarray(origin_world_xy, dtype=float)
                step = float(world_per_pixel)
                if origin.shape != (2,) or not np.isfinite(origin).all() or not math.isfinite(step) or step <= 0:
                    raise ValueError()
                rect = (*tuple(origin / CELL_SIZE), rgba.shape[1]*step/CELL_SIZE,
                        rgba.shape[0]*step/CELL_SIZE)
                if not np.isfinite(rect).all():
                    raise ValueError()
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Features origin and pixel size must be finite; pixel size must be positive") from None
            rgba = np.ascontiguousarray(rgba).copy()
        layers = []
        for layer, default in ((multiply, 255), (additive, 0)):
            if rgba is None:
                layers.append(None)
                continue
            if layer is None:
                layer = np.full(rgba.shape[:2] + (3,), default, np.uint8)
            layer = np.asarray(layer)
            if layer.shape != rgba.shape[:2] + (3,) or layer.dtype != np.uint8:
                raise ValueError("Feature blend layers must be uint8 (h, w, 3) rasters matching features")
            layers.append(np.ascontiguousarray(layer).copy())
        self._features_multiply, self._features_additive = layers
        self._features, self._features_rect, self._features_opacity = rgba, rect, opacity
        self._features_dirty = True
        self.update()

    def set_overlay(self, rgba: np.ndarray | None, opacity: float = 0.5) -> None:
        if not math.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("Overlay opacity must be in 0..1")
        if rgba is not None:
            rgba = np.asarray(rgba)
            if rgba.ndim != 3 or rgba.shape[2] != 4 or 0 in rgba.shape or rgba.dtype != np.uint8:
                raise ValueError("Overlay must be a nonempty uint8 (h, w, 4) raster")
            if self._model is not None and self._model.heights is not None and rgba.shape[:2] != self._model.heights.shape:
                raise ValueError("Overlay must match the heightfield shape")
            rgba = np.array(rgba, copy=True, order="C")
        self._overlay_requested = (rgba, float(opacity))
        self._apply_overlay()

    def set_show_objects(self, show: bool) -> None:
        self._show_objects = bool(show)
        self.update()

    def set_show_light(self, show: bool) -> None:
        self._show_light = bool(show)
        self.update()

    def reset_camera(self):
        pose = for_document(EditorCamera((0, 0, 0), 55, -90, 500), self._document)
        if self._mesh is not None:
            bounds = self._mesh.bounds.copy()
            if len(self._markers):
                bounds[0] = np.minimum(bounds[0], self._markers[:, :3].min(axis=0))
                bounds[1] = np.maximum(bounds[1], self._markers[:, :3].max(axis=0))
            self._radius = max(float(np.linalg.norm(bounds[1]-bounds[0]))/2, CELL_SIZE)
            half_fov = min(math.radians(55)/2,
                math.atan(math.tan(math.radians(55)/2)/(max(1, self.width())/max(1, self.height()))))
            pose = replace(pose, target=bounds.mean(axis=0),
                distance=self._radius/math.sin(half_fov)*1.2)
        self.camera = pose

    def initializeGL(self) -> None:
        try:
            self._initialize_gl()
        except Exception as exc:
            self._failure = str(exc)
            self.failed.emit(self._failure)

    def _initialize_gl(self) -> None:
        context = self.context()
        if context is None or not context.isValid():
            raise RuntimeError("A desktop OpenGL 3.3 context could not be created")
        fmt = context.format()
        if (fmt.majorVersion(), fmt.minorVersion()) < (3, 3) or context.isOpenGLES():
            raise RuntimeError("Terrain3DView requires desktop OpenGL 3.3 or newer")
        self._connect_context_cleanup(context)
        try:
            self._program = self._compile(_VERTEX, _FRAGMENT)
            self._marker_program = self._compile(_MARKER_VERTEX, _MARKER_FRAGMENT)
        except Exception:
            self.cleanup()
            raise
        self._mesh_dirty = self._textures_dirty = self._overlay_dirty = True

    def _connect_context_cleanup(self, context) -> None:
        self._disconnect_context_cleanup()
        self._gl_context = context
        # A plain Python receiver survives QObject receiver disconnection during
        # widget destruction. Its surface allows cleanup even after Qt has
        # destroyed the widget's native surface (also when a parent deletes it).
        surface = QOffscreenSurface()
        surface.setFormat(context.format())
        surface.create()
        self._cleanup_surface = surface

        self._context_destroyed_callback = _ContextCleanup(self, context, surface).run
        context.aboutToBeDestroyed.connect(self._context_destroyed_callback)

    def _cleanup_context(self, context, surface) -> None:
        """Qt can delete either wrapper before the Python shutdown callback runs."""
        try:
            if (context is not None and surface is not None
                    and shiboken6.isValid(context) and shiboken6.isValid(surface)
                    and context.isValid() and surface.isValid() and context.makeCurrent(surface)):
                try:
                    self._release_resources()
                finally:
                    if shiboken6.isValid(context):
                        context.doneCurrent()
        except RuntimeError:
            # A wrapper may become invalid between validation and a Qt call.
            pass

    def _disconnect_context_cleanup(self) -> None:
        context = self._gl_context
        callback = self._context_destroyed_callback
        self._context_destroyed_callback = None
        try:
            if callback is not None and context is not None and shiboken6.isValid(context):
                context.aboutToBeDestroyed.disconnect(callback)
        except RuntimeError:
            pass
        surface = self._cleanup_surface
        self._cleanup_surface = None
        try:
            if surface is not None and shiboken6.isValid(surface):
                surface.destroy()
        except RuntimeError:
            pass

    @staticmethod
    def _compile(vertex: str, fragment: str) -> int:
        shaders = []
        program = 0
        try:
            for source, kind in ((vertex, GL.GL_VERTEX_SHADER), (fragment, GL.GL_FRAGMENT_SHADER)):
                shader = int(GL.glCreateShader(kind))
                shaders.append(shader)
                GL.glShaderSource(shader, source)
                GL.glCompileShader(shader)
                if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
                    raise RuntimeError(f"Terrain shader compilation failed: {GL.glGetShaderInfoLog(shader)!r}")
            program = int(GL.glCreateProgram())
            for shader in shaders:
                GL.glAttachShader(program, shader)
            GL.glLinkProgram(program)
            if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
                raise RuntimeError(f"Terrain shader link failed: {GL.glGetProgramInfoLog(program)!r}")
            for shader in shaders:
                GL.glDetachShader(program, shader)
            return program
        except Exception:
            if program:
                GL.glDeleteProgram(program)
            raise
        finally:
            for shader in shaders:
                GL.glDeleteShader(shader)

    def _delete_mesh(self) -> None:
        buffers = [n for n in (self._vbo, self._ebo, self._marker_vbo, getattr(self, '_brush_vbo', 0), getattr(self, '_object_vbo', 0),
                               getattr(self, '_grid_vbo', 0), getattr(self, '_compass_vbo', 0),
                               getattr(self, '_reference_vbo', 0), getattr(self, '_reference_ebo', 0),
                               getattr(self, '_zone_vbo', 0), getattr(self, '_zone_ebo', 0),
                               getattr(self, '_shape_vbo', 0), getattr(self, '_shape_ebo', 0),
                               getattr(self, '_generator_vbo', 0), getattr(self, '_generator_ebo', 0),
                               self._screen_guides.vertex_buffer, self._screen_cinematic_lines.vertex_buffer,
                               self._screen_cinematic_keys.vertex_buffer, self._screen_cinematic_markers.vertex_buffer) if n]
        arrays = [n for n in (self._vao, self._marker_vao, getattr(self, '_brush_vao', 0), getattr(self, '_object_vao', 0),
                              getattr(self, '_grid_vao', 0), getattr(self, '_compass_vao', 0),
                              getattr(self, '_reference_vao', 0),
                              getattr(self, '_zone_vao', 0), getattr(self, '_shape_vao', 0),
                              getattr(self, '_generator_vao', 0),
                              self._screen_guides.vertex_array, self._screen_cinematic_lines.vertex_array,
                              self._screen_cinematic_keys.vertex_array, self._screen_cinematic_markers.vertex_array) if n]
        if buffers:
            GL.glDeleteBuffers(len(buffers), buffers)
        if arrays:
            GL.glDeleteVertexArrays(len(arrays), arrays)
        if self._corners_tex:
            GL.glDeleteTextures([self._corners_tex])
        self._brush_vao = self._brush_vbo = 0
        self._object_vao = self._object_vbo = 0
        self._screen_guides = _ScreenOverlayBuffer()
        self._screen_cinematic_lines = _ScreenOverlayBuffer()
        self._screen_cinematic_keys = _ScreenOverlayBuffer()
        self._screen_cinematic_markers = _ScreenOverlayBuffer()
        self._grid_vao = self._grid_vbo = 0
        self._grid_count, self._grid_for = 0, None
        self._compass_vao = self._compass_vbo = 0
        self._compass_count, self._compass_for = 0, None
        self._reference_vao = self._reference_vbo = self._reference_ebo = 0
        self._reference_count, self._reference_for = 0, None
        self._zone_vao = self._zone_vbo = self._zone_ebo = 0
        self._zone_dirty = True
        self._shape_vao = self._shape_vbo = self._shape_ebo = 0
        self._shape_count, self._shape_surface_for = 0, None
        self._generator_vao = self._generator_vbo = self._generator_ebo = 0
        self._generator_count, self._generator_for = 0, None
        self._brush_dirty = True
        self._vao = self._vbo = self._ebo = self._marker_vao = self._marker_vbo = self._corners_tex = 0

    def _release_resources(self) -> None:
        """GL-only cleanup; also callable after the C++ widget is destroyed."""
        self._delete_mesh()
        self._delete_tracks()
        textures = [n for n in (self._terrain_tex, self._overlay_tex, self._features_tex,
                               self._features_multiply_tex, self._features_additive_tex,
                               getattr(self, "_reference_tex", 0),
                               *(getattr(self, prefix + "_tex", 0) for prefix in _TINT_PREFIXES)) if n]
        if textures:
            GL.glDeleteTextures(textures)
        for program in (self._program, self._marker_program, self._track_program,
                        getattr(self, "_reference_program", 0), getattr(self, "_tint_program", 0),
                        getattr(self, "_screen_spline_program", 0)):
            if program:
                GL.glDeleteProgram(program)
        for prefix in _TINT_PREFIXES:
            setattr(self, prefix + "_tex", 0)
            setattr(self, prefix + "_count", 0)
            setattr(self, prefix + "_for", None)
        self._reference_program = self._reference_tex = self._tint_program = 0
        self._screen_spline_program = 0
        self._reference_tex_for = None
        self._terrain_tex = self._overlay_tex = self._features_tex = self._program = self._marker_program = 0
        self._features_multiply_tex = self._features_additive_tex = 0
        self._track_program = 0
        self._features_dirty = True
        self._mesh_dirty = self._textures_dirty = self._overlay_dirty = True

    def cleanup(self) -> None:
        """Release resources while current; safe to call repeatedly."""
        self.cancel_gestures()
        self._cleanup_context(self._gl_context, self._cleanup_surface)

    def event(self, event) -> bool:
        if (event.type() == QEvent.Type.DeferredDelete
                and getattr(self, "_track_timer", None) is not None):
            self.cleanup()
            self._disconnect_context_cleanup()
        return super().event(event)

    def closeEvent(self, event) -> None:
        self._track_timer.stop()
        self.cleanup()
        self._disconnect_context_cleanup()
        super().closeEvent(event)

    def __del__(self):
        try:
            self._disconnect_context_cleanup()
        except (AttributeError, RuntimeError):
            pass

    @staticmethod
    def _attributes(sizes: tuple[int, ...]) -> None:
        stride, offset = sum(sizes) * 4, 0
        for location, size in enumerate(sizes):
            GL.glEnableVertexAttribArray(location)
            GL.glVertexAttribPointer(location, size, GL.GL_FLOAT, False, stride, ctypes.c_void_p(offset))
            offset += size * 4

    def _upload_mesh(self) -> None:
        self._delete_mesh()
        if self._mesh is None:
            self._mesh_dirty = False
            return
        mesh = self._mesh
        self._vao = int(GL.glGenVertexArrays(1))
        GL.glBindVertexArray(self._vao)
        self._vbo, self._ebo = map(int, GL.glGenBuffers(2))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, mesh.vertices.nbytes, mesh.vertices, GL.GL_STATIC_DRAW)
        self._attributes((3, 3, 1, 1))
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, mesh.indices.nbytes, mesh.indices, GL.GL_STATIC_DRAW)
        GL.glBindVertexArray(0)
        self._corners_tex = int(GL.glGenTextures(1))
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._corners_tex)
        h, w = mesh.corners.shape[:2]
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8UI, w, h, 0,
                        GL.GL_RGBA_INTEGER, GL.GL_UNSIGNED_BYTE, mesh.corners)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        self._marker_vao = int(GL.glGenVertexArrays(1))
        GL.glBindVertexArray(self._marker_vao)
        self._marker_vbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._marker_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._markers.nbytes, self._markers, GL.GL_STATIC_DRAW)
        self._attributes((3, 3))
        GL.glBindVertexArray(0)
        self._mesh_dirty = False

    def _upload_textures(self) -> None:
        if self._terrain_tex:
            GL.glDeleteTextures([self._terrain_tex])
        self._terrain_tex = int(GL.glGenTextures(1))
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self._terrain_tex)
        images = texture_array({}) if self._textures is None else self._textures
        GL.glTexImage3D(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_RGBA8, TEXTURE_SIZE, TEXTURE_SIZE,
                        len(images), 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, images)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        for direction in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, direction, GL.GL_REPEAT)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D_ARRAY)
        self._textures_dirty = False

    def _upload_overlay(self) -> None:
        if self._overlay_tex:
            GL.glDeleteTextures([self._overlay_tex])
        self._overlay_tex = int(GL.glGenTextures(1))
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._overlay_tex)
        rgba = np.zeros((1, 1, 4), dtype=np.uint8) if self._overlay is None else self._overlay
        h, w = rgba.shape[:2]
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)
        for parameter in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, parameter, GL.GL_LINEAR)
        for direction in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, direction, GL.GL_CLAMP_TO_EDGE)
        self._overlay_dirty = False

    def _upload_features(self) -> None:
        for unit, attr, raster, channels, default in (
                (3, "_features_tex", self._features, 4, 0),
                (4, "_features_multiply_tex", self._features_multiply, 3, 255),
                (5, "_features_additive_tex", self._features_additive, 3, 0)):
            handle = getattr(self, attr)
            if handle:
                GL.glDeleteTextures([handle])
            handle = int(GL.glGenTextures(1))
            setattr(self, attr, handle)
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, handle)
            image = np.full((1, 1, channels), default, np.uint8) if raster is None else raster
            h, w = image.shape[:2]
            internal, format_ = (GL.GL_RGBA8, GL.GL_RGBA) if channels == 4 else (GL.GL_RGB8, GL.GL_RGB)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            try:
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal, w, h, 0, format_, GL.GL_UNSIGNED_BYTE, image)
            finally:
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
            for parameter in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, parameter, GL.GL_LINEAR)
            for direction in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, direction, GL.GL_CLAMP_TO_EDGE)
        self._features_dirty = False

    def _delete_tracks(self):
        for item in self._track_gl:
            buffers = [item[name] for name in ("vbo", "ebo") if item[name]]
            if buffers:
                GL.glDeleteBuffers(len(buffers), buffers)
            if item["vao"]:
                GL.glDeleteVertexArrays(1, [item["vao"]])
            if item["texture"]:
                GL.glDeleteTextures([item["texture"]])
        self._track_gl = []
        if self._surface_tex:
            GL.glDeleteTextures([self._surface_tex])
        self._surface_tex = 0
        self._tracks_dirty = True

    def _upload_tracks(self):
        self._delete_tracks()
        if self._tracks:
            # Normals and normalized light bytes are exactly those of build_mesh.
            h, w = self._model.heights.shape
            surface = np.ascontiguousarray(self._mesh.vertices[:, 3:7].reshape(h, w, 4))
            self._surface_tex = int(GL.glGenTextures(1))
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._surface_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, w, h, 0,
                            GL.GL_RGBA, GL.GL_FLOAT, surface)
            for parameter in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, parameter, GL.GL_LINEAR)
            for direction in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, direction, GL.GL_CLAMP_TO_EDGE)
        for track in self._tracks:
            item = dict(vao=0, vbo=0, ebo=0, texture=0)
            self._track_gl.append(item)  # Retain partially allocated handles for cleanup.
            item["vao"] = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(item["vao"])
            item["vbo"], item["ebo"] = map(int, GL.glGenBuffers(2))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, item["vbo"])
            GL.glBufferData(GL.GL_ARRAY_BUFFER, track.vertices.nbytes, track.vertices, GL.GL_STATIC_DRAW)
            self._attributes((3, 2, 1))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, item["ebo"])
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, track.indices.nbytes, track.indices, GL.GL_STATIC_DRAW)
            item["texture"] = int(GL.glGenTextures(1))
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, item["texture"])
            h, w = track.image.shape[:2]
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0,
                            GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, track.image)
            for parameter in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, parameter, GL.GL_LINEAR)
            props = dict(track.track.properties)
            for direction, name in ((GL.GL_TEXTURE_WRAP_S, "clamp_u"), (GL.GL_TEXTURE_WRAP_T, "clamp_v")):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, direction,
                                   GL.GL_CLAMP_TO_EDGE if float(props.get(name, False)) else GL.GL_REPEAT)
        GL.glBindVertexArray(0)
        self._tracks_dirty = False

    def _draw_tracks(self, mvp, fog):
        if self._tracks_dirty:
            self._upload_tracks()
        if not self._tracks or not self._tracks_visible or self._tracks_opacity <= 0:
            return
        if not self._track_program:
            self._track_program = self._compile(_TRACK_VERTEX, _TRACK_FRAGMENT)
        GL.glUseProgram(self._track_program)
        uniform = lambda name: GL.glGetUniformLocation(self._track_program, name)
        GL.glUniformMatrix4fv(uniform("mvp"), 1, False, np.ascontiguousarray(mvp, dtype=np.float32))
        GL.glUniform1i(uniform("track_texture"), 0)
        GL.glUniform1i(uniform("surface"), 1)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._surface_tex)
        GL.glUniform1i(uniform("has_light"), self._mesh.has_light and self._show_light)
        GL.glUniform1f(uniform("family_opacity"), self._tracks_opacity)
        h, w = self._model.heights.shape
        GL.glUniform2f(uniform("grid_extent"), w-1, h-1)
        eye = self.effective_camera.eye
        GL.glUniform3f(uniform("eye"), *eye)
        GL.glUniform1i(uniform("has_fog"), fog is not None)
        if fog is not None:
            near, far, colour = fog
            GL.glUniform1f(uniform("fog_near"), near)
            GL.glUniform1f(uniform("fog_far"), far)
            GL.glUniform3f(uniform("fog_colour"), *colour)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(False)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA,
                              GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(-1., -1.)
        try:
            now = monotonic()
            for track, item in zip(self._tracks, self._track_gl):
                if track.started is None:
                    track.started = now
                props = dict(track.track.properties)
                scroll = track_scroll_offset(float(props.get("u_scroll", 0)),
                                             float(props.get("v_scroll", 0)), now-track.started)
                GL.glUniform2f(uniform("scroll"), *scroll)
                GL.glUniform2i(uniform("clamp_uv"), bool(float(props.get("clamp_u", False))),
                               bool(float(props.get("clamp_v", False))))
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, item["texture"])
                GL.glBindVertexArray(item["vao"])
                GL.glDrawElements(GL.GL_TRIANGLES, track.indices.size, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
                self._draw_calls += 1
        finally:
            GL.glDepthMask(True)
            GL.glDisable(GL.GL_BLEND)
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def _camera_basis(self):
        right, up, back = editor_view_basis(self.camera.pitch_deg, self.camera.yaw_deg)
        return back, right, up

    def _mvp(self):
        _, view, projection = self.effective_camera.matrices(*self.view_size())
        depth = np.eye(4, dtype=np.float64)
        depth[2, 2], depth[3, 2] = 2., -1.
        return np.ascontiguousarray(view.astype(np.float64) @ projection.astype(np.float64) @ depth, dtype=np.float32)

    def _draw_brush(self, mvp):
        if not self._outline:
            return
        if not self._brush_vao:
            self._brush_vao = GL.glGenVertexArrays(1)
            self._brush_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._brush_vao)
        if self._brush_dirty:
            points = np.concatenate([np.stack((p[:-1], p[1:]), axis=1).reshape(-1, 3) for p in self._outline])
            vertices = np.ascontiguousarray(np.c_[points, np.tile((1., 1., 0.), (len(points), 1))], dtype=np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._brush_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_DYNAMIC_DRAW)
            self._attributes((3, 3))
            self._brush_count = len(vertices)
            self._brush_dirty = False
        GL.glUseProgram(self._marker_program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._marker_program, "mvp"), 1, False,
                             np.ascontiguousarray(mvp, dtype=np.float32))
        GL.glDrawArrays(GL.GL_LINES, 0, self._brush_count)
        self._draw_calls += 1

    GRID_RGB = (0.6, 0.6, 0.6)

    def _draw_reference(self, mvp):
        """The reference image (X8): its texture on REFERENCE_UNIT, alpha
        blended at its opacity, depth-tested and never depth-written."""
        source = self._reference
        if source is None or not len(source[2]):
            return
        rgba, vertices, indices, opacity = source
        if not self._reference_program:
            self._reference_program = self._compile(_REFERENCE_VERTEX, _REFERENCE_FRAGMENT)
        GL.glActiveTexture(GL.GL_TEXTURE0 + REFERENCE_UNIT)
        if self._reference_tex_for is not rgba:
            if not self._reference_tex:
                self._reference_tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._reference_tex)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            h, w = rgba.shape[:2]
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                            np.ascontiguousarray(rgba))
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            self._reference_tex_for = rgba
        else:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._reference_tex)
        if not self._reference_vao:
            self._reference_vao = GL.glGenVertexArrays(1)
            self._reference_vbo, self._reference_ebo = GL.glGenBuffers(2)
        GL.glBindVertexArray(self._reference_vao)
        if self._reference_for is not vertices:
            rows = np.ascontiguousarray(vertices, dtype=np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._reference_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows, GL.GL_STATIC_DRAW)
            flat = np.ascontiguousarray(indices, dtype=np.uint32)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._reference_ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, flat.nbytes, flat, GL.GL_STATIC_DRAW)
            self._attributes((3, 2))
            self._reference_count, self._reference_for = len(flat), vertices
        program = self._reference_program
        GL.glUseProgram(program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, "mvp"), 1, False,
                             np.ascontiguousarray(mvp, dtype=np.float32))
        GL.glUniform1i(GL.glGetUniformLocation(program, "image"), REFERENCE_UNIT)
        GL.glUniform1f(GL.glGetUniformLocation(program, "opacity"), opacity)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        try:
            GL.glDrawElements(GL.GL_TRIANGLES, self._reference_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
            self._draw_calls += 1
        finally:
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
            GL.glActiveTexture(GL.GL_TEXTURE0)

    def _draw_grid(self, mvp):
        """View > Grid (X8): one VBO, uploaded once per segments array."""
        segments = self._grid_lines
        if segments is None or not len(segments):
            return
        if not self._grid_vao:
            self._grid_vao = GL.glGenVertexArrays(1)
            self._grid_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._grid_vao)
        if self._grid_for is not segments:
            points = np.asarray(segments, np.float32).reshape(-1, 3)
            rows = np.ascontiguousarray(np.c_[points, np.tile(self.GRID_RGB, (len(points), 1))], dtype=np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows, GL.GL_STATIC_DRAW)
            self._attributes((3, 3))
            self._grid_count, self._grid_for = len(rows), segments
        GL.glUseProgram(self._marker_program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._marker_program, "mvp"), 1, False,
                             np.ascontiguousarray(mvp, dtype=np.float32))
        GL.glDrawArrays(GL.GL_LINES, 0, self._grid_count)
        self._draw_calls += 1

    def _draw_compass(self):
        """View > Compass (X8): the arrows from this frame's matrices, last,
        with the depth test off."""
        if not self._compass_visible or not self._marker_program:
            return
        from .. import compass
        width, height = self.view_size()
        _, view, projection = self.effective_camera.matrices(width, height)
        key = compass.key(view, projection, width, height)
        if not self._compass_vao:
            self._compass_vao = GL.glGenVertexArrays(1)
            self._compass_vbo = GL.glGenBuffers(1)
            self._compass_for = None
        GL.glBindVertexArray(self._compass_vao)
        if self._compass_for != key:
            # Rebuilt and uploaded only when the matrices or size changed.
            segments, colours = compass.segments(view, projection, width, height)
            rgb = np.stack(((colours >> 16) & 0xFF, (colours >> 8) & 0xFF, colours & 0xFF), axis=1) / 255.0
            rows = np.ascontiguousarray(np.c_[segments.reshape(-1, 3), np.repeat(rgb, 2, axis=0)], dtype=np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._compass_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows, GL.GL_DYNAMIC_DRAW)
            self._attributes((3, 3))
            self._compass_for, self._compass_count = key, len(rows)
        GL.glUseProgram(self._marker_program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._marker_program, "mvp"), 1, False, self._mvp())
        GL.glDisable(GL.GL_DEPTH_TEST)
        try:
            GL.glDrawArrays(GL.GL_LINES, 0, self._compass_count)
        finally:
            GL.glEnable(GL.GL_DEPTH_TEST)
        self._draw_calls += 1
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)

    def _draw_object_lines(self, vertices: np.ndarray, mvp: np.ndarray, *, opacity: float | None = None) -> None:
        if not len(vertices): return
        if not self._object_vao:
            self._object_vao = GL.glGenVertexArrays(1)
            self._object_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._object_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._object_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_DYNAMIC_DRAW)
        self._attributes((3, 3))
        GL.glUseProgram(self._marker_program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._marker_program, "mvp"), 1, False,
                             np.ascontiguousarray(mvp, dtype=np.float32))
        if opacity is None:
            GL.glDrawArrays(GL.GL_LINES, 0, len(vertices))
        else:
            opacity_uniform: int = GL.glGetUniformLocation(self._marker_program, "opacity")
            GL.glUniform1f(opacity_uniform, opacity)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            try:
                GL.glDrawArrays(GL.GL_LINES, 0, len(vertices))
            finally:
                GL.glDepthMask(GL.GL_TRUE)
                GL.glDisable(GL.GL_BLEND)
                GL.glUniform1f(opacity_uniform, 0.0)
        self._draw_calls += 1

    def _draw_slope(self, mvp):
        """The slope heat map (X2): its blocks uploaded once per SlopeMap."""
        from ..slope_map import MESH_ALPHA
        self._draw_tint("_slope", self._slope_overlay, mvp, MESH_ALPHA)

    def _draw_footprints(self, mvp):
        """The footprints (X3): its blocks uploaded once per FootprintMap."""
        from ..footprints import MESH_ALPHA
        self._draw_tint("_footprint", self._footprint_overlay, mvp, MESH_ALPHA)

    def _draw_tints(self, mvp):
        """The analysis tints in the D3D scene's order: slope, Openness,
        footprints, Symmetry differences, checkpoint differences (X8), the
        auto-paint preview (X10)."""
        from .. import checkpoints, footprints, openness, slope_map, symmetry_check
        self._draw_tint("_slope", self._slope_overlay, mvp, slope_map.MESH_ALPHA)
        self._draw_tint("_openness", self._tint_overlays.get("openness"), mvp, openness.MESH_ALPHA)
        self._draw_tint("_footprint", self._footprint_overlay, mvp, footprints.MESH_ALPHA)
        self._draw_tint("_symmetry", self._tint_overlays.get("symmetry"), mvp, symmetry_check.MESH_ALPHA)
        self._draw_tint("_checkpoint", self._tint_overlays.get("checkpoint"), mvp, checkpoints.MESH_ALPHA)
        self._draw_tint("_autopaint", self._tint_overlays.get("autopaint"), mvp, symmetry_check.MESH_ALPHA)

    def _draw_tint(self, prefix, overlay, mvp, alpha):
        """An analysis tint (tint_drape) at ``alpha`` on the terrain's own
        vertex and index buffers raised by tint_drape.LIFT, so it lies on the
        triangles build_mesh draws on maps of every size; depth-tested and
        never depth-written. Its block colours are a texture in ``prefix``_tex,
        uploaded once per overlay (identity); only the cell rows holding drawn
        blocks are drawn."""
        heights = None if self._model is None else self._model.heights
        if overlay is None or heights is None or not self._vao:
            return
        tint = overlay.tint
        span = tint.span()
        if span is None or not tint.fits(heights.shape):
            return
        if not self._tint_program:
            self._tint_program = self._compile(_TINT_VERTEX, _TINT_FRAGMENT)
        GL.glActiveTexture(GL.GL_TEXTURE0 + TINT_UNIT)
        try:
            if not getattr(self, prefix + "_tex"):
                setattr(self, prefix + "_tex", int(GL.glGenTextures(1)))
            GL.glBindTexture(GL.GL_TEXTURE_2D, getattr(self, prefix + "_tex"))
            cells = tint.shape[1] - 1                 # build_mesh's cells are row-major, six indices each
            if overlay is not getattr(self, prefix + "_for"):
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
                rows, cols = tint.rgba.shape[:2]
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, cols, rows, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                                np.ascontiguousarray(tint.rgba))
                for parameter in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, parameter, GL.GL_NEAREST)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAX_LEVEL, 0)
                setattr(self, prefix + "_count", 6 * (span[1] - span[0]) * cells)
                setattr(self, prefix + "_for", overlay)
            from ..tint_drape import LIFT
            program = self._tint_program
            GL.glUseProgram(program)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, "mvp"), 1, False,
                                 np.ascontiguousarray(mvp, dtype=np.float32))
            GL.glUniform1f(GL.glGetUniformLocation(program, "lift"), LIFT)
            GL.glUniform1i(GL.glGetUniformLocation(program, "blocks"), TINT_UNIT)
            GL.glUniform1f(GL.glGetUniformLocation(program, "block_cells"), float(tint.stride))
            GL.glUniform1f(GL.glGetUniformLocation(program, "opacity"), alpha)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            GL.glBindVertexArray(self._vao)
            GL.glDrawElements(GL.GL_TRIANGLES, getattr(self, prefix + "_count"), GL.GL_UNSIGNED_INT,
                              ctypes.c_void_p(4 * 6 * span[0] * cells))
            self._draw_calls += 1
        finally:
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
            GL.glActiveTexture(GL.GL_TEXTURE0)

    def _draw_mesh_tint(self, prefix, overlay, mvp, alpha, xray=False):
        """A translucent mesh held in ``prefix``_vao/_vbo/_ebo/_count/_for
        (the erosion preview's surface), uploaded once per overlay (identity)
        from its own vertices and indices."""
        if overlay is None:
            return
        if overlay is not getattr(self, prefix + "_for"):
            if not getattr(self, prefix + "_vao"):
                setattr(self, prefix + "_vao", GL.glGenVertexArrays(1))
                vbo, ebo = GL.glGenBuffers(2)
                setattr(self, prefix + "_vbo", vbo)
                setattr(self, prefix + "_ebo", ebo)
            GL.glBindVertexArray(getattr(self, prefix + "_vao"))
            rows = rgb_rows(overlay.vertices)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, getattr(self, prefix + "_vbo"))
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows if len(rows) else None, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, getattr(self, prefix + "_ebo"))
            indices = gl_quad_indices(overlay.indices)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices if len(indices) else None,
                            GL.GL_STATIC_DRAW)
            self._attributes((3, 3))
            setattr(self, prefix + "_count", len(indices))
            setattr(self, prefix + "_for", overlay)
        self._draw_translucent(getattr(self, prefix + "_vao"), getattr(self, prefix + "_count"), mvp, alpha, xray)

    def _draw_zone_tint(self, mvp):
        """One VBO of zone quads, rebuilt only when the zones, the selection or
        the visibility change."""
        zones, selected, visible = self._zones
        if self._zone_dirty:
            from ..d3d.overlays import zone_tint_mesh
            vertices, indices = (zone_tint_mesh(zones, selected if selected >= 0 else None, self._model.heights)
                                 if visible and zones and self._model is not None
                                 else (np.zeros((0, 6), np.float32), np.zeros(0, np.uint32)))
            if not self._zone_vao:
                self._zone_vao = GL.glGenVertexArrays(1)
                self._zone_vbo, self._zone_ebo = GL.glGenBuffers(2)
            GL.glBindVertexArray(self._zone_vao)
            rows = rgb_rows(vertices)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._zone_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows if len(rows) else None, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._zone_ebo)
            indices = gl_quad_indices(indices)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices if len(indices) else None,
                            GL.GL_STATIC_DRAW)
            self._attributes((3, 3))
            self._zone_count, self._zone_dirty = len(indices), False
        self._draw_translucent(self._zone_vao, self._zone_count, mvp)

    def _draw_shape_surface(self, mvp):
        """The pending Ramp or Plateau's predicted terrain: one VBO, rebuilt
        only for a new PredictedSurface."""
        surface = getattr(self._feature_overlays.shape, "surface", None)
        if surface is not self._shape_surface_for:
            from ..d3d.overlays import shape_surface_mesh
            vertices, indices = shape_surface_mesh(surface)
            if not self._shape_vao:
                self._shape_vao = GL.glGenVertexArrays(1)
                self._shape_vbo, self._shape_ebo = GL.glGenBuffers(2)
            GL.glBindVertexArray(self._shape_vao)
            rows = rgb_rows(vertices)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._shape_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows if len(rows) else None, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._shape_ebo)
            indices = gl_quad_indices(indices)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices if len(indices) else None,
                            GL.GL_STATIC_DRAW)
            self._attributes((3, 3))
            self._shape_count, self._shape_surface_for = len(indices), surface
        # An x-ray at a lower opacity, so a lowering preview under the current
        # terrain shows as well as a raising one (the D3D view's preset 31).
        from ..d3d.overlays import SHAPE_SURFACE_ALPHA
        self._draw_translucent(self._shape_vao, self._shape_count, mvp, SHAPE_SURFACE_ALPHA, xray=True)

    def _draw_generator_surface(self, mvp):
        """The erosion preview's surface (X10): the worker's mesh, uploaded
        once per preview, drawn as the shape surface is (an x-ray at
        SHAPE_SURFACE_ALPHA)."""
        from ..d3d.overlays import SHAPE_SURFACE_ALPHA
        self._draw_mesh_tint("_generator", self._generator_surface, mvp, SHAPE_SURFACE_ALPHA, xray=True)

    def _draw_translucent(self, vao, count, mvp, alpha=0.35, xray=False):
        """Triangles from the marker program at ``alpha``, depth-tested (or,
        as an ``xray``, not) and never depth-written: the zone tint and the
        shape surface."""
        if not count:
            return
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        if xray:
            GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self._marker_program)
        opacity = GL.glGetUniformLocation(self._marker_program, "opacity")
        try:
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._marker_program, "mvp"), 1, False,
                                 np.ascontiguousarray(mvp, dtype=np.float32))
            GL.glUniform1f(opacity, alpha)
            GL.glBindVertexArray(vao)
            GL.glDrawElements(GL.GL_TRIANGLES, count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
            self._draw_calls += 1
        finally:
            GL.glUniform1f(opacity, 0.0)
            if xray:
                GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

    def _draw_object_overlays(self, mvp: np.ndarray) -> None:
        from ..d3d.overlays import PLACED_SPLINE_OPACITY, object_overlay_lines

        if self._show_objects and self._focus_rings is not None:
            self._draw_object_lines(rgb_rows(self._focus_rings.lines(self.effective_camera.eye)), mvp)
        self._draw_object_lines(self.object_overlay_vertices(), mvp)
        if self._overlay_style == "legacy" and self._object_overlays.placed_splines:
            guides: ObjectOverlays = ObjectOverlays(placed_splines=self._object_overlays.placed_splines)
            geometry: HeightfieldGeometry = self._heightfield_geometry()
            lines: np.ndarray = object_overlay_lines(guides, geometry if geometry.valid else None,
                                                     surface=self.TERRAIN_SURFACE)
            self._draw_object_lines(rgb_rows(lines), mvp, opacity=PLACED_SPLINE_OPACITY)
        if self._overlay_style == "modern":
            return
        rect = self._object_overlays.marquee
        if rect is not None:
            width, height = self.view_size()
            x0,y0,x1,y1 = rect
            points = np.array(((x0,y0),(x1,y0),(x1,y1),(x0,y1)))
            points = np.c_[points[:, 0]*2/width-1, 1-points[:, 1]*2/height, np.full(4, -.999)]
            points = points[[0,1,1,2,2,3,3,0]]
            vertices = np.ascontiguousarray(np.c_[points, np.tile((1., 0., 1.), (8, 1))], dtype=np.float32)
            self._draw_object_lines(vertices, np.eye(4, dtype=np.float32))
        lasso = getattr(self._object_overlays, "lasso", ())
        if len(lasso) >= 2:
            # The object lasso (X3), closed, in the marquee's colour.
            width, height = self.view_size()
            points = np.asarray(lasso, dtype=np.float64)
            points = np.c_[points[:, 0]*2/width-1, 1-points[:, 1]*2/height, np.full(len(points), -.999)]
            order = np.repeat(np.arange(len(points)), 2)
            order = np.roll(order, -1)
            points = points[order]
            vertices = np.ascontiguousarray(np.c_[points, np.tile((1., 0., 1.), (len(points), 1))],
                                            dtype=np.float32)
            self._draw_object_lines(vertices, np.eye(4, dtype=np.float32))

    def _draw_screen_spline(self) -> None:
        ratio: float = self.devicePixelRatioF()
        width_px: int = round(self.width() * ratio)
        height_px: int = round(self.height() * ratio)
        ground: np.ndarray = self.ground_overlay_screen_rows(width_px, height_px, ratio)
        objects: np.ndarray = self.object_overlay_screen_rows(
            width_px, height_px, ratio
        )
        paths, lines, keys, markers = self.cinematic_overlay_screen_rows(width_px, height_px, ratio)
        sources: tuple[np.ndarray, ...] = tuple(rows for rows in (ground, objects, paths) if len(rows))
        self._draw_screen_rows(self._combined_guide_rows(sources), self._screen_guides)
        self._draw_screen_rows(lines, self._screen_cinematic_lines)
        self._draw_screen_rows(keys, self._screen_cinematic_keys)
        self._draw_screen_rows(markers, self._screen_cinematic_markers)

    def _combined_guide_rows(self, sources: tuple[np.ndarray, ...]) -> np.ndarray:
        if len(sources) <= 1:
            return sources[0] if sources else EMPTY_SCREEN_ROWS
        cached: tuple[np.ndarray, ...] = self._combined_screen_sources
        if len(sources) != len(cached) or any(rows is not previous for rows, previous in zip(sources, cached)):
            self._combined_screen_sources = sources
            self._combined_screen_rows = np.concatenate(sources)
        return self._combined_screen_rows

    def _draw_screen_rows(self, rows: np.ndarray, buffer: _ScreenOverlayBuffer) -> None:
        if not len(rows):
            return
        needs_program: bool = not self._screen_spline_program
        if needs_program:
            self._screen_spline_program = self._compile(_SCREEN_OVERLAY_VERTEX, _SCREEN_OVERLAY_FRAGMENT)
        if not buffer.vertex_array:
            buffer.vertex_array = int(GL.glGenVertexArrays(1))
            buffer.vertex_buffer = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(buffer.vertex_array)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffer.vertex_buffer)
            stride_bytes: int = VERTEX_COLUMNS * FLOAT32_BYTES
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, SCREEN_POSITION_COMPONENTS, GL.GL_FLOAT, False, stride_bytes, ctypes.c_void_p(0))
            GL.glEnableVertexAttribArray(1)
            colour_offset_bytes: int = COLOUR_COLUMN * FLOAT32_BYTES
            GL.glVertexAttribPointer(1, SCREEN_COLOUR_COMPONENTS, GL.GL_UNSIGNED_BYTE, True, stride_bytes,
                                     ctypes.c_void_p(colour_offset_bytes))
            GL.glEnableVertexAttribArray(SCREEN_UV_ATTRIBUTE)
            GL.glVertexAttribPointer(SCREEN_UV_ATTRIBUTE, SCREEN_UV_COMPONENTS, GL.GL_FLOAT, False, stride_bytes,
                                     ctypes.c_void_p(UV_COLUMN * FLOAT32_BYTES))
        GL.glBindVertexArray(buffer.vertex_array)
        if rows is not buffer.uploaded_rows:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffer.vertex_buffer)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows, GL.GL_DYNAMIC_DRAW)
            buffer.uploaded_rows = rows
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
        try:
            GL.glUseProgram(self._screen_spline_program)
            if needs_program:
                self._set_screen_ghost_uniforms()
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(rows))
            self._draw_calls += 1
        finally:
            GL.glDisable(GL.GL_BLEND)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthMask(GL.GL_TRUE)

    def _set_screen_ghost_uniforms(self) -> None:
        style: OverlayStyle = MODERN_STYLE
        rim_argb: int = apply_opacity(style.outline_argb, style.ghost_opacity_ratio)
        rim_colour: tuple[float, ...] = tuple((rim_argb >> shift & ALPHA_MAX) / ALPHA_MAX for shift in RGBA_CHANNEL_SHIFTS)
        disc_extent_px: float = style.ghost_radius_px + style.feather_px
        tick_half_width_px: float = style.line_px * HALF_RATIO + style.feather_px
        program: int = self._screen_spline_program
        GL.glUniform1f(GL.glGetUniformLocation(program, "ghost_uv_stride"), GHOST_UV_STRIDE)
        GL.glUniform4f(GL.glGetUniformLocation(program, "ghost_rim_colour"), *rim_colour)
        GL.glUniform1f(GL.glGetUniformLocation(program, "disc_fill_radius"),
                       (style.ghost_radius_px - style.handle_rim_px) / disc_extent_px)
        GL.glUniform1f(GL.glGetUniformLocation(program, "disc_feather"), style.feather_px / disc_extent_px)
        GL.glUniform2f(GL.glGetUniformLocation(program, "tick_feather"),
                       style.feather_px / (style.ghost_tick_px * HALF_RATIO), style.feather_px / tick_half_width_px)

    def paintGL(self) -> None:
        if self._failure is not None or self._suspended:
            return
        start = perf_counter()
        self._draw_calls = 0
        try:
            self._paint_gl()
            self._resume_needs_frame = False
        except Exception as exc:
            self._failure = str(exc)
            self.failed.emit(self._failure)
        self._frame_ms = (perf_counter() - start) * 1000.
        self._last_draw_calls = self._draw_calls

    def frame_stats(self):
        """(draw calls, last frame milliseconds) for the status readout (D11,
        Decision 12): this path's own glDraw* count; vertex counts are not
        exposed (Q6)."""
        return self._last_draw_calls, self._frame_ms

    def set_colour_override(self, field, rgb):
        """Live colour preview (I11). The OpenGL path reads none of the
        environment or water colours (Q5), so the override is recorded on the
        document for the D3D path and this view only repaints."""
        doc = self._document
        if doc is None or not hasattr(doc, "colour_overrides"):
            return
        if rgb is None:
            doc.colour_overrides.pop(field, None)
        else:
            doc.colour_overrides[field] = tuple(float(v) for v in rgb)
        self.update()

    def _paint_gl(self) -> None:
        # Qt binds its framebuffer, including grabFramebuffer's target.
        ratio = self.devicePixelRatioF()
        GL.glViewport(0, 0, round(self.width() * ratio), round(self.height() * ratio))
        GL.glClearColor(0.09, 0.11, 0.14, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self._program and self._context_destroyed_callback is None:
            self._connect_context_cleanup(self.context())
        self._draw_gl(self._mvp())
        self._draw_compass()

    def capture_frame(self, width, height, sample):
        """One frame of the look-through view at ``width`` x ``height`` as
        top-down RGBA, rendered into a framebuffer object of that size in the
        widget's own context (Decision 8); editing overlays are left out and
        the widget's framebuffer is untouched."""
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
        from ..d3d.camera import LookThroughCamera
        if self._failure is not None or self._suspended or not self.isValid():
            raise RuntimeError("The 3D view is not rendering")
        if sample is None or sample.camera is None or sample.target is None:
            raise ValueError("No camera and target at this frame")
        width, height = max(1, int(width)), max(1, int(height))
        pose = for_document(LookThroughCamera(sample.camera, sample.target, sample.fov, sample.roll), self._document)
        _, view, projection = pose.matrices(width, height)
        depth = np.eye(4, dtype=np.float64)
        depth[2, 2], depth[3, 2] = 2., -1.
        mvp = np.ascontiguousarray(view.astype(np.float64) @ projection.astype(np.float64) @ depth, dtype=np.float32)
        saved_fog = self._cinematic_camera
        self.makeCurrent()
        fbo = None
        try:
            fbo_format = QOpenGLFramebufferObjectFormat()
            fbo_format.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
            fbo = QOpenGLFramebufferObject(width, height, fbo_format)
            if not fbo.isValid() or not fbo.bind():
                raise RuntimeError("Cannot create the capture framebuffer")
            self._cinematic_camera = sample   # the frame's fog
            GL.glViewport(0, 0, width, height)
            GL.glClearColor(0.09, 0.11, 0.14, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            if not self._program and self._context_destroyed_callback is None:
                self._connect_context_cleanup(self.context())
            self._draw_gl(mvp, capture=True)
            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
            pixels = GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
            rgba = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4)[::-1].copy()
        finally:
            self._cinematic_camera = saved_fog
            if fbo is not None:
                fbo.release()
            self.doneCurrent()
        self.update()
        return rgba

    def _draw_gl(self, mvp, *, preview=False, capture=False) -> None:
        """Shared terrain draw for the widget and orthographic offscreen export.
        ``capture`` (Decision 8) keeps the game view (fog, features, tracks)
        and leaves out the editing overlays, markers, brush and cinematic lines."""
        if not self._program:
            self._program = self._compile(_VERTEX, _FRAGMENT)
            self._marker_program = self._compile(_MARKER_VERTEX, _MARKER_FRAGMENT)
        if self._mesh_dirty:
            self._upload_mesh()
        if self._textures_dirty:
            self._upload_textures()
        if self._overlay_dirty:
            self._upload_overlay()
        if self._features_dirty:
            self._upload_features()
        if self._mesh is None:
            return
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(self._program)
        uniform = lambda name: GL.glGetUniformLocation(self._program, name)
        GL.glUniformMatrix4fv(uniform("mvp"), 1, False, np.ascontiguousarray(mvp, dtype=np.float32))
        for unit, target, texture, name in ((0, GL.GL_TEXTURE_2D_ARRAY, self._terrain_tex, "terrain"),
                                          (1, GL.GL_TEXTURE_2D, self._corners_tex, "corners"),
                                          (2, GL.GL_TEXTURE_2D, self._overlay_tex, "overlay"),
                                          (3, GL.GL_TEXTURE_2D, self._features_tex, "features"),
                                          (4, GL.GL_TEXTURE_2D, self._features_multiply_tex, "features_multiply"),
                                          (5, GL.GL_TEXTURE_2D, self._features_additive_tex, "features_additive")):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(target, texture)
            GL.glUniform1i(uniform(name), unit)
        GL.glUniform1i(uniform("has_features"), not preview and self._features is not None)
        GL.glUniform4f(uniform("features_rect"), *self._features_rect)
        GL.glUniform1f(uniform("features_opacity"), self._features_opacity)
        fog = fog_parameters(self._cinematic_camera) if not preview else None
        GL.glUniform1i(uniform("has_fog"), fog is not None)
        if fog is not None:
            near, far, colour = fog
            GL.glUniform1f(uniform("fog_near"), near)
            GL.glUniform1f(uniform("fog_far"), far)
            GL.glUniform3f(uniform("fog_colour"), *colour)
        GL.glUniform1f(uniform("repeat_cells"), TEXTURE_REPEAT_CELLS)
        GL.glUniform1f(uniform("overlay_opacity"), self._overlay_opacity)
        GL.glUniform1i(uniform("has_overlay"), not preview and not capture and self._overlay is not None)
        GL.glUniform1i(uniform("has_light"), self._mesh.has_light and (preview or self._show_light))
        GL.glUniform1i(uniform("flat_plane"), self._mesh.flat)
        bounds: WorldBounds | None = None
        if not (preview or capture):
            is_dimmed: bool = self._outside_dim_visible and self._overlay_style == "modern"
            if is_dimmed:
                bounds = self._playable_bounds
        if bounds is not None and self._model.heights is not None:
            lower, upper = ordered_bounds(bounds)
            GL.glUniform4f(
                uniform("playable_bounds"),
                *(value / CELL_SIZE for value in (*lower, *upper)),
            )
            GL.glUniform1f(uniform("outside_dim_ratio"), MODERN_STYLE.outside_dim_ratio)
        else:
            GL.glUniform1f(uniform("outside_dim_ratio"), 0.0)
        h, w = self._model.heights.shape if self._model.heights is not None else (2, 2)
        GL.glUniform2f(uniform("grid_extent"), w - 1, h - 1)
        GL.glBindVertexArray(self._vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self._mesh.indices.size, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        self._draw_calls += 1
        if not preview:
            self._draw_tracks(mvp, fog)
            if not capture:
                self._draw_reference(mvp)    # an editing aid (X8), never in a capture
            self._draw_tints(mvp)
            self._draw_zone_tint(mvp)
        if not preview and not capture:
            self._draw_grid(mvp)
        if not preview and not capture:
            self._draw_shape_surface(mvp)   # a pending edit, never in a cinematic capture
            self._draw_generator_surface(mvp)   # the erosion preview, after it (as the D3D scene)
        if not preview and not capture and self._show_objects and len(self._markers):
            if self._markers_dirty:
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._marker_vbo)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, self._markers.nbytes, self._markers, GL.GL_DYNAMIC_DRAW)
                self._markers_dirty = False
            GL.glUseProgram(self._marker_program)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._marker_program, "mvp"), 1, False, np.ascontiguousarray(mvp, dtype=np.float32))
            GL.glBindVertexArray(self._marker_vao)
            GL.glDrawArrays(GL.GL_LINES, 0, len(self._markers))
            self._draw_calls += 1
        if not preview and not capture:
            if self._overlay_style == "legacy":
                self._draw_brush(mvp)
            self._draw_object_overlays(mvp)
            self._draw_object_lines(self.feature_overlay_vertices(), mvp)
            self._draw_object_lines(self.cinematic_marker_vertices(), mvp)
            if self._overlay_style == "modern":
                self._draw_screen_spline()
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glActiveTexture(GL.GL_TEXTURE0)

    def resizeGL(self, w, h):
        pass

    def leaveEvent(self, event):
        self.input.leave()
        if not self.input.active():
            self.set_hover(None)
        super().leaveEvent(event)


class _OffscreenTerrain:
    """Reuse the widget's GL resource/upload/draw routines without a QWidget."""

    _compile = staticmethod(Terrain3DView._compile)
    _attributes = staticmethod(Terrain3DView._attributes)
    _delete_mesh = Terrain3DView._delete_mesh
    _delete_tracks = Terrain3DView._delete_tracks
    _release_resources = Terrain3DView._release_resources
    _upload_mesh = Terrain3DView._upload_mesh
    _upload_textures = Terrain3DView._upload_textures
    _upload_overlay = Terrain3DView._upload_overlay
    _upload_features = Terrain3DView._upload_features
    _draw_gl = Terrain3DView._draw_gl

    def __init__(self, model, images):
        self._model = model
        self._mesh = build_mesh(model)
        self._textures = texture_array(images, slots=self._mesh.slot_remap)
        self._markers = np.empty((0, 6), dtype=np.float32)
        self._overlay = None
        self._features = None
        self._features_multiply = self._features_additive = None
        self._features_rect = (0., 0., 1., 1.)
        self._features_opacity = 1.0
        self._features_dirty = True
        self._overlay_opacity = 0.0
        self._show_objects = False
        self._show_light = True
        self._program = self._marker_program = 0
        self._vao = self._vbo = self._ebo = 0
        self._marker_vao = self._marker_vbo = 0
        self._terrain_tex = self._corners_tex = self._overlay_tex = self._features_tex = 0
        self._features_multiply_tex = self._features_additive_tex = 0
        self._mesh_dirty = self._textures_dirty = self._overlay_dirty = True
        self._track_gl = []
        self._track_program = self._surface_tex = 0
        self._screen_guides = _ScreenOverlayBuffer()
        self._screen_cinematic_lines = _ScreenOverlayBuffer()
        self._screen_cinematic_keys = _ScreenOverlayBuffer()
        self._screen_cinematic_markers = _ScreenOverlayBuffer()
        # _draw_gl counts its draws (the widget's frame metrics); the preview needs the counter too.
        self._draw_calls = self._last_draw_calls = 0


def render_gl_preview(model, images, size=512):
    """Return a +y-up terrain-only FBO image, or None without desktop GL 3.3.

    Must run on the GUI thread if a Qt application exists. The temporary context
    owns all resources; an existing widget context and its state are untouched.
    """
    from PySide6.QtGui import QGuiApplication, QOpenGLContext
    from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat

    if QGuiApplication.instance() is None:
        return None
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    context = QOpenGLContext()
    context.setFormat(fmt)
    if not context.create() or context.isOpenGLES():
        return None
    actual = context.format()
    if (actual.majorVersion(), actual.minorVersion()) < (3, 3):
        return None
    surface = QOffscreenSurface()
    surface.setFormat(actual)
    surface.create()
    previous = QOpenGLContext.currentContext()
    previous_surface = previous.surface() if previous is not None else None
    if not surface.isValid() or not context.makeCurrent(surface):
        surface.destroy()
        return None
    renderer = fbo = None
    try:
        renderer = _OffscreenTerrain(model, images)
        fbo_format = QOpenGLFramebufferObjectFormat()
        fbo_format.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
        fbo = QOpenGLFramebufferObject(size, size, fbo_format)
        if not fbo.isValid() or not fbo.bind():
            raise RuntimeError("Cannot create the lobby preview framebuffer")
        lo, hi = renderer._mesh.bounds
        span = np.maximum(hi - lo, 1.0)
        # Direct orthographic projection: x right, y up, nearer high z wins.
        matrix = np.eye(4, dtype=np.float32)
        matrix[0, 0], matrix[1, 1] = 2 / span[0], 2 / span[1]
        matrix[0, 3], matrix[1, 3] = -(hi[:2] + lo[:2]) / span[:2]
        matrix[2, 2] = -2 / (span[2] + 2)
        matrix[2, 3] = (hi[2] + lo[2]) / (span[2] + 2)
        GL.glViewport(0, 0, size, size)
        GL.glClearColor(0.09, 0.11, 0.14, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        renderer._draw_gl(np.ascontiguousarray(matrix.T), preview=True)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        pixels = GL.glReadPixels(0, 0, size, size, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
        return np.frombuffer(pixels, dtype=np.uint8).reshape(size, size, 4)[::-1].copy()
    finally:
        if renderer is not None:
            renderer._release_resources()
        if fbo is not None:
            fbo.release()
            # Delete the framebuffer while its owning context is still current.
            del fbo
        context.doneCurrent()
        if previous is not None and previous_surface is not None:
            previous.makeCurrent(previous_surface)
        surface.destroy()
