"""OpenGL 3.3 terrain widget with a recoverable initialization failure signal.

All uploads happen with the widget context current. Setters retain CPU data and
mark it dirty, allowing callers to set a model before Qt creates the context.
"""

import ctypes
import math
from dataclasses import dataclass
from time import monotonic, perf_counter

import numpy as np
import shiboken6
from OpenGL import GL
from PySide6.QtCore import QEvent, QTimer, Qt, Signal
from PySide6.QtGui import QOffscreenSurface, QResizeEvent, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QWidget

from ..model import MapModel
from ..feature_preview import track_mesh, _texture
from ..terrain import (CELL_SIZE, TEXTURE_REPEAT_CELLS, TEXTURE_SIZE,
                       build_mesh, object_markers, texture_array)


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
out vec4 colour;
void main() { colour = vec4(marker_colour,1.0); }
"""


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


class Terrain3DView(QOpenGLWidget):
    """Orbit: left drag; pan: middle/shift-left; zoom: wheel; reset: R."""

    failed = Signal(str)
    first_presented = Signal(float)
    native_window_replaced = Signal(int)  # Never emitted: no device is bound to an HWND here.
    native_window_generation = 0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model = None
        self._mesh = None
        self._markers = np.empty((0, 6), dtype=np.float32)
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
        self._target = np.zeros(3, dtype=np.float32)
        self._radius = 100.0
        self._distance = 300.0
        self._yaw = -math.pi / 2
        self._elevation = math.radians(55)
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

    def cancel_gestures(self):
        self._last_mouse = None
        if QWidget.mouseGrabber() is self:
            self.releaseMouse()

    def set_tracks(self, tracks, textures, visible=True, opacity=1.):
        if not math.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("Track opacity must be in 0..1")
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

    def set_cinematic_camera(self, sample=None):
        """A temporary camera override; disabling restores the orbit view."""
        if sample is not None and (sample.camera is None or sample.target is None):
            sample = None
        self._cinematic_camera = sample
        self.update()

    def set_model(self, model: MapModel) -> None:
        mesh = build_mesh(model)
        markers = object_markers(model)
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
        self._model, self._mesh, self._markers = model, mesh, markers
        self._mesh_dirty = True
        self._textures = texture_array(self._slot_images, slots=mesh.slot_remap)
        self._textures_dirty = True
        # An overlay belongs to the previous model's grid.
        self._overlay = None
        self._features = None
        self._features_multiply = self._features_additive = None
        self._features_rect = (0., 0., 1., 1.)
        self._features_opacity = 1.0
        self._features_dirty = True
        self._overlay_dirty = True
        self.reset_camera()
        self.update()

    def set_textures(self, slot_images: dict[int, np.ndarray]) -> None:
        slots = self._mesh.slot_remap if self._mesh is not None else None
        self._textures = texture_array(slot_images, slots=slots)
        self._slot_images = dict(slot_images)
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
        self._overlay, self._overlay_opacity = rgba, float(opacity)
        self._overlay_dirty = True
        self.update()

    def set_show_objects(self, show: bool) -> None:
        self._show_objects = bool(show)
        self.update()

    def set_show_light(self, show: bool) -> None:
        self._show_light = bool(show)
        self.update()

    def reset_camera(self) -> None:
        if self._mesh is not None:
            bounds = self._mesh.bounds.copy()
            if len(self._markers):
                bounds[0] = np.minimum(bounds[0], self._markers[:, :3].min(axis=0))
                bounds[1] = np.maximum(bounds[1], self._markers[:, :3].max(axis=0))
            self._target = bounds.mean(axis=0).astype(np.float32)
            self._radius = max(float(np.linalg.norm(bounds[1] - bounds[0])) / 2, CELL_SIZE)
        self._yaw, self._elevation = -math.pi / 2, math.radians(55)
        aspect = max(self.width(), 1) / max(self.height(), 1)
        half_fov = min(math.pi / 8, math.atan(math.tan(math.pi / 8) * aspect))
        self._distance = 1.15 * self._radius / math.sin(half_fov)
        self._framed = True
        self.update()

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
        # A plain Python callback survives QObject receiver disconnection during
        # widget destruction. Its surface allows cleanup even after Qt has
        # destroyed the widget's native surface (also when a parent deletes it).
        surface = QOffscreenSurface()
        surface.setFormat(context.format())
        surface.create()
        self._cleanup_surface = surface

        def context_destroyed():
            self._cleanup_context(context, surface)

        self._context_destroyed_callback = context_destroyed
        context.aboutToBeDestroyed.connect(context_destroyed)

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
        buffers = [n for n in (self._vbo, self._ebo, self._marker_vbo) if n]
        arrays = [n for n in (self._vao, self._marker_vao) if n]
        if buffers:
            GL.glDeleteBuffers(len(buffers), buffers)
        if arrays:
            GL.glDeleteVertexArrays(len(arrays), arrays)
        if self._corners_tex:
            GL.glDeleteTextures([self._corners_tex])
        self._vao = self._vbo = self._ebo = self._marker_vao = self._marker_vbo = self._corners_tex = 0

    def _release_resources(self) -> None:
        """GL-only cleanup; also callable after the C++ widget is destroyed."""
        self._delete_mesh()
        self._delete_tracks()
        textures = [n for n in (self._terrain_tex, self._overlay_tex, self._features_tex,
                               self._features_multiply_tex, self._features_additive_tex) if n]
        if textures:
            GL.glDeleteTextures(textures)
        for program in (self._program, self._marker_program, self._track_program):
            if program:
                GL.glDeleteProgram(program)
        self._terrain_tex = self._overlay_tex = self._features_tex = self._program = self._marker_program = 0
        self._features_multiply_tex = self._features_additive_tex = 0
        self._track_program = 0
        self._features_dirty = True
        self._mesh_dirty = self._textures_dirty = self._overlay_dirty = True

    def cleanup(self) -> None:
        """Release resources while current; safe to call repeatedly."""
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
        GL.glUniformMatrix4fv(uniform("mvp"), 1, False, mvp)
        GL.glUniform1i(uniform("track_texture"), 0)
        GL.glUniform1i(uniform("surface"), 1)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._surface_tex)
        GL.glUniform1i(uniform("has_light"), self._mesh.has_light and self._show_light)
        GL.glUniform1f(uniform("family_opacity"), self._tracks_opacity)
        h, w = self._model.heights.shape
        GL.glUniform2f(uniform("grid_extent"), w-1, h-1)
        direction, _, _ = self._camera_basis()
        eye = (self._target + self._distance * direction if self._cinematic_camera is None
               else self._cinematic_camera.camera)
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
        finally:
            GL.glDepthMask(True)
            GL.glDisable(GL.GL_BLEND)
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def _camera_basis(self):
        direction = np.array([math.cos(self._elevation) * math.cos(self._yaw),
                              math.cos(self._elevation) * math.sin(self._yaw),
                              math.sin(self._elevation)], dtype=np.float32)
        right = np.cross([0, 0, 1], direction)
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        return direction, right, up

    def _mvp(self) -> np.ndarray:
        direction, right, up = self._camera_basis()
        eye = self._target + self._distance * direction
        sample = self._cinematic_camera
        if sample is not None:
            from ..cinematic_eval import camera_basis
            forward, right, up = camera_basis(sample.camera, sample.target, sample.roll)
            direction = -np.asarray(forward, dtype=np.float32)
            eye = np.asarray(sample.camera, dtype=np.float32)
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = np.stack((right, up, direction))
        view[:3, 3] = -view[:3, :3] @ eye
        near = max(0.1, self._distance - self._radius * 1.5)
        far = max(near + 1, self._distance + self._radius * 3)
        f = 1 / math.tan(math.pi / 8)
        if sample is not None:
            near = .1
            far = max(10000., self._distance + self._radius * 3,
                      float(np.linalg.norm(eye-self._target)) + self._radius * 3)
            f = 1 / math.tan(math.radians(float(np.clip(sample.fov, .01, 179.))) / 2)
        aspect = max(self.width(), 1) / max(self.height(), 1)
        projection = np.zeros((4, 4), dtype=np.float32)
        projection[0, 0], projection[1, 1] = f / aspect, f
        projection[2, 2], projection[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
        projection[3, 2] = -1
        return np.ascontiguousarray((projection @ view).T)

    def paintGL(self) -> None:
        if self._failure is not None or self._suspended:
            return
        try:
            self._paint_gl()
            self._resume_needs_frame = False
        except Exception as exc:
            self._failure = str(exc)
            self.failed.emit(self._failure)

    def _paint_gl(self) -> None:
        # Qt binds its framebuffer, including grabFramebuffer's target.
        ratio = self.devicePixelRatioF()
        GL.glViewport(0, 0, round(self.width() * ratio), round(self.height() * ratio))
        GL.glClearColor(0.09, 0.11, 0.14, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self._program and self._context_destroyed_callback is None:
            self._connect_context_cleanup(self.context())
        self._draw_gl(self._mvp())

    def _draw_gl(self, mvp, *, preview=False) -> None:
        """Shared terrain draw for the widget and orthographic offscreen export."""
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
        GL.glUniformMatrix4fv(uniform("mvp"), 1, False, mvp)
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
        GL.glUniform1i(uniform("has_overlay"), not preview and self._overlay is not None)
        GL.glUniform1i(uniform("has_light"), self._mesh.has_light and (preview or self._show_light))
        GL.glUniform1i(uniform("flat_plane"), self._mesh.flat)
        h, w = self._model.heights.shape if self._model.heights is not None else (2, 2)
        GL.glUniform2f(uniform("grid_extent"), w - 1, h - 1)
        GL.glBindVertexArray(self._vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self._mesh.indices.size, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        if not preview:
            self._draw_tracks(mvp, fog)
        if not preview and self._show_objects and len(self._markers):
            GL.glUseProgram(self._marker_program)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._marker_program, "mvp"), 1, False, mvp)
            GL.glBindVertexArray(self._marker_vao)
            GL.glDrawArrays(GL.GL_LINES, 0, len(self._markers))
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glActiveTexture(GL.GL_TEXTURE0)

    def resizeGL(self, w: int, h: int) -> None:
        if self._framed:
            self.reset_camera()

    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._last_mouse = event.position()
            self.setFocus()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._last_mouse is None:
            return
        delta = event.position() - self._last_mouse
        self._last_mouse = event.position()
        buttons = event.buttons()
        pan = bool(buttons & Qt.MouseButton.MiddleButton or
                   buttons & Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if pan:
            _, right, up = self._camera_basis()
            scale = 2 * self._distance * math.tan(math.pi / 8) / max(self.height(), 1)
            self._target += (-delta.x() * right + delta.y() * up) * scale
        elif buttons & Qt.MouseButton.LeftButton:
            self._yaw -= delta.x() * 0.008
            self._elevation = float(np.clip(self._elevation + delta.y() * 0.008,
                                            math.radians(5), math.radians(89)))
        self._framed = False
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._last_mouse = None
        event.accept()

    def wheelEvent(self, event) -> None:
        self._distance = float(np.clip(self._distance * math.exp(-event.angleDelta().y() / 120 * 0.15),
                                       self._radius * 0.05, self._radius * 100))
        self._framed = False
        self.update()
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_R:
            self.reset_camera()
            event.accept()
        else:
            super().keyPressEvent(event)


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
