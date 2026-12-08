"""Shared viewport contract, camera notifications and registry-driven input."""
import math
from dataclasses import dataclass, replace
from time import monotonic
from typing import Callable, Protocol, TYPE_CHECKING, Sequence, Mapping
from weakref import ref

import numpy as np
from ..original_brushes import LEVELING_STYLE
from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap

from .timers import call_later
from .. import camera_math, kernel, overlay_style
from ..controllers.cinematic_tools import CinematicOverlays  # noqa: F401  (the views import it from here)
from ..d3d.camera import EditorCamera, LookThroughCamera, for_document
from .. import terrain_surface
from ..controllers.object_tools import FieldOverlay, PlacedSplineOverlay, SplineOverlay
from ..overlay_shapes import (
    TOOL_GUIDE_LIFT_WORLD, PointWorld, PointXY, TrackPoint, WorldBounds, ZoneCell, bounds_handle_points, ground_guide_points,
    spline_handle_points, track_guide_points,
)
from ..overlay_style import MODERN_STYLE, PIXEL_AXES, WORLD_AXES, OverlayStyleName, ProjectedPoints, project_points
from ..controllers.terrain import GESTURE_SHAPE_TOOLS, LINE_TOOLS, PATH_TOOL, STAMP_TOOL
from ..raster import grid_to_world
from ..shaping import ShapeOverlay
from ..symmetry import MirrorOverlay
from ..terrain import CELL_SIZE

if TYPE_CHECKING:
    from ..balance import BalanceOverlay
    from .interface_switch import InterfaceSwitcher
    from .shells import Shell
    from ..brushes import Brush
    from ..controllers.bounds import BoundsController, BoundsOverlay
    from ..controllers.cinematic_tools import Marker as CinematicMarker
    from ..controllers.density_tool import DensityTool, WorldPoint
    from ..controllers.features import TracksController, ZonesController
    from ..controllers.objects import ObjectsController
    from ..controllers.paths import PathController
    from ..controllers.schema import GestureEntry
    from ..controllers.shaping import ShapeController
    from ..controllers.spline_tool import SplineTool
    from ..document import MapDocument
    from ..drop_zones import ZoneOverlay
    from ..features import TrackInfo
    from ..model import MapModel
    from ..paths import PathOverlay
    from ..space_guides import ArrivalOverlay
    from ..terrain import HeightfieldGeometry
    from ..cinematic_eval import CinematicSample


@dataclass(frozen=True)
class ObjectOverlays:
    ghost: tuple[int, tuple[float, float, float], float] | None = None
    line_preview: tuple[PointWorld, ...] = ()
    marquee: tuple[int, int, int, int] | None = None
    ruler: tuple[PointWorld, PointWorld] | None = None
    scatter_ring: tuple[tuple[float, float, float], float] | None = None
    scatter_ghosts: tuple[tuple[int, tuple[float, float, float], float], ...] = ()
    spline: SplineOverlay | None = None      # the pending spline (W3): points, curve and ghosts
    mirror_ghosts: tuple = ()                # the hover ghost's or line's live-mirror images (W4)
    lasso: tuple[tuple[int, int], ...] = ()  # the object lasso's outline in view pixels (X3)
    prefab_ghosts: tuple = ()                # the armed prefab's ghosts and their mirror images (X5)
    field: FieldOverlay | None = None        # the pending Ring or Polygon field's FieldOverlay (M9)
    backdrop_ghost: tuple = ()               # the backdrop helper's preview ghost (M9), view state only
    placed_splines: tuple[PlacedSplineOverlay, ...] = ()


@dataclass(frozen=True)
class FeatureOverlays:
    """Decal, track and AI zone gesture overlays; view state, never document state."""
    decal_footprint: tuple[PointXY, ...] = ()  # world corners of the Shift-placement preview
    decal_selection: tuple[tuple[PointXY, ...], ...] = ()  # selected decal corners, translated during a drag
    zone_footprint: frozenset[ZoneCell] = frozenset()   # brush cells under the cursor
    zone_preview: frozenset[ZoneCell] = frozenset()     # cells gathered by the open stroke
    zone_preview_mode: str = ""
    pending_track: tuple[TrackPoint, ...] = ()            # world (x, y, z) points of the pending track
    track_drag: TrackPoint | None = None      # world (x, y, z) of the dragged control point
    selected_track: "TrackInfo | None" = None
    track_active_index: int | None = None
    shape: ShapeOverlay | None = None    # the pending Ramp or Plateau (W1)
    shape_active_index: int | None = None
    measure: tuple[PointXY, ...] = ()     # world-space measurement vertices
    stroke_line: tuple[PointXY, PointXY] | None = None  # world-space straight brush preview
    mirror: MirrorOverlay | None = None  # the live mirror's axes (W4); the brush outline's images follow it
    balance: "BalanceOverlay | None" = None               # the balance report's BalanceOverlay (W6), equal by identity
    protect: tuple[tuple[PointXY, ...], ...] = ()                  # closed world outlines of the protect regions (X1)
    masked: tuple[PointXY, ...] = ()                   # world (x, y) of brush vertices the mask or a region keeps (X1)
    mask_polygon: tuple[tuple[PointXY, ...], ...] = ()             # the active family's closed mask polygon outline (row 1.7)
    footprint_selection: tuple[PointXY, ...] = ()  # world centres of selected footprint cells
    path: "PathOverlay | None" = None                  # the Path tool's PathOverlay (X4), equal by identity
    path_draft_point: PointXY | None = None
    path_active_index: int | None = None
    bounds: "BoundsOverlay | None" = None    # the playable-bounds handles' BoundsOverlay (X6)
    arrival: "ArrivalOverlay | None" = None  # the space arrival lines' ArrivalOverlay (M9), equal by identity
    drop_zones: "ZoneOverlay | None" = None  # the reinforcement zones' ZoneOverlay (E4, E12), equal by identity


FEATURE_TOOLS = ("Decals", "Tracks", "AI Zones")
LASSO_POINTS = 512       # the object lasso keeps every other point past this (the first kept)
LASSO_STEP = 4           # pixels between kept lasso points
CINEMATIC_TOOLS = ("Cinematics",)
CINEMATIC_MARKER_PRIORITY = {"key": 0, "camera": 1, "target": 1, "event": 2}
TRACK_PICK_PIXELS = 12
BOUNDS_HANDLE_PIXELS = 10   # a playable-bounds edge within this of the cursor is hovered (X6)
BOUNDS_SAMPLE_STEP = 100.0  # world units between the edge samples projected for the hover
# The status readout's names for the held modifiers (D16), in display order.
MODIFIER_NAMES = {Qt.Key_Shift: "SHIFT", Qt.Key_Control: "CTRL"}

_CURSORS = {}
_UNPICKED = object()     # _object_hover picks the ground itself


def _collinear(points, tolerance=0.5):
    """Whether every point lies within ``tolerance`` pixels of the line from
    the first point to the farthest one (a lasso that encloses nothing)."""
    v = np.asarray(points, dtype=float).reshape(-1, 2)
    v = v - v[0]
    lengths = np.hypot(v[:, 0], v[:, 1])
    far = int(np.argmax(lengths))
    if lengths[far] == 0:
        return True
    d = v[far] / lengths[far]
    return bool(np.abs(v[:, 0] * d[1] - v[:, 1] * d[0]).max() <= tolerance)


def eyedropper_cursor(*, empty):
    """The Eyedropper mode cursor (A14 artwork, Phase 5): a 16 x 16 pixmap
    painted in code (no image files), hot spot at the dropper's tip; over
    empty ground the same dropper carries a slash in place of Qt's
    ForbiddenCursor. One QCursor per variant for the process."""
    cursor = _CURSORS.get(empty)
    if cursor is None:
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Tube from the tip (bottom-left) to the bulb (top-right), outlined
        # in white so it reads on dark and light ground alike.
        painter.setPen(QPen(QColor("white"), 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(2.5, 13.5), QPointF(10.5, 5.5))
        painter.setPen(QPen(QColor(30, 30, 30), 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(2.5, 13.5), QPointF(10.5, 5.5))
        painter.setPen(QPen(QColor("white"), 1))
        painter.setBrush(QColor(30, 30, 30))
        painter.drawEllipse(QPointF(12, 4), 3, 3)          # the bulb
        painter.setPen(QPen(QColor(220, 220, 220), 1))
        painter.drawLine(QPointF(7, 7), QPointF(9, 9))     # the glass highlight
        if empty:
            painter.setPen(QPen(QColor(200, 40, 40), 2))
            painter.drawLine(QPointF(2, 2), QPointF(14, 14))
        painter.end()
        cursor = _CURSORS[empty] = QCursor(pixmap, 1, 14)
    return cursor


class ViewportSurface(Protocol):
    camera: EditorCamera
    @property
    def overlay_style(self) -> OverlayStyleName: ...
    @property
    def tracks_visible(self) -> bool: ...
    @property
    def effective_camera(self) -> EditorCamera | LookThroughCamera: ...
    @property
    def mouse_capture_target(self): ...
    def ground_height_at(self, x: float, y: float) -> float: ...
    # Optional: the heights of many points in one call (ground_height_at per point otherwise).
    def ground_heights_at(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray: ...
    def view_size(self) -> tuple[int, int]: ...
    def pick_terrain(self, pos) -> tuple[float, float] | None: ...
    hidden_objects: frozenset[int]
    def set_hidden_objects(self, ids: frozenset[int]) -> None: ...
    def pick_object(self, pos, additive: bool) -> None: ...
    def pick_object_at(self, pos) -> int | None: ...
    def project(self, points: np.ndarray) -> np.ndarray: ...
    def pick_ground(self, pos) -> tuple[float, float, float] | None: ...
    # Optional drag hook: absent implementations fall back to pick_ground.
    # 2D keeps raw coordinates outside the map for per-object resolution.
    # A 3D surface may still return None for a ray that misses the ground.
    def pick_ground_for_drag(self, pos) -> tuple[float, float, float] | None: ...
    # Optional gesture hook (Ramp, Plateau, Measure): the ground position with
    # no map bound; absent implementations fall back to pick_ground.
    def pick_ground_plane(self, pos) -> tuple[float, float, float] | None: ...
    def set_object_overlays(self, overlays: ObjectOverlays) -> None: ...
    def set_feature_overlays(self, overlays: FeatureOverlays) -> None: ...
    def set_cinematic_overlays(self, overlays: CinematicOverlays) -> None: ...
    def set_cursor_shape(self, shape: "Qt.CursorShape | QCursor") -> None: ...
    def pick_track(self, pos) -> bool: ...
    def set_hover(self, point: tuple[float, float] | None) -> None: ...
    def request_frame(self) -> None: ...


class EditingView(ViewportSurface, Protocol):
    failed: object
    first_presented: object
    native_window_replaced: object
    orbit_changed: object
    camera_changed: object
    stroke_started: object
    stroke_moved: object
    stroke_finished: object
    objects_picked: object
    feature_picked: object
    cursor_moved: object
    cycle_placement: object
    rendering_suspended: bool
    def camera_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def set_model(self, model: "MapModel | None") -> None: ...
    def set_document(self, document: "MapDocument | None") -> None: ...
    def reset_map_camera(self) -> None: ...
    def set_tool(self, tool: str | None) -> None: ...
    def set_brush(self, brush: "Brush | None") -> None: ...
    def set_selection(self, ids: Sequence[int]) -> None: ...
    def set_track_selection(self, index: int = -1, point: int = -1) -> None: ...
    def set_overlay(self, rgba: np.ndarray | None, opacity: float = .5) -> None: ...
    def set_show_objects(self, show: bool) -> None: ...
    def set_show_light(self, show: bool) -> None: ...
    def set_textures(self, slot_images: dict[int, np.ndarray]) -> None: ...
    def set_features(self, rgba: np.ndarray | None, origin_world_xy: tuple[float, float] | None = None,
                     world_per_pixel: float | None = None, opacity: float = 1., *,
                     multiply: np.ndarray | None = None, additive: np.ndarray | None = None) -> None: ...
    def set_tracks(self, tracks: Sequence, textures: Mapping | None = None, visible: bool = True,
                   opacity: float = 1.) -> None: ...
    def set_cinematic_camera(self, sample: "CinematicSample | None" = None) -> None: ...
    def capture_frame(self, width: int, height: int, sample: "CinematicSample") -> np.ndarray: ...
    def editing_capabilities(self) -> frozenset[str]: ...
    def cancel_gestures(self) -> None: ...
    def cleanup(self) -> None: ...
    def suspend_rendering(self) -> None: ...
    def resume_rendering(self) -> None: ...
    def expect_first_present(self) -> None: ...


def _space_ground_bounds(document):
    """Resolve space picking/move bounds once, outside pointer motion."""
    if getattr(document, "kind", None) != "space":
        return None
    try:
        bounds = document.playable_bounds()
        if bounds is not None:
            return (*bounds[0], *bounds[1])
    except Exception:
        pass  # an unsupported bounds record uses the verified space extent
    extent = getattr(document, "space_extent", None)
    if extent is not None:
        width, height = extent
        return (-width/2, -height/2, width/2, height/2)
    return None


class CameraSurface:
    """One orbit/effective camera implementation for the two widget adapters."""
    def _heightfield_geometry(self):
        from ..terrain import HeightfieldGeometry
        heights = self._model.heights if self._model is not None else None
        cached = getattr(self, "_heightfield_cache", None)
        if cached is None or cached.heights is not heights:
            cached = self._heightfield_cache = HeightfieldGeometry(heights)
        return cached

    def _cache_ground_bounds(self, document):
        self._ground_bounds = _space_ground_bounds(document)

    def project(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        width, height = self.view_size()
        _, view, projection = self.effective_camera.matrices(width, height)
        clip = np.c_[points, np.ones(len(points))] @ view @ projection
        front = clip[:, 3] > 0
        w = np.where(front, clip[:, 3], 1.)
        screen = np.c_[(clip[:, 0]/w+1)*width/2, (1-clip[:, 1]/w)*height/2]
        screen[~front] = np.nan
        return screen

    def set_cursor_shape(self, shape):
        self.setCursor(shape)

    @property
    def mouse_capture_target(self):
        return self

    def ground_height_at(self, x, y):
        from ..terrain import sample_height
        return sample_height(self._model.heights if self._model is not None else None, x, y)

    def ground_heights_at(self, xs, ys):
        from ..terrain import sample_heights
        return sample_heights(self._model.heights if self._model is not None else None, xs, ys)

    def pick_ground(self, pos):
        if self._model is None:
            return None
        if self._model.heights is not None:
            from ..d3d.overlays import pick_terrain
            from ..d3d.overlays import view_ray
            ray = view_ray(self.effective_camera, *self.view_size(), pos.x(), pos.y())
            point = None if ray is None else pick_terrain(self._heightfield_geometry(), *ray)
            return None if point is None else tuple(map(float, point))
        from ..d3d.overlays import view_ray
        ray = view_ray(self.effective_camera, *self.view_size(), pos.x(), pos.y())
        if ray is None or abs(ray[1][2]) < 1e-10:
            return None
        t = -ray[0][2]/ray[1][2]
        if t < 0:
            return None
        point = np.asarray(ray[0])+t*np.asarray(ray[1])
        bounds = getattr(self, "_ground_bounds", None)
        if bounds is None or not (bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]):
            return None
        return tuple(map(float, point))

    def pick_ground_plane(self, pos):
        """The terrain under the cursor or, where the ray misses it (past the
        map edge), the ray's hit on the horizontal plane at the height of
        the nearest terrain edge point. The first plane is the lowest terrain
        height, which a camera above any part of the map always looks down
        to; the clamped edge height there refines it (a plane behind the
        camera keeps the last hit). None only for a ray that never comes
        down to the terrain's lowest point."""
        hit = self.pick_ground(pos)
        if hit is not None or self._model is None:
            return hit
        from ..d3d.overlays import view_ray
        from ..terrain import sample_height
        ray = view_ray(self.effective_camera, *self.view_size(), pos.x(), pos.y())
        if ray is None or abs(ray[1][2]) < 1e-10:
            return None
        origin, direction = np.asarray(ray[0], dtype=float), np.asarray(ray[1], dtype=float)
        heights = self._model.heights
        z = 0.0 if heights is None else float(np.min(heights))
        found = None
        for _ in range(3):
            t = (z - origin[2]) / direction[2]
            if t < 0:
                break
            point = origin + t * direction
            found = (float(point[0]), float(point[1]), float(z))
            if heights is None:
                break
            z = sample_height(heights, point[0], point[1])
        return found

    def _brush_paths(self, centre):
        from ..brush_outline import brush_outline
        geometry = self._heightfield_geometry()
        overlays = getattr(self, "_feature_overlays", None)
        mirror = getattr(overlays, "mirror", None)
        key = (geometry, None if centre is None else tuple(centre[:2]), self._brush, mirror)
        if key != getattr(self, "_outline_key", None):
            self._outline_key = key
            surface = terrain_surface.of(self)
            paths = brush_outline(geometry, key[1], self._brush, surface) if centre is not None else ()
            if paths and mirror is not None:
                # Live mirror (W4): the outline at every image of the brush.
                for x, y, _index in mirror.images(*key[1]):
                    paths += brush_outline(geometry, (x, y), self._brush, surface)
            self._cached_outline = paths
        return self._cached_outline

    @property
    def camera(self):
        return replace(self._camera)

    @camera.setter
    def camera(self, pose):
        pose = replace(pose)
        old = getattr(self, "_camera", None)
        if old is not None and camera_math.same_pose(old, pose):
            return
        self._camera = pose
        self.orbit_changed.emit(self.camera)
        if getattr(self, "look_through", None) is None:
            self.camera_changed.emit(self.effective_camera)
        self.request_frame()

    @property
    def effective_camera(self):
        return replace(self.look_through if getattr(self, "look_through", None) is not None else self._camera)

    @property
    def view_camera(self):
        return self.effective_camera

    def _alias(self, name, value):
        pose = self.camera
        setattr(pose, name, value)
        self.camera = pose

    target = property(lambda self: self.camera.target, lambda self, v: self._alias("target", v))
    yaw = property(lambda self: math.radians(self.camera.yaw_deg),
                   lambda self, v: self._alias("yaw_deg", math.degrees(v)))
    pitch = property(lambda self: math.radians(self.camera.pitch_deg),
                     lambda self, v: self._alias("pitch_deg", math.degrees(v)))
    distance = property(lambda self: self.camera.distance, lambda self, v: self._alias("distance", v))

    def frame_bounds(self, bounds):
        bounds = np.asarray(bounds, dtype=float)
        self._radius = max(float(np.linalg.norm(bounds[1]-bounds[0]))/2, 20.)
        self.camera = replace(self.camera, target=bounds.mean(axis=0),
            distance=self._radius/math.sin(math.radians(55)/2)*1.2)

    def set_cinematic_camera(self, sample=None):
        before = self.effective_camera
        old_fog = getattr(getattr(self, "_cinematic_camera", None), "fog", None)
        pose = None
        if sample is not None and sample.camera is not None and sample.target is not None:
            try:
                pose = for_document(LookThroughCamera(sample.camera, sample.target, sample.fov, sample.roll),
                                    getattr(self, "_document", None))
            except (ValueError, TypeError):
                sample = None
        self.look_through = pose
        self._cinematic_camera = sample if pose is not None else None
        camera_changed = not camera_math.same_pose(before, self.effective_camera)
        if camera_changed:
            if hasattr(self, "input"):
                self.input.cancel()
            self.camera_changed.emit(self.effective_camera)
        if camera_changed or old_fog != getattr(self._cinematic_camera, "fog", None):
            self.request_frame()

    def view_size(self):
        return max(1, self.width()), max(1, self.height())

    def request_frame(self):
        self.update()

    def mousePressEvent(self, event):
        self.setFocus()
        self.input.press(event)

    def mouseMoveEvent(self, event):
        self.input.move(event)

    def mouseReleaseEvent(self, event):
        self.input.release(event)

    def mouseDoubleClickEvent(self, event):
        self.input.double_click(event)

    def wheelEvent(self, event):
        self.input.wheel(event)

    def keyPressEvent(self, event):
        if not self.input.key_press(event):
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if not self.input.key_release(event):
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self.input.focus_out()
        super().focusOutEvent(event)


class ViewportInput(QObject):
    def __init__(self, surface: ViewportSurface, controllers):
        super().__init__(surface)
        self.surface = surface
        self._effective_tool = None
        self._button = None
        self._camera_operation: str = ""
        self._start = self._last = None
        self._stroke = False
        self._stroke_cursor: PointXY | None = None  # grid point under the pointer for Shift key events
        self._keys = set()
        self._ctrl = False
        self._held = set()              # modifier keys held, for the status readout (D16)
        self._wheel_rest = 0            # Alt+wheel angleDelta short of a whole notch (X8)
        self._object_action = None
        self._object_hit = self._ground_start = self._ground_last = None
        self._pointer = None
        self._captured = False
        self._capture_target = None
        self._drag_geometry = None
        self._drag_states = {}
        self._drag_snapped = False
        self._shift = False
        self._drag_objects = ()
        self._drag_running = {}
        self._hover_hit = None
        self._feature_action = None
        self._feature_hover_cell = None
        self._track_hover: int | None = None
        self._feature_overlays = FeatureOverlays()
        self._cinematic_action = None
        self._cinematic_hover: CinematicMarker | None = None
        self._cinematic_base = None     # the overlay state at the press; the drag replaces ``drag``
        self._shape_action = None       # "handle" or "lasso" while the button is down
        self._lasso = []                # the object lasso's pixel points while dragging (X3)
        self._path_action = None        # "handle" while a path point is dragged (X4)
        self._bounds_action = None      # the dragged playable-bounds edge (X6)
        self._bounds_hover_samples: tuple[tuple[object, ...], np.ndarray, np.ndarray] | None = None
        self._cinematic_last = None
        self.scatter_timer = QTimer(self)
        self.scatter_timer.setTimerType(Qt.PreciseTimer)
        self.scatter_timer.setInterval(20)
        self.scatter_timer.timeout.connect(self._scatter_tick)
        self.hold_timer = QTimer(self)
        self.hold_timer.setTimerType(Qt.PreciseTimer)
        self.hold_timer.setInterval(100)
        self.hold_timer.timeout.connect(self._hold)
        self.arrow_timer = QTimer(self)
        self.arrow_timer.setTimerType(Qt.PreciseTimer)
        self.arrow_timer.setInterval(33)
        self.arrow_timer.timeout.connect(self._arrows)
        self.controllers = None
        self.bind_controllers(controllers)
        surface.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and isinstance(event, QKeyEvent):
            if event.key() == Qt.Key_Escape and self._can_cancel_track_draft_on_escape():
                # The window shortcut can be gated off on maps without a tracks section.
                event.accept()
                return True
        is_display_change: bool = event.type() in (QEvent.Type.DevicePixelRatioChange, QEvent.Type.ScreenChangeInternal)
        # A held button owns its drag or pan cursor; its release refreshes at the new ratio.
        if is_display_change and self._button is None:
            # Qt must finish updating the surface ratio before choosing a raster.
            call_later(0, self, self.refresh_cursor)
        return False

    def bind_controllers(self, controllers):
        if self.controllers is controllers:
            return
        if self.controllers is not None:
            self.cancel()
            self.controllers.session_controller.changed.disconnect(self._session_changed)
            self.controllers.objects.changed.disconnect(self._objects_changed)
            self.controllers.objects.transients_cleared.disconnect(self._clear_objects)
            self.controllers.zones.changed.disconnect(self._zones_changed)
            self.controllers.tracks.pending_changed.disconnect(self._push_pending_track)
            self.controllers.tracks.record_loaded.disconnect(self.sync_track_guides)
            self.controllers.decals.selection_changed.disconnect(self._push_decal_rings)
            self.controllers.decals.record_loaded.disconnect(self._push_decal_rings)
            self.controllers.cinematics.gesture_cancelled.disconnect(self.cancel_cinematic_gestures)
            self.controllers.events.gesture_cancelled.disconnect(self.cancel_cinematic_gestures)
            self.controllers.shape.preview_changed.disconnect(self._push_shape)
            self.controllers.measure.points_changed.disconnect(self._push_measure)
            self.controllers.objects.spline_changed.disconnect(self._push_spline)
            self.controllers.objects.scatter_changed.disconnect(self._push_scatter)
            self.controllers.prefabs.armed_changed.disconnect(self._prefab_changed)
            self.controllers.session.document_edited.disconnect(self._push_mirror)
            self.controllers.session.document_replaced.disconnect(self._on_session_document_replaced)
            self.controllers.session_controller.map_configured.disconnect(self._push_mirror)
            self.controllers.gameplay.overlay_changed.disconnect(self._push_balance)
            self.controllers.gameplay.overlay_changed.disconnect(self._push_arrival)
            self.controllers.protect.overlay_changed.disconnect(self._push_protect)
            self.controllers.overlays.footprint_selection_changed.disconnect(self._push_footprint_selection)
            self.controllers.paths.preview_changed.disconnect(self._push_path)
            self.controllers.bounds.overlay_changed.disconnect(self._push_bounds)
            self.controllers.bounds.gesture_cancelled.disconnect(self.cancel_bounds_gestures)
            self.controllers.backdrop.ghost_changed.disconnect(self._push_backdrop)
        self.controllers = controllers
        # A frame change, a save or a swap cancels a marker drag in the controller;
        # the router then releases its capture and clears the drag overlay.
        controllers.cinematics.gesture_cancelled.connect(self.cancel_cinematic_gestures)
        controllers.events.gesture_cancelled.connect(self.cancel_cinematic_gestures)
        controllers.session_controller.changed.connect(self._session_changed)
        controllers.objects.changed.connect(self._objects_changed)
        controllers.objects.transients_cleared.connect(self._clear_objects)
        controllers.zones.changed.connect(self._zones_changed)
        controllers.tracks.pending_changed.connect(self._push_pending_track)
        controllers.tracks.record_loaded.connect(self.sync_track_guides)
        # The rings follow the selection however it changes: a Shift-place,
        # the record list, Delete, undo and redo.
        controllers.decals.selection_changed.connect(self._push_decal_rings)
        controllers.decals.record_loaded.connect(self._push_decal_rings)
        controllers.shape.preview_changed.connect(self._push_shape)
        controllers.measure.points_changed.connect(self._push_measure)
        controllers.objects.spline_changed.connect(self._push_spline)
        controllers.objects.scatter_changed.connect(self._push_scatter)
        controllers.objects.footprints_updated.connect(self._footprints_updated)
        # An armed prefab's ghost turns with R and Shift+R with the pointer still (X5).
        controllers.prefabs.armed_changed.connect(self._prefab_changed)
        # The mirror axes follow the mode, the map's size and its playable bounds.
        controllers.session.document_edited.connect(self._push_mirror)
        controllers.session.document_replaced.connect(self._on_session_document_replaced)
        controllers.session_controller.map_configured.connect(self._push_mirror)
        controllers.gameplay.overlay_changed.connect(self._push_balance)
        controllers.gameplay.overlay_changed.connect(self._push_arrival)
        controllers.protect.overlay_changed.connect(self._push_protect)
        controllers.overlays.footprint_selection_changed.connect(self._push_footprint_selection)
        controllers.paths.preview_changed.connect(self._push_path)
        controllers.bounds.overlay_changed.connect(self._push_bounds)
        controllers.bounds.gesture_cancelled.connect(self.cancel_bounds_gestures)
        controllers.backdrop.ghost_changed.connect(self._push_backdrop)
        self._push_shape()
        self._push_path()
        self._push_measure()
        self._push_mirror()
        self._push_balance()
        self._push_arrival()
        self._push_protect()
        self._push_footprint_selection()
        self._push_bounds()

    @property
    def effective_tool(self):
        return self._effective_tool

    def set_effective_tool(self, tool: str) -> None:
        if tool != self._effective_tool:
            self.focus_out()
            self._effective_tool = tool
            self.surface.set_hover(None)
            self._push_decal_rings()
            self.sync_track_guides()
            last: ObjectOverlays | None = getattr(self, "_pushed_objects", None)
            if last is not None and self.controllers is not None:
                has_spline_overlays: bool = bool(last.placed_splines) or self._spline_mode()
                if has_spline_overlays:
                    self._set_objects(last)
        self.refresh_cursor()

    def _session_changed(self, name):
        if name == "tool":
            self.focus_out()
        elif name == "mirror":
            self._push_mirror()
            self._push_mirror_ghosts()
            if self.controllers.prefabs.armed():
                self._prefab_changed(True)

    def _on_session_document_replaced(self, kind: str, _document: object) -> None:
        if kind == "map":
            self.update_stroke_line(None, Qt.NoModifier)
        self._push_mirror()

    def _push_mirror(self, *_):
        """The live mirror overlay (W4), pushed only when its value changes."""
        if self.controllers is None:
            return
        mirror = self.controllers.session_controller.mirror_overlay()
        if mirror != self._feature_overlays.mirror:
            self._push_features(mirror=mirror)

    def _mirror_ghosts(self, ghost, line, choice):
        """The live-mirror images (W4) of the hover ghost, or of the line,
        each facing its mirrored heading on the ground under it."""
        found, _note = self.controllers.objects.mirror_images(
            [p[:2] for p in line] if line else [ghost[1][:2]], ghost[2], choice)
        return tuple((ghost[0], (x, y, float(self.surface.ground_height_at(x, y))), h) for x, y, h in found)

    def _set_objects(self, overlays: ObjectOverlays) -> None:
        """The backdrop ghost and the placed spline guides follow every overlay push."""
        ghost = self.controllers.backdrop.ghost if self.controllers is not None else ()
        if overlays.backdrop_ghost != ghost:
            overlays = replace(overlays, backdrop_ghost=ghost)
        placed: tuple[PlacedSplineOverlay, ...] = ()
        if self.controllers is not None and self._spline_mode():
            placed = self.controllers.objects.spline.get_placed_overlays()
        if overlays.placed_splines != placed:
            overlays = replace(overlays, placed_splines=placed)
        self._pushed_objects = overlays
        self.surface.set_object_overlays(overlays)

    def _placement_overlay(self, state):
        """(ghost, line, images) of the placement ``state``: the ghost (at the
        press for a single object, and for a Team_NN line under Mirror, whose
        one object is placed there; else at the pointer), the line's points
        (the ones the commit places) and their live-mirror images."""
        if state.ghost is None or state.choice is None:
            return None, (), ()
        # CRC is cached by the type picker/press, never resolved by the kernel on hover.
        crc = state.choice.type_crc
        if crc is None:
            from zlib import crc32
            crc = crc32(state.choice.name.upper().encode("ascii")) & 0xffffffff
        at_press = state.pressed is not None and (
            not state.line or self.controllers.objects.team_once(state.choice))
        ghost = (crc, state.pressed if at_press else state.ghost, state.heading)
        line = tuple((x, y, state.pressed[2]) for x, y in state.points) if state.line and state.pressed else ()
        return ghost, line, self._mirror_ghosts(ghost, line, state.choice)

    def _prefab_changed(self, armed):
        """Arming, disarming or turning a prefab (X5): the hover runs again
        at the still pointer with the held Shift, as a Mirror change does;
        with no pointer, a disarm drops the ghosts."""
        if self.controllers is None:
            return
        if self._pointer is not None and self._object_tools():
            self._object_hover(self._pointer, Qt.ShiftModifier if self._shift else Qt.NoModifier)
            return
        last = getattr(self, "_pushed_objects", None)
        if not armed and last is not None and last.prefab_ghosts:
            self._set_objects(replace(last, prefab_ghosts=()))

    def _push_mirror_ghosts(self):
        """A Mirror change with the pointer still: the pending line's own
        positions (a Team_NN line keeps only its press) and every image are
        recomputed by the code the hover and the commit use."""
        last = getattr(self, "_pushed_objects", None)
        if self.controllers is None or last is None or last.ghost is None:
            return
        c = self.controllers.objects
        c.refresh_placement()
        if self._pointer is not None and self._object_tools():
            # The held Shift is kept: 3D Select mode ghosts only with it.
            self._object_hover(self._pointer, Qt.ShiftModifier if self._shift else Qt.NoModifier)
            return
        ghost, line, images = self._placement_overlay(c.placement)
        if ghost is None:
            ghost, line, images = last.ghost, last.line_preview, self._mirror_ghosts(
                last.ghost, last.line_preview, c.placement.choice)
        updated = replace(last, ghost=ghost, line_preview=line, mirror_ghosts=images)
        if updated != last:
            self._set_objects(updated)

    def _objects_changed(self, name):
        if name == "mode":
            self._clear_objects()
        elif name == "placement_type" and self._object_action in ("place", "place_line", "scatter"):
            objects = self.controllers.objects
            if self._object_action == "scatter" and objects.density.stroke is not None:
                pass        # a Density stroke replays with the new type (DensityTool.setting_changed)
            else:
                objects.cancel_transients()
        elif name == "scatter_radius" and self.controllers.objects.get("scatter_fill") == "Density":
            self._push_scatter()        # the Density ring follows its radius with the pointer still

    def _push_scatter(self):
        """A density stroke recomputed outside a pointer move (a setting,
        Mirror, an edit, Undo or Redo, the catalogue arriving): the retained
        ghosts follow, and the ring its radius, without re-picking."""
        last = getattr(self, "_pushed_objects", None)
        if self.controllers is None or last is None or not self._object_tools():
            return
        c = self.controllers.objects
        ring = last.scatter_ring
        if ring is not None:
            ring = (ring[0], c.get("scatter_radius"))
        updated = replace(last, scatter_ring=ring, scatter_ghosts=c.scatter_ghosts, field=self._field_overlay())
        if updated != last:
            self._set_objects(updated)

    def _push_backdrop(self):
        """The backdrop helper's ghost changed (Preview, a box change, Place
        or Cancel): push it with the overlays last pushed."""
        last = getattr(self, "_pushed_objects", None)
        self._set_objects(last if last is not None else ObjectOverlays())

    def _zones_changed(self, name):
        if name == "zone_mode":
            self.cancel_feature_gestures()

    # Feature gestures (Decals, Tracks, AI Zones; the recorded test results).
    def _feature_tools(self):
        return self.effective_tool in FEATURE_TOOLS

    def _push_features(self, **changes):
        self._feature_overlays = replace(self._feature_overlays, **changes)
        setter = getattr(self.surface, "set_feature_overlays", None)
        if callable(setter):
            setter(self._feature_overlays)

    def _decal_rings(self):
        """Selection rings for the Decals tool; none for other tools."""
        return self._decal_corners() if self.effective_tool == "Decals" else ()

    def _push_decal_rings(self, *_):
        if self.controllers is None or self.controllers.decals.drag is not None:
            return   # a drag pushes its moved rings itself
        rings = self._decal_rings()
        if rings != self._feature_overlays.decal_selection:
            self._push_features(decal_selection=rings)

    def _push_pending_track(self):
        pending = self.controllers.tracks.pending
        points = tuple((x, y, self.surface.ground_height_at(x, y)) for x, y in pending.points) \
            if pending.active else ()
        self._push_features(pending_track=points)

    def sync_track_guides(self) -> None:
        if self.controllers is None:
            return
        track: TracksController = self.controllers.tracks
        current: TrackInfo | None = track.current() if self.effective_tool == "Tracks" else None
        shown: FeatureOverlays = self._feature_overlays
        if current != shown.selected_track:
            self._track_hover = None
        index: int = track.point if self._track_hover is None else self._track_hover
        active: int | None = index if current is not None and 0 <= index < len(current.points) else None
        if current != shown.selected_track or active != shown.track_active_index:
            self._push_features(selected_track=current, track_active_index=active)

    def _ground_xy(self, pos):
        hit = self.surface.pick_ground(pos)
        return None if hit is None else (float(hit[0]), float(hit[1]))

    def _gesture_xy(self, pos):
        """Ramp, Plateau and Measure keep going past the map edge: the
        unbounded ground position; the shape geometry clips the work."""
        pick = getattr(self.surface, "pick_ground_plane", None) or self.surface.pick_ground
        hit = pick(pos)
        return None if hit is None else (float(hit[0]), float(hit[1]))

    def _decal_corners(self, positions=None):
        decals = self.controllers.decals
        doc = decals.session.map_document
        corners = []
        for index in decals.selection:
            try:
                decal = doc.decals[index]
                x, y = (positions or {}).get(index, decal.position[:2])
                angle = float(decal.angle or 0.)
                hx, hy = (abs(float(v)) / 2 for v in decal.scale)
            except (AttributeError, IndexError, TypeError, ValueError):
                continue
            c, s = math.cos(angle), math.sin(angle)
            corners.append(tuple((x + px*c - py*s, y + px*s + py*c)
                                 for px, py in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))))
        return tuple(corners)

    def _pick_track_point(self, pos: QPointF) -> tuple[int, int] | None:
        """Pick the nearest control point within the current style's handle radius."""
        surface: ViewportSurface = self.surface
        is_modern: bool = surface.overlay_style == "modern"
        if is_modern and not surface.tracks_visible:
            return None
        best: tuple[float, int, int] | None = None
        tracks: TracksController = self.controllers.tracks
        for track, record in enumerate(tracks.records()):
            if not record.points:
                continue
            if is_modern:
                screen: np.ndarray = self._project_track_handles(record)
            else:
                points: np.ndarray = np.array(
                    [(tuple(point[:WORLD_AXES]) + (0.0,) * WORLD_AXES)[:WORLD_AXES] for point in record.points],
                    dtype=float,
                ).reshape(-1, WORLD_AXES)
                screen = surface.project(points)
            for point, (screen_x, screen_y) in enumerate(screen):
                distance: float = math.hypot(screen_x - pos.x(), screen_y - pos.y())
                is_active: bool = track == tracks.record and point == self._feature_overlays.track_active_index
                radius_px: float = TRACK_PICK_PIXELS
                if is_modern:
                    radius_px = MODERN_STYLE.active_radius_px if is_active else MODERN_STYLE.handle_radius_px
                if distance <= radius_px and (best is None or distance < best[0]):
                    best = (distance, track, point)
        return None if best is None else best[1:]

    def _project_track_handles(self, track: "TrackInfo") -> np.ndarray:
        from ..d3d.prim_scene import water_level
        from ..d3d.prims import TerrainSampler
        from .d3d_view import D3DTerrainView

        heights: np.ndarray | None = None
        sampler: TerrainSampler | None = None
        if isinstance(self.surface, CameraSurface):
            geometry: HeightfieldGeometry = self.surface._heightfield_geometry()
            heights = geometry.heights if geometry.valid else None
        if heights is not None and isinstance(self.surface, D3DTerrainView):
            sampler = TerrainSampler(heights, water=water_level(self.surface._document), sample_normals=False)
        world_points: tuple[PointWorld, ...] = track_guide_points(
            track.points, heights, terrain_surface.of(self.surface), track, sampler,
        )
        return self._project_visible_handles(world_points)

    def _update_track_hover(self, position: QPointF) -> None:
        shown: FeatureOverlays = self._feature_overlays
        track: TrackInfo | None = shown.selected_track
        if track is None or not track.points:
            return
        projected: np.ndarray = self._project_track_handles(track)
        hovered: int | None = self._nearest_handle(
            position, projected, shown.track_active_index, MODERN_STYLE.handle_radius_px, MODERN_STYLE.active_radius_px,
        )
        if hovered != self._track_hover:
            self._track_hover = hovered
            self.sync_track_guides()

    def _feature_press(self, event: QMouseEvent, operation: str) -> bool:
        """Run one feature gesture's press; return True when it handled the event."""
        family = operation.split(".")[0]
        pos = event.position()
        world = self._ground_xy(pos)
        decals, tracks, zones = (self.controllers.decals, self.controllers.tracks, self.controllers.zones)
        if world is None and operation not in ("tracks.pick",):
            if family == "decals" and operation == "decals.place":
                decals.report("warning", "Point at the terrain to place a decal")
            return True
        if operation == "decals.place":
            decals.place_world(*world)
        elif operation == "decals.pick":
            toggle = bool(event.modifiers() & Qt.ControlModifier)
            index = decals.decal_at(*world)
            if index is None or toggle:
                decals.select_decal(index, toggle=toggle)
            else:
                if index not in decals.selection:
                    decals.select_decal(index)
                if decals.begin_drag(*world):
                    self._feature_action = "decal_pending"
                    self._capture()
            self._push_features(decal_selection=self._decal_corners())
        elif operation in ("tracks.start", "tracks.extend"):
            (tracks.start_at if operation == "tracks.start" else tracks.extend_at)(*world)
        elif operation == "tracks.pick":
            self._press_track_point(pos, world)
        elif operation == "zones.click":
            zones.click_cell(world[0] / 20, world[1] / 20)
        elif operation == "zones.ctrl_click":
            zones.ctrl_click(*world)
        elif operation in ("zones.paint", "zones.erase"):
            if zones.begin_stroke("paint" if operation == "zones.paint" else "erase"):
                self._feature_action = "zone_stroke"
                self._capture()
                cells = zones.stroke_to(world[0] / 20, world[1] / 20)
                self._push_features(zone_preview=cells, zone_preview_mode=zones.stroke.mode)
        else:
            return False
        return True

    def _press_track_point(self, position: QPointF, world: PointXY | None) -> None:
        tracks: TracksController = self.controllers.tracks
        is_map: bool = getattr(self.surface, "is_2d", False)
        extends_draft: bool = is_map and tracks.pending.active
        if extends_draft and world is not None:
            tracks.extend_at(*world)
            return
        hit: tuple[int, int] | None = self._pick_track_point(position)
        if is_map:
            self.surface.select_track_at(position, hit)
        elif hit is not None:
            signal = getattr(self.surface, "feature_picked", None)
            if signal is not None:
                signal.emit("tracks", *hit)
        if hit is not None and tracks.begin_point_drag(*hit):
            self._track_hover = None
            self.sync_track_guides()
            self._feature_action = "point_pending"
            self._capture()

    def _emit_cursor(self, world):
        """The status readout follows the cursor's ground point (grid units);
        the 2D view emits its own before it routes the move."""
        signal = getattr(self.surface, "cursor_moved", None)
        if world is not None and signal is not None and not getattr(self.surface, "is_2d", False):
            signal.emit(world[0] / 20, world[1] / 20)

    def _feature_move(self, event: QMouseEvent) -> PointXY | None:
        pos, action = event.position(), self._feature_action
        self._pointer = pos
        world = self._ground_xy(pos)
        if action in ("decal_pending", "point_pending") and (pos - self._start).manhattanLength() > 4:
            action = self._feature_action = action.replace("pending", "drag")
        if action is None and self.effective_tool == "Tracks":
            if self.surface.overlay_style == "modern":
                self._update_track_hover(pos)
        if world is None:
            modern_zone_hover: bool = self.surface.overlay_style == "modern" and self.effective_tool == "AI Zones"
            if action is None and modern_zone_hover:
                self.update_zone_footprint(None, shift=False)
            return None
        if action == "zone_stroke":
            zones = self.controllers.zones
            self._push_features(zone_preview=zones.stroke_to(world[0] / 20, world[1] / 20))
        elif action == "decal_drag":
            decals = self.controllers.decals
            decals.drag_to(*world)
            self._push_features(decal_selection=self._decal_corners(decals.drag.positions()))
        elif action == "point_drag":
            tracks = self.controllers.tracks
            tracks.drag_point_to(*world)
            self._push_features(track_drag=tracks.point_drag.position if tracks.point_drag else None)
        elif action is None:
            self._feature_hover(world, event.modifiers())
        return world

    def _feature_hover(self, world, mods):
        shift = bool(mods & Qt.ShiftModifier) or self._shift
        tool = self.effective_tool
        if world is None:
            self._feature_hover_cell = None
            if self._feature_overlays.decal_footprint or self._feature_overlays.zone_footprint:
                self._push_features(decal_footprint=(), zone_footprint=frozenset())
        elif tool == "Decals":
            self.update_decal_footprint(world, shift)
        elif tool == "AI Zones":
            self.update_zone_footprint(world, shift=shift)

    def update_zone_footprint(self, world: PointXY | None, *, shift: bool) -> None:
        if world is None:
            self._feature_hover_cell = None
            if self._feature_overlays.zone_footprint:
                self._push_features(zone_footprint=frozenset())
            return
        grid_x, grid_y = world[0] / CELL_SIZE, world[1] / CELL_SIZE
        zones: ZonesController = self.controllers.zones
        settings: tuple[object, ...] = (zones.record, zones.get("zone_mode"), zones.get("brush"), zones.get("cell_radius"))
        cell: tuple[object, ...] = (math.floor(grid_x), math.floor(grid_y), shift, *settings)
        if cell == self._feature_hover_cell:
            return
        self._feature_hover_cell = cell
        cells: frozenset[ZoneCell] | None = zones.footprint(grid_x, grid_y, shift=shift)
        self._push_features(zone_footprint=cells or frozenset())

    def update_decal_footprint(self, world: PointXY | None, is_placing: bool) -> None:
        corners: tuple[PointXY, ...] = ()
        if world is not None and is_placing:
            corners = tuple(self.controllers.decals.footprint(*world))
        if corners != self._feature_overlays.decal_footprint:
            self._push_features(decal_footprint=corners)

    def _feature_release(self, event):
        action, self._feature_action = self._feature_action, None
        decals, tracks, zones = (self.controllers.decals, self.controllers.tracks, self.controllers.zones)
        if action == "zone_stroke":
            world = self._ground_xy(event.position())
            if world is not None:
                zones.stroke_to(world[0] / 20, world[1] / 20)
            zones.end_stroke()
        elif action == "decal_drag":
            world = self._ground_xy(event.position())
            if world is not None:
                decals.drag_to(*world)
            decals.end_drag()
        elif action == "decal_pending":
            decals.cancel_drag()
        elif action == "point_drag":
            world = self._ground_xy(event.position())
            if world is not None:
                tracks.drag_point_to(*world)
            tracks.end_point_drag()
        elif action == "point_pending":
            tracks.cancel_point_drag()
        self._release_capture()
        self._push_features(zone_preview=frozenset(), zone_preview_mode="", track_drag=None,
                            decal_selection=self._decal_corners())

    def _release_capture(self):
        if self._captured:
            self._captured = False
            target, self._capture_target = self._capture_target, None
            target.releaseMouse()

    def cancel_feature_gestures(self):
        """Cancel an open zone stroke, decal drag or point drag without writing;
        a pending track is not a gesture and keeps its points (§2.4)."""
        if self.controllers is None:
            return
        self.controllers.zones.cancel_stroke()
        self.controllers.decals.cancel_drag()
        self.controllers.tracks.cancel_point_drag()
        if self._feature_action is not None:
            self._button = self._start = self._last = None
        self._feature_action = None
        self._feature_hover_cell = None
        if self._track_hover is not None:
            self._track_hover = None
            self.sync_track_guides()
        self._release_capture()
        # The selection rings stay: they show state, not a gesture.
        rest = FeatureOverlays(pending_track=self._feature_overlays.pending_track, decal_selection=self._decal_rings())
        if self._feature_overlays != rest:
            self._push_features(decal_footprint=(), decal_selection=rest.decal_selection, zone_footprint=frozenset(),
                                zone_preview=frozenset(), zone_preview_mode="", track_drag=None)

    # Ramp and Plateau (W1; Phase 7 Decisions 2, 4 and 4a). The controller
    # owns the pending shape; the router feeds it world points and runs the
    # handle drag and the lasso, which a focus loss cancels.
    def _shape_tools(self):
        return self.effective_tool in GESTURE_SHAPE_TOOLS and self.controllers is not None

    def _measure_tools(self):
        return self.effective_tool == "Measure" and self.controllers is not None

    def _push_balance(self):
        """The balance report's paths (W6), pushed when the overlay changes."""
        overlay = self.controllers.gameplay.balance_overlay()
        if overlay is not self._feature_overlays.balance:
            self._push_features(balance=overlay)

    def _push_arrival(self):
        """The space arrival lines (M9) and the reinforcement zones (E4,
        E12): the overlays the controller's idle push announced (no report
        is read here)."""
        overlay = self.controllers.gameplay.shown_arrival()
        zones = self.controllers.gameplay.shown_zones()
        if overlay is not self._feature_overlays.arrival or zones is not self._feature_overlays.drop_zones:
            self._push_features(arrival=overlay, drop_zones=zones)

    def _push_protect(self):
        """The protect regions' outlines and the masked-vertex preview (X1)."""
        protect = self.controllers.protect
        outlines = getattr(protect, "outlines", tuple)()
        masked = protect.masked_points()
        polygon = getattr(protect, "mask_outlines", tuple)()
        if (outlines != self._feature_overlays.protect or masked != self._feature_overlays.masked
                or polygon != self._feature_overlays.mask_polygon):
            self._push_features(protect=outlines, masked=masked, mask_polygon=polygon)

    def _push_footprint_selection(self):
        """The selected objects' footprint cells (X3), while the layer shows."""
        cells = self.controllers.overlays.footprint_selection()
        if cells != self._feature_overlays.footprint_selection:
            self._push_features(footprint_selection=cells)

    def _push_measure(self):
        points = tuple(self.controllers.measure.points)
        if points != self._feature_overlays.measure:
            self._push_features(measure=points)

    def update_stroke_line(self, point: PointXY | None, modifiers: Qt.KeyboardModifier) -> None:
        self._stroke_cursor = point
        line: tuple[PointXY, PointXY] | None = None
        # Alt+Shift belongs to the size wheel, so only Shift without Alt previews a line.
        is_line_modifier: bool = modifiers & (Qt.ShiftModifier | Qt.AltModifier) == Qt.ShiftModifier
        if point is not None and is_line_modifier:
            start: PointXY | None = self.controllers.strokes.line_start(self.effective_tool)
            if start is not None:
                line = (grid_to_world(*start), grid_to_world(*point))
        if line != self._feature_overlays.stroke_line:
            self._push_features(stroke_line=line)

    def _push_shape(self) -> None:
        controller: ShapeController = self.controllers.shape
        shape: ShapeOverlay | None = controller.preview()
        active: int | None = controller.dragging if controller.dragging is not None else controller.hover_handle
        if shape != self._feature_overlays.shape or active != self._feature_overlays.shape_active_index:
            self._push_features(shape=shape, shape_active_index=active)

    def _shape_hover(self, pos: QPointF) -> int | None:
        """Set the ramp end used by the shape handle gesture."""
        shape: ShapeController = self.controllers.shape
        is_modern: bool = self.surface.overlay_style == "modern"
        shape.hover_handle = self._pick_ground_handle(pos, shape.handle_points(), shape.hover_handle, is_modern)
        if is_modern:
            self._push_shape()
        return shape.hover_handle

    def _shape_press(self, event: QMouseEvent, operation: str) -> None:
        shape: ShapeController = self.controllers.shape
        world: PointXY | None = self._gesture_xy(event.position())
        if operation == "shape.handle":
            if shape.begin_handle(shape.hover_handle):
                self._shape_action = "handle"
                self._capture()
            return
        if world is None:
            if operation:
                shape.report("warning", "Point at the terrain")
            return
        if operation == "stamp.apply":
            shape.stamp_apply(*world)
        elif operation == "shape.point":
            shape.add_point(*world)
        elif operation == "shape.pick_target":
            shape.pick_target(*world)
        elif operation == "shape.lasso":
            if shape.begin_lasso(*world):
                self._shape_action = "lasso"
                self._capture()

    def _shape_move(self, event: QMouseEvent) -> PointXY | None:
        """Hover finds the handle under the cursor; a drag moves it or extends
        the lasso. Returns the ground point (x, y) or None."""
        shape: ShapeController = self.controllers.shape
        action: str | None = self._shape_action
        self._pointer = event.position()
        world: PointXY | None = self._ground_xy(event.position())  # the readout stays on the map
        if self.effective_tool == STAMP_TOOL:
            # Off the map the gesture point still places the ghost, so a stamp can hang over an edge.
            point: PointXY | None = world if world is not None else self._gesture_xy(event.position())
            if point is not None:
                shape.stamp_hover(*point)
            return world
        if action is None:
            self._shape_hover(event.position())
            self.refresh_cursor()
            return world
        point = self._gesture_xy(event.position())
        if point is None:
            return world
        if action == "handle":
            shape.drag_handle(*point)
        elif action == "lasso":
            shape.extend_lasso(*point)
        return world

    def _shape_release(self, event: QMouseEvent) -> None:
        shape, action = self.controllers.shape, self._shape_action
        self._shape_action = None
        self._release_capture()
        world = self._gesture_xy(event.position())
        if action == "handle":
            if world is not None:
                shape.drag_handle(*world)
            shape.end_handle()
            if self.surface.overlay_style == "modern":
                self._shape_hover(event.position())
        elif action == "lasso":
            if world is not None:
                shape.end_lasso(*world)
            else:
                shape.end_lasso()

    def cancel_shape_gestures(self) -> None:
        """Drop a handle drag or an open lasso; the pending shape stays (as a
        pending track does) until Esc or a tool, shell or map change."""
        if self._shape_action is not None:
            self._shape_action = None
            self._button = self._start = self._last = None
            self._release_capture()
        if self.controllers is not None:
            shape: ShapeController = self.controllers.shape
            shape.cancel_drag()
            if self.surface.overlay_style == "modern" and shape.hover_handle is not None:
                shape.hover_handle = None
                self._push_shape()

    # The Path tool (X4): the controller owns the pending points, the selected
    # path and the drag's copy; the router feeds it world points and runs the
    # handle drag, which a focus loss cancels. A drag moves the overlay only.
    def _path_tools(self):
        return self.effective_tool == PATH_TOOL and self.controllers is not None

    def _push_path(self) -> None:
        controller: PathController = self.controllers.paths
        path: PathOverlay | None = controller.overlay()
        active: int | None = controller.dragging if controller.dragging is not None else controller.hover_handle
        points: tuple[PointXY, ...] = controller.handle_points() if path is None else ()
        draft_point: PointXY | None = points[0] if len(points) == 1 else None
        shown: FeatureOverlays = self._feature_overlays
        if (path, draft_point, active) != (shown.path, shown.path_draft_point, shown.path_active_index):
            self._push_features(path=path, path_draft_point=draft_point, path_active_index=active)

    def _path_hover(self, pos: QPointF) -> int | None:
        """Set the point used by the path handle and remove gestures."""
        paths: PathController = self.controllers.paths
        is_modern: bool = self.surface.overlay_style == "modern"
        paths.hover_handle = self._pick_ground_handle(pos, paths.handle_points(), paths.hover_handle, is_modern)
        if is_modern:
            self._push_path()
        return paths.hover_handle

    def _pick_ground_handle(
        self, pos: QPointF, handles: tuple[PointXY, ...], active_index: int | None, is_modern: bool,
    ) -> int | None:
        from ..controllers.shaping import HANDLE_PIXELS

        if not handles:
            return None
        normal_radius_px: float = MODERN_STYLE.handle_radius_px if is_modern else HANDLE_PIXELS
        active_radius_px: float = MODERN_STYLE.active_radius_px if is_modern else HANDLE_PIXELS
        projected: np.ndarray = self._project_field_handles(handles, is_modern)
        return self._nearest_handle(pos, projected, active_index, normal_radius_px, active_radius_px)

    def _nearest_handle(
        self, pos: QPointF, projected: np.ndarray, active_index: int | None,
        normal_radius_px: float, active_radius_px: float,
    ) -> int | None:
        nearest: tuple[float, int] | None = None
        for index, (screen_x, screen_y) in enumerate(projected):
            distance: float = math.hypot(screen_x - pos.x(), screen_y - pos.y())
            radius_px: float = active_radius_px if index == active_index else normal_radius_px
            if distance <= radius_px and (nearest is None or distance < nearest[0]):
                nearest = (distance, index)
        return nearest[1] if nearest is not None else None

    def _path_press(self, event, operation):
        paths = self.controllers.paths
        if operation == "paths.handle":
            if paths.begin_handle(paths.hover_handle):
                self._path_action = "handle"
                self._capture()
            return
        if operation == "paths.remove":
            paths.remove_point(paths.hover_handle)
            return
        if operation == "paths.point":
            world = self._gesture_xy(event.position())
            if world is None:
                paths.report("warning", "Point at the terrain")
            else:
                paths.add_point(*world)

    def _path_move(self, event):
        paths = self.controllers.paths
        self._pointer = event.position()
        world = self._ground_xy(event.position())
        if self._path_action is None:
            self._path_hover(event.position())
            self.refresh_cursor()
            return world
        point = self._gesture_xy(event.position())
        if point is not None:
            paths.drag_handle(*point)
        return world

    def _path_release(self, event: QMouseEvent) -> None:
        paths = self.controllers.paths
        self._path_action = None
        self._release_capture()
        world = self._gesture_xy(event.position())
        if world is not None:
            paths.drag_handle(*world)
        paths.end_handle()
        if self.surface.overlay_style == "modern":
            self._path_hover(event.position())

    def cancel_path_gestures(self) -> None:
        """Drop a path point drag: the stored or pending points stand."""
        if self._path_action is not None:
            self._path_action = None
            self._button = self._start = self._last = None
            self._release_capture()
        if self.controllers is not None:
            paths: PathController = self.controllers.paths
            paths.cancel_drag()
            if self.surface.overlay_style == "modern" and paths.hover_handle is not None:
                paths.hover_handle = None
                self._push_path()

    # Playable-bounds edge handles (X6): Select tool, Select mode, the mode on.

    def _bounds_mode(self):
        return (self._object_tools() and self.effective_tool == "Select"
                and self.controllers.objects.get("mode") == "Select" and self.controllers.bounds.active())

    def _push_bounds(self):
        overlay = self.controllers.bounds.current_overlay()
        if overlay != self._feature_overlays.bounds:
            self._push_features(bounds=overlay)

    def _bounds_hover(self, pos: QPointF) -> str | None:
        """Pick a Modern handle first, then the closest sampled edge."""
        from .. import bounds_edit
        bounds: BoundsController = self.controllers.bounds
        rect: WorldBounds | None = bounds.rect() if self._bounds_mode() else None
        frame: tuple[float, float, float, float] | None = bounds.frame() if rect is not None else None
        if rect is None or frame is None:
            bounds.set_hover(None)
            return None

        surface: ViewportSurface = self.surface
        is_modern: bool = surface.overlay_style == "modern"
        active_index: int | None = (
            bounds_edit.EDGES.index(bounds.hover_edge) if is_modern and bounds.hover_edge else None
        )
        clipped_edges: tuple[np.ndarray, np.ndarray] | None = None
        if is_modern and isinstance(surface, CameraSurface):
            width_px, height_px = surface.view_size()
            _, view, projection = surface.effective_camera.matrices(width_px, height_px)
            geometry: HeightfieldGeometry = surface._heightfield_geometry()
            # A model refresh replaces the geometry even if it reuses the heights array.
            # A weak reference lets the previous terrain go even when hovering stops.
            key: tuple[object, ...] = (
                rect, frame, ref(geometry) if geometry.valid else None,
                width_px, height_px, view.tobytes(), projection.tobytes(),
            )
            cached = self._bounds_hover_samples
            if cached is None or cached[0] != key:
                samples: list[np.ndarray] = [
                    bounds_edit.edge_points(rect, edge, BOUNDS_SAMPLE_STEP, frame) for edge in bounds_edit.EDGES
                ]
                offsets: np.ndarray = np.cumsum((0, *(len(edge) for edge in samples)))
                xy: np.ndarray = np.concatenate((*samples, bounds_handle_points(rect)))
                ground: np.ndarray | float = (
                    terrain_surface.of(surface).heights_at(geometry.heights, xy[:, 0], xy[:, 1])
                    if geometry.valid else 0.0
                )
                lifted: np.ndarray = np.broadcast_to(ground + TOOL_GUIDE_LIFT_WORLD, len(xy))
                world: np.ndarray = np.column_stack((xy, lifted))
                cached = self._bounds_hover_samples = key, world, offsets
            _, world, offsets = cached
            projected: ProjectedPoints = project_points(world, view, projection, width_px, height_px)
            pixels: np.ndarray = projected.pixels
            in_depth: np.ndarray = projected.is_within_clip_depth
            pixels[~in_depth] = np.nan
            edge_end: int = int(offsets[-1])
            handle: int | None = self._nearest_handle(
                pos, pixels[edge_end:], active_index, MODERN_STYLE.handle_radius_px, MODERN_STYLE.active_radius_px,
            )
            if handle is not None:
                bounds.set_hover(bounds_edit.EDGES[handle])
                return bounds.hover_edge

            # The cursor can use raw pixels for whole segments. Recover the visible
            # portion of depth crossings, excluding joins between different edges.
            edge_depth: np.ndarray = in_depth[:edge_end]
            crosses: np.ndarray = edge_depth[:-1] ^ edge_depth[1:]
            crosses[offsets[1:-1] - 1] = False
            crossing_indices: np.ndarray = np.flatnonzero(crosses)
            if len(crossing_indices):
                clip: np.ndarray | None = projected.clip_positions
                assert clip is not None, "A 3D bounds edge needs homogeneous clip positions"
                starts, ends, visible = overlay_style._clip_segments_to_frustum(
                    clip[crossing_indices], clip[crossing_indices + 1], width_px, height_px, BOUNDS_HANDLE_PIXELS,
                )
                clipped_offsets: np.ndarray = np.searchsorted(crossing_indices[visible], offsets)
                # NaN separators let edge_distance measure each clipped pair independently.
                visible_starts: np.ndarray = starts[visible]
                clipped_runs: np.ndarray = np.stack(
                    (np.full_like(visible_starts, np.nan), visible_starts, ends[visible]), axis=1,
                )
                clipped_edges = clipped_offsets, clipped_runs
        else:
            if is_modern:
                handle = self._pick_ground_handle(pos, bounds_handle_points(rect), active_index, True)
                if handle is not None:
                    bounds.set_hover(bounds_edit.EDGES[handle])
                    return bounds.hover_edge
            samples = [bounds_edit.edge_points(rect, edge, BOUNDS_SAMPLE_STEP, frame) for edge in bounds_edit.EDGES]
            offsets = np.cumsum((0, *(len(edge) for edge in samples)))
            flat: np.ndarray = np.concatenate(samples)
            sample_ground_heights: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = getattr(
                surface, "ground_heights_at", None,
            )
            ground_z: np.ndarray | list[float] = (
                sample_ground_heights(flat[:, 0], flat[:, 1]) if sample_ground_heights is not None
                else [surface.ground_height_at(x, y) for x, y in flat]
            )
            pixels = surface.project(np.c_[flat, np.asarray(ground_z, dtype=float)])

        best: tuple[float, str] | None = None
        cursor: PointXY = pos.x(), pos.y()
        for index, edge in enumerate(bounds_edit.EDGES):
            points: np.ndarray = pixels[offsets[index]:offsets[index + 1]]
            if clipped_edges is not None:
                clipped_offsets, clipped_runs = clipped_edges
                start, end = clipped_offsets[index:index + 2]
                if start < end:
                    points = np.concatenate((points, clipped_runs[start:end].reshape(-1, PIXEL_AXES)))
            distance: float = bounds_edit.edge_distance(points, cursor)
            if distance <= BOUNDS_HANDLE_PIXELS and (best is None or distance < best[0]):
                best = (distance, edge)
        bounds.set_hover(None if best is None else best[1])
        return bounds.hover_edge

    def _bounds_press(self, event):
        # The edge moves by the pointer's travel from the press, and only
        # once it passed the click threshold: a click writes nothing.
        origin = self._gesture_xy(event.position())
        if self.controllers.bounds.begin(self.controllers.bounds.hover_edge, origin):
            self._bounds_action = self.controllers.bounds.edge
            self._bounds_from, self._bounds_moved = event.position(), False
            self._capture()
            self.refresh_cursor()

    def _bounds_travelled(self, position):
        if not self._bounds_moved and (position - self._bounds_from).manhattanLength() > 4:
            self._bounds_moved = True
        return self._bounds_moved

    def _bounds_move(self, event):
        self._pointer = event.position()
        world = self._gesture_xy(event.position())
        if world is not None and self._bounds_travelled(event.position()):
            self.controllers.bounds.drag(*world)     # off the ground (the sky): the last draft stands
        return world

    def _bounds_release(self, event: QMouseEvent) -> None:
        self._bounds_action = None
        self._release_capture()
        pos: QPointF = event.position()
        world: PointXY | None = self._gesture_xy(pos)
        bounds: BoundsController = self.controllers.bounds
        if world is not None and bounds.dragging() and self._bounds_travelled(pos):
            bounds.drag(*world)
        bounds.end()
        if self.surface.overlay_style == "modern":
            width_px, height_px = self.surface.view_size()
            if not (0 <= pos.x() < width_px and 0 <= pos.y() < height_px):
                bounds.set_hover(None)
                return
        self._bounds_hover(pos)

    def cancel_bounds_gestures(self):
        """Drop a bounds drag: nothing is written."""
        if self._bounds_action is not None:
            self._bounds_action = None
            self._button = self._start = self._last = None
            self._release_capture()
        if self.controllers is not None:
            self.controllers.bounds.cancel()
        self.refresh_cursor()

    def gesture_key(self, event: QKeyEvent) -> bool:
        """Enter/Return apply (in Modern they also finish a track draft),
        Backspace removes the last point and Esc cancels while the active tool
        has a pending gesture (Decision 4a); False otherwise, so the key falls
        through to today's handling."""
        if self.controllers is None or event.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            return False
        key = event.key()
        if key == Qt.Key_Escape and self._bounds_action is not None:
            self.cancel_bounds_gestures()
            return True
        if self._measure_tools() and self.controllers.measure.pending():
            if key == Qt.Key_Backspace:
                self.controllers.measure.remove_last()
                return True
            if key == Qt.Key_Escape:
                self.controllers.measure.clear()
                return True
        if key in (Qt.Key_Return, Qt.Key_Enter) and self._has_modern_track_draft():
            self.controllers.registry.run("tracks.finish_track")
            return True
        if self._spline_mode() and self.controllers.objects.spline.pending():
            objects = self.controllers.objects
            dragging = self._object_action == "spline_drag"
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if not dragging:
                    objects.spline_apply()
                return True
            if key == Qt.Key_Backspace:
                if not dragging and objects.spline.remove_last():
                    objects._spline_status()
                return True
            if key == Qt.Key_Escape:
                if dragging:
                    self._clear_objects()
                    self._finish()
                objects.spline_cancel()
                return True
        if self._field_mode() and self.controllers.objects.density.field_pending():
            objects = self.controllers.objects
            dragging = self._object_action == "field_drag"
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if not dragging:
                    objects.field_apply()
                return True
            if key == Qt.Key_Backspace:
                if not dragging:
                    objects.field_remove_last()
                return True
            if key == Qt.Key_Escape:
                if dragging:
                    self._clear_objects()
                    self._finish()
                objects.field_cancel()
                return True
        if key == Qt.Key_Escape and self._object_tools():
            objects: ObjectsController = self.controllers.objects
            can_release: bool = self._object_action is None and objects.get("mode") == "Scatter"
            if can_release and objects.selected_ids():
                objects.select(())
                return True
        paths = self.controllers.paths
        if self._path_tools() and (paths.pending or paths.selected_index() is not None
                                   or self._path_action is not None):
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if self._path_action is None:
                    paths.apply()
                return True
            if key == Qt.Key_Backspace:
                if self._path_action is None:
                    paths.remove_last()
                return True
            if key == Qt.Key_Escape:
                if self._path_action is not None:
                    self.cancel_path_gestures()
                else:
                    paths.cancel()
                return True
        if self._shape_tools() and self.controllers.shape.pending():
            shape = self.controllers.shape
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if self._shape_action is None:
                    shape.apply()
                return True
            if key == Qt.Key_Backspace:
                if self._shape_action is None:
                    shape.remove_last()
                return True
            if key == Qt.Key_Escape:
                self.cancel_shape_gestures()
                shape.cancel()
                return True
        return False

    # Cinematic marker gestures (Phase 5 M1; inventory §16.1, Decision 4).
    def _cinematic_tools(self):
        return self.effective_tool in CINEMATIC_TOOLS

    def _cinematics_active_pointer(self) -> bool:
        is_idle: bool = self._button is None and not self._keys
        return is_idle and self._cinematic_tools() and self.surface.overlay_style == "modern"

    def _push_cinematic(self, drag: PointWorld | None = None) -> None:
        setter = getattr(self.surface, "set_cinematic_overlays", None)
        if not callable(setter):
            return
        base = self._cinematic_base if self._cinematic_base is not None else self.controllers.cinematics.overlay_state()
        setter(replace(base, drag=drag))

    def refresh_cinematic_hover_overlay(self, state: CinematicOverlays) -> CinematicOverlays:
        hover: CinematicMarker | None = self._cinematic_hover
        if hover is None or self.surface.overlay_style == "legacy" or state.drag is not None:
            return state
        if hover.kind == "key":
            assert hover.row is not None, "A cinematic key has a document row"
            return replace(state, hover_key=(hover.slot, hover.row))
        point: PointWorld | None = {"camera": state.camera, "target": state.target, "event": state.event}[hover.kind]
        if point == hover.position:
            return replace(state, hover_marker=point)
        if point is not None and self._pointer is not None:
            projected: np.ndarray = self._project_visible_handles((point,))
            radius_px: float = MODERN_STYLE.active_radius_px
            if self._nearest_handle(self._pointer, projected, 0, radius_px, radius_px) is not None:
                self._cinematic_hover = replace(hover, position=point)
                return replace(state, hover_marker=point)
        self._cinematic_hover = None
        return state

    def _set_cinematic_hover(self, marker: "CinematicMarker | None") -> None:
        if marker != self._cinematic_hover:
            self._cinematic_hover = marker
            if self._cinematic_action is None:
                self._push_cinematic()

    def _pick_cinematic_marker(self, pos: QPointF) -> "CinematicMarker | None":
        """Pick the nearest key, camera or target, or event in priority order.

        Modern uses the visible handle radius. Legacy uses TRACK_PICK_PIXELS.
        """
        cinematics = self.controllers.cinematics
        markers: tuple[CinematicMarker, ...] = cinematics.markers()
        if not markers:
            return None
        points: tuple[PointWorld, ...] = tuple(marker.position for marker in markers)
        is_modern: bool = self.surface.overlay_style == "modern"
        screen: np.ndarray = (
            self._project_visible_handles(points) if is_modern else self.surface.project(np.asarray(points))
        )
        hovered: CinematicMarker | None = self._cinematic_hover
        selected: tuple[int, int | None] | None = (
            (cinematics.get("slot"), cinematics.session.record("cinematic.row")) if is_modern else None
        )
        best: dict[int, tuple[float, CinematicMarker]] = {}
        for marker, (x, y) in zip(markers, screen):
            radius_px: float = TRACK_PICK_PIXELS
            if is_modern:
                is_selected: bool = marker.kind == "key" and (marker.slot, marker.row) == selected
                is_active: bool = marker == hovered or (hovered is None and is_selected)
                radius_px = MODERN_STYLE.active_radius_px if is_active else MODERN_STYLE.handle_radius_px
            distance: float = math.hypot(x - pos.x(), y - pos.y())
            if not math.isfinite(distance) or distance > radius_px:
                continue
            rank: int = CINEMATIC_MARKER_PRIORITY[marker.kind]
            if rank not in best or distance < best[rank][0]:
                best[rank] = (distance, marker)
        return best[min(best)][1] if best else None

    def _cinematic_press(self, event, operation):
        cinematics, events = self.controllers.cinematics, self.controllers.events
        pos = event.position()
        if operation == "cinematics.link":
            picker = getattr(self.surface, "pick_object_at", None)
            hit = picker(pos) if callable(picker) else None
            if hit is not None:
                cinematics.link_object(hit)
            return True
        marker = self._pick_cinematic_marker(pos)
        if events.selection_active and marker is None:
            picker = getattr(self.surface, "pick_object_at", None)
            hit: int | None = picker(pos) if callable(picker) else None
            events.select_object(hit, additive=bool(event.modifiers() & Qt.ShiftModifier))
            return True
        if marker is None:
            if cinematics.document is not None and not cinematics.has_path():
                ground = self.surface.pick_ground(pos)
                if ground is not None:
                    cinematics.seed_at(*ground)
            return True
        self._cinematic_base = cinematics.overlay_state()
        if marker.kind == "event":
            started = events.begin_destination_drag(marker.row)
            action = "event_drag"
        else:
            started = cinematics.begin_marker_drag(marker)
            action = "marker_drag"
        if started:
            self._cinematic_action = action
            self._cinematic_last = pos
            self._cinematic_base = cinematics.overlay_state()   # the press may have selected a key
            self._capture()
            self._push_cinematic(marker.position)
        else:
            self._cinematic_base = None
        return True

    def _world_per_pixel(self, position):
        """World units of z per screen pixel at the marker's depth."""
        x, y, z = position
        screen = self.surface.project(np.array([(x, y, z), (x, y, z + 1.)], dtype=float))
        delta = float(screen[0][1] - screen[1][1])
        return 1. / delta if math.isfinite(delta) and abs(delta) > 1e-9 else 1.

    def _cinematic_move(self, event):
        pos, action = event.position(), self._cinematic_action
        cinematics, events = self.controllers.cinematics, self.controllers.events
        if action == "marker_drag":
            drag = cinematics.drag
            if drag is None:
                return
            if event.modifiers() & Qt.ShiftModifier or self._shift:
                dz = (self._cinematic_last.y() - pos.y()) * self._world_per_pixel(drag.position)
                cinematics.drag_marker_to(drag.position[0], drag.position[1], None, dz=dz)
            else:
                ground = self.surface.pick_ground(pos)
                if ground is not None:
                    cinematics.drag_marker_to(*ground)
            self._push_cinematic(cinematics.drag.position)
        elif action == "event_drag":
            drag = events.destination_drag
            if drag is None:
                return
            ground = self.surface.pick_ground(pos)
            if ground is not None:
                events.drag_destination_to(*ground)
            self._push_cinematic(events.destination_drag.position)
        self._cinematic_last = pos

    def _cinematic_release(self, event):
        action, self._cinematic_action = self._cinematic_action, None
        cinematics, events = self.controllers.cinematics, self.controllers.events
        self._release_capture()
        if action == "marker_drag":
            cinematics.end_marker_drag()
        elif action == "event_drag":
            events.end_destination_drag()
        # A write refreshes every view through the window; a no-op leaves the
        # base state, so clear the drag marker here either way.
        self._cinematic_base = None
        self._push_cinematic(None)

    def cancel_cinematic_gestures(self):
        """Cancel a marker or destination drag without writing (§2.4)."""
        if self.controllers is None:
            return
        self.controllers.cinematics.cancel_marker_drag()
        self.controllers.events.cancel_destination_drag()
        if self._cinematic_action is not None:
            self._button = self._start = self._last = None
            self._cinematic_action = None
            self._shift = False   # a frame-change or save cancel must not leave Shift latched (§3.1)
            self._release_capture()
            self._cinematic_base = None
            self._push_cinematic(None)

    def _object_tools(self):
        return self.effective_tool in ("Select", "Place") and callable(getattr(self.surface, "pick_object_at", None))

    # The Objects Spline mode (W3, Phase 7 verification criteria). The controller owns the
    # pending spline and its preview; the router feeds it world points (past
    # the map edge too: the positions there are dropped) and runs the drag.
    def _spline_mode(self):
        return self._object_tools() and self.controllers.objects.get("mode") == "Spline"

    def _spline_overlay(self):
        objects = self.controllers.objects
        return objects.spline.overlay() if objects.get("mode") == "Spline" else None

    def _push_spline(self) -> None:
        """Redraw when the preview or the shared active handle changes.

        A point drag redraws on its own moves.
        """
        if self.controllers is None or not self._object_tools() or self._object_action == "spline_drag":
            return
        if self.surface.overlay_style == "modern" and self._spline_mode():
            # The pointer did not move. Keep its cached picks and replace only the spline overlay.
            overlays: ObjectOverlays = getattr(self, "_pushed_objects", ObjectOverlays())
            self._set_objects(replace(overlays, spline=self._spline_overlay()))
            self.refresh_cursor()
            return
        # The other view of a drag only redraws the spline: no object pick per move.
        if self._pointer is not None and self.controllers.objects.spline.dragging is None:
            self._object_hover(self._pointer)
        else:
            self._set_objects(ObjectOverlays(spline=self._spline_overlay(), field=self._field_overlay()))

    def _update_spline_hover(self, pos: QPointF) -> None:
        from ..controllers.spline_tool import HANDLE_PIXELS
        spline: SplineTool = self.controllers.objects.spline
        spline.hover = None
        if not spline.points:
            return
        is_modern_camera: bool = isinstance(self.surface, CameraSurface) and self.surface.overlay_style == "modern"
        if is_modern_camera:
            pending: SplineOverlay | None = spline.overlay()
            assert pending is not None, "A pending spline has no handle positions"
            geometry: HeightfieldGeometry = self.surface._heightfield_geometry()
            heights: np.ndarray | None = geometry.heights if geometry.valid else None
            points: np.ndarray = np.asarray(spline_handle_points(pending, heights, terrain_surface.of(self.surface)))
        else:
            points = np.asarray([(x, y, self.surface.ground_height_at(x, y)) for x, y in spline.points])
        best: tuple[float, int] | None = None
        for index, (x, y) in enumerate(self.surface.project(points)):
            distance: float = math.hypot(x - pos.x(), y - pos.y())
            is_nearest: bool = best is None or distance < best[0]
            if distance <= HANDLE_PIXELS and is_nearest:
                best = (distance, index)
        spline.hover = None if best is None else best[1]

    def _placed_spline_at(self, pos: QPointF) -> int | None:
        from ..bounds_edit import edge_distance
        from ..controllers.spline_tool import HANDLE_PIXELS

        spline: SplineTool = self.controllers.objects.spline
        if spline.pending():
            return None
        nearest: int | None = None
        nearest_distance: float = HANDLE_PIXELS
        heights: np.ndarray | None = None
        if isinstance(self.surface, CameraSurface):
            geometry: HeightfieldGeometry = self.surface._heightfield_geometry()
            if geometry.valid:
                heights = geometry.heights
        for placed in spline.get_placed_overlays():
            xy: np.ndarray = np.asarray(placed.curve, dtype=float)
            if heights is None:
                world_points: np.ndarray = np.c_[xy, np.full(len(xy), placed.lift)]
            else:
                world_points = terrain_surface.of(self.surface).polyline(heights, xy, placed.lift)
            projected: np.ndarray = self.surface.project(world_points)
            distance: float = edge_distance(projected, (pos.x(), pos.y()))
            if distance < nearest_distance:
                nearest, nearest_distance = placed.group_id, distance
        return nearest

    def _spline_press(self, event: QMouseEvent, operation: str) -> None:
        objects: ObjectsController = self.controllers.objects
        if operation == "objects.spline_drag":
            if objects.spline.begin_drag(objects.spline.hover):
                self._object_action = "spline_drag"
        elif operation == "objects.spline_remove":
            if objects.spline.remove_point(objects.spline.hover):
                objects._spline_status()
        elif operation == "objects.spline_point":
            group_id: int | None = self._placed_spline_at(event.position())
            if group_id is not None:
                objects.spline_edit(group_id)
                return
            world: tuple[float, float] | None = self._gesture_xy(event.position())
            if world is None:
                objects.report("warning", "Point at the terrain")
                return
            added: bool = objects.spline_add_point(*world)
            is_modern: bool = self.surface.overlay_style == "modern"
            if added and is_modern:
                self.refresh_cursor()

    # The Density fill's Ring and Polygon shapes (M9 Decision 6), as the
    # Spline mode: the density tool owns the pending field and its preview;
    # the router feeds it world points (past the map edge too) and runs the
    # handle drag.
    def _field_mode(self):
        return self._object_tools() and self.controllers.objects.density.field_shape_name() is not None

    def _field_overlay(self) -> FieldOverlay | None:
        if not self._object_tools():
            return None
        density: DensityTool = self.controllers.objects.density
        field: FieldOverlay | None = density.field_overlay()
        if field is None or self.surface.overlay_style != "modern":
            return field
        active: int | None = (
            density.field_dragging if density.field_dragging is not None else density.field_hover
        )
        return replace(field, active_index=active)

    def _update_field_hover(self, pos: QPointF) -> int | None:
        from ..controllers.density_tool import FIELD_HANDLE_PIXELS
        density: DensityTool = self.controllers.objects.density
        best: tuple[float, int] | None = None
        handles: tuple[tuple[float, float], ...] = density.field_hit_points()
        is_modern: bool = self.surface.overlay_style == "modern"
        normal_radius_px: float = MODERN_STYLE.handle_radius_px if is_modern else FIELD_HANDLE_PIXELS
        active: int | None = density.field_hover if is_modern else None
        if handles:
            projected: np.ndarray = self._project_field_handles(handles, is_modern)
            for index, (screen_x, screen_y) in enumerate(projected):
                distance: float = math.hypot(screen_x - pos.x(), screen_y - pos.y())
                # The active disc remains pickable at its drawn radius as the pointer leaves it.
                radius_px: float = MODERN_STYLE.active_radius_px if index == active else normal_radius_px
                is_nearest: bool = best is None or distance < best[0]
                if distance <= radius_px and is_nearest:
                    best = (distance, index)
        density.field_hover = None if best is None else best[1]
        return density.field_hover

    def _project_field_handles(self, handles: tuple[PointXY, ...], is_modern: bool) -> np.ndarray:
        from .map_view import MapView

        surface: ViewportSurface = self.surface
        if is_modern and isinstance(surface, MapView):
            return surface.project(np.asarray([(x, y, 0.0) for x, y in handles]), fractional=True)
        if not is_modern or not isinstance(surface, CameraSurface):
            points: np.ndarray = np.asarray([(x, y, surface.ground_height_at(x, y)) for x, y in handles])
            return surface.project(points)
        geometry: HeightfieldGeometry = surface._heightfield_geometry()
        heights: np.ndarray | None = geometry.heights if geometry.valid else None
        world: tuple[PointWorld, ...] = ground_guide_points(handles, heights, terrain_surface.of(surface))
        return self._project_visible_handles(world)

    def _project_visible_handles(self, points: tuple[PointWorld, ...]) -> np.ndarray:
        from .map_view import MapView

        surface: ViewportSurface = self.surface
        if isinstance(surface, MapView):
            return surface.project(points, fractional=True)
        if not isinstance(surface, CameraSurface):
            return surface.project(points)
        width_px, height_px = surface.view_size()
        _world, view, projection = surface.effective_camera.matrices(width_px, height_px)
        projected: ProjectedPoints = project_points(np.asarray(points), view, projection, width_px, height_px)
        projected.pixels[~projected.is_within_clip_depth] = np.nan
        return projected.pixels

    def _field_press(self, event: QMouseEvent, operation: str) -> None:
        from ..controllers.density_tool import OPPOSITE_RECTANGLE_CORNER

        objects: ObjectsController = self.controllers.objects
        density: DensityTool = objects.density
        if operation == "objects.field_drag":
            if objects.field_begin_drag(density.field_hover):
                self._object_action = "field_drag"
        elif operation == "objects.field_remove":
            objects.field_remove(density.field_hover)
        elif operation == "objects.field_point":
            world: WorldPoint | None = self._gesture_xy(event.position())
            if world is None:
                objects.report("warning", "Point at the terrain")
                return
            is_rectangle: bool = density.field_shape_name() == "Rectangle"
            if objects.field_add_point(*world) and is_rectangle:
                objects.field_begin_drag(OPPOSITE_RECTANGLE_CORNER)
                self._object_action = "field_drag"

    def _move_field_handle_on_release(self, position: QPointF) -> None:
        # A click without motion must keep a polygon's midpoint as a handle.
        if position == self._last:
            return
        field_point: WorldPoint | None = self._gesture_xy(position)
        if field_point is None:
            return
        self.controllers.objects.field_drag_to(*field_point)

    def _capture(self):
        target = getattr(self.surface, "mouse_capture_target", self.surface)
        if not self._captured and hasattr(target, "grabMouse"):
            self._capture_target = target
            target.grabMouse()
            self._captured = True

    def _clear_objects(self):
        self.scatter_timer.stop()
        if self._captured:
            self._captured = False
            target, self._capture_target = self._capture_target, None
            target.releaseMouse()
        if self._object_action is not None:
            self._button = self._start = self._last = None
        self._object_action = None
        self._lasso = []
        self._object_hit = self._ground_start = self._ground_last = None
        self._drag_objects = ()
        self._drag_running = {}
        self._drag_geometry = None
        self._drag_states = {}
        self._drag_snapped = False
        preview = getattr(self.surface, "set_object_drag_preview", None)
        if callable(preview): preview({})
        if callable(getattr(self.surface, "set_object_overlays", None)):
            spline = self._spline_overlay() if self._object_tools() else None
            field = self._field_overlay()
            self._set_objects(ObjectOverlays(scatter_ghosts=self.controllers.objects.scatter_ghosts if field
                                             else (), spline=spline, field=field))

    def _rect(self, pos):
        width, height = self.surface.view_size()
        x0, y0 = self._start.x(), self._start.y()
        x1, y1 = pos.x(), pos.y()
        return tuple(round(v) for v in (max(0, min(width, min(x0, x1))),
            max(0, min(height, min(y0, y1))), max(0, min(width, max(x0, x1))),
            max(0, min(height, max(y0, y1)))))

    def _pixel(self, pos):
        """``pos`` in integer view pixels, clamped to the view."""
        width, height = self.surface.view_size()
        return (round(max(0, min(width, pos.x()))), round(max(0, min(height, pos.y()))))

    def _add_lasso_point(self, pos):
        point = self._pixel(pos)
        last = self._lasso[-1] if self._lasso else None
        if last is not None and (point[0] - last[0]) ** 2 + (point[1] - last[1]) ** 2 < LASSO_STEP ** 2:
            return
        self._lasso.append(point)
        if len(self._lasso) > LASSO_POINTS:
            self._lasso = self._lasso[::2]

    def _enclosed(self, inside):
        """The visible objects, and the companies of drawn members (G19),
        whose projected position passes ``inside(x, y) -> bool array``;
        non-finite projections are never inside."""
        c = self.controllers.objects
        doc = c.session.map_document
        objects = tuple(o for o in doc.objects if c.pickable(o.objectid)) if doc else ()
        # G19: a company member inside brings its company (once, when the
        # company is visible); only the D3D surface has members.
        anchors = getattr(self.surface, "member_anchors", None)
        members = tuple(anchors()) if callable(anchors) and doc else ()
        positions = [o.position for o in objects] + [position for _, position in members]
        xy = np.asarray(self.surface.project(np.array(positions, dtype=float).reshape(-1, 3)),
                        dtype=float).reshape(-1, 2)
        finite = np.isfinite(xy).all(axis=1)
        hits = np.zeros(len(xy), dtype=bool)
        if finite.any():
            hits[finite] = inside(xy[finite, 0], xy[finite, 1])
        ids = [o.objectid for o, hit in zip(objects, hits) if hit]
        for (company, _), hit in zip(members, hits[len(objects):]):
            if hit and company not in ids and c.pickable(company):
                ids.append(company)
        return ids

    def _object_ground(self, pos):
        picker = (getattr(self.surface, "pick_ground_for_drag", self.surface.pick_ground)
                  if self._object_action == "drag" else self.surface.pick_ground)
        return picker(pos)

    def _object_hover(self, pos, mods=Qt.NoModifier, point=_UNPICKED):
        """``point`` is the ground under ``pos`` when the caller has picked it."""
        c = self.controllers.objects
        mode = c.get("mode")
        hit = self.surface.pick_object_at(pos)
        if hit is not None and not c.pickable(hit):
            hit = None              # hidden or locked: the router defends every surface
        self._hover_hit = hit
        c.set_hovered(hit)
        if point is _UNPICKED:
            point = self._object_ground(pos)
        self._pointer = pos
        self._ground_last = point
        self._shift = bool(mods & Qt.ShiftModifier)
        ghosting = mode == "Place" or (mode == "Select" and self._shift and not getattr(self.surface, "is_2d", False))
        # Placement keeps its last valid endpoint on an outside release.
        state = (c.placement if point is None and c.placement.pressed is not None
                 else c.ghost_at(point if ghosting else None))
        if point is not None:
            if self._object_action in ("place", "place_line"):
                c.drag_place(point)
            elif self._object_action == "scatter":
                c.move_scatter(point)
            if mode == "Ruler":
                c.ruler_hover(point)
                if c.ruler_text(): c.report("info", c.ruler_text())
        ghost, line, images = self._placement_overlay(state)
        prefab = ()
        prefabs = self.controllers.prefabs
        if mode == "Place" and prefabs.armed():
            # The armed prefab replaces the single-type ghost, line and images (X5).
            ghosts, mirrored = prefabs.ghost(point)
            prefab, ghost, line, images = ghosts + mirrored, None, (), ()
        rectangle = self._rect(pos) if self._object_action == "marquee" else None
        lasso = tuple(self._lasso) if self._object_action == "lasso" else ()
        ruler = (c.ruler.start, c.ruler.end) if c.ruler.start is not None else None
        field = c.density.field_shape_name() is not None
        # The brush ring is the Brush shape's cursor; Ring and Polygon draw their outline instead.
        ring = (point, c.get("scatter_radius")) if mode == "Scatter" and point is not None and not field else None
        self._set_objects(ObjectOverlays(ghost, line, rectangle, ruler, ring, c.scatter_ghosts,
                                         self._spline_overlay(), images, lasso, prefab,
                                         field=self._field_overlay()))
        handle = ((mode == "Spline" and (self._object_action == "spline_drag" or c.spline.hover is not None))
                  or (field and (self._object_action == "field_drag" or c.density.field_hover is not None)))
        shape = (Qt.CrossCursor if c.face_pending and mode == "Select" else
                 Qt.ClosedHandCursor if self._object_action == "drag" else Qt.SizeAllCursor
            if handle
            else Qt.CrossCursor
            if mode in ("Place", "Scatter", "Ruler", "Spline") or ghosting else eyedropper_cursor(empty=hit is None)
            if mode == "Eyedropper" else Qt.PointingHandCursor if hit is not None else Qt.ArrowCursor)
        edge = self.controllers.bounds.hover_edge if self._object_action is None and self._bounds_mode() else None
        if edge is not None:     # a playable-bounds edge under the cursor (X6)
            shape = Qt.SizeHorCursor if edge in ("left", "right") else Qt.SizeVerCursor
        self.surface.set_cursor_shape(shape)
        return hit, point

    def _object_press(self, event, operation):
        c = self.controllers.objects
        hit, point = self._object_hover(event.position(), event.modifiers())
        if c.face_pending and c.get("mode") == "Select":
            # Face a point (X3) takes the press before any pick; a press off
            # the ground leaves it armed.
            if point is not None:
                c.face_at(point)
                self._finish()
            return
        if c.get("mode") == "Place" and self.controllers.prefabs.armed():
            # One press places the armed prefab (X5); it stays armed.
            if point is not None:
                self.controllers.prefabs.place_at(point)
                self._object_hover(event.position(), event.modifiers())
            self._finish()
            return
        self._object_hit, self._ground_start = hit, point
        self._additive = bool(event.modifiers() & Qt.ControlModifier)
        self._selection_mode = ("toggle" if self._additive else "add" if getattr(self.surface, "is_2d", False)
            and event.modifiers() & Qt.ShiftModifier else "primary")
        mode = c.get("mode")
        if getattr(self.surface, "is_2d", False):
            if mode == "Select":
                operation = "objects.pick"
                if hit is not None and self._selection_mode == "primary":
                    c.pick((hit,), mode="primary")
            elif mode == "Place" and self._additive: operation = "objects.place_line"
        if operation in ("objects.place", "objects.place_line"):
            line = operation.endswith("line")
            if point is not None and c.begin_place(point, line=line):
                if line: c.placement_geometry(point[0]/20, point[1]/20, point[0]/20, point[1]/20, True)
                self._object_action = "place_line" if line else "place"
        elif operation in ("objects.scatter", "objects.scatter_erase"):
            # The Rate fill ticks on the timer; the Density fill stamps as the
            # pointer moves (and Ctrl erases in it, W5).
            if point is not None and c.begin_scatter(point, erase=operation == "objects.scatter_erase"):
                self._object_action = "scatter"
                if c.scatter is not None:
                    self.scatter_timer.start()
        elif operation.startswith("objects.spline_"):
            self._spline_press(event, operation)
        elif operation.startswith("objects.field_"):
            self._field_press(event, operation)
        elif not operation and c.density.field_shape_name() is not None and event.modifiers() & Qt.ControlModifier:
            from ..controllers.density_tool import BRUSH_ERASE
            c.report("warning", BRUSH_ERASE)       # Ctrl+LMB away from a handle (M9)
        elif operation == "objects.eyedropper": self._object_action = "eyedropper"
        elif operation == "objects.ruler": self._object_action = "ruler"
        elif operation == "objects.pick":
            self._object_action = "pending"
            if hit is not None:
                # Edge markers extend beyond valid ground. Only object picking
                # accepts an outside press; Place clicks still require real ground.
                point = getattr(self.surface, "pick_ground_for_drag", self.surface.pick_ground)(event.position())
                self._ground_start = point
            if hit in c.selected_ids() and point is not None and not self._additive:
                c.begin_drag(point[0]/20, point[1]/20)
                doc = c.session.map_document
                self._drag_objects = tuple(doc.object(oid) for oid in c.selected_ids())
                self._drag_running = {o.objectid: o.position for o in self._drag_objects}
                # Cache once on press; motion must never ask the kernel for
                # bounds, heights or object footprints.
                space_bounds = _space_ground_bounds(doc)
                bounds = (doc.playable_bounds() if doc.kind == "land" else
                          (space_bounds[:2], space_bounds[2:]) if space_bounds is not None else None)
                # The occupied cells only matter to Cell Snap: read once,
                # at the first snapped frame (_preview_object_drag). The
                # dragged types' footprint states are read here, raw, to warm
                # the host's cache; that frame consults the current ones
                # through MapDocument.known_footprint.
                self._drag_states = {o.type_crc: doc.footprint_state(o.type_crc)
                                     for o in self._drag_objects}
                self._drag_geometry = dict(kind=doc.kind,
                    land_extent=((doc.width-1)*20., (doc.height-1)*20.),
                    passability=doc.passability, blocked=None,
                    bounds=bounds, clamp_space=getattr(self.surface, "is_2d", False),
                    footprints={}, consulted=None)
        if self._object_action:
            self._capture()
            self._object_hover(event.position(), event.modifiers())

    def _scatter_tick(self):
        self.controllers.objects.tick_scatter(monotonic())
        if self.controllers.objects.scatter is None:
            self._clear_objects()
        elif self._pointer is not None:
            self._object_hover(self._pointer)

    def double_click(self, event):
        if self._focused() and self._shape_tools() and event.button() == Qt.LeftButton:
            entry = self._lookup(event, "double-click", button=Qt.LeftButton)
            if entry and entry.operation_id == "shape.commit" and self._shape_action is None:
                self.controllers.shape.apply()
            event.accept()
            return
        if self._focused() and self._object_tools() and event.button() == Qt.LeftButton:
            entry = self._lookup(event, "double-click", button=Qt.LeftButton)
            if entry and entry.operation_id == "objects.select_type":
                hit = self.surface.pick_object_at(event.position())
                if hit is not None and self.controllers.objects.pickable(hit):
                    self.controllers.objects.select_type_of(hit)
                self._clear_objects()
                event.accept()

    def _lookup(self, event, trigger="pointer", button=None, key=None):
        mods = event.modifiers()
        self._ctrl = bool(mods & Qt.ControlModifier)
        modifiers = frozenset(name for name, mask in (("Ctrl", Qt.ControlModifier),
            ("Shift", Qt.ShiftModifier), ("Alt", Qt.AltModifier)) if mods & mask)
        buttons = frozenset(({Qt.LeftButton: "LMB", Qt.MiddleButton: "MMB", Qt.RightButton: "RMB"}[button],)) if button else frozenset()
        tool: str = self.effective_tool
        if tool == "Set height" and self.controllers.height.get("original_style") == LEVELING_STYLE:
            tool = "Raise"  # Original leveling shares Additive's Ctrl and Shift gestures.
        return self.controllers.registry.lookup_gesture(tool=tool, trigger=trigger,
            buttons=buttons, key=key, modifiers=modifiers, scope="viewport",
            mode=self.controllers.objects.get("mode") if self.effective_tool in ("Select", "Place")
            else (self.controllers.zones.get("zone_mode") or "") if self.effective_tool == "AI Zones" else None)

    def _camera_allowed(self):
        if isinstance(self.surface.effective_camera, LookThroughCamera):
            self.controllers.camera.report("warning", "Leave cinematic look-through to move the camera")
            return False
        return True

    def _focused(self):
        # QObject test surfaces have no widget focus; widgets must own it.
        has_focus = getattr(self.surface, "hasFocus", None)
        return has_focus is None or has_focus()

    def _tactical(self):
        """The tactical preview while it is shown (Decision 9): the camera
        input steers it instead of the free camera; None otherwise."""
        tactical = getattr(self.controllers, "tactical", None) if self.controllers is not None else None
        return tactical if tactical is not None and tactical.active() else None

    def _camera(self, pose):
        self.surface.camera = pose
        self.surface.request_frame()

    def try_stroke_line(self, event: QMouseEvent, *, operation: str | None = None,
                        point_grid: PointXY | None = None) -> bool:
        if operation is None:
            # The 2D brush path calls here before its normal press handling.
            # The shared 3D press path already resolved the gesture.
            if event.button() != Qt.LeftButton or not event.modifiers() & Qt.ShiftModifier:
                return False
            entry: GestureEntry | None = self._lookup(event, button=event.button())
            operation = entry.operation_id if entry else ""
        if operation != "terrain.line":
            return False
        point: PointXY | None = point_grid if point_grid is not None else self.surface.pick_terrain(event.position())
        if point is not None:
            mode: str = "invert" if event.modifiers() & Qt.ControlModifier else "primary"
            self.controllers.strokes.line_to(*point, mode=mode)
            self.surface.set_hover(point)
        self.update_stroke_line(point, event.modifiers())
        event.accept()
        return True

    def press(self, event):
        if not self._focused():
            event.ignore()
            return
        if self._button is not None:
            if self._object_action is not None:
                self.controllers.objects.cancel_transients()
            if self._feature_action is not None:
                self.cancel_feature_gestures()
            if self._cinematic_action is not None:
                self.cancel_cinematic_gestures()
            if self._shape_action is not None:
                self.cancel_shape_gestures()
            if self._path_action is not None:
                self.cancel_path_gestures()
            if self._bounds_action is not None:
                self.cancel_bounds_gestures()
            self._finish()
        button = event.button()
        if button not in (Qt.LeftButton, Qt.MiddleButton, Qt.RightButton):
            return
        self._button = button
        self._start = self._last = event.position()
        if button == Qt.LeftButton and self._shape_tools():
            self._shape_hover(event.position())     # shape.handle is available over an end
        if button == Qt.LeftButton and self._path_tools():
            self._path_hover(event.position())      # path.handle / path.remove over a point
        if button == Qt.LeftButton and self._spline_mode():
            self._update_spline_hover(event.position())    # objects.spline_drag / _remove over a point
        if button == Qt.LeftButton and self._field_mode():
            self._update_field_hover(event.position())
        if button == Qt.LeftButton and self._bounds_mode():
            self._bounds_hover(event.position())    # bounds.edge over an edge (X6)
        entry = self._lookup(event, button=button)
        operation = entry.operation_id if entry else ""
        self._camera_operation = operation
        if operation == "terrain.pick":
            self._terrain_pick(event.position())      # Alt+click (P8-D10 a): never a stroke or a corner
            event.accept()
            return
        if button == Qt.LeftButton and operation == "bounds.edge":
            self._bounds_press(event)
            event.accept()
            return
        if button == Qt.LeftButton and self._shape_tools():
            self._shape_press(event, operation)
            event.accept()
            return
        if button == Qt.LeftButton and self._path_tools():
            self._path_press(event, operation)
            event.accept()
            return
        if button == Qt.LeftButton and self._measure_tools():
            world = self._gesture_xy(event.position())
            if operation == "measure.point":
                if world is None:
                    self.controllers.measure.report("warning", "Point at the terrain")
                else:
                    self.controllers.measure.add_point(*world)
            event.accept()
            return
        if button == Qt.LeftButton and self._object_tools():
            self._object_press(event, operation)
            event.accept()
            return
        if self._feature_tools() and operation.startswith(("decals.", "tracks.", "zones.")):
            if self._feature_press(event, operation):
                event.accept()
                return
        if self._cinematic_tools() and operation.startswith("cinematics."):
            if self._cinematic_press(event, operation):
                event.accept()
                return
        if operation.startswith("camera."):
            self.surface.set_hover(None)
        if self.try_stroke_line(event, operation=operation):
            return
        if operation.startswith(("height.", "terrain.", "passability.")):
            point = self.surface.pick_terrain(event.position())
            if point is not None:
                mode = "invert" if operation == "height.invert" else "smooth" if operation in (
                    "height.smooth", "passability.paint_middle") else "primary"
                self._stroke = True
                self.surface.set_hover(point)
                self.surface.stroke_started.emit(*point, mode)
                if operation.startswith("height."):
                    self._hold_time = monotonic()
                    self.hold_timer.start()
        self.refresh_cursor(operation == "camera.pan")
        event.accept()

    def _preview_object_drag(self, keep_z):
        from ..placement_tools import resolve_move_positions
        dx, dy = np.subtract(self._ground_last[:2], self._ground_start[:2])
        # XY remains relative to the press; Z follows each previous move, as
        # it did when every mouse move committed through the kernel.
        if dx != 0 or dy != 0:
            cell_snap = self.controllers.objects.get("cell_snap")
            geometry = self._drag_geometry
            if geometry["blocked"] is None:
                if cell_snap:
                    doc = self.controllers.objects.session.map_document
                    try:
                        # Every footprint the resolution consults (the map's
                        # types), kept for the drop's staging check.
                        consulted = ({crc: doc.known_footprint(crc) for crc in
                                      {o.type_crc for o in doc.objects if o.type_crc is not None}}
                                     if doc.kind == "land" else {})
                        geometry["blocked"] = doc.obstacle_cells(
                            exclude=tuple(o.objectid for o in self._drag_objects))
                        geometry["footprints"] = {crc: doc.known_footprint(crc) for crc in self._drag_states}
                        geometry["consulted"] = consulted
                    except kernel.WriteRefusal as exc:
                        # An unknown footprint: the drag previews unsnapped and
                        # the drop refuses (MapDocument.move_objects).
                        geometry["refused"] = True
                        geometry["blocked"] = frozenset()
                        self.controllers.objects.report("error", f"Cell Snap unavailable: {kernel.error_message(exc)}")
                else:
                    geometry = dict(geometry, blocked=frozenset())
            refused = geometry.get("refused", False)
            self._drag_snapped = cell_snap and not refused
            self._drag_running = resolve_move_positions(
                {o.objectid: o for o in self._drag_objects},
                {o.objectid: (o.position[0]+dx, o.position[1]+dy,
                              self._drag_running[o.objectid][2])
                 for o in self._drag_objects},
                height_at=self.surface.ground_height_at, keep_z=keep_z,
                cell_snap=self._drag_snapped,
                **{k: v for k, v in geometry.items() if k not in ("refused", "consulted")})
        # Returning to the press remains a cancelled move, including its
        # visual preview. Keep running Z for any later move in this gesture.
        positions = (self._drag_running if dx != 0 or dy != 0
                     else {o.objectid: o.position for o in self._drag_objects})
        preview = getattr(self.surface, "set_object_drag_preview", None)
        if callable(preview):
            preview(positions)
        geometry = self._drag_geometry
        refused = geometry is not None and geometry.get("refused", False)
        snapped = (dx != 0 or dy != 0) and self._drag_snapped
        self.controllers.objects.preview_drag(
            self._ground_last[0]/20, self._ground_last[1]/20, keep_z,
            resolved=None if refused else positions,
            consulted=geometry.get("consulted") if snapped and geometry is not None else None)

    def _footprints_updated(self):
        """The host delivered footprints (success or failure): a drag's
        snapped geometry is read again at its next frame (a review round
        11); the drop's staging reads the current footprints regardless."""
        geometry = self._drag_geometry
        if geometry is not None:
            geometry.pop("refused", None)
            geometry.update(blocked=None, footprints={}, consulted=None)

    def move(self, event):
        if self._bounds_action is not None:
            self._emit_cursor(self._bounds_move(event))
            self._last = event.position()
            event.accept()
            return
        if self._object_tools() and (self._button in (None, Qt.LeftButton)) and not self._keys:
            if self._button is None and self._bounds_mode():
                self._bounds_hover(event.position())
                self.refresh_cursor()
            if self._object_action == "pending" and (event.position()-self._start).manhattanLength() > 4:
                c = self.controllers.objects
                if self._object_hit in c.selected_ids() and not self._additive and self._ground_start is not None:
                    self._object_action = "drag"
                elif self._object_hit is None:
                    # The Select shape at this moment decides; later changes leave the gesture.
                    if c.get("select_shape") == "Lasso":
                        self._object_action = "lasso"
                        self._lasso = [self._pixel(self._start)]
                    else:
                        self._object_action = "marquee"
            if self._object_action == "lasso":
                self._add_lasso_point(event.position())
            if self._object_action == "spline_drag":
                world = self._gesture_xy(event.position())
                if world is not None:
                    self.controllers.objects.spline.drag_to(*world)
            elif self._object_action is None and self._spline_mode():
                objects: ObjectsController = self.controllers.objects
                previous_hover: int | None = objects.spline.hover
                self._update_spline_hover(event.position())
                if objects.spline.hover != previous_hover:
                    objects.spline_changed.emit()
            if self._object_action == "field_drag":
                world = self._gesture_xy(event.position())
                if world is not None:
                    self.controllers.objects.field_drag_to(*world)
            elif self._object_action is None and self._field_mode():
                self._update_field_hover(event.position())
            # The readout first (W2), so a mode's own message (the Ruler) follows it, as in 2D.
            point = self._object_ground(event.position())
            self._emit_cursor(point)
            self._object_hover(event.position(), event.modifiers(), point)
            if self._object_action == "drag" and self._ground_last is not None:
                self._preview_object_drag(bool(event.modifiers() & Qt.AltModifier))
            self._last = event.position()
            event.accept()
            return
        is_map: bool = getattr(self.surface, "is_2d", False)
        is_feature_pointer: bool = self._feature_action is not None or self._button is None or is_map
        if self._feature_tools() and is_feature_pointer and not self._keys:
            world = self._feature_move(event)
            if self._feature_action is not None or is_map:
                self._emit_cursor(world)
                self._last = event.position()
                event.accept()
                return
        if self._cinematic_action is not None:
            self._cinematic_move(event)
            self._emit_cursor(self._ground_xy(event.position()))
            self._last = event.position()
            event.accept()
            return
        if self._cinematics_active_pointer():
            self._pointer = event.position()
            self._set_cinematic_hover(self._pick_cinematic_marker(self._pointer))
            if getattr(self.surface, "is_2d", False):
                event.accept()
                return
        if self._shape_tools() and self._button in (None, Qt.LeftButton) and not self._keys:
            self._emit_cursor(self._shape_move(event))
            self._last = event.position()
            event.accept()
            return
        if self._path_tools() and self._button in (None, Qt.LeftButton) and not self._keys:
            self._emit_cursor(self._path_move(event))
            self._last = event.position()
            event.accept()
            return
        if self._measure_tools() and self._button in (None, Qt.LeftButton) and not self._keys:
            self._pointer = event.position()
            self._emit_cursor(self._ground_xy(event.position()))
            self._last = event.position()
            event.accept()
            return
        entry = self._lookup(event, button=self._button) if self._button is not None else None
        operation = entry.operation_id if entry else ""
        self._camera_operation = operation
        navigating = not self._stroke and (operation.startswith("camera.") or bool(self._keys))
        point = (self.surface.pick_terrain(event.position())
                 if self.effective_tool is not None and not navigating else None)
        self.surface.set_hover(point)
        if self.effective_tool in LINE_TOOLS:
            self.update_stroke_line(point, event.modifiers())
        if point is not None:
            self.surface.cursor_moved.emit(*point)
        self.controllers.strokes.set_modifier(bool(event.modifiers() & Qt.ControlModifier))
        if self._stroke:
            if point is not None:
                self.surface.stroke_moved.emit(*point)
        elif self._button is not None and self._last is not None:
            delta = event.position()-self._last
            if operation.startswith("camera.") and self._camera_allowed():
                tactical, width = self._tactical(), self.surface.view_size()[0]
                if tactical is not None:          # the preview keeps what the camera lock allows
                    if operation == "camera.pan":
                        tactical.pan(delta.x(), delta.y(), width)
                    else:
                        tactical.orbit(delta.x(), delta.y())
                elif operation == "camera.pan":
                    self._camera(camera_math.pan(self.surface.camera, delta.x(), delta.y(), width))
                else:
                    self._camera(camera_math.orbit(self.surface.camera, delta.x(), delta.y()))
            self.refresh_cursor(operation == "camera.pan")
        self._last = event.position()
        event.accept()

    def _release_modern_spline_drag(self, event: QMouseEvent) -> None:
        objects: ObjectsController = self.controllers.objects
        pos: QPointF = event.position()
        # A final coordinate is needed only when the release arrived without a matching move.
        final_point: tuple[float, float] | None = self._gesture_xy(pos) if pos != self._last else None
        self._pointer = pos
        objects.spline.end_drag(final_point)
        objects._spline_status()
        self._clear_objects()
        self._finish()
        event.accept()

    def release(self, event: QMouseEvent) -> None:
        if event.button() != self._button:
            return
        if self._bounds_action is not None:
            self._bounds_release(event)
            self._finish()
            event.accept()
            return
        if self._object_action == "spline_drag" and self.surface.overlay_style == "modern":
            self._release_modern_spline_drag(event)
            return
        if self._object_action:
            action = self._object_action
            c = self.controllers.objects
            self._object_hover(event.position(), event.modifiers())
            point = self._ground_last
            if action == "pending":
                c.pick((self._object_hit,) if self._object_hit is not None else (),
                    mode=self._selection_mode if self._object_hit is not None else
                        "add" if self._selection_mode in ("add", "toggle") else "replace")
                c.end_drag()
            elif action == "marquee":
                rect = self._rect(event.position())
                inside = self._enclosed(lambda x, y: (rect[0] <= x) & (x <= rect[2]) & (rect[1] <= y) & (y <= rect[3]))
                c.pick(inside, mode="add" if self._additive else "replace")
            elif action == "lasso":
                self._add_lasso_point(event.position())
                points = list(dict.fromkeys(self._lasso))
                outline = list(self._lasso)
                if len(points) < 3 or _collinear(outline):     # fewer than three corners, or a line
                    inside, world = [], None
                else:
                    from ..shaping import inside_polygon
                    inside = self._enclosed(lambda x, y: inside_polygon(outline, x, y))
                    world = [xy for xy in (self._gesture_xy(QPointF(*p)) for p in outline) if xy is not None]
                    world = world if len(set(world)) >= 3 else None
                c.pick(inside, mode="add" if self._additive else "replace")
                c.set_lasso_polygon(world)
            elif action == "drag":
                if point is not None:
                    self._preview_object_drag(bool(event.modifiers() & Qt.AltModifier))
                c.finish_drag()
                c.end_drag()
                doc = c.session.map_document
                if doc is not None and doc.history.stroke is not None: doc.end_stroke()
                c.hub.notify_actions()
            elif action in ("place", "place_line"): c.end_place()
            elif action == "scatter": c.end_scatter()
            elif action == "eyedropper" and self._object_hit is not None:
                c.eyedrop(self._object_hit, keep=bool(event.modifiers() & Qt.ControlModifier))
            elif action == "spline_drag":
                world = self._gesture_xy(event.position())
                if world is not None:
                    c.spline.drag_to(*world)
                c.spline.end_drag()
                c._spline_status()
            elif action == "field_drag":
                self._move_field_handle_on_release(event.position())
                c.field_end_drag()
                if self.surface.overlay_style == "modern":
                    self._update_field_hover(event.position())
            elif action == "ruler" and point is not None:
                c.ruler_click(point)
                c.report("info", c.ruler_text())
            self._clear_objects()
            self._finish()
            if action == "ruler": self._object_hover(event.position(), event.modifiers())
            event.accept()
            return
        if self._feature_action is not None:
            self._feature_release(event)
            self._finish()
            event.accept()
            return
        if self._cinematic_action is not None:
            self._cinematic_release(event)
            self._finish()
            event.accept()
            return
        if self._shape_action is not None:
            self._shape_release(event)
            self._finish()
            event.accept()
            return
        if self._path_action is not None:
            self._path_release(event)
            self._finish()
            event.accept()
            return
        if not self._stroke and self._start is not None and (event.position()-self._start).manhattanLength() <= 4:
            entry = self._lookup(event, button=self._button)
            if entry and entry.operation_id == "objects.pick":
                self.surface.pick_object(event.position(), bool(event.modifiers() & Qt.ControlModifier))
        self._finish()
        event.accept()

    def _finish(self):
        stroke, self._stroke = self._stroke, False
        self.hold_timer.stop()
        self._button = self._start = self._last = None
        if stroke:
            self.surface.stroke_finished.emit()
        self.refresh_cursor()

    def _hold(self):
        now = monotonic()
        elapsed = (now-self._hold_time)*1000
        self._hold_time = now
        self.controllers.strokes.hold(elapsed)

    def _family_controller(self):
        from ..controllers.terrain import alt_family
        family = alt_family(self.effective_tool)
        return self.controllers.by_id(family) if family else None

    def _terrain_pick(self, position):
        controller = self._family_controller()
        if controller is None:
            return
        point = self.surface.pick_terrain(position)
        if point is None:
            controller.report("warning", "Point at the terrain")
            return
        controller.pick(point[0] * 20, point[1] * 20)

    def wheel(self, event):
        if not self._focused():
            event.ignore()
            return
        entry = self._lookup(event, "wheel")
        if entry is not None and entry.operation_id in ("brush.strength_wheel", "brush.size_wheel"):
            # Alt+wheel (P8-D10 b): Qt's Windows plugin delivers it on x;
            # partial deltas accumulate to whole notches; never a zoom.
            from ..controllers.terrain import wheel_notches
            delta = event.angleDelta().y() or event.angleDelta().x()
            notches, self._wheel_rest = wheel_notches(self._wheel_rest, delta)
            controller = self._family_controller()
            if notches and controller is not None:
                controller.wheel_adjust(notches, entry.operation_id == "brush.size_wheel")
            from .menu_alt import end_alt_navigation
            end_alt_navigation()          # the Alt release is the gesture's, not the menu bar's (Q3)
            event.accept()
            return
        notches = event.angleDelta().y()/120
        if entry and notches:
            if entry.operation_id == "objects.cycle_placement":
                self.surface.cycle_placement.emit(1 if notches > 0 else -1)
            elif self._camera_allowed():
                tactical = self._tactical()
                if tactical is not None:
                    tactical.zoom(notches)        # partial deltas are fractions of a notch
                else:
                    self._camera(camera_math.zoom(self.surface.camera, notches))
        event.accept()

    def escape_previews(self, event) -> bool:
        """Esc ends a shown generator preview first (X10, Decision 7): True,
        and the key is consumed, only when a preview was shown (every
        Preview that is on then ends); with Preview on but nothing shown yet
        (a job running, the debounce waiting) every other Esc behaviour runs
        as before, Preview staying on. With no generator preview shown, Esc
        ends a shown tactical preview (M11, Decision 9), restoring the pose."""
        if event.key() != Qt.Key_Escape or self.controllers is None:
            return False
        generators = getattr(self.controllers, "generators", None)
        tactical = getattr(self.controllers, "tactical", None)
        # A generator preview first, then the tactical preview (Decision 9).
        if not ((generators is not None and generators.escape())
                or (tactical is not None and tactical.escape())):
            return False
        event.accept()
        return True

    def _has_modern_track_draft(self) -> bool:
        if self.surface.overlay_style != "modern" or self.effective_tool != "Tracks":
            return False
        return self.controllers is not None and self.controllers.tracks.pending.active

    def _can_cancel_track_draft_on_escape(self) -> bool:
        # The 2D map view clears its own track placement on Esc; only the 3D view must claim the key.
        return not getattr(self.surface, "is_2d", False) and self._has_modern_track_draft()

    def handle_escape(self, event: QKeyEvent) -> bool:
        if self.escape_previews(event):
            return True
        if self.gesture_key(event):
            event.accept()
            return True
        is_object_tool: bool = self._object_tools()
        is_modern: bool = self.surface.overlay_style == "modern"
        if is_object_tool:
            if is_modern:
                self.focus_out()
            else:
                # Legacy Esc keeps the stamp hover, unlike losing viewport focus.
                self.cancel()
                return True
        else:
            if self._cinematic_tools() and self.controllers is not None:
                if self.controllers.cinematics.cancel_capture():
                    return True
            if self._cinematic_action is not None:
                self.cancel_cinematic_gestures()
                return True
        # Switching tools ends the stroke. Let the held button finish it on release.
        if self._stroke:
            # Object tools always consume Esc, as before the shell could leave the tool.
            return is_object_tool
        if self._has_modern_track_draft():
            self.controllers.tracks.clear_pending()
            event.accept()
            return True
        shell: Shell | None = getattr(self.surface.window(), "shell", None) if hasattr(self.surface, "window") else None
        if shell is not None and shell.escape_from_tool():
            event.accept()
            return True
        return is_object_tool

    def key_press(self, event: QKeyEvent) -> bool:
        if not self._focused():
            return False
        if event.isAutoRepeat():
            return event.key() in self._keys
        key: int = event.key()
        if key == Qt.Key_Escape:
            return self.handle_escape(event)
        if key in MODIFIER_NAMES:
            self._held.add(key)
            self._publish_modifiers()
        if self.gesture_key(event):
            event.accept()
            return True
        if key == Qt.Key_Shift and self._object_tools():
            self._shift = True
            if self._pointer is not None: self._object_hover(self._pointer, event.modifiers() | Qt.ShiftModifier)
            return True
        if key == Qt.Key_Shift and self._feature_tools():
            self._shift = True
            if self._pointer is not None:
                self._feature_hover_cell = None
                self._feature_hover(self._ground_xy(self._pointer), event.modifiers() | Qt.ShiftModifier)
            return True
        if key == Qt.Key_Shift and self._cinematic_tools():
            self._shift = True
            return True
        if key == Qt.Key_Shift and self.effective_tool in LINE_TOOLS:
            self.update_stroke_line(self._stroke_cursor, event.modifiers() | Qt.ShiftModifier)
            return True
        if key == Qt.Key_Control:
            self._ctrl = True
            self.controllers.strokes.set_modifier(True)
            return True
        names = {Qt.Key_Left: "Left", Qt.Key_Right: "Right", Qt.Key_Up: "Up", Qt.Key_Down: "Down", Qt.Key_Space: "Space"}
        name = names.get(key)
        if name is None or self._lookup(event, "key-hold", key=name) is None:
            return False
        if not self._camera_allowed():
            return True
        self._keys.add(key)
        if key == Qt.Key_Space:
            self.controllers.camera.hold_game(True)
        elif not self.arrow_timer.isActive():
            self._arrow_time = monotonic()
            self.arrow_timer.start()
        event.accept()
        return True

    def key_release(self, event):
        if event.isAutoRepeat():
            return event.key() in self._keys
        key = event.key()
        if key in MODIFIER_NAMES:
            self._held.discard(key)
            self._publish_modifiers()
        if key == Qt.Key_Shift and self._object_tools():
            self._shift = False
            if self._pointer is not None: self._object_hover(self._pointer, event.modifiers() & ~Qt.ShiftModifier)
            return True
        if key == Qt.Key_Shift and self._feature_tools():
            self._shift = False
            if self._pointer is not None:
                self._feature_hover_cell = None
                self._feature_hover(self._ground_xy(self._pointer), event.modifiers() & ~Qt.ShiftModifier)
            return True
        if key == Qt.Key_Shift and self._cinematic_tools():
            self._shift = False
            return True
        if key == Qt.Key_Shift and self.effective_tool in LINE_TOOLS:
            self.update_stroke_line(self._stroke_cursor, event.modifiers() & ~Qt.ShiftModifier)
            return True
        if key == Qt.Key_Control:
            self._ctrl = False
            self.controllers.strokes.set_modifier(False)
            return True
        if key not in self._keys:
            return False
        self._keys.discard(key)
        if key == Qt.Key_Space:
            self.controllers.camera.hold_game(False)
        if not self._keys - {Qt.Key_Space}:
            self.arrow_timer.stop()
        event.accept()
        return True

    def _arrows(self):
        now = monotonic()
        elapsed, self._arrow_time = now-self._arrow_time, now
        if not self._camera_allowed():
            return
        arrows = ((Qt.Key_Left, "Left"), (Qt.Key_Right, "Right"), (Qt.Key_Up, "Up"), (Qt.Key_Down, "Down"))
        tactical = self._tactical()
        if tactical is not None:
            held = tuple(name for key, name in arrows if key in self._keys)
            if held:
                tactical.arrow(held, self._ctrl, elapsed)   # one move per tick, however many are held
            return
        pose = self.surface.camera
        for key, name in arrows:
            if key in self._keys:
                pose = camera_math.arrow(pose, name, self._ctrl, elapsed)
        self._camera(pose)

    def refresh_cursor(self, pan: bool = False) -> None:
        window: object | None = self.surface.window() if hasattr(self.surface, "window") else None
        switcher: InterfaceSwitcher | None = getattr(window, "interface_switcher", None)
        # Cancellation runs inside the timed swap; finished reapplies tool feedback.
        if switcher is not None and switcher.is_cursor_rasterisation_blocked:
            return
        pan = pan or (self._button is not None and self._camera_operation == "camera.pan")
        if getattr(self.surface, "_pan_position", None) is not None:
            return
        edge = (self._bounds_action or (self.controllers.bounds.hover_edge if self.controllers is not None
                                        and self._bounds_mode() else None))
        if edge is not None and self._object_tools() and not pan:
            self.surface.set_cursor_shape(Qt.SizeHorCursor if edge in ("left", "right") else Qt.SizeVerCursor)
            return
        if self._object_tools() and not pan:
            mode = self.controllers.objects.get("mode")
            density = self.controllers.objects.density
            spline = (mode == "Spline" and (self._object_action == "spline_drag"
                                            or self.controllers.objects.spline.hover is not None)
                      or density.field_shape_name() is not None and (self._object_action == "field_drag"
                                                                     or density.field_hover is not None))
            face = mode == "Select" and self.controllers.objects.face_pending
            shape = (Qt.SizeAllCursor if spline else Qt.CrossCursor if face or mode in ("Place", "Scatter", "Ruler", "Spline")
                else eyedropper_cursor(empty=self._hover_hit is None) if mode == "Eyedropper"
                else Qt.PointingHandCursor if self._hover_hit is not None else Qt.ArrowCursor)
            self.surface.set_cursor_shape(shape)
            return
        if hasattr(self.surface, "setCursor"):
            from ..controllers.terrain import family_of
            shape = self._shape_tools() or self._measure_tools() or self._path_tools()
            handle = ((self._shape_tools() and (self._shape_action == "handle"
                                                or self.controllers.shape.hover_handle is not None))
                      or (self._path_tools() and (self._path_action == "handle"
                                                  or self.controllers.paths.hover_handle is not None)))
            cursor: Qt.CursorShape | QCursor = (Qt.SizeAllCursor if pan or handle else Qt.CrossCursor
                                                if family_of(self.effective_tool) or shape else Qt.ArrowCursor)
            # Standalone views and views awaiting a mounted shell use the default tool cursor.
            shell: Shell | None = getattr(self.surface.window(), "shell", None)
            if shell is not None and not (pan or handle):
                mode: str = self.controllers.texture.get("mode") if self.controllers is not None else ""
                cursor = shell.tool_cursor(self.effective_tool, mode, self.surface.devicePixelRatioF(), cursor)
            # Object feedback can leave a viewport override; terrain and 2D pan share the view cursor.
            if getattr(self.surface, "is_2d", False):
                self.surface.viewport().unsetCursor()
            self.surface.setCursor(cursor)

    def leave(self) -> None:
        self.update_stroke_line(None, Qt.NoModifier)
        if self.controllers is not None:
            self.controllers.objects.set_hovered(None)
            self._set_cinematic_hover(None)
            self.controllers.shape.clear_stamp_hover()
            if self._bounds_mode() and self.surface.overlay_style == "modern" and self._bounds_action is None:
                self.controllers.bounds.set_hover(None)
        if self.surface.overlay_style == "modern" and not self.active():
            if self._shape_tools():
                self.controllers.shape.hover_handle = None
                self._push_shape()
            if self._path_tools():
                self.controllers.paths.hover_handle = None
                self._push_path()
            if self.effective_tool == "AI Zones":
                self._feature_hover(None, Qt.NoModifier)
            if self.effective_tool == "Tracks" and self._track_hover is not None:
                self._track_hover = None
                self.sync_track_guides()
        if self._object_tools() and not self.active():
            c: ObjectsController = self.controllers.objects
            c.spline.hover = None
            if self.surface.overlay_style == "modern":
                c.density.field_hover = None
            c.ghost_at(None)
            ruler = (c.ruler.start, c.ruler.end) if c.ruler.start is not None else None
            field = self._field_overlay()
            self._set_objects(ObjectOverlays(ruler=ruler, spline=self._spline_overlay(), field=field,
                                             scatter_ghosts=c.scatter_ghosts if field else ()))
            self._pointer = None

    def focus_out(self) -> None:
        if self.controllers is not None:
            self.controllers.shape.clear_stamp_hover()
        self.cancel()

    def cancel(self) -> None:
        # Unlike focus_out, keeps the stamp ghost: camera moves, Escape and stroke cleanup leave the pointer here.
        self.update_stroke_line(None, Qt.NoModifier)
        self._set_cinematic_hover(None)
        if self.controllers is not None and self._object_tools():
            self.controllers.objects.cancel_transients()
        self.cancel_feature_gestures()
        self.cancel_cinematic_gestures()
        self.cancel_shape_gestures()
        self.cancel_path_gestures()
        self.cancel_bounds_gestures()
        self._clear_objects()
        self._finish()
        self._keys.clear()
        self._ctrl = False
        self._shift = False
        self._held.clear()
        self._publish_modifiers()
        self.arrow_timer.stop()
        self.controllers.strokes.set_modifier(False)
        self.controllers.camera.hold_game(False)

    def _publish_modifiers(self):
        """D16 (Decision 12): the held Shift/Ctrl, for the status readouts."""
        if self.controllers is None:
            return
        session = self.controllers.session_controller
        text = " ".join(name for key, name in MODIFIER_NAMES.items() if key in self._held)
        if session.get("modifiers") != text:
            session.set("modifiers", text)

    def active(self):
        return self._button is not None or self._stroke

    def held_keys(self):
        return frozenset(self._keys)
