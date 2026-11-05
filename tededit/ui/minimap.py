"""Bounded software overhead snapshots and replacement-safe viewport navigation."""
from dataclasses import dataclass
from copy import deepcopy
from threading import Event
from typing import Callable

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..d3d.camera import LookThroughCamera
from ..tactical import clip_to_rect
from .theme import apply_theme
from .theme import tokens as tk

# The minimap's longest side: 170 px at most (§3), about 28% of the view's
# shorter side below that, never under MIN_SIDE, and never more than
# MAX_AREA of the view's area; the other side follows the map's aspect.
MAX_SIDE, MIN_SIDE, SIDE_FRACTION, MAX_AREA = 170, 96, .28, .15
# The shortest side a very narrow map (12 x 1 land) may get, in px; the
# longer side is sized with it so the shape stays the map's.
MIN_SHORT_SIDE = 4
ASPECT_TOLERANCE = .02   # an aspect this close (relative) takes the longest such sides


def fit_shape(side: int, aspect: float, step: int) -> tuple[int, int]:
    """The (long, short) sides for a map of ``aspect`` (long over short)
    whose long side is at most ``side``: both whole multiples of ``step``
    (the view host's device-pixel step: 4 at 125%, 2 at 150%), so its
    snapping leaves them alone: the longest pair within ASPECT_TOLERANCE of
    the aspect, else the closest pair."""
    aspect = max(aspect, 1 / aspect)
    longest = max(step, side - side % step)
    shortest = -(-MIN_SHORT_SIDE // step) * step      # the floor, rounded up to a step
    best_long, best_short, best_error = longest, shortest, float("inf")
    long = longest
    while long >= step:
        short = max(shortest, round(long / aspect / step) * step)
        error = abs(long / short - aspect) / aspect
        if error <= ASPECT_TOLERANCE:
            return long, short
        if error < best_error - 1e-9:
            best_long, best_short, best_error = long, short, error
        long -= step
    return best_long, best_short
# The ground colour of a slot with no texture colour yet (or no name).
NEUTRAL = (128., 120., 104.)


@dataclass(frozen=True)
class MinimapSnapshot:
    document_token: int
    revision: int
    bounds: tuple[float, float, float, float] | None
    heights: np.ndarray | None
    layers: np.ndarray | None
    light: np.ndarray | None
    kind: str
    # Each texture slot's mean colour (an RGB tuple, or None for a slot
    # without one), from the slot pickers' thumbnails; None before any.
    colours: tuple | None = None


def _sample(array, *, scale=1.):
    if array is None:
        return None
    array = np.asarray(array)
    if array.ndim != 2 or min(array.shape) == 0:
        return None
    rows = np.linspace(0, array.shape[0]-1, min(257, array.shape[0]), dtype=int)
    cols = np.linspace(0, array.shape[1]-1, min(257, array.shape[1]), dtype=int)
    # Advanced indexing copies only the bounded selection, never the full map.
    result = np.asarray(array[np.ix_(rows, cols)], dtype=np.float32) * scale
    if not np.isfinite(result).all():
        return None
    result.setflags(write=False)
    return result


def slot_colours(texture: object, document: object) -> tuple | None:
    """Each named slot's mean texture colour, from the texture controller's
    slot thumbnails (loaded off the GUI thread for the slot pickers, X2);
    None when there is none yet. A few dozen 32 x 32 means: cheap."""
    names = tuple(getattr(document, "layer_names", None) or ())
    thumbnail = getattr(texture, "thumbnail", None)
    if not names or thumbnail is None:
        return None
    colours = []
    for slot in range(len(names)):
        image = thumbnail(slot) if names[slot] else None
        if image is None:
            colours.append(None)
            continue
        rgb = np.asarray(image)[..., :3].reshape(-1, 3).astype(np.float64)
        colours.append(tuple(float(v) for v in rgb.mean(axis=0)) if rgb.size else None)
    return tuple(colours) if any(colour is not None for colour in colours) else None


def capture_minimap(document: object, revision: int, colours: tuple | None = None) -> MinimapSnapshot:
    """Read the live planes only. No model conversion, kernel or environment I/O."""
    if document is None:
        return MinimapSnapshot(0, revision, None, None, None, None, "none")
    kind = getattr(document, "kind", "land")
    raw = getattr(document, "heights", None)
    bounds = None
    if kind == "space":
        extent = getattr(document, "space_extent", None)
        if extent is not None and len(extent) == 2 and np.isfinite(extent).all() and min(extent) > 0:
            # Centred on (0, 0) (kernel.space_extent), as CameraController.centre_on clamps.
            half_w, half_h = float(extent[0]) / 2, float(extent[1]) / 2
            bounds = (-half_w, -half_h, half_w, half_h)
    if bounds is None:
        shape = getattr(raw, "shape", ())
        rows, cols = shape if len(shape) == 2 else (getattr(document, "height", 0),
                                                      getattr(document, "width", 0))
        if rows > 1 and cols > 1:
            bounds = (0., 0., float(cols-1)*20, float(rows-1)*20)
    return MinimapSnapshot(id(document), revision, bounds,
        _sample(raw, scale=getattr(document, "height_scale", 1.)),
        _sample(getattr(document, "layers", None)), _sample(getattr(document, "light", None)), kind,
        colours if kind != "space" else None)


def _resize(values, size=256):
    rows, cols = values.shape[:2]
    iy = np.minimum(((np.arange(size)+.5)/size*rows).astype(int), rows-1)
    ix = np.minimum(((np.arange(size)+.5)/size*cols).astype(int), cols-1)
    return values[np.ix_(iy, ix)]


def render_minimap(snapshot: MinimapSnapshot, cancelled: Callable[[], bool]):
    """Return top-origin RGBA using only bounded, immutable snapshot arrays."""
    if cancelled():
        return None
    z = snapshot.heights
    rgba = np.empty((256, 256, 4), np.uint8)
    rgba[:] = (14, 17, 22, 255)
    if z is None or snapshot.kind == "space":
        # Space: a dark plane with a faint grid (no terrain to show).
        rgba[::32, :, :3] = (38, 44, 54)
        rgba[:, ::32, :3] = (38, 44, 54)
        return None if cancelled() else rgba
    shape = z.shape
    # The ground in its textures' own colours (each slot's mean texture
    # colour), shaded by the terrain; one neutral ground colour while the
    # textures are unknown. Never false colours per slot.
    palette = np.tile(np.array(NEUTRAL), (256, 1))
    for slot, colour in enumerate((snapshot.colours or ())[:256]):
        if colour is not None:
            palette[slot] = colour
    if snapshot.layers is not None:
        rgb = palette[np.clip(_resize(snapshot.layers).astype(int), 0, 255)]
    else:
        rgb = np.full((256, 256, 3), NEUTRAL)
    bounds = snapshot.bounds
    # Indexed downsampling can select alternating source strides. Reconstruct
    # those actual world coordinates instead of treating samples as 20 apart.
    xs = (np.linspace(0, round((bounds[2]-bounds[0])/20), shape[1], dtype=int)*20
          if bounds else np.arange(shape[1])*20)
    ys = (np.linspace(0, round((bounds[3]-bounds[1])/20), shape[0], dtype=int)*20
          if bounds else np.arange(shape[0])*20)
    dx = np.gradient(z, xs, axis=1) if shape[1] > 1 else np.zeros_like(z)
    dy = np.gradient(z, ys, axis=0) if shape[0] > 1 else np.zeros_like(z)
    az, alt = np.radians((315., 45.))
    shade = np.clip((-dx*np.sin(az)*np.cos(alt)-dy*np.cos(az)*np.cos(alt)+np.sin(alt)) /
                    np.sqrt(1+dx*dx+dy*dy), 0, 1)
    # The light plane is not drawn: on shipped maps half of it can be zero
    # (unbaked), which painted a black void the 3D view never shows.
    illumination = .55 + .6*_resize(shade)
    for row in range(0, 256, 32):
        if cancelled():
            return None
        rgba[row:row+32, :, :3] = np.rint(np.clip(rgb[row:row+32]*illumination[row:row+32, :, None], 0, 255))
    return None if cancelled() else np.ascontiguousarray(rgba[::-1])


def _height_at(heights, x, y, bounds):
    rows, cols = heights.shape
    gx = np.clip((x-bounds[0])/(bounds[2]-bounds[0])*(cols-1), 0, cols-1)
    gy = np.clip((y-bounds[1])/(bounds[3]-bounds[1])*(rows-1), 0, rows-1)
    ix, iy = int(gx), int(gy)
    jx, jy = min(ix+1, cols-1), min(iy+1, rows-1)
    tx, ty = gx-ix, gy-iy
    return float((heights[iy, ix]*(1-tx)+heights[iy, jx]*tx)*(1-ty) +
                 (heights[jy, ix]*(1-tx)+heights[jy, jx]*tx)*ty)


def frustum_polygon(camera, width, height, heights, bounds, plane_z=0.):
    if camera is None or bounds is None or width <= 0 or height <= 0:
        return []
    if not np.isfinite(bounds).all() or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return []
    readable = (heights is not None and np.ndim(heights) == 2 and min(heights.shape) > 0
                and np.isfinite(heights).all())
    if readable:
        plane_z = float(np.mean(heights))
    try:
        _, view, projection = camera.matrices(width, height)
        inverse = np.linalg.inv(view.astype(np.float64) @ projection.astype(np.float64))
        eye = np.asarray(camera.eye, dtype=float)
        polygon = []
        for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
            point = np.array((x, y, 0., 1.)) @ inverse
            ray = point[:3]/point[3] - eye
            if abs(ray[2]) < 1e-12:
                return []
            t = (plane_z-eye[2])/ray[2]
            if t <= 0 or not np.isfinite(t):
                return []
            hit = eye+t*ray
            if readable:
                # Bounded fixed-point intersection. Missing terrain outside the
                # footprint deliberately falls back to the mean-height plane.
                for _ in range(12):
                    if not (bounds[0] <= hit[0] <= bounds[2] and bounds[1] <= hit[1] <= bounds[3]):
                        break
                    z = _height_at(heights, hit[0], hit[1], bounds)
                    next_t = (z-eye[2])/ray[2]
                    if next_t <= 0:
                        break
                    next_hit = eye+next_t*ray
                    if np.linalg.norm(next_hit-hit) < 1e-5:
                        hit = next_hit
                        break
                    hit = next_hit
            polygon.append(tuple(hit[:2]))
        return clip_to_rect(polygon, bounds)
    except (ValueError, TypeError, np.linalg.LinAlgError, FloatingPointError):
        return []


class _Result(QObject):
    ready = Signal(object, object, int)
    failed = Signal(str, int)


class _Worker(QRunnable):
    def __init__(self, snapshot, generation, cancelled, result):
        super().__init__()
        self.snapshot, self.generation, self.cancelled, self.result = snapshot, generation, cancelled, result

    def run(self):
        try:
            pixels = render_minimap(self.snapshot, self.cancelled.is_set)
        except Exception as exc:
            pixels = None
            self.result.failed.emit(str(exc), self.generation)
        self.result.ready.emit(self.snapshot, pixels, self.generation)


class _Lifetime:
    """Qt destruction may bypass the shell lifecycle; cancel without a widget call."""
    def __init__(self):
        self.cancelled = None

    def dispose(self):
        if self.cancelled is not None:
            self.cancelled.set()


def _same_image_data(a, b):
    return (a.document_token == b.document_token and a.bounds == b.bounds and a.kind == b.kind and
            a.colours == b.colours and
            all((x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
                for x, y in ((a.heights, b.heights), (a.layers, b.layers), (a.light, b.light))))


class Minimap(QWidget):
    """One active worker, one newest requested snapshot, one cached image."""
    image_ready = Signal()

    def __init__(self, hub, view_host, parent=None, worker_pool=None):
        super().__init__(parent)
        self.setObjectName("minimap")
        self.setMinimumSize(MIN_SHORT_SIDE, MIN_SHORT_SIDE)
        self.hub, self.host = hub, view_host
        self.pool = worker_pool if worker_pool is not None else QThreadPool.globalInstance()
        self.snapshot = capture_minimap(None, 0)
        self.image = None
        self._cached = None
        self._revision = 0
        self._generation = 0
        self._running = None
        self._queued = None
        self.active = False
        self._bound = False
        self._dirty = True
        self.camera = None
        self._frustum_key = None
        self._frustum_snapshot = None
        self._frustum = []
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(250)
        self.debounce.timeout.connect(self._dispatch)
        # The runnable retains its signal owner even if shell retirement deletes
        # the widget before completion. Qt disconnects the deleted receiver.
        self._result = _Result()
        self._result.ready.connect(self._install)
        self._result.failed.connect(self._failed)
        self._lifetime = _Lifetime()
        lifetime = self._lifetime
        self.destroyed.connect(lambda *_: lifetime.dispose())
        apply_theme(self)

    def sizeHint(self) -> QSize:
        """Scaled with the view (MAX_SIDE at most, about SIDE_FRACTION of its
        shorter side, never over MAX_AREA of its area) and shaped like the
        map, so no part of the minimap is empty."""
        parent = self.parentWidget()
        width, height = (parent.width(), parent.height()) if parent is not None else (800, 600)
        side = min(MAX_SIDE, max(MIN_SIDE, round(SIDE_FRACTION*min(width, height))))
        side = max(24, min(side, int((MAX_AREA*max(1, width)*max(1, height))**.5)))
        bounds = self.snapshot.bounds
        aspect = ((bounds[2]-bounds[0])/(bounds[3]-bounds[1])
                  if bounds is not None and bounds[3] > bounds[1] and bounds[2] > bounds[0] else 1.)
        # Both sides together, on whole device pixels (the view host snaps
        # each side alone otherwise): the map's aspect, even 12 x 1, and
        # never over ``side``.
        from .view_host import ViewportOverlays
        step = ViewportOverlays._device_step(self.devicePixelRatioF())
        long, short = fit_shape(side, aspect, step)
        return QSize(long, short) if aspect >= 1 else QSize(short, long)

    def _texture_changed(self, *_: object) -> None:
        """The slot thumbnails arrived or changed: the ground colours follow."""
        texture = getattr(self.hub, "texture", None)
        generation = getattr(texture, "thumbnail_generation", None)
        if generation != getattr(self, "_colour_generation", None):
            self._colour_generation = generation
            self._dirty = True
            if self.active:
                self.refresh()

    @property
    def placeholder(self):
        return "No map" if not self.snapshot.document_token else "Minimap unavailable" if self.snapshot.bounds is None else ""

    def bind(self):
        if self._bound:
            return
        self._bound = True
        self.hub.session.document_edited.connect(self._edited)
        self.hub.session.document_replaced.connect(self._replaced)
        self.host.camera_changed.connect(self._camera_changed)
        self.host.viewport_changed.connect(self.update)
        tactical = getattr(self.hub, "tactical", None)
        if tactical is not None:
            tactical.footprint_changed.connect(self.update)
        texture = getattr(self.hub, "texture", None)
        if texture is not None:
            texture.availability_changed.connect(self._texture_changed)
        source = self.host.widget_3d()
        self.camera = deepcopy(getattr(source, "effective_camera", None))

    def unbind(self):
        self.set_active(False)
        if not self._bound:
            return
        self._bound = False
        self.hub.session.document_edited.disconnect(self._edited)
        self.hub.session.document_replaced.disconnect(self._replaced)
        self.host.camera_changed.disconnect(self._camera_changed)
        self.host.viewport_changed.disconnect(self.update)
        tactical = getattr(self.hub, "tactical", None)
        if tactical is not None:
            tactical.footprint_changed.disconnect(self.update)
        texture = getattr(self.hub, "texture", None)
        if texture is not None:
            texture.availability_changed.disconnect(self._texture_changed)

    def set_active(self, active):
        self.active = active
        self.setEnabled(active)
        self.setVisible(active)
        if active:
            source = self.host.widget_3d()
            effective = getattr(source, "effective_camera", None)
            if effective is not None:
                self.camera = deepcopy(effective)
            self.refresh()
        else:
            self.debounce.stop()
            self._cancel()

    def _cancel(self):
        self._generation += 1
        if self._running is not None:
            self._running[1].set()
        self._queued = None

    def _camera_changed(self, camera):
        if self.active:
            self.camera = deepcopy(camera)
            self.update()

    def _edited(self, kind, document):
        if kind == "map" and document is self.hub.session.map_document:
            self._dirty = True
            if self.active:
                self._cancel()
                self.debounce.start()

    def _replaced(self, kind, document):
        if kind != "map":
            return
        self._cancel()
        self.image, self._cached = None, None
        self._dirty = True
        if self.active:
            self.refresh()

    def refresh(self, *_):
        if not self.active:
            return
        document = self.hub.session.map_document
        if self._dirty or self.snapshot.document_token != (id(document) if document is not None else 0):
            candidate = capture_minimap(document, self._revision+1,
                                        slot_colours(getattr(self.hub, "texture", None), document))
            self._dirty = False
            if not _same_image_data(candidate, self.snapshot):
                reshaped = candidate.bounds != self.snapshot.bounds
                self._revision += 1
                self.snapshot = candidate
                self._cancel()
                if reshaped:
                    self.updateGeometry()     # the map's aspect sets the minimap's shape
        if self.snapshot.bounds is not None and (self._cached is None or not _same_image_data(self.snapshot, self._cached)):
            self.debounce.start()
        else:
            self.debounce.stop()
        self.update()

    def _dispatch(self):
        self.debounce.stop()
        if not self.active:
            return
        doc = self.hub.session.map_document
        if doc is not None and getattr(getattr(doc, "history", None), "stroke", None) is not None:
            self.debounce.start()
            return
        if self._dirty:
            self.refresh()
            self.debounce.stop()
        if self.snapshot.bounds is None:
            return
        if self._cached is not None and _same_image_data(self.snapshot, self._cached):
            return
        if self._running is not None:
            self._queued = self.snapshot
            return
        cancel = Event()
        self._lifetime.cancelled = cancel
        self._running = (self.snapshot, cancel, self._generation)
        self.pool.start(_Worker(self.snapshot, self._generation, cancel, self._result))

    def _failed(self, message, generation):
        if self.active and generation == self._generation:
            self.hub.view.report("warning", "Minimap unavailable: " + message)

    def _install(self, snapshot, pixels, generation):
        self._running = None
        if (self.active and generation == self._generation and pixels is not None and
                snapshot.document_token == self.snapshot.document_token and snapshot.revision == self.snapshot.revision):
            self.image = QImage(pixels.data, 256, 256, pixels.strides[0], QImage.Format.Format_RGBA8888).copy()
            self._cached = snapshot
            self.image_ready.emit()
            self.update()
        if self.active and self._queued is not None:
            self._queued = None
            self._dispatch()

    def _pane_size(self):
        view = self.host.widget_3d()
        if view is not None:
            method = getattr(view, "view_size", None)
            if method is not None:
                return method()
            return max(1, view.width()), max(1, view.height())
        return 800, 600

    def _map_point(self, x, y):
        x0, y0, x1, y1 = self.snapshot.bounds
        return QPointF((x-x0)/(x1-x0)*self.width(), (y1-y)/(y1-y0)*self.height())

    def _camera_polygon(self):
        camera = self.camera
        if camera is None or self.snapshot.bounds is None:
            return []
        tactical = getattr(self.hub, "tactical", None)
        if tactical is not None and tactical.active():
            # The tactical preview's footprint (M11, Decision 9), its one owner's.
            footprint = tactical.footprint()
            return list(footprint.polygon) if footprint is not None else []
        size = self._pane_size()
        key = (type(camera), tuple(camera.eye), tuple(camera.target), camera.fov_deg,
               getattr(camera, "roll_deg", 0.), camera.near, camera.far, camera.editor_aspect,
               getattr(camera, "hor_plus", False), size)
        if self._frustum_snapshot is not self.snapshot or key != self._frustum_key:
            self._frustum = frustum_polygon(camera, *size, self.snapshot.heights, self.snapshot.bounds)
            self._frustum_key, self._frustum_snapshot = key, self.snapshot
        return self._frustum

    def paintEvent(self, event):
        p = tk.tokens(self.property("tedThemeVariant") or "dark").palette
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(p.surface))
        if self.image is not None:
            painter.drawImage(self.rect(), self.image)
        if self.placeholder:
            painter.setPen(QColor(p.text_muted))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
        # The frame, in the theme's border colour (both variants).
        painter.save()
        painter.setPen(QPen(QColor(p.border), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5))
        painter.restore()
        if self.camera is None or self.snapshot.bounds is None:
            return
        polygon = self._camera_polygon()
        painter.setPen(QPen(QColor(238, 221, 137), 1.5))
        if polygon:
            painter.drawPolygon(QPolygonF([self._map_point(*point) for point in polygon]))
        target = self.camera.target
        painter.setBrush(QColor(250, 244, 198))
        painter.drawEllipse(self._map_point(*target[:2]), 3, 3)

    def _navigate(self, event):
        bounds = self.snapshot.bounds
        if not self.active or bounds is None:
            return
        x = bounds[0]+np.clip(event.position().x()/self.width(), 0, 1)*(bounds[2]-bounds[0])
        y = bounds[3]-np.clip(event.position().y()/self.height(), 0, 1)*(bounds[3]-bounds[1])
        self.hub.camera.centre_on(float(x), float(y))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._navigate(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._navigate(event)
