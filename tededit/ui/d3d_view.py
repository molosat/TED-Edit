"""Native child HWND hosting the optional D3D9 renderer."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic, perf_counter

import numpy as np
from ..d3d.quality import GraphicsQuality
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QPlatformSurfaceEvent
from PySide6.QtWidgets import QApplication, QWidget

from .. import terrain_surface
from ..d3d.camera import EditorCamera, LookThroughCamera, TopDownCamera, for_document, map_camera
from ..d3d.effects import EffectLibrary
from ..d3d.prim_scene import PrimScene, is_prim_texture_key, prim_texture_names
from ..d3d.scene import TERRAIN_EFFECT, TerrainScene, terrain_texture_names
from ..d3d.objects import ObjectAssets, editor_marker_ids, object_request
from ..d3d.objects_scene import ObjectScene
from ..d3d.overlay_scene import (TINT_KEYS, OverlayScene, is_overlay_texture_key, object_rings, overlay_texture_names,
                                 select_boxes)
from ..d3d.overlays import FocusRings, pick_boxes, pick_terrain, view_ray
from ..d3d.particle_scene import (ParticleScene, merge_far_first, object_sources, particle_request, sky_sources,
                                  weather_scenario_name)
from ..d3d.renderer import CLEAR_DEPTH_DRAW, TOPOLOGY_LINES, TOPOLOGY_SCREEN, QualityLevels, Renderer, RendererError, WindowLostError
from ..d3d.post import PostScene
from ..d3d.shadows import ShadowScene
from ..d3d.sky import SKY_ASSETS_KEY, sky_settings
from ..d3d.sky_scene import SkyScene, is_sky_texture_key
from ..d3d.water_scene import WaterScene, is_water_texture_key, water_texture_names
from ..overlay_style import MODERN_STYLE, OverlayStyleName, validate_overlay_style
from ..terrain import mesh_bounds
from .timers import call_later
from .viewport_input import CameraSurface, CinematicOverlays, FeatureOverlays, ViewportInput, ObjectOverlays


DEFAULT_CLEAR = (0.12, 0.16, 0.20)
# A capture without the sky clears to black, the empty space of a space map.
# RGB only: Renderer.capture takes three floats, and the capture forces alpha opaque.
PREVIEW_CLEAR_COLOUR: tuple[float, float, float] = (0.0, 0.0, 0.0)
OPAQUE_ALPHA_VALUE = 255
DRAW_TOPOLOGY_INDEX = 8

# Frame pacing. The scene always animates (terrain clouds, water, sky and
# particles follow the scene clock), so frames never stop while the view shows.
# Input, camera moves and other frame requests keep the interactive rate for
# INTERACTION_HOLD seconds: a frame every 16 ms, or INPUT_GAP_MS after a frame
# that leaves less than that before its next tick. Otherwise the view caps at
# 30 fps and, after a frame, leaves the GUI thread idle for half the frame's
# cost (at most MAX_IDLE_GAP), so background Python threads (thumbnail
# indexing, the particle worker) get the GIL.
INTERACTIVE_PERIOD = .016
# Qt serves a frame timer tick that is already due before Windows hands out
# mouse and key input, so frames back to back froze every gesture on maps
# whose frame costs more than the period (the showcase map, 18-20 ms frames:
# 5-6 moves per stroke reached the view). A 0 ms re-arm still starved; 2 ms
# delivered every move.
INPUT_GAP_MS = 2
INPUT_GAP_S = INPUT_GAP_MS / 1000.
# How long frames wait for a texture load under way before building the
# terrain with placeholders (expect_textures).
TEXTURES_WAIT_S = .75
IDLE_PERIOD = 1. / 30.
IDLE_COST_SHARE = .5
MAX_IDLE_GAP = .033
INTERACTION_HOLD = .5
# Object material uploads per frame (seconds) while a newly opened map's
# objects first arrive: the real map's 70 materials took four frames at the
# editing budget (objects_scene.BUDGET), ~0.3 s more before any showed.
ARRIVAL_UPLOAD_BUDGET = .1
# The longest frame cost the particle worker's deadline assumes (seconds).
MAX_FRAME_ESTIMATE = .1
_INPUT_EVENTS = frozenset((QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                           QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel, QEvent.Type.KeyPress,
                           QEvent.Type.KeyRelease, QEvent.Type.TabletMove, QEvent.Type.TabletPress,
                           QEvent.Type.TabletRelease, QEvent.Type.Leave))


def needs_input_gap(cost: float) -> bool:
    """Whether an interactive frame of ``cost`` seconds would leave the event
    loop less than INPUT_GAP_MS before the repeating timer's next tick."""
    return INTERACTIVE_PERIOD - cost < INPUT_GAP_S


def frame_gap(cost, interactive):
    """Seconds between the end of a frame that took ``cost`` seconds and the
    start of the next."""
    if interactive:
        return max(INPUT_GAP_S, INTERACTIVE_PERIOD - cost)
    return max(IDLE_PERIOD - cost, min(cost * IDLE_COST_SHARE, MAX_IDLE_GAP))


@contextmanager
def _agent_capture_state(view: "D3DView", camera: EditorCamera | TopDownCamera, size_px: int, *,
                         game_view: bool, fog: bool, sky: bool, particles: bool) -> Iterator[None]:
    """Point ``view`` at an agent capture's camera, size and options, then put
    the editor's back and re-sync its scene, even when the capture fails.
    A module function, not a method, so tests can drive it on a stand-in view."""
    saved_strict: bool = getattr(view, "_agent_capture", False)
    saved_game_view: bool = getattr(view, "_agent_game_capture", False)
    saved_leaves_out_sky: bool = getattr(view, "_capture_leaves_out_sky", False)
    saved_leaves_out_particles: bool = getattr(view, "_capture_leaves_out_particles", False)
    saved_camera: object = view.look_through
    saved_size: tuple[int, int] | None = getattr(view, "_capture_size", None)
    objects: ObjectScene | None = getattr(view, "_objects", None)
    saved_hidden: frozenset[int] = objects._hidden_objects if objects is not None else frozenset()
    # The try starts before any state is set, so a failing setup step still
    # hands the live view back with the editor's camera and flags.
    try:
        view._agent_capture = True
        view._agent_game_capture = game_view
        view._capture_leaves_out_sky = not sky
        view._capture_leaves_out_particles = not particles
        view.look_through = camera
        view._capture_size = (size_px, size_px)
        if game_view and objects is not None:
            markers: frozenset[int] = editor_marker_ids(view._model, view._object_assets)
            objects.set_hidden_objects(saved_hidden | markers)
        if not fog and view._scene is not None:
            view._scene.set_fog_off(True)
        yield
    finally:
        view.look_through = saved_camera
        view._capture_size = saved_size
        view._agent_game_capture = saved_game_view
        view._capture_leaves_out_sky = saved_leaves_out_sky
        view._capture_leaves_out_particles = saved_leaves_out_particles
        if game_view and objects is not None:
            objects.set_hidden_objects(saved_hidden)
        if not fog and view._scene is not None:
            view._scene.set_fog_off(view._is_editor_fog_off())
        # Restore scene camera bindings before the next ordinary frame, without
        # requesting a frame or touching the viewport's pacing timestamps.
        try:
            view._sync_scene(view.renderer, advance_particles=False)
        finally:
            view._agent_capture = saved_strict


class _SurfaceWatch(QObject):
    """Releases the device before Qt destroys the native window it presents to."""

    def __init__(self, view):
        super().__init__(view)
        self._view = view

    def eventFilter(self, obj, event):
        if (event.type() == QEvent.Type.PlatformSurface and event.surfaceEventType()
                == QPlatformSurfaceEvent.SurfaceEventType.SurfaceAboutToBeDestroyed):
            self._view._surface_destroying()
        return False


class D3DView(CameraSurface, QWidget):
    """Native presentation with shared viewport navigation. All calls stay in Qt."""

    orbit_changed = Signal(object)
    camera_changed = Signal(object)
    cycle_placement = Signal(int)
    failed = Signal(str)
    frame_rate = Signal(float)
    frame_status = Signal(str)
    # perf_counter() of the first successful present after expect_first_present().
    first_presented = Signal(float)
    # The new HWND, once the renderer has been recreated on it.
    native_window_replaced = Signal(int)
    # Every material of the object assets last set is uploaded (once per set).
    objects_uploaded = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.renderer = None
        self.draw_list = []
        self.initialize_renderer = None
        self.before_render = None
        self._camera = EditorCamera((0, 0, 0), 55, -90, 500)
        self._overlay_style: OverlayStyleName = "legacy"
        # A cinematic look-through camera that overrides the orbit view.
        self.look_through = None
        from ..controllers import Controllers
        from ..session import Session
        # Parented, so Qt deletes it with the view: dropped parentless, it and
        # its Qt children sat in a cycle the collector finalized later.
        self._input_controllers = Controllers(Session(self))
        self.input = ViewportInput(self, self._input_controllers)
        # TED-Edit's background until a map supplies its own (pass43 section 6).
        self.clear_colour = DEFAULT_CLEAR
        self._radius = 100.0
        self._mouse = None
        self._failed = False
        self._frames = 0
        self._fps_start = monotonic()
        # The frame timer: repeating at the interactive rate, else single-shot,
        # re-armed after each frame (_schedule_frame).
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self.render)
        self._frame_start = self._frame_end = None   # perf_counter() of the last frame
        self._frame_cost = 0.
        self._textures_due = None   # perf_counter() until which frames wait for a texture load
        self._interactive_until = 0.
        self.native_window_generation = 0
        self._hwnd = None
        self._suspended = False
        self._pending_resize = None
        self._awaiting_present = False
        self._surface_watch = _SurfaceWatch(self)
        self._watched_handle = None
        self._screens = []
        # A parented widget can receive WinIdChange synchronously here. Every
        # field used by the event handlers and cleanup must already exist.
        for attribute in (Qt.WidgetAttribute.WA_NativeWindow,
                          Qt.WidgetAttribute.WA_PaintOnScreen,
                          Qt.WidgetAttribute.WA_NoSystemBackground,
                          Qt.WidgetAttribute.WA_OpaquePaintEvent):
            self.setAttribute(attribute)
        self.setMinimumSize(160, 120)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        # The top-level close can destroy the child without sending it closeEvent.
        QApplication.instance().aboutToQuit.connect(self.cleanup)
        QApplication.instance().screenAdded.connect(self._screens_changed)
        QApplication.instance().screenRemoved.connect(self._screens_changed)
        self._screens_changed()

    def paintEngine(self):
        return None

    def paintEvent(self, event):
        # D3D owns the surface; no QPainter may target this QWidget.
        pass

    def _pixel_size(self):
        capture = getattr(self, "_capture_size", None)
        if capture is not None:
            return capture   # a capture frame renders at the requested size (Decision 8)
        ratio = self.devicePixelRatioF()
        return max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio))

    def capture_frame(self, width, height, sample):
        """One frame of the look-through view at ``width`` x ``height`` as
        top-down RGBA, through Renderer.capture: no Present and no device
        reset (K41). Editing overlays, the brush and the cinematic lines are
        left out; the next presented frame re-syncs the scene at the widget
        size."""
        if self.renderer is None or self._failed:
            raise RuntimeError("The 3D view is not rendering")
        if sample is None or sample.camera is None or sample.target is None:
            raise ValueError("No camera and target at this frame")
        pose = for_document(LookThroughCamera(sample.camera, sample.target, sample.fov, sample.roll), self._document)
        saved = self.look_through, self._cinematic_camera
        self.look_through, self._cinematic_camera = pose, sample
        self._capture_size = (max(1, int(width)), max(1, int(height)))
        try:
            self._sync_scene(self.renderer)
            rgba = self.renderer.capture(*self._capture_size, self._scene_draws(editing=False), self.clear_colour)
        finally:
            self._capture_size = None
            self.look_through, self._cinematic_camera = saved
        self.request_frame()
        return rgba

    def capture_agent_frame(self, camera: EditorCamera | TopDownCamera, size_px: int, *, game_view: bool = False,
                            fog: bool = True, sky: bool = True, particles: bool = True) -> np.ndarray:
        """Capture an agent camera without presenting it or changing controller state.
        ``sky`` False leaves out every sky draw and clears to PREVIEW_CLEAR_COLOUR;
        ``particles`` False leaves out the particle draws and their rebind."""
        if self.renderer is None or self._failed:
            from tededit.agent.render_host import DeviceUnavailable
            raise DeviceUnavailable("The 3D view is not rendering")
        with _agent_capture_state(self, camera, size_px, game_view=game_view, fog=fog, sky=sky,
                                  particles=particles):
            self._sync_scene(self.renderer, advance_particles=False)
            clear_colour: tuple[float, ...] = self.clear_colour if sky else PREVIEW_CLEAR_COLOUR
            image: np.ndarray = self.renderer.capture(
                size_px, size_px, self._scene_draws(editing=False), clear_colour)
        image[..., -1] = OPAQUE_ALPHA_VALUE
        return image

    def camera_matrices(self):
        camera = self.effective_camera
        _, view, projection = camera.matrices(*self._pixel_size())
        return camera.eye, view, projection

    @property
    def overlay_style(self) -> OverlayStyleName:
        return self._overlay_style

    def pick_terrain(self, position): return None
    def pick_object(self, position, additive): pass
    def pick_track(self, position): return False
    def set_hover(self, point): pass

    def showEvent(self, event):
        super().showEvent(event)
        self._start_renderer()

    def _start_renderer(self):
        if self._failed:
            return
        try:
            hwnd = int(self.winId())
            if self.renderer is not None and hwnd != self._hwnd:
                self._replace_native_window()
                return
            if self.renderer is None:
                replaced = self._hwnd is not None and hwnd != self._hwnd
                self.renderer = Renderer(hwnd, *self._pixel_size())
                self._pending_resize = None  # the new device already has the final size
                self._hwnd = hwnd
                self._watch_surface()
                if self.initialize_renderer is not None:
                    self.initialize_renderer(self.renderer)
                if replaced:
                    self.native_window_generation += 1
                    self.native_window_replaced.emit(hwnd)
            self._frames, self._fps_start = 0, monotonic()
            if not self._suspended:
                self._timer.setSingleShot(True)
                self._timer.start(0)
        except Exception as exc:
            self._fail(exc)

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._display_changed()

    def _screens_changed(self, *args):
        for screen in self._screens:
            try:
                for signal in (screen.geometryChanged, screen.logicalDotsPerInchChanged,
                               screen.physicalDotsPerInchChanged):
                    signal.disconnect(self._display_changed)
            except RuntimeError:  # a removed screen's QObject may already be gone
                pass
        self._screens = list(QApplication.screens())
        for screen in self._screens:
            for signal in (screen.geometryChanged, screen.logicalDotsPerInchChanged,
                           screen.physicalDotsPerInchChanged):
                signal.connect(self._display_changed)
        self._display_changed()

    def _display_changed(self, *args):
        # tr_resize re-evaluates physical monitor modes even at the same view
        # size. Keep all display/DPI notifications coalesced during a swap.
        size = self._pixel_size()
        if self._suspended:
            self._pending_resize = size
            return
        self._pending_resize = None
        self._resize_renderer(size)

    def _resize_renderer(self, size):
        if self.renderer is not None:
            try:
                self.renderer.resize(*size)
            except WindowLostError:
                self._replace_native_window()
            except Exception as exc:
                self._fail(exc)

    def render(self):
        if self.renderer is None or not self.isVisible() or self._failed or self._suspended:
            return
        if int(self.winId()) != self._hwnd:
            self._replace_native_window()
            return
        start = perf_counter()
        starts_repeating: bool = (self.interactive and not self._is_timer_repeating()
                                  and not needs_input_gap(self._frame_cost))
        if starts_repeating:
            # Interactive frames that fit the period repeat every 16 ms, phased
            # from this frame's start. A single-shot re-armed after each frame
            # fired 5-8 ms late on the real map while other GUI work was queued.
            # After a frame that did not fit, _schedule_frame arms the input gap.
            self._timer.setSingleShot(False)
            self._timer.start(round(INTERACTIVE_PERIOD * 1000.))
        self._present()
        end = perf_counter()
        self._frame_start, self._frame_end, self._frame_cost = start, end, end - start
        self._schedule_frame()

    def frame_stats(self):
        """(draw calls, last frame milliseconds) for the status readout (D11,
        Decision 12): the draw list the last present submitted and its cost."""
        return len(self.draw_list), self._frame_cost * 1000.

    def set_colour_override(self, field, rgb):
        """Live colour preview (I11): the scenes read ``rgb`` for the kernel
        field (None restores the record) at the next frame; every lighting
        read goes through terrain_lighting's reader, which consults the
        document's overrides, and settings_revision carries them."""
        doc = self._document
        if doc is None or not hasattr(doc, "colour_overrides"):
            return
        if rgb is None:
            doc.colour_overrides.pop(field, None)
        else:
            doc.colour_overrides[field] = tuple(float(v) for v in rgb)
        self.request_frame()

    @property
    def interactive(self):
        """Whether frames run at the interactive rate (input, camera moves,
        frame requests in the last INTERACTION_HOLD seconds, or a gesture)."""
        return perf_counter() < self._interactive_until or self.input.active()

    def request_frame(self):
        """Something on screen changed: present at the interactive rate
        without waiting out an idle gap."""
        self._interactive_until = perf_counter() + INTERACTION_HOLD
        if self._timer.isActive() and self._timer.isSingleShot():
            self._schedule_frame()

    def next_frame_due(self, start=None):
        """When the frame after the one that started at ``start`` (default:
        the last) is expected to start, by the last frame's cost (perf_counter
        seconds)."""
        start = self._frame_start if start is None else start
        if start is None:
            return perf_counter()
        # A frame that rebuilt the device (seconds) says nothing about the next.
        cost = min(self._frame_cost, MAX_FRAME_ESTIMATE)
        return start + cost + frame_gap(cost, self.interactive)

    def _is_timer_repeating(self) -> bool:
        return self._timer.isActive() and not self._timer.isSingleShot()

    def _schedule_frame(self):
        """Arm the next frame after this one; a repeating interactive timer
        already has it (render() starts that timer) unless this frame needs
        the input gap."""
        if self.renderer is None or self._failed or self._suspended or not self.isVisible():
            return
        interactive = self.interactive
        keeps_repeating: bool = (interactive and self._is_timer_repeating()
                                 and not needs_input_gap(self._frame_cost))
        if keeps_repeating:
            return
        # Idle, the first interactive frame (which then starts the repeating
        # timer), or a frame that overran: its next frame waits the input gap.
        self._timer.setSingleShot(True)
        if self._frame_end is None:
            self._timer.start(0)
            return
        due = self._frame_end + frame_gap(self._frame_cost, interactive)
        # Whole milliseconds, rounded up past float noise (a microsecond).
        self._timer.start(max(0, math.ceil((due - perf_counter()) * 1000. - .001)))

    def _present(self):
        if self._pending_resize is not None:
            size, self._pending_resize = self._pending_resize, None
            self._resize_renderer(size)
            if self.renderer is None or self._failed:
                return
        try:
            if self.before_render is not None:
                self.before_render(self.renderer)
            rendered = self.renderer.render(*self.clear_colour, self.draw_list)
            self._frames += int(rendered)
            self.frame_status.emit("Presented" if rendered else f"Frame skipped: {self.renderer.last_error()}")
            if rendered and self._awaiting_present:
                self._awaiting_present = False
                self.first_presented.emit(perf_counter())
            elapsed = monotonic() - self._fps_start
            if elapsed >= 1.0:
                self.frame_rate.emit(self._frames / elapsed)
                self._frames, self._fps_start = 0, monotonic()
        except WindowLostError:
            self._replace_native_window()
        except RendererError as exc:
            if exc.status == -4:
                # A pending device reset prevents parameter updates. Let the
                # frame path reset it, then retry scene binding next frame.
                try:
                    self.renderer.render(*self.clear_colour, [])
                except WindowLostError:
                    self._replace_native_window()
                except Exception as reset_exc:
                    self._fail(reset_exc)
            else:
                self._fail(exc)
        except Exception as exc:
            self._fail(exc)

    def _watch_surface(self):
        handle = self.windowHandle()
        if handle is not None and handle is not self._watched_handle:
            handle.installEventFilter(self._surface_watch)
            handle.screenChanged.connect(self._display_changed)
            self._watched_handle = handle

    def _surface_destroying(self):
        """Qt is about to destroy the HWND: the one device goes first (§2.4)."""
        if self.renderer is not None:
            self.cleanup()

    def _replace_native_window(self):
        """The HWND changed: release the one device, then recreate it on the new
        window; initialize_renderer rebuilds every scene from retained CPU data.
        The cameras are untouched, so the view keeps its pose."""
        self.cleanup()
        self._failed = False
        if self.isVisible():
            self._start_renderer()

    def _check_native_window(self):
        if self._failed or not self.isVisible() or self._hwnd is None:
            return
        if self.renderer is None or int(self.winId()) != self._hwnd:
            self._start_renderer()

    def expect_first_present(self):
        """Arm first_presented for the next successful present (swap readiness)."""
        self._awaiting_present = True

    @property
    def rendering_suspended(self):
        return self._suspended

    def suspend_rendering(self):
        self.cancel_gestures()
        self._suspended = True
        self._timer.stop()

    def resume_rendering(self):
        if self._suspended:
            # Resolve queued chrome/layout changes while resize events still
            # coalesce, before resizing the view and presenting readiness.
            QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        self._suspended = False
        if self.isVisible() and not self._failed:
            self._start_renderer()   # restarts the frame timer; recreates on a new HWND
            if self._pending_resize is not None:
                size, self._pending_resize = self._pending_resize, None
                self._resize_renderer(size)
            self.render()            # present without waiting for the frame timer's phase

    def cancel_gestures(self) -> None:
        self.input.cancel()
        self._mouse = None
        if QWidget.mouseGrabber() is self:
            self.releaseMouse()

    def _fail(self, exc):
        self._failed = True
        self.cleanup()
        self.failed.emit(str(exc))

    def cleanup(self):
        self.cancel_gestures()
        self._timer.stop()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def closeEvent(self, event):
        self.cleanup()
        super().closeEvent(event)

    def event(self, event):
        kind = event.type()
        if kind in _INPUT_EVENTS and getattr(self, "_timer", None) is not None:
            # Hover, the brush outline and tool feedback follow at the interactive rate.
            self.request_frame()
        elif kind == QEvent.Type.DeferredDelete and getattr(self, "_timer", None) is not None:
            self.cleanup()
        elif kind == QEvent.Type.WinIdChange and getattr(self, "_hwnd", None) is not None:
            # Let Qt finish creating the new window before the device is rebuilt.
            call_later(0, self, self._check_native_window)
        elif kind == QEvent.Type.DevicePixelRatioChange and getattr(self, "_timer", None) is not None:
            call_later(0, self, self._display_changed)
        return super().event(event)

# Tools whose left click picks rather than orbits (a drag still orbits).
PICK_TOOLS = ("Select", "Tracks")
CLICK_SLOP = 4  # pixels a click may move and still pick
PASSABILITY_TOOLS = ("Paint passability", "Fill passability")
TRACK_PICK_PIXELS = 12


class D3DTerrainView(D3DView):
    """Land terrain using the game's TerrainRenderBump FXO and editor passes.

    Stroke signals use grid units. The shared router owns navigation and
    tool gesture precedence; the scene consumes a draped brush outline.
    """

    TERRAIN_SURFACE = terrain_surface.D3D    # the chunks' diagonal: overlays on the terrain follow it

    message = Signal(str)
    stroke_started = Signal(float, float, str)
    stroke_moved = Signal(float, float)
    stroke_finished = Signal()
    objects_picked = Signal(object, bool)
    feature_picked = Signal(str, int, int)
    cursor_moved = Signal(float, float)
    @property
    def raw_texture_slots(self):
        if self._model is None or self._model.layers is None:
            return (0,)
        return tuple(map(int, np.unique(self._model.layers)))

    def raw_texture_names(self, model, document):
        terrain = terrain_texture_names(model, document) if model.heights is not None else {}
        return {**terrain, **prim_texture_names(model), **water_texture_names(document),
                **overlay_texture_names()}

    def sky_request(self, document):
        """The dome names the background texture task resolves (pass43)."""
        settings = sky_settings(document)
        return None if settings is None else settings.request

    def object_request(self, model, document, extra_types=()):
        """The object types the background asset task resolves (pass44)."""
        return object_request(model, document, extra_types=extra_types)

    def __init__(self, parent=None):
        # The base constructor can dispatch to this class's overrides.
        self._model = self._document = self._map_camera = None
        self._effects = self._scene = self._prims = self._water = self._sky = self._objects = None
        self._shadows = self._post = self._overlays = None
        self._particles = None
        self._ghost_scene = None
        self._ghost_warm = ()           # an armed prefab's types, drawn once out of sight to warm (X5)
        self._object_overlays = ObjectOverlays()
        self._focus_rings: FocusRings | None = None
        self._feature_overlays = FeatureOverlays()
        self._cinematic_overlays = CinematicOverlays()
        self._zones = ((), -1, False)   # (zones, selected index, visible)
        self._generator_surface = None  # the erosion preview (X10), drawn as an x-ray
        self._drag_preview = {}
        self._pick_memo = None          # (key, (ids, boxes)): pick_object_at's inputs (_pick_boxes)
        self._show_particles = True
        self._particle_assets = None
        self._last_frame = None
        self._water_error = None
        # Overlays (pass48): View Passability / Wireframe, the brush, the
        # selection, the tool and the cursor's terrain point.
        self._passability_on, self._wireframe_on = False, False
        self._obstacles = frozenset()
        self._shields = {}
        self._brush = None
        self._tool = None
        self._selection = ()
        self._track_selection = (-1, -1)
        self._hover = None
        self._painting = False
        self._click = None
        self._show_water = True
        self._show_fog = True
        self._show_objects = True
        self._outside_dim_visible = False
        from ..d3d.quality import GraphicsQuality
        self.graphics_quality = GraphicsQuality()
        self._show_shadows, self._soft_shadows = True, False
        self._heat, self._bloom = True, False
        self._heat_debug = False
        self._show_ranges = False
        self._rings_for, self._rings = None, ()
        self._range_ids = None          # "Selection only" (X8): the selected ids, or None for every object
        self._grid_lines = None         # View > Grid's draped segments (X8)
        self._compass_visible = False   # View > Compass (X8)
        self._reference = None          # the reference image's (rgba, vertices, quads, opacity) (X8)
        self._object_assets = None
        self._uploads_announced = True
        # Maps by generation, not by reference (a replaced document must not
        # stay reachable): the open map's, and the one whose objects' uploads
        # last ran out.
        self._document_generation = 0
        self._uploaded_generation = 0     # no map: nothing arriving
        self._assets_generation = None   # the map the current object assets were delivered for
        self._raw_textures = {}
        self._decals, self._tracks = ((), True, 1.0), ((), True, 1.0)
        self._clock = monotonic()
        super().__init__(parent)
        self.initialize_renderer = self._initialize_scene
        self.before_render = self._sync_frame

    def set_game_data(self, gamedata):
        if self._effects is not None and self._effects.gamedata is gamedata:
            return
        # The device owns scene resources; recreate it when changing mounts so
        # no effects or textures from the previous installation remain bound.
        self.cleanup()
        if self._effects is not None:
            self._effects.changed.disconnect(self._reload_effect)
            self._effects.deleteLater()
        self._effects = EffectLibrary(gamedata, self) if gamedata is not None else None
        if self._effects is not None:
            self._effects.changed.connect(self._reload_effect)
        self._raw_textures = {}
        self._failed = False
        if self.isVisible():
            self._start_renderer()

    def set_document(self, document):
        self._cache_ground_bounds(document)
        if self._scene is not None:
            self._scene.set_document(document)
        if self._prims is not None:
            self._prims.set_document(document)
        if self._water is not None:
            self._water.set_document(document)
        if self._sky is not None:
            self._sky.set_document(document)
        if self._objects is not None:
            self._objects.set_document(document)
        if self._overlays is not None:
            self._overlays.set_document(document)
        if self._particles is not None:
            self._particles.set_document(document)
        if document is self._document:
            return
        self._document = document
        self._document_generation += 1
        # The editor's scene clock starts when a map opens (DECOMPILED
        # FUN_140122400 / FUN_140122e20, pass49): sky, water and clouds.
        self._clock = monotonic()
        self._map_camera = map_camera(document)
        if self._map_camera is not None:
            self.reset_map_camera()
        else:
            self.reset_camera()

    def reset_map_camera(self):
        self._map_camera = map_camera(self._document)
        if self._map_camera is not None:
            self.camera = for_document(replace(self._map_camera), self._document)
        else:
            self.message.emit("The map has no saved camera; using the terrain home view")
            self.reset_camera()

    def set_model(self, model):
        self._heightfield_cache = None
        first = self._model is None
        self._model = model
        if model is None:
            self._model = None
            self._push_brush()
            return
        bounds = mesh_bounds(model)
        self._radius = max(float(np.linalg.norm(bounds[1] - bounds[0])) / 2, 20.0)
        if self._scene is not None:
            self._scene.set_model(model)
        if self._prims is not None:
            self._prims.set_model(model)
        if self._water is not None:
            self._water.set_model(model)
        if self._sky is not None:
            self._sky.set_model(model)
        if self._objects is not None:
            self._objects.set_model(model)
        if self._overlays is not None:
            self._overlays.set_model(model)
        if self._particles is not None:
            self._particles.set_model(model)
        if first and self._map_camera is None:
            self.reset_camera()
        self._push_brush()

    def reset_camera(self):
        pose = for_document(EditorCamera((0, 0, 0), 55, -90, 500), self._document)
        if self._model is not None:
            bounds = mesh_bounds(self._model)
            self._radius = max(float(np.linalg.norm(bounds[1]-bounds[0]))/2, 20.)
            pose = replace(pose, target=bounds.mean(axis=0),
                distance=self._radius/math.sin(math.radians(55)/2)*1.2)
        self.camera = pose

    def set_texture_bytes(self, textures):
        self._raw_textures = dict(textures)
        # Placeholders are drawn while textures load; report fallbacks only for
        # a delivered set, not for the empty set before the background load ends.
        self._textures_delivered = bool(textures)
        self._textures_due = None
        if self._scene is not None:
            self._set_scene_textures()

    def expect_textures(self, seconds=TEXTURES_WAIT_S):
        """A texture load is under way: frames wait up to ``seconds`` for it
        before building the terrain with placeholders. A warm load lands in
        0.2 s, and building the chunks twice (placeholders, then the delivered
        textures, each with a whole water bake) cost the GUI thread 0.4 s more
        than waiting. 0 (or a delivery) ends the wait."""
        delivered = getattr(self, "_textures_delivered", False)
        self._textures_due = None if seconds <= 0 or delivered else perf_counter() + seconds

    def waiting_for_textures(self):
        due = self._textures_due
        if due is None:
            return False
        if getattr(self, "_textures_delivered", False) or perf_counter() >= due:
            self._textures_due = None
            return False
        return True

    def _set_scene_textures(self):
        terrain = {k: v for k, v in self._raw_textures.items()
                   if not is_prim_texture_key(k) and not is_water_texture_key(k) and not is_sky_texture_key(k)
                   and not is_overlay_texture_key(k)}
        self._scene.set_texture_bytes(terrain)
        if self._sky is not None:
            self._sky.set_texture_bytes(self._raw_textures)
        if self._prims is not None:
            self._prims.set_texture_bytes(self._raw_textures)
        if self._water is not None:
            self._water.set_texture_bytes(self._raw_textures)
        if self._overlays is not None:
            self._overlays.set_texture_bytes(self._raw_textures)
        if self._objects is not None:
            # TerrainMesh-phase objects sample the terrain's cloud texture (pass50).
            self._objects.set_cloud_texture(self._raw_textures.get("cloud"))

    def set_textures(self, slot_images):
        # The native path consumes original DDS/TGA bytes.
        if not slot_images:
            self.set_texture_bytes({})

    def set_features(self, rgba, origin_world_xy=None, world_per_pixel=None, opacity=1.0,
                     *, multiply=None, additive=None):
        # The baked decal raster belongs to the GL view; decals draw as prims here.
        pass

    def set_decals(self, decals, visible=True, opacity=1.0):
        self._decals = (tuple(decals or ()), visible, opacity)
        if self._prims is not None:
            self._prims.set_decals(*self._decals)

    def set_tracks(self, tracks, textures=None, visible=True, opacity=1.0):
        # Track textures arrive as raw bytes through set_texture_bytes.
        self._tracks = (tuple(tracks or ()), visible, opacity)
        if self._prims is not None:
            self._prims.set_tracks(*self._tracks)

    @property
    def tracks_visible(self) -> bool:
        _tracks, visible, opacity = self._tracks
        return visible and opacity > 0

    def set_show_water(self, show):
        """The Layers dock's Water toggle (the editor's View Water)."""
        self._show_water = bool(show)
        if self._water is not None:
            self._water.set_visible(self._show_water)
        if self._particles is not None:
            # The editor's water flag also takes the water plane out of the
            # particles' ground test (DECOMPILED, pass53 section 14).
            self._particles.set_water_visible(self._show_water)

    def set_show_fog(self, show):
        """The Layers dock's Fog toggle (the editor's View Fog, on): off turns
        the environment's distance fog off for the frame (DECOMPILED
        FUN_140073770 / FUN_1401c69d0; OBSERVED trace_fogoff, pass49)."""
        self._show_fog = bool(show)
        self._push_terrain_overlay()

    def set_overlay(self, rgba, opacity=0.5):
        """The Layers dock's Passability: the editor's View Passability
        overlay, drawn opaque as the editor does (pass48 D1); opacity 0 hides it."""
        self._passability_on = rgba is not None and opacity > 0
        self._push_terrain_overlay()

    def set_wireframe(self, show):
        """The Layers dock's Wireframe (the editor's View Wireframe, off)."""
        self._wireframe_on = bool(show)
        self._push_terrain_overlay()

    @property
    def terrain_overlay_active(self):
        return self._passability_on or self._wireframe_on or self._tool in PASSABILITY_TOOLS

    def set_obstacles(self, cells, shields=None):
        """Object-occupied cells (x, y), which the overlay shows as obstacles,
        and base-shield ring cells {(x, y): passability bits}."""
        self._obstacles = frozenset(cells or ())
        self._shields = dict(shields or {})
        if self._overlays is not None:
            self._overlays.set_obstacles(self._obstacles, self._shields)

    def _is_editor_fog_off(self) -> bool:
        return self._wireframe_on or not self._show_fog

    def _push_terrain_overlay(self):
        # The passability brush shows the overlay as View Passability does
        # (DECOMPILED 0x1400a4520, pass48).
        if self._scene is not None:
            self._scene.set_fog_off(self._is_editor_fog_off())
        if self._overlays is not None:
            self._overlays.set_terrain_overlay(self._passability_on or self._tool in PASSABILITY_TOOLS,
                                               self._wireframe_on)

    def set_brush(self, brush):
        """The active terrain brush (or None): the blob follows the cursor."""
        if self._brush == brush:
            return
        self._brush = brush
        self._push_brush()

    def set_tool(self, tool):
        """The active tool: brush strokes, picking, the Tracks display and the
        boundary (hidden in the Tracks tool, DECOMPILED FUN_140074b00)."""
        self._tool = tool
        self.input.set_effective_tool(tool)
        self._push_tracks()
        self._push_terrain_overlay()
        if self._overlays is not None:
            self._overlays.set_boundary_visible(tool != "Tracks")

    @property
    def hidden_objects(self):
        return getattr(self, "_hidden_objects", frozenset())

    @property
    def draft_hidden_objects(self) -> frozenset[int]:
        return getattr(self, "_draft_hidden_objects", frozenset())

    @property
    def locked_objects(self):
        return getattr(self, "_locked_objects", frozenset())

    def set_locked_objects(self, ids: frozenset[int]):
        """Locked layers' objects (P8-D11): drawn, never picked."""
        self._locked_objects = frozenset(ids)

    def set_hidden_objects(self, ids: frozenset[int]):
        self._hidden_objects = frozenset(ids)
        self._rings_for = None
        if self._objects is not None:
            self._objects.set_hidden_objects(ids)
        if self._particles is not None:
            self._particles.set_hidden_objects(ids | self.draft_hidden_objects)
        self.request_frame()

    def set_draft_hidden_objects(self, ids: frozenset[int]) -> None:
        if ids == self.draft_hidden_objects:
            return
        self._draft_hidden_objects = ids
        self._rings_for = None
        if self._objects is not None:
            self._objects.set_draft_hidden_objects(ids)
        if self._particles is not None:
            self._particles.set_hidden_objects(self.hidden_objects | ids)
        self.request_frame()

    def set_object_overlays(self, overlays: ObjectOverlays):
        if overlays != self._object_overlays:
            self._object_overlays = overlays
            self.request_frame()

    def set_focus_rings(self, rings: FocusRings | None) -> None:
        if self._focus_rings is not rings:
            self._focus_rings = rings
            self.request_frame()

    def set_overlay_style(self, name: str) -> None:
        style: OverlayStyleName = validate_overlay_style(name)
        if style == self._overlay_style:
            return
        self._overlay_style = style
        if self._overlays is not None:
            self._overlays.set_overlay_style(style)
        self._push_tracks()
        self._push_brush()
        self.request_frame()

    def set_outside_dim_visible(self, visible: bool) -> None:
        if visible != self._outside_dim_visible:
            self._outside_dim_visible = visible
            self.request_frame()

    def set_feature_overlays(self, overlays: FeatureOverlays):
        """Decal, track and zone gesture overlays (view state, never document state)."""
        if overlays != self._feature_overlays:
            mirrored = overlays.mirror != self._feature_overlays.mirror
            self._feature_overlays = overlays
            if mirrored:
                self._push_brush()     # the brush outline's mirrored images (W4)
            self.request_frame()

    def set_cinematic_overlays(self, overlays: CinematicOverlays) -> None:
        """The cinematic paths, markers and the dragged marker (Phase 5 M1)."""
        overlays = self.input.refresh_cinematic_hover_overlay(overlays)
        if overlays != self._cinematic_overlays:
            self._cinematic_overlays = overlays
            self.request_frame()

    def set_slope_overlay(self, overlay):
        """The slope heat map (X2): a ``slope_map.SlopeMap`` or None."""
        if overlay is not getattr(self, "_slope_overlay", None):
            self._slope_overlay = overlay
            self.request_frame()

    def set_footprint_overlay(self, overlay):
        """The footprints (X3): a ``footprints.FootprintMap`` or None."""
        if overlay is not getattr(self, "_footprint_overlay", None):
            self._footprint_overlay = overlay
            self.request_frame()

    @property
    def _tint_overlays(self):
        found = self.__dict__.get("_tint_overlay_map")
        if found is None:
            found = self.__dict__["_tint_overlay_map"] = {}
        return found

    def set_tint_overlay(self, key, overlay):
        """A tint of TINT_KEYS (X6, X8, the auto-paint preview of X10): its
        result or None."""
        if overlay is not self._tint_overlays.get(key):
            if overlay is None:
                self._tint_overlays.pop(key, None)
            else:
                self._tint_overlays[key] = overlay
            self.request_frame()

    def set_generator_surface(self, preview):
        """The erosion preview (X10): its surface mesh, built on the worker,
        drawn as the predicted-surface x-ray after the pending shape's; None
        removes it."""
        if preview is not self._generator_surface:
            self._generator_surface = preview
            self.request_frame()

    def set_zones(self, zones, selected=-1, visible=False):
        """AI zones drawn as a cell tint with centre markers; the selected zone
        in magenta. Shown while the zones layer is on or AI Zones is active."""
        state = (tuple(zones or ()), int(selected), bool(visible))
        if state != self._zones:
            self._zones = state
            self.request_frame()

    def set_object_drag_preview(self, positions):
        if positions != self._drag_preview:
            self._drag_preview = dict(positions)
            if self._objects is not None:
                self._objects.set_position_preview(positions)
            self.request_frame()

    @property
    def ghost_draws(self) -> list[tuple[int, ...]]:
        return self._ghost_scene.preview_draws if self._ghost_scene is not None else []

    def warm_ghost_types(self, crcs):
        """Warm the ghost path for ``crcs`` at idle (X5): the GhostScene is
        made now and the next frame places the types far below the map
        through set_ghosts, which builds their draws and loads their
        materials, so the first ghost after arming costs nothing new."""
        from ..d3d.objects_scene import GhostScene
        if self.renderer is None or not crcs:
            return
        if self._ghost_scene is None:
            self._ghost_scene = GhostScene(self.renderer, self._effects)
        self._ghost_warm = tuple((crc, (0.0, 0.0, -1.0e6), 0.0) for crc in crcs)
        self.request_frame()

    def _sync_ghost(self, camera: EditorCamera | LookThroughCamera | TopDownCamera, width: int, height: int) -> None:
        from ..d3d.objects_scene import GhostScene
        from ..d3d.overlays import ghost_list
        ghosts = ghost_list(self._object_overlays)
        if not ghosts and self._ghost_warm and self._object_assets is not None:
            ghosts, self._ghost_warm = self._ghost_warm, ()
        if self._ghost_scene is None and ghosts and self.renderer is not None:
            self._ghost_scene = GhostScene(self.renderer, self._effects)
        scene = self._ghost_scene
        if scene is not None:
            state: ObjectOverlays = self._object_overlays
            has_spline_ghosts: bool = state.spline is not None and bool(state.spline.ghosts)
            has_placement_ghosts: bool = state.ghost is not None or bool(state.mirror_ghosts)
            uses_ghost_opacity: bool = self._overlay_style == "modern" and (has_spline_ghosts or has_placement_ghosts)
            scene.set_opacity(MODERN_STYLE.ghost_opacity_ratio if uses_ghost_opacity else 1.0)
            scene.set_assets(self._object_assets)
            scene.set_lighting(self._objects.lighting if self._objects is not None else None)
            scene.set_ghosts(ghosts)
            scene.sync(camera, width, height)
            scene.sync_preview(width, height)

    def set_selection(self, ids):
        """Selected object ids, highlighted in the editor's way (pass48)."""
        self._selection = tuple(ids or ())

    def set_track_selection(self, index: int = -1, point: int = -1) -> None:
        self._track_selection = (int(index), int(point))
        self.input.sync_track_guides()
        self._push_tracks()

    def _push_tracks(self) -> None:
        if self._prims is not None:
            self._prims.set_track_tool(
                self._tool == "Tracks", *self._track_selection, draw_guides=self._overlay_style == "legacy",
            )

    def _push_brush(self) -> None:
        if self._overlay_style == "modern":
            self.request_frame()
            return
        self._outline = self._brush_paths(self._hover)
        if self._overlays is not None:
            self._overlays.set_brush_outline(self._outline)

    def editing_capabilities(self):
        return frozenset({"pick_terrain", "stroke", "brush_ring", "pick_objects", "pick_tracks",
            "drag_objects", "place_objects", "marquee", "object_overlays", "pick_decals", "decal_overlays",
            "track_overlays", "pick_zones", "zone_overlays", "pick_cinematics", "cinematic_overlays"}) \
            if self.renderer is not None else frozenset()

    def pick_terrain(self, position):
        point = self._terrain_point(position)
        return None if point is None else (float(point[0]/20), float(point[1]/20))

    def pick_object(self, position, additive):
        self._pick_object(position, additive)

    def pick_track(self, position):
        return bool(self._pick_track(position))

    def set_hover(self, point):
        previous = None if self._hover is None else self._hover[:2]
        current = None if point is None else (point[0]*20, point[1]*20)
        if previous == current:
            return
        if point is None or self._model is None or self._model.heights is None:
            self._hover = None
        else:
            from ..terrain import sample_height
            x, y = point[0]*20, point[1]*20
            self._hover = (x, y, sample_height(self._model.heights, x, y))
        self._push_brush()

    def _selection_boxes(self, ids=None, select=False):
        """(centre, extents) per object: the model box placed in the world
        (``select``: the collision box the highlight uses, pass52), else the
        position (extents 0, which the highlight widens to 10)."""
        model = self._model
        if model is None:
            return {}
        wanted = None if ids is None else set(ids)
        boxes = self._objects.object_boxes(wanted, select=select) if self._objects is not None else {}
        out = {}
        hidden: frozenset[int] = self.hidden_objects | self.draft_hidden_objects
        for obj in model.objects or ():
            if obj.objectid in hidden:
                continue
            if wanted is not None and obj.objectid not in wanted:
                continue
            box = boxes.get(obj.objectid)
            out[obj.objectid] = box if box is not None else np.array((self._drag_preview.get(obj.objectid, obj.position), (0., 0., 0.)), dtype=np.float64)
        return out

    # --- picking and tool input ---------------------------------------------

    def _ray(self, position):
        ratio = self.devicePixelRatioF()
        width, height = self._pixel_size()
        return view_ray(self.view_camera, width, height, position.x() * ratio, position.y() * ratio)

    def _terrain_point(self, position):
        if self._model is None or self._model.heights is None:
            return None
        ray = self._ray(position)
        return None if ray is None else pick_terrain(self._heightfield_geometry(), *ray)

    def _brush_active(self):
        return self._brush is not None and self._model is not None and self._model.heights is not None

    def leaveEvent(self, event):
        self.input.leave()
        if not self.input.active():
            self.set_hover(None)
        super().leaveEvent(event)

    def cancel_gestures(self):
        super().cancel_gestures()
        self._painting = False
        self._click = None
        self._hover = None
        self._push_brush()

    def _pick_object(self, position, additive):
        if self._model is None or not self._show_objects:
            return
        hit = self.pick_object_at(position)
        if hit is not None or not additive:
            self.objects_picked.emit([] if hit is None else [hit], additive)

    def _pick_boxes(self):
        """(ids, (n, 2, 3) boxes) of the placed objects a pick may enter:
        not hidden, not locked. Memoised on what they are read from (the
        model and its roster, the objects scene and its draws version, the
        hidden and locked sets), never during a drag preview: a hover on a
        real map otherwise walked every object per move."""
        model, scene = self._model, self._objects
        key = (model, getattr(model, "objects", None), scene, getattr(scene, "boxes_version", None),
               getattr(scene, "_hidden_objects", None), self.hidden_objects, self.draft_hidden_objects,
               self.locked_objects)
        memo = self._pick_memo
        if (not self._drag_preview and memo is not None
                and all(a is b or (type(a) is frozenset and a == b) for a, b in zip(key, memo[0]))):
            return memo[1]
        boxes = self._selection_boxes()
        locked = self.locked_objects
        ids = [oid for oid in boxes if oid not in locked]
        stacked = (np.asarray([boxes[oid] for oid in ids], dtype=np.float64).reshape(-1, 2, 3) if ids
                   else np.zeros((0, 2, 3)))
        self._pick_memo = None if self._drag_preview else (key, (ids, stacked))
        return ids, stacked

    def pick_object_at(self, position):
        """The placed object whose box the ray enters first, else the company
        of the nearest member on the ray (G19: a member pick selects its
        company; a placed object in front of the member wins)."""
        ray = self._ray(position)
        if ray is None or self._model is None or not self._show_objects:
            return
        ids, stacked = self._pick_boxes()
        locked = self.locked_objects
        hit = pick_boxes(*ray, stacked, distance=True) if ids else None
        placed, within = (None, None) if hit is None else (ids[hit[0]], hit[1])
        company = self._objects.member_hit(*ray, within=within) if self._objects is not None else None
        if company is not None and company in locked:
            company = None
        return placed if company is None else company

    def member_anchors(self):
        """(company objectid, position) per drawn member of a visible company:
        the marquee takes a company whose member it encloses (G19)."""
        if self._objects is None or self._model is None or not self._show_objects:
            return []
        return self._objects.member_anchors()

    def _pick_track(self, position):
        """The control point nearest the click on screen, within a few pixels."""
        model = self._model
        if model is None or model.heights is None or not model.tracks or not self._tracks[1]:
            return
        width, height = self._pixel_size()
        _, view, projection = self.view_camera.matrices(width, height)
        transform = np.asarray(view, dtype=np.float64) @ np.asarray(projection, dtype=np.float64)
        ratio = self.devicePixelRatioF()
        click = np.array((position.x() * ratio, position.y() * ratio))
        best = None
        for index, track in enumerate(model.tracks):
            if not track.points:
                continue
            xy = np.asarray([p[:2] for p in track.points], dtype=np.float64)
            rows = np.clip(np.rint(xy[:, 1] / 20).astype(int), 0, model.heights.shape[0] - 1)
            cols = np.clip(np.rint(xy[:, 0] / 20).astype(int), 0, model.heights.shape[1] - 1)
            points = np.c_[xy, model.heights[rows, cols], np.ones(len(xy))] @ transform
            front = points[:, 3] > 0
            w = np.where(front, points[:, 3], 1.0)
            screen = np.c_[(points[:, 0] / w + 1) * width / 2, (1 - points[:, 1] / w) * height / 2]
            distance = np.where(front, np.linalg.norm(screen - click, axis=1), np.inf)
            point = int(np.argmin(distance))
            if distance[point] <= TRACK_PICK_PIXELS * ratio and (best is None or distance[point] < best[0]):
                best = (distance[point], index, point)
        if best is not None:
            self.feature_picked.emit("tracks", best[1], best[2])
            return True
        return False

    def set_show_objects(self, show):
        """The Layers dock's Objects toggle (the editor's Hide Objects, which
        hides every object draw, markers included: pass44)."""
        self._show_objects = bool(show)
        if self._objects is not None:
            self._objects.set_visible(self._show_objects)
        if self._particles is not None:
            # Hide Objects also stops the objects' emitters (pass53).
            self._particles.set_objects_visible(self._show_objects)

    def set_show_particles(self, show):
        """The Layers dock's Particles toggle (on; the editor always draws
        its particles: pass53)."""
        self._show_particles = bool(show)
        if self._particles is not None:
            self._particles.set_visible(self._show_particles)

    def particle_request(self):
        """The particle systems the background task resolves (pass53), or
        None until the object assets and the textures (with the sky domes)
        they come from have arrived."""
        if self._model is None or self._object_assets is None or not getattr(self, "_textures_delivered", False):
            return None
        sky = self._raw_textures.get(SKY_ASSETS_KEY)
        sources = object_sources(self._model, self._object_assets, self.hidden_objects) + sky_sources(
            sky, sky_settings(self._document) if sky is not None else None, self._model.heights)
        return particle_request(sources, weather_scenario_name(self._document))

    def set_particle_assets(self, assets):
        """Particle systems and textures from the background loader."""
        self._particle_assets = assets
        if self._particles is not None:
            self._particles.set_assets(assets)

    def set_show_shadows(self, show, soft=False):
        """The Layers dock's Shadows and Soft shadows toggles (the editor's
        View Shadows, on, and Soft Shadows, off: pass46)."""
        self._show_shadows, self._soft_shadows = bool(show), bool(soft)
        if self._objects is not None:
            self._objects.set_shadows(self._shadows_drawn())
        if self._shadows is not None:
            self._shadows.set_soft(self._soft_shadows)

    def set_post(self, heat=True, bloom=False):
        """The Layers dock's Heat and Bloom toggles (the editor's View Heat,
        on, and Bloom, off: pass47)."""
        self._heat, self._bloom = bool(heat), bool(bloom)
        if self._post is not None:
            self._post.set_heat(self._heat)
            self._post.set_bloom(self._bloom)

    def set_heat_debug(self, on):
        """The Layers dock's Heat debug toggle (the editor's View > Heat
        Distortions > Heat Debug, off: pass51)."""
        self._heat_debug = bool(on)
        if self._post is not None:
            self._post.set_heat_debug(self._heat_debug)
        if self._objects is not None:
            self._objects.set_heat_debug(self._heat_debug)

    def set_show_ranges(self, show):
        """The Layers dock's Object ranges toggle (the editor's View > Show
        Object Ranges, off: pass51)."""
        self._show_ranges = bool(show)

    def set_grid_lines(self, segments):
        """View > Grid (X8): float32 (n, 2, 3) draped segments, or None."""
        if segments is not self._grid_lines:
            self._grid_lines = segments
            self.request_frame()

    def set_reference(self, rgba, vertices, quads, opacity):
        """The reference image (X8): an RGBA texture draped on the terrain
        (reference_image.drape's vertices and quads); ``rgba`` None draws nothing."""
        self._reference = None if rgba is None else (rgba, vertices, quads, float(opacity))
        self.request_frame()

    def set_compass(self, visible):
        """View > Compass (X8): drawn each frame from the frame's matrices."""
        if bool(visible) != self._compass_visible:
            self._compass_visible = bool(visible)
            self.request_frame()

    def set_range_ids(self, ids):
        """Phase 8 X8 "Selection only": rings for ``ids`` only (None: all)."""
        ids = None if ids is None else frozenset(ids)
        if ids != self._range_ids:
            self._range_ids = ids
            self.request_frame()

    def _types(self):
        assets = self._object_assets
        return assets.types if assets is not None else {}

    def _range_rings(self):
        """The rings, rebuilt only when the model or the loaded types change."""
        model = self._model
        if not self._show_ranges or model is None:
            return ()
        hidden: frozenset[int] = self.hidden_objects | self.draft_hidden_objects
        key = (model, self._object_assets, self._range_ids, hidden)
        if self._rings_for is None or any(a is not b for a, b in zip(self._rings_for[:2], key[:2]))                 or self._rings_for[2:] != key[2:]:
            ids = self._range_ids
            self._rings_for, self._rings = key, object_rings(
                tuple(o for o in model.objects if o.objectid not in hidden
                      and (ids is None or o.objectid in ids)), self._types())
        return self._rings

    def _shadows_drawn(self):
        # OBSERVED (trace_space): the editor draws no shadow volumes on space
        # maps (THEORY: the engine's space mode has no shadow phase).
        return self._show_shadows and self._model is not None and self._model.heights is not None

    @property
    def object_assets(self) -> ObjectAssets | None:
        """The object assets last delivered (None before any arrive): Legacy's
        Remove All Teams spawns the members from them."""
        return self._object_assets

    def set_object_assets(self, assets):
        """Object types, ALOs and texture bytes from the background loader."""
        self._object_assets = assets
        self._uploads_announced = assets is None
        if assets is not None:
            self._assets_generation = self._document_generation
        if self._objects is not None:
            self._objects.set_assets(assets)
        if self._particles is not None:
            self._particles.set_object_assets(assets)

    def uploads_pending(self):
        """Materials of the object assets last set still to place or upload."""
        return (self._object_assets is not None and self._objects is not None
                and bool(self._objects.uploads_pending))

    def _announce_uploads(self):
        """objects_uploaded once each time the uploads run out: after the
        assets land, and after an edit's placement and uploads."""
        if self.uploads_pending():
            self._uploads_announced = False
        elif not self._uploads_announced:
            self._uploads_announced = True
            # Only uploads of assets delivered for this map end its arrival:
            # the previous map's, still set after an open, never do.
            self._uploaded_generation = self._assets_generation
            self.objects_uploaded.emit()

    def set_show_light(self, show):
        # Baked bytes are ignored by the game's terrain vertex shader (pass40).
        pass

    def set_graphics_quality(self, quality: GraphicsQuality) -> tuple[int, int] | None:
        if self.graphics_quality == quality:
            if self.renderer is None:
                return None
            levels: QualityLevels = self.renderer.quality_levels()
            return levels.current_shader, levels.current_water
        self.graphics_quality = quality
        if self.renderer is None:
            return None
        levels: tuple[int, int] = self.renderer.set_graphics_quality(quality)
        # Materials cache fixed-function flags and parameter blocks. Recreate those
        # resources together so changing quality cannot reuse a previous technique.
        if self._scene is not None:
            self._particles.close()
            for scene in (self._particles, self._water, self._sky, self._objects, self._prims,
                          self._shadows, self._post, self._overlays, self._scene):
                clear = getattr(scene, "clear", None) or getattr(scene, "close", None)
                if clear is not None:
                    clear()
            self._initialize_scene(self.renderer)
        return levels

    def _initialize_scene(self, renderer):
        renderer.set_graphics_quality(self.graphics_quality)
        if self._effects is None:
            return
        self._scene = TerrainScene(renderer, self._effects)
        self._prims = PrimScene(renderer, self._effects)
        self._water = WaterScene(renderer, self._effects)
        self._sky = SkyScene(renderer, self._effects)
        self._objects = ObjectScene(renderer, self._effects)
        self._shadows = ShadowScene(renderer, self._effects)
        self._shadows.set_soft(self._soft_shadows)
        self._shadows.set_destination_alpha(renderer.back_buffer_alpha)
        self._post = PostScene(renderer, self._effects)
        self._overlays = OverlayScene(renderer, self._effects)
        self._overlays.set_overlay_style(self._overlay_style)
        self._particles = ParticleScene(renderer, self._effects)
        # The systems step on a worker thread; the frame builds their vertices.
        self._particles.set_worker(True)
        self._particles.set_visible(self._show_particles)
        self._particles.set_objects_visible(self._show_objects)
        self._particles.set_water_visible(self._show_water)
        self._particles.set_object_assets(self._object_assets)
        self._particles.set_assets(self._particle_assets)
        self._push_terrain_overlay()
        self._overlays.set_obstacles(self._obstacles, self._shields)
        self._overlays.set_boundary_visible(self._tool != "Tracks")
        self._post.set_heat(self._heat)
        self._post.set_bloom(self._bloom)
        self._post.set_heat_debug(self._heat_debug)
        self._objects.set_heat_debug(self._heat_debug)
        self._water.set_terrain(self._scene)
        self._water.set_sky(self._sky)
        self._water.set_visible(self._show_water)
        self._objects.set_sky(self._sky)
        self._objects.set_visible(self._show_objects)
        self._objects.set_assets(self._object_assets)
        self._objects.set_hidden_objects(self.hidden_objects)
        self._objects.set_draft_hidden_objects(self.draft_hidden_objects)
        self._particles.set_hidden_objects(self.hidden_objects | self.draft_hidden_objects)
        for scene in (self._scene, self._prims, self._water, self._sky, self._objects, self._overlays,
                      self._particles):
            scene.set_document(self._document)
            if self._model is not None:
                scene.set_model(self._model)
        self._objects.set_shadows(self._shadows_drawn())
        self._prims.set_decals(*self._decals)
        self._prims.set_tracks(*self._tracks)
        self._push_tracks()
        self._push_brush()
        self._set_scene_textures()

    def agent_capture_diagnostics(self) -> list[str]:
        diagnostics: list[str] = list(getattr(self, "_reported_failures", ()))
        if self._scene is None or self._model is None:
            diagnostics.append("Scene has not been initialized")
        if not getattr(self, "_textures_delivered", False):
            diagnostics.append("Terrain textures have not been delivered")
        if self._object_assets is None:
            diagnostics.append("Object assets have not been delivered")
        if self._particle_assets is None:
            diagnostics.append("Particle assets have not been delivered")
        if self._objects is not None and self._objects.uploads_pending:
            diagnostics.append("Object material uploads are pending")
        return diagnostics

    def _sync_frame(self, renderer):
        """The frame's scene work, during which the particle worker waits
        (it runs while the device draws and the event loop idles)."""
        particles = self._particles
        start = perf_counter()
        if particles is not None:
            particles.frame_begin()
        try:
            self._sync_scene(renderer)
        finally:
            if particles is not None:
                particles.frame_end(self.next_frame_due(start))

    def _sync_scene(self, renderer: Renderer, *, advance_particles: bool = True) -> None:
        if self.waiting_for_textures():
            # Clear-colour frames until the textures land or the wait runs
            # out (expect_textures): no placeholder terrain to build twice.
            self.draw_list = []
            return
        if self._scene is not None:
            # One camera and size for the whole frame (view_camera copies the pose).
            camera, size = self.view_camera, self._pixel_size()
            self._scene.sync(camera, *size, monotonic() - self._clock)
            prim_failures = []
            if self._prims is not None:
                try:
                    self._prims.set_lighting(self._scene.lighting)
                    self._prims.sync(camera, *size, monotonic() - self._clock)
                    prim_failures = self._prims.failures
                except RendererError as exc:
                    if getattr(self, "_agent_capture", False):
                        raise
                    if exc.status == -4:
                        raise  # a pending reset: render() resets and retries
                    prim_failures = [f"Decals and tracks not drawn: {exc}"]
                except Exception as exc:
                    if getattr(self, "_agent_capture", False):
                        raise
                    # Terrain keeps rendering; the prims keep their last good draws.
                    prim_failures = [f"Decals and tracks not drawn: {exc}"]
            sky_failures = self._sync_sky(camera, size)
            object_failures = self._sync_objects(camera, size)
            water_failures = self._sync_water(camera, size)
            post_failures = self._sync_post(size)
            overlay_failures = self._sync_overlays(camera, size)
            particle_failures = self._sync_particles(camera, size, advance=advance_particles)
            self.draw_list = self._scene_draws()
            delivered = getattr(self, "_textures_delivered", False)
            failures = (tuple(self._scene.failures + prim_failures + sky_failures + water_failures + post_failures
                              + overlay_failures)
                        if delivered else ())
            if self._object_assets is not None:
                failures += tuple(object_failures)
            if self._particle_assets is not None:
                failures += tuple(particle_failures)
            if failures != getattr(self, "_reported_failures", ()):
                self._reported_failures = failures
                if failures:
                    self.message.emit("; ".join(failures))

    def _frame_inputs(self, camera, size):
        return (self.view_camera if camera is None else camera), (self._pixel_size() if size is None else size)

    def _sync_sky(self, camera=None, size=None):
        """Bind the sky domes and the map's clear colour; failures never stop the terrain."""
        if self._sky is None:
            return []
        if getattr(self, "_capture_leaves_out_sky", False):
            return []  # nothing of the sky is drawn, and the capture's clear colour is fixed
        camera, size = self._frame_inputs(camera, size)
        try:
            # Land shares the terrain's lighting; space (no terrain) reads its own,
            # never the previous map's.
            has_terrain = self._model is not None and self._model.heights is not None
            self._sky.set_lighting(self._scene.lighting if has_terrain else None)
            self._sky.sync(camera, *size, monotonic() - self._clock)
            self.clear_colour = self._sky.clear_colour or DEFAULT_CLEAR
            return list(self._sky.failures)
        except RendererError as exc:
            if getattr(self, "_agent_capture", False):
                raise
            if exc.status == -4:
                raise  # a pending reset: render() resets and retries
            error = exc
        except Exception as exc:
            if getattr(self, "_agent_capture", False):
                raise
            error = exc
        return [f"Sky not drawn: {error}"]

    def _sync_objects(self, camera=None, size=None):
        """Upload pending object materials and bind the visible objects;
        failures never stop the terrain."""
        if self._objects is None:
            return []
        camera, size = self._frame_inputs(camera, size)
        try:
            has_terrain = self._model is not None and self._model.heights is not None
            self._objects.set_lighting(self._scene.lighting if has_terrain else None)
            self._objects.set_shadows(self._shadows_drawn())
            # A newly opened map's objects upload faster until they first
            # run out; an edit's new materials keep the per-frame budget.
            arriving = self._object_assets is not None and self._uploaded_generation != self._document_generation
            if arriving:
                self._objects.sync(camera, *size, monotonic() - self._clock, budget=ARRIVAL_UPLOAD_BUDGET)
            else:
                self._objects.sync(camera, *size, monotonic() - self._clock)
            self._announce_uploads()
            return list(self._objects.status) + self._sync_shadows()
        except WindowLostError:
            raise  # target rendering lost the HWND; render() recreates the device
        except RendererError as exc:
            if getattr(self, "_agent_capture", False):
                raise
            if exc.status == -4:
                raise  # a pending reset: render() resets and retries
            error = exc
        except Exception as exc:
            if getattr(self, "_agent_capture", False):
                raise
            error = exc
        return [f"Objects not drawn: {error}"]

    def _sync_shadows(self):
        """Load the darken pass; its failures leave the volumes undarkened."""
        if self._shadows is None or not self._shadows_drawn():
            return []
        try:
            self._shadows.set_lighting(self._scene.lighting)
            self._shadows.sync()
            return list(self._shadows.failures)
        except RendererError as exc:
            if getattr(self, "_agent_capture", False):
                raise
            if exc.status == -4:
                raise  # a pending reset: render() resets and retries
            return [f"Shadows not drawn: {exc}"]
        except Exception as exc:
            if getattr(self, "_agent_capture", False):
                raise
            return [f"Shadows not drawn: {exc}"]

    def _sync_post(self, size=None):
        """Heat and bloom (pass47); failures leave the frame without them."""
        if self._post is None:
            return []
        size = self._pixel_size() if size is None else size
        try:
            has_terrain = self._model is not None and self._model.heights is not None
            self._post.set_lighting(self._scene.lighting if has_terrain else self._sky_lighting())
            self._post.sync(*size)
            return list(self._post.failures)
        except RendererError as exc:
            if getattr(self, "_agent_capture", False):
                raise
            if exc.status == -4:
                raise  # a pending reset: render() resets and retries
            return [f"Heat and bloom not drawn: {exc}"]
        except Exception as exc:
            if getattr(self, "_agent_capture", False):
                raise
            return [f"Heat and bloom not drawn: {exc}"]

    def _sync_overlays(
        self,
        camera: EditorCamera | LookThroughCamera | TopDownCamera | None = None,
        size: tuple[int, int] | None = None,
    ) -> list[str]:
        """Passability, wireframe, brush, selection and boundary (pass48);
        failures leave the frame without them (the terrain draws instead)."""
        if self._overlays is None:
            return []
        camera, size = self._frame_inputs(camera, size)
        try:
            has_terrain = self._model is not None and self._model.heights is not None
            self._overlays.set_lighting(self._scene.lighting if has_terrain else self._sky_lighting())
            uses_legacy_selection: bool = self._overlay_style == "legacy"
            shows_selection: bool = bool(self._selection) and (uses_legacy_selection or self._show_objects)
            boxes = self._selection_boxes(self._selection, select=uses_legacy_selection) if shows_selection else {}
            select = (select_boxes(self._model.objects, self._types(), self._selection)
                      if self._selection and self._model is not None else {})
            self._overlays.set_selection([(*boxes[oid], select.get(oid, 0.))
                                          for oid in self._selection if oid in boxes])
            self._overlays.set_ranges(self._range_rings())
            self._sync_ghost(camera, *size)
            show_focus = self._show_objects and getattr(self, "_capture_size", None) is None
            self._overlays.set_object_overlays(self._object_overlays, self.devicePixelRatioF(),
                                               ghost_marker=not bool(self.ghost_draws),
                                               focus_rings=self._focus_rings if show_focus else None)
            self._overlays.set_modern_brush(self._hover, self._brush, self._feature_overlays.mirror)
            self._overlays.set_outside_dim_visible(self._outside_dim_visible)
            features: FeatureOverlays = self._feature_overlays
            if self.overlay_style == "modern" and not self.tracks_visible:
                features = replace(features, selected_track=None, track_active_index=None, track_drag=None)
            self._overlays.set_feature_overlays(features)
            self._overlays.set_cinematic_overlays(self._cinematic_overlays)
            self._overlays.set_zones(*self._zones)
            self._overlays.set_slope(getattr(self, "_slope_overlay", None))
            self._overlays.set_footprints(getattr(self, "_footprint_overlay", None))
            for key in TINT_KEYS:
                self._overlays.set_tint(key, self._tint_overlays.get(key))
            self._overlays.set_generator_surface(self._generator_surface)
            self._overlays.set_grid_lines(self._grid_lines)
            self._overlays.set_reference(self._reference)
            self._overlays.set_compass(self._compass_visible)
            self._overlays.sync(camera, *size)
            return list(self._overlays.failures)
        except RendererError as exc:
            if getattr(self, "_agent_capture", False):
                raise
            if exc.status == -4:
                raise  # a pending reset: render() resets and retries
            return [f"Overlays not drawn: {exc}"]
        except Exception as exc:
            if getattr(self, "_agent_capture", False):
                raise
            return [f"Overlays not drawn: {exc}"]

    def _sync_particles(self, camera: EditorCamera | LookThroughCamera | None = None,
                        size: tuple[int, int] | None = None, *, advance: bool = True) -> list[str]:
        """Advance the particle systems by the frame time and record their
        draws (pass53); failures leave the frame without them."""
        if self._particles is None:
            return []
        if getattr(self, "_capture_leaves_out_particles", False):
            # The particle code assumes a perspective camera (forward/right/up), which
            # the preview's TopDownCamera lacks; its draws are left out anyway.
            return []
        camera, size = self._frame_inputs(camera, size)
        elapsed_seconds = 0.0
        if advance:
            now_seconds: float = monotonic()
            elapsed_seconds = 0.0 if self._last_frame is None else now_seconds - self._last_frame
            self._last_frame = now_seconds
        if not advance:
            if getattr(self, "_agent_game_capture", False):
                markers: frozenset[int] = editor_marker_ids(self._model, self._object_assets)
                self._particles.rebind_retained(camera, *size, hidden_objects=markers)
            else:
                self._particles.rebind_retained(camera, *size)
            return list(self._particles.failures)

        try:
            has_terrain = self._model is not None and self._model.heights is not None
            self._particles.set_lighting(self._scene.lighting if has_terrain else self._sky_lighting())
            self._particles.set_sky_assets(self._raw_textures.get(SKY_ASSETS_KEY),
                                           getattr(self._sky, "settings", None) if self._sky is not None else None)
            self._particles.sync(camera, *size, elapsed_seconds)
            return list(self._particles.failures)
        except RendererError as exc:
            if getattr(self, "_agent_capture", False):
                raise
            if exc.status == -4:
                raise  # a pending reset: render() resets and retries
            return [f"Particles not drawn: {exc}"]
        except Exception as exc:
            if getattr(self, "_agent_capture", False):
                raise
            return [f"Particles not drawn: {exc}"]

    def _sky_lighting(self):
        return getattr(self._sky, "lighting", None) if self._sky is not None else None

    def _sync_water(self, camera=None, size=None):
        """Render the water's targets and bind its constants; failures never stop the terrain."""
        if self._water is None:
            return []
        camera, size = self._frame_inputs(camera, size)
        try:
            self._water.set_lighting(self._scene.lighting)
            self._water.sync(camera, *size, monotonic() - self._clock)
            if self._water.suspended and self._water_error is not None:
                return [f"Water not drawn: {self._water_error}"]
            self._water_error = None
            return list(self._water.failures)
        except WindowLostError:
            raise  # target rendering lost the HWND; render() recreates the device
        except RendererError as exc:
            if getattr(self, "_agent_capture", False):
                raise
            if exc.status == -4:
                raise  # a pending reset: render() resets and retries
            self._water_error = exc
        except Exception as exc:
            if getattr(self, "_agent_capture", False):
                raise
            self._water_error = exc
        self._water.suspend()
        return [f"Water not drawn: {self._water_error}"]

    def _scene_draws(self, *, editing: bool = True) -> list[tuple[int, ...]]:
        # ``editing`` False (a capture frame, Decision 8) leaves out the editing
        # overlays: brush, zone tint, selection, ghosts, boundary, object,
        # feature and cinematic lines; the presented game view remains.
        # Background sky and objects, then a depth-only clear (pass44), terrain,
        # the prims in the editor's order (pass41), opaque objects (pass44), the
        # opaque sky, shadow volumes and their darken pass (pass46), water
        # (pass42) and water tracks (pass49), the transparent sky (pass43) and transparent objects, then
        # the scene copy, heat phase and composite, and bloom (pass47).
        # Overlays (pass48): View Passability or Wireframe replace the terrain
        # passes; the brush blob follows the prims, the selection highlight the
        # transparent objects, and the boundary lines close the frame.
        sky, objects, particles = self._sky, self._objects, self._particles
        if getattr(self, "_capture_leaves_out_sky", False):
            sky = None
        if getattr(self, "_capture_leaves_out_particles", False):
            particles = None
        overlays = self._overlays if editing else None
        background = ((objects.background_draws if objects is not None else [])
                      + (particles.background_draws if particles is not None else []))
        transparent = (objects.transparent_draws, objects.transparent_distances) if objects is not None else ([], [])
        heat = (objects.heat_draws, objects.heat_distances) if objects is not None else ([], [])
        if particles is not None:
            # Particles sort with the transparent (and heat) objects far to near (pass53).
            transparent = (merge_far_first(*transparent, particles.transparent_draws,
                                           particles.transparent_distances), None)
            heat = (merge_far_first(*heat, particles.heat_draws, particles.heat_distances), None)
        volumes = objects.shadow_draws if objects is not None else []
        overlay_terrain = overlays.terrain_draws if overlays is not None else []
        prim_draws: list[tuple] = self._prims.draws if self._prims is not None else []
        water_track_draws: list[tuple] = self._prims.water_track_draws if self._prims is not None and self._show_water else []
        if getattr(self, "_agent_game_capture", False):
            # Track guides share the prim pass with ribbons, including water tracks.
            # Filter draw commands so a review never rebuilds or alters the editor's retained prims.
            prim_draws = [draw for draw in prim_draws
                          if len(draw) <= DRAW_TOPOLOGY_INDEX or draw[DRAW_TOPOLOGY_INDEX] != TOPOLOGY_LINES]
            water_track_draws = [draw for draw in water_track_draws if draw[DRAW_TOPOLOGY_INDEX] != TOPOLOGY_LINES]
        post_draws: list[tuple[int, ...]] = self._post.draws(heat[0]) if self._post is not None else []
        overlay_draws: list[tuple[int, ...]] = []
        if overlays is not None:
            object_draws: list[tuple[int, ...]] = overlays.object_draws
            world_draws: list[tuple[int, ...]] = [draw for draw in object_draws if draw[DRAW_TOPOLOGY_INDEX] != TOPOLOGY_SCREEN]
            screen_draws: list[tuple[int, ...]] = [draw for draw in object_draws if draw[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_SCREEN]
            overlay_draws = (
                overlays.boundary_draws
                + world_draws
                + overlays.feature_draws
                + overlays.ground_screen_draws
                + screen_draws
                + overlays.compass_draws
            )
        return ((sky.background_draws if sky is not None else [])
                + (background + [CLEAR_DEPTH_DRAW] if background else [])
                + (overlay_terrain or self._scene.draws)
                + (overlays.outside_dim_draws if overlays is not None and editing else [])
                + prim_draws
                + (overlays.reference_draws if overlays is not None else [])
                + (overlays.brush_draws if overlays is not None else [])
                + (overlays.zone_draws if overlays is not None else [])
                + (overlays.grid_draws if overlays is not None else [])
                + (objects.opaque_draws if objects is not None else [])
                + (objects.silhouette_draws if objects is not None else [])
                + (sky.opaque_draws if sky is not None else [])
                + volumes + (self._shadows.draws(volumes) if self._shadows is not None else [])
                + (self._water.draws if self._water is not None else [])
                + water_track_draws
                + (sky.transparent_draws if sky is not None else [])
                + transparent[0]
                + (overlays.selection_draws if overlays is not None else [])
                + post_draws
                + (self.ghost_draws if editing else [])
                + overlay_draws)

    def _reload_effect(self, name):
        prim_names = self._prims.effect_names if self._prims is not None else ()
        water_names = self._water.effect_names if self._water is not None else ()
        sky_names = self._sky.effect_names if self._sky is not None else ()
        object_names = self._objects.effect_names if self._objects is not None else ()
        shadow_names = self._shadows.effect_names if self._shadows is not None else ()
        post_names = self._post.effect_names if self._post is not None else ()
        if self._particles is not None and name in self._particles.effect_names:
            try:
                self._particles.reload_effect(name)  # drawn with it from the next frame
            except Exception as exc:
                self.message.emit(f"Effect reload failed; keeping previous {name}: {exc}")
        if self._overlays is not None and name in self._overlays.effect_names:
            self._overlays.reload_effect(name)  # reloaded on the next frame
            if name not in (prim_names + water_names + sky_names + object_names + shadow_names + post_names):
                self.message.emit(f"Reloading game effect: {name}")
                return
        if self._scene is None or (name != TERRAIN_EFFECT and name not in
                                   prim_names + water_names + sky_names + object_names + shadow_names
                                   + post_names):
            return
        try:
            if name in post_names:
                self._post.reload_effect(name)  # targets and blocks follow on the next frame
                if name not in prim_names + water_names + sky_names + object_names + shadow_names:
                    self.message.emit(f"Reloading game effect: {name}")
                    return
            if name in shadow_names:
                self._shadows.reload_effect(name)
                if name not in prim_names + water_names + sky_names + object_names and name != TERRAIN_EFFECT:
                    self.draw_list = self._scene_draws()
                    self.message.emit(f"Reloaded game effect: {name}")
                    return
            if name in object_names:
                self._objects.reload_effect(name)  # re-uploaded over the next frames
                if name not in prim_names + water_names + sky_names and name != TERRAIN_EFFECT:
                    self.message.emit(f"Reloading game effect: {name}")
                    return
            if name in sky_names:
                self._sky.reload_effect(name)  # rebuilt on the next frame
                if name not in prim_names + water_names and name != TERRAIN_EFFECT:
                    self.message.emit(f"Reloading game effect: {name}")
                    return
            if name == TERRAIN_EFFECT:
                self._scene.reload_effect(name)
            elif name in water_names:
                self._water.reload_effect(name)
            else:
                self._prims.reload_effect(name)
            self.draw_list = self._scene_draws()
            self.message.emit(f"Reloaded game effect: {name}")
        except Exception as exc:
            # Failed edits keep the last usable effect and the existing scene.
            self.message.emit(f"Effect reload failed; keeping previous {name}: {exc}")

    def cleanup(self):
        if self._ghost_scene is not None:
            self._ghost_scene.clear()
            self._ghost_scene = None
        super().cleanup()
        self._scene = self._prims = self._water = self._sky = self._objects = self._shadows = None
        self._post = self._overlays = None
        if self._particles is not None:
            self._particles.close()
        self._particles = None
        self.draw_list = []
