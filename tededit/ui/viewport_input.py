"""Shared viewport contract, camera notifications and registry-driven input."""
import math
from dataclasses import replace
from time import monotonic
from typing import Protocol, TYPE_CHECKING, Sequence, Mapping

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer

from .. import camera_math
from ..d3d.camera import EditorCamera, LookThroughCamera, for_document

if TYPE_CHECKING:
    from ..brushes import Brush
    from ..document import MapDocument
    from ..model import MapModel
    from ..cinematic_eval import CinematicSample


class ViewportSurface(Protocol):
    camera: EditorCamera
    @property
    def effective_camera(self) -> EditorCamera | LookThroughCamera: ...
    def view_size(self) -> tuple[int, int]: ...
    def pick_terrain(self, pos) -> tuple[float, float] | None: ...
    hidden_objects: frozenset[int]
    def set_hidden_objects(self, ids: frozenset[int]) -> None: ...
    def pick_object(self, pos, additive: bool) -> None: ...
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
    def editing_capabilities(self) -> frozenset[str]: ...
    def cancel_gestures(self) -> None: ...
    def cleanup(self) -> None: ...
    def suspend_rendering(self) -> None: ...
    def resume_rendering(self) -> None: ...
    def expect_first_present(self) -> None: ...


class CameraSurface:
    """One orbit/effective camera implementation for the two widget adapters."""
    def _heightfield_geometry(self):
        from ..terrain import HeightfieldGeometry
        heights = self._model.heights if self._model is not None else None
        cached = getattr(self, "_heightfield_cache", None)
        if cached is None or cached.heights is not heights:
            cached = self._heightfield_cache = HeightfieldGeometry(heights)
        return cached

    def _brush_paths(self, centre):
        from ..brush_outline import brush_outline
        geometry = self._heightfield_geometry()
        key = (geometry, None if centre is None else tuple(centre[:2]), self._brush)
        if key != getattr(self, "_outline_key", None):
            self._outline_key = key
            self._cached_outline = brush_outline(geometry, key[1], self._brush) if centre is not None else ()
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
                self.input.focus_out()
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
        self._start = self._last = None
        self._stroke = False
        self._keys = set()
        self._ctrl = False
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

    def bind_controllers(self, controllers):
        if self.controllers is controllers:
            return
        if self.controllers is not None:
            self.focus_out()
            self.controllers.session_controller.changed.disconnect(self._session_changed)
        self.controllers = controllers
        controllers.session_controller.changed.connect(self._session_changed)

    @property
    def effective_tool(self):
        return self._effective_tool

    def set_effective_tool(self, tool):
        if tool != self._effective_tool:
            self.focus_out()
            self._effective_tool = tool
            self.surface.set_hover(None)
        self._cursor()

    def _session_changed(self, name):
        if name == "tool":
            self.focus_out()

    def _lookup(self, event, trigger="pointer", button=None, key=None):
        mods = event.modifiers()
        self._ctrl = bool(mods & Qt.ControlModifier)
        modifiers = frozenset(name for name, mask in (("Ctrl", Qt.ControlModifier),
            ("Shift", Qt.ShiftModifier), ("Alt", Qt.AltModifier)) if mods & mask)
        buttons = frozenset(({Qt.LeftButton: "LMB", Qt.MiddleButton: "MMB", Qt.RightButton: "RMB"}[button],)) if button else frozenset()
        return self.controllers.registry.lookup_gesture(tool=self.effective_tool, trigger=trigger,
            buttons=buttons, key=key, modifiers=modifiers, scope="viewport",
            mode=self.controllers.objects.get("mode") if self.effective_tool in ("Select", "Place") else None)

    def _camera_allowed(self):
        if isinstance(self.surface.effective_camera, LookThroughCamera):
            self.controllers.camera.report("warning", "Leave cinematic look-through to move the camera")
            return False
        return True

    def _focused(self):
        # QObject test surfaces have no widget focus; widgets must own it.
        has_focus = getattr(self.surface, "hasFocus", None)
        return has_focus is None or has_focus()

    def _camera(self, pose):
        self.surface.camera = pose
        self.surface.request_frame()

    def press(self, event):
        if not self._focused():
            event.ignore()
            return
        if self._button is not None:
            self._finish()
        button = event.button()
        if button not in (Qt.LeftButton, Qt.MiddleButton, Qt.RightButton):
            return
        self._button = button
        self._start = self._last = event.position()
        entry = self._lookup(event, button=button)
        operation = entry.operation_id if entry else ""
        if operation.startswith("camera."):
            self.surface.set_hover(None)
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
        self._cursor(operation == "camera.pan")
        event.accept()

    def move(self, event):
        entry = self._lookup(event, button=self._button) if self._button is not None else None
        operation = entry.operation_id if entry else ""
        navigating = not self._stroke and (operation.startswith("camera.") or bool(self._keys))
        point = (self.surface.pick_terrain(event.position())
                 if self.effective_tool is not None and not navigating else None)
        self.surface.set_hover(point)
        if point is not None:
            self.surface.cursor_moved.emit(*point)
        self.controllers.strokes.set_modifier(bool(event.modifiers() & Qt.ControlModifier))
        if self._stroke:
            if point is not None:
                self.surface.stroke_moved.emit(*point)
        elif self._button is not None and self._last is not None:
            delta = event.position()-self._last
            if operation.startswith("camera.") and self._camera_allowed():
                pose = self.surface.camera
                if operation == "camera.pan":
                    pose = camera_math.pan(pose, delta.x(), delta.y(), self.surface.view_size()[0])
                else:
                    pose = camera_math.orbit(pose, delta.x(), delta.y())
                self._camera(pose)
            self._cursor(operation == "camera.pan")
        self._last = event.position()
        event.accept()

    def release(self, event):
        if event.button() != self._button:
            return
        if not self._stroke and self._start is not None and (event.position()-self._start).manhattanLength() <= 4:
            entry = self._lookup(event, button=self._button)
            if entry and entry.operation_id == "objects.pick":
                self.surface.pick_object(event.position(), bool(event.modifiers() & Qt.ControlModifier))
            elif entry and entry.operation_id == "tracks.pick":
                self.surface.pick_track(event.position())
        self._finish()
        event.accept()

    def _finish(self):
        stroke, self._stroke = self._stroke, False
        self.hold_timer.stop()
        self._button = self._start = self._last = None
        if stroke:
            self.surface.stroke_finished.emit()
        self._cursor()

    def _hold(self):
        now = monotonic()
        elapsed = (now-self._hold_time)*1000
        self._hold_time = now
        self.controllers.strokes.hold(elapsed)

    def wheel(self, event):
        if not self._focused():
            event.ignore()
            return
        entry = self._lookup(event, "wheel")
        notches = event.angleDelta().y()/120
        if entry and notches:
            if entry.operation_id == "objects.cycle_placement":
                self.surface.cycle_placement.emit(1 if notches > 0 else -1)
            elif self._camera_allowed():
                self._camera(camera_math.zoom(self.surface.camera, notches))
        event.accept()

    def key_press(self, event):
        if not self._focused():
            return False
        if event.isAutoRepeat():
            return event.key() in self._keys
        key = event.key()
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
        pose = self.surface.camera
        for key, name in ((Qt.Key_Left, "Left"), (Qt.Key_Right, "Right"), (Qt.Key_Up, "Up"), (Qt.Key_Down, "Down")):
            if key in self._keys:
                pose = camera_math.arrow(pose, name, self._ctrl, elapsed)
        self._camera(pose)

    def _cursor(self, pan=False):
        if hasattr(self.surface, "setCursor"):
            from ..controllers.terrain import family_of
            self.surface.setCursor(Qt.SizeAllCursor if pan else Qt.CrossCursor if family_of(self.effective_tool) else Qt.ArrowCursor)

    def focus_out(self):
        self._finish()
        self._keys.clear()
        self._ctrl = False
        self.arrow_timer.stop()
        self.controllers.strokes.set_modifier(False)
        self.controllers.camera.hold_game(False)

    cancel = focus_out

    def active(self):
        return self._button is not None or self._stroke

    def held_keys(self):
        return frozenset(self._keys)
