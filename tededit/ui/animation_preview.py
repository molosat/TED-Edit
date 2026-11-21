"""Animation viewer reuses ObjectScene's materials and member skinning.
No terrain or map state is involved; the dialog owns and releases the device.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QMouseEvent, QPixmap, QWheelEvent
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from ..alo import model_box
from ..d3d.camera import EditorCamera
from ..d3d.members import MemberInstance
from ..d3d.objects import ObjectAssets, member_draws, member_id, model_key
from ..d3d.objects_scene import ObjectScene
from ..gamedata import GameData

PREVIEW_SIZE_PX = 384
DEFAULT_PITCH_DEGREES = 25.
MAX_PITCH_DEGREES = 89.
DEGREES_PER_PIXEL = 1.
FULL_TURN_DEGREES = 360.
INITIAL_DISTANCE_RADII = 5.
MAX_DISTANCE_RADII = 10.
ZOOM_STEP_RATIO = .01
CAMERA_FAR_RADII = 20.


class AnimationScene(ObjectScene):
    def __init__(self, renderer: Any, effects: Any) -> None:
        self.animation: Any = None
        self.frame = 0.
        super().__init__(renderer, effects)

    def _place(self, force: bool | set[int] = False) -> None:
        # Keep preview-specific draws here; ObjectScene owns material upload,
        # skin palettes, sorting and camera transforms just as in the map view.
        if self._assets is None:
            return
        definition: Any = next(iter(self._assets.types.values()))
        member: MemberInstance = MemberInstance(1, definition.name, model_key(definition), "", (0., 0., 0.),
                                                0., definition.scale, self.frame, 0)
        identifier: int = member_id(member)
        draws, _silhouettes = member_draws(member, definition, self._assets, animation=self.animation)
        self._drop_object(identifier)
        self._objects[identifier] = member
        self._draws[identifier] = draws
        self._skipped[identifier] = {}
        self._invalidate(identifier)
        self._queue_missing([identifier])


class AnimationPreview(QLabel):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setMinimumSize(PREVIEW_SIZE_PX, PREVIEW_SIZE_PX)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: white; color: black")
        self.setText("Select a model")
        self.renderer: Any = None
        self.scene: AnimationScene | None = None
        self.device_window: QWidget | None = None
        self.camera: EditorCamera | None = None
        self.radius_world = 1.
        self.yaw_degrees = 0.
        self.pitch_degrees = DEFAULT_PITCH_DEGREES
        self.drag_position: Any = None

    def load_assets(self, game: GameData, assets: ObjectAssets) -> None:
        self.release()
        if QApplication.platformName().lower() != "windows":
            self.setText("Model preview requires the Windows Direct3D renderer")
            return
        from ..d3d.effects import EffectLibrary
        from ..d3d.renderer import Renderer
        definition: Any = next(iter(assets.types.values()))
        bounds: Any = model_box(assets.models[model_key(definition)])
        if bounds is None:
            raise ValueError("Model has no preview bounds")
        low, high = np.asarray(bounds, dtype=float) * definition.scale
        target: np.ndarray = (low + high) * .5
        self.radius_world = max(float(np.linalg.norm(high - low) * .5), 1.)
        self.camera = EditorCamera(target, self.pitch_degrees, self.yaw_degrees,
                                   self.radius_world * INITIAL_DISTANCE_RADII,
                                   far=self.radius_world * CAMERA_FAR_RADII)
        self.device_window = QWidget(self)
        self.device_window.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.renderer = Renderer(int(self.device_window.winId()), PREVIEW_SIZE_PX, PREVIEW_SIZE_PX)
        self.scene = AnimationScene(self.renderer, EffectLibrary(game))
        self.scene.set_assets(replace(assets, factions=(), colour_override=(1., 1., 1., 1.)))
        self.scene.set_shadows(False)

    def show_frame(self, animation: Any, frame: float) -> None:
        if self.scene is None:
            return
        self.scene.animation, self.scene.frame = animation, frame
        self.scene._place(force=True)
        self.scene.sync(self.camera, PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, budget=None)
        draws: list[Any] = self.scene.background_draws + self.scene.opaque_draws + self.scene.transparent_draws
        if not draws:
            raise ValueError("No drawable model materials: " + "; ".join(self.scene.status))
        pixels: np.ndarray = self.renderer.capture(PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, draws, clear=(1., 1., 1.))
        image: QImage = QImage(pixels.data, PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, pixels.strides[0], QImage.Format.Format_RGBA8888)
        self.setPixmap(QPixmap.fromImage(image.copy()))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.drag_position = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.drag_position is None or self.camera is None:
            return
        delta: Any = event.position() - self.drag_position
        self.drag_position = event.position()
        if abs(delta.x()) >= abs(delta.y()):
            self.yaw_degrees = (self.yaw_degrees + delta.x() * DEGREES_PER_PIXEL) % FULL_TURN_DEGREES
        else:
            self.pitch_degrees = max(-MAX_PITCH_DEGREES, min(MAX_PITCH_DEGREES,
                                    self.pitch_degrees + delta.y() * DEGREES_PER_PIXEL))
        self.camera.yaw_deg, self.camera.pitch_deg = self.yaw_degrees, self.pitch_degrees
        self.show_frame(self.scene.animation, self.scene.frame)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.drag_position = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.camera is None:
            return
        direction: int = 1 if event.angleDelta().y() > 0 else -1
        step_world: float = self.radius_world * (MAX_DISTANCE_RADII - 1) * ZOOM_STEP_RATIO
        self.camera.distance = max(self.radius_world, min(self.radius_world * MAX_DISTANCE_RADII,
                                   self.camera.distance - direction * step_world))
        self.show_frame(self.scene.animation, self.scene.frame)

    def release(self) -> None:
        self.camera = None
        self.drag_position = None
        self.clear()
        if self.scene is not None:
            self.scene.clear()
            self.scene = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.device_window is not None:
            self.device_window.deleteLater()
            self.device_window = None
