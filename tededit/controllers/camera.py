"""Editable orbit state and transient camera modes shared by both shells."""

from __future__ import annotations
from dataclasses import replace
from typing import TYPE_CHECKING
from PySide6.QtCore import Signal

from ..camera_math import game_pose, game_table, overhead, same_pose
from ..d3d.camera import EditorCamera, LookThroughCamera, map_camera, for_document
from ..terrain import sample_height
from .base import ToolController
from .schema import Applicability, Command, Parameter, Setting, StateSource

if TYPE_CHECKING:
    from ..ui.viewport_input import ViewportSurface
    from . import Controllers
    from ..document import MapDocument
    from .tactical import TacticalController


_EDITOR = EditorCamera((0, 0, 0), 55, -90, 500)    # the editor projection's defaults


def _ready(controller: CameraController) -> Applicability:
    return Applicability.when(controller.map_document is not None, "Open a map")


class CameraController(ToolController):
    id = attribute = "camera"
    title = "Camera"
    pose_requested = Signal(object)
    SETTINGS = (Setting("mode", str, "Perspective", "Camera", "Camera", 0,
        state_source=StateSource.VIEW,
        choices=tuple((name, name) for name in ("Perspective", "Overhead", "Game camera"))),)
    COMMANDS = (
        Command("camera.overhead", "Overhead", "overhead", target_document="none", shortcut=("Ctrl+D",),
                availability=_ready),
        Command("camera.home", "Home", "home", target_document="none", shortcut=("Home",), scope="viewport",
                availability=_ready, legacy_alias="Reset Camera"),
        Command("camera.perspective", "Perspective", "perspective", target_document="none",
                availability=_ready),
        Command("camera.game", "Game camera", "game", target_document="none",
                availability=_ready),
        Command("camera.centre_on", "Centre camera", "centre_on", target_document="none",
                parameters=(Parameter("x", float, "X"), Parameter("y", float, "Y")),
                availability=_ready),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._pose = EditorCamera((0, 0, 0), 55, -90, 500)
        self._surface = None
        self._perspective_pose = None
        self._saved = None
        self._held = False
        self._prior_mode = "Perspective"

    def attached(self) -> None:
        settings = getattr(self.host, "settings", None)
        mode = settings.value("view/camera_mode", "Perspective") if settings else "Perspective"
        if mode in ("Perspective", "Overhead"):
            self._values["mode"] = mode

    def current(self) -> EditorCamera:
        return replace(self._pose)

    def configure(self, document: MapDocument | None) -> None:
        self.leaving()
        super().configure(document)
        self._perspective_pose = None
        if document is not None:
            pose = map_camera(document)
            if pose is None:
                from ..terrain import build_mesh
                import math
                import numpy as np
                bounds = build_mesh(document.to_model()).bounds
                radius = max(float(np.linalg.norm(bounds[1]-bounds[0]))/2, 20.)
                pose = for_document(EditorCamera(bounds.mean(axis=0), 55, -90,
                    radius/math.sin(math.radians(55)/2)*1.2), document)
            # A reloaded map starts with its own saved/default Perspective pose,
            # even when the persisted mode initially displays it from overhead.
            self._perspective_pose = replace(pose)
            self.set_pose(overhead(document) if self.get("mode") == "Overhead" else pose)

    def _tactical(self) -> TacticalController:
        """The tactical preview (Decision 8), or None on hubs without it."""
        return getattr(self.hub, "tactical", None)

    def set_pose(self, pose: EditorCamera) -> None:
        if not isinstance(pose, EditorCamera):
            raise TypeError("Editable camera must be an EditorCamera")
        tactical = self._tactical()
        if pose.hor_plus and not (tactical is not None and tactical.active()):
            # A pose retained elsewhere (the 3D upload's restore) never
            # re-applies the tactical camera after an end (M11).
            return
        pose = self._admit(pose)
        if not same_pose(self._pose, pose):
            self._pose = replace(pose)
            self.pose_requested.emit(self.current())

    def _adopt(self, pose: EditorCamera) -> None:
        kept = self._admit(pose)
        self._pose = replace(kept)
        if kept is not pose:
            self.pose_requested.emit(self.current())   # the surface shows the kept pose too

    def _admit(self, pose: EditorCamera) -> EditorCamera:
        """The pose to keep (set_pose and _adopt): the tactical (Hor+) camera
        is the preview's alone (M11). Another command's move ends the
        preview; a Hor+ pose the preview does not own is kept in the
        editor's own projection for the map's kind."""
        tactical = self._tactical()
        if tactical is not None:
            tactical.camera_moved(pose)
        if pose.hor_plus and not (tactical is not None and tactical.owns(pose)):
            return for_document(replace(pose, fov_deg=_EDITOR.fov_deg, near=_EDITOR.near, far=_EDITOR.far,
                                        hor_plus=False), self.map_document)
        return pose

    def attach_surface(self, surface: "ViewportSurface | None") -> None:
        old = self._surface
        if old is surface:
            return
        if old is not None:
            old.orbit_changed.disconnect(self._adopt)
            self.pose_requested.disconnect(self._apply)
        self._surface = surface
        if surface is not None:
            surface.camera = self.current()
            surface.orbit_changed.connect(self._adopt)
            self.pose_requested.connect(self._apply)

    def _apply(self, pose: EditorCamera) -> None:
        if self._surface is not None:
            self._surface.camera = pose
            self._surface.request_frame()

    def navigable(self) -> bool:
        if self._surface is not None and isinstance(self._surface.effective_camera, LookThroughCamera):
            self.report("warning", "Leave cinematic look-through to move the camera")
            return False
        return True

    def _mode(self, mode: str) -> None:
        ToolController.set(self, "mode", mode)
        settings = getattr(self.host, "settings", None)
        if settings is not None:
            settings.setValue("view/camera_mode", mode)

    def set(self, name: str, value: str, *, force: bool = False) -> bool:
        if name == "mode":
            method = {"Perspective": self.perspective, "Overhead": self.overhead, "Game camera": self.game}.get(value)
            return bool(method and method())
        return super().set(name, value, force=force)

    def overhead(self) -> bool:
        if self.map_document is None or not self.navigable():
            return False
        self.leaving()
        if self.get("mode") == "Perspective":
            self._perspective_pose = self.current()
        self.set_pose(overhead(self.map_document))
        self._mode("Overhead")
        return True

    def home(self) -> bool:
        if not self.navigable():
            return False
        self.leaving()
        if self.host is not None:
            self.host._reset_map_camera()
        self._mode("Perspective")
        return True

    def perspective(self) -> bool:
        if not self.navigable():
            return False
        self.leaving()
        if self.get("mode") == "Overhead" and self._perspective_pose is not None:
            self.set_pose(self._perspective_pose)
        self._mode("Perspective")
        return True

    def _enter_game(self) -> None:
        self._saved = self.current()
        self._prior_mode = self.get("mode")
        table = game_table(getattr(self.host, "game_data", None),
                           getattr(self.map_document, "kind", None) == "space")
        self.set_pose(game_pose(self.current(), table))

    def game(self) -> bool:
        if self.get("mode") == "Game camera":
            self.leaving()
            return True
        tactical = self._tactical()
        if tactical is not None:
            tactical.end(True)
        if not self.navigable():
            return False
        if self._saved is None:
            self._enter_game()
        # Latched game camera is transient too; never persist its mode.
        ToolController.set(self, "mode", "Game camera")
        return True

    def hold_game(self, pressed: bool) -> None:
        tactical = self._tactical()
        if tactical is not None and tactical.active():
            return      # Space is inert while the tactical preview is shown
        if pressed:
            # Space is inert while latched; its release must not consume the
            # latch's saved pose or change the user's selected mode.
            if self.get("mode") == "Game camera":
                return
            if not self._held and self.navigable():
                self._held = True
                if self._saved is None:
                    self._enter_game()
        elif self._held:
            self.leaving()

    def leaving(self) -> None:
        tactical = self._tactical()
        if tactical is not None:
            tactical.end(True)
        self._held = False
        if self._saved is not None:
            saved, self._saved = self._saved, None
            self.set_pose(saved)
            ToolController.set(self, "mode", self._prior_mode)

    def close_transients(self) -> None:
        tactical = self._tactical()
        if tactical is not None:
            tactical.end(True, "interface switch")
        self.leaving()
        super().close_transients()

    def centre_on(self, x: float, y: float) -> bool:
        doc = self.map_document
        if doc is None or not self.navigable():
            return False
        import math
        import numpy as np
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        heights = doc.heights
        z = 0.0
        if heights is not None and heights.ndim == 2 and all(heights.shape):
            rows, cols = heights.shape
            x, y = min(max(x, 0), (cols-1)*20), min(max(y, 0), (rows-1)*20)
            # Four bounded samples suffice; never copy/encode the map for navigation.
            gx, gy = x/20, y/20
            ix, iy = int(gx), int(gy)
            right, top = min(ix+1, cols-1), min(iy+1, rows-1)
            samples = np.array([[heights[iy, ix], heights[iy, right]],
                                [heights[top, ix], heights[top, right]]], dtype=float)*doc.height_scale
            if np.isfinite(samples).all():
                u, v = gx-ix, gy-iy
                z = float((1-v)*((1-u)*samples[0, 0]+u*samples[0, 1])+
                          v*((1-u)*samples[1, 0]+u*samples[1, 1]))
        elif doc.kind == "space" and doc.space_extent is not None:
            # A space map's extent is centred on (0, 0) (kernel.space_extent).
            half_w, half_h = doc.space_extent[0] / 2, doc.space_extent[1] / 2
            x, y = min(max(x, -half_w), half_w), min(max(y, -half_h), half_h)
        elif doc.width and doc.height:
            x, y = min(max(x, 0), (doc.width-1)*20), min(max(y, 0), (doc.height-1)*20)
        else:
            return False
        tactical = self._tactical()
        if tactical is not None and tactical.active():
            return tactical.centre_on(x, y)    # the clamped point; the tactical camera samples its own z
        self.set_pose(replace(self.current(), target=(x, y, z)))
        return True
