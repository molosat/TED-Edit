"""The main window's controllers (the design notes recorded test results).

One controller per tool, one for Events and one for the session. The hub
builds them in CONTROLLER_CLASSES order, registers their schema entries and
holds what they share: the raster window a running edit touches (read by the
main window's document callback) and, from verification criteria, the brush stroke engine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Prompts, ToolController  # noqa: F401  (re-exported)
from .schema import Registry
from .. import kernel

CONTROLLER_CLASSES = []


class Controllers:
    def __init__(self, session: Session, host=None, prompts: Prompts | QtPrompts | None = None) -> None:
        self.session = session
        self.host = host
        self.prompts = prompts if prompts is not None else Prompts()
        self.pending_window = None
        self.strokes = StrokeEngine(self)
        self.registry = Registry()
        self._items = []
        self.defer_refresh = False
        self._ending_stroke = False
        for cls in CONTROLLER_CLASSES:
            controller = cls(self)
            setattr(self, cls.attribute, controller)
            self._items.append(controller)
            self.registry.add(controller)
        for controller in self._items:
            controller.attached()
        from .gestures import register_gestures
        register_gestures(self.registry)
        session.document_edited.connect(self._document_edited)
        session.document_replaced.connect(self._document_replaced)
        if hasattr(self, "objects") and hasattr(self, "view"):
            self.view.visibility_changed.connect(self.objects.reconcile_visibility)

    def _document_replaced(self, kind: str, document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self.strokes.forget_stroke_ends()
        if kind == "map" and hasattr(self, "shape"):
            self.shape.clear_stamp_hover()  # the ghost marks ground on the map just closed
        if kind == "map" and hasattr(self, "objects"):
            self.objects.document_changed(replaced=True)
        if kind == "map" and hasattr(self, "decals"):
            self.decals.document_changed(document, replaced=True)

    def _document_edited(self, kind: str, document) -> None:
        change = getattr(document, "change", None) if kind == "map" else None
        if kind == "map" and hasattr(self, "objects"):
            self.objects.document_changed(change=change)
        if kind == "map" and hasattr(self, "decals"):
            self._sync_feature_records(document)
            self.decals.document_changed(document)

    def _sync_feature_records(self, document: MapDocument | None) -> None:
        """Feature controllers read the edited records at once; the window's full
        reconfigure follows with the rebuilt model."""
        from dataclasses import replace
        for controller in (getattr(self, name, None) for name in ("decals", "tracks", "zones")):
            model = getattr(controller, "model", None)
            if model is not None and document is not None:
                controller.model = replace(model, decals=document.decals, tracks=document.tracks,
                                           zones=document.zones)

    def all(self) -> tuple:
        return tuple(self._items)

    def by_id(self, controller_id: str):
        return self.registry.controller(controller_id)


    def for_tool(self, tool: str):
        return next((c for c in self._items if tool in (*c.legacy_tools, *c.session_tools)), None)

    def brush_for(self, tool: str | None) -> Brush | None:
        from .terrain import family_of
        family = family_of(tool)
        return self.by_id(family).brush() if family else None

    def notify_actions(self) -> None:
        update = getattr(self.host, "_request_actions", None)
        if update is None:
            update = getattr(self.host, "_update_actions", None)
        if callable(update):
            update()

    def end_stroke(self) -> bool:
        """Prepare the captured document before its single commit, then clear gestures."""
        if self._ending_stroke:
            return False
        self._ending_stroke = True
        had_stroke = False
        try:
            self.objects.finish_drag()
            self.objects.cancel_transients(cancel_drag=False)
            document = self.strokes.document
            had_stroke = document is not None or (self.session.map_document is not None
                and self.session.map_document.history.stroke is not None)
            stroke_end: tuple[str, tuple[float, float]] | None = None
            if document is not None and document.history.stroke is not None:
                try:
                    stroke_end = self.strokes._prepare_finish()
                except Exception as exc:
                    # Cancellation restores the whole stroke, not just the
                    # current stamp. Its notification must refresh every view.
                    self.pending_window = None
                    document.history.cancel_stroke()
                    self.height.report("error", kernel.error_message(exc))
                    return False
            if document is None:
                document = self.session.map_document
            changed = bool(document is not None and document.history.stroke is not None
                           and document.end_stroke())
            if stroke_end is not None and document is self.session.map_document:
                family, point = stroke_end
                self.strokes.remember_stroke_end(family, point)
            return changed
        finally:
            self.strokes._clear()
            self.objects.end_drag()
            clear = getattr(self.host, "_clear_stroke_gestures", None)
            if callable(clear):
                clear()
            if had_stroke:
                self.notify_actions()
            self._ending_stroke = False


    def close_transients(self) -> None:
        self.close_strokes()
        for controller in self._items:
            controller.close_transients()

    def refresh(self) -> None:
        if self.defer_refresh:
            return
        for controller in self._items:
            controller.refresh()

    def request_refresh(self, controller) -> None:
        if not self.defer_refresh:
            controller.refresh()

    def view_moved(self) -> None:
        """The view's camera or centre moved: the controllers with a command
        whose availability reads the view (Command.reads_view) re-check it."""
        for controller in self._items:
            if any(command.reads_view for command in controller.COMMANDS):
                controller.view_availability_changed.emit()

    def close_strokes(self) -> bool:
        return self.end_stroke()

    def configure_tools(self, document: MapDocument | None, codes: dict | tuple) -> None:
        """What ToolsDock.configure(document, codes) configured before controllers."""
        self.end_stroke()
        self.passability.set_codes(codes)
        for controller in (self.height, self.texture, self.passability, self.water, self.session_controller):
            controller.configure(document)

    def tool(self) -> str | None:
        """The active tool name (the session controller's tool setting)."""
        return self.session_controller.get("tool")


from .session_controller import SessionController  # noqa: E402
from .view import ViewController  # noqa: E402

CONTROLLER_CLASSES.extend([SessionController, ViewController])

from .objects import ObjectsController  # noqa: E402

CONTROLLER_CLASSES.append(ObjectsController)

from .terrain import (HeightController, PassabilityController, StrokeEngine,  # noqa: E402
                      TextureController, WaterController)

CONTROLLER_CLASSES.extend([HeightController, TextureController, PassabilityController, WaterController])

from .shaping import ShapeController  # noqa: E402
from .measure import MeasureController  # noqa: E402
from .protect import ProtectController  # noqa: E402
from .paths import PathController  # noqa: E402
from .object_layers import ObjectLayersController  # noqa: E402
from .prefabs import PrefabController  # noqa: E402

CONTROLLER_CLASSES.extend([ShapeController, ProtectController, PathController, MeasureController,
                           ObjectLayersController, PrefabController])

from .features import DecalsController, TracksController, ZonesController  # noqa: E402

CONTROLLER_CLASSES.extend([DecalsController, TracksController, ZonesController])

from .environment import EnvironmentController  # noqa: E402

CONTROLLER_CLASSES.append(EnvironmentController)

from .sequences import CinematicsController, EventsController  # noqa: E402

CONTROLLER_CLASSES.extend([CinematicsController, EventsController])

from .camera import CameraController  # noqa: E402
CONTROLLER_CLASSES.append(CameraController)

from .gameplay import GameplayController  # noqa: E402
CONTROLLER_CLASSES.append(GameplayController)

from .overlays import OverlayController  # noqa: E402
CONTROLLER_CLASSES.append(OverlayController)

from .bounds import BoundsController  # noqa: E402
CONTROLLER_CLASSES.append(BoundsController)

from .profiles import ProfileController  # noqa: E402
CONTROLLER_CLASSES.append(ProfileController)

from .transfer import TransferController  # noqa: E402
CONTROLLER_CLASSES.append(TransferController)

from .presets import BrushPresetController  # noqa: E402
CONTROLLER_CLASSES.append(BrushPresetController)
from .reference import ReferenceController  # noqa: E402
CONTROLLER_CLASSES.append(ReferenceController)
from .checkpoints import CheckpointController  # noqa: E402
CONTROLLER_CLASSES.append(CheckpointController)
from .favourites import FavouritesController  # noqa: E402
CONTROLLER_CLASSES.append(FavouritesController)
from .backdrop import BackdropController  # noqa: E402
CONTROLLER_CLASSES.append(BackdropController)
from .generators import GeneratorController  # noqa: E402
CONTROLLER_CLASSES.append(GeneratorController)
from .scripting import ScriptController  # noqa: E402
CONTROLLER_CLASSES.append(ScriptController)
from .tactical import TacticalController  # noqa: E402

if TYPE_CHECKING:
    from ..brushes import Brush
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument
    from ..session import Session
    from ..ui.prompts import QtPrompts
CONTROLLER_CLASSES.append(TacticalController)
