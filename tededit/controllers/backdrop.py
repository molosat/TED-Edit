"""The backdrop and planet helper (Phase 8 M9, Decision 7; X9, E11).

Tools > "Place backdrop or planet..." opens a dialog listing the background
space types (read on a worker), places one where a bearing and a distance
from the playable centre put it, at its layer depth plus an offset, and can
preview it from the game's space camera first. The preview ghost and camera
are view state; only Place writes, as one "Place backdrop" entry through
``place_object``. A refusal changes nothing.
"""

from __future__ import annotations

from functools import partial
import weakref
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal

from .. import camera_math, kernel, space_backdrop
from ..document import MapDocument
from .base import ToolController
from .prefabs import choice_for
from .requests import Request
from .schema import Applicability, Command

if TYPE_CHECKING:
    from . import Controllers
    from ..space_backdrop import BackdropType
    from ..templates import TemplateProvider, XmlCatalogue

LABEL = "Place backdrop"
LIST_JOB = "backdrop.types"
SPACE_ONLY = "Backdrops and planets are space map objects"
NO_XML = "Needs the game XML (Settings > Game folder)"
READ_ONLY = "Object editing is unavailable on this map"
STROKE = "Finish the stroke first"
OPEN_MAP = "Open a map"
CHANGED = "The map changed while the dialog was open; open it again"
NOT_LISTED = "Choose a type the list offers"
LOOK_THROUGH = ("Turn off Look Through Camera to preview: the cinematic camera drives the 3D view, "
                "so the game camera pose would not be shown")


class _Same:
    """A key part equal only to one for the same live object: never an
    ``id()``, which a later catalogue can reuse once the old one is freed."""

    __slots__ = ("ref",)

    def __init__(self, obj: XmlCatalogue) -> None:
        try:
            self.ref = weakref.ref(obj)
        except TypeError:              # None, or an object without weak references
            self.ref = lambda: obj

    def __eq__(self, other: _Same) -> bool:
        if not isinstance(other, _Same):
            return NotImplemented
        mine = self.ref()
        return mine is not None and mine is other.ref()

    __hash__ = None


def list_types(catalogue: XmlCatalogue) -> tuple[tuple[BackdropType, ...], int]:
    """The worker: the backdrop types of ``catalogue`` and the unknown count."""
    return space_backdrop.backdrop_types(catalogue)


def _available(c: BackdropController) -> Applicability:
    return Applicability.when(*c.reason())


class BackdropController(ToolController):
    id = "backdrop"
    title = "Backdrops"
    attribute = "backdrop"
    rail = None

    ghost_changed = Signal()
    types_changed = Signal()          # a list delivery or failure (the dialog reads types())

    COMMANDS = (
        Command("space.backdrop", "Place backdrop or planet...", "open_dialog", availability=_available,
                tooltip="Place a planet, moon or other backdrop at a bearing and distance from the playable "
                        "centre, at its layer depth plus an offset; preview it from the game camera first"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.ghost: tuple = ()
        self.failure = ""
        self._cache = None            # (identity, (types, unknown))
        self._request = None          # the latest list Request, held until delivered
        self._serial = 0
        self._revision = None         # (document, revision) read before the dialog
        self.preview_reason = ""      # why the last Preview was refused ("" after a success)
        self._saved_pose = None       # the camera before the first Preview
        self._dialog_open = False

    # -- availability ------------------------------------------------------------------

    def _provider(self) -> TemplateProvider:
        return getattr(self.hub.objects, "provider", None)

    def reason(self) -> tuple[bool, str]:
        doc = self.session.map_document
        if doc is None:
            return False, OPEN_MAP
        if getattr(doc, "kind", None) != "space":
            return False, SPACE_ONLY
        if getattr(self._provider(), "xml", None) is None:
            return False, NO_XML
        if not self.hub.objects.capabilities()[0]:
            return False, READ_ONLY
        if doc.history.stroke is not None:
            return False, STROKE
        return True, ""

    # -- the type list -----------------------------------------------------------------

    def _backdrop_context(self) -> tuple[tuple[int, _Same], XmlCatalogue]:
        """(identity, catalogue): the one key of the cache, the job and the
        delivery check, from exactly the list's inputs."""
        catalogue = getattr(self._provider(), "xml", None)
        return (getattr(self.host, "game_generation", 0), _Same(catalogue)), catalogue

    def types(self) -> tuple[BackdropType, ...] | None:
        """The listed types for the current game and catalogue, else None."""
        identity, _catalogue = self._backdrop_context()
        if self._cache is not None and self._cache[0] == identity:
            return self._cache[1][0]
        return None

    def unknown_count(self) -> int:
        identity, _catalogue = self._backdrop_context()
        return self._cache[1][1] if self._cache is not None and self._cache[0] == identity else 0

    def load_types(self) -> None:
        """Start the list job for the current key unless it is cached or running."""
        identity, catalogue = self._backdrop_context()
        if catalogue is None or self.types() is not None:
            return
        if self._request is not None and self._request.inputs == identity:
            return
        self._serial += 1
        request = Request(self._delivered, self._serial, None, identity)
        self._request = request
        self.failure = ""
        runner = getattr(self.host, "run_background", None)
        operation = partial(list_types, catalogue)
        if callable(runner):
            runner(LIST_JOB, operation, request.deliver)
        else:
            try:
                result = operation()
            except Exception as exc:
                result = exc
            request.deliver(result)

    def _delivered(self, result: RuntimeError | tuple[tuple[BackdropType, ...], int], request: Request) -> None:
        identity = self._backdrop_context()[0]
        if request is not self._request:
            return                    # an older request: its result and failure are silent
        self._request = None
        if request.inputs != identity:
            if self._dialog_open:
                self.load_types()     # the key moved on: read the current one
            return
        if isinstance(result, Exception):
            self.failure = kernel.error_message(result)
            self.report("error", f"Backdrop types: {self.failure}")
        else:
            self._cache = (identity, result)
            self.failure = ""
        self.types_changed.emit()

    def game_changed(self) -> None:
        """A game or profile switch: the list read under the old game is stale."""
        self._cache, self._request, self.failure = None, None, ""
        if self._dialog_open:
            self.load_types()
        self.types_changed.emit()

    # -- geometry ----------------------------------------------------------------------

    def _frame(self, doc: MapDocument) -> tuple[tuple[float, float], float, tuple[float, float]]:
        """(centre, half, extent) of the space map: the playable rectangle
        (else the extent) and the kernel's space extent."""
        return space_backdrop.map_frame(doc)

    def backdrop(self, name: str) -> BackdropType | None:
        return next((t for t in self.types() or () if t.name == name), None)

    def placement_for(self, values: tuple[str, float, float, float, float]) -> tuple[
        space_backdrop.BackdropType, tuple[float, float, float], float
    ]:
        """(backdrop, (x, y, z), heading) for the dialog's values; raises
        BackdropRefusal when they cannot be placed."""
        doc = self.session.map_document
        if doc is None or getattr(doc, "kind", None) != "space":
            raise space_backdrop.BackdropRefusal(SPACE_ONLY)
        name, bearing, distance, offset, heading = values
        backdrop = self.backdrop(name)
        if backdrop is None:
            raise space_backdrop.BackdropRefusal(NOT_LISTED)
        try:
            point: tuple[float, float, float] = space_backdrop.placement_for(
                doc, backdrop, bearing=bearing, distance=distance, offset=offset)
        except space_backdrop.BackdropRefusal:
            raise
        except Exception as exc:       # one refusal path for every caller: no stale ghost, no raise
            raise space_backdrop.BackdropRefusal(kernel.error_message(exc)) from exc
        return backdrop, point, float(heading)

    def _set_ghost(self, ghost: tuple) -> None:
        if ghost != self.ghost:
            self.ghost = ghost
            self.ghost_changed.emit()

    # -- the dialog's actions ----------------------------------------------------------

    def open_dialog(self) -> bool:
        ok, reason = self.reason()
        if not ok:
            self.report("warning", reason)
            return False
        doc = self.session.map_document
        self._revision = (doc, doc.revision)          # read before the dialog
        self._dialog_open = True
        try:
            self.load_types()
            opener = getattr(self.host, "backdrop_dialog", None)
            if callable(opener):
                opener()
        finally:
            self._dialog_open = False
            self._revision = None                     # the dialog's document is not held past it
            self.cancel()
        return True

    def preview(self, values: tuple[float | str, ...], *, pose: bool = True) -> bool:
        """Show the backdrop's ghost and move the camera to the game's space
        pose at the playable centre (the pose before the first Preview is
        kept for Cancel, after a tactical preview or Game camera ends with
        its restore). View state only. Refused while cinematic Look
        Through drives the rendered camera (``preview_reason`` says why).
        ``pose=False`` (a box change while previewing) moves the ghost only."""
        self.preview_reason = self.preview_refusal()
        if self.preview_reason:
            self._set_ghost(())
            self.report("warning", self.preview_reason)
            return False
        try:
            backdrop, point, heading = self.placement_for(values)
        except space_backdrop.BackdropRefusal as exc:
            self._set_ghost(())
            self.preview_reason = str(exc)
            self.report("warning", str(exc))
            return False
        if pose or self._saved_pose is None:
            camera = self.hub.camera
            centre = self._frame(self.session.map_document)[0]
            table = camera_math.game_table(getattr(self.host, "game_data", None), space=True)
            # A pose captured during a transient camera never outlives it: the
            # tactical preview (or a Game camera hold or latch) ends with its
            # restore before the pose for Cancel is kept (M11 final review 1).
            camera.leaving()
            if self._saved_pose is None:
                self._saved_pose = camera.current()
            camera.set_pose(space_backdrop.preview_camera(centre, table))
        self._set_ghost(((self._crc(backdrop.name), point, heading),))
        return True

    def preview_refusal(self) -> str:
        """Why Preview cannot show the game camera now ("" when it can)."""
        cinematics = getattr(self.hub, "cinematics", None)
        if cinematics is not None and cinematics.get("look_through"):
            return LOOK_THROUGH
        return ""

    def clear_ghost(self) -> None:
        self._set_ghost(())

    def _crc(self, name: str) -> int:
        return kernel.import_kernel_module("crc").eaw_crc32(name)

    def place(self, values: tuple[float | str, ...]) -> int | None:
        """Place the backdrop as one "Place backdrop" entry and select it;
        every value is read before the write, and a refusal changes nothing."""
        ok, reason = self.reason()
        doc = self.session.map_document
        if ok and (self._revision is None or self._revision != (doc, doc.revision)):
            ok, reason = False, CHANGED
        if not ok:
            self.report("warning", f"{LABEL}: {reason}")
            return None
        try:
            backdrop, (x, y, z), heading = self.placement_for(values)
            provider = self._provider()
            # reason() refused without the game XML, so the XML's choice is the one.
            choice = choice_for(provider, backdrop.name, {})
            if choice is None:
                raise space_backdrop.BackdropRefusal(f"{backdrop.name} has no template")
            oid = doc.place_object(provider, choice, x, y, heading=heading, z=z, label=LABEL)
        except space_backdrop.BackdropRefusal as exc:
            self.report("warning", f"{LABEL}: {exc}")
            return None
        except Exception as exc:
            self.report("warning", f"{LABEL}: {kernel.error_message(exc)}")
            return None
        self._saved_pose = None                       # the camera stays where Preview put it
        self._set_ghost(())
        self.hub.objects.select([oid])
        self.report("info", f"Placed {backdrop.name} at ({x:.0f}, {y:.0f}, {z:.0f})")
        return oid

    def cancel(self) -> None:
        """Clear the ghost and restore the pose held before the first Preview."""
        self._set_ghost(())
        saved, self._saved_pose = self._saved_pose, None
        if saved is not None:
            self.hub.camera.set_pose(saved)
