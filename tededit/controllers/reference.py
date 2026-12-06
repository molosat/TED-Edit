"""The reference image (Phase 8 X8, P8-D4): a PNG shown under the 2D map's
objects and draped on the 3D terrain, recorded only in the map's sidecar.

Loading chooses a PNG and decodes it on a worker (``decode``); a fresh
delivery records it, fitted to the map at half opacity, as one "Reference
image" entry. Showing a recorded placement decodes its file the same way:
a missing or unreadable file keeps the placement and draws nothing (said
once per map and path), and a file whose size changed is drawn stretched
to the recorded rectangle. Every request carries a ``Request``; a result or
failure applies only while it is the latest of its kind, for the same
document, and (for a load) with no stroke open.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import Signal

from .. import reference_image as ri
from ..sidecar import section_unreadable
from .base import ToolController
from .requests import Request
from .schema import Applicability, Command

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..reference_image import Placement
    from ..replay import ReplayDocument
    from PySide6.QtGui import QImage

LABEL = "Reference image"
REMOVE_LABEL = "Remove reference image"
LOCKED = "The reference image is locked; unlock it first"
LAND = "The reference image needs a land map"
EDITABLE = "The reference image needs an editable map"
NONE_PLACED = "No reference image is placed"
STROKE = "Finish the stroke first, then load the reference image again"
PNG_FILTER = "PNG images (*.png)"


@dataclass(frozen=True)
class DecodedImage:
    path: str
    width: int
    height: int
    image_2d: object          # QImage, at most DISPLAY_MAX_SIDE a side
    rgba_3d: np.ndarray       # (h, w, 4) uint8, at most TEXTURE_MAX_SIDE - 2 a side


def _rgba(image: QImage) -> np.ndarray:
    """A copy of a Format_RGBA8888 QImage as (h, w, 4) uint8. Always a copy:
    the buffer is the QImage's (a scaled one is freed when decode returns),
    and ascontiguousarray of an already contiguous slice is a view of it."""
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    data = np.frombuffer(image.constBits(), np.uint8, count=stride * height).reshape(height, stride)
    return data[:, :width * 4].reshape(height, width, 4).copy()


def decode(path: Path | str) -> DecodedImage:
    """The worker: a PNG's header checked before it is decoded, then the 2D
    and 3D copies. Raises with the reason a user reads."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QImageReader
    path = str(path)
    name = Path(path).name
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Reference image {name} not found")
    reader = QImageReader(path, b"png")             # PNG only: another format is not read
    if not reader.canRead():
        raise ValueError(f"{name} is not a PNG image")
    size = reader.size()
    width, height = size.width(), size.height()
    if width < 1 or height < 1:
        raise ValueError(f"{name} could not be decoded: its size is unreadable")
    if width * height > ri.MAX_SOURCE_PIXELS:
        raise ValueError(f"{name} is {width} x {height} pixels; a reference image is at most 8192 x 8192")
    image = reader.read()
    if image.isNull():
        raise ValueError(f"{name} could not be decoded ({reader.errorString()})")
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)

    def fitted(side: int) -> QImage:
        if max(image.width(), image.height()) <= side:
            return image
        return image.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation)
    # The 3D copy leaves two texels for the clear border of its padded texture.
    return DecodedImage(path, width, height, fitted(ri.DISPLAY_MAX_SIDE), _rgba(fitted(ri.TEXTURE_MAX_SIDE - 2)))


class ReferenceController(ToolController):
    id = "reference"
    title = "Reference image"
    attribute = "reference"
    rail = None
    # The image to show or its placement changed: the views push it again.
    image_changed = Signal()

    COMMANDS = (
        Command("reference.load", "Reference image...", "load", availability=lambda c: c._loadable(),
                tooltip="Choose a PNG to show under the map's objects and on the 3D terrain; it is "
                        "recorded in the map's sidecar, never in the map"),
        Command("reference.place", "Place reference image...", "place", availability=lambda c: c._editable(),
                tooltip="Set the reference image's centre, scale, rotation and opacity"),
        Command("reference.fit", "Fit reference image to map", "fit", availability=lambda c: c._editable(),
                tooltip="Centre the reference image on the map, as large as fits"),
        Command("reference.lock", "Lock reference image", "lock", availability=lambda c: c._lockable(),
                tooltip="Lock or unlock the reference image's placement"),
        Command("reference.remove", "Remove reference image", "remove", availability=lambda c: c._editable(),
                tooltip="Remove the reference image from the map's sidecar"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.decoded: DecodedImage | None = None
        self._serial = 0
        self._latest = {}            # "load" or "show" -> the latest Request, held until delivered
        self._showing = None         # (document, path) the latest show request reads
        # Said once per map and path (both forgotten when the map is replaced):
        self._failed = {}            # path -> why its file cannot be shown (not read again)
        self._noted = set()          # paths whose stretch was said
        self._seen = None            # the placement image_changed last announced

    def attached(self) -> None:
        self.session.document_replaced.connect(self._document_replaced)
        self.session.document_edited.connect(self._document_edited)

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self._latest.clear()     # every request read the old document
            self._showing = None
            self._failed.clear()
            self._noted.clear()
            self._sync_shown()
            self._announce()
            self.availability_changed.emit()

    def _document_edited(self, kind: str, _document) -> None:
        if kind == "map":
            self._sync_shown()
            self._announce()
            self.availability_changed.emit()

    def _announce(self) -> None:
        placement = self.placement()
        if placement != self._seen:
            self._seen = placement
            self.image_changed.emit()

    def game_changed(self) -> None:
        """A game switch reads nothing here: the requests stand."""

    # -- state ---------------------------------------------------------------

    def placement(self) -> Placement | None:
        doc = self.session.map_document
        sidecar = getattr(doc, "sidecar", None)
        return None if sidecar is None else sidecar.reference

    def shown(self) -> tuple[DecodedImage, Placement] | None:
        """(decoded image, placement) to draw, or None."""
        placement, decoded = self.placement(), self.decoded
        if placement is None or decoded is None or decoded.path != placement.path or not self._land():
            return None
        return decoded, placement

    def _land(self) -> bool:
        doc = self.session.map_document
        # getattr: a model-only window's document has neither (the other controllers' rule).
        return (doc is not None and getattr(doc, "kind", None) == "land"
                and getattr(doc, "heights", None) is not None)

    def _refusal(self, *, placed: bool = False, unlocked: bool = False) -> str | None:
        """The reason a reference command is refused now, or None."""
        doc = self.session.map_document
        if doc is None:
            return "Open a map"
        if not self._land():
            return LAND
        if not doc.editable:
            return EDITABLE
        if section_unreadable(doc.sidecar, "reference"):
            return ri.REFERENCE_UNREADABLE
        placement = doc.sidecar.reference
        if placed and placement is None:
            return NONE_PLACED
        if unlocked and placement is not None and placement.locked:
            return LOCKED
        return None

    def _state(self, **kwargs) -> Applicability:
        reason = self._refusal(**kwargs)
        return Applicability.when(reason is None, reason or "", reason)

    def _loadable(self) -> Applicability:
        return self._state(unlocked=True)

    def _editable(self) -> Applicability:
        return self._state(placed=True, unlocked=True)

    def _lockable(self) -> Applicability:
        return self._state(placed=True)

    def _refused(self, **kwargs) -> bool:
        reason = self._refusal(**kwargs)
        if reason:
            self.report("warning", reason)
        return reason is not None

    def _write(self, placement: Placement, label: str, **kwargs) -> bool:
        """Record ``placement`` as one entry, reading the state again first."""
        reason = self._refusal(**kwargs)
        if reason:
            self.report("warning", reason)
            return False
        doc = self.session.map_document
        if doc.history.stroke is not None:
            self.report("warning", f"{label}: finish the stroke first")
            return False
        return doc.set_sidecar(replace(doc.sidecar, reference=placement), label=label)

    # -- requests ------------------------------------------------------------

    def _start(self, kind: str, operation: Callable[..., Any], handler: Callable[..., Any], document: MapDocument,
               inputs: str) -> Request:
        self._serial += 1
        request = Request(handler, self._serial, document, inputs)
        self._latest[kind] = request
        runner = getattr(self.host, "run_background", None)
        if callable(runner):
            runner(f"reference.{kind}", operation, request.deliver)
        else:
            try:
                result = operation()
            except Exception as exc:
                result = exc
            request.deliver(result)
        return request

    def _fresh(self, kind: str, request: Request) -> bool:
        """Only the latest request of its kind applies; replacing the map
        forgets every request (_document_replaced), so it read this map."""
        if self._latest.get(kind) is not request:
            return False
        del self._latest[kind]
        return True

    # -- commands ------------------------------------------------------------

    def load(self, path=None) -> bool:
        if self._refused(unlocked=True):
            return False
        doc = self.session.map_document
        if not path:
            path = self.prompts.choose_open("Reference image", "", PNG_FILTER)
        if not path or self.session.map_document is not doc:
            return False
        path = str(Path(path).resolve())
        self._start("load", partial(decode, path), self._loaded, doc, path)
        return True

    def _loaded(self, result: ValueError | DecodedImage, request: Request) -> bool:
        if not self._fresh("load", request):
            return False
        if isinstance(result, Exception):
            self.report("error", str(result))
            return False
        doc = request.document
        if doc.history.stroke is not None:
            self.report("warning", STROKE)
            return False
        x, y, scale = ri.fit(result.width, result.height, doc.heights.shape)
        placement = ri.Placement(result.path, result.width, result.height, x, y, scale, 0.0, 0.5, False)
        previous = self.decoded
        self.decoded = result
        if not self._write(placement, LABEL, unlocked=True):
            self.decoded = previous
            return False
        self._failed.pop(result.path, None)
        self.image_changed.emit()
        return True

    def place(self) -> bool:
        if self._refused(placed=True, unlocked=True):
            return False
        placement = self.placement()
        ask = getattr(self.host, "ask_reference", None)
        values = ask(placement) if callable(ask) else None
        if values is None:
            return False
        if self.placement() != placement:
            self.report("warning", "The reference image changed while its dialog was open; nothing was changed")
            return False
        x, y, scale, rotation, opacity = values
        return self._write(replace(placement, x=float(x), y=float(y), scale=float(scale),
                                   rotation=float(rotation), opacity=int(opacity) / 100),
                           LABEL, placed=True, unlocked=True)

    def fit(self):
        if self._refused(placed=True, unlocked=True):
            return False
        placement = self.placement()
        x, y, scale = ri.fit(placement.width, placement.height, self.session.map_document.heights.shape)
        return self._write(replace(placement, x=x, y=y, scale=scale), LABEL, placed=True, unlocked=True)

    def lock(self) -> bool:
        if self._refused(placed=True):
            return False
        placement = self.placement()
        return self._write(replace(placement, locked=not placement.locked), LABEL, placed=True)

    def remove(self):
        return self._write(None, REMOVE_LABEL, placed=True, unlocked=True)

    # -- showing -------------------------------------------------------------

    def _sync_shown(self) -> None:
        """Decode the recorded file when it is not the one held: at open, at
        undo or redo, after a map switch. A file that failed is not read
        again for the same map and path."""
        doc = self.session.map_document
        placement = self.placement() if self._land() else None
        if placement is None:
            self._showing = None
            self._latest.pop("show", None)
            if self.decoded is not None:
                self.decoded = None
                self.image_changed.emit()
            return
        if self.decoded is not None and self.decoded.path == placement.path:
            self._note_size(doc, placement)
            return
        if self.decoded is not None:
            self.decoded = None
            self.image_changed.emit()
        key = (doc, placement.path)
        if placement.path in self._failed or (self._showing == key and "show" in self._latest):
            return
        self._showing = key
        self._start("show", partial(decode, placement.path), self._shown, doc, placement.path)

    def _shown(self, result: FileNotFoundError | DecodedImage, request: Request) -> bool:
        if not self._fresh("show", request):
            return False
        self._showing = None
        doc, path = request.document, request.inputs
        placement = self.placement()
        if placement is None or placement.path != path:
            self._sync_shown()           # the record moved on while the file was read
            return False
        if isinstance(result, Exception):
            reason = (f"Reference image {Path(path).name} not found; its placement is kept"
                      if isinstance(result, FileNotFoundError) else str(result))
            self._failed[path] = reason
            self.report("warning", reason)
            return False
        self.decoded = result
        self._note_size(doc, placement)
        self.image_changed.emit()
        return True

    def _note_size(self, doc: MapDocument, placement: Placement) -> None:
        decoded = self.decoded
        if (decoded.width, decoded.height) != (placement.width, placement.height) and placement.path not in self._noted:
            self._noted.add(placement.path)
            self.report("notice", f"Reference image {Path(placement.path).name} is {decoded.width} x "
                                  f"{decoded.height} pixels, not the recorded {placement.width} x "
                                  f"{placement.height}; it is drawn stretched to its placement")
