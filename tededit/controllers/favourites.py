"""Type favourites (Phase 8 X8, M8 Decision 9): Edit > Pin type to
Favourites and Unpin type from Favourites act on ``objects.placement_type``;
the Modern asset browser's card menu pins or unpins a card. The library
(``tededit.favourites``) is read at idle after the window shows and on each
write, never inside a click: availability and the lists read the file as
last read.

Recents (``objects.add_list``) are a separate list and are never touched."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from PySide6.QtCore import Signal

from .. import favourites
from ..favourites import Favourites
from .base import ToolController
from .schema import Applicability, Choice, Command

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument

NO_MAP = "Open a map"
NO_TYPE = "Choose a type to place first"
ALREADY = "This type is already a favourite"
NOT_PINNED = "This type is not a favourite"
MISSING = "Not in this game or map"
PIN_TIP = "Keep the type to place in this map kind's Favourites (shared across games and profiles)"
UNPIN_TIP = "Remove the type to place from this map kind's Favourites"
SOURCES = ("map", "index", "game", "xml")      # the order _reconcile_add_list prefers


def _refused(reason: str) -> Applicability:
    """Unavailable, with the reason as the menu action's tooltip."""
    return Applicability.when(False, reason, reason)


def _state(c: FavouritesController, pin: bool) -> Applicability:
    kind = c.kind()
    if kind is None:
        return _refused(NO_MAP)
    choice = c.hub.objects.get("placement_type")
    if choice is None:
        return _refused(NO_TYPE)
    library = c.known_library()
    if not library.writable:
        return _refused(library.reason)
    if favourites.is_pinned(library, kind, choice.name) == pin:
        return _refused(ALREADY if pin else NOT_PINNED)
    return Applicability.when(True, tooltip=PIN_TIP if pin else UNPIN_TIP)


class FavouritesController(ToolController):
    id = "favourites"
    title = "Favourites"
    attribute = "favourites"
    rail = None

    library_changed = Signal()

    COMMANDS = (
        Command("favourites.pin", "Pin type to Favourites", "pin", availability=lambda c: _state(c, True),
                target_document="none", tooltip=PIN_TIP),
        Command("favourites.unpin", "Unpin type from Favourites", "unpin",
                availability=lambda c: _state(c, False), target_document="none",
                tooltip=UNPIN_TIP),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._stored = None

    def attached(self) -> None:
        self.hub.objects.changed.connect(self._objects_changed)
        self.session.document_replaced.connect(self._document_replaced)

    def _objects_changed(self, name: str) -> None:
        if name == "placement_type":
            self.availability_changed.emit()

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self.availability_changed.emit()     # the map kind picks the list

    # -- state -----------------------------------------------------------------

    def kind(self) -> str | None:
        """The shown map's kind ("land" or "space"), or None."""
        doc = self.session.map_document
        kind = getattr(doc, "kind", None)
        return kind if kind in favourites.KINDS else None

    def known_library(self) -> Favourites:
        """The file as last read, without reading it."""
        return self._stored if self._stored is not None else Favourites()

    def names(self, kind: str | None = None) -> tuple[str, ...]:
        kind = kind or self.kind()
        return favourites.names(self.known_library(), kind) if kind in favourites.KINDS else ()

    def is_pinned(self, name: str, kind: str | None = None) -> bool:
        kind = kind or self.kind()
        return kind in favourites.KINDS and favourites.is_pinned(self.known_library(), kind, name)

    def choices(self, kind=None) -> tuple[Choice, ...]:
        """One Choice per favourite of ``kind``: its type choice resolved by
        name through the provider (sources in SOURCES order), or a disabled
        row naming the type when nothing offers it (kept in the file)."""
        names = self.names(kind)
        if not names:
            return ()
        objects = self.hub.objects
        provider = objects.provider
        found = {}
        if provider is not None:
            provider.document = self.session.map_document
            for choice in sorted(provider.choices(), key=lambda c: SOURCES.index(c.source)
                                 if c.source in SOURCES else len(SOURCES)):
                found.setdefault(choice.name.casefold(), choice)
        rows = []
        for name in names:
            choice = found.get(name.casefold())
            enabled = choice is not None and bool(provider.enabled(choice))
            rows.append(Choice(choice if enabled else name, name, enabled, "" if enabled else MISSING))
        return tuple(rows)

    # -- the file --------------------------------------------------------------

    def load_library(self) -> None:
        """Read the file (at idle after the window shows). Notifies only
        when what is known differs."""
        before = self.known_library()
        self._stored, messages = favourites.load()
        for message in messages:
            self.report("warning", message)
        if self.known_library() != before:
            self._changed()

    def _changed(self) -> None:
        self.library_changed.emit()
        self.availability_changed.emit()
        if hasattr(self.hub, "notify_actions"):
            self.hub.notify_actions()

    def _write(self, change: Callable[..., Any]) -> bool:
        """Apply ``change`` to the file as it is now, under its lock. False
        (reported) when the file cannot be written; the file is then untouched."""
        try:
            updated = favourites.update(change)
        except favourites.LibraryReadOnly as exc:
            self._stored, _ = favourites.load()
            self.report("warning", str(exc))
            self._changed()
            return False
        except OSError as exc:
            self.report("warning", f"The favourites were not saved: {exc}")
            return False
        if updated is None:
            return False
        self._stored = updated
        self._changed()
        return True

    # -- commands --------------------------------------------------------------

    def _target(self, name: str | None, kind: str | None, pin: bool) -> tuple[str, str] | None:
        """(name, kind) to act on, or None (reported): the type to place by
        default, or a card's."""
        if name is None:
            state = _state(self, pin)
            if not state.enabled:
                self.report("warning", state.reason)
                return None
            return self.hub.objects.get("placement_type").name, self.kind()
        kind = kind or self.kind()
        if kind not in favourites.KINDS:
            self.report("warning", NO_MAP)
            return None
        return name, kind          # a read-only file refuses at the write, under its lock

    def pin(self, name: str | None = None, kind: str | None = None) -> bool:
        target = self._target(name, kind, True)
        if target is None:
            return False
        name, kind = target
        if not self._write(lambda library: favourites.pinned(library, kind, name)):
            return False
        self.report("info", f"Pinned {name} to Favourites")
        return True

    def unpin(self, name: str | None = None, kind: str | None = None) -> bool:
        target = self._target(name, kind, False)
        if target is None:
            return False
        name, kind = target
        if not self._write(lambda library: favourites.unpinned(library, kind, name)):
            return False
        self.report("info", f"Unpinned {name} from Favourites")
        return True
