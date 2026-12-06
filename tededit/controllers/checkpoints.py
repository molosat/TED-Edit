"""History checkpoints (Phase 8 X8): named points in this session's map
history, for the map document only and never saved.

Each checkpoint holds the entry on top of the undo stack when it was made
and a snapshot of the planes and objects then. Checks run on every map
history change, which History sends only once a stroke has closed (so a
stroke cancelled after an undo, which gives the redo branch back, drops
nothing): a checkpoint whose entry left the history is dropped and said
once, with why. Replacing the map clears them all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal

from .. import checkpoints
from .base import ToolController
from .schema import Applicability, Command, Setting, StateSource

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument

STROKE_CREATE = "Finish the stroke first, then make a checkpoint"
STROKE_JUMP = "History jump refused while a stroke is open"
EMPTY_NAME = "A checkpoint needs a name"
SELECT = "Select a checkpoint in the list"
OPEN_MAP = "Open a map"


class CheckpointController(ToolController):
    id = "checkpoints"
    title = "Checkpoints"
    attribute = "checkpoints"
    rail = None
    # The diff target changed (shown, hidden, dropped or deleted).
    diff_changed = Signal()

    SETTINGS = (
        Setting("rows", object, (), "Checkpoints", "History", 0, state_source=StateSource.RECORDS,
                editor_id="checkpoint_list",
                tooltip="Named points in this session's map history: jump back to one, or show what changed "
                        "since (never saved)"),
    )
    COMMANDS = (
        Command("checkpoints.create", "Checkpoint...", "create", availability=lambda c: c._map_state(),
                tooltip="Name the current point in the map's history"),
        Command("checkpoints.list", "Checkpoints...", "show_list", target_document="none",
                tooltip="Show the checkpoints list"),
        Command("checkpoints.jump", "Jump to checkpoint", "jump", availability=lambda c: c._selected_state(),
                tooltip="Undo or redo to the selected checkpoint"),
        Command("checkpoints.diff", "Show differences", "toggle_diff", availability=lambda c: c._selected_state(),
                tooltip="Show or hide what changed since the selected checkpoint (heights, slots, passability "
                        "and objects)"),
        Command("checkpoints.delete", "Delete checkpoint", "delete", availability=lambda c: c._selected_state(),
                tooltip="Forget the selected checkpoint"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.items: tuple[checkpoints.Checkpoint, ...] = ()
        self.selected: int | None = None
        self.diff_target: checkpoints.Checkpoint | None = None
        self._redo_side = {}         # id(checkpoint) -> last seen on the redo side

    def attached(self) -> None:
        self.session.history_changed.connect(self._history_changed)
        self.session.document_replaced.connect(self._document_replaced)

    # -- state -----------------------------------------------------------------

    def _document(self) -> MapDocument | None:
        return self.session.map_document

    def record_value(self, name: str) -> tuple:
        if name == "rows":
            return self.rows()
        return self._values[name]

    def rows(self) -> tuple:
        """(name, position) per checkpoint, position in history numbering."""
        doc = self._document()
        if doc is None:
            return ()
        return tuple((item.name, checkpoints.position(doc.history, item)) for item in self.items)

    def _map_state(self) -> Applicability:
        return Applicability.when(self._document() is not None, OPEN_MAP)

    def _selected_state(self) -> Applicability:
        return Applicability.when(self._document() is not None and self.selected_index() is not None, SELECT)

    def selected_index(self):
        index = self.selected
        return index if isinstance(index, int) and 0 <= index < len(self.items) else None

    def select(self, index) -> None:
        index = index if isinstance(index, int) and 0 <= index < len(self.items) else None
        if index != self.selected:
            self.selected = index
            self._announce()            # the list's Differences button follows the row

    def _announce(self) -> None:
        self.changed.emit("rows")
        self.availability_changed.emit()

    def _set_diff(self, target) -> None:
        if target is not self.diff_target:
            self.diff_target = target
            self.diff_changed.emit()

    # -- checks ----------------------------------------------------------------

    def _history_changed(self, kind: str, document: MapDocument) -> None:
        if kind != "map" or document is not self._document():
            return
        history, kept, dropped = document.history, [], []
        for item in self.items:
            if checkpoints.position(history, item) is None:
                dropped.append(item)
            else:
                self._redo_side[id(item)] = checkpoints.on_redo_side(history, item)
                kept.append(item)
        for item in dropped:
            reason = checkpoints.drop_reason(item, self._redo_side.pop(id(item), False))
            self.report("warning", f'Checkpoint "{item.name}" dropped: its entry {reason}')
        if dropped:
            chosen = self.items[self.selected] if self.selected_index() is not None else None
            self.items = tuple(kept)
            self.selected = self.items.index(chosen) if chosen in self.items else None
            if self.diff_target is not None and self.diff_target not in self.items:
                self._set_diff(None)
        self._announce()

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind != "map":
            return
        self.items, self.selected, self._redo_side = (), None, {}
        self._set_diff(None)
        self._announce()

    # -- commands --------------------------------------------------------------

    def create(self, name: str | None = None) -> bool:
        doc = self._document()
        if doc is None:
            self.report("warning", OPEN_MAP)
            return False
        if doc.history.stroke is not None:
            self.report("warning", STROKE_CREATE)
            return False
        if len(self.items) >= checkpoints.MAX_CHECKPOINTS:
            self.report("warning", checkpoints.TOO_MANY)
            return False
        if name is None:
            name = self.prompts.text("Checkpoint", "Name", f"Checkpoint {len(self.items) + 1}")
            if name is None:
                return False
        name = str(name).strip()
        if not name:
            self.report("warning", EMPTY_NAME)
            return False
        if any(item.name.casefold() == name.casefold() for item in self.items):
            self.report("warning", f'A checkpoint named "{name}" already exists')
            return False
        if self._document() is not doc or doc.history.stroke is not None:
            self.report("warning", STROKE_CREATE)      # the state read again after the prompt
            return False
        history = doc.history
        item = checkpoints.Checkpoint(name, history._undo[-1] if history._undo else None, history.evicted,
                                      checkpoints.capture(doc))
        self.items += (item,)
        self._redo_side[id(item)] = False
        self.selected = len(self.items) - 1
        self.report("notice", f'Checkpoint "{name}" made')
        self._announce()
        return True

    def show_list(self):
        show = getattr(self.host, "show_checkpoints", None)
        return bool(show()) if callable(show) else False

    def _chosen(self, index):
        index = self.selected_index() if index is None else index
        if not isinstance(index, int) or not 0 <= index < len(self.items):
            self.report("warning", SELECT)
            return None
        return index

    def jump(self, index=None) -> bool:
        index = self._chosen(index)
        doc = self._document()
        if index is None or doc is None:
            return False
        target = checkpoints.position(doc.history, self.items[index])
        if target is None:
            return False
        if not self.session.jump("map", target):          # refused while any stroke is open
            self.report("warning", STROKE_JUMP)
            return False
        return True

    def delete(self, index=None) -> bool:
        index = self._chosen(index)
        if index is None:
            return False
        item = self.items[index]
        self.items = self.items[:index] + self.items[index + 1:]
        self._redo_side.pop(id(item), None)
        self.selected = min(index, len(self.items) - 1) if self.items else None
        if self.diff_target is item:
            self._set_diff(None)
        self._announce()
        return True

    def toggle_diff(self, index=None) -> bool:
        index = self._chosen(index)
        if index is None:
            return False
        item = self.items[index]
        self._set_diff(None if self.diff_target is item else item)
        self._announce()
        return True
