"""Named brush presets (Phase 8 X8, M8 Decisions 1-2): Tools > Brush presets
saves the active family's brush and filters to the user library's
``brush_presets.json`` (``tededit.brush_presets``) and deletes one; each
family's ``preset`` setting applies one (``TerrainController.apply_preset``).

The library is read at idle after the window shows and on each write,
never inside a combo change: the presets settings' choices read the file as
last read."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from PySide6.QtCore import Signal

from .. import brush_presets
from ..brush_presets import PRESET_KEYS, Presets
from .base import ToolController
from .schema import Applicability, Command

if TYPE_CHECKING:
    from . import Controllers

NO_FAMILY = "Choose a height, texture or passability tool first"
SAVE_TIP = "Save the active tool family's shape, size, strength, falloff and filters as a named preset"
DELETE_TIP = "Delete one of the active tool family's brush presets from your library"


def _family(controller: BrushPresetController) -> str | None:
    from .terrain import family_of
    return family_of(controller.hub.tool())


def _refused(reason: str) -> Applicability:
    """Unavailable, with the reason as the menu action's tooltip."""
    return Applicability.when(False, reason, reason)


def _writable(c: BrushPresetController) -> Applicability:
    if _family(c) is None:
        return _refused(NO_FAMILY)
    library = c.known_library()
    return Applicability.when(True, tooltip=SAVE_TIP) if library.writable else _refused(library.reason)


def _deletable(c: BrushPresetController) -> Applicability:
    state = _writable(c)
    if not state.enabled:
        return state
    if not c.names(_family(c)):
        return _refused("This tool family has no brush presets")
    return Applicability.when(True, tooltip=DELETE_TIP)


class BrushPresetController(ToolController):
    id = "presets"
    title = "Brush presets"
    attribute = "presets"
    rail = None

    library_changed = Signal()

    COMMANDS = (
        Command("presets.save", "Save brush preset...", "save", availability=_writable,
                target_document="none",
                tooltip=SAVE_TIP),
        Command("presets.delete", "Delete brush preset...", "delete", availability=_deletable,
                target_document="none",
                tooltip=DELETE_TIP),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._stored = None

    def attached(self) -> None:
        self.hub.session_controller.changed.connect(self._session_changed)

    def _session_changed(self, name: str) -> None:
        if name == "tool":
            self.availability_changed.emit()

    def known_library(self) -> Presets:
        """The file as last read, without reading it (availability and the
        combos' choices run inside clicks and refreshes)."""
        return self._stored if self._stored is not None else Presets()

    def names(self, family: str) -> tuple[str, ...]:
        return self.known_library().names(family)

    def load_library(self) -> None:
        """Read the file (at idle after the window shows). Notifies only
        when what is known differs."""
        before = self.known_library()
        self._stored, messages = brush_presets.load()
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
        """Apply ``change(presets) -> presets`` to the file as it is now,
        under its lock. False (reported) when the file cannot be written or
        the change declined; the file is then untouched."""
        try:
            updated = brush_presets.update(change)
        except brush_presets.LibraryReadOnly as exc:
            self._stored, _ = brush_presets.load()
            self.report("warning", str(exc))
            self._changed()
            return False
        except OSError as exc:
            self.report("warning", f"The brush preset library was not saved: {exc}")
            return False
        if updated is None:
            return False
        self._stored = updated
        self._changed()
        return True

    def save(self) -> bool:
        state = _writable(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        family = _family(self)
        controller = self.hub.by_id(family)
        name = self.prompts.text("Save brush preset", "Name", "")
        if name is None or not name.strip():
            return False
        name = name.strip()
        current, _ = brush_presets.load()
        old = current.get(family, name)
        replacing = old is not None
        if replacing and self.prompts.ask("Save brush preset", f"Replace preset {old.name}?",
                                          buttons=("Replace", "Cancel"), default="Cancel") != "Replace":
            return False
        values = {key: controller.get(key) for key in PRESET_KEYS[family]}
        for key, value in values.items():
            error = controller.setting(key).check(controller, value)
            if error:
                self.report("warning", f"Brush preset {name} was not saved: {controller.setting(key).label}: {error}")
                return False
        preset = brush_presets.capture(family, name, values)
        conflict = []

        def add(library: Presets) -> Presets | None:
            # Checked again under the lock: another window may have saved
            # this name since the question (never replaced unasked).
            if not replacing and library.get(family, name) is not None:
                conflict.append(f"A brush preset named {name} was saved meanwhile; choose another name")
                return None
            # upsert merges into a stored record of this name: a newer
            # editor's unknown values and item keys survive a replace.
            return brush_presets.upsert(library, preset)
        if not self._write(add):
            for text in conflict:
                self.report("warning", text)
            return False
        self.report("info", f"Saved brush preset {name}")
        return True

    def delete(self) -> bool:
        state = _deletable(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        family = _family(self)
        names = self.names(family)
        name = self.prompts.choose("Delete brush preset", "Preset", names, names[0])
        if not name or name not in names:
            return False
        if self.prompts.ask("Delete brush preset", f"Delete the brush preset {name}?",
                            buttons=("Delete", "Cancel"), default="Cancel") != "Delete":
            return False
        if not self._write(lambda library: brush_presets.removed(library, family, name)):
            return False
        self.report("info", f"Deleted brush preset {name}")
        return True
