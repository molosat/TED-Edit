"""Target-mod profiles (Phase 8 X6, P8-D5): named sets of the mod folder,
the game folder and the test slot, kept in the user library's
``profiles.json`` (``tededit.profiles``).

QSettings stays the live store every reader uses; a switch checks the
profile's folders, then writes them there and reloads the game data in the
background (``MainWindow.apply_profile``). The library is read at idle after
the window shows and on each write command, never inside a combo change.
"Default" is the window's settings when the library was read, kept in
memory until a write stores it with the first profile change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from PySide6.QtCore import Signal

from .. import profiles
from ..profiles import DEFAULT, Profile, Profiles
from .base import ToolController
from .prefabs import CATALOGUE_CHANGED
from .schema import Applicability, Command, Setting, StateSource

if TYPE_CHECKING:
    from . import Controllers

ACTIVE_KEY = "profiles/active"
NO_DEFAULT_RENAME = "The Default profile cannot be renamed"


def _writable(c: ProfileController) -> Applicability:
    library = c.known_library()
    return Applicability.when(library.writable, library.reason)


def _named(reason: str) -> Callable[..., Any]:
    def state(c: ProfileController) -> Applicability:
        library = c.known_library()
        if not library.writable:
            return Applicability.when(False, library.reason)
        return Applicability.when(c.get("active") != DEFAULT, reason)
    return state


class ProfileController(ToolController):
    id = "profiles"
    title = "Profiles"
    attribute = "profiles"
    rail = None

    library_changed = Signal()

    SETTINGS = (
        Setting("active", str, DEFAULT, "Profile", "Profiles", 0, state_source=StateSource.SESSION,
                choices=lambda c: c.library.names(),
                tooltip="The mod folder, game folder and test slot to work with; "
                        "switching reloads the game data in the background"),
    )
    COMMANDS = (
        Command("profiles.save_as", "Save settings as profile...", "save_as", availability=_writable,
                target_document="none",
                tooltip="Save the current mod folder, game folder and test slot as a named profile"),
        Command("profiles.update", "Update profile from current settings", "update", availability=_writable,
                target_document="none",
                tooltip="Store the current mod folder, game folder and test slot in the active profile"),
        Command("profiles.rename", "Rename profile...", "rename", availability=_named(NO_DEFAULT_RENAME),
                target_document="none", tooltip="Rename the active profile"),
        Command("profiles.delete", "Delete profile", "delete", availability=_named(profiles.DEFAULT_REASON),
                target_document="none",
                tooltip="Delete the active profile from your library"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._stored = None          # the file as last read (None: not read yet)
        self._default = None         # the in-memory Default (the settings when the library was read)
        self._restoring = False
        self._unapplied = False      # the shown profile's values are not the live settings

    # -- the library -------------------------------------------------------

    def current(self) -> Profile:
        """The live QSettings values, named Default."""
        values = getattr(self.host, "current_profile_values", None)
        return values() if values is not None else Profile(DEFAULT)

    def known_library(self) -> Profiles:
        """The file as last read, without reading it: availability runs
        inside clicks and refreshes. Unread, an empty writable one (every
        write re-reads the file and refuses an unreadable one)."""
        return self._stored if self._stored is not None else Profiles()

    @property
    def library(self) -> Profiles:
        """The profiles shown: the stored ones, with Default first in memory
        when none is stored. Never reads the file."""
        default = self._default if self._default is not None else self.current()
        return profiles.with_default(self.known_library(), default)

    def load_library(self) -> None:
        """Read the file (at idle after the window shows, never in a combo
        change) and select the active profile QSettings names. Notifies
        only when what is shown differs (the window reads it at idle)."""
        before = self.known_library(), self.library, self.get("active")
        self._stored, messages = profiles.load()
        if self._default is None:
            self._default = self.current()
        for message in messages:
            self.report("warning", message)
        active = self._active_name()
        if active != before[2]:
            self._select(active)
        if (self.known_library(), self.library, active) != before:
            self._changed()

    def _active_name(self) -> str:
        settings = getattr(self.host, "settings", None)
        name = str(settings.value(ACTIVE_KEY, DEFAULT) or DEFAULT) if settings is not None else DEFAULT
        return name if self.library.get(name) is not None else DEFAULT

    def _select(self, name: str) -> None:
        """Show ``name`` as active without switching (force: a refused
        choice's combo goes back too)."""
        self._restoring = True
        try:
            super().set("active", name, force=True)
        finally:
            self._restoring = False

    def _remember(self, name: str) -> None:
        settings = getattr(self.host, "settings", None)
        if settings is not None:
            settings.setValue(ACTIVE_KEY, name)

    def _changed(self) -> None:
        self.library_changed.emit()
        self.availability_changed.emit()
        if hasattr(self.hub, "notify_actions"):
            self.hub.notify_actions()

    # -- the switch --------------------------------------------------------

    def set(self, name: str, value: str, *, force: bool = False) -> bool:
        if name != "active" or self._restoring:
            return super().set(name, value, force=force)
        value = str(value) if value is not None else DEFAULT
        if value == self.get("active") and not force and not self._unapplied:
            return True
        return self.switch(value)

    def switch(self, name: str) -> bool:
        """Make ``name`` the active profile: its folders are checked before
        anything changes; then the window writes QSettings and reloads the
        game data. A refusal puts the combo back and changes nothing."""
        profile = self.library.get(name)
        if profile is None:
            self.report("warning", f"No profile named {name}")
            self._select(self.get("active"))
            return False
        problem = profiles.problems(profile)
        if problem:
            self.report("warning", problem)
            self._select(self.get("active"))
            return False
        apply = getattr(self.host, "apply_profile", None)
        if apply is not None:
            apply(profile)
        prefab_controller = getattr(self.hub, "prefabs", None)
        if prefab_controller is not None and prefab_controller.armed():
            prefab_controller.disarm(CATALOGUE_CHANGED)
        self._unapplied = False
        self._remember(name)
        self._select(name)
        self.availability_changed.emit()
        self.report("info", f"Profile {name}: reloading the game data")
        return True

    # -- the write commands ------------------------------------------------

    def _write(self, change: Callable[..., Any]) -> bool:
        """Apply ``change(profiles) -> profiles`` to the file as it is now,
        under its lock, with the in-memory Default stored when the file has
        none. False (reported) when the file cannot be written or the
        change declined."""
        default = self._default if self._default is not None else self.current()

        def apply(current: Profiles) -> Profiles | None:
            return change(profiles.with_default(current, default))
        try:
            updated = profiles.update(apply)
        except profiles.LibraryReadOnly as exc:
            self._stored, _ = profiles.load()
            self.report("warning", str(exc))
            self._changed()
            return False
        except (OSError, ValueError) as exc:
            self.report("warning", f"The profile library was not saved: {exc}")
            return False
        if updated is None:
            return False
        self._stored = updated
        self._changed()
        return True

    def set_category_override(self, type_name: str, category: str | None) -> bool:
        mod = self.current().mod_folder
        return self._write(lambda library: profiles.with_category_override(library, mod, type_name, category))

    def _ask_name(self, title: str, default: str = "") -> str | None:
        name = self.prompts.text(title, "Name", default)
        if name is None or not name.strip():
            return None
        return name.strip()

    def save_as(self) -> bool:
        state = _writable(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        name = self._ask_name("Save profile")
        if name is None:
            return False
        current = profiles.load()[0]
        replacing = profiles.with_default(current, self._default or self.current()).get(name) is not None
        if replacing and self.prompts.ask("Save profile", f"Replace the profile {name}?",
                                          buttons=("Replace", "Cancel"), default="Cancel") != "Replace":
            return False
        values = self.current()
        conflict = []

        def add(library: Profiles) -> Profiles | None:
            # Checked again under the lock: another window may have saved
            # this name since the question (never replaced unasked).
            if not replacing and library.get(name) is not None and name != DEFAULT:
                conflict.append(f"A profile named {name} was saved meanwhile; choose another name")
                return None
            return profiles.upsert(library, Profile(name, values.mod_folder, values.game_folder, values.test_slot))
        if not self._write(add):
            for text in conflict:
                self.report("warning", text)
            return False
        self._remember(name)
        self._select(name)
        self.report("info", f"Saved profile {name}")
        return True

    def update(self) -> bool:
        state = _writable(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        name = self.get("active")
        values = self.current()
        if not self._write(lambda library: profiles.upsert(
                library, Profile(name, values.mod_folder, values.game_folder, values.test_slot))):
            return False
        self.report("info", f"Updated profile {name} from the current settings")
        return True

    def rename(self) -> bool:
        state = _named(NO_DEFAULT_RENAME)(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        old = self.get("active")
        name = self._ask_name("Rename profile", old)
        if name is None or name == old:
            return False
        conflict = []

        def rename(library: Profiles) -> Profiles | None:
            if library.get(old) is None:
                conflict.append(f"The profile {old} is no longer in the library")
                return None
            try:
                return profiles.renamed(library, old, name)
            except ValueError as exc:
                conflict.append(str(exc))
                return None
        if not self._write(rename):
            for text in conflict:
                self.report("warning", text)
            return False
        self._remember(name)
        self._select(name)
        self.report("info", f"Renamed profile {old} to {name}")
        return True

    def delete(self) -> bool:
        state = _named(profiles.DEFAULT_REASON)(self)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        name = self.get("active")
        # Default replaces the deleted profile through the switch, so its
        # folders are checked before anything changes.
        default = self.library.get(DEFAULT)
        problem = profiles.problems(default) if default is not None else ""
        if problem:
            self.report("warning", f"The profile {name} was not deleted: Default cannot be applied ({problem}); "
                                   f"switch to another profile first")
            return False
        if self.prompts.ask("Delete profile", f"Delete the profile {name}?", buttons=("Delete", "Cancel"),
                            default="Cancel") != "Delete":
            return False
        if not self._write(lambda library: profiles.removed(library, name)):
            return False
        if not self.switch(DEFAULT):
            # Default became unusable since the check: the settings stay
            # the deleted profile's, marked unapplied, so choosing Default
            # still applies it.
            self._unapplied = True
            self._remember(DEFAULT)
            self._select(DEFAULT)
            self.report("warning", f"Deleted profile {name}; its settings stay until Default can be applied")
            return True
        self.report("info", f"Deleted profile {name}; Default applied")
        return True
