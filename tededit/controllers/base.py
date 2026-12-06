"""Tool-controller base (the design notes recorded test results).

A controller holds its tool's settings as declared in SETTINGS, performs edits
through the session's documents and their undo histories, and reports through
status(level, text). It owns no widget; shells bind widgets to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Sequence

from PySide6.QtCore import QObject, Signal

from .. import kernel
from .schema import StateSource

if TYPE_CHECKING:
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument
    from ..ui.prompts import QtPrompts
    from .schema import Applicability, Setting


class Prompts:
    """Headless prompts: queued answers for tests, defaults otherwise."""

    def __init__(self) -> None:
        self.asked = []
        self.answers = []
        self.paths = []

    def _answer(self, kind: str, title: str, text: str, default: str) -> str | None:
        self.asked.append((kind, title, text))
        return self.answers.pop(0) if self.answers else default

    def confirm(self, title: str, text: str, *, buttons: tuple[str, str] = ("Yes", "No"), default: str = "No") -> bool:
        return self.ask(title, text, buttons=buttons, default=default) == buttons[0]

    def ask(self, title: str, text: str, *, buttons: tuple[str, ...] = ("Save", "Discard", "Cancel"),
            default: str = "Cancel") -> str:
        return self._answer("ask", title, text, default)

    def warn(self, title: str, text: str) -> None:
        self.asked.append(("warn", title, text))

    def error(self, title: str, text: str) -> None:
        self.asked.append(("error", title, text))

    def text(self, title: str, label: str, default: str = "") -> str | None:
        """A line of text, or None when cancelled (headless: the queued
        answer, else ``default``)."""
        return self._answer("text", title, label, default)

    def choose(self, title: str, label: str, items: Sequence[str], default: str = "") -> str | None:
        """One of ``items``, or None when cancelled (headless: the queued
        answer, else ``default``)."""
        return self._answer("choose", title, label, default)

    def choose_open(self, title: str, directory: str, pattern: str) -> str | None:
        self.asked.append(("open", title, pattern))
        return self.paths.pop(0) if self.paths else ""

    def choose_save(self, title: str, directory: str, pattern: str) -> str | None:
        self.asked.append(("save", title, pattern))
        return self.paths.pop(0) if self.paths else ""

    def choose_open_many(self, title: str, directory: str, pattern: str) -> tuple[str, ...]:
        """Several files, () when cancelled (headless: the queued answer, a
        sequence of paths or one path, else none)."""
        self.asked.append(("open_many", title, pattern))
        answer = self.paths.pop(0) if self.paths else ()
        if isinstance(answer, str):
            return (answer,) if answer else ()
        return tuple(str(path) for path in answer)

    def choose_folder(self, title: str, directory: str) -> str | None:
        self.asked.append(("folder", title, directory))
        return self.paths.pop(0) if self.paths else ""


class ToolController(QObject):
    changed = Signal(str)
    status = Signal(str, str)
    availability_changed = Signal()
    # The view moved: re-check the commands whose availability reads it
    # (Command.reads_view); emitted by Controllers.view_moved.
    view_availability_changed = Signal()
    # Live colour preview (I11): (kernel field name, rgb or None to clear),
    # routed by the window to the 3D view; the second says the preview was
    # cancelled from outside the dialog (a shell swap, a map replacement).
    colour_override = Signal(str, object)
    colour_preview_cancelled = Signal()

    id = ""
    title = ""
    attribute = ""
    rail = None
    legacy_tools = ()
    session_tools = ()
    SETTINGS = ()
    COMMANDS = ()

    def __init__(self, hub) -> None:
        super().__init__(hub.session)
        self.hub = hub
        self.session = hub.session
        self.configured = None
        self._has_configuration = False
        self._settings = {setting.name: setting for setting in self.SETTINGS}
        self._values = {setting.name: setting.default for setting in self.SETTINGS}
        self._previews = {}

    @property
    def host(self):
        return self.hub.host

    @property
    def prompts(self) -> Prompts | QtPrompts:
        return self.hub.prompts

    @property
    def map_document(self):
        """Only a never-configured controller follows the session implicitly.
        configure(None) explicitly disables it even while a session map exists."""
        return self.configured if self._has_configuration else self.session.map_document

    def attached(self) -> None:
        """Called once every controller of the hub exists."""

    def configure(self, document) -> None:
        self.cancel_colour_preview()
        self.configured = document
        self._has_configuration = True
        self.request_refresh()

    # Live colour preview (I11). The override lives on the map document as a
    # transient (outside its bytes and history); the 3D view re-reads it.
    def preview_field(self, name: str) -> None:
        """The kernel field a colour setting previews through, or None when
        the swatch alone previews (the water controller names its records)."""
        return None

    def preview_colour(self, field: str, rgb: tuple[float, float, float]) -> bool:
        doc = self.map_document
        if doc is None or not hasattr(doc, "colour_overrides"):
            return False
        self._colour_preview = field
        doc.colour_overrides[field] = tuple(float(v) for v in rgb)
        self.colour_override.emit(field, doc.colour_overrides[field])
        return True

    def end_colour_preview(self) -> None:
        """Clear the override without reporting a cancel (after OK committed)."""
        field = getattr(self, "_colour_preview", None)
        self._colour_preview = None
        if field is None:
            return
        doc = self.map_document
        if doc is not None and hasattr(doc, "colour_overrides"):
            doc.colour_overrides.pop(field, None)
        self.colour_override.emit(field, None)

    def colour_dialog_opened(self) -> None:
        """A previewer's dialog is open on this controller (routed or not), so
        cancel_colour_preview reaches it through colour_preview_cancelled."""
        self._colour_dialogs = getattr(self, "_colour_dialogs", 0) + 1

    def colour_dialog_closed(self) -> None:
        self._colour_dialogs = max(0, getattr(self, "_colour_dialogs", 0) - 1)

    def cancel_colour_preview(self) -> None:
        routed = getattr(self, "_colour_preview", None) is not None
        if routed:
            self.end_colour_preview()
        if routed or getattr(self, "_colour_dialogs", 0):
            self.colour_preview_cancelled.emit()

    # Setting names whose change re-reads every label of this controller
    # (label_for); empty for the static schema labels.
    RELABEL_ON = ()

    def setting(self, name: str) -> Setting:
        return self._settings[name]

    def get_numeric_record_indices(self, name: str) -> tuple[int, ...]:
        """Empty indices mean the document alone identifies this setting's record."""
        return ()

    def label_for(self, name: str) -> str:
        """The label a shell shows for a setting now; the schema label unless
        a subclass relabels (water fields per Render Mode, Decision 11)."""
        return self._settings[name].label

    def get(self, name: str):
        setting = self._settings[name]
        if setting.state_source is StateSource.RECORDS and hasattr(self, "record_value"):
            return self.record_value(name)
        return self._values[name]

    def set(self, name: str, value: object, *, force: bool = False) -> bool:
        from ..original_limits import constrain_tool
        view = getattr(self.hub, "view", None)
        if view is not None and view.get("original_limits"):
            value = constrain_tool(f"{self.id}.{name}", value)
        value = self.normalize_edit(name, value)
        setting = self._settings[name]
        error = setting.check(self, value)
        if error:
            self.report("warning", f"{setting.label}: {error}")
            return False
        value = setting.coerce(value)
        if setting.state_source is StateSource.RECORDS and hasattr(self, "commit_record"):
            return bool(self.commit_record(name, value))
        if self._values.get(name) == value and not force:
            return True
        self._values[name] = value
        self.changed.emit(name)
        return True

    def normalize_edit(self, name: str, value: object) -> object:
        """Dependent constraints run after optional compatibility bounds, only on edits."""
        return value

    def load(self, values) -> None:
        """Replace several values at once (a record load), then announce each change."""
        changed = [name for name, value in values.items() if self._values.get(name) != value]
        self._values.update(values)
        for name in changed:
            self.changed.emit(name)

    def preview(self, name: str, value: float) -> None:
        self._previews.setdefault(name, self._values[name])
        self._values[name] = self._settings[name].coerce(value)
        self.changed.emit(name)

    def commit_preview(self, name: str) -> bool:
        self._previews.pop(name, None)
        return True

    def cancel_preview(self, name: str) -> None:
        if name in self._previews:
            self._values[name] = self._previews.pop(name)
            self.changed.emit(name)

    def applicability(self, name: str) -> Applicability:
        return self._settings[name].applies(self)

    def choices(self, name: str) -> tuple:
        return self._settings[name].choice_list(self)

    def command_state(self, command_id: str) -> Applicability:
        return next(command for command in self.COMMANDS if command.id == command_id).state(self)

    def report(self, level: str, text: str) -> None:
        self.status.emit(level, text)

    def guarded(self, prefix: str, operation: Callable[..., Any]):
        """Run operation; report a refusal or failure instead of raising (§6)."""
        try:
            return operation()
        except Exception as exc:
            message = kernel.error_message(exc)
            self.report("error", f"{prefix}: {message}" if prefix else message)
            return None

    def refresh(self) -> None:
        self.availability_changed.emit()

    def request_refresh(self) -> None:
        request = getattr(self.hub, "request_refresh", None)
        if request is None:
            self.refresh()
        else:
            request(self)

    def close_transients(self) -> None:
        """Cancel uncommitted previews; subclasses also drop transient gestures."""
        for name in tuple(self._previews):
            self.cancel_preview(name)
        self.cancel_colour_preview()

    def values(self) -> dict[str, float | str | None]:
        return dict(self._values)

    def apply_pending(self, document: CinematicDocument | MapDocument | ReplayDocument, kind: str,
                      operation: Callable[..., Any]) -> int | None:
        expected = self.map_document if kind == "map" else self.session.document(kind)
        if expected is not document:
            raise ValueError("The pending edit's document was replaced")
        self.session.set_target(kind)
        try:
            result = operation(document)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            raise
        self.request_refresh()
        return result
