"""Setting and command schema shared by both shells (the design notes recorded test results).

Each controller declares its settings and commands once. Providers (choices,
applicability, availability, validation, value state and dynamic ranges) are
callables that take the controller; shells evaluate them when they refresh,
so both shells show the same state and the same reasons.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Callable, Literal
from itertools import combinations
from collections.abc import Callable


class StateSource(str, Enum):
    TOOL = "tool"
    VIEW = "view"
    SESSION = "session"
    RECORDS = "records"


class CommitPolicy(str, Enum):
    IMMEDIATE = "immediate"
    EDITING_FINISHED = "editing-finished"
    EXPLICIT = "explicit"
    PREVIEW = "preview"


class ValueState(str, Enum):
    CONCRETE = "concrete"
    UNSET = "unset"
    MIXED = "mixed"


class Visibility(str, Enum):
    ENABLED = "enabled"
    READ_ONLY = "read-only"
    HIDDEN = "hidden"


@dataclass(frozen=True)
class Applicability:
    visibility: Visibility = Visibility.ENABLED
    reason: str = ""
    tooltip: str | None = None  # None leaves the widget's own tooltip alone

    @property
    def enabled(self) -> bool:
        return self.visibility is Visibility.ENABLED

    @property
    def hidden(self) -> bool:
        return self.visibility is Visibility.HIDDEN

    @classmethod
    def when(cls, condition: bool, reason: str = "", tooltip: str | None = None) -> Applicability:
        if condition:
            return cls(Visibility.ENABLED, "", tooltip)
        return cls(Visibility.READ_ONLY, reason, tooltip)


ENABLED = Applicability()


@dataclass(frozen=True)
class Choice:
    value: Any
    label: str
    enabled: bool = True
    reason: str = ""


@dataclass(frozen=True)
class Parameter:
    name: str
    type: type
    label: str


def _provided(provider: Callable[..., Any] | tuple[float | str | tuple[int | str, str], ...] | None,
              controller) -> tuple | None:
    return provider(controller) if callable(provider) else provider


_GENERATED = {bool: "bool", int: "int", float: "float", str: "text", "segmented": "segmented"}


@dataclass(frozen=True)
class NumericPresentation:
    """Modern number formatting and gestures, in displayed units."""

    display_decimals: int = 3
    suffix: str = ""
    display_factor: float = 1
    step: float | None = None
    slider_range: tuple[float, float] | None = None
    response: Literal["linear", "log"] = "linear"
    zero_label: str = ""
    unit: str = ""
    log_offset: float = 0


PERCENT_PER_RATIO = 100
PERCENT_RATIO_PRESENTATION = NumericPresentation(
    display_decimals=1, suffix="%", display_factor=PERCENT_PER_RATIO, step=1,
    slider_range=(0, PERCENT_PER_RATIO),
)
ANGLE_PRESENTATION = NumericPresentation(
    display_decimals=1, suffix="°", step=1, slider_range=(-math.inf, math.inf),
)
WORLD_POSITION_PRESENTATION = NumericPresentation(step=.1, unit="world units")


@dataclass(frozen=True)
class Setting:
    name: str
    type: type
    default: Any
    label: str
    group: str
    pane_order: int
    state_source: StateSource = StateSource.TOOL
    editor_id: str = ""
    range: Any = None
    decimals: int | None = None
    choices: Any = None
    applicability: Callable | None = None
    validation: Callable | None = None
    commit_policy: CommitPolicy = CommitPolicy.IMMEDIATE
    value_state: Callable | None = None
    target_document: str | None = None
    legacy_alias: str | None = None
    modern: bool = False
    surface: str = "details"
    tooltip: str | None = None             # the control's tooltip; the label when None (Decision 12)
    # True when no other controller's provider (applicability, choices,
    # range, value state, command availability) reads this value, so a change
    # re-syncs only its own controller's bindings and commands. A playback
    # frame changes 30 times a second and must not re-sync the whole editor.
    # tests/test_controller_locality.py walks every registered provider and
    # fails when one reads another controller's local setting.
    local: bool = False
    presentation: NumericPresentation | None = None

    @property
    def editor(self) -> str:
        if self.editor_id:
            return self.editor_id
        if self.choices is not None:
            return "choice"
        return _GENERATED.get(self.type, "text")

    @property
    def bespoke(self) -> bool:
        return self.editor not in ("choice", *_GENERATED.values())

    def applies(self, controller) -> Applicability:
        return self.applicability(controller) if self.applicability is not None else ENABLED

    def choice_list(self, controller) -> tuple:
        if self.choices is None:
            return ()
        return tuple(item if isinstance(item, Choice) else Choice(item, item) if isinstance(item, str) else Choice(*item)
                     for item in _provided(self.choices, controller))

    def bounds(self, controller) -> tuple[float, float] | None:
        return _provided(self.range, controller)

    def state_of(self, controller) -> ValueState:
        return self.value_state(controller) if self.value_state is not None else ValueState.CONCRETE

    def coerce(self, value):
        if value is None or self.type is object:
            return value
        if self.type is bool:
            return bool(value)
        if self.type is int:
            return int(value)
        if self.type is float:
            value = float(value)
            return round(value, self.decimals) if self.decimals is not None else value
        if self.type is str:
            return str(value)
        return value

    def check(self, controller, value) -> str:
        """'' when value is acceptable, otherwise the reason it is not."""
        if value is None:
            return "" if self.default is None or self.type is object else "A value is required"
        try:
            coerced = self.coerce(value)
        except (TypeError, ValueError):
            return f"Expected {self.type.__name__}"
        if isinstance(coerced, float) and not math.isfinite(coerced):
            return "Expected a finite number"
        bounds = self.bounds(controller)
        if (bounds is not None and isinstance(coerced, (int, float))
                and not isinstance(coerced, bool)):
            low, high = bounds
            if not low <= coerced <= high:
                return f"Expected {low}..{high}"
        if self.validation is not None:
            return self.validation(controller, coerced) or ""
        return ""


@dataclass(frozen=True)
class Command:
    id: str
    label: str
    handler: str
    target_document: str = "map"           # "map", "cinematic", "replay" or "none"
    parameters: tuple = ()
    availability: Callable | None = None   # controller -> Applicability (reason = unavailable_reason)
    shortcut: tuple = ()
    legacy_alias: str | None = None
    modern: bool = False
    scope: str = "global"                 # "window" also suppresses shortcuts in text editors
    tooltip: str | None = None             # the trigger's tooltip and the menu status tip; the label when None
    # The availability reads the view: its camera or centre (Place at view
    # centre). No setting announces a camera move, so the window calls
    # Controllers.view_moved() once per turn after the view moves (navigation,
    # look-through playback, a view switch) and binders re-check these only.
    reads_view: bool = False
    handler_args: tuple[object, ...] = ()  # arguments fixed by this command, not supplied by its caller

    @property
    def plain_label(self) -> str:
        """The label without its menu mnemonic marker."""
        return self.label.replace("&", "")

    @property
    def description(self) -> str:
        return self.tooltip or self.plain_label

    def state(self, controller) -> Applicability:
        return self.availability(controller) if self.availability is not None else ENABLED


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class GestureEntry:
    id: str
    operation_id: str
    command_id: str | None
    tools: frozenset[str] | None
    trigger: str
    buttons: frozenset[str]
    key: str | None
    modifiers: frozenset[str]
    ignored_modifiers: frozenset[str]
    scope: str
    priority: int
    enabled: bool = True
    reason: str = ""
    modes: frozenset[str] | None = None


def _sequence(key: str) -> str:
    return {"std:Open": "Ctrl+O", "std:Quit": "Ctrl+Q"}.get(key, key)


def _modifier_overlap(a: GestureEntry, b: GestureEntry) -> bool:
    universe = tuple(a.modifiers | b.modifiers | a.ignored_modifiers | b.ignored_modifiers)
    return any(frozenset(mods) - a.ignored_modifiers == a.modifiers
               and frozenset(mods) - b.ignored_modifiers == b.modifiers
               for size in range(len(universe) + 1) for mods in combinations(universe, size))


class Registry:
    """Every controller's settings (keyed "<controller id>.<name>") and commands."""

    def __init__(self) -> None:
        self._controllers = {}
        self._settings = {}
        self._commands = {}
        self._gestures = {}

    def add(self, controller) -> None:
        if not controller.id or controller.id in self._controllers:
            raise SchemaError(f"Duplicate or empty controller id: {controller.id!r}")
        settings = {}
        for setting in controller.SETTINGS:
            key = f"{controller.id}.{setting.name}"
            if key in self._settings or key in settings:
                raise SchemaError(f"Duplicate setting {key}")
            settings[key] = (controller, setting)
        commands = {}
        for command in controller.COMMANDS:
            if command.id in self._commands or command.id in commands:
                raise SchemaError(f"Duplicate command {command.id}")
            if not callable(getattr(controller, command.handler, None)):
                raise SchemaError(f"{command.id}: {type(controller).__name__} has no handler "
                                  f"{command.handler}")
            commands[command.id] = (controller, command)
        self._controllers[controller.id] = controller
        self._settings.update(settings)
        self._commands.update(commands)
        for command in controller.COMMANDS:
            if command.scope not in ("global", "window", "viewport"):
                raise SchemaError(f"Invalid scope for {command.id}")
            for key in command.shortcut:
                pieces = _sequence(key).split("+")
                self.add_gesture(GestureEntry(f"{command.id}:{key}", command.id, command.id, None,
                    "shortcut", frozenset(), pieces[-1], frozenset(pieces[:-1]), frozenset(), command.scope, 0))

    def controllers(self) -> tuple:
        return tuple(self._controllers.values())

    def controller(self, controller_id: str):
        return self._controllers[controller_id]

    def setting(self, key: str) -> tuple:
        try:
            return self._settings[key]
        except KeyError:
            raise SchemaError(f"Unknown setting {key}") from None

    def command(self, command_id: str):
        try:
            return self._commands[command_id]
        except KeyError:
            raise SchemaError(f"Unknown command {command_id}") from None

    def settings(self) -> tuple[tuple[str, tuple], ...]:
        return tuple(self._settings.items())

    def commands(self) -> tuple[tuple[str, tuple], ...]:
        return tuple(self._commands.items())

    def state(self, command_id: str) -> Applicability:
        controller, command = self.command(command_id)
        return command.state(controller)

    def run(self, command_id: str, **parameters):
        controller, command = self.command(command_id)
        state = command.state(controller)
        if not state.enabled:
            controller.report("warning", state.reason or f"{command.label} is unavailable")
            return None
        return getattr(controller, command.handler)(*command.handler_args, **parameters)

    def bindings(self) -> dict[str, list[tuple]]:
        result = {}
        for cid, (_, command) in self._commands.items():
            for key in command.shortcut:
                result.setdefault(_sequence(key), []).append((cid, command.scope))
        return result

    def add_gesture(self, entry: GestureEntry) -> None:
        if not entry.id or entry.id in self._gestures:
            raise SchemaError(f"Duplicate or empty gesture id: {entry.id}")
        if entry.command_id is not None and entry.command_id not in self._commands:
            raise SchemaError(f"{entry.id}: unknown command {entry.command_id}")
        if entry.scope not in ("global", "window", "viewport"):
            raise SchemaError(f"{entry.id}: invalid scope")
        self._gestures[entry.id] = entry

    def gestures(self) -> tuple[GestureEntry, ...]:
        return tuple(self._gestures.values())

    def _gesture_available(self, entry: GestureEntry, tool: str | None = None) -> bool:
        if entry.operation_id == "terrain.line":
            return self._controllers["height"].hub.strokes.line_start(tool) is not None
        controller = self._controllers.get(entry.operation_id.partition(".")[0])
        predicate = getattr(controller,"gesture_available",None)
        return predicate(entry) if predicate is not None else True

    def lookup_gesture(self, *, tool: str | None, trigger: str, buttons: frozenset | frozenset[str], key: str | None,
                       modifiers: frozenset | frozenset[str], scope: str,
                       mode: str | None = None) -> GestureEntry | None:
        matches = [g for g in self.gestures() if g.enabled and g.scope == scope and g.trigger == trigger
                   and g.buttons == buttons and g.key == key and (g.tools is None or tool in g.tools)
                   and (g.modes is None or mode in g.modes) and self._gesture_available(g, tool)
                   and modifiers - g.ignored_modifiers == g.modifiers]
        if not matches:
            return None
        priority = max(g.priority for g in matches)
        best = [g for g in matches if g.priority == priority]
        if len(best) != 1:
            raise SchemaError("Ambiguous gestures: " + ", ".join(g.id for g in best))
        return best[0]

    def gesture_conflicts(self) -> list:
        conflicts = []
        for a, b in combinations(self.gestures(), 2):
            if (a.priority != b.priority or a.trigger != b.trigger or a.buttons != b.buttons or a.key != b.key
                    or (a.tools is not None and b.tools is not None and not a.tools & b.tools)
                    or (a.modes is not None and b.modes is not None and not a.modes & b.modes)):
                continue
            if _modifier_overlap(a, b):
                conflicts.append(f"Overlapping gestures: {a.id}, {b.id}")
        return conflicts

    def conflicts(self) -> list:
        return self.gesture_conflicts()

    def find(self, text: str) -> tuple[str, ...]:
        """Keys and command ids whose label or legacy alias contains text (the palette's matcher)."""
        needle = text.casefold()
        found = [key for key, (_, setting) in self._settings.items()
                 if needle in setting.label.casefold() or needle in (setting.legacy_alias or "").casefold()]
        found += [entry.id for entry in self.search(text) if entry.kind == "command"]
        return tuple(found)

    def search(self, text: str, limit: int = 50) -> list:
        from .search import search_registry
        return search_registry(self, text, limit)
