"""Decals, Tracks and AI Zones (the design notes recorded test results).

Each controller holds its family's selected record and the field values its
record panel edits (loaded from the record, applied by an explicit command),
evaluates the kernel gates, and runs the commands. View effects go through
host hooks the main window provides; without a host they are skipped.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

if TYPE_CHECKING:
    from ..document import MapDocument
    from ..features import ZoneInfo
    import numpy as np
    from . import Controllers
    from ..features import DecalInfo, TrackInfo, ZoneInfo
    from ..history import Stroke
    from ..model import MapModel

from PySide6.QtCore import Signal

from .. import kernel
from ..features import (HINT_TOKENS, PendingTrack, capability, connection_code, connection_types,
                        zone_brush_cells)
from ..raster import grid_to_world, world_to_grid
from .base import ToolController
from .feature_tools import DecalDrag, PointDrag, ZoneStroke
from .schema import (ANGLE_PRESENTATION, PERCENT_RATIO_PRESENTATION, Applicability, Command,
                     CommitPolicy, NumericPresentation, Setting, StateSource)

DECAL_ANGLE_TRACK_RANGE_DEGREES = (-360, 360)

BUTTONS = {
    "decals": {"Place decal": "add", "Place decal at view centre": "place_centre", "Move": "move", "Rotate": "rotate", "Scale": "scale",
               "Apply fields": "set", "Delete decal": "delete"},
    "tracks": {"New track": "new_track", "Finish track": "finish_track",
               "Cancel track": "cancel_track", "Browse texture": "browse_texture", "Set texture": "set_texture", "Add track": "add", "Add point": "add_point", "Move point": "move_point",
               "Delete point": "delete_point", "Apply properties": "set", "Delete track": "delete",
               "Apply point width": "set_point", "Apply track width": "set_width",
               "Apply river passability": "apply_river_passability"},
    "zones": {"Add zone": "add", "Apply parameters": "set", "Add hint": "add_hint",
              "Remove hint": "remove_hint", "Replace token": "replace_hint", "Delete zone": "delete",
              "Apply hint value": "set_hint_value", "Paint cells": "paint_cells",
              "Erase cells": "erase_cells", "Connect": "connect", "Set centre": "set_centre",
              "Mark All As User Defined": "mark_all_user_defined", "Reset AI Hint Zones": "reset", "Reset connections": "reset_connections", "Auto connect": "auto_connect", "Generate zones": "generate"},
}
ZONE_MODES = ("paint_cells", "erase_cells", "connect", "set_centre")
ZONE_MODE_LABELS = {"paint_cells": "Paint", "erase_cells": "Erase", "connect": "Connect", "set_centre": "Set centre"}
ZONE_SETTINGS = ("brush", "cell_radius", "connection_type", "preserve")
ZONE_MODE_STATUS = {"paint_cells": "Drag to paint unowned cells into the selected zone",
                    "erase_cells": "Drag to erase cells from the selected zone",
                    "connect": "Click another zone to toggle the selected connection type",
                    "set_centre": "Click to set the selected zone centre"}
READ_ONLY = {"decals": (), "tracks": ("counts",), "zones": ("centre", "identity", "connections", "counts")}
FEATURE_DETAILS_LEAD: dict[str, tuple[str, ...]] = {
    "decals": ("record", "picker", "angle", "scale_lock", "scale_x", "scale_y"),
    "tracks": ("record", "segment_width", "opacity"),
    "zones": ("record", "name"),
}
TRACK_TEXTURE_MOTION_KEYS = ("u_scroll", "v_scroll")
DECAL_PLACEMENT = ("render_mode", "angle", "scale_x", "scale_y", "intensity", "column", "row")
TRACK_RANGES = {"u_scroll": (-1, 1), "v_scroll": (-1, 1), "opacity": (0, 1), "start_opacity": (0, 1),
                "end_opacity": (0, 1), "edge1_opacity": (0, 1), "edge2_opacity": (0, 1),
                "u_stretch": (0, 1000), "z_adjust": (0, 1000)}
# Inventory §13: the editor's thirteen names; the kernel also accepts 13, which
# draws nothing (d3d/prims.py SKIPPED_MODES).
DECAL_RENDER_MODES = ("Opaque", "Add", "Alpha", "Modulate", "Depth Sprite Add", "Depth Sprite Alpha",
                      "Depth Sprite Modulate", "Diffuse Alpha", "Stencil Darken", "Stencil Darken Blur",
                      "Heat", "Particle_Bump_Alpha", "Decal_Bump_Alpha", "13 (no effect)")
LAND_ONLY = "Decals, tracks and AI zones exist on land maps only"
ATLAS_MISSING = "The decal atlas D_MASTER_DECAL was not found in the game data"
NO_TERRAIN = "Point at the terrain to place a decal"
PENDING_OPEN = "Finish or cancel the pending track first"
NO_TRACK = "Select a track or start one with Ctrl+Shift+click"
NO_ZONE = "Select a zone"
ATLAS_CELLS = 4


def _text(value: int | str | tuple[float | tuple[int, int], ...] | None) -> str:
    return "" if value is None else str(value)


def _connection_choices(controller: ZonesController) -> tuple[tuple[str, str], ...]:
    try:
        return tuple((name, name) for name in connection_types().values())
    except (ImportError, RuntimeError):
        return ()  # A missing kernel still permits opening the editor.


def _field(name: str, type: type, default: object, label: str, order: int, *,
           range: tuple[float, float] | None = None, choices: tuple[tuple[object, str], ...] | None = None,
           tool: bool = False, group: str = "Record", surface: str = "details",
           presentation: NumericPresentation | None = None) -> Setting:
    return Setting(name, type, default, label, group, order, surface=surface,
                   state_source=StateSource.TOOL if tool else StateSource.RECORDS,
                   # These values are controller drafts. The Apply commands
                   # commit them to the document; the binder must deliver edits
                   # to this buffer rather than keep a second explicit draft.
                   commit_policy=(CommitPolicy.EDITING_FINISHED if type is float else CommitPolicy.IMMEDIATE),
                   range=range, choices=choices, presentation=presentation,
                   applicability=lambda c, k=name: c.field_gate(k))


def _view(name: str, label: str, group: str, order: int, editor_id: str, *, surface: str = "details") -> Setting:
    """A setting whose bespoke editor reads and sets controller state (the record
    list, the picker, the point list, the hint table) rather than a draft value."""
    return Setting(name, object, None, label, group, order, editor_id=editor_id, surface=surface,
                   applicability=lambda controller: controller.selector_applicability(name))


def _zone_mode_choices(controller: ZonesController) -> tuple[tuple[str, str, bool, str] | tuple[str, str], ...]:
    return (("", "None"), *((mode, label, controller.gate(mode).enabled, controller.gate(mode).reason)
                            for mode, label in ZONE_MODE_LABELS.items()))


# The editor's names for commands TED-Edit labels differently (palette aliases).
COMMAND_ALIASES = {"zones.generate": "Automatically Generate AI Hint Zones"}


def _commands(family: str) -> tuple[Command, ...]:
    return tuple(Command(f"{family}.{command}", label, f"cmd_{command}",
                         legacy_alias=COMMAND_ALIASES.get(f"{family}.{command}"),
                         availability=lambda c, command=command: c.gate(command))
                 for label, command in BUTTONS[family].items())


class FeatureController(ToolController):
    record_loaded = Signal()
    family = ""

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.model = None
        self.editable_land = False
        self.record = -1

    # Host hooks.
    def _host(self, name: str, *args) -> tuple[float, float] | None:
        hook = getattr(self.host, name, None)
        return hook(*args) if callable(hook) else None

    def _run(self, operation: Callable[..., Any]):
        try:
            return operation()
        except Exception as exc:
            self.report("error", f"Feature edit refused: {kernel.error_message(exc)}")
            return None

    # Records and selection.
    def selector_applicability(self, name: str) -> Applicability:
        if name == "record":
            return Applicability.when(bool(self.records()), self.error() or "No records")
        if name == "point":
            return Applicability.when(self.current() is not None and bool(self.current().points),
                                      "Select a track with control points")
        return Applicability()

    def records(self) -> tuple:
        return getattr(self.model, self.family, None) or ()

    def current(self) -> DecalInfo | TrackInfo | ZoneInfo | None:
        records = self.records()
        return records[self.record] if 0 <= self.record < len(records) else None

    def kind(self) -> str:
        return self.model.kind if self.model is not None else "unknown"

    def record_label(self, record: DecalInfo) -> str:
        return "Decal"

    def labels(self) -> list:
        return [f"{i}: {self.record_label(record) or '(unnamed)'}" for i, record in enumerate(self.records())]

    def error(self) -> str:
        return self.model.errors.get(self.family, "") if self.model is not None else "Open a map"

    def notice(self) -> str:
        error = self.error()
        return (error + "\n" if error else "") + capability(self.family, self.kind()).reason

    def configure_model(self, model: MapModel | None, editable_land: bool = False) -> None:
        self.model, self.editable_land = model, editable_land
        self.record = min(max(0, self.record), len(self.records()) - 1)
        self.load_record()

    def select_record(self, index: int) -> None:
        self.record = index if 0 <= index < len(self.records()) else -1
        self.load_record()

    def get_numeric_record_indices(self, name: str) -> tuple[int, ...]:
        return (self.record,)

    # The record list (editor feature_record) reads and sets the selection.
    def get(self, name: str) -> float | str | tuple[float, float, float] | None:
        if name == "record":
            return self.record
        return super().get(name)

    def set(self, name: str, value: float | str, *, force: bool = False) -> bool:
        if name == "record":
            return self.choose(value)
        return super().set(name, value, force=force)

    def choose(self, index: int, point: float = -1) -> bool:
        """Select a record from a record list, as the Legacy dock's list does:
        the tool follows and every view selects it."""
        self.select_record(index if type(index) is int else -1)
        if self.record >= 0:
            self._host("feature_chosen", self.family, self.record, point)
        return self.record >= 0

    def record_values(self, record):
        return {}

    def _reset(self, setting: Setting) -> Any:
        if setting.type is object:
            return None
        if setting.choices is not None:
            return None
        return "" if setting.type is str else False if setting.type is bool else 0

    def _fit(self, name: str, value: Any) -> Any:
        """The value the old panel's control would show (spins clamp, unknown choices clear)."""
        setting: Setting = self._settings[name]
        if setting.type is object:
            return value
        if setting.choices is not None:
            return value if value in [choice.value for choice in setting.choice_list(self)] else None
        if setting.type is str:
            return _text(value)
        if setting.type is bool:
            return bool(value)
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 0.0
        if not math.isfinite(number):
            number = 0.0
        bounds = setting.bounds(self)
        if bounds is not None:
            number = min(max(number, bounds[0]), bounds[1])
        return int(number) if setting.type is int else number

    def load_record(self) -> None:
        values = {setting.name: self._reset(setting) for setting in self.SETTINGS
                  if setting.state_source is StateSource.RECORDS}
        values.update(self.record_values(self.current()))
        self.load({name: self._fit(name, value) for name, value in values.items()})
        self.record_loaded.emit()
        self.request_refresh()

    def position(self, key):
        return tuple(float(v.strip()) for v in self.get(key).strip("()[] ").split(","))

    # Gates (formerly FeaturesDock._gates).
    def _available(self) -> bool:
        model = self.model
        return model is not None and self.family not in model.errors and getattr(model, self.family, None) is not None

    def command_selected(self, command, selected, records, kind):
        return selected

    GATE_ALIASES = {"finish_track": "new_track", "cancel_track": "new_track", "place_centre": "add",
                    "browse_texture": "set_texture", "mark_all_user_defined": "set", "reset": "reset_connections"}

    def gate(self, command: str) -> Applicability:
        kind, records = self.kind(), getattr(self.model, self.family, None)
        gate = capability(self.family, kind, self.GATE_ALIASES.get(command, command))
        selected = self.command_selected(command, self.record >= 0 or (self.family == "decals" and command == "add"),
                                         records, kind)
        enabled = self._available() and selected and (gate.enabled or command == "cancel_track")
        reason = "" if command == "cancel_track" else gate.reason
        if not reason and not selected:
            reason = "Place at least three points" if command == "finish_track" else "Select a record"
        return Applicability.when(enabled, reason or "Unavailable", reason)

    def field_command(self, key):
        return "set"

    def field_enabled(self, key: str, enabled: bool, available: bool, kind: str) -> bool:
        return enabled

    def field_gate(self, key: str) -> Applicability:
        kind, index, available = self.kind(), self.record, self._available()
        command = self.field_command(key)
        gate = capability(self.family, kind, command)
        if self.family == "decals" and command == "add" and not gate.enabled:
            # Existing property edits can outlive placement authorization.
            gate = capability(self.family, kind, "set")
            if index < 0:
                gate = capability(self.family, kind, "add")
        readonly = key in READ_ONLY[self.family]
        enabled = available and gate.enabled and not readonly and (index >= 0 or self.family == "decals")
        enabled = self.field_enabled(key, enabled, available, kind)
        tooltip = f"Kernel lacks the operation for {key}" if readonly else gate.reason
        if not enabled and not tooltip:
            tooltip = "Select a record" if index < 0 else "Unavailable"
        return Applicability.when(enabled, tooltip, self.field_tooltip(key, enabled, tooltip))

    def field_tooltip(self, key: str, enabled: bool, tooltip: str) -> str:
        return tooltip

    # Commands (formerly MainWindow._feature_command).
    def execute(self, command: str):
        doc = self.session.map_document
        if doc is None:
            return None

        def run():
            gate = doc.feature_capability(self.family, self.GATE_ALIASES.get(command, command))
            if not gate.enabled:
                raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
            return self.perform(doc, command)
        return self._run(run)

    def perform(self, doc, command) -> None:
        raise NotImplementedError

    # Viewport gestures share one gate: a map, land, and the kernel capability.
    def _gesture_gate(self, command: str) -> Applicability:
        doc = self.session.map_document
        if doc is None:
            return Applicability.when(False, "Open a map", "Open a map")
        if doc.kind != "land":
            return Applicability.when(False, LAND_ONLY, LAND_ONLY)
        gate = doc.feature_capability(self.family, command)
        return Applicability.when(gate.enabled, gate.reason or "Unavailable", gate.reason)

    def _refused(self, command: str) -> bool:
        state = self._gesture_gate(command)
        if not state.enabled:
            self.report("warning", state.reason)
        return not state.enabled


class DecalsController(FeatureController):
    id = "decals"
    title = "Decals"
    attribute = "decals"
    rail = "Decals"
    family = "decals"
    legacy_tools = ("Decals",)
    SETTINGS = (
        _view("record", "Decal", "Decal", -1, "feature_record"),
        _field("position", str, "", "Position x, y, z", 0, group="Decal"),
        _field("render_mode", int, None, "Render Mode", 1, choices=tuple(enumerate(DECAL_RENDER_MODES)),
               group="Decal", surface="bar"),
        _field("scale_lock", bool, False, "Scale X and Y Simultaneously", 2, tool=True, group="Decal", surface="bar"),
        _field("scale_x", float, 10.0, "Scale X", 2, range=(1, 100), group="Decal", surface="bar"),
        _field("scale_y", float, 10.0, "Scale Y", 3, range=(1, 100), group="Decal", surface="bar"),
        _field("angle", float, 0.0, "Angle (degrees)", 4, range=(-1e12, 1e12), group="Decal", surface="bar",
               presentation=replace(ANGLE_PRESENTATION, slider_range=DECAL_ANGLE_TRACK_RANGE_DEGREES)),
        _field("intensity", float, 1.0, "Intensity", 5, range=(.1, 1), group="Decal", surface="bar"),
        # The bar shows the chosen cell; Tool Details shows the whole atlas.
        _view("picker", "Decal texture", "Texture", 6, "decal_picker", surface="bar"),
        _field("column", int, 0, "Picker column", 7, range=(0, 3), group="Texture"),  # pass14 §1, audited 16-slot atlas
        _field("row", int, 0, "Picker row", 8, range=(0, 3), group="Texture"),
    )
    COMMANDS = _commands("decals")
    selection_changed = Signal(tuple)

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.selection = ()      # ordered; the last index is the primary, mirrored by record
        self.drag = None
        self._atlas = None
        self._restores_seen = 0
        self._fresh = True       # the next configured model is a newly opened map
        self._decals_seen = ()   # the decal records the selection was last reconciled against

    # Selection (H5): indices into the map's decals.
    def _decals(self) -> tuple:
        doc = self.session.map_document
        return (doc.decals or ()) if doc is not None else ()

    def _set_selection(self, selection: tuple, *, notify: bool = True) -> None:
        count = len(self._decals())
        selection = tuple(dict.fromkeys(i for i in selection if 0 <= i < count))
        changed = selection != self.selection
        self.selection = selection
        FeatureController.select_record(self, selection[-1] if selection else -1)
        if changed:
            self.selection_changed.emit(selection)
            self.hub.notify_actions()   # Delete decal follows the selection
        if notify:
            self._host("select_feature_record", "decals", self.record, False)

    def select_record(self, index: int) -> None:
        """The record selector picks one decal; a selected decal becomes the primary."""
        if index in self.selection:
            selection = tuple(i for i in self.selection if i != index) + (index,)
        else:
            selection = (index,) if index >= 0 else ()
        self._set_selection(selection, notify=False)

    def select_decal(self, index: int | None, *, toggle: bool = False) -> None:
        """None clears (a plain click on empty ground); toggle is Ctrl."""
        if index is None:
            selection = self.selection if toggle else ()
        elif toggle and index in self.selection:
            selection = tuple(i for i in self.selection if i != index)
        elif toggle:
            selection = self.selection + (index,)
        else:
            selection = (index,)
        self._set_selection(selection)

    def document_changed(self, document: MapDocument | None = None, *, replaced: bool = False) -> None:
        """Reconcile the selection after an edit, an undo or redo, or a replacement."""
        history = getattr(document, "history", None)
        decals, seen = self._decals(), self._decals_seen
        self._decals_seen = decals
        if replaced:
            self.drag = None
            self._fresh = True
            self._restores_seen = getattr(history, "_restores", 0)
            self._set_selection((), notify=False)
            return
        restored = getattr(history, "last_restored", None)
        if restored is not None and restored[2] != self._restores_seen:
            self._restores_seen = restored[2]
            entry, which, _ = restored
            saved = entry.selections.get("decals")
            if saved is not None:
                self._set_selection(saved[0] if which == "before" else saved[1], notify=False)
                return
        # Edits that leave the decals alone (an object move, a height stamp) keep
        # the selection and the unapplied placement drafts as they are.
        if decals is seen or decals == seen:
            return
        self._set_selection(self.selection, notify=False)

    def _edit(self, label: str, operation: Callable[..., Any], after: Callable[..., Any] | tuple) -> bool:
        """Run decal edits as one entry and record the selection around them."""
        doc = self.session.map_document
        if doc is None:
            return False
        before = self.selection

        def run() -> Stroke | None:
            with doc.grouped(label) as stroke:
                result = operation(doc)
                stroke.selections["decals"] = (before, after(doc) if callable(after) else tuple(after))
            return stroke if result else None
        stroke = self._run(run)
        if stroke is None:
            return False
        self._set_selection(stroke.selections["decals"][1])
        return True

    def decal_at(self, x: float, y: float) -> int | None:
        """The topmost decal whose footprint contains the world point (x, y)."""
        decals = self._decals()
        for index in range(len(decals) - 1, -1, -1):
            decal = decals[index]
            try:
                cx, cy = (float(v) for v in decal.position[:2])
                angle = float(decal.angle or 0.)
                hx, hy = (abs(float(v)) / 2 for v in decal.scale)
            except (TypeError, ValueError):
                continue
            c, s = math.cos(-angle), math.sin(-angle)
            lx, ly = (x - cx) * c - (y - cy) * s, (x - cx) * s + (y - cy) * c
            if abs(lx) <= hx and abs(ly) <= hy:
                return index
        return None

    def footprint(self, x: float, y: float) -> list[tuple[float, float]]:
        """The four world corners of a decal placed at (x, y) with the current settings."""
        angle = math.radians(self.get("angle") or 0.)
        hx, hy = abs(self.get("scale_x") or 0.) / 2, abs(self.get("scale_y") or 0.) / 2
        c, s = math.cos(angle), math.sin(angle)
        return [(x + px * c - py * s, y + px * s + py * c)
                for px, py in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]

    # Placement (H4, §3.2).
    def place_world(self, x: float, y: float) -> bool:
        if self._refused("add"):
            return False
        settings = self.decal_settings()
        return self._edit("Add decals", lambda doc: doc.add_decal(x, y, **settings),
                          lambda doc: (len(doc.decals) - 1,))

    def place_centre(self) -> bool:
        hit = self._host("view_centre_ground")
        if hit is None:
            self.report("warning", NO_TERRAIN)
            return False
        return self.place_world(*hit[:2])

    def delete_selection(self) -> bool:
        selection = self.selection
        if not selection or self._refused("delete"):
            return False

        def delete(doc: MapDocument) -> bool:
            return all([doc.delete_decal(i) for i in sorted(selection, reverse=True)])
        return self._edit("Delete decals", delete, ())

    # Dragging the selection (H5).
    def begin_drag(self, x: float, y: float) -> bool:
        decals = self._decals()
        origins = {i: tuple(decals[i].position[:2]) for i in self.selection
                   if decals[i].position is not None}
        if not origins or self._refused("move"):
            return False
        self.drag = DecalDrag((x, y), origins)
        return True

    def drag_to(self, x: float, y: float) -> None:
        if self.drag is not None:
            self.drag.delta = (x - self.drag.start[0], y - self.drag.start[1])

    def cancel_drag(self) -> None:
        self.drag = None

    def end_drag(self) -> bool:
        drag, self.drag = self.drag, None
        if drag is None or drag.delta == (0.0, 0.0) or self._refused("move"):
            return False
        positions, selection = drag.positions(), self.selection

        def move(doc: MapDocument) -> bool:
            return all([doc.move_decal(i, x, y) for i, (x, y) in positions.items()])
        return self._edit("Move decals", move, selection)

    def close_transients(self) -> None:
        super().close_transients()
        self.drag = None

    # Picker (H1) and scale lock (H6).
    def set_atlas(self, rgba: np.ndarray | None) -> None:
        self._atlas = rgba
        self.changed.emit("atlas")

    def atlas(self) -> np.ndarray | None:
        return self._atlas

    def atlas_cell(self, column: int, row: int) -> np.ndarray | None:
        atlas = self._atlas
        if atlas is None or not (0 <= column < ATLAS_CELLS and 0 <= row < ATLAS_CELLS):
            return None
        h, w = atlas.shape[:2]
        return atlas[row*h//ATLAS_CELLS:(row+1)*h//ATLAS_CELLS,
                     column*w//ATLAS_CELLS:(column+1)*w//ATLAS_CELLS]

    def set(self, name: str, value: float, *, force: bool = False) -> bool:
        result = super().set(name, value, force=force)
        if result and name in ("scale_x", "scale_y") and self._values.get("scale_lock"):
            other = "scale_y" if name == "scale_x" else "scale_x"
            if self._values.get(other) != self._values.get(name):
                super().set(other, self._values.get(name), force=force)
        return result

    def configure_model(self, model: MapModel | None, editable_land: bool = False) -> None:
        # A newly opened map selects its first decal, as before; afterwards a
        # cleared selection stays clear across edits.
        self.model, self.editable_land = model, editable_land
        selection = self.selection
        if self._fresh and not selection and self.records():
            selection = (0,)
        self._fresh = model is None
        self._set_selection(selection, notify=False)

    def record_values(self, record: DecalInfo | None) -> dict[str, float | str] | dict[str, float]:
        if record is None:
            # Clearing the selection keeps the placement settings, as the editor's
            # placement globals do (inventory §13).
            values = {key: self._values.get(key) for key in DECAL_PLACEMENT}
            if values["render_mode"] is None:
                values["render_mode"] = 0
            return values
        values = {"position": _text(record.position), "render_mode": record.render_mode,
                  "angle": None if record.angle is None else math.degrees(record.angle),
                  "intensity": record.intensity}
        if record.scale:
            values.update(zip(("scale_x", "scale_y"), record.scale))
        if record.picker:
            values.update(zip(("column", "row"), record.picker))
        return values

    def field_command(self, key: str) -> str:
        return "move" if key == "position" else "add"

    def field_tooltip(self, key: str, enabled: bool, tooltip: str) -> str:
        if key in DECAL_PLACEMENT and enabled:
            tooltip = "Current placement settings. " + capability("decals", self.kind(), "set").reason
        record = self.current()
        if key in ("column", "row") and record is not None and record.picker is not None:
            tooltip += f"\nStored cell: {record.picker}; authoring clamps to 0..3"
        return tooltip

    def decal_settings(self) -> dict[str, float | tuple[float, float] | tuple[int, int]]:
        mode = self.get("render_mode")
        return dict(render_mode=-1 if mode is None else mode, angle=math.radians(self.get("angle")),
                    scale=(self.get("scale_x"), self.get("scale_y")), intensity=self.get("intensity"),
                    picker=(self.get("column"), self.get("row")))

    def command_selected(self, command: str, selected: bool, records: tuple | None, kind: str) -> bool:
        return True if command == "place_centre" else selected

    def perform(self, doc: MapDocument, command: str) -> bool | None:
        if command == "place_centre":
            return self.place_centre()
        if command == "delete":
            return self.delete_selection()
        if command == "add":
            self.hub.session_controller.set("tool", "Decals", force=True)
            self.hub.view.show_layer("decals")
            self._host("begin_decal_placement")
            self.report("info", "Click to place a decal with the current settings")
            return None
        index, settings = self.record, self.decal_settings()
        if command == "move":
            return doc.move_decal(index, *self.position("position")[:2])
        if command == "rotate":
            return doc.rotate_decal(index, settings["angle"])
        if command == "scale":
            return doc.scale_decal(index, *settings["scale"])
        if command == "set":
            return doc.set_decal_fields(index, **settings)
        return doc.delete_decal(index)

    def place_at(self, gx: float, gy: float) -> bool | None:
        doc = self.session.map_document
        if doc is None:
            return None
        return self.place_world(*grid_to_world(gx, gy))

    def move_by(self, index, dx, dy):
        """The 2D drag: move the selection (selecting index first) by a grid delta."""
        doc = self.session.map_document
        if doc is None or not 0 <= index < len(doc.decals or ()):
            return None
        if index not in self.selection:
            self.select_decal(index)
        if not self.begin_drag(0., 0.):
            return None
        self.drag_to(*grid_to_world(dx, dy))
        return self.end_drag()


TRACK_PROPERTY_KEYS = ("track_type", "segment_width", *TRACK_RANGES, "clamp_u", "clamp_v")


class TracksController(FeatureController):
    id = "tracks"
    title = "Tracks"
    attribute = "tracks"
    rail = "Tracks"
    family = "tracks"
    legacy_tools = ("Tracks",)
    SETTINGS = (
        _view("record", "Track", "Track", -1, "feature_record"),
        _field("texture", str, "", "Texture", 0, group="Track", surface="bar"),
        _field("track_type", int, None, "Type", 1, choices=((0, "Shoreline"), (1, "Road"), (2, "River")),
               group="Track", surface="bar"),
        _field("segment_width", float, 1.0, "Segment Width", 2, range=(1, 100), group="Track", surface="bar"),
        # Track opacities are stored as 0-1 ratios and shown as percent.
        *(_field(key, float, float(min(max(0, low), high)), key.replace("_", " ").title(), 3 + i, range=(low, high),
                 group="Track", presentation=PERCENT_RATIO_PRESENTATION if key.endswith("opacity") else None)
          for i, (key, (low, high)) in enumerate(TRACK_RANGES.items())),
        _field("clamp_u", int, None, "Clamp U", 12, choices=((0, "Off"), (1, "On")), group="Track"),
        _field("clamp_v", int, None, "Clamp V", 13, choices=((0, "Off"), (1, "On")), group="Track"),
        _field("counts", str, "", "Points / Display flags / Spacing", 14, group="Track"),
        _view("point", "Point", "Current Control Point", 15, "track_points"),
        _field("point_position", str, "", "Position x, y, z", 16, group="Current Control Point"),
        _field("point_width", float, 0.0, "Width", 17, range=(-2e40, 2e40), group="Current Control Point"),
        _field("track_width", float, 0.0, "Track Width (delta to all points)", 18, range=(-2e40, 2e40),
               group="Current Control Point", surface="bar"),
    )
    COMMANDS = _commands("tracks")
    pending_changed = Signal()

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.pending = PendingTrack()
        self.point = -1
        self.textures = ()
        self.texture_images = {}   # lower-case name -> RGBA, as loaded for the map's tracks
        self.point_drag = None

    # Gestures (H8). Points are world (x, y); z follows the terrain.
    def _ground(self, doc: MapDocument, x: float, y: float) -> float:
        from ..terrain import sample_height
        if doc.heights is None:
            return 0.
        return float(sample_height(doc.heights, x, y) * doc.height_scale)

    def _pending_changed(self) -> None:
        self.pending_changed.emit()
        self.request_refresh()

    def pending_edited(self) -> None:
        """A view edited the shared PendingTrack; every view redraws it."""
        self._pending_changed()

    def clear_pending(self) -> None:
        self.pending.active = False
        self.pending.points.clear()
        self._pending_changed()

    def arm_pending(self) -> None:
        """The New track command: an empty pending track that clicks extend."""
        self.pending.active = True
        self.pending.points.clear()
        self._pending_changed()

    def start_at(self, x: float, y: float) -> bool:
        if self._refused("new_track"):
            return False
        if self.pending.active and self.pending.points:
            self.report("warning", PENDING_OPEN)
            return False
        self.pending.active = True
        self.pending.points[:] = [(float(x), float(y))]
        self._pending_changed()
        return True

    def extend_at(self, x: float, y: float) -> bool:
        if self.pending.active:
            self.pending.points.append((float(x), float(y)))
            self._pending_changed()
            return True
        doc, record = self.session.map_document, self.current()
        if doc is None or record is None:
            self.report("warning", NO_TRACK)
            return False
        if self._refused("add_point"):
            return False
        index = self.record
        width = record.widths[-1] if record.widths else 10.

        def add() -> bool:
            with doc.grouped("Add track point"):
                return doc.add_control_point(index, x, y, self._ground(doc, x, y), width=width)
        return bool(self._run(add))

    def point_at(self, x: float, y: float, radius: float) -> tuple[int, int] | None:
        """The nearest control point within radius world units, as (track, point)."""
        best = None
        for track, record in enumerate(self.records()):
            for point, position in enumerate(record.points):
                try:
                    distance = math.hypot(float(position[0]) - x, float(position[1]) - y)
                except (TypeError, ValueError, IndexError):
                    continue
                if distance <= radius and (best is None or distance < best[0]):
                    best = (distance, track, point)
        return None if best is None else best[1:]

    def begin_point_drag(self, track: int, point: float) -> bool:
        records = self.records()
        if not (0 <= track < len(records) and 0 <= point < len(records[track].points)):
            return False
        if self._refused("move_point"):
            return False
        if track != self.record:
            self.select_record(track)
        self.select_point(point)
        origin = tuple(float(v) for v in records[track].points[point])
        self.point_drag = PointDrag(track, point, origin, origin)
        return True

    def drag_point_to(self, x: float, y: float) -> None:
        doc = self.session.map_document
        if self.point_drag is not None and doc is not None:
            self.point_drag.position = (float(x), float(y), self._ground(doc, x, y))

    def cancel_point_drag(self) -> None:
        self.point_drag = None

    def end_point_drag(self) -> bool:
        drag, self.point_drag = self.point_drag, None
        doc = self.session.map_document
        if drag is None or doc is None or drag.position[:2] == drag.origin[:2] or self._refused("move_point"):
            return False

        def move() -> bool:
            with doc.grouped("Move track point"):
                return doc.move_control_point(drag.track, drag.point, *drag.position)
        return bool(self._run(move))

    def close_transients(self) -> None:
        super().close_transients()
        self.point_drag = None

    def record_label(self, record: TrackInfo) -> str:
        return record.texture

    def browse_texture(self) -> bool:
        chosen: str | None = self.prompts.choose_open("Track texture", "", "Track textures (*.tga *.bmp *.TGA *.BMP)")
        if not chosen:
            return False
        texture_name: str = Path(chosen).name
        self.set("texture", texture_name)
        return bool(self.execute("set_texture"))

    def set_textures(self, names: tuple) -> None:
        self.textures = tuple(names)
        self.changed.emit("texture_names")

    def set_texture_images(self, images: dict) -> None:
        self.texture_images = dict(images or {})
        self.changed.emit("texture_images")

    def texture_names(self) -> list:
        unique = {}
        for name in list(self.textures) + [t.texture for t in getattr(self.model, "tracks", None) or ()]:
            unique.setdefault(name.casefold(), name)
        return sorted(unique.values(), key=str.casefold)

    def point_values(self, record: TrackInfo | None) -> dict[str, float | str | None]:
        point = self.point
        if record is not None and 0 <= point < len(record.points):
            width = record.widths[point] if point < len(record.widths) else None
            return {"point_position": _text(record.points[point]), "point_width": width, "track_width": width}
        if record is not None:
            return {"point_position": _text((0., 0., 0.)), "point_width": 10.0}
        return {}

    def record_values(self, record: TrackInfo | None) -> dict:
        self.point = min(max(0, self.point), (len(record.points) if record else 0) - 1)
        if record is None:
            return {}
        props = dict(record.properties)
        values = {"texture": record.texture,
                  "counts": f"{len(record.points)} / {props['display_flags']} / {props['spacing']}"}
        values.update({key: props[key] for key in self._settings if key in props})
        values.update(self.point_values(record))
        return values

    def select_point(self, point: float) -> bool:
        self.point = point
        record = self.current()
        self.load({name: self._fit(name, value) for name, value in self.point_values(record).items()})
        self.request_refresh()
        return record is not None and 0 <= point < len(record.points)

    def get_numeric_record_indices(self, name: str) -> tuple[int, ...]:
        if name in ("point_width", "track_width"):
            return self.record, self.point
        return super().get_numeric_record_indices(name)

    # The point list (editor track_points) reads and sets the current point.
    def get(self, name: str) -> float | str | None:
        if name == "point":
            return self.point
        return super().get(name)

    def set(self, name: str, value: float | str, *, force: bool = False) -> bool:
        if name == "point":
            return self.choose_point(value)
        return super().set(name, value, force=force)

    def choose_point(self, point: float) -> bool:
        """Select a control point from the point list; every view follows."""
        if type(point) is not int or not self.select_point(point):
            return False
        self._host("feature_chosen", "tracks", self.record, self.point)
        return True

    def command_selected(self, command: str, selected: bool, records: tuple[TrackInfo, ...] | None, kind: str) -> bool:
        if command in ("new_track", "finish_track", "cancel_track"):
            selected = command == "new_track" or self.pending.active
            if command == "finish_track":
                selected = selected and len(self.pending.points) >= 3
        if command in ("move_point", "delete_point", "set_point", "set_width"):
            selected = selected and self.point >= 0
        return selected

    def gate(self, command: str) -> Applicability:
        kind = self.kind()
        if command == "apply_river_passability":
            records = self.records()
            gate = capability("tracks", kind, command)
            selected = (0 <= self.record < len(records)
                        and dict(records[self.record].properties).get("track_type") == 2)
            land = (self.editable_land and kind == "land" and self.model.heights is not None
                    and self.model.passability is not None)
            tooltip = gate.reason or "River tracks only; marks cells under the river as Water"
            return Applicability.when(self._available() and selected and land and gate.enabled, tooltip, tooltip)
        state = super().gate(command)
        if command == "add":
            return Applicability(state.visibility, state.reason, capability("tracks", kind, "add").reason
                                 or "Append a copy of the selected complete track record")
        return state

    def field_command(self, key: str) -> str:
        return {"texture": "set_texture", "point_position": "move_point", "point_width": "set_point",
                "track_width": "set_width"}.get(key, "set")

    def field_enabled(self, key: str, enabled: bool, available: bool, kind: str) -> bool:
        if key in ("point_position", "point_width"):
            return available and self.record >= 0 and capability("tracks", kind, "add_point").enabled
        if key == "track_width":
            return enabled and self.point >= 0
        return enabled

    def execute(self, command: str) -> bool | None:
        if command == "cancel_track":
            self.clear_pending()
            return None
        return super().execute(command)

    def perform(self, doc: "MapDocument", command: str) -> Any:
        index, point = self.record, self.point
        if command == "apply_river_passability":
            self.hub.pending_window = (None, "passability")
            try:
                count = doc.apply_river_passability(index)
            finally:
                self.hub.pending_window = None
            self.report("info", f"Apply river passability: {int(count)} cells became Water")
            return count
        if command == "new_track":
            self.hub.session_controller.set("tool", "Tracks", force=True)
            self.hub.view.show_layer("tracks")
            self.arm_pending()
            return None
        if command == "finish_track":
            if not self.pending.active:
                return None
            result = doc.new_track(tuple(self.pending.points))
            if result:
                self.clear_pending()
                self._host("select_feature_record", "tracks", len(doc.tracks) - 1, True)
            return result
        if command == "browse_texture":
            return self.browse_texture()
        if command == "set_texture":
            return doc.set_track_texture(index, self.get("texture"))
        if command == "add":
            tree = kernel.import_kernel_module("ted_format").parse(doc.preview_bytes)
            tracks = kernel.import_kernel_module("ted_tracks").read_tracks(tree).tracks
            return doc.add_track(record=tracks[index].to_bytes())
        if command == "add_point":
            return doc.add_control_point(index, *self.position("point_position"), width=self.get("point_width"))
        if command == "move_point":
            return doc.move_control_point(index, point, *self.position("point_position"))
        if command == "delete_point":
            return doc.delete_control_point(index, point)
        if command == "delete":
            return doc.delete_track(index)
        if command == "set_point":
            return doc.set_control_point_properties(index, point, width=self.get("point_width"))
        if command == "set_width":
            return doc.set_track_width(index, point, self.get("track_width"))
        props = dict(doc.tracks[index].properties)
        values = {}
        for key in TRACK_PROPERTY_KEYS:
            if key in props:
                value = self.get(key)
                values[key] = -1 if value is None else value  # the old combos sent currentIndex()
        values["segment_width"] = int(values["segment_width"])
        # Z Adjust has a river-only kernel constraint.
        if values.get("track_type") != 2:
            values.pop("z_adjust", None)
        return doc.set_track_properties(index, **values)


class ZonesController(FeatureController):
    id = "zones"
    title = "AI Zones"
    attribute = "zones"
    rail = "AI Zones"
    family = "zones"
    legacy_tools = ("AI Zones",)
    SETTINGS = (
        _view("record", "Zone", "Zone", -1, "feature_record"),
        _field("name", str, "", "Current Zone Name", 0, group="Zone"),
        _field("centre", str, "", "Current Zone Center Point", 1, group="Zone"),
        _field("identity", str, "", "Zone ID", 2, group="Zone"),
        _field("connections", str, "", "Current Zone Connections", 3, group="Zone"),
        _field("counts", str, "", "Cells / Hint count", 4, group="Zone"),
        _field("brush", str, "Circle", "Brush", 5, choices=(("Circle", "Circle"), ("Square", "Square")), tool=True,
               group="Brush", surface="bar"),
        _field("cell_radius", int, 0, "Cell radius", 6, range=(0, 10), tool=True, group="Brush", surface="bar"),
        Setting("zone_mode", str, "", "Zone mode", "Brush", 7, editor_id="segmented", choices=_zone_mode_choices,
                surface="bar"),
        _field("connection_type", str, None, "Connection type", 8, choices=_connection_choices, tool=True,
               group="Brush", surface="bar"),
        _view("hints", "Hints", "Hints", 9, "zone_hints"),
        _field("token", str, None, "Hint Token", 10, choices=tuple((token, token) for token in HINT_TOKENS),
               group="Hints"),
        _field("value", float, 0.0, "Hint Value", 11, range=(-2e40, 2e40), group="Hints"),
        _field("preserve", bool, True, "Preserve user defined zones", 12, tool=True, group="Generation"),
        *(Setting(name, str, "", label, "Generation", order, state_source=StateSource.RECORDS, applicability=lambda _controller: Applicability.when(False, "Read-only statistic"))
          for order, (name, label) in enumerate((("total_count", "Total Zone Count"),
              ("minimum_size", "Min Size (cells)"), ("maximum_size", "Max Size (cells)"),
              ("average_size", "Average Size (cells)")))),
        Setting("colour", object, None, "Current Zone Color", "Zone", 14, editor_id="colour",
                state_source=StateSource.RECORDS, applicability=lambda controller: controller.field_gate("colour")),
    )
    COMMANDS = _commands("zones")

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.hint = -1
        choices = self.choices("connection_type")
        self._values["connection_type"] = choices[0].value if choices else None
        self.stroke = None
        self._owner_cache = None

    def select_record(self, index: int) -> None:
        super().select_record(index)
        # Selecting a zone by any route leaves connect mode (inventory §15), and
        # no mode outlives the selection, so no toggle can stick.
        mode = self.get("zone_mode")
        if mode == "connect" or (mode and self.record < 0):
            self.set("zone_mode", "")

    def _select_zone(self, index: int) -> None:
        self.select_record(index)
        self._host("select_feature_record", "zones", self.record, True)

    # Cells (H15-H17). Grid coordinates are world / 20; a cell is its floor.
    def _owners(self) -> dict:
        zones = self.records()
        if self._owner_cache is None or self._owner_cache[0] is not zones:
            owners = {}
            for index, zone in enumerate(zones):
                for cell in zone.cells or ():
                    owners.setdefault((int(cell[0]), int(cell[1])), index)
            self._owner_cache = (zones, owners)
        return self._owner_cache[1]

    def zone_at(self, gx: float, gy: float) -> int | None:
        """The zone owning the cell under (gx, gy); a shared cell belongs to the lower index."""
        return self._owners().get((math.floor(gx), math.floor(gy)))

    def click_cell(self, gx: float, gy: float) -> bool:
        """Plain LMB: select the zone there, or act by the Connect / Set centre mode."""
        mode, owner = self.get("zone_mode"), self.zone_at(gx, gy)
        if mode in ("connect", "set_centre"):
            if self.record < 0:
                self.report("warning", NO_ZONE)
                return False
            if mode == "set_centre":
                return bool(self.set_centre(self.record, gx, gy))
            if owner is None or owner == self.record:
                return False
            return bool(self.connect(self.record, owner))
        if owner is None:
            return False
        self._select_zone(owner)
        return True

    def ctrl_click(self, x: float, y: float) -> bool:
        """Ctrl+LMB: create on an unowned cell, move the selected zone centre, or
        select another zone (H14, H16). It never paints."""
        doc = self.session.map_document
        owner = self.zone_at(*world_to_grid(x, y))
        if doc is None:
            return False
        if owner is not None and owner != self.record:
            self._select_zone(owner)
            return True
        command = "add" if owner is None else "set_centre"
        if self._refused(command):
            return False
        index = self.record

        def run() -> bool:
            position = kernel.object_position(doc.tree, doc.heights, x, y, 0.)
            if owner is None:
                return doc.add_zone(None, position)
            return doc.set_zone_centre(index, position)
        result = bool(self._run(run))
        if result and owner is None:
            self._select_zone(len(doc.zones) - 1)
        return result

    def footprint(self, gx: float, gy: float, *, shift: bool = False) -> frozenset[tuple[int, int]] | None:
        """The brush cells to outline, or None when no ring shows (no zone, or
        neither Shift nor a paint or erase mode)."""
        mode = self.get("zone_mode")
        if self.record < 0 or not (shift or mode in ("paint_cells", "erase_cells")) or self.model is None:
            return None
        return frozenset(zone_brush_cells(gx, gy, self.get("brush"), self.get("cell_radius"),
                                          self.model.width, self.model.height))

    def begin_stroke(self, mode: str) -> bool:
        command = "paint_cells" if mode == "paint" else "erase_cells"
        if self.record < 0:
            self.report("warning", NO_ZONE)
            return False
        if self._refused(command):
            return False
        own = {(int(c[0]), int(c[1])) for c in self.records()[self.record].cells or ()}
        self.stroke = ZoneStroke(mode, self.record, own=frozenset(own))
        return True

    def stroke_to(self, gx: float, gy: float) -> frozenset | frozenset[tuple[int, int]]:
        """Add the brush cells along the move to the stroke; nothing is written yet."""
        stroke = self.stroke
        if stroke is None or self.model is None:
            return frozenset()
        owners, size = self._owners(), (self.model.width, self.model.height)
        start = stroke.last or (gx, gy)
        steps = max(1, math.ceil(max(abs(gx - start[0]), abs(gy - start[1])) * 2))
        for step in range(steps + 1):
            x = start[0] + (gx - start[0]) * step / steps
            y = start[1] + (gy - start[1]) * step / steps
            for cell in zone_brush_cells(x, y, self.get("brush"), self.get("cell_radius"), *size):
                if (owners.get(cell) is None) if stroke.mode == "paint" else (cell in stroke.own):
                    stroke.cells.add(cell)
        stroke.last = (gx, gy)
        return frozenset(stroke.cells)

    def cancel_stroke(self) -> None:
        self.stroke = None

    def end_stroke(self) -> bool:
        stroke, self.stroke = self.stroke, None
        doc = self.session.map_document
        if stroke is None or doc is None or not stroke.cells:
            return False
        label = "Paint zone cells" if stroke.mode == "paint" else "Erase zone cells"

        def run() -> bool:
            with doc.grouped(label):
                method = doc.paint_zone_cells if stroke.mode == "paint" else doc.erase_zone_cells
                return method(stroke.zone, tuple(sorted(stroke.cells)))
        return bool(self._run(run))

    def close_transients(self) -> None:
        super().close_transients()
        self.stroke = None

    def first_unused_hint_token(self) -> str | None:
        zone = self.current()
        used: set[str] = {token for token, _value in zone.hints} if zone is not None else set()
        return next((token for token in HINT_TOKENS if token not in used), None)

    def delete_unmarked_zones(self, document: "MapDocument") -> None:
        marked: set[int] = document.user_defined_zone_ids if self.get("preserve") else set()
        # Reverse indices keep each subsequent DeleteZone aimed at the original record.
        for index in reversed(range(len(document.zones or ()))):
            if document.zones[index].zone_id not in marked:
                document.delete_zone(index)

    def record_label(self, record: ZoneInfo) -> str:
        return record.name

    def hint_values(self, record: ZoneInfo | None) -> dict[str, float | str]:
        if record is not None and 0 <= self.hint < len(record.hints):
            token, value = record.hints[self.hint]
            return {"token": token, "value": value}
        return {}

    def record_values(self, record: "ZoneInfo | None") -> dict[str, Any]:
        self.hint = -1
        sizes: list[int] = [len(zone.cells) for zone in self.records()]
        values: dict[str, Any] = {
            "total_count": str(len(sizes)), "minimum_size": str(min(sizes, default=0)),
            "maximum_size": str(max(sizes, default=0)),
            "average_size": str(sum(sizes) / len(sizes) if sizes else 0.),
        }
        if record is None:
            values["token"] = HINT_TOKENS[0]
            return values
        values.update({"name": record.name, "centre": record.centre, "identity": record.zone_id,
            "connections": record.connections, "counts": f"{len(record.cells)} / {record.hint_count}",
            "colour": record.colour[:3] if record.colour is not None else None})
        if record.hints:
            self.hint = 0
            values.update(self.hint_values(record))
        return values

    def select_hint(self, row: int) -> None:
        self.hint = row
        self.load({name: self._fit(name, value) for name, value in self.hint_values(self.current()).items()})
        self.request_refresh()

    def get_numeric_record_indices(self, name: str) -> tuple[int, ...]:
        if name == "value":
            return self.record, self.hint
        return super().get_numeric_record_indices(name)

    # The hint table (editor zone_hints) reads and sets the current hint row.
    def get(self, name: str) -> Any:
        if name == "hints":
            return self.hint
        return super().get(name)

    def set(self, name: str, value: Any, *, force: bool = False) -> bool:
        if name == "colour":
            document: MapDocument | None = self.session.map_document
            if document is None or not self.field_gate(name).enabled:
                return False
            return bool(self._run(lambda: document.set_zone_colour(self.record, tuple(value))))
        if name == "hints":
            record = self.current()
            if type(value) is not int or record is None or not 0 <= value < len(record.hints):
                return False
            self.select_hint(value)
            return True
        return super().set(name, value, force=force)

    def refresh(self) -> None:
        # A zone mode whose command closed is switched off (the old checkable buttons did this).
        mode = self.get("zone_mode")
        if mode and not self.gate(mode).enabled:
            self.set("zone_mode", "")
        super().refresh()

    def command_selected(self, command: str, selected: bool, records: object, kind: str) -> bool:
        if command == "add_hint":
            return selected and self.first_unused_hint_token() is not None
        if command == "mark_all_user_defined":
            return bool(records)
        if command == "generate":
            selected = self.editable_land and kind == "land"
        if command in ("reset", "reset_connections", "auto_connect"):
            selected = bool(records)
        if command in ("remove_hint", "replace_hint", "set_hint_value"):
            selected = selected and self.hint >= 0
        return selected

    def field_command(self, key: str) -> str:
        return {"colour": "set_colour", "preserve": "generate", "token": "add_hint", "value": "set_hint_value", "brush": "paint_cells",
                "cell_radius": "paint_cells", "connection_type": "connect"}.get(key, "set")

    def field_gate(self, key: str) -> Applicability:
        state: Applicability = super().field_gate(key)
        if key != "colour" or not state.enabled:
            return state
        record: ZoneInfo | None = self.current()
        if record is None or record.colour is None:
            return Applicability.when(False, "The zone has no RGBA colour")
        can_pick_rgb: bool = all(math.isfinite(component) and 0 <= component <= 1
                                 for component in record.colour[:3])
        return Applicability.when(can_pick_rgb, "Zone RGB is outside the colour picker's 0..1 range")

    def field_enabled(self, key: str, enabled: bool, available: bool, kind: str) -> bool:
        if key == "preserve":
            return available and self.editable_land and kind == "land" and capability("zones", kind, "generate").enabled
        return enabled

    def execute(self, command: str):
        result = super().execute(command)
        if result and command == "add":
            doc = self.session.map_document
            self._host("select_feature_record", "zones", len(doc.zones) - 1, True)
        return result

    def perform(self, doc: "MapDocument", command: str) -> Any:
        if command in ZONE_MODES:
            self.set("zone_mode", command, force=True)  # re-announced even when already active
            return None
        if command == "mark_all_user_defined":
            doc.user_defined_zone_ids = {zone.zone_id for zone in doc.zones or ()}
            return True
        if command == "reset_connections":
            return doc.reset_zone_connections()
        if command == "reset":
            with doc.grouped("Reset AI hint zones"):
                self.delete_unmarked_zones(doc)
                return doc.reset_zone_connections()
        if command == "auto_connect":
            return doc.auto_connect_zones()
        if command == "generate":
            if not doc.editable or doc.kind != "land":
                raise kernel.WriteRefusal("read-only-map", "Zone generation requires editable land")
            with doc.grouped("Generate AI hint zones"):
                self.delete_unmarked_zones(doc)
                results = doc.generate_zones(preserve=self.get("preserve"))
            self.report("info", f"Generate zones: {len(doc.zones or ())} zones")
            guards = tuple(dict.fromkeys(guard for result in results for guard in result.guards))
            if guards:
                self.prompts.warn("AI zone generation safe fallbacks",
                                  "Petroglyph's editor would crash on this map. "
                                  f"Crash guards: {', '.join(guards)}. TED-Edit applied safe fallbacks.")
            return results
        index, hint = self.record, self.hint
        if command == "set":
            return doc.set_zone_parameters(index, name=self.get("name"))
        if command == "add_hint":
            token: str | None = self.first_unused_hint_token()
            if token is None:
                return False
            result = doc.add_hint(index, token, 0.)
            self.select_hint(next(row for row, hint in enumerate(doc.zones[index].hints) if hint[0] == token))
            return result
        if command == "set_hint_value":
            return doc.set_hint_value(index, hint, self.get("value"))
        if command == "replace_hint":
            return doc.replace_hint_token(index, hint, self.get("token") or "")
        if command == "remove_hint":
            return doc.remove_hint(index, hint)
        if command == "delete":
            self.set("zone_mode", "")
            return doc.delete_zone(index)
        # Pass 29: the editor names a new zone New Zone N and centres it on the
        # ground point under the viewport centre; rename it with Apply parameters.
        x, y = self._host("view_centre_world") or (0.0, 0.0)
        return doc.add_zone(None, kernel.object_position(doc.tree, doc.heights, x, y, 0.))

    # View gestures.
    def activate_mode(self, mode: str) -> bool:
        """True when the view should enter mode; a closed gate clears it and reports."""
        doc = self.session.map_document

        def check() -> bool:
            gate = doc.feature_capability("zones", mode)
            if not gate.enabled:
                self.set("zone_mode", "")
                raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
            return self.record >= 0
        return bool(self._run(check))

    def paint(self, index: int, mode: str, cells: tuple[tuple[int, int], ...]) -> bool | None:
        doc = self.session.map_document
        command = doc.paint_zone_cells if mode == "paint_cells" else doc.erase_zone_cells
        return self._run(lambda: command(index, cells))

    def connect(self, index: int, other: int) -> bool:
        doc = self.session.map_document

        def execute() -> bool:
            type_name = self.get("connection_type") or ""
            code = connection_code(type_name)
            zone, target = doc.zones[index], doc.zones[other]
            connected = dict(zone.connections).get(target.zone_id, 0) & code
            command = doc.disconnect_zones if connected else doc.connect_zones
            return command(index, other, type_name)
        return self._run(execute)

    def set_centre(self, index: int, gx: float, gy: float) -> bool:
        doc = self.session.map_document

        def execute() -> bool:
            x, y = grid_to_world(gx, gy)
            return doc.set_zone_centre(index, kernel.object_position(doc.tree, doc.heights, x, y, 0.))
        return self._run(execute)


def _handler(command: str) -> Callable[..., Any]:
    def run(self):
        return self.execute(command)
    run.__name__ = f"cmd_{command}"
    return run


for _cls in (DecalsController, TracksController, ZonesController):
    for _command in BUTTONS[_cls.family].values():
        setattr(_cls, f"cmd_{_command}", _handler(_command))
