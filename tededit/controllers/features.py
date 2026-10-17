"""Decals, Tracks and AI Zones (the design notes recorded test results).

Each controller holds its family's selected record and the field values its
record panel edits (loaded from the record, applied by an explicit command),
evaluates the kernel gates, and runs the commands. View effects go through
host hooks the main window provides; without a host they are skipped.
"""

import math

from PySide6.QtCore import Signal

from .. import kernel
from ..features import HINT_TOKENS, PendingTrack, capability, connection_code, connection_types
from ..raster import grid_to_world
from .base import ToolController
from .schema import Applicability, Command, CommitPolicy, Setting, StateSource

BUTTONS = {
    "decals": {"Place decal": "add", "Move": "move", "Rotate": "rotate", "Scale": "scale",
               "Apply fields": "set", "Delete decal": "delete"},
    "tracks": {"New track": "new_track", "Finish track": "finish_track",
               "Cancel track": "cancel_track", "Set texture": "set_texture", "Add track": "add", "Add point": "add_point", "Move point": "move_point",
               "Delete point": "delete_point", "Apply properties": "set", "Delete track": "delete",
               "Apply point width": "set_point", "Apply track width": "set_width",
               "Apply river passability": "apply_river_passability"},
    "zones": {"Add zone": "add", "Apply parameters": "set", "Add hint": "add_hint",
              "Remove hint": "remove_hint", "Replace token": "replace_hint", "Delete zone": "delete",
              "Apply hint value": "set_hint_value", "Paint cells": "paint_cells",
              "Erase cells": "erase_cells", "Connect": "connect", "Set centre": "set_centre",
              "Reset connections": "reset_connections", "Auto connect": "auto_connect", "Generate zones": "generate"},
}
ZONE_MODES = ("paint_cells", "erase_cells", "connect", "set_centre")
ZONE_SETTINGS = ("brush", "cell_radius", "connection_type", "preserve")
ZONE_MODE_STATUS = {"paint_cells": "Drag to paint unowned cells into the selected zone",
                    "erase_cells": "Drag to erase cells from the selected zone",
                    "connect": "Click another zone to toggle the selected connection type",
                    "set_centre": "Click to set the selected zone centre"}
READ_ONLY = {"decals": (), "tracks": ("counts",), "zones": ("centre", "identity", "connections", "counts")}
DECAL_PLACEMENT = ("render_mode", "angle", "scale_x", "scale_y", "intensity", "column", "row")
TRACK_RANGES = {"u_scroll": (-1, 1), "v_scroll": (-1, 1), "opacity": (0, 1), "start_opacity": (0, 1),
                "end_opacity": (0, 1), "edge1_opacity": (0, 1), "edge2_opacity": (0, 1),
                "u_stretch": (0, 1000), "z_adjust": (0, 1000)}
NOT_EDITS = {("decals", "add"), ("tracks", "new_track"), ("tracks", "cancel_track"),
             *(("zones", mode) for mode in ZONE_MODES)}


def _text(value):
    return "" if value is None else str(value)


def _connection_choices(controller):
    try:
        return tuple((name, name) for name in connection_types().values())
    except (ImportError, RuntimeError):
        return ()  # A missing kernel still permits opening the editor.


def _field(name, type, default, label, order, *, range=None, choices=None, tool=False):
    return Setting(name, type, default, label, "Record", order,
                   state_source=StateSource.TOOL if tool else StateSource.RECORDS,
                   # These values are controller drafts. The Apply commands
                   # commit them to the document; the binder must deliver edits
                   # to this buffer rather than keep a second explicit draft.
                   commit_policy=(CommitPolicy.EDITING_FINISHED if type is float else CommitPolicy.IMMEDIATE),
                   range=range, choices=choices, applicability=lambda c, k=name: c.field_gate(k))


def _commands(family):
    return tuple(Command(f"{family}.{command}", label, f"cmd_{command}",
                         availability=lambda c, command=command: c.gate(command),
                         transaction_boundary="none" if (family, command) in NOT_EDITS else "undo-entry")
                 for label, command in BUTTONS[family].items())


class FeatureController(ToolController):
    record_loaded = Signal()
    family = ""

    def __init__(self, hub):
        super().__init__(hub)
        self.model = None
        self.editable_land = False
        self.record = -1

    # Host hooks.
    def _host(self, name, *args):
        hook = getattr(self.host, name, None)
        return hook(*args) if callable(hook) else None

    def _run(self, operation):
        try:
            return operation()
        except Exception as exc:
            self.report("error", f"Feature edit refused: {kernel.error_message(exc)}")
            return None

    # Records and selection.
    def records(self):
        return getattr(self.model, self.family, None) or ()

    def current(self):
        records = self.records()
        return records[self.record] if 0 <= self.record < len(records) else None

    def kind(self):
        return self.model.kind if self.model is not None else "unknown"

    def record_label(self, record):
        return "Decal"

    def labels(self):
        return [f"{i}: {self.record_label(record) or '(unnamed)'}" for i, record in enumerate(self.records())]

    def error(self):
        return self.model.errors.get(self.family, "") if self.model is not None else "Open a map"

    def notice(self):
        error = self.error()
        return (error + "\n" if error else "") + capability(self.family, self.kind()).reason

    def configure_model(self, model, editable_land=False):
        self.model, self.editable_land = model, editable_land
        self.record = min(max(0, self.record), len(self.records()) - 1)
        self.load_record()

    def select_record(self, index):
        self.record = index if 0 <= index < len(self.records()) else -1
        self.load_record()

    def record_values(self, record):
        return {}

    def _reset(self, setting):
        if setting.choices is not None:
            return None
        return "" if setting.type is str else False if setting.type is bool else 0

    def _fit(self, name, value):
        """The value the old panel's control would show (spins clamp, unknown choices clear)."""
        setting = self._settings[name]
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

    def load_record(self):
        values = {setting.name: self._reset(setting) for setting in self.SETTINGS
                  if setting.state_source is StateSource.RECORDS}
        values.update(self.record_values(self.current()))
        self.load({name: self._fit(name, value) for name, value in values.items()})
        self.record_loaded.emit()
        self.request_refresh()

    def position(self, key):
        return tuple(float(v.strip()) for v in self.get(key).strip("()[] ").split(","))

    # Gates (formerly FeaturesDock._gates).
    def _available(self):
        model = self.model
        return model is not None and self.family not in model.errors and getattr(model, self.family, None) is not None

    def command_selected(self, command, selected, records, kind):
        return selected

    def gate(self, command):
        kind, records = self.kind(), getattr(self.model, self.family, None)
        gate = capability(self.family, kind, "new_track" if command in ("finish_track", "cancel_track") else command)
        selected = self.command_selected(command, self.record >= 0 or (self.family == "decals" and command == "add"),
                                         records, kind)
        enabled = self._available() and selected and (gate.enabled or command == "cancel_track")
        reason = "" if command == "cancel_track" else gate.reason
        if not reason and not selected:
            reason = "Place at least three points" if command == "finish_track" else "Select a record"
        return Applicability.when(enabled, reason or "Unavailable", reason)

    def field_command(self, key):
        return "set"

    def field_enabled(self, key, enabled, available, kind):
        return enabled

    def field_gate(self, key):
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
        return Applicability.when(enabled, tooltip or "Unavailable", self.field_tooltip(key, enabled, tooltip))

    def field_tooltip(self, key, enabled, tooltip):
        return tooltip

    # Commands (formerly MainWindow._feature_command).
    def execute(self, command):
        doc = self.session.map_document
        if doc is None:
            return None

        def run():
            gate = doc.feature_capability(self.family, "new_track" if command == "finish_track" else command)
            if not gate.enabled:
                raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
            return self.perform(doc, command)
        return self._run(run)

    def perform(self, doc, command):
        raise NotImplementedError


class DecalsController(FeatureController):
    id = "decals"
    title = "Decals"
    attribute = "decals"
    rail = "Decals"
    family = "decals"
    legacy_tools = ("Decals",)
    SETTINGS = (
        _field("position", str, "", "Position x, y, z", 0),
        _field("render_mode", int, None, "Render Mode", 1, choices=tuple((i, str(i)) for i in range(14))),
        _field("scale_x", float, 10.0, "Scale X", 2, range=(1, 100)),
        _field("scale_y", float, 10.0, "Scale Y", 3, range=(1, 100)),
        _field("angle", float, 0.0, "Angle (degrees)", 4, range=(-1e12, 1e12)),
        _field("intensity", float, 1.0, "Intensity", 5, range=(.1, 1)),
        _field("column", int, 0, "Picker column", 6, range=(0, 3)),  # pass14 §1, audited 16-slot atlas
        _field("row", int, 0, "Picker row", 7, range=(0, 3)),
    )
    COMMANDS = _commands("decals")

    def record_values(self, record):
        if record is None:
            return {"render_mode": 0, "scale_x": 10, "scale_y": 10, "intensity": 1}
        values = {"position": _text(record.position), "render_mode": record.render_mode,
                  "angle": None if record.angle is None else math.degrees(record.angle),
                  "intensity": record.intensity}
        if record.scale:
            values.update(zip(("scale_x", "scale_y"), record.scale))
        if record.picker:
            values.update(zip(("column", "row"), record.picker))
        return values

    def field_command(self, key):
        return "move" if key == "position" else "add"

    def field_tooltip(self, key, enabled, tooltip):
        if key in DECAL_PLACEMENT and enabled:
            tooltip = "Current placement settings. " + capability("decals", self.kind(), "set").reason
        record = self.current()
        if key in ("column", "row") and record is not None and record.picker is not None:
            tooltip += f"\nStored cell: {record.picker}; authoring clamps to 0..3"
        return tooltip

    def decal_settings(self):
        mode = self.get("render_mode")
        return dict(render_mode=-1 if mode is None else mode, angle=math.radians(self.get("angle")),
                    scale=(self.get("scale_x"), self.get("scale_y")), intensity=self.get("intensity"),
                    picker=(self.get("column"), self.get("row")))

    def perform(self, doc, command):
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

    def place_at(self, gx, gy):
        doc = self.session.map_document
        if doc is None:
            return None
        x, y = grid_to_world(gx, gy)
        settings = self.decal_settings()
        result = self._run(lambda: doc.add_decal(x, y, **settings))
        if result:
            self._host("select_feature_record", "decals", len(doc.decals) - 1, False)
        return result

    def move_by(self, index, dx, dy):
        doc = self.session.map_document
        if doc is None or not 0 <= index < len(doc.decals or ()):
            return None
        x, y = doc.decals[index].position[:2]
        wx, wy = grid_to_world(dx, dy)
        return self._run(lambda: doc.move_decal(index, x + wx, y + wy))


TRACK_PROPERTY_KEYS = ("track_type", "segment_width", *TRACK_RANGES, "clamp_u", "clamp_v")


class TracksController(FeatureController):
    id = "tracks"
    title = "Tracks"
    attribute = "tracks"
    rail = "Tracks"
    family = "tracks"
    legacy_tools = ("Tracks",)
    SETTINGS = (
        _field("texture", str, "", "Texture", 0),
        _field("track_type", int, None, "Type", 1, choices=((0, "Shoreline"), (1, "Road"), (2, "River"))),
        _field("segment_width", float, 1.0, "Segment Width", 2, range=(1, 100)),
        *(_field(key, float, float(min(max(0, low), high)), key.replace("_", " ").title(), 3 + i, range=(low, high))
          for i, (key, (low, high)) in enumerate(TRACK_RANGES.items())),
        _field("clamp_u", int, None, "Clamp U", 12, choices=((0, "Off"), (1, "On"))),
        _field("clamp_v", int, None, "Clamp V", 13, choices=((0, "Off"), (1, "On"))),
        _field("counts", str, "", "Points / Display flags / Spacing", 14),
        _field("point_position", str, "", "Position x, y, z", 15),
        _field("point_width", float, 0.0, "Width", 16, range=(-2e40, 2e40)),
        _field("track_width", float, 0.0, "Track Width (delta to all points)", 17, range=(-2e40, 2e40)),
    )
    COMMANDS = _commands("tracks")

    def __init__(self, hub):
        super().__init__(hub)
        self.pending = PendingTrack()
        self.point = -1
        self.textures = ()

    def record_label(self, record):
        return record.texture

    def set_textures(self, names):
        self.textures = tuple(names)
        self.changed.emit("texture_names")

    def texture_names(self):
        unique = {}
        for name in list(self.textures) + [t.texture for t in getattr(self.model, "tracks", None) or ()]:
            unique.setdefault(name.casefold(), name)
        return sorted(unique.values(), key=str.casefold)

    def point_values(self, record):
        point = self.point
        if record is not None and 0 <= point < len(record.points):
            width = record.widths[point] if point < len(record.widths) else None
            return {"point_position": _text(record.points[point]), "point_width": width, "track_width": width}
        if record is not None:
            return {"point_position": _text((0., 0., 0.)), "point_width": 10.0}
        return {}

    def record_values(self, record):
        self.point = min(max(0, self.point), (len(record.points) if record else 0) - 1)
        if record is None:
            return {}
        props = dict(record.properties)
        values = {"texture": record.texture,
                  "counts": f"{len(record.points)} / {props['display_flags']} / {props['spacing']}"}
        values.update({key: props[key] for key in self._settings if key in props})
        values.update(self.point_values(record))
        return values

    def select_point(self, point):
        self.point = point
        record = self.current()
        self.load({name: self._fit(name, value) for name, value in self.point_values(record).items()})
        self.request_refresh()
        return record is not None and 0 <= point < len(record.points)

    def command_selected(self, command, selected, records, kind):
        if command in ("new_track", "finish_track", "cancel_track"):
            selected = command == "new_track" or self.pending.active
            if command == "finish_track":
                selected = selected and len(self.pending.points) >= 3
        if command in ("move_point", "delete_point", "set_point", "set_width"):
            selected = selected and self.point >= 0
        return selected

    def gate(self, command):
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

    def field_command(self, key):
        return {"texture": "set_texture", "point_position": "move_point", "point_width": "set_point",
                "track_width": "set_width"}.get(key, "set")

    def field_enabled(self, key, enabled, available, kind):
        if key in ("point_position", "point_width"):
            return available and self.record >= 0 and capability("tracks", kind, "add_point").enabled
        if key == "track_width":
            return enabled and self.point >= 0
        return enabled

    def execute(self, command):
        if command == "cancel_track":
            self._host("clear_track_placement")
            return None
        return super().execute(command)

    def perform(self, doc, command):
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
            self._host("start_track_placement")
            return None
        if command == "finish_track":
            if not self.pending.active:
                return None
            result = doc.new_track(tuple(self.pending.points))
            if result:
                self._host("clear_track_placement")
                self._host("select_feature_record", "tracks", len(doc.tracks) - 1, True)
            return result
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
        _field("preserve", bool, True, "Preserve existing zones", 0, tool=True),
        _field("brush", str, "Circle", "Brush", 1, choices=(("Circle", "Circle"), ("Square", "Square")), tool=True),
        _field("cell_radius", int, 0, "Cell radius", 2, range=(0, 10), tool=True),
        _field("connection_type", str, None, "Connection type", 3, choices=_connection_choices, tool=True),
        _field("name", str, "", "Current Zone Name", 4),
        _field("centre", str, "", "Current Zone Center Point", 5),
        _field("identity", str, "", "Zone ID", 6),
        _field("connections", str, "", "Current Zone Connections", 7),
        _field("counts", str, "", "Cells / Hint count", 8),
        _field("token", str, None, "Hint Token", 9, choices=tuple((token, token) for token in HINT_TOKENS)),
        _field("value", float, 0.0, "Hint Value", 10, range=(-2e40, 2e40)),
        Setting("zone_mode", str, "", "Zone mode", "Zones", 11),
    )
    COMMANDS = _commands("zones")

    def __init__(self, hub):
        super().__init__(hub)
        self.hint = -1
        choices = self.choices("connection_type")
        self._values["connection_type"] = choices[0].value if choices else None

    def record_label(self, record):
        return record.name

    def hint_values(self, record):
        if record is not None and 0 <= self.hint < len(record.hints):
            token, value = record.hints[self.hint]
            return {"token": token, "value": value}
        return {}

    def record_values(self, record):
        self.hint = -1
        if record is None:
            return {"token": HINT_TOKENS[0]}
        values = {"name": record.name, "centre": record.centre, "identity": record.zone_id,
                  "connections": record.connections, "counts": f"{len(record.cells)} / {record.hint_count}"}
        if record.hints:
            self.hint = 0
            values.update(self.hint_values(record))
        return values

    def select_hint(self, row):
        self.hint = row
        self.load({name: self._fit(name, value) for name, value in self.hint_values(self.current()).items()})
        self.request_refresh()

    def refresh(self):
        # A zone mode whose command closed is switched off (the old checkable buttons did this).
        mode = self.get("zone_mode")
        if mode and not self.gate(mode).enabled:
            self.set("zone_mode", "")
        super().refresh()

    def command_selected(self, command, selected, records, kind):
        if command == "generate":
            selected = self.editable_land and kind == "land"
        if command in ("reset_connections", "auto_connect"):
            selected = bool(records)
        if command in ("remove_hint", "replace_hint", "set_hint_value"):
            selected = selected and self.hint >= 0
        return selected

    def field_command(self, key):
        return {"preserve": "generate", "token": "add_hint", "value": "set_hint_value", "brush": "paint_cells",
                "cell_radius": "paint_cells", "connection_type": "connect"}.get(key, "set")

    def field_enabled(self, key, enabled, available, kind):
        if key == "preserve":
            return available and self.editable_land and kind == "land" and capability("zones", kind, "generate").enabled
        return enabled

    def execute(self, command):
        result = super().execute(command)
        if result and command == "add":
            doc = self.session.map_document
            self._host("select_feature_record", "zones", len(doc.zones) - 1, True)
        return result

    def perform(self, doc, command):
        if command in ZONE_MODES:
            self.set("zone_mode", command, force=True)  # re-announced even when already active
            return None
        if command == "reset_connections":
            return doc.reset_zone_connections()
        if command == "auto_connect":
            return doc.auto_connect_zones()
        if command == "generate":
            if not doc.editable or doc.kind != "land":
                raise kernel.WriteRefusal("read-only-map", "Zone generation requires editable land")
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
            return doc.add_hint(index, self.get("token") or "", self.get("value"))
        if command == "set_hint_value":
            return doc.set_hint_value(index, hint, self.get("value"))
        if command == "replace_hint":
            return doc.replace_hint_token(index, hint, self.get("token") or "")
        if command == "remove_hint":
            return doc.remove_hint(index, hint)
        if command == "delete":
            return doc.delete_zone(index)
        # Pass 29: the editor names a new zone New Zone N and centres it on the
        # ground point under the viewport centre; rename it with Apply parameters.
        x, y = self._host("view_centre_world") or (0.0, 0.0)
        return doc.add_zone(None, kernel.object_position(doc.tree, doc.heights, x, y, 0.))

    # View gestures.
    def activate_mode(self, mode):
        """True when the view should enter mode; a closed gate clears it and reports."""
        doc = self.session.map_document

        def check():
            gate = doc.feature_capability("zones", mode)
            if not gate.enabled:
                self.set("zone_mode", "")
                raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
            return self.record >= 0
        return bool(self._run(check))

    def paint(self, index, mode, cells):
        doc = self.session.map_document
        command = doc.paint_zone_cells if mode == "paint_cells" else doc.erase_zone_cells
        return self._run(lambda: command(index, cells))

    def connect(self, index, other):
        doc = self.session.map_document

        def execute():
            type_name = self.get("connection_type") or ""
            code = connection_code(type_name)
            zone, target = doc.zones[index], doc.zones[other]
            connected = dict(zone.connections).get(target.zone_id, 0) & code
            command = doc.disconnect_zones if connected else doc.connect_zones
            return command(index, other, type_name)
        return self._run(execute)

    def set_centre(self, index, gx, gy):
        doc = self.session.map_document

        def execute():
            x, y = grid_to_world(gx, gy)
            return doc.set_zone_centre(index, kernel.object_position(doc.tree, doc.heights, x, y, 0.))
        return self._run(execute)


def _handler(command):
    def run(self):
        return self.execute(command)
    run.__name__ = f"cmd_{command}"
    return run


for _cls in (DecalsController, TracksController, ZonesController):
    for _command in BUTTONS[_cls.family].values():
        setattr(_cls, f"cmd_{_command}", _handler(_command))
