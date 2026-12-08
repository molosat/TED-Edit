"""User layers, categories and their temporary viewport focus.

Layer edits are undo entries in the map sidecar. The focus snapshot belongs to
this controller, and ObjectsController applies ``object_layers.layer_filter``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Mapping

from PySide6.QtCore import Signal

from .. import object_layers
from ..model import ObjectInfo
from ..object_categories import CATEGORY_COLOURS, UNCATEGORISED
from ..object_layers import AUTOMATIC, EMPTY_FOCUS, AutoLayer, LayerFocus, UserLayer
from .base import ToolController
from .schema import Applicability, Command, Setting, StateSource

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument
    from ..sidecar import Sidecar

NO_XML = "Automatic layers need the game XML"
SHRANK = " (the selection keeps only visible, unlocked objects)"


@dataclass(frozen=True)
class LayerRow:
    name: str
    automatic: bool
    count: int
    hidden: bool
    locked: bool
    enabled: bool
    reason: str
    colour: str


def _available(c: ObjectLayersController) -> Applicability:
    return Applicability.when(*c.document_state())


def _row_needed(automatic_ok: bool) -> Callable[..., Any]:
    def availability(c: ObjectLayersController) -> Applicability:
        ok, reason = c.document_state()
        if not ok:
            return Applicability.when(False, reason)
        row = c.selected_row()
        if row is None:
            return Applicability.when(False, "Select a layer in the list")
        if row.automatic and not automatic_ok:
            return Applicability.when(False, "Automatic layers cannot be renamed, deleted or assigned")
        return Applicability.when(row.enabled, row.reason)
    return availability


def _assign(c: ObjectLayersController) -> Applicability:
    state = _row_needed(False)(c)
    if not state.enabled:
        return state
    return Applicability.when(bool(c.hub.objects.selected_ids()), "Select objects")


def _focused_objects(c: ObjectLayersController) -> Applicability:
    return Applicability.when(bool(c.focus.objects), "Focus a layer with objects")


class ObjectLayersController(ToolController):
    id = "object_layers"
    title = "Layers"
    attribute = "object_layers"
    rail = None

    # This controller emits the focus snapshot for the Layers table and MainWindow.
    focus_changed = Signal(object)

    SETTINGS = (
        Setting("rows", object, (), "Object layers", "Layers", 0, state_source=StateSource.RECORDS,
                editor_id="object_layers", applicability=lambda c: Applicability.when(*c.document_state()),
                tooltip="User layers and object categories: hide and "
                        "lock are undo entries saved in the sidecar; the map file does not change"),
    )
    COMMANDS = (
        Command("object_layers.new", "New layer...", "new", availability=_available,
                tooltip="Add a user layer"),
        Command("object_layers.rename", "Rename layer...", "rename", availability=_row_needed(False),
                tooltip="Rename the selected user layer"),
        Command("object_layers.delete", "Delete layer", "delete", availability=_row_needed(False),
                tooltip="Delete the selected user layer; its objects stay, in no layer"),
        Command("object_layers.assign", "Assign selection to layer", "assign", availability=_assign,
                tooltip="Move the selected objects into the selected user layer"),
        Command("object_layers.unassign", "Remove selection from layer", "unassign", availability=_assign,
                tooltip="Take the selected objects out of the selected user layer"),
        Command("object_layers.toggle_hidden", "Hide or show layer", "toggle_hidden",
                availability=_row_needed(True),
                tooltip="Hide or show the selected layer's objects (they still count everywhere)"),
        Command("object_layers.toggle_locked", "Lock or unlock layer", "toggle_locked",
                availability=_row_needed(True),
                tooltip="Lock or unlock the selected layer: locked objects cannot be picked or edited"),
        Command("object_layers.clear_focus", "Clear focus", "clear_focus", target_document="none",
                availability=lambda c: Applicability.when(c.focus.active, "Focus a layer")),
        Command("object_layers.frame_focus", "Frame focus", "frame_focus", target_document="none",
                availability=_focused_objects),
        Command("object_layers.select_focused", "Select focused", "select_focused", target_document="none",
                availability=_focused_objects),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._selected = None       # the list's row: view state, not a setting
        self._rows = ()
        self._key = None
        self._label_inputs = None     # what each object's Layer label and filter match read (_refresh)
        self._category_rows: dict[str, list[int]] = {}
        self.focus: LayerFocus = EMPTY_FOCUS

    def attached(self) -> None:
        self.session.document_edited.connect(self._on_session_document_edited)
        self.session.document_replaced.connect(self._on_session_document_replaced)

    # -- state ---------------------------------------------------------------

    def _document(self) -> MapDocument | None:
        doc = self.session.map_document
        return doc if doc is not None and hasattr(doc, "sidecar") else None

    def document_state(self) -> tuple[bool, str]:
        doc = self._document()
        if doc is None:
            return False, "Open a map"
        if object_layers.unreadable(doc.sidecar, "layers"):
            return False, object_layers.LAYERS_UNREADABLE
        return True, ""

    def record_value(self, name: str) -> tuple:
        if name == "rows":
            return self.rows()
        return self._values[name]

    def rows(self) -> tuple[LayerRow, ...]:
        doc = self._document()
        if doc is None:
            self._rows, self._key = (), None
            self._category_rows.clear()
            return ()
        key = (doc.sidecar.layers, doc.sidecar.auto_layers, doc.sidecar.extra, doc.objects,
               doc.automatic_layers)
        held = self._key
        if held is not None and held[:3] == key[:3] and held[3] is key[3] and held[4] is key[4]:
            return self._rows
        self._key = key
        self._rows = self._compute_rows(doc)
        return self._rows

    def _compute_rows(self, doc: MapDocument) -> tuple[LayerRow, ...]:
        ok, reason = self.document_state()
        automatic = doc.automatic_layers
        category_rows: dict[str, list[int]] = {name: [] for name in AUTOMATIC}
        for index, placed in enumerate(doc.objects):
            category_rows[doc.category_of_type(placed.type_crc)].append(index)
        self._category_rows = category_rows
        states = {auto.name: auto for auto in doc.sidecar.auto_layers}
        result = [LayerRow(layer.name, False, len(layer.members), layer.hidden, layer.locked, ok, reason, layer.colour)
                  for layer in doc.sidecar.layers]
        for name in AUTOMATIC:
            state = states.get(name, AutoLayer(name))
            enabled = ok and (automatic is not None or name == UNCATEGORISED)
            result.append(LayerRow(name, True, len(category_rows[name]), state.hidden, state.locked, enabled,
                                   reason if not ok else "" if enabled else NO_XML, CATEGORY_COLOURS[name]))
        return tuple(result)

    def _label_key(self) -> tuple | None:
        """What the views' Layer labels and layer filters read besides the
        rows: the document, its objects, the user layers (their members),
        the automatic layers' states and the automatic map."""
        doc = self._document()
        if doc is None:
            return None
        return doc, doc.objects, doc.sidecar.layers, doc.sidecar.auto_layers, doc.automatic_layers

    @staticmethod
    def same_categories(before: Mapping[int, str] | None, now: Mapping[int, str] | None) -> bool:
        """Existing rows only need relabelling when their type's category changed."""
        if before is now:
            return True
        if before is None or now is None:
            return False

        return all(before[crc] == now[crc] for crc in before.keys() & now.keys())

    @staticmethod
    def _labels_moved(before: tuple, now: tuple) -> bool:
        """Whether an object present before and now changed user layer. A
        bulk command that renumbers objects carries their memberships to
        the new ids: new rows read their labels afresh, so that is no
        change to announce."""
        if before[2] == now[2]:
            return False

        def owners(layers: tuple) -> dict:
            return {oid: n for n, layer in enumerate(layers) for oid in layer.members}
        old, new = owners(before[2]), owners(now[2])
        moved = {oid for oid in old.keys() | new.keys() if old.get(oid) != new.get(oid)}
        if not moved or before[1] is now[1]:
            return bool(moved)
        kept = {obj.objectid for obj in before[1]} & {obj.objectid for obj in now[1]}
        return not moved.isdisjoint(kept)

    def _refresh(self) -> None:
        """Emit "rows" when the rows changed, or what the object labels and
        filters read did (equal counts can hide a membership or category
        change); a recomputed equal value is no change, so a bulk command
        does not make every view walk its rows for nothing."""
        before, inputs = self._rows, self._label_inputs
        now = self._label_inputs = self._label_key()
        same_inputs = (inputs is not None and now is not None and inputs[0] is now[0]
                       and inputs[3] == now[3] and self.same_categories(inputs[4], now[4])
                       and not self._labels_moved(inputs, now))
        rows = self.rows()
        if self.focus.active:
            self._refresh_focus(self.focus.layers.intersection((row.automatic, row.name) for row in rows if row.enabled))
        if self._selected is not None and self._selected >= len(self._rows):
            self._selected = None
        if rows != before or not same_inputs:
            self.changed.emit("rows")
            self.request_refresh()

    def _on_session_document_edited(self, kind: str, document: MapDocument) -> None:
        if kind != "map":
            return
        change = getattr(document, "change", None)
        if change is not None and not (change.full or change.sidecar or change.objects_added
                                       or change.objects_removed):
            if self.focus.active and self._focus_touched_by(document, change.objects_changed):
                self._refresh()
            return          # a move or a field edit: no row changes
        self._refresh()

    def _focus_touched_by(self, document: MapDocument, changed_ids: frozenset[int]) -> bool:
        """A focused object moved or changed, or a changed object's type now falls in a focused
        category; moves of other objects leave the focus as it is, which matters on large maps."""
        if not self.focus.ids.isdisjoint(changed_ids):
            return True
        focused_categories = {name for automatic, name in self.focus.layers if automatic}
        if not focused_categories:
            return False
        # Read occurrences, not document.object(): a deleted id has none and a shipped map can repeat an id.
        occurrences = document.object_occurrences()
        return any(document.category_of_type(placed.type_crc) in focused_categories
                   for oid in changed_ids for placed in occurrences.get(oid, ()))

    def _on_session_document_replaced(
        self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None,
    ) -> None:
        if kind == "map":
            self.select(None)
            self.clear_focus()
            self._refresh()

    def layers_resolved(self) -> None:
        """The window set the document's automatic-layer map."""
        self._refresh()

    def select(self, index: int | None) -> None:
        """The layers list's current row (None for no row)."""
        index = index if isinstance(index, int) and index >= 0 else None
        if index != self._selected:
            self._selected = index
            self.request_refresh()

    def selected_index(self) -> int | None:
        index = self._selected
        return index if index is not None and index < len(self.rows()) else None

    def selected_row(self) -> LayerRow | None:
        index = self.selected_index()
        return None if index is None else self.rows()[index]

    def is_focused(self, row: LayerRow) -> bool:
        return (row.automatic, row.name) in self.focus.layers

    def set_focused(self, row: LayerRow, is_focused: bool) -> None:
        if not row.enabled or self.is_focused(row) == is_focused:
            return
        changed = {(row.automatic, row.name)}
        focused = self.focus.layers | changed if is_focused else self.focus.layers - changed
        self._refresh_focus(focused)

    def _refresh_focus(self, focused: frozenset[tuple[bool, str]]) -> None:
        focus = self._compute_focus(focused) if focused else EMPTY_FOCUS
        if focus == self.focus:
            return
        self.focus = focus
        self.focus_changed.emit(focus)
        self.request_refresh()

    def _compute_focus(self, focused: frozenset[tuple[bool, str]]) -> LayerFocus:
        doc = self._document()
        assert doc is not None, "Focus requires a map document"
        self.rows()     # rebuilds the per-category index if the objects changed since the last refresh
        objects = doc.objects
        focused_records: dict[int, ObjectInfo] = {}
        colours: dict[tuple[int, int], str] = {}
        for category in AUTOMATIC:
            if (True, category) not in focused:
                continue
            for index in self._category_rows[category]:
                placed = objects[index]
                focused_records[id(placed)] = placed
                colours[placed.objectid, placed.type_crc] = CATEGORY_COLOURS[category]
        # User-layer colours take precedence when both memberships are focused.
        for layer in doc.sidecar.layers:
            if (False, layer.name) not in focused or not layer.members:
                continue
            occurrences = doc.object_occurrences()
            for object_id in layer.members:
                if doc.sidecar.layer_index.get(object_id) is not layer:
                    continue
                for placed in occurrences.get(object_id, ()):
                    focused_records[id(placed)] = placed
                    colours[object_id, placed.type_crc] = layer.colour
        return LayerFocus(focused, MappingProxyType(colours), tuple(focused_records.values()),
                          frozenset(object_id for object_id, _type_crc in colours))

    def clear_focus(self) -> None:
        self._refresh_focus(frozenset())

    def frame_focus(self) -> None:
        self.host.view.fit_objects(self.focus.objects)

    def select_focused(self) -> None:
        doc = self._document()
        assert doc is not None, "Focus requires a map document"
        occurrences = doc.object_occurrences()
        ordered_ids = dict.fromkeys(placed.objectid for placed in self.focus.objects)
        # The selection identifies records by id, so a partial match would select unrelated records.
        self.hub.objects.select(object_id for object_id in ordered_ids
                                if all((object_id, placed.type_crc) in self.focus.colours
                                       for placed in occurrences[object_id]))

    def layer_colour(self, oid: int, type_crc: int) -> str:
        doc = self._document()
        if doc is None:
            return CATEGORY_COLOURS[UNCATEGORISED]
        layer = object_layers.layer_of(doc.sidecar, oid)
        return layer.colour if layer is not None else CATEGORY_COLOURS[doc.category_of_type(type_crc)]

    def layer_text(self, oid: int, type_crc: int) -> str:
        """The Layer cell of an object: its user layer, else its automatic
        layer in brackets, else empty; " (locked)" when it is locked."""
        doc = self._document()
        if doc is None:
            return ""
        layer = object_layers.layer_of(doc.sidecar, oid)
        text = layer.name if layer is not None else f"({doc.category_of_type(type_crc)})"
        if oid in object_layers.layer_filter(doc).locked:
            text = f"{text} (locked)" if text else "(locked)"
        return text

    def filter_names(self) -> list[str]:
        """The layer filter's entries: All layers, each user layer, each
        automatic layer (with the game XML), No layer."""
        doc = self._document()
        names = ["All layers"]
        if doc is not None:
            names += [layer.name for layer in doc.sidecar.layers]
            categories = AUTOMATIC if doc.automatic_layers is not None else (UNCATEGORISED,)
            names += [f"({name})" for name in categories]
        return [*names, "No layer"]

    def matches(self, name: str, oid: int, type_crc: int) -> bool:
        """Whether an object passes the layer filter ``name``."""
        if name in (None, "", "All layers"):
            return True
        doc = self._document()
        if doc is None:
            return True
        user = object_layers.layer_of(doc.sidecar, oid)
        automatic = doc.category_of_type(type_crc)
        if name == "No layer":
            return user is None
        if name.startswith("(") and name.endswith(")"):
            return automatic == name[1:-1]
        return user is not None and user.name == name

    # -- commands ------------------------------------------------------------

    def _set(self, value: Sidecar, label: str) -> bool:
        doc = self._document()
        try:
            return doc.set_sidecar(value, label=label)
        except Exception as exc:
            from .. import kernel
            self.report("warning", f"Layer edit refused: {kernel.error_message(exc)}")
            return False

    def _name(self, title: str, default: str, *, current: str | None = None) -> str | None:
        name = self.prompts.text(title, "Name", default)
        if name is None or not name.strip():
            return None
        name = name.strip()
        doc = self._document()
        if any(layer.name.casefold() == name.casefold() and layer.name != current
               for layer in doc.sidecar.layers):
            self.report("warning", f"A layer named {name} exists")
            return None
        return name

    def new(self) -> bool:
        ok, reason = self.document_state()
        if not ok:
            self.report("warning", reason)
            return False
        doc = self._document()
        names, n = {layer.name.casefold() for layer in doc.sidecar.layers}, 1
        while f"layer {n}" in names:
            n += 1
        name = self._name("New layer", f"Layer {n}")
        if name is None:
            return False
        colour = object_layers.user_layer_colour(len(doc.sidecar.layers))
        if not self._set(replace(doc.sidecar, layers=(*doc.sidecar.layers, UserLayer(name, colour=colour))), "New layer"):
            return False
        self.select(len(doc.sidecar.layers) - 1)
        self.report("info", f"Added layer {name}")
        return True

    def _user_index(self) -> int | None:
        row = self.selected_row()
        if row is None or row.automatic or not row.enabled:
            self.report("warning", "Select a user layer in the list")
            return None
        return self.selected_index()

    def rename(self) -> bool:
        index = self._user_index()
        if index is None:
            return False
        doc = self._document()
        layer = doc.sidecar.layers[index]
        name = self._name("Rename layer", layer.name, current=layer.name)
        if name is None or name == layer.name:
            return False
        layers = list(doc.sidecar.layers)
        layers[index] = replace(layer, name=name)
        changed = self._set(replace(doc.sidecar, layers=tuple(layers)), "Rename layer")
        if changed:
            self.report("info", f"Renamed layer {layer.name} to {name}")
        return changed

    def delete(self) -> bool:
        index = self._user_index()
        if index is None:
            return False
        doc = self._document()
        layers = list(doc.sidecar.layers)
        layer = layers.pop(index)
        changed = self._set(replace(doc.sidecar, layers=tuple(layers)), "Delete layer")
        if changed:
            self.select(None)
            self.report("info", f"Deleted layer {layer.name}; its {len(layer.members)} objects are in no layer")
        return changed

    def set_colour(self, layer_name: str, colour: str) -> bool:
        doc = self._document()
        if doc is None or not self.document_state()[0] or not object_layers.COLOUR_PATTERN.fullmatch(colour):
            return False
        layers = tuple(replace(layer, colour=colour) if layer.name == layer_name else layer
                       for layer in doc.sidecar.layers)
        return self._set(replace(doc.sidecar, layers=layers), "Change layer colour")

    def assign(self) -> bool:
        index: int | None = self._user_index()
        ids: tuple[int, ...] = self.hub.objects.selected_ids()
        if index is None or not ids:
            return False
        doc: MapDocument | None = self._document()
        assert doc is not None, "A user layer must belong to an open map"
        shared: int
        ids, shared = object_layers.unique_ids(doc.objects, ids)
        if shared:
            self.report("warning", f"{shared} selected objects share an id with another object and cannot "
                                   "join a layer")
            if not ids:
                return False
        name: str = doc.sidecar.layers[index].name
        assigned: tuple[int, ...] = object_layers.assignment_ids(doc.sidecar, ids)
        changed: bool = self._set(object_layers.with_assignment(doc.sidecar, ids, name), "Assign to layer")
        if changed:
            self.report("info", f"Assigned {len(assigned)} objects to {name}")
        return changed

    def unassign(self) -> bool:
        index: int | None = self._user_index()
        ids: tuple[int, ...] = self.hub.objects.selected_ids()
        if index is None or not ids:
            return False
        doc: MapDocument | None = self._document()
        assert doc is not None, "A user layer must belong to an open map"
        layer: UserLayer = doc.sidecar.layers[index]
        members: tuple[int, ...] = tuple(oid for oid in ids if object_layers.layer_of(doc.sidecar, oid) is layer)
        if not members:
            self.report("info", f"No selected object is in {layer.name}")
            return False
        removed: int = sum(oid in doc.sidecar.layer_index for oid in object_layers.assignment_ids(doc.sidecar, members))
        changed: bool = self._set(object_layers.with_assignment(doc.sidecar, members, None), "Remove from layer")
        if changed:
            self.report("info", f"Removed {removed} objects from their layers")
        return changed

    def _toggle(self, flag: str) -> bool:
        ok, reason = self.document_state()
        row = self.selected_row()
        if not ok or row is None or not row.enabled:
            self.report("warning", reason or (row.reason if row is not None else "Select a layer in the list"))
            return False
        doc = self._document()
        value = not getattr(row, flag)
        if row.automatic:
            sidecar = object_layers.with_category_state(doc.sidecar, (row.name,), **{flag: value})
        else:
            index = self.selected_index()
            layers = list(doc.sidecar.layers)
            layers[index] = replace(layers[index], **{flag: value})
            sidecar = replace(doc.sidecar, layers=tuple(layers))
        before = len(self.session.selection)
        label = {("hidden", True): "Hide layer", ("hidden", False): "Show layer",
                 ("locked", True): "Lock layer", ("locked", False): "Unlock layer"}[flag, value]
        if not self._set(sidecar, label):
            return False
        word = {"Hide layer": "hidden", "Show layer": "shown", "Lock layer": "locked",
                "Unlock layer": "unlocked"}[label]
        shrank = SHRANK if len(self.session.selection) < before else ""
        self.report("info", f"Layer {row.name}: {row.count} objects {word}{shrank}")
        return True

    def toggle_hidden(self) -> bool:
        return self._toggle("hidden")

    def toggle_locked(self) -> bool:
        return self._toggle("locked")
