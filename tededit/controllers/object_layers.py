"""User and automatic object layers with hide and lock (X5, P8-D11).

The layers live in the map sidecar (P8-D4): every command is one undo entry
that dirties the document and never changes the map file. The list shows
the user layers in order, then the four automatic layers, which follow the
asset browser's chips and need the game XML (the window resolves each map
type's layer at idle, MainWindow._sync_automatic_layers). The hide and lock
filter itself is ``object_layers.layer_filter``; ObjectsController applies
it to every view.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from .. import object_layers
from ..object_layers import AUTOMATIC, AutoLayer, UserLayer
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


class ObjectLayersController(ToolController):
    id = "object_layers"
    title = "Layers"
    attribute = "object_layers"
    rail = None

    SETTINGS = (
        Setting("rows", object, (), "Object layers", "Layers", 0, state_source=StateSource.RECORDS,
                editor_id="object_layers", applicability=lambda c: Applicability.when(*c.document_state()),
                tooltip="User layers and the automatic layers (markers, props, units, structures): hide and "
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
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._selected = None       # the list's row: view state, not a setting
        self._rows = ()
        self._key = None
        self._labels = (None, {})
        self._label_inputs = None     # what each object's Layer label and filter match read (_refresh)

    def attached(self) -> None:
        self.session.document_edited.connect(self._edited)
        self.session.document_replaced.connect(self._replaced)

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

    def rows(self) -> tuple:
        doc = self._document()
        if doc is None:
            self._rows, self._key = (), None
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
        counts = dict.fromkeys(AUTOMATIC, 0)
        if automatic:
            for obj in doc.objects:
                name = automatic.get(obj.type_crc)
                if name in counts:
                    counts[name] += 1
        states = {auto.name: auto for auto in doc.sidecar.auto_layers}
        result = [LayerRow(layer.name, False, len(layer.members), layer.hidden, layer.locked, ok, reason)
                  for layer in doc.sidecar.layers]
        for name in AUTOMATIC:
            state = states.get(name, AutoLayer(name))
            enabled = ok and automatic is not None
            result.append(LayerRow(name, True, counts[name], state.hidden, state.locked, enabled,
                                   reason if not ok else "" if enabled else NO_XML))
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
    def _same_categories(before: dict | None, now: dict | None) -> bool:
        """Whether two automatic maps give every type the same layer: a type
        mapped to None (in no automatic layer) labels and filters like an
        unmapped one. No map at all (no game XML) is not an empty one."""
        if before is now:
            return True
        if before is None or now is None:
            return False

        def named(mapping: dict) -> dict:
            return {crc: name for crc, name in mapping.items() if name is not None}
        return named(before) == named(now)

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
                       and inputs[3] == now[3] and self._same_categories(inputs[4], now[4])
                       and not self._labels_moved(inputs, now))
        if self.rows() != before or not same_inputs:
            self.changed.emit("rows")
        if self._selected is not None and self._selected >= len(self._rows):
            self._selected = None
        self.request_refresh()

    def _edited(self, kind: str, document) -> None:
        if kind != "map":
            return
        change = getattr(document, "change", None)
        if change is not None and not (change.full or change.sidecar or change.objects_added
                                       or change.objects_removed):
            return          # a move or a field edit: no row changes
        self._refresh()

    def _replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self._selected = None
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

    def layer_text(self, oid: int, type_crc: int) -> str:
        """The Layer cell of an object: its user layer, else its automatic
        layer in brackets, else empty; " (locked)" when it is locked."""
        doc = self._document()
        if doc is None:
            return ""
        layers = doc.sidecar.layers
        if self._labels[0] is not layers:
            self._labels = (layers, {oid: layer.name for layer in layers for oid in layer.members})
        text = self._labels[1].get(oid)
        if text is None:
            automatic = doc.automatic_layers
            name = automatic.get(type_crc) if automatic else None
            text = f"({name})" if name else ""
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
            if doc.automatic_layers is not None:
                names += [f"({name})" for name in AUTOMATIC]
        return [*names, "No layer"]

    def matches(self, name: str, oid: int, type_crc: int) -> bool:
        """Whether an object passes the layer filter ``name``."""
        if name in (None, "", "All layers"):
            return True
        doc = self._document()
        if doc is None:
            return True
        user = object_layers.layer_of(doc.sidecar, oid)
        automatic = doc.automatic_layers.get(type_crc) if doc.automatic_layers else None
        if name == "No layer":
            return user is None and automatic is None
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
        if not self._set(replace(doc.sidecar, layers=(*doc.sidecar.layers, UserLayer(name))), "New layer"):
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

    def assign(self) -> bool:
        index = self._user_index()
        ids = self.hub.objects.selected_ids()
        if index is None or not ids:
            return False
        doc = self._document()
        ids, shared = object_layers.unique_ids(doc.objects, ids)
        if shared:
            self.report("warning", f"{shared} selected objects share an id with another object and cannot "
                                   "join a layer")
            if not ids:
                return False
        name = doc.sidecar.layers[index].name
        changed: bool = self._set(object_layers.with_assignment(doc.sidecar, ids, name), "Assign to layer")
        if changed:
            self.report("info", f"Assigned {len(ids)} objects to {name}")
        return changed

    def unassign(self) -> bool:
        index = self._user_index()
        ids = set(self.hub.objects.selected_ids())
        if index is None or not ids:
            return False
        doc = self._document()
        layer = doc.sidecar.layers[index]
        members = tuple(oid for oid in layer.members if oid not in ids)
        if members == layer.members:
            self.report("info", f"No selected object is in {layer.name}")
            return False
        layers = list(doc.sidecar.layers)
        layers[index] = replace(layer, members=members)
        changed = self._set(replace(doc.sidecar, layers=tuple(layers)), "Remove from layer")
        if changed:
            self.report("info", f"Removed {len(layer.members) - len(members)} objects from {layer.name}")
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
            states = {auto.name: auto for auto in doc.sidecar.auto_layers}
            states[row.name] = replace(states.get(row.name, AutoLayer(row.name)), **{flag: value})
            # Only non-default states are stored, in AUTOMATIC's order.
            autos = tuple(states[name] for name in AUTOMATIC
                          if name in states and (states[name].hidden or states[name].locked))
            sidecar = replace(doc.sidecar, auto_layers=autos)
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
