"""Objects tool: Select and Place (the design notes recorded test results).

Edits go through the map document and its undo history. The 2D view's marker
selection is the selection authority (as before this refactor); without a view
the session's selection is used.
"""

import numpy as np

from .. import kernel
from ..raster import grid_to_world
from .base import ToolController
from .schema import Applicability, Choice, Command, Setting, StateSource

OBJECT_COMMANDS = ("objects.delete", "objects.cut", "objects.copy", "objects.paste",
                   "objects.duplicate", "objects.rotate")
FALLBACK_NOTE = "; model bounds unavailable, using Spacing + 20 world units"


def _verified():
    from .. import templates  # read at call time; tests patch it
    return templates.IN_MAP_DUPLICATE_VERIFIED


def _selected(controller):
    editable, _, _ = controller.capabilities()
    return (editable and bool(controller.selected_ids()) and not controller.active()
            and controller.hub.tool() == "Select")


SELECT_REASON = "Select objects with the Select tool on an editable map"


def _delete(c):
    return Applicability.when(_selected(c) and c.capabilities()[2], SELECT_REASON)


def _rotate(c):
    return Applicability.when(_selected(c) and c.capabilities()[1], SELECT_REASON)


def _copy(c):
    return Applicability.when(_selected(c) and _verified(), SELECT_REASON)


def _cut(c):
    return Applicability.when(_selected(c) and c.capabilities()[2] and _verified(), SELECT_REASON)


def _duplicate(c):
    from ..templates import IN_MAP_NOTICE
    return Applicability.when(_selected(c) and _verified(), SELECT_REASON,
                              "Duplicate selected objects" if _verified() else IN_MAP_NOTICE)


def _paste(c):
    editable, _, _ = c.capabilities()
    return Applicability.when(bool(editable and not c.active() and c.hub.tool() == "Select"
                                   and c.clipboard and _verified()), "Copy objects first")


def _placing(c):
    return Applicability.when(c.capabilities()[0], "Open a map whose objects can be edited")


class ObjectsController(ToolController):
    id = "objects"
    title = "Objects"
    attribute = "objects"
    rail = "Objects"
    legacy_tools = ("Select", "Place")

    SETTINGS = (
        Setting("type_search", str, "", "Search types", "Place", 0, applicability=_placing,
                legacy_alias="Search available type names"),
        Setting("placement_type", object, None, "Place type", "Place", 1, editor_id="type_picker",
                applicability=_placing),
        Setting("cell_snap", bool, False, "Cell Snap", "Place", 2),
        Setting("spacing", float, 0.0, "Spacing", "Place", 3, range=(0.0, 100.0), decimals=2),
        Setting("properties", object, None, "Properties", "Properties", 4, state_source=StateSource.RECORDS,
                editor_id="object_properties"),
    )
    COMMANDS = (
        Command("objects.delete", "Delete objects", "delete", availability=_delete, shortcut=("Delete",)),
        Command("objects.cut", "Cut objects", "cut", availability=_cut, shortcut=("Ctrl+X",)),
        Command("objects.copy", "Copy objects", "copy", availability=_copy, shortcut=("Ctrl+C",),
                transaction_boundary="none"),
        Command("objects.paste", "Paste objects", "paste", availability=_paste, shortcut=("Ctrl+V",)),
        Command("objects.duplicate", "Duplicate objects", "duplicate", availability=_duplicate,
                shortcut=("Ctrl+J",)),
        Command("objects.rotate", "Rotate heading +15°", "rotate", availability=_rotate, shortcut=("R",)),
    )

    def __init__(self, hub):
        super().__init__(hub)
        self.clipboard = []
        self._drag_origin = self._drag_positions = None
        self._extents = {}

    # State the commands read.
    @property
    def provider(self):
        return getattr(self.host, "template_provider", None) or getattr(self, "_provider", None)

    @provider.setter
    def provider(self, value):
        self._provider = value

    def placement_choices(self):
        from ..templates import IN_MAP_NOTICE
        if self.provider is None:
            return ()
        query = self.get("type_search").strip().casefold()
        return tuple(Choice(value, f"{value.name} ({value.source})", self.provider.enabled(value),
                            "" if self.provider.enabled(value) else IN_MAP_NOTICE)
                     for value in self.provider.choices() if query in value.name.casefold())

    def cycle_placement(self, direction):
        if not direction or self.hub.tool() != "Place" or not self.applicability("placement_type").enabled:
            return False
        candidates = [c.value for c in self.placement_choices() if c.enabled]
        if not candidates:
            return False
        current = self.get("placement_type")
        if current in candidates:
            index = (candidates.index(current) + (1 if direction > 0 else -1)) % len(candidates)
        else:
            index = 0 if direction > 0 else -1
        return self.set("placement_type", candidates[index]) if candidates[index] != current else False

    def capabilities(self):
        doc = self.session.map_document
        editable = doc is not None and getattr(doc, "objects_editable", False)
        writes = deletes = False
        if editable:
            try:
                writes, deletes = kernel.object_capabilities(getattr(doc, "kind", "land"))
            except Exception:
                editable = False
        return editable, writes, deletes

    def active(self):
        doc = self.session.map_document
        return doc is not None and doc.history.stroke is not None

    def space(self):
        return getattr(self.session.map_document, "kind", None) == "space"

    def selected_ids(self):
        view = getattr(self.host, "view", None)
        if view is not None and hasattr(view, "selected_ids"):
            return set(view.selected_ids())
        return set(self.session.selection)

    def select(self, ids, *, ordered=False):
        ids = list(ids)
        if ordered:
            self.session.set_selection(ids)
        apply = getattr(self.host, "_set_selection", None)
        if callable(apply):
            apply(ids)
            return
        if not ordered:
            order = [oid for oid in self.session.selection if oid in ids]
            self.session.set_selection(order + [oid for oid in ids if oid not in order])
        doc = self.session.map_document
        if doc is not None:
            doc.selection = set(ids)

    def can_place(self):
        editable, _, _ = self.capabilities()
        choice = self.get("placement_type")
        provider = self.provider
        return bool(editable and choice is not None and provider is not None and provider.enabled(choice)
                    and not self.active())

    def record_value(self, name):
        doc, ids = self.session.map_document, self.selected_ids()
        if doc is None or len(ids) != 1:
            return None
        return next((obj for obj in doc.objects if obj.objectid in ids), None)

    def commit_record(self, name, value):
        if "heading" in value:
            return self.rotate_object(value["objectid"], value["heading"]) is not None
        return self.move_object(value["objectid"], value["x"], value["y"], value.get("z")) is not None

    def _edit(self, operation):
        try:
            return operation()
        except Exception as exc:
            self.report("error", f"Object edit refused: {kernel.error_message(exc)}")
            self.hub.notify_actions()
            return None

    # Commands.
    def delete(self):
        doc = self.session.map_document
        return self._edit(lambda: doc.delete_objects(sorted(doc.selection)))

    def rotate(self, delta=15.0):
        doc = self.session.map_document
        headings = {oid: doc.object(oid).rotation[2] + delta for oid in doc.selection}
        return self._edit(lambda: doc.rotate_objects(headings))

    def _ordered_selection(self):
        doc = self.session.map_document
        return [oid for oid in self.session.selection if oid in doc.selection]

    def copy(self):
        doc, ids = self.session.map_document, self._ordered_selection()
        clipboard = self._edit(lambda: doc.copy_objects(ids, provider=self.provider))
        if clipboard is not None:
            self.clipboard = clipboard
            self.hub.notify_actions()
        return clipboard

    def cut(self):
        # Petroglyph's Cut runs its Copy snapshot, then its Delete; same here.
        doc, ids = self.session.map_document, self._ordered_selection()
        clipboard = self._edit(lambda: doc.copy_objects(ids, provider=self.provider))
        if clipboard is None:
            return None
        self.clipboard = clipboard
        self._edit(lambda: doc.delete_objects(sorted(doc.selection)))
        self.hub.notify_actions()
        return clipboard

    def paste(self, point=None):
        doc = self.session.map_document
        if point is None:
            point = self.host._paste_point()
        ids = self._edit(lambda: doc.paste_objects(self.provider, self.clipboard, *point))
        if ids is None:
            return None
        # The document callback receives a set; keep clipboard order so a
        # following Copy keeps paste order.
        self.select(ids, ordered=True)
        message = f"Pasted {len(ids)} objects; skipped {len(self.clipboard) - len(ids)}"
        if doc.paste_clone_count:
            message += (f"; cloned {doc.paste_clone_count} objects"
                        " because game XML was unavailable for their types")
        self.report("info", message)
        return ids

    def duplicate(self):
        doc = self.session.map_document
        ids = self._edit(lambda: doc.duplicate_objects(self.provider, sorted(doc.selection)))
        if ids:
            self.select(ids)
        return ids

    def move_object(self, oid, x, y, z=None):
        doc = self.session.map_document
        return self._edit(lambda: doc.move_object(oid, x, y, z=z))

    def rotate_object(self, oid, heading):
        doc = self.session.map_document
        return self._edit(lambda: doc.rotate_object(oid, heading))

    # Drag gesture (transient; dropped by close_transients).
    def begin_drag(self, gx, gy):
        doc = self.session.map_document
        if doc is None or not doc.objects_editable:
            return
        self._drag_origin = np.array(grid_to_world(gx, gy))
        self._drag_positions = {oid: doc.object(oid).position[:2] for oid in doc.selection}

    def move_drag(self, gx, gy, keep_z):
        if self._drag_origin is None:
            return
        doc = self.session.map_document
        delta = np.array(grid_to_world(gx, gy)) - self._drag_origin
        if not np.any(delta):
            return
        if doc.history.stroke is None:
            doc.begin_stroke("Move objects")
            self.hub.notify_actions()
        positions = {oid: tuple(np.asarray(position) + delta) for oid, position in self._drag_positions.items()}
        self._edit(lambda: doc.move_objects(positions, keep_z=keep_z, cell_snap=self.get("cell_snap")))

    def end_drag(self):
        self._drag_origin = self._drag_positions = None

    def close_transients(self):
        super().close_transients()
        self.end_drag()

    # Placement.
    def placement_geometry(self, gx, gy, endx, endy, line):
        from ..placement_tools import alo_x_extent, facing_angle, line_positions
        press, cursor = grid_to_world(gx, gy), grid_to_world(endx, endy)
        heading = facing_angle(press, cursor)
        fallback = False
        if not line:
            return [press], heading, fallback
        choice, provider = self.get("placement_type"), self.provider
        game_data, kind = getattr(self.host, "game_data", None), self.session.map_document.kind
        key = (id(game_data), id(provider.xml), choice.name, kind)
        if key not in self._extents:
            extent = None
            if game_data is not None and provider.xml is not None:
                try:
                    synth = kernel.import_kernel_module("ted_object_synth")
                    chain = synth._type_chain(provider.xml.definitions, choice.name)
                    tag = "LAND_MODEL_NAME" if kind == "land" else "SPACE_MODEL_NAME"
                    node = synth._nearest(chain, tag)
                    name = node.text.strip() if node is not None else ""
                    if name:
                        if not name.lower().endswith(".alo"):
                            name += ".alo"
                        extent = alo_x_extent(game_data.read("DATA/ART/MODELS/" + name))
                except (OSError, ValueError, KeyError):
                    pass
            self._extents[key] = extent
        extent, spacing = self._extents[key], self.get("spacing")
        fallback = extent is None or extent + spacing <= 0
        step = spacing + (20. if fallback else extent)
        return line_positions(press, cursor, step), heading, fallback

    def preview_positions(self, points, heading, fallback):
        doc = self.session.map_document
        crc = kernel.import_kernel_module("crc").eaw_crc32(self.get("placement_type").name)
        positions = doc.placement_positions(points, cell_snap=self.get("cell_snap"), type_crc=crc,
                                            heading=heading)
        self.report("info", f"Placement preview: {len(points)} objects" + (FALLBACK_NOTE if fallback else ""))
        return positions

    def place(self, points, heading, fallback, line):
        doc, choice = self.session.map_document, self.get("placement_type")
        ids = self._edit(lambda: doc.place_objects(self.provider, choice, points, heading=heading,
                                                   label="Place line" if line else "Place object",
                                                   cell_snap=self.get("cell_snap")))
        if ids:
            self.select(ids)
            self.report("info", f"Placed {len(ids)} objects" + (FALLBACK_NOTE if fallback else ""))
        return ids
