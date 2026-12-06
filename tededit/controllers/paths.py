"""The Path tool (X4): stored paths, their recipe, handles and Apply.

A path's control points and its recipe live in the map sidecar (P8-D4).
The controller owns the pending (unstored) points, the selected path (view
state), the handle drag and the recipe settings. Editing a setting changes
nothing until Apply; adding, editing, renaming and deleting a path are
sidecar entries; Apply plans the write (``MapDocument.plan_path``), asks
first when vertices were edited since the last apply (P8-K4), then commits
one "Apply path" entry.
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from PySide6.QtCore import Signal

from .. import kernel
from ..paths import (CLIFF_NOTE, GRADES, KINDS, PRESETS, SIDES, TRACKS, PathOverlay, Recipe, StoredPath, distinct_points,
                     overlay as path_overlay)
from ..sidecar import paths_unreadable
from .base import ToolController
from .schema import Applicability, Command, CommitPolicy, Setting, StateSource
from .terrain import PATH_TOOL, _height_bounds, _slot_choices

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument, PathResult
    from ..replay import ReplayDocument
    from ..sidecar import Sidecar
    from .schema import GestureEntry

UNREADABLE = "This map's paths were written by a newer TED-Edit"
UNAVAILABLE = "Paths need an editable land map (space maps have no heights)"
CUSTOM = "Custom"
RECIPE_FIELDS = tuple(f.name for f in fields(Recipe))
# The map owns these: a preset never sets them, and they never make it Custom.
MAP_FIELDS = ("texture_slot", "end_height")
PASSABILITY_TEXTS = (("Off", "Off"), ("Water in the bed", "Water in the bed (0x20)"),
                     ("River rule", "River rule (0x20 under the River track)"))
GATES = ("new_track", "set", "set_width", "delete", "apply_river_passability")
KERNEL_MODULES = ("ted_format", "ted_tracks", "ted_river_passability", "ted_edit", "ted_populate")


def _editable(c: PathController) -> bool:
    doc = c.session.map_document
    return doc is not None and doc.editable and doc.kind == "land" and doc.heights is not None


def _path_state(c: PathController) -> str:
    """'' when the Path tool can write, else why not."""
    doc = c.session.map_document
    if not _editable(c):
        return UNAVAILABLE
    if paths_unreadable(doc.sidecar):
        return UNREADABLE
    if c.hub.tool() != PATH_TOOL:
        return "Used by the Path tool"
    return ""


def _for_path(c: PathController) -> Applicability:
    reason = _path_state(c)
    return Applicability.when(not reason, reason)


def _when(condition: Callable[..., Any], reason: str) -> Callable[..., Any]:
    def applies(c: PathController) -> Applicability:
        base = _path_state(c)
        if base:
            return Applicability.when(False, base)
        return Applicability.when(condition(c), reason)
    return applies


CORRIDOR_ONLY = "Used by a corridor (road, river or carve)"
CLIFF_ONLY = "Used by a cliff"
FOLLOW_ONLY = "Used when the grade follows the terrain"
DESCEND_ONLY = "Used when the grade descends to an end height"
# The reasons a setting does not apply to the recipe's kind or grade: the
# Legacy Path box hides those rows.
KIND_REASONS = (CORRIDOR_ONLY, CLIFF_ONLY, FOLLOW_ONLY, DESCEND_ONLY)
_corridor = _when(lambda c: c.get("kind") == "Corridor", CORRIDOR_ONLY)
_cliff = _when(lambda c: c.get("kind") == "Cliff", CLIFF_ONLY)
_follow = _when(lambda c: c.get("kind") == "Corridor" and c.get("grade") == "Follow terrain", FOLLOW_ONLY)
_descend = _when(lambda c: c.get("kind") == "Corridor" and c.get("grade") == "Descend", DESCEND_ONLY)
_storable = _when(lambda c: c.storable(), "Click two or more points first")
_selected = _when(lambda c: c.selected_index() is not None, "Select a path in the list")
_target = _when(lambda c: c.storable() or c.selected_index() is not None,
                "Select a path or click points for a new one")


def _choices(*values) -> tuple[tuple[str, str], ...]:
    return tuple((v, v) for v in values)


_ROAD = PRESETS["Road"]


def _float(name: str, label: str, order: int, lo: float, hi: float, applicability: Callable[..., Any],
           tooltip: str | None = None, decimals: int = 1) -> Setting:
    return Setting(name, float, getattr(_ROAD, name), label, "Path", order, range=(lo, hi), decimals=decimals,
                   applicability=applicability, commit_policy=CommitPolicy.EDITING_FINISHED, tooltip=tooltip)


class PathController(ToolController):
    id = "paths"
    title = "Paths"
    attribute = "paths"
    rail = "Height"
    session_tools = (PATH_TOOL,)
    preview_changed = Signal()

    SETTINGS = (
        Setting("paths", object, (), "Paths", "Paths", 0, state_source=StateSource.RECORDS, editor_id="path_list",
                applicability=_for_path,
                tooltip="The map's stored paths (kept in the sidecar); double-click a row to rename it"),
        Setting("preset", str, "Road", "Preset", "Path", 1, choices=_choices(*PRESETS, CUSTOM),
                applicability=_for_path,
                tooltip="Load a recipe; the texture slot and the Descend end height are the map's and stay"),
        Setting("kind", str, "Corridor", "Kind", "Path", 2, choices=_choices(*KINDS), applicability=_for_path,
                tooltip="Corridor: a road, river or carve along the path. Cliff: one side raised (or lowered) "
                        "to a near-vertical face. " + CLIFF_NOTE),
        _float("width", "Width", 3, 20.0, 2000.0, _corridor, "The bed's width (world units)"),
        _float("bank", "Bank falloff", 4, 0.0, 1000.0, _for_path,
               "The falloff beyond the bed (a cliff's back falloff)"),
        Setting("grade", str, "Follow terrain", "Grade", "Path", 5, choices=_choices(*GRADES),
                applicability=_corridor,
                tooltip="Flatten across: each cross-section flat at the ground on the path. Follow terrain: "
                        "that height smoothed along the path. Descend: from the first point's ground to "
                        "the end height"),
        _float("smoothing", "Smoothing", 6, 20.0, 5000.0, _follow, "Along-path smoothing (world units)"),
        Setting("end_height", float, 0.0, "End height", "Path", 7, range=_height_bounds, decimals=3,
                applicability=_descend, commit_policy=CommitPolicy.EDITING_FINISHED),
        _float("carve", "Carve depth", 8, 0.0, 1000.0, _corridor, "How far the bed is cut below the grade (0 for a road)"),
        Setting("texture", bool, True, "Paint texture", "Path", 9, applicability=_corridor),
        Setting("texture_slot", int, None, "Texture slot", "Path", 10, editor_id="layer_swatches",
                choices=_slot_choices, applicability=_corridor),
        _float("texture_width", "Texture width", 11, 20.0, 2000.0, _corridor),
        Setting("track", str, "None", "Track", "Path", 12, choices=_choices(*TRACKS), applicability=_corridor,
                tooltip="Create a track along the path (the editor's default texture; a River track for "
                        "the river rule); a re-apply replaces the path's own track"),
        Setting("passability", str, "Off", "Passability", "Path", 13, choices=PASSABILITY_TEXTS,
                applicability=_corridor,
                tooltip="Off writes no passability. Water in the bed writes 0x20 over the width. The river rule "
                        "writes 0x20 on the cells the kernel's River track rule marks"),
        Setting("side", str, "Left", "Raised side", "Path", 14, choices=_choices(*SIDES), applicability=_cliff,
                tooltip="Left or right of the direction of travel (first point to last)"),
        _float("height", "Height", 15, -5000.0, 5000.0, _cliff, "How far the side is raised (negative lowers)"),
        _float("face_width", "Face width", 16, 20.0, 60.0, _cliff, "The near-vertical face's width (20-60)"),
        _float("top_width", "Top width", 17, 0.0, 5000.0, _cliff, "The raised top's width before the falloff"),
        Setting("impassable", bool, False, "Impassable face (0x100)", "Path", 18, applicability=_cliff),
    )
    COMMANDS = (
        Command("paths.new", "New path", "new_path", availability=_for_path,
                tooltip="Deselect the path, then click points for a new one"),
        Command("paths.store", "Add path", "store", availability=_storable,
                tooltip="Store the clicked points as a path in the list"),
        Command("paths.delete", "Delete path", "delete", availability=_selected,
                tooltip="Delete the selected path (its applied terrain and track stay)"),
        Command("paths.apply", "Apply", "apply", availability=_target,
                tooltip="Apply the path's recipe (Enter)"),
        Command("paths.cancel", "Cancel", "cancel", availability=_for_path,
                tooltip="Discard the clicked points or the drag (Esc)"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.pending = []           # a new path's points (world x, y); not in the sidecar
        self.hover_handle = None    # the handle under the cursor (set by the routers)
        self.dragging = None        # the handle being dragged
        self._drag_points = None    # the drag's local copy of the points
        self._selected = None       # the list's row: view state
        self._overlay = (None, None)
        self._shown = None
        self._shown_draft_point: tuple[float, float] | None = None
        self._shown_paths = None
        self._loading = False
        self._tool = None

    def attached(self) -> None:
        self.hub.session_controller.changed.connect(self._session_changed)
        self.session.document_replaced.connect(self._document_replaced)
        self.session.document_edited.connect(self._document_edited)
        self.changed.connect(self._setting_changed)

    # -- state ---------------------------------------------------------------

    def _document(self) -> MapDocument | None:
        return self.session.map_document if not _path_state(self) else None

    def stored_paths(self) -> tuple:
        doc = self.session.map_document
        sidecar = getattr(doc, "sidecar", None)
        return sidecar.paths if sidecar is not None else ()

    def record_value(self, name: str) -> tuple:
        if name == "paths":
            return self.stored_paths()
        return self._values[name]

    def selected_index(self) -> int | None:
        index = self._selected
        return index if isinstance(index, int) and 0 <= index < len(self.stored_paths()) else None

    def storable(self) -> bool:
        return distinct_points(self.pending) >= 2

    def editing_points(self) -> tuple:
        if self._drag_points is not None:
            return tuple(self._drag_points)
        if self.pending:
            return tuple(self.pending)
        index = self.selected_index()
        return self.stored_paths()[index].points if index is not None else ()

    def handle_points(self) -> tuple:
        return self.editing_points() if self.hub.tool() == PATH_TOOL else ()

    def path_texts(self) -> tuple:
        """One row per path: "{name}: {k} points, {preset or kind}, {applied | not applied}"."""
        return tuple(f"{p.name}: {len(p.points)} points, {_preset_of(p.recipe, p.recipe.kind)}, {_state(p)}"
                     for p in self.stored_paths())

    def gesture_available(self, entry: GestureEntry) -> bool:
        if entry.operation_id in ("paths.handle", "paths.remove"):
            return self.hover_handle is not None
        return True

    # -- recipe and presets --------------------------------------------------

    def recipe(self) -> Recipe:
        return Recipe(**{name: self._values[name] for name in RECIPE_FIELDS})

    def set(self, name: str, value: float | str, *, force: bool = False) -> bool:
        ok = super().set(name, value, force=force)
        if not ok or self._loading:
            return ok
        if name == "preset" and self._values["preset"] in PRESETS:
            self.load_preset(self._values["preset"])
        elif name in RECIPE_FIELDS and name not in MAP_FIELDS:
            self._set_preset(_preset_of(self.recipe(), CUSTOM))
        return ok

    def _set_preset(self, name: str) -> None:
        if self._values["preset"] != name:
            self._values["preset"] = name
            self.changed.emit("preset")

    def _load_recipe(self, recipe: Recipe, preset: str) -> None:
        self._loading = True
        try:
            self.load({name: getattr(recipe, name) for name in RECIPE_FIELDS})
            self._set_preset(preset)
        finally:
            self._loading = False

    def load_preset(self, name: str) -> None:
        """The preset's recipe, keeping the map's texture slot and end height."""
        recipe = replace(PRESETS[name], **{field: self._values[field] for field in MAP_FIELDS})
        self._load_recipe(recipe, name)

    def _setting_changed(self, name: str) -> None:
        if name in RECIPE_FIELDS:
            self._push()

    # -- selection and the list ----------------------------------------------

    def select(self, index: int | None) -> None:
        """The list's current row (None for none): loads its recipe and shows its handles."""
        index = index if isinstance(index, int) and 0 <= index < len(self.stored_paths()) else None
        if index != self._selected:
            self._selected = index
            if index is not None:
                if self.pending:
                    self.report("info", f"{len(self.pending)} clicked points dropped: a stored path was chosen")
                self.pending = []
                self._drop_drag()
                path = self.stored_paths()[index]
                self._load_recipe(path.recipe, _preset_of(path.recipe, CUSTOM))
            self.changed.emit("paths")
            self.request_refresh()
        self._push()

    def new_path(self) -> bool:
        self.select(None)
        self.pending = []
        self._drop_drag()
        self._push()
        self.report("info", "Click points for a new path")
        return True

    def _commit(self, sidecar: Sidecar, label: str) -> bool:
        doc = self._document()
        if doc is None:
            return False
        self.hub.end_stroke()
        try:
            return doc.set_sidecar(sidecar, label=label)
        except Exception as exc:
            self.report("error", f"{label} refused: {kernel.error_message(exc)}")
            return False

    def _replace_path(self, index: int, path: StoredPath, label: str) -> bool:
        doc = self.session.map_document
        items = list(doc.sidecar.paths)
        items[index] = path
        return self._commit(replace(doc.sidecar, paths=tuple(items)), label)

    def _next_name(self) -> str:
        names = {path.name for path in self.stored_paths()}
        n = 1
        while f"Path {n}" in names:
            n += 1
        return f"Path {n}"

    def store(self) -> bool:
        doc = self._document()
        if doc is None or not self.storable():
            self.report("warning", "Click two or more points first")
            return False
        path = StoredPath(self._next_name(), tuple(self.pending), self.recipe())
        if not self._commit(replace(doc.sidecar, paths=(*doc.sidecar.paths, path)), "Add path"):
            return False
        self.pending = []
        self._selected = len(doc.sidecar.paths) - 1
        self.changed.emit("paths")
        self._push()
        self.request_refresh()
        return True

    def rename(self, index: int, name: str) -> bool:
        paths = self.stored_paths()
        if self._document() is None or not isinstance(index, int) or not 0 <= index < len(paths):
            return False
        name = str(name).strip()
        if not name:
            self.report("warning", "A path needs a name")
            self.changed.emit("paths")
            return False
        if any(path.name == name for i, path in enumerate(paths) if i != index):
            self.report("warning", f"Another path is named {name}")
            self.changed.emit("paths")
            return False
        if paths[index].name == name:
            return False
        return self._replace_path(index, replace(paths[index], name=name), "Rename path")

    def delete(self) -> bool:
        doc, index = self._document(), self.selected_index()
        if doc is None or index is None:
            return False
        items = list(doc.sidecar.paths)
        name = items.pop(index).name
        if not self._commit(replace(doc.sidecar, paths=tuple(items)), "Delete path"):
            return False
        self.select(None)
        self.report("info", f"Deleted {name}; its applied terrain and track stay (undo its Apply to remove them)")
        return True

    # -- gestures ------------------------------------------------------------

    def add_point(self, x: float, y: float) -> bool:
        """A click: a point appended to the selected path (one "Edit path"
        entry), or to the pending one."""
        if self._document() is None or self.dragging is not None:
            return False
        point = (float(x), float(y))
        index = self.selected_index()
        if index is not None:
            path = self.stored_paths()[index]
            return self._replace_path(index, replace(path, points=(*path.points, point)), "Edit path")
        self.pending.append(point)
        self._push()
        self.request_refresh()
        return True

    def remove_point(self, i: int) -> bool:
        if self._document() is None or self.dragging is not None:
            return False
        index = self.selected_index()
        if index is not None:
            path = self.stored_paths()[index]
            if not 0 <= i < len(path.points):
                return False
            if len(path.points) <= 2:
                self.report("warning", "A path keeps at least two points; delete the path instead")
                return False
            points = path.points[:i] + path.points[i + 1:]
            self.hover_handle = None
            return self._replace_path(index, replace(path, points=points), "Edit path")
        if not 0 <= i < len(self.pending):
            return False
        self.pending.pop(i)
        self.hover_handle = None
        self._push()
        self.request_refresh()
        return True

    def remove_last(self) -> bool:
        points = self.editing_points()
        return self.remove_point(len(points) - 1) if points else False

    def begin_handle(self, i: int | None) -> bool:
        points = self.handle_points()
        if self._document() is None or i is None or not 0 <= i < len(points):
            return False
        self._drag_points = list(points)
        self.dragging = i
        return True

    def drag_handle(self, x: float, y: float) -> bool:
        """The drag's copy and the overlay only: no grid, plan or sidecar work."""
        if self.dragging is None:
            return False
        self._drag_points[self.dragging] = (float(x), float(y))
        self._push()
        return True

    def end_handle(self) -> bool:
        if self.dragging is None:
            return False
        points = tuple(self._drag_points)
        self._drop_drag()
        index = self.selected_index()
        if index is not None:
            path = self.stored_paths()[index]
            if points != path.points:
                self._replace_path(index, replace(path, points=points), "Edit path")
        else:
            self.pending = list(points)
        self._push()
        return True

    def _drop_drag(self) -> None:
        self.dragging, self._drag_points = None, None

    def cancel_drag(self) -> bool:
        if self.dragging is None:
            return False
        self._drop_drag()
        self._push()
        return True

    def cancel(self, quiet: bool = False) -> bool:
        """Esc: the drag, else the pending points, else the selection."""
        if self.cancel_drag():
            return True
        if self.pending:
            self.pending = []
            self._push()
            self.request_refresh()
            if not quiet:
                self.report("info", "Path cancelled")
            return True
        if self._selected is not None:
            self.select(None)
            return True
        return False

    def close_transients(self) -> None:
        super().close_transients()
        self._drop_drag()
        self.pending = []
        self._push()

    # -- overlay -------------------------------------------------------------

    def overlay(self) -> PathOverlay | None:
        if self.hub.tool() != PATH_TOOL:
            return None
        points = self.editing_points()
        pending = bool(self.pending) or self.selected_index() is None
        key = (points, self.recipe(), pending)
        if self._overlay[0] != key:
            self._overlay = (key, path_overlay(points, key[1], pending))
        return self._overlay[1]

    def _push(self) -> None:
        shown: PathOverlay | None = self.overlay()
        points: tuple[tuple[float, float], ...] = self.handle_points() if shown is None else ()
        draft_point: tuple[float, float] | None = points[0] if len(points) == 1 else None
        if shown is not self._shown or draft_point != self._shown_draft_point:
            self._shown = shown
            self._shown_draft_point = draft_point
            self.preview_changed.emit()

    # -- signals -------------------------------------------------------------

    def _session_changed(self, name: str) -> None:
        if name != "tool":
            return
        tool = self.hub.tool()
        if tool != self._tool:
            self._tool = tool
            if tool == PATH_TOOL:
                from ..ui.timers import call_later
                call_later(0, self, self.prepare)
            else:
                self._drop_drag()
                self.pending = []
                self.hover_handle = None
        self._push()
        self.request_refresh()

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind != "map":
            return
        self._drop_drag()
        self.pending = []
        self.hover_handle = None
        self._selected = None
        self._shown_paths = None
        self.changed.emit("paths")
        self._push()
        self.request_refresh()

    def _document_edited(self, kind: str, _document) -> None:
        if kind != "map":
            return
        paths = self.stored_paths()
        if paths is self._shown_paths:
            return          # a brush stamp: the paths stand
        self._shown_paths = paths
        if self._selected is not None and not 0 <= self._selected < len(paths):
            self._selected = None
            self._drop_drag()
        self.changed.emit("paths")
        self._push()
        self.request_refresh()

    # -- idle preparation ----------------------------------------------------

    def prepare(self) -> None:
        """At idle after choosing the tool: import the kernel modules an
        Apply uses and read the track capabilities, so the first Apply pays
        no first-use cost (Review Focus 5)."""
        doc = self.session.map_document
        if doc is None or self.hub.tool() != PATH_TOOL:
            return
        for name in KERNEL_MODULES:
            try:
                kernel.import_kernel_module(name)
            except Exception:
                pass        # the Apply reports the refusal
        for command in GATES:
            try:
                doc.feature_capability("tracks", command)
            except Exception:
                pass        # the Apply reports the refusal

    # -- apply ---------------------------------------------------------------

    def apply(self) -> bool:
        doc = self._document()
        if doc is None:
            self.report("warning", _path_state(self) or UNAVAILABLE)
            return False
        if self.dragging is not None:
            return False
        index = self.selected_index()
        if self.pending:
            path, index = StoredPath(self._next_name(), tuple(self.pending), self.recipe()), None
        elif index is not None:
            path = replace(self.stored_paths()[index], recipe=self.recipe(), record=None)
        else:
            self.report("warning", "Select a path or click points for a new one")
            return False
        recipe = path.recipe
        if (recipe.kind == "Corridor" and recipe.texture and recipe.texture_slot is not None
                and self.hub.texture.refuse_locked(recipe.texture_slot)):
            return False
        self.hub.end_stroke()
        try:
            plan = doc.plan_path(path, index=index)
        except kernel.WriteRefusal as exc:
            self.report("warning", f"{path.name} not applied: {exc}")
            return False
        except Exception as exc:
            self.report("error", f"{path.name} not applied: {kernel.error_message(exc)}")
            return False
        if plan.kept_vertices > 0:
            text = (f"{path.name}: {plan.kept_vertices} vertices were edited since its last apply. They keep "
                    "their edits, and the path does not write them. Continue?")
            if not self.prompts.confirm("Re-apply path", text):
                self.report("info", "Re-apply cancelled; nothing changed")
                return False
        hub = self.hub
        begin = getattr(hub.host, "_begin_shell_refresh", None)
        token = begin() if callable(begin) else None
        try:
            result = doc.apply_path(plan)
        except Exception as exc:
            self.report("error", f"{path.name} refused: {kernel.error_message(exc)}")
            return False
        finally:
            if token is not None:
                hub.host._end_shell_refresh(token)
        self.pending = []
        self._drop_drag()
        self._selected = index if index is not None else len(doc.sidecar.paths) - 1
        self.changed.emit("paths")
        self._push()
        self.request_refresh()
        self._report_result(path.name, recipe, result)
        return True

    def _report_result(self, name: str, recipe: Recipe, result: PathResult) -> None:
        text = f"Applied {name}: {result.changed} vertices, {result.reseated} objects reseated"
        if result.track is not None:
            text += "; track created"
        if result.kept_vertices:
            text += f"; {result.kept_vertices} vertices edited since were kept"
        if result.protected_kept:
            text += f"; {result.protected_kept} protected vertices kept"
        if result.clamps:
            text += f"; {result.clamps} vertices clamped to the height range"
        if result.track_lost:
            text += ("; its earlier track could not be proven byte for byte to be this path's (moved, changed, "
                     "removed, duplicated, or recorded without that proof), so it was left in place")
        if result.stale_record:
            text += "; its last apply's record no longer matches the map, so nothing was restored"
        if recipe.kind == "Cliff":
            text += "; " + CLIFF_NOTE
        warn = result.track_lost or result.stale_record or not result.changed
        self.report("warning" if warn else "info", text)


def _state(path: StoredPath) -> str:
    if path.held() is not None:
        return "held (unknown data kept)"
    return "applied" if path.record is not None else "not applied"


def _preset_of(recipe: Recipe, otherwise: str) -> str:
    """The preset ``recipe`` is, the map's own fields aside, else ``otherwise``."""
    plain = replace(recipe, texture_slot=None, end_height=0.0)
    return next((name for name, preset in PRESETS.items() if preset == plain), otherwise)
