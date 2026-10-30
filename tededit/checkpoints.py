"""History checkpoints (Phase 8 X8), Qt-free: a named point in the map's
undo history for this session, with a copy of the planes and objects at
that point (the diff compares against it without replaying history).

A checkpoint names the entry on top of the undo stack when it was made (or
None at the initial state). ``position`` finds that entry again by
identity, on either stack, in Session.history_entries' numbering; once the
entry has left both stacks the checkpoint is gone, and ``drop_reason``
says why from the side it was last seen on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_CHECKPOINTS = 20
FELL_OUT = "fell out of the 200-entry history"
REPLACED = "was undone and replaced by a new edit"
TOO_MANY = f"{MAX_CHECKPOINTS} checkpoints at most; delete one first"
# Each plane and the document error keys that make it unreadable.
PLANES = {"heights": ("height", "heights"), "layers": ("texture", "layers"), "passability": ("passability",)}


@dataclass(frozen=True, eq=False)
class Snapshot:
    shape: tuple[int, int] | None
    heights: np.ndarray | None
    layers: np.ndarray | None
    passability: np.ndarray | None
    objects: dict                    # objectid -> (type_crc, x, y, z)
    errors: tuple[str, ...]          # the document's error keys


@dataclass(frozen=True, eq=False)
class Checkpoint:
    name: str
    entry: object                    # history.Stroke, or None at the initial state
    evicted: int                     # History.evicted when it was made
    snapshot: Snapshot


def capture(document) -> Snapshot:
    """Copies of the three planes (None when absent or unreadable), the
    objects' types and positions, and the error keys."""
    errors = dict(getattr(document, "errors", None) or {})
    planes = {}
    for name, keys in PLANES.items():
        value = getattr(document, name, None)
        planes[name] = None if value is None or any(errors.get(key) for key in keys) else np.array(value, copy=True)
    heights = getattr(document, "heights", None)
    objects = {o.objectid: (o.type_crc, *map(float, o.position)) for o in (getattr(document, "objects", None) or ())}
    return Snapshot(None if heights is None else tuple(heights.shape), planes["heights"], planes["layers"],
                    planes["passability"], objects, tuple(sorted(errors)))


def position(history, checkpoint: Checkpoint) -> int | None:
    """Its place in Session.history_entries' numbering (0 the initial
    state), or None once its entry left the history."""
    entry = checkpoint.entry
    if entry is None:
        return 0 if history.evicted == checkpoint.evicted else None
    for index, item in enumerate(history._undo):
        if item is entry:
            return index + 1
    redo = history._redo
    for index, item in enumerate(redo):
        if item is entry:
            return len(history._undo) + len(redo) - index
    return None


def on_redo_side(history, checkpoint: Checkpoint) -> bool:
    entry = checkpoint.entry
    return entry is not None and any(item is entry for item in history._redo)


def drop_reason(checkpoint: Checkpoint, was_redo: bool) -> str:
    """Why a checkpoint left: its entry fell off the bottom of the undo
    stack (or an initial state's), or it was undone and a new edit replaced
    the redo branch it was on."""
    return REPLACED if was_redo and checkpoint.entry is not None else FELL_OUT


# -- the diff (M8 Decision 8) ------------------------------------------------------------

HEIGHT_RGB = (255, 140, 0)
SLOT_RGB = (0, 200, 255)
CODE_RGB = (200, 80, 255)
MULTI_RGB = (255, 255, 255)          # two or more planes changed at a vertex
OBJECT_RGB = (255, 40, 40)
OPACITY_2D = 0.7
MESH_ALPHA = 0.6
MOVE_TOLERANCE = 1e-3                # world units on x, y or z
_CELL = 20.0
_PLANE_RGB = {"heights": HEIGHT_RGB, "layers": SLOT_RGB, "passability": CODE_RGB}


@dataclass(frozen=True, eq=False)
class DiffReport:
    """The live state against a checkpoint's snapshot; equality is identity
    (the views rebuild their meshes only for a new one)."""
    name: str
    height_cells: int
    slot_cells: int
    code_cells: int
    added: int
    removed: int
    moved: int
    not_compared: tuple[str, ...]    # "plane: why", for planes and objects left out
    rgba: np.ndarray                 # (h, w, 4) uint8 on the current grid, clear where nothing changed
    vertices: np.ndarray             # the 3D mesh, as symmetry_check.symmetry_mesh builds it
    indices: np.ndarray

    @property
    def summary(self):
        skipped = f"; not compared: {', '.join(self.not_compared)}" if self.not_compared else ""
        return (f'Since checkpoint "{self.name}": {self.height_cells:,} height, {self.slot_cells:,} slot and '
                f"{self.code_cells:,} passability cells changed; {self.added} objects added, {self.removed} "
                f"removed, {self.moved} moved{skipped}")


def _plane_state(before, after, name):
    """(changed bool plane, None) when ``name`` compares, else (None, why)."""
    keys = PLANES[name]
    if any(key in before.errors or key in after.errors for key in keys):
        return None, "unreadable"
    old, new = getattr(before, name), getattr(after, name)
    if old is None and new is None:
        return None, ""                      # neither state has the plane (a space map): nothing to say
    if old is None or new is None:
        return None, "unreadable"
    if old.shape != new.shape:
        return None, "the map's size changed"
    changed = old != new
    return (changed.any(axis=tuple(range(2, changed.ndim))) if changed.ndim > 2 else changed), None


def compute_diff(before: Snapshot, after: Snapshot, world, *, name="") -> DiffReport:
    """What changed from ``before`` (the checkpoint) to ``after`` (now): per
    plane, the vertices that differ, compared only when both states hold the
    plane readable at the same shape (else named in ``not_compared``, never
    drawn as changed); objects by id (a changed type is removed plus added).
    ``world`` is the current world height plane for the 3D mesh, or None."""
    from .symmetry_check import symmetry_mesh
    shape = after.shape if after.shape is not None else (0, 0)
    rgba = np.zeros((*shape, 4), np.uint8)
    hits = np.zeros(shape, np.uint8)
    counts, skipped = {}, []
    for plane in ("heights", "layers", "passability"):
        changed, why = _plane_state(before, after, plane)
        if changed is None or changed.shape != tuple(shape):
            counts[plane] = 0
            if why:
                skipped.append(f"{plane}: {why}")
            continue
        counts[plane] = int(np.count_nonzero(changed))
        rgba[changed & (hits == 0)] = (*_PLANE_RGB[plane], 255)
        rgba[changed & (hits > 0)] = (*MULTI_RGB, 255)
        hits += changed
    added = removed = moved = 0
    if "objects" in before.errors or "objects" in after.errors:
        skipped.append("objects: unreadable")
    else:
        marks = []
        old, new = before.objects, after.objects
        for objectid, row in new.items():
            was = old.get(objectid)
            if was is None or was[0] != row[0]:
                added += 1
                marks.append(row)
            elif any(abs(a - b) > MOVE_TOLERANCE for a, b in zip(was[1:], row[1:])):
                moved += 1
                marks.append(row)
        for objectid, row in old.items():
            now = new.get(objectid)
            if now is None or now[0] != row[0]:
                removed += 1
                marks.append(row)
        rows, cols = shape
        for _type, x, y, _z in marks:
            ix, iy = int(round(x / _CELL)), int(round(y / _CELL))
            if -1 <= ix <= cols and -1 <= iy <= rows:
                rgba[max(0, iy - 1):max(0, iy + 2), max(0, ix - 1):max(0, ix + 2)] = (*OBJECT_RGB, 255)
    vertices, indices = symmetry_mesh(world, rgba)
    return DiffReport(name, counts["heights"], counts["layers"], counts["passability"], added, removed, moved,
                      tuple(skipped), rgba, vertices, indices)
