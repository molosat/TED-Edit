"""Terrain windows and field/object preview snapshots for commit-level undo."""

from dataclasses import dataclass, field

import numpy as np

from .changes import NOTHING, Change, union_window

# Dropped entries History holds for release_dropped; past this many batches
# the oldest is freed at once.
DROPPED_HELD = 16


@dataclass
class PlaneChange:
    rows: slice
    columns: slice
    before: np.ndarray
    after: np.ndarray | None = None


@dataclass
class Stroke:
    label: str
    planes: dict[str, PlaneChange] = field(default_factory=dict)
    flatten_height: float | None = None
    objects_before: object = None
    objects_after: object = None
    redo_before: tuple = ()
    # Controller-owned selections around the edit, {name: (before, after)}.
    selections: dict = field(default_factory=dict)


class History:
    """The cap is an entry count, defaulting to 200 completed drags."""

    def __init__(self, document, max_entries: int = 200):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 0:
            raise ValueError("max_entries must be a nonnegative integer")
        self.document = document
        self.max_entries = max_entries
        self._undo: list[Stroke] = []
        self._redo: list[Stroke] = []
        self.stroke: Stroke | None = None
        # Entries trimmed off the bottom of the undo stack at the cap, ever
        # (Phase 8 X8: an initial-state checkpoint leaves at the first).
        self.evicted = 0
        self.callbacks = []
        # (entry, "before" | "after", serial) of the latest undo or redo.
        self.last_restored = None
        self._restores = 0
        # Entries that left the stacks, freed by release_dropped (the window
        # calls it when edits go quiet) rather than inside the commit or undo
        # that dropped them: a length-changing pair's check pins its
        # copy-on-write tree (verify.PreviewCheck), and freeing one took 5 ms
        # of the next undo on the real map.
        self._dropped = []

    def _drop(self, held):
        if held:
            self._dropped.append(held)
            if len(self._dropped) > DROPPED_HELD:
                del self._dropped[0]

    @property
    def dropped_pending(self):
        """Whether release_dropped has entries to free."""
        return bool(self._dropped)

    def release_dropped(self):
        """Free the entries dropped since the last call; returns how many
        batches went."""
        dropped, self._dropped = self._dropped, []
        count = len(dropped)
        dropped.clear()
        return count

    def _notify(self):
        for callback in tuple(self.callbacks):
            callback(self.document)

    @property
    def can_undo(self):
        return bool(self._undo) and self.stroke is None

    @property
    def can_redo(self):
        return bool(self._redo) and self.stroke is None

    @property
    def undo_label(self):
        return self._undo[-1].label if self.can_undo else None

    @property
    def redo_label(self):
        return self._redo[-1].label if self.can_redo else None

    @property
    def labels(self):
        return tuple(entry.label for entry in self._undo)

    def entries(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return tuple(e.label for e in self._undo), tuple(e.label for e in reversed(self._redo))

    def begin_stroke(self, label: str):
        if self.stroke is not None:
            raise RuntimeError("a stroke is already active")
        self.stroke = Stroke(label, redo_before=tuple(self._redo))
        self._redo.clear()
        return self.stroke

    def capture(self, name, rows, columns):
        """Extend the before window, retaining pre-drag values in the overlap."""
        if self.stroke is None:
            raise RuntimeError("begin_stroke must precede changes")
        plane = getattr(self.document, name)
        old = self.stroke.planes.get(name)
        if old is None:
            self.stroke.planes[name] = PlaneChange(rows, columns, plane[rows, columns].copy())
            return
        r = slice(min(rows.start, old.rows.start), max(rows.stop, old.rows.stop))
        c = slice(min(columns.start, old.columns.start), max(columns.stop, old.columns.stop))
        before = plane[r, c].copy()
        before[old.rows.start-r.start:old.rows.stop-r.start,
               old.columns.start-c.start:old.columns.stop-c.start] = old.before
        self.stroke.planes[name] = PlaneChange(r, c, before)

    def capture_objects(self):
        if self.stroke is None:
            raise RuntimeError("begin_stroke must precede changes")
        if self.stroke.objects_before is None:
            self.stroke.objects_before = self.document._object_snapshot()

    def end_stroke(self):
        if self.stroke is None:
            raise RuntimeError("no stroke is active")
        entry, self.stroke = self.stroke, None
        self._drop(entry.redo_before)
        entry.redo_before = ()
        changes = {}
        for name, change in entry.planes.items():
            after = getattr(self.document, name)[change.rows, change.columns]
            ys, xs = np.nonzero(change.before != after)
            if not len(ys):
                continue
            r, c = slice(int(ys.min()), int(ys.max())+1), slice(int(xs.min()), int(xs.max())+1)
            changes[name] = PlaneChange(
                slice(change.rows.start+r.start, change.rows.start+r.stop),
                slice(change.columns.start+c.start, change.columns.start+c.stop),
                change.before[r, c].copy(), after[r, c].copy(),
            )
        entry.planes = changes
        object_changed = False
        if entry.objects_before is not None:
            entry.objects_after = self.document._object_snapshot()
            before, after = entry.objects_before, entry.objects_after
            if not changes and before[:4] == after[:4] and before[5:] == after[5:]:
                # A brush that cancels itself must also discard its replay
                # windows; those are not an independent semantic edit.
                self.document.pending_operations = list(before[4])
                entry.objects_after = self.document._object_snapshot()
            object_changed = entry.objects_before != entry.objects_after
        if (changes or object_changed) and self.max_entries:
            self._undo.append(entry)
            self.evicted += max(0, len(self._undo) - self.max_entries)
            self._drop(self._undo[:-self.max_entries])
            del self._undo[:-self.max_entries]
        closed = getattr(self.document, "_stroke_closed", None)
        if closed is not None:
            closed()
        self._notify()
        return bool(changes or object_changed)

    def cancel_stroke(self):
        """Restore an unfinished transaction without adding an undo entry."""
        if self.stroke is None:
            return False
        entry, self.stroke = self.stroke, None
        for name, change in entry.planes.items():
            getattr(self.document, name)[change.rows, change.columns] = change.before
        if entry.objects_before is not None:
            self.document._restore_objects(entry.objects_before)
        self._redo[:] = entry.redo_before
        closed = getattr(self.document, "_stroke_closed", None)
        if closed is not None:
            closed(cancelled=True)
        else:
            self.document._notify()
        self._notify()
        return True

    def _restore(self, source, destination, which):
        if self.stroke is not None:
            raise RuntimeError("finish the stroke before undo/redo")
        if not source:
            return False
        entry = source.pop()
        self._restores += 1
        self._drop(self.last_restored)
        self.last_restored = (entry, which, self._restores)
        state = getattr(entry, f"objects_{which}")
        notified = self._restored_change(entry, state)
        for name, change in entry.planes.items():
            plane = getattr(self.document, name)
            if not plane.flags.writeable:
                # The light plane is read-only kernel output after a save;
                # restoring a bake entry writes into a copy of it.
                plane = plane.copy()
                setattr(self.document, name, plane)
            plane[change.rows, change.columns] = getattr(change, which)
        if state is not None:
            self.document._restore_objects(state)
        destination.append(entry)
        self.document._notify(notified)
        self._notify()
        return True

    def _restored_change(self, entry, state):
        """What restoring ``entry`` to ``state`` changes (a Change), read
        before it is restored; None (a full resync) for a document without
        snapshots."""
        snapshot = getattr(self.document, "_object_snapshot", None)
        between = getattr(self.document, "_snapshot_change", None)
        if state is not None and (snapshot is None or between is None):
            return None
        change = NOTHING if state is None else between(snapshot(), state)
        if entry.planes and not change.full:
            window = None
            for plane in entry.planes.values():
                current = (plane.rows, plane.columns)
                window = current if window is None else union_window(window, current)
            change = change.merge(Change(planes=frozenset(entry.planes), window=window))
        return change

    def undo(self):
        return self._restore(self._undo, self._redo, "before")

    def redo(self):
        return self._restore(self._redo, self._undo, "after")
