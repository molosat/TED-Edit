"""Terrain windows and field/object preview snapshots for commit-level undo."""

from dataclasses import dataclass, field

import numpy as np

from .changes import NOTHING, Change, union_window

# Dropped entries History holds for release_dropped; past this many batches
# the oldest is freed at once.
DROPPED_HELD = 16
# A script run's one verdict (document._ScriptRun.outcome, Rulings R31 and
# R32): the document differs from the run's start, or only an edit written
# and then written back; _close takes it and never compares again.
CHANGED, REVERTED = "changed", "reverted"

# The history's own attribute writes and deletions. During a script run
# the public ``History.__setattr__`` and ``__delattr__`` refuse every one
# (Ruling R26); the history's code, and script_run's record restore, write
# through these private paths, which cost no more than a plain assignment.
# They are the only object-level writers TED-Edit holds outside frozen
# dataclasses (tests/test_sealed_bypasses.py); a History is no kernel tree.
_set = object.__setattr__
_unset = object.__delattr__


def _refuse_in_run(history):
    """A WriteRefusal while the history's document is in a script run
    (Ruling R26): a script cannot change the history's settings or stroke
    through an attribute."""
    if getattr(vars(history).get("_document"), "_run", None) is not None:
        from .document import SCRIPT_REFUSAL
        from .kernel import WriteRefusal
        raise WriteRefusal("script", SCRIPT_REFUSAL)


def _bound(part, size):
    """``part`` as a concrete window of an axis ``size`` long, or None when
    it is not a slice with step None or 1 whose bounds (None, or ints,
    numpy's included) lie inside the axis and hold at least one value
    (Ruling R30). Only the bounds' types are inspected, by identity: a
    bound is read (compared, converted) only when its type is int or one of
    numpy's own integer types (_NUMPY_INTS), whose methods are numpy's, so
    no method a script defined runs here; any other bound is refused
    unread. A plain slice of ints is returned as it is."""
    if type(part) is not slice:
        return None
    start, stop, step = part.start, part.stop, part.step
    if type(start) is int and type(stop) is int and step is None:
        return part if 0 <= start < stop <= size else None
    if step is not None and not (_is_int(step) and step == 1):
        return None
    start = 0 if start is None else start
    stop = size if stop is None else stop
    if not (_is_int(start) and _is_int(stop)):
        return None
    start, stop = int(start), int(stop)
    return slice(start, stop) if 0 <= start < stop <= size else None


# numpy's own integer scalar types, by identity: a subclass a script defines
# (whatever its __module__ says) is not one of them.
_NUMPY_INTS = frozenset(kind for kind in vars(np).values()
                        if isinstance(kind, type) and issubclass(kind, np.integer) and kind.__module__ == "numpy"
                        and not issubclass(kind, np.timedelta64))


def _is_int(value):
    """Whether ``value``'s type is int or one of _NUMPY_INTS (its type only)."""
    return type(value) is int or type(value) in _NUMPY_INTS


def _refuse_window(run):
    """A bad capture window (Ruling R30): a WriteRefusal during a script run,
    a ValueError on the editor's path."""
    from .document import WINDOW_REFUSAL
    if run is not None:
        from .kernel import WriteRefusal
        raise WriteRefusal("script", WINDOW_REFUSAL)
    raise ValueError(WINDOW_REFUSAL)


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

    # Notifications held while a script run holds the document (Ruling R23):
    # the depth, and whether one came meanwhile. Only script_run holds and
    # releases (_hold_notifications, _release_notifications), so no callback
    # a script registered runs inside the run; one goes out after it.
    _notify_held = 0
    _notify_pending = False

    def __setattr__(self, name, value):
        _refuse_in_run(self)
        _set(self, name, value)

    def __delattr__(self, name):
        _refuse_in_run(self)
        _unset(self, name)

    def __init__(self, document, max_entries: int = 200):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 0:
            raise ValueError("max_entries must be a nonnegative integer")
        # Private, with a read-only ``document``: the run guard (Ruling R22)
        # reads this document's run flag, so a script cannot point it away.
        _set(self, "_document", document)
        self.max_entries = max_entries
        self._undo: list[Stroke] = []
        self._redo: list[Stroke] = []
        self.stroke: Stroke | None = None
        # Entries trimmed off the bottom of the undo stack at the cap, ever
        # (Phase 8 X8: an initial-state checkpoint leaves at the first).
        self.evicted = 0
        self.callbacks = []
        # (entry, "before" | "after", serial) of the latest undo or redo
        # (``last_restored``, a property: an entry on the stacks is not a
        # public attribute a script run could reach, Ruling R26).
        self._last_restored = None
        self._restores = 0
        # Entries that left the stacks, freed by release_dropped (the window
        # calls it when edits go quiet) rather than inside the commit or undo
        # that dropped them: a length-changing pair's check pins its
        # copy-on-write tree (verify.PreviewCheck), and freeing one took 5 ms
        # of the next undo on the real map.
        self._dropped = []

    @property
    def document(self):
        """The document this history serves (read-only)."""
        return self._document

    @property
    def last_restored(self):
        """(entry, "before" | "after", serial) of the latest undo or redo, or
        None. Refused during a script run (the entry is on a stack)."""
        return self._last_restored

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
        dropped = self._dropped
        _set(self, "_dropped", [])
        count = len(dropped)
        dropped.clear()
        return count

    def _notify(self):
        if self._notify_held:
            _set(self, "_notify_pending", True)
            return
        for callback in tuple(self.callbacks):
            callback(self._document)

    def _hold_notifications(self):
        """Hold the callbacks until the matching release (script_run's,
        Ruling R23); returns the depth found, for the release."""
        depth = self._notify_held
        _set(self, "_notify_held", depth + 1)
        return depth

    def _release_notifications(self, depth):
        """Back to ``depth`` (a hold a second watchdog shot cut short
        included); at depth 0, one notification if any came meanwhile."""
        _set(self, "_notify_held", depth)
        if not depth and self._notify_pending:
            _set(self, "_notify_pending", False)
            self._notify()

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

    def relabel_newest(self, label: str, *, previous_entries: int) -> None:
        """Require exactly one new entry, including entries evicted at the cap."""
        from .kernel import WriteRefusal
        added_entries: int = self.evicted + len(self._undo) - previous_entries
        has_new_entry: bool = bool(self._undo) and added_entries == 1
        if self.stroke is not None or not has_new_entry:
            raise WriteRefusal("agent-history", "An own tool must add exactly one undo entry")
        if self._undo[-1].label == label:
            return
        self._undo[-1].label = label
        self._notify()

    def begin_stroke(self, label: str):
        if self.stroke is not None:
            raise RuntimeError("a stroke is already active")
        stroke = Stroke(label, redo_before=tuple(self._redo))
        _set(self, "stroke", stroke)
        self._redo.clear()
        return stroke

    def _run_record(self):
        """The private transaction record of the script run that holds this
        history (document._ScriptRun, Ruling R26), else None: during a run,
        captures go there and the rollback reads only it, never the public
        stroke's contents."""
        run = getattr(self._document, "_run", None)
        return run if run is not None and run.history is self else None

    def _provenance(self):
        """During a script run, outside a document-owned operation (which
        checked on entry), the document's provenance check comes before any
        snapshot (Ruling R18); returns where a plane snapshot reads from."""
        document = self._document
        run = getattr(document, "_run", None)
        if run is None:
            return None
        if not run.depth:
            document._require_provenance()
        return document._plane_source

    def capture(self, name, rows, columns):
        """Extend the before window, retaining pre-drag values in the overlap.
        During a script run the window goes into the run's private record
        (Ruling R26), read from the owned copy (R18), and only a plane the
        run owns is taken: any other name is refused first (Ruling R28).
        The window is normalised and checked here, the one entry, before
        anything is read or stored (Ruling R30): ``rows`` and ``columns``
        are slices with step 1 inside the plane (``_bound``), stored as
        plain start/stop ints; anything else is refused."""
        if self.stroke is None:
            raise RuntimeError("begin_stroke must precede changes")
        document = self._document
        run = getattr(document, "_run", None)
        plane = getattr(document, name) if run is None else document._run_plane(name)
        shape = plane.shape
        rows, columns = _bound(rows, shape[0]), _bound(columns, shape[1])
        if rows is None or columns is None:
            _refuse_window(run)
        if run is None:
            windows = self.stroke.planes
        else:
            self._provenance()
            windows = run.windows
        old = windows.get(name)
        if old is None:
            windows[name] = PlaneChange(rows, columns, plane[rows, columns].copy())
            return
        r = slice(min(rows.start, old.rows.start), max(rows.stop, old.rows.stop))
        c = slice(min(columns.start, old.columns.start), max(columns.stop, old.columns.stop))
        before = plane[r, c].copy()
        before[old.rows.start-r.start:old.rows.stop-r.start,
               old.columns.start-c.start:old.columns.stop-c.start] = old.before
        windows[name] = PlaneChange(r, c, before)

    def capture_objects(self):
        if self.stroke is None:
            raise RuntimeError("begin_stroke must precede changes")
        if getattr(self._document, "_run", None) is not None:
            self._provenance()
            record = self._document._run      # the private record (R26)
            if record.objects_before is None:
                record.objects_before = self._document._object_snapshot()
            return
        if self.stroke.objects_before is None:
            self.stroke.objects_before = self._document._object_snapshot()

    def end_stroke(self):
        if self.stroke is None:
            raise RuntimeError("no stroke is active")
        entry = self.stroke
        _set(self, "stroke", None)
        return self._close(entry, self.max_entries, self.evicted)

    def _close(self, entry, max_entries, evicted, verdict=None):
        """Commit ``entry`` (not the open stroke, which the caller has
        closed): keep what changed, push it under the cap ``max_entries``
        with ``evicted`` as the eviction count so far, and notify. script_run
        commits its private record through here with the settings it
        captured at the start (Ruling R26); end_stroke with the live ones.

        ``verdict`` (script_run's, CHANGED or REVERTED; Ruling R32) decides
        whether the entry changed anything: no snapshot is compared here
        then, so the commit and the run's summary read one answer. Without
        one (the editor's strokes) the close compares as it always has."""
        self._drop(entry.redo_before)
        entry.redo_before = ()
        changes = {}
        for name, change in entry.planes.items():
            after = getattr(self._document, name)[change.rows, change.columns]
            ys, xs = np.nonzero(change.before != after)
            if not len(ys):
                continue
            r, c = slice(int(ys.min()), int(ys.max())+1), slice(int(xs.min()), int(xs.max())+1)
            changes[name] = PlaneChange(
                slice(change.rows.start+r.start, change.rows.start+r.stop),
                slice(change.columns.start+c.start, change.columns.start+c.stop),
                change.before[r, c].copy(), after[r, c].copy(),
            )
        height_delta_cancelled: bool = "heights" in entry.planes and "heights" not in changes
        if verdict is None and height_delta_cancelled:
            self._document._restore_unchanged_height_range(entry.objects_before)
        entry.planes = changes
        if verdict is not None:
            changed = verdict == CHANGED
            if entry.objects_before is not None:
                if not changed:
                    # Written back: the content is the run's
                    # start, so the whole snapshot goes back, the operation
                    # logs included, for every kind alike.
                    self._document._restore_objects(entry.objects_before)
                entry.objects_after = self._document._object_snapshot()
            return self._push(entry, changed, max_entries, evicted)
        object_changed = False
        if entry.objects_before is not None:
            entry.objects_after = self._document._object_snapshot()
            before, after = entry.objects_before, entry.objects_after
            if not changes and before[:4] == after[:4] and before[5:] == after[5:]:
                # A brush that cancels itself must also discard its replay
                # windows; those are not an independent semantic edit.
                self._document.pending_operations = list(before[4])
                entry.objects_after = self._document._object_snapshot()
            object_changed = entry.objects_before != entry.objects_after
        return self._push(entry, bool(changes or object_changed), max_entries, evicted)

    def _push(self, entry, changed, max_entries, evicted):
        """The close's end: ``entry`` pushed under the cap when it
        ``changed``, the eviction count set, and the document and the
        callbacks told; returns ``changed``."""
        if changed and max_entries:
            self._undo.append(entry)
            evicted += max(0, len(self._undo) - max_entries)
            self._drop(self._undo[:-max_entries])
            del self._undo[:-max_entries]
        _set(self, "evicted", evicted)
        closed = getattr(self._document, "_stroke_closed", None)
        if closed is not None:
            closed()
        self._notify()
        return changed

    def cancel_stroke(self):
        """Restore an unfinished transaction without adding an undo entry.
        During a script run (where only script_run could issue it) the
        transaction is the run's private record (Ruling R26)."""
        record = self._run_record()
        if record is not None:
            entry = record.entry()
        elif self.stroke is None:
            return False
        else:
            entry = self.stroke
        _set(self, "stroke", None)
        if getattr(self._document, "_run", None) is None:
            for name, change in entry.planes.items():
                getattr(self._document, name)[change.rows, change.columns] = change.before
        else:
            # During a script run the restore goes through the owned record,
            # never into a read-only or broken live plane (R18, R20).
            self._document._restore_windows(entry.planes)
        if entry.objects_before is not None:
            self._document._restore_objects(entry.objects_before)
        self._redo[:] = entry.redo_before
        closed = getattr(self._document, "_stroke_closed", None)
        if closed is not None:
            closed(cancelled=True)
        else:
            self._document._notify()
        self._notify()
        return True

    def abandon_stroke(self):
        """Restore an unfinished transaction as ``cancel_stroke`` does (the
        captured windows, the object snapshot and the redo stack), telling
        the document only what the restore changed rather than a full
        resync; a stroke that captured nothing changes nothing. During a
        script run the transaction is the run's private record, whatever
        the public stroke holds (Ruling R26)."""
        record = self._run_record()
        if record is not None:
            entry = record.entry()
        elif self.stroke is None:
            return False
        else:
            entry = self.stroke
        _set(self, "stroke", None)
        return self._roll_back(entry)

    def _roll_back(self, entry):
        """Restore ``entry``'s before state (not the open stroke, which the
        caller has closed): the windows, the object snapshot and the redo
        stack, then notify. script_run's empty run rolls its private record
        back through here after the run (Ruling R26)."""
        change = self._restored_change(entry, entry.objects_before)
        restore = getattr(self._document, "_restore_windows", None)
        if restore is None:
            for name, plane in entry.planes.items():
                getattr(self._document, name)[plane.rows, plane.columns] = plane.before
        else:
            # During a script run the document restores from its owned
            # record and names what that changed beyond the windows (R18).
            extra = restore(entry.planes)
            if extra is not None and change is not None:
                change = change.merge(extra)
        if entry.objects_before is not None:
            self._document._restore_objects(entry.objects_before)
        self._redo[:] = entry.redo_before
        closed = getattr(self._document, "_stroke_closed", None)
        if closed is not None:
            closed(cancelled=True, change=change)
        elif change is None or change.content:
            self._document._notify(change)
        self._notify()
        return True

    def _restore(self, source, destination, which):
        if self.stroke is not None:
            raise RuntimeError("finish the stroke before undo/redo")
        if not source:
            return False
        entry = source.pop()
        _set(self, "_restores", self._restores + 1)
        self._drop(self._last_restored)
        _set(self, "_last_restored", (entry, which, self._restores))
        state = getattr(entry, f"objects_{which}")
        notified = self._restored_change(entry, state)
        for name, change in entry.planes.items():
            plane = getattr(self._document, name)
            if not plane.flags.writeable:
                # The light plane is an immutable buffer (Ruling R29);
                # restoring a bake entry writes into a copy of it, which is
                # installed immutable in turn.
                plane = plane.copy()
                plane[change.rows, change.columns] = getattr(change, which)
                self._document._own(**{name: np.frombuffer(plane.tobytes(), dtype=plane.dtype)
                                       .reshape(plane.shape)})
                continue
            plane[change.rows, change.columns] = getattr(change, which)
        if state is not None:
            self._document._restore_objects(state)
        destination.append(entry)
        self._document._notify(notified)
        self._notify()
        return True

    def _restored_change(self, entry, state):
        """What restoring ``entry`` to ``state`` changes (a Change), read
        before it is restored; None (a full resync) for a document without
        snapshots."""
        snapshot = getattr(self._document, "_object_snapshot", None)
        between = getattr(self._document, "_snapshot_change", None)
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
