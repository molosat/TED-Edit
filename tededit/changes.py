"""What a map document notification changed (the design notes,
Decision 3).

``MapDocument._notify`` hands its callbacks the document, as before; while
they run, ``document.change`` is the ``Change`` being notified. Views and
docks update only the ids, plane window and families it names. A ``full``
change (a replaced document, a map transform, a cancelled stroke, or an
unspecified notification) asks every consumer for a full resync.

Ids are dirty marks, not values: a consumer reads the current document for
each id it is given, so changes may be merged and applied in any order.
"""

from dataclasses import dataclass, replace

EMPTY = frozenset()


def union_window(a, b):
    if a is None or b is None:
        return None
    (ar, ac), (br, bc) = a, b
    return (slice(min(ar.start, br.start), max(ar.stop, br.stop)),
            slice(min(ac.start, bc.start), max(ac.stop, bc.stop)))


@dataclass(frozen=True)
class Change:
    objects_added: frozenset = EMPTY
    objects_removed: frozenset = EMPTY
    objects_changed: frozenset = EMPTY
    # Plane names whose samples changed, and the (rows, columns) slices that
    # cover every one of them; window None with planes means whole planes.
    planes: frozenset = EMPTY
    window: tuple | None = None
    families: frozenset = EMPTY
    settings_changed: bool = False
    # The editor sidecar (protect regions, P8-D4) changed.
    sidecar: bool = False
    # Set at dispatch: a brush stroke or drag commit is still open. Consumers
    # may skip all but the raster window until the stroke's closing
    # notification (stroke_end), which carries the merged change.
    stroke_active: bool = False
    stroke_end: bool = False
    saving: bool = False
    full: bool = False
    # A full change after a consumer raised: consumers rebuild from the
    # document without comparing against what they last showed, which may
    # have been advanced before the failure.
    resync: bool = False

    @property
    def objects(self):
        """Every object id the change names (added, removed or changed)."""
        return self.objects_added | self.objects_removed | self.objects_changed

    @property
    def content(self):
        """Whether anything in the map changed (not just its saved state)."""
        return bool(self.full or self.objects_added or self.objects_removed or self.objects_changed
                    or self.planes or self.families or self.settings_changed or self.sidecar)

    def merge(self, other):
        """One change covering both (in either order)."""
        if other is None:
            return self
        if self.full or other.full:
            return RESYNC if self.resync or other.resync else FULL
        if self.planes and other.planes:
            window = union_window(self.window, other.window)
        else:
            window = self.window if self.planes else other.window
        added = (self.objects_added | other.objects_added)
        removed = (self.objects_removed | other.objects_removed)
        return Change(
            objects_added=added - removed,
            objects_removed=removed - added,
            # An id added by one and removed by the other may now exist as a
            # different object: the consumer re-reads it.
            objects_changed=(self.objects_changed | other.objects_changed | (added & removed)),
            planes=self.planes | other.planes, window=window,
            families=self.families | other.families,
            settings_changed=self.settings_changed or other.settings_changed,
            sidecar=self.sidecar or other.sidecar,
            stroke_active=self.stroke_active and other.stroke_active,
            # A closing change's windows were drawn stamp by stamp; one
            # merged with an undrawn plane change (held across the close) is
            # not a closing change, so the consumer draws the whole window.
            stroke_end=(self.stroke_end or other.stroke_end)
            and not (self.planes and not self.stroke_end) and not (other.planes and not other.stroke_end),
            saving=self.saving and other.saving)

    def with_flags(self, **flags):
        return replace(self, **flags)


FULL = Change(full=True)
RESYNC = Change(full=True, resync=True)
NOTHING = Change()


def plane_change(name, window):
    return Change(planes=frozenset((name,)), window=window)


def _ids(objects):
    index = {}
    for obj in objects:
        index.setdefault(obj.objectid, []).append(obj)
    return index


def object_delta(before, after):
    """(added, removed, changed) object ids between two rosters. Rosters
    share unchanged entries, so most comparisons are identity checks."""
    if before is after:
        return EMPTY, EMPTY, EMPTY
    before, after = tuple(before), tuple(after)
    if len(before) == len(after):
        changed = set()
        for old, new in zip(before, after):
            if old is new:
                continue
            if old.objectid != new.objectid:
                break               # reordered: compare by id below
            if old != new:
                changed.add(new.objectid)
        else:
            return EMPTY, EMPTY, frozenset(changed)
    # Objects added or removed: the entries before and after the edited rows
    # are the same objects. When no id of the rows between also occurs
    # there, those rows alone give the comparison by id below.
    start, stop_b, stop_a = 0, len(before), len(after)
    while start < stop_b and start < stop_a and before[start] is after[start]:
        start += 1
    while stop_b > start and stop_a > start and before[stop_b - 1] is after[stop_a - 1]:
        stop_b -= 1
        stop_a -= 1
    middle_b, middle_a = before[start:stop_b], after[start:stop_a]
    outer = {obj.objectid for obj in before[:start]}
    outer.update(obj.objectid for obj in before[stop_b:])
    if not any(obj.objectid in outer for obj in middle_b + middle_a):
        before, after = middle_b, middle_a
    old, new = _ids(before), _ids(after)
    added = frozenset(new.keys() - old.keys())
    removed = frozenset(old.keys() - new.keys())
    changed = set()
    for oid in old.keys() & new.keys():
        a, b = old[oid], new[oid]
        if len(a) != len(b) or any(x is not y and x != y for x, y in zip(a, b)):
            changed.add(oid)
    # Rows move when objects are added or removed; ids keep their rows only
    # relative to each other, which the consumers' id maps handle.
    return added, removed, frozenset(changed)


def operation_ids(before_ops, after_ops):
    """Ids named by object operations present in only one of two pending
    lists (Undo and Redo pop or push a suffix). Marker hints and starting
    objects change record bytes the roster does not show."""
    before_ops, after_ops = tuple(before_ops), tuple(after_ops)
    common = 0
    for a, b in zip(before_ops, after_ops):
        if a is not b and a != b:
            break
        common += 1
    return frozenset(op.objectid for op in (*before_ops[common:], *after_ops[common:])
                     if getattr(op, "objectid", None) is not None)
