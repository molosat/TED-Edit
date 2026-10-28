"""The lock hook every bulk object command takes its targets through
(Phase 8 P8-D11). Qt-free.

M5 gives it the sidecar's lock state (``object_layers.layer_filter``); every
bulk command, ± edit and Select by command calls ``unlocked``.
"""

from . import object_layers


def locked_ids(document) -> frozenset:
    """The ids of the locked objects of ``document`` (user and automatic
    layers); empty for no document."""
    if document is None:
        return frozenset()
    return object_layers.layer_filter(document).locked


def protected_ids(document) -> frozenset:
    """The objects no bulk route may remove (P8-D11): locked, or in a
    hidden layer (user or automatic). Empty for no document."""
    if document is None:
        return frozenset()
    found = object_layers.layer_filter(document)
    return found.locked | found.hidden


def spare_protected(document, ids) -> tuple[tuple[int, ...], int]:
    """The one protection filter of every bulk deletion (Mirror map half,
    Erase scatter, Reapply scatter, map transforms): the ids of ``ids`` a
    bulk route may remove, in order, and how many protected ids it spares."""
    ids = tuple(dict.fromkeys(ids))
    protected = protected_ids(document)
    if not protected:
        return ids, 0
    kept = tuple(oid for oid in ids if oid not in protected)
    return kept, len(ids) - len(kept)


def selectable(document, ids, *, hidden=frozenset()) -> tuple[tuple[int, ...], int]:
    """The ids of ``ids`` a script may select: those that exist, are not in
    ``hidden`` or a hidden layer, and are not locked, in order, and how many
    locked ids were dropped. This is the scripts' selection helper (P8-D11):
    every console or script ``selection`` helper (M12) must take its ids
    through it."""
    present = document.object_occurrences()
    found = object_layers.layer_filter(document)
    kept, locked = [], 0
    for oid in dict.fromkeys(ids):
        if oid not in present or oid in hidden or oid in found.hidden:
            continue
        if oid in found.locked:
            locked += 1
            continue
        kept.append(oid)
    return tuple(kept), locked


def unlocked(document, ids) -> tuple[tuple[int, ...], int]:
    """The ids of ``ids`` that are not locked, in order, and how many were
    dropped."""
    ids = tuple(ids)
    locked = locked_ids(document)
    if not locked:
        return ids, 0
    kept = tuple(oid for oid in ids if oid not in locked)
    return kept, len(ids) - len(kept)


def locked_note(count) -> str:
    """The status suffix naming the skipped locked objects."""
    if not count:
        return ""
    return f"; {count} locked object{'' if count == 1 else 's'} skipped"
