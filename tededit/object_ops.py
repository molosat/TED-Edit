"""The lock hook every bulk object command takes its targets through
(Phase 8 P8-D11). Qt-free.

M3 has no lock state: ``locked_ids`` returns the empty set. M5 replaces its
body with the sidecar's lock state; nothing else needs to change, because
every bulk command, ± edit and Select by command calls ``unlocked``.
"""


def locked_ids(document) -> frozenset:
    """The ids of the locked objects of ``document`` (none until M5)."""
    return frozenset()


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
