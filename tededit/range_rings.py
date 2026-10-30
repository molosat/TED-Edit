"""Object range rings (Phase 8 X8, M8 Decision 4), Qt-free: which placed
objects get a View > Show Object Ranges ring, and its radius.

The order is the editor's (its object list holds the map's objects last
first, OBSERVED trace_c_ranges2); the 2D map and the Direct3D 9 view share it."""

from __future__ import annotations


def rings(objects, radii, *, hidden=frozenset(), ids=None) -> tuple:
    """((x, y, z), radius) per ring: objects in reverse order, less the
    hidden ones (P8-D11), those outside ``ids`` when given ("Selection
    only"), and types without a positive radius (``radii``: type CRC ->
    world units; a missing type has no known range and gets no ring)."""
    out = []
    for obj in reversed(objects or ()):
        if obj.objectid in hidden or (ids is not None and obj.objectid not in ids):
            continue
        radius = radii.get(int(obj.type_crc)) if obj.type_crc is not None else None
        if radius is not None and radius > 0:
            out.append((tuple(obj.position), float(radius)))
    return tuple(out)
