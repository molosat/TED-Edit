"""Why is this cell blocked (Phase 8 X2): the objects and shields that block
a vertex, for the cursor readout. Qt-free.

A ``BlockerIndex`` holds each object's position and a reach: the largest
corner distance of its type's obstacle footprint and runtime occupancy
rectangles (plus a cell), and its raised base shield's radius (plus two
cells). A query tests only the objects whose reach covers the vertex, with
the document's own cell sets: ``object_cells`` (occupied), the 2D obstacle
footprint from ``footprint_state`` (``placement_tools.footprint_cells``) and
``placement_tools.shield_ring_cells``. A read-only query: it never calls
the edits' refusing ``known_footprint``.

Types whose footprint, occupancy or shield the document cannot answer yet
(no game data, or still resolving on a worker) have no reach and name
nothing; the index never resolves one itself. A type whose footprint failed
to resolve (placement_tools.Unresolved) is neither clear nor blocked: within
UNKNOWN_REACH of it (or its other reach) the readout names it as unknown,
and its readable occupancy and shield still answer."""

import math
from dataclasses import dataclass

import numpy as np

CELL = 20.0
MAX_LISTED = 3
# How near an object whose footprint failed to resolve the readout calls a
# vertex unknown: its extent is unknown, so a few cells around it.
UNKNOWN_REACH = 5 * CELL


@dataclass(frozen=True)
class Blocker:
    kind: str           # "occupied", "footprint", "shield" or "unknown" (the footprint failed to resolve)
    objectid: int
    type_crc: int


def _corner_reach(dims):
    if not dims:
        return 0.0
    w, h, xo, yo = (float(v) for v in dims[:4])
    if not all(math.isfinite(v) for v in (w, h, xo, yo)):
        return 0.0
    return max(math.hypot(x, y) for x in (xo, xo + w) for y in (yo, yo + h))


def _type_reach(document, type_crc):
    from .placement_tools import is_unresolved
    reach = 0.0
    # A readout, not an edit: a failed footprint names nothing (as one still
    # resolving), the way the analysis layers draw nothing for it.
    footprint = document.footprint_state(type_crc)
    if is_unresolved(footprint):
        reach = UNKNOWN_REACH
    elif footprint:
        reach = max(reach, _corner_reach(footprint) + CELL)
    occupancy = document.occupancy(type_crc)
    if occupancy:
        reach = max(reach, _corner_reach(occupancy[0]) + CELL)
    shield = document.shield_occupation(type_crc)
    if shield:
        reach = max(reach, float(shield[0]) + 2 * CELL)
    return reach


class BlockerIndex:
    """The objects that can block a vertex, as arrays."""

    def __init__(self, document):
        objects = tuple(document.objects)
        reaches = {}
        keep = []
        for obj in objects:
            crc = obj.type_crc
            if crc is None:
                continue
            if crc not in reaches:
                reaches[crc] = _type_reach(document, crc)
            if reaches[crc] > 0:
                keep.append((obj, reaches[crc]))
        self.objects = tuple(obj for obj, _ in keep)
        self.x = np.array([obj.position[0] for obj in self.objects], np.float64)
        self.y = np.array([obj.position[1] for obj in self.objects], np.float64)
        self.reach = np.array([reach for _, reach in keep], np.float64)

    @property
    def count(self):
        return len(self.objects)


def index_for(document, generation):
    """The document's index, rebuilt for a new objects tuple or generation."""
    key = (id(document.objects), generation)
    held = getattr(document, "_blocker_index", None)
    if held is None or held[0] != key or held[1] is not document.objects:
        held = (key, document.objects, BlockerIndex(document))
        document._blocker_index = held
    return held[2]


def current(document, generation):
    """The document's index when it is built for its objects and ``generation``,
    else None (``index_for`` builds it)."""
    held = getattr(document, "_blocker_index", None)
    if held is None or held[0] != (id(document.objects), generation) or held[1] is not document.objects:
        return None
    return held[2]


def blockers_at(document, index, ix, iy):
    """The blockers of vertex (ix, iy), by object id; an object's occupied
    cell wins over its footprint."""
    if not index.count:
        return ()
    px, py = ix * CELL, iy * CELL
    near = np.nonzero(np.hypot(index.x - px, index.y - py) <= index.reach)[0]
    if not len(near):
        return ()
    from .placement_tools import footprint_cells, is_unresolved, shield_ring_cells
    cell = (int(ix), int(iy))
    found = []
    for i in sorted(near, key=lambda k: index.objects[k].objectid):
        obj = index.objects[i]
        state = document.footprint_state(obj.type_crc)
        if cell in document.object_cells(obj.objectid):
            found.append(Blocker("occupied", obj.objectid, obj.type_crc))
        elif is_unresolved(state):
            if math.hypot(obj.position[0] - px, obj.position[1] - py) <= UNKNOWN_REACH:
                found.append(Blocker("unknown", obj.objectid, obj.type_crc))
        elif state and cell in footprint_cells(*obj.position[:2], obj.rotation[2], *state):
            found.append(Blocker("footprint", obj.objectid, obj.type_crc))
        shield = document.shield_occupation(obj.type_crc)
        if shield and cell in shield_ring_cells(obj.position[0], obj.position[1], shield[0]):
            found.append(Blocker("shield", obj.objectid, obj.type_crc))
    return tuple(found)


def describe(found, names):
    """The readout's suffix: '' or ' | blocked by A #1, B #2 (footprint),
    shield of C #3 +n more', then '; footprint unknown: D #4' for objects
    whose footprint failed to resolve (neither clear nor blocked)."""
    if not found:
        return ""

    def name(blocker):
        return names.get(blocker.type_crc) or f"0x{blocker.type_crc:08X}"

    def listed(blockers, label):
        more = f" +{len(blockers) - MAX_LISTED} more" if len(blockers) > MAX_LISTED else ""
        return ", ".join(label(b) for b in blockers[:MAX_LISTED]) + more

    def label(blocker):
        if blocker.kind == "shield":
            return f"shield of {name(blocker)} #{blocker.objectid}"
        if blocker.kind == "footprint":
            return f"{name(blocker)} #{blocker.objectid} (footprint)"
        return f"{name(blocker)} #{blocker.objectid}"
    known = [b for b in found if b.kind != "unknown"]
    unknown = [b for b in found if b.kind == "unknown"]
    parts = []
    if known:
        parts.append("blocked by " + listed(known, label))
    if unknown:
        parts.append("footprint unknown: " + listed(unknown, lambda b: f"{name(b)} #{b.objectid}"))
    return " | " + "; ".join(parts)
