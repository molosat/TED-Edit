"""Texture slot tools (Phase 8 X2): usage counts, Replace, Swap and the
unused named slots. Qt-free; the writes go through ``MapDocument._apply_plane``,
so protect regions hold. The texture mask belongs to the brushes and fills,
not to these whole-slot commands.

Counts use ``np.bincount`` on the uint8 plane (never ``np.unique``, which the
map-open path must not call)."""

import numpy as np

REPLACE = "Replace slot"
SWAP = "Swap slots"


def usage_counts(layers):
    """Vertices per slot, 256 int64 counts."""
    return np.bincount(np.asarray(layers, dtype=np.uint8).ravel(), minlength=256).astype(np.int64)


def unused_named_slots(counts, names, maximum):
    """The slots up to ``maximum`` that have a name and no vertex, ascending."""
    return tuple(slot for slot, name in enumerate(names)
                 if slot <= maximum and name and int(counts[slot]) == 0)


def _where(region, condition):
    return condition if region is None else condition & np.asarray(region, dtype=bool)


def replaced(layers, source, target, region=None):
    """A new uint8 plane with ``source`` replaced by ``target`` (inside
    ``region``, a bool plane, when given)."""
    layers = np.asarray(layers, dtype=np.uint8)
    return np.where(_where(region, layers == source), np.uint8(target), layers).astype(np.uint8)


def swapped(layers, a, b, region=None):
    """A new uint8 plane with the cells of slots ``a`` and ``b`` exchanged."""
    layers = np.asarray(layers, dtype=np.uint8)
    out = layers.copy()
    out[_where(region, layers == a)] = b
    out[_where(region, layers == b)] = a
    return out


def _write(document, plane, label):
    whole = slice(0, document.height), slice(0, document.width)
    return document._apply_plane("layers", *whole, plane, label=label)


def replace_slot(document, source, target, *, region=None):
    """Replace one slot's cells with another as one entry; the changed count."""
    return _write(document, replaced(document.layers, source, target, region), REPLACE)


def swap_slots(document, a, b, *, region=None):
    """Trade two slots' cells as one entry (their materials stay); the changed count."""
    return _write(document, swapped(document.layers, a, b, region), SWAP)
