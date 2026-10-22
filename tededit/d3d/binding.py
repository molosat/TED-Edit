"""Shadows of the device state tedrender keeps between calls.

The DLL keeps every effect's parameter values (ID3DXEffect state, which
survives a device reset), its preset and stored-transform tables and the
fixed-function inputs until they are set again, so an upload of a value the
device already holds changes nothing. Renderer consults these shadows and
skips such uploads; the scenes bind every frame as before.

What invalidates a shadowed value (Renderer calls the forget methods):
- an effect id is released or (re)loaded: its entries go;
- a texture id is released: the DLL unbinds it from every effect parameter;
- a parameter block is recorded or set_values runs: those keys of that
  effect are set by the recording (and set again by every draw that applies
  the block), so they are forgotten rather than tracked;
- while a block is being recorded nothing is skipped, or the block would
  miss the value.

Invariant the scenes keep (nothing enforces it): a parameter key of an
effect is either bound directly or recorded in that effect's parameter
blocks, never both. A key set directly every frame and also applied by a
block would read as unchanged after the block's draw and be skipped wrongly.

FRAME_CACHE switches the scenes' input-keyed caches (the water's target
passes, the sky's per-item worlds and constants) off for the equivalence
tests, which compare the device state the draws see with and without them.
"""

import numpy as np

FRAME_CACHE = True


def float_token(value, shape=None, ndim=None):
    """("f", bytes) when ``value`` is a contiguous float32 array of ``shape``
    (or of ``ndim`` dimensions), ("d", bytes) for a float64 one, else None.
    A value equal to one the device holds (or to the input that produced
    it) is finite, so the full conversion can be skipped."""
    if type(value) is np.ndarray and value.flags.c_contiguous and (
            value.shape == shape if shape is not None else value.ndim == ndim):
        if value.dtype == np.float32:
            return "f", value.tobytes()
        if value.dtype == np.float64:
            return "d", value.tobytes()
    return None


class ParameterShadow:
    """The values last set on each effect's parameters: (effect, key) ->
    bytes (float32) or int (a texture id), and, for a value set from a
    float64 array, that array's bytes (the form the scenes pass each frame)."""

    __slots__ = ("_values", "_inputs")

    def __init__(self):
        self._values = {}
        self._inputs = {}

    def holds(self, effect, key, token):
        return self._values.get((effect, key)) == token

    def holds_input(self, effect, key, token):
        return self._inputs.get((effect, key)) == token

    def set(self, effect, key, token, source=None):
        self._values[effect, key] = token
        if source is None:
            self._inputs.pop((effect, key), None)
        else:
            self._inputs[effect, key] = source

    def forget_effect(self, effect):
        for values in (self._values, self._inputs):
            for entry in [entry for entry in values if entry[0] == effect]:
                del values[entry]

    def forget_keys(self, effect, keys):
        for values in (self._values, self._inputs):
            for key in keys:
                values.pop((effect, key), None)

    def forget_texture(self, texture):
        values = self._values
        for entry in [entry for entry, value in values.items() if value == texture and type(value) is int]:
            del values[entry]

    def clear(self):
        self._values.clear()
        self._inputs.clear()


class TableShadow:
    """The device tables: presets, stored transforms and the fixed-function
    inputs, by id -> token. Nothing but a new value replaces an entry."""

    __slots__ = ("_values",)

    def __init__(self):
        self._values = {}

    def holds(self, table, index, token):
        return self._values.get((table, index)) == token

    def set(self, table, index, token):
        self._values[table, index] = token

    def clear(self):
        self._values.clear()


class DrawListCache:
    """The packed draw arrays of the last few draw lists, found by list
    equality (a frame's list mostly holds the very tuples of the last one, and
    identical objects compare at once). Lists that are not plain tuples
    (arrays, rows) are packed without caching."""

    __slots__ = ("_entries", "size")

    def __init__(self, size=12):
        self._entries = []
        self.size = int(size)

    def packed(self, draw_list, pack):
        if type(draw_list) is not list:
            return pack(draw_list)
        entries = self._entries
        n = len(draw_list)
        try:
            for i, (keys, packed) in enumerate(entries):
                if len(keys) == n and keys == draw_list:
                    if i:
                        entries.insert(0, entries.pop(i))
                    return packed
        except (ValueError, TypeError):
            return pack(draw_list)
        packed = pack(draw_list)
        entries.insert(0, (list(draw_list), packed))
        del entries[self.size:]
        return packed

    def clear(self):
        self._entries.clear()
