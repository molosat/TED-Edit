"""Erosion's thermal and hydraulic passes (Phase 8 X10, M10 Decision 1), Qt-free.

Both passes work on a float64 world-height plane (``heights * height_scale``)
with a bool ``editable`` plane and return a new world plane. The map edge is
closed: nothing flows off the map. A vertex that is not editable keeps its
height exactly. Each iteration updates every vertex at once with whole-array
numpy (one padded slice per neighbour direction), so numpy releases the GIL
during the work, and calls ``progress.step()`` first.

Sums over the neighbour directions add opposite directions in pairs and then
the pairs, so a mirrored map gives the mirrored result bit for bit."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np

from .progress import Cancelled, Progress

THERMAL = "Thermal"
HYDRAULIC = "Hydraulic"
KINDS = (THERMAL, HYDRAULIC)
CELL = 20.0                     # the vertex spacing, world units
EVAPORATION = 0.5               # the share of water that evaporates each hydraulic iteration
INT16_MIN, INT16_MAX = -32768, 32767


@dataclass(frozen=True)
class ErosionParams:
    kind: str
    iterations: int
    talus: float                # degrees (Thermal)
    rain: float                 # world units of water per vertex per iteration (Hydraulic)
    solubility: float           # 0-1, also the sediment capacity constant (Hydraulic)
    update_passability: bool


DEFAULTS = ErosionParams(THERMAL, 50, 35.0, 1.0, 0.1, False)
DEFAULT_ITERATIONS = {THERMAL: 50, HYDRAULIC: 100}

# Inclusive ranges; iterations depend on the kind.
RANGES = {
    "iterations": {THERMAL: (1, 1000), HYDRAULIC: (1, 2000)},
    "talus": (0.0, 89.0),
    "rain": (0.0, 100.0),
    "solubility": (0.0, 1.0),
}
_MESSAGES = {
    "iterations": "Iterations must be between {lo} and {hi}",
    "talus": "Talus angle must be between {lo:g} and {hi:g} degrees",
    "rain": "Rain must be between {lo:g} and {hi:g} world units per iteration",
    "solubility": "Solubility must be between {lo:g} and {hi:g}",
}


def default_for(kind: str) -> ErosionParams:
    """DEFAULTS for ``kind``, with that kind's default iterations."""
    return replace(DEFAULTS, kind=kind, iterations=DEFAULT_ITERATIONS[kind])


def _number(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def refusal(params: ErosionParams) -> str:
    """Why ``params`` cannot run ("" when every field is valid and finite)."""
    if params.kind not in KINDS:
        return "Kind must be Thermal or Hydraulic"
    lo, hi = RANGES["iterations"][params.kind]
    iterations = params.iterations
    if not (isinstance(iterations, Integral) and not isinstance(iterations, bool) and lo <= iterations <= hi):
        return _MESSAGES["iterations"].format(lo=lo, hi=hi)
    for name in ("talus", "rain", "solubility"):
        lo, hi = RANGES[name]
        value = getattr(params, name)
        if not (_number(value) and math.isfinite(value) and lo <= value <= hi):
            return _MESSAGES[name].format(lo=lo, hi=hi)
    if not isinstance(params.update_passability, bool):
        return "Update passability must be on or off"
    return ""


# Neighbour directions (dy, dx), opposite directions adjacent: the sums below
# add each opposite pair first, then the pairs.
AXES = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAGONALS = ((-1, -1), (1, 1), (-1, 1), (1, -1))


def _sum(values):
    """The sum of 4 or 8 per-direction planes, pairs first (mirror-exact)."""
    four = (values[0] + values[1]) + (values[2] + values[3])
    if len(values) == 4:
        return four
    return four + ((values[4] + values[5]) + (values[6] + values[7]))


def _padded(plane, fill):
    return np.pad(plane, 1, mode="constant", constant_values=fill)


def _at(padded, dy, dx, shape):
    """The plane of each vertex's neighbour at (dy, dx), from a plane padded by 1."""
    n, m = shape
    return padded[1 + dy:1 + dy + n, 1 + dx:1 + dx + m]


def _received(sent, directions, shape):
    """What each vertex receives: ``sent[k]`` moves one vertex along direction k."""
    return _sum([_at(_padded(s, 0.0), -dy, -dx, shape) for s, (dy, dx) in zip(sent, directions)])


def _check(world, editable):
    world = np.array(world, dtype=np.float64)           # a copy: the input is never modified
    editable = np.asarray(editable, dtype=bool)
    if world.ndim != 2 or editable.shape != world.shape:
        raise ValueError("The world and editable planes must be 2D with the same shape")
    return world, editable


def thermal(world, editable, talus: float, iterations: int, progress: Progress) -> np.ndarray:
    """Thermal erosion: material above the talus angle slides to lower
    neighbours (8-neighbourhood). Each vertex sends ``0.5 * top * excess_k /
    total`` to neighbour k, so the total world height is conserved."""
    h, editable = _check(world, editable)
    original = h.copy()
    shape = h.shape
    directions = AXES + DIAGONALS
    limits = [CELL * math.hypot(dy, dx) * math.tan(math.radians(talus)) for dy, dx in directions]
    padded_editable = _padded(editable, False)
    pairs = [(editable & _at(padded_editable, dy, dx, shape)).astype(np.float64) for dy, dx in directions]
    for _ in range(iterations):
        progress.step()
        padded = _padded(h, 0.0)
        excess = []
        for pair, (dy, dx), limit in zip(pairs, directions, limits):
            e = np.subtract(h, _at(padded, dy, dx, shape))
            e -= limit
            np.maximum(e, 0.0, out=e)
            e *= pair                   # 0 unless the vertex and the neighbour are editable
            excess.append(e)
        total = _sum(excess)
        top = np.maximum.reduce(excess)
        share = np.divide(0.5 * top, total, out=np.zeros(shape), where=total > 0.0)
        sent = [e * share for e in excess]
        h = (h - _sum(sent)) + _received(sent, directions, shape)
    if progress.cancelled():
        raise Cancelled()
    return np.where(editable, h, original)


def hydraulic(world, editable, rain: float, solubility: float, iterations: int,
              progress: Progress) -> np.ndarray:
    """Hydraulic erosion, the grid model of Olsen (2004) on the 4-neighbourhood,
    with ``EVAPORATION`` and the capacity constant equal to ``solubility``.

    Each editable vertex carries ``mass`` = height + suspended sediment, which
    changes only when sediment flows; the height is ``mass - sediment``. So
    the total height plus sediment is conserved, and a pass where nothing
    flows returns its input exactly. After the last iteration all sediment on
    editable vertices is deposited (the height becomes ``mass``). Sediment
    still suspended over a vertex that is not editable when the pass ends is
    discarded, so a protected area keeps its height but acts as a sink."""
    original, editable = _check(world, editable)
    shape = original.shape
    directions = AXES
    on_map = _padded(np.ones(shape, bool), False)
    neighbours = [_at(on_map, dy, dx, shape) for dy, dx in directions]
    mass = original.copy()
    water = np.zeros(shape)
    sediment = np.zeros(shape)
    for _ in range(iterations):
        progress.step()
        water += rain
        sediment += np.where(editable, solubility * water, 0.0)             # dissolve
        height = np.where(editable, mass - sediment, original)
        level = height + water
        padded = _padded(level, 0.0)
        others = [_at(padded, dy, dx, shape) for dy, dx in directions]
        drops = [np.where(on, np.maximum(level - other, 0.0), 0.0) for on, other in zip(neighbours, others)]
        total = _sum(drops)
        lower = [drop > 0.0 for drop in drops]
        count = _sum([low.astype(np.float64) for low in lower])
        lower_sum = _sum([np.where(low, other, 0.0) for low, other in zip(lower, others)])
        mean = (level + lower_sum) / (1.0 + count)
        moved = np.minimum(water, level - mean)                            # 0 where nothing is lower
        flowing = total > 0.0
        fraction = np.divide(moved, water, out=np.zeros(shape), where=flowing & (water > 0.0))
        shares = [np.divide(drop, total, out=np.zeros(shape), where=flowing) for drop in drops]
        water_out = [moved * share for share in shares]
        sediment_out = [sediment * fraction * share for share in shares]
        water = (water - _sum(water_out)) + _received(water_out, directions, shape)
        flow = _received(sediment_out, directions, shape) - _sum(sediment_out)
        sediment = sediment + flow
        mass = np.where(editable, mass + flow, mass)
        water *= 1.0 - EVAPORATION
        capacity = solubility * water
        sediment = np.where(editable, np.minimum(sediment, capacity), sediment)    # deposit
    if progress.cancelled():
        raise Cancelled()
    return np.where(editable, mass, original)


def to_heights(world, height_scale: float) -> tuple[np.ndarray, int]:
    """``rint(world / height_scale)`` clipped to int16, and the number of
    vertices clipped (``apply_shape``'s ``clamps``)."""
    world = np.asarray(world, dtype=np.float64)
    if not np.isfinite(world).all():
        raise ValueError("The eroded heights hold a value that is not finite")
    quantised = np.rint(world / height_scale)
    clamps = int(np.count_nonzero((quantised > INT16_MAX) | (quantised < INT16_MIN)))
    return np.clip(quantised, INT16_MIN, INT16_MAX).astype(np.int16), clamps
