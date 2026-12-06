"""The editor's particle simulation and billboards, in numpy (no Qt, no device).

DECOMPILED in pass53 (EAW Terrain Editor.exe): alParticleGroup (a placed
system, FUN_140147730 per update) owns one alParticles instance per emitter
(FUN_140139460 / FUN_140139ec0 per update, FUN_140138a50 builds the
vertices). Summary of what this module reproduces:

- Clock: each system steps when 0.1 s or more has accumulated
  (DAT_140f09e28 = 1 and FUN_140147730's accumulator +0xcc), with the whole
  accumulated time as dt; the first update after creation is not held back.
  An emitter's clock (+0x10c) wraps to 0 past 14400 s.
- Spawning (FUN_140139ec0): the first round at clock >= initial delay, then
  rounds every interval (the burst delay, or 1/rate) while the round's
  time is within the elapsed time, each round's particles aged by how long
  ago it was due (only if younger than the lifetime); a round spawns one
  particle, or perBurst with bursts, while the pool has a free slot
  (FUN_14013b3c0), and stops after nBursts rounds (0 or 0xFFFFFFFF never).
- Pool (FUN_140139b90): ceil(rate x lifetime) slots (lifetime 1 for
  weather), the rate itself when the interval is longer than the lifetime,
  at most 5003, times the parent's pool for a child emitter.
- A particle (FUN_14013a460 / FUN_14013a8d0): lifetime from the lifetime
  group, velocity from the speed group, position from the position group
  through the system matrix (unless linked to the system), a random scale
  in [-p, p], colour offsets randint(0, rc x 100) per channel (one for all
  three with grayscale) and randint(-a x 100, 0) for alpha, a random
  rotation direction with probability 1/2, and an inward vector
  normalize(R x local) x inwardSpeed.
- Update (FUN_14013d470 / FUN_14013c120): v_base += (acceleration -
  (0, 0, gravity) + inward acceleration towards the system) x dt (skipped
  in the batch path when |gravity| < 0.01 and |acceleration|^2 <= 0.01),
  wind x 0.5 x dt for wind-affected emitters, v = v_base + inward vector +
  link strength x the system's velocity, p += v x dt; a particle dies when
  its age reaches its lifetime, spawning its death child; a living particle
  spawns its life child along the path it moved this update.
- Weather (FUN_14013cec0, FUN_14013baa0): the whole pool spawns at once with
  random ages that wrap; positions wrap in a cube of the position group's
  side around a centre weatherCubeDistance in front of the camera.
- Vertices (FUN_14013e890, FUN_140138a50, FUN_140141600, FUN_14013fb00): the
  tracks sampled from their 32-entry tables at age/life x 31, a size of
  0.5 x scale x (1 + random scale), the rotation index of 256 steps turning
  the base corners in the camera plane (or the world xy plane when world
  oriented), velocity tails stretched in the screen, atlas frame
  (index % n, index / n) of n = floor(sqrt(textureSize)), D3DCOLOR from the
  colour tracks plus the offsets, quads (two triangles 0 1 2, 2 3 0) or one
  triangle per particle, FVF 0x142.

The editor shares one global random stream (DAT_140f0b450, an LCG with
multiplier 0x41c64e6d and increment 0xbdf, 15-bit outputs) with everything
else it runs, so no capture can be reproduced particle for particle;
TED-Edit uses the same generator and output quantisation per system but
draws each field as a batch (deviation: the order of draws differs).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np

from ..particle_alo import (GROUND_BOUNCE, GROUND_DISAPPEAR, GROUND_NONE, GROUND_STICK, GROUP_BOX, GROUP_CUBE,
                            GROUP_CYLINDER, GROUP_EXACT, GROUP_SPHERE, NO_CHILD, ParticleSystem)

if TYPE_CHECKING:
    from ..particle_alo import Emitter, Group

TWO_PI = 2. * math.pi
INV_32767 = 1. / 32767.
CLOCK_WRAP = 14400.          # _DAT_140c10dc4
THROTTLE = 0.1               # DAT_140bd3adc with DAT_140f09e28 = 1
MAX_POOL = 0x138B
ROTATION_STEPS = 256
SORTED_BLENDS = frozenset((0, 2, 5, 11))   # FUN_140134480: mask 0x825
# A frozen emitter's snapshot (+0x268) draws through FUN_1401464f0, whose
# mask is 0x25: its bump particles stay in slot order (OBSERVED trace_space).
FROZEN_SORTED_BLENDS = frozenset((0, 2, 5))
BLEND_BUMP = 11
DEPTH_TEXTURE_BLENDS = frozenset((4, 5, 6, 11))
QUAD_INDICES = np.array((0, 1, 2, 2, 3, 0), dtype=np.uint32)
VERTEX = np.dtype([("position", "<f4", 3), ("colour", "<u4"), ("uv", "<f4", 2)])
WEATHER_WIND = 5.            # DAT_140bd3af4
WIND_FACTOR = .5
TAIL_AHEAD = 100.            # DAT_140bd3b08
GROUND_REACH = 1.1           # DAT_140be09a4
DET_EPSILON = 1e-4           # DAT_140bd3abc: the ray tests' parallel cutoff
CELL_TOUCH = 1e-9            # cell units: a piece on a grid line touches the cells on both sides


# --- random stream --------------------------------------------------------

class Random:
    """The editor's LCG (FUN_140172d60 / FUN_140172cf0 / inline draws):
    x = x * 0x41c64e6d + 0xbdf (mod 2^32), output (x >> 10) & 0x7fff.
    Batches are generated with a jump table, so a draw of n values costs one
    numpy expression."""

    _A = 0x41C64E6D
    _C = 0xBDF
    _BLOCK = 4096

    def __init__(self, seed: int = 0) -> None:
        self.state = int(seed) & 0xFFFFFFFF
        mul = np.empty(self._BLOCK, dtype=np.uint64)
        add = np.empty(self._BLOCK, dtype=np.uint64)
        a, c = 1, 0
        for k in range(self._BLOCK):
            a, c = (a * self._A) & 0xFFFFFFFF, (c * self._A + self._C) & 0xFFFFFFFF
            mul[k], add[k] = a, c
        self._mul, self._add = mul, add

    def raw(self, n: int) -> np.ndarray:
        n = int(n)
        out = np.empty(n, dtype=np.uint32)
        done = 0
        while done < n:
            k = min(self._BLOCK, n - done)
            x = (self._mul[:k] * np.uint64(self.state) + self._add[:k]) & np.uint64(0xFFFFFFFF)
            out[done:done + k] = ((x >> np.uint64(10)) & np.uint64(0x7FFF)).astype(np.uint32)
            self.state = int(x[-1])
            done += k
        return out

    def unit(self, n: int) -> np.ndarray:
        """r / 32767 in [0, 1] (DAT_140bdfb98)."""
        return self.raw(n) * INV_32767

    def symmetric(self, n: int, p: float) -> np.ndarray:
        """r x p x 2/32767 - p (DAT_140c10c40)."""
        return self.raw(n) * (2. * INV_32767) * p - p

    def randint_range(self, n: int, lo: int, hi: int) -> np.ndarray:
        """randint for n draws between the same bounds: the same draws, in
        the same order, as randint(np.full(n, lo), np.full(n, hi))."""
        lo, hi = min(int(lo), int(hi)), max(int(lo), int(hi))
        if not n or hi <= lo:
            return np.full(n, lo, dtype=np.int64)
        span = min(hi - lo, 0x7FFE)
        mask = (1 << (int(np.floor(np.log2(span))) + 1)) - 1
        out = np.empty(n, dtype=np.int64)
        todo = np.arange(n)
        while todo.size:
            r = self.raw(todo.size).astype(np.int64) & mask
            ok = r <= span
            out[todo[ok]] = r[ok]
            todo = todo[~ok]
        return out + lo

    def randint(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """FUN_140172cf0, element-wise over arrays of bounds: a draw masked
        to the span's power of two, redrawn until within the span."""
        lo = np.asarray(lo, dtype=np.int64)
        hi = np.asarray(hi, dtype=np.int64)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        if not np.any(hi > lo):
            return lo.copy()
        span = np.minimum(hi - lo, 0x7FFE)
        mask = np.ones_like(span)
        nz = span > 0
        mask[nz] = (1 << np.floor(np.log2(span[nz])).astype(np.int64) + 1) - 1
        out = np.zeros_like(span)
        todo = np.flatnonzero(nz)
        while todo.size:
            r = self.raw(todo.size).astype(np.int64) & mask[todo]
            ok = r <= span[todo]
            out[todo[ok]] = r[ok]
            todo = todo[~ok]
        return out + lo


# --- groups -----------------------------------------------------------------

def sample_group(group: Group, rng: Random, n: int) -> np.ndarray:
    """FUN_140132740 for n particles: (n, 3)."""
    t = group.type
    if t == GROUP_BOX:
        z, y, x = rng.unit(n), rng.unit(n), rng.unit(n)
        low, high = np.asarray(group.low), np.asarray(group.high)
        return np.stack((x, y, z), axis=1) * (high - low) + low
    if t == GROUP_CUBE:
        s = group.side
        return np.stack([rng.symmetric(n, s) for _ in range(3)], axis=1)
    if t == GROUP_SPHERE:
        r = np.full(n, group.sphere_radius) if group.sphere_edge else rng.unit(n) * group.sphere_radius
        phi = rng.raw(n) * (TWO_PI * INV_32767)
        theta = np.arccos(np.clip(2. * rng.unit(n) - 1., -1., 1.))
        s = r * np.sin(theta)
        return np.stack((-s * np.cos(phi), r * np.cos(theta), s * np.sin(phi)), axis=1)
    if t == GROUP_CYLINDER:
        r = np.full(n, group.cylinder_radius) if group.cylinder_edge else rng.unit(n) * group.cylinder_radius
        phi = rng.raw(n) * (TWO_PI * INV_32767)
        z = rng.unit(n) * group.cylinder_height
        return np.stack((-r * np.sin(phi), r * np.cos(phi), z), axis=1)
    return np.tile(np.asarray(group.value, dtype=np.float64), (n, 1))


def group_reach(group: Group) -> float:
    """FUN_140132ec0: the group's largest magnitude."""
    t = group.type
    if t == GROUP_BOX:
        m = np.maximum(np.abs(group.low), np.abs(group.high))
        return float(np.linalg.norm(m))
    if t == GROUP_CUBE:
        return math.sqrt(3.) * abs(group.side)
    if t == GROUP_SPHERE:
        return group.sphere_radius
    if t == GROUP_CYLINDER:
        return math.hypot(group.cylinder_height, group.cylinder_radius)
    return float(np.linalg.norm(group.value))


def sample_lifetimes(group: Group, rng: Random, n: int) -> np.ndarray:
    """FUN_140132d70: the exact value, or uniform in [low.x, high.x]."""
    if group.type == GROUP_EXACT:
        return np.full(n, float(group.value[0]))
    return rng.unit(n) * (group.high[0] - group.low[0]) + group.low[0]


# --- tracks ---------------------------------------------------------------

def track_points(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where age/life x 31 falls in a 32-entry table: (entry, fraction,
    below 1, from 31). The entry and fraction are those of the linear part
    (1 <= t < 31); the ends take the first or last entry as they are."""
    i = t.astype(np.int64)
    low = i < 1
    high = i >= 31
    i = np.clip(i, 0, 30)
    return i, t - i, low, high


def sample_float(table: np.ndarray, t: np.ndarray | None,
                 points: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """age/life x 31 into a 32-entry float table: entry 0 below 1, the last
    from 31, linear between. ``table`` may be (k, 32) for k tracks at once."""
    i, f, low, high = track_points(t) if points is None else points
    table = np.asarray(table)
    mid = (1. - f) * table[..., i] + f * table[..., i + 1]
    return np.where(low, table[..., :1], np.where(high, table[..., 31:], mid))


def sample_bytes(table: np.ndarray, t,
                 points: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """As sample_float for a byte (colour) table, truncated to integers."""
    i, f, low, high = track_points(t) if points is None else points
    table = np.asarray(table)
    mid = (table[..., i] * (1. - f) + table[..., i + 1].astype(np.float64) * f).astype(np.int64)
    return np.where(low, table[..., :1].astype(np.int64), np.where(high, table[..., 31:].astype(np.int64), mid))


# --- base corners --------------------------------------------------------------

def _rotated_corners() -> dict[int, np.ndarray]:
    """FUN_1401411a0: 256 rotations (2 pi / 256 apart) of the quad's corners
    (-1,-1), (-1,1), (1,1), (1,-1) and the triangle's (0,-1), (-1,1), (1,1),
    each turned as (x c - y s, y c + x s)."""
    a = np.arange(ROTATION_STEPS) * (TWO_PI / ROTATION_STEPS)
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    out = {}
    for n, base in ((4, ((-1, -1), (-1, 1), (1, 1), (1, -1))), (3, ((0, -1), (-1, 1), (1, 1)))):
        x = np.array([p[0] for p in base], dtype=np.float64)[None, :]
        y = np.array([p[1] for p in base], dtype=np.float64)[None, :]
        out[n] = np.stack((x * c - y * s, y * c + x * s), axis=2)    # (256, n, 2)
    return out


CORNERS = _rotated_corners()


# --- runtime state --------------------------------------------------------
#
# Every placement of one system definition that starts at the same time runs
# the same schedule (the clock, round times and burst counts depend only on
# the definition and the elapsed time), so TED-Edit simulates them together:
# an emitter's arrays hold every instance's pool, instance i owning the slots
# i x pool .. (i + 1) x pool - 1, each with its own LIFO free list. Only the
# draws of random values and the placements differ between instances.


def _ranks(groups: np.ndarray) -> np.ndarray:
    """The position of each entry among the earlier entries of its group."""
    groups = np.asarray(groups, dtype=np.int64)
    if not len(groups):
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(groups, kind="stable")
    ordered = groups[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    first = np.repeat(starts, np.diff(np.r_[starts, len(ordered)]))
    ranks = np.empty(len(groups), dtype=np.int64)
    ranks[order] = np.arange(len(groups)) - first
    return ranks


class EmitterState:
    """One emitter (alParticles) of every instance of a system batch."""

    def __init__(self, definition: Emitter, pool: int, instances: int = 1) -> None:
        self.d = definition
        self.n = int(pool)
        self.instances = int(instances)
        self._allocate(self.instances)
        self.clock = 0.
        self.last = -1.          # +0x120, the last round's time (-1 before the first)
        self.saved_last = -1.    # +0x1c0, a child's round time at the start of an update
        self.blocked = False     # +0x108 (a death child after its burst)
        self.spawned_weather = False
        self.frozen = False      # the freeze time reached (+0x268)
        self.cache = None        # particle_data's snapshot (its "key": the system's change count then)
        self.acceleration = np.asarray(definition.acceleration, dtype=np.float64)
        self.colour_tables = definition.colour_tables
        # The random colour spans: x 100 as a signed byte (FUN_14013a460).
        self.colour_ranges = [int(np.int8(np.int32(c * 100.) & 0xFF)) for c in definition.random_colours]
        self.vertex_cache, self.vertex_key = (), None   # ParticleSystems.batches' last batches and their key

    def _allocate(self, instances: int) -> None:
        n, total = self.n, self.n * instances
        self.pos = np.zeros((total, 3))
        self.base_velocity = np.zeros((total, 3))
        self.velocity = np.zeros((total, 3))
        self.inward = np.zeros((total, 3))
        self.age = np.full(total, -1.)
        self.life = np.ones(total)
        self.random_scale = np.zeros(total)
        self.colour_offset = np.zeros((total, 4), dtype=np.int64)
        self.angle = np.zeros(total)
        self.reverse = np.zeros(total, dtype=bool)
        self.stuck = np.zeros(total, dtype=bool)
        # FUN_140137c50: with the group's detail parameter and ParticleDetail at 1 every slot
        # is enabled (OBSERVED Q15: both 1 in the running editor, no slot disabled).
        self.enabled = np.ones(total, dtype=bool)
        # LIFO free lists (FUN_140139b90 fills slot order, FUN_1401405a0 pushes, the spawn round pops the back).
        self.free = np.tile(np.arange(n, dtype=np.int64), (instances, 1))
        self.top = np.full(instances, n, dtype=np.int64)
        self.rounds = np.zeros(instances, dtype=np.int64)   # +0x124 per instance

    def keep_instances(self, keep: np.ndarray) -> None:
        """Drop the instances not in the boolean mask ``keep``."""
        keep = np.asarray(keep, dtype=bool)
        rows = np.repeat(keep, self.n)
        for name in ("pos", "base_velocity", "velocity", "inward", "age", "life", "random_scale", "colour_offset",
                     "angle", "reverse", "stuck", "enabled"):
            setattr(self, name, getattr(self, name)[rows])
        self.free, self.top, self.rounds = self.free[keep], self.top[keep], self.rounds[keep]
        self.instances = int(keep.sum())

    @property
    def count(self) -> int:
        return int(np.count_nonzero(self.age >= 0.))

    def instance_of(self, slots: np.ndarray) -> np.ndarray:
        return np.asarray(slots, dtype=np.int64) // max(self.n, 1)

    def take(self, instances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One free slot per request (requests name their instance, in
        order): (slots, granted mask). Each instance pops its stack's back."""
        instances = np.asarray(instances, dtype=np.int64)
        if not len(instances) or not self.n:
            return np.zeros(0, dtype=np.int64), np.zeros(len(instances), dtype=bool)
        rank = _ranks(instances)
        granted = rank < self.top[instances]
        inst, rank = instances[granted], rank[granted]
        local = self.free[inst, self.top[inst] - 1 - rank]
        self.top -= np.bincount(inst, minlength=self.instances)
        return inst * self.n + local, granted

    def release(self, slots) -> None:
        """Push the slots back on their instances' stacks, in order."""
        slots = np.asarray(slots, dtype=np.int64)
        if not len(slots):
            return
        inst = slots // self.n
        rank = _ranks(inst)
        self.free[inst, self.top[inst] + rank] = slots % self.n
        self.top += np.bincount(inst, minlength=self.instances)
        self.age[slots] = -1.


@dataclass
class Transform:
    """A system's placement: column-vector rotation and scale (3x3) and
    translation, the owner's world matrix (vtable +0x60)."""
    rotation: np.ndarray
    translation: np.ndarray

    @staticmethod
    def from_row_matrix(m: np.ndarray) -> Transform:
        m = np.asarray(m, dtype=np.float64)
        return Transform(m[:3, :3].T.copy(), m[3, :3].copy())

    def apply(self, p):
        return p @ self.rotation.T + self.translation

    def rotate(self, v):
        return v @ self.rotation.T


IDENTITY = Transform(np.eye(3), np.zeros(3))


def _unlimited(d: Emitter) -> bool:
    return not d.use_bursts or d.bursts in (0, 0xFFFFFFFF)


def due_rounds(d: Emitter, clock: float, last: float, delay: float, rounds: int = 0,
               blocked: bool = False) -> tuple[list[float], float, int]:
    """FUN_140139ec0's schedule: (ages of the rounds due by ``clock``, the new
    last round time, the new round count). The ages are empty when none is
    due."""
    ages = []
    if not _unlimited(d) and rounds >= d.bursts:
        return ages, last, rounds
    elapsed = clock - delay
    if last < 0.:
        if blocked or delay > clock:
            return ages, last, rounds
        return [elapsed], 0., rounds + 1
    interval = d.interval
    if interval <= 0.:
        # A zero burst delay: one round per update (the editor's loop would
        # never end; deviation, pass53).
        rounds += 1
        return [0.], elapsed, rounds
    if not interval < elapsed - last:
        return ages, last, rounds
    t = last + interval
    if elapsed - t > d.lifetime + interval:
        # Rounds older than the lifetime spawn nothing: skip them at once.
        t += math.floor((elapsed - t - d.lifetime) / interval) * interval
    while t <= elapsed:
        age = elapsed - t
        if age < d.lifetime:
            ages.append(age)
            rounds += 1
            last = t
            if not _unlimited(d) and rounds >= d.bursts:
                break
        t += interval
    return ages, last, rounds


def _apply(rotations: np.ndarray, translations: np.ndarray, inst: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.einsum("mij,mj->mi", rotations[inst], p) + translations[inst]


def _rotate_by(rotations: np.ndarray, inst: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("mij,mj->mi", rotations[inst], v)


def _bump_colours() -> np.ndarray:
    """FUN_1401411a0's table (DAT_140f6d0d0): per rotation step i, angle
    i x 2 pi/256 in float32, R = int((cos + 1) x 127.5), G = int((sin + 1)
    x 127.5), B = 127. A bump particle's RGB is its step's entry, alpha its
    own (FUN_140138a50 / FUN_1401464f0 when the bump technique is
    available); OBSERVED trace_space's asteroid fields."""
    angle = np.arange(ROTATION_STEPS, dtype=np.float32) * np.float32(TWO_PI / ROTATION_STEPS)
    one = np.float32(1.)
    r = ((np.cos(angle).astype(np.float32) + one) * np.float32(127.5)).astype(np.int64) & 0xFF
    g = ((np.sin(angle).astype(np.float32) + one) * np.float32(127.5)).astype(np.int64) & 0xFF
    return ((r << 16) | (g << 8) | 127).astype(np.uint32)


BUMP_COLOURS = _bump_colours()


def ground_collider(heights: np.ndarray | None, level: float | None = None,
                    cell: float = 20.) -> Callable[..., Any] | None:
    """The ground particles collide with: DECOMPILED (Q15). FUN_14013d120
    tests the segment p0 -> p1 against the scene's collider (+0x260 =
    FUN_1400e5c70, the scene; its +200 slot FUN_140122bb0 hands it to the
    terrain, FUN_1400b6920 -> alD3dTerrainRender FUN_1400fd280):

    - every terrain triangle, two per cell split from (x, y) to (x + 1, y + 1)
      as the editor's terrain chunks are (FUN_1401307d0), by a two-sided
      Moller-Trumbore test (FUN_140177420: |det| >= 1e-4, 0 < t < the
      nearest hit so far); no terrain off the grid;
    - then the water plane z = table, when the map has water, lava or ice
      (and the water flag DAT_140f08d21, on by default), also two-sided
      (FUN_140177190), kept only when strictly nearer.

    The segment hits on its way up as well as down. The normal is the
    triangle's (e1 x e2, upward) or (0, 0, 1) on the water. OBSERVED
    (pass53, trace_lava): P_LAVA_HEAT's plooms die and spawn their splats at
    the lava surface.

    The editor tests the triangles of every patch whose box overlaps the
    segment's; this tests those of every cell the segment touches (it is
    clipped to the grid, then cut at cell columns and rows; each piece takes
    every cell whose closed rectangle it touches, both sides of a grid line
    and all four around a vertex), each by the editor's test.

    Returns callable(p0, p1) -> (hit, point, normal) for (n, 3) segments,
    or None without heights or water."""
    if heights is None and level is None:
        return None
    z = None if heights is None else np.asarray(heights, dtype=np.float64)
    if z is not None and (z.ndim != 2 or min(z.shape) < 2):
        z = None
    if z is None and level is None:
        return None
    level = None if level is None else float(level)

    def terrain(p0: np.ndarray, p1: np.ndarray, best: np.ndarray, normal: np.ndarray) -> None:
        rows, cols = z.shape
        a, d = p0[:, :2] / cell, (p1[:, :2] - p0[:, :2]) / cell
        # Clip each segment's xy to the grid [0, cols - 1] x [0, rows - 1]
        # (closed, and widened by CELL_TOUCH: a segment touching the grid's
        # edge or corner keeps that point despite the rounding of the clip).
        lo, hi = np.zeros(len(p0)), np.ones(len(p0))
        for k, size in ((0, cols - 1.), (1, rows - 1.)):
            start, delta = a[:, k], d[:, k]
            moving = delta != 0.
            safe = np.where(moving, delta, 1.)
            ta, tb = (-CELL_TOUCH - start) / safe, (size + CELL_TOUCH - start) / safe
            inside = (start >= -CELL_TOUCH) & (start <= size + CELL_TOUCH)
            lo = np.where(moving, np.maximum(lo, np.minimum(ta, tb)), np.where(inside, lo, 2.))
            hi = np.where(moving, np.minimum(hi, np.maximum(ta, tb)), hi)
        segs = np.flatnonzero(lo <= hi)
        if not len(segs):
            return
        n = len(segs)
        lo, hi = lo[segs], hi[segs]
        start2, end2 = a[segs] + d[segs] * lo[:, None], a[segs] + d[segs] * hi[:, None]
        ids, ts = [np.arange(n), np.arange(n)], [lo, hi]
        for k in (0, 1):
            start, end = start2[:, k], end2[:, k]
            delta = d[segs, k]
            first = np.floor(np.minimum(start, end)) + 1.
            count = np.maximum(np.ceil(np.maximum(start, end)) - first, 0.).astype(np.intp)
            count[delta == 0.] = 0
            seg = np.repeat(np.arange(n), count)
            if not len(seg):
                continue
            offset = np.arange(len(seg)) - np.repeat(np.cumsum(count) - count, count)
            line = first[seg] + offset
            ids.append(seg)
            ts.append(np.clip((line - a[segs[seg], k]) / delta[seg], lo[seg], hi[seg]))
        ids, ts = np.concatenate(ids), np.concatenate(ts)
        order = np.lexsort((ts, ids))
        ids, ts = ids[order], ts[order]
        # Every cell whose closed rectangle a piece (between consecutive cuts;
        # a segment clipped to a point is one piece) touches: both sides of a
        # grid line it runs along, all four around a vertex it meets. The
        # editor tests every patch whose box overlaps the segment, so a few
        # extra cells change nothing; a missing one loses a hit.
        same = ids[1:] == ids[:-1]
        piece_ids = ids[:-1][same]
        base, step = a[segs[piece_ids]], d[segs[piece_ids]]
        ends = (base + step * ts[:-1][same][:, None], base + step * ts[1:][same][:, None])
        low, high = np.minimum(*ends) - CELL_TOUCH, np.maximum(*ends) + CELL_TOUCH
        first = np.clip(np.ceil(low).astype(np.intp) - 1, 0, (cols - 2, rows - 2))
        last = np.clip(np.floor(high).astype(np.intp), 0, (cols - 2, rows - 2))
        pairs = []
        for dx in range(3):
            for dy in range(3):
                cx, cy = first[:, 0] + dx, first[:, 1] + dy
                keep = (cx <= last[:, 0]) & (cy <= last[:, 1])
                pairs.append(np.stack((segs[piece_ids][keep], cy[keep] * (cols - 1) + cx[keep]), axis=1))
        pairs = np.unique(np.concatenate(pairs), axis=0)
        seg, flat = pairs[:, 0], pairs[:, 1]
        cy, cx = flat // (cols - 1), flat % (cols - 1)

        def vertex(dx: float, dy: float) -> np.ndarray:
            return np.stack(((cx + dx) * cell, (cy + dy) * cell, z[cy + dy, cx + dx]), axis=1)

        v00, v10, v11, v01 = vertex(0, 0), vertex(1, 0), vertex(1, 1), vertex(0, 1)
        origin, direction = p0[seg], p1[seg] - p0[seg]
        found_t, found_n, found_seg = [], [], []
        for b, c in ((v10, v11), (v11, v01)):
            # FUN_140177420: Moller-Trumbore on the segment's delta, two-sided
            # (|det| >= 1e-4, DAT_140bd3abc), u, v >= 0, u + v <= 1, 0 < t < 1.
            e1, e2 = b - v00, c - v00
            pvec = np.cross(direction, e2)
            det = (pvec * e1).sum(axis=1)
            ok = np.abs(det) >= DET_EPSILON
            inv = 1. / np.where(ok, det, 1.)
            tvec = origin - v00
            u = (tvec * pvec).sum(axis=1) * inv
            qvec = np.cross(tvec, e1)
            v = (direction * qvec).sum(axis=1) * inv
            t = (e2 * qvec).sum(axis=1) * inv
            hit = ok & (u >= 0.) & (u <= 1.) & (v >= 0.) & (u + v <= 1.) & (t > 0.) & (t < 1.)
            found_t.append(t[hit])
            found_n.append(np.cross(e1, e2)[hit])
            found_seg.append(seg[hit])
        t, nrm, seg = np.concatenate(found_t), np.concatenate(found_n), np.concatenate(found_seg)
        if not len(t):
            return
        order = np.lexsort((t, seg))
        first = order[np.r_[True, seg[order][1:] != seg[order][:-1]]]
        target = seg[first]
        best[target] = t[first]
        normal[target] = nrm[first] / np.linalg.norm(nrm[first], axis=1, keepdims=True)

    def collide(p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 3)
        p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 3)
        best = np.full(len(p0), np.inf)
        normal = np.tile((0., 0., 1.), (len(p0), 1))
        if z is not None and len(p0):
            terrain(p0, p1, best, normal)
        if level is not None:
            dz = p1[:, 2] - p0[:, 2]
            ok = np.abs(dz) >= DET_EPSILON
            t = np.where(ok, (level - p0[:, 2]) / np.where(ok, dz, 1.), np.inf)
            water = ok & (t > 0.) & (t < 1.) & (t < best)
            best[water] = t[water]
            normal[water] = (0., 0., 1.)
        hit = np.isfinite(best)
        point = p0 + (p1 - p0) * np.where(hit, best, 0.)[:, None]
        return hit, point, normal

    return collide


class SystemBatch:
    """Placements of one particle system (alParticleGroup each) that started
    together: one clock and schedule, per-instance pools and placements."""

    def __init__(self, system: ParticleSystem, transforms: list[Transform] | tuple[Transform, ...] = (IDENTITY,),
                 rng: Random | None = None) -> None:
        self.system = system
        transforms = list(transforms)
        self.instances = len(transforms)
        self.rotations = np.array([t.rotation for t in transforms], dtype=np.float64).reshape(-1, 3, 3)
        self.translations = np.array([t.translation for t in transforms], dtype=np.float64).reshape(-1, 3)
        self._inverse = None
        self.velocity = np.zeros(3)          # +0x1f8, the owner's motion (static placements)
        self.wind = np.zeros(3)              # +0x21c from the scene
        self.rng = rng or Random()
        self.pending = 0.                    # +0xcc
        self.started = False                 # +0x31e
        self.ground = None                   # callable(p0, p1) -> (hit, point, normal) or None
        self.intensity = 1.                  # +0x2d0, the spawn factor (weather intensity)
        self.changes = 0                     # bumped whenever a particle or placement may change
        self.held = False                    # keep the vertex snapshots (particle_data) as they are
        self.queued = 0                      # work queued for it (ParticleSystems.advance)
        self.unshown = False                 # its queued work changed something not yet shown
        self.emitters = []
        pools = {e.index: e.pool_size() for e in system.emitters}
        # A child's pool is its own times its parent's (FUN_140139b90 via FUN_14014a570).
        parents = {}
        for e in system.emitters:
            for child in (e.death_child, e.life_child):
                if child != NO_CHILD:
                    parents.setdefault(child, e.index)
        for e in system.emitters:
            pool = pools[e.index]
            parent = parents.get(e.index)
            if parent is not None:
                pool = min(pool, MAX_POOL) * pools[parent]
            self.emitters.append(EmitterState(e, pool, self.instances))

    # --- placements -------------------------------------------------------

    @property
    def transform(self):
        """The first instance's placement (a single-instance batch's)."""
        return Transform(self.rotations[0], self.translations[0])

    @transform.setter
    def transform(self, transform) -> None:
        self.set_transforms([transform])

    def set_transforms(self, transforms: list[Transform]) -> None:
        transforms = list(transforms)
        if len(transforms) != self.instances:
            raise ValueError("One transform per instance")
        self.changes += 1
        self.rotations = np.array([t.rotation for t in transforms], dtype=np.float64).reshape(-1, 3, 3)
        self.translations = np.array([t.translation for t in transforms], dtype=np.float64).reshape(-1, 3)
        self._inverse = None

    def keep_instances(self, keep: np.ndarray) -> None:
        keep = np.asarray(keep, dtype=bool)
        self.changes += 1
        self.rotations, self.translations = self.rotations[keep], self.translations[keep]
        self._inverse = None
        self.instances = int(keep.sum())
        for state in self.emitters:
            state.keep_instances(keep)

    def _inverse_rotations(self) -> np.ndarray:
        if self._inverse is None:
            self._inverse = np.linalg.inv(self.rotations) if self.instances else np.zeros((0, 3, 3))
        return self._inverse

    def world_points(self, state: EmitterState, slots: np.ndarray, points=None) -> np.ndarray:
        """World positions of the slots (a linked emitter keeps them in
        system space)."""
        points = state.pos[slots] if points is None else points
        if state.d.link_to_system:
            return _apply(self.rotations, self.translations, state.instance_of(slots), points)
        return points

    def set_intensity(self, intensity: float) -> None:
        """The weather spawn factor (alParticleGroup parameter 0) and
        FUN_140139a30, which FUN_1401497b0 runs on every change: a weather
        emitter keeps ceil(N x factor) of its N slots enabled with live
        particles, enabling the first disabled slots (slot order) when below
        and disabling the first enabled ones when above (DECOMPILED pass53;
        OBSERVED trace_lava: 1268 of 3000 ash particles drawn as
        Ash_Random eases out)."""
        f = min(max(float(intensity), 0.), 1.)
        if f == self.intensity:
            return
        self.intensity = f
        self.changes += 1
        for state in self.emitters:
            if state.d.weather:
                self._apply_intensity(state)

    def _apply_intensity(self, state: EmitterState) -> None:
        """FUN_140139a30 on one weather emitter at the current factor."""
        n = state.n
        target = int(math.ceil(float(np.float32(n) * np.float32(self.intensity))))
        for i in range(state.instances):
            block = slice(i * n, (i + 1) * n)
            enabled = state.enabled[block]
            live = int(np.count_nonzero(enabled & (state.age[block] >= 0.)))
            delta = target - live
            if delta > 0:
                flip = np.flatnonzero(~enabled)[:delta]
                enabled[flip] = True
            elif delta < 0:
                flip = np.flatnonzero(enabled)[:-delta]
                enabled[flip] = False

    # --- update ---------------------------------------------------------

    def advance(self, dt: float) -> bool:
        """FUN_140147730: accumulate, then step by the accumulated time."""
        dt = self.accumulate(dt)
        if dt is None:
            return False
        self.step(dt)
        return True

    def accumulate(self, dt: float) -> float | None:
        """FUN_140147730's throttle alone: the time to step by now (the whole
        accumulated time once it reaches 0.1 s; the first update after
        creation at once), or None. ``advance`` is accumulate, then step."""
        if self.started:
            self.pending += dt
            if self.pending < THROTTLE:
                return None
            dt, self.pending = self.pending, 0.
        if dt == 0.:
            return None
        self.started = True
        return dt

    def step(self, dt: float) -> None:
        self.changes += 1
        # Children first (FUN_140139880): advance their clocks and particles.
        for state in self.emitters:
            if state.d.is_child:
                state.saved_last = state.last
                state.clock += dt
                if state.d.weather:
                    self._weather_move(state, dt)
                else:
                    self._update_particles(state, dt)
        for state in self.emitters:
            if not state.d.is_child:
                self._emitter_update(state, dt)

    def _emitter_update(self, state: EmitterState, dt: float) -> None:
        """FUN_140139460: skip time, freeze time, then FUN_140139ec0."""
        d = state.d
        if d.freeze_time and state.clock + dt > d.freeze_time:
            # The snapshot flag (+0x268): from now on the system draws
            # through FUN_1401464f0 (its own sort mask).
            state.frozen = True
            return
        if state.clock == 0. and d.skip_time:
            while state.clock <= d.skip_time:
                self._run(state, THROTTLE)
        self._run(state, dt)

    def _run(self, state: EmitterState, dt: float) -> None:
        """FUN_140139ec0 for a top-level emitter."""
        d = state.d
        state.clock += dt
        if state.clock > CLOCK_WRAP:
            # Deviation (pass53): the editor zeroes the clock and keeps the
            # last round's time, which stops the emitter for about four
            # hours; TED-Edit wraps both.
            state.clock -= CLOCK_WRAP
            if state.last >= 0.:
                state.last = max(0., state.last - CLOCK_WRAP)
        if d.weather:
            if state.spawned_weather:
                self._weather_move(state, dt)
                return
        else:
            self._update_particles(state, dt)
        # Every instance shares the schedule; the burst count is per instance
        # but equal for top-level emitters.
        ages, state.last, rounds = due_rounds(d, state.clock, state.last, d.initial_delay,
                                              int(state.rounds[0]) if state.instances else 0, state.blocked)
        state.rounds[:] = rounds
        if not ages:
            return
        if d.weather:
            self._spawn_weather(state)
            return
        k = d.per_burst if d.use_bursts else 1
        if k >= 1:
            # One spawn for all of this update's rounds: the same slots, in
            # the same order, as one spawn per round (FUN_14013b3c0).
            per = np.repeat(np.asarray(ages, dtype=np.float64), k)
            inst = np.repeat(np.arange(state.instances), len(per))
            self._spawn(state, np.tile(per, state.instances), inst, None)

    def _spawn(self, state: EmitterState, ages: np.ndarray, inst: np.ndarray, origin) -> np.ndarray:
        """Spawn one particle per request (FUN_14013b3c0's loop: a draw
        against the spawn factor, FUN_14013a460, then an update by its age).

        ``inst`` names each request's instance; ``origin`` is None for a
        top-level emitter (positions through the instance's matrix), else
        (n, 3) world points a child spawns at."""
        d = state.d
        rng = self.rng
        n = len(ages)
        if not n:
            return np.zeros(0, dtype=np.int64)
        # rand / 32767 < factor (+0x2d0 = 1): only r = 32767 fails.
        keep = rng.raw(n) * INV_32767 < (1. if d.weather else self.intensity)
        slots, granted = state.take(np.asarray(inst)[keep])
        m = len(slots)
        if not m:
            return slots
        ages = np.asarray(ages, dtype=np.float64)[keep][granted]
        if origin is not None:
            origin = np.asarray(origin)[keep][granted]
        inst = state.instance_of(slots)
        life = sample_lifetimes(d.particle_life, rng, m)
        velocity = sample_group(d.speed, rng, m)
        state.random_scale[slots] = rng.symmetric(m, d.random_scale)
        rc = state.colour_ranges
        if d.grayscale:
            g = rng.randint_range(m, 0, rc[0])
            offsets = [g, g, g]
        else:
            offsets = [rng.randint_range(m, 0, rc[i]) for i in range(3)]
        alpha = rng.randint_range(m, -rc[3], 0)
        state.colour_offset[slots] = np.stack(offsets + [alpha], axis=1)
        state.reverse[slots] = (rng.unit(m) < .5) if d.random_rotation_direction else False
        state.angle[slots] = 0.
        state.stuck[slots] = False
        local = sample_group(d.position, rng, m)
        if origin is None and not d.link_to_system:
            if d.emit_from_mesh == 0:
                position = _apply(self.rotations, self.translations, inst, local)
            else:
                position = local + self.translations[inst]
        elif origin is None:
            position = local
        else:
            position = local + origin
        if not d.link_to_system:
            velocity = _rotate_by(self.rotations, inst, velocity)
        if d.inward_speed != 0.:
            inward = _rotate_by(self.rotations, inst, local) if not d.link_to_system else local
            norm = np.linalg.norm(inward, axis=1, keepdims=True)
            inward = np.divide(inward, norm, out=np.zeros_like(inward), where=norm > 0) * d.inward_speed
        else:
            inward = np.zeros((m, 3))
        state.life[slots] = life
        state.pos[slots] = position
        state.base_velocity[slots] = velocity
        state.velocity[slots] = velocity
        state.inward[slots] = inward
        if d.random_rotation:
            self._rotate(state, slots, initial=True)
        state.age[slots] = ages
        # Each new particle is moved by its age at once (FUN_14013b3c0).
        self._update(state, slots, ages, children=True)
        return slots

    def _rotate(self, state: EmitterState, slots: np.ndarray, dt: float | None = None, initial: bool = False) -> None:
        """FUN_140141600: angle += rotation(t) x 2 pi x dt x (1 + variance x
        (2u - 1)); a random-rotation emitter turns once, at spawn, by its
        rotation track's first value. Deviation (pass53): the editor turns
        particles once per rendered frame by the last simulation step, so
        their spin follows the frame rate; TED-Edit turns them by each step."""
        d = state.d
        m = len(slots)
        if not m:
            return
        if initial:
            rate = np.full(m, float(d.tracks[6].table[0]))
            scale = TWO_PI
        else:
            table = d.tracks[6].table
            if not np.any(table):
                return
            t = state.age[slots] / state.life[slots] * 31.
            rate = sample_float(table, t)
            scale = TWO_PI * dt
        jitter = self.rng.raw(m) * (2. * INV_32767) * d.rotation_variance - d.rotation_variance + 1.
        angle = state.angle[slots] + jitter * rate * scale
        wrap = angle >= TWO_PI
        angle[wrap] -= np.floor(angle[wrap] / TWO_PI) * TWO_PI
        state.angle[slots] = angle

    def _update_particles(self, state: EmitterState, dt: float) -> None:
        """FUN_14013bdf0: age everything, kill the expired, move the rest."""
        alive = np.flatnonzero(state.age >= 0.)
        if not alive.size:
            return
        state.age[alive] += dt
        expired = state.age[alive] >= state.life[alive]
        dead, living = alive[expired], alive[~expired]
        if dead.size:
            self._kill(state, dead)
        if living.size:
            self._update(state, living, np.full(living.size, dt), children=True)
            if not state.d.random_rotation:
                self._rotate(state, living, dt)

    def _kill(self, state, slots) -> None:
        """FUN_1401405a0: free the slots; a death child bursts at each."""
        points = self.world_points(state, slots)
        inst = state.instance_of(slots)
        state.release(slots)
        child = state.d.death_child
        if child == NO_CHILD:
            return
        cs = self.emitters[child]
        cd = cs.d
        if not cd.use_bursts or cd.initial_delay > 0. or cd.per_burst < 1:
            return
        rank = _ranks(inst)
        allowed = np.ones(len(inst), dtype=bool) if _unlimited(cd) else cs.rounds[inst] + rank < cd.bursts
        cs.rounds += np.bincount(inst[allowed], minlength=cs.instances)
        cs.last = 0.
        if not np.any(allowed):
            return
        k = cd.per_burst
        self._spawn(cs, np.zeros(int(allowed.sum()) * k), np.repeat(inst[allowed], k),
                    np.repeat(points[allowed], k, axis=0))

    def _update(self, state: EmitterState, slots: np.ndarray, dts: np.ndarray, children: bool) -> None:
        """FUN_14013d470 (FUN_14013c120 without wind) for the given slots."""
        d = state.d
        if not len(slots):
            return
        if d.ground != GROUND_NONE:
            free = ~state.stuck[slots]
            if self.ground is not None and np.any(free):
                self._ground(state, slots[free], dts[free])
            free = ~state.stuck[slots] & (state.age[slots] >= 0.)
            slots, dts = slots[free], dts[free]
            if not len(slots):
                return
        dtc = dts[:, None]
        inst = state.instance_of(slots)
        accel = state.acceleration
        batch = not d.affected_by_wind
        tiny = (-.01 < d.gravity < .01) and float(accel @ accel) <= .01
        inward = d.inward_acceleration != 0. and not (batch and -.01 < d.inward_acceleration < .01)
        # The added acceleration: one row for every particle unless it
        # depends on the instance or the position (each row the same sums).
        rows = inward or (d.object_space_acceleration and not (batch and tiny))
        add = np.zeros((len(slots), 3) if rows else 3)
        if not (batch and tiny):
            if d.object_space_acceleration:
                add += _rotate_by(self.rotations, inst, np.tile(accel, (len(slots), 1)))
            else:
                add += accel
            add[..., 2] -= d.gravity
        if inward:
            rel = state.pos[slots] - self.translations[inst]
            norm = np.linalg.norm(rel, axis=1, keepdims=True)
            add += np.divide(rel, norm, out=np.zeros_like(rel), where=norm > 0) * d.inward_acceleration
        base = state.base_velocity[slots] + add * dtc
        if d.affected_by_wind:
            base = base + self.wind * WIND_FACTOR * dtc
        state.base_velocity[slots] = base
        v = base + state.inward[slots]
        if d.use_link_strength:
            v = v + d.link_strength * self.velocity
        if d.link_to_system:
            v = _rotate_by(self._inverse_rotations(), inst, v)
        state.velocity[slots] = v
        before = state.pos[slots]
        state.pos[slots] = before + v * dtc
        if children and d.life_child != NO_CHILD:
            self._life_children(state, slots, before, dts)

    def _ground(self, state: EmitterState, slots: np.ndarray, dts: np.ndarray) -> None:
        """FUN_14013d120: a segment 1.1 x v x dt ahead against the scene's
        ground (ground_collider); DISAPPEAR kills, BOUNCE reflects by
        (bounciness + 1), STICK freezes the particle with its centre at
        least its size (FUN_14013e2f0) above the hit."""
        d = state.d
        p0 = self.world_points(state, slots)
        p1 = p0 + state.velocity[slots] * dts[:, None] * GROUND_REACH
        hit, point, normal = self.ground(p0, p1)
        if not np.any(hit):
            return
        idx = slots[hit]
        if d.ground == GROUND_DISAPPEAR:
            self._kill(state, idx)
        elif d.ground == GROUND_BOUNCE:
            n = normal[hit]
            v = state.base_velocity[idx]
            dot = (v * n).sum(axis=1, keepdims=True)
            state.base_velocity[idx] = v - n * dot * (d.bounciness + 1.)
        elif d.ground == GROUND_STICK:
            state.stuck[idx] = True
            points = track_points(state.age[idx] / state.life[idx] * 31.)
            size = np.maximum(.5 * sample_float(d.tracks[4].table, None, points) * (1. + state.random_scale[idx]), 0.)
            state.pos[idx, 2] = np.maximum(state.pos[idx, 2], point[hit][:, 2] + size)

    def _life_children(self, state, slots, before, dts) -> None:
        """FUN_14013d470's tail: the life child (not bursting) spawns along each
        parent's step on the child's shared schedule, parent by parent."""
        cs = self.emitters[state.d.life_child]
        cd = cs.d
        if cd.use_bursts:
            return
        enabled = state.enabled[slots]
        slots, before, dts = slots[enabled], before[enabled], dts[enabled]
        if not len(slots):
            return
        after = self.world_points(state, slots)
        before = self.world_points(state, slots, before)
        dt = float(dts.max())
        if dt <= 0.:
            return
        events, cs.last, _ = due_rounds(cd, cs.clock, cs.saved_last, cd.initial_delay)
        if not events:
            return
        e = len(events)
        ages = np.tile(np.asarray(events, dtype=np.float64), len(slots))
        frac = np.clip((dt - ages) / dt, 0., 1.)[:, None]
        start = np.repeat(before, e, axis=0)
        end = np.repeat(after, e, axis=0)
        self._spawn(cs, ages, np.repeat(state.instance_of(slots), e), start + (end - start) * frac)

    # --- weather -----------------------------------------------------------

    def _spawn_weather(self, state: EmitterState) -> None:
        """FUN_14013b3c0's weather path: every slot at once, random ages."""
        d = state.d
        rng = self.rng
        m = state.n * state.instances
        state.top[:] = 0
        state.spawned_weather = True
        if not m:
            return
        slots = np.arange(m)
        state.life[:] = sample_lifetimes(d.particle_life, rng, m)
        state.base_velocity[:] = sample_group(d.speed, rng, m)
        state.velocity[:] = state.base_velocity
        state.random_scale[:] = rng.symmetric(m, d.random_scale)
        rc = state.colour_ranges
        offs = [rng.randint_range(m, 0, rc[i]) for i in range(3)]
        state.colour_offset[:] = np.stack(offs + [rng.randint_range(m, -rc[3], 0)], axis=1)
        state.age[:] = rng.unit(m) * d.lifetime
        state.reverse[:] = (rng.unit(m) < .5) if d.random_rotation_direction else False
        state.pos[:] = sample_group(d.position, rng, m)
        if d.random_rotation:
            self._rotate(state, slots, initial=True)
        # A factor set before the pool existed (a scenario whose first phase
        # is below 1) holds from the start. THEORY (pass53): the editor's
        # count of live enabled slots (+0xf8) applies to the new pool too.
        if self.intensity < 1.:
            self._apply_intensity(state)

    def _weather_move(self, state: EmitterState, dt: float) -> None:
        """FUN_14013cec0: v = base (+ link) + wind x 5, p += v dt, wrapped in
        the cube; ages wrap modulo the lifetime."""
        d = state.d
        alive = np.flatnonzero(state.age >= 0.)
        if not alive.size:
            return
        v = state.base_velocity[alive].copy()
        if d.use_link_strength:
            v += d.link_strength * self.velocity
        if d.affected_by_wind:
            v += self.wind * WEATHER_WIND
        state.velocity[alive] = v
        state.pos[alive] = wrap_cube(state.pos[alive] + v * dt, d.position.side)
        age = state.age[alive] + dt
        life = state.life[alive]
        over = age > life
        age[over] = np.fmod(age[over], life[over])
        state.age[alive] = age
        if not d.random_rotation:
            self._rotate(state, alive, dt)


# A single placement: a batch of one instance.
SystemState = SystemBatch


def wrap_cube(p: np.ndarray, side: float) -> np.ndarray:
    """FUN_140132ff0 wraps each coordinate into [-side, side]. Deviation
    (pass53): beyond one cube the editor subtracts the whole count of cubes
    instead of that many cube lengths; TED-Edit wraps modulo 2 x side."""
    if side <= 0:
        return p
    return (p + side) % (2. * side) - side


# --- vertices -------------------------------------------------------------

@dataclass
class Camera:
    """What the billboards need: eye, right, up, forward (unit, world) and
    the projection's x and y scales (P[0][0], P[1][1])."""
    eye: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    sx: float
    sy: float

    @staticmethod
    def from_matrices(view: np.ndarray, projection: np.ndarray) -> Camera:
        inv = np.linalg.inv(np.asarray(view, dtype=np.float64))
        return Camera(inv[3, :3].copy(), inv[0, :3].copy(), inv[1, :3].copy(), -inv[2, :3].copy(),
                      float(projection[0][0]), float(projection[1][1]))


@dataclass
class EmitterBatch:
    """One emitter of one instance for one frame."""
    emitter: object             # particle_alo.Emitter
    vertices: np.ndarray        # VERTEX records, world space
    per_particle: int           # 3 or 4
    centres: np.ndarray         # (n, 3) world, in draw order
    instance: int = 0

    @property
    def count(self) -> int:
        return len(self.centres)


def weather_centre(camera: Camera, emitter: Emitter) -> np.ndarray:
    """FUN_14013baa0: the cube's centre, weatherCubeDistance ahead of the eye
    (OBSERVED trace_rain: the draw's world translation)."""
    return camera.eye + camera.forward * emitter.weather_cube_distance


def _reach(d: Emitter) -> float:
    """An upper bound of a particle's half extent from its centre (culling)."""
    size = .5 * float(np.max(np.abs(d.tracks[4].table))) * (1. + abs(d.random_scale)) * math.sqrt(2.)
    return size * (1. + max(d.tail_size, 0.)) if d.has_tail else size


_BOX_CORNERS = np.array([[(b >> k) & 1 for k in range(3)] for b in range(8)], dtype=bool)


def _pack(channels: list[np.ndarray] | np.ndarray, d: Emitter, rot: np.ndarray) -> np.ndarray:
    """D3DCOLOR from the channels; a bump emitter's RGB is its rotation step's entry."""
    r, g, b, a = np.asarray(channels).astype(np.uint32)
    colour = (a << 24) | (r << 16) | (g << 8) | b
    if d.blend == BLEND_BUMP:
        colour = (colour & np.uint32(0xFF000000)) | BUMP_COLOURS[rot]
    return colour


def particle_data(system: SystemBatch, state: EmitterState) -> dict[str, int | np.ndarray] | None:
    """The camera-independent part of an emitter's vertices (FUN_140138a50):
    the live slots in slot order, their centres, sizes, colours, atlas cells
    and rotation steps (a weather emitter's positions, a tailed emitter's
    velocities). Kept until the system changes (a step, the spawn factor or
    the placements), so a moving camera only re-culls, re-sorts and
    re-builds the corners; while the system is ``held`` (work queued for it,
    ParticleSystems.advance) the last snapshot stays, so the frame shows the
    particles as they were when it was taken (none before the first), and
    the frame never reads the state the worker may be changing."""
    data = state.cache
    if system.held:
        if data is None:
            return None
    elif data is None or data["key"] != system.changes:
        data = snapshot(system, state)
    return data if "alive" in data else None


def snapshot(system: SystemBatch, state: EmitterState, publish: bool = True,
             ) -> dict[str, int | np.ndarray] | dict[str, int]:
    """Take particle_data's snapshot of the emitter now: a new dict, never
    changed once published as ``state.cache`` (a frame may read it while
    ParticleSystems' worker takes the next one)."""
    d = state.d
    alive = np.flatnonzero((state.age >= 0.) & state.enabled)
    data = {"key": system.changes, "frozen": state.frozen}
    if alive.size:
        points = track_points(state.age[alive] / state.life[alive] * 31.)
        # Size (FUN_14013e2f0): 0.5 x scale x (1 + random scale) x the group's size factor (1), 0 when negative.
        size = np.maximum(.5 * sample_float(d.tracks[4].table, None, points) * (1. + state.random_scale[alive]), 0.)
        # Colour: track + offset, clamped (faded later for weather), x the group colour (1).
        channels = np.clip(sample_bytes(state.colour_tables, None, points) + state.colour_offset[alive].T,
                           0, 255).astype(np.float64)
        # Atlas frame.
        side = max(1, int(math.isqrt(max(1, d.texture_size))))
        index = sample_float(d.tracks[5].table, None, points).astype(np.int64)
        du = 1. / side
        # Rotation index (FUN_140141600): angle x 256 / 2 pi, reversed for a
        # reverse-spinning particle, clamped to 0..255.
        rot = (state.angle[alive] * (ROTATION_STEPS / TWO_PI)).astype(np.int64)
        if d.random_rotation_direction:
            rot = np.where(state.reverse[alive], 255 - rot, rot)
        rot = np.clip(rot, 0, 255)
        u, v = (index % side) * du, (index // side) * du
        uv = np.empty((len(alive), d.vertices, 2), dtype=np.float32)     # as the vertex stores it
        if d.vertices == 4:
            uv[:, 0, 0] = uv[:, 1, 0] = u
            uv[:, 2, 0] = uv[:, 3, 0] = u + du
            uv[:, 0, 1] = uv[:, 3, 1] = v + du
            uv[:, 1, 1] = uv[:, 2, 1] = v
        else:
            uv[:, 0, 0] = u + .5 * du
            uv[:, 1, 0] = u + du
            uv[:, 2, 0] = u
            uv[:, 0, 1] = v
            uv[:, 1, 1] = uv[:, 2, 1] = v + du
        data.update(alive=alive, inst=state.instance_of(alive), size=size, channels=channels,
                    colour=_pack(channels, d, rot), uv=uv, rot=rot,
                    centres=None if d.weather else system.world_points(state, alive), reach=_reach(d),
                    positions=state.pos[alive] if d.weather else None,
                    velocity=state.velocity[alive] if d.has_tail else None)
        if not d.weather:
            data["box"] = _boxes(data["centres"], data["inst"], data["reach"])
    if publish:
        state.cache = data
    return data


def batch_vertices(system: SystemBatch, state: EmitterState, camera: Camera,
                   view_projection: np.ndarray | None = None) -> list[EmitterBatch]:
    """FUN_140134480 + FUN_140138a50 for one emitter of every instance:
    [EmitterBatch] of the instances with something (in view) to draw."""
    return frame_batches([(system, state)], camera, view_projection)[0]


def _boxes(centres: np.ndarray, inst: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each instance's box (centres +- reach) for the cull: (low, high,
    particles per instance), instances in slot order."""
    starts = np.flatnonzero(np.r_[True, inst[1:] != inst[:-1]])
    low = np.minimum.reduceat(centres, starts, axis=0) - reach
    high = np.maximum.reduceat(centres, starts, axis=0) + reach
    return low, high, np.diff(np.r_[starts, len(inst)])


def _visible(low: np.ndarray, high: np.ndarray, view_projection: np.ndarray) -> np.ndarray:
    """Whether each box (low, high) is in the view. THEORY (Q15): the
    editor's group keeps the box of its emitters' particles (FUN_140147730,
    +0x28c into the render object's +0x98) and draws without a test of its
    own (FUN_1401488a0); whoever culls by that box is not decompiled, and the
    editor draws systems off screen and behind the eye (OBSERVED pass53), so
    the frustum here only saves work."""
    corners = np.where(_BOX_CORNERS[None], high[:, None, :], low[:, None, :])     # (boxes, 8, 3)
    clip = corners @ view_projection[:3] + view_projection[3]
    w = clip[..., 3]
    out = (np.all(clip[..., 0] > w, axis=1) | np.all(clip[..., 0] < -w, axis=1)
           | np.all(clip[..., 1] > w, axis=1) | np.all(clip[..., 1] < -w, axis=1)
           | np.all(clip[..., 2] > w, axis=1) | np.all(clip[..., 2] < 0, axis=1) | np.all(w <= 0, axis=1))
    return ~out


_X_AXIS, _Y_AXIS = np.array((1., 0., 0.)), np.array((0., 1., 0.))


def frame_batches(items: list[tuple[SystemBatch, EmitterState]], camera: Camera,
                  view_projection: np.ndarray | None = None,
                  snapshots: list[dict[str, int | np.ndarray] | dict[str, int]] | None = None) -> list[list]:
    """batch_vertices for many emitters at once: ``items`` are (system,
    state) pairs, drawn from their particle_data (or the given
    ``snapshots``, one per item); returns one [EmitterBatch] list per item.
    The per-particle work runs over every item's particles together (one
    numpy pass per vertex count), each value computed by the same
    operations as for one emitter alone."""
    if snapshots is None:
        snapshots = [particle_data(system, state) for system, state in items]
    out = [[] for _ in items]
    groups = {}
    for k, ((system, state), data) in enumerate(zip(items, snapshots)):
        if data is not None and "alive" in data:
            groups.setdefault(state.d.vertices, []).append(k)
    for nv, members in groups.items():
        _frame_group(items, snapshots, members, nv, camera, view_projection, out)
    return out


def _sorted(d: Emitter, frozen: bool) -> bool:
    return d.sorted and d.blend in (FROZEN_SORTED_BLENDS if frozen else SORTED_BLENDS) and not d.no_depth_test


def _frame_group(items: list[tuple[SystemBatch, EmitterState]], snapshots: list[dict[str, int | np.ndarray]],
                 members: list[int], nv: int, camera: Camera, view_projection: np.ndarray | None,
                 out: list[list]) -> None:
    """frame_batches for the items of one vertex count."""
    eye = camera.eye
    parts = []      # per item: (k, system, state, data, centres, colour)
    lows, highs, box_sizes = [], [], []
    for k in members:
        system, state = items[k]
        d = state.d
        data = snapshots[k]
        colour = data["colour"]
        if d.weather:
            centre = weather_centre(camera, d)
            local = wrap_cube(data["positions"] - centre, d.position.side)
            centres = centre + local
            if d.weather_fade_length != 0.:
                # The near fade's distance (FUN_14013e890, DECOMPILED Q15) is
                # |(eye - D forward) - (local - centre)| = |2 centre - local|,
                # not the distance from the eye: thousands on a map away from
                # the world origin, so the editor draws no fade there
                # (OBSERVED, the render_q15 snow trace).
                dist = np.linalg.norm(2. * centre - local, axis=1)
                fade = np.clip((dist - d.weather_fade_start) / d.weather_fade_length, 0., 1.)
                channels = data["channels"].copy()
                if d.blend in (1, 4):
                    channels[:3] = np.floor(channels[:3] * fade)
                elif d.blend in (2, 5, 7):
                    channels[3] = np.floor(channels[3] * fade)
                colour = _pack(channels, d, data["rot"])
        else:
            centres = data["centres"]
        if view_projection is not None:
            box = _boxes(centres, data["inst"], data["reach"]) if d.weather else data["box"]
            lows.append(box[0])
            highs.append(box[1])
            box_sizes.append(box[2])
        parts.append((k, system, state, data, centres, colour))
    counts = np.array([len(p[3]["alive"]) for p in parts], dtype=np.int64)
    offsets_of = np.cumsum(counts) - counts
    item = np.repeat(np.arange(len(parts)), counts)
    inst = np.concatenate([p[3]["inst"] for p in parts])
    centres = np.concatenate([p[4] for p in parts])
    if view_projection is not None:
        keep = np.repeat(_visible(np.concatenate(lows), np.concatenate(highs), view_projection),
                         np.concatenate(box_sizes))
        sel = np.flatnonzero(keep)
        if not sel.size:
            return
    else:
        sel = np.arange(len(item))
    # Order (FUN_14013e5e0 / FUN_14013e7e0): within each instance the sorted
    # blends far to near (OBSERVED descending squared distance), the others
    # in slot order. Items and instances keep their order.
    by_item = np.array([_sorted(p[2].d, p[3]["frozen"]) for p in parts])
    key = item[sel] * (np.int64(1) << 32) + inst[sel]
    if by_item.any():
        far = np.zeros(len(sel))
        by = by_item[item[sel]]
        far[by] = -((centres[sel[by]] - eye) ** 2).sum(axis=1)
        sel = sel[np.lexsort((far, key))]
    item, inst, centres = item[sel], inst[sel], centres[sel]
    size = np.concatenate([p[3]["size"] for p in parts])[sel]
    rot = np.concatenate([p[3]["rot"] for p in parts])[sel]
    colour = np.concatenate([p[5] for p in parts])[sel]
    uv = np.concatenate([p[3]["uv"] for p in parts])[sel]
    # The corners (FUN_14013e890): the rotation step's base corners along
    # two axes, x the size: the camera plane, the world xy plane when world
    # oriented, or (THEORY) a linked world-oriented emitter's system xy
    # plane. The first two are tables of the 256 steps for this frame.
    m = len(sel)
    first = np.searchsorted(item, np.arange(len(parts) + 1))
    corners = CORNERS[nv]
    tables = {}
    table_of = np.zeros(len(parts), dtype=np.int64)
    linked = []
    for j, (k, system, state, data, _, _) in enumerate(parts):
        d = state.d
        if first[j] == first[j + 1]:
            continue
        if not d.world_oriented:
            table_of[j] = tables.setdefault("camera", len(tables))
        elif d.link_to_system:
            linked.append(j)
        else:
            table_of[j] = tables.setdefault("world", len(tables))
    table = np.zeros((max(len(tables), 1) * ROTATION_STEPS, nv, 3))
    for name, t in tables.items():
        ax, ay = (camera.right, camera.up) if name == "camera" else (_X_AXIS, _Y_AXIS)
        table[t * ROTATION_STEPS:(t + 1) * ROTATION_STEPS] = corners[..., 0:1] * ax + corners[..., 1:2] * ay
    offsets = table[rot + table_of[item] * ROTATION_STEPS]
    for j in linked:
        a, b = first[j], first[j + 1]
        system = parts[j][1]
        rotations = system.rotations[inst[a:b]]
        x, y = rotations[:, :, 0], rotations[:, :, 1]
        ax = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        ay = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
        base = corners[rot[a:b]]
        offsets[a:b] = base[..., 0:1] * ax[:, None, :] + base[..., 1:2] * ay[:, None, :]
    offsets *= size[:, None, None]
    for j, (k, system, state, data, _, _) in enumerate(parts):
        a, b = first[j], first[j + 1]
        d = state.d
        if a == b or not d.has_tail:
            continue
        # The item's particles in this frame's order: its selected rows.
        velocity = data["velocity"][sel[a:b] - offsets_of[j]]
        if d.link_to_system:
            velocity = _rotate_by(system.rotations, inst[a:b], velocity)
        tails = _tails(d, velocity, centres[a:b], size[a:b], camera, nv)
        if tails is not None:
            mask, tail_offsets = tails
            offsets[a:b][mask] = tail_offsets
    vertices = np.empty((m, nv), dtype=VERTEX)
    raw = vertices.view(np.float32).reshape(m, nv, 6)
    raw[..., 0:3] = centres[:, None, :] + offsets
    raw.view(np.uint32)[..., 3] = colour[:, None]
    raw[..., 4:6] = uv
    runs = np.flatnonzero(np.r_[True, (item[1:] != item[:-1]) | (inst[1:] != inst[:-1])])
    ends = np.r_[runs[1:], m]
    for s, e in zip(runs.tolist(), ends.tolist()):
        j = int(item[s])
        out[parts[j][0]].append(EmitterBatch(parts[j][2].d, vertices[s:e].reshape(-1), nv, centres[s:e],
                                             int(inst[s])))


def _tails(d: Emitter, v: np.ndarray, centres: np.ndarray, size: np.ndarray, camera: Camera, nv: int,
           ) -> tuple[np.ndarray, np.ndarray] | None:
    """FUN_14013e890's tail: the particle stretched along its screen
    velocity. The screen direction from the particle to a point 100 units
    ahead along its velocity, and its perpendicular, are taken in the
    projection's scaled screen (x P00, y P11) and turned back into the view
    plane; the stretch is 1 + tailSize x |v across the view| / max(that,
    the emitter's reach: speed group + |acceleration| + gravity)."""
    speed2 = (v * v).sum(axis=1)
    mask = speed2 > 0.
    if not np.any(mask):
        return None
    v, p, s = v[mask], centres[mask], size[mask]
    vn = v / np.sqrt(speed2[mask])[:, None]
    rel = p - camera.eye
    ahead = rel + vn * TAIL_AHEAD

    def ndc(q: np.ndarray) -> np.ndarray:
        z = q @ camera.forward
        z = np.where(np.abs(z) < 1e-9, 1e-9, z)
        return np.stack((q @ camera.right * camera.sx / z, q @ camera.up * camera.sy / z), axis=1)

    a, b = ndc(rel), ndc(ahead)
    d_back = a - b                                               # P - A in the scaled screen
    d_perp = np.stack((d_back[:, 1], -d_back[:, 0]), axis=1)     # P - Q, Q = P + rot90(A - P)
    par = d_back[:, :1] / camera.sx * camera.right + d_back[:, 1:] / camera.sy * camera.up
    perp = d_perp[:, :1] / camera.sx * camera.right + d_perp[:, 1:] / camera.sy * camera.up
    par /= np.maximum(np.linalg.norm(par, axis=1, keepdims=True), 1e-30)
    perp /= np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-30)
    across = v - np.outer(v @ camera.forward, camera.forward)
    across = np.linalg.norm(across, axis=1)
    reach = group_reach(d.speed) + float(np.linalg.norm(d.acceleration)) + d.gravity
    top = np.maximum(across, reach)
    stretch = 1. + np.divide(across * d.tail_size, top, out=np.zeros_like(top), where=top != 0)
    sc = s[:, None]
    if nv == 4:
        out = np.stack((sc * perp, sc * stretch[:, None] * par, -sc * perp, -sc * par), axis=1)
    else:
        out = np.stack((sc * stretch[:, None] * par, sc * perp, -sc * par), axis=1)
    return mask, out


def batch_indices(per_particle: int, count: int, first_vertex: int = 0) -> np.ndarray:
    """Index list for count particles: quads 0 1 2 2 3 0, triangles 0 1 2."""
    if per_particle == 4:
        base = (np.arange(count, dtype=np.uint32) * 4 + first_vertex)[:, None]
        return (base + QUAD_INDICES[None, :]).reshape(-1)
    return np.arange(count * 3, dtype=np.uint32) + first_vertex
