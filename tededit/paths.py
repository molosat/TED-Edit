"""Stored paths: roads, rivers, carving and cliffs (X4), Qt-free.

A path is a list of control points through which the centripetal
Catmull-Rom of Phase 7's spline runs, plus a ``Recipe`` of what an Apply
writes. The curve is resampled every ``STEP`` units of arc; ``path_field``
measures, per vertex, the distance to that curve, the arc position of the
nearest point and the side of travel it lies on. A corridor (road, river,
carve) and a cliff turn the field into a ``shaping.Window`` plus masks.

Vertex (iy, ix) lies at world (ix * 20, iy * 20), as in ``shaping``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from dataclasses import dataclass, field as dataclass_field, fields, replace

import numpy as np

from . import shaping, splines
from .terrain import sample_heights

KINDS = ("Corridor", "Cliff")
GRADE_FOLLOW_TERRAIN = "Follow terrain"
GRADES = ("Flatten across", GRADE_FOLLOW_TERRAIN, "Descend")
TRACKS = ("None", "Road track", "River track")
PASSABILITY = ("Off", "Water in the bed", "River rule")
SIDES = ("Left", "Right")

STEP = 10.0
TRACK_STEP = 100.0
DIAMETER_TO_RADIUS_RATIO = 0.5

# Ruling G3 (2026-11-01): E13 OBSERVED in game, face for face as the D3D9 preview draws it.
CLIFF_NOTE = ("Faces stretch along their slope; a layer's Tilt angle, with its Z angle facing the cliff, "
              "removes the stretch for faces facing that way (OBSERVED in game for Z angle 0, E13: the game "
              "matches the editor's D3D9 preview; other Z angles follow the same texgen formula, THEORY in game)")

WATER = 0x20
IMPASSABLE = 0x100


@dataclass(frozen=True)
class Recipe:
    kind: str = "Corridor"
    width: float = 120.0
    bank: float = 40.0
    grade: str = "Follow terrain"
    smoothing: float = 200.0
    end_height: float = 0.0
    carve: float = 0.0
    texture: bool = False
    texture_slot: int | None = None
    texture_width: float = 100.0
    track: str = "None"
    passability: str = "Off"
    side: str = "Left"
    height: float = 100.0
    face_width: float = 40.0
    top_width: float = 200.0
    impassable: bool = False

    def problems(self) -> tuple[str, ...]:
        """Why an Apply would be refused, in order; empty when valid."""
        found = []
        corridor = self.kind == "Corridor"
        if corridor and self.passability == "River rule" and self.track != "River track":
            found.append("The river rule needs a River track")
        if corridor and self.texture and self.texture_slot is None:
            found.append("Choose a texture slot")
        if not corridor and self.height == 0:
            found.append("Cliff height must not be 0")
        for name, (label, lo, hi) in RANGES.items():
            value = getattr(self, name)
            if not (math.isfinite(value) and lo <= value <= hi):
                found.append(f"{label} must be between {lo:g} and {hi:g}")
        return tuple(found)


@dataclass(frozen=True)
class OrganicRecipe(Recipe):
    """Agent-only path variation; editor Recipe fields and defaults stay unchanged."""
    width_variation: float = 0.0
    edge_roughness: float = 0.0
    seed: int = 0


CORRIDOR_KIND = "Corridor"
RIVER_TRACK = "River track"


def is_land_route(recipe: Recipe) -> bool:
    """A road units travel on: a corridor graded at the ground (no carve), not a river. A River recipe on an arid
    planet keeps its carve with track None (a dry canyon), so the track alone counted canyons as roads (an earlier desert test:
    "a stored route climbs 76.7 degrees" up a canyon wall)."""
    return recipe.kind == CORRIDOR_KIND and recipe.track != RIVER_TRACK and recipe.carve == 0


# field: (label, lo, hi). The Descend end height is a world height, bounded
# by the map's range in the controller.
RANGES = {
    "width": ("Width", 20.0, 2000.0),
    "bank": ("Bank falloff", 0.0, 1000.0),
    "smoothing": ("Smoothing", 20.0, 5000.0),
    "carve": ("Carve depth", 0.0, 1000.0),
    "texture_width": ("Texture width", 20.0, 2000.0),
    "height": ("Height", -5000.0, 5000.0),
    "face_width": ("Face width", 20.0, 60.0),
    "top_width": ("Top width", 0.0, 5000.0),
}

CHOICES = {"kind": KINDS, "grade": GRADES, "track": TRACKS, "passability": PASSABILITY, "side": SIDES}

# A preset never sets the texture slot or the Descend end height: they
# belong to the map.
PRESETS: dict[str, Recipe] = {
    "Road": Recipe(width=120.0, bank=60.0, grade="Follow terrain", smoothing=300.0, carve=0.0,
                   texture=True, texture_width=100.0),
    "Dirt road": Recipe(width=80.0, bank=40.0, grade="Follow terrain", smoothing=150.0, carve=0.0,
                        texture=True, texture_width=70.0),
    "River": Recipe(width=160.0, bank=80.0, grade="Descend", carve=30.0, texture=True,
                    texture_width=200.0, track="River track", passability="River rule"),
    "Path carve": Recipe(width=120.0, bank=40.0, grade="Follow terrain", smoothing=200.0,
                         carve=40.0),
    "Cliff": Recipe(kind="Cliff", side="Left", height=100.0, face_width=40.0, top_width=200.0,
                    bank=60.0, impassable=True),
}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def recipe_to_json(recipe: Recipe) -> dict:
    return {f.name: getattr(recipe, f.name) for f in fields(recipe)}


ORGANIC_FIELDS = ("width_variation", "edge_roughness", "seed")


def recipe_from_json(data) -> Recipe | None:
    """The recipe, missing fields at their defaults; None for anything else
    than a dict, a wrong type or a choice outside its list."""
    if not isinstance(data, dict):
        return None
    values = {}
    recipe_type: type[Recipe] = OrganicRecipe if any(key in data for key in ORGANIC_FIELDS) else Recipe
    for f in fields(recipe_type):
        if f.name not in data:
            continue
        value = data[f.name]
        if f.name in CHOICES:
            if not isinstance(value, str) or value not in CHOICES[f.name]:
                return None
        elif f.name in ("texture", "impassable"):
            if not isinstance(value, bool):
                return None
        elif f.name == "seed":
            if not isinstance(value, int) or isinstance(value, bool):
                return None
        elif f.name in ("width_variation", "edge_roughness"):
            if not _number(value) or not 0 <= value <= 1:
                return None
        elif f.name == "texture_slot":
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                return None
        else:
            if not _number(value):
                return None
            value = float(value)
        values[f.name] = value
    return recipe_type(**values)


# -- curve and field ----------------------------------------------------------------

def _empty_curve():
    return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)


def _positions(total, step):
    """Arc positions every ``step`` from 0, ending exactly on ``total``."""
    s = np.arange(0.0, total - 1e-6, step)
    if not len(s):
        s = np.zeros(1)
    return np.append(s, total)


def curve_of(points) -> tuple[np.ndarray, np.ndarray]:
    """(curve (n, 2), arc (n,)): the spline through ``points`` resampled
    every ``STEP`` units of arc, its first and last points exact. Two empty
    arrays under two distinct points."""
    control = splines._distinct(points)
    if len(control) < 2 or not np.isfinite(control).all():
        return _empty_curve()
    dense = splines.catmull_rom(control, splines.SAMPLES)
    darc = splines._arc(dense)
    total = float(darc[-1])
    if total <= 1e-9:
        return _empty_curve()
    arc = _positions(total, STEP)
    curve = np.stack((np.interp(arc, darc, dense[:, 0]), np.interp(arc, darc, dense[:, 1])), axis=1)
    curve[0], curve[-1] = control[0], control[-1]
    return curve, arc


@dataclass(frozen=True, eq=False)
class PathField:
    """Over the vertex window ``rows, cols``: the distance to the nearest
    point of the curve, that point's arc position, the side of travel
    (+1 left, -1 right, 0 on the curve) and whether the vertex is inside
    the path's reach (square ends)."""
    rows: slice
    cols: slice
    distance: np.ndarray
    along: np.ndarray
    side: np.ndarray
    inside: np.ndarray


def path_field(curve, arc, shape, reach) -> PathField | None:
    """The field of ``curve`` out to ``reach``; None when no vertex is inside.

    Each segment is measured over its own box grown by ``reach``; the
    nearest segment wins, the lower index on a tie. A vertex beyond the
    first or last point along the curve is outside, as ``ramp_window``
    zeroes past its ends. The window is trimmed to the inside vertices."""
    curve = np.asarray(curve, dtype=np.float64)
    if len(curve) < 2 or not math.isfinite(reach) or reach < 0:
        return None
    xs, ys = curve[:, 0], curve[:, 1]
    box = shaping._box(xs.min() - reach, xs.max() + reach, ys.min() - reach, ys.max() + reach, shape)
    if box is None:
        return None
    rows, cols = box
    size = (rows.stop - rows.start, cols.stop - cols.start)
    distance = np.full(size, np.inf)
    along = np.zeros(size)
    side = np.zeros(size, dtype=np.int8)
    beyond = np.zeros(size, dtype=bool)
    last = len(curve) - 2
    for k in range(last + 1):
        (ax, ay), (bx, by) = curve[k], curve[k + 1]
        dx, dy = bx - ax, by - ay
        span = dx * dx + dy * dy
        if span <= 0:
            continue
        local = shaping._box(min(ax, bx) - reach, max(ax, bx) + reach,
                             min(ay, by) - reach, max(ay, by) + reach, shape)
        if local is None:
            continue
        lr, lc = local
        x, y = shaping._grid(lr, lc)
        tu = ((x - ax) * dx + (y - ay) * dy) / span
        t = np.clip(tu, 0.0, 1.0)
        d = np.hypot(x - (ax + t * dx), y - (ay + t * dy))
        at = (slice(lr.start - rows.start, lr.stop - rows.start),
              slice(lc.start - cols.start, lc.stop - cols.start))
        better = d < distance[at]
        if not better.any():
            continue
        cross = dx * (y - ay) - dy * (x - ax)
        out = np.zeros(d.shape, dtype=bool)
        if k == 0:
            out |= tu < -1e-9
        if k == last:
            out |= tu > 1 + 1e-9
        distance[at] = np.where(better, d, distance[at])
        along[at] = np.where(better, arc[k] + t * math.sqrt(span), along[at])
        # On the curve (within float noise) a vertex is on neither side.
        sign = np.where(d <= 1e-6, 0, np.sign(cross)).astype(np.int8)
        side[at] = np.where(better, sign, side[at])
        beyond[at] = np.where(better, out, beyond[at])
    inside = (distance <= reach) & ~beyond
    if not inside.any():
        return None
    r = np.flatnonzero(inside.any(axis=1))
    c = np.flatnonzero(inside.any(axis=0))
    r0, r1, c0, c1 = int(r[0]), int(r[-1]) + 1, int(c[0]), int(c[-1]) + 1
    trim = (slice(r0, r1), slice(c0, c1))
    return PathField(slice(rows.start + r0, rows.start + r1), slice(cols.start + c0, cols.start + c1),
                     distance[trim], along[trim], side[trim], inside[trim])


def corridor_reach(recipe: Recipe) -> float:
    variation_ratio: float = getattr(recipe, "width_variation", 0.0)
    roughness_ratio: float = getattr(recipe, "edge_roughness", 0.0)
    texture_reach_world: float = recipe.texture_width * DIAMETER_TO_RADIUS_RATIO * (1 + roughness_ratio) if recipe.texture else 0.0
    return max(recipe.width * DIAMETER_TO_RADIUS_RATIO + recipe.bank, texture_reach_world) * (1 + variation_ratio)


def cliff_reach(recipe: Recipe) -> float:
    return recipe.face_width + recipe.top_width + recipe.bank


def reach_of(recipe: Recipe) -> float:
    return cliff_reach(recipe) if recipe.kind == "Cliff" else corridor_reach(recipe)


# -- corridor -----------------------------------------------------------------------

def centreline(curve, arc, world, recipe: Recipe) -> np.ndarray:
    """World heights along the curve for the recipe's grade (before carve)."""
    samples = np.asarray(sample_heights(world, curve[:, 0], curve[:, 1]), dtype=np.float64)
    if recipe.grade == "Flatten across" or len(samples) < 2:
        return samples
    if recipe.grade == "Descend":
        return samples[0] + (float(recipe.end_height) - samples[0]) * (arc / arc[-1])
    count = max(1, round(recipe.smoothing / STEP))
    half = count // 2
    n = len(samples)
    total = np.concatenate(([0.0], np.cumsum(samples)))
    index = np.arange(n)
    lo, hi = np.maximum(index - half, 0), np.minimum(index + half + 1, n)
    return (total[hi] - total[lo]) / (hi - lo)


@dataclass(frozen=True, eq=False)
class CorridorPlan:
    window: shaping.Window
    texture: np.ndarray
    water: np.ndarray


def corridor(field: PathField, world, recipe: Recipe, centre, arc) -> CorridorPlan:
    """The bed at ``centre - carve`` over the width, the bank falloff beyond;
    the texture band and the water bed as masks over the field's window."""
    # Local import: terrain_noise imports this module at load time.
    from . import terrain_noise
    variation_ratio: float = getattr(recipe, "width_variation", 0.0)
    roughness_ratio: float = getattr(recipe, "edge_roughness", 0.0)
    seed: int = int(getattr(recipe, "seed", 0))
    width_ratio: np.ndarray = terrain_noise.width_factors(field.along, recipe.width, variation_ratio, seed)
    g = np.interp(field.along, arc, centre)
    target = g - recipe.carve
    weight = np.where(field.inside,
                      shaping._smoothstep_falloff(field.distance - recipe.width * width_ratio * DIAMETER_TO_RADIUS_RATIO, recipe.bank), 0.0)
    if recipe.texture:
        texture_radius_world: np.ndarray = recipe.texture_width * width_ratio * DIAMETER_TO_RADIUS_RATIO
        if roughness_ratio:
            grid_x: np.ndarray
            grid_y: np.ndarray
            grid_x, grid_y = shaping._grid(field.rows, field.cols)
            noise: np.ndarray = terrain_noise.fbm(grid_x / recipe.width, grid_y / recipe.width, seed)
            texture_radius_world *= 1 + roughness_ratio * noise
        if roughness_ratio:
            feather_world: np.ndarray = shaping.CELL * (1 + roughness_ratio * noise)
            coverage: np.ndarray = np.clip((texture_radius_world - field.distance) / feather_world, 0, 1)
            draws: np.ndarray = np.random.default_rng(seed & terrain_noise.HASH_MASK).random(field.inside.shape)
            texture = field.inside & (draws < coverage)
        else:
            texture = field.inside & (field.distance <= texture_radius_world)
    else:
        texture = np.zeros(field.inside.shape, dtype=bool)
    if recipe.passability == "Water in the bed":
        water = field.inside & (field.distance <= recipe.width * width_ratio * DIAMETER_TO_RADIUS_RATIO)
    else:
        water = np.zeros(field.inside.shape, dtype=bool)
    window = shaping.Window(field.rows, field.cols, weight.astype(np.float32),
                            np.asarray(target, dtype=np.float64))
    return CorridorPlan(window, texture, water)


# -- cliff --------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class CliffPlan:
    window: shaping.Window
    face: np.ndarray


def cliff_profile(d, recipe: Recipe):
    """0 at the curve rising linearly to 1 over the face, 1 over the top, then
    the bank falloff back to 0."""
    fw, top = recipe.face_width, recipe.top_width
    return np.where(d <= fw, d / fw,
                    np.where(d <= fw + top, 1.0, shaping._smoothstep_falloff(d - fw - top, recipe.bank)))


def cliff(field: PathField, world, recipe: Recipe) -> CliffPlan:
    """One side (Left or Right of travel) raised, or lowered for a negative
    height, by the profile; the curve and the other side untouched."""
    raised = field.inside & (field.side == (1 if recipe.side == "Left" else -1))
    d = field.distance
    profile = np.where(raised, cliff_profile(np.where(raised, d, 0.0), recipe), 0.0)
    base = np.asarray(world, dtype=np.float64)[field.rows, field.cols]
    target = base + recipe.height * profile
    weight = (raised & (profile > 0)).astype(np.float32)
    face = raised & (d <= recipe.face_width)
    return CliffPlan(shaping.Window(field.rows, field.cols, weight, target), face)


# -- tracks and overlay -------------------------------------------------------------

def _at(curve, arc, s):
    return np.stack((np.interp(s, arc, curve[:, 0]), np.interp(s, arc, curve[:, 1])), axis=1)


def track_points(curve, arc, step=TRACK_STEP) -> tuple[tuple[float, float], ...]:
    """The curve every ``step`` units of arc plus the end; a path under two
    steps long gives its start, arc midpoint and end."""
    if len(curve) < 2:
        return ()
    total = float(arc[-1])
    if total < 2 * step:
        s = np.array((0.0, total / 2, total))
    else:
        s = _positions(total, step)
    return tuple((float(x), float(y)) for x, y in _at(curve, arc, s))


def offset_polyline(curve, distance) -> np.ndarray:
    """``curve`` moved ``distance`` along each point's averaged left normal."""
    curve = np.asarray(curve, dtype=np.float64)
    if len(curve) < 2:
        return curve.copy()
    tangent = np.diff(curve, axis=0)
    length = np.hypot(tangent[:, 0], tangent[:, 1])
    unit = np.divide(tangent, length[:, None], out=np.zeros_like(tangent), where=length[:, None] > 0)
    normal = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    point_normal = np.zeros_like(curve)
    point_normal[:-1] += normal
    point_normal[1:] += normal
    size = np.hypot(point_normal[:, 0], point_normal[:, 1])
    point_normal = np.divide(point_normal, size[:, None], out=np.zeros_like(point_normal),
                             where=size[:, None] > 0)
    return curve + point_normal * float(distance)


@dataclass(frozen=True, eq=False)
class PathOverlay:
    """A path as the views draw it (world units): the handles, the curve,
    the recipe's edges and whether the path is a pending (unstored) one.
    Equality is identity, so a view redraws only for a new overlay."""
    points: tuple
    curve: np.ndarray
    edges: tuple
    pending: bool


def overlay(points, recipe: Recipe, pending) -> PathOverlay | None:
    points = tuple((float(x), float(y)) for x, y in points)
    if len(points) < 2:
        return None
    curve, _ = curve_of(points)
    if recipe.kind == "Cliff":
        sign = 1.0 if recipe.side == "Left" else -1.0
        distances = (sign * recipe.face_width, sign * (recipe.face_width + recipe.top_width))
    else:
        half = recipe.width / 2
        distances = (-half - recipe.bank, -half, half, half + recipe.bank)
    edges = tuple(offset_polyline(curve, d) for d in distances) if len(curve) else ()
    return PathOverlay(points, curve, edges, bool(pending))


# -- the apply record ---------------------------------------------------------------

PLANE_DTYPES = {"heights": "<i2", "layers": "u1", "passability": "<u2"}


@dataclass(frozen=True)
class TrackRef:
    """The track an apply created: its index then, a fingerprint of its
    decoded fields, and the SHA-256 of its complete raw record bytes (None
    in records written before the raw hash, or without raw access: such a
    track is never deleted)."""
    index: int
    fingerprint: str
    raw: str | None = None


def track_fingerprint(info) -> str:
    """SHA-256 hex of a ``features.TrackInfo``'s texture, points, widths and
    properties."""
    text = json.dumps([info.texture, info.points, info.widths, info.properties], default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_track(tracks, ref: TrackRef) -> int | None:
    """The recorded index, only when it is provably the path's track: the
    track there has the recorded raw record bytes (and decoded fields), and
    no other track has identical bytes. Else None (no raw proof, moved,
    changed, removed or duplicated: never guess), and the old track is left
    in place."""
    if ref.raw is None or not 0 <= ref.index < len(tracks):
        return None
    raws = [getattr(info, "raw_sha256", None) for info in tracks]
    if raws[ref.index] != ref.raw or track_fingerprint(tracks[ref.index]) != ref.fingerprint:
        return None
    return ref.index if raws.count(ref.raw) == 1 else None


@dataclass(frozen=True)
class ApplyRecord:
    """What an Apply wrote: the grid shape, the sorted flat vertex indices
    (uint32 LE) and, per plane, the values there before and after."""
    shape: tuple[int, int]
    index: bytes
    before: tuple[tuple[str, bytes], ...]
    after: tuple[tuple[str, bytes], ...]
    track: TrackRef | None = None


def make_record(shape, index, before, after, track) -> ApplyRecord:
    """``before`` and ``after`` map a plane name to its values at ``index``."""
    index = np.asarray(index, dtype="<u4")
    names = [name for name in PLANE_DTYPES if name in before and name in after]
    return ApplyRecord((int(shape[0]), int(shape[1])), index.tobytes(),
                       tuple((n, np.asarray(before[n], dtype=PLANE_DTYPES[n]).tobytes()) for n in names),
                       tuple((n, np.asarray(after[n], dtype=PLANE_DTYPES[n]).tobytes()) for n in names),
                       track)


def record_complete(record: ApplyRecord) -> bool:
    """True when ``record`` holds every plane. An apply always records all
    three (entries an earlier recipe wrote are carried, whatever the latest
    recipe paints), so a record missing one cannot restore what was written
    and a re-apply could carve twice: such a record is held, as an
    unreadable one is."""
    have = {name for name, _ in record.before} & {name for name, _ in record.after}
    return set(PLANE_DTYPES) <= have


def record_arrays(record: ApplyRecord):
    """(flat indices, {plane: (before, after)})."""
    index = np.frombuffer(record.index, dtype="<u4").astype(np.intp)
    after = dict(record.after)
    return index, {name: (np.frombuffer(raw, dtype=PLANE_DTYPES[name]),
                          np.frombuffer(after[name], dtype=PLANE_DTYPES[name]))
                   for name, raw in record.before}


def _pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 6)).decode("ascii")


def _unpack(text):
    if not isinstance(text, str):
        raise ValueError("not a string")
    return zlib.decompress(base64.b64decode(text.encode("ascii"), validate=True))


def record_to_json(record: ApplyRecord) -> dict:
    after = dict(record.after)
    track = record.track
    return {"shape": list(record.shape), "index": _pack(record.index),
            "planes": {name: [_pack(raw), _pack(after[name])] for name, raw in record.before},
            "track": None if track is None else {"index": track.index, "fingerprint": track.fingerprint,
                                                 **({} if track.raw is None else {"raw": track.raw})}}


def _int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def record_from_json(data) -> ApplyRecord | None:
    """The record, or None for any bad type, encoding or length."""
    try:
        if not isinstance(data, dict):
            return None
        shape = data.get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or not all(_int(v) and v > 0 for v in shape):
            return None
        index = _unpack(data.get("index"))
        if len(index) % 4:
            return None
        flat = np.frombuffer(index, dtype="<u4")
        count = len(flat)
        if count and (int(flat.max()) >= shape[0] * shape[1] or (np.diff(flat.astype(np.int64)) <= 0).any()):
            return None
        planes = data.get("planes")
        if not isinstance(planes, dict) or not planes or set(planes) - set(PLANE_DTYPES):
            return None
        before, after = [], []
        for name in PLANE_DTYPES:
            if name not in planes:
                continue
            pair = planes[name]
            if not isinstance(pair, list) or len(pair) != 2:
                return None
            size = count * np.dtype(PLANE_DTYPES[name]).itemsize
            old, new = _unpack(pair[0]), _unpack(pair[1])
            if len(old) != size or len(new) != size:
                return None
            before.append((name, old))
            after.append((name, new))
        track = data.get("track")
        if track is not None:
            if (not isinstance(track, dict) or not _int(track.get("index"))
                    or not isinstance(track.get("fingerprint"), str)):
                return None
            raw = track.get("raw")
            if raw is not None and not isinstance(raw, str):
                return None
            track = TrackRef(track["index"], track["fingerprint"], raw)
        return ApplyRecord((shape[0], shape[1]), index, tuple(before), tuple(after), track)
    except (ValueError, TypeError, UnicodeEncodeError, zlib.error):
        return None


@dataclass(frozen=True)
class StoredPath:
    name: str
    points: tuple[tuple[float, float], ...]
    recipe: Recipe
    record: ApplyRecord | None = None
    # (key, json.dumps(value, sort_keys=True)) for item keys this build does
    # not know, kept and written back as the sidecar keeps its own.
    extra: tuple[tuple[str, str], ...] = ()
    # Unknown means don't touch: an apply record this build cannot read, and
    # a recipe holding a value it does not know (a newer choice, say), kept
    # verbatim (json.dumps(value, sort_keys=True)) and written back unchanged.
    # Either makes the path not applicable (``held``).
    raw_record: str | None = None
    raw_recipe: str | None = None
    # The loaded record's JSON exactly as read (unknown record and track
    # fields included); written back while ``record`` is still that record.
    record_source: str | None = dataclass_field(default=None, compare=False)
    # Recipe keys this build does not know, as ``extra``; written back.
    recipe_extra: tuple[tuple[str, str], ...] = ()
    # Held is sticky and persisted: the reason, written into the item as
    # "held" and read back whatever the record looks like then. Only
    # deleting the path clears it; transforms leave a held path's record and
    # recipe JSON as they are.
    hold: str | None = None
    # The loaded "held" marker's JSON exactly as read (null, text, anything),
    # written back as it was; None when this build set the hold.
    hold_source: str | None = None
    # The loaded recipe's JSON exactly as read (not compared): a path held
    # later (a record that does not fit the grid) keeps it verbatim.
    recipe_source: str | None = dataclass_field(default=None, compare=False)
    # The loaded item's JSON (not compared): a held item writes its name,
    # points and key layout back as loaded while they are unchanged.
    item_source: str | None = dataclass_field(default=None, compare=False)

    def held(self) -> str | None:
        """Why this path cannot be applied, else None."""
        reason = self.hold_reason()
        return None if reason is None else f"{self.name} is held: {reason}"

    def hold_reason(self) -> str | None:
        if self.hold is not None:
            return self.hold
        if self.raw_record is not None:
            return HOLD_RECORD
        if self.raw_recipe is not None:
            return HOLD_RECIPE
        return None


HOLD_RECORD = "its last apply record is unreadable or incomplete, so a re-apply could carve twice"
HOLD_RECIPE = "its recipe holds values this TED-Edit does not know"
HOLD_GRID = "its last apply record does not fit the map's size, so a re-apply could carve twice"
HOLD_UNKNOWN = "an earlier TED-Edit held it"

ITEM_KEYS = ("name", "points", "recipe", "record", "held")


def _dumps(value) -> str:
    return json.dumps(value, sort_keys=True)


def distinct_points(points) -> int:
    return len(set(points))


def path_to_json(path: StoredPath) -> dict:
    if path.raw_recipe is not None:
        recipe = json.loads(path.raw_recipe)
    else:
        recipe = recipe_to_json(path.recipe)
        for key, text in path.recipe_extra:
            recipe[key] = json.loads(text)
    if path.record is not None:
        record = _source_of(path)
        if record is None:
            record = record_to_json(path.record)
    else:
        record = None if path.raw_record is None else json.loads(path.raw_record)
    data = {"name": path.name, "points": [[x, y] for x, y in path.points], "recipe": recipe, "record": record}
    reason = path.hold_reason()
    if reason is not None:
        data["held"] = json.loads(path.hold_source) if path.hold_source is not None else reason
    for key, text in path.extra:
        data[key] = json.loads(text)
    if reason is not None and path.item_source is not None:
        data = _as_loaded(path, data, json.loads(path.item_source))
    return data


def _as_loaded(path: StoredPath, data: dict, loaded: dict) -> dict:
    """A held item's JSON with the loaded values of its unchanged name and
    points (integers stay integers) and without keys it did not have."""
    if loaded.get("name") == path.name:
        data["name"] = loaded["name"]
    try:
        same = [tuple(float(v) for v in point) for point in loaded.get("points")] == list(path.points)
    except (TypeError, ValueError):
        same = False
    if same:
        data["points"] = loaded["points"]
    if "record" not in loaded and data.get("record") is None:
        del data["record"]
    order = [key for key in loaded if key in data] + [key for key in data if key not in loaded]
    return {key: data[key] for key in order}


def path_from_json(data) -> tuple[StoredPath | None, str | None]:
    """(path, reason): reason "path" when the item is dropped, "record" when
    its apply record is unreadable (kept verbatim; the path is held), "held"
    when the item carries the held marker (its record kept verbatim, held
    whatever it looks like now)."""
    if not isinstance(data, dict):
        return None, "path"
    name, raw = data.get("name"), data.get("points")
    if not isinstance(name, str) or not name.strip() or not isinstance(raw, list):
        return None, "path"
    points = []
    for point in raw:
        if not isinstance(point, list) or len(point) != 2 or not all(_number(v) for v in point):
            return None, "path"
        points.append((float(point[0]), float(point[1])))
    if distinct_points(points) < 2:
        return None, "path"
    raw = data.get("recipe")
    if not isinstance(raw, dict):
        return None, "path"
    # Each known field read alone: a value this build does not know holds the
    # whole recipe verbatim (the field shows its default); unknown keys are kept.
    known = {f.name for f in fields(OrganicRecipe)}
    values, held = {}, False
    for key in known & set(raw):
        one = recipe_from_json({key: raw[key]})
        if one is None:
            held = True
        else:
            values[key] = getattr(one, key)
    recipe_type: type[Recipe] = OrganicRecipe if any(key in values for key in ORGANIC_FIELDS) else Recipe
    recipe = recipe_type(**values)
    recipe_extra = tuple(sorted((key, _dumps(value)) for key, value in raw.items() if key not in known))
    record, raw_record, record_source, reason = None, None, None, None
    hold, hold_source = None, None
    if "held" in data:
        # The key's presence holds, whatever its value (null included).
        marker = data["held"]
        hold = marker if isinstance(marker, str) and marker.strip() else HOLD_UNKNOWN
        hold_source = _dumps(marker)
        reason = "held"
        if data.get("record") is not None:
            raw_record = _dumps(data["record"])
    elif data.get("record") is not None:
        record = record_from_json(data["record"])
        if record is not None and not record_complete(record):
            record = None       # a plane is missing
        if record is None:
            raw_record, reason, hold = _dumps(data["record"]), "record", HOLD_RECORD
        else:
            record_source = _dumps(data["record"])
    if hold is None and held:
        hold = HOLD_RECIPE
    extra = tuple(sorted((key, _dumps(value)) for key, value in data.items() if key not in ITEM_KEYS))
    # A held path keeps its recipe JSON verbatim, whatever the reason.
    keep = hold is not None
    return StoredPath(name, tuple(points), recipe, record, extra, raw_record=raw_record,
                      raw_recipe=_dumps(raw) if keep else None, recipe_extra=() if keep else recipe_extra,
                      record_source=record_source, hold=hold, hold_source=hold_source,
                      recipe_source=_dumps(raw), item_source=json.dumps(data)), reason


def _source_of(path: StoredPath):
    """The loaded record's JSON value when ``path.record`` is still the
    record it decodes to, else None."""
    if path.record is None or path.record_source is None:
        return None
    value = json.loads(path.record_source)
    return value if record_from_json(value) == path.record else None


HOLD_SAVING = "its record was held while its map was being saved, so a re-apply could carve twice"
HOLD_RECOVERED = "its map was recovered without its sidecar, so its record may not belong to this terrain"
HOLD_REPLACED = "its map was replaced by a save from another map, so its record no longer belongs to it"


def hold_record(path: StoredPath, reason: str = HOLD_GRID) -> StoredPath:
    """``path`` held for a record that does not fit the map: the record's
    JSON exactly as loaded when there is one, never a rebuild from the
    parsed fields, and the sticky marker."""
    if path.record is None:
        return path
    source = _source_of(path)
    text = _dumps(source) if source is not None else _dumps(record_to_json(path.record))
    return replace(path, record=None, raw_record=text, record_source=None, hold=path.hold or reason,
                   raw_recipe=path.raw_recipe or _recipe_text(path))


def _recipe_text(path: StoredPath) -> str:
    """The recipe's JSON: as loaded while the recipe is still that one,
    else as this build writes it (with its unknown keys)."""
    if path.recipe_source is not None:
        loaded, _ = path_from_json({"name": "x", "points": [[0, 0], [1, 0]], "recipe": json.loads(path.recipe_source)})
        if loaded is not None and loaded.recipe == path.recipe and loaded.recipe_extra == path.recipe_extra:
            return path.recipe_source
    recipe = recipe_to_json(path.recipe)
    for key, text in path.recipe_extra:
        recipe[key] = json.loads(text)
    return _dumps(recipe)


# -- the restore rule ---------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Restored:
    kept: dict            # plane -> flat indices edited since the record (not restored, not rewritten)
    kept_vertices: int
    protected_kept: int
    box: tuple[slice, slice] | None
    stale: bool
    # plane -> (flat indices, before, after): the record's entries not put
    # back (edited since, or protected). The next record carries them, so a
    # kept vertex stays kept and a protected one restores once unprotected.
    carry: dict


def restore(base, record: ApplyRecord, protected) -> Restored:
    """Put "before" back on every record vertex whose current value still
    equals "after", per plane, in the full-plane copies ``base``; keep the
    vertices edited since and leave protected ones alone. A record of
    another grid size restores nothing."""
    shape = base["heights"].shape
    if tuple(record.shape) != tuple(shape):
        return Restored({}, 0, 0, None, True, {})
    index, planes = record_arrays(record)
    if protected is not None:
        guarded = np.asarray(protected).reshape(-1)[index]
    else:
        guarded = np.zeros(len(index), dtype=bool)
    kept, carry, edited_any = {}, {}, np.zeros(len(index), dtype=bool)
    for name, (before, after) in planes.items():
        plane = base.get(name)
        if plane is None:
            continue
        flat = plane.reshape(-1)
        same = flat[index] == after
        put = same & ~guarded
        flat[index[put]] = before[put]
        edited = ~same & ~guarded
        kept[name] = index[edited]
        edited_any |= edited
        left = ~put
        if left.any():
            carry[name] = (index[left], before[left].copy(), after[left].copy())
    box = None
    if len(index):
        width = shape[1]
        iy, ix = index // width, index % width
        box = (slice(int(iy.min()), int(iy.max()) + 1), slice(int(ix.min()), int(ix.max()) + 1))
    return Restored(kept, int(edited_any.sum()), int(guarded.sum()), box, False, carry)
