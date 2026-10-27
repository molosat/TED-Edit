"""The per-map editor sidecar ``<map>.tededit.json`` (P8-D4), Qt-free.

Editor-only data beside the map: the game never reads it and Test in game
never copies it. M1 holds the protect regions; top-level keys this build
does not know are kept and written back, so a later milestone's data
survives a save from this one. A file that cannot be read is ignored with
a message; the map always wins.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

FORMAT = 1
CELL = 20.0
SUFFIX = ".tededit.json"


@dataclass(frozen=True)
class ProtectRegion:
    name: str
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Sidecar:
    protect: tuple[ProtectRegion, ...] = ()
    # (key, json.dumps(value, sort_keys=True)) for keys this build does not
    # know, sorted by key, so the value stays hashable and comparable.
    extra: tuple[tuple[str, str], ...] = ()

    @property
    def empty(self) -> bool:
        return not self.protect and not self.extra


def path_for(map_path) -> Path:
    """``Foo.ted`` -> ``Foo.tededit.json`` beside it (P8-Q1)."""
    return Path(map_path).with_suffix(SUFFIX)


def to_json(sidecar: Sidecar) -> dict:
    data = {"format": FORMAT,
            "protect": [{"name": region.name, "polygon": [[x, y] for x, y in region.polygon]}
                        for region in sidecar.protect]}
    for key, text in sidecar.extra:
        data[key] = json.loads(text)
    return data


def _distinct_count(points):
    return len(set(points))


def _region(entry):
    """A ProtectRegion from one JSON entry, or None when it is unusable."""
    if not isinstance(entry, dict):
        return None
    name, polygon = entry.get("name", ""), entry.get("polygon")
    if not isinstance(name, str) or not isinstance(polygon, list):
        return None
    points = []
    for point in polygon:
        if (not isinstance(point, (list, tuple)) or len(point) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in point)):
            return None
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        points.append((x, y))
    if _distinct_count(points) < 3:
        return None
    return ProtectRegion(name, tuple(points))


def _extra(data):
    return tuple(sorted((key, json.dumps(value, sort_keys=True))
                        for key, value in data.items() if key not in ("format", "protect")))


def from_json(data) -> tuple[Sidecar, tuple[str, ...]]:
    """(sidecar, reasons) from a decoded JSON value; bad entries are dropped
    with one reason, an unreadable value gives an empty sidecar."""
    if not isinstance(data, dict):
        return Sidecar(), ("not a JSON object",)
    version = data.get("format", FORMAT)
    if not isinstance(version, int) or isinstance(version, bool):
        return Sidecar(), ("its format is not a number",)
    if version > FORMAT:
        # Not read; its unknown keys are kept should the user change the
        # sidecar, so they survive the rewrite.
        return Sidecar(extra=_extra(data)), (f"format {version} is newer than this editor reads",)
    entries = data.get("protect", [])
    if not isinstance(entries, list):
        return Sidecar(extra=_extra(data)), ("its protect regions are not a list",)
    regions = tuple(region for entry in entries if (region := _region(entry)) is not None)
    reasons = ()
    dropped = len(entries) - len(regions)
    if dropped:
        reasons = (f"{dropped} unreadable protect region{'s' if dropped != 1 else ''} dropped",)
    return Sidecar(regions, _extra(data)), reasons


def read(path) -> tuple[Sidecar, tuple[str, ...]]:
    """The sidecar at ``path`` and its messages; a missing file is empty and silent."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Sidecar(), ()
    except (OSError, UnicodeDecodeError) as exc:
        return Sidecar(), (f"Sidecar {path.name} ignored: {exc}",)
    try:
        data = json.loads(text)
    except ValueError:
        return Sidecar(), (f"Sidecar {path.name} ignored: not valid JSON",)
    sidecar, reasons = from_json(data)
    return sidecar, tuple(f"Sidecar {path.name}{'' if reason.endswith('dropped') else ' ignored'}: {reason}"
                          for reason in reasons)


def write(path, sidecar: Sidecar) -> None:
    """Write atomically: ``<name>.part``, flush, fsync, replace."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    try:
        with open(part, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(to_json(sidecar), stream, indent=1)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _extent(shape):
    height, width = shape
    return (width - 1) * CELL, (height - 1) * CELL


def validate(sidecar: Sidecar, shape) -> tuple[Sidecar, tuple[str, ...]]:
    """Drop regions with under three distinct finite points or wholly
    outside the world extent [0, (w-1)*20] x [0, (h-1)*20]."""
    xmax, ymax = _extent(shape)
    kept, degenerate, outside = [], 0, 0
    for region in sidecar.protect:
        points = region.polygon
        if (_distinct_count(points) < 3
                or not all(math.isfinite(x) and math.isfinite(y) for x, y in points)):
            degenerate += 1
            continue
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        if max(xs) < 0 or min(xs) > xmax or max(ys) < 0 or min(ys) > ymax:
            outside += 1
            continue
        kept.append(region)
    messages = []
    if outside:
        messages.append(f"{outside} protect region{'s' if outside != 1 else ''} outside the map dropped")
    if degenerate:
        messages.append(f"{degenerate} protect region{'s' if degenerate != 1 else ''} "
                        "with fewer than three corners dropped")
    if not messages:
        return sidecar, ()
    return Sidecar(tuple(kept), sidecar.extra), tuple(messages)


def remap_objects(sidecar: Sidecar, mapping) -> Sidecar:
    """The sidecar with its object memberships moved from each old id of
    ``mapping`` to the new one (Replace type, P8-D3). M3's sidecar holds no
    object ids (protect regions are polygons, unknown keys stay as they
    are), so it is returned unchanged; M5 remaps the group and layer
    memberships here."""
    return sidecar


def rotate_point(x, y, cx, c, s):
    """The kernel's object rotation (ted_rotate._rotate_xy) in float64."""
    dx, dy = x - cx, y - cx
    return dx * c - dy * s + cx, dx * s + dy * c + cx


def transform(sidecar: Sidecar, kind, *, dx=0, dy=0, angle=0.0, old_shape, new_shape
              ) -> tuple[Sidecar, tuple[str, ...]]:
    """The regions after a whole-map transform, validated on the new grid.

    Shift translates by (dx*20, dy*20) as objects move (no wrap); Rotate
    turns about the grid centre as the kernel turns objects; Resize and a
    height map load keep coordinates; the same-grid transforms keep all.
    """
    if not sidecar.protect:
        return sidecar, ()
    if kind == "shift":
        tx, ty = dx * CELL, dy * CELL
        def move(x, y):
            return x + tx, y + ty
    elif kind == "rotate":
        cx = old_shape[0] * CELL / 2
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        def move(x, y):
            return rotate_point(x, y, cx, c, s)
    else:
        return validate(sidecar, new_shape)
    moved = tuple(ProtectRegion(region.name, tuple(move(x, y) for x, y in region.polygon))
                  for region in sidecar.protect)
    return validate(Sidecar(moved, sidecar.extra), new_shape)
