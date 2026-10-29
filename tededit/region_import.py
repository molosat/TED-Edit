"""A rectangle of another map imported into this one (Phase 8 X7), Qt-free.

The source is opened in the background without writing its zone cache or
its sidecar (``read_source``), and copied into a ``SourceMap`` snapshot. The
plan (``plan_region``) judges everything against a ``TargetSnapshot`` taken
on the GUI thread: the rectangles, the seam, the texture slots (by name, else
a free slot, named in the same entry), the passability codes and the
objects to clone. ``MapDocument.import_region`` commits a plan as one entry.

Nothing is guessed: a used source slot without a name, a code the target
does not know, a height outside int16 or a rectangle off either grid refuses
the whole plan; an object whose record fails the template checks, or whose
position is not finite, is listed for the Skip-or-Cancel prompt.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import kernel

CELL = 20.0
PARTS = ("heights", "textures", "passability", "objects")
PART_LABELS = {"heights": "Heights", "textures": "Textures", "passability": "Passability", "objects": "Objects"}
# The readable layers each part needs (errors keys), on both maps.
PART_NEEDS = {"heights": ("height",), "textures": ("texture",), "passability": ("passability",),
              "objects": ("objects", "height")}
_PLANES = {"height": "heights", "texture": "layers", "passability": "passability"}
SEAMS = ("Match the border", "None")
LAND_ONLY = "Region import works between land maps only"
INT16 = (-32768, 32767)


class RegionRefused(ValueError):
    """The import cannot be planned; the text names why."""


@dataclass(frozen=True, eq=False)
class SourceObject:
    objectid: int
    type_crc: int
    name: str
    position: tuple
    rotation: tuple
    record_bytes: bytes
    team_entry: bool
    above: float          # z minus the source ground under it
    problem: str          # "" when it can be cloned


@dataclass(frozen=True, eq=False)
class SourceMap:
    path: Path
    sha256: str
    kind: str
    width: int
    height: int
    height_scale: float
    heights: np.ndarray | None
    layers: np.ndarray | None
    passability: np.ndarray | None
    layer_names: tuple
    errors: dict
    objects: tuple


@dataclass(frozen=True, eq=False)
class TargetSnapshot:
    path: Path | None
    kind: str
    width: int
    height: int
    height_scale: float
    heights: np.ndarray | None
    layers: np.ndarray | None
    passability: np.ndarray | None
    layer_names: tuple
    errors: dict
    known_codes: frozenset
    locked: frozenset
    objects_editable: bool
    editable: bool
    revision: int


@dataclass(frozen=True)
class RegionOptions:
    source_rect: tuple            # (x0, y0, w, h) in vertices
    target: tuple                 # (tx, ty) in vertices
    heights: bool = True
    textures: bool = True
    passability: bool = True
    objects: bool = True
    seam: str = "Match the border"


@dataclass(frozen=True, eq=False)
class RegionObject:
    source_id: int
    name: str
    x: float
    y: float
    above: float
    rotation: tuple
    record_bytes: bytes
    team_entry: bool


@dataclass(frozen=True, eq=False)
class RegionPlan:
    rows: slice
    cols: slice
    shape: tuple                  # the target grid the plan was made for
    revision: int
    heights: np.ndarray | None
    layers: np.ndarray | None
    passability: np.ndarray | None
    names_added: tuple            # ((slot, name), ...)
    objects: tuple                # RegionObject
    skipped: tuple                # text per object that cannot be cloned
    offset: float                 # world units added to the source heights
    source_sha256: str
    source_path: Path = field(default=None)


# -- the source ---------------------------------------------------------------

def type_names(provider):
    """The provider's name table copied on the GUI thread, in its lookup
    order (``TemplateProvider.type_name``): its {crc: name} map, then the
    names of its template index, the game's indexes and the game XML."""
    if provider is None:
        return {}
    names = list(provider.index.templates) if getattr(provider, "index", None) is not None else []
    for index in (getattr(provider, "game", None) or {}).values():
        names += list(index.templates)
    if getattr(provider, "xml", None) is not None:
        names += list(provider.xml.names)
    return dict(getattr(provider, "names", None) or {}), tuple(names)


def name_table(names):
    """{crc: upper-case name} from a {crc: name} map, or from ``type_names``'
    (map, names) pair (the CRCs of the names computed here, in the worker;
    an earlier source wins)."""
    if isinstance(names, dict):
        return {crc: name.upper() for crc, name in names.items()}
    mapping, listed = names
    table = {crc: name.upper() for crc, name in mapping.items()}
    crc32 = kernel.import_kernel_module("crc").eaw_crc32
    for name in listed:
        table.setdefault(crc32(name.upper()), name.upper())
    return table


def _object_problem(templates, name, kind, record_bytes, position):
    if not all(math.isfinite(v) for v in position):
        return "its position is not a finite number"
    try:
        parsed, node = templates.parse_record(record_bytes)
        templates.validate_template(parsed, node, name, kind, templates.E2_PROVEN_EDITOR_BUILD,
                                    templates.E2_PROVEN_EDITOR_BUILD)
    except Exception as exc:
        return f"its record fails the template checks ({kernel.error_message(exc)})"
    return ""


def read_source(path, names) -> SourceMap:
    """Open ``path`` read-only (no zone cache write; the sidecar is read and
    never written) and copy what an import can use. ``names`` is the type
    name table copied on the GUI thread ({crc: name} or names)."""
    from .document import MapDocument
    from .terrain import sample_heights
    path = Path(path)
    try:
        document = MapDocument(path, persist_cache=False)
    except Exception as exc:
        raise RegionRefused(f"{path.name} cannot be opened: {kernel.error_message(exc)}") from None
    errors = dict(document.errors or {})
    if errors.get("frame"):
        raise RegionRefused(f"{path.name}: the map's kind or frame is unreadable ({errors['frame']})")
    if document.kind != "land":
        raise RegionRefused(f"{path.name} is a {document.kind} map: {LAND_ONLY}")
    table = name_table(names)
    objects = ()
    if not errors.get("objects") and not errors.get("height") and document.objects:
        templates = kernel.import_kernel_module("ted_templates")
        entries = document.copy_objects([o.objectid for o in document.objects], provider=None)
        world = document.heights.astype(np.float32) * document.height_scale
        xy = np.array([e.source.position[:2] for e in entries], dtype=np.float64).reshape(-1, 2)
        with np.errstate(invalid="ignore"):
            ground = sample_heights(world, np.nan_to_num(xy[:, 0]), np.nan_to_num(xy[:, 1]))
        out = []
        for entry, z in zip(entries, ground):
            obj = entry.source
            name = table.get(obj.type_crc) or f"0x{obj.type_crc:08X}"
            out.append(SourceObject(obj.objectid, obj.type_crc, name, tuple(float(v) for v in obj.position),
                                    tuple(float(v) for v in obj.rotation), entry.record_bytes,
                                    bool(obj.has_team_entry), float(obj.position[2]) - float(z),
                                    _object_problem(templates, name, "land", entry.record_bytes,
                                                    (*obj.position, *obj.rotation))))
        objects = tuple(out)

    def copy(plane):
        return None if plane is None else np.array(plane, copy=True)

    return SourceMap(path, hashlib.sha256(document.original_bytes).hexdigest(), document.kind,
                     int(document.width), int(document.height), float(document.height_scale),
                     copy(document.heights), copy(document.layers), copy(document.passability),
                     tuple(document.layer_names or ()), errors, objects)


def target_snapshot(document, locked_slots) -> TargetSnapshot:
    """The target as the plan judges it, copied on the GUI thread;
    ``locked_slots`` are the slots the texture controller reports locked."""
    def copy(plane):
        return None if plane is None else plane.copy()

    return TargetSnapshot(document.path, document.kind, int(document.width or 0), int(document.height or 0),
                          float(document.height_scale), copy(document.heights), copy(document.layers),
                          copy(document.passability), tuple(document.layer_names or ()),
                          dict(document.errors or {}), frozenset(document.known_codes or ()),
                          frozenset(locked_slots), bool(document.objects_editable), bool(document.editable),
                          document.revision)


# -- the plan -----------------------------------------------------------------

def _plane_missing(snapshot, needs):
    for need in needs:
        if snapshot.errors.get(need):
            return need, snapshot.errors[need]
        plane = _PLANES.get(need)
        if plane is not None and getattr(snapshot, plane) is None:
            return need, "not readable"
    return None


def parts(source, target) -> dict:
    """Each part's reason it is unavailable ("" when it is available)."""
    out = {}
    for part in PARTS:
        reason = ""
        for side, snapshot in (("source", source), ("this map", target)):
            missing = _plane_missing(snapshot, PART_NEEDS[part])
            if missing:
                need, why = missing
                reason = f"the {side}'s {'heights' if need == 'height' else need} cannot be read ({why})"
                break
        if not reason and part == "objects" and not target.objects_editable:
            reason = "objects cannot be edited on this map"
        out[part] = reason
    return out


def _rect(options, source, target):
    try:
        x0, y0, w, h = (int(v) for v in options.source_rect)
        tx, ty = (int(v) for v in options.target)
    except (TypeError, ValueError):
        raise RegionRefused("The rectangle is not four whole numbers and an origin") from None
    if w < 2 or h < 2:
        raise RegionRefused("The rectangle must be at least 2 × 2 vertices")
    if x0 < 0 or y0 < 0 or x0 + w > source.width or y0 + h > source.height:
        raise RegionRefused(f"The source rectangle lies outside the source map ({source.width} × {source.height})")
    if tx < 0 or ty < 0 or tx + w > target.width or ty + h > target.height:
        raise RegionRefused(f"The rectangle at the target origin lies outside this map "
                            f"({target.width} × {target.height})")
    return x0, y0, w, h, tx, ty


def rect_refusal(options, source, target) -> str:
    """Why the rectangle of ``options`` cannot be copied ("" when it can):
    the plan's own check, for the dialog."""
    try:
        _rect(options, source, target)
    except RegionRefused as exc:
        return str(exc)
    return ""


def _slots(source_layers, source, target):
    """{source slot: target slot} and the names to add, or RegionRefused."""
    from .kernel import layer_index_max
    used = sorted(int(v) for v in np.unique(source_layers))
    target_names = list(target.layer_names)
    in_use = set(int(v) for v in np.unique(target.layers)) if target.layers is not None else set()
    mapping, added, unfit = {}, [], []
    top = min(len(target_names) - 1, layer_index_max())
    for slot in used:
        name = source.layer_names[slot] if slot < len(source.layer_names) else ""
        if not name:
            raise RegionRefused(f"Source slot {slot} is used in the rectangle but has no texture name")
        match = next((t for t, other in enumerate(target_names) if other and other.lower() == name.lower()), None)
        if match is None:
            match = next((t for t in range(top + 1) if not target_names[t] and t not in in_use
                          and t not in target.locked), None)
            if match is None:
                unfit.append(name)
                continue
            added.append((match, name))
            target_names[match] = name          # taken; a later source slot of this name reuses it
        mapping[slot] = match
    if unfit:
        raise RegionRefused(f"No free texture slot for: {', '.join(unfit)}")
    locked = sorted(t for t in set(mapping.values()) if t in target.locked)
    if locked:
        raise RegionRefused(f"Layer {locked[0]} is locked")
    return mapping, tuple(added)


def plan_region(source, target, options) -> RegionPlan:
    """The import of ``options`` from ``source`` into ``target``, judged
    whole before anything is written."""
    if source.kind != "land" or target.kind != "land":
        raise RegionRefused(LAND_ONLY)
    if not target.editable:
        raise RegionRefused("Open an editable land map")
    wanted = [part for part in PARTS if getattr(options, part)]
    if not wanted:
        raise RegionRefused("Choose at least one part to import")
    reasons = parts(source, target)
    for part in wanted:
        if reasons[part]:
            raise RegionRefused(f"{PART_LABELS[part]}: {reasons[part]}")
    if options.seam not in SEAMS:
        raise RegionRefused(f"Unknown seam {options.seam!r}")
    x0, y0, w, h, tx, ty = _rect(options, source, target)
    src = (slice(y0, y0 + h), slice(x0, x0 + w))
    rows, cols = slice(ty, ty + h), slice(tx, tx + w)
    heights = layers = passability = None
    added, offset = (), 0.0
    if options.heights or options.objects:
        source_world = source.heights[src].astype(np.float64) * source.height_scale
        target_world = target.heights[rows, cols].astype(np.float64) * target.height_scale
        if options.seam == "Match the border":
            ring = np.ones((h, w), dtype=bool)
            ring[1:-1, 1:-1] = False
            offset = float(np.mean(target_world[ring] - source_world[ring]))
    if options.heights:
        raw = np.rint((source_world + offset) / target.height_scale)
        if raw.min() < INT16[0] or raw.max() > INT16[1]:
            raise RegionRefused("The copied heights would leave the 16-bit height range; "
                                "choose another seam or rectangle")
        heights = raw.astype(np.int16)
    if options.textures:
        mapping, added = _slots(source.layers[src], source, target)
        lut = np.zeros(256, dtype=np.uint8)
        for slot, value in mapping.items():
            lut[slot] = value
        layers = lut[source.layers[src]]
    if options.passability:
        codes = source.passability[src]
        unknown = sorted(int(c) for c in np.unique(codes) if int(c) not in target.known_codes)
        if unknown:
            raise RegionRefused("Passability code " + ", ".join(f"0x{c:X}" for c in unknown)
                                + " is not known to this map")
        passability = codes.astype(target.passability.dtype)
    objects, skipped = [], []
    if options.objects:
        dx, dy = (tx - x0) * CELL, (ty - y0) * CELL
        lo_x, hi_x, lo_y, hi_y = x0 * CELL, (x0 + w - 1) * CELL, y0 * CELL, (y0 + h - 1) * CELL
        top_x, top_y = (target.width - 1) * CELL, (target.height - 1) * CELL
        for obj in source.objects:
            x, y = obj.position[:2]
            if not (math.isfinite(x) and math.isfinite(y)):
                # Where it stands is unknown: listed, never guessed in or out.
                skipped.append(f"object {obj.objectid} ({obj.name}): {obj.problem}")
                continue
            if not (lo_x <= x <= hi_x and lo_y <= y <= hi_y):
                continue
            if obj.problem:
                skipped.append(f"object {obj.objectid} ({obj.name}): {obj.problem}")
                continue
            nx, ny = float(np.float32(x + dx)), float(np.float32(y + dy))
            if not (0.0 <= nx <= top_x and 0.0 <= ny <= top_y):
                skipped.append(f"object {obj.objectid} ({obj.name}): it would stand outside this map")
                continue
            objects.append(RegionObject(obj.objectid, obj.name, nx, ny, obj.above, obj.rotation,
                                        obj.record_bytes, obj.team_entry))
    return RegionPlan(rows, cols, (target.height, target.width), target.revision, heights, layers, passability,
                      added, tuple(objects), tuple(skipped), offset, source.sha256, source.path)
