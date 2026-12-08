"""The per-map editor sidecar ``<map>.tededit.json`` (P8-D4), Qt-free.

Editor-only data beside the map: the game never reads it and Test in game
never copies it. M1 holds the protect regions; top-level keys this build
does not know are kept and written back, so a later milestone's data
survives a save from this one. A file whose top level cannot be read (a
newer format, regions that are not a list) is kept verbatim (``raw_top``),
written back exactly and not edited; a file that is not JSON is ignored
with a message.

M4 adds the stored paths (X4) under a ``paths`` key with its own format.
The top-level format stays 1: the change is additive, and an older build
keeps ``paths`` as an unknown key. A ``paths`` value this build cannot read
is kept verbatim in ``extra``, and the Path tool writes nothing beside it.

M5 adds groups and layers (X5) under ``groups`` and ``layers``, each with
its own format, after the same pattern; ``object_layers`` holds their
rules, the binding of each member to the map and the unknowns kept
verbatim.

**Versioned sections.** Every versioned section registers in ``SECTIONS``
(``Section``: how it is read, whether it holds data bound to the map bytes,
how that data is held). Registering is what gives a section the rules
every section has, each enforced in one place:

- verbatim preservation: a value this build cannot read is kept in
  ``extra`` exactly (``from_json``), and ``section_unreadable`` /
  ``unreadable_sections`` say so;
- a save that installs a map refuses beside a foreign file holding an
  unreadable section, and beside its own when the document holds bound
  data (``MapDocument._harden_before_install``);
- before a map is installed, the file beside it holds every section's
  bound data held (``harden``);
- recovery activates bound data only when its metadata names the
  recovered bytes, else holds it (``harden``) before anything uses it;
- Shift, Rotate, Resize and a height map load refuse while any section is
  unreadable.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from . import camera_bookmarks
from . import object_layers
from . import paths as path_records
from . import reference_image

FORMAT = 1
PATHS_FORMAT = 1
CELL = 20.0
SUFFIX = ".tededit.json"
# The ``extra`` key of the agent's place_bridge deck records (tededit.agent.bridge_decks writes them). Named here so
# the editor's Check map can tell an agent-bridged map without loading the agent package.
AGENT_BRIDGE_DECKS_KEY = "agent_bridge_decks_v1"
# The ``extra`` key of the cells the agent's shape_reference_relief generated: tededit.agent.tools_terrain owns the
# record (GeneratedReliefRecord: the grid shape and the heap and valley-skeleton bits), writes it for tools_relief and
# reads it back in read_generated_heaps and read_generated_valley_skeleton on a reopened map.
AGENT_GENERATED_RELIEF_KEY = "agent_generated_relief_v1"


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
    # Last, so the positional Sidecar(protect, extra) keeps its meaning.
    paths: tuple[path_records.StoredPath, ...] = ()
    # Path items this build cannot read, kept verbatim and not shown:
    # (their position in the items list, json.dumps(item, sort_keys=True)).
    raw_items: tuple[tuple[int, str], ...] = ()
    # The whole file's JSON when its top level cannot be read (a newer
    # format, protect regions that are not a list): written back exactly,
    # and the sidecar is not edited while it is set.
    raw_top: str | None = None
    # M5: groups, user layers and the automatic layers' non-default states.
    groups: tuple[object_layers.Group, ...] = ()
    layers: tuple[object_layers.UserLayer, ...] = ()
    auto_layers: tuple[object_layers.AutoLayer, ...] = ()
    # Group and layer items this build cannot use, kept verbatim and not
    # used: (list "groups", "layers" or "automatic", position, JSON text).
    raw_members: tuple[tuple[str, int, str], ...] = ()
    # The proofs the members are written with, (((section, id), proof or
    # None), ...), each section's its own: as loaded until open or recovery
    # checks them against the roster (object_layers.check), else set from
    # the roster written beside (object_layers.with_proofs). Not part of the
    # value.
    member_proofs: tuple = field(default=(), compare=False)
    # (("groups" or "layers", the map SHA-256 the section names), ...) as
    # loaded, until open or recovery binds the members (object_layers.check).
    member_maps: tuple = field(default=(), compare=False)
    # M8: the reference image's placement (X8), or None.
    reference: reference_image.Placement | None = None
    bookmarks: tuple[camera_bookmarks.Bookmark, ...] = ()
    # Failed reads have no decoded value to preserve in raw_top.
    read_failed: bool = field(default=False, compare=False)

    @cached_property
    def layer_index(self) -> dict[int, object_layers.UserLayer]:
        # First membership wins, just as in the old scan of in-memory layers.
        return {oid: layer for layer in reversed(self.layers) for oid in layer.members}

    @property
    def empty(self) -> bool:
        return (not self.protect and not self.extra and not self.paths and not self.raw_items
                and self.raw_top is None and not self.groups and not self.layers and not self.auto_layers
                and not self.raw_members and self.reference is None and not self.bookmarks)


@dataclass(frozen=True)
class Section:
    """A versioned top-level section (see the module docstring).

    ``read(data, context)`` gives its Sidecar fields, or None when the value
    is kept verbatim (its reason added to ``context["reasons"]``); ``bound``
    says whether a sidecar holds data of this section bound to the map bytes
    it was written beside; ``harden(sidecar, reason)`` holds that data for
    good (stricter only). ``map_bound`` says whether unreadable data could
    depend on the map it was written beside."""
    key: str
    read: Callable
    bound: Callable
    harden: Callable
    map_bound: bool = True


SECTIONS: dict[str, Section] = {}


def register(section: Section):
    SECTIONS[section.key] = section


def section_unreadable(sidecar: Sidecar, key: str) -> bool:
    """True while the section ``key`` is kept verbatim because this build
    cannot read it, or the whole file could not be read."""
    return sidecar.raw_top is not None or any(name == key for name, _ in sidecar.extra)


def unreadable_sections(sidecar: Sidecar, *, map_bound_only: bool = False) -> tuple[str, ...]:
    """Registered sections kept verbatim, optionally limited to map-bound data."""
    return tuple(key for key, section in SECTIONS.items()
                 if (section.map_bound or not map_bound_only) and section_unreadable(sidecar, key))


def bound(sidecar: Sidecar) -> bool:
    """True when any section holds data bound to the map bytes."""
    return any(section.bound(sidecar) for section in SECTIONS.values())


def harden(sidecar: Sidecar, reason: str) -> Sidecar:
    """``sidecar`` with every section's bound data held (``reason``)."""
    for section in SECTIONS.values():
        sidecar = section.harden(sidecar, reason)
    return sidecar


def bind(sidecar: Sidecar, roster, map_digest=None) -> Sidecar:
    """``sidecar`` as written beside a map: its members proven by
    ``roster`` (that map's objects) and its sections naming ``map_digest``
    (the SHA-256 of the map bytes, when the writer knows them)."""
    sidecar = object_layers.with_proofs(sidecar, roster)
    maps = () if map_digest is None else tuple((key, map_digest) for key in object_layers.SECTIONS)
    return replace(sidecar, member_maps=maps)


def paths_unreadable(sidecar: Sidecar) -> bool:
    """True while ``extra`` holds a raw ``paths`` value this build cannot
    read, or the whole file could not be read."""
    return section_unreadable(sidecar, "paths")


UNREADABLE_TEXT = ("This map's editor sidecar was written by a newer TED-Edit or cannot be read; "
                   "it is kept exactly as it is")


def path_for(map_path) -> Path:
    """``Foo.ted`` -> ``Foo.tededit.json`` beside it (P8-Q1)."""
    return Path(map_path).with_suffix(SUFFIX)


def to_json(sidecar: Sidecar, *, roster=None, map_digest=None) -> dict:
    """The JSON value of ``sidecar``. With ``roster`` (the objects of the
    map written beside it), the members carry proofs from it and the
    sections name ``map_digest`` (the SHA-256 of those map bytes, when the
    writer knows them); without, the proofs and bindings ``sidecar`` holds."""
    if sidecar.raw_top is not None:
        return json.loads(sidecar.raw_top)
    data = {"format": FORMAT,
            "protect": [{"name": region.name, "polygon": [[x, y] for x, y in region.polygon]}
                        for region in sidecar.protect]}
    for key, text in sidecar.extra:
        data[key] = json.loads(text)
    if sidecar.paths or sidecar.raw_items:
        items = [path_records.path_to_json(path) for path in sidecar.paths]
        for position, text in sorted(sidecar.raw_items):
            items.insert(min(position, len(items)), json.loads(text))
        data["paths"] = {"format": PATHS_FORMAT, "items": items}
    if roster is not None:
        sidecar = bind(sidecar, roster, map_digest)
    maps = dict(sidecar.member_maps)
    proofs = {oid: proof for oid, proof in sidecar.member_proofs if proof is not None}
    if object_layers.has_groups(sidecar):
        data["groups"] = object_layers.groups_to_json(sidecar, proofs, maps.get("groups"))
    if object_layers.has_layers(sidecar):
        data["layers"] = object_layers.layers_to_json(sidecar, proofs, maps.get("layers"))
    if sidecar.reference is not None:
        data["reference"] = reference_image.placement_to_json(sidecar.reference)
    if sidecar.bookmarks:
        data["bookmarks"] = camera_bookmarks.bookmarks_to_json(sidecar.bookmarks)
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


def _extra(data, known=("format", "protect")):
    return tuple(sorted((key, json.dumps(value, sort_keys=True))
                        for key, value in data.items() if key not in known))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _paths(data):
    """(stored paths, reasons, read) for the ``paths`` key; ``read`` is False
    when the value is kept raw (a newer format, an unreadable value)."""
    if "paths" not in data:
        return ((), ()), (), True
    value = data["paths"]
    version = value.get("format") if isinstance(value, dict) else None
    if not (_is_int(version) and isinstance(value.get("items"), list)):
        if _is_int(version) and version > PATHS_FORMAT:
            return (), (f"paths format {version} is newer than this editor reads; paths kept but not shown",), False
        return (), ("paths are not readable; kept but not shown",), False
    if version > PATHS_FORMAT:
        return (), (f"paths format {version} is newer than this editor reads; paths kept but not shown",), False
    items, raw_items, records, recipes, held = [], [], 0, 0, 0
    for position, entry in enumerate(value["items"]):
        path, reason = path_records.path_from_json(entry)
        if path is None:
            # Unknown means don't touch: kept verbatim, not shown.
            raw_items.append((position, json.dumps(entry, sort_keys=True)))
            continue
        records += reason == "record"
        held += reason == "held"
        recipes += path.raw_recipe is not None and reason != "held"
        items.append(path)
    reasons = []
    if raw_items:
        reasons.append(f"{len(raw_items)} unreadable paths kept as written (not shown)")
    if records:
        reasons.append(f"{records} path apply records unreadable (kept; those paths cannot be applied)")
    if recipes:
        reasons.append(f"{recipes} path recipes hold values this editor does not know "
                       "(kept; those paths cannot be applied)")
    if held:
        reasons.append(f"{held} held paths kept as written (they cannot be applied; delete one to start over)")
    return (tuple(items), tuple(raw_items)), tuple(reasons), True


def from_json(data) -> tuple[Sidecar, tuple[str, ...]]:
    """(sidecar, reasons) from a decoded JSON value; bad entries are dropped
    with one reason, an unreadable value gives an empty sidecar."""
    if not isinstance(data, dict):
        return Sidecar(read_failed=True), ("not a JSON object",)
    raw = json.dumps(data, sort_keys=True)
    version = data.get("format", FORMAT)
    # Not read: the whole file is kept exactly and written back as it was
    # (unknown means don't touch); the sidecar is not edited meanwhile.
    if not isinstance(version, int) or isinstance(version, bool):
        return Sidecar(raw_top=raw), ("its format is not a number",)
    if version > FORMAT:
        return Sidecar(raw_top=raw), (f"format {version} is newer than this editor reads",)
    entries = data.get("protect", [])
    if not isinstance(entries, list):
        return Sidecar(raw_top=raw), ("its protect regions are not a list",)
    regions = tuple(region for entry in entries if (region := _region(entry)) is not None)
    reasons = ()
    dropped = len(entries) - len(regions)
    if dropped:
        reasons = (f"{dropped} unreadable protect region{'s' if dropped != 1 else ''} dropped",)
    # Every registered section: read, or kept verbatim in extra.
    known, fields = ["format", "protect"], {}
    context = {"reasons": [], "proofs": {}, "maps": {}, "raw": []}
    for key, section in SECTIONS.items():
        if key not in data:
            continue
        found = section.read(data, context)
        if found is not None:
            known.append(key)
            fields.update(found)
    if context["raw"]:
        fields["raw_members"] = tuple(context["raw"])
    proofs = tuple(sorted(((key, oid), proof) for key, found in context["proofs"].items()
                          for oid, proof in found.items()))
    if proofs:
        fields["member_proofs"] = proofs
    if context["maps"]:
        fields["member_maps"] = tuple(sorted(context["maps"].items()))
    value = Sidecar(regions, _extra(data, tuple(known)), **fields)
    return value, (*reasons, *context["reasons"])


def _read_paths(data, context):
    found, reasons, read = _paths(data)
    context["reasons"].extend(reasons)
    if not read:
        return None
    items, raw_items = found
    return {"paths": items, "raw_items": raw_items}


def _read_groups(data, context):
    value = data["groups"]
    reason = object_layers.section_reason("groups", value)
    if reason is not None:
        context["reasons"].append(reason)
        return None
    groups, raw_groups = object_layers.groups_from_json(value, context["proofs"].setdefault("groups", {}))
    context["raw"].extend(("groups", position, text) for position, text in raw_groups)
    if value.get("map") is not None:
        context["maps"]["groups"] = value["map"]
    if raw_groups:
        context["reasons"].append(f"{len(raw_groups)} unreadable groups kept but not used")
    return {"groups": groups}


def _read_layers(data, context):
    value = data["layers"]
    reason = object_layers.section_reason("layers", value)
    if reason is not None:
        context["reasons"].append(reason)
        return None
    layers, autos, raw_layers = object_layers.layers_from_json(value, context["proofs"].setdefault("layers", {}))
    context["raw"].extend(raw_layers)
    if value.get("map") is not None:
        context["maps"]["layers"] = value["map"]
    if raw_layers:
        context["reasons"].append(f"{len(raw_layers)} unreadable layers kept but not used")
    return {"layers": layers, "auto_layers": autos}


def _read_reference(data, context):
    value = data["reference"]
    placement = reference_image.placement_from_json(value)
    if placement is None:
        version = value.get("format") if isinstance(value, dict) else None
        context["reasons"].append(
            f"reference image format {version} is newer than this editor reads; kept as written"
            if _is_int(version) and version > reference_image.REFERENCE_FORMAT
            else "the reference image record is not readable; kept as written")
        return None
    return {"reference": placement}


def _read_bookmarks(data: dict[str, object], context: dict[str, Any]) -> dict[str, tuple[camera_bookmarks.Bookmark, ...]] | None:
    value: object = data["bookmarks"]
    bookmarks: tuple[camera_bookmarks.Bookmark, ...] | None = camera_bookmarks.bookmarks_from_json(value)
    if bookmarks is None:
        version: object = value.get("format") if isinstance(value, dict) else None
        context["reasons"].append(
            f"bookmarks format {version} is newer than this editor reads; kept as written"
            if _is_int(version) and version > camera_bookmarks.BOOKMARKS_FORMAT
            else "the bookmarks section is not readable; kept as written")
        return None
    return {"bookmarks": bookmarks}


# The state of a sidecar file: the SHA-256 of its bytes, ABSENT when there is
# no file, or None when it could not be read (unknown).
ABSENT = "absent"


def state_of(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read(path) -> tuple[Sidecar, tuple[str, ...]]:
    """The sidecar at ``path`` and its messages; a missing file is empty and silent."""
    sidecar, messages, _state = read_state(path)
    return sidecar, messages


def read_state(path) -> tuple[Sidecar, tuple[str, ...], str | None]:
    """``read`` plus the state of the bytes it parsed (one read)."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return Sidecar(), (), ABSENT
    except OSError as exc:
        return Sidecar(read_failed=True), (f"Sidecar {path.name} ignored: {exc}",), None
    state = state_of(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return Sidecar(read_failed=True), (f"Sidecar {path.name} ignored: {exc}",), state
    try:
        data = json.loads(text)
    except ValueError:
        return Sidecar(read_failed=True), (f"Sidecar {path.name} ignored: not valid JSON",), state
    sidecar, reasons = from_json(data)
    return sidecar, tuple(f"Sidecar {path.name}{'' if _partial(reason) else ' ignored'}: {reason}"
                          for reason in reasons), state


def _partial(reason):
    """A reason about part of the file (the rest was read), not the whole."""
    return reason.endswith("dropped") or reason.endswith("not used") or "path" in reason


def write(path, sidecar: Sidecar) -> str:
    """Write atomically: ``<name>.part``, flush, fsync, replace. Returns the
    state of the bytes written. A sidecar beside a map is first bound to it
    (``bind``)."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    raw = (json.dumps(to_json(sidecar), indent=1) + "\n").encode("utf-8")
    try:
        with open(part, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return state_of(raw)


def _extent(shape):
    height, width = shape
    return (width - 1) * CELL, (height - 1) * CELL


def validate(sidecar: Sidecar, shape) -> tuple[Sidecar, tuple[str, ...]]:
    """Drop regions with under three distinct finite points or wholly
    outside the world extent [0, (w-1)*20] x [0, (h-1)*20], paths with
    under two distinct finite points, and apply records of another grid."""
    checked, path_messages = _validate_paths(sidecar, shape)
    kept, messages = _validate_regions(checked, shape)
    return kept, (*messages, *path_messages)


def _validate_paths(sidecar, shape):
    if not sidecar.paths:
        return sidecar, ()
    items, short, stale = [], 0, 0
    for path in sidecar.paths:
        if (path_records.distinct_points(path.points) < 2
                or not all(math.isfinite(x) and math.isfinite(y) for x, y in path.points)):
            short += 1
            continue
        if path.record is not None and tuple(path.record.shape) != tuple(shape):
            # Unknown means don't touch: the record is held verbatim (the
            # path cannot be applied), not dropped, so nothing carves twice.
            stale += 1
            path = path_records.hold_record(path)
        items.append(path)
    messages = []
    if short:
        messages.append(f"{short} paths with fewer than two points dropped")
    if stale:
        messages.append(f"{stale} path apply records do not fit the map's size (kept; those paths cannot be applied)")
    if not messages:
        return sidecar, ()
    return replace(sidecar, paths=tuple(items)), tuple(messages)


def _validate_regions(sidecar, shape):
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
    return replace(sidecar, protect=tuple(kept)), tuple(messages)


def remap_objects(sidecar: Sidecar, mapping) -> Sidecar:
    """The sidecar with its group and layer memberships moved from each old
    id of ``mapping`` to the new one (Replace type, P8-D3)."""
    return object_layers.remap(sidecar, mapping)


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
    Paths move as the regions do. Shift, Rotate, Resize and a height map
    load drop every path's apply record: its flat indices or values no
    longer name the same ground. A held path keeps its record and recipe
    JSON exactly (it stays held); unreadable items are marked held.
    """
    if sidecar.raw_top is not None:
        return sidecar, ()          # the document refuses such transforms first
    if kind in DROPS_RECORDS and sidecar.raw_items:
        # Unreadable items cannot be moved: held, so no build applies them.
        reason = f"the map was changed by a {DROPS_RECORDS[kind]}"
        sidecar = replace(sidecar, raw_items=_harden_paths(replace(sidecar, paths=()), reason).raw_items)
    sidecar, placed = _move_reference(sidecar, kind, dx=dx, dy=dy, angle=angle, old_shape=old_shape,
                                      new_shape=new_shape)
    if not sidecar.protect and not sidecar.paths:
        return sidecar, placed
    messages = placed
    if kind in DROPS_RECORDS and any(path.record is not None and not path.held() for path in sidecar.paths):
        count = sum(path.record is not None and not path.held() for path in sidecar.paths)
        sidecar = replace(sidecar, paths=tuple(path if path.held() else replace(path, record=None)
                                               for path in sidecar.paths))
        messages = (*placed, f"{count} path apply records dropped by the {DROPS_RECORDS[kind]}")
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
        checked, more = validate(sidecar, new_shape)
        return checked, (*messages, *more)
    moved = tuple(ProtectRegion(region.name, tuple(move(x, y) for x, y in region.polygon))
                  for region in sidecar.protect)
    items = tuple(replace(path, points=tuple(move(x, y) for x, y in path.points)) for path in sidecar.paths)
    checked, more = validate(replace(sidecar, protect=moved, paths=items), new_shape)
    return checked, (*messages, *more)


DROPS_RECORDS = {"shift": "shift", "rotate": "rotation", "resize": "resize", "heightmap_load": "height map load"}


def _move_reference(sidecar, kind, *, dx, dy, angle, old_shape, new_shape):
    """The reference image moved as the regions move; one wholly off the
    new grid is kept (it is a picture, not data on the grid), with a message."""
    placement = sidecar.reference
    if placement is None:
        return sidecar, ()
    placement = reference_image.moved(placement, kind, dx=dx, dy=dy, angle=angle, old_shape=old_shape)
    messages = (("The reference image now lies outside the map; its placement is kept",)
                if reference_image.off_grid(placement, new_shape) else ())
    return replace(sidecar, reference=placement), messages


def _harden_paths(sidecar: Sidecar, reason: str) -> Sidecar:
    """``sidecar`` with every path that has a record held (``reason``) and
    every unreadable item that is an object marked held: stricter only."""
    paths = tuple(path_records.hold_record(path, reason) if path.record is not None else path
                  for path in sidecar.paths)
    raw_items = []
    for position, text in sidecar.raw_items:
        value = json.loads(text)
        if isinstance(value, dict) and "held" not in value:
            value = {**value, "held": reason}
        raw_items.append((position, json.dumps(value, sort_keys=True)))
    return replace(sidecar, paths=paths, raw_items=tuple(raw_items))


def _paths_bound(sidecar):
    return bool(sidecar.raw_items) or any(p.record is not None or p.raw_record is not None
                                          for p in sidecar.paths)


def _groups_bound(sidecar):
    return (any(g.members or g.held for g in sidecar.groups)
            or any(kind == "groups" for kind, _, _ in sidecar.raw_members))


def _layers_bound(sidecar):
    return (any(la.members or la.held for la in sidecar.layers)
            or any(kind == "layers" for kind, _, _ in sidecar.raw_members))


def _harden_groups(sidecar, reason):
    return object_layers.harden_section(sidecar, "groups", reason)


def _harden_layers(sidecar, reason):
    return object_layers.harden_section(sidecar, "layers", reason)


register(Section("paths", _read_paths, _paths_bound, _harden_paths))
register(Section("groups", _read_groups, _groups_bound, _harden_groups))
register(Section("layers", _read_layers, _layers_bound, _harden_layers))
# M8: the reference image (X8) holds nothing bound to the map bytes.
register(Section("reference", _read_reference, lambda sidecar: False, lambda sidecar, reason: sidecar))
# Camera poses can be recalled even after the map bytes change.
register(Section("bookmarks", _read_bookmarks, lambda sidecar: False, lambda sidecar, reason: sidecar,
                 map_bound=False))
