"""UI-free feature snapshots and adapters to gated kernel operations."""

from dataclasses import dataclass, fields
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import types

from . import kernel
from .collector import paused


FAMILIES = ("decals", "tracks", "zones")
TOOLS = {"Decals": "decals", "Tracks": "tracks", "AI Zones": "zones"}
HINT_TOKENS = ("Chokepoint", "High_Ground", "Base_Entry", "Base_Perch_Point", "Base", "Retreat")


@dataclass(frozen=True)
class Capability:
    enabled: bool
    reason: str


GATES = {
    "decals": {"add": ("AddDecal", "DECAL_ADD_VERIFIED"),
        "place_centre": ("AddDecal", "DECAL_ADD_VERIFIED"),
        "move": ("SetDecal", "DECAL_POSITION_WRITES_VERIFIED"),
        "rotate": ("SetDecal", "DECAL_WRITES_VERIFIED"),
        "scale": ("SetDecal", "DECAL_WRITES_VERIFIED"),
        "set": ("SetDecal", "DECAL_WRITES_VERIFIED"),
        "delete": ("DeleteDecal", "DECAL_DELETE_VERIFIED")},
    "tracks": {"add": ("AddTrack", "TRACK_MEMBERSHIP_WRITES_VERIFIED"),
        "new_track": ("AddTrack", "TRACK_MEMBERSHIP_WRITES_VERIFIED"),
        "set_texture": ("SetTrackTexture", "TRACK_TEXTURE_WRITES_VERIFIED"),
        **{command: (operation, "TRACK_WRITES_VERIFIED") for command, operation in (
            ("add_point", "AddPoint"), ("move_point", "MovePoint"), ("delete_point", "DeletePoint"),
            ("set", "SetTrackProperty"), ("set_point", "SetPointWidth"), ("set_width", "SetTrackWidth"))},
        "delete": ("DeleteTrack", "TRACK_MEMBERSHIP_WRITES_VERIFIED")},
    "zones": {"add": ("AddZone", "ZONE_MEMBERSHIP_WRITES_VERIFIED"),
        "delete": ("DeleteZone", "ZONE_MEMBERSHIP_WRITES_VERIFIED"),
        "paint_cells": ("PaintZoneCells", "ZONE_CELL_WRITES_VERIFIED"),
        "erase_cells": ("EraseZoneCells", "ZONE_CELL_WRITES_VERIFIED"),
        "connect": ("ConnectZones", "ZONE_CONNECTION_WRITES_VERIFIED"),
        "disconnect": ("DisconnectZones", "ZONE_CONNECTION_WRITES_VERIFIED"),
        "set_centre": ("SetZoneCentre", "ZONE_CENTRE_WRITES_VERIFIED"),
        "reset_connections": ("ResetZoneConnections", "ZONE_RESET_WRITES_VERIFIED"),
        "auto_connect": ("AutoConnectZones", "ZONE_AUTO_CONNECT_WRITES_VERIFIED"),
        "generate": ("GenerateZones", "ZONE_GENERATE_WRITES_VERIFIED"),
        "set_colour": ("SetZoneColour", "ZONE_COLOUR_WRITES_VERIFIED"),
        "set": ("SetZoneName", "HINT_ZONE_NAME_WRITES_VERIFIED"),
        "add_hint": ("AddHint", "HINT_ZONE_WRITES_VERIFIED"),
        "set_hint_value": ("SetHintValue", "HINT_ZONE_WRITES_VERIFIED"),
        "remove_hint": ("RemoveHint", "HINT_ZONE_REMOVE_VERIFIED"),
        "replace_hint": ("SetHintToken", "HINT_ZONE_TOKEN_WRITES_VERIFIED")},
}


def capability(family, kind="land", command=None):
    """Memoize gates by kernel evidence and map kind; retain live flag checks."""
    command = {("tracks", "browse_texture"): "set_texture",
               ("zones", "mark_all_user_defined"): "set",
               ("zones", "reset"): "reset_connections"}.get((family, command), command)
    if family == "tracks" and command == "apply_river_passability":
        if kind != "land":
            return Capability(False, "River passability requires editable land")
        try:
            river = kernel.import_kernel_module("ted_river_passability")
        except (kernel.KernelNotFound, ImportError):
            return Capability(False, "Kernel lacks ted_river_passability")
        return Capability(callable(getattr(river, "river_cells_for_track", None)),
                          "River tracks only; marks cells under the river as Water")
    if command is None:
        return _family_capability(tuple(capability(family, kind, name) for name in GATES[family]), kind)
    operation, flag = GATES[family].get(command, (command, None))
    try:
        edit = kernel.import_kernel_module("ted_edit")
    except (kernel.KernelNotFound, ImportError):
        return Capability(False, f"Kernel lacks the operation {operation} (kernel module unavailable)")
    return _operation_capability(operation, flag, callable(getattr(edit, operation, None)),
                                 getattr(edit, flag, None) is True if flag else False, kind)


@lru_cache(maxsize=256)
def _operation_capability(operation, flag, available, verified, kind):
    if not available or flag is None:
        return Capability(False, f"Kernel lacks the operation {operation}")
    if not verified:
        return Capability(False, f"{flag} is False (or unavailable in the kernel)")
    if kind != "land":
        return Capability(False, "Land-only operation; no space-map kernel evidence")
    return Capability(True, "")


@lru_cache(maxsize=32)
def _family_capability(gates, kind):
    reason = "; ".join(dict.fromkeys(g.reason for g in gates if not g.enabled))
    if kind != "land":
        reason = "Land-only features; no space-map kernel evidence. " + reason
    return Capability(any(g.enabled for g in gates), reason)


@dataclass(frozen=True)
class FeatureOperation:
    family: str
    command: str
    index: int | None = None
    point: int | None = None
    values: tuple = ()


COMMANDS = {family: set(commands) for family, commands in GATES.items()}


@paused
def stage(before, operations, *, results=None):
    """Resolve identities on each preview and use the kernel's full edit gates."""
    edit = kernel.import_kernel_module("ted_edit")
    for op in operations:
        # Only read here (the kernel edits the bytes), so the cached parse of
        # the previous edit's readback serves the next stroke.
        tree = kernel.parse_readonly(before)
        kind = kernel.document_kind(tree)
        if op.family not in COMMANDS or op.command not in COMMANDS[op.family]:
            raise kernel.WriteRefusal("unsupported-operation", "Unknown feature operation")
        command = op.command
        if op.family == "decals" and command == "set" and op.values and all(name == "position" for name, _ in op.values):
            command = "move"
        gate = capability(op.family, kind, command)
        if not gate.enabled:
            raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
        planned = []
        if op.family == "decals":
            if op.command == "add":
                planned = [edit.AddDecal(*op.values)]
            else:
                records = kernel.import_kernel_module("ted_decals").read_decals(tree).decals
                record = _record(records, op.index, "decal")
                expected = record.to_bytes()
                if op.command == "delete":
                    planned = [edit.DeleteDecal(op.index, expected)]
                else:
                    if op.command == "move":
                        values = (("position", op.values),)
                    elif op.command == "rotate":
                        values = (("angle", op.values[0]),)
                    elif op.command == "scale":
                        values = (("scale", op.values),)
                    else:
                        values = op.values
                    planned = [edit.SetDecal(op.index, expected, name, value) for name, value in values]
        elif op.family == "tracks":
            if op.command in ("add", "new_track"):
                values = dict(op.values)
                if set(values) != {"record"}:
                    raise kernel.WriteRefusal("track-template-required",
                        "AddTrack requires one complete encoded record; kernel lacks track defaults")
                planned = [edit.AddTrack(values["record"])]
            elif op.command == "set_texture":
                planned = [edit.SetTrackTexture(op.index, op.values[0])]
            elif op.command == "set":
                planned = [edit.SetTrackProperty(op.index, name, value) for name, value in op.values]
            elif op.command == "set_point":
                if any(name != "width" for name, _ in op.values):
                    raise kernel.WriteRefusal("unsupported-operation", "Kernel lacks the operation for this point property")
                planned = [edit.SetPointWidth(op.index, op.point, value) for _, value in op.values]
            elif op.command == "set_width":
                planned = [edit.SetTrackWidth(op.index, op.point, op.values[0])]
            elif op.command == "add_point":
                tracks = kernel.import_kernel_module("ted_tracks").read_tracks(tree).tracks
                track = _record(tracks, op.index, "track")
                planned = [edit.AddPoint(op.index, len(track.points), op.values[:3], op.values[3])]
            elif op.command == "move_point":
                planned = [edit.MovePoint(op.index, op.point, op.values)]
            else:
                cls = edit.DeletePoint if op.command == "delete_point" else edit.DeleteTrack
                planned = [cls(op.index, op.point)] if op.command == "delete_point" else [cls(op.index)]
        else:
            decoded, errors = read(tree, families=("zones",))
            if "zones" in errors:
                raise kernel.WriteRefusal("zone-resolution", errors["zones"])
            legacy = not getattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
            if op.command in ("add", "reset_connections", "auto_connect", "generate"):
                # Whole-map commands resolve no individual zone record.
                if legacy and any(z.id_width != 8 for z in decoded["zones"] or ()):
                    raise kernel.WriteRefusal("feature-write-unverified",
                        "HINT_ZONE_LEGACY_IDS_VERIFIED is False (or unavailable in the kernel): this map has legacy 4-byte zone ids")
                if op.command == "add":
                    # Pass 29 defaults come from the count; centre is caller-supplied.
                    name, centre = op.values
                    planned = [edit.AddZone(tuple(centre), name=name or None)]
                elif op.command == "generate":
                    planned = [edit.GenerateZones(preserve=bool(op.values[0]), strict=False)]
                elif op.command == "auto_connect":
                    planned = [edit.AutoConnectZones()]
                else:
                    planned = [edit.ResetZoneConnections()]
            else:
                zone = _record(decoded["zones"] or (), op.index, "zone")
                if zone.id_width != 8 and legacy:
                    raise kernel.WriteRefusal("feature-write-unverified",
                        "HINT_ZONE_LEGACY_IDS_VERIFIED is False (or unavailable in the kernel): this zone has a legacy 4-byte id")
            if op.command in ("add", "reset_connections", "auto_connect", "generate"):
                pass
            elif op.command == "delete":
                planned = [edit.DeleteZone(zone.zone_id)]
            elif op.command in ("paint_cells", "erase_cells"):
                cls = edit.PaintZoneCells if op.command == "paint_cells" else edit.EraseZoneCells
                planned = [cls(zone.zone_id, op.values)]
            elif op.command in ("connect", "disconnect"):
                other = _record(decoded["zones"] or (), op.point, "zone")
                if other.id_width != 8 and legacy:
                    raise kernel.WriteRefusal("feature-write-unverified",
                        "HINT_ZONE_LEGACY_IDS_VERIFIED is False (or unavailable in the kernel): this zone has a legacy 4-byte id")
                cls = edit.ConnectZones if op.command == "connect" else edit.DisconnectZones
                planned = [cls(zone.zone_id, other.zone_id, connection_code(op.values[0]))]
            elif op.command == "set_colour":
                planned = [edit.SetZoneColour(zone.zone_id, op.values)]
            elif op.command == "set_centre":
                planned = [edit.SetZoneCentre(zone.zone_id, op.values)]
            elif op.command == "set":
                if any(name != "name" for name, _ in op.values):
                    raise kernel.WriteRefusal("unsupported-operation", "Kernel lacks the operation for this zone parameter")
                planned = [edit.SetZoneName(zone.zone_id, value) for _, value in op.values]
            elif op.command == "add_hint":
                planned = [edit.AddHint(zone.zone_id, *op.values)]
            else:
                token = _record(zone.hints, op.point, "hint")[0]
                if op.command == "remove_hint":
                    planned = [edit.RemoveHint(zone.zone_id, token)]
                elif op.command == "replace_hint":
                    planned = [edit.SetHintToken(zone.zone_id, token, op.values[0])]
                else:
                    planned = [edit.SetHintValue(zone.zone_id, token, op.values[0])]
        # Planned on the cached parse; the read-back parse of the staged
        # bytes serves the next operation, the display read and the views.
        before, op_results, after_tree = kernel._apply_edits(before, tree, planned, kind)
        if after_tree is not None:
            kernel._remember_readonly(before, after_tree)
        if results is not None:
            results.extend(op_results)
    return before


# [payload bytes, ZoneInfo tuple, zone memo, recent decodes]: the last decode
# first. The zone memo maps each zone record's body bytes to its ZoneInfo (a
# ZoneInfo is a function of its record's bytes alone), None when unknown.
# Recent decodes: ((payload, infos, memo), ...), newest first, for undo and
# redo. The autosave worker shares it unlocked: the copy and the slice
# assignment are each one step under the GIL and always move the entries
# together, so a race costs a decode, never a mismatched entry.
_zone_cache = [None, ()]
_ZONE_RECENT = 4
# The decode of a leaf also lands on disk, keyed by the leaf's bytes and the
# kernel decoder's file: the decode is pure Python over one chunk record per
# zone cell (0.5 s on the GUI thread for a 2000-object map), and a map's leaf
# is the same bytes every time it opens. Bump for a change in what is stored.
ZONE_DISK_CACHE_VERSION = 1
ZONE_DISK_CACHE_STATS = {"hits": 0, "misses": 0}


def _zone_info(zone):
    return ZoneInfo(zone.zone_id, zone.name, zone.centre,
                    tuple((h.token, h.value) for h in zone.hints),
                    tuple((c.target_id, c.code) for c in zone.connections), tuple(zone.cells), zone.hint_count,
                    getattr(zone, "zone_id_width", 8), zone.colour)


def _zone_memo(payload, infos, memo):
    """``memo`` of a recent decode, or the one its payload gives: the
    kernel's parse of ``payload`` names each zone record's bytes (cheap: it
    decodes cell lists only when they are read)."""
    if memo is not None or type(payload) is not bytes:
        return memo
    try:
        zones = kernel.import_kernel_module("ted_hint_zones").parse(payload).zones
    except Exception:
        return None
    if len(zones) != len(infos):
        return None
    return {zone.chunk.payload: info for zone, info in zip(zones, infos)}


def _zone_infos(payload, *, persist=True):
    """Decode the hint-zone leaf, reusing a recent decode of equal bytes (a
    zone stroke resolves its zone on the bytes the previous stroke read
    back; undo and redo bring back earlier bytes).

    New bytes are parsed by the kernel. When most of their zone records are
    byte for byte the records of the last decode (an edit changes one or two
    zones), those records keep their ZoneInfo and only the others are
    decoded; the disk cache is neither read nor written for such an edit
    (``persist_zone_decode`` writes a saved leaf). Otherwise the disk cache
    serves the decode, or the whole leaf is decoded and written to it
    (``persist`` false: read, never written or pruned; the CLI)."""
    entry = _zone_cache[:]
    cached, infos = entry[0], entry[1]
    memo = entry[2] if len(entry) > 2 else None
    recent = entry[3] if len(entry) > 3 else (() if cached is None else ((cached, infos, memo),))
    if type(payload) is bytes:
        if payload == cached:
            return infos
        for position, (old, old_infos, old_memo) in enumerate(recent):
            if old == payload:
                _zone_cache[:] = [old, old_infos, old_memo,
                                  ((old, old_infos, old_memo), *recent[:position], *recent[position + 1:])]
                return old_infos
    new_infos = new_memo = None
    if type(payload) is bytes and cached is not None:
        memo = _zone_memo(cached, infos, memo)
        if memo:
            zones = kernel.import_kernel_module("ted_hint_zones").parse(payload).zones
            bodies = [zone.chunk.payload for zone in zones]
            if 2 * sum(body in memo for body in bodies) >= len(bodies) > 0:
                new_infos = tuple(memo[body] if body in memo else _zone_info(zone)
                                  for body, zone in zip(bodies, zones))
                new_memo = dict(zip(bodies, new_infos))
    if new_infos is None:
        path = _zone_disk_cache_path(payload) if type(payload) is bytes else None
        new_infos = _read_zone_disk_cache(path) if path is not None else None
        if new_infos is None:
            decoded = kernel.import_kernel_module("ted_hint_zones").parse(payload)
            zones = decoded.zones
            new_infos = tuple(_zone_info(z) for z in zones)
            new_memo = {zone.chunk.payload: info for zone, info in zip(zones, new_infos)}
            if len(new_memo) != len(new_infos):
                new_memo = None             # duplicate records: no memo
            if path is not None:
                ZONE_DISK_CACHE_STATS["misses"] += 1
                if persist:
                    _write_zone_disk_cache(path, new_infos)
        else:
            ZONE_DISK_CACHE_STATS["hits"] += 1
    if type(payload) is bytes:
        recent = ((payload, new_infos, new_memo),
                  *(item for item in recent if item[0] is not payload))[:_ZONE_RECENT]
        _zone_cache[:] = [payload, new_infos, new_memo, recent]
    return new_infos


def persist_zone_decode(tree):
    """Write the disk cache entry of ``tree``'s hint-zone leaf when a recent
    decode in memory has it and the cache does not (a saved leaf opens with
    those bytes next time; an edit's decode skips the disk). Best effort."""
    try:
        nodes = tree.find_all((("c", 1), ("c", 0x10B)))
        payload = getattr(nodes[0].body, "payload", None) if len(nodes) == 1 else None
        if type(payload) is not bytes:
            return
        entry = _zone_cache[:]
        recent = entry[3] if len(entry) > 3 else ()
        infos = next((item[1] for item in recent if item[0] == payload), None)
        path = _zone_disk_cache_path(payload) if infos is not None else None
        if path is not None and not path.exists():
            _write_zone_disk_cache(path, infos)
    except Exception:
        pass


@lru_cache(maxsize=1)
def _zone_decoder_fingerprint():
    """The identity (size and mtime) of the kernel decoder's file and of the
    kernel modules it imports as modules (a ``from x import y`` is not seen;
    bump ZONE_DISK_CACHE_VERSION then), or None when it has no file: the disk
    cache is then off."""
    try:
        decoder = kernel.import_kernel_module("ted_hint_zones")
        folder = Path(decoder.__file__).resolve().parent
        sources = {Path(decoder.__file__).resolve()}
        for value in vars(decoder).values():
            source = getattr(value, "__file__", None) if isinstance(value, types.ModuleType) else None
            if source and Path(source).resolve().parent == folder:
                sources.add(Path(source).resolve())
        stats = [os.stat(source) for source in sorted(sources)]
    except (AttributeError, OSError, TypeError, kernel.KernelNotFound, ImportError):
        return None
    digest = hashlib.sha256(repr([(s.st_size, s.st_mtime_ns) for s in stats]).encode("ascii"))
    return digest.hexdigest()[:16]


def _zone_disk_cache_path(payload):
    fingerprint = _zone_decoder_fingerprint()
    if fingerprint is None or len(payload) < ZONE_DISK_CACHE_MIN_BYTES:
        return None
    from .gamedata import _cache_dir
    digest = hashlib.sha256(payload).hexdigest()[:32]
    return _cache_dir() / f"zones-{digest}-{fingerprint}-v{ZONE_DISK_CACHE_VERSION}.json"


# A small leaf decodes faster than its cache file reads.
ZONE_DISK_CACHE_MIN_BYTES = 16 * 1024


def _tuple_or_none(value):
    return None if value is None else tuple(value)


def _read_zone_disk_cache(path):
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["version"] != ZONE_DISK_CACHE_VERSION:
            return None
        infos = []
        for zone_id, name, centre, hints, connections, cells, hint_count, id_width, colour in saved["zones"]:
            flat = iter(cells)
            infos.append(ZoneInfo(zone_id, name, _tuple_or_none(centre),
                                  tuple((token, value) for token, value in hints),
                                  tuple((target, code) for target, code in connections),
                                  tuple(zip(flat, flat, flat)), hint_count, id_width, _tuple_or_none(colour)))
        return tuple(infos)
    except Exception:
        return None


def _write_zone_disk_cache(path, infos):
    """Best effort: an unwritable cache never fails an open."""
    zones = [[z.zone_id, z.name, z.centre, z.hints, z.connections,
              [value for cell in z.cells for value in cell], z.hint_count, z.id_width, z.colour]
             for z in infos]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
        staged.write_text(json.dumps({"version": ZONE_DISK_CACHE_VERSION, "zones": zones}), encoding="utf-8")
        os.replace(staged, path)
    except OSError:
        return
    _prune_zone_disk_cache(path.parent)


# Each saved version of a map with zones adds a file; keep the newest few.
ZONE_DISK_CACHE_KEEP = 32


def _prune_zone_disk_cache(folder):
    try:
        files = sorted(folder.glob("zones-*.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
        for stale in files[ZONE_DISK_CACHE_KEEP:]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass


def _record(records, index, family):
    if type(index) is not int or not 0 <= index < len(records):
        raise kernel.WriteRefusal(f"{family}-resolution", f"Select one existing {family}")
    return records[index]


def connection_types():
    return dict(kernel.import_kernel_module("ted_hint_zones").CONNECTION_BITS)


def connection_code(type_name):
    for code, name in connection_types().items():
        if name == type_name:
            return code
    raise kernel.WriteRefusal("unknown-connection-type", "Choose a kernel connection type")


def zone_brush_cells(gx, gy, shape, radius, width, height):
    """Pass30 cell brush, in world/20 coordinates with the origin at a cell corner."""
    if shape not in ("Circle", "Square") or type(radius) is not int or not 0 <= radius <= 10:
        raise ValueError("Choose Circle or Square and a cell radius from 0 to 10")
    cx, cy = math.floor(gx), math.floor(gy)
    return {(x, y) for y in range(max(0, cy-radius), min(height, cy+radius+1))
            for x in range(max(0, cx-radius), min(width, cx+radius+1))
            if shape == "Square" or (x-cx)**2 + (y-cy)**2 <= radius**2}


def clamp_picker(picker, slot_count=16):
    """Pass14 §1: clamp each atlas cell to floor(sqrt(slot count)) - 1."""
    if isinstance(slot_count, bool) or not isinstance(slot_count, int) or slot_count < 1:
        raise ValueError("Master_Decal_Slot_Count must be a positive integer")
    if len(picker) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in picker):
        raise ValueError("Picker requires integer column and row")
    maximum = math.isqrt(slot_count) - 1
    return tuple(max(0, min(v, maximum)) for v in picker)


@dataclass(frozen=True)
class DecalInfo:
    position: tuple | None
    angle: float | None
    scale: tuple | None
    render_mode: int | None
    intensity: float | None
    picker: tuple | None


@dataclass(frozen=True)
class TrackInfo:
    texture: str
    points: tuple
    widths: tuple
    properties: tuple
    # SHA-256 hex of the track's complete raw record (every chunk and mini,
    # unknown ones included), as the kernel re-emits it; None when not read
    # from a map. A path deletes only a track whose raw bytes it recorded.
    raw_sha256: str | None = None


@dataclass(frozen=True)
class ZoneInfo:
    zone_id: int | None
    name: str | None
    centre: tuple | None
    hints: tuple
    connections: tuple
    cells: tuple
    hint_count: int | None
    id_width: int | None = 8  # 4 on shipped (legacy) maps
    colour: tuple | None = None


@paused
def read(tree, families=FAMILIES, *, persist_cache=True):
    """Read independent leaves with kernel parsers; absent is distinct from bad.

    Return immutable display snapshots. No record object is shared with an
    editable kernel tree. Unknown bytes remain in the original map image.
    ``families`` limits the read (a one-family edit re-reads only its leaf);
    the others stay None. ``persist_cache`` false reads the zone disk cache
    but never writes or prunes it (the CLI writes nothing).
    """
    result = dict.fromkeys(FAMILIES)
    errors = {}
    paths = {"decals": (("c", 1), ("c", 0x101), ("c", 6)),
             "tracks": (("c", 1), ("c", 0x101), ("c", 9)),
             "zones": (("c", 1), ("c", 0x10B))}

    def track_info(track):
        properties = track.properties
        return TrackInfo(track.texture, tuple(track.points), tuple(track.widths),
            tuple((f.name, getattr(properties, f.name)) for f in fields(properties)),
            hashlib.sha256(track.to_bytes()).hexdigest())

    for family, path in paths.items():
        if family not in families:
            continue
        try:
            nodes = tree.find_all(path)
            if not nodes:
                continue
            if len(nodes) != 1:
                raise ValueError(f"Expected exactly one {family} leaf")
            if family == "decals":
                decoded = kernel.import_kernel_module("ted_decals").read_decals(tree)
                result[family] = tuple(DecalInfo(d.position, d.angle, d.scale, d.render_mode,
                                               d.intensity, d.picker) for d in decoded.decals)
            elif family == "tracks":
                decoded = kernel.import_kernel_module("ted_tracks").read_tracks(tree)
                result[family] = tuple(track_info(t) for t in decoded.tracks)
            else:
                fmt = kernel.import_kernel_module("ted_format")
                if not isinstance(nodes[0].body, fmt.RawBody):
                    raise ValueError("AI zones require a RawBody")
                result[family] = _zone_infos(nodes[0].body.payload, persist=persist_cache)
        except Exception as exc:
            errors[family] = kernel.error_message(exc)
    return result, errors


def hint_replacement(hints, index, token):
    """SetHintToken intent: retain the hint's position and weight.

    This is an intent/value helper, not a binary writer. Duplicate tokens are
    refused, and an unchanged combo selection is a no-op.
    """
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(hints):
        raise kernel.WriteRefusal("hint-resolution", "Select one existing hint")
    if token not in HINT_TOKENS:
        raise kernel.WriteRefusal("unknown-hint-token", "Choose an audited hint token")
    old, value = hints[index]
    if old == token:
        return tuple(hints)
    if any(t == token for t, _ in hints):
        raise kernel.WriteRefusal("duplicate-hint-token", "The zone already has this hint token")
    return tuple((token, value) if i == index else h for i, h in enumerate(hints))


class PendingTrack:
    """A track being drawn: owned by the Tracks controller, extended by the views."""

    def __init__(self):
        self.active = False
        self.points = []
