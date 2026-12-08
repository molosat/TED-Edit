"""UI-free terrain, object, field and feature edits with guarded save."""

import dataclasses
import functools
import hashlib
import logging
import operator
import os
import struct
import threading
import types
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, TypedDict, Unpack

import numpy as np

from . import camera_bookmarks, kernel, object_layers, protection, reference_image, sidecar as sidecars, spline_groups, verify
from .object_categories import UNCATEGORISED
from . import paths as path_records
from .changes import FULL, NOTHING, RESYNC, Change, object_delta, operation_ids
from .history import CHANGED, REVERTED, History, Stroke, _set as _private_set, _unset as _private_unset
from .model import MapModel, ObjectInfo

if TYPE_CHECKING:
    from .features import ZoneInfo

# X2: the whole-map form of reset_region, through the plane hook.
RESET_SLOPES = "Reset Passability (slope codes only)"
# X4: a stored path's Apply, one undo entry.
APPLY_PATH = "Apply path"
# X12 (P8-D8): a script run is one undo entry with this label, or nothing.
SCRIPT_LABEL = "Script"
SCRIPT_REFUSAL = "This command can't join the script's single undo entry; run it from its menu after the script"
# History.capture during a script run takes only the run's own planes
# (Ruling R28): the private record holds no window of any other.
CAPTURE_REFUSAL = "A script's undo entry holds only the heights, layers and passability planes"
# History.capture takes only a slice with step 1 whose int bounds lie inside
# the plane and hold at least one value (Ruling R30): refused with this text
# (a WriteRefusal in a run, a ValueError outside one) before anything is stored.
WINDOW_REFUSAL = "A capture window is a slice with step 1 inside the plane, holding at least one value"
# What only the document's own code replaces (Ruling R15): it sets them
# through MapDocument._own, which keeps the one record of what it produced.
# During a script run the record also holds a private copy of each plane
# and the items of each pending list (Ruling R18), and every document-owned
# operation, savepoint and the end of the run first check the live values
# against it (MapDocument._check_provenance).
OWNED_PLANES = ("heights", "layers", "passability")
# What a script run's end found (_ScriptRun.outcome, Ruling R31): CHANGED,
# the document differs from the run's start (one entry), or REVERTED, an edit
# that the run wrote and then wrote back (no entry; the Redo list is cleared,
# as any edit clears it, USER-GUIDE "One undo entry, or nothing"); "" is
# neither. Both are history.py's (its close takes the verdict, R32).
# During a run set_sidecar takes only a sidecar built from TED-Edit's own
# types (Ruling R32): no script-defined class, so no script code runs when
# the run's outcome or commit compares it.
# What the last edit transaction left (MapDocument._run_verdict, Rulings R31 and R32).
# ENTRY_KEPT and NO_ENTRY_KEPT mark a changed map; staged agent edits also use
# REVERTED to distinguish a write that cleared Redo from an untouched map.
ENTRY_KEPT, NO_ENTRY_KEPT = "entry kept", "no entry kept"
SIDECAR_TYPES_REFUSAL = ("A script's sidecar is built from TED-Edit's own types only "
                         "(no subclasses; tuples, not lists)")
OWNED_ATTRIBUTES = ("sidecar", "objects", "decals", "tracks", "zones")
OWNED = OWNED_PLANES + OWNED_ATTRIBUTES
OWNED_LISTS = ("pending_operations", "pending_object_ops", "pending_field_ops")
# Every ndarray the document hands out: the owned planes, the
# baked light plane and the protect mask. A script run's provenance check
# and a failed run's restore walk this one list: each array's dtype, shape,
# strides, flag, buffer and content, so no handed-out array has a weaker
# check than the planes'.
HANDED_OUT = OWNED_PLANES + ("light", "protected")
# The public attributes a script run records apart (Ruling R32): every one
# of the document's public attributes is part of the owned record, by
# identity, and each public list, dict and set by item identity; these have
# their own record already (OWNED and OWNED_LISTS: R15, R18; the callbacks:
# R24; the history: R21).
UNRECORDED = frozenset(OWNED + OWNED_LISTS + ("callbacks", "history"))
_CONTAINERS = (list, dict, set)
PLANE_CHANGED = "The script changed doc.{name} directly; write planes with write_plane() so the change is undoable"
ATTRIBUTE_REPLACED = "The script replaced doc.{name} directly; change it through the document's methods"
CACHE_CHANGED = "The script changed doc.{name} directly; change it through the document's methods"
TRANSFORM_IN_SCRIPT = ("Whole-map transforms can't run inside a script (they can't join its undo entry); "
                       "run them as commands from the Tools menu")


# Phase-1 outcomes of a save that installs a map file (_harden_before_install).
SIDECAR_SKIP = "skip"
SIDECAR_WRITE = "write"
SIDECAR_VERBATIM = "verbatim"


class SidecarBaseline:
    """The state of the sidecar beside this document's own map file as the
    document last adopted it from a read or wrote it: a SHA-256, ABSENT, or
    None (unknown: no own file, or the read failed). The one place its
    rules live:

    - ``adopted(state)``: a read whose contents the document took (open,
      recovery);
    - ``wrote(state)``: this document wrote that file successfully;
    - ``moved(state)``: the document's path changed (Save As, a copy that
      adopts its target), to what that route wrote or read at the new path;
    - ``guard(path, current)``: before any write of the own sidecar, the file
      must still be in that state (absent versus present included).

    A route that merely looks at the file never changes it."""

    __slots__ = ("state",)

    def __init__(self, state=None):
        self.state = state

    def adopted(self, state):
        self.state = state

    def wrote(self, state):
        self.state = state

    def moved(self, state):
        self.state = state

    def guard(self, path, current):
        if current != self.state:
            raise SaveRefused("sidecar-changed", f"{path.name} changed on disk since it was opened or saved "
                              "(another program wrote, created or deleted this map's data); "
                              "save under another name")


class AgentNotificationFailed(RuntimeError):
    """An agent edit completed, but its notification listeners failed."""


def _release_transaction_notifications(release: Callable[[int], None], depth: int,
                                       failures: list[str] | None) -> None:
    try:
        release(depth)
    except Exception as error:
        if failures is None:
            raise
        logging.getLogger(__name__).exception("Agent notification failed after commit")
        failures.append(f"{type(error).__name__}: {error}")


class SaveRefused(RuntimeError):
    def __init__(self, error_class: str, message: str):
        super().__init__(f"{error_class}: {message}")
        self.error_class = error_class


@dataclass(frozen=True)
class SaveResult:
    path: Path
    written: bool
    changed_planes: tuple[str, ...]
    cell_counts: dict[str, int]
    clamps: int
    lighting_recomputed: bool
    lighting_stale: bool
    backup_path: Path | None = None
    object_operations: int = 0
    field_operations: int = 0
    # The editor sidecar beside the map (P8-D4): written, or why it was not.
    sidecar_written: bool = False
    sidecar_error: str | None = None


@dataclass(frozen=True)
class MirrorResult:
    """What Mirror map half did: objects deleted from the target side,
    copies made, copies whose Team_NN type was renumbered, why Team_NN
    types were kept ('' when they were not), and other warnings."""
    deleted: int
    copied: int
    renumbered: int
    kept_types: str
    warnings: tuple[str, ...]


REPLACE_TYPE = "Replace type"
# Replace type (X3): the 0x4B0 values carried raw, each with the field key
# whose gate decides whether the new type holds it.
_CARRIED_FIELDS = (("object.owner", "owner"), ("object.health", "health"),
                   ("object.enable_level", "enable_level"), ("object.render_flags", "reflection"),
                   ("object.spawns_garrisons", "spawns_garrisons"), ("object.ai_usable", "ai_usable"))


def _template_behaviours(template):
    """The To template record's own Marker Hint (None without a 0x482 leaf)
    and Starting Object (None when not a pad), read from its bytes with the
    kernel readers' decoders: no staging."""
    templates = kernel.import_kernel_module("ted_templates")
    hints = kernel.import_kernel_module("ted_marker_hints")
    pads = kernel.import_kernel_module("ted_build_pads")
    try:
        _ted, record = templates.parse_record(template.record_bytes)
        children = list(getattr(record.body, "children", ()))
        hint = [node for node in children if node.type_id == 0x482]
        pad = [node for node in children if node.type_id == 0x476]
        if len(hint) > 1 or len(pad) > 1:
            raise ValueError("the record repeats a behaviour chunk")
        marker = hints._decode_hint(hint[0]) if hint else None
        starting = (struct.unpack_from("<I", pad[0].body.payload, pads._starting_offset(pad[0]))[0]
                    if pad else None)
    except Exception as exc:
        raise kernel.WriteRefusal(
            "replace-type", f"{template.type_name}: cannot read the template's behaviours: {exc}") from exc
    return {"marker_hint": marker, "starting_object": starting}


def _behaviour_writable(key, held, provider, type_name, owner, value):
    """Whether Replace type can write ``value`` as a new object's Marker Hint
    or Starting Object (``held``: the To template's own values). A Starting
    Object is checked against the carried ``owner``'s buildables of the To
    type; 0 (None) needs only a pad."""
    if key == "marker_hint":
        return MARKER_HINT_WRITES_VERIFIED
    if not STARTING_OBJECT_WRITES_VERIFIED or held["starting_object"] is None:
        return False
    if value == 0:
        return True
    catalogue = getattr(provider, "xml", None)
    if catalogue is None:
        return False
    from .templates import buildables_for
    names = buildables_for(catalogue, type_name, owner)
    if names is None:
        return False
    pads = kernel.import_kernel_module("ted_build_pads")
    return value in {pads.type_crc(n) for n in names}


@dataclass(frozen=True)
class ReplaceResult:
    """What Replace type did: old id -> new id in input order, how many
    targets were already of the type, and the optional fields the new type
    could not hold, by label and count."""
    mapping: dict
    skipped_same: int
    dropped: dict


# Replace type refuses rather than lose the owner, or let the To template's
# own Marker Hint or Starting Object stand in for the carried one.
_REPLACE_REQUIRED = frozenset({"owner", "marker_hint", "starting_object"})
_CARRIED_KEY = dict(_CARRIED_FIELDS)
CARRIED_NAMES = tuple(kernel_name for kernel_name, _key in _CARRIED_FIELDS)


def carried_raw(obj) -> tuple:
    """The raw 0x4B0 values an object carries (``Carried.raw``), by kernel
    name in ``_CARRIED_FIELDS`` order: read from the ``ObjectInfo`` alone
    (immutable), so a worker may read them."""
    get = dict(obj.fields).get
    return tuple([(name, value) for name in CARRIED_NAMES if (value := get(name)) is not None])


PLACE_PREFAB = "Place prefab"


@dataclass(frozen=True)
class Carried:
    """An object's values that Replace type and Place prefab carry to a new
    object: the raw 0x4B0 values by kernel name (``_CARRIED_FIELDS``), and
    its Marker Hint and Starting Object (None: it has none)."""
    raw: tuple
    marker_hint: str | None
    starting_object: int | None


@dataclass(frozen=True)
class PrefabPlacement:
    """One object of a placed prefab: the type, the world x and y, z (the
    height above the ground on land, the z on space), the rotation, the team
    entry (None: the template's) and the carried values."""
    choice: object
    x: float
    y: float
    z: float
    rotation: tuple
    team_entry: bool | None
    carried: Carried


@dataclass(frozen=True)
class PrefabResult:
    """What Place prefab did: the new ids in placement order (off-map
    placements left out), how many were off the map, and the carried fields
    the new types could not hold, by label and count."""
    ids: tuple
    off_map: int
    dropped: dict


IMPORT_REGION = "Import region"


@dataclass(frozen=True)
class RegionResult:
    """What Import region did: the clones' new ids, the vertices changed per
    plane, the slot names added and the existing objects reseated."""
    ids: tuple
    changed: dict
    names_added: tuple
    reseated: int


@dataclass(frozen=True)
class MirrorPlan:
    """The objects Mirror map half deletes and the copies it makes:
    ``copies`` are (source object, x, y, image index, heading)."""
    deleted: tuple
    copies: tuple
    sources: int
    off_grid: int
    # Locked or hidden objects on the target side: kept, not deleted (P8-D11).
    protected_kept: int = 0


@dataclass(frozen=True, eq=False)
class PathPlan:
    """Everything an Apply path writes (X4), computed by ``plan_path``
    without touching the document; ``apply_path`` commits it. ``restored``
    holds full planes after the restore rule, ``final`` the values over
    ``rows, cols`` (the record's box and the new window), ``touched`` the
    flat indices of the new footprint."""
    revision: int
    sidecar: object
    index: int | None
    path: object
    rows: slice
    cols: slice
    restored: dict
    final: dict
    touched: np.ndarray
    kept: dict
    carry: dict
    kept_vertices: int
    protected_kept: int
    clamps: int
    stale_record: bool
    old_track: int | None
    track_lost: bool
    track_points: tuple | None
    offsets: dict


@dataclass(frozen=True)
class PathResult:
    changed: int
    reseated: int
    track: int | None
    kept_vertices: int
    protected_kept: int
    clamps: int
    track_lost: bool
    stale_record: bool
    river_cells: int


class _Unchanged(Exception):
    """Raised inside an Apply path group that ended where it started (the
    same recipe re-applied: its track deleted and made again identically),
    so the group is dropped and no entry is made (P7-D5)."""


def _union(a, b):
    if a is None:
        return b
    return slice(min(a.start, b.start), max(a.stop, b.stop))


def _mean3(plane):
    """The Smooth brush's 3 x 3 mean over a whole plane (missing neighbours
    at the border contribute neither sum nor count), rounded as it rounds."""
    values = plane.astype(np.float64)
    padded, valid = np.pad(values, 1), np.pad(np.ones_like(values), 1)
    total, count = np.zeros_like(values), np.zeros_like(values)
    rows, cols = values.shape
    for dy in range(3):
        for dx in range(3):
            total += padded[dy:dy + rows, dx:dx + cols]
            count += valid[dy:dy + rows, dx:dx + cols]
    return np.clip(np.rint(total / count), -32768, 32767).astype(plane.dtype)


def _bbox(mask):
    rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


@dataclass(frozen=True)
class ObjectClipboardEntry:
    """Captured record clone, binary32 relative position and copied rotation."""
    source: ObjectInfo
    position: tuple
    rotation: tuple
    index: object = None
    template: object = None
    record_bytes: bytes = b""
    kind: str = "land"
    copied_group: object_layers.CopiedGroup | None = None


PLAYABLE_BOUNDS = {"map.playable_min": "map.playable_max", "map.playable_max": "map.playable_min"}

# Phase 6 M3 (G16): the Marker Hint and Starting Object writers were gated
# until the comparison with the editor's pass16 saves (pass54 §5, lead
# confirmed 2026-10-21), as OBJECT_WRITES_VERIFIED was for the position and
# rotation writers. The flags stay as the switch a failed live load resets.
MARKER_HINT_WRITES_VERIFIED = True
STARTING_OBJECT_WRITES_VERIFIED = True


def _read_playable_bounds(tree, kind="land"):
    """The c:1/c:103 playable pair: land minis 5/6; space 7/8 (a space
    record's 4/5 are the outer extent and 6 is absent, ted_fields s-series)."""
    canvas = kernel.import_kernel_module("ted_canvas")
    nodes = tree.find_all(canvas.BOUNDS_PATH)
    if not nodes:
        return None
    minis = canvas._minis_by_id(nodes[0], "playable bounds")
    keys = (7, 8) if kind == "space" else (5, 6)
    return tuple(_corner_xy(minis, key, canvas) for key in keys)


def _corner_xy(minis, key, canvas=None):
    """(x, y) of one playable corner mini, read strictly: one twelve-byte
    payload of three finite floats (ted_canvas._vec3_mini), else a
    CanvasRefusal. The one corner reader of playable_bounds and the bounds
    gate (a scalar variant or any other form is no rectangle corner)."""
    canvas = canvas or kernel.import_kernel_module("ted_canvas")
    return tuple(canvas._vec3_mini(minis, key, "playable bounds")[:2])


class _Payload:
    __slots__ = ("payload",)

    def __init__(self, payload):
        self.payload = payload


def _read_map_bounds(tree, kind):
    """Bounds minis of c:1/c:103: land playable 5/6; space extent 4/5 and
    playable 7/8 (OBSERVED against the traced lines). None when absent, a
    pair None when either of its minis is."""
    canvas = kernel.import_kernel_module("ted_canvas")
    nodes = tree.find_all(canvas.BOUNDS_PATH)
    if not nodes:
        return None
    minis = canvas._minis_by_id(nodes[0], "map bounds")

    def pair(a, b):
        if a not in minis or b not in minis:
            return None
        return tuple(tuple(canvas._vec3_mini(minis, key, "map bounds")[:2]) for key in (a, b))
    if kind == "space":
        return {"extent": pair(4, 5), "playable": pair(7, 8)}
    return {"playable": pair(5, 6)}


def _opened_planes(opened):
    """open_document's terrain planes, keyed as kernel.terrain_planes."""
    return {"heights": opened.heights, "layers": opened.model.layers,
            "light": opened.model.light, "passability": opened.model.passability}


def _require_verified(check):
    """Run the preview's owed whole-file checks (verify.PreviewCheck) unless
    they ran; refuse the write unless they passed.

    None is the one other accepted value: the document sets it only for
    bytes the kernel's full gates produced (an open, a save, a full-path edit
    on a verified pair, a replay from the verified checkpoint)."""
    if check is None:
        return
    if check.ensure() == verify.VERIFIED and check.verified:
        return
    if check.state == verify.VERIFIED:
        reason = "it is marked verified without a recorded proof"
    else:
        reason = f"the kernel's whole-file check failed: {check.error or 'not verified'}"
        if check.cause is not None and check.cause is not check:
            reason += " (in an earlier edit this one depends on)"
    raise SaveRefused(UNVERIFIED, f"the edited map is not verified ({reason}); replay the edits "
                                  f"from the last verified state before saving")


# How many object previews keep their behaviour reads (MapDocument._behaviour_read).
BEHAVIOUR_CACHES = 4

# SaveRefused.error_class of a write refused because the preview failed verification.
UNVERIFIED = "unverified-edit"


# How many saves a replay can start from (MapDocument._save_points).
SAVE_POINTS = 4

# How many baking saves' lighting copies the replay base may owe before the
# idle settle (MapDocument.settle_replay_base) makes the oldest one: each
# held copy keeps a map's bytes alive, each copy made costs a lighting copy
# (about 0.4 s on a large map), and neither happens in a save.
ROOT_COPIES_HELD = 4


def _light_differs(light, replayed):
    """Whether a replay's light plane needs the document's light copied in."""
    return (light is not None and replayed is not None and light.shape == replayed.shape
            and not np.array_equal(light, replayed))


def _replay(base, operations, path, light, preview, checkpoint=None, *, planes=None):
    """Replay the operations; returns (bytes, opened, checkpoint) for the next replay.

    With ``planes`` (kernel.terrain_planes or a reader like it), returns
    (bytes, their terrain planes, checkpoint) instead: a replay whose bytes
    equal ``preview`` (a verified preview; the replay ran every full gate)
    and whose light needs no copy returns the preview and ``planes(preview)``,
    from the preview's parse, rather than opening equal bytes again."""
    current, checkpoint = kernel.stage_operations_from(checkpoint, base, operations)
    if planes is not None and (current is preview or current == preview):
        read = planes(preview)
        if read["heights"] is not None and not _light_differs(light, read["light"]):
            return preview, read, checkpoint
    opened = kernel.open_document(path, current)
    # A resized bake cannot be copied into the differently sized original
    # checkpoint. Restore its read-only light on the current replay grid.
    if _light_differs(light, opened.model.light):
        current = kernel.retain_baked_lighting(current, preview)
        opened = kernel.open_document(path, current)
    return current, (opened if planes is None else _opened_planes(opened)), checkpoint


def _copied_base(base, copies):
    """``base`` with the light of each baking save in ``copies`` copied in,
    in order (kernel.retain_baked_lighting), as each save copied it before."""
    for baked in copies:
        base = kernel.retain_baked_lighting(base, baked)
    return base


def _group_boundary(operations, index):
    """kernel._group_boundary(operations, index) from the two operations
    around ``index`` alone: a replay group (kernel._object_groups) is a run of
    one family's operations of one batch, so ``index`` splits one only when
    the operations on both sides of it share a family and a batch."""
    if index <= 0 or index >= len(operations):
        return True
    before, after = operations[index - 1], operations[index]
    family = kernel._object_family(before)
    return not (family is not None and before.batch is not None
                and kernel._object_family(after) is family and after.batch == before.batch)


def _extends(operations, prefix):
    """Whether ``operations`` start with exactly the operation objects of
    ``prefix`` and split from the rest on a replay group boundary."""
    return (len(prefix) <= len(operations) and all(map(operator.is_, prefix, operations))
            and _group_boundary(operations, len(prefix)))


def _independent_of_light_copy(op):
    """Whether ``op`` neither reads nor writes anything the lighting copy
    (kernel.retain_baked_lighting) reads or writes, so a copy made after it
    gives the bytes and refusals of a copy made before it.

    The copy reads and writes the terrain grid's cells (c:1/c:101/c:5: every
    cell's light byte, its heights and layer indices restored through their
    writers), the shadow-valid flag in c:1/c:101/c:0, the grid's dimensions
    and the layer table (c:1/c:101/c:2), against which changed layer indices
    resolve. Allowed:
    - the local object edits (records, team and index data, base markers);
    - zone, track and decal edits (their own chunks; a track's height reads
      see the same heights either way, since the copy restores them);
    - height and passability brush windows: the passability plane is its
      own chunk, and the height writer's masked samples carry no check that
      reads light, layers or the table (its differential and registry gates
      compare the height bits only), while the copy restores those samples.
    Everything else is excluded: layer brush windows (their indices resolve
    against the table, as the copy's do), settings fields (layer names,
    dimensions, the flag's chunk), environment and material set loads, and
    map transforms (dimensions, light)."""
    from .features import FeatureOperation
    if isinstance(op, kernel.PlaneOperation):
        return op.name in ("heights", "passability")
    if isinstance(op, FeatureOperation):
        return op.command in _LIGHT_COPY_INDEPENDENT_FEATURES.get(op.family, ())
    return kernel._local_object_operation(op)


# The feature commands reviewed as writing only their own family's chunks (or
# the passability plane, for river passability). A new family or command is
# excluded until it is reviewed and added here; a test pins this against
# features.GATES so additions surface.
_LIGHT_COPY_INDEPENDENT_FEATURES = {
    "decals": frozenset({"add", "place_centre", "move", "rotate", "scale", "set", "delete"}),
    "tracks": frozenset({"add", "new_track", "set_texture", "add_point", "move_point", "delete_point",
                         "set", "set_point", "set_width", "delete", "apply_river_passability"}),
    "zones": frozenset({"add", "delete", "paint_cells", "erase_cells", "connect", "disconnect",
                        "set_centre", "set_colour", "reset_connections", "auto_connect", "generate", "set",
                        "add_hint", "set_hint_value", "remove_hint", "replace_hint"}),
}


def _replay_planes(data):
    """kernel.terrain_planes of ``data`` for a worker's replay: from the cached
    parse or a fresh one, with no cache or grid memo displaced."""
    fmt = kernel.import_kernel_module("ted_format")
    return kernel._tree_planes(kernel._staging_tree(data, fmt, writes=False), kernel._decoded_height_grid)


def footprint_refusal(type_crc, state):
    """The WriteRefusal "footprint-unknown" naming the type when ``state``
    (a footprint state) failed to resolve, else None. Raised by
    MapDocument.known_footprint, which applies it to the current state
    before staging; a tool's preview applies it to its retained states to
    show the same reason, and never stages on them."""
    from .placement_tools import is_unresolved
    if not is_unresolved(state):
        return None
    name = state.type_name or f"type {int(type_crc):#010x}"
    reason = f" ({state.reason})" if state.reason else ""
    return kernel.WriteRefusal(
        "footprint-unknown", f"the obstacle footprint of {name} could not be read{reason}; "
        "Cell Snap and Skip occupied need every footprint they consult")


# A guarded attribute a script deleted (getattr's default in the R18 check).
_MISSING = object()


class ScriptDirectWrite(Exception):
    """A script run's document is not what the document's own operations
    produced: a refusal raised before anything is snapshotted or changed
    (Ruling R18)."""


def _frozen_mask(mask):
    """``mask`` over an immutable buffer: read-only, and no reference to it
    can be made writable again (a cached mask the document hands out)."""
    return np.frombuffer(mask.tobytes(), dtype=mask.dtype).reshape(mask.shape)


# The plain values a script-passed record may hold (Ruling R32): Python's
# own scalars and numpy's own scalar types, never a subclass.
_EXACT_ATOMS = frozenset((str, int, float, bool, complex, bytes, type(None))) | frozenset(
    kind for kind in vars(np).values()
    if isinstance(kind, type) and issubclass(kind, np.generic) and kind.__module__ == "numpy")
_exact_records = None


def _exact_value(value, depth=0):
    """Whether ``value`` is built only from exact immutable types:
    _EXACT_ATOMS, tuples and frozensets of them, and the sidecar's own
    frozen dataclasses (those of tededit.sidecar, object_layers, paths,
    reference_image and camera_bookmarks), the shapes sidecar.read produces. No dict, list or
    set: a script could change one after it was taken (Ruling R32). Only
    types are inspected and exact containers walked, so no method a script
    defined is called."""
    global _exact_records
    kind = type(value)
    if kind in _EXACT_ATOMS:
        return True
    if depth > 32:
        return False
    if kind is tuple or kind is frozenset:
        return all(_exact_value(item, depth + 1) for item in value)
    if _exact_records is None:
        _exact_records = frozenset(
            record for module in (sidecars, object_layers, path_records, reference_image, camera_bookmarks)
            for record in vars(module).values()
            if isinstance(record, type) and dataclasses.is_dataclass(record) and record.__module__ == module.__name__
            and record.__dataclass_params__.frozen)
    if kind in _exact_records:
        return all(_exact_value(getattr(value, f.name), depth + 1) for f in dataclasses.fields(kind))
    return False


def _items(container):
    """A public list's, set's or dict's items (a dict's as (key, value)
    pairs), for comparison by identity; nothing a script defined is called."""
    return tuple(dict.items(container)) if type(container) is dict else tuple(container)


def _same_contents(container, items):
    """Whether ``container`` holds exactly ``items`` (``_items``), item by
    item by identity."""
    if type(container) is dict:
        return len(container) == len(items) and all(
            a is k and b is v for (a, b), (k, v) in zip(dict.items(container), items))
    return _same_items(tuple(container), items)


def _same_items(live, items):
    """Whether the list ``live`` holds exactly the objects ``items`` (a
    tuple), item by item by identity: an item that compares equal to
    everything is still not the document's own."""
    return len(live) == len(items) and all(a is b for a, b in zip(live, items))


def _buffer_chain(array):
    """The objects behind ``array``'s memory: its base, that base's base
    while it is an array, and the buffer at the end."""
    chain = []
    base = array.base
    while base is not None:
        chain.append(base)
        base = base.base if isinstance(base, np.ndarray) else None
    # An array's memory moves only with its base (numpy refuses assigning
    # .data; __setstate__ and a reallocating resize replace or drop the
    # base, or change the shape), so the chain stands for the buffer.
    return tuple(chain)


class _OwnedPlane:
    """One plane as the document owns it during a script run: the array
    object it handed out, that object's metadata, buffer and flag before
    the run, and a private copy of the content its own operations produced."""

    __slots__ = ("array", "dtype", "shape", "strides", "writeable", "copy", "chain")

    def __init__(self, array):
        self.array = array
        self.dtype, self.shape, self.strides = array.dtype, array.shape, array.strides
        self.writeable = bool(array.flags.writeable)
        self.chain = _buffer_chain(array)
        self.copy = np.array(array, copy=True, order="C")
        array.flags.writeable = False

    def intact(self):
        """Whether the handed-out object still has its own metadata and
        buffer (its content may differ: a restore overwrites every sample)."""
        array = self.array
        return (array.dtype == self.dtype and array.shape == self.shape and array.strides == self.strides
                and array.flags.c_contiguous and _same_items(_buffer_chain(array), self.chain))


class _FrozenArray:
    """A handed-out array the document never writes during a run (the baked
    light plane, the protect mask; a review): the object, its
    metadata, flag and buffer before the run. Over an immutable buffer
    (bytes, as ``_readonly`` and ``_frozen_mask`` build them) the same
    buffer behind the same metadata is the same content, so no copy is taken;
    any other array keeps a private copy, compared as a plane's is.
    ``restored`` is a fresh object with the recorded metadata."""

    __slots__ = ("array", "dtype", "shape", "strides", "writeable", "chain", "copy", "spare")

    def __init__(self, array):
        self.array = array
        self.dtype, self.shape, self.strides = array.dtype, array.shape, array.strides
        self.writeable = bool(array.flags.writeable)
        self.chain = _buffer_chain(array)
        immutable = bool(self.chain) and type(self.chain[-1]) is bytes and not self.writeable
        self.copy = None if immutable else np.array(array, copy=True, order="C")
        self.spare = array.view() if immutable else None

    def intact(self):
        array = self.array
        return (array.dtype == self.dtype and array.shape == self.shape and array.strides == self.strides
                and bool(array.flags.writeable) == self.writeable
                and _same_items(_buffer_chain(array), self.chain)
                and (self.copy is None or np.array_equal(array, self.copy)))

    def restored(self):
        return self.spare if self.copy is None else self.copy.copy()


# The object snapshot's items (MapDocument._object_snapshot) a run's outcome
# reads: the content (the objects, the preview bytes every
# object, field and feature operation stages, the decals, tracks and zones,
# the transform state and the sidecar), and the logs of the operations
# applied (the object, field and ordered lists). The settings signature
# (read from the preview bytes, None until first computed), the preview
# check and the preview origin are derived caches: never compared.
_SNAPSHOT_CONTENT = (1, 2, 6, 7, 8, 9, 12)
_SNAPSHOT_LOGS = (0, 3, 4)


class _ScriptRun:
    """The owned record's run-only part (Ruling R18): the planes' private
    copies, each pending list's object and items, the protect mask cache as
    the run found it, the depth of document-owned operations, the history
    and the stroke script_run opened (Ruling R21), and the document's and
    the history's callback lists as the run found them (Ruling R24).

    It is also the run's private transaction (Ruling R26): the label, the
    before windows History.capture takes during the run (``windows``), the
    object snapshot of the first capture, the redo stack the run found and
    the history's public fields at the start (``settings``: max_entries,
    evicted and the rest). Commit and rollback read only these, never the
    public stroke's contents or the live settings. Held as the document's
    private ``_run``: no public attribute of the document or the history
    reaches it."""

    __slots__ = ("planes", "lists", "hooks", "memo", "depth", "stroke", "history",
                 "label", "windows", "objects_before", "redo_before", "settings",
                 "public", "contents", "start", "start_contents", "frozen", "start_mask", "touched")

    def __init__(self):
        self.planes = {}
        self.lists = {}
        self.hooks = ()
        self.memo = None
        self.depth = 0
        self.stroke = None
        self.history = None
        self.label = None
        self.windows = {}
        self.objects_before = None
        self.redo_before = ()
        self.settings = {}
        # The document's public state (Ruling R32): every public attribute
        # not in UNRECORDED by identity, and each public container's items
        # ({name: (container, items)}), as the document's own writes left
        # them (``public``, ``contents``, kept by MapDocument._write) and as
        # the run found them (``start``, ``start_contents``, for a failure).
        self.public = {}
        self.contents = {}
        self.start = {}
        self.start_contents = {}
        # The handed-out arrays the document does not write in a run
        #: {name: _FrozenArray}
        # as the document's own code last set them, and the protect mask
        # the run found (``start_mask``), for a failed run's restore.
        self.frozen = {}
        self.start_mask = None
        # Whether an owned operation applied an edit: set by
        # the document's own writers (MapDocument._own, _write_window), so a
        # change written back still counts as touched, and a capture alone
        # never does.
        self.touched = False

    def entry(self):
        """A fresh Stroke holding the transaction (for History's commit or
        rollback); no script code ever sees it."""
        return Stroke(self.label, planes=dict(self.windows), objects_before=self.objects_before,
                      redo_before=self.redo_before)

    def empty(self):
        """Whether the run captured nothing."""
        return not self.windows and self.objects_before is None

    def outcome(self, document):
        """What the run did, the one
        answer the commit and the result's summary read, from the final
        content against the private before-record, the same for every kind
        (planes, objects, fields, the sidecar):

        - CHANGED: a captured window's bytes or an item of the snapshot's
          content (_SNAPSHOT_CONTENT) differ from the run's start;
        - REVERTED: an owned operation applied an edit (``touched``, or a
          content item replaced or an operation log grown) and the content
          is as the run found it: no entry, the Redo list cleared;
        - "": nothing was applied (a run that captured nothing, or only
          snapshots): rolled back with the Redo list kept.

        Read after the end check, so the live document is the owned record.
        A run that captured nothing answers at once; otherwise only the
        captured windows are compared, and each snapshot item by identity
        first. No script code runs here (Ruling R32): the windows are the
        document's own arrays, the logs compare item by item by identity
        (a run only appends to them), and every content item is a kernel
        value, bytes, or a sidecar set_sidecar took only when built from
        exact immutable types."""
        if self.empty():
            return ""
        for name, change in self.windows.items():
            if not np.array_equal(getattr(document, name)[change.rows, change.columns], change.before):
                return CHANGED
        touched = self.touched
        before = self.objects_before
        if before is None:
            return REVERTED if touched else ""
        after = document._object_snapshot()
        for index in _SNAPSHOT_CONTENT:
            a, b = before[index], after[index]
            if a is b:
                continue
            touched = True
            if not a == b:
                return CHANGED
        if not touched:
            touched = any(not _same_items(after[index], before[index]) for index in _SNAPSHOT_LOGS)
        return REVERTED if touched else ""


def _reinstate_history(history, settings, keep=()):
    """The history's public fields back to ``settings`` (the run's start),
    by identity, through the private path, and a public field the script
    added removed; the names in ``keep`` (set by the commit or rollback
    itself) are left as they are (Ruling R26)."""
    public = vars(history)
    for name in [name for name in public if not name.startswith("_") and name not in settings]:
        _private_unset(history, name)
    for name, value in settings.items():
        if name not in keep and public.get(name, _MISSING) is not value:
            _private_set(history, name, value)


def _owned_operation(method):
    """A document-owned operation (Ruling R18). During a script run its
    entry checks the live document against the owned record before
    anything is snapshotted or changed, and its exit records the pending
    lists it produced (MapDocument._owned_call). Outside a run, or nested
    inside another owned operation, it is the method itself."""

    @functools.wraps(method)
    def operation(self, *args, **kwargs):
        run = self._run
        if run is None or run.depth:
            return method(self, *args, **kwargs)
        return self._owned_call(method, self, *args, **kwargs)
    return operation


class DocumentOptions(TypedDict, total=False):
    """The keyword options open, from_bytes and new pass on to MapDocument.__init__."""
    max_entries: int
    persist_cache: bool


class NewDocumentOptions(DocumentOptions, total=False):
    """new's keyword options: path reaches from_bytes only when the caller gives one, so its own default holds."""
    path: str | Path | None


# MapDocument's mixins import the helpers above from this module, so they are imported here, below them;
# import MapDocument from this module, never a mixin module first.
from .document_script_runs import MapDocumentScriptRuns  # noqa: E402
from .document_save import MapDocumentSave  # noqa: E402
from .document_terrain import MapDocumentTerrain  # noqa: E402
from .document_objects import MapDocumentObjects  # noqa: E402


class MapDocument(MapDocumentScriptRuns, MapDocumentSave, MapDocumentTerrain, MapDocumentObjects):
    """Heights are exact s16 samples; brush amounts and model heights are world units.

    Callbacks receive this document after edits, undo/redo and successful save.
    Array edits are detectable by dirty/save; use brushes for tracked history
    and notifications. Clamp accounting counts brush saturation attempts since
    the last successful save, including attempts later undone.
    """

    # The owned record's run-only part while a script run holds the document
    # (_ScriptRun, Ruling R18); None outside a run. It is also the run flag
    # (Ruling R22): only script_run sets and clears it (_begin_owned_run,
    # _end_owned_run), and while it is set every public entry point that
    # RUN_ADMITTED does not list is refused before it touches anything.
    _run = None
    # The one History stroke-control function script_run is issuing
    # (_issue_stroke), else None: the run guard admits that function alone,
    # by identity, and spends the token on entry, before the call can
    # dispatch anything (Rulings R20, R22, R23).
    _run_issued = None
    # The edit transaction's outcome after its writes and history are settled.
    _run_verdict = ""

    def __setattr__(self, name, value):
        """During a script run every public attribute (no leading ``_``) is
        read-only (Ruling R29): an assignment is refused before anything
        changes. The document's own code writes through ``_private_set``."""
        if self._run is not None and name[:1] != "_":
            raise kernel.WriteRefusal("script", SCRIPT_REFUSAL)
        _private_set(self, name, value)

    def __delattr__(self, name):
        """As ``__setattr__``: a public attribute is not deleted during a run."""
        if self._run is not None and name[:1] != "_":
            raise kernel.WriteRefusal("script", SCRIPT_REFUSAL)
        _private_unset(self, name)

    def __init__(self, path: str | Path | None, data: bytes | None = None, *, max_entries: int = 200,
                 persist_cache: bool = True):
        # persist_cache false: the open writes no disk cache (the CLI, which
        # writes nothing; a review).
        # The flag is passed only when it is off, so the open's call (which
        # tests replace) is unchanged otherwise.
        opened = (kernel.open_document(path, data) if persist_cache
                  else kernel.open_document(path, data, persist_cache=False))
        self.user_defined_zone_ids: set[int] = set()
        self.path = Path(path) if path is not None else None
        self.original_bytes = opened.original_bytes
        self.tree = opened.tree
        self.width, self.height = opened.model.width, opened.model.height
        self.height_scale = opened.height_scale
        self.known_codes = opened.known_codes
        self.layer_names = opened.model.layer_names
        # Lowercase texture stems from game data; the window fills it in.
        self.texture_catalog = None
        # The agent's last plan_layout result; only tededit/agent/tools_layout reads or writes it.
        self._agent_layout_plan: object | None = None
        # The hook for a type's obstacle footprint (placement_tools.
        # obstacle_footprint: dims, None or Unresolved); the window fills it
        # in. Nothing else calls it: edits read known_footprint, which
        # refuses a failed one; the analysis layers read footprint_state.
        self.obstacle_footprint = lambda type_crc: None
        # The revision of the hook's answers: the
        # window moves it on every footprint delivery, success or failure,
        # and on a game or catalogue change. The tools' per-session caches
        # (previews only) are dropped when it moves.
        self.footprint_revision = lambda: 0
        # The type's Layer_Z_Adjust from the game XML (0 when unset), None
        # without a catalogue: Vertical Offset refuses then (pass54 §3).
        self.layer_z_adjust = lambda type_crc: None
        # (radius, passability bits) of a raised base shield type, else None;
        # the window fills it in (placement_tools.shield_occupation).
        self.shield_occupation = lambda type_crc: None
        # (dims, triangles) of the editor's runtime occupancy of a type
        # (placement_tools.occupancy), None for a type that occupies nothing.
        self.occupancy = lambda type_crc: None
        self._owned = {}
        self.errors, self.kind = dict(opened.model.errors), opened.model.kind
        self.space_extent = opened.model.space_extent
        self._own(objects=opened.model.objects, decals=opened.model.decals, tracks=opened.model.tracks,
                  zones=opened.model.zones,
                  heights=None if opened.heights is None else opened.heights.copy(),
                  layers=None if opened.model.layers is None else opened.model.layers.copy(),
                  passability=None if opened.model.passability is None else opened.model.passability.copy())
        self.light = self._readonly(opened.model.light)
        self._saved = self._snapshots()
        self._lit_heights = None if self.heights is None else self.heights.copy()
        # The lit heights of the light on disk while the preview holds an
        # in-session bake (compute_shadows); None when the two agree.
        self._file_lit_heights = None
        # Live colour preview (I11): {kernel field name: (r, g, b)} the 3D
        # view reads in place of the record; never part of the bytes,
        # the history or the dirty state. settings_revision carries it.
        self.colour_overrides = {}
        # Set by recover: the autosaved copy's light was stale for its heights.
        self.recovered_lighting_stale = False
        # Set by recover: the map file changed after the autosaved edits began.
        self.source_changed = False
        self.clamps = 0
        self.callbacks = []
        self._held = 0                 # notifications held by _hold_notifications()
        self._held_pending = False
        # The Change being notified (changes.py), None outside a notification;
        # held and open-stroke changes merge until they are sent.
        self.change = None
        self._held_change = None
        self._stroke_change = None
        # Callbacks a failed dispatch did not reach (or that raised): each
        # gets RESYNC at the next notification or redeliver(). A failed
        # dispatch calls every recovery hook (an owner schedules redeliver).
        self._missed = set()
        self.recovery_hooks = []
        # What the last dispatch showed; a save compares what it adopted.
        self._shown = None
        # One more per notification; dirty's comparison is kept per revision.
        self.revision = 0
        self._dirty_memo = None
        self.history = History(self, max_entries)
        # True while script_run() holds its one "Script" stroke open (X12).
        self.script_running = False
        # Phase 7 seeded gestures (P7-D7): not saved, so every open starts at 0.
        self.gesture_counter = 0
        self.pending_object_ops = []
        self.pending_field_ops = []
        self.pending_operations = []
        self._object_preview_bytes = self.original_bytes
        # The replay base of a state no save holds: the operations it holds
        # (none: the opened bytes; else the oldest save every reachable state
        # extends, _settle_root), its bytes, and the bytes of each baking save
        # since, whose light that base still owes (_object_base_bytes copies it
        # in when a replay needs it, settle_replay_base at idle past
        # ROOT_COPIES_HELD). A copy made at idle that refused is kept as the
        # refusal the replay that needs the base raises.
        self._root_prefix, self._root_base, self._root_copies = (), self.original_bytes, ()
        self._root_refusal = None
        # (operations, saved bytes) of recent saves, oldest first: a replay of
        # operations that extend a save's starts from its bytes (SAVE_POINTS).
        self._save_points = ()
        # (operations, bytes) the preview was staged from: the opened bytes,
        # a save, or a replay's base. It travels with the preview bytes, in
        # the undo snapshots too.
        self._preview_origin = ((), self.original_bytes)
        # The whole-file verification the preview still owes (verify.PreviewCheck),
        # None for a verified preview. It travels with the preview bytes,
        # in the undo snapshots too.
        self._check = None
        # The last replay of pending_operations, which the next one resumes from.
        self._replay_checkpoint = None
        self._read_cache_revision = None
        self._derived_reads = {}
        self._saved_objects = self.objects
        self._saved_object_ops = ()
        self._saved_features = (self.decals, self.tracks, self.zones)
        self.selection = set()
        self._settings_signature = self._saved_settings_signature = None
        self._initial_settings_signature = None
        self.height_reference_range: tuple[float, float] = tuple(map(float, self.height_range())) if self.heights is not None else (0.0, 0.0)
        self.original_limits = False
        self._transform_state = self._saved_transform_state = self._transform_snapshot()
        # {type CRC: category name} from the catalogue and per-mod overrides; None, or a CRC
        # missing from it, resolves to Uncategorised, which can be hidden and locked like any category.
        self._category_lookup: dict[int, str] | None = None
        self._category_roster: tuple | None = None
        self._automatic_layers: Mapping[int, str] | None = None
        # The editor sidecar (P8-D4): document state, in every undo snapshot.
        sidecar, self.sidecar_messages = self._read_sidecar(self.path)
        self._own(sidecar=sidecar)
        self._saved_sidecar = self.sidecar
        self._protected_memo = None

    @property
    def automatic_layers(self) -> Mapping[int, str] | None:
        """Categories of the map's current types, or None before game data is attached."""
        if self._category_lookup is None:
            return None
        objects = self.objects
        if self._category_roster is not objects:
            names = {placed.type_crc: self.category_of_type(placed.type_crc) for placed in objects}
            if names != self._automatic_layers:
                self._automatic_layers = types.MappingProxyType(names)
            self._category_roster = objects
        return self._automatic_layers

    @automatic_layers.setter
    def automatic_layers(self, lookup: dict[int, str] | None) -> None:
        if lookup is not self._category_lookup:
            self._category_lookup = lookup
            self._category_roster = None

    def category_of_type(self, type_crc: int) -> str:
        if self._category_lookup is None:
            return UNCATEGORISED
        return self._category_lookup.get(type_crc, UNCATEGORISED)

    def _read_sidecar(self, path):
        # A save that would write the own sidecar refuses when the file is
        # no longer as this read found it (SidecarBaseline).
        self._sidecar_baseline = SidecarBaseline()
        self._raw_sidecar = (sidecars.Sidecar(), ())
        if path is None:
            return sidecars.Sidecar(), ()
        value, messages, state = sidecars.read_state(sidecars.path_for(path))
        self._sidecar_baseline.adopted(state)
        self._raw_sidecar = (value, messages)        # as read, unbound (recovery binds it again)
        return self._validated_sidecar(value, messages)

    def _validated_sidecar(self, value: sidecars.Sidecar, messages: tuple[str, ...] = (), *,
                           data: bytes | None = None) -> tuple[sidecars.Sidecar, tuple[str, ...]]:
        if self.heights is not None:
            value, dropped = sidecars.validate(value, self.heights.shape)
            messages = (*messages, *(f"Sidecar: {text}" for text in dropped))
        # Memberships are used only when bound to these objects: the map
        # bytes the sections name, or each member's record proof (P8-K1:
        # ids are reused, and the map always wins); the others are held.
        # ``data``: the bytes the roster was read from, when they are not
        # original_bytes (recovery).
        digest = (hashlib.sha256(self.original_bytes if data is None else data).hexdigest()
                  if object_layers.has_members(value) else None)
        value, unproven, held = object_layers.check(value, self.objects, map_digest=digest)
        messages = (*messages, *(f"Sidecar: {text}" for text in object_layers.check_messages(unproven, held)))
        split: tuple[object_layers.Group, ...] = object_layers.split_groups(value)
        if split:
            names: str = ", ".join(group.name for group in split)
            messages = (*messages, f"Sidecar: Groups split across layers: {names}. "
                                   "Assign a member to reunite its group.")
        roster_bytes: bytes = self.original_bytes if data is None else data
        return spline_groups.prune_members(value, self.objects, roster_bytes), tuple(messages)

    @property
    def protected(self):
        """The protected-vertex mask of the sidecar's regions (X1), None
        without regions; kept while the regions and the grid are the same.
        The cached mask is read-only over an immutable buffer, so no one it
        is handed to (a script included, Ruling R18) can write it."""
        if self.heights is None or not self.sidecar.protect:
            return None
        key = (self.sidecar.protect, self.heights.shape)
        memo = self._protected_memo
        if memo is None or memo[0] != key:
            memo = self._protected_memo = (key, _frozen_mask(protection.protected_mask(*key)))
            run = self._run
            if run is not None:
                run.frozen["protected"] = _FrozenArray(memo[1])     # the document's own mask
        return memo[1]

    def set_sidecar(self, value, *, label) -> bool:
        """Replace the sidecar as one undo entry (or inside the open gesture).
        During a script run only a sidecar built from TED-Edit's own types
        is taken, refused before it is compared (Ruling R32)."""
        if self._run is not None and (type(value) is not sidecars.Sidecar or not _exact_value(value)):
            raise kernel.WriteRefusal("script", SIDECAR_TYPES_REFUSAL)
        if value == self.sidecar:
            return False
        if self.sidecar.raw_top is not None:
            raise kernel.WriteRefusal("sidecar-unreadable", sidecars.UNREADABLE_TEXT)
        with self.grouped(label):
            self.history.capture_objects()
            self._own(sidecar=value)
            self._notify(Change(sidecar=True))
        return True

    def _transform_snapshot(self):
        # Bytes keep History's snapshot comparisons scalar, even for planes.
        return (self.preview_bytes,
                None if self.light is None else self.light.tobytes(),
                None if self._lit_heights is None else self._lit_heights.tobytes(),
                tuple(self.errors.items()), (self.height, self.width),
                tuple((name, plane.tobytes()) for name, plane in self._snapshots().items()),
                self.height_reference_range)

    @classmethod
    def open(cls, path: str | Path | None, data: bytes | None = None, **kwargs: Unpack[DocumentOptions]) -> Self:
        return cls(path, data, **kwargs)

    @classmethod
    def from_bytes(cls, data: bytes, path: str | Path | None = None, **kwargs: Unpack[DocumentOptions]) -> Self:
        return cls(path, data, **kwargs)

    @classmethod
    def new(cls, kind: str, patches: str | None = None, extent: str | None = None,
            **kwargs: Unpack[NewDocumentOptions]) -> Self:
        return cls.from_bytes(kernel.new_map_bytes(kind, patches=patches, extent=extent), **kwargs)

    @staticmethod
    def _readonly(plane):
        if plane is None:
            return None
        return np.frombuffer(plane.tobytes(), dtype=plane.dtype).reshape(plane.shape)

    def _snapshots(self):
        return {name: plane.copy() for name in ("heights", "layers", "passability")
                if (plane := getattr(self, name)) is not None}

    def _changes(self):
        changes = {}
        for name, saved in self._saved.items():
            plane = getattr(self, name)
            if np.array_equal(plane, saved):
                continue
            if plane is None:
                changes[name] = saved.size
            elif plane.shape != saved.shape:
                changes[name] = max(plane.size, saved.size)
            else:
                changes[name] = int(np.count_nonzero(plane != saved))
        return changes

    @property
    def dirty(self):
        return self.map_dirty or self.sidecar_dirty

    @property
    def sidecar_dirty(self):
        return self.sidecar != self._saved_sidecar

    @property
    def map_dirty(self):
        # A Marker Hint or Starting Object write changes record bytes outside
        # the roster (0x482, 0x476): the object operations since the last
        # save tell, since undo and redo restore them exactly.
        # The planes are compared on every read (direct array edits notify
        # nothing); the rest is kept while its inputs are the same objects.
        counts = (self.revision, len(self.pending_object_ops))
        key = (self._transform_state, self._saved_transform_state, self.objects, self._saved_objects,
               self.pending_object_ops, self._saved_object_ops, self.decals, self.tracks, self.zones,
               self._saved_features, self._settings_signature, self._initial_settings_signature,
               self._saved_settings_signature)
        memo = self._dirty_memo
        if memo is not None and memo[0] == counts and all(a is b for a, b in zip(memo[1], key)):
            static = memo[2]
        else:
            operations = tuple(self.pending_object_ops)
            static = (self._transform_state[0] != self._saved_transform_state[0]
                      or self.objects != self._saved_objects
                      or operations != self._saved_object_ops
                      or (self.decals, self.tracks, self.zones) != self._saved_features
                      or (self._settings_signature or self._initial_settings_signature)
                      != (self._saved_settings_signature or self._initial_settings_signature))
            self._dirty_memo = (counts, key, static)
        return static or bool(self._changes())

    @property
    def preview_bytes(self):
        """Current field/object/feature preview; brush planes stage at save."""
        return self._object_preview_bytes

    @property
    def settings_revision(self):
        """Objects whose identities change whenever a settings read can:
        every settings writer and transform replaces the signature (Undo and
        Redo restore it), and Save the opened bytes. Brush strokes, object
        and feature edits change neither. A live colour preview adds its
        overrides (a new tuple per change)."""
        overrides = self.colour_overrides
        if overrides:
            return (self._settings_signature, self.original_bytes, tuple(sorted(overrides.items())))
        return (self._settings_signature, self.original_bytes)

    @property
    def objects_editable(self):
        if "objects" in self.errors:
            return False
        try:
            return self.editable or self._tree_kind() == "space"
        except Exception:
            return False

    def _tree_kind(self):
        """kernel.document_kind(self.tree), or its exception, kept with the
        tree object when it is sealed (its header cannot change): the chrome
        asks for every tool's availability at each turn."""
        tree = self.tree
        held = getattr(self, "_kind_memo", None)
        if held is not None and held[0] is tree:
            kind, error = held[1], held[2]
        else:
            try:
                kind, error = kernel.document_kind(tree), None
            except Exception as exc:
                kind, error = None, exc
            self._kind_memo = (tree, kind, error) if kernel.is_sealed(tree) else None
        if error is not None:
            raise error.with_traceback(None)
        return kind

    def _restore_unchanged_height_range(self, state: tuple | None) -> None:
        """Discard a canceled brush's range expansion unless a transform also changed."""
        if state is None:
            return
        transform_state: tuple = state[9]
        if self._transform_state[:-1] != transform_state[:-1]:
            return
        self._write("height_reference_range", transform_state[-1])
        self._transform_state = transform_state

    def _refresh_layer_names(self):
        try:
            self._write("layer_names", self._layer_names_for(self.preview_bytes))
        except Exception:
            # An unreadable layer table already has a viewer error; unrelated
            # map settings must remain available on such a partial document.
            pass

    @property
    def settings_editable(self):
        return self.editable or (self.kind == "space" and self.objects_editable)

    def _layer_names_for(self, raw):
        """Layer slot names of raw from the layer table alone (cheap per edit)."""
        table = kernel.import_kernel_module("ted_paint").read_layer_table
        tree = kernel.parse_readonly(raw)
        names = list(self.layer_names)
        for slot in table(tree).slots:
            if 0 <= slot.index < len(names):
                names[slot.index] = slot.color_texture
        return tuple(names)

    def _settings_snapshot(self, raw):
        """Include the complete material list, including unregistered bytes."""
        from types import SimpleNamespace
        from . import fields
        source = SimpleNamespace(preview_bytes=raw)
        current = fields.view(source)
        path = (("c", 1), ("c", 0x101), ("c", 2))
        materials = tuple(raw[node.src_span.offset:node.src_span.offset + node.src_span.length]
                          for node in current.ted.find_all(path))
        return fields.signature(source), materials

    def _field_operation(self, name: str, target: dict[str, int] | None, value: object,
                         *, initialize_matching_bump: bool = True,
                         original_bounds: tuple[float, float] | None = None) -> Any:
        """Build the same field intent for validation and committing."""
        if not self.settings_editable:
            raise kernel.WriteRefusal("read-only-map", "Settings editing is unavailable on this map")
        from copy import deepcopy
        if self.original_limits:
            from .original_limits import constrain_field
            value = constrain_field(self, name, target, value, original_bounds)
        if name == "env.name":
            if not isinstance(target, dict) or set(target) != {"env"}:
                raise kernel.WriteRefusal("environment-refused", "Choose one environment to rename")
            return kernel.EnvironmentOperation("rename", index=target["env"], name=value)
        edit = kernel.import_kernel_module("ted_edit")
        options = {}
        if name == "terrain.layer_color" and not initialize_matching_bump:
            options["texture_catalog"] = frozenset()
        elif name == "terrain.layer_color" and self.texture_catalog is not None:
            # The editor's picker derives the bump from the texture catalog.
            options["texture_catalog"] = self.texture_catalog
        return edit.SetField(name, None if target is None else dict(target), deepcopy(value), **options)

    def _check_playable_bounds(self, name, value):
        """Map Properties' land corner writes pass the bounds gate with the
        partner corner as stored; equal corners stay allowed there (J1)."""
        if name not in PLAYABLE_BOUNDS:
            return
        from . import fields
        names = ("map.playable_min", "map.playable_max")
        old = tuple(fields.read_value(self, n) for n in names)
        new = tuple(value if n == name else v for n, v in zip(names, old))
        self._check_bounds_rect(names, old, new, degenerate=False)

    @staticmethod
    def _stored_xy(name, value):
        """(x, y) of ``value`` as the field ``name`` stores it and as
        playable_bounds would read it back: the kernel codec's bytes, read
        by the same strict corner reader. None for anything that reader
        refuses (absent, a scalar variant, a wrong length, a value the
        codec cannot encode): an unknown corner."""
        if value is None:
            return None
        ted_fields = kernel.import_kernel_module("ted_fields")
        codec = ted_fields.CODECS[ted_fields.REGISTRY[name].codec_name]
        try:
            return _corner_xy({0: _Payload(codec.encode(value))}, 0)
        except Exception:
            return None

    def _check_bounds_rect(self, names, old, new, *, degenerate=True, frame=None):
        """The one playable-rectangle gate every bounds write passes before
        staging. ``names`` are the (min, max) corner fields, ``old`` their
        stored values and ``new`` the values the write leaves; each is
        judged as encoded and read back by playable_bounds' own strict
        corner reader (``_stored_xy``), anything it refuses being unknown.
        The final rectangle must not be inverted (nor,
        with ``degenerate``, have a zero width or height, nor, with
        ``frame`` (the handles' entry), leave that frame), and the vertices
        it moves in or out of the old one must hold no protected vertex (X1:
        a protect region is not changed by any tool). A final rectangle that
        cannot be determined (a corner absent, unreadable or a scalar
        variant) is refused when a protect region or the span must be judged,
        and so is an undeterminable old one under a protect region (unknown
        means do not touch); otherwise Map Properties' lone-corner write
        stays allowed."""
        rect = tuple(self._stored_xy(n, v) for n, v in zip(names, new))
        mask = self.protected
        if rect[0] is None or rect[1] is None:
            if mask is not None or degenerate:
                raise kernel.WriteRefusal("bounds-unknown", "The playable bounds cannot be read, so the change "
                                          "cannot be checked against the protect regions and the span")
            return
        (x0, y0), (x1, y1) = rect
        if x0 > x1 or y0 > y1:
            raise kernel.WriteRefusal("inverted-bounds", "Playable bounds would be inverted")
        if degenerate and (x0 == x1 or y0 == y1):
            raise kernel.WriteRefusal("degenerate-bounds", "Playable bounds would have no width or height")
        if frame is not None:
            from .bounds_edit import within
            if not within(rect, frame):
                raise kernel.WriteRefusal("bounds-outside", "The playable bounds would leave the map")
        old_rect = tuple(self._stored_xy(n, v) for n, v in zip(names, old))
        if mask is None or old_rect == rect:
            return
        height, width = mask.shape
        xs = np.arange(width, dtype=np.float64) * protection.CELL
        ys = np.arange(height, dtype=np.float64) * protection.CELL

        def inside(r):
            (a0, b0), (a1, b1) = r
            return ((b0 <= ys) & (ys <= b1))[:, None] & ((a0 <= xs) & (xs <= a1))[None, :]
        if old_rect[0] is None or old_rect[1] is None:
            raise kernel.WriteRefusal("bounds-unknown", "The playable bounds cannot be read, so the change "
                                      "cannot be checked against the protect regions")
        if ((inside(rect) ^ inside(old_rect)) & mask).any():
            raise kernel.WriteRefusal("protected-bounds",
                                      "The playable bounds would move across a protect region")

    def set_field(self, name: str, target: dict[str, int] | None, value: object,
                  *, initialize_matching_bump: bool = True,
                  original_bounds: tuple[float, float] | None = None) -> bool:
        """Validate a SetField before touching history, pending ops or preview."""
        self._check_playable_bounds(name, value)
        op = self._field_operation(name, target, value, initialize_matching_bump=initialize_matching_bump, original_bounds=original_bounds)
        return self._stage_field(op, f"Set {name}")

    def apply_map_properties(self, changes: tuple[tuple[str, object], ...], *,
                             size: tuple[int, int] | None = None) -> bool:
        if size is not None:
            self._require_no_stroke("Finish the stroke before changing Map Properties")
            operation: kernel.MapTransformOperation = self._resize_operation(*size)
            with self.grouped("Map Properties"):
                resized, _ = self._apply_map_transform(operation, "Map Properties", join_stroke=True)
                changed: bool = self.apply_map_properties(changes)
            return resized or changed
        from . import bounds_edit, fields
        writes: tuple[tuple[str, object], ...] = tuple(
            (name, value) for name, value in changes if fields.read_value(self, name) != value)
        if not writes:
            return False
        names: tuple[str, str] = bounds_edit.FIELDS["space" if self.kind == "space" else "land"]
        final: dict[str, object] = dict(writes)
        if any(name in final for name in names):
            old: tuple[object, ...] = tuple(fields.read_value(self, name) for name in names)
            new: tuple[object, ...] = tuple(final.get(name, value) for name, value in zip(names, old))
            self._check_bounds_rect(names, old, new, degenerate=False)
        # Judge both corners together; an intermediate corner may invert a valid final rectangle.
        with self.grouped("Map Properties"):
            for name, value in writes:
                self._stage_field(self._field_operation(name, None, value), "Map Properties")
        return True

    BOUNDS_FORM = "The playable bounds are stored in a form TED-Edit cannot drag"

    def bounds_frame(self):
        """((x lo, y lo), (x hi, y hi)) the playable rectangle must lie in
        for the bounds handles: the land height grid, or the space map's
        outer extent read strictly (c:103 m:4/5, twelve-byte minis) on a map
        whose frame the loader validated. A WriteRefusal ("bounds-frame")
        when any of it is unreadable: never an unlimited frame."""
        frame_error = (self.errors or {}).get("frame")
        if frame_error:
            raise kernel.WriteRefusal("bounds-frame", f"The map's outer extent or world size is unreadable "
                                                      f"({frame_error})")
        if self.kind == "space":
            try:
                extent = (self.map_bounds() or {}).get("extent")
            except Exception as exc:
                raise kernel.WriteRefusal("bounds-frame", f"The map's outer extent is unreadable "
                                                          f"({kernel.error_message(exc)})") from None
            if extent is None:
                raise kernel.WriteRefusal("bounds-frame", "The map stores no outer extent")
            (x0, y0), (x1, y1) = extent
            return (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))
        if self.heights is None:
            raise kernel.WriteRefusal("bounds-frame", "The map's outer extent is unknown: the heightfield "
                                                      "is unreadable")
        height, width = self.heights.shape
        return (0.0, 0.0), ((width - 1) * protection.CELL, (height - 1) * protection.CELL)

    def playable_corners(self):
        """((min x, y, z), (max x, y, z)) of the playable corner fields, each
        None when stored in a form the bounds handles cannot drag (X6)."""
        from . import bounds_edit, fields
        names = bounds_edit.FIELDS["space" if self.kind == "space" else "land"]
        return tuple(bounds_edit.readable(fields.read_value(self, name)) for name in names)

    def set_playable_bounds(self, rect, *, label="Playable bounds"):
        """Move the playable rectangle to ``rect`` ((min x, min y), (max x,
        max y)) through SetField on the corner fields whose x or y changes,
        their z kept, as one ``label`` entry (X6's edge handles). Refuses
        before anything is staged: a read-only map, a corner in a form this
        build cannot read, an open stroke. False, with no entry, when nothing
        changes."""
        from . import bounds_edit
        if not self.settings_editable:
            raise kernel.WriteRefusal("read-only-map", "Settings editing is unavailable on this map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        old_min, old_max = self.playable_corners()
        if old_min is None or old_max is None:
            raise kernel.WriteRefusal("bounds-form", self.BOUNDS_FORM)
        frame = self.bounds_frame()
        writes = bounds_edit.field_writes(self.kind, old_min, old_max, rect)
        if not writes:
            return False
        # The whole final rectangle is judged once, before anything is
        # staged; the corners then stage without the per-field partner check
        # (an intermediate one-corner state is not the rectangle written).
        names = bounds_edit.FIELDS["space" if self.kind == "space" else "land"]
        final = dict(writes)
        self._check_bounds_rect(names, (old_min, old_max), tuple(final.get(n, v) for n, v in
                                                                  zip(names, (old_min, old_max))), frame=frame)
        changed = False
        with self.grouped(label):
            for name, value in writes:
                op = self._field_operation(name, None, value)
                changed = bool(self._stage_field(op, f"Set {name}")) or changed
        return changed

    def _stage_field(self, op, label):
        """Stage one SetField through the kernel, then adopt it (set_field's
        path, shared with clear_layer_colors)."""
        edit = kernel.import_kernel_module("ted_edit")
        try:
            with kernel.deferred_staging() as debts:
                staged = kernel.stage_operations(self.preview_bytes, [op])
        except edit.TedEditError as exc:
            if self.kind != "space":
                raise
            raise kernel.WriteRefusal(type(exc).__name__, str(exc)) from exc
        return self._commit_settings(staged, op, label, debts)

    def clear_layer_colors(self, slots, *, label):
        """Unset ``terrain.layer_color`` on each slot as one entry (X2 Clear
        unused slots); the count of slots changed. Without a texture catalogue
        an empty one is passed, so the kernel keeps each slot's bump texture
        (mini 0x13) instead of refusing to derive it from an unset value."""
        if not self.settings_editable:
            raise kernel.WriteRefusal("read-only-map", "Settings editing is unavailable on this map")
        edit = kernel.import_kernel_module("ted_edit")
        catalog = self.texture_catalog if self.texture_catalog is not None else frozenset()
        changed = 0
        with self.grouped(label):
            for slot in slots:
                op = edit.SetField("terrain.layer_color", {"slot": int(slot)}, None, texture_catalog=catalog)
                changed += bool(self._stage_field(op, label))
        return changed

    @_owned_operation
    def _commit_settings(self, staged, op, label, debts=None):
        """Adopt a validated settings preview with the shared undo snapshot;
        ``debts`` as ``kernel.deferred_staging`` collected them (None: unknown)."""
        if staged == self.preview_bytes:
            return False
        check = self._check_after(staged, debts, [op])
        # Compute metadata on the staged image before any document mutation.
        settings = self._settings_snapshot(staged)
        initial = self._settings_snapshot(self.preview_bytes) if self._initial_settings_signature is None else None
        try:
            layer_names = self._layer_names_for(staged)
        except Exception:
            # Unreadable layer tables keep their viewer error; settings stay usable.
            layer_names = self.layer_names
        automatic = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture_objects()
        if initial is not None:
            self._initial_settings_signature = initial
        self.pending_field_ops.append(op)
        self.pending_operations.append(op)
        self._object_preview_bytes, self._check = staged, check
        self._settings_signature = settings
        self._write("layer_names", layer_names)
        if automatic:
            self.end_stroke()
        self._notify(Change(settings_changed=True))
        return True

    def _apply_environment(self, op, label):
        if not self.settings_editable:
            raise kernel.WriteRefusal("read-only-map", "Settings editing is unavailable on this map")
        # Kernel refusal and metadata readback precede any history mutation.
        with kernel.deferred_staging() as debts:
            staged = kernel.stage_environment_operation(self.preview_bytes, op)
        return self._commit_settings(staged, op, label, debts)

    def add_environment(self):
        return self._apply_environment(kernel.EnvironmentOperation("add"), "Add environment")

    def remove_environment(self):
        return self._apply_environment(kernel.EnvironmentOperation("remove"), "Remove environment")

    def select_environment(self, index):
        return self._apply_environment(kernel.EnvironmentOperation("select", index=index), "Select environment")

    def mirror_sun(self):
        return self._apply_environment(kernel.EnvironmentOperation("mirror_sun"), "Mirror Sun")

    def load_environment_set(self, tee_bytes):
        return self._apply_environment(kernel.EnvironmentOperation("load_tee", tee=tee_bytes), "Load environment set")

    def merge_environment_set(self, tee_bytes):
        return self._apply_environment(kernel.EnvironmentOperation("merge_tee", tee=tee_bytes), "Merge environment set")

    def export_environment_set(self) -> bytes:
        return kernel.export_tee(self.preview_bytes)

    def load_material_set(self, tem_bytes):
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Material sets require editable land")
        op = kernel.MaterialSetOperation(tem_bytes)
        with kernel.deferred_staging() as debts:
            staged = kernel.stage_operations(self.preview_bytes, [op])
        return self._commit_settings(staged, op, "Load material set", debts)

    def export_material_set(self) -> bytes:
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Material sets require editable land")
        return kernel.export_tem(self.preview_bytes)

    def environment_count(self):
        return self._cached_read("environment_count", kernel.env_count)

    def current_environment(self):
        return self._cached_read("current_environment", kernel.current_env)

    def _cached_read(self, name, read):
        # ted_envsets reads the header kind, environment list and current marker
        # (c:1/c:0x100), independently of object transforms and brush planes.
        # Settings/transform snapshots change for every settings writer and are
        # restored by Undo/Redo. The source identity also refreshes after Save.
        # Keep kernel refusals cached on the same revision as successful reads.
        # Every read here parses the preview bytes, so a live colour preview's
        # overrides (part of settings_revision, a new tuple on every access)
        # are left out of the key: they change no bounds or environments.
        revision = (self._settings_signature, self.original_bytes)
        if (self._read_cache_revision is None
                or any(a is not b for a, b in zip(self._read_cache_revision, revision))):
            self._derived_reads.clear()
            self._read_cache_revision = revision
        if name not in self._derived_reads:
            try:
                from . import fields
                self._derived_reads[name] = (read(fields.view(self).ted), None)
            except Exception as exc:
                self._derived_reads[name] = (None, exc)
        value, error = self._derived_reads[name]
        if error is not None:
            raise error.with_traceback(None)
        return value

    # The behaviour leaf each read decodes, its kernel module and decoder.
    _BEHAVIOUR_READS = {"marker_hint": (0x482, "ted_marker_hints", "_decode_hint"),
                        "starting_object": (0x476, "ted_build_pads", None)}

    def feature_capability(self, family, command=None):
        from .features import capability
        return capability(family, self.kind, command)

    @_owned_operation
    def _apply_feature(self, family, command, index=None, point=None, values=(), *, results=None):
        from .features import FeatureOperation
        # Complete staging and display reads before touching history or redo.
        operation = FeatureOperation(family, command, index, point, values)
        with kernel.deferred_staging() as debts:
            staged = kernel.stage_operations(self.preview_bytes, [operation], feature_results=results)
        check = None if staged == self.preview_bytes else self._check_after(staged, debts, [operation])
        from .features import read
        # Each feature operation changes only its own family's leaf.
        # A read-only parse: later views of the staged bytes reuse it.
        decoded, errors = read(kernel.parse_readonly(staged), families=(family,))
        if family in errors:
            raise kernel.WriteRefusal("feature-readback", errors[family])
        if staged == self.preview_bytes:
            return False
        automatic = self.history.stroke is None
        if automatic:
            self.begin_stroke(f"{command.replace('_', ' ').title()} {family}")
        self.history.capture_objects()
        self.pending_operations.append(operation)
        self._object_preview_bytes, self._check = staged, check
        self._own(**{family: decoded[family]})
        if automatic:
            self.end_stroke()
        self._notify(Change(families=frozenset((family,))))
        return True

    def add_decal(self, x, y, *, render_mode=0, angle=0., scale=(10., 10.), intensity=1., picker=(0, 0)):
        from .features import clamp_picker
        return self._apply_feature("decals", "add", values=((x, y, 0.), render_mode, angle,
            tuple(scale), intensity, clamp_picker(picker)))

    def move_decal(self, index, x, y):
        return self._apply_feature("decals", "move", index, values=(x, y, 0.))

    def rotate_decal(self, index, angle):
        """Angle is radians, matching ted_decals.new_decal."""
        return self._apply_feature("decals", "rotate", index, values=(angle,))

    def scale_decal(self, index, x, y):
        return self._apply_feature("decals", "scale", index, values=(x, y))

    def set_decal_fields(self, index, **values):
        from .features import clamp_picker
        if "picker" in values:
            values["picker"] = clamp_picker(values["picker"])
        return self._apply_feature("decals", "set", index, values=tuple(values.items()))

    def delete_decal(self, index):
        return self._apply_feature("decals", "delete", index)

    def add_track(self, **properties):
        """Append an explicit kernel-encoded track supplied as record=bytes."""
        return self._apply_feature("tracks", "add", values=tuple(properties.items()))

    def new_track(self, points):
        """Create an editor-default track, sampling terrain for omitted z."""
        from .terrain import sample_height
        gate = self.feature_capability("tracks", "new_track")
        if not gate.enabled:
            raise kernel.WriteRefusal("feature-write-unverified", gate.reason)
        try:
            positions = []
            for point in points:
                if len(point) == 2:
                    x, y = point
                    point = (x, y, sample_height(self.heights, x, y) * self.height_scale)
                positions.append(tuple(point))
            record = kernel.import_kernel_module("ted_tracks").new_track_record(positions)
        except ValueError as exc:
            raise kernel.WriteRefusal("invalid-new-track", str(exc)) from exc
        return self.add_track(record=record)

    def set_track_texture(self, track, texture):
        return self._apply_feature("tracks", "set_texture", track, values=(texture,))

    def _river_cells(self, track_index):
        """The (row, column) cells the kernel's river rule marks under the
        current preview's River track ``track_index``."""
        tree = kernel.import_kernel_module("ted_format").parse(self.preview_bytes)
        tracks = kernel.import_kernel_module("ted_tracks").read_tracks(tree).tracks
        if not 0 <= track_index < len(tracks):
            raise kernel.WriteRefusal("track-resolution", "Select an existing track")
        track = tracks[track_index]
        if track.properties.track_type != 2:
            raise kernel.WriteRefusal("not-river-track", "Apply river passability requires a River track")
        height, width = self.passability.shape
        return kernel.import_kernel_module("ted_river_passability").river_cells_for_track(track, width, height)

    def apply_river_passability(self, track_index):
        """Replace cells under the current preview's River track with Water."""
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "River passability requires editable land")
        if self.passability is None:
            raise kernel.WriteRefusal("plane-unavailable", "passability is not readable on this map")
        cells = self._river_cells(track_index)
        if not cells:
            return False
        rows, columns = np.asarray(cells, dtype=np.intp).T
        r = slice(int(rows.min()), int(rows.max()) + 1)
        c = slice(int(columns.min()), int(columns.max()) + 1)
        values = self.passability[r, c].copy()
        values[rows - r.start, columns - c.start] = 0x20
        return self._apply_plane("passability", r, c, values, label="Apply river passability") or False

    def add_control_point(self, track, x, y, z=0., *, width=10.):
        return self._apply_feature("tracks", "add_point", track, values=(x, y, z, width))

    def move_control_point(self, track, point, x, y, z=0.):
        return self._apply_feature("tracks", "move_point", track, point, (x, y, z))

    def delete_control_point(self, track, point):
        return self._apply_feature("tracks", "delete_point", track, point)

    def set_track_properties(self, track, **properties):
        return self._apply_feature("tracks", "set", track, values=tuple(properties.items()))

    def set_control_point_properties(self, track, point, **properties):
        return self._apply_feature("tracks", "set_point", track, point, tuple(properties.items()))

    def set_track_width(self, track, point, value):
        return self._apply_feature("tracks", "set_width", track, point, (value,))

    def delete_track(self, track):
        return self._apply_feature("tracks", "delete", track)

    def add_zone(self, name: str | None, centre: tuple[float, float, float]) -> bool:
        result = self._apply_feature("zones", "add", values=(name, tuple(centre)))
        self.user_defined_zone_ids.add(self.zones[-1].zone_id)
        return result

    def reset_zone_connections(self):
        return self._apply_feature("zones", "reset_connections")

    def generate_zones(self, preserve=True):
        """Generate whole-map zones and return kernel results, including crash guards."""
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Zone generation requires editable land")
        results = []
        self._apply_feature("zones", "generate", values=(preserve,), results=results)
        return tuple(results)

    def auto_connect_zones(self):
        return self._apply_feature("zones", "auto_connect")

    def set_zone_colour(self, zone: int, colour: tuple[float, float, float]) -> bool:
        current: ZoneInfo = self._zone(zone)
        if current.colour is None:
            raise kernel.WriteRefusal("zone-colour-unavailable", "The zone has no RGBA colour")
        return self._apply_feature("zones", "set_colour", zone, values=(*colour, current.colour[-1]))

    def set_zone_parameters(self, zone, **parameters):
        return self._apply_feature("zones", "set", zone, values=tuple(parameters.items()))

    def add_hint(self, zone, token, value=0.):
        from .features import HINT_TOKENS
        if token not in HINT_TOKENS:
            raise kernel.WriteRefusal("unknown-hint-token", "Choose an audited hint token")
        if any(t == token for t, _ in self._zone(zone).hints):
            raise kernel.WriteRefusal("duplicate-hint-token", "The zone already has this hint token")
        return self._apply_feature("zones", "add_hint", zone, values=(token, value))

    def remove_hint(self, zone, hint):
        return self._apply_feature("zones", "remove_hint", zone, hint)

    def replace_hint_token(self, zone, hint, token):
        from .features import hint_replacement
        hints = self._zone(zone).hints
        replacement = hint_replacement(hints, hint, token)
        if replacement == hints:
            return False
        return self._apply_feature("zones", "replace_hint", zone, hint, (token,))

    def set_hint_value(self, zone, hint, value):
        return self._apply_feature("zones", "set_hint_value", zone, hint, (value,))

    def delete_zone(self, zone):
        return self._apply_feature("zones", "delete", zone)

    def paint_zone_cells(self, zone, cells):
        return self._apply_feature("zones", "paint_cells", zone,
                                   values=tuple(tuple(cell) for cell in cells))

    def erase_zone_cells(self, zone, cells):
        return self._apply_feature("zones", "erase_cells", zone,
                                   values=tuple(tuple(cell) for cell in cells))

    def connect_zones(self, zone, other, type_name):
        return self._apply_feature("zones", "connect", zone, other, (type_name,))

    def disconnect_zones(self, zone, other, type_name):
        return self._apply_feature("zones", "disconnect", zone, other, (type_name,))

    def set_zone_centre(self, zone, centre):
        return self._apply_feature("zones", "set_centre", zone, values=tuple(centre))

    def _zone(self, index):
        if self.kind != "land":
            raise kernel.WriteRefusal("feature-write-unverified", self.feature_capability("zones").reason)
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self.zones or ()):
            raise kernel.WriteRefusal("zone-resolution", "Select one existing zone")
        return self.zones[index]

    def playable_bounds(self):
        """Playable x/y limits from c:1/c:103 of the current settings preview
        (land minis 5 and 6, space 7 and 8; a map.playable_min/max or
        map.space_playable_min/max edit is staged there, not in ``tree``),
        kept until the settings revision changes: object edits reuse it;
        settings edits, transforms, Undo, Redo and Save read it again.
        Previews (the Spline mode) read the retained value. A refusal is kept
        with the revision as a value is."""
        kind = self.kind
        return self._cached_read("playable_bounds", lambda ted: _read_playable_bounds(ted, kind))

    def map_bounds(self):
        """The bounds the 3D view outlines, from the current settings preview
        and kept with the settings revision as playable_bounds is: land
        {"playable": ...}; space {"extent": ..., "playable": ...}."""
        kind = self.kind
        return self._cached_read("map_bounds", lambda ted: _read_map_bounds(ted, kind))

    @property
    def editable(self):
        if self.heights is None:
            return False
        try:
            return self._tree_kind() == "land"
        except Exception:
            # Partial reads remain viewable, but an ambiguous header cannot
            # authorize writes. Save still independently runs the kernel gate.
            return False

    @property
    def lighting_stale(self):
        return self.heights is not None and (self.recovered_lighting_stale
                                             or not np.array_equal(self.heights, self._lit_heights))

    def _notify(self, change=None):
        """Call every callback with this document; ``self.change`` is the
        Change meanwhile. Without one, consumers resync everything."""
        change = FULL if change is None else change
        if self._held:
            self._held_pending = True
            self._held_change = change.merge(self._held_change)
            return
        # Whether a stroke is open is read when the change is sent: a held
        # change may outlive the stroke it began in.
        active = self.history.stroke is not None and change.content and not change.full
        if active != change.stroke_active:
            change = change.with_flags(stroke_active=active)
        if active:
            self._stroke_change = change.merge(self._stroke_change)
        self._write("revision", self.revision + 1)
        self._shown = self._shown_state()
        self._deliver(change, tuple(self.callbacks))

    def _deliver(self, change, callbacks):
        """Call ``callbacks`` with ``change``; one a failed dispatch missed
        gets RESYNC instead. If a callback raises, it and every later one
        are marked missed and the recovery hooks are told before the
        exception propagates, so no consumer loses the change."""
        previous = self.change
        try:
            for index, callback in enumerate(callbacks):
                owed = callback in self._missed
                self._missed.discard(callback)
                self._write("change", RESYNC if owed else change)
                try:
                    callback(self)
                except BaseException:
                    self._missed.update(callbacks[index:])
                    self._recovery_needed()
                    raise
        finally:
            self._write("change", previous)

    def _recovery_needed(self):
        if getattr(self, "_recovering", False):
            return
        for hook in tuple(self.recovery_hooks):
            try:
                hook(self)
            except Exception:
                pass            # a hook only schedules; the next notification also recovers

    def redeliver(self):
        """Resync the callbacks a failed dispatch missed (RESYNC to each);
        the next notification does the same."""
        if self._held or not self._missed:
            return
        self._missed.intersection_update(self.callbacks)     # removed since
        owed = tuple(callback for callback in self.callbacks if callback in self._missed)
        if owed:
            self._write("revision", self.revision + 1)
            self._shown = self._shown_state()
            # A consumer that fails again waits for the next notification:
            # no hook reschedules, so a persistent failure cannot spin.
            self._recovering = True
            try:
                self._deliver(RESYNC, owed)
            finally:
                self._recovering = False

    def _shown_state(self):
        return (self.light, self.objects, self.decals, self.tracks, self.zones,
                tuple(self.layer_names or ()), self._settings_signature)

    def _saved_change(self):
        """What a save adopted that the views have not shown: the bake's
        light plane, re-read records, layer names."""
        shown = self._shown
        if shown is None:
            return FULL
        light, objects, decals, tracks, zones, names, signature = shown
        planes = frozenset()
        if light is not self.light and not (light is not None and self.light is not None
                                            and np.array_equal(light, self.light)):
            planes = frozenset(("light",))
        added, removed, changed = object_delta(objects, self.objects)
        families = frozenset(name for name, a, b in zip(("decals", "tracks", "zones"),
                                                        (decals, tracks, zones),
                                                        (self.decals, self.tracks, self.zones))
                             if a is not b and a != b)
        settings = names != tuple(self.layer_names or ()) or signature != self._settings_signature
        return Change(objects_added=added, objects_removed=removed, objects_changed=changed,
                      planes=planes, families=families, settings_changed=settings, saving=True)

    def _stroke_closed(self, cancelled=False, change=None):
        """History closed the stroke: send what its open-stroke notifications
        changed once more, as one closing change (a cancel resyncs). An
        abandon names what its restore changed in ``change`` instead, and a
        restore that changed nothing sends nothing."""
        pending, self._stroke_change = self._stroke_change, None
        if change is not None:
            if change.content:
                self._notify(change)
        elif cancelled:
            self._notify(FULL)
        elif pending is not None:
            self._notify(pending.with_flags(stroke_active=False, stroke_end=True))

    def _snapshot_change(self, before, after):
        """The Change between two ``_object_snapshot()`` states (Undo, Redo)."""
        if before is after:
            return NOTHING
        if before[9] is not after[9] and before[9][0] != after[9][0]:
            return FULL                    # a map transform
        added, removed, changed = object_delta(before[1], after[1])
        changed |= operation_ids(before[0], after[0])
        families = frozenset(name for name, a, b in zip(("decals", "tracks", "zones"), before[6:9], after[6:9])
                             if a is not b and a != b)
        settings = before[5] is not after[5] or tuple(before[3]) != tuple(after[3])
        return Change(objects_added=added, objects_removed=removed, objects_changed=changed - added - removed,
                      families=families, settings_changed=settings, sidecar=before[12] != after[12])

    @contextmanager
    def _hold_notifications(self):
        """Hold change notifications for a compound edit and send one when
        it ends (after its stroke closes), so the views update once. The
        document's own code calls this; the public name is the editor's and
        is refused during a script run (Ruling R22)."""
        self._held += 1
        try:
            yield
        finally:
            self._release_notifications(self._held - 1)

    held_notifications = _hold_notifications

    def _release_notifications(self, depth):
        """The hold back to ``depth``; at depth 0, the held change goes out
        as one notification."""
        self._held = depth
        if not depth and self._held_pending:
            self._held_pending = False
            change, self._held_change = self._held_change, None
            self._notify(change)

    def _notify_saved(self):
        """A save changes the path and dirty state; listeners see ``saving``
        set (the session keeps Undo's target). It also names what the save
        adopted that the views have not shown (a recomputed light plane)."""
        self.saving = True
        try:
            self._notify(self._saved_change())
        finally:
            self.saving = False

    def to_model(self) -> MapModel:
        return MapModel(
            self.path if self.path is not None else Path("Untitled.ted"), self.width, self.height,
            None if self.heights is None else self.heights.astype(np.float32) * self.height_scale,
            None if self.layers is None else self.layers.copy(), self.light,
            None if self.passability is None else self.passability.copy(),
            self.layer_names, self.objects, dict(self.errors), self.kind, self.space_extent,
            self.decals, self.tracks, self.zones,
        )

    def next_gesture(self) -> int:
        """The next gesture number for ``seeded.rng_for``."""
        self.gesture_counter += 1
        return self.gesture_counter

    def begin_stroke(self, label):
        return self.history.begin_stroke(label)

    @contextmanager
    def grouped(self, label):
        """One undo entry for several edits; joins a stroke that is already open.
        A failure cancels the whole group, so no partial edit stays; inside a
        script run, a failing group is rolled back to its own start (a
        savepoint) and the run keeps its earlier writes (Ruling R5). The
        savepoint is taken only after the provenance check, from the owned
        record, and its rollback installs owned copies (Ruling R18). Inside
        a run the run's stroke is always open, so a group always joins it,
        after the check (which refuses a cleared or swapped stroke, R21)."""
        run = self._run
        if run is not None or self.history.stroke is not None:
            if run is None:
                yield self.history.stroke
                return
            self._require_provenance()
            planes = {name: record.copy.copy() for name, record in run.planes.items()}
            objects, clamps, touched = self._object_snapshot(), self.clamps, run.touched
            try:
                yield self.history.stroke
            except BaseException:
                for name, saved in planes.items():
                    record = self._run.planes.get(name)
                    if record is not None:
                        record.copy[...] = saved
                self._install_planes()
                self._restore_objects(objects)
                self._write("clamps", clamps)
                # The rolled-back group applied nothing (M13 verification criteria): its
                # edits and the rollback's own writes no longer count as
                # touched, so a run whose only change it was keeps Redo, as a
                # failed edit in the editor does (run.outcome decides).
                self._run.touched = touched
                raise
            return
        stroke = self.begin_stroke(label)
        try:
            yield stroke
        except BaseException:
            self.history.cancel_stroke()
            raise
        self.end_stroke()

    def end_stroke(self):
        return self.history.end_stroke()

    def undo(self):
        return self._lighting_restored(self.history.undo(), "before")

    def redo(self):
        return self._lighting_restored(self.history.redo(), "after")

    @property
    def can_undo(self):
        return self.history.can_undo

    @property
    def can_redo(self):
        return self.history.can_redo



# --- what a script run admits (Ruling R22) -----------------------------------------
#
# Whether a command is admitted during a script run never depends on state a
# script can reach (doc.history, its stroke, script_running). The run flag is
# MapDocument._run, which only script_run sets and clears. While it is set,
# every public entry point of MapDocument and History that RUN_ADMITTED does
# not list is refused before argument binding and before it reads or touches
# anything; the one exception is the single History stroke-control function
# script_run is issuing (_issue_stroke), admitted by identity and spent on
# entry (Ruling R23). A public method added later is refused until it is
# listed.
#
# The guard wraps only the refused entry points, once, at import: admitted
# ones are the plain functions, so the editor's hot paths (stamps, strokes,
# apply_shape) pay nothing, and a refused (cold) entry point pays one
# attribute read outside a run. The document's own code reaches what it needs
# through private names (_hold_notifications) or through the token.
RUN_ADMITTED = {
    "MapDocument": frozenset((
        # This context factory checks _require_no_stroke before creating the
        # shared transaction; it never admits a nested run.
        "agent_step",
        # Document-owned edit operations: each reaches _check_provenance (an
        # owned primitive or grouped's run branch) before it snapshots or
        # changes anything, and joins the run's one stroke.
        "add_control_point", "add_decal", "add_environment", "add_hint", "add_track", "add_zone",
        # Field-only Map Properties joins a run; its resize branch refuses before staging.
        "apply_map_properties", "apply_river_passability", "apply_shape", "auto_connect_zones", "clear_layer_colors", "connect_zones",
        "delete_control_point", "delete_decal", "delete_object", "delete_objects", "delete_track", "delete_zone",
        "disconnect_zones", "drop_objects_to_terrain", "duplicate_objects", "erase_zone_cells", "generate_zones",
        "grouped", "load_environment_set", "load_material_set", "merge_environment_set", "mirror_sun",
        "move_control_point", "move_decal", "move_object", "move_objects", "move_objects_keeping_offset",
        "move_snapped_objects", "new_track", "offset_object_fields", "offset_objects_z", "paint_zone_cells",
        "paste_objects", "place_object", "place_objects", "place_prefab", "remove_environment", "remove_hint",
        "replace_hint_token", "replace_type", "reseat_objects", "reset_slope_passability",
        "reset_zone_connections", "rotate_decal", "rotate_object", "rotate_objects", "scale_decal",
        "select_environment", "set_control_point_properties", "set_decal_fields", "set_field", "set_hint_value",
        "set_object_fields", "set_playable_bounds", "set_sidecar", "set_track_properties", "set_track_texture",
        "set_track_width", "set_zone_centre", "set_zone_colour", "set_zone_parameters",
        # Read-only queries: they return values (or copies) and change no
        # document state (a derived-read cache at most).
        "behaviours_of", "bounds_frame", "carried_of", "carried_values", "category_of_type", "copy_objects",
        "current_environment",
        "environment_count", "export_environment_set", "export_material_set", "feature_capability",
        "field_values", "footprint_state", "ground_offsets", "height_range", "known_footprint", "map_bounds",
        "marker_hint", "mirror_bounds_symmetric", "mirror_plan", "num_players", "object", "object_cells",
        "object_occurrences", "obstacle_cells", "occupied_cells", "owned", "pad_ids", "placement_bounds",
        "placement_positions", "playable_bounds", "playable_corners", "preflight_reseat", "shield_cells",
        "starting_object", "to_model",
        # Read-only properties.
        "automatic_layers", "can_redo", "can_undo", "dirty", "editable", "lighting_stale", "map_dirty",
        "objects_editable",
        "preview_bytes", "protected", "replay_base_pending", "settings_editable", "settings_revision",
        "sidecar_dirty", "source_digest", "verification", "verification_error",
        # Not verification_check (Ruling R23): it hands out the live
        # verify.PreviewCheck, whose ensure() is verify_now (refused), and
        # no script needs it; verification and verification_error say the
        # same as values.
    )),
    "History": frozenset((
        # The owned primitives' capture of the run's stroke: during a run each
        # checks provenance (at depth 0) and reads the owned record, never
        # the live planes, and neither pushes nor pops an entry.
        "capture", "capture_objects",
        # Read-only queries.
        "entries", "can_redo", "can_undo", "document", "dropped_pending", "labels", "redo_label", "undo_label",
    )),
}
# The refusal text of a refused entry point; SCRIPT_REFUSAL unless listed.
_RUN_REFUSAL_TEXTS = dict.fromkeys(("convert_water", "load_height_map", "recompute_height_map", "reset_passability",
                                    "resize_map", "rotate_map", "shift_map"), TRANSFORM_IN_SCRIPT)
# Whether this thread holds a script run (set and cleared with MapDocument._run):
# what refuses construction during a run, where there is no document yet.
_SCRIPT_THREAD = threading.local()


def _named_like(wrapper, function):
    """``wrapper`` named as ``function``: its module, name, qualified name and
    docstring only. Not functools.wraps, which would hand out the unguarded
    ``function`` as ``wrapper.__wrapped__`` (Ruling R25 (a)); a signature
    is not copied either."""
    for name in ("__module__", "__name__", "__qualname__", "__doc__"):
        setattr(wrapper, name, getattr(function, name))
    wrapper.__run_guarded__ = True
    return wrapper


def _refused_during_run(function, text, document_of):
    """``function`` refused while its document's run flag is set, unless this
    very entry point is the one script_run is issuing (the token, compared by
    identity and spent here, before ``function`` can dispatch a callback or
    reach another entry point: Ruling R23)."""
    def entry(self, *args, **kwargs):
        document = self if document_of is None else document_of(self)
        if getattr(document, "_run", None) is not None:
            if document._run_issued is not entry:
                raise kernel.WriteRefusal("script", text)
            document._run_issued = None
        return function(self, *args, **kwargs)
    return _named_like(entry, function)


def _refused_in_run_thread(function, text):
    """A class or static method (no document yet) refused in a thread that
    holds a script run."""
    def entry(*args, **kwargs):
        if getattr(_SCRIPT_THREAD, "running", False):
            raise kernel.WriteRefusal("script", text)
        return function(*args, **kwargs)
    return _named_like(entry, function)


def _guarded_init(function, document_of):
    """``__init__`` refused in a thread that holds a run (a new document or
    history) and on an instance whose document is in a run (a reset in place)."""
    def __init__(self, *args, **kwargs):
        document = self if document_of is None else document_of(self)
        if getattr(_SCRIPT_THREAD, "running", False) or getattr(document, "_run", None) is not None:
            raise kernel.WriteRefusal("script", SCRIPT_REFUSAL)
        function(self, *args, **kwargs)
    return _named_like(__init__, function)


def _guard_run_entry_points(cls, document_of=None):
    """Wrap every public entry point of ``cls`` that RUN_ADMITTED does not
    list (Ruling R22); class constants are data and stay as they are."""
    admitted = RUN_ADMITTED[cls.__name__]
    for name, value in list(vars(cls).items()):
        if name.startswith("_") or name in admitted:
            continue
        text = _RUN_REFUSAL_TEXTS.get(name, SCRIPT_REFUSAL)
        if isinstance(value, types.FunctionType):
            value = _refused_during_run(value, text, document_of)
        elif isinstance(value, property):
            value = property(_refused_during_run(value.fget, text, document_of),
                             None if value.fset is None else _refused_during_run(value.fset, text, document_of),
                             value.fdel, value.__doc__)
        elif isinstance(value, classmethod):
            value = classmethod(_refused_in_run_thread(value.__func__, text))
        elif isinstance(value, staticmethod):
            value = staticmethod(_refused_in_run_thread(value.__func__, text))
        else:
            continue
        setattr(cls, name, value)
    cls.__init__ = _guarded_init(cls.__init__, document_of)


def _history_document(history):
    return getattr(history, "_document", None)


def _adopt_mixin_entry_points(cls: type) -> None:
    """Copy the public members ``cls`` inherits from its mixins into ``cls`` itself, named as its own, so the
    guard below finds them in ``vars(cls)`` and wraps them as it did before MapDocument was split into mixins
    (the wrappers keep the ``MapDocument.<name>`` names Ruling R25 (a) checks)."""
    for mixin in cls.__mro__[1:-1]:
        for name, value in vars(mixin).items():
            if name.startswith("_") or name in vars(cls):
                continue
            functions = ((value.fget, value.fset) if isinstance(value, property)
                         else (value.__func__,) if isinstance(value, (classmethod, staticmethod)) else (value,))
            for function in functions:
                if isinstance(function, types.FunctionType):
                    function.__qualname__ = f"{cls.__name__}.{name}"
                    function.__module__ = cls.__module__
            setattr(cls, name, value)


_adopt_mixin_entry_points(MapDocument)
_guard_run_entry_points(MapDocument)
_guard_run_entry_points(History, _history_document)
# script_run's stroke control, bound once here (after the guard wrapped them),
# never looked up on History or the history at run time: these are the very
# entry wrappers the token names, so a script that patches the class (or sets
# an attribute on the instance) cannot stand in for the run's own abandon or
# commit (Rulings R23, R25 (b)).
_BEGIN_STROKE, _ABANDON_STROKE, _END_STROKE = History.begin_stroke, History.abandon_stroke, History.end_stroke
# The commit and the empty run's rollback of the private transaction (Ruling
# R26), bound here for the same reason.
_CLOSE, _ROLL_BACK = History._close, History._roll_back
