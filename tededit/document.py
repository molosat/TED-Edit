"""UI-free terrain, object, field and feature edits with guarded save."""

import dataclasses
import functools
import hashlib
import json
import logging
import math
import operator
import os
import struct
import threading
import types
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, TypedDict, Unpack

import numpy as np

from . import kernel, object_layers, protection, reference_image, sidecar as sidecars, spline_groups, verify
from . import paths as path_records
from .changes import FULL, NOTHING, RESYNC, Change, object_delta, operation_ids, plane_change
from .collector import paused
from .history import CHANGED, REVERTED, History, Stroke, _set as _private_set, _unset as _private_unset
from .model import MapModel

if TYPE_CHECKING:
    from .features import ZoneInfo
    from .templates import TemplateChoice, TemplateProvider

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
    source: object
    position: tuple
    rotation: tuple
    index: object = None
    template: object = None
    record_bytes: bytes = b""
    kind: str = "land"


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
    frozen dataclasses (those of tededit.sidecar, object_layers, paths and
    reference_image), the shapes sidecar.read produces. No dict, list or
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
            record for module in (sidecars, object_layers, path_records, reference_image)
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


class MapDocument:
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
        # {type CRC: automatic layer name} from the catalogue (X5); None, or
        # a CRC missing from it, means unknown: no automatic layer.
        self.automatic_layers = None
        # The editor sidecar (P8-D4): document state, in every undo snapshot.
        sidecar, self.sidecar_messages = self._read_sidecar(self.path)
        self._own(sidecar=sidecar)
        self._saved_sidecar = self.sidecar
        self._protected_memo = None

    def _own(self, **values):
        """Set guarded attributes (OWNED) as the document's own change and
        record each value: the one record of what the document produced,
        which a script run's provenance check (``_check_provenance``)
        compares the live attributes with (Rulings R15, R18). Every replacement of an OWNED attribute in the
        document's code goes through here."""
        run = self._run
        if run is not None:
            run.touched = True              # an edit applied
        for name, value in values.items():
            self._write(name, value)       # public: refused to a script during a run (R29)
            self._owned[name] = value
            if run is not None and name in OWNED_PLANES:
                # A plane the document installs during a run: its copy and
                # metadata become the record, and it is handed out read-only.
                run.planes.pop(name, None)
                if value is not None:
                    run.planes[name] = _OwnedPlane(value)

    def _write(self, name, value):
        """The document's own write of its attribute ``name``: the one
        writer (Ruling R32). It goes round the public refusal (R29) and,
        during a script run, the run's record of the public state takes the
        new value, so the end check knows it for the document's own."""
        _private_set(self, name, value)
        run = self._run
        if run is not None and name == "light":
            run.frozen.pop(name, None)      # the document's own light plane (HANDED_OUT)
            if isinstance(value, np.ndarray):
                run.frozen[name] = _FrozenArray(value)
        if run is not None and name[:1] != "_" and name not in UNRECORDED:
            run.public[name] = value
            if type(value) in _CONTAINERS:
                run.contents[name] = (value, _items(value))
            else:
                run.contents.pop(name, None)

    def _check_public(self) -> str:
        """The public-state part of ``_check_provenance`` (Ruling R32): ""
        when every public attribute outside UNRECORDED is the object the
        record holds, none was added or deleted, and each recorded container
        holds its recorded items; else the refusal text. Identity only."""
        run = self._run
        public = run.public
        seen = 0
        for name, value in vars(self).items():
            if name[:1] == "_" or name in UNRECORDED:
                continue
            seen += 1
            if public.get(name, _MISSING) is not value:
                return ATTRIBUTE_REPLACED.format(name=name)
        if seen != len(public):
            missing = next(name for name in public if name not in vars(self))
            return ATTRIBUTE_REPLACED.format(name=missing)
        for name, (container, items) in run.contents.items():
            if not _same_contents(container, items):
                return CACHE_CHANGED.format(name=name)
        return ""

    def _restore_public(self):
        """A failed run's first step: the public state as the run found it
        (Ruling R32), every attribute the same object, a container the same
        items, a public name the script added removed, before anything
        reads them."""
        run = self._run
        live = vars(self)
        for name in [name for name in live if name[:1] != "_" and name not in UNRECORDED
                     and name not in run.start]:
            _private_unset(self, name)
        for name, value in run.start.items():
            if live.get(name, _MISSING) is not value:
                _private_set(self, name, value)
        for name, (container, items) in run.start_contents.items():
            if _same_contents(container, items):
                continue
            if type(container) is dict:
                dict.clear(container)
                dict.update(container, items)
            elif type(container) is set:
                set.clear(container)
                set.update(container, items)
            else:
                container[:] = items

    def owned(self, name):
        """What the document's own code last set ``name`` (one of OWNED) to."""
        return self._owned.get(name)

    def adopt_owned(self):
        """Record the live OWNED values as the document's own: a script run
        starts from the document as it is."""
        for name in OWNED:
            self._owned[name] = getattr(self, name)

    # --- script runs: provenance and the owned record (Ruling R18) ------------------

    def _begin_owned_run(self):
        """A script run starts from the document as it is: its live values
        become the owned record, each plane gets a private copy and is
        handed out read-only, and the pending lists' items are recorded."""
        self.adopt_owned()
        run = _ScriptRun()
        for name in OWNED_PLANES:
            plane = getattr(self, name)
            if plane is not None:
                run.planes[name] = _OwnedPlane(plane)
        run.memo = self._protected_memo
        light = getattr(self, "light", None)
        if isinstance(light, np.ndarray):
            run.frozen["light"] = _FrozenArray(light)
        if run.memo is not None:
            run.frozen["protected"] = run.start_mask = _FrozenArray(run.memo[1])
        run.history = self.history
        # The history's public fields at the start (R26): the commit uses
        # these settings, and both ends put the fields back to them.
        run.settings = {name: value for name, value in vars(self.history).items() if not name.startswith("_")}
        # The callback lists (object and items): no document-owned operation
        # registers a callback, so they stay as the run found them (R24).
        run.hooks = tuple((name, owner, owner.callbacks, tuple(owner.callbacks))
                          for name, owner in (("callbacks", self), ("history.callbacks", self.history)))
        # The public state (R32): references only, no copy of any plane.
        public = {name: value for name, value in vars(self).items()
                  if name[:1] != "_" and name not in UNRECORDED}
        run.public, run.start = public, dict(public)
        run.contents = {name: (value, _items(value)) for name, value in public.items()
                        if type(value) in _CONTAINERS}
        run.start_contents = dict(run.contents)
        self._run = run
        _SCRIPT_THREAD.running = True       # construction refused in this thread (R22)
        self._record_lists()

    def _end_owned_run(self):
        """The run is over (committed, abandoned or verified): every plane's
        flag goes back to what it was, so the editor path is unchanged."""
        run, self._run = self._run, None
        if run is None:
            return
        _SCRIPT_THREAD.running = False
        for record in run.planes.values():
            try:
                record.array.flags.writeable = record.writeable
            except ValueError:
                pass            # not settable on this object (an array the run found read-only)

    def _record_lists(self):
        """The pending lists as the document's own operations left them."""
        self._run.lists = {name: (getattr(self, name), tuple(getattr(self, name))) for name in OWNED_LISTS}

    def _check_provenance(self) -> str:
        """The one provenance check of a script run (Ruling R18): "" when
        every guarded attribute, the history's stroke (the run's own, R21),
        the callback lists (R24),
        each plane, pending list and the protect mask cache is what the
        document's own operations produced, and the public state is its
        record (``_check_public``, R32), else the refusal text. Every document-owned operation and savepoint calls it
        on entry, and the run's end calls it; outside a run it is ""."""
        run = self._run
        if run is None:
            return ""
        owned = self._owned
        for name in OWNED_ATTRIBUTES:
            if getattr(self, name, _MISSING) is not owned.get(name):
                return ATTRIBUTE_REPLACED.format(name=name)
        if getattr(self, "history", _MISSING) is not run.history:
            return ATTRIBUTE_REPLACED.format(name="history")
        if getattr(self.history, "stroke", _MISSING) is not run.stroke:
            return ATTRIBUTE_REPLACED.format(name="history.stroke")
        for name, owner, items_list, items in run.hooks:
            if getattr(owner, "callbacks", _MISSING) is not items_list or not _same_items(items_list, items):
                return ATTRIBUTE_REPLACED.format(name=name)
        frozen = run.frozen
        for name in HANDED_OUT:             # every array the document hands out
            if name in OWNED_PLANES:
                live, record = getattr(self, name, _MISSING), run.planes.get(name)
                if record is None:
                    if live is not None:
                        return PLANE_CHANGED.format(name=name)
                    continue
                if (live is not record.array or not record.intact() or live.flags.writeable
                        or not np.array_equal(live, record.copy)):
                    return PLANE_CHANGED.format(name=name)
            elif name == "protected":
                memo = self._protected_memo
                if memo is not None:
                    record = frozen.get(name)
                    if (record is None or record.array is not memo[1] or not record.intact()
                            or not self._mask_intact(memo)):
                        return CACHE_CHANGED.format(name=name)
            else:
                live, record = getattr(self, name, _MISSING), frozen.get(name)
                if record is None:
                    if live is not None:
                        return CACHE_CHANGED.format(name=name)
                elif live is not record.array or not record.intact():
                    return CACHE_CHANGED.format(name=name)
        for name, (items_list, items) in run.lists.items():
            live = getattr(self, name, _MISSING)
            if live is not items_list or not _same_items(live, items):
                return ATTRIBUTE_REPLACED.format(name=name)
        # The public state (R32) at the same points: live gates read it
        # (objects_editable and bounds_frame read doc.errors), so a change
        # put back before the end is refused at the operation it served.
        return self._check_public()

    def _owned_call(self, method, *args, **kwargs):
        """Run a document-owned operation at depth 0 of a script run: the
        provenance check first, the pending lists recorded on the way out."""
        run = self._run
        self._require_provenance()
        run.depth += 1
        try:
            return method(*args, **kwargs)
        finally:
            run.depth -= 1
            if not run.depth:
                self._record_lists()

    def _require_provenance(self):
        text = self._check_provenance()
        if text:
            raise ScriptDirectWrite(text)

    @staticmethod
    def _mask_intact(memo):
        (_, shape), mask = memo
        return (mask.dtype == np.bool_ and mask.shape == shape and mask.flags.c_contiguous
                and not mask.flags.writeable)

    def _run_plane(self, name):
        """The owned copy History.capture reads during a script run: a plane
        the run owns, else a WriteRefusal before anything is touched, so the
        private record never holds a window of another plane (Ruling R28).
        A name that is not a plain string is refused unread."""
        record = self._run.planes.get(name) if type(name) is str else None
        if record is None:
            raise kernel.WriteRefusal("script", CAPTURE_REFUSAL)
        return record.copy

    def _plane_source(self, name):
        """Where snapshots read a plane: the owned copy during a script run
        (Ruling R18 (b)), the live plane otherwise."""
        run = self._run
        if run is not None:
            record = run.planes.get(name)
            if record is not None:
                return record.copy
        return getattr(self, name)

    def _write_window(self, name, rows, columns, values):
        """The document's one write of a plane window. During a run the
        owned copy takes it, and so does the live plane (verified on entry),
        whose flag is lifted for the write only."""
        run = self._run
        record = None if run is None else run.planes.get(name)
        if record is None:
            getattr(self, name)[rows, columns] = values
            return
        record.copy[rows, columns] = values
        run.touched = True                  # an edit applied
        plane = record.array
        plane.flags.writeable = True
        try:
            plane[rows, columns] = values
        finally:
            plane.flags.writeable = False

    def _install_planes(self):
        """Make every live plane the owned copy, never writing into an array
        that may have been changed: the handed-out object is written in place
        (whole) only while its metadata is its own and its flag can be
        lifted; otherwise an intact copy is installed through ``_own``.
        Returns the Change naming what the live planes now show differently."""
        change = NOTHING
        for name, record in list(self._run.planes.items()):
            live = getattr(self, name, _MISSING)
            plane = record.array
            if record.intact():
                window = None
                if live is plane:
                    differs = plane != record.copy
                    if not differs.any():
                        continue
                    window = _bbox(differs)
                try:
                    plane.flags.writeable = True
                except ValueError:
                    pass
                else:
                    try:
                        plane[...] = record.copy
                    finally:
                        plane.flags.writeable = False
                    if live is not plane:
                        self._write(name, plane)
                        self._owned[name] = plane
                    change = change.merge(plane_change(name, window))
                    continue
            # Broken in place (dtype, shape, strides): an intact copy, whole.
            self._own(**{name: record.copy.copy()})
            change = change.merge(plane_change(name, None))
        return change

    def _restore_windows(self, windows):
        """History's abandon during a run: the captured ``before`` windows go
        into the owned copies, which are then installed (``_install_planes``);
        returns what the install changed beyond those windows. Outside a run,
        the windows are written into the live planes as before (None)."""
        run = self._run
        if run is None:
            for name, plane in windows.items():
                getattr(self, name)[plane.rows, plane.columns] = plane.before
            return None
        for name, plane in windows.items():
            record = run.planes.get(name)
            if record is None:
                getattr(self, name)[plane.rows, plane.columns] = plane.before
            else:
                record.copy[plane.rows, plane.columns] = plane.before
        return self._install_planes()

    def _reinstall_owned(self):
        """A failed run's last step: every guarded value back to the owned
        record (every array of HANDED_OUT, attributes, the pending lists' items), the callback
        lists as the run found them (before the held notifications go out,
        so a callback the script registered is never called, R24), and the
        protect mask cache as the run found it (or dropped, if it was broken)."""
        run = self._run
        self._install_planes()
        for name in OWNED_ATTRIBUTES:
            value = self._owned.get(name)
            if getattr(self, name, _MISSING) is not value:
                self._write(name, value)
        for name in OWNED_PLANES:
            if name not in run.planes and getattr(self, name, _MISSING) is not None:
                self._write(name, None)  # a plane the map does not have stays absent
        for name, (items_list, items) in run.lists.items():
            if getattr(self, name, _MISSING) is not items_list or not _same_items(items_list, items):
                items_list[:] = items
                self._write(name, items_list)
        for _, owner, items_list, items in run.hooks:
            if not _same_items(items_list, items):
                items_list[:] = items
            if getattr(owner, "callbacks", _MISSING) is not items_list:
                # The private path: History refuses assignment during a run.
                _private_set(owner, "callbacks", items_list)
        # The arrays of HANDED_OUT past the planes: the
        # light plane as the document last set it (a fresh object with the
        # recorded metadata when the one handed out was changed), and the
        # protect mask the run found while it is intact (else dropped, to be
        # built again).
        for name in HANDED_OUT[len(OWNED_PLANES):]:
            if name == "protected":
                memo, record = run.memo, run.start_mask
                self._protected_memo = (memo if memo is not None and record is not None and record.intact()
                                        and self._mask_intact(memo) else None)
                continue
            record, live = run.frozen.get(name), getattr(self, name, _MISSING)
            if record is None:
                if live is not None:
                    self._write(name, None)
            elif live is not record.array or not record.intact():
                self._write(name, record.restored())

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

    def _validated_sidecar(self, value, messages=(), *, data=None):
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

    def _object_snapshot(self):
        run = self._run
        if run is not None:
            # During a script run a snapshot reads only the owned record
            # (Ruling R18 (b)), never the live attributes or lists.
            owned, lists = self._owned, run.lists
            return (lists["pending_object_ops"][1], owned["objects"], self._object_preview_bytes,
                    lists["pending_field_ops"][1], lists["pending_operations"][1], self._settings_signature,
                    owned["decals"], owned["tracks"], owned["zones"], self._transform_state, self._check,
                    self._preview_origin, owned["sidecar"])
        return (tuple(self.pending_object_ops), self.objects, self._object_preview_bytes,
                tuple(self.pending_field_ops), tuple(self.pending_operations), self._settings_signature,
                self.decals, self.tracks, self.zones, self._transform_state, self._check,
                self._preview_origin, self.sidecar)

    def _restore_unchanged_height_range(self, state: tuple | None) -> None:
        """Discard a canceled brush's range expansion unless a transform also changed."""
        if state is None:
            return
        transform_state: tuple = state[9]
        if self._transform_state[:-1] != transform_state[:-1]:
            return
        self._write("height_reference_range", transform_state[-1])
        self._transform_state = transform_state

    def _restore_objects(self, state: tuple[Any, ...], *, layer_names: tuple[str, ...] | None = None) -> None:
        (operations, objects, self._object_preview_bytes,
         fields, ordered, self._settings_signature, decals, tracks, zones,
         transform_state, self._check, self._preview_origin, sidecar) = state
        self._own(objects=objects, decals=decals, tracks=tracks, zones=zones, sidecar=sidecar)
        # Public attributes, written through the private path: a restore
        # runs during script runs too (Ruling R29).
        self._write("pending_object_ops", list(operations))
        self._write("pending_field_ops", list(fields))
        self._write("pending_operations", list(ordered))
        if transform_state[0] != self._transform_state[0]:
            self._write("tree", kernel.parse_sealed(self.preview_bytes))
            if self.kind == "space":
                self.space_extent = kernel.space_extent(self.tree)
            _, light, lit_heights, errors, shape, planes, _ = transform_state
            self._write("height", shape[0])
            self._write("width", shape[1])
            # Whole planes belong to the transform snapshot: History's brush
            # windows cannot assign an array whose dimensions have changed.
            values = dict(planes)
            for name, dtype in (("heights", np.int16), ("layers", np.uint8),
                                ("passability", np.uint16)):
                data = values.get(name)
                self._own(**{name: None if data is None else
                             np.frombuffer(data, dtype=dtype).reshape(shape).copy()})
            self._write("light", None if light is None else
                         np.frombuffer(light, dtype=np.uint8).reshape(shape))
            self._lit_heights = (None if lit_heights is None else
                                np.frombuffer(lit_heights, dtype=np.int16).reshape(shape).copy())
            self._file_lit_heights = None
            self._write("errors", dict(errors))
        # Brush undo restores the reference range even when preview bytes did not change.
        self._write("height_reference_range", transform_state[-1])
        self._transform_state = transform_state
        if self._run is not None:
            self._record_lists()        # restored by the document's own restore
        if layer_names is None:
            self._refresh_layer_names()
        else:
            self._write("layer_names", layer_names)

    def object_occurrences(self):
        """Index the already parsed roster once per object snapshot."""
        if getattr(self, "_indexed_objects", None) is not self.objects:
            index = {}
            for obj in self.objects:
                index.setdefault(obj.objectid, []).append(obj)
            self._indexed_objects, self._object_index = self.objects, index
        return self._object_index

    def object(self, objectid):
        matches = self.object_occurrences().get(objectid, ())
        if len(matches) != 1:
            reason = (f"Object {objectid} is ambiguous: {len(matches)} records share this id"
                      if matches else f"Object {objectid} is missing")
            raise kernel.WriteRefusal("object-resolution", reason)
        return matches[0]

    @_owned_operation
    def _apply_objects(self, operations, label):
        if not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        from dataclasses import replace
        self._object_batch = getattr(self, "_object_batch", 0) + 1
        operations = [replace(op, batch=self._object_batch) for op in operations]
        # Validate every member before changing display, history or pending ops.
        with kernel.deferred_staging() as debts:
            staged = kernel.stage_object_operations(self._object_preview_bytes, operations)
        if staged == self._object_preview_bytes:
            return False
        # The check comes first, from the debts this call collected (their
        # trees are pinned already), before any other read of the bytes.
        check = self._check_after(staged, debts, operations)
        objects = kernel.incremental_object_roster(staged, self.objects, operations)
        added, removed, changed = object_delta(self.objects, objects)
        touched = operation_ids((), operations) - added - removed
        if added or removed:
            present = {o.objectid for o in objects}
            touched = frozenset(oid for oid in touched if oid in present)
        automatic = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture_objects()
        self.pending_object_ops.extend(operations)
        self.pending_operations.extend(operations)
        self._object_preview_bytes, self._check = staged, check
        self._own(objects=objects)
        pruned = False
        if removed and object_layers.has_members(self.sidecar):
            # In the same entry: a later object that reuses a freed id never
            # inherits its group or layer, and Undo restores both together.
            value, count = object_layers.prune(self.sidecar, {o.objectid for o in objects})
            if count:
                self._own(sidecar=value)
                pruned = True
        # Behaviour edits can change record bytes without changing the decoded roster.
        if removed or (changed | touched):
            spline_sidecar: sidecars.Sidecar = spline_groups.prune_members(self.sidecar, objects, staged)
            if spline_sidecar is not self.sidecar:
                self._own(sidecar=spline_sidecar)
                pruned = True
        if automatic:
            self.end_stroke()
        self._notify(Change(objects_added=added, objects_removed=removed, objects_changed=changed | touched,
                            sidecar=pruned))
        return True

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

    def marker_hint(self, objectid):
        """The object's Marker Hint text, None without a 0x482 leaf (kernel read)."""
        return self._behaviour_read("marker_hint", objectid)

    def starting_object(self, objectid):
        """A build pad's Starting Object CRC (0 for None), None when not a pad."""
        return self._behaviour_read("starting_object", objectid)

    # The behaviour leaf each read decodes, its kernel module and decoder.
    _BEHAVIOUR_READS = {"marker_hint": (0x482, "ted_marker_hints", "_decode_hint"),
                        "starting_object": (0x476, "ted_build_pads", None)}

    def _behaviour_read(self, name, objectid):
        """ted_marker_hints.marker_hint / ted_build_pads.starting_object over
        the preview's read-only parse, with one object index per preview.

        The kernel readers resolve the OBJECTID with a fresh ObjectIndex, a
        scan of every record, per call; the Properties panel reads both for
        each selected object on every refresh (77 objects: 154 scans, about
        0.4 s on a real map). The tree is immutable, so one index answers
        every lookup exactly as a fresh one would. Values and refusals are
        kept with the preview bytes that produced them, for the last few
        previews: undo and redo bring back earlier bytes (the same objects),
        and the panel reads every selected object again."""
        data = self._object_preview_bytes
        recent = getattr(self, "_behaviour_caches", ())
        if not recent or recent[0][0] is not data:
            cache = next((entry for entry in recent if entry[0] is data), None)
            if cache is None:
                cache = self._carried_behaviours(data, recent[0] if recent else None)
            elif not cache[2] and recent:
                # Undo or redo back to these bytes, whose index went when
                # they left the front: the departing index, if it is proven
                # to answer for them, saves a scan of every record.
                carried = self._carried_index(recent[0])
                if carried is not None:
                    cache[2].extend(carried)
            others = tuple(entry for entry in recent if entry is not cache)
            for older in others:
                older[2].clear()      # keep their values, not their trees' indexes
            recent = self._behaviour_caches = (cache, *others[:BEHAVIOUR_CACHES - 1])
        cache = recent[0]
        key = (name, objectid)
        try:
            value, message = cache[1][key]
        except (KeyError, TypeError):
            value, message = self._read_behaviour(name, objectid, cache[2])
            try:
                cache[1][key] = (value, message)
            except TypeError:
                pass  # an unhashable id is answered, not kept
        if message is not None:
            raise ValueError(message)
        return value

    def _carried_behaviours(self, data, previous):
        """A behaviour cache for ``data`` (the new preview) that keeps what
        ``previous`` (the last preview's cache) proves still holds.

        Its object index answers exactly as a fresh one when the new parse
        lists as many records and each holds the OBJECTID the record at its
        place held: the same record node (a copy-on-write edit shares every
        record it did not touch; on a sealed tree, nodes do not change), or a new one
        whose transform reads the same id. The index reads nothing else. A
        kept value's record is that same node, or its lookup refused (which
        depends on the index alone). Anything else starts empty."""
        entry = (data, {}, [])
        carried = self._carried_index(previous)
        if carried is None:
            return entry
        objects = kernel.import_kernel_module("ted_objects")
        index, records = carried
        before = previous[2][1]
        entry[2].extend(carried)
        for key, result in previous[1].items():
            try:
                row = index.resolve(key[1])
            except objects.ObjectError:
                entry[1][key] = result
                continue
            if records[row] is before[row]:
                entry[1][key] = result
        return entry

    def _carried_index(self, previous):
        """(index, records) for the current preview's parse from
        ``previous`` (another preview's behaviour cache), or None: its index
        answers exactly as a fresh one when the current parse lists as many
        records and each holds the OBJECTID the record at its place held
        (the same sealed node, or a new one whose transform reads the same
        id); the index reads nothing else."""
        if previous is None or not previous[2] or previous[2][1] is None:
            return None
        from . import fields
        objects = kernel.import_kernel_module("ted_objects")
        index, before = previous[2]
        ted = fields.view(self).ted
        if not kernel.is_sealed(ted):
            return None             # shared nodes are unchanged only where sealed
        try:
            records = objects._object_records(ted)
        except objects.ObjectError:
            return None
        if len(records) != len(before):
            return None
        for old, record in zip(before, records):
            if old is record:
                continue
            minis, old_minis = objects._transform_minis(record), objects._transform_minis(old)
            if (minis is None or old_minis is None
                    or objects._u32(minis, objects._OBJECTID) != objects._u32(old_minis, objects._OBJECTID)):
                return None
        return index, records

    def _read_behaviour(self, name, objectid, index_holder):
        """(value, refusal message) as the kernel reader returns or raises
        it: the same resolution, framing and leaf checks, then the kernel's
        own leaf decoder."""
        from . import fields
        objects = kernel.import_kernel_module("ted_objects")
        leaf_type, module_name, decoder = self._BEHAVIOUR_READS[name]
        module = kernel.import_kernel_module(module_name)
        if not index_holder:
            ted = fields.view(self).ted
            # A failing record list refuses every lookup inside the index.
            try:
                records = objects._object_records(ted)
            except objects.ObjectError:
                records = None
            index_holder.extend((objects.ObjectIndex(ted), records))
        index, records = index_holder
        try:
            record = records[index.resolve(objectid)]
        except objects.ObjectError as exc:
            return None, str(exc)
        try:
            if not isinstance(record.body, kernel.import_kernel_module("ted_format").ChunkBody):
                raise ValueError("object record is not chunk-framed")
            leaves = [node for node in record.body.children if node.type_id == leaf_type]
            if len(leaves) > 1:
                raise ValueError(f"object has multiple 0x{leaf_type:03X} chunks")
            if not leaves:
                return None, None
            if decoder is not None:
                return getattr(module, decoder)(leaves[0]), None
            offset = module._starting_offset(leaves[0])
            return struct.unpack_from("<I", leaves[0].body.payload, offset)[0], None
        except ValueError as exc:
            return None, str(exc)

    def pad_ids(self):
        """The objectids whose record carries a Starting Object leaf (0x476),
        the build pads (Phase 7 W6). One scan of the object list per object
        preview, kept with those bytes (the read-only parse is cached with
        them too); an unreadable list has no pads."""
        data = self._object_preview_bytes
        cached = getattr(self, "_pad_cache", None)
        if cached is not None and cached[0] is data:
            return cached[1]
        from . import fields
        objects = kernel.import_kernel_module("ted_objects")
        ids = set()
        try:
            for record in objects._object_records(fields.view(self).ted):
                if any(child.type_id == 0x476 for child in getattr(record.body, "children", ())):
                    minis = objects._transform_minis(record)
                    objectid = objects._u32(minis, 0x00) if minis else None
                    if objectid is not None:
                        ids.add(objectid)
        except Exception:
            ids = set()
        self._pad_cache = (data, frozenset(ids))
        return self._pad_cache[1]

    def num_players(self):
        """The header's num_players (c:0 m:0x02), None when absent; kept
        with the settings revision as playable_bounds is."""
        def read(ted):
            views = kernel.import_kernel_module("ted_views")
            return views.MapView(ted, kernel.document_kind(ted)).get("map.num_players").value
        return self._cached_read("num_players", read)

    def field_values(self, objectids, key):
        from .object_fields import MIXED, display_value, field_for
        field = field_for(key)
        values = [display_value(self.object(oid), field, self) for oid in objectids]
        return values[0] if values and all(value == values[0] for value in values) else MIXED

    def set_object_fields(self, objectids, key, value) -> None:
        from .object_fields import field_for, field_operations
        ids = tuple(objectids); field = field_for(key)
        self._apply_objects(field_operations(field, self, ids, value), f"Edit {field.label}")

    def move_objects(self, positions, *, keep_z=False, cell_snap=False):
        """Move x/y pairs; space maps also accept explicit x/y/z triples."""
        import math
        from functools import partial
        from .placement_tools import resolve_move_positions
        from .terrain import sample_height
        objects = {oid: self.object(oid) for oid in positions}
        for coordinates in positions.values():
            if len(coordinates) not in (2, 3):
                raise kernel.WriteRefusal("invalid-position", "Position requires x/y or space x/y/z")
            if not all(math.isfinite(float(v)) for v in coordinates):
                raise kernel.WriteRefusal("invalid-position", "Position must be finite")
            if len(coordinates) == 3 and self.kind != "space":
                raise kernel.WriteRefusal("terrain-z", "Land object z follows terrain")
        world = None if self.heights is None else self.heights.astype(np.float32) * self.height_scale
        resolved = resolve_move_positions(objects, positions, kind=self.kind,
            land_extent=((self.width-1)*20., (self.height-1)*20.),
            height_at=partial(sample_height, world), keep_z=keep_z, cell_snap=cell_snap,
            passability=self.passability,
            blocked=self.obstacle_cells(exclude=positions) if cell_snap else (),
            bounds=self.playable_bounds() if cell_snap and self.kind == "land" else None,
            footprints={obj.type_crc: self.known_footprint(obj.type_crc)
                        for obj in objects.values()} if cell_snap else {})
        return self._move_resolved_objects(resolved)

    def move_snapped_objects(self, resolved, positions, *, footprints, keep_z=False):
        """Stage a Cell Snap move a preview resolved (the viewport's drag):
        ``resolved`` its positions, ``positions`` the unsnapped targets and
        ``footprints`` (type crc -> dims) every footprint the resolution
        consulted, the map's types. The staging boundary (a review round
        11): each type's current footprint is read through known_footprint,
        so a failed one refuses before anything is staged; when any differs
        from what the preview read, the move is resolved again from the
        current ones (move_objects) instead of staging the preview's."""
        if self.kind == "land":
            current = {crc: self.known_footprint(crc)
                       for crc in {obj.type_crc for obj in self.objects if obj.type_crc is not None}}
            if current != footprints:
                return self.move_objects(positions, keep_z=keep_z, cell_snap=True)
        return self._move_resolved_objects(resolved)

    def _move_resolved_objects(self, resolved, label="Move objects"):
        """Commit the shared resolver's positions, retaining per-move drag Z.
        Never positions snapped to cells from footprints read earlier: those
        stage through move_snapped_objects."""
        # Keep the kernel's frame/permission/bounds validation at commit only.
        positions = kernel.object_positions(self.tree, self.heights, resolved.values(), keep_z=True)
        operations = [kernel.ObjectOperation("move", oid, position)
                      for oid, position in zip(resolved, positions)]
        return self._apply_objects(operations, label)

    def _changed_positions(self, resolved):
        """``resolved`` without the objects whose stored binary32 position it
        repeats (within the reseat's 1e-5), so an unchanged object stages
        nothing."""
        out = {}
        for oid, position in resolved.items():
            current = self.object(oid).position
            if any(abs(float(a) - float(b)) > 1e-5 for a, b in zip(position, current)):
                out[oid] = position
        return out

    def move_objects_keeping_offset(self, positions, *, label, headings=None) -> bool:
        """Move objects to new (x, y), each keeping its height above the
        ground as reseats and Mirror map half do (Phase 8 X3 arrange). On
        land x and y are clamped to the grid and z is ground(new) plus the
        object's offset over ground(old); on space z is unchanged.
        ``headings`` (object id -> heading, or a callable (object id, final
        (x, y)) -> heading or None, so a heading follows the clamped
        position) rotates in the same call (Arrange on circle). One object
        transaction; False when nothing changes."""
        import math
        from .object_fields import ground_height
        resolved = {}
        land = self.kind == "land"
        extent = ((self.width - 1) * 20., (self.height - 1) * 20.)
        for oid, coordinates in positions.items():
            obj = self.object(oid)
            x, y = (float(v) for v in coordinates[:2])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise kernel.WriteRefusal("invalid-position", "Position must be finite")
            z = float(obj.position[2])
            if land:
                x = max(0., min(x, extent[0]))
                y = max(0., min(y, extent[1]))
                z = ground_height(self, x, y) + (z - ground_height(self, *obj.position[:2]))
            resolved[oid] = tuple(float(np.float32(v)) for v in (x, y, z))
        moved = self._changed_positions(resolved)
        if callable(headings):
            # From the positions actually written: a move within the 1e-5
            # tolerance is dropped, so that object keeps its stored position.
            final = {oid: (moved[oid] if oid in moved else tuple(self.object(oid).position))[:2]
                     for oid in resolved}
            found = {oid: headings(oid, xy) for oid, xy in final.items()}
            headings = {oid: heading for oid, heading in found.items() if heading is not None}
        resolved = moved
        rotations = {}
        for oid, heading in (headings or {}).items():
            rotation = self.object(oid).rotation
            if abs(float(np.float32(heading)) - float(rotation[2])) > 1e-5:
                rotations[oid] = (*rotation[:2], float(heading))
        if not resolved and not rotations:
            return False
        if not rotations:
            return self._move_resolved_objects(resolved, label)
        moved = kernel.object_positions(self.tree, self.heights, resolved.values(), keep_z=True)
        operations = [*(kernel.ObjectOperation("move", oid, position) for oid, position in zip(resolved, moved)),
                      *(kernel.ObjectOperation("rotate", oid, value) for oid, value in rotations.items())]
        return self._apply_objects(operations, label)

    def offset_objects_z(self, deltas, *, label) -> bool:
        """Add each delta to its object's stored z: the write the Vertical
        Offset field makes, which land reseats keep as an offset. One object
        transaction; False when nothing changes."""
        resolved = {}
        for oid, dz in deltas.items():
            if not dz:
                continue
            x, y, z = self.object(oid).position
            resolved[oid] = (float(x), float(y), float(z) + float(dz))
        if not resolved:
            return False
        return self._move_resolved_objects(resolved, label)

    def drop_objects_to_terrain(self, objectids, *, label="Drop to terrain") -> bool:
        """Set each object's z to the terrain under it (the move resolver's
        sample, as a move without keep_z). Objects already on the ground
        stage nothing. Space maps have no terrain."""
        from functools import partial
        from .placement_tools import resolve_move_positions
        from .terrain import sample_height
        if self.kind != "land" or self.heights is None:
            raise kernel.WriteRefusal("terrain-z", "Space maps have no terrain")
        ids = tuple(dict.fromkeys(objectids))
        objects = {oid: self.object(oid) for oid in ids}
        world = self.heights.astype(np.float32) * self.height_scale
        resolved = resolve_move_positions(objects, {oid: tuple(objects[oid].position[:2]) for oid in ids},
            kind=self.kind, land_extent=((self.width-1)*20., (self.height-1)*20.),
            height_at=partial(sample_height, world))
        resolved = self._changed_positions(resolved)
        if not resolved:
            return False
        return self._move_resolved_objects(resolved, label)

    def offset_object_fields(self, objectids, key, delta, *, label) -> tuple[int, tuple[int, ...]]:
        """Add ``delta`` to each object's own value of ``key`` (the ± mode).

        Angles add without wrapping, Vertical Offset adds to z, Initial
        Health adds to the display percent clamped to [0, 100], and Enable
        Level adds round(delta) clamped at 0. An object with no stored value
        is skipped and returned. One object transaction; returns (objects
        written, ids skipped), and (0, skipped) when nothing changes."""
        from .object_fields import display_value, field_for, field_operations
        field = field_for(key)
        ids = tuple(dict.fromkeys(objectids))
        delta = float(delta)
        if not delta:
            return 0, ()
        if key == "vertical_offset":
            return (len(ids) if self.offset_objects_z({oid: delta for oid in ids}, label=label) else 0), ()
        operations, skipped = [], []
        for oid in ids:
            current = display_value(self.object(oid), field, self)
            if current is None:
                skipped.append(oid)
                continue
            if field.kind == "angle3":
                value = float(current) + delta
            elif key == "health":
                value = min(100., max(0., float(current) + delta))
            elif key == "enable_level":
                value = max(0, int(current) + round(delta))
            else:
                raise kernel.WriteRefusal("relative-field", f"{field.label} has no relative edit")
            operations.extend(field_operations(field, self, (oid,), value))
        written = len(ids) - len(skipped)
        if not operations:
            return 0, tuple(skipped)
        applied = self._apply_objects(operations, label)
        return (written if applied else 0), tuple(skipped)

    def move_object(self, objectid, x, y, *, keep_z=False, z=None):
        coordinates = (x, y) if z is None else (x, y, z)
        return self.move_objects({objectid: coordinates}, keep_z=keep_z)

    def rotate_objects(self, headings, *, label="Rotate objects"):
        operations = [kernel.ObjectOperation("rotate", oid, (*self.object(oid).rotation[:2], heading))
                      for oid, heading in headings.items()]
        return self._apply_objects(operations, label)

    def rotate_object(self, objectid, heading):
        return self.rotate_objects({objectid: heading})

    @property
    def _object_base_bytes(self):
        """The replay base of a state no save holds: the opened bytes with
        the light of each baking save since copied in, in the order of those
        saves (a save no longer makes the copy; a replay that needs it does,
        once, and the result is kept)."""
        while self._root_copies:
            self._copy_root_light()
        if self._root_refusal is not None:
            raise self._root_refusal.with_traceback(None)
        return self._root_base

    def _copy_root_light(self):
        """Copy the oldest owed bake's light into the replay base; a refusal
        replaces every copy still owed (each later one starts from it)."""
        try:
            self._root_base = kernel.retain_baked_lighting(self._root_base, self._root_copies[0])
        except Exception as exc:
            self._root_refusal = exc.with_traceback(None)
            self._root_copies = ()
            raise
        self._root_copies = self._root_copies[1:]

    def _reachable_operations(self):
        """The pending operations of every state undo, redo or the current
        one can show."""
        yield self.pending_operations
        for entry in (*self.history._undo, *self.history._redo):
            for state in (entry.objects_before, entry.objects_after):
                if state is not None:
                    yield state[4]

    def _settle_root(self):
        """When every reachable state extends the oldest save's operations,
        that save becomes the replay base of the states no save holds: no
        replay can reach the opened bytes or the lighting copies they owe (the
        oldest save holds the latest bake's light: a baking save resets the
        saves), so those are released. Cheap: identity checks only.

        A later baking save's light is then copied into that save's bytes
        instead of the opened bytes', so the base moves only past operations
        a copy commutes with (_independent_of_light_copy): every operation
        between the current base and that save must be one."""
        if not self._save_points:
            return
        prefix, saved = self._save_points[0]
        if self._root_prefix is prefix and not self._root_copies and self._root_refusal is None:
            return
        held = self._root_prefix
        if not _extends(prefix, held) or not all(map(_independent_of_light_copy, prefix[len(held):])):
            return
        if all(_extends(operations, prefix) for operations in self._reachable_operations()):
            self._root_prefix, self._root_base = prefix, saved
            self._root_copies, self._root_refusal = (), None

    @property
    def replay_base_pending(self):
        """Whether settle_replay_base has work: more owed lighting copies
        than ROOT_COPIES_HELD."""
        return len(self._root_copies) > ROOT_COPIES_HELD

    def settle_replay_base(self):
        """At idle (the window's settle, never in a save): release the
        opened bytes and their owed copies when nothing can replay from them,
        else make the oldest owed copy while more than ROOT_COPIES_HELD wait.
        The copy is the one a replay would make, from the same inputs in the
        same order; a refusal is kept for that replay (not raised here).
        Returns whether more copies wait."""
        self._settle_root()
        if self.replay_base_pending:
            try:
                self._copy_root_light()
            except Exception:
                pass            # kept in _root_refusal: the replay that needs the base raises it
        return self.replay_base_pending

    def _save_point(self, operations):
        """(the newest save whose operations ``operations`` extend, the
        operations after it), else (None, all of them)."""
        operations = tuple(operations)
        for point in reversed(self._save_points):
            if _extends(operations, point[0]):
                return point, operations[len(point[0]):]
        return None, operations

    def _replay_plan(self, operations):
        """((operations, bytes) a replay of ``operations`` starts from, the
        operations it replays): the newest save they extend, else the
        opened bytes with their lighting copies."""
        point, rest = self._save_point(operations)
        if point is not None:
            return point, rest
        prefix = self._root_prefix
        if not _extends(rest, prefix):
            # _settle_root released the base only when no reachable state
            # needed it; refuse rather than replay from another base.
            raise kernel.WriteRefusal("replay-base-released",
                                      "the edits do not extend the replay base; reopen the map")
        return (prefix, self._object_base_bytes), rest[len(prefix):]

    def _replay_operations(self):
        _, current, opened = self._replay_with_plan()
        return current, opened

    def _replay_with_plan(self, planes=None):
        point, operations = self._replay_plan(self.pending_operations)
        current, read, self._replay_checkpoint = _replay(
            point[1], operations, self.path, self.light, self.preview_bytes, self._replay_checkpoint,
            planes=planes)
        return point, current, read

    def _save_base(self):
        """Use verified previews when deferred planes commute with all intents.

        Object writes touch records/index entries; brush windows replace only
        terrain sample bits. Settings, features and transforms keep ordered
        replay: they can change terrain dependencies or whole-map layout.
        When the preview was staged from the save the replay starts from,
        only the intents since that save are deferred (the earlier ones are
        in its bytes), so only those decide.
        The original replay checkpoint and history snapshots stay intact.
        Returns (bytes, their terrain planes as kernel.terrain_planes keys).
        """
        if self.kind != "land":
            # Space saves retain the established bounds revalidation path.
            return self._replayed_planes()
        point, operations = self._save_point(self.pending_operations)
        if point is None or point is not self._preview_origin:
            operations = self.pending_operations
        for op in operations:
            if isinstance(op, kernel.PlaneOperation):
                continue
            if kernel._local_object_operation(op):
                edit = kernel.import_kernel_module("ted_edit")
                if (op.kind == "delete" and not edit.OBJECT_DELETE_VERIFIED
                        or op.kind in ("move", "rotate", "field") and not edit.OBJECT_WRITES_VERIFIED
                        or op.kind == "marker_hint" and not MARKER_HINT_WRITES_VERIFIED
                        or op.kind == "starting_object" and not STARTING_OBJECT_WRITES_VERIFIED):
                    return self._replayed_planes()
                if op.in_map:
                    from .templates import IN_MAP_DUPLICATE_VERIFIED
                    if not IN_MAP_DUPLICATE_VERIFIED:
                        return self._replayed_planes()
                continue
            return self._replayed_planes()
        # The planes open_document would read, from the preview's cached
        # read-only parse: no second parse, roster or feature decode.
        planes = kernel.terrain_planes(self.preview_bytes)
        # Undo can restore a pre-bake preview while the replay checkpoint keeps
        # saved lighting. Leave that reconciliation to the established path.
        if not np.array_equal(self.light, planes["light"]):
            return self._replayed_planes()
        return self.preview_bytes, planes

    def _replayed_planes(self):
        _, current, planes = self._replay_with_plan(kernel.terrain_planes)
        return current, planes

    def autosave_job(self):
        """Capture the current state and return a callable that stages it.

        The capture runs on the caller's thread; the callable may run on a
        worker. It returns map bytes that went through the same kernel replay
        and gates as save, and it never touches this document: not its file,
        its dirty state or its history.
        """
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before autosaving")
        point, operations = self._save_point(self.pending_operations)
        # The replay base's owed lighting copies, when the replay needs them,
        # are made on the worker (and not kept: the document's own replay
        # makes and keeps them).
        root = None
        if point is None:
            if self._root_refusal is not None:
                raise SaveRefused(getattr(self._root_refusal, "error_class", type(self._root_refusal).__name__),
                                  str(self._root_refusal))
            prefix = self._root_prefix
            if not _extends(operations, prefix):
                raise SaveRefused("replay-base-released", "the edits do not extend the replay base")
            root, operations = (self._root_base, self._root_copies), operations[len(prefix):]
        path, light, preview, checkpoint = self.path, self.light, self.preview_bytes, self._replay_checkpoint
        planes = {name: plane.copy() for name in ("heights", "layers", "passability")
                  if (plane := getattr(self, name)) is not None}
        check = self._check

        def stage():
            # The copy is the replay's, but it stands for this preview: an
            # unverified preview is never autosaved (the check runs here, on
            # the worker, when the idle verifier has not run it yet).
            _require_verified(check)
            base = point[1] if root is None else _copied_base(*root)
            current, baseline, _ = _replay(base, operations, path, light, preview, checkpoint,
                                           planes=_replay_planes)
            changed = {name: plane for name, plane in planes.items()
                       if baseline.get(name) is not None and not np.array_equal(plane, baseline[name])}
            return kernel.stage_document(current, changed)
        return stage

    @property
    def source_digest(self):
        """SHA-256 of the file state this document's edits started from."""
        return hashlib.sha256(self.original_bytes).hexdigest()

    @classmethod
    def recover(cls, data: bytes, path: str | Path | None = None, *, source_digest=None,
                lighting_stale=False, map_sidecar=None, map_sidecar_sha256=None, **kwargs):
        """Open autosaved bytes as an unsaved edit of the map at ``path``.

        The document keeps ``path`` and is dirty against the file on disk, so
        Save writes the recovered state there and Revert reloads the original.
        ``source_digest`` is the digest of the file the edits started from;
        when the file on disk no longer matches it, ``source_changed`` is set
        and Save to ``path`` is refused with source-changed (Save As works).
        """
        document = cls(path, data, **kwargs)
        disk = None
        if document.path is not None and document.path.is_file():
            disk = document.path.read_bytes()
        document.source_changed = (disk is not None and source_digest is not None
                                   and hashlib.sha256(disk).hexdigest() != source_digest)
        # Save compares the disk with original_bytes before replacing it; an
        # empty value never matches an existing file.
        document.original_bytes = disk if disk is not None and not document.source_changed else b""
        document._saved_transform_state = (disk, *document._saved_transform_state[1:])
        document.recovered_lighting_stale = bool(lighting_stale and document.heights is not None)
        # The autosaved sidecar proves its bound data (path records, group
        # and layer members) belongs to these bytes only when its metadata
        # names their digest. Otherwise (no sidecar, legacy or mismatched
        # metadata, the map gone) every section's bound data is held before
        # anything uses it (sidecars.harden, the one recovery gate); the
        # held sidecar is what later autosaves keep.
        proven = map_sidecar is not None and map_sidecar_sha256 == hashlib.sha256(data).hexdigest()
        if map_sidecar is not None:
            # The disk sidecar stays the saved one; the autosaved one is the
            # document's, so it is dirty when they differ.
            value, messages = sidecars.from_json(map_sidecar)
        else:
            value, messages = document._raw_sidecar
        if not proven:
            from . import paths as recipes
            value = sidecars.harden(value, recipes.HOLD_RECOVERED)
        # Proven or not, members are then bound to the recovered bytes like
        # any open: a section the autosave copied unchanged (written by an
        # older build) names other bytes, so its own proofs decide.
        recovered, more = document._validated_sidecar(value, messages, data=data)
        document._own(sidecar=recovered)
        document.sidecar_messages = more
        return document

    def _transform_sidecar(self, operation, opened):
        """(the sidecar after ``operation``, its messages, the protected
        vertices it changes as a callable count)."""
        old_shape, new_shape = (self.height, self.width), (opened.model.height, opened.model.width)
        kind = operation.kind
        moved, messages = sidecars.transform(
            self.sidecar, kind, dx=getattr(operation, "dx", 0) or 0, dy=getattr(operation, "dy", 0) or 0,
            angle=getattr(operation, "angle", 0.0) or 0.0, old_shape=old_shape, new_shape=new_shape)

        def count():
            parameter = ((operation.dx, operation.dy) if kind == "shift"
                         else operation.angle if kind == "rotate" else None)
            mask = protection.protected_mask(moved.protect, new_shape)
            source = protection.source_index(kind, parameter, old_shape, new_shape)
            old = {name: getattr(self, name) for name in protection.PLANES}
            new = {"heights": opened.heights, "layers": opened.model.layers,
                   "passability": opened.model.passability}
            # Protected vertices the new grid no longer holds (a shrinking
            # Resize, Rotate's corners) are changed too, even when their
            # region is dropped with them.
            removed = protection.removed_count(protection.protected_mask(self.sidecar.protect, old_shape),
                                               source)
            return protection.changed_count(mask, old, new, source) + removed
        return moved, messages, count

    def _apply_map_transform(self, operation: kernel.MapTransformOperation, label: str, *,
                             confirm: Callable[[int], bool] | None = None,
                             join_stroke: bool = False) -> tuple[bool, list[int] | tuple[()]]:
        can_resize_space: bool = self.kind == "space" and operation.kind == "resize" and self.settings_editable
        if not can_resize_space and (self.kind != "land" or not self.editable):
            raise kernel.WriteRefusal("read-only-map", "Map transforms require editable land")
        if not join_stroke:
            self._require_no_stroke("Finish the stroke before transforming the map", script_message=TRANSFORM_IN_SCRIPT)
        if operation.kind in sidecars.DROPS_RECORDS and sidecars.unreadable_sections(self.sidecar):
            # Data this build cannot read cannot be moved with the map, and
            # would name the wrong ground for a build that reads it.
            raise kernel.WriteRefusal("sidecar-unreadable", sidecars.UNREADABLE_TEXT
                                      + "; Shift, Rotate, Resize and a height map load are refused")
        lighting = self._lit_heights, self._file_lit_heights
        if self._file_lit_heights is not None:
            # The transform works from the replayed file light; the in-session
            # bake (compute_shadows) is dropped with it.
            self._lit_heights, self._file_lit_heights = self._file_lit_heights, None
        # Brushes are deferred in preview_bytes. Replay them before transforming,
        # and retain any direct plane changes as ordered intents as well.
        origin, current, opened = self._replay_with_plan()
        extra = []
        for name, baseline in (("heights", opened.heights), ("layers", opened.model.layers),
                               ("passability", opened.model.passability)):
            plane = getattr(self, name)
            if baseline is not None and not np.array_equal(plane, baseline):
                extra.append(kernel.PlaneOperation(name, (0, self.height), (0, self.width), plane.tobytes()))
        current = kernel.stage_operations(current, extra)
        staged, deleted = kernel.stage_map_transform(current, operation)
        if staged == current:
            if operation.kind in ("heightmap_load", "heightmap_recompute"):
                requested_range: tuple[float, float] = (operation.hmin, max(operation.hmin, operation.hmax))
                if requested_range != self.height_reference_range:
                    self.height_reference_range = requested_range
                    self._transform_state = (*self._transform_state[:-1], requested_range)
                    self._notify(FULL)
                    return True, deleted
            return False, deleted
        from . import object_ops
        _, spared = object_ops.spare_protected(self, deleted)
        if spared:
            # A bulk route never removes a locked or hidden object (P8-D11).
            self._lit_heights, self._file_lit_heights = lighting
            raise kernel.WriteRefusal("protected-objects", f"{spared} locked or hidden objects would leave the map; "
                                      "unlock or show their layers first")
        opened = kernel.open_document(self.path, staged)
        # Protect regions do not apply to whole-map transforms: the user
        # confirms the count of protected vertices changed (X1); Rotate,
        # Shift and Resize move the regions with the map.
        moved, messages = self.sidecar, ()
        if (self.sidecar.protect or self.sidecar.paths or self.sidecar.raw_items
                or self.sidecar.reference is not None):
            # Paths (X4) and the reference image (X8) move with the map too;
            # only regions are counted.
            moved, messages, count = self._transform_sidecar(operation, opened)
            if confirm is not None and self.sidecar.protect:
                changed = count()
                if changed and not confirm(changed):
                    # Declined: nothing changes, the in-session bake included.
                    self._lit_heights, self._file_lit_heights = lighting
                    return False, ()
        if operation.kind == "shift" and spline_groups.read_groups(moved):
            from . import fields

            world_width: float | None = fields.read_value(self, "map.world_width")
            cell_world: float = protection.CELL if world_width is None else world_width / self.width
            moved = spline_groups.shift_groups(
                moved, self.objects, self.preview_bytes, opened.model.objects, staged,
                (operation.dx * cell_world, operation.dy * cell_world),
            )
        else:
            moved = spline_groups.prune_members(moved, opened.model.objects, staged)
        settings = self._settings_snapshot(staged)
        initial = self._settings_snapshot(self.preview_bytes) if self._initial_settings_signature is None else None
        # All staging/readback must succeed before clearing redo or mutating state.
        # A prior save may have baked lighting since the last transform.
        self._transform_state = (self._transform_state[0], *self._transform_snapshot()[1:])
        automatic: bool = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture_objects()
        self.pending_operations.extend([*extra, operation])
        # Replayed from the verified checkpoint through the full gates.
        self._object_preview_bytes, self.tree, self._check = staged, opened.tree, None
        self._preview_origin = origin
        self.width, self.height = opened.model.width, opened.model.height
        self.space_extent = opened.model.space_extent
        self._own(heights=None if opened.heights is None else opened.heights.copy(),
                  layers=None if opened.model.layers is None else opened.model.layers.copy(),
                  passability=None if opened.model.passability is None else opened.model.passability.copy())
        self.light = self._readonly(opened.model.light)
        self._own(objects=opened.model.objects, decals=opened.model.decals, tracks=opened.model.tracks,
                  zones=opened.model.zones)
        self.layer_names, self.errors = opened.model.layer_names, dict(opened.model.errors)
        # Ids survive the transform; members it deleted leave their groups
        # and layers in the same entry (locked objects move with the map).
        moved, _ = object_layers.prune(moved, {o.objectid for o in self.objects})
        self._own(sidecar=moved)
        self.sidecar_messages = messages
        if initial is not None:
            self._initial_settings_signature = initial
        self._settings_signature = settings
        if operation.kind == "rotate":
            self._lit_heights = self.heights.copy()
        elif operation.kind == "shift":
            # The shift wraps the baked light plane with the heightfield.
            self._lit_heights = np.roll(self._lit_heights, (operation.dy, operation.dx), axis=(0, 1))
        elif self.heights is not None:
            # Preserve stale lighting in the overlap; the kernel's new fill
            # has matching heights/light and needs no additional bake.
            lit = self.heights.copy()
            rows = min(lit.shape[0], self._lit_heights.shape[0])
            columns = min(lit.shape[1], self._lit_heights.shape[1])
            lit[:rows, :columns] = self._lit_heights[:rows, :columns]
            self._lit_heights = lit
        if operation.kind in ("heightmap_load", "heightmap_recompute"):
            self.height_reference_range = (operation.hmin, max(operation.hmin, operation.hmax))
        elif operation.kind == "resize" and self.heights is not None:
            self.height_reference_range = tuple(map(float, self.height_range()))
        self._transform_state = self._transform_snapshot()
        if automatic:
            self.end_stroke()
        self._notify(FULL)
        return True, deleted

    def shift_map(self, dx, dy, *, move_tracks=False, move_decals=False, confirm=None):
        changed, _ = self._apply_map_transform(kernel.MapTransformOperation(
            "shift", dx=dx, dy=dy, move_tracks=move_tracks, move_decals=move_decals), "Shift map",
            confirm=confirm)
        return changed

    def reset_passability(self, *, confirm=None):
        changed, _ = self._apply_map_transform(
            kernel.MapTransformOperation("reset_passability"), "Reset Passability", confirm=confirm)
        return changed

    def reset_slope_passability(self):
        """Reset Passability on the Clear and Steep codes only (X2): every other
        code is kept and protect regions are honoured (the plane hook). One
        entry, or none when nothing changes. Returns (changed, protected_kept):
        the vertices written, and the protected vertices the rule would have
        changed."""
        if self.kind != "land" or not self.editable:
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        if self.passability is None or self.heights is None:
            raise kernel.WriteRefusal("plane-unavailable", "passability is not readable on this map")
        from . import slope_rule
        target = slope_rule.reset_slope_codes(self.passability, self.heights)
        mask = self.protected
        kept = 0 if mask is None else int(np.count_nonzero(mask & (target != self.passability)))
        changed = self._apply_plane("passability", slice(0, self.height), slice(0, self.width), target,
                                    label=RESET_SLOPES)
        return changed, kept

    def convert_water(self, *, confirm=None):
        changed, _ = self._apply_map_transform(
            kernel.MapTransformOperation("convert_water"), "Convert Water", confirm=confirm)
        return changed

    def rotate_map(self, angle, *, confirm=None):
        _, deleted = self._apply_map_transform(kernel.MapTransformOperation("rotate", angle=angle), "Rotate map",
                                               confirm=confirm)
        return deleted

    def _resize_operation(self, width: int, height: int) -> kernel.MapTransformOperation:
        # Land sizes are in patches; space sizes are the world-unit extent.
        if self.kind == "space":
            return kernel.MapTransformOperation("resize", extent_world_units=(float(width), float(height)))
        return kernel.MapTransformOperation("resize", width_patches=width, height_patches=height)

    def resize_map(self, width: int, height: int, *,
                   confirm: Callable[[int], bool] | None = None) -> bool:
        """Width and height are patches on a land map and world units on a space map."""
        changed, _ = self._apply_map_transform(self._resize_operation(width, height),
                                              "Resize map", confirm=confirm)
        return changed

    def height_range(self):
        """Min/Max spins: binary32 sample extremes times the height scale.

        Same values as the kernel's height_range on the staged map, read from
        the live sample plane so per-edit refreshes stay cheap.
        """
        scale = np.float32(self.height_scale)
        return (np.float32(np.float32(self.heights.min()) * scale),
                np.float32(np.float32(self.heights.max()) * scale))

    def load_height_map(self, red, hmin, hmax, *, confirm=None):
        """Load top-first pixels and return (changed, grid_resized)."""
        try:
            red = np.asarray(red)
        except (TypeError, ValueError) as exc:
            raise kernel.WriteRefusal("invalid-image", "Height map must be a rectangular integer array") from exc
        if red.ndim != 2 or min(red.shape) < 2:
            raise kernel.WriteRefusal("invalid-image", "Height map requires at least 2 rows and columns")
        if red.dtype.kind not in "ui" or np.any(red < 0) or np.any(red > 255):
            raise kernel.WriteRefusal("invalid-image", "Red-channel values must be integers 0..255")
        old_size = self.width, self.height
        changed, _ = self._apply_map_transform(kernel.MapTransformOperation(
            "heightmap_load", hmin=hmin, hmax=hmax, red=red.astype(np.uint8).tobytes(),
            red_width=red.shape[1], red_height=red.shape[0]), "Load height map", confirm=confirm)
        return changed, old_size != (self.width, self.height)

    def recompute_height_map(self, hmin, hmax, *, confirm=None):
        changed, _ = self._apply_map_transform(kernel.MapTransformOperation(
            "heightmap_recompute", hmin=hmin, hmax=hmax, reference_range=self.height_reference_range), "Recompute height map", confirm=confirm)
        return changed

    def delete_objects(self, objectids, *, label="Delete objects"):
        return self._apply_objects([kernel.ObjectOperation("delete", oid) for oid in dict.fromkeys(objectids)],
                                   label)

    def delete_object(self, objectid):
        return self.delete_objects([objectid])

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

    def footprint_state(self, type_crc):
        """The raw footprint state (dims, None or placement_tools.Unresolved)
        for the analysis layers, which report a failed one as unknown, and
        for the tools' per-session caches, which warm the host's cache with
        it for their previews. Never a footprint to occupy cells with."""
        return self.obstacle_footprint(type_crc) if type_crc is not None else None

    def known_footprint(self, type_crc):
        """``type_crc``'s footprint (dims or None) for an edit that consults
        occupancy: Cell Snap placement and moves, Skip occupied, and
        obstacle_cells. The one check: a footprint that
        failed to resolve refuses the edit, before anything is staged, with
        WriteRefusal "footprint-unknown" naming the type; it is never taken
        as empty. It always reads the hook's current state, never a state a
        caller kept: a worker failure delivered after a
        tool warmed its cache refuses the next commit. A type still
        resolving on a worker (None from the hook meanwhile) keeps the
        earlier behaviour."""
        state = self.footprint_state(type_crc)
        refusal = footprint_refusal(type_crc, state)
        if refusal is not None:
            raise refusal
        return state

    def _footprint_cells(self, type_crc, position, heading):
        from .placement_tools import footprint_cells
        dims = self.known_footprint(type_crc) if type_crc is not None else None
        return footprint_cells(*position[:2], heading, *dims) if dims else set()

    def occupied_cells(self):
        """The cells the editor's runtime occupancy marks (pass52): each
        LAND_OBSTACLE footprint sample (runtime dims) kept only where a
        vertical ray hits the footprint model's collision triangles; a type
        without Fine_Tune_Occupied_Passability keeps every sample
        (placement_tools.occupancy).

        Each object's cells are kept between calls while its type, position,
        rotation and occupancy entry are unchanged: the ray tests take about
        0.5 s on a shipped 6000-object map, and the overlay asks again on
        every edit."""
        cells = set()
        if self.kind != "land":
            return cells
        previous, memo = getattr(self, "_occupied_memo", {}), {}
        for obj in self.objects:
            own = MapDocument._own_cells(self, obj, previous, memo)
            if own:
                cells.update(own)
        self._occupied_memo = memo
        return cells

    def _own_cells(self, obj, previous, memo):
        """One object's occupied cells (occupied_cells), from either memo or
        computed and stored in ``memo``; None for a type that occupies nothing."""
        from .placement_tools import footprint_cells, occupied_triangles
        runtime = self.occupancy(obj.type_crc)
        if not runtime:
            return None
        key = (int(obj.type_crc), tuple(float(v) for v in obj.position),
               tuple(float(v) for v in obj.rotation))
        hit = previous.get(key) or memo.get(key)
        if hit is not None and hit[0] is runtime:
            own = hit[1]
        else:
            dims, mesh = runtime
            triangles = None if mesh is None else occupied_triangles(mesh, obj.position, obj.rotation)
            own = frozenset(footprint_cells(*obj.position[:2], obj.rotation[2], *dims, triangles=triangles))
        memo[key] = (runtime, own)
        return own

    def object_cells(self, objectid):
        """The cells one object occupies (the cells occupied_cells unions for
        it), from the same per-object memo; empty off land or for a type
        that occupies nothing."""
        if self.kind != "land":
            return frozenset()
        memo = getattr(self, "_occupied_memo", None)
        if memo is None:
            memo = self._occupied_memo = {}
        return MapDocument._own_cells(self, self.object(objectid), memo, memo) or frozenset()

    def shield_cells(self):
        """{(x, y): bits} of the cells raised base shields occupy as
        secondary occupants (placement_tools.shield_ring_cells, pass52)."""
        from .placement_tools import shield_ring_cells
        cells = {}
        if self.kind == "land":
            for obj in self.objects:
                shield = self.shield_occupation(obj.type_crc)
                if shield:
                    for cell in shield_ring_cells(obj.position[0], obj.position[1], shield[0]):
                        cells[cell] = cells.get(cell, 0) | int(shield[1])
        return cells

    def obstacle_cells(self, *, exclude=()):
        blocked = set()
        if self.kind == "land":
            for obj in self.objects:
                if obj.objectid not in exclude:
                    blocked.update(self._footprint_cells(obj.type_crc, obj.position, obj.rotation[2]))
        return blocked

    def placement_positions(self, positions, *, cell_snap=False, type_crc=None, heading=0., headings=None,
                            cell_snaps=None):
        from .placement_tools import resolve_placement_positions
        snaps = cell_snap if cell_snaps is None else any(cell_snaps)
        return resolve_placement_positions(
            positions, position_at=lambda x, y: kernel.object_position(self.tree, self.heights, x, y, 0.),
            kind=self.kind, passability=self.passability,
            blocked=self.obstacle_cells() if snaps else set(),
            bounds=self.playable_bounds() if snaps and self.kind == "land" else None,
            footprint=self.known_footprint(type_crc) if snaps and self.kind == "land" and type_crc is not None else None,
            heading=heading, headings=headings, cell_snap=cell_snap, cell_snaps=cell_snaps)

    def place_object(self, provider, choice, x, y, *, heading=0., label="Place object", z=None,
                     cell_snap=False):
        return self.place_objects(provider, choice, [(x, y)], heading=heading, label=label,
                                  z=z, cell_snap=cell_snap)[0]

    def place_objects(self, provider, choice, positions, *, heading=0., label="Place objects",
                      z=None, cell_snap=False, headings=None, cell_snaps=None, choices=None, zs=None):
        """Place ``choice`` at each position, in one object transaction.

        ``choices`` (one per position, Phase 7 spline placement) places
        several types in the same transaction; it never snaps to cells.
        ``zs`` (one per position, space maps only: M9's Z spread) stages each
        z through the same ``object_position(..., keep_z=True)`` and space
        bounds check a single ``z`` uses."""
        positions = tuple(positions)
        if zs is not None:
            zs = tuple(zs)
            if self.kind != "space":
                raise ValueError("Per-object z is for space maps")
            if len(zs) != len(positions):
                raise ValueError("Each placement position needs a z")
            if z is not None:
                raise ValueError("Pass one z or one per position, not both")
        if choices is not None:
            choices = tuple(choices)
            if len(choices) != len(positions):
                raise ValueError("Each placement position needs a type")
            if cell_snap or (cell_snaps is not None and any(cell_snaps)):
                raise ValueError("Mixed-type placement does not snap to cells")
        individual = headings is not None or cell_snaps is not None
        headings = (heading,) * len(positions) if headings is None else tuple(headings)
        if len(headings) != len(positions):
            raise ValueError("Each placement position needs a heading")
        if cell_snaps is not None:
            cell_snaps = tuple(cell_snaps)
            if len(cell_snaps) != len(positions):
                raise ValueError("Each placement position needs a snap setting")
        index, template = provider.resolve(choice)
        if choices is None:
            resolved = ((index, template),) * len(positions)
        else:
            # One resolution per distinct type (setdefault would evaluate
            # resolve() for every position).
            by_choice = {choice: (index, template)}
            for c in choices:
                if c not in by_choice:
                    by_choice[c] = provider.resolve(c)
            resolved = tuple(by_choice[c] for c in choices)
        crc = kernel.import_kernel_module("crc").eaw_crc32(choice.name)
        points = self.placement_positions(positions, cell_snap=cell_snap, type_crc=crc, heading=heading,
                                          headings=headings if individual else None,
                                          cell_snaps=cell_snaps)
        if z is not None:
            points = [point if self.kind == "land" and (cell_snap if cell_snaps is None else cell_snaps[n])
                      else kernel.object_position(self.tree, self.heights, *point[:2], z, keep_z=True)
                      for n, point in enumerate(points)]
        if zs is not None:
            points = [kernel.object_position(self.tree, self.heights, *point[:2], zs[n], keep_z=True)
                      for n, point in enumerate(points)]
        populate = kernel.import_kernel_module("ted_populate")
        ids = populate.allocate_ids([obj.objectid for obj in self.objects], len(points))
        sources = (choice,) * len(positions) if choices is None else choices
        operations = [kernel.ObjectOperation("duplicate" if label == "Duplicate objects" else "place",
            oid, (*position, 0., 0., angle), index_, template_, source.source == "map")
            for oid, position, angle, (index_, template_), source in zip(ids, points, headings, resolved, sources)]
        if operations:
            self._apply_objects(operations, label)
        return ids

    def duplicate_objects(self, provider, objectids):
        from .templates import TemplateChoice
        operations = []
        populate = kernel.import_kernel_module("ted_populate")
        ids = populate.allocate_ids([obj.objectid for obj in self.objects], len(objectids))
        for oid, new_id in zip(objectids, ids):
            obj = self.object(oid)
            index, template = provider.from_map(oid)
            operations.append(kernel.ObjectOperation("duplicate", new_id,
                (*obj.position, *obj.rotation), index, template, True))
        self._apply_objects(operations, "Duplicate objects")
        return ids

    def replace_type(self, objectids: Iterable[int], provider: "TemplateProvider", choice: "TemplateChoice", *,
                     label: str = REPLACE_TYPE) -> ReplaceResult:
        """Replace each object with a fresh template of ``choice`` (P8-D3, X3).

        One undo entry keeps positions, rotations, owners and every other field
        the new type holds, deletes the old objects and remaps sidecar memberships.
        Existing team entries are retained; entries required by the destination
        are added. Unreadable or incompatible carried values refuse the whole
        command before anything is staged.
        """
        import dataclasses
        import math
        if not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        ids = tuple(objectids)
        if len(set(ids)) != len(ids):
            raise kernel.WriteRefusal("object-resolution", "An object is listed twice")
        sources = [self.object(oid) for oid in ids]
        index, template = provider.resolve(choice)
        name = choice.name.upper()
        target_crc = kernel.import_kernel_module("crc").eaw_crc32(choice.name)
        targets = [obj for obj in sources if obj.type_crc != target_crc]
        skipped = len(sources) - len(targets)
        if not targets:
            raise kernel.WriteRefusal("replace-type", f"Every target is already {name}")
        # Read every carried value now: an unreadable one refuses before staging.
        # Both behaviours are kept even when empty: the To template's own hint
        # or Starting Object must not reach an object that had none.
        carried = [(obj, self.carried_values(obj.objectid)) for obj in targets]
        # Each new object takes its source's exact position: the commit helper
        # clamps land coordinates to the grid, and Replace type never moves one.
        if self.kind == "land":
            positions = [tuple(float(v) for v in obj.position) for obj in targets]
            if not all(math.isfinite(v) for position in positions for v in position):
                raise kernel.WriteRefusal("invalid-position", "Position must be finite")
        else:
            positions = kernel.object_positions(self.tree, self.heights,
                                                [tuple(obj.position) for obj in targets], keep_z=True)
        indices = {}
        for team_entry in {obj.has_team_entry for obj in targets}:
            # A team-assignable destination must keep its placement template's
            # entry even when replacing a prop without one (kernel census gate).
            variant: Any = dataclasses.replace(template, team_entry=team_entry or template.team_entry)
            indices[team_entry] = (type(index)(index.editor_build, {variant.type_name: variant}), variant)
        # The Marker Hint and Starting Object writes, decided before anything is
        # staged from the To template's own record (every new object is that
        # record): a refusal here leaves the map untouched.
        behaviour_writes, dropped = self._behaviour_writes(
            [(obj.objectid, f"OBJECTID {obj.objectid}", values, template, name, obj.owner)
             for obj, values in carried], provider, required=_REPLACE_REQUIRED)
        with self._hold_notifications(), self.grouped(label):
            populate = kernel.import_kernel_module("ted_populate")
            new_ids = populate.allocate_ids([o.objectid for o in self.objects], len(targets))
            mapping = dict(zip((obj.objectid for obj in targets), new_ids))
            self._apply_objects([kernel.ObjectOperation(
                "place", new, (*position, *obj.rotation), *indices[obj.has_team_entry],
                choice.source == "map") for obj, new, position in zip(targets, new_ids, positions)], label)
            for obj, new in zip(targets, new_ids):
                if self.object(new).has_team_entry != (obj.has_team_entry or template.team_entry):
                    raise kernel.WriteRefusal(
                        "team-entry", f"{name} cannot keep the team entry of OBJECTID {obj.objectid}")
            for text, count in self._carry(
                    [(mapping[obj.objectid], values) for obj, values in carried], provider,
                    required=_REPLACE_REQUIRED, label=label,
                    behaviours={mapping[old]: writes for old, writes in behaviour_writes.items()},
                    sources={new: old for old, new in mapping.items()}, name=name).items():
                dropped[text] = dropped.get(text, 0) + count
            # The memberships move before the delete, whose prune would
            # otherwise drop them with the old ids.
            remapped = sidecars.remap_objects(self.sidecar, mapping)
            if remapped != self.sidecar:
                self.set_sidecar(remapped, label=label)
            self._apply_objects([kernel.ObjectOperation("delete", obj.objectid) for obj in targets], label)
        return ReplaceResult(mapping, skipped, dropped)

    def carried_values(self, objectid) -> Carried:
        """The values Replace type and Place prefab carry from ``objectid``;
        an unreadable Marker Hint or Starting Object refuses."""
        return self.carried_of((self.object(objectid),))[0]

    def carried_of(self, objects) -> tuple:
        """``carried_values`` of each ``ObjectInfo`` of ``objects`` (the
        current roster's), in one pass."""
        return tuple(Carried(carried_raw(obj), hint, pad)
                     for obj, (hint, pad) in zip(objects, self.behaviours_of(objects)))

    def behaviours_of(self, objects) -> tuple:
        """(Marker Hint, Starting Object) of each ``ObjectInfo`` of
        ``objects`` (the current roster's), read from the preview's parse;
        an unreadable one refuses. The part of ``carried_of`` that reads the
        document: the object table export reads it for every object at the
        command (about 2000 on a large map) and the rest in the worker."""
        marker_hint, starting_object = self.marker_hint, self.starting_object
        out = []
        for obj in objects:
            objectid, key = obj.objectid, "marker_hint"
            try:
                hint = marker_hint(objectid)
                key = "starting_object"
                pad = starting_object(objectid)
            except ValueError as exc:
                from .object_fields import field_for
                raise kernel.WriteRefusal("replace-type", f"OBJECTID {objectid}: cannot read the "
                                                          f"{field_for(key).label}: {exc}") from exc
            out.append((hint, pad))
        return tuple(out)

    def _behaviour_writes(self, items, provider, *, required):
        """Each new object's Marker Hint and Starting Object writes, decided
        before anything is staged. ``items`` are ``(key, who, Carried, To
        template, type name, owner)``. A carried value the type cannot hold
        is dropped and counted; where the template's own value would then
        stand in and cannot be cleared, a behaviour in ``required`` refuses
        and any other is counted as dropped. Returns ({key: [(field,
        value)]}, {label: count})."""
        from .object_fields import field_for
        held_by, writes_by, dropped = {}, {}, {}
        for key_, who, carried, template, name, owner in items:
            held = held_by.get(id(template))
            if held is None:
                held = held_by[id(template)] = _template_behaviours(template)
            writes = writes_by[key_] = []
            for key in ("marker_hint", "starting_object"):
                value = getattr(carried, key)
                field = field_for(key)
                empty = "" if key == "marker_hint" else 0
                new_value = held[key]
                template_set = new_value is not None and new_value != empty
                clearable = (not template_set
                             or _behaviour_writable(key, held, provider, template.type_name, owner, empty))
                if value is None or value == empty:
                    if not template_set:
                        continue
                    if clearable:
                        writes.append((field, empty))
                    elif key in required:
                        raise kernel.WriteRefusal(
                            "replace-type", f"{who} has no {field.label}; {name}'s "
                            f"{field.label} cannot be cleared on the new object")
                    else:
                        dropped[field.label] = dropped.get(field.label, 0) + 1
                elif _behaviour_writable(key, held, provider, template.type_name, owner, value):
                    writes.append((field, value))
                else:
                    # Dropped: the To template's own value must not stand in for it.
                    if template_set:
                        if clearable:
                            writes.append((field, empty))
                        elif key in required:
                            raise kernel.WriteRefusal(
                                "replace-type", f"{who}: its {field.label} cannot be "
                                f"carried and {name}'s cannot be cleared")
                    dropped[field.label] = dropped.get(field.label, 0) + 1
        return writes_by, dropped

    def _carry(self, pairs, provider, *, required, label, behaviours=None, sources=None, name=""):
        """Stage one ``_apply_objects`` writing to each new object of
        ``pairs`` ((new id, Carried)) the raw fields its type holds and its
        decided behaviour writes. A field the type cannot hold is dropped
        and counted, unless it is the owner and "owner" is in ``required``
        (then the whole command refuses), and so is a field name this editor
        does not carry. Returns the dropped labels and counts."""
        from . import object_fields
        from .object_fields import field_for, field_operations
        dropped, operations = {}, []
        for new, carried in pairs:
            who = f"OBJECTID {sources[new] if sources else new}"
            made = dict(self.object(new).fields)
            raw = dict(carried.raw)
            if ("owner" in required and made.get("object.owner") is not None
                    and raw.get("object.owner") is None):
                raise kernel.WriteRefusal("owner", f"{who} has no owner; {name} would give it one")
            for kernel_name, value in carried.raw:
                key = _CARRIED_KEY.get(kernel_name)
                if key is None:
                    dropped[kernel_name] = dropped.get(kernel_name, 0) + 1
                elif object_fields.field_gate(field_for(key), self, (new,))[0]:
                    operations.append(kernel.ObjectOperation("field", new, (kernel_name, value)))
                elif made.get(kernel_name) == value:
                    continue        # not writable here, but the new record already holds it
                elif key == "owner" and "owner" in required:
                    raise kernel.WriteRefusal("owner", f"{name} cannot hold an owner ({who})")
                else:
                    for dropped_key in (("reflection", "refraction") if key == "reflection" else (key,)):
                        text = field_for(dropped_key).label
                        dropped[text] = dropped.get(text, 0) + 1
            for field, value in (behaviours or {}).get(new, ()):
                operations.extend(field_operations(field, self, (new,), value))
        # Separate stagings: deletes shift the record occurrences an edit in
        # the same call resolved (the kernel refuses it as a conflict).
        if operations:
            self._apply_objects(operations, label)
        return dropped

    def placement_bounds(self):
        """(xmin, xmax, ymin, ymax), inclusive: where a placed object may
        stand. The land grid, or a space map's extent around its centre."""
        m = kernel._modules()
        if self.kind == "land":
            grid = m.terrain.read_height_grid(self.tree)
            cell = m.terrain.CELL_WORLD_UNITS
            return 0., (grid.width - 1) * cell, 0., (grid.height - 1) * cell
        width, height = kernel.space_extent(self.tree)
        return -width / 2, width / 2, -height / 2, height / 2

    def place_prefab(self, provider, placements, *, label=PLACE_PREFAB, absolute_z=False) -> PrefabResult:
        """Place every object of a prefab in one entry (P8-D5, X5): each new
        object of its placement's type at its x, y (z: the height above the
        ground on land, the z on space) and rotation, with its team entry
        when given, carrying every field its type holds; a field it cannot
        hold is dropped and counted, never refused. Placements off the map
        are left out and counted. Every template is resolved before anything
        is staged, so a refusal there changes nothing.

        ``absolute_z`` (the object table import, X7): a land z is the world
        z itself, and a z of None stands the object on the ground."""
        import dataclasses
        import math
        from dataclasses import replace as replaced
        if not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        placements = tuple(placements)
        m = kernel._modules()
        if self.kind == "land":
            grid = m.terrain.read_height_grid(self.tree)
            grid = replaced(grid, s16_values=tuple(int(v) for v in self.heights.ravel()))
            sampler = kernel.import_kernel_module("ted_heightmap")._terrain_height
        bounds = self.placement_bounds()
        inside = [p for p in placements
                  if all(math.isfinite(v) for v in (p.x, p.y, 0.0 if p.z is None else p.z, *p.rotation))
                  and (p.z is not None or absolute_z)
                  and bounds[0] <= p.x <= bounds[1] and bounds[2] <= p.y <= bounds[3]]
        off_map = len(placements) - len(inside)
        if not inside:
            raise kernel.WriteRefusal("prefab", "Every object of the prefab is off the map")
        resolved, indices = {}, {}
        for p in inside:
            if p.choice not in resolved:
                resolved[p.choice] = provider.resolve(p.choice)
            key = (p.choice, p.team_entry)
            if key not in indices:
                index, template = resolved[p.choice]
                if p.team_entry is not None and p.team_entry != template.team_entry:
                    template = dataclasses.replace(template, team_entry=p.team_entry)
                    index = type(index)(index.editor_build, {template.type_name: template})
                indices[key] = (index, template)
        positions = []
        for p in inside:
            if self.kind != "land":
                z = 0.0 if p.z is None else p.z
            elif absolute_z:
                z = float(sampler(grid, p.x, p.y)) if p.z is None else p.z
            else:
                z = float(sampler(grid, p.x, p.y)) + p.z
            positions.append(kernel.object_position(self.tree, self.heights, p.x, p.y, z, keep_z=True))
        behaviour_writes, dropped = self._behaviour_writes(
            [(n, f"Object {n + 1} of the prefab", p.carried, indices[(p.choice, p.team_entry)][1],
              p.choice.name.upper(), dict(p.carried.raw).get("object.owner"))
             for n, p in enumerate(inside)], provider, required=frozenset())
        with self._hold_notifications(), self.grouped(label):
            populate = kernel.import_kernel_module("ted_populate")
            ids = tuple(populate.allocate_ids([o.objectid for o in self.objects], len(inside)))
            self._apply_objects([kernel.ObjectOperation(
                "place", oid, (*position, *p.rotation), *indices[(p.choice, p.team_entry)],
                p.choice.source == "map") for oid, position, p in zip(ids, positions, inside)], label)
            for oid, p in zip(ids, inside):
                if p.team_entry is not None and self.object(oid).has_team_entry != p.team_entry:
                    raise kernel.WriteRefusal(
                        "team-entry", f"{p.choice.name.upper()} cannot keep the prefab's team entry")
            for text, count in self._carry(
                    [(oid, p.carried) for oid, p in zip(ids, inside)], provider, required=frozenset(),
                    label=label, behaviours={ids[n]: writes for n, writes in behaviour_writes.items()}).items():
                dropped[text] = dropped.get(text, 0) + count
        return PrefabResult(ids, off_map, dropped)

    def copy_objects(self, objectids, *, provider=None):
        """Copy in caller selection order without changing history.

        A provider resolves templates immediately, as Duplicate does. Without
        one, capture the same normalized record bytes and resolve the name at
        paste time. Neither path needs a live source object after this call.
        Keep the type name and record for Paste's clone fallback. With game
        XML, Paste creates fresh objects and copies only arrangement and rotation.
        """
        from .templates import TemplateChoice
        objects = [self.object(oid) for oid in objectids]
        if not objects:
            return []
        f = np.float32
        sums = [f(0), f(0), f(0)]
        for obj in objects:
            sums = [f(total + f(value)) for total, value in zip(sums, obj.position)]
        reciprocal = f(f(1) / f(len(objects)))
        centre = [f(total * reciprocal) for total in sums]
        entries = []
        if provider is None:
            m = kernel._modules()
            templates = kernel.import_kernel_module("ted_templates")
            tree = m.format.parse(self.preview_bytes)
            pre = m.populate.preflight(tree)
            # One scan of the list for every id (resolve_objectid scans it per call).
            index_of = (m.objects.ObjectIndex(tree).resolve if hasattr(m.objects, "ObjectIndex")
                        else (lambda objectid: m.objects.resolve_objectid(tree, objectid)))
        for obj in objects:
            index = template = None
            record_bytes = b""
            if provider is not None:
                index, template = provider.from_map(obj.objectid)
                # Own the index mapping as well as the immutable record bytes.
                index = type(index)(index.editor_build, {template.type_name: template})
            else:
                row = index_of(obj.objectid)
                span = pre.object_list.body.children[row].src_span
                record_bytes = templates.normalize_record(
                    templates.upgrade_legacy_record(
                        self.preview_bytes[span.offset:span.offset + span.length]))
            relative = tuple(float(f(f(value) - c)) for value, c in zip(obj.position, centre))
            entries.append(ObjectClipboardEntry(obj, relative, tuple(obj.rotation),
                                                index, template, record_bytes, self.kind))
        return entries

    def paste_objects(self, provider, clipboard, px, py, pz=0.):
        """Paste fresh types, or captured clones, in one object transaction."""
        self._write("paste_clone_count", 0)
        if not clipboard:
            return []
        from dataclasses import replace
        from .templates import TemplateChoice
        if provider.document is not self:
            from copy import copy
            provider = copy(provider)
            provider.document = self
        f = np.float32
        m = kernel._modules()
        kind = kernel.document_kind(self.tree)
        if kind == "land":
            grid = m.terrain.read_height_grid(self.tree)
            grid = replace(grid, s16_values=tuple(int(v) for v in self.heights.ravel()))
            bounds = (0., (grid.width - 1) * m.terrain.CELL_WORLD_UNITS,
                      0., (grid.height - 1) * m.terrain.CELL_WORLD_UNITS)
            sampler = kernel.import_kernel_module("ted_heightmap")._terrain_height
        else:
            width, height = kernel.space_extent(self.tree)
            bounds = (-width / 2, width / 2, -height / 2, height / 2)
        surviving = []
        point = tuple(f(value) for value in (px, py, pz))
        for entry in clipboard:
            x, y, z = (float(f(f(rel) + value)) for rel, value in zip(entry.position, point))
            if not (bounds[0] < x < bounds[1] and bounds[2] < y < bounds[3]):
                continue
            if kind == "land":
                z = float(sampler(grid, x, y))
            # Keep the explicitly computed z; never invoke the movement sampler.
            position = kernel.object_position(self.tree, self.heights, x, y, z, keep_z=True)
            index, template = entry.index, entry.template
            name = template.type_name if template is not None else provider.type_name(entry.source)
            in_map = True
            if provider.xml is not None:
                try:
                    index, template = provider.resolve(TemplateChoice(name, "xml"))
                    in_map = False
                except (kernel.WriteRefusal, KeyError):
                    pass
            if template is None:
                templates = kernel.import_kernel_module("ted_templates")
                template = templates.Template(name, entry.kind, entry.record_bytes, entry.source.has_team_entry)
                index = templates.TemplateIndex(templates.E2_PROVEN_EDITOR_BUILD, {name: template})
            surviving.append((entry, position, index, template, in_map))
        ids = m.populate.allocate_ids([obj.objectid for obj in self.objects], len(surviving))
        operations = [kernel.ObjectOperation("duplicate", oid, (*position, *entry.rotation),
                                               index, template, in_map)
                      for oid, (entry, position, index, template, in_map) in zip(ids, surviving)]
        if operations:
            self._apply_objects(operations, "Paste objects")
        self._write("paste_clone_count", sum(in_map for _, _, _, _, in_map in surviving))
        self._notify(NOTHING)      # the paste count; the objects were notified above
        return ids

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

    # --- whole-file verification (real-time editing RT3, verify.py) -------

    def _check_after(self, staged, debts, operations):
        """The check of ``staged``, which one staging call produced from the
        current preview with ``operations``; ``debts`` is what that call's
        ``kernel.deferred_staging`` collected (None: unknown, verified only by a
        replay)."""
        return verify.PreviewCheck.after_edit(
            self._check, staged, debts, self._replay_route([*self.pending_operations, *operations]))

    def _replay_route(self, operations):
        """A callable that rebuilds the object preview the pending
        ``operations`` describe from the verified bytes it was staged from
        (the preview's origin: the opened bytes, a save or a replay's base),
        through the kernel's full gates. Brush windows after the last map
        transform stage at save, not into the preview, so they are left out."""
        (prefix, base), operations = self._preview_origin, tuple(operations)
        if not _extends(operations, prefix):
            # Not this preview's operations: nothing to rebuild it from (the
            # check then fails closed, as for any replay that differs).
            prefix, base = (), self._root_base
        operations = operations[len(prefix):]
        last = max((i for i, op in enumerate(operations) if isinstance(op, kernel.MapTransformOperation)),
                   default=-1)
        operations = tuple(op for i, op in enumerate(operations)
                           if i < last or not isinstance(op, kernel.PlaneOperation))

        def replay():
            return kernel.stage_operations_from(None, base, operations)[0]
        return replay

    @property
    def verification(self):
        """verify.VERIFIED, PENDING or FAILED: the state of the (bytes, tree)
        pair the document shows now. Undo and redo restore a pair together
        with its state; a failed pair cannot be saved or autosaved."""
        return verify.VERIFIED if self._check is None else self._check.state

    @property
    def verification_error(self):
        """Why the current pair failed verification, else None."""
        return None if self._check is None else self._check.error

    @property
    def verification_check(self):
        """The current pair's verify.PreviewCheck, None when verified."""
        return self._check

    def verify_now(self):
        """Run the current pair's owed checks on this thread; returns the state."""
        return verify.VERIFIED if self._check is None else self._check.ensure()

    @paused
    def replay_from_checkpoint(self):
        """Rebuild the preview from the last verified checkpoint: the saved
        or opened bytes, with every pending operation since replayed through
        the kernel's full gates (the save replay, without its resume point), and
        adopt that as one undoable entry. Brush windows replay too, so the
        new preview carries the planes as a map transform's does.

        Returns True when the replay changed the preview bytes. A kernel
        refusal leaves the document as it was (still unverified)."""
        self._require_no_stroke("Finish the stroke before replaying")
        origin, operations = self._replay_plan(self.pending_operations)
        current, opened, checkpoint = _replay(origin[1], operations, self.path, self.light, self.preview_bytes)
        settings = self._settings_snapshot(current)
        changed = current != self.preview_bytes
        self.begin_stroke("Replay from the verified state")
        self.history.capture_objects()
        self._object_preview_bytes, self._check = current, None
        self._preview_origin = origin
        self._replay_checkpoint = checkpoint
        model = opened.model
        self._own(objects=model.objects, decals=model.decals, tracks=model.tracks, zones=model.zones)
        self._settings_signature = settings
        self.layer_names = model.layer_names
        self.end_stroke()
        self._notify()
        return changed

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

    def _issue_stroke(self, function, history, *args):
        """script_run's own stroke control: History's ``function`` (bound at
        import, so neither an instance attribute nor a class patch a script
        made can stand in for it: Ruling R25 (b)) called on ``history``. The token names that one function: the
        run guard admits it alone and spends the token on entry, so nothing
        it calls, a callback included, is admitted (Rulings R20, R22, R23)."""
        self._run_issued = function
        try:
            return function(history, *args)
        finally:
            self._run_issued = None

    def _require_no_stroke(self, message="Finish the stroke first", *, joins_script=False,
                           script_message=SCRIPT_REFUSAL):
        """The one "a stroke is open" refusal: ``message`` outside a script
        run; inside one, a command that ``joins_script`` (through ``grouped``)
        passes and any other refuses with ``script_message``. Inside a run it
        reads only the private run flag, never the script-reachable stroke
        or ``script_running`` (Ruling R22)."""
        if self._run is not None:
            if joins_script:
                return
            raise kernel.WriteRefusal("script", script_message)
        if self.history.stroke is None:
            return
        if self.script_running:
            if joins_script:
                return
            raise kernel.WriteRefusal("script", script_message)
        raise kernel.WriteRefusal("active-stroke", message)

    @contextmanager
    def script_run(self) -> Iterator[Stroke]:
        with self._edit_transaction(SCRIPT_LABEL) as stroke:
            yield stroke

    def agent_step(self, label: str) -> AbstractContextManager[Stroke]:
        self._require_no_stroke()
        return self._edit_transaction(label, agent_notifications=True)

    @contextmanager
    def _edit_transaction(self, label: str, *, agent_notifications: bool = False) -> Iterator[Stroke]:
        """An edit run as one undo entry with the supplied label or nothing (X12, P8-D8).
        Yields the open stroke. Any BaseException abandons the stroke (every
        captured window, the object snapshot, the clamps count and the redo
        stack restored) and is re-raised; a run that captured nothing is
        abandoned too, keeping the redo stack.

        The document's and the history's notifications are held for the
        whole run and go out once after it, when script_running is clear
        (Ruling R23): no callback, a script-registered one included, runs
        inside a run, and every consumer still hears of the commit or the
        abandon. Each hold is put back to the level the run found, so a
        nested hold that a second watchdog shot cut short cannot leave the
        views frozen.

        Whether the run changed anything is the private record's one
        outcome (``_ScriptRun.outcome``, Ruling R31), from bytes: nothing
        (a run that captured nothing, or only snapshots) rolls back with the
        redo stack kept; a change commits, even when the history keeps no
        entries; a write written back commits nothing and clears the redo
        stack, as any edit does. ``_run_verdict`` records the verdict for
        scripting.run's result (a change at max_entries=0 keeps no entry,
        and says so: Ruling R32)."""
        completed = False
        self._run_verdict = verdict = ""
        self._require_no_stroke()
        self.script_running = True
        clamps = self.clamps
        history = self.history
        held, history_held = self._held, history._hold_notifications()
        self._held = held + 1
        try:
            self._begin_owned_run()
            run = self._run
            stroke = self._issue_stroke(_BEGIN_STROKE, history, label)
            run.stroke = stroke             # part of the owned record (R21)
            # The private transaction (R26): the redo stack the run found
            # leaves the public stroke, which only mirrors the run from here.
            run.label, run.redo_before = stroke.label, stroke.redo_before
            stroke.redo_before = ()
            try:
                yield stroke
                # The end of the run: the same provenance check (R18), the
                # public state included (R32).
                self._require_provenance()
            except BaseException:
                # Restores read only the owned record (R18 (b)) and the
                # private transaction (R26): the run's own history rolls
                # back what the run recorded, whatever the document, the
                # history's stroke or its settings hold now (R21).
                self._write("history", history)
                self._restore_public()      # first: the restore below reads them (R32)
                self._issue_stroke(_ABANDON_STROKE, history)
                _reinstate_history(history, run.settings, keep=("stroke",))
                self._reinstall_owned()
                self._write("clamps", clamps)
                raise
            # Verified: the live document is the owned record, and no
            # script code runs from here on, so the commit reads the planes
            # and objects live; the transaction and the settings come from
            # the private record (R26).
            self._end_owned_run()
            _private_set(history, "stroke", None)
            settings = run.settings
            if run.empty():
                _ROLL_BACK(history, run.entry())
                _reinstate_history(history, settings, keep=("stroke",))
                self._write("clamps", clamps)
            else:
                # The verdict and the commit cannot complete apart: both
                # run inside the recovery (Ruling R32), and the close takes
                # the verdict instead of comparing again. A failure in
                # either is rolled back from the private record (Ruling
                # R28): the stacks as the run found them (the close may have
                # pushed, evicted and dropped), the windows, the objects and
                # the redo stack restored, the settings and the clamps put
                # back; then it is raised, so the result says nothing
                # changed and is true.
                undo, dropped = history._undo[:], history._dropped[:]
                try:
                    outcome = run.outcome(self)
                    if outcome:
                        _CLOSE(history, run.entry(), settings["max_entries"], settings["evicted"], outcome)
                    else:
                        _ROLL_BACK(history, run.entry())
                except BaseException:
                    history._undo[:] = undo
                    _private_set(history, "_dropped", dropped)
                    _private_set(history, "stroke", None)
                    _ROLL_BACK(history, run.entry())
                    _reinstate_history(history, settings, keep=("stroke",))
                    self._write("clamps", clamps)
                    raise
                if outcome:
                    _reinstate_history(history, settings, keep=("stroke", "evicted"))
                else:
                    _reinstate_history(history, settings, keep=("stroke",))
                    self._write("clamps", clamps)
                if outcome == CHANGED:
                    verdict = ENTRY_KEPT if settings["max_entries"] else NO_ENTRY_KEPT
                elif agent_notifications and outcome == REVERTED:
                    # A staged agent edit must clear Redo even if it wrote back the original content.
                    verdict = REVERTED
            completed = True
        finally:
            self._run_verdict = verdict
            self._end_owned_run()
            self._run_issued = None
            self.script_running = False
            notification_failures: list[str] | None = [] if agent_notifications and completed else None
            try:
                _release_transaction_notifications(self._release_notifications, held, notification_failures)
            finally:
                _release_transaction_notifications(history._release_notifications, history_held, notification_failures)
            if notification_failures:
                raise AgentNotificationFailed("; ".join(notification_failures))

    def _reseat_candidates(self, offsets, bounds):
        r0, r1, c0, c1 = bounds
        return tuple(o for o in self.objects if o.objectid in offsets
                     and c0 - 1 <= min(max(o.position[0] / 20, 0), self.width - 1) <= c1
                     and r0 - 1 <= min(max(o.position[1] / 20, 0), self.height - 1) <= r1)

    def preflight_reseat(self, offsets, bounds, *, checked=()):
        """Check new candidates before a stamp and return their approved ids."""
        from . import fields
        objects = tuple(o for o in self._reseat_candidates(offsets, bounds) if o.objectid not in checked)
        if objects:
            if not self.objects_editable:
                raise kernel.WriteRefusal("read-only-map", "Objects cannot be seated on this terrain")
            kernel.preflight_object_moves(fields.view(self), (o.objectid for o in objects))
        return {o.objectid for o in objects}

    def reseat_objects(self, offsets, bounds):
        from .terrain import sample_height
        objects = self._reseat_candidates(offsets, bounds)
        if not objects:
            return 0
        world = self.heights.astype(np.float32) * self.height_scale
        operations = []
        for obj in objects:
            z = sample_height(world, *obj.position[:2]) + offsets[obj.objectid]
            # Compare the actual binary32 payload, with a small absolute
            # tolerance for interpolation noise. Do not stage unchanged objects
            # in the brush's rectangular bounds or gaps between stamps.
            z = float(np.float32(z))
            if abs(z - obj.position[2]) > 1e-5:
                operations.append(kernel.ObjectOperation("move", obj.objectid, (*obj.position[:2], z)))
        return len(operations) if operations and self._apply_objects(operations, "Seat objects") else 0

    def ground_offsets(self):
        """Each object's z minus the ground under it (``terrain.sample_heights``
        of the live heights), read before a height write so ``apply_shape``
        reseats objects keeping their height above the ground."""
        from .terrain import sample_heights
        objects = tuple(self.objects)
        if not objects or self.heights is None:
            return {}
        world = self.heights.astype(np.float32) * self.height_scale
        xy = np.array([o.position[:2] for o in objects], dtype=np.float64).reshape(-1, 2)
        ground = sample_heights(world, xy[:, 0], xy[:, 1])
        return {o.objectid: o.position[2] - float(z) for o, z in zip(objects, ground)}

    def apply_shape(self, rows, cols, heights, *, label, passability=None, offsets=None, clamps=0):
        """One undo entry for a Ramp or Plateau (W1): the heights window, the
        optional passability window (the same rows and columns), then the
        objects reseated as a stroke reseats them. Returns the count of
        changed vertices and moved objects."""
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first", joins_script=True)
        # One notification for the whole shape: the views redraw its window once.
        with self._hold_notifications(), self.grouped(label):
            changed = self._apply_plane("heights", rows, cols, heights, label=label, clamps=clamps)
            if passability is not None and self.passability is not None:
                changed += self._apply_plane("passability", rows, cols, passability, label=label)
            if offsets:
                changed += self.reseat_objects(offsets, (rows.start, rows.stop, cols.start, cols.stop))
        return changed

    def import_region(self, plan, *, filters, label=IMPORT_REGION) -> RegionResult:
        """Commit a ``region_import.RegionPlan`` as one entry (X7): the slot
        names, then the heights, slots and passability (each kept where its
        family's mask refuses, and where protected: ``_apply_plane``), the
        objects already there reseated, then the clones with new ids, each
        standing at the new ground plus its height above the source ground.
        ``filters`` maps each plane to its family's mask filters, judged on
        the map before the import. Refuses before anything is staged when
        the map moved past the plan; a failure anywhere cancels the group."""
        from . import masking
        from .terrain import sample_height
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        if self.revision != plan.revision or self.heights.shape != tuple(plan.shape):
            raise kernel.WriteRefusal("stale-plan", "The map changed since the import was planned; import again")
        if plan.objects and not self.objects_editable:
            raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
        rows, cols = plan.rows, plan.cols
        writes = {}
        for name in ("heights", "layers", "passability"):
            values = getattr(plan, name)
            if values is None:
                continue
            if getattr(self, name) is None:
                raise kernel.WriteRefusal("plane-unavailable", f"{name} is not readable on this map")
            keep = ~masking.window_mask(self, rows, cols, filters.get(name))
            writes[name] = np.where(keep, getattr(self, name)[rows, cols], values).astype(getattr(self, name).dtype)
        offsets = self.ground_offsets() if "heights" in writes else {}
        # A slot is named only when the import paints it (a masked or
        # protected rectangle names nothing).
        painted = set()
        if "layers" in writes:
            moved = writes["layers"] != self.layers[rows, cols]
            if self.protected is not None:
                moved &= ~self.protected[rows, cols]
            fresh = writes["layers"][moved]
            painted = {int(v) for v in np.unique(fresh)}
        names_added = tuple((slot, name) for slot, name in plan.names_added if slot in painted)
        changed, ids, reseated = {}, (), 0
        with self._hold_notifications(), self.grouped(label):
            for slot, name in names_added:
                self.set_field("terrain.layer_color", {"slot": int(slot)}, name)
            for name, values in writes.items():
                changed[name] = self._apply_plane(name, rows, cols, values, label=label)
            if offsets and changed.get("heights"):
                reseated = self.reseat_objects(offsets, (rows.start, rows.stop, cols.start, cols.stop))
            if plan.objects:
                ids = self._clone_region_objects(plan.objects, label, sample_height)
        return RegionResult(tuple(ids), changed, names_added, reseated)

    def _clone_region_objects(self, objects, label, sample_height):
        """One "duplicate" staging of ``objects`` (region_import.RegionObject)
        from their record bytes, byte for byte, with new ids."""
        templates = kernel.import_kernel_module("ted_templates")
        m = kernel._modules()
        world = self.heights.astype(np.float32) * self.height_scale
        top_x, top_y = (self.width - 1) * protection.CELL, (self.height - 1) * protection.CELL
        operations = []
        ids = m.populate.allocate_ids([obj.objectid for obj in self.objects], len(objects))
        for oid, obj in zip(ids, objects):
            x, y = float(np.float32(obj.x)), float(np.float32(obj.y))
            z = float(np.float32(sample_height(world, x, y) + obj.above))
            if not (all(math.isfinite(v) for v in (x, y, z)) and 0.0 <= x <= top_x and 0.0 <= y <= top_y):
                raise kernel.WriteRefusal("region-object", f"Object {obj.source_id} would not stand on this map")
            template = templates.Template(obj.name, "land", obj.record_bytes, obj.team_entry)
            index = templates.TemplateIndex(templates.E2_PROVEN_EDITOR_BUILD, {obj.name: template})
            position = kernel.object_position(self.tree, self.heights, x, y, z, keep_z=True)
            operations.append(kernel.ObjectOperation("duplicate", oid, (*position, *obj.rotation),
                                                     index, template, True))
        self._apply_objects(operations, label)
        return tuple(ids)

    def _path_gate(self, command):
        gate = self.feature_capability("tracks", command)
        if not gate.enabled:
            raise kernel.WriteRefusal("feature-write-unverified", gate.reason)

    def plan_path(self, path, *, index):
        """The Apply of ``path`` (X4) as a ``PathPlan``, reading only.

        ``index`` names the stored path being re-applied (its record is
        restored first: P8-K4), or None for a new one. Every refusal comes
        here, before ``apply_path`` touches anything."""
        from . import paths as recipes, shaping
        from .terrain import sample_heights
        if not self.editable or self.kind != "land" or self.heights is None:
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        if sidecars.paths_unreadable(self.sidecar):
            raise kernel.WriteRefusal("paths-unreadable", "This map's paths were written by a newer TED-Edit")
        if index is not None and not 0 <= index < len(self.sidecar.paths):
            raise kernel.WriteRefusal("path-missing", "Select a stored path")
        # Unknown means don't touch: an unreadable record or recipe value.
        held = path.held() or (self.sidecar.paths[index].held() if index is not None else None)
        if held:
            raise kernel.WriteRefusal("path-held", f"{held}; it cannot be applied")
        if index is not None:
            last = self.sidecar.paths[index]
            if last.record is not None and not recipes.record_complete(last.record):
                raise kernel.WriteRefusal("path-held", f"{last.name}'s last apply record is incomplete, so a "
                                          "re-apply could carve twice; it cannot be applied")
        recipe = path.recipe
        curve, arc = recipes.curve_of(path.points)
        if len(curve) < 2:
            raise kernel.WriteRefusal("path-degenerate", "A path needs two distinct points")
        problems = recipe.problems()
        if problems:
            raise kernel.WriteRefusal("path-recipe", problems[0])
        corridor = recipe.kind == "Corridor"
        texture = corridor and recipe.texture
        river = corridor and recipe.passability == "River rule"
        writes_passability = (river or corridor and recipe.passability == "Water in the bed"
                              or not corridor and recipe.impassable)
        wants_track = corridor and recipe.track != "None"
        if texture:
            names, slot = tuple(self.layer_names or ()), recipe.texture_slot
            if self.layers is None:
                raise kernel.WriteRefusal("plane-unavailable", "texture slots are not readable on this map")
            if not (0 <= slot < len(names)) or not names[slot]:
                raise kernel.WriteRefusal("layer-slot-empty", f"Slot {slot} has no texture name")
        if writes_passability and self.passability is None:
            raise kernel.WriteRefusal("plane-unavailable", "passability is not readable on this map")
        record = self.sidecar.paths[index].record if index is not None else None
        if wants_track:
            for command in ("new_track", "set", "set_width"):
                self._path_gate(command)
        if record is not None and record.track is not None:
            self._path_gate("delete")
        if river:
            self._path_gate("apply_river_passability")

        # 1-3. Full-plane copies, the record's own writes undone where nobody
        # edited them since (protected vertices are left alone).
        restored = {name: getattr(self, name).copy() for name in recipes.PLANE_DTYPES
                    if getattr(self, name) is not None}
        shape = restored["heights"].shape
        protected = self.protected
        kept, carry, kept_vertices, stale, box = {}, {}, 0, False, None
        record_index = None
        if record is not None:
            result = recipes.restore(restored, record, protected)
            kept, kept_vertices, stale, box = result.kept, result.kept_vertices, result.stale, result.box
            carry = result.carry
            if not stale:
                record_index = recipes.record_arrays(record)[0]
        # 4. The new footprint over the restored ground. The grade reads the
        # ground the path was first applied over: vertices kept (edited since)
        # or protected still hold the old apply's heights, and sampling those
        # would pull the new grade.
        ground = restored["heights"]
        if "heights" in carry:
            ground = ground.copy()
            index_kept, before_kept, _after = carry["heights"]
            ground.reshape(-1)[index_kept] = before_kept
        world = ground.astype(np.float32) * self.height_scale
        field = recipes.path_field(curve, arc, shape, recipes.reach_of(recipe))
        if field is None:
            raise kernel.WriteRefusal("path-off-map", "The path must lie on the map")
        wr, wc = field.rows, field.cols
        if corridor:
            centre = recipes.centreline(curve, arc, world, recipe)
            planned = recipes.corridor(field, world, recipe, centre, arc)
            window, paint, marks, code = planned.window, planned.texture, planned.water, recipes.WATER
        else:
            planned = recipes.cliff(field, world, recipe)
            window, paint = planned.window, np.zeros(field.inside.shape, dtype=bool)
            marks = planned.face if recipe.impassable else np.zeros(field.inside.shape, dtype=bool)
            code = recipes.IMPASSABLE
        footprint = (window.weight > 0) | paint | marks
        # 5. Protected vertices and each plane's vertices edited since are
        # not written by this apply.
        size = field.inside.shape
        guard = (protected[wr, wc] if protected is not None else np.zeros(size, dtype=bool))
        width = shape[1]

        def edited(name):
            mask = np.zeros(size, dtype=bool)
            flat = kept.get(name)
            if flat is not None and len(flat):
                iy, ix = flat // width - wr.start, flat % width - wc.start
                inside = (iy >= 0) & (iy < size[0]) & (ix >= 0) & (ix < size[1])
                mask[iy[inside], ix[inside]] = True
            return mask

        weight = np.where(guard | edited("heights"), 0.0, window.weight).astype(np.float32)
        paint = paint & ~guard & ~edited("layers")
        marks = marks & ~guard & ~edited("passability")
        # 6-7. The new values written into the restored planes, cut over the
        # union of the record's box and the new window.
        new_heights, clamps = shaping.blend(restored["heights"][wr, wc],
                                            shaping.Window(wr, wc, weight, window.target), self.height_scale)
        rows = _union(box[0] if box else None, wr)
        cols = _union(box[1] if box else None, wc)
        final = {name: plane[rows, cols].copy() for name, plane in restored.items()}
        local = (slice(wr.start - rows.start, wr.stop - rows.start), slice(wc.start - cols.start, wc.stop - cols.start))
        final["heights"][local] = new_heights
        if paint.any():
            final["layers"][local][paint] = recipe.texture_slot
        if marks.any():
            final["passability"][local][marks] = code
        # Every slot the restore or the new paint would write must be
        # unlocked (refused here, before any mutation).
        if "layers" in final:
            from . import fields
            written = final["layers"][final["layers"] != self.layers[rows, cols]]
            for slot in np.flatnonzero(np.bincount(written, minlength=1)) if written.size else ():
                if fields.read_value(self, "terrain.layer_lock", {"slot": int(slot)}):
                    raise kernel.WriteRefusal("layer-locked", f"Layer {int(slot)} is locked")
        # 8. The footprint's flat indices (row-major, so sorted).
        written = (weight > 0) | paint | marks
        iy, ix = np.nonzero(written)
        touched = ((iy + wr.start) * width + (ix + wc.start)).astype(np.intp)
        # Protected vertices this apply leaves alone: in the footprint or the record.
        seen = np.zeros((rows.stop - rows.start, cols.stop - cols.start), dtype=bool)
        seen[local] = footprint
        if record_index is not None and len(record_index):
            seen[record_index // width - rows.start, record_index % width - cols.start] = True
        protected_kept = int(np.count_nonzero(seen & protected[rows, cols])) if protected is not None else 0
        # 9. Every object's height over the current ground, as Ramp measures it.
        current = self.heights.astype(np.float32) * self.height_scale
        objects = tuple(self.objects)
        xy = np.array([o.position[:2] for o in objects], dtype=np.float64).reshape(-1, 2)
        ground = sample_heights(current, xy[:, 0], xy[:, 1]) if len(objects) else ()
        offsets = {o.objectid: o.position[2] - float(z) for o, z in zip(objects, ground)}
        # 10-11. The path's earlier track, and the new one's points.
        old_track, lost = None, False
        if record is not None and record.track is not None:
            old_track = recipes.resolve_track(self.tracks or (), record.track)
            lost = old_track is None
        points = recipes.track_points(curve, arc) if wants_track else None
        return PathPlan(self.revision, self.sidecar, index, replace(path, record=None), rows, cols, restored,
                        final, touched, kept, carry, kept_vertices, protected_kept, clamps, stale, old_track, lost,
                        points, offsets)

    def apply_path(self, plan: PathPlan, *, label: str = APPLY_PATH,
                   before_commit: Callable[[], None] | None = None) -> PathResult:
        """Commit ``plan`` as one undo entry: the earlier track deleted, the
        planes written (through the protection hook), the objects reseated,
        the new track created, the river rule, then the path's record in the
        sidecar. A plan the document moved past is refused."""
        from . import paths as recipes
        if not self.editable or self.kind != "land" or self.heights is None:
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        if self.revision != plan.revision or self.sidecar is not plan.sidecar:
            raise kernel.WriteRefusal("stale-plan", "The map changed since the path was planned; apply again")
        recipe = plan.path.recipe
        rows, cols = plan.rows, plan.cols
        width = self.heights.shape[1]
        before = {name: getattr(self, name)[rows, cols].copy() for name in plan.final}
        tracks, sidecar = self.tracks, self.sidecar
        track, river_cells, reseated, beyond = None, 0, 0, 0
        touched = plan.touched
        try:
            with self._hold_notifications(), self.grouped(label):
                if plan.old_track is not None:
                    self.delete_track(plan.old_track)
                for name in recipes.PLANE_DTYPES:
                    if name in plan.final:
                        self._apply_plane(name, rows, cols, plan.final[name], label=label,
                                          clamps=plan.clamps if name == "heights" else 0)
                if plan.offsets:
                    reseated = self.reseat_objects(plan.offsets, (rows.start, rows.stop, cols.start, cols.stop))
                if plan.track_points is not None:
                    self.new_track(plan.track_points)
                    track = len(self.tracks) - 1
                    # SetTrackWidth adds one delta to every width; new tracks start equal.
                    self.set_track_width(track, 0, recipe.width)
                    if recipe.track == "River track":
                        self.set_track_properties(track, track_type=2)
                if recipe.kind == "Corridor" and recipe.passability == "River rule":
                    cells = self._river_cells(track)
                    if cells:
                        r, c = (np.asarray(v, dtype=np.intp) for v in np.asarray(cells, dtype=np.intp).T)
                        flat = r * width + c
                        held = plan.kept.get("passability")
                        keep = np.isin(flat, held) if held is not None and len(held) else np.zeros(len(flat), bool)
                        rr, cc = r[~keep], c[~keep]
                        river_cells = len(rr)
                        if river_cells:
                            r0, c0 = int(rr.min()), int(cc.min())
                            box = (slice(r0, int(rr.max()) + 1), slice(c0, int(cc.max()) + 1))
                            values = self.passability[box].copy()
                            # River cells beyond the planned box this write changes.
                            outside = ~((rr >= rows.start) & (rr < rows.stop) & (cc >= cols.start) & (cc < cols.stop))
                            beyond = int(np.count_nonzero(outside & (values[rr - r0, cc - c0] != recipes.WATER)))
                            values[rr - r0, cc - c0] = recipes.WATER
                            self._apply_plane("passability", *box, values, label=label)
                        touched = np.union1d(touched, flat).astype(np.intp)
                ref = None
                if track is not None:
                    info = self.tracks[track]
                    ref = recipes.TrackRef(track, recipes.track_fingerprint(info), info.raw_sha256)
                # The record: this apply's footprint, plus the earlier record's
                # entries it left alone (kept or protected), carried unchanged.
                index = touched
                if plan.carry:
                    index = np.union1d(touched, np.concatenate([c[0] for c in plan.carry.values()])).astype(np.intp)
                old = {name: plan.restored[name].reshape(-1)[index].copy() for name in plan.final}
                new = {name: getattr(self, name).reshape(-1)[index].copy() for name in plan.final}
                for name, (at, was, now) in plan.carry.items():
                    if name in old:
                        position = np.searchsorted(index, at)
                        old[name][position], new[name][position] = was, now
                # Every record holds all three planes (a plane the map lacks:
                # equal empty entries), so a missing one always means damage.
                for name, dtype in recipes.PLANE_DTYPES.items():
                    if name not in old:
                        old[name] = new[name] = np.zeros(len(index), dtype=dtype)
                record = recipes.make_record(self.heights.shape, index, old, new, ref)
                items = list(self.sidecar.paths)
                stored = replace(plan.path, record=record, record_source=None)
                if plan.index is None:
                    items.append(stored)
                else:
                    items[plan.index] = stored
                self.set_sidecar(replace(self.sidecar, paths=tuple(items)), label=label)
                if before_commit is not None:
                    before_commit()
                # Distinct vertices changed: over the box, plus river cells beyond it.
                diff = np.zeros(before["heights"].shape, dtype=bool)
                for name, values in before.items():
                    diff |= getattr(self, name)[rows, cols] != values
                changed = int(np.count_nonzero(diff)) + beyond
                if not changed and not reseated and self.tracks == tracks and self.sidecar == sidecar:
                    # The same recipe again (its track deleted and made again
                    # identically): drop the group, so no entry (P7-D5).
                    raise _Unchanged
        except _Unchanged:
            track = plan.old_track
        return PathResult(changed, reseated, track, plan.kept_vertices, plan.protected_kept, plan.clamps,
                          plan.track_lost, plan.stale_record, river_cells)

    def mirror_plan(self, mode, source):
        """The objects Mirror map half (W4) would delete and copy: every
        object off the source side is deleted; every object on it (axis
        included) is copied to each mirrored image that is not the object's
        own place (an object on an axis is its own image there) and lies on
        the grid. The dialog states these counts before it runs (P7-K5)."""
        from . import object_ops, symmetry
        w, h = self.width, self.height
        deleted, copies, sources, off_grid = [], [], 0, 0
        for obj in self.objects if self.kind == "land" else ():
            x, y = float(obj.position[0]), float(obj.position[1])
            if not symmetry.in_source(mode, source, x, y, w, h, closed=True):
                deleted.append(obj.objectid)
                continue
            seen, made = {(x, y)}, False
            for mx, my, k in symmetry.point_images(mode, x, y, w, h):
                if (mx, my) in seen:
                    continue
                seen.add((mx, my))
                if not symmetry.on_grid(mx, my, w, h):
                    off_grid += 1
                    continue
                copies.append((obj, mx, my, k, symmetry.mirror_heading(mode, k, float(obj.rotation[2]))))
                made = True
            sources += made
        # A bulk route never removes a locked or hidden object (P8-D11).
        deleted, kept = object_ops.spare_protected(self, deleted)
        return MirrorPlan(tuple(deleted), tuple(copies), sources, off_grid, kept)

    def mirror_half(self, mode: str, source: str, seam: int, renumber: bool,
                    provider: "TemplateProvider | None", progress: Callable[[str], None] | None = None,
                    *, before_commit: Callable[[], None] | None = None) -> MirrorResult:
        """Mirror map half (Phase 7 W4), one undo entry "Mirror map": every
        per-vertex plane (heights, texture slots, passability) is copied
        from the source side to the target exactly; the seam band, ``seam``
        vertices either side of each axis, is smoothed once with the Smooth
        brush's 3 x 3 mean (heights only). The target's objects are deleted
        and each source object is copied to its mirrored position with its
        heading mirrored, z re-sampled (the ground plus its own offset),
        owner and fields kept; with ``renumber``, Team_NN types are
        renumbered (Decision 11) when the game XML offers every target type.
        Objects left in place are reseated where the seam moved the ground.
        ``progress(text)`` hears each stage. One notification at the end."""
        from . import symmetry
        from .gameplay import team_of
        from .templates import TemplateProvider
        from .terrain import sample_height
        if not self.editable or self.kind != "land":
            raise kernel.WriteRefusal("read-only-map", "Open an editable land map")
        self._require_no_stroke("Finish the stroke first")
        reason = symmetry.check_half(mode, source, self.width, self.height)
        if reason:
            raise kernel.WriteRefusal("mirror-half", reason)
        seam = int(seam)
        if not 0 <= seam <= 16:
            raise kernel.WriteRefusal("mirror-half", "Seam smoothing is 0 to 16 vertices")
        report = progress or (lambda text: None)
        warnings = []
        if not self.mirror_bounds_symmetric(mode):
            warnings.append("The playable bounds are not symmetric about the grid centre")
        plan = self.mirror_plan(mode, source)
        if plan.protected_kept:
            warnings.append(f"{plan.protected_kept} locked or hidden object{'' if plan.protected_kept == 1 else 's'} "
                            "on the target side kept")
        if plan.off_grid:
            warnings.append(f"{plan.off_grid} mirrored {'copy' if plan.off_grid == 1 else 'copies'} "
                            "off the map skipped")
        if (plan.deleted or plan.copies) and not self.objects_editable:
            warnings.append("Objects are not editable on this map: they were left as they are")
            plan = MirrorPlan((), (), 0, plan.off_grid)

        # Team_NN renumbering (Decision 11), decided before anything changes.
        # T is every team on the source side, the axis included (an object
        # on an axis is its own image there but its team still counts).
        provider = provider if provider is not None else TemplateProvider(self)
        deleted_ids = set(plan.deleted)
        source_teams = {team_of(provider.type_name(obj)) for obj in self.objects
                        if obj.objectid not in deleted_ids} - {None}
        teams = {obj.objectid: provider.type_name(obj) for obj, *_ in plan.copies}
        teams = {oid: name for oid, name in teams.items() if team_of(name) is not None}
        targets, kept = {}, ""
        if renumber and teams:
            if getattr(provider, "xml", None) is None:
                kept = "Renumbering Team_NN types needs the game XML; the copies keep their types"
            else:
                choices = {c.name.upper(): c for c in provider.choices()}
                mapping = symmetry.team_renumber(source_teams, symmetry.image_count(mode))
                names = mapping if isinstance(mapping, str) else symmetry.renumbered_types(
                    sorted(set(teams.values())), mapping, lambda n: n.upper() in choices)
                if isinstance(names, str):
                    kept = f"Team_NN types kept: {names}"
                else:
                    targets = {key: choices[name.upper()] for key, name in names.items()}

        old_world = self.heights.astype(np.float32) * self.height_scale
        offsets = {obj.objectid: float(obj.position[2]) - sample_height(old_world, *obj.position[:2])
                   for obj in self.objects}
        sy, sx, target = symmetry.source_vertices(mode, source, self.width, self.height)
        band = symmetry.seam_band(mode, source, self.width, self.height, seam)
        copied = renumbered = 0
        with self._hold_notifications(), self.grouped("Mirror map"):
            report("Mirroring the terrain")
            for name in ("heights", "layers", "passability"):
                plane = getattr(self, name)
                if plane is None:
                    continue
                new, region = plane[sy, sx], target
                if name == "heights" and band.any():
                    new = np.where(band, _mean3(new), new)
                    region = target | band
                if region.any():
                    rows, cols = _bbox(region)
                    self._apply_plane(name, rows, cols, new[rows, cols], label="Mirror map")
            report("Writing the objects")
            world = self.heights.astype(np.float32) * self.height_scale
            deleted = set(plan.deleted)
            operations = []
            for obj in self.objects:
                if obj.objectid in deleted:
                    continue
                z = float(np.float32(sample_height(world, *obj.position[:2]) + offsets[obj.objectid]))
                if abs(z - obj.position[2]) > 1e-5:
                    operations.append(kernel.ObjectOperation("move", obj.objectid, (*obj.position[:2], z)))
            populate = kernel.import_kernel_module("ted_populate")
            ids = iter(populate.allocate_ids([o.objectid for o in self.objects], len(plan.copies)))
            synthesis, templates, failed = [], {}, {}
            for obj, x, y, k, heading in plan.copies:
                z = float(np.float32(sample_height(world, x, y) + offsets[obj.objectid]))
                value = (x, y, z, *obj.rotation[:2], heading)
                choice = targets.get((teams.get(obj.objectid), k))
                try:
                    if choice is not None:
                        # The source's own record with the renumbered type: every
                        # field, hint, pad and behaviour it has, and none it lacks.
                        key = (obj.objectid, choice.name.upper())
                        if key not in templates:
                            templates[key] = self._retyped_template(provider, obj.objectid, choice.name)
                        index, template = templates[key]
                        synthesis.append(kernel.ObjectOperation("duplicate", next(ids), value, index,
                                                                template, True))
                        renumbered += 1
                    else:
                        if obj.objectid not in templates:
                            templates[obj.objectid] = provider.from_map(obj.objectid)
                        index, template = templates[obj.objectid]
                        synthesis.append(kernel.ObjectOperation("duplicate", next(ids), value, index,
                                                                template, True))
                except Exception as exc:
                    # A type the provider cannot template (no name without
                    # the game data, say): this copy is skipped and reported.
                    message = kernel.error_message(exc)
                    failed[message] = failed.get(message, 0) + 1
                    continue
                copied += 1
            for message, count in failed.items():
                warnings.append(f"{count} {'copy' if count == 1 else 'copies'} not made: {message}")
            # Copies first: the kernel allocates their ids over the roster
            # before the deletes, as allocate_ids did; then their fields and
            # the reseat moves. The deletes are a kernel call of their own:
            # its read-back refuses one edit call that deletes a record before
            # one it moves or edits (the record indices shift; the real map).
            operations = synthesis + operations
            if operations:
                self._apply_objects(operations, "Mirror map")
            if plan.deleted:
                self._apply_objects([kernel.ObjectOperation("delete", oid) for oid in plan.deleted],
                                    "Mirror map")
            if before_commit is not None:
                before_commit()
        return MirrorResult(len(plan.deleted), copied, renumbered, kept, tuple(warnings))

    @staticmethod
    def _retyped_template(provider, objectid, name):
        """(index, template) of the map object ``objectid``'s own record
        with its type CRC (c:4B0 mini 01) set to ``name``: a renumbered
        Mirror map half copy keeps every byte of its source but the type,
        so a destination type's defaults, hint or pad never leak in and
        nothing the source lacks appears. The kernel validates it as it
        validates any in-map template."""
        import struct
        index, template = provider.from_map(objectid)
        module = kernel.import_kernel_module("ted_templates")
        crc = kernel.import_kernel_module("crc").eaw_crc32
        name = name.upper()
        ted, record = module.parse_record(template.record_bytes)
        minis = module.record_minis(record) or ()
        types = [m for m in minis if m.mini_id == 1]
        if len(types) != 1:
            raise kernel.WriteRefusal("no-template", "The source record has no single type CRC")
        types[0].payload = struct.pack("<I", crc(name))
        data = ted.to_bytes(use_cache=False)[len(module.wrap_record(b"")):]
        parsed, retyped = module.parse_record(data)
        build = module.E2_PROVEN_EDITOR_BUILD
        module.validate_template(parsed, retyped, name, template.kind, build, build)
        result = module.Template(name, template.kind, data, template.team_entry)
        return module.TemplateIndex(build, {name: result}), result

    def mirror_bounds_symmetric(self, mode):
        """Whether the playable bounds mirror onto themselves under ``mode``
        (within a vertex); True when the map has none to read."""
        from . import symmetry
        try:
            bounds = self.playable_bounds()
        except Exception:
            return True
        return bounds is None or symmetry.bounds_symmetric(bounds, self.width, self.height, mode)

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

    def _apply_plane(self, name, rows, columns, values, *, label, clamps=0):
        run = self._run
        if run is not None and not run.depth:
            # A document-owned operation (Ruling R18), inlined here rather
            # than decorated: brushes call this per stamp, and outside a run
            # the only added work is the one attribute test above.
            return self._owned_call(MapDocument._apply_plane, self, name, rows, columns, values, label=label,
                                    clamps=clamps)
        # The owned copy during a script run (verified on entry), else the live plane.
        plane = getattr(self, name) if run is None else self._plane_source(name)
        if name in protection.PLANES:
            # Protect regions (X1, P8-K2): the one hook every brush, shape,
            # fill, mirror and generator write passes through.
            mask = self.protected
            if mask is not None:
                keep = mask[rows, columns]
                if keep.any():
                    values = np.where(keep, plane[rows, columns], values).astype(plane.dtype)
        changed = plane[rows, columns] != values
        count = int(np.count_nonzero(changed))
        self._write("clamps", self.clamps + clamps)
        if not count:
            return 0
        automatic = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture_objects()
        self.history.capture(name, rows, columns)
        if run is None:
            plane[rows, columns] = values
        else:
            self._write_window(name, rows, columns, values)
        if name == "heights":
            window_heights: np.ndarray = plane[rows, columns].astype(np.float32) * np.float32(self.height_scale)
            old_min, old_max = self.height_reference_range
            self._write("height_reference_range",
                        (min(old_min, float(window_heights.min())), max(old_max, float(window_heights.max()))))
            self._transform_state = (*self._transform_state[:-1], self.height_reference_range)
        self.pending_operations.append(kernel.PlaneOperation(
            name, (rows.start, rows.stop), (columns.start, columns.stop),
            plane[rows, columns].tobytes()))
        if automatic:
            self.end_stroke()
        self._notify(plane_change(name, (rows, columns)))
        return count

    def _stage_current(self, *, recompute_lighting=False):
        """The bytes Save installs for the current state, through the kernel's
        replay and gates. Keeps the replay checkpoint for undo after save. The
        safe preview path coalesces independent terrain samples; other intents
        keep ordered brush windows (e.g. naming a slot before painting it).
        No field/record bytes are reconstructed by TED-Edit."""
        return self._stage_with_base(recompute_lighting=recompute_lighting)[0]

    def _stage_with_base(self, *, recompute_lighting=False):
        """_stage_current's bytes, the bytes it staged from and their planes."""
        replayed, base = self._save_base()
        planes = {name: getattr(self, name) for name in ("heights", "layers", "passability")
                  if base[name] is not None and not np.array_equal(getattr(self, name), base[name])}
        # Published: a save adopts the staged bytes, and the adopted state
        # (and a later lighting copy of a replay base) reads that parse.
        staged = kernel.stage_document(replayed, planes, recompute_lighting=recompute_lighting,
                                       publish=True)
        return staged, replayed, base

    def _saved_state(self, target, staged, replayed, base):
        """What save adopts from ``staged``: (tree, light, objects, decals,
        tracks, zones, layer names), as open_document(target, staged) reads it.

        When the staged bytes are the current preview (a save after object,
        feature or behaviour edits), the preview's cached parse, its planes and
        the document's own roster and features already describe exactly those
        bytes: no parse or roster decode. So they do when the save staged
        brush planes or a bake onto the preview: the kernel's differential
        gates proved that only those terrain samples (and the shadow flag)
        changed, and stage_document published the staged parse. Anything
        else opens the bytes."""
        if (staged is self.preview_bytes or replayed is self.preview_bytes) and self.kind == "land":
            try:
                light = (base if staged is replayed else kernel.terrain_planes(staged))["light"]
                return (kernel.parse_readonly(staged), light, self.objects, self.decals,
                        self.tracks, self.zones, kernel.layer_names(staged))
            except Exception:
                pass        # an unreadable plane or layer table: the open below decides
        opened = kernel.open_document(target, staged)
        # Published like an edit's read-back parse: the next edit stages from
        # these bytes, and the long-lived tree leaves the collector's scans.
        kernel._remember_readonly(staged, opened.tree)
        model = opened.model
        return opened.tree, model.light, model.objects, model.decals, model.tracks, model.zones, model.layer_names

    def compute_shadows(self):
        """Bake the lighting into the preview now, as one undoable, dirtying
        entry (Decision 9). The kernel's lighting gate admits only its own bake,
        so the plane comes from the bytes a Save with recompute_lighting would
        write; nothing is written, and the next Save bakes through the kernel
        again. Returns True when the preview changed."""
        if self.kind == "space":
            raise kernel.WriteRefusal("terrain-unavailable", "Space maps have no editable terrain or lighting")
        if self.kind != "land" or not self.editable or self.light is None:
            raise kernel.WriteRefusal("read-only-map", "Lighting needs an editable land map")
        self._require_no_stroke("Finish the stroke before computing shadows")
        staged = self._stage_current(recompute_lighting=True)
        baked = kernel.open_document(self.path, staged).model.light
        if baked is None or baked.shape != self.light.shape:
            raise kernel.WriteRefusal("lighting-gate", "the baked lighting does not fit the map")
        lit_before, lit_after = self._lit_heights, self.heights.copy()
        rows, columns = self.light.shape
        stroke = self.begin_stroke("Compute Terrain Shadows")
        self.history.capture("light", slice(0, rows), slice(0, columns))
        # The light plane stays an immutable buffer (Ruling R29: no one it
        # is handed to, a script included, can write it): the bake installs
        # a new one rather than writing into a writable copy.
        self.light = self._readonly(baked)
        stroke.lit_heights = (lit_before, lit_after)      # undo and redo move the stale check with the plane
        file_lit_heights = self._file_lit_heights
        if file_lit_heights is None:
            self._file_lit_heights = lit_before           # the file's light stays stale until a baking save
        self._lit_heights = lit_after
        entries = len(self.history._undo)
        self.end_stroke()
        changed = len(self.history._undo) != entries
        if not changed:
            self._file_lit_heights = file_lit_heights     # the file already holds this plane
        self._notify(plane_change("light", None))
        return changed

    def _lighting_restored(self, restored, which):
        """After undo/redo: a bake entry carries the lit heights of each side."""
        if restored and self.history.last_restored is not None:
            entry = self.history.last_restored[0]
            lit = getattr(entry, "lit_heights", None)
            if lit is not None:
                before, after = lit
                self._lit_heights = before if which == "before" else after
                self._file_lit_heights = None if which == "before" else before
        return restored

    @paused
    def save(self, path: str | Path | None = None, *, backup: bool = True, recompute_lighting: bool = False,
             bake_when_clean: bool = False) -> SaveResult:
        # bake_when_clean: agents ask for a bake on an unchanged map; the editor's Save
        # of a clean map stays a no-op whatever its Recompute lighting setting says.
        bake_requested: bool = recompute_lighting and bake_when_clean
        target = self.path if path is None else Path(path)
        if target is None:
            raise SaveRefused("path-required", "choose a path for the untitled map")
        if self.path is None and not self.dirty:
            return self.save_copy(target, backup=backup, recompute_lighting=recompute_lighting)
        counts = self._changes()
        own = self.path is not None and target.resolve() == self.path.resolve()
        if not self.dirty and not bake_requested:
            return SaveResult(target, False, (), {}, self.clamps, False, self.lighting_stale)
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before saving")
        if own and target.exists():
            # Checked before the sidecar-only route too: a sidecar written
            # beside terrain another save installed would pair its records
            # with that terrain.
            try:
                changed = target.read_bytes() != self.original_bytes
            except OSError as exc:
                raise SaveRefused(type(exc).__name__, str(exc)) from exc
            if changed:
                raise SaveRefused("source-changed", "the map on disk changed since it was opened or saved")
        if own and not self.map_dirty and target.exists() and not bake_requested:
            return self._save_sidecar_only(target)
        try:
            # Before anything is staged or written: the preview's deferred
            # whole-file checks, synchronously when the idle verifier has
            # not run them. A failure marks the document unverified.
            _require_verified(self._check)
            staged, replayed, base = self._stage_with_base(recompute_lighting=recompute_lighting)
            if staged is not self.preview_bytes and staged == self.preview_bytes:
                staged = self.preview_bytes        # equal bytes: keep the cached parse's key
            # All reads needed to adopt the saved state precede installation.
            tree, light, objects, decals, tracks, zones, names = self._saved_state(
                target, staged, replayed, base)
            outcome, seen = self._harden_before_install(target, own=own)
            backup_path = kernel.install_document(target, staged, backup=backup)
        except SaveRefused:
            raise
        except Exception as exc:
            raise SaveRefused(getattr(exc, "error_class", type(exc).__name__), str(exc)) from exc
        # Phase 3: the final sidecar, as phase 1 decided.
        written, error, state = self._write_sidecar(target, new_target=not own, outcome=outcome, roster=objects,
                                                    map_bytes=staged)
        if state is not None:
            self._sidecar_baseline.wrote(state)
        elif not own:
            self._sidecar_baseline.moved(seen)  # what phase 1 read or wrote there
        result = SaveResult(target, True, tuple(counts), counts, self.clamps,
                            recompute_lighting, self.lighting_stale and not recompute_lighting,
                            backup_path, len(self.pending_object_ops), len(self.pending_field_ops),
                            written, error)
        # The saved hint-zone leaf opens with these bytes next time; an
        # edit's zone decode skipped the disk cache.
        from .features import persist_zone_decode
        persist_zone_decode(tree)
        self.path, self.original_bytes, self.tree = target, staged, tree
        self.light = self._readonly(light)
        # The next replay starts from these bytes (they hold every operation
        # so far, the bake included); a replay of a state before this save
        # starts from an earlier save or the opened bytes, and a bake here
        # owes that base its light (_object_base_bytes copies it then).
        point = (tuple(self.pending_operations), staged)
        if recompute_lighting:
            if self._root_refusal is None:
                self._root_copies += (staged,)
            self._save_points = (point,)        # the earlier saves hold another light
        else:
            self._save_points = (*self._save_points, point)[-SAVE_POINTS:]
        self._preview_origin, self._replay_checkpoint = point, (staged, (), staged)
        self._settle_root()
        self._object_preview_bytes, self._check = staged, None
        self._own(objects=objects)
        self._saved_objects = self.objects
        self._saved_object_ops = tuple(self.pending_object_ops)
        self._own(decals=decals, tracks=tracks, zones=zones)
        self._saved_features = (self.decals, self.tracks, self.zones)
        self._saved_settings_signature = self._settings_signature
        self.layer_names = names
        self._saved = self._snapshots()
        self._saved_transform_state = self._transform_state
        if recompute_lighting:
            self._lit_heights = self.heights.copy()
            self.recovered_lighting_stale = False
        elif self._file_lit_heights is not None:
            self._lit_heights = self._file_lit_heights   # the in-session bake was not written
        self._file_lit_heights = None
        self.clamps = 0
        self._notify_saved()
        return result

    def _target_sidecar(self, path):
        """(state, parsed JSON or None, Sidecar) of the sidecar file at
        ``path``; the state is ABSENT when there is none. Any OSError
        refuses the save; a file that is not JSON (or not UTF-8) is read by
        nobody and parses to None."""
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return sidecars.ABSENT, None, sidecars.Sidecar()
        except OSError as exc:
            raise SaveRefused("sidecar-read", f"{path.name}: {exc} (the map was not saved)") from exc
        digest = sidecars.state_of(raw)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return digest, None, sidecars.Sidecar()
        return digest, data, sidecars.from_json(data)[0]


    def _harden_before_install(self, target, *, own):
        """Phase 1 of every save that installs a map file (P8-K4, the
        two-phase rule). Returns (outcome, the state of the target's sidecar
        after this phase, as read or written). The outcome phase 3 honours:

        - ``SIDECAR_SKIP``: no path record on either side; the sidecar is
          written only when it changed (or the target is new), as before.
        - ``SIDECAR_WRITE``: a record on either side. The sidecar beside
          ``target`` now holds every record held (the file's own and this
          document's; written here unless it already did), and phase 3
          writes the final sidecar whatever changed.
        - ``SIDECAR_VERBATIM``: the file there is one this build cannot
          represent (a newer format, unreadable top level or paths), beside
          the map's own file, the document has no path record and its
          sidecar would not change it: phase 3 leaves it alone.

        Refuses before anything is installed: an existing sidecar that
        cannot be read (any OSError), a failed hardening write, and a file
        this build cannot represent beside another map, or beside its own
        when the document has a path record or would rewrite it."""
        from . import paths as recipes
        path = sidecars.path_for(target)
        mine = self.sidecar
        # Data bound to the map bytes, of any registered section (path
        # records, group and layer members): held on disk before the install.
        has_records = sidecars.bound(mine)
        digest, data, on_disk = self._target_sidecar(path)
        seen = digest                   # the target's state after this phase
        disk_records = sidecars.bound(on_disk)
        if data is not None and sidecars.unreadable_sections(on_disk):
            if not own:
                raise SaveRefused("sidecar-foreign", f"{path.name} beside {target.name} was written by a newer "
                                  "TED-Edit (or cannot be read); save under another name")
            if has_records:
                raise SaveRefused("sidecar-newer", f"a newer TED-Edit has written this map's data ({path.name}); "
                                  "saving here would overwrite it, so save under another name")
            if not disk_records:
                if self.sidecar_dirty:
                    self._sidecar_baseline.guard(path, digest)
                    return SIDECAR_SKIP, seen     # this document read it: its own copy is written back
                return SIDECAR_VERBATIM, seen
            # Bound data of a readable section beside the unreadable one:
            # guarded and held below like any other (to_json keeps the
            # unreadable section verbatim).
        if own and (has_records or disk_records or self.sidecar_dirty):
            self._sidecar_baseline.guard(path, digest)
        if not has_records and not disk_records:
            return SIDECAR_SKIP, seen         # no record on either side: the file is left alone
        reason = recipes.HOLD_SAVING if own else recipes.HOLD_REPLACED
        disk = sidecars.harden(on_disk, reason)

        def key(item):                  # an item as written, whatever its hold reason
            return json.dumps({k: v for k, v in item.items() if k != "held"} if isinstance(item, dict) else item,
                              sort_keys=True)
        written = {key(item) for item in sidecars.to_json(disk).get("paths", {}).get("items", [])}
        # Only this document's paths that carry a record matter here: a
        # path without one pairs with no terrain (and would duplicate the
        # file's own entry for it).
        recorded = tuple(p for p in mine.paths if p.record is not None or p.raw_record is not None)
        extra_paths = tuple(p for p in sidecars.harden(replace(mine, protect=(), extra=(), paths=recorded),
                                                       recipes.HOLD_SAVING).paths
                            if key(recipes.path_to_json(p)) not in written)
        extra_raw = tuple(item for item in sidecars.harden(mine, recipes.HOLD_SAVING).raw_items
                          if key(json.loads(item[1])) not in written)
        end = len(disk.paths) + len(disk.raw_items) + len(extra_paths)     # after everything else
        hardened = replace(disk, paths=(*disk.paths, *extra_paths),
                           raw_items=(*disk.raw_items, *((end + i, text) for i, (_, text) in enumerate(extra_raw))))
        if data is None or sidecars.to_json(hardened) != data:
            try:
                seen = sidecars.write(path, hardened)
            except OSError as exc:
                raise SaveRefused("sidecar-write", f"{path.name}: {exc} (the map was not saved)") from exc
            if own:
                self._sidecar_baseline.wrote(seen)
        if own:
            self._saved_sidecar = None  # the file no longer holds the saved sidecar
        return SIDECAR_WRITE, seen

    def _write_sidecar(self, target, *, new_target, outcome=SIDECAR_SKIP, roster=None, map_bytes=None):
        """After the map is installed: write the sidecar beside ``target``
        when it changed, or when the target is new and either it holds
        something or the target already has a sidecar (Save As over another
        map: its sidecar must match the map now saved there). An empty
        sidecar is not written where no file exists. ``outcome`` is phase
        1's: SIDECAR_WRITE always writes (a record on either side; the file
        there holds them held), SIDECAR_VERBATIM never does. A sidecar with
        group or layer members is always written, with proofs of ``roster``
        (the objects installed). A failure does
        not raise: the map stays saved, the hardened file stays (every
        record held), and the sidecar dirty. Returns (written, error, the
        state written or None)."""
        path = sidecars.path_for(target)
        if outcome == SIDECAR_VERBATIM:
            return False, None, None
        members = roster is not None and object_layers.has_members(self.sidecar)
        if not (outcome == SIDECAR_WRITE or self.sidecar_dirty or members
                or (new_target and (not self.sidecar.empty or path.exists()))):
            return False, None, None
        if self.sidecar.empty and not path.exists():
            self._saved_sidecar = self.sidecar
            return False, None, None
        try:
            state = sidecars.write(path, self.sidecar if roster is None else sidecars.bind(
                self.sidecar, roster, None if map_bytes is None else hashlib.sha256(map_bytes).hexdigest()))
        except OSError as exc:
            # The file beside the map does not hold this sidecar: the
            # document stays dirty, so a retry rewrites it and the autosave
            # keeps its recovery copy.
            self._saved_sidecar = None
            return False, f"{path.name}: {exc}", None
        self._saved_sidecar = self.sidecar
        return True, None, state

    def _save_sidecar_only(self, target):
        """Save when only the sidecar changed: the map file is not touched
        (P8-D4, P8-K10). Nothing was saved when the write fails."""
        path = sidecars.path_for(target)
        written = False
        current, _, _ = self._target_sidecar(path)
        self._sidecar_baseline.guard(path, current)
        if not (self.sidecar.empty and current == sidecars.ABSENT):
            try:
                state = sidecars.write(path, sidecars.bind(self.sidecar, self.objects,
                                                           hashlib.sha256(self.original_bytes).hexdigest()))
            except OSError as exc:
                self._saved_sidecar = None      # dirty: a retry rewrites it (the file is unchanged)
                raise SaveRefused("sidecar-write", f"{path.name}: {exc}") from exc
            self._sidecar_baseline.wrote(state)
            written = True
        self._saved_sidecar = self.sidecar
        result = SaveResult(target, False, (), {}, self.clamps, False, self.lighting_stale,
                            sidecar_written=written)
        self._notify_saved()
        return result

    def save_copy(self, path: str | Path, *, backup: bool = True, recompute_lighting: bool = False) -> SaveResult:
        """Save As from source bytes, including an unchanged document.

        Dirty documents already stage their original bytes through save(). An
        unchanged copy must also run the gates before installing any bytes.
        """
        if self.dirty or (self.path is not None and Path(path).resolve() == self.path.resolve()):
            return self.save(path, backup=backup, recompute_lighting=recompute_lighting)
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before saving")
        target = Path(path)
        # An unchanged document shows a verified pair: the opened bytes, or
        # the saved ones, which passed the pre-save check (save above).
        try:
            staged = kernel.stage_document(self.original_bytes, {}, recompute_lighting=recompute_lighting)
            opened = kernel.open_document(target, staged)
            outcome, seen = self._harden_before_install(target, own=False)
            backup_path = kernel.install_document(target, staged, backup=backup)
        except SaveRefused:
            raise
        except Exception as exc:
            raise SaveRefused(getattr(exc, "error_class", type(exc).__name__), str(exc)) from exc
        self.path, self.original_bytes, self.tree = target, staged, opened.tree
        self.light = self._readonly(opened.model.light)
        if recompute_lighting:
            # The replay base owes this bake's light (_object_base_bytes);
            # the saves before it hold another light.
            if self._root_refusal is None:
                self._root_copies += (staged,)
            self._save_points, self._replay_checkpoint = (), None
        self._preview_origin = (tuple(self.pending_operations), staged)
        self._object_preview_bytes, self._check = staged, None
        if recompute_lighting:
            self._lit_heights = self.heights.copy()
            self.recovered_lighting_stale = False
        elif self._file_lit_heights is not None:
            self._lit_heights = self._file_lit_heights   # the in-session bake was not written
        self._file_lit_heights = None
        written, error, state = self._write_sidecar(target, new_target=True, outcome=outcome,
                                                    roster=opened.model.objects, map_bytes=staged)
        self._sidecar_baseline.moved(seen if state is None else state)
        result = SaveResult(target, True, (), {}, self.clamps, recompute_lighting,
                            self.lighting_stale, backup_path, sidecar_written=written, sidecar_error=error)
        self.clamps = 0
        self._notify_saved()
        return result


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
        "behaviours_of", "bounds_frame", "carried_of", "carried_values", "copy_objects", "current_environment",
        "environment_count", "export_environment_set", "export_material_set", "feature_capability",
        "field_values", "footprint_state", "ground_offsets", "height_range", "known_footprint", "map_bounds",
        "marker_hint", "mirror_bounds_symmetric", "mirror_plan", "num_players", "object", "object_cells",
        "object_occurrences", "obstacle_cells", "occupied_cells", "owned", "pad_ids", "placement_bounds",
        "placement_positions", "playable_bounds", "playable_corners", "preflight_reseat", "shield_cells",
        "starting_object", "to_model",
        # Read-only properties.
        "can_redo", "can_undo", "dirty", "editable", "lighting_stale", "map_dirty", "objects_editable",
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
