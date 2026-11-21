"""Selected-object field metadata and cheap roster-based structural gates."""
from dataclasses import dataclass
from functools import partial
from typing import Iterable, Literal, TYPE_CHECKING
import numpy as np

from . import kernel, space_props
from .terrain import CELL_SIZE
if TYPE_CHECKING:
    from .document import MapDocument

MIXED = object()

# Gate reasons of the Phase 6 M3 fields (pass54 §3, §5).
MARKER_HINT_GATE = "Marker hint writes are blocked until verified"
STARTING_OBJECT_GATE = "Starting object writes are blocked until verified"
NOT_A_PAD = "Not a build pad"
PADS_DIFFER = "Build pads offer different objects"
NO_BUILDABLES = "Buildables need the game XML"
NO_LAYER_Z = "Layer_Z_Adjust needs the game XML"
UNKNOWN_LAYER_Z = "This type's Layer_Z_Adjust is unknown (not in the game XML, or empty or unreadable)"


@dataclass(frozen=True)
class PreparedTarget:
    document_id: int
    objectids: tuple[int, ...]


@dataclass(frozen=True)
class ObjectField:
    key: str
    kernel: str
    label: str
    kind: Literal["angle3", "percent", "int", "bool", "owner", "bit", "float", "text", "choice"]
    bit: int | None
    applicability: Literal["land", "space", "both"]


FIELDS = (
    *(ObjectField(f"angle_{axis}", "object.rotation", f"{axis.upper()} Angle", "angle3", None, "both") for axis in "xyz"),
    # z = terrain + Layer_Z_Adjust + offset on land, Layer_Z_Adjust + offset on
    # space (DECOMPILED FUN_14007E4E0 case 3 / FUN_140066bd0, pass54 §3),
    # written through the verified position row.
    ObjectField("vertical_offset", "object.position", "Vertical Offset", "float", None, "both"),
    ObjectField("health", "object.health", "Initial Health", "percent", None, "land"),
    ObjectField("enable_level", "object.enable_level", "Enable Level", "int", None, "land"),
    ObjectField("reflection", "object.render_flags", "Reflection", "bit", 0, "land"),
    ObjectField("refraction", "object.render_flags", "Refraction", "bit", 1, "land"),
    ObjectField("owner", "object.owner", "Player Owner", "owner", None, "land"),
    # The 0x482 leaf (ted_marker_hints) and a pad's 0x476 mini 02
    # (ted_build_pads): behaviour operations, not 0x4B0 property minis.
    ObjectField("marker_hint", "object.marker_hint", "Marker Hint", "text", None, "both"),
    ObjectField("starting_object", "object.starting_object", "Starting Object", "choice", None, "both"),
    ObjectField("spawns_garrisons", "object.spawns_garrisons", "Spawns Garrisons", "bool", None, "land"),
    ObjectField("ai_usable", "object.ai_usable", "AI Usable", "bool", None, "land"),
)

BEHAVIOUR_FIELDS = {"marker_hint": "marker_hint", "starting_object": "starting_object"}   # key -> op kind


def field_for(key):
    return next(f for f in FIELDS if f.key == key)


def ground_height(document, x, y):
    """The bilinear terrain height under (x, y) on a land map, 0 on space."""
    if document.kind != "land" or document.heights is None:
        return 0.
    # sample_height over heights * height_scale, converting only the four
    # cells it blends (the whole map per call cost ~0.5 ms an object).
    heights = document.heights
    h, w = heights.shape
    if type(x) is float and type(y) is float:
        # Python floats inside the grid: the same float32 cell products and
        # float64 blend as below, without NumPy scalar arithmetic (~30 us).
        gx, gy = x / CELL_SIZE, y / CELL_SIZE
        if 0. <= gx <= w - 1 and 0. <= gy <= h - 1:
            ix, iy = int(gx), int(gy)
            jx, jy = min(ix + 1, w - 1), min(iy + 1, h - 1)
            tx, ty = gx - ix, gy - iy
            c = (np.array((heights.item(iy, ix), heights.item(iy, jx), heights.item(jy, ix),
                           heights.item(jy, jx)), np.float32) * document.height_scale).tolist()
            return float((1 - ty) * ((1 - tx) * c[0] + tx * c[1]) + ty * ((1 - tx) * c[2] + tx * c[3]))
    gx, gy = np.clip(x / CELL_SIZE, 0, w - 1), np.clip(y / CELL_SIZE, 0, h - 1)
    ix, iy = int(gx), int(gy)
    jx, jy = min(ix + 1, w - 1), min(iy + 1, h - 1)
    tx, ty = gx - ix, gy - iy
    c = heights[[iy, iy, jy, jy], [ix, jx, ix, jx]].astype(np.float32) * document.height_scale
    return float((1 - ty) * ((1 - tx) * c[0] + tx * c[1]) + ty * ((1 - tx) * c[2] + tx * c[3]))


def _offset_base(document, obj):
    """terrain + Layer_Z_Adjust, what the Vertical Offset sits on (the
    layer depth through its one reader, space_props.layer_depth)."""
    adjust = space_props.layer_depth(document, obj.type_crc)
    return ground_height(document, *obj.position[:2]) + (0. if adjust is None else float(adjust))


def stored_value(obj, field, document=None):
    if field.kernel == "object.rotation": return obj.rotation
    if field.key == "marker_hint": return document.marker_hint(obj.objectid)
    if field.key == "starting_object": return document.starting_object(obj.objectid)
    if field.key == "vertical_offset": return obj.position[2] - _offset_base(document, obj)
    return dict(obj.fields).get(field.kernel)


def display_value(obj, field, document=None):
    value = stored_value(obj, field, document)
    if value is None: return None
    if field.kind == "angle3": return value["xyz".index(field.key[-1])]
    if field.kind == "percent": return value * 100
    if field.kind == "bit": return bool(value & (1 << field.bit))
    if field.kind == "bool": return bool(value)
    return value


def field_operations(field: ObjectField, document: "MapDocument", objectids: Iterable[int], value: object = MIXED) -> list:
    if getattr(document, "original_limits", False) and value is not MIXED:
        from .original_limits import OBJECT_HEALTH_BOUNDS, OBJECT_ENABLE_LEVEL_BOUNDS, clamp, wrap_angle_once
        if field.key.startswith("angle_"):
            value = wrap_angle_once(float(value))
        elif field.key == "health":
            value = clamp(float(value), OBJECT_HEALTH_BOUNDS)
        elif field.key == "enable_level":
            value = int(clamp(int(value), OBJECT_ENABLE_LEVEL_BOUNDS))
    operations = []
    for oid in objectids:
        if field.key in BEHAVIOUR_FIELDS or field.key == "vertical_offset":
            obj = document.object(oid)
            if field.key == "vertical_offset":
                if value is not MIXED and space_props.layer_depth(document, obj.type_crc) is None:
                    # An absolute offset sits on the type's Layer_Z_Adjust: an
                    # unknown one is refused, never taken as 0 (the plan is
                    # built before anything is staged, so nothing changes).
                    raise kernel.WriteRefusal("unknown-layer-z", f"Object {oid}: {UNKNOWN_LAYER_Z}")
                offset = stored_value(obj, field, document) if value is MIXED else float(value)
                z = _offset_base(document, obj) + offset
                operations.append(kernel.ObjectOperation("move", oid, (*obj.position[:2], z)))
                continue
            current = stored_value(obj, field, document)
            if field.key == "marker_hint":
                encoded = ("" if current is None else current) if value is MIXED else str(value)
            else:
                encoded = (0 if current is None else current) if value is MIXED else int(value)
            operations.append(kernel.ObjectOperation(BEHAVIOUR_FIELDS[field.key], oid, (encoded,)))
            continue
        matches = document.object_occurrences().get(oid, ())
        obj = matches[0] if len(matches) == 1 else None
        if obj is None and value is not MIXED:
            document.object(oid)  # commits still require an existing target
        current = stored_value(obj, field) if obj is not None else ((0.,0.,0.) if field.kind == "angle3" else 0)
        encoded = current
        if value is not MIXED:
            if field.kind == "angle3":
                encoded = list(obj.rotation); encoded["xyz".index(field.key[-1])] = float(value); encoded = tuple(encoded)
            elif field.kind == "percent": encoded = float(value) / 100
            elif field.kind == "bit":
                bits = int(current or 0); mask = 1 << field.bit
                encoded = bits | mask if value else bits & ~mask
            elif field.kind in ("bool", "int", "owner"): encoded = int(value)
        if encoded is None: encoded = 0
        operations.append(kernel.ObjectOperation("field", oid, (field.kernel, encoded)))
    return operations


def _resolve(document, ids, hidden_ids):
    """The selection's single, visible roster entries, or the first refusal."""
    roster = document.object_occurrences()
    objects = {}
    for oid in ids:
        matches = roster.get(oid, ())
        if len(matches) != 1:
            return None, f"OBJECTID {oid}: " + ("Object is missing" if not matches else "Object id is duplicated")
        if oid in hidden_ids:
            return None, f"OBJECTID {oid}: Hidden objects cannot be edited"
        objects[oid] = matches[0]
    return objects, ""


def field_choices(field, document, objectids, provider=None):
    """A choice field's (label, value) pairs for the selection, () otherwise.

    Starting Object lists "None" then the owner faction's buildables of the
    pad's type (DECOMPILED FUN_1400a9810, pass54 §5); None when the game XML
    is unavailable, a type is unknown, or the pads' lists differ.
    """
    if field.kind != "choice" or document is None:
        return ()
    catalogue = getattr(provider, "xml", None)
    if catalogue is None:
        return None
    from .templates import buildables_for
    pads = kernel.import_kernel_module("ted_build_pads")
    lists = set()
    for oid in objectids:
        obj = document.object(oid)
        names = buildables_for(catalogue, provider.type_name(obj), obj.owner)
        if names is None:
            return None
        lists.add(names)
    if len(lists) != 1:
        return None
    return (("None", 0), *((name, pads.type_crc(name)) for name in lists.pop()))


def _behaviour_gate(field, document, ids, hidden_ids, provider):
    from . import document as flags
    objects, reason = _resolve(document, ids, hidden_ids)
    if objects is None:
        return False, reason
    if field.key == "marker_hint":
        for oid in ids:
            try:
                document.marker_hint(oid)
            except ValueError as exc:
                return False, f"OBJECTID {oid}: cannot read the Marker Hint: {exc}"
        if not flags.MARKER_HINT_WRITES_VERIFIED:
            return False, MARKER_HINT_GATE
        return True, ""
    for oid in ids:
        try:
            if document.starting_object(oid) is None:
                return False, NOT_A_PAD
        except ValueError as exc:
            return False, f"OBJECTID {oid}: cannot read the Starting Object: {exc}"
    if not flags.STARTING_OBJECT_WRITES_VERIFIED:
        return False, STARTING_OBJECT_GATE
    if getattr(provider, "xml", None) is None:
        return False, NO_BUILDABLES
    if field_choices(field, document, ids, provider) is None:
        return False, PADS_DIFFER
    return True, ""


def _record_minis(obj):
    """The record's (mini id, payload) pairs, as the roster read them."""
    return dict(obj.fields).get("object.transform_minis", ())


def record_inputs(field, row, oid, obj, payloads):
    """Everything of the record that _record_refusal reads for ``field``,
    with ``payloads(mini_id)`` the record's payloads of one mini id in
    record order: the object id (in the reason), the type (its
    Layer_Z_Adjust), the field's own mini payloads and, for the rotation,
    the 0x12 mirror's. Equal inputs give an equal refusal under the same
    document, catalogue and Layer_Z_Adjust reader (the memo's holder
    compares those); a move leaves every other field's inputs alone."""
    return (oid, obj.type_crc, tuple(payloads(row.mini_id)),
            tuple(payloads(0x12)) if field.kernel == "object.rotation" else None)


def _record_refusal(field, row, document, oid, obj):
    """One roster record's refusal for a mini-backed field, None when it
    passes. A function of the record, the field's kernel row and the
    type's Layer_Z_Adjust only (field_gate's ``memo`` keys on that;
    record_inputs names exactly the parts of the record it reads)."""
    def refused(reason):
        return False, f"OBJECTID {oid}: {reason}"
    minis = _record_minis(obj)
    payloads = [payload for mini, payload in minis if mini == row.mini_id]
    if len(payloads) != 1:
        return refused(f"cannot set {field.kernel!r}: structural resolution is "
                       + ("duplicate" if payloads else "absent"))
    payload = payloads[0]
    try:
        if isinstance(row.payload_lengths, int) and len(payload) != row.payload_lengths:
            raise ValueError(f"expected {row.payload_lengths} bytes, got {len(payload)}")
        row.codec.decode(payload)
    except Exception as exc:
        return refused(f"cannot set {field.kernel!r}: stored payload fails codec {row.codec_name!r}: {exc}")
    if field.kernel == "object.rotation":
        mirrors = [payload for mini, payload in minis if mini == 0x12]
        if len(mirrors) != 1:
            return refused(f"cannot set {field.kernel!r}: concomitant mini 0x12 is "
                           + ("duplicated" if mirrors else "absent"))
        try:
            # The vec3 codec enforces exactly 12 bytes and finite floats.
            row.codec.decode(mirrors[0])
        except Exception as exc:
            return refused(f"cannot set {field.kernel!r}: concomitant payload fails "
                           f"codec {row.codec_name!r} for {field.kernel!r}: {exc}")
    if field.key == "vertical_offset" and space_props.layer_depth(document, obj.type_crc) is None:
        return False, NO_LAYER_Z
    return None


def field_gate(field: ObjectField, document: "MapDocument", objectids: Iterable[int], *,
               hidden_ids=frozenset(), provider=None, memo=None) -> tuple[bool, str]:
    """Preflight held roster data; full atomic validation belongs to commit.

    ``memo(field_key, record, compute, inputs)`` may answer a record's check
    from an earlier call (the Properties panel's per-record cache), with
    ``inputs(payloads)`` the record_inputs the check reads; a commit's
    validation passes none."""
    try:
        if document is None: return False, "Open a map"
        ids = tuple(objectids)
        if not ids: return False, "Select objects"
        if field.key in BEHAVIOUR_FIELDS:
            return _behaviour_gate(field, document, ids, hidden_ids, provider)
        registry = kernel.import_kernel_module("ted_fields").REGISTRY
        row = registry.get(field.kernel)
        if row is None: return False, "No verified kernel writer for this field"
        if row.access not in ("read-write", "read-write-oracle") or not any(p.writable for p in row.paths):
            return False, "Kernel field is read-only"
        if row.applicability not in ("both", document.kind):
            return False, "Not editable on space maps" if document.kind == "space" else "Not editable on land maps"
        edit = kernel.import_kernel_module("ted_edit")
        if field.kernel in ("object.rotation", "object.position") and not edit.OBJECT_WRITES_VERIFIED:
            return False, "Object writes are blocked until verified"
        objects, reason = _resolve(document, ids, hidden_ids)
        if objects is None:
            return False, reason
        for oid, obj in objects.items():
            if memo is None:
                refusal = _record_refusal(field, row, document, oid, obj)
            else:
                refusal = memo(field.key, obj, partial(_record_refusal, field, row, document, oid, obj),
                               partial(record_inputs, field, row, oid, obj))
            if refusal is not None:
                if refusal == (False, NO_LAYER_Z) and getattr(provider, "xml", None) is not None:
                    return False, UNKNOWN_LAYER_Z     # the XML is there: the type's own value is unknown
                return refusal
        return True, ""
    except Exception as exc:
        return False, kernel.error_message(exc)
