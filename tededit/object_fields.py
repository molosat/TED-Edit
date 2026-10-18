"""Selected-object field metadata and cheap roster-based structural gates."""
from dataclasses import dataclass
from typing import Iterable, Literal, TYPE_CHECKING
from . import kernel
if TYPE_CHECKING:
    from .document import MapDocument

MIXED = object()


@dataclass(frozen=True)
class PreparedTarget:
    document_id: int
    objectids: tuple[int, ...]


@dataclass(frozen=True)
class ObjectField:
    key: str
    kernel: str
    label: str
    kind: Literal["angle3", "percent", "int", "bool", "owner", "bit"]
    bit: int | None
    applicability: Literal["land", "space", "both"]


FIELDS = (
    *(ObjectField(f"angle_{axis}", "object.rotation", f"{axis.upper()} Angle", "angle3", None, "both") for axis in "xyz"),
    ObjectField("vertical_offset", "object.vertical_offset", "Vertical Offset", "int", None, "both"),
    ObjectField("health", "object.health", "Initial Health", "percent", None, "land"),
    ObjectField("enable_level", "object.enable_level", "Enable Level", "int", None, "land"),
    ObjectField("reflection", "object.render_flags", "Reflection", "bit", 0, "land"),
    ObjectField("refraction", "object.render_flags", "Refraction", "bit", 1, "land"),
    ObjectField("owner", "object.owner", "Player Owner", "owner", None, "land"),
    ObjectField("marker_hint", "object.marker_hint", "Marker Hint", "int", None, "both"),
    ObjectField("starting_object", "object.starting_object", "Starting Object", "bool", None, "both"),
    ObjectField("spawns_garrisons", "object.spawns_garrisons", "Spawns Garrisons", "bool", None, "land"),
    ObjectField("ai_usable", "object.ai_usable", "AI Usable", "bool", None, "land"),
)


def field_for(key):
    return next(f for f in FIELDS if f.key == key)


def stored_value(obj, field):
    if field.kernel == "object.rotation": return obj.rotation
    return dict(obj.fields).get(field.kernel)


def display_value(obj, field):
    value = stored_value(obj, field)
    if value is None: return None
    if field.kind == "angle3": return value["xyz".index(field.key[-1])]
    if field.kind == "percent": return value * 100
    if field.kind == "bit": return bool(value & (1 << field.bit))
    if field.kind == "bool": return bool(value)
    return value


def field_operations(field, document, objectids, value=MIXED):
    operations = []
    for oid in objectids:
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


def field_gate(field: ObjectField, document: "MapDocument", objectids: Iterable[int], *,
               hidden_ids=frozenset()) -> tuple[bool, str]:
    """Preflight held roster data; full atomic validation belongs to commit."""
    try:
        registry = kernel.import_kernel_module("ted_fields").REGISTRY
        row = registry.get(field.kernel)
        if row is None: return False, "No verified kernel writer for this field"
        if document is None: return False, "Open a map"
        if row.access not in ("read-write", "read-write-oracle") or not any(p.writable for p in row.paths):
            return False, "Kernel field is read-only"
        if row.applicability not in ("both", document.kind):
            return False, "Not editable on space maps" if document.kind == "space" else "Not editable on land maps"
        edit = kernel.import_kernel_module("ted_edit")
        if field.kernel == "object.rotation" and not edit.OBJECT_WRITES_VERIFIED:
            return False, "Object writes are blocked until verified"
        ids = tuple(objectids)
        if not ids: return False, "Select objects"
        roster = document.object_occurrences()
        for oid in ids:
            def refused(reason):
                return False, f"OBJECTID {oid}: {reason}"
            matches = roster.get(oid, ())
            if len(matches) != 1:
                return refused("Object is missing" if not matches else "Object id is duplicated")
            if oid in hidden_ids: return refused("Hidden objects cannot be edited")
            minis = dict(matches[0].fields).get("object.transform_minis", ())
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
        return True, ""
    except Exception as exc:
        return False, kernel.error_message(exc)
