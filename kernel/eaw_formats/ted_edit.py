"""Typed EDIT planning and canonical byte-script derivation for .ted files.

The public operations resolve against a before-image first. Planning validates
and canonicalizes their owned payload writes without mutation; derivation then
re-parses that same image, mutates only the fresh tree, and emits disjoint spans
in before-image coordinates. Verification proves encoded identity and re-parsed
postconditions; installation uses same-directory temporary files for atomic
replacement.
"""
from __future__ import annotations

import bisect
import functools
import itertools
import math
import os
import struct
import tempfile
import weakref
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from . import ted_fields
from .ted_format import (
    ChunkBody,
    ChunkNode,
    CopyOnWrite as _CopyOnWrite,
    Degradation,
    MiniBody,
    MiniNode,
    RawBody,
    SharedNodeMutated,
    TedFile,
    TedParseError,
    TreeMismatch,
    V1_GRAMMAR,
    decode_chunk,
    encode_chunk,
    _seal_view,
    mini_span,
    body_kind,
    can_reuse,
    is_sealed,
    parse,
    _encode_checkpointed,
    parse_checkpointed,
    restage,
    trees_equal_checkpointed,
)
from .ted_views import MapView, ViewMemos, _resolve_single


# Flipped 2026-09-01 after the attended editor-oracle:
# kernel round-trips, fresh-process editor load+resave (0 degradations against
# a 0-degradation baseline control, values preserved), delete's 0x2 coupling
# verified dangling-free on the editor's canonical resave, and owner-attested
# editor-rendered before/after captures of each op class. The rotate oracle
# additionally surfaced and gated the 0x12 rotation display-mirror dual-write.
OBJECT_WRITES_VERIFIED = True
OBJECT_DELETE_VERIFIED = True

# TED-Edit pass12 section 2 + the recorded test results "Terrain decal codec":
# new_decal/write_decals reproduced both placements, whole-file byte-identical.
DECAL_ADD_VERIFIED = True
# TED-Edit pass14 section 5: drag changes only mini 03; authored before/after
# vectors replay through SetDecal in test_ted_edit_families.py.
DECAL_POSITION_WRITES_VERIFIED = True
# TED-Edit pass13 section 2: deleting the fresh record restores the loaded
# two-record chunk byte-identically; pass14 sections 3/4 corroborate removal.
DECAL_DELETE_VERIFIED = True
# Family wave 2026-10-11 facts.json: kernel-written angle/scale/intensity/
# render-mode/picker edits on editor-saved Naboo survived the editor save;
# decal and track chunks were byte-identical. Shipped Naboo with those decal
# edits and the six track ops listed and played in game (TEDEDIT J TRK DEC).
DECAL_WRITES_VERIFIED = True
# Same wave: SetTrackProperty, SetTrackWidth, SetPointWidth, MovePoint,
# AddPoint and DeletePoint passed editor round trip and in-game load.
# Keep the original import name, now scoped to these six operations.
TRACK_WRITES_VERIFIED = True
# Track membership wave 2026-10-11: a kernel AddTrack (cloned record, points
# shifted) plus DeleteTrack survived a Petroglyph editor load+save with only the
# baseline noise sites changed (the editor reverses track order on every load;
# records stay byte-identical), and shipped Naboo with the same edits listed
# and played in game (TEDEDIT L TRACKS).
TRACK_MEMBERSHIP_WRITES_VERIFIED = True
# Track texture wave 2026-10-11: SetTrackTexture equals the editor's own texture
# change byte for byte, and a textured new track rendered in game (TEDEDIT NEW TRACK).
TRACK_TEXTURE_WRITES_VERIFIED = True
# TED-Edit pass22 section 6b: two adds and two value writes replayed all
# four editor saves byte-identically. Applies only to AddHint/SetHintValue.
HINT_ZONE_WRITES_VERIFIED = True
# Family wave 2026-10-11 facts.json: editor-saved Naboo zone name, token
# replacement/removal and every hint value survived the editor save modulo
# hint order, now matched by editor_hint_order. Editor-saved Ryloth with zone
# edits listed and played in game (TEDEDIT K ZONES), with AI running 60+ s.
HINT_ZONE_NAME_WRITES_VERIFIED = True
HINT_ZONE_REMOVE_VERIFIED = True
HINT_ZONE_TOKEN_WRITES_VERIFIED = True
# evidence/legacy_zones/facts.json:
# kernel-written hints and zone names on shipped _MP_LAND_NABOO survived a
# Petroglyph editor round trip (ids converted to 8 bytes; every name, hint,
# cell and the full connection graph preserved). The edited map listed and
# played in game. This gate supplements each zone operation's own flag.
HINT_ZONE_LEGACY_IDS_VERIFIED = True
# Zone membership wave 2026-10-11 (behaviour from TED-Edit pass 29): two kernel
# AddZones, a hint on one and a DeleteZone of a 6-connection zone survived a
# Petroglyph editor round trip with only baseline noise (zones semantically
# identical, no dangling connection), and shipped Naboo (4-byte ids) with the
# same edits listed and played in game (TEDEDIT N ZONES).
ZONE_MEMBERSHIP_WRITES_VERIFIED = True
# Zone geometry wave 2026-10-11 (behaviour from TED-Edit pass 30): kernel-written
# EraseZoneCells/PaintZoneCells (60 cells re-zoned), SetZoneCentre, Connect and
# DisconnectZones survived a Petroglyph editor round trip with only baseline
# noise (all zones semantically identical), and shipped Naboo with the same
# edits listed and played in game (TEDEDIT O GEOMETRY).
ZONE_CELL_WRITES_VERIFIED = True
# Zone geometry wave 2026-10-11 (behaviour from TED-Edit pass 30): kernel-written
# EraseZoneCells/PaintZoneCells (60 cells re-zoned), SetZoneCentre, Connect and
# DisconnectZones survived a Petroglyph editor round trip with only baseline
# noise (all zones semantically identical), and shipped Naboo with the same
# edits listed and played in game (TEDEDIT O GEOMETRY).
ZONE_CONNECTION_WRITES_VERIFIED = True
# Zone geometry wave 2026-10-11 (behaviour from TED-Edit pass 30): kernel-written
# EraseZoneCells/PaintZoneCells (60 cells re-zoned), SetZoneCentre, Connect and
# DisconnectZones survived a Petroglyph editor round trip with only baseline
# noise (all zones semantically identical), and shipped Naboo with the same
# edits listed and played in game (TEDEDIT O GEOMETRY).
ZONE_CENTRE_WRITES_VERIFIED = True
# The recorded serializer stores mini 0x06 as RGBA f32 (pass29 in
# the recorded test results). Independent splice tests verify this write;
# no new editor or in-game survival claim is implied.
ZONE_COLOUR_WRITES_VERIFIED = True
# Zone regeneration wave 2026-10-11: the editor's Reset AI Hint Zones (dialog
# 148, control 1116) on an editor-saved Naboo (156 zones, 846 connections)
# empties every zone's connection list and changes nothing else; the kernel's
# ResetZoneConnections on the same input is byte-identical to that save, and
# shipped Naboo reset by the kernel listed and played in game (TEDEDIT P RESET).
ZONE_RESET_WRITES_VERIFIED = True
# Auto Connect wave 2026-10-11: AutoConnectZones is byte-identical to the
# editor's Auto Connect (dialog 148, control 1015) saves of editor-saved Naboo,
# Endor and Mandalore; shipped Naboo reset then auto-connected by the kernel
# regenerates all 496 shipped connections and played in game
# (TEDEDIT R AUTOCONNECT). Empty windows and code-0 cells stay refused.
ZONE_AUTO_CONNECT_WRITES_VERIFIED = True
# 2026-10-13: POLUS/SHOLA/HOTH complete 0x10B payloads match the captured
# editor default (Preserve checked) byte for byte. Fresh regeneration
# (Preserve unchecked) matches POLUS in every field once the editor's
# heap-pointer zone IDs are mapped to list indices; only IDs and the
# connection order they hash into differ.
# Corrected virtual-call evidence and crash fixture limits are documented in
# the design notes; the API retains preserve=False as requested.
ZONE_GENERATE_WRITES_VERIFIED = True

# Whole-family operations have no scalar field codec. Keep their capability
# declaration beside the public operation and its independently tested gate.
OPERATION_CAPABILITIES = {
    "GenerateZones": {
        "family": "zones", "path": (("c", 1), ("c", 0x10B)),
        "verification_flag": "ZONE_GENERATE_WRITES_VERIFIED",
        "map_kinds": ("land",), "preserve": False, "strict": False,
    },
}


class TedEditError(Exception):
    """Base class for stable, machine-readable EDIT refusals."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.reason = type(self).__name__
        self.message = message


class FieldAbsent(TedEditError):
    pass


class ZONE_GENERATE_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class FieldReadOnly(TedEditError):
    pass


class FieldBlocked(TedEditError):
    pass


class ObjectWriteBlocked(TedEditError):
    pass


class FieldInapplicable(TedEditError):
    pass


class CodecMismatch(TedEditError):
    pass


class ConstraintViolation(TedEditError):
    pass


class ConflictingOps(TedEditError):
    pass


class ScriptConflict(TedEditError):
    pass


class UnexpectedBytes(TedEditError):
    pass


class PostconditionFailed(TedEditError):
    pass


class AmbiguousPlacement(TedEditError):
    pass


class DuplicateTarget(TedEditError):
    pass


class ObjectCouplingAmbiguous(TedEditError):
    pass


class ObjectCouplingUndecodable(TedEditError):
    pass


class ObjectResolutionError(TedEditError):
    pass


class FamilyResolutionError(TedEditError):
    pass


# Like ObjectWriteBlocked, but reason names the exact evidence flag.
class DECAL_ADD_VERIFIEDBlocked(TedEditError):
    pass


class DECAL_POSITION_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class DECAL_DELETE_VERIFIEDBlocked(TedEditError):
    pass


class DECAL_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class TRACK_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class TRACK_MEMBERSHIP_WRITES_VERIFIEDBlocked(TRACK_WRITES_VERIFIEDBlocked):
    pass


class TRACK_TEXTURE_WRITES_VERIFIEDBlocked(TRACK_WRITES_VERIFIEDBlocked):
    pass


class HINT_ZONE_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class HINT_ZONE_NAME_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class HINT_ZONE_REMOVE_VERIFIEDBlocked(TedEditError):
    pass


class HINT_ZONE_TOKEN_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked(TedEditError):
    pass


class ZONE_MEMBERSHIP_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class ZONE_CELL_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class ZONE_CONNECTION_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class ZONE_CENTRE_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class ZONE_COLOUR_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class ZONE_RESET_WRITES_VERIFIEDBlocked(TedEditError):
    pass


class ZONE_AUTO_CONNECT_WRITES_VERIFIEDBlocked(TedEditError):
    pass


TeamTablePresent = ObjectCouplingUndecodable  # back-compat alias


class BackupFailed(TedEditError):
    pass


class InstallFailed(TedEditError):
    pass


class WriterBounds(TedEditError):
    pass


class DegradedRegion(TedEditError):
    pass


def _resolve_object_edit(fn, *args, **kwargs):
    """Convert object-reader errors to the stable edit-engine contract."""
    from . import ted_objects
    try:
        return fn(*args, **kwargs)
    except ted_objects.ObjectListUnreadable as exc:
        raise TedParseError(str(exc), 0, ()) from exc
    except ted_objects.ObjectError as exc:
        raise ObjectResolutionError(str(exc)) from exc


@dataclass(frozen=True)
class SetField:
    field_name: str
    target: object
    value: object
    texture_catalog: frozenset[str] | None = field(default=None, kw_only=True, repr=False)


@dataclass(frozen=True)
class DeleteObject:
    objectid: int


@dataclass(frozen=True)
class MoveObject:
    objectid: int
    to: tuple | None = None
    by: tuple | None = None


@dataclass(frozen=True)
class RotateObject:
    objectid: int
    to: tuple | None = None
    by: tuple | None = None


# Public operation types are available from the same module as object edits.
from .ted_family_edit import (  # noqa: E402
    AddDecal, SetDecal, DeleteDecal, SetTrackProperty, SetTrackTexture, SetTrackWidth,
    SetPointWidth, MovePoint, AddPoint, DeletePoint, AddTrack, DeleteTrack,
    AddZone, DeleteZone, SetZoneName, SetZoneColour, AddHint, RemoveHint, SetHintValue, SetHintToken,
    PaintZoneCells, EraseZoneCells, ConnectZones, DisconnectZones, SetZoneCentre,
    ResetZoneConnections, AutoConnectZones,
    FAMILY_OPS, FamilyBatch, plan_families, verify_batch,
)


@dataclass(frozen=True)
class GenerateZones:
    """Rebuild AI zones using editor control 1115; report crash guards."""

    preserve: bool = False
    strict: bool = False


OPERATION_REGISTRY = {"GenerateZones": GenerateZones}


_OBJECT_XFORM = {
    "MoveObject": ("object.position", 0x04),
    "RotateObject": ("object.rotation", 0x05),
}


@dataclass(frozen=True)
class OpResult:
    """Small, JSON-friendly result row for one requested operation."""

    field_name: str | None
    status: Literal["applied", "applied(already-satisfied)"]
    target: object | None = None
    objectid: int | None = None
    guards: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedWrite:
    placement: object
    occurrence: dict


@dataclass(frozen=True)
class Replace:
    """Replace one half-open before-image span with ``new_bytes``."""

    start: int
    end: int
    new_bytes: bytes


@dataclass(frozen=True)
class Delete:
    """Delete one half-open before-image span."""

    start: int
    end: int


@dataclass(frozen=True)
class PlannedWrite:
    """One payload owned by an operation, primary or concomitant."""

    resolved: ResolvedWrite
    new_payload: bytes


@dataclass(frozen=True)
class PlannedOp:
    """A validated op plus its primary resolution and all payload writes."""

    op: SetField | DeleteObject | FamilyBatch
    resolved: ResolvedWrite
    writes: tuple[PlannedWrite, ...]
    guards: tuple[str, ...] = ()


def _plan_generate_zones(ted, op: GenerateZones, kind: str):
    from .ted_family_edit import _node, PATHS
    from .ted_zone_generate import generate_zones
    if type(op.preserve) is not bool or type(op.strict) is not bool:
        raise ConstraintViolation("GenerateZones preserve and strict must be bool")
    if kind.casefold() != "land":
        raise FieldInapplicable("GenerateZones requires a land map")
    if not ZONE_GENERATE_WRITES_VERIFIED:
        raise ZONE_GENERATE_WRITES_VERIFIEDBlocked(
            "GenerateZones requires ZONE_GENERATE_WRITES_VERIFIED=True")
    node = _node(ted, "zones")
    generated, guards = generate_zones(ted, preserve=op.preserve, strict=op.strict)
    payload = generated.to_bytes()
    occurrence = {
        "path": tuple((element, 0) for element in PATHS["zones"]),
        "payload": node.body.payload, "family": "zones", "raw_leaf": True,
        "size_flag": node.raw_size_word & 0x80000000,
    }
    resolved = ResolvedWrite(None, occurrence)
    batch = FamilyBatch("zones", (op,), tuple(c.to_bytes() for c in generated.chunks),
                        (), tuple(z.zone_id for z in generated.zones))
    return PlannedOp(batch, resolved, (PlannedWrite(resolved, payload),), tuple(guards))


def resolve_write(
        view: MapView, op: SetField | DeleteObject, kind: str) -> ResolvedWrite:
    """Resolve and validate an existing writable occurrence without mutation."""
    if isinstance(op, DeleteObject):
        idx = _resolve_object_edit(view.resolve_objectid, op.objectid)
        if not OBJECT_DELETE_VERIFIED:
            raise ObjectWriteBlocked(
                f"cannot delete OBJECTID {op.objectid}: object deletes are blocked "
                f"until the attended DELETE editor-oracle")
        rec_path = (
            (("c", 0x01), 0),
            (("c", 0x102), 0),
            (("c", 0x01), 0),
            (("c", 0x44C), idx),
        )
        return ResolvedWrite(
            placement=None,
            occurrence={
                "path": rec_path,
                "payload": b"",
                "objectid": op.objectid,
            },
        )
    row = ted_fields.REGISTRY[op.field_name]
    resolved = _resolve_object_edit(_resolve_single, view, row, op.target)
    tag = resolved[0]

    refusal = {
        "unknown-blocked": FieldBlocked,
        "degraded": DegradedRegion,
        "duplicate": DuplicateTarget,
        "absent": FieldAbsent,
        "multiple": AmbiguousPlacement,
    }.get(tag)
    if refusal is not None:
        raise refusal(
            f"cannot set {op.field_name!r}: structural resolution is {tag}")

    placement, occurrence = resolved[1], resolved[2]
    if not placement.writable:
        raise FieldReadOnly(
            f"cannot set {op.field_name!r}: resolved placement is read-only")
    if row.access == "read-write-oracle":
        if not OBJECT_WRITES_VERIFIED:
            raise ObjectWriteBlocked(
                f"cannot set {op.field_name!r}: object writes are blocked until the "
                f"editor-oracle verifies this op class")
    elif row.access != "read-write":
        raise FieldReadOnly(
            f"cannot set {op.field_name!r}: field access is {row.access!r}")
    if (row.applicability != "both"
            and (kind == "Unknown" or kind != row.applicability)):
        raise FieldInapplicable(
            f"cannot set {op.field_name!r} for map kind {kind!r}; "
            f"select the matching map type with --kind")

    window = placement.blob_window
    if window is not None:
        # Blob-window placement (p-series scrolling banks; per-placement
        # since the t-series space camera): resolve to a guarded
        # raw-offset occurrence; the raw-offset apply machinery
        # (fog concomitant, 2026-09-01) carries it from here.
        payload = bytes(occurrence["node"].body.payload)
        off = window["byte_offset"]
        length = window["byte_length"]
        if (window["blob_length"] is not None
                and len(payload) != window["blob_length"]):
            raise CodecMismatch(
                f"cannot set {op.field_name!r}: blob length {len(payload)} "
                f"!= declared {window['blob_length']}")
        if off + length > len(payload):
            raise CodecMismatch(
                f"cannot set {op.field_name!r}: blob is shorter than the "
                f"declared offset window")
        guard = window["guard_prefix"]
        if guard is not None and payload[off - len(guard):off] != guard:
            raise CodecMismatch(
                f"cannot set {op.field_name!r}: blob layout mismatch "
                f"(guard {guard.hex()} != "
                f"{payload[off - len(guard):off].hex()})")
        cell = payload[off:off + length]
        try:
            if not row.codec.is_unset(cell):
                row.codec.decode(cell)
        except ted_fields.CodecInvalid as exc:
            raise CodecMismatch(
                f"cannot set {op.field_name!r}: stored blob cell fails "
                f"codec {row.codec_name!r}: {exc}") from exc
        return ResolvedWrite(placement, {
            "path": occurrence["path"],
            "raw_offset": off,
            "raw_length": length,
            "payload": cell,
        })

    payload = occurrence["payload"]
    try:
        if not row.codec.is_unset(payload):
            row.codec.decode(payload)
    except ted_fields.CodecInvalid as exc:
        raise CodecMismatch(
            f"cannot set {op.field_name!r}: stored payload fails "
            f"codec {row.codec_name!r}: {exc}") from exc

    return ResolvedWrite(placement, occurrence)


def _chunks_of_type(nodes, ident, by_type):
    """Children of ``nodes`` with type ``ident``, in order.

    ``by_type`` memoizes the grouping per sibling list for a tree that is
    only read, so locating N records under one list scans it once.
    """
    if by_type is None:
        return [candidate for candidate in nodes if candidate.type_id == ident]
    entry = by_type.get(id(nodes))
    if entry is None or entry[0] is not nodes:
        groups = {}
        for candidate in nodes:
            groups.setdefault(candidate.type_id, []).append(candidate)
        entry = by_type[id(nodes)] = (nodes, groups)
    return entry[1].get(ident, [])


def _locate_occurrence(ted, occurrence_path, by_type=None):
    """Locate one occurrence-bearing path and its chunk ancestors.

    Returns ``(node, ancestors, owning_list)``. ``ancestors`` excludes a
    chunk target itself (for deletion) and includes the owning chunk for a
    mini target. ``owning_list`` is the mutable list containing ``node``.
    Pass one ``by_type`` dict across calls only while the tree is unchanged.
    """
    nodes = ted.roots
    ancestors = []
    node = None
    owning_list = nodes
    for index, ((kind, ident), occurrence) in enumerate(occurrence_path):
        if kind == "c":
            matches = _chunks_of_type(nodes, ident, by_type)
            if occurrence < 0 or occurrence >= len(matches):
                raise ScriptConflict(
                    f"resolved chunk occurrence no longer exists: "
                    f"{occurrence_path!r}")
            node = matches[occurrence]
            owning_list = nodes
            if index == len(occurrence_path) - 1:
                return node, tuple(ancestors), owning_list
            ancestors.append(node)
            next_kind = occurrence_path[index + 1][0][0]
            if next_kind == "m" and isinstance(node.body, MiniBody):
                continue
            if not isinstance(node.body, ChunkBody):
                raise ScriptConflict(
                    f"resolved path does not descend through chunks: "
                    f"{occurrence_path!r}")
            nodes = node.body.children
            continue

        if kind != "m" or index != len(occurrence_path) - 1:
            raise ScriptConflict(
                f"invalid resolved occurrence path: {occurrence_path!r}")
        if node is None or not isinstance(node.body, MiniBody):
            raise ScriptConflict(
                f"resolved mini has no mini-list owner: {occurrence_path!r}")
        matches = [candidate for candidate in node.body.minis
                   if candidate.mini_id == ident]
        if occurrence < 0 or occurrence >= len(matches):
            raise ScriptConflict(
                f"resolved mini occurrence no longer exists: "
                f"{occurrence_path!r}")
        return matches[occurrence], tuple(ancestors), node.body.minis

    raise ScriptConflict(f"empty resolved occurrence path: {occurrence_path!r}")


def _encoded_payload(row, value) -> bytes:
    if (row.codec_name == "u8" and "values" in row.constraints
            and value not in tuple(row.constraints["values"])):
        raise ConstraintViolation(
            f"cannot set {row.name!r}: value {value!r} outside constrained "
            f"set {tuple(row.constraints['values'])!r}")
    # u32_enum rows also carry "values" (the int->name table), but their
    # enforcement is codec-owned: _U32Enum.encode accepts the string NAME
    # and rejects out-of-table names itself.
    try:
        payload = row.codec.encode(value)
    except ted_fields.CodecInvalid as exc:
        raise ConstraintViolation(
            f"cannot encode {row.name!r} value: {exc}") from exc
    if len(payload) > 255:
        raise WriterBounds(
            f"cannot encode {row.name!r}: mini payload exceeds 255 bytes")
    return payload


# Distinct from None, which is a valid unset companion value.
_SKIP_COMPANION = object()


def _apply_value_transform(spec, value, texture_catalog=None):
    """Transform a companion value, or return _SKIP_COMPANION to preserve it.

    Without a catalog, bump_companion uses the pre-catalog approximation:
    append _b and refuse an unset primary. With a catalog, choose the first
    declared suffix present for the lowercase stem; no match preserves the bump.
    None as a declaration mirrors the primary value.
    """
    if spec is None:
        return value
    if isinstance(spec, (tuple, list)) and spec:
        if spec[0] == "bump_companion":
            if texture_catalog is not None:
                if value is None:
                    return _SKIP_COMPANION
                stem = str(value).lower()
                return next((stem + suffix for suffix in spec[1]
                             if stem + suffix in texture_catalog), _SKIP_COMPANION)
            spec = ("append_suffix", spec[1][0])
        if spec[0] == "append_suffix":
            if value is None:
                raise ConstraintViolation(
                    "cannot derive a suffixed companion from an unset value")
            return str(value) + spec[1]
    raise FieldReadOnly(f"unknown concomitant value_transform: {spec!r}")


def _raw_offset_concomitant_write(view, row, op, primary, declaration):
    """Plan a fixed-length write at a byte offset inside a RawBody chunk.

    Used for editor-maintained mirrors that live inside an opaque blob
    rather than a mini (the c:100/c:2 fog record). The write is always
    length-preserving, so it never cascades ancestor sizes. An optional
    ``guard_prefix`` pins the bytes immediately before the offset (the
    blob's TLV tag+length cell) so a layout-drifted blob refuses cleanly.
    """
    try:
        path = tuple(declaration["path"])
        byte_offset = declaration["byte_offset"]
        byte_length = declaration["byte_length"]
    except (KeyError, TypeError) as exc:
        raise FieldReadOnly(
            f"cannot set {row.name!r}: malformed raw-offset concomitant "
            f"declaration") from exc
    placement = replace(primary.placement, path=path)
    if view._placement_is_degraded(placement):
        raise DegradedRegion(
            f"cannot set {row.name!r}: concomitant lies in a degraded region")
    occurrences = view._chunk_occurrences(placement)
    if not occurrences:
        raise FieldAbsent(
            f"cannot set {row.name!r}: concomitant blob chunk is absent")
    if len(occurrences) > 1:
        raise DuplicateTarget(
            f"cannot set {row.name!r}: concomitant blob chunk is duplicated")
    node = occurrences[0]["node"]
    payload = node.body.payload
    if byte_offset + byte_length > len(payload):
        raise CodecMismatch(
            f"cannot set {row.name!r}: concomitant blob is shorter than the "
            f"declared offset window")
    guard = declaration.get("guard_prefix")
    if guard is not None:
        expected = bytes(guard)
        actual = payload[byte_offset - len(expected):byte_offset]
        if actual != expected:
            raise CodecMismatch(
                f"cannot set {row.name!r}: concomitant blob layout mismatch "
                f"(guard {expected.hex()} != {actual.hex()})")
    current = payload[byte_offset:byte_offset + byte_length]
    try:
        if not row.codec.is_unset(current):
            row.codec.decode(current)
    except ted_fields.CodecInvalid as exc:
        raise CodecMismatch(
            f"cannot set {row.name!r}: concomitant blob bytes fail codec "
            f"{row.codec_name!r}: {exc}") from exc
    new_payload = _encoded_payload(row, op.value)
    if len(new_payload) != byte_length:
        raise CodecMismatch(
            f"cannot set {row.name!r}: encoded value length "
            f"{len(new_payload)} != declared window {byte_length}")
    return PlannedWrite(
        ResolvedWrite(placement, {
            "path": occurrences[0]["path"],
            "raw_offset": byte_offset,
            "raw_length": byte_length,
            "payload": current,
        }),
        new_payload,
    )


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _wind_vector_payload(values, current: bytes) -> bytes:
    """tprops c:101/c:0/m:0x10 = speed2*(cos,sin)(radians(heading)), z=0.

    Every arithmetic step rounds to f32, matching the live editor's saves
    bit-exactly (i-series drives at heading 90deg/45deg; vanilla-era maps
    carry <=3 ULP trig noise from the original toolchain). Heading is the
    raw mini value in DEGREES; z is 0.0 in 188/188 corpus vectors and is
    rewritten to 0.0.
    """
    if len(current) != 12:
        raise CodecMismatch(
            f"tprops wind-vector payload is {len(current)} bytes, expected "
            f"a 12-byte vec3")
    heading_deg, speed2 = (float(v) for v in values)
    rad = _f32(_f32(heading_deg) * _f32(math.pi / 180.0))
    x = _f32(_f32(speed2) * _f32(math.cos(rad)))
    y = _f32(_f32(speed2) * _f32(math.sin(rad)))
    return struct.pack("<fff", x, y, 0.0)


def _weather_mask_payload(values, current: bytes) -> bytes:
    """map-props c:0/m:0x04 = 1 << weather enum index.

    The j-series combo cycle (2026-08-31) settled the encoding: every
    weather change writes env m:0x13 = index AND rewrites m:0x04 to the
    single bit 1 << index (Clear 1, Rain 2, Snow 4, Sandstorm 8, Ash 16),
    refuting the older +1-index theory. The mini is a genuine
    supported-weather bitmask in vanilla data (63/381 maps carry multi-bit
    masks) — the editor, and therefore this writer, rewrites it to the
    current weather's bit alone.
    """
    if len(current) != 4:
        raise CodecMismatch(
            f"weather-mask payload is {len(current)} bytes, expected a u32")
    (weather,) = values
    for index, name in ted_fields._WEATHER_TABLE.items():
        if name == weather:
            return struct.pack("<I", 1 << index)
    raise CodecMismatch(f"unknown weather name {weather!r}")


# Derivation functions for "derived" concomitants: (source values, current
# payload) -> new payload. Sources arrive in the declaration's order.
_DERIVATIONS = {
    "wind-vector": _wind_vector_payload,
    "weather-mask": _weather_mask_payload,
}


def _derived_concomitant_write(view, row, op, primary, declaration):
    """Plan a cross-field derived mini write (e.g. the tprops wind vector).

    Unlike a decoded mirror, the concomitant payload is COMPUTED from
    several source fields: the op's own new value plus the current map
    values of its co-sources. The mini lives outside the primary's target
    scope (terrain props, not the env record), so resolution ignores the
    op target.
    """
    try:
        path = tuple(declaration["path"])
        mini_id = declaration["mini_id"]
        derive = declaration["derive"]
        sources = tuple(declaration["sources"])
    except (KeyError, TypeError) as exc:
        raise FieldReadOnly(
            f"cannot set {row.name!r}: malformed derived concomitant "
            f"declaration") from exc
    try:
        compute = _DERIVATIONS[derive]
    except KeyError as exc:
        raise FieldReadOnly(
            f"cannot set {row.name!r}: unknown derivation {derive!r}") from exc

    values = []
    for source in sources:
        if source == row.name:
            values.append(op.value)
            continue
        read = view.get(source, target=op.target)
        if read.state != "value":
            raise FieldAbsent(
                f"cannot set {row.name!r}: derivation source {source!r} "
                f"is {read.state}")
        values.append(read.value)

    placement = replace(primary.placement, path=path)
    if view._placement_is_degraded(placement):
        raise DegradedRegion(
            f"cannot set {row.name!r}: concomitant lies in a degraded region")
    occurrences = view._placement_occurrences(placement, mini_id, None)
    if not occurrences:
        raise FieldAbsent(
            f"cannot set {row.name!r}: concomitant mini {mini_id:#x} is absent")
    if len(occurrences) > 1:
        raise DuplicateTarget(
            f"cannot set {row.name!r}: concomitant mini {mini_id:#x} is duplicated")
    occurrence = occurrences[0]
    return PlannedWrite(
        ResolvedWrite(placement, occurrence),
        compute(values, occurrence["payload"]),
    )


def _concomitant_writes(view, row, op, primary):
    writes = []
    for declaration in row.concomitants:
        # Placement-gated concomitant (t-series): applies only when the
        # primary write resolved the named placement path — the
        # camera.distance byte-duplicate lives at c:10C/m:0x04 on land
        # maps and at a c:105 cell on space maps.
        when = declaration.get("when_path")
        if (when is not None and primary.placement is not None
                and tuple(when) != tuple(primary.placement.path)):
            continue
        if declaration.get("encoding") == "raw-offset":
            writes.append(_raw_offset_concomitant_write(
                view, row, op, primary, declaration))
            continue
        if declaration.get("encoding") == "derived":
            writes.append(_derived_concomitant_write(
                view, row, op, primary, declaration))
            continue
        if declaration.get("encoding") != "decoded":
            raise FieldReadOnly(
                f"cannot set {row.name!r}: concomitant encoding is not decoded")
        try:
            path = tuple(declaration["path"])
            mini_id = declaration["mini_id"]
        except (KeyError, TypeError) as exc:
            raise FieldReadOnly(
                f"cannot set {row.name!r}: malformed concomitant declaration") from exc
        conc_value = _apply_value_transform(
            declaration.get("value_transform"), op.value, op.texture_catalog)
        if conc_value is _SKIP_COMPANION:
            continue

        placement = replace(primary.placement, path=path)
        if view._placement_is_degraded(placement):
            raise DegradedRegion(
                f"cannot set {row.name!r}: concomitant lies in a degraded region")
        # A mirror outside the primary's target scope (e.g. terrain props
        # for an env field) resolves without the op target: an {"env": N}
        # filter would empty a non-env candidate list.
        occurrences = view._placement_occurrences(
            placement, mini_id,
            None if declaration.get("ignore_target") else op.target)
        if not occurrences:
            raise FieldAbsent(
                f"cannot set {row.name!r}: concomitant mini {mini_id:#x} is absent")
        if len(occurrences) > 1:
            raise DuplicateTarget(
                f"cannot set {row.name!r}: concomitant mini {mini_id:#x} is duplicated")
        occurrence = occurrences[0]
        payload = occurrence["payload"]
        # A registry-owned companion must obey its own codec and constraints.
        # Unowned decoded mirrors retain the primary row's codec.
        owners = [candidate for candidate in ted_fields.REGISTRY.values()
                  if candidate.mini_id == mini_id
                  and any(p.path == path and p.blob_window is None
                          for p in candidate.paths)]
        if len(owners) > 1:
            raise FieldReadOnly(
                f"cannot set {row.name!r}: concomitant mini {mini_id:#x} "
                "has multiple registry owners")
        companion_row = owners[0] if owners else row
        try:
            if not companion_row.codec.is_unset(payload):
                companion_row.codec.decode(payload)
        except ted_fields.CodecInvalid as exc:
            raise CodecMismatch(
                f"cannot set {row.name!r}: concomitant payload fails "
                f"codec {companion_row.codec_name!r} "
                f"for {companion_row.name!r}: {exc}") from exc
        try:
            new_payload = _encoded_payload(companion_row, conc_value)
        except ConstraintViolation as exc:
            raise ConstraintViolation(
                f"cannot set {row.name!r}: companion {companion_row.name!r} "
                f"rejects derived value with codec "
                f"{companion_row.codec_name!r}: {exc}") from exc
        writes.append(PlannedWrite(
            ResolvedWrite(placement, occurrence),
            new_payload,
        ))
    return writes


def _owned_span(ted, planned_write, by_type=None):
    occurrence = planned_write.resolved.occurrence
    if "raw_leaf" in occurrence:
        node, _, _ = _locate_occurrence(ted, occurrence["path"], by_type)
        return node.src_span.offset + 4, node.src_span.offset + node.src_span.length
    if "raw_offset" in occurrence:
        node, _, _ = _locate_occurrence(ted, occurrence["path"], by_type)
        if not isinstance(node, ChunkNode) or not isinstance(node.body, RawBody):
            raise ScriptConflict(
                "planned raw-offset write does not resolve to a raw chunk")
        start = node.src_span.offset + 8 + occurrence["raw_offset"]
        return (start, start + occurrence["raw_length"])
    node, ancestors, _ = _locate_occurrence(
        ted, planned_write.resolved.occurrence["path"], by_type)
    if not isinstance(node, MiniNode):
        raise ScriptConflict("planned payload write does not resolve to a mini")
    span = mini_span(ancestors[-1], node)
    return (span.offset + 1, span.offset + span.length)


def _delete_span(ted, planned, by_type=None):
    node, _, _ = _locate_occurrence(
        ted, planned.resolved.occurrence["path"], by_type)
    if not isinstance(node, ChunkNode):
        raise ScriptConflict("planned deletion does not resolve to a framed chunk")
    return node.src_span.offset, node.src_span.offset + node.src_span.length


# MapView memos (placement walks, degradation verdicts, the OBJECTID index)
# per tree, kept while the tree lives so that planning on a tree a caller
# keeps (TED-Edit plans every edit on the tree it shows) walks it once, not
# once per call. They are kept only for sealed trees (ted_format.parse(...,
# sealed=True) and the trees apply_edits returns), which cannot change
# after the memos were derived; an unsealed tree is planned afresh each call.
# The entry holds the memos, a weak reference, never the TedFile, so it
# does not keep a tree alive (the weak reference drops it when the tree
# dies), and the tree's seal generation: a tree unsealed by an explicit
# object-level call and sealed again is a new seal and never meets the
# memos of the old one.
# Only the most recent trees keep theirs. It is a cache: a lost entry (two
# threads racing on it) only costs one walk.
_TREE_MEMOS: dict[int, tuple] = {}
_TREE_MEMOS_MAX = 8


def _forget_tree_memos(key, ref):
    entry = _TREE_MEMOS.get(key)
    if entry is not None and entry[0] is ref:
        _TREE_MEMOS.pop(key, None)


def _memo_entry(ted):
    """The memo entry of ``ted``, only while it is the same sealed object
    with the same seal generation as when the memos were made."""
    entry = _TREE_MEMOS.get(id(ted))
    if (entry is None or entry[0]() is not ted or not is_sealed(ted)
            or entry[2] != ted._seal_generation):
        return None
    return entry


def _remember_tree_memos(ted, memos) -> None:
    key = id(ted)
    _TREE_MEMOS.pop(key, None)
    _TREE_MEMOS[key] = (weakref.ref(ted, functools.partial(_forget_tree_memos, key)),
                        memos, ted._seal_generation)
    while len(_TREE_MEMOS) > _TREE_MEMOS_MAX:
        try:
            _TREE_MEMOS.pop(next(iter(_TREE_MEMOS)), None)
        except (RuntimeError, StopIteration):  # changed by another thread
            break


def _tree_memos(ted) -> ViewMemos:
    if not is_sealed(ted):
        return ViewMemos(ted)
    entry = _memo_entry(ted)
    if entry is not None:
        return entry[1]
    memos = ViewMemos(ted)
    _remember_tree_memos(ted, memos)
    return memos


def _view_for(ted, kind) -> MapView:
    """A MapView of ``ted`` sharing the tree's cached memos."""
    return MapView(ted, kind=kind, memos=_tree_memos(ted))


def forget_tree(ted) -> None:
    """Drop the cached planning memos of ``ted``, for a caller that is
    about to modify a tree it passed to plan_ops or apply_edits."""
    entry = _TREE_MEMOS.get(id(ted))
    if entry is not None and entry[0]() is ted:
        _TREE_MEMOS.pop(id(ted), None)


def _normalize_object_op(before, op, kind, before_tree=None, before_view=None):
    """Turn Move/RotateObject into a SetField; other ops pass through.

    ``before_view`` (a callable returning one shared MapView) lets a batch
    of relative ops reuse a single view's memoized walks.
    """
    # Spatial bounds are a caller responsibility, including on space maps
    # (s-move wave, 2026-10-11). This payload editor has no map-wide
    # preflight; callers with a validated space header/list root can use
    # ted_populate.space_extent and ted_populate._check_space_bounds.
    if not isinstance(op, (MoveObject, RotateObject)):
        return op
    if (op.to is None) == (op.by is None):
        raise ConstraintViolation("exactly one of --to / --by is required")
    field_name, mini_id = _OBJECT_XFORM[type(op).__name__]
    target = {"objectid": op.objectid}
    if op.to is not None:
        final = tuple(float(x) for x in op.to)
    else:
        if before_view is not None:
            view = before_view()
        else:
            ted = parse(before) if before_tree is None else before_tree()
            view = MapView(ted, kind=kind)
        cur = _resolve_object_edit(view.get, field_name, target=target)
        if cur.state != "value":
            raise FieldAbsent(
                f"cannot apply relative {type(op).__name__}: current value is {cur.state}")
        final = tuple(c + float(d) for c, d in zip(cur.value, op.by))
    return SetField(field_name, target, final)


def _target_key(target: object) -> object:
    """Hashable target, retaining mapping order independence and sequence types."""
    if isinstance(target, dict):
        return (dict, frozenset((_target_key(k), _target_key(v))
                                for k, v in target.items()))
    if isinstance(target, (list, tuple)):
        return (type(target), tuple(_target_key(v) for v in target))
    if isinstance(target, set):
        return frozenset(target)
    return target


def _check_delete_containment(
        owned_by_op: list[tuple[tuple[int, int], ...]],
        deletes: list[tuple[int, tuple[int, int]]],
) -> None:
    """Reject containment in O(S log S + D log S) for S spans, D deletes."""
    if not deletes:
        return
    spans = sorted((start, end, index)
                   for index, owned in enumerate(owned_by_op)
                   for start, end in owned)
    starts = [start for start, _, _ in spans]
    # For each suffix keep the smallest ends from two different owners.
    # One may belong to the delete itself; the other is then the smallest
    # eligible end. This also bounds queries for nested/crossing spans or
    # many spans owned by one op, without scanning each candidate window.
    suffix: list[tuple[tuple[int, int], ...]] = [()] * (len(spans) + 1)
    for pos in range(len(spans) - 1, -1, -1):
        _, end, index = spans[pos]
        candidates = sorted(((end, index), *suffix[pos + 1]))
        first = candidates[0]
        suffix[pos] = (first,) + tuple(
            candidate for candidate in candidates[1:]
            if candidate[1] != first[1])[:1]
    for delete_index, (delete_start, delete_end) in deletes:
        pos = bisect.bisect_left(starts, delete_start)
        if any(index != delete_index and end <= delete_end
               for end, index in suffix[pos]):
            raise ConflictingOps(
                "an operation owns bytes inside a deleted record")


def plan_ops(before: bytes, ops, kind: str, *, ted: TedFile | None = None,
             ) -> tuple[list[PlannedOp], list[object]]:
    """Validate operations, reject conflicts, and split remaining/satisfied.

    Satisfaction is deliberately byte-based: every payload owned by a
    ``SetField`` must already equal the codec's target encoding. ``ted`` is
    an already-parsed tree of ``before``; planning only reads it.
    """
    # One view serves normalization and every resolution below, so a batch
    # of N object ops walks each placement once, not N times.
    if ted is None:
        before_view = functools.cache(
            lambda: MapView(parse(before), kind=kind))
    else:
        before_view = functools.cache(lambda: _view_for(ted, kind))
    ops = [_normalize_object_op(before, op, kind, before_view=before_view)
           for op in ops]
    view = before_view()
    ted = view.ted
    planned = []
    generators = [op for op in ops if isinstance(op, GenerateZones)]
    if generators:
        from .ted_family_edit import ZONE_OPS
        if len(generators) != 1 or any(isinstance(op, ZONE_OPS) for op in ops):
            raise ConflictingOps("GenerateZones cannot share a batch with another zone operation")
        planned.append(_plan_generate_zones(ted, generators[0], kind))
    family_ops = [op for op in ops if isinstance(op, FAMILY_OPS)]
    family_tree = ted
    if family_ops:
        # The family writers plan by rewriting their leaf in place.
        from .ted_family_edit import PATHS
        private = _CopyOnWrite(ted)
        for path in PATHS.values():
            private.own_all(path)
        family_tree = private.tree
    family_plans, family_satisfied = plan_families(family_tree, family_ops, kind)
    planned.extend(family_plans)

    team_keys = None  # ted's team keys, read at the first delete (ted is only read here)
    for op in ops:
        if isinstance(op, FAMILY_OPS + (GenerateZones,)):
            continue
        if not isinstance(op, (SetField, DeleteObject)):
            raise ConstraintViolation(f"unsupported edit operation: {op!r}")
        if isinstance(op, DeleteObject):
            from . import ted_objects
            _resolve_object_edit(view.resolve_objectid, op.objectid)
            try:
                # team_entry_indices(ted, op.objectid), with the keys read once
                if team_keys is None:
                    team_keys = ted_objects._team_keys(ted)
                entries = team_keys.get(op.objectid, [])
            except ted_objects.TeamEntryUndecodable as exc:
                raise ObjectCouplingUndecodable(
                    f"cannot couple delete for OBJECTID {op.objectid}: {exc}") from exc
            if len(entries) > 1:
                raise ObjectCouplingAmbiguous(
                    f"OBJECTID {op.objectid} keys {len(entries)} team entries")
            resolved = resolve_write(view, op, kind)
            extra = ()
            if entries:
                team_path = (
                    (("c", 0x02), 0),
                    (("c", 0x0B), entries[0]),
                )
                extra = (PlannedWrite(
                    ResolvedWrite(None, {
                        "path": team_path,
                        "payload": b"",
                        "objectid": op.objectid,
                    }),
                    b"",
                ),)
            planned.append(PlannedOp(op, resolved, extra))
            continue
        resolved = resolve_write(view, op, kind)
        if not isinstance(op, SetField):
            raise ConstraintViolation(f"unsupported edit operation: {op!r}")

        row = ted_fields.REGISTRY[op.field_name]
        writes = [PlannedWrite(
            resolved, _encoded_payload(row, op.value))]
        if ("raw_offset" in resolved.occurrence
                and len(writes[0].new_payload)
                != resolved.occurrence["raw_length"]):
            raise CodecMismatch(
                f"cannot set {op.field_name!r}: encoded value length "
                f"{len(writes[0].new_payload)} != blob window "
                f"{resolved.occurrence['raw_length']}")
        writes.extend(_concomitant_writes(view, row, op, resolved))
        planned.append(PlannedOp(op, resolved, tuple(writes)))

    seen_targets = set()
    for item in planned:
        if not isinstance(item.op, SetField):
            continue
        key = (item.op.field_name, item.op.target)
        target_key = (key[0], _target_key(key[1]))
        if target_key in seen_targets:
            raise ConflictingOps(
                f"more than one op addresses ({key[0]!r}, {key[1]!r})")
        seen_targets.add(target_key)

    owned_by_op = []
    deletes = []
    by_type = {}  # planning only reads ``ted``
    for index, item in enumerate(planned):
        if isinstance(item.op, DeleteObject):
            spans = [_delete_span(ted, item, by_type)]
            for write in item.writes:
                node, _, _ = _locate_occurrence(
                    ted, write.resolved.occurrence["path"], by_type)
                if not isinstance(node, ChunkNode):
                    raise ScriptConflict(
                        "planned concomitant deletion does not resolve to a "
                        "framed chunk")
                spans.append((
                    node.src_span.offset,
                    node.src_span.offset + node.src_span.length,
                ))
            deletes.extend((index, span) for span in spans)
            owned_by_op.append(tuple(spans))
        else:
            owned_by_op.append(tuple(_owned_span(ted, write, by_type)
                                     for write in item.writes))

    _check_delete_containment(owned_by_op, deletes)

    # Two SetField ops may not own overlapping byte spans. Distinct fields
    # can collide through shared concomitants (wind_heading and wind_speed2
    # both derive the tprops wind vector); refusing here keeps the plan
    # deterministic instead of failing late at script derivation.
    write_spans = sorted(
        (span, index)
        for index, item in enumerate(planned)
        if not isinstance(item.op, DeleteObject)
        for span in owned_by_op[index]
    )
    for (left, left_index), (right, right_index) in zip(
            write_spans, write_spans[1:]):
        if left_index != right_index and left[1] > right[0]:
            raise ConflictingOps(
                f"operations {planned[left_index].op.field_name!r} and "
                f"{planned[right_index].op.field_name!r} own overlapping "
                f"byte spans; apply them in separate edits")

    remaining = []
    satisfied = list(family_satisfied)
    for item in planned:
        if (isinstance(item.op, SetField)
                and all(write.resolved.occurrence["payload"] == write.new_payload
                        for write in item.writes)):
            satisfied.append(item.op)
        else:
            remaining.append(item)
    return remaining, satisfied


def _body_length(body, private=None) -> int:
    """Encoded length of ``body``.

    ``private`` is the copy-on-write view whose tree holds ``body``. A
    child chunk it does not own is shared with the parse, unchanged, so its
    encoded length is its source span; only owned chunks, the ones on an
    edited path, are summed again. Without it every descendant is summed:
    an object edit's ancestors include the object list, which holds every
    record (about 36k nodes, 35 ms on a 5 MB map).
    """
    if isinstance(body, RawBody):
        return len(body.payload)
    if isinstance(body, MiniBody):
        total = 0
        for mini in body.minis:
            if len(mini.payload) > 255:
                raise WriterBounds("mini payload exceeds 255 bytes")
            total += 2 + len(mini.payload)
        return total
    total = 0
    for child in body.children:
        if private is not None and not private.owns(child):
            total += child.src_span.length
        else:
            total += 8 + _body_length(child.body, private)
    if total >= 0x80000000:
        raise WriterBounds("chunk body length would collide with bit 31")
    return total


def _derive_script_and_after(
        before: bytes, remaining_ops, *, ted: TedFile | None = None,
) -> tuple[list[Replace | Delete], bytes]:
    """Derive a script and encode the exact tree mutated to produce it.

    ``ted`` is an already-parsed tree of ``before``. It is never mutated:
    the derivation edits a copy-on-write view of it.
    """
    script, private = _derive_script_and_tree(before, remaining_ops, ted=ted)
    if private is None:
        return script, before
    return script, private.tree.to_bytes(use_cache=False)


def _derive_script_and_tree(
        before: bytes, remaining_ops, *, ted: TedFile | None = None,
        check_sharing: bool = False,
) -> tuple[list[Replace | Delete], _CopyOnWrite | None]:
    """Derive a script and the copy-on-write view mutated to produce it,
    without encoding it. ``(script, None)`` when there is nothing to do."""
    if not remaining_ops:
        return [], None
    original = parse(before) if ted is None else ted
    private = _CopyOnWrite(original, check_sharing=check_sharing)
    ted = private.tree
    # Privatise every written path first, then locate them all on the
    # settled tree: owning only replaces nodes in place (same type, same
    # position), so each path locates the same node as when it was owned
    # right before, and both walks can memoize each sibling list once.
    positions = {}
    for planned in remaining_ops:
        if isinstance(planned.op, DeleteObject):
            private.own(planned.resolved.occurrence["path"], positions)
        for write in planned.writes:
            private.own(write.resolved.occurrence["path"], positions)
    by_type = {}  # no list changes until the located loop ends
    located = []
    for planned in remaining_ops:
        if isinstance(planned.op, DeleteObject):
            delete_targets = []
            paths = [planned.resolved.occurrence["path"]]
            paths.extend(
                write.resolved.occurrence["path"] for write in planned.writes)
            for path in paths:
                node, ancestors, owning_list = _locate_occurrence(ted, path, by_type)
                if not isinstance(node, ChunkNode):
                    raise ScriptConflict(
                        "planned deletion does not resolve to a framed chunk")
                delete_targets.append((node, ancestors, owning_list))
            located.append((planned, delete_targets))
            continue

        payload_targets = []
        for write in planned.writes:
            node, ancestors, _ = _locate_occurrence(
                ted, write.resolved.occurrence["path"], by_type)
            if "raw_leaf" in write.resolved.occurrence:
                if not isinstance(node, ChunkNode) or not isinstance(node.body, RawBody):
                    raise ScriptConflict("family payload does not resolve to a raw chunk")
                payload_targets.append((write, node, ancestors))
                continue
            if "raw_offset" in write.resolved.occurrence:
                if (not isinstance(node, ChunkNode)
                        or not isinstance(node.body, RawBody)):
                    raise ScriptConflict(
                        "planned raw-offset write does not resolve to a "
                        "raw chunk")
                # length-preserving: no ancestor size words to rewrite
                payload_targets.append((write, node, ()))
                continue
            if not isinstance(node, MiniNode):
                raise ScriptConflict(
                    "planned payload write does not resolve to a mini")
            if len(write.new_payload) > 255:
                raise WriterBounds("mini payload exceeds 255 bytes")
            payload_targets.append((write, node, ancestors))
        located.append((planned, payload_targets))

    script = []
    affected_ancestors = {}
    for item in located:
        planned = item[0]
        if isinstance(planned.op, DeleteObject):
            for node, ancestors, owning_list in item[1]:
                script.append(Delete(
                    node.src_span.offset,
                    node.src_span.offset + node.src_span.length,
                ))
                # By identity: list.remove compares by value, and a record
                # equals another only after a walk of both bodies (a delete
                # near the end of a 2,000-record list compared ~2,000 pairs).
                position = next((i for i, other in enumerate(owning_list)
                                 if other is node), None)
                if position is None:
                    raise ScriptConflict("overlapping planned deletions")
                del owning_list[position]
                for ancestor in ancestors:
                    affected_ancestors[id(ancestor)] = ancestor
            continue

        for write, node, ancestors in item[1]:
            occurrence = write.resolved.occurrence
            if "raw_leaf" in occurrence:
                node.body = RawBody(write.new_payload)
                node.raw_size_word = occurrence["size_flag"] | len(write.new_payload)
                script.append(Replace(node.src_span.offset + 4,
                                      node.src_span.offset + node.src_span.length,
                                      struct.pack("<I", node.raw_size_word) + write.new_payload))
                for ancestor in ancestors:
                    affected_ancestors[id(ancestor)] = ancestor
                continue
            if "raw_offset" in occurrence:
                off = occurrence["raw_offset"]
                ln = occurrence["raw_length"]
                payload = node.body.payload
                node.body.payload = (
                    payload[:off] + write.new_payload + payload[off + ln:])
                start = node.src_span.offset + 8 + off
                script.append(Replace(start, start + ln, write.new_payload))
                continue
            node.payload = write.new_payload
            span = mini_span(ancestors[-1], node)
            script.append(Replace(
                span.offset + 1,
                span.offset + span.length,
                bytes((len(write.new_payload),)) + write.new_payload,
            ))
            for ancestor in ancestors:
                affected_ancestors[id(ancestor)] = ancestor

    # Nothing above put an unparsed node in the tree: a chunk the view does
    # not own is still as parsed, and _body_length takes its span.
    for ancestor in affected_ancestors.values():
        body_length = _body_length(ancestor.body, private)
        word = (ancestor.raw_size_word & 0x80000000) | body_length
        script.append(Replace(
            ancestor.src_span.offset + 4,
            ancestor.src_span.offset + 8,
            struct.pack("<I", word),
        ))

    if any(isinstance(p.op, DeleteObject) or
           (isinstance(p.op, SetField) and p.op.field_name in
            ("object.position", "object.rotation")) for p in remaining_ops):
        from . import ted_base_positions, ted_objects
        # OBSERVED 2026-10-13: FUN_140071a40 clears the empty list's bit 31.
        private.own_all(ted_objects.OBJECT_LIST_PATH)
        for node in ted.find_all(ted_objects.OBJECT_LIST_PATH):
            if isinstance(node.body, ChunkBody) and not node.body.children:
                node.raw_size_word = 0
                start = node.src_span.offset + 4
                script[:] = [entry for entry in script if entry.start != start]
                script.append(Replace(start, start + 4, b"\x00" * 4))
        # DECOMPILED 2026-10-13: FUN_140078cc0 omits an empty team table.
        ted.roots[:] = [root for root in ted.roots
                        if not (root.type_id == 2 and isinstance(root.body, ChunkBody)
                                and not root.body.children)]
        private.own_all((("c", 0),))
        private.own_all((("c", 3),))
        ted_base_positions.apply(ted)
        # Bookkeeping roots own their complete spans, including any team
        # entry deletions already planned inside the now-removed root.
        for root in original.roots:
            if root.type_id not in (0, 2, 3):
                continue
            start, end = root.src_span.offset, root.src_span.offset + root.src_span.length
            current = next((r for r in ted.roots if r.src_span == root.src_span), None)
            if root.type_id == 2 and current is not None:
                continue
            encoded = (TedFile([current], b"", []).to_bytes() if current else b"")
            if encoded == before[start:end]:
                continue
            script[:] = [entry for entry in script
                         if not (start <= entry.start and entry.end <= end)]
            script.append(Replace(start, end, encoded) if current else Delete(start, end))
        for root in ted.roots:
            if root.type_id == 3 and root.src_span.length == 0:
                header = next(r for r in original.roots if r.type_id == 0)
                start = header.src_span.offset
                end = start + header.src_span.length
                current_header = next(r for r in ted.roots if r.type_id == 0)
                script[:] = [entry for entry in script
                             if not (start <= entry.start and entry.end <= end)]
                script.append(Replace(start, end,
                    TedFile([current_header, root], b"", []).to_bytes()))

    script.sort(key=lambda entry: entry.start)
    for left, right in zip(script, script[1:]):
        if left.end > right.start:
            raise ScriptConflict(
                f"derived script spans overlap: "
                f"[{left.start}, {left.end}) and [{right.start}, {right.end})")
    return script, private


def derive_script(before: bytes, remaining_ops) -> list[Replace | Delete]:
    """Derive a canonical disjoint edit script from a fresh parse."""
    script, _ = _derive_script_and_after(before, remaining_ops)
    return script


def _script_delta(entry: Replace | Delete) -> int:
    replaced_length = entry.end - entry.start
    if isinstance(entry, Replace):
        return len(entry.new_bytes) - replaced_length
    return -replaced_length


def _after_offset_map(script, deltas=None):
    """Return a before-offset -> after-offset map for ``script``.

    An offset moves by the summed delta of the entries wholly before it
    (``entry.end <= offset``). Ordering the entries by end turns that sum
    into a prefix, so each lookup is one bisect over a running total: the
    map costs one ``_script_delta`` per entry, not one per entry per lookup.
    Any script works, sorted or not. ``deltas`` reuses per-entry deltas the
    caller already computed in script order.
    """
    if deltas is None:
        deltas = [_script_delta(entry) for entry in script]
    by_end = sorted(zip((entry.end for entry in script), deltas),
                    key=lambda pair: pair[0])
    ends = [end for end, _ in by_end]
    shifts = list(itertools.accumulate((delta for _, delta in by_end),
                                       initial=0))

    def after_offset(before_offset: int) -> int:
        return before_offset + shifts[bisect.bisect_right(ends, before_offset)]

    return after_offset


def _same_bytes(after, a_start: int, a_end: int, before, b_start: int, b_end: int) -> bool:
    """``after[a_start:a_end] == before[b_start:b_end]`` without copying
    either slice: a map's untouched intervals are megabytes, and slicing
    them copied about 5 MB per edit (1.5-3 ms, 2026-10-24). In range, the
    slices are equal exactly when their lengths are and ``after`` holds
    ``before``'s bytes at ``a_start`` (a memcmp); anything else compares the
    slices themselves."""
    if 0 <= a_start <= a_end <= len(after) and 0 <= b_start <= b_end <= len(before):
        return (a_end - a_start == b_end - b_start
                and after.startswith(memoryview(before)[b_start:b_end], a_start))
    return after[a_start:a_end] == before[b_start:b_end]


def verify_identity(before: bytes, after: bytes, script) -> None:
    """Verify exact encoded identity inside and outside a frozen edit script."""
    if not script:
        if after != before:
            raise UnexpectedBytes(
                "zero-op structural re-encode differs from the before image")
        return

    deltas = [_script_delta(entry) for entry in script]
    expected_length = len(before) + sum(deltas)
    if len(after) != expected_length:
        raise UnexpectedBytes(
            f"encoded length {len(after)} does not match planned length "
            f"{expected_length}")

    after_offset = _after_offset_map(script, deltas)
    before_cursor = 0
    for entry in script:
        gap_after_start = after_offset(before_cursor)
        gap_after_end = after_offset(entry.start)
        if not _same_bytes(after, gap_after_start, gap_after_end,
                           before, before_cursor, entry.start):
            raise UnexpectedBytes(
                f"untouched before interval [{before_cursor}, {entry.start}) "
                "changed during encoding")

        mapped_start = after_offset(entry.start)
        if isinstance(entry, Replace):
            mapped_end = mapped_start + len(entry.new_bytes)
            if not _same_bytes(after, mapped_start, mapped_end,
                               entry.new_bytes, 0, len(entry.new_bytes)):
                raise UnexpectedBytes(
                    f"replacement at before interval [{entry.start}, "
                    f"{entry.end}) differs from the planned bytes")
        elif after_offset(entry.end) != mapped_start:
            raise UnexpectedBytes(
                f"deletion at before interval [{entry.start}, {entry.end}) "
                "contributed bytes to the after image")
        before_cursor = entry.end

    tail_after_start = after_offset(before_cursor)
    if not _same_bytes(after, tail_after_start, len(after),
                       before, before_cursor, len(before)):
        raise UnexpectedBytes(
            f"untouched trailing interval [{before_cursor}, {len(before)}) "
            "changed during encoding")


def _matching_child_count(ted, occurrence_path) -> int:
    """Count the terminal record type in its re-parsed parent roster."""
    parent_path = occurrence_path[:-1]
    (_, record_type), _ = occurrence_path[-1]
    if not parent_path:
        return sum(node.type_id == record_type for node in ted.roots)
    parent, _, _ = _locate_occurrence(ted, parent_path)
    if not isinstance(parent, ChunkNode) or not isinstance(parent.body, ChunkBody):
        raise ScriptConflict(
            f"deleted record parent is not a chunk roster: {parent_path!r}")
    return sum(node.type_id == record_type for node in parent.body.children)


def verify_readback(before: bytes, after: bytes, remaining_ops, script, *,
                    before_ted: TedFile | None = None) -> TedFile:
    """Re-parse encoded bytes and verify every planned semantic postcondition.

    ``before_ted`` is an already-parsed, unmodified tree of ``before``.
    Returns the re-parsed after tree.
    """
    try:
        if before_ted is None:
            before_ted = parse(before, sealed=True)
        after_ted = parse(after, sealed=True)
    except Exception as exc:
        raise PostconditionFailed(
            f"could not verify the re-parsed edit postconditions: {exc}") from exc
    _readback_postconditions(before_ted, after_ted, remaining_ops, script)
    return after_ted


def _readback_postconditions(before_ted, after_ted, remaining_ops, script) -> None:
    """Every semantic postcondition of ``remaining_ops`` on ``after_ted``,
    a tree of the after bytes: readback's parse, or the local path's
    copy-on-write tree once it is proven equal to that parse."""
    by_type = {}  # after_ted is only read here
    try:
        for planned in remaining_ops:
            if isinstance(planned.op, DeleteObject):
                continue
            if isinstance(planned.op, FamilyBatch):
                verify_batch(after_ted, planned)
            for write in planned.writes:
                occurrence = write.resolved.occurrence
                node, _, _ = _locate_occurrence(after_ted, occurrence["path"],
                                                by_type)
                if "raw_leaf" in occurrence:
                    if (not isinstance(node.body, RawBody)
                            or node.body.payload != write.new_payload
                            or node.raw_size_word != (len(write.new_payload) | occurrence["size_flag"])):
                        raise PostconditionFailed("family payload/size readback differs")
                    continue
                if "raw_offset" in occurrence:
                    if (not isinstance(node, ChunkNode)
                            or not isinstance(node.body, RawBody)):
                        raise ScriptConflict(
                            "planned raw-offset read-back does not resolve "
                            "to a raw chunk")
                    off = occurrence["raw_offset"]
                    ln = occurrence["raw_length"]
                    if node.body.payload[off:off + ln] != write.new_payload:
                        raise PostconditionFailed(
                            f"read-back raw-offset bytes differ for "
                            f"{occurrence['path']!r}@{off}")
                    continue
                if not isinstance(node, MiniNode):
                    raise ScriptConflict(
                        "planned read-back payload does not resolve to a mini")
                if node.payload != write.new_payload:
                    raise PostconditionFailed(
                        f"read-back payload differs for "
                        f"{write.resolved.occurrence['path']!r}")

        owned_paths = {write.resolved.occurrence["path"]
                       for planned in remaining_ops for write in planned.writes}
        before_view = functools.cache(lambda: _view_for(before_ted, "land"))
        for planned in remaining_ops:
            op = planned.op
            if not isinstance(op, SetField):
                continue
            for declaration in ted_fields.REGISTRY[op.field_name].concomitants:
                transform = declaration.get("value_transform")
                if (not transform or transform[0] != "bump_companion"
                        or _apply_value_transform(transform, op.value,
                                                  op.texture_catalog)
                        is not _SKIP_COMPANION):
                    continue
                placement = replace(planned.resolved.placement,
                                    path=tuple(declaration["path"]))
                for occurrence in before_view()._placement_occurrences(
                        placement, declaration["mini_id"], op.target):
                    # A separate explicit bump write owns its own postcondition.
                    if occurrence["path"] in owned_paths:
                        continue
                    node, _, _ = _locate_occurrence(after_ted, occurrence["path"],
                                                    by_type)
                    if not isinstance(node, MiniNode) or node.payload != occurrence["payload"]:
                        raise PostconditionFailed("skipped bump companion changed")

        delete_groups = {}
        for planned in remaining_ops:
            if not isinstance(planned.op, DeleteObject):
                continue
            path = planned.resolved.occurrence["path"]
            key = (path[:-1], path[-1][0])
            delete_groups[key] = delete_groups.get(key, 0) + 1
        for (parent_path, record_element), deleted_count in delete_groups.items():
            representative = parent_path + ((record_element, 0),)
            before_count = _matching_child_count(before_ted, representative)
            after_count = _matching_child_count(after_ted, representative)
            if after_count != before_count - deleted_count:
                raise PostconditionFailed(
                    f"deleted record roster still contains an unexpected "
                    f"{record_element!r} occurrence under {parent_path!r}")

        from . import ted_objects
        if any(isinstance(planned.op, DeleteObject) for planned in remaining_ops):
            # objects_roster's reads and refusals, and its team keys, read once
            # for every delete (team_entry_indices reads the same keys again)
            fields, team = ted_objects.roster_fields(after_ted)
            present = {objectid for objectid, _, _, _ in fields}
            for planned in remaining_ops:
                if not isinstance(planned.op, DeleteObject):
                    continue
                objectid = planned.op.objectid
                # a stored OBJECTID is an int or None, which compare by hash
                # as they compare by ==; anything else is scanned
                if (objectid in present if type(objectid) is int
                        else any(found == objectid for found, _, _, _ in fields)):
                    raise PostconditionFailed(
                        f"deleted OBJECTID {planned.op.objectid} still present in "
                        f"record list")
                if team.get(objectid, []):
                    raise PostconditionFailed(
                        f"deleted OBJECTID {planned.op.objectid} still keyed in team table")

        if before_ted.degradations:
            after_offset = _after_offset_map(script)
        expected_degradations = [
            (degradation.path, after_offset(degradation.offset))
            for degradation in before_ted.degradations
        ]
        actual_degradations = [
            (degradation.path, degradation.offset)
            for degradation in after_ted.degradations
        ]
        if actual_degradations != expected_degradations:
            raise PostconditionFailed(
                "re-parsed degradations differ from offset-mapped before records")
    except PostconditionFailed:
        raise
    except Exception as exc:
        raise PostconditionFailed(
            f"could not verify the re-parsed edit postconditions: {exc}") from exc


# --- the local path for length-preserving edits (2026-10-23) ---------------
#
# apply_edits(verify="local") skips the whole-file re-encode and re-parse
# when every script entry replaces bytes with as many bytes and derivation
# kept the tree's framing (_local_eligible, decided before any local check):
# the after image is the before image with the replaced regions spliced in,
# and the edited copy-on-write tree is the after tree. What still runs per
# edit is below;
# verify_full runs the two whole-file gates later (TED-Edit: at idle and
# before every save). The tree a whole-file parse would build equals the
# copy-on-write tree because the grammar is position-independent: a body's
# decoding depends on its path and its own bytes only, and with no length
# change every byte outside the replaced records, every header and every
# span is where it was.

def _length_preserving(script) -> bool:
    return all(isinstance(entry, Replace)
               and len(entry.new_bytes) == entry.end - entry.start
               for entry in script)


def _same_node(private, original, node) -> bool:
    """``node`` stands where ``original`` stood: the very node, or its copy."""
    if node is original:
        return True
    pair = private.replaced.get(id(original))
    return pair is not None and pair[0] is original and pair[1] is node


def _framing_preserved(private) -> bool:
    """Whether derivation kept the before tree's framing exactly.

    Equal replacement lengths are not enough: one Replace can shrink a
    node and insert another (the editor's c:3 root after a shortened
    header) and still keep its total length. The local path needs every
    span to stay valid, so: the roots, and the children of every copied
    chunk, are the same nodes or their copies in the same order (nothing
    inserted, removed or moved), and every copied chunk keeps its type,
    span, body kind and size bits, every mini its id, span and payload
    length, every raw body its length (a mini's span is relative to its
    chunk, whose span is compared). Costs one pass over the copies
    and their child lists.
    """
    tree, original = private.tree, private.original
    if (len(tree.roots) != len(original.roots) or tree.tail != original.tail
            or list(tree.degradations) != list(original.degradations)):
        return False
    if not all(_same_node(private, o, n) for o, n in zip(original.roots, tree.roots)):
        return False
    for before_node, node in private.replaced.values():
        span = node.src_span
        if (node.type_id != before_node.type_id or span != before_node.src_span
                or body_kind(node.body) is not body_kind(before_node.body)
                or 8 + (node.raw_size_word & 0x7FFFFFFF) != span.length):
            return False
        body, before_body = node.body, before_node.body
        if isinstance(body, ChunkBody):
            if (len(body.children) != len(before_body.children)
                    or not all(_same_node(private, o, n) for o, n in
                               zip(before_body.children, body.children))):
                return False
        elif isinstance(body, MiniBody):
            if len(body.minis) != len(before_body.minis):
                return False
            for mini, before_mini in zip(body.minis, before_body.minis):
                if (mini.mini_id != before_mini.mini_id
                        or mini.rel_span != before_mini.rel_span
                        or len(mini.payload) != len(before_mini.payload)):
                    return False
        elif len(body.payload) != len(before_body.payload):
            return False
    return True


def _local_eligible(script, private) -> bool:
    """The local path's precondition, decided before any local check runs:
    a script of same-length Replaces whose edited tree keeps the before
    tree's framing. Anything else takes the full path."""
    return _length_preserving(script) and _framing_preserved(private)


def _splice(before: bytes, script) -> bytes:
    """``before`` with each (sorted, disjoint) Replace's bytes in place."""
    parts = []
    cursor = 0
    for entry in script:
        parts.append(before[cursor:entry.start])
        parts.append(entry.new_bytes)
        cursor = entry.end
    parts.append(before[cursor:])
    return b"".join(parts)


def _local_walk(after, private, node, path, cursor, unshared, leaves) -> int:
    """Check ``node``'s place in ``after``; return the offset after it.

    Every node must start where the previous one ended and carry its own
    header. A node the view does not own is the before tree's node: its
    range goes to ``unshared``, which no script entry may touch. An owned
    chunk body must be one the grammar decodes as chunks (its children
    then tile exactly as before: same headers at the same offsets). An
    owned mini or raw body goes to ``leaves`` for a full re-decode.
    """
    span = node.src_span
    if span.offset != cursor or span.length < 8 or cursor + span.length > len(after):
        raise UnexpectedBytes(f"node at {path!r} is not where the after bytes frame it")
    type_id, word = struct.unpack_from("<II", after, span.offset)
    if type_id != node.type_id or 8 + (word & 0x7FFFFFFF) != span.length:
        raise UnexpectedBytes(f"after header at {span.offset} does not frame {path!r}")
    end = span.offset + span.length
    if not private.owns(node):
        unshared.append((span.offset, end))
        return end
    if word != node.raw_size_word:
        raise UnexpectedBytes(f"after size word at {span.offset} differs from the tree")
    if isinstance(node.body, ChunkBody):
        if V1_GRAMMAR.kind_for(path) != "chunks":
            raise UnexpectedBytes(
                f"edited tree holds chunks the grammar does not decode at {path!r}")
        position = span.offset + 8
        for child in node.body.children:
            position = _local_walk(after, private, child,
                                   path + (("c", child.type_id),),
                                   position, unshared, leaves)
        if position != end:
            raise UnexpectedBytes(f"children of {path!r} do not tile its body")
    else:
        leaves.append((node, path))
    return end


def verify_local(before: bytes, after: bytes, script, private, remaining_ops) -> None:
    """The per-edit gates of the local path; raise on the first failure.

    ``after`` is ``_splice(before, script)`` and ``private`` the
    copy-on-write view derivation edited, for which ``_local_eligible``
    holds (apply_edits decides that before calling this).
    - identity: verify_identity (every byte outside the script equals
      ``before``, every replaced region equals its entry); each owned mini
      or raw chunk is encoded on its own and compared with ``after`` at its
      span; no script entry touches a node the view shares with the before
      tree;
    - read-back: every node of the tree is framed in ``after`` where its
      span says; each owned mini or raw chunk re-decodes from ``after``
      (``decode_chunk``, the parser's own decoder) to a node equal to the
      tree's, spans included, with a matching degradation record; every
      semantic postcondition of the ops runs on the tree.
    """
    if len(after) != len(before) or not _length_preserving(script):
        raise UnexpectedBytes("the local path needs a length-preserving script")
    verify_identity(before, after, script)
    tree = private.tree
    unshared, leaves = [], []
    cursor = 0
    for root in tree.roots:
        cursor = _local_walk(after, private, root, (("c", root.type_id),),
                             cursor, unshared, leaves)
    if len(after) - cursor >= 8 or after[cursor:] != tree.tail:
        raise UnexpectedBytes("the after bytes past the last root are not the tail")
    shared = iter(unshared)
    current = next(shared, None)
    for entry in script:
        while current is not None and current[1] <= entry.start:
            current = next(shared, None)
        if current is not None and current[0] < entry.end:
            raise UnexpectedBytes(
                f"script entry [{entry.start}, {entry.end}) changes a node "
                "the edited tree shares with the before tree")
    try:
        degradations = set(tree.degradations)
        for node, path in leaves:
            offset = node.src_span.offset
            if decode_chunk(after, offset, path) != node:
                raise PostconditionFailed(
                    f"the after bytes at {offset} re-decode to another node "
                    f"than the edited tree's {path!r}")
            degraded = (isinstance(node.body, RawBody)
                        and V1_GRAMMAR.kind_for(path) != "raw")
            if degraded != (Degradation(path, offset) in degradations):
                raise PostconditionFailed(
                    f"degradation record of {path!r} at {offset} differs")
        for node, path in leaves:
            start = node.src_span.offset
            if encode_chunk(node, path) != after[start:start + node.src_span.length]:
                raise UnexpectedBytes(
                    f"edited node {path!r} at {start} encodes to other bytes")
        _readback_postconditions(private.original, tree, remaining_ops, script)
    except (PostconditionFailed, UnexpectedBytes):
        raise
    except Exception as exc:
        raise PostconditionFailed(
            f"could not verify the edit postconditions locally: {exc}") from exc


def _restaged(private, before):
    """ted_format.restage, with its TreeMismatch as this module's refusal."""
    try:
        return restage(private, before)
    except TreeMismatch as exc:
        raise UnexpectedBytes(f"the before tree is not the parse of the before bytes: "
                              f"{exc}") from exc


def verify_restaged(before: bytes, after: bytes, script, after_ted: TedFile,
                    before_ted: TedFile, remaining_ops) -> None:
    """The per-edit gates of the local path for length-changing edits
    (RT5); raise on the first failure.

    ``after`` and ``after_ted`` are what ``ted_format.restage`` built from
    the edited copy-on-write view: every untouched node a slice of
    ``before``, every edited node encoded, the tree proven to frame those
    bytes (shared nodes where the before tree had them, edited chunk
    bodies where the grammar decodes chunks, every edited leaf re-decoded
    by the parser's own decoder). Here:
    - identity: the after bytes satisfy the script exactly (verify_identity:
      every untouched interval equals ``before`` at its mapped offset, every
      replaced region its entry, every deleted one contributes nothing),
      the full path's own gate, with the untouched nodes taken as slices;
    - read-back: every semantic postcondition of the ops on the tree,
      including the degradations offset-mapped through the script.
    The whole-file re-encode and re-parse are verify_full's.
    """
    verify_identity(before, after, script)
    _readback_postconditions(before_ted, after_ted, remaining_ops, script)


def _checkpoint_call(checkpoint, raised):
    """Call a verify_full checkpoint, noting what it raises, so that a
    TedParseError of the caller's is not taken for the parser's."""
    try:
        checkpoint()
    except BaseException as exc:
        raised.append(exc)
        raise


def verify_full(after: bytes, after_tree: TedFile, *, checkpoint=None) -> TedFile:
    """The whole-file gates apply_edits(verify="local") deferred.

    Re-encodes ``after_tree`` and requires exactly ``after`` (identity),
    then parses ``after`` and requires a tree equal to ``after_tree``,
    spans and degradations included (read-back). Raises UnexpectedBytes or
    PostconditionFailed; on success clears ``after_tree``'s
    ``deferred_verification`` and returns the fresh (sealed) parse.

    It only reads its arguments, so it can run on a worker thread while
    the caller keeps using the (read-only) tree; it is pure Python and
    holds the GIL (130-150 ms on a 5 MB map). In another process, pass a
    pickled tree and clear the flag on the caller's tree yourself.

    ``checkpoint``, a callable, is called every few hundred nodes of the
    re-encode, the parse and the compare (about every 0.2-0.5 ms; see
    ted_format.CHECKPOINT_UNITS), so a caller on another thread can let
    its GUI thread run: it may block, or raise to abort. An exception from
    it propagates unchanged; the flag is then left set and nothing else
    was written. Without it the three passes are the plain ones.
    """
    source = after_tree._source
    if source is not None and source is not after and source != after:
        raise ValueError("after_tree was made for other bytes than after")
    if checkpoint is not None:
        fresh = _verify_checkpointed(after, after_tree, checkpoint)
        after_tree.deferred_verification = False
        return fresh
    if after_tree.to_bytes(use_cache=False) != after:
        raise UnexpectedBytes("the tree does not re-encode to the after bytes")
    try:
        fresh = parse(after, sealed=True)
    except TedParseError as exc:
        raise PostconditionFailed(f"the after bytes do not parse: {exc}") from exc
    if fresh != after_tree:
        raise PostconditionFailed("the after bytes parse to another tree")
    after_tree.deferred_verification = False
    return fresh


def _verify_checkpointed(after: bytes, after_tree: TedFile, checkpoint) -> TedFile:
    """verify_full's three passes with ``checkpoint()`` between nodes, and
    once more between the passes: a whole-map byte compare and the end of
    each pass are stretches of their own (about 1 ms each on a 6 MB map)."""
    raised = []
    hook = functools.partial(_checkpoint_call, checkpoint, raised)
    hook()
    encoded = _encode_checkpointed(after_tree, hook, size_hint=len(after))
    hook()
    if encoded != after:
        raise UnexpectedBytes("the tree does not re-encode to the after bytes")
    del encoded
    hook()
    try:
        fresh = parse_checkpointed(after, hook)
    except TedParseError as exc:
        if raised and raised[-1] is exc:
            raise  # the caller's checkpoint raised it: theirs, unchanged
        raise PostconditionFailed(f"the after bytes do not parse: {exc}") from exc
    hook()
    if not trees_equal_checkpointed(fresh, after_tree, hook):
        raise PostconditionFailed("the after bytes parse to another tree")
    return fresh


def _op_result(op, status) -> OpResult:
    if isinstance(op, GenerateZones):
        return OpResult("GenerateZones", status)
    if isinstance(op, FAMILY_OPS):
        from .ted_family_edit import family
        target = (getattr(op, "decal_index", None) if family(op) == "decals"
                  else getattr(op, "track_index", None) if family(op) == "tracks"
                  else getattr(op, "zone_id", None))
        return OpResult(type(op).__name__, status, target=target)
    if isinstance(op, SetField):
        return OpResult(
            field_name=op.field_name,
            target=op.target,
            status=status,
        )
    if isinstance(op, DeleteObject):
        return OpResult(
            field_name=None,
            objectid=op.objectid,
            status=status,
        )
    raise ConstraintViolation(f"unsupported edit operation: {op!r}")


def _rebase_tree_memos(before_ted, private, remaining) -> None:
    """Seed the planning memos of the local path's result tree from the
    before tree's: same shape, with the owned copies in place (proven by
    verify_local), so the next edit on it does not walk the map again."""
    entry = _memo_entry(before_ted)
    if entry is None or not is_sealed(private.tree):
        return
    from .ted_objects import _OBJECTID
    keep_index = not any(
        write.resolved.occurrence["path"][-1][0] == ("m", _OBJECTID)
        for planned in remaining for write in planned.writes)
    _remember_tree_memos(private.tree, entry[1].rebased(
        private.tree, private.replaced, keep_object_index=keep_index))


def apply_edits(
        before: bytes, ops, kind: str = "Unknown", *,
        before_tree: TedFile | None = None, return_tree: bool = False,
        verify: Literal["full", "local"] = "full", check_sharing: bool = False,
) -> (tuple[bytes, list[OpResult]]
      | tuple[bytes, list[OpResult], TedFile]):
    """Plan, derive, encode, and verify edits without touching the filesystem.

    The before image is parsed once, on first use, and shared read-only by
    normalization, planning, derivation and readback; the encoded after
    image is parsed once, by readback.

    ``before_tree`` is a parse of exactly ``before`` the caller already
    holds; it replaces that parse and is only read, never mutated. It is
    used only if ``ted_format.can_reuse(before_tree, before)``: a sealed
    tree of these bytes at once, any other tree only after a full check
    against them (``tree_represents``, about 40% of a parse); a tree
    modified since, or made from other bytes, is declined and ``before``
    is parsed (sealed) instead, so planning and every gate read the bytes.
    Planning memos are kept only for sealed trees.

    Returns ``(after, results)``; with ``return_tree=True``,
    ``(after, results, after_tree)``, where ``after_tree`` is readback's
    fresh, sealed parse of ``after``, which nothing here keeps or modifies.
    Every gate (identity, readback, the family kernel gate) runs either way.

    ``verify="local"`` (needs ``return_tree=True``) is the fast path for
    edits that keep every length (moves, rotations, fixed-width fields):
    when the derived script only replaces bytes with as many bytes and the
    edited tree keeps the before tree's framing (no node inserted, removed
    or resized), the after image is spliced into ``before`` and
    ``after_tree`` is the edited
    copy-on-write tree, which shares every untouched node with the before
    tree (and is sealed when the before tree is: its own copies are sealed
    before it is returned). Every planner refusal and every semantic
    postcondition still
    run, and the replaced regions and the edited nodes are checked exactly
    (``verify_local``); the whole-file re-encode and re-parse do not.
    ``after_tree.deferred_verification`` is then True, and the caller must
    run ``verify_full(after, after_tree)`` before relying on the bytes
    (TED-Edit: at idle and before every save). Any other edit takes the
    full path, and its tree has the flag False.

    ``check_sharing`` adds a debug assertion that derivation replaced or
    changed no node of the before tree (it walks the whole tree twice).
    """
    if verify not in ("full", "local"):
        raise ValueError(f"verify must be 'full' or 'local', not {verify!r}")
    if verify == "local" and not return_tree:
        raise ValueError("verify='local' returns the tree to verify later: "
                         "pass return_tree=True")
    ops = list(ops)
    if before_tree is not None and not can_reuse(before_tree, before):
        # Plan and verify on the bytes, never on a tree that says otherwise.
        before_tree = None
    parsed = functools.cache(
        lambda: parse(before, sealed=True) if before_tree is None else before_tree)
    before_view = functools.cache(lambda: _view_for(parsed(), kind))
    requested_ops = [_normalize_object_op(before, op, kind,
                                          before_view=before_view)
                     for op in ops]
    before_ted = parsed()
    remaining, satisfied = plan_ops(before, requested_ops, kind, ted=before_ted)
    script, private = _derive_script_and_tree(before, remaining, ted=before_ted,
                                              check_sharing=check_sharing)
    if check_sharing and private is not None:
        try:
            private.check_sharing()
        except SharedNodeMutated as exc:
            raise PostconditionFailed(f"copy-on-write: {exc}") from exc
    if verify == "local" and private is None:
        # Nothing to write: the before image and its tree are the result.
        after, after_ted = before, before_ted
    elif verify == "local" and _local_eligible(script, private):
        after = _splice(before, script)
        verify_local(before, after, script, private, remaining)
        after_ted = private.tree
        after_ted._source = after
        after_ted.deferred_verification = True
        if is_sealed(before_ted):
            # Every node it shares is the sealed before tree's; seal the
            # copies it owns, so the next edit can trust it as it is.
            _seal_view(after_ted)
        _rebase_tree_memos(before_ted, private, remaining)
    elif verify == "local" and (staged := _restaged(private, before)) is not None:
        # Any other edit (records removed or added, payloads resized) on a
        # sealed before tree: see verify_restaged.
        after, after_ted = staged
        verify_restaged(before, after, script, after_ted, before_ted, remaining)
    else:
        after = (before if private is None
                 else private.tree.to_bytes(use_cache=False))
        verify_identity(before, after, script)
        after_ted = verify_readback(before, after, remaining, script,
                                    before_ted=before_ted)
    if any(isinstance(op, FAMILY_OPS + (GenerateZones,)) for op in requested_ops):
        from .ted_populate import kernel_gate, PopulateRefusal
        try:
            kernel_gate(before_ted, after_ted)
        except PopulateRefusal as exc:
            raise PostconditionFailed(f"family structural kernel gate: {exc}") from exc

    satisfied_ids = {id(op) for op in satisfied}
    results = [
        _op_result(
            op,
            ("applied(already-satisfied)"
             if id(op) in satisfied_ids else "applied"),
        )
        for op in requested_ops
    ]
    guard_by_id = {id(op): planned.guards for planned in remaining
                   if isinstance(planned.op, FamilyBatch) for op in planned.op.ops}
    results = [replace(result, guards=guard_by_id.get(id(op), ()))
               for op, result in zip(requested_ops, results)]
    if return_tree:
        return after, results, after_ted
    return after, results


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _format_timestamp(value) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        value = value.astimezone(timezone.utc)
        return value.strftime("%Y%m%dT%H%M%SZ")
    return str(value)


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("temporary-file write made no progress")
        view = view[written:]


def _remove_temp(path: str | None) -> None:
    if path is None:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _backup_destination(path: Path, timestamp: str) -> Path:
    candidate = path.with_name(f"{path.name}.{timestamp}.bak")
    collision = 0
    while candidate.exists():
        collision += 1
        candidate = path.with_name(
            f"{path.name}.{timestamp}-{collision}.bak")
    return candidate


def install(
        path: Path, after: bytes, *, backup: bool,
        _utcnow=_utc_timestamp,
) -> None:
    """Atomically install bytes, optionally preserving the on-disk original."""
    path = Path(path)

    if backup:
        backup_temp = None
        backup_fd = None
        try:
            original = path.read_bytes()
            destination = _backup_destination(
                path, _format_timestamp(_utcnow()))
            backup_fd, backup_temp = tempfile.mkstemp(
                dir=path.parent,
                prefix=f".{path.name}.backup-",
                suffix=".tmp",
            )
            _write_all(backup_fd, original)
            os.fsync(backup_fd)
            os.close(backup_fd)
            backup_fd = None
            os.replace(backup_temp, destination)
            backup_temp = None
        except Exception as exc:
            if backup_fd is not None:
                try:
                    os.close(backup_fd)
                except OSError:
                    pass
            _remove_temp(backup_temp)
            raise BackupFailed(f"could not create backup for {path}: {exc}") from exc

    install_temp = None
    install_fd = None
    try:
        install_fd, install_temp = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.install-",
            suffix=".tmp",
        )
        _write_all(install_fd, after)
        os.fsync(install_fd)
        os.close(install_fd)
        install_fd = None
        os.replace(install_temp, path)
        install_temp = None
    except Exception as exc:
        if install_fd is not None:
            try:
                os.close(install_fd)
            except OSError:
                pass
        _remove_temp(install_temp)
        raise InstallFailed(f"could not install edited bytes to {path}: {exc}") from exc


def apply_file(
        path: Path, ops, *, kind: str, backup: bool,
        _utcnow=_utc_timestamp,
) -> list[OpResult]:
    """Apply and atomically install edits through the shared file write path."""
    path = Path(path)
    before = path.read_bytes()
    after, results = apply_edits(before, ops, kind)
    install(path, after, backup=backup, _utcnow=_utcnow)
    return results
