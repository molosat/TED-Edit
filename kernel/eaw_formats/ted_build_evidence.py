"""Phase 3 slice B: the ``ted-build-manifest/1`` evidence harness behind
the kernel CLI ``build-evidence`` verb (design section 6).

Design: the design notes
section 6, modelled on ``ted_canvas_evidence`` (phase 2B slice 6 section 7)
and sharing its ``EvidenceError``, ``FileRef`` and canonical-JSON helpers so
both harnesses pin a manifest the same way.

Every row is recomputed from the bytes it names and fails CLOSED: a missing
file or a sha mismatch is a FAIL row with a detail, never a silent pass. A
``build`` row drives ``ted_build.run_build`` with ``dry_run=True`` and
compares the variant's STAGED bytes with the row's ``expected`` file, so the
harness promotes nothing and runs while the section 5 write flags are still
``False`` (design section 5.3). A ``seed`` row (design section 5.5's P3-0a
oracle) drives ``ted_stages.stage_skirmish`` over a SPACE map with
``dry_run=True`` and compares the same way.

Slice C decision, recorded here because design section 6 left it open: a
``seed`` row's ``inputs`` roles are ``map``, ``templates`` and ``layout``,
plus an optional ``names``. They are enforced in ``recompute_row`` (a FAIL
row with a detail), NOT in ``parse_manifest``, so the manifest layer keeps
the shape slice B2 shipped and a role fault still fails CLOSED.

A ``seed`` row also admits an optional ``header`` object, which PINS design
section 5.2 step 1's header writes (a design decision, after
the first offline P3-0a run). The editor chain's own save wrote NONE of
``map.name`` / ``map.num_players`` / ``map.levels`` / ``map.game_types`` /
``map.custom`` -- its root ``c:0`` equals the blank's except ``m:0x12`` --
while the seed writes all five, so clause (i) below could never hold. Rather
than loosen the comparison, a row says what the seed should write: a value
is passed through, and JSON ``null`` means LEAVE THE FIELD UNWRITTEN
(``custom`` admits only ``null``; omitted still clears it to 0). The
admitted keys are a closed set and anything else is ``invalid-manifest`` at
parse time, as a ``header`` key on a ``build`` row is. ``m:0x12`` and the
root ``c:3`` can never be pinned away -- they are the seed itself.

A ``seed`` row is compared under design section 5.5's own rule, not byte
for byte: (i) root order and every non-list, non-camera site byte-identical
-- which covers the header ``m:0x12``, the root ``c:3`` bytes and placement
and the object list's own size word, bit 31 included; (ii) records paired
by objectid and equal once the TWO editor pointer slots are zeroed (ids,
positions and CRCs are compared RAW); (iii) the object list's order
REPORTED in ``recomputed``, never asserted. Everything else is a FAIL with
a precise detail -- a missing, added or reordered root, any other site
byte, a record on one side only, an objectid mismatch or a duplicate, or a
record byte outside the two slots. Nothing is re-serialized and no
canonicalized view is consulted: every site and every record is compared as
RAW source bytes (``ted_diff`` canonicalizes the object list, which is how
design r1's F3 came to claim a byte identity that did not hold).

The two slots are the ``c:454`` pointer minis ``m:0x00`` and ``m:0x01``
(``ted_templates._ZERO_IDS_454``, the same pair ``normalize_record``
zeroes); ``normalize_record`` itself is NOT used, because it also zeroes
the ids, positions, rotations and mirrors section 5.5 compares raw. The
``c:4B0 m:0x06`` runtime slot is NOT masked: F3 measured the editor's
per-process noise in those two ``c:454`` payloads only.

Still UNVERIFIED against real editor bytes: P3-0a has not been run, so no
row of this shape has ever been recomputed against an editor-minted
artifact. A ``seed`` row whose staged bytes equal ``expected`` exactly
still PASSes on the byte comparison alone, and only then does
``recomputed`` keep slice C's exact key set; the section 5.5 report keys
are added when the tolerant comparison actually runs.

This module is a leaf like ``ted_build``: it imports the builder and never
the kernel CLI, performs no printing and takes no argparse namespace. The CLI
wrapper owns the flags, the report write and the exit routing.
"""
from __future__ import annotations

import hashlib
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import ted_build, ted_canvas, ted_objects, ted_populate, ted_stages, ted_templates
from .ted_canvas_evidence import (
    EvidenceError, FileRef, canonical_json_sha256, is_sha256,
)
from .ted_format import ChunkBody, MiniBody, TedParseError, parse

__all__ = [
    "MANIFEST_SCHEMA", "LEDGER_SCHEMA", "WAVES", "ROW_KINDS",
    "EvidenceError", "FileRef", "Row", "Manifest",
    "canonical_json_sha256", "is_sha256",
    "parse_manifest", "recompute_row", "build_ledger",
]

MANIFEST_SCHEMA = "ted-build-manifest/1"
LEDGER_SCHEMA = "ted-build-ledger/1"
# One wave today: the offline P3-0 rows of design section 5.5. The key exists
# so a later wave selects itself the way `canvas-evidence` selects C0/C1/C2.
WAVES = ("P3-0",)
ROW_KINDS = ("seed", "build")

_ROW_KEYS = {"id", "kind", "inputs", "expected"}
_OPTIONAL_ROW_KEYS = {"variant", "header"}
# A `seed` row's optional `header` object: manifest key -> (admitted JSON
# type, the `ted_skirmish.HEADER_SKIPPABLE` field it names). The manifest
# spells the fields the way the CLI flags do (`num-players`), not the way the
# kernel's keyword arguments do. `None` as the type means the key admits only
# JSON `null` -- `custom` is a clear-to-0, never a value.
_HEADER_KEYS = {
    "name": (str, "name"),
    "num-players": (int, "num_players"),
    "levels": (int, "levels"),
    "game-types": (str, "game_types"),
    "custom": (None, "custom"),
}
# The `inputs` roles each row kind admits (design section 6 names the shape,
# not the roles). A `build` row is driven by exactly one document: the
# `ted-build-plan/1` the builder runs.
_BUILD_ROLES = {"plan"}
# A `seed` row (design section 5.5's P3-0a) replays the offline space seed
# over one map: the base .ted, the template index and the layout, plus an
# optional extra-name file. These are checked in `recompute_row`, not in
# `parse_manifest` (see the module docstring).
_SEED_ROLES = {"map", "templates", "layout"}
_SEED_OPTIONAL_ROLES = {"names"}

# --- design section 5.5's comparison surface ---------------------------------
# The object list (clauses ii and iii) and the one site the design excludes
# because the editor rewrites it: the SPACE camera. A `seed` row is a space
# row by construction (`stage_space`), so the land camera `c:1/c:10C` is NOT
# excluded -- the narrowest reading of "non-camera".
_LIST_PATH = ted_objects.OBJECT_LIST_PATH          # c:1 / c:102 / c:1
_CAMERA_PATH = ted_canvas.SPACE_CAMERA_PATH        # c:1 / c:105
# Paths the walk must descend into rather than compare raw: the ancestors of
# the list and of the camera. Their size words are DERIVED from bodies this
# comparison does not assert byte-for-byte, so only their container bit and
# their child order are compared; every other node is raw bytes.
_DESCEND = frozenset(
    path[:i] for path in (_LIST_PATH, _CAMERA_PATH)
    for i in range(1, len(path)))
_CONTAINER_BIT = 0x80000000
# The two 8-byte editor pointer slots: `c:454 m:0x00` and `m:0x01`, taken from
# the module that owns them (`normalize_record` zeroes exactly this pair) so
# no offset is re-derived here. Design section 2's F3 quotes record offsets
# 18-23 and 28-33; those are the bytes that DIFFERED on the measured chain,
# inside the payload spans this mask locates structurally (18-25 and 28-35 on
# a record whose `c:454` is its first child).
_SLOT_CHUNK = 0x454
_SLOT_MINI_IDS = frozenset(ted_templates._ZERO_IDS_454)
_MINI_HEADER = 2                                   # mini id + length byte
_RECORD_TYPE = ted_templates.RECORD_TYPE           # 0x44C
_OBJECTID_MINI = 0x00                              # c:459 / c:4B0 m:0x00


def _error(error_class, where, message):
    return EvidenceError(error_class, f"{where}: {message}")


def _file_ref(value, where) -> FileRef:
    if (not isinstance(value, dict) or set(value) != {"path", "sha256"}
            or not isinstance(value["path"], str) or not value["path"]
            or not is_sha256(value["sha256"])):
        raise _error("invalid-manifest", where, "expects {path, sha256}")
    return FileRef(value["path"], value["sha256"])


@dataclass(frozen=True)
class Row:
    """One manifest row (design section 6).

    ``inputs`` maps a role name to a pinned file; ``variant`` names which
    variant of a ``build`` row's plan the ``expected`` bytes belong to and may
    be omitted when the plan expands to exactly one variant. ``header`` is a
    ``seed`` row's header pin (see the module docstring), already validated
    against the closed key set and carried verbatim so the report can echo it.
    """
    id: str
    kind: str
    inputs: dict
    expected: FileRef
    variant: str | None = None
    header: dict | None = None


def _header_pin(value, where) -> dict:
    """Validate a ``seed`` row's ``header`` object (``invalid-manifest``).

    Closed key set, one admitted JSON type per key plus ``null`` (= leave the
    field unwritten). Booleans are refused where an integer is wanted: JSON
    ``true`` is an ``int`` in Python and would silently write 1.
    """
    if not isinstance(value, dict) or not value:
        raise _error("invalid-manifest", where,
                     "must be a non-empty object of header field -> value "
                     "or null")
    unknown = sorted(set(value) - set(_HEADER_KEYS))
    if unknown:
        raise _error("invalid-manifest", where,
                     f"unknown field(s) {unknown}; admits "
                     f"{sorted(_HEADER_KEYS)}")
    for key in sorted(value):
        item = value[key]
        if item is None:
            continue
        wanted = _HEADER_KEYS[key][0]
        if wanted is None:
            raise _error("invalid-manifest", f"{where}.{key}",
                         "admits only null (leave the field unwritten); omit "
                         "the key to clear it to 0")
        if isinstance(item, bool) or not isinstance(item, wanted):
            raise _error("invalid-manifest", f"{where}.{key}",
                         f"must be null or a JSON {wanted.__name__}")
    return dict(value)


@dataclass(frozen=True)
class Manifest:
    wave: str
    rows: tuple
    raw: dict


def parse_manifest(doc: object) -> Manifest:
    """Validate a ``ted-build-manifest/1`` document (``invalid-manifest``)."""
    if not isinstance(doc, dict):
        raise _error("invalid-manifest", "manifest", "must be an object")
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise _error("invalid-manifest", "manifest.schema",
                     f"must be {MANIFEST_SCHEMA}")
    wave = doc.get("wave")
    if wave not in WAVES:
        raise _error("invalid-manifest", "manifest.wave",
                     f"must be one of {WAVES}")
    if set(doc) != {"schema", "wave", "rows"}:
        raise _error("invalid-manifest", "manifest",
                     "keys are schema, wave, rows")
    rows_doc = doc["rows"]
    if not isinstance(rows_doc, list) or not rows_doc:
        raise _error("invalid-manifest", "manifest.rows",
                     "must be a non-empty list")
    rows = []
    seen = set()
    for index, row in enumerate(rows_doc):
        where = f"rows[{index}]"
        if not isinstance(row, dict):
            raise _error("invalid-manifest", where, "must be an object")
        keys = set(row)
        if not _ROW_KEYS <= keys or keys - _ROW_KEYS - _OPTIONAL_ROW_KEYS:
            raise _error("invalid-manifest", where,
                         f"keys must be {sorted(_ROW_KEYS)} plus optional "
                         f"{sorted(_OPTIONAL_ROW_KEYS)}")
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
            raise _error("invalid-manifest", where, "id must be a unique string")
        seen.add(row["id"])
        if row["kind"] not in ROW_KINDS:
            raise _error("invalid-manifest", where,
                         f"kind must be one of {ROW_KINDS}")
        inputs_doc = row["inputs"]
        if not isinstance(inputs_doc, dict) or not inputs_doc:
            raise _error("invalid-manifest", f"{where}.inputs",
                         "must be a non-empty object of role -> {path, sha256}")
        inputs = {role: _file_ref(ref, f"{where}.inputs.{role}")
                  for role, ref in sorted(inputs_doc.items())}
        if row["kind"] == "build" and set(inputs) != _BUILD_ROLES:
            raise _error("invalid-manifest", f"{where}.inputs",
                         f"a build row's roles are {sorted(_BUILD_ROLES)}")
        variant = row.get("variant")
        if "variant" in row and (not isinstance(variant, str) or not variant):
            raise _error("invalid-manifest", f"{where}.variant",
                         "must be a non-empty string")
        header = None
        if "header" in row:
            if row["kind"] != "seed":
                raise _error("invalid-manifest", f"{where}.header",
                             "only a seed row pins header fields")
            header = _header_pin(row["header"], f"{where}.header")
        rows.append(Row(row["id"], row["kind"], inputs,
                        _file_ref(row["expected"], f"{where}.expected"),
                        variant, header))
    return Manifest(wave, tuple(rows), doc)


def _read(resolve: Callable[[str], Path], ref: FileRef, what: str):
    """Fail-closed: the named file must exist and hash to its pin."""
    try:
        raw = resolve(ref.path).read_bytes()
    except OSError as exc:
        return None, f"{what}: cannot read {ref.path}: {exc}"
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ref.sha256:
        return None, f"{what}: sha256 {digest} != pinned {ref.sha256}"
    return raw, None


def _staged_variant(row: Row, plan_path: Path, out: dict):
    """Run this row's plan under ``dry_run=True`` and return its staged bytes.

    Returns ``(staged_bytes, detail)``: the detail is the row's FAIL reason
    and is never an exception. Nothing is installed -- the builder's dry run
    writes no file, and the throwaway ``--out-dir`` is an empty temporary
    directory, so no pre-existing output can collide with the plan's names.
    """
    staged: dict = {}
    only = None if row.variant is None else [row.variant]
    try:
        with tempfile.TemporaryDirectory(prefix="ted-build-evidence-") as tmp:
            result = ted_build.run_build(
                plan_path, tmp, only=only, dry_run=True,
                staged_sink=staged.__setitem__)
    except ted_build.BuildError as exc:
        return None, f"build refused ({exc.error_class}): {exc}"
    variants = result.receipt["variants"]
    if row.variant is None and len(variants) != 1:
        return None, (f"the plan expands to {len(variants)} variants; name one "
                      "with the row's `variant` key")
    target = variants[0] if row.variant is None else next(
        entry for entry in variants if entry["id"] == row.variant)
    if any(entry["promoted"] for entry in variants):
        # Fail closed: an evidence row must promote nothing.
        return None, "the dry run promoted a variant"
    if target["error_class"] is not None:
        at = (f" at stage {target['error_stage']}"
              if target["error_stage"] else "")
        return None, (f"variant {target['id']} refused "
                      f"({target['error_class']}){at}: {target['message']}")
    out["variant"] = target["id"]
    out["stages"] = len(target["stages"])
    return staged[target["id"]], None


def _staged_seed(row: Row, resolve: Callable[[str], Path], out: dict):
    """Replay one ``seed`` row's offline space seed and return its staged
    bytes (design sections 5.1, 5.2 and 5.5's P3-0a).

    Returns ``(staged_bytes, detail)``: the detail is the row's FAIL reason
    and is never an exception. ``dry_run=True`` exempts the two section 5
    write flags, so the row runs while both are ``False``, and the kernel
    installs nothing.

    The row's ``header`` pin is split here into the seed's explicit values
    and its ``header_skip`` set; with no ``header`` key both are empty and
    the call is exactly the one slice C shipped.
    """
    roles = set(row.inputs)
    if not _SEED_ROLES <= roles or roles - _SEED_ROLES - _SEED_OPTIONAL_ROLES:
        return None, (f"a seed row's roles are {sorted(_SEED_ROLES)} plus "
                      f"optional {sorted(_SEED_OPTIONAL_ROLES)}, got "
                      f"{sorted(roles)}")
    if row.variant is not None:
        return None, "a seed row has no variants; drop the `variant` key"
    for role in sorted(roles):
        _raw, fault = _read(resolve, row.inputs[role], role)
        if fault:
            return None, fault
        out[f"{role}_sha256"] = row.inputs[role].sha256
    header = row.header or {}
    if row.header is not None:
        out["header"] = dict(row.header)
    header_skip = frozenset(
        _HEADER_KEYS[key][1] for key, value in header.items() if value is None)
    values = {_HEADER_KEYS[key][1]: value
              for key, value in header.items() if value is not None}
    names = row.inputs.get("names")
    try:
        input_bytes, arguments = ted_stages.load_skirmish_space_arguments(
            resolve(row.inputs["map"].path),
            resolve(row.inputs["templates"].path),
            resolve(row.inputs["layout"].path),
            None if names is None else resolve(names.path),
            header_skip=header_skip, **values)
    except (ted_populate.PlanError, ted_templates.TemplateIndexError) as exc:
        return None, f"seed inputs refused ({exc.error_class}): {exc}"
    except OSError as exc:
        return None, f"seed inputs: cannot read {exc}"
    result = ted_stages.stage_skirmish(input_bytes, arguments, dry_run=True)
    if result.staged_bytes is None:
        where = f" ({result.error_class})" if result.error_class else ""
        return None, f"seed refused{where}: {result.message}"
    out["teams"] = result.receipt["layout"]["teams"]
    out["records"] = result.receipt["layout"]["records"]
    return result.staged_bytes, None


def _show(path) -> str:
    return "/".join(f"c:{ident:#x}" for _tag, ident in path)


def _first_difference(left: bytes, right: bytes) -> int:
    """The first differing offset of two EQUAL-LENGTH byte strings."""
    return next(i for i in range(len(left)) if left[i] != right[i])


def _compare_raw(path, a, b, staged: bytes, expected: bytes):
    """One site, compared as RAW source bytes -- header word included."""
    span_a, span_b = a.src_span, b.src_span
    left = staged[span_a.offset:span_a.offset + span_a.length]
    right = expected[span_b.offset:span_b.offset + span_b.length]
    if len(left) != len(right):
        return (f"site {_show(path)}: {len(left)} bytes (recomputed) != "
                f"{len(right)} (expected)")
    if left != right:
        return (f"site {_show(path)}: bytes differ at site offset "
                f"{_first_difference(left, right)}")
    return None


def _objectid(record):
    """One record's objectid (``c:459/c:4B0 m:0x00``), or None."""
    minis = ted_templates.record_minis(record)
    if minis is None:
        return None
    for m in minis:
        if m.mini_id == _OBJECTID_MINI and len(m.payload) == 4:
            return struct.unpack("<I", m.payload)[0]
    return None


def _mask_record(data: bytes, record):
    """RAW record bytes with the TWO ``c:454`` pointer slots zeroed.

    Returns ``(masked, spans, fault)``. ``spans`` are ``(offset relative to
    the record, length)`` pairs; the caller compares them across the two
    sides, so a slot that moved or resized is a FAIL rather than a wider
    mask. A record that does not carry exactly the two slots is a FAIL too:
    nothing is masked on a guess.
    """
    start = record.src_span.offset
    raw = bytearray(data[start:start + record.src_span.length])
    spans = []
    if isinstance(record.body, ChunkBody):
        for child in record.body.children:
            if (child.type_id != _SLOT_CHUNK
                    or not isinstance(child.body, MiniBody)):
                continue
            for m in child.body.minis:
                if m.mini_id in _SLOT_MINI_IDS:
                    spans.append((m.src_span.offset + _MINI_HEADER - start,
                                  len(m.payload)))
    if len(spans) != len(_SLOT_MINI_IDS):
        return None, (), (f"expected {len(_SLOT_MINI_IDS)} c:454 pointer "
                          f"slots, found {len(spans)}")
    for offset, length in spans:
        raw[offset:offset + length] = b"\x00" * length
    return bytes(raw), tuple(spans), None


def _list_ids(node, side):
    """``(objectids in list order, fault)`` for one object list."""
    if not isinstance(node.body, ChunkBody):
        return None, f"the {side} object list is not chunk-framed"
    ids = []
    for index, child in enumerate(node.body.children):
        if child.type_id != _RECORD_TYPE:
            return None, (f"the {side} object list holds a non-record child "
                          f"c:{child.type_id:#x} at index {index}")
        objectid = _objectid(child)
        if objectid is None:
            return None, (f"the {side} object list record at index {index} "
                          "carries no u32 objectid")
        ids.append(objectid)
    return ids, None


def _compare_list(a, b, staged: bytes, expected: bytes, report: dict):
    """Design section 5.5 clauses ii and iii over the object list.

    The list's own size word is asserted RAW (bit 31 included, clause i);
    the records are paired by objectid and compared with the two pointer
    slots zeroed; the two orders are REPORTED and never asserted. The size
    word is checked LAST so that a record dropped, added or renumbered --
    which moves the derived word too -- reports the objectid fault that
    caused it rather than the word.
    """
    staged_ids, fault = _list_ids(a, "recomputed")
    if fault:
        return fault
    expected_ids, fault = _list_ids(b, "expected")
    if fault:
        return fault
    report["list_order_staged"] = list(staged_ids)
    report["list_order_expected"] = list(expected_ids)
    report["list_order_identical"] = staged_ids == expected_ids
    for side, ids in (("recomputed", staged_ids), ("expected", expected_ids)):
        repeated = next((i for i in ids if ids.count(i) > 1), None)
        if repeated is not None:
            return f"the {side} object list repeats objectid {repeated}"
    if set(staged_ids) != set(expected_ids):
        parts = []
        surplus = sorted(set(staged_ids) - set(expected_ids))
        missing = sorted(set(expected_ids) - set(staged_ids))
        if surplus:
            parts.append(f"{surplus} recomputed only")
        if missing:
            parts.append(f"{missing} expected only")
        return "object list: objectid(s) " + "; ".join(parts)
    report["records_paired"] = len(staged_ids)
    by_id = {
        "recomputed": dict(zip(staged_ids, a.body.children)),
        "expected": dict(zip(expected_ids, b.body.children)),
    }
    for objectid in staged_ids:
        masked_s, spans_s, fault = _mask_record(
            staged, by_id["recomputed"][objectid])
        if fault:
            return f"object {objectid} (recomputed): {fault}"
        masked_e, spans_e, fault = _mask_record(
            expected, by_id["expected"][objectid])
        if fault:
            return f"object {objectid} (expected): {fault}"
        if spans_s != spans_e:
            return (f"object {objectid}: the pointer slots sit at {spans_s} "
                    f"(recomputed) and {spans_e} (expected)")
        if len(masked_s) != len(masked_e):
            return (f"object {objectid}: {len(masked_s)} bytes (recomputed) "
                    f"!= {len(masked_e)} (expected)")
        if masked_s != masked_e:
            return (f"object {objectid}: bytes differ at record offset "
                    f"{_first_difference(masked_s, masked_e)}, outside the "
                    "two pointer slots")
    if a.raw_size_word != b.raw_size_word:
        return (f"object list size word {a.raw_size_word:#010x} (recomputed) "
                f"!= {b.raw_size_word:#010x} (expected), bit 31 included")
    return None


def _compare_node(path, a, b, staged: bytes, expected: bytes, report: dict):
    """One node pair at the same path; returns the FAIL detail or None."""
    if a.type_id != b.type_id:
        return (f"site {_show(path)}: type c:{a.type_id:#x} (recomputed) != "
                f"c:{b.type_id:#x} (expected)")
    if path == _CAMERA_PATH:
        return None  # excluded by design section 5.5: the editor rewrites it
    if path == _LIST_PATH:
        return _compare_list(a, b, staged, expected, report)
    if path in _DESCEND:
        if not (isinstance(a.body, ChunkBody)
                and isinstance(b.body, ChunkBody)):
            return (f"site {_show(path)}: the body is not chunk-framed on "
                    "both sides")
        if (a.raw_size_word ^ b.raw_size_word) & _CONTAINER_BIT:
            return f"site {_show(path)}: the size word's bit 31 differs"
        staged_children = [c.type_id for c in a.body.children]
        expected_children = [c.type_id for c in b.body.children]
        if staged_children != expected_children:
            return (f"site {_show(path)}: child order "
                    f"{[hex(i) for i in staged_children]} (recomputed) != "
                    f"{[hex(i) for i in expected_children]} (expected)")
        for child_a, child_b in zip(a.body.children, b.body.children):
            fault = _compare_node(path + (("c", child_a.type_id),),
                                  child_a, child_b, staged, expected, report)
            if fault:
                return fault
        return None
    return _compare_raw(path, a, b, staged, expected)


def _compare_seed(report: dict, staged: bytes, expected: bytes):
    """Design section 5.5's P3-0a comparison; the FAIL detail or None.

    Byte identity still PASSes on the bytes alone, and only then does
    ``recomputed`` keep the key set slice C shipped. Otherwise the tolerant
    walk runs and adds the section 5.5 report keys.
    """
    report["staged_sha256"] = hashlib.sha256(staged).hexdigest()
    if staged == expected:
        return None
    report["byte_identical"] = False
    trees = {}
    for side, raw in (("recomputed", staged), ("expected", expected)):
        try:
            trees[side] = parse(raw)
        except TedParseError as exc:
            return f"the {side} bytes do not parse: {exc}"
        lists = trees[side].find_all(_LIST_PATH)
        if len(lists) != 1:
            return (f"the {side} bytes carry {len(lists)} object lists at "
                    f"{_show(_LIST_PATH)}; expected exactly one")
    left, right = trees["recomputed"], trees["expected"]
    staged_roots = [root.type_id for root in left.roots]
    expected_roots = [root.type_id for root in right.roots]
    if staged_roots != expected_roots:
        return ("recomputed and expected root orders differ: "
                f"{[hex(i) for i in staged_roots]} != "
                f"{[hex(i) for i in expected_roots]}")
    if left.tail != right.tail:
        return "the bytes trailing the last root differ"
    for root_a, root_b in zip(left.roots, right.roots):
        fault = _compare_node((("c", root_a.type_id),), root_a, root_b,
                              staged, expected, report)
        if fault:
            return fault
    return None


def recompute_row(row: Row, resolve: Callable[[str], Path]) -> dict:
    """One report row, recomputed from bytes; never raises on an evidence
    fault (it becomes a FAIL row with a detail)."""
    out = {"id": row.id, "kind": row.kind, "verdict": "FAIL", "detail": None,
           "recomputed": {}}
    if row.kind == "seed":
        staged, fault = _staged_seed(row, resolve, out["recomputed"])
        if fault:
            out["detail"] = fault
            return out
        expected, fault = _read(resolve, row.expected, "expected")
        if fault:
            out["detail"] = fault
            return out
        out["recomputed"]["expected_sha256"] = row.expected.sha256
        out["detail"] = _compare_seed(out["recomputed"], staged, expected)
        if out["detail"] is None:
            out["verdict"] = "PASS"
        return out

    plan_ref = row.inputs["plan"]
    _plan_bytes, fault = _read(resolve, plan_ref, "plan")
    if fault:
        out["detail"] = fault
        return out
    expected, fault = _read(resolve, row.expected, "expected")
    if fault:
        out["detail"] = fault
        return out
    out["recomputed"]["plan_sha256"] = plan_ref.sha256
    out["recomputed"]["expected_sha256"] = row.expected.sha256

    staged, fault = _staged_variant(row, resolve(plan_ref.path),
                                    out["recomputed"])
    if fault:
        out["detail"] = fault
        return out
    out["recomputed"]["staged_sha256"] = hashlib.sha256(staged).hexdigest()
    if len(staged) != len(expected):
        out["detail"] = (f"length {len(staged)} (build) != {len(expected)} "
                         "(expected)")
        return out
    if staged != expected:
        first = next(i for i in range(len(staged)) if staged[i] != expected[i])
        out["recomputed"]["first_difference_offset"] = first
        out["detail"] = f"build and expected bytes differ at {first}"
        return out
    out["verdict"] = "PASS"
    return out


def build_ledger(manifest: Manifest, resolve: Callable[[str], Path]) -> dict:
    """The ``ted-build-ledger/1`` for one manifest."""
    rows = [recompute_row(row, resolve) for row in manifest.rows]
    return {
        "schema": LEDGER_SCHEMA,
        "wave": manifest.wave,
        "manifest_sha256": canonical_json_sha256(manifest.raw),
        "rows": rows,
        "verdict": "PASS" if all(r["verdict"] == "PASS" for r in rows) else "FAIL",
    }
