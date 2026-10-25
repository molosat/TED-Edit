"""Template-index load/validate/normalize.

Templates are editor-minted c:44C record bytes. They reference game
content and therefore live in the LOCAL artifact root, never the
repository; this module ships only the schema, loader, normalizer, and
harvest-pure helpers, and tests use synthetic ted_fixtures records.

The kernel grammar recognizes c:44C only beneath c:1/c:102/c:1, so
record bytes are parsed through a synthetic minimal wrapper that never
reaches synthesis output.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

from .crc import eaw_crc32
from .ted_format import (ChunkBody, MiniBody, MiniNode, RawBody, RelSpan, SrcSpan,
                         TedParseError, parse)

SCHEMA_ID = "ted-template-index/1"

# E2 evidence value (pattern: ted_edit.OBJECT_WRITES_VERIFIED): the exact
# editor build string the E2 minting pilot (2026-09-02, mint)
# proved synthesis against -- the safe ted-editor-mod binary, identified by
# its product version AND exe sha256 so a rebuilt or patched editor never
# matches. The loader refuses every index recorded against another build.
# Tests inject proven_build explicitly.
E2_PROVEN_EDITOR_BUILD = (
    "EAW Terrain Editor 1.6.1.8 sha256:"
    "5c7ba53e47059c95dd67ead673a091f07207c7e05f394d5b725efbf1eb10e04c")

# S1 evidence flag (phase 2A): flipped True on 2026-09-02 after the space
# mint pilot passed on the proven build (seven classes minted twice with
# byte-identical templates, seven replay forks and the transplant oracle)
# under the four spec-r24 rulings R1-R4 (a third runtime pointer slot
# c:4B8 m:0x03, marker load registration, the c:105 m:0x1F view cell,
# reversed list order on a fresh-process resave); report section
# "Phase 2A S1 - space mint pilot (2026-09-02)" in
# docs/the recorded test results. While False (tests monkeypatch it) the
# loader refuses every kind=space entry (invalid-template-index, check
# "kind") and ted_populate.preflight refuses kind-2 space headers
# (unsupported-kind).
S1_SPACE_TEMPLATES_VERIFIED = True

_TEMPLATE_KINDS = ("land", "space")

RECORD_TYPE = 0x44C
_CHUNK = struct.Struct("<II")
_CONTAINER_BIT = 0x80000000
_WRAPPER_HEADER_BYTES = 24  # three 8-byte synthetic container headers

_LIST_PATH = (("c", 0x01), ("c", 0x102), ("c", 0x01))
_RECORD_PATH = _LIST_PATH + (("c", RECORD_TYPE),)
_TRANSFORM_PATH = _RECORD_PATH + (("c", 0x459), ("c", 0x4B0))
_POINTER_454_PATH = _RECORD_PATH + (("c", 0x454),)

# Minis zeroed by harvest normalization: the 3.4 rewrite set
# (position, rotation, both mirrors, object id) plus the runtime
# pointer-slot minis. The type CRC (m:0x01) is NEVER zeroed.
_ZERO_IDS_4B0 = frozenset({0x00, 0x04, 0x05, 0x12, 0x15, 0x06})
_ZERO_IDS_454 = frozenset({0x00, 0x01})


class TemplateIndexError(Exception):
    """error class invalid-template-index (exit 2); ``check`` names the
    failed validation branch for messages and table-driven tests."""

    error_class = "invalid-template-index"

    def __init__(self, check: str, message: str) -> None:
        super().__init__(f"{check}: {message}")
        self.check = check


class NoTemplate(Exception):
    """error class no-template (exit 1): a well-formed index that simply
    lacks the requested class."""

    error_class = "no-template"

    def __init__(self, type_name: str) -> None:
        super().__init__(
            f"no template for {type_name}; mint one with the attended "
            "harvester (local evidence scripts; see the E2/S1 report "
            "sections)")
        self.type_name = type_name


@dataclass(frozen=True)
class Template:
    type_name: str       # canonical (uppercase)
    kind: str            # provenance metadata: "land" or "space" (mint-session kind)
    record_bytes: bytes  # normalized full c:44C subtree bytes (framed)
    # E3 bookkeeping field: the class's placement also appends a root
    # c:2/c:0B team entry (harvester-observed on the minting placement).
    team_entry: bool = False


@dataclass(frozen=True)
class TemplateIndex:
    editor_build: str
    templates: dict      # canonical name -> Template


def canonical_type_name(name: str) -> str:
    """The one canonicalization rule: validated type names are
    UPPERCASED before any CRC resolution or template lookup."""
    return name.upper()


def wrap_record(record_bytes: bytes) -> bytes:
    """Wrap framed c:44C bytes in the synthetic minimal c:1/c:102/c:1
    container the kernel grammar requires."""

    def frame(type_id, body):
        return _CHUNK.pack(type_id, len(body) | _CONTAINER_BIT) + body

    return frame(0x01, frame(0x102, frame(0x01, record_bytes)))


def parse_record(record_bytes: bytes):
    """Parse one framed c:44C subtree via the synthetic wrapper; returns
    (TedFile, record ChunkNode). The wrapper never reaches synthesis
    output — callers extract only the record node."""
    try:
        ted = parse(wrap_record(record_bytes))
    except TedParseError as exc:
        raise TemplateIndexError("record-parse", f"record does not parse: {exc}")
    if ted.tail or ted.degradations:
        raise TemplateIndexError(
            "record-parse", "record bytes carry tail or degraded bodies")
    lists = ted.find_all(_LIST_PATH)
    if len(lists) != 1 or not isinstance(lists[0].body, ChunkBody) \
            or len(lists[0].body.children) != 1:
        raise TemplateIndexError(
            "record-parse", "record bytes are not a single subtree")
    records = ted.find_all(_RECORD_PATH)
    if len(records) != 1:
        raise TemplateIndexError(
            "record-parse",
            f"expected exactly one c:44C subtree, found {len(records)}")
    return ted, records[0]


def record_minis(record):
    """The c:459/c:4B0 transform mini list of one c:44C record node, or
    None when that path is absent/malformed."""
    if not isinstance(record.body, ChunkBody):
        return None
    for child in record.body.children:
        if child.type_id == 0x459 and isinstance(child.body, ChunkBody):
            for inner in child.body.children:
                if inner.type_id == 0x4B0 and isinstance(inner.body, MiniBody):
                    return inner.body.minis
    return None


def _pointer_454_minis(record):
    """The c:454 pointer-slot mini list, or None when absent/malformed."""
    if not isinstance(record.body, ChunkBody):
        return None
    for child in record.body.children:
        if child.type_id == 0x454 and isinstance(child.body, MiniBody):
            return child.body.minis
    return None


# OBSERVED 2026-10-12: 8 shipped/editor-resaved pairs (7,122 records),
# plus unchanged editor round trips and in-game loading/play of upgraded
# records inserted through TED-Edit. The result still has to pass
# normalize_record and validate_template; this does not bypass any gate.
def upgrade_legacy_record(record_bytes: bytes) -> bytes:
    """Upgrade legacy fields in one framed c:44C record, preserving slots."""
    def fail(message):
        raise TemplateIndexError("legacy-upgrade", message)

    def tlvs(payload):
        minis = []
        offset = 0
        while offset < len(payload):
            if len(payload) - offset < 2:
                fail("truncated mini header")
            mini_id, size = payload[offset:offset + 2]
            end = offset + 2 + size
            if end > len(payload):
                fail("mini sizes do not tile payload")
            minis.append((mini_id, payload[offset + 2:end]))
            offset = end
        return minis

    def encode_minis(minis):
        return b"".join(bytes((mid, len(value))) + value
                        for mid, value in minis)

    def widen(value):
        if len(value) not in (4, 8):
            fail("pointer mini must contain 4 or 8 bytes")
        return value + b"\x00" * 4 if len(value) == 4 else value

    def raw_widen(payload, ids):
        if len(payload) < _CHUNK.size:
            fail("missing inner chunk header")
        type_id, size = _CHUNK.unpack_from(payload)
        if size != len(payload) - _CHUNK.size:
            fail("payload is not exactly one inner chunk")
        body = encode_minis([(mid, widen(value) if mid in ids else value)
                             for mid, value in tlvs(payload[8:])])
        return _CHUNK.pack(type_id, len(body)) + body

    def abilities(payload):
        entries = []
        offset = 0
        while offset < len(payload):
            if len(payload) - offset < _CHUNK.size:
                fail("truncated ability entry header")
            type_id, size = _CHUNK.unpack_from(payload, offset)
            end = offset + _CHUNK.size + size
            if type_id != 0 or end > len(payload):
                fail("ability entry type or size is invalid")
            minis = tlvs(payload[offset + 8:end])
            if not any(mid == 2 for mid, _ in minis):
                minis.append((2, b"\x00"))
            body = encode_minis(minis)
            entries.append(_CHUNK.pack(0, len(body)) + body)
            if len(entries) > 77:
                fail("ability sheet has more than 77 entries")
            offset = end
        padding = encode_minis([(1, b"NONE\x00"), (0, b"\x00"), (2, b"\x00")])
        entries.extend([_CHUNK.pack(0, len(padding)) + padding]
                       * (77 - len(entries)))
        return b"".join(entries)

    def visit(node):
        if isinstance(node.body, ChunkBody):
            for child in node.body.children:
                visit(child)
        elif isinstance(node.body, MiniBody):
            ids = ({0, 1} if node.type_id == 0x454 else
                   {6} if node.type_id == 0x4B0 else set())
            for mini in node.body.minis:
                if mini.mini_id in ids:
                    mini.payload = widen(mini.payload)
            if node.type_id == 0x4B0:
                defaults = ((0x33, b"\xff" * 4), (0x34, b"\x03"),
                            (0x35, b"\x00"), (0x36, b"\x00" * 4),
                            (0x37, b"\x00" * 4), (0x3B, b"\x00" * 4))
                have = {mini.mini_id for mini in node.body.minis}
                for mid, value in defaults:
                    if mid not in have:
                        node.body.minis.append(MiniNode(mid, value, RelSpan(0, 0)))
        elif isinstance(node.body, RawBody):
            if node.type_id in (0x476, 0x4B7):
                node.body.payload = raw_widen(
                    node.body.payload, {0, 1} if node.type_id == 0x476 else {3})
            elif node.type_id == 0x4BA:
                node.body.payload = abilities(node.body.payload)

    try:
        ted, record = parse_record(record_bytes)
    except TemplateIndexError as exc:
        raise TemplateIndexError("legacy-upgrade", str(exc)) from exc
    visit(record)
    return ted.to_bytes(use_cache=False)[_WRAPPER_HEADER_BYTES:]


def normalize_record(record_bytes: bytes) -> bytes:
    """Harvest-time normalization: zero the section-3.4 rewrite
    set and the runtime pointer slots on one c:44C record; every other
    byte is preserved. Returns the re-encoded framed record bytes."""
    ted, record = parse_record(record_bytes)
    minis = record_minis(record)
    if minis is None:
        raise TemplateIndexError(
            "rewrite-surface", "record lacks a c:459/c:4B0 transform body")
    for m in minis:
        if m.mini_id in _ZERO_IDS_4B0:
            m.payload = b"\x00" * len(m.payload)
    slots = _pointer_454_minis(record)
    if slots is None:
        raise TemplateIndexError(
            "pointer-slot", "record lacks a c:454 pointer-slot body")
    for m in slots:
        if m.mini_id in _ZERO_IDS_454:
            m.payload = b"\x00" * len(m.payload)
    return ted.to_bytes(use_cache=False)[_WRAPPER_HEADER_BYTES:]


# c:4B0 rewrite surface: (mini id, required payload length,
# must-be-zero, check name for a wrong length).
_4B0_SURFACE = (
    (0x00, 4, True, "rewrite-surface"),    # object id (normalized)
    (0x01, 4, False, "rewrite-surface"),   # type CRC (kept)
    (0x04, 12, True, "rewrite-surface"),   # position
    (0x05, 12, True, "rewrite-surface"),   # rotation
    (0x12, 12, True, "rewrite-surface"),   # rotation mirror
    (0x15, 12, True, "rewrite-surface"),   # position mirror
    (0x06, 8, True, "pointer-slot"),       # runtime pointer slot
)
_MODERN_MINIS = (0x36, 0x37, 0x3B)


def validate_template(ted, record, canonical_key, declared_kind,
                      declared_build, proven_build) -> None:
    """All per-template checks; raises TemplateIndexError
    naming the failed check."""
    if declared_kind not in _TEMPLATE_KINDS:
        raise TemplateIndexError(
            "kind", f"declared kind {declared_kind!r} is not land or space")
    if declared_kind == "space" and not S1_SPACE_TEMPLATES_VERIFIED:
        raise TemplateIndexError(
            "kind", "space entries are not verified until S1")
    if proven_build is None or declared_build != proven_build:
        raise TemplateIndexError(
            "editor-build",
            f"template build {declared_build!r} does not equal the E2-proven "
            f"build {proven_build!r}")
    transform = ted.find_all(_TRANSFORM_PATH)
    if len(transform) != 1 or not isinstance(transform[0].body, MiniBody):
        raise TemplateIndexError(
            "rewrite-surface",
            "expected exactly one c:459/c:4B0 transform mini body")
    minis = transform[0].body.minis
    for mini_id, size, must_zero, size_check in _4B0_SURFACE:
        matches = [m for m in minis if m.mini_id == mini_id]
        if len(matches) != 1:
            raise TemplateIndexError(
                "rewrite-surface",
                f"expected exactly one c:4B0 m:{mini_id:#04x}, "
                f"found {len(matches)}")
        payload = matches[0].payload
        if len(payload) != size:
            raise TemplateIndexError(
                size_check,
                f"c:4B0 m:{mini_id:#04x} payload is {len(payload)} bytes; "
                f"expected {size}")
        if must_zero and payload != b"\x00" * size:
            raise TemplateIndexError(
                "normalized-zero", f"c:4B0 m:{mini_id:#04x} is not zeroed")
    for mini_id in _MODERN_MINIS:
        if not any(m.mini_id == mini_id for m in minis):
            raise TemplateIndexError(
                "modern-mini",
                f"missing modern-record mini c:4B0 m:{mini_id:#04x}")
    slots = ted.find_all(_POINTER_454_PATH)
    if len(slots) != 1 or not isinstance(slots[0].body, MiniBody):
        raise TemplateIndexError(
            "pointer-slot", "expected exactly one c:454 pointer-slot body")
    for mini_id in sorted(_ZERO_IDS_454):
        matches = [m for m in slots[0].body.minis if m.mini_id == mini_id]
        if len(matches) != 1:
            raise TemplateIndexError(
                "pointer-slot",
                f"expected exactly one c:454 m:{mini_id:#04x}, "
                f"found {len(matches)}")
        if len(matches[0].payload) != 8:
            raise TemplateIndexError(
                "pointer-slot",
                f"c:454 m:{mini_id:#04x} payload is "
                f"{len(matches[0].payload)} bytes; expected 8")
        if matches[0].payload != b"\x00" * 8:
            raise TemplateIndexError(
                "normalized-zero", f"c:454 m:{mini_id:#04x} is not zeroed")
    crc_payload = next(m for m in minis if m.mini_id == 0x01).payload
    crc = struct.unpack("<I", crc_payload)[0]
    if crc != eaw_crc32(canonical_key):
        raise TemplateIndexError(
            "crc",
            f"m:0x01 CRC {crc:#010x} does not match canonical key "
            f"{canonical_key}")


def load_index(path, proven_build=None) -> TemplateIndex:
    """Load and fully validate a template index. ``proven_build`` overrides
    E2_PROVEN_EDITOR_BUILD (tests inject the piloted build; production
    passes None and refuses every index until E2 registers one)."""
    if proven_build is None:
        proven_build = E2_PROVEN_EDITOR_BUILD
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TemplateIndexError("json", f"cannot read index {path}: {exc}")
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_ID:
        raise TemplateIndexError("schema", f"index schema is not {SCHEMA_ID}")
    build = doc.get("editor_build")
    if not isinstance(build, str) or proven_build is None \
            or build != proven_build:
        raise TemplateIndexError(
            "editor-build",
            f"index editor_build {build!r} does not equal the E2-proven "
            f"build {proven_build!r}")
    entries = doc.get("templates")
    if not isinstance(entries, dict):
        raise TemplateIndexError("schema", "templates must be a JSON object")
    seen = set()
    for key in entries:
        if not isinstance(key, str) or not key or not key.isascii():
            raise TemplateIndexError("key-case", f"invalid template key {key!r}")
        canonical = canonical_type_name(key)
        if canonical in seen:
            raise TemplateIndexError(
                "key-collision",
                f"template keys collide after uppercasing: {key!r}")
        seen.add(canonical)
    templates = {}
    for key in entries:
        canonical = canonical_type_name(key)
        if key != canonical:
            raise TemplateIndexError(
                "key-case", f"template key {key!r} is not uppercase")
        entry = entries[key]
        if not isinstance(entry, dict):
            raise TemplateIndexError(
                "schema", f"template {key} must be an object")
        try:
            record = base64.b64decode(
                entry.get("record_b64") or "", validate=True)
        except (binascii.Error, TypeError, ValueError) as exc:
            raise TemplateIndexError("base64", f"template {key}: {exc}")
        if hashlib.sha256(record).hexdigest() != entry.get("sha256"):
            raise TemplateIndexError(
                "sha256", f"template {key}: sha256 mismatch")
        ted, node = parse_record(record)
        validate_template(ted, node, canonical, entry.get("kind"),
                          entry.get("editor_build"), proven_build)
        team_entry = entry.get("team_entry")
        if not isinstance(team_entry, bool):
            raise TemplateIndexError(
                "team-entry",
                f"template {key}: team_entry must be a JSON boolean (the "
                "E3 bookkeeping field every ted-template-index/1 entry "
                "declares)")
        templates[canonical] = Template(
            type_name=canonical, kind=entry["kind"], record_bytes=record,
            team_entry=team_entry)
    kinds = {template.kind for template in templates.values()}
    if len(kinds) > 1:
        raise TemplateIndexError("kind", "templates do not all share one kind")
    return TemplateIndex(editor_build=build, templates=templates)


def get_template(index: TemplateIndex, type_name: str) -> Template:
    """Canonical lookup; a well-formed index lacking the class raises
    NoTemplate (exit 1), naming the harvester."""
    canonical = canonical_type_name(type_name)
    try:
        return index.templates[canonical]
    except KeyError:
        raise NoTemplate(canonical)


def write_index(path, *, editor_build, session_id, kind, records,
                team_entries) -> None:
    """Serialize a ted-template-index/1 index. ``records`` maps canonical
    (uppercase) names to NORMALIZED framed record bytes; ``team_entries``
    names the classes whose minting placement appended a root c:2 team
    entry; ``kind`` is the mint session's map kind ("land" or "space",
    one session = one kind) and is written into every entry. The
    harvester writes indexes only to the local artifact root."""
    if kind not in _TEMPLATE_KINDS:
        raise ValueError(f"kind must be one of {_TEMPLATE_KINDS}, not {kind!r}")
    team = {canonical_type_name(name) for name in team_entries}
    doc = {
        "schema": SCHEMA_ID,
        "editor_build": editor_build,
        "session_id": session_id,
        "templates": {
            name: {
                "kind": kind,
                "editor_build": editor_build,
                "team_entry": name in team,
                "record_b64": base64.b64encode(data).decode("ascii"),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            for name, data in sorted(records.items())
        },
    }
    Path(path).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def extract_new_record(before_bytes: bytes, after_bytes: bytes) -> bytes:
    """Harvest attribution BY CONSTRUCTION: between the
    before-placement and after-placement saves the object list must grow
    by exactly one record. The new record is identified by its NEW
    objectid (byte comparison would false-positive on the editor's
    legitimate pointer-mini rewrites). Returns the new record's framed
    bytes sliced from the after-save."""
    try:
        before = parse(before_bytes)
        after = parse(after_bytes)
    except TedParseError as exc:
        raise TemplateIndexError("record-parse", f"save does not parse: {exc}")
    b_lists = before.find_all(_LIST_PATH)
    a_lists = after.find_all(_LIST_PATH)
    if len(b_lists) != 1 or len(a_lists) != 1:
        raise TemplateIndexError(
            "record-parse", "expected exactly one object list on each side")
    if not isinstance(b_lists[0].body, ChunkBody) \
            or not isinstance(a_lists[0].body, ChunkBody):
        raise TemplateIndexError(
            "record-parse", "object list body did not decode as chunks")
    b_children = b_lists[0].body.children
    a_children = a_lists[0].body.children
    if len(a_children) != len(b_children) + 1:
        raise TemplateIndexError(
            "record-parse",
            f"expected exactly one new record; before {len(b_children)}, "
            f"after {len(a_children)}")

    def objectid(node):
        minis = record_minis(node)
        if minis is None:
            return None
        matches = [m for m in minis if m.mini_id == 0x00]
        if len(matches) != 1 or len(matches[0].payload) != 4:
            return None
        return struct.unpack("<I", matches[0].payload)[0]

    before_ids = [objectid(c) for c in b_children]
    after_ids = [objectid(c) for c in a_children]
    if None in before_ids or None in after_ids:
        raise TemplateIndexError(
            "record-parse", "a record lacks a readable objectid (m:0x00)")
    new_ids = [oid for oid in after_ids if oid not in before_ids]
    if len(new_ids) != 1:
        raise TemplateIndexError(
            "record-parse",
            f"cannot attribute the new record: new ids {new_ids!r}")
    node = a_children[after_ids.index(new_ids[0])]
    if node.type_id != RECORD_TYPE:
        raise TemplateIndexError(
            "record-parse", f"new child is c:{node.type_id:X}, not c:44C")
    span = node.src_span
    return after_bytes[span.offset:span.offset + span.length]
