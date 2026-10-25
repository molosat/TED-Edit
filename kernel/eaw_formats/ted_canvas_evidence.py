"""Canvas evidence harness (phase 2B slice 6 design section 7): the
`ted-canvas-manifest/1` schema and the `ted-canvas-ledger/1` recomputation
for the C0 (offline replay), C1 (editor survival) and C2 (game load) waves.

Pure data-boundary logic: the caller supplies every byte; every row is
recomputed from the bytes it names and fails closed on a missing file or a
sha mismatch. The T1/T2 `_WaveKind` machinery of the terrain verbs is not
reused (it assumes a plan and a pristine map).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from . import ted_canvas
from .ted_format import MiniBody, RawBody, TedParseError, mini_span, parse

MANIFEST_SCHEMA = "ted-canvas-manifest/1"
LEDGER_SCHEMA = "ted-canvas-ledger/1"
PINS_SCHEMA = "ted-canvas-pins/1"
WAVES = ("C0", "C1", "C2")
_ROW_KEYS_COMMON = {"id", "kind", "mode", "light", "template"}
_ROW_KEYS = {
    "C0": _ROW_KEYS_COMMON | {"editor_product", "noise_mask"},
    "C1": _ROW_KEYS_COMMON | {"staged", "resaved"},
    "C2": _ROW_KEYS_COMMON | {"staged", "frames", "outcome", "attested_by", "date"},
}


class EvidenceError(ValueError):
    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def canonical_json_sha256(value: object) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FileRef:
    path: str
    sha256: str


@dataclass(frozen=True)
class Row:
    id: str
    kind: str
    mode: str
    light: str
    template: FileRef
    dims: str | None
    extent: str | None
    fields: dict
    rim: str = "keep"     # optional manifest key on C1/C2 rows; C0 replays the editor law


@dataclass(frozen=True)
class Manifest:
    wave: str
    rows: tuple
    raw: dict


def _error(error_class, where, message):
    return EvidenceError(error_class, f"{where}: {message}")


def _file_ref(value, where) -> FileRef:
    if (not isinstance(value, dict) or set(value) != {"path", "sha256"}
            or not isinstance(value["path"], str) or not value["path"]
            or not is_sha256(value["sha256"])):
        raise _error("invalid-manifest", where, "expects {path, sha256}")
    return FileRef(value["path"], value["sha256"])


def parse_manifest(doc: object) -> Manifest:
    if not isinstance(doc, dict):
        raise _error("invalid-manifest", "manifest", "must be an object")
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise _error("invalid-manifest", "manifest.schema", f"must be {MANIFEST_SCHEMA}")
    wave = doc.get("wave")
    if wave not in WAVES:
        raise _error("invalid-manifest", "manifest.wave", f"must be one of {WAVES}")
    if set(doc) != {"schema", "wave", "rows"}:
        raise _error("invalid-manifest", "manifest", "keys are schema, wave, rows")
    rows_doc = doc["rows"]
    if not isinstance(rows_doc, list) or not rows_doc:
        raise _error("invalid-manifest", "manifest.rows", "must be a non-empty list")
    rows = []
    seen = set()
    for index, row in enumerate(rows_doc):
        where = f"rows[{index}]"
        if not isinstance(row, dict):
            raise _error("invalid-manifest", where, "must be an object")
        keys = set(row)
        dims_keys = keys & {"dims", "extent"}
        if len(dims_keys) != 1:
            raise _error("invalid-manifest", where, "exactly one of dims or extent")
        rim = row.get("rim", "keep")
        if "rim" in row and (wave == "C0" or rim not in ("clear", "keep")):
            raise _error("invalid-manifest", where,
                         "rim is 'clear' or 'keep', on C1/C2 rows only")
        if keys - dims_keys - {"rim"} != _ROW_KEYS[wave]:
            raise _error("invalid-manifest", where,
                         f"keys must be {sorted(_ROW_KEYS[wave] | {'dims|extent'})}")
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
            raise _error("invalid-manifest", where, "id must be a unique string")
        seen.add(row["id"])
        if row["kind"] not in ("land", "space"):
            raise _error("invalid-manifest", where, "kind must be land or space")
        if row["mode"] not in ("new", "grow"):
            raise _error("invalid-manifest", where, "mode must be new or grow")
        if row["light"] not in ("ff", "replay"):
            raise _error("invalid-manifest", where, "light must be ff or replay")
        if (row["kind"] == "land") != ("dims" in row):
            raise _error("invalid-manifest", where, "land rows carry dims, space rows extent")
        dims = row.get("dims")
        extent = row.get("extent")
        for label, value in (("dims", dims), ("extent", extent)):
            if value is not None:
                ted_canvas.parse_pair(value, label)
        template = _file_ref(row["template"], f"{where}.template")
        fields = {}
        if wave == "C0":
            fields["editor_product"] = _file_ref(row["editor_product"], f"{where}.editor_product")
            mask = row["noise_mask"]
            if not isinstance(mask, list):
                raise _error("invalid-manifest", f"{where}.noise_mask", "must be a list")
            for j, entry in enumerate(mask):
                mwhere = f"{where}.noise_mask[{j}]"
                if (not isinstance(entry, dict) or not isinstance(entry.get("path"), str)
                        or not isinstance(entry.get("reason"), str) or not entry["reason"]):
                    raise _error("invalid-manifest", mwhere, "expects path, reason and mini|offset")
                has_mini = "mini" in entry
                has_off = "offset" in entry
                if has_mini == has_off:
                    raise _error("invalid-manifest", mwhere, "exactly one of mini or offset")
                if has_mini and not isinstance(entry["mini"], str):
                    raise _error("invalid-manifest", mwhere, "mini must be a hex string")
                if has_off and not (isinstance(entry["offset"], int)
                                    and isinstance(entry.get("length"), int)
                                    and entry["offset"] >= 0 and entry["length"] > 0):
                    raise _error("invalid-manifest", mwhere, "offset needs a positive length")
            fields["noise_mask"] = tuple(mask)
        elif wave == "C1":
            fields["staged"] = _file_ref(row["staged"], f"{where}.staged")
            fields["resaved"] = _file_ref(row["resaved"], f"{where}.resaved")
        else:
            fields["staged"] = _file_ref(row["staged"], f"{where}.staged")
            frames = row["frames"]
            if not isinstance(frames, list) or not frames:
                raise _error("invalid-manifest", f"{where}.frames", "must be a non-empty list")
            fields["frames"] = tuple(
                _file_ref(f, f"{where}.frames[{j}]") for j, f in enumerate(frames))
            if row["outcome"] not in ("PASS", "FAIL"):
                raise _error("invalid-manifest", f"{where}.outcome", "must be PASS or FAIL")
            for key in ("attested_by", "date"):
                if not isinstance(row[key], str) or not row[key]:
                    raise _error("invalid-manifest", f"{where}.{key}", "must be a non-empty string")
            fields.update(outcome=row["outcome"], attested_by=row["attested_by"],
                          date=row["date"])
        rows.append(Row(row["id"], row["kind"], row["mode"], row["light"], template,
                        dims, extent, fields, rim))
    return Manifest(wave, tuple(rows), doc)


def _parse_path_label(text: str):
    parts = []
    for piece in text.split("/"):
        if not piece.startswith("c:"):
            raise EvidenceError("invalid-manifest", f"noise mask path {text!r} is not c:… form")
        parts.append(("c", int(piece[2:], 16)))
    return tuple(parts)


def _masked(raw: bytes, mask) -> bytes:
    """Zero the masked sites of *raw* (a mini payload or a raw window)."""
    out = bytearray(raw)
    if not mask:
        return bytes(out)
    ted = parse(raw)
    for entry in mask:
        nodes = ted.find_all(_parse_path_label(entry["path"]))
        if len(nodes) != 1:
            raise EvidenceError(
                "mask-unresolved", f"noise mask {entry['path']} is not unique")
        node = nodes[0]
        if "mini" in entry:
            if not isinstance(node.body, MiniBody):
                raise EvidenceError("mask-unresolved", f"{entry['path']} is not a mini body")
            mini_id = int(entry["mini"], 16)
            hits = [m for m in node.body.minis if m.mini_id == mini_id]
            if len(hits) != 1:
                raise EvidenceError(
                    "mask-unresolved", f"{entry['path']} m:{entry['mini']} is not unique")
            start = mini_span(node, hits[0]).offset + 2
            out[start:start + len(hits[0].payload)] = b"\x00" * len(hits[0].payload)
        else:
            if not isinstance(node.body, RawBody):
                raise EvidenceError("mask-unresolved", f"{entry['path']} is not raw")
            start = node.src_span.offset + 8 + entry["offset"]
            end = start + entry["length"]
            if end > node.src_span.offset + node.src_span.length:
                raise EvidenceError("mask-unresolved", f"{entry['path']} window overruns")
            out[start:end] = b"\x00" * entry["length"]
    return bytes(out)


def row_rim(row) -> str:
    """Evidence rows replay the EDITOR's bytes (rim kept in place) unless the
    row says otherwise (``"rim": "clear"`` on a C1/C2 manifest row)."""
    return row.rim


def _row_mint(row: Row, template_bytes: bytes):
    ted = ted_canvas.oracle_identity_gate(template_bytes)
    facts = ted_canvas.validate_template(ted, row.kind, row.mode, raw=template_bytes)
    if row.kind == "land":
        dims, _patches = ted_canvas.plan_land_dims(None, row.dims, row.mode, facts,
                                                   allow_large=True)
        return ted_canvas.mint_canvas(
            template_bytes, mode=row.mode, kind="land", dims=dims,
            light=row.light, facts=facts, ted=ted, rim=row_rim(row))
    extent = ted_canvas.plan_space_extent(row.extent)
    return ted_canvas.mint_canvas(
        template_bytes, mode="new", kind="space", extent=extent,
        light=row.light, facts=facts, ted=ted, rim=row_rim(row))


def _read(reader: Callable[[str], bytes], ref: FileRef, what: str):
    try:
        raw = reader(ref.path)
    except OSError as exc:
        return None, f"{what}: cannot read {ref.path}: {exc}"
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ref.sha256:
        return None, f"{what}: sha256 {digest} != pinned {ref.sha256}"
    return raw, None


def recompute_row(wave: str, row: Row, reader: Callable[[str], bytes]) -> dict:
    """One report row, recomputed from bytes; never raises on evidence
    faults (they become FAIL rows with a detail)."""
    out = {"id": row.id, "kind": row.kind, "mode": row.mode, "light": row.light,
           "verdict": "FAIL", "detail": None, "recomputed": {}}
    template, fault = _read(reader, row.template, "template")
    if fault:
        out["detail"] = fault
        return out
    try:
        if wave == "C0":
            product, fault = _read(reader, row.fields["editor_product"], "editor product")
            if fault:
                out["detail"] = fault
                return out
            result = _row_mint(row, template)
            staged = result.staged_bytes
            out["recomputed"]["staged_sha256"] = hashlib.sha256(staged).hexdigest()
            out["recomputed"]["mask_sites"] = len(row.fields["noise_mask"])
            if len(staged) != len(product):
                out["detail"] = (f"length {len(staged)} (mint) != {len(product)} "
                                 "(editor product)")
                return out
            a = _masked(staged, row.fields["noise_mask"])
            b = _masked(product, row.fields["noise_mask"])
            if a != b:
                first = next(i for i in range(len(a)) if a[i] != b[i])
                out["recomputed"]["first_difference_offset"] = first
                out["detail"] = f"mint and editor product differ outside the mask at {first}"
                return out
            out["verdict"] = "PASS"
        elif wave == "C1":
            staged, fault = _read(reader, row.fields["staged"], "staged")
            if fault:
                out["detail"] = fault
                return out
            resaved, fault = _read(reader, row.fields["resaved"], "resaved")
            if fault:
                out["detail"] = fault
                return out
            result = _row_mint(row, template)
            if result.staged_bytes != staged:
                out["detail"] = "the staged file is not this template's mint at these dims"
                return out
            out["recomputed"]["editor_changes"] = ted_canvas.canvas_survival_check(
                staged, resaved)
            out["verdict"] = "PASS"
        else:
            staged, fault = _read(reader, row.fields["staged"], "staged")
            if fault:
                out["detail"] = fault
                return out
            if row.light != "ff":
                out["detail"] = "C2 loads --light ff canvases only"
                return out
            result = _row_mint(row, template)
            if result.staged_bytes != staged:
                out["detail"] = "the staged file is not this template's mint at these dims"
                return out
            for frame in row.fields["frames"]:
                _raw, fault = _read(reader, frame, "frame")
                if fault:
                    out["detail"] = fault
                    return out
            out["recomputed"]["frames"] = len(row.fields["frames"])
            out["recomputed"]["attested_by"] = row.fields["attested_by"]
            out["recomputed"]["date"] = row.fields["date"]
            out["verdict"] = row.fields["outcome"]
            if out["verdict"] == "FAIL":
                out["detail"] = "owner-recorded FAIL"
    except (ted_canvas.CanvasRefusal, EvidenceError) as exc:
        out["detail"] = f"{exc.error_class}: {exc}"
    except TedParseError as exc:
        out["detail"] = f"unparseable bytes: {exc}"
    return out


def build_ledger(manifest: Manifest, reader: Callable[[str], bytes]) -> dict:
    rows = [recompute_row(manifest.wave, row, reader) for row in manifest.rows]
    return {
        "schema": LEDGER_SCHEMA,
        "wave": manifest.wave,
        "manifest_sha256": canonical_json_sha256(manifest.raw),
        "rows": rows,
        "verdict": "PASS" if all(r["verdict"] == "PASS" for r in rows) else "FAIL",
    }


def template_pin(pins: dict, sha256: str, length: int, raw: bytes | None = None) -> bool:
    """Whether a template is pinned: a full-sha entry; a prefix entry whose
    byte length also matches (the 2026-09-03 New Land capture); or, given
    the bytes, a masked entry whose sha of the bytes with its mask windows
    zeroed matches (the New Space template: its `c:105` 0x27 view cell
    varies per editor process, C1-0 (c))."""
    if pins.get("schema") != PINS_SCHEMA:
        return False
    for entry in pins.get("templates", ()):
        if not isinstance(entry, dict):
            continue
        if entry.get("sha256") == sha256:
            return True
        prefix = entry.get("sha256_prefix")
        if (isinstance(prefix, str) and prefix and sha256.startswith(prefix)
                and entry.get("bytes") == length):
            return True
        masked = entry.get("sha256_masked")
        if (raw is not None and isinstance(masked, str) and entry.get("bytes") == length
                and isinstance(entry.get("mask"), list)):
            try:
                if hashlib.sha256(_masked(raw, entry["mask"])).hexdigest() == masked:
                    return True
            except (EvidenceError, TedParseError):
                continue
    return False
