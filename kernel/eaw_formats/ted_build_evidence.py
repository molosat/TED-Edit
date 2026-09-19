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

NOT implemented: design section 5.5's tolerant P3-0a comparison -- pairing
records by objectid and zeroing the two editor pointer slots before
comparing (clauses ii and iii). A ``seed`` row compares STAGED against
``expected`` byte for byte, exactly as a ``build`` row does. That is the
fail-closed reading: an over-strict comparison FAILs loudly, where a
tolerant one could pass bytes it should not. A real-byte P3-0a replay
against an editor-minted artifact will therefore need that comparison
added (and its own design ruling) before it can PASS.

This module is a leaf like ``ted_build``: it imports the builder and never
the kernel CLI, performs no printing and takes no argparse namespace. The CLI
wrapper owns the flags, the report write and the exit routing.
"""
from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import ted_build, ted_populate, ted_stages, ted_templates
from .ted_canvas_evidence import (
    EvidenceError, FileRef, canonical_json_sha256, is_sha256,
)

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
_OPTIONAL_ROW_KEYS = {"variant"}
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
    be omitted when the plan expands to exactly one variant.
    """
    id: str
    kind: str
    inputs: dict
    expected: FileRef
    variant: str | None = None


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
        rows.append(Row(row["id"], row["kind"], inputs,
                        _file_ref(row["expected"], f"{where}.expected"),
                        variant))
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
    names = row.inputs.get("names")
    try:
        input_bytes, arguments = ted_stages.load_skirmish_space_arguments(
            resolve(row.inputs["map"].path),
            resolve(row.inputs["templates"].path),
            resolve(row.inputs["layout"].path),
            None if names is None else resolve(names.path))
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


def _compare(out: dict, staged: bytes, expected: bytes):
    """The shared byte comparison: length, then first differing offset."""
    out["recomputed"]["staged_sha256"] = hashlib.sha256(staged).hexdigest()
    if len(staged) != len(expected):
        return (f"length {len(staged)} (recomputed) != {len(expected)} "
                "(expected)")
    if staged != expected:
        first = next(i for i in range(len(staged)) if staged[i] != expected[i])
        out["recomputed"]["first_difference_offset"] = first
        return f"recomputed and expected bytes differ at {first}"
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
        out["detail"] = _compare(out, staged, expected)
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
