"""Passability writes (phase 2B slice 4): the c:1/c:10A grid reader and
snapshot-checked writer, the code grammar, the paint/replace kernel, and
the registry and editor-survival gates. Storage is TRANSPOSED relative to
the heightfield: p = ix * height + iy."""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from typing import Sequence

from eaw_formats.ted_format import (
    ChunkNode, CopyOnWrite, RawBody, TedFile, TedParseError, parse, parse_reusing)
from eaw_formats.ted_populate import PlanError, PopulateRefusal
from eaw_formats.ted_sculpt import (
    CircleRegion, RectRegion, Region, _validate_region, rasterize_region,
    reject_constant)
from eaw_formats.ted_terrain import HeightGrid, TerrainRefusal, read_height_grid, restaged

__all__ = [
    "PASSABILITY_PATH", "KNOWN_CODES", "LEGACY_CODE", "PRESERVED_CODES",
    "PassabilityGrid", "storage_index", "transpose_index",
    "read_passability_grid", "write_passability_grid", "payload_bytes",
    "resolve_code", "resolve_model_code", "MODEL_CODE_NAMES", "LEGACY_NAME",
    "LEGACY_NAME_ALIAS",
    "Operation", "PassabilityPlan", "validate_operation",
    "validate_plan", "load_plan", "OperationResult", "PassabilityResult",
    "apply_operations", "registry_gate", "PassabilityEditorSummary",
    "passability_survival_check",
    "RectRegion", "CircleRegion", "rasterize_region",
    "codes_registry_gate", "passability_readable",
]

PASSABILITY_PATH = (("c", 0x01), ("c", 0x10A))
KNOWN_CODES = {0x001: "Clear", 0x002: "Steep", 0x020: "Water",
               0x080: "InfantryOnly", 0x100: "Impassable"}
LEGACY_CODE = 0x004
# OBSERVED 2026-09-22: Petroglyph's name for 0x004 is "Obstacle" -- "EAW
# Terrain Editor.exe" (x64, VERSIONINFO 1.6.1.8, linked 2024-10-21) registers
# the whole CellPassabilityType name/value list in one function at VA
# 0x14050EC40. "Legacy" was this repository's placeholder for the unknown name
# and stays accepted as an alias (documents authored before 2026-09-22).
LEGACY_NAME = "Obstacle"
LEGACY_NAME_ALIAS = "Legacy"
PRESERVED_CODES = frozenset(KNOWN_CODES) | {LEGACY_CODE}
# Names for the movement MODEL only (a superset of KNOWN_CODES with the
# archive-only 0x4). That code is measured-BLOCKED for ground infantry and
# ground vehicles (probe + pristine control, 2026-09-21) so a manifest MODEL
# may name it, but it is NOT a KNOWN_CODE: no plan may paint it and
# resolve_code still rejects it (see resolve_model_code).
MODEL_CODE_NAMES = {**KNOWN_CODES, LEGACY_CODE: LEGACY_NAME}
_CHUNK_LABEL = "passability chunk (c:1/c:10A)"


@dataclass(frozen=True)
class PassabilityGrid:
    width: int
    height: int
    codes: tuple[int, ...]   # storage order: codes[ix * height + iy]


def storage_index(grid: PassabilityGrid, ix: int, iy: int) -> int:
    return ix * grid.height + iy


def transpose_index(width: int, height: int, h: int) -> int:
    """Heightfield sample index h = iy*width + ix -> passability index."""
    return (h % width) * height + (h // width)


def _sole_passability_node(ted: TedFile):
    nodes = ted.find_all(PASSABILITY_PATH)
    if (len(nodes) != 1 or not isinstance(nodes[0], ChunkNode)
            or not isinstance(nodes[0].body, RawBody)):
        raise TerrainRefusal(
            "structure-ambiguous", f"expected exactly one raw {_CHUNK_LABEL}")
    return nodes[0]


def read_passability_grid(ted: TedFile, grid: HeightGrid) -> PassabilityGrid:
    node = _sole_passability_node(ted)
    payload = node.body.payload
    expected = grid.width * grid.height * 4
    if len(payload) != expected:
        raise TerrainRefusal(
            "structure-ambiguous",
            f"passability payload is {len(payload)} bytes; expected {expected}")
    codes = struct.unpack(f"<{grid.width * grid.height}I", payload)
    return PassabilityGrid(width=grid.width, height=grid.height, codes=tuple(codes))


def payload_bytes(grid: PassabilityGrid) -> bytes:
    return struct.pack(f"<{len(grid.codes)}I", *grid.codes)


def write_passability_grid(
        ted: TedFile, grid: PassabilityGrid, new_codes: Sequence[int], *,
        restage_from: bytes | None = None) -> TedFile:
    """Stage a whole passability plane (storage order).

    Returns a new tree that shares every node off the c:1/c:10A path with
    ``ted``; ``ted`` itself is never modified. A caller that edits the
    result anywhere else must copy those nodes first (CopyOnWrite).
    ``restage_from``, the bytes ``ted`` is the sealed parse of, makes the
    result carry its bytes when it can (``ted_terrain.restaged``).
    """
    expected_length = grid.width * grid.height
    if len(new_codes) != expected_length:
        raise TerrainRefusal(
            "invalid-passability-plane",
            f"passability plane has {len(new_codes)} entries; expected {expected_length}")
    for value in new_codes:
        if type(value) is not int or value not in PRESERVED_CODES:
            raise TerrainRefusal(
                "invalid-passability-code",
                "passability plane entries must be one of the preserved codes "
                "0x1, 0x2, 0x4, 0x20, 0x80, 0x100")
    target = read_passability_grid(ted, read_height_grid(ted))
    if target != grid:
        raise TerrainRefusal(
            "passability-snapshot-mismatch",
            "target passability grid does not match the supplied snapshot")
    private = CopyOnWrite(ted)
    private.own_all(PASSABILITY_PATH)
    out = private.tree
    node = _sole_passability_node(out)
    assert private.owns(node)
    node.body = RawBody(struct.pack(f"<{expected_length}I", *new_codes))
    if restage_from is not None:
        return restaged(private, restage_from)
    return out


_NAME_TO_CODE = {name.lower(): value for value, name in KNOWN_CODES.items()}
_MODEL_NAME_TO_CODE = {name.lower(): value for value, name in MODEL_CODE_NAMES.items()}
_MODEL_NAME_TO_CODE[LEGACY_NAME_ALIAS.lower()] = LEGACY_CODE   # pre-2026-09-22 spelling
_ROOT_KEYS = frozenset({"operations"})
_PAINT_KEYS = frozenset({"op", "region", "code"})
_REPLACE_KEYS = frozenset({"op", "region", "code", "from"})
_OP_NAMES = frozenset({"paint", "replace"})


def _invalid(message: str) -> PlanError:
    return PlanError("invalid-plan", message)


def resolve_code(value: object, where: str) -> int:
    """A code reference: one of the five names (case-insensitive, stripped)
    or one of the five exact values. Everything else is invalid-plan."""
    if isinstance(value, bool):
        pass
    elif isinstance(value, int) and value in KNOWN_CODES:
        return value
    elif isinstance(value, str) and value.strip().lower() in _NAME_TO_CODE:
        return _NAME_TO_CODE[value.strip().lower()]
    raise _invalid(
        f"{where} must be one of Clear, Steep, Water, InfantryOnly, Impassable "
        "(case-insensitive) or its value (1, 2, 32, 128, 256)")


def resolve_model_code(value: object, where: str) -> int:
    """A movement-MODEL code reference: the five plan codes plus the
    archive-only 0x4 ("Obstacle", the legacy alias "Legacy", or 4), which is
    measured-blocked for the ground locomotors but is NOT authorable --
    resolve_code still rejects it, so no plan and no kernel CLI verb can paint
    0x4. Used only for a manifest model's blocked/passable lists
    (ted_movement_evidence.parse_model)."""
    if isinstance(value, bool):
        pass
    elif isinstance(value, int) and value in MODEL_CODE_NAMES:
        return value
    elif isinstance(value, str) and value.strip().lower() in _MODEL_NAME_TO_CODE:
        return _MODEL_NAME_TO_CODE[value.strip().lower()]
    raise _invalid(
        f"{where} must be one of Clear, Steep, Water, InfantryOnly, Impassable, "
        "Obstacle (alias Legacy; case-insensitive) or its value "
        "(1, 2, 32, 128, 256, 4)")


@dataclass(frozen=True)
class Operation:
    op: str
    region: Region
    code: int
    code_ref: int | str
    from_code: int | None
    from_ref: int | str | None


@dataclass(frozen=True)
class PassabilityPlan:
    operations: tuple[Operation, ...]


def validate_operation(operation_doc: object, where: str) -> Operation:
    if not isinstance(operation_doc, dict):
        raise _invalid(f"{where} must be a JSON object")
    op = operation_doc.get("op")
    if not isinstance(op, str) or op not in _OP_NAMES:
        raise _invalid(f"{where}.op must be 'paint' or 'replace'")
    expected = _PAINT_KEYS if op == "paint" else _REPLACE_KEYS
    if set(operation_doc) != expected:
        raise _invalid(
            f"{where} with op {op!r} must contain exactly "
            f"{sorted(expected)} ('from' only on replace)")
    region = _validate_region(operation_doc["region"], where)
    code = resolve_code(operation_doc["code"], f"{where}.code")
    from_code = from_ref = None
    if op == "replace":
        from_ref = operation_doc["from"]
        from_code = resolve_code(from_ref, f"{where}.from")
        if from_code == code:
            raise _invalid(f"{where}: replace from and code must differ")
    return Operation(op=op, region=region, code=code, code_ref=operation_doc["code"],
                     from_code=from_code, from_ref=from_ref)


def validate_plan(doc: object) -> PassabilityPlan:
    if not isinstance(doc, dict):
        raise _invalid("plan must be a JSON object")
    if set(doc) != _ROOT_KEYS:
        raise _invalid("plan must contain exactly the key 'operations'")
    operations_doc = doc["operations"]
    if not isinstance(operations_doc, list):
        raise _invalid("plan.operations must be a JSON array")
    if not operations_doc:
        raise _invalid("plan.operations must be non-empty")
    return PassabilityPlan(operations=tuple(
        validate_operation(d, f"operations[{i}]") for i, d in enumerate(operations_doc)))


def load_plan(path) -> PassabilityPlan:
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle, parse_constant=reject_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, PlanError) as exc:
        raise _invalid(f"could not load passability plan: {exc}") from exc
    return validate_plan(doc)


@dataclass(frozen=True)
class OperationResult:
    op: str
    region: Region
    code: int
    from_code: int | None
    cells_selected: int
    cells_changed: int


@dataclass(frozen=True)
class PassabilityResult:
    new_codes: tuple[int, ...]
    selected: frozenset[int]
    cells_selected: int
    cells_changed: int
    cells_already_target: int
    codes_written: tuple[int, ...]
    operations: tuple[OperationResult, ...]


def apply_operations(hgrid: HeightGrid, pgrid: PassabilityGrid,
                     plan: PassabilityPlan) -> PassabilityResult:
    """Apply *plan* in order on the storage-order plane."""
    working = list(pgrid.codes)
    selected: set[int] = set()
    written: set[int] = set()
    results = []
    for operation in plan.operations:
        samples = rasterize_region(hgrid, operation.region)
        selection = frozenset(
            transpose_index(hgrid.width, hgrid.height, h) for h in samples)
        if operation.op == "replace":
            selection = frozenset(p for p in selection if working[p] == operation.from_code)
        changed = 0
        for p in selection:
            if working[p] != operation.code:
                working[p] = operation.code
                changed += 1
        selected.update(selection)
        if changed:
            written.add(operation.code)
        results.append(OperationResult(
            op=operation.op, region=operation.region, code=operation.code,
            from_code=operation.from_code, cells_selected=len(selection),
            cells_changed=changed))
    new_codes = tuple(working)
    cells_changed = sum(a != b for a, b in zip(pgrid.codes, new_codes))
    return PassabilityResult(
        new_codes=new_codes, selected=frozenset(selected),
        cells_selected=len(selected), cells_changed=cells_changed,
        cells_already_target=len(selected) - cells_changed,
        codes_written=tuple(sorted(written)), operations=tuple(results))


def _read_grids(raw: bytes, label: str, error_class: str, tree=None):
    """Parse *raw* (or reuse ``tree``, its parse) and read its heightfield
    and passability grids; any parse or terrain refusal becomes
    PopulateRefusal(error_class) naming *label* so the receipt says which
    buffer failed."""
    try:
        ted = parse_reusing(raw, tree)
        hgrid = read_height_grid(ted)
        pgrid = read_passability_grid(ted, hgrid)
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            error_class, f"could not read {label} map: {exc}") from exc
    return hgrid, pgrid


def _dims_clause(original_grid: HeightGrid, staged_grid: HeightGrid) -> None:
    """Clause A of the registry gate."""
    if (original_grid.width, original_grid.height) != (staged_grid.width, staged_grid.height):
        raise PopulateRefusal("registry-gate", "staged heightfield dimensions changed")


def _heightfield_identity_clause(original_grid: HeightGrid, staged_grid: HeightGrid) -> None:
    """Clause B: the standalone command never touches the heightfield."""
    if original_grid.cells_u32 != staged_grid.cells_u32:
        raise PopulateRefusal("registry-gate", "staged heightfield chunk changed")


def _codes_clause(staged_pass: PassabilityGrid) -> None:
    """Clause C. No length check here: read_passability_grid already refused
    unless each grid's payload was exactly width*height*4 bytes, and the
    dims clause forces original and staged to share width/height, so equal
    plane lengths are a structural invariant this gate cannot observe fail."""
    if any(code not in PRESERVED_CODES for code in staged_pass.codes):
        raise PopulateRefusal(
            "registry-gate", "staged passability code outside the preserved set")


def registry_gate(original_bytes: bytes, staged_bytes: bytes, *,
                  original_tree=None, staged_tree=None) -> None:
    """Typed read-back of the changed surface: dims unchanged, heightfield
    bit-identical, passability readable with every code preserved. Clause
    order A, B, C is normative (a dimension change also changes cells_u32,
    so A must run before B to keep its own message). ``original_tree`` /
    ``staged_tree`` are parses of those bytes the caller holds; each
    replaces its parse only while it still represents its bytes
    (``ted_format.parse_reusing``)."""
    original_grid, _original_pass = _read_grids(
        original_bytes, "original", "registry-gate", original_tree)
    staged_grid, staged_pass = _read_grids(
        staged_bytes, "staged", "registry-gate", staged_tree)
    _dims_clause(original_grid, staged_grid)
    _heightfield_identity_clause(original_grid, staged_grid)
    _codes_clause(staged_pass)


def codes_registry_gate(original_bytes: bytes, staged_bytes: bytes, *,
                        original_tree=None, staged_tree=None) -> None:
    """Slice 5: clauses A and C without the heightfield-identity clause, for
    a composite transaction (terraform) that legitimately rewrote heights
    and layers in the same staging. Tree keywords as for registry_gate."""
    original_grid, _original_pass = _read_grids(
        original_bytes, "original", "registry-gate", original_tree)
    staged_grid, staged_pass = _read_grids(
        staged_bytes, "staged", "registry-gate", staged_tree)
    _dims_clause(original_grid, staged_grid)
    _codes_clause(staged_pass)


def passability_readable(file_bytes: bytes) -> bool:
    """True when *file_bytes* parses and holds a sole, well-formed c:1/c:10A
    plane for its heightfield; False on any parse or terrain refusal (no
    chunk, duplicate chunk, wrong payload length). Never raises."""
    try:
        ted = parse(file_bytes)
        read_passability_grid(ted, read_height_grid(ted))
    except (TedParseError, TerrainRefusal):
        return False
    return True


@dataclass(frozen=True)
class PassabilityEditorSummary:
    light_changed: int
    light_sha256: str
    resaved_passability_sha256: str


def passability_survival_check(
        staged_bytes: bytes, editor_resaved_bytes: bytes) -> PassabilityEditorSummary:
    """The editor must preserve heights, layer indices AND passability codes."""
    staged_grid, staged_pass = _read_grids(staged_bytes, "staged", "editor-gate")
    editor_grid, editor_pass = _read_grids(editor_resaved_bytes, "editor-resaved", "editor-gate")
    if (staged_grid.width, staged_grid.height) != (editor_grid.width, editor_grid.height):
        raise PopulateRefusal("editor-gate", "editor changed heightfield dimensions")
    if staged_grid.s16_values != editor_grid.s16_values:
        raise PopulateRefusal("editor-gate", "editor changed height samples")
    if staged_grid.layer_indices != editor_grid.layer_indices:
        n = sum(a != b for a, b in zip(staged_grid.layer_indices, editor_grid.layer_indices))
        raise PopulateRefusal("editor-gate", f"editor changed {n} texture-layer indices")
    if staged_pass.codes != editor_pass.codes:
        n = sum(a != b for a, b in zip(staged_pass.codes, editor_pass.codes))
        raise PopulateRefusal(
            "editor-gate",
            f"editor changed {n} passability codes; the passability write did not survive")
    light = bytes((c >> 24) & 0xFF for c in editor_grid.cells_u32)
    staged_light = bytes((c >> 24) & 0xFF for c in staged_grid.cells_u32)
    return PassabilityEditorSummary(
        light_changed=sum(a != b for a, b in zip(staged_light, light)),
        light_sha256=hashlib.sha256(light).hexdigest(),
        resaved_passability_sha256=hashlib.sha256(payload_bytes(editor_pass)).hexdigest())
