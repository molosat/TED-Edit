"""Texture-layer paint (phase 2B slice 2): layer table, resolution, plan
grammar, application, and gates for rewriting byte 2 of c:101/c:5 samples.

The legacy editor's texture brush writes only byte 2 of the painted cells
(g-series 2026-08-31); this module reproduces that write surface exactly and
preserves bytes 0-1 (height) and 3 (baked light) everywhere.
"""
from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass

from eaw_formats.ted_format import (
    ChunkBody, ChunkNode, MiniBody, TedFile, TedParseError, parse, parse_reusing)
from eaw_formats.ted_populate import PlanError, PopulateRefusal
from eaw_formats.ted_sculpt import (
    CircleRegion, RectRegion, Region, _validate_region, kernel_gate,
    rasterize_region, reject_constant)
from eaw_formats.ted_sculpt_evidence import canonical_json_sha256
from eaw_formats.ted_terrain import (
    LAYER_INDEX_MAX, HeightGrid, TerrainRefusal, _grid_parts, read_height_grid)

__all__ = [
    "LayerSlot", "LayerTable", "LayerRefusal", "read_layer_table",
    "resolve_layer", "Operation", "PaintPlan", "validate_operation",
    "validate_plan", "load_plan",
    "OperationResult", "PaintResult", "apply_operations", "registry_gate",
    "PaintEditorSummary", "paint_survival_check", "kernel_gate",
    "RectRegion", "CircleRegion", "rasterize_region",
]

_LAYER_LIST_PATH = (("c", 0x01), ("c", 0x101), ("c", 0x02))
_CELLS_PATH = (("c", 0x01), ("c", 0x101), ("c", 0x05))
LAYER_SLOT_COUNT = 64
_COLOR_TEXTURE_MINI = 0x0C
_LOCK_MINI = 0x0D
_HOLE_MINI = 0x23
_TEXTURE_SUFFIXES = (".tga", ".dds")


class LayerRefusal(PopulateRefusal):
    """Layer-resolution refusal (exit 1 at the CLI, receipt serialized)."""


@dataclass(frozen=True)
class LayerSlot:
    index: int
    color_texture: str
    lock: int | None
    hole: int | None


@dataclass(frozen=True)
class LayerTable:
    slots: tuple[LayerSlot, ...]
    sha256: str


def _asciiz(payload: bytes) -> str:
    end = payload.find(b"\x00")
    body = payload if end < 0 else payload[:end]
    return body.decode("latin-1")


def _u8_or_none(payload: bytes | None) -> int | None:
    if payload is None or len(payload) != 1:
        return None
    return payload[0]


def read_layer_table(ted: TedFile) -> LayerTable:
    lists = ted.find_all(_LAYER_LIST_PATH)
    if len(lists) != 1 or not isinstance(lists[0], ChunkNode):
        raise TerrainRefusal(
            "structure-ambiguous",
            f"expected exactly one layer list (c:101/c:2), found {len(lists)}")
    body = lists[0].body
    if not isinstance(body, ChunkBody):
        raise TerrainRefusal(
            "structure-ambiguous", "layer list did not decode as chunks")
    children = body.children
    if len(children) != LAYER_SLOT_COUNT:
        raise TerrainRefusal(
            "structure-ambiguous",
            f"layer list has {len(children)} slots; expected {LAYER_SLOT_COUNT}")
    slots = []
    for index, child in enumerate(children):
        if not isinstance(child.body, MiniBody):
            raise TerrainRefusal(
                "structure-ambiguous",
                f"layer slot {index} did not decode as minis")
        by_id: dict[int, bytes] = {}
        for node in child.body.minis:
            by_id.setdefault(node.mini_id, node.payload)
        color = by_id.get(_COLOR_TEXTURE_MINI)
        slots.append(LayerSlot(
            index=index,
            color_texture="" if color is None else _asciiz(color),
            lock=_u8_or_none(by_id.get(_LOCK_MINI)),
            hole=_u8_or_none(by_id.get(_HOLE_MINI))))
    digest = canonical_json_sha256([
        {"index": s.index, "color_texture": s.color_texture,
         "lock": s.lock, "hole": s.hole} for s in slots])
    return LayerTable(slots=tuple(slots), sha256=digest)


def _normalize_name(value: str) -> str:
    lowered = value.casefold()
    for suffix in _TEXTURE_SUFFIXES:
        if lowered.endswith(suffix):
            return lowered[:-len(suffix)]
    return lowered


def resolve_layer(table: LayerTable, ref: int | str, where: str) -> LayerSlot:
    """Resolve an int slot or a color-texture name; refuse empty slots."""
    if isinstance(ref, bool) or not isinstance(ref, (int, str)):
        raise LayerRefusal(
            "layer-slot-out-of-range", f"{where} must be a slot or a name")
    if isinstance(ref, int):
        if not 0 <= ref <= LAYER_INDEX_MAX:
            raise LayerRefusal(
                "layer-slot-out-of-range",
                f"{where} slot {ref} is outside [0, {LAYER_INDEX_MAX}]")
        slot = table.slots[ref]
    else:
        wanted = _normalize_name(ref)
        matches = [s for s in table.slots
                   if s.color_texture and _normalize_name(s.color_texture) == wanted]
        if not matches:
            raise LayerRefusal(
                "layer-name-unresolved",
                f"{where} name {ref!r} matches no layer slot")
        if len(matches) > 1:
            raise LayerRefusal(
                "layer-name-ambiguous",
                f"{where} name {ref!r} matches slots "
                f"{[s.index for s in matches]}")
        slot = matches[0]
    if not slot.color_texture:
        raise LayerRefusal(
            "layer-slot-empty",
            f"{where} slot {slot.index} has no color texture (not in use)")
    return slot


@dataclass(frozen=True)
class Operation:
    op: str
    region: Region
    layer: int | str
    from_layer: int | str | None


@dataclass(frozen=True)
class PaintPlan:
    operations: tuple[Operation, ...]


_ROOT_KEYS = frozenset({"operations"})
_PAINT_KEYS = frozenset({"op", "region", "layer"})
_REPLACE_KEYS = frozenset({"op", "region", "layer", "from"})
_OP_NAMES = frozenset({"paint", "replace"})


def _invalid(message: str) -> PlanError:
    return PlanError("invalid-plan", message)


def _layer_ref(value: object, where: str) -> int | str:
    if isinstance(value, bool):
        raise _invalid(f"{where} must be a slot integer or a texture name")
    if isinstance(value, int):
        if not 0 <= value <= LAYER_INDEX_MAX:
            raise _invalid(f"{where} slot must be in [0, {LAYER_INDEX_MAX}]")
        return value
    if isinstance(value, str) and value:
        return value
    raise _invalid(f"{where} must be a slot integer or a non-empty texture name")


def validate_operation(operation_doc: object, where: str) -> Operation:
    """Validate one paint operation document; *where* labels messages."""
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
    layer = _layer_ref(operation_doc["layer"], f"{where}.layer")
    from_layer = None
    if op == "replace":
        from_layer = _layer_ref(operation_doc["from"], f"{where}.from")
    return Operation(op=op, region=region, layer=layer, from_layer=from_layer)


def validate_plan(doc: object) -> PaintPlan:
    """Validate a decoded paint-plan document."""
    if not isinstance(doc, dict):
        raise _invalid("plan must be a JSON object")
    if set(doc) != _ROOT_KEYS:
        raise _invalid("plan must contain exactly the key 'operations'")
    operations_doc = doc["operations"]
    if not isinstance(operations_doc, list):
        raise _invalid("plan.operations must be a JSON array")
    if not operations_doc:
        raise _invalid("plan.operations must be non-empty")
    operations = [
        validate_operation(operation_doc, f"operations[{index}]")
        for index, operation_doc in enumerate(operations_doc)]
    return PaintPlan(operations=tuple(operations))


def load_plan(path) -> PaintPlan:
    """Read, decode, and validate a UTF-8 paint plan."""
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle, parse_constant=reject_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, PlanError) as exc:
        raise _invalid(f"could not load paint plan: {exc}") from exc
    return validate_plan(doc)


@dataclass(frozen=True)
class OperationResult:
    op: str
    region: Region
    layer: LayerSlot
    from_layer: LayerSlot | None
    cells_selected: int
    cells_changed: int


@dataclass(frozen=True)
class PaintResult:
    new_b2: tuple[int, ...]
    selected: frozenset[int]
    cells_selected: int
    cells_changed: int
    cells_already_target: int
    layers_written: tuple[int, ...]
    operations: tuple[OperationResult, ...]


def apply_operations(
        grid: HeightGrid, table: LayerTable, plan: PaintPlan) -> PaintResult:
    """Resolve every layer reference, then apply *plan* in order."""
    resolved = []
    for index, operation in enumerate(plan.operations):
        where = f"operations[{index}]"
        target = resolve_layer(table, operation.layer, f"{where}.layer")
        source = None
        if operation.op == "replace":
            source = resolve_layer(table, operation.from_layer, f"{where}.from")
        resolved.append((operation, target, source))

    working = list(grid.layer_indices)
    selected: set[int] = set()
    written: set[int] = set()
    results = []
    for operation, target, source in resolved:
        region_samples = rasterize_region(grid, operation.region)
        if operation.op == "replace":
            selection = frozenset(
                i for i in region_samples if working[i] == source.index)
        else:
            selection = region_samples
        changed = 0
        for i in selection:
            if working[i] != target.index:
                working[i] = target.index
                changed += 1
        selected.update(selection)
        if changed:
            written.add(target.index)
        results.append(OperationResult(
            op=operation.op, region=operation.region, layer=target,
            from_layer=source, cells_selected=len(selection),
            cells_changed=changed))

    new_b2 = tuple(working)
    cells_changed = sum(
        after != before for before, after in zip(grid.layer_indices, new_b2))
    return PaintResult(
        new_b2=new_b2, selected=frozenset(selected),
        cells_selected=len(selected), cells_changed=cells_changed,
        cells_already_target=len(selected) - cells_changed,
        layers_written=tuple(sorted(written)), operations=tuple(results))


def registry_gate(original_bytes: bytes, staged_bytes: bytes, *,
                  original_tree=None, staged_tree=None) -> None:
    """Read both files back: dimensions, loader bound, layer table identity.
    ``original_tree`` / ``staged_tree`` are parses of those bytes the
    caller holds; each replaces its parse only while it still represents
    its bytes (``ted_format.parse_reusing``)."""
    # The grids are read as read_height_grid reads them, with its refusals
    # (_grid_parts), without decoding every sample: the staged layer slots
    # are byte 2 of each u32 sample.
    try:
        original = parse_reusing(original_bytes, original_tree)
        staged = parse_reusing(staged_bytes, staged_tree)
        original_width, original_height, _ = _grid_parts(original)
        staged_width, staged_height, staged_payload = _grid_parts(staged)
        original_table = read_layer_table(original)
        staged_table = read_layer_table(staged)
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            "registry-gate", f"could not read staged map: {exc}") from exc
    if (original_width, original_height) != (staged_width, staged_height):
        raise PopulateRefusal("registry-gate", "staged heightfield dimensions changed")
    if max(staged_payload[2::4]) > LAYER_INDEX_MAX:
        raise PopulateRefusal(
            "registry-gate", "staged layer index outside the loader bound [0, 63]")
    if original_table != staged_table:
        raise PopulateRefusal("registry-gate", "staged layer material table changed")


@dataclass(frozen=True)
class PaintEditorSummary:
    light_changed: int
    light_sha256: str


def paint_survival_check(
        staged_bytes: bytes, editor_resaved_bytes: bytes) -> PaintEditorSummary:
    """The editor must preserve heights AND the painted layer indices."""
    try:
        staged_grid = read_height_grid(parse(staged_bytes))
        editor_grid = read_height_grid(parse(editor_resaved_bytes))
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            "editor-gate", f"could not read editor-resaved heightfield: {exc}") from exc
    if (staged_grid.width, staged_grid.height) != (
            editor_grid.width, editor_grid.height):
        raise PopulateRefusal("editor-gate", "editor changed heightfield dimensions")
    if staged_grid.s16_values != editor_grid.s16_values:
        raise PopulateRefusal("editor-gate", "editor changed height samples")
    if staged_grid.layer_indices != editor_grid.layer_indices:
        differing = sum(a != b for a, b in zip(
            staged_grid.layer_indices, editor_grid.layer_indices))
        raise PopulateRefusal(
            "editor-gate",
            f"editor changed {differing} texture-layer indices; the paint did not survive")
    light = bytes((c >> 24) & 0xFF for c in editor_grid.cells_u32)
    staged_light = bytes((c >> 24) & 0xFF for c in staged_grid.cells_u32)
    return PaintEditorSummary(
        light_changed=sum(a != b for a, b in zip(staged_light, light)),
        light_sha256=hashlib.sha256(light).hexdigest())
