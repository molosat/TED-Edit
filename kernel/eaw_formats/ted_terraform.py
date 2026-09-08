"""Phase 2B slice 3: mixed sculpt + paint plans for the kernel CLI ``terraform`` verb;
slice 5 adds the passability family.

Design: the design notes
and the design notes.
One ``operations`` list mixes sculpt entries (set/raise/lower), paint
entries (paint/replace) and passability entries (op ``passability``,
rewritten to slice 4's paint/replace by key set), dispatched on ``op`` and
validated by the sibling per-operation validators. Heights (bytes 0-1) and
layer indices (byte 2) are independent bytes of the same sample and codes
live in a different chunk, so the three families commute; the split
sub-plans keep each family's relative order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from eaw_formats import ted_paint, ted_passability, ted_sculpt
from eaw_formats.ted_paint import LayerTable, PaintPlan, PaintResult, resolve_layer
from eaw_formats.ted_passability import (
    PassabilityGrid, PassabilityPlan, PassabilityResult, transpose_index)
from eaw_formats.ted_populate import PlanError
from eaw_formats.ted_sculpt import SculptPlan, SculptResult, reject_constant
from eaw_formats.ted_terrain import HeightGrid

__all__ = [
    "TerraformPlan", "TerraformResult", "validate_plan", "load_plan", "apply",
]

_SCULPT_OPS = ("set", "raise", "lower")
_PAINT_OPS = ("paint", "replace")
_PASSABILITY_OPS = ("passability",)
_FAMILY_BY_OP = {**{op: "sculpt" for op in _SCULPT_OPS},
                 **{op: "paint" for op in _PAINT_OPS},
                 **{op: "passability" for op in _PASSABILITY_OPS}}
_ROOT_KEYS = frozenset({"operations"})
_OP_MESSAGE = "must be one of 'set', 'raise', 'lower', 'paint', 'replace', or 'passability'"
_PASSABILITY_PAINT_KEYS = frozenset({"op", "region", "code"})
_PASSABILITY_REPLACE_KEYS = frozenset({"op", "region", "code", "from"})
_PASSABILITY_KEYS_MESSAGE = "must have exactly the keys op, region, code (and optionally from)"


@dataclass(frozen=True)
class TerraformPlan:
    sculpt: SculptPlan | None
    paint: PaintPlan | None
    passability: PassabilityPlan | None
    family_by_index: tuple[str, ...]


def _invalid(message: str) -> PlanError:
    return PlanError("invalid-plan", message)


def _passability_operation(operation_doc: dict, where: str):
    """Rewrite the mixed-plan ``passability`` verb to slice 4's standalone
    op by key set (slice 5 design 4a) and validate it there under the
    MIXED-plan position label. The exact-key check here means the rewritten
    document always matches slice 4's own key sets, so its key-set message
    is unreachable from a mixed plan."""
    keys = set(operation_doc)
    if keys == _PASSABILITY_PAINT_KEYS:
        standalone_op = "paint"
    elif keys == _PASSABILITY_REPLACE_KEYS:
        standalone_op = "replace"
    else:
        raise _invalid(f"{where} {_PASSABILITY_KEYS_MESSAGE}")
    return ted_passability.validate_operation({**operation_doc, "op": standalone_op}, where)


def validate_plan(doc: object) -> TerraformPlan:
    """Validate a mixed plan document."""
    if not isinstance(doc, dict):
        raise _invalid("plan must be a JSON object")
    if set(doc) != _ROOT_KEYS:
        raise _invalid("plan must contain exactly the key 'operations'")
    operations_doc = doc["operations"]
    if not isinstance(operations_doc, list):
        raise _invalid("plan.operations must be a JSON array")
    if not operations_doc:
        raise _invalid("plan.operations must be non-empty")

    sculpt_operations = []
    paint_operations = []
    passability_operations = []
    families = []
    for index, operation_doc in enumerate(operations_doc):
        where = f"operations[{index}]"
        if not isinstance(operation_doc, dict):
            raise _invalid(f"{where} must be a JSON object")
        op = operation_doc.get("op")
        family = _FAMILY_BY_OP.get(op) if isinstance(op, str) else None
        if family is None:
            raise _invalid(f"{where}.op {_OP_MESSAGE}")
        if family == "sculpt":
            sculpt_operations.append(
                ted_sculpt.validate_operation(operation_doc, where))
        elif family == "paint":
            paint_operations.append(
                ted_paint.validate_operation(operation_doc, where))
        else:
            passability_operations.append(
                _passability_operation(operation_doc, where))
        families.append(family)

    return TerraformPlan(
        sculpt=(SculptPlan(operations=tuple(sculpt_operations))
                if sculpt_operations else None),
        paint=(PaintPlan(operations=tuple(paint_operations))
               if paint_operations else None),
        passability=(PassabilityPlan(operations=tuple(passability_operations))
                     if passability_operations else None),
        family_by_index=tuple(families))


def load_plan(path) -> TerraformPlan:
    """Read, decode, and validate a UTF-8 terraform plan."""
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle, parse_constant=reject_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, PlanError) as exc:
        raise _invalid(f"could not load terraform plan: {exc}") from exc
    return validate_plan(doc)


@dataclass(frozen=True)
class TerraformResult:
    sculpt: SculptResult | None
    paint: PaintResult | None
    passability: PassabilityResult | None
    selected_union: frozenset[int]        # VERTEX identity (heightfield index space)
    expected_u24: tuple[int, ...]
    selected_heightfield: frozenset[int]  # sculpt | paint, heightfield index space
    expected_codes: tuple[int, ...] | None  # storage order; None when the family is absent


def _paint_where_labels(plan: TerraformPlan) -> list[str]:
    """Mixed-plan positions of the paint entries, in sub-plan order."""
    return [f"operations[{index}]"
            for index, family in enumerate(plan.family_by_index)
            if family == "paint"]


def apply(grid: HeightGrid, table: LayerTable, plan: TerraformPlan,
          pgrid: PassabilityGrid | None = None) -> TerraformResult:
    """Run the present families' kernels on the pristine planes.

    All-or-nothing: every paint layer reference is resolved first, through
    the same ``resolve_layer`` the paint kernel uses but labelled with the
    MIXED-plan position, so a slice 2 layer-resolution refusal is raised
    before any kernel runs and the caller never sees partial accounting.
    Passability code references need no table (slice 4 resolved them at
    validation). ``pgrid`` is the pristine passability grid, required
    exactly when the plan holds the family.
    """
    if plan.passability is not None and pgrid is None:
        raise ValueError("passability plan requires the passability grid")
    if plan.paint is not None:
        for where, operation in zip(_paint_where_labels(plan), plan.paint.operations):
            resolve_layer(table, operation.layer, f"{where}.layer")
            if operation.op == "replace":
                resolve_layer(table, operation.from_layer, f"{where}.from")

    sculpt = (ted_sculpt.apply_operations(grid, plan.sculpt)
              if plan.sculpt is not None else None)
    paint = (ted_paint.apply_operations(grid, table, plan.paint)
             if plan.paint is not None else None)
    passability = (ted_passability.apply_operations(grid, pgrid, plan.passability)
                   if plan.passability is not None else None)

    new_s16 = sculpt.new_s16 if sculpt is not None else grid.s16_values
    new_b2 = paint.new_b2 if paint is not None else grid.layer_indices
    sample_count = grid.width * grid.height
    expected_u24 = tuple(
        (new_s16[i] & 0xFFFF) | (new_b2[i] << 16) for i in range(sample_count))

    selected_heightfield: frozenset[int] = frozenset()
    if sculpt is not None:
        selected_heightfield |= sculpt.selected
    if paint is not None:
        selected_heightfield |= paint.selected
    selected_union = selected_heightfield
    if passability is not None:
        selected_union |= frozenset(
            transpose_index(grid.height, grid.width, p) for p in passability.selected)
    return TerraformResult(
        sculpt=sculpt, paint=paint, passability=passability,
        selected_union=selected_union, expected_u24=expected_u24,
        selected_heightfield=selected_heightfield,
        expected_codes=passability.new_codes if passability is not None else None)
