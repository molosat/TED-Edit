"""Phase 2B slice 3: mixed sculpt + paint plans for the kernel CLI ``terraform`` verb.

Design: the design notes.
One ``operations`` list mixes sculpt entries (set/raise/lower) and paint
entries (paint/replace), dispatched on ``op`` and validated by the sibling
per-operation validators. Heights (bytes 0-1) and layer indices (byte 2)
are independent bytes of the same sample, so the two families commute; the
split sub-plans keep each family's relative order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from eaw_formats import ted_paint, ted_sculpt
from eaw_formats.ted_paint import LayerTable, PaintPlan, PaintResult, resolve_layer
from eaw_formats.ted_populate import PlanError
from eaw_formats.ted_sculpt import SculptPlan, SculptResult, reject_constant
from eaw_formats.ted_terrain import HeightGrid

__all__ = [
    "TerraformPlan", "TerraformResult", "validate_plan", "load_plan", "apply",
]

_SCULPT_OPS = ("set", "raise", "lower")
_PAINT_OPS = ("paint", "replace")
_FAMILY_BY_OP = {**{op: "sculpt" for op in _SCULPT_OPS},
                 **{op: "paint" for op in _PAINT_OPS}}
_ROOT_KEYS = frozenset({"operations"})
_OP_MESSAGE = "must be one of 'set', 'raise', 'lower', 'paint', or 'replace'"


@dataclass(frozen=True)
class TerraformPlan:
    sculpt: SculptPlan | None
    paint: PaintPlan | None
    family_by_index: tuple[str, ...]


def _invalid(message: str) -> PlanError:
    return PlanError("invalid-plan", message)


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
        else:
            paint_operations.append(
                ted_paint.validate_operation(operation_doc, where))
        families.append(family)

    return TerraformPlan(
        sculpt=(SculptPlan(operations=tuple(sculpt_operations))
                if sculpt_operations else None),
        paint=(PaintPlan(operations=tuple(paint_operations))
               if paint_operations else None),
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
    selected_union: frozenset[int]
    expected_u24: tuple[int, ...]


def _paint_where_labels(plan: TerraformPlan) -> list[str]:
    """Mixed-plan positions of the paint entries, in sub-plan order."""
    return [f"operations[{index}]"
            for index, family in enumerate(plan.family_by_index)
            if family == "paint"]


def apply(grid: HeightGrid, table: LayerTable, plan: TerraformPlan) -> TerraformResult:
    """Run the present families' kernels on the pristine grid.

    All-or-nothing: every paint layer reference is resolved first, through
    the same ``resolve_layer`` the paint kernel uses but labelled with the
    MIXED-plan position, so a slice 2 layer-resolution refusal is raised
    before any kernel runs and the caller never sees partial accounting.
    """
    if plan.paint is not None:
        for where, operation in zip(_paint_where_labels(plan), plan.paint.operations):
            resolve_layer(table, operation.layer, f"{where}.layer")
            if operation.op == "replace":
                resolve_layer(table, operation.from_layer, f"{where}.from")

    sculpt = (ted_sculpt.apply_operations(grid, plan.sculpt)
              if plan.sculpt is not None else None)
    paint = (ted_paint.apply_operations(grid, table, plan.paint)
             if plan.paint is not None else None)

    new_s16 = sculpt.new_s16 if sculpt is not None else grid.s16_values
    new_b2 = paint.new_b2 if paint is not None else grid.layer_indices
    sample_count = grid.width * grid.height
    expected_u24 = tuple(
        (new_s16[i] & 0xFFFF) | (new_b2[i] << 16) for i in range(sample_count))

    selected_union: frozenset[int] = frozenset()
    if sculpt is not None:
        selected_union |= sculpt.selected
    if paint is not None:
        selected_union |= paint.selected
    return TerraformResult(
        sculpt=sculpt, paint=paint, selected_union=selected_union,
        expected_u24=expected_u24)
