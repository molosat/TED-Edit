"""Phase 3 slice A: the pure staging kernels behind the kernel CLI's write verbs.

Design: the design notes
section 3. Three layers live here:

1. **Arguments** -- one frozen dataclass per verb holding only ALREADY-LOADED
   inputs (parsed documents and scalar options). No paths, no file handles,
   no argparse namespace.
2. **Loaders** -- ``load_<verb>_arguments`` is the only code that touches the
   disk on an input's behalf. It raises that verb's exit-2 loader classes
   unchanged, and it may be called in PARTS so a CLI wrapper keeps its verb's
   current refusal precedence (section 3.3).
3. **Kernels** -- ``stage_terrain(command, input_bytes, arguments, *,
   dry_run)`` returns a ``StageResult``; it performs no disk access, no
   printing, no argparse and reads no environment.

The stage receipt is the verb receipt MINUS every path-valued and
file-transaction field (section 3.3); ``restore_terrain_transaction_fields``
puts those keys back, at the positions ``json.dumps`` must still emit them
in, for the CLI wrapper to fill.

Slice A covers the terrain verbs (sculpt, paint, terraform, passability),
``canvas``, ``populate`` / ``object create``, ``skirmish-enable`` and the new
``stage_apply`` (section 3.4).

This module is a leaf: it imports the verb modules and NEVER the kernel CLI, so
the import graph stays acyclic.

Every callable member that reaches a verb-module function MUST resolve that
function on its module AT CALL TIME (``ted_terrain.write_height_grid``, or a
lambda over ``ted_sculpt.x``), never a function object captured at import:
the kernel CLI ``_run_t1_wave`` rebinds the write-verified flags in-process and the
test suite monkeypatches the per-module gate/writer attributes on the shared
module objects.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from eaw_formats import (
    ted_canvas, ted_canvas_evidence, ted_edit, ted_fields, ted_paint,
    ted_passability, ted_populate, ted_sculpt, ted_skirmish, ted_templates,
    ted_terraform, ted_terrain,
)
from eaw_formats.ted_format import TedParseError, parse

__all__ = [
    "StageResult", "TerrainArguments", "TerrainStrategy",
    "TERRAIN_STRATEGIES", "SCULPT_STRATEGY", "PAINT_STRATEGY",
    "PASSABILITY_STRATEGY", "TERRAFORM_STRATEGY",
    "load_terrain_arguments", "load_terrain_plan", "load_terrain_input",
    "stage_terrain", "restore_terrain_transaction_fields",
    "TERRAIN_TRANSACTION_KEYS",
    "CanvasArguments", "load_canvas_arguments", "stage_canvas",
    "restore_canvas_transaction_fields", "CANVAS_TRANSACTION_KEYS",
    "PopulateArguments", "PopulateEditorInputs", "load_populate_arguments",
    "load_populate_plan", "load_populate_index", "load_populate_input",
    "populate_placement_rows", "stage_populate",
    "restore_populate_transaction_fields", "POPULATE_TRANSACTION_KEYS",
    "SkirmishArguments", "load_skirmish_arguments", "load_skirmish_input",
    "load_skirmish_donor", "load_skirmish_names", "load_skirmish_layout",
    "load_skirmish_index", "load_skirmish_space_arguments", "stage_skirmish",
    "restore_skirmish_transaction_fields", "SKIRMISH_TRANSACTION_KEYS",
    "ApplyArguments", "InvalidEditSet", "parse_editset",
    "load_apply_editset", "load_apply_input", "load_apply_arguments",
    "apply_op_row", "stage_apply",
]


@dataclass(frozen=True)
class StageResult:
    """One kernel outcome (section 3.1).

    ``receipt`` is the verb receipt minus the file-transaction fields, or
    ``None`` for the refusals that precede the verb's receipt checkpoint and
    for the exit-2 validation class, neither of which ever persists a
    receipt. ``exit2`` marks the validation class (the CLI's exit 2); every
    other non-null ``error_class`` is the verb's refusal class (exit 1). The
    three editor classes are never carried here -- the CLI wrapper owns them
    and the exit-4 route (section 3.3).

    ``exit2`` with a null ``error_class`` is the one classless exit-2
    outcome: the input bytes did not parse. ``message`` is then the parse
    error and the wrapper owns the path-bearing text it prints.

    ``editor_inputs`` (slice A3) carries the staging outputs a wrapper's
    editor gate needs and that nothing else can recompute -- populate's
    placed records and expected team table. It is never a class, a verdict
    or a receipt field; the wrapper still owns the whole editor route.
    """
    staged_bytes: bytes | None
    receipt: dict | None
    error_class: str | None = None
    message: str | None = None
    exit2: bool = False
    editor_inputs: Any = None


# ---------------------------------------------------------------- arguments


@dataclass(frozen=True)
class TerrainArguments:
    """Already-loaded inputs for sculpt / paint / terraform / passability.

    Section 3.2: the map is the kernel's ``input_bytes``, the only other
    input is the validated plan, and ``operation`` is the receipt's verb
    label (the CLI passes the command name).
    """
    operation: str
    plan: Any


# ------------------------------------------------------------------ loaders


def load_terrain_plan(command: str, plan_path, operation: str | None = None
                      ) -> TerrainArguments:
    """Validate the plan file for ``command`` (raises ``PlanError``, exit 2).

    The plan half of ``load_terrain_arguments``; a wrapper calls the halves
    separately so the plan read keeps its position ahead of the map read
    (section 3.3). ``operation`` is the receipt's verb label and defaults to
    ``command``.
    """
    plan = TERRAIN_STRATEGIES[command].load_plan(plan_path)
    return TerrainArguments(
        operation=command if operation is None else operation, plan=plan)


def load_terrain_input(map_path) -> bytes:
    """Read and validate the map bytes (raises ``OSError`` / ``TedParseError``).

    The parse result is discarded: the kernel is handed bytes and parses them
    itself, so nothing but the path-bearing exit-2 message depends on this
    parse.
    """
    original = map_path.read_bytes()
    parse(original)
    return original


def load_terrain_arguments(command: str, map_path, plan_path,
                           operation: str | None = None):
    """``(input_bytes, arguments)`` for one terrain verb (section 3.1)."""
    arguments = load_terrain_plan(command, plan_path, operation)
    return load_terrain_input(map_path), arguments


# ---------------------------------------------------------- receipt content


def _sculpt_region_receipt(region) -> dict:
    if isinstance(region, ted_sculpt.RectRegion):
        return {
            "shape": "rect", "x_min": region.x_min, "y_min": region.y_min,
            "x_max": region.x_max, "y_max": region.y_max,
        }
    return {"shape": "circle", "x": region.x, "y": region.y,
            "radius": region.radius}


def _sculpt_operation_receipt(operation) -> dict:
    return {"op": operation.op, "height": operation.height,
            "region": _sculpt_region_receipt(operation.region),
            "cells_selected": operation.cells_selected,
            "cells_changed": operation.cells_changed,
            "clamped": operation.clamped}


def _sculpt_result_receipt(receipt: dict, result) -> None:
    """Transfer complete application accounting after it is known."""
    receipt["operations"] = [
        _sculpt_operation_receipt(operation) for operation in result.operations]
    receipt["cells_selected"] = result.cells_selected
    receipt["cells_changed"] = result.cells_changed
    receipt["clamped_cells"] = result.clamped_cells
    if result.cells_selected:
        receipt["height_world_range"] = {
            "before": {"minimum": result.before_range[0],
                       "maximum": result.before_range[1]},
            "after": {"minimum": result.after_range[0],
                      "maximum": result.after_range[1]},
        }


def _layer_slot_receipt(slot) -> dict | None:
    if slot is None:
        return None
    return {"slot": slot.index, "texture": slot.color_texture,
            "lock": slot.lock, "hole": slot.hole}


def _paint_operation_receipt(operation) -> dict:
    return {"op": operation.op,
            "region": _sculpt_region_receipt(operation.region),
            "layer": _layer_slot_receipt(operation.layer),
            "from": _layer_slot_receipt(operation.from_layer),
            "cells_selected": operation.cells_selected,
            "cells_changed": operation.cells_changed}


def _paint_result_receipt(receipt: dict, result) -> None:
    receipt["operations"] = [
        _paint_operation_receipt(operation) for operation in result.operations]
    receipt["cells_selected"] = result.cells_selected
    receipt["cells_changed"] = result.cells_changed
    receipt["cells_already_target"] = result.cells_already_target
    receipt["layers_written"] = list(result.layers_written)


def _passability_code_receipt(value) -> dict | None:
    """{value, name} for a passability code, or None for `from` on a paint
    op. `value` always comes from an Operation/Result built via
    ted_passability.resolve_code, which admits only KNOWN_CODES entries, so
    the KNOWN_CODES lookup below can never raise KeyError."""
    if value is None:
        return None
    return {"value": value, "name": ted_passability.KNOWN_CODES[value]}


def _passability_operation_receipt(operation) -> dict:
    return {"op": operation.op,
            "region": _sculpt_region_receipt(operation.region),
            "code": _passability_code_receipt(operation.code),
            "from": _passability_code_receipt(operation.from_code),
            "cells_selected": operation.cells_selected,
            "cells_changed": operation.cells_changed}


def _passability_result_receipt(receipt: dict, result) -> None:
    receipt["operations"] = [_passability_operation_receipt(o) for o in result.operations]
    receipt["cells_selected"] = result.cells_selected
    receipt["cells_changed"] = result.cells_changed
    receipt["cells_already_target"] = result.cells_already_target
    receipt["codes_written"] = [_passability_code_receipt(c) for c in result.codes_written]


def _terraform_passability_operation_receipt(operation) -> dict:
    """Slice 4's per-operation entry with ``op`` overridden to the mixed-plan
    verb: the result object holds the rewritten paint/replace, and
    ``from: null`` is the receipt's marker for the paint form."""
    return {**_passability_operation_receipt(operation), "op": "passability"}


def _terraform_result_receipt(receipt: dict, plan, result) -> None:
    """Transfer every present family's accounting once ``apply`` has returned."""
    sculpt_entries = iter(result.sculpt.operations if result.sculpt is not None else ())
    paint_entries = iter(result.paint.operations if result.paint is not None else ())
    passability_entries = iter(
        result.passability.operations if result.passability is not None else ())
    operations = []
    for family in plan.family_by_index:
        if family == "sculpt":
            entry = _sculpt_operation_receipt(next(sculpt_entries))
        elif family == "paint":
            entry = _paint_operation_receipt(next(paint_entries))
        else:
            entry = _terraform_passability_operation_receipt(next(passability_entries))
        operations.append({"family": family, **entry})
    receipt["operations"] = operations
    if result.sculpt is not None:
        sculpt = result.sculpt
        block = {"cells_selected": sculpt.cells_selected,
                 "cells_changed": sculpt.cells_changed,
                 "clamped_cells": sculpt.clamped_cells,
                 "height_world_range": None}
        if sculpt.cells_selected:
            block["height_world_range"] = {
                "before": {"minimum": sculpt.before_range[0],
                           "maximum": sculpt.before_range[1]},
                "after": {"minimum": sculpt.after_range[0],
                          "maximum": sculpt.after_range[1]},
            }
        receipt["sculpt"] = block
    if result.paint is not None:
        paint = result.paint
        receipt["paint"] = {"cells_selected": paint.cells_selected,
                            "cells_changed": paint.cells_changed,
                            "cells_already_target": paint.cells_already_target,
                            "layers_written": list(paint.layers_written)}
    if result.passability is not None:
        passability = result.passability
        receipt["passability"] = {
            "cells_selected": passability.cells_selected,
            "cells_changed": passability.cells_changed,
            "cells_already_target": passability.cells_already_target,
            "codes_written": [_passability_code_receipt(c) for c in passability.codes_written]}
    receipt["cells_selected_union"] = len(result.selected_union)


# ------------------------------------------------- per-command stage members


@dataclass(frozen=True)
class _Staging:
    """What a strategy's ``stage`` hands the kernel for the differential gate.

    ``patches`` (slice 5) is a tuple of ``ted_sculpt.Patch``; when set the
    kernel proves the staged file with ``differential_gate_multi`` and the
    four gate-argument fields (``selected``, ``expected``, ``byte_mask``,
    ``chunk_path``) are informational only (terraform fills them with the
    heightfield patch's values)."""
    staged: bytes
    selected: frozenset
    expected: Sequence[int]
    byte_mask: int
    chunk_path: tuple | None = None
    patches: tuple | None = None


@dataclass(frozen=True)
class TerrainStrategy:
    """Per-command members of the shared terrain transaction (slice 3, 5a).

    Every callable member that reaches a module function must resolve that
    function on its module AT CALL TIME (a lambda over ``ted_sculpt.x`` /
    ``ted_paint.x``), never a function object captured here at import:
    the kernel CLI ``_run_t1_wave`` rebinds module globals in-process and the test
    suite monkeypatches the per-module gate/writer attributes separately.
    """
    command: str
    success_message: str
    load_plan: Callable
    preflight: Callable
    init_receipt: Callable
    stage: Callable
    kernel_gate: Callable
    registry_gate: Callable
    survival_check: Callable


def _sculpt_init_receipt(operation, grid, preflight, plan, dry_run) -> dict:
    return {
        "schema": "ted-sculpt-receipt/1",
        "operation": operation,
        "grid": {"width": grid.width, "height": grid.height,
                 "sample_count": grid.width * grid.height},
        "operations": None,
        "cells_selected": None,
        "cells_changed": None,
        "clamped_cells": None,
        "height_world_range": None,
        "artifact_sha256": {"staged": None},
        "gates": {"kernel": "not-run", "registry": "not-run",
                  "differential": "not-run"},
        "error_class": None,
        "dry_run": dry_run,
    }


def _sculpt_stage(ted, grid, preflight, plan, receipt, dry_run) -> _Staging:
    result = ted_sculpt.apply_operations(grid, plan)
    _sculpt_result_receipt(receipt, result)
    if result.cells_selected == 0:
        raise ted_populate.PopulateRefusal(
            "empty-sculpt", "sculpt plan selected zero height samples")
    if not dry_run and not getattr(ted_terrain, "TERRAIN_HEIGHT_WRITE_VERIFIED"):
        raise ted_populate.PopulateRefusal(
            "terrain-height-write-unverified",
            "terrain height writes are not verified")
    staged_ted = ted_terrain.write_height_grid(ted, grid, result.new_s16)
    return _Staging(staged_ted.to_bytes(use_cache=False), result.selected,
                    result.new_s16, 0x0000FFFF)


def _sculpt_survival(staged: bytes, resaved: bytes) -> dict:
    summary = ted_sculpt.editor_survival_check(staged, resaved)
    return {
        "texture_index_changed": summary.texture_index_changed,
        "light_changed": summary.light_changed,
        "texture_index_sha256": summary.texture_index_sha256,
        "light_sha256": summary.light_sha256,
    }


SCULPT_STRATEGY = TerrainStrategy(
    command="sculpt",
    success_message="sculpted heightfield in {map_path}",
    load_plan=lambda path: ted_sculpt.load_plan(path),
    preflight=lambda ted, grid: None,
    init_receipt=_sculpt_init_receipt,
    stage=_sculpt_stage,
    kernel_gate=lambda o, s: ted_sculpt.kernel_gate(o, s),
    registry_gate=lambda o, s: ted_sculpt.registry_gate(o, s),
    survival_check=_sculpt_survival,
)


def _paint_init_receipt(operation, grid, table, plan, dry_run) -> dict:
    return {
        "schema": "ted-paint-receipt/1",
        "operation": operation,
        "grid": {"width": grid.width, "height": grid.height,
                 "sample_count": grid.width * grid.height},
        "layer_table_sha256": table.sha256,
        "operations": None,
        "cells_selected": None,
        "cells_changed": None,
        "cells_already_target": None,
        "layers_written": None,
        "artifact_sha256": {"staged": None},
        "gates": {"kernel": "not-run", "registry": "not-run",
                  "differential": "not-run"},
        "error_class": None,
        "dry_run": dry_run,
    }


def _paint_stage(ted, grid, table, plan, receipt, dry_run) -> _Staging:
    result = ted_paint.apply_operations(grid, table, plan)
    _paint_result_receipt(receipt, result)
    if result.cells_selected == 0:
        raise ted_populate.PopulateRefusal(
            "empty-paint", "paint plan selected zero samples")
    if not dry_run and not getattr(ted_terrain, "TERRAIN_LAYER_WRITE_VERIFIED"):
        raise ted_populate.PopulateRefusal(
            "terrain-layer-write-unverified",
            "terrain layer-index writes are not verified")
    staged_ted = ted_terrain.write_layer_indices(ted, grid, result.new_b2)
    return _Staging(staged_ted.to_bytes(use_cache=False), result.selected,
                    [value << 16 for value in result.new_b2], 0x00FF0000)


def _paint_survival(staged: bytes, resaved: bytes) -> dict:
    summary = ted_paint.paint_survival_check(staged, resaved)
    return {"light_changed": summary.light_changed,
            "light_sha256": summary.light_sha256}


PAINT_STRATEGY = TerrainStrategy(
    command="paint",
    success_message="painted texture layers in {map_path}",
    load_plan=lambda path: ted_paint.load_plan(path),
    preflight=lambda ted, grid: ted_paint.read_layer_table(ted),
    init_receipt=_paint_init_receipt,
    stage=_paint_stage,
    kernel_gate=lambda o, s: ted_paint.kernel_gate(o, s),
    registry_gate=lambda o, s: ted_paint.registry_gate(o, s),
    survival_check=_paint_survival,
)


def _passability_init_receipt(operation, grid, pgrid, plan, dry_run) -> dict:
    return {
        "schema": "ted-passability-receipt/1",
        "operation": operation,
        "grid": {"width": grid.width, "height": grid.height,
                 "sample_count": grid.width * grid.height},
        "passability_sha256": hashlib.sha256(
            ted_passability.payload_bytes(pgrid)).hexdigest(),
        "operations": None,
        "cells_selected": None,
        "cells_changed": None,
        "cells_already_target": None,
        "codes_written": None,
        "artifact_sha256": {"staged": None},
        "gates": {"kernel": "not-run", "registry": "not-run",
                  "differential": "not-run"},
        "error_class": None,
        "dry_run": dry_run,
    }


def _passability_stage(ted, grid, pgrid, plan, receipt, dry_run) -> _Staging:
    result = ted_passability.apply_operations(grid, pgrid, plan)
    _passability_result_receipt(receipt, result)
    if result.cells_selected == 0:
        raise ted_populate.PopulateRefusal(
            "empty-passability", "passability plan selected zero samples")
    if not dry_run and not getattr(ted_terrain, "TERRAIN_PASSABILITY_WRITE_VERIFIED"):
        raise ted_populate.PopulateRefusal(
            "terrain-passability-write-unverified",
            "terrain passability writes are not verified")
    staged_ted = ted_passability.write_passability_grid(ted, pgrid, result.new_codes)
    return _Staging(staged_ted.to_bytes(use_cache=False), result.selected,
                    result.new_codes, 0xFFFFFFFF,
                    chunk_path=ted_passability.PASSABILITY_PATH)


def _passability_survival(staged: bytes, resaved: bytes) -> dict:
    summary = ted_passability.passability_survival_check(staged, resaved)
    return {"light_changed": summary.light_changed,
            "light_sha256": summary.light_sha256,
            "resaved_passability_sha256": summary.resaved_passability_sha256}


PASSABILITY_STRATEGY = TerrainStrategy(
    command="passability",
    success_message="wrote passability codes in {map_path}",
    load_plan=lambda path: ted_passability.load_plan(path),
    preflight=lambda ted, grid: ted_passability.read_passability_grid(ted, grid),
    init_receipt=_passability_init_receipt,
    stage=_passability_stage,
    kernel_gate=lambda o, s: ted_sculpt.kernel_gate(o, s),
    registry_gate=lambda o, s: ted_passability.registry_gate(o, s),
    survival_check=_passability_survival,
)


def _terraform_init_receipt(operation, grid, table, plan, dry_run) -> dict:
    return {
        "schema": "ted-terraform-receipt/2",
        "operation": operation,
        "grid": {"width": grid.width, "height": grid.height,
                 "sample_count": grid.width * grid.height},
        "layer_table_sha256": table.sha256,
        "passability_sha256": None,
        "families": {"sculpt": plan.sculpt is not None,
                     "paint": plan.paint is not None,
                     "passability": plan.passability is not None},
        "operations": None,
        "sculpt": None,
        "paint": None,
        "passability": None,
        "cells_selected_union": None,
        "artifact_sha256": {"staged": None},
        "gates": {"kernel": "not-run", "registry": "not-run",
                  "differential": "not-run"},
        "error_class": None,
        "dry_run": dry_run,
    }


def _terraform_stage(ted, grid, table, plan, receipt, dry_run) -> _Staging:
    pgrid = None
    if plan.passability is not None:
        # Slice 5 step 1: the pristine plane is read HERE, not in preflight
        # (a documented divergence from the kernel CLI `passability` verb); the reader's
        # structure-ambiguous TerrainRefusal propagates to the kernel, so the
        # receipt exists with passability_sha256 still null.
        pgrid = ted_passability.read_passability_grid(ted, grid)
        receipt["passability_sha256"] = hashlib.sha256(
            ted_passability.payload_bytes(pgrid)).hexdigest()
    result = ted_terraform.apply(grid, table, plan, pgrid)
    _terraform_result_receipt(receipt, plan, result)
    if result.sculpt is not None and result.sculpt.cells_selected == 0:
        raise ted_populate.PopulateRefusal(
            "empty-sculpt",
            "terraform plan's sculpt operations selected zero height samples")
    if result.paint is not None and result.paint.cells_selected == 0:
        raise ted_populate.PopulateRefusal(
            "empty-paint",
            "terraform plan's paint operations selected zero samples")
    if result.passability is not None and result.passability.cells_selected == 0:
        raise ted_populate.PopulateRefusal(
            "empty-passability",
            "terraform plan's passability operations selected zero samples")
    if not dry_run:
        if (result.sculpt is not None
                and not getattr(ted_terrain, "TERRAIN_HEIGHT_WRITE_VERIFIED")):
            raise ted_populate.PopulateRefusal(
                "terrain-height-write-unverified",
                "terrain height writes are not verified")
        if (result.paint is not None
                and not getattr(ted_terrain, "TERRAIN_LAYER_WRITE_VERIFIED")):
            raise ted_populate.PopulateRefusal(
                "terrain-layer-write-unverified",
                "terrain layer-index writes are not verified")
        if (result.passability is not None
                and not getattr(ted_terrain, "TERRAIN_PASSABILITY_WRITE_VERIFIED")):
            raise ted_populate.PopulateRefusal(
                "terrain-passability-write-unverified",
                "terrain passability writes are not verified")
    # The design notes: chain the verified writers in a fixed order; the
    # heightfield re-read between the first two is load-bearing (both insist
    # on a matching snapshot). The passability writer compares its own plane
    # against the grid read off the pristine file, which the first two
    # writers did not touch.
    staged_ted, staged_grid = ted, grid
    if result.sculpt is not None:
        staged_ted = ted_terrain.write_height_grid(ted, grid, result.sculpt.new_s16)
        staged_grid = ted_terrain.read_height_grid(staged_ted)
    if result.paint is not None:
        staged_ted = ted_terrain.write_layer_indices(
            staged_ted, staged_grid, result.paint.new_b2)
    if result.passability is not None:
        staged_ted = ted_passability.write_passability_grid(
            staged_ted, pgrid, result.passability.new_codes)
    patches = []
    if result.sculpt is not None or result.paint is not None:
        patches.append(ted_sculpt.Patch(
            result.selected_heightfield, result.expected_u24, 0x00FFFFFF, None))
    if result.passability is not None:
        patches.append(ted_sculpt.Patch(
            result.passability.selected, result.expected_codes, 0xFFFFFFFF,
            ted_passability.PASSABILITY_PATH))
    return _Staging(staged_ted.to_bytes(use_cache=False), result.selected_heightfield,
                    result.expected_u24, 0x00FFFFFF, patches=tuple(patches))


def _terraform_registry_gate(original: bytes, staged: bytes) -> None:
    """Slice 2's registry gate always; the codes clauses whenever the
    ORIGINAL plane is readable.
    A readable pristine plane holding a non-preserved code therefore refuses
    even a sculpt/paint-only plan -- the slice 3 byte-2 precedent. Costs up
    to four extra full parses per run (readability + the codes gate's own
    reads on top of the paint gate's); accepted for a gate that runs once."""
    ted_paint.registry_gate(original, staged)
    if ted_passability.passability_readable(original):
        ted_passability.codes_registry_gate(original, staged)


def _terraform_survival(staged: bytes, resaved: bytes) -> dict:
    """Slice 4's survival check (codes must survive too) whenever the STAGED
    plane is readable, else slice 2's with a null passability digest."""
    if ted_passability.passability_readable(staged):
        return _passability_survival(staged, resaved)
    return {**_paint_survival(staged, resaved), "resaved_passability_sha256": None}


TERRAFORM_STRATEGY = TerrainStrategy(
    command="terraform",
    success_message="applied terraform plan to {map_path}",
    load_plan=lambda path: ted_terraform.load_plan(path),
    preflight=lambda ted, grid: ted_paint.read_layer_table(ted),
    init_receipt=_terraform_init_receipt,
    stage=_terraform_stage,
    kernel_gate=lambda o, s: ted_paint.kernel_gate(o, s),
    registry_gate=_terraform_registry_gate,
    survival_check=_terraform_survival,
)


TERRAIN_STRATEGIES = {
    strategy.command: strategy for strategy in (
        SCULPT_STRATEGY, PAINT_STRATEGY, PASSABILITY_STRATEGY,
        TERRAFORM_STRATEGY)
}


# ------------------------------------------------- the file-transaction seam


# Section 3.3: the stage receipt is the verb receipt MINUS these keys, which
# the CLI wrapper owns and fills. Each entry maps a wrapper-owned key to the
# stage-receipt key it must follow, so a restored receipt serializes in the
# order it always has.
_TERRAIN_TRANSACTION_ANCHORS = (
    ("map", "operation"),
    ("editor_changes", "gates"),
    ("promoted", "error_class"),
)
# The two nested wrapper-owned members, each appended to its own sub-object.
_TERRAIN_TRANSACTION_NESTED = {
    "artifact_sha256": ("promoted", None),
    "gates": ("editor_survival", "not-run"),
}
TERRAIN_TRANSACTION_KEYS = frozenset(
    {"map", "editor_changes", "promoted", "artifact_sha256.promoted",
     "gates.editor_survival"})

# `sculpt` is the one terrain verb whose untouched `editor_changes` is a
# typed block of nulls rather than a bare null.
_SCULPT_EDITOR_CHANGES = {
    "texture_index_changed": None, "light_changed": None,
    "texture_index_sha256": None, "light_sha256": None,
}


def _terrain_transaction_default(command: str, key: str):
    if key == "editor_changes":
        return dict(_SCULPT_EDITOR_CHANGES) if command == "sculpt" else None
    if key == "promoted":
        return False
    return None


def restore_terrain_transaction_fields(command: str, stage_receipt: dict) -> dict:
    """Re-add the wrapper-owned receipt fields, at their unchanged positions.

    The values are the defaults the CLI receipt starts a run with; the
    wrapper overwrites them as the transaction proceeds.
    """
    receipt: dict = {}
    for key, value in stage_receipt.items():
        nested = _TERRAIN_TRANSACTION_NESTED.get(key)
        if nested is not None:
            value = {**value, nested[0]: nested[1]}
        receipt[key] = value
        for field, anchor in _TERRAIN_TRANSACTION_ANCHORS:
            if anchor == key:
                receipt[field] = _terrain_transaction_default(command, field)
    return receipt


# ------------------------------------------------------------- the kernel


def stage_terrain(command: str, input_bytes: bytes, arguments: TerrainArguments,
                  *, dry_run: bool) -> StageResult:
    """Stage one sculpt / paint / terraform / passability run (section 3.1).

    The land-kind refusal, the structural preflight, the ``empty-*``
    refusals, the write-flag checks (``dry_run`` exempts the flag exactly as
    the verbs do today), terraform's writer chaining, the differential-gate
    choice, the kernel and registry gates and the receipt CONTENT all live
    here. The editor gate, the install, the report and the printing stay in
    the CLI wrapper (section 3.3).
    """
    strategy = TERRAIN_STRATEGIES[command]
    ted = parse(input_bytes)

    # Header and terrain structural preflight intentionally precede the
    # receipt checkpoint: neither kind nor terrain ambiguity creates one.
    try:
        if ted_populate.header_kind(ted) != "land":
            raise ted_populate.PopulateRefusal(
                "not-a-land-terrain-map",
                f"{strategy.command} requires a land map")
        grid = ted_terrain.read_height_grid(ted)
        preflight = strategy.preflight(ted, grid)
    except (ted_populate.PopulateRefusal, ted_terrain.TerrainRefusal) as exc:
        return StageResult(None, None, exc.error_class, str(exc))

    receipt = strategy.init_receipt(
        arguments.operation, grid, preflight, arguments.plan, dry_run)
    error_class = None
    message = None
    staged = None

    try:
        staging = strategy.stage(
            ted, grid, preflight, arguments.plan, receipt, dry_run)
        staged = staging.staged
        receipt["artifact_sha256"]["staged"] = hashlib.sha256(staged).hexdigest()

        if staging.patches is None:
            ted_sculpt.differential_gate(
                input_bytes, staged, staging.selected, staging.expected,
                byte_mask=staging.byte_mask, chunk_path=staging.chunk_path)
        else:
            ted_sculpt.differential_gate_multi(input_bytes, staged, staging.patches)
        receipt["gates"]["differential"] = "pass"
        strategy.kernel_gate(input_bytes, staged)
        receipt["gates"]["kernel"] = "pass"
        strategy.registry_gate(input_bytes, staged)
        receipt["gates"]["registry"] = "pass"
    except ted_populate.PlanError as exc:
        # Plan errors are the exit-2 validation class even if a defensive
        # downstream helper raises one; they never persist a receipt.
        return StageResult(None, None, exc.error_class, str(exc), True)
    except (ted_populate.PopulateRefusal, ted_terrain.TerrainRefusal) as exc:
        error_class = exc.error_class
        message = str(exc)
        if error_class == "differential-gate":
            receipt["gates"]["differential"] = "fail"
        elif error_class == "kernel-gate":
            receipt["gates"]["kernel"] = "fail"
        elif error_class == "registry-gate":
            receipt["gates"]["registry"] = "fail"

    return StageResult(staged, receipt, error_class, message)


# ============================================================ the canvas verb


@dataclass(frozen=True)
class CanvasArguments:
    """Already-loaded inputs and scalar options for the kernel CLI ``canvas`` verb.

    Section 3.2: canvas has NO input map -- the kernel's ``input_bytes`` is
    the TEMPLATE -- and every other input is a scalar option, except the
    evidence pin table, which the loader reads (it only ever decides the
    receipt's ``template.pinned``).
    """
    kind: str
    mode: str
    patches: Any
    dims: Any
    extent: Any
    light: Any
    rim: Any
    allow_large: Any
    pins: dict


_CANVAS_PINS_PATH = (Path(__file__).resolve().parent.parent / "tests" / "data"
                     / "canvas_evidence_pins.json")


def _canvas_pins() -> dict:
    try:
        return json.loads(_CANVAS_PINS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_canvas_arguments(template_path, *, kind, mode, patches=None, dims=None,
                          extent=None, light=None, rim=None, allow_large=False):
    """``(template_bytes, arguments)`` for ``canvas`` (section 3.1).

    Raises ``OSError`` for an unreadable template; the template's PARSE is
    the kernel's own first step (``oracle_identity_gate``), which is why this
    loader does not parse.
    """
    input_bytes = template_path.read_bytes()
    return input_bytes, CanvasArguments(
        kind=kind, mode=mode, patches=patches, dims=dims, extent=extent,
        light=light, rim=rim, allow_large=allow_large, pins=_canvas_pins())


def _canvas_init_receipt(arguments: CanvasArguments, facts, dims, patches,
                         extent, dry_run, raw=None) -> dict:
    planes = None
    if facts.planes is not None:
        planes = {
            "height_flat": facts.planes.height_flat,
            "height_low": facts.planes.height_low,
            "layer": facts.planes.layer,
            "light_values": list(facts.planes.light_values),
            "passability_values": {
                f"{code:#x}": count
                for code, count in sorted(facts.planes.passability_histogram.items())},
            "rim_width": facts.planes.rim_width,
            "rim_value": facts.planes.rim_value,
            "interior_value": facts.planes.interior_value,
        }
    template = {
        "sha256": facts.sha256,
        "bytes": facts.length,
        "pinned": ted_canvas_evidence.template_pin(
            arguments.pins, facts.sha256, facts.length, raw),
        "planes": planes,
        "header_minis": [f"{mini_id:#04x}" for mini_id in facts.header_minis],
        "team_table": facts.has_team_table,
        "object_records": facts.object_records,
    }
    requested = {"allow_large": bool(arguments.allow_large)}
    if facts.kind == "land":
        template["dims"] = list(facts.dims)
        requested["patches"] = list(patches)
        requested["dims"] = list(dims)
    else:
        template["extent"] = list(facts.extent)
        requested["extent"] = list(extent)
    return {
        "schema": "ted-canvas-receipt/1",
        "operation": "canvas",
        "mode": arguments.mode,
        "kind": arguments.kind,
        "template": template,
        "requested": requested,
        "transform": None,
        "light": {"policy": arguments.light, "output_b3_values": None},
        "baked": None,
        "sites": None,
        "artifact_sha256": {"staged": None},
        "gates": {"kernel": None, "registry": None, "differential": None,
                  "template_invariants": None},
        "error_class": None,
        "dry_run": bool(dry_run),
        "flag": {"CANVAS_MINT_VERIFIED": ted_terrain.CANVAS_MINT_VERIFIED},
    }


# Section 3.3's MINUS list for canvas, read off ``_canvas_init_receipt``: the
# output path, the template's own path, the promotion pair, the overwrite
# digest and the editor gate's two fields. ``map`` is not among them --
# canvas has no input map.
_CANVAS_TRANSACTION_ANCHORS = (
    ("out", "kind"),
    ("overwritten_sha256", "artifact_sha256"),
    ("editor_changes", "gates"),
    ("promoted", "error_class"),
)
# (member, default, leading): ``template.path`` is the template block's FIRST
# key, the other two are appended to their sub-objects.
_CANVAS_TRANSACTION_NESTED = {
    "template": ("path", None, True),
    "artifact_sha256": ("promoted", None, False),
    "gates": ("editor_survival", None, False),
}
CANVAS_TRANSACTION_KEYS = frozenset(
    {"out", "template.path", "promoted", "artifact_sha256.promoted",
     "overwritten_sha256", "gates.editor_survival", "editor_changes"})


def restore_canvas_transaction_fields(stage_receipt: dict) -> dict:
    """Re-add canvas's wrapper-owned receipt fields at their unchanged
    positions, with the values the CLI receipt starts a run with."""
    receipt: dict = {}
    for key, value in stage_receipt.items():
        nested = _CANVAS_TRANSACTION_NESTED.get(key)
        if nested is not None:
            member, default, leading = nested
            value = ({member: default, **value} if leading
                     else {**value, member: default})
        receipt[key] = value
        for field, anchor in _CANVAS_TRANSACTION_ANCHORS:
            if anchor == key:
                receipt[field] = False if field == "promoted" else None
    return receipt


def stage_canvas(input_bytes: bytes, arguments: CanvasArguments, *,
                 dry_run: bool) -> StageResult:
    """Stage one mint of the kernel CLI ``canvas`` verb (section 3.1).

    Holds the oracle identity gate, template validation, dims / extent
    planning with its ``EXIT2_CLASSES`` split, the ``CANVAS_MINT_VERIFIED``
    check (``dry_run`` exempts it exactly as the verb does today), the mint
    itself, the four gates and the receipt CONTENT. The output path, the
    install, the editor gate, the report and the printing stay in the CLI
    wrapper, which is also where canvas's install-BEFORE-editor-verify order
    is kept (section 3.3).
    """
    # The identity gate is the template's parse: a parse failure is the
    # classless exit 2 whose message the wrapper decorates with the template
    # path, and a refusal here precedes the receipt checkpoint (exit 1, and
    # never the EXIT2_CLASSES split).
    try:
        ted = ted_canvas.oracle_identity_gate(input_bytes)
    except TedParseError as exc:
        return StageResult(None, None, None, str(exc), True)
    except ted_canvas.CanvasRefusal as exc:
        return StageResult(None, None, exc.error_class, str(exc))

    dims = patches = extent = None
    try:
        facts = ted_canvas.validate_template(
            ted, arguments.kind, arguments.mode, raw=input_bytes)
        if arguments.kind == "land":
            dims, patches = ted_canvas.plan_land_dims(
                arguments.patches, arguments.dims, arguments.mode, facts,
                allow_large=arguments.allow_large)
        else:
            extent = ted_canvas.plan_space_extent(arguments.extent)
    except ted_canvas.CanvasRefusal as exc:
        return StageResult(None, None, exc.error_class, str(exc),
                           exc.error_class in ted_canvas.EXIT2_CLASSES)

    receipt = _canvas_init_receipt(
        arguments, facts, dims, patches, extent, dry_run, raw=input_bytes)
    error_class = None
    message = None
    staged = None
    try:
        if not dry_run and not ted_terrain.CANVAS_MINT_VERIFIED:
            raise ted_canvas.CanvasRefusal(
                "canvas-mint-unverified",
                "the canvas mint is unverified (C1/C2 pending); use --dry-run")
        result = ted_canvas.mint_canvas(
            input_bytes, mode=arguments.mode, kind=arguments.kind, dims=dims,
            extent=extent, light=arguments.light, facts=facts, ted=ted,
            rim=arguments.rim)
        staged = result.staged_bytes
        receipt["artifact_sha256"]["staged"] = hashlib.sha256(staged).hexdigest()
        receipt["transform"] = result.transform
        receipt["light"] = result.light
        receipt["baked"] = result.baked
        receipt["sites"] = [
            {"path": site.label, "before_len": site.before_len,
             "after_len": len(site.payload)} for site in result.sites]
        try:
            ted_populate.kernel_gate(input_bytes, staged)
        except ted_populate.PopulateRefusal as exc:
            raise ted_canvas.CanvasRefusal("kernel-gate", str(exc)) from exc
        receipt["gates"]["kernel"] = "pass"
        ted_canvas.readback_gate(staged, result)
        receipt["gates"]["registry"] = "pass"
        ted_canvas.canvas_differential_gate(input_bytes, staged, result.sites)
        receipt["gates"]["differential"] = "pass"
        ted_canvas.template_invariants_gate(input_bytes, staged, result)
        receipt["gates"]["template_invariants"] = "pass"
    except ted_canvas.CanvasRefusal as exc:
        error_class = exc.error_class
        message = str(exc)
        failed_gate = {
            "kernel-gate": "kernel", "registry-gate": "registry",
            "differential-gate": "differential",
            "template-invariants": "template_invariants",
        }.get(error_class)
        if failed_gate is not None:
            receipt["gates"][failed_gate] = "fail"

    return StageResult(staged, receipt, error_class, message)


# ==================================================== the populate verbs (A3)


@dataclass(frozen=True)
class PopulateArguments:
    """Already-loaded inputs for ``populate`` and ``object create``.

    Section 3.2: the map is the kernel's ``input_bytes``; the other inputs
    are the template index and one of the two placement sources -- the
    validated ``Plan`` (``populate``, resolved INSIDE the kernel so a
    ``resolve_plan`` refusal still reaches the receipt) or the one-job
    resolved list the CLI's ``_create_resolved`` builds out of ``--type`` /
    ``--at`` / ``--z`` / ``--rotate``. ``operation`` is the receipt's verb
    label and ``kind`` the ``--kind`` assertion the header check takes.
    """
    operation: str
    plan: Any
    resolved: Any
    index: Any
    kind: str | None = None


@dataclass(frozen=True)
class PopulateEditorInputs:
    """What ``StageResult.editor_inputs`` carries for these two verbs: the
    two synthesis outputs ``ted_populate.editor_survival_check`` takes and
    the wrapper cannot rebuild from the receipt."""
    placed: tuple
    expected_table: dict | None


# ------------------------------------------------------------------ loaders


def load_populate_plan(plan_path):
    """Read + validate a population plan (raises ``PlanError``, exit 2).

    The plan third of ``load_populate_arguments``. ``object create`` skips
    it entirely: its placements come from validated argparse values, which
    stay in the CLI so they keep their precedence over the index load
    (section 3.3).
    """
    try:
        text = plan_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ted_populate.PlanError(
            "invalid-plan-shape", f"cannot read plan {plan_path}: {exc}")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ted_populate.PlanError(
            "invalid-plan-shape", f"plan is not JSON: {exc}")
    return ted_populate.validate_plan(doc)


def load_populate_index(templates_path, operation: str, *, plan=None,
                        resolved=None, kind=None) -> PopulateArguments:
    """Load the template index (raises ``TemplateIndexError``, exit 2) and
    assemble the arguments around it -- the index is the last input read
    before the map, so this half completes the object."""
    index = ted_templates.load_index(templates_path)
    return PopulateArguments(operation=operation, plan=plan, resolved=resolved,
                             index=index, kind=kind)


def load_populate_input(map_path) -> bytes:
    """Read the map bytes (raises ``OSError``).

    Unlike the terrain loader this does NOT parse: these verbs parse inside
    ``synthesize``, so an unparsable map is the kernel's classless exit 2 and
    the wrapper decorates its message with the path, exactly as today.
    """
    return map_path.read_bytes()


def load_populate_arguments(operation: str, map_path, templates_path, *,
                            plan_path=None, resolved=None, kind=None):
    """``(input_bytes, arguments)`` for populate / object create (3.1).

    The reads keep the verb's order: plan, template index, map.
    """
    plan = None if plan_path is None else load_populate_plan(plan_path)
    arguments = load_populate_index(
        templates_path, operation, plan=plan, resolved=resolved, kind=kind)
    return load_populate_input(map_path), arguments


# ---------------------------------------------------------- receipt content


def populate_placement_rows(placed) -> list:
    """The receipt's ``placements`` rows, one per placed record.

    Exported because the wrapper's editor gate must re-render them if a
    refusal arrives carrying its own accounting, the way the synthesis gate
    failures attach theirs.
    """
    return [{"type": p.type_name, "id": p.objectid,
             "position": list(p.position), "rotation": list(p.rotation),
             "team_entry": p.team_entry}
            for p in placed]


# ------------------------------------------------- the file-transaction seam


# Section 3.3's MINUS list for these two verbs, read off the handler's
# receipt literal: the map path, the promotion flag and the editor gate.
# `overwritten_sha256`, `artifact_sha256` and `editor_changes` are not
# populate receipt keys at all.
_POPULATE_TRANSACTION_ANCHORS = (
    ("map", "operation"),
    ("promoted", "error_class"),
)
# The one nested wrapper-owned member: `gates.editor`, appended last.
_POPULATE_TRANSACTION_NESTED = ("gates", "editor")
POPULATE_TRANSACTION_KEYS = frozenset({"map", "promoted", "gates.editor"})


def restore_populate_transaction_fields(stage_receipt: dict, *,
                                        editor_verify: bool = False) -> dict:
    """Re-add the wrapper-owned receipt fields at their unchanged positions.

    The values are the defaults the CLI receipt starts a run with; the
    wrapper overwrites them as the transaction proceeds. ``gates.editor``
    has no single default: it is ``"not-run"`` under ``--editor-verify`` and
    ``"skipped"`` without it.
    """
    parent, member = _POPULATE_TRANSACTION_NESTED
    receipt: dict = {}
    for key, value in stage_receipt.items():
        if key == parent:
            value = {**value,
                     member: "not-run" if editor_verify else "skipped"}
        receipt[key] = value
        for field, anchor in _POPULATE_TRANSACTION_ANCHORS:
            if anchor == key:
                receipt[field] = False if field == "promoted" else None
    return receipt


# --------------------------------------------------------------- the kernel


def stage_populate(input_bytes: bytes, arguments: PopulateArguments, *,
                   dry_run: bool) -> StageResult:
    """Stage one ``populate`` / ``object create`` run (section 3.1).

    Holds plan resolution, ``synthesize`` (whose kernel and registry gates
    run inside it), the gate bookkeeping and the receipt CONTENT. The editor
    gate with its exit-4 route, the install, the report and the printing stay
    in the CLI wrapper (section 3.3).

    Slice C: ``dry_run`` now reaches ``synthesize``, where it exempts the
    one write flag on this path -- ``FIRST_RECORD_VERIFIED``, the first
    record on an empty SPACE list (section 5.1). E2/S1/S2 are evidence
    gates, not write flags, and a dry run still reaches them unchanged.
    """
    error_class = None
    message = None
    placed = ()
    staged = None
    table_created = False
    team_entries = None
    editor_inputs = None
    # Read once, before synthesis, exactly as the handler did: the key's
    # presence must not depend on a flag rebound mid-run.
    regenerate = ted_populate.TEAM_TABLE_REGENERATION_VERIFIED
    gates = {"kernel": "not-run", "registry": "not-run"}
    try:
        resolved = arguments.resolved
        if resolved is None:
            resolved = ted_populate.resolve_plan(arguments.plan)
        result = ted_populate.synthesize(
            input_bytes, resolved, arguments.index, kind_assert=arguments.kind,
            dry_run=dry_run)
        gates["kernel"] = "pass"
        gates["registry"] = "pass"
        staged = result.staged_bytes
        placed = result.placed
        table_created = result.table_created
        team_entries = result.team_entries
        editor_inputs = PopulateEditorInputs(placed, result.expected_table)
    except TedParseError as exc:
        # The map did not parse: the classless exit 2 whose path-bearing
        # message the wrapper prints. No receipt, as today.
        return StageResult(None, None, None, str(exc), True)
    except ted_populate.PlanError as exc:
        # kind-mismatch (and any other exit-2 class raised inside the
        # transaction) stays exit 2 and writes no report.
        return StageResult(None, None, exc.error_class, str(exc), True)
    except (ted_populate.PopulateRefusal, ted_templates.NoTemplate) as exc:
        placed = getattr(exc, "placed", placed)
        table_created = getattr(exc, "table_created", table_created)
        team_entries = getattr(exc, "team_entries", team_entries)
        error_class = exc.error_class
        message = str(exc)
        if error_class == "kernel-gate":
            gates["kernel"] = "fail"
        elif error_class == "registry-gate":
            gates["kernel"] = "pass"
            gates["registry"] = "fail"
        elif error_class == "editor-gate":
            # Unreachable from synthesis today; kept because the handler's
            # single shared try marked these two for the class. The wrapper
            # owns the `editor` key and marks it itself.
            gates["kernel"] = "pass"
            gates["registry"] = "pass"

    # The receipt is built unconditionally here, where the handler built it
    # only under `--report`. Every member is a plain read off the records
    # synthesis produced, so no run without `--report` can start failing.
    receipt = {
        "operation": arguments.operation,
        "placements": populate_placement_rows(placed),
        "gates": gates,
        "error_class": error_class,
        "table_created": table_created,
    }
    if regenerate:
        # Regeneration design section 5 key matrix: present only with the
        # flag on; None until synthesis completed a rebuilt table.
        receipt["team_entries"] = team_entries
    # Section 5.3: present ALWAYS, not only under --dry-run.
    receipt["dry_run"] = bool(dry_run)
    return StageResult(staged, receipt, error_class, message,
                       editor_inputs=editor_inputs)


# ================================================== the skirmish verb (A4)


@dataclass(frozen=True)
class SkirmishArguments:
    """Already-loaded inputs and scalar options for ``skirmish-enable``.

    Section 3.2: the target map is the kernel's ``input_bytes``, the other
    loaded inputs are the DONOR bytes and the ``--names`` extra-name tuple
    (the CLI reads a text file for it), and the rest are the scalar options
    the handler hands ``ted_skirmish.stage`` unchanged.

    Slice C adds the SPACE row of section 3.2 in the same object, as three
    DEFAULTED trailing fields so every existing construction is unchanged:
    ``kind`` selects the transaction, and a space one carries the loaded
    template ``index`` and the validated ``ted-space-layout/1`` ``layout``
    where a land one carries ``donor``, ``sites`` and ``scale``.

    ``header_skip`` (a fourth DEFAULTED trailing field, so every existing
    construction is unchanged) names the header fields the SPACE seed must
    leave unwritten -- ``ted_skirmish.HEADER_SKIPPABLE``. It is an
    evidence-harness capability: no CLI flag and no build-plan key sets it,
    only ``ted_build_evidence``'s ``seed`` row. The land transaction has no
    such parameter and ignores this field.
    """
    donor: bytes
    extra_names: tuple
    sites: Any
    scale: Any
    name: Any
    num_players: Any
    levels: Any
    game_types: Any
    kind: str = "land"
    index: Any = None
    layout: Any = None
    header_skip: Any = frozenset()


# ------------------------------------------------------------------ loaders


def load_skirmish_input(map_path) -> bytes:
    """Read the target map bytes (raises ``OSError``).

    Like the populate loader this does NOT parse: ``ted_skirmish.stage``
    parses, so an unparsable map is the kernel's classless exit 2 and the
    wrapper owns the message it prints.
    """
    return Path(map_path).read_bytes()


def load_skirmish_donor(donor_path) -> bytes:
    """Read the donor map bytes (raises ``OSError``)."""
    return Path(donor_path).read_bytes()


def load_skirmish_names(names_path) -> tuple:
    """The ``--names`` extra-name tuple, or ``()`` when the flag is absent.

    Blank lines are dropped and every name is stripped, exactly as the
    handler did. Raises ``OSError``; a file that is not UTF-8 raises
    ``UnicodeDecodeError`` and propagates, as it does today.
    """
    if names_path is None:
        return ()
    return tuple(
        line.strip() for line in
        Path(names_path).read_text(encoding="utf-8").splitlines()
        if line.strip())


def load_skirmish_arguments(map_path, donor_path, names_path=None, *, sites,
                            scale, name, num_players, levels, game_types):
    """``(input_bytes, arguments)`` for ``skirmish-enable`` (section 3.1).

    The reads keep the verb's order: map, donor, ``--names`` (section 3.3);
    all three raise the single ``OSError`` the wrapper reports as today's
    ``cannot read input``.
    """
    input_bytes = load_skirmish_input(map_path)
    donor = load_skirmish_donor(donor_path)
    extra_names = load_skirmish_names(names_path)
    return input_bytes, SkirmishArguments(
        donor=donor, extra_names=extra_names, sites=sites, scale=scale,
        name=name, num_players=num_players, levels=levels,
        game_types=game_types)


def load_skirmish_layout(layout_path):
    """Read + validate a ``ted-space-layout/1`` document (section 5.2).

    Raises ``ted_populate.PlanError("invalid-layout")`` (exit 2) for an
    unreadable file, a non-JSON file and every shape violation, so the layout
    has exactly one exit-2 class the way a population plan does.
    """
    path = Path(layout_path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ted_populate.PlanError(
            "invalid-layout", f"cannot read layout {path}: {exc}")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ted_populate.PlanError(
            "invalid-layout", f"layout is not JSON: {exc}")
    return ted_skirmish.validate_space_layout(doc)


def load_skirmish_index(templates_path):
    """Load the space template index (raises ``TemplateIndexError``, exit 2)."""
    return ted_templates.load_index(templates_path)


def load_skirmish_space_arguments(map_path, templates_path, layout_path,
                                  names_path=None, *, name=None,
                                  num_players=None,
                                  levels=None, game_types=None,
                                  header_skip=frozenset()):
    """``(input_bytes, arguments)`` for ``skirmish-enable --kind space``.

    The reads keep this verb's order: map, then the loaded documents in flag
    order -- template index, layout, ``--names``. ``num_players=None`` means
    "the layout's team count" (section 5.2 step 1), unlike the land
    transaction where ``None`` means "do not write the field".

    ``header_skip`` is carried through unvalidated -- ``stage_space`` owns the
    closed set and its ``invalid-header-skip`` refusal. Its default keeps the
    CLI's loader call byte-identical.
    """
    input_bytes = load_skirmish_input(map_path)
    index = load_skirmish_index(templates_path)
    layout = load_skirmish_layout(layout_path)
    extra_names = load_skirmish_names(names_path)
    return input_bytes, SkirmishArguments(
        donor=b"", extra_names=extra_names, sites=(), scale=None, name=name,
        num_players=num_players,
        levels=ted_skirmish.DEFAULT_LEVELS if levels is None else levels,
        game_types=(ted_skirmish.DEFAULT_GAME_TYPES if game_types is None
                    else game_types),
        kind="space", index=index, layout=layout, header_skip=header_skip)


# ------------------------------------------------- the file-transaction seam


# Section 3.3's MINUS list for this verb, read off the handler's receipt
# literal: the two input paths and the promotion flag. This receipt has no
# `gates`, no `artifact_sha256`, no `overwritten_sha256` and no
# `editor_changes` -- and no editor gate key either, the verb having no
# `--editor-verify` and no exit-4 route. Slice C adds the always-present
# `dry_run` key (section 5.3), which is STAGE-owned, not wrapper-owned.
_SKIRMISH_TRANSACTION_ANCHORS = (
    ("map", "operation"),
    ("donor", "operation"),
    ("promoted", "error_class"),
)
SKIRMISH_TRANSACTION_KEYS = frozenset({"map", "donor", "promoted"})


def restore_skirmish_transaction_fields(stage_receipt: dict) -> dict:
    """Re-add the wrapper-owned receipt fields at their unchanged positions.

    ``map`` and ``donor`` follow ``operation`` in that order and ``promoted``
    follows ``error_class``, which is where the handler's dict literal put
    them, so the serialized report keeps its byte order.
    """
    receipt: dict = {}
    for key, value in stage_receipt.items():
        receipt[key] = value
        for field, anchor in _SKIRMISH_TRANSACTION_ANCHORS:
            if anchor == key:
                receipt[field] = False if field == "promoted" else None
    return receipt


# --------------------------------------------------------------- the kernel


def stage_skirmish(input_bytes: bytes, arguments: SkirmishArguments, *,
                   dry_run: bool) -> StageResult:
    """Stage one ``skirmish-enable`` run (section 3.1).

    ``ted_skirmish.stage`` is already pure; what moves here is its exception
    mapping and the receipt CONTENT. The ``--report`` alias guard, the path
    handling, the backup, the install, the report and the printing stay in
    the CLI wrapper (section 3.3).

    Slice C: ``arguments.kind`` selects the transaction -- ``ted_skirmish``'s
    land ``stage`` or its space ``stage_space`` (section 5.2) -- and
    ``dry_run`` now exempts the space path's two write flags
    (``SPACE_SKIRMISH_SEED_VERIFIED`` and the populate engine's
    ``FIRST_RECORD_VERIFIED``). The land transaction still has no write flag,
    so ``dry_run`` changes nothing on it.
    """
    error_class = None
    message = None
    staged = None
    space = arguments.kind == "space"
    try:
        # Resolved on the module AT CALL TIME, like every other kernel here.
        if space:
            staged = ted_skirmish.stage_space(
                input_bytes, arguments.layout, arguments.index,
                name=arguments.name, num_players=arguments.num_players,
                levels=arguments.levels, game_types=arguments.game_types,
                extra_names=arguments.extra_names, dry_run=dry_run,
                header_skip=arguments.header_skip)
        else:
            staged = ted_skirmish.stage(
                input_bytes, arguments.donor, arguments.sites,
                scale=arguments.scale, name=arguments.name,
                num_players=arguments.num_players, levels=arguments.levels,
                game_types=arguments.game_types,
                extra_names=arguments.extra_names)
    except TedParseError as exc:
        # Either map failed to parse: the classless exit 2 whose text the
        # wrapper prints. No receipt, as today.
        return StageResult(None, None, None, str(exc), True)
    except ted_skirmish.SkirmishRefusal as exc:
        error_class, message = exc.error_class, str(exc)
    except ted_edit.TedEditError as exc:
        error_class, message = exc.reason, exc.message
    except ted_populate.PopulateRefusal as exc:
        error_class, message = exc.error_class, str(exc)

    # The receipt is built unconditionally here, where the handler built it
    # only under `--report`. Every member is a plain read off the staged
    # result, so no run without `--report` can start failing.
    if space:
        # The space receipt names the layout where the land one names the
        # `--site` anchors and `--scale`, which a space run has neither of.
        receipt = {
            "operation": "skirmish-enable",
            "kind": "space",
            "layout": {"teams": len(arguments.layout or ()),
                       "records": len(
                           ted_skirmish.space_placements(arguments.layout))
                       if arguments.layout else 0},
            "error_class": error_class,
        }
    else:
        receipt = {
            "operation": "skirmish-enable",
            "sites": [list(site) for site in arguments.sites],
            "scale": arguments.scale,
            "error_class": error_class,
        }
    if staged is not None:
        receipt.update({
            "metadata": [
                {"field": f, "value": v, "status": s}
                for f, v, s in staged.metadata],
            "start_positions": staged.start_positions,
            "skirmish_flag": staged.skirmish_flag,
            "teams": [
                {"team": t.team, "site": list(t.site),
                 "records": t.records, "kinds": t.kinds,
                 "objectids": list(t.objectids)}
                for t in staged.teams],
            "team_table": staged.team_table,
            "prior_count": staged.prior_count,
            "sha256_before": hashlib.sha256(input_bytes).hexdigest(),
            "sha256_after": hashlib.sha256(staged.staged_bytes).hexdigest(),
        })
        if staged.header_skipped:
            # Receipt honesty: a header field this run left UNWRITTEN is
            # invisible in `metadata` (it has no op there), so it is named
            # here. Present only when non-empty, so every default run's
            # receipt keys are exactly what they were.
            receipt["header_skipped"] = list(staged.header_skipped)
    # Section 5.3: present ALWAYS, not only under --dry-run.
    receipt["dry_run"] = bool(dry_run)
    return StageResult(None if staged is None else staged.staged_bytes,
                       receipt, error_class, message)


# ===================================================== the apply stage (A5)


class InvalidEditSet(ValueError):
    """An edit-set file that is unreadable or not the v1 shape (exit 2).

    Section 3.4 / r3-m8: the CLI's untyped refusal gains the named class
    ``invalid-editset`` so an apply stage can report a class like every
    other verb. The message text is unchanged, so the CLI's
    ``invalid edit-set: {exc}`` line is byte-for-byte what it was.
    """

    error_class = "invalid-editset"


def _invalid_edit(index: int, message: str) -> InvalidEditSet:
    return InvalidEditSet(f"edit {index}: {message}")


def _edit_target(edit: dict, index: int) -> dict | None:
    if "target" not in edit:
        raise _invalid_edit(index, "missing target")
    target = edit["target"]
    if target is None:
        return None
    if not isinstance(target, dict) or not target:
        raise _invalid_edit(
            index, "target must be null or a non-empty env/slot/objectid object")
    if set(target) - {"env", "slot", "objectid"}:
        raise _invalid_edit(index, "target keys must be env, slot and/or objectid")
    if any(not isinstance(value, int) or isinstance(value, bool)
           for value in target.values()):
        raise _invalid_edit(index, "target values must be integers")
    return target


def parse_editset(path) -> list:
    """Load the v1 JSON edit-set into typed operations without encoding values.

    Set edits have exactly ``field``, ``target``, and ``value`` keys. Object
    deletion uses ``{"delete_object": <int>}``; the edit gate currently refuses
    that P2-blocked operation with ``FieldBlocked``.

    Moved here from the kernel CLI in slice A5 so the stage layer owns it (the
    CLI keeps thin ``_parse_editset`` / ``_InvalidEditSet`` names bound to
    this code); the messages are unchanged.
    """
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InvalidEditSet(f"cannot read or parse {path}: {exc}") from exc

    if not isinstance(document, dict) or not isinstance(document.get("edits"), list):
        raise InvalidEditSet("top level must be an object with an edits list")

    ops: list = []
    for index, edit in enumerate(document["edits"]):
        if not isinstance(edit, dict):
            raise _invalid_edit(index, "must be an object")

        if "delete_object" in edit:
            objectid = edit["delete_object"]
            if set(edit) != {"delete_object"}:
                raise _invalid_edit(
                    index, "delete_object edit accepts no other keys")
            if not isinstance(objectid, int) or isinstance(objectid, bool):
                raise _invalid_edit(index, "delete_object must be an integer")
            ops.append(ted_edit.DeleteObject(objectid))
            continue

        missing = {"field", "target", "value"} - set(edit)
        if missing:
            raise _invalid_edit(index, f"missing {', '.join(sorted(missing))}")
        extra = set(edit) - {"field", "target", "value"}
        if extra:
            raise _invalid_edit(index, f"unknown keys: {', '.join(sorted(extra))}")

        field = edit["field"]
        if not isinstance(field, str) or field not in ted_fields.REGISTRY:
            raise _invalid_edit(index, f"unknown field {field!r}")
        ops.append(ted_edit.SetField(
            field, _edit_target(edit, index), edit["value"]))
    return ops


@dataclass(frozen=True)
class ApplyArguments:
    """Already-loaded inputs for the apply stage (section 3.4).

    The map is the kernel's ``input_bytes``; the only other input is the
    parsed edit-set operation list, whose digest the receipt carries (the
    loader records it, section 3.1). ``kind`` is the ``--kind`` assertion
    ``ted_edit.apply_edits`` takes.
    """
    ops: tuple
    kind: str
    editset_sha256: str


# ------------------------------------------------------------------ loaders


def load_apply_editset(editset_path, *, kind: str = "Unknown") -> ApplyArguments:
    """Read + parse the edit-set (raises ``InvalidEditSet``, exit 2).

    The file is read twice -- once as text for the parse, once as bytes for
    the receipt's digest -- so ``parse_editset`` keeps exactly the CLI's
    message for every failure it already had.
    """
    path = Path(editset_path)
    ops = parse_editset(path)
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise InvalidEditSet(f"cannot read or parse {path}: {exc}") from exc
    return ApplyArguments(ops=tuple(ops), kind=kind, editset_sha256=digest)


def load_apply_input(map_path) -> bytes:
    """Read the map bytes (raises ``OSError``).

    No parse here: ``apply_edits`` parses, so an unparsable map is the
    kernel's classless exit 2.
    """
    return Path(map_path).read_bytes()


def load_apply_arguments(map_path, editset_path, *, kind: str = "Unknown"):
    """``(input_bytes, arguments)`` for an apply stage (section 3.1).

    The reads keep the CLI's order: edit-set first (its failure is the one
    that precedes any map read today), then the map.
    """
    arguments = load_apply_editset(editset_path, kind=kind)
    return load_apply_input(map_path), arguments


# ---------------------------------------------------------- receipt content


def apply_op_row(result) -> dict:
    """One ``ops`` row: exactly what the CLI reports per edit today.

    the kernel CLI ``_op_result_dict`` -- the renderer behind both the single-map
    text line and the ``--maps`` report -- is bound to this function, so the
    stage receipt's rows cannot drift from the CLI's (section 3.4).
    """
    rendered = {"status": result.status}
    if result.field_name is not None:
        rendered["field"] = result.field_name
    if isinstance(result.target, dict):
        rendered.update(result.target)
    elif result.target is not None:
        rendered["target"] = result.target
    if result.objectid is not None:
        rendered["delete_object"] = result.objectid
    return rendered


# --------------------------------------------------------------- the kernel


def stage_apply(input_bytes: bytes, arguments: ApplyArguments, *,
                dry_run: bool) -> StageResult:
    """Stage one edit-set application (section 3.4).

    NEW code, not an extraction: the CLI ``apply`` verb has no handler and no
    receipt of its own and is NOT rewritten in slice A -- it keeps running
    the file API ``ted_edit.apply_file``. This kernel runs the pure
    ``ted_edit.apply_edits`` (resolved on the module at call time) over the
    given bytes and returns the staged bytes plus a
    ``ted-apply-stage-receipt/1``.

    ``dry_run`` is accepted for signature uniformity only and has NO effect:
    the verb has no write flag and this kernel never writes.
    """
    error_class = None
    message = None
    staged = None
    rows: list = []
    try:
        staged, results = ted_edit.apply_edits(
            input_bytes, arguments.ops, arguments.kind)
        rows = [apply_op_row(result) for result in results]
    except TedParseError as exc:
        # The map did not parse: the classless exit 2 the CLI prints as
        # `cannot read {path}` (`_apply_one`'s "unreadable" outcome).
        return StageResult(None, None, None, str(exc), True)
    except ted_edit.TedEditError as exc:
        # The refusal the CLI reports as `refused({reason})`, exit 1; the
        # class is the exception type's name, exactly as `_apply_one` uses
        # it. `apply_edits` is atomic, so no row survives a refusal.
        error_class, message = exc.reason, exc.message

    receipt = {
        "schema": "ted-apply-stage-receipt/1",
        "editset_sha256": arguments.editset_sha256,
        "kind": arguments.kind,
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "output_sha256": (None if staged is None
                          else hashlib.sha256(staged).hexdigest()),
        "ops": rows,
        "error_class": error_class,
    }
    return StageResult(staged, receipt, error_class, message)
