import base64
import copy
import hashlib
import math
import sys
from dataclasses import replace
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_sculpt, ted_sculpt_evidence, ted_terrain
from eaw_formats.ted_format import parse
from eaw_formats.ted_sculpt_evidence import (
    CoverageContract,
    EvidenceError,
    Game,
    Manifest,
    MapSource,
    Probe,
    Relation,
    RelationResult,
    Run,
    SourceArchive,
    T2,
    T2Precheck,
    Viewpoint,
    canonical_json_bytes,
    canonical_json_sha256,
    is_sha256,
    parse_manifest,
    parse_source_archive,
    recompute_coverage,
    coverage_passes,
    recompute_t2_relations,
    t2_precheck,
)
from ted_fixtures import height_grid, land_map


SHA = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
PLAN_BYTES = (
    b'{"operations":[{"height":1,"op":"set","region":'
    b'{"shape":"rect","x_max":1,"x_min":0,"y_max":1,"y_min":0}}]}'
)


def _source_archive():
    return {
        "schema": "ted-heightfield-sculpt-source-archive/1",
        "maps": [
            {
                "pristine_sha256": SHA,
                "source_path": "maps/first.ted",
                "source_byte_length": 100,
                "map_family": "first",
                "provenance": "synthetic",
            },
            {
                "pristine_sha256": SHA_B,
                "source_path": "maps/second.ted",
                "source_byte_length": 101,
                "map_family": "second",
                "provenance": "synthetic",
            },
        ],
    }


def _relation(reference_probe):
    return {
        "reference_probe": reference_probe,
        "comparison": "self-minus-reference-gte",
        "threshold": 0,
    }


def _t2():
    return {
        "canonical_artifact_name": "synthetic-artifact",
        "camera_viewpoints": [
            {"name": "overview", "x": 0, "y": 0, "z": 10,
             "yaw": 0, "pitch": -20},
        ],
        "probes": [
            {"name": "probe-a", "x": 0, "y": 0, "sample_index": 0,
             "relation": _relation("probe-b")},
            {"name": "probe-b", "x": 1, "y": 0, "sample_index": 1,
             "relation": _relation("probe-a")},
        ],
        "capture_procedure": {
            "kind": "foreground-verified-postmessage-capture/1",
            "steps": ["capture the pinned viewpoint"],
        },
        "oracle": {
            "load": "must-succeed",
            "capture": "must-succeed",
            "visual_relief_confirmation": "must-succeed",
            "recomputed_height_relations": "all-must-pass",
        },
    }


def _run(run_id, pristine_sha, artifact_name=None):
    return {
        "run_id": run_id,
        "artifact_id": f"artifact-{run_id}",
        "plan_id": f"plan-{run_id}",
        "map_family": "synthetic",
        "provenance": "synthetic",
        "source_path": "maps/first.ted",
        "source_byte_length": 100,
        "pristine_sha256": pristine_sha,
        "width": 4,
        "height": 4,
        "sample_count": 16,
        "plan_json_base64": base64.b64encode(PLAN_BYTES).decode("ascii"),
        "plan_sha256": hashlib.sha256(PLAN_BYTES).hexdigest(),
        "expected_counts": {
            "cells_selected": 1,
            "cells_changed": 1,
            "clamped_cells": 0,
        },
        "expected_height_world_range": {
            "before": {"minimum": 0, "maximum": 0},
            "after": {"minimum": 0, "maximum": 1},
        },
        "expected_staged_sha256": SHA,
        "expected_promoted_sha256": SHA,
        "t2": {
            **_t2(),
            "canonical_artifact_name": artifact_name or f"artifact-{run_id}",
        },
    }


def _manifest():
    return {
        "schema": "ted-heightfield-sculpt-manifest/1",
        "minimum_sample_count": 16,
        "editor": {
            "version": "synthetic-editor",
            "executable_path": "C:/synthetic/editor.exe",
            "executable_sha256": SHA,
        },
        "game": {
            "foc_executable_path": "C:/synthetic/foc.exe",
            "foc_executable_sha256": SHA,
            "product_or_build_version": "synthetic-build",
            "launch_arguments": [],
            "mod_root": "C:/synthetic/mod",
            "map_installation_path": "C:/synthetic/maps",
            "scenario_or_menu_identity": "synthetic-scenario",
        },
        "source_archive_manifest_sha256": SHA_B,
        "coverage_contract": {
            "non_square_map": True,
            "distinct_pristine_maps": True,
            "all_operations": True,
            "overlap_and_order": True,
            "unchanged_selected_samples": True,
            "saturation": True,
            "rect_and_circle": True,
            "byte2_diversity": True,
            "byte3_diversity": True,
        },
        "runs": [_run("one", SHA), _run("two", SHA_B)],
    }


def test_canonical_json_and_sha_helpers_are_byte_exact_and_strict():
    value = {"b": 1, "a": 2}
    expected = b'{"a":2,"b":1}\n'
    assert canonical_json_bytes(value) == expected
    assert canonical_json_sha256(value) == hashlib.sha256(expected).hexdigest()

    # Non-ASCII must be \u-escaped (ensure_ascii=True); this vector fails if
    # ensure_ascii is flipped to False or the UTF-8 encoding step is dropped.
    assert canonical_json_bytes({"ké": "vä"}) == \
        b'{"k\\u00e9":"v\\u00e4"}\n'

    with pytest.raises(ValueError):
        canonical_json_bytes({"not-finite": float("nan")})

    assert is_sha256("0123456789abcdef" * 4)
    assert not is_sha256(("0123456789abcdef" * 4).upper())
    assert not is_sha256("a" * 63)
    assert not is_sha256("a" * 65)
    assert not is_sha256("g" * 64)


def test_minimal_source_archive_and_manifest_parse_to_frozen_dataclasses():
    archive = parse_source_archive(_source_archive())
    manifest = parse_manifest(_manifest())

    assert isinstance(archive, SourceArchive)
    assert isinstance(archive.maps[0], MapSource)
    assert isinstance(manifest, Manifest)
    assert isinstance(manifest.game, Game)
    assert isinstance(manifest.coverage_contract, CoverageContract)
    assert isinstance(manifest.runs[0], Run)
    assert isinstance(manifest.runs[0].t2, T2)
    assert isinstance(manifest.runs[0].t2.camera_viewpoints[0], Viewpoint)
    assert isinstance(manifest.runs[0].t2.probes[0], Probe)
    assert isinstance(manifest.runs[0].t2.probes[0].relation, Relation)

    with pytest.raises(FrozenInstanceError):
        manifest.schema = "changed"


@pytest.mark.parametrize("mutation, expected_class", [
    (lambda doc: doc.update(extra=True), "invalid-schema"),
    (lambda doc: doc.pop("schema"), "invalid-schema"),
    (lambda doc: doc["runs"][0]["t2"]["camera_viewpoints"][0].update(
        x=math.nan), "invalid-number"),
    (lambda doc: doc["game"].update(mod_root=None), "invalid-null"),
    (lambda doc: doc["editor"].update(executable_sha256=SHA.upper()),
     "invalid-sha256"),
    (lambda doc: doc.update(minimum_sample_count=15),
     "invalid-minimum-sample-count"),
    (lambda doc: doc["runs"][0].update(sample_count=17),
     "invalid-sample-count"),
    (lambda doc: doc["runs"][0].update(expected_promoted_sha256=SHA_C),
     "artifact-mismatch"),
    (lambda doc: doc.update(runs=[doc["runs"][0]]), "insufficient-runs"),
    (lambda doc: doc["runs"][0]["t2"].update(probes=[
        doc["runs"][0]["t2"]["probes"][0]]), "insufficient-probes"),
    (lambda doc: doc["runs"][0]["t2"]["probes"][1].update(name="probe-a"),
     "duplicate-probe-name"),
    (lambda doc: doc["runs"][0]["t2"]["probes"][0].update(
        sample_index=16), "invalid-sample-index"),
    # width*height == sample_count == 15 keeps the equality check satisfied, so
    # only the independent minimum-16 guard can reject this row.
    (lambda doc: doc["runs"][0].update(width=3, height=5, sample_count=15),
     "invalid-sample-count"),
    (lambda doc: doc["runs"][0]["t2"]["camera_viewpoints"].append(
        {"name": "overview", "x": 1, "y": 1, "z": 5, "yaw": 0, "pitch": -10}),
     "duplicate-viewpoint-name"),
    # "e31=" is non-canonical RFC 4648 (non-zero padding bits); it decodes to
    # the same bytes as canonical "e30=" and must be rejected fail-closed.
    (lambda doc: doc["runs"][0].update(plan_json_base64="e31="),
     "invalid-base64"),
])
def test_schema_mutations_fail_closed_with_error_class(mutation, expected_class):
    doc = copy.deepcopy(_manifest())
    mutation(doc)
    with pytest.raises(EvidenceError) as excinfo:
        parse_manifest(doc)
    assert excinfo.value.error_class == expected_class


# Every nested schema object must reject unexpected keys, not just the manifest
# root and MapSource. Each path below injects one extra key and must fail closed.
@pytest.mark.parametrize("path", [
    ("editor",),
    ("game",),
    ("coverage_contract",),
    ("runs", 0),
    ("runs", 0, "expected_counts"),
    ("runs", 0, "expected_height_world_range"),
    ("runs", 0, "expected_height_world_range", "before"),
    ("runs", 0, "t2"),
    ("runs", 0, "t2", "camera_viewpoints", 0),
    ("runs", 0, "t2", "probes", 0),
    ("runs", 0, "t2", "probes", 0, "relation"),
    ("runs", 0, "t2", "capture_procedure"),
    ("runs", 0, "t2", "oracle"),
])
def test_every_nested_object_rejects_extra_keys(path):
    doc = copy.deepcopy(_manifest())
    node = doc
    for key in path:
        node = node[key]
    node["unexpected_key"] = True
    with pytest.raises(EvidenceError) as excinfo:
        parse_manifest(doc)
    assert excinfo.value.error_class == "invalid-schema"


def test_source_archive_mutations_use_strict_schema_and_duplicate_checks():
    doc = _source_archive()
    doc["maps"][0]["unexpected"] = True
    with pytest.raises(EvidenceError) as excinfo:
        parse_source_archive(doc)
    assert excinfo.value.error_class == "invalid-schema"

    doc = _source_archive()
    doc["maps"][1]["pristine_sha256"] = SHA
    with pytest.raises(EvidenceError) as excinfo:
        parse_source_archive(doc)
    assert excinfo.value.error_class == "duplicate-pristine-sha256"


def _coverage_plan(operations):
    return canonical_json_bytes({"operations": operations})


def _coverage_operation(op, region, height):
    return {"op": op, "region": region, "height": height}


def _coverage_rect(x_min, y_min, x_max, y_max):
    return {"shape": "rect", "x_min": x_min, "y_min": y_min,
            "x_max": x_max, "y_max": y_max}


def _coverage_circle(x, y, radius):
    return {"shape": "circle", "x": x, "y": y, "radius": radius}


def _coverage_inputs():
    scale = ted_terrain.HEIGHT_SCALE
    first_cells = [
        0xDD1C0000 | 0, 0xEE2D0001, 0xDD1C0002, 0xEE2D0003,
        0xDD1C0004, 0xEE2D0005, 0xDD1C0006, 0xEE2D0007,
        0xDD1C0008, 0xEE2D0009, 0xDD1C000A, 0xEE2D000B,
        0xDD1C000C, 0xEE2D000D, 0xDD1C000E, 0xEE2D000F,
    ]
    first = land_map(grid=height_grid(4, 4, cells=first_cells))
    second = land_map(grid=height_grid(
        3, 6, samples=[2] * 18))
    first_sha = hashlib.sha256(first).hexdigest()
    second_sha = hashlib.sha256(second).hexdigest()

    overlap_plan = _coverage_plan([
        _coverage_operation(
            "set", _coverage_rect(0, 0, 20, 0), 5 * scale),
        _coverage_operation(
            "raise", _coverage_circle(20, 0, 20), 2 * scale),
        _coverage_operation(
            "lower", _coverage_rect(60, 60, 60, 60), scale),
        _coverage_operation(
            "raise", _coverage_circle(60, 60, 1), 1e9),
    ])
    unchanged_plan = _coverage_plan([
        _coverage_operation(
            "set", _coverage_rect(0, 0, 20, 0), scale),
    ])
    nonsquare_plan = _coverage_plan([
        _coverage_operation(
            "lower", _coverage_circle(0, 0, 1), scale),
    ])
    plans = [overlap_plan, unchanged_plan, nonsquare_plan]
    plan_shas = [hashlib.sha256(plan).hexdigest() for plan in plans]

    rows = []
    for index, (run_id, pristine_sha, raw, plan, plan_sha) in enumerate([
        ("overlap", first_sha, first, overlap_plan, plan_shas[0]),
        ("unchanged", first_sha, first, unchanged_plan, plan_shas[1]),
        ("nonsquare", second_sha, second, nonsquare_plan, plan_shas[2]),
    ]):
        row = _run(run_id, pristine_sha)
        row.update({
            "width": 4 if run_id != "nonsquare" else 3,
            "height": 4 if run_id != "nonsquare" else 6,
            "sample_count": 16 if run_id != "nonsquare" else 18,
            "source_byte_length": len(raw),
            "plan_json_base64": base64.b64encode(plan).decode("ascii"),
            "plan_sha256": plan_sha,
        })
        rows.append(row)
    manifest_doc = _manifest()
    manifest_doc["runs"] = rows
    return (parse_manifest(manifest_doc),
            {first_sha: first, second_sha: second},
            {hashlib.sha256(plan).hexdigest(): plan for plan in plans},
            rows, first_sha, second_sha)


def test_recompute_coverage_exercises_all_nine_predicates_from_file_inputs():
    manifest, pristine, plans, _rows, _first_sha, _second_sha = \
        _coverage_inputs()

    coverage = recompute_coverage(manifest, pristine, plans)

    assert coverage == {
        "non_square_map": True,
        "distinct_pristine_maps": True,
        "all_operations": True,
        "overlap_and_order": True,
        "unchanged_selected_samples": True,
        "saturation": True,
        "rect_and_circle": True,
        "byte2_diversity": True,
        "byte3_diversity": True,
    }
    assert coverage_passes(manifest, pristine, plans)

    # The full-u32 fixture path is what makes these two predicates meaningful:
    # both values are read from the decoded packed cells, not from s16 samples.
    grid = ted_terrain.read_height_grid(parse(pristine[_first_sha]))
    assert {(cell >> 16) & 0xFF for cell in grid.cells_u32} == {0x1C, 0x2D}
    assert {(cell >> 24) & 0xFF for cell in grid.cells_u32} == {0xDD, 0xEE}


_ALL_TRUE = {
    "non_square_map": True,
    "distinct_pristine_maps": True,
    "all_operations": True,
    "overlap_and_order": True,
    "unchanged_selected_samples": True,
    "saturation": True,
    "rect_and_circle": True,
    "byte2_diversity": True,
    "byte3_diversity": True,
}


def _byte_cells(n, b2, b3, low=lambda i: i):
    """Pack n u32 cells with controllable texture (byte-2) / light (byte-3)
    planes. b2/b3 are an int (uniform across cells) or a (a, b) pair (a on even
    index / low block, b otherwise). ``low(i)`` supplies the s16 low word."""
    cells = []
    for i in range(n):
        v2 = b2 if isinstance(b2, int) else (b2[0] if i % 2 == 0 else b2[1])
        v3 = b3 if isinstance(b3, int) else (b3[0] if (i // 2) % 2 == 0 else b3[1])
        cells.append((v3 << 24) | (v2 << 16) | (low(i) & 0xFFFF))
    return cells


def _cov_run(run_id, sha, raw, width, height, operations):
    plan = _coverage_plan(operations)
    row = _run(run_id, sha)
    row.update({
        "width": width,
        "height": height,
        "sample_count": width * height,
        "source_byte_length": len(raw),
        "plan_json_base64": base64.b64encode(plan).decode("ascii"),
        "plan_sha256": hashlib.sha256(plan).hexdigest(),
    })
    return row, plan


def _isolated_coverage(variant):
    """Build an all-nine-true coverage baseline, then flip EXACTLY the predicate
    named by *variant* (None keeps every predicate true). Each concern lives in
    its own run/region so a single knob flips one predicate without disturbing
    the others. Returns (manifest, pristine_by_sha, plan_by_sha, expected)."""
    S = ted_terrain.HEIGHT_SCALE
    # First (byte-diverse) map. Non-square only for the distinct variant, where
    # collapsing to one map must not also collapse non_square_map.
    first_w, first_h = (4, 8) if variant == "distinct_pristine_maps" else (4, 4)
    b2 = 0x1C if variant == "byte2_diversity" else (0x1C, 0x2D)
    b3 = 0xDD if variant == "byte3_diversity" else (0xDD, 0xEE)
    first = land_map(grid=height_grid(
        first_w, first_h, cells=_byte_cells(first_w * first_h, b2, b3)))
    first_sha = hashlib.sha256(first).hexdigest()

    op2 = "raise" if variant == "all_operations" else "lower"
    sat_h = 2 * S if variant == "saturation" else 1e9
    if variant == "overlap_and_order":
        # Every op selects a disjoint cell: no overlapping pair can reorder.
        overlap_ops = [
            _coverage_operation("set", _coverage_rect(0, 0, 20, 0), 5 * S),
            _coverage_operation("raise", _coverage_circle(40, 40, 1), 2 * S),
            _coverage_operation(op2, _coverage_rect(60, 60, 60, 60), S),
            _coverage_operation("raise", _coverage_circle(0, 40, 1), sat_h),
        ]
    elif variant == "rect_and_circle":
        # No circle anywhere; op0/op1 share one rect so ordering still matters.
        overlap_ops = [
            _coverage_operation("set", _coverage_rect(0, 0, 20, 0), 5 * S),
            _coverage_operation("raise", _coverage_rect(0, 0, 20, 0), 2 * S),
            _coverage_operation(op2, _coverage_rect(60, 60, 60, 60), S),
            _coverage_operation("raise", _coverage_rect(60, 60, 60, 60), sat_h),
        ]
    else:
        overlap_ops = [
            _coverage_operation("set", _coverage_rect(0, 0, 20, 0), 5 * S),
            _coverage_operation("raise", _coverage_circle(20, 0, 20), 2 * S),
            _coverage_operation(op2, _coverage_rect(60, 60, 60, 60), S),
            _coverage_operation("raise", _coverage_circle(60, 60, 1), sat_h),
        ]
    # cell1 keeps s16 == 1, so setting it to 1*S leaves it unchanged (selected >
    # changed). The unchanged variant sets it far away, so every cell changes.
    unch_h = 500 * S if variant == "unchanged_selected_samples" else S
    unchanged_ops = [_coverage_operation("set", _coverage_rect(0, 0, 20, 0), unch_h)]

    pristine = {first_sha: first}
    plans = {}
    rows = []
    for run_id, ops in (("overlap", overlap_ops), ("unchanged", unchanged_ops)):
        row, plan = _cov_run(run_id, first_sha, first, first_w, first_h, ops)
        rows.append(row)
        plans[row["plan_sha256"]] = plan

    third_op = "raise" if variant == "all_operations" else "lower"
    third_shape = (_coverage_rect(0, 0, 0, 0) if variant == "rect_and_circle"
                   else _coverage_circle(0, 0, 1))
    third_ops = [_coverage_operation(third_op, third_shape, S)]
    if variant == "distinct_pristine_maps":
        # Single map only: the third run rides the (non-square) first map.
        row, plan = _cov_run(
            "third", first_sha, first, first_w, first_h, third_ops)
    else:
        if variant == "non_square_map":
            second_w, second_h = 4, 4
            second = land_map(grid=height_grid(4, 4, samples=[9] * 16))
        elif variant == "byte2_diversity":
            second_w, second_h = 3, 6
            second = land_map(grid=height_grid(
                3, 6, cells=_byte_cells(18, 0x1C, 0x77, lambda i: i + 100)))
        elif variant == "byte3_diversity":
            second_w, second_h = 3, 6
            second = land_map(grid=height_grid(
                3, 6, cells=_byte_cells(18, 0x88, 0xDD, lambda i: i + 100)))
        else:
            second_w, second_h = 3, 6
            second = land_map(grid=height_grid(3, 6, samples=[2] * 18))
        second_sha = hashlib.sha256(second).hexdigest()
        pristine[second_sha] = second
        row, plan = _cov_run(
            "third", second_sha, second, second_w, second_h, third_ops)
    rows.append(row)
    plans[row["plan_sha256"]] = plan

    doc = _manifest()
    doc["runs"] = rows
    expected = dict(_ALL_TRUE)
    if variant is not None:
        expected[variant] = False
    return parse_manifest(doc), pristine, plans, expected


def test_recompute_coverage_all_true_baseline_via_isolated_builder():
    manifest, pristine, plans, expected = _isolated_coverage(None)
    assert recompute_coverage(manifest, pristine, plans) == expected
    assert coverage_passes(manifest, pristine, plans)


@pytest.mark.parametrize("variant", [
    "non_square_map",
    "distinct_pristine_maps",
    "all_operations",
    "overlap_and_order",
    "unchanged_selected_samples",
    "saturation",
    "rect_and_circle",
    "byte2_diversity",
    "byte3_diversity",
])
def test_recompute_coverage_isolates_each_predicate(variant):
    manifest, pristine, plans, expected = _isolated_coverage(variant)
    coverage = recompute_coverage(manifest, pristine, plans)
    # Exactly one predicate is false in this scenario (the named one). Asserting
    # the FULL vector — not just the named key — catches a predicate whose logic
    # is cross-wired to another predicate's inputs, which a single-key or a bare
    # all-true assertion would miss.
    assert coverage == expected
    assert [k for k, v in coverage.items() if not v] == [variant]


def test_pair_order_changes_ignores_isolated_diff_masked_by_saturation():
    # overlap_and_order must be judged on the ACTUAL pinned plan, not on any
    # overlapping pair in isolation. Counterexample (from the final review): a
    # sub-sample `lower` (0.5 s16) followed by two large `lower`s that both
    # saturate the pristine 32767 cell to the s16 floor. Under EVERY full-plan
    # pair swap the cell still finishes at -32768, so the pinned plan is
    # order-independent and _pair_order_changes must return False. Yet the first
    # two operations differ IN ISOLATION (-32763 vs -32762): round-half-to-even
    # resolves the 0.5-sample tie by operand parity, and the later saturation
    # masks the difference. The removed isolated-two-operation check would read
    # that isolated difference as order-sensitivity and wrongly return True, so
    # this False is a genuine discriminator between the sound and unsound
    # implementations.
    scale = ted_terrain.HEIGHT_SCALE
    raw = land_map(grid=height_grid(4, 4, samples=[32767] * 16))
    grid = ted_terrain.read_height_grid(parse(raw))
    region = {"shape": "rect", "x_min": 0, "y_min": 0, "x_max": 60, "y_max": 60}
    ops = [
        {"op": "lower", "region": region, "height": 0.5 * scale},
        {"op": "lower", "region": region, "height": 65529 * scale},
        {"op": "lower", "region": region, "height": 65529 * scale},
    ]
    plan = ted_sculpt.validate_plan({"operations": ops})
    result = ted_sculpt.apply_operations(grid, plan)
    computed = ted_sculpt_evidence.RunPredicates(
        run_id="mask", pristine_sha256="0" * 64, pristine_bytes=raw,
        grid=grid, plan=plan, result=result,
        changed_samples=frozenset(range(16)))

    # Every overlapping pair, swapped in the full plan, leaves the plane
    # identical: the pinned plan is order-independent.
    assert ted_sculpt_evidence._pair_order_changes(computed) is False

    # The False above is non-trivial: operations 0 and 1 ARE order-sensitive in
    # isolation, so an isolated-two-operation check would flip the result to True.
    def _isolated(i, j):
        return ted_sculpt.apply_operations(
            grid,
            ted_sculpt.SculptPlan((plan.operations[i], plan.operations[j])),
        ).new_s16

    assert _isolated(0, 1) != _isolated(1, 0)


@pytest.mark.parametrize("variant", [
    "non_square_map",
    "distinct_pristine_maps",
    "all_operations",
    "overlap_and_order",
    "unchanged_selected_samples",
    "saturation",
    "rect_and_circle",
    "byte2_diversity",
    "byte3_diversity",
])
def test_coverage_passes_false_for_each_isolated_recompute_false(variant):
    # For EVERY predicate in turn: when it alone recomputes false while the
    # declared contract stays all-true, coverage_passes must fail. This exercises
    # the actual gate (coverage_passes), not just recompute_coverage: dropping any
    # single predicate from coverage_passes' consumption loop would flip that
    # variant to true and pass CI. The `[k...] == [variant]` assertion proves
    # exactly one predicate (the named one) is false, so a failure can never be
    # confounded by a second predicate.
    manifest, pristine, plans, _expected = _isolated_coverage(variant)
    coverage = recompute_coverage(manifest, pristine, plans)
    assert [k for k, v in coverage.items() if not v] == [variant]
    assert coverage_passes(manifest, pristine, plans) is False




def test_coverage_passes_requires_all_declared_contract_values_true():
    manifest, pristine, plans, _rows, _first_sha, _second_sha = \
        _coverage_inputs()
    contract = replace(manifest.coverage_contract, saturation=False)
    manifest_with_false_contract = replace(
        manifest, coverage_contract=contract)

    assert coverage_passes(
        manifest_with_false_contract, pristine, plans) is False


def _relation_t2(probe_a=(0.0, 0.0, 0), probe_b=(20.0, 0.0, 1),
                 *, threshold=10):
    return {
        "canonical_artifact_name": "relation-artifact",
        "camera_viewpoints": [
            {"name": "overview", "x": 0, "y": 0, "z": 10,
             "yaw": 0, "pitch": -20},
        ],
        "probes": [
            {
                "name": "high",
                "x": probe_a[0], "y": probe_a[1],
                "sample_index": probe_a[2],
                "relation": {
                    "reference_probe": "low",
                    "comparison": "self-minus-reference-gte",
                    "threshold": threshold,
                },
            },
            {
                "name": "low",
                "x": probe_b[0], "y": probe_b[1],
                "sample_index": probe_b[2],
                "relation": {
                    "reference_probe": "high",
                    "comparison": "self-minus-reference-lte",
                    "threshold": 0,
                },
            },
        ],
        "capture_procedure": {
            "kind": "foreground-verified-postmessage-capture/1",
            "steps": ["capture the pinned viewpoint"],
        },
        "oracle": {
            "load": "must-succeed",
            "capture": "must-succeed",
            "visual_relief_confirmation": "must-succeed",
            "recomputed_height_relations": "all-must-pass",
        },
    }


def _make_t2_run(plan, t2, samples=None):
    if samples is None:
        samples = [0] * 16
    raw = land_map(grid=height_grid(4, 4, samples=samples))
    plan_bytes = canonical_json_bytes({"operations": plan})
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    grid = ted_terrain.read_height_grid(parse(raw))
    sculpt_plan = ted_sculpt.validate_plan({"operations": plan})
    result = ted_sculpt.apply_operations(grid, sculpt_plan)
    staged = ted_terrain.write_height_grid(
        parse(raw), grid, result.new_s16).to_bytes(use_cache=False)
    row = _run("relation", hashlib.sha256(raw).hexdigest())
    row.update({
        "width": 4,
        "height": 4,
        "sample_count": 16,
        "source_byte_length": len(raw),
        "plan_json_base64": base64.b64encode(plan_bytes).decode("ascii"),
        "plan_sha256": plan_sha,
        "expected_counts": {
            "cells_selected": result.cells_selected,
            "cells_changed": result.cells_changed,
            "clamped_cells": result.clamped_cells,
        },
        "expected_height_world_range": {
            "before": {"minimum": result.before_range[0],
                        "maximum": result.before_range[1]},
            "after": {"minimum": result.after_range[0],
                       "maximum": result.after_range[1]},
        },
        "expected_staged_sha256": hashlib.sha256(staged).hexdigest(),
        "expected_promoted_sha256": hashlib.sha256(staged).hexdigest(),
        "t2": t2,
    })
    second = copy.deepcopy(row)
    second["run_id"] = "relation-second"
    second["artifact_id"] = "artifact-relation-second"
    second["plan_id"] = "plan-relation-second"
    second["t2"]["canonical_artifact_name"] = "relation-artifact-second"
    doc = _manifest()
    doc["runs"] = [row, second]
    return parse_manifest(doc).runs[0], raw, plan_bytes


def _transition_plan():
    scale = ted_terrain.HEIGHT_SCALE
    return [
        _coverage_operation(
            "set", _coverage_rect(0, 0, 0, 0), 100 * scale),
        _coverage_operation(
            "raise", _coverage_rect(20, 0, 20, 0), scale),
    ]


def test_t2_relation_recompute_and_precheck_require_a_real_positive_transition():
    run, pristine, plan = _make_t2_run(
        _transition_plan(), _relation_t2())

    relations = recompute_t2_relations(run, pristine, plan)
    precheck = t2_precheck(run, pristine, plan)

    assert all(isinstance(relation, RelationResult) for relation in relations)
    assert relations[0].pristine_passes is False
    assert relations[0].sculpted_passes is True
    assert isinstance(precheck, T2Precheck)
    assert precheck.identity_tuple == (
        run.run_id, run.pristine_sha256, run.plan_sha256,
        run.expected_staged_sha256)
    assert precheck.changed_samples == frozenset({0, 1})
    assert precheck.cells_selected == 2
    assert precheck.cells_changed == 2
    assert precheck.clamped_cells == 0
    assert precheck.computed_staged_sha256 == run.expected_staged_sha256


def test_t2_precheck_rejects_relations_without_pristine_to_sculpted_transition():
    scale = ted_terrain.HEIGHT_SCALE
    unchanged_relation_plan = [
        _coverage_operation(
            "raise", _coverage_rect(0, 0, 20, 0), 5 * scale),
    ]
    run, pristine, plan = _make_t2_run(
        unchanged_relation_plan, _relation_t2(threshold=1), samples=[
            2, 0, *([0] * 14)])

    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(run, pristine, plan)
    # This data makes every sculpted relation *pass*, so the only gate that can
    # refuse is the missing positive-threshold pristine->sculpted transition.
    # Asserting the exact class prevents a broken relation evaluation (which
    # would raise relation-failed) from silently satisfying this test.
    assert excinfo.value.error_class == "missing-positive-relation-transition"


def test_t2_precheck_requires_every_probe_to_be_changed():
    t2 = _relation_t2(probe_b=(40.0, 0.0, 2))
    run, pristine, plan = _make_t2_run(_transition_plan(), t2)

    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(run, pristine, plan)
    assert excinfo.value.error_class == "probe-not-changed"


def test_t2_precheck_requires_probe_coordinates_to_match_grid_world():
    t2 = _relation_t2(probe_a=(1.0, 0.0, 0))
    run, pristine, plan = _make_t2_run(_transition_plan(), t2)

    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(run, pristine, plan)
    assert excinfo.value.error_class == "probe-coordinate-mismatch"


# The refusal gates below are only reachable by constructing a Run whose declared
# values disagree with the recomputed facts. parse_manifest forbids most such
# rows, so each test uses dataclasses.replace to bypass parse and hit the gate
# directly; each fails if its check in t2_precheck were removed.
def test_t2_precheck_rejects_declared_promoted_not_equal_staged():
    run, pristine, plan = _make_t2_run(_transition_plan(), _relation_t2())
    tampered = replace(run, expected_promoted_sha256=SHA_B)
    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(tampered, pristine, plan)
    assert excinfo.value.error_class == "artifact-mismatch"


def test_t2_precheck_rejects_wrong_expected_staged_sha():
    run, pristine, plan = _make_t2_run(_transition_plan(), _relation_t2())
    tampered = replace(run, expected_staged_sha256=SHA_B,
                       expected_promoted_sha256=SHA_B)
    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(tampered, pristine, plan)
    assert excinfo.value.error_class == "staged-hash-mismatch"


def test_t2_precheck_rejects_wrong_expected_counts():
    run, pristine, plan = _make_t2_run(_transition_plan(), _relation_t2())
    tampered = replace(run, expected_counts=replace(
        run.expected_counts,
        cells_changed=run.expected_counts.cells_changed + 1))
    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(tampered, pristine, plan)
    assert excinfo.value.error_class == "expected-count-mismatch"


def test_t2_precheck_rejects_wrong_expected_ranges():
    run, pristine, plan = _make_t2_run(_transition_plan(), _relation_t2())
    after = run.expected_height_world_range.after
    tampered = replace(run, expected_height_world_range=replace(
        run.expected_height_world_range,
        after=replace(after, maximum=after.maximum + 1.0)))
    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(tampered, pristine, plan)
    assert excinfo.value.error_class == "expected-range-mismatch"


def test_t2_precheck_rejects_relation_false_on_sculpted_plane():
    # The high probe ends up BELOW its reference after sculpt, so its gte
    # relation is false on the sculpted plane; the all-relations gate must
    # refuse before the positive-transition gate is even reached.
    run, pristine, plan = _make_t2_run(
        _transition_plan(),
        _relation_t2(probe_a=(20.0, 0.0, 1), probe_b=(0.0, 0.0, 0),
                     threshold=10))
    with pytest.raises(EvidenceError) as excinfo:
        t2_precheck(run, pristine, plan)
    assert excinfo.value.error_class == "relation-failed"
