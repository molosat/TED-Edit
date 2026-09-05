import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_paint_evidence as pe
from eaw_formats.ted_sculpt_evidence import canonical_json_bytes, EvidenceError
from ted_fixtures import paint_evidence_docs


def _only_runs(manifest, run_ids):
    """Return a copy of manifest trimmed to just the given run_ids, in the
    manifest's original order. Used to build deliberately deficient inputs
    for coverage-predicate negative tests."""
    return pe.Manifest(**{**manifest.__dict__, "runs": tuple(
        r for r in manifest.runs if r.run_id in run_ids)})


def _inputs(tmp_path):
    manifest_path, archive_path, _first, doc = paint_evidence_docs(tmp_path)
    manifest = pe.parse_manifest(json.loads(manifest_path.read_bytes()))
    maps = tmp_path / "maps"
    pristine = {}
    for name in ("first.ted", "second.ted"):
        raw = (maps / name).read_bytes()
        pristine[hashlib.sha256(raw).hexdigest()] = raw
    plans = {}
    for run in doc["runs"]:
        import base64
        raw = base64.b64decode(run["plan_json_base64"])
        plans[hashlib.sha256(raw).hexdigest()] = raw
    return manifest, pristine, plans, doc


def test_parse_manifest_round_trips_the_fixture(tmp_path):
    manifest, _p, _q, doc = _inputs(tmp_path)
    assert manifest.schema == pe.MANIFEST_SCHEMA
    assert len(manifest.runs) == 3
    assert manifest.runs[0].expected_layers[0].slot == 2
    assert manifest.runs[1].t2.probes[0].expected_slot == 5


@pytest.mark.parametrize("mutate, error_class", [
    (lambda d: d.__setitem__("schema", "x"), "invalid-schema"),
    (lambda d: d["runs"][0].__setitem__("extra", 1), "invalid-schema"),
    (lambda d: d["runs"][0]["expected_counts"].__setitem__("clamped_cells", 0), "invalid-schema"),
    (lambda d: d["runs"][0]["t2"].__setitem__("probes", []), "invalid-probes"),
    (lambda d: d["runs"][0]["t2"]["probes"][0].__setitem__("sample_index", 999), "invalid-probe"),
    (lambda d: d["runs"][0]["t2"]["probes"][0].__setitem__("x", 7.0), "invalid-probe"),
    (lambda d: d["coverage_contract"].__setitem__("multi_slot", False), "invalid-coverage-contract"),
])
def test_parse_manifest_refusals(tmp_path, mutate, error_class):
    _m, _p, _q, doc = _inputs(tmp_path)
    mutate(doc)
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == error_class


def test_recompute_coverage_all_true_on_the_fixture(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    coverage = pe.recompute_coverage(manifest, pristine, plans)
    assert set(coverage) == set(pe.COVERAGE_ORDER)
    assert all(coverage.values()), coverage
    assert pe.coverage_passes(manifest, pristine, plans) is True


@pytest.mark.parametrize("drop_run, false_key", [
    # "replace" is the only run with a "replace" op; dropping it leaves only
    # "paint" ops.
    ("replace", "paint_and_replace"),
    # "nonsquare" is the only run whose grid is not square.
    ("nonsquare", "non_square_map"),
    # "overlap" is the only run with a RectRegion op (its other op, and both
    # ops in the other two runs, are CircleRegion).
    ("overlap", "rect_and_circle"),
    # "overlap" is the only run whose fixture result has
    # cells_already_target > 0 (the rect paint's corner cells are re-hit by
    # the circle paint of the same slot).
    ("overlap", "replace_unchanged_samples"),
    # "overlap" is the only run with two ops whose selections overlap, so it
    # is the only run where swapping op order changes the outcome; the other
    # two runs are single-op plans with no pair to reorder.
    ("overlap", "overlap_and_order"),
    # "overlap" writes slots {0, 2}; the other two runs both only write slot
    # 5, so dropping "overlap" collapses the written-slot set to size 1.
    ("overlap", "multi_slot"),
    # "nonsquare" is the only run pointed at second.ted; "overlap" and
    # "replace" both point at first.ted, so dropping "nonsquare" leaves a
    # single distinct pristine map.
    ("nonsquare", "distinct_pristine_maps"),
])
def test_recompute_coverage_negatives(tmp_path, drop_run, false_key):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    trimmed = _only_runs(manifest, {r.run_id for r in manifest.runs} - {drop_run})
    coverage = pe.recompute_coverage(trimmed, pristine, plans)
    assert coverage[false_key] is False
    assert pe.coverage_passes(trimmed, pristine, plans) is False


@pytest.mark.parametrize("keep_run", ["replace", "nonsquare"])
def test_recompute_coverage_name_and_index_addressing_false_for_single_style(tmp_path, keep_run):
    """No single run-drop falsifies name_and_index_addressing: the "overlap"
    run alone references a layer by both name ("W_Mnt00") and index (0), so
    it keeps the predicate True as long as it is present. Trimming to just
    "replace" (layer=5, from=0 - index-only) or just "nonsquare"
    (layer="W_Ice_00" - name-only) leaves refs of a single addressing style,
    falsifying the predicate."""
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    trimmed = _only_runs(manifest, {keep_run})
    coverage = pe.recompute_coverage(trimmed, pristine, plans)
    assert coverage["name_and_index_addressing"] is False
    assert pe.coverage_passes(trimmed, pristine, plans) is False


def test_recompute_coverage_byte013_preserved_false_via_monkeypatched_staged_read(tmp_path, monkeypatch):
    """byte013_preserved compares the pristine grid's bytes 0/1/3 against a
    re-parse of the staged bytes produced by the public write_layer_indices
    writer. That writer is guaranteed by construction to leave bytes 0/1/3
    untouched (it only rewrites byte 2, the layer slot), so no manifest/plan
    input reachable through the public API can ever make this predicate
    False - it is unfalsifiable through the writer seam. To exercise the
    False branch, monkeypatch the read_grid_bytes seam that
    _byte013_preserved uses to re-read the staged bytes, so the "staged"
    read comes back with byte 0 of its first cell flipped versus the
    pristine grid, while the pristine-side read (a different `where` value)
    is left untouched and every other predicate is unaffected."""
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    real_read_grid_bytes = pe.read_grid_bytes

    def fake_read_grid_bytes(raw_bytes, where):
        grid = real_read_grid_bytes(raw_bytes, where)
        if where == "staged":
            tampered = (grid.cells_u32[0] ^ 0x01,) + grid.cells_u32[1:]
            grid = dataclasses.replace(grid, cells_u32=tampered)
        return grid

    monkeypatch.setattr(pe, "read_grid_bytes", fake_read_grid_bytes)
    coverage = pe.recompute_coverage(manifest, pristine, plans)
    assert coverage["byte013_preserved"] is False
    assert {k: v for k, v in coverage.items() if k != "byte013_preserved"} == {
        key: True for key in pe.COVERAGE_ORDER if key != "byte013_preserved"}
    assert pe.coverage_passes(manifest, pristine, plans) is False


def test_t2_precheck_passes_and_binds_hashes(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    for run in manifest.runs:
        pre = pe.t2_precheck(run, pristine[run.pristine_sha256], plans[run.plan_sha256])
        assert pre.computed_staged_sha256 == run.expected_staged_sha256
        assert all(r.passes for r in pre.relations)
        assert pre.cells_changed > 0


def test_t2_precheck_refuses_wrong_expected_slot_and_tampered_bytes(tmp_path):
    manifest, pristine, plans, doc = _inputs(tmp_path)
    run = manifest.runs[0]
    with pytest.raises(EvidenceError) as info:
        pe.t2_precheck(run, pristine[run.pristine_sha256] + b"\x00", plans[run.plan_sha256])
    assert info.value.error_class == "pristine-hash-mismatch"
    doc["runs"][0]["t2"]["probes"][0]["expected_slot"] = 63
    bad = pe.parse_manifest(doc).runs[0]
    with pytest.raises(EvidenceError) as info:
        pe.t2_precheck(bad, pristine[bad.pristine_sha256], plans[bad.plan_sha256])
    assert info.value.error_class == "t2-relation-failed"
    doc["runs"][0]["t2"]["probes"][0]["expected_slot"] = run.t2.probes[0].expected_slot
    doc["runs"][0]["expected_counts"]["cells_changed"] += 1
    bad = pe.parse_manifest(doc).runs[0]
    with pytest.raises(EvidenceError) as info:
        pe.t2_precheck(bad, pristine[bad.pristine_sha256], plans[bad.plan_sha256])
    assert info.value.error_class == "expected-counts-mismatch"
