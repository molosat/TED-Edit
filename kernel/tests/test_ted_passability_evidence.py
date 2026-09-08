import base64
import hashlib
import json

import pytest

from eaw_formats import ted_passability as tp
from eaw_formats import ted_passability_evidence as pe
from eaw_formats.ted_sculpt_evidence import EvidenceError
import ted_fixtures as fx
from ted_fixtures import passability_evidence_docs
from ted_fixtures import passability_movement_docs


def _only_runs(manifest, run_ids):
    return pe.Manifest(**{**manifest.__dict__, "runs": tuple(
        r for r in manifest.runs if r.run_id in run_ids)})


def _inputs(tmp_path, **kw):
    manifest_path, _archive, _first, doc = passability_evidence_docs(tmp_path, **kw)
    manifest = pe.parse_manifest(json.loads(manifest_path.read_bytes()))
    pristine = {}
    for name in ("first.ted", "second.ted"):
        raw = (tmp_path / "maps" / name).read_bytes()
        pristine[hashlib.sha256(raw).hexdigest()] = raw
    plans = {}
    for run in doc["runs"]:
        raw = base64.b64decode(run["plan_json_base64"])
        plans[hashlib.sha256(raw).hexdigest()] = raw
    return manifest, pristine, plans, doc


def test_parse_manifest_round_trips_the_fixture(tmp_path):
    manifest, _p, _q, doc = _inputs(tmp_path)
    assert manifest.schema == pe.MANIFEST_SCHEMA == "ted-passability-manifest/1"
    assert len(manifest.runs) == 3
    run = manifest.runs[0]
    assert run.expected_codes_written == (pe.ExpectedCode(1, "Clear"), pe.ExpectedCode(256, "Impassable"))
    assert run.expected_operations[1].code.value == 256 and run.expected_operations[1].from_code is None
    assert manifest.runs[1].expected_operations[0].from_code == pe.ExpectedCode(1, "Clear")
    assert run.t2.probes[0].expected_code == 256


@pytest.mark.parametrize("mutate, error_class", [
    (lambda d: d.__setitem__("schema", "ted-layer-paint-manifest/1"), "invalid-schema"),
    (lambda d: d["runs"][0].__setitem__("extra", 1), "invalid-schema"),
    (lambda d: d["runs"][0]["t2"].__setitem__("probes", []), "invalid-probes"),
    # heightfield index of vertex (1,1) on 4x4 is 5, storage index is also 5;
    # vertex (2,1): heightfield 6, storage 9 -> mismatch
    (lambda d: d["runs"][0]["t2"]["probes"][0].update({"x": 40.0, "y": 20.0, "sample_index": 6}), "probe-index-mismatch"),
    (lambda d: d["runs"][0]["t2"]["probes"][0].__setitem__("expected_code", 0x777), "invalid-probe"),
    (lambda d: d["runs"][0]["t2"]["probes"][0].__setitem__("expected_code", d["runs"][0]["t2"]["probes"][0]["expected_pristine_code"]), "invalid-probe"),
    (lambda d: d["runs"][0]["t2"]["oracle"].__setitem__("movement_oracle", "true"), "invalid-oracle"),
    (lambda d: d["runs"][0]["t2"]["oracle"].__setitem__("recomputed_code_relations", "x"), "invalid-oracle"),
    (lambda d: d["runs"][0]["expected_codes_written"].reverse(), "invalid-run"),
    (lambda d: d["runs"][0]["expected_codes_written"].append({"value": 256, "name": "Impassable"}), "invalid-run"),
    (lambda d: d["runs"][0]["expected_codes_written"][0].__setitem__("name", "Steep"), "invalid-run"),
    (lambda d: d["runs"][0]["expected_codes_written"][0].__setitem__("value", 4), "invalid-run"),
    (lambda d: d["runs"][0]["expected_codes_written"][0].__setitem__("value", 288), "invalid-run"),
    (lambda d: d["runs"][0]["expected_operations"][0]["code"].__setitem__("value", 4), "invalid-run"),
    (lambda d: d["runs"][1]["expected_operations"][0]["from"].__setitem__("value", 288), "invalid-run"),
    (lambda d: d["runs"][0]["expected_operations"][0].pop("from"), "invalid-schema"),
    (lambda d: d["coverage_contract"].__setitem__("multi_code", False), "invalid-coverage-contract"),
    (lambda d: d["runs"][0]["t2"]["probes"][0].__setitem__("x", "bad"), "invalid-probe"),
    (lambda d: d["runs"][0]["t2"]["probes"][0].__setitem__("x", 5), "invalid-probe"),
    # run[0] is 4x4 (world 0..60 by 20): x=80 -> ix=4 is outside the grid
    (lambda d: d["runs"][0]["t2"]["probes"][0].__setitem__("x", 80.0), "invalid-probe"),
    (lambda d: d["runs"][0]["t2"]["capture_procedure"].__setitem__("kind", "bogus-capture/1"),
     "invalid-capture-procedure"),
    (lambda d: d["runs"].__setitem__(1, {**d["runs"][1], "run_id": d["runs"][0]["run_id"]}),
     "invalid-run"),
])
def test_parse_manifest_refusals(tmp_path, mutate, error_class):
    _m, _p, _q, doc = _inputs(tmp_path)
    mutate(doc)
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == error_class


def test_parse_manifest_refuses_a_duplicate_run_id_by_message(tmp_path):
    # invalid-run is shared by several branches; pin the duplicate-run_id one.
    _m, _p, _q, doc = _inputs(tmp_path)
    doc["runs"][1] = {**doc["runs"][1], "run_id": doc["runs"][0]["run_id"]}
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "invalid-run"
    assert "run_id values must be distinct" in str(info.value)


def test_parse_manifest_admits_legacy_code_on_a_probe(tmp_path):
    # KNOWN_CODES (used by _expected_code) excludes the legacy code 0x4, but
    # _probe_code admits the whole PRESERVED_CODES set, legacy included: a
    # probe's expected_pristine_code of 4 must parse, not refuse.
    _m, _p, _q, doc = _inputs(tmp_path)
    doc["runs"][0]["t2"]["probes"][0]["expected_pristine_code"] = 4
    manifest = pe.parse_manifest(doc)
    assert manifest.runs[0].t2.probes[0].expected_pristine_code == 4


def test_compute_run_error_classes(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    run = manifest.runs[0]
    pristine_bytes = pristine[run.pristine_sha256]
    plan_bytes = plans[run.plan_sha256]

    with pytest.raises(EvidenceError) as info:
        pe._compute_run(run, bytes(len(pristine_bytes)), plan_bytes)
    assert info.value.error_class == "pristine-hash-mismatch"

    with pytest.raises(EvidenceError) as info:
        pe._compute_run(
            pe.Run(**{**run.__dict__, "source_byte_length": run.source_byte_length + 1}),
            pristine_bytes, plan_bytes)
    assert info.value.error_class == "source-length-mismatch"

    with pytest.raises(EvidenceError) as info:
        pe._compute_run(run, pristine_bytes, b"{}")
    assert info.value.error_class == "plan-hash-mismatch"

    with pytest.raises(EvidenceError) as info:
        pe._compute_run(
            pe.Run(**{**run.__dict__, "width": run.width + 1}),
            pristine_bytes, plan_bytes)
    assert info.value.error_class == "grid-dimensions-mismatch"

    broken = fx.passability_map(width=run.width, height=run.height, extra_terrain=b"")
    broken_run = pe.Run(**{
        **run.__dict__,
        "pristine_sha256": hashlib.sha256(broken).hexdigest(),
        "source_byte_length": len(broken)})
    with pytest.raises(EvidenceError) as info:
        pe._compute_run(broken_run, broken, plan_bytes)
    assert info.value.error_class == "passability-grid-unreadable"

    # decode_plan_bytes already requires generic UTF-8 JSON, so a plan that
    # fails only the passability grammar (validate_plan) is what actually
    # exercises this except clause rather than the earlier decode step.
    bad_plan_bytes = b'{"operations": []}'
    bad_plan_run = pe.Run(**{
        **run.__dict__,
        "plan_json_base64": base64.b64encode(bad_plan_bytes).decode("ascii"),
        "plan_sha256": hashlib.sha256(bad_plan_bytes).hexdigest()})
    with pytest.raises(EvidenceError) as info:
        pe._compute_run(bad_plan_run, pristine_bytes, bad_plan_bytes)
    assert info.value.error_class == "passability-recompute-failed"


def test_recompute_coverage_all_true(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    coverage = pe.recompute_coverage(manifest, pristine, plans)
    assert list(coverage) == list(pe.COVERAGE_ORDER) and all(coverage.values()), coverage
    assert pe.coverage_passes(manifest, pristine, plans) is True


@pytest.mark.parametrize("keep, false_keys", [
    (("overlap", "nonsquare"), {"paint_and_replace", "name_and_value_addressing"}),
    (("overlap", "replace"), {"non_square_map", "distinct_pristine_maps"}),
    (("replace", "nonsquare"), {"rect_and_circle", "overlap_and_order",
                                "replace_unchanged_samples", "multi_code"}),
])
def test_coverage_negatives_by_dropping_runs(tmp_path, keep, false_keys):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    coverage = pe.recompute_coverage(_only_runs(manifest, keep), pristine, plans)
    assert {k for k, v in coverage.items() if not v} == false_keys
    assert pe.coverage_passes(_only_runs(manifest, keep), pristine, plans) is False


def test_coverage_negative_impassable_written(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path, target_name="Water", target_value=32)
    coverage = pe.recompute_coverage(manifest, pristine, plans)
    assert {k for k, v in coverage.items() if not v} == {"impassable_written"}


def test_coverage_negative_heightfield_preserved(tmp_path, monkeypatch):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    real = tp.write_passability_grid

    def flipping(ted, grid, codes):
        out = real(ted, grid, codes)
        cells = out.find_all((("c", 1), ("c", 0x101), ("c", 5)))[0]
        payload = bytearray(cells.body.payload); payload[0] ^= 1
        cells.body.payload = bytes(payload)
        return out
    monkeypatch.setattr(tp, "write_passability_grid", flipping)
    coverage = pe.recompute_coverage(manifest, pristine, plans)
    assert coverage["heightfield_preserved"] is False
    assert pe.coverage_passes(manifest, pristine, plans) is False


def test_t2_precheck_passes_on_the_fixture(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    run = manifest.runs[0]
    pre = pe.t2_precheck(run, pristine[run.pristine_sha256], plans[run.plan_sha256])
    assert pre.identity_tuple == (run.run_id, run.pristine_sha256, run.plan_sha256, run.passability_sha256)
    assert pre.codes_written == (1, 256) and pre.cells_already_target == 1
    assert all(rel.passes for rel in pre.relations)
    assert pre.computed_staged_sha256 == run.expected_staged_sha256


@pytest.mark.parametrize("mutate, error_class", [
    (lambda r: {**r, "expected_counts": pe.ExpectedCounts(1, 1, 0)}, "expected-counts-mismatch"),
    (lambda r: {**r, "expected_codes_written": (pe.ExpectedCode(256, "Impassable"),)}, "expected-codes-mismatch"),
    (lambda r: {**r, "expected_operations": (r["expected_operations"][1], r["expected_operations"][0])}, "expected-codes-mismatch"),
    (lambda r: {**r, "expected_staged_sha256": "0" * 64}, "staged-hash-mismatch"),
    (lambda r: {**r, "expected_promoted_sha256": "0" * 64}, "promoted-hash-mismatch"),
    (lambda r: {**r, "passability_sha256": "0" * 64}, "passability-sha256-mismatch"),
])
def test_t2_precheck_refusals(tmp_path, mutate, error_class):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    run = manifest.runs[0]
    bad = pe.Run(**mutate(run.__dict__))
    with pytest.raises(EvidenceError) as info:
        pe.t2_precheck(bad, pristine[run.pristine_sha256], plans[run.plan_sha256])
    assert info.value.error_class == error_class


def test_t2_precheck_relation_failures(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    run = manifest.runs[0]
    probe = run.t2.probes[0]
    wrong = pe.Probe(probe.name, probe.x, probe.y, probe.sample_index,
                     probe.expected_pristine_code, 32)
    bad = pe.Run(**{**run.__dict__, "t2": pe.T2(run.t2.canonical_artifact_name, (wrong,),
                                              run.t2.control_probes, run.t2.capture_steps)})
    with pytest.raises(EvidenceError) as info:
        pe.t2_precheck(bad, pristine[run.pristine_sha256], plans[run.plan_sha256])
    assert info.value.error_class == "t2-relation-failed"


def test_coverage_passes_fails_closed_on_evidence_errors(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    # missing pristine bytes -> missing-input inside recompute -> False, never raises
    assert pe.coverage_passes(manifest, {}, plans) is False
    # pristine bytes that do not match the pinned hash -> pristine-hash-mismatch -> False, never raises
    run = manifest.runs[0]
    with pytest.raises(pe.EvidenceError):
        pe.recompute_coverage(manifest, {**pristine, run.pristine_sha256: b"\x00" * len(pristine[run.pristine_sha256])}, plans)
    assert pe.coverage_passes(manifest, {**pristine, run.pristine_sha256: b"\x00" * 4}, plans) is False


def test_recompute_wraps_parse_failures_as_passability_grid_unreadable(tmp_path, monkeypatch):
    from eaw_formats.ted_format import TedParseError
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    monkeypatch.setattr(pe, "parse", lambda raw: (_ for _ in ()).throw(TedParseError("boom", 0, ())))
    with pytest.raises(pe.EvidenceError) as info:
        pe.recompute_coverage(manifest, pristine, plans)
    assert info.value.error_class == "passability-grid-unreadable"
    assert pe.coverage_passes(manifest, pristine, plans) is False


def test_t2_precheck_control_on_a_selected_but_unchanged_vertex_fails(tmp_path):
    manifest, pristine, plans, _doc = _inputs(tmp_path)
    run = manifest.runs[0]                      # "overlap"
    bad_control = pe.ControlProbe("c", 20.0, 0.0, 4)   # vertex (1,0): storage 1*4+0
    bad = pe.Run(**{**run.__dict__, "t2": pe.T2(run.t2.canonical_artifact_name, run.t2.probes,
                                              (bad_control,), run.t2.capture_steps)})
    with pytest.raises(EvidenceError) as info:
        pe.t2_precheck(bad, pristine[run.pristine_sha256], plans[run.plan_sha256])
    assert info.value.error_class == "t2-relation-failed"
    # the same vertex is in the selection but not in the changed set
    row = pe._compute_run(run, pristine[run.pristine_sha256], plans[run.plan_sha256])
    assert 4 in row.result.selected and 4 not in row.changed_samples


def test_shipped_v1_fixture_still_parses_and_reports_no_movement(tmp_path):
    manifest, _p, _q, _doc = _inputs(tmp_path)
    assert manifest.schema == "ted-passability-manifest/1"
    assert manifest.movement_enabled is False
    assert manifest.calibrations == ()
    assert all(run.movement is None for run in manifest.runs)
