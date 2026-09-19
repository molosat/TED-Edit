"""Phase 3 slice B2: the ``ted-build-manifest/1`` harness in
``eaw_formats.ted_build_evidence``.

Design: the design notes
section 6, modelled on the ``canvas-evidence`` suite. Synthetic fixtures
only: every byte comes from ``test_ted_build.build_env``, never from a real
game map. The CLI rows live in the kernel CLI tests.
"""
import hashlib
import json
from pathlib import Path

import pytest

import test_ted_build as tb
from eaw_formats import ted_build, ted_build_evidence, ted_edit, ted_terrain


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_ref(path, sha256=None) -> dict:
    """A manifest ``{path, sha256}`` pin, relative to the manifest's own
    directory (the CLI resolves a row's paths against it)."""
    return {"path": Path(path).name,
            "sha256": sha256 if sha256 is not None else sha256_of(path)}


def resolver(base):
    def resolve(path):
        candidate = Path(path)
        return candidate if candidate.is_absolute() else Path(base) / candidate
    return resolve


def manifest_doc(rows, *, wave="P3-0") -> dict:
    return {"schema": ted_build_evidence.MANIFEST_SCHEMA, "wave": wave,
            "rows": list(rows)}


def build_row(plan, expected, *, row_id="P3-0b", variant=None,
              plan_sha=None, expected_sha=None) -> dict:
    row = {"id": row_id, "kind": "build",
           "inputs": {"plan": file_ref(plan, plan_sha)},
           "expected": file_ref(expected, expected_sha)}
    if variant is not None:
        row["variant"] = variant
    return row


def staged_bytes(root, out, doc, *, name="plan.json"):
    """The staged bytes of every variant of ``doc``, through the builder's
    own dry run -- the oracle each manifest row is written against."""
    staged = {}
    ted_build.run_build(tb.write_plan(root, doc, name), out, dry_run=True,
                        staged_sink=staged.__setitem__)
    return staged


def evidence_env(tmp_path, monkeypatch, *, doc=None, variants=None):
    """``(root, out, plan path, {variant id: expected path})``.

    The plan, its inputs, the expected artifacts and the manifest all live in
    ``root`` so a row's relative paths resolve the way the CLI resolves them.
    """
    root, out = tb.build_env(tmp_path, monkeypatch)
    if doc is None:
        doc = tb.plan_doc(stages=[tb.SCULPT_STAGE], variants=variants)
    staged = staged_bytes(root, out, doc)
    expected = {}
    for variant_id, raw in staged.items():
        path = root / f"expected-{variant_id}.ted"
        path.write_bytes(raw)
        expected[variant_id] = path
    return root, out, root / "plan.json", expected


def ledger_for(root, rows):
    manifest = ted_build_evidence.parse_manifest(manifest_doc(rows))
    return ted_build_evidence.build_ledger(manifest, resolver(root))


def only_row(root, rows):
    report = ledger_for(root, rows)
    assert len(report["rows"]) == 1
    return report["rows"][0]


# --- a passing build row -----------------------------------------------------


def test_a_build_row_whose_staged_bytes_match_expected_passes(
        tmp_path, monkeypatch):
    """Section 6: the row drives the stage kernels with ``dry_run=True`` and
    compares the staged bytes with ``expected``."""
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    report = ledger_for(root, [build_row(plan, expected["default"])])

    assert report["schema"] == "ted-build-ledger/1"
    assert report["wave"] == "P3-0" and report["verdict"] == "PASS"
    row = report["rows"][0]
    assert row == {
        "id": "P3-0b", "kind": "build", "verdict": "PASS", "detail": None,
        "recomputed": {
            "plan_sha256": sha256_of(plan),
            "expected_sha256": sha256_of(expected["default"]),
            "variant": "default", "stages": 1,
            "staged_sha256": sha256_of(expected["default"])}}
    assert report["manifest_sha256"] == (
        ted_build_evidence.canonical_json_sha256(
            manifest_doc([build_row(plan, expected["default"])])))


def test_a_variant_key_selects_which_variant_the_expected_bytes_are(
        tmp_path, monkeypatch):
    """A multi-variant plan needs the row's ``variant`` key; without it the
    row is a FAIL, not a guess."""
    root, _out, plan, expected = evidence_env(
        tmp_path, monkeypatch, variants=tb.TWO_VARIANTS)
    passing = only_row(root, [build_row(plan, expected["s2"], variant="s2")])
    assert passing["verdict"] == "PASS"
    assert passing["recomputed"]["variant"] == "s2"

    ambiguous = only_row(root, [build_row(plan, expected["s2"])])
    assert ambiguous["verdict"] == "FAIL"
    assert "expands to 2 variants" in ambiguous["detail"]

    unknown = only_row(root, [build_row(plan, expected["s2"], variant="s9")])
    assert unknown["verdict"] == "FAIL"
    assert "build refused (unknown-variant)" in unknown["detail"]


# --- fail-closed evidence faults ---------------------------------------------


def test_a_byte_mismatch_fails_with_the_first_difference_offset(
        tmp_path, monkeypatch):
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    raw = bytearray(expected["default"].read_bytes())
    raw[-1] ^= 0xFF
    mutated = root / "mutated.ted"
    mutated.write_bytes(bytes(raw))

    row = only_row(root, [build_row(plan, mutated)])
    assert row["verdict"] == "FAIL"
    assert row["recomputed"]["first_difference_offset"] == len(raw) - 1
    assert "differ at" in row["detail"]


def test_a_length_mismatch_fails_before_the_byte_scan(tmp_path, monkeypatch):
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    short = root / "short.ted"
    short.write_bytes(expected["default"].read_bytes()[:-4])
    row = only_row(root, [build_row(plan, short)])
    assert row["verdict"] == "FAIL"
    assert "(build) !=" in row["detail"] and "(expected)" in row["detail"]
    assert "first_difference_offset" not in row["recomputed"]


def test_a_missing_input_or_expected_file_fails_closed(tmp_path, monkeypatch):
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    good = build_row(plan, expected["default"])
    absent_plan = json.loads(json.dumps(good))
    absent_plan["inputs"]["plan"]["path"] = "gone.json"
    missing_input = only_row(root, [absent_plan])
    assert missing_input["verdict"] == "FAIL"
    assert missing_input["detail"].startswith("plan: cannot read gone.json")

    absent_expected = json.loads(json.dumps(good))
    absent_expected["expected"]["path"] = "gone.ted"
    missing_expected = only_row(root, [absent_expected])
    assert missing_expected["verdict"] == "FAIL"
    assert missing_expected["detail"].startswith("expected: cannot read gone.ted")


def test_an_input_sha_mismatch_fails_before_anything_runs(
        tmp_path, monkeypatch):
    """Fail-closed: the pinned sha is the evidence, so a plan edited after
    the manifest was written can never pass."""
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    row = only_row(root, [build_row(plan, expected["default"], plan_sha="0" * 64)])
    assert row["verdict"] == "FAIL"
    assert row["detail"].startswith("plan: sha256 ")
    assert sha256_of(plan) in row["detail"]
    # The build never ran: no recomputed field was filled in.
    assert row["recomputed"] == {}


def test_an_expected_sha_mismatch_fails(tmp_path, monkeypatch):
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    row = only_row(root, [build_row(plan, expected["default"],
                                    expected_sha="1" * 64)])
    assert row["verdict"] == "FAIL"
    assert row["detail"].startswith("expected: sha256 ")


def test_a_refusing_variant_carries_the_verbs_class(tmp_path, monkeypatch):
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    doc = tb.plan_doc(stages=[{"id": "hills", "verb": "sculpt",
                               "args": {"plan": "empty.json"}}])
    refusing = tb.write_plan(root, doc, "refusing.json")
    row = only_row(root, [build_row(refusing, expected["default"])])
    assert row["verdict"] == "FAIL"
    assert "refused (empty-sculpt) at stage hills" in row["detail"]


def test_a_preflight_refusal_becomes_the_rows_detail(tmp_path, monkeypatch):
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    doc = tb.plan_doc(stages=[tb.SCULPT_STAGE])
    doc["schema"] = "ted-build-plan/2"
    broken = tb.write_plan(root, doc, "broken.json")
    row = only_row(root, [build_row(broken, expected["default"])])
    assert row["verdict"] == "FAIL"
    assert "build refused (invalid-build-plan)" in row["detail"]


# --- the harness promotes nothing --------------------------------------------


def test_a_row_installs_nothing_anywhere(tmp_path, monkeypatch):
    """Section 6: the harness drives the kernels with ``dry_run=True``, so
    nothing is installed and no directory gains a file."""
    root, out, plan, expected = evidence_env(tmp_path, monkeypatch)

    def refuse(*args, **kwargs):
        raise AssertionError("build-evidence must install nothing")

    monkeypatch.setattr(ted_edit, "install", refuse)
    before = sorted(path.name for path in root.iterdir())
    assert only_row(root, [build_row(plan, expected["default"])])[
        "verdict"] == "PASS"
    assert sorted(path.name for path in root.iterdir()) == before
    assert list(out.iterdir()) == []


def test_a_false_write_flag_does_not_stop_a_row(tmp_path, monkeypatch):
    """Section 5.3: the dry-run drive is what makes the offline oracles
    runnable while a write flag is still ``False``."""
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    monkeypatch.setattr(ted_terrain, "TERRAIN_HEIGHT_WRITE_VERIFIED", False)
    assert only_row(root, [build_row(plan, expected["default"])])[
        "verdict"] == "PASS"


def test_an_output_of_the_plans_name_in_the_source_tree_is_not_touched(
        tmp_path, monkeypatch):
    """The throwaway out-dir is a fresh temporary directory, so a file that
    happens to carry an output's name is neither read nor overwritten."""
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    decoy = root / "utapau-default.ted"
    decoy.write_bytes(b"decoy")
    assert only_row(root, [build_row(plan, expected["default"])])[
        "verdict"] == "PASS"
    assert decoy.read_bytes() == b"decoy"


# --- the slice C seam ---------------------------------------------------------


def test_a_seed_row_is_admitted_and_fails_with_seed_unavailable(
        tmp_path, monkeypatch):
    """Ruling 2026-09-18: ``kind: "seed"`` is a valid manifest kind, but
    slice C's ``stage_space`` does not exist, so the row is a FAIL carrying
    ``seed-unavailable`` until slice C replaces the seam."""
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    row = {"id": "P3-0a", "kind": "seed",
           "inputs": {"layout": file_ref(plan), "templates": file_ref(plan)},
           "expected": file_ref(expected["default"])}
    report = ledger_for(root, [row])
    assert report["verdict"] == "FAIL"
    assert report["rows"][0]["kind"] == "seed"
    assert report["rows"][0]["detail"].startswith("seed-unavailable:")
    assert report["rows"][0]["recomputed"] == {}


def test_one_failing_row_fails_the_whole_ledger(tmp_path, monkeypatch):
    root, _out, plan, expected = evidence_env(tmp_path, monkeypatch)
    rows = [build_row(plan, expected["default"], row_id="ok"),
            {"id": "seeded", "kind": "seed",
             "inputs": {"layout": file_ref(plan)},
             "expected": file_ref(expected["default"])}]
    report = ledger_for(root, rows)
    assert [row["verdict"] for row in report["rows"]] == ["PASS", "FAIL"]
    assert report["verdict"] == "FAIL"


# --- manifest validation (invalid-manifest, exit 2) ---------------------------


def _valid_row():
    return {"id": "r", "kind": "build",
            "inputs": {"plan": {"path": "p.json", "sha256": "a" * 64}},
            "expected": {"path": "e.ted", "sha256": "b" * 64}}


_INVALID = {
    "not-an-object": [],
    "schema": {"schema": "ted-build-manifest/2", "wave": "P3-0",
               "rows": [_valid_row()]},
    "wave": {"schema": "ted-build-manifest/1", "wave": "P3-9",
             "rows": [_valid_row()]},
    "extra-root-key": {"schema": "ted-build-manifest/1", "wave": "P3-0",
                       "rows": [_valid_row()], "extra": 1},
    "no-rows": {"schema": "ted-build-manifest/1", "wave": "P3-0", "rows": []},
    "row-not-an-object": manifest_doc([1]),
    "row-missing-key": manifest_doc([{"id": "r", "kind": "build",
                                      "inputs": {}}]),
    "row-extra-key": manifest_doc([dict(_valid_row(), bogus=1)]),
    "duplicate-id": manifest_doc([_valid_row(), _valid_row()]),
    "empty-id": manifest_doc([dict(_valid_row(), id="")]),
    "unknown-kind": manifest_doc([dict(_valid_row(), kind="canvas")]),
    "empty-inputs": manifest_doc([dict(_valid_row(), inputs={})]),
    "inputs-not-an-object": manifest_doc([dict(_valid_row(), inputs=[])]),
    "input-not-a-file-ref": manifest_doc(
        [dict(_valid_row(), inputs={"plan": "p.json"})]),
    "input-bad-sha": manifest_doc(
        [dict(_valid_row(),
              inputs={"plan": {"path": "p.json", "sha256": "nope"}})]),
    "build-row-extra-role": manifest_doc(
        [dict(_valid_row(),
              inputs={"plan": {"path": "p.json", "sha256": "a" * 64},
                      "donor": {"path": "d.ted", "sha256": "c" * 64}})]),
    "build-row-wrong-role": manifest_doc(
        [dict(_valid_row(),
              inputs={"layout": {"path": "l.json", "sha256": "a" * 64}})]),
    "expected-not-a-file-ref": manifest_doc([dict(_valid_row(), expected={})]),
    "variant-not-a-string": manifest_doc([dict(_valid_row(), variant=3)]),
    "variant-empty": manifest_doc([dict(_valid_row(), variant="")]),
}


@pytest.mark.parametrize("label", list(_INVALID))
def test_every_invalid_manifest_refuses(label):
    with pytest.raises(ted_build_evidence.EvidenceError) as excinfo:
        ted_build_evidence.parse_manifest(_INVALID[label])
    assert excinfo.value.error_class == "invalid-manifest"


def test_a_seed_row_admits_its_own_roles():
    """Slice C names the seed roles; the manifest layer only requires file
    refs, so a manifest can be written before the stage exists."""
    doc = manifest_doc([{"id": "s", "kind": "seed",
                         "inputs": {"layout": {"path": "l.json",
                                               "sha256": "a" * 64},
                                    "templates": {"path": "i.json",
                                                  "sha256": "b" * 64}},
                         "expected": {"path": "e.ted", "sha256": "c" * 64}}])
    manifest = ted_build_evidence.parse_manifest(doc)
    assert sorted(manifest.rows[0].inputs) == ["layout", "templates"]
    assert manifest.rows[0].variant is None


def test_the_harness_never_imports_tedmap():
    """Design sections 3.1 / 6: ``eaw_formats`` is a leaf."""
    source = Path(ted_build_evidence.__file__).read_text(encoding="utf-8")
    assert "import tedmap" not in source
    assert "import argparse" not in source
    assert "print(" not in source
    assert ted_build_evidence.ted_build is ted_build
