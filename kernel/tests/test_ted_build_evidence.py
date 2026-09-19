"""Phase 3 slice B2: the ``ted-build-manifest/1`` harness in
``eaw_formats.ted_build_evidence``.

Design: the design notes
section 6, modelled on the ``canvas-evidence`` suite. Synthetic fixtures
only: every byte comes from ``test_ted_build.build_env``, never from a real
game map. The CLI rows live in the kernel CLI tests.
"""
import copy
import hashlib
import json
import struct
from pathlib import Path

import pytest

import test_ted_build as tb
import test_ted_skirmish_space as sp
from eaw_formats import (
    ted_build, ted_build_evidence, ted_edit, ted_skirmish, ted_templates,
    ted_terrain,
)
from eaw_formats.ted_format import parse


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


# --- seed rows (design sections 5.1, 5.2, 5.5's P3-0a) ------------------------


def seed_env(tmp_path, monkeypatch):
    """A blank space mint, a space template index and a layout in ``root``,
    plus the bytes ``stage_space`` stages from them under ``dry_run=True``.

    Returns ``(root, map path, index path, layout path, expected path)``.
    """
    root, _out = tb.build_env(tmp_path, monkeypatch)
    map_path = root / "space.ted"
    map_path.write_bytes(sp.space_map())
    index_path = sp.write_space_index(root / "space_index.json")
    layout_path = root / "layout.json"
    layout_path.write_text(json.dumps(sp.LAYOUT_DOC), encoding="utf-8")
    staged = ted_skirmish.stage_space(
        map_path.read_bytes(), sp.layout(),
        ted_templates.load_index(index_path, sp.BUILD), dry_run=True)
    expected = root / "expected-seed.ted"
    expected.write_bytes(staged.staged_bytes)
    return root, map_path, index_path, layout_path, expected


def seed_row(map_path, index_path, layout_path, expected, *, row_id="P3-0a",
             **overrides) -> dict:
    row = {"id": row_id, "kind": "seed",
           "inputs": {"map": file_ref(map_path),
                      "templates": file_ref(index_path),
                      "layout": file_ref(layout_path)},
           "expected": file_ref(expected)}
    row.update(overrides)
    return row


def test_a_seed_row_whose_staged_bytes_match_expected_passes(
        tmp_path, monkeypatch):
    """Slice C replaces slice B2's ``seed-unavailable`` seam: the row drives
    ``stage_skirmish`` over the space map with ``dry_run=True``, so it runs
    while both section 5 write flags are still False, and compares the staged
    bytes with ``expected``."""
    root, map_path, index_path, layout_path, expected = seed_env(
        tmp_path, monkeypatch)
    row = only_row(root, [seed_row(map_path, index_path, layout_path,
                                   expected)])
    assert row == {
        "id": "P3-0a", "kind": "seed", "verdict": "PASS", "detail": None,
        "recomputed": {
            "layout_sha256": sha256_of(layout_path),
            "map_sha256": sha256_of(map_path),
            "templates_sha256": sha256_of(index_path),
            "teams": 2, "records": sp.RECORDS_PER_RUN,
            "expected_sha256": sha256_of(expected),
            "staged_sha256": sha256_of(expected)}}


def test_a_seed_row_fails_closed_on_a_sha_mismatch_and_on_wrong_bytes(
        tmp_path, monkeypatch):
    root, map_path, index_path, layout_path, expected = seed_env(
        tmp_path, monkeypatch)
    pinned = seed_row(map_path, index_path, layout_path, expected)
    pinned["inputs"]["layout"]["sha256"] = "0" * 64
    assert only_row(root, [pinned])["detail"].startswith("layout: sha256 ")

    other = root / "other.ted"
    other.write_bytes(sp.space_map() + b"")
    wrong = seed_row(map_path, index_path, layout_path, other)
    detail = only_row(root, [wrong])["detail"]
    assert detail.startswith("length ") or detail.startswith("recomputed and ")


@pytest.mark.parametrize("label, mutate, fragment", [
    ("a missing role", lambda row: row["inputs"].pop("templates"),
     "a seed row's roles are"),
    ("an unknown role",
     lambda row: row["inputs"].update(plan=row["inputs"]["map"]),
     "a seed row's roles are"),
    ("a variant key", lambda row: row.update(variant="s1"),
     "a seed row has no variants"),
])
def test_a_seed_row_with_the_wrong_shape_fails_closed(
        tmp_path, monkeypatch, label, mutate, fragment):
    root, map_path, index_path, layout_path, expected = seed_env(
        tmp_path, monkeypatch)
    row = seed_row(map_path, index_path, layout_path, expected)
    mutate(row)
    assert fragment in only_row(root, [row])["detail"]


def test_a_seed_row_reports_a_refusing_stage(tmp_path, monkeypatch):
    """A layout the map cannot hold FAILs with the kernel's own class."""
    root, map_path, index_path, layout_path, expected = seed_env(
        tmp_path, monkeypatch)
    doc = json.loads(json.dumps(sp.LAYOUT_DOC))
    doc["teams"][1]["station"] = [9000.0, 3100.0]
    layout_path.write_text(json.dumps(doc), encoding="utf-8")
    row = seed_row(map_path, index_path, layout_path, expected)
    assert "position-outside-bounds" in only_row(root, [row])["detail"]


def test_a_seed_row_reports_an_invalid_layout(tmp_path, monkeypatch):
    root, map_path, index_path, layout_path, expected = seed_env(
        tmp_path, monkeypatch)
    layout_path.write_text(json.dumps({"teams": []}), encoding="utf-8")
    row = seed_row(map_path, index_path, layout_path, expected)
    assert "invalid-layout" in only_row(root, [row])["detail"]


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


# --- a seed row's section 5.5 comparison --------------------------------------
# (i) root order and every non-list, non-camera site byte-identical; (ii)
# records paired by objectid, equal once the TWO c:454 pointer slots are
# zeroed; (iii) list order reported, not asserted. Synthetic only: every
# `expected` artifact below is the staged seed output with one deliberate
# mutation, so what each row asserts is exactly what was mutated. NOT a
# replay against editor-minted bytes -- P3-0a is still pending.


def edited(raw, mutate):
    """``raw`` parsed, mutated and re-encoded. The re-encode is byte-neutral
    on an untouched tree (pinned below), so the only difference from the
    staged bytes is ``mutate``'s."""
    ted = parse(raw)
    mutate(ted)
    return ted.to_bytes(use_cache=False)


def object_list(ted):
    return ted.find_all(ted_build_evidence._LIST_PATH)[0]


def records(ted):
    return object_list(ted).body.children


def transform_mini(record, mini_id):
    for m in ted_templates.record_minis(record):
        if m.mini_id == mini_id:
            return m
    raise AssertionError(f"record carries no c:4B0 m:{mini_id:#04x}")


def pointer_slots(record):
    for child in record.body.children:
        if child.type_id == 0x454:
            return child.body.minis
    raise AssertionError("record carries no c:454 pointer-slot body")


def fill_the_pointer_slots(ted):
    """Design section 2, F3's per-process editor noise: both 8-byte ``c:454``
    slots of every record carry a live pointer in an editor-minted save."""
    for index, record in enumerate(records(ted)):
        for m in pointer_slots(record):
            m.payload = bytes([index + 1]) * len(m.payload)


def reverse_the_list(ted):
    """Design section 2, F3: the editor's list order is not the tool's."""
    node = object_list(ted)
    node.body.children = list(reversed(node.body.children))


def noise_and_reorder(ted):
    fill_the_pointer_slots(ted)
    reverse_the_list(ted)


def rewrite_the_camera(ted):
    camera = ted.find_all(ted_build_evidence._CAMERA_PATH)[0]
    camera.body.payload = b"\xcd" * len(camera.body.payload)


def move_a_position(ted):
    transform_mini(records(ted)[0], 0x04).payload = struct.pack(
        "<3f", 1.0, 2.0, 3.0)


def change_a_type_crc(ted):
    transform_mini(records(ted)[0], 0x01).payload = struct.pack("<I", 0xDEAD)


def change_an_objectid(ted):
    transform_mini(records(ted)[0], 0x00).payload = struct.pack("<I", 77)


def drop_a_record(ted):
    records(ted).pop()


def add_a_record(ted):
    node = object_list(ted)
    extra = copy.deepcopy(node.body.children[0])
    transform_mini(extra, 0x00).payload = struct.pack("<I", 99)
    node.body.children.append(extra)


def duplicate_an_objectid(ted):
    kids = records(ted)
    transform_mini(kids[1], 0x00).payload = transform_mini(
        kids[0], 0x00).payload


def clear_the_lists_bit_31(ted):
    object_list(ted).raw_size_word &= 0x7FFFFFFF


def clear_the_skirmish_flag(ted):
    ted.find_all((("c", 0x00), ("m", 0x12)))[0].payload = b"\x00"


def change_a_start_position(ted):
    root = next(r for r in ted.roots if r.type_id == 0x03)
    payload = bytearray(root.body.payload)
    payload[-1] ^= 0xFF
    root.body.payload = bytes(payload)


def reorder_the_roots(ted):
    ted.roots[1], ted.roots[2] = ted.roots[2], ted.roots[1]


def seed_variant(tmp_path, monkeypatch, mutate):
    """``(report row, staged bytes)`` for an ``expected`` artifact built from
    the staged seed bytes by ``mutate``."""
    root, map_path, index_path, layout_path, expected = seed_env(
        tmp_path, monkeypatch)
    staged = expected.read_bytes()
    variant = root / "variant.ted"
    variant.write_bytes(edited(staged, mutate))
    row = only_row(root, [seed_row(map_path, index_path, layout_path,
                                   variant)])
    return row, staged


def test_the_synthetic_expected_artifacts_are_re_encoded_byte_neutrally(
        tmp_path, monkeypatch):
    """The fixture helper's premise: an untouched tree re-encodes to its own
    source bytes (the spec's oracle-1 identity), so each row below differs
    from the staged bytes only by its mutation."""
    root, _map, _index, _layout, expected = seed_env(tmp_path, monkeypatch)
    staged = expected.read_bytes()
    assert edited(staged, lambda ted: None) == staged
    assert root.exists()


def test_the_two_pointer_slots_are_masked_and_the_row_passes(
        tmp_path, monkeypatch):
    """Clause (ii): the only tolerated record difference. The staged bytes
    are no longer byte-identical, so the section 5.5 report keys appear."""
    row, staged = seed_variant(tmp_path, monkeypatch, fill_the_pointer_slots)
    assert (row["verdict"], row["detail"]) == ("PASS", None)
    recomputed = row["recomputed"]
    assert recomputed["byte_identical"] is False
    assert recomputed["staged_sha256"] == hashlib.sha256(staged).hexdigest()
    assert recomputed["records_paired"] == sp.RECORDS_PER_RUN
    assert recomputed["list_order_identical"] is True
    assert recomputed["list_order_staged"] == list(
        range(1, sp.RECORDS_PER_RUN + 1))
    assert (recomputed["list_order_expected"]
            == recomputed["list_order_staged"])


def test_a_permuted_list_order_passes_and_both_orders_are_reported(
        tmp_path, monkeypatch):
    """Clause (iii): the editor's order is reported, never asserted."""
    row, _staged = seed_variant(tmp_path, monkeypatch, reverse_the_list)
    assert (row["verdict"], row["detail"]) == ("PASS", None)
    staged_order = list(range(1, sp.RECORDS_PER_RUN + 1))
    assert row["recomputed"]["list_order_staged"] == staged_order
    assert row["recomputed"]["list_order_expected"] == staged_order[::-1]
    assert row["recomputed"]["list_order_identical"] is False
    assert row["recomputed"]["records_paired"] == sp.RECORDS_PER_RUN


def test_pointer_noise_and_a_permuted_order_together_pass(
        tmp_path, monkeypatch):
    """Both tolerated differences at once -- the shape design section 2's F3
    measured against the editor chain."""
    row, _staged = seed_variant(tmp_path, monkeypatch, noise_and_reorder)
    assert (row["verdict"], row["detail"]) == ("PASS", None)
    assert row["recomputed"]["list_order_identical"] is False


def test_a_differing_camera_site_passes(tmp_path, monkeypatch):
    """Clause (i) excludes the camera, and nothing else: the editor rewrites
    ``c:1/c:105`` on every save."""
    row, _staged = seed_variant(tmp_path, monkeypatch, rewrite_the_camera)
    assert (row["verdict"], row["detail"]) == ("PASS", None)


@pytest.mark.parametrize("label, mutate, fragment", [
    ("a position byte", move_a_position, "outside the two pointer slots"),
    ("a type CRC", change_a_type_crc, "outside the two pointer slots"),
    ("an objectid", change_an_objectid, "object list: objectid(s)"),
    ("a dropped record", drop_a_record, "recomputed only"),
    ("an added record", add_a_record, "expected only"),
    ("a duplicate objectid", duplicate_an_objectid, "repeats objectid"),
    ("the list's bit 31", clear_the_lists_bit_31,
     "object list size word 0x80"),
    ("the header m:0x12", clear_the_skirmish_flag, "site c:0x0: bytes differ"),
    ("a root c:3 byte", change_a_start_position, "site c:0x3: bytes differ"),
    ("the root order", reorder_the_roots, "root orders differ"),
])
def test_everything_else_is_a_fail_with_a_precise_detail(
        tmp_path, monkeypatch, label, mutate, fragment):
    """The comparison is narrow: only the two pointer slots are masked and
    only record order inside the object list is tolerated."""
    row, _staged = seed_variant(tmp_path, monkeypatch, mutate)
    assert row["verdict"] == "FAIL"
    assert fragment in row["detail"]
