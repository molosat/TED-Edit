"""Phase 3 slice B: the ``ted-build-plan/1`` builder in ``eaw_formats.ted_build``.

Design: the design notes
section 4, test rows from section 7 ("Slice B"). Synthetic fixtures only --
the campaign map, donor, template index and canvas template are the ones the
slice A suites stage, never real game bytes.

The CLI rows live in the kernel CLI tests, which import this
module's environment builders.
"""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import ted_fixtures as fx
# The skirmish suite's synthetic campaign map and donor, reused rather than
# rebuilt so every suite stages the same bytes.
import test_ted_skirmish as sk
# Slice C's synthetic space map, template index and layout (section 5.2).
import test_ted_skirmish_space as sp
from eaw_formats import (
    ted_build, ted_edit, ted_populate, ted_skirmish, ted_stages, ted_templates,
    ted_terrain,
)
from eaw_formats.crc import eaw_crc32


_BUILD = "Version 1.1, Copyright 2023 Petroglyph"
_CANVAS_BOUNDS = (40.0, 40.0, 40.0, 40.0)
_RECT_ALL = {"shape": "rect", "x_min": -1.0, "y_min": -1.0,
             "x_max": 10000.0, "y_max": 10000.0}
# A region the 4x4 (80x80 world) synthetic grid does not reach: the sculpt
# kernel's `empty-sculpt` refusal, used as a per-variant failure.
_RECT_NONE = {"shape": "rect", "x_min": 9000.0, "y_min": 9000.0,
              "x_max": 9100.0, "y_max": 9100.0}


def _sculpt_doc(region):
    return {"operations": [{"op": "set", "region": region, "height": 1.0}]}


def _populate_doc(*, scatters=True, seed=1):
    doc = {"schema": ted_populate.PLAN_SCHEMA_ID, "seed": seed,
           "placements": [{"type": "PROP_X", "at": [10.0, 20.0], "z": 5.0,
                           "rotate": [0.0, 0.0, 90.0]}],
           "scatters": []}
    if scatters:
        doc["scatters"] = [{"types": {"PROP_X": 1},
                            "region": {"rect": [10.0, 10.0, 60.0, 60.0]},
                            "count": 2, "z": 3.0, "yaw": "random"}]
    return doc


def build_env(tmp_path, monkeypatch):
    """Every synthetic input a plan below can reference, on disk.

    Returns ``(source directory, out-dir)``. The E2/E3 gates are opened the
    same documented test-only way ``test_ted_populate.py`` opens them, and
    the write flags are pinned so a case does not drift with a flag.
    """
    monkeypatch.setattr(ted_templates, "E2_PROVEN_EDITOR_BUILD", _BUILD)
    monkeypatch.setattr(ted_populate, "E3_PLACEMENT_EVIDENCE",
                        ted_populate.PlacementEvidence(policy="max-plus-one"))
    for flag in ("TERRAIN_HEIGHT_WRITE_VERIFIED", "TERRAIN_LAYER_WRITE_VERIFIED",
                 "TERRAIN_PASSABILITY_WRITE_VERIFIED", "CANVAS_MINT_VERIFIED"):
        monkeypatch.setattr(ted_terrain, flag, True)

    root = tmp_path / "src"
    root.mkdir(parents=True)
    out = tmp_path / "out"
    out.mkdir(parents=True)

    (root / "base.ted").write_bytes(sk._land(sk.TARGET_RECORDS))
    (root / "donor.ted").write_bytes(sk._donor())
    (root / "t.ted").write_bytes(
        fx.canvas_land_template(32, 32, bounds=_CANVAS_BOUNDS))
    ted_templates.write_index(
        root / "index.json", editor_build=_BUILD, session_id="test",
        kind="land", records={"PROP_X": fx.modern_object_record(
            0, eaw_crc32("PROP_X"), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))},
        team_entries=set())
    (root / "sculpt.json").write_text(
        json.dumps(_sculpt_doc(_RECT_ALL)), encoding="utf-8")
    (root / "empty.json").write_text(
        json.dumps(_sculpt_doc(_RECT_NONE)), encoding="utf-8")
    (root / "pop.json").write_text(
        json.dumps(_populate_doc()), encoding="utf-8")
    (root / "pop-flat.json").write_text(
        json.dumps(_populate_doc(scatters=False)), encoding="utf-8")
    (root / "edits.json").write_text(json.dumps({"edits": [
        {"field": "map.levels", "target": None, "value": 3}]}),
        encoding="utf-8")
    (root / "night.json").write_text(json.dumps({"edits": [
        {"field": "map.levels", "target": None, "value": 4}]}),
        encoding="utf-8")
    return root, out


MAP_BASE = {"map": {"path": "base.ted"}}
CANVAS_BASE = {"canvas": {"template": "t.ted", "kind": "land", "mode": "new",
                          "patches": "2x2"}}
SCULPT_STAGE = {"id": "hills", "verb": "sculpt", "args": {"plan": "sculpt.json"}}
POPULATE_STAGE = {"id": "props", "verb": "populate",
                  "args": {"plan": "pop.json", "templates": "index.json"}}
APPLY_STAGE = {"id": "dusk", "verb": "apply", "args": {"editset": "edits.json"}}
TEAMS_STAGE = {"id": "teams", "verb": "skirmish-enable",
               "args": {"donor": "donor.ted", "site": ["40,20", "60,60"],
                        "scale": 0.5}}
TWO_VARIANTS = [{"id": "s1", "set": {}}, {"id": "s2", "set": {}}]


def plan_doc(*, base=None, stages=None, variants=None, name="utapau"):
    """A valid ``ted-build-plan/1`` over ``build_env``'s inputs."""
    doc = {"schema": ted_build.BUILD_PLAN_SCHEMA, "name": name,
           "base": copy.deepcopy(MAP_BASE if base is None else base),
           "stages": copy.deepcopy(
               [SCULPT_STAGE, POPULATE_STAGE, APPLY_STAGE]
               if stages is None else stages)}
    if variants is not None:
        doc["variants"] = copy.deepcopy(variants)
    return doc


def write_plan(root, doc, name="plan.json") -> Path:
    path = root / name
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def run(root, out, doc, **kwargs):
    return ted_build.run_build(write_plan(root, doc), out, **kwargs)


def _refusal(root, out, doc, **kwargs):
    with pytest.raises(ted_build.BuildError) as excinfo:
        run(root, out, doc, **kwargs)
    return excinfo.value


# --- the happy path ----------------------------------------------------------


def test_a_four_stage_plan_builds_every_variant(tmp_path, monkeypatch):
    """Section 4.2: base bytes -> each stage's kernel -> the final kernel
    gate -> an atomic install, per variant, with one receipt row each."""
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[TEAMS_STAGE, SCULPT_STAGE, POPULATE_STAGE,
                           APPLY_STAGE], variants=TWO_VARIANTS)
    result = run(root, out, doc)

    assert result.failed is False
    receipt = result.receipt
    assert receipt["schema"] == "ted-build-receipt/1"
    assert receipt["plan"]["sha256"] == hashlib.sha256(
        (root / "plan.json").read_bytes()).hexdigest()
    assert [row["id"] for row in receipt["variants"]] == ["s1", "s2"]
    for row in receipt["variants"]:
        path = out / f"utapau-{row['id']}.ted"
        assert row["error_class"] is None and row["promoted"] is True
        assert row["output"] == str(path)
        assert row["output_sha256"] == hashlib.sha256(
            path.read_bytes()).hexdigest()
        assert row["stale"] is False and row["overwritten_sha256"] is None
        assert [stage["id"] for stage in row["stages"]] == [
            "teams", "hills", "props", "dusk"]
        # Each stage's input is the previous stage's output (section 4.2).
        for previous, stage in zip(row["stages"], row["stages"][1:]):
            assert stage["input_sha256"] == previous["output_sha256"]
        assert row["stages"][-1]["output_sha256"] == row["output_sha256"]
        assert row["stages"][0]["receipt"]["operation"] == "skirmish-enable"
        assert row["stages"][-1]["receipt"]["schema"] == (
            "ted-apply-stage-receipt/1")
    # The receipt's `inputs` carry every referenced file once, hashed.
    assert {Path(entry["path"]).name for entry in receipt["inputs"]} == {
        "base.ted", "donor.ted", "sculpt.json", "pop.json", "index.json",
        "edits.json"}
    for entry in receipt["inputs"]:
        raw = Path(entry["path"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
        assert entry["bytes"] == len(raw)


def test_no_variants_builds_one_default_variant(tmp_path, monkeypatch):
    """Section 4.1: no ``variants`` is one variant named ``default``."""
    root, out = build_env(tmp_path, monkeypatch)
    result = run(root, out, plan_doc(stages=[SCULPT_STAGE]))
    assert [row["id"] for row in result.receipt["variants"]] == ["default"]
    assert (out / "utapau-default.ted").exists()


def test_two_runs_of_one_plan_are_byte_identical(tmp_path, monkeypatch):
    """Section 4.2: same plan + same input bytes -> identical outputs."""
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(variants=TWO_VARIANTS)
    first = run(root, out, doc)
    produced = {path.name: path.read_bytes() for path in out.glob("*.ted")}
    second = run(root, out, doc, force=True)
    assert first.receipt["variants"][0]["output_sha256"] == (
        second.receipt["variants"][0]["output_sha256"])
    assert {path.name: path.read_bytes()
            for path in out.glob("*.ted")} == produced


# --- overrides and the synthetic seed ---------------------------------------


def test_override_addressing_replaces_base_and_stage_arguments(
        tmp_path, monkeypatch):
    """Section 4.1: a ``set`` key is ``base.<section>.<arg>`` or
    ``stages.<id>.<arg>`` and replaces exactly that one argument."""
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(base=CANVAS_BASE, stages=[SCULPT_STAGE, APPLY_STAGE],
                   variants=[{"id": "small", "set": {}},
                             {"id": "big-night",
                              "set": {"base.canvas.patches": "3x2",
                                      "stages.dusk.editset": "night.json"}}])
    result = run(root, out, doc)
    assert result.failed is False
    small, big = result.receipt["variants"]
    assert big["set"] == {"base.canvas.patches": "3x2",
                          "stages.dusk.editset": "night.json"}
    assert small["output_sha256"] != big["output_sha256"]
    # The override swapped the FILE the apply stage read, not a value inside
    # either file: both edit-sets are among the hashed inputs.
    assert {Path(entry["path"]).name for entry in result.receipt["inputs"]} == {
        "t.ted", "sculpt.json", "edits.json", "night.json"}


def test_populate_seed_override_replaces_the_loaded_plans_seed(
        tmp_path, monkeypatch):
    """Section 4.1's one synthetic arg: the override replaces the validated
    plan's seed, so two variants scatter differently and the same seed
    reproduces the same bytes."""
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[POPULATE_STAGE],
                   variants=[{"id": "s1", "set": {"stages.props.seed": 1}},
                             {"id": "s2", "set": {"stages.props.seed": 2}},
                             {"id": "s1b", "set": {"stages.props.seed": 1}}])
    rows = {row["id"]: row for row in run(root, out, doc).receipt["variants"]}
    assert rows["s1"]["output_sha256"] != rows["s2"]["output_sha256"]
    assert rows["s1"]["output_sha256"] == rows["s1b"]["output_sha256"]
    # The plan file on disk still carries its own seed: the override is
    # applied to the validated `Plan`, never to the file.
    assert json.loads(
        (root / "pop.json").read_text(encoding="utf-8"))["seed"] == 1


def test_validate_seed_is_the_loaders_own_rule(tmp_path, monkeypatch):
    """The extracted ``ted_populate.validate_seed`` keeps the plan loader's
    classes and messages, and ``override_seed`` does not mutate the plan."""
    plan = ted_populate.validate_plan(_populate_doc(seed=3))
    assert ted_populate.validate_seed(5) == 5
    with pytest.raises(ted_populate.PlanError) as negative:
        ted_populate.validate_seed(-1)
    assert negative.value.error_class == "invalid-seed"
    assert str(negative.value) == "seed must be a non-negative integer"
    with pytest.raises(ted_populate.PlanError) as huge:
        ted_populate.validate_seed(10 ** 400)
    assert huge.value.error_class == "invalid-number"

    replaced = ted_populate.override_seed(plan, 9)
    assert replaced.seed == 9 and plan.seed == 3
    assert replaced.placements == plan.placements


# --- the exit-2 table (section 4.3, preflight) -------------------------------


def _with_stage_args(stage, **args):
    updated = copy.deepcopy(stage)
    updated["args"].update(args)
    return updated


_EXIT2_PLANS = {
    # invalid-build-plan, in document order.
    "schema": (lambda d: d.update(schema="ted-build-plan/2"),
               "invalid-build-plan"),
    "unknown-root-key": (lambda d: d.update(extra=1), "invalid-build-plan"),
    "missing-base": (lambda d: d.pop("base"), "invalid-build-plan"),
    "two-base-sections": (
        lambda d: d.update(base={"map": {"path": "base.ted"},
                                 "canvas": {"template": "t.ted",
                                            "kind": "land"}}),
        "invalid-build-plan"),
    "name-with-separator": (lambda d: d.update(name="../evil"),
                            "invalid-build-plan"),
    "name-leading-dot": (lambda d: d.update(name=".hidden"),
                         "invalid-build-plan"),
    "name-device": (lambda d: d.update(name="CON"), "invalid-build-plan"),
    "name-too-long": (lambda d: d.update(name="x" * 65), "invalid-build-plan"),
    "variant-id-rule": (
        lambda d: d.update(variants=[{"id": "a/b", "set": {}}]),
        "invalid-build-plan"),
    "duplicate-stage-id": (
        lambda d: d.update(stages=[SCULPT_STAGE, SCULPT_STAGE]),
        "invalid-build-plan"),
    "duplicate-variant-id": (
        lambda d: d.update(variants=[{"id": "s1", "set": {}},
                                     {"id": "s1", "set": {}}]),
        "invalid-build-plan"),
    "stage-missing-args": (
        lambda d: d.update(stages=[{"id": "hills", "verb": "sculpt"}]),
        "invalid-build-plan"),
    "empty-stages": (lambda d: d.update(stages=[]), "invalid-build-plan"),
    # the rest of section 4.3's preflight classes.
    "unknown-verb": (
        lambda d: d.update(stages=[{"id": "shrink", "verb": "shrink",
                                    "args": {}}]),
        "unknown-verb"),
    "unknown-argument": (
        lambda d: d.update(stages=[_with_stage_args(SCULPT_STAGE, bogus=1)]),
        "unknown-argument"),
    "forbidden-maps-on-apply": (
        lambda d: d.update(stages=[_with_stage_args(APPLY_STAGE, maps="*.ted")]),
        "forbidden-argument"),
    "forbidden-verbose-on-apply": (
        lambda d: d.update(stages=[_with_stage_args(APPLY_STAGE, verbose=True)]),
        "forbidden-argument"),
    "forbidden-out-on-canvas": (
        lambda d: d["base"]["map"].update(out="x.ted"), "forbidden-argument"),
    "missing-argument": (
        lambda d: d.update(stages=[{"id": "props", "verb": "populate",
                                    "args": {"plan": "pop.json"}}]),
        "missing-argument"),
    "missing-skirmish-pair": (
        lambda d: d.update(stages=[{"id": "teams", "verb": "skirmish-enable",
                                    "args": {"donor": "donor.ted"}}]),
        "missing-argument"),
    "kind-contradicts-base": (
        lambda d: d.update(stages=[_with_stage_args(APPLY_STAGE, kind="space")]),
        "invalid-arguments"),
    "wrong-json-type": (
        lambda d: d.update(stages=[_with_stage_args(SCULPT_STAGE, plan=7)]),
        "invalid-arguments"),
    "bad-enum": (lambda d: d.update(base={"canvas": {"template": "t.ted",
                                                     "kind": "ocean"}}),
                 "invalid-arguments"),
    "bad-site": (
        lambda d: d.update(stages=[_with_stage_args(TEAMS_STAGE, site=["40"])]),
        "invalid-arguments"),
    "land-stage-with-space-keys": (
        lambda d: d.update(stages=[_with_stage_args(
            TEAMS_STAGE, layout="layout.json")]),
        "invalid-arguments"),
    "override-unknown-stage": (
        lambda d: d.update(variants=[{"id": "s1",
                                      "set": {"stages.nope.plan": "x.json"}}]),
        "invalid-override"),
    "override-wrong-base-section": (
        lambda d: d.update(variants=[{"id": "s1",
                                      "set": {"base.canvas.dims": "63x32"}}]),
        "invalid-override"),
    "override-shallow-key": (
        lambda d: d.update(variants=[{"id": "s1", "set": {"seed": 2}}]),
        "invalid-override"),
    "override-deep-key": (
        lambda d: d.update(variants=[
            {"id": "s1", "set": {"stages.props.plan.seed": 2}}]),
        "invalid-override"),
    "override-unknown-argument": (
        lambda d: d.update(variants=[
            {"id": "s1", "set": {"stages.hills.bogus": 2}}]),
        "unknown-argument"),
    "override-forbidden-argument": (
        lambda d: d.update(variants=[
            {"id": "s1", "set": {"stages.hills.backup": True}}]),
        "forbidden-argument"),
    "seed-inert": (
        lambda d: d.update(
            stages=[_with_stage_args(POPULATE_STAGE, plan="pop-flat.json",
                                     seed=3)]),
        "seed-inert"),
    "invalid-seed": (
        lambda d: d.update(stages=[_with_stage_args(POPULATE_STAGE, seed=-1)]),
        "invalid-seed"),
    "invalid-number": (
        lambda d: d.update(
            stages=[_with_stage_args(POPULATE_STAGE, seed=10 ** 400)]),
        "invalid-number"),
    "input-missing": (
        lambda d: d.update(stages=[_with_stage_args(SCULPT_STAGE,
                                                    plan="gone.json")]),
        "input-missing"),
    "stage-input-invalid": (
        lambda d: d.update(stages=[_with_stage_args(SCULPT_STAGE,
                                                    plan="index.json")]),
        "stage-input-invalid"),
    "invalid-editset": (
        lambda d: d.update(stages=[_with_stage_args(APPLY_STAGE,
                                                    editset="pop.json")]),
        "stage-input-invalid"),
    "output-collision": (
        lambda d: d.update(variants=[{"id": "s1", "set": {}},
                                     {"id": "S1", "set": {}}]),
        "output-collision"),
    "too-many-variants": (
        lambda d: d.update(variants=[{"id": f"v{i}", "set": {}}
                                     for i in range(65)]),
        "too-many-variants"),
}


@pytest.mark.parametrize("label", list(_EXIT2_PLANS))
def test_every_preflight_exit_two_class_refuses_before_anything_runs(
        tmp_path, monkeypatch, label):
    """Section 4.3's exit-2 table: nothing runs and nothing is written."""
    root, out = build_env(tmp_path, monkeypatch)
    mutate, error_class = _EXIT2_PLANS[label]
    doc = plan_doc(stages=[SCULPT_STAGE], variants=TWO_VARIANTS)
    mutate(doc)
    assert _refusal(root, out, doc).error_class == error_class
    assert list(out.iterdir()) == []


def space_build_env(tmp_path, monkeypatch):
    """`build_env` plus a space base map, a space template index and a
    `ted-space-layout/1`, for the section 5.2 `skirmish-enable --kind space`
    stage. Returns `(root, out, plan document)`."""
    root, out = build_env(tmp_path, monkeypatch)
    (root / "space.ted").write_bytes(sp.space_map())
    sp.write_space_index(root / "space_index.json")
    (root / "layout.json").write_text(json.dumps(sp.LAYOUT_DOC),
                                      encoding="utf-8")
    doc = plan_doc(base={"map": {"path": "space.ted"}},
                   stages=[{"id": "teams", "verb": "skirmish-enable",
                            "args": {"templates": "space_index.json",
                                     "layout": "layout.json"}}])
    return root, out, doc


def test_a_space_skirmish_stage_builds_through_stage_space(
        tmp_path, monkeypatch):
    """Slice C replaces slice B's preflight seam: the stage now runs
    `ted_skirmish.stage_space` (design section 5.2) over the variant's bytes.
    With the space seed flag forced False, the real run fails THAT variant
    (exit 1, nothing written) and `--dry-run` is exempt."""
    monkeypatch.setattr(ted_skirmish, "SPACE_SKIRMISH_SEED_VERIFIED", False)
    root, out, doc = space_build_env(tmp_path, monkeypatch)

    result = run(root, out, doc)
    assert result.failed is True
    row = result.receipt["variants"][0]
    assert row["error_class"] == "space-seed-unverified"
    assert row["error_stage"] == "teams" and row["promoted"] is False
    assert list(out.iterdir()) == []

    staged: dict = {}
    dry = run(root, out, doc, dry_run=True, force=True,
              staged_sink=staged.__setitem__)
    assert dry.failed is False
    assert list(out.iterdir()) == []
    stage_row = dry.receipt["variants"][0]["stages"][0]
    assert stage_row["receipt"]["kind"] == "space"
    assert stage_row["receipt"]["layout"] == {
        "teams": 2, "records": sp.RECORDS_PER_RUN}
    # The staged bytes are what `stage_space` alone produces from the base.
    assert staged["default"] == ted_skirmish.stage_space(
        (root / "space.ted").read_bytes(), sp.layout(),
        sp.load_space_index(root), dry_run=True).staged_bytes


def test_a_space_skirmish_stage_still_refuses_the_land_keys(tmp_path,
                                                            monkeypatch):
    """The closed table's land/space pairing survives slice C."""
    root, out, doc = space_build_env(tmp_path, monkeypatch)
    doc["stages"][0]["args"]["donor"] = "donor.ted"
    assert _refusal(root, out, doc).error_class == "invalid-arguments"

    root, out, doc = space_build_env(tmp_path / "b", monkeypatch)
    del doc["stages"][0]["args"]["layout"]
    assert _refusal(root, out, doc).error_class == "missing-argument"


def test_a_space_stages_layout_is_loaded_once_in_preflight(tmp_path,
                                                           monkeypatch):
    """Section 4.2's read-once rule reaches the new space inputs: a layout
    rewritten after preflight cannot change an output."""
    root, out, doc = space_build_env(tmp_path, monkeypatch)
    doc["variants"] = copy.deepcopy(TWO_VARIANTS)
    loads = []
    real = ted_stages.load_skirmish_layout
    monkeypatch.setattr(ted_stages, "load_skirmish_layout",
                        lambda path: (loads.append(path), real(path))[1])
    staged: dict = {}
    run(root, out, doc, dry_run=True, staged_sink=staged.__setitem__)
    assert len(loads) == 1
    assert staged["s1"] == staged["s2"]


def test_a_build_plan_that_is_absent_or_not_json_refuses(tmp_path, monkeypatch):
    root, out = build_env(tmp_path, monkeypatch)
    with pytest.raises(ted_build.BuildError) as missing:
        ted_build.run_build(root / "nope.json", out)
    assert missing.value.error_class == "input-missing"
    (root / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ted_build.BuildError) as broken:
        ted_build.run_build(root / "bad.json", out)
    assert broken.value.error_class == "invalid-build-plan"


def test_a_missing_out_dir_refuses(tmp_path, monkeypatch):
    root, out = build_env(tmp_path, monkeypatch)
    refusal = _refusal(root, tmp_path / "absent", plan_doc(stages=[SCULPT_STAGE]))
    assert refusal.error_class == "out-dir-missing"


def test_unknown_only_ids_refuse(tmp_path, monkeypatch):
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=TWO_VARIANTS)
    refusal = _refusal(root, out, doc, only=["s1", "s3"])
    assert refusal.error_class == "unknown-variant"
    assert list(out.iterdir()) == []


def test_only_builds_just_the_named_variants(tmp_path, monkeypatch):
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=TWO_VARIANTS)
    result = run(root, out, doc, only=["s2"])
    assert [row["id"] for row in result.receipt["variants"]] == ["s2"]
    assert [path.name for path in out.iterdir()] == ["utapau-s2.ted"]


def test_more_than_sixty_four_variants_need_allow_many(tmp_path, monkeypatch):
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[SCULPT_STAGE],
                   variants=[{"id": f"v{i}", "set": {}} for i in range(65)])
    assert _refusal(root, out, doc).error_class == "too-many-variants"
    result = run(root, out, doc, allow_many=True, dry_run=True)
    assert len(result.receipt["variants"]) == 65 and result.failed is False


def test_an_existing_output_refuses_without_force(tmp_path, monkeypatch):
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=TWO_VARIANTS)
    (out / "utapau-s2.ted").write_bytes(b"old")
    assert _refusal(root, out, doc).error_class == "output-exists"
    assert (out / "utapau-s2.ted").read_bytes() == b"old"
    assert not (out / "utapau-s1.ted").exists()


def test_an_output_that_aliases_an_input_refuses(tmp_path, monkeypatch):
    """Section 4.2: a resolved output may alias no input."""
    root, out = build_env(tmp_path, monkeypatch)
    (root / "utapau-s1.ted").write_text(
        json.dumps(_sculpt_doc(_RECT_ALL)), encoding="utf-8")
    doc = plan_doc(
        stages=[{"id": "hills", "verb": "sculpt",
                 "args": {"plan": "utapau-s1.ted"}}],
        variants=[{"id": "s1", "set": {}}])
    # --out-dir is the source directory, so the output names the plan input.
    refusal = _refusal(root, root, doc)
    assert refusal.error_class == "output-aliases-input"

    # The build plan itself is an input no output may overwrite.
    plan_path = write_plan(
        root, plan_doc(stages=[SCULPT_STAGE], variants=[{"id": "p", "set": {}}]),
        name="utapau-p.ted")
    with pytest.raises(ted_build.BuildError) as excinfo:
        ted_build.run_build(plan_path, root)
    assert excinfo.value.error_class == "output-aliases-input"


@pytest.mark.parametrize("target", ["plan", "input", "output"])
def test_a_report_that_aliases_a_plan_file_refuses(
        tmp_path, monkeypatch, target):
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=[{"id": "s1", "set": {}}])
    report = {"plan": root / "plan.json", "input": root / "sculpt.json",
              "output": out / "utapau-s1.ted"}[target]
    refusal = _refusal(root, out, doc, report=report)
    assert refusal.error_class == "invalid-report-path"
    assert not (out / "utapau-s1.ted").exists()


# --- per-variant failures (section 4.2) --------------------------------------


def test_a_refusing_stage_fails_one_variant_not_the_batch(
        tmp_path, monkeypatch):
    """Section 4.2: the refusal carries the stage id and the verb's class,
    nothing is written for that variant and the batch continues."""
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[SCULPT_STAGE, APPLY_STAGE],
                   variants=[{"id": "good", "set": {}},
                             {"id": "bad",
                              "set": {"stages.hills.plan": "empty.json"}},
                             {"id": "also-good", "set": {}}])
    result = run(root, out, doc)

    assert result.failed is True
    rows = {row["id"]: row for row in result.receipt["variants"]}
    assert rows["bad"]["error_class"] == "empty-sculpt"
    assert rows["bad"]["error_stage"] == "hills"
    assert rows["bad"]["output"] is None and rows["bad"]["promoted"] is False
    # The refused stage still reports its receipt; the later stage never ran.
    assert [stage["id"] for stage in rows["bad"]["stages"]] == ["hills"]
    assert rows["bad"]["stages"][0]["error_class"] == "empty-sculpt"
    assert not (out / "utapau-bad.ted").exists()
    for good in ("good", "also-good"):
        assert rows[good]["error_class"] is None
        assert (out / f"utapau-{good}.ted").exists()


def test_fail_fast_stops_after_the_first_failing_variant(tmp_path, monkeypatch):
    root, out = build_env(tmp_path, monkeypatch)
    doc = plan_doc(stages=[SCULPT_STAGE],
                   variants=[{"id": "bad",
                              "set": {"stages.hills.plan": "empty.json"}},
                             {"id": "good", "set": {}}])
    result = run(root, out, doc, fail_fast=True)
    assert result.failed is True
    assert [row["id"] for row in result.receipt["variants"]] == ["bad"]
    assert list(out.iterdir()) == []


def test_force_touches_only_named_files_and_leaves_a_failed_variants_file(
        tmp_path, monkeypatch):
    """Section 4.2: ``--force`` overwrites only files this plan names and
    records ``overwritten_sha256``; a failed variant's pre-existing file is
    left untouched and recorded ``stale``."""
    root, out = build_env(tmp_path, monkeypatch)
    (out / "utapau-good.ted").write_bytes(b"old-good")
    (out / "utapau-bad.ted").write_bytes(b"old-bad")
    (out / "bystander.ted").write_bytes(b"untouched")
    doc = plan_doc(stages=[SCULPT_STAGE],
                   variants=[{"id": "good", "set": {}},
                             {"id": "bad",
                              "set": {"stages.hills.plan": "empty.json"}}])
    result = run(root, out, doc, force=True)

    rows = {row["id"]: row for row in result.receipt["variants"]}
    assert rows["good"]["overwritten_sha256"] == hashlib.sha256(
        b"old-good").hexdigest()
    assert rows["good"]["stale"] is False
    assert (out / "utapau-good.ted").read_bytes() != b"old-good"
    assert rows["bad"]["stale"] is True
    assert rows["bad"]["overwritten_sha256"] is None
    assert (out / "utapau-bad.ted").read_bytes() == b"old-bad"
    assert (out / "bystander.ted").read_bytes() == b"untouched"


def test_a_failed_install_is_a_per_variant_promotion_failure(
        tmp_path, monkeypatch):
    """Section 4.3: a failed install fails THAT variant (exit 1); the
    installed variants stay."""
    root, out = build_env(tmp_path, monkeypatch)
    calls = []
    real_install = ted_edit.install

    def flaky(path, after, *, backup, **kwargs):
        calls.append(Path(path).name)
        if len(calls) == 1:
            raise ted_edit.InstallFailed("injected")
        return real_install(path, after, backup=backup, **kwargs)

    monkeypatch.setattr(ted_edit, "install", flaky)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=TWO_VARIANTS)
    result = run(root, out, doc)

    rows = {row["id"]: row for row in result.receipt["variants"]}
    assert result.failed is True
    assert rows["s1"]["error_class"] == "promotion-failure"
    assert rows["s1"]["output"] is None
    assert rows["s2"]["error_class"] is None
    assert (out / "utapau-s2.ted").exists()
    assert not (out / "utapau-s1.ted").exists()


def test_a_false_write_flag_refuses_the_real_run_and_dry_run_is_exempt(
        tmp_path, monkeypatch):
    """Section 4.2: a real run refuses a stage whose write flag is False,
    with the verb's class; ``--dry-run`` ignores the write flags as the
    verbs' dry-runs do."""
    root, out = build_env(tmp_path, monkeypatch)
    monkeypatch.setattr(ted_terrain, "TERRAIN_HEIGHT_WRITE_VERIFIED", False)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=[{"id": "s1", "set": {}}])

    refused = run(root, out, doc)
    assert refused.failed is True
    row = refused.receipt["variants"][0]
    assert row["error_class"] == "terrain-height-write-unverified"
    assert row["error_stage"] == "hills"
    assert list(out.iterdir()) == []

    exempt = run(root, out, doc, dry_run=True)
    assert exempt.failed is False
    assert exempt.receipt["variants"][0]["output_sha256"] is not None
    assert list(out.iterdir()) == []


def test_a_false_canvas_mint_flag_refuses_the_base_before_anything_runs(
        tmp_path, monkeypatch):
    """The canvas base is planned and minted in preflight, so its own write
    flag refuses the whole batch with exit 2 and the verb's class."""
    root, out = build_env(tmp_path, monkeypatch)
    monkeypatch.setattr(ted_terrain, "CANVAS_MINT_VERIFIED", False)
    doc = plan_doc(base=CANVAS_BASE, stages=[SCULPT_STAGE])
    refusal = _refusal(root, out, doc)
    assert refusal.error_class == "stage-input-invalid"
    assert refusal.stage_class == "canvas-mint-unverified"
    assert list(out.iterdir()) == []
    # A dry run is exempt, exactly as the kernel CLI `canvas --dry-run` verb is.
    assert run(root, out, doc, dry_run=True).failed is False


def test_the_final_kernel_gate_fails_the_variant(tmp_path, monkeypatch):
    """Section 4.2's final gate proves the WHOLE composed chain left the
    base's degradation count unchanged; its failure is per-variant."""
    root, out = build_env(tmp_path, monkeypatch)

    def refuse(original, staged):
        raise ted_populate.PopulateRefusal("kernel-gate", "injected")

    monkeypatch.setattr(ted_populate, "kernel_gate", refuse)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=[{"id": "s1", "set": {}}])
    result = run(root, out, doc)
    row = result.receipt["variants"][0]
    assert result.failed is True and row["error_class"] == "kernel-gate"
    # Every stage passed: the gate is not a repeat of the per-stage ones.
    assert row["error_stage"] is None
    assert row["stages"][0]["error_class"] is None
    assert list(out.iterdir()) == []


# --- read-once inputs, cached mints, dry run --------------------------------


def test_inputs_are_read_and_hashed_once_before_any_variant_runs(
        tmp_path, monkeypatch):
    """Section 4.2: the loaders' ``arguments`` objects are reused for the
    whole batch, so a file changed after preflight cannot change an output."""
    root, out = build_env(tmp_path, monkeypatch)
    real_install = ted_edit.install
    rewritten = []

    def rewrite_then_install(path, after, *, backup, **kwargs):
        if not rewritten:
            # Swap the sculpt plan for one that would select nothing.
            (root / "sculpt.json").write_text(
                json.dumps(_sculpt_doc(_RECT_NONE)), encoding="utf-8")
            rewritten.append(True)
        return real_install(path, after, backup=backup, **kwargs)

    monkeypatch.setattr(ted_edit, "install", rewrite_then_install)
    doc = plan_doc(stages=[SCULPT_STAGE], variants=TWO_VARIANTS)
    result = run(root, out, doc)

    assert result.failed is False and rewritten
    first, second = result.receipt["variants"]
    assert first["output_sha256"] == second["output_sha256"]
    # The receipt's digest is the one preflight took, not the new file's.
    row = next(entry for entry in result.receipt["inputs"]
               if Path(entry["path"]).name == "sculpt.json")
    assert row["sha256"] != hashlib.sha256(
        (root / "sculpt.json").read_bytes()).hexdigest()


def test_one_canvas_mint_per_distinct_base_args(tmp_path, monkeypatch):
    """Section 4.2: two variants sharing base args read and parse the
    template once and mint once."""
    root, out = build_env(tmp_path, monkeypatch)
    loads, mints = [], []
    real_load = ted_stages.load_canvas_arguments
    real_stage = ted_stages.stage_canvas

    def counted_load(template_path, **kwargs):
        loads.append(str(template_path))
        return real_load(template_path, **kwargs)

    def counted_stage(input_bytes, arguments, **kwargs):
        mints.append(arguments)
        return real_stage(input_bytes, arguments, **kwargs)

    monkeypatch.setattr(ted_stages, "load_canvas_arguments", counted_load)
    monkeypatch.setattr(ted_stages, "stage_canvas", counted_stage)

    doc = plan_doc(base=CANVAS_BASE, stages=[SCULPT_STAGE],
                   variants=[{"id": "a", "set": {}}, {"id": "b", "set": {}},
                             {"id": "c", "set": {"base.canvas.patches": "3x2"}}])
    result = run(root, out, doc)
    assert result.failed is False
    # Three variants, two DISTINCT base args: two loads and two mints.
    assert len(loads) == 2 and len(mints) == 2
    rows = {row["id"]: row for row in result.receipt["variants"]}
    assert rows["a"]["output_sha256"] == rows["b"]["output_sha256"]
    assert rows["c"]["output_sha256"] != rows["a"]["output_sha256"]


def test_stage_arguments_are_loaded_once_per_distinct_resolved_args(
        tmp_path, monkeypatch):
    """Two variants sharing a stage's resolved args load, hash, parse and
    validate its inputs once."""
    root, out = build_env(tmp_path, monkeypatch)
    loads = []
    real_load = ted_stages.load_terrain_plan

    def counted(command, plan_path, operation=None):
        loads.append(str(plan_path))
        return real_load(command, plan_path, operation)

    monkeypatch.setattr(ted_stages, "load_terrain_plan", counted)
    doc = plan_doc(stages=[SCULPT_STAGE],
                   variants=[{"id": "a", "set": {}}, {"id": "b", "set": {}},
                             {"id": "c",
                              "set": {"stages.hills.plan": "empty.json"}}])
    run(root, out, doc)
    assert len(loads) == 2 and len(set(loads)) == 2


def test_dry_run_runs_everything_and_writes_nothing(tmp_path, monkeypatch):
    """Section 4.2: ``--dry-run`` runs every stage and gate and installs
    nothing."""
    root, out = build_env(tmp_path, monkeypatch)

    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must install nothing")

    monkeypatch.setattr(ted_edit, "install", refuse)
    doc = plan_doc(variants=TWO_VARIANTS)
    result = run(root, out, doc, dry_run=True)

    assert result.failed is False
    assert list(out.iterdir()) == []
    for row in result.receipt["variants"]:
        assert row["error_class"] is None and row["promoted"] is False
        assert row["output"] == str(out / f"utapau-{row['id']}.ted")
        assert row["output_sha256"] is not None
        assert len(row["stages"]) == 3
    assert result.receipt["dry_run"] is True


def test_the_builder_never_imports_tedmap(tmp_path, monkeypatch):
    """Design section 3.1 / 4: ``eaw_formats`` is a leaf; ``ted_build``
    imports the stage layer and the verb modules and never the CLI."""
    source = Path(ted_build.__file__).read_text(encoding="utf-8")
    assert "import tedmap" not in source
    assert "import argparse" not in source
    assert "print(" not in source
    # The kernels and the installer are resolved on the SHARED module
    # objects, so a monkeypatch of either reaches the builder.
    assert ted_build.ted_stages is ted_stages
    assert ted_build.ted_edit is ted_edit
