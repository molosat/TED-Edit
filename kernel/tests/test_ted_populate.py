import copy
import hashlib
import json
import math
import os
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_populate

BASE_PLAN = {
    "schema": "ted-population-plan/1",
    "seed": 42,
    "placements": [
        {"type": "PROP_X", "at": [100.0, 200.0], "z": "terrain",
         "rotate": [0.0, 0.0, 90.0]}
    ],
    "scatters": [
        {"types": {"PROP_ROCK_A": 3, "PROP_ROCK_B": 1},
         "region": {"rect": [0.0, 0.0, 100.0, 100.0]},
         "count": 4,
         "z": "terrain",
         "yaw": "random",
         "min_spacing": 5.0}
    ],
}


def plan_with(mutate):
    doc = copy.deepcopy(BASE_PLAN)
    mutate(doc)
    return doc


def test_validate_plan_happy_path_defaults_and_canonicalization():
    doc = plan_with(lambda d: None)
    doc["placements"].append({"type": "prop_lower", "at": [1.0, 2.0, 3.0]})
    plan = ted_populate.validate_plan(doc)
    assert plan.seed == 42
    first, second = plan.placements
    assert first.type_name == "PROP_X"
    assert first.z == "terrain"
    assert first.rotate == (0.0, 0.0, 90.0)
    assert second.type_name == "PROP_LOWER"
    assert second.z == 3.0
    assert second.rotate == (0.0, 0.0, 0.0)
    scatter = plan.scatters[0]
    assert scatter.types == {"PROP_ROCK_A": 3, "PROP_ROCK_B": 1}
    assert scatter.region_kind == "rect"
    assert scatter.min_spacing == 5.0
    assert scatter.yaw == "random"


def test_validate_plan_minimal_document():
    plan = ted_populate.validate_plan({"schema": "ted-population-plan/1"})
    assert plan.seed is None
    assert plan.placements == ()
    assert plan.scatters == ()


def _del_key(container_path, key):
    def mutate(doc):
        target = doc
        for part in container_path:
            target = target[part]
        del target[key]
    return mutate


def _set_key(container_path, key, value):
    def mutate(doc):
        target = doc
        for part in container_path:
            target = target[part]
        target[key] = value
    return mutate


VALIDATION_CASES = [
    # (label, error class, plan mutation)
    ("not-an-object", "invalid-plan-shape", None),  # handled separately
    ("missing-schema", "invalid-plan-shape", _del_key((), "schema")),
    ("wrong-schema", "invalid-plan-shape",
     _set_key((), "schema", "ted-population-plan/2")),
    ("placements-not-array", "invalid-plan-shape",
     _set_key((), "placements", {})),
    ("scatters-not-array", "invalid-plan-shape",
     _set_key((), "scatters", {})),
    ("seed-missing-with-scatters", "seed-required", _del_key((), "seed")),
    ("seed-negative", "invalid-seed", _set_key((), "seed", -1)),
    ("seed-float", "invalid-seed", _set_key((), "seed", 1.5)),
    ("seed-bool", "invalid-seed", _set_key((), "seed", True)),
    ("unknown-root-key", "unsupported-key", _set_key((), "extra", 1)),
    ("reserved-mask-key", "unsupported-key",
     _set_key(("scatters", 0), "mask", {})),
    ("placement-not-object", "invalid-plan-shape",
     _set_key((), "placements", [7])),
    ("placement-missing-type", "invalid-plan-shape",
     _del_key(("placements", 0), "type")),
    ("placement-missing-at", "invalid-plan-shape",
     _del_key(("placements", 0), "at")),
    ("placement-unknown-key", "unsupported-key",
     _set_key(("placements", 0), "extra", 1)),
    ("placement-empty-type", "invalid-type-name",
     _set_key(("placements", 0), "type", "")),
    ("placement-non-ascii-type", "invalid-type-name",
     _set_key(("placements", 0), "type", "PROP_é")),
    ("placement-non-string-type", "invalid-type-name",
     _set_key(("placements", 0), "type", 5)),
    ("placement-rotate-wrong-arity", "invalid-rotation",
     _set_key(("placements", 0), "rotate", [0.0, 0.0])),
    ("placement-rotate-nan", "invalid-rotation",
     _set_key(("placements", 0), "rotate", [0.0, 0.0, float("nan")])),
    ("placement-rotate-non-number", "invalid-rotation",
     _set_key(("placements", 0), "rotate", [0.0, 0.0, "x"])),
    ("placement-at-wrong-arity", "invalid-plan-shape",
     _set_key(("placements", 0), "at", [1.0])),
    ("placement-at-non-numeric", "invalid-plan-shape",
     _set_key(("placements", 0), "at", ["x", 2.0])),
    ("placement-two-z-sources", "invalid-z-source",
     _set_key(("placements", 0), "at", [1.0, 2.0, 3.0])),
    ("placement-no-z-source", "invalid-z-source",
     _del_key(("placements", 0), "z")),
    ("placement-bad-z-string", "invalid-z-source",
     _set_key(("placements", 0), "z", "ground")),
    ("placement-x-outside-f32", "invalid-number",
     _set_key(("placements", 0), "at", [1e39, 2.0])),
    ("placement-numeric-z-outside-f32", "invalid-number",
     _set_key(("placements", 0), "z", -1e39)),
    ("placement-rotate-outside-f32", "invalid-number",
     _set_key(("placements", 0), "rotate", [0.0, 0.0, 1e39])),
    ("scatter-not-object", "invalid-plan-shape",
     _set_key((), "scatters", [7])),
    ("scatter-missing-types", "invalid-plan-shape",
     _del_key(("scatters", 0), "types")),
    ("scatter-missing-region", "invalid-plan-shape",
     _del_key(("scatters", 0), "region")),
    ("scatter-missing-count", "invalid-plan-shape",
     _del_key(("scatters", 0), "count")),
    ("scatter-missing-z", "invalid-plan-shape",
     _del_key(("scatters", 0), "z")),
    ("scatter-missing-yaw", "invalid-plan-shape",
     _del_key(("scatters", 0), "yaw")),
    ("scatter-unknown-key", "unsupported-key",
     _set_key(("scatters", 0), "extra", 1)),
    ("scatter-types-empty", "invalid-type-name",
     _set_key(("scatters", 0), "types", {})),
    ("scatter-types-not-map", "invalid-type-name",
     _set_key(("scatters", 0), "types", ["PROP_A"])),
    ("scatter-types-non-ascii-key", "invalid-type-name",
     _set_key(("scatters", 0), "types", {"PROP_é": 1})),
    ("scatter-weight-zero", "invalid-weight",
     _set_key(("scatters", 0), "types", {"PROP_A": 0})),
    ("scatter-weight-negative", "invalid-weight",
     _set_key(("scatters", 0), "types", {"PROP_A": -1})),
    ("scatter-weight-float", "invalid-weight",
     _set_key(("scatters", 0), "types", {"PROP_A": 1.5})),
    ("scatter-duplicate-type-after-uppercase", "duplicate-type",
     _set_key(("scatters", 0), "types", {"PROP_A": 1, "prop_a": 2})),
    ("scatter-bad-z", "invalid-z-source",
     _set_key(("scatters", 0), "z", "ground")),
    ("scatter-bad-yaw", "invalid-rotation",
     _set_key(("scatters", 0), "yaw", "spin")),
    ("scatter-region-both", "invalid-region",
     _set_key(("scatters", 0), "region",
              {"rect": [0.0, 0.0, 1.0, 1.0], "circle": [0.0, 0.0, 1.0]})),
    ("scatter-region-neither", "invalid-region",
     _set_key(("scatters", 0), "region", {})),
    ("scatter-region-unknown-key", "unsupported-key",
     _set_key(("scatters", 0), "region",
              {"rect": [0.0, 0.0, 1.0, 1.0], "blob": 1})),
    ("scatter-rect-wrong-arity", "invalid-region",
     _set_key(("scatters", 0), "region", {"rect": [0.0, 0.0, 1.0]})),
    ("scatter-circle-non-numeric", "invalid-region",
     _set_key(("scatters", 0), "region", {"circle": [0.0, 0.0, "r"]})),
    ("scatter-rect-outside-f32", "invalid-number",
     _set_key(("scatters", 0), "region", {"rect": [0.0, 0.0, 1e39, 1.0]})),
    ("scatter-circle-derived-bound-outside-f32", "invalid-number",
     _set_key(("scatters", 0), "region",
              {"circle": [3.0e38, 0.0, 3.0e38]})),
    ("scatter-count-zero", "invalid-count",
     _set_key(("scatters", 0), "count", 0)),
    ("scatter-count-float", "invalid-count",
     _set_key(("scatters", 0), "count", 1.5)),
    ("scatter-spacing-zero", "invalid-spacing",
     _set_key(("scatters", 0), "min_spacing", 0)),
    ("scatter-spacing-negative", "invalid-spacing",
     _set_key(("scatters", 0), "min_spacing", -1.0)),
    ("scatter-circle-zero-radius", "invalid-region",
     _set_key(("scatters", 0), "region", {"circle": [0.0, 0.0, 0.0]})),
    ("scatter-rect-inverted", "invalid-region",
     _set_key(("scatters", 0), "region", {"rect": [1.0, 0.0, 0.0, 1.0]})),
]


@pytest.mark.parametrize(
    "label,error_class,mutate", VALIDATION_CASES,
    ids=[case[0] for case in VALIDATION_CASES])
def test_plan_validation_classes(label, error_class, mutate):
    doc = [] if mutate is None else plan_with(mutate)
    with pytest.raises(ted_populate.PlanError) as excinfo:
        ted_populate.validate_plan(doc)
    assert excinfo.value.error_class == error_class


def test_seed_optional_only_when_scatters_empty():
    doc = plan_with(_set_key((), "scatters", []))
    del doc["seed"]
    plan = ted_populate.validate_plan(doc)
    assert plan.seed is None


def test_first_failing_check_wins_weight_before_duplicate():
    # Document order: the weight check (scatter bullet) precedes the
    # duplicate-type check (canonicalization bullet).
    doc = plan_with(
        _set_key(("scatters", 0), "types", {"PROP_A": 1, "prop_a": 0}))
    with pytest.raises(ted_populate.PlanError) as excinfo:
        ted_populate.validate_plan(doc)
    assert excinfo.value.error_class == "invalid-weight"


def test_at_third_member_may_be_terrain():
    doc = plan_with(_del_key(("placements", 0), "z"))
    doc["placements"][0]["at"] = [1.0, 2.0, "terrain"]
    plan = ted_populate.validate_plan(doc)
    assert plan.placements[0].z == "terrain"
def make_scatter(**overrides):
    base = dict(
        types={"PROP_ROCK_A": 3, "PROP_ROCK_B": 1},
        region_kind="rect", region=(0.0, 0.0, 100.0, 100.0),
        count=4, z=0.0, yaw="random", min_spacing=0.0)
    base.update(overrides)
    return ted_populate.Scatter(**base)


def test_weighted_choice_consumes_one_draw_and_walks_sorted_keys():
    types = {"B_TYPE": 1, "A_TYPE": 3}  # total 4; sorted: A_TYPE, B_TYPE

    class FixedRng:
        def __init__(self, u):
            self.u = u
            self.calls = 0

        def random(self):
            self.calls += 1
            return self.u

    # u*total = 2.9 < 3 -> A_TYPE; u*total = 3.1 >= 3 -> B_TYPE.
    rng = FixedRng(0.725)
    assert ted_populate.weighted_choice(rng, types) == "A_TYPE"
    assert rng.calls == 1
    assert ted_populate.weighted_choice(FixedRng(0.775), types) == "B_TYPE"
    # Boundary: cumulative weight must STRICTLY exceed u*total.
    assert ted_populate.weighted_choice(FixedRng(0.75), types) == "B_TYPE"


def test_rect_scatter_draw_order_is_pinned():
    scatter = make_scatter(yaw="random")
    rng = random.Random(42)
    points = ted_populate.scatter_points(rng, scatter)

    replica = random.Random(42)
    expected = []
    for _ in range(scatter.count):
        x = 0.0 + replica.random() * 100.0
        y = 0.0 + replica.random() * 100.0
        u = replica.random()  # weighted type draw
        type_name = "PROP_ROCK_A" if 4 * u < 3 else "PROP_ROCK_B"
        yaw = replica.random() * 360.0
        expected.append((type_name, x, y, yaw))
    assert [(p.type_name, p.x, p.y, p.rotate[2]) for p in points] == expected
    assert [p.rotate[:2] for p in points] == [(0.0, 0.0)] * scatter.count


def test_circle_scatter_uses_uniform_disk_method():
    scatter = make_scatter(
        region_kind="circle", region=(10.0, 20.0, 5.0), count=3, yaw=0.0)
    rng = random.Random(7)
    points = ted_populate.scatter_points(rng, scatter)

    replica = random.Random(7)
    expected = []
    for _ in range(scatter.count):
        angle = replica.random() * (2.0 * math.pi)
        radius = 5.0 * math.sqrt(replica.random())
        x = 10.0 + radius * math.cos(angle)
        y = 20.0 + radius * math.sin(angle)
        replica.random()  # weighted type draw (single-type map still draws)
        expected.append((x, y))
    assert [(p.x, p.y) for p in points] == expected
    # Numeric yaw consumes no draw and lands in rotate[2].
    assert all(p.rotate == (0.0, 0.0, 0.0) for p in points)


def test_numeric_yaw_consumes_no_draw():
    random_yaw = ted_populate.scatter_points(
        random.Random(3), make_scatter(count=2, yaw="random"))
    numeric_yaw = ted_populate.scatter_points(
        random.Random(3), make_scatter(count=2, yaw=45.0))
    # Same seed: positions of point 0 agree; the yaw draw shifts point 1
    # for the random-yaw variant only.
    assert (random_yaw[0].x, random_yaw[0].y) == (numeric_yaw[0].x, numeric_yaw[0].y)
    assert (random_yaw[1].x, random_yaw[1].y) != (numeric_yaw[1].x, numeric_yaw[1].y)
    assert all(p.rotate == (0.0, 0.0, 45.0) for p in numeric_yaw)


def test_rejected_attempts_consume_position_draws():
    # min_spacing larger than the region diagonal: after the first accepted
    # point every further candidate is rejected until the budget trips.
    scatter = make_scatter(count=2, min_spacing=1000.0, yaw=0.0)
    rng = random.Random(1)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.scatter_points(rng, scatter)
    assert excinfo.value.error_class == "scatter-budget-exhausted"
    assert "1 of 2" in str(excinfo.value)

    # Budget = count * 64 candidate attempts; each attempt consumes exactly
    # two position uniforms. Attempt 1 accepts (+1 type draw); attempts
    # 2..128 are all rejected (2 draws each, no type draw).
    replica = random.Random(1)
    consumed = 2 + 1 + (2 * 64 - 1) * 2
    for _ in range(consumed):
        replica.random()
    assert rng.random() == replica.random()


def test_min_spacing_rejects_only_within_this_scatter_block():
    scatter = make_scatter(count=1, min_spacing=50.0, yaw=0.0)
    rng = random.Random(9)
    first = ted_populate.scatter_points(rng, scatter)
    second = ted_populate.scatter_points(rng, scatter)
    # Both singleton blocks succeed regardless of cross-block proximity.
    assert len(first) == len(second) == 1


def test_resolve_plan_orders_placements_then_scatters():
    plan = ted_populate.validate_plan(plan_with(lambda d: None))
    resolved = ted_populate.resolve_plan(plan)
    assert resolved[0].type_name == "PROP_X"
    assert (resolved[0].x, resolved[0].y) == (100.0, 200.0)
    assert resolved[0].z == "terrain"
    assert resolved[0].rotate == (0.0, 0.0, 90.0)
    assert len(resolved) == 1 + 4

    # Determinism: identical plan => identical resolution; different seed
    # => different scatter points.
    again = ted_populate.resolve_plan(plan)
    assert again == resolved
    other = ted_populate.validate_plan(plan_with(_set_key((), "seed", 43)))
    assert ted_populate.resolve_plan(other) != resolved


def test_resolve_plan_source_forbids_choices_and_randrange():
    import inspect
    source = inspect.getsource(ted_populate)
    assert "choices(" not in source
    assert "randrange(" not in source
from eaw_formats.ted_format import parse
from ted_fixtures import (
    chunk, height_grid, kind_header, land_map, mini, modern_object_record,
    object_record,
)

EVIDENCE = ted_populate.PlacementEvidence(policy="max-plus-one")
BASE_RECORD = modern_object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _refuses(ted_or_bytes, error_class, kind_assert=None):
    ted = (parse(ted_or_bytes) if isinstance(ted_or_bytes, bytes)
           else ted_or_bytes)
    exc_types = (ted_populate.PopulateRefusal, ted_populate.PlanError)
    with pytest.raises(exc_types) as excinfo:
        ted_populate.preflight(ted, kind_assert=kind_assert)
    assert excinfo.value.error_class == error_class


def test_preflight_happy_path_returns_sole_object_list():
    ted = parse(land_map(BASE_RECORD))
    pre = ted_populate.preflight(ted)
    assert len(pre.object_list.body.children) == 1
    assert pre.kind == "land"
    assert pre.list_root is ted.roots[1]


def test_preflight_kind_assertion_and_space_refusals(monkeypatch):
    land = land_map(BASE_RECORD)
    assert ted_populate.preflight(parse(land), kind_assert="land") is not None
    _refuses(land, "kind-mismatch", kind_assert="space")
    space = land_map(BASE_RECORD, kind=2)
    # Flag-on default since S1 (2026-09-02): a kind-2 header passes the
    # S1 gate; the kind assertion is still checked first.
    assert ted_templates.S1_SPACE_TEMPLATES_VERIFIED is True
    assert ted_populate.preflight(parse(space)).kind == "space"
    _refuses(space, "kind-mismatch", kind_assert="land")
    unknown = land_map(BASE_RECORD, kind=7)
    _refuses(unknown, "unsupported-kind")
    # Explicit flag-off case: the S1 gate refuses a
    # kind-2 header, and the assertion precedes it.
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", False)
    _refuses(space, "unsupported-kind")
    _refuses(space, "kind-mismatch", kind_assert="land")


def test_preflight_header_structure_refusals():
    no_header = land_map(BASE_RECORD)[len(kind_header()):]
    _refuses(no_header, "structure-ambiguous")
    two_headers = kind_header() + land_map(BASE_RECORD)
    _refuses(two_headers, "structure-ambiguous")
    two_kind_minis = land_map(BASE_RECORD).replace(
        kind_header(), chunk(0x00, mini(0x01, (1).to_bytes(4, "little")) * 2), 1)
    _refuses(two_kind_minis, "structure-ambiguous")


def test_preflight_object_list_refusals():
    # Absent c:102 -> generation-unobservable fires (not structure-ambiguous).
    no_102 = kind_header() + chunk(
        0x01, height_grid(4, 4), container_bit=True)
    _refuses(no_102, "generation-unobservable")
    # OBSERVED 2026-10-13: an empty LAND list admits the first record.
    assert ted_populate.preflight(parse(land_map())).kind == "land"
    # A foreign non-c:44C child -> structure-ambiguous.
    foreign_child = chunk(0x123, b"")
    obj_list = chunk(0x01, BASE_RECORD + foreign_child, container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    data = kind_header() + chunk(
        0x01, height_grid(4, 4) + objects, container_bit=True)
    _refuses(data, "structure-ambiguous")


def test_preflight_generation_gate_open_after_e2_transplant_oracle():
    # E2 (2026-09-02): the mixed-generation transplant oracle passed (a
    # normalized minted record inserted into a shipping-era retail map
    # survived editor load + warm-save with all legacy records), so
    # shipping-era targets are accepted.
    assert ted_populate.E2_TRANSPLANT_VERIFIED is True
    legacy = object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert ted_populate.preflight(parse(land_map(legacy))) is not None
    four_byte = modern_object_record(
        1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ptr_4b0=b"\x00" * 4)
    assert ted_populate.preflight(parse(land_map(four_byte))) is not None


def test_preflight_generation_gate_refuses_when_flag_is_off(monkeypatch):
    monkeypatch.setattr(ted_populate, "E2_TRANSPLANT_VERIFIED", False)
    # Legacy fixture record: 8-byte c:454 slots but NO c:4B0 m:0x06 and no
    # modern minis -> no complete width signal -> not proven modern.
    legacy = object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    _refuses(land_map(legacy), "mixed-generation-unverified")
    # A 4-byte pointer slot is shipping-era generation.
    four_byte = modern_object_record(
        1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ptr_4b0=b"\x00" * 4)
    _refuses(land_map(four_byte), "mixed-generation-unverified")
    # One legacy record among modern ones still refuses.
    _refuses(land_map(BASE_RECORD, legacy), "mixed-generation-unverified")


from ted_fixtures import (  # noqa: E402
    raw_root_c3, space_bounds, space_header, space_map, team_entry,
)


def test_header_kind_returns_land_space_or_none():
    assert ted_populate.header_kind(parse(land_map(BASE_RECORD))) == "land"
    assert ted_populate.header_kind(parse(space_map(BASE_RECORD))) == "space"
    assert ted_populate.header_kind(parse(land_map(BASE_RECORD, kind=7))) is None


def test_header_kind_refuses_header_structure_only():
    two_headers = kind_header() + land_map(BASE_RECORD)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.header_kind(parse(two_headers))
    assert excinfo.value.error_class == "structure-ambiguous"
    short_kind = chunk(0x00, mini(0x01, b"\x02\x00")) + land_map(BASE_RECORD)[
        len(kind_header()):]
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.header_kind(parse(short_kind))
    assert excinfo.value.error_class == "structure-ambiguous"


def test_preflight_space_refuses_at_the_s1_gate_before_object_list_checks(
        monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", False)
    # An EMPTY object list would refuse generation-unobservable after the
    # S1 gate; the S1 gate fires first.
    _refuses(space_map(), "unsupported-kind")
    _refuses(space_map(BASE_RECORD), "unsupported-kind")
    # The assertion still precedes the S1 gate.
    _refuses(space_map(BASE_RECORD), "kind-mismatch", kind_assert="land")


def test_preflight_space_passes_once_s1_is_on(monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    ted = parse(space_map(BASE_RECORD, root_c3=raw_root_c3()))
    pre = ted_populate.preflight(ted, kind_assert="space")
    assert pre.kind == "space"
    assert len(pre.object_list.body.children) == 1
    assert pre.list_root is ted.roots[2]
    # Phase 3 section 5.1: an EMPTY space list proceeds while E2 is on and
    # still refuses with E2 off.
    assert ted_populate.preflight(
        parse(space_map()), kind_assert="space").kind == "space"
    with monkeypatch.context() as m:
        m.setattr(ted_populate, "E2_TRANSPLANT_VERIFIED", False)
        _refuses(space_map(), "generation-unobservable")
    _refuses(space_map(BASE_RECORD, kind=7), "unsupported-kind")
    _refuses(space_map(BASE_RECORD, kind=7), "kind-mismatch",
             kind_assert="space")


def test_preflight_list_root_ignores_extra_root_c1_chunks(monkeypatch):
    # Preflight accepts extra root c:1 chunks that carry no object list;
    # list_root must be the one that carries it, matched by identity.
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    extra = chunk(0x01, chunk(0x103, mini(0x04, b"\x00" * 12)),
                  container_bit=True)
    ted = parse(space_map(BASE_RECORD) + extra)
    pre = ted_populate.preflight(ted)
    assert pre.list_root is ted.roots[1]
    assert pre.list_root is not ted.roots[2]


def test_allocate_ids_default_policy_is_e3_max_plus_one():
    # E3 (2026-09-02): first placement on an empty map got id 1 and ids
    # are unique-only (never contiguous) across the corpus; no counter
    # site exists outside the object list -> max+1, never reuse.
    assert ted_populate.E3_PLACEMENT_EVIDENCE == \
        ted_populate.PlacementEvidence(policy="max-plus-one")
    assert ted_populate.allocate_ids([1, 2], 1) == [3]
    assert ted_populate.allocate_ids([], 1) == [1]


def test_allocate_ids_refuses_without_e3_evidence(monkeypatch):
    monkeypatch.setattr(ted_populate, "E3_PLACEMENT_EVIDENCE", None)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.allocate_ids([1, 2], 1)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.allocate_ids(
            [1], 1, evidence=ted_populate.PlacementEvidence(policy="other"))
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"


def test_allocate_ids_max_plus_one_under_injected_evidence():
    assert ted_populate.allocate_ids([5, 2, 9], 3, evidence=EVIDENCE) == \
        [10, 11, 12]
    assert ted_populate.allocate_ids([], 2, evidence=EVIDENCE) == [1, 2]


def test_allocate_ids_refuses_u32_exhaustion_instead_of_wrapping():
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.allocate_ids([0xFFFFFFFF - 1], 2, evidence=EVIDENCE)
    assert excinfo.value.error_class == "object-id-exhausted"
from eaw_formats import ted_templates, ted_terrain
from eaw_formats.crc import eaw_crc32

BUILD = "Version 1.1, Copyright 2023 Petroglyph"


def normalized_template(name):
    record = modern_object_record(
        0, eaw_crc32(name), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return ted_templates.Template(
        type_name=name, kind="land", record_bytes=record)


def make_index(*names):
    return ted_templates.TemplateIndex(
        editor_build=BUILD,
        templates={name: normalized_template(name) for name in names})


INDEX = make_index("PROP_X", "PROP_ROCK_A", "PROP_ROCK_B")


def job(type_name="PROP_X", x=10.0, y=20.0, z=5.0, rotate=(0.0, 0.0, 90.0)):
    return ted_populate.ResolvedPlacement(
        type_name=type_name, x=x, y=y, z=z, rotate=rotate)


def test_synthesize_appends_at_end_and_rewrites_exactly_five_minis():
    original = land_map(BASE_RECORD)
    result = ted_populate.synthesize(
        original, [job()], INDEX, evidence=EVIDENCE)
    assert result.prior_count == 1
    assert len(result.placed) == 1
    placed = result.placed[0]
    assert placed.objectid == 2
    assert placed.type_crc == eaw_crc32("PROP_X")
    assert placed.position == (10.0, 20.0, 5.0)

    staged = parse(result.staged_bytes)
    children = staged.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children
    assert len(children) == 2
    # The pre-existing record is byte-identical (append at END only).
    span = children[0].src_span
    assert result.staged_bytes[span.offset:span.offset + span.length] == \
        BASE_RECORD
    # The appended record equals the template with EXACTLY the five 3.4
    # minis rewritten (position + mirror, rotation + mirror, id).
    minis = {m.mini_id: m.payload
             for m in ted_templates.record_minis(children[1])}
    assert minis[0x00] == struct.pack("<I", 2)
    assert minis[0x04] == struct.pack("<fff", 10.0, 20.0, 5.0)
    assert minis[0x15] == minis[0x04]
    assert minis[0x05] == struct.pack("<fff", 0.0, 0.0, 90.0)
    assert minis[0x12] == minis[0x05]
    # Untouched template bytes survive verbatim (CRC, pointer slots,
    # modern minis).
    assert minis[0x01] == struct.pack("<I", eaw_crc32("PROP_X"))
    assert minis[0x06] == b"\x00" * 8
    for mini_id in (0x36, 0x37, 0x3B):
        assert minis[mini_id] == b"\x00" * 4


def test_synthesize_orders_ids_and_records_in_placement_order():
    original = land_map(BASE_RECORD)
    jobs = [job("PROP_ROCK_A", x=1.0), job("PROP_ROCK_B", x=2.0),
            job("PROP_X", x=3.0)]
    result = ted_populate.synthesize(original, jobs, INDEX, evidence=EVIDENCE)
    assert [p.objectid for p in result.placed] == [2, 3, 4]
    staged = parse(result.staged_bytes)
    children = staged.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children
    appended = children[1:]
    ids = [struct.unpack("<I", next(
        m.payload for m in ted_templates.record_minis(c)
        if m.mini_id == 0x00))[0] for c in appended]
    assert ids == [2, 3, 4]


def test_synthesize_non_f32_exact_values_round_trip_through_registry():
    # 0.1 is not exactly representable in binary32; the registry gate must
    # compare through the f32 codec, not against the float64 input.
    result = ted_populate.synthesize(
        land_map(BASE_RECORD),
        [job(x=0.1, y=0.2, z=0.3, rotate=(0.0, 0.0, 0.1))],
        INDEX, evidence=EVIDENCE)
    assert len(result.placed) == 1


def test_full_pipeline_determinism_same_seed_same_bytes():
    plan_doc = plan_with(_set_key(
        ("placements", 0), "z", 5.0))
    plan = ted_populate.validate_plan(plan_doc)
    index = make_index("PROP_X", "PROP_ROCK_A", "PROP_ROCK_B")
    original = land_map(BASE_RECORD)

    def run(doc_plan):
        resolved = ted_populate.resolve_plan(doc_plan)
        resolved = [ted_populate.ResolvedPlacement(
            type_name=r.type_name, x=r.x, y=r.y,
            z=0.0 if r.z == "terrain" else r.z, rotate=r.rotate)
            for r in resolved]
        return ted_populate.synthesize(
            original, resolved, index, evidence=EVIDENCE).staged_bytes

    first = run(plan)
    second = run(ted_populate.validate_plan(plan_doc))
    assert first == second
    other_doc = plan_with(_set_key(("placements", 0), "z", 5.0))
    other_doc["seed"] = 43
    assert run(ted_populate.validate_plan(other_doc)) != first


def test_synthesize_terrain_z_samples_the_heightfield():
    # 2x2 grid rows [0, 25] / [50, 100]; (10, 10) is the cell center.
    original = land_map(BASE_RECORD, grid=height_grid(2, 2, [0, 512, 1024, 2048]))
    result = ted_populate.synthesize(
        original, [job(x=10.0, y=10.0, z="terrain")], INDEX, evidence=EVIDENCE)
    assert result.placed[0].position == (10.0, 10.0, pytest.approx(43.75))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            original, [job(x=25.0, y=0.0, z="terrain")], INDEX, evidence=EVIDENCE)
    assert excinfo.value.error_class == "position-outside-terrain"


def test_synthesize_terrain_z_refuses_when_e1_flag_is_off(monkeypatch):
    monkeypatch.setattr(ted_terrain, "E1_OBJECT_FRAME_VERIFIED", False)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            land_map(BASE_RECORD), [job(z="terrain")], INDEX,
            evidence=EVIDENCE)
    assert excinfo.value.error_class == "heightfield-unverified"


# --- E3 placement bookkeeping: root c:2 team entries -----------------------
from eaw_formats.ted_objects import objects_roster  # noqa: E402

# Harvester evidence (2026-09-02 sessions A/C + 3198-entry corpus census):
# a team-owning class placement appends ONE c:2/c:0B entry {m:0x0C objectid,
# m:0x0D type CRC, m:0x0E x/(20*w), m:0x0F y/(20*h)} with w/h the grid
# VERTEX counts (== the c:0 m:0x10/0x11 header dims when present); c:2 entry
# order mirrors object-list order, so appended records get appended entries.

def team_template(name):
    record = modern_object_record(
        0, eaw_crc32(name), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return ted_templates.Template(
        type_name=name, kind="land", record_bytes=record, team_entry=True)


TEAM_INDEX = ted_templates.TemplateIndex(
    editor_build=BUILD,
    templates={"PROP_X": normalized_template("PROP_X"),
               "MARKER_M": team_template("MARKER_M")})


def _team_entries(data):
    ted = parse(data)
    out = []
    for node in ted.find_all((("c", 0x02), ("c", 0x0B))):
        minis = {m.mini_id: m.payload for m in node.body.minis}
        out.append((struct.unpack("<I", minis[0x0C])[0],
                    struct.unpack("<I", minis[0x0D])[0],
                    struct.unpack("<f", minis[0x0E])[0],
                    struct.unpack("<f", minis[0x0F])[0]))
    return out


def _team_map(*records, grid=None):
    from ted_fixtures import team_entry
    return land_map(*records, grid=grid,
                    team_entries=(team_entry(1, key=111, vec=(0.1, 0.2)),))


def test_synthesize_team_entry_appends_c2_entry_in_placement_order(tt_off):
    # 4x4 vertex grid -> denominators 20*4 = 80 on both axes.
    original = _team_map(BASE_RECORD)
    jobs = [job("MARKER_M", x=40.0, y=20.0, z=0.0),
            job("PROP_X", x=1.0, y=1.0, z=0.0),
            job("MARKER_M", x=80.0, y=0.0, z=0.0)]
    result = ted_populate.synthesize(original, jobs, TEAM_INDEX, evidence=EVIDENCE)
    assert [p.team_entry for p in result.placed] == [True, False, True]
    entries = _team_entries(result.staged_bytes)
    assert entries[0] == (1, 111, pytest.approx(0.1), pytest.approx(0.2))
    assert entries[1:] == [(2, eaw_crc32("MARKER_M"), 0.5, 0.25),
                           (4, eaw_crc32("MARKER_M"), 1.0, 0.0)]
    roster = {o.objectid: o for o in objects_roster(parse(result.staged_bytes))}
    assert [roster[i].has_team_entry for i in (2, 3, 4)] == [True, False, True]


def test_synthesize_prop_leaves_c2_untouched(tt_off):
    original = _team_map(BASE_RECORD)
    result = ted_populate.synthesize(original, [job()], TEAM_INDEX, evidence=EVIDENCE)
    assert _team_entries(result.staged_bytes) == _team_entries(original)
    assert result.placed[0].team_entry is False


def test_synthesize_team_entry_refuses_without_root_c2_while_s2_is_off(tt_off, monkeypatch):
    # The design notes flag-off case: converted when
    # S2_TABLE_CREATION_VERIFIED flipped True (2026-09-02). Flag-on
    # counterparts: test_synthesize_creates_root_c2_on_land_by_default
    # below and test_synthesize_creates_root_c2_on_land_under_s2.
    monkeypatch.setattr(ted_populate, "S2_TABLE_CREATION_VERIFIED", False)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            land_map(BASE_RECORD), [job("MARKER_M")], TEAM_INDEX, evidence=EVIDENCE)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"
    assert "c:2" in str(excinfo.value)


def test_synthesize_creates_root_c2_on_land_by_default():
    # The shipped default after S2 (no fixture): the same land input now
    # creates the table.
    assert ted_populate.S2_TABLE_CREATION_VERIFIED is True
    result = ted_populate.synthesize(
        land_map(BASE_RECORD), [job("MARKER_M")], TEAM_INDEX, evidence=EVIDENCE)
    assert result.table_created is True
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x02, 0x01]
    assert len(_team_entries(result.staged_bytes)) == 1


def test_synthesize_team_entry_uses_header_dims_cross_check():
    # Header world dims (c:0 m:0x10/0x11) must equal 20 * vertex count.
    header = kind_header() + b""
    good = chunk(0x00, mini(0x01, struct.pack("<I", 1))
                 + mini(0x10, struct.pack("<f", 80.0))
                 + mini(0x11, struct.pack("<f", 80.0)))
    bad = chunk(0x00, mini(0x01, struct.pack("<I", 1))
                + mini(0x10, struct.pack("<f", 60.0))
                + mini(0x11, struct.pack("<f", 80.0)))
    base = _team_map(BASE_RECORD)
    result = ted_populate.synthesize(
        base.replace(header, good, 1), [job("MARKER_M", x=40.0, y=40.0, z=0.0)],
        TEAM_INDEX, evidence=EVIDENCE)
    assert _team_entries(result.staged_bytes)[-1][2:] == (0.5, 0.5)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            base.replace(header, bad, 1), [job("MARKER_M")], TEAM_INDEX,
            evidence=EVIDENCE)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"


def test_synthesize_team_entry_refuses_unproven_entry_shape():
    # An existing entry lacking one of the four proven minis means the
    # table shape is not the census-proven one.
    odd = chunk(0x0B, mini(0x0C, struct.pack("<I", 1))
                + mini(0x0D, struct.pack("<I", 111)))
    original = land_map(BASE_RECORD, team_entries=(odd,))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            original, [job("MARKER_M")], TEAM_INDEX, evidence=EVIDENCE)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"


def test_registry_gate_reads_back_the_team_entry():
    original = _team_map(BASE_RECORD)
    result = ted_populate.synthesize(
        original, [job("MARKER_M", x=40.0, y=20.0, z=0.0)], TEAM_INDEX,
        evidence=EVIDENCE)
    ted = parse(result.staged_bytes)
    entry = ted.find_all((("c", 0x02), ("c", 0x0B)))[-1]
    for m in entry.body.minis:
        if m.mini_id == 0x0E:
            m.payload = struct.pack("<f", 0.75)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.registry_gate(
            ted.to_bytes(use_cache=False), result.placed, result.prior_count,
            prior_team_count=1)
    assert excinfo.value.error_class == "registry-gate"
    assert "team" in str(excinfo.value)
    # The unmodified staged bytes pass with the same prior count.
    ted_populate.registry_gate(result.staged_bytes, result.placed,
                               result.prior_count, prior_team_count=1)
    # A wrong prior count (an entry vanished) fails.
    with pytest.raises(ted_populate.PopulateRefusal):
        ted_populate.registry_gate(result.staged_bytes, result.placed,
                                   result.prior_count, prior_team_count=0)


def test_editor_survival_check_requires_the_team_entry():
    original = _team_map(BASE_RECORD)
    result = ted_populate.synthesize(
        original, [job("MARKER_M", x=40.0, y=20.0, z=0.0)], TEAM_INDEX,
        evidence=EVIDENCE)
    ted_populate.editor_survival_check(result.staged_bytes, result.placed)
    ted = parse(result.staged_bytes)
    root = [r for r in ted.roots if r.type_id == 0x02][0]
    root.body.children.pop()
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.editor_survival_check(
            ted.to_bytes(use_cache=False), result.placed)
    assert excinfo.value.error_class == "editor-gate"
    assert "team" in str(excinfo.value)


def test_synthesize_team_entry_refuses_extra_minis_in_entry():
    # Corpus shape is EXACTLY the four minis (3401/3401 entries); an
    # entry carrying anything else is an unproven table shape.
    extra = chunk(0x0B, mini(0x0C, struct.pack("<I", 1))
                  + mini(0x0D, struct.pack("<I", 111))
                  + mini(0x0E, struct.pack("<f", 0.1))
                  + mini(0x0F, struct.pack("<f", 0.2))
                  + mini(0x10, struct.pack("<I", 0)))
    original = land_map(BASE_RECORD, team_entries=(extra,))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            original, [job("MARKER_M")], TEAM_INDEX, evidence=EVIDENCE)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"
    assert "m:0x10" in str(excinfo.value)


@pytest.mark.parametrize("dims", [
    # duplicate m:0x10 (an ambiguous header must not collapse to one value)
    mini(0x10, struct.pack("<f", 80.0)) + mini(0x10, struct.pack("<f", 80.0))
    + mini(0x11, struct.pack("<f", 80.0)),
    # NaN never compares unequal through abs(a - b) > tol
    mini(0x10, struct.pack("<f", float("nan")))
    + mini(0x11, struct.pack("<f", 80.0)),
    # infinity is not a world dimension either
    mini(0x10, struct.pack("<f", 80.0))
    + mini(0x11, struct.pack("<f", float("inf"))),
])
def test_synthesize_team_entry_refuses_duplicate_or_non_finite_header_dims(dims):
    header = kind_header() + b""
    bad = chunk(0x00, mini(0x01, struct.pack("<I", 1)) + dims)
    base = _team_map(BASE_RECORD)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            base.replace(header, bad, 1), [job("MARKER_M")], TEAM_INDEX,
            evidence=EVIDENCE)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"
    assert "world dims" in str(excinfo.value)


def _survival_case(mutate):
    original = _team_map(BASE_RECORD)
    result = ted_populate.synthesize(
        original, [job("MARKER_M", x=40.0, y=20.0, z=0.0), job("PROP_X")],
        TEAM_INDEX, evidence=EVIDENCE)
    ted_populate.editor_survival_check(result.staged_bytes, result.placed)
    ted = parse(result.staged_bytes)
    root = [r for r in ted.roots if r.type_id == 0x02][0]
    mutate(root, result.placed)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.editor_survival_check(
            ted.to_bytes(use_cache=False), result.placed)
    assert excinfo.value.error_class == "editor-gate"
    return str(excinfo.value)


def test_editor_survival_check_rejects_a_corrupted_entry_crc():
    def corrupt_crc(root, placed):
        for m in root.body.children[-1].body.minis:
            if m.mini_id == 0x0D:
                m.payload = struct.pack("<I", 0xDEADBEEF)
    assert "type" in _survival_case(corrupt_crc)


def test_editor_survival_check_rejects_a_corrupted_entry_position():
    def corrupt_pos(root, placed):
        for m in root.body.children[-1].body.minis:
            if m.mini_id == 0x0F:
                m.payload = struct.pack("<f", 0.75)
    assert "position" in _survival_case(corrupt_pos)


def test_editor_survival_check_rejects_an_entry_for_a_non_team_placement():
    def add_prop_entry(root, placed):
        prop = [p for p in placed if not p.team_entry][0]
        root.body.children.append(ted_populate._team_entry_node(
            ted_populate._team_entry_payloads(
                prop.objectid, prop.type_crc, prop.position,
                ted_populate.Frame("land", (80.0, 80.0)))))
    assert "unexpected" in _survival_case(add_prop_entry)


def test_editor_survival_check_rejects_a_duplicated_entry():
    def duplicate(root, placed):
        root.body.children.append(root.body.children[-1])
    assert "exactly one" in _survival_case(duplicate)


def test_editor_survival_check_rejects_a_duplicated_mini_inside_the_entry():
    # A second m:0x0E must not be collapsed into "the" position.
    def duplicate_mini(root, placed):
        entry = root.body.children[-1]
        entry.body.minis.append(ted_populate.MiniNode(
            mini_id=0x0E, payload=struct.pack("<f", 0.5),
            rel_span=ted_populate.RelSpan(0, 0)))
    assert "shape" in _survival_case(duplicate_mini)


def test_editor_survival_check_rejects_a_nan_entry_position():
    def nan_pos(root, placed):
        for m in root.body.children[-1].body.minis:
            if m.mini_id == 0x0E:
                m.payload = struct.pack("<f", float("nan"))
    assert "position" in _survival_case(nan_pos)


def test_editor_survival_check_rejects_a_malformed_entry_for_any_placement():
    # An entry of an unproven shape carrying a placed id is a refusal, not
    # something to skip (it would otherwise hide an entry for a prop).
    def malformed_prop_entry(root, placed):
        prop = [p for p in placed if not p.team_entry][0]
        root.body.children.append(chunk_node(0x0B, [
            ted_populate.MiniNode(
                mini_id=0x0C, payload=struct.pack("<I", prop.objectid),
                rel_span=ted_populate.RelSpan(0, 0))]))
    assert "shape" in _survival_case(malformed_prop_entry)


def chunk_node(type_id, minis):
    return ted_populate.ChunkNode(
        type_id=type_id, raw_size_word=0,
        body=ted_populate.MiniBody(list(minis)),
        src_span=ted_populate.SrcSpan(0, 0))


def test_synthesize_missing_template_raises_no_template():
    with pytest.raises(ted_templates.NoTemplate) as excinfo:
        ted_populate.synthesize(
            land_map(BASE_RECORD), [job("PROP_UNMINTED")], INDEX,
            evidence=EVIDENCE)
    assert excinfo.value.error_class == "no-template"


def test_synthesize_without_evidence_refuses_before_any_rewrite(monkeypatch):
    monkeypatch.setattr(ted_populate, "E3_PLACEMENT_EVIDENCE", None)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(land_map(BASE_RECORD), [job()], INDEX)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"


def _staged_with(mutate):
    result = ted_populate.synthesize(
        land_map(BASE_RECORD), [job()], INDEX, evidence=EVIDENCE)
    ted = parse(result.staged_bytes)
    record = ted.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children[-1]
    mutate(ted_templates.record_minis(record))
    return ted.to_bytes(use_cache=False), result


def _set_mini(mini_id, payload):
    def mutate(minis):
        for m in minis:
            if m.mini_id == mini_id:
                m.payload = payload
    return mutate


READBACK_FAILURES = [
    # Each of the FIVE rewritten minis has a named injected-failure branch
    #: wrong value or broken mirror equality.
    ("wrong-id", _set_mini(0x00, struct.pack("<I", 99)), "m:0x00"),
    ("wrong-position", _set_mini(0x04, struct.pack("<fff", 9.0, 9.0, 9.0)),
     "m:0x04"),
    ("broken-position-mirror", _set_mini(0x15, struct.pack("<fff", 9.0, 9.0, 9.0)),
     "m:0x15"),
    ("wrong-rotation", _set_mini(0x05, struct.pack("<fff", 9.0, 9.0, 9.0)),
     "m:0x05"),
    ("broken-rotation-mirror", _set_mini(0x12, struct.pack("<fff", 9.0, 9.0, 9.0)),
     "m:0x12"),
]


@pytest.mark.parametrize("label,mutate,named", READBACK_FAILURES,
                         ids=[case[0] for case in READBACK_FAILURES])
def test_registry_gate_injected_readback_failures(label, mutate, named):
    corrupted, result = _staged_with(mutate)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.registry_gate(
            corrupted, result.placed, result.prior_count)
    assert excinfo.value.error_class == "registry-gate"
    assert named in str(excinfo.value)


def test_registry_gate_detects_duplicate_ids():
    corrupted, result = _staged_with(_set_mini(0x00, struct.pack("<I", 1)))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.registry_gate(
            corrupted, result.placed, result.prior_count)
    assert excinfo.value.error_class == "registry-gate"


def test_kernel_gate_refuses_unparseable_and_degraded_staged_bytes():
    original = land_map(BASE_RECORD)
    result = ted_populate.synthesize(
        original, [job()], INDEX, evidence=EVIDENCE)
    # Truncated staged bytes: root-level overrun -> TedParseError.
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.kernel_gate(original, result.staged_bytes[:-3])
    assert excinfo.value.error_class == "kernel-gate"
    # Degradation-count change: replace the appended record's c:459 body
    # with bytes that cannot tile as chunks.
    ted = parse(result.staged_bytes)
    record = ted.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children[-1]
    for child in record.body.children:
        if child.type_id == 0x459:
            from eaw_formats.ted_format import RawBody
            child.body = RawBody(b"\x01\x02\x03")
    degraded = ted.to_bytes(use_cache=False)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.kernel_gate(original, degraded)
    assert excinfo.value.error_class == "kernel-gate"


def test_editor_survival_check_tolerates_pointer_churn_only():
    result = ted_populate.synthesize(
        land_map(BASE_RECORD), [job()], INDEX, evidence=EVIDENCE)
    # Identity: passes.
    ted_populate.editor_survival_check(result.staged_bytes, result.placed)
    # Pointer-mini churn (the editor's legitimate save behavior): passes.
    churned, _ = _staged_with(_set_mini(0x06, b"\x77" * 8))
    ted_populate.editor_survival_check(churned, result.placed)
    # A dropped record: fails.
    ted = parse(result.staged_bytes)
    obj_list = ted.find_all(ted_populate.OBJECT_LIST_PATH)[0]
    obj_list.body.children.pop()
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.editor_survival_check(
            ted.to_bytes(use_cache=False), result.placed)
    assert excinfo.value.error_class == "editor-gate"
    # A changed rotation: fails.
    rotated, _ = _staged_with(_set_mini(0x05, struct.pack("<fff", 0.0, 0.0, 1.0)))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.editor_survival_check(rotated, result.placed)
    assert excinfo.value.error_class == "editor-gate"
    # A broken rotation mirror: fails (the editor renders from the mirror).
    unmirrored, _ = _staged_with(_set_mini(0x12, struct.pack("<fff", 1.0, 0.0, 0.0)))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.editor_survival_check(unmirrored, result.placed)
    assert excinfo.value.error_class == "editor-gate"


import tedmap


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    # CLI-level tests open the E2/E3 gates the documented test-only way:
    # monkeypatched module constants, restored by pytest.
    monkeypatch.setattr(ted_templates, "E2_PROVEN_EDITOR_BUILD", BUILD)
    monkeypatch.setattr(ted_populate, "E3_PLACEMENT_EVIDENCE", EVIDENCE)
    index_path = tmp_path / "index.json"
    ted_templates.write_index(
        index_path, editor_build=BUILD, session_id="test",
        kind="land",
        records={name: normalized_template(name).record_bytes
                 for name in ("PROP_X", "PROP_ROCK_A", "PROP_ROCK_B")},
        team_entries=set())
    map_path = tmp_path / "map.ted"
    map_path.write_bytes(land_map(BASE_RECORD))
    return index_path, map_path


def write_plan(tmp_path, doc, name="plan.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def numeric_z_plan():
    doc = plan_with(_set_key(("placements", 0), "z", 5.0))
    doc["scatters"][0]["z"] = 0.0
    return doc


def test_cli_populate_happy_path_with_report(tt_off, cli_env, tmp_path):
    index_path, map_path = cli_env
    plan_path = write_plan(tmp_path, numeric_z_plan())
    report_path = tmp_path / "report.json"
    rc = tedmap.main([
        "populate", str(plan_path), str(map_path),
        "--templates", str(index_path), "--report", str(report_path)])
    assert rc == 0
    from eaw_formats import ted_objects
    roster = ted_objects.objects_roster(parse(map_path.read_bytes()))
    assert len(roster) == 1 + 1 + 4
    receipt = json.loads(report_path.read_text(encoding="utf-8"))
    assert receipt["operation"] == "populate"
    assert receipt["map"] == str(map_path)
    assert receipt["promoted"] is True
    assert receipt["table_created"] is False
    assert set(receipt) == {"operation", "map", "placements", "gates",
                            "error_class", "promoted", "table_created",
                            "dry_run"}
    assert receipt["dry_run"] is False
    assert receipt["error_class"] is None
    assert receipt["gates"] == {
        "kernel": "pass", "registry": "pass", "editor": "skipped"}
    assert len(receipt["placements"]) == 5
    assert receipt["placements"][0]["type"] == "PROP_X"
    assert receipt["placements"][0]["id"] == 2
    assert receipt["placements"][0]["position"] == [100.0, 200.0, 5.0]


def test_cli_populate_is_deterministic_across_runs(cli_env, tmp_path):
    index_path, map_path = cli_env
    original = map_path.read_bytes()
    plan_path = write_plan(tmp_path, numeric_z_plan())
    args = ["populate", str(plan_path), str(map_path),
            "--templates", str(index_path)]
    assert tedmap.main(args) == 0
    first = map_path.read_bytes()
    map_path.write_bytes(original)
    assert tedmap.main(args) == 0
    assert map_path.read_bytes() == first


def test_cli_object_create_happy_path(cli_env):
    index_path, map_path = cli_env
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "prop_x",
        "--at", "10,20", "--z", "5", "--rotate", "0,0,90",
        "--templates", str(index_path)])
    assert rc == 0
    from eaw_formats import ted_objects
    roster = ted_objects.objects_roster(parse(map_path.read_bytes()))
    assert len(roster) == 2
    assert roster[1].objectid == 2
    assert roster[1].type_crc == eaw_crc32("PROP_X")
    assert roster[1].position == (10.0, 20.0, 5.0)
    assert roster[1].rotation == (0.0, 0.0, 90.0)


def test_exit_class_inventories_match_spec():
    assert tedmap._POPULATE_EXIT2_CLASSES == frozenset({
        "seed-required", "unsupported-key", "invalid-weight",
        "invalid-count", "invalid-spacing", "invalid-region",
        "duplicate-type", "invalid-z-source", "kind-mismatch",
        "invalid-seed", "invalid-plan-shape", "invalid-type-name",
        "invalid-rotation", "invalid-number", "invalid-report-path",
        "invalid-template-index"})
    assert tedmap._POPULATE_EXIT1_CLASSES == frozenset({
        "no-template", "unsupported-kind", "mixed-generation-unverified",
        "generation-unobservable", "heightfield-unverified",
        "position-outside-terrain", "scatter-budget-exhausted",
        "object-id-exhausted", "placement-bookkeeping-unverified",
        "structure-ambiguous", "kernel-gate", "registry-gate",
        "editor-gate", "template-kind-mismatch", "terrain-unavailable",
        "position-outside-bounds"})


def test_cli_exit2_writes_no_report_and_leaves_map_identical(
        cli_env, tmp_path, capsys):
    index_path, map_path = cli_env
    before = map_path.read_bytes()
    doc = numeric_z_plan()
    del doc["seed"]
    plan_path = write_plan(tmp_path, doc)
    report_path = tmp_path / "r.json"
    rc = tedmap.main([
        "populate", str(plan_path), str(map_path),
        "--templates", str(index_path), "--report", str(report_path)])
    assert rc == 2
    assert "seed-required" in capsys.readouterr().err
    assert not report_path.exists()
    assert map_path.read_bytes() == before


def test_cli_exit1_refusal_writes_report_and_preserves_map(
        cli_env, tmp_path):
    index_path, map_path = cli_env
    before = map_path.read_bytes()
    doc = numeric_z_plan()
    doc["placements"][0]["type"] = "PROP_UNMINTED"
    plan_path = write_plan(tmp_path, doc)
    report_path = tmp_path / "r.json"
    rc = tedmap.main([
        "populate", str(plan_path), str(map_path),
        "--templates", str(index_path), "--report", str(report_path)])
    assert rc == 1
    assert map_path.read_bytes() == before
    receipt = json.loads(report_path.read_text(encoding="utf-8"))
    assert receipt["error_class"] == "no-template"
    assert receipt["promoted"] is False
    assert receipt["placements"] == []


def test_cli_gate_failure_leaves_target_map_byte_identical(
        cli_env, tmp_path, monkeypatch):
    index_path, map_path = cli_env
    before = map_path.read_bytes()

    def fail_gate(staged_bytes, placed, prior_count, **kwargs):
        raise ted_populate.PopulateRefusal("registry-gate", "injected failure")

    monkeypatch.setattr(ted_populate, "registry_gate", fail_gate)
    plan_path = write_plan(tmp_path, numeric_z_plan())
    report_path = tmp_path / "r.json"
    rc = tedmap.main([
        "populate", str(plan_path), str(map_path),
        "--templates", str(index_path), "--report", str(report_path)])
    assert rc == 1
    assert map_path.read_bytes() == before
    receipt = json.loads(report_path.read_text(encoding="utf-8"))
    assert receipt["error_class"] == "registry-gate"
    assert receipt["gates"]["registry"] == "fail"
    assert receipt["promoted"] is False
    assert receipt["table_created"] is False
    assert len(receipt["placements"]) == 5


def test_cli_report_path_aliasing_refuses(cli_env, capsys):
    index_path, map_path = cli_env
    alias = str(map_path.parent / "." / map_path.name)
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--report", alias])
    assert rc == 2
    assert "invalid-report-path" in capsys.readouterr().err


def test_cli_kind_assertion_mismatch_exits_2(cli_env, capsys):
    index_path, map_path = cli_env
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--kind", "space"])
    assert rc == 2
    assert "kind-mismatch" in capsys.readouterr().err


def test_cli_create_two_z_sources_exits_2(cli_env, capsys):
    index_path, map_path = cli_env
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2,3", "--z", "5", "--templates", str(index_path)])
    assert rc == 2
    assert "invalid-z-source" in capsys.readouterr().err


def test_cli_create_terrain_z_places_on_the_sampled_height(cli_env, tmp_path):
    index_path, map_path = cli_env
    map_path.write_bytes(land_map(
        BASE_RECORD, grid=height_grid(2, 2, [0, 512, 1024, 2048])))
    report = tmp_path / "receipt.json"
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "10,10", "--z", "terrain", "--templates", str(index_path),
        "--report", str(report)])
    assert rc == 0
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["placements"][0]["position"] == [10.0, 10.0, pytest.approx(43.75)]
    assert receipt["placements"][0]["team_entry"] is False
    roster = {o.objectid: o for o in objects_roster(parse(map_path.read_bytes()))}
    assert roster[2].position[2] == pytest.approx(43.75)


def test_cli_create_terrain_z_refuses_exit_1_when_e1_is_off(cli_env, capsys, monkeypatch):
    monkeypatch.setattr(ted_terrain, "E1_OBJECT_FRAME_VERIFIED", False)
    index_path, map_path = cli_env
    before = map_path.read_bytes()
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "terrain", "--templates", str(index_path)])
    assert rc == 1
    assert "heightfield-unverified" in capsys.readouterr().err
    assert map_path.read_bytes() == before


def test_cli_create_team_class_writes_entry_and_receipt(cli_env, tmp_path):
    from ted_fixtures import team_entry
    index_path, map_path = cli_env
    ted_templates.write_index(
        index_path, editor_build=BUILD, session_id="test",
        kind="land",
        records={"PROP_X": normalized_template("PROP_X").record_bytes,
                 "MARKER_M": team_template("MARKER_M").record_bytes},
        team_entries={"MARKER_M"})
    map_path.write_bytes(land_map(
        BASE_RECORD, team_entries=(team_entry(1, key=111, vec=(0.1, 0.2)),)))
    report = tmp_path / "receipt.json"
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "marker_m",
        "--at", "40,20", "--z", "0", "--templates", str(index_path),
        "--report", str(report)])
    assert rc == 0
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["placements"][0]["team_entry"] is True
    assert _team_entries(map_path.read_bytes())[-1] == \
        (2, eaw_crc32("MARKER_M"), 0.5, 0.25)


def test_cli_backup_preserves_original_bytes(cli_env):
    index_path, map_path = cli_env
    before = map_path.read_bytes()
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--backup"])
    assert rc == 0
    backups = list(map_path.parent.glob("*.bak"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == before
    assert map_path.read_bytes() != before


def test_cli_editor_verify_unavailable_exits_4_before_input_read(
        cli_env, tmp_path, monkeypatch):
    index_path, _ = cli_env
    monkeypatch.setattr(tedmap, "_editor_available", lambda: False)
    missing_map = tmp_path / "missing.ted"  # never read: exit 4 fires first
    rc = tedmap.main([
        "object", "create", str(missing_map), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--editor-verify"])
    assert rc == 4


def test_cli_editor_verify_pass_promotes(cli_env, monkeypatch):
    index_path, map_path = cli_env
    monkeypatch.setattr(tedmap, "_editor_available", lambda: True)
    monkeypatch.setattr(
        tedmap, "_editor_resave", lambda path: Path(path).read_bytes())
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--editor-verify"])
    assert rc == 0
    from eaw_formats import ted_objects
    assert len(ted_objects.objects_roster(parse(map_path.read_bytes()))) == 2


def test_cli_editor_verify_failure_discards_staged_bytes(
        cli_env, tmp_path, monkeypatch):
    index_path, map_path = cli_env
    before = map_path.read_bytes()
    monkeypatch.setattr(tedmap, "_editor_available", lambda: True)

    def drop_record_resave(path):
        ted = parse(Path(path).read_bytes())
        ted.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children.pop()
        return ted.to_bytes(use_cache=False)

    monkeypatch.setattr(tedmap, "_editor_resave", drop_record_resave)
    report_path = tmp_path / "r.json"
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--editor-verify", "--report", str(report_path)])
    assert rc == 1
    assert map_path.read_bytes() == before
    receipt = json.loads(report_path.read_text(encoding="utf-8"))
    assert receipt["error_class"] == "editor-gate"
    assert receipt["gates"]["editor"] == "fail"


def test_cli_report_write_failure_after_promotion_no_rollback(
        cli_env, tmp_path, capsys):
    index_path, map_path = cli_env
    before = map_path.read_bytes()
    bad_report = tmp_path / "no_such_dir" / "r.json"
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--report", str(bad_report)])
    assert rc == 2
    assert "cannot write report" in capsys.readouterr().err
    # The promotion is NOT rolled back (matching the kernel CLI apply).
    assert map_path.read_bytes() != before


def test_cli_report_hard_link_alias_refuses(cli_env, tmp_path, capsys):
    index_path, map_path = cli_env
    link_path = tmp_path / "report-link.json"
    try:
        os.link(map_path, link_path)
    except OSError:
        pytest.skip("hard links unavailable on this filesystem")
    before = map_path.read_bytes()
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "0", "--templates", str(index_path),
        "--report", str(link_path)])
    assert rc == 2
    assert "invalid-report-path" in capsys.readouterr().err
    assert map_path.read_bytes() == before


def test_seed_explicit_null_refuses_invalid_seed():
    doc = plan_with(_set_key((), "seed", None))
    with pytest.raises(ted_populate.PlanError) as excinfo:
        ted_populate.validate_plan(doc)
    assert excinfo.value.error_class == "invalid-seed"
    no_scatters = plan_with(_set_key((), "scatters", []))
    no_scatters["seed"] = None
    with pytest.raises(ted_populate.PlanError) as excinfo:
        ted_populate.validate_plan(no_scatters)
    assert excinfo.value.error_class == "invalid-seed"


def test_huge_integers_refuse_invalid_number_instead_of_crashing():
    huge = 10 ** 400
    cases = [
        _set_key((), "seed", huge),
        _set_key(("placements", 0), "at", [huge, 2.0]),
        _set_key(("scatters", 0), "types", {"PROP_A": huge}),
        _set_key(("scatters", 0), "count", huge),
    ]
    for mutate in cases:
        with pytest.raises(ted_populate.PlanError) as excinfo:
            ted_populate.validate_plan(plan_with(mutate))
        assert excinfo.value.error_class == "invalid-number"


def test_all_weight_checks_precede_duplicate_type():
    doc = plan_with(_set_key(
        ("scatters", 0), "types", {"A": 1, "a": 1, "B": 0}))
    with pytest.raises(ted_populate.PlanError) as excinfo:
        ted_populate.validate_plan(doc)
    assert excinfo.value.error_class == "invalid-weight"


def test_cli_invalid_utf8_plan_exits_2(cli_env, tmp_path, capsys):
    index_path, map_path = cli_env
    plan_path = tmp_path / "bad.json"
    plan_path.write_bytes(b"\xff\xfe\xfa garbage")
    rc = tedmap.main([
        "populate", str(plan_path), str(map_path),
        "--templates", str(index_path)])
    assert rc == 2
    assert "invalid-plan-shape" in capsys.readouterr().err


def test_preflight_duplicate_transform_paths_refuse_structure_ambiguous():
    minis_ = (mini(0x00, struct.pack("<I", 1))
              + mini(0x01, struct.pack("<I", 2))
              + mini(0x04, b"\x00" * 12) + mini(0x05, b"\x00" * 12))
    inner = chunk(0x4B0, minis_)
    c459 = chunk(0x459, inner + inner, container_bit=True)
    c454 = chunk(0x454, mini(0x00, b"\x00" * 8) + mini(0x01, b"\x00" * 8))
    record = chunk(0x44C, c454 + c459, container_bit=True)
    _refuses(land_map(record), "structure-ambiguous")


def test_preflight_undecodable_object_list_refuses_structure_ambiguous():
    from ted_fixtures import height_grid
    obj_list = chunk(0x01, b"\x01\x02\x03", container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    data = kind_header() + chunk(
        0x01, height_grid(4, 4) + objects, container_bit=True)
    _refuses(data, "structure-ambiguous")


def _space_ted(data, monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    ted = parse(data)
    pre = ted_populate.preflight(ted)
    return ted, pre.list_root


def _extent(data, monkeypatch):
    ted, list_root = _space_ted(data, monkeypatch)
    return ted_populate.space_extent(ted, list_root)


def _extent_refuses(data, monkeypatch, message):
    ted, list_root = _space_ted(data, monkeypatch)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.space_extent(ted, list_root)
    assert excinfo.value.error_class == "structure-ambiguous"
    assert message in str(excinfo.value)


def test_space_extent_header_route_with_matching_cross_check(monkeypatch):
    assert _extent(space_map(BASE_RECORD), monkeypatch) == (10000.0, 10000.0)
    assert _extent(space_map(BASE_RECORD, dims=(8000.0, 6000.0)),
                   monkeypatch) == (8000.0, 6000.0)
    # No c:103 candidate: header route, no cross-check.
    assert _extent(space_map(BASE_RECORD, bounds=b""), monkeypatch) == (
        10000.0, 10000.0)


def test_space_extent_fallback_route_from_outer_pair(monkeypatch):
    data = space_map(BASE_RECORD, dims=None,
                     bounds=space_bounds(outer=(4000.0, 3000.0)))
    assert _extent(data, monkeypatch) == (8000.0, 6000.0)


def test_space_extent_ignores_the_z_component(monkeypatch):
    nan = float("nan")
    data = space_map(BASE_RECORD, dims=None,
                     bounds=space_bounds(outer=(4000.0, 3000.0), z=nan))
    assert _extent(data, monkeypatch) == (8000.0, 6000.0)
    data = space_map(BASE_RECORD, bounds=space_bounds(z=float("inf")))
    assert _extent(data, monkeypatch) == (10000.0, 10000.0)


@pytest.mark.parametrize("dims", [
    (10000.0, None), (None, 10000.0), (0.0, 10000.0), (-1.0, 10000.0),
    (float("nan"), 10000.0), (float("inf"), 10000.0)])
def test_space_extent_partial_or_invalid_header_never_falls_back(
        dims, monkeypatch):
    data = space_map(BASE_RECORD, dims=dims, bounds=space_bounds())
    _extent_refuses(data, monkeypatch, "malformed world dims")


def test_space_extent_duplicate_or_short_header_dim_is_malformed(monkeypatch):
    header = chunk(0x00, mini(0x01, struct.pack("<I", 2))
                   + mini(0x10, struct.pack("<f", 10000.0))
                   + mini(0x10, struct.pack("<f", 10000.0))
                   + mini(0x11, struct.pack("<f", 10000.0)))
    data = space_map(BASE_RECORD)
    data = header + data[len(space_header()):]
    _extent_refuses(data, monkeypatch, "malformed world dims")
    header = chunk(0x00, mini(0x01, struct.pack("<I", 2))
                   + mini(0x10, b"\x00\x00") + mini(0x11, struct.pack("<f", 1.0)))
    data = header + space_map(BASE_RECORD)[len(space_header()):]
    _extent_refuses(data, monkeypatch, "malformed world dims")


@pytest.mark.parametrize("label,bounds", [
    ("asymmetric-x", chunk(0x103, mini(0x04, struct.pack("<fff", -4999.0, -5000.0, 0.0))
                           + mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("wrong-sign", chunk(0x103, mini(0x04, struct.pack("<fff", 5000.0, -5000.0, 0.0))
                         + mini(0x05, struct.pack("<fff", -5000.0, 5000.0, 0.0)))),
    ("zero-corner", chunk(0x103, mini(0x04, struct.pack("<fff", 0.0, -5000.0, 0.0))
                          + mini(0x05, struct.pack("<fff", 0.0, 5000.0, 0.0)))),
    ("magnitude-off", space_bounds(outer=(5000.0, 4999.0))),
    # Each of the four exact equations broken independently.
    ("low-x-off", chunk(0x103, mini(0x04, struct.pack("<fff", -5001.0, -5000.0, 0.0))
                        + mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("low-y-off", chunk(0x103, mini(0x04, struct.pack("<fff", -5000.0, -4999.0, 0.0))
                        + mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("high-x-off", chunk(0x103, mini(0x04, struct.pack("<fff", -5000.0, -5000.0, 0.0))
                         + mini(0x05, struct.pack("<fff", 4999.0, 5000.0, 0.0)))),
    ("high-y-off", chunk(0x103, mini(0x04, struct.pack("<fff", -5000.0, -5000.0, 0.0))
                         + mini(0x05, struct.pack("<fff", 5000.0, 5001.0, 0.0)))),
    ("non-finite-low-y", chunk(0x103, mini(0x04, struct.pack("<fff", -5000.0, float("inf"), 0.0))
                               + mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("non-finite-high-y", chunk(0x103, mini(0x04, struct.pack("<fff", -5000.0, -5000.0, 0.0))
                                + mini(0x05, struct.pack("<fff", 5000.0, float("nan"), 0.0)))),
    ("lone-corner", chunk(0x103, mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("duplicate-corner", chunk(0x103, mini(0x04, struct.pack("<fff", -5000.0, -5000.0, 0.0))
                               + mini(0x04, struct.pack("<fff", -5000.0, -5000.0, 0.0))
                               + mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("no-outer-minis", chunk(0x103, mini(0x07, b"\x00" * 12) + mini(0x08, b"\x00" * 12))),
    ("wrong-size", chunk(0x103, mini(0x04, b"\x00" * 8)
                         + mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("non-finite-x", chunk(0x103, mini(0x04, struct.pack("<fff", float("nan"), -5000.0, 0.0))
                           + mini(0x05, struct.pack("<fff", 5000.0, 5000.0, 0.0)))),
    ("duplicate-c103", space_bounds() + space_bounds()),
])
def test_space_extent_header_route_cross_check_defects(label, bounds, monkeypatch):
    _extent_refuses(space_map(BASE_RECORD, bounds=bounds), monkeypatch,
                    "inconsistent space bounds")


def test_space_extent_cross_check_requires_exact_binary32_equality(monkeypatch):
    # 10000.0 / 2 = 5000.0 exactly; the next binary32 above 5000 is
    # 5000.00048828125 and must refuse.
    above = struct.unpack("<f", struct.pack("<f", 5000.00048828125))[0]
    bounds = chunk(0x103, mini(0x04, struct.pack("<fff", -5000.0, -5000.0, 0.0))
                   + mini(0x05, struct.pack("<fff", above, 5000.0, 0.0)))
    _extent_refuses(space_map(BASE_RECORD, bounds=bounds), monkeypatch,
                    "inconsistent space bounds")


def test_space_extent_fallback_route_defects(monkeypatch):
    _extent_refuses(space_map(BASE_RECORD, dims=None, bounds=b""), monkeypatch,
                    "space extent unobservable")
    two = space_bounds(outer=(4000.0, 3000.0)) + space_bounds(outer=(4000.0, 3000.0))
    _extent_refuses(space_map(BASE_RECORD, dims=None, bounds=two), monkeypatch,
                    "inconsistent space bounds")
    asym = chunk(0x103, mini(0x04, struct.pack("<fff", -4000.0, -3000.0, 0.0))
                 + mini(0x05, struct.pack("<fff", 4000.0, 3001.0, 0.0)))
    _extent_refuses(space_map(BASE_RECORD, dims=None, bounds=asym), monkeypatch,
                    "inconsistent space bounds")
    f32_max = ted_populate.F32_MAX
    huge = chunk(0x103, mini(0x04, struct.pack("<fff", -f32_max, -f32_max, 0.0))
                 + mini(0x05, struct.pack("<fff", f32_max, f32_max, 0.0)))
    _extent_refuses(space_map(BASE_RECORD, dims=None, bounds=huge), monkeypatch,
                    "inconsistent space bounds")


@pytest.mark.parametrize("label,bounds", [
    ("lone-max", chunk(0x103, mini(0x05, struct.pack("<fff", 4000.0, 3000.0, 0.0)))),
    ("lone-min", chunk(0x103, mini(0x04, struct.pack("<fff", -4000.0, -3000.0, 0.0)))),
    ("short-min", chunk(0x103, mini(0x04, b"\x00" * 8)
                        + mini(0x05, struct.pack("<fff", 4000.0, 3000.0, 0.0)))),
    ("playable-only", chunk(0x103, mini(0x07, b"\x00" * 12) + mini(0x08, b"\x00" * 12))),
])
def test_space_extent_fallback_partial_corners_refuse(label, bounds, monkeypatch):
    _extent_refuses(space_map(BASE_RECORD, dims=None, bounds=bounds), monkeypatch,
                    "inconsistent space bounds")


def test_space_extent_consults_only_c103_under_the_list_root(monkeypatch):
    other = chunk(0x01, space_bounds(outer=(1.0, 1.0)), container_bit=True)
    data = space_map(BASE_RECORD, dims=None,
                     bounds=space_bounds(outer=(4000.0, 3000.0))) + other
    assert _extent(data, monkeypatch) == (8000.0, 6000.0)


def test_frame_normalize_land_is_origin_zero_on_float64_inputs():
    frame = ted_populate.Frame("land", (80.0, 80.0))
    assert frame.normalize(40.0, 20.0) == (0.5, 0.25)
    # float64 input, no binary32 rounding on land (phase-1 byte identity)
    x = 5000.0002
    assert frame.normalize(x, 0.0)[0] == x / 80.0


def test_frame_normalize_space_is_centred_on_binary32_inputs():
    frame = ted_populate.Frame("space", (10000.0, 10000.0))
    assert frame.normalize(0.0, 0.0) == (0.5, 0.5)
    assert frame.normalize(2500.0, -5000.0) == (0.75, 0.0)
    assert frame.normalize(5000.0, 5000.0) == (1.0, 1.0)
    # -5000.0000001 rounds to -5000.0 in binary32 and normalizes to exactly 0
    assert frame.normalize(-5000.0000001, 0.0)[0] == 0.0
    # f32 is idempotent: pre-rounded inputs give the same value
    f32 = ted_populate._f32
    assert frame.normalize(f32(123.456), f32(-7.5)) == frame.normalize(123.456, -7.5)


def test_frame_for_kind_contract(monkeypatch):
    land = parse(land_map(BASE_RECORD))
    frame = ted_populate.frame_for_kind("land", land)
    assert frame == ted_populate.Frame("land", (80.0, 80.0))
    with pytest.raises(ValueError):
        ted_populate.frame_for_kind("land", land, extent=(1.0, 1.0))
    space, list_root = _space_ted(space_map(BASE_RECORD), monkeypatch)
    extent = ted_populate.space_extent(space, list_root)
    assert ted_populate.frame_for_kind("space", space, extent=extent) == \
        ted_populate.Frame("space", (10000.0, 10000.0))
    with pytest.raises(ValueError):
        ted_populate.frame_for_kind("space", space)
    with pytest.raises(ValueError):
        ted_populate.frame_for_kind("orbital", space)


def test_team_entry_payloads_take_a_frame():
    frame = ted_populate.Frame("space", (10000.0, 10000.0))
    payloads = ted_populate._team_entry_payloads(
        7, 111, (2500.0, -5000.0, -100.0), frame)
    assert payloads[0x0C] == struct.pack("<I", 7)
    assert payloads[0x0D] == struct.pack("<I", 111)
    assert struct.unpack("<f", payloads[0x0E])[0] == 0.75
    assert struct.unpack("<f", payloads[0x0F])[0] == 0.0
    land = ted_populate.Frame("land", (80.0, 80.0))
    assert ted_populate._team_entry_payloads(1, 2, (40.0, 20.0, 0.0), land)[0x0E] \
        == struct.pack("<f", 0.5)


def space_template(name, team_entry=False):
    record = modern_object_record(
        0, eaw_crc32(name), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return ted_templates.Template(
        type_name=name, kind="space", record_bytes=record,
        team_entry=team_entry)


SPACE_INDEX = ted_templates.TemplateIndex(
    editor_build=BUILD,
    templates={"ASTEROID_A": space_template("ASTEROID_A"),
               "MARKER_S": space_template("MARKER_S", team_entry=True)})
# The space fixture's resident record is LEGACY; the
# generation gate accepts it because E2_TRANSPLANT_VERIFIED is True.
SPACE_RECORD = object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


@pytest.fixture
def s1_on(monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)


@pytest.fixture
def s2_on(monkeypatch):
    monkeypatch.setattr(ted_populate, "S2_TABLE_CREATION_VERIFIED", True)


def _synth_refuses(data, jobs, index, error_class, **kwargs):
    with pytest.raises((ted_populate.PopulateRefusal, ted_populate.PlanError,
                        ted_templates.NoTemplate)) as excinfo:
        ted_populate.synthesize(data, jobs, index, evidence=EVIDENCE, **kwargs)
    assert excinfo.value.error_class == error_class
    return excinfo.value


@pytest.fixture
def space_cli_env(monkeypatch, tmp_path):
    monkeypatch.setattr(ted_templates, "E2_PROVEN_EDITOR_BUILD", BUILD)
    monkeypatch.setattr(ted_populate, "E3_PLACEMENT_EVIDENCE", EVIDENCE)
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    index_path = tmp_path / "space-index.json"
    ted_templates.write_index(
        index_path, editor_build=BUILD, session_id="test", kind="space",
        records={"ASTEROID_A": space_template("ASTEROID_A").record_bytes,
                 "MARKER_S": space_template("MARKER_S", True).record_bytes},
        team_entries={"MARKER_S"})
    map_path = tmp_path / "space.ted"
    map_path.write_bytes(space_map(SPACE_RECORD, root_c3=raw_root_c3()))
    return index_path, map_path


def space_plan(placements, scatters=()):
    return {"schema": ted_populate.PLAN_SCHEMA_ID, "seed": 7,
            "placements": list(placements), "scatters": list(scatters)}


def _receipt(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_cli_populate_space_happy_path(space_cli_env, tmp_path):
    index_path, map_path = space_cli_env
    plan_path = write_plan(tmp_path, space_plan(
        [{"type": "asteroid_a", "at": [100, -200, -100]}],
        [{"types": {"ASTEROID_A": 1}, "region": {"rect": [-1000, -1000, 1000, 1000]},
          "count": 4, "z": -100, "yaw": 0, "min_spacing": 50}]))
    report = tmp_path / "r.json"
    rc = tedmap.main(["populate", str(plan_path), str(map_path),
                      "--templates", str(index_path), "--report", str(report),
                      "--kind", "space"])
    assert rc == 0
    receipt = _receipt(report)
    assert receipt["promoted"] is True
    assert receipt["table_created"] is False
    assert len(receipt["placements"]) == 5
    assert receipt["gates"] == {"kernel": "pass", "registry": "pass",
                                "editor": "skipped"}
    staged = parse(map_path.read_bytes())
    assert [r.type_id for r in staged.roots] == [0x00, 0x01]
    assert len(objects_roster(staged)) == 6


def test_cli_space_refuses_before_s1_and_the_index_gate_is_independent(
        space_cli_env, tmp_path, monkeypatch, capsys):
    index_path, map_path = space_cli_env
    before = map_path.read_bytes()
    plan_path = write_plan(tmp_path, space_plan([]))
    report = tmp_path / "r.json"
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", False)
    # Index load precedes the map read: the space index refuses exit 2.
    rc = tedmap.main(["populate", str(plan_path), str(map_path),
                      "--templates", str(index_path), "--report", str(report)])
    assert rc == 2
    assert "invalid-template-index" in capsys.readouterr().err
    assert not report.exists()
    # A land index with the space map reaches preflight: unsupported-kind,
    # exit 1, even for an empty plan.
    land_index = tmp_path / "land.json"
    ted_templates.write_index(
        land_index, editor_build=BUILD, session_id="test", kind="land",
        records={"PROP_X": normalized_template("PROP_X").record_bytes},
        team_entries=set())
    rc = tedmap.main(["populate", str(plan_path), str(map_path),
                      "--templates", str(land_index), "--report", str(report)])
    assert rc == 1
    assert _receipt(report)["error_class"] == "unsupported-kind"
    rc = tedmap.main(["populate", str(plan_path), str(map_path),
                      "--templates", str(land_index), "--kind", "land"])
    assert rc == 2
    assert map_path.read_bytes() == before


@pytest.mark.parametrize("placement,error_class", [
    ({"type": "ASTEROID_A", "at": [100, 100], "z": "terrain"}, "terrain-unavailable"),
    ({"type": "ASTEROID_A", "at": [5001, 0, 0]}, "position-outside-bounds"),
])
def test_cli_new_exit1_classes_write_receipts_and_preserve_the_map(
        space_cli_env, tmp_path, placement, error_class):
    index_path, map_path = space_cli_env
    before = map_path.read_bytes()
    plan_path = write_plan(tmp_path, space_plan([placement]))
    report = tmp_path / "r.json"
    rc = tedmap.main(["populate", str(plan_path), str(map_path),
                      "--templates", str(index_path), "--report", str(report)])
    assert rc == 1
    assert map_path.read_bytes() == before
    receipt = _receipt(report)
    assert receipt["error_class"] == error_class
    assert receipt["placements"] == []
    assert receipt["table_created"] is False


def test_cli_template_kind_mismatch_exit1(cli_env, tmp_path, monkeypatch):
    # A land map with a space index (S1 on): the loader accepts the index,
    # the job refuses template-kind-mismatch.
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    _, map_path = cli_env
    index_path = tmp_path / "space-index.json"
    ted_templates.write_index(
        index_path, editor_build=BUILD, session_id="test", kind="space",
        records={"ASTEROID_A": space_template("ASTEROID_A").record_bytes},
        team_entries=set())
    report = tmp_path / "r.json"
    before = map_path.read_bytes()
    rc = tedmap.main(["object", "create", str(map_path), "--type", "ASTEROID_A",
                      "--at", "1,2", "--z", "0", "--templates", str(index_path),
                      "--report", str(report)])
    assert rc == 1
    assert _receipt(report)["error_class"] == "template-kind-mismatch"
    assert _receipt(report)["placements"] == []
    assert map_path.read_bytes() == before


@pytest.mark.parametrize("argv", [
    ["populate", "plan.json", "map.ted", "--templates", "i.json", "--kind", "orbital"],
    ["object", "create", "map.ted", "--type", "X", "--at", "1,2",
     "--templates", "i.json", "--kind", "orbital"],
])
def test_cli_kind_accepts_only_land_or_space(argv):
    # argparse choices reject before any file is read: exit 2, no report.
    with pytest.raises(SystemExit) as excinfo:
        tedmap.main(argv)
    assert excinfo.value.code == 2


def test_cli_table_created_matrix(space_cli_env, tmp_path, monkeypatch):
    index_path, map_path = space_cli_env
    monkeypatch.setattr(ted_populate, "S2_TABLE_CREATION_VERIFIED", True)
    before = map_path.read_bytes()
    report = tmp_path / "r.json"
    marker = {"type": "MARKER_S", "at": [0, 0, 0]}
    # success with a created root -> true
    rc = tedmap.main(["populate", str(write_plan(tmp_path, space_plan([marker]))),
                      str(map_path), "--templates", str(index_path),
                      "--report", str(report)])
    assert rc == 0
    assert _receipt(report)["table_created"] is True
    assert _receipt(report)["placements"][0]["team_entry"] is True
    assert [r.type_id for r in parse(map_path.read_bytes()).roots] == [0x00, 0x02, 0x01]
    map_path.write_bytes(before)
    # job 1 creates, job 2 refuses before serialization -> false, map untouched
    outside = {"type": "ASTEROID_A", "at": [9000, 0, 0]}
    rc = tedmap.main(["populate", str(write_plan(tmp_path, space_plan([marker, outside]))),
                      str(map_path), "--templates", str(index_path),
                      "--report", str(report)])
    assert rc == 1
    receipt = _receipt(report)
    assert receipt["error_class"] == "position-outside-bounds"
    assert receipt["table_created"] is False
    assert receipt["placements"] == []
    assert map_path.read_bytes() == before
    # registry failure after serialization with a created root -> true
    def fail_gate(staged_bytes, placed, prior_count, **kwargs):
        raise ted_populate.PopulateRefusal("registry-gate", "injected failure")
    monkeypatch.setattr(ted_populate, "registry_gate", fail_gate)
    rc = tedmap.main(["populate", str(write_plan(tmp_path, space_plan([marker]))),
                      str(map_path), "--templates", str(index_path),
                      "--report", str(report)])
    assert rc == 1
    receipt = _receipt(report)
    assert receipt["table_created"] is True
    assert receipt["gates"]["registry"] == "fail"
    assert len(receipt["placements"]) == 1
    assert map_path.read_bytes() == before
    # kernel failure after serialization with a created root -> true
    def fail_kernel(original_bytes, staged_bytes):
        raise ted_populate.PopulateRefusal("kernel-gate", "injected failure")
    monkeypatch.setattr(ted_populate, "kernel_gate", fail_kernel)
    rc = tedmap.main(["populate", str(write_plan(tmp_path, space_plan([marker]))),
                      str(map_path), "--templates", str(index_path),
                      "--report", str(report)])
    assert rc == 1
    receipt = _receipt(report)
    assert receipt["table_created"] is True
    assert receipt["gates"] == {"kernel": "fail", "registry": "not-run",
                                "editor": "skipped"}
    assert len(receipt["placements"]) == 1
    assert map_path.read_bytes() == before


def test_cli_scatter_budget_exhaustion_precedes_every_synthesis_refusal(
        space_cli_env, tmp_path):
    index_path, map_path = space_cli_env
    # A kind-7 header would refuse unsupported-kind in preflight; the
    # scatter budget trips inside resolve_plan first (min_spacing larger
    # than the region diagonal, as the phase-1 unit test).
    map_path.write_bytes(space_map(SPACE_RECORD, kind=7))
    before = map_path.read_bytes()
    plan_path = write_plan(tmp_path, space_plan([], [
        {"types": {"ASTEROID_A": 1}, "region": {"rect": [0, 0, 10, 10]},
         "count": 2, "z": 0, "yaw": 0, "min_spacing": 1000}]))
    report = tmp_path / "r.json"
    rc = tedmap.main(["populate", str(plan_path), str(map_path),
                      "--templates", str(index_path), "--report", str(report)])
    assert rc == 1
    receipt = _receipt(report)
    assert receipt["error_class"] == "scatter-budget-exhausted"
    assert receipt["placements"] == []
    assert receipt["table_created"] is False
    assert map_path.read_bytes() == before


def test_cli_editor_gate_failure_reports_table_created(
        space_cli_env, tmp_path, monkeypatch):
    index_path, map_path = space_cli_env
    monkeypatch.setattr(ted_populate, "S2_TABLE_CREATION_VERIFIED", True)
    monkeypatch.setattr(tedmap, "_editor_available", lambda: True)
    monkeypatch.setattr(tedmap, "_editor_resave",
                        lambda path: space_map(SPACE_RECORD, root_c3=raw_root_c3()))
    before = map_path.read_bytes()
    report = tmp_path / "r.json"
    rc = tedmap.main(["populate",
                      str(write_plan(tmp_path, space_plan([{"type": "MARKER_S", "at": [0, 0, 0]}]))),
                      str(map_path), "--templates", str(index_path),
                      "--report", str(report), "--editor-verify"])
    assert rc == 1
    receipt = _receipt(report)
    assert receipt["error_class"] == "editor-gate"
    assert receipt["gates"] == {"kernel": "pass", "registry": "pass",
                                "editor": "fail"}
    assert receipt["table_created"] is True
    # editor-gate failures carry the StagedResult placements
    assert len(receipt["placements"]) == 1
    assert map_path.read_bytes() == before


def test_cli_space_editor_verify_pass_promotes(space_cli_env, monkeypatch):
    index_path, map_path = space_cli_env
    monkeypatch.setattr(tedmap, "_editor_available", lambda: True)
    monkeypatch.setattr(tedmap, "_editor_resave", lambda path: Path(path).read_bytes())
    rc = tedmap.main(["object", "create", str(map_path), "--type", "ASTEROID_A",
                      "--at", "10,20", "--z", "-100", "--templates", str(index_path),
                      "--editor-verify"])
    assert rc == 0
    assert len(objects_roster(parse(map_path.read_bytes()))) == 2


def test_cli_top_level_help_no_longer_says_land_map(capsys):
    # The populate subparser's help= string is rendered in the TOP-LEVEL
    # command listing (argparse add_parser help), not under populate --help.
    with pytest.raises(SystemExit):
        tedmap.main(["--help"])
    # argparse wraps the listing at the terminal width ("to a\n   map"):
    # compare on whitespace-normalized text.
    out = " ".join(capsys.readouterr().out.split())
    assert "population plan to a map" in out
    assert "land map" not in out
    assert "land-only" not in out


def test_synthesize_space_prop_places_and_preserves_raw_leaves(s1_on):
    marker = modern_object_record(3, eaw_crc32("TEAM_00_BASE_POSITION_MARKER"),
                                  (12.0, 34.0, 0.0), (0.0, 0.0, 0.0))
    payload = struct.pack("<I2f", 1, 12.0, 34.0)
    original = space_map(SPACE_RECORD, marker, root_c3=raw_root_c3(payload))
    result = ted_populate.synthesize(
        original, [job("ASTEROID_A", x=100.0, y=-200.0, z=-100.0)],
        SPACE_INDEX, evidence=EVIDENCE)
    staged = parse(result.staged_bytes)
    assert [r.type_id for r in staged.roots] == [0x00, 0x03, 0x01]
    assert staged.roots[1].body.payload == payload
    camera = staged.find_all((("c", 0x01), ("c", 0x105)))[0].body.payload
    assert camera == parse(original).find_all((("c", 0x01), ("c", 0x105)))[0].body.payload
    roster = objects_roster(staged)
    assert [o.objectid for o in roster] == [1, 3, 4]
    assert roster[2].position == (100.0, -200.0, -100.0)
    assert result.table_created is False
    assert result.placed[0].team_entry is False


def test_synthesize_template_kind_mismatch_is_per_job_after_lookup(s1_on):
    # A land-minted template on a space target; lookup precedes the kind
    # check, so a missing template still refuses no-template first.
    _synth_refuses(space_map(SPACE_RECORD), [job("PROP_X")], INDEX,
                   "template-kind-mismatch")
    _synth_refuses(space_map(SPACE_RECORD), [job("PROP_MISSING")], INDEX,
                   "no-template")
    # A space-minted template on a land target.
    _synth_refuses(land_map(BASE_RECORD), [job("ASTEROID_A")], SPACE_INDEX,
                   "template-kind-mismatch")


def test_synthesize_space_terrain_z_refuses_terrain_unavailable(s1_on):
    original = space_map(SPACE_RECORD)
    _synth_refuses(original, [job("ASTEROID_A", z="terrain")], SPACE_INDEX,
                   "terrain-unavailable")
    # Multi-job: a valid first job then a terrain job; the map is untouched
    # because refusal discards the in-memory tree (synthesize never writes).
    _synth_refuses(original, [job("ASTEROID_A", z=0.0),
                              job("ASTEROID_A", z="terrain")],
                   SPACE_INDEX, "terrain-unavailable")
    # Lookup precedes z resolution.
    _synth_refuses(original, [job("PROP_MISSING", z="terrain")], SPACE_INDEX,
                   "no-template")
    # invalid-number precedes the bounds check.
    exc = _synth_refuses(original, [job("ASTEROID_A", x=float("inf"))],
                         SPACE_INDEX, "invalid-number")
    assert isinstance(exc, ted_populate.PlanError)


@pytest.mark.parametrize("x,y,accepted", [
    (5000.0, 0.0, True),
    (0.0, 5000.0, True),
    (-5000.0, -5000.0, True),
    (5001.0, 0.0, False),
    (0.0, -5001.0, False),
    # 5000.0000001 rounds to 5000.0 in binary32: accepted
    (5000.0000001, 0.0, True),
    # 5000.001 rounds to 5000.0009765625: refused
    (5000.001, 0.0, False),
    # the smallest binary32 above 5000
    (5000.00048828125, 0.0, False),
])
def test_synthesize_space_bounds_are_inclusive_on_binary32(s1_on, x, y, accepted):
    original = space_map(SPACE_RECORD)
    jobs = [job("ASTEROID_A", x=x, y=y, z=0.0)]
    if accepted:
        result = ted_populate.synthesize(original, jobs, SPACE_INDEX,
                                         evidence=EVIDENCE)
        assert len(result.placed) == 1
    else:
        _synth_refuses(original, jobs, SPACE_INDEX, "position-outside-bounds")


def test_numeric_z_land_prop_never_reads_the_heightfield(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("heightfield read for a numeric-z prop")
    monkeypatch.setattr(ted_terrain, "read_height_grid", forbidden)
    monkeypatch.setattr(ted_terrain, "terrain_z", forbidden)
    # Land positions stay unrestricted: far outside the 4x4 grid.
    result = ted_populate.synthesize(
        land_map(BASE_RECORD), [job("PROP_X", x=1.0e6, y=-1.0e6, z=5.0)],
        INDEX, evidence=EVIDENCE)
    assert result.placed[0].position == (1.0e6, -1.0e6, 5.0)


def test_numeric_z_land_team_job_reads_the_grid_only_for_normalization(
        monkeypatch):
    calls = []
    real_dims = ted_terrain.height_grid_dims

    def counting(ted):
        calls.append(1)
        return real_dims(ted)

    def forbidden(*args, **kwargs):
        raise AssertionError("terrain sampled for a numeric-z job")
    monkeypatch.setattr(ted_terrain, "height_grid_dims", counting)
    # The denominators need the grid's dimensions only (RT5): no samples.
    monkeypatch.setattr(ted_terrain, "read_height_grid", forbidden)
    monkeypatch.setattr(ted_terrain, "terrain_z", forbidden)
    result = ted_populate.synthesize(
        _team_map(BASE_RECORD), [job("MARKER_M", x=40.0, y=20.0, z=5.0)],
        TEAM_INDEX, evidence=EVIDENCE)
    assert calls  # the grid was read for the denominators (synthesis + gate)
    assert _team_entries(result.staged_bytes)[-1] == (
        2, eaw_crc32("MARKER_M"), 0.5, 0.25)


def test_space_team_job_just_below_the_edge_rounds_onto_it(s1_on):
    original = space_map(SPACE_RECORD, team_entries=(team_entry(1, key=111),))
    result = ted_populate.synthesize(
        original, [job("MARKER_S", x=-5000.0000001, y=0.0, z=0.0)],
        SPACE_INDEX, evidence=EVIDENCE)
    roster = objects_roster(parse(result.staged_bytes))
    assert roster[-1].position[0] == -5000.0   # the binary32 value written
    assert _team_entries(result.staged_bytes)[-1] == (
        2, eaw_crc32("MARKER_S"), 0.0, 0.5)


def test_synthesize_space_bounds_apply_to_scatter_draws(s1_on):
    scatter = ted_populate.Scatter(
        types={"ASTEROID_A": 1}, region_kind="rect",
        region=(4000.0, 4000.0, 9000.0, 9000.0), count=3, z=-100.0,
        yaw=0.0, min_spacing=0.0)
    resolved = ted_populate.scatter_points(random.Random(1), scatter)
    assert any(p.x > 5000.0 or p.y > 5000.0 for p in resolved)
    _synth_refuses(space_map(SPACE_RECORD), resolved, SPACE_INDEX,
                   "position-outside-bounds")
    inside = ted_populate.Scatter(
        types={"ASTEROID_A": 1}, region_kind="rect",
        region=(-1000.0, -1000.0, 1000.0, 1000.0), count=3, z=-100.0,
        yaw=0.0, min_spacing=0.0)
    result = ted_populate.synthesize(
        space_map(SPACE_RECORD),
        ted_populate.scatter_points(random.Random(1), inside),
        SPACE_INDEX, evidence=EVIDENCE)
    assert len(result.placed) == 3


def test_synthesize_extent_is_lazy_observably(s1_on):
    unobservable = space_map(SPACE_RECORD, dims=None, bounds=b"")
    result = ted_populate.synthesize(unobservable, [], SPACE_INDEX,
                                     evidence=EVIDENCE)
    assert result.placed == ()
    assert result.staged_bytes == parse(unobservable).to_bytes(use_cache=False)
    exc = _synth_refuses(unobservable, [job("ASTEROID_A", z=0.0)], SPACE_INDEX,
                         "structure-ambiguous")
    assert "space extent unobservable" in str(exc)
    partial = space_map(SPACE_RECORD, dims=(10000.0, None), bounds=b"")
    ted_populate.synthesize(partial, [], SPACE_INDEX, evidence=EVIDENCE)
    exc = _synth_refuses(partial, [job("ASTEROID_A", z=0.0)], SPACE_INDEX,
                         "structure-ambiguous")
    assert "malformed world dims" in str(exc)
    disagreeing = space_map(SPACE_RECORD, bounds=space_bounds(outer=(4999.0, 5000.0)))
    ted_populate.synthesize(disagreeing, [], SPACE_INDEX, evidence=EVIDENCE)
    _synth_refuses(disagreeing, [job("ASTEROID_A", z=0.0)], SPACE_INDEX,
                   "structure-ambiguous")


def test_synthesize_space_team_entry_appends_centred_entry(s1_on, tt_off):
    original = space_map(SPACE_RECORD, team_entries=(team_entry(1, key=111, vec=(0.1, 0.2)),))
    jobs = [job("MARKER_S", x=2500.0, y=-5000.0, z=0.0),
            job("ASTEROID_A", x=0.0, y=0.0, z=-100.0)]
    result = ted_populate.synthesize(original, jobs, SPACE_INDEX, evidence=EVIDENCE)
    assert [p.team_entry for p in result.placed] == [True, False]
    entries = _team_entries(result.staged_bytes)
    assert entries[0][:2] == (1, 111)
    assert entries[1] == (2, eaw_crc32("MARKER_S"), 0.75, 0.0)
    assert result.prior_team_count == 1
    assert result.table_created is False
    ted_populate.editor_survival_check(result.staged_bytes, result.placed)


def test_synthesize_creation_refuses_while_s2_is_off(s1_on, tt_off, monkeypatch):
    monkeypatch.setattr(ted_populate, "S2_TABLE_CREATION_VERIFIED", False)
    exc = _synth_refuses(space_map(SPACE_RECORD), [job("MARKER_S", z=0.0)],
                         SPACE_INDEX, "placement-bookkeeping-unverified")
    assert getattr(exc, "table_created", False) is False
    # Land keeps refusing too (phase-1 class unchanged).
    _synth_refuses(land_map(BASE_RECORD), [job("MARKER_M")], TEAM_INDEX,
                   "placement-bookkeeping-unverified")


@pytest.mark.parametrize("root_c3,expected_roots", [
    (None, [0x00, 0x02, 0x01]),
    (raw_root_c3(b"\x00" * 20), [0x00, 0x02, 0x01]),
])
def test_synthesize_creates_root_c2_before_the_list_root(
        s1_on, s2_on, tt_off, root_c3, expected_roots):
    original = space_map(SPACE_RECORD, root_c3=root_c3)
    result = ted_populate.synthesize(
        original, [job("MARKER_S", x=0.0, y=0.0, z=0.0)], SPACE_INDEX,
        evidence=EVIDENCE)
    staged = parse(result.staged_bytes)
    assert [r.type_id for r in staged.roots] == expected_roots
    created = [r for r in staged.roots if r.type_id == 0x02][0]
    assert created.raw_size_word & 0x80000000
    assert result.table_created is True
    assert result.prior_team_count == 0
    assert _team_entries(result.staged_bytes) == [
        (2, eaw_crc32("MARKER_S"), 0.5, 0.5)]
    ted_populate.editor_survival_check(result.staged_bytes, result.placed)
    roster = {o.objectid: o for o in objects_roster(staged)}
    assert roster[2].has_team_entry is True


def test_synthesize_creates_root_c2_on_land_under_s2(s2_on):
    result = ted_populate.synthesize(
        land_map(BASE_RECORD), [job("MARKER_M", x=40.0, y=20.0, z=0.0)],
        TEAM_INDEX, evidence=EVIDENCE)
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x02, 0x01]
    assert _team_entries(result.staged_bytes) == [(2, eaw_crc32("MARKER_M"), 0.5, 0.25)]
    assert result.table_created is True


def test_synthesize_kuat_style_map_gets_entries_only_for_new_placements(
        s1_on, s2_on, tt_off):
    # Three pre-existing team-owning records, no root c:2: the created
    # table holds exactly the new placement's entry (no backfill). S2
    # observed that the EDITOR backfills such entries when it creates the
    # table itself; whether the synthesizer should is an open
    # owner design item, so the shipped no-backfill behaviour is pinned.
    legacy = [modern_object_record(i, eaw_crc32("MARKER_S"),
                                   (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
              for i in (1, 2, 3)]
    original = space_map(*legacy)
    result = ted_populate.synthesize(
        original, [job("MARKER_S", x=-2500.0, y=2500.0, z=0.0)],
        SPACE_INDEX, evidence=EVIDENCE)
    assert result.prior_team_count == 0
    assert _team_entries(result.staged_bytes) == [
        (4, eaw_crc32("MARKER_S"), 0.25, 0.75)]
    ted_populate.editor_survival_check(result.staged_bytes, result.placed)


def test_synthesize_two_root_c2_refuse_for_team_classes_only(s1_on, tt_off):
    # Two root c:2 tables spliced right after the header (space_map's first
    # root IS space_header(), so the slice offsets line up).
    table = chunk(0x02, team_entry(1, key=111), container_bit=True)
    original = space_map(SPACE_RECORD)
    doubled = (original[:len(space_header())] + table + table
               + original[len(space_header()):])
    _synth_refuses(doubled, [job("MARKER_S", z=0.0)], SPACE_INDEX,
                   "placement-bookkeeping-unverified")
    # A prop-only run never reaches the table check; the registry gate's
    # roster readback still decodes both chunk-bodied root c:2 as phase 1.
    result = ted_populate.synthesize(doubled, [job("ASTEROID_A", z=0.0)],
                                     SPACE_INDEX, evidence=EVIDENCE)
    assert result.table_created is False
    assert result.prior_team_count is None


def test_synthesize_table_created_false_when_a_later_job_refuses(s1_on, s2_on):
    exc = _synth_refuses(
        space_map(SPACE_RECORD),
        [job("MARKER_S", x=0.0, y=0.0, z=0.0),
         job("ASTEROID_A", x=9000.0, y=0.0, z=0.0)],
        SPACE_INDEX, "position-outside-bounds")
    assert getattr(exc, "table_created", False) is False
    assert not hasattr(exc, "placed")


def test_synthesize_table_created_true_on_a_gate_refusal(s1_on, s2_on, monkeypatch):
    def fail_gate(staged_bytes, placed, prior_count, **kwargs):
        raise ted_populate.PopulateRefusal("registry-gate", "injected failure")
    monkeypatch.setattr(ted_populate, "registry_gate", fail_gate)
    exc = _synth_refuses(space_map(SPACE_RECORD), [job("MARKER_S", z=0.0)],
                         SPACE_INDEX, "registry-gate")
    assert exc.table_created is True
    assert len(exc.placed) == 1


def test_registry_and_editor_gates_reject_a_bad_space_header_on_team_runs(s1_on, tt_off):
    original = space_map(SPACE_RECORD, team_entries=(team_entry(1, key=111),))
    result = ted_populate.synthesize(
        original, [job("MARKER_S", z=0.0)], SPACE_INDEX, evidence=EVIDENCE)
    ted = parse(result.staged_bytes)
    kind_mini = [m for m in ted.roots[0].body.minis if m.mini_id == 0x01][0]
    kind_mini.payload = struct.pack("<I", 7)
    broken = ted.to_bytes(use_cache=False)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.registry_gate(broken, result.placed, result.prior_count,
                                   prior_team_count=result.prior_team_count)
    assert excinfo.value.error_class == "structure-ambiguous"
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.editor_survival_check(broken, result.placed)
    assert excinfo.value.error_class == "editor-gate"
    # Prop-only placements never derive the header kind in EITHER gate:
    # both pass on a corrupted (kind 7) header.
    prop = ted_populate.synthesize(
        original, [job("ASTEROID_A", z=0.0)], SPACE_INDEX, evidence=EVIDENCE)
    prop_ted = parse(prop.staged_bytes)
    [m for m in prop_ted.roots[0].body.minis if m.mini_id == 0x01][0].payload = \
        struct.pack("<I", 7)
    broken_prop = prop_ted.to_bytes(use_cache=False)
    ted_populate.registry_gate(broken_prop, prop.placed, prop.prior_count,
                               prior_team_count=prop.prior_team_count)
    ted_populate.editor_survival_check(broken_prop, prop.placed)


# --- team-table regeneration (2026-09-02 design) ---------------------------

T0_CLASS_CRCS = {
    "BASE SHIELD STRUCTURE POSITION": 0x5AA37424,
    "DEFENDING FORCES POSITION": 0x4BABBCFA,
    "GARRISON_BUNKER_CAPTURABLE": 0x35DF71A4,
    "IN BASE SPECIAL STRUCTURE POSITION": 0x5F826E22,
    "OUT BASE SPECIAL STRUCTURE POSITION": 0xAA88FFEB,
    "PIRATE SHIELD STRUCTURE POSITION": 0x29B493BB,
    "POWER GENERATOR STRUCTURE POSITION": 0x16414420,
    "REINFORCEMENT_POINT": 0x8552FDD4,
    "REINFORCEMENT_POINT_EMPIRE": 0xE3AE8510,
    "REINFORCEMENT_POINT_PLUS10_CAP": 0x1E7FF1D0,
    "REINFORCEMENT_POINT_PLUS1_CAP": 0x5F9637D5,
    "REINFORCEMENT_POINT_PLUS2_CAP": 0x18364D05,
    "REINFORCEMENT_POINT_PLUS3_CAP": 0x255664B5,
    "REINFORCEMENT_POINT_PLUS4_CAP": 0x9776B8A5,
    "REINFORCEMENT_POINT_PLUS5_CAP": 0xAA169115,
    "REINFORCEMENT_POINT_REBEL": 0x9C8814E7,
    "SKIRMISH_BUILD_PAD": 0x09964BDA,
    "SKIRMISH_BUILD_PAD_DEFENSE": 0x8756366A,
    "TEAM_00_BASE SHIELD": 0xB332A3AE,
    "TEAM_00_BASE_SHIELD_SMALL": 0x1C068835,
    "TEAM_01_BASE SHIELD": 0x6EA47A2B,
    "TEAM_01_BASE_SHIELD_SMALL": 0xCBE4086D,
    "TEAM_02_BASE SHIELD": 0xD36E16E5,
    "TURBOLASER STRUCTURE POSITION": 0xB7DF79FC,
}


def test_team_table_flag_ships_true_and_the_census_is_pinned():
    assert ted_populate.TEAM_TABLE_REGENERATION_VERIFIED is True
    assert ted_populate.S2_TABLE_CREATION_VERIFIED is True
    assert ted_populate.TEAM_ASSIGNABLE_CLASSES == tuple(T0_CLASS_CRCS)
    assert len(ted_populate.TEAM_ASSIGNABLE_CLASSES) == 24
    assert {name: eaw_crc32(name)
            for name in ted_populate.TEAM_ASSIGNABLE_CLASSES} == T0_CLASS_CRCS
    assert ted_populate.TEAM_ASSIGNABLE_CRCS == frozenset(T0_CLASS_CRCS.values())


def _hex_pair(u, v):
    return struct.pack("<f", u).hex(), struct.pack("<f", v).hex()


@pytest.mark.parametrize("kind,extent,x,y,want", [
    # Kuat objectid 27465 (S2 (vii) resave)
    ("space", (10000.0, 10000.0), 959.0134887695312, -1217.3369140625,
     ("fe8c183f", "1facc13e")),
    # the S1 mint entry
    ("space", (10000.0, 10000.0), 307.2604675292969, 489.920654296875,
     ("a9dd073f", "bf8a0c3f")),
    # land session A, A_04_REINFORCEMENT_POINT.ted objectid 4 on 3120 x 3120
    ("land", (3120.0, 3120.0), 639.851318359375, 640.4644165039062,
     ("a300523e", "2634523e")),
])
def test_frame_normalize_editor_reproduces_the_t0_vectors(kind, extent, x, y, want):
    frame = ted_populate.Frame(kind, extent)
    assert _hex_pair(*frame.normalize_editor(x, y)) == want


def test_frame_normalize_editor_rounds_the_input_first_and_normalize_does_not():
    frame = ted_populate.Frame("land", (80.0, 80.0))
    x = 40.000002  # in range, but the binary32 input is rounded first
    assert frame.normalize(x, 0.0)[0] == x / 80        # unchanged phase-1 rule
    assert frame.normalize_editor(x, 0.0)[0] == \
        ted_populate._f32(ted_populate._f32(x) / 80)
    assert frame.normalize(x, 0.0)[0] != frame.normalize_editor(x, 0.0)[0]
    # The returned floats are binary32-representable (packing is exact).
    for value in frame.normalize_editor(x, 20.0002):
        assert ted_populate._f32(value) == value
    space = ted_populate.Frame("space", (10000.0, 10000.0))
    for value in space.normalize_editor(2500.0002, -5000.0002):
        assert ted_populate._f32(value) == value


@pytest.mark.parametrize("kind,low,high", [("land", -1, 81), ("space", -41, 41)])
def test_frame_normalize_editor_clamps_both_axes_after_rounding(kind, low, high):
    frame = ted_populate.Frame(kind, (80.0, 80.0))
    assert _hex_pair(*frame.normalize_editor(low, high)) == _hex_pair(0.0, 1.0)
    assert _hex_pair(*frame.normalize_editor(high, low)) == _hex_pair(1.0, 0.0)


def test_frame_normalize_editor_preserves_negative_zero():
    assert _hex_pair(*ted_populate.Frame("land", (80.0, 80.0)).normalize_editor(-0.0, 0.0)) == (
        "00000080", "00000000")


def test_frame_normalize_editor_refuses_a_subnormal_space_half():
    frame = ted_populate.Frame("space", (2e-38, 2e-38))  # half = 1e-38 < 2**-126
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        frame.normalize_editor(0.0, 0.0)
    assert excinfo.value.error_class == "structure-ambiguous"
    # Land has no half and is unaffected.
    assert ted_populate.Frame("land", (80.0, 80.0)).normalize_editor(40.0, 20.0) == (0.5, 0.25)


PAD = eaw_crc32("SKIRMISH_BUILD_PAD")            # pinned census class
DFP = eaw_crc32("DEFENDING FORCES POSITION")     # the only space owner
PBU = "placement-bookkeeping-unverified"


def pad_record(objectid, x=0.0, y=0.0):
    return modern_object_record(objectid, PAD, (x, y, 0.0), (0.0, 0.0, 0.0))


def _splice_roots(data, header, *raw_roots):
    """Insert raw root chunks right after the header root (the fixture's
    first root is the header, so the slice offsets line up)."""
    return data[:len(header)] + b"".join(raw_roots) + data[len(header):]


def _raw_root_bytes(data):
    """(type_id, complete framed source bytes) of every raw root c:3 / c:13,
    in root order -- header word included, so a changed bit 31 shows."""
    ted = parse(data)
    return [(r.type_id, data[r.src_span.offset:r.src_span.offset + r.src_span.length])
            for r in ted.roots if r.type_id in (0x03, 0x13)]


def test_team_table_shape_returns_none_the_sole_root_or_refuses():
    assert ted_populate._team_table_shape(parse(land_map(BASE_RECORD))) is None
    ted = parse(_team_map(BASE_RECORD))
    assert ted_populate._team_table_shape(ted) is ted.roots[1]
    table = chunk(0x02, team_entry(1, key=111), container_bit=True)
    doubled = _splice_roots(land_map(BASE_RECORD), kind_header(), table, table)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate._team_table_shape(parse(doubled))
    assert excinfo.value.error_class == PBU
    opaque = _splice_roots(land_map(BASE_RECORD), kind_header(),
                           chunk(0x02, b"\x01\x02\x03"))   # does not tile
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate._team_table_shape(parse(opaque))
    assert excinfo.value.error_class == PBU
    odd = chunk(0x0B, mini(0x0C, struct.pack("<I", 1)) + mini(0x0D, struct.pack("<I", 111)))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate._team_table_shape(parse(land_map(BASE_RECORD, team_entries=(odd,))))
    assert excinfo.value.error_class == PBU
    extra = chunk(0x0B, mini(0x0C, struct.pack("<I", 1)) + mini(0x0D, struct.pack("<I", 111))
                  + mini(0x0E, struct.pack("<f", 0.1)) + mini(0x0F, struct.pack("<f", 0.2))
                  + mini(0x10, struct.pack("<I", 0)))
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate._team_table_shape(parse(land_map(BASE_RECORD, team_entries=(extra,))))
    assert excinfo.value.error_class == PBU
    # The phase-2A helper keeps its behaviour after the refactor.
    with pytest.raises(ted_populate.PopulateRefusal):
        ted_populate._team_table(parse(land_map(BASE_RECORD)))
    assert ted_populate._team_table(ted) is ted.roots[1]


def test_owner_crcs_union_rule():
    ted = parse(_team_map(BASE_RECORD))                 # table entry key 111
    table = ted_populate._team_table_shape(ted)
    assert ted_populate._table_crcs(table) == frozenset({111})
    assert ted_populate._table_crcs(None) == frozenset()
    owners = ted_populate.owner_crcs_for(TEAM_INDEX, table)
    assert PAD in owners                                # pinned census
    assert eaw_crc32("MARKER_M") in owners              # index team_entry: true
    assert 111 in owners                                # learned from the table
    assert eaw_crc32("PROP_X") not in owners            # index team_entry: false
    assert ted_populate.owner_crcs_for(INDEX, None) == ted_populate.TEAM_ASSIGNABLE_CRCS


def _records_of(data):
    return parse(data).find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children


def test_team_record_inputs_decode_in_list_order():
    data = land_map(BASE_RECORD, pad_record(7, 40.0, -20.0))
    assert ted_populate._team_record_inputs(_records_of(data)) == [
        (1, 111, 0.0, 0.0), (7, PAD, 40.0, -20.0)]


def _mutate_first_record(data, mini_id, payload):
    ted = parse(data)
    record = ted.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children[0]
    for m in ted_templates.record_minis(record):
        if m.mini_id == mini_id:
            m.payload = payload
    return ted.to_bytes(use_cache=False)


@pytest.mark.parametrize("label,data", [
    ("crc-wrong-size", _mutate_first_record(land_map(BASE_RECORD), 0x01, b"\x00\x00")),
    ("position-wrong-size", _mutate_first_record(land_map(BASE_RECORD), 0x04, b"\x00" * 8)),
    ("position-nan", _mutate_first_record(
        land_map(BASE_RECORD), 0x04, struct.pack("<fff", math.nan, 0.0, 0.0))),
    ("position-inf-y", _mutate_first_record(
        land_map(BASE_RECORD), 0x04, struct.pack("<fff", 0.0, math.inf, 0.0))),
    ("duplicate-objectid", land_map(BASE_RECORD, modern_object_record(
        1, 222, (1.0, 1.0, 0.0), (0.0, 0.0, 0.0)))),
])
def test_team_record_inputs_refusals(label, data):
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate._team_record_inputs(_records_of(data))
    assert excinfo.value.error_class == PBU
    assert "cannot rebuild the team table from record" in str(excinfo.value)


def test_rebuilt_entry_payloads_use_the_editor_rule():
    frame = ted_populate.Frame("land", (80.0, 80.0))
    payloads = ted_populate._rebuilt_entry_payloads(9, PAD, 5000.0002, 20.0, frame)
    assert list(payloads) == [0x0C, 0x0D, 0x0E, 0x0F]
    assert payloads[0x0C] == struct.pack("<I", 9)
    assert payloads[0x0D] == struct.pack("<I", PAD)
    assert payloads[0x0E].hex() == "0000803f"           # round-first, then clamp to 1
    assert payloads[0x0F] == struct.pack("<f", 0.25)


LAND_FRAME = ted_populate.Frame("land", (80.0, 80.0))
SPACE_FRAME = ted_populate.Frame("space", (10000.0, 10000.0))
PINNED = ted_populate.TEAM_ASSIGNABLE_CRCS


def _rebuild(data, frame=LAND_FRAME, owner_crcs=PINNED):
    ted = parse(data)
    rebuilt = ted_populate.rebuild_team_table(ted, frame, owner_crcs)
    return ted, rebuilt


@pytest.mark.parametrize("raw_roots,expected_roots", [
    ((), [0x00, 0x02, 0x01]),
    ((raw_root_c3(b"\x11" * 20),), [0x00, 0x03, 0x02, 0x01]),
    ((chunk(0x13, b"\x07" * 16), raw_root_c3(b"\x11" * 20)), [0x00, 0x13, 0x03, 0x02, 0x01]),
])
def test_rebuild_creates_the_root_before_the_list_root(raw_roots, expected_roots):
    data = _splice_roots(land_map(pad_record(1, 40.0, 20.0)), kind_header(), *raw_roots)
    ted, rebuilt = _rebuild(data)
    assert rebuilt.created is True
    assert rebuilt.root is not None and rebuilt.root.raw_size_word == 0x80000000
    assert [r.type_id for r in ted.roots] == expected_roots
    assert ted.roots[-2] is rebuilt.root
    out = ted.to_bytes(use_cache=False)
    assert _team_entries(out) == [(1, PAD, 0.5, 0.25)]
    # Other roots keep their places and their complete framed bytes.
    assert _raw_root_bytes(out) == _raw_root_bytes(data)
    assert len(_raw_root_bytes(out)) == len(raw_roots)
    assert [e.raw_size_word for e in rebuilt.entries] == [0]
    assert [m.mini_id for m in rebuilt.entries[0].body.minis] == [0x0C, 0x0D, 0x0E, 0x0F]


def test_rebuild_creates_a_space_root_with_the_centred_editor_rule():
    record = modern_object_record(1, DFP, (2500.0, -5000.0, 0.0), (0.0, 0.0, 0.0))
    ted, rebuilt = _rebuild(space_map(record, root_c3=raw_root_c3()), frame=SPACE_FRAME)
    assert [r.type_id for r in ted.roots] == [0x00, 0x03, 0x02, 0x01]
    assert _team_entries(ted.to_bytes(use_cache=False)) == [(1, DFP, 0.75, 0.0)]


def test_rebuild_keeps_and_refreshes_an_existing_root():
    # The existing entry names record 1 (CRC 111, learned from the table)
    # with a stale payload; the rebuild rewrites it in place.
    data = _team_map(BASE_RECORD)
    ted = parse(data)
    root = ted.roots[1]
    rebuilt = ted_populate.rebuild_team_table(ted, LAND_FRAME, PINNED | {111})
    assert rebuilt.created is False and rebuilt.root is root
    assert [r.type_id for r in ted.roots] == [0x00, 0x02, 0x01]
    assert _team_entries(ted.to_bytes(use_cache=False)) == [(1, 111, 0.0, 0.0)]


def test_rebuild_returns_nothing_for_a_map_without_owners_or_root():
    for frame in (None, LAND_FRAME):
        ted, rebuilt = _rebuild(land_map(BASE_RECORD), frame=frame)
        assert rebuilt == (None, False, ())
        assert [r.type_id for r in ted.roots] == [0x00, 0x01]


def test_rebuild_removes_an_existing_root_whose_rebuild_is_empty():
    dangling = land_map(BASE_RECORD, team_entries=(team_entry(99, key=PAD),))
    empty_root = _splice_roots(land_map(BASE_RECORD), kind_header(),
                               chunk(0x02, b"", container_bit=True))
    for data in (dangling, empty_root):
        ted, rebuilt = _rebuild(data, frame=None)
        assert rebuilt == (None, False, ())
        assert [r.type_id for r in ted.roots] == [0, 1]


def test_rebuild_drops_dangling_and_duplicate_entries():
    data = land_map(pad_record(1, 40.0, 20.0), team_entries=(
        team_entry(99, key=PAD), team_entry(1, key=PAD, vec=(0.9, 0.9)),
        team_entry(1, key=PAD)))
    ted, rebuilt = _rebuild(data)
    assert rebuilt.created is False
    assert _team_entries(ted.to_bytes(use_cache=False)) == [(1, PAD, 0.5, 0.25)]


def test_rebuild_refuses_unproven_tables_and_undecodable_records():
    table = chunk(0x02, team_entry(1, key=PAD), container_bit=True)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        _rebuild(_splice_roots(land_map(pad_record(1)), kind_header(), table, table))
    assert excinfo.value.error_class == PBU
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        _rebuild(_mutate_first_record(
            land_map(pad_record(1)), 0x04, struct.pack("<fff", math.nan, 0.0, 0.0)))
    assert excinfo.value.error_class == PBU
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        _rebuild(land_map(pad_record(1), pad_record(1)))
    assert excinfo.value.error_class == PBU


def test_rebuild_without_a_frame_for_an_owner_record_is_a_programming_error():
    with pytest.raises(ValueError):
        _rebuild(land_map(pad_record(1)), frame=None)


def test_rebuild_union_rule_and_list_order():
    records = [pad_record(1, 40.0, 20.0),                                    # pinned
               modern_object_record(2, 111, (80.0, 0.0, 0.0), (0.0, 0.0, 0.0)),  # table-learned
               modern_object_record(3, eaw_crc32("MARKER_M"), (0.0, 80.0, 0.0),
                                    (0.0, 0.0, 0.0)),                        # index
               modern_object_record(4, eaw_crc32("PROP_X"), (8.0, 8.0, 0.0),
                                    (0.0, 0.0, 0.0))]                        # nobody
    data = land_map(*records, team_entries=(team_entry(2, key=111, vec=(0.3, 0.3)),))
    ted = parse(data)
    owners = ted_populate.owner_crcs_for(TEAM_INDEX, ted_populate._team_table_shape(ted))
    rebuilt = ted_populate.rebuild_team_table(ted, LAND_FRAME, owners)
    assert len(rebuilt.entries) == 3
    assert _team_entries(ted.to_bytes(use_cache=False)) == [
        (1, PAD, 0.5, 0.25), (2, 111, 1.0, 0.0), (3, eaw_crc32("MARKER_M"), 0.0, 1.0)]


def test_entry_bytes_and_expected_team_table():
    ted, rebuilt = _rebuild(land_map(pad_record(1, 40.0, 20.0), pad_record(5, 80.0, 80.0)))
    expected = ted_populate.expected_team_table(rebuilt)
    assert expected == {1: team_entry(1, key=PAD, vec=(0.5, 0.25)),
                        5: team_entry(5, key=PAD, vec=(1.0, 1.0))}
    assert ted_populate._entry_bytes(rebuilt.entries[0]) == expected[1]
    # A parsed entry re-encodes to the same bytes (framing word + minis).
    reparsed = parse(ted.to_bytes(use_cache=False))
    root = [r for r in reparsed.roots if r.type_id == 0x02][0]
    assert ted_populate._entry_bytes(root.body.children[1]) == expected[5]
    assert ted_populate.expected_team_table(ted_populate.RebuiltTable(None, False, ())) == {}


# Land byte-compatibility baseline (regeneration design section 7): pinned
# from the phase-2A implementation BEFORE the rebuild landed in synthesize.
BASELINE_MAP = land_map(BASE_RECORD,
                        team_entries=(team_entry(1, key=111, vec=(0.0, 0.0)),))
BASELINE_JOBS = [job("MARKER_M", x=5000.0002, y=2500.0002, z=0.0),
                 job("PROP_X", x=1.0, y=1.0, z=0.0)]
LAND_BASELINE_SHA256 = "81cbb3ef07301dbdf00557f8c81aeb3c3a10ed6567158deb48b608914626733c"


def test_land_byte_compatibility_baseline_flag_off(tt_off):
    assert ted_populate.TEAM_TABLE_REGENERATION_VERIFIED is False
    result = ted_populate.synthesize(BASELINE_MAP, BASELINE_JOBS, TEAM_INDEX,
                                     evidence=EVIDENCE)
    assert hashlib.sha256(result.staged_bytes).hexdigest() == LAND_BASELINE_SHA256
    entries = _team_entries(result.staged_bytes)
    assert [e[:2] for e in entries] == [(1, 111), (2, eaw_crc32("MARKER_M"))]
    assert entries[1][2:] == (pytest.approx(5000.0002 / 80), pytest.approx(2500.0002 / 80))
    assert result.prior_team_count == 1
    assert result.table_created is False


def _staged_rebuilt(records, owner_crcs=PINNED, frame=LAND_FRAME, kind="land"):
    data = land_map(*records) if kind == "land" else space_map(*records)
    ted = parse(data)
    ted_populate.rebuild_team_table(ted, frame, owner_crcs)
    return ted


def _gate_refuses(ted, owner_crcs=PINNED, placed=(), prior_count=None, phrase=None):
    if prior_count is None:
        prior_count = len(ted.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.registry_gate(ted.to_bytes(use_cache=False), placed,
                                   prior_count, owner_crcs=owner_crcs)
    assert excinfo.value.error_class == "registry-gate"
    if phrase:
        assert phrase in str(excinfo.value)


def test_registry_gate_owner_mode_passes_a_faithful_rebuild():
    ted = _staged_rebuilt([BASE_RECORD, pad_record(2, 40.0, 20.0)])
    ted_populate.registry_gate(ted.to_bytes(use_cache=False), (), 2, owner_crcs=PINNED)
    placed = (ted_populate.PlacedRecord(
        type_name="SKIRMISH_BUILD_PAD", type_crc=PAD, objectid=2,
        position=(40.0, 20.0, 0.0), rotation=(0.0, 0.0, 0.0), team_entry=True),)
    ted_populate.registry_gate(ted.to_bytes(use_cache=False), placed, 1, owner_crcs=PINNED)
    # The phase-1 per-placement has_team_entry readback stays in this mode.
    contradicted = (ted_populate.PlacedRecord(
        type_name="SKIRMISH_BUILD_PAD", type_crc=PAD, objectid=2,
        position=(40.0, 20.0, 0.0), rotation=(0.0, 0.0, 0.0), team_entry=False),)
    _gate_refuses(ted, placed=contradicted, prior_count=1)
    # No owners and no root: passes; no owners with a root: refuses.
    ted_populate.registry_gate(land_map(BASE_RECORD), (), 1, owner_crcs=PINNED)
    _gate_refuses(parse(_team_map(BASE_RECORD)), phrase="no record is team-assignable")


def test_registry_gate_owner_mode_refusals():
    def staged():
        return _staged_rebuilt([BASE_RECORD, pad_record(2, 40.0, 20.0), pad_record(3, 0.0, 80.0)])

    ted = staged()
    ted.roots[1].body.children.pop()
    _gate_refuses(ted, phrase="entries")
    ted = staged()
    for m in ted.roots[1].body.children[0].body.minis:
        if m.mini_id == 0x0E:
            m.payload = struct.pack("<f", 0.75)
    _gate_refuses(ted, phrase="m:0x0e")
    ted = staged()
    ted.roots.insert(0, ted.roots.pop(1))                 # root c:2 before the header
    _gate_refuses(ted, phrase="immediately before")
    ted = staged()
    ted.roots[1].raw_size_word = 0                         # container bit cleared
    _gate_refuses(ted, phrase="container bit")
    ted = staged()
    ted.roots.insert(1, chunk_node(0x02, []))              # a second (empty) root c:2
    _gate_refuses(ted)
    ted = staged()
    for m in ted.roots[1].body.children[0].body.minis:     # entry 0 claims objectid 3
        if m.mini_id == 0x0C:
            m.payload = struct.pack("<I", 3)
    _gate_refuses(ted, phrase="m:0x0c")
    # Shape strictness: an extra mini, a duplicated mini (same final
    # value) and reordered minis all refuse even though the four payloads
    # are present.
    ted = staged()
    ted.roots[1].body.children[0].body.minis.append(
        ted_populate.MiniNode(mini_id=0x10, payload=b"\x00" * 4,
                              rel_span=ted_populate.RelSpan(0, 0)))
    _gate_refuses(ted, phrase="four-mini")
    ted = staged()
    minis = ted.roots[1].body.children[0].body.minis
    minis.insert(0, copy.deepcopy(minis[0]))
    _gate_refuses(ted, phrase="four-mini")
    ted = staged()
    ted.roots[1].body.children[0].body.minis.reverse()
    _gate_refuses(ted, phrase="four-mini")


def test_registry_gate_owner_mode_refuses_owners_present_zero_root_c2():
    # Owners present but the sole root c:2 removed: the root-count check
    # must fire (and must fire before frame derivation -- item 4 of the
    # final-review fix wave).
    ted = _staged_rebuilt([BASE_RECORD, pad_record(2, 40.0, 20.0), pad_record(3, 0.0, 80.0)])
    ted.roots.pop(1)                                       # remove the sole c:2 root
    _gate_refuses(ted, phrase="root c:2 chunks")


def test_registry_gate_owner_mode_on_space_uses_the_gate_side_extent():
    record = modern_object_record(1, DFP, (2500.0, -5000.0, 0.0), (0.0, 0.0, 0.0))
    ted = _staged_rebuilt([record], frame=SPACE_FRAME, kind="space")
    ted_populate.registry_gate(ted.to_bytes(use_cache=False), (), 1, owner_crcs=PINNED)


def test_registry_gate_rejects_both_keyword_modes():
    with pytest.raises(ValueError):
        ted_populate.registry_gate(land_map(BASE_RECORD), (), 1,
                                   prior_team_count=0, owner_crcs=PINNED)


@pytest.fixture
def tt_on(monkeypatch):
    monkeypatch.setattr(ted_populate, "TEAM_TABLE_REGENERATION_VERIFIED", True)


@pytest.fixture
def tt_off(monkeypatch):
    monkeypatch.setattr(ted_populate, "TEAM_TABLE_REGENERATION_VERIFIED", False)


KUAT_LAND = land_map(pad_record(1, 40.0, 20.0), pad_record(2, 80.0, 0.0), pad_record(3, 0.0, 80.0))
UTAPAU_LAND = _splice_roots(
    land_map(pad_record(1, 40.0, 20.0), team_entries=(team_entry(1, key=PAD, vec=(0.1, 0.2)),)),
    kind_header(), chunk(0x13, b"\x07" * 16), raw_root_c3(b"\x11" * 20))
KUAT_SPACE = space_map(*[modern_object_record(i, eaw_crc32("MARKER_S"), (0.0, 0.0, 0.0),
                                              (0.0, 0.0, 0.0)) for i in (1, 2, 3)],
                       root_c3=raw_root_c3())


def test_land_byte_compatibility_baseline_flag_on_differs_only_in_the_marker_payloads(tt_on):
    on = ted_populate.synthesize(BASELINE_MAP, BASELINE_JOBS, TEAM_INDEX, evidence=EVIDENCE)
    assert on.team_entries == 2 and on.prior_team_count is None and on.table_created is False
    assert set(on.expected_table) == {1, 2}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ted_populate, "TEAM_TABLE_REGENERATION_VERIFIED", False)
        off_bytes = ted_populate.synthesize(BASELINE_MAP, BASELINE_JOBS, TEAM_INDEX,
                                            evidence=EVIDENCE).staged_bytes
    assert hashlib.sha256(off_bytes).hexdigest() == LAND_BASELINE_SHA256
    assert on.staged_bytes != off_bytes
    on_tree, off_tree = parse(on.staged_bytes), parse(off_bytes)
    on_entries = on_tree.find_all((("c", 0x02), ("c", 0x0B)))
    off_entries = off_tree.find_all((("c", 0x02), ("c", 0x0B)))
    assert len(on_entries) == len(off_entries) == 2
    got = {m.mini_id: m.payload for m in on_entries[1].body.minis}
    want = {m.mini_id: m.payload for m in off_entries[1].body.minis}
    assert got[0x0E].hex() == "0000803f" and want[0x0E].hex() == "01007a42"
    assert got[0x0F].hex() == "0000803f" and want[0x0F].hex() == "0100fa41"
    # Restoring the two payloads makes the flag-on bytes identical to the
    # flag-off bytes: nothing else differs.
    for m in on_entries[1].body.minis:
        if m.mini_id in (0x0E, 0x0F):
            m.payload = want[m.mini_id]
    assert on_tree.to_bytes(use_cache=False) == off_bytes


def test_synthesize_flag_on_prop_only_creates_the_table_with_legacy_entries(tt_on):
    result = ted_populate.synthesize(KUAT_LAND, [job("PROP_X", z=0.0)], TEAM_INDEX,
                                     evidence=EVIDENCE)
    assert result.table_created is True and result.team_entries == 3
    assert result.prior_team_count is None
    assert result.placed[0].team_entry is False
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x02, 0x01]
    assert _team_entries(result.staged_bytes) == [
        (1, PAD, 0.5, 0.25), (2, PAD, 1.0, 0.0), (3, PAD, 0.0, 1.0)]
    assert set(result.expected_table) == {1, 2, 3}


def test_synthesize_flag_on_rewrites_an_existing_table_and_keeps_raw_roots(tt_on):
    result = ted_populate.synthesize(
        UTAPAU_LAND, [job("MARKER_M", x=80.0, y=80.0, z=0.0), job("PROP_X", z=0.0)],
        TEAM_INDEX, evidence=EVIDENCE)
    assert result.table_created is False and result.team_entries == 2
    assert [p.team_entry for p in result.placed] == [True, False]
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x13, 0x02, 0x01]
    assert _raw_root_bytes(result.staged_bytes) == [(k, v) for k, v in _raw_root_bytes(UTAPAU_LAND) if k != 3]
    assert _team_entries(result.staged_bytes) == [
        (1, PAD, 0.5, 0.25), (2, eaw_crc32("MARKER_M"), 1.0, 1.0)]


def test_synthesize_flag_on_space_marker_and_prop(tt_on, s1_on):
    result = ted_populate.synthesize(
        KUAT_SPACE, [job("MARKER_S", x=2500.0, y=-5000.0, z=0.0),
                     job("ASTEROID_A", x=1000.0, y=1000.0, z=-100.0)],
        SPACE_INDEX, evidence=EVIDENCE)
    assert result.table_created is True and result.team_entries == 4
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x02, 0x01]
    assert _team_entries(result.staged_bytes)[3] == (4, eaw_crc32("MARKER_S"), 0.75, 0.0)


def test_synthesize_flag_on_empty_resolved_list_derives_the_space_extent(tt_on, s1_on):
    result = ted_populate.synthesize(KUAT_SPACE, [], SPACE_INDEX, evidence=EVIDENCE)
    assert result.placed == () and result.table_created is True
    assert result.team_entries == 3
    assert _team_entries(result.staged_bytes) == [
        (i, eaw_crc32("MARKER_S"), 0.5, 0.5) for i in (1, 2, 3)]
    # A malformed extent still refuses (the trigger derives it with the
    # same refusals as a job's bounds check).
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(space_map(*[modern_object_record(
            i, eaw_crc32("MARKER_S"), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) for i in (1, 2)],
            dims=None, bounds=b""), [], SPACE_INDEX, evidence=EVIDENCE)
    assert excinfo.value.error_class == "structure-ambiguous"


def test_synthesize_flag_on_no_owner_no_root_writes_no_table(tt_on):
    result = ted_populate.synthesize(land_map(BASE_RECORD), [job("PROP_X", z=0.0)],
                                     TEAM_INDEX, evidence=EVIDENCE)
    assert result.table_created is False and result.team_entries == 0
    assert result.expected_table == {}
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x01]


def test_synthesize_flag_on_creation_supersedes_the_s2_gate(tt_on, monkeypatch):
    # With the regeneration flag on, table creation is unconditional (spec
    # section 3) and supersedes the S2_TABLE_CREATION_VERIFIED gate of
    # _team_table_or_create: a team placement on a c:2-less map still
    # creates the root even while S2 is off. Flag-off counterpart:
    # test_synthesize_team_entry_refuses_without_root_c2_while_s2_is_off.
    monkeypatch.setattr(ted_populate, "S2_TABLE_CREATION_VERIFIED", False)
    result = ted_populate.synthesize(
        land_map(BASE_RECORD), [job("MARKER_M", x=40.0, y=20.0, z=0.0)],
        TEAM_INDEX, evidence=EVIDENCE)
    assert result.table_created is True
    assert [r.type_id for r in parse(result.staged_bytes).roots] == [0x00, 0x02, 0x01]
    assert _team_entries(result.staged_bytes) == [(2, eaw_crc32("MARKER_M"), 0.5, 0.25)]


def test_synthesize_flag_on_shape_refusals_precede_placement(tt_on):
    table = chunk(0x02, team_entry(1, key=PAD), container_bit=True)
    doubled = _splice_roots(KUAT_LAND, kind_header(), table, table)
    exc = _synth_refuses(doubled, [job("PROP_X", z=0.0)], TEAM_INDEX, PBU)
    assert not hasattr(exc, "placed") and getattr(exc, "team_entries", None) is None
    opaque = _splice_roots(KUAT_LAND, kind_header(), chunk(0x02, b"\x01\x02\x03"))
    _synth_refuses(opaque, [job("PROP_X", z=0.0)], TEAM_INDEX, PBU)
    odd = chunk(0x0B, mini(0x0C, struct.pack("<I", 1)) + mini(0x0D, struct.pack("<I", PAD)))
    _synth_refuses(land_map(pad_record(1), team_entries=(odd,)), [job("PROP_X", z=0.0)],
                   TEAM_INDEX, PBU)


def test_synthesize_flag_on_template_contradiction_refuses_at_its_job(tt_on):
    contradicting = ted_templates.TemplateIndex(
        editor_build=BUILD,
        templates={"PROP_X": normalized_template("PROP_X"),
                   "SKIRMISH_BUILD_PAD": normalized_template("SKIRMISH_BUILD_PAD")})
    exc = _synth_refuses(land_map(BASE_RECORD), [job("SKIRMISH_BUILD_PAD", z=0.0)],
                         contradicting, PBU)
    assert "team_entry" in str(exc)
    # Per-job precedence: a missing template at job 1 wins over the
    # contradiction at job 2, and vice versa.
    _synth_refuses(land_map(BASE_RECORD),
                   [job("NOPE", z=0.0), job("SKIRMISH_BUILD_PAD", z=0.0)],
                   contradicting, "no-template")
    _synth_refuses(land_map(BASE_RECORD),
                   [job("SKIRMISH_BUILD_PAD", z=0.0), job("NOPE", z=0.0)],
                   contradicting, PBU)
    # The contradiction is checked against the COMPLETE union: a class the
    # map's existing table names (PROP_X's CRC on record 1) contradicts
    # the index's team_entry false for PROP_X, at its job and before terrain
    # sampling, f32 checks or bounds (terrain_z is never reached).
    learned = land_map(
        modern_object_record(1, eaw_crc32("PROP_X"), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        team_entries=(team_entry(1, key=eaw_crc32("PROP_X")),))
    calls = []
    monkeypatch_terrain = pytest.MonkeyPatch()
    monkeypatch_terrain.setattr(ted_terrain, "terrain_z",
                                lambda *args: calls.append(args) or 0.0)
    try:
        exc = _synth_refuses(learned, [job("PROP_X", z="terrain")], TEAM_INDEX, PBU)
    finally:
        monkeypatch_terrain.undo()
    assert "team_entry" in str(exc) and calls == []
    # A pinned class declared team_entry true is consistent and places.
    consistent = ted_templates.TemplateIndex(
        editor_build=BUILD,
        templates={"SKIRMISH_BUILD_PAD": team_template("SKIRMISH_BUILD_PAD")})
    result = ted_populate.synthesize(land_map(BASE_RECORD), [job("SKIRMISH_BUILD_PAD", x=40.0, y=20.0, z=0.0)],
                                     consistent, evidence=EVIDENCE)
    assert result.placed[0].team_entry is True and result.team_entries == 1


def test_type_name_canonicalization_matches_the_pinned_crc():
    """The step-4c contradiction check compares eaw_crc32(job.type_name)
    against owner_crcs learned from (upper-case) template names, so a
    lower-case placement type name must canonicalize to the same CRC as
    its upper-case template. job() builds a ResolvedPlacement directly and
    does not canonicalize; a real plan-sourced ResolvedPlacement does, via
    ted_populate._validate_type_name (== ted_templates.canonical_type_name,
    an uppercase) -- that is the canonicalization used here."""
    canonical = ted_populate._validate_type_name(
        "skirmish_build_pad", "test.type")
    assert eaw_crc32(job(canonical).type_name) == PAD


def test_synthesize_flag_on_rebuild_refusals_at_step_6(tt_on):
    nan_record = _mutate_first_record(KUAT_LAND, 0x04, struct.pack("<fff", math.nan, 0.0, 0.0))
    exc = _synth_refuses(nan_record, [job("PROP_X", z=0.0)], TEAM_INDEX, PBU)
    assert "cannot rebuild the team table from record 0" in str(exc)
    dangling = land_map(BASE_RECORD, team_entries=(team_entry(99, key=PAD),))
    result = ted_populate.synthesize(dangling, [job("PROP_X", z=0.0)], TEAM_INDEX)
    assert result.expected_table == {}
    assert not [r for r in parse(result.staged_bytes).roots if r.type_id == 2]


def test_synthesize_flag_on_gate_refusals_carry_team_entries(tt_on, monkeypatch):
    def fail_gate(staged_bytes, placed, prior_count, **kwargs):
        raise ted_populate.PopulateRefusal("registry-gate", "injected failure")
    monkeypatch.setattr(ted_populate, "registry_gate", fail_gate)
    exc = _synth_refuses(KUAT_LAND, [job("PROP_X", z=0.0)], TEAM_INDEX, "registry-gate")
    assert exc.team_entries == 3 and exc.table_created is True and len(exc.placed) == 1


def test_synthesize_flag_on_registry_gate_receives_owner_mode(tt_on, monkeypatch):
    seen = {}
    real = ted_populate.registry_gate

    def spy(staged_bytes, placed, prior_count, **kwargs):
        seen.update(kwargs)
        return real(staged_bytes, placed, prior_count, **kwargs)
    monkeypatch.setattr(ted_populate, "registry_gate", spy)
    ted_populate.synthesize(KUAT_LAND, [job("PROP_X", z=0.0)], TEAM_INDEX, evidence=EVIDENCE)
    assert "owner_crcs" in seen and "prior_team_count" not in seen
    assert PAD in seen["owner_crcs"] and eaw_crc32("MARKER_M") in seen["owner_crcs"]


def test_synthesize_flag_off_is_unchanged_on_the_kuat_fixture(tt_off):
    # Flag off: no backfill (phase 2A), prior_team_count/table_created as
    # shipped, team_entries and expected_table None.
    result = ted_populate.synthesize(KUAT_LAND, [job("MARKER_M", x=40.0, y=20.0, z=0.0)],
                                     TEAM_INDEX, evidence=EVIDENCE)
    assert result.team_entries is None and result.expected_table is None
    assert result.prior_team_count == 0 and result.table_created is True
    assert _team_entries(result.staged_bytes) == [(4, eaw_crc32("MARKER_M"), 0.5, 0.25)]


def _fidelity_case(mutate, data=KUAT_LAND, jobs=None):
    """Synthesize flag-on, prove the staged bytes pass the fidelity gate,
    apply ``mutate(ted, placed)`` to a parsed copy (the 'resave'), and
    return the editor-gate refusal message."""
    jobs = jobs if jobs is not None else [job("MARKER_M", x=80.0, y=80.0, z=0.0), job("PROP_X", z=0.0)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ted_populate, "TEAM_TABLE_REGENERATION_VERIFIED", True)
        result = ted_populate.synthesize(data, jobs, TEAM_INDEX, evidence=EVIDENCE)
    ted_populate.editor_survival_check(result.staged_bytes, result.placed,
                                       expected_table=result.expected_table)
    ted = parse(result.staged_bytes)
    mutate(ted, result.placed)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.editor_survival_check(ted.to_bytes(use_cache=False), result.placed,
                                           expected_table=result.expected_table)
    assert excinfo.value.error_class == "editor-gate"
    return str(excinfo.value)


def _table_root(ted):
    return [r for r in ted.roots if r.type_id == 0x02][0]


def test_editor_gate_fidelity_accepts_a_reversed_resave_order():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ted_populate, "TEAM_TABLE_REGENERATION_VERIFIED", True)
        result = ted_populate.synthesize(KUAT_LAND, [job("PROP_X", z=0.0)], TEAM_INDEX,
                                         evidence=EVIDENCE)
    ted = parse(result.staged_bytes)
    _table_root(ted).body.children.reverse()           # R4: fresh-process resave order
    ted_populate.editor_survival_check(ted.to_bytes(use_cache=False), result.placed,
                                       expected_table=result.expected_table)


def test_editor_gate_fidelity_refusals():
    def changed_payload(ted, placed):
        for m in _table_root(ted).body.children[0].body.minis:
            if m.mini_id == 0x0E:
                m.payload = struct.pack("<f", 0.75)
    assert "objectid 1" in _fidelity_case(changed_payload)

    def changed_framing(ted, placed):
        _table_root(ted).body.children[0].raw_size_word = 0x80000000
    _fidelity_case(changed_framing)

    def missing_id(ted, placed):
        _table_root(ted).body.children.pop()
    _fidelity_case(missing_id)

    def added_id(ted, placed):
        prop = [p for p in placed if not p.team_entry][0]
        extra = parse(chunk(0x02, team_entry(prop.objectid, key=prop.type_crc),
                            container_bit=True)).roots[0].body.children[0]
        _table_root(ted).body.children.append(extra)
    _fidelity_case(added_id)

    def duplicate_id(ted, placed):
        root = _table_root(ted)
        root.body.children.append(copy.deepcopy(root.body.children[0]))
    _fidelity_case(duplicate_id)

    def moved_root(ted, placed):
        ted.roots.insert(0, ted.roots.pop(ted.roots.index(_table_root(ted))))
    assert "immediately before" in _fidelity_case(moved_root)

    def bit_cleared(ted, placed):
        _table_root(ted).raw_size_word = 0
    _fidelity_case(bit_cleared)

    def second_root(ted, placed):
        ted.roots.insert(1, chunk_node(0x02, []))
    _fidelity_case(second_root)

    def unproven_entry(ted, placed):
        _table_root(ted).body.children[0].body.minis.pop()
    _fidelity_case(unproven_entry)

    def added_empty_root(ted, placed):
        ted.roots.insert(1, chunk_node(0x02, []))
    assert "although the staged map has none" in _fidelity_case(
        added_empty_root, data=land_map(BASE_RECORD), jobs=[job("PROP_X", z=0.0)])


def test_editor_gate_without_expected_table_keeps_the_phase1_check(tt_off):
    # Flag off: the phase-1 per-placement survival check, unchanged.
    original = _team_map(BASE_RECORD)
    result = ted_populate.synthesize(original, [job("MARKER_M", x=40.0, y=20.0, z=0.0)],
                                     TEAM_INDEX, evidence=EVIDENCE)
    assert result.expected_table is None
    ted_populate.editor_survival_check(result.staged_bytes, result.placed)
    ted_populate.editor_survival_check(result.staged_bytes, result.placed, expected_table=None)


@pytest.fixture
def kuat_cli_env(monkeypatch, tmp_path):
    """Kuat-style SPACE target (three legacy MARKER_S records, root c:3, no
    root c:2) with the S1-style space index; the flag stays off unless the
    test turns it on."""
    monkeypatch.setattr(ted_templates, "E2_PROVEN_EDITOR_BUILD", BUILD)
    monkeypatch.setattr(ted_populate, "E3_PLACEMENT_EVIDENCE", EVIDENCE)
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    index_path = tmp_path / "space-index.json"
    ted_templates.write_index(
        index_path, editor_build=BUILD, session_id="test", kind="space",
        records={"ASTEROID_A": space_template("ASTEROID_A").record_bytes,
                 "MARKER_S": space_template("MARKER_S", True).record_bytes},
        team_entries={"MARKER_S"})
    map_path = tmp_path / "kuat.ted"
    map_path.write_bytes(KUAT_SPACE)
    return index_path, map_path


PROP_ONLY = [{"type": "ASTEROID_A", "at": [1000, 1000, -100]}]
MARKER_AND_PROP = [{"type": "MARKER_S", "at": [0, 0, 0]}] + PROP_ONLY


def _run(tmp_path, map_path, index_path, placements, *extra):
    report = tmp_path / "r.json"
    rc = tedmap.main(["populate", str(write_plan(tmp_path, space_plan(placements))),
                      str(map_path), "--templates", str(index_path),
                      "--report", str(report), *extra])
    return rc, _receipt(report)


def test_cli_team_entries_key_absent_with_the_flag_off(tt_off, kuat_cli_env, tmp_path):
    index_path, map_path = kuat_cli_env
    rc, receipt = _run(tmp_path, map_path, index_path, PROP_ONLY)
    assert rc == 0 and "team_entries" not in receipt
    assert receipt["table_created"] is False
    assert _team_entries(map_path.read_bytes()) == []


def test_cli_team_entries_receipt_matrix(kuat_cli_env, tmp_path, monkeypatch, tt_on):
    index_path, map_path = kuat_cli_env
    before = map_path.read_bytes()
    # success, prop-only: the created table holds the three legacy entries
    rc, receipt = _run(tmp_path, map_path, index_path, PROP_ONLY)
    assert rc == 0
    assert receipt["table_created"] is True and receipt["team_entries"] == 3
    assert receipt["placements"][0]["team_entry"] is False
    assert [r.type_id for r in parse(map_path.read_bytes()).roots] == [0x00, 0x02, 0x01]
    assert _team_entries(map_path.read_bytes()) == [
        (i, eaw_crc32("MARKER_S"), 0.5, 0.5) for i in (1, 2, 3)]
    assert set(receipt) == {"operation", "map", "placements", "gates", "error_class",
                            "promoted", "table_created", "team_entries",
                            "dry_run"}
    map_path.write_bytes(before)
    # success, marker + prop
    rc, receipt = _run(tmp_path, map_path, index_path, MARKER_AND_PROP)
    assert rc == 0 and receipt["team_entries"] == 4
    assert [p["team_entry"] for p in receipt["placements"]] == [True, False]
    map_path.write_bytes(before)
    # refusal before serialization: null, table_created false, map untouched
    rc, receipt = _run(tmp_path, map_path, index_path,
                       MARKER_AND_PROP + [{"type": "ASTEROID_A", "at": [9000, 0, 0]}])
    assert rc == 1 and receipt["error_class"] == "position-outside-bounds"
    assert receipt["team_entries"] is None and receipt["table_created"] is False
    assert receipt["placements"] == [] and map_path.read_bytes() == before
    # registry-gate refusal after the rebuild: the rebuilt count
    def fail_gate(staged_bytes, placed, prior_count, **kwargs):
        raise ted_populate.PopulateRefusal("registry-gate", "injected failure")
    monkeypatch.setattr(ted_populate, "registry_gate", fail_gate)
    rc, receipt = _run(tmp_path, map_path, index_path, PROP_ONLY)
    assert rc == 1 and receipt["gates"]["registry"] == "fail"
    assert receipt["team_entries"] == 3 and receipt["table_created"] is True
    assert map_path.read_bytes() == before
    # kernel-gate refusal: likewise
    def fail_kernel(original_bytes, staged_bytes):
        raise ted_populate.PopulateRefusal("kernel-gate", "injected failure")
    monkeypatch.setattr(ted_populate, "kernel_gate", fail_kernel)
    rc, receipt = _run(tmp_path, map_path, index_path, PROP_ONLY)
    assert rc == 1 and receipt["gates"]["kernel"] == "fail"
    assert receipt["team_entries"] == 3 and map_path.read_bytes() == before


def test_cli_team_entries_on_editor_gate_outcomes(kuat_cli_env, tmp_path, monkeypatch, tt_on):
    index_path, map_path = kuat_cli_env
    before = map_path.read_bytes()
    monkeypatch.setattr(tedmap, "_editor_available", lambda: True)
    seen = []
    real_check = ted_populate.editor_survival_check

    def spy(after_bytes, placed, **kwargs):
        seen.append(kwargs)
        return real_check(after_bytes, placed, **kwargs)
    monkeypatch.setattr(ted_populate, "editor_survival_check", spy)
    # a faithful "resave" (the staged bytes themselves) passes and promotes
    monkeypatch.setattr(tedmap, "_editor_resave", lambda path: Path(path).read_bytes())
    rc, receipt = _run(tmp_path, map_path, index_path, PROP_ONLY, "--editor-verify")
    assert rc == 0 and receipt["gates"]["editor"] == "pass"
    assert receipt["team_entries"] == 3 and receipt["promoted"] is True
    assert set(seen[-1]["expected_table"]) == {1, 2, 3}     # the staged table reached the gate
    map_path.write_bytes(before)
    # a resave that keeps the placed prop (the phase-1 survival check passes)
    # but rewrites one legacy entry's payload fails ONLY the fidelity check
    def drift_one_entry(path):
        ted = parse(Path(path).read_bytes())
        root = [r for r in ted.roots if r.type_id == 0x02][0]
        for m in root.body.children[0].body.minis:
            if m.mini_id == 0x0E:
                m.payload = struct.pack("<f", 0.75)
        return ted.to_bytes(use_cache=False)
    monkeypatch.setattr(tedmap, "_editor_resave", drift_one_entry)
    rc, receipt = _run(tmp_path, map_path, index_path, PROP_ONLY, "--editor-verify")
    assert rc == 1 and receipt["error_class"] == "editor-gate"
    assert receipt["gates"] == {"kernel": "pass", "registry": "pass", "editor": "fail"}
    assert receipt["team_entries"] == 3 and receipt["table_created"] is True
    assert map_path.read_bytes() == before
    # The same drifted resave passes the legacy check (no expected table):
    # the refusal above came from the fidelity mode, not from phase 1.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ted_populate, "TEAM_TABLE_REGENERATION_VERIFIED", True)
        staged = ted_populate.synthesize(
            KUAT_SPACE, [ted_populate.ResolvedPlacement("ASTEROID_A", 1000.0, 1000.0, -100.0,
                                                        (0.0, 0.0, 0.0))],
            ted_templates.load_index(index_path, proven_build=BUILD), evidence=EVIDENCE)
    drifted_path = tmp_path / "drifted.ted"
    drifted_path.write_bytes(staged.staged_bytes)
    real_check(drift_one_entry(drifted_path), staged.placed)
    with pytest.raises(ted_populate.PopulateRefusal):
        real_check(drift_one_entry(drifted_path), staged.placed,
                   expected_table=staged.expected_table)


def test_cli_step6_empty_rebuild_removes_table(kuat_cli_env, tmp_path, tt_on):
    index_path, map_path = kuat_cli_env
    map_path.write_bytes(space_map(SPACE_RECORD, team_entries=(team_entry(99, key=DFP),)))
    rc, receipt = _run(tmp_path, map_path, index_path, PROP_ONLY)
    assert rc == 0
    assert receipt["table_created"] is False and receipt["team_entries"] == 0
    assert not [r for r in parse(map_path.read_bytes()).roots if r.type_id == 2]


def test_cli_object_create_shares_the_team_entries_receipt(kuat_cli_env, tmp_path, tt_on):
    index_path, map_path = kuat_cli_env
    report = tmp_path / "create.json"
    rc = tedmap.main(["object", "create", str(map_path), "--type", "ASTEROID_A",
                      "--at", "1000,1000", "--z", "-100", "--templates", str(index_path),
                      "--report", str(report)])
    assert rc == 0
    receipt = _receipt(report)
    assert receipt["operation"] == "object-create"
    assert receipt["team_entries"] == 3 and receipt["table_created"] is True


def test_cli_utapau_style_land_run_rewrites_the_table_and_keeps_raw_roots(cli_env, tmp_path, tt_on):
    index_path, map_path = cli_env
    ted_templates.write_index(
        index_path, editor_build=BUILD, session_id="test", kind="land",
        records={"PROP_X": normalized_template("PROP_X").record_bytes,
                 "MARKER_M": team_template("MARKER_M").record_bytes},
        team_entries={"MARKER_M"})
    map_path.write_bytes(UTAPAU_LAND)
    report = tmp_path / "u.json"
    plan_path = write_plan(tmp_path, {
        "schema": ted_populate.PLAN_SCHEMA_ID, "seed": 1, "scatters": [],
        "placements": [{"type": "PROP_X", "at": [1, 1], "z": 0.0}]})
    rc = tedmap.main(["populate", str(plan_path), str(map_path),
                      "--templates", str(index_path), "--report", str(report)])
    assert rc == 0
    receipt = _receipt(report)
    assert receipt["team_entries"] == 1 and receipt["table_created"] is False
    after = map_path.read_bytes()
    assert [r.type_id for r in parse(after).roots] == [0x00, 0x13, 0x02, 0x01]
    assert _raw_root_bytes(after) == [(k, v) for k, v in _raw_root_bytes(UTAPAU_LAND) if k != 3]
    assert _team_entries(after) == [(1, PAD, 0.5, 0.25)]    # renormalized from (0.1, 0.2)


def test_cli_no_receipt_rows_with_the_flag_on(kuat_cli_env, tmp_path, capsys, monkeypatch, tt_on):
    # Section 5 key matrix, first row: exit 2 (validation inside synthesize,
    # a failed promotion write, a failed report write) and exit 4 (editor
    # unavailable) write no receipt at all -- unchanged by the flag.
    index_path, map_path = kuat_cli_env
    before = map_path.read_bytes()
    report = tmp_path / "none.json"
    plan_path = write_plan(tmp_path, space_plan(PROP_ONLY))
    rc = tedmap.main(["populate", str(plan_path), str(map_path), "--templates",
                      str(index_path), "--report", str(report), "--kind", "land"])
    assert rc == 2 and not report.exists()
    assert "kind-mismatch" in capsys.readouterr().err
    # exit 4: editor unavailable, before the input is read
    monkeypatch.setattr(tedmap, "_editor_available", lambda: False)
    rc = tedmap.main(["populate", str(plan_path), str(map_path), "--templates",
                      str(index_path), "--report", str(report), "--editor-verify"])
    assert rc == 4 and not report.exists()
    monkeypatch.setattr(tedmap, "_editor_available", lambda: True)
    # exit 2: the promotion write fails after every gate passed
    real_install = tedmap.ted_edit.install

    def failing_install(path, after, *, backup):
        raise tedmap.ted_edit.TedEditError("injected promotion failure")
    monkeypatch.setattr(tedmap.ted_edit, "install", failing_install)
    rc = tedmap.main(["populate", str(plan_path), str(map_path), "--templates",
                      str(index_path), "--report", str(report)])
    assert rc == 2 and not report.exists()
    assert "cannot write" in capsys.readouterr().err
    assert map_path.read_bytes() == before
    monkeypatch.setattr(tedmap.ted_edit, "install", real_install)
    # exit 2: the report write fails after a promotion (never rolled back)
    bad_report = tmp_path / "no_such_dir" / "r.json"
    rc = tedmap.main(["populate", str(plan_path), str(map_path), "--templates",
                      str(index_path), "--report", str(bad_report)])
    assert rc == 2 and not bad_report.exists()
    assert "cannot write report" in capsys.readouterr().err
    assert map_path.read_bytes() != before
