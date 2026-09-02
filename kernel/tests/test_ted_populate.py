import copy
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
    obj_list = ted_populate.preflight(ted)
    assert len(obj_list.body.children) == 1


def test_preflight_kind_assertion_and_space_refusals():
    land = land_map(BASE_RECORD)
    assert ted_populate.preflight(parse(land), kind_assert="land") is not None
    _refuses(land, "kind-mismatch", kind_assert="space")
    space = land_map(BASE_RECORD, kind=2)
    _refuses(space, "unsupported-kind")
    # Assertion is checked BEFORE the land-only refusal.
    _refuses(space, "kind-mismatch", kind_assert="land")
    unknown = land_map(BASE_RECORD, kind=7)
    _refuses(unknown, "unsupported-kind")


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
    # Present but EMPTY object list -> generation-unobservable.
    _refuses(land_map(), "generation-unobservable")
    # A foreign non-c:44C child -> structure-ambiguous.
    foreign_child = chunk(0x123, b"")
    obj_list = chunk(0x01, BASE_RECORD + foreign_child, container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    data = kind_header() + chunk(
        0x01, height_grid(4, 4) + objects, container_bit=True)
    _refuses(data, "structure-ambiguous")


def test_preflight_generation_gate():
    assert ted_populate.E2_TRANSPLANT_VERIFIED is False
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


def test_allocate_ids_refuses_without_e3_evidence():
    assert ted_populate.E3_PLACEMENT_EVIDENCE is None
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


def test_synthesize_terrain_z_refuses_heightfield_unverified():
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(
            land_map(BASE_RECORD), [job(z="terrain")], INDEX,
            evidence=EVIDENCE)
    assert excinfo.value.error_class == "heightfield-unverified"


def test_synthesize_missing_template_raises_no_template():
    with pytest.raises(ted_templates.NoTemplate) as excinfo:
        ted_populate.synthesize(
            land_map(BASE_RECORD), [job("PROP_UNMINTED")], INDEX,
            evidence=EVIDENCE)
    assert excinfo.value.error_class == "no-template"


def test_synthesize_without_evidence_refuses_before_any_rewrite():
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
        records={name: normalized_template(name).record_bytes
                 for name in ("PROP_X", "PROP_ROCK_A", "PROP_ROCK_B")})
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


def test_cli_populate_happy_path_with_report(cli_env, tmp_path):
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
        "editor-gate"})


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

    def fail_gate(staged_bytes, placed, prior_count):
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


def test_cli_create_terrain_z_refuses_exit_1(cli_env, capsys):
    index_path, map_path = cli_env
    before = map_path.read_bytes()
    rc = tedmap.main([
        "object", "create", str(map_path), "--type", "PROP_X",
        "--at", "1,2", "--z", "terrain", "--templates", str(index_path)])
    assert rc == 1
    assert "heightfield-unverified" in capsys.readouterr().err
    assert map_path.read_bytes() == before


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
