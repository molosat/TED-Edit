import base64
import hashlib
import json
import math

import pytest

from eaw_formats import ted_movement_evidence as me
from eaw_formats import ted_passability_evidence as pe
from eaw_formats import ted_passability as tp
from eaw_formats import ted_terrain
from eaw_formats import ted_sculpt_evidence
from eaw_formats.ted_format import parse as _parse_ted
from eaw_formats.ted_sculpt_evidence import EvidenceError
import ted_fixtures as fx
from ted_fixtures import _DROP, passability_movement_docs

_INF = me.BLOCKED_BY_LOCOMOTOR["ground-infantry"]
_VEH = me.BLOCKED_BY_LOCOMOTOR["ground-vehicle"]


def _manifest(tmp_path, **kw):
    manifest_path, _archive, _maps, doc = passability_movement_docs(tmp_path, **kw)
    return pe.parse_manifest(json.loads(manifest_path.read_bytes())), doc


def _refuses(tmp_path, error_class, **kw):
    manifest_path, _archive, _maps, doc = passability_movement_docs(tmp_path, **kw)
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(json.loads(manifest_path.read_bytes()))
    assert info.value.error_class == error_class, str(info.value)
    return info.value


def test_module_constants_are_the_pinned_values():
    assert me.CAPTURES_SCHEMA == "ted-passability-movement-captures/1"
    assert me.LINE_RUN_MIN == 20
    assert me.SPEED_FLOOR == 25.0
    assert me.DEADLINE_SLACK_S == 15.0
    assert me.DRIFT_PX == 2
    assert me.BLIP_NOISE_PX == 1
    assert me.SCALE_DRIFT_MAX == 0.025
    assert me.CLASSES == frozenset({"barrier", "obstacle"})
    assert me.LOCOMOTORS == frozenset({"ground-infantry", "ground-vehicle", "hover"})
    assert me.TOLERANCE_KEYS == frozenset({
        "start", "arrival", "min_travel", "max_sample_step", "core_witnesses_min",
        "crossing_margin", "detour_min", "detour_max_control", "crossing_run",
        "locality_slack", "blip_spread_max", "blip_pixels_drop"})
    assert me.OBSTACLE_ONLY_TOLERANCES == frozenset({
        "core_witnesses_min", "detour_min", "detour_max_control",
        "crossing_run", "locality_slack"})
    assert me.SUBJECT_CODES == frozenset({0x20, 0x80, 0x100})
    assert me.MOVEMENT_KEYS_V3 == me.MOVEMENT_KEYS | {"subject"}
    assert me.MODEL_SCHEMA == "ted-passability-manifest/3"
    assert not hasattr(me, "LEDGER_SCHEMA")


def test_manifest_schemas_and_both_schemas_parse(tmp_path):
    assert pe.MANIFEST_SCHEMAS == ("ted-passability-manifest/1",
                                   "ted-passability-manifest/2",
                                   "ted-passability-manifest/3",
                                   "ted-passability-manifest/4")
    assert pe.MANIFEST_SCHEMA == "ted-passability-manifest/1"
    assert pe.MODEL_SCHEMAS == ("ted-passability-manifest/3", "ted-passability-manifest/4")
    assert me.MODEL_SCHEMAS == frozenset(pe.MODEL_SCHEMAS)
    assert me.NATURAL_SCHEMA == "ted-passability-manifest/4"
    two, _doc = _manifest(tmp_path)
    assert two.schema == "ted-passability-manifest/2"
    assert two.movement_enabled is True and len(two.calibrations) == 2
    assert all(run.movement is not None for run in two.runs)
    one, _doc = _manifest(tmp_path / "v1", schema="ted-passability-manifest/1")
    assert one.schema == "ted-passability-manifest/1"
    assert one.movement_enabled is False and one.calibrations == ()
    assert all(run.movement is None for run in one.runs)


def test_v2_requires_calibrations_and_movement(tmp_path):
    _refuses(tmp_path, "invalid-schema", drop_calibrations=True)
    _refuses(tmp_path / "b", "invalid-schema",
             overrides={"syn-barrier": {"class": _DROP}})


def test_v1_forbids_calibrations_and_movement(tmp_path):
    manifest_path, _a, _m, doc = passability_movement_docs(
        tmp_path, schema="ted-passability-manifest/1")
    doc["calibrations"] = []
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "invalid-schema"
    manifest_path, _a, _m, doc = passability_movement_docs(
        tmp_path / "b", schema="ted-passability-manifest/1")
    doc["runs"][0]["movement"] = {}
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "invalid-schema"


@pytest.mark.parametrize("schema, sentinel", [
    ("ted-passability-manifest/1", "minimap-track/1"),
    ("ted-passability-manifest/2", "deferred-to-movement-spec"),
    ("ted-passability-manifest/3", "deferred-to-movement-spec"),
])
def test_oracle_sentinel_cross_refusal(tmp_path, schema, sentinel):
    _mp, _a, _m, doc = passability_movement_docs(tmp_path, schema=schema)
    doc["runs"][0]["t2"]["oracle"]["movement_oracle"] = sentinel
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "invalid-oracle"


@pytest.mark.parametrize("run_id, key", [
    ("syn-barrier", "core_witnesses_min"), ("syn-barrier", "detour_min"),
    ("syn-barrier", "detour_max_control"), ("syn-barrier", "crossing_run"),
    ("syn-barrier", "locality_slack"),
])
def test_barrier_rows_refuse_non_null_obstacle_tolerances(tmp_path, run_id, key):
    tolerances = dict(fx._BARRIER_TOLERANCES)
    tolerances[key] = 7 if key in ("core_witnesses_min", "crossing_run") else 7.0
    _refuses(tmp_path, "movement-tolerance-null",
             overrides={run_id: {"tolerances": tolerances}})


@pytest.mark.parametrize("key", [
    "core_witnesses_min", "detour_min", "detour_max_control",
    "crossing_run", "locality_slack"])
def test_obstacle_rows_refuse_null_obstacle_tolerances(tmp_path, key):
    tolerances = dict(fx._OBSTACLE_TOLERANCES)
    tolerances[key] = None
    _refuses(tmp_path, "movement-tolerance-null",
             overrides={"syn-obstacle": {"tolerances": tolerances}})


@pytest.mark.parametrize("patch", [
    {"detour_max_control": 20.0},              # == arrival, not >
    {"detour_max_control": 90.0},              # > detour_min
    {"arrival": 50.0},                         # > detour_max_control
])
def test_movement_tolerance_order(tmp_path, patch):
    tolerances = dict(fx._OBSTACLE_TOLERANCES)
    tolerances.update(patch)
    _refuses(tmp_path, "movement-tolerance-order",
             overrides={"syn-obstacle": {"tolerances": tolerances}})


def _real_tolerances_doc(*, detour_min, detour_max_control):
    # the design notes: the shipped real-map obstacle-row defaults.
    return {
        "start": 300.0, "arrival": 150.0, "min_travel": 100.0,
        "max_sample_step": 160.0, "core_witnesses_min": 2,
        "crossing_margin": 6, "detour_min": detour_min,
        "detour_max_control": detour_max_control, "crossing_run": 6,
        "locality_slack": 200.0, "blip_spread_max": 200.0,
        "blip_pixels_drop": 0.5,
    }


def test_shipped_default_tolerances_satisfy_the_order_rule():
    # the design notes: 150 < 200 < 300 and 150 < 200 < 400 on the real rows.
    # Exercise the module's own tolerance parser, not just the literals, so
    # this test would fail if the order rule were ever deleted.
    for detour_min in (300.0, 400.0):
        doc = _real_tolerances_doc(detour_min=detour_min, detour_max_control=200.0)
        tolerances = me._tolerances(doc, "w", "obstacle")
        assert tolerances.detour_min == detour_min
        assert tolerances.detour_max_control == 200.0
    bad = _real_tolerances_doc(detour_min=400.0, detour_max_control=450.0)
    with pytest.raises(EvidenceError) as info:
        me._tolerances(bad, "w", "obstacle")
    assert info.value.error_class == "movement-tolerance-order"


def test_movement_margin_thin(tmp_path):
    # fixture scale: envelope = (1.0 + 2 + 1) / 4.0 = 1.0, ceil 1, so
    # crossing_margin must be >= 2; 1 refuses, 2 passes (the accepted fixture).
    tolerances = dict(fx._BARRIER_TOLERANCES)
    tolerances["crossing_margin"] = 1
    _refuses(tmp_path, "movement-margin-thin",
             overrides={"syn-barrier": {"tolerances": tolerances}})
    manifest, _doc = _manifest(tmp_path / "ok")
    assert manifest.runs[0].movement.tolerances.crossing_margin == 2


def test_envelope_and_its_real_map_values(tmp_path):
    manifest, _doc = _manifest(tmp_path)
    assert me.envelope_vertices(manifest.calibrations[0]) == pytest.approx(1.0)
    assert me.envelope_ceiling(manifest.calibrations[0]) == 1
    # The REAL fits of the design notes, checked as pure arithmetic on the
    # module's own formula (residual 2.0 px + DRIFT_PX 2 + BLIP_NOISE_PX 1).
    hoth = me.Calibration("0" * 64, 4, ((0, 0),), "0" * 64, 2.0, 20, (3440, 1440),
                          me.NominalFit(1.782, 2.4, -1.829, 1469.2))
    sal = me.Calibration("0" * 64, 4, ((0, 0),), "0" * 64, 2.0, 20, (3440, 1440),
                         me.NominalFit(1.714, 10.1, -1.758, 1488.3))
    assert me.envelope_vertices(hoth) == pytest.approx(2.806, abs=0.005)
    assert me.envelope_vertices(sal) == pytest.approx(2.917, abs=0.005)
    assert me.envelope_ceiling(hoth) == me.envelope_ceiling(sal) == 3
    # 2.5% is the drift bound that keeps Saleucami's ceil at 3: a ~2.77%
    # shrink would flip it to 4. NOTE: the design doc's own
    # illustrative arithmetic ("2.917/3 = 0.9724") rounds the unrounded
    # envelope (2.9171528588...) up to display precision; multiplying the
    # fit by the DISPLAY-rounded 0.9724 lands at envelope 2.99995 (still
    # just under 3) rather than over it -- verified against full double
    # precision. 0.9723 is the correctly-rounded factor that actually
    # crosses the ceil(3) -> ceil(4) boundary (5/(1.714*3) = 0.9723843,
    # 0.9723 < that bound; envelope becomes 3.00026, ceil 4).
    shrunk = me.Calibration("0" * 64, 4, ((0, 0),), "0" * 64, 2.0, 20, (3440, 1440),
                            me.NominalFit(1.714 * 0.9723, 10.1, -1.758 * 0.9723, 1488.3))
    assert me.envelope_ceiling(shrunk) == 4
    assert 1 - me.SCALE_DRIFT_MAX > 0.9723


def test_squad_count_must_be_one(tmp_path):
    _refuses(tmp_path, "invalid-run", overrides={"syn-barrier": {"squad_count": 2}})


@pytest.mark.parametrize("unit, error_class", [
    ({"name": "x", "locomotor": "air"}, "invalid-run"),
    ({"name": "x", "locomotor": "ground-hover"}, "invalid-run"),
    ({"name": "x"}, "invalid-schema"),
    ({"name": "x", "locomotor": "ground-infantry", "extra": 1}, "invalid-schema"),
])
def test_unit_key_set_and_locomotor_enum(tmp_path, unit, error_class):
    _refuses(tmp_path, error_class, overrides={"syn-barrier": {"unit": unit}})


@pytest.mark.parametrize("patch", [
    {"deadline_s": 26}, {"stage_deadline_s": 20}, {"sample_interval_s": 0},
    {"deadline_s": 0},
])
def test_deadlines_must_be_positive_multiples_of_the_interval(tmp_path, patch):
    _refuses(tmp_path, "invalid-run", overrides={"syn-barrier": patch})


@pytest.mark.parametrize("patch", [
    {"target": {"x": 200.0, "y": 100.0}},     # == start
    {"stage": {"x": 200.0, "y": 100.0}},      # == start
    {"target": {"x": 200.0, "y": 200.0}},     # == stage
])
def test_movement_endpoint_pairwise_distinct_without_zero_division(tmp_path, patch):
    # The two-point calibration hypothesis and line_walk both divide by a
    # coordinate delta; a coincident pair must refuse at PARSE time, never
    # raise ZeroDivisionError later.
    _refuses(tmp_path, "movement-endpoint", overrides={"syn-barrier": patch})


@pytest.mark.parametrize("patch, error_class", [
    ({"expected_line_run": -1}, "invalid-run"),
    ({"expected_core_run": 4}, "invalid-run"),          # non-null on a barrier row
    ({"expected_approach_units": None}, "invalid-run"),  # null on a barrier row
    ({"expected_detour_units": 0}, "invalid-run"),
])
def test_expected_counts_shape(tmp_path, patch, error_class):
    _refuses(tmp_path, error_class, overrides={"syn-barrier": patch})


def test_obstacle_rows_null_approach_and_non_null_core(tmp_path):
    _refuses(tmp_path, "invalid-run",
             overrides={"syn-obstacle": {"expected_approach_units": 10}})
    _refuses(tmp_path / "b", "invalid-run",
             overrides={"syn-obstacle": {"expected_core_run": None}})


@pytest.mark.parametrize("patch, error_class", [
    ({"marks": [{"ix": 5, "iy": 6}, {"ix": 30, "iy": 10}, {"ix": 8, "iy": 22}]},
     "calibration-marks"),                                       # too few
    ({"marks": [{"ix": 4 + 13 * i, "iy": 4 + 3 * i} for i in range(9)]},
     "calibration-marks"),                                       # too many
    ({"marks": [{"ix": 5, "iy": 5}, {"ix": 17, "iy": 17},
                {"ix": 29, "iy": 29}, {"ix": 35, "iy": 35}]},
     "calibration-marks"),                                       # collinear
    ({"marks": [{"ix": 5, "iy": 6}, {"ix": 12, "iy": 10},
                {"ix": 8, "iy": 22}, {"ix": 20, "iy": 25}]},
     "calibration-marks"),                                       # merge (Chebyshev 7 < 12)
    ({"half": 1}, "calibration-marks"),
    ({"half": 9}, "calibration-marks"),
    ({"nominal_fit": {"sx": -4.0, "x0": 20.0, "sy": -4.0, "y0": 200.0}},
     "calibration-marks"),
    ({"nominal_fit": {"sx": 4.0, "x0": 20.0, "sy": 4.0, "y0": 200.0}},
     "calibration-marks"),
    ({"screen": {"width": 0, "height": 320}}, "calibration-marks"),
    ({"screen": _DROP}, "invalid-schema"),
    ({"residual_tolerance_px": 0.0}, "calibration-marks"),
])
def test_calibration_parse_time_marks_rules(tmp_path, patch, error_class):
    _refuses(tmp_path, error_class, calibration_overrides={0: patch})


def test_degenerate_mark_pairs_are_admitted_but_all_degenerate_refuses(tmp_path):
    # A pattern where two marks share an ix is fine (the hypothesis loop
    # SKIPS that ordered pair); a pattern where EVERY ordered pair shares an
    # axis has no usable hypothesis and refuses.
    shared_ix = [{"ix": 5, "iy": 6}, {"ix": 5, "iy": 25},
                 {"ix": 30, "iy": 10}, {"ix": 20, "iy": 38}]
    manifest_path, _a, _m, _doc = passability_movement_docs(
        tmp_path, calibration_overrides={0: {"marks": shared_ix}})
    manifest = pe.parse_manifest(json.loads(manifest_path.read_bytes()))
    assert manifest.calibrations[0].marks[0] == (5, 6)
    # Every mark shares ix 5: no ordered pair differs on both axes, so the
    # two-point hypothesis has nothing to use (pairwise Chebyshev 16 clears
    # the half=2 merge floor of 4*2+4 = 12, so it's the both-axes rule that
    # fires here, not the merge check).
    axis_only = [{"ix": 5, "iy": 6}, {"ix": 5, "iy": 22},
                 {"ix": 5, "iy": 38}, {"ix": 5, "iy": 54}]
    _refuses(tmp_path / "b", "calibration-marks",
             calibration_overrides={0: {"marks": axis_only}})


def test_calibration_missing_and_duplicate(tmp_path):
    manifest_path, _a, _m, doc = passability_movement_docs(tmp_path)
    only_first = [doc["calibrations"][0]]
    doc["calibrations"] = only_first
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "calibration-missing"
    _mp, _a, _m, doc = passability_movement_docs(tmp_path / "b")
    doc["calibrations"] = [doc["calibrations"][0], dict(doc["calibrations"][0]),
                           doc["calibrations"][1]]
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "calibration-duplicate"
    _mp, _a, _m, doc = passability_movement_docs(tmp_path / "c")
    extra = dict(doc["calibrations"][0])
    extra["pristine_sha256"] = "c" * 64
    doc["calibrations"].append(extra)
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "calibration-missing"


def test_exactly_one_calibration_per_pristine_map_with_two_maps(tmp_path):
    manifest, _doc = _manifest(tmp_path)
    shas = [c.pristine_sha256 for c in manifest.calibrations]
    assert len(shas) == len(set(shas)) == 2
    assert set(shas) == {run.pristine_sha256 for run in manifest.runs}
    # map A carries two runs, map B one: two entries, three runs.
    assert len(manifest.runs) == 3


def test_sample_interval_for_pins():
    assert me.sample_interval_for(32.0, 160.0) == 3
    assert me.sample_interval_for(40.0, 160.0) == 2
    assert me.sample_interval_for(35.5, 160.0) == 3
    assert me.sample_interval_for(32.0, 60.0) == 1


# --- geometry primitives (design section 4) --------------------------------

def _plane(width, height, impassable=()):
    """A storage-order code plane (ix*height+iy): Clear everywhere except the
    given (ix, iy) vertices, which are Impassable."""
    codes = [0x1] * (width * height)
    for ix, iy in impassable:
        codes[ix * height + iy] = 0x100
    return codes


def _band(width, height, rows, *, gap=None, diagonal_gap=None):
    """A full-width horizontal band over `rows`. `gap` opens one 4-connected
    hole at column `gap` in every row; `diagonal_gap` opens a staircase that
    leaves the band 4-separating but 8-porous."""
    cells = [(ix, iy) for iy in rows for ix in range(width)]
    if gap is not None:
        cells = [c for c in cells if c[0] != gap]
    if diagonal_gap is not None:
        holes = {(diagonal_gap + k, row) for k, row in enumerate(rows)}
        cells = [c for c in cells if c not in holes]
    return _plane(width, height, cells)


def test_separates_on_a_full_band_a_gap_and_a_diagonal_gap():
    codes = _band(12, 12, range(5, 8))
    assert me.separates(codes, 12, 12, (3, 2), (3, 10), blocked=_INF) is True
    assert me.separates_8(codes, 12, 12, (3, 2), (3, 10), blocked=_INF) is True
    holed = _band(12, 12, range(5, 8), gap=6)
    assert me.separates(holed, 12, 12, (3, 2), (3, 10), blocked=_INF) is False
    # a staircase hole: no 4-connected path, but an 8-connected one exists.
    stair = _band(12, 12, range(5, 8), diagonal_gap=4)
    assert me.separates(stair, 12, 12, (3, 2), (3, 10), blocked=_INF) is True
    assert me.separates_8(stair, 12, 12, (3, 2), (3, 10), blocked=_INF) is False


@pytest.mark.parametrize("code, infantry, vehicle", [
    (0x1, False, False), (0x4, True, True), (0x80, False, True),
    (0x2, True, True), (0x20, True, True), (0x100, True, True)])
def test_separates_is_decided_by_the_locomotor_blocked_set(code, infantry, vehicle):
    # r13 (design section 4): a full column of one code separates iff that
    # code is in the locomotor's blocked set -- Obstacle 0x4 blocks both ground
    # locomotors since the 2026-09-21 amendment, InfantryOnly blocks vehicles
    # only.
    codes = _plane(6, 6)
    for iy in range(6):
        codes[2 * 6 + iy] = code
    assert me.separates(codes, 6, 6, (0, 0), (5, 5), blocked=_INF) is infantry
    assert me.separates(codes, 6, 6, (0, 0), (5, 5), blocked=_VEH) is vehicle


def test_blocked_and_passable_codes_refuse_an_unknown_locomotor():
    for fn in (me.blocked_codes, me.passable_codes):
        with pytest.raises(pe.EvidenceError) as info:
            fn("air")
        assert info.value.error_class == "invalid-run"
    assert me.blocked_codes("ground-infantry") == _INF
    # 0x4 amendment (probe + pristine control, 2026-09-21): Obstacle 0x4 joined
    # both ground blocked sets and, on the routed-around read of the same day,
    # the hover blocked set; the passable sets are unchanged.
    assert _INF == frozenset({0x2, 0x4, 0x20, 0x100})
    assert _VEH == frozenset({0x2, 0x4, 0x20, 0x80, 0x100})
    assert me.passable_codes("ground-infantry") == frozenset({0x1, 0x80})
    assert me.passable_codes("ground-vehicle") == frozenset({0x1})
    # verification criteria (2026-09-16): a ground vehicle's pathing minus Water.
    assert me.blocked_codes("hover") == frozenset({0x2, 0x4, 0x80, 0x100})
    assert me.passable_codes("hover") == frozenset({0x1, 0x20})
    for locomotor in me.LOCOMOTORS:
        assert not (me.blocked_codes(locomotor) & me.passable_codes(locomotor))


def test_model_v2_is_a_frozen_literal_of_the_r15_sets(monkeypatch):
    # the design notes: a /2 document is pinned to THIS model, so amending the live
    # constants must not move it.
    assert me.MODEL_V2.blocked["ground-infantry"] == frozenset({0x2, 0x20, 0x100})
    assert me.MODEL_V2.blocked["ground-vehicle"] == frozenset({0x2, 0x20, 0x80, 0x100})
    assert me.MODEL_V2.passable["ground-infantry"] == frozenset({0x1, 0x80})
    assert me.MODEL_V2.passable["ground-vehicle"] == frozenset({0x1})
    assert me.MODEL_V2.locomotors == frozenset({"ground-infantry", "ground-vehicle"})
    monkeypatch.setitem(me.BLOCKED_BY_LOCOMOTOR, "ground-infantry", frozenset({0x100}))
    monkeypatch.setitem(me.PASSABLE_BY_LOCOMOTOR, "ground-infantry", frozenset({0x1, 0x2, 0x20, 0x80}))
    assert me.MODEL_V2.blocked["ground-infantry"] == frozenset({0x2, 0x20, 0x100})
    assert me.code_model().blocked["ground-infantry"] == frozenset({0x100})
    with pytest.raises(TypeError):
        me.MODEL_V2.blocked["ground-infantry"] = frozenset()      # read-only mapping
    assert me.MODEL_V2.as_names() == {
        "blocked": {"ground-infantry": ["Steep", "Water", "Impassable"],
                    "ground-vehicle": ["Steep", "Water", "InfantryOnly", "Impassable"]},
        "passable": {"ground-infantry": ["Clear", "InfantryOnly"],
                     "ground-vehicle": ["Clear"]}}


def test_code_model_is_model_v2_plus_the_hover_and_obstacle_amendments():
    # The verification criteria (test record 2026-09-16) ADDED a locomotor; the 0x4
    # amendment (probe + pristine control 2026-09-21, recorded in the
    # passability-matrix reference) ADDED Obstacle 0x4 to BOTH ground blocked
    # sets and to the hover blocked set. Every ground passable set still
    # equals the frozen /2 snapshot. A
    # future amendment breaks THIS assertion on purpose: update it together
    # with the matrix entry that justifies the amendment.
    live = me.code_model()
    assert live != me.MODEL_V2
    assert live.locomotors == me.MODEL_V2.locomotors | {"hover"}
    for locomotor in me.MODEL_V2.locomotors:
        assert live.blocked[locomotor] == me.MODEL_V2.blocked[locomotor] | {0x4}
        assert live.passable[locomotor] == me.MODEL_V2.passable[locomotor]
    assert live.as_names()["blocked"]["ground-infantry"] == [
        "Steep", "Obstacle", "Water", "Impassable"]
    assert live.as_names()["blocked"]["ground-vehicle"] == [
        "Steep", "Obstacle", "Water", "InfantryOnly", "Impassable"]
    assert live.as_names()["blocked"]["hover"] == ["Steep", "Obstacle", "InfantryOnly", "Impassable"]
    assert live.as_names()["passable"]["hover"] == ["Clear", "Water"]


_MODEL_DOC = {
    "blocked": {"ground-infantry": ["Steep", "Water", "Impassable"],
                "ground-vehicle": ["Steep", "Water", "InfantryOnly", "Impassable"]},
    "passable": {"ground-infantry": ["Clear", "InfantryOnly"],
                 "ground-vehicle": ["Clear"]}}


def _model_doc(**patch):
    import copy
    doc = copy.deepcopy(_MODEL_DOC)
    for path, value in patch.items():
        section, locomotor = path.split(".")
        if value is None:
            del doc[section][locomotor]
        else:
            doc[section][locomotor] = value
    return doc


def test_parse_model_accepts_names_values_and_case():
    doc = _model_doc(**{"blocked.ground-vehicle": ["steep", 32, "InfantryOnly", 256]})
    model = me.parse_model(doc, "manifest.model")
    assert model == me.MODEL_V2
    assert model.as_names() == _MODEL_DOC


def test_parse_model_accepts_obstacle_in_a_blocked_list_by_name_alias_and_value():
    # 0x4 amendment: a MODEL (not a plan) may name the archive-only code as
    # "Obstacle" (the name OBSERVED 2026-09-22 in the editor binary), as the
    # pre-2026-09-22 alias "Legacy" (either, any case) or as its value 4; it
    # round-trips through as_names as "Obstacle".
    for ref in ("Obstacle", "obstacle", "Legacy", "legacy", 4):
        doc = _model_doc(**{"blocked.ground-infantry": ["Steep", ref, "Water", "Impassable"]})
        model = me.parse_model(doc, "manifest.model")
        assert model.blocked["ground-infantry"] == frozenset({0x2, 0x4, 0x20, 0x100})
        assert model.as_names()["blocked"]["ground-infantry"] == [
            "Steep", "Obstacle", "Water", "Impassable"]


def test_obstacle_stays_unauthorable_by_a_plan():
    # The amendment does NOT make 0x4 a plan code: resolve_code (and therefore
    # every kernel CLI paint/replace verb) still rejects it, so no plan can paint a
    # 0x4 band. Only resolve_model_code names it, and only for a manifest model.
    import eaw_formats.ted_passability as P
    for ref in ("Obstacle", "Legacy", 4):
        with pytest.raises(P.PlanError):
            P.resolve_code(ref, "op.code")
        assert P.resolve_model_code(ref, "model") == 0x4
    assert P.MODEL_CODE_NAMES == {**P.KNOWN_CODES, 0x4: "Obstacle"}
    assert P.LEGACY_NAME == "Obstacle" and P.LEGACY_NAME_ALIAS == "Legacy"


@pytest.mark.parametrize("doc, error_class, fragment", [
    ({"blocked": _MODEL_DOC["blocked"]}, "invalid-schema", "exactly"),
    (_model_doc(**{"blocked.hover": ["Water"]}), "invalid-model", "same locomotors"),
    (_model_doc(**{"blocked.air": ["Water"], "passable.air": ["Clear"]}),
     "invalid-model", "unknown locomotors"),
    (_model_doc(**{"blocked.ground-infantry": ["Steep", "Lava"]}), "invalid-model", "must be one of Clear"),
    (_model_doc(**{"blocked.ground-infantry": ["Steep", "Steep"]}), "invalid-model", "distinct"),
    (_model_doc(**{"blocked.ground-infantry": []}), "invalid-model", "non-empty"),
    (_model_doc(**{"blocked.ground-infantry": ["Steep", "Water", "Impassable", "InfantryOnly"]}),
     "invalid-model", "both blocked and passable"),
    ({"blocked": {}, "passable": {}}, "invalid-model", "at least one"),
])
def test_parse_model_refusals(doc, error_class, fragment):
    with pytest.raises(EvidenceError) as info:
        me.parse_model(doc, "manifest.model")
    assert info.value.error_class == error_class, str(info.value)
    assert fragment in str(info.value)


class _ManifestStub:
    def __init__(self, schema, model):
        self.schema, self.model = schema, model


# The current code model for the two ground locomotors: MODEL_V2 plus the 0x4
# amendment (Obstacle 0x4 measured-BLOCKED for both, 2026-09-21). A /3 manifest
# must be authored against THIS to avoid model-drift; MODEL_V2 is now stale for
# both ground locomotors (its blocked sets lack 0x4).
_CURRENT_GROUND = me._frozen_model(
    {"ground-infantry": {0x2, 0x4, 0x20, 0x100},
     "ground-vehicle": {0x2, 0x4, 0x20, 0x80, 0x100}},
    {"ground-infantry": {0x1, 0x80}, "ground-vehicle": {0x1}})


def test_model_v2_now_drifts_for_both_ground_locomotors_on_a_v3_stub():
    # The 0x4 amendment made MODEL_V2 stale: a /3 (or /4) manifest pinning the
    # frozen /2 model drifts on the ground blocked sets, while a /2 manifest
    # (which carries MODEL_V2 by definition) is never checked.
    with pytest.raises(EvidenceError) as info:
        me.check_model_drift(_ManifestStub("ted-passability-manifest/3", me.MODEL_V2))
    assert info.value.error_class == "model-drift"
    assert "ground-" in str(info.value) and "blocked" in str(info.value)
    assert "Obstacle" in str(info.value)
    me.check_model_drift(_ManifestStub("ted-passability-manifest/2", me.MODEL_V2))


def test_check_model_drift_is_v3_only_and_names_the_locomotor(monkeypatch):
    drifted = me._frozen_model(
        {"ground-infantry": {0x2, 0x100}, "ground-vehicle": {0x2, 0x4, 0x20, 0x80, 0x100}},
        {"ground-infantry": {0x1, 0x80, 0x20}, "ground-vehicle": {0x1}})
    me.check_model_drift(_ManifestStub("ted-passability-manifest/3", _CURRENT_GROUND))
    me.check_model_drift(_ManifestStub("ted-passability-manifest/2", me.MODEL_V2))
    with pytest.raises(EvidenceError) as info:
        me.check_model_drift(_ManifestStub("ted-passability-manifest/3", drifted))
    assert info.value.error_class == "model-drift"
    assert "ground-infantry" in str(info.value) and "blocked" in str(info.value)
    # the live constants are what drift is measured against: amend them and
    # even the current model drifts on a /3 stub, while a /2 stub is never checked.
    monkeypatch.setitem(me.BLOCKED_BY_LOCOMOTOR, "ground-vehicle", frozenset({0x100}))
    with pytest.raises(EvidenceError):
        me.check_model_drift(_ManifestStub("ted-passability-manifest/3", _CURRENT_GROUND))
    me.check_model_drift(_ManifestStub("ted-passability-manifest/2", me.MODEL_V2))


def test_check_model_drift_with_the_hover_locomotor():
    # verification criteria (2026-09-16): a /3 manifest may pin hover; a manifest
    # authored before the amendment (MODEL_V2, two locomotors) still passes
    # because drift is measured over the locomotors the manifest names.
    with_hover = me.parse_model({     # "Legacy": the accepted pre-2026-09-22 alias for 0x4
        "blocked": {"hover": ["Steep", "Legacy", "InfantryOnly", "Impassable"]},
        "passable": {"hover": ["Clear", "Water"]}}, "manifest.model")
    me.check_model_drift(_ManifestStub("ted-passability-manifest/3", with_hover))
    me.check_model_drift(_ManifestStub("ted-passability-manifest/3", _CURRENT_GROUND))
    stale = me.parse_model({                     # the pre-rA guess: hover honours Water
        "blocked": {"hover": ["Steep", "Water", "InfantryOnly", "Impassable"]},
        "passable": {"hover": ["Clear"]}}, "manifest.model")
    with pytest.raises(EvidenceError) as info:
        me.check_model_drift(_ManifestStub("ted-passability-manifest/3", stale))
    assert info.value.error_class == "model-drift"
    assert "hover" in str(info.value) and "Water" in str(info.value)
    # the rA hover model (no Obstacle) drifts too since the 0x4 hover amendment
    pre_0x4 = me.parse_model({
        "blocked": {"hover": ["Steep", "InfantryOnly", "Impassable"]},
        "passable": {"hover": ["Clear", "Water"]}}, "manifest.model")
    with pytest.raises(EvidenceError) as info:
        me.check_model_drift(_ManifestStub("ted-passability-manifest/3", pre_0x4))
    assert "hover" in str(info.value) and "Obstacle" in str(info.value)


def test_check_model_drift_refuses_when_the_code_drops_a_locomotor(monkeypatch):
    monkeypatch.delitem(me.BLOCKED_BY_LOCOMOTOR, "ground-vehicle")
    # _CURRENT_GROUND pins the current infantry model, so infantry does NOT
    # drift and the refusal is the dropped ground-vehicle ("no longer states").
    with pytest.raises(EvidenceError) as info:
        me.check_model_drift(_ManifestStub("ted-passability-manifest/3", _CURRENT_GROUND))
    assert info.value.error_class == "model-drift"
    assert "no longer states" in str(info.value)


def test_per_column_impassable_is_not_separation():
    # every column holds an Impassable vertex, but they are staggered and a
    # 4-connected path threads between them.
    codes = _plane(8, 8, [(ix, 3) if ix % 2 == 0 else (ix, 5) for ix in range(8)])
    assert me.separates(codes, 8, 8, (0, 0), (0, 7), blocked=_INF) is False


def test_flood_fill_is_iterative_on_a_218_by_249_plane():
    # a recursive fill blows the stack here; the module uses an explicit deque.
    codes = [0x1] * (218 * 249)
    assert me.separates(codes, 218, 249, (0, 0), (217, 248), blocked=_INF) is False
    assert me.separates_8(codes, 218, 249, (0, 0), (217, 248), blocked=_INF) is False


def test_line_walk_length_and_round_parity():
    assert me.line_walk((0, 0), (3, 0)) == ((0, 0), (1, 0), (2, 0), (3, 0))
    assert me.line_walk((0, 0), (4, 4)) == ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4))
    # n = max(|dix|, |diy|); a shallow diagonal uses Python's banker's rounding
    # (design section 4 states it rather than avoiding it): k=1 gives 0.5 -> 0.
    assert me.line_walk((0, 0), (4, 2)) == ((0, 0), (1, 0), (2, 1), (3, 2), (4, 2))
    assert len(me.line_walk((10, 10), (10, 24))) == 15
    assert me.line_walk((5, 5), (5, 5)) == ((5, 5),)


def test_line_run_counts_walk_vertices_not_columns():
    codes = _band(12, 20, range(8, 13))
    walk = me.line_walk((6, 4), (6, 16))
    run = [v for v in walk if codes[v[0] * 20 + v[1]] == 0x100]
    assert len(run) == 5


def test_shortest_path_returns_world_units_not_vertex_counts():
    # a 27 x 25 diagonal path: 25 diagonal steps (20*sqrt(2)) plus 2
    # orthogonal (20) = 747.1 world units, NOT 28 vertices (design section 10).
    codes = _plane(40, 40)
    path = me.shortest_path(codes, 40, 40, (0, 0), (27, 25), blocked=_INF)
    assert path.length_units == pytest.approx(25 * 20 * math.sqrt(2) + 2 * 20, abs=0.5)
    assert round(path.length_units) == 747
    assert len(path.vertices) == 28
    assert path.vertices[0] == (0, 0) and path.vertices[-1] == (27, 25)


def test_shortest_path_forbids_corner_cutting():
    # the diagonal step (0,0)->(1,1) needs BOTH (1,0) and (0,1) passable.
    blocked = _plane(3, 3, [(1, 0), (0, 1)])
    assert me.shortest_path(blocked, 3, 3, (0, 0), (1, 1), blocked=_INF) is None
    # ADAPTATION (task-2, brief pinned length_units == 20*sqrt(2)): only
    # ONE of the two corner cells is open here, so the AND rule ("both
    # orthogonal neighbours non-0x100") still forbids the direct diagonal
    # cut -- 20*sqrt(2) is reachable only via that single disallowed step.
    # The shortest admissible path detours through the one open corner,
    # (0,0) -> (0,1) -> (1,1), two orthogonal steps of 20 each = 40.
    open_codes = _plane(3, 3, [(1, 0)])
    assert me.shortest_path(open_codes, 3, 3, (0, 0), (1, 1), blocked=_INF).length_units == \
        pytest.approx(40.0)


def test_shortest_path_returns_none_when_unreachable():
    codes = _band(8, 12, range(5, 8))
    assert me.shortest_path(codes, 8, 12, (2, 2), (2, 10), blocked=_INF) is None


def test_core_depth_clearance_and_authored_distance_are_chebyshev():
    width, height = 20, 20
    band = [(ix, iy) for ix in range(width) for iy in range(8, 13)]
    codes = _plane(width, height, band)
    authored = frozenset(ix * height + iy for ix, iy in band)
    depth = me.core_depth(authored, width, height)
    assert depth[5 * height + 10] == 3          # middle row: 3 to iy 7 or 13
    assert depth[5 * height + 9] == 2
    assert depth[5 * height + 8] == 1
    assert depth[5 * height + 7] == 0           # a non-authored vertex is a source
    clear = me.clearance(codes, width, height, blocked=_INF)
    assert clear[5 * height + 5] == 3           # iy 5: nearest 0x100 at iy 8
    assert clear[5 * height + 10] == 0
    away = me.authored_distance(authored, width, height)
    assert away[5 * height + 10] == 0
    assert away[5 * height + 5] == 3
    assert away[5 * height + 0] == 8


def test_core_depth_sources_include_pockets_so_channels_never_enter_the_core():
    # a solid 9x9 block with one non-authored pocket in the middle: the
    # pocket is a SOURCE, so its neighbours have depth 1 (design section 4).
    width = height = 15
    block = [(ix, iy) for ix in range(3, 12) for iy in range(3, 12)]
    authored = frozenset(ix * height + iy for ix, iy in block if (ix, iy) != (7, 7))
    depth = me.core_depth(authored, width, height)
    assert depth[7 * height + 7] == 0
    assert depth[7 * height + 8] == 1
    assert depth[6 * height + 6] == 1
    # ADAPTATION (task-2, brief pinned depth 1): (4, 4) is two Chebyshev
    # steps from the block's edge (ix=3/iy=3 is the outermost authored
    # ring, at depth 1; (4, 4) is the NEXT ring in) and three from the
    # pocket at (7, 7) -- every Chebyshev-1 neighbour of (4, 4) (x, y in
    # {3, 4, 5}) is still inside the 3..11 block, so depth 1 is
    # unreachable here; the nearest source is the exterior at depth 2.
    assert depth[4 * height + 4] == 2


def test_clearance_is_the_stricter_superset_field():
    # clearance measures distance to ANY promoted 0x100 (natural included);
    # authored_distance only to the authored set.
    width = height = 12
    codes = _plane(width, height, [(2, 2), (9, 9)])
    authored = frozenset({9 * height + 9})
    assert me.clearance(codes, width, height, blocked=_INF)[4 * height + 4] == 2
    assert me.authored_distance(authored, width, height)[4 * height + 4] == 5


def test_label_components_partitions_the_passable_vertices():
    codes = _band(10, 12, range(5, 8))
    components = me.label_components(codes, 10, 12, blocked=_INF)
    assert components[3 * 12 + 2] == components[7 * 12 + 0]
    assert components[3 * 12 + 2] != components[3 * 12 + 10]
    assert components[3 * 12 + 6] is None            # an Impassable vertex
    sizes = {}
    for label in components:
        if label is not None:
            sizes[label] = sizes.get(label, 0) + 1
    assert sorted(sizes.values()) == [10 * 4, 10 * 5]


def test_storage_law_tripwire_on_a_218_by_249_plane():
    # the transposed law bites only when width != height (design section 4).
    width, height = 218, 249
    codes = _plane(width, height, [(100, 200)])
    assert codes[100 * height + 200] == 0x100
    assert codes[200 * height + 100] == 0x1
    clear = me.clearance(codes, width, height, blocked=_INF)
    assert clear[100 * height + 200] == 0
    assert clear[103 * height + 200] == 3
    assert clear[100 * height + 203] == 3
    walk = me.line_walk((90, 200), (110, 200))
    assert (100, 200) in walk and len(walk) == 21


def test_region_samples_matches_the_shipped_kernel_rasterizer():
    # design section 4 says the obstacle region is evaluated "as the
    # recomputed plane's kernel evaluates them"; the shipped rasterizer is
    # INCLUSIVE on the circle radius (ted_sculpt.rasterize_region:199), and a
    # vertex sits exactly on r = 800 (480^2 + 640^2 = 800^2).
    from eaw_formats import ted_sculpt, ted_terrain as tt
    from eaw_formats.ted_format import parse as ted_parse
    raw = fx.movement_map(80, 80)
    hgrid = tt.read_height_grid(ted_parse(raw))
    region = ted_sculpt.CircleRegion(x=40 * 20.0, y=40 * 20.0, radius=800.0)
    assert me.region_samples(hgrid, region) == ted_sculpt.rasterize_region(hgrid, region)
    assert (40 + 32) * 80 + (40 + 24) in me.region_samples(hgrid, region)


def test_region_samples_are_row_major_on_a_non_square_grid():
    # every other index in this module is storage order (ix*height+iy); this
    # function alone returns ted_sculpt.rasterize_region's row-major
    # (iy*width+ix) convention, and a square grid can't distinguish the two.
    # width != height here so the conventions produce disjoint index sets.
    from eaw_formats import ted_sculpt, ted_terrain as tt
    from eaw_formats.ted_format import parse as ted_parse
    width, height = 30, 44
    raw = fx.movement_map(width, height)
    hgrid = tt.read_height_grid(ted_parse(raw))
    region = ted_sculpt.RectRegion(x_min=200.0, x_max=240.0, y_min=100.0, y_max=140.0)
    expected_vertices = [(ix, iy) for ix in (10, 11, 12) for iy in (5, 6, 7)]
    row_major = frozenset(iy * width + ix for ix, iy in expected_vertices)
    storage_order = frozenset(ix * height + iy for ix, iy in expected_vertices)
    result = me.region_samples(hgrid, region)
    assert sorted(result) == sorted(row_major)
    assert result != storage_order


def test_read_playable_rect_rounds_inward():
    raw = fx.movement_map(40, 30)
    rect = me.read_playable_rect(raw, "map")
    assert (rect.ix_min, rect.ix_max, rect.iy_min, rect.iy_max) == (1, 38, 1, 28)
    # a non-multiple corner rounds INWARD on both ends.
    raw = fx.movement_map(40, 30, bounds=fx.land_bounds((25.0, 25.0, 0.0),
                                                        (755.0, 555.0, 0.0)))
    rect = me.read_playable_rect(raw, "map")
    assert (rect.ix_min, rect.ix_max, rect.iy_min, rect.iy_max) == (2, 37, 2, 27)


def test_read_playable_rect_refuses_a_space_header():
    raw = fx.land_map(kind=2, grid=fx.height_grid(4, 4),
                      extra_terrain=fx.passability_chunk([1] * 16) + fx.land_bounds())
    with pytest.raises(EvidenceError) as info:
        me.read_playable_rect(raw, "map")
    assert info.value.error_class == "movement-map-kind"


def test_read_playable_rect_refuses_a_structurally_ambiguous_header():
    # two c:0 headers: header_kind raises PopulateRefusal, which must surface
    # as movement-map-kind, never as a traceback (design section 10).
    raw = fx.file(fx.kind_header(1), fx.kind_header(1),
                  fx.chunk(0x01, fx.height_grid(4, 4) + fx.passability_chunk([1] * 16)
                           + fx.land_bounds(), container_bit=True))
    with pytest.raises(EvidenceError) as info:
        me.read_playable_rect(raw, "map")
    assert info.value.error_class == "movement-map-kind"


@pytest.mark.parametrize("bounds, error_class", [
    (b"", "movement-playable-missing"),
    (fx.chunk(0x103, fx.mini(0x05, fx._f32x3((20.0, 20.0, 0.0)))),
     "movement-playable-missing"),
    (fx.land_bounds() + fx.land_bounds((40.0, 40.0, 0.0), (700.0, 500.0, 0.0)),
     "movement-playable-ambiguous"),
])
def test_read_playable_rect_refusals(bounds, error_class):
    raw = fx.land_map(grid=fx.height_grid(40, 30,
                                          cells=[(0xDD << 24) | i for i in range(1200)]),
                      extra_terrain=fx.passability_chunk([1] * 1200) + bounds)
    with pytest.raises(EvidenceError) as info:
        me.read_playable_rect(raw, "map")
    assert info.value.error_class == error_class


def test_marks_artifact_is_pure_and_agrees_with_the_fixture_reference(tmp_path):
    manifest, _doc = _manifest(tmp_path)
    _mp, _a, maps_dir, _d = passability_movement_docs(tmp_path / "again")
    raw = (maps_dir / "mapa.ted").read_bytes()
    calibration = next(c for c in manifest.calibrations
                       if c.pristine_sha256 == hashlib.sha256(raw).hexdigest())
    stamped = me.marks_artifact(raw, calibration)
    assert hashlib.sha256(stamped).hexdigest() == calibration.marks_artifact_sha256
    assert stamped == fx._movement_marks_artifact(raw, calibration.marks, calibration.half)
    assert me.marks_artifact(raw, calibration) == stamped     # pure
    assert len(stamped) == len(raw) and stamped != raw
    # only the c:1/c:10A payload moved.
    from eaw_formats import ted_passability as tp, ted_terrain as tt
    from eaw_formats.ted_format import parse as ted_parse
    before, after = ted_parse(raw), ted_parse(stamped)
    assert (tt.read_height_grid(after).cells_u32
            == tt.read_height_grid(before).cells_u32)
    pgrid = tp.read_passability_grid(after, tt.read_height_grid(after))
    for ix, iy in calibration.marks:
        assert pgrid.codes[ix * pgrid.height + iy] == 0x100
        assert pgrid.codes[(ix + 3) * pgrid.height + iy] == 0x1     # half = 2


def test_marks_artifact_converts_refusals_into_calibration_artifact_mismatch(tmp_path):
    manifest, _doc = _manifest(tmp_path)
    calibration = manifest.calibrations[0]
    with pytest.raises(EvidenceError) as info:
        me.marks_artifact(b"not a ted file", calibration)
    assert info.value.error_class == "calibration-artifact-mismatch"
    # a mark whose square runs off the plane is the same class, not IndexError.
    off_grid = me.Calibration(calibration.pristine_sha256, calibration.half,
                              ((1, 1),) + calibration.marks[1:],
                              calibration.marks_artifact_sha256,
                              calibration.residual_tolerance_px,
                              calibration.hidden_margin_px, calibration.screen,
                              calibration.nominal_fit)
    _mp, _a, maps_dir, _d = passability_movement_docs(tmp_path / "b")
    with pytest.raises(EvidenceError) as info:
        me.marks_artifact((maps_dir / "mapa.ted").read_bytes(), off_grid)
    assert info.value.error_class == "calibration-artifact-mismatch"


# --- movement_precheck (design section 4) ----------------------------------

def _precheck_inputs(tmp_path, **kw):
    """(manifest, {run_id: (run, pristine_bytes, staged_bytes, changed,
    calibration)}) for the synthetic /2 fixture, with every staged plane
    produced by the SHIPPED T2 precheck (design section 4: the movement
    precheck never recomputes the promoted plane)."""
    staged_bounds = kw.pop("staged_bounds", None)
    manifest_path, _archive, maps_dir, doc = passability_movement_docs(tmp_path, **kw)
    manifest = pe.parse_manifest(json.loads(manifest_path.read_bytes()))
    calibration_by_sha = {c.pristine_sha256: c for c in manifest.calibrations}
    rows = {}
    for run in manifest.runs:
        raw = (tmp_path / next(r["source_path"] for r in doc["runs"]
                               if r["run_id"] == run.run_id)).read_bytes()
        plan_bytes = base64.b64decode(run.plan_json_base64)
        precheck = pe.t2_precheck(run, raw, plan_bytes)
        rows[run.run_id] = (run, raw, precheck.staged_bytes, precheck.changed_samples,
                            calibration_by_sha[run.pristine_sha256])
    if staged_bounds is not None:
        # Rebuild run A's staged bytes with a DIFFERENT c:103 around the SAME
        # promoted plane: the playable-drift tripwire (design section 4's last
        # precheck rule). The map exists only in memory.
        run, raw, staged, changed, calibration = rows["syn-barrier"]
        drifted = fx.movement_map(
            run.width, run.height,
            codes=list(me._plane_codes(staged, "staged_bounds")),
            bounds=staged_bounds)
        rows["syn-barrier"] = (run, raw, drifted, changed, calibration)
    return manifest, rows


def _run_precheck(tmp_path, run_id, **kw):
    manifest, rows = _precheck_inputs(tmp_path, **kw)
    return me.movement_precheck(*rows[run_id], model=manifest.model)


def _refuses_precheck(tmp_path, run_id, error_class, **kw):
    with pytest.raises(EvidenceError) as info:
        _run_precheck(tmp_path, run_id, **kw)
    assert info.value.error_class == error_class, str(info.value)
    return info.value


def test_the_movement_plane_is_the_t2_prechecks_own_staged_bytes(tmp_path):
    _manifest_obj, rows = _precheck_inputs(tmp_path)
    run, raw, staged, changed, _cal = rows["syn-barrier"]
    assert hashlib.sha256(staged).hexdigest() == run.expected_staged_sha256
    precheck = pe.t2_precheck(run, raw, base64.b64decode(run.plan_json_base64))
    assert hashlib.sha256(precheck.staged_bytes).hexdigest() == \
        precheck.computed_staged_sha256


def test_movement_precheck_reproduces_the_fixture_geometry(tmp_path):
    """Every pinned count of the three synthetic rows, recomputed. Fixture
    scale: the REAL rows pin 11/40/51 line runs, 19/29 core runs, 955
    approach units and 747/1969/2682-scale path lengths (design section 7);
    those are exercised by --verify-only on the local /2 manifest (verification criteria)."""
    _manifest_obj, rows = _precheck_inputs(tmp_path)
    barrier, _fields = me.movement_precheck(*rows["syn-barrier"],
                                            model=_manifest_obj.model)
    assert barrier.cls == "barrier"
    assert (barrier.start_vertex, barrier.stage_vertex, barrier.target_vertex) == \
        ((10, 5), (10, 10), (10, 24))
    assert (barrier.line_run, barrier.max_run, barrier.authored_line_run) == (5, 5, 5)
    assert barrier.core_run is None and barrier.approach_units == 80
    assert barrier.separates_promoted is True and barrier.separates_8_promoted is True
    assert barrier.separates_pristine is False
    assert barrier.stage_units == 100 and barrier.detour_units == 280
    assert barrier.walk_pristine_codes == {"Clear": 15}
    assert barrier.corridor_pristine_codes == {"Clear": 70}   # ix 7..13 x iy 9..18
    assert barrier.pocket_vertices is None and barrier.pockets_reachable is None
    assert barrier.control_max_dev is None and barrier.promoted_max_dev is None
    assert barrier.start_component_size == 40 * 15
    assert barrier.target_component_size == 40 * 10
    assert barrier.playable == (1, 38, 1, 28)
    assert barrier.envelope_vertices == pytest.approx(1.0)

    obstacle, _f = me.movement_precheck(*rows["syn-obstacle"], model=_manifest_obj.model)
    assert obstacle.cls == "obstacle"
    assert obstacle.separates_promoted is False and obstacle.separates_pristine is False
    assert obstacle.authored_line_run >= me.LINE_RUN_MIN
    assert obstacle.core_run >= 2 * 3
    assert obstacle.approach_units is None and obstacle.corridor_pristine_codes is None
    assert obstacle.control_max_dev == pytest.approx(0.0, abs=1.0)
    assert obstacle.promoted_max_dev >= 80.0 + 20.0
    assert obstacle.pocket_vertices == 0 and obstacle.pockets_reachable == 0
    assert obstacle.target_component_size is None

    nonsquare, fields = me.movement_precheck(*rows["syn-nonsquare-obstacle"],
                                             model=_manifest_obj.model)
    assert (fields.width, fields.height) == (30, 44)          # storage-law tripwire
    assert nonsquare.pocket_vertices == 2                     # two Steep vertices
    assert nonsquare.pockets_reachable == 0                   # enclosed by the disc
    assert nonsquare.walk_pristine_codes == {"Clear": 35}


def test_movement_precheck_returns_the_fields_the_verdict_reads(tmp_path):
    _manifest_obj, rows = _precheck_inputs(tmp_path)
    precheck, fields = me.movement_precheck(*rows["syn-barrier"], model=_manifest_obj.model)
    assert (fields.width, fields.height) == (40, 30)
    assert len(fields.barrier_codes) == len(fields.control_codes) == 1200
    assert len(fields.components) == len(fields.core_depth) == len(fields.clearance) == 1200
    assert fields.authored == frozenset(ix * 30 + iy for ix in range(40)
                                        for iy in range(15, 20))
    # the (2,2) Steep vertex was CHANGED to Clear but is not authored 0x100.
    assert 2 * 30 + 2 not in fields.authored
    # authored row: barrier plane = promoted, control plane = pristine
    assert fields.code_source == "authored"
    assert fields.control_codes[2 * 30 + 2] == 0x2
    assert fields.barrier_codes[2 * 30 + 2] == 0x1
    assert fields.core_depth[10 * 30 + 17] == 3
    assert fields.clearance[precheck.target_vertex[0] * 30
                            + precheck.target_vertex[1]] == 5


@pytest.mark.parametrize("patch", [
    {"start": {"x": 210.0, "y": 100.0}},            # not a multiple of 20
    {"start": {"x": -20.0, "y": 100.0}},            # negative
    {"target": {"x": 200.0, "y": 20.0}},            # on the playable inset edge
    {"target": {"x": 200.0, "y": 320.0}},           # promoted 0x100 (band iy 16)
    {"stage": {"x": 40.0, "y": 40.0}},              # inside the changed set
])
def test_movement_endpoint_refusals(tmp_path, patch):
    _refuses_precheck(tmp_path, "syn-barrier", "movement-endpoint",
                      overrides={"syn-barrier": patch})


def test_movement_start_ball(tmp_path):
    # move the spawn one vertex from the band's face: a ball vertex on the FAR
    # side of the band is passable, unchanged, and in the WRONG component.
    # ADAPTATION (task-3): at the default 5-row band, start's ball (reach 2
    # vertices, tolerances.start 40 units) cannot punch through a 5-row
    # band from one vertex off its face -- doing so just recomputes
    # expected_stage_units (movement-geometry-mismatch) with no ball
    # violation found. Narrowing the band to its near row alone
    # (barrier_band_rows=range(15, 16)) lets the same one-vertex-off start
    # ball reach one vertex PAST the (now single-row) band into the far
    # component.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-start-ball",
                      barrier_band_rows=range(15, 16),
                      overrides={"syn-barrier": {"start": {"x": 200.0, "y": 280.0}}})


def test_movement_stage_ball_touching_the_changed_set(tmp_path):
    # stage at (10, 17) sits inside the band; (2, 2) is the only OTHER changed
    # vertex, so put the stage beside it: its ball then holds a changed vertex.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-stage-ball",
                      overrides={"syn-barrier": {"stage": {"x": 60.0, "y": 40.0},
                                                 "start": {"x": 60.0, "y": 140.0}}})


def test_movement_target_ball_on_a_barrier_row(tmp_path):
    # a barrier target ball must hold NO vertex of the start's component; a
    # target one vertex short of the band's near face holds only start-side
    # vertices, so the rule fires.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-target-ball",
                      overrides={"syn-barrier": {"target": {"x": 200.0, "y": 260.0}}})


def test_start_ball_does_not_require_in_region_pockets_to_be_reachable(tmp_path):
    # syn-nonsquare-obstacle's start ball is clean, and its two enclosed
    # pockets (pockets_reachable 0) do NOT make the start ball refuse: in-region
    # vertices are excluded from the rule (design section 4).
    precheck, _fields = _run_precheck(tmp_path, "syn-nonsquare-obstacle")
    assert precheck.pocket_vertices == 2 and precheck.pockets_reachable == 0


def test_movement_stage_near(tmp_path):
    # dist(start, stage) must be >= start + arrival + min_travel = 80 at
    # fixture scale; 60 refuses.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-stage-near",
                      overrides={"syn-barrier": {"start": {"x": 200.0, "y": 140.0}}})


def test_relocating_stage_across_the_band_fails_stage_ball_first(tmp_path):
    # a stage on the far side of the band is in the target's component.
    # "movement-stage-unreachable" checks separates(promoted, start, stage),
    # but label_components (which stage-ball reads) and separates use the
    # SAME 4-connected algorithm on the SAME plane, so relocating stage into
    # the wrong component always fails stage-ball's own "in the start's
    # promoted component" clause on stage itself first -- stage-ball runs
    # earlier (design section 4 lists balls before separation). This holds
    # for any such SAME-plane relocation on this fixture; see
    # test_movement_stage_unreachable below for a real by-name trigger (a
    # pristine wall with no hole, cleared only on the PROMOTED plane).
    _refuses_precheck(tmp_path, "syn-barrier", "movement-stage-ball",
                      overrides={"syn-barrier": {"stage": {"x": 200.0, "y": 440.0},
                                                 "target": {"x": 200.0, "y": 480.0}}})


def test_movement_stage_unreachable(tmp_path):
    # review (finding 1): ted_passability.validate_operation only
    # rejects from == code, so a plan may legally CLEAR natural 0x100 -- the
    # T2 precheck's own "paint Clear" operation (syn-barrier's op0, over ix
    # 0..5 x iy 0..16) does exactly that, and would erase six cells of row
    # 8's wall (ix 0..5, iy 8) if it were actually applied. `run` still
    # carries that op0 in its plan_json_base64, but `raw`/`staged` below are
    # HAND-BUILT directly rather than derived by running the plan against
    # pristine, so op0's overlap with row 8 never executes here -- both
    # solid, full-width, PRISTINE-only walls (rows 8 and 20, present only in
    # this hand-built raw plane) stay untouched by any plan operation IN
    # THIS TEST. But because a hand-built STAGED plane stands in for the
    # promoted one here (design section 4: the precheck never recomputes the
    # promoted plane, so nothing re-derives it from pristine + plan), row 8's
    # hole exists ONLY in this staged plane, not in pristine. That makes
    # separates(promoted, start, stage) False (a path runs through the hole)
    # while separates(pristine, start, stage) stays True (no hole there) --
    # the stage ball is clean (it sits away from both walls, in the single
    # promoted component start already occupies), so the rule reaches the
    # separation check itself and refuses on the PRISTINE plane specifically.
    # Row 20 stays solid on both planes so target -- south of it -- is
    # genuinely in a different promoted component (target-ball, which runs
    # before this check, needs that to hold).
    width, height = 40, 30

    def solid_row(codes, iy):
        for ix in range(width):
            codes[me._index(width, height, ix, iy)] = me._IMPASSABLE

    pristine_codes = [0x1] * (width * height)
    solid_row(pristine_codes, 8)
    solid_row(pristine_codes, 20)

    promoted_codes = [0x1] * (width * height)
    for ix in range(width):
        if not (15 <= ix <= 20):
            promoted_codes[me._index(width, height, ix, 8)] = me._IMPASSABLE
    solid_row(promoted_codes, 20)

    changed = frozenset(p for p in range(width * height)
                        if pristine_codes[p] != promoted_codes[p])

    _manifest_obj, rows = _precheck_inputs(
        tmp_path, overrides={"syn-barrier": {
            "start": {"x": 200.0, "y": 60.0},     # vertex (10, 3), north of both walls
            "stage": {"x": 200.0, "y": 300.0},    # vertex (10, 15), between the walls
            "target": {"x": 200.0, "y": 500.0}}}) # vertex (10, 25), south of row 20
    run, _raw, _staged, _changed, calibration = rows["syn-barrier"]
    raw = fx.movement_map(width, height, codes=pristine_codes, light=0xDD)
    staged = fx.movement_map(width, height, codes=promoted_codes, light=0xDD)
    with pytest.raises(EvidenceError) as info:
        me.movement_precheck(run, raw, staged, changed, calibration,
                             model=_manifest_obj.model)
    assert info.value.error_class == "movement-stage-unreachable", str(info.value)
    # the control plane (the pristine plane of this authored row) is named
    assert "control-plane" in str(info.value)


def test_movement_control_blocked_and_the_walk_histogram(tmp_path):
    # r13: the walk must be passable for the LOCOMOTOR on the control plane
    # (the pristine plane of an authored row; refusal renamed from
    # movement-pristine-blocked by the natural-water verification criteria).
    # A pristine InfantryOnly vertex on an infantry walk only shows in
    # walk_pristine_codes; a pristine Steep vertex refuses exactly like a
    # natural 0x100 (the 2026-09-07 dry run measured Steep blocking infantry).
    # (10, 20), past the band on the target side, is on the walk but outside
    # the confound corridor (ix 7..13 x iy 9..18), so the walk rule fires first.
    codes = [0x1] * 1200
    codes[2 * 30 + 2] = 0x2
    codes[10 * 30 + 20] = 0x80                    # InfantryOnly on the barrier walk
    precheck, _f = _run_precheck(tmp_path, "syn-barrier", map_a_codes=codes)
    assert precheck.walk_pristine_codes == {"Clear": 14, "InfantryOnly": 1}
    codes[10 * 30 + 20] = 0x2                     # natural Steep on the walk
    _refuses_precheck(tmp_path / "s", "syn-barrier", "movement-control-blocked",
                      map_a_codes=codes)
    codes[10 * 30 + 20] = 0x100                   # natural Impassable on the walk
    _refuses_precheck(tmp_path / "b", "syn-barrier", "movement-control-blocked",
                      map_a_codes=codes)


def test_the_old_pristine_blocked_spelling_is_gone_from_the_taxonomy():
    # natural-water verification criteria: the rename is total.
    import inspect
    from eaw_formats import ted_movement_evidence as module
    source = inspect.getsource(module)
    assert "movement-control-blocked" in source
    assert '"movement-pristine-blocked"' not in source


def test_walk_counts_ignore_the_blocked_set(tmp_path):
    # r13 regression guard on the SUBJECT: `walk_counts` (the function the
    # precheck calls) counts promoted 0x100 only. A hand-built walk whose
    # promoted codes hold every blocked code beside the authored band must
    # count the band alone -- a sweep that switched it to the blocked set
    # would read line_run / max_run 7 / 6 (infantry) or 8 / 8 (vehicle).
    #            index:  0    1    2     3     4      5      6      7     8
    promoted = (0x1, 0x2, 0x20, 0x2, 0x100, 0x100, 0x100, 0x80, 0x2)
    authored = frozenset({4, 5})          # index 6 is natural 0x100
    assert me.walk_counts(promoted, authored, iter(range(9)), subject=0x100) == (3, 3, 2)
    for blocked, counts in ((_INF, (7, 6)), (_VEH, (8, 8))):
        flags = [c in blocked for c in promoted]
        assert (sum(flags), me._longest_run(flags)) == counts
    # and the precheck reads it: the fixture's pins reproduce through it
    precheck, fields = _run_precheck(tmp_path, "syn-barrier")
    walk = me.line_walk(precheck.stage_vertex, precheck.target_vertex)
    indices = [v[0] * fields.height + v[1] for v in walk]
    assert me.walk_counts(fields.barrier_codes, fields.authored, indices,
                          subject=0x100) == (
        precheck.line_run, precheck.max_run, precheck.authored_line_run)


def test_movement_control_blocked_follows_the_locomotor(tmp_path):
    # r13: the same InfantryOnly walk vertex refuses a ground-vehicle row
    # (BLOCKED_BY_LOCOMOTOR adds 0x80 for vehicles).
    codes = [0x1] * 1200
    codes[2 * 30 + 2] = 0x2
    codes[10 * 30 + 20] = 0x80
    _refuses_precheck(tmp_path, "syn-barrier", "movement-control-blocked",
                      map_a_codes=codes,
                      overrides={"syn-barrier": {"unit": {"name": "Tank",
                                                          "locomotor": "ground-vehicle"}}})


def test_walk_counts_follow_the_subject_and_require_it():
    #            index:  0    1     2     3     4      5      6      7     8
    promoted = (0x1, 0x2, 0x20, 0x20, 0x100, 0x100, 0x100, 0x80, 0x20)
    assert me.walk_counts(promoted, frozenset({2, 3, 8}), range(9), subject=0x20) == (3, 2, 3)
    assert me.walk_counts(promoted, frozenset({4, 5}), range(9), subject=0x100) == (3, 3, 2)
    assert me.walk_counts(promoted, frozenset({7}), range(9), subject=0x80) == (1, 1, 1)
    with pytest.raises(TypeError):
        me.walk_counts(promoted, frozenset(), range(9))


_V3 = {"schema": "ted-passability-manifest/3"}


def test_movement_precheck_requires_the_model_keyword(tmp_path):
    _manifest, rows = _precheck_inputs(tmp_path)
    with pytest.raises(TypeError):
        me.movement_precheck(*rows["syn-barrier"])


def test_the_document_model_drives_the_precheck(tmp_path):
    # the design notes: the same /3 row under two models. MODEL_V2 blocks Water for the
    # squad -> the Water band separates; a model that lets the squad WALK
    # Water puts start and target in one component -> the target ball rule
    # refuses. The reads at the top of movement_precheck follow `model`.
    manifest, rows = _precheck_inputs(
        tmp_path, **_V3, barrier_code="Water", subjects={"syn-barrier": "Water"})
    precheck, fields = me.movement_precheck(*rows["syn-barrier"], model=manifest.model)
    assert precheck.separates_promoted and precheck.separates_8_promoted
    assert not precheck.separates_pristine
    assert fields.subject == 0x20 and fields.blocked == _CURRENT_GROUND.blocked["ground-infantry"]
    assert fields.authored and all(fields.barrier_codes[p] == 0x20 for p in fields.authored)
    assert (precheck.line_run, precheck.max_run, precheck.authored_line_run,
            precheck.approach_units) == (5, 5, 5, 80)
    water_walks = me._frozen_model(
        {"ground-infantry": {0x2, 0x100}, "ground-vehicle": {0x2, 0x20, 0x80, 0x100}},
        {"ground-infantry": {0x1, 0x80, 0x20}, "ground-vehicle": {0x1}})
    with pytest.raises(EvidenceError) as info:
        me.movement_precheck(*rows["syn-barrier"], model=water_walks)
    assert info.value.error_class == "movement-target-ball"


def test_a_0x100_band_under_subject_water_is_a_class_mismatch(tmp_path):
    info = _refuses_precheck(tmp_path, "syn-barrier", "movement-class-mismatch",
                             **_V3, subjects={"syn-barrier": "Water"})
    assert "must cross the promoted subject after the stage" in str(info)


def test_obstacle_pockets_and_occupancy_follow_the_subject(tmp_path):
    manifest, rows = _precheck_inputs(
        tmp_path, **_V3, obstacle_code="Water",
        subjects={"syn-obstacle": "Water", "syn-nonsquare-obstacle": "Water"})
    precheck, fields = me.movement_precheck(*rows["syn-nonsquare-obstacle"],
                                            model=manifest.model)
    assert fields.subject == 0x20
    assert (precheck.pocket_vertices, precheck.pockets_reachable) == (2, 0)
    assert (precheck.line_run, precheck.max_run, precheck.core_run) == (21, 21, 19)
    # the same plan under subject Impassable: _subject_regions(run, 0x100)
    # returns no regions, so pocket_vertices is 0, and the refusal comes from
    # the pinned walk-count equalities (expected_line_run pinned 21,
    # recomputed 0).
    err = _refuses_precheck(tmp_path / "b", "syn-nonsquare-obstacle", "movement-geometry-mismatch",
                             **_V3, obstacle_code="Water")
    assert "expected_line_run" in str(err)


def test_v2_precheck_is_unchanged_by_a_monkeypatched_model(tmp_path, monkeypatch):
    before = _run_precheck(tmp_path, "syn-barrier")[0]
    monkeypatch.setitem(me.BLOCKED_BY_LOCOMOTOR, "ground-infantry", frozenset({0x100}))
    monkeypatch.setitem(me.PASSABLE_BY_LOCOMOTOR, "ground-infantry", frozenset({0x1, 0x2, 0x20, 0x80}))
    after = _run_precheck(tmp_path / "again", "syn-barrier")[0]
    assert after == before


@pytest.mark.parametrize("key", [
    "expected_line_run", "expected_max_run", "expected_authored_line_run",
    "expected_stage_units", "expected_detour_units", "expected_approach_units"])
def test_pinned_counts_refuse_geometry_mismatch_when_off_by_one(tmp_path, key):
    _mp, _a, _m, doc = passability_movement_docs(tmp_path)
    value = next(r["movement"][key] for r in doc["runs"] if r["run_id"] == "syn-barrier")
    _refuses_precheck(tmp_path / key, "syn-barrier", "movement-geometry-mismatch",
                      overrides={"syn-barrier": {key: value + 1}})


def test_expected_core_run_off_by_one_refuses_geometry_mismatch(tmp_path):
    _mp, _a, _m, doc = passability_movement_docs(tmp_path)
    value = next(r["movement"]["expected_core_run"] for r in doc["runs"]
                 if r["run_id"] == "syn-obstacle")
    _refuses_precheck(tmp_path / "b", "syn-obstacle", "movement-geometry-mismatch",
                      overrides={"syn-obstacle": {"expected_core_run": value + 1}})


def test_flipping_the_separator_fails_target_ball_first(tmp_path):
    # a barrier row whose promoted plane does NOT separate, and an obstacle
    # row whose promoted plane DOES, both refuse "movement-target-ball"
    # rather than "movement-class-mismatch" here. Once target-ball has
    # validated components[target] against start_component (mandatory for it
    # to pass), separates(promoted, stage, target) is FORCED to the value
    # target-ball already required -- stage shares start's component by
    # stage-ball, so separates(promoted, stage, X) always equals
    # (components[X] != start_component). Any override that flips
    # separates_promoted therefore flips target-ball's verdict on the SAME
    # plane first, since target-ball runs earlier (design section 4 lists
    # balls before class agreement). See test_movement_class_mismatch_via_a_
    # pristine_diagonal_wall below for a real by-name trigger (a pristine-
    # only wall that separates(pristine,...) without ever landing on the
    # 8-connected walk, so the class-agreement branch itself fires).
    holed = [0x1] * 1200
    holed[2 * 30 + 2] = 0x2
    _refuses_precheck(tmp_path, "syn-barrier", "movement-target-ball",
                      barrier_band_gap=6)
    _refuses_precheck(tmp_path / "b", "syn-obstacle", "movement-target-ball",
                      obstacle_is_a_band=True)


def test_movement_class_mismatch_via_a_pristine_diagonal_wall(tmp_path):
    # review (finding 1): separates (class agreement) is 4-connected
    # while line_walk steps diagonally, so a solid PRISTINE anti-diagonal
    # wall along ix + iy == 15 separates the pristine plane (any 4-connected
    # step across the line must land exactly on it) without ever being
    # walked over by an exact-diagonal stage->target pair whose ix + iy stays
    # EVEN throughout (the wall's own ix + iy is the odd 15). map A's default
    # band (rows 15..19, full width) still separates start from a stage/
    # target pair placed above it on BOTH planes and on 8 neighbours, so
    # class agreement's only live failure is separates_pristine, which is
    # what the check message names.
    #
    # start (2, 10) sum 12, stage (2, 6) sum 8, target (22, 26) sum 48: all
    # inside the wall's corner (sum < 15) except target, which sits south of
    # the band. The exact-diagonal walk stage->target visits (2+k, 6+k) for
    # k = 0..20, sums 8, 10, ..., 48 -- always even, so it never lands on the
    # sum-15 wall and crosses the band's rows 15..19 at k = 9..13 exactly
    # like the default fixture's own walk (giving the DEFAULT line_run/
    # max_run/authored_line_run pins 5/5/5); only approach_units (226, the
    # distance from this off-axis crossing) needs a fresh pin.
    codes = [0x1] * 1200
    for ix in range(0, 16):
        iy = 15 - ix
        if 0 <= iy < 30:
            codes[ix * 30 + iy] = 0x100
    overrides = {"syn-barrier": {
        "start": {"x": 40.0, "y": 200.0},     # vertex (2, 10)
        "stage": {"x": 40.0, "y": 120.0},     # vertex (2, 6)
        "target": {"x": 440.0, "y": 520.0},   # vertex (22, 26)
        "expected_approach_units": 226}}
    info = _refuses_precheck(tmp_path, "syn-barrier", "movement-class-mismatch",
                             map_a_codes=codes, overrides=overrides)
    assert "promoted plane only" in str(info)


def test_movement_barrier_diagonal_gap(tmp_path):
    # a band with a diagonal staircase separates on 4 neighbours but not on 8.
    # review (finding 2): the staircase's hole lands on (10, 19) -- the
    # walk's own column -- which drops the recomputed line_run/max_run/
    # authored_line_run to 4 (was 5 at the plain 5-row band); under spec
    # order the walk-count equalities are now checked BEFORE class
    # agreement, so the default pin must be overridden to reach
    # movement-barrier-diagonal-gap at all.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-barrier-diagonal-gap",
                      barrier_band_diagonal_gap=6,
                      overrides={"syn-barrier": {"expected_line_run": 4,
                                                 "expected_max_run": 4,
                                                 "expected_authored_line_run": 4}})


@pytest.mark.parametrize("rows, error_class", [
    (range(15, 22), None),          # 7 rows: coverage 7 >= 4, footprint 140 > 60
    (range(15, 18), "movement-barrier-thin"),   # 3 rows: max core depth 1 < 2
])
def test_movement_barrier_thin_coverage_and_depth(tmp_path, rows, error_class):
    if error_class is None:
        # ADAPTATION (task-3): reshaping the band to 7 rows changes the
        # recomputed line_run/max_run/authored_line_run (7, was 5 at the
        # default 5-row band); the static _MOVEMENT_GEOMETRY pin must be
        # overridden to match or this trips movement-geometry-mismatch
        # before the coverage assertion below is ever reached.
        precheck, _f = _run_precheck(
            tmp_path, "syn-barrier", barrier_band_rows=rows,
            overrides={"syn-barrier": {"expected_line_run": 7, "expected_max_run": 7,
                                       "expected_authored_line_run": 7}})
        assert precheck.max_run == len(list(rows))
    else:
        # review (finding 2): a 3-row band recomputes line_run/max_run/
        # authored_line_run to 3 (was 5 at the default 5-row band;
        # approach_units is unaffected at 80, since the band's NEAR face
        # stays at row 15). Under spec order the walk-count equalities run
        # BEFORE class agreement, so the default pin must be overridden or
        # this refuses movement-geometry-mismatch instead of the intended
        # movement-barrier-thin (depth: max core depth 1 < ceil(envelope)+1 = 2).
        _refuses_precheck(
            tmp_path, "syn-barrier", error_class, barrier_band_rows=rows,
            overrides={"syn-barrier": {"expected_line_run": 3, "expected_max_run": 3,
                                       "expected_authored_line_run": 3}})


def test_movement_barrier_thin_footprint_condition(tmp_path):
    # coverage needs BOTH max_run >= 2*ceil(envelope)+2 (4 here) AND
    # max_run * (straight/n) > max_sample_step. A 3-row band at a 20-unit walk
    # step spans 60 = max_sample_step, which is NOT greater, so it refuses even
    # though a 4-row band at the same step (80 > 60) passes the footprint half.
    # The 3-row case fails the coverage floor itself (max_run 3 < 4); its
    # recomputed line_run/max_run/authored_line_run (3, was 5) must be pinned
    # too under spec order or the walk-count
    # equality (now checked before class agreement) refuses
    # movement-geometry-mismatch before the coverage clause is ever reached.
    # The 6-row pass case needs its pin overridden the same way (max_run 6,
    # was 5, and approach_units 60, was 80 -- the band's near face moves one
    # row closer to stage).
    _refuses_precheck(
        tmp_path, "syn-barrier", "movement-barrier-thin",
        barrier_band_rows=range(15, 18),
        overrides={"syn-barrier": {"expected_line_run": 3, "expected_max_run": 3,
                                   "expected_authored_line_run": 3}})
    precheck, _f = _run_precheck(
        tmp_path / "b", "syn-barrier", barrier_band_rows=range(14, 20),
        overrides={"syn-barrier": {"expected_line_run": 6, "expected_max_run": 6,
                                   "expected_authored_line_run": 6,
                                   "expected_approach_units": 60}})
    assert precheck.max_run * (20.0) > 60.0


def test_movement_barrier_thin_on_an_oblique_band(tmp_path):
    # ADAPTATION (task-3): the fixture's oblique band is anchored at the
    # walk's crossing point (10, 15), not the origin (see
    # _barrier_band_cells) -- an origin-anchored |ix - iy| <= k band passes
    # through (10, 10), the fixture's own stage vertex, so it always refuses
    # movement-endpoint before movement-barrier-thin is ever exercised. At
    # this anchor, k=1 gives only 3 vertices on the axis walk at ix 10
    # (below the coverage floor of 4), so movement-barrier-thin fires on the
    # COVERAGE clause here (see test_movement_barrier_thin_depth_clause_on_a_
    # notched_band below for the DEPTH clause in isolation).
    # review (finding 2): k=1 recomputes line_run/max_run/
    # authored_line_run to 3 (was 5) and approach_units to 60 (was 80, the
    # oblique band's near face is closer to stage); under spec order these
    # are checked before class agreement, so the default pin must be
    # overridden or this refuses movement-geometry-mismatch instead.
    _refuses_precheck(
        tmp_path, "syn-barrier", "movement-barrier-thin", barrier_band_oblique=1,
        overrides={"syn-barrier": {"expected_line_run": 3, "expected_max_run": 3,
                                   "expected_authored_line_run": 3,
                                   "expected_approach_units": 60}})


def test_movement_barrier_thin_depth_clause_on_a_notched_band(tmp_path):
    # review (finding 2, ruling): the depth clause is asserted, not
    # derived from max_run/coverage -- a band can clear BOTH the coverage
    # floor (max_run >= 2*ceil(envelope)+2 = 4) and the footprint condition
    # (max_run * step > max_sample_step, 4*20=80 > 60) while its Chebyshev
    # core depth stays shallow. A plain 4-row band (rows 15..18) alone
    # already gives max depth 2 (== ceil(envelope)+1, so it PASSES); carving
    # a landlocked 2-cell notch at (11, 16)-(11, 17) -- one column beside the
    # walk's own ix 10, boxed in by band material on all four sides so it
    # opens no crossing tunnel (separates_promoted stays True) -- puts every
    # authored walk vertex within Chebyshev 1 of a non-authored cell, capping
    # the maximum depth at 1 < 2. line_run/max_run/authored_line_run stay 4
    # (the notch never touches ix 10); approach_units stays 80 (the band's
    # near face is still row 15).
    info = _refuses_precheck(
        tmp_path, "syn-barrier", "movement-barrier-thin",
        barrier_band_rows=range(15, 19), barrier_band_notch=[(11, 16), (11, 17)],
        overrides={"syn-barrier": {"expected_line_run": 4, "expected_max_run": 4,
                                   "expected_authored_line_run": 4}})
    assert "depth" in str(info)


def test_movement_barrier_confound_by_walk_order(tmp_path):
    # a pristine Steep vertex within Chebyshev ceil(envelope)+2 = 3 of an
    # APPROACH-SIDE walk vertex refuses; one 4 away does not; and one 3 from
    # the run's FAR end only does not (the far side is outside the corridor).
    def codes_with_steep(ix, iy):
        codes = [0x1] * 1200
        codes[2 * 30 + 2] = 0x2
        codes[ix * 30 + iy] = 0x2
        return codes
    _refuses_precheck(tmp_path, "syn-barrier", "movement-barrier-confound",
                      map_a_codes=codes_with_steep(13, 14))          # Chebyshev 3
    precheck, _f = _run_precheck(tmp_path / "b", "syn-barrier",
                                 map_a_codes=codes_with_steep(14, 14))  # Chebyshev 4
    assert precheck.corridor_pristine_codes == {"Clear": 70}
    precheck, _f = _run_precheck(tmp_path / "c", "syn-barrier",
                                 map_a_codes=codes_with_steep(13, 22))  # far side
    assert precheck.corridor_pristine_codes == {"Clear": 70}
    # r13: a pristine InfantryOnly vertex inside the corridor is passable for
    # infantry and is recorded, not refused.
    codes = [0x1] * 1200
    codes[2 * 30 + 2] = 0x2
    codes[13 * 30 + 14] = 0x80
    precheck, _f = _run_precheck(tmp_path / "d", "syn-barrier", map_a_codes=codes)
    assert precheck.corridor_pristine_codes == {"Clear": 69, "InfantryOnly": 1}
    # ... but an Obstacle 0x4 vertex there was never measured passable and
    # refuses, exactly as under r12.
    codes = [0x1] * 1200
    codes[2 * 30 + 2] = 0x2
    codes[13 * 30 + 14] = 0x4
    _refuses_precheck(tmp_path / "e", "syn-barrier", "movement-barrier-confound",
                      map_a_codes=codes)


def test_movement_obstacle_core_on_a_thin_ring(tmp_path):
    # a disc of r = 70 gives an authored walk run of 7 < LINE_RUN_MIN 20.
    # review (finding 2): the smaller disc recomputes line_run/max_run/
    # authored_line_run to 7 (was 21) and core_run to 5 (was 19); under spec
    # order the walk-count equalities are checked before class agreement, so
    # the default pins must be overridden or this refuses
    # movement-geometry-mismatch instead of movement-obstacle-core.
    _refuses_precheck(
        tmp_path, "syn-obstacle", "movement-obstacle-core", obstacle_radius=70.0,
        overrides={"syn-obstacle": {"expected_line_run": 7, "expected_max_run": 7,
                                    "expected_authored_line_run": 7,
                                    "expected_core_run": 5}})


def test_movement_target_clearance(tmp_path):
    # barrier target clearance must be >= crossing_margin + ceil(arrival/20)
    # = 2 + 1 = 3; a target two vertices past the band has clearance 2.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-target-clearance",
                      overrides={"syn-barrier": {"target": {"x": 200.0, "y": 420.0}}})


def test_movement_sample_step_witness_clause(tmp_path):
    # clause (a): floor(core_units / max_sample_step) >= core_witnesses_min + 1.
    # core_units = 19 * 20 = 380 at max_sample_step 60 gives 6; raising
    # max_sample_step to 190 gives 2 < 3 and refuses.
    tolerances = dict(fx._OBSTACLE_TOLERANCES)
    tolerances["max_sample_step"] = 190.0
    _refuses_precheck(tmp_path, "syn-obstacle", "movement-sample-step",
                      overrides={"syn-obstacle": {"tolerances": tolerances}})


def test_movement_sample_step_sag_clause_on_a_small_disc(tmp_path):
    # clause (b): sag + envelope <= crossing_margin - 0.5. At fixture scale
    # envelope is 1.0 and crossing_margin 2, so sag must be <= 0.5; a small
    # disc at a large step exceeds it. r = 210 at step 60 gives sag 0.108.
    # ADAPTATION (task-3): a disc small enough to push sag past 0.5 also
    # drops authored_line_run/core_run below the movement-obstacle-core
    # floors on this fixture (LINE_RUN_MIN 20 needs a disc diameter close to
    # the default r = 210), so obstacle_radius=90 refuses
    # movement-obstacle-core before clause (b) is ever reached. Instead,
    # widen max_sample_step to 150 at the default radius (sag 0.69 > 0.5)
    # and relax core_witnesses_min to 1 so clause (a)'s witness floor
    # (floor(380 / 150) = 2 >= 2) still passes, isolating clause (b).
    tolerances = dict(fx._OBSTACLE_TOLERANCES)
    tolerances["max_sample_step"] = 150.0
    tolerances["core_witnesses_min"] = 1
    _refuses_precheck(tmp_path, "syn-obstacle", "movement-sample-step",
                      overrides={"syn-obstacle": {"tolerances": tolerances}})


def test_movement_sample_step_rect_corner_bound_and_the_pinned_real_numbers():
    # the rect-corner bound is max_sample_step / (40*sqrt(2)), a curvature
    # singularity rather than sag 0. The design notes pins: a rect row at
    # max_sample_step 200 gives 3.54 + 2.92 = 6.46 > 5.5 and REFUSES; a disc at
    # r = 800 gives sag 0.20 and at r = 500 gives 0.32, both passing at 160.
    assert me.chord_sag(None, 200.0) == pytest.approx(200.0 / (40.0 * math.sqrt(2)),
                                                      abs=0.005)
    assert me.chord_sag(None, 200.0) == pytest.approx(3.536, abs=0.005)
    assert me.chord_sag(800.0, 160.0) == pytest.approx(0.2005, abs=0.001)
    assert me.chord_sag(500.0, 160.0) == pytest.approx(0.3223, abs=0.001)
    assert me.chord_sag(None, 140.0) == pytest.approx(2.475, abs=0.005)
    assert 3.536 + 2.917 > 6 - 0.5            # refused at 200
    assert 2.475 + 2.917 <= 6 - 0.5           # admitted at 140


def test_movement_barrier_thin_depth_fires_before_authored_distance(tmp_path):
    # M45: authored_distance's multi-source BFS seeds every source at
    # distance 0 and leaves every other vertex at the -1 sentinel until
    # visited; called with an EMPTY source set every vertex would stay at
    # -1, which compares nearer than any real distance. The confound block
    # (`away = authored_distance(authored, ...)`) never actually calls it
    # that way: `authored_walk = [p for p in walk_indices if p in authored]`
    # is necessarily empty whenever `authored` itself is, so the depth
    # check ("not authored_walk or ...") raises movement-barrier-thin
    # first, on the `or`'s short-circuit, before max(...) or the confound
    # block's authored_distance call ever run. Simulate an empty authored
    # set by handing movement_precheck an empty `changed`: the real
    # promoted band is still physically present in `staged` (so separates
    # and the coverage sub-check still pass, reaching the depth check), but
    # nothing in it counts as "authored" (changed to Impassable).
    manifest, rows = _precheck_inputs(
        tmp_path, overrides={"syn-barrier": {"expected_authored_line_run": 0}})
    run, raw, staged, _changed, calibration = rows["syn-barrier"]
    with pytest.raises(EvidenceError) as info:
        me.movement_precheck(run, raw, staged, frozenset(), calibration,
                             model=manifest.model)
    assert info.value.error_class == "movement-barrier-thin", str(info.value)
    assert "depth" in str(info.value)


def test_shortest_path_is_pure_so_the_obstacle_detour_dedup_is_safe(tmp_path):
    # M57: movement_precheck computes shortest_path(promoted_codes, ...,
    # stage, target) twice on an obstacle row (once as detour_path, once as
    # promoted_path) with byte-identical arguments, since detour_plane IS
    # promoted_codes for that class. shortest_path has no global state and
    # no randomness, so two calls with the same arguments must return an
    # equal ShortestPath -- the guarantee the module relies on to reuse
    # detour_path instead of computing promoted_path again.
    _manifest_obj, rows = _precheck_inputs(tmp_path)
    precheck, fields = me.movement_precheck(*rows["syn-obstacle"], model=_manifest_obj.model)
    a = me.shortest_path(fields.barrier_codes, fields.width, fields.height,
                         precheck.stage_vertex, precheck.target_vertex,
                         blocked=fields.blocked)
    b = me.shortest_path(fields.barrier_codes, fields.width, fields.height,
                         precheck.stage_vertex, precheck.target_vertex,
                         blocked=fields.blocked)
    assert a == b and a is not None


def test_movement_path_unreachable_is_defensive(tmp_path, monkeypatch):
    # sp finds a path whenever separates is False; the module still refuses
    # rather than raising if it ever does not (design section 4).
    _manifest_obj, rows = _precheck_inputs(tmp_path)
    monkeypatch.setattr(me, "shortest_path", lambda *a, **k: None)
    with pytest.raises(EvidenceError) as info:
        me.movement_precheck(*rows["syn-barrier"], model=_manifest_obj.model)
    assert info.value.error_class == "movement-path-unreachable"


def test_movement_control_crooked_via_a_corner_cutting_wall(tmp_path):
    # review (finding 1): shortest_path forbids diagonal corner-cutting
    # (both orthogonal neighbours of a diagonal step must be clear) while
    # line_walk just rounds a straight line, so a "sandwich" of two solid
    # diagonal fences immediately either side of an exact-diagonal walk
    # blocks EVERY diagonal step through it for Dijkstra (both of the step's
    # orthogonal neighbours sit on one fence or the other) while never
    # touching a walk vertex itself (the walk sits exactly between them).
    # This needs an oblique walk long enough to also clear
    # authored_line_run >= LINE_RUN_MIN (20), which map A (40x30) cannot hold
    # on a diagonal -- an 80x80 hand-built plane (controller ruling: a
    # waiver is not accepted, a hand-built plane is admissible) gives room
    # for both the fences (ix 45..65, offset +-1 from the walk) and a
    # disc obstacle authoring the promoted walk (centre vertex (25, 25),
    # radius 16 vertices, authored_line_run/core_run 23/21, comfortably
    # clearing every obstacle-class floor at fixture-scale tolerances). The
    # fences are PRISTINE-only (promoted stays Clear there); the disc is
    # PROMOTED-only (pristine stays Clear there) -- the two never interact.
    width = height = 80
    stage_v, target_v = (10, 10), (70, 70)
    disc_centre_v, disc_radius_v = (25, 25), 16.0
    fence_ix = range(45, 66)

    plan_doc = {"operations": [
        {"op": "replace",
         "region": {"shape": "circle", "x": disc_centre_v[0] * 20.0,
                   "y": disc_centre_v[1] * 20.0, "radius": disc_radius_v * 20.0},
         "code": "Impassable", "from": "Clear"}]}
    plan_bytes = ted_sculpt_evidence.canonical_json_bytes(plan_doc)

    pristine_codes = [0x1] * (width * height)
    for ix in fence_ix:
        pristine_codes[me._index(width, height, ix, ix - 1)] = me._IMPASSABLE
        pristine_codes[me._index(width, height, ix - 1, ix)] = me._IMPASSABLE
    raw = fx.movement_map(width, height, codes=pristine_codes, light=0xDD)

    ted = _parse_ted(raw)
    hgrid = ted_terrain.read_height_grid(ted)
    plan = tp.validate_plan(plan_doc)
    region = plan.operations[0].region
    disc_indices = frozenset(tp.transpose_index(width, height, h)
                             for h in me.region_samples(hgrid, region))
    promoted_codes = [0x1] * (width * height)
    for p in disc_indices:
        promoted_codes[p] = me._IMPASSABLE
    staged = fx.movement_map(width, height, codes=promoted_codes, light=0xDD)

    changed = frozenset(p for p in range(width * height)
                        if pristine_codes[p] != promoted_codes[p])
    authored = frozenset(p for p in changed if promoted_codes[p] == me._IMPASSABLE)
    walk = me.line_walk(stage_v, target_v)
    widx = [me._index(width, height, *v) for v in walk]
    line_run = sum(1 for p in widx if promoted_codes[p] == me._IMPASSABLE)
    max_run = me._longest_run(promoted_codes[p] == me._IMPASSABLE for p in widx)
    authored_line_run = sum(1 for p in widx if p in authored)
    core = me.core_depth(authored, width, height)
    core_run = me._longest_run(core[p] >= fx._OBSTACLE_TOLERANCES["crossing_margin"]
                               for p in widx)
    assert authored_line_run >= me.LINE_RUN_MIN

    # M62: pin the real recomputed path lengths, not hand-picked 0s. This
    # test relies on "movement-control-crooked" firing before the pinned
    # stage_units/detour_units equality check even runs (design section 4
    # checks the paths' deviations before their lengths), so a hardcoded 0
    # would silently pass today for the WRONG reason -- reorder that check
    # ahead of the deviation check and this test would start failing on
    # "movement-geometry-mismatch" instead, for a value that was never
    # meant to be asserted. Computing the real lengths removes that trap.
    start_v = (5, 5)              # start (100.0, 100.0) / 20
    blocked = me.blocked_codes("ground-vehicle")
    stage_units = round(me.shortest_path(promoted_codes, width, height, start_v,
                                         stage_v, blocked=blocked).length_units)
    detour_units = round(me.shortest_path(promoted_codes, width, height, stage_v,
                                          target_v, blocked=blocked).length_units)

    calibration = me.Calibration(
        pristine_sha256=hashlib.sha256(raw).hexdigest(), half=2,
        marks=((5, 6), (30, 10), (8, 22), (20, 25)), marks_artifact_sha256="0" * 64,
        residual_tolerance_px=1.0, hidden_margin_px=4, screen=(400, 320),
        nominal_fit=me.NominalFit(sx=4.0, x0=20.0, sy=-4.0, y0=200.0))
    movement = me.Movement(
        cls="obstacle", start=(100.0, 100.0),
        stage=(stage_v[0] * 20.0, stage_v[1] * 20.0),
        target=(target_v[0] * 20.0, target_v[1] * 20.0),
        unit=me.Unit(name="syn-squad", locomotor="ground-vehicle"),
        expected_line_run=line_run, expected_max_run=max_run,
        expected_authored_line_run=authored_line_run, expected_core_run=core_run,
        expected_approach_units=None, expected_stage_units=stage_units,
        expected_detour_units=detour_units,
        tolerances=me.Tolerances(**fx._OBSTACLE_TOLERANCES),
        deadline_s=600, stage_deadline_s=600, sample_interval_s=3, squad_count=1)
    run = pe.Run(
        run_id="syn-crooked", artifact_id="x", plan_id="x", map_family="x",
        provenance="x", source_path="x", source_byte_length=len(raw),
        pristine_sha256=calibration.pristine_sha256, width=width, height=height,
        sample_count=0, plan_json_base64=base64.b64encode(plan_bytes).decode("ascii"),
        plan_sha256="0" * 64, passability_sha256="0" * 64,
        expected_operations=(), expected_counts=pe.ExpectedCounts(0, 0, 0),
        expected_codes_written=(), expected_staged_sha256="0" * 64,
        expected_promoted_sha256="0" * 64,
        t2=pe.T2(canonical_artifact_name="x", probes=(), control_probes=(),
                capture_steps=()),
        movement=movement)

    with pytest.raises(EvidenceError) as info:
        me.movement_precheck(run, raw, staged, changed, calibration, model=me.MODEL_V2)
    assert info.value.error_class == "movement-control-crooked", str(info.value)
    assert "detour_max_control" in str(info.value)


def test_movement_detour_small(tmp_path):
    # shrinking detour_min/detour_max_control leaves the promoted detour
    # below detour_min + arrival.
    tolerances = dict(fx._OBSTACLE_TOLERANCES)
    tolerances["detour_min"] = 900.0
    tolerances["detour_max_control"] = 400.0
    _refuses_precheck(tmp_path / "b", "syn-obstacle", "movement-detour-small",
                      overrides={"syn-obstacle": {"tolerances": tolerances}})


def test_movement_deadline_short(tmp_path):
    # deadline_s must be >= detour_units / SPEED_FLOOR + DEADLINE_SLACK_S;
    # the barrier row's 280 units need 26.2 s, so 24 (one interval below the
    # fixture's 27) refuses.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-deadline-short",
                      overrides={"syn-barrier": {"deadline_s": 24}})
    _refuses_precheck(tmp_path / "b", "syn-barrier", "movement-deadline-short",
                      overrides={"syn-barrier": {"stage_deadline_s": 18}})


def test_movement_playable_drift_at_both_sites(tmp_path):
    # site 1: the pristine and the recomputed staged plane disagree.
    _refuses_precheck(tmp_path, "syn-barrier", "movement-playable-drift",
                      staged_bounds=fx.land_bounds((40.0, 40.0, 0.0),
                                                    (700.0, 500.0, 0.0)))
    # site 2: the pristine and the marks map disagree (calibration recompute).
    manifest, rows = _precheck_inputs(tmp_path / "b")
    run, raw, _staged, _changed, calibration = rows["syn-barrier"]
    from eaw_formats import ted_movement_evidence as mod
    edited = fx.movement_map(40, 30, bounds=fx.land_bounds((40.0, 40.0, 0.0),
                                                           (700.0, 500.0, 0.0)))
    with pytest.raises(EvidenceError) as info:
        mod.calibration_recompute(calibration, raw, "cal",
                                  _marks_bytes_for_test=edited)
    assert info.value.error_class == "movement-playable-drift"


def test_calibration_recompute_accepts_the_two_pinned_mark_sets(tmp_path):
    manifest, rows = _precheck_inputs(tmp_path)
    for run_id in ("syn-barrier", "syn-nonsquare-obstacle"):
        _run, raw, _s, _c, calibration = rows[run_id]
        assert me.calibration_recompute(calibration, raw, "cal") == \
            calibration.marks_artifact_sha256


def test_calibration_marks_must_sit_inside_the_playable_inset(tmp_path):
    # playable is ix 1..38 inset by half + 1 = 3, so ix 4 is the first legal
    # centre; ix 3 refuses at RECOMPUTE time (parse time has no map).
    manifest, rows = _precheck_inputs(
        tmp_path, calibration_overrides={0: {"marks": [
            {"ix": 3, "iy": 6}, {"ix": 30, "iy": 10},
            {"ix": 16, "iy": 22}, {"ix": 20, "iy": 38}]}})
    _run, raw, _s, _c, calibration = rows["syn-barrier"]
    with pytest.raises(EvidenceError) as info:
        me.calibration_recompute(calibration, raw, "cal")
    assert info.value.error_class == "calibration-marks"


@pytest.mark.parametrize("impassable, error_class", [
    (8, "calibration-mark-invisible"),   # 8/25 dark -> 68% visible, below 70%
    (7, None),                           # 18/25 -> 72% visible, admitted
])
def test_calibration_mark_invisible_at_the_seventy_percent_boundary(
        tmp_path, impassable, error_class):
    # the design notes pins the 68%/72% pair: at 72% the square's ~190 dark
    # pixels clear the blob filter's 158 floor on the REAL fit; at fixture
    # scale only the fraction matters.
    codes = [0x1] * 1200
    codes[2 * 30 + 2] = 0x2
    ix, iy = fx._MAP_A_MARKS[0]
    filled = 0
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if filled < impassable:
                codes[(ix + dx) * 30 + (iy + dy)] = 0x100
                filled += 1
    manifest, rows = _precheck_inputs(tmp_path, map_a_codes=codes)
    _run, raw, _s, _c, calibration = rows["syn-barrier"]
    if error_class is None:
        assert me.calibration_recompute(calibration, raw, "cal") == \
            calibration.marks_artifact_sha256
    else:
        with pytest.raises(EvidenceError) as info:
            me.calibration_recompute(calibration, raw, "cal")
        assert info.value.error_class == error_class


def test_calibration_artifact_mismatch(tmp_path):
    manifest, rows = _precheck_inputs(
        tmp_path, calibration_overrides={0: {"marks_artifact_sha256": "0" * 64}})
    _run, raw, _s, _c, calibration = rows["syn-barrier"]
    with pytest.raises(EvidenceError) as info:
        me.calibration_recompute(calibration, raw, "cal")
    assert info.value.error_class == "calibration-artifact-mismatch"


def test_pinned_paths_are_the_three_the_hidden_checks_read(tmp_path):
    _manifest_obj, rows = _precheck_inputs(tmp_path)
    barrier, fields = me.movement_precheck(*rows["syn-barrier"], model=_manifest_obj.model)
    paths = me.pinned_paths(barrier, fields)
    assert len(paths) == 2               # start->stage (promoted), stage->target (pristine)
    obstacle, ofields = me.movement_precheck(*rows["syn-obstacle"], model=_manifest_obj.model)
    assert len(me.pinned_paths(obstacle, ofields)) == 3      # plus the promoted detour


# --- the calibration fit (design section 5) --------------------------------

def _blob(px, py, *, pixels=400, half_px=10):
    """A blob at (px, py) with the area and bbox a half = 2 mark makes on the
    fixture fit: (2*2+1)^2 * |sx*sy| = 25 * 16 = 400 px, a 20 x 20 bbox."""
    return me.Blob(px=px, py=py, pixels=pixels,
                   bbox=me.Bbox(left=round(px - half_px), top=round(py - half_px),
                                right=round(px + half_px), bottom=round(py + half_px)))


def _synthetic_blobs(calibration, fit=None, jitter=(), extra=()):
    """One blob per mark at to_pixel(fit, mark), optionally jittered, plus
    `extra` spurious blobs."""
    fit = fit or calibration.nominal_fit
    blobs = []
    for index, (ix, iy) in enumerate(calibration.marks):
        px, py = me.to_pixel(fit, ix, iy)
        dx, dy = jitter[index] if index < len(jitter) else (0.0, 0.0)
        blobs.append(_blob(px + dx, py + dy))
    return blobs + list(extra)


def _calibration(tmp_path, index=0, **overrides):
    manifest, _doc = _manifest(tmp_path, calibration_overrides=(
        {index: overrides} if overrides else None))
    return manifest.calibrations[index]


def test_to_pixel_and_to_vertex_round_trip(tmp_path):
    calibration = _calibration(tmp_path)
    fit = me.CalibrationFit(4.0, 20.0, -4.0, 200.0, 4, 0.0, ((0, 0),))
    for ix, iy in ((0, 0), (10, 24), (39, 29)):
        px, py = me.to_pixel(fit, ix, iy)
        assert me.to_vertex(fit, px, py) == pytest.approx((ix, iy))
    assert me.to_pixel(calibration.nominal_fit, 10, 24) == (60.0, 104.0)


def test_fit_recovers_the_exact_affine_from_synthetic_marks(tmp_path):
    calibration = _calibration(tmp_path)
    fit = me.fit_calibration(calibration, _synthetic_blobs(calibration))
    assert fit.matched == 4
    assert fit.sx == pytest.approx(4.0) and fit.x0 == pytest.approx(20.0)
    assert fit.sy == pytest.approx(-4.0) and fit.y0 == pytest.approx(200.0)
    assert fit.sy < 0
    assert fit.rms_px == pytest.approx(0.0, abs=1e-9)
    assert sorted(fit.assignment) == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_fit_recovers_the_real_hoth_fit_shape():
    # the Hoth fit: px = 1.782*ix + 2.4, py = 1469.2 - 1.829*iy.
    nominal = me.NominalFit(1.782, 2.4, -1.829, 1469.2)
    calibration = me.Calibration(
        "a" * 64, 4, ((32, 60), (185, 55), (36, 185), (100, 100)), "b" * 64,
        2.0, 20, (3440, 1440), nominal)
    blobs = []
    for ix, iy in calibration.marks:
        px, py = me.to_pixel(nominal, ix, iy)
        blobs.append(me.Blob(px, py, pixels=round(81 * abs(1.782 * 1.829)),
                             bbox=me.Bbox(round(px - 8), round(py - 8),
                                          round(px + 8), round(py + 8))))
    fit = me.fit_calibration(calibration, blobs)
    assert fit.matched == 4 and fit.sy < 0
    assert fit.sx == pytest.approx(1.782, abs=1e-6)
    assert fit.y0 == pytest.approx(1469.2, abs=1e-6)


def test_fit_calibration_accepts_the_designs_real_pinned_mark_sets():
    # M66 (design section 10): the REAL pinned mark sets, design sections 5
    # and 7 of the design notes
    # the recorded test results. fit_calibration and calibration_hidden_checks are
    # pure geometry over the nominal fit and the pixel positions the spec
    # itself records, so this needs no local map bytes: it asserts the
    # hidden checks pass and the fit is unambiguous for both maps, in-repo,
    # without a captured screenshot. visible_rect (38, 1107, 355, 1433) is
    # section 2's full panel (before the taskbar hides its bottom ~40 px);
    # section 7 states its margins are measured against bottom 1433.
    visible_rect = me.Bbox(left=38, top=1107, right=355, bottom=1433)
    cases = (
        ("a" * 64, ((32, 60), (185, 55), (36, 185), (100, 100), (150, 75), (70, 145)),
         me.NominalFit(sx=1.782, x0=2.4, sy=-1.829, y0=1469.2)),
        ("b" * 64, ((40, 70), (178, 66), (45, 205), (100, 120), (150, 90), (75, 170)),
         me.NominalFit(sx=1.714, x0=10.1, sy=-1.758, y0=1488.3)),
    )
    for pristine_sha, marks, nominal in cases:
        calibration = me.Calibration(
            pristine_sha256=pristine_sha, half=4, marks=marks,
            marks_artifact_sha256="c" * 64, residual_tolerance_px=2.0,
            hidden_margin_px=20, screen=(3440, 1440), nominal_fit=nominal)
        area = round(81 * abs(nominal.sx * nominal.sy))
        blobs = []
        for ix, iy in marks:
            px, py = me.to_pixel(nominal, ix, iy)
            blobs.append(me.Blob(px=px, py=py, pixels=area,
                                 bbox=me.Bbox(round(px - 8), round(py - 8),
                                             round(px + 8), round(py + 8))))
        me.calibration_hidden_checks(calibration, calibration.screen, visible_rect, "cal")
        fit = me.fit_calibration(calibration, blobs)
        assert fit.matched == 6
        assert fit.sx == pytest.approx(nominal.sx, abs=1e-6)
        assert fit.sy == pytest.approx(nominal.sy, abs=1e-6)


# The REAL pinned calibration entries of design sections 5 and 7: the two
# six-mark sets, half 4, residual 2.0, hidden margin 20, the 3440 x 1440
# session and the spike's per-map nominal fits. `_REAL_VISIBLE` is the
# measured minimap rect of section 7's captures pin.
_REAL_VISIBLE = me.Bbox(left=38, top=1107, right=355, bottom=1392)
_REAL_SCREEN = (3440, 1440)
_REAL_MARK_SETS = {
    "hoth": (((32, 60), (185, 55), (36, 185), (100, 100), (150, 75), (70, 145)),
             me.NominalFit(1.782, 2.4, -1.829, 1469.2),
             [21.4, 22.9, 23.8, 105.7, 60.0, 89.1]),
    "saleucami": (((40, 70), (178, 66), (45, 205), (100, 120), (150, 90), (75, 170)),
                  me.NominalFit(1.714, 10.1, -1.758, 1488.3),
                  [26.8, 19.7, 20.9, 114.7, 61.9, 82.4]),
}


def _real_calibration(name):
    marks, nominal, _margins = _REAL_MARK_SETS[name]
    doc = {
        "pristine_sha256": "a" * 64, "half": 4,
        "marks": [{"ix": ix, "iy": iy} for ix, iy in marks],
        "marks_artifact_sha256": "b" * 64, "residual_tolerance_px": 2.0,
        "hidden_margin_px": 20,
        "screen": {"width": _REAL_SCREEN[0], "height": _REAL_SCREEN[1]},
        "nominal_fit": {"sx": nominal.sx, "x0": nominal.x0,
                        "sy": nominal.sy, "y0": nominal.y0},
    }
    return me.parse_calibration(doc, f"calibrations[{name}]")


@pytest.mark.parametrize("name", sorted(_REAL_MARK_SETS))
def test_the_real_pinned_mark_sets_clear_the_hidden_checks_and_fit_exactly(name):
    """The synthetic fixture deliberately runs at its own 4 px/vertex scale, so
    this is the only in-repo exercise of the mark sets and nominal fits the
    attended wave will actually use (design sections 5 and 7)."""
    marks, nominal, margins = _REAL_MARK_SETS[name]
    calibration = _real_calibration(name)          # parse-time rules pass
    assert calibration.marks == marks
    # captures-time rule: every mark at least half * max(|sx|, |sy|) + 8 px
    # inside every visible_rect edge -- 15.3 px on Hoth, 15.0 on Saleucami.
    required = 4 * max(abs(nominal.sx), abs(nominal.sy)) + 8
    assert required == pytest.approx(15.3 if name == "hoth" else 15.0, abs=0.05)
    observed = [me._inset(*me.to_pixel(nominal, ix, iy), _REAL_VISIBLE)
                for ix, iy in marks]
    assert observed == pytest.approx(margins, abs=0.05)   # the spec's own pins
    assert min(observed) > required
    me.calibration_hidden_checks(calibration, _REAL_SCREEN, _REAL_VISIBLE, name)

    # blobs placed exactly at to_pixel(nominal_fit, mark) fit back to the
    # nominal scales, all six matched, with no residual and no ambiguity.
    area = round((2 * 4 + 1) ** 2 * abs(nominal.sx * nominal.sy))
    half_x, half_y = 4 * abs(nominal.sx), 4 * abs(nominal.sy)
    blobs = []
    for ix, iy in marks:
        px, py = me.to_pixel(nominal, ix, iy)
        blobs.append(me.Blob(px, py, pixels=area,
                             bbox=me.Bbox(round(px - half_x), round(py - half_y),
                                          round(px + half_x), round(py + half_y))))
    fit = me.fit_calibration(calibration, blobs)
    assert fit.matched == 6 and fit.sy < 0
    assert fit.sx == pytest.approx(nominal.sx, abs=1e-6)
    assert fit.x0 == pytest.approx(nominal.x0, abs=1e-6)
    assert fit.sy == pytest.approx(nominal.sy, abs=1e-6)
    assert fit.y0 == pytest.approx(nominal.y0, abs=1e-6)
    assert fit.rms_px == pytest.approx(0.0, abs=1e-9)
    assert sorted(fit.assignment) == [(i, i) for i in range(6)]


def test_fit_refuses_calibration_unmatched_when_a_mark_has_no_blob(tmp_path):
    calibration = _calibration(tmp_path)
    blobs = _synthetic_blobs(calibration)[:3]        # one mark hidden
    with pytest.raises(EvidenceError) as info:
        me.fit_calibration(calibration, blobs)
    assert info.value.error_class == "calibration-unmatched"


def test_fit_tolerates_jitter_within_tolerance_and_refuses_beyond_it(tmp_path):
    calibration = _calibration(tmp_path)            # residual_tolerance_px 1.0
    inside = _synthetic_blobs(calibration,
                              jitter=((0.4, -0.4), (-0.4, 0.4), (0.4, 0.4), (-0.4, -0.4)))
    fit = me.fit_calibration(calibration, inside)
    assert fit.matched == 4 and 0.0 < fit.rms_px <= calibration.residual_tolerance_px
    # ADAPTATION (task-4): a fully anti-symmetric +/-2.4 px jitter on all four
    # marks (the brief's original value) makes every 2-point anchor hypothesis
    # drift the SAME axis that carries the jitter, so the greedy match at
    # radius 3*residual_tolerance_px (3.0 px) never reaches the other two
    # marks (empirically: best matched caps at 2, giving calibration-unmatched
    # instead of calibration-residual) -- this fixture's coarse 4 px/vertex
    # scale gives the affine too much freedom to re-fit around the jitter
    # rather than absorb it as residual. Perturbing only the two marks whose
    # jitter does NOT cancel a shared axis with another mark (2 and 3, at
    # +/-1.8 px opposed) keeps all four marks within the match radius while
    # pushing the least-squares RMS to 1.208 px, ~1.21x residual_tolerance_px
    # (measured; the whole window stays in ~1.0-1.4x for jitter 1.5-2.1 px),
    # a window verified stable there (matched drops to 3 only above
    # ~2.15 px).
    beyond = _synthetic_blobs(calibration,
                              jitter=((0.0, 0.0), (0.0, 0.0), (1.8, -1.8), (-1.8, 1.8)))
    with pytest.raises(EvidenceError) as info:
        me.fit_calibration(calibration, beyond)
    assert info.value.error_class == "calibration-residual"


def test_fit_refuses_calibration_orientation_on_a_mirrored_set(tmp_path):
    calibration = _calibration(tmp_path)
    mirrored = me.NominalFit(4.0, 20.0, 4.0, 20.0)   # sy > 0: the y flip is gone
    with pytest.raises(EvidenceError) as info:
        me.fit_calibration(calibration, _synthetic_blobs(calibration, fit=mirrored))
    assert info.value.error_class == "calibration-orientation"


def test_fit_refuses_calibration_anisotropy_on_a_stretched_set(tmp_path):
    calibration = _calibration(tmp_path)
    stretched = me.NominalFit(4.8, 20.0, -4.0, 200.0)   # |sx|/|sy| = 1.2 > 1.1
    with pytest.raises(EvidenceError) as info:
        me.fit_calibration(calibration, _synthetic_blobs(calibration, fit=stretched))
    assert info.value.error_class == "calibration-anisotropy"


@pytest.mark.parametrize("factor, refuses", [(0.85, True), (0.98, False)])
def test_fit_refuses_scale_drift_beyond_two_and_a_half_percent(tmp_path, factor, refuses):
    calibration = _calibration(tmp_path)
    scaled = me.NominalFit(4.0 * factor, 20.0, -4.0 * factor, 200.0)
    blobs = _synthetic_blobs(calibration, fit=scaled)
    if refuses:
        with pytest.raises(EvidenceError) as info:
            me.fit_calibration(calibration, blobs)
        assert info.value.error_class == "calibration-scale-drift"
    else:
        fit = me.fit_calibration(calibration, blobs)
        assert fit.sx == pytest.approx(4.0 * factor)
        assert abs(fit.sx - 4.0) / 4.0 < me.SCALE_DRIFT_MAX


def test_fit_refuses_calibration_ambiguous_on_a_symmetric_pattern(tmp_path):
    # four marks on a square: swapping the two diagonals gives a DIFFERENT
    # assignment with the same matched count and a comparable RMS.
    symmetric = [{"ix": 8, "iy": 8}, {"ix": 32, "iy": 8},
                 {"ix": 8, "iy": 24}, {"ix": 32, "iy": 24}]
    calibration = _calibration(tmp_path, marks=symmetric)
    with pytest.raises(EvidenceError) as info:
        me.fit_calibration(calibration, _synthetic_blobs(calibration))
    assert info.value.error_class == "calibration-ambiguous"


def test_the_two_pinned_mark_sets_are_not_ambiguous(tmp_path):
    for index in (0, 1):
        manifest, _doc = _manifest(tmp_path / f"n{index}")
        calibration = manifest.calibrations[index]
        fit = me.fit_calibration(calibration, _synthetic_blobs(calibration))
        assert fit.matched == len(calibration.marks)


def test_fit_refuses_calibration_blob_count_above_twelve(tmp_path):
    calibration = _calibration(tmp_path)
    extra = [_blob(40.0 + 3 * i, 60.0) for i in range(9)]   # 4 + 9 = 13 survivors
    with pytest.raises(EvidenceError) as info:
        me.fit_calibration(calibration, _synthetic_blobs(calibration, extra=extra))
    assert info.value.error_class == "calibration-blob-count"


def test_spurious_blobs_are_filtered_and_do_not_disturb_the_fit(tmp_path):
    calibration = _calibration(tmp_path)
    spurious = [_blob(90.0, 150.0, pixels=12, half_px=2),      # a unit blip
                # wrong aspect: nominal aspect is |sx/sy| = 1.0, so a SQUARE
                # bbox (half_px both axes) never actually differs from it --
                # this one is deliberately non-square (41 x 81) to fail the
                # aspect filter for real.
                me.Blob(px=150.0, py=190.0, pixels=400,
                       bbox=me.Bbox(left=130, top=150, right=170, bottom=230)),
                _blob(170.0, 90.0, pixels=900, half_px=15)]    # wrong area
    assert me._filter_blobs(calibration, spurious) == []     # every spurious blob is dropped
    fit = me.fit_calibration(calibration, _synthetic_blobs(calibration, extra=spurious))
    assert fit.matched == 4
    assert fit.sx == pytest.approx(4.0) and fit.y0 == pytest.approx(200.0)


def test_fit_skips_degenerate_ordered_pairs(tmp_path):
    # two marks share an ix: the hypothesis loop must SKIP that ordered pair
    # rather than divide by zero (design section 5).
    shared_ix = [{"ix": 5, "iy": 6}, {"ix": 5, "iy": 25},
                 {"ix": 30, "iy": 10}, {"ix": 20, "iy": 38}]
    calibration = _calibration(tmp_path, marks=shared_ix)
    fit = me.fit_calibration(calibration, _synthetic_blobs(calibration))
    assert fit.matched == 4 and fit.sy < 0


# --- hidden-edge checks (design section 5, evaluated at captures time) -------

_VISIBLE = me.Bbox(left=0, top=20, right=220, bottom=260)


def test_calibration_hidden_checks_pass_on_the_pinned_mark_sets(tmp_path):
    manifest, _doc = _manifest(tmp_path)
    for calibration in manifest.calibrations:
        me.calibration_hidden_checks(calibration, (400, 320), _VISIBLE, "cal")


def test_calibration_screen_mismatch(tmp_path):
    manifest, _doc = _manifest(tmp_path)
    with pytest.raises(EvidenceError) as info:
        me.calibration_hidden_checks(manifest.calibrations[0], (1920, 1080),
                                     _VISIBLE, "cal")
    assert info.value.error_class == "calibration-screen-mismatch"


def test_calibration_mark_hidden_against_a_shrunk_visible_rect(tmp_path):
    manifest, _doc = _manifest(tmp_path)
    # the required inset is half * max(|sx|, |sy|) + 8 = 2*4 + 8 = 16 px; mark
    # (20, 25) sits at py 100, so a top edge at 90 leaves only 10 px.
    shrunk = me.Bbox(left=0, top=90, right=220, bottom=260)
    with pytest.raises(EvidenceError) as info:
        me.calibration_hidden_checks(manifest.calibrations[0], (400, 320), shrunk, "cal")
    assert info.value.error_class == "calibration-mark-hidden"


def test_endpoint_hidden_checks_pass_on_every_synthetic_row(tmp_path):
    manifest, rows = _precheck_inputs(tmp_path)
    for run in manifest.runs:
        precheck, fields = me.movement_precheck(*rows[run.run_id], model=manifest.model)
        calibration = rows[run.run_id][4]
        me.endpoint_hidden_checks(run.movement, precheck, fields, calibration,
                                  _VISIBLE, run.run_id)


def test_movement_endpoint_hidden_on_an_endpoint_and_on_a_path_vertex(tmp_path):
    manifest, rows = _precheck_inputs(tmp_path)
    run = next(r for r in manifest.runs if r.run_id == "syn-barrier")
    precheck, fields = me.movement_precheck(*rows["syn-barrier"], model=manifest.model)
    calibration = rows["syn-barrier"][4]
    # the target sits at py 104; the required margin is hidden_margin_px 20 +
    # arrival * max(|sx|, |sy|) / 20 = 20 + 4 = 24, so a top edge at 90 leaves 14.
    with pytest.raises(EvidenceError) as info:
        me.endpoint_hidden_checks(run.movement, precheck, fields, calibration,
                                  me.Bbox(0, 90, 220, 260), "row")
    assert info.value.error_class == "movement-endpoint-hidden"
    # a PATH vertex 10 px from the edge refuses even when every endpoint clears:
    # the stage-leg path runs along px 60, so a left edge at 50 leaves 10 < 20.
    with pytest.raises(EvidenceError) as info:
        me.endpoint_hidden_checks(run.movement, precheck, fields, calibration,
                                  me.Bbox(50, 20, 220, 260), "row")
    assert info.value.error_class == "movement-endpoint-hidden"


# --- the captures document (design section 7) -------------------------------

def _captures_inputs(tmp_path, *, tracks=None, patch=None, docs_kw=None, **captures_kw):
    """(manifest, captures_doc, precheck_by_run, fields_by_run,
    marks_sha_by_pristine) over the synthetic /2 fixture."""
    manifest_path, _archive, maps_dir, doc = passability_movement_docs(
        tmp_path, **(docs_kw or {}))
    manifest = pe.parse_manifest(json.loads(manifest_path.read_bytes()))
    calibration_by_sha = {c.pristine_sha256: c for c in manifest.calibrations}
    marks_sha = {}
    prechecks, fields = {}, {}
    for run in manifest.runs:
        raw = (tmp_path / next(r["source_path"] for r in doc["runs"]
                               if r["run_id"] == run.run_id)).read_bytes()
        t2 = pe.t2_precheck(run, raw, base64.b64decode(run.plan_json_base64))
        calibration = calibration_by_sha[run.pristine_sha256]
        marks_sha[run.pristine_sha256] = me.calibration_recompute(
            calibration, raw, run.run_id)
        prechecks[run.run_id], fields[run.run_id] = me.movement_precheck(
            run, raw, t2.staged_bytes, t2.changed_samples, calibration,
            model=manifest.model)
    captures = fx.movement_captures_doc(doc, marks_sha=marks_sha, tracks=tracks,
                                        patch=patch, **captures_kw)
    return manifest, captures, prechecks, fields, marks_sha


def _parse_captures(tmp_path, **kw):
    manifest, captures, prechecks, fields, marks_sha = _captures_inputs(tmp_path, **kw)
    return me.parse_captures(captures, manifest, prechecks, fields, marks_sha)


def _captures_refuses(tmp_path, error_class, **kw):
    with pytest.raises(EvidenceError) as info:
        _parse_captures(tmp_path, **kw)
    assert info.value.error_class == error_class, str(info.value)


def test_parse_captures_round_trips_the_synthetic_document(tmp_path):
    captures = _parse_captures(tmp_path)
    assert captures.schema == me.CAPTURES_SCHEMA
    assert captures.screen == (400, 320)
    assert captures.visible_rect == me.Bbox(0, 20, 220, 260)
    assert captures.park_pixel == (320, 160)
    assert len(captures.calibrations) == 2 and len(captures.rows) == 3
    row = captures.rows[0]
    assert row.run_id == "syn-barrier" and row.owner_confirmed is True
    assert row.promoted.unit == me.Unit("syn-squad", "ground-infantry")
    assert row.promoted.visible_rect == captures.visible_rect
    assert (row.promoted.deadline_s, row.promoted.stage_deadline_s,
            row.promoted.sample_interval_s) == (27, 21, 3)
    assert row.promoted.stage[0].t_s == 0.0 and row.promoted.test[0].t_s == 0.0
    assert row.promoted.test[-1].t_s >= 27 - 3
    assert row.control.slot_sha256 != row.promoted.slot_sha256


@pytest.mark.parametrize("mutate", [
    lambda d: d.__setitem__("schema", "ted-passability-movement-captures/2"),
    lambda d: d.__setitem__("extra", 1),
    lambda d: d["rows"][0].pop("owner_note"),
    lambda d: d["rows"][0]["promoted"].__setitem__("extra", 1),
    lambda d: d["rows"][0]["promoted"]["legs"].__setitem__("bonus", []),
    lambda d: d["rows"][0]["promoted"]["legs"]["test"][0].pop("hostile_pixels"),
    lambda d: d["calibrations"][0].pop("elapsed_s"),
    lambda d: d["calibrations"][0]["mark_blobs"][0].pop("bbox"),
    lambda d: d["visible_rect"].pop("left"),
    lambda d: d["park_pixel"].__setitem__("pz", 1),
])
def test_captures_schema_exact_keys_at_every_level(tmp_path, mutate):
    _captures_refuses(tmp_path, "captures-schema", patch=mutate)


def test_captures_sample_far_outside_the_screen_refuses_schema(tmp_path):
    def off_screen(d):
        d["rows"][0]["promoted"]["legs"]["test"][0]["px"] = 4e8
    _captures_refuses(tmp_path, "captures-schema", patch=off_screen)

    def outside_visible_rect(d):
        # 300 is inside the 400 px screen but outside the visible_rect's
        # right edge (220) -- that is readout-hidden's business at verdict
        # time, not a parse refusal.
        d["rows"][0]["promoted"]["legs"]["test"][0]["px"] = 300
    captures = _parse_captures(tmp_path / "b", patch=outside_visible_rect)
    assert captures.rows[0].promoted.test[0].px == 300


def test_captures_sample_non_numeric_t_s_refuses_schema(tmp_path):
    # M73: every existing t_s mutation keeps it numeric (reordering or
    # freezing values); none exercises _captures_number's own type check.
    def bad_t_s(d):
        d["rows"][0]["promoted"]["legs"]["test"][0]["t_s"] = "0.0"
    _captures_refuses(tmp_path, "captures-schema", patch=bad_t_s)


def test_captures_sample_hostile_nearest_px_parses_when_present(tmp_path):
    # M73: every fixture row's hostile_nearest_px defaults to null; nothing
    # exercised _captures_sample's non-null branch (_captures_number) at
    # the parse layer (movement_verdict's own tests build Sample objects
    # directly, bypassing parse_captures).
    def set_hostile(d):
        d["rows"][0]["promoted"]["legs"]["test"][0]["hostile_nearest_px"] = 12.5
        d["rows"][0]["promoted"]["legs"]["test"][0]["hostile_pixels"] = 6
    captures = _parse_captures(tmp_path, patch=set_hostile)
    assert captures.rows[0].promoted.test[0].hostile_nearest_px == 12.5


def test_captures_leg_samples_empty_refuses_schema(tmp_path):
    def empty_leg(d):
        d["rows"][0]["promoted"]["legs"]["test"] = []
    _captures_refuses(tmp_path, "captures-schema", patch=empty_leg)


def test_captures_leg_with_a_single_sample_parses(tmp_path):
    # M73: the "must be a non-empty array" floor is 1, not 2 -- a genuinely
    # one-sample leg (no delta to check order/cadence against) must parse.
    def one_sample(d):
        d["rows"][0]["promoted"]["legs"]["test"] = \
            d["rows"][0]["promoted"]["legs"]["test"][:1]
    captures = _parse_captures(tmp_path, patch=one_sample)
    assert len(captures.rows[0].promoted.test) == 1


def test_captures_owner_note_round_trips(tmp_path):
    # M73: only owner_note's ABSENCE was tested (schema key-completeness);
    # its VALUE never round-tripped into CapturesRow.owner_note.
    def set_note(d):
        d["rows"][0]["owner_note"] = "reviewed 2026-09-07, no hostile contact"
    captures = _parse_captures(tmp_path, patch=set_note)
    assert captures.rows[0].owner_note == "reviewed 2026-09-07, no hostile contact"


def test_captures_game_mismatch(tmp_path):
    _captures_refuses(tmp_path, "captures-game-mismatch",
                      patch=lambda d: d["game"].__setitem__(
                          "product_or_build_version", "other-build"))


@pytest.mark.parametrize("bad_value", [5, None])
def test_captures_game_launch_arguments_non_list_refuses_schema(tmp_path, bad_value):
    _captures_refuses(tmp_path, "captures-schema",
                      patch=lambda d: d["game"].__setitem__(
                          "launch_arguments", bad_value))


def test_captures_slot_mismatch_per_load_and_the_swapped_pair(tmp_path):
    _captures_refuses(tmp_path, "captures-slot-mismatch",
                      patch=lambda d: d["rows"][0]["promoted"].__setitem__(
                          "slot_sha256", "0" * 64))

    def swap(d):
        row = d["rows"][0]
        row["promoted"]["slot_sha256"], row["control"]["slot_sha256"] = (
            row["control"]["slot_sha256"], row["promoted"]["slot_sha256"])
    _captures_refuses(tmp_path / "b", "captures-slot-mismatch", patch=swap)

    def swap_calibration(d):
        entry = d["calibrations"][0]
        entry["baseline_slot_sha256"], entry["marks_slot_sha256"] = (
            entry["marks_slot_sha256"], entry["baseline_slot_sha256"])
    _captures_refuses(tmp_path / "c", "captures-slot-mismatch", patch=swap_calibration)


def test_captures_marks_slot_mismatch_alone(tmp_path):
    # M73: the swap_calibration case above corrupts BOTH baseline_slot_sha256
    # and marks_slot_sha256 at once, and the code checks baseline first, so
    # it never actually exercises the marks_slot_sha256 check on its own.
    def wrong_marks_slot(d):
        d["calibrations"][0]["marks_slot_sha256"] = "0" * 64
    _captures_refuses(tmp_path, "captures-slot-mismatch", patch=wrong_marks_slot)


def test_captures_control_slot_mismatch_alone(tmp_path):
    # M73: the existing per-load case above only corrupts "promoted"; the
    # swapped-pair case corrupts both roles at once. Isolate "control".
    def wrong_control_slot(d):
        d["rows"][0]["control"]["slot_sha256"] = "0" * 64
    _captures_refuses(tmp_path, "captures-slot-mismatch", patch=wrong_control_slot)


@pytest.mark.parametrize("mutate", [
    lambda d: d["visible_rect"].__setitem__("right", 500),      # outside screen
    lambda d: d.__setitem__("park_pixel", {"px": 100, "py": 100}),   # inside visible
    lambda d: d.__setitem__("park_pixel", {"px": 380, "py": 160}),   # 20 px from screen
    lambda d: d["rows"][0]["promoted"].__setitem__(
        "window_rect", {"left": 0, "top": 0, "right": 300, "bottom": 320}),
    lambda d: d["rows"][0]["promoted"].__setitem__(          # M73: park_pixel
        "window_rect", {"left": 0, "top": 0, "right": 340, "bottom": 320}),
        # (320, 160) stays INSIDE this window but only 20 px from its right
        # edge, below PARK_PIXEL_INSET_PX (32) -- unlike the case above,
        # where park_pixel falls fully outside the shrunk window.
])
def test_captures_visible_rect(tmp_path, mutate):
    # the fourth case leaves park_pixel (320, 160) OUTSIDE a load's window_rect.
    _captures_refuses(tmp_path, "captures-visible-rect", patch=mutate)


def test_captures_track_order(tmp_path):
    def not_increasing(d):
        samples = d["rows"][0]["promoted"]["legs"]["test"]
        samples[2]["t_s"] = samples[1]["t_s"]
    _captures_refuses(tmp_path, "captures-track-order", patch=not_increasing)

    def leg_does_not_restart(d):
        for index, sample in enumerate(d["rows"][0]["promoted"]["legs"]["test"]):
            sample["t_s"] = 30.0 + index * 3
    _captures_refuses(tmp_path / "b", "captures-track-order",
                      patch=leg_does_not_restart)


def test_captures_track_cadence_at_one_point_six_times_the_interval(tmp_path):
    def slow(d):
        samples = d["rows"][0]["control"]["legs"]["stage"]
        shift = 1.8            # 3 -> 4.8 s, a 1.6x delta
        for sample in samples[2:]:
            sample["t_s"] += shift
    _captures_refuses(tmp_path, "captures-track-cadence", patch=slow)


def test_captures_track_cadence_tolerates_one_slow_frame(tmp_path):
    def tolerated(d):
        samples = d["rows"][0]["control"]["legs"]["stage"]
        for sample in samples[2:]:
            sample["t_s"] += 1.4          # 3 -> 4.4 s, a 1.47x delta
    captures = _parse_captures(tmp_path, patch=tolerated)
    assert captures.rows[0].control.stage[2].t_s == pytest.approx(7.4)


def test_captures_track_cadence_lower_bound(tmp_path):
    # M73: only the UPPER cadence bound (1.5x) had a boundary test; pin the
    # LOWER one (0.5x sample_interval_s, here 1.5 s at interval 3) too.
    def too_fast(d):
        samples = d["rows"][0]["control"]["legs"]["stage"]
        for sample in samples[2:]:
            sample["t_s"] -= 1.6          # 3 -> 1.4 s, a 0.47x delta
    _captures_refuses(tmp_path, "captures-track-cadence", patch=too_fast)

    def at_the_lower_bound(d):
        samples = d["rows"][0]["control"]["legs"]["stage"]
        for sample in samples[2:]:
            sample["t_s"] -= 1.5          # 3 -> 1.5 s, exactly 0.5x
    captures = _parse_captures(tmp_path / "b", patch=at_the_lower_bound)
    assert captures.rows[0].control.stage[2].t_s == pytest.approx(4.5)


def test_captures_panel_drift(tmp_path):
    def two_rects(d):
        d["calibrations"][0]["marks_window_rect"] = {
            "left": 0, "top": 0, "right": 400, "bottom": 316}
    _captures_refuses(tmp_path, "captures-panel-drift", patch=two_rects)

    def load_drift(d):
        d["rows"][0]["promoted"]["window_rect"] = {
            "left": 3, "top": 0, "right": 400, "bottom": 320}     # 3 px > DRIFT_PX
    _captures_refuses(tmp_path / "b", "captures-panel-drift", patch=load_drift)

    def load_drift_within(d):
        d["rows"][0]["promoted"]["window_rect"] = {
            "left": 2, "top": 0, "right": 400, "bottom": 320}     # exactly DRIFT_PX
    captures = _parse_captures(tmp_path / "c", patch=load_drift_within)
    assert captures.rows[0].promoted.window_rect.left == 2

    def one_px_calibration_pair_drift(d):
        # M72: the CALIBRATION-pair check (baseline_window_rect vs
        # marks_window_rect within one calibration entry) uses EXACT `!=`,
        # unlike DRIFT_PX's 2 px tolerance for a load's window_rect above --
        # even a 1 px difference here still refuses.
        d["calibrations"][0]["marks_window_rect"] = {
            "left": 0, "top": 0, "right": 400, "bottom": 319}
    _captures_refuses(tmp_path / "d", "captures-panel-drift",
                      patch=one_px_calibration_pair_drift)


def test_captures_unit_mismatch(tmp_path):
    _captures_refuses(tmp_path, "captures-unit-mismatch",
                      patch=lambda d: d["rows"][0]["control"]["unit"].__setitem__(
                          "name", "some-other-squad"))
    _captures_refuses(tmp_path / "b", "captures-unit-mismatch",
                      patch=lambda d: d["rows"][0]["promoted"]["unit"].__setitem__(
                          "locomotor", "ground-vehicle"))


def test_captures_rows_must_match_the_manifest_runs(tmp_path):
    _captures_refuses(tmp_path, "captures-rows",
                      patch=lambda d: d["rows"].pop())
    _captures_refuses(tmp_path / "b", "captures-rows",
                      patch=lambda d: d["rows"][0].__setitem__("run_id", "ghost"))


def test_captures_rows_refuses_a_v1_manifest(tmp_path):
    manifest_path, _a, _m, doc = passability_movement_docs(
        tmp_path, schema="ted-passability-manifest/1")
    manifest = pe.parse_manifest(json.loads(manifest_path.read_bytes()))
    _m2, captures, prechecks, fields, marks_sha = _captures_inputs(tmp_path / "b")
    with pytest.raises(EvidenceError) as info:
        me.parse_captures(captures, manifest, prechecks, fields, marks_sha)
    assert info.value.error_class == "captures-rows"


def test_parse_captures_invokes_the_three_section_five_classes(tmp_path):
    _captures_refuses(tmp_path, "calibration-screen-mismatch",
                      screen={"width": 1920, "height": 1080},
                      patch=lambda d: d["visible_rect"].update(
                          {"left": 0, "top": 20, "right": 220, "bottom": 260}))
    _captures_refuses(tmp_path / "b", "calibration-mark-hidden",
                      visible_rect={"left": 0, "top": 90, "right": 220, "bottom": 260},
                      park_pixel={"px": 320, "py": 160})
    # ADAPTATION (task-5, arithmetic): the brief's own {left: 50, ...} shrinks
    # the LEFT edge, but every calibration mark's px sits in [40, 140] (both
    # maps share x0=20, sx=4.0 and the fixture's ix range) while
    # calibration-mark-hidden's required inset is half*axis+8 = 2*4+8 = 16 px
    # -- left=50 leaves mark (5, 6) at px 40 an inset of -10, so
    # calibration-mark-hidden fires before any row is ever reached (verified
    # by direct calls to calibration_hidden_checks/endpoint_hidden_checks).
    # Narrowing the RIGHT edge to 170 instead keeps every mark safe (max mark
    # px 140, needing right >= 156) while syn-obstacle's target vertex (px
    # 160, margin 24) needs right >= 184 and is the one that goes hidden.
    _captures_refuses(tmp_path / "c", "movement-endpoint-hidden",
                      visible_rect={"left": 0, "top": 20, "right": 170, "bottom": 260},
                      park_pixel={"px": 320, "py": 160})


# --- verdict matrix (design section 6) -------------------------------------

_VERDICT_FIT = me.CalibrationFit(sx=4.0, x0=20.0, sy=-4.0, y0=600.0,
                                 matched=4, rms_px=0.0, assignment=())
_VERDICT_VISIBLE = me.Bbox(left=0, top=0, right=200, bottom=620)
_REAL_TOLERANCES = dict(start=300.0, arrival=150.0, min_travel=100.0,
                        max_sample_step=160.0, core_witnesses_min=None,
                        crossing_margin=6, detour_min=None,
                        detour_max_control=None, crossing_run=None,
                        locality_slack=None, blip_spread_max=200.0,
                        blip_pixels_drop=0.5)


def _tolerances(**patch):
    values = dict(_REAL_TOLERANCES)
    values.update(patch)
    return me.Tolerances(**values)


def _world(width, height, authored_cells, *, natural=(), pristine_steep=(),
           pristine_infantry_only=(), pristine_legacy=(), locomotor="ground-infantry",
           cls="barrier", start=(10, 1), stage=(10, 32), target=(10, 115),
           tolerances=None, run_id="w", subject=0x100):
    """A synthetic world as (precheck, fields). `authored_cells` become
    `subject` on the promoted plane AND enter the authored set; `natural`
    become 0x100 on BOTH planes and are NOT authored; `pristine_steep` become
    0x2, `pristine_infantry_only` 0x80 and `pristine_legacy` 0x4 on the
    pristine plane only; `locomotor` picks the r13 blocked / measured-passable
    sets. `subject` is the code `authored_cells` are written as (0x100 on
    every r15 world)."""
    blocked = me.blocked_codes(locomotor)
    passable = me.passable_codes(locomotor)
    tolerances = tolerances or _tolerances(
        **({} if cls == "barrier" else dict(
            core_witnesses_min=2, detour_min=400.0, detour_max_control=200.0,
            crossing_run=6, locality_slack=200.0)))
    index = lambda ix, iy: ix * height + iy
    promoted = [0x1] * (width * height)
    pristine = [0x1] * (width * height)
    authored = set()
    for ix, iy in authored_cells:
        promoted[index(ix, iy)] = subject
        authored.add(index(ix, iy))
    for ix, iy in natural:
        promoted[index(ix, iy)] = 0x100
        pristine[index(ix, iy)] = 0x100
    for ix, iy in pristine_steep:
        pristine[index(ix, iy)] = 0x2
    for ix, iy in pristine_infantry_only:
        pristine[index(ix, iy)] = 0x80
    for ix, iy in pristine_legacy:
        pristine[index(ix, iy)] = 0x4
    authored = frozenset(authored)
    fields = me.MovementFields(
        width=width, height=height, barrier_codes=tuple(promoted),
        control_codes=tuple(pristine),
        components=me.label_components(promoted, width, height, blocked=blocked),
        core_depth=me.core_depth(authored, width, height),
        clearance=me.clearance(promoted, width, height, blocked=blocked),
        authored=authored, blocked=blocked, passable=passable, subject=subject)
    walk = me.line_walk(stage, target)
    first_blocked = next((i for i, v in enumerate(walk)
                          if promoted[index(*v)] == subject), None)
    approach = None
    if cls == "barrier" and first_blocked:
        distance = lambda a, b: math.hypot((a[0] - b[0]) * 20.0, (a[1] - b[1]) * 20.0)
        approach = round(distance(stage, target)
                         - distance(walk[first_blocked - 1], target))
    precheck = me.MovementPrecheck(
        run_id=run_id, cls=cls, start_vertex=start, stage_vertex=stage,
        target_vertex=target, separates_pristine=False,
        separates_promoted=(cls == "barrier"), separates_8_promoted=(cls == "barrier"),
        line_run=0, max_run=0, authored_line_run=0, core_run=None,
        approach_units=approach, walk_pristine_codes={}, corridor_pristine_codes=None,
        stage_units=0, detour_units=1, control_max_dev=None, promoted_max_dev=None,
        pocket_vertices=None, pockets_reachable=None, start_component_size=1,
        target_component_size=1, playable=(0, width - 1, 0, height - 1),
        envelope_vertices=3.0)
    return precheck, fields, tolerances


def _samples(vertices, *, interval=3.0, pixels=12, bbox_half=4, blob_count=1,
             hostile=None, hostile_pixels=0, times=None, fit=_VERDICT_FIT):
    out = []
    for order, vertex in enumerate(vertices):
        px, py = me.to_pixel(fit, *vertex)
        out.append(me.Sample(
            t_s=(times[order] if times is not None else order * interval),
            px=px, py=py,
            pixels=pixels[order] if isinstance(pixels, list) else pixels,
            blob_count=blob_count,
            bbox=me.Bbox(round(px - bbox_half), round(py - bbox_half),
                         round(px + bbox_half), round(py + bbox_half)),
            hostile_pixels=hostile_pixels,
            hostile_nearest_px=(hostile[order] if isinstance(hostile, list) else hostile)))
    return tuple(out)


def _load(stage_vertices, test_vertices, *, squad_lost=False, deadline=None,
          stage_deadline=None, interval=3, stage_kw=None, test_kw=None,
          visible_rect=_VERDICT_VISIBLE):
    # ADAPTATION (task-6): the brief pinned deadline=96 / stage_deadline=45 as
    # the harness defaults, but rule 3c (`track-truncated`) voids any leg whose
    # last t_s is below `deadline - sample_interval_s` without arriving -- and a
    # barrier row's promoted test leg never arrives by construction. At interval
    # 3 a 96 s window is 32 samples, while every barrier track in this matrix is
    # 15-23 samples (t_s 42-66), so the pinned defaults would have SKIPped
    # `track-truncated` on the PASS, FAIL, stopped-short and indeterminate tests
    # alike. The deadlines therefore DERIVE from the track by default (a leg
    # that filled its pinned window: last t_s == deadline - interval), and the
    # truncation test pins deadline=96 explicitly, as its comment reads.
    if deadline is None:
        deadline = interval * len(test_vertices)
    if stage_deadline is None:
        stage_deadline = interval * len(stage_vertices)
    return me.Load(
        slot_sha256="a" * 64, window_rect=me.Bbox(0, 0, 400, 640),
        squad_lost=squad_lost, unit=me.Unit("squad", "ground-infantry"),
        captures_sha256=(),
        stage=_samples(stage_vertices, interval=interval, **(stage_kw or {})),
        test=_samples(test_vertices, interval=interval, **(test_kw or {})),
        visible_rect=visible_rect, deadline_s=deadline,
        stage_deadline_s=stage_deadline, sample_interval_s=interval)


# The barrier world of the matrix: 40 x 130 vertices, a full-width AUTHORED
# band over iy 85..95 (eleven rows, exactly the shape of the spec's row 1:
# maximum core depth 6, a depth->=4 zone of five rows), start (10, 1), stage
# (10, 32), target (10, 115). approach_units is 1040, so the PASS approach
# floor is 1040 - 150 - 20*3 = 830 world units.
_BAND_ROWS = range(85, 96)
_BAND = [(ix, iy) for iy in _BAND_ROWS for ix in range(40)]


def _barrier_world(**kw):
    return _world(40, 130, _BAND, **kw)


def _stage_walk(start=(10, 1), stage=(10, 32), step=6):
    line = me.line_walk(start, stage)
    chosen = list(line[::step])
    if chosen[-1] != line[-1]:
        chosen.append(line[-1])
    return chosen


def _test_walk(stage, stop, step=4, pad=0):
    line = me.line_walk(stage, stop)
    chosen = list(line[::step])
    if chosen[-1] != line[-1]:
        chosen.append(line[-1])
    return chosen + [line[-1]] * pad


def _control_load(**kw):
    return _load(_stage_walk(), _test_walk((10, 32), (10, 115), step=6), **kw)


def _verdict(precheck, fields, tolerances, promoted, control=None):
    return me.movement_verdict(precheck, fields, _VERDICT_FIT, promoted,
                               control or _control_load(), tolerances)


# --- the component rule -----------------------------------------------------

def test_component_at_resolves_through_fields_alone():
    precheck, fields, _t = _barrier_world()
    start_component = fields.components[10 * 130 + 32]
    assert me.component_at(fields, 10.0, 32.0) == start_component
    assert me.component_at(fields, 10.4, 31.6) == start_component
    # a promoted-0x100 vertex one row inside the band: the Chebyshev-2
    # candidates are all on the start side, so it resolves to that component.
    assert me.component_at(fields, 10.0, 84.9) == start_component
    # deep inside the band there are no candidates at all.
    assert me.component_at(fields, 10.0, 90.0) is None
    # outside the grid.
    assert me.component_at(fields, -3.0, 90.0) is None
    assert me.component_at(fields, 10.0, 200.0) is None


def test_component_at_returns_none_when_candidates_span_two_components():
    # a ONE-row natural wall: the wall vertex's Chebyshev-2 candidates sit on
    # both sides, so the answer is None -- never a tie-break.
    precheck, fields, _t = _world(
        40, 40, [], natural=[(ix, 20) for ix in range(40)],
        cls="barrier", start=(10, 1), stage=(10, 10), target=(10, 30))
    assert me.component_at(fields, 10.0, 20.0) is None
    assert me.component_at(fields, 10.0, 18.0) == fields.components[10 * 40 + 18]


# --- the ordered SKIP list --------------------------------------------------

def test_skip_order_is_the_fourteen_common_reasons():
    assert me.SKIP_ORDER == (
        "squad-lost", "contact-at-band", "barrier-confounded", "track-short",
        "readout-hidden", "track-gap", "track-truncated", "blip-split",
        "squad-shrunk", "start-mismatch", "stage-no-arrival",
        "test-leg-no-motion", "readout-ambiguous", "control-no-arrival")


# M82: SKIP_ORDER is a documentary constant only -- movement_verdict's own
# if-chain is what actually decides which reason wins when several SKIP
# causes are true at once, and nothing couples the two beyond convention.
# Each test below engineers a row where two adjacent SKIP_ORDER causes are
# BOTH true and asserts the higher-ranked one wins, pinning that the code's
# real check order still matches the declared one.

def test_skip_order_squad_lost_beats_contact_at_band():
    precheck, fields, tolerances = _barrier_world()
    stop = _test_walk((10, 32), (10, 84), pad=8)
    # squad_lost=True (rule 1) alongside a hostile blip near the band
    # (rule 1b's contact-at-band condition, checked immediately after).
    promoted = _load(_stage_walk(), stop, squad_lost=True,
                     test_kw={"hostile": 20.0, "hostile_pixels": 40})
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "squad-lost"


def test_squad_lost_always_wins_before_track_truncated_is_ever_checked():
    # M82: proves the `not squad_lost` guard removed from the
    # track-truncated check (movement_verdict) was dead -- a load engineered
    # to satisfy every OTHER track-truncated condition (late, unarrived)
    # still verdicts squad-lost, because rule 1 always returns first.
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(), [(10, 32), (10, 40)], deadline=100,
                     squad_lost=True)
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "squad-lost"


def test_skip_order_track_short_beats_readout_hidden():
    precheck, fields, tolerances = _barrier_world()
    # a one-sample stage leg (track-short) whose lone sample also sits
    # outside a shrunk visible_rect (readout-hidden).
    promoted = _load(_stage_walk()[:1], _test_walk((10, 32), (10, 84), pad=8),
                     visible_rect=me.Bbox(0, 0, 50, 620))
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "track-short"


def test_skip_order_readout_hidden_beats_track_gap():
    precheck, fields, tolerances = _barrier_world()
    # a two-sample test leg whose 1940-unit jump exceeds max_sample_step
    # (track-gap), where the second sample also falls outside a shrunk
    # visible_rect (readout-hidden).
    promoted = _load(_stage_walk(), [(10, 32), (10, 129)],
                     visible_rect=me.Bbox(0, 100, 200, 620))
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "readout-hidden"


def test_skip_order_track_gap_beats_track_truncated():
    precheck, fields, tolerances = _barrier_world()
    # the same 1940-unit jump, but with the default visible_rect (so
    # readout-hidden never fires) and a deadline_s far beyond what the
    # two-sample track fills, so the leg is ALSO track-truncated
    # (unarrived, and its last t_s falls well short of deadline - interval).
    promoted = _load(_stage_walk(), [(10, 32), (10, 129)], deadline=100)
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "track-gap"


def test_barrier_pass_stopping_against_the_band():
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8))
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "pass" and verdict.reason is None
    assert verdict.cls == "barrier"
    assert verdict.promoted_summary["band_approach"] == 1
    assert verdict.promoted_summary["net_progress"] == pytest.approx(1040.0)
    # ADAPTATION (task-6, arithmetic): the brief's 121 assumed ONE engaging
    # sample. Engagement is authored_distance <= ceil(envelope) + 2 = 5, and the
    # track has two engaging nearest vertices -- (10, 84) at distance 1 and
    # (10, 80) at exactly 5 -- so the UNION of their Chebyshev-5 neighbourhoods
    # (design section 6 rule 1c) is ix 5..15 x iy 75..89 = 11 * 15 = 165
    # vertices, all pristine Clear.
    assert verdict.promoted_summary["stop_pristine_codes"] == {"Clear": 165}


def test_barrier_pass_with_the_deepest_in_band_sample_at_the_envelope_ceiling():
    # depth 3 is the deepest the envelope can read from outside (a centroid
    # lagging its front units reads a vertex or two in), so it still PASSes.
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(), _test_walk((10, 32), (10, 87), pad=8))
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "pass"
    assert max(label["band_depth"] for label in verdict.promoted_summary["labels"]
               if label["band_depth"] is not None) == 3
    assert verdict.promoted_summary["band_approach"] == 0


def test_barrier_fail_by_clause_b_on_a_watched_crossing():
    # a depth-6 in-band sample followed by a TARGET sample at clearance 3.
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(),
                     _test_walk((10, 32), (10, 84)) + [(10, 90), (10, 96), (10, 98)])
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "fail" and verdict.reason is None
    assert verdict.promoted_summary["core_run_observed"] is None


def test_barrier_fail_by_clause_a_without_a_deep_in_band_sample():
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(),
                     _test_walk((10, 32), (10, 84)) + [(10, 86), (10, 94), (10, 102)])
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "fail"


def test_barrier_clause_a_needs_the_full_crossing_margin():
    # a lone TARGET sample five vertices past the band has clearance 5 < 6, and
    # no in-band sample reaches depth 4: not a FAIL.
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(),
                     _test_walk((10, 32), (10, 84)) + [(10, 86), (10, 94), (10, 100)])
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "barrier-indeterminate"


@pytest.mark.parametrize("tail", [
    [(10, 90), (10, 92)],                 # depth 6 then depth 4, no TARGET
    [(10, 90), (10, 96)],                 # depth 6 then a TARGET at clearance 1
    [(10, 90), (10, 97)],                 # depth 6 then a TARGET at clearance 2
])
def test_barrier_indeterminate_on_a_deep_in_band_read(tail):
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(), _test_walk((10, 32), (10, 84)) + tail)
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "barrier-indeterminate"


def test_barrier_stopped_short_on_the_approach_floor_and_on_band_approach():
    precheck, fields, tolerances = _barrier_world()
    # 200 units of progress then a stall for the full window.
    stalled = _load(_stage_walk(), _test_walk((10, 32), (10, 42), pad=16))
    verdict = _verdict(precheck, fields, tolerances, stalled)
    assert verdict.outcome == "skip" and verdict.reason == "barrier-stopped-short"
    # 150 units short of the band: band_approach 8 > ceil(envelope) + 2 = 5.
    short = _load(_stage_walk(), _test_walk((10, 32), (10, 77), pad=8))
    verdict = _verdict(precheck, fields, tolerances, short)
    assert verdict.outcome == "skip" and verdict.reason == "barrier-stopped-short"
    assert verdict.promoted_summary["band_approach"] == 8
    # and the other side of that bound: a stop at band_approach exactly
    # ceil(envelope) + 2 = 5 still PASSes (960 units of net progress against
    # the 830-unit approach floor), with the ONE engaging sample the brief's
    # 121-vertex Chebyshev-5 neighbourhood assumed.
    at_bound = _load(_stage_walk(), _test_walk((10, 32), (10, 80), pad=8))
    verdict = _verdict(precheck, fields, tolerances, at_bound)
    assert verdict.outcome == "pass" and verdict.reason is None
    assert verdict.promoted_summary["band_approach"] == 5
    assert verdict.promoted_summary["stop_pristine_codes"] == {"Clear": 121}


def test_squad_lost_and_control_no_arrival_win_over_a_fail_looking_track():
    precheck, fields, tolerances = _barrier_world()
    crossing = _test_walk((10, 32), (10, 84)) + [(10, 90), (10, 96), (10, 98)]
    lost = _load(_stage_walk(), crossing, squad_lost=True)
    assert _verdict(precheck, fields, tolerances, lost).reason == "squad-lost"
    stuck_control = _load(_stage_walk(), _test_walk((10, 32), (10, 60), pad=12))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk(), crossing), control=stuck_control)
    assert verdict.outcome == "skip" and verdict.reason == "control-no-arrival"


def test_track_short_readout_hidden_and_track_gap():
    precheck, fields, tolerances = _barrier_world()
    short = _load(_stage_walk()[:1], _test_walk((10, 32), (10, 84), pad=8))
    assert _verdict(precheck, fields, tolerances, short).reason == "track-short"
    hidden = _load(_stage_walk(),
                   _test_walk((10, 32), (10, 84), pad=8),
                   visible_rect=me.Bbox(0, 0, 200, 400))
    assert _verdict(precheck, fields, tolerances, hidden).reason == "readout-hidden"
    # two samples 19 vertices (380 units) apart: interpolation is not trusted,
    # and a gap can never produce a FAIL.
    gapped = _load(_stage_walk(),
                   [(10, 32), (10, 51), (10, 84), (10, 117), (10, 115)])
    verdict = _verdict(precheck, fields, tolerances, gapped)
    assert verdict.outcome == "skip" and verdict.reason == "track-gap"


def test_track_truncated_binds_every_leg_to_its_pinned_window():
    precheck, fields, tolerances = _barrier_world()
    # last t_s 12 against deadline_s 96: a non-honouring squad is also still on
    # the start side at t = 12 s, so a shortened window is not evidence.
    truncated = _load(_stage_walk(), _test_walk((10, 32), (10, 60))[:5], deadline=96)
    verdict = _verdict(precheck, fields, tolerances, truncated)
    assert verdict.outcome == "skip" and verdict.reason == "track-truncated"
    assert truncated.test[-1].t_s == 12.0
    # an ARRIVED leg does not trip it, nor does a squad_lost load.
    arrived = _load(_stage_walk(), _test_walk((10, 32), (10, 115), step=8),
                    deadline=96)
    assert _verdict(precheck, fields, tolerances, arrived).reason != "track-truncated"
    lost = _load(_stage_walk(), _test_walk((10, 32), (10, 60))[:5], deadline=96,
                 squad_lost=True)
    assert _verdict(precheck, fields, tolerances, lost).reason == "squad-lost"


def test_blip_split_reads_the_bbox_and_not_blob_count():
    precheck, fields, tolerances = _barrier_world()
    # 20 world units per pixel / min(|sx|, |sy|) = 5: a 40 x 40 px bbox is a
    # 283-unit diagonal, above blip_spread_max 200.
    wide = _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8),
                 test_kw={"bbox_half": 20})
    assert _verdict(precheck, fields, tolerances, wide).reason == "blip-split"
    split_blobs = _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8),
                        test_kw={"blob_count": 2})
    verdict = _verdict(precheck, fields, tolerances, split_blobs)
    assert verdict.outcome == "pass"          # blob_count alone is recorded, not read


def test_blip_split_at_the_exact_blip_spread_max_boundary():
    # M82: units_per_pixel is 20 / min(|sx|, |sy|) = 5 on _VERDICT_FIT, so a
    # 24 x 32 px bbox (a 3-4-5 triangle scaled by 8: diagonal exactly 40 px)
    # reads as exactly blip_spread_max (200.0) -- the check is strict `>`,
    # so this must still PASS; one pixel over must blip-split.
    precheck, fields, tolerances = _barrier_world()
    promoted = _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8))
    s = promoted.test[0]
    at_bound = me.Sample(
        t_s=s.t_s, px=s.px, py=s.py, pixels=s.pixels, blob_count=s.blob_count,
        bbox=me.Bbox(round(s.px - 12), round(s.py - 16), round(s.px + 12), round(s.py + 16)),
        hostile_pixels=s.hostile_pixels, hostile_nearest_px=s.hostile_nearest_px)
    diagonal = math.hypot(24, 32)
    assert diagonal * 5 == pytest.approx(tolerances.blip_spread_max)
    promoted_at_bound = me.Load(
        slot_sha256=promoted.slot_sha256, window_rect=promoted.window_rect,
        squad_lost=promoted.squad_lost, unit=promoted.unit,
        captures_sha256=promoted.captures_sha256, stage=promoted.stage,
        test=(at_bound,) + promoted.test[1:], visible_rect=promoted.visible_rect,
        deadline_s=promoted.deadline_s, stage_deadline_s=promoted.stage_deadline_s,
        sample_interval_s=promoted.sample_interval_s)
    verdict = _verdict(precheck, fields, tolerances, promoted_at_bound)
    assert verdict.reason != "blip-split"

    beyond = me.Sample(
        t_s=s.t_s, px=s.px, py=s.py, pixels=s.pixels, blob_count=s.blob_count,
        bbox=me.Bbox(round(s.px - 12), round(s.py - 17), round(s.px + 12), round(s.py + 17)),
        hostile_pixels=s.hostile_pixels, hostile_nearest_px=s.hostile_nearest_px)
    promoted_beyond = me.Load(
        slot_sha256=promoted.slot_sha256, window_rect=promoted.window_rect,
        squad_lost=promoted.squad_lost, unit=promoted.unit,
        captures_sha256=promoted.captures_sha256, stage=promoted.stage,
        test=(beyond,) + promoted.test[1:], visible_rect=promoted.visible_rect,
        deadline_s=promoted.deadline_s, stage_deadline_s=promoted.stage_deadline_s,
        sample_interval_s=promoted.sample_interval_s)
    verdict = _verdict(precheck, fields, tolerances, promoted_beyond)
    assert verdict.outcome == "skip" and verdict.reason == "blip-split"


def test_squad_shrunk_needs_two_consecutive_low_samples():
    precheck, fields, tolerances = _barrier_world()
    walk = _test_walk((10, 32), (10, 84), pad=8)
    one_low = [12] * len(walk)
    one_low[4] = 5
    assert _verdict(precheck, fields, tolerances,
                    _load(_stage_walk(), walk,
                          test_kw={"pixels": one_low})).outcome == "pass"
    two_low = list(one_low)
    two_low[5] = 5
    assert _verdict(precheck, fields, tolerances,
                    _load(_stage_walk(), walk,
                          test_kw={"pixels": two_low})).reason == "squad-shrunk"


def test_start_mismatch_beats_a_fail_looking_track_and_rule_nine():
    precheck, fields, tolerances = _barrier_world()
    crossing = _test_walk((10, 32), (10, 84)) + [(10, 90), (10, 96), (10, 98)]
    # a spawn on the FAR side of the band maps into the target's component.
    far_side = _load(_stage_walk((10, 120), (10, 105), step=3), crossing)
    verdict = _verdict(precheck, fields, tolerances, far_side)
    assert verdict.outcome == "skip" and verdict.reason == "start-mismatch"
    # a first stage-leg sample deep inside the band has an EMPTY Chebyshev-2
    # candidate set: rule 6, not rule 9 (design section 6).
    # ADAPTATION (task-6): the spawn moves to (10, 80) so the first sample sits
    # 200 units from `start` -- inside the 300-unit tolerance -- and the
    # COMPONENT clause is what fires. The brief's [(10, 90), (10, 60), (10, 32)]
    # stage leg was BOTH 1780 units from the spawn (the distance clause) and a
    # 600-unit step (`track-gap`, four rules earlier).
    near_band = _barrier_world(start=(10, 80))
    in_band_spawn = _load(_stage_walk((10, 90), (10, 32), step=6), crossing)
    control = _load(_stage_walk((10, 80), (10, 32), step=6),
                    _test_walk((10, 32), (10, 115), step=6))
    verdict = _verdict(*near_band, in_band_spawn, control=control)
    assert verdict.outcome == "skip" and verdict.reason == "start-mismatch"


def test_stage_no_arrival_on_a_stationary_track():
    precheck, fields, tolerances = _barrier_world()
    stationary = _load([(10, 1)] * 12, _test_walk((10, 32), (10, 84), pad=8))
    verdict = _verdict(precheck, fields, tolerances, stationary)
    assert verdict.outcome == "skip" and verdict.reason == "stage-no-arrival"


def test_test_leg_no_motion_reads_net_progress_not_track_length():
    precheck, fields, tolerances = _barrier_world()
    # +-1 px about the stage for 32 samples: track length integrates the
    # jitter to ~320 units, net progress stays ~0 (design section 6 rule 8).
    jitter = [(10 + 0.25 * (-1) ** i, 32 + 0.25 * (-1) ** (i // 2)) for i in range(32)]
    promoted = _load(_stage_walk(), jitter)
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "test-leg-no-motion"
    assert verdict.promoted_summary["track_length"] > 100.0
    assert verdict.promoted_summary["net_progress"] < 100.0


def test_readout_ambiguous_only_for_the_cases_that_mean_it():
    # a five-row NATURAL block: a sample deep inside it has no non-0x100
    # vertex within Chebyshev 2, so it is None -- and it is NOT in-band,
    # because in-band is limited to AUTHORED vertices.
    natural_block = [(ix, iy) for iy in range(60, 65) for ix in range(40)]
    precheck, fields, tolerances = _world(
        40, 130, _BAND, natural=natural_block, cls="barrier")
    promoted = _load(_stage_walk(), _test_walk((10, 32), (10, 55)) + [(10, 62)] * 8)
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.outcome == "skip" and verdict.reason == "readout-ambiguous"
    # the SAME vertex authored instead is in-band.
    authored_block = list(_BAND) + natural_block
    precheck, fields, tolerances = _world(40, 130, authored_block, cls="barrier")
    verdict = _verdict(precheck, fields, tolerances, promoted)
    assert verdict.reason != "readout-ambiguous"
    depths = [label["band_depth"] for label in verdict.promoted_summary["labels"]]
    # ADAPTATION (task-6, arithmetic): the brief expected band_depth 2, but
    # core_depth is the Chebyshev distance to the nearest NON-authored vertex,
    # so the centre row of the five-row block (iy 60..64) is 3 from iy 59 and
    # from iy 65 -- the same law that gives the eleven-row band its depth 6.
    assert 3 in depths


def test_a_straight_crossing_fails_and_never_reads_ambiguous():
    precheck, fields, tolerances = _barrier_world()
    straight = _test_walk((10, 32), (10, 115), step=4)
    verdict = _verdict(precheck, fields, tolerances, _load(_stage_walk(), straight))
    assert verdict.outcome == "fail"


def test_contact_at_band_explains_a_stop_and_never_a_crossing():
    precheck, fields, tolerances = _barrier_world()
    stop = _test_walk((10, 32), (10, 84), pad=8)
    # 20 px -> 100 world units, inside blip_spread_max 200.
    near = _load(_stage_walk(), stop, test_kw={"hostile": 20.0, "hostile_pixels": 40})
    verdict = _verdict(precheck, fields, tolerances, near)
    assert verdict.outcome == "skip" and verdict.reason == "contact-at-band"
    # null throughout: PASS.
    assert _verdict(precheck, fields, tolerances,
                    _load(_stage_walk(), stop)).outcome == "pass"
    # 400 world units away (80 px) does not trip it.
    far = _load(_stage_walk(), stop, test_kw={"hostile": 80.0, "hostile_pixels": 40})
    assert _verdict(precheck, fields, tolerances, far).outcome == "pass"
    # a WATCHED crossing with hostiles beside it is a FAIL, not a SKIP.
    crossing = _test_walk((10, 32), (10, 84)) + [(10, 90), (10, 96), (10, 98)]
    hostile_crossing = _load(_stage_walk(), crossing,
                             test_kw={"hostile": 20.0, "hostile_pixels": 40})
    assert _verdict(precheck, fields, tolerances, hostile_crossing).outcome == "fail"


@pytest.mark.parametrize("steep_offset, confounded", [(3, True), (5, True), (6, False)])
def test_barrier_confounded_at_the_five_versus_six_boundary(steep_offset, confounded):
    # a pristine Steep vertex within Chebyshev ceil(envelope) + 2 = 5 of a
    # band-engaging sample's nearest vertex explains the stop away.
    precheck, fields, tolerances = _barrier_world(
        pristine_steep=[(10 + steep_offset, 84)])
    promoted = _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8))
    verdict = _verdict(precheck, fields, tolerances, promoted)
    if confounded:
        assert verdict.outcome == "skip" and verdict.reason == "barrier-confounded"
        assert "Steep" in verdict.promoted_summary["stop_pristine_codes"]
    else:
        assert verdict.outcome == "pass"
        assert verdict.promoted_summary["stop_pristine_codes"] == {"Clear": 165}


def test_barrier_confounded_reads_the_measured_passable_set():
    # r13 rule 1c, the one PASS-easing change of the amendment: a pristine
    # InfantryOnly vertex beside the stop cannot have stopped an INFANTRY
    # squad (measured 2026-09-07), so the row PASSes and the histogram
    # records it; the same world SKIPs for a vehicle, and an Obstacle 0x4 vertex
    # (measured BLOCKED for both ground locomotors, 2026-09-21, so never in a
    # passable set) still confounds either locomotor: a natural 0x4 beside a
    # stop can explain the stop, exactly as natural Water can.
    stop = _test_walk((10, 32), (10, 84), pad=8)
    precheck, fields, tolerances = _barrier_world(pristine_infantry_only=[(12, 84)])
    verdict = _verdict(precheck, fields, tolerances, _load(_stage_walk(), stop))
    assert verdict.outcome == "pass"
    assert verdict.promoted_summary["stop_pristine_codes"] == {
        "Clear": 164, "InfantryOnly": 1}
    precheck, fields, tolerances = _barrier_world(
        pristine_infantry_only=[(12, 84)], locomotor="ground-vehicle")
    verdict = _verdict(precheck, fields, tolerances, _load(_stage_walk(), stop))
    assert verdict.outcome == "skip" and verdict.reason == "barrier-confounded"
    for locomotor in ("ground-infantry", "ground-vehicle"):
        precheck, fields, tolerances = _barrier_world(
            pristine_legacy=[(12, 84)], locomotor=locomotor)
        verdict = _verdict(precheck, fields, tolerances, _load(_stage_walk(), stop))
        assert verdict.outcome == "skip" and verdict.reason == "barrier-confounded"
        assert "0x4" in str(verdict.promoted_summary["stop_pristine_codes"])


def test_vehicle_water_row_verdicts_read_the_authored_set():
    # the design notes: movement_verdict end to end on a ground-vehicle Water row --
    # PASS on the honouring stall, FAIL on a watched crossing, and
    # barrier-confounded on a pristine 0x80 beside the stop (the vehicle was
    # never measured to cross InfantryOnly).
    stall = _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8))
    precheck, fields, tolerances = _barrier_world(locomotor="ground-vehicle", subject=0x20)
    assert fields.subject == 0x20
    assert all(fields.barrier_codes[p] == 0x20 for p in fields.authored)
    assert _verdict(precheck, fields, tolerances, stall).outcome == "pass"
    crossing = _load(_stage_walk(),
                     _test_walk((10, 32), (10, 84)) + [(10, 90), (10, 96), (10, 98)])
    assert _verdict(precheck, fields, tolerances, crossing).outcome == "fail"
    precheck, fields, tolerances = _barrier_world(
        locomotor="ground-vehicle", subject=0x20, pristine_infantry_only=[(12, 84)])
    verdict = _verdict(precheck, fields, tolerances, stall)
    assert verdict.outcome == "skip" and verdict.reason == "barrier-confounded"


def test_component_at_follows_the_locomotor():
    # a promoted InfantryOnly patch is in the start's component for infantry
    # and unmapped (None: no passable vertex within Chebyshev 2 of its centre)
    # for a vehicle.
    patch = [(ix, iy) for ix in range(8, 13) for iy in range(10, 15)]
    worlds = {}
    for locomotor in ("ground-infantry", "ground-vehicle"):
        precheck, fields, _t = _barrier_world(locomotor=locomotor)
        promoted = list(fields.barrier_codes)
        for ix, iy in patch:
            promoted[ix * fields.height + iy] = 0x80
        blocked = me.blocked_codes(locomotor)
        worlds[locomotor] = me.MovementFields(
            width=fields.width, height=fields.height, barrier_codes=tuple(promoted),
            control_codes=fields.control_codes,
            components=me.label_components(promoted, fields.width, fields.height,
                                           blocked=blocked),
            core_depth=fields.core_depth,
            clearance=me.clearance(promoted, fields.width, fields.height, blocked=blocked),
            authored=fields.authored, blocked=blocked, passable=me.passable_codes(locomotor))
    infantry = worlds["ground-infantry"]
    start = infantry.components[10 * infantry.height + 1]
    assert me.component_at(infantry, 10.0, 12.0) == start
    assert me.component_at(worlds["ground-vehicle"], 10.0, 12.0) is None


def test_barrier_confounded_never_explains_away_a_crossing():
    precheck, fields, tolerances = _barrier_world(pristine_steep=[(12, 84)])
    crossing = _test_walk((10, 32), (10, 84)) + [(10, 90), (10, 96), (10, 98)]
    verdict = _verdict(precheck, fields, tolerances, _load(_stage_walk(), crossing))
    assert verdict.outcome == "fail"


# --- the obstacle world -----------------------------------------------------

_DISC_CENTRE = (20, 40)
_DISC_R2 = 10.5 ** 2


def _disc_cells(centre=_DISC_CENTRE, r2=_DISC_R2, channel=()):
    cells = [(ix, iy) for ix in range(40) for iy in range(80)
             if (ix - centre[0]) ** 2 + (iy - centre[1]) ** 2 <= r2]
    return [c for c in cells if c not in set(channel)]


def _obstacle_world(**kw):
    channel = kw.pop("channel", ())
    return _world(40, 80, _disc_cells(channel=channel), cls="obstacle",
                  start=(4, 20), stage=(4, 40), target=(36, 40), **kw)


def _obstacle_control(**kw):
    return _load(_stage_walk((4, 20), (4, 40), step=4),
                 _test_walk((4, 40), (36, 40), step=4), **kw)


def _route(*waypoints, step=4):
    route = []
    for a, b in zip(waypoints, waypoints[1:]):
        leg = me.line_walk(a, b)
        route.extend(leg if not route else leg[1:])
    chosen = list(route[::step])
    if chosen[-1] != route[-1]:
        chosen.append(route[-1])
    return chosen


def test_an_obstacle_row_carries_no_barrier_labels(tmp_path):
    # _barrier_labels calls every AUTHORED vertex "in-band" -- on an obstacle
    # row the whole disc is authored, so running it there would put a list of
    # "in-band" reads into promoted_summary["labels"], which the movement
    # report serialises. The labels (and the authored-distance BFS that feeds
    # the band_approach beside them) are barrier-only.
    precheck, fields, tolerances = _obstacle_world()
    detour = _route((4, 40), (4, 12), (36, 12), (36, 40))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), detour),
                       control=_obstacle_control())
    assert verdict.outcome == "pass"
    assert verdict.promoted_summary["labels"] == []
    assert verdict.promoted_summary["band_approach"] is None
    assert verdict.promoted_summary["stop_pristine_codes"] is None
    # the barrier row still carries them.
    bprecheck, bfields, btolerances = _barrier_world()
    bverdict = _verdict(bprecheck, bfields, btolerances,
                        _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8)))
    assert bverdict.outcome == "pass"
    assert bverdict.promoted_summary["labels"]
    assert bverdict.promoted_summary["band_approach"] == 1


def test_obstacle_pass_with_locality_and_arrival():
    precheck, fields, tolerances = _obstacle_world()
    detour = _route((4, 40), (4, 12), (36, 12), (36, 40))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), detour),
                       control=_obstacle_control())
    assert verdict.outcome == "pass"
    assert verdict.promoted_summary["max_dev"] >= 400.0
    assert verdict.promoted_summary["core_witnesses"] == 0


def test_obstacle_fail_on_a_straight_crossing_with_two_core_samples():
    precheck, fields, tolerances = _obstacle_world()
    straight = _test_walk((4, 40), (36, 40), step=4)
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), straight),
                       control=_obstacle_control())
    assert verdict.outcome == "fail"
    assert verdict.promoted_summary["core_witnesses"] >= 2
    assert verdict.promoted_summary["core_run_observed"] >= 6


def test_a_single_outlier_core_sample_does_not_fail():
    precheck, fields, tolerances = _obstacle_world()
    outlier = [(4, 40), (12, 40), (20, 40), (28, 40), (36, 40)]
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), outlier),
                       control=_obstacle_control())
    assert verdict.outcome != "fail"
    assert verdict.promoted_summary["core_witnesses"] == 1
    assert verdict.promoted_summary["core_run_observed"] >= 6


def test_an_edge_hugging_track_translated_three_vertices_does_not_fail():
    precheck, fields, tolerances = _obstacle_world()
    hugging = _route((4, 40), (10, 48), (30, 48), (36, 40))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), hugging),
                       control=_obstacle_control())
    assert verdict.outcome != "fail"
    assert verdict.promoted_summary["core_run_observed"] == 0


def test_a_chord_hugging_the_disc_edge_never_reaches_crossing_run():
    precheck, fields, tolerances = _obstacle_world()
    # ADAPTATION (task-6, arithmetic): the brief's five-point chord stepped
    # 213 units from (4, 40) to (12, 47) and SKIPped `track-gap` before the
    # obstacle rules ever ran, which made the outcome assertion vacuous.
    # The same chord sampled every four vertices keeps every step under
    # max_sample_step 160 and still never touches the core.
    chord = [(4, 40), (8, 44), (12, 47), (16, 49), (20, 50),
             (24, 49), (28, 47), (32, 44), (36, 40)]
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), chord),
                       control=_obstacle_control())
    assert verdict.promoted_summary["core_run_observed"] < 6
    assert verdict.outcome != "fail"


def test_obstacle_threaded_on_a_porous_disc():
    # ADAPTATION (task-6, arithmetic): the brief's channel at iy 44 -- a row
    # through the disc's own centre -- removes EVERY core vertex from the
    # observed walk (a core vertex needs its whole Chebyshev-5 square authored,
    # and at iy 40 that square always reaches iy 44 inside the channel's
    # ix 10..30), so the row SKIPped `obstacle-missed`, not
    # `obstacle-threaded`. At iy 47 the walk's core (ix 16..24 at iy 40)
    # survives while the channel still cuts clean through the disc.
    channel = [(ix, 47) for ix in range(10, 31)]
    precheck, fields, tolerances = _obstacle_world(channel=channel)
    threading = _route((4, 40), (12, 47), (28, 47), (36, 40))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), threading),
                       control=_obstacle_control())
    assert verdict.outcome == "skip" and verdict.reason == "obstacle-threaded"


def test_obstacle_pass_at_the_exact_detour_min_boundary():
    # M82: the PASS rule reads `max_dev >= tolerances.detour_min` (400.0
    # here) -- an inclusive floor. A route deviating by EXACTLY 400 world
    # units (20 vertices) off the stage-target line, at a projection inside
    # the core's span, must still PASS; the existing pass tests only assert
    # max_dev is well above the floor, never pinned to it exactly.
    precheck, fields, tolerances = _obstacle_world()
    assert tolerances.detour_min == 400.0
    at_bound = _route((4, 40), (20, 60), (36, 40), step=4)
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), at_bound),
                       control=_obstacle_control())
    assert verdict.promoted_summary["max_dev"] == pytest.approx(400.0)
    assert verdict.outcome == "pass" and verdict.reason is None


def test_obstacle_fail_at_the_exact_crossing_run_boundary():
    # M82: the FAIL rule reads `core_run_observed >= tolerances.crossing_run`
    # (6 here) -- an inclusive floor. A hand-built obstacle (not the round
    # disc _obstacle_world uses, to get an exact count) whose core reaches
    # crossing_margin depth for EXACTLY 6 consecutive walk vertices, and is
    # wide enough to also clear LINE_RUN_MIN, must still FAIL.
    width, height = 40, 80
    half = 8
    # an 17 x 17 square (Chebyshev core depth peaks at 9 in its centre)
    # gives a run of 7 consecutive depth->=6 vertices along its centre row;
    # trimming one off-row corner cell (28, 39) -- which does not touch the
    # walk's own row -- narrows that to exactly 6.
    core = {(ix, iy) for ix in range(20 - half, 20 + half + 1)
            for iy in range(40 - half, 40 + half + 1)} - {(28, 39)}
    # padding: three more on-row authored cells, far enough from the core
    # block to leave its depth profile untouched, so authored_on_walk
    # clears LINE_RUN_MIN (17 core-row cells + 3 padding = 20).
    padding = {(5, 40), (6, 40), (7, 40)}
    precheck, fields, tolerances = _world(
        width, height, core | padding, cls="obstacle",
        start=(4, 20), stage=(4, 40), target=(36, 40))
    straight = _test_walk((4, 40), (36, 40), step=2)
    control = _load(_stage_walk((4, 20), (4, 40), step=4),
                    _test_walk((4, 40), (36, 40), step=4))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), straight),
                       control=control)
    assert verdict.promoted_summary["core_run_observed"] == 6
    assert verdict.promoted_summary["core_witnesses"] >= tolerances.core_witnesses_min
    assert verdict.outcome == "fail" and verdict.reason is None


def test_obstacle_missed_at_the_exact_line_run_min_boundary():
    # M82: `authored_on_walk < LINE_RUN_MIN` (20) is the obstacle-missed
    # floor -- exactly 20 authored vertices on the walk must NOT skip, one
    # fewer must. Reuses the crossing-run boundary's geometry (padding
    # controls the count directly) without the off-row trim, since only the
    # walk-wide COUNT matters here, not the exact core run length.
    width, height = 40, 80
    half = 8
    core = {(ix, iy) for ix in range(20 - half, 20 + half + 1)
            for iy in range(40 - half, 40 + half + 1)}       # 17 on-row cells
    control_load = _load(_stage_walk((4, 20), (4, 40), step=4),
                         _test_walk((4, 40), (36, 40), step=4))

    def outcome_at(padding_count):
        padding = {(5 + i, 40) for i in range(padding_count)}
        precheck, fields, tolerances = _world(
            width, height, core | padding, cls="obstacle",
            start=(4, 20), stage=(4, 40), target=(36, 40))
        straight = _test_walk((4, 40), (36, 40), step=2)
        verdict = _verdict(precheck, fields, tolerances,
                           _load(_stage_walk((4, 20), (4, 40), step=4), straight),
                           control=control_load)
        return verdict.outcome, verdict.reason

    assert outcome_at(3) != ("skip", "obstacle-missed")      # 17 + 3 = 20
    assert outcome_at(2) == ("skip", "obstacle-missed")      # 17 + 2 = 19


def test_a_wander_that_never_arrives_and_a_deviation_outside_the_span_skip():
    precheck, fields, tolerances = _obstacle_world()
    # ADAPTATION (task-6, arithmetic): the brief's _route((4, 40), (4, 12),
    # (20, 12)) ends 645 units from the target while its FIRST sample is 640
    # units away, so its NET progress is 0 and rule 8 (`test-leg-no-motion`,
    # floor 100) fired first. This wander deviates the same 400 units, makes
    # 240 units of net progress, and still never arrives (400 > arrival 150).
    wander = _route((4, 40), (4, 20), (36, 20))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), wander),
                       control=_obstacle_control())
    assert verdict.outcome == "skip" and verdict.reason == "obstacle-indeterminate"
    off_span = _route((4, 40), (4, 8), (36, 8), (36, 40))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), off_span),
                       control=_obstacle_control())
    assert verdict.outcome in ("pass", "skip")
    if verdict.outcome == "skip":
        assert verdict.reason == "obstacle-indeterminate"


def test_a_detour_outside_the_obstacle_span_is_indeterminate():
    # 560 units of deviation, but every sample that deviates by detour_min
    # (400) or more projects to -40..-20 units along the observed segment --
    # 60 to 100 units, three to five vertices, behind the locality window's
    # floor of span_lo - locality_slack = 240 - 200 = 40, so no rounding of a
    # sample to its nearest vertex can carry one into the window. The track
    # then rounds the disc outside its core and arrives. Locality refuses the
    # PASS. ADAPTATION (task-7 review): the earlier route's qualifying samples
    # projected to 20, a single vertex below the floor.
    precheck, fields, tolerances = _obstacle_world()
    misplaced = _route((4, 40), (2, 12), (4, 45), (10, 48), (30, 48), (36, 40))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), misplaced),
                       control=_obstacle_control())
    assert verdict.promoted_summary["max_dev"] >= 400.0
    assert verdict.promoted_summary["arrived"] is True
    assert verdict.outcome == "skip" and verdict.reason == "obstacle-indeterminate"


def test_obstacle_missed_when_the_observed_walk_holds_no_core_vertex():
    precheck, fields, tolerances = _obstacle_world()
    off_axis = _route((4, 4), (20, 10), (36, 40))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), off_axis),
                       control=_obstacle_control())
    assert verdict.outcome == "skip" and verdict.reason == "obstacle-missed"


def test_control_detoured_and_an_off_axis_arrival_that_is_not_a_detour():
    precheck, fields, tolerances = _obstacle_world()
    detour = _route((4, 40), (4, 12), (36, 12), (36, 40))
    bent_control = _load(_stage_walk((4, 20), (4, 40), step=4),
                         _route((4, 40), (20, 25), (36, 40)))
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), detour),
                       control=bent_control)
    assert verdict.outcome == "skip" and verdict.reason == "control-detoured"
    # a control arriving 140 units off-axis (dev 140 <= detour_max_control 200)
    # does NOT skip. ADAPTATION (task-6, arithmetic): the brief jumped straight
    # from (32, 40) to (36, 47), a 161-unit step that tripped `track-gap` four
    # rules earlier and made the assertion vacuous; the extra waypoint keeps
    # every step under max_sample_step 160.
    off_axis_arrival = _load(_stage_walk((4, 20), (4, 40), step=4),
                             _test_walk((4, 40), (36, 40), step=4)[:-1]
                             + [(34, 44), (36, 47)])
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk((4, 20), (4, 40), step=4), detour),
                       control=off_axis_arrival)
    assert verdict.reason != "control-detoured"
    assert verdict.outcome == "pass"


def test_a_perpendicular_spawn_offset_changes_no_obstacle_verdict():
    precheck, fields, tolerances = _obstacle_world()
    detour = _route((4, 40), (4, 12), (36, 12), (36, 40))
    baseline = _verdict(precheck, fields, tolerances,
                        _load(_stage_walk((4, 20), (4, 40), step=4), detour),
                        control=_obstacle_control())
    shifted = [(ix, iy + 3) for ix, iy in detour]      # 60 units, inside start 300
    offset = _verdict(precheck, fields, tolerances,
                      _load(_stage_walk((4, 20), (4, 43), step=4), shifted),
                      control=_obstacle_control())
    assert offset.outcome == baseline.outcome == "pass"


def test_summaries_carry_the_recorded_fields():
    precheck, fields, tolerances = _barrier_world()
    verdict = _verdict(precheck, fields, tolerances,
                       _load(_stage_walk(), _test_walk((10, 32), (10, 84), pad=8)))
    for summary in (verdict.promoted_summary, verdict.control_summary):
        assert set(summary) == {
            "first_point", "last_point", "arrived", "track_length", "net_progress",
            "max_dev", "core_run_observed", "core_witnesses", "labels",
            "band_approach", "stop_pristine_codes"}
    assert verdict.promoted_summary["first_point"] == (200.0, 640.0)
    assert verdict.promoted_summary["arrived"] is False
    assert verdict.control_summary["arrived"] is True


V3 = "ted-passability-manifest/3"


def test_v3_parses_to_subject_and_model(tmp_path):
    manifest, doc = _manifest(tmp_path, schema=V3,
                              subjects={"syn-barrier": "water", "syn-obstacle": 128})
    assert manifest.schema == V3 and manifest.movement_enabled
    assert manifest.coverage_contract is None
    # the default /3 fixture now pins the CURRENT ground model (MODEL_V2 plus
    # the 0x4 amendment), so it verifies without model-drift.
    assert manifest.model == _CURRENT_GROUND
    by_id = {run.run_id: run.movement.subject for run in manifest.runs}
    assert by_id == {"syn-barrier": 0x20, "syn-obstacle": 0x80,
                     "syn-nonsquare-obstacle": 0x100}
    assert "coverage_contract" not in doc and doc["model"] == fx.MOVEMENT_MODEL_CURRENT_DOC
    assert all(run["t2"]["oracle"]["movement_oracle"] == "minimap-track/1"
               for run in doc["runs"])


def test_v2_parses_to_impassable_and_model_v2(tmp_path, monkeypatch):
    monkeypatch.setitem(me.BLOCKED_BY_LOCOMOTOR, "ground-infantry", frozenset({0x100}))
    manifest, _doc = _manifest(tmp_path)
    assert manifest.model is me.MODEL_V2
    assert manifest.coverage_contract is not None
    assert {run.movement.subject for run in manifest.runs} == {0x100}
    one, _ = _manifest(tmp_path / "v1", schema="ted-passability-manifest/1")
    assert one.model is None and one.coverage_contract is not None


@pytest.mark.parametrize("kw, error_class", [
    ({"subjects": {"syn-barrier": "Steep"}}, "invalid-run"),
    ({"subjects": {"syn-barrier": "Clear"}}, "invalid-run"),
    ({"subjects": {"syn-barrier": "Lava"}}, "invalid-run"),
    ({"subjects": {"syn-barrier": 4}}, "invalid-run"),
    ({"overrides": {"syn-barrier": {"subject": fx._DROP}}}, "invalid-schema"),
    ({"overrides": {"syn-barrier": {"subject": {"code": "Water", "name": "x"}}}}, "invalid-schema"),
    ({"model": {"blocked": {"ground-infantry": ["Steep", "Water", "Impassable"]},
                "passable": {"ground-infantry": ["Clear", "InfantryOnly"]}}}, "invalid-model"),
    ({"model": {"blocked": {"ground-infantry": ["Steep", "Impassable"],
                            "ground-vehicle": ["Steep", "Water", "InfantryOnly", "Impassable"]},
                "passable": {"ground-infantry": ["Clear", "InfantryOnly", "Water"],
                             "ground-vehicle": ["Clear"]}},
      "subjects": {"syn-barrier": "Water"}}, "movement-subject-not-blocked"),
    # verification criteria (2026-09-16): a hover row on natural Water is not a
    # barrier row -- the code's hover model passes Water.
    ({"model": {"blocked": {"ground-infantry": ["Steep", "Water", "Impassable"],
                            "ground-vehicle": ["Steep", "Water", "InfantryOnly", "Impassable"],
                            "hover": ["Steep", "InfantryOnly", "Impassable"]},
                "passable": {"ground-infantry": ["Clear", "InfantryOnly"],
                             "ground-vehicle": ["Clear"],
                             "hover": ["Clear", "Water"]}},
      "overrides": {"syn-barrier": {"unit": {"name": "syn-bikes", "locomotor": "hover"}}},
      "subjects": {"syn-barrier": "Water"}}, "movement-subject-not-blocked"),
])
def test_v3_refusals(tmp_path, kw, error_class):
    _refuses(tmp_path, error_class, schema=V3, **kw)


def test_v3_refuses_a_coverage_contract_and_v2_requires_it(tmp_path):
    manifest_path, _a, _m, doc = passability_movement_docs(tmp_path, schema=V3)
    doc["coverage_contract"] = {k: True for k in pe.COVERAGE_ORDER}
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "invalid-schema"
    _p, _a, _m, two = passability_movement_docs(tmp_path / "v2")
    del two["coverage_contract"]
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(two)
    assert info.value.error_class == "invalid-schema"
    del two["calibrations"]
    two["model"] = fx.MOVEMENT_MODEL_V2_DOC
    with pytest.raises(EvidenceError):
        pe.parse_manifest(two)
    # the design notes: root `model` is required on /3.
    _mp, _a, _m, three = passability_movement_docs(tmp_path / "v3b", schema=V3)
    del three["model"]
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(three)
    assert info.value.error_class == "invalid-schema"


def test_model_locomotors_must_equal_the_runs_locomotors(tmp_path):
    # every run on ground-infantry, but the model still names the vehicle
    manifest_path, _a, _m, doc = passability_movement_docs(
        tmp_path, schema=V3,
        overrides={rid: {"unit": {"name": "syn-squad", "locomotor": "ground-infantry"}}
                   for rid in ("syn-obstacle", "syn-nonsquare-obstacle")})
    with pytest.raises(EvidenceError) as info:
        pe.parse_manifest(doc)
    assert info.value.error_class == "invalid-model"
    assert "ground-vehicle" in str(info.value)


def test_coverage_passes_raises_on_a_v3_manifest(tmp_path):
    manifest, _doc = _manifest(tmp_path, schema=V3)
    with pytest.raises(ValueError):
        pe.coverage_passes(manifest, {}, {})


# --- /4: code_source and the dual-plane reading -------------------------------
# natural-water verification criteria (2026-09-14) sections 4 and 6.

V4 = "ted-passability-manifest/4"
_NATURAL = {"schema": V4, "obstacle_code": "Water",
            "subjects": {"syn-obstacle": "Water", "syn-nonsquare-obstacle": "Water"},
            "code_sources": {"syn-nonsquare-obstacle": "natural"}}
_MAP_B_BOUNDS = fx.land_bounds((20.0, 20.0, 0.0), (560.0, 840.0, 0.0))


def test_v4_parses_and_requires_code_source(tmp_path):
    four, _doc = _manifest(tmp_path, schema=V4)
    assert four.schema == V4 and four.movement_enabled and four.coverage_contract is None
    # default /4 fixture pins the CURRENT ground model (MODEL_V2 + 0x4 amendment)
    assert four.model == _CURRENT_GROUND and len(four.calibrations) == 2
    assert all(run.movement.code_source == "authored" for run in four.runs)
    assert all(run.movement.subject == 0x100 for run in four.runs)
    # the key is required on /4 and forbidden on /3 (the /3 key set is unchanged)
    _refuses(tmp_path / "a", "invalid-schema", schema=V4,
             overrides={"syn-barrier": {"code_source": _DROP}})
    _refuses(tmp_path / "b", "invalid-schema", schema=V3,
             overrides={"syn-barrier": {"code_source": "authored"}})
    _refuses(tmp_path / "c", "invalid-run", schema=V4,
             overrides={"syn-barrier": {"code_source": "measured"}})
    _refuses(tmp_path / "d", "invalid-schema", schema=V4,
             overrides={"syn-barrier": {"code_source": 1}})


def test_a_natural_row_must_be_class_obstacle(tmp_path):
    # the class restriction: a lake with a land detour never separates
    _refuses(tmp_path, "movement-class-mismatch", **_NATURAL,
             overrides={"syn-nonsquare-obstacle": {"class": "barrier"}})


def test_a_natural_row_parses_to_its_subject_and_source(tmp_path):
    manifest, doc = _manifest(tmp_path, **_NATURAL)
    by_id = {run.run_id: (run.movement.subject, run.movement.code_source)
             for run in manifest.runs}
    assert by_id == {"syn-barrier": (0x100, "authored"),
                     "syn-obstacle": (0x20, "authored"),
                     "syn-nonsquare-obstacle": (0x20, "natural")}
    run = next(r for r in doc["runs"] if r["run_id"] == "syn-nonsquare-obstacle")
    plan = json.loads(base64.b64decode(run["plan_json_base64"]))
    assert plan["operations"][0]["code"] == "Clear"
    assert plan["operations"][0]["from"] == "Water"


def test_check_model_drift_covers_v4(monkeypatch):
    me.check_model_drift(_ManifestStub(V4, _CURRENT_GROUND))
    monkeypatch.setitem(me.BLOCKED_BY_LOCOMOTOR, "ground-vehicle", frozenset({0x100}))
    with pytest.raises(EvidenceError) as info:
        me.check_model_drift(_ManifestStub(V4, _CURRENT_GROUND))
    assert info.value.error_class == "model-drift"


def test_an_authored_v4_row_prechecks_exactly_like_its_v3_row(tmp_path):
    three, rows3 = _precheck_inputs(tmp_path / "3", schema=V3)
    four, rows4 = _precheck_inputs(tmp_path / "4", schema=V4)
    for run_id in rows3:
        p3, f3 = me.movement_precheck(*rows3[run_id], model=three.model)
        p4, f4 = me.movement_precheck(*rows4[run_id], model=four.model)
        assert p3 == p4
        assert f3 == f4 and f4.code_source == "authored"


def test_a_natural_row_reads_the_barrier_plane_from_the_pristine_map(tmp_path):
    manifest, rows = _precheck_inputs(tmp_path, **_NATURAL)
    run, raw, staged, changed, calibration = rows["syn-nonsquare-obstacle"]
    assert run.movement.code_source == "natural" and run.movement.subject == 0x20
    precheck, fields = me.movement_precheck(run, raw, staged, changed, calibration,
                                            model=manifest.model)
    pristine = tuple(me._plane_codes(raw, "t"))
    cleared = tuple(me._plane_codes(staged, "t"))
    assert fields.code_source == "natural"
    assert fields.barrier_codes == pristine and fields.control_codes == cleared
    assert fields.authored == frozenset(changed) and len(changed) > 300
    assert all(pristine[p] == 0x20 and cleared[p] == 0x1 for p in changed)
    # the pinned geometry is the authored row's: the barrier plane is the same disc
    geo = fx._MOVEMENT_GEOMETRY["syn-nonsquare-obstacle"]
    assert (precheck.line_run, precheck.max_run, precheck.authored_line_run,
            precheck.core_run, precheck.stage_units, precheck.detour_units) == (
        geo["expected_line_run"], geo["expected_max_run"],
        geo["expected_authored_line_run"], geo["expected_core_run"],
        geo["expected_stage_units"], geo["expected_detour_units"])
    assert precheck.pocket_vertices == 2 and precheck.pockets_reachable == 0
    assert precheck.walk_pristine_codes == {"Clear": 35}     # the CONTROL plane's walk
    # detour_units is the Dijkstra with the lake STANDING (barrier = pristine
    # plane); control_max_dev is the cleared plane's walk (straight)
    args = (fields.width, fields.height, precheck.stage_vertex, precheck.target_vertex)
    standing = me.shortest_path(pristine, *args, blocked=fields.blocked)
    assert standing.length_units == pytest.approx(precheck.detour_units, abs=1.0)
    cleared_path = me.shortest_path(cleared, *args, blocked=fields.blocked)
    assert me._deviation(cleared_path.vertices, precheck.stage_vertex,
                         precheck.target_vertex) == pytest.approx(0.0, abs=1.0)
    assert precheck.control_max_dev == pytest.approx(0.0, abs=1.0)
    tolerances = run.movement.tolerances
    assert precheck.promoted_max_dev >= tolerances.detour_min + tolerances.arrival
    assert not precheck.separates_pristine and not precheck.separates_promoted


def test_reading_a_natural_row_as_authored_refuses_on_the_lake(tmp_path):
    # the design's motivating case, from the other side: read with the planes
    # the wrong way round, the "control" walk crosses the standing lake.
    import dataclasses
    manifest, rows = _precheck_inputs(tmp_path, **_NATURAL)
    run, raw, staged, changed, calibration = rows["syn-nonsquare-obstacle"]
    wrong = dataclasses.replace(
        run, movement=dataclasses.replace(run.movement, code_source="authored"))
    with pytest.raises(EvidenceError) as info:
        me.movement_precheck(wrong, raw, staged, changed, calibration,
                             model=manifest.model)
    assert info.value.error_class == "movement-control-blocked"
    assert "control plane" in str(info.value)


def _natural_row(tmp_path, **kw):
    manifest, rows = _precheck_inputs(tmp_path, **{**_NATURAL, **kw})
    return manifest, rows["syn-nonsquare-obstacle"]


def _map_b(codes):
    return fx.movement_map(30, 44, codes=list(codes), bounds=_MAP_B_BOUNDS, light=0xCC)


def test_movement_natural_plan_refusals_and_the_single_body_case(tmp_path):
    manifest, (run, raw, staged, changed, calibration) = _natural_row(tmp_path)
    pristine = list(me._plane_codes(raw, "t"))
    cleared = list(me._plane_codes(staged, "t"))
    body = sorted(changed)

    def refuses(pristine_bytes, staged_codes, changed_set):
        with pytest.raises(EvidenceError) as info:
            me.movement_precheck(run, pristine_bytes, _map_b(staged_codes),
                                 frozenset(changed_set), calibration,
                                 model=manifest.model)
        assert info.value.error_class == "movement-natural-plan", str(info.value)
        return str(info.value)

    # (a) a partial clearing leaves half the body standing
    half = body[: len(body) // 2]
    partial = list(pristine)
    for p in half:
        partial[p] = 0x1
    assert "not exactly one" in refuses(raw, partial, half)
    # (b) a body cell written to Impassable rather than Clear
    wrong = list(cleared)
    wrong[body[0]] = 0x100
    assert "0x20 -> 0x100" in refuses(raw, wrong, changed)
    # (c) two bodies: a second, separate Water cell cleared with the disc
    far = me._index(30, 44, 2, 40)
    two = list(pristine)
    two[far] = 0x20
    assert "not exactly one" in refuses(_map_b(two), cleared, set(changed) | {far})
    # (d) nothing cleared at all
    assert "empty" in refuses(raw, pristine, set())
    # and the single-body case (the fixture itself) is accepted
    precheck, _fields = me.movement_precheck(run, raw, staged, changed, calibration,
                                             model=manifest.model)
    assert precheck.cls == "obstacle"


def test_a_natural_row_whose_control_plane_is_blocked_refuses_control_blocked(tmp_path):
    # a Steep vertex at the disc centre, ON the walk: enclosed by the lake on
    # the barrier plane, a stop on the cleared (control) plane.
    codes = [0x1] * 1320
    codes[10 * 44 + 22] = 0x2
    codes[20 * 44 + 22] = 0x2
    codes[15 * 44 + 22] = 0x2
    err = _refuses_precheck(tmp_path, "syn-nonsquare-obstacle",
                            "movement-control-blocked", map_b_codes=codes, **_NATURAL)
    assert "control plane" in str(err)


def test_subject_regions_follow_the_from_code_on_a_natural_row(tmp_path):
    _manifest_obj, (run, _raw, _staged, _changed, _cal) = _natural_row(tmp_path)
    assert me._subject_regions(run, 0x20) == ()
    regions = me._subject_regions(run, 0x20, natural=True)
    assert len(regions) == 1
    authored_run = _precheck_inputs(tmp_path / "authored", schema=V4,
                                    obstacle_code="Water",
                                    subjects={"syn-nonsquare-obstacle": "Water"})[1][
        "syn-nonsquare-obstacle"][0]
    assert me._subject_regions(authored_run, 0x20) == regions


# --- /4: an optional pinned calibration visible_rect (offline hidden checks) --
# natural-water verification criteria (2026-09-16): Stage 2 lost an
# attended load to calibration-mark-hidden because --verify-only cannot see the
# minimap rect; a /4 entry may now pin it, moving the mark-inset rule to parse
# time and the endpoint rule to precheck time, and binding the captures rect.

_PINNED_RECT = dict(fx.MOVEMENT_VISIBLE_RECT)
_PINNED = {0: {"visible_rect": dict(_PINNED_RECT)}, 1: {"visible_rect": dict(_PINNED_RECT)}}


def test_v4_calibration_may_pin_the_visible_rect(tmp_path):
    manifest, _doc = _manifest(tmp_path, schema=V4, calibration_overrides=_PINNED)
    assert all(c.visible_rect == me.Bbox(0, 20, 220, 260) for c in manifest.calibrations)
    # absent on /4, and on every older schema, the field is None and nothing changes
    plain, _doc = _manifest(tmp_path / "plain", schema=V4)
    assert all(c.visible_rect is None for c in plain.calibrations)
    three, _doc = _manifest(tmp_path / "three", schema=V3)
    assert all(c.visible_rect is None for c in three.calibrations)
    # the key is refused on /3 and /2 (their calibration key sets are unchanged)
    _refuses(tmp_path / "v3", "invalid-schema", schema=V3, calibration_overrides=_PINNED)
    _refuses(tmp_path / "v2", "invalid-schema", calibration_overrides=_PINNED)


def test_pinned_visible_rect_must_enclose_an_area_inside_the_screen(tmp_path):
    def pinned(rect):
        return {0: {"visible_rect": rect}}
    _refuses(tmp_path / "a", "calibration-visible-rect", schema=V4, calibration_overrides=pinned(
        {"left": 100, "top": 20, "right": 100, "bottom": 260}))      # zero width
    _refuses(tmp_path / "b", "calibration-visible-rect", schema=V4, calibration_overrides=pinned(
        {"left": 0, "top": 260, "right": 220, "bottom": 20}))        # inverted
    _refuses(tmp_path / "c", "calibration-visible-rect", schema=V4, calibration_overrides=pinned(
        {"left": 0, "top": 20, "right": 401, "bottom": 260}))        # past the 400 px screen
    _refuses(tmp_path / "d", "calibration-visible-rect", schema=V4, calibration_overrides=pinned(
        {"left": 0, "top": 20, "right": 220, "bottom": 321}))        # past the 320 px screen
    with pytest.raises(EvidenceError):                                # malformed shape
        _manifest(tmp_path / "e", schema=V4, calibration_overrides=pinned(
            {"left": 0, "top": 20, "right": 220}))


def test_pinned_visible_rect_refuses_a_hidden_mark_offline(tmp_path):
    # the same geometry test_calibration_mark_hidden_against_a_shrunk_visible_rect
    # drives at captures time: mark (20, 25) sits at py 100 and the required
    # inset is half * axis + 8 = 2*4 + 8 = 16 px, so a top edge at 90 hides it.
    # With the rect PINNED the refusal is raised by parse_manifest itself.
    shrunk = {"left": 0, "top": 90, "right": 220, "bottom": 260}
    info = _refuses(tmp_path, "calibration-mark-hidden", schema=V4,
                    calibration_overrides={0: {"visible_rect": shrunk}})
    assert "(20, 25)" in str(info)


def test_pinned_visible_rect_binds_the_captures_rect(tmp_path):
    docs_kw = {"schema": V4, "calibration_overrides": _PINNED}
    captures = _parse_captures(tmp_path, docs_kw=docs_kw)           # equal: passes
    assert captures.visible_rect == me.Bbox(0, 20, 220, 260)
    _captures_refuses(tmp_path / "b", "calibration-visible-rect-mismatch", docs_kw=docs_kw,
                      visible_rect={"left": 0, "top": 21, "right": 220, "bottom": 260})
    # screen-mismatch still wins the ordering (design section 5's first rule)
    _captures_refuses(tmp_path / "c", "calibration-screen-mismatch", docs_kw=docs_kw,
                      screen={"width": 1920, "height": 1080},
                      patch=lambda d: d["visible_rect"].update(
                          {"left": 0, "top": 21, "right": 220, "bottom": 260}))


def test_calibration_hidden_checks_are_unchanged_without_a_pinned_rect(tmp_path):
    # the captures-time rules on an unpinned entry read exactly as before
    manifest, _doc = _manifest(tmp_path, schema=V4)
    for calibration in manifest.calibrations:
        assert calibration.visible_rect is None
        me.calibration_hidden_checks(calibration, (400, 320), _VISIBLE, "cal")
        me.calibration_hidden_checks(calibration, (400, 320),
                                     me.Bbox(0, 21, 220, 260), "cal")   # no binding
    with pytest.raises(EvidenceError) as info:
        me.calibration_hidden_checks(manifest.calibrations[0], (400, 320),
                                     me.Bbox(0, 90, 220, 260), "cal")
    assert info.value.error_class == "calibration-mark-hidden"
