"""Phase 3 slice C: offline space skirmish seeding (design section 5).

Design: the design notes
sections 5.1 (the first record on an empty list), 5.2 (`stage_space` and
`skirmish-enable --kind space`) and 5.3 (`--dry-run`), test rows from section
7 ("Slice C").

Synthetic fixtures only -- every byte here is assembled by `ted_fixtures`,
never read from a game map. The LAND skirmish suite (`test_ted_skirmish.py`)
is untouched: it is the regression proof for the `_insert_start_positions`
and `team_name_table` extractions of section 5.2.

Both section 5 write flags ship True since 2026-09-19 (P3-0a + P3-1 + P3-2
space). Rows that must exercise a REFUSAL monkeypatch the flag back to False;
nothing here flips a flag in the source.
"""
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures as fx  # noqa: E402
import tedmap  # noqa: E402
import test_ted_skirmish as sk  # noqa: E402
from eaw_formats import (  # noqa: E402
    ted_populate, ted_skirmish, ted_stages, ted_templates)
from eaw_formats.crc import eaw_crc32  # noqa: E402
from eaw_formats.ted_format import RawBody, parse  # noqa: E402
from eaw_formats.ted_views import MapView  # noqa: E402
from ted_fixtures import (  # noqa: E402
    chunk, file, mini, modern_object_record, properties_chunk, space_bounds,
    space_camera)

BUILD = "Version 1.1, Copyright 2023 Petroglyph"
DIMS = (12000.0, 8000.0)
SPACE_KINDS = ("SPACE_STATION", "BASE_POSITION_MARKER", "SPAWN_POINT_MARKER")
SPACE_CLASSES = tuple(f"TEAM_{team:02d}_{kind}"
                      for team in (0, 1) for kind in SPACE_KINDS)

# Design section 5.2's own example frame, scaled to a 12000 x 8000 map: world
# units CENTRED ON THE MAP ORIGIN, not the land 0..w frame.
LAYOUT_DOC = {
    "schema": ted_skirmish.SPACE_LAYOUT_SCHEMA,
    "teams": [
        {"station": [-4200.0, -3100.0], "base": [-4200.0, -2600.0],
         "spawns": [[-3800.0, -2600.0], [-3800.0, -2200.0]]},
        {"station": [4200.0, 3100.0], "base": [4200.0, 2600.0],
         "spawns": [[3800.0, 2600.0], [3800.0, 2200.0]]},
    ],
}
# 2 teams x (station + base + 2 spawns).
RECORDS_PER_RUN = 8


# --- synthetic space fixtures ------------------------------------------------


def space_header(*, kind=2, dims=DIMS, num_players=2, with_flag=True,
                 flag=b"\x00", custom=None):
    """A campaign-shaped space header: the kind, the five `map.*` fields the
    transaction writes, the world dims and (by default) the `m:0x12`
    skirmish-flag mini a kernel canvas carries (design section 2, F4)."""
    minis = (mini(0x01, struct.pack("<I", kind))
             + mini(0x02, struct.pack("<I", num_players))
             + mini(0x03, struct.pack("<I", 0))
             + mini(0x08, sk._utf16z("OLD"))
             + mini(0x0A, sk._utf16z("")))
    if custom is not None:
        minis += mini(0x0B, bytes([custom]))
    minis += (mini(0x10, struct.pack("<f", dims[0]))
              + mini(0x11, struct.pack("<f", dims[1])))
    if with_flag:
        minis += mini(0x12, flag)
    return properties_chunk(minis)


def space_map(records=(), *, header=None, dims=DIMS, root_c3=None,
              list_container_bit=None):
    """A full synthetic space map: the header above, then the c:1 wrapper
    holding c:102{c:0, the object list, c:8}, the c:103 bounds and the raw
    c:105 camera.

    An EMPTY list is written with its size word bit 31 CLEAR -- the editor's
    blank mint (design section 2, F1) -- unless `list_container_bit` says
    otherwise; that is the state section 5.1's first record turns around.
    """
    records = tuple(records)
    if list_container_bit is None:
        list_container_bit = bool(records)
    obj_list = chunk(0x01, b"".join(records), container_bit=list_container_bit)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    body = (objects + space_bounds(outer=(dims[0] / 2.0, dims[1] / 2.0))
            + space_camera())
    roots = [space_header(dims=dims) if header is None else header]
    if root_c3 is not None:
        roots.append(root_c3)
    roots.append(chunk(0x01, body, container_bit=True))
    return file(*roots)


def write_space_index(path, *, classes=SPACE_CLASSES, build=BUILD):
    ted_templates.write_index(
        Path(path), editor_build=build, session_id="slice-c", kind="space",
        records={name: modern_object_record(
            0, eaw_crc32(name), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            for name in classes},
        team_entries=set())
    return Path(path)


def load_space_index(tmp_path, **kwargs):
    return ted_templates.load_index(
        write_space_index(tmp_path / "space_index.json", **kwargs), BUILD)


@pytest.fixture
def gates(monkeypatch):
    """The documented test-only way the populate suite opens E2/E3."""
    monkeypatch.setattr(ted_templates, "E2_PROVEN_EDITOR_BUILD", BUILD)
    monkeypatch.setattr(ted_populate, "E3_PLACEMENT_EVIDENCE",
                        ted_populate.PlacementEvidence(policy="max-plus-one"))
    return monkeypatch


def layout(**overrides):
    doc = json.loads(json.dumps(LAYOUT_DOC))
    doc.update(overrides)
    return ted_skirmish.validate_space_layout(doc)


def object_list_node(data):
    return parse(data).find_all(ted_populate.OBJECT_LIST_PATH)[0]


def roster(data):
    """(objectid, type CRC, position) per record, in list order."""
    out = []
    for record in object_list_node(data).body.children:
        minis = {m.mini_id: m.payload
                 for m in ted_templates.record_minis(record)}
        out.append((struct.unpack("<I", minis[0x00])[0],
                    struct.unpack("<I", minis[0x01])[0],
                    struct.unpack("<fff", minis[0x04])))
    return out


def start_root(data):
    roots = [r for r in parse(data).roots if r.type_id == 0x03]
    assert len(roots) == 1
    return roots[0]


# =========================== section 5.1: the first record ===================


def _numeric_plan(*types, at=(0.0, 0.0)):
    return {"schema": ted_populate.PLAN_SCHEMA_ID,
            "placements": [{"type": name, "at": list(at), "z": 0.0,
                            "rotate": [0.0, 0.0, 0.0]} for name in types]}


def test_the_first_record_on_an_empty_space_list_sets_bit_31_and_id_1(
        tmp_path, gates):
    """Section 5.1: a PRESENT but EMPTY list on a SPACE map is admitted, the
    first append sets bit 31 on the list's size word (F1 + F7) and the id
    allocator starts at 1."""
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", True)
    index = load_space_index(tmp_path)
    blank = space_map()
    assert object_list_node(blank).raw_size_word == 0

    resolved = ted_populate.resolve_plan(ted_populate.validate_plan(
        _numeric_plan(SPACE_CLASSES[0])))
    result = ted_populate.synthesize(blank, resolved, index,
                                     kind_assert="space")
    node = object_list_node(result.staged_bytes)
    assert node.raw_size_word & 0x80000000
    # The length half is the serializer's own, recomputed (F7).
    assert node.raw_size_word & 0x7FFFFFFF > 0
    assert [row[0] for row in roster(result.staged_bytes)] == [1]
    assert result.prior_count == 0
    # No root c:2: no space marker class is team-assignable (section 5.1).
    assert not [r for r in parse(result.staged_bytes).roots if r.type_id == 2]


def test_a_list_that_already_had_children_is_not_asserted_to_carry_bit_31(
        tmp_path, gates):
    """Section 5.1 scopes the readback clause to `prior_count == 0`: nothing
    measures bit 31 on a list that already had children, so a map whose list
    carries records WITHOUT the bit still populates and still lacks it."""
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", True)
    index = load_space_index(tmp_path)
    existing = modern_object_record(7, eaw_crc32("ASTEROID"), (0.0, 0.0, 0.0),
                                    (0.0, 0.0, 0.0))
    target = space_map([existing], list_container_bit=False)
    assert object_list_node(target).raw_size_word & 0x80000000 == 0

    resolved = ted_populate.resolve_plan(ted_populate.validate_plan(
        _numeric_plan(SPACE_CLASSES[0])))
    result = ted_populate.synthesize(target, resolved, index,
                                     kind_assert="space")
    assert object_list_node(result.staged_bytes).raw_size_word & 0x80000000 == 0
    assert [row[0] for row in roster(result.staged_bytes)] == [7, 8]


def test_an_empty_land_list_and_an_absent_list_still_refuse(tmp_path, gates):
    """Section 5.1: only SPACE is admitted -- there is no land oracle -- and
    an ABSENT list has nothing to place into either way."""
    land = fx.land_map()
    with pytest.raises(ted_populate.PopulateRefusal) as land_exc:
        ted_populate.preflight(parse(land))
    assert land_exc.value.error_class == "generation-unobservable"

    # A space map with no c:102 object chunk at all.
    body = (space_bounds(outer=(DIMS[0] / 2.0, DIMS[1] / 2.0))
            + space_camera())
    absent = file(space_header(), chunk(0x01, body, container_bit=True))
    with pytest.raises(ted_populate.PopulateRefusal) as absent_exc:
        ted_populate.preflight(parse(absent))
    assert absent_exc.value.error_class == "generation-unobservable"


def test_e2_false_still_refuses_an_empty_space_list(tmp_path, gates):
    """Section 5.1 admits the empty list only while E2 is True."""
    gates.setattr(ted_populate, "E2_TRANSPLANT_VERIFIED", False)
    with pytest.raises(ted_populate.PopulateRefusal) as exc:
        ted_populate.preflight(parse(space_map()))
    assert exc.value.error_class == "generation-unobservable"


def test_the_first_record_flag_refuses_a_real_run_and_exempts_a_dry_run(
        tmp_path, gates):
    """Section 5.1's gate: FIRST_RECORD_VERIFIED ships True since 2026-09-19;
    forced False here, a real run still refuses first-record-unverified."""
    assert ted_populate.FIRST_RECORD_VERIFIED is True
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", False)
    index = load_space_index(tmp_path)
    resolved = ted_populate.resolve_plan(ted_populate.validate_plan(
        _numeric_plan(SPACE_CLASSES[0])))
    with pytest.raises(ted_populate.PopulateRefusal) as exc:
        ted_populate.synthesize(space_map(), resolved, index,
                                kind_assert="space")
    assert exc.value.error_class == "first-record-unverified"
    # A dry run is exempt and still stages the bit-31 list.
    staged = ted_populate.synthesize(space_map(), resolved, index,
                                     kind_assert="space", dry_run=True)
    assert object_list_node(staged.staged_bytes).raw_size_word & 0x80000000


def test_the_registry_gate_clause_catches_a_missing_bit_31(tmp_path, gates):
    """Section 5.1's ONE readback clause, proved by staging bytes whose list
    lost the bit."""
    placed = (ted_populate.PlacedRecord(
        type_name=SPACE_CLASSES[0], type_crc=eaw_crc32(SPACE_CLASSES[0]),
        objectid=1, position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0)),)
    record = modern_object_record(1, eaw_crc32(SPACE_CLASSES[0]),
                                  (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    without_bit = space_map([record], list_container_bit=False)
    with pytest.raises(ted_populate.PopulateRefusal) as exc:
        ted_populate.registry_gate(without_bit, placed, 0, prior_team_count=0)
    assert exc.value.error_class == "registry-gate"
    assert "bit 31" in str(exc.value)
    # With the bit it passes.
    ted_populate.registry_gate(space_map([record]), placed, 0,
                               prior_team_count=0)


def test_object_create_places_the_first_record_on_an_empty_space_list(
        tmp_path, gates, capsys):
    """Section 5.1: `object create` shares the path and gains the behaviour."""
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", True)
    index_path = write_space_index(tmp_path / "index.json")
    map_path = tmp_path / "blank.ted"
    map_path.write_bytes(space_map())
    report = tmp_path / "r.json"
    assert tedmap.main([
        "object", "create", str(map_path), "--type", SPACE_CLASSES[0],
        "--at", "0,0", "--z", "0", "--templates", str(index_path),
        "--kind", "space", "--report", str(report)]) == 0
    written = map_path.read_bytes()
    assert object_list_node(written).raw_size_word & 0x80000000
    assert [row[0] for row in roster(written)] == [1]
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["promoted"] is True and receipt["dry_run"] is False


# =========================== section 5.2: stage_space ========================


def test_stage_space_writes_records_flag_start_positions_and_header(
        tmp_path, gates):
    """Section 5.2's whole write order on a blank space mint."""
    index = load_space_index(tmp_path)
    original = space_map(header=space_header(custom=1))
    result = ted_skirmish.stage_space(
        original, layout(), index, name="TEXT_MAP_SPACE", dry_run=True)
    staged = result.staged_bytes

    # 1. The five map.* header fields; map.num_players defaults to the team
    #    count and map.custom is cleared because the header carries it.
    view = MapView(parse(staged), kind="space")
    assert view.get("map.custom", {}).to_json()["value"] == 0
    assert view.get("map.num_players", {}).to_json()["value"] == 2
    assert view.get("map.levels", {}).to_json()["value"] == 5
    assert view.get("map.game_types", {}).to_json()["value"] == "control"
    assert view.get("map.name", {}).to_json()["value"] == "TEXT_MAP_SPACE"
    assert [row[0] for row in result.metadata] == [
        "map.custom", "map.num_players", "map.levels", "map.game_types",
        "map.name"]

    # 2. The records: team-major (station, base marker, spawns), ids from 1,
    #    z 0.0 and rotation 0 (F2), at the layout's own centred positions.
    rows = roster(staged)
    assert [row[0] for row in rows] == list(range(1, RECORDS_PER_RUN + 1))
    assert [row[1] for row in rows] == [
        eaw_crc32(f"TEAM_{team:02d}_{kind}")
        for team in (0, 1)
        for kind in ("SPACE_STATION", "BASE_POSITION_MARKER",
                     "SPAWN_POINT_MARKER", "SPAWN_POINT_MARKER")]
    assert rows[0][2] == (-4200.0, -3100.0, 0.0)
    assert rows[1][2] == (-4200.0, -2600.0, 0.0)
    assert rows[2][2] == (-3800.0, -2600.0, 0.0)
    assert rows[4][2] == (4200.0, 3100.0, 0.0)
    assert object_list_node(staged).raw_size_word & 0x80000000

    # 3a. The skirmish flag.
    header = next(r for r in parse(staged).roots if r.type_id == 0)
    assert next(m.payload for m in header.body.minis if m.mini_id == 0x12) \
        == b"\x01"
    assert result.skirmish_flag == {"before": 0, "after": 1}

    # 3b. Root c:3, directly after c:0, u32 count + each team's BASE (x, y),
    #     size word 0x14 with bit 31 CLEAR (F4).
    assert [r.type_id for r in parse(staged).roots][:2] == [0x00, 0x03]
    starts = start_root(staged)
    assert isinstance(starts.body, RawBody)
    assert starts.raw_size_word == 0x14
    assert starts.body.payload == (
        struct.pack("<I", 2) + struct.pack("<ff", -4200.0, -2600.0)
        + struct.pack("<ff", 4200.0, 2600.0))
    assert result.start_positions == {"count": 2, "action": "inserted"}

    # The receipt-side accounting.
    assert [t.team for t in result.teams] == ["Team_00", "Team_01"]
    assert result.teams[0].kinds == {
        "Space_Station": 1, "Base_Position_Marker": 1, "Spawn_Point_Marker": 2}
    assert result.teams[0].objectids == (1, 2, 3, 4)
    assert result.team_table == "unchanged"
    assert result.prior_count == 0
    assert parse(staged).to_bytes(use_cache=False) == staged


def test_stage_space_is_deterministic_and_leaves_the_input_untouched(
        tmp_path, gates):
    index = load_space_index(tmp_path)
    original = space_map()
    before = bytes(original)
    first = ted_skirmish.stage_space(original, layout(), index, dry_run=True)
    second = ted_skirmish.stage_space(original, layout(), index, dry_run=True)
    assert first.staged_bytes == second.staged_bytes
    assert original == before


def test_stage_space_appends_after_existing_records(tmp_path, gates):
    """A space map that already carries unrelated records keeps them, and the
    ids continue from the highest present."""
    index = load_space_index(tmp_path)
    existing = modern_object_record(40, eaw_crc32("ASTEROID"),
                                    (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    result = ted_skirmish.stage_space(
        space_map([existing]), layout(), index, dry_run=True)
    rows = roster(result.staged_bytes)
    assert [row[0] for row in rows] == [40] + list(range(41, 49))
    assert result.prior_count == 1


@pytest.mark.parametrize("label, target, error_class", [
    ("a land map", sk._land(sk.TARGET_RECORDS), "kind-mismatch"),
    ("no m:0x12 flag mini",
     space_map(header=space_header(with_flag=False)), "header-flag-absent"),
    ("an existing TEAM_NN_* record",
     space_map([modern_object_record(
         3, eaw_crc32("TEAM_00_SPACE_STATION"), (0.0, 0.0, 0.0),
         (0.0, 0.0, 0.0))]), "already-teamed"),
    ("an existing root c:3",
     space_map(root_c3=fx.raw_root_c3()), "already-teamed"),
])
def test_stage_space_refusals(tmp_path, gates, label, target, error_class):
    index = load_space_index(tmp_path)
    with pytest.raises(ted_skirmish.SkirmishRefusal) as exc:
        ted_skirmish.stage_space(target, layout(), index, dry_run=True)
    assert exc.value.error_class == error_class


def test_stage_space_refuses_a_position_outside_the_centred_bounds(
        tmp_path, gates):
    """Section 5.2: the layout frame is |f32(x)| <= w/2, NOT the land 0..w
    frame -- a positive land-style anchor is outside a 12000 x 8000 map."""
    index = load_space_index(tmp_path)
    doc = json.loads(json.dumps(LAYOUT_DOC))
    doc["teams"][1]["station"] = [9000.0, 3100.0]
    with pytest.raises(ted_skirmish.SkirmishRefusal) as exc:
        ted_skirmish.stage_space(
            space_map(), ted_skirmish.validate_space_layout(doc), index,
            dry_run=True)
    assert exc.value.error_class == "position-outside-bounds"


def test_stage_space_refuses_when_the_index_lacks_a_team_class(
        tmp_path, gates):
    """Section 5.2: the index bounds the team count (`no-template`)."""
    index = load_space_index(tmp_path, classes=SPACE_CLASSES[:3])
    with pytest.raises(ted_skirmish.SkirmishRefusal) as exc:
        ted_skirmish.stage_space(space_map(), layout(), index, dry_run=True)
    assert exc.value.error_class == "no-template"


def test_the_space_seed_flag_refuses_a_real_run_and_exempts_a_dry_run(
        tmp_path, gates):
    """Section 5.2's gate: SPACE_SKIRMISH_SEED_VERIFIED ships True since
    2026-09-19; forced False here, a real run still refuses."""
    assert ted_skirmish.SPACE_SKIRMISH_SEED_VERIFIED is True
    gates.setattr(ted_skirmish, "SPACE_SKIRMISH_SEED_VERIFIED", False)
    index = load_space_index(tmp_path)
    with pytest.raises(ted_skirmish.SkirmishRefusal) as exc:
        ted_skirmish.stage_space(space_map(), layout(), index)
    assert exc.value.error_class == "space-seed-unverified"
    assert ted_skirmish.stage_space(
        space_map(), layout(), index, dry_run=True).staged_bytes


def test_a_real_run_needs_both_flags(tmp_path, gates):
    """With the space flag on but FIRST_RECORD_VERIFIED forced off, a blank
    mint refuses the populate engine's own gate."""
    gates.setattr(ted_skirmish, "SPACE_SKIRMISH_SEED_VERIFIED", True)
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", False)
    index = load_space_index(tmp_path)
    with pytest.raises(ted_skirmish.SkirmishRefusal) as exc:
        ted_skirmish.stage_space(space_map(), layout(), index)
    assert exc.value.error_class == "first-record-unverified"
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", True)
    assert ted_skirmish.stage_space(
        space_map(), layout(), index).staged_bytes


# --- the extractions section 5.2 names ---------------------------------------


def test_team_name_table_kinds_is_keyword_only_and_selects_the_family():
    """Section 5.2 / r4-M2: `extra_names` stays POSITIONAL, so no existing
    call site is rebound, and `kinds` selects the space family."""
    land = ted_skirmish.team_name_table()
    assert eaw_crc32("TEAM_00_COMMAND_CENTER") in land
    assert eaw_crc32("TEAM_00_SPACE_STATION") not in land

    space = ted_skirmish.team_name_table(kinds=ted_skirmish.SPACE_FAMILY_KINDS)
    for name in SPACE_CLASSES:
        assert space[eaw_crc32(name)].upper() == name
    assert eaw_crc32("TEAM_00_COMMAND_CENTER") not in space

    # The positional extra-name argument still reaches `extra_names`.
    extended = ted_skirmish.team_name_table(("Team_00_Cantina",))
    assert extended[eaw_crc32("Team_00_Cantina")] == "Team_00_Cantina"


def test_insert_start_positions_inserts_after_c0_and_replaces_in_place():
    """The helper extracted UNCHANGED from the land transaction."""
    sites = [ted_skirmish.TeamSite(1.0, 2.0)]
    ted = parse(sk._land(sk.TARGET_RECORDS))
    assert ted_skirmish._insert_start_positions(ted, sites) == "inserted"
    assert [r.type_id for r in ted.roots][:2] == [0x00, 0x03]
    assert ted.roots[1].raw_size_word == 0
    assert ted_skirmish._insert_start_positions(ted, sites) == "replaced"
    assert len([r for r in ted.roots if r.type_id == 0x03]) == 1


# --- ted-space-layout/1 ------------------------------------------------------


_TEAM = LAYOUT_DOC["teams"][0]
_INVALID_LAYOUTS = {
    "not an object": [],
    "unknown key": {"teams": LAYOUT_DOC["teams"], "extra": 1},
    "wrong schema": {"schema": "nope", "teams": LAYOUT_DOC["teams"]},
    "teams not a list": {"teams": {}},
    "one team": {"teams": LAYOUT_DOC["teams"][:1]},
    "nine teams": {"teams": LAYOUT_DOC["teams"] * 5},
    "team not an object": {"teams": [_TEAM, 3]},
    "missing station": {"teams": [_TEAM, {"base": [0.0, 0.0],
                                          "spawns": [[0.0, 0.0]]}]},
    "extra team key": {"teams": [_TEAM, {**_TEAM, "extra": 1}]},
    "no spawns": {"teams": [_TEAM, {**_TEAM, "spawns": []}]},
    "three-axis point": {"teams": [_TEAM, {**_TEAM, "base": [0.0, 0.0, 0.0]}]},
    "non-numeric point": {"teams": [_TEAM, {**_TEAM, "base": ["a", 0.0]}]},
    "boolean point": {"teams": [_TEAM, {**_TEAM, "base": [True, 0.0]}]},
    "non-finite point": {"teams": [_TEAM, {**_TEAM,
                                           "base": [float("inf"), 0.0]}]},
    "bad spawn": {"teams": [_TEAM, {**_TEAM, "spawns": [[0.0]]}]},
}


@pytest.mark.parametrize("label", sorted(_INVALID_LAYOUTS))
def test_every_invalid_layout_refuses_with_one_exit_two_class(label):
    with pytest.raises(ted_populate.PlanError) as exc:
        ted_skirmish.validate_space_layout(_INVALID_LAYOUTS[label])
    assert exc.value.error_class == "invalid-layout"


def test_a_layout_without_a_schema_key_is_admitted():
    """The design writes the document as `{"teams": [...]}`; a `schema` key is
    optional but validated when present."""
    teams = ted_skirmish.validate_space_layout(
        {"teams": LAYOUT_DOC["teams"]})
    assert len(teams) == 2 and teams[0].spawns == ((-3800.0, -2600.0),
                                                   (-3800.0, -2200.0))


def test_the_layout_loader_reports_unreadable_and_non_json_files(tmp_path):
    with pytest.raises(ted_populate.PlanError) as missing:
        ted_stages.load_skirmish_layout(tmp_path / "gone.json")
    assert missing.value.error_class == "invalid-layout"
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ted_populate.PlanError) as bad:
        ted_stages.load_skirmish_layout(broken)
    assert bad.value.error_class == "invalid-layout"


# =========================== the CLI (sections 5.2, 5.3) =====================


def space_cli_env(tmp_path, gates, *, header=None):
    map_path = tmp_path / "space.ted"
    map_path.write_bytes(space_map(header=header))
    layout_path = tmp_path / "layout.json"
    layout_path.write_text(json.dumps(LAYOUT_DOC), encoding="utf-8")
    index_path = write_space_index(tmp_path / "index.json")
    return map_path, index_path, layout_path


def space_argv(map_path, index_path, layout_path, *extra):
    return ["skirmish-enable", str(map_path), "--kind", "space",
            "--templates", str(index_path), "--layout", str(layout_path),
            *extra]


def test_kind_defaults_to_land_so_every_existing_invocation_is_unchanged(
        tmp_path):
    """Section 5.2: `--kind` defaults to `land`."""
    args = tedmap._parser().parse_args(
        ["skirmish-enable", "m.ted", "--donor", "d.ted", "--site", "1,2"])
    assert args.kind == "land" and args.dry_run is False
    assert args.templates is None and args.layout is None


@pytest.mark.parametrize("label, extra", [
    ("land with --templates", ["--templates", "i.json"]),
    ("land with --layout", ["--layout", "l.json"]),
])
def test_a_land_run_rejects_the_space_keys(tmp_path, capsys, label, extra):
    map_path = tmp_path / "m.ted"
    map_path.write_bytes(sk._land(sk.TARGET_RECORDS))
    donor_path = tmp_path / "d.ted"
    donor_path.write_bytes(sk._donor())
    assert tedmap.main(["skirmish-enable", str(map_path), "--donor",
                        str(donor_path), "--site", "40,20", *extra]) == 2
    assert "refused(invalid-arguments)" in capsys.readouterr().err
    assert map_path.read_bytes() == sk._land(sk.TARGET_RECORDS)


@pytest.mark.parametrize("label, extra", [
    ("space with --donor", ["--donor", "d.ted"]),
    ("space with --site", ["--site", "40,20"]),
    ("space with --scale", ["--scale", "0.5"]),
])
def test_a_space_run_rejects_the_land_keys(tmp_path, gates, capsys, label,
                                           extra):
    map_path, index_path, layout_path = space_cli_env(tmp_path, gates)
    original = map_path.read_bytes()
    assert tedmap.main(
        space_argv(map_path, index_path, layout_path, *extra)) == 2
    assert "refused(invalid-arguments)" in capsys.readouterr().err
    assert map_path.read_bytes() == original


@pytest.mark.parametrize("label, argv", [
    ("land without --donor", ["--site", "40,20"]),
    ("land without --site", ["--donor", "d.ted"]),
    ("land with neither", []),
])
def test_a_land_run_requires_its_own_pair(tmp_path, capsys, label, argv):
    assert tedmap.main(["skirmish-enable", str(tmp_path / "m.ted"),
                        *argv]) == 2
    assert "refused(invalid-arguments)" in capsys.readouterr().err


@pytest.mark.parametrize("label, argv", [
    ("space without --templates", ["--layout", "l.json"]),
    ("space without --layout", ["--templates", "i.json"]),
    ("space with neither", []),
])
def test_a_space_run_requires_its_own_pair(tmp_path, capsys, label, argv):
    assert tedmap.main(["skirmish-enable", str(tmp_path / "m.ted"),
                        "--kind", "space", *argv]) == 2
    assert "refused(invalid-arguments)" in capsys.readouterr().err


def test_the_space_cli_refuses_the_unflipped_flag_with_a_receipt(
        tmp_path, gates, capsys):
    """The space seed flag forced False, so a REAL space run refuses."""
    gates.setattr(ted_skirmish, "SPACE_SKIRMISH_SEED_VERIFIED", False)
    map_path, index_path, layout_path = space_cli_env(tmp_path, gates)
    original = map_path.read_bytes()
    report = tmp_path / "r.json"
    assert tedmap.main(space_argv(map_path, index_path, layout_path,
                                  "--report", str(report))) == 1
    assert "refused(space-seed-unverified)" in capsys.readouterr().err
    assert map_path.read_bytes() == original
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["operation"] == "skirmish-enable"
    assert receipt["kind"] == "space" and receipt["donor"] is None
    assert receipt["layout"] == {"teams": 2, "records": RECORDS_PER_RUN}
    assert receipt["promoted"] is False and receipt["dry_run"] is False
    assert receipt["error_class"] == "space-seed-unverified"


def test_the_space_cli_dry_run_stages_gates_and_installs_nothing(
        tmp_path, gates, capsys):
    """Section 5.3: exempt the write flags, install nothing, exit 0."""
    map_path, index_path, layout_path = space_cli_env(tmp_path, gates)
    original = map_path.read_bytes()
    report = tmp_path / "r.json"
    assert tedmap.main(space_argv(map_path, index_path, layout_path,
                                  "--dry-run", "--report", str(report))) == 0
    assert "skirmish-enabled" in capsys.readouterr().out
    assert map_path.read_bytes() == original
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["dry_run"] is True and receipt["promoted"] is False
    assert receipt["error_class"] is None
    assert len(receipt["teams"]) == 2
    assert receipt["sha256_after"] != receipt["sha256_before"]
    assert receipt["start_positions"] == {"count": 2, "action": "inserted"}


def test_the_space_cli_promotes_once_both_flags_are_on(tmp_path, gates,
                                                       capsys):
    gates.setattr(ted_skirmish, "SPACE_SKIRMISH_SEED_VERIFIED", True)
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", True)
    map_path, index_path, layout_path = space_cli_env(tmp_path, gates)
    original = map_path.read_bytes()
    assert tedmap.main(space_argv(map_path, index_path, layout_path,
                                  "--backup")) == 0
    written = map_path.read_bytes()
    assert written == ted_skirmish.stage_space(
        original, layout(), load_space_index(tmp_path)).staged_bytes
    backups = list(tmp_path.glob("space.ted.*"))
    assert len(backups) == 1 and backups[0].read_bytes() == original


def test_the_space_cli_reports_loader_faults_as_exit_two(tmp_path, gates,
                                                         capsys):
    map_path, index_path, layout_path = space_cli_env(tmp_path, gates)
    layout_path.write_text("{not json", encoding="utf-8")
    assert tedmap.main(space_argv(map_path, index_path, layout_path)) == 2
    assert "refused(invalid-layout)" in capsys.readouterr().err

    layout_path.write_text(json.dumps(LAYOUT_DOC), encoding="utf-8")
    index_path.write_text("{}", encoding="utf-8")
    assert tedmap.main(space_argv(map_path, index_path, layout_path)) == 2
    assert "refused(invalid-template-index)" in capsys.readouterr().err


# --- the three new --dry-run rows (section 5.3) ------------------------------


def test_the_land_skirmish_dry_run_writes_nothing_and_exits_zero(
        tmp_path, capsys):
    map_path = tmp_path / "campaign.ted"
    donor_path = tmp_path / "donor.ted"
    original = sk._land(sk.TARGET_RECORDS)
    map_path.write_bytes(original)
    donor_path.write_bytes(sk._donor())
    report = tmp_path / "r.json"
    assert tedmap.main(sk._argv(map_path, donor_path, "--dry-run",
                                "--report", str(report))) == 0
    assert map_path.read_bytes() == original
    assert not list(tmp_path.glob("campaign.ted.*"))
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["dry_run"] is True and receipt["promoted"] is False
    assert receipt["error_class"] is None and len(receipt["teams"]) == 2


def test_the_populate_dry_run_writes_nothing_and_exempts_the_write_flag(
        tmp_path, gates, capsys):
    index_path = write_space_index(tmp_path / "index.json")
    map_path = tmp_path / "blank.ted"
    original = space_map()
    map_path.write_bytes(original)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_numeric_plan(SPACE_CLASSES[0])),
                         encoding="utf-8")
    report = tmp_path / "r.json"
    argv = ["populate", str(plan_path), str(map_path), "--templates",
            str(index_path), "--kind", "space", "--report", str(report)]

    # The real run refuses while FIRST_RECORD_VERIFIED is forced False.
    gates.setattr(ted_populate, "FIRST_RECORD_VERIFIED", False)
    assert tedmap.main(argv) == 1
    assert "refused(first-record-unverified)" in capsys.readouterr().err
    assert map_path.read_bytes() == original
    assert json.loads(report.read_text(encoding="utf-8"))["dry_run"] is False

    assert tedmap.main(argv + ["--dry-run"]) == 0
    assert map_path.read_bytes() == original
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["dry_run"] is True and receipt["promoted"] is False
    assert receipt["error_class"] is None
    assert len(receipt["placements"]) == 1


def test_the_object_create_dry_run_writes_nothing(tmp_path, gates, capsys):
    index_path = write_space_index(tmp_path / "index.json")
    map_path = tmp_path / "blank.ted"
    original = space_map()
    map_path.write_bytes(original)
    report = tmp_path / "r.json"
    assert tedmap.main([
        "object", "create", str(map_path), "--type", SPACE_CLASSES[0],
        "--at", "0,0", "--z", "0", "--templates", str(index_path),
        "--kind", "space", "--dry-run", "--report", str(report)]) == 0
    assert map_path.read_bytes() == original
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["dry_run"] is True and receipt["promoted"] is False
