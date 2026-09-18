import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tedmap  # noqa: E402
from eaw_formats import ted_edit, ted_skirmish  # noqa: E402
from eaw_formats.crc import eaw_crc32  # noqa: E402
from eaw_formats.ted_format import RawBody, parse  # noqa: E402
from eaw_formats.ted_views import MapView  # noqa: E402
from ted_fixtures import (  # noqa: E402
    chunk, file, height_grid, mini, modern_object_record, properties_chunk,
    team_entry)


def _utf16z(text):
    return text.encode("utf-16-le") + b"\x00\x00"


def _header(*, flag=b"\x00", num_players=2, with_flag=True, kind=1):
    minis = (mini(0x01, struct.pack("<I", kind))
             + mini(0x02, struct.pack("<I", num_players))
             + mini(0x03, struct.pack("<I", 0))
             + mini(0x08, _utf16z("OLD"))
             + mini(0x0A, _utf16z("")))
    if with_flag:
        minis += mini(0x12, flag)
    return properties_chunk(minis)


def _land(records, *, header=None, grid=None, team_entries=(), starts=None):
    """A campaign-shaped land map: c0 header, optional raw c3, optional c2
    table, then the c1 wrapper with a 4x4 (80x80 world) height grid."""
    if grid is None:
        # Rows of 512 raw units = 25 world; z rises with y.
        grid = height_grid(4, 4, [0] * 4 + [512] * 4 + [1024] * 4 + [1536] * 4)
    obj_list = chunk(0x01, b"".join(records), container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    roots = [header or _header()]
    if starts is not None:
        roots.append(chunk(0x03, starts))
    if team_entries:
        roots.append(chunk(0x02, b"".join(team_entries), container_bit=True))
    roots.append(chunk(0x01, grid + objects, container_bit=True))
    return file(*roots)


def _rec(objectid, name, x, y, z=7.0):
    return modern_object_record(objectid, eaw_crc32(name), (x, y, z),
                                (0.0, 0.0, 0.0))


DONOR_FAMILIES = {
    "Team_00": [("Base_Position_Marker", 1000.0, 1000.0),
                ("Command_Center", 1010.0, 1000.0),
                ("Spawn_Point_Marker", 1000.0, 1020.0),
                ("Spawn_Point_Marker", 1000.0, 1030.0)],
    "Team_01": [("Base_Position_Marker", 3000.0, 3000.0),
                ("Barracks", 2990.0, 3000.0)],
}


def _donor(families=DONOR_FAMILIES, *, extra=()):
    records = [_rec(1, "PROP_TREE", 5.0, 5.0)]
    objectid = 2
    for team, members in families.items():
        for kind, x, y in members:
            records.append(_rec(objectid, f"{team}_{kind}", x, y))
            objectid += 1
    for name, x, y in extra:
        records.append(_rec(objectid, name, x, y))
        objectid += 1
    return _land(records, header=_header(flag=b"\x01", num_players=6))


TARGET_RECORDS = [_rec(10, "PROP_ROCK", 10.0, 10.0), _rec(12, "PROP_ROCK", 30.0, 10.0)]


def _roster(data):
    ted = parse(data)
    out = []
    for record in ted.find_all((("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C))):
        minis = {m.mini_id: m.payload for m in
                 record.body.children[1].body.children[0].body.minis}
        out.append((struct.unpack("<I", minis[0x00])[0],
                    struct.unpack("<I", minis[0x01])[0],
                    struct.unpack("<fff", minis[0x04]),
                    struct.unpack("<fff", minis[0x15])))
    return out


def _starts(data):
    roots = [r for r in parse(data).roots if r.type_id == 0x03]
    assert len(roots) == 1 and isinstance(roots[0].body, RawBody)
    payload = roots[0].body.payload
    count = struct.unpack_from("<I", payload)[0]
    return [struct.unpack_from("<ff", payload, 4 + 8 * i) for i in range(count)]


def _flag(data):
    header = next(r for r in parse(data).roots if r.type_id == 0)
    return next(m.payload for m in header.body.minis if m.mini_id == 0x12)


# --- the transaction ---------------------------------------------------------

def test_stage_clears_map_custom_when_the_header_carries_it():
    # A File > New canvas carries c:0 m:0x0B = 1 (Custom Maps only, C2 2026-09-17).
    header = properties_chunk(
        mini(0x01, struct.pack("<I", 1)) + mini(0x02, struct.pack("<I", 2))
        + mini(0x03, struct.pack("<I", 0)) + mini(0x08, _utf16z("OLD"))
        + mini(0x0A, _utf16z("")) + mini(0x0B, bytes([1])) + mini(0x12, bytes([0])))
    target = _land(TARGET_RECORDS, header=header)
    result = ted_skirmish.stage(target, _donor(), [(40.0, 20.0)], scale=0.5)
    view = MapView(parse(result.staged_bytes), kind="land")
    assert view.get("map.custom", {}).to_json()["value"] == 0
    assert result.metadata[0] == ("map.custom", 0, "applied")
    # Without the flag nothing is materialized (the retail shape).
    plain = ted_skirmish.stage(_land(TARGET_RECORDS), _donor(), [(40.0, 20.0)], scale=0.5)
    assert [m[0] for m in plain.metadata] == [
        "map.num_players", "map.levels", "map.game_types"]


def test_stage_transplants_families_sets_flag_and_starts():
    target = _land(TARGET_RECORDS)
    result = ted_skirmish.stage(
        target, _donor(), [(40.0, 20.0), (60.0, 60.0)], scale=0.5,
        name="TEXT_MAP_X")
    staged = result.staged_bytes

    # Header fields through the typed engine.
    view = MapView(parse(staged), kind="land")
    assert view.get("map.num_players", {}).to_json()["value"] == 6
    assert view.get("map.levels", {}).to_json()["value"] == 5
    assert view.get("map.game_types", {}).to_json()["value"] == "control"
    assert view.get("map.name", {}).to_json()["value"] == "TEXT_MAP_X"
    assert [m[0] for m in result.metadata] == [
        "map.num_players", "map.levels", "map.game_types", "map.name"]
    assert all(status == "applied" for _, _, status in result.metadata)

    # The flag, the c:3 root (directly after c:0) and its coordinates.
    assert _flag(staged) == b"\x01"
    assert result.skirmish_flag == {"before": 0, "after": 1}
    assert [r.type_id for r in parse(staged).roots][:2] == [0x00, 0x03]
    assert _starts(staged) == [(40.0, 20.0), (60.0, 60.0)]
    assert result.start_positions == {"count": 2, "action": "inserted"}

    # Records: originals untouched, six family records appended with fresh
    # ids (max+1), re-sited about the anchor at scale, z from the grid.
    roster = _roster(staged)
    assert roster[:2] == _roster(target)
    appended = roster[2:]
    assert [r[0] for r in appended] == [13, 14, 15, 16, 17, 18]
    crcs = [r[1] for r in appended]
    assert crcs == [eaw_crc32(f"{t}_{k}") for t, ms in DONOR_FAMILIES.items()
                    for k, _, _ in ms]
    positions = [r[2] for r in appended]
    assert positions[0][:2] == (40.0, 20.0)          # the anchor itself
    assert positions[1][:2] == (45.0, 20.0)          # +10 * 0.5
    assert positions[2][:2] == (40.0, 30.0)          # +20 * 0.5
    assert positions[4][:2] == (60.0, 60.0)
    assert positions[5][:2] == (55.0, 60.0)
    # z: rows 25 world apart -> y 20 samples 25, y 30 samples 37.5.
    assert positions[0][2] == pytest.approx(25.0)
    assert positions[2][2] == pytest.approx(37.5)
    assert all(r[2] == r[3] for r in appended)       # 0x15 mirrors 0x04
    assert result.prior_count == 2
    assert [t.team for t in result.teams] == ["Team_00", "Team_01"]
    assert result.teams[0].kinds == {
        "Base_Position_Marker": 1, "Command_Center": 1, "Spawn_Point_Marker": 2}
    assert result.teams[0].objectids == (13, 14, 15, 16)
    assert result.team_table == "unchanged"
    assert not [r for r in parse(staged).roots if r.type_id == 0x02]

    # Round trip.
    assert parse(staged).to_bytes(use_cache=False) == staged


def test_stage_is_deterministic_and_leaves_the_input_untouched():
    target = _land(TARGET_RECORDS)
    before = bytes(target)
    first = ted_skirmish.stage(target, _donor(), [(40.0, 20.0), (60.0, 60.0)])
    second = ted_skirmish.stage(target, _donor(), [(40.0, 20.0), (60.0, 60.0)])
    assert first.staged_bytes == second.staged_bytes
    assert target == before


def test_stage_replaces_an_existing_start_root_in_place():
    old = struct.pack("<I", 1) + struct.pack("<ff", 1.0, 2.0)
    target = _land(TARGET_RECORDS, starts=old)
    result = ted_skirmish.stage(target, _donor(), [(40.0, 20.0)])
    assert result.start_positions == {"count": 1, "action": "replaced"}
    assert _starts(result.staged_bytes) == [(40.0, 20.0)]
    assert len(result.teams) == 1


def test_stage_rebuilds_the_team_table_for_an_assignable_family_class():
    families = dict(DONOR_FAMILIES)
    families["Team_00"] = families["Team_00"] + [("Base Shield", 1000.0, 1010.0)]
    assert eaw_crc32("TEAM_00_BASE SHIELD") in ted_skirmish.team_name_table()
    pad = _rec(10, "SKIRMISH_BUILD_PAD", 10.0, 10.0)
    target = _land([pad, TARGET_RECORDS[1]],
                   team_entries=(team_entry(10, key=eaw_crc32("SKIRMISH_BUILD_PAD"),
                                            vec=(0.125, 0.125)),))
    result = ted_skirmish.stage(target, _donor(families), [(40.0, 20.0), (60.0, 60.0)])
    assert result.team_table == "rebuilt"
    entries = parse(result.staged_bytes).find_all((("c", 0x02), ("c", 0x0B)))
    ids = [struct.unpack("<I", next(m.payload for m in e.body.minis
                                    if m.mini_id == 0x0C))[0] for e in entries]
    # The pad keeps its entry; the shield (Team_00's fifth record) gains one.
    assert ids == [10, 17]


def test_stage_creates_the_team_table_when_the_target_has_none():
    families = {"Team_00": [("Base_Position_Marker", 0.0, 0.0),
                            ("Base_Shield_Small", 4.0, 0.0)]}
    result = ted_skirmish.stage(_land(TARGET_RECORDS), _donor(families), [(40.0, 20.0)])
    assert result.team_table == "created"
    roots = [r.type_id for r in parse(result.staged_bytes).roots]
    assert roots == [0x00, 0x03, 0x02, 0x01]


def test_stage_header_edits_can_be_switched_off():
    result = ted_skirmish.stage(
        _land(TARGET_RECORDS), _donor(), [(40.0, 20.0)],
        num_players=None, levels=None, game_types=None)
    assert result.metadata == ()
    view = MapView(parse(result.staged_bytes), kind="land")
    assert view.get("map.num_players", {}).to_json()["value"] == 2


@pytest.mark.parametrize("label, mutate, error_class", [
    ("no flag mini",
     lambda: dict(target=_land(TARGET_RECORDS, header=_header(with_flag=False))),
     "header-flag-absent"),
    ("space target",
     lambda: dict(target=_land(TARGET_RECORDS, header=_header(kind=2))),
     "kind-mismatch"),
    ("target already teamed",
     lambda: dict(target=_land(TARGET_RECORDS + [
         _rec(20, "Team_00_Command_Center", 10.0, 10.0)])),
     "already-teamed"),
    ("donor lacks Team_01",
     lambda: dict(donor=_donor({"Team_00": DONOR_FAMILIES["Team_00"]})),
     "donor-team-missing"),
    ("donor family without an anchor",
     lambda: dict(donor=_donor({"Team_00": [("Barracks", 0.0, 0.0)],
                                "Team_01": DONOR_FAMILIES["Team_01"]})),
     "donor-team-missing"),
    ("site off the heightfield",
     lambda: dict(sites=[(40.0, 20.0), (500.0, 500.0)]),
     "position-outside-terrain"),
    ("no sites", lambda: dict(sites=[]), "invalid-site"),
    ("non-numeric site", lambda: dict(sites=[("a", 1.0)]), "invalid-site"),
    ("zero scale", lambda: dict(scale=0.0), "invalid-site"),
    ("two start roots",
     lambda: dict(target=_land(TARGET_RECORDS, starts=b"\x00" * 4)
                  .replace(chunk(0x03, b"\x00" * 4), chunk(0x03, b"\x00" * 4) * 2)),
     "structure-ambiguous"),
])
def test_stage_refusals(label, mutate, error_class):
    kwargs = dict(target=_land(TARGET_RECORDS), donor=_donor(),
                  sites=[(40.0, 20.0), (60.0, 60.0)], scale=1.0)
    kwargs.update(mutate())
    with pytest.raises(ted_skirmish.SkirmishRefusal) as excinfo:
        ted_skirmish.stage(kwargs["target"], kwargs["donor"], kwargs["sites"],
                           scale=kwargs["scale"])
    assert excinfo.value.error_class == error_class


def test_stage_surfaces_a_typed_field_refusal():
    header = properties_chunk(mini(0x01, struct.pack("<I", 1)) + mini(0x12, b"\x00"))
    with pytest.raises(ted_edit.FieldAbsent):
        ted_skirmish.stage(_land(TARGET_RECORDS, header=header), _donor(),
                           [(40.0, 20.0)], levels=None, game_types=None)


def test_donor_families_census_ignores_unknown_kinds_unless_named():
    donor = _donor(extra=[("Team_00_Cantina", 1005.0, 1005.0)])
    plain = ted_skirmish.donor_families(donor)
    assert [n for n, _ in plain["Team_00"]] == [
        "Team_00_Base_Position_Marker", "Team_00_Command_Center",
        "Team_00_Spawn_Point_Marker", "Team_00_Spawn_Point_Marker"]
    named = ted_skirmish.donor_families(donor, extra_names=("Team_00_Cantina",))
    assert [n for n, _ in named["Team_00"]][-1] == "Team_00_Cantina"


# --- the CLI ---------------------------------------------------------------

def _argv(map_path, donor_path, *extra):
    return ["skirmish-enable", str(map_path), "--donor", str(donor_path),
            "--site", "40,20", "--site", "60,60", *extra]


def test_cli_promotes_atomically_with_receipt_and_backup(tmp_path, capsys):
    map_path = tmp_path / "campaign.ted"
    donor_path = tmp_path / "donor.ted"
    original = _land(TARGET_RECORDS)
    map_path.write_bytes(original)
    donor_path.write_bytes(_donor())
    report = tmp_path / "receipt.json"
    code = tedmap.main(_argv(map_path, donor_path, "--scale", "0.5",
                             "--name", "TEXT_MAP_X", "--backup",
                             "--report", str(report)))
    assert code == 0
    out = capsys.readouterr().out
    assert "skirmish-enabled" in out and "2 team(s), 6 record(s)" in out
    written = map_path.read_bytes()
    assert written == ted_skirmish.stage(
        original, _donor(), [(40.0, 20.0), (60.0, 60.0)], scale=0.5,
        name="TEXT_MAP_X").staged_bytes
    backups = list(tmp_path.glob("campaign.ted.*"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["operation"] == "skirmish-enable"
    assert receipt["promoted"] is True and receipt["error_class"] is None
    assert receipt["sites"] == [[40.0, 20.0], [60.0, 60.0]]
    assert receipt["start_positions"] == {"count": 2, "action": "inserted"}
    assert receipt["skirmish_flag"] == {"before": 0, "after": 1}
    assert [t["team"] for t in receipt["teams"]] == ["Team_00", "Team_01"]
    assert receipt["teams"][0]["objectids"] == [13, 14, 15, 16]
    assert receipt["team_table"] == "unchanged"
    assert receipt["metadata"][3] == {
        "field": "map.name", "value": "TEXT_MAP_X", "status": "applied"}
    assert receipt["sha256_after"] != receipt["sha256_before"]


def test_cli_refusal_exits_one_with_receipt_and_no_write(tmp_path, capsys):
    map_path = tmp_path / "campaign.ted"
    donor_path = tmp_path / "donor.ted"
    original = _land(TARGET_RECORDS)
    map_path.write_bytes(original)
    donor_path.write_bytes(_donor({"Team_00": DONOR_FAMILIES["Team_00"]}))
    report = tmp_path / "receipt.json"
    code = tedmap.main(_argv(map_path, donor_path, "--report", str(report)))
    assert code == 1
    assert "refused(donor-team-missing)" in capsys.readouterr().err
    assert map_path.read_bytes() == original
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["promoted"] is False
    assert receipt["error_class"] == "donor-team-missing"
    assert "teams" not in receipt


def test_cli_extra_names_file_extends_the_census(tmp_path):
    map_path = tmp_path / "campaign.ted"
    donor_path = tmp_path / "donor.ted"
    map_path.write_bytes(_land(TARGET_RECORDS))
    donor_path.write_bytes(_donor(extra=[("Team_00_Cantina", 1005.0, 1005.0)]))
    names = tmp_path / "names.txt"
    names.write_text("Team_00_Cantina\n\n", encoding="utf-8")
    report = tmp_path / "receipt.json"
    assert tedmap.main(_argv(map_path, donor_path, "--names", str(names),
                             "--report", str(report))) == 0
    receipt = json.loads(report.read_text(encoding="utf-8"))
    assert receipt["teams"][0]["kinds"]["Cantina"] == 1


@pytest.mark.parametrize("bad", ["40", "a,b", "1,2,3"])
def test_cli_site_argument_shape_is_a_usage_error(tmp_path, bad):
    with pytest.raises(SystemExit) as excinfo:
        tedmap.main(["skirmish-enable", str(tmp_path / "m.ted"),
                     "--donor", str(tmp_path / "d.ted"), "--site", bad])
    assert excinfo.value.code == 2


def test_cli_unreadable_inputs_and_report_alias_exit_two(tmp_path, capsys):
    map_path = tmp_path / "campaign.ted"
    donor_path = tmp_path / "donor.ted"
    map_path.write_bytes(_land(TARGET_RECORDS))
    assert tedmap.main(_argv(map_path, donor_path)) == 2
    assert "cannot read input" in capsys.readouterr().err
    donor_path.write_bytes(_donor())
    assert tedmap.main(_argv(map_path, donor_path, "--report", str(map_path))) == 2
    assert "invalid-report-path" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.backup*"))
    map_path.write_bytes(b"not a ted")
    assert tedmap.main(_argv(map_path, donor_path)) == 2
