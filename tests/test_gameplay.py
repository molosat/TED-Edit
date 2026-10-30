"""Phase 7 W6: gameplay marker classification and the marker report (verification criteria)."""
import pytest

from tededit import gameplay
from tededit.gameplay import Kind, classify, marker_report
from gameplay_helpers import FACTIONS, gameplay_map, provider_for, record
from editing_helpers import fake_provider, pad_map


@pytest.mark.parametrize("name, behaviours, is_pad, kind", [
    ("Team_00_Base_Position_Marker", (), False, Kind.START),
    ("TEAM_07_BASE_POSITION_MARKER", (), False, Kind.START),
    ("team_03_base_position_marker", (), False, Kind.START),
    ("Team_01_Spawn_Point_Marker", (), False, Kind.TEAM),
    ("TEAM_02_BUILDPADS_POSITION", (), True, Kind.TEAM),          # the team family wins
    ("Team_00_Reinforcement_Point_Plus2_Cap", (), False, Kind.TEAM),
    ("Reinforcement_Point", (), False, Kind.REINFORCEMENT),
    ("REINFORCEMENT_POINT_PLUS5_CAP", (), False, Kind.REINFORCEMENT),
    ("Skirmish_Build_Pad", ("TACTICAL_BUILD_OBJECTS",), True, Kind.PAD),
    ("ANY_NAME", (), True, Kind.PAD),
    ("Garrison_Bunker_Capturable", ("CAPTURE_POINT", "GARRISON"), False, Kind.CAPTURE),
    ("Prop_Rock", ("LAND_OBSTACLE",), False, None),
    ("Team_0_Base_Position_Marker", (), False, None),             # not two digits
    ("Base_Position_Marker", (), False, None),
])
def test_classify_table_rows(name, behaviours, is_pad, kind):
    assert classify(name, frozenset(behaviours), is_pad) is kind


def test_kind_values_and_labels():
    # M9 Decision 1: the enum grows with the space kinds; the land kinds are the pinned fact.
    assert [k.value for k in gameplay.LAND_KINDS] == ["start", "team", "reinforcement", "pad", "capture"]
    assert gameplay.KIND_CONFIDENCE[Kind.REINFORCEMENT].endswith("THEORY (E4)")
    assert set(gameplay.KIND_LABELS) == set(Kind)


def _map(objects, **options):
    doc = gameplay_map(objects, **options)
    return doc, provider_for(doc)


def test_rows_group_by_team_then_owner():
    doc, provider = _map([
        record(1, "Team_01_Spawn_Point_Marker", (300, 300, 0), owner=2),
        record(2, "Team_00_Base_Position_Marker", (100, 100, 0), owner=1),
        record(3, "Skirmish_Build_Pad", (200, 200, 0), owner=0, pad=True),
        record(4, "Garrison_Bunker_Capturable", (220, 200, 0), owner=1),
        record(5, "Prop_Rock", (240, 200, 0), owner=1),
        record(6, "Reinforcement_Point_Plus2_Cap", (260, 200, 0)),
        record(7, "Team_01_Base_Position_Marker", (500, 500, 0), owner=0),
    ])
    report = marker_report(doc, provider)
    assert [(r.objectid, r.kind) for r in report.rows] == [
        (1, Kind.TEAM), (2, Kind.START), (3, Kind.PAD), (4, Kind.CAPTURE), (6, Kind.REINFORCEMENT), (7, Kind.START)]
    groups = {r.objectid: r.player for r in report.rows}
    assert groups[1] == groups[7] == ("team", 1) and groups[2] == ("team", 0)
    assert groups[3] == ("owner", 0) and groups[4] == ("owner", 1) and groups[6] == ("owner", None)
    assert report.teams == {0: (2,), 1: (1, 7)}
    assert gameplay.player_label(("team", 1), FACTIONS) == "Team 01"
    assert gameplay.player_label(("owner", 1), FACTIONS) == "Owner 1 (Empire)"
    assert gameplay.player_label(("owner", 9), FACTIONS) == "Owner 9"
    assert gameplay.player_label(("owner", None), FACTIONS) == "No owner"
    ordered = gameplay.player_order(report.rows)
    assert ordered[:2] == [("team", 0), ("team", 1)]
    assert report.consecutive_starts == 2 and report.num_players == 2
    assert report.warnings == ()
    row = next(r for r in report.rows if r.objectid == 4)
    assert row.owner == 1 and row.position == (220., 200., 0.) and row.name.upper() == "GARRISON_BUNKER_CAPTURABLE"


def test_start_gap_and_duplicate_warnings():
    doc, provider = _map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
        record(2, "Team_00_Base_Position_Marker", (120, 100, 0)),
        record(3, "Team_02_Base_Position_Marker", (300, 300, 0)),
    ], num_players=1)
    report = marker_report(doc, provider)
    assert report.consecutive_starts == 1
    codes = {w.code: w for w in report.warnings}
    assert set(codes) == {"start-gap", "start-duplicate"}
    gap, duplicate = codes["start-gap"], codes["start-duplicate"]
    assert gap.objectids == (3,) and gap.confidence == "OBSERVED"
    assert "Team_01" in gap.message and "1 start position" in gap.message
    assert duplicate.objectids == (1, 2) and duplicate.confidence == "OBSERVED"
    assert "Team_00" in duplicate.message and "first" in duplicate.message


def test_player_count_warning_is_observed():
    """E3 (pass55): the lobby lists a map as (num_players), opens that many
    player rows and lists none below 2; the markers do not decide it."""
    objects = [record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
               record(2, "Team_01_Base_Position_Marker", (300, 300, 0))]
    doc, provider = _map(objects, num_players=4)
    report = marker_report(doc, provider)
    (warning,) = report.warnings
    assert warning.code == "player-count" and warning.confidence == "OBSERVED (E3)"
    assert warning.message == ("num_players is 4 but 2 consecutive base markers start the map: the skirmish "
                               "lobby lists it as (4) and opens 4 player rows; a game with more seats filled "
                               "than markers is untested (E3)")
    assert set(warning.objectids) == {1, 2}
    doc, provider = _map(objects, num_players=2)
    assert marker_report(doc, provider).warnings == ()
    doc, provider = _map(objects, num_players=1)
    (warning,) = marker_report(doc, provider).warnings
    assert warning.message.endswith("start the map: the skirmish lobby does not list a map whose "
                                    "num_players is below 2 (E3)")
    doc, provider = _map(objects[:1], num_players=2)
    (warning,) = marker_report(doc, provider).warnings
    assert "lists it as (2) and opens 2 player rows; a game with more seats" in warning.message
    doc, provider = _map([*objects, record(3, "Team_02_Base_Position_Marker", (500, 500, 0))], num_players=2)
    (warning,) = marker_report(doc, provider).warnings
    assert warning.message.endswith("lists it as (2) and opens 2 player rows (E3)")
    # Review fix (M5): a map with no base marker is counted too (spec C5).
    doc, provider = _map([record(1, "Prop_Rock", (100, 100, 0))], num_players=4)
    (warning,) = marker_report(doc, provider).warnings
    assert warning.code == "player-count" and warning.objectids == ()
    assert warning.message.startswith("num_players is 4 but 0 consecutive base markers")
    doc, provider = _map([record(1, "Prop_Rock", (100, 100, 0))], num_players=0)
    assert marker_report(doc, provider).warnings == ()
    # No num_players in the header: the comparison is skipped, and said so.
    doc, provider = _map(objects, num_players=None)
    report = marker_report(doc, provider)
    assert report.num_players is None and report.warnings == ()
    assert any("num_players" in note for note in report.notes)


def test_owner_past_factions_and_outside_bounds():
    doc, provider = _map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=0),
        record(2, "Skirmish_Build_Pad", (200, 200, 0), owner=3, pad=True),       # past Rebel, Empire, Neutral
        record(3, "Garrison_Bunker_Capturable", (10, 200, 0), owner=1),          # x < 20
        record(4, "Prop_Rock", (5, 5, 0), owner=7),                               # not gameplay: ignored
    ], num_players=1)
    report = marker_report(doc, provider)
    codes = {w.code: w for w in report.warnings}
    assert set(codes) == {"owner-past-factions", "outside-bounds"}
    assert codes["owner-past-factions"].objectids == (2,)
    assert codes["owner-past-factions"].confidence == "OBSERVED"
    assert "3 factions" in codes["owner-past-factions"].message
    assert codes["outside-bounds"].objectids == (3,)
    assert "playable" in codes["outside-bounds"].message


def test_without_xml_only_name_rules_apply_and_the_report_says_so():
    doc = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=5),
        record(2, "Garrison_Bunker_Capturable", (200, 200, 0)),
        record(3, "Skirmish_Build_Pad", (220, 200, 0), pad=True),
    ], num_players=1)
    provider = provider_for(doc, xml=False, names=("Team_00_Base_Position_Marker", "Garrison_Bunker_Capturable",
                                                   "Skirmish_Build_Pad"))
    report = marker_report(doc, provider)
    assert [(r.objectid, r.kind) for r in report.rows] == [(1, Kind.START), (3, Kind.PAD)]
    assert report.warnings == ()          # owners past the factions need the faction list
    assert any("game XML" in note for note in report.notes)
    # An unnamed type is never guessed.
    doc = gameplay_map([record(1, "Team_00_Base_Position_Marker", (100, 100, 0))])
    report = marker_report(doc, provider_for(doc, xml=False))
    assert report.rows == ()


def test_pad_map_pads_classified():
    doc = pad_map(pads=(11, 13))
    report = marker_report(doc, fake_provider(doc))
    assert [(r.objectid, r.kind) for r in report.rows] == [(11, Kind.PAD), (13, Kind.PAD)]
    assert doc.pad_ids() == frozenset({11, 13})
    assert doc.pad_ids() is doc.pad_ids()        # one scan per preview


def test_pad_ids_follow_object_edits_and_undo():
    doc = pad_map(pads=(11,))
    provider = fake_provider(doc)
    assert doc.pad_ids() == {11}
    doc.delete_objects([11])
    assert doc.pad_ids() == frozenset()
    doc.undo()
    assert doc.pad_ids() == {11}
    assert [r.objectid for r in marker_report(doc, provider).rows] == [11]


def test_type_table_reads_each_type_once():
    doc, provider = _map([record(i, "Prop_Rock", (100 + i, 100, 0)) for i in range(1, 30)]
                         + [record(40, "Team_00_Base_Position_Marker", (100, 100, 0))])
    table = gameplay.TypeTable(provider, "land")
    calls = []
    original = table._read
    table._read = lambda crc: calls.append(crc) or original(crc)
    marker_report(doc, provider, types=table)
    marker_report(doc, provider, types=table)
    assert len(calls) == 2
