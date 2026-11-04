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
    ("Team_00_Reinforcement_Point_Plus2_Cap", (), False, Kind.REINFORCEMENT),     # G4 (E4)
    ("team_02_reinforcement_point", (), False, Kind.REINFORCEMENT),
    ("Team_01_Reinforcement_Point_Plus2_Cap", ("CAPTURE_POINT",), True, Kind.REINFORCEMENT),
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
    reinforcement = gameplay.KIND_CONFIDENCE[Kind.REINFORCEMENT]
    # In-game session 2 (2026-11-02): the 250 drop radius is OBSERVED; session 3 (2026-11-03): no capacity added.
    assert reinforcement == ("OBSERVED; capture, Team ownership at start for Rebel, Empire and "
                             "Consortium, and a drop radius of about 250, OBSERVED (E4); no unit capacity added, "
                             "OBSERVED (session 3, FoC land)")
    assert set(gameplay.KIND_LABELS) == set(Kind)


def test_team_reinforcement_point_is_the_teams_reinforcement_point():
    """G4 (E4): a Team_NN_Reinforcement_Point* is a reinforcement point
    grouped under its team; the space rules keep it Team family (no space
    map places a reinforcement point, E12)."""
    doc, provider = _map([record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=2),
                          record(2, "Team_00_Reinforcement_Point_Plus2_Cap", (120, 100, 0), owner=2),
                          record(3, "Reinforcement_Point_Plus2_Cap", (300, 300, 0), owner=2)])
    report = marker_report(doc, provider)
    row = report.row(2)
    assert row.kind is Kind.REINFORCEMENT and row.team == 0 and row.player == ("team", 0)
    assert report.row(3).kind is Kind.REINFORCEMENT and report.row(3).team is None
    assert report.teams == {0: (1, 2)}
    assert classify("Team_00_Reinforcement_Point_Plus2_Cap", frozenset(), False, "space") is Kind.TEAM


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
    # Only the G1 owner warnings: faction-owned base markers and a faction-owned pad.
    assert [(w.code, w.objectids) for w in report.warnings] == [
        ("team-owner", (2,)), ("team-owner", (7,)), ("faction-start-object", (3,))]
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
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=2),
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


# G1 (ruling, 2026-11-01; E2 a and b OBSERVED in game): the owner warnings.
NEUTRAL = FACTIONS.index("Neutral")
E2A = "OBSERVED (E2 a)"
E2A_SPACE = "THEORY on space (E2 a was run on land; TED-Edit cannot set a space owner to test it)"


def _owner_warnings(report):
    found = {}
    for warning in report.warnings:
        if warning.code in ("team-owner", "team-spawn-owner", "faction-start-object"):
            found.setdefault(warning.code, []).append(warning)
    return found


def _owners_map():
    return [
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=1),             # rule 1
        record(2, "Team_00_Reinforcement_Point_Plus2_Cap", (120, 100, 0), owner=0),    # rule 1 (G4: a reinforcement point)
        record(3, "Team_00_Spawn_Point_Marker", (130, 100, 0), owner=1),               # rule 2: every spawn
        record(4, "Team_01_Base_Position_Marker", (500, 500, 0), owner=NEUTRAL),
        record(5, "Team_01_Spawn_Point_Marker", (510, 500, 0), owner=0),               # rule 2: 1 of 3
        record(6, "Team_01_Spawn_Point_Marker", (520, 500, 0), owner=NEUTRAL),
        record(7, "Team_01_Spawn_Point_Marker", (530, 500, 0)),                       # no owner: usable
        record(8, "Reinforcement_Point_Plus2_Cap", (300, 300, 0), owner=0),            # rule 3
        record(9, "Skirmish_Build_Pad", (310, 300, 0), owner=1, pad=True),             # rule 3
        record(10, "Bunker_Pad", (320, 300, 0), owner=0, pad=True),                    # rule 3 (any pad)
        record(11, "Reinforcement_Point_Plus2_Cap", (330, 300, 0), owner=NEUTRAL),
        record(12, "Skirmish_Build_Pad", (340, 300, 0), owner=NEUTRAL, pad=True),
        record(13, "Skirmish_Build_Pad", (350, 300, 0), pad=True),
        record(14, "Garrison_Bunker_Capturable", (360, 300, 0), owner=0),              # a capture point: not rule 3
        record(15, "Skirmish_Build_Pad", (370, 300, 0), owner=7, pad=True),            # past the factions: C4's error
    ]


def test_owner_warnings_invert_c4():
    """G1: a non-Neutral Team marker, a non-Neutral spawn marker and a
    faction-owned reinforcement point or pad on a FoC (team-layout) land map."""
    doc, provider = _map(_owners_map())
    found = _owner_warnings(marker_report(doc, provider))
    [team] = found["team-owner"]
    assert team.objectids == (1, 2) and team.confidence == E2A
    assert team.message == ("Team_00: 2 Team markers are owned by Empire, Rebel, not Neutral: shipped maps keep "
                            "every Team marker Neutral, and in game a faction-owned Team structure marker still "
                            "served its team (OBSERVED, E2 a)")
    every, some = found["team-spawn-owner"]
    # Session 1 (2026-11-02): OBSERVED for the team's own faction too.
    assert every.objectids == (3,) and every.confidence == SPLIT
    assert every.message == ("Team_00: its spawn marker is owned by Empire, not Neutral: the game does not use a "
                             "non-Neutral spawn marker, so the team gets no starting units "
                             "(OBSERVED, E2 a, whichever faction owns it)")
    # Sessions 1 and 3 (2026-11-02, 2026-11-03): with some Neutral the team still got its starting units; in
    # session 3's layout (Empire first, two Neutral after) at the last Neutral marker.
    assert some.objectids == (5,) and some.confidence == (
        "partly OBSERVED (E2, sessions 1 and 3: the team still gets starting units; with an Empire marker first in "
        "file order and two Neutral after it they arrived at the last Neutral one and the Empire one went unused; "
        "other layouts THEORY)")
    assert some.message == ("Team_01: 1 of 3 spawn markers is owned by Rebel, not Neutral: with every spawn marker "
                            "non-Neutral the game used none (OBSERVED, E2 a); with some Neutral the team still got its "
                            "starting units (OBSERVED, E2, sessions 1 and 3); with an Empire marker first in file "
                            "order and two Neutral after it they arrived at the last Neutral one and the Empire one "
                            "went unused (OBSERVED, session 3); other layouts THEORY")
    starts = found["faction-start-object"]
    assert [w.objectids for w in starts] == [(8,), (9,), (10,)]
    # Ruling: reinforcement points and the bunker pad OBSERVED; the build pad THEORY (fogged; session 3:
    # copied pads did not appear whatever their owner).
    assert [w.confidence for w in starts] == ["OBSERVED (E2 b)", "THEORY (E2 b: the faction-owned build pad's "
                                              "area was fogged; session 3: copied pads at the edge of sight did "
                                              "not appear, Neutral or Rebel-owned)", "OBSERVED (E2 b)"]
    assert starts[0].message == ("REINFORCEMENT_POINT_PLUS2_CAP (8) is a reinforcement point owned by Rebel, not "
                                 "Neutral: on a FoC map a faction-owned reinforcement point or pad is not present at "
                                 "game start (OBSERVED, E2 b)")
    assert starts[1].message.startswith("SKIRMISH_BUILD_PAD (9) is a build pad owned by Empire, not Neutral")
    assert starts[1].message.endswith("(THEORY for a build pad: its area was fogged in E2 b, and in session 3 copied "
                                      "pads at the edge of sight did not appear, Neutral or Rebel-owned)")
    assert starts[2].message.startswith("BUNKER_PAD (10) is a bunker pad owned by Rebel")
    assert starts[2].message.endswith("(OBSERVED, E2 b)")
    # The past-factions owner stays its own warning, never also an owner warning.
    report = marker_report(doc, provider)
    assert next(w for w in report.warnings if w.code == "owner-past-factions").objectids == (15,)


def test_owner_warnings_need_neutral_and_the_team_layout():
    objects = _owners_map()
    # Neutral everywhere: nothing.
    neutral = [record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=NEUTRAL),
               record(3, "Team_00_Spawn_Point_Marker", (130, 100, 0), owner=NEUTRAL),
               record(8, "Reinforcement_Point_Plus2_Cap", (300, 300, 0), owner=NEUTRAL)]
    doc, provider = _map(neutral)
    assert _owner_warnings(marker_report(doc, provider)) == {}
    # The EaW layout (no Team base marker): its faction-owned pads and points start held (E2 c), so no owner warning.
    doc, provider = _map([o for k, o in enumerate(objects) if k not in (0, 3)])
    assert _owner_warnings(marker_report(doc, provider)) == {}
    # No game XML (no faction list): no owner is judged.
    doc = gameplay_map(objects)
    report = marker_report(doc, provider_for(doc, xml=False, names=("Team_00_Base_Position_Marker",
                                                                    "Team_00_Spawn_Point_Marker")))
    assert _owner_warnings(report) == {}
    # A faction list with no Neutral: no owner is judged.
    rows = gameplay.classify_objects(doc, gameplay.TypeTable(provider_for(doc), "land"), doc.pad_ids())
    report = gameplay.build_report(rows, factions=("Rebel", "Empire"), bounds=None, num_players=None)
    assert _owner_warnings(report) == {}
    assert gameplay.neutral_index(("Rebel", "Empire")) is None
    assert gameplay.neutral_index(FACTIONS) == NEUTRAL and gameplay.neutral_index(None) is None


def test_spawn_usable_is_one_rule():
    assert gameplay.spawn_usable(NEUTRAL, NEUTRAL) and gameplay.spawn_usable(None, NEUTRAL)
    assert gameplay.spawn_usable(0, None)          # no Neutral known: never judged
    assert not gameplay.spawn_usable(0, NEUTRAL) and not gameplay.spawn_usable(9, NEUTRAL)


def test_owner_warnings_on_space_are_theory():
    from gameplay_helpers import space_gameplay_map, space_provider_for
    doc = space_gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (-1000., -1000., 0.), owner=NEUTRAL),
        record(2, "Team_00_Spawn_Point_Marker", (-900., -1000., 0.), owner=1),
        record(3, "Team_00_Space_Station", (-1000., -900., 0.), owner=0),
        record(4, "Skirmish_Build_Pad", (0., 0., 0.), owner=0, pad=True)])
    found = _owner_warnings(marker_report(doc, space_provider_for(doc)))
    assert sorted(found) == ["team-owner", "team-spawn-owner"]       # no rule 3 on space
    assert all(w.confidence == E2A_SPACE for ws in found.values() for w in ws)
    assert found["team-spawn-owner"][0].message.endswith("(THEORY on space: E2 a was run on land, and TED-Edit "
                                                         "cannot set a space owner to test it)")


def test_mixed_spawn_owner_warning_on_space_claims_nothing():
    """a team with some Neutral spawn markers
    states the FoC land skirmish observations as such on space, not as
    OBSERVED."""
    from gameplay_helpers import space_gameplay_map, space_provider_for
    doc = space_gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (-1000., -1000., 0.), owner=NEUTRAL),
        record(2, "Team_00_Spawn_Point_Marker", (-900., -1000., 0.), owner=1),
        record(3, "Team_00_Spawn_Point_Marker", (-800., -1000., 0.), owner=NEUTRAL)])
    found = _owner_warnings(marker_report(doc, space_provider_for(doc)))
    (warning,) = found["team-spawn-owner"]
    assert warning.confidence == E2A_SPACE and "OBSERVED" not in warning.message
    assert warning.message == ("Team_00: 1 of 2 spawn markers is owned by Empire, not Neutral: on FoC land skirmish "
                               "maps the game used none with every spawn marker non-Neutral, and the team still "
                               "got its starting units with some Neutral (THEORY on space: E2 a was run on land, and "
                               "TED-Edit cannot set a space owner to test it)")



def test_spawn_owner_warning_agrees_with_the_opening():
    """Review M2: only finite spawn markers count, as for the openings.
    a review (one owner): the warning never says where the opening
    goes; tactical.openings alone places it and labels it."""
    doc, provider = _map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=NEUTRAL),
        record(2, "Team_00_Spawn_Point_Marker", (float("nan"), 100, 0), owner=NEUTRAL),
        record(3, "Team_00_Spawn_Point_Marker", (130, 100, 0), owner=1),
        record(4, "Team_01_Spawn_Point_Marker", (530, 500, 0), owner=1)])
    found = _owner_warnings(marker_report(doc, provider))
    first, second = found["team-spawn-owner"]
    assert first.objectids == (3,) and first.message.startswith("Team_00: its spawn marker is owned by Empire")
    assert first.confidence == SPLIT
    assert second.objectids == (4,)
    assert second.message.endswith("so the team gets no starting units (OBSERVED, E2 a, whichever faction owns it)")


SPLIT = "OBSERVED (E2 a), whichever faction owns it"
SPLIT_SAID = "OBSERVED, E2 a, whichever faction owns it"


def test_owner_warnings_on_a_campaign_map_are_theory():
    """Ruling (2026-11-01): E2 ran on skirmish maps, so on a
    FoC-layout campaign map every owner warning is THEORY."""
    objects = _owners_map() + [record(20, "Attacker Entry Position", (400, 400, 0))]
    doc, provider = _map(objects)
    assert gameplay.campaign_map(doc) and not gameplay.campaign_map(_map(_owners_map())[0])
    found = _owner_warnings(marker_report(doc, provider))
    assert sorted(found) == ["faction-start-object", "team-owner", "team-spawn-owner"]
    campaign = "THEORY on a campaign map (E2 was run on skirmish maps)"
    for warnings in found.values():
        for warning in warnings:
            assert warning.confidence == campaign, warning
            assert "OBSERVED" not in warning.message, warning
    assert found["team-owner"][0].message.endswith("(THEORY on a campaign map: E2 was run on skirmish maps)")


def test_spawn_owner_warnings_make_no_placement_claim():
    """the classifier's spawn-owner warning states no opening
    placement in any case (with or without a base marker, all or some
    owned, land, space or campaign); tactical.openings is the one owner."""
    from gameplay_helpers import space_gameplay_map, space_provider_for
    cases = [
        _map([record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=NEUTRAL),
              record(2, "Team_00_Spawn_Point_Marker", (130, 100, 0), owner=1)]),
        _map([record(2, "Team_00_Spawn_Point_Marker", (130, 100, 0), owner=1),
              record(3, "Team_00_Spawn_Point_Marker", (140, 100, 0), owner=NEUTRAL),
              record(4, "Team_01_Base_Position_Marker", (500, 500, 0), owner=NEUTRAL)]),
        _map([record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=NEUTRAL),
              record(2, "Team_00_Spawn_Point_Marker", (130, 100, 0), owner=1),
              record(3, "Team_00_Spawn_Point_Marker", (140, 100, 0), owner=NEUTRAL),
              record(9, "Attacker Entry Position", (300, 300, 0))]),
    ]
    space = space_gameplay_map([record(1, "Team_00_Base_Position_Marker", (-1000., -1000., 0.), owner=NEUTRAL),
                                record(2, "Team_00_Spawn_Point_Marker", (-900., -1000., 0.), owner=1)])
    cases.append((space, space_provider_for(space)))
    seen = 0
    for doc, provider in cases:
        for warning in _owner_warnings(marker_report(doc, provider)).get("team-spawn-owner", ()):
            seen += 1
            text = warning.message.lower()
            assert "camera" not in text and "opening" not in text and "base marker" not in text, warning.message
    assert seen == 4
