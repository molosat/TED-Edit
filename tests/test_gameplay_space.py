"""Phase 8 M9 verification criteria: the space marker kinds in the one classifier (X9, E12).

Land classification stays Phase 7 W6's exactly (Review Focus 1), but for
ruling G4 (Team reinforcement points); on space
the starbases and Team_NN base markers are starts, the spawn and entry
markers, the defender setups, the planet structure slots and the mining
facilities have their own kinds, and there is no reinforcement point."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tededit import gameplay, templates
from tededit.gameplay import Kind, classify, marker_report
from gameplay_helpers import (FACTIONS, crc, gameplay_map, provider_for, record, space_gameplay_map,
                              space_provider_for)
import test_gameplay

ROOT = Path(__file__).resolve().parents[1]

MARKER = ("MARKER",)
PAD_BEHAVIOURS = ("SPACE_OBSTACLE", "TACTICAL_BUILD_OBJECTS", "REVEAL", "CAPTURE_POINT", "HIDE_WHEN_FOGGED")
MINING_TEXT = "TEXT_ASTEROID_MINING_FACILITY"
SPAWN_TEXT = "TEXT_SKIRMISH_PLAYER_SPAWN_POINT"

# (name, behaviours, is_pad, text_id, kind on space): every rule of Decision 1.
SPACE_TABLE = [
    ("Skirmish_Rebel_Star_Base_1", ("DUMMY_STARBASE",), False, None, Kind.START),
    ("SKIRMISH_EMPIRE_STAR_BASE_1", ("DUMMY_STARBASE",), False, None, Kind.START),
    ("skirmish_underworld_star_base_1", (), False, None, Kind.START),
    ("Skirmish_Rebel_Star_Base_2", ("DUMMY_STARBASE",), False, None, None),
    ("Skirmish_Hutt_Star_Base_1", (), False, None, None),
    ("Team_00_Base_Position_Marker", MARKER, False, None, Kind.START),
    ("Team_01_Spawn_Point_Marker", MARKER, False, SPAWN_TEXT, Kind.SPAWN),
    ("Player_3_Spawn_Point_Marker", MARKER, False, SPAWN_TEXT, Kind.SPAWN),
    ("PLAYER_0_SPAWN_POINT_MARKER", MARKER, False, SPAWN_TEXT, Kind.SPAWN),
    ("Player_10_Spawn_Point_Marker", MARKER, False, None, None),      # one digit only
    ("attacker entry position", ("MARKER", "HINT"), False, None, Kind.SPAWN),
    ("Attacker Entry Position 2", ("MARKER", "HINT"), False, None, None),   # whole name
    ("Defending Forces Position", ("MARKER", "HINT"), False, None, Kind.DEFENDER),
    ("Space Station Position", MARKER, False, None, Kind.SLOT),
    ("Orbital Special Structure Position", MARKER, False, None, Kind.SLOT),
    ("DEATH_STAR_POSITION", MARKER, False, None, Kind.SLOT),
    ("Team_02_Space_Station", MARKER, False, None, Kind.TEAM),
    ("Team_03_Spawn_Point_Marker", MARKER, True, None, Kind.SPAWN),       # spawn before the pad rule
    ("Mineral_Extractor_Pad", PAD_BEHAVIOURS, True, MINING_TEXT, Kind.MINING),
    ("Mineral_Extractor_Pad", (), False, None, Kind.MINING),            # by name, without XML
    ("Mod_Mining_Rig", (), False, MINING_TEXT, Kind.MINING),
    ("Mod_Mining_Rig", (), True, "text_asteroid_mining_facility", Kind.MINING),
    ("Mod_Mining_Rig", (), False, None, None),                          # no Text_ID: nothing
    ("Defense_Satellite_Laser_Pad", PAD_BEHAVIOURS, True, None, Kind.PAD),
    ("N_Remote_Sensor_Pod", ("REVEAL", "CAPTURE_POINT"), False, None, Kind.CAPTURE),
    ("Reinforcement_Point", MARKER, False, None, None),
    ("REINFORCEMENT_POINT_PLUS5_CAP", MARKER, False, None, None),
    ("Asteroid Huge", ("SPACE_OBSTACLE", "IDLE"), False, None, None),
]


@pytest.mark.parametrize("name, behaviours, is_pad, text_id, kind", SPACE_TABLE)
def test_space_classify_table(name, behaviours, is_pad, text_id, kind):
    assert classify(name, frozenset(behaviours), is_pad, "space", text_id) is kind


def test_kinds_for_and_labels():
    assert gameplay.kinds_for("land") == gameplay.LAND_KINDS
    assert gameplay.kinds_for("space") == gameplay.SPACE_KINDS
    assert [k.value for k in gameplay.SPACE_KINDS] == ["start", "spawn", "defender", "slot", "mining", "team",
                                                       "pad", "capture"]
    assert Kind.REINFORCEMENT not in gameplay.SPACE_KINDS
    assert [gameplay.KIND_LABELS[k] for k in (Kind.SPAWN, Kind.DEFENDER, Kind.SLOT, Kind.MINING)] == [
        "Spawn or entry point", "Defender setup", "Planet structure slot", "Mining facility"]
    assert gameplay.KIND_CONFIDENCE[Kind.SPAWN] == "OBSERVED (E12)"  # arrival: in-game session 2
    assert {gameplay.KIND_CONFIDENCE[k] for k in (Kind.DEFENDER, Kind.SLOT, Kind.MINING)} == {"OBSERVED (E12)"}
    assert gameplay.MINING_TEXT_ID == MINING_TEXT
    assert gameplay.SPACE_START_PATTERN.pattern == r"^Skirmish_(Rebel|Empire|Underworld)_Star_Base_1$"


# Review Focus 1: the Phase 7 classify, frozen here as it shipped (449cdc0),
# with the one later change: ruling G4 (2026-11-01, E4) makes a
# Team_NN_Reinforcement_Point* the team's reinforcement point.
def phase7_classify(name, behaviours, is_pad):
    name = name or ""
    if gameplay.START_PATTERN.match(name):
        return Kind.START
    if re.match(r"^Team_\d\d_Reinforcement_Point", name, re.IGNORECASE):
        return Kind.REINFORCEMENT
    if gameplay.team_of(name) is not None:
        return Kind.TEAM
    if name.upper().startswith("REINFORCEMENT_POINT"):
        return Kind.REINFORCEMENT
    if is_pad:
        return Kind.PAD
    if "CAPTURE_POINT" in (behaviours or ()):
        return Kind.CAPTURE
    return None


def _land_table():
    (mark,) = [m for m in test_gameplay.test_classify_table_rows.pytestmark if m.name == "parametrize"]
    return [(name, behaviours, None) for name, behaviours, _is_pad, _kind in mark.args[1]]


def test_land_classification_is_phase7s():
    """Every name of the land and space tables, with is_pad both ways and
    any Text_ID, classifies on land exactly as Phase 7 did."""
    rows = _land_table() + [(name, behaviours, text_id) for name, behaviours, _p, text_id, _k in SPACE_TABLE]
    assert len(rows) > 40
    for name, behaviours, text_id in rows:
        for is_pad in (False, True):
            expected = phase7_classify(name, frozenset(behaviours), is_pad)
            assert classify(name, frozenset(behaviours), is_pad, "land", text_id) is expected, name
            assert classify(name, frozenset(behaviours), is_pad) is expected, name
            assert classify(name, frozenset(behaviours), is_pad, "land", MINING_TEXT) is expected, name
    # The Review Focus names, spelled out.
    assert classify("Team_01_Spawn_Point_Marker", frozenset(), False, "land") is Kind.TEAM
    assert classify("Player_3_Spawn_Point_Marker", frozenset(), False, "land") is None
    assert classify("Mineral_Extractor_Pad", frozenset(), False, "land", MINING_TEXT) is None


def _space(objects, *, xml=True, **options):
    doc = space_gameplay_map(objects, **options)
    return doc, space_provider_for(doc, xml=xml)


def _codes(report):
    return {w.code: w for w in report.warnings}


FOC = [
    lambda: record(1, "Team_00_Base_Position_Marker", (-1500, -1500, 0), owner=0),
    lambda: record(2, "Team_00_Space_Station", (-1500, -1400, 0), owner=0),
    lambda: record(3, "Team_00_Spawn_Point_Marker", (-1400, -1500, 0), owner=0),
    lambda: record(4, "Team_01_Base_Position_Marker", (1500, 1500, 0), owner=1),
    lambda: record(5, "Team_01_Spawn_Point_Marker", (1400, 1500, 0), owner=1),
    lambda: record(6, "Mineral_Extractor_Pad", (0, 0, 0), owner=2, pad=True),
    lambda: record(7, "Asteroid Huge", (500, 0, -140)),
]
EAW = [
    lambda: record(1, "Skirmish_Rebel_Star_Base_1", (-1500, -1500, 0), owner=0),
    lambda: record(2, "Player_0_Spawn_Point_Marker", (-1400, -1500, 0), owner=0),
    lambda: record(3, "Player_0_Spawn_Point_Marker", (1400, 1500, 0), owner=1),
    lambda: record(4, "Player_1_Spawn_Point_Marker", (1500, 1400, 0), owner=1),
]
GC = [
    lambda: record(1, "Attacker Entry Position", (-1800, 0, 0)),
    lambda: record(2, "Defending Forces Position", (300, 0, 0), owner=1),
    lambda: record(3, "Defending Forces Position", (300, 300, 0), owner=1),
    lambda: record(4, "Space Station Position", (900, 0, 0)),
    lambda: record(5, "Orbital Special Structure Position", (900, 400, 0)),
    lambda: record(6, "Death_Star_Position", (0, 1900, -3500)),
]
MIXED = [
    lambda: record(1, "Team_00_Base_Position_Marker", (-1500, -1500, 0), owner=0),
    lambda: record(2, "Skirmish_Rebel_Star_Base_1", (1500, 1500, 0), owner=1),
    lambda: record(3, "Skirmish_Empire_Star_Base_1", (1500, -1500, 0), owner=2),
]


@pytest.mark.parametrize("layout, num_players, kinds, warnings", [
    (FOC, 2, {1: Kind.START, 2: Kind.TEAM, 3: Kind.SPAWN, 4: Kind.START, 5: Kind.SPAWN, 6: Kind.MINING},
     {"team-station": (4,)}),
    (EAW, 1, {1: Kind.START, 2: Kind.SPAWN, 3: Kind.SPAWN, 4: Kind.SPAWN}, {"spawn-without-start": (3, 4)}),
    (GC, 2, {1: Kind.SPAWN, 2: Kind.DEFENDER, 3: Kind.DEFENDER, 4: Kind.SLOT, 5: Kind.SLOT, 6: Kind.SLOT}, {}),
    (MIXED, 1, {1: Kind.START, 2: Kind.START, 3: Kind.START}, {"team-station": (1,), "team-spawn": (1,)}),
], ids=["foc", "eaw", "gc", "mixed"])
def test_space_report_layouts(layout, num_players, kinds, warnings):
    doc, provider = _space([make() for make in layout], num_players=num_players)
    report = marker_report(doc, provider)
    assert report.kind == "space"
    assert {r.objectid: r.kind for r in report.rows} == kinds
    # The layout warnings; the G1 owner warnings (faction-owned Team markers here) are pinned in test_gameplay.
    codes = {code: w for code, w in _codes(report).items() if code not in gameplay.OWNER_CODES}
    assert {code: w.objectids for code, w in codes.items()} == warnings
    assert all(w.confidence == gameplay.WARNING_CONFIDENCE[w.code] == "OBSERVED" for w in report.warnings
               if w.code not in gameplay.OWNER_CODES)
    if "team-station" in codes:
        nn = f"Team_{report.row(codes['team-station'].objectids[0]).team:02d}"
        assert codes["team-station"].message == f"{nn} has a base marker but no {nn}_Space_Station"
    if "team-spawn" in codes:
        assert codes["team-spawn"].message == "Team_00 has a base marker but no Team_00_Spawn_Point_Marker"
    if "spawn-without-start" in codes:
        assert codes["spawn-without-start"].message == ("2 Player_K spawn markers are owned by owner 1, "
                                                        "which has no starbase")
    # Mixed: the Team_NN count (1) is the space start count, not the starbase owners (2).
    assert gameplay.SPACE_REINFORCEMENT_NOTE in report.notes
    if layout is GC:
        # No space start at all (a GC or story map): no player count note.
        assert report.notes == (gameplay.SPACE_REINFORCEMENT_NOTE,)
    if layout is MIXED:
        assert not any("space start" in note for note in report.notes)
        doc, provider = _space([make() for make in layout], num_players=2)
        assert any(note.startswith("num_players is 2 but the map has 1 space start ")
                   for note in marker_report(doc, provider).notes)


SPACE_COUNT_NOTE = ("num_players is 3 but the map has 2 space starts (THEORY on space: the lobby rule E3 was "
                    "measured on land)")


def test_space_player_count_is_theory():
    """Ruling Q2: on space the player count is an info note marked
    THEORY (E3 was measured on land), never a player-count warning."""
    objects = [record(1, "Skirmish_Rebel_Star_Base_1", (-1500, -1500, 0), owner=0),
               record(2, "Skirmish_Empire_Star_Base_1", (1500, 1500, 0), owner=1)]
    doc, provider = _space(objects, num_players=2)
    report = marker_report(doc, provider)
    # The starbases have no Player_0 marker: only the EaW-layout warning (OBSERVED on space in session 3).
    assert {w.code for w in report.warnings} == {"eaw-player-0"}
    assert {w.confidence for w in report.warnings} == {"OBSERVED (E2 c; on space, session 3, EaW space skirmish)"}
    assert all("(OBSERVED, E2 c; on space, session 3)" in w.message for w in report.warnings)
    assert not any("space start" in note for note in report.notes)
    doc, provider = _space(objects, num_players=3)
    report = marker_report(doc, provider)
    assert "player-count" not in _codes(report) and {w.code for w in report.warnings} == {"eaw-player-0"}
    assert SPACE_COUNT_NOTE in report.notes
    doc, provider = _space(objects[:1], num_players=3)
    assert any(note.startswith("num_players is 3 but the map has 1 space start (THEORY")
               for note in marker_report(doc, provider).notes)
    # Land: the Phase 7 warning, its text and confidence unchanged.
    land = [record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
            record(2, "Team_01_Base_Position_Marker", (300, 300, 0))]
    doc = gameplay_map(land, num_players=4)
    (warning,) = marker_report(doc, provider_for(doc)).warnings
    assert warning.code == "player-count" and warning.confidence == "OBSERVED (E3)"
    assert warning.message == ("num_players is 4 but 2 consecutive base markers start the map: the skirmish "
                               "lobby lists it as (4) and opens 4 player rows; a game with more seats filled "
                               "than markers is untested (E3)")


def test_space_rows_group_and_missing_owner():
    doc, provider = _space([
        record(1, "Skirmish_Rebel_Star_Base_1", (-1500, -1500, 0), owner=0),
        record(2, "Player_1_Spawn_Point_Marker", (1500, 1500, 0), owner=1),
        record(3, "Player_2_Spawn_Point_Marker", (1500, -1500, 0)),            # no owner mini
        record(4, "Team_01_Spawn_Point_Marker", (1400, 1500, 0), owner=1),
        record(5, "Team_01_Base_Position_Marker", (1500, 1400, 0), owner=1),
        record(6, "Team_01_Space_Station", (1500, 1300, 0), owner=1),
    ])
    report = marker_report(doc, provider)
    groups = {r.objectid: r.player for r in report.rows}
    assert groups == {1: ("owner", 0), 2: ("owner", 1), 3: ("owner", None), 4: ("team", 1), 5: ("team", 1),
                      6: ("team", 1)}
    assert gameplay.player_label(groups[3], report.factions) == "No owner"
    assert gameplay.player_order(report.rows) == [("team", 1), ("owner", 0), ("owner", 1), ("owner", None)]
    # The ownerless Player_2 marker is not claimed for any owner's starbase.
    codes = _codes(report)
    assert codes["spawn-without-start"].objectids == (2,)
    assert "owner 1" in codes["spawn-without-start"].message


def test_space_notes_and_no_xml():
    objects = [record(1, "Team_00_Base_Position_Marker", (-1500, -1500, 0), owner=0),
               record(2, "Mineral_Extractor_Pad", (0, 0, 0)),
               record(3, "Mod_Mining_Rig", (100, 0, 0)),
               record(4, "N_Remote_Sensor_Pod", (200, 0, 0)),
               record(5, "Defense_Satellite_Laser_Pad", (300, 0, 0), pad=True),
               record(6, "Reinforcement_Point", (400, 0, 0))]
    doc, provider = _space(objects, num_players=1)
    report = marker_report(doc, provider)
    assert {r.objectid: r.kind for r in report.rows} == {1: Kind.START, 2: Kind.MINING, 3: Kind.MINING,
                                                         4: Kind.CAPTURE, 5: Kind.PAD}
    assert gameplay.SPACE_REINFORCEMENT_NOTE in report.notes
    assert gameplay.SPACE_REINFORCEMENT_NOTE == (
        "Space maps have no reinforcement point markers: no shipped space map places one (E12). The game refused "
        "arrival within about 2000 of an enemy station and 800 of a merchant dock, and allowed it in open space, "
        "over an asteroid field and beside a rock (OBSERVED, E12, one FoC space skirmish)")
    assert not any("game XML" in note for note in report.notes)
    # Without the XML only the name rules (and the pad leaf) apply, and the notes say so.
    doc, provider = _space(objects, xml=False, num_players=1)
    report = marker_report(doc, provider)
    assert {r.objectid: r.kind for r in report.rows} == {1: Kind.START, 2: Kind.MINING, 5: Kind.PAD}
    assert gameplay.SPACE_REINFORCEMENT_NOTE in report.notes
    assert ("No game XML: only the name and build-pad rules apply (no capture points, no faction list)"
            in report.notes)
    # Land: the notes, kind and new fields are Phase 7's.
    land = [record(1, "Team_00_Base_Position_Marker", (100, 100, 0))]
    doc = gameplay_map(land, num_players=1)
    report = marker_report(doc, provider_for(doc))
    assert report.notes == () and report.kind == "land" and report.guides == () and report.hazards_unknown == 0
    report = marker_report(doc, provider_for(doc, xml=False, names=("Team_00_Base_Position_Marker",)))
    assert report.notes == ("No game XML: only the name and build-pad rules apply (no capture points, "
                            "no faction list)",)
    assert gameplay.MarkerReport((), {}, None, 0, ()) == gameplay.MarkerReport((), {}, None, 0, (), (), None,
                                                                                 "land", (), 0)


def test_land_never_reads_text_id(monkeypatch):
    """M9 deferred minor (row 31): only space classifies by Text_ID, so a
    land table walks the chain for the behaviours alone, never Text_ID."""
    from tededit import kernel
    synth = kernel.import_kernel_module("ted_object_synth")
    tags = []
    original = synth._nearest
    monkeypatch.setattr(synth, "_nearest", lambda chain, tag: tags.append(tag) or original(chain, tag))
    _doc, provider = _space([record(1, "Mod_Mining_Rig", (0., 0., 0.))])
    land = gameplay.TypeTable(provider, "land")
    assert land.lookup(crc("Mod_Mining_Rig"))[0] is not None
    assert land.text_id(crc("Mod_Mining_Rig")) is None
    assert tags and "TEXT_ID" not in tags
    tags.clear()
    space = gameplay.TypeTable(provider, "space")
    assert space.text_id(crc("Mod_Mining_Rig")) == MINING_TEXT and "TEXT_ID" in tags


def test_text_id_read_once(monkeypatch):
    calls = []
    original = templates._type_chain
    monkeypatch.setattr(templates, "_type_chain", lambda catalogue, name: calls.append(name) or original(catalogue, name))
    doc, provider = _space([record(i, "Mod_Mining_Rig", (i * 10., 0, 0)) for i in range(1, 6)]
                           + [record(10 + i, "Asteroid Huge", (i * 10., 100, 0)) for i in range(1, 6)]
                           + [record(20, "Team_00_Base_Position_Marker", (0, 0, 0))])
    table = gameplay.TypeTable(provider, "space")
    first = marker_report(doc, provider, types=table)
    second = marker_report(doc, provider, types=table)
    assert first == second and [r.kind for r in first.rows].count(Kind.MINING) == 5
    assert table.text_id(crc("Mod_Mining_Rig")) == MINING_TEXT
    assert table.text_id(crc("Asteroid Huge")) is None
    assert table.text_id(crc("No_Such_Type")) is None
    assert sorted(calls) == sorted(["ASTEROID HUGE", "MOD_MINING_RIG", "TEAM_00_BASE_POSITION_MARKER"])


def test_import_loads_no_qt():
    modules = ["tededit.gameplay", "tededit.space_props", "tededit.space_guides",
               "tededit.palettes_builtin", "tededit.space_backdrop"]
    code = f"import sys\nfor name in {modules!r}: __import__(name)\nprint('PySide6' in sys.modules)"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_balance_prepare_skips_space_starbases():
    """a starbase is a START row with no team; the balance
    inputs take the Team_NN starts only (land unchanged), so a mixed space
    layout prepares instead of raising on the sort."""
    from tededit import balance
    doc, provider = _space([make() for make in MIXED], num_players=1)
    inputs = balance.prepare(doc, provider, balance.DEFAULT_CLASS)
    assert [start[:2] for start in inputs.starts] == [(0, 1)]
    assert inputs.notes == ("This map has no passability grid (space maps have none)",)
    doc, provider = _space([make() for make in EAW], num_players=1)
    assert balance.prepare(doc, provider, balance.DEFAULT_CLASS).starts == ()


def test_eaw_player_0_warning():
    """E2 c (in-game session 2): an EaW-layout start whose owner owns no
    Player_0 spawn marker warns that its player gets no starting units:
    OBSERVED on EaW land skirmish and (session 3) EaW space skirmish,
    THEORY on a campaign map.
    C4 reports it (an owner code); land notes its EaW starts."""
    assert "eaw-player-0" in gameplay.OWNER_CODES
    assert gameplay.WARNING_CONFIDENCE["eaw-player-0"] == "OBSERVED (E2 c)"
    doc = gameplay_map(EAW_OBJECTS, camera=EAW_CAMERA)
    report = marker_report(doc, provider_for(doc, names=EAW_NAMES))
    (warning,) = [w for w in report.warnings if w.code == "eaw-player-0"]
    assert warning.objectids == (80,) and warning.confidence == "OBSERVED (E2 c)"
    assert warning.message == ("Owner 0 (Rebel) has no Player_0 spawn marker of its own: on the EaW layout its "
                               "player gets no starting units (OBSERVED, E2 c); the game opens at the stored map "
                               "camera")
    assert ("EaW layout (no Team base marker): 2 starts by owner, from Player_0 spawn markers and faction "
            "reinforcement points: Owner 0 (Rebel), Owner 1 (Empire)") in report.notes
    campaign = gameplay_map(EAW_OBJECTS + [record(43, "Attacker Entry Position", (0., 0., 0.))])
    report = marker_report(campaign, provider_for(campaign, names=EAW_NAMES))
    (warning,) = [w for w in report.warnings if w.code == "eaw-player-0"]
    assert warning.confidence == "THEORY on a campaign map (E2 c was run on skirmish maps)"
    # The team layout gets none.
    team = gameplay_map(EAW_OBJECTS + [record(90, "Team_00_Base_Position_Marker", (0., 0., 0.))])
    assert "eaw-player-0" not in _codes(marker_report(team, provider_for(team, names=EAW_NAMES)))


def test_eaw_warning_on_a_space_campaign_map_is_theory(monkeypatch):
    """E2 c and session 3 ran skirmish maps, so on
    a space campaign map the eaw-player-0 warning, the C12 no-units note and
    the opening stay THEORY (campaign wins over space)."""
    from tededit import lint, tactical
    monkeypatch.setattr(tactical, "map_target", lambda document: (5., 6.))
    doc, provider = _space([record(500, "Skirmish_Rebel_Star_Base_1", (-1500., -1500., 0.), owner=0),
                            record(44, "Defending Forces Position", (0., 9., 0.))])
    campaign_said = "(THEORY on a campaign map: E2 c was run on skirmish maps)"
    (warning,) = [w for w in marker_report(doc, provider).warnings if w.code == "eaw-player-0"]
    assert warning.confidence == gameplay.EAW_CAMPAIGN_CONFIDENCE
    assert campaign_said in warning.message and "OBSERVED" not in warning.message
    [opening] = [o for o in tactical.openings(doc, FACTIONS) if o.key == "owner:0"]
    assert opening.units_confidence == gameplay.EAW_CAMPAIGN_CONFIDENCE
    assert opening.units_note.endswith(campaign_said)
    assert opening.anchor_role == "camera" and opening.confidence.startswith("THEORY")
    assert "campaign map" in opening.confidence
    c12 = [f for f in lint.check_map(doc, provider, rules=("C12",)) if f.message == opening.units_note]
    assert len(c12) == 1
    c4 = [f for f in lint.check_map(doc, provider, rules=("C4",)) if f.objectids == (500,)]
    assert len(c4) == 1 and campaign_said in c4[0].message


EAW_NAMES = ["Reinforcement_Point_Rebel", "Reinforcement_Point_Empire", "Player_0_Spawn_Point_Marker",
             "Attacker Entry Position"]
EAW_OBJECTS = [record(80, "Reinforcement_Point_Rebel", (500., 500., 0.), owner=0),
               record(81, "Reinforcement_Point_Empire", (300., 300., 0.), owner=1),
               record(82, "Player_0_Spawn_Point_Marker", (310., 310., 0.), owner=1),
               record(83, "Player_0_Spawn_Point_Marker", (100., 100., 0.), owner=2)]   # Neutral: no start
EAW_CAMERA = (1768.3, 1319.3, 0.)


@pytest.mark.parametrize("camera", [EAW_CAMERA, None])
def test_eaw_warning_and_c12_share_the_fallback(camera):
    """Review: the warning's placement follows the same
    fallback as the opening (the stored camera, else the start object,
    THEORY); C4 and C12 agree on it."""
    from tededit import lint, tactical
    doc = gameplay_map(EAW_OBJECTS, camera=camera)
    findings = lint.check_map(doc, provider_for(doc, names=EAW_NAMES), rules=("C4", "C12"))
    c4 = [f for f in findings if f.rule == "C4"]
    [opening] = [o for o in tactical.openings(doc, FACTIONS) if o.key == "owner:0"]
    assert len(c4) == 1 and c4[0].objectids == (80,)
    assert any(f.rule == "C12" and f.message == opening.units_note for f in findings)
    if camera is None:
        assert opening.anchor_role == "point" and opening.confidence.startswith("THEORY")
        assert c4[0].message.endswith("(OBSERVED, E2 c); the map stores no camera, so the opening is placed at its "
                                      "reinforcement point (THEORY)")
    else:
        assert opening.anchor_role == "camera" and opening.confidence == "OBSERVED (E2 c)"
        assert c4[0].message.endswith("(OBSERVED, E2 c); the game opens at the stored map camera")


def test_c4_keeps_the_eaw_warning_without_game_xml():
    """Review: the EaW warning needs no faction list, so C4
    lists it beside its Skipped note when no game XML is loaded."""
    from tededit import lint
    doc = gameplay_map(EAW_OBJECTS[:2], camera=EAW_CAMERA)
    findings = lint.check_map(doc, provider_for(doc, xml=False, names=EAW_NAMES), rules=("C4",))
    assert [f.severity for f in findings] == ["info", "warning", "warning"]
    assert findings[0].message.startswith("Skipped")
    assert [(f.message.split(" has ")[0], f.objectids) for f in findings[1:]] == [("Owner 0", (80,)),
                                                                              ("Owner 1", (81,))]
    assert findings[1].message.startswith("Owner 0 has no Player_0 spawn marker of its own")


def test_eaw_warning_for_non_finite_markers_is_theory():
    """Review: Player_0 markers at non-finite positions were
    never tested in game: THEORY with the reason."""
    nan = float("nan")
    doc = gameplay_map(EAW_OBJECTS[:1] + [record(84, "Player_0_Spawn_Point_Marker", (nan, 5., 0.), owner=0)],
                       camera=EAW_CAMERA)
    report = marker_report(doc, provider_for(doc, names=EAW_NAMES))
    (warning,) = [w for w in report.warnings if w.code == "eaw-player-0"]
    assert warning.confidence == gameplay.EAW_CORRUPT_CONFIDENCE
    assert warning.message == ("Owner 0 (Rebel) has no finite Player_0 spawn marker of its own: on the EaW layout "
                               "its player gets no starting units (THEORY: its Player_0 markers' positions are not "
                               "finite, never tested in game); the game opens at the stored map camera")
