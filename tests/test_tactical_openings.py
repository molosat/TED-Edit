"""Opening cameras (X11, E9): the start markers by type CRC in object order,
the last spawn marker as the anchor, the fallbacks and their confidence,
and the posed tactical camera on the terrain (Decisions 4 and 5)."""
import math
from pathlib import Path

import numpy as np
import pytest

from gameplay_helpers import FACTIONS, crc, gameplay_map, provider_for, record, space_gameplay_map
from tededit import gameplay, tactical, terrain
from tededit.d3d.camera import editor_camera_eye
from tededit.gameplay import MarkerAt, StartMarkers, start_markers
from tededit.tactical import LAND_BUILTIN, SPACE_BUILTIN, Opening, TacticalState, openings, tactical_camera

ROOT = Path(__file__).resolve().parents[1]
OBSERVED = "OBSERVED (E9)"
EAW_OBSERVED = "OBSERVED (E9 b, E2 c)"
# Ruling (2026-11-03): on EaW land the units' arrival is OBSERVED (E2 c), the camera there THEORY.
EAW_LAND_SPAWN = ("partly OBSERVED (E2 c: the starting units arrive at the owner's last Player_0 marker; "
                  "the camera there THEORY, from E9 b on space)")


def base(nn, objectid, x, y, **kw):
    return record(objectid, f"Team_{nn:02d}_Base_Position_Marker", (x, y, 0.), **kw)


def spawn(nn, objectid, x, y, **kw):
    return record(objectid, f"Team_{nn:02d}_Spawn_Point_Marker", (x, y, 0.), **kw)


# The report's three disagreeing orders (E9): file order, id order and x order
# each pick a different spawn marker; the game opens at the last in file order.
FILE_ORDER = {
    # Tatooine Team_00: 69368 first in file and the highest id, 40521 last.
    "tatooine": (gameplay_map, [
        base(0, 40518, 806, 1823, owner=3),
        spawn(0, 69368, 722, 1698, owner=3), spawn(0, 40520, 845, 1793, owner=3),
        spawn(0, 40521, 858, 1617, owner=3)],
        {"team:00": (40521, 858., 1617.)}),
    # Corellia Team_01: 45793 has the largest x, 45794 is last.
    "corellia": (gameplay_map, [
        base(1, 45333, 4972, 1205, owner=3),
        spawn(1, 45337, 4838, 1370), spawn(1, 45336, 4842, 1498), spawn(1, 45335, 4696, 1382),
        spawn(1, 45793, 4905, 1435), spawn(1, 45794, 4773, 1308)],
        {"team:01": (45794, 4773., 1308.)}),
    # Team_01 spawns interleaved with Team_00's (Tatooine's two starts).
    "interleaved": (gameplay_map, [
        base(1, 40531, 2910, 1929), base(0, 40518, 806, 1823),
        spawn(0, 69368, 722, 1698), spawn(1, 40532, 2862, 2021), spawn(0, 40520, 845, 1793),
        spawn(1, 69369, 3006, 1924), spawn(0, 40521, 858, 1617), spawn(1, 40533, 2874, 1837)],
        {"team:00": (40521, 858., 1617.), "team:01": (40533, 2874., 1837.)}),
    # Kuat space: negative coordinates; 67735 first in file and the highest id.
    "kuat space": (space_gameplay_map, [
        base(0, 27563, -3982, -4099), spawn(0, 67735, -4548, -4125), spawn(0, 27564, -4491, -3864),
        spawn(0, 27565, -4301, -4038), base(1, 27566, 4325, 4264), spawn(1, 67734, 4313, 4751),
        spawn(1, 27567, 4031, 4685), spawn(1, 27568, 4230, 4469)],
        {"team:00": (27565, -4301., -4038.), "team:01": (27568, 4230., 4469.)}),
}


@pytest.mark.parametrize("case", FILE_ORDER)
def test_last_spawn_in_file_order(case):
    """Review Focus 3: index order wins over id order and x order."""
    make, objects, expected = FILE_ORDER[case]
    document = make(objects)
    space = document.kind == "space"
    found = openings(document)
    assert [o.key for o in found] == sorted(expected)
    for opening in found:
        objectid, x, y = expected[opening.key]
        assert opening.anchor_objectid == objectid
        assert opening.anchor_role == "spawn"
        assert opening.confidence == OBSERVED
        assert opening.state == TacticalState(x, y, 0.0, 1.0)
        nn = opening.key.split(":")[1]
        assert opening.start_label == f"Team {nn}"
        assert opening.label == f"Team {nn}: spawn marker {objectid}"
    # The entries list the spawns in index order with the first base as start.
    markers = {entry.key: entry for entry in start_markers(document)}
    assert sorted(markers) == sorted(expected)
    for key, entry in markers.items():
        assert entry.layout == "team" and entry.campaign is False
        assert entry.spawns[-1].objectid == expected[key][0]
        indexes = [m.index for m in entry.spawns]
        assert indexes == sorted(indexes)
        assert all(document.objects[m.index].objectid == m.objectid for m in (entry.start, *entry.spawns))


def eaw_space():
    return [
        record(500, "Skirmish_Rebel_Star_Base_1", (-1500., -1500., 0.), owner=0),
        record(501, "Skirmish_Empire_Star_Base_1", (1500., 1500., 0.), owner=1),
        record(510, "Player_0_Spawn_Point_Marker", (-1400., -1300., 0.), owner=0),
        record(511, "Player_0_Spawn_Point_Marker", (1400., 1300., 0.), owner=1),
        # E2 c / E9 b (in-game session 2): a faction's first player uses only its Player_0 markers,
        # so a Player_1 marker the faction owns, later in the file, is not its opening.
        record(512, "Player_1_Spawn_Point_Marker", (-1350., -1250., 0.), owner=0),
        record(513, "Player_0_Spawn_Point_Marker", (0., 0., 0.)),  # no owner: never claimed
        record(514, "Player_0_Spawn_Point_Marker", (1450., 1350., 0.), owner=1),
    ]


# G2 (ruling, 2026-11-01): a team start with no usable spawn marker opens at the map's
# stored camera; on these maps there is none, so the base marker stays the THEORY fallback (R3).
THEORY_BASE = "THEORY (E9: no spawn marker and no stored map camera, base marker used)"
FALLBACKS = {
    "no spawn marker": (gameplay_map, [base(0, 10, 100, 100), base(1, 11, 500, 500), spawn(1, 12, 520, 480)],
                        [("team:00", 10, "base", THEORY_BASE), ("team:01", 12, "spawn", OBSERVED)]),
    "duplicate base markers": (gameplay_map, [base(0, 20, 100, 100), base(0, 21, 300, 300), base(0, 22, 50, 50)],
                               [("team:00", 20, "base", THEORY_BASE)]),
    "spawns without a base": (gameplay_map, [spawn(0, 30, 100, 100), base(1, 31, 500, 500)],
                              [("team:01", 31, "base", THEORY_BASE)]),
    "eaw layout": (space_gameplay_map, eaw_space(),
                   [("owner:0", 510, "spawn", EAW_OBSERVED),
                    ("owner:1", 514, "spawn", EAW_OBSERVED)]),
    "eaw starbase only": (space_gameplay_map, [record(500, "Skirmish_Underworld_Star_Base_1", (0., 0., 0.), owner=2),
                                               record(501, "Skirmish_Rebel_Star_Base_1", (9., 9., 0.))],
                          [("owner:2", 500, "starbase", "THEORY (E9: no Player_0 spawn marker and no stored map camera, "
                                                           "starbase used; EaW layout)")]),
    "campaign map": (gameplay_map, [base(0, 40, 100, 100), spawn(0, 41, 120, 90), base(1, 42, 500, 500),
                                    record(43, "Attacker Entry Position", (300., 300., 0.))],
                     [("team:00", 41, "spawn", "THEORY (E9: campaign map)"),
                      ("team:01", 42, "base", "THEORY (E9: no spawn marker and no stored map camera, base marker "
                                              "used; campaign map)")]),
    "defender marks a campaign": (space_gameplay_map, eaw_space() + [record(44, "Defending Forces Position", (0., 9., 0.))],
                                  [("owner:0", 510, "spawn", "THEORY (E9: EaW layout; campaign map)"),
                                   ("owner:1", 514, "spawn", "THEORY (E9: EaW layout; campaign map)")]),
    # The EaW layout is the one of maps with no Team_NN base marker: a map
    # holding both lists each start once, by its team markers.
    "both layouts": (space_gameplay_map, eaw_space()[:3] + [base(3, 60, -10, -10), spawn(3, 61, -20, -20)],
                     [("team:03", 61, "spawn", OBSERVED)]),
    "marker outside the bounds": (gameplay_map, [base(0, 70, 100, 100), spawn(0, 71, 5000, -900)],
                                  [("team:00", 71, "spawn", OBSERVED)]),
    "no playable bounds": (lambda objects: gameplay_map(objects, bounds=None), [base(0, 80, 100, 100), spawn(0, 81, 90, 90)],
                           [("team:00", 81, "spawn", OBSERVED)]),
    "no starts": (gameplay_map, [spawn(0, 90, 100, 100), record(91, "Prop_Rock", (5., 5., 0.))], []),
}


@pytest.mark.parametrize("case", FALLBACKS)
def test_fallbacks_and_layouts(case):
    """Review Focus 3: every non-FoC-skirmish case is labelled THEORY."""
    make, objects, expected = FALLBACKS[case]
    document = make(objects)
    found = openings(document)
    assert [(o.key, o.anchor_objectid, o.anchor_role, o.confidence) for o in found] == expected
    assert found == () if not expected else isinstance(found, tuple)
    for opening in found:
        anchor = next(obj for obj in document.objects if obj.objectid == opening.anchor_objectid)
        assert opening.state == TacticalState(float(anchor.position[0]), float(anchor.position[1]), 0.0, 1.0)
        theory = opening.confidence.startswith("THEORY")
        if opening.anchor_role == "spawn":
            assert opening.label == (f"{opening.start_label}: spawn marker {opening.anchor_objectid}"
                                     + (" (THEORY)" if theory else ""))
        else:
            noun = "base marker" if opening.anchor_role == "base" else "starbase"
            assert opening.label == f"{opening.start_label}: {noun} {opening.anchor_objectid} (THEORY)"
        if "campaign" in case:
            assert "campaign map" in opening.confidence
    entries = {entry.key: entry for entry in start_markers(document)}
    if case == "eaw layout":
        assert entries["owner:0"].label == "Owner 0 (Skirmish_Rebel_Star_Base_1)"
        assert entries["owner:1"].label == "Owner 1 (Skirmish_Empire_Star_Base_1)"
        assert [m.objectid for m in entries["owner:0"].spawns] == [510]
        assert [m.objectid for m in entries["owner:1"].spawns] == [511, 514]
        claimed = {m.objectid for entry in entries.values() for m in entry.spawns}
        assert 512 not in claimed and 513 not in claimed
        assert all(entry.layout == "eaw" for entry in entries.values())
    if case == "both layouts":
        assert list(entries) == ["team:03"] and entries["team:03"].layout == "team"
    if case == "duplicate base markers":
        assert entries["team:00"].start == MarkerAt(0, 20, 100., 100.)
        assert entries["team:00"].label == "Team 00"


NAN, INF = float("nan"), float("inf")


def test_non_finite_markers_are_skipped():
    """Openings skip a marker whose position is not finite (a corrupt map
    never raises inside a UI slot): the last finite spawn marker anchors,
    else a finite base marker or starbase, else the start has no opening.
    The facts come from the index, whatever the record holds."""
    land = gameplay_map([base(0, 1, NAN, 100), spawn(0, 2, 100, 100), spawn(0, 3, INF, 5),
                         base(1, 4, 300, 300), spawn(1, 5, 310, NAN),
                         base(2, 6, NAN, NAN), spawn(2, 7, -INF, 0)])
    found = openings(land)
    assert [(o.key, o.anchor_objectid, o.anchor_role) for o in found] == [("team:00", 2, "spawn"),
                                                                          ("team:01", 4, "base")]
    assert all(math.isfinite(o.state.x) and math.isfinite(o.state.y) for o in found)
    space = space_gameplay_map([record(500, "Skirmish_Rebel_Star_Base_1", (NAN, 0., 0.), owner=0),
                                record(501, "Skirmish_Empire_Star_Base_1", (900., 900., 0.), owner=1),
                                record(510, "Player_0_Spawn_Point_Marker", (INF, 1., 0.), owner=1)])
    found = openings(space)
    assert [(o.key, o.anchor_objectid, o.anchor_role) for o in found] == [("owner:1", 501, "starbase")]


def test_matching_needs_no_catalogue():
    """Review Focus 3: markers are matched by type CRC, never by a name a
    provider or the game XML gives; gameplay.py is the one matcher."""
    objects = [base(0, 1, 100, 100), spawn(0, 2, 110, 90), base(1, 3, 500, 500), spawn(0, 4, 120, 80),
               spawn(1, 5, 520, 480), record(6, "Prop_Rock", (5., 5., 0.))]
    document = gameplay_map(objects)
    unnamed = start_markers(document)
    names = ["Team_00_Base_Position_Marker", "Team_01_Base_Position_Marker", "Team_00_Spawn_Point_Marker",
             "Team_01_Spawn_Point_Marker", "Prop_Rock"]
    # start_markers takes no provider: the starts are written out from the
    # records above (index in the list, id, x/y, no owner), not recomputed.
    assert unnamed == (
        StartMarkers("team:00", "Team 00", "team", MarkerAt(0, 1, 100., 100.),
                     (MarkerAt(1, 2, 110., 90.), MarkerAt(3, 4, 120., 80.)), False),
        StartMarkers("team:01", "Team 01", "team", MarkerAt(2, 3, 500., 500.),
                     (MarkerAt(4, 5, 520., 480.),), False))
    # The named report (provider and catalogue) finds the same start markers.
    report = gameplay.marker_report(document, provider_for(document, names=names))
    starts = sorted(row.objectid for row in report.rows if row.kind is gameplay.Kind.START)
    assert starts == sorted(e.start.objectid for e in unnamed)
    # The single-matcher guard: no other module of the package matches the names.
    hits = []
    for path in sorted((ROOT / "tededit").rglob("*.py")):
        text = path.read_text(encoding="utf-8").upper()
        if "_SPAWN_POINT_MARKER" in text or "_BASE_POSITION_MARKER" in text:
            hits.append(path.relative_to(ROOT).as_posix())
    assert hits == ["tededit/gameplay.py"]


def sloped_map():
    heights = np.tile(np.arange(33, dtype=np.int16) * 300, (33, 1))  # rises along +x
    return gameplay_map(heights=heights)


def test_camera_on_the_terrain():
    document = sloped_map()
    x, y = 333.3, 400.
    camera = tactical_camera(TacticalState(x, y, 0., 1.), LAND_BUILTIN, document)
    ground = terrain.sample_height(document.heights, x, y) * document.height_scale
    assert ground > 0
    assert tuple(camera.target) == pytest.approx((x, y, ground))
    assert (camera.pitch_deg, camera.distance, camera.yaw_deg) == (pytest.approx(55.), pytest.approx(460.), 0.)
    assert (camera.fov_deg, camera.near, camera.far, camera.hor_plus) == (55., 10., 7000., True)
    eye = camera.eye
    assert eye[0] == pytest.approx(x) and eye[1] < y  # on -y of the target: yaw 0 looks +y
    near = tactical_camera(TacticalState(x, y, 0., 0.), LAND_BUILTIN, document)
    assert (near.pitch_deg, near.distance) == (pytest.approx(27.), pytest.approx(170.))
    # Space: the target stays on z = 0.
    space = tactical_camera(TacticalState(-300., 250., 30., 1.), SPACE_BUILTIN, space_gameplay_map())
    assert tuple(space.target) == pytest.approx((-300., 250., 0.))
    assert (space.pitch_deg, space.distance, space.yaw_deg) == (pytest.approx(50.), pytest.approx(1900.), 30.)
    # Beside a cliff tall enough to break min_height the eye ends 20 above it.
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:16] = 12000  # y <= 300 is a plateau 586 high; the target stands at y = 500 below it
    cliff = gameplay_map(heights=heights)
    camera = tactical_camera(TacticalState(320., 500., 0., 1.), LAND_BUILTIN, cliff)
    eye = camera.eye
    under = terrain.sample_height(cliff.heights, eye[0], eye[1]) * cliff.height_scale
    assert under > editor_camera_eye((320., 500., 0.), 55., 0., 460.)[2]
    assert eye[2] - under == pytest.approx(20.)
    assert tuple(camera.target[:2]) == pytest.approx((320., 500.))
    assert camera.target[2] == pytest.approx(under + 20. - 460. * math.sin(math.radians(55.)))
    # A camera already high enough is left where it is.
    assert tactical_camera(TacticalState(320., 500., 180., 1.), LAND_BUILTIN, cliff).target[2] == pytest.approx(0.)


def test_opening_record():
    """The opening is frozen and carries its state for the controller."""
    opening = openings(gameplay_map([base(0, 1, 100, 100)]))[0]
    assert isinstance(opening, Opening)
    with pytest.raises(AttributeError):
        opening.label = "x"
    assert tactical.TacticalState(1., 2., 0., 1.) == TacticalState(1., 2., 0., 1.)
    assert crc("Team_00_Base_Position_Marker") in gameplay._marker_crcs()


# G2 (ruling, 2026-11-01; E9 a and E2 a OBSERVED in game on FoC land).
CAMERA = (1768.3, 1319.3, 0.)
MAP_CAMERA = "OBSERVED (E9 a, E2 a)"
NEUTRAL = FACTIONS.index("Neutral")


CAMERA_OWNED = "OBSERVED (E2 a), whichever faction owns them"


def _at_camera(opening, label, note, confidence=MAP_CAMERA):
    assert (opening.anchor_objectid, opening.anchor_role, opening.confidence) == (None, "camera", confidence)
    assert (opening.state.x, opening.state.y) == pytest.approx(CAMERA[:2])
    assert (opening.state.yaw_deg, opening.state.zoom) == (0.0, 1.0)      # not the stored yaw
    assert opening.label == label
    assert opening.units_note == note and opening.units_confidence == confidence


def test_no_usable_spawn_opens_at_the_map_camera():
    """A team-layout start with no spawn marker, or only non-Neutral ones,
    opens at the stored camera target, at Distance_Max and yaw 0, and its
    team gets no starting units; the base marker plays no part."""
    document = gameplay_map([base(0, 10, 100, 100, owner=NEUTRAL), base(1, 11, 500, 500, owner=NEUTRAL),
                             spawn(1, 12, 520, 480, owner=NEUTRAL)], camera=CAMERA, camera_yaw=70.)
    none, kept = openings(document, FACTIONS)
    _at_camera(none, "Team 00: map camera (no spawn marker)",
               "Team 00 has no spawn marker: the team gets no starting units (OBSERVED, E9 a, E2 a)")
    assert none.start_objectid == 10 and none.key == "team:00" and none.start_label == "Team 00"
    assert (kept.anchor_objectid, kept.anchor_role, kept.confidence, kept.units_note) == (12, "spawn", OBSERVED, "")
    assert kept.start_objectid == 11
    owned = [base(0, 10, 100, 100, owner=NEUTRAL), spawn(0, 13, 120, 90, owner=1), spawn(0, 14, 130, 80, owner=0)]
    document = gameplay_map(owned, camera=CAMERA)
    [opening] = openings(document, FACTIONS)
    # Session 1 (2026-11-02): OBSERVED whichever faction owns the spawn markers.
    _at_camera(opening, "Team 00: map camera (no Neutral spawn marker)",
               "Team 00 has no Neutral spawn marker: the team gets no starting units (OBSERVED, E2 a, whichever faction owns them)",
               CAMERA_OWNED)
    # R1: without a faction list no owner is judged, so the last spawn marker anchors as before.
    [opening] = openings(document)
    assert (opening.anchor_objectid, opening.confidence, opening.units_note) == (14, OBSERVED, "")
    # R2: with a Neutral one left, the last usable one anchors (a marker with no owner is usable).
    mixed = gameplay_map([base(0, 10, 100, 100), spawn(0, 13, 120, 90, owner=NEUTRAL), spawn(0, 14, 130, 80),
                          spawn(0, 15, 140, 70, owner=1)], camera=CAMERA)
    [opening] = openings(mixed, FACTIONS)
    # Review I1: a team with some non-Neutral spawn markers was not run: THEORY.
    assert (opening.anchor_objectid, opening.anchor_role, opening.confidence) == (
        14, "spawn", "THEORY (E9: some spawn markers not Neutral, last Neutral one used)")
    assert opening.label == "Team 00: spawn marker 14 (THEORY)" and opening.units_note == ""
    # Review M2: a non-finite Neutral marker beside a non-Neutral one: no Neutral spawn marker.
    odd = gameplay_map([base(0, 10, 100, 100), spawn(0, 13, NAN, 90, owner=NEUTRAL), spawn(0, 15, 140, 70, owner=1)],
                       camera=CAMERA)
    [opening] = openings(odd, FACTIONS)
    assert opening.anchor_role == "camera" and opening.label == "Team 00: map camera (no Neutral spawn marker)"
    only_broken = gameplay_map([base(0, 10, 100, 100), spawn(0, 13, NAN, 90, owner=NEUTRAL)], camera=CAMERA)
    [opening] = openings(only_broken, FACTIONS)
    assert opening.label == "Team 00: map camera (no finite spawn marker)"


def test_no_map_camera_falls_back_to_the_base_marker():
    """R3: no stored camera (or an unreadable or non-finite one): the base
    marker, THEORY, and still no starting units."""
    document = gameplay_map([base(0, 10, 100, 100), spawn(0, 13, 120, 90, owner=1)])
    [opening] = openings(document, FACTIONS)
    assert (opening.anchor_objectid, opening.anchor_role) == (10, "base")
    assert opening.confidence == ("THEORY (E9: no Neutral spawn marker and no stored map camera, base marker used)")
    assert opening.label == "Team 00: base marker 10 (THEORY)"
    assert opening.units_note == ("Team 00 has no Neutral spawn marker: the team gets no starting units "
                                  "(OBSERVED, E2 a, whichever faction owns them)")
    assert opening.units_confidence == CAMERA_OWNED
    assert tactical.map_target(gameplay_map()) is None
    assert tactical.map_target(gameplay_map(camera=(NAN, 1., 0.))) is None
    assert tactical.map_target(gameplay_map(camera=CAMERA)) == pytest.approx(CAMERA[:2])
    # A non-finite stored target is no camera: the base marker again.
    [opening] = openings(gameplay_map([base(0, 10, 100, 100)], camera=(1., INF, 0.)), FACTIONS)
    assert opening.anchor_role == "base"


def test_map_camera_on_space_and_the_eaw_layout(monkeypatch):
    """R4: on space the map-camera fallback and its no-units note are
    THEORY; the EaW layout's follow the stored camera as on land, OBSERVED
    on space in session 3 (EaW space Hoth with the Rebel Player_0 marker
    deleted)."""
    monkeypatch.setattr(tactical, "map_target", lambda document: (5., 6.))
    space = space_gameplay_map([base(0, 10, -1000, -1000), spawn(0, 11, -900, -1000, owner=1)])
    [opening] = openings(space, FACTIONS)
    assert (opening.anchor_objectid, opening.anchor_role, opening.state.x, opening.state.y) == (None, "camera", 5., 6.)
    assert opening.confidence == "THEORY (E9: map camera tested on land only)"
    assert opening.label == "Team 00: map camera (no Neutral spawn marker) (THEORY)"
    assert opening.units_note == ("Team 00 has no Neutral spawn marker: the team gets no starting units "
                                  "(THEORY on space: E9 a and E2 a were run on land)")
    assert opening.units_confidence == "THEORY on space (E9 a and E2 a were run on land)"
    eaw = space_gameplay_map([record(500, "Skirmish_Underworld_Star_Base_1", (0., 0., 0.), owner=2)])
    [opening] = openings(eaw, FACTIONS)
    assert (opening.anchor_role, opening.start_objectid, opening.state.x, opening.state.y) == ("camera", 500, 5., 6.)
    assert opening.confidence == "OBSERVED (E2 c; on space, session 3, EaW space skirmish)"
    assert opening.label == "Owner 2 (Skirmish_Underworld_Star_Base_1): map camera (no Player_0 spawn marker)"
    assert opening.units_note == ("Owner 2 (Skirmish_Underworld_Star_Base_1) has no Player_0 spawn marker: the player "
                                  "gets no starting units (OBSERVED, E2 c; on space, session 3)")
    assert opening.units_confidence == "OBSERVED (E2 c; on space, session 3, EaW space skirmish)"
    # A campaign map keeps its THEORY reason beside the map camera.
    land = gameplay_map([base(0, 10, 100, 100), record(43, "Attacker Entry Position", (300., 300., 0.))])
    [opening] = openings(land, FACTIONS)
    assert opening.anchor_role == "camera" and opening.confidence == "THEORY (E9: campaign map)"
    # Review M4: the no-units note is THEORY there too.
    assert opening.units_confidence == "THEORY on a campaign map (E9 a and E2 a were run on skirmish maps)"
    assert opening.units_note.endswith("(THEORY on a campaign map: E9 a and E2 a were run on skirmish maps)")


def test_eaw_layout_opens_at_the_owners_last_player_0_marker():
    """E9 b and E2 c (in-game session 2, 2026-11-02): shipped EaW space Hoth
    opened the Rebel player at its Player_0 marker (3207, -3712), not at the
    last Rebel-owned marker (Player_6, 4512, -4611); on EaW land the Empire
    AI's units came at the last Empire-owned Player_0 marker in file order,
    and a Player_1 or Neutral marker was never used. The opening needs no
    camera table."""
    hoth = space_gameplay_map([
        record(19470, "Skirmish_Rebel_Star_Base_1", (3600., -4000., 0.), owner=0),
        record(19600, "Skirmish_Empire_Star_Base_1", (-3600., 4000., 0.), owner=1),
        record(19473, "Player_0_Spawn_Point_Marker", (3207., -3712., 0.), owner=0),
        record(19603, "Player_0_Spawn_Point_Marker", (-3207., 3712., 0.), owner=1),
        record(26819, "Player_6_Spawn_Point_Marker", (4512., -4611., 0.), owner=0),
        record(26826, "Player_6_Spawn_Point_Marker", (-4512., 4611., 0.), owner=1),
        record(26900, "Player_0_Spawn_Point_Marker", (0., 0., 0.), owner=2),  # a Neutral-side marker, no start
    ])
    found = openings(hoth, FACTIONS)
    assert [(o.key, o.anchor_objectid, o.confidence) for o in found] == [
        ("owner:0", 19473, EAW_OBSERVED), ("owner:1", 19603, EAW_OBSERVED)]
    assert found[0].state == TacticalState(3207., -3712., 0., 1.)
    assert found[0].label == "Owner 0 (Skirmish_Rebel_Star_Base_1): spawn marker 19473"
    # The last of two Player_0 markers in file order wins (E2 c, EaW Ryloth).
    two = space_gameplay_map([
        record(1, "Skirmish_Empire_Star_Base_1", (0., 0., 0.), owner=1),
        record(82, "Player_0_Spawn_Point_Marker", (100., 100., 0.), owner=1),
        record(83, "Player_1_Spawn_Point_Marker", (300., 300., 0.), owner=1),
        record(84, "Player_0_Spawn_Point_Marker", (200., 200., 0.), owner=1)])
    [opening] = openings(two)
    assert (opening.anchor_objectid, opening.confidence) == (84, EAW_OBSERVED)
    import inspect
    assert list(inspect.signature(openings).parameters) == ["document", "factions"]



# In-game session 2 (E2 c, EaW land skirmish): the EaW land layout's starts.
EAW_LAND_CAMERA = "OBSERVED (E2 c)"


def eaw_land(extra=(), **kw):
    """EaW Ryloth's shape: per side a faction reinforcement point and Player_0/Player_1 markers, owned."""
    return gameplay_map([
        record(80, "Reinforcement_Point_Rebel", (500., 500., 0.), owner=0),
        record(81, "Reinforcement_Point_Empire", (2500., 2500., 0.), owner=1),
        record(82, "Player_0_Spawn_Point_Marker", (2400., 2400., 0.), owner=1),
        record(83, "Player_0_Spawn_Point_Marker", (1095., 3081., 0.), owner=0),
        record(85, "Player_1_Spawn_Point_Marker", (3277., 3325., 0.), owner=0),
        record(86, "Reinforcement_Point", (900., 900., 0.), owner=NEUTRAL),
        *extra], **kw)


def test_eaw_land_starts():
    """An EaW land start is an owner of Player_0 spawn markers or of a
    faction reinforcement point; the Neutral owner makes none (with the
    faction list); it opens at the owner's last Player_0 marker."""
    document = eaw_land()
    entries = {entry.key: entry for entry in start_markers(document, FACTIONS)}
    assert list(entries) == ["owner:0", "owner:1"]
    rebel = entries["owner:0"]
    assert (rebel.label, rebel.layout, rebel.start.objectid, rebel.start_role) == ("Owner 0 (Rebel)", "eaw", 80, "point")
    assert [m.objectid for m in rebel.spawns] == [83]      # the Player_1 marker is not used
    found = openings(document, FACTIONS)
    assert [(o.key, o.anchor_objectid, o.anchor_role, o.confidence, o.units_note) for o in found] == [
        ("owner:0", 83, "spawn", EAW_LAND_SPAWN, ""), ("owner:1", 82, "spawn", EAW_LAND_SPAWN, "")]
    assert found[0].label == "Owner 0 (Rebel): spawn marker 83" and found[0].start_objectid == 80
    # Without a faction list the owners are not named and not judged.
    assert [e.label for e in start_markers(document)] == ["Owner 0", "Owner 1"]
    # A point alone or Player_0 markers alone make a start; a Neutral or unowned marker makes none.
    only = gameplay_map([record(1, "Player_0_Spawn_Point_Marker", (10., 10., 0.), owner=1),
                         record(2, "Player_0_Spawn_Point_Marker", (20., 20., 0.), owner=NEUTRAL),
                         record(3, "Player_0_Spawn_Point_Marker", (30., 30., 0.)),
                         record(4, "Reinforcement_Point_Underworld_Plus4_Cap", (40., 40., 0.), owner=0)])
    entries = start_markers(only, FACTIONS)
    assert [(e.key, e.start.objectid, e.start_role, [m.objectid for m in e.spawns]) for e in entries] == [
        ("owner:0", 4, "point", []), ("owner:1", 1, "spawn", [1])]
    # A Team base marker makes the map team layout: the EaW objects are not starts.
    team = eaw_land([base(0, 90, 100, 100)])
    assert [e.key for e in start_markers(team, FACTIONS)] == ["team:00"]
    # Pads, generic points and a land map with none of the above: no start.
    assert start_markers(gameplay_map([record(5, "Reinforcement_Point_Plus2_Cap", (0., 0., 0.), owner=0)]),
                         FACTIONS) == ()


def test_eaw_land_start_without_player_0_opens_at_the_map_camera():
    """E2 c (EaW Tatooine, both Rebel Player_N markers Neutral; EaW Ryloth,
    the Rebel Player_0 marker owned by Empire): no starting units, the
    stored map camera; the Empire AI used the last Empire-owned Player_0."""
    ryloth = gameplay_map([
        record(80, "Reinforcement_Point_Rebel", (500., 500., 0.), owner=0),
        record(81, "Reinforcement_Point_Empire", (2500., 2500., 0.), owner=1),
        record(82, "Player_0_Spawn_Point_Marker", (2400., 2400., 0.), owner=1),
        record(84, "Player_0_Spawn_Point_Marker", (1095., 3081., 0.), owner=1),
        record(85, "Player_1_Spawn_Point_Marker", (3277., 3325., 0.), owner=0)], camera=CAMERA)
    rebel, empire = openings(ryloth, FACTIONS)
    _at_camera(rebel, "Owner 0 (Rebel): map camera (no Player_0 spawn marker)",
               "Owner 0 (Rebel) has no Player_0 spawn marker: the player gets no starting units (OBSERVED, E2 c)",
               EAW_LAND_CAMERA)
    assert rebel.start_objectid == 80
    assert (empire.anchor_objectid, empire.confidence) == (84, EAW_LAND_SPAWN)
    # No stored camera: the start object, THEORY.
    no_camera = gameplay_map([record(80, "Reinforcement_Point_Rebel", (500., 500., 0.), owner=0)])
    [opening] = openings(no_camera, FACTIONS)
    assert (opening.anchor_objectid, opening.anchor_role) == (80, "point")
    assert opening.confidence == ("THEORY (E9: no Player_0 spawn marker and no stored map camera, reinforcement "
                                  "point used; EaW layout)")
    assert opening.label == "Owner 0 (Rebel): reinforcement point 80 (THEORY)"
    # A campaign map: THEORY.
    campaign = gameplay_map([record(80, "Reinforcement_Point_Rebel", (500., 500., 0.), owner=0),
                             record(43, "Attacker Entry Position", (300., 300., 0.))], camera=CAMERA)
    [opening] = openings(campaign, FACTIONS)
    assert opening.confidence == "THEORY (E9: EaW layout; campaign map)"
    assert opening.units_confidence == "THEORY on a campaign map (E2 c was run on skirmish maps)"


def test_eaw_corrupt_player_0_markers_are_theory():
    """Review: a start whose only Player_0 markers have
    non-finite positions was never tested in game: its no-units note and
    its map-camera opening are THEORY and say why."""
    document = gameplay_map([record(80, "Reinforcement_Point_Rebel", (500., 500., 0.), owner=0),
                             record(83, "Player_0_Spawn_Point_Marker", (NAN, 3081., 0.), owner=0)], camera=CAMERA)
    [opening] = openings(document, FACTIONS)
    assert opening.anchor_role == "camera"
    assert opening.label == "Owner 0 (Rebel): map camera (no finite Player_0 spawn marker) (THEORY)"
    assert opening.confidence == "THEORY (E9: Player_0 marker positions not finite, untested; EaW layout)"
    assert opening.units_note == ("Owner 0 (Rebel) has no finite Player_0 spawn marker: the player gets no starting "
                                  "units (THEORY: its Player_0 markers' positions are not finite, never tested in game)")
    assert opening.units_confidence == gameplay.EAW_CORRUPT_CONFIDENCE
