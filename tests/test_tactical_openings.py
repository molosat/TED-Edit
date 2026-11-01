"""Opening cameras (X11, E9): the start markers by type CRC in object order,
the last spawn marker as the anchor, the fallbacks and their confidence,
and the posed tactical camera on the terrain (Decisions 4 and 5)."""
import math
from pathlib import Path

import numpy as np
import pytest

from gameplay_helpers import crc, gameplay_map, provider_for, record, space_gameplay_map
from tededit import gameplay, tactical, terrain
from tededit.d3d.camera import editor_camera_eye
from tededit.gameplay import MarkerAt, start_markers
from tededit.tactical import LAND_BUILTIN, SPACE_BUILTIN, Opening, TacticalState, openings, tactical_camera

ROOT = Path(__file__).resolve().parents[1]
OBSERVED = "OBSERVED (E9)"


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
    found = openings(document, SPACE_BUILTIN if space else LAND_BUILTIN)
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
        record(511, "Player_1_Spawn_Point_Marker", (1400., 1300., 0.), owner=1),
        record(512, "Player_1_Spawn_Point_Marker", (-1350., -1250., 0.), owner=0),  # owner, not the name
        record(513, "Player_0_Spawn_Point_Marker", (0., 0., 0.)),  # no owner: never claimed
        record(514, "Player_1_Spawn_Point_Marker", (1450., 1350., 0.), owner=1),
    ]


THEORY_BASE = "THEORY (E9: no spawn marker, base marker used)"
FALLBACKS = {
    "no spawn marker": (gameplay_map, [base(0, 10, 100, 100), base(1, 11, 500, 500), spawn(1, 12, 520, 480)],
                        [("team:00", 10, "base", THEORY_BASE), ("team:01", 12, "spawn", OBSERVED)]),
    "duplicate base markers": (gameplay_map, [base(0, 20, 100, 100), base(0, 21, 300, 300), base(0, 22, 50, 50)],
                               [("team:00", 20, "base", THEORY_BASE)]),
    "spawns without a base": (gameplay_map, [spawn(0, 30, 100, 100), base(1, 31, 500, 500)],
                              [("team:01", 31, "base", THEORY_BASE)]),
    "eaw layout": (space_gameplay_map, eaw_space(),
                   [("owner:0", 512, "spawn", "THEORY (E9: EaW layout)"),
                    ("owner:1", 514, "spawn", "THEORY (E9: EaW layout)")]),
    "eaw starbase only": (space_gameplay_map, [record(500, "Skirmish_Underworld_Star_Base_1", (0., 0., 0.), owner=2),
                                               record(501, "Skirmish_Rebel_Star_Base_1", (9., 9., 0.))],
                          [("owner:2", 500, "starbase", "THEORY (E9: no spawn marker, starbase used; EaW layout)")]),
    "campaign map": (gameplay_map, [base(0, 40, 100, 100), spawn(0, 41, 120, 90), base(1, 42, 500, 500),
                                    record(43, "Attacker Entry Position", (300., 300., 0.))],
                     [("team:00", 41, "spawn", "THEORY (E9: campaign map)"),
                      ("team:01", 42, "base", "THEORY (E9: no spawn marker, base marker used; campaign map)")]),
    "defender marks a campaign": (space_gameplay_map, eaw_space() + [record(44, "Defending Forces Position", (0., 9., 0.))],
                                  [("owner:0", 512, "spawn", "THEORY (E9: EaW layout; campaign map)"),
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
    found = openings(document, SPACE_BUILTIN if document.kind == "space" else LAND_BUILTIN)
    assert [(o.key, o.anchor_objectid, o.anchor_role, o.confidence) for o in found] == expected
    assert found == () if not expected else isinstance(found, tuple)
    for opening in found:
        anchor = next(obj for obj in document.objects if obj.objectid == opening.anchor_objectid)
        assert opening.state == TacticalState(float(anchor.position[0]), float(anchor.position[1]), 0.0, 1.0)
        theory = opening.confidence != OBSERVED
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
        assert [m.objectid for m in entries["owner:0"].spawns] == [510, 512]
        assert [m.objectid for m in entries["owner:1"].spawns] == [511, 514]
        claimed = {m.objectid for entry in entries.values() for m in entry.spawns}
        assert 513 not in claimed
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
    found = openings(land, LAND_BUILTIN)
    assert [(o.key, o.anchor_objectid, o.anchor_role) for o in found] == [("team:00", 2, "spawn"),
                                                                          ("team:01", 4, "base")]
    assert all(math.isfinite(o.state.x) and math.isfinite(o.state.y) for o in found)
    space = space_gameplay_map([record(500, "Skirmish_Rebel_Star_Base_1", (NAN, 0., 0.), owner=0),
                                record(501, "Skirmish_Empire_Star_Base_1", (900., 900., 0.), owner=1),
                                record(510, "Player_1_Spawn_Point_Marker", (INF, 1., 0.), owner=1)])
    found = openings(space, SPACE_BUILTIN)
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
    # start_markers takes no provider: the same records read again match the same.
    assert start_markers(gameplay_map(objects)) == unnamed
    assert [(e.key, e.start.objectid, [m.objectid for m in e.spawns]) for e in unnamed] == [
        ("team:00", 1, [2, 4]), ("team:01", 3, [5])]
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
    opening = openings(gameplay_map([base(0, 1, 100, 100)]), LAND_BUILTIN)[0]
    assert isinstance(opening, Opening)
    with pytest.raises(AttributeError):
        opening.label = "x"
    assert tactical.TacticalState(1., 2., 0., 1.) == TacticalState(1., 2., 0., 1.)
    assert crc("Team_00_Base_Position_Marker") in gameplay._marker_crcs()
