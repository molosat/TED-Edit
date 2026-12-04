"""Check map rules C1-C10 (Phase 7 W6, verification criteria): each rule fires on a
fixture made for it and stays quiet on its neighbour."""
import math
import time
from dataclasses import replace

import numpy as np
import pytest

from tededit import balance, gameplay, lint
from tededit.brushes import Brush, raise_height
from gameplay_helpers import crc, gameplay_map, provider_for, record
from editing_helpers import big_map, make_editable_map  # noqa: F401
from test_features import feature_map, settings_map  # noqa: F401
from test_river_passability import river_track

BASES = (
    lambda: record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=0),
    lambda: record(2, "Team_01_Base_Position_Marker", (500, 500, 0), owner=1),
)


def check(document, rules, **kwargs):
    provider = kwargs.pop("provider", None) or provider_for(document)
    return lint.check_map(document, provider, rules=rules, **kwargs)


def ids(findings):
    return sorted(oid for f in findings for oid in f.objectids)


def test_c1_outside_bounds():
    doc = gameplay_map([*(make() for make in BASES), record(3, "Prop_Rock", (5, 300, 0)),
                        record(4, "Prop_Rock", (300, 300, 0))])
    found = check(doc, ("C1",))
    assert [f.objectids for f in found] == [(3,)] and found[0].position == (5., 300.)
    assert found[0].severity == "warning" and found[0].confidence == "OBSERVED (geometry); effect THEORY"
    # Exactly on the bounds is inside.
    doc = gameplay_map([record(3, "Prop_Rock", (20, 620, 0))])
    assert check(doc, ("C1",)) == ()


def test_c2_buried_or_floating():
    doc = gameplay_map([record(1, "Prop_Rock", (100, 100, -10)), record(2, "Prop_Rock", (200, 100, -4)),
                        record(3, "Prop_Raised", (300, 100, 30)), record(4, "Prop_Raised", (400, 100, 20)),
                        record(5, "Prop_Rock", (500, 100, 60)), record(6, "Prop_Rock", (500, 200, 50))])
    found = {f.objectids[0]: f for f in check(doc, ("C2",))}
    assert sorted(found) == [1, 4, 5]
    assert found[1].severity == found[4].severity == "warning" and found[5].severity == "info"
    assert "10.0 below" in found[1].message and "tolerance 5" in found[1].message
    assert "10.0 below" in found[4].message      # Layer_Z_Adjust 30 counts
    assert all(f.confidence == "THEORY" for f in found.values())
    # The tolerance is the setting's: 12 keeps object 1.
    assert ids(check(doc, ("C2",), tolerance=12.)) == [5]
    # Without the game XML the adjust is unknown and the message says so.
    found = check(doc, ("C2",), provider=provider_for(doc, xml=False, names=("Prop_Rock", "Prop_Raised")))
    assert ids(found) == [1, 5] and all("taken as 0" in f.message for f in found)


def test_c3_type_not_in_catalogue():
    doc = gameplay_map([*(make() for make in BASES), record(3, "Prop_Rock", (300, 300, 0)),
                        record(4, "Unknown_Prop", (310, 300, 0)), record(5, "Unknown_Prop", (320, 300, 0))])
    [finding] = check(doc, ("C3",))
    assert finding.objectids == (4, 5) and f"0x{crc('Unknown_Prop'):08X}" in finding.message
    assert "without crashing (one case, 2026-10-23); other classes are untested (E6)" in finding.message
    assert "2 objects" in finding.message
    assert finding.confidence == "OBSERVED; load effect OBSERVED for one prop type, other classes THEORY (E6)"
    doc = gameplay_map([*(make() for make in BASES), record(3, "Prop_Rock", (300, 300, 0))])
    assert check(doc, ("C3",)) == ()


def test_c3_skipped_without_xml_with_reason():
    doc = gameplay_map([record(4, "Unknown_Prop", (310, 300, 0))])
    [finding] = check(doc, ("C3",), provider=provider_for(doc, xml=False))
    assert finding.skipped and finding.severity == "info" and "no game XML" in finding.message


def test_c4_owner():
    """G1 (ruling, 2026-11-01): C4 keeps the past-factions error and
    lists the marker classifier's owner warnings; a Neutral Team marker is
    no finding (E2 a and b, OBSERVED in game)."""
    doc = gameplay_map([*(make() for make in BASES),                               # Rebel and Empire base markers
                        record(3, "Skirmish_Build_Pad", (300, 300, 0), owner=7, pad=True),
                        record(4, "Team_01_Spawn_Point_Marker", (520, 500, 0), owner=2),     # Neutral
                        record(5, "Team_00_Spawn_Point_Marker", (120, 100, 0), owner=0),
                        record(6, "Prop_Rock", (200, 200, 0), owner=9)])
    found = check(doc, ("C4",))
    errors = [f for f in found if f.severity == "error"]
    assert [f.objectids for f in errors] == [(3,)] and errors[0].confidence == "OBSERVED"
    warnings = {f.objectids: f for f in found if f.severity == "warning"}
    assert sorted(warnings) == [(1,), (2,), (5,)]          # a prop is not a gameplay object
    assert warnings[(1,)].confidence == warnings[(2,)].confidence == "OBSERVED (E2 a)"
    assert warnings[(5,)].confidence == gameplay.OWNER_SPLIT
    assert "no starting units" in warnings[(5,)].message and "camera" not in warnings[(5,)].message
    assert warnings[(1,)].position == (100., 100.)
    # A Neutral Team marker is no finding: the old THEORY warning is gone.
    neutral = [record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=2),
               record(5, "Team_00_Spawn_Point_Marker", (120, 100, 0), owner=2),
               record(7, "Reinforcement_Point_Plus2_Cap", (300, 300, 0), owner=2)]
    doc = gameplay_map(neutral)
    assert check(doc, ("C4",)) == ()
    # A faction-owned reinforcement point on a FoC (team-layout) land map; C5 never lists it.
    doc = gameplay_map([neutral[0], record(7, "Reinforcement_Point_Plus2_Cap", (300, 300, 0), owner=0)])
    [finding] = check(doc, ("C4",))
    assert finding.severity == "warning" and finding.confidence == "OBSERVED (E2 b)"
    assert finding.objectids == (7,) and finding.position == (300., 300.) and "game start" in finding.message
    assert all(f.objectids != (7,) for f in check(doc, ("C5",)))
    [skipped] = check(doc, ("C4",), provider=provider_for(doc, xml=False))
    assert skipped.skipped and "faction list" in skipped.message


def test_c5_start_markers():
    doc = gameplay_map([record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
                        record(2, "Team_02_Base_Position_Marker", (300, 300, 0))], num_players=2)
    found = check(doc, ("C5",))
    assert {f.message.split(" ")[0] for f in found} >= {"Team_02", "num_players"}
    gap = next(f for f in found if "Team_01 has none" in f.message)
    assert gap.objectids == (2,) and gap.confidence == "OBSERVED" and gap.position == (300., 300.)
    count = next(f for f in found if f.message.startswith("num_players"))
    assert count.confidence == "OBSERVED (E3)"
    # Each team needs its own reinforcement point beside its base: with both, C5 is quiet.
    points = ("Team_00_Reinforcement_Point_Plus2_Cap", "Team_01_Reinforcement_Point_Plus2_Cap")
    doc = gameplay_map([make() for make in BASES] + [record(3, points[0], (200, 100, 0)),
                                                     record(4, points[1], (400, 500, 0))], num_players=2)
    named = provider_for(doc, names=("Team_00_Base_Position_Marker", "Team_01_Base_Position_Marker", *points))
    assert check(doc, ("C5",), provider=named) == ()


def test_c5_player_count_without_any_base_marker():
    """Review fix (M5): a map declaring two players with no Team base
    marker gets the player-count finding (spec C5, as W6)."""
    doc = gameplay_map([record(3, "Skirmish_Build_Pad", (300, 300, 0), pad=True)], num_players=2)
    [finding] = check(doc, ("C5",))
    assert finding.message.startswith("num_players is 2 but 0 consecutive base markers")
    assert finding.confidence == "OBSERVED (E3)" and finding.objectids == () and finding.position is None
    assert check(gameplay_map([], num_players=0), ("C5",)) == ()


def walled(objects, wall=True):
    codes = np.ones((33, 33), dtype=np.uint32)
    if wall:
        codes[:, 16] = 0          # impassable for every class
    return gameplay_map(objects, codes=codes)


def test_c6_unreachable():
    objects = [record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
               record(2, "Team_01_Base_Position_Marker", (500, 100, 0)),
               record(3, "Skirmish_Build_Pad", (200, 300, 0), pad=True),
               record(4, "Skirmish_Build_Pad", (500, 500, 0), pad=True),
               record(5, "Garrison_Bunker_Capturable", (520, 300, 0))]
    doc = walled(objects)
    found = check(doc, ("C6",))
    assert ids(found) == [2, 4, 5]
    assert all(f.confidence == "OBSERVED (graph)" and balance.MATRIX_NOTE in f.message for f in found)
    assert any("Team_01's start" in f.message for f in found)
    # The same graph as the balance report: what it cannot reach from Team_00.
    report = balance.report(doc, provider_for(doc))
    teams = dict(report.starts)
    unreachable = sorted([oid for (team, oid), d in report.targets.items() if team == 0 and math.isinf(d)]
                         + [teams[b] for (a, b), d in report.start_pairs.items() if a == 0 and math.isinf(d)])
    assert unreachable == [2, 4, 5]
    assert check(walled(objects, wall=False), ("C6",)) == ()


def test_c6_skipped_without_starts():
    doc = walled([record(3, "Skirmish_Build_Pad", (200, 300, 0), pad=True)])
    [finding] = check(doc, ("C6",))
    assert finding.skipped and "Team_00 has no base marker" in finding.message


def test_c6_needs_start_0_and_never_substitutes_another_team():
    """Review fix (M5): spec C6 measures from start 0; without Team_00's
    base marker it says so instead of measuring from Team_01."""
    doc = walled([record(2, "Team_01_Base_Position_Marker", (100, 100, 0)),
                  record(4, "Skirmish_Build_Pad", (500, 500, 0), pad=True)])
    [finding] = check(doc, ("C6",))
    assert finding.skipped and "Team_00 has no base marker" in finding.message and "start 0" in finding.message
    assert finding.objectids == ()


def test_c6_reaches_a_target_through_its_own_cells_twice():
    """Review fix (M5): the same graph as the balance report, where a path
    enters a target's own cells, leaves them and enters them again."""
    doc = gameplay_map([record(1, "Team_00_Base_Position_Marker", (100, 320, 0)),
                        record(2, "Skirmish_Build_Pad", (500, 320, 0), pad=True)])
    walls = frozenset((x, y) for x in (10, 20) for y in range(33))
    doc.object_cells = lambda oid: walls if oid == 2 else frozenset()
    assert check(doc, ("C6",)) == ()
    assert math.isfinite(balance.report(doc, provider_for(doc)).targets[(0, 2)])
    # The walls block every other object's path: a capture point behind them is unreachable.
    doc = gameplay_map([record(1, "Team_00_Base_Position_Marker", (100, 320, 0)),
                        record(2, "Skirmish_Build_Pad", (500, 320, 0), pad=True),
                        record(3, "Garrison_Bunker_Capturable", (500, 100, 0))])
    doc.object_cells = lambda oid: walls if oid == 2 else frozenset()
    assert ids(check(doc, ("C6",))) == [3]


def test_unavailable_c7_and_c8_say_skipped_with_the_reason():
    """Review fix (M5): no silent clean result when the zones or the
    rivers cannot be checked."""
    from editing_helpers import object_map
    doc = gameplay_map([make() for make in BASES])
    assert doc.zones is None
    [zones] = check(doc, ("C7",))
    assert zones.skipped and "no AI zone list" in zones.message
    doc.errors["zones"] = "bad zone leaf"
    [zones] = check(doc, ("C7",))
    assert zones.skipped and "not readable" in zones.message and "bad zone leaf" in zones.message
    space = object_map("space")
    [rivers] = check(space, ("C8",))
    assert rivers.skipped and "space" in rivers.message
    doc = gameplay_map([make() for make in BASES])
    doc.passability = None
    [rivers] = check(doc, ("C8",))
    assert rivers.skipped and "passability" in rivers.message
    doc = gameplay_map([make() for make in BASES])
    doc.errors["tracks"] = "bad track leaf"
    [rivers] = check(doc, ("C8",))
    assert rivers.skipped and "bad track leaf" in rivers.message


def test_c7_zone_without_connections(feature_map):
    doc, _ = feature_map
    assert check(doc, ("C7",)) == ()           # Alpha has a connection
    doc.add_zone("Beta", (100., 120., 0.))
    [finding] = check(doc, ("C7",))
    assert "Beta" in finding.message and finding.position == (100., 120.) and finding.confidence == "OBSERVED"


def test_c8_river_without_water(feature_map):
    doc, _ = feature_map
    assert check(doc, ("C8",)) == ()
    index = river_track(doc)
    [finding] = check(doc, ("C8",))
    assert f"River track {index}" in finding.message and "lack the Water code" in finding.message
    assert finding.position is not None and finding.confidence == "OBSERVED"
    doc.apply_river_passability(index)
    assert check(doc, ("C8",)) == ()


def test_c9_lighting_stale(feature_map):
    doc, _ = feature_map
    assert check(doc, ("C9",)) == ()
    raise_height(doc, Brush(radius=40, strength=25), (60, 40))
    [finding] = check(doc, ("C9",))
    assert finding.rule == "C9" and finding.place == "Map" and finding.confidence == "OBSERVED"


def test_c10_missing_preview(tmp_path, monkeypatch):
    from tededit import gamedata
    monkeypatch.setattr(gamedata, "find_game_roots", lambda: [])
    doc = gameplay_map([make() for make in BASES], path=str(tmp_path / "Skirmish_Test.ted"))
    mod = tmp_path / "MyMod"
    [finding] = check(doc, ("C10",), mod_root=mod)
    assert finding.severity == "info" and not finding.skipped
    assert "Skirmish_Test.DDS" in finding.message
    target = mod / "Data" / "Art" / "Textures" / "Skirmish_Test.DDS"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"DDS ")
    assert check(doc, ("C10",), mod_root=mod) == ()


def test_c10_skipped_without_mod_folder():
    doc = gameplay_map([make() for make in BASES])
    [finding] = check(doc, ("C10",))
    assert finding.skipped and "no mod folder" in finding.message


def test_every_finding_has_confidence_and_place(feature_map):
    doc = gameplay_map([record(1, "Team_00_Base_Position_Marker", (100, 100, -20)),
                        record(2, "Team_02_Base_Position_Marker", (5, 300, 0), owner=7),
                        record(3, "Skirmish_Build_Pad", (300, 300, 80), owner=9, pad=True),
                        record(4, "Unknown_Prop", (310, 300, 0))], num_players=3)
    findings = check(doc, lint.RULES) + check(feature_map[0], lint.RULES)
    assert {f.rule for f in findings} >= {"C1", "C2", "C3", "C4", "C5", "C10"}
    for finding in findings:
        assert finding.rule in lint.RULES and finding.severity in lint.SEVERITIES
        assert "OBSERVED" in finding.confidence or "THEORY" in finding.confidence
        assert finding.message
        map_wide = finding.rule in ("C9", "C10") or finding.skipped
        assert finding.position is not None or map_wide, finding
        assert finding.objectids or map_wide or finding.rule in ("C7", "C8"), finding


def test_sort_key_orders_error_warning_info():
    findings = [lint.Finding("C2", "info", "THEORY", "a"), lint.Finding("C1", "warning", "OBSERVED", "b"),
                lint.Finding("C4", "error", "OBSERVED", "c"), lint.Finding("C1", "info", "OBSERVED", "d")]
    assert [f.message for f in sorted(findings, key=lint.sort_key)] == ["c", "b", "d", "a"]


def test_cancelled_raises_and_unknown_rule_refused():
    doc = gameplay_map([make() for make in BASES])
    with pytest.raises(lint.Cancelled):
        check(doc, lint.RULES, cancelled=lambda: True)
    with pytest.raises(ValueError, match="Unknown check rule C16"):
        check(doc, ("C16",))


def test_a_failing_rule_is_reported_not_raised(monkeypatch):
    doc = gameplay_map([make() for make in BASES])
    monkeypatch.setitem(lint.CHECKS, "C7", lambda ctx: 1 / 0)
    [finding] = check(doc, ("C7",))
    assert finding.skipped and "the rule failed" in finding.message


WITHOUT_C6 = tuple(rule for rule in lint.RULES if rule != "C6")


def test_check_without_c6_under_2s_on_big_map(big_map):
    start = time.perf_counter()
    findings = check(big_map, WITHOUT_C6)
    elapsed = time.perf_counter() - start
    print(f"check without C6, big_map 201x201: {elapsed:.3f} s, {len(findings)} findings")
    assert elapsed <= 2.0
    # A populated land map: 2000 objects on 249 x 249.
    rng = np.random.default_rng(3)
    names = ("Prop_Rock", "Prop_Raised", "Unknown_Prop", "Skirmish_Build_Pad")
    objects = [record(i + 1, names[i % 4], (*rng.uniform(0, 4960, 2), rng.uniform(-20, 80)), owner=i % 5,
                      pad=names[i % 4] == "Skirmish_Build_Pad") for i in range(2000)]
    doc = gameplay_map(objects, size=249, bounds=((40., 40.), (4900., 4900.)))
    provider = provider_for(doc)
    start = time.perf_counter()
    findings = lint.check_map(doc, provider, rules=WITHOUT_C6)
    elapsed = time.perf_counter() - start
    print(f"check without C6, 249x249 with 2000 objects: {elapsed:.3f} s, {len(findings)} findings")
    assert elapsed <= 2.0 and len(findings) > 100


def test_ground_heights_match_the_vertical_offset_base(tmp_path):
    from tededit.object_fields import ground_height
    rng = np.random.default_rng(5)
    doc = make_editable_map(tmp_path, rng.integers(-300, 300, (33, 33)).astype(np.int16))
    points = rng.uniform(-50, 700, (200, 2))
    expected = [ground_height(doc, x, y) for x, y in points]
    np.testing.assert_allclose(lint.ground_heights(doc, points), expected, atol=1e-3)


def test_c8_follows_a_moved_river(feature_map):
    doc, _ = feature_map
    index = river_track(doc)
    doc.apply_river_passability(index)
    assert check(doc, ("C8",)) == ()
    doc.move_control_point(index, 2, 300, 300, 0)      # new ribbon cells, read again
    [finding] = check(doc, ("C8",))
    assert f"River track {index}" in finding.message


def test_c2_empty_layer_z_adjust_is_unknown():
    """an empty ``<Layer_Z_Adjust/>`` is unknown (taken
    as 0 and said so), as a type without the game XML is."""
    from gameplay_helpers import TYPES_XML, catalogue
    xml = TYPES_XML.replace(b"</GameObjectFiles>",
                            b'<Props Name="Prop_Empty"><Layer_Z_Adjust/></Props></GameObjectFiles>')
    doc = gameplay_map([record(1, "Prop_Empty", (100, 100, -10)), record(2, "Prop_Raised", (300, 100, 20))])
    provider = provider_for(doc)
    provider.xml = catalogue(xml)
    found = {f.objectids[0]: f for f in check(doc, ("C2",), provider=provider)}
    assert sorted(found) == [1, 2]
    assert "10.0 below" in found[1].message and "taken as 0" in found[1].message
    assert "taken as 0" not in found[2].message


def test_c2_skips_flying_types() -> None:
    """birds fly at their Hover_Offset, so C2 never calls one buried, at ground + Layer_Z_Adjust or at the ground
    (shipped Dantooine stores both)."""
    from gameplay_helpers import TYPES_XML, catalogue
    bird_xml: bytes = (b'<Indigenous_Unit Name="Bird_Test"><MovementClass>Flying</MovementClass>'
                       b'<Layer_Z_Adjust>50.0</Layer_Z_Adjust></Indigenous_Unit></GameObjectFiles>')
    xml: bytes = TYPES_XML.replace(b"</GameObjectFiles>", bird_xml)
    doc = gameplay_map([record(1, "Bird_Test", (100, 100, 0)), record(2, "Bird_Test", (300, 100, 50)),
                        record(3, "Prop_Raised", (500, 100, -40))])
    provider = provider_for(doc)
    provider.xml = catalogue(xml)
    assert [f.objectids[0] for f in check(doc, ("C2",), provider=provider)] == [3]
