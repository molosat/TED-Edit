"""The symmetry checker and Check map rule C11 (Phase 8 X6, Decisions 2-3)."""

import time

import numpy as np
import pytest

from tededit import kernel, lint, symmetry, symmetry_check
from tededit.object_layers import UserLayer
from tededit.symmetry_check import match_key
from editing_helpers import (MIRROR_OBJECTS, app, fake_3d, layered, make_window, mirror_heights,  # noqa: F401
                             mirror_map, mirror_provider, object_map)

crc = kernel.import_kernel_module("crc").eaw_crc32


def rows_of(doc, provider=None):
    names = {crc(n): n for _, n, _ in MIRROR_OBJECTS}
    return [(o.objectid, match_key(names.get(o.type_crc), o.type_crc), o.position[0], o.position[1])
            for o in doc.objects]


def moved(dx):
    return tuple((oid, name, (x + dx, y, z)) if oid == 12 else (oid, name, (x, y, z))
                 for oid, name, (x, y, z) in MIRROR_OBJECTS)


def test_symmetric_map_has_no_differences(tmp_path):
    doc = mirror_map(tmp_path)
    report = symmetry_check.compute(doc.heights, doc.layers, rows_of(doc), "X")
    assert not report.height_diff.any() and not report.slot_diff.any()
    assert report.unmatched == () and report.object_count == 0
    assert (report.rgba[..., 3] == 0).all() and report.tint.empty
    other = symmetry_check.compute(doc.heights, doc.layers, rows_of(doc), "Y")
    assert other.height_diff.any() and other.slot_diff.any() and other.unmatched


def test_height_tolerance_is_raw_steps():
    heights, layers = mirror_heights()
    two = heights.copy()
    two[5, 3] += 2
    h, s = symmetry_check.terrain_differences(two, layers, "X", 2)
    assert not h.any() and not s.any()
    three = heights.copy()
    three[5, 3] += 3
    h, s = symmetry_check.terrain_differences(three, layers, "X", 2)
    assert set(zip(*np.nonzero(h))) == {(5, 3), (5, 29)} and not s.any()
    h, s = symmetry_check.terrain_differences(three, None, "X", 2)
    assert not s.any()


def test_slot_difference_is_exact():
    heights, layers = mirror_heights()
    layers = layers.copy()
    layers[7, 2] = (layers[7, 2] + 1) % 3
    h, s = symmetry_check.terrain_differences(heights, layers, "X", 2)
    assert set(zip(*np.nonzero(s))) == {(7, 2), (7, 30)} and not h.any()


def test_team_markers_match_across_teams_and_axis_objects_match_themselves(tmp_path):
    assert match_key("Team_00_Base_Position_Marker", 1) == match_key("Team_01_Base_Position_Marker", 2)
    assert match_key("Prop_A", 1) == match_key("PROP_A", 2) == "PROP_A"
    assert match_key(None, 0x1234) == 0x1234
    doc = mirror_map(tmp_path)
    rows = rows_of(doc)
    assert symmetry_check.unmatched_objects(rows, "X", 33, 33, 20.0) == ()
    alone = [r for r in rows if r[0] == 15]
    assert symmetry_check.unmatched_objects(alone, "X", 33, 33, 20.0) == ()


def test_unmatched_object_and_tolerance(tmp_path):
    near = mirror_map(tmp_path, objects=moved(19), name="near.ted")
    assert symmetry_check.unmatched_objects(rows_of(near), "X", 33, 33, 20.0) == ()
    far = mirror_map(tmp_path, objects=moved(21), name="far.ted")
    assert symmetry_check.unmatched_objects(rows_of(far), "X", 33, 33, 20.0) == ((11, 1), (12, 1))


def _reference_compare(rows, mode, width, height, tolerance):
    """compare_objects by a plain all-pairs walk: every image judged; a
    definite failure under any image wins over an uncertain one."""
    out, uncertain = [], []
    for objectid, key, x, y in rows:
        definite, doubt = None, False
        for mx, my, k in symmetry.images(mode, x, y, width, height):
            close = [(k2, x2, y2) for _o, k2, x2, y2 in rows if (x2 - mx) ** 2 + (y2 - my) ** 2 <= tolerance ** 2]
            if any(k2 == key for k2, *_ in close):
                continue
            if any(symmetry_check.unnamed(k2) != symmetry_check.unnamed(key) or symmetry_check.unnamed(key)
                   for k2, *_ in close):
                doubt = True
                continue
            definite = k
            break
        if definite is not None:
            out.append((objectid, definite))
        elif doubt:
            uncertain.append(objectid)
    return tuple(out), tuple(uncertain)


@pytest.mark.parametrize("mode", ["X", "Y", "Diagonal", "180°", "4-way"])
def test_compare_objects_matches_the_reference(mode):
    """real expected matches per mode, named and unnamed keys
    mixed, against the all-pairs reference."""
    rng = np.random.default_rng(11)
    pts = rng.uniform(0, 640, (120, 2))
    rows = []
    for i, (x, y) in enumerate(pts):
        key = f"T{i % 3}" if i % 4 else 0x1000 + i % 2
        rows.append((i, key, float(x), float(y)))
        if i % 2:                                   # half of them get one mirrored partner
            mx, my, _k = symmetry.images(mode, x, y, 33, 33)[0]
            rows.append((1000 + i, key, mx, my))
    got = symmetry_check.compare_objects(rows, mode, 33, 33, 20.0)
    assert got == _reference_compare(rows, mode, 33, 33, 20.0)
    assert got[0]                                   # something is genuinely unmatched


@pytest.mark.parametrize("mode, expected", [
    ("X", ((), {1, 2})),                            # the X image holds the other unnamed type: uncertain
    ("Y", (((1, 1), (2, 1)), set())),
    ("180°", (((1, 1), (2, 1)), set())),
    ("4-way", (((1, 2), (2, 2)), set())),          # uncertain under X, definite under Y: unmatched
])
def test_a_definite_failure_beats_an_uncertain_image(mode, expected):
    """compare_objects judges every image; an uncertain
    X image no longer hides a definite Y or 180 failure in 4-way."""
    rows = [(1, 0x1111, 100.0, 100.0), (2, 0x2222, 540.0, 100.0)]
    unmatched, uncertain = symmetry_check.compare_objects(rows, mode, 33, 33, 20.0)
    assert (unmatched, set(uncertain)) == expected


def test_four_way_expected_matches():
    """The four quadrant images of one named type match; removing one
    corner leaves each object whose image lay there unmatched, by the
    rule that maps it there."""
    full = [(1, "T", 100.0, 100.0), (2, "T", 540.0, 100.0), (3, "T", 100.0, 540.0), (4, "T", 540.0, 540.0)]
    assert symmetry_check.compare_objects(full, "4-way", 33, 33, 20.0) == ((), ())
    assert symmetry_check.compare_objects(full[:3], "4-way", 33, 33, 20.0) == (((1, 3), (2, 2), (3, 1)), ())


def test_unmatched_uses_no_all_pairs_loop():
    rng = np.random.default_rng(5)
    rows = [(i, f"T{i % 40}", float(x), float(y))
            for i, (x, y) in enumerate(zip(rng.uniform(0, 10240, 4000), rng.uniform(0, 10240, 4000)))]
    small = rows[:300]
    assert symmetry_check.compare_objects(small, "4-way", 513, 513, 20.0) ==         _reference_compare(small, "4-way", 513, 513, 20.0)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        symmetry_check.unmatched_objects(rows, "4-way", 513, 513, 20.0)
        times.append(time.perf_counter() - start)
    # Machine load only ever adds time, so the fastest run is this code's own cost;
    # an all-pairs loop over 4000 rows would take seconds in every run.
    assert min(times) <= 0.05


def test_rgba_colours(tmp_path):
    heights, layers = mirror_heights()
    heights, layers = heights.copy(), layers.copy()
    heights[3, 3] += 50                            # height only
    layers[9, 4] = (layers[9, 4] + 1) % 3          # slot only
    heights[20, 5] += 50                           # both
    layers[20, 5] = (layers[20, 5] + 1) % 3
    rows = [(1, "A", 400.0, 600.0)]                # no image: unmatched, nearest vertex (20, 30)
    report = symmetry_check.compute(heights, layers, rows, "X")
    rgba = report.rgba
    assert tuple(rgba[3, 3]) == (*symmetry_check.HEIGHT_RGB, 255)
    assert tuple(rgba[9, 4]) == (*symmetry_check.SLOT_RGB, 255)
    assert tuple(rgba[20, 5]) == (*symmetry_check.BOTH_RGB, 255)
    assert report.unmatched == ((1, 1),)
    for iy in (29, 30, 31):
        for ix in (19, 20, 21):
            assert tuple(rgba[iy, ix]) == (*symmetry_check.OBJECT_RGB, 255)
    marked = {(3, 3), (3, 29), (9, 4), (9, 28), (20, 5), (20, 27)} | {(y, x) for y in (29, 30, 31)
                                                                         for x in (19, 20, 21)}
    rest = np.ones((33, 33), bool)
    for y, x in marked:
        rest[y, x] = False
    assert (rgba[rest, 3] == 0).all()
    assert report.height_count == 4 and report.slot_count == 4 and report.object_count == 1
    assert "1 objects have no counterpart" in report.summary and "(X mirror)" in report.summary
    tint = report.tint                                  # 1 x 1 blocks: a vertex colours the cell it starts
    drawn = {(int(y), int(x)) for y, x in zip(*np.nonzero(tint.rgba[..., 3]))}
    assert tint.stride == 1 and drawn == {(min(y, 31), min(x, 31)) for y, x in marked}
    assert (tint.rgba[tint.rgba[..., 3] > 0, 3] == round(symmetry_check.MESH_ALPHA * 255)).all()


def test_patches_on_the_source_side_only():
    heights, layers = mirror_heights()
    heights = heights.copy()
    heights[1:4, 1:3] += 50                        # 6 left vertices in block (0, 0)
    heights[18:20, 2] += 50                        # 2 left vertices in block (1, 0)
    report = symmetry_check.compute(heights, layers, [], "X")
    patches = symmetry_check.terrain_patches(report, "left")
    assert patches == ((6, (150.0, 150.0)), (2, (150.0, 470.0)))
    # Only the left side counts; the right images are not patches of their own.
    assert sum(n for n, _ in patches) == 8 and report.height_count == 16


def check(doc, **kwargs):
    return lint.check_map(doc, mirror_provider(doc), **kwargs)


def test_c11_silent_when_mirror_off(tmp_path):
    doc = mirror_map(tmp_path, objects=moved(40))
    found = check(doc)
    assert found == check(doc, rules=tuple(rule for rule in lint.RULES if rule != "C11"))
    assert not any(f.rule == "C11" for f in found)
    assert lint.RULES[-1] == "C15" and lint.TITLES["C11"] == "Symmetry"


def test_c11_findings_and_order(tmp_path):
    heights, layers = mirror_heights()
    heights = heights.copy()
    heights[1:4, 1:3] += 50
    heights[18:20, 2] += 50
    doc = mirror_map(tmp_path, heights=heights, objects=moved(40))
    found = check(doc, rules=("C11",), mirror="X")
    assert [f.severity for f in found] == ["warning"] * 4
    first, second = found[:2]
    assert first.objectids == (11,) and first.position == (100.0, 200.0)
    assert second.objectids == (12,) and second.position == (580.0, 200.0)
    assert "PROP_A (11) has no mirrored counterpart within 20 units (X mirror)" == first.message
    assert found[2].position == (150.0, 150.0) and found[3].position == (150.0, 470.0)
    assert found[2].message.startswith("6 vertices around (150, 150) differ from their X mirror image")
    assert all(f.confidence == "OBSERVED (geometry)" for f in found)
    # The tolerances are the check's.
    assert check(doc, rules=("C11",), mirror="X", symmetry_tolerance=50.0)[0].objectids == ()


def test_c11_caps_patches_with_one_info(tmp_path):
    big = np.zeros((161, 321), np.int16)          # ten left patch columns, eleven rows
    for k in range(60):
        by, bx = divmod(k, 10)
        big[by * 16 + 1, bx * 16 + 1] = 100
    doc = mirror_map(tmp_path, heights=big, objects=(), bounds=None)
    found = check(doc, rules=("C11",), mirror="X")
    warnings = [f for f in found if f.severity == "warning"]
    infos = [f for f in found if f.severity == "info"]
    assert len(warnings) == symmetry_check.MAX_TERRAIN_FINDINGS
    assert len(infos) == 1 and infos[0].message == ("10 more patches differ (the Symmetry differences layer "
                                                    "shows every vertex)")
    assert found[-1] is infos[0]


def test_c11_counts_hidden_objects(tmp_path):
    doc = mirror_map(tmp_path)
    layered(doc, layers=(UserLayer("H", (12,), hidden=True),))
    assert check(doc, rules=("C11",), mirror="X") == ()
    doc = mirror_map(tmp_path, objects=moved(40), name="moved.ted")
    layered(doc, layers=(UserLayer("H", (12,), hidden=True),))
    assert {f.objectids for f in check(doc, rules=("C11",), mirror="X")} == {(11,), (12,)}


def test_c11_space_and_unusable_mode(tmp_path):
    space = object_map("space")
    found = lint.check_map(space, None, rules=("C11",), mirror="X")
    assert len(found) == 1 and found[0].skipped and "space maps have no mirror grid" in found[0].message
    narrow = np.zeros((17, 33), np.int16)
    from editing_helpers import make_editable_map
    doc = make_editable_map(tmp_path, narrow)
    found = lint.check_map(doc, None, rules=("C11",), mirror="Diagonal")
    assert len(found) == 1 and found[0].skipped and symmetry.DIAGONAL_REASON in found[0].message


def test_check_inputs_include_mirror_and_tolerances(tmp_path, app):
    from test_mirror_strokes import hub_for
    for change in (("session", "mirror", "X"), ("gameplay", "symmetry_tolerance", 30.0),
                   ("gameplay", "symmetry_height_tolerance", 5)):
        hub = hub_for(mirror_map(tmp_path))
        gameplay = hub.gameplay
        gameplay.findings = ()
        gameplay._check_inputs_shown = gameplay._check_inputs()
        gameplay.check_stale = False
        target = hub.session_controller if change[0] == "session" else gameplay
        assert target.set(change[1], change[2])
        assert gameplay.check_stale, change


def test_check_panel_lists_the_tolerances(make_window, app):
    from test_ui_interface_switch import switch
    from tededit.ui.check_panel import CHECK_SETTINGS
    assert {"gameplay.symmetry_tolerance", "gameplay.symmetry_height_tolerance"} <= set(CHECK_SETTINGS)
    for shell in ("legacy", "modern"):
        window = make_window()
        if shell == "modern":
            assert switch(window, app, "modern")[0]
        panel = window.shell.right_panel.check if shell == "modern" else window.check_dock.panel
        assert {"gameplay.symmetry_tolerance", "gameplay.symmetry_height_tolerance"} <= set(panel.controls)
        assert {"gameplay.symmetry_tolerance", "gameplay.symmetry_height_tolerance"} <= window.shell.reachable()
    tooltip = window.controllers.registry.command("map.check")[1].tooltip
    assert "C1-C12" in tooltip


def test_c11_finding_click_centres(make_window, app):
    from test_ui_check import OBJECTS, open_check, run_check
    from gameplay_helpers import gameplay_map
    window = make_window()
    panel = open_check(window, app, gameplay_map([make() for make in OBJECTS], num_players=2), "legacy")
    assert window.controllers.session_controller.set("mirror", "X")
    findings = run_check(window)
    target = next(f for f in findings if f.rule == "C11" and f.objectids)
    row = next(i for i in range(panel.list.topLevelItemCount())
               if panel.list.topLevelItem(i).text(1) == "C11" and target.message in panel.list.topLevelItem(i).text(2))
    panel.list.itemClicked.emit(panel.list.topLevelItem(row), 2)
    app.processEvents()
    assert window.controllers.objects.selected_ids() == target.objectids
    assert window.controllers.camera.current().target[:2] == pytest.approx(target.position)
    assert not window.document.dirty


def test_unnamed_types_are_not_claimed_unmatched():
    """Review I2: without names, Team_00 and Team_01 markers have different
    CRC keys; a mirrored pair is uncertain, never a finding. Nothing at all
    near an unnamed object's image stays a finding; a named object with an
    unnamed one at its image is uncertain."""
    rows = [(13, 0x1111, 100.0, 400.0), (14, 0x2222, 540.0, 400.0)]       # unnamed, mirrored
    unmatched, uncertain = symmetry_check.compare_objects(rows, "X", 33, 33, 20.0)
    assert unmatched == () and set(uncertain) == {13, 14}
    alone = [(13, 0x1111, 100.0, 400.0)]
    assert symmetry_check.compare_objects(alone, "X", 33, 33, 20.0) == (((13, 1),), ())
    mixed = [(13, "TEAM_00_BASE_POSITION_MARKER", 100.0, 400.0), (14, 0x2222, 540.0, 400.0)]
    unmatched, uncertain = symmetry_check.compare_objects(mixed, "X", 33, 33, 20.0)
    assert unmatched == () and set(uncertain) == {13, 14}
    report = symmetry_check.compute(np.zeros((33, 33), np.int16), None, rows, "X")
    assert report.object_count == 0 and set(report.uncertain) == {13, 14}
    assert "2 objects of types with no name not compared" in report.summary
    assert not report.rgba[..., 3].any()              # nothing ringed


def test_c11_without_names_reports_uncertain_not_unmatched(tmp_path):
    """Review I2: C11 on the symmetric mirror map with no game names makes no
    object warning; one info line says what was not compared."""
    from tededit.templates import TemplateProvider
    doc = mirror_map(tmp_path)
    findings = lint.check_map(doc, TemplateProvider(doc), rules=("C11",), mirror="X")
    assert not [f for f in findings if f.severity == "warning" and f.objectids]
    info = [f for f in findings if f.severity == "info"]
    assert len(info) == 1 and "were not compared" in info[0].message and set(info[0].objectids) == {13, 14}


def test_c11_unreadable_objects_and_heights_say_why():
    """Adversarial 1 and 6: C11 is skipped with the true reason, never
    silently symmetric with no objects, nor "space" for a land map."""
    from types import SimpleNamespace
    from test_budget import bad_objects_map
    doc = bad_objects_map("land")
    findings = lint.check_map(doc, None, rules=("C11",), mirror="X", types=object())
    assert [f.message for f in findings] == [f"Skipped: the object list is unreadable ({doc.errors['objects']})"]
    flat = SimpleNamespace(kind="land", heights=None, objects=(), errors={})
    ctx = lint.Context(flat, None, types=object(), mirror="X")
    assert [f.message for f in lint.run_rule(ctx, "C11")] == ["Skipped: the heightfield is unreadable"]


def test_non_finite_positions_are_uncertain():
    """Adversarial 9: an object with a non-finite position is reported as
    not compared, never dropped silently."""
    rows = [(11, "PROP_A", float("nan"), 200.0), (12, "PROP_A", 540.0, 200.0)]
    unmatched, uncertain = symmetry_check.compare_objects(rows, "X", 33, 33, 20.0)
    assert 11 in uncertain and 11 not in [oid for oid, _k in unmatched]
