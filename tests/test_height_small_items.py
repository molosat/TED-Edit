"""Pick from selection, Lower respects water and Round heights (X1)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import brushes
from tededit.controllers.terrain import NO_SELECTION, NO_WATER_TABLE, selection_ground
from tededit.sidecar import ProtectRegion, Sidecar
from tededit.terrain import sample_height
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, seated_map, make_editable_map,  # noqa: F401
                             object_offsets, selected_document, fx)
from test_mirror_strokes import hub_for, stroke
from test_ui_shaping import shape_window, shell  # noqa: F401

HS = 25 / 512


@pytest.fixture
def hilly_map(tmp_path):
    rng = np.random.default_rng(9)
    heights = (rng.integers(-60, 60, (33, 33)).cumsum(axis=0) * 3).astype(np.int16)
    return make_editable_map(tmp_path, heights, objects=(
        fx.modern_object_record(11, 123, (320, 320, 0), (0, 0, 0)),
        fx.modern_object_record(12, 123, (330, 320, 75), (0, 0, 0)),
        fx.modern_object_record(13, 123, (100, 500, 10), (0, 0, 0))))


def ground_under(doc, oid):
    obj = doc.object(oid)
    return float(sample_height(doc.heights.astype(np.float32) * doc.height_scale, *obj.position[:2]))


def statuses(controller):
    found = []
    controller.status.connect(lambda level, text: found.append((level, text)))
    return found


def test_flatten_from_selection_uses_the_selected_ground(hilly_map):
    doc = hilly_map
    hub = hub_for(doc)
    hub.objects.select([13])
    target = ground_under(doc, 13)
    assert selection_ground(doc, [13]) == pytest.approx(target)
    hub.height.set("flatten_source", "Pick from selection")
    before = doc.heights.copy()
    stroke(hub, "Flatten", [(26, 6), (27, 6)], radius=60.0, strength=1.0, falloff="constant")
    touched = before != doc.heights
    assert touched.any()
    assert (np.abs(doc.heights[touched] * HS - target) <= HS).all()


def test_plateau_pick_from_selection(hilly_map):
    doc = hilly_map
    hub = hub_for(doc)
    hub.objects.select([13])
    target = ground_under(doc, 13)
    hub.session_controller.set("tool", "Plateau")
    shape = hub.shape
    shape.set("plateau_target_mode", "Pick from selection")
    for corner in ((400.0, 100.0), (600.0, 100.0), (600.0, 300.0), (400.0, 300.0)):
        shape.add_point(*corner)
    assert shape.plateau_target() == pytest.approx(target)
    assert shape.apply()
    assert doc.heights[10, 25] * HS == pytest.approx(target, abs=HS)


def test_pick_from_selection_without_selection_refuses_with_status(hilly_map):
    doc = hilly_map
    hub = hub_for(doc)
    found = statuses(hub.height)
    hub.height.set("flatten_source", "Pick from selection")
    stroke(hub, "Flatten", [(26, 6), (27, 6)], radius=60.0, strength=1.0)
    assert doc.history.labels == () and any(NO_SELECTION in text for _l, text in found)
    shape_found = statuses(hub.shape)
    hub.session_controller.set("tool", "Plateau")
    hub.shape.set("plateau_target_mode", "Pick from selection")
    for corner in ((400.0, 100.0), (600.0, 100.0), (600.0, 300.0)):
        hub.shape.add_point(*corner)
    assert not hub.shape.apply()
    assert doc.history.labels == () and any("Select an object" in text for _l, text in shape_found)


def water_hub(doc, monkeypatch, table=30.0):
    hub = hub_for(doc)
    monkeypatch.setattr(type(hub.water), "record_value",
                        lambda self, name: table if name == "table_height" else None)
    return hub


def test_lower_stops_at_the_water_table_and_paints_water(flat_map, monkeypatch):
    doc = flat_map
    doc.heights[:] = round(60 / HS)
    doc.passability[:] = 1
    doc.save()
    hub = water_hub(doc, monkeypatch)
    hub.session_controller.set("tool", "Lower")
    assert hub.height.applicability("lower_water").enabled
    hub.height.set("lower_water", True)
    heights, codes = doc.heights.copy(), doc.passability.copy()
    stroke(hub, "Lower", [(16, 16), (17, 16)], radius=100.0, strength=500.0, falloff="constant")
    touched = heights != doc.heights
    assert touched.any()
    assert (doc.heights * HS >= 30.0 - HS).all()
    floor = brushes.water_floor(30.0 / HS)     # the one quantised threshold
    at_table = doc.heights <= floor
    assert at_table.any() and (doc.passability[at_table] == 0x20).all()
    assert (doc.passability[~at_table] == codes[~at_table]).all()
    assert doc.history.labels == ("Lower",)
    assert doc.undo()
    assert (doc.heights == heights).all() and (doc.passability == codes).all()


def test_raise_turned_lower_by_ctrl_stops_at_the_table(flat_map, monkeypatch):
    doc = flat_map
    doc.heights[:] = round(60 / HS)
    doc.passability[:] = 1
    hub = water_hub(doc, monkeypatch)
    hub.session_controller.set("tool", "Raise")
    hub.height.set("lower_water", True)
    for name, value in (("radius", 100.0), ("strength", 500.0), ("falloff", "constant")):
        hub.height.set(name, value)
    hub.strokes.begin(16, 16)
    hub.strokes.set_modifier(True)        # Ctrl: Raise becomes Lower
    hub.strokes.move(17, 16)
    hub.strokes.move(16, 16)
    hub.end_stroke()
    assert (doc.heights * HS >= 30.0 - HS).all()
    assert (doc.passability == 0x20).any()


@pytest.mark.parametrize("table", [30.0, 30.02, 29.99])
def test_the_floor_and_the_water_code_share_one_threshold(flat_map, monkeypatch, table):
    """At a table between two stored heights the terrain stops at one of
    them, and that height is marked Water."""
    doc = flat_map
    doc.heights[:] = round(60 / HS)
    doc.passability[:] = 1
    hub = water_hub(doc, monkeypatch, table=table)
    hub.height.set("lower_water", True)
    stroke(hub, "Lower", [(16, 16), (17, 16)], radius=100.0, strength=500.0, falloff="constant")
    touched = doc.heights != round(60 / HS)
    assert touched.any()
    assert (doc.heights[touched] * HS >= table).all()
    assert (doc.passability[touched] == 0x20).all()


def test_lower_water_off_is_unchanged(flat_map, monkeypatch):
    doc = flat_map
    doc.heights[:] = round(60 / HS)
    doc.passability[:] = 1
    hub = water_hub(doc, monkeypatch)
    codes = doc.passability.copy()
    stroke(hub, "Lower", [(16, 16), (17, 16)], radius=100.0, strength=500.0, falloff="constant")
    assert (doc.heights * HS < 29.0).any()
    assert (doc.passability == codes).all()


def test_lower_water_disabled_without_a_table(flat_map, monkeypatch):
    hub = water_hub(flat_map, monkeypatch, table=None)
    hub.session_controller.set("tool", "Lower")
    state = hub.height.applicability("lower_water")
    assert not state.enabled and state.reason == NO_WATER_TABLE


def test_round_heights_whole_map_counts_and_commits(hilly_map):
    doc = hilly_map
    hub = hub_for(doc)
    offsets = object_offsets(doc)
    hub.height.set("round_step", 25.0)
    hub.prompts.answers = ["Yes"]
    assert hub.height.round_heights()
    kind, title, text = hub.prompts.asked[-1]
    count = int(text.split()[1])
    assert count > 0 and "25-unit grid" in text
    world = doc.heights * HS
    assert (np.abs(world - np.round(world / 25.0) * 25.0) <= HS).all()
    assert doc.history.labels == ("Round heights",)
    assert object_offsets(doc) == pytest.approx(offsets, abs=1e-3)


def test_round_heights_declined_changes_nothing(hilly_map):
    doc = hilly_map
    hub = hub_for(doc)
    before = doc.heights.copy()
    hub.prompts.answers = ["No"]
    assert not hub.height.round_heights()
    assert (doc.heights == before).all() and doc.history.labels == ()


def test_round_heights_plateau_polygon_scope(hilly_map):
    doc = hilly_map
    hub = hub_for(doc)
    choices = {c.value: c for c in hub.height.choices("round_scope")}
    assert not choices["Plateau polygon"].enabled
    hub.session_controller.set("tool", "Plateau")
    for corner in ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)):
        hub.shape.add_point(*corner)
    assert {c.value: c for c in hub.height.choices("round_scope")}["Plateau polygon"].enabled
    hub.height.set("round_scope", "Plateau polygon")
    hub.height.set("round_step", 40.0)
    before = doc.heights.copy()
    hub.prompts.answers = ["Yes"]
    assert hub.height.round_heights()
    changed = before != doc.heights
    assert changed.any() and not changed[:, 16:].any() and not changed[16:, :].any()


def test_round_heights_respects_mask_and_protection(hilly_map):
    doc = hilly_map
    doc.set_sidecar(Sidecar((ProtectRegion("a", ((0.0, 0.0), (300.0, 0.0), (300.0, 640.0), (0.0, 640.0))),)),
                    label="Protect region")
    hub = hub_for(doc)
    world = doc.heights * HS
    hub.height.set("mask_height_min", float(np.median(world)))
    hub.height.set("round_step", 40.0)
    before = doc.heights.copy()
    hub.prompts.answers = ["Yes"]
    assert hub.height.round_heights()
    changed = before != doc.heights
    assert changed.any()
    assert not changed[doc.protected].any()
    assert not changed[world < np.median(world)].any()


def test_small_items_reachable_in_both_shells(shape_window, flat_map, app, shell):
    window = shape_window
    hub = window.controllers
    for tool, keys in (("Flatten", {"height.flatten_source", "height.round_step", "height.round_scope",
                                    "height.round"}),
                       ("Lower", {"height.lower_water"})):
        assert hub.session_controller.set("tool", tool)
        app.processEvents()
        assert keys <= window.shell.reachable(), (tool, keys - window.shell.reachable())
