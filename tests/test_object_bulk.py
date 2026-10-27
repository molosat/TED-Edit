"""Phase 8 M3 verification criteria: the lock hook and the document's bulk object writes
(move keeping the offset, z offsets, drop to terrain, relative fields)."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

from tededit import kernel, object_fields, object_ops
from tededit.object_fields import ground_height
from tededit.templates import TemplateChoice
from editing_helpers import (fx, make_editable_map, object_map, retype_provider,  # noqa: F401
                             seated_map)

HS = 25 / 512


def test_locked_ids_is_empty_and_unlocked_keeps_order(monkeypatch):
    doc = object_map()
    assert object_ops.locked_ids(doc) == frozenset()
    assert object_ops.unlocked(doc, (13, 11, 12)) == ((13, 11, 12), 0)
    monkeypatch.setattr(object_ops, "locked_ids", lambda document: frozenset({11}))
    assert object_ops.unlocked(doc, (13, 11, 12)) == ((13, 12), 1)
    assert object_ops.locked_note(0) == ""
    assert object_ops.locked_note(1) == "; 1 locked object skipped"
    assert object_ops.locked_note(3) == "; 3 locked objects skipped"


def test_move_keeping_offset_on_a_slope(tmp_path):
    heights = np.tile(np.arange(33, dtype=np.int16) * 40, (33, 1))
    doc = make_editable_map(tmp_path, heights, objects=(
        fx.modern_object_record(21, 123, (100, 200, 0), (0, 0, 0)),))
    ground = ground_height(doc, 100., 200.)
    assert doc.offset_objects_z({21: ground + 30 - doc.object(21).position[2]}, label="Raise by")
    before = len(doc.history.labels)
    assert doc.move_objects_keeping_offset({21: (200., 200.)}, label="Align objects")
    z = doc.object(21).position[2]
    assert ground_height(doc, 200., 200.) > ground + 5
    assert z == pytest.approx(ground_height(doc, 200., 200.) + 30, abs=1e-3)
    assert doc.history.labels[before:] == ("Align objects",)


def test_move_keeping_offset_clamps_to_the_land_edge(seated_map):
    doc = seated_map
    assert doc.move_objects_keeping_offset({11: (-500., 320.)}, label="Align objects")
    assert tuple(doc.object(11).position[:2]) == (0.0, 320.0)


def test_move_keeping_offset_without_change_makes_no_entry(seated_map):
    doc = seated_map
    assert not doc.move_objects_keeping_offset({11: (320., 320.)}, label="Align objects")
    assert doc.history.labels == () and not doc.dirty


def test_offset_objects_z_is_the_vertical_offset_write(seated_map):
    doc = seated_map
    assert doc.offset_objects_z({12: 10}, label="Raise by")
    assert doc.object(12).position[2] == pytest.approx(85)
    assert doc.history.labels == ("Raise by",)
    # A reseat keeps the offset: raise the ground under 12 by 20 world units.
    rows, cols = slice(14, 19), slice(14, 19)
    raise_units = int(round(20 / HS))
    heights = doc.heights[rows, cols].copy() + raise_units
    offsets = {o.objectid: o.position[2] - ground_height(doc, *o.position[:2]) for o in doc.objects}
    doc.apply_shape(rows, cols, heights, label="Plateau", offsets=offsets)
    assert doc.object(12).position[2] == pytest.approx(85 + raise_units * HS, abs=1e-3)


def test_drop_to_terrain(seated_map, monkeypatch):
    doc = seated_map
    calls = []
    stage = kernel.stage_object_operations

    def counted(before, operations):
        calls.append([op.objectid for op in operations])
        return stage(before, operations)

    monkeypatch.setattr(kernel, "stage_object_operations", counted)
    assert doc.drop_objects_to_terrain((11, 12, 13))
    assert calls == [[12, 13]]
    assert doc.object(12).position[2] == pytest.approx(0) and doc.object(13).position[2] == pytest.approx(0)
    assert doc.history.labels == ("Drop to terrain",)
    assert not doc.drop_objects_to_terrain((11, 12, 13))
    assert doc.history.labels == ("Drop to terrain",)
    space = object_map("space")
    with pytest.raises(kernel.WriteRefusal, match="Space maps have no terrain"):
        space.drop_objects_to_terrain((11,))


def test_offset_fields_add_to_each_and_skip_unknowns():
    doc = object_map()
    headings = {o.objectid: o.rotation[2] for o in doc.objects}
    assert doc.offset_object_fields((11, 12), "angle_z", 10, label="Offset Z Angle") == (2, ())
    assert doc.object(11).rotation[2] == pytest.approx(headings[11] + 10)
    assert doc.object(12).rotation[2] == pytest.approx(headings[12] + 10)
    doc.set_object_fields((12,), "health", 50)
    entries = len(doc.history.labels)
    assert doc.offset_object_fields((11, 12), "health", 30, label="Offset Initial Health") == (2, ())
    health = object_fields.field_for("health")
    assert object_fields.display_value(doc.object(11), health, doc) == pytest.approx(100)
    assert object_fields.display_value(doc.object(12), health, doc) == pytest.approx(80)
    assert doc.history.labels[entries:] == ("Offset Initial Health",)
    doc.offset_object_fields((11,), "enable_level", -5, label="Offset Enable Level")
    assert dict(doc.object(11).fields)["object.enable_level"] == 0
    # An object with no stored health is skipped and named.
    provider = retype_provider(doc)
    bare = doc.place_objects(provider, TemplateChoice("PROP_BARE", "index"), [(200., 200.)])[0]
    assert dict(doc.object(bare).fields).get("object.health") is None
    entries = len(doc.history.labels)
    assert doc.offset_object_fields((11, bare), "health", -10, label="Offset Initial Health") == (1, (bare,))
    assert doc.history.labels[entries:] == ("Offset Initial Health",)
    assert object_fields.display_value(doc.object(11), health, doc) == pytest.approx(90)
    entries = len(doc.history.labels)
    assert doc.offset_object_fields((11, 12), "health", 0, label="Offset Initial Health") == (0, ())
    assert len(doc.history.labels) == entries


def test_bulk_writes_stage_once(seated_map, monkeypatch):
    doc = seated_map
    calls = []
    stage = kernel.stage_object_operations

    def counted(before, operations):
        calls.append(len(operations))
        return stage(before, operations)

    monkeypatch.setattr(kernel, "stage_object_operations", counted)
    doc.move_objects_keeping_offset({11: (300., 300.), 12: (310., 300.), 13: (40., 40.)},
                                    label="Align objects")
    assert calls == [3]
    doc.offset_objects_z({11: 5, 12: 5, 13: 5}, label="Raise by")
    assert calls == [3, 3]
    doc.drop_objects_to_terrain((11, 12, 13))
    assert calls == [3, 3, 3]
