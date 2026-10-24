"""A family edit leaves nothing for the cyclic collector (2026-10-23).

``ted_family_edit._preserved`` walked a record with a nested function that
called itself, so every call left a closure cycle (the function, its cell,
the op and the record it reached) that only a full collection frees: two
per track or hint edit. On a real map TED-Edit's collector then walks the
whole heap to find them (see ted_format._find_walk for the same fix in the
tree walks).
"""
import gc
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_edit as edit, ted_family_edit as families  # noqa: E402
from test_ted_edit_families import FLAGS, decal_expected, image, pass30_image, read  # noqa: E402
from test_ted_hint_zones_lazy import image as zone_image, standard_zones  # noqa: E402


@pytest.fixture
def enabled(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setattr(edit, flag, True)


def _cases():
    families_image, zones_image = image(), pass30_image()
    lazy_image = zone_image(standard_zones())
    return {
        "track-property": (families_image, [edit.SetTrackProperty(0, "opacity", 0.5)]),
        "track-texture": (families_image, [edit.SetTrackTexture(0, "ROAD.TGA")]),
        "move-point": (families_image, [edit.MovePoint(0, 0, (1.0, 2.0, 3.0))]),
        "point-width": (families_image, [edit.SetPointWidth(1, 1, 12)]),
        "track-width": (families_image, [edit.SetTrackWidth(0, 1, 54)]),
        "delete-track": (families_image, [edit.DeleteTrack(0)]),
        "hint-value": (families_image, [edit.SetHintValue(7, "Base", 4)]),
        "add-hint": (families_image, [edit.AddHint(7, "Gamma", 1.0)]),
        "zone-name": (families_image, [edit.SetZoneName(7, "Gamma")]),
        "decal": (families_image, [edit.SetDecal(0, decal_expected(families_image),
                                                 "angle", 0.5)]),
        "add-decal": (families_image, [edit.AddDecal((1.0, 2.0, 0.0))]),
        "erase-cells": (zones_image, [edit.EraseZoneCells(7, ((1, 2),))]),
        "paint-cells": (zones_image, [edit.PaintZoneCells(7, ((3, 3),))]),
        "connect": (zones_image, [edit.ConnectZones(7, 9, 4)]),
        "delete-zone": (zones_image, [edit.DeleteZone(8)]),
        "reset": (zones_image, [edit.ResetZoneConnections()]),
        "lazy-erase": (lazy_image, [edit.EraseZoneCells(101, ((8, 1),))]),
        "lazy-hint": (lazy_image, [edit.SetHintValue(102, "Base", 3.0)]),
    }


CASES = _cases()


@pytest.mark.parametrize("name", CASES)
def test_family_edit_leaves_no_garbage(name, enabled):
    raw, ops = CASES[name]
    edit.apply_edits(raw, ops, "land")  # warm caches and imports
    gc.collect()
    enabled_before = gc.isenabled()
    gc.disable()
    try:
        after, _ = edit.apply_edits(raw, ops, "land")
        assert after != raw
        unreachable = gc.collect()
    finally:
        if enabled_before:
            gc.enable()
    assert unreachable == 0


@pytest.mark.parametrize("op", [
    edit.SetTrackProperty(0, "opacity", 0.5), edit.MovePoint(0, 0, (1.0, 2.0, 3.0)),
    edit.AddPoint(0, 1, (5.0, 6.0, 0.0), 3.0), edit.SetHintValue(7, "Base", 4),
    edit.RemoveHint(7, "Base"), edit.SetZoneName(7, "Gamma"),
], ids=lambda op: type(op).__name__)
def test_preserved_freeze_is_acyclic(op):
    raw = image()
    name = families.family(op)
    collection = read(raw, name)
    record = (collection.tracks[op.track_index] if name == "tracks"
              else next(z for z in collection.zones if z.zone_id == op.zone_id))
    gc.collect()
    enabled_before = gc.isenabled()
    gc.disable()
    try:
        frozen = families._preserved(record, op)
        unreachable = gc.collect()
    finally:
        if enabled_before:
            gc.enable()
    assert frozen is not None
    assert unreachable == 0
