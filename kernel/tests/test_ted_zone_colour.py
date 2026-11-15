"""Verify RGBA zone writes against independent byte splices, without game assets."""
import math
import struct
from typing import Any

import pytest

from eaw_formats import ted_edit as edit, ted_hint_zones as zones
from eaw_formats.ted_format import parse
from test_ted_edit_families import image, read
from test_ted_hint_zones import EDITOR_ZONES_PASS29, chunk, mini, properties, zone


OLD_COLOUR = bytes(range(16))
COLOUR = (0.125, 0.5, 0.75, 1.0)
COLOUR_BYTES = struct.pack("<4f", *COLOUR)
ZONE_ID = 7


@pytest.mark.parametrize("width", [4, 8])
def test_colour_changes_only_one_mini_in_complete_map(width: int) -> None:
    body: bytes = properties(ZONE_ID, "Alpha", [("Base", 2.0)], id_width=width)
    record: bytes = zone(body + mini(0xF1, b"opaque\xff"), connections=((8, 1),),
                         cells=((3, 4, 1),))
    before: bytes = image(z=record + chunk(0xABC, b"opaque sibling"))
    assert before.count(OLD_COLOUR) == 1
    expected: bytes = before.replace(OLD_COLOUR, COLOUR_BYTES, 1)
    after, results = edit.apply_edits(before, [edit.SetZoneColour(ZONE_ID, COLOUR)], "land")
    assert after == expected
    assert results[0].field_name == "SetZoneColour"
    assert read(after, "zones").zones[0].colour == COLOUR
    assert parse(after).to_bytes(use_cache=False) == after
    again, repeated = edit.apply_edits(after, [edit.SetZoneColour(ZONE_ID, COLOUR)], "land")
    assert again == after and repeated[0].status == "applied(already-satisfied)"


def test_colour_codec_matches_recorded_editor_rgba_slot() -> None:
    before: bytes = EDITOR_ZONES_PASS29[0]
    collection: zones.HintZones = zones.parse(before)
    original: bytes = struct.pack("<4f", *collection.zones[0].colour)
    collection.zones[0].set_colour(COLOUR)
    assert collection.to_bytes() == before.replace(original, COLOUR_BYTES, 1)


@pytest.mark.parametrize("colour", [
    (), (1, 2, 3), (1, 2, 3, 4, 5), "rgba", None,
    (True, 0, 0, 1), ("1", 0, 0, 1), (math.nan, 0, 0, 1),
    (math.inf, 0, 0, 1), (-math.inf, 0, 0, 1), (1e100, 0, 0, 1),
])
def test_invalid_colour_is_atomic(colour: Any) -> None:
    before: bytes = zone(properties(ZONE_ID, "Alpha"))
    collection: zones.HintZones = zones.parse(before)
    with pytest.raises(ValueError, match="four finite RGBA"):
        collection.zones[0].set_colour(colour)
    assert collection.to_bytes() == before
    with pytest.raises(edit.ConstraintViolation):
        edit.apply_edits(image(z=before), [edit.SetZoneColour(ZONE_ID, colour)], "land")


@pytest.mark.parametrize("damage", ["missing", "short", "duplicate", "properties"])
def test_ambiguous_colour_shape_is_refused(damage: str) -> None:
    body: bytes = properties(ZONE_ID, "Alpha")
    colour_mini: bytes = mini(zones.COLOUR_MINI_ID, OLD_COLOUR)
    if damage == "missing":
        body = body.replace(colour_mini, b"")
    elif damage == "short":
        body = body.replace(colour_mini, mini(zones.COLOUR_MINI_ID, b"bad"))
    elif damage == "duplicate":
        body += colour_mini
    record: bytes = zone(body)
    if damage == "properties":
        record = chunk(0, record[8:] + chunk(0, body), container=True)
    before: bytes = image(z=record)
    with pytest.raises((edit.CodecMismatch, edit.DuplicateTarget)):
        edit.apply_edits(before, [edit.SetZoneColour(ZONE_ID, COLOUR)], "land")
    collection: zones.HintZones = zones.parse(record)
    with pytest.raises(ValueError):
        collection.zones[0].set_colour(COLOUR)
    assert collection.to_bytes() == record


def test_colour_composition_and_conflicts() -> None:
    before: bytes = image()
    op: edit.SetZoneColour = edit.SetZoneColour(ZONE_ID, COLOUR)
    after, _ = edit.apply_edits(before, [op, edit.SetZoneName(ZONE_ID, "Changed")], "land")
    actual: zones.Zone = read(after, "zones").zones[0]
    assert actual.colour == COLOUR and actual.name == "Changed"
    for other in (op, edit.DeleteZone(ZONE_ID), edit.ResetZoneConnections()):
        with pytest.raises(edit.ConflictingOps):
            edit.apply_edits(before, [op, other], "land")


def test_colour_evidence_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    assert edit.ZONE_COLOUR_WRITES_VERIFIED
    monkeypatch.setattr(edit, "ZONE_COLOUR_WRITES_VERIFIED", False)
    with pytest.raises(edit.ZONE_COLOUR_WRITES_VERIFIEDBlocked):
        edit.apply_edits(image(), [edit.SetZoneColour(ZONE_ID, COLOUR)], "land")


@pytest.mark.parametrize("kind", ["space", "Unknown"])
def test_colour_remains_land_only(kind: str) -> None:
    with pytest.raises(edit.FieldInapplicable):
        edit.apply_edits(image(), [edit.SetZoneColour(ZONE_ID, COLOUR)], kind)


def test_colour_preservation_gate_catches_codec_corruption(monkeypatch: pytest.MonkeyPatch) -> None:
    original = zones.Zone.set_colour

    def corrupt(self: zones.Zone, colour: tuple[float, float, float, float]) -> None:
        original(self, colour)
        self.set_name("corrupt")

    monkeypatch.setattr(zones.Zone, "set_colour", corrupt)
    with pytest.raises(edit.UnexpectedBytes, match="unowned"):
        edit.apply_edits(image(), [edit.SetZoneColour(ZONE_ID, COLOUR)], "land")


def test_colour_byte_goal_detects_negative_zero_corruption(monkeypatch: pytest.MonkeyPatch) -> None:
    original = zones.Zone.set_colour

    def corrupt(self: zones.Zone, colour: tuple[float, float, float, float]) -> None:
        original(self, colour)
        target: zones.Mini = next(m for m in self.minis if m.mini_id == zones.COLOUR_MINI_ID)
        target.payload = struct.pack("<4f", 0.0, *colour[1:])

    monkeypatch.setattr(zones.Zone, "set_colour", corrupt)
    with pytest.raises(edit.UnexpectedBytes, match="exact RGBA byte goal"):
        edit.apply_edits(image(), [edit.SetZoneColour(ZONE_ID, (-0.0, 0.5, 0.75, 1.0))], "land")
