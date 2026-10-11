"""Cinematic transactions against the real format codec, using synthetic bytes."""

from dataclasses import fields
import math
import struct

import pytest

from tededit import kernel
from tededit.cinematic import CinematicDocument, codec

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

k = codec()


def document():
    return CinematicDocument.from_bytes(k.new_tec(
        camera=[k.PositionKey(frame=0), k.PositionKey(frame=100)],
        target=[k.PositionKey()], fov=[k.ScalarKey(value=55)],
        roll=[k.ScalarKey()], shake=[k.ShakeKey()], fog=[k.PositionKey()]).to_bytes())


def test_no_edit_open_save_identity_and_backup(tmp_path):
    path = tmp_path / "camera.tec"
    raw = document().tec.to_bytes()
    path.write_bytes(raw)
    doc = CinematicDocument.open(path)
    assert not doc.dirty
    doc.save()
    assert path.read_bytes() == raw
    assert path.with_suffix(".tec.bak").read_bytes() == raw
    assert not doc.dirty and not doc.can_undo


EDIT_FIELDS = [(slot, field.name) for slot, cls in ((0, k.PositionKey), (1, k.PositionKey),
               (2, k.ScalarKey), (3, k.ScalarKey), (6, k.ShakeKey), (8, k.PositionKey))
               for field in fields(cls) if not field.name.startswith("_")]


@pytest.mark.parametrize("slot,field", EDIT_FIELDS)
def test_every_field_save_parse_undo_redo(tmp_path, slot, field):
    doc = document()
    raw = doc.tec.to_bytes()
    previous = getattr(doc.key(slot, 0), field)
    value = ((12.5, -13.25, 14.75) if isinstance(previous, tuple) else
             (25 if field == "frame" else 3 if field == "transition" else 7)
             if isinstance(previous, int) else 1.125)
    doc.set_key_field(slot, 0, field, value)
    assert doc.dirty and doc.can_undo
    changed = doc.tec.to_bytes()
    assert doc.undo() and doc.tec.to_bytes() == raw and not doc.dirty
    assert doc.redo() and doc.tec.to_bytes() == changed
    path = tmp_path / "edited.tec"
    doc.save(path)
    reopened = CinematicDocument.open(path)
    assert getattr(reopened.key(slot, 0), field) == value
    assert not doc.dirty
    doc.undo()
    assert doc.dirty
    doc.redo()
    assert not doc.dirty


def test_add_delete_move_sort_and_duplicate_refusal(tmp_path):
    doc = document()
    i = doc.add_key(0, 50)
    assert i == 1
    assert [key.frame for key in doc.slot(0).records] == [0, 50, 100]
    i = doc.move_key_frame(0, i, 150)
    assert i == 2 and [key.frame for key in doc.slot(0).records] == [0, 100, 150]
    before = doc.tec.to_bytes()
    for operation in (lambda: doc.add_key(0, 100), lambda: doc.move_key_frame(0, 2, 100)):
        with pytest.raises(ValueError, match="already exists"):
            operation()
        assert doc.tec.to_bytes() == before
    doc.delete_key(0, 1)
    doc.save(tmp_path / "keys.tec")
    assert [key.frame for key in CinematicDocument.open(doc.path).slot(0).records] == [0, 150]
    assert doc.undo() and len(doc.slot(0).records) == 3
    assert doc.redo() and len(doc.slot(0).records) == 2
    doc.undo()
    doc.set_key_field(0, 0, "position", (3., 4., 5.))
    assert not doc.can_redo


def test_raw_unknown_slots_and_original_float_bits_preserved(tmp_path):
    tec = k.new_tec(camera=[k.PositionKey(), k.RawRecord(900, b"\x00opaque\xff", True), k.PositionKey(frame=100)])
    tec.slots.append(k.Slot(777, True, [k.RawRecord(123, b"extra", False), k.PositionKey(frame=7)]))
    raw = tec.to_bytes()
    # Replace the first position x with a signaling NaN. Kernel keeps its original bits.
    needle = b"\x01\x0c" + b"\x00"*12
    raw = raw.replace(needle, b"\x01\x0c\x01\x00\x80\x7f" + b"\x00"*8, 1)
    doc = CinematicDocument.from_bytes(raw)
    assert doc.tec.to_bytes() == raw
    with pytest.raises(ValueError, match="preservation-only"):
        doc.set_key_field(0, 1, "frame", 4)
    with pytest.raises(ValueError, match="preservation-only"):
        doc.delete_key(0, 1)
    with pytest.raises(ValueError, match="preservation-only"):
        doc.set_key_field(777, 1, "position", (1, 2, 3))
    with pytest.raises(ValueError):
        doc.add_key(777, 8)
    unknown = k.TecFile([doc.slot(777)]).to_bytes()
    doc.move_key_frame(0, 2, -10)
    assert doc.slot(0).records[1] == k.RawRecord(900, b"\x00opaque\xff", True)
    doc.set_key_field(0, 2, "tension", .75)
    doc.save(tmp_path / "opaque.tec")
    assert k.TecFile([k.parse(doc.path.read_bytes()).slots[-1]]).to_bytes() == unknown
    assert b"\x01\x0c\x01\x00\x80\x7f" in doc.path.read_bytes()


@pytest.mark.parametrize("slot", [0, 1])
def test_link_unlink_object_frame_toggle_and_history(tmp_path, slot):
    doc = document()
    doc.set_key_field(slot, 0, "position", (12., 24., 8.))
    doc.link_key(slot, 0, 42, (10., 20., 3.), 90.)
    key = doc.key(slot, 0)
    assert key.index == 42 and key.vector3 == pytest.approx((4., -2., 5.))
    assert key.position == (12., 24., 8.)
    doc.save(tmp_path / "linked.tec")
    assert CinematicDocument.open(doc.path).key(slot, 0).vector3 == pytest.approx((4., -2., 5.))
    doc.unlink_key(slot, 0)
    assert doc.key(slot, 0).index == -1 and doc.key(slot, 0).vector3 == (0., 0., 0.)
    assert doc.key(slot, 0).position == key.position
    doc.undo()
    assert doc.key(slot, 0).index == 42
    doc.link_key(slot, 0, 99, (0., 0., 0.), 0.)
    assert doc.key(slot, 0).index == -1  # Native button toggle.
    doc.redo()
    assert doc.key(slot, 0).index == -1


@pytest.mark.parametrize("field,value", [("_float_bytes", {}), ("duration", 2**40),
    ("flag", 256), ("frame", 1.5), ("position", (1, 2)), ("position", (1, 2, math.inf)),
    ("tension", math.nan), ("transition", 9)])
def test_invalid_edits_are_atomic(field, value):
    doc = document()
    raw = doc.tec.to_bytes()
    with pytest.raises((ValueError, OverflowError, struct.error)):
        doc.set_key_field(0, 0, field, value)
    assert doc.tec.to_bytes() == raw and not doc.can_undo


def test_failed_atomic_install_preserves_file_and_dirty(tmp_path, monkeypatch):
    import tededit.cinematic as module
    path = tmp_path / "failure.tec"
    raw = document().tec.to_bytes()
    path.write_bytes(raw)
    doc = CinematicDocument.open(path)
    doc.set_key_field(0, 0, "position", (1, 2, 3))
    original = module.os.replace
    def fail(source, target):
        if target == path:
            raise OSError("synthetic install failure")
        return original(source, target)
    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError):
        doc.save()
    assert doc.dirty and path.read_bytes() == raw
    assert path.with_suffix(".tec.bak").read_bytes() == raw
    assert not list(tmp_path.glob("*.tmp"))
