"""Replay document checks against the codec."""

import zlib

import pytest

from tededit import kernel, replay
from tededit.replay import EVENT_TYPES, OpaqueEntry, ReplayDocument, codec, hard_point_crc

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

k = codec()


def decoded(doc):
    return [k.decode_event(raw) for ident, raw in k.parse(doc.to_bytes()).events if ident == 0x97]


def with_events(events, flags=None):
    rec = ReplayDocument.new("map.ted").rec
    rec.chunks[1] = k.EventsChunk(events, True, flags or [])
    return ReplayDocument.from_bytes(rec.to_bytes())


def group(event, ids=(11, 12)):
    return [(0x97, k.encode_event(e)) for e in
            (k.SelectEvent(event.player, event.frame, list(ids)), event,
             k.SelectEvent(event.player, event.frame))]


@pytest.mark.parametrize("mini", [*range(0x66, 0x74), 0x77])
def test_game_recording_header_detection_is_lossless(tmp_path, mini):
    rec = k.parse(ReplayDocument.new("map.ted").to_bytes())
    rec.header_minis.append((mini, b"\0"))
    raw = rec.to_bytes()
    doc = ReplayDocument.from_bytes(raw)
    assert doc.is_game_recording
    assert doc.to_bytes() == raw
    assert not doc.dirty and not doc.can_undo and not doc.can_redo
    with pytest.raises(AttributeError):
        doc.is_game_recording = False
    path = tmp_path / "game.rec"
    doc.save(path)
    reopened = ReplayDocument.open(path)
    assert reopened.is_game_recording
    assert path.read_bytes() == reopened.to_bytes() == raw
    assert not reopened.dirty and not reopened.can_undo and not reopened.can_redo


@pytest.mark.parametrize("kind", EVENT_TYPES)
def test_all_editor_entry_encodings(tmp_path, kind):
    doc = ReplayDocument.new("map.ted")
    index = doc.add_entry(kind, 37, 11, [28196, 0xffffffff])
    if kind == "Move":
        doc.set_entry_field(index, "position", (3500, 3550, 3))
    elif kind == "Attack":
        doc.set_entry_field(index, "target", 28195)
        doc.set_entry_field(index, "hard_point", 0xffffffff)
    path = tmp_path / "event.rec"
    doc.save(path)
    events = decoded(ReplayDocument.open(path))
    assert len(events) == (2 if kind == "UnDeploy" else 3)
    assert all((e.player, e.frame) == (11, 37) for e in events)
    assert isinstance(events[0], k.SelectEvent) and events[0].object_ids == [28196, 0xffffffff]
    assert isinstance(events[-1], k.SelectEvent) and events[-1].object_ids == []
    if kind == "UnDeploy":
        return
    expected = {"Move": k.MoveToPositionEvent, "Attack": k.AttackEvent,
                "Animation": k.AnimationEvent, "Kill": k.KillEvent,
                "Deploy": k.SetUnitAbilityModeEvent}[kind]
    event = events[1]
    assert isinstance(event, expected)
    if kind == "Move":
        assert event.position == pytest.approx((3500, 3550, 3), abs=.08)
        assert event.mode == event.flag == 0
    elif kind == "Attack":
        assert (event.target, event.param, event.a, event.b, event.c, event.object_ids) == (28195, 0xffffffff, 1, 0, 0, [])
    elif kind == "Deploy":
        assert (event.enable, event.d, event.e, event.value, event.ability, event.object_ids) == (1, 1, 1, 0x3fffff, 0, [])
        assert event.position == pytest.approx((0, 0, 0), abs=.08)


def test_space_move_and_type_change_defaults():
    doc = ReplayDocument.new("space.ted", is_space=True)
    index = doc.add_entry("Move", 0, 0, [])
    doc.set_entry_field(index, "position", (10, -20, 30))
    event = decoded(doc)[1]
    assert isinstance(event, k.MoveToRayEvent)
    assert event.first == pytest.approx((0, 0, 1000), abs=.08)
    assert event.second == pytest.approx((10, -20, 30), abs=.08)
    assert event.mode == 0
    doc.set_entry_field(index, "type", "Attack")
    doc.set_is_space(False)
    doc.set_entry_field(index, "type", "Move")
    assert isinstance(decoded(doc)[1], k.MoveToPositionEvent)


def test_stable_frame_sort_add_and_edit():
    doc = ReplayDocument.new("map.ted")
    doc.add_entry("Kill", 90, 0, [1])
    doc.add_entry("Animation", 30, 0, [2])
    doc.add_entry("Attack", 30, 0, [3])
    assert [(e.frame, e.type) for e in doc.entries] == [(30, "Animation"), (30, "Attack"), (90, "Kill")]
    assert doc.set_entry_field(2, "frame", 10) == 0
    assert [e.frame for e in doc.entries] == [10, 30, 30]
    doc.set_entry_field(0, "frame", 30)
    assert [e.type for e in doc.entries] == ["Kill", "Animation", "Attack"]
    assert [e.frame for e in decoded(doc)] == [30] * 9


def test_opaque_entries_remain_in_place_and_uneditable():
    unknown = k.UnknownEvent(0, 40, type=55, tail=17, tail_bits=9)
    raw = [(0x96, b"legacy"), (0xa0, b"unknown")]
    raw += [(0x97, k.encode_event(k.SelectEvent(0, 40, [3]))),
            (0x97, k.encode_event(unknown)), (0x97, k.encode_event(k.SelectEvent(0, 40)))]
    doc = with_events(group(k.KillEvent(0, 90)) + raw + group(k.AnimationEvent(0, 30)))
    original = doc.to_bytes()
    assert [type(e) for e in doc.entries[1:6]] == [OpaqueEntry] * 5
    opaque = [e.records() for e in doc.entries[1:6]]
    for operation in (lambda: doc.delete_entry(1), lambda: doc.set_entry_field(1, "frame", 0)):
        with pytest.raises(ValueError, match="preservation-only"):
            operation()
    assert doc.to_bytes() == original
    doc.set_entry_field(6, "frame", 100)
    assert [e.records() for e in doc.entries[1:6]] == opaque
    doc.add_entry("Move", 5, 0, [])
    assert [e.records() for e in doc.entries[1:6]] == opaque
    assert k.parse(doc.to_bytes()).events[3:8] == raw


def test_unmatched_and_mismatched_selects_are_opaque():
    events = [k.SelectEvent(0, 0, [1]), k.KillEvent(1, 0), k.SelectEvent(0, 0),
              k.SelectEvent(0, 5, [1]), k.KillEvent(0, 6), k.SelectEvent(0, 5)]
    doc = with_events([(0x97, k.encode_event(e)) for e in events] + [(0x97, b"truncated")])
    assert all(isinstance(e, OpaqueEntry) for e in doc.entries)
    flagged = with_events(group(k.KillEvent(0, 10)), [False, True, False])
    assert all(isinstance(e, OpaqueEntry) for e in flagged.entries)


def test_unexpected_bracket_does_not_consume_next_empty_select_group():
    unknown = k.UnknownEvent(0, 20, type=55, tail=0, tail_bits=1)
    raw = group(unknown, ids=()) + group(k.KillEvent(0, 20), ids=())
    doc = with_events(raw)
    assert len(doc.entries) == 4
    assert all(isinstance(entry, OpaqueEntry) for entry in doc.entries[:3])
    assert doc.entry(3).type == "Kill"
    assert k.parse(doc.to_bytes()).events == raw


@pytest.mark.parametrize("event", [k.MoveToPositionEvent(2, 20, (1, 2, 3), 17, 1),
    k.MoveToRayEvent(2, 20, (40, 50, 60), (1, 2, 3), 23),
    k.AttackEvent(2, 20, 11, 77, 0, 1, 1, [91]),
    k.SetUnitAbilityModeEvent(2, 20, [92], 6, 0, 0, 0, 123, (20, 30, 40))])
def test_hidden_decoded_fields_survive_edits(event):
    doc = with_events(group(event))
    before = decoded(doc)[1]
    raw = doc.to_bytes()
    doc.set_entry_field(0, "object_ids", [99])
    doc.set_entry_field(0, "frame", 31)
    doc.set_entry_field(0, "player", 7)
    after = decoded(doc)[1]
    before.player, before.frame = 7, 31
    assert after == before
    assert all((e.player, e.frame) == (7, 31) for e in decoded(doc))
    doc.undo(); doc.undo(); doc.undo()
    assert doc.to_bytes() == raw
    doc.set_entry_field(0, "type", "Kill")
    doc.set_entry_field(0, "type", "Move")
    assert decoded(doc)[1].mode == 0


def test_history_noop_redo_dirty_and_cap(tmp_path):
    doc = ReplayDocument.new("map.ted", max_entries=2)
    baseline = doc.to_bytes()
    index = doc.add_entry("Move", 20, 0, [1])
    assert doc.dirty and doc.can_undo
    doc.set_entry_field(index, "position", (1, 2, 3))
    changed = doc.to_bytes()
    doc.undo()
    doc.set_entry_field(index, "object_ids", [1])
    assert doc.can_redo
    assert doc.redo() and doc.to_bytes() == changed
    doc.save(tmp_path / "replay.rec")
    assert not doc.dirty
    doc.undo()
    assert doc.dirty
    doc.redo()
    assert not doc.dirty
    doc.delete_entry(0)
    assert doc.undo() and doc.to_bytes() == changed
    assert doc.redo() and not doc.entries
    doc.set_frame_count(601)
    doc.set_frame_count(602)
    doc.set_frame_count(603)
    assert len(doc._undo) == 2
    assert doc.undo() and doc.undo() and not doc.undo()
    assert doc.to_bytes() != baseline
    doc.set_map_path("other.ted")
    assert not doc.can_redo


def test_noop_frame_keeps_unsorted_source_and_redo():
    doc = with_events(group(k.KillEvent(0, 90)) + group(k.AnimationEvent(0, 30)))
    raw = doc.to_bytes()
    doc.set_frame_count(601)
    doc.undo()
    assert doc.set_entry_field(0, "frame", 90) == 0
    assert doc.to_bytes() == raw and doc.can_redo


@pytest.mark.parametrize("field,value", [("frame", -1), ("frame", 1 << 26), ("player", 12),
    ("player", True), ("object_ids", [-1]), ("object_ids", list(range(128))),
    ("position", (10001, 0, 0)), ("position", (float("nan"), 0, 0)),
    ("position", (1, 2)), ("type", "Invalid")])
def test_invalid_edits_roll_back_without_losing_redo(field, value):
    doc = ReplayDocument.new("map.ted")
    doc.add_entry("Move", 0, 0, [])
    doc.set_frame_count(601)
    doc.undo()
    raw = doc.to_bytes()
    with pytest.raises(ValueError):
        doc.set_entry_field(0, field, value)
    assert doc.to_bytes() == raw and doc.can_redo


def test_header_ranges_crc_and_root_preservation(tmp_path):
    doc = ReplayDocument.new("map.ted")
    for frames in (99, 3601, 12.5, True):
        with pytest.raises(ValueError):
            doc.set_frame_count(frames)
    for frames in (100, 3600):
        doc.set_frame_count(frames)
        assert doc.frame_count == frames
    for path in ("bad\0path", "x" * 255, "nonascii_é"):
        with pytest.raises(ValueError):
            doc.set_map_path(path)
    name = "HP_TurboLaser_01"
    assert hard_point_crc(name) == zlib.crc32(name.upper().encode("ascii"))
    assert hard_point_crc(name) == hard_point_crc(name.lower())
    doc.rec.chunks += [k.RawChunk(999, b"opaque root", True)]
    doc.rec.chunks[0].minis += [(0xee, b"unknown mini")]
    doc.rec.chunks[2].values = [7, 8, 9]
    doc = ReplayDocument.from_bytes(doc.to_bytes())
    original = doc.to_bytes()
    doc.add_entry("Attack", 1, 0, [])
    doc.set_entry_field(0, "hard_point", hard_point_crc(name))
    doc.save(tmp_path / "root.rec")
    reread = k.parse(doc.to_bytes())
    assert reread.chunks[-1] == k.RawChunk(999, b"opaque root", True)
    assert reread.chunks[0].minis[-1] == (0xee, b"unknown mini")
    assert reread.chunks[2].values == [7, 8, 9]
    doc.undo(); doc.undo()
    assert doc.to_bytes() == original


def test_failed_atomic_save_preserves_saved_baseline(tmp_path, monkeypatch):
    path = tmp_path / "replay.rec"
    doc = ReplayDocument.new("map.ted")
    doc.save(path)
    original = path.read_bytes()
    doc.add_entry("Kill", 10, 0, [])
    real_write = replay._atomic_write
    def fail_install(target, data):
        if target == path:
            raise OSError("failed install")
        real_write(target, data)
    monkeypatch.setattr(replay, "_atomic_write", fail_install)
    with pytest.raises(OSError, match="failed install"):
        doc.save()
    assert path.read_bytes() == path.with_suffix(".rec.bak").read_bytes() == original
    assert doc.dirty and doc._saved == original
