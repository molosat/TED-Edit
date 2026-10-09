"""Replay framing, cinematic event bit layouts, and quantiser regression tests."""
import math
import struct
from pathlib import Path

import pytest

from eaw_formats.rec_format import (
    AnimationEvent, AttackEvent, EventsChunk, HeaderChunk, KillEvent,
    MoveToPositionEvent, MoveToRayEvent, POSITION_BITS, POSITION_STEP,
    ParseError, RawChunk, RecFile, SelectEvent, SetUnitAbilityModeEvent,
    UnknownEvent, ValuesChunk, cinematic_event, decode_event, dequantize_axis,
    encode_event, parse, quantize_axis,
)


def chunk(ident, body, container=False):
    return struct.pack("<II", ident, len(body) | (0x80000000 if container else 0)) + body


def mini(ident, raw):
    return bytes((ident, len(raw))) + raw


def packed(fields):
    """Independent byte-by-byte LSB-first oracle."""
    bits = [((value >> i) & 1) for value, width in fields for i in range(width)]
    return bytes(sum(bit << i for i, bit in enumerate(bits[start:start + 8]))
                 for start in range(0, len(bits), 8))


def test_quantiser_engine_formula():
    f32 = lambda value: struct.unpack("<f", struct.pack("<f", value))[0]
    steps = int(math.ceil(f32(f32(20000.0) / f32(0.1)) - 1.1920929e-07) + 1.0)
    total, bit, nbits = 0, 1, 0
    while total < steps:
        total += bit
        bit <<= 1
        nbits += 1
    expected_step = f32(20000.0 / (total - 1))
    assert POSITION_BITS == nbits == 18
    assert POSITION_STEP == expected_step
    assert quantize_axis(-10000.0) == 0
    assert quantize_axis(10000.0) == int(20000.0 / expected_step + 0.5) == 262142
    assert quantize_axis(-20000.0) == 0
    assert quantize_axis(20000.0) == 262142


@pytest.mark.parametrize("value", [-10000.0, -9999.9, -123.456, 0.0, 42.0, 9999.9, 10000.0])
def test_position_round_trip(value):
    assert abs(dequantize_axis(quantize_axis(value)) - value) <= POSITION_STEP
    event = MoveToPositionEvent(0, 0, (value, value, value))
    decoded = decode_event(encode_event(event))
    assert all(abs(axis - value) <= POSITION_STEP for axis in decoded.position)


@pytest.mark.parametrize("event", [
    SelectEvent(0, 0),
    SelectEvent(127, 2**26 - 1, [0, 2**32 - 1] + list(range(125))),
    MoveToPositionEvent(127, 2**26 - 1, (-10000.0, 10000.0, 0.0), 255, 1),
    MoveToRayEvent(127, 2**26 - 1, (-10000.0, 0.0, 1000.0), (10000.0, -1.0, 23.0), 255),
    AttackEvent(127, 2**26 - 1, 2**32 - 1, 2**32 - 1, 1, 1, 1, [0, 2**32 - 1]),
    AttackEvent(127, 2**26 - 1, object_ids=list(range(127))),
    AttackEvent(0, 0, a=0),
    AnimationEvent(127, 2**26 - 1),
    KillEvent(127, 2**26 - 1),
    SetUnitAbilityModeEvent(127, 2**26 - 1, list(range(127)), 127, 1, 1, 1,
                            2**32 - 1, (-10000.0, 10000.0, 0.0)),
    SetUnitAbilityModeEvent(0, 0, ability=0, enable=0, d=0, e=0, value=0),
    UnknownEvent(127, 2**26 - 1, type=63, tail=0x5a55, tail_bits=17),
])
def test_event_bit_exact_round_trip(event):
    raw = encode_event(event)
    decoded = decode_event(raw)
    assert type(decoded) is type(event)
    assert (decoded.type, decoded.player, decoded.frame) == (event.type, event.player, event.frame)
    assert encode_event(decoded) == raw


@pytest.mark.parametrize("kind", [5, 1, 14, 6, 26, 27, 43])
def test_event_layout_against_independent_bits(kind):
    header = [(kind, 6), (127, 7), (2**26 - 1, 26)]
    # Codes 0 and 262142 are the independently derived endpoint codes.
    axes = [(0, 18), (262142, 18), (0, 18)]
    position = (-10000.0, 10000.0, -10000.0)
    ids = [0x12345678, 0xffffffff]
    if kind == 5:
        event = SelectEvent(127, 2**26 - 1, ids)
        fields = [(2, 7)] + [(i, 32) for i in ids]
    elif kind == 1:
        event = MoveToPositionEvent(127, 2**26 - 1, position, 0xa5, 1)
        fields = axes + [(0xa5, 8), (1, 1)]
    elif kind == 14:
        event = MoveToRayEvent(127, 2**26 - 1, position, position, 0xa5)
        fields = axes * 2 + [(0xa5, 8)]
    elif kind == 6:
        event = AttackEvent(127, 2**26 - 1, 123, 456, 1, 0, 1, ids)
        fields = [(123, 32), (456, 32), (1, 1), (0, 1), (1, 1), (2, 32)]
        fields += [(i, 32) for i in ids]
    elif kind == 43:
        event = SetUnitAbilityModeEvent(127, 2**26 - 1, ids, 126, 1, 0, 1, 123, position)
        fields = [(2, 7), (126, 7), (1, 1), (0, 1), (1, 1), (123, 32)]
        fields += axes + [(i, 32) for i in ids]
    else:
        event = (AnimationEvent if kind == 26 else KillEvent)(127, 2**26 - 1)
        fields = []
    raw = packed(header + fields)
    assert encode_event(event) == raw
    assert encode_event(decode_event(raw)) == raw


def test_unknown_tail_preserves_all_bits_including_nonzero_high_bits():
    raw = packed([(63, 6), (127, 7), (42, 26), (0x1ffff, 17)])
    event = decode_event(raw)
    assert isinstance(event, UnknownEvent)
    assert event.tail == 0x1ffff and event.tail_bits == 17
    assert encode_event(event) == raw


def test_synthetic_replay_lossless():
    header = (mini(0x64, b"Data/Maps/test.ted\0") + mini(0x65, struct.pack("<I", 999))
              + mini(0x74, b"\x01"))
    current = [encode_event(SelectEvent(3, 99, [123])), encode_event(KillEvent(3, 99))]
    events = chunk(0x97, current[0]) + chunk(0x96, b"legacy\xff\0") + chunk(0x97, current[1])
    body = chunk(0x32, header) + chunk(0x33, events, True)
    body += chunk(0x1234, b"opaque container body", True)
    body += chunk(0x34, struct.pack("<III", 2, 123, 0xffffffff))
    body += chunk(0x35, struct.pack("<II", 1, 456))
    body += chunk(0x4321, b"opaque leaf")
    raw = chunk(0, body, True)
    replay = parse(raw)
    assert replay.map_path == "Data/Maps/test.ted"
    assert replay.frame_count == 999
    assert replay.header_minis == [(0x64, b"Data/Maps/test.ted\0"),
                                   (0x65, struct.pack("<I", 999)), (0x74, b"\x01")]
    assert replay.events == [(0x97, current[0]), (0x96, b"legacy\xff\0"), (0x97, current[1])]
    assert [c.values for c in replay.chunks if isinstance(c, ValuesChunk)] == [[123, 0xffffffff], [456]]
    assert replay.to_bytes() == raw


@pytest.mark.parametrize("container", [False, True])
@pytest.mark.parametrize("header", [b"", mini(0x64, b"old.ted\0"),
                                    mini(0x64, b"old.ted\0") + mini(0x65, struct.pack("<I", 10))])
def test_empty_events_and_old_header_prefixes(container, header):
    raw = chunk(0, chunk(0x32, header) + chunk(0x33, b"", container), True)
    replay = parse(raw)
    assert replay.events == []
    assert replay.chunks[1].container is container
    assert replay.to_bytes() == raw


def test_all_header_minis_preserved_in_order():
    minis = [(0x64, b"map\0"), (0x65, struct.pack("<I", 1)), (0x74, b"\0"),
             (0x75, bytes(4)), (0x76, bytes(range(36)))]
    for name in ("Player One", "Player Two"):
        minis += [(0x66, (name + "\0").encode("utf-16le"))]
        for ident, size in [(0x67, 4), (0x68, 8), (0x69, 8), (0x6a, 1), (0x6b, 1),
                            (0x6c, 4), (0x6d, 4), (0x77, 4), (0x6e, 1), (0x6f, 1),
                            (0x70, 4), (0x71, 1), (0x72, 4), (0x73, 4)]:
            minis.append((ident, bytes([ident]) * size))
    raw = chunk(0, chunk(0x32, b"".join(mini(i, v) for i, v in minis)), True)
    assert parse(raw).header_minis == minis
    assert parse(raw).to_bytes() == raw


def test_construct_edit_and_preserve_event_container_flag():
    replay = RecFile([HeaderChunk([(0x64, b"new.ted\0")]),
                      EventsChunk([(0x96, b"opaque")], event_containers=[True]),
                      ValuesChunk(0x34, [123]), RawChunk(999, b"extra")])
    parsed = parse(replay.to_bytes())
    assert parsed.chunks[1].event_containers == [True]
    parsed.chunks[2].values.append(456)
    assert parse(parsed.to_bytes()).chunks[2].values == [123, 456]


@pytest.mark.parametrize("kind, types", [("move_land", [5, 1, 5]), ("move_space", [5, 14, 5]),
                                       ("attack", [5, 6, 5]), ("animation", [5, 26, 5]),
                                       ("kill", [5, 27, 5]), ("deploy", [5, 43, 5]),
                                       ("undeploy", [5, 5])])
def test_cinematic_editor_sequences(kind, types):
    events = [decode_event(raw) for raw in cinematic_event(kind, 7, 123, [1, 2],
                                                          position=(10.0, 20.0, 30.0),
                                                          target=42, param=99)]
    assert [event.type for event in events] == types
    assert all((event.player, event.frame) == (7, 123) for event in events)
    assert events[0].object_ids == [1, 2] and events[-1].object_ids == []
    if kind == "attack":
        assert (events[1].target, events[1].param, events[1].a, events[1].b, events[1].c) == (42, 99, 1, 0, 0)
        assert events[1].object_ids == []
    elif kind == "deploy":
        event = events[1]
        assert (event.ability, event.enable, event.d, event.e, event.value) == (0, 1, 1, 1, 0x3fffff)
        assert event.object_ids == []
        assert all(abs(axis) <= POSITION_STEP for axis in event.position)
    elif kind in ("move_land", "move_space"):
        assert events[1].mode == 0
        if kind == "move_land":
            assert events[1].flag == 0
            position = events[1].position
        else:
            assert all(abs(a - b) <= POSITION_STEP for a, b in zip(events[1].first, (0, 0, 1000)))
            position = events[1].second
        assert all(abs(a - b) <= POSITION_STEP for a, b in zip(position, (10, 20, 30)))


@pytest.mark.parametrize("raw", [b"", bytes(7), chunk(0, b"", False),
                                chunk(0, bytes(7), True), chunk(0, chunk(0x32, b"\x64"), True),
                                chunk(0, chunk(0x32, b"\x64\x05x"), True),
                                chunk(0, chunk(0x34, struct.pack("<I", 2)), True),
                                struct.pack("<II", 0, 0x80000001)])
def test_bad_replay_framing(raw):
    with pytest.raises(ParseError):
        parse(raw)


@pytest.mark.parametrize("raw", [b"", bytes(4), packed([(5, 6), (0, 7), (0, 26), (127, 7)]),
                                packed([(6, 6), (0, 7), (0, 26), (0, 32), (0, 32),
                                        (0, 3), (0xffffffff, 32)]),
                                packed([(27, 6), (0, 7), (0, 26), (1, 1)])])
def test_bad_event_bitstreams(raw):
    with pytest.raises(ParseError):
        decode_event(raw)


@pytest.mark.parametrize("event", [SelectEvent(128, 0), KillEvent(0, 2**26),
                                   SelectEvent(0, 0, list(range(128))),
                                   SetUnitAbilityModeEvent(0, 0, ability=128),
                                   MoveToPositionEvent(0, 0, mode=256),
                                   MoveToPositionEvent(0, 0, flag=2),
                                   AttackEvent(0, 0, target=-1)])
def test_encode_rejects_out_of_range_fields(event):
    with pytest.raises(ValueError):
        encode_event(event)


def test_installed_recordings_round_trip():
    recordings = Path("C:/Program Files (x86)/Steam/steamapps/common/Star Wars Empire at War/GameData/Recordings")
    if not recordings.is_dir():
        pytest.skip("shipped EaW Recordings directory not available")
    for path in sorted(recordings.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".rec":
            raw = path.read_bytes()
            assert parse(raw).to_bytes() == raw, str(path)


# Bytes the terrain editor reproduced unchanged after Load Game Replay (147/1175) then
# Save Game Replay (147/1176): the design notes.
EDITOR_ROUND_TRIP = [
    "05c003000000", "01c00300003d4a6566bdf50f00", "05c003000000",
    "05400b000000", "1b400b0000", "05400b000000",
]


def test_cinematic_events_match_editor_round_trip_bytes():
    got = (cinematic_event("move_land", 0, 30, [], (2900.0, 3500.0, -25.0))
           + cinematic_event("kill", 0, 90, []))
    assert [g.hex() for g in got] == EDITOR_ROUND_TRIP
    for raw in EDITOR_ROUND_TRIP:
        assert encode_event(decode_event(bytes.fromhex(raw))).hex() == raw


# Pass 18 run 4: real objectids on a props-only map (Dianoga 28196 attacking 28195, player 3);
# the editor re-saved these triples byte-identically.
EDITOR_RUN4 = {
    "attack": ["c58007008000891b0000", "c68007008011370000000000800000000000", "c58007000000"],
    "animation": ["c5400b008000891b0000", "da400b0000", "c5400b000000"],
}


def test_cinematic_events_match_editor_run4_bytes():
    attack = cinematic_event("attack", 3, 60, [28196], target=28195)
    animation = cinematic_event("animation", 3, 90, [28196])
    assert [b.hex() for b in attack] == EDITOR_RUN4["attack"]
    assert [b.hex() for b in animation] == EDITOR_RUN4["animation"]
    assert decode_event(attack[1]).target == 28195
    assert decode_event(attack[0]).object_ids == [28196]
