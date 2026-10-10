"""TEC framing, editor defaults, lossless float edits, and shipped-file checks."""
import math
import struct
from pathlib import Path

import pytest

from eaw_formats import meg_format
from eaw_formats.tec_format import (
    ParseError, PositionKey, RawRecord, ScalarKey, ShakeKey, Slot, TecFile,
    new_tec, parse,
)


def chunk(ident, body=b"", container=False):
    return struct.pack("<II", ident, len(body) | (0x80000000 if container else 0)) + body


def minis(fields):
    return b"".join(bytes((ident, struct.calcsize("<" + fmt)))
                    + struct.pack("<" + fmt, *values)
                    for ident, fmt, values in fields)


@pytest.mark.parametrize("key,ident,fields,size", [
    (PositionKey(), 4, [
        (0, "i", (0,)), (1, "3f", (0, 0, 0)), (2, "3f", (0, 0, 0)),
        (10, "3f", (0, 0, 0)), (3, "i", (1,)), (4, "i", (-1,)),
        (5, "f", (0,)), (6, "f", (0.5,)), (7, "f", (0,)),
        (8, "f", (0,)), (11, "f", (0,)), (12, "f", (0,)),
        (22, "i", (300,)), (23, "B", (0,))], 105),
    (ScalarKey(), 5, [
        (0, "i", (0,)), (3, "i", (1,)), (9, "f", (0,)),
        (11, "f", (0,)), (12, "f", (0,))], 30),
    (ShakeKey(), 7, [
        (0, "i", (0,)), (13, "i", (150,)), (14, "f", (1,)),
        (18, "f", (1,)), (19, "f", (1,)), (12, "f", (0.25,)),
        (11, "f", (0.25,))], 42),
])
def test_editor_defaults_and_record_sizes(key, ident, fields, size):
    body = minis(fields)
    assert len(body) == size
    raw = TecFile([Slot(0, True, [key])]).to_bytes()
    assert raw == chunk(0, chunk(ident, body), True)
    assert struct.unpack_from("<I", raw, 12)[0] == size
    decoded = parse(raw)
    assert decoded.slots[0].records == [key]
    assert decoded.to_bytes() == raw


def test_observed_ease_out_and_shake_frequency_minis():
    scalar = TecFile([Slot(2, True, [ScalarKey(0, 1, 42.0, ease_out=0.25)])]).to_bytes()
    assert scalar == chunk(2, chunk(5, minis([
        (0x00, "i", (0,)), (0x03, "i", (1,)), (0x09, "f", (42.0,)),
        (0x0B, "f", (0.25,)), (0x0C, "f", (0.0,))])), True)
    shake = TecFile([Slot(6, True, [ShakeKey(frequency=2.0)])]).to_bytes()
    assert shake == chunk(6, chunk(7, minis([
        (0x00, "i", (0,)), (0x0D, "i", (150,)), (0x0E, "f", (2.0,)),
        (0x12, "f", (1.0,)), (0x13, "f", (1.0,)),
        (0x0C, "f", (0.25,)), (0x0B, "f", (0.25,))])), True)


def test_one_key_in_every_slot():
    original = new_tec(
        camera=[PositionKey(frame=149, position=(1.25, -2.5, 3.75), flag=255)],
        target=[PositionKey(frame=-1, vector2=(4, 5, 6), vector3=(7, 8, 9))],
        roll=[ScalarKey(value=-15)], fov=[ScalarKey(value=55)],
        shake=[ShakeKey(duration=60, frequency=100, ease_in=0.5)],
        fog=[PositionKey(vector3=(1000, 2000, 0))])
    raw = original.to_bytes()
    decoded = parse(raw)
    assert [s.slot_id for s in decoded.slots] == [0, 1, 3, 2, 6, 8]
    assert all(s.container_flag for s in decoded.slots)
    assert decoded == original
    assert decoded.to_bytes() == raw


def test_all_empty():
    raw = new_tec().to_bytes()
    assert raw == b"".join(chunk(i) for i in (0, 1, 3, 2, 6, 8))
    assert len(raw) == 48
    assert parse(raw).to_bytes() == raw


def test_slot_order_presence_and_flags():
    raw = chunk(8, container=True) + chunk(3) + chunk(0) + chunk(3)
    assert [s.slot_id for s in parse(raw).slots] == [8, 3, 0, 3]
    assert parse(raw).to_bytes() == raw
    assert parse(b"").to_bytes() == b""


@pytest.mark.parametrize("ident,body,flag", [
    (99, b"opaque", False), (99, b"opaque", True),
    (4, b"", False), (5, b"\x00\x04\x00", False),
    (7, b"\xff", False),
    (5, minis([(0, "i", (0,)), (3, "i", (1,)), (9, "f", (2,)),
               (12, "f", (0,)), (11, "f", (0,))]), False),
    (5, minis([(0, "i", (0,)), (3, "i", (1,)), (9, "f", (2,)),
               (11, "f", (0,)), (12, "f", (0,))]), True),
])
def test_raw_record_fallback(ident, body, flag):
    raw = chunk(0, chunk(ident, body, flag), True)
    decoded = parse(raw)
    assert decoded.slots[0].records == [RawRecord(ident, body, flag)]
    assert decoded.to_bytes() == raw


def test_extra_or_wrong_length_minis_are_raw():
    raw = new_tec(fov=[ScalarKey()]).to_bytes()
    body = parse(raw).slots[3].records[0]
    record = TecFile([Slot(2, True, [body])]).to_bytes()[16:]
    for malformed in (record + b"\xff\x00", record[:1] + b"\x03" + record[2:]):
        encoded = chunk(2, chunk(5, malformed), True)
        assert isinstance(parse(encoded).slots[0].records[0], RawRecord)
        assert parse(encoded).to_bytes() == encoded


@pytest.mark.parametrize("raw", [
    b"\x00", chunk(0)[:-1], chunk(0, b"x", True)[:-1],
    chunk(0, b"x", True), chunk(0, chunk(4, b"x")[:-1], True),
])
def test_truncated_file(raw):
    with pytest.raises(ParseError):
        parse(raw)


@pytest.mark.parametrize("bits", [0x7f800001, 0x7fc12345, 0xff800001,
                                  0x80000000, 0x00000001, 0x7f800000])
def test_float_bits_survive_round_trip_and_other_edits(bits):
    raw_float = struct.pack("<I", bits)
    body = minis([(0, "i", (0,)), (3, "i", (1,))])
    body += b"\x09\x04" + raw_float
    body += minis([(11, "f", (0,)), (12, "f", (0,))])
    raw = chunk(2, chunk(5, body), True)
    decoded = parse(raw)
    key = decoded.slots[0].records[0]
    assert isinstance(key, ScalarKey)
    assert decoded.to_bytes() == raw
    key.frame = 12
    edited = decoded.to_bytes()
    assert edited[30:34] == raw_float
    assert parse(edited).slots[0].records[0].frame == 12
    key.value = 42.5
    assert decoded.to_bytes()[30:34] == struct.pack("<f", 42.5)


def test_vector_nan_and_signed_zero_edits():
    raw = new_tec(camera=[PositionKey()]).to_bytes()
    # First vector begins after the slot/record headers, frame mini and mini header.
    start = 24
    vector = struct.pack("<III", 0x7f800001, 0x80000000, 0x3f800000)
    raw = raw[:start] + vector + raw[start + 12:]
    decoded = parse(raw)
    key = decoded.slots[0].records[0]
    assert math.isnan(key.position[0])
    assert decoded.to_bytes() == raw
    key.position = (key.position[0], 0.0, 2.0)
    expected = vector[:4] + struct.pack("<ff", 0.0, 2.0)
    assert decoded.to_bytes()[start:start + 12] == expected


def test_new_tec_copies_lists():
    camera = [PositionKey()]
    built = new_tec(camera=camera)
    camera.clear()
    assert len(built.slots[0].records) == 1
    built.slots[1].records.append(PositionKey())
    assert not new_tec().slots[1].records


def test_shipped_cinematics():
    path = Path("C:/Program Files (x86)/Steam/steamapps/common/"
                "Star Wars Empire at War/GameData/Data/cinematics.meg")
    if not path.exists():
        pytest.skip("base EaW cinematics.meg is not installed")
    archive = meg_format.parse(path.read_bytes())
    entries = [entry for entry in archive.entries if entry.name.lower().endswith(".tec")]
    assert entries, "cinematics.meg contains no TEC files"
    for entry in entries:
        raw = archive.read(entry)
        decoded = parse(raw)
        assert decoded.to_bytes() == raw, entry.name
        assert all(isinstance(record, (PositionKey, ScalarKey, ShakeKey))
                   for slot in decoded.slots for record in slot.records), entry.name


# TED-Edit pass 18-19 (2026-10-09): these files, built by hand, were loaded into the terrain
# editor with Load Cinematic Camera (147/1120) and re-saved with 147/1171; the editor's
# re-saves are byte-identical to these builds (SHA-256 below).
def _pass19_files():
    import hashlib
    from eaw_formats.tec_format import PositionKey as P, ScalarKey as S, ShakeKey as K
    base = new_tec(
        camera=[P(0, (100.0, 200.0, 300.0), (1.0, 2.0, 3.0), (0.0, 0.0, 0.0), 0, -1, 0.0, 0.25, 0.0, 0.0, 0.1, 0.2, 300, 0),
                P(150, (400.0, 500.0, 600.0), (4.0, 5.0, 6.0), (0.0, 0.0, 0.0), 1, -1, 0.0, 0.75, 0.0, 0.0, 0.3, 0.4, 300, 0),
                P(300, (700.0, 800.0, 900.0), transition=2, tension=1.0, ease_out=0.5, ease_in=0.5)],
        target=[P(0, (110.0, 210.0, 10.0)), P(300, (710.0, 810.0, 20.0), transition=0)],
        roll=[S(0, value=-15.0), S(200, 2, 20.0, ease_out=0.25)],
        fov=[S(0, value=42.0), S(100, 0, 55.0, ease_in=0.5)],
        shake=[K(50, 60, 100.0, 2.0, 3.0, ease_out=0.1, ease_in=0.2)],
        fog=[P(0, (1.0, 1.0, 1.0), vector3=(1234.0, 5678.0, 0.0), transition=2)]).to_bytes()
    odd = new_tec(
        camera=[P(10, (1.5, -2.5, 3.25), (7.0, 8.0, 9.0), (11.0, 12.0, 13.0), 2, 7, 1.5, 0.6, 2.5, 3.5, 0.05, 0.95, 123, 1),
                P(1799, (-9999.0, 9999.0, 0.5), (0.1, 0.2, 0.3), (0.4, 0.5, 0.6), 0, 0, -1.0, 2.0, -2.0, 100.0, 0.0, 1.0, 0, 255)],
        target=[P(10, (5.0, 6.0, 7.0), index=3, field_05=9.0, duration=1, flag=2)],
        roll=[S(10, 5, -90.0, 0.9, 0.8)],
        fov=[S(10, -1, 10.0)],
        shake=[K(10, 1, 0.001, -4.0, 1000.0, ease_out=1.0, ease_in=0.0)],
        fog=[P(10, (0.25, 0.5, 0.75), (1.0, 0.0, 0.0), (1.0, 100000.0, 7.0), 1, 9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 42, 3)]
    ).to_bytes()
    return hashlib.sha256(base).hexdigest(), len(base), hashlib.sha256(odd).hexdigest(), len(odd)


def test_new_tec_matches_editor_resaves():
    assert _pass19_files() == (
        "41bffdddfff60a0e524204b14c2ddf0adc4a54dfc8a552d263e45c58dd4d31e0", 928,
        "4b98c47ddcc425ffe84ad4fc33cc141ad351936eecbf779cd52242a1418945df", 626)


def test_records_added_to_empty_slot_get_container_flag():
    from eaw_formats.tec_format import ScalarKey
    tec = parse(new_tec().to_bytes())
    tec.slots[3].records.append(ScalarKey(0, value=42.0))
    assert tec.to_bytes() == new_tec(fov=[ScalarKey(0, value=42.0)]).to_bytes()
