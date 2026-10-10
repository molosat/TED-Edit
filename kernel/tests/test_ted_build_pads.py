import struct

import pytest

from tools.eaw_formats import ted_build_pads as pads
from tools.eaw_formats.ted_format import RawBody, parse
from tools.tests import ted_fixtures as fx


NAME = "UC_Rebel_Buildable_Anti_Vehicle_Turret"
CRC = 0xAF40FB28
PAYLOAD = bytes.fromhex(
    "0100000027000000000400000000010400000000020400000000"
    "0304ffffffff040100050400000000060400000000")


def _record(objectid, payload=None, *, flag=True):
    record = fx.object_record(objectid, 0xAA, (1, 2, 3), (0, 0, 0))
    # Extend the synthetic record locally, preserving the shared fixtures.
    extra = (b"" if payload is None else
             fx.chunk(0x476, payload, container_bit=flag))
    return fx.chunk(0x44C, record[8:] + extra, container_bit=True)


def _map(payload=PAYLOAD, *, flag=True):
    return fx.object_map(
        fx.chunk(0x777, b"unrelated sibling"),
        _record(1001), _record(1002, payload, flag=flag),
        _record(1003, PAYLOAD))


def test_type_crc():
    assert pads.type_crc(NAME) == CRC
    assert pads.type_crc(NAME.lower()) == CRC


def test_read_stored_crc_and_non_pad():
    payload = PAYLOAD[:22] + struct.pack("<I", CRC) + PAYLOAD[26:]
    ted = parse(_map(payload))
    assert pads.starting_object(ted, 1001) is None
    assert pads.starting_object(ted, 1002) == CRC
    assert pads.starting_object(ted, 1003) == 0


def test_name_write_changes_exactly_four_bytes_and_zero_restores():
    original = _map()
    ted = parse(original)
    node = ted.find_all((('c', 1), ('c', 0x102), ('c', 1),
                         ('c', 0x44C), ('c', 0x476)))[0]
    assert isinstance(node.body, RawBody)
    old_body = node.body
    old_size_word = node.raw_size_word
    offset = node.src_span.offset + 8 + 22
    pads.set_starting_object(ted, 1002, NAME)
    edited = ted.to_bytes()
    assert len(edited) == len(original)
    assert [i for i, (a, b) in enumerate(zip(original, edited)) if a != b] == list(
        range(offset, offset + 4))
    assert edited[offset:offset + 4] == struct.pack("<I", CRC)
    assert node.body is not old_body
    assert node.raw_size_word == old_size_word
    assert pads.starting_object(ted, 1002) == CRC
    assert pads.starting_object(parse(edited), 1002) == CRC
    assert pads.starting_object(ted, 1003) == 0
    pads.set_starting_object(ted, 1002, 0)
    assert ted.to_bytes() == original


@pytest.mark.parametrize("value", [1, 0xFFFFFFFF])
def test_integer_crc(value):
    ted = parse(_map())
    pads.set_starting_object(ted, 1002, value)
    assert pads.starting_object(parse(ted.to_bytes()), 1002) == value


@pytest.mark.parametrize("value", [-1, 0x100000000, 1.0, None])
def test_invalid_crc_does_not_mutate(value):
    original = _map()
    ted = parse(original)
    with pytest.raises(ValueError):
        pads.set_starting_object(ted, 1002, value)
    assert ted.to_bytes() == original


@pytest.mark.parametrize("payload", [
    b"", PAYLOAD[:7], PAYLOAD[:-1],
    struct.pack("<II", 2, 39) + PAYLOAD[8:],
    struct.pack("<II", 1, 0x80000027) + PAYLOAD[8:],
    PAYLOAD + fx.chunk(1, b""),
    fx.chunk(1, fx.mini(2, b"\0" * 3)),
    fx.chunk(1, fx.mini(2, b"\0" * 4) * 2),
    fx.chunk(1, PAYLOAD[8:20] + PAYLOAD[26:]),
    fx.chunk(1, PAYLOAD[8:] + fx.mini(2, b"\0" * 4)),
])
def test_malformed_payload_raises_without_mutation(payload):
    original = _map(payload)
    ted = parse(original)
    with pytest.raises(ValueError):
        pads.starting_object(ted, 1002)
    with pytest.raises(ValueError):
        pads.set_starting_object(ted, 1002, CRC)
    assert ted.to_bytes() == original


def test_missing_container_flag():
    ted = parse(_map(flag=False))
    with pytest.raises(ValueError):
        pads.set_starting_object(ted, 1002, CRC)


def test_unknown_objectid_and_non_pad_write():
    ted = parse(_map())
    with pytest.raises(ValueError):
        pads.starting_object(ted, 9999)
    with pytest.raises(ValueError):
        pads.set_starting_object(ted, 9999, CRC)
    with pytest.raises(ValueError):
        pads.set_starting_object(ted, 1001, CRC)


def test_ambiguous_objectid_and_duplicate_pad_chunks():
    ted = parse(fx.object_map(_record(1002, PAYLOAD), _record(1002, PAYLOAD)))
    with pytest.raises(ValueError):
        pads.set_starting_object(ted, 1002, CRC)
    record = _record(1002, PAYLOAD)
    duplicate = fx.chunk(0x44C, record[8:] + fx.chunk(
        0x476, PAYLOAD, container_bit=True), container_bit=True)
    ted = parse(fx.object_map(duplicate))
    with pytest.raises(ValueError):
        pads.set_starting_object(ted, 1002, CRC)


@pytest.mark.parametrize("cut", [0x18, 0x1B])
def test_older_prefix_shapes_read_and_write(cut):
    payload = struct.pack("<II", 1, cut) + PAYLOAD[8:8 + cut]
    ted = parse(fx.object_map(_record(7, payload)))
    before = ted.to_bytes()
    assert pads.starting_object(ted, 7) == 0
    pads.set_starting_object(ted, 7, NAME)
    assert pads.starting_object(ted, 7) == CRC
    after = ted.to_bytes()
    assert len(after) == len(before)
    assert sum(a != b for a, b in zip(before, after)) <= 4


def test_editor_saved_wide_minis_match_capture():
    # Retail editor save (pass 16): minis 0x00/0x01 are 8 bytes, inner size 0x2F.
    wide = bytes.fromhex(
        "010000002f000000000800000000000000000108000000000000000002040000000003"
        "04ffffffff040100050400000000060400000000")
    ted = parse(fx.object_map(_record(7, wide)))
    pads.set_starting_object(ted, 7, NAME)
    assert pads.starting_object(ted, 7) == CRC
    assert bytes.fromhex("020428fb40af0304") in ted.to_bytes()
