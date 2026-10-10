import struct

import pytest

from tools.eaw_formats import ted_marker_hints as hints
from tools.eaw_formats.ted_format import ChunkBody, RawBody, parse
from tools.tests import ted_fixtures as fx


PAYLOAD = bytes.fromhex("000000000a000000010850313648494e5400")
EMPTY = bytes.fromhex("0000000003000000010100")
RECORD_PATH = (('c', 1), ('c', 0x102), ('c', 1), ('c', 0x44C))


def _record(objectid, payload=None, *, flag=True, coupled=False):
    record = fx.object_record(objectid, 0xAA, (1, 2, 3), (0, 0, 0))
    body = record[8:]
    if coupled:
        # Model the editor's concomitants without changing shared fixtures.
        end454 = 8 + struct.unpack_from("<I", body, 4)[0]
        inner = body[end454 + 8:]
        c4b0 = fx.chunk(0x4B0, inner[8:] + fx.mini(9, struct.pack("<I", 1)))
        body = body[:end454] + fx.chunk(
            0x459, c4b0 + fx.chunk(0x4B7, b"opaque concomitant"),
            container_bit=True)
    extra = (b"" if payload is None else
             fx.chunk(0x482, payload, container_bit=flag))
    return fx.chunk(0x44C, body + extra, container_bit=True)


def _map(payload=PAYLOAD, *, flag=True, coupled=False):
    return fx.object_map(
        fx.chunk(0x777, b"unrelated sibling"),
        _record(1001), _record(1002, payload, flag=flag, coupled=coupled),
        _record(1003, EMPTY))


def _source_bytes(data, node):
    span = node.src_span
    return data[span.offset:span.offset + span.length]


def test_read_example_empty_and_absent():
    ted = parse(_map())
    assert hints.marker_hint(ted, 1001) is None
    assert hints.marker_hint(ted, 1002) == "P16HINT"
    assert hints.marker_hint(ted, 1003) == ""


@pytest.mark.parametrize("coupled", [False, True])
def test_rewrite_changes_only_hint_and_ancestor_sizes_and_restores(coupled):
    original = _map(coupled=coupled)
    ted = parse(original)
    record = ted.find_all(RECORD_PATH)[1]
    assert isinstance(record.body, ChunkBody)
    node = record.body.children[-1]
    assert isinstance(node.body, RawBody)
    new_payload = fx.chunk(0, fx.mini(1, b"objective\0"))
    hints.set_marker_hint(ted, 1002, "objective")
    edited = ted.to_bytes()
    # Independently rebuilt bytes constrain every subtree and ancestor word.
    assert edited == _map(new_payload, coupled=coupled)
    assert node.raw_size_word == 0x80000000 | len(new_payload)
    assert hints.marker_hint(parse(edited), 1002) == "objective"
    assert ted.to_bytes(use_cache=True) == edited
    hints.set_marker_hint(ted, 1002, "P16HINT")
    assert ted.to_bytes() == original


@pytest.mark.parametrize("coupled", [False, True])
def test_append_exact_chunk_last_and_preserve_459(coupled):
    original = _map(None, coupled=coupled)
    ted = parse(original)
    record = ted.find_all(RECORD_PATH)[1]
    old_ids = [node.type_id for node in record.body.children]
    old459 = _source_bytes(original, record.body.children[1])
    hints.set_marker_hint(ted, 1002, "P16HINT")
    assert [node.type_id for node in record.body.children] == old_ids + [0x482]
    edited = ted.to_bytes()
    assert edited == _map(PAYLOAD, coupled=coupled)
    assert len(edited) - len(original) == 26
    reparsed = parse(edited)
    new_record = reparsed.find_all(RECORD_PATH)[1]
    assert _source_bytes(edited, new_record.body.children[1]) == old459
    assert _source_bytes(edited, new_record.body.children[-1]) == (
        fx.chunk(0x482, PAYLOAD, container_bit=True))
    assert hints.marker_hint(reparsed, 1002) == "P16HINT"


@pytest.mark.parametrize("payload", [None, PAYLOAD])
def test_empty_write_keeps_chunk(payload):
    ted = parse(_map(payload))
    hints.set_marker_hint(ted, 1002, "")
    assert ted.to_bytes() == _map(EMPTY)
    assert hints.marker_hint(parse(ted.to_bytes()), 1002) == ""


def test_latin1_and_maximum_length():
    ted = parse(_map())
    text = "\xff" * 254
    hints.set_marker_hint(ted, 1002, text)
    assert hints.marker_hint(parse(ted.to_bytes()), 1002) == text


@pytest.mark.parametrize("text", ["x" * 255, "a\0b", "\u2603", None, b"hint", 1])
def test_invalid_text_does_not_mutate(text):
    original = _map()
    ted = parse(original)
    with pytest.raises(ValueError):
        hints.set_marker_hint(ted, 1002, text)
    assert ted.to_bytes() == original


@pytest.mark.parametrize("payload", [
    b"", PAYLOAD[:7], PAYLOAD[:-1],
    struct.pack("<II", 1, 10) + PAYLOAD[8:],
    struct.pack("<II", 0, 0x8000000A) + PAYLOAD[8:],
    struct.pack("<II", 0, 9) + PAYLOAD[8:],
    PAYLOAD + fx.chunk(0, b""),
    fx.chunk(0, fx.mini(2, b"hint\0")),
    fx.chunk(0, fx.mini(1, b"")),
    fx.chunk(0, fx.mini(1, b"hint")),
    fx.chunk(0, fx.mini(1, b"a\0b\0")),
    fx.chunk(0, fx.mini(1, b"hint\0") * 2),
    fx.chunk(0, b"\x01\x07hint\0"),
])
def test_malformed_hint_does_not_mutate(payload):
    original = _map(payload)
    ted = parse(original)
    with pytest.raises(ValueError):
        hints.marker_hint(ted, 1002)
    with pytest.raises(ValueError):
        hints.set_marker_hint(ted, 1002, "guard")
    assert ted.to_bytes() == original


def test_missing_container_flag():
    original = _map(flag=False)
    ted = parse(original)
    with pytest.raises(ValueError):
        hints.marker_hint(ted, 1002)
    with pytest.raises(ValueError):
        hints.set_marker_hint(ted, 1002, "guard")
    assert ted.to_bytes() == original


@pytest.mark.parametrize("data", [
    _map(), fx.object_map(_record(1002, PAYLOAD), _record(1002, PAYLOAD)),
])
def test_unknown_or_ambiguous_objectid(data):
    ted = parse(data)
    objectid = 9999 if data == _map() else 1002
    with pytest.raises(ValueError):
        hints.marker_hint(ted, objectid)
    with pytest.raises(ValueError):
        hints.set_marker_hint(ted, objectid, "guard")
    assert ted.to_bytes() == data


@pytest.mark.parametrize("extra", [fx.chunk(0x482, EMPTY, container_bit=True)])
def test_duplicate_hint(extra):
    record = _record(1002, PAYLOAD)
    original = fx.object_map(fx.chunk(0x44C, record[8:] + extra, container_bit=True))
    ted = parse(original)
    with pytest.raises(ValueError):
        hints.marker_hint(ted, 1002)
    with pytest.raises(ValueError):
        hints.set_marker_hint(ted, 1002, "guard")
    assert ted.to_bytes() == original


PAD = bytes.fromhex(
    "01000000270000000004000000000104000000000204000000000304ffffffff"
    "040100050400000000060400000000")


def test_hint_before_build_pad_reads_and_writes():
    # 20 shipped records order the children 0x454, 0x459, 0x482, 0x476.
    record = _record(1002, PAYLOAD)
    data = fx.object_map(fx.chunk(
        0x44C, record[8:] + fx.chunk(0x476, PAD, container_bit=True),
        container_bit=True))
    ted = parse(data)
    assert hints.marker_hint(ted, 1002) == "P16HINT"
    hints.set_marker_hint(ted, 1002, "pointguard")
    assert hints.marker_hint(parse(ted.to_bytes()), 1002) == "pointguard"
    hints.set_marker_hint(ted, 1002, "P16HINT")
    assert ted.to_bytes() == data


def test_append_goes_before_build_pad():
    plain = _record(1002)
    pad = fx.chunk(0x476, PAD, container_bit=True)
    ted = parse(fx.object_map(fx.chunk(0x44C, plain[8:] + pad, container_bit=True)))
    hints.set_marker_hint(ted, 1002, "P16HINT")
    want = fx.object_map(fx.chunk(
        0x44C, plain[8:] + fx.chunk(0x482, PAYLOAD, container_bit=True) + pad,
        container_bit=True))
    assert ted.to_bytes() == want
