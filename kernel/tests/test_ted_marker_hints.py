import struct
from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from tools.eaw_formats import ted_marker_hints as hints
from tools.eaw_formats.ted_format import ChunkBody, RawBody, parse
from tools.tests import ted_fixtures as fx


PAYLOAD = bytes.fromhex("000000000a000000010850313648494e5400")
BEHAVIOUR = bytes.fromhex(
    "b80400001c0000000004e7ee53020104000000000204000000000308"
    "0000000000000000")
EMPTY = bytes.fromhex("0000000003000000010100")
RECORD_PATH = (('c', 1), ('c', 0x102), ('c', 1), ('c', 0x44C))


def _record(objectid, payload=None, *, flag=True, coupled=False):
    record = fx.object_record(objectid, 0xAA, (1, 2, 3), (0, 0, 0))
    body = record[8:]
    # Supply the observed saved-behaviour count without changing shared fixtures.
    end454 = 8 + struct.unpack_from("<I", body, 4)[0]
    inner = body[end454 + 8:]
    c4b0 = fx.chunk(0x4B0, inner[8:] + fx.mini(9, struct.pack("<I", int(coupled))))
    behaviour = (fx.chunk(0x4B7, BEHAVIOUR, container_bit=True) if coupled else b"")
    body = body[:end454] + fx.chunk(0x459, c4b0 + behaviour, container_bit=True)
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


def test_append_exact_chunk_last_and_attach_behaviour():
    original = _map(None)
    ted = parse(original)
    record = ted.find_all(RECORD_PATH)[1]
    carrier = record.body.children[1]
    # The new behaviour must follow optional opaque siblings too.
    from tools.eaw_formats.ted_format import ChunkNode, SrcSpan
    carrier.body.children.extend([
        ChunkNode(0x4B9, 1, RawBody(b"a"), SrcSpan(0, 0)),
        ChunkNode(0x4BA, 1, RawBody(b"b"), SrcSpan(0, 0)),
    ])
    original = ted.to_bytes()
    hints.set_marker_hint(ted, 1002, "P16HINT")
    assert [n.type_id for n in record.body.children] == [0x454, 0x459, 0x482]
    assert [n.type_id for n in carrier.body.children] == [0x4B0, 0x4B9, 0x4BA, 0x4B7]
    behaviour = carrier.body.children[-1]
    assert behaviour.raw_size_word == 0x80000024
    assert behaviour.body.payload == BEHAVIOUR
    count = [m for m in carrier.body.children[0].body.minis if m.mini_id == 9]
    assert [m.payload for m in count] == [struct.pack("<I", 1)]
    edited = ted.to_bytes()
    assert len(edited) - len(original) == 70
    assert ted._source is None
    assert hints.marker_hint(parse(edited), 1002) == "P16HINT"
    old459 = _source_bytes(edited, parse(edited).find_all(RECORD_PATH)[1].body.children[1])
    hints.set_marker_hint(ted, 1002, "objective")
    rewritten = ted.to_bytes()
    new459 = parse(rewritten).find_all(RECORD_PATH)[1].body.children[1]
    assert _source_bytes(rewritten, new459) == old459
    assert hints.marker_hint(parse(rewritten), 1002) == "objective"


@pytest.mark.parametrize("payload", [None, PAYLOAD])
def test_empty_write_keeps_chunk(payload):
    ted = parse(_map(payload))
    hints.set_marker_hint(ted, 1002, "")
    assert ted.to_bytes() == _map(EMPTY, coupled=payload is None)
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
    attached = _record(1002, coupled=True)
    want = fx.object_map(fx.chunk(
        0x44C, attached[8:] + fx.chunk(0x482, PAYLOAD, container_bit=True) + pad,
        container_bit=True))
    assert ted.to_bytes() == want


@pytest.mark.parametrize("shape", [
    "absent_count", "nonzero_count", "short_count", "duplicate_count",
    "existing_behaviour", "duplicate_459", "missing_459", "raw_459",
    "duplicate_4b0", "missing_4b0", "raw_4b0",
])
def test_first_hint_refusals_are_atomic(shape):
    ted = parse(_map(None, coupled=shape == "existing_behaviour"))
    record = ted.find_all(RECORD_PATH)[1]
    carrier = record.body.children[1]
    base = carrier.body.children[0]
    count = next(m for m in base.body.minis if m.mini_id == 9)
    if shape == "absent_count":
        base.body.minis.remove(count)
    elif shape == "nonzero_count":
        count.payload = struct.pack("<I", 2)
    elif shape == "short_count":
        count.payload = b"\0"
    elif shape == "duplicate_count":
        base.body.minis.append(deepcopy(count))
    elif shape == "duplicate_459":
        record.body.children.append(deepcopy(carrier))
    elif shape == "missing_459":
        record.body.children.remove(carrier)
    elif shape == "raw_459":
        carrier.body = RawBody(b"bad")
    elif shape == "duplicate_4b0":
        carrier.body.children.append(deepcopy(base))
    elif shape == "missing_4b0":
        carrier.body.children.remove(base)
    elif shape == "raw_4b0":
        base.body = RawBody(b"bad")
    before = deepcopy(ted)
    source = ted._source
    with pytest.raises(ValueError):
        hints.set_marker_hint(ted, 1002, "P16HINT")
    assert ted == before
    assert ted._source is source
    assert ted.to_bytes() == before.to_bytes()


def test_hint_behaviour_absent_and_shipped_shape():
    assert hints.hint_behaviour(parse(_map()), 1002) is None
    ted = parse(_map(coupled=True))
    node = ted.find_all(RECORD_PATH)[1].body.children[1].body.children[-1]
    pointer = 0x123456789ABCDEF0
    node.body.payload = BEHAVIOUR[:-8] + struct.pack("<Q", pointer)
    decoded = hints.hint_behaviour(ted, 1002)
    assert decoded.entries == (hints.BehaviourEntry(0x0253EEE7, 0, 0, pointer),)
    with pytest.raises(FrozenInstanceError):
        decoded.entries = ()
    with pytest.raises(FrozenInstanceError):
        decoded.entries[0].fixup_id = 0
    node.body.payload *= 2
    node.raw_size_word = 0x80000000 | len(node.body.payload)
    assert hints.hint_behaviour(ted, 1002).entries == decoded.entries * 2


def test_hint_behaviour_reads_32_bit_fixup_pointer():
    # 4,008 of 4,082 shipped entries carry a 4-byte mini 0x03 (32-bit-era saves).
    ted = parse(_map(coupled=True))
    node = ted.find_all(RECORD_PATH)[1].body.children[1].body.children[-1]
    entry = BEHAVIOUR[8:-10] + fx.mini(3, struct.pack("<I", 0x0B06F6FC))
    node.body.payload = fx.chunk(0x4B8, entry)
    node.raw_size_word = 0x80000000 | len(node.body.payload)
    assert hints.hint_behaviour(ted, 1002).entries == (
        hints.BehaviourEntry(0x0253EEE7, 0, 0, 0x0B06F6FC),)


@pytest.mark.parametrize("payload", [
    BEHAVIOUR[:-1], BEHAVIOUR[:7],
    fx.chunk(0x4B8, BEHAVIOUR[8:-10] + fx.mini(3, b"abc")),
    fx.chunk(0x4B9, BEHAVIOUR[8:]),
    fx.chunk(0x4B8, BEHAVIOUR[8:], container_bit=True),
    fx.chunk(0x4B8, BEHAVIOUR[8:-10]),
    fx.chunk(0x4B8, fx.mini(0, b"x") + BEHAVIOUR[14:]),
    fx.chunk(0x4B8, BEHAVIOUR[8:] + fx.mini(0, b"abcd")),
    fx.chunk(0x4B8, BEHAVIOUR[8:] + b"x"),
    fx.chunk(0x4B8, BEHAVIOUR[8:] + fx.mini(4, b"abcd")),
])
def test_hint_behaviour_rejects_malformed_payload(payload):
    ted = parse(_map(coupled=True))
    node = ted.find_all(RECORD_PATH)[1].body.children[1].body.children[-1]
    node.body.payload = payload
    node.raw_size_word = 0x80000000 | len(payload)
    before = deepcopy(ted)
    with pytest.raises(ValueError):
        hints.hint_behaviour(ted, 1002)
    assert ted == before
    assert ted._source == before._source
