"""Synthetic legacy upgrades; no proprietary map bytes are fixtures."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_templates as T
from eaw_formats.ted_format import ChunkBody, MiniNode, SrcSpan
from ted_fixtures import chunk, mini
from test_ted_templates import BUILD, CLASS_NAME, normalized_record

DEFAULTS = [(0x33, b"\xff" * 4), (0x34, b"\x03"), (0x35, b"\0"),
            (0x36, b"\0" * 4), (0x37, b"\0" * 4), (0x3B, b"\0" * 4)]


def entry(name=b"NONE\0", modern=True):
    return chunk(0, mini(1, name) + mini(0, b"\0")
                 + (mini(2, b"\0") if modern else b""))


def modern_record():
    # Reuse the zeroed modern fixture from test_ted_templates, adding the
    # complete modern surface and ability sheet absent from that fixture.
    ted, record = T.parse_record(normalized_record())
    transform = T.record_minis(record)
    transform[:] = [m for m in transform if m.mini_id not in dict(DEFAULTS)]
    transform.extend(MiniNode(mid, value, SrcSpan(0, 0)) for mid, value in DEFAULTS)
    encoded = ted.to_bytes(use_cache=False)[24:]
    return with_extra(encoded, chunk(0x4BA, entry() * 77, container_bit=True), under_459=True)


def with_extra(record_bytes, extra, under_459=False):
    ted, record = T.parse_record(record_bytes)
    if under_459:
        host = next(n for n in record.body.children if n.type_id == 0x459)
    else:
        host = record
    # Parse the extra chunk in its intended path rather than manufacture
    # node bodies: c:4BA/c:476/c:4B7 must remain opaque to the kernel.
    if under_459:
        wrapper = chunk(0x44C, chunk(0x459, extra, container_bit=True), container_bit=True)
        _, parsed = T.parse_record(wrapper)
        nodes = parsed.body.children[0].body.children
    else:
        _, parsed = T.parse_record(chunk(0x44C, extra, container_bit=True))
        nodes = parsed.body.children
    host.body.children.extend(nodes)
    return ted.to_bytes(use_cache=False)[24:]


def downconvert(modern):
    ted, record = T.parse_record(modern)
    for node in record.body.children:
        if node.type_id == 0x454:
            for m in node.body.minis:
                if m.mini_id in (0, 1):
                    m.payload = b"\0" * 4
        elif node.type_id == 0x459:
            for child in node.body.children:
                if child.type_id == 0x4B0:
                    child.body.minis[:] = [m for m in child.body.minis
                                           if m.mini_id not in dict(DEFAULTS)]
                    for m in child.body.minis:
                        if m.mini_id == 6:
                            m.payload = b"\0" * 4
                elif child.type_id == 0x4BA:
                    child.body.payload = entry(modern=False) * 48
    return ted.to_bytes(use_cache=False)[24:]


def test_upgrade_matches_zeroed_modern_record():
    modern = modern_record()
    assert T.upgrade_legacy_record(downconvert(modern)) == modern


def test_modern_record_is_byte_identical_and_upgrade_is_idempotent():
    modern = modern_record()
    assert T.upgrade_legacy_record(modern) == modern
    upgraded = T.upgrade_legacy_record(downconvert(modern))
    assert T.upgrade_legacy_record(upgraded) == upgraded


def test_validation_gate_still_applies():
    legacy = downconvert(modern_record())
    with pytest.raises(T.TemplateIndexError):
        T.validate_template(*T.parse_record(legacy), CLASS_NAME, "land", BUILD, BUILD)
    upgraded = T.normalize_record(T.upgrade_legacy_record(legacy))
    T.validate_template(*T.parse_record(upgraded), CLASS_NAME, "land", BUILD, BUILD)


def test_pointer_values_and_existing_default_minis_are_preserved():
    ted, record = T.parse_record(modern_record())
    slots = next(n for n in record.body.children if n.type_id == 0x454)
    for m in slots.body.minis:
        m.payload = b"\x12\x34\x56\x78"
    transform = T.record_minis(record)
    next(m for m in transform if m.mini_id == 6).payload = b"\x87\x65\x43\x21"
    next(m for m in transform if m.mini_id == 0x34).payload = b"\x07"
    source = ted.to_bytes(use_cache=False)[24:]
    for m in slots.body.minis:
        m.payload += b"\0" * 4
    next(m for m in transform if m.mini_id == 6).payload += b"\0" * 4
    assert T.upgrade_legacy_record(source) == ted.to_bytes(use_cache=False)[24:]


RAW_EXAMPLES = [
    ("760400002f00008001000000270000000004000000000104000000000204000000000304ffffffff040100050400000000060400000000",
     "7604000037000080010000002f00000000080000000000000000010800000000000000000204000000000304ffffffff040100050400000000060400000000"),
    ("b704000020000080b8040000180000000004e7ee53020104000000000204000000000304fcf6060b",
     "b704000024000080b80400001c0000000004e7ee53020104000000000204000000000308fcf6060b00000000"),
]


@pytest.mark.parametrize("before,after", RAW_EXAMPLES)
def test_raw_pointer_widening(before, after):
    modern = modern_record()
    source = with_extra(modern, bytes.fromhex(before), under_459=True)
    expected = with_extra(modern, bytes.fromhex(after), under_459=True)
    assert T.upgrade_legacy_record(source) == expected
    assert T.upgrade_legacy_record(expected) == expected


def test_non_none_ability_keeps_slot():
    legacy = downconvert(modern_record())
    ted, record = T.parse_record(legacy)
    sheet = next(n for n in record.body.children if n.type_id == 0x459)
    sheet = next(n for n in sheet.body.children if n.type_id == 0x4BA)
    sheet.body.payload = entry(modern=False) * 17 + entry(b"TURBO\0", False) + entry(modern=False) * 30
    upgraded = T.upgrade_legacy_record(ted.to_bytes(use_cache=False)[24:])
    _, record = T.parse_record(upgraded)
    sheet = next(n for n in record.body.children if n.type_id == 0x459)
    sheet = next(n for n in sheet.body.children if n.type_id == 0x4BA)
    assert sheet.body.payload == entry() * 17 + entry(b"TURBO\0") + entry() * 59


@pytest.mark.parametrize("type_id,payload", [
    (0x476, b""),
    (0x4B7, b"\0" * 7),
    (0x476, struct.pack("<II", 1, 1)),
    (0x4B7, struct.pack("<II", 0x4B8, 0) * 2),
    (0x476, struct.pack("<II", 1, 1) + b"\0"),
    (0x476, struct.pack("<II", 1, 3) + b"\0\x04\0"),
    (0x476, struct.pack("<II", 1, 5) + mini(0, b"123")),
    (0x476, struct.pack("<II", 1, 2) + mini(1, b"")),
    (0x4B7, struct.pack("<II", 0x4B8, 3) + mini(3, b"x")),
    (0x4BA, b"\0"),
    (0x4BA, struct.pack("<II", 1, 0)),
    (0x4BA, struct.pack("<II", 0, 1)),
    (0x4BA, struct.pack("<II", 0, 1) + b"\0"),
    (0x4BA, struct.pack("<II", 0, 3) + b"\x01\x04\0"),
    (0x4BA, entry() * 78),
])
def test_malformed_raw_layouts_refuse(type_id, payload):
    source = with_extra(normalized_record(), chunk(type_id, payload, container_bit=True), under_459=True)
    with pytest.raises(T.TemplateIndexError) as error:
        T.upgrade_legacy_record(source)
    assert error.value.check == "legacy-upgrade"


@pytest.mark.parametrize("type_id,mini_id", [(0x454, 0), (0x454, 1), (0x4B0, 6)])
@pytest.mark.parametrize("size", [0, 3, 5, 9])
def test_malformed_decoded_pointer_lengths_refuse(type_id, mini_id, size):
    ted, record = T.parse_record(modern_record())
    def visit(node):
        if isinstance(node.body, ChunkBody):
            for child in node.body.children:
                visit(child)
        elif node.type_id == type_id:
            next(m for m in node.body.minis if m.mini_id == mini_id).payload = b"x" * size
    visit(record)
    with pytest.raises(T.TemplateIndexError) as error:
        T.upgrade_legacy_record(ted.to_bytes(use_cache=False)[24:])
    assert error.value.check == "legacy-upgrade"


@pytest.mark.parametrize("source", [b"", b"\0", chunk(0x123, b""), normalized_record() + b"\0"])
def test_malformed_record_refuses(source):
    with pytest.raises(T.TemplateIndexError) as error:
        T.upgrade_legacy_record(source)
    assert error.value.check == "legacy-upgrade"
