import struct

import pytest

from eaw_formats import mtd_format as MTD


def _record(name: str, x: int, y: int, w: int, h: int, alpha: int) -> bytes:
    return name.encode("ascii").ljust(64, b"\0") + struct.pack("<IIIIB", x, y, w, h, alpha)


def _file(records: list[bytes]) -> bytes:
    return struct.pack("<I", len(records)) + b"".join(records)


def test_parse_two_records_preserves_original_casing():
    raw = _file([
        _record("i_a.tga", 1, 2, 3, 4, 1),
        _record("I_B.TGA", 5, 6, 7, 8, 0),
    ])
    members = MTD.parse(raw)
    assert [m.name for m in members] == ["i_a.tga", "I_B.TGA"]
    assert (members[0].x, members[0].y, members[0].w, members[0].h, members[0].alpha) == (1, 2, 3, 4, 1)
    assert (members[1].x, members[1].y, members[1].w, members[1].h, members[1].alpha) == (5, 6, 7, 8, 0)


def test_parse_empty_directory():
    assert MTD.parse(_file([])) == []


def test_name_with_spaces_and_extension_round_trips():
    raw = _file([_record("ADVANCE BUILD BUTTON.TGA", 0, 0, 32, 32, 255)])
    members = MTD.parse(raw)
    assert members[0].name == "ADVANCE BUILD BUTTON.TGA"


def test_name_decodes_latin1_fallback_for_non_ascii_byte():
    # 0xE9 is not valid UTF-8 on its own, but latin-1 always decodes it; the
    # reader must recover a name rather than raising.
    raw_name = b"CAF\xe9.TGA".ljust(64, b"\0")
    body = raw_name + struct.pack("<IIIIB", 0, 0, 1, 1, 1)
    raw = struct.pack("<I", 1) + body
    members = MTD.parse(raw)
    assert members[0].name == "CAFé.TGA"


def test_size_mismatch_raises_mtderror():
    raw = _file([_record("I_A.TGA", 1, 2, 3, 4, 1)]) + b"\0"
    with pytest.raises(MTD.MtdError):
        MTD.parse(raw)


def test_too_short_for_header_raises_mtderror():
    with pytest.raises(MTD.MtdError):
        MTD.parse(b"\x00\x00")


def test_count_disagrees_with_body_raises_mtderror():
    # A header claiming 2 records but only 1 record's worth of body bytes:
    # a different (non-81-byte) .mtd dialect or truncated data, either way
    # refused rather than decoded into a misaligned garbage record.
    raw = struct.pack("<I", 2) + _record("I_A.TGA", 1, 2, 3, 4, 1)
    with pytest.raises(MTD.MtdError):
        MTD.parse(raw)
