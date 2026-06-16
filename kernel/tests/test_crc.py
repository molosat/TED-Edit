import zlib
from eaw_formats.crc import eaw_crc32

def test_empty_is_zero():
    assert eaw_crc32("") == 0  # zlib.crc32(b"") == 0

def test_case_insensitive_uppercases_path():
    assert eaw_crc32("data\\foo.xml") == eaw_crc32("DATA\\FOO.XML")

def test_matches_zlib_over_uppercased_ascii():
    p = "DATA\\ART\\MODELS\\EV_STARDESTROYER.ALO"
    assert eaw_crc32(p) == zlib.crc32(p.encode("ascii")) & 0xFFFFFFFF

def test_backslashes_not_normalized():
    assert eaw_crc32("a\\b") != eaw_crc32("a/b")

def test_in_u32_range():
    assert 0 <= eaw_crc32("DATA\\X.TXT") <= 0xFFFFFFFF
