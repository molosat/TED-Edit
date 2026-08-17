"""Writer, writer bounds, and oracles 1-2."""
import pytest

from eaw_formats.ted_format import (
    ChunkBody, Grammar, TedWriteError, parse, _parse,
)
from ted_fixtures import chunk, mini, terrain_body, wrapped_map


def test_roundtrip_worked_example():
    data = bytes.fromhex("13 00 00 00 01 00 00 80 AA FF".replace(" ", ""))
    assert parse(data).to_bytes() == data        # ten bytes in, ten bytes out (s5.3)


def test_roundtrip_degraded_bodies():
    for blob in (
        chunk(0x01, chunk(0x101, b"") + b"\xFF"),                    # trailing byte
        bytes.fromhex("01000000" "08000000" "00000000" "FFFFFF7F"),  # double overrun
        bytes.fromhex("01000000" "0A000000" "01010000" "01000000" "AAFF"),
    ):
        assert parse(blob).to_bytes() == blob


def test_mini_payload_256_raises():
    g = Grammar([((("c", 0x0B),), "minis")])
    ted = _parse(chunk(0x0B, mini(7, b"x" * 255)), g)
    assert ted.to_bytes() == chunk(0x0B, mini(7, b"x" * 255))   # 255 is fine
    ted.roots[0].body.minis[0].payload = b"x" * 256              # grow past u8
    with pytest.raises(TedWriteError) as exc:
        ted.to_bytes()
    assert exc.value.path == (("c", 0x0B), ("m", 7))


def test_use_cache_true_returns_source_verbatim():
    data = wrapped_map()
    assert parse(data).to_bytes(use_cache=True) == data


def test_roundtrip_decoded_body_with_bit31_set():
    data = chunk(0x01, chunk(0x101, terrain_body()), container_bit=True)
    ted = parse(data)
    assert isinstance(ted.roots[0].body, ChunkBody)   # it decoded
    assert ted.roots[0].raw_size_word & 0x80000000    # bit 31 present
    assert ted.to_bytes() == data                     # carried verbatim on re-encode
