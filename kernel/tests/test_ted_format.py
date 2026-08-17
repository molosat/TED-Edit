"""Model, grammar, and find_all tests for tools/eaw_formats/ted_format.py."""
from eaw_formats.ted_format import (
    ChunkBody, ChunkNode, Degradation, MiniBody, MiniNode, RawBody,
    SrcSpan, TedFile, TedParseError, TedWriteError,
)


def test_model_construction_and_error_fields():
    mini = MiniNode(12, b"GRASS.TGA\x00", SrcSpan(24, 12))
    leaf = ChunkNode(0x00, 0x0000000C, MiniBody([mini]), SrcSpan(16, 20))
    root = ChunkNode(0x01, 0x80000014, ChunkBody([leaf]), SrcSpan(0, 28))
    ted = TedFile(roots=[root], tail=b"\xFF", degradations=[])
    assert ted.roots[0].body.children[0].body.minis[0].payload == b"GRASS.TGA\x00"
    assert ted.roots[0].raw_size_word & 0x80000000  # bit 31 carried, never derived

    deg = Degradation(path=(("c", 0x01),), offset=0)
    assert deg.offset == 0

    err = TedParseError("body overruns EOF", 8, (("c", 0x13),))
    assert err.offset == 8 and err.path == (("c", 0x13),)
    assert "8" in str(err)

    werr = TedWriteError("mini payload exceeds u8 length field", (("c", 0x00), ("m", 29)))
    assert werr.path[-1] == ("m", 29)
