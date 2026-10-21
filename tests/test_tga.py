"""Uncompressed 32-bit TGA writing for cinematic capture (Phase 5 M2 verification criteria)."""
import struct

import numpy as np
import pytest

from tededit.tga import read_tga, write_tga


def test_tga_round_trip_and_layout(tmp_path):
    rgba = np.arange(3 * 2 * 4, dtype=np.uint8).reshape(2, 3, 4)   # 3 x 2, top-down RGBA
    path = tmp_path / "frame.tga"
    write_tga(path, rgba)
    data = path.read_bytes()
    assert len(data) == 18 + 3 * 2 * 4
    id_length, colour_map, kind = data[:3]
    x0, y0, width, height, depth, descriptor = struct.unpack_from("<HHHHBB", data, 8)
    assert (id_length, colour_map, kind) == (0, 0, 2)
    assert (x0, y0, width, height, depth) == (0, 0, 3, 2, 32)
    assert descriptor == 8                        # 8 alpha bits, bottom-left origin (as TGA stores it)
    first_stored = data[18:22]                    # bottom row first, BGRA
    assert tuple(first_stored) == (rgba[1, 0, 2], rgba[1, 0, 1], rgba[1, 0, 0], rgba[1, 0, 3])
    assert np.array_equal(read_tga(path), rgba)


def test_write_tga_rejects_bad_shapes(tmp_path):
    with pytest.raises(ValueError):
        write_tga(tmp_path / "bad.tga", np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        write_tga(tmp_path / "bad.tga", np.zeros((0, 4, 4), dtype=np.uint8))
    assert not (tmp_path / "bad.tga").exists()
