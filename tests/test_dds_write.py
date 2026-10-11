"""BC3 quality, block layout, DDS headers, and complete mip-chain storage."""

import struct

import numpy as np
import pytest

from tededit.dds import decode_dds
from tededit.dds_write import build_mips, encode_dxt5, write_dds


@pytest.mark.parametrize("colour", [(0, 0, 0, 0), (255, 255, 255, 255),
                                    (255, 0, 0, 127), (82, 130, 173, 42)])
def test_flat_rgb565_blocks_are_exact(colour):
    rgba = np.full((8, 12, 4), colour, dtype=np.uint8)
    encoded = encode_dxt5(rgba)
    assert len(encoded) == 6 * 16
    np.testing.assert_array_equal(decode_dds(write_dds(None, [rgba])), rgba)


def test_smooth_rgba_gradient_quality_and_block_order():
    y, x = np.mgrid[:64, :96]
    rgba = np.stack((x * 255 / 95, y * 255 / 63, (x + y) * 255 / 158,
                     (2 * x + y) * 255 / 253), axis=-1).round().astype(np.uint8)
    decoded = decode_dds(write_dds(None, [rgba]))
    error = np.abs(decoded.astype(float) - rgba)
    assert error.mean() < 3
    assert error[..., 3].mean() < 1
    # Non-square image and channel ramps also catch block transposition/bit order.
    assert decoded[0, -1, 0] > 245 and decoded[-1, 0, 1] > 245


def test_full_chain_header_payload_and_each_mip(tmp_path):
    rgba = np.full((512, 512, 4), [255, 0, 0, 77], np.uint8)
    levels = build_mips(rgba)
    assert len(levels) == 10
    assert [level.shape[:2] for level in levels] == [(2**i, 2**i) for i in range(9, -1, -1)]
    path = tmp_path / "preview.dds"
    data = write_dds(path, levels, "DXT5")
    assert path.read_bytes() == data
    assert data[:4] == b"DDS "
    header = list(struct.unpack_from("<31I", data, 4))
    assert header[:7] == [124, 0xA1007, 512, 512, 262144, 0, 10]
    assert header[18:21] == [32, 4, struct.unpack("<I", b"DXT5")[0]]
    assert header[21:26] == [0] * 5
    assert header[26] == 0x401008
    assert header[27:31] == [0] * 4
    offset = 128
    for level in levels:
        h, w = level.shape[:2]
        length = ((h + 3) // 4) * ((w + 3) // 4) * 16
        header[2:5] = [h, w, length]
        mip_dds = b"DDS " + struct.pack("<31I", *header) + data[offset:offset + length]
        np.testing.assert_array_equal(decode_dds(mip_dds), level)
        offset += length
    assert offset == len(data)


def test_box_mips_and_odd_rectangular_axes():
    rgba = np.arange(5 * 7 * 4, dtype=np.uint8).reshape(5, 7, 4)
    levels = build_mips(rgba)
    assert [level.shape for level in levels] == [(5, 7, 4), (2, 3, 4), (1, 1, 4)]
    np.testing.assert_array_equal(levels[1][0, 0], rgba[:2, :2].mean(axis=(0, 1)).round())
    np.testing.assert_array_equal(levels[1][-1, -1], rgba[2:, 4:].mean(axis=(0, 1)).round())
    assert decode_dds(write_dds(None, levels)).shape == rgba.shape
    strip = build_mips(np.full((1, 8, 4), 100, np.uint8))
    assert [level.shape[:2] for level in strip] == [(1, 8), (1, 4), (1, 2), (1, 1)]


@pytest.mark.parametrize("image", [np.zeros((4, 4, 4), float), np.zeros((4, 4, 3), np.uint8),
                                   np.zeros((0, 4, 4), np.uint8), np.zeros((5, 4, 4), np.uint8)])
def test_compressor_rejects_invalid_input(image):
    with pytest.raises(ValueError):
        encode_dxt5(image)


def test_writer_rejects_invalid_mips_and_format():
    with pytest.raises(ValueError, match="At least"):
        write_dds(None, [])
    with pytest.raises(ValueError, match="mip"):
        write_dds(None, [np.zeros((8, 8, 4), np.uint8), np.zeros((3, 3, 4), np.uint8)])
    with pytest.raises(ValueError, match="mip"):
        write_dds(None, [np.zeros((1, 1, 4), np.uint8)] * 2)
    with pytest.raises(ValueError, match="DXT5"):
        write_dds(None, [np.zeros((4, 4, 4), np.uint8)], "DXT1")
