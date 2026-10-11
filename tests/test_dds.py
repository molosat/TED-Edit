"""Texture fixtures contain only generated headers and hand-computed blocks."""

import struct

import numpy as np
import pytest

from tededit.dds import DdsError, decode_dds, decode_tga


def dds(payload, w=4, h=4, fourcc=b"DXT1", bpp=0, masks=(0, 0, 0, 0),
        pitch=None, dx10=None, caps2=0, depth=0):
    header = [0] * 31
    header[:7] = [124, 0x1007 | (8 if pitch is not None else 0), h, w, pitch or 0, depth, 1]
    header[18:26] = [32, 4 if fourcc else 0x40 | bool(masks[3]),
                     int.from_bytes(fourcc, "little") if fourcc else 0, bpp, *masks]
    header[26:28] = [0x1000, caps2]
    extension = struct.pack("<5I", *dx10) if dx10 is not None else b""
    return b"DDS " + struct.pack("<31I", *header) + extension + payload


def selectors(values, bits):
    return sum(value << (i * bits) for i, value in enumerate(values))


def colour_block(c0=0xF800, c1=0x07E0, values=(0, 1, 2, 3) * 4):
    return struct.pack("<HHI", c0, c1, selectors(values, 2))


def assert_rgba(actual, expected):
    assert actual.dtype == np.uint8
    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, np.asarray(expected, dtype=np.uint8))


def test_dxt1_four_colours_and_top_mip_only():
    image = decode_dds(dds(colour_block() + b"ignored lower mip"))
    assert_rgba(image, [[(255, 0, 0, 255), (0, 255, 0, 255),
                        (170, 85, 0, 255), (85, 170, 0, 255)]] * 4)


@pytest.mark.parametrize("c0,c1", [(0, 0xFFFF), (0xFFFF, 0xFFFF)])
def test_dxt1_punch_through_including_equal_endpoints(c0, c1):
    c = 0 if c0 == 0 else 255
    mid = (c + 255) // 2
    assert_rgba(decode_dds(dds(colour_block(c0, c1))),
                [[(c, c, c, 255), (255, 255, 255, 255),
                  (mid, mid, mid, 255), (0, 0, 0, 0)]] * 4)


def test_rgb565_bit_expansion():
    image = decode_dds(dds(colour_block(0x8410, 0, (0,) * 16)))
    assert_rgba(image, [[(132, 130, 132, 255)] * 4] * 4)


def test_dxt3_explicit_alpha_and_forced_four_colour_mode():
    payload = selectors(range(16), 4).to_bytes(8, "little") + colour_block(0, 0xFFFF)
    image = decode_dds(dds(payload, fourcc=b"DXT3"))
    expected = np.tile([[0, 0, 0, 255], [255, 255, 255, 255],
                        [85, 85, 85, 255], [170, 170, 170, 255]], (4, 1))
    expected[:, 3] = np.arange(16) * 17
    assert_rgba(image, expected.reshape(4, 4, 4))


@pytest.mark.parametrize("a0,a1,expected", [
    (210, 0, [210, 0, 180, 150, 120, 90, 60, 30]),
    (0, 200, [0, 200, 40, 80, 120, 160, 0, 255]),
    (77, 77, [77, 77, 77, 77, 77, 77, 0, 255]),
    (255, 1, [255, 1, 218, 182, 146, 109, 73, 37]),
])
def test_dxt5_alpha_modes(a0, a1, expected):
    alpha = bytes([a0, a1]) + selectors(list(range(8)) * 2, 3).to_bytes(6, "little")
    image = decode_dds(dds(alpha + colour_block(0, 0xFFFF), fourcc=b"DXT5"))
    np.testing.assert_array_equal(image[..., 3].ravel(), expected * 2)
    # BC3 always uses the four-colour RGB mode, even with ascending endpoints.
    np.testing.assert_array_equal(image[0, :, :3], [[0] * 3, [255] * 3, [85] * 3, [170] * 3])


@pytest.mark.parametrize("kind", [b"DXT1", b"DXT3", b"DXT5"])
def test_multiple_blocks_row_order_and_partial_edges(kind):
    blocks = []
    colours = [0xF800, 0x07E0, 0x001F, 0xFFFF]
    for colour in colours:
        alpha = b"" if kind == b"DXT1" else (b"\xff" * 8 if kind == b"DXT3" else b"\xff\x00" + b"\x00" * 6)
        blocks.append(alpha + colour_block(colour, 0, (0,) * 16))
    image = decode_dds(dds(b"".join(blocks), w=7, h=5, fourcc=kind))
    expected = np.empty((5, 7, 4), np.uint8)
    expected[:4, :4] = (255, 0, 0, 255)
    expected[:4, 4:] = (0, 255, 0, 255)
    expected[4:, :4] = (0, 0, 255, 255)
    expected[4:, 4:] = (255, 255, 255, 255)
    assert_rgba(image, expected)


@pytest.mark.parametrize("fmt,kind,alpha", [(71, b"DXT1", b""),
    (74, b"DXT3", b"\xff" * 8), (77, b"DXT5", b"\xff\x00" + b"\x00" * 6)])
def test_dx10_unorm(fmt, kind, alpha):
    payload = alpha + colour_block()
    assert_rgba(decode_dds(dds(payload, fourcc=b"DX10", dx10=(fmt, 3, 0, 1, 0))),
                decode_dds(dds(payload, fourcc=kind)))


@pytest.mark.parametrize("bpp,masks,pixels,expected", [
    (32, (0xFF0000, 0xFF00, 0xFF, 0xFF000000), bytes([3, 2, 1, 4, 6, 5, 4, 7]),
     [(1, 2, 3, 4), (4, 5, 6, 7)]),
    (32, (0xFF0000, 0xFF00, 0xFF, 0), bytes([3, 2, 1, 4, 6, 5, 4, 7]),
     [(1, 2, 3, 255), (4, 5, 6, 255)]),
    (24, (0xFF0000, 0xFF00, 0xFF, 0), bytes([3, 2, 1, 6, 5, 4]),
     [(1, 2, 3, 255), (4, 5, 6, 255)]),
    (32, (0xFF, 0xFF00, 0xFF0000, 0xFF000000), bytes([1, 2, 3, 4, 4, 5, 6, 7]),
     [(1, 2, 3, 4), (4, 5, 6, 7)]),
])
def test_masked_rgb(bpp, masks, pixels, expected):
    assert_rgba(decode_dds(dds(pixels, 2, 1, None, bpp, masks)), [expected])


def test_bgr_padded_row_pitch():
    pixels = bytes([30, 20, 10, 0, 60, 50, 40, 0])
    assert_rgba(decode_dds(dds(pixels, 1, 2, None, 24, (0xFF0000, 0xFF00, 0xFF, 0), pitch=4)),
                [[(10, 20, 30, 255)], [(40, 50, 60, 255)]])


@pytest.mark.parametrize("data,message", [
    (b"", "Truncated"), (b"BAD " + b"\x00" * 124, "magic"),
    (dds(b"", w=0), "dimensions"), (dds(b""), "Truncated"),
    (dds(b"", fourcc=b"DXT2"), "FourCC"),
    (dds(b"", caps2=0x200), "cubemaps"), (dds(b"", depth=2), "volume"),
    (dds(b"", fourcc=b"DX10"), "DX10 header"),
    (dds(b"", fourcc=b"DX10", dx10=(72, 3, 0, 1, 0)), "format 72"),
    (dds(b"", fourcc=b"DX10", dx10=(71, 3, 0, 2, 0)), "single"),
    (dds(b"", fourcc=b"DX10", dx10=(71, 4, 0, 1, 0)), "2D"),
    (dds(b"", fourcc=b"DX10", dx10=(71, 3, 4, 1, 0)), "cubemap"),
    (dds(b"", fourcc=b"DX10", dx10=(71, 3, 0, 1, 2)), "alpha"),
    (dds(b"", fourcc=None, bpp=16), "pixel format"),
    (dds(b"", fourcc=None, bpp=24, masks=(0xF800, 0x7E0, 0x1F, 0)), "masks"),
    (dds(b"", fourcc=None, bpp=32, masks=(0xFF, 0xFF, 0xFF00, 0)), "masks"),
    (dds(b"", 2, 1, None, 24, (0xFF0000, 0xFF00, 0xFF, 0), pitch=3), "pitch"),
    (dds(b"", 1, 1, None, 24, (0xFF0000, 0xFF00, 0xFF, 0)), "Truncated"),
])
def test_dds_errors(data, message):
    with pytest.raises(DdsError, match=message):
        decode_dds(data)


@pytest.mark.parametrize("offset,value", [(4, 123), (76, 31)])
def test_invalid_header_sizes(offset, value):
    data = bytearray(dds(colour_block()))
    struct.pack_into("<I", data, offset, value)
    with pytest.raises(DdsError, match="size"):
        decode_dds(bytes(data))


def tga(payload, kind=2, depth=24, origin=0x20, w=2, h=2, image_id=b"", cmap=0):
    header = bytearray(18)
    header[:3] = bytes([len(image_id), cmap, kind])
    struct.pack_into("<HHBB", header, 12, w, h, depth, origin | (8 if depth == 32 else 0))
    return bytes(header) + image_id + payload


@pytest.mark.parametrize("kind", [2, 10])
@pytest.mark.parametrize("depth", [24, 32])
@pytest.mark.parametrize("origin", [0, 0x20, 0x10, 0x30])
def test_tga_origins_true_colour_and_raw_rle_packets(kind, depth, origin):
    expected = np.array([[(255, 0, 0, 10), (0, 255, 0, 20)],
                         [(0, 0, 255, 30), (255, 255, 255, 40)]], dtype=np.uint8)
    stored = expected
    if not origin & 0x20:
        stored = stored[::-1]
    if origin & 0x10:
        stored = stored[:, ::-1]
    channels = [2, 1, 0] + ([3] if depth == 32 else [])
    payload = stored[..., channels].tobytes()
    if kind == 10:
        payload = b"\x03" + payload
    if depth == 24:
        expected[..., 3] = 255
    assert_rgba(decode_tga(tga(payload, kind, depth, origin, image_id=b"synthetic")), expected)


@pytest.mark.parametrize("origin", [0, 0x20])
def test_tga_mixed_rle_packets_crossing_row(origin):
    # One raw red followed by three repeated blue pixels; the run crosses a row.
    payload = b"\x00\x00\x00\xff\x82\xff\x00\x00"
    expected = np.array([[(255, 0, 0, 255), (0, 0, 255, 255)],
                         [(0, 0, 255, 255), (0, 0, 255, 255)]], dtype=np.uint8)
    if not origin & 0x20:
        expected = expected[::-1]
    assert_rgba(decode_tga(tga(payload, kind=10, origin=origin)), expected)


@pytest.mark.parametrize("data,message", [
    (b"", "header"), (tga(b"", kind=1), "Unsupported"),
    (tga(b"", depth=16), "Unsupported"), (tga(b"", cmap=1), "colour map"),
    (tga(b"", w=0), "dimensions"), (tga(b"", origin=0x40), "interleaving"),
    (tga(b"", origin=1), "alpha depth"), (tga(b""), "pixels"),
    (tga(b"", kind=10), "packet"), (tga(b"\x03", kind=10), "payload"),
    (tga(b"\x84\xff\x00\x00", kind=10), "exceeds"),
    (tga(b"\x83\xff", kind=10), "payload"),
])
def test_tga_errors(data, message):
    with pytest.raises(DdsError, match=message):
        decode_tga(data)
