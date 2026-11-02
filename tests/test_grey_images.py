"""Greyscale PNG and R16 reading, the 16-bit PNG writer, resampling and the
atomic byte write (Phase 8 M7, verification criteria)."""

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tededit import grey_images, user_library
from tededit.grey_images import ImageRefused
from tests.png_helpers import SIGNATURE, chunk, ihdr, png_bytes


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_png16_round_trip_through_qt(tmp_path):
    values = np.random.default_rng(3).integers(0, 65536, (33, 65), dtype=np.uint16)
    data = grey_images.encode_png16(values)
    header = grey_images.png_header(data[:33])
    assert (header.bit_depth, header.colour_type, header.interlace) == (16, 0, 0)
    assert (header.width, header.height) == (65, 33)
    image = grey_images.read_png(_write(tmp_path, "h.png", data))
    assert image.bits == 16 and image.maximum == 65535
    assert image.values.shape == (33, 65)
    assert np.array_equal(image.values, values)
    assert image.name == "h.png"


def test_grey8_and_grey_rgb_accepted(tmp_path):
    rows = np.array([[0, 100, 7], [255, 3, 9]])
    image = grey_images.read_png(_write(tmp_path, "g.png", png_bytes(rows, depth=8)))
    assert image.bits == 8 and image.maximum == 255
    assert np.array_equal(image.values, rows)

    from PySide6.QtGui import QImage, qRgb
    qimage = QImage(3, 2, QImage.Format.Format_RGB888)
    for y in range(2):
        for x in range(3):
            v = int(rows[y, x])
            qimage.setPixel(x, y, qRgb(v, v, v))
    path = tmp_path / "rgb.png"
    assert qimage.save(str(path))
    assert grey_images.png_header(path.read_bytes()[:33]).colour_type in (2, 6)
    image = grey_images.read_png(path)
    assert image.bits == 8 and np.array_equal(image.values, rows)
    rgba = np.dstack([rows, rows, rows, np.full(rows.shape, 255)])
    image = grey_images.read_png(_write(tmp_path, "rgba.png", png_bytes(rgba, colour_type=6)))
    assert np.array_equal(image.values, rows)


def _refusal_cases():
    grey = np.array([[0, 1000], [65535, 3]])
    rgb = np.dstack([grey % 256] * 3)
    good16 = png_bytes(grey, depth=16)
    idat = good16.index(b"IDAT") - 4
    length = struct.unpack(">I", good16[idat:idat + 4])[0]
    cut = good16[:idat] + chunk(b"IDAT", good16[idat + 8:idat + 8 + length // 2]) + chunk(b"IEND", b"")
    off_grey = rgb.copy()
    off_grey[0, 0] = (10, 11, 10)
    return {
        "signature": (b"GIF89a" + good16[6:], "not a PNG"),
        "truncated": (good16[:20], "truncated"),
        "ihdr-not-first": (SIGNATURE + chunk(b"gAMA", b"\0\0\0\1") + good16[8:], "IHDR"),
        "width-0": (SIGNATURE + ihdr(0, 2, 8, 0) + good16[33:], "size"),
        "depth-4": (png_bytes(np.array([[0, 1], [15, 3]]), depth=4), "bit depth 4"),
        "palette": (png_bytes(np.array([[0, 1], [1, 0]]), colour_type=3,
                              extra_chunks=[(b"PLTE", bytes(6))]), "palette"),
        "grey-alpha": (png_bytes(np.dstack([grey % 256, grey % 256]), colour_type=4), "grey with alpha"),
        "rgb16": (png_bytes(rgb, colour_type=2, depth=16), "16-bit colour"),
        "not-grey": (png_bytes(off_grey, colour_type=2), "not greyscale"),
        "not-opaque": (png_bytes(np.dstack([rgb, np.array([[255, 255], [254, 255]])]), colour_type=6),
                       "not opaque"),
        "trns": (png_bytes(grey, depth=16, extra_chunks=[(b"tRNS", struct.pack(">H", 1000))]),
                 "decoded as another format"),
        "cut-idat": (cut, "could not be decoded"),
    }


@pytest.mark.parametrize("case", sorted(_refusal_cases()))
def test_png_refusals(tmp_path, case):
    data, reason = _refusal_cases()[case]
    with pytest.raises(ImageRefused) as caught:
        grey_images.read_png(_write(tmp_path, f"{case}.png", data))
    assert reason in str(caught.value)


def test_size_checked_before_decode(tmp_path, monkeypatch):
    import PySide6.QtGui

    class NoDecode:
        def __init__(self, *args, **kwargs):
            raise AssertionError("decoded before the header check")

        fromData = __init__

    monkeypatch.setattr(PySide6.QtGui, "QImage", NoDecode)
    big = SIGNATURE + ihdr(20000, 20000, 16, 0) + chunk(b"IEND", b"")
    with pytest.raises(ImageRefused, match="too large"):
        grey_images.read_png(_write(tmp_path, "big.png", big))
    side = grey_images.MAX_PIXELS // 8192 + 1
    legal = SIGNATURE + ihdr(8192, side, 8, 0) + chunk(b"IEND", b"")
    assert 8192 * side > grey_images.MAX_PIXELS and side <= grey_images.MAX_SIDE
    with pytest.raises(ImageRefused, match="too large"):
        grey_images.read_png(_write(tmp_path, "legal.png", legal))


def test_r16_shapes(tmp_path):
    square = grey_images.read_r16(_write(tmp_path, "a.r16", bytes(65 * 65 * 2)))
    assert square.count == 65 * 65 and square.square_side() == 65
    assert grey_images.shape_r16(square).values.shape == (65, 65)
    wide = grey_images.read_r16(_write(tmp_path, "b.raw", bytes(130 * 33 * 2)))
    assert wide.square_side() is None
    image = grey_images.shape_r16(wide, width=130)
    assert image.values.shape == (33, 130) and image.bits == 16 and image.name == "b.raw"
    little = grey_images.read_r16(_write(tmp_path, "c.r16", bytes([1, 2]) * 4))
    assert int(little.samples[0]) == 0x0201
    assert isinstance(grey_images.read_heightfile(tmp_path / "c.r16"), grey_images.R16Samples)

    with pytest.raises(ImageRefused, match="odd"):
        grey_images.read_r16(_write(tmp_path, "d.r16", bytes(9)))
    with pytest.raises(ImageRefused, match="empty"):
        grey_images.read_r16(_write(tmp_path, "e.r16", b""))
    with pytest.raises(ImageRefused, match="type the width"):
        grey_images.shape_r16(wide, width=0)
    with pytest.raises(ImageRefused, match="does not divide"):
        grey_images.shape_r16(wide, width=131)
    with pytest.raises(ImageRefused, match="at least 2"):
        grey_images.shape_r16(wide, width=130 * 33)


def test_resample_corner_aligned():
    values = np.array([[0, 100], [200, 300]], dtype=np.uint16)
    out = grey_images.resample(values, 3, 3)
    assert out.dtype == np.float64
    assert out[0, 0] == 0 and out[0, 2] == 100 and out[2, 0] == 200 and out[2, 2] == 300
    assert out[1, 1] == 150
    sample = np.random.default_rng(5).integers(0, 65536, (17, 9))
    assert np.array_equal(grey_images.resample(sample, 17, 9), sample)
    for rows, cols in ((1, 5), (5, 1)):
        with pytest.raises(ImageRefused, match="too small"):
            grey_images.resample(values, rows, cols)


def test_area_downscale():
    values = np.random.default_rng(7).random((600, 1000))
    out = grey_images.area_downscale(values, 256)
    assert out.shape == (150, 250) and out.dtype == np.float32
    expected = values.reshape(150, 4, 250, 4).mean(axis=(1, 3))
    assert np.allclose(out, expected, atol=1e-6)
    small = grey_images.area_downscale(values[:10, :20], 256)
    assert small.shape == (10, 20) and small.dtype == np.float32


def test_atomic_write_bytes_never_leaves_a_partial_file(tmp_path, monkeypatch):
    target = tmp_path / "out.png"
    target.write_bytes(b"old bytes")

    def fail(*args):
        raise OSError("replace failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            user_library.atomic_write_bytes(target, b"new bytes")
    assert target.read_bytes() == b"old bytes"
    assert list(tmp_path.glob("*.part")) == []
    user_library.atomic_write_bytes(target, b"new bytes")
    assert target.read_bytes() == b"new bytes"
    text = tmp_path / "t.txt"
    user_library.atomic_write_text(text, "a\nb\n")
    assert text.read_bytes() == b"a\nb\n"


QT_FREE = ["tededit.grey_images", "tededit.raster_import", "tededit.object_table", "tededit.region_import"]
# Modules inside a package whose __init__ imports Qt: their own imports are checked.
QT_FREE_SOURCES = ["tededit/controllers/requests.py"]


def test_import_loads_no_qt():
    code = f"import sys\nfor name in {QT_FREE!r}: __import__(name)\nprint('PySide6' in sys.modules)"
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=root)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("source", QT_FREE_SOURCES)
def test_module_source_imports_no_qt(source):
    import ast
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / source).read_text(encoding="utf-8"))
    names = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    names += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not [name for name in names if name.startswith("PySide6") or name in ("base", "schema")]


def test_r16_size_is_checked_before_the_read(tmp_path, monkeypatch):
    """Step-3 row 23: an R16 file over the limit is refused from its size,
    before a byte is read; a valid one still reads."""
    monkeypatch.setattr(grey_images, "MAX_PIXELS", 4)
    big = _write(tmp_path, "big.r16", bytes(10))
    small = _write(tmp_path, "small.r16", bytes(8))
    odd = _write(tmp_path, "odd.r16", bytes(3))

    def no_read(self):
        raise AssertionError("read before the size check")
    monkeypatch.setattr(Path, "read_bytes", no_read)
    with pytest.raises(ImageRefused, match="too large"):
        grey_images.read_r16(big)
    with pytest.raises(ImageRefused, match="odd"):
        grey_images.read_r16(odd)
    monkeypatch.undo()
    monkeypatch.setattr(grey_images, "MAX_PIXELS", 4)
    assert grey_images.read_r16(small).count == 4
