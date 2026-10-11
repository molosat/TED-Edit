"""Pure software orientation and safe external DDS export rules."""

from dataclasses import replace
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from tededit import preview
from tededit.dds import decode_dds
from tededit.model import MapModel, ObjectInfo


def map_model():
    layers = np.zeros((8, 12), np.uint8)
    layers[4:] = 40
    return MapModel(Path("_MP_LAND_TEST.TED"), 12, 8, np.zeros((8, 12), np.float32),
                    layers, np.full((8, 12), 255, np.uint8), None)


@pytest.fixture(autouse=True)
def software_only(monkeypatch):
    monkeypatch.setattr(preview, "_render_gl", lambda *args: None)
    monkeypatch.setattr(preview.gamedata, "find_game_roots", lambda: [])


def colours():
    return {0: np.full((4, 4, 4), [0, 0, 255, 255], np.uint8),
            40: np.full((4, 4, 4), [255, 0, 0, 255], np.uint8)}


@pytest.mark.parametrize("size", [1, 32, 512])
def test_size_dtype_and_software_orientation(size):
    model = map_model()
    before = [plane.copy() for plane in (model.heights, model.layers, model.light)]
    image = preview.render_preview(model, colours(), size)
    assert image.shape == (size, size, 4) and image.dtype == np.uint8
    assert image.flags.c_contiguous and np.all(image[..., 3] == 255)
    if size > 1:
        assert image[:size // 2, :, 0].mean() > image[:size // 2, :, 2].mean()
        assert image[size // 2:, :, 2].mean() > image[size // 2:, :, 0].mean()
        assert np.all(image[0, :, 0] > 200) and np.all(image[-1, :, 2] > 200)
    for actual, expected in zip((model.heights, model.layers, model.light), before):
        np.testing.assert_array_equal(actual, expected)


def test_mean_texture_baked_light_and_document_provider():
    model = map_model()
    model.light[:4] = 0
    textures = colours()
    textures[40][:2] = [0, 255, 0, 0]
    doc = SimpleNamespace(to_model=lambda: model)
    image = preview.render_preview(doc, lambda slot: textures[slot], 32)
    np.testing.assert_array_equal(image[-1, :, :3], np.zeros((32, 3), np.uint8))
    np.testing.assert_allclose(image[0, 0, :3], [107, 107, 0], atol=1)


def test_missing_textures_use_palette_and_objects_do_not_change_image():
    model = map_model()
    before = preview.render_preview(model, None, 16)
    after = preview.render_preview(replace(model, objects=(
        ObjectInfo(1, 1, (100000, -200000, 0), (0, 0, 0), True),)), {}, 16)
    np.testing.assert_array_equal(before, after)
    assert np.any(before[0] != before[-1])


def test_export_named_dds_full_mips_and_no_overwrite(tmp_path):
    model = map_model()
    root = tmp_path / "my_mod"
    path = preview.export_preview(model, root, textures=colours())
    assert path == root / "Data/Art/Textures/_MP_LAND_TEST.DDS"
    data = path.read_bytes()
    decoded = decode_dds(data)
    assert decoded.shape == (512, 512, 4) and decoded.dtype == np.uint8
    assert decoded[0, 0, 0] > 200 and decoded[-1, 0, 2] > 200
    assert struct.unpack_from("<I", data, 28)[0] == 10
    assert data[84:88] == b"DXT5"
    with pytest.raises(FileExistsError):
        preview.export_preview(model, root)
    assert path.read_bytes() == data
    preview.export_preview(model, root, overwrite=True)
    assert path.read_bytes() != data


def test_protects_game_install_and_accepts_mods_subfolder(tmp_path, monkeypatch):
    root = tmp_path / "Game" / "corruption"
    (root / "Data").mkdir(parents=True)
    monkeypatch.setattr(preview.gamedata, "find_game_roots", lambda: [root])
    model = map_model()
    for destination in (root, root / "Data", root / "Data/Mods/unsafe",
                        root / "Elsewhere", root / "Data/Art/Textures/unsafe.DDS"):
        with pytest.raises(ValueError, match="game install"):
            preview.export_preview(model, destination)
    assert list((root / "Data").iterdir()) == []
    accepted = preview.export_preview(model, root / "Mods" / "preview_mod")
    assert accepted.is_file()
    # Case-insensitive Mods convention on Windows, including a not-yet-existing folder.
    assert preview.preview_path(model, root / "mods" / "other").is_relative_to(root)


def test_explicit_path_traversal_resolved_before_guard(tmp_path, monkeypatch):
    root = tmp_path / "game"
    root.mkdir()
    monkeypatch.setattr(preview.gamedata, "find_game_roots", lambda: [root])
    with pytest.raises(ValueError, match="game install"):
        preview.export_preview(map_model(), path=root / "Mods/probe/../../Data/preview.dds")
    safe = tmp_path / "outside" / "explicit.DDS"
    assert preview.export_preview(map_model(), path=safe) == safe
    with pytest.raises(FileExistsError):
        preview.export_preview(map_model(), safe)


def test_gl_result_is_used_without_software_reorientation(monkeypatch):
    expected = np.full((32, 32, 4), 19, np.uint8)
    monkeypatch.setattr(preview, "_render_gl", lambda *args: expected)
    assert preview.render_preview(map_model(), size=32) is expected


def test_preview_rejects_invalid_size_or_missing_terrain():
    with pytest.raises(ValueError, match="positive"):
        preview.render_preview(map_model(), size=0)
    with pytest.raises(ValueError, match="heightfield"):
        preview.render_preview(replace(map_model(), heights=None))
