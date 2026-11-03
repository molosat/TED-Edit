"""Slot thumbnails in the pickers and the Modern slot search (X2)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from tededit import raster
from tededit.ui import background
from editing_helpers import (app, fake_3d, hub, legacy_window, make_map, make_window,  # noqa: F401
                             material_map, settings_map, two_layer_map)


def quadrants(size):
    image = np.zeros((size, size, 4), np.uint8)
    half = size // 2
    image[:half, :half] = (255, 0, 0, 255)
    image[:half, half:] = (0, 255, 0, 255)
    image[half:, :half] = (0, 0, 255, 255)
    image[half:, half:] = (255, 255, 255, 128)
    return image


def test_downscale_rgba_area_average():
    small = raster.downscale_rgba(quadrants(64), 16)
    assert small.shape == (16, 16, 4) and small.dtype == np.uint8
    np.testing.assert_array_equal(small, quadrants(16))
    odd = raster.downscale_rgba(quadrants(66)[:66, :66], 16)    # an even crop of 64
    assert odd.shape == (16, 16, 4)
    tiny = raster.downscale_rgba(quadrants(4), 16)
    assert tiny.shape == (16, 16, 4)
    np.testing.assert_array_equal(tiny, quadrants(16))


def test_load_slot_thumbnails_downscales(monkeypatch):
    calls = []

    def fake(root, names, mods=()):
        calls.append((root, names, mods))
        return {2: quadrants(128)}, ["3: missing"]
    monkeypatch.setattr(background, "load_slot_images", fake)
    images, failures = background.load_slot_thumbnails("root", ("a", "", "c", "d"), mods=("m",))
    assert calls == [("root", ("a", "", "c", "d"), ("m",))]
    assert set(images) == {2} and images[2].shape == (16, 16, 4) and images[2].dtype == np.uint8
    assert failures == ["3: missing"]


def test_thumbnail_follows_the_slot_name(material_map):
    from test_mirror_strokes import hub_for
    doc, _ = material_map
    texture = hub_for(doc).texture
    image = quadrants(16)
    generation = texture.thumbnail_generation
    texture.set_thumbnails(doc.layer_names, {2: image})
    assert texture.thumbnail_generation == generation + 1
    assert texture.thumbnail(2) is image and texture.thumbnail(3) is None
    assert doc.set_field("terrain.layer_color", {"slot": 2}, "other")
    assert doc.layer_names[2] == "other"
    assert texture.thumbnail(2) is None


def _icon_width(combo, slot):
    index = combo.findData(slot)
    sizes = combo.itemIcon(index).availableSizes()
    return max(size.width() for size in sizes)


def test_pickers_redecorate_when_thumbnails_arrive(legacy_window, two_layer_map, app):
    window = legacy_window
    hub = window.controllers
    hub.session_controller.set("tool", "Paint texture")
    app.processEvents()
    combo = window.tools_dock.texture
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert _icon_width(combo, 2) == 16
    hub.texture.set_thumbnails(two_layer_map.layer_names, {2: quadrants(16)})
    app.processEvents()
    assert _icon_width(combo, 2) == 32
    assert _icon_width(combo, 3) == 16
    assert [combo.itemText(i) for i in range(combo.count())] == texts
    assert combo.iconSize().width() == 32


@pytest.mark.parametrize("shell", ["modern"])
def test_modern_swatch_strip_searches_by_substring(make_window, two_layer_map, app, shell):
    from test_ui_interface_switch import switch
    from tededit.ui.theme.widgets import SwatchStrip
    window = make_window()
    window.show_document(two_layer_map)
    app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    window.controllers.session_controller.set("tool", "Paint texture")
    app.processEvents()
    strip = window.shell.context_bar.controls["texture.slot"]
    assert isinstance(strip, SwatchStrip)
    completer = strip.combo.completer()
    assert completer.filterMode() == Qt.MatchContains
    edit = strip.combo.lineEdit()
    edit.setFocus()
    edit.clear()
    QTest.keyClicks(edit, "02")
    model = completer.completionModel()
    found = [model.index(row, 0).data() for row in range(model.rowCount())]
    expected = [strip.combo.itemText(i) for i in range(strip.combo.count()) if "02" in strip.combo.itemText(i)]
    assert found == expected and found


def test_thumbnails_requested_after_open_with_game_data(make_window, two_layer_map, monkeypatch, app):
    from tededit.ui import main_window
    window = make_window()
    keys = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation, **_: keys.append(key))
    window.game_data = SimpleNamespace(root=Path("game"), list=lambda pattern: [])
    window.show_document(two_layer_map)
    app.processEvents()
    requested = [key for key in keys if key[0] == "slot_thumbnails"]
    assert len(requested) == 1
    key = requested[0]
    assert key[3] == tuple(two_layer_map.layer_names)
    assert "slot_thumbnails" not in main_window.MAP_LOAD_TASKS
    delivered = []
    monkeypatch.setattr(window.controllers.texture, "set_thumbnails", lambda *args: delivered.append(args))
    window._apply_task_result((key[0], key[1], key[2] - 1, key[3]), ({2: quadrants(16)}, []))
    assert delivered == []
    window._apply_task_result(key, ({2: quadrants(16)}, []))
    assert len(delivered) == 1 and delivered[0][0] == key[3]


def test_out_of_order_deliveries_keep_the_latest_request(make_window, material_map, monkeypatch, app):
    """Request A, rename a slot, request B; B delivered before A: only the
    latest request's result is applied, so A never replaces B's thumbnails."""
    doc, _ = material_map
    window = make_window()
    keys = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation, **_: keys.append(key))
    window.game_data = SimpleNamespace(root=Path("game"), list=lambda pattern: [])
    window.show_document(doc)
    app.processEvents()
    first = [key for key in keys if key[0] == "slot_thumbnails"][-1]
    assert doc.set_field("terrain.layer_color", {"slot": 2}, "other")
    app.processEvents()
    second = [key for key in keys if key[0] == "slot_thumbnails"][-1]
    assert second != first and second[3][2] == "other"
    new, old = quadrants(16), quadrants(16)[::-1].copy()
    texture = window.controllers.texture
    window._apply_task_result(second, ({2: new}, []))
    assert texture.thumbnail(2) is new
    generation = texture.thumbnail_generation
    window._apply_task_result(first, ({2: old}, []))
    assert texture.thumbnail(2) is new and texture.thumbnail_generation == generation


# -- Settings > Layer materials and Legacy's slot search (QOL 2.5) ------------

def _layer_selector(window, app):
    dock = window.settings_dock
    dock.show()
    dock.raise_()
    app.processEvents()
    return dock.selectors["Layer materials"]


def _selector_width(selector, slot):
    index = selector.findData({"slot": slot})
    return max(size.width() for size in selector.itemIcon(index).availableSizes())


def test_layer_materials_selector_shows_thumbnails(make_window, material_map, app):
    """The Layer slot selector shows the swatch (the placeholder) until the
    slot's thumbnail arrives, then the thumbnail; renaming the slot (a
    material change) drops it back to the placeholder."""
    doc, _ = material_map
    window = make_window()
    window.show_document(doc)
    app.processEvents()
    selector = _layer_selector(window, app)
    assert selector.iconSize().width() == 32
    assert _selector_width(selector, 2) == 16
    labels = [selector.itemText(i) for i in range(selector.count())]
    window.controllers.texture.set_thumbnails(doc.layer_names, {2: quadrants(16)})
    app.processEvents()
    assert _selector_width(selector, 2) == 32 and _selector_width(selector, 3) == 16
    assert [selector.itemText(i) for i in range(selector.count())] == labels
    assert doc.set_field("terrain.layer_color", {"slot": 2}, "other")
    app.processEvents()
    assert _selector_width(selector, 2) == 16


def test_game_switch_drops_pending_and_shown_thumbnails(make_window, material_map, monkeypatch, app):
    """A thumbnail read from the previous install is never shown: a pending
    result is dropped and the stored ones are cleared."""
    doc, _ = material_map
    window = make_window()
    keys = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation, **_: keys.append(key))
    window.game_data = SimpleNamespace(root=Path("game"), list=lambda pattern: [])
    window.show_document(doc)
    app.processEvents()
    key = [key for key in keys if key[0] == "slot_thumbnails"][-1]
    texture = window.controllers.texture
    window._apply_task_result(key, ({2: quadrants(16)}, []))
    assert texture.thumbnail(2) is not None
    selector = _layer_selector(window, app)
    assert _selector_width(selector, 2) == 32
    window.set_game_folder(None)
    app.processEvents()
    assert texture.thumbnail(2) is None
    assert _selector_width(selector, 2) == 16
    window._apply_task_result(key, ({2: quadrants(16)}, []))     # delivered late, for the old game
    assert texture.thumbnail(2) is None


def test_legacy_slot_search(legacy_window, two_layer_map, app):
    from tededit.ui.docks import SlotSearch
    window = legacy_window
    hub = window.controllers
    hub.session_controller.set("tool", "Paint texture")
    app.processEvents()
    dock = window.tools_dock
    search = dock.texture_search
    combo = dock.texture
    assert isinstance(search, SlotSearch) and search.isEnabled() == combo.isEnabled()
    completer = search.completer()
    assert completer.filterMode() == Qt.MatchContains
    search.setFocus()
    QTest.keyClicks(search, "02")
    model = completer.completionModel()
    found = [model.index(row, 0).data() for row in range(model.rowCount())]
    expected = [combo.itemText(i) for i in range(combo.count()) if "02" in combo.itemText(i)]
    assert found == expected and found
    # Return in the box picks the first match.
    slot = combo.itemData(combo.findText(found[0]))
    assert hub.texture.get("slot") != slot
    QTest.keyClick(search, Qt.Key_Return)
    app.processEvents()
    assert hub.texture.get("slot") == slot and combo.currentData() == slot
    assert search.text() == ""
    # Choosing a match in the completer's popup picks it.
    hub.texture.set("slot", combo.itemData(0))
    app.processEvents()
    QTest.keyClicks(search, "02")
    popup = completer.popup()
    assert popup.isVisible()
    last = model.rowCount() - 1
    target = combo.itemData(combo.findText(model.index(last, 0).data()))
    popup.setCurrentIndex(model.index(last, 0))
    QTest.keyClick(popup, Qt.Key_Return)
    app.processEvents()
    assert hub.texture.get("slot") == target and combo.currentData() == target
    assert search.text() == ""
    assert not search.choose("no such slot")
    combo.setEnabled(False)
    assert not search.isEnabled()
    combo.setEnabled(True)
    assert search.isEnabled()
