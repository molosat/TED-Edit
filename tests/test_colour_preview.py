"""Live colour preview from the environment and water swatches (I11, Phase 5
M3 verification criteria): the view previews, the document changes only on OK."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QColor, QImage
from shiboken6 import isValid

from tededit import fields
from tededit.ui.colour_dialog import OVERRIDABLE, LiveColourDialog
from editing_helpers import app, fake_3d, make_window, object_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch

RGB = (10 / 255, 20 / 255, 30 / 255)


def watch_view(window):
    """The substitute 3D view records every override it is handed."""
    window.view_host.show_workspace("3d")
    seen = []
    window.terrain_view.set_colour_override = lambda field, rgb: seen.append((field, rgb))
    return seen


def document_state(doc):
    return doc.preview_bytes, doc.history.labels, doc.dirty


def gone(dialog):
    """Closed and released (deleteLater may already have run)."""
    return not isValid(dialog) or not dialog.isVisible()


def test_overridable_fields_are_the_renderer_reads():
    assert OVERRIDABLE == frozenset({"env.sun_diffuse", "env.sun_ambient", "env.sun_specular", "env.shadow_color",
                                     "env.fill1_diffuse", "env.fill2_diffuse", "env.fog_color",
                                     "terrain.water_color_1", "terrain.water_color_2"})


def test_preview_changes_view_not_document(make_window, app, settings_map):
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    seen = watch_view(window)
    dock = window.settings_dock
    dock.show()
    editor = dock.editors["env.sun_diffuse"]
    before = document_state(doc)
    editor.colour.click()
    dialog = editor.colour_dialog
    assert isinstance(dialog, LiveColourDialog) and dialog.isVisible() and not dialog.isModal()
    dialog.setCurrentColor(QColor(10, 20, 30))
    assert seen[-1][0] == "env.sun_diffuse" and seen[-1][1] == pytest.approx(RGB)
    assert document_state(doc) == before                             # the preview never writes
    assert doc.colour_overrides["env.sun_diffuse"] == pytest.approx(RGB)
    dialog.accept()
    app.processEvents()
    assert fields.read_value(doc, "env.sun_diffuse", {"env": 0}) == pytest.approx(RGB)
    assert doc.history.labels == before[1] + ("Set env.sun_diffuse",) and doc.dirty
    assert seen[-1] == ("env.sun_diffuse", None) and "env.sun_diffuse" not in doc.colour_overrides
    assert editor.colour_dialog is None
    # Cancel: nothing written, the override cleared, the swatch back on the document's colour.
    after = document_state(doc)
    editor.colour.click()
    dialog = editor.colour_dialog
    dialog.setCurrentColor(QColor(200, 100, 50))
    assert seen[-1][1] == pytest.approx((200 / 255, 100 / 255, 50 / 255))
    assert "#c86432" in editor.colour.styleSheet()
    dialog.reject()
    app.processEvents()
    assert document_state(doc) == after and seen[-1] == ("env.sun_diffuse", None)
    assert QColor(10, 20, 30).name() in editor.colour.styleSheet()
    # A water colour routes through the water controller; a colour the
    # renderer never reads previews the swatch only.
    water = dock.editors["terrain.water_color_1"]
    water.colour.click()
    water.colour_dialog.setCurrentColor(QColor(1, 2, 3))
    assert seen[-1][0] == "terrain.water_color_1"
    water.colour_dialog.accept()
    app.processEvents()
    assert fields.read_value(doc, "terrain.water_color_1") == pytest.approx((1 / 255, 2 / 255, 3 / 255))
    assert doc.history.labels[-1] == "Set terrain.water_color_1"
    count = len(seen)
    sky = dock.editors["env.water_sky_color"]
    sky.colour.click()
    sky.colour_dialog.setCurrentColor(QColor(9, 9, 9))
    assert len(seen) == count and "#090909" in sky.colour.styleSheet()
    sky.colour_dialog.reject()


def test_preview_in_both_shells(make_window, app, settings_map):
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    seen = watch_view(window)
    assert switch(window, app, "modern") == (True, "")
    window.terrain_view.set_colour_override = lambda field, rgb: seen.append((field, rgb))
    shell = window.shell
    assert shell.activate_entry("Water")
    panel = shell.right_panel
    panel.focus_details("water", "water.color_1")
    app.processEvents()
    swatch = panel.controls["water.color_1"]
    before = document_state(doc)
    swatch.button.click()
    dialog = swatch.dialog
    assert isinstance(dialog, LiveColourDialog)
    dialog.setCurrentColor(QColor(10, 20, 30))
    assert seen[-1][0] == "terrain.water_color_1" and seen[-1][1] == pytest.approx(RGB)
    assert document_state(doc) == before
    dialog.accept()
    app.processEvents()
    assert window.controllers.water.get("color_1") == pytest.approx(RGB)
    assert doc.history.labels == before[1] + ("Set terrain.water_color_1",)
    assert seen[-1] == ("terrain.water_color_1", None)
    # The Environment page shares the Legacy field editors.
    assert shell.activate_entry("Environment")
    panel.focus_details("environment", "environment.fields")
    app.processEvents()
    editor = panel.controls["environment.fields"].editors["env.fog_color"]
    editor.colour.click()
    editor.colour_dialog.setCurrentColor(QColor(40, 50, 60))
    assert seen[-1][0] == "env.fog_color"
    editor.colour_dialog.reject()
    app.processEvents()
    assert seen[-1] == ("env.fog_color", None) and doc.history.labels == before[1] + ("Set terrain.water_color_1",)


def test_preview_cancelled_by_swap_or_map_replacement(make_window, app, settings_map):
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    seen = watch_view(window)
    dock = window.settings_dock
    dock.show()
    editor = dock.editors["env.sun_ambient"]
    sky = dock.editors["env.water_sky_color"]           # not overridable: the swatch alone previews
    before = document_state(doc)
    editor.colour.click()
    dialog = editor.colour_dialog
    dialog.setCurrentColor(QColor(10, 20, 30))
    sky.colour.click()
    sky_dialog = sky.colour_dialog
    sky_dialog.setCurrentColor(QColor(9, 9, 9))
    assert doc.colour_overrides and "#090909" in sky.colour.styleSheet()
    assert switch(window, app, "modern") == (True, "")
    assert gone(dialog) and editor.colour_dialog is None
    assert gone(sky_dialog) and sky.colour_dialog is None
    assert seen[-1] == ("env.sun_ambient", None) and not doc.colour_overrides
    assert document_state(doc) == before
    window.terrain_view.set_colour_override = lambda field, rgb: seen.append((field, rgb))
    shell = window.shell
    panel = shell.right_panel
    assert shell.activate_entry("Environment")
    panel.focus_details("environment", "environment.fields")
    app.processEvents()
    sky = panel.controls["environment.fields"].editors["env.water_sky_color"]
    sky.colour.click()
    sky_dialog = sky.colour_dialog
    sky_dialog.setCurrentColor(QColor(9, 9, 9))
    swatch_image: QImage = sky.colour.icon().pixmap(sky.colour.iconSize()).toImage()
    assert swatch_image.pixelColor(0, 0).name() == "#090909"
    assert not doc.colour_overrides
    assert shell.activate_entry("Water")
    panel.focus_details("water", "water.color_1")
    app.processEvents()
    swatch = panel.controls["water.color_1"]
    swatch.button.click()
    swatch.dialog.setCurrentColor(QColor(1, 2, 3))
    assert doc.colour_overrides and sky_dialog.isVisible()   # a tool change leaves both dialogs open
    dialog = swatch.dialog
    window.show_document(object_map())
    app.processEvents()
    assert gone(dialog) and swatch.dialog is None
    assert gone(sky_dialog) and sky.colour_dialog is None
    assert seen[-1] == ("terrain.water_color_1", None) and not doc.colour_overrides
    assert document_state(doc) == before
