"""Water field labels follow the Render Mode: display only, the stored values are never rewritten."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QLabel

from tededit import fields
from tededit.document import MapDocument
from editing_helpers import app, fake_3d, hub, land_map, make_window, settings_map  # noqa: F401
from test_ui_interface_switch import switch

# Decision 11, from inventory section 11: the two scrolling block headings,
# the two colour labels and the three texture labels, per mode.
LABELS = {
    "None": ("Unused", "Unused", "Unused", "Unused", "Unused", "Unused", "Unused"),
    "Water": ("Bump scrolling", "Water Texture scrolling", "Color", "Unused", "High LOD", "Low LOD", "Unused"),
    "Lava": ("Lava scrolling", "Crust scrolling", "Crust Specular", "Unused", "Lava Texture", "Crust Texture", "Crust Bump"),
    "Ice": ("Ice Texture", "Bump Texture", "Ice Diffuse", "Unused", "Ice Texture", "Ice Bump", "Unused"),
}
FIELDS = ("color_1", "color_2", "bump_high", "bump_low", "texture_2")
SCROLL = tuple(f"{bank}_scroll_{part}" for bank in ("bump", "water") for part in ("size", "tilt", "velocity", "direction"))


def seven(water):
    return (water.heading_for("bump"), water.heading_for("water"), *(water.label_for(name) for name in FIELDS))


def legacy_labels(dock):
    return {name: dock.water_labels[name].text() for name in FIELDS + SCROLL}


def modern_labels(panel):
    return {key.split(".", 1)[1]: label.text() for key, label in panel.labels["water"].items()
           if key.split(".", 1)[1] in FIELDS + SCROLL}


def expected_labels(water, mode):
    bump, water_heading, *rest = LABELS[mode]
    out = dict(zip(FIELDS, rest))
    for name in SCROLL:
        heading = bump if name.startswith("bump_") else water_heading
        out[name] = f"{heading}: {name.rsplit('_', 1)[1]}"
    return out


def test_water_labels_follow_render_mode_in_both_shells(make_window, app, settings_map):
    window = make_window()
    doc, _raw = settings_map
    window.show_document(doc)
    water = window.controllers.water
    dock = window.settings_dock
    dock.show()
    app.processEvents()
    for mode in ("Water", "Lava", "Ice", "None"):
        assert water.set("render_mode", mode)
        app.processEvents()
        assert seven(water) == LABELS[mode]
        assert legacy_labels(dock) == expected_labels(water, mode)
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    assert shell.activate_entry("Water")
    bar = shell.context_bar
    holder = dict(bar.pages["water"][2])["water.render_mode"]
    assert holder.findChild(QLabel).text() == "Render mode"          # the bar's fields keep their names
    panel = shell.right_panel
    panel.focus_details("water")
    app.processEvents()
    for mode in ("Lava", "Water", "Ice", "None"):
        assert water.set("render_mode", mode)
        app.processEvents()
        assert modern_labels(panel) == expected_labels(water, mode)
        assert holder.findChild(QLabel).text() == "Render mode"
    assert switch(window, app, "legacy") == (True, "")
    assert legacy_labels(dock) == expected_labels(water, "None")


def test_unused_water_fields_keep_their_values(hub, land_map, tmp_path):
    water = hub.water
    assert water.set("render_mode", "Lava")
    assert water.label_for("texture_2") == "Crust Bump" and water.record_applicability("texture_2").enabled
    assert water.set("texture_2", "CRUST.TGA")
    assert water.set("render_mode", "Water")
    state = water.record_applicability("texture_2")
    assert water.label_for("texture_2") == "Unused" and not state.enabled and state.reason == "Unused in Water mode"
    assert water.record_applicability("color_2").reason == "Unused in Water mode"
    assert water.record_applicability("table_height").enabled          # not one of the seven
    assert not water.set("texture_2", "OTHER.TGA")                     # display only: refused, never rewritten
    assert fields.read_value(land_map, "terrain.water_texture_2") == "CRUST.TGA"
    assert water.set("render_mode", "None")
    assert all(water.record_applicability(name).reason == "Unused in None mode" for name in FIELDS)
    assert water.set("render_mode", "Ice") and water.record_applicability("bump_high").enabled
    assert fields.read_value(land_map, "terrain.water_texture_2") == "CRUST.TGA"
    land_map.save(tmp_path / "labels.ted")
    reopened = MapDocument(tmp_path / "labels.ted")
    assert fields.read_value(reopened, "terrain.water_texture_2") == "CRUST.TGA"
    assert fields.read_value(reopened, "terrain.water_render_mode") == "Ice"
