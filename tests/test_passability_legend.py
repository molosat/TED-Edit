"""The locomotor legend for passability codes (X2), in both shells."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QLabel, QWidget

from tededit import balance, kernel, locomotion
from tededit.raster import PASSABILITY_NAMES
from editing_helpers import app, fake_3d, flat_map, legacy_window, make_map, make_window  # noqa: F401


def expected_classes(code):
    blocked = kernel.import_kernel_module("ted_movement_evidence").BLOCKED_BY_LOCOMOTOR
    return tuple(cls for cls in balance.CLASSES if code in blocked[cls])


def test_blocked_classes_from_the_kernel_matrix():
    for code in PASSABILITY_NAMES:
        assert locomotion.blocked_classes(code) == expected_classes(code)
    assert locomotion.blocked_classes(0x1) == ()
    assert locomotion.blocked_classes(0x80) == ("ground-vehicle", "hover")
    assert locomotion.blocked_classes(0x20) == ("ground-infantry", "ground-vehicle")


def test_legend_rows_text():
    rows = locomotion.legend_rows()
    texts = [row.text for row in rows]
    assert rows[0].code is None and "by the measured passability matrix" in rows[0].text
    coded = {row.code: row for row in rows if row.code is not None}
    assert set(coded) == set(PASSABILITY_NAMES)
    for code, name in PASSABILITY_NAMES.items():
        assert coded[code].text.startswith(f"0x{code:X}: {name}: blocks ")
        classes = expected_classes(code)
        names = ", ".join(balance.CLASS_NAMES[c] for c in classes) or "none"
        assert f"blocks {names}" in coded[code].text
    assert coded[0x1].text == "0x1: Clear: blocks none"
    assert "unresolved as a painted code" in coded[0x4].text
    assert "Air: not measured" in texts
    assert any(text.startswith("Runtime Obstacle cells") for text in texts)


def legend_texts(widget):
    return [label.text() for label in widget.findChildren(QLabel)]


def test_legacy_layers_dock_shows_the_rows(legacy_window, flat_map, app):
    dock = legacy_window.layers_dock
    texts = legend_texts(dock.legend_body)
    for row in locomotion.legend_rows():
        assert row.text in texts, row.text
    assert any(text.startswith("Texture slots (") for text in texts)
    assert "0: L00" in texts and "Unknown" in texts


@pytest.mark.parametrize("shell", ["modern"])
def test_modern_layers_tab_has_the_legend(make_window, flat_map, app, shell):
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(flat_map)
    app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    right = window.shell.right_panel
    right.tabs.setCurrentWidget(right.layers)
    app.processEvents()
    legend = right.layers.findChild(QWidget, "passabilityLegend")
    assert legend is not None
    texts = legend_texts(legend)
    for row in locomotion.legend_rows():
        assert row.text in texts, row.text
