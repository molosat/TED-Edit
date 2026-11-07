"""Import and export in both shells (Phase 8 X7): the File submenus, real
input sequences through the window's menu actions, and the options dialogs."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent
from PySide6.QtGui import QAction, QFocusEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QToolBar

from tededit import raster_import
from tededit.ui.main_window import MainWindow
from tededit.raster_import import HeightImportOptions
from editing_helpers import app, fake_3d, flat_map, make_window  # noqa: F401
from test_ui_shaping import click, shape_window, shell, use  # noqa: F401
from toolbar_assertions import assert_modern_has_no_toolbars
from transfer_helpers import write_png16

IMPORT_ORDER = ["transfer.import_heights", "transfer.import_mask", "height.load_tip", "transfer.import_objects",
                "transfer.import_region"]
EXPORT_ORDER = ["transfer.export_heights_png", "transfer.export_heights_r16", "transfer.export_selected_objects",
                "transfer.export_all_objects"]


@pytest.fixture
def jobs(shape_window, monkeypatch):
    found = []

    def record(name, operation, deliver):
        found.append((name, operation, deliver))
        return name
    monkeypatch.setattr(shape_window, "run_background", record)
    return found


def deliver(found, name):
    index = next(i for i, job in enumerate(found) if job[0] == name)
    _name, operation, delivered = found.pop(index)
    try:
        result = operation()
    except Exception as exc:
        result = exc
    return delivered(result)


def menu_ids(menu):
    return [action.data() for action in menu.actions() if action.data()]


def test_height_commands_in_both_shells(shape_window: MainWindow) -> None:
    window: MainWindow = shape_window
    file_menu: QMenu = window.file_menu
    actions: list[QAction] = file_menu.actions()
    if window.shell.name == "legacy":
        # LF-D1 places imports after Open and exports after Save As.
        assert actions.index(window.import_menu.menuAction()) == actions.index(window.command_actions["file.open"]) + 1
        assert actions.index(window.export_menu.menuAction()) == actions.index(window.command_actions["file.save_as"]) + 1
    else:
        titles: list[str] = [action.text() for action in actions]
        assert titles.index("Import") == titles.index("Export lobby preview\u2026") + 1
        assert titles.index("Export") == titles.index("Import") + 1
    assert menu_ids(window.import_menu) == IMPORT_ORDER
    assert menu_ids(window.export_menu) == EXPORT_ORDER
    reachable = window.shell.reachable()
    for command in IMPORT_ORDER + EXPORT_ORDER:
        assert command in reachable and command in window.command_actions
    if window.shell.name == "modern":
        assert_modern_has_no_toolbars(window)
    assert not any(action.data() in IMPORT_ORDER + EXPORT_ORDER
                   for bar in window.findChildren(QToolBar) for action in bar.actions())


def test_polygon_target_survives_the_file_dialog(shape_window, flat_map, jobs, tmp_path, monkeypatch):
    window, doc = shape_window, flat_map
    hub = window.controllers
    corners = ((200.0, 200.0), (440.0, 200.0), (320.0, 440.0))
    use(window, "Plateau")
    for x, y in corners:
        click(window, x, y)
    captured = hub.height.pending_plateau()
    assert captured is not None and len(captured) == 3
    png = write_png16(tmp_path / "h.png", np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000 + 1000)
    seen = []

    def open_file(parent, title, directory, pattern):
        seen.append(hub.height.pending_plateau())
        # The dialog takes the focus, and the pending polygon is gone when it
        # closes (the worst case: the import must not read it afterwards).
        QApplication.sendEvent(window.terrain_view, QFocusEvent(QEvent.Type.FocusOut))
        hub.shape.cancel(quiet=True)
        assert hub.height.pending_plateau() is None
        return str(png), pattern
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(open_file))
    infos = []

    def dialog(info):
        infos.append(info)
        return HeightImportOptions(0.0, 50.0, "Plateau polygon")
    monkeypatch.setattr(window, "height_import_dialog", dialog)
    before = doc.heights.copy()
    found = []
    hub.transfer.status.connect(lambda level, text: found.append(text))
    window.command_actions["transfer.import_heights"].trigger()
    assert seen == [captured]
    deliver(jobs, "transfer.heights_read")
    assert infos and infos[0].polygon == captured
    deliver(jobs, "transfer.heights_plan")
    assert doc.history.labels[-1] == raster_import.HEIGHT_LABEL, found
    from tededit import shaping
    window_ = shaping.polygon_window(captured, doc.heights.shape)
    inside = np.zeros(doc.heights.shape, dtype=bool)
    inside[window_.rows, window_.cols] = window_.weight > 0
    changed = doc.heights != before
    assert changed.any() and not (changed & ~inside).any()


def test_height_dialog_disables_what_cannot_work(app):
    from PySide6.QtWidgets import QDialogButtonBox
    from tededit.ui.transfer_dialogs import HeightImportDialog
    info = raster_import.HeightImportInfo("h.r16", "r16", 0, 0, 16, 0, 9000, 50, -10.5, 120.25, None)
    dialog = HeightImportDialog(info, (-1600.0, 1600.0))
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled() and "type the width" in dialog.reason.text()
    assert not dialog.target.model().item(1).isEnabled()
    assert dialog.target_note.text() == raster_import.NO_POLYGON
    dialog.width.setValue(7)
    assert not ok.isEnabled() and "does not divide" in dialog.reason.text()
    dialog.width.setValue(10)
    assert ok.isEnabled()
    assert dialog.values() == HeightImportOptions(-10.5, 120.25, "Whole map", 10)
    dialog.deleteLater()
    polygon = ((0.0, 0.0), (100.0, 0.0), (0.0, 100.0))
    info = raster_import.HeightImportInfo("h.png", "png", 8, 8, 16, 0, 9000, 64, 0.0, 1.0, polygon)
    dialog = HeightImportDialog(info, (-1600.0, 1600.0), {"target": "Plateau polygon"})
    assert dialog.target.model().item(1).isEnabled() and dialog.values().target == "Plateau polygon"
    dialog.deleteLater()


def test_the_height_dialog_keeps_binary32_endpoints(app):
    """Small world heights keep every digit their binary32 value needs, and
    the spins show the shortest text that reads back as that value."""
    from tededit.ui.transfer_dialogs import HeightImportDialog
    low, high = float(np.float32(-25 / 512)), float(np.float32(3 * 25 / 512))
    info = raster_import.HeightImportInfo("h.png", "png", 8, 8, 16, 0, 9000, 64, low, high, None)
    dialog = HeightImportDialog(info, (-1600.0, 1600.0))
    try:
        values = dialog.values()
        assert (np.float32(values.hmin), np.float32(values.hmax)) == (np.float32(low), np.float32(high))
        assert dialog.hmin.cleanText() == raster_import.world_text(low) == "-0.048828125"
        assert dialog.hmax.cleanText() == raster_import.world_text(high)
        dialog.hmax.lineEdit().setText("1599.9023")
        dialog.hmax.interpretText()
        assert np.float32(dialog.values().hmax) == np.float32(1599.90234375)
    finally:
        dialog.deleteLater()


def _range_map(tmp_path, top=32766):
    from editing_helpers import make_editable_map
    rng = np.random.default_rng(7)
    heights = rng.integers(-32768, top, size=(33, 33)).astype(np.int16)
    heights[0, 0], heights[1, 1], heights[2, 2] = -32768, top, -29
    return make_editable_map(tmp_path, heights)


def _status_range(text):
    """The Min and Max text an export reports, as the user would copy it."""
    import re
    found = re.search(r"Min (\S+), Max (\S+):", text)
    return found.group(1), found.group(2)


@pytest.mark.parametrize("top", [32766, 32767])
@pytest.mark.parametrize("how", ["default", "typed"])
def test_an_exported_range_restores_the_heights_through_the_dialog(app, tmp_path, how, top):
    """Export, then the dialog (its default range, or the reported Min and
    Max typed in), then import: the raw heights come back exactly, the
    int16 extremes included (raw 32767 reports 1599.9512, above the exact
    bound 1599.951171875 in binary64 but the same binary32 value)."""
    from tededit.ui.transfer_dialogs import HeightImportDialog
    from transfer_helpers import Host, collect, drain, make_hub
    doc = _range_map(tmp_path, top)
    assert doc.height_scale == pytest.approx(25 / 512)
    original = doc.heights.copy()
    host = Host()
    hub = make_hub(doc, host)
    found = collect(hub)
    path = tmp_path / "out.png"
    hub.transfer.export_heights("png", str(path))
    drain(host)
    low, high = _status_range(found[-1][1])
    if how == "typed":
        doc.apply_shape(slice(0, 33), slice(0, 33), np.zeros((33, 33), dtype=np.int16), label="Flatten")

    def through_the_dialog(info):
        dialog = HeightImportDialog(info, raster_import.world_bounds(doc.height_scale))
        try:
            if how == "typed":
                for spin, text in ((dialog.hmin, low), (dialog.hmax, high)):
                    spin.lineEdit().setText(text)
                    spin.interpretText()
            values = dialog.values()
            if how == "typed":
                assert (raster_import.world_text(values.hmin), raster_import.world_text(values.hmax)) == (low, high)
            return values
        finally:
            dialog.deleteLater()
    host.answers["height"] = [through_the_dialog]
    hub.transfer.import_heights(str(path))
    drain(host)
    assert np.array_equal(doc.heights, original)


def test_mask_dialog_lists_named_slots_and_known_codes(shape_window, flat_map, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from tededit.grey_images import GreyImage
    from tededit.ui import transfer_dialogs
    window, doc = shape_window, flat_map
    names = list(doc.layer_names)
    names[7] = ""
    doc.layer_names = tuple(names)
    seen = {}

    def exec_(dialog):
        seen["slots"] = [dialog.slot.itemData(i) for i in range(dialog.slot.count())]
        seen["codes"] = [dialog.code.itemData(i) for i in range(dialog.code.count())]
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(transfer_dialogs.MaskImportDialog, "exec", exec_)
    image = GreyImage(np.zeros((4, 4), dtype=np.uint8), 8, "m.png")
    assert window.mask_import_dialog(image) is None
    assert 7 not in seen["slots"] and 6 in seen["slots"] and len(seen["slots"]) == 63
    assert seen["codes"] and set(seen["codes"]) <= set(doc.known_codes)


def test_region_dialog_and_menu(shape_window, flat_map, tmp_path, monkeypatch):
    """The menu entry reaches the dialog through the window's host method;
    each unavailable part is disabled with its reason; a rectangle off
    either grid disables OK."""
    from dataclasses import replace
    from PySide6.QtWidgets import QDialog, QDialogButtonBox
    from tededit import region_import
    from tededit.ui import transfer_dialogs
    from test_region_import import region_map
    window, doc = shape_window, flat_map
    assert "transfer.import_region" in window.shell.reachable()
    source = region_import.read_source(region_map(tmp_path / "s.ted").path, {})
    source = replace(source, errors={**source.errors, "passability": "damaged"}, passability=None)
    seen = {}

    def exec_(dialog):
        seen["enabled"] = {part: box.isEnabled() for part, box in dialog.part_boxes.items()}
        seen["tips"] = {part: box.toolTip() for part, box in dialog.part_boxes.items()}
        ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
        seen["ok"] = ok.isEnabled()
        dialog.target_x.setValue(30)
        seen["off"] = (ok.isEnabled(), dialog.reason.text())
        dialog.target_x.setValue(2)
        dialog.width.setValue(6)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(transfer_dialogs.RegionImportDialog, "exec", exec_)
    target = region_import.target_snapshot(doc, frozenset())
    options = window.region_import_dialog(source, target)
    assert seen["enabled"] == {"heights": True, "textures": True, "passability": False, "objects": True}
    assert "damaged" in seen["tips"]["passability"] and seen["ok"]
    assert seen["off"][0] is False and "outside this map" in seen["off"][1]
    assert options.target[0] == 2 and options.source_rect[2] == 6 and options.passability is False
    assert window.controllers.transfer.remembered["region"]["target"] == options.target


def test_the_window_game_generation_judges_requests(shape_window, flat_map, jobs, tmp_path, monkeypatch):
    """The controller reads the window's game generation: a read delivered
    after the window's game moved on opens no dialog."""
    window = shape_window
    hub = window.controllers
    png = write_png16(tmp_path / "h.png", np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000)
    opened = []
    monkeypatch.setattr(window, "height_import_dialog", lambda info: opened.append(info))
    assert hub.transfer._generation() == window._game_generation
    hub.transfer.import_heights(str(png))
    window._game_generation += 1
    deliver(jobs, "transfer.heights_read")
    assert opened == []


def test_a_modal_opened_from_a_real_delivery(shape_window, flat_map, tmp_path):
    """The window's own task pool and delivery queue: the read's delivery
    opens the real options dialog (a nested event loop), its OK queues the
    plan, and the plan's delivery commits one entry."""
    from PySide6.QtCore import QEventLoop, QTimer
    from tededit.ui.transfer_dialogs import HeightImportDialog
    window, doc = shape_window, flat_map
    png = write_png16(tmp_path / "h.png", np.tile(np.linspace(0, 65535, 33).astype(np.uint16), (33, 1)))
    seen, loop = [], QEventLoop()

    def tick():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, HeightImportDialog) and not seen:
            seen.append(dialog.info.name)
            dialog.hmin.setValue(0.0)
            dialog.hmax.setValue(100.0)
            dialog.accept()
        if doc.history.labels:
            loop.quit()
    timer, limit = QTimer(), QTimer()
    timer.timeout.connect(tick)
    limit.setSingleShot(True)
    limit.timeout.connect(loop.quit)
    timer.start(10)
    limit.start(10000)
    try:
        assert window.controllers.transfer.import_heights(str(png)) is True
        loop.exec()
    finally:
        timer.stop()
        limit.stop()
    assert seen == ["h.png"]
    assert doc.history.labels == (raster_import.HEIGHT_LABEL,)
    assert doc.heights[:, 32].min() == np.rint(100.0 / doc.height_scale)
