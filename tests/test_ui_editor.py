"""Document-backed UI checks using the save suite's synthetic kernel maps."""

import os
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QFileDialog, QMessageBox

from tededit import kernel
from tededit.document import MapDocument, SaveRefused
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

# Reuse the synthetic fixture, including its minimal lighting environment.
from test_document_save import make_map


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, monkeypatch, tmp_path):
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(f"Unexpected dialog: {args[2]}"))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)
    result = MainWindow()
    result.show()
    app.processEvents()
    yield result
    result._detach_document()
    result.close()
    result.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def drag(window, app, start=(5, 5), end=(12, 5)):
    app.processEvents()
    window.view.fit()
    viewport = window.view.viewport()
    first = window.view.mapFromScene(window.view.grid_to_scene(*start))
    last = window.view.mapFromScene(window.view.grid_to_scene(*end))
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=first)
    # A sparse event stream must still leave a continuous quarter-radius path.
    QTest.mouseMove(viewport, last)
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=last)
    app.processEvents()


def open_land(window, make_map):
    doc, raw = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    window.tools_dock.set_tool("Raise")
    window.tools_dock.radius.setValue(45)
    window.tools_dock.strength.setValue(25)
    return window.document, raw


def test_sparse_high_texture_slots_in_legend_and_picker(window, make_map):
    names = [""] * 64
    names[2], names[40], names[63] = "Low", "High", "Last"
    doc, _ = make_map(names=names)
    doc.layers[:] = 40
    doc.layers[0, 0], doc.layers[0, 1] = 3, 63
    window.show_model(doc.to_model())
    window.tools_dock.configure(doc, kernel.known_passability_codes())
    picker = window.tools_dock.texture
    assert [picker.itemData(i) for i in range(picker.count())] == [2, 40, 63]
    assert [picker.itemText(i) for i in range(picker.count())] == ["2: Low", "40: High", "63: Last"]
    assert all(not picker.itemIcon(i).isNull() for i in range(picker.count()))
    picker.setCurrentIndex(picker.findData(40))
    assert picker.currentData() == 40
    legend = window.layers_dock.legend
    labels = [legend.itemAt(i).widget().text() for i in range(legend.count())]
    assert "Texture slots (3 used)" in labels
    assert [text for text in labels if text.split(":")[0].isdigit()] == [
        "2: Low", "3: (unnamed)", "40: High", "63: Last"]


def test_legend_used_count_updates_after_high_slot_paint(window, make_map):
    from tededit import brushes
    from tededit.brushes import Brush
    doc, _ = make_map()
    assert window.open_map(doc.path)
    legend = window.layers_dock.legend
    assert legend.itemAt(0).widget().text() == "Texture slots (16 used)"
    brushes.paint_texture_slot(window.document, Brush(radius=10), (0, 0), 40)
    assert legend.itemAt(0).widget().text() == "Texture slots (17 used)"
    assert window.document.undo()
    assert legend.itemAt(0).widget().text() == "Texture slots (16 used)"


def test_raise_drag_undo_redo_and_save(window, app, make_map, monkeypatch):
    doc, raw = open_land(window, make_map)
    before = doc.heights.copy()
    layers, codes = doc.layers.copy(), doc.passability.copy()
    calls = []
    begin, end = doc.begin_stroke, doc.end_stroke
    def begin_spy(label):
        calls.append(("begin", label))
        return begin(label)
    def end_spy():
        calls.append(("end", None))
        return end()
    monkeypatch.setattr(doc, "begin_stroke", begin_spy)
    monkeypatch.setattr(doc, "end_stroke", end_spy)
    drag(window, app)
    assert calls == [("begin", "Raise"), ("end", None)]
    assert doc.history.labels == ("Raise",)
    changed = doc.heights != before
    assert changed.any()
    allowed = np.zeros_like(changed)
    allowed[3:8, 3:15] = True
    assert not np.any(changed & ~allowed)
    assert np.all(changed[5, 5:13])
    np.testing.assert_array_equal(doc.layers, layers)
    np.testing.assert_array_equal(doc.passability, codes)
    assert "*" in window.windowTitle() and doc.dirty
    assert window.undo_action.text() == "Undo Raise"
    assert window.tools_dock.recompute_lighting.isChecked()
    after = doc.heights.copy()
    QTest.keyClick(window.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    window.flush_chrome()
    np.testing.assert_array_equal(doc.heights, before)
    assert not doc.dirty and "*" not in window.windowTitle()
    assert window.redo_action.text() == "Redo Raise"
    QTest.keyClick(window.view, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    np.testing.assert_array_equal(doc.heights, after)
    QTest.keyClick(window.view, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert doc.path.read_bytes() != raw
    np.testing.assert_array_equal(MapDocument(doc.path).heights, after)
    assert not doc.dirty and "*" not in window.windowTitle()
    message = window.statusBar().currentMessage()
    assert all(text in message for text in ("planes: heights", "cells:", "clamps: 0", "lighting: recomputed", "backup:"))
    backups = list(doc.path.parent.glob("*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == raw


def test_save_refusal_dialog_keeps_dirty(window, app, make_map, monkeypatch):
    doc, raw = open_land(window, make_map)
    drag(window, app)
    messages = []
    def refuse(**kwargs):
        raise SaveRefused("synthetic-gate", "save was refused")
    monkeypatch.setattr(doc, "save", refuse)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args[2]))
    assert not window.save_map()
    assert "synthetic-gate" in messages[0] and "save was refused" in messages[0]
    assert doc.dirty and "*" in window.windowTitle()
    assert doc.path.read_bytes() == raw


@pytest.mark.parametrize("answer", [QMessageBox.StandardButton.Save, QMessageBox.StandardButton.Discard,
                                    QMessageBox.StandardButton.Cancel])
def test_unsaved_prompt_on_open(window, app, make_map, monkeypatch, tmp_path, answer):
    doc, raw = open_land(window, make_map)
    drag(window, app)
    other = tmp_path / "another.ted"
    other.write_bytes(raw)
    questions = []
    def question(*args):
        questions.append(args)
        return answer
    monkeypatch.setattr(QMessageBox, "question", question)
    opened = window.open_map(other)
    assert len(questions) == 1
    assert questions[0][3] == (QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                               | QMessageBox.StandardButton.Cancel)
    if answer == QMessageBox.StandardButton.Cancel:
        assert not opened and window.document is doc and doc.dirty
    else:
        assert opened and window.document.path == other
        assert (doc.path.read_bytes() != raw) == (answer == QMessageBox.StandardButton.Save)
        assert not window.document.dirty


def test_refused_save_aborts_open_and_close(window, app, make_map, monkeypatch, tmp_path):
    doc, raw = open_land(window, make_map)
    drag(window, app)
    other = tmp_path / "another.ted"
    other.write_bytes(raw)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    def refuse(**kwargs):
        raise SaveRefused("gate", "refused")
    monkeypatch.setattr(doc, "save", refuse)
    assert not window.open_map(other)
    assert not window.close()
    assert window.document is doc and doc.dirty


def test_incremental_rasters_match_full_refresh(window, app, make_map):
    doc, raw = open_land(window, make_map)
    untouched = {key: value.copy() for key, value in window._rasters.items()}
    drag(window, app)
    np.testing.assert_array_equal(window._rasters["height"][:2], untouched["height"][:2])
    for key in ("light", "texture", "passability"):
        np.testing.assert_array_equal(window._rasters[key], untouched[key])
    expected = MainWindow()
    expected.show_model(doc.to_model())
    for key in expected._rasters:
        np.testing.assert_array_equal(window._rasters[key], expected._rasters[key])
    assert window.view._raster.pixmap().toImage() == expected.view._raster.pixmap().toImage()
    expected.close()


@pytest.mark.parametrize("tool", ["Lower", "Smooth", "Flatten", "Set height", "Noise",
                                 "Paint texture", "Paint passability"])
def test_tool_options_and_one_drag_history(window, app, make_map, tool):
    doc, raw = open_land(window, make_map)
    window.tools_dock.set_tool(tool)
    window.tools_dock.target.setValue(10)
    window.tools_dock.seed.setValue(123)
    window.tools_dock.texture.setCurrentIndex(3)
    window.tools_dock.passability.setCurrentIndex(4)
    codes = {window.tools_dock.passability.itemData(i) for i in range(window.tools_dock.passability.count())}
    assert codes == doc.known_codes and 4 not in codes
    before = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}
    drag(window, app)
    plane = "layers" if tool == "Paint texture" else "passability" if tool == "Paint passability" else "heights"
    assert not np.array_equal(getattr(doc, plane), before[plane])
    assert doc.history.labels == (tool,)
    window.undo()
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(doc, name), values)


def test_save_as_uses_source_bytes_and_preserves_original(window, app, make_map, monkeypatch, tmp_path):
    doc, raw = open_land(window, make_map)
    drag(window, app)
    target = tmp_path / "copy.ted"
    target.write_bytes(b"previous target")
    original = doc.path
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
    assert window.save_as()
    assert doc.path == target and not doc.dirty and "copy.ted" in window.windowTitle()
    assert original.read_bytes() == raw
    np.testing.assert_array_equal(MapDocument(target).heights, doc.heights)
    backups = list(tmp_path.glob("copy.ted.*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == b"previous target"


def test_space_terrain_disabled_with_and_without_heightfield(window, make_map, tmp_path):
    doc, raw = make_map(kind=2)
    assert window.open_map(doc.path)
    assert not window.document.editable and window.save_action.isEnabled()
    assert not window.tools_dock.buttons["Raise"].isEnabled()
    from test_document_save import fx
    path = tmp_path / "space.ted"
    path.write_bytes(fx.land_map(kind=2, grid=b""))
    assert window.open_map(path)
    assert window.document.heights is None
    assert "Space map" in window.layers_dock.notice.text()
    assert window.view._brush is None


def test_brush_outline_radius_shortcuts_and_pan(window, app, make_map):
    doc, raw = open_land(window, make_map)
    before = doc.heights.copy()
    view = window.view
    app.processEvents()
    view.fit()
    position = view.mapFromScene(view.grid_to_scene(5, 5))
    QTest.mouseMove(view.viewport(), position)
    assert view._outline.isVisible()
    assert abs(view._outline.path().boundingRect().width() - 4.5) < 0.001
    window.tools_dock.shape.setCurrentText("square")
    assert view._outline.path().elementCount() == 5
    old_radius = window.tools_dock.radius.value()
    QTest.keyClick(view, Qt.Key.Key_BracketRight)
    assert window.tools_dock.radius.value() > old_radius
    QTest.keyClick(view, Qt.Key.Key_BracketLeft)
    assert abs(window.tools_dock.radius.value() - old_radius) < 0.01
    from PySide6.QtCore import QPoint
    for button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
        old = view.mapToScene(position)
        QTest.mousePress(view.viewport(), button, pos=position)
        QTest.mouseMove(view.viewport(), position + QPoint(30, 20))
        QTest.mouseRelease(view.viewport(), button, pos=position + QPoint(30, 20))
        assert view.mapToScene(position).x() < old.x()
    np.testing.assert_array_equal(doc.heights, before)
    assert not doc.dirty


def test_high_iy_is_drawn_above_and_brush_click_edits_that_cell(window, app, make_map):
    from tededit.raster import layer_rgba
    names = [""] * 64
    names[0], names[40], names[63] = "Base", "Top", "Paint"
    document, _ = make_map(14, 14, names=names)
    document.layers[:] = 0
    document.layers[10, 5] = 40
    window.show_document(document)
    window.tools_dock.set_tool("Paint texture")
    window.tools_dock.radius.setValue(5)
    picker = window.tools_dock.texture
    picker.setCurrentIndex(picker.findData(63))
    for key in ("height", "light", "passability", "objects"):
        window.layers_dock.checkboxes[key].setChecked(False)
    window.layers_dock.sliders["texture"].setValue(100)
    app.processEvents()
    view = window.view
    view.fit()
    high = view.mapFromScene(view.grid_to_scene(5, 10))
    low = view.mapFromScene(view.grid_to_scene(5, 3))
    assert high.y() < low.y()
    image = view._raster.pixmap().toImage()
    assert image.pixelColor(5, 3).getRgb() == tuple(map(int, layer_rgba([[40]])[0, 0]))
    QTest.mouseMove(view.viewport(), high)
    assert abs(view._outline.pos().y() + 10) < 0.1
    assert "grid 5 10" in window.statusBar().findChild(QLabel, "classicContextPane").toolTip()   # Legacy's context pane
    before = document.layers.copy()
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=high)
    assert document.layers[10, 5] == 63
    changed = np.argwhere(document.layers != before)
    np.testing.assert_array_equal(changed, [[10, 5]])
    assert view._raster.pixmap().toImage().pixelColor(5, 3).getRgb() == tuple(map(int, layer_rgba([[63]])[0, 0]))


@pytest.mark.parametrize("answer", [QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Cancel])
def test_revert_reloads_saved_bytes(window, app, make_map, monkeypatch, answer):
    assert not window.revert_action.isEnabled()
    doc, raw = open_land(window, make_map)
    assert not window.revert_action.isEnabled()
    assert window.revert_action.shortcut().toString() == "Ctrl+R"
    tool = window.tools_dock.tool
    drag(window, app)
    assert doc.dirty
    assert window.revert_action.isEnabled()
    questions = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args: questions.append(args) or answer)
    reverted = window.revert_map()
    assert len(questions) == 1 and doc.path.read_bytes() == raw
    if answer == QMessageBox.StandardButton.Cancel:
        assert not reverted and window.document is doc and doc.dirty
        return
    assert reverted and window.document is not doc and not window.document.dirty
    assert window.document.path == doc.path and not window.document.history.can_undo
    assert np.array_equal(window.document.heights, MapDocument.open(doc.path).heights)
    assert window.tools_dock.tool == tool
    questions.clear()
    assert window.revert_map() and not questions


def test_the_heap_freezes_once_edits_settle_and_thaws_on_open_and_close(window, make_map, app, monkeypatch):
    import gc
    from tededit import collector
    monkeypatch.setattr(collector, "freezing", True)   # the offscreen session turns it off
    monkeypatch.setattr(collector, "SWEEP_MS", 300)
    collector.release()
    # Interpreter startup can leave a few hundred objects frozen; a settled
    # heap is far larger.
    frozen = lambda: gc.get_freeze_count() > 10000   # noqa: E731
    try:
        doc, raw = open_land(window, make_map)
        # The open froze the startup heap (collector.opening), so its own
        # collections skip it; its settle still sweeps first.
        assert window._settle_timer.isActive() and frozen()
        assert window._settle_timer.interval() == collector.SWEEP_MS   # the first settle sweeps
        QTest.qWait(window._settle_timer.interval() + 100)
        assert frozen()
        drag(window, app)
        assert window._settle_timer.isActive()   # an edit restarts the wait
        assert window._settle_timer.interval() == collector.SETTLE_MS
        other, _ = make_map(9, 9)
        window.document.undo()
        old = window.document.original_bytes
        kernel.parse_readonly(old)
        assert window.open_map(other.path)
        # The open keeps the heap frozen and makes the next settle a sweep;
        # the closed map's cached trees go at once.
        assert frozen() and window._settle_timer.interval() == collector.SWEEP_MS
        assert all(raw is not old for raw, _ in kernel._readonly_parse_cache.values())
        QTest.qWait(window._settle_timer.interval() + 100)
        assert frozen() and collector.delay_ms() == collector.SETTLE_MS
        window.close()
        assert not frozen() and not window._settle_timer.isActive()
    finally:
        collector.release()


@pytest.fixture
def sweeps(monkeypatch):
    """The collector's policy on (the offscreen session turns it off), with
    short waits; yields the list each sweep appends to."""
    from tededit import collector
    monkeypatch.setattr(collector, "freezing", True)
    monkeypatch.setattr(collector, "SWEEP_MS", 50)
    monkeypatch.setattr(collector, "SWEEP_EVERY", 2)
    monkeypatch.setattr(collector, "IDLE_SWEEP_MS", 150)
    swept = []
    sweep = collector._sweep
    monkeypatch.setattr(collector, "_sweep", lambda: (swept.append(1), sweep())[1])
    collector.release()
    yield swept
    collector.release()


def test_the_periodic_sweep_waits_for_a_long_idle_or_deactivation(window, make_map, app, monkeypatch, sweeps):
    """RT1: the sweep due every SWEEP_EVERY settles no longer runs on a
    settle (2 s after an edit); it waits for IDLE_SWEEP_MS with no edit, no
    pointer, wheel or key event and no held button or open stroke, or for
    the window to lose activation. A completed click, a pointer that moves
    away and back and a key press each count as input. The input filter is
    installed only while a wait is watched and leaves at the first input."""
    from PySide6.QtCore import QPoint
    from tededit import collector
    open_land(window, make_map)
    QTest.qWait(150)
    assert len(sweeps) == 1                         # the opening sweep is unchanged
    window._settled()
    window._settled()                               # SWEEP_EVERY more: due, not run
    assert collector.sweep_due() and len(sweeps) == 1
    assert window._idle_sweep_timer.isActive()
    assert window._input_watch.installed
    drag(window, app)                               # an edit cancels the idle wait
    assert not window._idle_sweep_timer.isActive() and window._settle_timer.isActive()
    assert not window._input_watch.installed
    QTest.qWait(window._settle_timer.interval() + 50)
    assert len(sweeps) == 1 and window._idle_sweep_timer.isActive()   # the settle re-armed it
    bar = window.statusBar()
    origin = QPoint(4, 4)
    QTest.mouseMove(bar, origin)
    window._arm_idle_sweep()
    for activity in (lambda: QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=origin),
                     lambda: (QTest.mouseMove(bar, QPoint(40, 6)), QTest.mouseMove(bar, origin)),
                     lambda: QTest.keyClick(bar, Qt.Key.Key_Shift)):
        assert window._input_watch.installed
        activity()
        assert not window._input_watch.installed   # gone at the first input event
        window._idle_sweep()                        # the wait ends: input since, so it waits again
        assert len(sweeps) == 1 and window._idle_sweep_timer.isActive()
    QTest.qWait(collector.IDLE_SWEEP_MS + 100)      # still and quiet: the sweep runs
    assert len(sweeps) == 2 and not collector.sweep_due() and not window._input_watch.installed
    window._settled()
    window._settled()
    assert collector.sweep_due()
    monkeypatch.setattr(window, "isActiveWindow", lambda: False)
    window.document.begin_stroke("Held")            # never under an open gesture
    window.changeEvent(QEvent(QEvent.Type.ActivationChange))
    assert len(sweeps) == 2
    window.document.end_stroke()
    window.changeEvent(QEvent(QEvent.Type.ActivationChange))
    assert len(sweeps) == 3 and not collector.sweep_due()
    assert not window._idle_sweep_timer.isActive()
