"""The import dialogs' number boxes:
every box crossed with every way of entering text and every way of
finishing. Text that is not a complete in-range number is never accepted
and changes nothing; a value reached by stepping is accepted as shown.
Real typing, pasting, keys, wheel and clicks on the real dialogs."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QFocusEvent, QWheelEvent
from PySide6.QtCore import QLocale
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox

from tededit import grey_images, kernel, raster_import
from tededit.ui.transfer_dialogs import HeightImportDialog, MaskImportDialog, RegionImportDialog
from editing_helpers import app, fake_provider, make_editable_map  # noqa: F401
from test_region_import import _full_source, region_map
from transfer_helpers import Host, drain, make_hub, state, write_png16

RAMP = np.tile(np.linspace(0, 65535, 33).astype(np.uint16), (33, 1))
TOP = float(np.float32(32767 * 25 / 512))
BOTTOM = -1600.0


def replace_text(box, text, paste=False):
    """Select the box's text and type (or paste) ``text`` over it."""
    edit = box.lineEdit()
    QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    if paste:
        QApplication.clipboard().setText(text)
        QTest.keyClick(edit, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    else:
        QTest.keyClicks(edit, text)


def step(box, direction, how):
    sign = 1 if direction == "up" else -1
    if how == "keys":
        QTest.keyClick(box, Qt.Key.Key_Up if sign > 0 else Qt.Key.Key_Down)
    else:
        centre = QPoint(box.width() // 2, box.height() // 2)
        event = QWheelEvent(QPointF(centre), QPointF(box.mapToGlobal(centre)), QPoint(0, 0), QPoint(0, 120 * sign),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase,
                            False)
        QApplication.sendEvent(box, event)


def finish(dialog, box, how):
    """End as a user would: click OK, leave the box then click OK, or press Enter."""
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    if how == "enter":
        QTest.keyClick(box, Qt.Key.Key_Return)
    else:
        if how == "focus":
            QApplication.sendEvent(box, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason))
        QTest.mouseClick(ok, Qt.MouseButton.LeftButton)
    return dialog.result() == QDialog.DialogCode.Accepted


# box name -> (dialog, attribute, texts that are not values, (start text, direction, value reached))
BOXES = {
    "height min": ("height", "hmin", ("-2000", "1e", "-"), ("-1700", "up", BOTTOM)),
    "height max": ("height", "hmax", ("1600", "1e-", "."), ("1700", "down", TOP)),
    "r16 width": ("r16", "width", ("-2", "99999", "-"), ("16385", "down", 16384)),
    "threshold": ("mask", "threshold", ("150", "-5", "1e"), ("101", "down", 100.0)),
    "source x": ("region", "x", ("-2", "999", "-"), ("-1", "up", 0)),
    "source y": ("region", "y", ("-2", "999", "-"), ("-1", "up", 0)),
    "width": ("region", "width", ("-2", "999", "-"), ("34", "down", 33)),
    "height": ("region", "height", ("-2", "999", "-"), ("34", "down", 33)),
    "target x": ("region", "target_x", ("-2", "999", "-"), ("-1", "up", 0)),
    "target y": ("region", "target_y", ("-2", "999", "-"), ("-1", "up", 0)),
}
FINISHES = ("ok", "focus", "enter")


def run_import(tmp_path, kind, act, how):
    """Run ``kind``'s import with the real dialog, ``act`` on it and ``how``
    to finish. Returns (accepted, the options or None, the document state
    before, after)."""
    seen = []

    def answer_with(make):
        def answer(argument):
            dialog = make(argument)
            dialog.show()
            try:
                box = act(dialog)
                accepted = finish(dialog, box, how)
                seen.append((accepted, dialog.values() if accepted else None))
                return seen[-1][1]
            finally:
                dialog.close()
                dialog.deleteLater()
        return answer

    if kind == "region":
        source = _full_source(tmp_path).path
        doc = region_map(tmp_path / "t.ted")
        host = Host()
        hub = make_hub(doc, host)
        hub.objects.provider = fake_provider(doc)
        host.answers["region"] = [answer_with(lambda pair: RegionImportDialog(*pair))]
        hub.prompts.answers.append("Skip")
        before = state(doc)
        hub.transfer.import_region(str(source))
    else:
        doc = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))
        host = Host()
        hub = make_hub(doc, host)
        before = state(doc)
        if kind == "mask":
            code = [c for c in sorted(kernel.known_passability_codes()) if c != 1][0]
            host.answers["mask"] = [answer_with(lambda image: MaskImportDialog(
                image, [(0, "0")], [(code, str(code))], {"passability": code}, {"plane": "passability"}))]
            hub.transfer.import_mask(str(write_png16(tmp_path / "m.png", RAMP)))
        else:
            bounds = raster_import.world_bounds(doc.height_scale)
            host.answers["height"] = [answer_with(lambda info: HeightImportDialog(info, bounds))]
            if kind == "r16":
                path = tmp_path / "h.r16"
                path.write_bytes(grey_images.encode_r16(np.tile(np.arange(16384, dtype=np.uint16), (2, 1))))
            else:
                path = write_png16(tmp_path / "h.png", RAMP)
            hub.transfer.import_heights(str(path))
    drain(host)
    assert len(seen) == 1, "the dialog was not reached"
    return seen[0][0], seen[0][1], before, state(doc)


def _option(options, kind, attribute):
    if kind == "region":
        names = ("x", "y", "width", "height", "target_x", "target_y")
        return (*options.source_rect, *options.target)[names.index(attribute)]
    return getattr(options, {"width": "r16_width"}.get(attribute, attribute))


INVALID = [(box, text, path, how) for box, spec in BOXES.items() for text in spec[2]
           for path in ("type", "paste") for how in FINISHES]


@pytest.mark.parametrize("box, text, path, how", INVALID)
def test_text_that_is_not_a_value_is_never_accepted(app, tmp_path, box, text, path, how):
    kind, attribute, _texts, _step = BOXES[box]

    def act(dialog):
        widget = getattr(dialog, attribute)
        replace_text(widget, text, paste=path == "paste")
        assert widget.lineEdit().text() == text          # kept as typed, never shortened
        return widget
    accepted, _options, before, after = run_import(tmp_path, kind, act, how)
    assert accepted is False and after == before


STEPPED = [(box, path, how) for box in BOXES for path in ("keys", "wheel") for how in FINISHES]


@pytest.mark.parametrize("box, path, how", STEPPED)
def test_a_value_reached_by_stepping_is_accepted(app, tmp_path, box, path, how):
    kind, attribute, _texts, (start, direction, reached) = BOXES[box]

    def act(dialog):
        widget = getattr(dialog, attribute)
        replace_text(widget, start)
        step(widget, direction, path)
        return widget
    accepted, options, _before, _after = run_import(tmp_path, kind, act, how)
    assert accepted is True and _option(options, kind, attribute) == reached


@pytest.mark.parametrize("locale", [QLocale.Language.German, QLocale.Language.French])
def test_dot_decimals_whatever_the_locale(app, tmp_path, locale):
    old = QLocale()
    QLocale.setDefault(QLocale(locale))
    try:
        def act(dialog):
            replace_text(dialog.threshold, "50.5")
            return dialog.threshold
        accepted, options, _before, _after = run_import(tmp_path, "mask", act, "ok")
    finally:
        QLocale.setDefault(old)
    assert accepted is True and options.threshold == 50.5


def test_height_text_that_is_a_value_imports_it(app, tmp_path):
    def act(dialog):
        replace_text(dialog.hmax, "100")
        return dialog.hmax
    accepted, options, before, after = run_import(tmp_path, "height", act, "focus")
    assert accepted is True and options.hmax == 100.0 and after != before
