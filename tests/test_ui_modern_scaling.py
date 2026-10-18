"""Keyboard reachability and logical minimum geometry in fresh DPI processes."""
import os
import subprocess
import sys

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QTextLayout
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QApplication,
                              QComboBox, QGroupBox, QLineEdit, QScrollBar, QSlider,
                              QStyle, QStyleOptionGroupBox, QWidget)

from tededit.tools.ui_font import FontUnavailable, real_ui_font
from tededit.ui.theme.widgets import SegmentedControl, ToggleSwitch, ValueSlider

from editing_helpers import app, fake_3d, make_window, settings_map, land_map  # noqa: F401
from test_ui_interface_switch import switch

SCALES = ("1", "1.25", "1.5", "2")


def required_editors(shell, tool):
    """Enumerate editors by role, independently of their current focus policy."""
    types = (QAbstractButton, QLineEdit, QAbstractSpinBox, QComboBox, QSlider,
             ValueSlider, SegmentedControl, ToggleSwitch)
    roots = (shell.context_bar, shell.right_panel.pages[tool.lower()][0],
             shell.right_panel.pin_button)
    return {w for root in roots for w in (root, *root.findChildren(QWidget))
            if isinstance(w, types) and w.isVisibleTo(root) and w.isEnabled()
            and w.window() is root.window()}


def editor_name(widget):
    return (f"{type(widget).__name__} "
            f"{widget.objectName() or widget.accessibleName() or getattr(widget, 'text', lambda: '')()!r}")


def keyboard_targets(editors):
    """Check each editor's keyboard contract before collecting traversal targets."""
    targets, errors = set(), []
    for editor in editors:
        # These composites intentionally leave focus on their documented inner
        # editor. Their other interactive children are enumerated separately.
        delegate = (editor.draft_focus_widget()
                    if isinstance(editor, (ValueSlider, SegmentedControl)) else editor)
        while delegate.focusProxy() is not None:
            delegate = delegate.focusProxy()
        if not (delegate.isVisible() and delegate.isEnabled() and delegate.focusPolicy() & Qt.TabFocus):
            errors.append(f"{editor_name(editor)} -> {editor_name(delegate)} lacks keyboard access (TabFocus)")
        targets.add(delegate)
    assert not errors, "\n".join(sorted(errors))
    assert targets
    return targets


@pytest.mark.parametrize("tool", ("Height", "Texture", "Passability", "Water"))
@pytest.mark.parametrize("backward", (False, True), ids=("Tab", "ShiftTab"))
def test_keyboard_reaches_controls_from_viewport(make_window, land_map, app, tool, backward):
    window = make_window(); window.show_document(land_map)
    assert switch(window, app, "modern")[0]
    shell = window.shell; shell.activate_entry(tool); app.processEvents()
    bar, panel = shell.context_bar, shell.right_panel
    bar.more.click(); shell.hint.close_hint(); app.processEvents()
    editors = required_editors(shell, tool)
    assert panel.pin_button in editors
    targets = keyboard_targets(editors)
    viewport = window.terrain_view
    viewport.setFocusPolicy(Qt.StrongFocus)
    window.activateWindow(); viewport.setFocus(); app.processEvents()
    assert QApplication.focusWidget() is viewport
    reached = set()
    trail = []
    visited = set()
    for _ in range(2 * len(window.findChildren(QWidget))):
        focus = QApplication.focusWidget()
        trail.append((type(focus).__name__, focus.objectName() if focus else ""))
        if focus in targets:
            reached.add(focus)
        if targets <= reached:
            break
        if focus in visited:
            break
        visited.add(focus)
        QTest.keyClick(focus or viewport, Qt.Key_Tab,
                       Qt.ShiftModifier if backward else Qt.NoModifier)
        app.processEvents()
    assert targets <= reached, ([(w.objectName(), type(w).__name__, getattr(w, "text", lambda: "")(),
                                  w.parentWidget().objectName()) for w in targets-reached], repr(trail))


def test_keyboard_coverage_rejects_no_focus(make_window, land_map, app):
    window = make_window(); window.show_document(land_map)
    assert switch(window, app, "modern")[0]
    shell = window.shell; shell.activate_entry("Height")
    shell.context_bar.more.click(); shell.hint.close_hint(); app.processEvents()
    keyboard_targets(required_editors(shell, "Height"))
    button = shell.right_panel.pin_button
    button.setFocusPolicy(Qt.NoFocus)
    editors = required_editors(shell, "Height")
    assert button in editors
    with pytest.raises(AssertionError, match="Pin Tool Details.*lacks keyboard access"):
        keyboard_targets(editors)


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
def test_palette_reaches_every_delivered_command(make_window, land_map, app, shell_name):
    window = make_window(); window.show_document(land_map)
    if shell_name == "modern":
        assert switch(window, app, "modern")[0]
    registry = window.controllers.registry
    prefixes = ("height.", "texture.", "passability.", "water.", "camera.", "view.",
                "palette.", "hints.", "rail.", "materials.")
    registry.run("palette.open")
    palette = window.command_palette
    for cid, (_controller, command) in registry.commands():
        if cid.startswith(prefixes):
            palette.query.setText(command.label.replace("&", ""))
            entries = [palette.results.item(i).data(Qt.UserRole) for i in range(palette.results.count())]
            row = next((i for i, entry in enumerate(entries) if entry.id == cid), None)
            assert row is not None, cid
            for _ in range(row):
                QTest.keyClick(palette.query, Qt.Key_Down)
            assert palette.results.currentItem().data(Qt.UserRole).id == cid
    palette.close()


def test_deferred_masks_and_thumbnails(make_window, land_map, app):
    window = make_window(); window.show_document(land_map)
    legacy = window.shell.reachable()
    assert {"texture.slot", "texture.layer_material", "objects.properties"} <= legacy
    assert switch(window, app, "modern")[0]
    shell = window.shell
    for tool in ("Height", "Texture"):
        shell.activate_entry(tool)
        controller = getattr(window.controllers, tool.lower())
        shape = window.controllers.registry.setting(tool.lower()+".shape")[1]
        assert {choice.value for choice in shape.choice_list(controller)} == {"circle", "square"}
    swatches = shell.context_bar.controls["texture.slot"]
    assert swatches.accessibleName() == "Texture slot"
    shell.context_bar.more.click(); shell.hint.close_hint(); app.processEvents()
    swatches = shell.right_panel.controls["texture.slot"]
    assert land_map.layer_names[2] in swatches.buttons[2].toolTip()
    before = land_map.preview_bytes, land_map.history.labels
    QTest.mouseClick(swatches.buttons[2], Qt.LeftButton)
    assert window.controllers.texture.get("slot") == 2
    assert (land_map.preview_bytes, land_map.history.labels) == before
    assert not any("thumbnail" in w.objectName().lower() for w in shell.root.findChildren(QWidget))
    assert shell.deferred()["objects.properties"]
    shell.activate_entry("Objects")
    assert shell.legacy_button.isVisibleTo(shell.context_bar) and "Legacy" in shell.message_text()
    shell.legacy_button.click(); app.processEvents()
    assert window.shell.name == "legacy"


@pytest.mark.parametrize("scale", SCALES)
def test_minimum_window_at_every_scaling(scale, tmp_path):
    env = dict(os.environ, QT_SCALE_FACTOR=scale, TEDEDIT_SCALING_CHILD="1", PYTHONIOENCODING="utf-8")
    # Windows Python 3.12's mode 0700 removes inherited sandbox access. The
    # subprocess owns only temporary fixture data, so keep inherited ACLs.
    bootstrap = ("import os,pytest,sys; original=os.mkdir; "
                 "os.mkdir=lambda path,mode=511,**kw: original(path,511,**kw); "
                 "raise SystemExit(pytest.main(sys.argv[1:]))")
    result = subprocess.run([sys.executable, "-c", bootstrap, "-q", "-rs", "-p", "no:cacheprovider",
        __file__+"::test_minimum_window_child", "--basetemp", str(tmp_path / "dpi")],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if result.returncode == 0 and "FONT_UNAVAILABLE:" in result.stdout:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 0, result.stdout+result.stderr


@pytest.fixture
def layout_font():
    try:
        with real_ui_font() as font:
            yield font
    except FontUnavailable as exc:
        pytest.skip(str(exc))


def details_layout_errors(shell, tool):
    panel = shell.right_panel
    viewport = panel.scroll.viewport()
    page = panel.pages[tool.lower()][0]
    errors = []
    horizontal = panel.scroll.horizontalScrollBar()
    if horizontal.isVisible() or horizontal.maximum() != 0:
        errors.append(f"{tool}: horizontal scrollbar maximum={horizontal.maximum()}")
    for widget in (page, *page.findChildren(QWidget)):
        if not widget.isVisibleTo(page) or widget.window() is not page.window():
            continue
        left = widget.mapTo(viewport, QPoint()).x()
        right = left + widget.width()
        if left < 0 or right > viewport.width():
            errors.append(f"{tool}: {widget.objectName() or type(widget).__name__} "
                          f"x={left}..{right}, viewport width={viewport.width()}")
    for group in page.findChildren(QGroupBox):
        option = QStyleOptionGroupBox()
        group.initStyleOption(option)
        title = group.style().subControlRect(QStyle.CC_GroupBox, option,
                                             QStyle.SC_GroupBoxLabel, group)
        frame = group.style().subControlRect(QStyle.CC_GroupBox, option,
                                             QStyle.SC_GroupBoxFrame, group)
        metrics = group.fontMetrics()
        if (title.height() < metrics.height() or
                title.width() < metrics.horizontalAdvance(group.title()) or
                not group.rect().contains(title) or title.bottom() >= frame.top()):
            errors.append(f"{tool}: title {group.title()!r} rect={title.getRect()}, "
                          f"text={metrics.horizontalAdvance(group.title())}x{metrics.height()}, "
                          f"frame top={frame.top()}")
    strip = shell.key_hint_strip
    # At the minimum viewport width two readable lines are acceptable.
    maximum_height = 2 * strip.label.fontMetrics().lineSpacing() + 8
    if strip.height() > maximum_height:
        errors.append(f"{tool}: key hints height={strip.height()}, maximum={maximum_height}")
    return errors


def readable_control_errors(root):
    errors = []
    for control in root.findChildren(ValueSlider):
        if not control.isVisibleTo(root):
            continue
        field = control.inner
        if (not control.rect().contains(field.geometry()) or
                not control.rect().contains(control.slider.geometry()) or
                field.geometry().intersects(control.slider.geometry())):
            errors.append(f"{control.objectName()}: value field and slider overlap or escape the control")
        # SE_LineEditContents includes the effective style's frame and padding;
        # QLineEdit also reserves two pixels per side for its text/cursor.
        from PySide6.QtWidgets import QStyleOptionFrame
        option = QStyleOptionFrame()
        field.initStyleOption(option)
        content = field.style().subElementRect(QStyle.SE_LineEditContents, option, field)
        margins = field.textMargins()
        available = content.width() - margins.left() - margins.right() - 4
        for text in (field.text(), f"{control.minimum:.{control.decimals}f}",
                     f"{control.maximum:.{control.decimals}f}"):
            required = field.fontMetrics().horizontalAdvance(text)
            if available < required:
                errors.append(f"{control.objectName()}: value {text!r}, field width={field.width()}, "
                              f"text space={available}, required={required}")
    segments = [c for c in root.findChildren(SegmentedControl) if c.isVisibleTo(root)]
    text_widgets = [b for c in segments for b in c.buttons]
    if hasattr(root, "more"):
        text_widgets.append(root.more)
    for widget in text_widgets:
        if not widget.isVisibleTo(root):
            continue
        # QTextLayout resolves Qt's effective fallback fonts. A zero glyph index
        # is the missing-glyph box even if the primary QFont lacks the character.
        text = widget.text()
        layout = QTextLayout(text, widget.font())
        layout.beginLayout()
        layout.createLine()
        layout.endLayout()
        if any(0 in run.glyphIndexes() for run in layout.glyphRuns()):
            errors.append(f"{widget.objectName() or type(widget).__name__}: missing glyph in {text!r}")
    for control in segments:
        if control.objectName() == "height.operation":
            rows = {button.y() for button in control.buttons}
            if len(rows) > 3:
                errors.append(f"height.operation: {len(rows)} rows; expected a compact grid")
        for button in control.buttons:
            if not control.rect().contains(button.geometry()):
                errors.append(f"{control.objectName()}: segment {button.text()!r} escapes the control")
            required = button.fontMetrics().horizontalAdvance(button.text()) + 20
            if button.width() < required:
                errors.append(f"{control.objectName()}: clipped segment {button.text()!r}")
    return errors


@pytest.mark.skipif(os.environ.get("TEDEDIT_SCALING_CHILD") != "1", reason="run by fresh DPI subprocess")
@pytest.mark.parametrize("size", ((1024, 768), (1280, 800), (1280, 684)))
def test_minimum_window_child(layout_font, make_window, land_map, app, size):
    window = make_window(); window.show_document(land_map)
    assert switch(window, app, "modern")[0]
    if size[1] < 768:
        # The clamped minimum on a 1280 x 720 logical screen (1920 x 1080 at
        # 150%, 2560 x 1440 at 200%) less the taskbar; offscreen's screen
        # is 800 x 800, so apply it as modern_minimum would there.
        window.setMinimumSize(*size)
    window.resize(*size); app.processEvents()
    assert (window.width(), window.height()) == size
    assert window.font().family() == layout_font.family()
    assert window.devicePixelRatioF() == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))
    shell = window.shell
    errors = []
    for tool in ("Height", "Texture", "Passability", "Water"):
        shell.right_panel.pin(False); shell.activate_entry(tool)
        app.processEvents(); shell.context_bar._overflow(); app.processEvents()
        bar, panel = shell.context_bar, shell.right_panel
        if tool in ("Height", "Texture", "Passability"):
            assert bar.controls[tool.lower()+".radius"].isVisibleTo(bar)
        errors.extend(readable_control_errors(bar))
        # Combo popup item views own dormant scrollbars; they do not scroll
        # the bar. No scrollbar may appear on the bar's actual window.
        assert not [w for w in bar.findChildren(QScrollBar) if w.window() is bar.window()]
        for widget in bar.findChildren(QWidget):
            if widget.isVisibleTo(bar) and not widget.isWindow():
                assert widget.mapTo(bar, QPoint(widget.width(), 0)).x() <= bar.width(), widget.objectName()
        hidden = {key for key, holder in bar.pages[tool.lower()][2] if holder.isHidden()}
        assert {a.objectName() for a in bar.more_menu.actions()} == hidden
        if size[0] == 1024 and tool in ("Height", "Texture"):
            assert hidden
        bar.more.click(); panel.pin_button.click(); app.processEvents()
        assert panel.pinned and panel.has_details_focus()
        assert panel.pin_button.text() == "Unpin Tool Details"
        panel.scroll.verticalScrollBar().setValue(0)
        groups = panel.pages[tool.lower()][0].findChildren(QGroupBox)
        assert groups
        top = groups[0].mapTo(panel.scroll.viewport(), QPoint()).y()
        assert 0 <= top < panel.scroll.viewport().height()
        errors.extend(details_layout_errors(shell, tool))
        errors.extend(readable_control_errors(panel.pages[tool.lower()][0]))
    panel.focus_details("height")
    for width in (200, 420, 296):
        panel.setFixedWidth(width)
        for _ in range(3):
            app.processEvents()
        errors.extend(details_layout_errors(shell, "Height"))
        errors.extend(readable_control_errors(panel.pages["height"][0]))
    assert not errors, "\n".join(errors)


def test_rail_tooltips_include_registered_keys(make_window, app):
    window = make_window()
    assert switch(window, app, "modern")[0]
    for key, name in zip("1234567890", window.shell.RAIL):
        button = window.shell.rail_buttons[name]
        assert button.key == key
        assert button.toolTip() == f"{name} ({key})"
        assert window.controllers.registry.command(f"rail.{key}")[1].label == name
