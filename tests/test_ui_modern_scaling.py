"""Keyboard reachability and logical minimum geometry in fresh DPI processes."""
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QFont, QTextLayout
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QApplication,
                              QComboBox, QGroupBox, QLabel, QLineEdit, QScrollArea, QScrollBar, QSlider,
                              QStyle, QStyleOptionGroupBox, QWidget)

from tededit.tools.ui_font import FontUnavailable, real_ui_font
from tededit.controllers.objects import ObjectsController
from tededit.controllers.terrain import HeightController
from tededit.document import MapDocument
from tededit.ui.asset_browser import BROWSER_EXPANDED_HEIGHT_PX
from tededit.ui.gameplay_panel import GameplayPanel
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.context_bar import ContextBar
from tededit.ui.shells.modern import ModernShell
from tededit.ui.shells.right_panel import RightPanel
from tededit.ui.theme.tokens import RADII
from tededit.ui.theme.widgets import RailButton, SegmentedControl, ToggleSwitch, ValueSlider

from editing_helpers import app, fake_3d, make_window, settings_map, land_map  # noqa: F401
from editing_helpers import object_map, fake_provider
from test_ui_shells import FakeTerrainView
from test_ui_interface_switch import switch

SCALES = ("1", "1.25", "1.5", "2")
GAMEPLAY_PANEL_WIDTH_PX = 296
DETAILS_DEFAULT_WIDTH_PX = 296
DETAILS_MINIMUM_WIDTH_PX = 200
DETAILS_ALIGNMENT_TOLERANCE_PX = 1
SHORT_GAMEPLAY_PANEL_HEIGHT_PX = 620
TALL_GAMEPLAY_PANEL_HEIGHT_PX = 760


def test_context_ranks_by_operation(modern_objects: MainWindow, app: QApplication) -> None:
    window: MainWindow = modern_objects
    shell: ModernShell = window.shell
    bar: ContextBar = shell.context_bar
    height: HeightController = window.controllers.height
    objects: ObjectsController = window.controllers.objects
    assert shell.activate_entry("Height")
    assert height.set("operation", "Raise")
    app.processEvents()
    assert bar._ranked_keys()[:3] == ("height.operation", "height.radius", "height.strength")
    assert height.set("operation", "Lower")
    app.processEvents()
    assert shell.hint_pill.text.text() == "Drag to lower the ground."
    assert height.set("operation", "Set height")
    app.processEvents()
    assert bar._ranked_keys()[:4] == ("height.operation", "height.radius", "height.target", "height.strength")
    assert all(bar.controls[key].slider is None for key in ("height.radius", "height.target", "height.strength"))
    assert shell.activate_entry("Objects")
    for mode, keys in (
        ("Select", ("objects.mode", "objects.select_shape")),
        ("Place", ("objects.mode", "objects.placement_type", "objects.cell_snap")),
        ("Scatter", ("objects.mode", "objects.scatter_shape", "objects.scatter_rate")),
    ):
        assert objects.set("mode", mode)
        app.processEvents()
        assert bar._ranked_keys()[:len(keys)] == keys
    assert objects.set("scatter_fill", "Density")
    app.processEvents()
    assert bar._ranked_keys()[:3] == ("objects.mode", "objects.scatter_shape", "objects.scatter_density")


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
    with pytest.raises(AssertionError, match="toolDetailsPin.*lacks keyboard access"):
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
    assert shell.browser.view.objectName() == "thumbnailCards"
    assert shell.browser.height() == BROWSER_EXPANDED_HEIGHT_PX
    assert "objects.properties" in shell.reachable()
    shell.activate_entry("Objects")
    assert shell.context_bar.controller_id == "objects"
    assert shell.interface_toggle.isVisibleTo(shell.context_bar)


@pytest.mark.parametrize("scale", SCALES)
def test_minimum_window_at_every_scaling(scale, tmp_path):
    # QT_FONT_DPI pins the logical font DPI so each scale factor alone scales the chrome.
    env = dict(os.environ, QT_SCALE_FACTOR=scale, QT_FONT_DPI="96", TEDEDIT_SCALING_CHILD="1",
               PYTHONIOENCODING="utf-8")
    # Windows Python 3.12's mode 0700 removes inherited sandbox access. The
    # subprocess owns only temporary fixture data, so keep inherited ACLs.
    bootstrap = ("import os,pytest,sys; original=os.mkdir; "
                 "os.mkdir=lambda path,mode=511,**kw: original(path,511,**kw); "
                 "raise SystemExit(pytest.main(sys.argv[1:]))")
    hint_test: Path = Path(__file__).with_name("test_ui_hints.py")
    objects_test: Path = Path(__file__).with_name("test_ui_modern_objects.py")
    result = subprocess.run([sys.executable, "-c", bootstrap, "-q", "-rs", "-p", "no:cacheprovider",
        __file__+"::test_minimum_window_child", __file__+"::test_objects_minimum_window_child",
        __file__+"::test_tools_minimum_window_child", __file__+"::test_phase5_controls_minimum_window_child",
        __file__+"::test_gameplay_balance_at_minimum_panel_child",
        __file__+"::test_numeric_edges_and_shared_wrap",
        f"{hint_test}::test_tool_hint_stays_on_pill_when_window_resizes",
        f"{objects_test}::test_pending_spline_bar_at_both_widths",
        "--basetemp", str(tmp_path / "dpi")],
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


@pytest.mark.skipif(os.environ.get("TEDEDIT_SCALING_CHILD") != "1", reason="run by fresh DPI subprocess")
def test_numeric_edges_and_shared_wrap(
    make_window: Callable[[], MainWindow], app: QApplication, layout_font: QFont, land_map: MapDocument,
) -> None:
    window: MainWindow = make_window()
    window.show_document(land_map)
    assert switch(window, app, "modern")[0]
    shell = window.shell
    shell.activate_entry("Height")
    shell.hint.close_hint()
    panel: RightPanel = shell.right_panel
    panel.focus_details("height")
    height = window.controllers.height
    assert height.set("operation", "Set height")
    radius: ValueSlider = panel.controls["height.radius"]
    strength: ValueSlider = panel.controls["height.strength"]
    target: ValueSlider = panel.controls["height.target"]
    numbers: tuple[ValueSlider, ...] = (radius, strength, target)
    labels: tuple[QLabel, ...] = tuple(panel.labels["height"][control.objectName()] for control in numbers)
    assert panel.devicePixelRatioF() == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))
    assert height.set("radius", 75000) and height.set("strength", 1.025)
    stored: tuple[float, ...] = tuple(control.binding_value() for control in numbers)
    original_fields: tuple[QLineEdit, ...] = tuple(control.draft_focus_widget() for control in numbers)
    section: QGroupBox = radius.parentWidget().parentWidget()

    for width_px in (DETAILS_DEFAULT_WIDTH_PX, DETAILS_MINIMUM_WIDTH_PX, DETAILS_DEFAULT_WIDTH_PX):
        panel.setFixedWidth(width_px)
        app.processEvents()
        viewport: QWidget = panel.scroll.viewport()
        left_edges: tuple[int, ...] = tuple(label.mapTo(viewport, QPoint()).x() for label in labels)
        group_style = QStyleOptionGroupBox()
        section.initStyleOption(group_style)
        title_bounds = section.style().subControlRect(QStyle.CC_GroupBox, group_style, QStyle.SC_GroupBoxLabel, section)
        title_left_px: int = section.mapTo(viewport, title_bounds.topLeft()).x() + RADII["small"]
        right_edges: tuple[int, ...] = tuple(field.mapTo(viewport, QPoint(field.width(), 0)).x()
                                             for field in original_fields)
        assert max(left_edges) - min(left_edges) <= DETAILS_ALIGNMENT_TOLERANCE_PX
        assert abs(left_edges[0] - title_left_px) <= DETAILS_ALIGNMENT_TOLERANCE_PX
        assert max(right_edges) - min(right_edges) <= DETAILS_ALIGNMENT_TOLERANCE_PX
        assert max(right_edges) <= viewport.width() and panel.scroll.horizontalScrollBar().maximum() == 0
        track_edges: tuple[int, ...] = tuple(control.slider.mapTo(viewport, QPoint()).x()
                                             for control in (radius, strength))
        assert max(track_edges) - min(track_edges) <= DETAILS_ALIGNMENT_TOLERANCE_PX
        for control, label in zip(numbers, labels):
            label_pos: QPoint = label.mapTo(viewport, QPoint())
            pair_pos: QPoint = control.mapTo(viewport, QPoint())
            if width_px == DETAILS_MINIMUM_WIDTH_PX:
                assert label_pos.y() + label.height() <= pair_pos.y()
            else:
                assert label_pos.x() + label.width() <= pair_pos.x()
                assert label_pos.y() < pair_pos.y() + control.height()
                assert pair_pos.y() < label_pos.y() + label.height()
            if control.slider is not None:
                assert control.slider.geometry().right() < control.inner.geometry().left()
                assert abs(control.slider.geometry().center().y() - control.inner.geometry().center().y()) <= 1
        assert tuple(control.binding_value() for control in numbers) == stored

    window.activateWindow()
    radius.slider.setFocus()
    app.processEvents()
    assert app.focusWidget() is radius.slider
    assert all(field.isVisible() and field.isEnabled() for field in original_fields)
    falloff: QComboBox = panel.controls["height.falloff"].combo
    operation: SegmentedControl = panel.controls["height.operation"]
    operation_stops: tuple[QWidget, ...] = tuple(
        button for button in operation.buttons if button.isVisible() and button.isEnabled())
    original_style: QComboBox = panel.controls["height.original_style"].combo
    shape: QComboBox = panel.controls["height.shape"].combo
    for expected in (radius.inner, *operation_stops, original_style, shape, strength.slider, strength.inner,
                     falloff, target.inner):
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Tab)
        assert app.focusWidget() is expected, (expected.parentWidget().objectName(),
                                               app.focusWidget().parentWidget().objectName())
    QTest.keyClick(target.inner, Qt.Key.Key_Up)
    assert height.get("target") == .1 and target.slider is None
    bar_radius: ValueSlider = shell.context_bar.controls["height.radius"]
    assert bar_radius.slider is None and bar_radius.binding_value() == 75000


@pytest.mark.skipif(os.environ.get("TEDEDIT_SCALING_CHILD") != "1", reason="run by fresh DPI subprocess")
@pytest.mark.parametrize("height_px", (SHORT_GAMEPLAY_PANEL_HEIGHT_PX, TALL_GAMEPLAY_PANEL_HEIGHT_PX))
def test_gameplay_balance_at_minimum_panel_child(
    make_window: Callable[[], MainWindow], app: QApplication, layout_font: QFont, height_px: int,
) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map("space"))
    assert switch(window, app, "modern")[0]
    window.resize(window.width(), window.height() + height_px)
    panel: RightPanel = window.shell.right_panel
    gameplay: GameplayPanel = panel.gameplay
    panel.tabs.setCurrentWidget(gameplay)
    app.processEvents()
    tab_chrome: QSize = panel.size() - gameplay.size()
    tab_size: QSize = QSize(GAMEPLAY_PANEL_WIDTH_PX, height_px)
    panel.setFixedSize(tab_size + tab_chrome)
    app.processEvents()
    assert gameplay.size() == tab_size
    assert panel.devicePixelRatioF() == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))

    if height_px == SHORT_GAMEPLAY_PANEL_HEIGHT_PX:
        controls: tuple[QWidget, ...] = (gameplay.balance_controls["gameplay.balance_speed"],
                                        gameplay.balance_buttons["gameplay.balance"], gameplay.balance_table)
        assert all(control.height() > 0 for control in controls), [control.height() for control in controls]

    toggle: ToggleSwitch = gameplay.balance_controls["gameplay.balance_paths"]
    caption: QLabel = toggle.caption
    header: QLabel = gameplay.findChild(QLabel, "panelTabTitle")
    # Relative to the tab, so a window move under load cannot fail the fixed-header check.
    header_pos: QPoint = header.mapTo(gameplay, QPoint())
    scroll: QScrollArea | None = gameplay.findChild(QScrollArea, "gameplayScroll")
    if scroll is not None:
        assert scroll.verticalScrollBar().maximum() > 0
        scroll.ensureWidgetVisible(toggle)
        app.processEvents()
    point: QPoint = caption.mapToGlobal(caption.rect().center())
    hit: QWidget | None = window.childAt(window.mapFromGlobal(point))
    assert hit is not None
    before: bool = window.controllers.gameplay.get("balance_paths")
    QTest.mouseClick(hit, Qt.MouseButton.LeftButton, pos=hit.mapFromGlobal(point))
    assert window.controllers.gameplay.get("balance_paths") is not before, hit.objectName()
    assert scroll is not None
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    assert header.mapTo(gameplay, QPoint()) == header_pos


def _inside_item_view(widget, page):
    from PySide6.QtWidgets import QAbstractItemView
    parent = widget.parentWidget()
    while parent is not None and parent is not page:
        if isinstance(parent, QAbstractItemView):
            return True
        parent = parent.parentWidget()
    return False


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
        if _inside_item_view(widget, page):   # a record table scrolls its own cells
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
    # At the minimum viewport width two readable lines are acceptable. Native
    # groups grow to whole device pixels (up to 3 logical px at 125%).
    from tededit.ui.view_host import ViewportOverlays
    snap = ViewportOverlays._device_step(strip.devicePixelRatioF()) - 1
    maximum_height = 2 * strip.label.fontMetrics().lineSpacing() + 8 + snap
    if strip.height() > maximum_height:
        errors.append(f"{tool}: key hints height={strip.height()}, maximum={maximum_height}")
    return errors


def readable_control_errors(root):
    errors = []
    for control in root.findChildren(ValueSlider):
        if not control.isVisibleTo(root):
            continue
        field = control.inner
        slider = control.slider
        if not control.rect().contains(field.geometry()):
            errors.append(f"{control.objectName()}: value field escapes the control")
        if slider is not None and (not control.rect().contains(slider.geometry()) or
                                   field.geometry().intersects(slider.geometry())):
            errors.append(f"{control.objectName()}: value field and slider overlap or escape the control")
        # SE_LineEditContents includes the effective style's frame and padding;
        # QLineEdit also reserves two pixels per side for its text/cursor.
        from PySide6.QtWidgets import QStyleOptionFrame
        option = QStyleOptionFrame()
        field.initStyleOption(option)
        content = field.style().subElementRect(QStyle.SE_LineEditContents, option, field)
        margins = field.textMargins()
        available = content.width() - margins.left() - margins.right() - 4
        if control.presentation is None:
            samples = (field.text(), f"{control.minimum:.{control.decimals}f}", f"{control.maximum:.{control.decimals}f}")
        else:
            # Exact text scrolls while focused. Legal bounds can also exceed the available column.
            samples = () if field.hasFocus() else (field.text(),)
            if control.isEnabled() and field.width() >= control.value_width_hint_px:
                samples += control.display_width_samples()
        for text in samples:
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
            # At least two columns: six operations fit three rows; Phase 7's
            # Ramp and Plateau make eight, four rows at the narrowest panel.
            if len(rows) > (len(control.buttons)+1)//2:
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
        app.processEvents(); shell.context_bar._fit_to_width(); app.processEvents()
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
        if tool == "Height":
            hidden.difference_update(("height.target", "height.seed"))
        menu_keys = {action.objectName() for action in bar.more_menu.actions()}
        assert menu_keys & set(bar.controls) == hidden
        assert menu_keys <= set(panel.controls)
        if tool == "Height":
            assert "height.cadence" in menu_keys
        if size[0] == 1024 and tool in ("Height", "Texture"):
            assert hidden
        bar.more.click(); panel.pin_button.click(); app.processEvents()
        assert panel.pinned and panel.has_details_focus()
        assert panel.pin_button.text() == "Unpin"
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


def test_rail_tooltips_include_registered_keys(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    assert switch(window, app, "modern")[0]
    shell: ModernShell = window.shell
    for command_id, (_, command) in window.controllers.registry.commands():
        if not (command_id.startswith("rail.") or command_id == "measure.tool"):
            continue
        key: str = command.shortcut[0]
        button: RailButton = shell.rail_buttons[command.label]
        assert button.key == key
        assert button.toolTip() == f"{command.label} ({key})"
    assert shell.rail_buttons["Select"].key == ""


# Phase 3 (verification criteria): Objects keyboard reachability, the palette and scaling.

class FocusableTerrainView(FakeTerrainView):
    """The real D3D9 and OpenGL views are StrongFocus when the shell orders the
    Tab chain; the substitute must be too, or Qt drops it from setTabOrder."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)


@pytest.fixture
def modern_objects(make_window, app, monkeypatch):
    """test_ui_modern_objects' fixture with a keyboard-focusable substitute view."""
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "create_terrain_view", FocusableTerrainView)
    window = make_window()
    document = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    window.type_names = window.template_provider.names
    window.controllers.objects.provider = window.template_provider
    assert switch(window, app, "modern")[0]
    window.shell.activate_entry("Objects")
    app.processEvents()
    return window


EDITOR_TYPES = (QAbstractButton, QLineEdit, QAbstractSpinBox, QComboBox, QSlider,
                ValueSlider, SegmentedControl, ToggleSwitch)


def tab_targets(window, app, targets, *, backward=False):
    """Tab from the viewport; return the targets reached and the focus trail."""
    viewport = window.terrain_view
    viewport.setFocusPolicy(Qt.StrongFocus)
    window.activateWindow(); viewport.setFocus(); app.processEvents()
    assert QApplication.focusWidget() is viewport
    reached, trail, visited = set(), [], set()
    for _ in range(2 * len(window.findChildren(QWidget))):
        focus = QApplication.focusWidget()
        trail.append(editor_name(focus) if focus else "None")
        if focus in targets:
            reached.add(focus)
        if targets <= reached or focus in visited:
            break
        visited.add(focus)
        QTest.keyClick(focus or viewport, Qt.Key_Tab, Qt.ShiftModifier if backward else Qt.NoModifier)
        app.processEvents()
    return reached, " > ".join(trail)


def first_control(page):
    """The first keyboard-reachable editor of a right-panel tab, in focus-chain order."""
    widget = page.nextInFocusChain()
    for _ in range(len(QWidget.window(page).findChildren(QWidget))):
        if (page.isAncestorOf(widget) and widget.isVisible() and widget.isEnabled()
                and widget.focusPolicy() & Qt.TabFocus):
            return widget
        widget = widget.nextInFocusChain()
    raise AssertionError(f"{page.objectName() or type(page).__name__} has no keyboard-reachable control")


@pytest.mark.parametrize("mode", ("Select", "Place", "Scatter"))
@pytest.mark.parametrize("backward", (False, True), ids=("Tab", "ShiftTab"))
def test_keyboard_reaches_objects_chrome_from_viewport(modern_objects, app, mode, backward):
    window = modern_objects
    # The empty Selection tab intentionally has no editors in Modern M2.
    window.controllers.objects.select([window.document.objects[0].objectid])
    shell = window.shell
    controller = window.controllers.objects
    controller.set("placement_type", controller.placement_choices()[0].value)
    assert controller.set("mode", mode)
    shell.hint.close_hint(); app.processEvents()
    bar, browser, panel = shell.context_bar, shell.browser, shell.right_panel
    bar._fit_to_width(); browser.flush(); app.processEvents()
    editors = {w for w in (bar, *bar.findChildren(QWidget))
               if isinstance(w, EDITOR_TYPES) and w.isVisibleTo(bar) and w.isEnabled()
               and w.window() is bar.window()}
    assert bar.more in editors
    if mode == "Scatter":
        assert {"objects.scatter_rate", "objects.scatter_radius"} <= set(bar.controls)
    chips = {button for button in browser.chips.values() if button.isEnabled()}
    from tededit.object_categories import CHIPS
    assert {b.property("assetChip") for b in chips} == {*CHIPS, "Textures", "Decals", "Tracks",
                                                         "Prefabs"}
    assert browser.proxy.rowCount()
    targets = keyboard_targets(editors) | keyboard_targets({browser.search, *chips}) | {browser.view}
    reached, trail = tab_targets(window, app, targets, backward=backward)
    assert targets <= reached, ([editor_name(w) for w in targets - reached], trail)
    for index in range(panel.tabs.count()):
        panel.tabs.setCurrentIndex(index); app.processEvents()
        target = first_control(panel.tabs.widget(index))
        reached, trail = tab_targets(window, app, {target}, backward=backward)
        assert target in reached, (panel.tabs.tabText(index), editor_name(target), trail)


def test_pill_tool_hints_are_readable(modern_objects: MainWindow, app: QApplication) -> None:
    shell: ModernShell = modern_objects.shell
    texts: dict[str, str] = {}
    for tool in ("Height", "Texture", "Passability", "Objects"):
        assert shell.activate_entry(tool)
        app.processEvents()
        texts[tool] = shell.hint_pill.text.text()
    assert texts["Height"] == "Drag to raise the ground. Ctrl lowers."
    assert texts["Objects"] == "" and shell.hint_pill.isHidden()
    assert not [text for text in texts.values() if "?" in text or "\ufffd" in text], texts


def test_tab_never_sticks_on_the_hidden_view_tab_bar(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    """Regression: Modern hides the Legacy 2D/3D tab bar, but the tab widget kept
    it as a TabFocus proxy, so Tab from More with Selection showing went nowhere."""
    window = modern_objects
    shell = window.shell
    shell.hint.close_hint()
    shell.right_panel.tabs.setCurrentWidget(shell.right_panel.selection); app.processEvents()
    window.activateWindow(); shell.context_bar.more.setFocus(); app.processEvents()
    QTest.keyClick(shell.context_bar.more, Qt.Key_Tab); app.processEvents()
    focus = QApplication.focusWidget()
    assert focus is not shell.context_bar.more and focus.isVisible(), editor_name(focus)
    bar = window.tabs.tabBar()
    assert not bar.focusPolicy() & Qt.TabFocus
    assert switch(window, app, "legacy")[0]
    assert window.tabs.tabBar().isHidden()
    assert window.tabs.tabBar().focusPolicy() == Qt.NoFocus


def test_enter_on_focused_card_selects_it(modern_objects, app):
    window = modern_objects
    browser = window.shell.browser
    window.shell.hint.close_hint(); browser.flush(); app.processEvents()
    before = window.document.preview_bytes, window.document.history.labels
    reached, trail = tab_targets(window, app, {browser.view})
    assert browser.view in reached, trail
    index = browser.view.currentIndex()
    assert index.isValid() and index.row() == 0, "Tab focus lands on the first card"
    card = index.data(Qt.UserRole)
    assert window.controllers.objects.get("placement_type") != card.choice
    QTest.keyClick(browser.view, Qt.Key_Return); app.processEvents()
    assert window.controllers.objects.get("placement_type") == card.choice
    assert window.shell.context_bar.controller_id == "objects"
    assert (window.document.preview_bytes, window.document.history.labels) == before


PHASE3_COMMAND_PREFIXES = ("objects.", "thumbnails.", "settings.thumbnails", "view.toggle_objects")


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
def test_palette_reaches_every_phase3_command(modern_objects, app, shell_name):
    window = modern_objects
    if shell_name == "legacy":
        assert switch(window, app, "legacy")[0]
    registry = window.controllers.registry
    commands = [(cid, command) for cid, (_c, command) in registry.commands()
                if cid.startswith(PHASE3_COMMAND_PREFIXES)]
    assert {cid for cid, _ in commands} >= {"objects.place_at_centre", "thumbnails.rebuild",
                                            "thumbnails.retry_failed", "settings.thumbnails",
                                            "view.toggle_objects"}
    registry.run("palette.open")
    palette = window.command_palette
    for cid, command in commands:
        palette.query.setText(command.label.replace("&", ""))
        entries = [palette.results.item(i).data(Qt.UserRole) for i in range(palette.results.count())]
        row = next((i for i, entry in enumerate(entries) if entry.id == cid), None)
        assert row is not None, (cid, command.label, [e.id for e in entries])
        for _ in range(row):
            QTest.keyClick(palette.query, Qt.Key_Down)
        assert palette.results.currentItem().data(Qt.UserRole).id == cid
    palette.close()


def browser_layout_errors(window, browser):
    """The expanded browser fits and can scroll each chip fully into view."""
    errors = []
    origin = browser.mapTo(window, QPoint())
    if not window.rect().contains(browser.geometry().translated(origin - browser.pos())):
        errors.append(f"browser {browser.geometry().getRect()} escapes the window at {origin}")
    if browser.collapsed or browser.height() != BROWSER_EXPANDED_HEIGHT_PX:
        errors.append(f"browser collapsed={browser.collapsed} height={browser.height()}")
    scroll = browser.chip_scroll.horizontalScrollBar()
    start = scroll.value()
    for widget in (browser.collapse, browser.search, browser.grid_button, browser.list_button, *browser.chips.values()):
        if not widget.isVisible():
            errors.append(f"{editor_name(widget)} hidden")
            continue
        boundary = browser
        if widget in browser.chips.values():
            browser.chip_scroll.ensureWidgetVisible(widget, 0, 0)
            boundary = browser.chip_scroll.viewport()
        left = widget.mapTo(boundary, QPoint()).x()
        if left < 0 or left + widget.width() > boundary.width():
            errors.append(f"{editor_name(widget)} x={left}..{left + widget.width()} of {boundary.width()}")
        text = getattr(widget, "text", lambda: "")()
        if isinstance(widget, QAbstractButton) and widget.width() < widget.fontMetrics().horizontalAdvance(text) + 8:
            errors.append(f"{editor_name(widget)} clipped: width={widget.width()}")
    scroll.setValue(start)
    viewport = browser.view.viewport()
    first = browser.view.visualRect(browser.proxy.index(0, 0))
    if browser.proxy.rowCount() == 0 or not viewport.rect().contains(first):
        errors.append(f"first card {first.getRect()} outside cards viewport {viewport.rect().getRect()}")
    return errors


@pytest.mark.skipif(os.environ.get("TEDEDIT_SCALING_CHILD") != "1", reason="run by fresh DPI subprocess")
@pytest.mark.parametrize("size", ((1024, 768), (1280, 800), (1280, 684)))
def test_objects_minimum_window_child(layout_font, modern_objects, app, size, monkeypatch):
    window = modern_objects
    # Exercise Selection's property controls rather than its empty-state label.
    window.controllers.objects.select([window.document.objects[0].objectid])
    # The widest chip row: a pinned type shows the Favourites chip (Phase 8 X8).
    pinned = window.controllers.objects.placement_choices()[0].value.name
    monkeypatch.setattr(window.controllers.favourites, "names", lambda kind: (pinned,))
    window.shell.browser.favourites_changed()
    if size[1] < 768:
        window.setMinimumSize(*size)
    window.resize(*size); app.processEvents()
    assert (window.width(), window.height()) == size
    assert window.devicePixelRatioF() == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))
    shell = window.shell
    browser, bar, panel = shell.browser, shell.context_bar, shell.right_panel
    browser.set_collapsed(False); shell.hint.close_hint()
    controller = window.controllers.objects
    controller.set("placement_type", controller.placement_choices()[0].value)
    errors = []
    for list_mode in (False, True):
        if browser.list_mode != list_mode:
            browser.toggle_mode()
        for mode in ("Select", "Place", "Scatter", "Density", "Spline"):
            # Phase 7 M4: "Density" is the Scatter mode with the Density fill.
            assert controller.set("scatter_fill", "Density" if mode == "Density" else "Rate")
            assert controller.set("mode", "Scatter" if mode == "Density" else mode)
            app.processEvents(); bar._fit_to_width(); browser.flush(); app.processEvents()
            assert window.size().toTuple() == size
            assert bar.controller_id == "objects"
            assert not [w for w in bar.findChildren(QScrollBar) if w.window() is bar.window()]
            for widget in bar.findChildren(QWidget):
                if widget.isVisibleTo(bar) and not widget.isWindow():
                    if widget.mapTo(bar, QPoint(widget.width(), 0)).x() > bar.width():
                        errors.append(f"{mode}: {editor_name(widget)} clipped by the context bar")
            hidden = {key for key, holder in bar.pages["objects"][2] if holder.isHidden()}
            mode_settings = {
                "Select": {"objects.select_shape", "objects.cell_snap"},
                "Place": {"objects.placement_type", "objects.cell_snap", "objects.spacing", "objects.random_angle"},
                "Scatter": {"objects.scatter_shape", "objects.scatter_fill", "objects.scatter_radius",
                            "objects.placement_type", "objects.scatter_rate", "objects.cell_snap", "objects.random_angle"},
                "Density": {"objects.scatter_shape", "objects.scatter_fill", "objects.scatter_radius",
                            "objects.placement_type", "objects.scatter_density"},
                "Spline": {"objects.spline_types", "objects.spline_interval", "objects.spline_heading",
                           "objects.spacing", "objects.placement_type"},
            }
            applicable = {"objects.mode", "session.mirror", *mode_settings[mode]}
            menu_keys = {action.objectName() for action in bar.more_menu.actions()}
            assert menu_keys & set(bar.controls) == hidden & applicable
            details_page = panel.pages["objects"][0]
            assert all(key in panel.controls or details_page.findChild(QWidget, key) for key in menu_keys)
            if mode == "Spline":
                assert "objects.spline_seed" in menu_keys
            assert set(bar.controls) - applicable <= hidden
            assert bar.controls["objects.mode"].isVisibleTo(bar)
            errors.extend(f"{mode}: {e}" for e in readable_control_errors(bar))
            errors.extend(f"{mode} list={list_mode}: {e}" for e in browser_layout_errors(window, browser))
    assert controller.set("mode", "Scatter") and controller.set("scatter_fill", "Density")
    for shape in ("Ring", "Rectangle"):
        assert controller.set("scatter_shape", shape)
        app.processEvents()
        assert window.size().toTuple() == size
        assert not [w for w in bar.findChildren(QScrollBar) if w.window() is bar.window()]
        errors.extend(details_layout_errors(shell, "Objects"))
    tabs = panel.tabs
    for index in range(tabs.count()):
        tabs.setCurrentIndex(index); app.processEvents()
        rect = tabs.tabBar().tabRect(index)
        if not tabs.tabBar().rect().contains(rect):
            errors.append(f"tab {tabs.tabText(index)!r} {rect.getRect()} outside its bar {tabs.tabBar().rect().getRect()}")
        page = tabs.widget(index)
        target = first_control(page)
        if not target.visibleRegion().boundingRect().width():
            errors.append(f"tab {tabs.tabText(index)!r}: first control {editor_name(target)} not on screen")
    assert not errors, "\n".join(errors)


# Phase 4 verification criteria: the feature, cinematic and environment tools (§8.7).
from PySide6.QtWidgets import QTabBar  # noqa: E402
from test_features import feature_map  # noqa: E402,F401

PHASE4_TOOLS = {"Decals": "decals", "Tracks": "tracks", "AI Zones": "zones", "Cinematics": "cinematics",
                "Environment": "environment"}


@pytest.fixture
def modern_tools(make_window, app, monkeypatch, feature_map):
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "create_terrain_view", FocusableTerrainView)
    window = make_window()
    window.show_document(feature_map[0])
    assert switch(window, app, "modern")[0]
    app.processEvents()
    return window


@pytest.mark.parametrize("entry", PHASE4_TOOLS)
@pytest.mark.parametrize("backward", (False, True), ids=("Tab", "ShiftTab"))
def test_keyboard_reaches_phase4_tool_chrome(modern_tools, app, entry, backward):
    window = modern_tools
    shell = window.shell
    assert shell.activate_entry(entry)
    shell.hint.close_hint(); app.processEvents()
    bar, panel = shell.context_bar, shell.right_panel
    bar._fit_to_width(); bar.more.click(); shell.hint.close_hint(); app.processEvents()
    page = panel.pages[PHASE4_TOOLS[entry]][0]
    if entry == "Environment":   # the fixture map has no environments: open the first field group
        assert panel.controls["environment.fields"].show_group("Map"); app.processEvents()
    internal = ("qt_tableview_cornerbutton", "ScrollLeftButton", "ScrollRightButton")   # Qt's own, not editors
    editors = {w for root in (bar, page, panel.pin_button) for w in (root, *root.findChildren(QWidget))
               if isinstance(w, (*EDITOR_TYPES, QTabBar)) and w.isVisibleTo(root) and w.isEnabled()
               and w.window() is root.window() and w.objectName() not in internal}
    assert panel.pin_button in editors and len(editors) > 3, sorted(editor_name(w) for w in editors)
    targets = keyboard_targets(editors)
    reached, trail = tab_targets(window, app, targets, backward=backward)
    assert targets <= reached, ([editor_name(w) for w in targets - reached], trail)


def test_keyboard_reaches_a_rebuilt_environment_page(modern_tools, app):
    """A new map rebuilds the shown Environment page's body; its new editors
    join the Tab chain."""
    from tededit.document import MapDocument
    window = modern_tools
    shell = window.shell
    assert shell.activate_entry("Environment")
    shell.hint.close_hint()
    panel = shell.right_panel
    panel.focus_details("environment"); app.processEvents()
    editor = panel.controls["environment.fields"]
    old = editor.body
    window.show_document(MapDocument(window.document.path))
    app.processEvents()
    assert editor.body is not old
    assert editor.show_group("Map"); app.processEvents()
    internal = ("qt_tableview_cornerbutton", "ScrollLeftButton", "ScrollRightButton")
    editors = {w for w in editor.body.findChildren(QWidget)
               if isinstance(w, (*EDITOR_TYPES, QTabBar)) and w.isVisibleTo(editor.body) and w.isEnabled()
               and w.objectName() not in internal}
    assert len(editors) > 3
    targets = keyboard_targets(editors)
    reached, trail = tab_targets(window, app, targets)
    assert targets <= reached, ([editor_name(w) for w in targets - reached], trail)


def test_fixed_precision_spins_size_for_the_value_not_the_range(app):
    from tededit.ui.settings_dock import FloatSpin
    plain, fixed = FloatSpin(), FloatSpin()
    fixed.display_decimals = 3
    fixed.setValue(45.0000012)
    assert fixed.text() == "45.000"
    assert fixed.textFromValue(fixed.maximum()) == plain.textFromValue(plain.maximum())
    assert fixed.sizeHint().width() == plain.sizeHint().width()


def test_rail_digits_and_scene_key_reach_phase4_entries(modern_tools, app):
    window = modern_tools
    shell, hub = window.shell, window.controllers
    view = window.terrain_view
    window.activateWindow()
    for key, entry in ((Qt.Key_6, "Decals"), (Qt.Key_7, "Tracks"), (Qt.Key_8, "AI Zones"),
                       (Qt.Key_9, "Cinematics"), (Qt.Key_0, "Environment")):
        shell.activate_entry("Height"); shell.hint.close_hint()
        view.setFocus(); app.processEvents()
        assert QApplication.focusWidget() is view
        QTest.keyClick(view, key)
        app.processEvents()
        assert shell.entry == entry and hub.tool() == entry, (key, shell.entry, hub.tool())
    shell.activate_entry("Height"); shell.hint.close_hint()
    view.setFocus(); app.processEvents()
    QTest.keyClick(view, Qt.Key_F3, Qt.ControlModifier)
    app.processEvents()
    assert shell.entry == "Environment"
    # Digits typed into a field are text, never rail keys.
    assert shell.activate_entry("AI Zones"); shell.hint.close_hint()
    shell.right_panel.focus_details("zones"); app.processEvents()
    field = next(w for w in shell.right_panel.pages["zones"][0].findChildren(QLineEdit)
                 if w.isVisible() and w.isEnabled() and not w.isReadOnly())
    field.setFocus(); field.selectAll(); app.processEvents()
    QTest.keyClicks(field, "67890")
    app.processEvents()
    assert field.text().endswith("67890") and shell.entry == "AI Zones" and hub.tool() == "AI Zones"


@pytest.mark.skipif(os.environ.get("TEDEDIT_SCALING_CHILD") != "1", reason="run by fresh DPI subprocess")
def test_tools_minimum_window_child(layout_font, modern_tools, app):
    """At each scale in a 1024 x 768 window, every Phase 4 bar fits without
    scrolling and each Tool Details page opens and pins without clipping."""
    window = modern_tools
    window.resize(1024, 768); app.processEvents()
    assert (window.width(), window.height()) == (1024, 768)
    assert window.devicePixelRatioF() == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))
    shell = window.shell
    bar, panel = shell.context_bar, shell.right_panel
    errors = []
    for entry, controller_id in (*PHASE4_TOOLS.items(), ("Cinematics", "events")):
        panel.pin(False)
        assert shell.activate_entry(entry)
        shell.hint.close_hint(); app.processEvents(); bar._fit_to_width(); app.processEvents()
        assert not [w for w in bar.findChildren(QScrollBar) if w.window() is bar.window()], entry
        for widget in bar.findChildren(QWidget):
            if widget.isVisibleTo(bar) and not widget.isWindow():
                if widget.mapTo(bar, QPoint(widget.width(), 0)).x() > bar.width():
                    errors.append(f"{entry}: {editor_name(widget)} clipped by the context bar")
        hidden = {key for key, holder in bar.pages[bar.controller_id][2] if holder.isHidden()}
        menu_keys = {action.objectName() for action in bar.more_menu.actions()}
        assert menu_keys & set(bar.controls) == hidden, entry
        errors.extend(f"{entry} bar: {e}" for e in readable_control_errors(bar))
        panel.focus_details(controller_id); panel.pin_button.click(); app.processEvents()
        assert panel.pinned and panel.controller_id == controller_id
        panel.scroll.verticalScrollBar().setValue(0); app.processEvents()
        errors.extend(details_layout_errors(shell, controller_id))
        errors.extend(f"{controller_id}: {e}" for e in readable_control_errors(panel.pages[controller_id][0]))
    panel.pin(False)
    assert not errors, "\n".join(errors)


# Phase 5 (section 9): where the delivered controls live, by home.
PHASE5_HOMES = ("cinematics", "environment", "settings")


def phase5_controls(window, app, home, monkeypatch, tmp_path):
    """Activate one home and return (its root, its Phase 5 controls, the page's
    controller id or None). Cinematics opens a cinematic with keys, a capture
    folder and a capturing view so Play, Capture and the strip are enabled."""
    from PySide6.QtWidgets import QFileDialog
    shell = window.shell
    bar, panel = shell.context_bar, shell.right_panel
    panel.pin(False)
    if home == "cinematics":
        hub = window.controllers
        if hub.cinematics.document is None:
            hub.registry.run("cinematic.new")
            hub.cinematics.document.add_key(0, 0)
            hub.cinematics.document.add_key(0, 100)
            monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                                staticmethod(lambda *_a, **_k: str(tmp_path / "capture")))
            assert hub.registry.run("cinematic.choose_capture_folder")
            window.terrain_view.capture_frame = lambda *_a: None   # a capturing 3D view (never called)
            hub.cinematics.request_refresh()
        assert shell.activate_entry("Cinematics"); shell.hint.close_hint()
        panel.focus_details("cinematics"); app.processEvents()
        editor = panel.controls["cinematics.keys"]
        return (panel.pages["cinematics"][0],
                {editor.key_strip, editor.play_button, editor.pause_button, editor.stop_button,
                 editor.capture_button}, "cinematics")
    if home == "environment":
        assert shell.activate_entry("Environment"); shell.hint.close_hint()
        panel.focus_details("environment", "environment.fields"); app.processEvents()
        editor = panel.controls["environment.fields"]
        assert editor.show_group("Map"); app.processEvents()
        group: QGroupBox = editor.groups["Map"]
        assert group.isVisible()
        controls = {w for w in group.findChildren(QWidget)
                    if isinstance(w, EDITOR_TYPES) and w.isVisibleTo(group) and w.isEnabled()}
        assert len(controls) > 3, sorted(editor_name(w) for w in controls)
        return panel.pages["environment"][0], controls, "environment"
    assert shell.activate_entry("Settings"); shell.hint.close_hint(); app.processEvents()
    assert shell.theme_combo.isVisibleTo(bar) and shell.theme_combo.isEnabled()
    return bar, {shell.theme_combo}, None


def assert_phase5_controls_reachable(window, app, monkeypatch, tmp_path, *, layout):
    """Section 9 (verification criteria): Tab from the viewport reaches the key strip, Play,
    Pause, Stop and Capture, the Environment page's Map group and the theme
    toggle; the bar never scrolls. With layout (the real UI font, in the DPI
    subprocess) the pinned pages also fit without clipping."""
    shell = window.shell
    bar, panel = shell.context_bar, shell.right_panel
    hub = window.controllers
    errors = []
    for home in PHASE5_HOMES:
        root, controls, controller_id = phase5_controls(window, app, home, monkeypatch, tmp_path)
        bar._fit_to_width(); app.processEvents()
        assert not [w for w in bar.findChildren(QScrollBar) if w.window() is bar.window()], home
        for widget in bar.findChildren(QWidget):
            if widget.isVisibleTo(bar) and not widget.isWindow():
                if widget.mapTo(bar, QPoint(widget.width(), 0)).x() > bar.width():
                    errors.append(f"{home}: {editor_name(widget)} clipped by the context bar")
        if controller_id and layout:
            panel.pin_button.click(); app.processEvents()
            assert panel.pinned and panel.controller_id == controller_id
            panel.scroll.verticalScrollBar().setValue(0); app.processEvents()
            errors.extend(f"{home}: {e}" for e in details_layout_errors(shell, controller_id))
            viewport = panel.scroll.viewport()
            for widget in controls:
                left = widget.mapTo(viewport, QPoint()).x()
                if left < 0 or left + widget.width() > viewport.width():
                    errors.append(f"{home}: {editor_name(widget)} clipped by the Tool Details viewport")
            panel.pin(False)
        # Pause and Stop are enabled only while playing, Play only while not:
        # Tab's two states cover every transport control.
        states = ("stopped", "playing") if home == "cinematics" else ("",)
        covered = set()
        for state in states:
            if state == "playing":
                assert hub.registry.run("cinematic.play"); app.processEvents()
            enabled = {w for w in controls if w.isEnabled()}
            targets = keyboard_targets(enabled)
            found, trail = tab_targets(window, app, targets)
            assert targets <= found, (home, state, [editor_name(w) for w in targets - found], trail)
            covered |= enabled
            if state == "playing":
                assert hub.registry.run("cinematic.stop"); app.processEvents()
        assert controls <= covered, (home, [editor_name(w) for w in controls - covered])
    panel.pin(False)
    assert not errors, "\n".join(errors)


def test_keyboard_and_scaling_reach_phase5_controls(modern_tools, app, monkeypatch, tmp_path):
    """Keyboard reach at 1024 x 768 in-process (Qt's offscreen fallback font is
    too wide for layout checks); test_phase5_controls_minimum_window_child adds
    the layout half with the real font at every scale, 200 percent included."""
    window = modern_tools
    window.resize(1024, 768); app.processEvents()
    assert (window.width(), window.height()) == (1024, 768)
    assert_phase5_controls_reachable(window, app, monkeypatch, tmp_path, layout=False)


@pytest.mark.skipif(os.environ.get("TEDEDIT_SCALING_CHILD") != "1", reason="run by fresh DPI subprocess")
def test_phase5_controls_minimum_window_child(layout_font, modern_tools, app, monkeypatch, tmp_path):
    window = modern_tools
    window.resize(1024, 768); app.processEvents()
    assert (window.width(), window.height()) == (1024, 768)
    assert window.devicePixelRatioF() == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))
    assert_phase5_controls_reachable(window, app, monkeypatch, tmp_path, layout=True)
