"""Modern M1 craft fixes: rail icons, panel tabs, the context bar's More and
hints, the thumbnail pill, the in-view layers menu, the hint anchor, the
minimap, the per-tool browser and the themed widgets (design notes 1-13, 21)."""
from collections.abc import Callable

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QAction, QColor, QHelpEvent, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QToolTip, QWidget

from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from test_features import feature_map, fx, settings_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_session import autosave
from tededit import brushes
from tededit.brushes import Brush
from tededit.controllers.session_controller import SessionController
from tededit.document import MapDocument
from tededit.ui import theme
from tededit.ui.asset_browser import GRID_THUMBNAIL_SIZE_PX, AssetCard, _AssetDelegate
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.modern import RAIL, ModernShell
from tededit.ui.shells.right_panel import RightPanel
from tededit.ui.theme import tokens as tk
from tededit.ui.theme.icons import ICONS, icon_path
from tededit.ui.theme.qss import stylesheet
from tededit.ui.theme.widgets import IconTabBar, RailButton
from tededit.ui.view_host import WORKSPACE_2D

AUTOSAVE_TEST_BRUSH_RADIUS_WORLD = 55
AUTOSAVE_TEST_BRUSH_STRENGTH = 25
AUTOSAVE_TEST_BRUSH_CENTER_WORLD = (60, 40)


def test_autosave_write_warning_survives_timeout_and_clears_on_retry(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    brush: Brush = Brush(radius=AUTOSAVE_TEST_BRUSH_RADIUS_WORLD, strength=AUTOSAVE_TEST_BRUSH_STRENGTH)
    brushes.raise_height(document, brush, AUTOSAVE_TEST_BRUSH_CENTER_WORLD)
    assert document.dirty

    def fail_write(*args: object, **kwargs: object) -> None:
        raise OSError("Recovery folder is read only")

    with monkeypatch.context() as patch:
        patch.setattr(window.autosave, "write", fail_write)
        autosave(window, app)
    shell: ModernShell = window.shell
    assert "Recovery folder is read only" in window.statusBar().currentMessage()
    assert shell.status.warning_level == "warning"
    assert shell.status.segment("message") == ""
    window.statusBar().showMessage("Routine action completed")
    shell._message_timer.timeout.emit()
    assert "Recovery folder is read only" in shell.status.segment("warning")
    assert shell.status.segment_rect("warning") is not None

    autosave(window, app)
    assert window.autosave.exists()
    assert shell.status.segment("warning") == ""


def test_track_cancel_in_legacy_clears_modern_instruction_on_same_map(modern: MainWindow, app: QApplication) -> None:
    document: MapDocument = modern.document
    shell: ModernShell = modern.shell
    modern.command_dispatcher.dispatch("tracks.new_track")
    assert modern.controllers.tracks.pending.active
    assert shell.status.segment_rect("track") is not None
    assert switch(modern, app, "legacy")[0]
    cancel: QPushButton = modern.features_dock.commands["tracks"]["Cancel track"]
    assert cancel.isEnabled()
    cancel.click()
    assert not modern.controllers.tracks.pending.active
    assert switch(modern, app, "modern")[0]
    assert modern.document is document and modern.shell is shell
    assert shell.status.segment("track") == ""


@pytest.mark.parametrize("button_name", ("clear_search", "open_details"))
def test_secondary_action_paints_two_pixel_focus_ring(modern: MainWindow, app: QApplication, button_name: str) -> None:
    shell: ModernShell = modern.shell
    button: QPushButton
    if button_name == "clear_search":
        shell.browser.set_collapsed(False)
        shell.browser.search.setText("asset that does not exist")
        button = shell.browser.clear_search
    else:
        shell.right_panel.tabs.setCurrentWidget(shell.right_panel.selection)
        button = shell.right_panel.selection.open_details
    button.setFocus(Qt.FocusReason.TabFocusReason)
    app.processEvents()
    assert button.isVisible() and button.hasFocus()
    image: QImage = button.grab().toImage()
    center_x_px: int = image.rect().center().x()
    inner_ring_y_px: int = round(image.devicePixelRatio())
    focus_color: QColor = QColor(tk.tokens().palette.focus)
    assert image.pixelColor(center_x_px, 0) == focus_color
    assert image.pixelColor(center_x_px, inner_ring_y_px) == focus_color


@pytest.mark.parametrize("readout", ("check", "gameplay"))
def test_report_status_can_select_plain_text(modern: MainWindow, app: QApplication, readout: str) -> None:
    panel: RightPanel = modern.shell.right_panel
    label: QLabel
    if readout == "check":
        panel.tabs.setCurrentWidget(panel.check)
        label = panel.check.status
    else:
        panel.tabs.setCurrentWidget(panel.gameplay)
        label = panel.gameplay.balance_status
    app.processEvents()
    assert label.textFormat() == Qt.TextFormat.PlainText
    assert label.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse


def test_titles_share_semibold_font_weight() -> None:
    weight: int = tk.FONT_WEIGHT_SEMIBOLD
    sheet: str = stylesheet(tk.tokens())
    rules: list[str] = [rule for rule in sheet.splitlines() if "font-weight" in rule]
    for selector in ("QLabel#emptyCanvasTitle", "QGroupBox"):
        rule: str = next(rule for rule in rules if selector in rule)
        assert f"font-weight: {weight};" in rule


def test_empty_canvas_dispatches_existing_file_commands(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = make_window()
    assert switch(window, app, "modern")[0]
    shell = window.shell
    card = shell.empty_canvas
    assert card.isVisible() and card.title.text() == "Open a map"
    assert all(widget.isHidden() for widget in (shell.key_hint_strip, shell.camera_chips, shell.minimap))
    viewport = window.view_host.shortcut_owner()
    centered_at = card.mapToGlobal(card.rect().center()) - viewport.mapToGlobal(viewport.rect().center())
    assert centered_at.manhattanLength() <= 1

    called: list[str] = []
    monkeypatch.setattr(window, "choose_map", lambda: called.append("file.open") or False)
    monkeypatch.setattr(window, "new_land", lambda: called.append("file.new_land") or False)
    monkeypatch.setattr(window, "new_space", lambda: called.append("file.new_space") or False)
    card.open_button.click()
    card.new_menu.popup(card.new_button.mapToGlobal(QPoint()))
    QTest.keyClick(card.new_menu, Qt.Key_Escape)
    assert called == ["file.open"] and card.isVisible() and window.document is None
    actions: list[QAction] = card.new_menu.actions()
    assert [action.text() for action in actions] == ["Land map", "Space map"]
    for action in actions:
        action.trigger()
    assert called == ["file.open", "file.new_land", "file.new_space"]
    assert card.isVisible() and window.document is None

    window.show_document(object_map())
    app.processEvents()
    assert card.isHidden() and shell.key_hint_strip.isVisible() and shell.minimap.isVisible()
    shell.right_panel.tabs.setCurrentWidget(shell.right_panel.selection)
    details = shell.right_panel.selection.open_details
    assert details.isVisible() and details.text().startswith("Open ") and details.text().endswith(" details")
    details.click()
    assert shell.right_panel.tabs.currentWidget() is shell.right_panel.details


def test_empty_canvas_defers_theme_until_shown(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(object_map())
    assert switch(window, app, "modern")[0]
    shell: ModernShell = window.shell
    session: SessionController = window.controllers.session_controller
    assert session.set("theme", "light")
    assert shell.empty_canvas.isHidden()
    assert shell.empty_canvas.property("tedThemeSheet") == "dark"

    window._detach_document()
    assert shell.empty_canvas.isVisible()
    assert shell.empty_canvas.property("tedThemeSheet") == "light"
    assert session.set("theme", "dark")
    assert shell.empty_canvas.property("tedThemeSheet") == "dark"


@pytest.fixture(autouse=True)
def dark_default():
    yield
    theme.set_default_variant("dark")


@pytest.fixture
def modern(make_window, app, feature_map):
    window = make_window()
    window.show_document(feature_map[0])
    assert switch(window, app, "modern")[0]
    window.shell.hint.close_hint()
    app.processEvents()
    return window


def pixels(widget):
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
    return data[:, :image.width(), :3].astype(int)


# 1: the rail ----------------------------------------------------------------

def test_every_rail_entry_and_tab_has_a_drawn_icon():
    for name in (*RAIL, "Settings", "Selection", "Outliner", "Layers", "History", "Tool Details", "Gameplay",
                 "Check", "Game Log", "Console"):
        assert name in ICONS, name
        path = icon_path(name)
        assert not path.isEmpty() and QRect(0, 0, 24, 24).adjusted(-1, -1, 1, 1).contains(
            path.boundingRect().toAlignedRect()), name


@pytest.mark.parametrize("variant", ("dark", "light"))
def test_rail_button_paints_its_icon_in_the_theme_colours(app, variant):
    button = RailButton("Water", "4")
    theme.themed(button, variant)
    button.resize(tk.RAIL_WIDTH, 48)
    palette = tk.tokens(variant).palette
    rail = np.array([int(palette.rail[i:i+2], 16) for i in (1, 3, 5)])
    image = pixels(button)
    # The icon's strokes, not two letters: ink spans most of a 22 px box.
    ink = np.abs(image - rail).sum(axis=2) > 120
    rows, cols = np.nonzero(ink)
    assert rows.size and cols.max() - cols.min() >= 16 and rows.max() - rows.min() >= 8
    assert button.toolTip() == "Water (4)"
    button.deleteLater()


def test_icons_draw_under_a_half_turn(app):
    """A 180-degree rotation is a negative scale to Qt: the icon still draws."""
    from PySide6.QtGui import QPainter
    from tededit.ui.theme.icons import paint_icon
    side_px, min_drawn_pixels = 40, 40
    image = QImage(side_px, side_px, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    painter.translate(side_px, side_px)
    painter.rotate(180)
    assert paint_icon(painter, "Water", QRect(8, 8, 24, 24), "#ffffff")
    painter.end()
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(side_px, image.bytesPerLine())
    alpha = rows[:, 3:side_px * 4:4]   # the alpha byte of each ARGB32 pixel (little-endian BGRA)
    assert (alpha > 0).sum() > min_drawn_pixels


def test_rail_buttons_keep_the_56px_rail(modern):
    shell = modern.shell
    assert shell.rail.width() == tk.RAIL_WIDTH
    for name, button in shell.rail_buttons.items():
        assert name in ICONS and button.toolTip().startswith(name)


# 2: the right panel's tabs ------------------------------------------------------

def test_panel_tabs_fit_the_default_width_without_scroll_arrows(modern, app):
    panel = modern.shell.right_panel
    splitter = getattr(modern.view_host.frame, "panel_splitter", None)
    if splitter is not None:
        splitter.setSizes([max(1, splitter.width() - 296), 296])
    app.processEvents()
    tabs = panel.tabs
    bar = tabs.tabBar()
    assert isinstance(bar, IconTabBar) and not bar.usesScrollButtons()
    panel.show_console()
    app.processEvents()
    for index in range(tabs.count()):
        tabs.setCurrentIndex(index)
        app.processEvents()
        for other in range(tabs.count()):
            rect = bar.tabRect(other)
            assert bar.rect().contains(rect), (tabs.tabText(other), rect, bar.rect())
            assert rect.right() <= tabs.width()
        assert bar.tabToolTip(index) == tabs.tabText(index)
    assert [b for b in bar.findChildren(QWidget) if b.isVisible()] == []    # no scroll buttons
    assert panel.current_tab() == tabs.tabText(tabs.currentIndex())


# 3: Tool details at the right end, whole gesture hints -----------------------

ENTRIES = ("Height", "Texture", "Passability", "Water", "Objects", "Decals", "Tracks", "AI Zones",
           "Cinematics", "Environment")
CONTEXT_BAR_WINDOW_SIZES_PX = ((1600, 900), (1024, 768))


@pytest.mark.parametrize("size_px", CONTEXT_BAR_WINDOW_SIZES_PX)
def test_tool_details_sits_at_the_bar_end_in_every_tool(
    modern: MainWindow, app: QApplication, size_px: tuple[int, int],
) -> None:
    window: MainWindow = modern
    window.resize(*size_px)
    app.processEvents()
    bar = window.shell.context_bar
    right = bar.width() - bar.row.contentsMargins().right()
    for entry in ENTRIES:
        assert window.shell.activate_entry(entry), entry
        window.shell.hint.close_hint()
        app.processEvents()
        bar._fit_to_width()
        app.processEvents()
        assert bar.more.isVisible(), entry
        assert abs(bar.more.geometry().right() + 1 - right) <= 1, (entry, bar.more.geometry(), right)
        hints: QLabel = bar.hints
        if hints.isVisible():
            assert hints.geometry().right() < bar.more.x(), entry
            assert hints.width() >= hints.sizeHint().width(), entry


def test_key_hints_elide_instead_of_clipping(app):
    from tededit.ui.theme.widgets import ElidedLabel
    label = ElidedLabel()
    theme.themed(label)
    label.setText("Shift paint · Shift+MMB erase · Ctrl create")
    label.resize(90, 20)
    assert label.minimumSizeHint().width() <= ElidedLabel.MINIMUM
    assert label.elided_text().endswith("…") and label.toolTip() == label.text()
    label.resize(label.sizeHint())
    assert label.elided_text() == label.text()
    label.deleteLater()


# 4: the progress pill ------------------------------------------------------------

def test_progress_pill_fits_inside_the_menu_bar(modern, app):
    window = modern
    shell = window.shell
    pill = shell.thumbnail_pill
    window.thumbnail_manager.progress.emit(551, 3124)
    app.processEvents()
    bar = window.menuBar()
    assert bar.cornerWidget(Qt.TopRightCorner) is pill and pill.isVisible()
    assert pill.text() == "Thumbnails 551 / 3124"
    assert pill.fraction == pytest.approx(551 / 3124)
    assert bar.rect().contains(pill.geometry())
    inner = pill.pill_rect()
    assert QRect(0, 0, pill.width(), pill.height()).contains(inner.toAlignedRect())
    assert inner.width() >= pill.fontMetrics().horizontalAdvance(pill.text()) + 8
    window.thumbnail_manager.progress.emit(12345, 23456)   # a longer count keeps fitting
    app.processEvents()
    assert pill.pill_rect().width() >= pill.fontMetrics().horizontalAdvance(pill.text()) + 8


def test_progress_pill_keeps_its_width_for_any_text(modern, app):
    """The pill's width is fixed by its template, so text wider than it
    (through set_progress, the inherited setter or a property write) never
    outgrows the menu bar's corner, which Qt would not re-lay; it is
    elided, and the tooltip shows the whole current text."""
    pill = modern.shell.thumbnail_pill
    modern.thumbnail_manager.progress.emit(551, 3124)
    app.processEvents()
    hint = pill.sizeHint()
    writers = {"Thumbnails 1234567890 / 9876543210": lambda text: pill.set_progress(text, 0.5),
               "Thumbnails 2345678901 / 8765432109": pill.setText,
               "Thumbnails 3456789012 / 7654321098": lambda text: pill.setProperty("text", text)}
    for wide, write in writers.items():
        write(wide)
        app.processEvents()
        assert pill.text() == wide
        assert pill.sizeHint() == hint
        assert QRect(0, 0, pill.width(), pill.height()).contains(pill.pill_rect().toAlignedRect())
        assert modern.menuBar().rect().contains(pill.geometry())
        center = pill.pill_rect().center().toPoint()
        pill.event(QHelpEvent(QEvent.Type.ToolTip, center, pill.mapToGlobal(center)))
        assert QToolTip.text() == wide
        QToolTip.hideText()
        assert pill.shown_text() != wide and pill.shown_text().endswith("…")
    pill.set_progress("Thumbnails 12345 / 23456", 0.5)          # a template-wide count is not elided
    assert pill.shown_text() == pill.text()


def test_an_empty_progress_pill_leaves_the_tooltip_to_its_parent(modern, app):
    """With no text the pill ignores the tooltip event, as Qt asks, so the
    event can reach the parent."""
    pill = modern.shell.thumbnail_pill
    pill.setText("")
    center = pill.rect().center()
    event = QHelpEvent(QEvent.Type.ToolTip, center, pill.mapToGlobal(center))
    pill.event(event)
    assert not event.isAccepted()


def test_progress_update_keeps_the_open_menu_active(modern, app):
    """A progress update while a menu is open leaves the menu bar's active
    menu alone, so arrow keys still move between menus."""
    bar = modern.menuBar()
    edit = next(action for action in bar.actions() if action.menu() and "Edit" in action.text())
    bar.setActiveAction(edit)
    app.processEvents()
    modern.shell.thumbnail_pill.set_progress("Thumbnails 1234567890 / 9876543210", 0.5)
    app.processEvents()
    assert bar.activeAction() is edit
    edit.menu().hide()
    app.processEvents()


@pytest.mark.parametrize("stage", ("binding", "layout"))
def test_rolled_back_switch_gives_the_pill_its_corner_back(modern, app, stage):
    """Legacy takes the menu bar's corner in bind(); a switch that fails
    then, before Modern is unmounted (layout), or before Legacy binds, still
    leaves Modern's progress pill there, showing the current progress."""
    window = modern
    shell = window.shell
    window.thumbnail_manager.progress.emit(551, 3124)
    app.processEvents()
    window.interface_switcher.faults[stage] = "corner rollback"
    ok, message = switch(window, app, "legacy", workspace=WORKSPACE_2D)
    assert not ok and "corner rollback" in message
    app.processEvents()
    bar = window.menuBar()
    assert window.shell is shell
    assert bar.cornerWidget(Qt.TopRightCorner) is shell.thumbnail_pill
    assert shell.thumbnail_pill.isVisible() and shell.thumbnail_pill.text() == "Thumbnails 551 / 3124"
    assert tk.DARK.rail in bar.styleSheet()


# 5: no chip grid over the view ----------------------------------------------------

def test_layers_are_a_menu_beside_the_camera_chips(modern, app):
    shell = modern.shell
    assert not hasattr(shell, "layer_chips")
    assert [group.objectName() for group in shell.overlay_groups] == [
        "cameraChips", "keyHintStrip", "minimap", "toastHost"]
    chips = shell.camera_chips
    assert chips.layers_button.menu() is shell.layer_menu
    assert all(action.isCheckable() for action in shell.layer_menu.actions())
    before = modern.controllers.view.get("fog_visible")
    action = shell.layer_menu.items["fog"]
    if action.isEnabled():
        action.trigger()
        assert modern.controllers.view.get("fog_visible") is not before


# 6: the hint bubble -------------------------------------------------------------

def test_hint_bubble_opens_inside_the_view_clear_of_the_rail_and_chips(modern, app):
    shell = modern.shell
    shell.hint.book.reset()
    assert shell.activate_entry("Texture") and shell.hint.isVisible()
    app.processEvents()
    hint = shell.hint.frameGeometry()

    def global_rect(widget):
        return QRect(widget.mapToGlobal(QPoint(0, 0)), widget.size())
    assert not hint.intersects(global_rect(shell.rail))
    assert not hint.intersects(global_rect(shell.context_bar))
    assert not hint.intersects(global_rect(shell.camera_chips))
    assert global_rect(modern.view_host.shortcut_owner()).contains(hint.topLeft())
    from tededit.ui.hints import HINT_MESSAGE_WIDTH
    widest = shell.hint.maximumWidth()
    assert shell.hint.message.width() >= min(HINT_MESSAGE_WIDTH, widest - 24)   # not a narrow column
    shell.hint.close_hint()


# 7: the minimap -------------------------------------------------------------------

def test_minimap_scales_with_the_view_and_takes_the_map_shape(modern, app):
    shell = modern.shell
    minimap = shell.minimap
    for size in ((1600, 900), (1024, 768)):
        modern.resize(*size)
        app.processEvents()
        shell.overlays.layout()
        stack = minimap.parentWidget()
        assert max(minimap.width(), minimap.height()) <= 170
        assert minimap.width() * minimap.height() <= .15 * stack.width() * stack.height() + 1
        x0, y0, x1, y1 = minimap.snapshot.bounds
        assert minimap.width() / minimap.height() == pytest.approx((x1 - x0) / (y1 - y0), rel=.06)
        assert not shell.key_hint_strip.geometry().intersects(minimap.geometry())


@pytest.mark.parametrize("ratio", (1.0, 1.25, 1.5, 2.0))
@pytest.mark.parametrize("shape", ((12, 1), (1, 12), (3, 2)))
def test_minimap_keeps_a_narrow_maps_shape(modern, app, monkeypatch, shape, ratio):
    """File New offers maps as narrow as 12 x 1: both sides are sized
    together, on whole device pixels at every scaling, so the minimap keeps
    that shape (and the 170 px cap) after the view host's snapping."""
    import dataclasses
    from tededit.ui.minimap import ASPECT_TOLERANCE, MAX_SIDE
    from tededit.ui.view_host import ViewportOverlays
    monkeypatch.setattr(QWidget, "devicePixelRatioF", lambda _widget: ratio)
    step = ViewportOverlays._device_step(ratio)
    shell = modern.shell
    minimap = shell.minimap
    columns, rows = shape
    minimap.snapshot = dataclasses.replace(minimap.snapshot, bounds=(0., 0., columns * 1024., rows * 1024.))
    for size in ((1600, 900), (1024, 768)):
        modern.resize(*size)
        app.processEvents()
        shell.overlays.layout()
        width, height = minimap.width(), minimap.height()
        where = (ratio, size, width, height)
        assert max(width, height) <= MAX_SIDE, where
        assert width % step == 0 and height % step == 0, where
        assert width / height == pytest.approx(columns / rows, rel=ASPECT_TOLERANCE), where


@pytest.mark.parametrize("aspect", [12., 1 / 12, 1.5, 1.])
@pytest.mark.parametrize("step", [1, 2, 4])
def test_fit_shape_keeps_the_aspect_at_every_budget(aspect, step):
    """Every long-side budget the view can hand the minimap (its 96-170 px
    range) gets step-aligned sides within the aspect tolerance, never over
    the budget: a 136 px budget at 125% once gave 136 x 12 for a 12 x 1 map."""
    from tededit.ui.minimap import ASPECT_TOLERANCE, fit_shape
    target = max(aspect, 1 / aspect)
    for side in range(96, 171):
        long, short = fit_shape(side, aspect, step)
        assert 0 < short <= long <= side and long % step == 0 and short % step == 0, (side, long, short)
        assert long / short == pytest.approx(target, rel=ASPECT_TOLERANCE), (side, long, short)


def test_minimap_uses_texture_colours_and_never_paints_a_black_void():
    from types import SimpleNamespace
    from tededit.ui.minimap import NEUTRAL, capture_minimap, render_minimap
    layers = np.zeros((33, 33), np.uint8)
    layers[:, 17:] = 1
    light = np.zeros((33, 33), np.uint8)      # unbaked: the old render went black here
    doc = SimpleNamespace(heights=np.zeros((33, 33)), layers=layers, light=light, height_scale=1.,
                          kind="land", space_extent=None, width=33, height=33)
    plain = render_minimap(capture_minimap(doc, 0), lambda: False)
    assert plain[..., :3].mean() > 60                                   # no black void
    centre = plain[128, 64, :3].astype(float)
    assert np.allclose(centre / centre.max(), np.array(NEUTRAL) / max(NEUTRAL), atol=.08)   # neutral, not false colour
    colours = ((200., 60., 40.), (40., 80., 200.))
    tinted = render_minimap(capture_minimap(doc, 0, colours), lambda: False)
    left, right = tinted[128, 32, :3].astype(float), tinted[128, 224, :3].astype(float)
    assert left[0] > left[2] and right[2] > right[0]                    # each slot in its own texture colour


def test_minimap_follows_the_slot_thumbnails(modern, app):
    minimap = modern.shell.minimap
    texture = modern.controllers.texture
    doc = modern.document
    names = tuple(doc.layer_names)
    slot = next(i for i, name in enumerate(names) if name)
    image = np.zeros((16, 16, 4), np.uint8)
    image[..., 0], image[..., 3] = 220, 255
    texture.set_thumbnails(names, {slot: image})
    app.processEvents()
    minimap.refresh()
    assert minimap.snapshot.colours is not None
    assert minimap.snapshot.colours[slot] == pytest.approx((220., 0., 0.))


# 8: the browser per tool ----------------------------------------------------------

def test_browser_collapses_in_tools_that_do_not_use_it_and_remembers_each(modern, app):
    from tededit.ui.shells.modern import BROWSER_COLLAPSED
    shell = modern.shell
    browser = shell.browser
    assert BROWSER_COLLAPSED == {"Cinematics", "Environment", "Water", "AI Zones", "Passability"}
    for entry in ENTRIES:
        assert shell.activate_entry(entry), entry
        assert browser.collapsed == (entry in BROWSER_COLLAPSED), entry
    assert shell.activate_entry("Water") and browser.collapsed
    browser.toggle_collapsed()                 # opened in Water
    assert shell.activate_entry("Objects") and not browser.collapsed
    browser.toggle_collapsed()                 # closed in Objects
    assert shell.activate_entry("Cinematics") and browser.collapsed
    assert shell.activate_entry("Water") and not browser.collapsed
    assert shell.activate_entry("Objects") and browser.collapsed
    layout = shell.save_layout()
    shell.browser_states.clear()
    assert shell.restore_layout(layout)
    assert shell.activate_entry("Water") and not browser.collapsed


def test_browser_states_survive_a_new_window_through_the_settings(make_window, app, feature_map):
    """The per-entry states persist the way a user's next start reads them:
    the switch to Legacy writes the layout to the (temporary ini) QSettings,
    and a new window's Modern shell restores it."""
    window = make_window()
    window.show_document(feature_map[0])
    assert switch(window, app, "modern")[0]
    shell = window.shell
    assert shell.activate_entry("Water") and shell.browser.collapsed
    shell.browser.toggle_collapsed()                 # opened in Water
    assert shell.activate_entry("Objects") and not shell.browser.collapsed
    shell.browser.toggle_collapsed()                 # closed in Objects
    assert shell.activate_entry("Height") and not shell.browser.collapsed
    assert switch(window, app, "legacy", workspace=WORKSPACE_2D)[0]
    assert window.settings.value("modernLayout")
    window.close()

    reopened = make_window()
    reopened.show_document(feature_map[0])
    assert reopened.settings.value("modernLayout")
    assert switch(reopened, app, "modern")[0]
    shell = reopened.shell
    assert shell.activate_entry("Water") and not shell.browser.collapsed
    assert shell.activate_entry("Objects") and shell.browser.collapsed
    assert shell.activate_entry("Height") and not shell.browser.collapsed
    assert shell.activate_entry("Cinematics") and shell.browser.collapsed   # untouched: its default


# 9-11: the themed widgets ----------------------------------------------------------

def themed_widget(cls, variant, *args):
    root = QWidget()
    widget = cls(*args, root) if args else cls(root)
    theme.apply_theme(root, variant)
    root.resize(200, 60)
    widget.resize(120, 26)
    return root, widget


def ink(image, colour, tolerance=40):
    target = np.array([int(colour[i:i+2], 16) for i in (1, 3, 5)])
    return np.abs(image - target).sum(axis=2) <= tolerance


@pytest.mark.parametrize("variant", ("dark", "light"))
def test_spin_box_steppers_draw_chevrons(app, variant):
    from PySide6.QtWidgets import QAbstractSpinBox, QSpinBox, QStyle, QStyleOptionSpinBox
    root, spin = themed_widget(QSpinBox, variant)
    spin.setValue(5)
    root.show(); app.processEvents()
    option = QStyleOptionSpinBox()
    spin.initStyleOption(option) if hasattr(spin, "initStyleOption") else None
    image = pixels(spin)
    palette = tk.tokens(variant).palette
    up = spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxUp, spin)
    stepper = image[:, max(0, up.left()):up.right()]
    assert ink(stepper, palette.text).sum() >= 6, "no chevron in the steppers"
    assert spin.buttonSymbols() == QAbstractSpinBox.ButtonSymbols.UpDownArrows
    root.deleteLater()


@pytest.mark.parametrize("variant", ("dark", "light"))
def test_check_boxes_and_combo_arrows_are_drawn_in_the_tokens(app, variant):
    from PySide6.QtWidgets import QCheckBox, QComboBox
    palette = tk.tokens(variant).palette
    root, check = themed_widget(QCheckBox, variant)
    check.setChecked(True)
    root.show(); app.processEvents()
    assert ink(pixels(check), palette.accent).sum() > 60          # a filled accent box, not a tiny square
    root.deleteLater()
    root, combo = themed_widget(QComboBox, variant)
    combo.addItems(["circle", "square"])
    root.show(); app.processEvents()
    image = pixels(combo)
    assert ink(image[:, -22:], palette.text).sum() >= 4           # the chevron
    root.deleteLater()


def test_slider_tracks_contrast_and_scrollbars_have_no_arrows(app):
    from PySide6.QtWidgets import QListWidget, QStyle, QStyleOptionSlider
    from tededit.ui.theme.qss import stylesheet

    def luminance(colour):
        r, g, b = (int(colour[i:i+2], 16) for i in (1, 3, 5))
        return .299*r + .587*g + .114*b
    for variant in ("dark", "light"):
        t = tk.tokens(variant)
        assert abs(luminance(t.palette.track) - luminance(t.palette.window)) >= 40, variant
        sheet = stylesheet(t)
        assert f"::groove:horizontal {{ height: 4px; background: {t.palette.track}" in sheet
    root, view = themed_widget(QListWidget, "dark")
    view.addItems([str(i) for i in range(100)])
    view.resize(120, 80)
    root.show(); app.processEvents()
    bar = view.verticalScrollBar()
    option = QStyleOptionSlider()
    bar.initStyleOption(option)
    for sub in (QStyle.SubControl.SC_ScrollBarAddLine, QStyle.SubControl.SC_ScrollBarSubLine):
        rect = bar.style().subControlRect(QStyle.ComplexControl.CC_ScrollBar, option, sub, bar)
        assert rect.isEmpty() or rect.height() <= 0 or rect.width() <= 0, sub
    root.deleteLater()


# 12: joined segments --------------------------------------------------------------

def test_mode_choices_are_one_joined_segmented_control(app):
    from tededit.controllers.schema import Choice
    from tededit.ui.theme.widgets import SegmentedControl
    root = QWidget()
    control = SegmentedControl([Choice(v, v) for v in ("Draw", "Sample", "Fill", "Polygon")], root)
    theme.apply_theme(root)
    control.resize(control.sizeHint())
    root.show(); app.processEvents()
    buttons = control.buttons
    for left, right in zip(buttons, buttons[1:]):
        assert left.geometry().right() + 1 == right.x()           # abutting, no gaps
    assert buttons[0].corners == {"tl", "bl"} and buttons[-1].corners == {"tr", "br"}
    assert all(not b.corners for b in buttons[1:-1]) and all("left" in b.shared for b in buttons[1:])
    root.deleteLater()
    # Outside the Modern theme (a Legacy dock's shared panel) the segments keep their gaps.
    legacy = SegmentedControl([Choice(v, v) for v in ("Draw", "Sample")])
    legacy.resize(legacy.sizeHint())
    legacy.show(); app.processEvents()
    assert legacy.layout().spacing() > 0
    assert legacy.buttons[0].geometry().right() + 1 < legacy.buttons[1].x()
    legacy.deleteLater()


def test_height_operations_wrap_into_a_regular_grid(app):
    from tededit.controllers.schema import Choice
    from tededit.ui.theme.widgets import SegmentedControl
    root = QWidget()
    names = ("Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise", "Terrace", "Ramp", "Plateau",
             "Protect", "Path")
    control = SegmentedControl([Choice(v, v) for v in names], root)
    control.set_wrapping()
    theme.apply_theme(root)
    width = max(b.sizeHint().width() for b in control.buttons) * 3 + 10
    control.resize(width, control.layout().heightForWidth(width))
    control.layout().setGeometry(control.rect())
    widths = {b.width() for b in control.buttons}
    assert max(widths) - min(widths) <= 1                         # regular cells
    columns = len({b.x() for b in control.buttons})
    assert columns == 3 and len({b.y() for b in control.buttons}) == 4
    root.deleteLater()


def test_legacy_docks_carry_no_modern_styling(make_window, app, feature_map):
    """Legacy's docks share Modern's builders (build_control, the Check and
    Gameplay panels); none of their real descendants takes the Modern theme,
    so this milestone's sliders, scrollbars, steppers and segments never reach
    Legacy, before or after a round trip through Modern."""
    from tededit.controllers.terrain import TOOL_NAMES
    from tededit.ui.theme import THEME_PROPERTY
    window = make_window()
    window.show_document(feature_map[0])
    session = window.controllers.session_controller

    def styled() -> list[str]:
        for name in TOOL_NAMES:        # every tool's lazy groups get built
            session.set("tool", name, force=True)
        app.processEvents()
        found = []
        for name, dock in window.shell.docks.items():
            for widget in (dock, *dock.findChildren(QWidget)):
                if widget.property(THEME_PROPERTY) == "modern" or widget.property("tedThemeSheet"):
                    found.append(f"{name}: {type(widget).__name__} {widget.objectName()}")
        return found

    assert window.shell.name == "legacy"
    assert not styled()
    assert switch(window, app, "modern")[0]
    assert switch(window, app, "legacy", workspace=WORKSPACE_2D)[0]
    assert not styled()


# 13: long names keep their start -------------------------------------------------------

def test_long_choice_names_elide_at_the_right(app):
    from tededit.controllers.schema import Choice
    from tededit.ui.theme.widgets import SearchableChoice
    name = "ABSTRACT_BACTA_TANK (xml)"
    for themed_tree in (True, False):
        root = QWidget()
        choice = SearchableChoice([Choice(name, name)], root)
        if themed_tree:
            theme.apply_theme(root)
        choice.set_binding_value(name)
        choice.resize(110, 28)
        root.show(); app.processEvents()
        edit = choice.combo.lineEdit()
        edit.clearFocus(); app.processEvents()     # the name as shown once editing ends
        shown = edit.displayed_text()
        if themed_tree:
            assert shown.endswith("…") and name.startswith(shown[:-1]) and len(shown) > 4
        else:
            assert shown == name                                   # Legacy unchanged
        root.deleteLater()


# 21: the light theme covers the window chrome -------------------------------------------

def test_caption_colours_convert_to_colorref(app):
    from tededit.ui.theme import DWM_COLOR_DEFAULT, _colorref
    assert _colorref("#e6e8eb") == 0x00EBE8E6   # 0x00bbggrr
    assert _colorref(None) == DWM_COLOR_DEFAULT
    assert not theme.set_title_bar_dark(QWidget(), False, "#e6e8eb", "#1d2126")   # offscreen: unavailable


def _modern_menu_sheet(menu: QWidget | None) -> str:
    """The sheet ``menu`` is styled by: its own or its menu bar menu's."""
    while menu is not None and not menu.styleSheet():
        menu = menu.parentWidget()
    return menu.styleSheet() if menu is not None else ""


def test_renderer_submenu_popped_alone_takes_the_modern_sheet(modern, app):
    """The renderer-failure link pops the renderer submenu on its own, with
    the Settings menu never opened; Legacy gets the prior sheet back."""
    menu = modern.renderer_menu
    assert _modern_menu_sheet(menu) == ""
    modern._failure_link("renderer")
    app.processEvents()
    assert menu.isVisible() and tk.DARK.window in _modern_menu_sheet(menu)
    menu.hide()
    assert switch(modern, app, "legacy")[0]
    assert _modern_menu_sheet(menu) == ""


def test_menu_open_across_a_swap_follows_the_shell(modern, app):
    menu = modern.view_menu
    assert switch(modern, app, "legacy")[0]
    menu.popup(modern.mapToGlobal(modern.rect().center()))
    app.processEvents()
    assert menu.isVisible() and _modern_menu_sheet(menu) == ""
    assert switch(modern, app, "modern")[0]
    assert menu.isVisible(), "a swap closed the open menu"
    assert tk.DARK.window in _modern_menu_sheet(menu)
    menu.hide()


def test_menu_open_across_a_rollback_keeps_the_modern_sheet(modern, app, monkeypatch):
    from tededit.ui.shells.legacy import LegacyShell
    menu = modern.view_menu
    menu.popup(modern.mapToGlobal(modern.rect().center()))
    app.processEvents()
    assert tk.DARK.window in _modern_menu_sheet(menu)

    def fail_layout(self: LegacyShell) -> None:
        raise RuntimeError("layout rollback")

    # Fails after Modern's unmount gave the menu its prior sheet back.
    monkeypatch.setattr(LegacyShell, "layout_ready", fail_layout)
    ok, message = switch(modern, app, "legacy")
    assert not ok and "layout rollback" in message
    assert modern.shell.name == "modern"
    assert menu.isVisible(), "a rollback closed the open menu"
    assert tk.DARK.window in _modern_menu_sheet(menu)
    menu.hide()


def test_light_theme_covers_menu_bar_cards_and_minimap(modern, app):
    shell = modern.shell
    bar = modern.menuBar()
    assert tk.DARK.rail in bar.styleSheet()
    assert shell.apply_variant("light")
    app.processEvents()
    assert tk.LIGHT.rail in bar.styleSheet() and tk.DARK.rail not in bar.styleSheet()
    # The browser's waiting cards and the minimap frame in light colours.
    browser = shell.browser
    assert browser.property("tedThemeVariant") == "light"
    delegate: _AssetDelegate = browser.view.itemDelegate()
    card: AssetCard = AssetCard("Waiting prop", "land")
    image: QImage = QImage(GRID_THUMBNAIL_SIZE_PX, GRID_THUMBNAIL_SIZE_PX, QImage.Format.Format_RGB32)
    image.fill(0)
    painter: QPainter = QPainter(image)
    delegate._draw_thumbnail(painter, browser.model.generic, card, image.rect())
    painter.end()
    assert QImage.pixelColor(image, 50, 30).name() == tk.LIGHT.surface_raised
    minimap = shell.minimap
    frame = minimap.grab().toImage()
    assert frame.pixelColor(0, minimap.height() // 2).name() == tk.LIGHT.border
    assert shell.apply_variant("dark")
    from test_ui_interface_switch import switch as swap
    assert swap(modern, app, "legacy")[0]
    assert bar.styleSheet() == ""                                  # Legacy's menu bar untouched
