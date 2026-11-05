"""Modern theme: tokens, QSS, QStyle, custom widgets and the theme-leak check (§5, §8.6)."""

import re
from collections import Counter
from dataclasses import fields

import pytest
import shiboken6
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from tededit.ui import theme
from tededit.ui.theme import tokens as tk
from tededit.ui.theme.qss import stylesheet
from tededit.ui.theme.style import ModernStyle, modern_style
from tededit.ui.theme.widgets import RailButton, StatusStrip
from test_ui_smoke import app  # noqa: F401  (offscreen)

HEX = re.compile(r"^#[0-9a-f]{6}$")


@pytest.fixture(autouse=True)
def dark_default():
    """apply_theme's default variant is the live session's (Decision 14); a
    window or golden scene left in light elsewhere must not reach here."""
    theme.set_default_variant("dark")
    yield
    theme.set_default_variant("dark")


def test_dark_and_light_define_every_colour():
    for palette in (tk.DARK, tk.LIGHT):
        for field in fields(tk.Palette):
            assert HEX.match(getattr(palette, field.name)), field.name
    assert tk.DARK != tk.LIGHT
    assert tk.tokens().variant == "dark" and tk.tokens("light").palette is tk.LIGHT
    with pytest.raises(ValueError):
        tk.tokens("sepia")


def test_scales_and_shell_metrics():
    assert list(tk.SPACING) == sorted(tk.SPACING) and tk.SPACING[0] == 0
    assert tk.TYPE_SCALE["caption"] < tk.TYPE_SCALE["body"] < tk.TYPE_SCALE["title"] < tk.TYPE_SCALE["heading"]
    assert tk.RADII["small"] < tk.RADII["medium"] < tk.RADII["large"]
    assert (tk.RAIL_WIDTH, tk.CONTEXT_BAR_HEIGHT, tk.MIN_MODERN_SIZE) == (56, 44, (1024, 768))


def test_stylesheet_is_scoped_generated_and_flat():
    dark, light = stylesheet(tk.tokens("dark")), stylesheet(tk.tokens("light"))
    assert dark != light
    assert tk.DARK.window in dark and tk.DARK.accent in dark and tk.LIGHT.window in light
    assert '[tedTheme="modern"]' in dark
    for banned in ("shadow", "blur"):
        assert banned not in dark.lower()


def test_style_is_fusion_based_and_reads_tokens(app):
    style = modern_style()
    assert isinstance(style, ModernStyle) and style is modern_style()
    assert style.baseStyle().name().lower() == "fusion"
    palette = style.qpalette()
    assert palette.window().color().name() == tk.DARK.window
    assert palette.highlight().color().name() == tk.DARK.accent


def _tree():
    root = QFrame()
    layout = QVBoxLayout(root)
    layout.addWidget(QLabel("a"))
    layout.addWidget(QPushButton("b"))
    scroll = QScrollArea()
    scroll.setWidget(QLabel("inside"))
    layout.addWidget(scroll)
    return root


def test_apply_theme_marks_every_widget_and_leaves_legacy_alone(app):
    before_style, before_sheet = app.style().name(), app.styleSheet()
    legacy = QPushButton("legacy")
    root = _tree()
    assert theme.unthemed_widgets(root)              # nothing themed yet
    theme.apply_theme(root)
    assert theme.unthemed_widgets(root) == []
    assert root.property(theme.THEME_PROPERTY) == "modern"
    assert root.palette().window().color().name() == tk.DARK.window
    assert root.findChild(QPushButton).property("tedThemeVariant") == "dark"
    assert (app.style().name(), app.styleSheet()) == (before_style, before_sheet)
    assert legacy.style() is not modern_style() and legacy.property(theme.THEME_PROPERTY) is None
    late = QLabel("late", root)                      # added after theming: a leak
    assert theme.unthemed_widgets(root) == [late]
    theme.themed(late)
    assert theme.unthemed_widgets(root) == []
    root.deleteLater()
    legacy.deleteLater()


def test_exempt_subtrees_are_not_reported(app):
    root = _tree()
    view = QWidget(root)
    QLabel("view child", view)
    theme.apply_theme(root)
    view.setProperty(theme.THEME_PROPERTY, None)
    for child in view.findChildren(QWidget):
        child.setProperty(theme.THEME_PROPERTY, None)
    assert set(theme.unthemed_widgets(root)) == {view, *view.findChildren(QWidget)}
    assert theme.unthemed_widgets(root, exempt=(view,)) == []
    root.deleteLater()


def test_theme_batch_styles_each_widget_once_and_only_the_ownership_root(app, monkeypatch):
    styled, sheets = Counter(), Counter()
    set_style, set_sheet = QWidget.setStyle, QWidget.setStyleSheet

    def style(widget, value):
        styled[widget] += 1
        assert value is modern_style()
        return set_style(widget, value)

    def sheet(widget, value):
        sheets[widget] += 1
        return set_sheet(widget, value)

    monkeypatch.setattr(QWidget, "setStyle", style)
    monkeypatch.setattr(QWidget, "setStyleSheet", sheet)
    root = QFrame()
    with theme.theme_batch():
        child = QFrame(root)
        theme.apply_theme(child)
        with theme.theme_batch():
            grandchild = QPushButton("late in construction", child)
            theme.apply_theme(grandchild)
            theme.apply_theme(child)
        theme.apply_theme(root)
    assert theme.unthemed_widgets(root) == []
    assert styled == {root: 1}
    assert sheets == {root: 1}
    theme.apply_theme(root)
    theme.apply_theme(child)
    assert sum(styled.values()) == 1 and sheets == {root: 1}
    late = QLabel("new subtree", child)
    theme.apply_theme(late)
    assert styled[late] == 0 and sheets == {root: 1}
    assert theme.unthemed_widgets(root) == []
    root.deleteLater()


def test_failed_theme_batch_does_not_hold_widgets_or_defer_the_next_tree(app):
    root = QFrame()
    with pytest.raises(RuntimeError, match="construction"):
        with theme.theme_batch():
            theme.apply_theme(root)
            raise RuntimeError("construction")
    assert root.property(theme.THEME_PROPERTY) is None
    theme.apply_theme(root)
    assert theme.unthemed_widgets(root) == []
    root.deleteLater()


def test_theme_batch_with_a_deleted_root_still_themes_and_unmarks_the_rest(app):
    """A queued root deleted before the batch ends must not stop the others:
    a survivor left marked pending would stay exempt from Classic for good."""
    deleted, survivor = QFrame(), QFrame()
    QLabel(survivor)
    with theme.theme_batch():
        theme.apply_theme(deleted)
        theme.apply_theme(survivor)
        shiboken6.delete(deleted)
    assert survivor.property(theme.THEME_PENDING_PROPERTY) is None
    assert theme.unthemed_widgets(survivor) == []
    survivor.deleteLater()


def test_rail_button_is_custom_painted_and_fits_the_rail(app):
    button = RailButton("Height", "1")
    theme.themed(button)
    button.resize(button.sizeHint())
    assert button.isCheckable() and button.sizeHint().width() <= tk.RAIL_WIDTH
    assert button.toolTip() == "Height (1)" and button.accessibleName() == "Height"
    button.deferred = True
    assert not button.grab().isNull()                # paints offscreen without error
    button.setChecked(True)
    assert not button.grab().isNull()


def test_status_strip_segments(app):
    strip = StatusStrip()
    theme.themed(strip)
    strip.resize(600, strip.sizeHint().height())
    strip.set_segment("renderer", "Direct3D 9 · 16.6 ms")
    strip.set_segment("cursor", "x 10 y 20")
    strip.set_segment("renderer", "OpenGL")
    assert list(strip.segments) == ["renderer", "cursor"] and strip.segment("renderer") == "OpenGL"
    assert strip.sizeHint().height() == tk.STATUS_HEIGHT
    assert not strip.grab().isNull()
