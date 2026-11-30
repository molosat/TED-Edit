"""Generated QSS for the Modern shell. Every rule is scoped to tedTheme="modern"
so Legacy widgets never match, even if a sheet reached them."""

from .tokens import DESTINATION_ROW_PADDING_PX, FOCUS_RING_WIDTH_PX, FONT_WEIGHT_SEMIBOLD, PANEL_ROW_GAP_PX, Tokens

SCOPE = '[tedTheme="modern"]'


def stylesheet(tokens: Tokens) -> str:
    p, s, r, t = tokens.palette, tokens.spacing, tokens.radii, tokens.type_scale
    return "\n".join((
        f'QWidget{SCOPE} {{ background-color: {p.window}; color: {p.text}; '
        f'font-family: "{tokens.font_family}"; font-size: {t["body"]}px; }}',
        f'QFrame#modernRail{SCOPE} {{ background-color: {p.rail}; border-right: 1px solid {p.border}; }}',
        f'QFrame#modernContextBar{SCOPE} {{ background-color: {tokens.surface("flat")}; '
        f'border-bottom: 1px solid {p.border}; }}',
        f'QFrame#modernViewport{SCOPE} {{ background-color: {p.window}; border: none; }}',
        f'QFrame#emptyCanvas{SCOPE} {{ background-color: {p.surface}; border: 1px solid {p.border}; '
        f'border-radius: {r["small"]}px; }}',
        f'QLabel#emptyCanvasTitle{SCOPE} {{ background: transparent; font-size: {t["heading"]}px; '
        f'font-weight: {FONT_WEIGHT_SEMIBOLD}; }}',
        f'QLabel{SCOPE}[role="muted"] {{ color: {p.text_muted}; font-size: {t["caption"]}px; }}',
        f'QLabel{SCOPE}[role="title"], QGroupBox{SCOPE} {{ font-size: {t["title"]}px; '
        f'font-weight: {FONT_WEIGHT_SEMIBOLD}; }}',
        f'QLabel#switchCaption{SCOPE} {{ background: transparent; }}',
        f'QLabel{SCOPE}:disabled {{ color: {p.text_muted}; }}',
        f'QPushButton{SCOPE} {{ background-color: {tokens.surface("raised")}; color: {p.text}; '
        f'border: 1px solid {p.border}; border-radius: {r["medium"]}px; padding: {s[2]}px {s[4]}px; }}',
        f'QPushButton{SCOPE}:hover {{ border-color: {p.accent}; }}',
        f'QPushButton{SCOPE}:focus {{ border-color: {p.focus}; }}',
        f'QPushButton{SCOPE}:disabled {{ color: {p.text_muted}; }}',
        f'QPushButton{SCOPE}[role="primary"] {{ background-color: {p.accent}; color: {p.accent_text}; '
        f'border-color: {p.accent}; }}',
        f'QPushButton#toolDetailsPin{SCOPE} {{ border-width: {FOCUS_RING_WIDTH_PX}px; background: {p.surface}; }}',
        f'QPushButton#toolDetailsPin{SCOPE}:hover {{ background: {p.surface_raised}; }}',
        f'QPushButton#toolDetailsPin{SCOPE}:checked {{ background: {p.accent}; color: {p.accent_text}; '
        f'border-color: {p.accent}; }}',
        f'QPushButton#toolDetailsPin{SCOPE}:checked:hover:!focus {{ border-color: {p.rail_active}; }}',
        f'QPushButton#toolDetailsPin{SCOPE}:focus {{ border-color: {p.focus}; }}',
        f'QPushButton{SCOPE}[assetChoice="true"]:checked {{ background-color: {p.rail_active}; '
        f'border-bottom: {FOCUS_RING_WIDTH_PX}px solid {p.accent}; }}',
        f'QPushButton#statisticsButton{SCOPE} {{ padding-top: 0; padding-bottom: 0; '
        f'border-radius: {r["small"]}px; }}',
        f'QFrame#emptyCanvas QPushButton{SCOPE}:focus, QPushButton#statisticsButton{SCOPE}:focus, '
        f'QPushButton#clearAssetSearch{SCOPE}:focus, QPushButton#openToolDetails{SCOPE}:focus, '
        f'QPushButton{SCOPE}[assetChoice="true"]:focus {{ border: {FOCUS_RING_WIDTH_PX}px solid {p.focus}; }}',
        f'QPushButton{SCOPE}[assetChoice="true"]:checked:focus {{ border-bottom-color: {p.accent}; }}',
        # The agent indicator's Stop button sits in the fixed-height status row.
        f'QPushButton#agentStopButton{SCOPE} {{ padding-top: 0px; padding-bottom: 0px; }}',
        f'QLineEdit{SCOPE} {{ background-color: {p.surface_raised}; '
        f'border: {FOCUS_RING_WIDTH_PX}px solid {p.border}; border-radius: {r["small"]}px; '
        f'padding: {s[1]}px; selection-background-color: {p.accent}; }}',
        f'QLineEdit{SCOPE}:hover:enabled:!focus {{ border-color: {p.track}; }}',
        f'QLineEdit{SCOPE}:focus {{ border-color: {p.focus}; }}',
        f'QLineEdit{SCOPE}:disabled {{ color: {p.text_muted}; background-color: {p.window}; }}',
        # Spin boxes and combos keep native borders: ModernStyle draws their
        # frames, steppers and drop arrows from the tokens and the icon set.
        # Their inner editors are frameless and take the field's fill.
        f'QAbstractSpinBox{SCOPE} QLineEdit{SCOPE}, QComboBox{SCOPE} QLineEdit{SCOPE} {{ border: none; '
        f'background: transparent; padding: 0px; }}',
        f'QToolButton{SCOPE} {{ background-color: {p.surface_raised}; border: 1px solid {p.border}; '
        f'border-radius: {r["small"]}px; padding: 4px; }}',
        f'QTabWidget{SCOPE}::pane, QGroupBox{SCOPE} {{ border: 1px solid {p.border}; border-radius: {r["small"]}px; }}',
        f'QGroupBox{SCOPE} {{ margin-top: 22px; }}',
        f'QGroupBox{SCOPE}::title {{ subcontrol-origin: margin; subcontrol-position: top left; '
        f'left: {PANEL_ROW_GAP_PX}px; top: 0px; padding: 0 {r["small"]}px; }}',
        f'QListWidget#modernHistoryEntries{SCOPE}::item {{ padding-top: {DESTINATION_ROW_PADDING_PX}px; '
        f'padding-bottom: {DESTINATION_ROW_PADDING_PX}px; }}',
        f'QListWidget#modernHistoryEntries{SCOPE}::item:hover:!selected {{ background: {p.surface_raised}; }}',
        f'QTabBar{SCOPE}::tab {{ background-color: {p.surface}; padding: 6px; }}',
        f'QTabBar{SCOPE}::tab:selected {{ color: {p.accent}; }}',
        # Sliders: a visible track, the filled part in the accent, a round knob.
        f'QSlider{SCOPE}::groove:horizontal {{ height: 4px; background: {p.track}; border-radius: 2px; }}',
        f'QSlider{SCOPE}::sub-page:horizontal {{ height: 4px; background: {p.accent}; border-radius: 2px; }}',
        f'QSlider{SCOPE}::handle:horizontal {{ width: 10px; height: 10px; margin: -5px 0; background: {p.text}; '
        f'border: 2px solid {p.accent}; border-radius: 7px; }}',
        f'QSlider{SCOPE}::handle:horizontal:disabled {{ background: {p.text_muted}; border-color: {p.track}; }}',
        f'QSlider{SCOPE}::sub-page:horizontal:disabled {{ background: {p.track}; }}',
        # The spin box steppers, combo drop arrows and menu arrows are left to
        # the style (ModernStyle.drawPrimitive draws them from the icon set):
        # styling those subcontrols here would make Qt draw stock arrows.
        f'QComboBox{SCOPE} QAbstractItemView {{ background-color: {p.window}; border: 1px solid {p.border}; '
        f'selection-background-color: {p.accent}; selection-color: {p.accent_text}; }}',
        f'QToolButton{SCOPE}::menu-button {{ width: 16px; border: none; border-left: 1px solid {p.border}; }}',
        # Room for the menu button beside the text (Qt's documented rule).
        f'QToolButton{SCOPE}[popupMode="1"] {{ padding-right: 20px; }}',
        # Scrollbars: a thin handle on a flat track, no arrow buttons.
        f'QScrollBar{SCOPE}:vertical {{ background: transparent; width: 10px; margin: 0; border: none; }}',
        f'QScrollBar{SCOPE}:horizontal {{ background: transparent; height: 10px; margin: 0; border: none; }}',
        f'QScrollBar{SCOPE}::handle:vertical {{ background: {p.track}; min-height: 24px; border-radius: 3px; '
        f'margin: 2px; }}',
        f'QScrollBar{SCOPE}::handle:horizontal {{ background: {p.track}; min-width: 24px; border-radius: 3px; '
        f'margin: 2px; }}',
        f'QScrollBar{SCOPE}::handle:hover {{ background: {p.text_muted}; }}',
        f'QScrollBar{SCOPE}::add-line, QScrollBar{SCOPE}::sub-line {{ width: 0px; height: 0px; border: none; '
        f'background: none; }}',
        f'QScrollBar{SCOPE}::add-page, QScrollBar{SCOPE}::sub-page {{ background: none; }}',
        f'QCheckBox{SCOPE}, QRadioButton{SCOPE} {{ spacing: 6px; }}',
        *menu_rules(tokens, SCOPE),
    ))


def menu_rules(tokens: Tokens, scope: str = "") -> tuple[str, ...]:
    """Menus (the view's Layers menu, and the menu bar's menus while Modern
    is mounted): a flat surface, an accent row highlight, check boxes as
    rounded boxes filled in the accent when on."""
    p, r = tokens.palette, tokens.radii
    return (
        f'QMenu{scope} {{ background-color: {p.window}; color: {p.text}; border: 1px solid {p.border}; '
        f'padding: 4px; }}',
        f'QMenu{scope}::item {{ background: transparent; padding: 5px 24px 5px 10px; border-radius: {r["small"]}px; }}',
        f'QMenu{scope}::item:selected {{ background-color: {p.accent}; color: {p.accent_text}; }}',
        f'QMenu{scope}::item:disabled {{ color: {p.text_muted}; background: transparent; }}',
        f'QMenu{scope}::separator {{ height: 1px; background: {p.border}; margin: 4px 6px; }}',
        f'QMenu{scope}::indicator {{ width: 12px; height: 12px; margin-left: 6px; border: 1px solid {p.track}; '
        f'border-radius: {r["small"]}px; background: {p.surface}; }}',
        f'QMenu{scope}::indicator:checked {{ background: {p.accent}; border-color: {p.accent}; }}',
        f'QMenu{scope}::indicator:disabled {{ border-color: {p.border}; }}',
        f'QMenu{scope}::item:checked, QMenu{scope}::item:unchecked {{ padding-left: 26px; }}',
    )


def menubar_stylesheet(tokens: Tokens) -> str:
    """The main window's menu bar while the Modern shell is mounted (the
    window and its menu bar are shared with Legacy, so the shell sets this
    on mount and clears it on unmount). Its menus are the window's, not the
    bar's, and take window_menu_stylesheet when they open."""
    p = tokens.palette
    return "\n".join((
        f'QMenuBar {{ background-color: {p.rail}; color: {p.text}; border-bottom: 1px solid {p.border}; '
        f'font-family: "{tokens.font_family}"; font-size: {tokens.type_scale["body"]}px; }}',
        f'QMenuBar::item {{ background: transparent; padding: 4px 10px; border-radius: {tokens.radii["small"]}px; }}',
        f'QMenuBar::item:selected {{ background-color: {p.rail_active}; }}',
        f'QMenuBar::item:pressed {{ background-color: {p.rail_active}; color: {p.accent}; }}',
    ))


def window_menu_stylesheet(tokens: Tokens) -> str:
    """A menu bar menu (and its submenus) opened while the Modern shell is mounted."""
    return "\n".join(menu_rules(tokens))
