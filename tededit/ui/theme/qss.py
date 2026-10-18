"""Generated QSS for the Modern shell. Every rule is scoped to tedTheme="modern"
so Legacy widgets never match, even if a sheet reached them."""

SCOPE = '[tedTheme="modern"]'


def stylesheet(tokens):
    p, s, r, t = tokens.palette, tokens.spacing, tokens.radii, tokens.type_scale
    return "\n".join((
        f'QWidget{SCOPE} {{ background-color: {p.window}; color: {p.text}; '
        f'font-family: "{tokens.font_family}"; font-size: {t["body"]}px; }}',
        f'QFrame#modernRail{SCOPE} {{ background-color: {p.rail}; border-right: 1px solid {p.border}; }}',
        f'QFrame#modernContextBar{SCOPE} {{ background-color: {tokens.surface("flat")}; '
        f'border-bottom: 1px solid {p.border}; }}',
        f'QFrame#modernViewport{SCOPE} {{ background-color: {p.window}; border: none; }}',
        f'QLabel{SCOPE}[role="muted"] {{ color: {p.text_muted}; font-size: {t["caption"]}px; }}',
        f'QLabel{SCOPE}[role="title"] {{ font-size: {t["title"]}px; }}',
        f'QPushButton{SCOPE} {{ background-color: {tokens.surface("raised")}; color: {p.text}; '
        f'border: 1px solid {p.border}; border-radius: {r["medium"]}px; padding: {s[2]}px {s[4]}px; }}',
        f'QPushButton{SCOPE}:hover {{ border-color: {p.accent}; }}',
        f'QPushButton{SCOPE}:focus {{ border-color: {p.focus}; }}',
        f'QPushButton{SCOPE}:disabled {{ color: {p.text_muted}; }}',
        f'QPushButton{SCOPE}[role="primary"] {{ background-color: {p.accent}; color: {p.accent_text}; '
        f'border-color: {p.accent}; }}',
        f'QLineEdit{SCOPE}, QAbstractSpinBox{SCOPE}, QComboBox{SCOPE} {{ background-color: {p.surface}; '
        f'border: 1px solid {p.border}; border-radius: {r["small"]}px; padding: 3px; selection-background-color: {p.accent}; }}',
        f'QLineEdit{SCOPE}:focus, QAbstractSpinBox{SCOPE}:focus, QComboBox{SCOPE}:focus {{ border-color: {p.focus}; }}',
        f'QToolButton{SCOPE} {{ background-color: {p.surface_raised}; border: 1px solid {p.border}; '
        f'border-radius: {r["small"]}px; padding: 4px; }}',
        f'QTabWidget{SCOPE}::pane, QGroupBox{SCOPE} {{ border: 1px solid {p.border}; border-radius: {r["small"]}px; }}',
        f'QGroupBox{SCOPE} {{ margin-top: 22px; }}',
        f'QGroupBox{SCOPE}::title {{ subcontrol-origin: margin; subcontrol-position: top left; '
        f'left: 8px; top: 0px; padding: 0 3px; }}',
        f'QTabBar{SCOPE}::tab {{ background-color: {p.surface}; padding: 6px; }}',
        f'QTabBar{SCOPE}::tab:selected {{ color: {p.accent}; }}',
        f'QSlider{SCOPE}::groove:horizontal {{ height: 4px; background: {p.border}; }}',
        f'QSlider{SCOPE}::handle:horizontal {{ width: 10px; margin: -4px 0; background: {p.accent}; border-radius: 4px; }}',
    ))
