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
    ))
