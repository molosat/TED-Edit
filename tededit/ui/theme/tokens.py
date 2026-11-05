"""Modern UI design tokens (§5): one set, dark default, light variant.
Elevation is a surface step (a lighter or darker fill), never a shadow."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    window: str
    surface: str
    surface_raised: str
    border: str
    text: str
    text_muted: str
    accent: str
    accent_text: str
    focus: str
    danger: str
    warning: str
    success: str
    rail: str
    rail_active: str
    track: str          # slider grooves, scrollbar handles and unchecked box borders


DARK = Palette(window="#16191d", surface="#1d2126", surface_raised="#252a30", border="#323840",
               text="#e3e6ea", text_muted="#9aa3ad", accent="#4c9be8", accent_text="#0b1622",
               focus="#7cb8f2", danger="#e5534b", warning="#d9a33c", success="#57ab5a",
               rail="#121417", rail_active="#2a3340", track="#4f5864")
LIGHT = Palette(window="#f4f5f7", surface="#ffffff", surface_raised="#eceef1", border="#cfd4da",
                text="#1d2126", text_muted="#5b6570", accent="#1f6fc5", accent_text="#ffffff",
                focus="#2f80d8", danger="#c9372c", warning="#a86f00", success="#2f7d32",
                rail="#e6e8eb", rail_active="#d3dbe6", track="#a9b1bb")

SPACING = (0, 2, 4, 8, 12, 16, 24, 32)
TYPE_SCALE = {"caption": 11, "body": 13, "title": 15, "heading": 18}
RADII = {"small": 3, "medium": 6, "large": 10}
ELEVATION = {"flat": 0, "raised": 1, "overlay": 2}

RAIL_WIDTH = 56
CONTEXT_BAR_HEIGHT = 44
STATUS_HEIGHT = 24
MIN_MODERN_SIZE = (1024, 768)


@dataclass(frozen=True)
class Tokens:
    variant: str
    palette: Palette
    spacing: tuple
    type_scale: dict
    radii: dict
    elevation: dict
    font_family: str = "Segoe UI"

    def surface(self, level):
        """The fill for an elevation level (no shadows anywhere)."""
        return (self.palette.window, self.palette.surface, self.palette.surface_raised)[self.elevation[level]]


def tokens(variant="dark"):
    palettes = {"dark": DARK, "light": LIGHT}
    if variant not in palettes:
        raise ValueError(f"Unknown theme variant: {variant!r}")
    return Tokens(variant, palettes[variant], SPACING, dict(TYPE_SCALE), dict(RADII), dict(ELEVATION))
