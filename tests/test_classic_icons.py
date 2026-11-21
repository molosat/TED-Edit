"""Classic toolbar art is repository SVG and renders at fractional DPI scales.
These checks inspect vector assets and QIcon output, never original-editor art.
"""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match test arguments.

from pathlib import Path
from xml.etree import ElementTree

import pytest
from PySide6.QtCore import QSize
from PySide6.QtGui import QIcon, QImage
from PySide6.QtWidgets import QApplication
from test_ui_shells import app  # noqa: F401

from tededit.ui.classic.pages import PAGES
from tededit.ui.classic.toolbars import (
    ANIMATION_ICON,
    ICON_DIRECTORY,
    ICON_SIZE_PX,
    MODES,
    STANDARD_ICONS,
    load_classic_icon,
)

SCALE_RATIOS = (1.0, 1.25, 1.5, 2.0)
ICON_NAMES: tuple[str, ...] = (
    *STANDARD_ICONS,
    ANIMATION_ICON,
    *(name.lower() for name in MODES),
    *(page.id for page in PAGES),
)
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"


def test_every_icon_is_repository_svg_or_code() -> None:
    assert ICON_DIRECTORY.is_relative_to(Path(__file__).resolve().parents[1])
    assert {path.stem for path in ICON_DIRECTORY.iterdir()} == set(ICON_NAMES)
    for name in ICON_NAMES:
        path: Path = ICON_DIRECTORY / (name + ".svg")
        root: ElementTree.Element = ElementTree.fromstring(
            path.read_text(encoding="utf-8")
        )
        assert root.tag == SVG_NAMESPACE + "svg"
        assert root.attrib["viewBox"] == "0 0 16 16"
        assert not any(
            element.tag in (SVG_NAMESPACE + "image", SVG_NAMESPACE + "use")
            for element in root.iter()
        )
        assert not any(
            "href" in attribute
            for element in root.iter()
            for attribute in element.attrib
        )


@pytest.mark.parametrize("scale_ratio", SCALE_RATIOS)
def test_icons_render_at_100_125_150_200(app: QApplication, scale_ratio: float) -> None:
    for name in ICON_NAMES:
        icon: QIcon = load_classic_icon(name)
        assert not icon.isNull(), name
        for mode in (QIcon.Mode.Normal, QIcon.Mode.Disabled, QIcon.Mode.Active):
            picture: QImage = icon.pixmap(
                QSize(ICON_SIZE_PX, ICON_SIZE_PX), scale_ratio, mode
            ).toImage()
            assert not picture.isNull(), (name, scale_ratio, mode)
            # Qt rounds a half pixel up (11 px at 1.5 is 17), Python's round() goes to even.
            expected_side_px: int = int(ICON_SIZE_PX * scale_ratio + 0.5)
            assert picture.width() == picture.height() == expected_side_px
            assert picture.devicePixelRatio() == scale_ratio
            alphas: set[int] = {
                picture.pixelColor(x, y).alpha()
                for y in range(picture.height())
                for x in range(picture.width())
            }
            assert min(alphas) < max(alphas) and max(alphas) > 0, name
