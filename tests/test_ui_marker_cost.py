"""The 2D map's object markers share one pen and brush per look: a big map's
marker build parses no colour strings and builds no pens per object."""

from dataclasses import replace

from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionGraphicsItem

from tededit.ui import map_view
from tededit.ui.map_view import MapView, MARKER_SELECTED_PEN, MARKER_SELECTED_Z, MARKER_Z
from test_ui_shells import app  # noqa: F401
from test_ui_smoke import synthetic_model


MARKER_RENDER_SIZE_PX = 32


def counting(cls, counts):
    class Counted(cls):
        def __init__(self, *args, **kwargs):
            counts[cls.__name__] = counts.get(cls.__name__, 0) + 1
            super().__init__(*args, **kwargs)
    return Counted


def test_markers_share_their_pens_and_brushes(app, monkeypatch):
    model = synthetic_model()
    objects = tuple(replace(obj, objectid=100 + i, position=(40 + i, 60, 0))
                    for i, obj in enumerate(model.objects * 50))
    model = replace(model, objects=objects)
    counts = {}
    for name in ("QColor", "QPen", "QBrush"):
        monkeypatch.setattr(map_view, name, counting(getattr(map_view, name), counts))
    view = MapView()

    def delta(show):
        before = dict(counts)
        show()
        return {name: counts[name] - before.get(name, 0) for name in counts if counts[name] != before.get(name, 0)}
    delta(lambda: view.show_model(synthetic_model()))
    per_show = delta(lambda: view.show_model(synthetic_model()))   # the background brush, the outline pen
    assert delta(lambda: view.show_model(model)) == per_show       # none per marker
    assert len(view.markers) == 100
    counts.clear()
    team, plain = view.markers[0], view.markers[1]
    assert team.brush().color() == QColor("#f5a742") and plain.brush().color() == QColor("#e9eff7")
    team.setSelected(True)
    assert team.zValue() == MARKER_SELECTED_Z
    team.setSelected(False)
    assert team.zValue() == MARKER_Z
    assert counts == {}


def test_selected_marker_paints_legacy_pen_above_other_markers(app: QApplication) -> None:
    view = MapView()
    model = synthetic_model()
    view.set_type_names({model.objects[0].type_crc: "Named object"})
    view.show_model(model)
    selected, unselected = view.markers
    assert selected.toolTip() == "Object 7 | Named object"
    assert unselected.toolTip() == "Object 8 | 0x00001234"
    view.select_objects([0])
    assert selected.isSelected()
    assert selected.zValue() > unselected.zValue()

    for style in ("legacy", "modern"):
        view.set_overlay_style(style)
        image = QImage(MARKER_RENDER_SIZE_PX, MARKER_RENDER_SIZE_PX, QImage.Format.Format_ARGB32)
        image.fill(0)
        option = QStyleOptionGraphicsItem()
        option.state |= QStyle.StateFlag.State_Selected
        painter = QPainter(image)
        painter.translate(MARKER_RENDER_SIZE_PX / 2, MARKER_RENDER_SIZE_PX / 2)
        selected.paint(painter, option)
        painter.end()
        has_selected_colour = any(
            image.pixelColor(x, y) == MARKER_SELECTED_PEN.color()
            for y in range(image.height())
            for x in range(image.width())
        )
        assert has_selected_colour == (style == "legacy")
        assert selected.zValue() > unselected.zValue()

    view.select_objects([])
    assert selected.zValue() == unselected.zValue()
