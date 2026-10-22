"""The 2D map's object markers share one pen and brush per look: a big map's
marker build parses no colour strings and builds no pens per object."""

from dataclasses import replace

from PySide6.QtGui import QColor

from tededit.ui import map_view
from tededit.ui.map_view import MapView, MARKER_PEN, MARKER_SELECTED_PEN
from test_ui_shells import app  # noqa: F401
from test_ui_smoke import synthetic_model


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
    assert team.pen() == MARKER_PEN and team.pen().widthF() == 1.5
    # Selection still recolours, with the shared pens.
    team.setSelected(True)
    assert team.pen() == MARKER_SELECTED_PEN and team.pen().color() == QColor("#ffff00") and team.zValue() == 11
    team.setSelected(False)
    assert team.pen() == MARKER_PEN and team.zValue() == 10
    assert plain.pen() == MARKER_PEN   # the other marker's pen is its own copy
    assert counts == {}
