"""The Legacy placement list replaces only the rows that differ, removing a
changed block in one call (a few thousand rows: removeItem per row cost about
5 ms each, seconds of GUI thread when the XML catalogue arrived)."""

import os
from collections import namedtuple
from time import perf_counter

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

Choice = namedtuple("Choice", "label value enabled reason")


@pytest.fixture
def dock():
    from PySide6.QtWidgets import QApplication
    from tededit.ui.docks import PlacementDock
    QApplication.instance() or QApplication([])
    widget = PlacementDock()
    yield widget
    widget.close()
    widget.deleteLater()


def rows(names, disabled=()):
    return [Choice(f"{name} (xml)", ("xml", name), name not in disabled,
                   "" if name not in disabled else f"{name} is in use") for name in names]


def shown(dock):
    combo, model = dock.types, dock.types.model()
    return [(combo.itemText(i), combo.itemData(i), model.item(i).isEnabled(), model.item(i).toolTip())
            for i in range(combo.count())]


def expected(choices):
    return [(c.label, c.value, c.enabled, "" if c.enabled else c.reason) for c in choices]


@pytest.mark.parametrize("before,after", [
    # The XML catalogue replacing most of the templates-only list.
    ([f"MAP_{i:04d}" for i in range(921)] + [f"TYPE_{i:04d}" for i in range(1300)],
     [f"XML_{i:04d}" for i in range(900)] + [f"TYPE_{i:04d}" for i in range(1300)]),
    # A block removed from the middle, one from the end, and growth.
    ([f"T{i}" for i in range(50)], [f"T{i}" for i in range(20)] + [f"T{i}" for i in range(30, 50)]),
    ([f"T{i}" for i in range(50)], [f"T{i}" for i in range(45)]),
    ([f"T{i}" for i in range(10)], [f"T{i}" for i in range(10)] + ["NEW"]),
    ([f"T{i}" for i in range(10)], []),
])
def test_replaced_rows_equal_a_fresh_fill(dock, before, after):
    disabled = set(after[1::7])
    dock._replace_rows(rows(before))
    started = perf_counter()
    dock._replace_rows(rows(after, disabled))
    elapsed = perf_counter() - started
    assert shown(dock) == expected(rows(after, disabled))
    assert dock._rows == expected(rows(after, disabled))
    assert elapsed < 0.5, elapsed     # removeItem per row: about 5 s for the first case
