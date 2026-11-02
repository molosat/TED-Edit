"""The Symmetry layer's type names are read on its worker (Phase 8 M6
deferred minor, M2): the first request after a catalogue change builds the
type table's entries off the GUI thread; the request itself does no lookup."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from tededit import gameplay
from editing_helpers import app, fake_3d, make_window, mirror_map  # noqa: F401
from test_ui_analysis_layers import deliver, jobs, turn_on  # noqa: F401
from test_ui_shaping import shape_window, shell  # noqa: F401


@pytest.fixture
def flat_map(tmp_path):
    """shape_window's document (its fallback fixture name): the X-symmetric mirror map."""
    return mirror_map(tmp_path)


def test_symmetry_request_reads_no_type_on_the_gui_thread(shape_window, jobs, monkeypatch):
    window = shape_window
    overlays = window.controllers.overlays
    calls = []
    real = gameplay.TypeTable.lookup
    monkeypatch.setattr(gameplay.TypeTable, "lookup", lambda self, crc: (calls.append(crc), real(self, crc))[1])
    job = turn_on(window, jobs, "symmetry")            # the request, on the GUI thread
    assert calls == []
    assert deliver(job)                                # the worker's operation, then the delivery
    doc = window.document
    assert set(calls) == {o.type_crc for o in doc.objects} and len(calls) == len(set(calls))
    assert overlays.symmetry() is not None


@pytest.mark.parametrize("switch", ["catalogue", "map"])
def test_a_request_read_under_a_switched_catalogue_or_map_is_dropped(shape_window, jobs, tmp_path, switch):
    """the worker reads the names from the table its request
    captured; a catalogue or map switched before the delivery drops it."""
    from tededit import kernel
    window = shape_window
    overlays = window.controllers.overlays
    job = turn_on(window, jobs, "symmetry")
    old_table = overlays._tints["symmetry"].identity[1]
    if switch == "catalogue":
        crc = kernel.import_kernel_module("crc").eaw_crc32
        provider = window.template_provider
        provider.names = {**provider.names, crc("PROP_A"): "PROP_A"}
        window._refresh_templates()                     # the window's catalogue-changed path
        assert window.controllers.gameplay.type_table(window.document) is not old_table
    else:
        window.show_document(mirror_map(tmp_path, name="other.ted"))
    assert not deliver(job)                             # the worker ran under the old table: dropped
    assert overlays.symmetry() is None
