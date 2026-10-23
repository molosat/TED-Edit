"""The native preview guards (``preview_guard.py``) catch the reads they are
meant to: offscreen, with no QApplication, no display and no real map. The
Density fill's press is scoped, so a read in its refusal or its preparation
is charged to the press, never passed off as "other"."""

from types import SimpleNamespace

from tededit import kernel
from tededit.controllers.density_tool import DensityTool
from preview_guard import DENSITY_READS, DENSITY_SCOPES, gesture_reads, preview_reads


class Doc:
    def obstacle_footprint(self, type_crc):
        return None


class Stop(Exception):
    pass


def rig(monkeypatch):
    doc = Doc()
    reads = preview_reads(monkeypatch, doc, DensityTool, DENSITY_SCOPES, DENSITY_READS)
    reports = []
    tool = DensityTool(SimpleNamespace(report=lambda level, text: reports.append((level, text))))
    return doc, reads, tool, reports


def read_capabilities():
    try:
        kernel.object_capabilities("land")       # recorded before it runs; its result is not needed
    except Exception:
        pass


def test_a_read_in_the_press_refusal_is_caught(monkeypatch):
    doc, reads, tool, reports = rig(monkeypatch)

    def refusal(erase):
        doc.obstacle_footprint(1)
        read_capabilities()
        return "refused for the test"
    tool.refusal = refusal
    assert not tool.begin((0.0, 0.0))
    assert reads[:2] == [("press", "obstacle_footprint"), ("press", "object_capabilities")]
    assert all(scope == "press" for scope, _name in reads)       # its own module imports too
    assert gesture_reads(reads) == reads and reports


def test_a_preparation_inside_the_press_is_charged_to_the_press(monkeypatch):
    def prepare(self, doc=None):
        doc.obstacle_footprint(2)
        raise Stop
    monkeypatch.setattr(DensityTool, "prepare", prepare)        # wrapped by the guard below
    doc, reads, tool, reports = rig(monkeypatch)
    tool.refusal = lambda erase: ""
    tool._active_document = lambda: doc
    assert not tool.begin((0.0, 0.0))                           # a failed read refuses the press
    assert reports and reports[-1][0] == "warning"
    assert reads == [("press", "obstacle_footprint")] and gesture_reads(reads) == reads


def test_reads_outside_a_gesture_are_other_and_idle_is_its_own(monkeypatch):
    doc, reads, tool, _reports = rig(monkeypatch)
    doc.obstacle_footprint(3)                                   # a command refresh, say
    tool.stroke = None
    tool._replay = True
    tool._idle_replay()                                         # no stroke: reads nothing
    assert reads == [("other", "obstacle_footprint")] and not gesture_reads(reads)
