"""The native preview guards (``preview_guard.py``) catch the reads they are
meant to: offscreen, with no QApplication, no display and no real map. The
Density fill's press is scoped, so a read in its refusal or its preparation
is charged to the press, never passed off as "other"."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject

from tededit import kernel
from tededit.controllers.density_tool import DensityTool, Stroke
from preview_guard import DENSITY_READS, DENSITY_SCOPES, gesture_reads, preview_reads


class Doc:
    def obstacle_footprint(self, type_crc):
        return None


class Stop(Exception):
    pass


class ControllerStub(QObject):
    def __init__(self, document: Doc) -> None:
        super().__init__()
        self.session: SimpleNamespace = SimpleNamespace(map_document=document)
        self.reports: list[tuple[str, str]] = []

    def report(self, level: str, message: str) -> None:
        self.reports.append((level, message))


def build_preview_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Doc, list[tuple[str, str]], DensityTool, list[tuple[str, str]]]:
    document: Doc = Doc()
    reads: list[tuple[str, str]] = preview_reads(monkeypatch, document, DensityTool, DENSITY_SCOPES, DENSITY_READS)
    controller: ControllerStub = ControllerStub(document)
    return document, reads, DensityTool(controller), controller.reports


def read_capabilities():
    try:
        kernel.object_capabilities("land")       # recorded before it runs; its result is not needed
    except Exception:
        pass


def test_a_read_in_the_press_refusal_is_caught(monkeypatch):
    doc, reads, tool, reports = build_preview_guard(monkeypatch)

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
    doc, reads, tool, reports = build_preview_guard(monkeypatch)
    tool.refusal = lambda erase: ""
    tool._active_document = lambda: doc
    assert not tool.begin((0.0, 0.0))                           # a failed read refuses the press
    assert reports and reports[-1][0] == "warning"
    assert reads == [("press", "obstacle_footprint")] and gesture_reads(reads) == reads


def test_reads_outside_a_gesture_are_other_and_idle_is_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    def prepare(_tool: DensityTool, document: Doc) -> None:
        document.obstacle_footprint(1)

    def compute(tool: DensityTool, *, prepared: bool) -> bool:
        assert prepared, "Timer replay must prepare the retained inputs"
        tool.stroke.document.obstacle_footprint(1)
        return False

    monkeypatch.setattr(DensityTool, "prepare", prepare)
    monkeypatch.setattr(DensityTool, "_compute", compute)
    document, reads, tool, _reports = build_preview_guard(monkeypatch)
    document.obstacle_footprint(1)
    tool._replay_timer.timeout.emit()
    assert reads == [("other", "obstacle_footprint")]

    tool.stroke = Stroke(document, 1, (0.0, 0.0), False)
    tool._replay_timer.timeout.emit()
    assert reads == [("other", "obstacle_footprint"), ("idle", "obstacle_footprint"),
                     ("preview", "obstacle_footprint")]
    assert gesture_reads(reads) == [("preview", "obstacle_footprint")]
