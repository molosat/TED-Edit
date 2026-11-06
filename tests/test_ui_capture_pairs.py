"""tools/ui_capture_pairs.py never reports success with invalid evidence: a map
that did not open or a 3D view that never presented ends the run with an
error (the recorded test results). Drives the capture steps with a stub window, so
nothing is shown or grabbed."""

import json
import os
import sys
from pathlib import Path
from collections.abc import Callable
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QMessageBox

from tededit.ui import main_window
from test_ui_shells import app  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ui_capture_pairs as capture_pairs  # noqa: E402


class StubWindow:
    """Just what Capture.run touches before its first capture."""

    terrain_view = None             # view_is_flat() reports "absent"

    def __init__(self, opens: bool):
        self.opens = opens
        self.shell = SimpleNamespace(name="legacy")
        self.view_host = SimpleNamespace(current_workspace=lambda: "3d")

    def show(self) -> None: ...

    def showMaximized(self) -> None: ...

    def apply_saved_interface(self) -> None: ...

    def winId(self) -> int:
        return 0

    def windowTitle(self) -> str:
        return "stub"

    def open_map(self, _path: str) -> bool:
        return self.opens


@pytest.fixture
def make_capture(app, monkeypatch, tmp_path):
    # Capture replaces these globally; monkeypatch puts them back.
    monkeypatch.setattr(main_window, "QSettings", main_window.QSettings)
    for kind in ("critical", "warning", "information", "question"):
        monkeypatch.setattr(QMessageBox, kind, getattr(QMessageBox, kind))
    monkeypatch.setattr(capture_pairs.Capture, "front", lambda self: None)

    def make(opens: bool, *extra: str):
        args = capture_pairs.parse_args(["--map", str(tmp_path / "missing.ted"), "--out", str(tmp_path / "out"),
                                         "--surfaces", "", *extra])
        capture = capture_pairs.Capture(args, tmp_path / "profile")
        capture.main_window = SimpleNamespace(MainWindow=lambda: StubWindow(opens))
        return capture
    (tmp_path / "profile").mkdir()
    return make


def drain(steps) -> None:
    for _delay in steps:
        pass


def test_a_map_that_did_not_open_is_an_error(make_capture):
    capture = make_capture(False)
    with pytest.raises(capture_pairs.CaptureInvalid, match="did not open"):
        drain(capture.run())


def test_a_3d_view_that_never_presents_is_an_error(make_capture):
    capture = make_capture(True)
    with pytest.raises(capture_pairs.CaptureInvalid, match="flat or absent"):
        drain(capture.run())


def test_flat_3d_allowed_only_on_request_and_recorded(make_capture):
    capture = make_capture(True, "--allow-flat-3d")
    drain(capture.run())
    assert capture.flat_3d
    assert "chrome-only evidence" in capture.log_path.read_text(encoding="utf-8")
    record = capture.shots / capture_pairs.VALIDITY_FILE           # persisted, not just defaulted
    assert record.exists() and json.loads(record.read_text(encoding="utf-8")) == {"flat_3d": True}


def test_a_presented_capture_records_false(make_capture, monkeypatch):
    monkeypatch.setattr(capture_pairs.Capture, "view_is_flat", lambda self: False)
    capture = make_capture(True)
    drain(capture.run())
    assert capture_pairs.read_flat_3d(capture.shots) is False


@pytest.mark.parametrize("content", ['{"flat_3d": tr', "[]", '"flat"', '{"flat_3d": null}', '{"flat_3d": 0}',
                                     '{"flat_3d": "false"}', "{}"])
def test_a_malformed_validity_record_is_not_evidence(tmp_path, content):
    (tmp_path / capture_pairs.VALIDITY_FILE).write_text(content, encoding="utf-8")
    assert capture_pairs.read_flat_3d(tmp_path) is True


@pytest.mark.parametrize("recorded", [True, False, None])
def test_rebuilt_pairs_keep_the_recorded_validity(monkeypatch, tmp_path, recorded):
    shots = tmp_path / "out" / "shots"
    shots.mkdir(parents=True)
    if recorded is not None:
        capture_pairs.write_validity(shots, flat_3d=recorded)
    calls = []
    monkeypatch.setattr(capture_pairs, "isolate", lambda out: out / "profile")   # no environment changes
    monkeypatch.setattr(capture_pairs, "build_pairs",
                        lambda shots, reference, pairs, *, flat_3d=False: calls.append(flat_3d) or [])
    assert capture_pairs.main(["--pairs-only", "--map", str(tmp_path / "m.ted"), "--out", str(tmp_path / "out"),
                               "--reference", str(tmp_path / "reference")]) == 0
    # A missing record is not evidence of a presented 3D view.
    assert calls == [True if recorded is None else recorded]


def test_m2_capture_surfaces_include_every_page_and_space(
    make_capture: Callable[..., capture_pairs.Capture],
) -> None:
    capture: capture_pairs.Capture = make_capture(True, "--surfaces", "main_window,mode_*,space_main_window")
    assert capture.surfaces == {"main_window", "space_main_window", *capture_pairs.MODE_SURFACES}
    assert "main_window" in capture_pairs.SURFACES
    assert "space_main_window" in capture_pairs.SURFACES
    from tededit.ui.classic.pages import PAGES
    assert {page_id for page_id, _reference in capture_pairs.MODE_SURFACES.values()} == {page.id for page in PAGES}


def test_m3_capture_surfaces_include_chrome_and_only_toolbars(
    make_capture: Callable[..., capture_pairs.Capture], monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture: capture_pairs.Capture = make_capture(
        True, "--surfaces", "chrome_menubar_toolbars,toolbars_original_only",
    )
    assert set(capture_pairs.CHROME_SURFACES) <= set(capture_pairs.SURFACES)
    assert capture.surfaces == set(capture_pairs.CHROME_SURFACES)
    menu_box = (0, 0, 1200, 20)
    standard_box = (0, 20, 200, 48)
    modes_box = (200, 20, 400, 48)
    panels_box = (400, 20, 1200, 48)
    boxes: dict[str, tuple[int, int, int, int]] = {
        "menu": menu_box, "standard": standard_box, "modes": modes_box, "panels": panels_box,
    }
    capture.window = SimpleNamespace(
        menuBar=lambda: "menu", shell=SimpleNamespace(toolbars=SimpleNamespace(bars=("standard", "modes", "panels"))),
    )
    grabs: list[tuple[str, tuple[int, int, int, int]]] = []
    monkeypatch.setattr(capture, "widget_box", boxes.__getitem__)
    monkeypatch.setattr(capture, "grab", lambda name, box: grabs.append((name, box)))
    capture.capture_chrome()
    assert grabs == [("legacy_chrome_menubar_toolbars", (0, 0, 1200, 48)),
                     ("legacy_toolbars_original_only", (0, 20, 1200, 48))]
