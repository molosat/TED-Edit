"""Cinematic TGA capture through the view's offscreen path (Phase 5 M2 verification criteria:
I9, K40, K41, Decision 8)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QFileDialog, QLineEdit, QPushButton

from tededit.capture import CaptureJob
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session
from tededit.tga import read_tga
from tededit.ui.viewport_input import ViewportInput
from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_tool_details import cinematics_page
from test_viewport_cinematics import CinematicSurface


class GradientView:
    """A substitute 3D view: the gradient frame the job asks for, plus every
    sample it was given; it can raise at a frame or paint one flat colour."""

    def __init__(self, *, raise_at=None, flat=False):
        self.samples = []
        self.sizes = []
        self.raise_at = raise_at
        self.flat = flat
        self.reset_count = 0

    def capture_frame(self, width, height, sample):
        if self.raise_at is not None and len(self.samples) + 1 == self.raise_at:
            raise RuntimeError("device lost")
        self.samples.append(sample)
        self.sizes.append((width, height))
        if self.flat:
            return np.full((height, width, 4), 77, dtype=np.uint8)
        rows = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
        cols = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = rows, cols, 128, 255
        return rgba


def run_job(app, job, limit=5000):
    for _ in range(limit):
        if not job.active:
            return
        app.processEvents()
    raise AssertionError("the capture job never finished")


@pytest.fixture
def hub(app):
    doc = object_map()
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.cinematics.set_sidecar(doc)
    hub.events.set_sidecar(doc)
    hub.cinematics.new()
    assert hub.cinematics.seed_at(100., 100., 0.)
    return hub


def notices(controller):
    entries = []
    controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def test_capture_writes_numbered_frames_and_checks_the_first(hub, app, tmp_path):
    c = hub.cinematics
    view = GradientView()
    c.set("frame", 5)
    folder = tmp_path / "shots"
    messages, progress = [], []
    job = CaptureJob(c, view, folder, "Shot", 64, 32, 10, 12)
    job.progress.connect(lambda done, total: progress.append((done, total)))
    job.finished.connect(messages.append)
    frames = []
    hub.session.playback_changed.connect(lambda kind, frame: frames.append(frame))
    assert job.start() and job.active
    run_job(app, job)
    assert sorted(p.name for p in folder.iterdir()) == ["Shot00010.tga", "Shot00011.tga", "Shot00012.tga"]
    assert messages == [f"Captured 3 frames to {folder}"]
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert view.sizes == [(64, 32)] * 3 and all(s.camera is not None for s in view.samples)
    image = read_tga(folder / "Shot00011.tga")
    assert image.shape == (32, 64, 4) and image[0, 0, 0] == 0 and image[-1, -1, 1] == 255
    assert frames == [10, 11, 12, 10]                       # 10..12, then back to the first frame
    assert c.get("frame") == 10


def test_capture_refuses_unwritable_folder_and_reports_partial_runs(hub, app, tmp_path):
    c = hub.cinematics
    blocker = tmp_path / "file.txt"
    blocker.write_text("x", encoding="utf-8")
    messages = []
    job = CaptureJob(c, GradientView(), blocker, "Shot", 32, 32, 0, 2)
    job.finished.connect(messages.append)
    assert not job.start() and not job.active
    assert len(messages) == 1 and messages[0].startswith(f"Cannot write to {blocker}: ")
    assert not list(tmp_path.glob("*.tga"))
    # A nested folder that does not exist yet is created.
    nested = tmp_path / "a" / "b"
    job = CaptureJob(c, GradientView(raise_at=3), nested, "Shot", 32, 32, 0, 5)
    job.finished.connect(messages.append)
    assert job.start()
    run_job(app, job)
    assert sorted(p.name for p in nested.iterdir()) == ["Shot00000.tga", "Shot00001.tga"]
    assert messages[-1] == "Wrote 2 frames, then device lost"
    assert c.get("frame") == 0
    flat = tmp_path / "flat"
    seen = notices(c)
    job = CaptureJob(c, GradientView(flat=True), flat, "Shot", 32, 32, 3, 4)
    job.finished.connect(messages.append)
    assert job.start()
    run_job(app, job)
    assert ("notice", "First frame is one flat colour") in seen
    assert messages[-1] == f"Captured 2 frames to {flat}" and len(list(flat.glob("*.tga"))) == 2


def document_states(window):
    session, doc = window.session, window.document
    tec, rec = session.cinematic_document, session.replay_document
    return ((id(doc), doc.preview_bytes, doc.path, doc.dirty, doc.history.labels),
            (tec.tec.to_bytes(), tec.dirty, len(tec._undo)),
            (rec.rec.to_bytes(), rec.dirty, len(rec._undo)))


def test_capture_leaves_every_document_unchanged(make_window, app, monkeypatch, tmp_path):
    """K41: the renderer's reset path is never taken; K19: the map is never
    reloaded or edited; the cinematic and replay are untouched too."""
    from tededit.ui import main_window
    window = make_window()
    window.show_document(object_map())
    hub = window.controllers
    def refuse(*_a, **_k):
        raise AssertionError("open_map must never run during a capture")
    monkeypatch.setattr(main_window.MainWindow, "open_map", refuse)
    assert hub.session_controller.set("tool", "Cinematics")
    hub.cinematics.new()
    assert hub.cinematics.seed_at(100., 100., 0.)
    hub.events.new()
    hub.events.document.add_entry("Move", 5, 0, [11])
    view = GradientView()
    window.terrain_view = view
    c = hub.cinematics
    assert c.set("end_frame", 100) and c.get("start_frame") == 0
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_k: str(tmp_path / "out")))
    assert hub.registry.run("cinematic.choose_capture_folder")
    assert c.get("capture_folder") == str(tmp_path / "out")
    before = document_states(window)
    assert hub.registry.run("cinematic.capture") and c.capture_job is not None
    run_job(app, c.capture_job)
    assert c.capture_job is None
    assert len(list((tmp_path / "out").glob("Shot*.tga"))) == 101 and view.reset_count == 0
    assert document_states(window) == before
    assert c.get("frame") == 0


def test_swap_cancels_a_running_capture(make_window, app, tmp_path, monkeypatch):
    """A shell swap suspends the view the run renders through, so step 2 of
    the swap cancels the capture with its own message (Decision 8)."""
    window = make_window()
    window.show_document(object_map())
    hub = window.controllers
    assert hub.session_controller.set("tool", "Cinematics")
    hub.cinematics.new()
    c = hub.cinematics
    assert c.seed_at(100., 100., 0.)
    assert c.set("end_frame", 100)
    window.view_host.show_workspace("3d")                         # the Legacy 3D tab creates the substitute view
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = GradientView()
    window.terrain_view.capture_frame = view.capture_frame   # the real (fake) widget renders the frames
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_k: str(tmp_path / "swap")))
    assert hub.registry.run("cinematic.choose_capture_folder")
    messages = []
    c.capture_finished.connect(messages.append)
    assert hub.registry.run("cinematic.capture")
    app.processEvents()
    written = len(view.samples)
    assert c.capture_job is not None and written >= 1
    assert switch(window, app, "modern") == (True, "")
    assert c.capture_job is None and messages == [f"Capture cancelled after {written} frames"]
    assert len(list((tmp_path / "swap").glob("Shot*.tga"))) == written
    assert len(view.samples) == written                    # no frame rendered through the suspended view
    assert c.get("frame") == 0 and c.clock.state == "stopped"


def test_capture_controls_in_both_shells(make_window, app, tmp_path, monkeypatch):
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers
    c = hub.cinematics
    registry = hub.registry
    width, height = registry.setting("cinematics.capture_width")[1], registry.setting("cinematics.capture_height")[1]
    assert (width.default, width.range) == (1024, (320, 1600)) and (height.default, height.range) == (768, (200, 1200))
    assert registry.setting("cinematics.capture_name")[1].default == "Shot"
    assert not registry.state("cinematic.capture").enabled                  # no cinematic yet
    hub.registry.run("cinematic.new")
    assert not registry.state("cinematic.capture").enabled                  # no folder yet
    dock = window.cinematics_dock
    assert dock.capture_folder.isReadOnly() and isinstance(dock.capture_folder, QLineEdit)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_k: str(tmp_path / "legacy")))
    dock.choose_folder_button.click()
    assert c.get("capture_folder") == str(tmp_path / "legacy") and dock.capture_folder.text() == str(tmp_path / "legacy")
    assert hub.prompts.asked[-1][0] == "folder"
    assert not registry.state("cinematic.capture").enabled                  # Legacy 2D: no 3D view
    assert "3D view" in registry.state("cinematic.capture").reason
    assert switch(window, app, "modern")[0]
    panel, editor = cinematics_page(window)
    assert editor.capture_folder.text() == str(tmp_path / "legacy")
    editor.capture_width.setValue(320)
    editor.capture_width.editingFinished.emit()
    app.processEvents()
    assert c.get("capture_width") == 320
    assert not window.shell.context_bar.findChild(QPushButton, "cinematic.capture")   # the bar shows nothing
    window.terrain_view = GradientView()
    c.request_refresh()
    app.processEvents()
    assert c.set("end_frame", 100)
    assert registry.state("cinematic.capture").enabled
    editor.capture_button.click()
    assert c.capture_job is not None and not registry.state("cinematic.capture").enabled
    app.processEvents()
    assert editor.capture_progress.text().startswith("Capturing ")
    pill = window.shell.thumbnail_pill
    assert pill.isVisibleTo(window.shell.root) and pill.text().startswith("Capturing ")
    # Esc in the viewport cancels a running job through the router.
    surface = CinematicSurface(doc)
    router = ViewportInput(surface, hub)
    router.set_effective_tool("Cinematics")
    assert router.key_press(QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    assert c.capture_job is None
    app.processEvents()
    assert editor.capture_progress.text().startswith("Capture cancelled after ")
    assert not pill.isVisibleTo(window.shell.root)
    assert c.get("frame") == 0
    router.focus_out()


def test_stop_cancels_a_capture_started_from_a_stopped_clock(make_window, app, tmp_path, monkeypatch):
    """Decision 8: a capture starts from a stopped clock as a rule, so Stop
    (either shell's button, the shortcut and the menu run cinematic.stop
    through the registry) is available while the job runs and cancels it;
    afterwards it reads "Already stopped" again."""
    window = make_window()
    window.show_document(object_map())
    hub = window.controllers
    registry = hub.registry
    assert hub.session_controller.set("tool", "Cinematics")
    hub.cinematics.new()
    c = hub.cinematics
    assert c.seed_at(100., 100., 0.)
    assert c.set("end_frame", 100)
    window.view_host.show_workspace("3d")                         # the Legacy 3D tab creates the substitute view
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = GradientView()
    window.terrain_view.capture_frame = view.capture_frame
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_k: str(tmp_path / "stop")))
    assert hub.registry.run("cinematic.choose_capture_folder")
    messages = []
    c.capture_finished.connect(messages.append)
    dock = window.cinematics_dock
    assert c.clock.state == "stopped" and not registry.state("cinematic.stop").enabled
    assert registry.state("cinematic.stop").reason == "Already stopped" and not dock.stop_button.isEnabled()
    assert hub.registry.run("cinematic.capture") and c.capture_job is not None
    app.processEvents()
    written = len(view.samples)
    assert written >= 1 and c.clock.state == "stopped"                     # the clock never started
    assert registry.state("cinematic.stop").enabled and dock.stop_button.isEnabled()   # refreshed with the run
    assert hub.registry.run("cinematic.stop")
    assert c.capture_job is None and messages == [f"Capture cancelled after {written} frames"]
    assert len(list((tmp_path / "stop").glob("Shot*.tga"))) == written and len(view.samples) == written
    assert not registry.state("cinematic.stop").enabled and registry.state("cinematic.stop").reason == "Already stopped"
    app.processEvents()
    assert not dock.stop_button.isEnabled() and c.get("frame") == 0
    # The Modern bar's Stop button follows the same availability.
    assert switch(window, app, "modern") == (True, "")
    window.terrain_view = GradientView()
    c.request_refresh()
    app.processEvents()
    stop = window.shell.context_bar.findChild(QPushButton, "cinematic.stop")
    assert stop is not None and not stop.isEnabled()
    assert hub.registry.run("cinematic.capture") and c.capture_job is not None
    app.processEvents()
    assert stop.isEnabled() and c.clock.state == "stopped"
    written = len(window.terrain_view.samples)
    stop.click()
    app.processEvents()
    assert c.capture_job is None and messages[-1] == f"Capture cancelled after {written} frames"
    assert not stop.isEnabled() and c.get("frame") == 0


@pytest.mark.parametrize("replacement", ["new", "none"])
def test_replacing_or_closing_the_cinematic_cancels_a_capture(make_window, app, tmp_path, monkeypatch, replacement):
    """A capture renders the document it started with: replacing the cinematic
    mid-run, or closing it, cancels the job with the count written, and no
    frame of the new document (or of none) lands in the old folder."""
    from tededit.cinematic import CinematicDocument
    window = make_window()
    window.show_document(object_map())
    hub = window.controllers
    assert hub.session_controller.set("tool", "Cinematics")
    hub.cinematics.new()
    c = hub.cinematics
    assert c.seed_at(100., 100., 0.)
    assert c.set("end_frame", 100)
    window.view_host.show_workspace("3d")                         # the Legacy 3D tab creates the substitute view
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = GradientView()
    window.terrain_view.capture_frame = view.capture_frame
    folder = tmp_path / replacement
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_k: str(folder)))
    assert hub.registry.run("cinematic.choose_capture_folder")
    messages = []
    c.capture_finished.connect(messages.append)
    assert hub.registry.run("cinematic.capture") and c.capture_job is not None
    app.processEvents()
    written = len(view.samples)
    assert written >= 1
    hub.session.set_document("cinematic", CinematicDocument.new() if replacement == "new" else None)
    assert c.capture_job is None and messages == [f"Capture cancelled after {written} frames"]
    for _ in range(5):
        app.processEvents()
    assert len(view.samples) == written                    # nothing rendered after the replacement
    assert len(list(folder.glob("Shot*.tga"))) == written
    if replacement == "new":
        assert c.document is hub.session.cinematic_document and c.document is not None
        assert c.get("frame") == 0
    else:
        assert c.document is None and not hub.registry.state("cinematic.capture").enabled
