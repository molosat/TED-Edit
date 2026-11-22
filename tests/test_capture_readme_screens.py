"""Tests for tools/capture_readme_screens.py: the identifying-text scan, the path pattern, the
Recent files reset and the throwaway settings store. Nothing is grabbed; the real capture runs
attended on a display. The module skips without QtWebEngine, which the tool imports."""

import os
from collections.abc import Callable
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWebEngineWidgets", reason="QtWebEngine is not installed")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import (QApplication, QComboBox, QDockWidget, QLabel, QMainWindow, QPushButton,  # noqa: E402
                               QTableWidget, QTabWidget, QTreeWidget, QTreeWidgetItem)

from test_ui_shells import app, fake_3d, make_window  # noqa: E402,F401  (fixtures)
from tools import capture_readme_screens as capture  # noqa: E402

FORBIDDEN_USER = "alice"
UNC_PATH = r"\\server\share\x.ted"


def make_plain_window(label_text: str, status_message: str) -> QMainWindow:
    window = QMainWindow()
    window.setCentralWidget(QLabel(label_text, window))
    window.statusBar().showMessage(status_message)
    return window


def test_find_identifying_text_flags_paths_and_user(app: QApplication) -> None:
    leaky = make_plain_window(f"Signed in as {FORBIDDEN_USER}", "Opened C:\\Games\\x.ted")
    clean = make_plain_window("Ready to edit", "Opened x.ted from https://example.org/maps")

    leaky_findings: list[str] = capture.find_identifying_text(leaky, [FORBIDDEN_USER])
    clean_findings: list[str] = capture.find_identifying_text(clean, [FORBIDDEN_USER])

    assert len(leaky_findings) == 2, leaky_findings
    assert clean_findings == []


@pytest.mark.parametrize(("text", "is_path"), [
    (UNC_PATH, True),
    ("//server/share/x.ted", True),
    (r"Saved to C:\Games", True),
    ("c:/x", True),
    ("file:///C:/x", True),
    ("https://example.com/a", False),
    ("Ratio 1:2 and a/b", False),
])
def test_local_path_pattern(text: str, is_path: bool) -> None:
    assert capture.is_identifying(text, []) is is_path


def add_tab_text(window: QMainWindow) -> None:
    tabs = QTabWidget(window)
    tabs.addTab(QLabel("clean"), FORBIDDEN_USER)
    window.setCentralWidget(tabs)


def add_unparented_action(window: QMainWindow) -> None:
    action = QAction(FORBIDDEN_USER)          # owned by nothing under the window
    window.kept_action = action               # keeps the Python wrapper, and so the action, alive
    window.menuBar().addMenu("File").addAction(action)


def add_menu_title(window: QMainWindow) -> None:
    window.menuBar().addMenu(FORBIDDEN_USER)


def add_tree_child(window: QMainWindow) -> None:
    tree = QTreeWidget(window)
    QTreeWidgetItem(QTreeWidgetItem(tree, ["clean"]), [FORBIDDEN_USER])
    window.setCentralWidget(tree)


def add_combo_item(window: QMainWindow) -> None:
    combo = QComboBox(window)
    combo.addItems(["clean", FORBIDDEN_USER])
    window.setCentralWidget(combo)


def add_tooltip(window: QMainWindow) -> None:
    label = QLabel("clean", window)
    label.setToolTip(FORBIDDEN_USER)
    window.setCentralWidget(label)


def add_status_tip(window: QMainWindow) -> None:
    button = QPushButton("clean", window)
    button.setStatusTip(FORBIDDEN_USER)
    window.setCentralWidget(button)


def add_dock_title(window: QMainWindow) -> None:
    window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, QDockWidget(FORBIDDEN_USER, window))


def add_header_label(window: QMainWindow) -> None:
    table = QTableWidget(1, 1, window)
    table.setHorizontalHeaderLabels([FORBIDDEN_USER])
    window.setCentralWidget(table)


def add_unc_label(window: QMainWindow) -> None:
    window.setCentralWidget(QLabel(f"Opened {UNC_PATH}", window))


@pytest.mark.parametrize("add_leak", [add_tab_text, add_unparented_action, add_menu_title, add_tree_child,
                                      add_combo_item, add_tooltip, add_status_tip, add_dock_title,
                                      add_header_label, add_unc_label], ids=lambda add_leak: add_leak.__name__)
def test_find_identifying_text_reads_every_source(app: QApplication, add_leak: Callable[[QMainWindow], None]) -> None:
    window = QMainWindow()
    add_leak(window)

    findings: list[str] = capture.find_identifying_text(window, [FORBIDDEN_USER])

    assert findings, f"{add_leak.__name__} was not caught"


def test_forget_recent_files_leaves_no_findings(make_window: Callable[[], QMainWindow], tmp_path: Path) -> None:
    window = make_window()
    forbidden: list[str] = capture.default_forbidden_strings(tmp_path)
    window._remember(str(tmp_path / "x.ted"))
    assert capture.find_identifying_text(window, forbidden), "the recent file path should be caught"

    capture.forget_recent_files(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)   # Legacy's old recent actions

    assert capture.find_identifying_text(window, forbidden) == []


@pytest.fixture
def restore_capture_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool patches these for its whole process; the test puts them back afterwards."""
    from tededit.thumbnails.manager import ThumbnailManager
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "QSettings", main_window.QSettings)
    monkeypatch.setattr(main_window, "find_game_roots", main_window.find_game_roots)
    monkeypatch.setattr(ThumbnailManager, "_spawn", ThumbnailManager._spawn)
    for variable in capture.PROFILE_FOLDERS:
        monkeypatch.setenv(variable, os.environ.get(variable, ""))


def test_capture_uses_throwaway_settings(app: QApplication, tmp_path: Path, restore_capture_globals: None) -> None:
    from tededit.ui import main_window
    game_root: Path = tmp_path / "game"
    work_folder: Path = tmp_path / "work"

    capture.isolate_editor_profile(work_folder, game_root, "opengl", use_thumbnails=False)

    window_settings = main_window.QSettings("tededit", "tededit")
    assert Path(window_settings.fileName()).is_relative_to(work_folder), window_settings.fileName()
    assert window_settings.value(capture.GAME_FOLDER_SETTING_KEY) == str(game_root.resolve())
    assert window_settings.value(capture.RENDERER_SETTING_KEY) == "OpenGL"
    assert main_window.find_game_roots() == [game_root]
    assert all(Path(os.environ[variable]).is_relative_to(work_folder) for variable in capture.PROFILE_FOLDERS)
    assert capture.is_thumbnail_cache_under(work_folder)


def test_isolated_main_window_reads_the_throwaway_settings(make_window: Callable[[], QMainWindow], tmp_path: Path,
                                                         restore_capture_globals: None) -> None:
    work_folder: Path = tmp_path / "work"
    capture.isolate_editor_profile(work_folder, tmp_path / "game", "opengl", use_thumbnails=False)

    window = make_window()

    assert Path(window.settings.fileName()).is_relative_to(work_folder), window.settings.fileName()


def test_frame_region_needs_both_water_and_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import numpy as np

    from tededit.agent import reference
    grid_cells, cell_world = 160, 20.0
    heights = np.full((grid_cells, grid_cells), 100, dtype=np.int16)
    heights[70:90, 60:80] = 0                                       # a lake, below the water level
    beside_lake = [((column + 0.5) * cell_world, (row + 0.5) * cell_world, 0.0)
                   for row in range(72, 88, 2) for column in range(80, 96, 2)]
    dry_cluster = [((column + 0.5) * cell_world, (row + 0.5) * cell_world, 0.0)
                   for row in range(30, 40) for column in range(110, 125)]
    document = SimpleNamespace(heights=heights, height_scale=1.0,
                               objects=[SimpleNamespace(position=position) for position in beside_lake + dry_cluster])
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: 50.0)

    region = capture.find_frame_region(document)

    assert region.water_ratio > 0 and region.object_count >= len(beside_lake), region
    assert 60 * cell_world <= region.centre_x_world <= 96 * cell_world, region
