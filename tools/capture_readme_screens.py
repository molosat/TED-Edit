"""Takes the README screenshots (docs/images/screens/) from a real TED-Edit window on stock maps, with
the editor's settings, profile and caches in a throwaway folder. A shot is refused while widget or model
text names a path, user, computer or mod; painted text (asset cards, overlays) is checked by eye."""

from __future__ import annotations

import argparse
import ctypes
import getpass
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import numpy as np

REPOSITORY: Path = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))  # run as a script, tools/ is sys.path[0], not the repo

import shiboken6  # noqa: E402
from PySide6.QtCore import (QAbstractItemModel, QAbstractListModel, QAbstractTableModel, QModelIndex,  # noqa: E402
                            QObject, QPoint, QSettings, Qt)
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QApplication, QComboBox,  # noqa: E402
                               QGroupBox, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox,
                               QPlainTextEdit, QStatusBar, QTabBar, QTabWidget, QTextEdit, QWidget)

from tools.render_doc_figures import strip_png_text_chunks  # noqa: E402

LOGGER: logging.Logger = logging.getLogger("capture_readme_screens")

if TYPE_CHECKING:
    from tededit.controllers.gameplay import GameplayController
    from tededit.document import MapDocument
    from tededit.templates import TemplateChoice
    from tededit.gamedata import GameData
    from tededit.ui.asset_browser import AssetBrowser
    from tededit.ui.main_window import MainWindow

USAGE_NOTES = """\
example:
  py -3.12 tools/capture_readme_screens.py --game-root "<...>\\Star Wars Empire at War\\corruption" \\
      --land-map _LAND_PLANET_NABOO_02 --space-map _MP_SPACE_THEMAW [--forbid "<mod name>"]

Run it attended on a real display, with Do Not Disturb (Focus Assist) on and overlays (Steam,
Discord) closed: Direct3D 9 grabs of a covered window or a sleeping display come out blank, and a
toast over the window would be captured. Windows only; needs Pillow, and uses oxipng when it is on
PATH. Shots are staged in the throwaway folder and moved into --out only when every asked shot succeeds.
Exit codes: 0 every shot saved; 1 a step failed or identifying text was found; 2 the run hung."""
PRE_RUN_NOTICE = ("Before capturing: turn on Do Not Disturb (Focus Assist), close overlays (Steam, Discord), "
                  "keep the display awake and leave the editor window alone until the run ends.")

CAPTURE_CLIENT_SIZE_PX: tuple[int, int] = (1600, 1000)
MAX_SCREEN_BYTES = 1_500_000
FALLBACK_WIDTH_PX = 1280
# The fallback keeps the capture's aspect ratio.
FALLBACK_CLIENT_SIZE_PX: tuple[int, int] = (
    FALLBACK_WIDTH_PX, FALLBACK_WIDTH_PX * CAPTURE_CLIENT_SIZE_PX[1] // CAPTURE_CLIENT_SIZE_PX[0])
# A drive path (C:\ or d:/, the letter not following another letter, so "https://" is not one), or a
# UNC path (\\server\share or //server/share, the slashes not following ":" or a slash, so a URL's
# "//host/" is not one).
LOCAL_PATH_PATTERN = r"(?<![A-Za-z])[A-Za-z]:[\\/]|(?<![:\\/])[\\/]{2}[^\\/\s]+[\\/]"
LOCAL_PATH_RE: re.Pattern[str] = re.compile(LOCAL_PATH_PATTERN)

SHOW_WAIT_MS = 1500
STATUS_REPAINT_MS = 300              # after clearing the status message, before the grab
SETTLE_MS = 2500                        # after a resize, a shell switch or a panel change
POLL_MS = 500
GAME_DATA_WAIT_LIMIT_MS = 5 * 60 * 1000
SHELL_SWITCH_WAIT_LIMIT_MS = 60 * 1000
RENDER_WAIT_LIMIT_MS = 60 * 1000
CHECK_WAIT_LIMIT_MS = 5 * 60 * 1000
THUMBNAIL_WAIT_SECONDS = 180            # then the shot is taken anyway, with a warning
RUN_TIMEOUT_MS = 45 * 60 * 1000          # the whole run; a hung run exits with code 2
# Frames the 3D view must put on screen after a shot's resize, with the map's assets loaded, before
# the grab: the first frames after a resize can still show the old size or a half-uploaded scene.
MIN_PRESENTED_FRAMES = 3
PRESENTED_FRAME_STATUS = "Presented"    # D3DView.frame_status text for a frame that reached the screen
CLEANUP_ATTEMPTS = 10
CLEANUP_RETRY_SECONDS = 1.0
OXIPNG_LEVEL = "4"

EXIT_SAVED = 0
EXIT_FAILED = 1
EXIT_HUNG = 2

# The editor's settings keys, as the settings dialog stores them.
GAME_FOLDER_SETTING_KEY = "gameFolder"
RENDERER_SETTING_KEY = "terrainRenderer"
RECENT_FILES_SETTING_KEY = "recentFiles"
STATUS_CLEARING_PLACEHOLDER = "…"
RENDERER_SETTING_VALUES: dict[str, str] = {"d3d9": "Direct3D9", "opengl": "OpenGL"}

# Environment variables the editor reads its profile folders from, and their throwaway folders.
PROFILE_FOLDERS: dict[str, str] = {"LOCALAPPDATA": "user", "APPDATA": "roaming",
                                   "TEDEDIT_AUTOSAVE_DIR": "autosave", "TEDEDIT_USER_LIBRARY": "library"}
SETTINGS_FILE_NAME = "tededit.ini"
MAPS_FOLDER_NAME = "maps"
STAGED_SHOTS_FOLDER_NAME = "shots"
WORK_FOLDER_PREFIX = "tededit-readme-"
WORK_FOLDER_ARGUMENT = "--work-folder"
STOCK_MAPS_FOLDER = "DATA/ART/MAPS"
MODS_FOLDER_NAME = "Mods"

HERO_SHOT = "hero-modern-3d"
LEGACY_SHOT = "legacy-shell"
SPACE_SHOT = "space-map"
CHECKS_SHOT = "gameplay-checks"
SHOT_NAMES: tuple[str, ...] = (HERO_SHOT, CHECKS_SHOT, LEGACY_SHOT, SPACE_SHOT)
LAND_SHOTS: frozenset[str] = frozenset({HERO_SHOT, CHECKS_SHOT, LEGACY_SHOT})
CHECK_DONE_STATE = "done"
CHECK_FAILED_STATES: frozenset[str] = frozenset({"failed", "stopped"})

# Land framing, shared by the hero, checks and Legacy shots: the camera aims at the square region of
# the map with the best mix of water and placed objects, seen obliquely from a fixed pitch and yaw.
FRAME_REGION_SIZE_CELLS = 48            # side of the scored square, in height-grid cells
FRAME_REGION_STEP_CELLS = 4             # the squares tried are this far apart
FRAME_EDGE_MARGIN_CELLS = 24            # stock maps pad their playable area with filler at the edges
FRAME_WATER_TARGET_RATIO = 0.2          # a region earns full water marks at this share of water cells
FRAME_OBJECT_TARGET_COUNT = 80          # ... and full object marks at this many placements
CAMERA_PITCH_DEGREES = 30.0             # above the horizon; a little lower than the game's battle camera
CAMERA_YAW_DEGREES = -90.0              # the editor's default heading
CAMERA_DISTANCE_WORLD_UNITS = 1300.0    # far enough back to show the whole region
# The Place type shown in both shells, instead of the marker selected after opening: the region's most
# placed type whose name holds a building word, else its most placed type without a filler word.
# Names decide because the browser chips are too coarse (every stock prop is "Props").
PLACE_TYPE_PREFERRED_NAME_PARTS: tuple[str, ...] = ("BUILDING", "HOUSE", "TEMPLE", "PALACE", "TOWER", "STRUCTURE")
PLACE_TYPE_SKIPPED_NAME_PARTS: tuple[str, ...] = ("GROUNDCOVER", "BUSH", "MARKER", "DECAL")

# Win32: keep the window on top without moving, sizing or activating it there; GA_ROOT asks
# GetAncestor for the top-level window that owns a point's child window.
HWND_TOPMOST = -1
SWP_NOSIZE = 0x1
SWP_NOMOVE = 0x2
SWP_NOACTIVATE = 0x10
GA_ROOT = 2

MODEL_TEXT_ROLES: tuple[Qt.ItemDataRole, ...] = (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole,
                                                 Qt.ItemDataRole.StatusTipRole)
HEADER_ORIENTATIONS: tuple[Qt.Orientation, ...] = (Qt.Orientation.Horizontal, Qt.Orientation.Vertical)


class CaptureAborted(RuntimeError):
    """Identifying text was showing, or a step the shots need did not happen; the run exits 1."""


@dataclass
class CapturePlan:
    land_map: Path
    space_map: Path
    out: Path
    forbidden: list[str]
    work_folder: Path
    use_thumbnails: bool
    renderer: str
    shots: tuple[str, ...]


# -- identifying text ----------------------------------------------------------------------------

def default_forbidden_strings(game_root: Path) -> list[str]:
    """The user name, home folder, computer name and the game's installed mod folder names."""
    mods_folder: Path = game_root / MODS_FOLDER_NAME
    mod_names: list[str] = ([mod.name for mod in mods_folder.iterdir() if mod.is_dir()]
                            if mods_folder.is_dir() else [])
    candidates: list[str] = [getpass.getuser(), os.path.expanduser("~"), platform.node(), *mod_names]
    return [text for text in candidates if text]


def find_identifying_text(root: QWidget, forbidden: list[str]) -> list[str]:
    """``"<objectName or class>: <text>"`` for every text under ``root`` that holds a local or UNC
    path or a forbidden string (ignoring case)."""
    findings: list[str] = []
    for source in collect_text_sources(root):
        label: str = source.objectName() or type(source).__name__
        findings.extend(f"{label}: {text}" for text in read_object_texts(source)
                        if is_identifying(text, forbidden))
    return list(dict.fromkeys(findings))


def is_identifying(text: str, forbidden: list[str]) -> bool:
    folded: str = text.casefold()
    return bool(LOCAL_PATH_RE.search(text)) or any(word.casefold() in folded for word in forbidden)


def collect_text_sources(root: QWidget) -> list[QObject]:
    """``root``, its descendants and every action added to them, once each. A menu's actions
    are often owned outside the window, so the widget tree alone misses them."""
    sources: dict[int, QObject] = {}
    for source in [root, *root.findChildren(QObject)]:
        sources.setdefault(shiboken6.getCppPointer(source)[0], source)
        if isinstance(source, QWidget):
            for action in source.actions():
                sources.setdefault(shiboken6.getCppPointer(action)[0], action)
    return list(sources.values())


def read_object_texts(source: QObject) -> list[str]:
    texts: list[str] = []
    if isinstance(source, QAction):
        texts += [source.text(), source.toolTip(), source.statusTip()]
    if isinstance(source, QWidget):
        texts += [source.windowTitle(), source.toolTip(), source.statusTip()]
    if isinstance(source, (QLabel, QAbstractButton, QLineEdit)):
        texts.append(source.text())
    if isinstance(source, (QLineEdit, QTextEdit, QPlainTextEdit)):
        texts.append(source.placeholderText())
    if isinstance(source, (QTextEdit, QPlainTextEdit)):
        texts.append(source.toPlainText())
    if isinstance(source, (QMenu, QGroupBox)):
        texts.append(source.title())
    if isinstance(source, QStatusBar):
        texts.append(source.currentMessage())
    if isinstance(source, QTabBar):
        texts += [text for tab in range(source.count()) for text in (source.tabText(tab), source.tabToolTip(tab))]
    if isinstance(source, QComboBox):
        texts += read_model_texts(source.model())
    # A header shares its view's model; reading it again would only repeat the view's texts.
    is_item_view: bool = isinstance(source, QAbstractItemView) and not isinstance(source, QHeaderView)
    if is_item_view and source.model() is not None:
        texts += read_model_texts(source.model())
    return [text for text in texts if text]


def read_model_texts(model: QAbstractItemModel) -> list[str]:
    """Header labels, then the display, tooltip and status texts of every loaded item."""
    return read_header_texts(model) + read_item_texts(model, QModelIndex())


def read_header_texts(model: QAbstractItemModel) -> list[str]:
    section_counts: dict[Qt.Orientation, int] = {Qt.Orientation.Horizontal: count_columns(model, QModelIndex()),
                                                 Qt.Orientation.Vertical: model.rowCount(QModelIndex())}
    values: list[object] = [model.headerData(section, orientation, role)
                            for orientation in HEADER_ORIENTATIONS
                            for section in range(section_counts[orientation])
                            for role in MODEL_TEXT_ROLES]
    return [value for value in values if isinstance(value, str)]


def read_item_texts(model: QAbstractItemModel, parent: QModelIndex) -> list[str]:
    """Texts of the items under ``parent``, children included."""
    texts: list[str] = []
    for row in range(model.rowCount(parent)):
        for column in range(count_columns(model, parent)):
            texts += read_index_texts(model, model.index(row, column, parent))
        first_column: QModelIndex = model.index(row, 0, parent)
        if has_child_items(model, first_column):
            texts += read_item_texts(model, first_column)
    return texts


# List and table models hide columnCount and hasChildren from Python (private in Qt's C++):
# a list has one column, and neither has children.
def count_columns(model: QAbstractItemModel, parent: QModelIndex) -> int:
    return 1 if isinstance(model, QAbstractListModel) else model.columnCount(parent)


def has_child_items(model: QAbstractItemModel, index: QModelIndex) -> bool:
    is_flat: bool = isinstance(model, (QAbstractListModel, QAbstractTableModel))
    return not is_flat and model.hasChildren(index)


def read_index_texts(model: QAbstractItemModel, index: QModelIndex) -> list[str]:
    values: list[object] = [model.data(index, role) for role in MODEL_TEXT_ROLES]
    return [value for value in values if isinstance(value, str)]


# -- throwaway profile ---------------------------------------------------------------------------

def isolate_editor_profile(work_folder: Path, game_root: Path, renderer: str, *, use_thumbnails: bool) -> Path:
    """Point every settings store, profile folder and cache the editor uses under ``work_folder``
    and return the settings ini. Must run before any window exists: MainWindow builds
    ``QSettings("tededit", "tededit")``, which reads the registry whatever the default format,
    so the factory it calls is replaced instead."""
    for variable, folder_name in PROFILE_FOLDERS.items():
        folder: Path = work_folder / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(folder)
    settings_path: Path = work_folder / SETTINGS_FILE_NAME

    def open_throwaway_settings(*_organisation_and_application: object) -> QSettings:
        return QSettings(str(settings_path), QSettings.Format.IniFormat)

    from tededit.thumbnails.manager import ThumbnailManager
    from tededit.ui import main_window
    main_window.QSettings = open_throwaway_settings
    # Only the given game folder: the installs found on this machine stay unknown to the editor.
    main_window.find_game_roots = lambda: [game_root]
    if not use_thumbnails or not is_thumbnail_cache_under(work_folder):
        if use_thumbnails:
            LOGGER.warning("the thumbnail cache would land outside %s; object cards stay blank", work_folder)
        ThumbnailManager._spawn = lambda _manager: None    # no worker process: cards show placeholders
    seed_capture_settings(open_throwaway_settings(), game_root, renderer)
    return settings_path


def is_thumbnail_cache_under(work_folder: Path) -> bool:
    """Whether the thumbnail worker's cache, which follows LOCALAPPDATA, lands in ``work_folder``."""
    from tededit.thumbnails.cache import default_root
    return default_root().resolve().is_relative_to(work_folder.resolve())


def seed_capture_settings(settings: QSettings, game_root: Path, renderer: str) -> None:
    """The game folder and renderer, with the first-run banner and every tool
    hint already dismissed so that none covers a shot."""
    from tededit.ui.hints import HINTS, HintBook
    from tededit.ui.shells.modern import BANNER_SEEN_KEY
    settings.setValue(GAME_FOLDER_SETTING_KEY, str(game_root.resolve()))
    settings.setValue(RENDERER_SETTING_KEY, RENDERER_SETTING_VALUES[renderer])
    settings.setValue(BANNER_SEEN_KEY, True)
    hints: HintBook = HintBook(settings)
    for tool in HINTS:
        hints.dismiss(tool)
    settings.sync()


def extract_stock_map(game: GameData, map_name: str, maps_folder: Path) -> Path:
    """Copy the stock map ``map_name`` (``_MP_LAND_NABOO`` or ``_MP_LAND_NABOO.TED``) out of the
    game's archives into ``maps_folder``, keeping its public stock name."""
    stem: str = Path(map_name).stem.upper()
    map_path: Path = maps_folder / f"{stem}.ted"
    map_path.write_bytes(game.read(f"{STOCK_MAPS_FOLDER}/{stem}.TED"))
    return map_path


def forget_recent_files(window: MainWindow) -> None:
    """open_map records the map's full temporary path in Recent files, which both shells show.
    Couples to MainWindow's private _refresh_recent, which rebuilds both shells' recent menus."""
    window.settings.remove(RECENT_FILES_SETTING_KEY)
    window._refresh_recent()


def clear_status_message(window: MainWindow) -> None:
    """Clear the transient status message in both shells; the permanent status widgets stay. A
    controller warning reaches Modern's message segment without passing through the status bar, and
    clearMessage() only notifies when the bar holds a message, so one is set first."""
    window.statusBar().showMessage(STATUS_CLEARING_PLACEHOLDER)
    window.statusBar().clearMessage()


def silence_message_boxes() -> None:
    """A modal message box would stop the run until its timeout and cover the shot: log it and
    answer No to questions, OK to the rest."""
    for kind in ("critical", "warning", "information", "question"):
        setattr(QMessageBox, kind, staticmethod(make_message_box_answer(kind)))


def make_message_box_answer(kind: str) -> Callable[..., QMessageBox.StandardButton]:
    def answer(*message_box_args: object, **_options: object) -> QMessageBox.StandardButton:
        # The static calls take (parent, title, text, ...): log the title and text.
        LOGGER.warning("message box (%s): %s", kind, [str(arg) for arg in message_box_args[1:3]])
        is_question: bool = kind == "question"
        return QMessageBox.StandardButton.No if is_question else QMessageBox.StandardButton.Ok
    return answer


def delete_work_folder(work_folder: Path) -> None:
    """Delete the throwaway folder, retrying while exited processes' handles close; a folder that
    stays is logged as an error for the user to delete by hand."""
    for _attempt in range(CLEANUP_ATTEMPTS):
        # Errors are ignored per attempt because the folder's existence is checked after each one.
        shutil.rmtree(work_folder, ignore_errors=True)
        if not work_folder.exists():
            return
        time.sleep(CLEANUP_RETRY_SECONDS)
    LOGGER.error("could not delete the throwaway folder %s; delete it by hand", work_folder)


def publish_shots(staged_paths: list[Path], out: Path) -> None:
    """Move the finished shots into ``out`` together, so a failed run never leaves a partial set."""
    for staged_path in staged_paths:
        shutil.move(staged_path, out / staged_path.name)
        LOGGER.info("saved %s", out / staged_path.name)


# -- land framing --------------------------------------------------------------------------------

@dataclass
class FrameRegion:
    centre_x_world: float
    centre_y_world: float
    water_ratio: float
    object_count: int


def find_frame_region(document: MapDocument) -> FrameRegion:
    """The square region away from the map's edges whose water share and object count, each capped at
    its target, give the highest product: a region needs both to score at all."""
    from tededit.agent.reference import read_water_level_world
    from tededit.terrain import CELL_SIZE
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    water_level_world: float | None = read_water_level_world(document)
    water_cells: np.ndarray = (heights_world < water_level_world if water_level_world is not None
                               else np.zeros(heights_world.shape, dtype=bool))
    object_cells: np.ndarray = count_objects_per_cell(document, heights_world.shape, CELL_SIZE)
    water_sums: np.ndarray = sum_square_windows(water_cells.astype(np.float64))
    object_sums: np.ndarray = sum_square_windows(object_cells)
    window_area: int = FRAME_REGION_SIZE_CELLS * FRAME_REGION_SIZE_CELLS
    water_score: np.ndarray = np.minimum(water_sums / window_area / FRAME_WATER_TARGET_RATIO, 1.0)
    object_score: np.ndarray = np.minimum(object_sums / FRAME_OBJECT_TARGET_COUNT, 1.0)
    # The object count breaks ties between regions that both reach their targets.
    score: np.ndarray = water_score * object_score + object_sums / object_sums.max(initial=1.0) * 1e-3
    usable: np.ndarray = window_usable_mask(score.shape)
    best_row, best_column = np.unravel_index(np.argmax(np.where(usable, score, -1.0)), score.shape)
    centre_offset: float = FRAME_REGION_SIZE_CELLS / 2
    return FrameRegion(centre_x_world=float((best_column + centre_offset) * CELL_SIZE),
                       centre_y_world=float((best_row + centre_offset) * CELL_SIZE),
                       water_ratio=float(water_sums[best_row, best_column] / window_area),
                       object_count=int(object_sums[best_row, best_column]))


def count_objects_per_cell(document: MapDocument, grid_shape: tuple[int, int], cell_size: float) -> np.ndarray:
    """Placements per height-grid cell; the grid is indexed [y, x], as the heights are."""
    counts: np.ndarray = np.zeros(grid_shape, dtype=np.float64)
    for placed in document.objects:
        column: int = int(placed.position[0] // cell_size)
        row: int = int(placed.position[1] // cell_size)
        if 0 <= row < grid_shape[0] and 0 <= column < grid_shape[1]:
            counts[row, column] += 1
    return counts


def sum_square_windows(cells: np.ndarray) -> np.ndarray:
    """The sum of every FRAME_REGION_SIZE_CELLS square, indexed by its top-left cell (a summed-area table)."""
    size: int = FRAME_REGION_SIZE_CELLS
    table: np.ndarray = np.pad(cells.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    return table[size:, size:] - table[:-size, size:] - table[size:, :-size] + table[:-size, :-size]


def window_usable_mask(windows_shape: tuple[int, int]) -> np.ndarray:
    """Windows on the step lattice whose square stays FRAME_EDGE_MARGIN_CELLS inside the map."""
    rows: np.ndarray = np.arange(windows_shape[0])[:, None]
    columns: np.ndarray = np.arange(windows_shape[1])[None, :]
    margin: int = FRAME_EDGE_MARGIN_CELLS
    on_lattice: np.ndarray = (rows % FRAME_REGION_STEP_CELLS == 0) & (columns % FRAME_REGION_STEP_CELLS == 0)
    inside_rows: np.ndarray = (rows >= margin) & (rows < windows_shape[0] - margin)
    inside_columns: np.ndarray = (columns >= margin) & (columns < windows_shape[1] - margin)
    return on_lattice & inside_rows & inside_columns


def make_frame_camera(document: MapDocument, region: FrameRegion) -> object:
    """The oblique camera on the region's centre, at the ground height there."""
    from tededit.d3d.camera import EditorCamera
    from tededit.terrain import CELL_SIZE
    column: int = min(int(region.centre_x_world // CELL_SIZE), document.heights.shape[1] - 1)
    row: int = min(int(region.centre_y_world // CELL_SIZE), document.heights.shape[0] - 1)
    ground_world: float = float(document.heights[row, column]) * document.height_scale
    return EditorCamera((region.centre_x_world, region.centre_y_world, ground_world),
                        CAMERA_PITCH_DEGREES, CAMERA_YAW_DEGREES, CAMERA_DISTANCE_WORLD_UNITS)


def choose_place_type(window: MainWindow, region: FrameRegion) -> TemplateChoice | None:
    """The region's most placed type with a PLACE_TYPE_PREFERRED_NAME_PARTS word, else its most placed
    type without a PLACE_TYPE_SKIPPED_NAME_PARTS word; None when neither is placed there."""
    from tededit.terrain import CELL_SIZE
    by_crc: dict[int, TemplateChoice] = {choice.type_crc: choice
                                         for choice in window.controllers.objects.provider.choices()
                                         if choice.source == "map" and choice.type_crc is not None}
    half_side_world: float = FRAME_REGION_SIZE_CELLS * CELL_SIZE / 2
    counts: dict[int, int] = {}
    for placed in window.document.objects:
        is_inside: bool = (abs(placed.position[0] - region.centre_x_world) <= half_side_world
                           and abs(placed.position[1] - region.centre_y_world) <= half_side_world)
        if is_inside and placed.type_crc in by_crc:
            counts[placed.type_crc] = counts.get(placed.type_crc, 0) + 1
    by_frequency: list[TemplateChoice] = [by_crc[crc] for crc in sorted(counts, key=counts.__getitem__, reverse=True)]
    preferred: list[TemplateChoice] = [choice for choice in by_frequency
                                       if any(part in choice.name for part in PLACE_TYPE_PREFERRED_NAME_PARTS)]
    plain: list[TemplateChoice] = [choice for choice in by_frequency
                                   if not any(part in choice.name for part in PLACE_TYPE_SKIPPED_NAME_PARTS)]
    candidates: list[TemplateChoice] = preferred or plain
    return candidates[0] if candidates else None


# -- screen --------------------------------------------------------------------------------------

def window_handle(window: QWidget) -> int:
    return int(window.winId())


def bring_to_front(window: QWidget) -> None:
    user32 = ctypes.windll.user32
    handle = ctypes.c_void_p(window_handle(window))
    user32.SetWindowPos(handle, ctypes.c_void_p(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)
    user32.SetForegroundWindow(handle)


def resize_client_area(window: QWidget, client_size_px: tuple[int, int]) -> None:
    """Make the window's client area at least ``client_size_px`` device pixels; rounding up keeps a
    fractional display scale from leaving it one pixel short of the grab."""
    ratio: float = window.devicePixelRatioF()
    window.showNormal()
    window.resize(math.ceil(client_size_px[0] / ratio), math.ceil(client_size_px[1] / ratio))
    bring_to_front(window)


def screen_box(widget: QWidget) -> tuple[int, int, int, int]:
    """The widget's (left, top, right, bottom) on screen in device pixels; Qt geometry is logical."""
    ratio: float = widget.devicePixelRatioF()
    top_left: QPoint = widget.mapToGlobal(QPoint(0, 0))
    return (round(top_left.x() * ratio), round(top_left.y() * ratio),
            round((top_left.x() + widget.width()) * ratio), round((top_left.y() + widget.height()) * ratio))


def require_window_on_top(window: QWidget, box: tuple[int, int, int, int]) -> None:
    """Another app (a toast, an overlay) can cover part of the window; a grab would save its pixels,
    so the corners, edge midpoints and centre of ``box`` must all show the editor window."""
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    left, top, right, bottom = box
    columns: tuple[int, int, int] = (left, (left + right) // 2, right - 1)
    rows: tuple[int, int, int] = (top, (top + bottom) // 2, bottom - 1)
    for x in columns:
        for y in rows:
            owner = user32.GetAncestor(user32.WindowFromPoint(wintypes.POINT(x, y)), GA_ROOT)
            if owner != window_handle(window):
                raise CaptureAborted(f"another window covers the editor at ({x}, {y})")


def grab_client_area(window: QWidget, client_size_px: tuple[int, int], png_path: Path) -> None:
    """Save ``client_size_px`` of the window's client area from its top-left corner as it is on
    screen (no OS title bar), without text chunks."""
    from PIL import ImageGrab
    left, top, _right, _bottom = screen_box(window)
    box: tuple[int, int, int, int] = (left, top, left + client_size_px[0], top + client_size_px[1])
    require_window_on_top(window, box)
    image = ImageGrab.grab(bbox=box, all_screens=True)
    if image.size != client_size_px:
        raise CaptureAborted(f"{png_path.name}: grabbed {image.size[0]}x{image.size[1]} px, "
                             f"asked for {client_size_px[0]}x{client_size_px[1]} px")
    image.save(png_path)
    strip_png_text_chunks(png_path)


def optimise_png(png_path: Path) -> None:
    oxipng: str | None = shutil.which("oxipng")
    if oxipng is None:
        LOGGER.warning("oxipng is not on PATH; %s stays unoptimised", png_path.name)
        return
    subprocess.run([oxipng, "--opt", OXIPNG_LEVEL, "--strip", "safe", str(png_path)], check=True)


def count_cards_without_thumbnails(window: QWidget) -> int:
    """Object cards on screen in any visible asset browser that still wait for their thumbnail."""
    from tededit.ui.asset_browser import AssetBrowser
    return sum(count_browser_cards_without_thumbnails(browser) for browser in window.findChildren(AssetBrowser)
               if browser.isVisible())


def count_browser_cards_without_thumbnails(browser: AssetBrowser) -> int:
    view: QAbstractItemView = browser.view
    model: QAbstractItemModel = view.model()
    viewport = view.viewport().rect()
    waiting = 0
    for row in range(model.rowCount()):
        index: QModelIndex = model.index(row, 0)
        if not view.visualRect(index).intersects(viewport):
            continue
        card = index.data(Qt.ItemDataRole.UserRole)
        # Decal and track cards (no choice) draw their own texture; a failed card never gets one.
        is_waiting: bool = card.choice is not None and not card.path and not card.failure
        if is_waiting:
            waiting += 1
    return waiting


def wait_until(is_done: Callable[[], bool], limit_ms: int, what: str) -> Iterator[int]:
    waited_ms = 0
    while not is_done():
        if waited_ms >= limit_ms:
            raise CaptureAborted(f"gave up waiting for {what} after {limit_ms} ms")
        waited_ms += POLL_MS
        yield POLL_MS


# -- the run -------------------------------------------------------------------------------------

class ReadmeCapture:
    """Drives one window through the shots as generator steps on the Qt event loop."""

    def __init__(self, plan: CapturePlan) -> None:
        from tededit.ui import main_window
        self.plan = plan
        self.main_window_module = main_window
        self.app: QApplication = QApplication.instance() or QApplication(["tededit-readme-capture"])
        self.window: MainWindow | None = None
        self.staged_shots_folder: Path = plan.work_folder / STAGED_SHOTS_FOLDER_NAME
        self.staged_paths: list[Path] = []
        self.presented_frames = 0
        self.frame_region: FrameRegion | None = None
        self._watched_view: QWidget | None = None
        self._steps: Iterator[int] = iter(())

    def editor_window(self) -> MainWindow:
        assert self.window is not None, "the editor window is built by run() before any shot"
        return self.window

    def start(self) -> NoReturn:
        from tededit.ui.timers import call_later
        self._steps = self.run()
        # call_later, never a lambda or a context singleShot (PySide retains those).
        call_later(0, self.app, self._on_step_timer_timeout)
        call_later(RUN_TIMEOUT_MS, self.app, self._on_run_timer_timeout)
        self.app.exec()
        LOGGER.error("the event loop ended before the run finished")
        self.finish(EXIT_FAILED)

    def run(self) -> Iterator[int]:
        self.staged_shots_folder.mkdir(parents=True, exist_ok=True)
        window: MainWindow = self.main_window_module.MainWindow()
        self.window = window
        window.show()
        resize_client_area(window, CAPTURE_CLIENT_SIZE_PX)
        yield SHOW_WAIT_MS
        yield from self.switch_shell("modern")      # the window starts in Legacy and enters Modern from there
        yield from wait_until(lambda: window.game_data is not None, GAME_DATA_WAIT_LIMIT_MS, "the game data")
        wanted: frozenset[str] = frozenset(self.plan.shots)
        if wanted & LAND_SHOTS:
            yield from self.open_stock_map(self.plan.land_map, "land")
        if HERO_SHOT in wanted:
            yield from self.shoot_hero()
        if CHECKS_SHOT in wanted:
            yield from self.shoot_gameplay_checks()
        if LEGACY_SHOT in wanted:
            yield from self.shoot_legacy_shell()
            yield from self.switch_shell("modern")
        if SPACE_SHOT in wanted:
            yield from self.open_stock_map(self.plan.space_map, "space")
            yield from self.shoot_space_map()
        publish_shots(self.staged_paths, self.plan.out)

    def open_stock_map(self, map_path: Path, kind: str) -> Iterator[int]:
        window: MainWindow = self.editor_window()
        if not window.open_map(str(map_path)):
            raise CaptureAborted(f"the map did not open: {map_path.name}")
        if window.document.kind != kind:
            raise CaptureAborted(f"{map_path.name} is a {window.document.kind} map, not a {kind} map")
        forget_recent_files(window)
        yield SETTLE_MS
        if kind == "land":
            self.frame_land_map()

    def switch_shell(self, shell_name: str) -> Iterator[int]:
        window: MainWindow = self.editor_window()
        if not window.interface_switcher.request(shell_name, persist=False):
            raise CaptureAborted(f"the switch to {shell_name} was refused: {window.statusBar().currentMessage()}")
        yield from wait_until(lambda: window.shell.name == shell_name and window.interface_switcher.pending is None,
                              SHELL_SWITCH_WAIT_LIMIT_MS, f"the {shell_name} shell")

    def show_3d_view(self) -> None:
        from tededit.ui.view_host import WORKSPACE_3D
        self.editor_window().view_host.show_workspace(WORKSPACE_3D)

    def frame_land_map(self) -> None:
        """Aim the shared camera and pick the Place type once; both shells show the same."""
        window: MainWindow = self.editor_window()
        region: FrameRegion = find_frame_region(window.document)
        LOGGER.info("framing: centre (%.0f, %.0f), %.0f%% water, %d objects", region.centre_x_world,
                    region.centre_y_world, region.water_ratio * 100, region.object_count)
        window.controllers.camera.set_pose(make_frame_camera(window.document, region))
        self.frame_region = region

    def choose_shown_place_type(self) -> None:
        """Called before each land shot: the catalogue that names the types arrives after the open."""
        window: MainWindow = self.editor_window()
        if self.frame_region is None or window.document.kind != "land":
            return
        choice: TemplateChoice | None = choose_place_type(window, self.frame_region)
        if choice is None:
            LOGGER.warning("no structure or prop is placed in the framed region; the Place type stays as it is")
            return
        LOGGER.info("Place type: %s", choice.name)
        window.controllers.objects.set("placement_type", choice)

    def shoot_hero(self) -> Iterator[int]:
        self.show_3d_view()
        yield from self.take_shot(HERO_SHOT)

    def shoot_gameplay_checks(self) -> Iterator[int]:
        window: MainWindow = self.editor_window()
        gameplay: GameplayController = window.controllers.gameplay
        tabs: QTabWidget = window.shell.right_panel.tabs
        tab_before_check: QWidget = tabs.currentWidget()
        if not gameplay.run_check(reveal=True):
            raise CaptureAborted(f"Check map did not start: {gameplay.check_message}")
        yield from wait_until(self.has_check_ended, CHECK_WAIT_LIMIT_MS, "Check map's findings")
        if gameplay.check_state != CHECK_DONE_STATE:
            raise CaptureAborted(f"Check map {gameplay.check_state}: {gameplay.check_message}")
        LOGGER.info("Check map: %d findings", len(gameplay.findings or ()))
        yield from self.take_shot(CHECKS_SHOT)
        tabs.setCurrentWidget(tab_before_check)

    def has_check_ended(self) -> bool:
        check_state: str = self.editor_window().controllers.gameplay.check_state
        return check_state == CHECK_DONE_STATE or check_state in CHECK_FAILED_STATES

    def shoot_legacy_shell(self) -> Iterator[int]:
        yield from self.switch_shell("legacy")
        self.show_3d_view()
        yield from self.take_shot(LEGACY_SHOT)

    def shoot_space_map(self) -> Iterator[int]:
        self.show_3d_view()
        yield from self.take_shot(SPACE_SHOT)

    def take_shot(self, shot_name: str) -> Iterator[int]:
        """Grab into the staging folder at the capture size, and again at the fallback width when
        the file is too big."""
        window: MainWindow = self.editor_window()
        png_path: Path = self.staged_shots_folder / f"{shot_name}.png"
        self.choose_shown_place_type()
        for client_size_px in (CAPTURE_CLIENT_SIZE_PX, FALLBACK_CLIENT_SIZE_PX):
            self.watch_view_presents()
            frames_before_resize: int = self.presented_frames
            resize_client_area(window, client_size_px)
            yield SETTLE_MS
            yield from wait_until(lambda frames=frames_before_resize: self.is_3d_view_ready(frames),
                                  RENDER_WAIT_LIMIT_MS, "the 3D view to present the loaded map")
            self.require_requested_renderer()
            yield from self.wait_for_thumbnails(shot_name)
            clear_status_message(window)
            yield STATUS_REPAINT_MS
            self.refuse_identifying_text(shot_name)
            grab_client_area(window, client_size_px, png_path)
            optimise_png(png_path)
            if png_path.stat().st_size <= MAX_SCREEN_BYTES:
                break
        else:
            LOGGER.warning("%s is still %d bytes at %d px wide", png_path.name, png_path.stat().st_size,
                           FALLBACK_WIDTH_PX)
        self.staged_paths.append(png_path)

    def watch_view_presents(self) -> None:
        """Count the frames the 3D view puts on screen: a D3D9 view reports each in frame_status, an
        OpenGL view emits frameSwapped. Connected once per view; a renderer restart builds a new one."""
        from tededit.ui.d3d_view import D3DView
        view: QWidget | None = self.editor_window().terrain_view
        if view is None or view is self._watched_view:
            return
        if isinstance(view, D3DView):
            view.frame_status.connect(self._on_view_frame_status)
        else:
            view.frameSwapped.connect(self._on_view_frame_swapped)
        self._watched_view = view

    def is_3d_view_ready(self, frames_before_resize: int) -> bool:
        """The 3D workspace is showing, the map's assets have arrived (MainWindow's private
        _map_loading) and the view has presented frames since the shot's resize."""
        window: MainWindow = self.editor_window()
        self.watch_view_presents()
        has_presented: bool = self.presented_frames >= frames_before_resize + MIN_PRESENTED_FRAMES
        return window.view_host.three_d_active() and has_presented and not window._map_loading()

    def require_requested_renderer(self) -> None:
        """Without tededit/native/tedrender.dll the editor falls back to OpenGL quietly, and the
        OpenGL view draws a space map as an empty grey view."""
        from tededit.ui.d3d_view import D3DView
        view: QWidget | None = self.editor_window().terrain_view
        if self.plan.renderer == "d3d9" and not isinstance(view, D3DView):
            reason: str = getattr(view, "renderer_fallback_reason", "")
            raise CaptureAborted(f"the 3D view is {type(view).__name__}, not Direct3D 9: {reason}")

    def _on_view_frame_status(self, status: str) -> None:
        if status == PRESENTED_FRAME_STATUS:
            self.presented_frames += 1

    def _on_view_frame_swapped(self) -> None:
        self.presented_frames += 1

    def wait_for_thumbnails(self, shot_name: str) -> Iterator[int]:
        """Until every object card on screen has its thumbnail, or THUMBNAIL_WAIT_SECONDS pass."""
        if not self.plan.use_thumbnails:
            return
        window: MainWindow = self.editor_window()
        waited_ms = 0
        limit_ms: int = THUMBNAIL_WAIT_SECONDS * 1000
        while count_cards_without_thumbnails(window) and waited_ms < limit_ms:
            waited_ms += POLL_MS
            yield POLL_MS
        waiting: int = count_cards_without_thumbnails(window)
        if waiting:
            LOGGER.warning("%s: %d object cards still have no thumbnail after %d s; taking the shot anyway",
                           shot_name, waiting, THUMBNAIL_WAIT_SECONDS)

    def refuse_identifying_text(self, shot_name: str) -> None:
        """Scan the window and every other visible top-level window (a dialog or floating dock)."""
        window: MainWindow = self.editor_window()
        windows: list[QWidget] = [window] + [widget for widget in QApplication.topLevelWidgets()
                                             if widget.isVisible() and widget is not window]
        findings: list[str] = [finding for widget in windows
                               for finding in find_identifying_text(widget, self.plan.forbidden)]
        if findings:
            raise CaptureAborted(f"{shot_name}: identifying text is showing, no shot taken:\n" + "\n".join(findings))

    def _on_step_timer_timeout(self) -> None:
        from tededit.ui.timers import call_later
        try:
            delay_ms: int = next(self._steps)
        except StopIteration:
            self.finish(EXIT_SAVED)
        except Exception:  # noqa: BLE001  (logged; the run must end and release the display)
            LOGGER.error("capture failed:\n%s", traceback.format_exc())
            self.finish(EXIT_FAILED)
        # One single-shot timer per step: the delay each step yields re-arms it for the next.
        call_later(delay_ms, self.app, self._on_step_timer_timeout)

    def _on_run_timer_timeout(self) -> None:
        LOGGER.error("the run hung for %d ms", RUN_TIMEOUT_MS)
        self.finish(EXIT_HUNG)

    def finish(self, exit_code: int) -> NoReturn:
        """Release the window, its renderer and its thumbnail worker and exit; the process exits
        directly because Qt teardown with a live D3D9 device can hang. The parent process deletes
        the throwaway folder once this one has gone."""
        if self.window is not None:
            try:
                release_window(self.window)
            except Exception:  # noqa: BLE001  (logged; the process must still exit)
                LOGGER.exception("window cleanup failed")
        LOGGER.info("exit %d", exit_code)
        logging.shutdown()
        os._exit(exit_code)


def release_window(window: MainWindow) -> None:
    """Couples to MainWindow's private _detach_tasks and _detach_document, as a window close does."""
    window.thumbnail_manager.shutdown()       # kills the thumbnail worker process
    window.autosave.close()
    if window.terrain_view is not None and hasattr(window.terrain_view, "cleanup"):
        window.terrain_view.cleanup()
    window._detach_tasks()
    window._detach_document()
    window.hide()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=USAGE_NOTES,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game-root", required=True, type=Path,
                        help="the game folder (the one holding Data), e.g. the FoC 'corruption' folder")
    parser.add_argument("--land-map", required=True, help="stock land map name, e.g. _MP_LAND_NABOO")
    parser.add_argument("--space-map", required=True, help="stock space map name")
    parser.add_argument("--out", type=Path, default=REPOSITORY / "docs" / "images" / "screens")
    parser.add_argument("--renderer", choices=tuple(RENDERER_SETTING_VALUES), default="d3d9")
    parser.add_argument("--thumbnails", action=argparse.BooleanOptionalAction, default=True,
                        help="run the thumbnail worker (cache in the throwaway folder) so object cards show models")
    parser.add_argument("--only", action="append", choices=SHOT_NAMES, default=[],
                        help="take only this shot (repeatable; default all four), e.g. to retake one")
    parser.add_argument("--forbid", action="append", default=[],
                        help="more text no shot may show, such as a mod name (repeatable)")
    # Set by the parent process for the capture child; never given by hand.
    parser.add_argument(WORK_FOLDER_ARGUMENT, type=Path, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Run the capture in a child process and delete the throwaway folder once it has exited: the
    graphics driver keeps its shader cache, under the redirected LOCALAPPDATA, open until the
    capturing process ends."""
    args: argparse.Namespace = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.work_folder is not None:
        run_capture(args)
    print(PRE_RUN_NOTICE, flush=True)
    work_folder = Path(tempfile.mkdtemp(prefix=WORK_FOLDER_PREFIX))
    try:
        child_command: list[str] = [sys.executable, str(Path(__file__).resolve()), *argv,
                                    WORK_FOLDER_ARGUMENT, str(work_folder)]
        return subprocess.run(child_command, check=False).returncode
    finally:
        delete_work_folder(work_folder)


def run_capture(args: argparse.Namespace) -> NoReturn:
    """The capture child: isolate the editor in ``args.work_folder``, extract the maps and run."""
    if args.renderer == "d3d9":
        from tededit.d3d.renderer import load_dll
        load_dll()      # raises naming the missing DLL instead of letting the editor fall back to OpenGL
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work_folder: Path = args.work_folder
    isolate_editor_profile(work_folder, args.game_root, args.renderer, use_thumbnails=args.thumbnails)
    from tededit.gamedata import GameData
    game: GameData = GameData(args.game_root)
    maps_folder: Path = work_folder / MAPS_FOLDER_NAME
    maps_folder.mkdir()
    plan: CapturePlan = CapturePlan(
        land_map=extract_stock_map(game, args.land_map, maps_folder),
        space_map=extract_stock_map(game, args.space_map, maps_folder),
        out=out, forbidden=default_forbidden_strings(args.game_root) + args.forbid,
        work_folder=work_folder, use_thumbnails=args.thumbnails, renderer=args.renderer,
        shots=tuple(args.only) or SHOT_NAMES)
    silence_message_boxes()
    ReadmeCapture(plan).start()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
