"""A journey's editor window, kept away from the owner's settings and profile: settings in an
ini file, caches, autosave and library under a journey folder, thumbnails never started. It
reads the owner's game folder from the registry once and never writes there. It does not
take the foreground or run steps (runner.py does).

The redirect is process-wide (main_window.QSettings, ThumbnailManager._spawn, environment
variables): the runner's editor process is one journey, so nothing needs to be put back."""

from __future__ import annotations

import os
import winreg
from pathlib import Path

from PySide6.QtCore import QSettings

from tededit.thumbnails.manager import ThumbnailManager
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow

# Every fixture, save target and Recent files entry lives here, outside the user profile,
# so no path the editor shows carries the Windows user name.
_PUBLIC_PROFILE = Path(os.environ.get("PUBLIC") or (Path(os.environ.get("SystemDrive", "C:") + "/") / "Users" / "Public"))
JOURNEYS_ROOT = _PUBLIC_PROFILE / "Documents" / "TED-Edit" / "journey-workspace"
SETTINGS_FILE_NAME = "tededit.ini"
OUTPUT_FOLDER_NAME = "maps"
MOD_FOLDER_NAME = "mod"
# Folders under a journey folder that stand in for the owner's profile folders.
PROFILE_FOLDERS: dict[str, str] = {
    "LOCALAPPDATA": "user",
    "APPDATA": "roaming",
    "TEDEDIT_AUTOSAVE_DIR": "autosave",
    "TEDEDIT_USER_LIBRARY": "library",
}
# Where QSettings("tededit", "tededit") lives on Windows; read only.
OWNER_SETTINGS_KEY = r"Software\tededit\tededit"
GAME_FOLDER_SETTING = "gameFolder"

WINDOW_WIDTH_PX = 1600
WINDOW_HEIGHT_PX = 900
DIRECT3D9_RENDERER = "Direct3D9"
MODERN_INTERFACE = "modern"
# The first-run banner is not what journeys test; seen, it stays out of every still.
BANNER_SEEN_SETTING = "modern/bannerSeen"


def read_owner_game_folder() -> str:
    """The owner's configured game folder, or "" if none is set. Opens the key read-only."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, OWNER_SETTINGS_KEY, 0, winreg.KEY_READ) as key:
            game_folder, _value_type = winreg.QueryValueEx(key, GAME_FOLDER_SETTING)
    except FileNotFoundError:
        return ""  # no key or no value: the window finds an install itself (find_game_roots)
    return str(game_folder)


def isolate_profile(root: Path) -> None:
    """Point the editor's settings, profile folders and thumbnail worker away from the owner."""
    for variable, folder_name in PROFILE_FOLDERS.items():
        folder: Path = root / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(folder)
    settings_path: Path = root / SETTINGS_FILE_NAME
    # The window asks for QSettings("tededit", "tededit"); every such request gets the ini.
    main_window.QSettings = lambda *_args: QSettings(str(settings_path), QSettings.Format.IniFormat)
    # Thumbnails stay placeholders: the worker process would count on the progress pill.
    ThumbnailManager._spawn = lambda _manager: None


def make_isolated_window(root: Path) -> MainWindow:
    """A shown 1600x900 editor window on Direct3D 9 in the Modern interface, its settings
    under ``root``, the owner's game folder, and a mod and an output folder under ``root``."""
    isolate_profile(root)
    mod_folder: Path = root / MOD_FOLDER_NAME
    # A mod root needs a Data folder; an empty one overrides nothing in the game.
    (mod_folder / "Data").mkdir(parents=True, exist_ok=True)
    output_folder_of_root(root).mkdir(parents=True, exist_ok=True)
    settings: QSettings = main_window.QSettings("tededit", "tededit")
    settings.setValue("terrainRenderer", DIRECT3D9_RENDERER)
    settings.setValue("modFolder", str(mod_folder))
    settings.setValue("interface", MODERN_INTERFACE)
    settings.setValue(BANNER_SEEN_SETTING, True)
    game_folder: str = read_owner_game_folder()
    if game_folder:
        settings.setValue(GAME_FOLDER_SETTING, game_folder)
    settings.sync()
    window = MainWindow()
    window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    window.move(window.screen().availableGeometry().topLeft())
    window.show()
    window.apply_saved_interface()
    return window


def output_folder(window: MainWindow) -> Path:
    """Where a journey saves maps: the output folder beside the window's settings file."""
    return output_folder_of_root(Path(window.settings.fileName()).parent)


def output_folder_of_root(root: Path) -> Path:
    return root / OUTPUT_FOLDER_NAME
