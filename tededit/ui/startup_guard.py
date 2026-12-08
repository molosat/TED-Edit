"""Keeps a crash during startup from repeating on every launch: a lock file is held until the
window has been up for STARTUP_SETTLED_MS, and a launch that finds it left by a dead process
resets the saved settings (backed up first) and clears the caches. Autosaves are never touched."""

import logging
import os
import shutil
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QLockFile, QSettings

LOCK_NAME = "starting-up.lock"
# A window that has been up this long has started: a crash after it does not reset anything.
STARTUP_SETTLED_MS = 15_000
# Kept through a reset: the folders the user chose are not a cause of crashes and are tedious to find again.
# Must match the keys ui/main_window.py saves them under (the profile keys and recentFiles).
KEPT_SETTINGS = ("gameFolder", "modFolder", "testGameSlot", "recentFiles")
# Rebuilt from the game data on demand; the autosave folder beside them is not a cache.
# Must match gamedata._cache_dir and thumbnails/cache.default_root under %LOCALAPPDATA%\TED-Edit.
CACHE_FOLDERS = ("cache", "thumbnails")
RESET_NOTICE = "TED-Edit did not finish starting last time, so it has reset its settings to the defaults."

_LOG: logging.Logger = logging.getLogger(__name__)
# This process's hold on the lock while it starts; None once started (or never held).
_starting_lock: QLockFile | None = None


def app_data_directory() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "TED-Edit"


def _lock_file() -> QLockFile:
    lock = QLockFile(str(app_data_directory() / LOCK_NAME))
    # Only a dead owner makes the lock stale; a slow start is not stale.
    lock.setStaleLockTime(0)
    return lock


def reset_after_failed_start(settings: QSettings) -> str:
    """At startup, before any window reads the settings: when the last launch died while starting,
    back up and reset the settings and clear the caches. Returns the notice to show, or ""."""
    if not (app_data_directory() / LOCK_NAME).exists():
        return ""
    probe: QLockFile = _lock_file()
    # A live owner is another TED-Edit still starting, not a failure.
    if not probe.tryLock(0):
        return ""
    probe.unlock()
    backup_path: Path | None = _back_up_settings(settings)
    _reset_settings(settings)
    _clear_caches()
    kept: str = f"the old settings are saved in {backup_path}" if backup_path else "the old settings could not be backed up"
    return f"{RESET_NOTICE} Your game and mod folders were kept; {kept}."


def _back_up_settings(settings: QSettings) -> Path | None:
    """The backup's path, or None when it could not be written (the reset still goes ahead:
    ending the crash loop matters more than the old settings)."""
    stamp: str = datetime.now().strftime("%Y%m%d-%H%M%S")
    path: Path = app_data_directory() / f"settings-backup-{stamp}.ini"
    backup = QSettings(str(path), QSettings.Format.IniFormat)
    for key in settings.allKeys():
        backup.setValue(key, settings.value(key))
    backup.sync()
    if backup.status() != QSettings.Status.NoError:
        _LOG.error("Cannot back up the settings to %s: %s", path, backup.status())
        return None
    return path


def _reset_settings(settings: QSettings) -> None:
    for key in settings.allKeys():
        if key not in KEPT_SETTINGS:
            settings.remove(key)
    settings.sync()


def _clear_caches() -> None:
    for folder in CACHE_FOLDERS:
        cache_path: Path = app_data_directory() / folder
        if not cache_path.exists():
            continue
        # A file the dead session's worker still holds stays behind: the cache rebuilds around it,
        # and the reset must not stop TED-Edit from starting.
        shutil.rmtree(cache_path, onexc=lambda _function, path, error: _LOG.warning("Cannot clear %s: %s", path, error))


def hold_startup_lock() -> None:
    """Called before the window is built; released by release_startup_lock once it has started."""
    global _starting_lock
    if _starting_lock is not None:
        return
    app_data_directory().mkdir(parents=True, exist_ok=True)
    lock: QLockFile = _lock_file()
    # While another launch is starting at the same moment, this one runs unguarded.
    if lock.tryLock(0):
        _starting_lock = lock


def release_startup_lock() -> None:
    global _starting_lock
    if _starting_lock is not None:
        _starting_lock.unlock()
        _starting_lock = None
