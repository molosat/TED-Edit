"""Keeps a Direct3D 9 crash from repeating on every launch: a lock file is held while the
Direct3D 9 view runs, and a launch that finds it left by a dead session switches to OpenGL.
Failures the 3D view reports itself are not handled here (ui/recovery.py does that)."""

import os
from pathlib import Path

from PySide6.QtCore import QLockFile, QSettings

# The renderer setting, shared by every reader (main_window.create_terrain_view, the menus, Modern Settings).
RENDERER_KEY = "terrainRenderer"
DIRECT3D9 = "Direct3D9"
OPENGL = "OpenGL"
# Used until the user picks one. Direct3D 9 runs the game's own shaders; OpenGL is the frozen fallback
# that a missing DirectX runtime or a Direct3D 9 crash (below) switches to by itself.
DEFAULT_RENDERER = DIRECT3D9
LOCK_NAME = "direct3d9-running.lock"
FALLBACK_NOTICE = ("TED-Edit closed unexpectedly last time while using the Direct3D 9 renderer, "
                   "so it is using OpenGL now. Choose Direct3D 9 in Settings to try it again.")

# This process's hold on the lock while its Direct3D 9 view runs; None when it holds none.
_running_lock: QLockFile | None = None


def saved_renderer(settings: QSettings) -> str:
    """The chosen renderer, or DEFAULT_RENDERER while the user has not picked one."""
    return str(settings.value(RENDERER_KEY, DEFAULT_RENDERER))


def _lock_path() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "TED-Edit" / LOCK_NAME


def _lock_file() -> QLockFile:
    lock = QLockFile(str(_lock_path()))
    # Only a dead owner makes the lock stale; a long session is not stale.
    lock.setStaleLockTime(0)
    return lock


def fall_back_if_direct3d9_crashed(settings: QSettings) -> str:
    """At startup, before any window reads the renderer: switch a Direct3D 9 choice to OpenGL
    when the last session to run Direct3D 9 died holding the lock. Returns the notice to show,
    or "" when nothing changed."""
    if saved_renderer(settings) != DIRECT3D9 or not _lock_path().exists():
        return ""
    probe: QLockFile = _lock_file()
    # A live owner is another TED-Edit running Direct3D 9 right now, not a crash.
    if not probe.tryLock(0):
        return ""
    probe.unlock()
    settings.setValue(RENDERER_KEY, OPENGL)
    return FALLBACK_NOTICE


def hold_direct3d9_lock() -> None:
    """Called just before a Direct3D 9 view is created."""
    global _running_lock
    if _running_lock is not None:
        return
    _lock_path().parent.mkdir(parents=True, exist_ok=True)
    lock: QLockFile = _lock_file()
    # While another live session holds it, this one runs unguarded: one lock per user.
    if lock.tryLock(0):
        _running_lock = lock


def release_direct3d9_lock() -> None:
    """Called on a clean exit, so the next launch keeps Direct3D 9."""
    global _running_lock
    if _running_lock is not None:
        _running_lock.unlock()
        _running_lock = None
