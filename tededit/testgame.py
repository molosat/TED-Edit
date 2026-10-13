"""Install a saved map in a mod skirmish slot and launch FoC."""

import os
from pathlib import Path
import re
import subprocess
import tempfile


SLOT = re.compile(r"^_MP_(LAND|SPACE)_[A-Z0-9_]+$", re.I | re.ASCII)


def slot_names(game_data, kind):
    """List shipped multiplayer slots for a map kind."""
    if game_data is None or kind.lower() not in ("land", "space"):
        return []
    try:
        names = game_data.list(f"DATA/ART/MAPS/_MP_{kind.upper()}_*.TED")
        paths = [Path(name.replace("\\", "/").upper()) for name in names]
        return sorted({path.stem for path in paths
                       if path.suffix == ".TED" and SLOT.fullmatch(path.stem)
                       and path.stem.startswith(f"_MP_{kind.upper()}_")})
    except Exception:
        return []


def game_executable(root):
    """Find the retail FoC launcher."""
    for name in ("swfoc.exe", "StarWarsG.exe"):
        path = Path(root) / name
        if path.is_file():
            return path
    raise ValueError(f"No swfoc.exe or StarWarsG.exe in {root}")


def install_test_map(map_path, game_root, mod_folder, slot):
    """Atomically replace a mod's multiplayer slot with saved map bytes."""
    root, mod = Path(game_root).resolve(), Path(mod_folder).resolve()
    data = (root / "Data").resolve()
    if mod == root or mod == data or data in mod.parents:
        raise ValueError("Choose a mod folder outside the game's own Data directory and game root")
    if not SLOT.fullmatch(slot):
        raise ValueError("Slot must be _MP_LAND_<NAME> or _MP_SPACE_<NAME>, without an extension")
    target = mod / "Data/Art/Maps" / f"{slot.upper()}.TED"
    payload = Path(map_path).read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def launch_arguments(game_root, mod_folder, windowed):
    """Build the retail MODPATH command line and working directory."""
    root, mod = Path(game_root).resolve(), Path(mod_folder).resolve()
    value = mod.relative_to(root) if mod.is_relative_to(root) else mod
    modpath = str(value).replace("/", "\\")
    argv = [str(game_executable(root)), f"MODPATH={modpath}"]
    if windowed:
        argv.append("WINDOWED")
    return argv, root


def launch(game_root, mod_folder, windowed, popen=subprocess.Popen):
    """Start the game without waiting for it to exit."""
    argv, cwd = launch_arguments(game_root, mod_folder, windowed)
    if os.name == "nt":
        options = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        options = {"start_new_session": True}
    return popen(argv, cwd=cwd, **options)
