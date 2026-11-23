"""The game inputs hash: one digest of the game files a journey's editor reads, so the report
can tell when a baseline was recorded against other game or mod files. Like the natives
manifest (tools/select_natives.py), it hashes names, sizes and modification times, not file
contents. It decides nothing about comparability; the report does."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

DATA_FOLDER_NAME = "Data"
MEG_SUFFIX = ".meg"
# The editor falls back to the base game beside a Forces of Corruption folder
# (tededit/gamedata.py), so its megs are inputs too.
BASE_GAME_FOLDER_NAME = "GameData"


def game_inputs_hash(game_folder: Path, mod_folder: Path | None) -> str:
    """SHA-256 over the Data megs of the game (and of the base game beside it) and every file
    under the mod folder, each as "<label>/<relative path> <size> <mtime_ns>"."""
    digest = hashlib.sha256()
    for line in game_input_lines(game_folder, mod_folder):
        digest.update(line.encode("utf-8") + b"\n")
    return digest.hexdigest()


def game_input_lines(game_folder: Path, mod_folder: Path | None) -> list[str]:
    lines: list[str] = [*_meg_lines("game", game_folder / DATA_FOLDER_NAME),
                        *_meg_lines("base game", game_folder.parent / BASE_GAME_FOLDER_NAME / DATA_FOLDER_NAME)]
    if mod_folder is not None:
        lines.extend(_tree_lines("mod", mod_folder))
    return lines


def _meg_lines(label: str, data_folder: Path) -> list[str]:
    if not data_folder.is_dir():
        return []  # a missing base game is an input state too: its absence changes the hash
    megs: list[Path] = sorted(path for path in data_folder.iterdir()
                              if path.is_file() and path.suffix.casefold() == MEG_SUFFIX)
    return [_file_line(label, meg, data_folder) for meg in megs]


def _tree_lines(label: str, folder: Path) -> list[str]:
    files: list[Path] = sorted(Path(root) / name for root, _folders, names in os.walk(folder) for name in names)
    return [_file_line(label, path, folder) for path in files]


def _file_line(label: str, path: Path, root: Path) -> str:
    # Names are case-folded: Windows treats Data\Config.meg and data\config.meg as one file.
    stat: os.stat_result = path.stat()
    return f"{label}/{path.relative_to(root).as_posix().casefold()} {stat.st_size} {stat.st_mtime_ns}"
