"""Background document ownership and read-only configured game loading; no GUI state."""

from __future__ import annotations

import sys
from collections.abc import Callable
from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tededit import headless
from tededit.document import MapDocument

from .registry import AgentContext, run_tool
from .results import ToolResult


@dataclass(frozen=True)
class GameFolders:
    game: Path | None = None
    mod: Path | None = None


def read_settings(path: Path | None = None) -> GameFolders:
    """Read an injected Qt INI file, or the editor's Windows registry values."""
    values: dict[str, str] = {}
    if path is not None:
        settings: ConfigParser = ConfigParser(interpolation=None)
        settings.read(path, encoding="utf-8")
        if settings.has_section("General"):
            values = dict(settings["General"])
    elif sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\tededit\tededit",
                access=winreg.KEY_READ,
            ) as key:
                for name in ("gameFolder", "modFolder"):
                    try:
                        values[name.lower()] = str(winreg.QueryValueEx(key, name)[0])
                    except FileNotFoundError:
                        continue  # An unset folder is the editor's default.
        except FileNotFoundError:
            return GameFolders()
    game: str = values.get("gamefolder", "")
    mod: str = values.get("modfolder", "")
    return GameFolders(Path(game) if game else None, Path(mod) if mod else None)


SettingsSource = Callable[[], GameFolders]


class BackgroundSession:
    mode: Literal["background"] = "background"

    def __init__(
        self, session_id: str, document: MapDocument, game: headless.Game | None
    ) -> None:
        self.session_id: str = session_id
        self.reference_path: str | None = None
        self.context: AgentContext = AgentContext(
            document, game, headless.provider_for(document, game)
        )
        if game is not None:
            headless.attach_game(document, game)

    @property
    def path(self) -> Path | None:
        return self.context.document.path

    def call(self, name: str, arguments: dict[str, object]) -> ToolResult:
        return run_tool(self.context, name, arguments)

    def close(self) -> None:
        # Documents have no open file handles or autosave workers to release.
        return None
