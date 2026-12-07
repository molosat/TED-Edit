"""Server-owned sessions and canonical path exclusion; live attachment comes later."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal, Protocol, TypedDict
from uuid import uuid4

from tededit import gamedata, headless, profiles
from tededit.document import MapDocument

from .background import BackgroundSession, GameFolders, SettingsSource, read_settings
from .registry import AgentContext, AgentToolError
from .bridge_protocol import LIVE_UNAVAILABLE as LIVE_UNAVAILABLE
from .results import ToolResult

class MapSize(TypedDict):
    width: float
    height: float


class Session(Protocol):
    session_id: str
    mode: Literal["live", "background"]

    @property
    def path(self) -> Path | None: ...

    def call(self, name: str, arguments: dict[str, object]) -> ToolResult: ...
    def close(self) -> None: ...


class SessionTable:
    def __init__(self, settings_source: SettingsSource = read_settings, *,
                 bridge_directory: Path | None = None) -> None:
        self.folders: GameFolders = settings_source()
        self.sessions: dict[str, Session] = {}
        self._game: headless.Game | None = None
        self._game_loaded = False
        self.bridge_directory: Path | None = bridge_directory

    def open_live(self, path: Path | None = None, *, create: str | None = None,
                  arguments: dict[str, object] | None = None) -> Session:
        from .live import LiveSession

        if path is not None:
            self.require_available(path)
        session: LiveSession = LiveSession(self.bridge_directory, path=path, create=create, arguments=arguments)
        try:
            if session.path is not None:
                self.require_available(session.path)
        except AgentToolError:
            session.close()
            raise
        self.sessions[session.session_id] = session
        return session

    def _refresh_live_paths(self) -> None:
        from .live import LiveSession

        for session in self.sessions.values():
            if isinstance(session, LiveSession):
                session.refresh_path()

    def is_open(self, path: Path) -> str | None:
        self._refresh_live_paths()
        target: Path = path.expanduser().resolve()
        for session in self.sessions.values():
            if session.path is not None and session.path.resolve() == target:
                return session.mode
        return None

    def require_available(
        self, path: Path, *, except_session: str | None = None
    ) -> None:
        self._refresh_live_paths()
        target: Path = path.expanduser().resolve()
        for session in self.sessions.values():
            if session.session_id == except_session:
                continue
            if session.path is not None and session.path.resolve() == target:
                raise AgentToolError(
                    f"This map is already open in {session.mode}; use that session"
                )

    def configured_game(self) -> headless.Game | None:
        if not self._game_loaded:
            if self.folders.game is not None:
                self._game = headless.load_game(
                    self.folders.game, self.folders.mod
                )
            self._game_loaded = True
        return self._game

    def reference_context(self) -> AgentContext:
        game: headless.Game | None = self.configured_game()
        document: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
        return AgentContext(document, game, headless.provider_for(document, game))

    def _add_background(self, document: MapDocument) -> BackgroundSession:
        game = self.configured_game()
        if game is not None:
            # XML is cached for the server's lifetime, while profile edits must
            # take effect on the next map open.
            library, _ = profiles.load()
            overrides = library.categories_for_mod(game.mod)
            if overrides != game.category_overrides:
                game = self._game = replace(game, category_overrides=overrides)
        session: BackgroundSession = BackgroundSession(
            uuid4().hex, document, game
        )
        self.sessions[session.session_id] = session
        return session

    def open_background(self, path: Path) -> Session:
        virtual_path: str = path.as_posix().replace("\\", "/")
        if not path.is_absolute() and virtual_path.upper().startswith("DATA/"):
            if self.folders.game is None:
                raise AgentToolError("Configure a game folder before opening a game-relative reference map")
            mods: tuple[Path, ...] = (self.folders.mod,) if self.folders.mod is not None else ()
            source: gamedata.GameData = gamedata.GameData(self.folders.game, mods=mods)
            document: MapDocument = MapDocument.from_bytes(source.read(virtual_path), persist_cache=False)
            session: BackgroundSession = self._add_background(document)
            session.reference_path = virtual_path
            return session
        target: Path = path.expanduser().resolve()
        self.require_available(target)
        return self._add_background(MapDocument.open(target))

    def new_background(self, kind: Literal["land", "space"], size: MapSize) -> Session:
        dimensions: str = f"{size['width']:g}x{size['height']:g}"
        document: MapDocument = (
            MapDocument.new(kind, patches=dimensions)
            if kind == "land"
            else MapDocument.new(kind, extent=dimensions)
        )
        return self._add_background(document)

    def get(self, session_id: str) -> Session:
        try:
            return self.sessions[session_id]
        except KeyError as error:
            raise AgentToolError(f"Unknown session {session_id!r}") from error

    def close(self, session_id: str) -> None:
        self.get(session_id).close()
        del self.sessions[session_id]
