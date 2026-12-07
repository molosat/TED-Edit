"""Background lifecycle, writer exclusion and profile isolation; no real settings."""

from collections.abc import Iterator
import os
import sys
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from tededit import headless, profiles
from tededit.agent.background import BackgroundSession, GameFolders, read_settings
from tededit.agent.registry import AgentToolError
from tededit.agent.results import ToolResult
from tededit.agent.server import call_tool
from tededit.agent.sessions import LIVE_UNAVAILABLE, Session, SessionTable
from tededit.document import MapDocument
from tededit.templates import XmlCatalogue

SPACE_WIDTH_WORLD_UNITS = 10000
SPACE_HEIGHT_WORLD_UNITS = 8000


@pytest.fixture(autouse=True)
def untouched_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    roots: list[Path] = [tmp_path / "local", tmp_path / "roaming"]
    for name, root in zip(("LOCALAPPDATA", "APPDATA"), roots):
        monkeypatch.setenv(name, str(root))
        root.mkdir()
        (root / "sentinel").write_bytes(b"unchanged")
    yield
    assert all((root / "sentinel").read_bytes() == b"unchanged" for root in roots)
    assert sorted(path.name for path in roots[1].iterdir()) == ["sentinel"]
    for path in roots[0].rglob("*"):
        if path.is_file() and path.name != "sentinel":
            assert path.is_relative_to(roots[0] / "TED-Edit" / "cache")


@pytest.fixture
def table() -> SessionTable:
    return SessionTable(GameFolders)


@pytest.fixture
def map_path(tmp_path: Path) -> Path:
    path: Path = tmp_path / "maps" / "land.ted"
    path.parent.mkdir()
    document: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=True)
    document.set_field("map.name", None, "Session fixture")
    document.save_copy(path)
    return path


def test_settings_path_is_read_only(tmp_path: Path) -> None:
    path: Path = tmp_path / "settings.ini"
    original = b"[General]\ngameFolder=game\nmodFolder=mod\n"
    path.write_bytes(original)
    assert read_settings(path) == GameFolders(Path("game"), Path("mod"))
    assert path.read_bytes() == original
    missing: Path = tmp_path / "missing.ini"
    assert read_settings(missing) == GameFolders()
    assert not missing.exists()


def test_second_open_and_save_as_exclude_existing_writers(
    table: SessionTable, map_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session: Session = table.open_background(map_path)
    monkeypatch.chdir(map_path.parent.parent)
    alias: Path = Path("maps") / ".." / "maps" / map_path.name
    assert not alias.is_absolute()
    assert alias.exists()
    assert table.is_open(alias) == "background"
    with pytest.raises(
        AgentToolError, match="This map is already open in background; use that session"
    ):
        table.open_background(alias)
    other: Session = table.new_background("land", {"width": 1, "height": 1})
    with pytest.raises(AgentToolError, match="already open"):
        call_tool(
            table, "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": other.session_id, "path": str(alias)}
        )
    table.close(session.session_id)
    assert table.is_open(alias) is None
    assert table.open_background(alias).path == map_path.resolve()


def test_live_writer_is_also_excluded(table: SessionTable, map_path: Path) -> None:
    live: Mock = Mock(session_id="live", mode="live", path=map_path)
    table.sessions[live.session_id] = live
    assert table.is_open(map_path) == "live"
    with pytest.raises(
        AgentToolError, match="This map is already open in live; use that session"
    ):
        table.open_background(map_path)


def test_one_game_is_shared_per_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folders = GameFolders(tmp_path / "game", tmp_path / "mod")
    game = headless.Game(Mock(), {}, XmlCatalogue({}, [], (), {}), folders.mod)
    load: Mock = Mock(return_value=game)
    attach: Mock = Mock()
    monkeypatch.setattr(headless, "load_game", load)
    monkeypatch.setattr(headless, "attach_game", attach)
    monkeypatch.setattr(headless, "provider_for", Mock())
    table: SessionTable = SessionTable(lambda: folders)
    first: BackgroundSession = cast(
        BackgroundSession, table.new_background("land", {"width": 1, "height": 1})
    )
    second: BackgroundSession = cast(
        BackgroundSession,
        table.new_background(
            "space",
            {"width": SPACE_WIDTH_WORLD_UNITS, "height": SPACE_HEIGHT_WORLD_UNITS},
        ),
    )
    load.assert_called_once_with(folders.game, folders.mod)
    assert first.context.game is second.context.game is game
    assert first.context.document is not second.context.document
    assert attach.call_count == 2
    profiles.update(lambda library: profiles.with_category_override(library, folders.mod, "CRATE", "Markers"))
    third = table.new_background("land", {"width": 1, "height": 1})
    assert third.context.game.catalogue is game.catalogue
    assert third.context.game.category_overrides == {"CRATE": "Markers"}
    load.assert_called_once_with(folders.game, folders.mod)


def test_session_operations_are_not_edit_transactions(
    table: SessionTable, tmp_path: Path
) -> None:
    result: ToolResult = call_tool(
        table,
        "new_land_map",
        {"width_patches": 1, "height_patches": 1, "mode": "background"},
    )
    session_id: str = str(result.data["session"])
    session: BackgroundSession = cast(BackgroundSession, table.get(session_id))
    assert session.path is None
    with pytest.raises(AgentToolError, match="save_map_as"):
        call_tool(table, "save_map", {"unreviewed_reason": "Save-path regression test", "session": session_id})
    session.context.document.set_field("map.name", None, "Session save")
    history_before: tuple = session.context.document.history.entries()
    first: Path = tmp_path / "first.ted"
    second: Path = tmp_path / "second.ted"
    call_tool(table, "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": session_id, "path": str(first)})
    call_tool(table, "save_map_as", {"unreviewed_reason": "Save-path regression test", "session": session_id, "path": str(second)})
    call_tool(table, "save_map", {"unreviewed_reason": "Save-path regression test", "session": session_id})
    assert first.exists() and second.exists()
    assert session.path == second.resolve()
    assert table.is_open(first) is None
    assert table.is_open(second) == "background"
    assert session.context.document.history.entries() == history_before
    call_tool(table, "close_map", {"session": session_id})
    with pytest.raises(AgentToolError, match="Unknown session"):
        table.get(session_id)


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("open_map", {"path": "unused.ted", "mode": "live"}),
        ("new_land_map", {"width_patches": 1, "height_patches": 1, "mode": "live"}),
        (
            "new_space_map",
            {
                "width": SPACE_WIDTH_WORLD_UNITS,
                "height": SPACE_HEIGHT_WORLD_UNITS,
                "mode": "live",
            },
        ),
    ],
)
def test_live_openers_return_exact_refusal(
    table: SessionTable, name: str, arguments: dict[str, object]
) -> None:
    with pytest.raises(AgentToolError) as error:
        call_tool(table, name, arguments)
    assert str(error.value) == LIVE_UNAVAILABLE
    assert not table.sessions


def test_real_game_load_uses_editor_cache(table: SessionTable, tmp_path: Path) -> None:
    root: Path = tmp_path / "game"
    xml: Path = root / "Data" / "XML"
    xml.mkdir(parents=True)
    (xml / "GAMEOBJECTFILES.XML").write_text(
        "<Files><File>OBJECTS.XML</File></Files>", encoding="utf-8"
    )
    (xml / "OBJECTS.XML").write_text(
        '<Objects><Prop Name="PROP_TEST"/></Objects>', encoding="utf-8"
    )
    (xml / "FACTIONFILES.XML").write_text("<Files/>", encoding="utf-8")
    configured: SessionTable = SessionTable(lambda: GameFolders(root))
    configured.new_background("land", {"width": 1, "height": 1})
    assert list((tmp_path / "local" / "TED-Edit" / "cache").glob("types-*.json"))
    assert set(root.rglob("*")) == {
        root / "Data",
        xml,
        xml / "GAMEOBJECTFILES.XML",
        xml / "OBJECTS.XML",
        xml / "FACTIONFILES.XML",
    }


def test_space_dimensions_and_environment_preset(
    table: SessionTable, tmp_path: Path
) -> None:
    created: ToolResult = call_tool(
        table,
        "new_space_map",
        {
            "width": SPACE_WIDTH_WORLD_UNITS,
            "height": SPACE_HEIGHT_WORLD_UNITS,
            "mode": "background",
        },
    )
    space: BackgroundSession = cast(
        BackgroundSession, table.get(str(created.data["session"]))
    )
    assert space.context.document.kind == "space"
    assert space.context.document.space_extent == (
        SPACE_WIDTH_WORLD_UNITS,
        SPACE_HEIGHT_WORLD_UNITS,
    )
    source: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=True)
    preset: Path = tmp_path / "environment.tee"
    preset.write_bytes(source.export_environment_set())
    created = call_tool(
        table,
        "new_land_map",
        {
            "width_patches": 1,
            "height_patches": 1,
            "mode": "background",
            "environment_preset": str(preset),
        },
    )
    land: BackgroundSession = cast(
        BackgroundSession, table.get(str(created.data["session"]))
    )
    assert (
        land.context.document.export_environment_set()
        == source.export_environment_set()
    )
    before: set[str] = set(table.sessions)
    with pytest.raises(AgentToolError):
        call_tool(
            table,
            "new_land_map",
            {
                "width_patches": 1,
                "height_patches": 1,
                "mode": "background",
                "environment_preset": str(tmp_path / "missing.tee"),
            },
        )
    assert set(table.sessions) == before


@pytest.mark.skipif(sys.platform != "win32", reason="Windows case-insensitive paths")
def test_case_alias_excludes_existing_writer(table: SessionTable, map_path: Path) -> None:
    table.open_background(map_path)
    alias: Path = map_path.with_name(map_path.name.upper())
    assert str(alias) != str(map_path) and alias.exists()
    assert os.path.samefile(alias, map_path)
    assert table.is_open(alias) == "background"
    with pytest.raises(AgentToolError, match="already open"):
        table.open_background(alias)
