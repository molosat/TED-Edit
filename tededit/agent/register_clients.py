"""Plan and apply one MCP registration in an injected Windows profile; no discovery writes."""

from dataclasses import dataclass
import json
import os
import re
import sys
import sysconfig
from pathlib import Path
from typing import BinaryIO, Literal, cast

Client = Literal["claude_desktop", "claude_code"]
SERVER_NAME = "tededit"
JSON_INDENT_SPACES = 2


def installed_server_executable() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).with_name("tededit-mcp.exe")
    return Path(sysconfig.get_path("scripts")) / "tededit-mcp.exe"


@dataclass(frozen=True)
class RegistrationPlan:
    config_file: Path
    entry: dict[str, object]
    original: bytes | None
    updated: bytes

    def describe(self) -> str:
        return f"File: {self.config_file}\nAdd mcpServers entry:\n" + json.dumps(
            {SERVER_NAME: self.entry}, ensure_ascii=False, indent=JSON_INDENT_SPACES)


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    members: dict[str, object] = {}
    for key, value in pairs:
        if key in members:
            raise ValueError(f"Duplicate JSON key {key!r}; registration refused")
        members[key] = value
    return members


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def _member_spans(text: str, start: int) -> dict[str, tuple[int, int]]:
    # Decode token boundaries rather than reserialize existing client preferences.
    decoder: json.JSONDecoder = json.JSONDecoder()
    spans: dict[str, tuple[int, int]] = {}
    offset: int = start + 1
    while True:
        while text[offset].isspace() or text[offset] == ',':
            offset += 1
        if text[offset] == '}':
            return spans
        key: str
        key, offset = decoder.raw_decode(text, offset)
        while text[offset].isspace() or text[offset] == ':':
            offset += 1
        value_start: int = offset
        _, offset = decoder.raw_decode(text, offset)
        spans[key] = (value_start, offset)


def _append_member(text: str, start: int, key: str, value: object) -> str:
    spans: dict[str, tuple[int, int]] = _member_spans(text, start)
    end: int = json.JSONDecoder().raw_decode(text, start)[1] - 1
    last: int = list(spans.values())[-1][1] if spans else start + 1
    whitespace: str = text[last:end]
    newline = "\r\n" if "\r\n" in text else "\n"
    indentation: re.Match[str] | None = re.search(r'\n([ \t]+)"', text)
    indent: str = indentation.group(1) if indentation else " " * JSON_INDENT_SPACES
    closing_indent: str = whitespace.rsplit("\n", 1)[-1] if "\n" in whitespace else ""
    prefix: str = newline + closing_indent + indent if "\n" in text else " "
    member: str = json.dumps(key) + ": " + json.dumps(value, ensure_ascii=False)
    return text[:last] + ("," if spans else "") + prefix + member + text[last:]


def production_roaming_root() -> Path:
    roaming: str | None = os.environ.get("APPDATA")
    if not roaming:
        raise ValueError("Windows did not report a roaming application data folder (APPDATA)")
    return Path(roaming)


def planned_registration(client: Client, exe: Path, config_root: Path, *,
                         roaming_root: Path | None = None) -> RegistrationPlan:
    # Windows Desktop: %APPDATA%/Claude/claude_desktop_config.json.
    # https://modelcontextprotocol.io/docs/develop/connect-local-servers (2026-11-08)
    # Code user scope: ~/.claude.json, not the project-scoped .mcp.json.
    # https://code.automation-state.com/docs/en/mcp#mcp-installation-scopes (2026-11-08)
    # An injected profile stays isolated; production callers supply the OS roaming folder.
    if client not in ("claude_desktop", "claude_code"):
        raise ValueError(f"Unknown MCP client {client!r}")
    roaming: Path = roaming_root if roaming_root is not None else config_root / "AppData/Roaming"
    config_file: Path = (roaming / "Claude/claude_desktop_config.json"
                         if client == "claude_desktop" else config_root / ".claude.json")
    entry: dict[str, object] = {"command": str(exe.resolve()), "args": []}
    if client == "claude_code":
        entry["type"] = "stdio"
    original: bytes | None = config_file.read_bytes() if config_file.exists() else None
    text: str = original.decode("utf-8-sig") if original is not None else "{\n}\n"
    contents: object = json.loads(text, object_pairs_hook=_unique_members,
                                  parse_constant=_reject_constant)
    if not isinstance(contents, dict) or not isinstance(contents.get("mcpServers", {}), dict):
        raise ValueError("Client config and mcpServers must be JSON objects")
    servers: dict[str, object] = cast(dict[str, object], contents.get("mcpServers", {}))
    if SERVER_NAME in servers and servers[SERVER_NAME] != entry:
        raise ValueError("An existing tededit entry differs; remove or rename it before registering")
    if SERVER_NAME not in servers:
        root_start: int = len(text) - len(text.lstrip())
        if "mcpServers" in contents:
            server_start: int = _member_spans(text, root_start)["mcpServers"][0]
            text = _append_member(text, server_start, SERVER_NAME, entry)
        else:
            text = _append_member(text, root_start, "mcpServers", {SERVER_NAME: entry})
    updated: bytes = text.encode("utf-8")
    if original is not None and original.startswith(b"\xef\xbb\xbf"):
        updated = b"\xef\xbb\xbf" + updated
    return RegistrationPlan(config_file, entry, original, updated)


def apply_registration(plan: RegistrationPlan) -> None:
    current: bytes | None = plan.config_file.read_bytes() if plan.config_file.exists() else None
    if current != plan.original:
        raise ValueError("The client config changed; preview a new registration plan")
    if current == plan.updated:
        return
    plan.config_file.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents silently replacing another writer's temporary file.
    temporary: Path = plan.config_file.with_name(plan.config_file.name + ".tededit-tmp")
    owns_temporary = False
    stream: BinaryIO
    try:
        with temporary.open("xb") as stream:
            owns_temporary = True
            stream.write(plan.updated)
        temporary.replace(plan.config_file)
    finally:
        if owns_temporary:
            temporary.unlink(missing_ok=True)
