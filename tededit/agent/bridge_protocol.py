"""Qt-free local bridge framing and wire results; transport lives in live.py."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import TypedDict, cast

from .registry import AgentToolError
from .results import RenderedImage, ToolResult, json_value

MAX_FRAME_BYTES = 16 * 1024 * 1024
ENDPOINT_FILENAME = "agent-bridge.json"
CLOSED_MAP = "The editor closed this map; open it again"
CHANGED_MAP = "The map changed while this ran; try again"
LIVE_UNAVAILABLE = "Live editing needs TED-Edit open with Tools > Agent bridge turned on"


class Request(TypedDict, total=False):
    token: str
    id: str
    op: str
    tool: str
    arguments: dict[str, object]
    document: str


class Reply(TypedDict, total=False):
    id: str
    ok: bool
    result: WireResult | MapState
    error: str


class Endpoint(TypedDict):
    pipe: str
    token: str
    pid: int


class WireImage(TypedDict):
    png_base64: str
    caption: str
    mime_type: str


class WireResult(TypedDict):
    summary: str
    data: dict[str, object]
    images: list[WireImage]
    warning: str | None


class MapState(TypedDict):
    document: str | None
    path: str | None


def endpoint_directory() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "TED-Edit"


def encode_frame(message: Request | Reply) -> bytes:
    encoded: bytes = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_FRAME_BYTES:
        raise AgentToolError("Agent bridge frame is too large")
    return encoded + b"\n"


class LineDecoder:
    def __init__(self) -> None:
        self._pending: bytearray = bytearray()

    def feed(self, chunk: bytes) -> list[dict[str, object]]:
        self._pending.extend(chunk)
        messages: list[dict[str, object]] = []
        while b"\n" in self._pending:
            line: bytearray
            remaining: bytearray
            line, _, remaining = self._pending.partition(b"\n")
            self._pending = bytearray(remaining)
            if len(line) > MAX_FRAME_BYTES:
                raise AgentToolError("Agent bridge frame is too large")
            try:
                message: object = json.loads(line)
            except (ValueError, UnicodeError) as error:
                raise AgentToolError("Invalid agent bridge JSON") from error
            if not isinstance(message, dict):
                raise AgentToolError("Agent bridge frames must be JSON objects")
            messages.append(message)
        if len(self._pending) > MAX_FRAME_BYTES:
            raise AgentToolError("Agent bridge frame is too large")
        return messages


def result_to_wire(result: ToolResult) -> WireResult:
    return {
        "summary": result.summary, "data": cast(dict[str, object], json_value(result.data)),
        "images": [{"png_base64": base64.b64encode(image.png).decode("ascii"),
                    "caption": image.caption, "mime_type": image.mime_type} for image in result.images],
        "warning": result.warning,
    }


def result_from_wire(result: WireResult) -> ToolResult:
    return ToolResult(result["summary"], result["data"], tuple(
        RenderedImage(base64.b64decode(image["png_base64"], validate=True), image["caption"], image.get("mime_type", "image/png"))
        for image in result.get("images", [])
    ), result.get("warning"))
