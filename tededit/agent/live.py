"""Blocking, Qt-free live sessions over the editor's authenticated local pipe."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Literal, cast
from uuid import uuid4

from .bridge_protocol import (
    CLOSED_MAP, ENDPOINT_FILENAME, LIVE_UNAVAILABLE, Endpoint, LineDecoder, MapState,
    Request, WireResult, encode_frame, endpoint_directory, result_from_wire,
)
from .registry import AgentToolError
from .results import ToolResult

READ_CHUNK_BYTES = 65536


class LiveSession:
    mode: Literal["live"] = "live"

    def __init__(self, directory: Path | None = None, *, path: Path | None = None,
                 create: str | None = None, arguments: dict[str, object] | None = None) -> None:
        self.session_id: str = uuid4().hex
        self._document: str | None = None
        self._path: Path | None = None
        self._stream: BinaryIO | None = None
        self._socket: socket.socket | None = None
        self._decoder: LineDecoder = LineDecoder()
        self._token = ""
        self._call_lock: Lock = Lock()
        endpoint_path: Path = (directory if directory is not None else endpoint_directory()) / ENDPOINT_FILENAME
        try:
            endpoint: Endpoint = json.loads(endpoint_path.read_text(encoding="utf-8"))
            self._token = endpoint["token"]
            if os.name == "nt":
                self._stream = open("\\\\.\\pipe\\" + endpoint["pipe"], "r+b", buffering=0)
            else:
                self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self._socket.connect(endpoint["pipe"])
                self._stream = self._socket.makefile("rwb", buffering=0)
            hello: MapState = cast(MapState, self._request({"op": "hello"}))
            if create is not None:
                hello = cast(MapState, self._request({"op": create, "arguments": arguments or {}}))
            elif path is not None:
                hello = cast(MapState, self._request({
                    "op": "open", "arguments": {"path": str(path.expanduser().resolve())},
                }))
            self._document = hello["document"]
            self._path = Path(hello["path"]) if hello["path"] else None
            if self._document is None:
                raise AgentToolError("Open a map in TED-Edit first")
        except (OSError, ValueError, KeyError) as error:
            self.close()
            raise AgentToolError(LIVE_UNAVAILABLE) from error
        except AgentToolError:
            self.close()
            raise

    @property
    def path(self) -> Path | None:
        return self._path

    def refresh_path(self) -> None:
        with self._call_lock:
            state: MapState = cast(MapState, self._request({"op": "hello"}))
            if state["document"] != self._document:
                raise AgentToolError(CLOSED_MAP)
            self._path = Path(state["path"]) if state["path"] else None

    def _request(self, request: Request) -> WireResult | MapState:
        if self._stream is None:
            raise AgentToolError(CLOSED_MAP)
        request = {"arguments": {}, **request, "id": uuid4().hex, "token": self._token}
        try:
            remaining: bytes = encode_frame(request)
            while remaining:
                written: int = self._stream.write(remaining)
                if not written:
                    raise AgentToolError(CLOSED_MAP)
                remaining = remaining[written:]
            while True:
                chunk: bytes = self._stream.read(READ_CHUNK_BYTES)
                if not chunk:
                    raise AgentToolError(CLOSED_MAP)
                replies: list[dict[str, object]] = self._decoder.feed(chunk)
                if replies:
                    reply: dict[str, object] = replies[0]
                    if reply.get("id") != request["id"]:
                        raise AgentToolError("Unexpected agent bridge reply")
                    if not reply.get("ok"):
                        findings: ToolResult | None = (result_from_wire(cast(WireResult, reply["result"]))
                                                       if "result" in reply else None)
                        raise AgentToolError(str(reply.get("error")), result=findings)
                    return cast(WireResult | MapState, reply["result"])
        except OSError as error:
            raise AgentToolError(CLOSED_MAP) from error

    def call(self, name: str, arguments: dict[str, object]) -> ToolResult:
        # Concurrent MCP callers must not consume each other's pipe replies.
        with self._call_lock:
            if name == "close_map":
                self._request({"op": "close", "arguments": arguments})
                self.close()
                return ToolResult("Closed live session", {})
            wire: WireResult = cast(WireResult, self._request({
                "tool": "save_reviewed_map" if name in ("save_map", "save_map_as") else name,
                "arguments": arguments, "document": self._document,
            }))
            if name in ("save_map", "save_map_as"):
                saved_path: object = wire["data"]["path"]
                self._path = Path(str(saved_path)) if saved_path else None
            return result_from_wire(wire)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._socket is not None:
            self._socket.close()
            self._socket = None
