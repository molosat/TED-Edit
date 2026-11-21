"""Lossless shared animation frame-event table; independent of map documents.
Unknown lines and unedited SOUND/SURFACE records retain their original bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re
import tempfile

FRAME_UNITS_PER_FRAME = 100
TABLE_VIRTUAL_PATH = "DATA/XML/AnimationSFXMaps.txt"
_RECORD = re.compile(rb"^[ \t]*(SOUND|SURFACE)[ \t]+(\S+)[ \t]+([0-9]+)[ \t]+([^\s]+)(?:[ \t]+([^\s]+))?[ \t]*$", re.IGNORECASE)


@dataclass(frozen=True)
class FrameEvent:
    animation: str
    frame_units: int
    kind: str
    effect: str
    joint: str = ""

    @property
    def frame(self) -> float:
        return self.frame_units / FRAME_UNITS_PER_FRAME

    def encode(self, newline: bytes) -> bytes:
        fields: list[str] = [self.kind, self.animation, str(self.frame_units), self.effect]
        if self.kind not in ("SOUND", "SURFACE") or self.frame_units < 0:
            raise ValueError("Invalid frame event type or frame")
        if self.kind == "SURFACE":
            fields.append(self.joint)
        if any(not field or any(char.isspace() for char in field) for field in fields):
            raise ValueError("Animation, effect and surface joint must be nonempty single names")
        return "\t".join(fields).encode("cp1252") + newline


@dataclass
class EventLine:
    raw: bytes
    original: FrameEvent | None
    event: FrameEvent | None
    removed: bool = False


class AnimationEventTable:
    def __init__(self, raw: bytes = b"") -> None:
        self.source_bytes: bytes = raw
        self.lines: list[EventLine] = []
        self.newline: bytes = b"\r\n" if b"\r\n" in raw or b"\n" not in raw else b"\n"
        for line in raw.splitlines(keepends=True):
            body: bytes = line.rstrip(b"\r\n")
            if not self.lines:
                body = body.removeprefix(b"\xef\xbb\xbf")
            match: re.Match[bytes] | None = _RECORD.fullmatch(body)
            event: FrameEvent | None = None
            if match:
                kind, animation, frame, effect, joint = match.groups()
                valid_joint: bool = bool(joint) if kind.upper() == b"SURFACE" else joint is None
                if valid_joint:
                    try:
                        event = FrameEvent(animation.decode("cp1252"), int(frame), kind.decode("ascii").upper(),
                                           effect.decode("cp1252"), (joint or b"").decode("cp1252"))
                    except UnicodeDecodeError:
                        # An unrecognised encoding stays opaque rather than preventing a lossless load.
                        event = None
            self.lines.append(EventLine(line, event, event))

    def events_for(self, animation: str) -> list[EventLine]:
        return [line for line in self.lines if line.event is not None and not line.removed
                and line.event.animation.casefold() == animation.casefold()]

    def add(self, event: FrameEvent) -> EventLine:
        event.encode(self.newline)
        line: EventLine = EventLine(b"", None, event)
        self.lines.append(line)
        return line

    def to_bytes(self) -> bytes:
        chunks: list[bytes] = []
        for line in self.lines:
            if line.removed:
                continue
            chunk: bytes = line.raw
            if line.event != line.original:
                assert line.event is not None
                chunk = line.event.encode(self.newline)
                if chunks and not chunks[-1].endswith((b"\n", b"\r")):
                    chunks.append(self.newline)
                if line.raw.startswith(b"\xef\xbb\xbf"):
                    chunk = b"\xef\xbb\xbf" + chunk
            chunks.append(chunk)
        return b"".join(chunks)

    def save(self, path: Path, *, source_path: Path | None = None) -> None:
        if source_path is not None and path.resolve() == source_path.resolve():
            if path.read_bytes() != self.source_bytes:
                raise OSError("The frame-event file changed on disk; load it before saving")
        written: bytes = self.to_bytes()
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary_path = Path(stream.name)
                stream.write(written)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        self.__init__(written)
