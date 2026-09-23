# tools/eaw_formats/xmlsrc.py
"""Line/column-tracking XML parser built on xml.parsers.expat.

stdlib ElementTree/minidom do NOT expose source line numbers (sourceline is an
lxml-only feature). Findings need `path:line`, so we drive expat directly and
build a lightweight node tree carrying (line, col). Attribute-level findings use
the element's start line (expat gives no per-attribute position).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from xml.parsers import expat


@dataclass
class Node:
    tag: str
    attrib: dict[str, str]
    line: int
    col: int
    text: str = ""
    children: list["Node"] = field(default_factory=list)

    def iter(self):
        yield self
        for c in self.children:
            yield from c.iter()


class XmlParseError(Exception):
    def __init__(self, message: str, line: int, col: int):
        super().__init__(f"{message} at line {line}, col {col}")
        self.line = line
        self.col = col


def _has_encoding_decl(data: bytes) -> bool:
    head = data[:200].lower()
    return b"<?xml" in head and b"encoding" in head


def _parse_once(data: bytes) -> Node:
    p = expat.ParserCreate()
    stack: list[Node] = []
    root: list[Node] = []

    def start(name, attrs):
        node = Node(tag=name, attrib=dict(attrs),
                    line=p.CurrentLineNumber, col=p.CurrentColumnNumber)
        if stack:
            stack[-1].children.append(node)
        else:
            root.append(node)
        stack.append(node)

    def end(name):
        node = stack.pop()
        node.text = node.text.strip()

    def chardata(data):
        if stack:
            stack[-1].text += data

    p.StartElementHandler = start
    p.EndElementHandler = end
    p.CharacterDataHandler = chardata
    try:
        p.Parse(data, True)
    except expat.ExpatError as e:
        raise XmlParseError(expat.ErrorString(e.code), e.lineno, e.offset) from e
    if not root:
        raise XmlParseError("no root element", 1, 0)
    return root[0]


def parse_bytes(data: bytes) -> Node:
    try:
        return _parse_once(data)
    except XmlParseError as first:
        # Many shipped EaW XML files are ANSI/cp1252 with no encoding declaration;
        # expat (UTF-8 default) rejects high bytes as "not well-formed". Retry once
        # after transcoding cp1252 -> UTF-8, but only when there's no encoding decl.
        if _has_encoding_decl(data):
            raise
        try:
            transcoded = data.decode("cp1252").encode("utf-8")
        except (UnicodeDecodeError, UnicodeEncodeError):
            raise first
        try:
            return _parse_once(transcoded)
        except XmlParseError:
            raise first


def parse_string(text: str) -> Node:
    return parse_bytes(text.encode("utf-8"))


def parse_bytes_lenient(data: bytes) -> tuple[Node, XmlParseError | None]:
    """Strict parse first; on failure, fall back to the tolerant reader.

    Returns (root, None) for well-formed XML and (root, strict_error) when only the
    tolerant reader could build the tree, so callers can report the malformation
    without dropping the file (shipped game XML includes such files and loads).
    Raises the strict `XmlParseError` when the tolerant reader finds no element either.
    """
    try:
        return parse_bytes(data), None
    except XmlParseError as strict_error:
        from eaw_formats import xml_tolerant  # local import: xml_tolerant imports this module
        try:
            root, _warnings = xml_tolerant.parse_bytes(data)
        except XmlParseError:
            raise strict_error
        return root, strict_error
