# tools/eaw_formats/xml_tolerant.py
"""Tolerant reader for Petroglyph-dialect XML, producing the same `xmlsrc.Node` tree.

Shipped EaW/FoC XML is not always well-formed, yet the game loads it: retail FoC's
Config.meg has 3 of 627 XML files and base EaW's Config.meg 10 of 366 that expat
rejects (the three AI template files open with a stray token; SYSTEMFUNCTIONS.XML has
a mismatched tag). `xmlsrc` stays strict so a checker can still report malformed XML;
this reader is the fallback that lets indexing and validation see those files instead
of dropping them. Use `xmlsrc.parse_bytes_lenient`, which tries the strict parser first.

Tolerated: mixed tag case, a stray `&`, a tag left unclosed (closed by the nearest
enclosing end tag or by end of file), a stray end tag (ignored), a stray token before
the root, and UTF-8 / UTF-16 (with or without BOM) / declared / cp1252 encodings.
The tokenizer accepts loose XML syntax found in game data.
"""
from __future__ import annotations

import re

from eaw_formats.xmlsrc import Node, XmlParseError

_DECL = re.compile(rb'<\?xml[^>]*encoding=["\']([^"\']+)["\']', re.I)
_TOKEN = re.compile(
    r"<!--.*?-->|<!\[CDATA\[(.*?)\]\]>|<\?.*?\?>|<!DOCTYPE[^>]*>"
    r"|<(/?)([A-Za-z_][\w.\-:]*)((?:\s+[^\s=/>]+(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+))?)*)\s*(/?)>",
    re.S,
)
_ATTR = re.compile(r"([^\s=/>]+)(?:\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+)))?")
_ENTITY = re.compile(r"&(amp|lt|gt|quot|apos|#[0-9]+|#x[0-9a-fA-F]+);")
_NAMED = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'"}


def _unescape(s: str) -> str:
    """Resolve the five XML entities and numeric references; a stray `&` stays literal."""
    def one(m: re.Match) -> str:
        e = m.group(1)
        if e in _NAMED:
            return _NAMED[e]
        try:
            return chr(int(e[2:], 16) if e[1] in "xX" else int(e[1:]))
        except (ValueError, OverflowError):
            return m.group(0)
    return _ENTITY.sub(one, s)


def decode(data: bytes) -> tuple[str, str]:
    """Return (text, encoding_label): BOM, BOM-less UTF-16, a declared encoding, UTF-8, then cp1252."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", "replace"), "utf-8-sig"
    if data.startswith(b"\xff\xfe"):
        return data[2:].decode("utf-16-le", "replace"), "utf-16-le"
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", "replace"), "utf-16-be"
    if len(data) >= 4 and data[1:2] == b"\x00" and data[3:4] == b"\x00":
        return data.decode("utf-16-le", "replace"), "utf-16-le"
    if len(data) >= 4 and data[0:1] == b"\x00" and data[2:3] == b"\x00":
        return data.decode("utf-16-be", "replace"), "utf-16-be"
    m = _DECL.search(data[:200])
    if m:
        enc = m.group(1).decode("ascii", "ignore")
        try:
            return data.decode(enc), enc
        except (UnicodeDecodeError, LookupError):
            pass
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace"), "cp1252"


def parse_bytes(data: bytes) -> tuple[Node, list[str]]:
    """Parse tolerantly. Returns the root element and one warning per repair made
    (unclosed tag, stray end tag). Raises `XmlParseError` only when there is no element."""
    text, _enc = decode(data)
    text = text.replace("\r\n", "\n").replace("\r", "\n")  # XML end-of-line handling, as expat does
    warnings: list[str] = []
    top: list[Node] = []
    stack: list[Node] = []
    pos = 0
    line = 1
    last_nl = -1
    counted = 0

    def locate(offset: int) -> tuple[int, int]:
        nonlocal line, last_nl, counted
        chunk = text[counted:offset]
        n = chunk.count("\n")
        if n:
            line += n
            last_nl = counted + chunk.rfind("\n")
        counted = offset
        return line, offset - last_nl - 1

    for m in _TOKEN.finditer(text):
        if stack:
            stack[-1].text += _unescape(text[pos:m.start()])
            if m.group(1) is not None:  # CDATA: literal text
                stack[-1].text += m.group(1)
        pos = m.end()
        ln, col = locate(m.start())
        closing, name, attr_s, selfclose = m.group(2), m.group(3), m.group(4) or "", m.group(5)
        if name is None:
            continue  # comment / CDATA / processing instruction / DOCTYPE
        if closing:
            up = name.upper()
            idx = next((i for i in range(len(stack) - 1, -1, -1) if stack[i].tag.upper() == up), None)
            if idx is None:
                warnings.append(f"line {ln}: stray end tag </{name}> ignored")
                continue
            for n in stack[idx + 1:]:
                warnings.append(f"line {n.line}: <{n.tag}> left unclosed, closed by </{name}>")
            for n in stack[idx:]:
                n.text = n.text.strip()
            del stack[idx:]
            continue
        attrib = {
            a.group(1): _unescape(a.group(2) if a.group(2) is not None
                                  else a.group(3) if a.group(3) is not None else a.group(4) or "")
            for a in _ATTR.finditer(attr_s)
        }
        node = Node(tag=name, attrib=attrib, line=ln, col=col)
        (stack[-1].children if stack else top).append(node)
        if not selfclose:
            stack.append(node)

    for n in stack:
        warnings.append(f"line {n.line}: <{n.tag}> left unclosed at end of file")
        n.text = n.text.strip()
    if not top:
        raise XmlParseError("no root element", 1, 0)
    if len(top) > 1:
        warnings.append(f"{len(top) - 1} element(s) after the root element ignored")
    return top[0], warnings
