"""Loads and checks the optional TED extension. The kernel owns the fallback walk."""

import logging
import os
import sys
from dataclasses import fields, is_dataclass
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

from . import ted_format as tf

_LOGGER = logging.getLogger(__name__)
_NATIVE_ENV = "TED_NATIVE"
_NATIVE_DISABLED = "0"
_NATIVE_REQUIRED = "1"
_BUILD_COMMAND = "kernel/native/ted_native/build.cmd"
_SELF_CHECK_MAP = (
    b"\x00\x00\x00\x00\x03\x00\x00\x00\x08\x01A"  # properties with one mini
    b"\x01\x00\x00\x00\x09\x00\x00\x00"            # wrapper
    b"\x01\x01\x00\x00\x01\x00\x00\x00!"           # terrain fails to tile
    b"\xfa"
)


class _ParseContext(NamedTuple):
    chunk_node: type[tf.ChunkNode]
    chunk_body: type[tf.ChunkBody]
    mini_node: type[tf.MiniNode]
    mini_body: type[tf.MiniBody]
    raw_body: type[tf.RawBody]
    src_span: type[tf.SrcSpan]
    rel_span: type[tf.RelSpan]
    sealed_tuple: type[tuple[object, ...]] | None
    relative_to: str
    grammar: list[tuple[tuple[int, ...], tf.BodyKind]]


def make_context(grammar: tf.Grammar) -> _ParseContext:
    entries: list[tuple[tuple[int, ...], tf.BodyKind]] = [
        (tuple(ident for _, ident in path), kind)
        for path, kind in grammar._table.items()
    ]
    sealed: bool = grammar.sealed
    return _ParseContext(
        chunk_node=tf._SealedChunkNode if sealed else tf.ChunkNode,
        chunk_body=tf._SealedChunkBody if sealed else tf.ChunkBody,
        mini_node=tf._SealedMiniNode if sealed else tf.MiniNode,
        mini_body=tf._SealedMiniBody if sealed else tf.MiniBody,
        raw_body=tf._SealedRawBody if sealed else tf.RawBody,
        src_span=tf.SrcSpan,
        rel_span=tf.RelSpan,
        sealed_tuple=tf._Sealed if sealed else None,
        relative_to=tf._RELATIVE_TO,
        grammar=entries,
    )


def _same_tree(candidate: object, reference: object) -> bool:
    if type(candidate) is not type(reference):
        return False
    if isinstance(candidate, (tuple, list)):
        assert isinstance(reference, (tuple, list))
        return len(candidate) == len(reference) and all(
            _same_tree(left, right) for left, right in zip(candidate, reference)
        )
    if is_dataclass(reference):
        # Sealed subclasses inherit the dataclass slots from their bases.
        return all(
            _same_tree(getattr(candidate, field.name), getattr(reference, field.name))
            for field in fields(reference)
        )
    return candidate == reference


def _supports_runtime() -> bool:
    return sys.implementation.name == "cpython"


def _load_checked() -> ModuleType:
    if not _supports_runtime():
        raise ImportError("TED native reader requires CPython")
    # Import machinery also accepts an untagged binary, which may use a different C API.
    extension_name: str = f"_ted_native{EXTENSION_SUFFIXES[0]}"
    if not Path(__file__).with_name(extension_name).is_file():
        raise ImportError(f"Missing {extension_name}. Run {_BUILD_COMMAND} with {sys.executable}.")
    try:
        extension: ModuleType = import_module("._ted_native", __package__)
    except Exception as error:
        raise ImportError(f"Could not load {extension_name}. Run {_BUILD_COMMAND}: {error}") from error
    for grammar in (tf.V1_GRAMMAR, tf._SEALED_V1_GRAMMAR):
        try:
            reference: tuple[list[tf.ChunkNode], int] = tf._parse_python_roots(
                _SELF_CHECK_MAP, grammar
            )
            candidate: tuple[list[tf.ChunkNode] | None, int] = extension.parse_roots(
                _SELF_CHECK_MAP, make_context(grammar)
            )
            is_match: bool = _same_tree(candidate, reference)
        except Exception as error:
            raise ImportError(f"TED native reader self-check failed: {error}") from error
        if not is_match:
            raise ImportError("TED native reader self-check differs from Python")
    return extension


def _load() -> ModuleType | None:
    mode: str | None = os.environ.get(_NATIVE_ENV)
    if mode == _NATIVE_DISABLED:
        return None
    try:
        return _load_checked()
    except ImportError as error:
        if mode == _NATIVE_REQUIRED:
            raise
        # A source-only kernel has no build: the Python reader is expected. A build
        # that is present but fails to load or check is broken, so say so.
        if Path(__file__).with_name(f"_ted_native{EXTENSION_SUFFIXES[0]}").is_file():
            _LOGGER.error("TED native accelerator disabled: %s", error)
        return None


native: ModuleType | None = _load()
