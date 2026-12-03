"""Checks native TED bytes and fallback errors against the Python writer."""

from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

from eaw_formats import _native
from eaw_formats import ted_format as tf
import ted_fixtures as fx
from test_ted_native import _MAP_FIXTURES


_RAW_ID = 0xFFFF_FFFF
_MINI_ID = 0x08
_MINI_MAX_BYTES = 0xFF
_SHARED_PAYLOAD_BYTES = 1 << 20
_OVERLONG_MINI = b"x" * (_MINI_MAX_BYTES + 1)
_SINGLE_CHUNK_PATH = (("c", 0x01), ("c", _RAW_ID))
_EDIT_SUFFIX = b"more bytes"
_EDITED_MINI_PREFIX = b"changed"
_ENCODE_FIXTURES: dict[str, bytes] = {
    **_MAP_FIXTURES,
    "empty": b"",
    "tail-only": b"tail",
    "with-tail": fx.fixture_plain() + b"tail",
}


@pytest.fixture
def encoder() -> ModuleType:
    native: ModuleType | None = _native.native
    if native is None:
        pytest.skip("the optional _ted_native extension is unavailable or disabled")
    assert hasattr(native, "encode_roots"), "rebuild _ted_native with kernel/native/ted_native/build.cmd"
    return native


def _new_chunk(body: tf.Body) -> tf.ChunkNode:
    return tf.ChunkNode(_RAW_ID, 0, body, tf.SrcSpan(0, 0))


def _new_mini(payload: bytes) -> tf.MiniNode:
    return tf.MiniNode(_MINI_ID, payload, tf.RelSpan(0, 0, tf._RELATIVE_TO))


def _walk(roots: list[tf.ChunkNode]) -> Iterator[tf.ChunkNode]:
    # Visit children first so a removal can target the innermost container.
    for node in roots:
        if isinstance(node.body, tf.ChunkBody):
            yield from _walk(node.body.children)
        yield node


def _find_or_append_body(
    ted: tf.TedFile, body_type: type[tf.Body], build: Callable[[], tf.Body],
) -> tf.ChunkNode:
    for node in _walk(ted.roots):
        if isinstance(node.body, body_type):
            return node
    node: tf.ChunkNode = _new_chunk(build())
    ted.roots.append(node)
    return node


def _edit_tree(ted: tf.TedFile) -> None:
    container: tf.Body = _find_or_append_body(ted, tf.ChunkBody, lambda: tf.ChunkBody([])).body
    assert isinstance(container, tf.ChunkBody)
    if not container.children:
        container.children.append(_new_chunk(tf.RawBody(b"remove me")))
    container.children.append(_new_chunk(tf.RawBody(b"new child")))
    del container.children[0]

    raw_chunk: tf.ChunkNode = _find_or_append_body(ted, tf.RawBody, lambda: tf.RawBody(b""))
    assert isinstance(raw_chunk.body, tf.RawBody)
    raw_chunk.body.payload += _EDIT_SUFFIX
    raw_chunk.raw_size_word |= tf._BIT31

    mini_body: tf.Body = _find_or_append_body(ted, tf.MiniBody, lambda: tf.MiniBody([])).body
    assert isinstance(mini_body, tf.MiniBody)
    if not mini_body.minis:
        mini_body.minis.append(_new_mini(b""))
    prefix_room: int = _MINI_MAX_BYTES - len(_EDITED_MINI_PREFIX)
    mini_body.minis[0].payload = _EDITED_MINI_PREFIX + mini_body.minis[0].payload[:prefix_room]


def _reject_python_encode(node: tf.ChunkNode, path: tf.Path) -> bytes:
    pytest.fail(f"native encoder fell back for chunk {node.type_id:#x} at {path!r}")


def _assert_encoding_matches(ted: tf.TedFile, monkeypatch: pytest.MonkeyPatch) -> bytes:
    first: tf.ChunkNode | None = ted.roots[0] if ted.roots else None
    with monkeypatch.context() as disabled:
        disabled.setattr(_native, "native", None)
        expected: bytes = ted.to_bytes(use_cache=False)
        expected_chunk: bytes = tf.encode_chunk(first, _SINGLE_CHUNK_PATH) if first else b""

    with monkeypatch.context() as require_native:
        require_native.setattr(tf, "_encode_chunk", _reject_python_encode)
        assert ted.to_bytes(use_cache=False) == expected
        if first is not None:
            assert tf.encode_chunk(first, _SINGLE_CHUNK_PATH) == expected_chunk
    return expected


def _assert_fixture_encodings(source: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    sealed: tf.TedFile = tf.parse(source, sealed=True)
    writable: tf.TedFile = tf.parse(source, sealed=False)
    assert _assert_encoding_matches(sealed, monkeypatch) == source
    assert _assert_encoding_matches(writable, monkeypatch) == source
    _edit_tree(writable)
    assert _assert_encoding_matches(writable, monkeypatch) != source
    with monkeypatch.context() as cached:
        cached.setattr(tf, "_try_encode_roots", lambda roots, tail: pytest.fail("cache missed"))
        assert writable.to_bytes(use_cache=True) is source


@pytest.mark.parametrize("name", _ENCODE_FIXTURES)
def test_native_fixture_encoding(name: str, encoder: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_fixture_encodings(_ENCODE_FIXTURES[name], monkeypatch)


@pytest.mark.parametrize(
    "build", [fx.paint_evidence_docs, fx.passability_evidence_docs, fx.passability_movement_docs]
)
def test_native_evidence_encoding(
    encoder: ModuleType,
    build: Callable[[Path], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build(tmp_path)
    maps: list[Path] = sorted((tmp_path / "maps").glob("*.ted"))
    assert maps
    for path in maps:
        _assert_fixture_encodings(path.read_bytes(), monkeypatch)


@pytest.mark.parametrize("sequence_type", [list, tuple, tf._Sealed])
def test_native_mixed_node_types(
    sequence_type: Callable[[list[tf.MiniNode] | list[tf.ChunkNode]], object],
    encoder: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source: bytes = fx.file(fx.properties_chunk(fx.mini(_MINI_ID, b"A" * _MINI_MAX_BYTES)))
    sealed: tf.TedFile = tf.parse(source, sealed=True)
    header: tf.ChunkNode = sealed.roots[0]
    assert isinstance(header.body, tf.MiniBody)
    mini: tf.MiniNode = header.body.minis[0]
    mini_body: tf.MiniBody = tf.MiniBody(cast(list[tf.MiniNode], sequence_type([mini])))
    children: list[tf.ChunkNode] = [_new_chunk(mini_body), header]
    child_body: tf.ChunkBody = tf.ChunkBody(cast(list[tf.ChunkNode], sequence_type(children)))
    _assert_encoding_matches(tf.TedFile([_new_chunk(child_body)], b"", []), monkeypatch)


class _AtChunkLimit(bytes):
    def __len__(self) -> int:
        # Exercise the Python size check without allocating a two-gigabyte bytes object.
        return tf._BIT31


class _OtherMini(tf.MiniNode):
    pass


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(tf.MiniBody([_new_mini(_OVERLONG_MINI)]), id="mini-over-255"),
        pytest.param(
            tf.MiniBody([_new_mini(cast(bytes, bytearray(_OVERLONG_MINI)))]), id="non-bytes",
        ),
        pytest.param(tf.RawBody(_AtChunkLimit()), id="body-at-bit-31"),
        pytest.param(
            SimpleNamespace(minis=[_new_mini(_OVERLONG_MINI)]), id="unknown-body",
        ),
        pytest.param(
            tf.MiniBody([_OtherMini(_MINI_ID, _OVERLONG_MINI, tf.RelSpan(0, 0, tf._RELATIVE_TO))]),
            id="unknown-subclass",
        ),
    ],
)
def test_native_fallback_preserves_write_errors(
    body: tf.Body, encoder: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root: tf.ChunkNode = _new_chunk(body)
    ted: tf.TedFile = tf.TedFile([root], b"", [])
    assert tf._try_encode_roots([root], b"") is None
    with monkeypatch.context() as disabled:
        disabled.setenv("TED_NATIVE", "0")
        disabled.setattr(_native, "native", _native._load())
        with pytest.raises(tf.TedWriteError) as python_file:
            ted.to_bytes(use_cache=False)
        with pytest.raises(tf.TedWriteError) as python_chunk:
            tf.encode_chunk(root, _SINGLE_CHUNK_PATH)

    with pytest.raises(tf.TedWriteError) as native_file:
        ted.to_bytes(use_cache=False)
    with pytest.raises(tf.TedWriteError) as native_chunk:
        tf.encode_chunk(root, _SINGLE_CHUNK_PATH)
    assert str(native_file.value) == str(python_file.value)
    assert str(native_chunk.value) == str(python_chunk.value)


def test_native_declines_exact_bytes_at_chunk_limit(encoder: ModuleType) -> None:
    child: tf.ChunkNode = _new_chunk(tf.RawBody(b"A" * (_SHARED_PAYLOAD_BYTES - tf._CHUNK_HEADER.size)))
    # Each occurrence contributes its full encoded size, but the payload is shared.
    root: tf.ChunkNode = _new_chunk(tf.ChunkBody([child] * (tf._BIT31 // _SHARED_PAYLOAD_BYTES)))
    assert tf._try_encode_roots([root], b"") is None


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(tf.RawBody(cast(bytes, bytearray(b"A"))), id="non-bytes"),
        pytest.param(SimpleNamespace(minis=[_new_mini(b"A")]), id="unknown-body"),
        pytest.param(
            tf.MiniBody([_OtherMini(_MINI_ID, b"A", tf.RelSpan(0, 0, tf._RELATIVE_TO))]),
            id="unknown-subclass",
        ),
    ],
)
def test_native_declines_values_that_python_can_write(
    body: tf.Body, encoder: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root: tf.ChunkNode = _new_chunk(body)
    ted: tf.TedFile = tf.TedFile([root], b"", [])
    assert tf._try_encode_roots([root], b"") is None
    with monkeypatch.context() as disabled:
        disabled.setattr(_native, "native", None)
        expected: bytes = ted.to_bytes(use_cache=False)
    assert ted.to_bytes(use_cache=False) == tf.encode_chunk(root, _SINGLE_CHUNK_PATH) == expected
