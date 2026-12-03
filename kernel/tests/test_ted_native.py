"""Checks native TED trees against the Python reader using fixtures and game archives."""

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from types import ModuleType

import pytest

from eaw_formats import _native
from eaw_formats import ted_format as tf
import ted_fixtures as fx
from test_ted_corpus import _archives_in, _ted_entries


_WIDE_COUNT = 65_537  # Existing structural reader boundary case.
_OBJECT_ID = 7
_TYPE_CRC = 0xC0FFEE
_POSITION = (20.0, 40.0, 0.0)
_ROTATION = (0.0, 0.0, 0.0)
_RAW_ID = 0xFFFF_FFFF
_WRAPPER_ID = 0x01
_PROPERTIES_ID = 0x00
_MINI_ID = 0x08
_BODY_BYTES_OVERRUN = 1
_CONTAINER_BIT = 0x8000_0000

_CHUNK_OVERRUN = fx.chunk_with_word(_RAW_ID, _BODY_BYTES_OVERRUN, b"")
_MINI_OVERRUN = bytes((_MINI_ID, _BODY_BYTES_OVERRUN))
_OBJECT_RECORD = fx.object_record(_OBJECT_ID, _TYPE_CRC, _POSITION, _ROTATION)
_MODERN_RECORD = fx.modern_object_record(_OBJECT_ID, _TYPE_CRC, _POSITION, _ROTATION)
_TEAM_ENTRY = fx.team_entry(_OBJECT_ID)

_MAP_FIXTURES = {
    "wrapped": fx.wrapped_map(),
    "wildcard-layer": fx.foreign_wrapped_map(),
    "direct-root": fx.direct_root_map(),
    "environment": fx.wrapped_env_map(),
    "wind": fx.wind_env_map(),
    "objects": fx.object_map(_OBJECT_RECORD, team_entries=(_TEAM_ENTRY,)),
    "object-custom-454": fx.object_map(fx.object_record_with_454(_OBJECT_ID, _MINI_OVERRUN)),
    "object-pointer": fx.object_map(fx.object_record_with_pointer(_OBJECT_ID)),
    "land": fx.land_map(_MODERN_RECORD, team_entries=(_TEAM_ENTRY,)),
    "passability": fx.passability_map(),
    "space": fx.space_map(_OBJECT_RECORD, team_entries=(_TEAM_ENTRY,)),
    "opaque-space-root": fx.space_map(root_c3=fx.raw_root_c3()),
    "diff-plain": fx.fixture_plain(),
    "diff-mini-payload": fx.fixture_with_mini_payload(b"WATER\x00"),
    "diff-raw-children": fx.fixture_with_children([("c", _RAW_ID, b"\x00")]),
    "diff-repeated-minis": fx.fixture_with_minis(_MINI_ID, [b"", b"A", b"A"]),
    "diff-decoded": fx.fixture_with_authorized_child_decoded(),
    "diff-degraded": fx.fixture_same_child_made_raw(),
    "wide-siblings": fx.fixture_wide_siblings(_WIDE_COUNT),
    "wide-siblings-mutated": fx.fixture_wide_siblings(_WIDE_COUNT, mutate_last=True),
    "wide-same-id-siblings": fx.fixture_wide_same_id_siblings(_WIDE_COUNT),
    "wide-same-id-insert": fx.fixture_wide_same_id_siblings(_WIDE_COUNT, insert_mid=True),
    "movement": fx.movement_map(40, 30),
    "land-canvas": fx.canvas_land_template(94, 125),
    "land-canvas-raw-camera": fx.canvas_land_template(94, 125, camera="raw28"),
    "space-canvas": fx.canvas_space_template(),
}

_NODE_SLOTS = {
    cls: tuple(field.name for field in fields(cls))
    for cls in (
        tf.ChunkNode, tf.ChunkBody, tf.MiniNode, tf.MiniBody, tf.RawBody,
        tf._SealedChunkNode, tf._SealedChunkBody, tf._SealedMiniNode,
        tf._SealedMiniBody, tf._SealedRawBody,
    )
}


@pytest.fixture
def native_module() -> ModuleType:
    extension: ModuleType | None = _native.native
    if extension is None:
        pytest.skip("TED native reader is unavailable; run build.cmd and check with TED_NATIVE=1")
    return extension


def _assert_slots(actual: object, expected: object) -> None:
    assert type(actual) is type(expected)
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple))
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_slots(actual_item, expected_item)
        return
    names: tuple[str, ...] | None = _NODE_SLOTS.get(type(expected))
    if names is None:
        assert actual == expected
        return
    assert actual.__weakref__ is expected.__weakref__ is None
    for name in names:
        _assert_slots(getattr(actual, name), getattr(expected, name))


def _assert_parse_parity(data: bytes, sealed: bool, monkeypatch: pytest.MonkeyPatch) -> tf.TedFile:
    actual: tf.TedFile = tf.parse(data, sealed=sealed)
    with monkeypatch.context() as disabled:
        disabled.setattr(_native, "native", None)
        expected: tf.TedFile = tf.parse(data, sealed=sealed)

    assert type(actual) is type(expected)
    for name in ("roots", "tail", "degradations", "_source", "deferred_verification"):
        _assert_slots(getattr(actual, name), getattr(expected, name))
    assert tf.is_sealed(actual) is tf.is_sealed(expected) is sealed
    if sealed:
        assert actual._seal_generation > 0
        assert actual._seal_generation != expected._seal_generation
    else:
        assert actual._seal_generation == expected._seal_generation == 0
    assert actual.__dict__ == expected.__dict__ == {}
    assert actual.to_bytes(use_cache=False) == expected.to_bytes(use_cache=False) == data
    assert actual.to_bytes(use_cache=True) is expected.to_bytes(use_cache=True) is data
    return actual


@pytest.mark.parametrize("name", _MAP_FIXTURES)
@pytest.mark.parametrize("sealed", [False, True], ids=["writable", "sealed"])
def test_native_fixture_parity(
    name: str, sealed: bool, native_module: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_parse_parity(_MAP_FIXTURES[name], sealed, monkeypatch)


@pytest.mark.parametrize(
    "build_evidence", [fx.paint_evidence_docs, fx.passability_evidence_docs, fx.passability_movement_docs]
)
def test_native_evidence_fixture_parity(
    native_module: ModuleType,
    build_evidence: Callable[[Path], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_evidence(tmp_path)
    maps: list[Path] = sorted((tmp_path / "maps").glob("*.ted"))
    assert maps
    for path in maps:
        data: bytes = path.read_bytes()
        _assert_parse_parity(data, False, monkeypatch)
        _assert_parse_parity(data, True, monkeypatch)


@pytest.mark.parametrize("data_fixture", ["eaw_data", "foc_data"])
def test_native_shipped_maps(
    data_fixture: str,
    request: pytest.FixtureRequest,
    native_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir: Path = request.getfixturevalue(data_fixture)
    for archive_path in _archives_in(data_dir):
        archive, entries = _ted_entries(archive_path)
        assert entries
        for entry in entries:
            data: bytes = archive.read(entry)
            try:
                _assert_parse_parity(data, False, monkeypatch)
                _assert_parse_parity(data, True, monkeypatch)
            except AssertionError as error:
                error.add_note(f"{archive_path.name}: {entry.name}")
                raise


@pytest.mark.parametrize("folder_env", ["EAW_MOD_MAPS", "TED_AUTOCONNECT_CAPTURES"])
def test_native_loose_map_corpus(
    folder_env: str, native_module: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder: str | None = os.environ.get(folder_env)
    if not folder:
        pytest.skip(f"set {folder_env} to a directory of loose TED maps")
    maps: list[Path] = sorted(path for path in Path(folder).rglob("*")
                              if path.suffix.lower() == ".ted" and path.is_file())
    assert maps, f"no .ted files under {folder}"
    for path in maps:
        data: bytes = path.read_bytes()
        try:
            _assert_parse_parity(data, False, monkeypatch)
            _assert_parse_parity(data, True, monkeypatch)
        except AssertionError as error:
            error.add_note(str(path))
            raise


@pytest.mark.parametrize("sealed", [False, True], ids=["writable", "sealed"])
@pytest.mark.parametrize(
    ("data", "tail", "degraded", "size_word"),
    [
        pytest.param(b"", b"", False, None, id="empty"),
        pytest.param(b"short", b"short", False, None, id="only-tail"),
        pytest.param(fx.chunk(_RAW_ID, b"") + b"tail", b"tail", False, 0, id="root-and-tail"),
        pytest.param(
            fx.chunk(_WRAPPER_ID, fx.chunk(_RAW_ID, b"") + _CHUNK_OVERRUN),
            b"", True, None, id="child-overrun",
        ),
        pytest.param(
            fx.properties_chunk(fx.mini(_MINI_ID, b"ok"), _MINI_OVERRUN),
            b"", True, None, id="mini-overrun",
        ),
        pytest.param(
            fx.chunk_with_word(_PROPERTIES_ID, _CONTAINER_BIT, b""),
            b"", False, _CONTAINER_BIT, id="bit-31-mini-body",
        ),
        pytest.param(
            fx.chunk_with_word(_RAW_ID, _CONTAINER_BIT, b""),
            b"", False, _CONTAINER_BIT, id="bit-31-raw-body",
        ),
    ],
)
def test_native_malformed_inputs(
    data: bytes,
    tail: bytes,
    degraded: bool,
    size_word: int | None,
    sealed: bool,
    native_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actual: tf.TedFile = _assert_parse_parity(data, sealed, monkeypatch)
    assert actual.tail == tail
    if degraded:
        assert isinstance(actual.roots[0].body, tf.RawBody)
        assert actual.degradations == [tf.Degradation((("c", actual.roots[0].type_id),), 0)]
    else:
        assert not actual.degradations
    if size_word is not None:
        assert actual.roots[0].raw_size_word == size_word


@pytest.mark.parametrize("sealed", [False, True], ids=["writable", "sealed"])
def test_native_root_overrun_offset(
    sealed: bool, native_module: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix: bytes = fx.wrapped_map()
    data: bytes = prefix + _CHUNK_OVERRUN
    with pytest.raises(tf.TedParseError) as actual:
        tf.parse(data, sealed=sealed)
    with monkeypatch.context() as disabled:
        disabled.setattr(_native, "native", None)
        with pytest.raises(tf.TedParseError) as expected:
            tf.parse(data, sealed=sealed)
    assert actual.value.offset == expected.value.offset == len(prefix)
    assert actual.value.path == expected.value.path == ()
    assert str(actual.value) == str(expected.value)


def test_native_exact_beats_wildcard(native_module: ModuleType) -> None:
    chunk_path: tf.Path = (("c", _WRAPPER_ID),)
    grammar = tf.Grammar([
        (chunk_path, "chunks"),
        (chunk_path + (("c", tf.ANY),), "minis"),
        (chunk_path + (("c", _RAW_ID),), "raw"),
    ])
    mini_bytes: bytes = fx.mini(_MINI_ID, b"")
    data: bytes = fx.chunk(
        _WRAPPER_ID, fx.chunk(_RAW_ID, mini_bytes) + fx.chunk(_PROPERTIES_ID, mini_bytes)
    )
    for sealed in (False, True):
        grammar.sealed = sealed
        roots, tail_offset = native_module.parse_roots(data, _native.make_context(grammar))
        _assert_slots((roots, tail_offset), tf._parse_python_roots(data, grammar))
        assert isinstance(roots[0].body.children[0].body, tf.RawBody)
        assert isinstance(roots[0].body.children[1].body, tf.MiniBody)


def test_native_rejects_a_non_member_descriptor(native_module: ModuleType) -> None:
    class ChangedRawBody(tf.RawBody):
        __slots__ = ()
        payload = property(lambda self: b"")

    context: _native._ParseContext = _native.make_context(tf.V1_GRAMMAR)
    with pytest.raises(ValueError, match="payload is not a member descriptor"):
        native_module.parse_roots(b"", context._replace(raw_body=ChangedRawBody))


def test_missing_native_build_is_optional_unless_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_native, "__file__", str(tmp_path / "_native.py"))
    (tmp_path / "_ted_native.pyd").touch()
    monkeypatch.delenv("TED_NATIVE", raising=False)
    assert _native._load() is None

    monkeypatch.setenv("TED_NATIVE", "1")
    with pytest.raises(ImportError, match=r"Missing _ted_native.*build\.cmd"):
        _native._load()


def test_self_check_rejects_a_mismatched_extension(
    native_module: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wrong_tree(data: bytes, context: _native._ParseContext) -> tuple[list[tf.ChunkNode], int]:
        return [], len(data)

    monkeypatch.setattr(native_module, "parse_roots", wrong_tree)
    monkeypatch.delenv("TED_NATIVE", raising=False)
    assert _native._load() is None

    monkeypatch.setenv("TED_NATIVE", "1")
    with pytest.raises(ImportError, match="self-check differs from Python"):
        _native._load()


def test_required_mode_preserves_the_self_check_error(
    native_module: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_layout(data: bytes, context: _native._ParseContext) -> tuple[list[tf.ChunkNode], int]:
        raise ValueError("invalid member descriptor")

    monkeypatch.setattr(native_module, "parse_roots", reject_layout)
    monkeypatch.setenv("TED_NATIVE", "1")
    with pytest.raises(ImportError, match="self-check failed: invalid member descriptor"):
        _native._load()


def test_ted_native_zero_uses_python() -> None:
    # A fresh interpreter checks the environment before loading any extension.
    script: str = """
import sys
from kernel.eaw_formats import _native, ted_format as tf

assert _native.native is None
assert "kernel.eaw_formats._ted_native" not in sys.modules
calls: list[tf.Grammar] = []
python_walk = tf._parse_python_roots

def record_python_walk(data: bytes, grammar: tf.Grammar) -> tuple[list[tf.ChunkNode], int]:
    calls.append(grammar)
    return python_walk(data, grammar)

tf._parse_python_roots = record_python_walk
source = bytes.fromhex("00000000 03000000 080141")
for sealed in (False, True):
    assert tf.parse(source, sealed=sealed).to_bytes(use_cache=False) == source
assert calls == [tf.V1_GRAMMAR, tf._SEALED_V1_GRAMMAR]
"""
    subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "TED_NATIVE": "0"},
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
