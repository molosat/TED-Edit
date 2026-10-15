"""Environment operations on the kernel's synthetic fixture grammar."""

import math
import struct
from types import SimpleNamespace

import pytest

from tededit import fields, kernel
from tededit.document import MapDocument, SaveRefused
from test_settings import settings_map, fx


ENV = (("c", 1), ("c", 0x100))
TPROPS = (("c", 1), ("c", 0x101), ("c", 0))


@pytest.fixture
def environment_map(settings_map):
    doc, raw = settings_map
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    marker = tree.find_all(ENV + (("c", 8),))[0]
    marker.body.payload = fx.mini(0x25, struct.pack("<I", 0)) + fx.mini(0x2A, b"\xff" * 4)
    # Distinct names and fog values make current/target selection observable.
    records = tree.find_all(ENV + (("c", 4), ("c", 6)))
    for index, record in enumerate(records):
        for mini in record.body.minis:
            if mini.mini_id == 0x14:
                mini.payload = f"Synthetic {index}".encode() + b"\0"
            elif mini.mini_id == 0x11:
                mini.payload = struct.pack("<f", 100 + index)
            elif mini.mini_id == 0x13:
                mini.payload = struct.pack("<I", index)
    raw = kernel.import_kernel_module("ted_envsets").select_env(tree.to_bytes(use_cache=False), 0)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


def state(doc):
    return (doc._object_snapshot(), doc.history.labels, tuple(doc.history._redo),
            doc.history.stroke, doc.dirty, doc._initial_settings_signature)


def weather_mask(raw):
    tree = kernel.import_kernel_module("ted_format").parse(raw)
    return struct.unpack("<I", tree.find_all((("c", 0), ("m", 4)))[0].payload)[0]


def assert_current_mirrors(doc):
    tree = kernel.import_kernel_module("ted_format").parse(doc.preview_bytes)
    values = {mini.mini_id: mini.payload for mini in
              tree.find_all(ENV + (("c", 4), ("c", 6)))[doc.current_environment()].body.minis}
    props = {mini.mini_id: mini.payload for mini in tree.find_all(TPROPS)[0].body.minis}
    assert props[0x0E] == values[0x2F]
    assert props[0x0F] == values[0x2D]
    speed = struct.unpack("<f", values[0x2E])[0]
    heading = math.radians(struct.unpack("<f", values[0x2B])[0])
    assert struct.unpack("<3f", props[0x10]) == pytest.approx((speed * math.cos(heading), speed * math.sin(heading), 0))
    fog = tree.find_all(ENV + (("c", 2),))[0].body.payload
    assert fog[10:22] == values[0x0F]
    assert fog[24:25] == values[0x10]
    assert fog[27:31] == values[0x11]
    assert fog[33:37] == values[0x12]


@pytest.mark.parametrize("kind", ["add", "remove", "select", "mirror_sun", "load_tee", "merge_tee"])
def test_operation_readback_history_save_and_reopen(environment_map, kind):
    doc, raw = environment_map
    env = kernel.import_kernel_module("ted_envsets")
    incoming = env.export_tee(env.add_env(raw))
    functions = {
        "add": (doc.add_environment, lambda: env.add_env(raw)),
        "remove": (doc.remove_environment, lambda: env.remove_env(raw)),
        "select": (lambda: doc.select_environment(1), lambda: env.select_env(raw, 1)),
        "mirror_sun": (doc.mirror_sun, lambda: env.mirror_sun(raw)),
        "load_tee": (lambda: doc.load_environment_set(incoming), lambda: env.load_tee(raw, incoming)),
        "merge_tee": (lambda: doc.merge_environment_set(incoming), lambda: env.merge_tee(raw, incoming)),
    }
    apply, direct = functions[kind]
    expected = direct()
    assert apply() and doc.preview_bytes == expected and doc.dirty
    assert isinstance(doc.pending_operations[-1], kernel.EnvironmentOperation)
    assert doc.pending_field_ops == doc.pending_operations
    assert len(doc.history.labels) == 1
    assert doc.environment_count() == env.env_count(expected)
    assert doc.current_environment() == env.current_env(expected)
    assert doc.export_environment_set() == kernel.export_tee(expected) == env.export_tee(expected)
    if kind != "mirror_sun":
        assert_current_mirrors(doc)
    if kind == "add":
        assert doc.environment_count() == 3 and doc.current_environment() == 2
        assert fields.read_value(doc, "env.name", {"env": 2}) == "Environment 3"
    elif kind == "remove":
        assert doc.environment_count() == 1 and doc.current_environment() == 0
        assert fields.read_value(doc, "env.name", {"env": 0}) == "Synthetic 1"
    elif kind == "select":
        assert doc.current_environment() == 1
        assert fields.read_value(doc, "env.fog_start", {"env": 1}) == 101
    elif kind == "mirror_sun":
        assert fields.read_value(doc, "env.fill1_z", {"env": 0}) == pytest.approx(math.degrees(.25) + 180, abs=.0001)
        assert fields.read_value(doc, "env.fill1_tilt", {"env": 0}) == pytest.approx(-math.degrees(.25), abs=.0001)
        assert fields.read_value(doc, "env.fill2_z", {"env": 0}) == fields.read_value(SimpleNamespace(preview_bytes=raw), "env.fill2_z", {"env": 0})
    elif kind in ("load_tee", "merge_tee"):
        assert weather_mask(expected) == 3
        assert doc.environment_count() == (3 if kind == "load_tee" else 5)
        if kind == "merge_tee":
            for index in range(2, 5):
                assert fields.read_value(doc, "env.cloud_texture", {"env": index}) == "W_Clouds00"
                assert fields.read_value(doc, "env.wind_heading", {"env": index}) == 0
                assert fields.read_value(doc, "env.wind_speed", {"env": index}) == 2
                assert fields.read_value(doc, "env.wind_size", {"env": index}) == 500
    assert doc.undo() and doc.preview_bytes == raw and not doc.dirty
    assert doc.redo() and doc.preview_bytes == expected and doc.dirty
    assert doc.save().written and not doc.dirty
    assert doc.path.read_bytes() == MapDocument(doc.path).preview_bytes == expected
    assert doc.undo() and doc.preview_bytes == raw and doc.dirty
    assert doc.redo() and doc.preview_bytes == expected and not doc.dirty
    assert doc.undo() and doc.save().written and doc.path.read_bytes() == raw


def test_ordered_replay_with_field_plane_and_object_intents(environment_map):
    doc, raw = environment_map
    env = kernel.import_kernel_module("ted_envsets")
    edit = kernel.import_kernel_module("ted_edit")
    doc.add_environment()
    doc.set_field("env.cloud_texture", {"env": 2}, "NEW_CLOUD")
    doc._apply_plane("heights", slice(0, 1), slice(0, 1), [[512]], label="Raise")
    doc.select_environment(0)
    doc.move_object(11, 40, 40)
    doc.remove_environment()
    expected = env.add_env(raw)
    expected, _ = edit.apply_edits(expected, [edit.SetField("env.cloud_texture", {"env": 2}, "NEW_CLOUD")], kind="land")
    plane = kernel.open_document(doc.path, expected).heights.copy()
    plane[0, 0] = 512
    expected = kernel.stage_document(expected, {"heights": plane})
    expected = env.select_env(expected, 0)
    expected = kernel.stage_object_operations(expected, [doc.pending_object_ops[-1]])
    expected = env.remove_env(expected)
    assert doc.save().written and doc.path.read_bytes() == expected
    reopened = MapDocument(doc.path)
    assert reopened.environment_count() == 2 and reopened.current_environment() == 0
    assert fields.read_value(reopened, "env.cloud_texture", {"env": 1}) == "NEW_CLOUD"


@pytest.mark.parametrize("action,args", [("remove_environment", ()), ("select_environment", (-1,)),
                                       ("select_environment", (True,)), ("load_environment_set", (b"bad",)),
                                       ("merge_environment_set", (b"",))])
def test_refusal_atomicity_preserves_redo(environment_map, action, args):
    doc, _ = environment_map
    doc.remove_environment()
    doc.add_environment()
    doc.undo()
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as exc:
        getattr(doc, action)(*args)
    assert exc.value.error_class == "environment-refused"
    assert state(doc) == before and doc.can_redo


def test_immutable_tee_and_save_rechecks_kernel(environment_map, monkeypatch):
    doc, raw = environment_map
    env = kernel.import_kernel_module("ted_envsets")
    tee = bytearray(env.export_tee(env.add_env(raw)))
    doc.load_environment_set(tee)
    op = doc.pending_operations[-1]
    assert isinstance(op.tee, bytes)
    tee[:] = b"invalid"
    assert op.tee == env.export_tee(env.add_env(raw))
    before = state(doc)
    def refuse(raw, tee):
        raise env.EnvSetRefusal("invalid-tee", "kernel rejection")
    monkeypatch.setattr(env, "load_tee", refuse)
    with pytest.raises(SaveRefused, match="environment-refused.*kernel rejection"):
        doc.save()
    assert doc.path.read_bytes() == raw and state(doc) == before


def test_marker_and_weather_are_in_signature(environment_map):
    doc, raw = environment_map
    fmt = kernel.import_kernel_module("ted_format")
    initial = fields.signature(doc)
    for path, payload in [(ENV + (("c", 8),), fx.mini(0x25, struct.pack("<I", 1))),
                          ((("c", 0), ("m", 4)), struct.pack("<I", 128))]:
        tree = fmt.parse(raw)
        node = tree.find_all(path)[0]
        if hasattr(node, "payload"):
            node.payload = payload
        else:
            node.body.payload = payload
        assert fields.signature(SimpleNamespace(preview_bytes=tree.to_bytes(use_cache=False))) != initial


@pytest.mark.parametrize("surface", ["current", "weather"])
def test_only_marker_or_weather_change_is_dirty_and_undoable(environment_map, surface):
    doc, raw = environment_map
    env = kernel.import_kernel_module("ted_envsets")
    if surface == "current":
        from copy import deepcopy
        fmt = kernel.import_kernel_module("ted_format")
        tree = fmt.parse(raw)
        records = tree.find_all(ENV + (("c", 4), ("c", 6)))
        records[1].body = deepcopy(records[0].body)
        raw = tree.to_bytes(use_cache=False)
        doc.path.write_bytes(raw)
        doc = MapDocument(doc.path)
        assert doc.select_environment(1)
        assert doc.export_environment_set() == env.export_tee(raw)
    else:
        assert weather_mask(raw) == 1
        assert doc.load_environment_set(doc.export_environment_set())
        assert weather_mask(doc.preview_bytes) == 3
        assert doc.export_environment_set() == env.export_tee(raw)
    assert doc.dirty and len(doc.history.labels) == 1
    staged = doc.preview_bytes
    assert doc.undo() and doc.preview_bytes == raw and not doc.dirty
    assert doc.redo() and doc.preview_bytes == staged and doc.dirty
    assert doc.save().written and doc.path.read_bytes() == staged
    assert doc.undo() and doc.dirty and doc.redo() and not doc.dirty


def test_load_only_end_marker_change_is_dirty(environment_map):
    doc, raw = environment_map
    env = kernel.import_kernel_module("ted_envsets")
    # First make weather and all current mirrors match a Load's result.
    raw = env.load_tee(raw, env.export_tee(raw))
    tee = env.export_tee(raw)
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    listing = tree.find_all(ENV + (("c", 4),))[0]
    assert listing.body.children[-1].type_id == 5
    listing.body.children.pop()
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    doc = MapDocument(doc.path)
    assert doc.load_environment_set(tee) and doc.dirty
    assert doc.preview_bytes == env.load_tee(raw, tee)
    assert doc.environment_count() == 2 and doc.current_environment() == 0
    assert doc.undo() and doc.preview_bytes == raw and not doc.dirty
    assert doc.redo() and doc.dirty
    assert doc.save().written and doc.path.read_bytes() == env.load_tee(raw, tee)


def test_policy_and_supported_space_paths(environment_map, monkeypatch, tmp_path):
    doc, raw = environment_map
    monkeypatch.setattr(MapDocument, "editable", property(lambda self: False))
    before = state(doc)
    for method, args in [("add_environment", ()), ("remove_environment", ()), ("select_environment", (1,)),
                         ("mirror_sun", ()), ("load_environment_set", (doc.export_environment_set(),)),
                         ("merge_environment_set", (doc.export_environment_set(),))]:
        with pytest.raises(kernel.WriteRefusal, match="unavailable"):
            getattr(doc, method)(*args)
        assert state(doc) == before
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    space = fmt.parse(fx.space_map())
    header = space.find_all((("c", 0),))[0]
    header.body.minis.extend(fmt.parse(fx.properties_chunk(fx.mini(4, struct.pack("<I", 1)))).roots[0].body.minis)
    c1 = space.find_all((("c", 1),))[0]
    c1.body.children.append(tree.find_all(ENV)[0])
    props_bytes = fmt.TedFile([tree.find_all(TPROPS)[0]], b"", []).to_bytes(use_cache=False)
    c1.body.children.extend(fmt.parse(fx.chunk(0x101, props_bytes)).roots)
    raw = space.to_bytes(use_cache=False)
    path = tmp_path / "space.ted"
    path.write_bytes(raw)
    doc = MapDocument(path)
    assert doc.settings_editable and doc.kind == "space"
    assert doc.add_environment() and doc.environment_count() == 3
    assert doc.save().written and path.read_bytes() == kernel.import_kernel_module("ted_envsets").add_env(raw)
    unsupported = MapDocument.from_bytes(fx.space_map())
    with pytest.raises(kernel.WriteRefusal, match="unsupported-kind"):
        unsupported.add_environment()
    assert not unsupported.dirty and not unsupported.history.labels


def test_render_environment_lookup_is_kept_until_the_marker_changes(environment_map, monkeypatch):
    """The renderer's current environment costs one kernel parse per marker or
    list change, not one per scene per document change."""
    from tededit.d3d import terrain_lighting as module
    doc, _ = environment_map
    calls = []
    real = module.kernel.current_env
    monkeypatch.setattr(module.kernel, "current_env", lambda raw: calls.append(raw) or real(raw))
    assert [module.current_environment(doc) for _ in range(3)] == [0, 0, 0]
    assert len(calls) == 1
    # A field edit changes the bytes but not the marker: no new lookup.
    doc.set_field("env.fog_start", {"env": 1}, 250.0)
    assert module.current_environment(doc) == 0 and len(calls) == 1
    doc.select_environment(1)
    assert module.current_environment(doc) == 1 and len(calls) == 2
    doc.add_environment()
    assert module.current_environment(doc) == real(doc.preview_bytes) and len(calls) == 3
    doc.undo()
    doc.undo()
    assert module.current_environment(doc) == real(doc.preview_bytes) == 0
