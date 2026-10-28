"""Groups, user layers and the hide and lock filter (X5, P8-D11), Qt-free."""

from tededit import kernel, object_layers, object_ops
from tededit.object_layers import AutoLayer, Group, UserLayer, expand_groups, layer_filter, prune, remap
from tededit.sidecar import Sidecar
from editing_helpers import auto_map, layered, object_map


def test_expand_groups_puts_the_pick_last():
    s = Sidecar(groups=(Group("G", (11, 12, 13)),))
    assert expand_groups(s, (12,), lambda i: True) == (11, 13, 12)
    assert expand_groups(s, (20,), lambda i: True) == (20,)
    assert expand_groups(s, (12,), lambda i: i != 13) == (11, 12)


def test_remap_keeps_place_and_flags():
    s = Sidecar(groups=(Group("G", (11, 12)),), layers=(UserLayer("L", (12, 14), locked=True),))
    moved = remap(s, {12: 40})
    assert moved.groups == (Group("G", (11, 40)),)
    assert moved.layers == (UserLayer("L", (40, 14), locked=True),)


def test_prune_dissolves_small_groups():
    s = Sidecar(groups=(Group("A", (11, 12)), Group("B", (13, 14, 15))))
    pruned, count = prune(s, {11, 13, 14})
    assert pruned.groups == (Group("B", (13, 14)),) and count == 2
    same, count = prune(s, {11, 12, 13, 14, 15})
    assert same is s and count == 0


def test_filter_user_and_automatic_layers():
    doc = auto_map(object_map())
    layered(doc, layers=(UserLayer("H", (11,), hidden=True), UserLayer("K", (14,), locked=True)),
            auto_layers=(AutoLayer("Units", locked=True),))
    found = layer_filter(doc)
    assert found.hidden == {11} and found.locked == {14, 15, 16}
    doc.automatic_layers = None
    assert layer_filter(doc).locked == {14}
    doc.automatic_layers = {kernel.import_kernel_module("crc").eaw_crc32("PROP_A"): "Units"}  # PROP_B unknown
    assert layer_filter(doc).locked == {11, 12, 13, 14}


def test_filter_ignores_absent_ids_and_is_memoised():
    doc = object_map()
    layered(doc, layers=(UserLayer("L", (99,), hidden=True),))
    first = layer_filter(doc)
    assert first.hidden == frozenset()
    assert layer_filter(doc) is first
    layered(doc, layers=(UserLayer("L", (11,), hidden=True),))
    assert layer_filter(doc) is not first and layer_filter(doc).hidden == {11}


def test_selectable_is_the_scripts_helper():
    doc = object_map()
    layered(doc, layers=(UserLayer("K", (12,), locked=True), UserLayer("H", (13,), hidden=True)))
    assert object_ops.selectable(doc, (11, 12, 13, 99)) == ((11,), 1)
    assert object_ops.selectable(doc, (11, 12, 13, 99), hidden={11}) == ((), 1)
    assert object_ops.locked_ids(doc) == {12}
    assert object_ops.locked_ids(None) == frozenset()


def test_unreadable_layers_filter_nothing():
    doc = object_map()
    layered(doc, layers=(UserLayer("K", (12,), locked=True),))
    from dataclasses import replace
    doc.sidecar = replace(doc.sidecar, extra=(("layers", '{"format": 2}'),))
    assert object_layers.unreadable(doc.sidecar, "layers")
    assert layer_filter(doc) is object_layers.EMPTY_FILTER
