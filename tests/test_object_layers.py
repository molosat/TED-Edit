"""Groups, user layers and the hide and lock filter (X5, P8-D11), Qt-free."""

from types import SimpleNamespace
from typing import cast

import pytest

from tededit import headless, kernel, object_layers, object_ops
from tededit.gamedata import GameData
from tededit.object_layers import AutoLayer, Group, UserLayer, expand_groups, layer_filter, prune, remap
from tededit.sidecar import Sidecar
from tededit.templates import XmlCatalogue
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
    doc.sidecar = replace(doc.sidecar, extra=(("layers", '{"format": 3}'),))
    assert object_layers.unreadable(doc.sidecar, "layers")
    assert layer_filter(doc) is object_layers.EMPTY_FILTER


def test_layer_index_agrees_with_scan_after_reassignment_and_remap() -> None:
    original = Sidecar(layers=(UserLayer("A", (11, 12)), UserLayer("B", (14,)), UserLayer("C")))
    assigned = object_layers.with_assignment(original, (12, 14), "C")
    moved = remap(assigned, {12: 23})
    for snapshot in (original, assigned, moved, original):
        for oid in (11, 12, 14, 23, 99):
            scanned = next((layer for layer in snapshot.layers if oid in layer.members), None)
            assert object_layers.layer_of(snapshot, oid) is scanned


@pytest.mark.parametrize("layers,expected", [
    ((UserLayer("A", (11, 12)),), "A"),
    ((), None),
    ((UserLayer("A", (11,)),), None),
    ((UserLayer("A", (11,)), UserLayer("B", (12,))), None),
])
def test_group_layer_is_shared_by_every_member(layers: tuple[UserLayer, ...], expected: str | None) -> None:
    group = Group("Rocks", (11, 12))
    sidecar = Sidecar(groups=(group,), layers=layers)
    derived: UserLayer | None = object_layers.group_layer(sidecar, group)
    assert derived is next((layer for layer in layers if layer.name == expected), None)


@pytest.mark.parametrize("members,expected", [
    ((11, 13, 14), "B"),
    ((13, 11), "A"),
    ((15, 11), "A"),
    ((11, 15, 16), None),
])
def test_grouping_uses_majority_including_no_layer(members: tuple[int, ...], expected: str | None) -> None:
    sidecar = Sidecar(layers=(UserLayer("A", (11, 12)), UserLayer("B", (13, 14))))
    grouped: Sidecar = object_layers.with_group(sidecar, members)
    assert grouped.groups[0].members == members
    assert {object_layers.layer_name_of(grouped, oid) for oid in members} == {expected}
    assert object_layers.layer_name_of(grouped, 12) == "A"


def test_assignment_and_unassignment_reach_every_group_member() -> None:
    group = Group("Rocks", (11, 12, 13))
    sidecar = Sidecar(groups=(group,), layers=(UserLayer("A", (11, 14)), UserLayer("B", (12,), locked=True)))
    assigned: Sidecar = object_layers.with_assignment(sidecar, (11,), "B")
    assert assigned.layers == (UserLayer("A", (14,)), UserLayer("B", (12, 13, 11), locked=True))
    assert object_layers.group_layer(assigned, group) is assigned.layers[1]
    unassigned: Sidecar = object_layers.with_assignment(assigned, (12,), None)
    assert unassigned.layers == (UserLayer("A", (14,)), UserLayer("B", locked=True))
    assert unassigned.groups == (group,)


@pytest.mark.parametrize("flag", ["hidden", "locked"])
def test_headless_catalogue_protects_objects_from_bulk_erase(flag: str) -> None:
    doc = object_map()
    definitions = {"PROP_A": SimpleNamespace(tag="Prop"), "PROP_B": SimpleNamespace(tag="Prop")}
    catalogue = XmlCatalogue(definitions, [], tuple(definitions), {})
    game = headless.Game(cast(GameData, None), {}, catalogue, category_overrides={"PROP_A": "Trees & plants"})
    headless.provider_for(doc, game)
    layered(doc, auto_layers=(AutoLayer("Trees & plants", **{flag: True}),))
    assert doc.automatic_layers == {doc.object(11).type_crc: "Trees & plants",
                                    doc.object(14).type_crc: "Other props"}
    assert getattr(layer_filter(doc), flag) == {11, 12, 13}
    targets = [placed.objectid for placed in doc.objects]
    with pytest.raises(kernel.WriteRefusal, match="hidden or locked"):
        doc.delete_objects(targets)
    allowed, spared = object_ops.spare_protected(doc, targets)
    assert spared == 3 and doc.delete_objects(allowed)
    assert {placed.objectid for placed in doc.objects} == {11, 12, 13}
