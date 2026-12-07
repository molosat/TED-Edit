"""The prefab controller (X5, P8-D5): save the selection as a prefab, arm
it with a cursor ghost that rotates and follows the live mirror, and place
it as one entry; every way out disarms it."""

import json

import numpy as np
import pytest

from tededit import kernel, prefabs, symmetry
from tededit.object_layers import AutoLayer
from tededit.prefabs import Library, Prefab, PrefabObject
from tededit.templates import TemplateChoice
from editing_helpers import app, auto_map, fake_provider, fx, layered, object_map  # noqa: F401
from test_mirror_strokes import hub_for

crc = kernel.import_kernel_module("crc").eaw_crc32
TEAM = "Team_00_Base_Position_Marker"


def provider_with(document, *names):
    """fake_provider plus index templates of ``names``."""
    module = kernel.import_kernel_module("ted_templates")
    provider = fake_provider(document)
    templates = dict(provider.index.templates)
    for name in names:
        record = module.normalize_record(fx.modern_object_record(1, crc(name), (0, 0, 0), (0, 0, 0)))
        templates[name.upper()] = module.Template(name, document.kind, record, False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)
    return provider


def make_hub(doc=None, *names):
    doc = object_map() if doc is None else doc
    hub = hub_for(doc)
    hub.objects.provider = provider_with(doc, *names)
    return doc, hub


def statuses(controller):
    entries = []
    controller.status.connect(lambda level, text: entries.append(text))
    return entries


def save_trio(hub, name="Trio", ids=(11, 12, 13)):
    hub.objects.select(ids)
    hub.prompts.answers = [name]
    assert hub.registry.run("prefabs.save")
    hub.objects.select(())


def write_library(*items, raw=None):
    path = prefabs.library_dir() / prefabs.FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    else:
        prefabs.save(Library(tuple(items)))
    return path


def arm(hub, name="Trio"):
    hub.prefabs.set("prefab", name)
    assert hub.registry.run("prefabs.place")
    assert hub.prefabs.armed()


def test_save_selection_writes_the_library(app):
    doc, hub = make_hub()
    messages = statuses(hub.prefabs)
    save_trio(hub)
    library, _ = prefabs.load()
    (trio,) = library.prefabs
    assert trio.name == "Trio" and trio.kind == "land" and len(trio.objects) == 3
    assert [(o.x, o.y) for o in trio.objects] == [(-20.0, 0.0), (0.0, 0.0), (20.0, 0.0)]
    assert [o.z for o in trio.objects] == pytest.approx([0.0, 5.0, 10.0])
    assert [o.type_name for o in trio.objects] == ["PROP_A"] * 3
    for o, oid in zip(trio.objects, (11, 12, 13)):
        assert dict(o.fields) == dict(doc.carried_values(oid).raw)
        assert o.team_entry == doc.object(oid).has_team_entry
    assert dict(trio.objects[1].fields)["object.owner"] == 1
    assert doc.history.labels == () and not doc.dirty
    assert messages[-1] == "Saved prefab Trio (3 objects)"
    before = (prefabs.library_dir() / prefabs.FILE_NAME).read_bytes()
    hub.objects.select((11, 12))
    hub.prompts.answers = ["Base layout"]
    assert not hub.registry.run("prefabs.save")
    assert messages[-1] == "That name belongs to a starter prefab"
    hub.prompts.answers = ["Trio", "Cancel"]
    hub.registry.run("prefabs.save")
    assert ("ask", "Save prefab", "Replace the prefab Trio?") in hub.prompts.asked
    assert (prefabs.library_dir() / prefabs.FILE_NAME).read_bytes() == before
    hub.prompts.answers = ["Trio", "Replace"]
    assert hub.registry.run("prefabs.save")
    assert len(prefabs.load()[0].prefabs[0].objects) == 2


def test_arm_resolves_once_and_imports_at_arm(app, monkeypatch):
    doc, hub = make_hub()
    save_trio(hub)
    resolved, imported = [], []
    resolve = hub.objects.provider.resolve
    monkeypatch.setattr(hub.objects.provider, "resolve", lambda choice: resolved.append(choice) or resolve(choice))
    real_import = kernel.import_kernel_module
    monkeypatch.setattr(kernel, "import_kernel_module", lambda name: imported.append(name) or real_import(name))
    arm(hub)
    assert len(resolved) == 1 and "ted_populate" in imported
    resolved.clear(); imported.clear()
    for n in range(50):
        hub.prefabs.ghost((300.0 + n, 400.0, 0.0))
    assert resolved == [] and imported == []


def test_missing_types_skip_or_cancel(app):
    doc, hub = make_hub()
    write_library(Prefab("Mixed", "land", (PrefabObject("PROP_A", -40.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
                                           PrefabObject("NOPE", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
                                           PrefabObject("PROP_A", 40.0, 0.0, 0.0, (0.0, 0.0, 0.0)))),
                  Prefab("Gone", "land", (PrefabObject("NOPE", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),)))
    hub.prefabs.reload()
    hub.prefabs.set("prefab", "Mixed")
    hub.prompts.answers = ["Cancel"]
    assert not hub.registry.run("prefabs.place") and not hub.prefabs.armed()
    kind, title, text = hub.prompts.asked[-1]
    assert (kind, title) == ("ask", "Place prefab") and "NOPE (1 of 3 objects)" in text
    hub.prompts.answers = ["Skip"]
    assert hub.registry.run("prefabs.place") and hub.prefabs.armed()
    ghosts, _ = hub.prefabs.ghost((300.0, 300.0, 0.0))
    assert len(ghosts) == 2
    hub.prefabs.disarm()
    hub.prefabs.set("prefab", "Gone")
    assert not hub.registry.run("prefabs.place") and not hub.prefabs.armed()
    assert hub.prompts.asked[-1] == ("warn", "Place prefab", "None of Gone's types are in this catalogue")


def test_ghost_follows_and_rotates(app):
    doc, hub = make_hub()
    save_trio(hub)
    arm(hub)
    ghosts, images = hub.prefabs.ghost((400.0, 400.0, 0.0))
    assert images == ()
    assert [g[0] for g in ghosts] == [crc("PROP_A")] * 3
    assert [g[1] for g in ghosts] == [pytest.approx((380.0, 400.0, 0.0)), pytest.approx((400.0, 400.0, 5.0)),
                                      pytest.approx((420.0, 400.0, 10.0))]
    headings = [g[2] for g in ghosts]
    assert hub.registry.run("objects.rotate")
    turned, _ = hub.prefabs.ghost((400.0, 400.0, 0.0))
    assert [g[2] for g in turned] == pytest.approx([(h + 15.0) % 360 for h in headings])
    assert turned[0][1][:2] == pytest.approx((400.0 - 20.0 * np.cos(np.radians(15)), 400.0 - 20.0 * np.sin(np.radians(15))))
    assert doc.history.labels == ()
    assert hub.registry.run("prefabs.rotate_quarter")
    quarter, _ = hub.prefabs.ghost((400.0, 400.0, 0.0))
    assert [g[2] for g in quarter] == pytest.approx([(h + 105.0) % 360 for h in headings])
    hub.prefabs.disarm()
    hub.objects.set("mode", "Select")
    hub.objects.select((11,))
    assert hub.registry.run("objects.rotate")
    assert len(doc.history.labels) == 1


def test_ghost_follows_live_mirror(app):
    doc, hub = make_hub(None, TEAM)
    save_trio(hub)
    write_library(*prefabs.load()[0].prefabs,
                  Prefab("Marked", "land", (PrefabObject(TEAM, -20.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
                                            PrefabObject("PROP_A", 20.0, 0.0, 0.0, (0.0, 0.0, 30.0)))))
    hub.prefabs.reload()
    hub.session_controller.set("mirror", "X")
    arm(hub)
    ghosts, images = hub.prefabs.ghost((400.0, 400.0, 0.0))
    expected = []
    for _crc, (x, y, z), h in ghosts:
        for ix, iy, k in symmetry.images("X", x, y, doc.width, doc.height):
            expected.append((ix, iy, symmetry.mirror_heading("X", k, h)))
    assert [(p[0], p[1], hd) for _c, p, hd in images] == [pytest.approx(e) for e in expected]
    centre = symmetry.centre(doc.width, doc.height)[0]
    ghosts, images = hub.prefabs.ghost((centre, 400.0, 0.0))
    assert images == ()          # every image lands on an original: kept once
    hub.prefabs.disarm()
    arm(hub, "Marked")
    ghosts, images = hub.prefabs.ghost((400.0, 400.0, 0.0))
    assert len(ghosts) == 2 and [c for c, _p, _h in images] == [crc("PROP_A")]


def test_place_at_is_one_entry_and_stays_armed(app):
    doc, hub = make_hub()
    save_trio(hub)
    messages = statuses(hub.prefabs)
    hub.session_controller.set("mirror", "X")
    arm(hub)
    before = {o.objectid for o in doc.objects}
    ids = hub.prefabs.place_at((400.0, 400.0, 0.0))
    assert doc.history.labels == ("Place prefab",)
    assert len(ids) == 6 and set(ids) == {o.objectid for o in doc.objects} - before
    assert set(hub.objects.selected_ids()) == set(ids)
    assert messages[-1] == "Placed Trio: 6 objects"
    assert hub.prefabs.armed()
    assert dict(doc.object(ids[1]).fields)["object.owner"] == 1


def new_xml(hub):
    """New game data: the window replaces the provider's game catalogues,
    then tells the objects controller."""
    hub.objects.provider.game = dict(hub.objects.provider.game)
    hub.objects.catalogue_changed()


def test_disarm_triggers(app):
    doc, hub = make_hub()
    save_trio(hub)
    choice = next(c for c in hub.objects.provider.choices() if c.name == "PROP_B")
    triggers = [lambda: hub.objects.cancel_transients(),
                lambda: hub.objects.set("mode", "Select"),
                lambda: hub.objects.set("placement_type", choice),
                lambda: hub.registry.run("prefabs.cancel"),
                lambda: new_xml(hub)]
    for trigger in triggers:
        arm(hub)
        trigger()
        assert not hub.prefabs.armed(), trigger
    messages = statuses(hub.prefabs)
    arm(hub)
    hub.objects.catalogue_changed()          # the same catalogue (a type placed or undone)
    assert hub.prefabs.armed()
    new_xml(hub)
    assert messages[-1] == "The catalogue changed; choose the prefab again"
    arm(hub)
    other = object_map()
    hub.session.set_document("map", other)
    assert not hub.prefabs.armed()


def test_kind_mismatch(app):
    doc, hub = make_hub()
    write_library(Prefab("Trio", "space", (PrefabObject("PROP_A", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),)))
    hub.prefabs.reload()
    hub.prefabs.set("prefab", "Trio")
    state = hub.registry.state("prefabs.place")
    assert not state.enabled and state.reason == "Trio was saved from a space map"


def test_read_only_library_disables_writes(app):
    doc, hub = make_hub(None, "Skirmish_Build_Pad", "Reinforcement_Point")
    path = write_library(raw="{broken")
    hub.prefabs.reload()
    reason = "prefabs.json could not be read; fix or move it to save prefabs"
    hub.objects.select((11, 12))
    for command in ("prefabs.save", "prefabs.rename", "prefabs.delete"):
        state = hub.registry.state(command)
        assert not state.enabled and state.reason == reason, command
    arm(hub, "Reinforcement cluster")
    assert path.read_text(encoding="utf-8") == "{broken"


def test_concurrent_window_additions_survive(app):
    doc, hub = make_hub()
    hub.prefabs.reload()
    write_library(Prefab("Other", "land", (PrefabObject("PROP_B", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),)))
    save_trio(hub)
    names = [p.name for p in prefabs.load()[0].prefabs]
    assert names == ["Other", "Trio"]
    assert [p.name for p in hub.prefabs.shown()] == [*(p.name for p in prefabs.STARTERS), "Other", "Trio"]


def test_rename_and_delete_user_prefabs_only(app):
    doc, hub = make_hub()
    save_trio(hub)
    hub.prefabs.set("prefab", "Base layout")
    state = hub.registry.state("prefabs.rename")
    assert not state.enabled and state.reason == "Starter prefabs cannot be changed"
    hub.prefabs.set("prefab", "Trio")
    hub.prompts.answers = ["Triple"]
    assert hub.registry.run("prefabs.rename")
    assert [p.name for p in prefabs.load()[0].prefabs] == ["Triple"] and hub.prefabs.get("prefab") == "Triple"
    hub.prompts.answers = ["Delete"]
    assert hub.registry.run("prefabs.delete")
    assert prefabs.load()[0].prefabs == ()
    assert hub.prompts.asked[-1][:2] == ("ask", "Delete prefab")


def test_new_objects_in_a_locked_layer_are_named(app):
    doc, hub = make_hub()
    save_trio(hub)
    auto_map(doc)
    layered(doc, auto_layers=(AutoLayer("Other props", locked=True),))
    hub.objects.refresh_layers()
    messages = statuses(hub.prefabs)
    arm(hub)
    hub.prefabs.place_at((400.0, 400.0, 0.0))
    assert messages[-1] == "Placed Trio: 3 objects; some are in a hidden or locked layer"


def test_reload_of_an_unchanged_library_notifies_nothing(app):
    # The window reads the library at idle after it shows: when it reads
    # what the controller already shows, no refresh is asked for.
    doc, hub = make_hub()
    hub.prefabs.reload()
    emitted = []
    hub.prefabs.library_changed.connect(lambda: emitted.append("library"))
    hub.prefabs.availability_changed.connect(lambda: emitted.append("availability"))
    hub.prefabs.reload()
    assert emitted == []
    write_library(Prefab("Other", "land", (PrefabObject("PROP_B", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),)))
    hub.prefabs.reload()
    assert emitted == ["library", "availability"]


def test_a_name_saved_meanwhile_is_never_replaced_unasked(app, monkeypatch):
    """Adversarial pass: the name checks ran before the library's lock; a
    prefab another window saved under the same name in between was
    replaced without the question (save) or duplicated (rename)."""
    doc, hub = make_hub()
    real_update, meanwhile = prefabs.update, []

    def other_window_first(change, path=None):
        for prefab in meanwhile:                       # saved just before this write takes the lock
            library, _ = prefabs.load()
            prefabs.save(prefabs.with_prefab(library, prefab))
        meanwhile.clear()
        return real_update(change, path)
    monkeypatch.setattr(prefabs, "update", other_window_first)
    messages = statuses(hub.prefabs)
    other = Prefab("Mine", "land", (PrefabObject("PROP_B", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),))
    meanwhile.append(other)
    hub.objects.select((11, 12, 13))
    hub.prompts.answers = ["Mine"]
    assert not hub.registry.run("prefabs.save")
    assert [p for p in prefabs.load()[0].prefabs if p.name == "Mine"] == [other]
    assert messages[-1] == "A prefab named Mine was saved meanwhile; choose another name"
    # Rename onto a name another window took meanwhile: no duplicate.
    save_trio(hub, "Trio")
    hub.prefabs.set("prefab", "Trio")
    meanwhile.append(Prefab("Taken", "land", other.objects))
    hub.prompts.answers = ["Taken"]
    assert not hub.registry.run("prefabs.rename")
    names = [p.name for p in prefabs.load()[0].prefabs]
    assert names.count("Taken") == 1 and "Trio" in names
    assert messages[-1] == "A prefab named Taken exists"
