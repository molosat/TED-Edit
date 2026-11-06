"""Objects controller: selection-gated commands, clipboard, placement settings."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDockWidget

from tededit import kernel, templates
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.controllers.objects import ObjectsController
from tededit.document import MapDocument
from tededit.session import Session
from tededit.templates import TemplateChoice, TemplateProvider
from tededit.ui.docks import PlacementDock
from tededit.ui.main_window import MainWindow
from test_objects import NAMES, object_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401
from test_ui_objects import show_objects


@pytest.fixture
def objects_hub(app, object_map):
    doc, _ = object_map
    host = SimpleNamespace(template_provider=TemplateProvider(doc, NAMES), game_data=None, model=None)
    hub = Controllers(Session(), host=host, prompts=Prompts())
    hub.session.set_document("map", doc)
    return hub, doc


def test_commands_follow_selection_stroke_and_clipboard(objects_hub, monkeypatch):
    hub, doc = objects_hub
    objects, registry = hub.objects, hub.registry
    messages = []
    objects.status.connect(lambda level, text: messages.append(text))
    assert hub.tool() == "Select"
    assert not registry.state("objects.copy").enabled and not registry.state("objects.paste").enabled
    objects.select([12, 11])
    assert hub.session.selection == (12, 11) and doc.selection == {11, 12}
    for command_id in ("objects.copy", "objects.cut", "objects.delete", "objects.rotate", "objects.duplicate"):
        assert registry.state(command_id).enabled, command_id
    assert [entry.source.objectid for entry in registry.run("objects.copy")] == [12, 11]
    assert not doc.dirty and registry.state("objects.paste").enabled
    ids = registry.run("objects.paste", point=(110.0, 110.0, 0.0))
    assert len(ids) == 1 and set(hub.session.selection) == set(ids)
    assert messages[-1].startswith("Pasted 1 objects; skipped 1")
    doc.begin_stroke("Busy")
    assert not registry.state("objects.copy").enabled and not registry.state("objects.paste").enabled
    doc.end_stroke()
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    assert not registry.state("objects.paste").enabled
    assert registry.state("objects.duplicate").tooltip == templates.IN_MAP_NOTICE


def test_refused_edit_is_reported_not_raised(objects_hub, monkeypatch):
    hub, doc = objects_hub
    messages = []
    hub.objects.status.connect(lambda level, text: messages.append((level, text)))
    hub.objects.select([11])

    def refuse(ids):
        raise kernel.WriteRefusal("delete-refused", "Synthetic refusal")
    monkeypatch.setattr(doc, "delete_objects", refuse)
    assert hub.registry.run("objects.delete") is None
    assert messages[-1][0] == "error" and messages[-1][1].startswith("Object edit refused: ")
    assert "delete-refused" in messages[-1][1] and len(doc.objects) == 2


def test_placement_dock_binds_to_the_controller(
    window: MainWindow, app: QApplication, object_map: tuple[MapDocument, bytes],
) -> None:
    show_objects(window, app, object_map)
    objects: ObjectsController = window.controllers.objects
    dock: PlacementDock = window.placement_dock
    selected: TemplateChoice = next(choice for choice in objects.provider.choices() if choice.name == "DEFENDING FORCES POSITION")
    assert objects.set("placement_type", selected)
    dock.search.setText("PROP_A")
    assert objects.get("type_search") == "PROP_A" and dock.types.count() == 1
    assert objects.get("placement_type") == selected and dock.types.currentIndex() == -1
    dock.types.setCurrentIndex(0)
    assert objects.get("placement_type") == dock.choice
    dock.cell_snap.setChecked(True)
    dock.spacing.setValue(5)
    assert objects.get("cell_snap") is True and objects.get("spacing") == 5.0
    objects.set("spacing", 7.5)
    assert dock.spacing.value() == 7.5
    assert window.object_clipboard is objects.clipboard
    properties: QDockWidget = window.properties_dock.ensure_built()
    assert properties in window.binder.editors["objects.properties"]
    assert dock.types in window.binder.editors["objects.placement_type"]


def test_rebuilt_placement_picker_restores_and_follows_controller(window, app, object_map, monkeypatch):
    from tededit.ui.bindings import Binder
    from tededit.ui.docks import PlacementDock
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    show_objects(window, app, object_map)
    dock = window.placement_dock
    assert dock.types.count() >= 2
    dock.types.setCurrentIndex(1)
    selected = window.controllers.objects.get("placement_type")
    binder = Binder(window.controllers.registry)
    rebuilt = PlacementDock(window, controllers=window.controllers, binder=binder)
    try:
        assert window.controllers.objects.get("placement_type") == selected
        rebuilt.provider = window.template_provider
        rebuilt.refresh()
        assert rebuilt.choice == selected and rebuilt.types.currentIndex() == 1
        first = rebuilt.types.itemData(0)
        window.controllers.objects.set("placement_type", first)
        assert rebuilt.choice == first and dock.choice == first
    finally:
        rebuilt.release()
        binder.release()
        rebuilt.deleteLater()
