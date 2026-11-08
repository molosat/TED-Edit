"""Regressions for Classic M2 review findings; all windows use isolated offscreen fixtures."""

from collections.abc import Callable
from inspect import currentframe
from typing import Any
from types import FrameType

import pytest
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDockWidget

from tededit import fields
from tededit.document import MapDocument
from tededit.controllers.objects import ObjectsController
from tededit.templates import TemplateChoice
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.pane import ClassicPage, PageRow, ToolPane
from tededit.ui.docks import PlacementDock
from tededit.ui.main_window import MainWindow
from tededit.ui.settings_dock import EnvironmentEditor
from editing_helpers import fake_provider, object_map
from test_environments import environment_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, settings_map  # noqa: F401

EDITED_FIELD_VALUE = 2.0
REJECTED_FIELD_VALUE = 3.0
REFUSAL_REASON = "Synthetic kernel refusal"


@pytest.mark.parametrize("shell_name", ["legacy", "modern"])
def test_catalogue_refresh_preserves_choice_outside_legacy_search(
    make_window: Callable[[], MainWindow], app: QApplication, shell_name: str,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    objects: ObjectsController = window.controllers.objects
    window.template_provider = fake_provider(document)
    objects.provider = window.template_provider
    objects.set("type_search", "PROP_A")
    if shell_name == "modern":
        assert switch(window, app, "modern") == (True, "")
    selected: TemplateChoice = next(choice for choice in objects.provider.choices() if choice.name == "PROP_B")
    assert objects.set("placement_type", selected)
    assert selected not in [choice.value for choice in objects.placement_choices()]
    objects.catalogue_changed()
    assert objects.get("placement_type") == selected


def test_host_catalogue_refresh_preserves_choice_outside_built_legacy_search(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    objects: ObjectsController = window.controllers.objects
    window.template_provider = fake_provider(document)
    window._refresh_templates()
    picker: PlacementDock = window.shell.docks["placement"].ensure_built()
    picker.show()
    picker.raise_()
    app.processEvents()
    QTest.keyClicks(picker.search, "PROP_A")
    assert objects.get("type_search") == "PROP_A"
    selected: TemplateChoice = next(choice for choice in objects.provider.choices() if choice.name == "PROP_B")
    assert objects.set("placement_type", selected)
    assert selected not in [choice.value for choice in objects.placement_choices()]
    window._refresh_templates()
    assert objects.get("placement_type") == selected
    assert picker.types.currentIndex() == -1
    picker.search.clear()
    assert objects.get("placement_type") == selected
    assert picker.types.currentData() == selected


@pytest.mark.parametrize("page_id, field_name", [
    ("environment", "env.sun_intensity"), ("texture", "terrain.layer_texture_scale"),
])
def test_built_field_decode_waits_until_swap_finished(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    app: QApplication, monkeypatch: pytest.MonkeyPatch, page_id: str, field_name: str,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    window.show_document(document)
    pane: ToolPane = window.shell.tool_pane
    assert pane.select_page(page_id)
    page: ClassicPage = pane.pages[page_id]
    field: ClassicField = next(control for control in page.findChildren(ClassicField)
                               if control.name == field_name)
    assert field.editor is not None
    assert switch(window, app, "modern") == (True, "")
    document.set_field(field.name, field.target(field.editor.spec), EDITED_FIELD_VALUE)
    decodes: list[bool] = []
    started: QSignalSpy = QSignalSpy(window.interface_switcher.started)
    finished: QSignalSpy = QSignalSpy(window.interface_switcher.finished)
    read_field: Callable[..., Any] = fields.read_field

    def observe_decode(*args: Any, **kwargs: Any) -> Any:
        caller: FrameType = currentframe().f_back
        if caller.f_code.co_filename.endswith("field_row.py"):
            decodes.append(started.count() != finished.count())
        return read_field(*args, **kwargs)

    monkeypatch.setattr(fields, "read_field", observe_decode)
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert decodes and not any(decodes)
    assert field.editor is not None
    assert field.editor.spins[0].value() == EDITED_FIELD_VALUE


@pytest.mark.parametrize("page_id, field_name", [
    ("environment", "env.sun_intensity"), ("texture", "terrain.layer_texture_scale"),
])
def test_refused_field_write_shows_reason_and_reloads_stored_value(
    make_window: Callable[[], MainWindow], environment_map: tuple[MapDocument, bytes],
    monkeypatch: pytest.MonkeyPatch, page_id: str, field_name: str,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = environment_map[0]
    before: bytes = environment_map[1]
    window.show_document(document)
    pane: ToolPane = window.shell.tool_pane
    assert pane.select_page(page_id)
    field: ClassicField = next(control for control in pane.pages[page_id].findChildren(ClassicField)
                               if control.name == field_name)
    assert field.editor is not None
    stored: object = fields.read_value(document, field.name, field.target(field.editor.spec))

    def refuse_write(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError(REFUSAL_REASON)

    monkeypatch.setattr(document, "set_field", refuse_write)
    assert field.editor.isEnabled()
    assert stored != REJECTED_FIELD_VALUE
    field.editor.spins[0].setValue(REJECTED_FIELD_VALUE)
    field.editor.spins[0].editingFinished.emit()
    assert field.editor.spins[0].value() == stored
    assert field.notice.isVisibleTo(window) and REFUSAL_REASON in field.notice.text()
    assert document.preview_bytes == before
    assert window.shell.validate_pending() is None


def test_scatter_applicability_updates_conditional_row_labels(
    make_window: Callable[[], MainWindow],
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map("space")
    window.show_document(document)
    objects: ObjectsController = window.controllers.objects
    window.template_provider = fake_provider(document)
    objects.provider = window.template_provider
    pane: ToolPane = window.shell.tool_pane
    assert pane.select_page("objects")
    page: ClassicPage = pane.pages["objects"]
    # Scatter labels live in Advanced and only exist after expansion.
    shape: PageRow = next(row for row in page.rows if row.key == "objects.scatter_shape")
    ring: PageRow = next(row for row in page.rows if row.key == "objects.scatter_ring_inner")
    assert shape.label is not None and ring.label is not None
    assert shape.label.isHidden() and ring.label.isHidden()
    assert objects.set("mode", "Scatter")
    assert objects.set("scatter_fill", "Density")
    assert not shape.control.isHidden() and not shape.label.isHidden()
    assert objects.set("scatter_shape", "Ring")
    assert not ring.control.isHidden() and not ring.label.isHidden()
    assert objects.set("scatter_shape", "Brush")
    assert ring.control.isHidden() and ring.label.isHidden()


def test_first_settings_access_builds_body_once(
    make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    builds: list[MapDocument | None] = []
    configure: Callable[[EnvironmentEditor, MapDocument | None], None] = EnvironmentEditor._configure

    def count_body_build(editor: EnvironmentEditor, document: MapDocument | None) -> None:
        builds.append(document)
        configure(editor, document)

    monkeypatch.setattr(EnvironmentEditor, "_configure", count_body_build)
    dock: QDockWidget = window.shell.docks["settings"].ensure_built()
    assert dock is not None and builds == [settings_map[0]]
