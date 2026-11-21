"""Exercise cinematic controls through both shells and verify exact sidecar writes.
Map saves remain separate: cinematic keys are stored in .tec files, never .ted.
"""

from collections.abc import Callable
from pathlib import Path
import struct
from types import ModuleType

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QSpinBox

from tededit.cinematic import CinematicDocument, codec
from tededit.document import MapDocument
from tededit.ui.classic.cinematic import CinematicTracks
from tededit.ui.classic.template_tracks import TAB_DIALOG_IDS
from tededit.ui.cinematics import CinematicsEditor
from tededit.ui.main_window import MainWindow
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, object_map  # noqa: F401
from test_ui_tool_details import cinematics_page

# Original dialog/control IDs, slot and vector axis (pass20 sections 5 and 6).
COORDINATE_CONTROLS = (
    (157, 0, 1238, 0), (157, 0, 1239, 1), (157, 0, 1240, 2),
    (158, 1, 1251, 0), (158, 1, 1252, 1), (158, 1, 1253, 2),
    (163, 8, 1231, 0), (163, 8, 1232, 1),
)
EDITED_COORDINATE = 4321.25
FLOAT_SIZE_BYTES: int = struct.calcsize("<f")
POSITION_MINI_ID = 0x01
VECTOR3_MINI_ID = 0x0A
VECTOR_SIZE_BYTES: int = struct.calcsize("<3f")
LINKED_OBJECT_ID = 11
FOG_SLOT_ID = 8


def make_cinematic(linked_index: int) -> CinematicDocument:
    cinematic_codec: ModuleType = codec()
    return CinematicDocument(cinematic_codec.new_tec(
        camera=[cinematic_codec.PositionKey(position=(101.25, 202.5, 303.75),
            vector3=(11.25, 22.5, 33.75), index=linked_index)],
        target=[cinematic_codec.PositionKey(position=(404.25, 505.5, 606.75),
            vector3=(44.25, 55.5, 66.75), index=linked_index)],
        fog=[cinematic_codec.PositionKey(position=(0.25, 0.5, 0.75),
            vector3=(1001., 2002., 3003.), index=linked_index)],
        fov=[cinematic_codec.ScalarKey(value=55.)],
        roll=[cinematic_codec.ScalarKey(value=12.5)],
        shake=[cinematic_codec.ShakeKey()],
    ))


@pytest.mark.parametrize("dialog_id,slot_id,control_id,axis", COORDINATE_CONTROLS)
@pytest.mark.parametrize("linked_index", (-1, LINKED_OBJECT_ID), ids=("unlinked", "linked"))
@pytest.mark.parametrize("shell", ("legacy", "modern"))
def test_coordinate_control_save_reopen_changes_only_intended_mini(
    make_window: Callable[[], MainWindow], object_map: tuple[MapDocument, bytes],
    app: QApplication, tmp_path: Path, dialog_id: int, slot_id: int,
    control_id: int, axis: int, linked_index: int, shell: str,
) -> None:
    window: MainWindow = make_window()
    map_document: MapDocument = object_map[0]
    map_before: bytes = map_document.preview_bytes
    window.show_document(map_document)
    document: CinematicDocument = make_cinematic(linked_index)
    window.session.set_document("cinematic", document)
    before: bytes = document.tec.to_bytes()
    field_name: str = "vector3" if slot_id == FOG_SLOT_ID or linked_index != -1 else "position"
    mini_id: int = VECTOR3_MINI_ID if field_name == "vector3" else POSITION_MINI_ID
    original_vector: tuple[float, float, float] = getattr(document.key(slot_id, 0), field_name)
    mini_bytes: bytes = bytes((mini_id, VECTOR_SIZE_BYTES)) + struct.pack("<3f", *original_vector)
    assert before.count(mini_bytes) == 1
    field_offset_bytes: int = before.index(mini_bytes) + len(mini_bytes) - VECTOR_SIZE_BYTES + axis * FLOAT_SIZE_BYTES
    expected: bytes = (before[:field_offset_bytes] + struct.pack("<f", EDITED_COORDINATE)
        + before[field_offset_bytes + FLOAT_SIZE_BYTES:])

    field: QDoubleSpinBox
    if shell == "legacy":
        window.shell.tool_pane.select_page("cinematics")
        host: CinematicTracks = window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0]
        host.tabs.setCurrentIndex(next(index for index, identity in enumerate(TAB_DIALOG_IDS)
            if identity == dialog_id))
        app.processEvents()
        field = host.template_page.controls[control_id]
        assert field.parentWidget() is host.template_page
    else:
        assert switch(window, app, "modern")[0]
        editor: CinematicsEditor = cinematics_page(window)[1]
        window.controllers.cinematics.set("slot", slot_id)
        app.processEvents()
        field = editor.table.cellWidget(0, editor.columns.index((field_name, axis)))
    assert isinstance(field, QDoubleSpinBox) and field.isEnabled()
    assert field.value() == original_vector[axis]
    field.lineEdit().selectAll()
    QTest.keyClicks(field.lineEdit(), str(EDITED_COORDINATE))
    QTest.keyClick(field.lineEdit(), Qt.Key.Key_Return)
    app.processEvents()
    assert document.tec.to_bytes() == expected
    assert getattr(document.key(slot_id, 0), field_name)[axis] == EDITED_COORDINATE

    cinematic_path: Path = tmp_path / "edited.tec"
    assert window.controllers.cinematics.save_as(cinematic_path)
    map_path: Path = tmp_path / "edited.ted"
    assert map_document.save_copy(map_path).written
    assert MapDocument(map_path).preview_bytes == map_before
    reopened: CinematicDocument = CinematicDocument.open(cinematic_path)
    assert getattr(reopened.key(slot_id, 0), field_name)[axis] == EDITED_COORDINATE
    assert cinematic_path.read_bytes() == reopened.tec.to_bytes() == expected
    # Reopen through the controller too, so a stale template cannot keep an old document's binding.
    assert window.controllers.cinematics.open(cinematic_path)
    app.processEvents()
    assert window.session.cinematic_document.tec.to_bytes() == expected


@pytest.mark.parametrize("slot_id,control_ids", ((0, (1238, 1239, 1240)), (1, (1251, 1252, 1253))))
def test_coordinate_controls_follow_live_link_state(
    make_window: Callable[[], MainWindow], app: QApplication,
    slot_id: int, control_ids: tuple[int, int, int],
) -> None:
    window: MainWindow = make_window()
    document: CinematicDocument = make_cinematic(-1)
    window.session.set_document("cinematic", document)
    window.shell.tool_pane.select_page("cinematics")
    host: CinematicTracks = window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0]
    host.tabs.setCurrentIndex(slot_id)
    app.processEvents()
    editor: CinematicsEditor = window.cinematics_dock.editor
    index_field: QSpinBox = editor.table.cellWidget(0, editor.columns.index(("index", None)))
    for linked_index, field_name in ((LINKED_OBJECT_ID, "vector3"), (-1, "position"), (LINKED_OBJECT_ID, "vector3")):
        index_field.setValue(linked_index)
        index_field.editingFinished.emit()
        app.processEvents()
        assert document.key(slot_id, 0).index == linked_index
        for axis, identity in enumerate(control_ids):
            field: QDoubleSpinBox = host.template_page.controls[identity]
            assert field is editor.table.cellWidget(0, editor.columns.index((field_name, axis)))
            assert field.value() == getattr(document.key(slot_id, 0), field_name)[axis]
