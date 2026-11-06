"""Classic page-table coverage; UI exposure is exercised by pane/reach tests.

Schema additions must choose a page row or an explicit existing Legacy home.
"""

import pytest

from tededit.controllers import CONTROLLER_CLASSES
from tededit.controllers.base import ToolController
from tededit.ui.classic.pages import PAGES, PAGE_BY_ID, Page, Row


# These commands already have a reachable menu/panel home, so the page need not repeat them.
ELSEWHERE: dict[str, str] = {
    "brush.smaller": "menu: View > Panels > Additional commands",
    "brush.larger": "menu: View > Panels > Additional commands",
    "passability.reset": "menu: Edit > Reset Passability",
    "water.convert": "menu: Edit > Convert Water",
    "objects.rotate_left": "menu: View > Panels > Additional commands",
    "objects.rotate_right": "menu: View > Panels > Additional commands",
    "objects.delete": "menu: Edit > Delete objects",
    "objects.cut": "menu: Edit > Cut",
    "objects.copy": "menu: Edit > Copy",
    "objects.paste": "menu: Edit > Paste",
    "objects.duplicate": "menu: Edit > Duplicate",
    "objects.rotate": "menu: Edit > Rotate heading",
    "objects.select_by_owner": "menu: Edit > Select by > Owner",
    "objects.select_by_category": "menu: Edit > Select by > Category",
    "objects.select_by_type": "menu: Edit > Select by > Type",
    "objects.select_in_zone": "menu: Edit > Select by > AI zone",
    "objects.group": "menu: Edit > Group",
    "objects.ungroup": "menu: Edit > Ungroup",
    "objects.replace_type": "menu: Edit > Replace type",
}
EXPECTED_PAGE_IDS: tuple[str, ...] = (
    "texture", "height", "water", "environment", "objects", "zones", "decals", "tracks", "cinematics",
)


def test_classic_pages_cover_every_setting() -> None:
    controllers: dict[str, type[ToolController]] = {controller.id: controller for controller in CONTROLLER_CLASSES}
    rows: tuple[Row, ...] = tuple(row for page in PAGES for group in page.groups for row in group.rows)
    covered: set[str] = {row.key for row in rows if row.key}
    covered.update(key for row in rows for _tool, key in row.bind_by_tool)
    owned_controller_ids: set[str] = {controller_id for page in PAGES for controller_id in page.controllers}
    owned_keys: set[str] = {
        f"{controller_id}.{setting.name}"
        for controller_id in owned_controller_ids for setting in controllers[controller_id].SETTINGS
    }
    owned_keys.update(
        command.id for controller_id in owned_controller_ids for command in controllers[controller_id].COMMANDS
    )
    assert not owned_keys - covered - ELSEWHERE.keys(), "Choose a Classic row or document its existing Legacy home"
    assert not ELSEWHERE.keys() - owned_keys, "Remove stale coverage exceptions when a schema entry is removed"
    assert all(home.startswith(("menu:", "hidden panel:", "no Legacy surface before either"))
               for home in ELSEWHERE.values())

    all_keys: set[str] = {
        f"{controller.id}.{setting.name}" for controller in CONTROLLER_CLASSES for setting in controller.SETTINGS
    }
    all_keys.update(command.id for controller in CONTROLLER_CLASSES for command in controller.COMMANDS)
    assert not covered - all_keys, "Rows must bind registered settings/commands, not spec shorthand"
    assert tuple(page.id for page in PAGES) == EXPECTED_PAGE_IDS
    assert PAGE_BY_ID == {page.id: page for page in PAGES}
    assert all(page.tools and page.groups for page in PAGES)
    assert all(row.key or row.widget_id for row in rows)


def test_runtime_field_rows_use_registered_names() -> None:
    from tededit import kernel

    try:
        registry = kernel.import_kernel_module("ted_fields").REGISTRY
    except (kernel.KernelNotFound, ImportError) as error:
        pytest.skip(str(error))
    field_rows: tuple[Row, ...] = tuple(
        row for page in PAGES for group in page.groups for row in group.rows if row.widget_id.startswith("field:")
    )
    fields: set[str] = {row.widget_id.removeprefix("field:") for row in field_rows}
    expected_fields: set[str] = {
        name for name in registry if name.startswith(("env.", "terrain.layer_")) or name == "terrain.cloud_texture"
    }
    assert fields == expected_fields
    assert all(row.key in {"environment.fields", "texture.layer_material"} for row in field_rows)


def test_page_rows_keep_tool_visibility_and_brush_bindings_explicit() -> None:
    texture: Page = PAGE_BY_ID["texture"]
    height: Page = PAGE_BY_ID["height"]
    texture_radius: Row = next(row for group in texture.groups for row in group.rows if row.key == "texture.radius")
    height_radius: Row = next(row for group in height.groups for row in group.rows if row.key == "height.radius")
    assert dict(texture_radius.bind_by_tool) == {
        "Paint texture": "texture.radius", "Paint passability": "passability.radius",
    }
    assert dict(height_radius.bind_by_tool)["Paint passability"] == "passability.radius"
    assert height_radius.show_when is not None
    assert not {"Ramp", "Plateau", "Protect", "Path"} & height_radius.show_when
    assert all(not page.land_only for page in PAGES if page.id in {"environment", "objects", "cinematics"})
    assert all(page.land_only for page in PAGES if page.id not in {"environment", "objects", "cinematics"})
