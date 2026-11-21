"""Shared graphics menus bind the original View popups to renderer settings.
Legacy places them in its audited slots; Modern places them under Graphics quality.
"""
from __future__ import annotations
from functools import partial
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QMenu, QWidget
from ..controllers.view import ViewController
from ..d3d.quality import DETAIL_CHOICES, SHADER_CHOICES, WATER_CHOICES


class GraphicsMenus:
    def __init__(self, controller: ViewController, parent: QWidget) -> None:
        self.controller = controller
        self.menus: list[QMenu] = []
        self.actions: dict[str, list[QAction]] = {}
        for key, title, choices in (("shader_lod", "Shader LOD", SHADER_CHOICES),
                                    ("water_lod", "Water LOD", WATER_CHOICES),
                                    ("detail", "Detail Settings", DETAIL_CHOICES)):
            menu: QMenu = QMenu(title, parent)
            menu.setObjectName(f"graphics_{key}")
            group: QActionGroup = QActionGroup(menu)
            self.actions[key] = []
            for level, label in choices:
                action: QAction = menu.addAction(label)
                action.setCheckable(True)
                action.setStatusTip(f"Set {title.lower()} to {label}")
                action.setData(level)
                group.addAction(action)
                action.triggered.connect(partial(self._on_level_selected, key, level))
                self.actions[key].append(action)
            self.menus.append(menu)
        controller.changed.connect(self._on_controller_changed)
        self.refresh()

    def _on_level_selected(self, key: str, level: int, _checked: bool = False) -> None:
        self.controller.set(key, level, force=True)

    def _on_controller_changed(self, _name: str) -> None:
        self.refresh()

    def refresh(self, _name: str = "") -> None:
        for key, actions in self.actions.items():
            current: int = (self.controller.current_shader_lod if key == "shader_lod" else
                            self.controller.current_water_lod if key == "water_lod" else self.controller.get(key))
            for action in actions:
                action.setChecked(action.data() == current)
