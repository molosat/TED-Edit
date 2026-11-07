"""Classic object categories, recent choices and cached turntable previews.
Selection stays in the controller; image reads and decoding run on workers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QModelIndex, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage, QPixmap, QShowEvent, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QLabel, QTreeView, QVBoxLayout, QWidget

from ...controllers.schema import Choice
from ...templates import BROWSER_SOURCE_PREFERENCE, TemplateChoice
from ...thumbnails.cache import YAWS
from ..background import Task
from ..bindings import Links
from ..timers import call_later

if TYPE_CHECKING:
    from ...controllers.objects import ObjectsController
    from ...document import MapDocument
    from ...templates import TemplateProvider, XmlCatalogue
    from ...thumbnails.manager import ThumbnailManager
    from ..bindings import _BindingScope
    from ..shells.legacy import LegacyShell

TREE_HEIGHT_PX = 220
PREVIEW_SIZE_PX = 160
STILL_INTERVAL_MS = 600
CHOICE_MIN_CHARACTERS = 6


class ObjectTypeTree(QTreeView):
    # A leaf selection, including keyboard navigation, updates the placement binder.
    type_selected = Signal()

    def __init__(self, shell: LegacyShell, scope: _BindingScope, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self.controller: ObjectsController = shell.window.controllers.objects
        self._links: Links = Links()
        self._scheduled = False
        self._released = False
        self._rebuilding = False
        self._catalogue_dirty = True
        self._catalogue_xml: XmlCatalogue | None = None
        self._value: TemplateChoice | None = None
        self._leaves: dict[TemplateChoice, QStandardItem] = {}
        self.setModel(QStandardItemModel(self))
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setMinimumHeight(TREE_HEIGHT_PX)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._register_handlers()
        scope.bind(self, "objects.placement_type", signal=self.type_selected)
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.controller.changed, self._on_objects_changed)
        self._links.connect(self.controller.types_changed, self._on_objects_types_changed)
        self._links.connect(self.controller.availability_changed, self._on_objects_availability_changed)
        self._links.connect(self.selectionModel().currentChanged, self._on_selection_current_changed)

    def _on_objects_changed(self, name: str) -> None:
        if name == "type_search":
            self._catalogue_dirty = True
            self.refresh()

    def _on_objects_types_changed(self) -> None:
        self._catalogue_dirty = True
        self.refresh()

    def _on_objects_availability_changed(self) -> None:
        # Availability also changes on selection; rebuild only when XML arrives.
        provider: TemplateProvider | None = self.controller.provider
        if provider is None or provider.xml is self._catalogue_xml:
            return
        self._catalogue_dirty = True
        self.refresh()

    def refresh(self) -> None:
        if not self._scheduled and not self._released:
            self._scheduled = True
            call_later(0, self, self._flush)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.refresh()

    def _flush(self) -> None:
        self._scheduled = False
        if self._released or not self.isVisible():
            return
        if self.shell._parked or self.shell.window.interface_switcher.pending is not None:
            return
        if self._catalogue_dirty:
            self._rebuild_catalogue()

    def _rebuild_catalogue(self) -> None:
        self._catalogue_dirty = False
        self._rebuilding = True
        try:
            self.model().clear()
            self._leaves.clear()
            choices: dict[str, Choice] = {}
            # Preserve the shared selection before applying Modern's source preference.
            for choice in sorted(self.controller.placement_choices(), key=lambda choice: (
                    choice.value != self._value, BROWSER_SOURCE_PREFERENCE.index(choice.value.source))):
                choices.setdefault(choice.value.name, choice)
            provider: TemplateProvider | None = self.controller.provider
            if provider is None:
                return
            self._catalogue_xml = provider.xml
            groups: dict[str, QStandardItem] = {}
            metadata: list[tuple[str, str]] = provider.categories_and_chips([choice.value for choice in choices.values()])
            for choice, (category, chip) in zip(choices.values(), metadata):
                group_name: str = category.upper() if category != "Unknown" else chip
                if group_name not in groups:
                    groups[group_name] = QStandardItem(group_name)
                leaf: QStandardItem = QStandardItem(choice.value.name)
                leaf.setData(choice.value, Qt.ItemDataRole.UserRole)
                leaf.setEnabled(choice.enabled)
                leaf.setToolTip("\n".join(filter(None, (choice.label, category, choice.reason))))
                groups[group_name].appendRow(leaf)
                self._leaves[choice.value] = leaf
            for _name, group in sorted(groups.items()):
                if group.rowCount():
                    group.setSelectable(False)
                    self.model().appendRow(group)
            self.collapseAll()
            self.set_binding_value(self._value)
        finally:
            self._rebuilding = False

    def binding_value(self) -> TemplateChoice | None:
        return self._value

    # bindings.display_matches calls value() when checking unchanged pending edits.
    value = binding_value

    def set_binding_value(self, value: TemplateChoice | None) -> None:
        self._value = value
        leaf: QStandardItem | None = self._leaves.get(value)
        if leaf is not None:
            self.expand(leaf.parent().index())
        self.setCurrentIndex(leaf.index() if leaf is not None else QModelIndex())
        if value is not None and leaf is None:
            if any(choice.name == value.name for choice in self._leaves):
                self._catalogue_dirty = True
                self.refresh()

    def _on_selection_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        choice: TemplateChoice | None = current.data(Qt.ItemDataRole.UserRole)
        if self._rebuilding or choice is None:
            return
        if choice == self._value:
            return
        if not current.flags() & Qt.ItemFlag.ItemIsEnabled:
            return
        self._value = choice
        self.type_selected.emit()

    def release(self) -> None:
        self._released = True
        self._links.release()


class AddListCombo(QComboBox):
    def __init__(self, shell: LegacyShell, scope: _BindingScope, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self.controller: ObjectsController = shell.window.controllers.objects
        self._scheduled = False
        self._released = False
        self._choices: tuple[Choice, ...] | None = None
        self.setMinimumContentsLength(CHOICE_MIN_CHARACTERS)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        scope.register_editor("objects.add_list", self)
        self._links: Links = Links()
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.controller.changed, self._on_objects_changed)
        self._links.connect(self.controller.types_changed, self.refresh)
        self._links.connect(self.controller.availability_changed, self.refresh)
        self._links.connect(self.activated, self._on_add_list_activated)

    def _on_objects_changed(self, name: str) -> None:
        if name in ("add_list", "placement_type"):
            self.refresh()

    def refresh(self) -> None:
        if not self._scheduled and not self._released:
            self._scheduled = True
            call_later(0, self, self._flush)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.refresh()

    def _flush(self) -> None:
        self._scheduled = False
        if self._released:
            return
        if self.shell._parked or self.shell.window.interface_switcher.pending is not None:
            return
        if not self.isVisible():
            return
        choices: tuple[Choice, ...] = self.controller.add_list_choices()
        if choices != self._choices:
            self._choices = choices
            self.clear()
            for choice in choices:
                self.addItem(choice.label, choice.value)
                item: QStandardItem = self.model().item(self.count() - 1)
                item.setEnabled(choice.enabled)
                item.setToolTip(choice.reason)
        self.setCurrentIndex(self.findData(self.controller.get("placement_type")))
        self.setPlaceholderText("No recent types")

    def _on_add_list_activated(self, index: int) -> None:
        self.controller.set("placement_type", self.itemData(index))

    def release(self) -> None:
        self._released = True
        self._links.release()


@dataclass(frozen=True)
class PreviewStills:
    images: tuple[QImage, ...]
    reason: str = ""


def read_stills(path: Path) -> PreviewStills:
    images: tuple[QImage, ...] = tuple(QImage(str(path.with_name(f"{path.stem}-{yaw}.png"))) for yaw in YAWS)
    if all(not image.isNull() for image in images):
        return PreviewStills(images)
    thumbnail: QImage = QImage(str(path))
    return PreviewStills((thumbnail,)) if not thumbnail.isNull() else PreviewStills((), "Cached preview could not be read")


class ObjectPreview(QWidget):
    def __init__(self, shell: LegacyShell, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self.controller: ObjectsController = shell.window.controllers.objects
        self._links: Links = Links()
        self._scheduled = False
        self._released = False
        self._signature: tuple[object, ...] | None = None
        self._request = 0
        self._tasks: dict[int, Task] = {}
        self._task_links: dict[int, Links] = {}
        self._pending_stills: tuple[int, PreviewStills | Exception] | None = None
        self._images: tuple[QImage, ...] = ()
        self._frame = 0
        self._animation_scheduled = False
        layout: QVBoxLayout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.image = QLabel(self)
        self.image.setFixedSize(PREVIEW_SIZE_PX, PREVIEW_SIZE_PX)
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.notice = QLabel(self)
        self.notice.setWordWrap(True)
        layout.addWidget(self.image)
        layout.addWidget(self.notice)
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.controller.changed, self._on_objects_changed)
        self._links.connect(self.controller.types_changed, self.refresh)
        self._links.connect(self.shell.window.thumbnail_manager.card_ready, self._on_manager_card_ready)
        self._links.connect(self.shell.window.thumbnail_manager.card_failed, self._on_manager_card_failed)
        self._links.connect(self.shell.window.thumbnail_manager.progress, self._on_manager_progress_changed)

    def _on_objects_changed(self, name: str) -> None:
        if name == "placement_type":
            self.refresh()

    def _on_manager_card_ready(self, _name: str, _kind: str, _path: str) -> None:
        self.refresh()

    def _on_manager_card_failed(self, name: str, kind: str, _reason: str) -> None:
        choice: TemplateChoice | None = self.controller.get("placement_type")
        document: MapDocument | None = self.shell.window.session.map_document
        if choice is None or document is None:
            return
        if (name, kind) != (choice.name, document.kind):
            return
        self._signature = None
        self.refresh()

    def _on_manager_progress_changed(self, done: int, _total: int) -> None:
        if done == 0:
            self._signature = None
            self.refresh()

    def refresh(self) -> None:
        if not self._scheduled and not self._released:
            self._scheduled = True
            call_later(0, self, self._flush)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.refresh()
        self._schedule_still()

    def _flush(self) -> None:
        self._scheduled = False
        if self._released:
            return
        if self.shell._parked or self.shell.window.interface_switcher.pending is not None:
            return
        if not self.isVisible():
            return
        choice: TemplateChoice | None = self.controller.get("placement_type")
        document: MapDocument | None = self.shell.window.session.map_document
        manager: ThumbnailManager = self.shell.window.thumbnail_manager
        kind: str = document.kind if document is not None else ""
        path: Path | None = manager.path(choice.name, kind) if choice is not None else None
        signature: tuple[object, ...] = (choice, document, manager.generation, path)
        if signature == self._signature:
            self._apply_pending_stills()
            return
        self._signature = signature
        reason: str = manager.cache.failure_snapshot().get((choice.name, kind), "") if choice is not None else "Choose an object type"
        self._request += 1
        self._images = ()
        self._frame = 0
        self.image.clear()
        if choice is not None:
            manager.prioritize(((choice.name, kind),))
        if path is None:
            self.image.setText("No preview")
            self.notice.setText(reason or ("Preview pending" if self.shell.window.game_data is not None else "No game data"))
            return
        self.image.setText("Loading preview")
        self.notice.setText(choice.name)
        task: Task = Task(self._request, partial(read_stills, path))
        self._tasks[self._request] = task
        self._register_task_handlers(task)
        QThreadPool.globalInstance().start(task)

    def _register_task_handlers(self, task: Task) -> None:
        links: Links = Links()
        links.connect(task.signals.finished, self._on_worker_stills_loaded)
        self._task_links[task.key] = links

    def _on_worker_stills_loaded(self, request: int, result: PreviewStills | Exception) -> None:
        self._tasks.pop(request, None)
        links: Links | None = self._task_links.pop(request, None)
        if links is not None:
            links.release()
        if self._released or request != self._request:
            return
        self._pending_stills = request, result
        self.refresh()

    def _apply_pending_stills(self) -> None:
        if self._pending_stills is None:
            return
        request, result = self._pending_stills
        self._pending_stills = None
        if request != self._request:
            return
        if isinstance(result, Exception):
            result = PreviewStills((), str(result))
        self._images = result.images
        if not self._images:
            self.image.setText("No preview")
            self.notice.setText(result.reason)
            return
        self._draw_still()
        self._schedule_still()

    def _draw_still(self) -> None:
        if self._images:
            self.image.setPixmap(QPixmap.fromImage(self._images[self._frame]).scaled(
                PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _schedule_still(self) -> None:
        if self._animation_scheduled or not self.isVisible():
            return
        if len(self._images) > 1:
            self._animation_scheduled = True
            call_later(STILL_INTERVAL_MS, self, self._on_timer_still_elapsed)

    def _on_timer_still_elapsed(self) -> None:
        self._animation_scheduled = False
        if self._released or not self.isVisible():
            return
        if self.shell._parked:
            return
        if self.shell.window.interface_switcher.pending is None and self._images:
            self._frame = (self._frame + 1) % len(self._images)
            self._draw_still()
        self._schedule_still()

    def release(self) -> None:
        self._released = True
        self._links.release()
        for links in self._task_links.values():
            links.release()
        self._task_links.clear()
