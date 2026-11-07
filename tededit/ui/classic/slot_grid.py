"""The Classic fixed-cell texture-slot picker changes only the brush selection.
TextureLoader supplies asynchronous images; empty slots remain black.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QModelIndex, QPoint, QRect, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QCompleter, QLineEdit, QListView, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget

from ...controllers.schema import Choice
from ..bindings import Links
from ..timers import call_later
from .texture_loader import TextureLoader
from .template_layout import template_rectangle

if TYPE_CHECKING:
    from ...document import MapDocument
    from ..bindings import _BindingScope
    from ..shells.legacy import LegacyShell

SLOT_COLUMN_COUNT = 8
SLOT_COUNT = SLOT_COLUMN_COUNT * SLOT_COLUMN_COUNT
SLOT_TEMPLATE_DIALOG_ID = 143
SLOT_TEMPLATE_CONTROL_ID = 1008
CELL_SIZE_PX = template_rectangle(SLOT_TEMPLATE_DIALOG_ID, SLOT_TEMPLATE_CONTROL_ID).width() // SLOT_COLUMN_COUNT
CELL_INSET_PX = 1
SELECTION_WIDTH_PX = 2
SELECTION_COLOUR = "#00ff00"
NO_GAME_REASON = "No game data; texture slots remain black"


class SlotDelegate(QStyledItemDelegate):
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return self.parent().gridSize()

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        grid: SlotGrid = self.parent()
        slot: int = index.data(Qt.ItemDataRole.UserRole)
        name: str = grid.texture_name(slot)
        rect: QRect = option.rect.adjusted(0, 0, -CELL_INSET_PX, -CELL_INSET_PX)
        painter.save()
        painter.fillRect(option.rect, QColor("black"))
        image: QImage | None = grid.loader.images.get(name)
        if image is not None:
            # TGA alpha stores gloss/specular data, not thumbnail transparency.
            painter.drawImage(rect, image.convertToFormat(QImage.Format.Format_RGB32))
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(QPen(QColor(SELECTION_COLOUR), SELECTION_WIDTH_PX))
            painter.drawRect(rect)
        painter.restore()


class SlotGrid(QListView):
    # Mouse/keyboard selection announces a brush slot to the schema binder.
    slot_selected = Signal()

    def __init__(self, shell: LegacyShell, scope: _BindingScope, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self._choices: tuple[Choice, ...] = ()
        self._links: Links = Links()
        self.loader: TextureLoader = TextureLoader(shell, self, opaque=True)
        self.setModel(QStandardItemModel(self))
        self.setItemDelegate(SlotDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Snap)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.setWrapping(False)
        self.setUniformItemSizes(True)
        self.setGridSize(QSize(CELL_SIZE_PX, CELL_SIZE_PX))
        self.setFrameShape(QListView.Shape.NoFrame)
        self.setMinimumHeight(0)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._register_handlers()
        scope.bind(self, "texture.slot", signal=self.slot_selected)

    def _register_handlers(self) -> None:
        self._links.connect(self.selectionModel().currentChanged, self._on_selection_current_changed)
        self._links.connect(self.loader.textures_loaded, self._on_loader_textures_loaded)
        self._links.connect(self.shell.window.controllers.objects.types_changed, self.refresh)

    def doItemsLayout(self) -> None:
        super().doItemsLayout()
        # QListView's automatic IconMode wrapping reserves native-style margins.
        # Original slots have fixed coordinates regardless of those margins.
        for slot in range(self.model().rowCount()):
            position: QPoint = QPoint(slot % SLOT_COLUMN_COUNT * CELL_SIZE_PX,
                slot // SLOT_COLUMN_COUNT * CELL_SIZE_PX)
            self.setPositionForIndex(position, self.model().index(slot, 0))

    def texture_name(self, slot: int) -> str:
        document: MapDocument | None = self.shell.window.session.map_document
        return document.layer_names[slot] if document is not None and slot < len(document.layer_names) else ""

    def replace_choices(self, choices: tuple[Choice, ...], current: object) -> None:
        blocker: QSignalBlocker = QSignalBlocker(self)
        self._choices = choices
        self.model().clear()
        choices_by_slot: dict[int, Choice] = {choice.value: choice for choice in choices}
        # Controller choices omit unused layers; retain their physical slot positions.
        for slot in range(SLOT_COUNT):
            choice: Choice = choices_by_slot.get(slot, Choice(slot, "", False))
            item: QStandardItem = QStandardItem(choice.label)
            item.setData(choice.value, Qt.ItemDataRole.UserRole)
            item.setEditable(False)
            item.setEnabled(choice.enabled)
            item.setToolTip(choice.reason or choice.label)
            self.model().appendRow(item)
        self.doItemsLayout()
        self.set_binding_value(current)
        blocker.unblock()
        self.refresh()

    def choice_items(self) -> tuple[Choice, ...]:
        return self._choices

    def binding_value(self) -> int | None:
        return self.currentIndex().data(Qt.ItemDataRole.UserRole)

    # bindings.display_matches calls value() when checking unchanged pending edits.
    value = binding_value

    def set_binding_value(self, value: object) -> None:
        index: QModelIndex = self.model().index(value, 0) if isinstance(value, int) else QModelIndex()
        self.setCurrentIndex(index)

    def _on_selection_current_changed(self, _current: QModelIndex, _previous: QModelIndex) -> None:
        if self.currentIndex().isValid():
            self.slot_selected.emit()

    def refresh(self) -> None:
        self.loader.request(tuple(self.texture_name(choice.value) for choice in self._choices))

    def _on_loader_textures_loaded(self) -> None:
        for choice in self._choices:
            reason: str = self.loader.reasons.get(self.texture_name(choice.value), "")
            tooltip: str = reason or (NO_GAME_REASON if self.loader._game is None else choice.label)
            item: QStandardItem = self.model().item(choice.value)
            if item.toolTip() != tooltip:
                item.setToolTip(tooltip)
        self.viewport().update()

    def release(self) -> None:
        self._links.release()
        self.loader.release()


class ClassicSlotSearch(QLineEdit):
    def __init__(self, grid: SlotGrid, parent: QWidget) -> None:
        super().__init__(parent)
        self.grid: SlotGrid = grid
        completer: QCompleter = QCompleter(grid.model(), self)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.setCompleter(completer)
        self.setPlaceholderText("Search slots…")
        self.setClearButtonEnabled(True)
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.completer().activated[str].connect(self._on_completer_activated)
        self.returnPressed.connect(self._on_search_return_pressed)

    def _on_completer_activated(self, text: str) -> None:
        matches: list[QModelIndex] = self.grid.model().match(
            self.grid.model().index(0, 0), Qt.ItemDataRole.DisplayRole, text, 1, Qt.MatchFlag.MatchExactly)
        if matches and self.grid.isEnabled():
            self.grid.setCurrentIndex(matches[0])
            call_later(0, self, self._clear_search)

    def _on_search_return_pressed(self) -> None:
        self.completer().setCompletionPrefix(self.text())
        if self.text() and self.completer().completionCount():
            self._on_completer_activated(self.completer().currentCompletion())

    def _clear_search(self) -> None:
        self.clear()
