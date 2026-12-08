"""Incremental object tree. Edits touch only the supplied object ids.

While the tab is hidden (another tab, Legacy) it only records what changed
and catches up once when shown."""
from collections.abc import Mapping
from typing import TYPE_CHECKING

from PySide6.QtCore import QItemSelectionModel, QSortFilterProxyModel, Qt
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QHeaderView, QLineEdit, QTreeView, QVBoxLayout, QWidget

from ... import object_layers
from ...controllers.object_layers import ObjectLayersController
from ...model import ObjectInfo
from ..bindings import Binder
from ..object_layers_list import layer_swatch, shows_swatch
from ..theme.tokens import OUTLINER_INDENTATION_PX, OUTLINER_LAYER_CAP_PX

if TYPE_CHECKING:
    from ...document import MapDocument
    from ...sidecar import Sidecar
    from ..main_window import MainWindow

ALL_LAYERS = "All layers"
NO_LAYER = "No layer"
LAYER_COLUMN = 1
OUTLINER_COLUMNS = ("Name", "Layer")
POSITION_TOOLTIP_DECIMAL_PLACES = 2
BranchPath = tuple[str | None | tuple[str, int], ...]


class _LayerProxy(QSortFilterProxyModel):
    """Show layer matches in either the hierarchy or the flat results."""

    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.layer = ALL_LAYERS

    def refilter(self, layer=None):
        """Filter again, with ``layer`` when given (Qt 6.9 replaced
        invalidateFilter with begin/endFilterChange)."""
        begin = getattr(self, "beginFilterChange", None)
        if begin is not None:
            begin()
        if layer is not None:
            self.layer = layer
        if begin is not None:
            self.endFilterChange()
        else:
            self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        if self.layer in ("", ALL_LAYERS):
            return super().filterAcceptsRow(row, parent)
        oid = self.sourceModel().index(row, 0, parent).data(Qt.UserRole)
        if not isinstance(oid, int):
            return False
        obj = self.tab.controller._roster.get(oid)
        layers = self.tab.window.controllers.object_layers
        return (obj is not None and layers.matches(self.layer, oid, obj.type_crc)
                and super().filterAcceptsRow(row, parent))


class OutlinerTab(QWidget):
    """Share incremental object rows between the hierarchy and flat search results."""

    def __init__(self, window: "MainWindow", binder: Binder, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.window, self.controller = window, window.controllers.objects
        self.scope = binder.scope(self)
        self.document: MapDocument | None = None
        self.rows: dict[int, QStandardItem] = {}
        self.groups: dict[BranchPath, QStandardItem] = {}
        self.paths: dict[int, BranchPath] = {}
        self.counts: dict[BranchPath, int] = {}
        self._membership_sidecar: Sidecar | None = None
        self._automatic_layers: Mapping[int, str] | None = None
        self._query: str = ""
        self._search_model: QStandardItemModel | None = None
        self._search_rows: dict[int, QStandardItem] = {}
        self._expanded_paths: set[BranchPath] = set()
        self._syncing = False
        self._selected_ids = set()
        self._hidden = frozenset()
        self._locked = frozenset()
        self._stale_rebuild = True
        self._stale_ids = set()
        self._stale_all = self._stale_hidden = self._stale_selection = False
        layout = QVBoxLayout(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search objects…")
        # The layer filter (X5): view state, not persisted. Built at the
        # tab's first show: hidden, a combo and its popup would still be
        # walked and re-polished by every theme switch (D10).
        self.layer_filter = None
        self.tree = QTreeView(self)
        self.tree.setIndentation(OUTLINER_INDENTATION_PX)
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.model = QStandardItemModel(self)
        self.model.setHorizontalHeaderLabels(OUTLINER_COLUMNS)
        self.proxy = _LayerProxy(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setRecursiveFilteringEnabled(True)
        self.proxy.setAutoAcceptChildRows(True)
        self.tree.setModel(self.proxy)
        self._fit_columns()
        self.search.textChanged.connect(self.filter_rows)
        self.tree.selectionModel().selectionChanged.connect(self.select_rows)
        self.tree.doubleClicked.connect(self.centre_object)
        # The object menu (X3): Select by, Replace type, Drop and Raise.
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.context_menu)
        layout.addWidget(self.search)
        layout.addWidget(self.tree)
        self.scope._links.connect(self.controller.objects_changed, self.objects_changed)
        self.scope._links.connect(self.controller.hidden_changed, self.hidden_changed)
        self.scope._links.connect(self.controller.locked_changed, self.locked_changed)
        self.scope._links.connect(window.controllers.object_layers.changed, self.layers_changed)
        self.scope._links.connect(window.session.document_replaced, self.document_replaced)
        self.scope._links.connect(window.session.document_edited, self._on_session_document_edited)
        self.scope._links.connect(window.session.selection_changed, self.sync_selection)
        self.scope._links.connect(self.controller.availability_changed, self.catalogue_changed)
        self._catalogue_signature = self.catalogue_signature()

    def _fit_columns(self) -> None:
        header: QHeaderView = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(LAYER_COLUMN, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(LAYER_COLUMN, OUTLINER_LAYER_CAP_PX)

    def catalogue_signature(self):
        provider = self.controller.provider
        return id(provider), id(getattr(provider, "names", None)), id(getattr(provider, "xml", None))

    def catalogue_changed(self):
        signature = self.catalogue_signature()
        if signature != self._catalogue_signature:
            self._catalogue_signature = signature
            if not self.isVisible():
                self._stale_all = True
                return
            self.objects_changed(tuple(self.rows))

    def document_replaced(self, kind, document):
        if kind == "map" and document is not self.document:
            self._replaced()

    def _replaced(self):
        self._stale_rebuild = True
        if not self.isVisible():
            return
        if self.window.session.map_document is None:
            # Opening a map first detaches the old one; empty the tree without
            # a rebuild, so the new map is the only one built.
            self._reset(None)
            self._stale_rebuild = False
        else:
            self.rebuild()

    def _rebuild_pending(self):
        return self._stale_rebuild or self.window.session.map_document is not self.document

    def showEvent(self, event):
        super().showEvent(event)
        self._ensure_layer_filter()
        self.flush()

    def _ensure_layer_filter(self):
        if self.layer_filter is not None:
            return
        from ..theme import apply_theme
        combo = self.layer_filter = QComboBox(self)
        combo.setObjectName("outlinerLayerFilter")
        combo.setToolTip("Show the objects of one layer")
        combo.addItem(ALL_LAYERS)
        combo.currentIndexChanged.connect(self._layer_filter_changed)
        self.layout().insertWidget(1, combo)
        apply_theme(combo)        # under the themed tab: inherits its sheet

    def flush(self) -> None:
        """Apply everything recorded while hidden; a replaced map rebuilds."""
        if self._rebuild_pending():
            self.rebuild()
            return
        ids, self._stale_ids = self._stale_ids, set()
        if self._stale_all:
            ids.update(self.rows)
            # Every row is refreshed from the controller below: the lock
            # state it compares later changes against is the live one.
            self._locked = self.controller.locked_ids()
        self._stale_all = False
        self._sync_layer_changes()
        if ids:
            self.objects_changed(tuple(ids))
        self.locked_changed(self.controller.locked_ids())
        if self._stale_hidden:
            self._stale_hidden = False
            self.hidden_changed(self.controller.hidden_ids())
        if self._stale_selection:
            self.sync_selection()

    def _reset(self, document: "MapDocument | None") -> None:
        self._stale_all = self._stale_hidden = False
        self._stale_ids.clear()
        self.document = document
        self._membership_sidecar = document.sidecar if document is not None else None
        self._automatic_layers = document.automatic_layers if document is not None else None
        self.model.setRowCount(0)
        if self._search_model is not None:
            self._search_model.setRowCount(0)
            self._search_rows.clear()
            self._expanded_paths.clear()
        self.rows, self.groups, self.paths, self.counts = {}, {}, {}, {}
        self._selected_ids.clear()

    def rebuild(self):
        self._stale_rebuild = False
        self._syncing = True
        self._reset(self.window.session.map_document)
        for obj in getattr(self.document, "objects", ()):
            self.update_object(obj.objectid)
        self._hidden = self.controller.hidden_ids()
        self._locked = self.controller.locked_ids()
        self._syncing = False
        self._sync_layer_filter()
        self.sync_selection()

    @staticmethod
    def _branch_name(key: str | None | tuple[str, int]) -> str:
        if isinstance(key, tuple):
            return key[0]
        return NO_LAYER if key is None else key

    def _group(self, path: BranchPath) -> QStandardItem:
        if path not in self.groups:
            parent = self._group(path[:-1]) if len(path) > 1 else self.model.invisibleRootItem()
            item = QStandardItem(self._branch_name(path[-1]))
            item.setEditable(False)
            item.setSelectable(False)
            item.setToolTip(" / ".join(self._branch_name(key) for key in path))
            parent.appendRow(item)
            self.groups[path], self.counts[path] = item, 0
        return self.groups[path]

    def _change_counts(self, path: BranchPath, delta: int) -> None:
        for size in range(1, len(path)+1):
            key = path[:size]
            self.counts[key] += delta
            self.groups[key].setText(f"{self._branch_name(key[-1])} ({self.counts[key]})")

    def _remove(self, oid):
        item = self.rows.pop(oid)
        path = self.paths.pop(oid)
        item.parent().removeRow(item.row())
        self._change_counts(path, -1)
        for size in range(len(path), 0, -1):
            key = path[:size]
            if self.counts[key]:
                break
            group = self.groups.pop(key)
            parent = group.parent() or self.model.invisibleRootItem()
            parent.removeRow(group.row())
            del self.counts[key]
        self._selected_ids.discard(oid)

    def update_object(self, oid: int) -> None:
        obj = self.controller._roster.get(oid)
        if obj is None:
            if oid in self.rows:
                self._remove(oid)
            self._remove_search_row(oid)
            return
        provider = self.controller.provider
        name = getattr(provider, "names", {}).get(obj.type_crc, f"0x{obj.type_crc:08X}")
        from ...templates import TemplateChoice
        category = provider.category(TemplateChoice(name, "map", obj.type_crc)) if provider else "Unknown"
        catalogue = getattr(provider, "xml", None)
        factions = catalogue.factions if catalogue else ()
        owner = (factions[obj.owner] if obj.owner is not None and 0 <= obj.owner < len(factions)
                 else f"Owner {obj.owner}" if obj.owner is not None else "No owner")
        assert self.document is not None, "Outliner rows belong to an open map"
        sidecar: Sidecar = self.document.sidecar
        layer_name: str | None = object_layers.layer_name_of(sidecar, oid)
        group: object_layers.Group | None = object_layers.group_of(sidecar, oid)
        # A split group appears under each member's actual layer. The first id distinguishes names that repeat.
        # Ungrouped objects nest by type name (and category under No layer, which holds most of a map) so a
        # large map's branches stay short.
        tail: BranchPath
        if group is not None:
            tail = ((group.name, group.members[0]),)
        elif layer_name is None:
            tail = (self.document.category_of_type(obj.type_crc), name)
        else:
            tail = (name,)
        path: BranchPath = (layer_name, *tail)
        if oid in self.rows and self.paths[oid] != path:
            self._remove(oid)
        if oid not in self.rows:
            item = QStandardItem()
            item.setEditable(False)
            item.setData(oid, Qt.UserRole)
            layer = QStandardItem()
            layer.setEditable(False)
            self._group(path).appendRow([item, layer])
            self.rows[oid], self.paths[oid] = item, path
            self._change_counts(path, 1)
        item = self.rows[oid]
        coordinates: str = ", ".join(f"{axis} {value:.{POSITION_TOOLTIP_DECIMAL_PLACES}f}"
                                     for axis, value in zip("XYZ", obj.position))
        item.setText(f"{name} · {oid}")
        branches: str = " / ".join(self._branch_name(key) for key in path)
        item.setToolTip(f"{owner} / {category} / {name} / {oid}\n{coordinates}\n{branches}")
        if self._query:
            self._sync_search_row(oid)
        self._set_layer_cell(oid, obj)
        self._set_visibility(oid)

    @staticmethod
    def _layer_item(item: QStandardItem) -> QStandardItem:
        return item.model().itemFromIndex(item.index().siblingAtColumn(LAYER_COLUMN))

    def _shown_rows(self) -> dict[int, QStandardItem]:
        return self._search_rows if self._query else self.rows

    def _all_row_items(self, object_id: int) -> tuple[QStandardItem, ...]:
        source: QStandardItem = self.rows[object_id]
        result: QStandardItem | None = self._search_rows.get(object_id)
        return (source,) if result is None else (source, result)

    def _set_layer_cell(self, oid: int, obj: ObjectInfo) -> None:
        layers = self.window.controllers.object_layers
        text = layers.layer_text(oid, obj.type_crc)
        swatch = layer_swatch(layers.layer_colour(oid, obj.type_crc))
        for item in self._all_row_items(oid):
            cell: QStandardItem = self._layer_item(item)
            if not shows_swatch(cell.data(Qt.ItemDataRole.DecorationRole), swatch):
                cell.setData(swatch, Qt.ItemDataRole.DecorationRole)
            if cell.text() != text:
                cell.setText(text)
                cell.setToolTip(text)

    def _set_visibility(self, oid: int) -> None:
        visible: bool = self.controller.visible(oid)
        pickable: bool = visible and self.controller.pickable(oid)
        for item in self._all_row_items(oid):
            item.setEnabled(visible)
            item.setSelectable(pickable)
            cell: QStandardItem = self._layer_item(item)
            cell.setEnabled(visible)
            cell.setSelectable(pickable)

    def _is_deferred(self) -> bool:
        # A hidden tab or a pending rebuild catches up in flush().
        return self._rebuild_pending() or not self.isVisible()

    def locked_changed(self, ids: frozenset[int]) -> None:
        if ids == self._locked or self._is_deferred():
            return
        self._syncing = True
        for oid in self._locked ^ ids:
            placed: ObjectInfo | None = self.controller._roster.get(oid)
            if oid in self.rows and placed is not None:
                self._set_visibility(oid)
                self._set_layer_cell(oid, placed)
        self._locked = ids
        self._syncing = False

    def _on_session_document_edited(self, kind: str, document: "MapDocument") -> None:
        is_membership_edit: bool = (kind == "map" and document is self.document
                                    and document.sidecar is not self._membership_sidecar)
        if is_membership_edit:
            self.layers_changed("rows")

    def layers_changed(self, name: str) -> None:
        if name != "rows" or self._is_deferred():
            return
        self._sync_layer_changes()

    def _sync_layer_changes(self) -> None:
        self._sync_layer_filter()
        if self.document is None:
            return
        before: Sidecar | None = self._membership_sidecar
        assert before is not None, "The Outliner snapshots memberships when it builds the map"
        now: Sidecar = self.document.sidecar
        self._membership_sidecar = now
        previous_categories: Mapping[int, str] | None = self._automatic_layers
        self._automatic_layers = self.document.automatic_layers
        categories_changed: bool = not ObjectLayersController.same_categories(previous_categories,
                                                                               self._automatic_layers)
        ids: set[int] = set(self.rows) if categories_changed else self._changed_members(before, now)
        if ids:
            self.objects_changed(tuple(oid for oid in ids if oid in self.rows))
        if categories_changed and self.proxy.layer != ALL_LAYERS:
            self.proxy.refilter()

    @staticmethod
    def _changed_members(before: "Sidecar", now: "Sidecar") -> set[int]:
        # Immutable sidecar items are shared by edits. Only changed items contribute candidate ids.
        changed: set[int] = set()
        if before.groups is not now.groups:
            changed_groups: set[int] = {id(group) for group in before.groups} ^ {id(group) for group in now.groups}
            for group in (*before.groups, *now.groups):
                if id(group) in changed_groups:
                    changed.update(group.members)
        if before.layers is not now.layers:
            old_layers: dict[str, object_layers.UserLayer] = {layer.name: layer for layer in before.layers}
            new_layers: dict[str, object_layers.UserLayer] = {layer.name: layer for layer in now.layers}
            for name in old_layers.keys() | new_layers.keys():
                old_layer: object_layers.UserLayer | None = old_layers.get(name)
                new_layer: object_layers.UserLayer | None = new_layers.get(name)
                if old_layer is new_layer:
                    continue
                old_ids: tuple[int, ...] = () if old_layer is None else old_layer.members
                new_ids: tuple[int, ...] = () if new_layer is None else new_layer.members
                if old_layer is None or new_layer is None or old_layer.colour != new_layer.colour:
                    changed.update(old_ids)
                    changed.update(new_ids)
                elif old_ids is not new_ids:
                    changed.update(set(old_ids).symmetric_difference(new_ids))
        return changed

    def _sync_layer_filter(self):
        combo = self.layer_filter
        if combo is None:           # not shown yet: built and filled at the first show
            return
        names = self.window.controllers.object_layers.filter_names()
        if [combo.itemText(i) for i in range(combo.count())] == names:
            return
        current = combo.currentText()
        blocked = combo.blockSignals(True)
        combo.clear()
        combo.addItems(names)
        combo.setCurrentIndex(max(0, combo.findText(current)))
        combo.blockSignals(blocked)
        if combo.currentText() != self.proxy.layer:
            self._layer_filter_changed()

    def _layer_filter_changed(self, *_):
        self._syncing = True
        try:
            self.proxy.refilter(self.layer_filter.currentText() or ALL_LAYERS)
            self._selected_ids = set(self._tree_selection())
        finally:
            self._syncing = False
        self.sync_selection()

    def objects_changed(self, ids):
        if self._rebuild_pending():
            self._replaced()
            return
        if not self.isVisible():
            self._stale_ids.update(ids)
            return
        self._syncing = True
        try:
            for oid in ids:
                self.update_object(oid)
        finally:
            self._syncing = False
        self.sync_selection()

    def hidden_changed(self, ids):
        if self._rebuild_pending():
            return
        if not self.isVisible():
            self._stale_hidden = True
            return
        self._syncing = True
        for oid in self._hidden ^ ids:
            if oid in self.rows:
                self._set_visibility(oid)
        self._hidden = ids
        self._syncing = False
        self.sync_selection()

    def _tree_selection(self):
        """The object ids of the selected rows, in selection order (a row
        counts when its first cell is selected: the Layer column is a cell
        of the same row)."""
        found = (i.data(Qt.UserRole) for i in self.tree.selectionModel().selectedIndexes() if i.column() == 0)
        return dict.fromkeys(oid for oid in found if isinstance(oid, int))

    def select_rows(self, *_):
        if self._syncing:
            return
        ids = list(self._tree_selection())
        self.controller.select(oid for oid in ids if oid in self.rows and self.controller.visible(oid))

    def filter_rows(self, query: str) -> None:
        folded: str = query.strip().casefold()
        if folded == self._query:
            return
        self._syncing = True
        try:
            was_searching: bool = bool(self._query)
            self._query = folded
            if folded:
                self._show_search_results(was_searching=was_searching)
            else:
                self._restore_hierarchy()
            self._selected_ids = set(self._tree_selection())
        finally:
            self._syncing = False
        self.sync_selection()

    def _show_search_results(self, *, was_searching: bool) -> None:
        if not was_searching:
            self._expanded_paths = {path for path, group in self.groups.items()
                                    if self.tree.isExpanded(self.proxy.mapFromSource(group.index()))}
        if self._search_model is None:
            self._search_model = QStandardItemModel(self)
            self._search_model.setHorizontalHeaderLabels(OUTLINER_COLUMNS)
        for object_id in self.rows:
            self._sync_search_row(object_id)
        if not was_searching:
            self.proxy.setSourceModel(self._search_model)
            self.tree.setRootIsDecorated(False)
            self._fit_columns()

    def _restore_hierarchy(self) -> None:
        assert self._search_model is not None, "Clearing a search requires a flat results model"
        self.proxy.setSourceModel(self.model)
        self.tree.setRootIsDecorated(True)
        self._fit_columns()
        for path in self._expanded_paths:
            group: QStandardItem | None = self.groups.get(path)
            if group is not None:
                self.tree.setExpanded(self.proxy.mapFromSource(group.index()), True)
        self._expanded_paths.clear()
        self._search_model.setRowCount(0)
        self._search_rows.clear()

    def _sync_search_row(self, oid: int) -> None:
        source: QStandardItem = self.rows[oid]
        tooltip: str = source.toolTip()
        if self._query not in tooltip.casefold():
            self._remove_search_row(oid)
            return
        result: QStandardItem | None = self._search_rows.get(oid)
        if result is None:
            result = source.clone()
            self._search_model.appendRow([result, self._layer_item(source).clone()])
            self._search_rows[oid] = result
            self._selected_ids.discard(oid)
        name: str = source.text()
        if result.text() != name:
            result.setText(name)
        if result.toolTip() != tooltip:
            result.setToolTip(tooltip)

    def _remove_search_row(self, oid: int) -> None:
        result: QStandardItem | None = self._search_rows.pop(oid, None)
        if result is not None:
            self._search_model.removeRow(result.row())

    def sync_selection(self, *_):
        if self._rebuild_pending():
            return
        if not self.isVisible():
            self._stale_selection = True
            return
        self._stale_selection = False
        ids = set(self.controller.selected_ids())
        self._syncing = True
        try:
            shown_rows: dict[int, QStandardItem] = self._shown_rows()
            for oid in self._selected_ids ^ ids:
                item = shown_rows.get(oid)
                if item is not None:
                    index = self.proxy.mapFromSource(item.index())
                    flag = QItemSelectionModel.Select if oid in ids else QItemSelectionModel.Deselect
                    self.tree.selectionModel().select(index, flag | QItemSelectionModel.Rows)
            self._selected_ids = ids
        finally:
            self._syncing = False

    def context_menu(self, pos):
        from ..object_menu import show_object_menu
        index = self.tree.indexAt(pos)
        objectid = index.data(Qt.UserRole) if index.isValid() else None
        show_object_menu(self.window, self.tree, objectid if isinstance(objectid, int) else None,
                         self.tree.viewport().mapToGlobal(pos))

    def centre_object(self, index):
        obj = self.controller._roster.get(index.data(Qt.UserRole))
        if obj is not None and self.controller.visible(obj.objectid):
            self.window.controllers.camera.centre_on(*obj.position[:2])
