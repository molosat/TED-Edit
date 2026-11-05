"""Delta-synced views and chrome against a forced full resync (RT2).

``state(window)`` records what a user can see or reach: the 2D markers,
feature items and raster, the Objects dock rows, every input widget and
action, the controllers' settings, availability and command states, the
Objects controller's roster-derived state and the substitute 3D view's
model. ``full_resync(window)`` rebuilds all of it from the document the
way opening the map does. After an edit the two must agree.
"""

from contextlib import contextmanager

import numpy as np
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QLabel, QLineEdit,
                               QWidget)

from tededit.ui.map_view import ObjectMarker
from tededit.ui.timers import call_later


def settle(window, app=None):
    """Run the posted work an event-loop turn would (the chrome timer)."""
    app = app or QApplication.instance()
    for _ in range(3):
        app.processEvents()
    window.flush_chrome()
    app.processEvents()
    # A hidden page's settings editor refreshes at idle after a burst of
    # edits (EnvironmentEditor._stale): the turn a user's pause gives it.
    for editor in _environment_editors(window):
        if getattr(editor, "_stale", False):
            editor.refresh(force=True)
    app.processEvents()
    # Rebuilt panels delete their old widgets later.
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _environment_editors(window):
    from tededit.ui.settings_dock import EnvironmentEditor
    return [editor for editor in window.findChildren(EnvironmentEditor) if shiboken6.isValid(editor)]


def _round(values, places=4):
    return tuple(round(float(v), places) for v in values)


def view_state(view):
    markers = []
    for row, marker in enumerate(view.markers):
        obj = marker.data(1)
        markers.append((row, marker.data(0), obj.objectid, obj, _round((marker.pos().x(), marker.pos().y())),
                        marker.isSelected(), marker.isVisible(), round(marker.opacity(), 4), marker.zValue(),
                        marker.toolTip(), marker.pen().widthF(), marker.brush().color().name()))
    in_scene = sum(isinstance(item, ObjectMarker) for item in view.scene().items())
    features = {}
    for family, items in view.feature_items.items():
        rows = []
        for item in items:
            rect = item.boundingRect()
            pen = getattr(item, "pen", None)
            brush = getattr(item, "brush", None)
            rows.append((type(item).__name__, item.data(2), item.data(3), _round((item.pos().x(), item.pos().y())),
                         round(item.zValue(), 6), item.isVisible(), round(item.opacity(), 4),
                         _round((rect.x(), rect.y(), rect.width(), rect.height()), 3), item.toolTip(),
                         pen().widthF() if pen else None, brush().color().name() if brush else None,
                         round(item.rotation(), 4)))
        features[family] = rows
    # Feature items in the scene that no family lists (a partial rebuild that
    # left an old item behind): none, as after a full rebuild.
    listed = {id(item) for items in view.feature_items.values() for item in items}
    strays = sum(1 for item in view.scene().items()
                 if isinstance(item.data(2), tuple) and item.data(2)[:1] in [(f,) for f in view.feature_items]
                 and id(item) not in listed)
    raster = None
    if view._raster is not None and not view._raster.pixmap().isNull():
        image = view._raster.pixmap().toImage()
        raster = (image.width(), image.height(), bytes(image.constBits()))
    return dict(markers=markers, markers_in_scene=in_scene, features=features, feature_strays=strays, raster=raster,
                zone_owners=dict(view._zone_owners), selected=frozenset(view.selected_ids()))


def dock_state(dock):
    if dock is None:
        return None
    table = dock.table
    rows = {}
    for row in range(table.rowCount()):
        cells = tuple(table.item(row, column).text() if table.item(row, column) else None
                      for column in range(table.columnCount()))
        objectid = table.item(row, 0).data(0x0100)
        tip = table.item(row, 1).toolTip() if table.item(row, 1) else None
        rows.setdefault(objectid, []).append((cells, tip, table.isRowHidden(row)))
    selected = sorted(table.item(index.row(), 0).data(0x0100) for index in table.selectionModel().selectedRows())
    ids = [table.item(row, 0).data(0x0100) for row in range(table.rowCount())]
    return dict(rows={k: sorted(v) for k, v in rows.items()}, selected=selected, count=table.rowCount(),
                row_ids_match=ids == list(getattr(dock, "_row_ids", ids)))


def _widget_value(widget):
    if isinstance(widget, QLineEdit):
        return widget.text()
    if isinstance(widget, QAbstractSpinBox):
        return widget.text()
    if isinstance(widget, QComboBox):
        return (widget.currentIndex(), widget.currentText(), tuple(widget.itemText(i) for i in range(widget.count())))
    if isinstance(widget, QAbstractButton):
        return (widget.text(), widget.isChecked())
    if isinstance(widget, QLabel):
        return widget.text()
    return NotImplemented


# Status readouts the 3D view's render poll writes on its own clock, and
# Legacy's status panes that show transient text (a held status message, the
# pointer readout), which Modern keeps in QStatusBar's message, outside this walk.
VOLATILE = {"renderStatus", "classicStatsPane", "classicMousePane", "classicHitPane", "classicContextPane",
            "classicShiftPane", "classicCtrlPane", "classicCapsPane", "classicNumPane", "classicScrollPane"}


def widgets_state(root):
    rows = []
    for widget in (root, *root.findChildren(QWidget)):
        if not shiboken6.isValid(widget) or widget.objectName() in VOLATILE:
            continue
        value = _widget_value(widget)
        if value is NotImplemented:
            continue
        rows.append((type(widget).__name__, widget.objectName(), value, widget.isEnabled(),
                     widget.isVisibleTo(root), widget.toolTip()))
    return sorted(rows, key=repr)


def actions_state(window):
    rows = []
    for action in window.findChildren(QAction):
        if not shiboken6.isValid(action):
            continue
        rows.append((action.text(), action.isEnabled(), action.isChecked(), action.isVisible(), action.toolTip()))
    return sorted(rows, key=repr)


def controllers_state(window):
    hub = window.controllers
    rows = {}
    for controller in hub.all():
        values = {}
        for name in controller._settings:
            try:
                value = controller.get(name)
            except Exception as exc:          # a record read that fails is part of the state
                value = ("error", str(exc))
            values[name] = (repr(value), repr(controller.applicability(name)))
        commands = {command.id: repr(command.state(controller)) for command in controller.COMMANDS}
        rows[controller.id] = (values, commands)
    objects = hub.objects
    rows["objects.roster"] = (dict(objects._roster), dict(objects._hover_ordinals), objects._hidden,
                              objects._map_types, tuple(window.session.selection))
    return rows


PLANES = ("heights", "light", "layers", "passability")


def model_state(model):
    """A MapModel's objects, features and planes (bytes), for comparison."""
    if model is None:
        return None
    planes = {name: None if getattr(model, name, None) is None else np.asarray(getattr(model, name)).tobytes()
              for name in PLANES}
    return dict(objects=tuple(model.objects), decals=model.decals, tracks=model.tracks, zones=model.zones,
                layer_names=tuple(model.layer_names or ()), **planes)


def terrain_state(window):
    """What the (substitute) 3D view was last given; None without a 3D view."""
    view = window.terrain_view
    return model_state(getattr(view, "model", None)) if view is not None else None


def verification_state(window):
    """RT3's state for the pair shown and both shells' Unverified indicators."""
    modern = getattr(window.shell, "verification_button", None)
    return (getattr(window.document, "verification", None), getattr(window.document, "verification_error", None),
            not window.verification_status.isHidden(), None if modern is None else not modern.isHidden())


def _asset_browsers(window):
    from tededit.ui.asset_browser import AssetBrowser
    return [browser for browser in window.findChildren(AssetBrowser) if shiboken6.isValid(browser)]


def _image_source(browser, card):
    """Where a card's image is read from: its thumbnail path (type cards),
    the game's textures (texture cards) or the controllers' feature state
    (decal and track cards: the browser's feature generation)."""
    if card.feature is not None:
        return ("feature", browser._feature_generation, card.feature)
    if card.chip == "Textures":
        game = browser.window.game_data
        return ("texture", None if game is None else id(game), browser.texture_sources is not None, card.name)
    return ("path", card.path)


def asset_state(window):
    """Each asset browser's cards (every field, in order), each card's image
    source, failure and loading state, its key index, the rows its filter
    shows and the current card (RT8: incremental card updates). A held image
    or a pending load must belong to a shown card under the key it was made
    with (a reused card must hold nothing a full refresh would not give it)."""
    from PySide6.QtCore import Qt
    from tededit.ui.asset_browser import _card_fields
    out = []
    for browser in _asset_browsers(window):
        model, proxy = browser.model, browser.proxy
        shown = [proxy.index(row, 0).data(Qt.UserRole) for row in range(proxy.rowCount())]
        current = browser.view.currentIndex().data(Qt.UserRole)
        live = {id(card): card for card in model.cards}
        stale_images = [key for key in model.images
                        if key[0] not in live or live[key[0]].path != key[1]]
        stale_loading = [(card.name, card.kind) for card in model.loading if live.get(id(card)) is not card]
        out.append(dict(cards=[_card_fields(card) for card in model.cards], rows=dict(model.rows),
                        images=[(_image_source(browser, card), card.failure, card in model.loading)
                                for card in model.cards],
                        stale_images=stale_images, stale_loading=stale_loading,
                        rows_match=all(model.cards[row].name == key[0] and model.cards[row].kind == key[1]
                                       for key, row in model.rows.items()),
                        shown=[(card.name, card.kind) for card in shown],
                        current=None if current is None else (current.name, current.kind),
                        dirty=browser._catalogue_dirty))
    return out


def placement_state(window):
    """The Legacy placement list's rows with their enabled state and reason."""
    dock = getattr(window, "placement_dock", None)
    if dock is None or not shiboken6.isValid(dock):
        return None
    combo = dock.types
    items = combo.model()
    return (tuple((combo.itemText(i), repr(combo.itemData(i)), items.item(i).isEnabled(), items.item(i).toolTip())
                  for i in range(combo.count())), combo.currentIndex(), dock.notice.text())


def state(window):
    return dict(view=view_state(window.view), dock=dock_state(window.objects_dock),
                assets=asset_state(window), placement=placement_state(window),
                verification=verification_state(window),
                widgets=widgets_state(window), actions=actions_state(window),
                controllers=controllers_state(window), title=window.windowTitle(),
                rasters={k: v.tobytes() for k, v in window._rasters.items()},
                model=model_state(window.model), terrain=terrain_state(window))


def full_resync(window):
    """Rebuild the views, docks, rasters, controllers and chrome from the
    document, as opening the map does, keeping the selection and the tool."""
    doc = window.document
    view = window.view
    zone_mode, zone_index = view.zone_mode, view.zone_index
    selection = tuple(window.session.selection)
    model = doc.to_model()
    window.model = model
    view.show_model(model)
    view.zone_mode, view.zone_index = zone_mode, zone_index
    view.set_type_names(window.type_names)
    view.set_hidden_objects(view.hidden_objects)
    window._rasters, window._elevation_limits = {}, None
    window._render_rasters()
    window._configure_layers(model)
    window._configure_features(model, doc.editable)
    window.update_layers()
    if window.objects_dock is not None:
        window.objects_dock.configure(model)
    hub = window.controllers
    hub.objects._roster_document = None
    hub.objects.document_changed()
    hub._sync_feature_records(doc)
    hub.water._record_signature = None
    hub.water._document_changed()
    hub.environment.reload()
    for editor in _environment_editors(window):      # Legacy's dock and Modern's page
        editor.refresh(force=True)
    window._refresh_height_map()
    window._refresh_templates()
    for browser in _asset_browsers(window):
        if not browser._catalogue_dirty:  # a dirty (hidden) browser refreshes when shown
            browser._card_sources = None  # rebuild every card (the reset path)
            browser.refresh_catalogue()
    window.session.set_selection(selection)
    window._set_selection(selection)
    window._terrain_dirty = True
    if window.view_host.three_d_active():
        window._sync_terrain()
    window._sync_verification()
    window._update_actions()
    QApplication.instance().processEvents()
    window.flush_chrome()


def diff(a, b, path=""):
    """The first few differences between two state dicts (for messages)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=repr):
            if key not in a or key not in b:
                out.append(f"{path}/{key}: only in {'delta' if key in a else 'full'}")
            elif not _equal(a[key], b[key]):
                out.extend(diff(a[key], b[key], f"{path}/{key}"))
    elif isinstance(a, list) and isinstance(b, list) and len(a) != len(b) or path.endswith(("widgets", "actions")):
        from collections import Counter
        ca, cb = Counter(map(repr, a)), Counter(map(repr, b))
        only_a, only_b = list((ca - cb).elements()), list((cb - ca).elements())
        out.append(f"{path}: only in delta {_short(only_a)}; only in full {_short(only_b)}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            if not _equal(x, y):
                out.extend(diff(x, y, f"{path}[{i}]"))
    else:
        out.append(f"{path}: delta {_short(a)} != full {_short(b)}")
    return out[:12]


def _short(value):
    text = repr(value)
    return text if len(text) < 300 else text[:300] + "..."


def _equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return a == b


@contextmanager
def held_prebuild(window):
    """Keep the Modern right panel's idle prebuild from building a page.

    The prebuild builds a hidden page (the Environment page's camera.*
    spins) PREBUILD_DELAY_MS after the latest edit; on a slow step it fired
    between the delta snapshot and the full resync's, so only one side had
    the page. An active timer also stops a running chain's next step
    (RightPanel.prebuild), so a long interval holds both. On exit the timer
    gets its configured interval back: a pending prebuild restarts its quiet
    delay, as an edit does (start(msec) would replace the interval the
    panel's later start() calls use), and a held chain resumes."""
    from tededit.ui.shells.right_panel import RightPanel
    held = []
    try:
        for panel in window.findChildren(RightPanel):
            timer = panel._prebuild_timer
            # Recorded before the hold, so a failure on a later panel releases this one.
            held.append((panel, timer.interval(), timer.isActive()))
            timer.setInterval(24 * 3600 * 1000)
            timer.start()
        yield
    finally:
        for panel, interval, active in held:
            if not shiboken6.isValid(panel):
                continue
            timer = panel._prebuild_timer
            timer.setInterval(interval)
            if active:
                timer.start()
            else:
                timer.stop()
                call_later(0, panel, panel.prebuild)


def assert_equivalent(window, app=None, label=""):
    """The delta-synced state equals the state after a full resync."""
    settle(window, app)
    # Both snapshots see the same built pages.
    with held_prebuild(window):
        delta = state(window)
        full_resync(window)
        settle(window, app)
        reference = state(window)
    # The idle verifier may finish a pending check while the reference is
    # built (its worker runs during the resync's event-loop turns): each
    # side's indicators must match its own pair state, and both sides
    # must agree when the state did not move in between.
    problems = []
    for side, snapshot in (("delta", delta), ("full", reference)):
        verified, _error, legacy, modern = snapshot.pop("verification")
        shown = verified == "failed"
        if legacy != shown or modern not in (None, shown):
            problems.append(f"{side}: Unverified indicator {legacy}/{modern} for a {verified!r} pair")
        snapshot["verification"] = (verified, _error, legacy, modern)
    if delta["verification"][0] != reference["verification"][0]:
        delta = dict(delta, verification=reference["verification"])
    problems += diff(delta, reference)
    # Both sides share the select code: check the selection against the session too.
    selection = frozenset(window.session.selection)
    if delta["view"]["selected"] != selection:
        problems.append(f"view selection {sorted(delta['view']['selected'])} != session {sorted(selection)}")
    if delta["dock"] is not None and frozenset(delta["dock"]["selected"]) != selection:
        problems.append(f"dock selection {delta['dock']['selected']} != session {sorted(selection)}")
    assert not problems, f"{label}: delta sync differs from a full resync:\n" + "\n".join(problems)
    # The document itself is what both show.
    doc = window.document
    assert model_state(window.model) == model_state(doc.to_model()), label
    if reference["terrain"] is not None and window.view_host.three_d_active():
        assert reference["terrain"] == model_state(doc.to_model()), label
    return reference
