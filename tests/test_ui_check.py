"""The Check panel in both shells (Phase 7 W6, verification criteria): F7 runs Check map
one rule per idle turn, the findings list sorted errors first, a click
selects and centres, a re-run replaces the list, and the option
check_on_save (off by default) runs it after each save."""
import os
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QEventLoop, QTimer, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog

from tededit import lint
from tededit.brushes import Brush, raise_height
from tededit.controllers.gameplay import CHECK_SETTLING, MAX_CHECK_RESTARTS, MAX_SETTLE_TURNS
from tededit.preview import preview_path
from tededit.ui.check_panel import STALE_LINE, CheckDock, CheckPanel
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import catalogue, gameplay_map, record
from test_ui_interface_switch import switch

OBJECTS = (
    lambda: record(1, "Team_00_Base_Position_Marker", (100, 100, 0), owner=0),
    lambda: record(2, "Team_02_Base_Position_Marker", (500, 500, 0), owner=1),        # C5: Team_01 missing
    lambda: record(3, "Skirmish_Build_Pad", (300, 300, 0), owner=7, pad=True),        # C4: past the factions
    lambda: record(4, "Prop_Rock", (5, 300, 0)),                                      # C1: outside the bounds
    lambda: record(5, "Prop_Rock", (300, 100, 70)),                                   # C2: floating (info)
)


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


def run_until(condition, timeout=10000):
    loop, timer, deadline = QEventLoop(), QTimer(), QTimer()
    timer.timeout.connect(lambda: condition() and loop.quit())
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    timer.start(10)
    deadline.start(timeout)
    loop.exec()
    timer.stop()
    deadline.stop()
    assert condition(), "timed out"


def open_check(window, app, document, shell):
    window.show_document(document)
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    return panel_of(window)


def panel_of(window):
    if window.shell.name == "modern":
        return window.shell.right_panel.check
    return window.check_dock.panel


def panel_shown(window):
    if window.shell.name == "modern":
        right = window.shell.right_panel
        return right.tabs.currentWidget() is right.check and right.check.isVisible()
    return window.check_dock.isVisible()


@pytest.fixture
def check_window(make_window, app, shell):
    window = make_window()
    panel = open_check(window, app, gameplay_map([make() for make in OBJECTS], num_players=2), shell)
    return window, panel


def run_check(window, how="command"):
    controller = window.controllers.gameplay
    if how == "key":
        window.activateWindow()
        QTest.keyClick(window, Qt.Key_F7)
    else:
        window.command_actions["map.check"].trigger()
    run_until(lambda: controller.check_state in ("done", "failed"))
    assert controller.check_state == "done", controller.check_message
    return controller.findings


def test_f7_runs_and_lists_findings(check_window, app):
    window, panel = check_window
    hub = window.controllers
    assert ("map.check", "global") in hub.registry.bindings()["F7"] and len(hub.registry.bindings()["F7"]) == 1
    assert hub.registry.conflicts() == []
    assert QKeySequence("F7") in window.command_actions["map.check"].shortcuts()
    tools = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Tools")
    if window.shell.name == "legacy":
        tools = window.shell.classic_menus.ted_edit_menus["tools"]
    assert window.check_map_action in tools.actions()
    assert not panel_shown(window)
    controller = hub.gameplay
    window.command_actions["map.check"].trigger()
    # Nothing ran yet: one rule per idle turn after the command returns.
    assert controller.check_state == "running" and controller.findings is None
    assert panel_shown(window)                     # the command shows the panel
    run_until(lambda: controller.check_state == "done")
    rules = {f.rule for f in controller.findings}
    assert {"C1", "C2", "C4", "C5"} <= rules
    rows = panel.finding_rows()
    assert len(rows) == len(controller.findings)
    assert ("Error", "C4") == rows[0][:2]
    assert any(r[1] == "C1" and "Object 4" in r[2] for r in rows)
    assert lint.summary(controller.findings) in panel.status.text()
    assert {"map.check", "gameplay.check_on_save", "gameplay.check_buried_tolerance"} <= window.shell.reachable()
    # The key itself runs it again.
    findings = controller.findings
    run_check(window, how="key")
    assert controller.findings is not findings and controller.findings == findings


def test_click_centres_and_selects(check_window, app):
    window, panel = check_window
    run_check(window)
    session = window.controllers.session
    edits, selections = [], []
    session.document_edited.connect(lambda *args: edits.append(args))
    session.selection_changed.connect(selections.append)
    row = next(i for i in range(panel.list.topLevelItemCount()) if panel.list.topLevelItem(i).text(1) == "C1")
    item = panel.list.topLevelItem(row)
    panel.list.itemClicked.emit(item, 2)
    app.processEvents()
    assert window.controllers.objects.selected_ids() == (4,)
    assert window.controllers.camera.current().target[:2] == pytest.approx((5, 300))
    if window.shell.name == "legacy":
        centre = window.view.mapToScene(window.view.viewport().rect().center())
        assert (centre.x(), -centre.y()) == pytest.approx((0.25, 15), abs=0.6)
    # Go to edits nothing: no document notification, one selection change.
    assert edits == [] and len(selections) == 1
    assert not window.document.dirty
    # A finding without objects centres on its place and keeps the selection.
    controller = window.controllers.gameplay
    placed = lint.Finding("C8", "warning", "OBSERVED", "River track 0", (), (200., 220.))
    controller.findings = (placed,)
    controller.check_changed.emit()
    panel.list.itemClicked.emit(panel.list.topLevelItem(0), 0)
    assert window.controllers.objects.selected_ids() == (4,)
    assert window.controllers.camera.current().target[:2] == pytest.approx((200, 220))


def test_recheck_replaces_list(check_window, app):
    window, panel = check_window
    controller = window.controllers.gameplay
    run_check(window)
    rebuilds = panel.rebuilds
    assert any(r[1] == "C1" for r in panel.finding_rows())
    window.document.move_objects({4: (300., 320.)})                # now inside the bounds
    app.processEvents()
    assert controller.check_stale and panel.status.text().splitlines()[0] == STALE_LINE
    assert panel.rebuilds == rebuilds                               # stale: the list stays until a re-run
    window.document.undo()
    app.processEvents()
    assert controller.check_stale
    window.document.redo()
    app.processEvents()
    run_check(window)
    assert not controller.check_stale and STALE_LINE not in panel.status.text()
    assert not any(r[1] == "C1" for r in panel.finding_rows()) and panel.rebuilds == rebuilds + 1
    assert len(panel.finding_rows()) == len(controller.findings)
    # A replaced map clears the list; a check in flight never lands on it.
    window.command_actions["map.check"].trigger()
    window.show_document(gameplay_map([record(9, "Team_00_Base_Position_Marker", (40, 40, 0))], path="other.ted"))
    app.processEvents()
    run_until(lambda: controller._check_run is None)
    assert controller.findings is None and controller.check_state == "idle" and panel_of(window).finding_rows() == []


def test_second_run_replaces_the_first(check_window, app):
    window, panel = check_window
    controller = window.controllers.gameplay
    done = []
    controller.check_changed.connect(lambda: controller.check_state == "done" and done.append(controller.findings))
    action = window.command_actions["map.check"]
    action.trigger()
    app.processEvents()                 # the first run checks a rule or two
    action.trigger()
    run_until(lambda: controller.check_state == "done")
    for _ in range(20):
        app.processEvents()
    assert len(done) == 1 and len(done[0]) == len(panel.finding_rows())
    assert sorted(f.rule for f in done[0]) == sorted(f.rule for f in lint.check_map(
        window.document, controller.provider, rules=lint.RULES, types=controller.type_table(window.document)))


CHECK_INPUTS = ("edit", "catalogue", "tolerance", "mod folder", "path", "preview")


@pytest.fixture
def saved_check_window(make_window, app, shell, tmp_path, monkeypatch):
    """A Check window on a saved map, with a mod folder the test can change."""
    from tededit import gamedata
    monkeypatch.setattr(gamedata, "find_game_roots", lambda: [])
    window = make_window()
    document = gameplay_map([make() for make in OBJECTS], path=str(tmp_path / "check.ted"), lighting=True)
    document.path.write_bytes(document.original_bytes)
    assert window.open_map(document.path)
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    folder = {"path": tmp_path / "ModA"}
    monkeypatch.setattr(window, "mod_folder", lambda: folder["path"])
    # Export map preview writes C10's file into the current folder, unasked.
    from tededit.ui import main_window
    monkeypatch.setattr(window, "choose_mod_folder", lambda: str(folder["path"]))
    monkeypatch.setattr(main_window, "render_preview", lambda *args: np.zeros((512, 512, 4), np.uint8))
    monkeypatch.setattr(main_window, "PreviewDialog", lambda *args, **switch: SimpleNamespace(
        exec=lambda: QDialog.DialogCode.Accepted, overwrite=True, image=args[0]))
    return window, folder, tmp_path


def change_check_input(window, app, which, folder, tmp_path):
    controller = window.controllers.gameplay
    if which == "edit":
        window.document.move_objects({4: (300., 320.)})        # C1's object moves inside the bounds
    elif which == "catalogue":
        window.template_provider.xml = catalogue()
        window._refresh_templates()
    elif which == "tolerance":
        controller.set("check_buried_tolerance", 25. if controller.get("check_buried_tolerance") != 25. else 12.)
    elif which == "mod folder":
        folder["path"] = tmp_path / ("ModB" if folder["path"].name != "ModB" else "ModC")
        controller.mod_folder_changed()
    elif which == "preview":
        assert window.export_lobby_preview()                     # C10's lobby preview now exists
    else:
        assert window.save_map(path=tmp_path / "renamed.ted")    # Save As: C10's file name changes
    app.processEvents()


@pytest.mark.parametrize("which", CHECK_INPUTS)
def test_check_inputs_change_after_and_during_a_run(saved_check_window, app, which):
    """Review fix (M5): findings whose inputs changed are shown stale; a
    run whose inputs change mid-way starts over on the new inputs, so it
    never publishes a mix (an old C1 position, pre-catalogue skips)."""
    window, folder, tmp_path = saved_check_window
    controller = window.controllers.gameplay
    run_check(window)
    assert not controller.check_stale
    change_check_input(window, app, which, folder, tmp_path)
    assert controller.check_stale and controller.check_message.endswith("check again)")
    run_check(window)
    assert not controller.check_stale
    # Mid-run: the first idle step runs, then the input changes. The step
    # that sees it marks the findings still shown stale at once (review
    # the preview's removal sends no event).
    settling = []
    controller.check_changed.connect(lambda: controller.check_state == "settling" and settling.append(
        (controller.check_stale, STALE_LINE in panel_of(window).status.text())))
    restarts = controller.check_restarts
    window.command_actions["map.check"].trigger()
    app.processEvents()
    if which == "edit":
        window.document.move_objects({4: (5., 300.)})          # back outside the bounds
    elif which == "path":
        assert window.save_map(path=tmp_path / "third.ted")
    elif which == "preview":
        preview_path(window.document, folder["path"]).unlink()     # removed outside the editor
    else:
        change_check_input(window, app, which, folder, tmp_path)
    run_until(lambda: controller.check_state == "done")
    assert settling and all(stale and shown for stale, shown in settling), settling
    assert not controller.check_stale and controller.check_restarts == restarts + 1
    expected = lint.check_map(window.document, controller.provider, rules=lint.RULES,
                              types=controller.type_table(window.document), marker=controller.marker_report(),
                              mod_root=window.mod_folder(), tolerance=controller.get("check_buried_tolerance"))
    assert sorted(controller.findings, key=repr) == sorted(expected, key=repr)


def flip_preview(window, folder):
    """Create or remove C10's lobby preview outside the editor (no event)."""
    path = preview_path(window.document, folder["path"])
    if path.exists():
        path.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"DDS ")


@pytest.mark.parametrize("trigger", ("activation", "panel shown"))
def test_an_outside_change_is_found_on_activation_and_when_shown(saved_check_window, app, trigger):
    """review (M5): with findings shown, an input that changes
    outside the editor (the lobby preview's existence; no file watcher) is
    read again when the window is activated and when the Check panel is
    shown, and the findings go stale."""
    window, folder, tmp_path = saved_check_window
    controller = window.controllers.gameplay
    run_check(window)
    flip_preview(window, folder)
    for _ in range(5):
        app.processEvents()
    assert controller.check_state == "done" and not controller.check_stale    # nothing has looked yet
    if trigger == "activation":
        app.sendEvent(window, QEvent(QEvent.Type.ActivationChange))
    else:
        panel = panel_of(window)
        if window.shell.name == "modern":
            tabs = window.shell.right_panel.tabs
            tabs.setCurrentWidget(window.shell.right_panel.history)
            assert not panel.isVisible()
            tabs.setCurrentWidget(panel)
        else:
            window.check_dock.hide()
            window.check_dock.show()
        assert panel.isVisible()
    assert controller.check_stale and STALE_LINE in panel_of(window).status.text()


def rules_of(findings):
    return {f.rule for f in findings}


def test_a_save_that_recomputes_lighting_is_an_input(saved_check_window, app):
    """review (M5): saving to the same file with the lighting
    recomputed changes what C9 reads without an edit or a new file name.
    After a run its findings are stale; during one the run starts over."""
    window, folder, tmp_path = saved_check_window
    controller = window.controllers.gameplay
    session = window.controllers.session_controller

    def stale_lighting():
        raise_height(window.document, Brush(radius=40, strength=25), (300, 300))
        app.processEvents()
        assert window.document.lighting_stale

    def save_relit():
        session.set("recompute_lighting", True)
        assert window.save_map()                     # the same file name
        assert not window.document.lighting_stale

    stale_lighting()
    assert "C9" in rules_of(run_check(window))
    save_relit()
    assert controller.check_stale and "C9" in rules_of(controller.findings)
    assert STALE_LINE in panel_of(window).status.text()
    assert "C9" not in rules_of(run_check(window)) and not controller.check_stale
    stale_lighting()
    assert "C9" in rules_of(run_check(window))
    restarts = controller.check_restarts
    window.command_actions["map.check"].trigger()
    app.processEvents()                              # the first rule ran on the stale lighting
    save_relit()
    run_until(lambda: controller.check_state == "done")
    assert controller.check_restarts == restarts + 1 and not controller.check_stale
    assert "C9" not in rules_of(controller.findings)


def changing_steps(controller, monkeypatch, change):
    """Patch the run's idle step so ``change(n)`` runs before step n (on
    the class: the step is scheduled as a weak bound method)."""
    cls = type(controller)
    original, steps = cls._check_step, []

    def step(self, run):
        if self is controller:
            steps.append(run)
            change(len(steps))
        original(self, run)
    monkeypatch.setattr(cls, "_check_step", step)
    return steps


def flip_tolerance(controller):
    controller.set("check_buried_tolerance", 12. if controller.get("check_buried_tolerance") != 12. else 13.)


def test_check_waits_for_changing_inputs_to_settle(saved_check_window, app, monkeypatch):
    """review (M5): inputs that change before each of 100 idle
    steps hold the run, which says it waits for the edits to settle and
    neither restarts nor runs a rule; once they hold still for a full idle
    turn it starts over once and completes on them."""
    window, folder, tmp_path = saved_check_window
    controller = window.controllers.gameplay
    panel = panel_of(window)
    run_check(window)
    states, lines = [], []
    controller.check_changed.connect(lambda: (states.append(controller.check_state),
                                              lines.append(panel.status.text())))
    steps = changing_steps(controller, monkeypatch, lambda n: n <= 100 and flip_tolerance(controller))
    restarts = controller.check_restarts
    window.command_actions["map.check"].trigger()
    run_until(lambda: len(steps) >= 50)
    assert controller.check_state == "settling" and controller.check_message == CHECK_SETTLING
    assert CHECK_SETTLING in panel.status.text() and controller.check_restarts == restarts
    run_until(lambda: controller.check_state == "done")
    assert controller.check_restarts == restarts + 1 and not controller.check_stale
    sequence = [s for i, s in enumerate(states) if i == 0 or states[i - 1] != s]   # the shown findings going stale signals too
    assert sequence == ["running", "settling", "running", "done"], states
    assert CHECK_SETTLING in lines[states.index("settling")]
    expected = lint.check_map(window.document, controller.provider, rules=lint.RULES,
                              types=controller.type_table(window.document), marker=controller.marker_report(),
                              mod_root=window.mod_folder(), tolerance=controller.get("check_buried_tolerance"))
    assert sorted(controller.findings, key=repr) == sorted(expected, key=repr)


@pytest.mark.parametrize("pattern", ("settle and change again", "never settle"))
def test_check_restarts_are_bounded(saved_check_window, app, monkeypatch, pattern):
    """review (M5): a run either completes or stops with its
    reason, never left running: inputs that settle for a turn and change
    again start it over at most MAX_CHECK_RESTARTS times; inputs that never
    settle stop it after MAX_SETTLE_TURNS idle turns. the
    changes come from outside the editor (no event), and the findings of
    the run before stay shown, stale, never current; the change the stop
    settles on is found too."""
    window, folder, tmp_path = saved_check_window
    controller = window.controllers.gameplay
    shown = run_check(window)
    if pattern == "never settle":
        # A new folder at every step, never announced (a flipped preview
        # would return to the run's own inputs every other step, and the
        # run carries on then).
        change = lambda n: folder.update(path=tmp_path / f"Mod{n}")
    else:
        change = lambda n: n % 2 == 1 and flip_preview(window, folder)
    steps = changing_steps(controller, monkeypatch, change)
    restarts = controller.check_restarts
    window.command_actions["map.check"].trigger()
    run_until(lambda: controller.check_state not in ("running", "settling"), timeout=30000)
    assert controller.check_state == "stopped" and controller.findings is shown and controller.check_stale
    assert controller.check_message.startswith("Check map stopped: the map kept changing")
    text = panel_of(window).status.text()
    assert controller.check_message in text and STALE_LINE in text
    if pattern == "never settle":
        assert controller.check_restarts == restarts and str(MAX_SETTLE_TURNS) in controller.check_message
    else:
        assert controller.check_restarts == restarts + MAX_CHECK_RESTARTS
        assert f"started over {MAX_CHECK_RESTARTS} times" in controller.check_message
    count = len(steps)
    for _ in range(20):
        app.processEvents()
    assert len(steps) == count and controller.check_state == "stopped"    # nothing left scheduled
    monkeypatch.undo()
    run_check(window)                                                    # the next run completes


def test_pre_catalogue_skips_never_publish_fresh(saved_check_window, app):
    window, folder, tmp_path = saved_check_window
    controller = window.controllers.gameplay
    window.template_provider.xml = None
    window._refresh_templates()
    app.processEvents()
    window.command_actions["map.check"].trigger()
    app.processEvents()
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    run_until(lambda: controller.check_state == "done")
    assert not any(f.rule in ("C3", "C4") and f.skipped for f in controller.findings)
    assert any(f.rule == "C4" and not f.skipped for f in controller.findings)


def test_check_on_save_off_by_default_and_runs_when_on(make_window, app, shell, tmp_path):
    window = make_window()
    document = gameplay_map([make() for make in OBJECTS], path=str(tmp_path / "check.ted"))
    document.path.write_bytes(document.original_bytes)
    assert window.open_map(document.path)
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    controller = window.controllers.gameplay
    assert controller.get("check_on_save") is False
    window.document.move_objects({5: (310., 100.)})
    assert window.save_map()
    app.processEvents()
    assert controller.check_state == "idle" and controller.findings is None
    controller.set("check_on_save", True)
    window.document.move_objects({5: (320., 100.)})
    assert window.save_map()
    assert controller.check_state == "running"
    run_until(lambda: controller.check_state == "done")
    assert controller.findings and "Check map:" in controller.check_message


def test_findings_sorted_error_warning_info(check_window):
    window, panel = check_window
    findings = run_check(window)
    severities = [f.severity for f in findings]
    assert severities == sorted(severities, key=lint.SEVERITIES.index)
    assert {"error", "warning", "info"} <= set(severities)
    assert [r[0] for r in panel.finding_rows()] == [{"error": "Error", "warning": "Warning", "info": "Info"}[s]
                                                    for s in severities]
    # Skipped rules are info and say why (no mod folder for C10).
    assert any(r[1] == "C10" and r[2].startswith("Skipped") for r in panel.finding_rows())


def test_refusal_without_a_map_is_visible(make_window, app):
    window = make_window()
    controller = window.controllers.gameplay
    assert not window.controllers.registry.state("map.check").enabled
    assert controller.run_check() is False
    assert controller.check_state == "failed" and controller.check_message == "Open a map to check it"


def test_legacy_dock_hidden_by_default_and_named(make_window):
    window = make_window()
    dock = window.check_dock
    assert isinstance(dock.ensure_built(), CheckDock) and dock.objectName() == "checkDock" and not dock.isVisible()
    assert dock.windowTitle() == "Check Map" and isinstance(dock.panel, CheckPanel)
    assert dock.toggleViewAction() in window.shell.classic_menus.panels_menu.actions()   # View > Panels
