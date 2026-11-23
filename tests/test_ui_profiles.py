"""Target-mod profiles in both shells (Phase 8 X6, Decision 14): the library
loads at idle, a switch checks its folders before it writes QSettings, the
commands re-read the file, and the switcher's homes (never on a toolbar, LC-D23)."""

import json
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QToolBar

from tededit import profiles, user_library
from tededit.controllers.base import Prompts
from tededit.profiles import DEFAULT, Profile, Profiles
from tededit.ui import main_window
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from toolbar_assertions import assert_modern_has_no_toolbars
from test_ui_interface_switch import switch


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


@pytest.fixture
def folders(tmp_path):
    made = {}
    for name in ("game_a", "mod_a", "game_b", "mod_b", "game_c"):
        made[name] = tmp_path / name
        made[name].mkdir()
    return made


def settings():
    return main_window.QSettings("tededit", "tededit")


def stored(*items):
    profiles.save(Profiles(items))


def on_disk():
    path = profiles.path_of()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@pytest.fixture
def window_for(make_window, app, shell, monkeypatch):
    """A window in ``shell`` with set_game_folder and _find_game spied (the
    real ones would index the folders); the library is read at idle."""
    def make():
        calls = {"game": [], "find": []}
        monkeypatch.setattr(main_window.MainWindow, "set_game_folder",
                            lambda self, root: calls["game"].append(str(root) if root else None))
        monkeypatch.setattr(main_window.MainWindow, "_find_game", lambda self: calls["find"].append(True))
        window = make_window()
        app.processEvents()
        if shell == "modern":
            assert switch(window, app, "modern")[0]
        window.controllers.prompts = Prompts()
        calls["game"].clear()
        calls["find"].clear()
        window.calls = calls
        return window
    return make


def combo(window):
    name = "legacyProfile" if window.shell.name == "legacy" else "modernProfile"
    found = window.findChild(QComboBox, name)
    assert found is not None, name
    return found


def choose(window, name):
    box = combo(window)
    index = box.findText(name)
    assert index >= 0, [box.itemText(i) for i in range(box.count())]
    box.setCurrentIndex(index)


def test_default_mirrors_the_existing_settings(window_for, folders):
    values = settings()
    values.setValue("modFolder", str(folders["mod_a"]))
    values.setValue("gameFolder", str(folders["game_a"]))
    values.setValue("testGameSlot", "3")
    window = window_for()
    hub = window.controllers
    assert hub.profiles.library.names() == (DEFAULT,)
    assert hub.profiles.library.get(DEFAULT) == Profile(DEFAULT, str(folders["mod_a"]), str(folders["game_a"]), "3")
    assert hub.profiles.get("active") == DEFAULT
    assert window.current_profile_values() == Profile(DEFAULT, str(folders["mod_a"]), str(folders["game_a"]), "3")
    assert on_disk() is None                 # Default lives in memory until a profile change is saved
    assert combo(window).currentText() == DEFAULT


def test_switch_writes_settings_and_reloads(window_for, folders):
    stored(Profile("Mod B", str(folders["mod_b"]), str(folders["game_b"]), "7"))
    window = window_for()
    hub = window.controllers
    assert hub.profiles.library.names() == (DEFAULT, "Mod B")
    choose(window, "Mod B")
    values = settings()
    assert values.value("modFolder") == str(folders["mod_b"])
    assert values.value("gameFolder") == str(folders["game_b"])
    assert values.value("testGameSlot") == "7"
    assert window.calls["game"] == [str(folders["game_b"])] and window.calls["find"] == []
    assert values.value("profiles/active") == "Mod B" and hub.profiles.get("active") == "Mod B"
    assert "reloading the game data" in window.statusBar().currentMessage()
    # An empty value is removed, and an empty game folder finds the game.
    stored(Profile("Mod B", str(folders["mod_b"]), str(folders["game_b"]), "7"), Profile("Bare"))
    hub.profiles.load_library()
    choose(window, "Bare")
    assert settings().value("modFolder") is None and settings().value("testGameSlot") is None
    assert window.calls["find"] == [True]


def test_missing_folder_refused_before_any_change(window_for, folders, tmp_path):
    missing = str(tmp_path / "gone")
    stored(Profile("Bad", missing, str(folders["game_b"])))
    values = settings()
    values.setValue("modFolder", str(folders["mod_a"]))
    window = window_for()
    hub = window.controllers
    choose(window, "Bad")
    assert window.statusBar().currentMessage() == f"Mod folder {missing} does not exist"
    assert settings().value("modFolder") == str(folders["mod_a"]) and settings().value("gameFolder") is None
    assert settings().value("profiles/active") is None
    assert hub.profiles.get("active") == DEFAULT and combo(window).currentText() == DEFAULT
    assert window.calls["game"] == [] and window.calls["find"] == []
    assert not hub.profiles.switch("Nobody")
    assert window.statusBar().currentMessage() == "No profile named Nobody"


def test_only_the_last_switch_applies(make_window, app, folders, monkeypatch):
    from types import SimpleNamespace
    stored(Profile("A", "", str(folders["game_a"])), Profile("B", "", str(folders["game_b"])))
    jobs = []
    monkeypatch.setattr(main_window.MainWindow, "_start_task", lambda self, key, operation, **kw: jobs.append(key))
    window = make_window()
    app.processEvents()
    hub = window.controllers
    assert hub.profiles.switch("A")
    first = next(k for k in reversed(jobs) if k[0] == "names")
    assert hub.profiles.switch("B")
    last = next(k for k in reversed(jobs) if k[0] == "names")
    assert first != last
    window._task_finished(first, (SimpleNamespace(root=folders["game_a"], list=lambda pattern: []), {1: "a"}))
    assert window.type_names == {} and window.game_data is None
    window._task_finished(last, (SimpleNamespace(root=folders["game_b"], list=lambda pattern: []), {1: "b"}))
    assert window.type_names == {1: "b"}


def test_switch_disarms_an_armed_prefab(window_for, folders, monkeypatch):
    from tededit.controllers import prefabs as prefab_controller
    stored(Profile("Mod B", "", str(folders["game_b"])))
    window = window_for()
    hub = window.controllers
    armed = [True]
    disarmed = []
    monkeypatch.setattr(hub.prefabs, "armed", lambda: armed[0])
    monkeypatch.setattr(hub.prefabs, "disarm", lambda reason=None: disarmed.append(reason))
    assert hub.profiles.switch("Mod B")
    assert disarmed == [prefab_controller.CATALOGUE_CHANGED]
    armed[0] = False
    disarmed.clear()
    assert hub.profiles.switch(DEFAULT)
    assert disarmed == []


def test_save_as_update_rename_delete(window_for, folders, monkeypatch):
    values = settings()
    values.setValue("gameFolder", str(folders["game_a"]))
    window = window_for()
    hub = window.controllers
    prompts = hub.prompts
    run = hub.registry.run
    entries = []
    window.session.document_edited.connect(lambda *a: entries.append(a))
    prompts.answers = ["Mod C"]
    assert run("profiles.save_as")
    data = on_disk()
    names = [p["name"] for p in data["profiles"]]
    assert names == [DEFAULT, "Mod C"]       # the in-memory Default is stored with the first write
    assert data["profiles"][1]["game_folder"] == str(folders["game_a"])
    assert hub.profiles.get("active") == "Mod C" and settings().value("profiles/active") == "Mod C"
    settings().setValue("gameFolder", str(folders["game_c"]))
    assert run("profiles.update")
    assert on_disk()["profiles"][1]["game_folder"] == str(folders["game_c"])
    prompts.answers = ["Mod D"]
    assert run("profiles.rename")
    assert [p["name"] for p in on_disk()["profiles"]] == [DEFAULT, "Mod D"]
    assert hub.profiles.get("active") == "Mod D" and settings().value("profiles/active") == "Mod D"
    hub.profiles.set("active", DEFAULT)
    state = hub.registry.state("profiles.delete")
    assert not state.enabled and state.reason == "The Default profile cannot be deleted"
    assert not hub.registry.state("profiles.rename").enabled
    window.calls["game"].clear()
    window.calls["find"].clear()
    assert hub.profiles.switch("Mod D")
    window.calls["game"].clear()
    prompts.asked.clear()
    prompts.answers = ["Delete"]
    assert run("profiles.delete")
    assert prompts.asked[0][:2] == ("ask", "Delete profile")
    assert [p["name"] for p in on_disk()["profiles"]] == [DEFAULT]
    assert hub.profiles.get("active") == DEFAULT and settings().value("profiles/active") == DEFAULT
    # Default's values are applied through the switch,
    # so the game shown as active is the game loaded.
    assert settings().value("gameFolder") == str(folders["game_a"])
    assert window.calls["game"] == [str(folders["game_a"])] and window.calls["find"] == []
    assert entries == []                     # no command touched a document


def test_deleting_the_active_profile_needs_a_usable_default(window_for, folders, tmp_path, monkeypatch):
    """with Default's folder missing the deletion is
    refused before anything changes; should Default become unusable
    between the check and the switch, the kept settings are marked
    unapplied, so choosing Default applies it."""
    gone = tmp_path / "gone"
    gone.mkdir()
    settings().setValue("gameFolder", str(gone))
    stored(Profile("Mod B", "", str(folders["game_b"])))
    window = window_for()
    hub = window.controllers
    assert hub.profiles.switch("Mod B")
    gone.rmdir()
    window.calls["game"].clear()
    hub.prompts.answers = ["Delete"]
    assert not hub.registry.run("profiles.delete")
    assert hub.prompts.asked == []           # refused before the question
    assert [p["name"] for p in on_disk()["profiles"]] == ["Mod B"]       # the file untouched
    assert hub.profiles.get("active") == "Mod B" and settings().value("gameFolder") == str(folders["game_b"])
    assert window.calls["game"] == [] and f"Game folder {gone} does not exist" in window.statusBar().currentMessage()
    # The race: Default usable at the check, gone at the switch.
    gone.mkdir()
    real = profiles.problems
    checks = []

    def flaky(profile):
        checks.append(profile.name)
        return real(profile) if len(checks) == 1 else f"Game folder {gone} does not exist"
    monkeypatch.setattr(profiles, "problems", flaky)
    hub.prompts.answers = ["Delete"]
    assert hub.registry.run("profiles.delete")
    assert [p["name"] for p in on_disk()["profiles"]] == [DEFAULT]
    assert hub.profiles.get("active") == DEFAULT and window.calls["game"] == []
    assert settings().value("gameFolder") == str(folders["game_b"])    # kept, and said so
    monkeypatch.setattr(profiles, "problems", real)
    hub.profiles.set("active", DEFAULT)      # already shown: still applies
    assert window.calls["game"] == [str(gone)] and settings().value("gameFolder") == str(gone)


def test_save_as_refusals(window_for):
    window = window_for()
    hub = window.controllers
    prompts = hub.prompts
    prompts.answers = ["  "]
    assert not hub.registry.run("profiles.save_as")
    assert on_disk() is None
    prompts.answers = ["Mod C"]
    assert hub.registry.run("profiles.save_as")
    prompts.answers = ["Mod C", "Cancel"]    # an existing name asks before replacing
    assert not hub.registry.run("profiles.save_as")
    assert prompts.asked[-1] == ("ask", "Save profile", "Replace the profile Mod C?")
    prompts.answers = ["Mod E"]
    assert hub.registry.run("profiles.save_as")
    prompts.answers = ["Mod C"]               # rename onto an existing name is refused
    assert not hub.registry.run("profiles.rename")
    assert [p["name"] for p in on_disk()["profiles"]] == [DEFAULT, "Mod C", "Mod E"]


def test_another_window_addition_survives(window_for):
    window = window_for()
    hub = window.controllers
    stored(Profile("Elsewhere", "", ""))      # another window, behind this one's back
    hub.prompts.answers = ["Mine"]
    assert hub.registry.run("profiles.save_as")
    assert {p["name"] for p in on_disk()["profiles"]} == {DEFAULT, "Elsewhere", "Mine"}
    assert set(hub.profiles.library.names()) == {DEFAULT, "Elsewhere", "Mine"}


@pytest.mark.parametrize("content", [b"{broken", b'{"format": 9, "profiles": []}'])
def test_unreadable_library_disables_the_commands(window_for, content):
    path = profiles.path_of()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    window = window_for()
    hub = window.controllers
    for command in ("profiles.save_as", "profiles.update", "profiles.rename"):
        state = hub.registry.state(command)
        assert not state.enabled and "profiles.json" in state.reason, command
    assert path.read_bytes() == content
    assert hub.profiles.library.names() == (DEFAULT,)


def test_switcher_places(window_for, folders, app):
    stored(Profile("Mod B", "", str(folders["game_b"])))
    window = window_for()
    corner = window.menuBar().cornerWidget(Qt.TopRightCorner)
    legacy = window.findChild(QComboBox, "legacyProfile")
    if window.shell.name == "legacy":
        assert corner is window.shell.interface_toggle and not legacy.isVisible()
    else:
        assert corner is window.shell.thumbnail_pill
        assert legacy is None or not legacy.isVisible()
        modern = combo(window)
        window.shell.show_entry("Settings")
        assert modern.isVisible()
        window.shell.show_entry("Objects")
        assert not modern.isVisible()
    menu = window.profiles_menu
    actions = menu.actions()
    checkable = [a for a in actions if a.isCheckable()]
    assert [a.text() for a in checkable] == [DEFAULT, "Mod B"]
    assert [a.isChecked() for a in checkable] == [True, False]
    commands = [a.data() for a in actions[len(checkable) + 1:]]
    assert actions[len(checkable)].isSeparator()
    assert commands == ["profiles.save_as", "profiles.update", "profiles.rename", "profiles.delete"]
    keys = {"profiles.active", "profiles.save_as", "profiles.update", "profiles.rename", "profiles.delete"}
    assert keys <= window.shell.reachable(), keys - window.shell.reachable()
    if window.shell.name == "modern":
        assert_modern_has_no_toolbars(window)
    assert all(not bar.findChildren(QComboBox, "legacyProfile") for bar in window.findChildren(QToolBar))
    checkable[1].trigger()
    assert window.controllers.profiles.get("active") == "Mod B"
    assert [a.isChecked() for a in window.profiles_menu.actions() if a.isCheckable()] == [False, True]
    assert combo(window).currentText() == "Mod B"


def test_no_library_read_inside_a_combo_change(window_for, folders, monkeypatch):
    stored(Profile("Mod B", "", str(folders["game_b"])))
    window = window_for()
    hub = window.controllers

    def refuse(*args, **kwargs):
        raise AssertionError("the library was read")
    monkeypatch.setattr(profiles, "load", refuse)
    monkeypatch.setattr(user_library, "read_bytes", refuse)   # every kind reads through it (M13 LibraryFile)
    choose(window, "Mod B")
    assert hub.profiles.get("active") == "Mod B"
    assert window.calls["game"] == [str(folders["game_b"])]
    hub.prompts.answers = ["Mine"]
    with pytest.raises(AssertionError, match="the library was read"):
        hub.profiles.save_as()                # a write command re-reads the file


def test_legacy_corner_cleared_on_unbind(make_window, app):
    window = make_window()
    legacy_toggle = window.shell.interface_toggle      # the corner holds the interface toggle, never the profile combo
    assert window.menuBar().cornerWidget(Qt.TopRightCorner) is legacy_toggle
    assert switch(window, app, "modern")[0]
    assert window.menuBar().cornerWidget(Qt.TopRightCorner) is window.shell.thumbnail_pill
    assert switch(window, app, "legacy")[0]
    assert window.menuBar().cornerWidget(Qt.TopRightCorner) is legacy_toggle


def test_legacy_corner_keeps_the_menu_bar_height(make_window, app):
    window = make_window()
    bar = window.menuBar()
    with_combo = bar.sizeHint().height()
    combo = window.findChild(QComboBox, "legacyProfile")
    bar.setCornerWidget(None, Qt.TopRightCorner)
    without = bar.sizeHint().height()
    assert not combo.isVisible()
    assert with_combo == without
