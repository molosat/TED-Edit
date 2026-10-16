"""Setting/command schema and registry (the design notes recorded test results)."""

import pytest

from tededit.controllers.schema import (ENABLED, Applicability, Choice, Command, CommitPolicy,
                                        Registry, SchemaError, Setting, StateSource, ValueState,
                                        Visibility)


class Fake:
    def __init__(self, id="fake", settings=(), commands=()):
        self.id, self.SETTINGS, self.COMMANDS = id, settings, commands
        self.reports, self.ran = [], []
        self.ready = True

    def report(self, level, text):
        self.reports.append((level, text))

    def go(self, **parameters):
        self.ran.append(parameters)
        return "done"


RADIUS = Setting("radius", float, 100.0, "Radius", "Brush", 1, range=(1.0, 1000.0), decimals=2,
                 key_hint="[ ]", legacy_alias="Brush Size")


def test_coerce_rounds_to_the_spin_box_precision_and_checks_range():
    assert RADIUS.coerce("12.3456") == 12.35
    assert RADIUS.check(None, 0.5).startswith("Expected 1.0..1000.0")
    assert RADIUS.check(None, float("nan")) == "Expected a finite number"
    assert RADIUS.check(None, "abc") == "Expected float"
    assert RADIUS.check(None, 500) == ""
    assert RADIUS.editor == "float" and not RADIUS.bespoke


def test_optional_values_dynamic_ranges_and_validation():
    slot = Setting("slot", int, None, "Texture slot", "Brush", 6, editor_id="layer_swatches",
                   choices=lambda c: ((2, "2: Low"), Choice(40, "40: High", False, "unused")))
    assert slot.check(None, None) == "" and slot.coerce(None) is None
    assert slot.bespoke and slot.editor == "layer_swatches"
    assert slot.choice_list(None) == (Choice(2, "2: Low"), Choice(40, "40: High", False, "unused"))
    height = Setting("height_min", float, 0.0, "Min", "Height Map", 6,
                     range=lambda c: (-c.scale, c.scale), validation=lambda c, v: "" if v != 13 else "unlucky")
    owner = type("Owner", (), {"scale": 50.0})()
    assert height.bounds(owner) == (-50.0, 50.0)
    assert height.check(owner, 60).startswith("Expected")
    assert height.check(owner, 13) == "unlucky"
    flag = Setting("snap", bool, False, "Cell Snap", "Place", 2)
    assert flag.coerce(1) is True and flag.editor == "bool"
    assert flag.applies(None) is ENABLED and flag.state_of(None) is ValueState.CONCRETE
    assert flag.state_source is StateSource.TOOL and flag.commit_policy is CommitPolicy.IMMEDIATE


def test_applicability_states():
    off = Applicability.when(False, "Open an editable land map", tooltip="")
    assert not off.enabled and off.visibility is Visibility.READ_ONLY and off.reason
    on = Applicability.when(True, "ignored")
    assert on.enabled and on.reason == "" and on.tooltip is None
    assert Applicability(Visibility.HIDDEN).hidden


def test_registry_keys_order_and_duplicates():
    registry = Registry()
    fake = Fake(settings=(RADIUS, Setting("shape", str, "circle", "Shape", "Brush", 0)),
                commands=(Command("fake.go", "Go", "go", legacy_alias="Old Go"),))
    registry.add(fake)
    assert [key for key, _ in registry.settings()] == ["fake.radius", "fake.shape"]
    assert registry.setting("fake.radius") == (fake, RADIUS)
    assert registry.find("brush size") == ("fake.radius",)
    assert registry.find("OLD GO") == ("fake.go",)
    with pytest.raises(SchemaError):
        registry.add(Fake())
    with pytest.raises(SchemaError):
        registry.add(Fake("other", commands=(Command("fake.go", "Again", "go"),)))
    with pytest.raises(SchemaError):
        registry.add(Fake("broken", commands=(Command("broken.x", "X", "missing_handler"),)))
    with pytest.raises(SchemaError):
        registry.setting("fake.nothing")


def test_registry_runs_available_commands_and_reports_refusals():
    closed = Command("fake.closed", "Closed", "go",
                     availability=lambda c: Applicability.when(False, "Open a map first"))
    fake = Fake(commands=(Command("fake.go", "Go", "go"), closed))
    registry = Registry()
    registry.add(fake)
    assert registry.run("fake.go", path="x") == "done" and fake.ran == [{"path": "x"}]
    assert registry.state("fake.closed").reason == "Open a map first"
    assert registry.run("fake.closed") is None
    assert fake.reports == [("warning", "Open a map first")] and len(fake.ran) == 1
