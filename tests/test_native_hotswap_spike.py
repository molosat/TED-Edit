"""verification criteria spike smoke test. Native only: no QT_QPA_PLATFORM, no offscreen imports."""

import pytest

pytestmark = pytest.mark.native_windows


@pytest.fixture
def spike():
    from tededit.d3d import renderer
    if not renderer.DLL_PATH.is_file():
        pytest.skip("Build native/tedrender/build.cmd first")
    from tededit.tools import hotswap_spike
    app = hotswap_spike.application()
    if app.platformName().lower() != "windows":
        pytest.skip("Run under Qt's windows platform")
    hotswap_spike.keep_display_awake()
    return hotswap_spike


def test_every_scenario_reports_one_round(spike):
    results = spike.run(rounds=1)
    scenarios = results["scenes"]["clear"]["scenarios"]
    assert set(results["scenes"]) == {"clear"}
    assert set(scenarios) == set(spike.SCENARIOS)
    for name, scenario in scenarios.items():
        assert len(scenario["samples"]) == spike.SAMPLES_PER_ROUND[name], name
        for sample in scenario["samples"]:
            assert {"hwnd_changed", "renderer_kept", "recreated", "resized", "presented",
                    "request_to_present_ms", "shown_to_present_ms", "events", "visible_before",
                    "visible_after", "hidden_during", "skipped_before_present"} <= set(sample), name
            assert sample["presented"] and not sample["failed"], (name, sample)
            assert sample["request_to_present_ms"] >= sample["shown_to_present_ms"] >= 0
    for name in spike.GATED.values():
        assert not any(s["resized"] for s in scenarios[name]["samples"]), name
    for name in spike.RESIZE_SCENARIOS:
        assert all(s["resized"] for s in scenarios[name]["samples"]), name
    # Reparenting hides the viewport while it moves; the stable host never does.
    assert all(s["hidden_during"] for s in scenarios["reparent_same_window"]["samples"])
    assert spike.continuity_errors(scenarios["stable_host"]["samples"]) == []
    # The gate needs the terrain scene too, so a clear-only run never qualifies.
    assert results["decision"]["strategy"] is None


def test_stable_host_never_changes_the_hwnd(spike):
    results = spike.run(rounds=3, scenarios=("stable_host",))
    summary = results["scenes"]["clear"]["scenarios"]["stable_host"]["summary"]
    assert summary["hwnd_changed"] == 0 and summary["failures"] == 0 and summary["resized"] == 0
    assert spike.continuity_errors(results["scenes"]["clear"]["scenarios"]["stable_host"]["samples"]) == []


def test_forced_replacement_yields_a_new_hwnd(spike):
    results = spike.run(rounds=1, scenarios=("forced_replacement",))
    sample = results["scenes"]["clear"]["scenarios"]["forced_replacement"]["samples"][0]
    assert sample["hwnd_changed"] and sample["method"] in spike.REPLACEMENT_METHODS
    assert sample["presented"], "the recreated renderer must present on the new HWND"
