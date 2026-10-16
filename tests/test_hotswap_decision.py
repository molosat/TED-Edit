from tededit.tools import hotswap_spike as spike


def sample(request=50.0, shown=10.0, *, failed=False, changed=False, recreated=None, kept=None,
           resized=False, hidden=False, visible_after=True, skipped=0):
    recreated = changed if recreated is None else recreated
    kept = (not recreated) if kept is None else kept
    return dict(request_to_present_ms=request, shown_to_present_ms=shown, failed=failed,
                presented=not failed, hwnd_changed=changed, recreated=recreated,
                renderer_kept=kept, resized=resized, events=[], visible_before=True,
                visible_after=visible_after, hidden_during=hidden, skipped_before_present=skipped)


def scenario(samples):
    return {"samples": samples, "summary": spike.summarize(samples)}


def results(rounds=1, scenes=("clear", "terrain"), **overrides):
    """overrides: '<scene>_<gated scenario>' -> list of samples."""
    out = {"rounds": rounds, "scenes": {}}
    for scene in scenes:
        scenarios = {}
        for name in ("reparent_same_window", "stable_host"):
            samples = overrides.get(f"{scene}_{name}", [sample() for _ in range(2 * rounds)])
            scenarios[name] = scenario(samples)
        out["scenes"][scene] = {"scenarios": scenarios}
    return out


def test_reparenting_is_preferred_when_both_strategies_qualify():
    decision = spike.decide(results())
    assert decision["strategy"] == "reparenting"
    assert "reparenting: all criteria met" in decision["reasons"]


def test_stable_host_is_chosen_when_reparenting_hides_the_viewport():
    hidden = [sample(hidden=True), sample(hidden=True)]
    decision = spike.decide(results(clear_reparent_same_window=hidden, terrain_reparent_same_window=hidden))
    assert decision["strategy"] == "stable-host"
    assert any("hidden during a swap" in reason for reason in decision["reasons"])
    assert spike.decide(results(clear_reparent_same_window=hidden,
                                terrain_stable_host=hidden))["strategy"] is None


def test_the_viewport_must_be_visible_after_the_swap():
    gone = [sample(visible_after=False), sample()]
    assert spike.decide(results(clear_reparent_same_window=gone))["strategy"] == "stable-host"


def test_a_present_failure_during_the_swap_disqualifies():
    skipped = [sample(skipped=1), sample()]
    assert spike.decide(results(terrain_reparent_same_window=skipped))["strategy"] == "stable-host"


def test_frame_render_time_no_longer_gates():
    slow_frames = [sample(shown=spike.FRAME_MS * 5), sample(shown=spike.FRAME_MS * 3)]
    assert spike.decide(results(clear_reparent_same_window=slow_frames))["strategy"] == "reparenting"


def test_p95_must_be_below_target_on_the_clear_and_the_terrain_scene():
    slow = [sample(request=spike.TARGET_MS), sample()]
    assert spike.decide(results(terrain_reparent_same_window=slow))["strategy"] == "stable-host"
    assert spike.decide(results(clear_reparent_same_window=slow))["strategy"] == "stable-host"
    decision = spike.decide(results(scenes=("clear",)))
    assert decision["strategy"] is None
    assert any("terrain scene not measured" in reason for reason in decision["reasons"])


def test_a_changed_hwnd_qualifies_only_when_the_renderer_was_recreated():
    recovered = [sample(changed=True), sample()]
    lost = [sample(changed=True, recreated=False, kept=True), sample()]
    assert spike.decide(results(clear_reparent_same_window=recovered))["strategy"] == "reparenting"
    assert spike.decide(results(clear_reparent_same_window=lost))["strategy"] == "stable-host"


def test_the_device_must_be_kept_or_recreated():
    dropped = [sample(kept=False), sample()]
    assert spike.decide(results(clear_reparent_same_window=dropped))["strategy"] == "stable-host"


def test_every_sample_must_present_and_keep_the_size():
    failed = [sample(failed=True), sample()]
    resized = [sample(resized=True), sample()]
    assert spike.decide(results(clear_reparent_same_window=failed))["strategy"] == "stable-host"
    assert spike.decide(results(clear_reparent_same_window=resized))["strategy"] == "stable-host"
    missing = results()
    missing["scenes"]["terrain"]["scenarios"]["reparent_same_window"] = scenario([sample()])
    assert spike.decide(missing)["strategy"] == "stable-host"


def test_continuity_errors_is_the_shared_swap_rule():
    assert spike.continuity_errors([sample(), sample(shown=spike.FRAME_MS * 4)]) == []
    assert spike.continuity_errors([sample(hidden=True)])
    assert spike.continuity_errors([sample(visible_after=False)])
    assert spike.continuity_errors([sample(skipped=2)])
    assert spike.continuity_errors([])


def test_flicker_ratio_and_percentile_stay_reported():
    assert spike.interruption_frames(25.0) == 1.5
    summary = spike.summarize([sample(shown=25.0), sample(shown=25.0, hidden=True)])
    assert summary["max_shown_to_present_frames"] == 1.5
    assert summary["within_one_frame_share"] == 0.0
    assert summary["hidden_during"] == 1
    assert spike.interruption_frames(spike.FRAME_MS) == 1.0
    assert spike.interruption_frames(spike.FRAME_MS + 0.001) > 1.0
    assert spike.percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
