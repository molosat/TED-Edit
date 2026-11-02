"""held_prebuild (realtime_equivalence) holds the Modern right panel's idle
prebuild across assert_equivalent's two snapshots and gives every timer
back as it found it."""

import time

import pytest
from PySide6.QtCore import QObject, QTimer

from editing_helpers import app  # noqa: F401
from realtime_equivalence import held_prebuild
from tededit.ui.shells.right_panel import PREBUILD_DELAY_MS


class Panel(QObject):
    """The two RightPanel members held_prebuild uses."""

    def __init__(self):
        super().__init__()
        self._prebuild_timer = QTimer(self)
        self._prebuild_timer.setSingleShot(True)
        self._prebuild_timer.setInterval(PREBUILD_DELAY_MS)
        self.prebuilds = 0

    def prebuild(self):
        self.prebuilds += 1


class BrokenPanel:
    @property
    def _prebuild_timer(self):
        raise RuntimeError("no timer")


class Window:
    def __init__(self, *panels):
        self.panels = panels

    def findChildren(self, _type):
        return list(self.panels)


@pytest.mark.parametrize("raises", (False, True), ids=("body returns", "body raises"))
def test_a_pending_prebuild_keeps_its_configured_interval(app, raises):
    panel = Panel()
    timer = panel._prebuild_timer
    timer.start()
    time.sleep(0.05)        # part of the quiet delay has run, as on a slow step
    try:
        with held_prebuild(Window(panel)):
            assert timer.isActive() and timer.remainingTime() > PREBUILD_DELAY_MS
            if raises:
                raise RuntimeError("snapshot failed")
    except RuntimeError:
        assert raises
    assert timer.interval() == PREBUILD_DELAY_MS
    assert timer.isActive(), "the pending prebuild stays pending"
    # A later edit's start() uses the configured delay, not what was left of it.
    timer.start()
    assert timer.interval() == PREBUILD_DELAY_MS


def test_a_failed_acquisition_releases_the_panels_already_held(app):
    panel = Panel()
    timer = panel._prebuild_timer
    with pytest.raises(RuntimeError, match="no timer"):
        with held_prebuild(Window(panel, BrokenPanel())):
            pass
    assert timer.interval() == PREBUILD_DELAY_MS
    assert not timer.isActive(), "a stopped timer is not left held"
    app.processEvents()
    assert panel.prebuilds == 1, "the held chain resumes"
