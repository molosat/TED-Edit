"""One freshness rule for every import's read:
a read delivered after the map was edited is refused with "map changed",
and the revision is judged before a failure is reported."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit.controllers.transfer import CHANGED
from tededit.raster_import import HeightImportOptions, MaskImportOptions
from editing_helpers import app, fake_provider, object_map  # noqa: F401
from test_object_transfer import _csv
from test_region_import import options as region_options, region_map
from transfer_helpers import Host, collect, make_hub, run, state, write_png16

RAMP = np.tile(np.linspace(0, 65535, 33).astype(np.uint16), (33, 1))


def _heights(tmp_path, bad):
    path = tmp_path / "h.png"
    if bad:
        path.write_bytes(b"not a png at all, not even close")
    else:
        write_png16(path, RAMP)
    return path, ("height", HeightImportOptions(0.0, 100.0)), "import_heights"


def _mask(tmp_path, bad):
    path = tmp_path / "m.png"
    if bad:
        path.write_bytes(b"not a png at all, not even close")
    else:
        write_png16(path, RAMP)
    return path, ("mask", MaskImportOptions("passability", 1)), "import_mask"


def _objects(tmp_path, bad):
    if bad:
        path = tmp_path / "t.json"
        path.write_bytes(b"{not json")
        return path, None, "import_objects"
    return _csv(tmp_path, [{"type": "PROP_A", "x": "10", "y": "10"}]), None, "import_objects"


def _region(tmp_path, bad):
    path = tmp_path / "s.ted"
    if bad:
        path.write_bytes(b"not a map")
    else:
        region_map(path)
    return path, ("region", region_options()), "import_region"


KINDS = {"heights": _heights, "mask": _mask, "objects": _objects, "region": _region}


def _target(tmp_path, kind):
    doc = object_map() if kind == "objects" else region_map(tmp_path / "t.ted")
    host = Host()
    hub = make_hub(doc, host)
    hub.objects.provider = fake_provider(doc)
    return doc, host, hub


def _edit(doc):
    doc.apply_shape(slice(0, 2), slice(0, 2), np.full((2, 2), 3, dtype=np.int16), label="Edit")


@pytest.mark.parametrize("when", ["chooser", "read"])
@pytest.mark.parametrize("bad", [False, True], ids=["result", "failure"])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_read_after_an_edit_is_refused(tmp_path, kind, bad, when, app):
    """An edit while the file chooser is open, or while the file is read:
    the read's delivery refuses with "map changed"."""
    doc, host, hub = _target(tmp_path, kind)
    found = collect(hub)
    path, answer, command = KINDS[kind](tmp_path, bad)
    if answer is not None:
        host.answers[answer[0]] = [answer[1]]
    if when == "chooser":
        def edit_then_choose(*args):
            _edit(doc)
            return str(path)
        hub.prompts.choose_open = edit_then_choose
    else:
        hub.prompts.paths.append(str(path))
    getattr(hub.transfer, command)()
    read = host.take()
    if when == "read":
        _edit(doc)
    edited = state(doc)
    run(read)
    assert host.dialogs == [] and host.jobs == []
    assert [entry for entry in hub.prompts.asked if entry[0] != "open"] == []
    assert state(doc) == edited and found[-1] == ("warning", CHANGED)
