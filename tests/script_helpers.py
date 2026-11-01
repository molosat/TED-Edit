"""Fixtures shared by the scripting tests (Phase 8 X12, M12): the console, macros and batch."""
import hashlib
from pathlib import Path

import numpy as np

# script_map's objects: (objectid, type, position, owner). 12 is in a locked
# user layer and 13 in a hidden one (P8-D11).
SCRIPT_OBJECTS = ((11, "PROP_A", (60.0, 60.0, 0.0), 0), (12, "PROP_A", (160.0, 160.0, 0.0), 1),
                  (13, "PROP_B", (260.0, 100.0, 0.0), 0))
LOCKED_ID, HIDDEN_ID = 12, 13
# A protect region over the map's top-right corner (world units).
PROTECT_SQUARE = ((240.0, 240.0), (320.0, 240.0), (320.0, 320.0), (240.0, 320.0))
SCRIPT_BOUNDS = ((20.0, 20.0), (300.0, 300.0))


def sha(path) -> str:
    """The file's sha256 (hex)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def script_map(tmp_path, n=17):
    """An editable, saved n x n land map with seeded heights, two named
    slots (every slot's lock byte written, unlocked), a passability plane,
    playable bounds, three objects (one in a locked user layer, one hidden)
    and a protect region in its sidecar, reopened so its history is empty
    and it is not dirty."""
    from tededit import kernel
    from tededit.document import MapDocument
    from tededit.object_layers import UserLayer
    from tededit.sidecar import ProtectRegion
    from editing_helpers import make_editable_map, selected_record
    from dataclasses import replace
    crc = kernel.import_kernel_module("crc").eaw_crc32
    rng = np.random.default_rng(12)
    heights = rng.integers(-300, 300, (n, n)).astype(np.int16)
    layers = np.zeros((n, n), np.uint8)
    layers[: n // 2] = 1
    names = ["GRASS", "ROCK"] + [""] * 62
    passability = np.ones((n, n), np.int64)
    passability[:, : n // 3] = 32
    records = [selected_record(oid, crc(name), position, (0, 0, 0), owner)
               for oid, name, position, owner in SCRIPT_OBJECTS]
    doc = make_editable_map(tmp_path, heights, layers=layers, objects=records, names=names, lock=[0] * 64,
                            passability=passability, bounds=SCRIPT_BOUNDS)
    doc.set_sidecar(replace(doc.sidecar, protect=(ProtectRegion("Region 1", PROTECT_SQUARE),),
                            layers=(UserLayer("Locked", (LOCKED_ID,), locked=True),
                                    UserLayer("Hidden", (HIDDEN_ID,), hidden=True))),
                    label="Script map")
    path = doc.path
    doc.save(path)
    reopened = MapDocument(path)
    assert reopened.history.entries() == ((), ()) and not reopened.dirty
    assert reopened.protected is not None and reopened.protected.any()
    return reopened


def primed_redo(doc):
    """One edit undone, so the redo stack holds one entry."""
    rows, cols = slice(0, 2), slice(0, 2)
    values = (doc.heights[rows, cols].astype(np.int32) + 7).astype(np.int16)
    assert doc._apply_plane("heights", rows, cols, values, label="Primed")
    assert doc.undo()
    assert doc.history.entries()[1] == ("Primed",)
    return doc


def run_text(doc, code, **kw):
    """``scripting.run`` of console text on ``doc``."""
    from tededit import scripting
    return scripting.run(code, filename="<console>", doc=doc, **kw)


def batch_maps(tmp_path, count=4, *, names=None, n=9):
    """``count`` small editable n x n land maps (distinct seeds) saved under
    ``tmp_path / "in"`` as ``<name>.ted`` (``names``: the stems, default m0,
    m1, ...); returns their paths in order."""
    from editing_helpers import make_editable_map
    names = [f"m{i}" for i in range(count)] if names is None else list(names)
    assert len(names) == count
    folder = Path(tmp_path) / "in"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for seed, name in enumerate(names):
        heights = np.random.default_rng(100 + seed).integers(-300, 300, (n, n)).astype(np.int16)
        doc = make_editable_map(Path(tmp_path), heights, lock=[0] * 64)
        path = folder / f"{name}.ted"
        path.write_bytes(doc.original_bytes)
        paths.append(path)
    return tuple(paths)
