"""Fixtures shared by the generator tests (Phase 8 X10: erosion and auto-paint)."""
import hashlib

import numpy as np

SCALE = 25 / 512                # the height scale test_slope_map uses

# Where ridge_heights puts its features (row, column), for an n of 33.
RIDGE_ROW = 10
PIT = (24, 22)
SPIKE = (24, 8)


def ridge_heights(n=33, scale=SCALE):
    """A seeded int16 plane with a ridge along RIDGE_ROW, a pit at PIT and a
    single spike at SPIKE, steep enough that both erosion passes change it.
    ``scale`` is the map's height scale: the features are sized in world units
    and converted to int16 heights with it."""
    rng = np.random.default_rng(7)
    rows, cols = np.mgrid[0:n, 0:n].astype(np.float64)
    world = rng.normal(0.0, 2.0, (n, n))
    world += 60.0 * np.exp(-((rows - RIDGE_ROW) / 2.5) ** 2)
    world -= 50.0 * np.exp(-(((rows - PIT[0]) ** 2 + (cols - PIT[1]) ** 2) / 2.0 ** 2))
    world[SPIKE] += 120.0
    return np.clip(np.rint(world / scale), -32768, 32767).astype(np.int16)


SLOTS = ("grass", "rock", "sand", "snow")


def generator_map(tmp_path, n=33, *, slots=SLOTS, protect=(), locked=(), heights=None, layers=None,
                  passability=None, objects=()):
    """An editable n x n land map through ``editing_helpers.make_editable_map``:
    ``slots`` names slots 0 onwards (the rest unnamed), ``locked`` slots carry
    the layer lock, and each polygon of ``protect`` (world corners) is a protect
    region in its sidecar, saved so the map starts clean. The heights default
    to ``ridge_heights(n)``, the layers to slot 0 and the passability to Clear;
    ``objects`` are object records (``fx.modern_object_record``)."""
    from editing_helpers import make_editable_map
    from tededit.sidecar import ProtectRegion, Sidecar
    names = list(slots) + [""] * (64 - len(slots))
    lock = [1 if slot in locked else 0 for slot in range(64)]
    heights = ridge_heights(n) if heights is None else heights
    doc = make_editable_map(tmp_path, heights, layers=layers, names=names, lock=lock, passability=passability,
                            objects=objects)
    if protect:
        regions = tuple(ProtectRegion(f"Region {i}", tuple(map(tuple, polygon)))
                        for i, polygon in enumerate(protect, 1))
        doc.set_sidecar(Sidecar(regions), label="Protect region")
        doc.save()
    return doc


HELD_MS = 3_600_000             # a debounce interval no test reaches: tests fire it themselves


class Jobs(list):
    """The background jobs a window started, as (name, operation, deliver)."""

    def names(self):
        return [name for name, *_ in self]

    def take(self, name=None):
        """The latest job (of ``name``, "generators.erosion" or a kind),
        removed from the list."""
        for index in range(len(self) - 1, -1, -1):
            job_name = self[index][0]
            if name is None or job_name == name or job_name == f"generators.{name}":
                return self.pop(index)
        raise AssertionError(f"no {name or ''} job among {self.names()}")

    @staticmethod
    def deliver(job, result=None):
        """Hand ``job``'s result to its delivery: the operation's own unless
        ``result`` is given."""
        _name, operation, delivered = job
        return delivered(operation() if result is None else result)


def hold_debounce(window):
    """The generators' debounces fire only through ``fire``: on a loaded
    machine 300 ms could pass inside one processEvents."""
    for timer in window.controllers.generators._timers.values():
        timer.setInterval(HELD_MS)


def fire(window, kind):
    """Fire ``kind``'s debounce once (its slot, through the timer's signal);
    False when it was not armed."""
    timer = window.controllers.generators._timers[kind]
    if not timer.isActive():
        return False
    timer.stop()
    timer.timeout.emit()
    return True


def jobs(window, monkeypatch):
    """The window's ``run_background`` recorded (nothing runs until a test
    delivers), with the generators' debounces held."""
    hold_debounce(window)
    found = Jobs()

    def record(name, operation, deliver):
        found.append((name, operation, deliver))
        return name
    monkeypatch.setattr(window, "run_background", record)
    return found


def doc_state(doc):
    """(sha256 of preview_bytes, undo labels, dirty, sha256 of the terrain
    planes) for the byte-identical assertions: preview_bytes stage brush
    planes only at save, so the planes are hashed too."""
    planes = hashlib.sha256()
    for name in ("heights", "layers", "passability"):
        plane = getattr(doc, name)
        planes.update(b"-" if plane is None else plane.tobytes())
    return (hashlib.sha256(doc.preview_bytes).hexdigest(), tuple(doc.history.labels), bool(doc.dirty),
            planes.hexdigest())
