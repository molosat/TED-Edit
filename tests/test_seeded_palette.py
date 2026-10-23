"""The seeded random stream and the weighted palette (P7-D7, Decisions 8 and 9), Qt-free."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tededit import kernel, palette, seeded
from tededit.document import MapDocument
from editing_helpers import flat_map  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def test_rng_for_is_stable_across_processes():
    here = seeded.rng_for(7, 3).random(5).tolist()
    code = "from tededit import seeded; print(repr(seeded.rng_for(7, 3).random(5).tolist()))"
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONHASHSEED="12345")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         cwd=ROOT, check=True).stdout
    assert eval(out) == here
    # The documented construction, not Python's salted hash().
    import zlib
    assert here == np.random.default_rng(zlib.crc32(b"7:3")).random(5).tolist()
    assert seeded.rng_for(7, 4).random() != seeded.rng_for(7, 3).random()
    assert seeded.rng_for(8, 3).random() != seeded.rng_for(7, 3).random()


def test_gesture_counter_increments_and_resets_on_open(flat_map):
    doc = flat_map
    assert doc.gesture_counter == 0
    assert doc.next_gesture() == 1
    assert doc.next_gesture() == 2
    assert doc.gesture_counter == 2
    # Not saved: a reopened map starts again.
    reopened = MapDocument.from_bytes(doc.original_bytes, doc.path)
    assert reopened.gesture_counter == 0
    assert reopened.next_gesture() == 1
    assert not doc.dirty


class Draws:
    """A stand-in stream for the kernel: hands out recorded uniforms."""

    def __init__(self, values):
        self.values = list(values)

    def random(self):
        return self.values.pop(0)


def test_palette_weights_follow_kernel_weighted_choice():
    populate = kernel.import_kernel_module("ted_populate")
    entries = (("Prop_Tree_B", 30), ("prop_rock_a", 5), ("PROP_BUSH", 65), ("Prop_Crate", 1))
    pal = palette.Palette(entries)
    names = {name.upper(): name for name, _w in entries}
    weights = {name.upper(): weight for name, weight in entries}
    picks = pal.choose(seeded.rng_for(3, 1), 400)
    uniforms = seeded.rng_for(3, 1).random(400)
    expected = [names[populate.weighted_choice(Draws([u]), weights)] for u in uniforms]
    assert picks == expected
    # Heavier entries turn up more often.
    assert picks.count("PROP_BUSH") > picks.count("Prop_Tree_B") > picks.count("prop_rock_a")
    # Boundary draws: exactly the cumulative rule (strictly exceeds u * total).
    for u in (0.0, 0.25, 0.5, 0.999999, 1 / 101, 31 / 101, 36 / 101):
        assert pal.pick(u) == names[populate.weighted_choice(Draws([u]), weights)]


def test_palette_rejects_weight_outside_1_100_and_empty_choose():
    for bad in (0, 101, -3, 2.5):
        with pytest.raises(ValueError):
            palette.Palette((("A", bad),))
    with pytest.raises(ValueError):
        palette.Palette((("", 5),))
    with pytest.raises(ValueError):
        palette.Palette((("A", 5), ("a", 7)))
    with pytest.raises(ValueError):
        palette.Palette(()).choose(seeded.rng_for(1, 1), 3)
    assert palette.Palette(()).choose(seeded.rng_for(1, 1), 0) == []
    assert palette.Palette((("A", 1), ("B", 100))).choose(seeded.rng_for(1, 1), 0) == []


def test_palette_edits_return_new_palettes():
    pal = palette.Palette(())
    pal = pal.add("Prop_A")
    pal = pal.add("Prop_B", 40)
    assert pal.entries == (("Prop_A", 50), ("Prop_B", 40))
    assert pal.add("prop_a", 10).entries == (("Prop_A", 10), ("Prop_B", 40))
    assert pal.remove("PROP_A").entries == (("Prop_B", 40),)
    assert pal.with_weight("Prop_B", 100).entries == (("Prop_A", 50), ("Prop_B", 100))
    assert not palette.Palette(()) and pal
    assert palette.Palette.from_text(pal.to_text()) == pal
    assert palette.Palette.from_text("garbage;;Prop_A=x") == palette.Palette(())
