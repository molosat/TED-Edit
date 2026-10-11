"""Bit-exact executable golden vectors and camera-local shake evaluation."""
import json
import struct
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from eaw_formats.tec_format import ShakeKey
from eaw_formats.tec_shake import (
    PERM, ShakeSample, envelope, f32, fractal3, noise3,
    shake_key_offset, shake_offset,
)


GOLDEN = json.loads((Path(__file__).parent / "data" / "tec_shake_golden.json")
                    .read_text(encoding="utf-8"))


def decode(bits):
    return struct.unpack("<f", bytes.fromhex(bits))[0]


@pytest.mark.parametrize("function,name", [
    (noise3, "noise3"), (fractal3, "fractal3"), (envelope, "envelope"),
])
def test_executable_golden_vectors(function, name):
    assert GOLDEN[name]
    for inputs, output in GOLDEN[name]:
        result = function(*(decode(bits) for bits in inputs))
        assert struct.pack("<f", result) == bytes.fromhex(output), (name, inputs)


def test_reference_permutation():
    assert isinstance(PERM, bytes)
    assert len(PERM) == 512
    assert PERM[:256] == PERM[256:]
    assert set(PERM[:256]) == set(range(256))


@pytest.mark.parametrize("frame", [9, 10, 161])
def test_default_key_zero_before_start_at_start_and_after_end(frame):
    assert shake_key_offset(ShakeKey(frame=10), frame) == ShakeSample(0.0, 0.0, 0.0)


def test_default_key_midpoint_has_both_offsets_and_no_roll():
    sample = shake_key_offset(ShakeKey(), 75)
    assert sample.right != 0.0
    assert sample.up != 0.0
    assert sample.roll == 0.0


def test_identical_overlapping_keys_add_with_float32_rounding():
    key = ShakeKey(frame=10)
    one = shake_key_offset(key, 85)
    two = shake_offset([key, key], 85)
    assert struct.pack("<f", two.right) == struct.pack("<f", f32(one.right + one.right))
    assert struct.pack("<f", two.up) == struct.pack("<f", f32(one.up + one.up))
    assert two.roll == 0.0


@pytest.mark.parametrize("duration", [0, -1])
def test_nonpositive_duration_is_zero(duration):
    assert shake_key_offset(ShakeKey(duration=duration), 0) == ShakeSample(0.0, 0.0, 0.0)


def test_empty_sum_is_zero():
    assert shake_offset([], 75) == ShakeSample(0.0, 0.0, 0.0)


def test_sample_is_frozen():
    sample = ShakeSample(0.0, 0.0, 0.0)
    with pytest.raises(FrozenInstanceError):
        sample.right = 1.0
