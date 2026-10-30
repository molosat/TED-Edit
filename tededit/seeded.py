"""The seeded random stream every Phase 7 random choice draws from (P7-D7).

A stream is keyed by a tool's seed setting and the document's gesture
counter, so one seed gives the same jitter, headings and types in every
process; Python's salted ``hash()`` never seeds it."""

import zlib

import numpy as np


def rng_for(seed: int, gesture: int) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{int(seed)}:{int(gesture)}".encode()))


def rng_for_stream(seed: int, gesture: int, stream: str) -> np.random.Generator:
    """A second stream of the same gesture, named ``stream`` (the Z spread's
    "z", M9 Decision 4): drawing from it never moves ``rng_for``'s draws."""
    return np.random.default_rng(zlib.crc32(f"{int(seed)}:{int(gesture)}:{stream}".encode()))
