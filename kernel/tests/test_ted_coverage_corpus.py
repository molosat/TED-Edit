"""EAW_INSTALL-gated: every shipped .TED and .TEC unit is decoded (format research exit)."""
import collections
import os

import pytest

from eaw_formats import meg_format, ted_coverage
from eaw_formats.ted_format import parse
from test_ted_corpus import _archives_in


pytestmark = pytest.mark.skipif(
    not os.environ.get("EAW_INSTALL"), reason="set EAW_INSTALL to run shipped-unit coverage")


def _opaque(data_dir):
    out = collections.Counter()
    for archive in _archives_in(data_dir):
        meg = meg_format.parse(archive.read_bytes())
        for e in meg.entries:
            if e.name.upper().endswith((".TED", ".TEC")):
                out.update(ted_coverage.opaque_units(parse(meg.read(e))))
    return out


def test_foc_corpus_units_are_decoded(foc_data):
    left = _opaque(foc_data)
    print(f"FoC opaque units: {sum(left.values())} in {len(left)} kind(s): {left.most_common(15)}")
    assert not left


def test_eaw_corpus_units_are_decoded(eaw_data):
    left = _opaque(eaw_data)
    print(f"EaW opaque units: {sum(left.values())} in {len(left)} kind(s): {left.most_common(15)}")
    assert not left
