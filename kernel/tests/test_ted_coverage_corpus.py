"""EAW_INSTALL-gated checks of scanned map archives: TED files have zero
opaque units; TEC files, when found, retain at least one opaque unit kind.
The cinematics archive containing shipped TECs is not included in this scan.
"""
import collections
import os

import pytest

from eaw_formats import meg_format, ted_coverage
from eaw_formats.ted_format import parse
from test_ted_corpus import _archives_in


pytestmark = pytest.mark.skipif(
    not os.environ.get("EAW_INSTALL"), reason="set EAW_INSTALL to run shipped-unit coverage")


def _opaque(data_dir, extension=".TED"):
    out = collections.Counter()
    found = 0
    for archive in _archives_in(data_dir):
        meg = meg_format.parse(archive.read_bytes())
        for e in meg.entries:
            if e.name.upper().endswith(extension):
                found += 1
                out.update(ted_coverage.opaque_units(parse(meg.read(e))))
    return found, out


def test_foc_corpus_units_are_decoded(foc_data):
    found, left = _opaque(foc_data)
    assert found, "no .TED files found in the scanned map archives"
    print(f"FoC opaque units: {sum(left.values())} in {len(left)} kind(s): {left.most_common(15)}")
    assert not left


def test_eaw_corpus_units_are_decoded(eaw_data):
    found, left = _opaque(eaw_data)
    assert found, "no .TED files found in the scanned map archives"
    print(f"EaW opaque units: {sum(left.values())} in {len(left)} kind(s): {left.most_common(15)}")
    assert not left


@pytest.mark.parametrize("data_fixture", ["foc_data", "eaw_data"])
def test_tec_corpus_retains_opaque_unit_kinds(data_fixture, request):
    found, left = _opaque(request.getfixturevalue(data_fixture), ".TEC")
    if not found:
        pytest.skip("no .TEC files found in scanned map archives; "
                    "cinematics archive is not scanned")
    assert left, "scanned .TEC files must retain at least one opaque unit kind"
