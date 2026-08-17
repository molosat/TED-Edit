"""EAW_INSTALL-gated corpus gates. Skips cleanly with no
game installed; a skip is never a pass. No map bytes are written anywhere."""
import os
from pathlib import Path

import pytest

from eaw_formats import meg_format
from eaw_formats.ted_format import parse


def _ted_entries(archive_path: Path):
    meg = meg_format.parse(archive_path.read_bytes())
    return meg, [e for e in meg.entries if e.name.upper().endswith(".TED")]


def _roundtrip_archive(archive_path: Path):
    meg, entries = _ted_entries(archive_path)
    assert entries, f"no .TED entries in {archive_path.name}"
    failures = []
    for e in entries:
        data = meg.read(e)
        try:
            ted = parse(data)
        except Exception as exc:  # noqa: BLE001 -- collect, then report all
            failures.append(f"{e.name}: parse failed: {exc}")
            continue
        if ted.to_bytes(use_cache=False) != data:
            failures.append(f"{e.name}: re-encode differs")
    assert not failures, "\n".join(failures)
    return len(entries)


def _archives_in(data_dir: Path) -> list[Path]:
    found = [p for p in data_dir.iterdir()
             if p.name.lower() in ("maps.meg", "patch.meg", "patch2.meg")]
    if not found:
        pytest.skip(f"no map archives in {data_dir}")
    return found


def test_foc_base_corpus_roundtrips(foc_data):
    total = sum(_roundtrip_archive(p) for p in _archives_in(foc_data))
    print(f"FoC .TED entries round-tripped: {total}")


def test_eaw_base_corpus_roundtrips(eaw_data):
    total = sum(_roundtrip_archive(p) for p in _archives_in(eaw_data))
    print(f"EaW .TED entries round-tripped: {total}")


def test_mod_corpus_triage():
    """Robustness corpus (s7.3): loose mod maps, run second. Failures here are
    triaged, not dismissed. Gated separately: set EAW_MOD_MAPS to a directory."""
    root = os.environ.get("EAW_MOD_MAPS")
    if not root:
        pytest.skip("set EAW_MOD_MAPS to a directory of loose .ted files")
    files = sorted(Path(root).rglob("*.ted")) + sorted(Path(root).rglob("*.TED"))
    assert files, f"no .ted files under {root}"
    bad = []
    for f in files:
        data = f.read_bytes()
        try:
            if parse(data).to_bytes(use_cache=False) != data:
                bad.append(f"{f.name}: re-encode differs")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{f.name}: {exc}")
    assert not bad, f"{len(bad)}/{len(files)} failed triage:\n" + "\n".join(bad[:40])
