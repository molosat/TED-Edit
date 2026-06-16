import pytest
from pathlib import Path
from eaw_formats import meg_format as M
from eaw_formats import dat_format as D
from eaw_formats.crc import eaw_crc32

def test_config_meg_header_and_crc_match(foc_data: Path):
    arch = M.parse((foc_data / "config.meg").read_bytes())
    assert len(arch.entries) > 0
    mismatches = [e.name for e in arch.entries if e.crc != eaw_crc32(e.name)]
    assert mismatches == [], f"CRC algorithm wrong for: {mismatches[:5]}"
    crcs = [e.crc for e in arch.entries]
    assert crcs == sorted(crcs)

def test_extract_repack_reextract_is_identical(foc_data: Path):
    src = (foc_data / "shaders.meg")
    if not src.exists():
        pytest.skip("shaders.meg not present")
    a = M.parse(src.read_bytes())
    original = {e.name: a.read(e) for e in a.entries}
    repacked = M.build(list(original.items()))
    b = M.parse(repacked)
    assert {e.name: b.read(e) for e in b.entries} == original

def test_master_text_dat_parses(foc_data: Path):
    text_dir = foc_data / "Text"
    cands = list(text_dir.glob("*.dat")) if text_dir.exists() else []
    master = next((c for c in cands if "mastertextfile" in c.name.lower()), None)
    if master:
        raw = master.read_bytes()
    else:
        arch = M.parse((foc_data / "config.meg").read_bytes())
        hits = [e for e in arch.entries if "MASTERTEXTFILE" in e.name.upper() and e.name.upper().endswith(".DAT")]
        if not hits:
            pytest.skip("no MasterTextFile.dat found loose or in config.meg")
        raw = arch.read(hits[0])
    entries = D.parse(raw)
    assert len(entries) > 0
    assert any(e.key.upper().startswith("TEXT_") for e in entries)
    assert all(isinstance(e.value, str) for e in entries)
