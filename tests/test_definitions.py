"""The shared XML parse: one per install view, waited on, keyed by the XML's identity."""

import threading
import time

import pytest

from tededit import definitions as defs
from tededit import gamedata as gd
from tededit.kernel import KernelNotFound, import_kernel_module


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    defs.forget_parsed_xml()


@pytest.fixture
def meg():
    try:
        return import_kernel_module("meg_format")
    except KernelNotFound as exc:
        pytest.skip(str(exc))


@pytest.fixture
def parses(monkeypatch):
    """Paths-less count of tolerant parses, by the bytes' first tag."""
    parser = import_kernel_module("xml_tolerant")
    calls = []
    original = parser.parse_bytes

    def counted(data, *args, **kwargs):
        calls.append(data)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(parser, "parse_bytes", counted)
    return calls


TYPES = (b'<Root><Type Name="PROP_A"><Land_Model_Name>prop.alo</Land_Model_Name></Type>'
         b'<Type Name="SHARED"><Land_Model_Name>a.alo</Land_Model_Name></Type></Root>')
GAME_FILES = b"<Root><File>Types.xml</File></Root>"
FACTION_FILES = b"<Root><File>Factions.xml</File></Root>"
FACTIONS = b'<Root><Faction Name="Rebel"/></Root>'


def install(tmp_path, meg, *, extra=(), game_files=GAME_FILES):
    root = tmp_path / "corruption"
    (root / "Data").mkdir(parents=True)
    files = [(r"DATA\XML\Types.xml", TYPES), (r"DATA\XML\GameObjectFiles.xml", game_files),
             (r"DATA\XML\FactionFiles.xml", FACTION_FILES), (r"DATA\XML\Factions.xml", FACTIONS), *extra]
    (root / "Data/config.meg").write_bytes(meg.build(files))
    (root / "Data/MegaFiles.xml").write_text("<MegaFiles><File>config.meg</File></MegaFiles>")
    return root


def canonical(element):
    return (element.tag.upper(), sorted((k.upper(), v) for k, v in element.attrib.items()),
            (element.text or "").strip(), [canonical(c) for c in element.children])


def test_definitions_match_the_kernel_and_parse_once_per_view(tmp_path, meg, parses):
    root = install(tmp_path, meg, extra=[(r"DATA\XML\ZLater.xml", b'<Root><Type Name="shared"><Scale_Factor>2</Scale_Factor></Type></Root>')])
    synth = import_kernel_module("ted_object_synth")
    game = gd.GameData(root, patches=False)
    expected = synth.load_definitions(game.read, lambda: game.list("DATA/XML/*.XML"))
    assert len(parses) == 5
    shared = defs.definitions(game)
    assert len(parses) == 10
    assert list(shared) == list(expected)
    assert all(canonical(shared[name]) == canonical(expected[name]) for name in expected)
    assert shared["SHARED"].children[0].tag.upper() == "SCALE_FACTOR"
    assert defs.definitions(gd.GameData(root, patches=False)) is shared
    assert defs.parsed_xml(game).roots.keys() == {"DATA/XML/FACTIONFILES.XML", "DATA/XML/FACTIONS.XML",
                                                  "DATA/XML/GAMEOBJECTFILES.XML", "DATA/XML/ZLATER.XML",
                                                  "DATA/XML/TYPES.XML"}
    assert len(parses) == 10


def test_views_and_changed_xml_parse_separately(tmp_path, meg, parses):
    root = install(tmp_path, meg)
    (root / "Data/Patch.meg").write_bytes(meg.build([(r"DATA\XML\Types.xml", b'<Root><Type Name="PATCHED"/></Root>')]))
    editor, game = defs.definitions(gd.GameData(root, patches=False)), defs.definitions(gd.GameData(root))
    assert "PATCHED" not in editor and "PATCHED" in game
    assert len(parses) == 8
    assert defs.definitions(gd.GameData(root, patches=False)) is editor
    assert defs.definitions(gd.GameData(root)) is game
    assert len(parses) == 8
    (root / "Data/config.meg").write_bytes(meg.build([(r"DATA\XML\Types.xml", b'<Root><Type Name="CHANGED"/></Root>')]))
    assert "CHANGED" in defs.definitions(gd.GameData(root, patches=False))
    assert len(parses) == 9


def test_waiters_share_one_parse(tmp_path, meg, parses, monkeypatch):
    root = install(tmp_path, meg)
    parser = import_kernel_module("xml_tolerant")
    slow = parser.parse_bytes

    def slower(data, *args, **kwargs):
        time.sleep(0.02)
        return slow(data, *args, **kwargs)

    monkeypatch.setattr(parser, "parse_bytes", slower)
    gate = threading.Barrier(4)
    results = []

    def consumer():
        gate.wait()
        results.append(defs.definitions(gd.GameData(root, patches=False)))

    threads = [threading.Thread(target=consumer) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4 and all(result is results[0] for result in results)
    assert len(parses) == 4


def test_reader_without_identity_is_parsed_each_time(parses):
    class Fake:
        def read(self, path):
            return TYPES

        def list(self, pattern):
            return ["DATA/XML/TYPES.XML"]

    first, second = defs.definitions(Fake()), defs.definitions(Fake())
    assert list(first) == list(second) == ["PROP_A", "SHARED"]
    assert first is not second
    assert len(parses) == 2


def test_catalogue_object_assets_and_fingerprints_share_the_parse(tmp_path, meg, parses):
    pytest.importorskip("PySide6")
    from tededit.d3d.objects import ObjectAssetCache, ObjectRequest, load_object_assets
    from tededit.thumbnails.identity import fingerprint_choices, policy
    from tededit.ui.background import build_xml_catalogue
    root = install(tmp_path, meg)
    catalogue = build_xml_catalogue(root)
    assert catalogue.names == ("PROP_A", "SHARED")
    # Four XML files once, plus FACTIONFILES and FACTIONS for the faction list.
    assert len(parses) == 6
    data, xml = gd.GameData(root), gd.GameData(root, patches=False)
    cache = ObjectAssetCache()
    assets = load_object_assets(data, ObjectRequest("land", (gd.type_crc("PROP_A"),)), cache, xml_gamedata=xml)
    assert cache.definitions is catalogue.definitions
    assert assets.types[gd.type_crc("PROP_A")].name == "PROP_A"
    assert len(parses) == 8   # the object loader's own faction colours
    rows = fingerprint_choices(policy(data), policy(xml), [("PROP_A", "land")], "fake-1", tmp_path / "hashes")
    assert len(rows) == 1 and rows[0][0] == "PROP_A"
    assert len(parses) == 8


def test_catalogue_still_fails_on_a_missing_listed_file(tmp_path, meg):
    pytest.importorskip("PySide6")
    from tededit.ui.background import build_xml_catalogue
    root = install(tmp_path, meg, game_files=b"<Root><File>Absent.xml</File></Root>")
    with pytest.raises(FileNotFoundError):
        build_xml_catalogue(root)


class _View:
    """A minimal install view with an identity; ``during`` runs while the
    identity is being worked out (a stale warm-up task mid-flight)."""
    def __init__(self, key, during=None):
        self.key, self.during = key, during

    def _cache_key(self):
        if self.during is not None:
            self.during()
        return self.key

    def list(self, pattern):
        return []

    def read(self, path):
        raise FileNotFoundError(path)


def test_a_parse_begun_before_a_forget_is_never_cached(monkeypatch):
    """A game switch forgets every parse; a warm-up task of the old game
    still working out its identity must not put its parse back (a review
    lr2 #4). Its caller still gets the parse; later calls are cached."""
    stale = defs.parsed_xml(_View("old-game", during=defs.forget_parsed_xml))
    assert stale.definitions == {} and "old-game" not in defs._ENTRIES
    fresh = defs.parsed_xml(_View("new-game"))
    assert defs.parsed_xml(_View("new-game")) is fresh and "new-game" in defs._ENTRIES
