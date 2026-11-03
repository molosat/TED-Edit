"""The shared XML parse: one per install view, waited on, keyed by the XML's
identity, indexing the engine's GameObject registry (GAMEOBJECTFILES.XML's
files in <File> order, the first registration of a name winning)."""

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
    files = [(r"DATA\XML\Types.xml", TYPES), (r"DATA\XML\FactionFiles.xml", FACTION_FILES),
             (r"DATA\XML\Factions.xml", FACTIONS), *extra]
    if game_files is not None:
        files.append((r"DATA\XML\GameObjectFiles.xml", game_files))
    (root / "Data/config.meg").write_bytes(meg.build(files))
    (root / "Data/MegaFiles.xml").write_text("<MegaFiles><File>config.meg</File></MegaFiles>")
    return root


def canonical(element):
    return (element.tag.upper(), sorted((k.upper(), v) for k, v in element.attrib.items()),
            (element.text or "").strip(), [canonical(c) for c in element.children])


def test_definitions_index_the_registered_files_once_per_view(tmp_path, meg, parses):
    """Only GAMEOBJECTFILES.XML and the files it lists are parsed. ZLater.xml
    is in no <File> entry, so its "shared" is ignored: before the engine's
    rule the alphabetically later file won (and this test asserted it)."""
    root = install(tmp_path, meg, extra=[(r"DATA\XML\ZLater.xml", b'<Root><Type Name="shared"><Scale_Factor>2</Scale_Factor></Type></Root>')])
    synth = import_kernel_module("ted_object_synth")
    game = gd.GameData(root, patches=False)
    # The kernel follows the registry too (an earlier kernel change): the listing
    # offers ZLater.xml, but only GAMEOBJECTFILES.XML and Types.xml are read.
    expected = synth.load_definitions(game.read, lambda: game.list("DATA/XML/*.XML"))
    assert len(parses) == 2
    shared = defs.definitions(game)
    assert len(parses) == 4
    assert list(shared) == list(expected) == ["PROP_A", "SHARED"]
    assert all(canonical(shared[name]) == canonical(expected[name]) for name in expected)
    assert shared["SHARED"].children[0].tag.upper() == "LAND_MODEL_NAME"
    assert defs.definitions(gd.GameData(root, patches=False)) is shared
    parsed = defs.parsed_xml(game)
    assert list(parsed.roots) == ["DATA/XML/GAMEOBJECTFILES.XML", "DATA/XML/TYPES.XML"]
    assert parsed.origins == {"PROP_A": "DATA/XML/TYPES.XML", "SHARED": "DATA/XML/TYPES.XML"}
    assert parsed.missing == ()
    assert len(parses) == 4


def test_views_and_changed_xml_parse_separately(tmp_path, meg, parses):
    root = install(tmp_path, meg)
    (root / "Data/Patch.meg").write_bytes(meg.build([(r"DATA\XML\Types.xml", b'<Root><Type Name="PATCHED"/></Root>')]))
    editor, game = defs.definitions(gd.GameData(root, patches=False)), defs.definitions(gd.GameData(root))
    assert "PATCHED" not in editor and "PATCHED" in game
    assert len(parses) == 4
    assert defs.definitions(gd.GameData(root, patches=False)) is editor
    assert defs.definitions(gd.GameData(root)) is game
    assert len(parses) == 4
    (root / "Data/config.meg").write_bytes(meg.build([(r"DATA\XML\Types.xml", b'<Root><Type Name="CHANGED"/></Root>'),
                                                      (r"DATA\XML\GameObjectFiles.xml", GAME_FILES)]))
    assert "CHANGED" in defs.definitions(gd.GameData(root, patches=False))
    assert len(parses) == 6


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
    assert len(parses) == 2


def test_reader_without_identity_is_parsed_each_time(parses):
    class Fake:
        def read(self, path):
            if path == defs.GAME_OBJECT_FILES:
                raise FileNotFoundError(path)
            return TYPES

        def list(self, pattern):
            return ["DATA/XML/TYPES.XML"]

    first, second = defs.definitions(Fake()), defs.definitions(Fake())
    assert list(first) == list(second) == ["PROP_A", "SHARED"]
    assert first is not second
    assert len(parses) == 2


def test_winners_of_no_names_reads_nothing(parses):
    class Reader:
        def read(self, path):
            raise AssertionError(path)

        def list(self, pattern):
            raise AssertionError(pattern)

    assert defs.winners(Reader(), []) == {}
    assert parses == []


def test_catalogue_object_assets_and_fingerprints_share_the_parse(tmp_path, meg, parses):
    pytest.importorskip("PySide6")
    from tededit.d3d.objects import ObjectAssetCache, ObjectRequest, load_object_assets
    from tededit.thumbnails.identity import fingerprint_choices, policy
    from tededit.ui.background import build_xml_catalogue
    root = install(tmp_path, meg)
    catalogue = build_xml_catalogue(root)
    assert catalogue.names == ("PROP_A", "SHARED")
    # The registry and its one file once, plus FACTIONFILES and FACTIONS for the faction list.
    assert len(parses) == 4
    data, xml = gd.GameData(root), gd.GameData(root, patches=False)
    cache = ObjectAssetCache()
    assets = load_object_assets(data, ObjectRequest("land", (gd.type_crc("PROP_A"),)), cache, xml_gamedata=xml)
    assert cache.definitions is catalogue.definitions
    assert assets.types[gd.type_crc("PROP_A")].name == "PROP_A"
    assert len(parses) == 6   # the object loader's own faction colours
    rows = fingerprint_choices(policy(data), policy(xml), [("PROP_A", "land")], "fake-1", tmp_path / "hashes")
    assert len(rows) == 1 and rows[0][0] == "PROP_A"
    assert len(parses) == 6


def test_a_missing_listed_file_is_skipped_and_recorded(tmp_path, meg):
    """A <File> no layer supplies defines nothing; the rest still load. The
    catalogue used to fail outright here, which emptied the Add Object list
    of vanilla EaW's editor view (its GAMEOBJECTFILES.XML lists eleven
    CIN_*.XML files only the patch archives ship) and of a community mod."""
    pytest.importorskip("PySide6")
    from tededit.ui.background import build_xml_catalogue
    root = install(tmp_path, meg, game_files=b"<Root><File>Absent.xml</File><File>Types.xml</File></Root>")
    assert build_xml_catalogue(root).names == ("PROP_A", "SHARED")
    parsed = defs.parsed_xml(gd.GameData(root, patches=False))
    assert parsed.missing == ("DATA/XML/ABSENT.XML",)
    assert list(parsed.roots) == ["DATA/XML/GAMEOBJECTFILES.XML", "DATA/XML/TYPES.XML"]


def _type(name, scale, variant=None):
    parent = f"<Variant_Of_Existing_Type>{variant}</Variant_Of_Existing_Type>" if variant else ""
    return f'<Type Name="{name}">{parent}<Scale_Factor>{scale}</Scale_Factor></Type>'.encode()


def _scale(element):
    return next(c.text for c in element.children if c.tag.upper() == "SCALE_FACTOR")


def test_the_first_registration_of_a_name_wins_in_file_order(tmp_path, meg):
    """Zebra.xml is listed before Alpha.xml: <File> order decides, not the
    alphabet, and the first registration wins (the engine's unique-key
    insert). Within one file the first node wins too."""
    zebra = b"<Root>" + _type("DUP", 1) + _type("ZEBRA_ONLY", 3) + _type("ZEBRA_ONLY", 4) + b"</Root>"
    alpha = b"<Root>" + _type("dup", 2) + _type("ALPHA_ONLY", 5) + b"</Root>"
    root = install(tmp_path, meg, game_files=b"<Root><File>Zebra.xml</File><File>sub\\Alpha.xml</File></Root>",
                   extra=[(r"DATA\XML\Zebra.xml", zebra), (r"DATA\XML\SUB\Alpha.xml", alpha)])
    parsed = defs.parsed_xml(gd.GameData(root, patches=False))
    assert list(parsed.definitions) == ["DUP", "ZEBRA_ONLY", "ALPHA_ONLY"]
    assert _scale(parsed.definitions["DUP"]) == "1" and _scale(parsed.definitions["ZEBRA_ONLY"]) == "3"
    assert parsed.origins == {"DUP": "DATA/XML/ZEBRA.XML", "ZEBRA_ONLY": "DATA/XML/ZEBRA.XML",
                              "ALPHA_ONLY": "DATA/XML/SUB/ALPHA.XML"}
    assert "PROP_A" not in parsed.definitions     # Types.xml is no longer listed


def test_a_name_only_in_an_unlisted_file_is_ignored(tmp_path, meg):
    root = install(tmp_path, meg, extra=[(r"DATA\XML\Unlisted.xml", b"<Root>" + _type("UNLISTED", 1) + b"</Root>")])
    parsed = defs.parsed_xml(gd.GameData(root, patches=False))
    assert "UNLISTED" not in parsed.definitions and "DATA/XML/UNLISTED.XML" not in parsed.roots


def test_variant_of_a_duplicated_name_resolves_to_the_winning_definition(tmp_path, meg):
    """Variant_Of_Existing_Type looks the parent up by name, so it inherits
    from the first registration (scale 1), never the later duplicate."""
    first = b"<Root>" + _type("PARENT", 1) + b"</Root>"
    later = b"<Root>" + _type("PARENT", 2) + _type("CHILD", "", variant="Parent") + b"</Root>"
    root = install(tmp_path, meg, game_files=b"<Root><File>First.xml</File><File>Later.xml</File></Root>",
                   extra=[(r"DATA\XML\First.xml", first), (r"DATA\XML\Later.xml", later)])
    synth = import_kernel_module("ted_object_synth")
    definitions = defs.definitions(gd.GameData(root, patches=False))
    chain = synth._type_chain(definitions, "CHILD")
    assert [e.attrib["Name"] for e in chain] == ["CHILD", "PARENT"]
    assert chain[1] is definitions["PARENT"] and _scale(chain[1]) == "1"


def test_a_mod_s_registry_replaces_the_base_one(tmp_path, meg):
    """A mod's GAMEOBJECTFILES.XML replaces the base game's whole (file-level
    override): its list decides which files count, each resolved through
    the layers, so a base file the mod no longer lists defines nothing and
    a listed path the mod ships is read from the mod."""
    root = install(tmp_path, meg, game_files=b"<Root><File>Types.xml</File><File>Base_Only.xml</File></Root>",
                   extra=[(r"DATA\XML\Base_Only.xml", b"<Root>" + _type("BASE_ONLY", 1) + b"</Root>")])
    mod = tmp_path / "mods" / "MyMod"
    (mod / "Data/XML").mkdir(parents=True)
    (mod / "Data/XML/GameObjectFiles.xml").write_bytes(b"<Root><File>Mod.xml</File><File>Types.xml</File></Root>")
    (mod / "Data/XML/Mod.xml").write_bytes(b"<Root>" + _type("SHARED", 9) + _type("MOD_ONLY", 1) + b"</Root>")
    parsed = defs.parsed_xml(gd.GameData(root, patches=False, mods=(mod,)))
    assert list(parsed.definitions) == ["SHARED", "MOD_ONLY", "PROP_A"]
    assert _scale(parsed.definitions["SHARED"]) == "9"          # Mod.xml is registered first
    assert parsed.origins["PROP_A"] == "DATA/XML/TYPES.XML"     # the base file, still listed
    assert "BASE_ONLY" not in parsed.definitions
    # Without the mod the base registry applies.
    base = defs.parsed_xml(gd.GameData(root, patches=False))
    assert list(base.definitions) == ["PROP_A", "SHARED", "BASE_ONLY"]


def test_without_a_registry_every_listed_xml_counts_first_wins(tmp_path, meg):
    """No GAMEOBJECTFILES.XML (a partial Data folder, tests' fakes): every
    DATA/XML/*.XML in listing order, the first registration still winning."""
    root = install(tmp_path, meg, game_files=None,
                   extra=[(r"DATA\XML\A.xml", b"<Root>" + _type("SHARED", 1) + b"</Root>")])
    parsed = defs.parsed_xml(gd.GameData(root, patches=False))
    assert defs.GAME_OBJECT_FILES not in parsed.roots
    assert parsed.origins["SHARED"] == "DATA/XML/A.XML" and _scale(parsed.definitions["SHARED"]) == "1"
    assert parsed.origins["PROP_A"] == "DATA/XML/TYPES.XML"
    assert "REBEL" in parsed.definitions    # every named node of every file, as before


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
