# tools/tests/test_xmlsrc.py
import pytest
from eaw_formats.xmlsrc import parse_string, parse_bytes, XmlParseError


SAMPLE = b"""<?xml version="1.0"?>
<Projectiles>
  <Projectile Name="Proj_A">
    <Damage_Type>Damage_Star</Damage_Type>
  </Projectile>
</Projectiles>
"""


def test_parses_tree_with_lines():
    root = parse_string(SAMPLE.decode("ascii"))
    assert root.tag == "Projectiles"
    assert root.line == 2
    proj = root.children[0]
    assert proj.tag == "Projectile"
    assert proj.attrib["Name"] == "Proj_A"
    assert proj.line == 3
    dmg = proj.children[0]
    assert dmg.tag == "Damage_Type"
    assert dmg.text == "Damage_Star"
    assert dmg.line == 4


def test_text_is_stripped_but_preserved_raw_is_optional():
    root = parse_string("<a>  hello  </a>")
    assert root.text == "hello"


def test_malformed_raises_xmlparseerror_with_line():
    with pytest.raises(XmlParseError) as ei:
        parse_string("<a><b></a>")
    assert ei.value.line >= 1


def test_cp1252_without_encoding_decl_is_transcoded():
    # ANSI/cp1252 high byte (0xe9 = 'é') with no encoding declaration: expat would
    # reject as not-well-formed UTF-8; parse_bytes retries via cp1252 transcode.
    root = parse_bytes(b"<Root><Name>Fa\xe9</Name></Root>")
    assert root.children[0].text == "Faé"


def test_documents_elementtree_has_no_line_numbers():
    # Guard: proves WHY we use expat. If a future stdlib gains sourceline,
    # this test will fail and prompt re-evaluation.
    import xml.etree.ElementTree as ET
    el = ET.fromstring("<a><b/></a>")
    assert not hasattr(el, "sourceline") or el.sourceline is None
