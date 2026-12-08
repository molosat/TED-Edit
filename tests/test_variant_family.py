"""Check variant suffix matching and the order of the offered family."""

from tededit.variant_family import family_key, family_members


def test_family_key_strips_a_trailing_number_or_single_letter() -> None:
    assert family_key("TREE_01") == family_key("TREE_10") == "TREE"
    assert family_key("Rock_A") == family_key("Rock_B") == "Rock"
    assert family_key("Rock01b") == "Rock01"
    assert family_key("Tree_Large") is None
    assert family_key("Barracks") is None


def test_family_members_are_natural_sorted_and_limited_to_candidates() -> None:
    names = ("TREE_10", "TREE_02", "TREE_01", "ROCK_A", "TREE_Large")
    assert family_members("TREE_02", names) == ("TREE_01", "TREE_02", "TREE_10")
    assert family_members("TREE_Large", names) == ()
    assert family_members("TREE_2", (*names, "TREE_2")) == (
        "TREE_01", "TREE_02", "TREE_2", "TREE_10",
    )


def test_unseparated_letter_variants_require_a_case_boundary() -> None:
    assert family_members("RockA", ("RockB", "Rock_A", "Rock", "RockA")) == ("RockA", "RockB", "Rock_A")
    assert family_key("TREE") is None
    assert family_key("A") is None
