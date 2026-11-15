"""Tests for username / personal-name anonymization."""

from src.ai_sniper.evaluation.anonymize import NAME_TAG, USER_TAG, anonymize


def test_slash_usernames_replaced() -> None:
    masked, count = anonymize("Thanks u/DaveRules and /u/mike_2 for the help!")
    assert f"Thanks {USER_TAG} and {USER_TAG} for the help!" == masked
    assert count == 2


def test_at_mentions_replaced() -> None:
    masked, count = anonymize("Ping @sarah42 about the meetup.")
    assert f"Ping {USER_TAG} about the meetup." == masked
    assert count == 1


def test_username_boundary_avoids_you_slash() -> None:
    masked, count = anonymize("You/see the difference; write thru/here.")
    assert masked == "You/see the difference; write thru/here."
    assert count == 0


def test_first_name_with_possessive_replaced() -> None:
    masked, count = anonymize("Dave said his brother Dave's car was towed.")
    assert masked == f"{NAME_TAG} said his brother {NAME_TAG}'s car was towed."
    assert count == 2


def test_lowercase_common_words_survive() -> None:
    original = "I will mark the trail and rob the pantry, then head for sam's diner."
    masked, count = anonymize(original)
    assert masked == original
    assert count == 0


def test_placeholders_not_re_annotated() -> None:
    once, _ = anonymize("u/ben told Sarah hello")
    twice, count = anonymize(once)
    assert once == twice
    assert count == 0


def test_no_placeholders_in_clean_text() -> None:
    masked, count = anonymize("Absolutely ordinary sentence about rockets and coffee.")
    assert masked == "Absolutely ordinary sentence about rockets and coffee."
    assert count == 0
