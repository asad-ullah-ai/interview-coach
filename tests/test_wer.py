import pytest

from wer import wer


def test_identical_is_zero():
    assert wer("the cat sat", "The cat sat.") == 0.0


def test_one_substitution_in_four():
    assert wer("the cat sat down", "the cat sat up") == 0.25


def test_deletion_and_insertion():
    assert wer("a b c d", "a c d") == 0.25
    assert wer("a b", "a x b") == 0.5


def test_empty_reference_raises():
    with pytest.raises(ValueError):
        wer("", "anything")
