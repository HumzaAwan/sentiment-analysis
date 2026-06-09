import pytest
from src.preprocessing.cleaner import clean_text


def test_url_removal():
    assert 'http' not in clean_text("check https://example.com now")


def test_emoji_handling():
    result = clean_text("I love this 😊")
    assert isinstance(result, str)
    assert len(result) > 0


def test_empty_input():
    assert clean_text("") == ""


def test_special_chars():
    result = clean_text("Hello!!! @user #tag $$$")
    assert '@' not in result
    assert '#' not in result


def test_lowercase():
    assert clean_text("HELLO WORLD") == "hello world"
