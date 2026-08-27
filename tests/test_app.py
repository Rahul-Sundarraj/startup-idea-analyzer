"""
Smoke tests for pure-Python helpers in app.py (Streamlit UI). Rendering
functions themselves need a live Streamlit script context to exercise
meaningfully, so only the range-string parser is unit tested here; the UI
was additionally verified manually via `streamlit run app.py`.
"""

from app import _parse_two_numbers


def test_parse_two_numbers_extracts_low_and_high():
    assert _parse_two_numbers("USD 10.00 - 20.00") == (10.0, 20.0)


def test_parse_two_numbers_handles_thousands_separators():
    assert _parse_two_numbers("INR 1,499.00 - 2,000.00") == (1499.0, 2000.0)


def test_parse_two_numbers_returns_none_for_not_enough_data():
    assert _parse_two_numbers("Not enough data") is None
