"""
Smoke tests for pure-Python helpers in app.py (Streamlit UI). Rendering
functions themselves need a live Streamlit script context to exercise
meaningfully, so only the range-string parser is unit tested here; the UI
was additionally verified manually via `streamlit run app.py`.
"""

from app import _escape_markdown_dollars, _parse_two_numbers


def test_escape_markdown_dollars_prevents_latex_math_interpretation():
    """Streamlit renders text between a pair of '$' as LaTeX math, which
    mangles ordinary dollar amounts in LLM-authored summaries (see
    https://github.com - a real bug hit when a summary mentioned both
    "$1.0 billion" and "$0.71 billion" in the same paragraph)."""
    text = "The market is worth $1.0 billion, with $0.71 billion in North America."
    escaped = _escape_markdown_dollars(text)
    assert "$" not in escaped.replace("\\$", "")
    assert escaped == "The market is worth \\$1.0 billion, with \\$0.71 billion in North America."


def test_parse_two_numbers_extracts_low_and_high():
    assert _parse_two_numbers("USD 10.00 - 20.00") == (10.0, 20.0)


def test_parse_two_numbers_handles_thousands_separators():
    assert _parse_two_numbers("INR 1,499.00 - 2,000.00") == (1499.0, 2000.0)


def test_parse_two_numbers_returns_none_for_not_enough_data():
    assert _parse_two_numbers("Not enough data") is None
