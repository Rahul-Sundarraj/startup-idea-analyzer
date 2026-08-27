"""
Streamlit UI for the Startup Idea Analyzer.

Collects a freeform startup idea from the user, runs it through the
LangGraph pipeline (`run_analysis`), and renders the resulting
`FinalReport`. Handles both the "needs clarification" case (missing
target region) and unexpected agent/API failures gracefully, without
crashing the app.
"""

import re
from typing import Optional

import streamlit as st

from graph.workflow import NeedsClarificationError, run_analysis
from schemas.models import FinalReport

st.set_page_config(page_title="Startup Idea Analyzer", page_icon="🚀", layout="centered")


# ---------------------------------------------------------------------------
# Small helpers for rendering the price comparison bars
# ---------------------------------------------------------------------------
def _escape_markdown_dollars(text: str) -> str:
    """
    Escape literal '$' so Streamlit's markdown renderer doesn't mistake a
    dollar amount (e.g. "$1.0 billion ... $0.71 billion") for a pair of
    LaTeX math delimiters, which mangles the text into garbled math symbols.
    LLM-authored narrative fields routinely mention prices this way, so this
    is applied to every free-text field before it's displayed.
    """
    return text.replace("$", "\\$")


def _parse_two_numbers(text: str) -> Optional[tuple[float, float]]:
    """Extract the low/high numbers out of a range string like 'USD 10.00 - 20.00'."""
    numbers = re.findall(r"[\d,]+\.?\d*", text.replace(",", ""))
    if len(numbers) < 2:
        return None
    try:
        return float(numbers[0]), float(numbers[1])
    except ValueError:
        return None


def _render_range_bar(label: str, low: float, high: float, overall_max: float, color: str) -> None:
    """Render a simple horizontal range bar (plain HTML/CSS - no extra charting library needed)."""
    left_pct = 0.0 if overall_max <= 0 else max(0.0, (low / overall_max) * 100)
    width_pct = 0.0 if overall_max <= 0 else max(2.0, ((high - low) / overall_max) * 100)
    st.markdown(
        f"""
        <div style="margin-bottom: 14px;">
            <div style="font-size: 0.85em; margin-bottom: 4px;">{label}: {low:,.2f} - {high:,.2f}</div>
            <div style="background:#e6e6e6; border-radius:6px; height:18px; width:100%; position:relative;">
                <div style="position:absolute; left:{left_pct:.1f}%; width:{width_pct:.1f}%; height:100%;
                            background:{color}; border-radius:6px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_price_section(report: FinalReport) -> None:
    st.subheader("💰 Pricing: Social Perception vs. Actual Market")

    social_range = _parse_two_numbers(report.social_perceived_price_range)
    actual_range = _parse_two_numbers(report.actual_market_price_range)

    all_values = [report.recommended_price_band_low, report.recommended_price_band_high]
    if social_range:
        all_values.extend(social_range)
    if actual_range:
        all_values.extend(actual_range)
    overall_max = max(all_values) * 1.15 if all_values else 1.0

    if social_range:
        _render_range_bar("Social Perceived Price", *social_range, overall_max, "#6c8ebf")
    else:
        st.caption(f"Social Perceived Price: {report.social_perceived_price_range}")

    if actual_range:
        _render_range_bar("Actual Market Price", *actual_range, overall_max, "#82b366")
    else:
        st.caption(f"Actual Market Price: {report.actual_market_price_range}")

    _render_range_bar(
        "⭐ Recommended Price Band",
        report.recommended_price_band_low,
        report.recommended_price_band_high,
        overall_max,
        "#d79b00",
    )


# Maps each possible verdict to the Streamlit callout that renders it as a
# colored badge (green/yellow/red) without needing any custom CSS.
_VERDICT_STYLE = {
    "Highly Feasible": st.success,
    "Feasible with Caveats": st.warning,
    "Not Recommended": st.error,
}


def _render_report(report: FinalReport) -> None:
    st.header(f"{report.category} — {report.target_region}")

    verdict_fn = _VERDICT_STYLE.get(report.feasibility_verdict, st.info)
    verdict_fn(f"**Feasibility Verdict: {report.feasibility_verdict}**  (confidence: {report.confidence_level})")

    st.subheader("📈 Market Summary")
    st.write(_escape_markdown_dollars(report.market_summary))

    st.subheader("🛠️ Technical Feasibility")
    st.write(_escape_markdown_dollars(report.technical_summary))

    _render_price_section(report)

    with st.expander(f"📚 Sources ({len(report.all_sources)})"):
        if report.all_sources:
            for url in report.all_sources:
                st.markdown(f"- [{url}]({url})")
        else:
            st.write("No sources were collected for this analysis.")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🚀 Startup Idea Analyzer")
    st.caption(
        "Describe your startup idea, including a target region/city/country, "
        "and get a market, technical, and pricing feasibility report."
    )

    # Session state keeps the last result visible across reruns triggered by
    # unrelated widget interactions (e.g. opening the Sources expander),
    # since Streamlit re-executes the whole script on every interaction.
    st.session_state.setdefault("report", None)
    st.session_state.setdefault("clarification_message", None)
    st.session_state.setdefault("error_message", None)

    idea_text = st.text_area(
        "Your startup idea",
        placeholder="e.g. A subscription cold-pressed juice delivery service in Austin, Texas.",
        height=120,
    )

    if st.button("Analyze", type="primary"):
        st.session_state.report = None
        st.session_state.clarification_message = None
        st.session_state.error_message = None

        if not idea_text.strip():
            st.session_state.error_message = "Please describe your startup idea first."
        else:
            with st.spinner("Running market, pricing, sentiment, and feasibility research in parallel..."):
                try:
                    st.session_state.report = run_analysis(idea_text)
                except NeedsClarificationError as exc:
                    st.session_state.clarification_message = exc.message
                except Exception as exc:  # noqa: BLE001 - surface any unexpected agent/API failure, don't crash
                    st.session_state.error_message = f"Something went wrong while analyzing your idea: {exc}"

    if st.session_state.clarification_message:
        st.warning(st.session_state.clarification_message)
    if st.session_state.error_message:
        st.error(st.session_state.error_message)
    if st.session_state.report:
        _render_report(st.session_state.report)


if __name__ == "__main__":
    main()
