"""
streamlit_app.py
────────────────
TruthLens AI - Streamlit Frontend
Run: streamlit run streamlit_app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from core.pipeline import FactCheckPipeline

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🔍",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .score-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
    }
    .green  { background-color: #1a4731; color: #4ade80; }
    .yellow { background-color: #3d3000; color: #fde047; }
    .orange { background-color: #3d1f00; color: #fb923c; }
    .red    { background-color: #3d0000; color: #f87171; }
    .claim-box {
        padding: 10px 15px;
        border-radius: 8px;
        margin: 8px 0;
        border-left: 4px solid;
    }
</style>
""", unsafe_allow_html=True)

# ── Pipeline (cached) ─────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    return FactCheckPipeline(
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        use_spacy=True,
        use_transformer=False,
    )

# ── Header ────────────────────────────────────────────────────────
st.title("🔍 TruthLens AI")
st.markdown("#### AI-powered Article Credibility Analyzer")
st.markdown("---")

# ── Input Section ─────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    input_type = st.radio(
        "Input Type",
        ["🔗 URL", "📝 Paste Text", "📁 Upload File"],
        horizontal=True,
    )

with col2:
    check_claims = st.checkbox("Check Claims", value=True)
    detect_bias  = st.checkbox("Detect Bias",  value=True)

# ── Input fields ──────────────────────────────────────────────────
article_text = ""
article_url  = ""

if input_type == "🔗 URL":
    article_url = st.text_input(
        "Article URL",
        placeholder="https://www.bbc.com/news/..."
    )

elif input_type == "📝 Paste Text":
    article_text = st.text_area(
        "Paste article text here",
        height=200,
        placeholder="Paste full article text here..."
    )

elif input_type == "📁 Upload File":
    uploaded = st.file_uploader("Upload .txt file", type=["txt"])
    if uploaded:
        article_text = uploaded.read().decode("utf-8")
        st.success(f"File loaded: {uploaded.name} ({len(article_text)} chars)")

# ── Analyze Button ────────────────────────────────────────────────
analyze_clicked = st.button("🔍 Analyze Article", type="primary", use_container_width=True)

if analyze_clicked:
    if not article_url and not article_text:
        st.error("Please enter a URL or paste article text first!")
    else:
        with st.spinner("Analyzing article... please wait ⏳"):
            try:
                pipeline = load_pipeline()
                if article_url:
                    report = pipeline.run_url(article_url)
                else:
                    report = pipeline.run_text(article_text)

                # ── Results ──────────────────────────────────────

                st.markdown("---")
                st.markdown("## 📊 Analysis Results")

                # Score box
                color = report.credibility_color
                score = report.credibility_score
                verdict = report.credibility_verdict

                st.markdown(f"""
                <div class="score-box {color}">
                    Credibility Score: {score}/100 — {verdict}
                </div>
                """, unsafe_allow_html=True)

                st.markdown("")

                # Action badge
                action_map = {
                    "Trust & share":          "✅",
                    "Verify before sharing":  "⚠️",
                    "Do not share":           "🚫",
                }
                action_icon = action_map.get(report.recommended_action, "❓")
                st.info(f"{action_icon} **Recommended Action:** {report.recommended_action}")

                st.markdown("---")

                # ── 3 columns layout ──────────────────────────────
                c1, c2, c3 = st.columns(3)

                with c1:
                    st.metric("Word Count",    report.word_count)
                with c2:
                    st.metric("Readability",   f"Grade {report.readability_grade}")
                with c3:
                    st.metric("Clickbait Score", f"{report.clickbait_score:.0%}")

                st.markdown("---")

                # ── Summary ───────────────────────────────────────
                if report.headline_summary:
                    st.markdown("### 📰 Summary")
                    st.markdown(f"**{report.headline_summary}**")

                    if report.key_points:
                        st.markdown("**Key Points:**")
                        for kp in report.key_points:
                            st.markdown(f"- {kp}")

                    if report.full_summary:
                        with st.expander("Read Full Summary"):
                            st.write(report.full_summary)

                    col_a, col_b = st.columns(2)
                    with col_a:
                        if report.what_is_claimed:
                            st.markdown("**What is Claimed:**")
                            st.write(report.what_is_claimed)
                    with col_b:
                        if report.missing_context:
                            st.markdown("**Missing Context:**")
                            st.write(report.missing_context)

                    if report.tone:
                        st.markdown(f"**Tone:** `{report.tone}`")

                st.markdown("---")

                # ── Credibility Signals ───────────────────────────
                st.markdown("### 🔎 Credibility Signals")
                col_pos, col_neg = st.columns(2)

                with col_pos:
                    if report.positive_signals:
                        st.markdown("**Positive Signals:**")
                        for p in report.positive_signals:
                            st.success(p)

                with col_neg:
                    if report.red_flags:
                        st.markdown("**Red Flags:**")
                        for f in report.red_flags:
                            st.warning(f)

                # ── Bias ──────────────────────────────────────────
                if report.bias_type and report.bias_type != "not analyzed":
                    st.markdown("---")
                    st.markdown("### ⚖️ Bias Analysis")
                    st.markdown(f"**Type:** `{report.bias_type}` | **Direction:** `{report.bias_direction}`")
                    if report.loaded_language:
                        st.markdown(f"**Loaded Language:** {', '.join(report.loaded_language)}")
                    for e in report.bias_evidence:
                        st.markdown(f"- {e}")

                # ── Claim Verdicts ────────────────────────────────
                if report.claim_verdicts:
                    st.markdown("---")
                    st.markdown("### ✅ Claim Verdicts")
                    for cv in report.claim_verdicts:
                        verdict_colors = {
                            "LIKELY TRUE":  "✅",
                            "UNVERIFIED":   "❓",
                            "MISLEADING":   "⚠️",
                            "LIKELY FALSE": "❌",
                        }
                        icon = verdict_colors.get(cv.get("verdict", ""), "❓")
                        with st.expander(
                            f"{icon} {cv.get('verdict')} — {cv.get('claim','')[:80]}..."
                        ):
                            st.write(f"**Claim:** {cv.get('claim')}")
                            st.write(f"**Reasoning:** {cv.get('reasoning')}")
                            st.write(f"**Confidence:** {cv.get('confidence')}")
                            if cv.get("suggested_sources"):
                                st.write("**Verify at:**")
                                for src in cv["suggested_sources"]:
                                    st.markdown(f"- {src}")

                # ── Keywords ──────────────────────────────────────
                if report.top_keywords:
                    st.markdown("---")
                    st.markdown("### 🏷️ Top Keywords")
                    st.write("  ".join([f"`{kw}`" for kw in report.top_keywords]))

                # ── Download Report ───────────────────────────────
                st.markdown("---")
                import json
                report_json = json.dumps(report.to_dict(), indent=2)
                st.download_button(
                    label="⬇️ Download Full JSON Report",
                    data=report_json,
                    file_name="factcheck_report.json",
                    mime="application/json",
                )

                st.markdown(f"*⏱ Processed in {report.processing_time_seconds}s*")

            except Exception as e:
                st.error(f"Error: {e}")
                st.exception(e)