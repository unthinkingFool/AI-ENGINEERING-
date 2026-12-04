import re
import streamlit as st

from src.pipelines.pipelines import run_research_pipeline

st.set_page_config(page_title="Research Agent", page_icon="🔎", layout="wide")

st.title("🔎 Multi-Agent Research Assistant")
st.caption("Researcher → Scraper → Writer → Critic")

# ---- sidebar ----
with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Researcher** finds the best URLs\n"
        "2. **Scraper** reads each page\n"
        "3. **Writer** writes the report\n"
        "4. **Critic** fact-checks the report"
    )
    st.info("A run takes about 1-2 minutes.")

# ---- input ----
topic = st.text_input(
    "Research topic",
    placeholder="e.g. the impact of AI on the job market in 2026",
)
run = st.button("Run research", type="primary", disabled=not topic.strip())

# ---- run the pipeline ----
if run:
    try:
        with st.spinner("Agents are working: searching, scraping, writing, reviewing..."):
            st.session_state["state"] = run_research_pipeline(topic.strip())
            st.session_state["topic"] = topic.strip()
    except Exception as e:
        st.session_state.pop("state", None)
        st.error(f"Something went wrong: {e}")

# ---- show results (kept in session_state so they survive reruns) ----
state = st.session_state.get("state")

if state:
    review = state.get("review", "")
    report = state.get("report", "")

    # verdict + score from the critic's text
    verdict = re.search(r"Overall Verdict:\**\s*(PASS|NEEDS REVISION)", review, re.I)
    score = re.search(r"Score:\**\s*(\d+(?:\.\d+)?)\s*/\s*10", review, re.I)

    col1, col2, col3 = st.columns(3)
    col1.metric("Sources found", len(state.get("urls", [])))
    col2.metric("Critic verdict", verdict.group(1).upper() if verdict else "n/a")
    col3.metric("Critic score", f"{score.group(1)}/10" if score else "n/a")

    tab_report, tab_review, tab_sources, tab_raw = st.tabs(
        ["📄 Report", "🧐 Critic review", "🔗 Sources", "🧾 Raw research"]
    )

    with tab_report:
        st.markdown(report)
        st.download_button(
            "Download report (.md)",
            data=report,
            file_name="research_report.md",
            mime="text/markdown",
        )

    with tab_review:
        st.markdown(review)

    with tab_sources:
        urls = state.get("urls", [])
        if urls:
            for i, u in enumerate(urls, 1):
                st.markdown(f"{i}. {u}")
        st.subheader("Search agent output")
        st.markdown(state.get("search_result", ""))

    with tab_raw:
        st.markdown(state.get("scrapped_result", ""))