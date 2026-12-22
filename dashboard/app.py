import os

import httpx
import streamlit as st

st.set_page_config(
    page_title="NexusAI Research Assistant",
    page_icon=":material/science:",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] label {
        color: #374151;
        font-size: 0.95rem;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #4b5563;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("research_result", None)

st.title("NexusAI", icon=":material/science:")
st.caption("Multi-agent, evidence-backed research assistant")

with st.sidebar:
    st.header("Research settings")
    api_url = st.text_input(
        "API base URL",
        value=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        key="api_base_url",
    )
    max_iterations = st.slider(
        "Maximum research iterations",
        min_value=1,
        max_value=5,
        value=2,
        key="max_iterations",
    )
    st.divider()
    st.caption("Live execution uses FastAPI, LangGraph, search, and Groq.")

query = st.text_area(
    "Research query",
    placeholder="Compare the evidence behind renewable energy storage options...",
    height=120,
    max_chars=1000,
)

run_research = st.button(
    "Run research",
    icon=":material/rocket_launch:",
    type="primary",
    width="stretch",
)

if run_research:
    if len(query.strip()) < 3:
        st.error("Enter a research query containing at least 3 characters.")
    else:
        with st.status(":shimmer[Running research workflow]", expanded=True) as status:
            st.write("Supervisor: creating the research plan")
            st.write("Research: retrieving real web sources")
            try:
                with httpx.Client(timeout=180.0) as client:
                    response = client.post(
                        f"{api_url.rstrip('/')}/research",
                        json={"query": query.strip(), "max_iterations": max_iterations},
                    )
                if response.status_code >= 400:
                    status.update(
                        label="Research failed",
                        state="error",
                        expanded=True,
                    )
                    st.error(
                        "Research failed. Check the API logs for a safe diagnostic category."
                    )
                else:
                    payload = response.json()
                    if (
                        not isinstance(payload, dict)
                        or not isinstance(payload.get("research_id"), str)
                        or payload.get("status") not in {"completed", "failed"}
                    ):
                        raise ValueError("Invalid response schema")
                    st.session_state.research_result = payload
                    status.update(
                        label="Research completed",
                        state="complete",
                        expanded=False,
                    )
            except (httpx.RequestError, ValueError, httpx.DecodingError):
                status.update(
                    label="Could not reach the API",
                    state="error",
                    expanded=True,
                )
                st.error(
                    f"Could not reach FastAPI at {api_url}. "
                    "Start the backend with uvicorn api.main:app."
                )

result = st.session_state.research_result
if result:
    if result.get("error"):
        st.error(result["error"])

    report = result.get("report") or {}
    analysis = result.get("analysis") or {}
    verification = result.get("verification") or {}
    sources = result.get("sources") or []

    tab_report, tab_analysis, tab_verification, tab_sources, tab_trace = st.tabs(
        ["Report", "Analysis", "Verification", "Sources", "Execution trace"]
    )
    with tab_report:
        if report.get("markdown"):
            st.markdown(report["markdown"])
            st.download_button(
                "Download report",
                data=report["markdown"].encode("utf-8"),
                file_name="nexusai-research-report.md",
                mime="text/markdown",
                icon=":material/download:",
            )
        else:
            st.info("No report was produced.")

    with tab_analysis:
        st.subheader("Executive summary")
        st.write(analysis.get("executive_summary") or "No synthesis available.")
        st.subheader("Key findings")
        for finding in analysis.get("key_findings", []):
            with st.container(border=True):
                st.write(finding["summary"])
                for evidence in finding.get("evidence", []):
                    st.markdown(f"- [{evidence}]({evidence})")

    with tab_verification:
        st.subheader("Claim verification")
        claims = verification.get("claims", [])
        if not claims:
            st.info("No claims were generated.")
        for claim in claims:
            label = claim["status"].upper()
            with st.container(border=True):
                st.markdown(f"**{label}** — {claim['claim']}")
                if claim.get("rationale"):
                    st.caption(claim["rationale"])
                for url in claim.get("source_urls", []):
                    st.markdown(f"[Source]({url})")

    with tab_sources:
        st.metric("Sources retrieved", len(sources), border=True)
        for source in sources:
            with st.container(border=True):
                st.markdown(f"### [{source['title']}]({source['url']})")
                if source.get("snippet"):
                    st.write(source["snippet"])
                st.caption(f"Provider: {source['provider']}")

    with tab_trace:
        for step in result.get("trace", []):
            st.markdown(f"- **{step['agent']}**: {step['event']} `{step['timestamp']}`")
else:
    st.info(
        "Research results, findings, and supporting sources will appear here "
        "after you submit a query.",
        icon=":material/auto_awesome:",
    )
