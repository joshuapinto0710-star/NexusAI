import os
from collections import Counter

import httpx
import streamlit as st

from src.pdf_export import PDF_FILENAME, PDF_MIME_TYPE, build_report_pdf


def _effective_result_status(payload: dict) -> str | None:
    status = payload.get("status")
    verification = payload.get("verification") or {}
    if status == "completed":
        if verification.get("execution_status") == "not_adjudicated":
            return "partially_completed"
        if any(
            claim.get("status") in {"unsupported", "insufficient_evidence"}
            for claim in verification.get("claims", [])
        ):
            return "completed_with_unresolved_claims"
    return status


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
    st.caption("Live execution uses FastAPI, LangGraph, DuckDuckGo search, and Gemini.")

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
                        or payload.get("status")
                        not in {
                            "completed",
                            "completed_with_unresolved_claims",
                            "partially_completed",
                            "failed",
                        }
                    ):
                        raise ValueError("Invalid response schema")
                    st.session_state.research_result = payload
                    effective_status = _effective_result_status(payload)
                    status_labels = {
                        "completed": "Research completed",
                        "completed_with_unresolved_claims": (
                            "Research completed with unresolved claims"
                        ),
                        "partially_completed": (
                            "Research partially completed; verification not adjudicated"
                        ),
                        "failed": "Research failed",
                    }
                    status.update(
                        label=status_labels[effective_status],
                        state=(
                            "error"
                            if effective_status in {"failed", "partially_completed"}
                            else "complete"
                        ),
                        expanded=effective_status in {"failed", "partially_completed"},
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
    result_status = _effective_result_status(result)
    if result_status == "partially_completed":
        st.warning(
            "Research completed partially. Verification was not adjudicated, so "
            "the saved claims do not represent evidence-based judgments."
        )
    elif result_status == "completed_with_unresolved_claims":
        st.info(
            "Research completed and claims were adjudicated; some claims remain "
            "insufficiently evidenced."
        )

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
            try:
                pdf_data = build_report_pdf(result)
            except Exception:  # noqa: BLE001 - keep the Markdown download working
                pdf_data = None
            if pdf_data is None:
                st.caption(
                    "PDF export is unavailable for this report. "
                    "The Markdown download still works."
                )
            else:
                st.download_button(
                    "Download PDF",
                    data=pdf_data,
                    file_name=PDF_FILENAME,
                    mime=PDF_MIME_TYPE,
                    icon=":material/picture_as_pdf:",
                )
        else:
            st.info("No report was produced.")

    with tab_analysis:
        st.caption(
            "Analysis-stage synthesis; these observations are not adjudicated "
            "findings. See Verification for claim-level evidence status."
        )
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
        not_adjudicated = verification.get(
            "execution_status"
        ) == "not_adjudicated" or any(
            "verification was unavailable" in claim.get("rationale", "").casefold()
            or "verification was not adjudicated"
            in claim.get("rationale", "").casefold()
            for claim in claims
        )
        if not_adjudicated:
            category = verification.get("failure_category")
            detail = f" Recorded failure category: `{category}`." if category else ""
            st.warning(
                "Verification did not complete. Claims are not adjudicated; this "
                f"does not mean they lack supporting evidence.{detail}"
            )
        if not claims:
            st.info("No claims were generated.")
        counts = Counter(claim.get("status", "unknown") for claim in claims)
        count_columns = st.columns(4)
        count_columns[0].metric("Verified", counts["verified"])
        count_columns[1].metric("Contradicted", counts["contradicted"])
        count_columns[2].metric(
            "Insufficient evidence",
            0
            if not_adjudicated
            else counts["insufficient_evidence"] + counts["unsupported"],
        )
        count_columns[3].metric(
            "Not adjudicated", len(claims) if not_adjudicated else 0
        )
        for claim in claims:
            label = (
                "NOT ADJUDICATED"
                if not_adjudicated
                else "INSUFFICIENT EVIDENCE"
                if claim["status"] in {"unsupported", "insufficient_evidence"}
                else claim["status"].upper()
            )
            with st.expander(f"{label} — {claim['claim']}"):
                if claim.get("rationale"):
                    st.caption(claim["rationale"])
                if claim.get("evidence_excerpt"):
                    st.caption("Evidence excerpt")
                    st.text(claim["evidence_excerpt"])
                urls = claim.get("source_urls", [])
                if not urls:
                    st.caption(
                        "No retrieved source URL was associated with this claim."
                    )
                for url in urls:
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
