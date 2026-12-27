# NexusAI Demo Guide

## Local walkthrough

1. Activate the existing Python 3.12 environment and confirm private provider configuration is already available locally.
2. Start the API: `python -m uvicorn api.main:app --reload`.
3. In another terminal, start the dashboard: `python -m streamlit run dashboard/app.py`.
4. Submit a focused research question for which sources can be compared.
5. Show the retrieved source titles and snippets, then the analysis findings.
6. Explain the claim statuses and their evidence limits; `verified` is a system judgment, not formal proof.
7. Review the cited report and its source links.
8. For a safe failure demo, stop the API and submit again. The dashboard should show a generic connection message, not exception details.

The research request is synchronous and returns HTTP 200 when the workflow completes. Live research may use Gemini and search provider quota and should be run only when authorized. Do not use private campaign captures in a public demo.
