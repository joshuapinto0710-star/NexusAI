# NexusAI Project Completion and Release Assessment

> **Publication status update - 2026-12-27:** This document is a historical
> assessment from 2026-12-22. Since then, the LLM architecture changed to
> Gemini-only (no Groq and no dual-provider fallback), and the working tree
> includes further reliability changes and tests. See `README.md` for the
> current architecture, setup, and limitations. Offline validation on
> 2026-12-27: 425 tests passed, Ruff lint and format checks passed,
> `pip check` reported no broken requirements, and `git diff --check` was
> clean. Statements below about Groq, the old test count (244), and repository
> history describe the earlier state only. No live provider calls were made
> during this update.

Assessment date: 2026-12-22. Offline assessment only; no external provider requests or real-world workflow runs were made.

## Status

**NOT READY for public release until the owner completes a desktop visual check and approves the proposed public file set/initial Git commit.** The application has no known critical defect from this pass. Repository history has no commits; every project file is untracked. No commit, push, or remote change was made.

Phase 3’s pilot is complete through Step 9 but remains a small, incomplete evaluation: 3/4 workflows completed, one completed case is excluded from claim-status scoring pending separate adjudications for unmatched claims, citations are unscored, and alignment was AI-assisted/reviewer-confirmed rather than independent blind adjudication. Do not claim general performance.

## Functionality and reliability

- **Provider:** Groq outer retries now apply only to network/timeouts and 408/409/429/5xx; HTTP 400 and structured parse errors do not retry. Verification fallback remains conservative; non-verification stage failures propagate.
- **Retrieval:** deterministic lexical ranking, canonical URL dedup, and top-10 selection are preserved. Diagnostics are bounded, cross-iteration retention is isolated, cross-query lineage and omission counts are recorded, and failures are isolated from result selection. Provider-side result totals remain unknown where the provider/parser limits results.
- **Verification:** source-evidence checks, citation sanitization, and insufficient-evidence handling remain covered by adversarial tests. It is not formal entailment proof; only snippets are available and citation-to-claim evaluation is not implemented.
- **Persistence/API:** SQLite persistence is exercised across TestClient lifespan restart. POST research is synchronous and returns HTTP 200 on success; invalid requests return 422; safe failure responses are tested. A local Uvicorn launch command was blocked by the command runner before execution, so process-level startup was not confirmed here.
- **Dashboard:** Streamlit AppTest verified title/button rendering, mocked report/source/claim display, generic provider error messaging, and malformed payload handling. Actual desktop dimensions and visual layout still need an owner check.

## Reproducibility

Runtime: Python 3.12.10. Direct dependencies are pinned in `requirements.txt` and `requirements-dev.txt`; `requirements-lock.txt` is the full freeze from the validated Windows environment. Direct pins match the lock. `pip check` reports no broken requirements. No packages were upgraded. The lock is an environment snapshot, not a cross-platform lock with hashes.

## Security and private data

No `.env` contents were inspected or printed. `.env.example` uses placeholders. `.gitignore` excludes `.env*` except the example, `.venv`, caches, logs, databases, Streamlit secrets, generated data, and all artifact contents except `artifacts/.gitkeep`. A credential-shaped token scan of non-generated source/docs returned no matches; mocked test strings are synthetic. This does not replace owner review or secret scanning on the exact files selected for publication. Campaign captures, raw queries, URLs, claims and reports must remain private.

## Proposed public file set

Include:

- Root: `.env.example`, `.gitignore`, `.streamlit/config.toml`, `README.md`, `DEMO_GUIDE.md`, `PROJECT_COMPLETION_REPORT.md`, `requirements.txt`, `requirements-dev.txt`, `requirements-lock.txt`.
- `agents/`: `__init__.py`, `analysis_agent.py`, `report_agent.py`, `research_agent.py`, `supervisor.py`, `verification_agent.py`.
- `api/`: `__init__.py`, `main.py`, `schemas.py`.
- `dashboard/`: `app.py`.
- `evaluation/`: `__init__.py`, `aligned_evaluate.py`, `aligned_metrics.py`, `alignment.py`, `benchmark.py`, `evaluate.py`, `metrics.py`, `PHASE_3_READINESS_AUDIT.md`, `provider_readiness.py`, `raw_capture.py`, `REAL_WORLD_EVALUATION_PROTOCOL.md`, `run_schemas.py`, `test-cases.json`.
- `graph/`: `__init__.py`, `state.py`, `workflow.py`.
- `src/`: `__init__.py`, `config.py`, `llm.py`, `logging_config.py`, `provider_telemetry.py`.
- `tests/`: `__init__.py`, `conftest.py`, `test_agents.py`, `test_alignment.py`, `test_api.py`, `test_citations.py`, `test_config.py`, `test_dashboard.py`, `test_evaluation.py`, `test_graph.py`, `test_provider_integrity.py`, `test_provider_telemetry.py`, `test_raw_capture.py`, `test_retrieval_diagnostics.py`, `test_tools.py`, `test_verification.py`.
- `tools/`: `__init__.py`, `retrieval.py`, `retrieval_diagnostics.py`, `search.py`.
- Optional empty directory markers: `artifacts/.gitkeep`, `data/.gitkeep`.

Exclude: `.env`, `.venv/`, `.git/` internals, `.pytest_cache/`, `.ruff_cache/`, `.vscode/`, `artifacts/**` other than `.gitkeep`, `data/**` other than `.gitkeep`, all SQLite/database files, logs, and any future Streamlit `secrets.toml`. Current campaign/raw/alignment/evaluation files are private and ignored.

## Validation

- Full test suite: `pytest -q` — **244 passed**.
- Ruff lint — passed.
- Ruff format check — **53 files already formatted**.
- `pip check` — no broken requirements.
- Focused API tests — **6 passed**, including persistence across app lifespan restart.
- Streamlit AppTest — **3 passed**; mocked success/error/malformed-response paths.
- Module imports passed; bare-mode Streamlit warnings are expected. API TestClient startup passed. No provider calls occurred.

## Owner actions before publication

1. From the repository root, start API and dashboard using README commands; open the dashboard at a normal desktop size (e.g. 1366×768), inspect tabs and source links, and confirm layout/readability. Do not submit a live research query unless provider use is separately intended.
2. Review the proposed public file list and confirm private campaign artifacts/database remain excluded.
3. After approval, create the initial Git commit. No files are staged or committed by this assessment.
