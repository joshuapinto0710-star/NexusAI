# NexusAI - AI Research and Evidence-Verification System

NexusAI is a portfolio research and evidence-verification system that accepts a research query, retrieves web sources, analyzes findings, checks claims against available evidence, and produces a cited Markdown report. It is built with Python, LangGraph, Gemini, DuckDuckGo, FastAPI, Streamlit, SQLite, and Pydantic. It is a local prototype, not a production service.

## Problem Statement

Unstructured AI research can introduce fabricated citations and unsupported claims. NexusAI separates retrieval, analysis, verification, and report generation, and it never marks a claim as verified without an associated source URL.

## Project Objectives

- Separate web retrieval, analysis, claim verification, and report generation into auditable stages.
- Tie every verified claim to a retrieved source URL and an exact evidence excerpt from the page text.
- Distinguish verified, contradicted, insufficient-evidence, and `NOT ADJUDICATED` outcomes instead of forcing a binary answer.
- Keep provider failures safe and visible: bounded retries, sanitized errors, and partial results that are never presented as verified.
- Provide reproducible offline evaluation inputs and tests that do not require live provider calls.

## Key Features

- Typed LangGraph workflow with five connected agents
- Configurable search providers (DuckDuckGo, Tavily, Brave) with source page fetching
- Gemini-only structured Pydantic outputs for every LLM-enabled stage
- Bounded Gemini retries with sanitized errors; provider failure marks claims `NOT ADJUDICATED`
- Source deduplication and credibility-oriented ranking
- Claim verification with verified, contradicted, unsupported, insufficient-evidence, and `NOT ADJUDICATED` statuses
- FastAPI endpoints and SQLite research result retrieval
- Streamlit research dashboard with Markdown and PDF report downloads
- Objective evaluation metrics and reproducible test cases
- Environment-only secrets and safe error handling

## System Architecture

```text
User query
  -> Supervisor
  -> Research
  -> Analysis
  -> Verification
  -> Conditional additional research
  -> Report
  -> FastAPI / Streamlit
```

The supervisor creates a research plan, the research agent uses a real search provider, the analysis agent extracts findings, the verification agent checks evidence, and the report agent generates the final response.

## Technology Stack

- Python 3.12
- LangGraph and LangChain
- Google Gemini through the REST API
- Pydantic and pydantic-settings
- FastAPI
- Streamlit
- ReportLab (PDF report export)
- HTTPX
- SQLite
- Pytest, pypdf (test verification), and Ruff

## Project Structure

```text
NexusAI/
├── agents/          Supervisor, research, analysis, verification, report
├── api/             FastAPI app and Pydantic schemas
├── dashboard/       Streamlit dashboard
├── evaluation/      Metrics, test cases, and evaluation runner
├── graph/           Typed state and LangGraph workflow
├── src/             Configuration, logging, centralized LLM, and PDF export
├── tools/           Search and source retrieval
├── tests/           Unit and API tests
├── data/            SQLite database location
└── artifacts/       Evaluation outputs
```

## Installation on Windows

```powershell
git clone https://github.com/joshuapinto0710-star/NexusAI.git
cd NexusAI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

For tests and lint checks, install the development requirements instead with `python -m pip install -r requirements-dev.txt`.

Python 3.12 is the target runtime. `requirements-lock.txt` records the complete dependency set from the validated Windows Python 3.12 environment. `requirements.txt` and `requirements-dev.txt` pin direct application and development dependencies for other compatible environments.

## Environment Configuration

Copy the example configuration:

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally. Never commit it or print its contents.

## LLM Provider Setup

NexusAI uses Google Gemini as its only LLM provider. Set `GEMINI_API_KEY` in
`.env`; keys remain environment based and are never stored in source control.
Gemini uses the REST `generateContent` API. `GEMINI_MODEL` defaults to
`gemini-3.5-flash-lite`. `GEMINI_MAX_RETRIES` controls bounded application
retries (at most three total attempts), and `GEMINI_TIMEOUT_SECONDS` controls
the request timeout. `GEMINI_TEMPERATURE` defaults to `0.2`. There is no
provider selection or fallback setting.

All LLM-enabled stages use the same Gemini request path. Structured responses
are checked against their Pydantic schema locally. Verification additionally
enforces each finding's associated source URLs, exact excerpt provenance, and
conservative semantic and contradiction checks. A Gemini failure leaves claims
`NOT ADJUDICATED`; it cannot trigger another provider. Reports are assembled
locally, and search continues through the configured search provider.

When `GEMINI_API_KEY` is not configured, deterministic local behavior remains
available, but provider-backed synthesis and verification are unavailable.
Gemini usage remains subject to Google's rate limits, quotas, pricing, and
account restrictions.

## Search Provider Configuration

Supported providers:

| Provider | Environment | API key |
|---|---|---|
| DuckDuckGo | `SEARCH_PROVIDER=duckduckgo` | Not required |
| Tavily | `SEARCH_PROVIDER=tavily`, `TAVILY_API_KEY` | Required |
| Brave | `SEARCH_PROVIDER=brave`, `BRAVE_SEARCH_API_KEY` | Required |

The default provider is DuckDuckGo HTML search. Set `SEARCH_MAX_RESULTS` and `SEARCH_TIMEOUT_SECONDS` as needed.

## Running the Application

Start the backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for OpenAPI documentation.

Start the dashboard in a second terminal:

```powershell
# Run this command from the cloned repository root.
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open `http://127.0.0.1:8501`.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application identity |
| GET | `/health` | Configuration and provider health |
| POST | `/research` | Execute synchronously (HTTP 200 on completion) |
| GET | `/research/{research_id}` | Retrieve a stored workflow result |

## Testing

GitHub Actions runs Ruff lint, Ruff format check, `pip check`, and pytest on pushes and pull requests to `master`. Provider calls are mocked, so CI needs no API keys.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

The autouse test fixture clears the Gemini API key for each test. Provider unit
tests use mocked HTTP transports, so the full suite stays offline even when
credentials are present in `.env`. A live smoke test should call
`src.llm.invoke_structured` directly with the desired stage and
`GEMINI_MAX_RETRIES=0`. Do not use a research workflow as a provider probe. The tests cover configuration, agent schemas, Gemini-only provider enforcement, Gemini retry handling,
search normalization, source deduplication, LangGraph routing, FastAPI, and metrics.

## Evaluation Benchmark

`evaluation/test-cases.json` is a frozen, manually reviewable ground-truth
benchmark. Each case records source provenance notes, verbatim evidence
excerpts, expected claim statuses, source relationships, and citation-to-claim
labels. Original capture dates and archived snapshots are not claimed where
they cannot be independently established.

Citation labels distinguish material relevance from support: contradictory
evidence can be relevant to a claim without supporting it. Temporal conflicts
use a documented, source-specific adjudication policy; if source scope,
recency, or provenance cannot be established, the expected outcome is
insufficient evidence rather than an automatic preference for the newest page.

For citation scoring, the required annotation unit is each exact
`(claim_id, source_url, evidence excerpt)` listed under a claim. Every such
evidence item must have either a `citation_associations` label or a
`citation_exclusions` entry with a rationale. Exclusions are explicit
out-of-scope decisions; the schema does not require annotations for every
possible claim/source combination. The current ten cases annotate every
evidence item and have no exclusions.

Validate the benchmark:

```powershell
.\.venv\Scripts\python.exe -c "from evaluation.benchmark import load_benchmark; b=load_benchmark('evaluation/test-cases.json'); print(f'Validated {len(b.cases)} benchmark cases')"
```

Validating the benchmark alone does not produce evaluation scores. The
ground-truth labels must not be treated as system run outputs.

## Offline Evaluation Metrics

The offline evaluator compares a separately supplied `EvaluationRun` with the
validated version 2 benchmark. It does not execute the graph, search providers,
or LLMs. Run outputs use `evaluation/run_schemas.py`; strict schemas reject
benchmark labels and expected source/citation associations in system records.
Every benchmark case and mapped expected claim must have a corresponding
system output. Each case must explicitly provide `unmatched_claims`, including
an empty list when there are none. Generated claims that cannot be mapped to a
benchmark claim are retained there with their text, prediction, evidence, and
rationale; they are not discarded or assigned an invented label.

An optional, separate adjudication file can provide a human-supplied expected
status and rationale for unmatched claims. It is not part of the system run.
Each adjudication also requires `claim_content_sha256`, the SHA-256 of the
claim after Unicode NFKC normalization and collapsing all whitespace runs to a
single ASCII space. Case and punctuation are preserved. Reusing an unmatched
claim ID for changed content therefore invalidates its previous adjudication.
Until every unmatched claim in a case has such an adjudication, that case's
verification metrics are `null`; the report lists the unmatched claims and
marks the evaluation incomplete. Applied adjudications, including reviewer
identity and rationale, are copied into the metric report to make the result
traceable. Full replay still requires retaining the exact benchmark, system-run,
and optional adjudication files; hashes identify inputs but do not reconstruct
them. File-based evaluation records SHA-256 hashes of the exact input bytes.
An absent adjudication file is recorded as not supplied with no hash; a
supplied file containing an empty `adjudications` list is recorded as supplied
with its own hash. Citations attached to unmatched claims are preserved in the
per-case report and make citation metrics incomplete because they have no
benchmark citation labels. Citation metrics otherwise explicitly cover
benchmark-mapped claims.
The report's `input_hashes` records `benchmark_sha256`, `system_run_sha256`,
`adjudications_sha256`, `adjudications_file_supplied`, and a `hash_basis`.
Direct in-memory `evaluate_run` calls hash canonical, sorted compact JSON
serialized from the validated models rather than claiming hashes of source
files.
The report's `complete` flag indicates that no unmatched-claim or citation
adjudication remains unresolved; individual metrics can still be mathematically
undefined (`null`) because of their denominators.
Empty retrieval and citation lists are valid observed outputs, not missing
fields.

## Raw Production Workflow Capture

`evaluation/raw_capture.py` defines a separate, version 3 raw capture format.
Version 2 files remain readable as legacy captures and do not claim provider
telemetry. It preserves the complete state returned by
`graph.workflow.run_research`, including source records in workflow order,
verification claims, report output, query/trace fields, workflow status,
provider-attempt telemetry, and available errors. It does not create claim IDs,
infer report-citation associations, align claims to benchmark claims, or compute
scores. The raw format is intentionally not accepted as an `EvaluationRun`.
Source, verification, and report accessors are derived from the captured state
rather than duplicated in the serialized case.

Importing the module does not execute research. Explicitly calling
`capture_case` or `capture_run` invokes the real workflow, which may call the
configured LLM and search providers. Tests mock only that workflow boundary.
The capture request accepts only `case_id` and `research_question`; operational
settings such as `max_iterations` are passed separately. Benchmark labels and
evidence annotations are not inputs to the capture API.

Example invocation (this code will run the real workflow if executed):

```python
from evaluation.raw_capture import (
    RawCaptureRequest,
    capture_run,
    write_raw_run,
)

raw_run = capture_run(
    [
        RawCaptureRequest(
            case_id="case-id",
            research_question="Question text",
        )
    ],
    max_iterations=3,
)
write_raw_run(raw_run, "artifacts/raw-capture.json")
```

Raised workflow exceptions are recorded with their type and sanitized message
and no fabricated state. Serialization/schema failures are recorded separately
as `capture_error`; a failed case has no partial captured state, and later batch
cases still run. Returned `failed` states retain their full state and sanitized
workflow error. Non-completed or structurally incomplete returned states are
marked `incomplete`. Missing optional outputs remain unavailable, while the
captured state preserves whether a key was absent or explicitly `null`.

Execution metadata distinguishes requested from returned research IDs and
flags mismatches. It records requested and resolved iteration counts, Python
and selected package versions, Git revision/worktree state when available,
search provider, model identifier, and relevant non-secret settings. Defaults
and unavailable values are explicitly marked; credential settings and `.env`
contents are excluded from runtime metadata. Common API-key and bearer-token
patterns are redacted in captured error messages, but this does not cover every
credential format. Arbitrary research questions, evidence, source metadata,
URLs, and report text are not comprehensively scanned for secrets, so raw
captures are not guaranteed to be credential-free. Store them securely and do
not publish them indiscriminately.

Per-case metadata separates production workflow duration from capture
processing duration using matching monotonic elapsed-time boundaries; the
recorded finish timestamp is derived from that elapsed duration. Batch start
and finish timestamps similarly bracket the batch capture interval.

Provider telemetry records actual outbound HTTP attempts for the selected
search provider and Gemini structured invocations, including provider and
configured model identifiers, attempt order, durations, HTTP status codes
when available, safe retry and fallback reason categories, and token usage when
the response reports it. It distinguishes a
successful HTTP request from a failed structured operation, and marks
telemetry incomplete if an observed attempt exceeds its configured limit or
collection validation fails. Missing credentials are represented as skipped
provider operations rather than fabricated requests. Telemetry does not store
prompts, request URLs, headers, request or response bodies, or raw exception
messages. HTTP status codes and allowlisted categories are operational
metadata, not evidence that a provider response was correct.

Provider collection status has distinct meanings:

- `complete`: the collector finished without recording errors. It may represent
  no instrumented operations in a context that made no provider calls; that
  empty list is not proof that an expected provider request occurred.
- `incomplete`: collection began but an event could not be recorded or
  validated. Valid partial events are retained, and this status is never
  pilot-ready.
- `unavailable`: no trustworthy telemetry snapshot exists. It is not equivalent
  to a complete run with zero requests.
- `not_started`: collection did not begin. It says nothing about whether an
  uninstrumented request occurred and is not pilot-ready.

A completed schema version 3 capture cannot label empty complete telemetry as
valid: it must contain provider operations and HTTP attempts. Before the
controlled pilot, `evaluation.provider_readiness` additionally checks that
runtime configuration is known, each traced Gemini stage has the expected
recorded operation, and each executed query has an operation and HTTP attempt
from the configured search provider. Any missing, skipped, inconsistent,
ambiguous, incomplete, unavailable, or not-started telemetry blocks readiness.
Aligned scoring rechecks this gate for schema version 3; legacy schema version
2 captures remain readable and are not represented as having telemetry.

The Gemini HTTPX transport records one event for each outbound LLM request.
The application owns bounded retries for connection failures, timeouts, HTTP
408/409/429, and
retryable 5xx responses.
HTTP 400 and structured parsing or validation errors are not retried. The
controlled pilot must not run unless every captured case passes the readiness
check. Safe application logs contain
failure categories and operation IDs, not raw exception messages; HTTPX and
httpcore request logging is limited to WARNING so URLs and search queries are
not emitted at INFO. These offline checks cannot verify live provider
availability, account quotas, model support, or provider-specific response
behavior.

The workflow returns merged and reranked source records, not raw provider
responses or the original per-query provider result lists. Provider telemetry
also does not preserve provider response bodies. Retain the raw capture file as
the source record; it is not a scored benchmark result.

## Human-Reviewed Claim Alignment

`evaluation/alignment.py` creates a version 1 `nexusai_claim_alignment`
artifact that references the immutable version 2 or version 3 raw capture and
benchmark. Version 2 captures are accepted as legacy inputs without provider
telemetry. Version 3 captures require a telemetry record for each workflow
case (except a metadata failure before workflow execution); an explicit
`unavailable` record is valid raw data but fails the controlled-pilot readiness
gate.
Its version 2 review template uses opaque case references rather
than benchmark case IDs. Each case exposes the exact generated/expected claim
text, opaque claim references, and the fields needed to record a human
decision. Case references are deterministic hashes bound to that alignment
ID and actual case ID; they are not display-order numbers or an access-control
mechanism. The template omits the research question, expected statuses,
evidence excerpts, source URLs, citation labels, and ground-truth relations.
No automatic text or semantic matches are proposed; a human reviewer must make
every mapping using claim text and meaning only.
This is data minimization, not an access-control boundary: reviewers should
receive only the review template during alignment and must not consult the
benchmark labels or evidence annotations until the alignment is finalized.
The benchmark file itself remains accessible to anyone with repository access.
Do not share the alignment draft with reviewers; finalized artifacts restore
the benchmark case IDs for evaluation and audit.

Prepare a draft and a review template from retained input files:

```powershell
.\.venv\Scripts\python.exe -m evaluation.alignment prepare `
  --raw artifacts\raw-capture.json `
  --benchmark evaluation\test-cases.json `
  --draft artifacts\alignment-draft.json `
  --review-template artifacts\alignment-review.json
```

Edit `alignment-review.json` without changing its alignment ID or base
artifact hash. For completed workflow cases, assign each generated claim one
of `matched`, `unmatched`, `ambiguous`, or `duplicate`; account for every
expected claim as `matched`, `missing`, or `unresolved`. Matched decisions
must point to the reciprocal claim on the other side. Ambiguous generated
claims and unresolved expected claims must list reciprocal candidate
references and remain unresolved until human review resolves them. Duplicate
claims remain in the artifact and reference a different generated claim.
Every completed-case decision requires a nonblank reviewer, rationale, and
timezone-aware UTC decision time. Failed, incomplete, exception, and
capture-error cases are recorded as `not_assessed`; no prediction is invented.
The raw capture question must exactly match the question for that benchmark
case, which prevents applying a case ID to output for a different prompt.

Finalize or validate the artifact:

```powershell
.\.venv\Scripts\python.exe -m evaluation.alignment finalize `
  --draft artifacts\alignment-draft.json `
  --review artifacts\alignment-review.json `
  --output artifacts\alignment-final.json

.\.venv\Scripts\python.exe -m evaluation.alignment validate `
  --artifact artifacts\alignment-final.json `
  --raw artifacts\raw-capture.json `
  --benchmark evaluation\test-cases.json
```

Revisions are append-only and chained to prior revision hashes. To prepare a
new review against a finalized artifact, use `review-template` and then
`revise`:

```powershell
.\.venv\Scripts\python.exe -m evaluation.alignment review-template `
  --artifact artifacts\alignment-final.json `
  --output artifacts\alignment-review-2.json

.\.venv\Scripts\python.exe -m evaluation.alignment revise `
  --previous artifacts\alignment-final.json `
  --review artifacts\alignment-review-2.json `
  --output artifacts\alignment-revised.json
```

The raw capture remains a separate input and is never modified. Generated
claim references are deterministically derived from the exact raw-capture
hash, case ID, original zero-based claim index, and SHA-256 of NFKC-normalized
claim text with whitespace collapsed; case and punctuation are preserved.
Thus repeated identical claims at different positions remain distinct, and a
different raw capture or reordered claims yields different references.
Expected claim IDs and normalized-text hashes are retained in the source
snapshot; each finalized decision retains the exact corresponding claim text.
These hashes and revision chains detect accidental inconsistency but are not
digital signatures and do not prove reviewer identity or prevent deliberate
rewriting by someone who can replace the files. Keep the original raw capture,
benchmark, review inputs, and alignment artifacts for independent audit.

Run the separate aligned evaluator only after human review:

```powershell
.\.venv\Scripts\python.exe -m evaluation.aligned_evaluate `
  --raw artifacts\raw-capture.json `
  --benchmark evaluation\test-cases.json `
  --alignment artifacts\alignment-final.json `
  --output artifacts\aligned-evaluation.json
```

Optional adjudications for unmatched or duplicate generated claims use the
existing strict `EvaluationAdjudications` format and must bind to the
finalized alignment evaluation ID and generated-claim content digest. An
absent adjudication file is distinct from a supplied empty file. Missing
predictions are represented in a `no_prediction` confusion-matrix column; no
verification status is fabricated. Ambiguous/unresolved alignments, missing
adjudications, or non-completed workflow captures leave verification metrics
undefined and mark the report incomplete. Retrieval metrics are reported only
for completed workflow cases. Citation alignment remains explicitly
unimplemented: report Markdown, references, and verification evidence are not
used to infer citation-to-claim relationships.

The aligned evaluator is an offline analysis tool and does not execute
production agents, search providers, or an LLM. Its automated tests use
synthetic workflow-boundary fixtures; they do not represent measured benchmark
performance. Hashes alone cannot reproduce a run, so retain the original input
files. For the controlled first live pilot, follow the
[real-world evaluation protocol](./evaluation/REAL_WORLD_EVALUATION_PROTOCOL.md).

Example command:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate --run path\to\system-run.json --k 1 3 5 --output path\to\metrics.json
```

For manually adjudicated unmatched claims, add
`--adjudications path\to\adjudications.json`.

### Metric definitions

- **Relevant retrieval sources** are benchmark sources with a supporting,
  contradicting, or insufficient evidence relation. Unrelated sources are not
  relevant. URLs are canonicalized and duplicate retrieved URLs are removed
  while preserving rank.
- **Precision@K** is relevant unique sources in the first K positions divided
  by K, including unfilled positions. **Recall@K** divides that count by all
  relevant benchmark sources. **Hit Rate@K** is 1 if any relevant source
  appears in the first K positions, otherwise 0. **MRR** is the reciprocal
  rank of the first relevant source in the complete deduplicated list.
  When a case has no relevant ground-truth sources, these retrieval metrics
  are undefined (`null`). If relevant sources exist but retrieval is empty,
  retrieval scores are zero.
- **Verification precision, recall, and F1** treat only `verified` as the
  positive class. Contradicted, unsupported, and insufficient-evidence labels
  remain distinct in the confusion matrix and one-vs-rest metrics.
  **False discovery rate** is false verified predictions divided by all
  verified predictions. It is undefined when
  the system makes no verified predictions. Abstentions are not credited as
  verified claims.
- **Contradiction, unsupported, and insufficient-evidence detection** each
  use one-vs-rest precision, recall, and F1. A class metric is undefined when
  its denominator is zero.
- **Citation relevance precision** counts unique predicted claim/source
  associations that are relevant and whose source was retrieved, divided by
  all predicted associations. **Citation support precision** uses associations
  whose evidence supports the claim as stated. **Citation completeness** is
  grounded relevant predicted associations divided by expected relevant
  associations. **Incorrect association rate** is the fraction of predicted
  associations that are irrelevant or cite a source absent from that run's
  retrieved results. A relevant contradictory citation is relevant but is not
  supportive.
- Aggregate values are macro means over defined per-case values. Each
  aggregate includes defined and undefined case counts. Undefined metrics are
  serialized as `null`, never silently converted to zero. A missing output
  case or claim is rejected rather than scored as a failure.

### System-run input format

The following is **illustrative only and is not a measured NexusAI run or
result**. It is a one-case excerpt; a complete run must contain all benchmark
cases and each case's expected claim IDs. System outputs contain predictions
and observed URLs only; labels such as `expected_status`,
`citation_relevant`, and `citation_supports_claim` belong exclusively to
benchmark ground truth.

```json
{
  "run_id": "example-run-not-measured",
  "benchmark_schema_version": 2,
  "cases": [
    {
      "case_id": "human-warming-supported",
      "retrieved_source_urls": [
        "https://science.nasa.gov/climate-change/evidence/"
      ],
      "claims": [
        {
          "claim_id": "claim-human-cause",
          "claim": "Example system-generated claim text",
          "status": "insufficient_evidence",
          "source_urls": [],
          "evidence_excerpt": "",
          "rationale": "Example system-generated rationale"
        }
      ],
      "unmatched_claims": [],
      "citations": [
        {
          "claim_id": "claim-human-cause",
          "source_url": "https://science.nasa.gov/climate-change/evidence/"
        }
      ]
    }
  ]
}
```

The separate adjudication file is also illustrative; labels must be supplied
by a human reviewer and are never inferred by the evaluator:

Replace the digest placeholder below with the actual 64-character lowercase
hex digest for the normalized claim text.

```json
{
  "run_id": "example-run-not-measured",
  "adjudications": [
    {
      "case_id": "human-warming-supported",
      "unmatched_claim_id": "generated-claim-1",
      "claim_content_sha256": "<64-character SHA-256 of normalized claim text>",
      "expected_status": "unsupported",
      "adjudicator": "reviewer-id",
      "rationale": "Human-authored explanation of the evidence review."
    }
  ]
}
```

Citation records must associate each reported citation URL with the claim it
appears to support. Since current report Markdown does not encode stable claim
IDs for links, creating this run input requires an explicit adapter or
annotation step; the evaluator does not infer claim-to-link associations.

## Screenshots

All screenshots show the real NexusAI application and genuine local output. The dashboard screenshots display a saved research result from a completed live run (two research iterations); no live provider call was made during screenshot capture.

### Dashboard overview

![NexusAI dashboard with research input and Gemini-only configuration](screenshots/dashboard-overview.png)

### Research results

![NexusAI research report with executive summary and key findings](screenshots/research-results.png)

*The report shows a run that completed with unresolved claims: one verified finding and three claims with insufficient evidence.*

### Claim verification

![NexusAI claim verification showing verified and insufficient-evidence claims with evidence excerpts and source links](screenshots/claim-verification.png)

### API documentation

![FastAPI Swagger documentation for the NexusAI research endpoints](screenshots/api-documentation.png)

### Evaluation and offline validation

![Offline validation output showing 425 passed tests, Ruff checks, and pip check](screenshots/evaluation-results.png)

*Offline validation run from the local environment. These are test and lint results, not benchmark performance metrics.*

## Limitations

- DuckDuckGo HTML search is the default and can rate-limit or change markup.
- Search snippets do not guarantee full-page retrieval or factual accuracy.
- Source page fetching can fail or be blocked by some sites (for example HTTP 403) or exceed the size limit; those sources fall back to search snippets.
- Gemini live synthesis requires a valid key and an account-supported model.
- SQLite persistence is suitable for local use, not distributed production deployment.
- Historical provider pilot results reflect the earlier Groq configuration and do not describe current Gemini-only operation.
- All three completed cases had zero relevant benchmark sources in the top five retrieved results. Relevant sources ranked 12 and 7 in two cases; none of the benchmark-relevant URLs was retrieved in the third.
- Verification status accuracy was 0.5 across only two eligible claims. One completed case was excluded from claim-status scoring because four generated claims remained unmatched and lacked separate expected-status adjudications.
- Aggregate verified-class precision, recall, F1 and false-discovery rate were undefined. Citation-to-claim metrics were not implemented.
- Claim mappings were AI-assisted and reviewer-confirmed, not independent blind adjudication.
- Pilot observations are small and descriptive and do not establish statistical significance or broad performance. The pilot did not isolate a confirmed software defect or establish the root cause of retrieval failures.
- Raw pilot captures contain sensitive research questions, URLs, claims and report text and remain private under ignored `artifacts/`.

## Future Improvements

- Passage-level extraction and ranking from fetched source pages
- Streaming LangGraph events into the dashboard
- PostgreSQL, Redis, and production authentication
- Provider model discovery and startup validation
- Human review and source-quality scoring
- Containerized deployment

