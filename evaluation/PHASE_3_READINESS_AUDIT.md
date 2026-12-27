# Phase 3 Step 5D Readiness Audit

Audit basis: source and tests reviewed on 2026-12-22. No live provider requests were made.

| Requirement | Result | Evidence / limitation |
|---|---|---|
| Telemetry schema and versioning | PASS WITH ISSUES | Schema v3 includes operation and attempt records; raw schema supports v2. Readiness rejects v2 for pilot use without inventing telemetry. |
| Missing/incomplete/unavailable telemetry | PASS | Readiness requires v3 and complete collection status, plus records and runtime settings. |
| Operation/attempt accounting | PASS WITH ISSUES | Compares traced stages and executed queries to operation counts and ensures attempts. It does not independently observe every possible provider transport outside instrumented boundaries. |
| Collector failure handling | PASS WITH ISSUES | Collector recording errors propagate and collection status is represented; independent exhaustive transport fault-injection audit remains limited to tests in this repository. |
| Groq and search retries | PASS WITH ISSUES | Mocked HTTP boundary tests exist and cover retry/failure paths. They cannot establish behavior against external service changes. |
| Logging/API safety | PASS WITH ISSUES | Safe categories and API failure messages are used; sanitization is not exhaustive. Dashboard now suppresses raw HTTP details and transport exceptions. |
| Evaluator enforcement | PASS | Schema v3 aligned evaluation calls `validate_pilot_readiness` before scoring. Historical v2 inputs remain supported without a fabricated telemetry pass. |
| Pilot protocol/privacy | PASS WITH ISSUES | Approval, cost, reviewer and retention gates are documented. Pilot must still be approved and performed; output contains sensitive research material. |

## Decision

**PASS WITH ISSUES — operationally eligible to prepare a pilot, not to execute it.** No live campaign or human alignment exists, so Phase 3 remains partially complete. Before execution, obtain explicit approval for provider use, cost/quota exposure, exact questions, and retention. This audit is a source/test review, not an independent external audit or proof of provider correctness.

## Pending

- Show the four original benchmark questions and actual configured providers/model to the owner before live execution.
- Execute and preserve a new campaign only after approval.
- Validate campaign readiness, then create blinded templates and pause for human review.
- Report metrics only after complete reviewed artifacts exist.

## Post-pilot status update — 2026-12-22

This addendum supersedes the original Decision and Pending statements
where they describe whether a live campaign or human alignment exists.
The original Step 5D source/test findings above are retained as a
historical audit snapshot.

### Campaign execution

Campaign `pilot-20261222T094655Z-5e6f41c6` was executed using
DuckDuckGo search and Groq model `openai/gpt-oss-120b`.

Four benchmark cases were attempted. Three workflows completed and
one failed during analysis after a Groq provider error. The raw capture
records provider operations and individual HTTP attempts.

### Evaluation status

The Step 8 aligned evaluation is incomplete:

- Four cases attempted; three workflows completed.
- Four generated claims in `human-warming-supported` remain unmatched
  and have no separate expected-status adjudications.
- `unrelated-retrieved-source` failed and was not assessed.
- Retrieval Hit@1/3/5 was zero in all three completed cases.
- Verification status accuracy was 0.5 across two eligible claims.
- Aggregate verified-class precision, recall, F1 and false-discovery
  rate are undefined.
- Citation-to-claim metrics are not implemented.

Claim mappings were initially recommended by ChatGPT and subsequently
adopted and confirmed by the reviewer. This is AI-assisted,
reviewer-confirmed alignment, not independent blind adjudication.

Step 8 and Step 9 were read-only offline analyses and made no live
provider calls. The campaign raw capture and evaluation artifacts were
validated against their recorded SHA-256 provenance references.

### Updated decision

**PILOT EXECUTED — EVALUATION INCOMPLETE — NOT VALIDATED FOR BROAD
PERFORMANCE CLAIMS.**

The campaign provides descriptive evidence of retrieval misses,
provider failures, conservative verification outcomes, and incomplete
claim adjudication. It does not establish statistical significance,
broad generalization, or a confirmed software defect.

The original Step 5D technical findings remain limited to the source
and test coverage available during that audit. Campaign observations
do not independently establish external provider behavior or prove
the absence of software defects.

### Remaining work

- Investigate why relevant benchmark sources ranked below the top five
  or were not retrieved.
- Trace why claim-level evidence URLs and excerpts were absent in the
  first completed case.
- Review Groq 429 and 400 failures using authorized provider diagnostics.
- Obtain separate human status adjudications for unmatched claims if
  first-case verification scoring is required.
- Keep citation metrics unreported until a separately reviewed
  citation-to-claim association exists.
- Preserve raw campaign, alignment, and evaluation artifacts as
  private research data.